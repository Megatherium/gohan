package runtime

import (
	"errors"
	"fmt"
	"math"
	"net/url"
	"regexp"
	"strings"
	"time"

	"gohan/internal/auth"
)

const (
	connectionRetryDelayS = 5.0
	localRefusedTries     = 3 // attempts at an address on this machine that refuses, before the turn says so
)

// Credentials returns the secret for the next call and which credential it is: "chatgpt", "api_key" or "none".
func (a *Agent) Credentials(forceRefresh bool) (string, string, error) {
	mode := str(a.Cfg["auth"])
	if mode == "" {
		mode = "auto"
	}
	if planSigns(a.Cfg) {
		tok, err := auth.NewStore("").AccessToken(forceRefresh, 60e9)
		return tok, "chatgpt", err
	}
	if mode == "auto" || mode == "api_key" {
		key := APIKey(orDefault(str(a.Cfg["api_key_env"]), a.provider.APIKeyEnv()))
		if key != "" {
			return key, "api_key", nil
		}
	}
	return "", "none", nil
}

func (a *Agent) retryLimit(key string) int {
	v, ok := a.Cfg[key]
	if !ok || v == nil {
		return int(num(DefaultConfig[key]))
	}
	return min(100, max(0, integer(v)))
}

// backoff waits before a retry; returns false when the configured budget is spent.
func (a *Agent) backoff(wait float64, reason string, attempt int, status int, detail, layer string, maxRetries int) bool {
	if budget := a.Cfg["retry_budget_s"]; budget != nil && a.retryWaited+wait > num(budget) {
		return false
	}
	a.Log(fmt.Sprintf("model call failed (%s); retrying in %gs (%s retry %d)", reason, wait, layer, attempt+1))
	data := map[string]any{"reason": reason, "status": nilInt(status), "wait_s": wait, "attempt": attempt + 1,
		"detail": clip(detail, 2000), "layer": layer, "max_retries": nilInt(maxRetries),
		"retry_at": float64(timeNow().UnixNano())/1e9 + wait, "waiting_for_network": layer == "connection"}
	a.Observe("retry", data)
	if a.Sleep(wait) != nil {
		return false
	}
	a.retryWaited += wait
	if status == 429 || status >= 500 {
		a.Meta["throttle_waits"] = integer(a.Meta["throttle_waits"]) + 1
		a.Meta["throttle_wait_s"] = num(a.Meta["throttle_wait_s"]) + wait
	}
	return true
}

func nilInt(n int) any {
	if n == 0 {
		return nil
	}
	return n
}

func (a *Agent) sendOnce(token, kind string) (map[string]any, error) {
	t1 := timeNow()
	a.reqNo, a.summary = 0, ""
	a.pendingSummaries = nil
	a.responseStarted = false
	a.lastTransport = "http"
	out, err := a.provider.Send(a, token, kind)
	if err != nil {
		a.outcome(false, map[string]any{"latency_s": round3Secs(timeNow().Sub(t1)),
			"error_type": errorType(err), "status": errorStatus(err), "code": errorCode(err), "error": errorBody(err)})
		return nil, err
	}
	out["_latency_s"] = timeNow().Sub(t1).Seconds()
	fields := map[string]any{"status": out["status"], "output": out["output"], "usage": out["usage"]}
	for _, k := range []string{"incomplete_details", "refusal", "stop_reason"} {
		if v, ok := out[k]; ok && v != nil {
			fields[k] = v
		}
	}
	a.outcome(true, fields)
	for _, summary := range a.pendingSummaries {
		a.Journal("reasoning", map[string]any{"text": summary})
	}
	a.pendingSummaries = nil
	return out, nil
}

func round3Secs(d time.Duration) float64 { return math.Round(d.Seconds()*1000) / 1000 }

// outcome records an attempt's result in the trace.
func (a *Agent) outcome(ok bool, fields map[string]any) {
	if a.reqNo != 0 {
		a.trace.Response(a.reqNo, ok, fields)
	}
}

// Sending is called by the provider with the request exactly as it is about to go out.
func (a *Agent) Sending(body map[string]any, key string, cachePoints []int) {
	a.reqNo = a.trace.Request(body, key, integer(a.Meta["turn"]), cachePoints)
}

func errorType(err error) string {
	if err == nil {
		return ""
	}
	if _, ok := err.(*HTTPStatusError); ok {
		return "HTTPStatusError"
	}
	if _, ok := err.(*StreamFailure); ok {
		return "StreamFailure"
	}
	if _, ok := err.(*StreamInterrupted); ok {
		return "StreamInterrupted"
	}
	return "error"
}

func errorStatus(err error) any {
	if e, ok := err.(*HTTPStatusError); ok {
		return e.Status
	}
	return nil
}

func errorCode(err error) string {
	if e, ok := err.(*StreamFailure); ok {
		return e.Code
	}
	if e, ok := err.(*HTTPStatusError); ok {
		return auth.ErrorCode(e.Body)
	}
	return ""
}

func errorBody(err error) string {
	switch e := err.(type) {
	case *HTTPStatusError:
		return e.Body
	case *StreamFailure:
		return e.Body
	case nil:
		return ""
	default:
		return err.Error()
	}
}

// sendRequest makes one request with HTTP-level retries (5xx, transport problems).
func (a *Agent) sendRequest(token, kind string) (map[string]any, error) {
	limit := a.retryLimit("request_max_retries")
	for attempt := 0; ; attempt++ {
		if err := a.CheckCancel(); err != nil {
			return nil, err
		}
		out, err := a.sendOnce(token, kind)
		if err == nil {
			return out, nil
		}
		var httpErr *HTTPStatusError
		if errors.As(err, &httpErr) {
			me := &ModelError{Status: httpErr.Status, Body: httpErr.Body, Code: auth.ErrorCode(httpErr.Body)}
			// Some servers report an overflow as a 5xx; resending cannot make it fit.
			if httpErr.Status < 500 || NonRetryableCodes[me.Code] || compactionOverflow(me) || attempt == limit {
				return nil, httpErr
			}
			wait := retryDelayS(attempt)
			if httpErr.RetryAfter != nil {
				wait = *httpErr.RetryAfter
			}
			if !a.backoff(wait, fmt.Sprintf("HTTP %d", httpErr.Status), attempt, httpErr.Status, errorDetail(httpErr.Body),
				"request", limit) {
				return nil, a.gaveUp(me, false)
			}
			continue
		}
		if networkError(err) {
			if err2 := a.CheckCancel(); err2 != nil {
				return nil, err2
			}
			if a.responseStarted {
				return nil, &StreamInterrupted{msg: connectionProblem(err)}
			}
			local := refusedHere(err, a.Cfg["api_base"])
			if local && attempt >= localRefusedTries-1 {
				return nil, a.gaveUp(err, true)
			}
			if attempt == limit {
				return nil, err
			}
			maxR := limit
			if local {
				maxR = min(limit, 2)
			}
			if !a.backoff(retryDelayS(attempt), connectionProblem(err), attempt, 0, "", "request", maxR) {
				return nil, a.gaveUp(err, local)
			}
			continue
		}
		return nil, err
	}
}

// gaveUp wraps the last error with how long we waited.
func (a *Agent) gaveUp(last error, local bool) *ModelError {
	waited := fmt.Sprintf("after retrying for %.0fs", a.retryWaited)
	var err *ModelError
	if me, ok := last.(*ModelError); ok {
		err = &ModelError{Status: me.Status, Body: me.Body, Code: me.Code}
	} else if local {
		where, _ := url.Parse(str(a.Cfg["api_base"]))
		err = &ModelError{Body: fmt.Sprintf("nothing is listening at %s (the connection was refused). "+
			"That address is on this machine: start the server there (a gateway such as LiteLLM, or Ollama), "+
			"or point api_base at the right port. Not retried for longer, because waiting does not start a server",
			orDefault(where.Host, where.Path))}
	} else {
		err = &ModelError{Body: connectionProblem(last)}
	}
	err.RetriedS = a.retryWaited
	a.Log("model call failed " + waited + ": " + err.Error())
	return err
}

// FailureText is a failed model call in words the person can act on.
func (a *Agent) FailureText(exc *ModelError) string {
	host := "the service"
	if u, err := url.Parse(str(a.Cfg["api_base"])); err == nil && u.Hostname() != "" {
		host = u.Hostname()
	}
	detail := errorDetail(exc.Body)
	if exc.Status == 0 {
		detail = exc.Body
	}
	if !strings.HasSuffix(detail, ".") && !strings.HasSuffix(detail, "!") && !strings.HasSuffix(detail, "?") &&
		!linkTailRe.MatchString(detail) {
		detail += "."
	}
	chatgpt := str(a.Meta["auth"]) == "chatgpt"
	env := orDefault(str(a.Cfg["api_key_env"]), a.provider.APIKeyEnv())
	retried := ""
	if exc.RetriedS > 0 {
		retried = fmt.Sprintf(", still after retrying for %.0fs", exc.RetriedS)
	}
	status := exc.Status
	switch {
	case status == 0:
		return fmt.Sprintf("No answer from %s%s: %s", host, retried, detail)
	case status == 401:
		what := "API key"
		if chatgpt {
			what = "ChatGPT sign-in"
		}
		fix := fmt.Sprintf("Check the key in $%s, or save a new one with %s.", env, a.LoginHint)
		if chatgpt {
			fix = fmt.Sprintf("Run %s to sign in again.", a.LoginHint)
		}
		return fmt.Sprintf("%s did not accept the %s (HTTP 401): %s %s", host, what, detail, fix)
	case status == 402 || exc.Code == "insufficient_quota":
		return fmt.Sprintf("%s says the account has no credit or quota left (HTTP %d): %s", host, status, detail)
	case status == 403:
		return fmt.Sprintf("%s refused the request (HTTP 403): %s", host, detail)
	case status == 404:
		return fmt.Sprintf("%s does not know the model %s or the address (HTTP 404): %s "+
			"Pick another model with /model, or check api_base.", host, str(a.Cfg["model"]), detail)
	case status == 413:
		return fmt.Sprintf("The request is too large for %s (HTTP 413): %s", host, detail)
	case status == 429:
		return fmt.Sprintf("%s is limiting requests from this account (HTTP 429)%s: %s", host, retried, detail)
	case status >= 500:
		return fmt.Sprintf("%s is failing (HTTP %d)%s: %s", host, status, retried, detail)
	case status == 200:
		return fmt.Sprintf("%s sent a reply that could not be read%s: %s", host, retried, detail)
	}
	return fmt.Sprintf("%s answered HTTP %d: %s", host, status, detail)
}

var linkTailRe = regexp.MustCompile(`https?://\S+$`)

// CallModel makes one model call with the full retry ladder (sign-in refresh, request retries, stream retries,
// connection waits). Returns the normalized response, or a *ModelError / ErrCancelled.
func (a *Agent) CallModel() (map[string]any, error) {
	forceRefresh, refreshed := false, false
	unreadable, retries, connectionRetries := 0, 0, 0
	limit := a.retryLimit("stream_max_retries")
	a.retryWaited = 0
	var last error
	for {
		if err := a.CheckCancel(); err != nil {
			return nil, err
		}
		var retryAfter *float64
		status := 0
		detail, reason := "", ""
		token, kind, err := a.Credentials(forceRefresh)
		var needLogin *auth.NeedLoginError
		var authErr *auth.AuthError
		switch {
		case err == nil:
		case errors.As(err, &needLogin):
			return nil, err
		case errors.As(err, &authErr):
			if err2 := a.CheckCancel(); err2 != nil {
				return nil, err2
			}
			if retries >= limit || !a.backoff(retryDelayS(retries), "sign-in refresh: "+authErr.Error(), retries, 0,
				"", "stream", limit) {
				return nil, a.gaveUp(err, false)
			}
			retries++
			continue
		default:
			return nil, err
		}
		forceRefresh = false
		a.Meta["auth"] = kind
		resp, err := a.sendRequest(token, kind)
		if err == nil {
			return resp, nil
		}
		if err == ErrCancelled {
			return nil, err
		}
		var httpErr *HTTPStatusError
		var streamFail *StreamFailure
		var streamInt *StreamInterrupted
		var jsonErr *JSONDecodeError
		switch {
		case errors.As(err, &jsonErr):
			if err2 := a.CheckCancel(); err2 != nil {
				return nil, err2
			}
			unreadable++
			last = &ModelError{Status: 200, Body: "the API returned a response that could not be parsed (" +
				jsonErr.err.Error() + ")"}
			if unreadable > 1 {
				return nil, last
			}
			reason, status = "the response could not be read", 200
		case errors.As(err, &httpErr):
			if err2 := a.CheckCancel(); err2 != nil {
				return nil, err2
			}
			last = &ModelError{Status: httpErr.Status, Body: httpErr.Body, Code: auth.ErrorCode(httpErr.Body)}
			me := last.(*ModelError)
			if httpErr.Status == 401 && kind == "chatgpt" && !refreshed {
				refreshed, forceRefresh = true, true
				continue
			}
			if NonRetryableCodes[me.Code] {
				return nil, me
			}
			// HTTP 5xx has already used its request retries. Only server advice permits another batch.
			rateLimit := me.Code == "rate_limit_exceeded" || me.Code == "rate_limit_error"
			if !(httpErr.Status == 408 || httpErr.Status == 409 || (httpErr.Status == 429 && rateLimit) ||
				((httpErr.Status == 429 || httpErr.Status >= 500) && httpErr.RetryAfter != nil)) {
				return nil, a.gaveUp(me, false)
			}
			retryAfter, status = httpErr.RetryAfter, httpErr.Status
			reason, detail = fmt.Sprintf("HTTP %d", status), errorDetail(httpErr.Body)
		case errors.As(err, &streamFail):
			if err2 := a.CheckCancel(); err2 != nil {
				return nil, err2
			}
			st := 200
			if streamFail.Code == usageLimitCode {
				st = 429
			}
			last = &ModelError{Status: st, Body: streamFail.Body, Code: streamFail.Code}
			me := last.(*ModelError)
			if NonRetryableCodes[streamFail.Code] || imageInputError(streamFail.Body) || compactionOverflow(me) ||
				(a.editedPending && me.rejectsTranscriptEdit()) {
				return nil, me
			}
			retryAfter = streamFail.RetryAfter
			if (streamFail.Code == "server_overloaded" || streamFail.Code == "policy_capacity_unavailable") &&
				retryAfter == nil {
				return nil, me
			}
			status, reason, detail = me.Status, "the stream failed ("+streamFail.Code+")", errorDetail(streamFail.Body)
		case errors.As(err, &streamInt):
			if err2 := a.CheckCancel(); err2 != nil {
				return nil, err2
			}
			last, reason = err, connectionProblem(err)
			detail = err.Error()
		case networkError(err):
			if err2 := a.CheckCancel(); err2 != nil {
				return nil, err2
			}
			last, reason = err, connectionProblem(err)
			if refusedHere(err, a.Cfg["api_base"]) {
				return nil, a.gaveUp(err, true)
			}
			// Timeouts have a bounded stream budget; a lost network can recover without a new user turn.
			unbounded := true
			if v, ok := a.Cfg["unbounded_connection_retries"]; ok && v != nil {
				unbounded = truthy(v)
			}
			if connectionFailure(err) && unbounded {
				wait := min(connectionRetryDelayS*math.Pow(2, float64(min(connectionRetries, 4))), 60.0)
				if !a.backoff(wait, reason, connectionRetries, 0, reason, "connection", 0) {
					break
				}
				connectionRetries++
				continue
			}
		default:
			if err2 := a.CheckCancel(); err2 != nil {
				return nil, err2
			}
			return nil, err
		}
		if err2 := a.CheckCancel(); err2 != nil {
			return nil, err2
		}
		if retries >= limit {
			break
		}
		wait := retryDelayS(retries)
		if retryAfter != nil {
			wait = *retryAfter
		}
		if !a.backoff(wait, reason, retries, status, detail, "stream", limit) {
			break
		}
		retries++
	}
	return nil, a.gaveUp(last, false)
}

// Account adds a response's usage and cost to the session's counters.
func (a *Agent) Account(resp map[string]any) {
	u := asMap(resp["usage"])
	if u == nil {
		u = map[string]any{}
	}
	details := asMap(u["input_tokens_details"])
	if details == nil {
		details = map[string]any{}
	}
	outDetails := asMap(u["output_tokens_details"])
	if outDetails == nil {
		outDetails = map[string]any{}
	}
	inp := integer(u["input_tokens"])
	cached := integer(details["cached_tokens"])
	written := integer(details["cache_write_tokens"])
	out := integer(u["output_tokens"])
	reasoning := integer(outDetails["reasoning_tokens"])
	priced := str(a.Cfg["model"])
	var pr map[string]any
	if custom := asMap(a.Cfg["pricing_per_token"]); custom != nil {
		pr = custom
	} else if p, ok := Pricing[BaseModel(priced)]; ok {
		pr = p
	} else {
		pr = CachedPricing(priced)
	}
	m := a.Meta
	var cost float64
	hasCost := false
	reportedCost := u["cost_usd"]
	if pr != nil {
		rate := pr
		if long := asMap(pr["long"]); long != nil && inp > integer(orDefaultNum(pr["long_above"], longContextAbove)) {
			rate = long
		}
		plain := max(inp-cached-written, 0) // input tokens neither read from nor written to the cache
		cost = float64(plain)*num(rate["input"]) + float64(cached)*num(rate["cached_input"]) +
			float64(written)*num(orDefaultNum(rate["cache_write"], rate["input"])) + float64(out)*num(rate["output"])
		hasCost = true
	} else if reportedCost != nil {
		if f := num(reportedCost); reportedCost != nil {
			cost, hasCost = f, true
		}
	} else {
		m["cost_known"] = false
	}
	m["model_calls"] = integer(m["model_calls"]) + 1
	m["input_tokens"] = integer(m["input_tokens"]) + inp
	m["cached_tokens"] = integer(m["cached_tokens"]) + cached
	m["cache_write_tokens"] = integer(m["cache_write_tokens"]) + written
	m["output_tokens"] = integer(m["output_tokens"]) + out
	m["reasoning_tokens"] = integer(m["reasoning_tokens"]) + reasoning
	m["cost_usd"] = math.Round((num(m["cost_usd"])+cost)*1e6) / 1e6
	m["last_context_tokens"] = inp
	a.contextEst = nil
	m["model_latency_s"] = math.Round((num(m["model_latency_s"])+num(resp["_latency_s"]))*10) / 10
	fields := map[string]any{"request": nilInt(a.reqNo), "model": resp["model"], "request_model": priced,
		"status": resp["status"], "input_tokens": inp, "cached_tokens": cached, "cache_write_tokens": written,
		"output_tokens": out, "reasoning_tokens": reasoning, "latency_s": round1(num(resp["_latency_s"])),
		"incomplete": resp["incomplete_details"]}
	if a.compacting {
		fields["purpose"] = "compaction"
	}
	if hasCost {
		fields["cost_usd"] = math.Round(cost*1e6) / 1e6
	} else {
		fields["cost_usd"] = nil
	}
	a.Journal("model_call", fields)
}

func orDefaultNum(v any, def any) any {
	if v == nil || num(v) == 0 {
		return def
	}
	return v
}
