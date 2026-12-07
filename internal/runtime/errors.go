package runtime

import (
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"net"
	"net/url"
	"regexp"
	"strings"
	"syscall"
	"time"

	"gohan/internal/auth"
)

// NonRetryableCodes: error codes retrying cannot fix (sign-in with ChatGPT errors-and-recovery, plus quota).
var NonRetryableCodes = map[string]bool{
	"subscription_sharing_usage_limit_exceeded": true, "subscription_sharing_user_not_eligible": true,
	"subscription_sharing_unsupported_capability": true, "subscription_sharing_route_not_supported": true,
	"subscription_sharing_invalid_user": true, "chatpass_v2_scope_not_authorized": true,
	"chatpass_v2_invalid_authorization_context": true, "insufficient_quota": true,
	"quota_exceeded": true, "usage_limit_reached": true, "billing_hard_limit_reached": true, "invalid_api_key": true,
	"authentication_error": true, "permission_error": true, "invalid_request_error": true, "context_length_exceeded": true,
	"model_not_found": true, "content_policy_violation": true,
}

// ModelError is an API call that failed for good. Status 0: no answer at all (the connection, not the service).
type ModelError struct {
	Status   int
	Body     string
	Code     string
	RetriedS float64
}

func (e *ModelError) Error() string {
	if e.Status != 0 {
		return fmt.Sprintf("HTTP %d: %s", e.Status, clip(e.Body, 2000))
	}
	return clip(e.Body, 2000)
}

// rejectsTranscriptEdit: whether the API answer means the edited transcript is invalid.
func (e *ModelError) rejectsTranscriptEdit() bool {
	if e.Status != 400 && e.Status != 422 {
		return unpairedRe.MatchString(e.Body) || e.Code == "invalid_request_error"
	}
	return true
}

// HTTPStatusError is an API answer with an error status; callModel turns it into a ModelError and decides on retries.
type HTTPStatusError struct {
	Status     int
	Body       string
	RetryAfter *float64
}

func (e *HTTPStatusError) Error() string { return fmt.Sprintf("HTTP %d", e.Status) }

// StreamFailure: the stream reported a failure after the HTTP 200.
type StreamFailure struct {
	Code       string
	Body       string
	RetryAfter *float64
}

func (e *StreamFailure) Error() string {
	return orDefault(e.Code, "error") + ": " + clip(e.Body, 2000)
}

// StreamInterrupted: the stream ended before its final event; the request did not succeed.
type StreamInterrupted struct{ msg string }

func (e *StreamInterrupted) Error() string {
	return orDefault(e.msg, "the stream ended before it finished")
}

// JSONDecodeError: a 200 body that is not JSON.
type JSONDecodeError struct{ err error }

func (e *JSONDecodeError) Error() string {
	return "the response could not be parsed as JSON (" + e.err.Error() + ")"
}

var unpairedRe = regexp.MustCompile("(?i)" + strings.Join([]string{
	"`tool_use` ids were found without `tool_result` blocks", "No tool output found for function call",
	"must be followed by tool messages responding to each", "number of function response parts",
	"not the same number of function calls and responses"}, "|"))

func retryDelayS(attempt int) float64 {
	return retryDelay * float64(int64(1)<<uint(min(attempt, 32))) * (0.9 + 0.2*rand.Float64())
}

// connectionProblem describes what went wrong with a connection, in words rather than an error's text.
func connectionProblem(err error) string {
	if err == nil {
		return "no answer"
	}
	if si, ok := err.(*StreamInterrupted); ok {
		return orDefault(si.msg, "the connection was cut before the reply was finished")
	}
	if isTimeout(err) {
		return "the service did not answer in time"
	}
	if errors.Is(err, syscall.ECONNREFUSED) || strings.Contains(strings.ToLower(err.Error()), "connection refused") {
		return "the connection was refused (is the service running at that address?)"
	}
	var dnsErr *net.DNSError
	if errors.As(err, &dnsErr) {
		return "the service's address could not be found (DNS); check the network or api_base"
	}
	msg := err.Error()
	if msg == "" {
		return "the connection failed"
	}
	return "could not reach the service: " + msg
}

func isTimeout(err error) bool {
	var netErr net.Error
	if errors.As(err, &netErr) {
		return netErr.Timeout()
	}
	return false
}

// refusedHere: a connection refused by an address on this machine (localhost, 127.x, ::1): nothing listens there.
func refusedHere(err error, apiBase any) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	refused := errors.Is(err, syscall.ECONNREFUSED) || strings.Contains(msg, "connection refused") ||
		strings.Contains(msg, "errno 61") || strings.Contains(msg, "errno 111")
	if !refused {
		return false
	}
	host := ""
	if u, perr := url.Parse(str(apiBase)); perr == nil {
		host = strings.ToLower(u.Hostname())
	}
	return host == "localhost" || host == "::1" || host == "0.0.0.0" || strings.HasPrefix(host, "127.")
}

// connectionFailure: the network path itself failed (DNS, unreachable), not the service's answer.
func connectionFailure(err error) bool {
	if err == nil {
		return false
	}
	var dnsErr *net.DNSError
	if errors.As(err, &dnsErr) {
		return true
	}
	if errors.Is(err, syscall.ENETDOWN) || errors.Is(err, syscall.ENETUNREACH) || errors.Is(err, syscall.EHOSTUNREACH) {
		return true
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) {
		return errors.Is(opErr.Err, syscall.ENETDOWN) || errors.Is(opErr.Err, syscall.ENETUNREACH) ||
			errors.Is(opErr.Err, syscall.EHOSTUNREACH)
	}
	return false
}

// networkError: whether err is a transport-level problem worth retrying.
func networkError(err error) bool {
	if err == nil {
		return false
	}
	if connectionFailure(err) {
		return true
	}
	var netErr net.Error
	if errors.As(err, &netErr) {
		return true // includes timeouts
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) {
		return true
	}
	if errors.Is(err, syscall.ECONNREFUSED) || errors.Is(err, syscall.ECONNRESET) || errors.Is(err, syscall.EPIPE) {
		return true
	}
	if strings.Contains(err.Error(), "unexpected EOF") || errors.Is(err, errUnexpectedEOF) {
		return true
	}
	return false
}

var errUnexpectedEOF = errors.New("unexpected EOF")

// errorDetail is the message inside a service's error body: {"error": {"message"}} (OpenAI, Anthropic, most
// gateways), a list of those (Google), {"message"} or {"detail"}; an HTML page by its title; anything else as it
// came, cut short.
func errorDetail(body string) string {
	text := strings.TrimSpace(body)
	var data any
	if v, err := ParseJSON([]byte(text)); err == nil {
		data = v
	}
	if list := anySlice(data); list != nil && len(list) > 0 {
		data = list[0]
	}
	if m := asMap(data); m != nil {
		inner := m["error"]
		if inner == nil {
			inner = m
		}
		if s, ok := inner.(string); ok {
			return innermost(s)
		}
		if im := asMap(inner); im != nil {
			for _, key := range []string{"message", "detail", "error_description"} {
				if v, ok := im[key].(string); ok && strings.TrimSpace(v) != "" {
					return innermost(v)
				}
			}
		}
		if v, ok := m["detail"].(string); ok {
			return innermost(v)
		}
	}
	if title := htmlTitleRe.FindStringSubmatch(text); title != nil {
		return strings.TrimSpace(title[1])[:min(200, len(title[1]))]
	}
	text = whitespaceRe.ReplaceAllString(tagRe.ReplaceAllString(text, " "), " ")
	text = strings.TrimSpace(text)
	if text == "" {
		return "no details"
	}
	return text[:min(400, len(text))]
}

var (
	htmlTitleRe  = regexp.MustCompile(`(?is)<title>(.*?)</title>`)
	tagRe        = regexp.MustCompile(`<[^>]+>`)
	whitespaceRe = regexp.MustCompile(`\s+`)
)

// innermost: a gateway puts the service's whole error body inside its own message; the service's message is the one
// that says what is wrong.
func innermost(message string) string {
	if start := strings.Index(message, "{"); start >= 0 {
		dec := json.NewDecoder(strings.NewReader(message[start:])) // raw_decode: the first value, trailing text ignored
		var inner any
		if err := dec.Decode(&inner); err == nil {
			deeper := errorDetail(joinJSON(inner))
			if deeper != "no details" && !strings.HasPrefix(deeper, "{") {
				return deeper
			}
		}
	}
	return clip(whitespaceRe.ReplaceAllString(message, " ")[:min(400, len(message))], 400)
}

func imageInputError(body string) bool {
	return imageInputErrRe.MatchString(body)
}

var imageInputErrRe = regexp.MustCompile(`(?i)input_image image_url normalization error|\binvalid_image(?:_[a-z]+)?\b|` +
	`\binvalid image\b|\bimage data\b.*\b(?:invalid|valid image|decode)\b`)

// planSigns: whether the ChatGPT sign-in signs this config's calls. Only OpenAI's own address gets it, and not when
// the config names a key of its own: a gateway or a local server set as api_base must never be sent the person's
// ChatGPT token. auth "chatgpt" asks for it outright.
func planSigns(cfg map[string]any) bool {
	if str(cfg["provider"]) != ResponsesName {
		return false
	}
	mode := str(cfg["auth"])
	if mode == "" {
		mode = "auto"
	}
	if mode != "auto" {
		return mode == "chatgpt"
	}
	name := ResponsesName
	def := GetProvider(&name)
	if strings.TrimRight(str(cfg["api_base"]), "/") != strings.TrimRight(def.DefaultAPIBase(), "/") {
		return false
	}
	env := str(cfg["api_key_env"])
	if env != "" && env != def.APIKeyEnv() && APIKey(env) != "" {
		return false
	}
	return auth.NewStore("").HasLogin()
}

// retryAfterHeader parses a Retry-After header (seconds or an HTTP date).
func retryAfterHeader(raw string) *float64 {
	if raw == "" {
		return nil
	}
	if f, err := parseFloat(raw); err == nil {
		if f >= 0 {
			return &f
		}
		return nil
	}
	if t, err := time.Parse(time.RFC1123, strings.TrimSpace(raw)); err == nil {
		f := t.Sub(timeNow()).Seconds()
		if f < 0 {
			f = 0
		}
		return &f
	}
	return nil
}

func parseFloat(s string) (float64, error) {
	var f float64
	_, err := fmt.Sscanf(strings.TrimSpace(s), "%g", &f)
	return f, err
}
