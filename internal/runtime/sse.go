package runtime

import (
	"bufio"
	"bytes"
	"errors"
	"io"
	"net/http"
	"strings"
)

// SSEvent is one server-sent event: its name (may be empty) and its data.
type SSEvent struct {
	Event string
	Data  string
}

// IterSSE reads (event, data) pairs from a server-sent-events stream.
func IterSSE(r io.Reader, fn func(SSEvent) error) error {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 64<<20)
	event := ""
	var data []string
	flush := func() error {
		if len(data) > 0 {
			if err := fn(SSEvent{Event: event, Data: strings.Join(data, "\n")}); err != nil {
				return err
			}
		}
		event, data = "", nil
		return nil
	}
	for scanner.Scan() {
		line := strings.TrimRight(scanner.Text(), "\r\n")
		if line == "" {
			if err := flush(); err != nil {
				return err
			}
			continue
		}
		if strings.HasPrefix(line, ":") {
			continue
		}
		field, value, _ := strings.Cut(line, ":")
		value = strings.TrimPrefix(value, " ")
		switch field {
		case "event":
			event = value
		case "data":
			data = append(data, value)
		}
	}
	if err := scanner.Err(); err != nil {
		return err
	}
	return flush()
}

// readStream assembles a streamed Responses API call into the response object a non-streamed call returns. Output
// items come from `response.output_item.done` (complete items, including encrypted reasoning); the final
// `response.completed` (or `response.incomplete`) supplies status and usage. Anything else is a failure.
func readStream(resp *http.Response, listener func(string, map[string]any)) (map[string]any, error) {
	type indexed struct {
		index int
		item  map[string]any
	}
	var items []indexed
	var finalErr error
	err := IterSSE(resp.Body, func(ev SSEvent) error {
		if strings.TrimSpace(ev.Data) == "[DONE]" {
			return io.EOF
		}
		v, err := ParseJSON([]byte(ev.Data))
		if err != nil {
			return nil
		}
		d := asMap(v)
		if d == nil {
			return nil
		}
		kind := str(d["type"])
		if kind == "" {
			kind = ev.Event
		}
		if listener != nil {
			listener(kind, d)
		}
		switch kind {
		case "response.output_item.done":
			if item := asMap(d["item"]); item != nil {
				items = append(items, indexed{integer(d["output_index"]), item})
			}
		case "response.completed", "response.incomplete":
			final := copyMap(asMap(d["response"]))
			if final == nil {
				final = map[string]any{}
			}
			if len(items) > 0 {
				// stable sort by output_index
				out := make([]any, len(items))
				order := make([]int, len(items))
				for i := range order {
					order[i] = i
				}
				for i := 1; i < len(order); i++ {
					for j := i; j > 0 && items[order[j]].index < items[order[j-1]].index; j-- {
						order[j], order[j-1] = order[j-1], order[j]
					}
				}
				for i, o := range order {
					out[i] = items[o].item
				}
				final["output"] = out
			}
			finalErr = errDone(final)
			return io.EOF
		case "response.failed":
			errMap := asMap(asMap(d["response"])["error"])
			if errMap == nil {
				errMap = map[string]any{}
			}
			finalErr = &StreamFailure{Code: str(errMap["code"]), Body: joinJSON(map[string]any{"error": errMap})}
			return io.EOF
		case "error":
			code := str(d["code"])
			if code == "" {
				code = str(asMap(d["error"])["code"])
			}
			finalErr = &StreamFailure{Code: code, Body: ev.Data}
			return io.EOF
		}
		return nil
	})
	if finalErr != nil {
		if sf, ok := finalErr.(*StreamFailure); ok {
			return nil, sf
		}
		if respDone, ok := finalErr.(streamDone); ok {
			return respDone.body, nil
		}
	}
	if errors.Is(err, io.EOF) {
		return nil, &StreamInterrupted{msg: "the stream ended before response.completed"}
	}
	if err != nil {
		return nil, err
	}
	return nil, &StreamInterrupted{msg: "the stream ended before response.completed"}
}

// streamDone carries the assembled response through the scanner callback.
type streamDone struct{ body map[string]any }

func (s streamDone) Error() string { return "done" }

func errDone(body map[string]any) error { return streamDone{body: body} }

// CheckJSONReply validates a non-streamed reply that came with HTTP 200. Some services report failures in a 200 body,
// or a connection cut short leaves a body that parses but is not a finished response: an "error" body is a
// StreamFailure, anything complete does not accept is a StreamInterrupted, so the call is retried rather than a
// partial reply kept in the transcript.
func CheckJSONReply(data any, complete func(map[string]any) bool) (map[string]any, error) {
	m, ok := data.(map[string]any)
	if !ok {
		return nil, &StreamInterrupted{msg: "the API returned a value that is not a response object"}
	}
	if m["error"] != nil && m["error"] != false {
		errMap := asMap(m["error"])
		if errMap == nil {
			errMap = map[string]any{"message": str(m["error"])}
		}
		return nil, &StreamFailure{Code: orDefault(str(errMap["code"]), str(errMap["type"])),
			Body: joinJSON(map[string]any{"error": errMap})}
	}
	if !complete(m) {
		return nil, &StreamInterrupted{msg: "the API returned an unfinished response: " + clip(joinJSON(m), 500)}
	}
	return m, nil
}

// postJSON POSTs a JSON body; reads a stream when one was asked for, else JSON.
func postJSON(a *Agent, u string, headers map[string]string, body map[string]any,
	read func(*http.Response) (map[string]any, error)) (map[string]any, error) {
	raw, err := MarshalJSON(body)
	if err != nil {
		return nil, err
	}
	req, err := newHTTPRequest("POST", u, bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	if req.Header.Get("User-Agent") == "" {
		req.Header.Set("User-Agent", userAgent)
	}
	client := &http.Client{Timeout: responseTimeout(a)}
	resp, err := client.Do(req)
	if err != nil {
		return nil, unwrapURLError(err)
	}
	defer func() { _ = resp.Body.Close() }()
	a.setResponseStarted(true)
	if resp.StatusCode >= 400 {
		buf := new(bytes.Buffer)
		_, _ = io.Copy(buf, io.LimitReader(resp.Body, 8<<20))
		ra := retryAfterHeader(resp.Header.Get("Retry-After"))
		if ra == nil {
			ra = retryAfterHeader(resp.Header.Get("retry-after"))
		}
		return nil, &HTTPStatusError{Status: resp.StatusCode, Body: buf.String(), RetryAfter: ra}
	}
	ctype := resp.Header.Get("Content-Type")
	streamed := strings.Contains(ctype, "event-stream") || (truthy(body["stream"]) && !strings.Contains(ctype, "json"))
	if streamed {
		out, err := read(resp)
		if err != nil {
			if sf, ok := err.(*StreamFailure); ok && sf.RetryAfter == nil {
				sf.RetryAfter = retryAfterHeader(resp.Header.Get("Retry-After"))
			}
			return nil, err
		}
		return out, nil
	}
	buf := new(bytes.Buffer)
	_, _ = io.Copy(buf, io.LimitReader(resp.Body, 256<<20))
	v, err := ParseJSON(buf.Bytes())
	if err != nil {
		return nil, &JSONDecodeError{err: err}
	}
	if m, ok := v.(map[string]any); ok {
		return m, nil
	}
	return nil, &JSONDecodeError{err: errors.New("not a JSON object")}
}
