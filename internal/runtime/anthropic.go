package runtime

import (
	"bufio"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// Claude through the Messages API, over plain HTTPS with server-sent events (no SDK). The transcript is the
// `messages` list (assistant turns are kept exactly as returned, thinking blocks and signatures included).

const (
	anthropicMaxTokens   = 128000 // max_output_tokens null = the model's maximum
	anthropicCachePoints = 4      // the API's limit per request, the top-level automatic breakpoint included
)

// systemMessages: models that take mid-conversation system messages; the others get harness notes as user text.
var systemMessages = []string{"claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-sonnet-5-5",
	"claude-haiku-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-mythos"}

var noAdaptiveThinking = []string{"claude-haiku-4-5", "claude-sonnet-4-5", "claude-opus-4-5", "claude-opus-4-1",
	"claude-opus-4-0", "claude-sonnet-4-0", "claude-3"}

// AnthropicProvider implements Provider for the Anthropic Messages API.
type AnthropicProvider struct{}

func (p *AnthropicProvider) Name() string           { return AnthropicName }
func (p *AnthropicProvider) APIKeyEnv() string      { return "ANTHROPIC_API_KEY" }
func (p *AnthropicProvider) DefaultAPIBase() string { return "https://api.anthropic.com" }
func (p *AnthropicProvider) ImagePart() string      { return "an image block" }

func takesSystem(model string) bool {
	name := strings.ToLower(ClaudeName(model))
	for _, s := range systemMessages {
		if strings.HasPrefix(name, s) {
			return true
		}
	}
	return regexp.MustCompile(`^claude-(?:opus|sonnet|haiku|fable)-(?:[6-9]|\d{2,})`).MatchString(name)
}

func (p *AnthropicProvider) User(parts []map[string]any) map[string]any {
	var content []any
	for _, part := range parts {
		if str(part["type"]) == "input_image" {
			if media, data, ok := dataURL(str(part["image_url"])); ok {
				content = append(content, map[string]any{"type": "image",
					"source": map[string]any{"type": "base64", "media_type": media, "data": data}})
				continue
			}
		}
		content = append(content, map[string]any{"type": "text", "text": str(part["text"])})
	}
	return map[string]any{"role": "user", "content": content}
}

func (p *AnthropicProvider) Note(text string) map[string]any {
	// A text block after the tool results, earlier copies left in place: append-only, so later thinking stays valid.
	return map[string]any{"role": "user", "content": []any{map[string]any{"type": "text", "text": text}}}
}

// AddNote: a mid-conversation system message where the model takes one: only after a user message (one right after
// a system message is merged into it). Anywhere else the note is user text.
func (p *AnthropicProvider) AddNote(a *Agent, text string) {
	items := a.Items
	last := map[string]any{}
	if len(items) > 0 {
		last = items[len(items)-1]
	}
	system := takesSystem(str(a.Cfg["model"]))
	switch {
	case system && str(last["role"]) == "system":
		if s, ok := last["content"].(string); ok {
			last["content"] = s + "\n" + text
		} else {
			a.Items = append(a.Items, p.Note(text))
		}
	case system && str(last["role"]) == "user":
		a.Items = append(a.Items, map[string]any{"role": "system", "content": text})
	default:
		a.Items = append(a.Items, p.Note(text))
	}
}

// PairCalls: missing results go in a user message right after their assistant message (the API merges it with the
// user message that follows, so the tool_result blocks come first, as they must).
func (p *AnthropicProvider) PairCalls(items *[]map[string]any, text string) int {
	missing := map[string]bool{}
	for _, c := range p.OpenCalls(*items) {
		missing[c] = true
	}
	added := 0
	out := append([]map[string]any{}, (*items)...)
	for i := 0; i < len(out); {
		var ids []string
		if str(out[i]["role"]) == "assistant" {
			for _, b := range mapsFromAny(out[i]["content"]) {
				if str(b["type"]) == "tool_use" {
					ids = append(ids, str(b["id"]))
				}
			}
		}
		var blocks []any
		for _, t := range ids {
			if missing[t] {
				blocks = append(blocks, map[string]any{"type": "tool_result", "tool_use_id": t, "content": text, "is_error": true})
			}
		}
		if len(blocks) > 0 {
			out = append(out[:i+1], append([]map[string]any{{"role": "user", "content": blocks}}, out[i+1:]...)...)
			added += len(blocks)
			i += 2
			continue
		}
		i++
	}
	*items = out
	return added
}

// CachePoints: messages that get an explicit prompt-cache breakpoint: where each of the last three requests ended.
// The top-level automatic breakpoint caches every request whole, but a read only finds an entry written at an
// earlier breakpoint within about 20 blocks. When the transcript is edited near its end, the last request's entry
// no longer matches, so a breakpoint where each earlier request ended leaves an entry from before the edit.
func (p *AnthropicProvider) CachePoints(ends []int, messages []map[string]any) []int {
	cacheable := func(m map[string]any) bool {
		c := mapsFromAny(m["content"])
		if str(m["role"]) != "user" && str(m["role"]) != "assistant" || len(c) == 0 {
			return false
		}
		last := c[len(c)-1]
		if str(last["type"]) == "thinking" || str(last["type"]) == "redacted_thinking" {
			return false
		}
		if str(last["type"]) == "text" && str(last["text"]) == "" {
			return false
		}
		return !has(last, "cache_control")
	}
	used := 0
	for _, m := range messages {
		for _, b := range mapsFromAny(m["content"]) {
			if has(b, "cache_control") {
				used++
			}
		}
	}
	var points []int
	seen := map[int]bool{}
	sorted := append([]int{}, ends...)
	sortIntsDesc(sorted)
	for _, end := range sorted {
		if seen[end] {
			continue
		}
		seen[end] = true
		if len(points) >= anthropicCachePoints-1-used {
			break
		}
		i := min(end-1, len(messages)-2) // the final message has the automatic breakpoint
		for i >= 0 && !cacheable(messages[i]) {
			i--
		}
		if i >= 0 && !intIn(points, i) {
			points = append(points, i)
		}
	}
	sortInts(points)
	return points
}

func intIn(s []int, v int) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

func sortIntsDesc(s []int) {
	sortInts(s)
	for i, j := 0, len(s)-1; i < j; i, j = i+1, j-1 {
		s[i], s[j] = s[j], s[i]
	}
}

func (p *AnthropicProvider) ToolResult(callID, output string) map[string]any {
	return map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "tool_result", "tool_use_id": callID, "content": output}}}
}

func (p *AnthropicProvider) Digest(resp map[string]any, keepReasoning bool) ([]map[string]any, []ToolCall, string) {
	var blocks []map[string]any
	for _, b := range mapsFromAny(resp["output"]) {
		if !keepReasoning && (str(b["type"]) == "thinking" || str(b["type"]) == "redacted_thinking") {
			continue
		}
		clean := map[string]any{}
		for k, v := range b {
			if v != nil {
				clean[k] = v
			}
		}
		blocks = append(blocks, clean)
	}
	text := ""
	for _, b := range blocks {
		if str(b["type"]) == "text" {
			text += str(b["text"])
		}
	}
	var calls []ToolCall
	cut := str(resp["stop_reason"]) == "max_tokens" || str(resp["stop_reason"]) == "refusal"
	for _, b := range blocks {
		if str(b["type"]) == "tool_use" {
			call := ToolCall{CallID: str(b["id"]), Name: str(b["name"]), Arguments: joinJSON(b["input"])}
			if cut {
				call.Invalid = "the response was cut off before this call was complete; it was not run"
			}
			calls = append(calls, call)
		}
	}
	if len(blocks) == 0 {
		return nil, calls, text
	}
	return []map[string]any{{"role": "assistant", "content": mapsToAny(blocks)}}, calls, text
}

func (p *AnthropicProvider) OpenCalls(items []map[string]any) []string {
	answered := map[string]bool{}
	for _, i := range items {
		if str(i["role"]) != "user" {
			continue
		}
		for _, b := range mapsFromAny(i["content"]) {
			if str(b["type"]) == "tool_result" {
				answered[str(b["tool_use_id"])] = true
			}
		}
	}
	var out []string
	for _, i := range items {
		if str(i["role"]) != "assistant" {
			continue
		}
		for _, b := range mapsFromAny(i["content"]) {
			if str(b["type"]) == "tool_use" && !answered[str(b["id"])] {
				out = append(out, str(b["id"]))
			}
		}
	}
	return out
}

func (p *AnthropicProvider) StripImages(items []map[string]any) int {
	removed := 0
	var clean func(content []map[string]any) []any
	clean = func(content []map[string]any) []any {
		var out []any
		for _, b := range content {
			switch {
			case str(b["type"]) == "image":
				removed++
				out = append(out, map[string]any{"type": "text", "text": imageRemoved})
			case str(b["type"]) == "tool_result" && has(b, "content"):
				if _, isList := b["content"].([]any); isList {
					m := copyMap(b)
					m["content"] = clean(mapsFromAny(b["content"]))
					out = append(out, m)
					continue
				}
				out = append(out, b)
			default:
				out = append(out, b)
			}
		}
		return out
	}
	for _, it := range items {
		if _, isList := it["content"].([]any); isList {
			it["content"] = clean(mapsFromAny(it["content"]))
		}
	}
	return removed
}

func (p *AnthropicProvider) StripReasoning(items *[]map[string]any) int {
	removed := 0
	for _, it := range *items {
		if str(it["role"]) != "assistant" {
			continue
		}
		content := mapsFromAny(it["content"])
		var kept []map[string]any
		for _, b := range content {
			if str(b["type"]) != "thinking" && str(b["type"]) != "redacted_thinking" {
				kept = append(kept, b)
			}
		}
		removed += len(content) - len(kept)
		it["content"] = mapsToAny(kept)
	}
	return removed
}

func (p *AnthropicProvider) Tools(specs []map[string]any) []map[string]any {
	// Streamed requests: tool inputs (patches can be long) stream as generated; they are validated before running.
	out := make([]map[string]any, 0, len(specs))
	for _, t := range specs {
		out = append(out, map[string]any{"name": t["name"], "description": t["description"],
			"input_schema": t["parameters"], "eager_input_streaming": true})
	}
	return out
}

// sendable: what of the transcript can go out; the transcript itself keeps everything. The API rejects a thinking
// block without its signature (a reply cut off mid-thinking), redacted thinking without data and an empty text
// block, and a message left with no content; any of them would fail every later request of the session.
func (p *AnthropicProvider) sendable(items []map[string]any) []map[string]any {
	ok := func(b map[string]any) bool {
		switch str(b["type"]) {
		case "thinking":
			return str(b["signature"]) != ""
		case "redacted_thinking":
			return str(b["data"]) != ""
		case "text":
			return str(b["text"]) != ""
		}
		return true
	}
	var out []map[string]any
	for _, m := range items {
		if c, isList := m["content"].([]any); isList {
			content := mapsFromAny(c)
			var kept []map[string]any
			for _, b := range content {
				if ok(b) {
					kept = append(kept, b)
				}
			}
			if len(kept) == 0 {
				continue
			}
			if len(kept) != len(content) {
				mm := copyMap(m)
				mm["content"] = mapsToAny(kept)
				m = mm
			}
		} else if m["content"] == nil || m["content"] == "" {
			continue
		}
		out = append(out, m)
	}
	return out
}

// ValidImageSource checks the source schema, not the payload: existing API-native images keep their bytes and URLs.
func ValidImageSource(source map[string]any) bool {
	if source == nil {
		return false
	}
	if str(source["type"]) == "url" {
		return str(source["url"]) != ""
	}
	media := str(source["media_type"])
	return str(source["type"]) == "base64" &&
		(media == "image/png" || media == "image/jpeg" || media == "image/gif" || media == "image/webp") &&
		str(source["data"]) != ""
}

// materializeImages resolves local image blocks only on the wire, so a bad attachment cannot poison later turns.
func (p *AnthropicProvider) materializeImages(items []map[string]any, workdir string) []map[string]any {
	image := func(block map[string]any) map[string]any {
		if ValidImageSource(asMap(block["source"])) {
			return block
		}
		cache := map[string]any{}
		if has(block, "cache_control") {
			cache["cache_control"] = block["cache_control"]
		}
		unavailable := func(reason string) map[string]any {
			return map[string]any{"type": "text", "text": "[harness] image not sent: " + reason, "cache_control": cache["cache_control"]}
		}
		raw, _ := block["path"].(string)
		if raw == "" {
			return unavailable("missing or invalid source and no local image path.")
		}
		if strings.ContainsRune(raw, 0) {
			return unavailable("local image path contains a NUL byte.")
		}
		path := expandHome(raw)
		if !filepath.IsAbs(path) {
			path = filepath.Join(workdir, path)
		}
		st, err := os.Stat(path)
		if err != nil || !st.Mode().IsRegular() {
			return unavailable(fmt.Sprintf("%q does not exist or is not a regular file.", raw))
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return unavailable(fmt.Sprintf("could not read %q: %v", raw, err))
		}
		mime := ImageMime(data[:min(12, len(data))])
		if mime == "" {
			return unavailable(fmt.Sprintf("%q is not a supported PNG, JPEG, GIF or WEBP image.", raw))
		}
		m := map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": mime,
			"data": base64.StdEncoding.EncodeToString(data)}}
		for k, v := range cache {
			m[k] = v
		}
		return m
	}
	var content func(blocks []map[string]any) []any
	content = func(blocks []map[string]any) []any {
		var out []any
		for _, b := range blocks {
			switch {
			case str(b["type"]) == "image":
				out = append(out, image(b))
			case str(b["type"]) == "tool_result" && has(b, "content"):
				if _, isList := b["content"].([]any); isList {
					m := copyMap(b)
					m["content"] = content(mapsFromAny(b["content"]))
					out = append(out, m)
					continue
				}
				out = append(out, b)
			default:
				out = append(out, b)
			}
		}
		return out
	}
	out := make([]map[string]any, 0, len(items))
	for _, m := range items {
		if _, isList := m["content"].([]any); isList {
			mm := copyMap(m)
			mm["content"] = content(mapsFromAny(m["content"]))
			out = append(out, mm)
		} else {
			out = append(out, m)
		}
	}
	return out
}

func expandHome(p string) string {
	if strings.HasPrefix(p, "~/") {
		if h, err := os.UserHomeDir(); err == nil {
			return filepath.Join(h, p[2:])
		}
	}
	return p
}

// Params is the Messages API request body.
func (p *AnthropicProvider) Params(a *Agent) map[string]any {
	cfg := a.Cfg
	model := str(cfg["model"])
	old := slugHasPrefix(strings.ToLower(ClaudeName(model)), noAdaptiveThinking...)
	maxTokens := anthropicMaxTokens
	if old {
		maxTokens = 64000
	}
	if truthy(cfg["max_output_tokens"]) {
		maxTokens = integer(cfg["max_output_tokens"])
	}
	messages := p.materializeImages(p.sendable(a.Items), orDefault(str(cfg["workdir"]), "/app"))
	system := takesSystem(model)
	// A system message must precede an assistant message or end the list. One that does not (the person's next
	// message, or an item the model appended to its transcript, follows it), and every one on a model that takes
	// none, goes as user text on the wire; the transcript keeps it as it is.
	wire := make([]map[string]any, 0, len(messages))
	for i, m := range messages {
		if str(m["role"]) == "system" && !(system && (i+1 == len(messages) || str(messages[i+1]["role"]) == "assistant")) {
			mm := copyMap(m)
			mm["role"] = "user"
			m = mm
		}
		wire = append(wire, m)
	}
	params := map[string]any{
		"model": Deployment(model, asMap(cfg["accounts"])), "max_tokens": maxTokens, "system": a.Prompt,
		"messages": mapsToAny(wire), "tools": mapsToAny(p.Tools(a.providerTools())),
		"cache_control": map[string]any{"type": "ephemeral"},
	}
	effort := orDefault(str(cfg["reasoning_effort"]), "medium")
	switch {
	case !old && (effort == "none" || effort == "off"): // Claude has no "none" effort: thinking is turned off instead
		params["thinking"] = map[string]any{"type": "disabled"}
	case !old:
		thinking := map[string]any{"type": "adaptive"}
		if str(cfg["reasoning_summary"]) != "" {
			thinking["display"] = "summarized"
		}
		params["thinking"] = thinking
		params["output_config"] = map[string]any{"effort": effort}
	}
	if v, ok := cfg["parallel_tool_calls"]; ok && v != nil && !truthy(v) {
		params["tool_choice"] = map[string]any{"type": "auto", "disable_parallel_tool_use": true}
	}
	return params
}

func (p *AnthropicProvider) Send(a *Agent, token, kind string) (map[string]any, error) {
	if token == "" {
		return nil, &HTTPStatusError{Status: 401, Body: joinJSON(map[string]any{"error": map[string]any{
			"type": "authentication_error", "message": "set " + orDefault(str(a.Cfg["api_key_env"]), p.APIKeyEnv())}})}
	}
	params := p.Params(a)
	points := p.CachePoints(a.requestEnds, mapsFromAny(params["messages"]))
	a.Sending(params, "messages", points)
	wire := params
	if len(points) > 0 {
		wire = copyMap(params)
		wire["messages"] = mapsToAny(markCachePoints(mapsFromAny(params["messages"]), points))
	}
	wire["stream"] = true
	headers := map[string]string{"Content-Type": "application/json", "Accept": "text/event-stream",
		"anthropic-version": "2023-06-01", "Authorization": "Bearer " + token,
		"User-Agent": userAgent}
	u := strings.TrimRight(orDefault(str(a.Cfg["api_base"]), p.DefaultAPIBase()), "/") + "/v1/messages"
	a.setResponseStarted(false)
	a.lastTransport = "http"
	raw, err := MarshalJSON(wire)
	if err != nil {
		return nil, err
	}
	req, err := newHTTPRequest("POST", u, strings.NewReader(string(raw)))
	if err != nil {
		return nil, err
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	client := &http.Client{Timeout: 0} // the stream reader enforces the idle timeout
	resp, err := client.Do(req)
	if err != nil {
		return nil, unwrapURLError(err)
	}
	defer func() { _ = resp.Body.Close() }()
	a.setResponseStarted(true)
	if resp.StatusCode >= 400 {
		buf := new(strings.Builder)
		_, _ = io.Copy(buf, io.LimitReader(resp.Body, 8<<20))
		ra := retryAfterHeader(resp.Header.Get("Retry-After"))
		return nil, &HTTPStatusError{Status: resp.StatusCode, Body: buf.String(), RetryAfter: ra}
	}
	idle := responseTimeout(a)
	body := newIdleReader(resp.Body, idle)
	msg, err := readAnthropicStream(bufio.NewReaderSize(body, 64*1024), a)
	if err != nil {
		return nil, err
	}
	if msg == nil || str(msg["stop_reason"]) == "" {
		// A stream cut before message_delta/message_stop (a dropped connection, a proxy that closes cleanly on an
		// upstream failure) yields a message with no stop reason, often a thinking block without its signature. It
		// is not a reply; retry rather than keep it.
		if err := a.CheckCancel(); err != nil {
			return nil, err
		}
		return nil, &StreamInterrupted{msg: "the stream ended before message_stop (no stop_reason)"}
	}
	a.requestEnds = append(a.requestEnds, len(mapsFromAny(params["messages"])))
	if len(a.requestEnds) > 3 {
		a.requestEnds = a.requestEnds[len(a.requestEnds)-3:]
	}
	u2 := asMap(msg["usage"])
	if u2 == nil {
		u2 = map[string]any{}
	}
	read, written := integer(u2["cache_read_input_tokens"]), integer(u2["cache_creation_input_tokens"])
	stop := str(msg["stop_reason"])
	var details any
	if stop == "max_tokens" || stop == "refusal" || stop == "model_context_window_exceeded" {
		details = map[string]any{"reason": stop}
		if sd := asMap(msg["stop_details"]); sd != nil {
			details = map[string]any{"reason": stop, "stop_details": sd}
		}
	}
	var refusal any
	if stop == "refusal" {
		refusal = asMap(msg["stop_details"])
		if refusal == nil {
			refusal = map[string]any{"type": "refusal"}
		}
	}
	status := "completed"
	if stop == "max_tokens" || stop == "model_context_window_exceeded" {
		status = "incomplete"
	}
	return map[string]any{"output": msg["content"], "model": msg["model"], "stop_reason": stop, "status": status,
		"incomplete_details": details, "refusal": refusal, "input_transformations": msg["input_transformations"],
		"usage": map[string]any{"input_tokens": integer(u2["input_tokens"]) + read + written,
			"input_tokens_details":  map[string]any{"cached_tokens": read, "cache_write_tokens": written},
			"output_tokens":         integer(u2["output_tokens"]),
			"output_tokens_details": map[string]any{"reasoning_tokens": 0}}}, nil
}

// readAnthropicStream assembles a streamed Messages API response into the final message.
func readAnthropicStream(r io.Reader, a *Agent) (map[string]any, error) {
	msg := map[string]any{"role": "assistant", "content": []any{}}
	blocks := map[int]map[string]any{}
	kinds := map[int]string{}
	var blockErr error
	err := IterSSE(r, func(ev SSEvent) error {
		v, err := ParseJSON([]byte(ev.Data))
		if err != nil {
			return nil
		}
		d := asMap(v)
		if d == nil {
			return nil
		}
		t := orDefault(str(d["type"]), ev.Event)
		switch t {
		case "message_start":
			if m := asMap(d["message"]); m != nil {
				for k, v := range m {
					if k != "content" {
						msg[k] = v
					}
				}
			}
		case "content_block_start":
			idx := integer(d["index"])
			cb := asMap(d["content_block"])
			if cb == nil {
				cb = map[string]any{}
			}
			blocks[idx] = copyMap(cb)
			kinds[idx] = str(cb["type"])
			if str(cb["type"]) == "thinking" {
				a.OnStream("response.reasoning_summary_part.added", map[string]any{})
			}
		case "content_block_delta":
			idx := integer(d["index"])
			delta := asMap(d["delta"])
			b := blocks[idx]
			if b == nil {
				b = map[string]any{}
				blocks[idx] = b
			}
			switch str(delta["type"]) {
			case "text_delta":
				b["text"] = str(b["text"]) + str(delta["text"])
				a.OnStream("response.output_text.delta", map[string]any{"delta": str(delta["text"])})
			case "thinking_delta":
				b["thinking"] = str(b["thinking"]) + str(delta["thinking"])
				a.OnStream("response.reasoning_summary_text.delta", map[string]any{"delta": str(delta["thinking"])})
			case "input_json_delta":
				b["_input"] = str(b["_input"]) + str(delta["partial_json"])
			case "signature_delta":
				b["signature"] = str(b["signature"]) + str(delta["signature"])
			default:
				_ = a.CheckCancel()
			}
		case "content_block_stop":
			idx := integer(d["index"])
			if kinds[idx] == "thinking" {
				a.OnStream("response.reasoning_summary_part.done", map[string]any{})
			} else {
				a.OnStream("response.output_item.done", map[string]any{})
			}
		case "message_delta":
			if delta := asMap(d["delta"]); delta != nil {
				for k, v := range delta {
					msg[k] = v
				}
			}
			if usage := asMap(d["usage"]); usage != nil {
				cur := asMap(msg["usage"])
				if cur == nil {
					cur = map[string]any{}
				}
				for k, v := range usage {
					cur[k] = v
				}
				msg["usage"] = cur
			}
		case "message_stop":
			a.OnStream("response.completed", map[string]any{})
			return errStop
		case "error":
			errMap := asMap(d["error"])
			if errMap == nil {
				errMap = map[string]any{"message": str(d["message"])}
			}
			blockErr = &StreamFailure{Code: orDefault(str(errMap["type"]), str(errMap["code"])),
				Body: joinJSON(map[string]any{"error": errMap})}
			return errStop
		case "ping":
		default:
			_ = a.CheckCancel()
		}
		return nil
	})
	if blockErr != nil {
		return nil, blockErr
	}
	if err != nil && err != errStop {
		if errors.Is(err, io.EOF) {
			return msg, nil
		}
		return nil, err
	}
	// assemble content in index order
	idxs := make([]int, 0, len(blocks))
	for i := range blocks {
		idxs = append(idxs, i)
	}
	sortInts(idxs)
	content := make([]any, 0, len(idxs))
	for _, i := range idxs {
		b := blocks[i]
		if raw := str(b["_input"]); raw != "" {
			var inp any
			if err := json.Unmarshal([]byte(raw), &inp); err == nil {
				b["input"] = inp
			} else {
				b["input"] = map[string]any{}
			}
			delete(b, "_input")
		}
		if b["input"] == nil && str(b["type"]) == "tool_use" {
			b["input"] = map[string]any{}
		}
		content = append(content, b)
	}
	msg["content"] = content
	return msg, nil
}

// idleReader fails a read that makes no progress for the idle timeout, like a socket timeout on the stream.
type idleReader struct {
	r       io.Reader
	idle    time.Duration
	timer   *time.Timer
	stopped chan struct{}
	err     error
	mu      chan struct{}
}

func newIdleReader(r io.Reader, idle time.Duration) *idleReader {
	ir := &idleReader{r: r, idle: idle, stopped: make(chan struct{}), mu: make(chan struct{}, 1)}
	ir.mu <- struct{}{}
	return ir
}

func (ir *idleReader) Read(p []byte) (int, error) {
	type result struct {
		n   int
		err error
	}
	res := make(chan result, 1)
	go func() {
		n, err := ir.r.Read(p)
		res <- result{n, err}
	}()
	timer := time.NewTimer(ir.idle)
	defer timer.Stop()
	select {
	case r := <-res:
		return r.n, r.err
	case <-timer.C:
		return 0, &StreamInterrupted{msg: "the service did not answer in time"}
	}
}
