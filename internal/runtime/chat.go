package runtime

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"regexp"
	"strings"
)

var (
	interleavedHosts = []string{"deepseek.com", "moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com", "bigmodel.cn",
		"z.ai", "minimax.io", "minimax.cn", "minimaxi.com", "aliyuncs.com", "qwencloud.com"}
	interleavedRe = regexp.MustCompile(`(?i)^(?:deepseek-(?:reasoner|r\d|v3\.2|v[4-9]|flash)|kimi-k[2-9]|glm-(?:4\.[5-9]|[5-9])|` +
		`minimax-m[2-9]|qwen[3-9]|qwq)`)
	mistralModels = []string{"mistral", "codestral", "devstral", "ministral", "pixtral"}
)

// ChatProvider is OpenAI-compatible Chat Completions (OpenRouter, Gemini, DeepSeek, Kimi, Qwen, vLLM, Ollama, ...).
// The transcript is the `messages` list without the system message, which comes from prompt.md.
type ChatProvider struct {
	noStreamOptions bool //nolint:unused
}

func (p *ChatProvider) Name() string           { return ChatName }
func (p *ChatProvider) APIKeyEnv() string      { return "OPENAI_API_KEY" }
func (p *ChatProvider) DefaultAPIBase() string { return "" } // no default: set api_base for the service you use
func (p *ChatProvider) ImagePart() string      { return "an image_url part" }

func (p *ChatProvider) User(parts []map[string]any) map[string]any {
	allText := true
	for _, part := range parts {
		if str(part["type"]) != "input_text" {
			allText = false
			break
		}
	}
	if allText {
		var sb strings.Builder
		for _, part := range parts {
			sb.WriteString(str(part["text"]))
		}
		return map[string]any{"role": "user", "content": sb.String()}
	}
	var content []any
	for _, part := range parts {
		if str(part["type"]) == "input_image" {
			content = append(content, map[string]any{"type": "image_url", "image_url": map[string]any{"url": part["image_url"]}})
		} else {
			content = append(content, map[string]any{"type": "text", "text": str(part["text"])})
		}
	}
	return map[string]any{"role": "user", "content": content}
}

func (p *ChatProvider) Note(text string) map[string]any {
	return map[string]any{"role": "user", "content": text}
}

func (p *ChatProvider) AddNote(a *Agent, text string) { a.Items = append(a.Items, p.Note(text)) }

func (p *ChatProvider) ToolResult(callID, output string) map[string]any {
	return map[string]any{"role": "tool", "tool_call_id": callID, "content": output}
}

// PairCalls: missing tool messages go right after their assistant message, which must be followed by tool messages.
func (p *ChatProvider) PairCalls(items *[]map[string]any, text string) int {
	missing := map[string]bool{}
	for _, c := range p.OpenCalls(*items) {
		missing[c] = true
	}
	added := 0
	out := append([]map[string]any{}, (*items)...)
	for i := 0; i < len(out); {
		var ids []string
		if str(out[i]["role"]) == "assistant" {
			for _, c := range anySlice(out[i]["tool_calls"]) {
				ids = append(ids, str(asMap(c)["id"]))
			}
		}
		var new []map[string]any
		for _, c := range ids {
			if missing[c] {
				new = append(new, map[string]any{"role": "tool", "tool_call_id": c, "content": text})
			}
		}
		if len(new) > 0 {
			out = append(out[:i+1], append(new, out[i+1:]...)...)
			added += len(new)
			i += 1 + len(new)
			continue
		}
		i++
	}
	*items = out
	return added
}

func (p *ChatProvider) Digest(resp map[string]any, keepReasoning bool) ([]map[string]any, []ToolCall, string) {
	msg := asMap(resp["output"])
	if msg == nil {
		msg = map[string]any{"role": "assistant", "content": ""}
	} else {
		msg = copyMap(msg)
	}
	if !keepReasoning {
		for _, k := range []string{"reasoning_content", "reasoning", "reasoning_details"} {
			delete(msg, k)
		}
	}
	var calls []ToolCall
	for _, c := range anySlice(msg["tool_calls"]) {
		cm := asMap(c)
		fn := asMap(cm["function"])
		if fn == nil {
			fn = map[string]any{}
		}
		calls = append(calls, ToolCall{CallID: str(cm["id"]), Name: str(fn["name"]),
			Arguments: orDefault(str(fn["arguments"]), "{}")})
	}
	return []map[string]any{msg}, calls, textOf(msg["content"])
}

func (p *ChatProvider) OpenCalls(items []map[string]any) []string {
	answered := map[string]bool{}
	for _, i := range items {
		if str(i["role"]) == "tool" {
			answered[str(i["tool_call_id"])] = true
		}
	}
	var out []string
	for _, i := range items {
		if str(i["role"]) != "assistant" {
			continue
		}
		for _, c := range anySlice(i["tool_calls"]) {
			id := str(asMap(c)["id"])
			if !answered[id] {
				out = append(out, id)
			}
		}
	}
	return out
}

func (p *ChatProvider) StripImages(items []map[string]any) int {
	removed := 0
	for _, it := range items {
		content, ok := it["content"].([]any)
		if !ok {
			continue
		}
		var new []any
		for _, part := range content {
			pm := asMap(part)
			if pm != nil && imageTypes[str(pm["type"])] {
				removed++
				new = append(new, map[string]any{"type": "text", "text": imageRemoved})
			} else {
				new = append(new, part)
			}
		}
		it["content"] = new
	}
	return removed
}

func (p *ChatProvider) StripReasoning(items *[]map[string]any) int {
	removed := 0
	for _, it := range *items {
		for _, key := range []string{"reasoning_content", "reasoning", "reasoning_details"} {
			if has(it, key) {
				delete(it, key)
				removed++
			}
		}
	}
	return removed
}

func (p *ChatProvider) Tools(specs []map[string]any) []map[string]any {
	out := make([]map[string]any, 0, len(specs))
	for _, t := range specs {
		out = append(out, map[string]any{"type": "function", "function": map[string]any{
			"name": t["name"], "description": t["description"], "parameters": t["parameters"]}})
	}
	return out
}

// NormalizeImages repairs known image wrappers on send; the editable transcript keeps the original attachments.
func (p *ChatProvider) NormalizeImages(items []map[string]any) []map[string]any {
	image := func(block any) any {
		bm := asMap(block)
		if bm == nil || !imageTypes[str(bm["type"])] {
			return block
		}
		kind := str(bm["type"])
		raw := bm["image_url"]
		if kind == "image_url" {
			if rm := asMap(raw); rm != nil && str(rm["url"]) != "" {
				return block
			}
		}
		cache := map[string]any{}
		if has(bm, "cache_control") {
			cache["cache_control"] = bm["cache_control"]
		}
		detail := bm["detail"]
		if kind == "image" {
			source := asMap(bm["source"])
			raw = nil
			if ValidImageSource(source) {
				if str(source["type"]) == "url" {
					raw = source["url"]
				} else {
					raw = "data:" + str(source["media_type"]) + ";base64," + str(source["data"])
				}
			}
		}
		// Models sometimes paste an entire image block into its own image_url field.
		for {
			rm := asMap(raw)
			if rm == nil {
				break
			}
			if d := rm["detail"]; d != nil {
				detail = d
			}
			if str(rm["url"]) != "" {
				raw = rm["url"]
				break
			}
			raw = rm["image_url"]
		}
		if s, ok := raw.(string); ok && s != "" {
			u := map[string]any{"url": s}
			if d := str(detail); d == "auto" || d == "low" || d == "high" {
				u["detail"] = d
			}
			m := map[string]any{"type": "image_url", "image_url": u}
			for k, v := range cache {
				m[k] = v
			}
			return m
		}
		m := map[string]any{"type": "text", "text": "[harness] image not sent: missing or invalid image URL or source."}
		for k, v := range cache {
			m[k] = v
		}
		return m
	}
	out := make([]map[string]any, 0, len(items))
	for _, m := range items {
		content, ok := m["content"].([]any)
		if !ok {
			out = append(out, m)
			continue
		}
		mm := copyMap(m)
		var blocks []any
		for _, b := range content {
			blocks = append(blocks, image(b))
		}
		mm["content"] = blocks
		out = append(out, mm)
	}
	return out
}

func chatTarget(apiBase, model any) (host, raw, slug string) {
	if u, err := url.Parse(str(apiBase)); err == nil {
		host = strings.ToLower(u.Hostname())
	}
	raw = strings.ToLower(str(model))
	slug = raw
	if i := strings.LastIndex(slug, "/"); i >= 0 {
		slug = slug[i+1:]
	}
	if i := strings.Index(slug, "@"); i >= 0 {
		slug = slug[:i]
	}
	return host, raw, slug
}

func hostEndsWith(host string, suffixes ...string) bool {
	for _, s := range suffixes {
		if strings.HasSuffix(host, s) {
			return true
		}
	}
	return false
}

func slugHasPrefix(slug string, prefixes ...string) bool {
	for _, p := range prefixes {
		if strings.HasPrefix(slug, p) {
			return true
		}
	}
	return false
}

// chatSendsReasoning: (send_reasoning, fill_empty_on_tool_calls). DeepSeek, Moonshot/Kimi, Z.ai/GLM, MiniMax and
// Qwen expect earlier `reasoning_content` back during tool-call turns (DeepSeek and Kimi reject a missing field
// with HTTP 400); OpenRouter verifies `reasoning_details`. Generic compatible servers often reject unknown fields.
func chatSendsReasoning(setting, host, slug string, items []map[string]any) (bool, bool) {
	interleaved := hostEndsWith(host, interleavedHosts...) || interleavedRe.MatchString(slug)
	if !interleaved {
		for _, i := range items {
			if has(i, "reasoning_details") {
				interleaved = true
				break
			}
		}
	}
	fillEmpty := hostEndsWith(host, "deepseek.com", "moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com", "bigmodel.cn", "z.ai") ||
		regexpMatch(`^(?:deepseek-(?:reasoner|r\d|v[4-9])|kimi-k[2-9]|glm-)`, slug)
	switch {
	case setting == "on" || setting == "true" || setting == "always" || setting == "1":
		return true, fillEmpty
	case setting == "off" || setting == "false" || setting == "never" || setting == "0":
		return false, false
	}
	return interleaved || strings.Contains(host, "openrouter.ai"), fillEmpty
}

var chatEffortRegexps = map[string]*regexp.Regexp{
	"glm53": regexp.MustCompile(`glm-(?:5\.[3-9]|[6-9])`),
}

func regexpMatch(pattern, s string) bool {
	re, ok := chatEffortRegexps[pattern]
	if !ok {
		re = regexp.MustCompile(pattern)
		chatEffortRegexps[pattern] = re
	}
	return re.MatchString(s)
}

// chatEffort uses the provider's field names without changing effort levels. request_extra overrides these fields.
func chatEffort(effort, host, slug string) map[string]any {
	if effort == "" {
		return nil
	}
	off := effort == "none" || effort == "off"
	switch {
	case strings.Contains(host, "openrouter.ai"):
		e := effort
		if off {
			e = "none"
		}
		return map[string]any{"reasoning": map[string]any{"effort": e}}
	case strings.HasSuffix(host, ".mistral.ai") && strings.HasPrefix(slug, "deepseek-v4"):
		e := effort
		if off {
			e = "none"
		}
		return map[string]any{"reasoning_effort": e}
	case strings.HasSuffix(host, "deepseek.com") || slugHasPrefix(slug, "deepseek-reasoner", "deepseek-v3.2", "deepseek-v4"):
		if off {
			return map[string]any{"thinking": map[string]any{"type": "disabled"}}
		}
		out := map[string]any{"thinking": map[string]any{"type": "enabled"}}
		if slugHasPrefix(slug, "deepseek-v4", "deepseek-flash") {
			out["reasoning_effort"] = effort
		}
		return out
	case hostEndsWith(host, "moonshot.ai", "moonshot.cn", "kimi.ai", "kimi.com") || slugHasPrefix(slug, "kimi-k2", "kimi-k3"):
		switch {
		case strings.HasPrefix(slug, "kimi-k3"):
			if off {
				return nil
			}
			return map[string]any{"reasoning_effort": effort}
		case strings.HasPrefix(slug, "kimi-k2.7"):
			return map[string]any{"thinking": map[string]any{"type": "enabled"}}
		case slugHasPrefix(slug, "kimi-k2.5", "kimi-k2.6"):
			t := "enabled"
			if off {
				t = "disabled"
			}
			return map[string]any{"thinking": map[string]any{"type": t}}
		}
		return nil
	case hostEndsWith(host, "bigmodel.cn", "z.ai") || slugHasPrefix(slug, "glm-4.5", "glm-4.6", "glm-4.7", "glm-5"):
		if regexpMatch(`glm-(?:5\.[3-9]|[6-9])`, slug) { // GLM-5.3 and later always think; disabled -> error
			if off {
				return map[string]any{"thinking": map[string]any{"type": "enabled"}}
			}
			return map[string]any{"thinking": map[string]any{"type": "enabled"}, "reasoning_effort": effort}
		}
		if strings.HasPrefix(slug, "glm-5.2") && !off {
			return map[string]any{"thinking": map[string]any{"type": "enabled"}, "reasoning_effort": effort}
		}
		t := "enabled"
		if off {
			t = "disabled"
		}
		return map[string]any{"thinking": map[string]any{"type": t}}
	case slug == "minimax-m4" && (host == "api.minimax.io" || host == "api.minimax.cn" || host == "api.minimaxi.com"):
		switch effort {
		case "low", "medium", "high", "xhigh", "max":
			return map[string]any{"reasoning_effort": effort}
		}
		return nil
	case hostEndsWith(host, "minimax.io", "minimax.cn", "minimaxi.com") || slugHasPrefix(slug, "minimax-m2", "minimax-m3"):
		if strings.HasPrefix(slug, "minimax-m3.1") { // always thinks, low to max; disabled/none -> 400
			if off {
				return nil
			}
			return map[string]any{"reasoning_effort": effort}
		}
		if strings.HasPrefix(slug, "minimax-m3") {
			t := "adaptive"
			if off {
				t = "disabled"
			}
			return map[string]any{"thinking": map[string]any{"type": t}}
		}
		return nil // MiniMax-M2.x always thinks
	case hostEndsWith(host, "aliyuncs.com", "qwencloud.com"):
		if off {
			return map[string]any{"enable_thinking": false}
		}
		out := map[string]any{"enable_thinking": true}
		if slugHasPrefix(slug, "qwen3.8", "qwen4") {
			out["reasoning_effort"] = effort
		}
		return out
	case strings.HasSuffix(host, "mistral.ai") || slugHasPrefix(slug, "mistral-large-4", "mistral-medium-26", "mistral-medium-3"):
		switch {
		case strings.HasPrefix(slug, "mistral-large-4"):
			if off {
				return nil
			}
			return map[string]any{"reasoning_effort": effort}
		case slugHasPrefix(slug, "mistral-medium-26", "mistral-medium-3"):
			e := effort
			if off {
				e = "none"
			}
			return map[string]any{"reasoning_effort": e}
		}
		return nil
	case strings.HasSuffix(host, "groq.com") && slugHasPrefix(slug, "gpt-oss", "qwen3"):
		if off {
			if strings.HasPrefix(slug, "qwen3") {
				return map[string]any{"reasoning_effort": "none"}
			}
			return nil
		}
		return map[string]any{"reasoning_effort": effort}
	case strings.Contains(host, "generativelanguage.googleapis.com") ||
		slugHasPrefix(slug, "gemini-2.5", "gemini-3", "gemini-4", "o1", "o3", "o4", "gpt-5", "gpt-6", "grok-3-mini", "grok-4", "qwen3", "qwen4"):
		if off && strings.Contains(host, "generativelanguage.googleapis.com") {
			return nil
		}
		return map[string]any{"reasoning_effort": effort}
	}
	return nil
}

// mistralID makes a tool-call ID Mistral accepts (alphanumeric, short), deterministically per original.
func mistralID(raw string, mapping map[string]string) string {
	if s, ok := mapping[raw]; ok {
		return s
	}
	clean := keepAlnum(raw)
	digest := sha256Hex([]byte(raw))
	cand := ""
	if len(clean) >= 9 {
		cand = clean[:9]
	} else {
		cand = (clean + digest)[:9]
	}
	if cand == "" {
		cand = "call00001"
	}
	used := map[string]bool{}
	for _, v := range mapping {
		used[v] = true
	}
	for used[cand] {
		cand = sha256Hex([]byte(cand + "x"))[:9]
	}
	mapping[raw] = cand
	return cand
}

func keepAlnum(s string) string {
	var sb strings.Builder
	for _, c := range s {
		if c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' {
			sb.WriteRune(c)
		}
	}
	return sb.String()
}

// mergeStreamList accumulates streamed indexed dicts (such as OpenRouter reasoning_details).
func mergeStreamList(acc []map[string]any, incoming any) []map[string]any {
	for _, item := range anySlice(incoming) {
		im := asMap(item)
		if im == nil {
			continue
		}
		idx := integer(im["index"])
		if idx >= 0 && idx < len(acc) && str(acc[idx]["type"]) == str(im["type"]) {
			cur := acc[idx]
			for k, v := range im {
				if sv, ok := v.(string); ok && (k == "text" || k == "summary" || k == "data" || k == "signature") {
					cur[k] = str(cur[k]) + sv
				} else if v != nil {
					cur[k] = v
				}
			}
		} else {
			acc = append(acc, copyMap(im))
		}
	}
	return acc
}

// chatMarkAnthropicCache: OpenRouter forwards Anthropic cache_control breakpoints on anthropic/* models.
func chatMarkAnthropicCache(messages []map[string]any) []map[string]any {
	out := make([]map[string]any, len(messages))
	copy(out, messages)
	targets := []int{0}
	if len(out) > 1 {
		targets = append(targets, len(out)-1)
	}
	for _, idx := range targets {
		switch c := out[idx]["content"].(type) {
		case string:
			if c != "" {
				m := copyMap(out[idx])
				m["content"] = []any{map[string]any{"type": "text", "text": c, "cache_control": map[string]any{"type": "ephemeral"}}}
				out[idx] = m
			}
		case []any:
			if len(c) > 0 {
				if last := asMap(c[len(c)-1]); last != nil && !has(last, "cache_control") {
					blocks := append([]any{}, c...)
					nl := copyMap(last)
					nl["cache_control"] = map[string]any{"type": "ephemeral"}
					blocks[len(blocks)-1] = nl
					m := copyMap(out[idx])
					m["content"] = blocks
					out[idx] = m
				}
			}
		}
	}
	return out
}

// Body is the request body.
func (p *ChatProvider) Body(a *Agent) map[string]any {
	cfg := a.Cfg
	host, raw, slug := chatTarget(cfg["api_base"], cfg["model"])
	setting := str(cfg["send_reasoning"])
	if setting == "" {
		setting = "auto"
	}
	sendReasoning, fillEmpty := chatSendsReasoning(setting, host, slug, a.Items)
	mistral := strings.HasSuffix(host, "mistral.ai") || slugHasPrefix(slug, mistralModels...)
	idMap := map[string]string{}
	messages := []map[string]any{{"role": "system", "content": a.Prompt}}
	for _, it := range p.NormalizeImages(a.Items) {
		role := str(it["role"])
		switch {
		case role == "assistant":
			m := it
			if !sendReasoning {
				m = copyMap(it)
				for _, k := range []string{"reasoning_content", "reasoning", "reasoning_details"} {
					delete(m, k)
				}
			}
			hasReasoning := str(m["reasoning_content"]) != "" || m["reasoning"] != nil || m["reasoning_details"] != nil
			if m["content"] == nil && !has(m, "tool_calls") && !(sendReasoning && hasReasoning) {
				continue // nothing to send (a cut-off reply); most APIs reject it
			}
			if m["content"] == nil {
				m["content"] = "" // several OpenAI-compatible gateways reject null assistant content
			}
			if sendReasoning && fillEmpty && has(m, "tool_calls") && !has(m, "reasoning_content") {
				m["reasoning_content"] = str(m["reasoning"])
			}
			if mistral && has(m, "tool_calls") {
				var tcs []any
				for _, tc := range anySlice(m["tool_calls"]) {
					tcm := copyMap(asMap(tc))
					tcm["id"] = mistralID(str(tcm["id"]), idMap)
					tcs = append(tcs, tcm)
				}
				m["tool_calls"] = tcs
			}
			messages = append(messages, m)
		case role == "tool" && mistral:
			m := copyMap(it)
			m["tool_call_id"] = mistralID(str(it["tool_call_id"]), idMap)
			messages = append(messages, m)
		default:
			if mistral && role == "user" && len(messages) > 0 && str(messages[len(messages)-1]["role"]) == "tool" {
				messages = append(messages, map[string]any{"role": "assistant", "content": "Done."})
			}
			// A tool result the model wrote as content parts is refused by a gateway that wants a string there;
			// the transcript keeps what the model wrote.
			if role == "tool" {
				m := copyMap(it)
				m["content"] = plainContent(it["content"])
				messages = append(messages, m)
			} else {
				messages = append(messages, it)
			}
		}
	}
	if strings.Contains(host, "openrouter.ai") && (strings.Contains(raw, "anthropic/") || strings.HasPrefix(slug, "claude-")) {
		messages = chatMarkAnthropicCache(messages)
	}
	stream := true
	if v, ok := cfg["stream"]; ok && v != nil {
		stream = truthy(v)
	}
	body := map[string]any{"model": Deployment(str(cfg["model"]), asMap(cfg["accounts"])),
		"messages": mapsToAny(messages), "tools": mapsToAny(p.Tools(a.providerTools())), "stream": stream}
	if stream && !a.noStreamOptions {
		body["stream_options"] = map[string]any{"include_usage": true}
	}
	if truthy(cfg["max_output_tokens"]) {
		key := "max_tokens"
		if slugHasPrefix(slug, "o1", "o3", "o4", "gpt-5", "gpt-6") {
			key = "max_completion_tokens"
		}
		body[key] = integer(cfg["max_output_tokens"])
	}
	for k, v := range chatEffort(str(cfg["reasoning_effort"]), host, slug) {
		body[k] = v
	}
	for k, v := range asMap(cfg["request_extra"]) { // explicit user fields always win
		body[k] = v
	}
	return body
}

func (p *ChatProvider) Send(a *Agent, token, kind string) (map[string]any, error) {
	if str(a.Cfg["api_base"]) == "" {
		return nil, &HTTPStatusError{Status: 400, Body: joinJSON(map[string]any{"error": map[string]any{
			"message": "openai-chat needs api_base, e.g. https://openrouter.ai/api/v1"}})}
	}
	headers := map[string]string{"Content-Type": "application/json"}
	if token != "" {
		headers["Authorization"] = "Bearer " + token
	}
	if u, err := url.Parse(str(a.Cfg["api_base"])); err == nil && strings.Contains(strings.ToLower(u.Hostname()), "openrouter.ai") {
		headers["x-session-id"] = UUIDForm(str(a.Meta["session_id"]))
	}
	u := strings.TrimRight(str(a.Cfg["api_base"]), "/") + "/chat/completions"
	body := p.Body(a)
	a.Sending(body, "messages", nil)
	a.setResponseStarted(false)
	out, err := postJSON(a, u, headers, body, func(resp *http.Response) (map[string]any, error) {
		return p.ReadStream(resp, a)
	})
	if err != nil {
		if httpErr, ok := err.(*HTTPStatusError); ok && httpErr.Status == 400 &&
			strings.Contains(httpErr.Body, "stream_options") && has(body, "stream_options") {
			a.noStreamOptions = true
			body = p.Body(a)
			a.Sending(body, "messages", nil)
			out, err = postJSON(a, u, headers, body, func(resp *http.Response) (map[string]any, error) {
				return p.ReadStream(resp, a)
			})
		} else {
			return nil, err
		}
		if err != nil {
			return nil, err
		}
	}
	if has(out, "output") && has(out, "usage") { // assembled by ReadStream
		return out, nil
	}
	// A service that ignored "stream" answers with one JSON response, which must be a finished one.
	m, err := CheckJSONReply(out, func(d map[string]any) bool {
		choices := mapsFromAny(d["choices"])
		if len(choices) == 0 {
			return false
		}
		return has(choices[0], "message") && choices[0]["finish_reason"] != nil
	})
	if err != nil {
		return nil, err
	}
	return p.FromJSON(m), nil
}

// FromJSON normalizes a non-streamed completion.
func (p *ChatProvider) FromJSON(data map[string]any) map[string]any {
	var choice map[string]any
	if choices := mapsFromAny(data["choices"]); len(choices) > 0 {
		choice = choices[0]
	} else {
		choice = map[string]any{}
	}
	msg := asMap(choice["message"])
	if msg == nil {
		msg = map[string]any{}
	}
	out := map[string]any{"role": "assistant", "content": orDefault(str(msg["content"]), "")}
	if msg["tool_calls"] != nil {
		out["tool_calls"] = msg["tool_calls"]
	}
	if str(msg["reasoning_content"]) != "" || msg["reasoning"] != nil {
		out["reasoning_content"] = orDefault(str(msg["reasoning_content"]), str(msg["reasoning"]))
	}
	if msg["reasoning_details"] != nil {
		out["reasoning_details"] = msg["reasoning_details"]
	}
	finish := str(choice["finish_reason"])
	resp := map[string]any{"output": out, "usage": ChatUsage(asMap(data["usage"])), "model": data["model"],
		"status": "completed", "refusal": nil, "incomplete_details": nil}
	if finish == "length" {
		resp["status"] = "incomplete"
		resp["incomplete_details"] = map[string]any{"reason": "length"}
	}
	if truthy(msg["refusal"]) || finish == "content_filter" {
		resp["refusal"] = map[string]any{"type": "refusal"}
	}
	return resp
}

// ChatUsage normalizes a usage object to the Responses shape.
func ChatUsage(u map[string]any) map[string]any {
	if u == nil {
		u = map[string]any{}
	}
	details := asMap(u["prompt_tokens_details"])
	if details == nil {
		details = map[string]any{}
	}
	cached := integer(details["cached_tokens"])
	if cached == 0 {
		cached = integer(u["prompt_cache_hit_tokens"])
	}
	out := map[string]any{
		"input_tokens":          integer(u["prompt_tokens"]),
		"input_tokens_details":  map[string]any{"cached_tokens": cached, "cache_write_tokens": integer(details["cache_write_tokens"])},
		"output_tokens":         integer(u["completion_tokens"]),
		"output_tokens_details": map[string]any{"reasoning_tokens": integer(asMap(u["completion_tokens_details"])["reasoning_tokens"])},
	}
	switch c := u["cost"].(type) {
	case json.Number:
		out["cost_usd"] = num(c)
	case float64:
		out["cost_usd"] = c
	}
	return out
}

// ReadStream assembles a streamed completion into the normalized response.
func (p *ChatProvider) ReadStream(resp *http.Response, a *Agent) (map[string]any, error) {
	content, reasoning, model, finish := "", "", any(nil), any(nil)
	var reasoningDetails []map[string]any
	calls := map[int]map[string]any{}
	var usage map[string]any
	done, startedReasoning, refused := false, false, false
	err := IterSSE(resp.Body, func(ev SSEvent) error {
		if strings.TrimSpace(ev.Data) == "[DONE]" {
			done = true
			return errStop
		}
		v, err := ParseJSON([]byte(ev.Data))
		if err != nil {
			return nil
		}
		chunk := asMap(v)
		if chunk == nil {
			return nil
		}
		if chunk["error"] != nil && chunk["error"] != false {
			errMap := asMap(chunk["error"])
			if errMap == nil {
				errMap = map[string]any{"message": str(chunk["error"])}
			}
			return &StreamFailure{Code: orDefault(str(errMap["code"]), str(errMap["type"])),
				Body: joinJSON(map[string]any{"error": errMap})}
		}
		if chunk["model"] != nil {
			model = chunk["model"]
		}
		if chunk["usage"] != nil {
			usage = asMap(chunk["usage"])
		}
		for _, choice := range mapsFromAny(chunk["choices"]) {
			delta := asMap(choice["delta"])
			if delta == nil {
				delta = map[string]any{}
			}
			refused = refused || truthy(delta["refusal"])
			if delta["reasoning_details"] != nil {
				reasoningDetails = mergeStreamList(reasoningDetails, delta["reasoning_details"])
			}
			piece := str(delta["reasoning_content"])
			if piece == "" {
				piece = str(delta["reasoning"])
			}
			if piece != "" {
				if !startedReasoning {
					startedReasoning = true
					a.OnStream("response.reasoning_summary_part.added", map[string]any{})
				}
				reasoning += piece
				a.OnStream("response.reasoning_summary_text.delta", map[string]any{"delta": piece})
			}
			if d := str(delta["content"]); d != "" {
				content += d
				a.OnStream("response.output_text.delta", map[string]any{"delta": d})
			}
			for _, tc := range mapsFromAny(delta["tool_calls"]) {
				idx := integer(tc["index"])
				if idx == 0 && !has(tc, "index") {
					idx = len(calls)
				}
				slot, ok := calls[idx]
				if !ok {
					slot = map[string]any{"id": nil, "type": "function", "function": map[string]any{"name": "", "arguments": ""}}
					calls[idx] = slot
				}
				if tc["id"] != nil {
					slot["id"] = tc["id"]
				}
				fn := asMap(tc["function"])
				if fn == nil {
					fn = map[string]any{}
				}
				f := asMap(slot["function"])
				f["name"] = str(f["name"]) + str(fn["name"])
				f["arguments"] = str(f["arguments"]) + str(fn["arguments"])
				// Keep vendor tool-call fields (e.g. Gemini's extra_content.google.thought_signature).
				for k, v := range tc {
					if k == "index" || k == "id" || k == "type" || k == "function" || v == nil {
						continue
					}
					if vm, ok := v.(map[string]any); ok {
						if cur, ok := slot[k].(map[string]any); ok {
							merged := copyMap(cur)
							for kk, vv := range vm {
								merged[kk] = vv
							}
							slot[k] = merged
							continue
						}
					}
					slot[k] = v
				}
			}
			if choice["finish_reason"] != nil {
				finish = choice["finish_reason"]
			}
		}
		return nil
	})
	if err != nil && err != errStop {
		return nil, err
	}
	if !done && finish == nil {
		return nil, &StreamInterrupted{msg: "the stream ended before its final chunk"}
	}
	if startedReasoning {
		a.OnStream("response.reasoning_summary_part.done", map[string]any{})
	}
	a.OnStream("response.output_item.done", map[string]any{})
	a.OnStream("response.completed", map[string]any{})
	msg := map[string]any{"role": "assistant", "content": content}
	if content == "" && len(calls) > 0 {
		msg["content"] = nil
	}
	if len(calls) > 0 {
		idxs := make([]int, 0, len(calls))
		for i := range calls {
			idxs = append(idxs, i)
		}
		sortInts(idxs)
		var tcs []any
		for n, i := range idxs {
			c := calls[i]
			if c["id"] == nil {
				c["id"] = fmt.Sprintf("call_%d", n)
			}
			tcs = append(tcs, c)
		}
		msg["tool_calls"] = tcs
	}
	if reasoning != "" {
		msg["reasoning_content"] = reasoning
	}
	if len(reasoningDetails) > 0 {
		msg["reasoning_details"] = mapsToAny(reasoningDetails)
	}
	resp2 := map[string]any{"output": msg, "usage": ChatUsage(usage), "model": model, "status": "completed",
		"refusal": nil, "incomplete_details": nil}
	if str(finish) == "length" {
		resp2["status"] = "incomplete"
		resp2["incomplete_details"] = map[string]any{"reason": "length"}
	}
	if refused || str(finish) == "content_filter" {
		resp2["refusal"] = map[string]any{"type": "refusal"}
	}
	return resp2, nil
}

var errStop = &stopError{}

type stopError struct{}

func (*stopError) Error() string { return "stop" }

func sortInts(s []int) {
	for i := 1; i < len(s); i++ {
		for j := i; j > 0 && s[j] < s[j-1]; j-- {
			s[j], s[j-1] = s[j-1], s[j]
		}
	}
}
