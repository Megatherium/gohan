package runtime

import (
	"net/http"
	"strings"
)

// ResponsesProvider is the OpenAI Responses API (also the ChatGPT sign-in route). The transcript is the `input`
// item list.
type ResponsesProvider struct{}

func (p *ResponsesProvider) Name() string           { return ResponsesName }
func (p *ResponsesProvider) APIKeyEnv() string      { return "OPENAI_API_KEY" }
func (p *ResponsesProvider) DefaultAPIBase() string { return "https://api.openai.com/v1" }
func (p *ResponsesProvider) ImagePart() string      { return "an input_image part" }

func (p *ResponsesProvider) User(parts []map[string]any) map[string]any {
	return map[string]any{"type": "message", "role": "user", "content": mapsToAny(parts)}
}

func (p *ResponsesProvider) Note(text string) map[string]any {
	return map[string]any{"type": "message", "role": "developer",
		"content": []any{map[string]any{"type": "input_text", "text": text}}}
}

func (p *ResponsesProvider) AddNote(a *Agent, text string) { a.Items = append(a.Items, p.Note(text)) }

// PairCalls gives each call without a result an error output, placed after the run of calls and outputs it belongs to.
func (p *ResponsesProvider) PairCalls(items *[]map[string]any, text string) int {
	have := map[string]bool{}
	for _, it := range *items {
		if str(it["type"]) == "function_call_output" {
			have[str(it["call_id"])] = true
		}
	}
	var out []map[string]any
	var pending []string
	added := 0
	all := append(append([]map[string]any{}, *items...), map[string]any{})
	for _, it := range all {
		if len(pending) > 0 && str(it["type"]) != "function_call" && str(it["type"]) != "function_call_output" {
			for _, c := range pending {
				out = append(out, map[string]any{"type": "function_call_output", "call_id": c, "output": text})
			}
			added += len(pending)
			pending = nil
		}
		if len(it) > 0 {
			out = append(out, it)
		}
		if str(it["type"]) == "function_call" && !have[str(it["call_id"])] {
			pending = append(pending, str(it["call_id"]))
		}
	}
	*items = out
	return added
}

func (p *ResponsesProvider) ToolResult(callID, output string) map[string]any {
	return map[string]any{"type": "function_call_output", "call_id": callID, "output": output}
}

func (p *ResponsesProvider) Digest(resp map[string]any, keepReasoning bool) ([]map[string]any, []ToolCall, string) {
	var kept []map[string]any
	text := ""
	var calls []ToolCall
	for _, it := range mapsFromAny(resp["output"]) {
		t := str(it["type"])
		switch {
		case t == "reasoning":
			if keepReasoning && str(it["encrypted_content"]) != "" {
				m := map[string]any{}
				for _, k := range []string{"type", "id", "summary", "encrypted_content", "content"} {
					if v, ok := it[k]; ok {
						m[k] = v
					}
				}
				kept = append(kept, m)
			}
		case t == "message" && str(it["role"]) == "user": // steered in mid-turn: the person's words
			kept = append(kept, it)
		case t == "message":
			kept = append(kept, map[string]any{"type": "message", "role": orDefault(str(it["role"]), "assistant"),
				"id": it["id"], "content": it["content"]})
			text += textOf(it["content"])
		case t == "function_call":
			m := map[string]any{}
			for _, k := range []string{"type", "id", "call_id", "name", "arguments"} {
				if v, ok := it[k]; ok {
					m[k] = v
				}
			}
			kept = append(kept, m)
			calls = append(calls, ToolCall{CallID: str(it["call_id"]), Name: str(it["name"]),
				Arguments: orDefault(str(it["arguments"]), "{}")})
		default:
			kept = append(kept, it)
		}
	}
	return kept, calls, text
}

func (p *ResponsesProvider) OpenCalls(items []map[string]any) []string {
	answered := map[string]bool{}
	for _, i := range items {
		if str(i["type"]) == "function_call_output" {
			answered[str(i["call_id"])] = true
		}
	}
	var out []string
	for _, i := range items {
		if str(i["type"]) == "function_call" && !answered[str(i["call_id"])] {
			out = append(out, str(i["call_id"]))
		}
	}
	return out
}

func (p *ResponsesProvider) StripImages(items []map[string]any) int { return StripImageParts(items) }

func (p *ResponsesProvider) StripReasoning(items *[]map[string]any) int {
	return StripReasoningItems(items)
}

func (p *ResponsesProvider) Tools(specs []map[string]any) []map[string]any { return specs }

// Output items go back without their IDs: with store=false nothing refers to them, and an upstream that pools
// connections rejects an ID minted on another connection ("input item ID does not belong to this connection").
var responsesUnsentID = map[string]bool{"message": true, "reasoning": true, "function_call": true}

// sendable: what of the transcript can go out. With store=false a reasoning item verifies only by its encrypted
// content, so one without it (cut off, or written by hand) would fail every later request; it stays in the transcript.
func (p *ResponsesProvider) sendable(items []map[string]any) []map[string]any {
	var out []map[string]any
	for _, it := range items {
		if str(it["type"]) == "reasoning" && str(it["encrypted_content"]) == "" {
			continue
		}
		out = append(out, it)
	}
	return out
}

// Body is the request body.
func (p *ResponsesProvider) Body(a *Agent, plan bool) map[string]any {
	cfg := a.Cfg
	var items []map[string]any
	for _, it := range p.sendable(a.Items) {
		if responsesUnsentID[str(it["type"])] && has(it, "id") {
			m := copyMap(it)
			delete(m, "id")
			items = append(items, m)
		} else {
			items = append(items, it)
		}
	}
	effort := orDefault(str(cfg["reasoning_effort"]), "medium")
	body := map[string]any{
		"model": Deployment(str(cfg["model"]), asMap(cfg["accounts"])), "instructions": a.Prompt,
		"input": mapsToAny(items), "tools": mapsToAny(a.providerTools()),
		"parallel_tool_calls": truthy(cfg["parallel_tool_calls"]),
		"reasoning":           map[string]any{"effort": effort},
		"store":               false, "include": []any{"reasoning.encrypted_content"},
		"stream": truthy(cfg["stream"]) || plan, // a ChatGPT sign-in requires streaming
	}
	if cfg["service_tier"] != nil {
		body["service_tier"] = cfg["service_tier"]
	}
	if rs := str(cfg["reasoning_summary"]); rs != "" {
		body["reasoning"] = map[string]any{"effort": effort, "summary": rs}
	}
	if truthy(cfg["prompt_cache_key"]) {
		body["prompt_cache_key"] = a.Meta["session_id"]
	}
	if truthy(cfg["max_output_tokens"]) && !plan { // rejected with a ChatGPT sign-in
		body["max_output_tokens"] = integer(cfg["max_output_tokens"])
	}
	return body
}

func (p *ResponsesProvider) Send(a *Agent, token, kind string) (map[string]any, error) {
	cfg := a.Cfg
	body := p.Body(a, kind == "chatgpt")
	headers := map[string]string{"Content-Type": "application/json"}
	if token != "" {
		headers["Authorization"] = "Bearer " + token
	}
	if truthy(cfg["prompt_cache_key"]) {
		// Session affinity. Without this header the ChatGPT sign-in route sent each call to a different cache.
		headers["session_id"] = UUIDForm(str(a.Meta["session_id"]))
	}
	u := strings.TrimRight(str(cfg["api_base"]), "/") + "/responses"
	a.Sending(body, "input", nil)
	a.setResponseStarted(false)
	a.lastTransport = "http"
	out, err := postJSON(a, u, headers, body, func(resp *http.Response) (map[string]any, error) {
		return readStream(resp, a.OnStream)
	})
	if err != nil {
		return nil, err
	}
	// readStream returns only a completed or incomplete response; a service that ignored "stream" (or a JSON route)
	// answers with one object, which must be one too.
	return CheckJSONReply(out, func(d map[string]any) bool {
		_, isList := d["output"].([]any)
		return (str(d["status"]) == "completed" || str(d["status"]) == "incomplete") && (isList || d["output"] == nil)
	})
}
