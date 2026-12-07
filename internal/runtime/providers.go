package runtime

// Model providers: how the transcript is sent to an API and how the reply is added back to it.
//
// Each provider keeps the transcript in its own API's native format, so what the model edits in transcript.json is
// what is sent. The agent loop only uses the Provider interface:
//
//	ImagePart()               what an image is called in this API's transcript format (fills {image_part})
//	User(parts)               a user message from Responses-style parts (input_text / input_image)
//	Note(text)                a harness note or status line; AddNote(a, text) appends one where the API allows
//	ToolResult(callID, text)  the result of one tool call
//	Digest(resp)              (items to append, tool calls, reply text) from a normalized response
//	OpenCalls(items)          call IDs that have no result yet (after an interrupt)
//	PairCalls(items, text)    give every call without a result an error result in place (after a crash)
//	StripImages / StripReasoning(items)   recoveries after the API rejects an image or a reasoning item
//	Send(a, token, kind)      one model call; returns the normalized response or an error
//
// A normalized response is a map with "output" (provider-native output), "usage" in the Responses shape
// (input_tokens incl. cached, input_tokens_details.cached_tokens / cache_write_tokens, output_tokens), "status"
// ("completed" or "incomplete"), "incomplete_details" and "model".

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"

	"gohan/internal/auth"
)

const (
	CopilotName   = "copilot"
	ResponsesName = "openai-responses"
	AnthropicName = "anthropic"
	ChatName      = "openai-chat"
	imageRemoved  = "[harness] an attached image was removed because the API rejected it as invalid image data]"
	otherURLImage = "[harness] an image that was not inline data was left out when the transcript changed format"
)

// FormatName is the display name of an API.
func FormatName(provider string) string {
	switch provider {
	case ResponsesName:
		return "OpenAI Responses"
	case AnthropicName:
		return "Anthropic Messages"
	case ChatName:
		return "Chat Completions"
	}
	return provider
}

// Provider is one API the transcript can be sent to.
type Provider interface {
	Name() string
	APIKeyEnv() string
	DefaultAPIBase() string
	ImagePart() string

	User(parts []map[string]any) map[string]any
	Note(text string) map[string]any
	AddNote(a *Agent, text string)
	ToolResult(callID, output string) map[string]any
	PairCalls(items *[]map[string]any, text string) int
	Digest(resp map[string]any, keepReasoning bool) ([]map[string]any, []ToolCall, string)
	OpenCalls(items []map[string]any) []string
	StripImages(items []map[string]any) int
	StripReasoning(items *[]map[string]any) int
	Tools(specs []map[string]any) []map[string]any
	Send(a *Agent, token, kind string) (map[string]any, error)
}

// ProviderNames lists the providers.
var ProviderNames = []string{ResponsesName, AnthropicName, ChatName}

// GetProvider returns the provider by name (nil or "" = openai-responses).
func GetProvider(name *string) Provider {
	n := ResponsesName
	if name != nil && *name != "" {
		n = *name
	}
	switch n {
	case ResponsesName:
		return &ResponsesProvider{}
	case AnthropicName:
		return &AnthropicProvider{}
	case ChatName:
		return &ChatProvider{}
	}
	panic(fmt.Sprintf("unknown provider %q; choose one of %s", n, strings.Join(ProviderNames, ", ")))
}

// APIKey is the key named by envName: from the environment, else the one saved with `gohan login <provider>`.
func APIKey(envName string) string { return auth.APIKey(envName) }

// ---- shared helpers ------------------------------------------------------------------------------------------------ //

// dataURL splits a data: URL into (media type, base64 data).
func dataURL(u string) (string, string, bool) {
	if !strings.HasPrefix(u, "data:") || !strings.Contains(u, ";base64,") {
		return "", "", false
	}
	head, data, _ := strings.Cut(strings.TrimPrefix(u, "data:"), ";base64,")
	return head, data, true
}

// textOf flattens content parts (text / output_text) to a string.
func textOf(parts any) string {
	if s, ok := parts.(string); ok {
		return s
	}
	var sb strings.Builder
	for _, p := range anySlice(parts) {
		if pm := asMap(p); pm != nil && (str(pm["type"]) == "text" || str(pm["type"]) == "output_text") {
			sb.WriteString(str(pm["text"]))
		}
	}
	return sb.String()
}

// plainContent is the text of a message content whatever shape it is in.
func plainContent(content any) string {
	if s, ok := content.(string); ok {
		return s
	}
	var sb strings.Builder
	for _, p := range anySlice(content) {
		if pm := asMap(p); pm != nil && textTypes[str(pm["type"])] {
			sb.WriteString(str(pm["text"]))
		}
	}
	return sb.String()
}

// Deployment is the name a request carries for model. accounts maps a gateway prefix to one account behind it;
// LiteLLM names that deployment <prefix without its dash>/<model>@<account>: {"gw-": "team-a"} sends gw-gpt-6-astra
// as gw/gpt-6-astra@team-a.
func Deployment(model string, accounts map[string]any) string {
	keys := mapKeys(accounts)
	sortStrings(keys)
	for _, prefix := range keys {
		account := str(accounts[prefix])
		if prefix != "" && account != "" && strings.HasPrefix(model, prefix) && len(model) > len(prefix) {
			return strings.TrimRight(prefix, "-") + "/" + model[len(prefix):] + "@" + account
		}
	}
	return model
}

// ClaudeName is the Claude model name inside a gateway's (my-gateway-claude-opus-5-5 -> claude-opus-5-5).
func ClaudeName(model string) string {
	if i := strings.Index(model, "claude-"); i >= 0 {
		return model[i:]
	}
	return model
}

// ---- conversions between the three transcript formats -------------------------------------------------------------- //

var anthropicToolIDRe = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)

// anthropicID: Anthropic rejects tool_use IDs outside ^[a-zA-Z0-9_-]{1,64}$ (Responses IDs may have | or be longer).
func anthropicID(raw string, mapping map[string]string) string {
	if s, ok := mapping[raw]; ok {
		return s
	}
	if anthropicToolIDRe.MatchString(raw) {
		used := false
		for _, v := range mapping {
			if v == raw {
				used = true
				break
			}
		}
		if !used {
			mapping[raw] = raw
			return raw
		}
	}
	stem := nonWordRe.ReplaceAllString(raw, "_")
	if len(stem) > 48 {
		stem = stem[:48]
	}
	stem = strings.Trim(stem, "_")
	if stem == "" {
		stem = "call"
	}
	cand := stem + "_" + sha256Hex([]byte(raw))[:12]
	if len(cand) > 64 {
		cand = cand[:64]
	}
	mapping[raw] = cand
	return cand
}

var nonWordRe = regexp.MustCompile(`[^a-zA-Z0-9_-]`)

// anthropicParts converts Responses-style parts into Messages API blocks.
func anthropicParts(content any) []map[string]any {
	if s, ok := content.(string); ok {
		if s == "" {
			return nil
		}
		return []map[string]any{{"type": "text", "text": s}}
	}
	var out []map[string]any
	for _, p := range anySlice(content) {
		pm := asMap(p)
		if pm == nil {
			continue
		}
		switch t := str(pm["type"]); {
		case textTypes[t] && str(pm["text"]) != "":
			out = append(out, map[string]any{"type": "text", "text": pm["text"]})
		case t == "refusal" && str(pm["refusal"]) != "":
			out = append(out, map[string]any{"type": "text", "text": pm["refusal"]})
		case t == "input_image" || t == "image_url":
			url := pm["image_url"]
			if um := asMap(url); um != nil {
				url = um["url"]
			}
			if media, data, ok := dataURL(str(url)); ok {
				out = append(out, map[string]any{"type": "image",
					"source": map[string]any{"type": "base64", "media_type": media, "data": data}})
			} else {
				out = append(out, map[string]any{"type": "text", "text": otherURLImage})
			}
		}
	}
	return out
}

// ToAnthropic converts a Responses transcript into Messages API messages. Encrypted reasoning only works for the
// model that wrote it, so it is left out; calls and their outputs become tool_use / tool_result blocks.
func ToAnthropic(items []map[string]any) []map[string]any {
	out := []map[string]any{}
	idMap := map[string]string{}
	push := func(role string, blocks []map[string]any) {
		if len(blocks) == 0 {
			return
		}
		if role == "assistant" && len(out) > 0 && str(out[len(out)-1]["role"]) == "assistant" {
			existing := anySlice(out[len(out)-1]["content"])
			out[len(out)-1]["content"] = append(existing, mapsToAny(blocks)...)
		} else {
			out = append(out, map[string]any{"role": role, "content": mapsToAny(blocks)})
		}
	}
	for _, it := range items {
		t, role := str(it["type"]), str(it["role"])
		switch {
		case t == "function_call":
			var inp map[string]any
			_ = json.Unmarshal([]byte(orDefault(str(it["arguments"]), "{}")), &inp)
			if inp == nil {
				inp = map[string]any{}
			}
			push("assistant", []map[string]any{{"type": "tool_use", "id": anthropicID(str(it["call_id"]), idMap),
				"name": it["name"], "input": inp}})
		case t == "function_call_output":
			o := it["output"]
			content := ""
			if s, ok := o.(string); ok {
				content = s
			} else if parts := anthropicParts(o); len(parts) > 0 {
				content = joinJSON(parts)
			}
			push("user", []map[string]any{{"type": "tool_result", "tool_use_id": anthropicID(str(it["call_id"]), idMap),
				"content": content}})
		case t == "reasoning":
			continue
		case role == "developer" || role == "system":
			out = append(out, map[string]any{"role": "system", "content": plainContent(it["content"])})
		case role == "user" || role == "assistant":
			push(role, anthropicParts(it["content"]))
		}
	}
	return out
}

// responsesParts converts Messages/Chat blocks into Responses-style parts.
func responsesParts(blocks []map[string]any) []map[string]any {
	var out []map[string]any
	for _, b := range blocks {
		t := str(b["type"])
		switch {
		case textTypes[t] && str(b["text"]) != "":
			out = append(out, map[string]any{"type": "input_text", "text": b["text"]})
		case t == "image":
			src := asMap(b["source"])
			if src != nil && str(src["type"]) == "base64" {
				out = append(out, map[string]any{"type": "input_image",
					"image_url": "data:" + str(src["media_type"]) + ";base64," + str(src["data"])})
			} else {
				out = append(out, map[string]any{"type": "input_text", "text": otherURLImage})
			}
		case t == "image_url":
			url := b["image_url"]
			if um := asMap(url); um != nil {
				url = um["url"]
			}
			if str(url) != "" {
				out = append(out, map[string]any{"type": "input_image", "image_url": str(url)})
			}
		case t == "input_image" && str(b["image_url"]) != "":
			out = append(out, map[string]any{"type": "input_image", "image_url": str(b["image_url"])})
		}
	}
	return out
}

// ToResponses converts a Messages API transcript into Responses items. Thinking blocks only verify for the model
// that wrote them, so they are left out; an image inside a tool result follows the output as a user message.
func ToResponses(items []map[string]any) []map[string]any {
	out := []map[string]any{}
	for _, it := range items {
		role, c := str(it["role"]), it["content"]
		if role == "system" {
			out = append(out, map[string]any{"type": "message", "role": "developer",
				"content": []any{map[string]any{"type": "input_text", "text": plainContent(c)}}})
			continue
		}
		var blocks []map[string]any
		if s, ok := c.(string); ok {
			blocks = []map[string]any{{"type": "text", "text": s}}
		} else {
			blocks = mapsFromAny(c)
		}
		switch role {
		case "assistant":
			var texts []map[string]any
			flush := func() {
				if len(texts) > 0 {
					out = append(out, map[string]any{"type": "message", "role": "assistant", "content": mapsToAny(texts)})
					texts = nil
				}
			}
			for _, b := range blocks {
				if str(b["type"]) == "text" && str(b["text"]) != "" {
					texts = append(texts, map[string]any{"type": "output_text", "text": b["text"]})
				} else if str(b["type"]) == "tool_use" {
					flush()
					inp := b["input"]
					if inp == nil {
						inp = map[string]any{}
					}
					out = append(out, map[string]any{"type": "function_call", "call_id": b["id"], "name": b["name"],
						"arguments": joinJSON(inp)})
				}
			}
			flush()
		case "user":
			var parts []map[string]any
			for _, b := range blocks {
				if str(b["type"]) == "tool_result" {
					rc := b["content"]
					text := ""
					if s, ok := rc.(string); ok {
						text = s
					} else {
						text = plainContent(rc)
					}
					out = append(out, map[string]any{"type": "function_call_output", "call_id": b["tool_use_id"],
						"output": text})
					var images []map[string]any
					for _, p := range responsesParts(mapsFromAny(rc)) {
						if str(p["type"]) == "input_image" {
							images = append(images, p)
						}
					}
					if len(images) > 0 {
						out = append(out, map[string]any{"type": "message", "role": "user", "content": mapsToAny(images)})
					}
				} else {
					parts = append(parts, responsesParts([]map[string]any{b})...)
				}
			}
			if len(parts) > 0 {
				out = append(out, map[string]any{"type": "message", "role": "user", "content": mapsToAny(parts)})
			}
		}
	}
	return out
}

// ResponsesToChat converts a Responses transcript into Chat Completions messages (encrypted reasoning dropped).
func ResponsesToChat(items []map[string]any) []map[string]any {
	out := []map[string]any{}
	chat := &ChatProvider{}
	for _, it := range items {
		t, role := str(it["type"]), str(it["role"])
		switch {
		case t == "reasoning":
			continue
		case t == "function_call":
			call := map[string]any{"id": it["call_id"], "type": "function",
				"function": map[string]any{"name": orDefault(str(it["name"]), ""), "arguments": orDefault(str(it["arguments"]), "{}")}}
			if len(out) > 0 && str(out[len(out)-1]["role"]) == "assistant" {
				tcs := append(anySlice(out[len(out)-1]["tool_calls"]), call)
				out[len(out)-1]["tool_calls"] = tcs
			} else {
				out = append(out, map[string]any{"role": "assistant", "content": "", "tool_calls": []any{call}})
			}
		case t == "function_call_output":
			o := it["output"]
			content := ""
			if s, ok := o.(string); ok {
				content = s
			} else {
				content = plainContent(o)
			}
			out = append(out, map[string]any{"role": "tool", "tool_call_id": it["call_id"], "content": content})
		case role == "developer" || role == "system":
			out = append(out, chat.Note(plainContent(it["content"])))
		case role == "user":
			c := it["content"]
			if s, ok := c.(string); ok {
				out = append(out, map[string]any{"role": "user", "content": s})
			} else {
				out = append(out, chat.User(responsesParts(mapsFromAny(c))))
			}
		case role == "assistant":
			if text := plainContent(it["content"]); text != "" {
				if len(out) > 0 && str(out[len(out)-1]["role"]) == "assistant" && !has(out[len(out)-1], "tool_calls") {
					out[len(out)-1]["content"] = str(out[len(out)-1]["content"]) + text
				} else {
					out = append(out, map[string]any{"role": "assistant", "content": text})
				}
			}
		}
	}
	return out
}

// ChatToResponses converts a Chat Completions transcript into Responses items (vendor reasoning fields left out).
func ChatToResponses(items []map[string]any) []map[string]any {
	out := []map[string]any{}
	for _, it := range items {
		role, c := str(it["role"]), it["content"]
		switch role {
		case "system", "developer":
			out = append(out, map[string]any{"type": "message", "role": "developer",
				"content": []any{map[string]any{"type": "input_text", "text": plainContent(c)}}})
		case "user":
			var parts []map[string]any
			if s, ok := c.(string); ok {
				parts = []map[string]any{{"type": "input_text", "text": s}}
			} else {
				parts = responsesParts(mapsFromAny(c))
			}
			if len(parts) > 0 {
				out = append(out, map[string]any{"type": "message", "role": "user", "content": mapsToAny(parts)})
			}
		case "assistant":
			if text := plainContent(c); text != "" {
				out = append(out, map[string]any{"type": "message", "role": "assistant",
					"content": []any{map[string]any{"type": "output_text", "text": text}}})
			}
			for _, tc := range anySlice(it["tool_calls"]) {
				fn := asMap(asMap(tc)["function"])
				if fn == nil {
					fn = map[string]any{}
				}
				out = append(out, map[string]any{"type": "function_call", "call_id": asMap(tc)["id"],
					"name": fn["name"], "arguments": orDefault(str(fn["arguments"]), "{}")})
			}
		case "tool":
			content := ""
			if s, ok := c.(string); ok {
				content = s
			} else {
				content = plainContent(c)
			}
			out = append(out, map[string]any{"type": "function_call_output", "call_id": it["tool_call_id"], "output": content})
		}
	}
	return out
}

// ConvertItems returns items in the transcript format of dst, or an error when src or dst is unknown.
func ConvertItems(items []map[string]any, src, dst string) ([]map[string]any, error) {
	known := func(n string) bool {
		for _, p := range ProviderNames {
			if p == n {
				return true
			}
		}
		return false
	}
	if !known(src) || !known(dst) {
		return nil, fmt.Errorf("unknown provider %q", dst)
	}
	if src == dst {
		return items, nil
	}
	var resp []map[string]any
	switch src {
	case ResponsesName:
		resp = items
	case AnthropicName:
		resp = ToResponses(items)
	default:
		resp = ChatToResponses(items)
	}
	switch dst {
	case ResponsesName:
		return resp, nil
	case AnthropicName:
		return ToAnthropic(resp), nil
	default:
		return ResponsesToChat(resp), nil
	}
}

// markCachePoints puts a prompt-cache breakpoint on the last content block of each message in points; the items
// passed in are not changed.
func markCachePoints(items []map[string]any, points []int) []map[string]any {
	if len(points) == 0 {
		return items
	}
	out := append([]map[string]any{}, items...)
	pointSet := map[int]bool{}
	for _, p := range points {
		pointSet[p] = true
	}
	for i := range out {
		if !pointSet[i] {
			continue
		}
		m := copyMap(out[i])
		content := mapsFromAny(m["content"])
		if len(content) == 0 {
			continue
		}
		blocks := append([]map[string]any{}, content...)
		last := copyMap(blocks[len(blocks)-1])
		last["cache_control"] = map[string]any{"type": "ephemeral"}
		blocks[len(blocks)-1] = last
		m["content"] = mapsToAny(blocks)
		out[i] = m
	}
	return out
}

func homeDir() string { return auth.Home() }
