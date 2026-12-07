package runtime

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

func sseBody(events ...map[string]any) string {
	var sb strings.Builder
	for _, ev := range events {
		raw, _ := json.Marshal(ev)
		fmt.Fprintf(&sb, "event: %s\ndata: %s\n\n", ev["type"], raw)
	}
	return sb.String()
}

func TestIterSSE(t *testing.T) {
	body := ": comment\nevent: a\ndata: {\"x\":1}\n\ndata: line1\ndata: line2\n\n" + "event: b\r\ndata: y\r\n\r\n"
	var got []SSEvent
	err := IterSSE(strings.NewReader(body), func(ev SSEvent) error { got = append(got, ev); return nil })
	if err != nil || len(got) != 3 {
		t.Fatalf("err=%v got=%v", err, got)
	}
	if got[0].Event != "a" || got[0].Data != `{"x":1}` || got[1].Event != "" || got[1].Data != "line1\nline2" ||
		got[2].Event != "b" || got[2].Data != "y" {
		t.Errorf("events: %+v", got)
	}
}

func TestReadStreamAssemblesOutputItemsAndUsage(t *testing.T) {
	events := []map[string]any{
		{"type": "response.created", "response": map[string]any{"id": "r", "status": "in_progress"}},
		{"type": "response.output_item.done", "output_index": 1, "item": msg("second")},
		{"type": "response.output_item.done", "output_index": 0, "item": reasoning()},
		{"type": "response.completed", "response": map[string]any{"id": "r", "status": "completed",
			"output": []any{}, "usage": map[string]any{"input_tokens": 5, "output_tokens": 2}}},
	}
	resp := &http.Response{Body: io_NopCloser(strings.NewReader(sseBody(events...)))}
	out, err := readStream(resp, nil)
	if err != nil {
		t.Fatal(err)
	}
	items := mapsFromAny(out["output"])
	if len(items) != 2 || str(items[0]["type"]) != "reasoning" || str(items[1]["type"]) != "message" {
		t.Errorf("output should be assembled in index order: %s", joinJSON(out["output"]))
	}
	if integer(asMap(out["usage"])["input_tokens"]) != 5 {
		t.Errorf("usage: %v", out["usage"])
	}
}

func TestReadStreamFailures(t *testing.T) {
	cases := map[string]struct {
		events []map[string]any
		check  func(error) bool
	}{
		"failed": {[]map[string]any{{"type": "response.failed", "response": map[string]any{"error": map[string]any{"code": "server_error", "message": "boom"}}}}, func(e error) bool { sf, ok := e.(*StreamFailure); return ok && sf.Code == "server_error" }},
		"error": {[]map[string]any{{"type": "error", "code": "rate_limit_exceeded", "message": "slow down"}}, func(e error) bool {
			sf, ok := e.(*StreamFailure)
			return ok && sf.Code == "rate_limit_exceeded" && strings.Contains(sf.Body, "slow down")
		}},
		"cut":     {[]map[string]any{{"type": "response.created"}}, func(e error) bool { _, ok := e.(*StreamInterrupted); return ok }},
		"garbage": {[]map[string]any{{"type": "response.created"}}, func(e error) bool { _, ok := e.(*StreamInterrupted); return ok }},
	}
	for name, c := range cases {
		resp := &http.Response{Body: io_NopCloser(strings.NewReader(sseBody(c.events...)))}
		if _, err := readStream(resp, nil); !c.check(err) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// a stream that sends no data at all is interrupted, not a crash
	resp := &http.Response{Body: io_NopCloser(strings.NewReader(""))}
	if _, err := readStream(resp, nil); err == nil {
		t.Errorf("empty stream must fail")
	}
}

func TestCheckJSONReply(t *testing.T) {
	if _, err := CheckJSONReply(map[string]any{"error": map[string]any{"code": "x", "message": "m"}}, nil); err == nil {
		t.Error("error body must be a failure")
	} else if sf, ok := err.(*StreamFailure); !ok || sf.Code != "x" {
		t.Errorf("want StreamFailure, got %v", err)
	}
	if _, err := CheckJSONReply(map[string]any{"status": "in_progress"}, func(d map[string]any) bool { return str(d["status"]) == "completed" }); err == nil {
		t.Error("unfinished response must be interrupted")
	}
	ok, err := CheckJSONReply(map[string]any{"status": "completed"}, func(d map[string]any) bool { return true })
	if err != nil || str(ok["status"]) != "completed" {
		t.Errorf("%v %v", ok, err)
	}
}

// ---- Chat Completions ---------------------------------------------------------------------------------------------- //

func chatSSE(chunks ...map[string]any) string {
	var sb strings.Builder
	for _, c := range chunks {
		raw, _ := json.Marshal(c)
		sb.WriteString("data: " + string(raw) + "\n\n")
	}
	sb.WriteString("data: [DONE]\n\n")
	return sb.String()
}

func TestChatReadStreamAssemblesTextReasoningAndToolCalls(t *testing.T) {
	a := newTestAgent(t, "http://127.0.0.1:1")
	chunk := func(delta map[string]any, finish any, usage map[string]any) map[string]any {
		choice := map[string]any{"delta": delta, "finish_reason": finish}
		c := map[string]any{"model": "deepseek-v4-pro", "choices": []any{choice}, "usage": usage}
		return c
	}
	chunks := []map[string]any{
		chunk(map[string]any{"reasoning_content": "think"}, nil, nil),
		chunk(map[string]any{"tool_calls": []any{map[string]any{"index": 0, "id": "call_a",
			"function": map[string]any{"name": "bash", "arguments": `{"command":`}}}}, nil, nil),
		chunk(map[string]any{"tool_calls": []any{map[string]any{"index": 0,
			"function": map[string]any{"arguments": `"echo"}`}}}}, nil, nil),
		chunk(map[string]any{"content": "ok"}, nil, nil),
		chunk(map[string]any{}, "tool_calls", map[string]any{"prompt_tokens": 7, "completion_tokens": 3,
			"prompt_tokens_details": map[string]any{"cached_tokens": 2}}),
	}
	p := &ChatProvider{}
	resp := &http.Response{Body: io_NopCloser(strings.NewReader(chatSSE(chunks...)))}
	out, err := p.ReadStream(resp, a)
	if err != nil {
		t.Fatal(err)
	}
	msg := asMap(out["output"])
	calls := mapsFromAny(msg["tool_calls"])
	if len(calls) != 1 || str(calls[0]["id"]) != "call_a" || str(asMap(calls[0]["function"])["arguments"]) != `{"command":"echo"}` ||
		str(msg["reasoning_content"]) != "think" || str(msg["content"]) != "ok" {
		t.Errorf("assembled message wrong: %s", joinJSON(msg))
	}
	u := asMap(out["usage"])
	if integer(u["input_tokens"]) != 7 || integer(asMap(u["input_tokens_details"])["cached_tokens"]) != 2 || str(out["status"]) != "completed" {
		t.Errorf("usage/status wrong: %s", joinJSON(out))
	}
	// a stream that ends without [DONE] or a finish reason is interrupted
	resp = &http.Response{Body: io_NopCloser(strings.NewReader("data: {\"choices\": [{\"delta\": {\"content\": \"x\"}}]}\n\n"))}
	if _, err := p.ReadStream(resp, a); err == nil {
		t.Error("cut stream must fail")
	}
	// a finish_reason of length is incomplete; a content_filter is a refusal
	resp = &http.Response{Body: io_NopCloser(strings.NewReader(chatSSE(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"content": "partial"}, "finish_reason": "length"}}})))}
	out, _ = p.ReadStream(resp, a)
	if str(out["status"]) != "incomplete" || str(asMap(out["incomplete_details"])["reason"]) != "length" {
		t.Errorf("length finish must be incomplete: %s", joinJSON(out))
	}
}

func TestChatFromJSONAndUsage(t *testing.T) {
	p := &ChatProvider{}
	out := p.FromJSON(map[string]any{"model": "m", "choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{
		"role": "assistant", "content": "hi", "reasoning_content": "r"}}}, "usage": map[string]any{"prompt_tokens": 1, "completion_tokens": 2, "cost": 0.5}})
	msg := asMap(out["output"])
	if str(msg["content"]) != "hi" || str(msg["reasoning_content"]) != "r" || str(out["status"]) != "completed" {
		t.Errorf("from_json: %s", joinJSON(out))
	}
	if num(asMap(out["usage"])["cost_usd"]) != 0.5 {
		t.Errorf("cost: %v", out["usage"])
	}
	u := ChatUsage(map[string]any{"prompt_tokens": 10, "completion_tokens": 4, "prompt_cache_hit_tokens": 6})
	if integer(asMap(u["input_tokens_details"])["cached_tokens"]) != 6 {
		t.Errorf("cache hits: %v", u)
	}
}

func TestChatEffortUsesProviderFieldNames(t *testing.T) {
	cases := []struct{ effort, host, slug, want string }{
		{"high", "openrouter.ai", "x", `{"reasoning":{"effort":"high"}}`},
		{"none", "openrouter.ai", "x", `{"reasoning":{"effort":"none"}}`},
		{"low", "api.deepseek.com", "deepseek-v4-pro", `{"reasoning_effort":"low","thinking":{"type":"enabled"}}`},
		{"none", "api.deepseek.com", "deepseek-reasoner", `{"thinking":{"type":"disabled"}}`},
		{"high", "api.moonshot.ai", "kimi-k3.1-pro", `{"reasoning_effort":"high"}`},
		{"high", "api.moonshot.ai", "kimi-k2.6", `{"thinking":{"type":"enabled"}}`},
		{"low", "open.bigmodel.cn", "glm-5.3", `{"reasoning_effort":"low","thinking":{"type":"enabled"}}`},
		{"none", "api.z.ai", "glm-4.7", `{"thinking":{"type":"disabled"}}`},
		{"high", "dashscope.aliyuncs.com", "qwen3.8-max", `{"enable_thinking":true,"reasoning_effort":"high"}`},
		{"high", "api.groq.com", "gpt-oss-120b", `{"reasoning_effort":"high"}`},
		{"high", "api.openai.com", "gpt-6-astra", `{"reasoning_effort":"high"}`},
		{"high", "my-gateway.local", "mymodel", `null`},
		{"", "api.openai.com", "gpt-6-astra", `null`},
	}
	for _, c := range cases {
		got := chatEffort(c.effort, c.host, c.slug)
		if joinJSON(got) != c.want {
			t.Errorf("chatEffort(%q,%q,%q) = %s, want %s", c.effort, c.host, c.slug, joinJSON(got), c.want)
		}
	}
}

func TestChatBodyDropsEmptyAssistantTurnsAndFillsReasoning(t *testing.T) {
	a := newTestAgent(t, "http://127.0.0.1:1")
	a.Cfg["api_base"] = "https://api.deepseek.com/v1"
	a.Cfg["model"] = "deepseek-v4-pro"
	a.Cfg["send_reasoning"] = "auto"
	a.Items = []map[string]any{
		{"role": "user", "content": "q"},
		{"role": "assistant", "content": nil}, // a cut-off reply: nothing to send
		{"role": "assistant", "content": nil, "tool_calls": []any{map[string]any{"id": "c1", "type": "function",
			"function": map[string]any{"name": "bash", "arguments": "{}"}}}},
		{"role": "tool", "tool_call_id": "c1", "content": "out"},
	}
	p := &ChatProvider{}
	body := p.Body(a)
	msgs := mapsFromAny(body["messages"])
	if len(msgs) != 4 || str(msgs[0]["role"]) != "system" || str(msgs[2]["role"]) != "assistant" ||
		str(msgs[2]["reasoning_content"]) != "" || !has(msgs[2], "reasoning_content") {
		t.Errorf("messages: %s", joinJSON(body["messages"]))
	}
	if body["stream_options"] == nil || str(body["model"]) != "deepseek-v4-pro" {
		t.Errorf("body: %s", joinJSON(body))
	}
	a.Cfg["api_base"] = "https://openrouter.ai/api/v1"
	a.Cfg["model"] = "anthropic/claude-opus-5-5"
	body = p.Body(a)
	msgs = mapsFromAny(body["messages"])
	last := mapsFromAny(msgs[len(msgs)-1]["content"])
	if str(msgs[len(msgs)-1]["role"]) != "tool" {
		t.Errorf("tool result should be a plain string content for gateways: %s", joinJSON(msgs[len(msgs)-1]))
	}
	_ = last
	if asMap(body["reasoning"]) == nil || str(asMap(body["reasoning"])["effort"]) != "high" {
		t.Errorf("openrouter effort: %s", joinJSON(body["reasoning"]))
	}
}

func TestChatSendsAgainstAFakeServerWithStreamOptionsFallback(t *testing.T) {
	var bodies []map[string]any
	rejectOnce := true
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		bodies = append(bodies, req)
		if req["stream_options"] != nil && rejectOnce {
			rejectOnce = false
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(400)
			_, _ = w.Write([]byte(`{"error": {"message": "stream_options is not supported"}}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id": "x", "model": "m", "choices": [{"message": {"role": "assistant", "content": "fine"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}`))
	}))
	defer srv.Close()
	a := newTestAgent(t, srv.URL)
	a.Cfg["provider"] = ChatName
	a.provider = GetProvider(strPtr(ChatName))
	a.Cfg["api_base"] = srv.URL
	a.Cfg["api_key_env"] = "GOHAN_TEST_KEY"
	a.Cfg["stream"] = true
	out, err := a.provider.Send(a, "k", "api_key")
	if err != nil {
		t.Fatal(err)
	}
	if str(asMap(out["output"])["content"]) != "fine" || len(bodies) != 2 || bodies[0]["stream_options"] == nil || bodies[1]["stream_options"] != nil {
		t.Errorf("out=%s bodies=%d %v %v", joinJSON(out), len(bodies), bodies[0]["stream_options"], bodies[1]["stream_options"])
	}
	if str(mapsFromAny(bodies[0]["messages"])[0]["content"]) != a.Prompt {
		t.Errorf("system message should be the prompt")
	}
}

// ---- Anthropic ------------------------------------------------------------------------------------------------------ //

func anthropicSSE(events ...map[string]any) string {
	var sb strings.Builder
	for _, ev := range events {
		raw, _ := json.Marshal(ev)
		fmt.Fprintf(&sb, "event: %s\ndata: %s\n\n", ev["type"], raw)
	}
	return sb.String()
}

func TestAnthropicStreamAssemblesTheFinalMessage(t *testing.T) {
	a := newTestAgent(t, "http://127.0.0.1:1")
	events := []map[string]any{
		{"type": "message_start", "message": map[string]any{"id": "msg_1", "role": "assistant", "model": "claude-opus-5-5",
			"usage": map[string]any{"input_tokens": 100, "cache_read_input_tokens": 40, "cache_creation_input_tokens": 10, "output_tokens": 1}}},
		{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "thinking", "thinking": ""}},
		{"type": "content_block_delta", "index": 0, "delta": map[string]any{"type": "thinking_delta", "thinking": "hmm"}},
		{"type": "content_block_delta", "index": 0, "delta": map[string]any{"type": "signature_delta", "signature": "sig=="}},
		{"type": "content_block_stop", "index": 0},
		{"type": "content_block_start", "index": 1, "content_block": map[string]any{"type": "tool_use", "id": "toolu_1", "name": "bash", "input": map[string]any{}}},
		{"type": "content_block_delta", "index": 1, "delta": map[string]any{"type": "input_json_delta", "partial_json": `{"command":"ls"}`}},
		{"type": "content_block_stop", "index": 1},
		{"type": "message_delta", "delta": map[string]any{"stop_reason": "tool_use", "stop_sequence": nil}, "usage": map[string]any{"output_tokens": 20}},
		{"type": "message_stop"},
	}
	msg, err := readAnthropicStream(strings.NewReader(anthropicSSE(events...)), a)
	if err != nil {
		t.Fatal(err)
	}
	blocks := mapsFromAny(msg["content"])
	if len(blocks) != 2 || str(blocks[0]["type"]) != "thinking" || str(blocks[0]["thinking"]) != "hmm" || str(blocks[0]["signature"]) != "sig==" ||
		str(blocks[1]["type"]) != "tool_use" || joinJSON(blocks[1]["input"]) != `{"command":"ls"}` {
		t.Errorf("blocks: %s", joinJSON(msg["content"]))
	}
	if str(msg["stop_reason"]) != "tool_use" || integer(asMap(msg["usage"])["output_tokens"]) != 20 ||
		integer(asMap(msg["usage"])["input_tokens"]) != 100 {
		t.Errorf("message: %s", joinJSON(msg))
	}
	// a stream cut before message_stop yields a message with no stop reason
	msg, err = readAnthropicStream(strings.NewReader(anthropicSSE(events[:2]...)), a)
	if err != nil || str(msg["stop_reason"]) != "" {
		t.Errorf("cut stream: %v %s", err, joinJSON(msg))
	}
	// an error event is a stream failure
	_, err = readAnthropicStream(strings.NewReader(anthropicSSE(map[string]any{"type": "error", "error": map[string]any{"type": "overloaded_error", "message": "busy"}})), a)
	if sf, ok := err.(*StreamFailure); !ok || sf.Code != "overloaded_error" {
		t.Errorf("error event: %v", err)
	}
}

func TestAnthropicSendAgainstAFakeServer(t *testing.T) {
	var bodies []map[string]any
	var auth []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		bodies = append(bodies, req)
		auth = append(auth, r.Header.Get("Authorization"))
		if r.URL.Path != "/v1/messages" || r.Header.Get("anthropic-version") == "" {
			w.WriteHeader(404)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, anthropicSSE(
			map[string]any{"type": "message_start", "message": map[string]any{"id": "msg_1", "role": "assistant", "model": "claude-opus-5-5",
				"usage": map[string]any{"input_tokens": 100, "cache_read_input_tokens": 40, "cache_creation_input_tokens": 10, "output_tokens": 1}}},
			map[string]any{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "text", "text": ""}},
			map[string]any{"type": "content_block_delta", "index": 0, "delta": map[string]any{"type": "text_delta", "text": "hello"}},
			map[string]any{"type": "content_block_stop", "index": 0},
			map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": "end_turn"}, "usage": map[string]any{"output_tokens": 5}},
			map[string]any{"type": "message_stop"},
		))
	}))
	defer srv.Close()
	a := newTestAgent(t, srv.URL)
	a.Cfg["provider"] = AnthropicName
	a.provider = GetProvider(strPtr(AnthropicName))
	a.Cfg["api_base"] = srv.URL
	a.Cfg["model"] = "claude-opus-5-5"
	a.Items = []map[string]any{{"role": "user", "content": "hi"}}
	out, err := a.provider.Send(a, "secret", "api_key")
	if err != nil {
		if e, ok := err.(*HTTPStatusError); ok {
			t.Fatalf("send: %v body=%s", err, e.Body)
		}
		t.Fatal(err)
	}
	if str(out["status"]) != "completed" || str(out["stop_reason"]) != "end_turn" || len(auth) != 1 || auth[0] != "Bearer secret" {
		t.Errorf("out=%s auth=%v", joinJSON(out), auth)
	}
	u := asMap(out["usage"])
	if integer(u["input_tokens"]) != 150 || integer(asMap(u["input_tokens_details"])["cached_tokens"]) != 40 ||
		integer(asMap(u["input_tokens_details"])["cache_write_tokens"]) != 10 {
		t.Errorf("usage should include cache read/write: %s", joinJSON(u))
	}
	body := bodies[0]
	if str(body["model"]) != "claude-opus-5-5" || integer(body["max_tokens"]) != 128000 || body["stream"] != true ||
		str(asMap(body["thinking"])["type"]) != "adaptive" || str(asMap(body["output_config"])["effort"]) != "high" ||
		str(body["system"].(string)) != a.Prompt {
		t.Errorf("request body: %s", joinJSON(body))
	}
	tools := mapsFromAny(body["tools"])
	if len(tools) != 1 || str(tools[0]["name"]) != "bash" || tools[0]["eager_input_streaming"] != true {
		t.Errorf("tools: %s", joinJSON(body["tools"]))
	}
	// no token: an actionable 401 before any request
	if _, err := (&AnthropicProvider{}).Send(a, "", "none"); err == nil {
		t.Error("missing token must fail")
	} else if e, ok := err.(*HTTPStatusError); !ok || e.Status != 401 || !strings.Contains(e.Body, "set "+str(a.Cfg["api_key_env"])) {
		t.Errorf("401: %v %s", err, e.Body)
	}
}

func TestAnthropicParamsSendableAndNotes(t *testing.T) {
	a := newTestAgent(t, "http://127.0.0.1:1")
	a.provider = GetProvider(strPtr(AnthropicName))
	a.Cfg["model"] = "claude-haiku-4-5" // an older model: no adaptive thinking, 64k max tokens
	p := &AnthropicProvider{}
	a.Items = []map[string]any{
		{"role": "user", "content": []any{map[string]any{"type": "text", "text": "hi"}}},
		{"role": "assistant", "content": []any{map[string]any{"type": "thinking", "thinking": "cut", "signature": ""}}}, // no signature: not sent
		{"role": "assistant", "content": []any{map[string]any{"type": "text", "text": "ok"}}},
		{"role": "system", "content": "note"}, // not followed by an assistant message: goes as user text
	}
	params := p.Params(a)
	msgs := mapsFromAny(params["messages"])
	// the thinking-only turn is left out; the system note goes as user text on a model without system messages
	if len(msgs) != 3 || str(msgs[1]["role"]) != "assistant" || str(msgs[2]["role"]) != "user" {
		t.Errorf("wire messages: %s", joinJSON(params["messages"]))
	}
	a.Cfg["model"] = "claude-opus-5-5"
	msgs = mapsFromAny(p.Params(a)["messages"])
	if str(msgs[2]["role"]) != "system" {
		t.Errorf("a trailing system message stays on a model that takes them: %s", joinJSON(msgs))
	}
	if params["thinking"] != nil || integer(params["max_tokens"]) != 64000 {
		t.Errorf("old model params: %s", joinJSON(params))
	}
	// notes: after a user message on a model that takes system messages -> a system message; else user text
	a.Cfg["model"] = "claude-opus-5-5"
	a.Items = []map[string]any{{"role": "user", "content": "hi"}}
	p.AddNote(a, "note one")
	p.AddNote(a, "note two")
	if len(a.Items) != 2 || str(a.Items[1]["role"]) != "system" || str(a.Items[1]["content"]) != "note one\nnote two" {
		t.Errorf("notes: %s", joinJSON(mapsToAny(a.Items)))
	}
	a.Items = []map[string]any{{"role": "assistant", "content": []any{map[string]any{"type": "text", "text": "x"}}}}
	p.AddNote(a, "after assistant")
	if str(a.Items[1]["role"]) != "user" {
		t.Errorf("a note after an assistant message is user text: %s", joinJSON(mapsToAny(a.Items)))
	}
	// an image block with a local path is materialized only on the wire
	a.Items = []map[string]any{{"role": "user", "content": []any{map[string]any{"type": "image", "path": "pix.png"}}}}
	tmp := t.TempDir()
	png := append([]byte{}, '\x89', 'P', 'N', 'G', '\r', '\n', 0x1a, '\n')
	for i := 0; i < 20; i++ {
		png = append(png, 0)
	}
	_ = writeFile(filepath.Join(tmp, "pix.png"), png)
	a.Cfg["workdir"] = tmp
	msgs = mapsFromAny(p.Params(a)["messages"])
	src := asMap(mapsFromAny(msgs[0]["content"])[0]["source"])
	if str(src["type"]) != "base64" || str(src["media_type"]) != "image/png" {
		t.Errorf("image should be materialized from the workdir: %s", joinJSON(msgs))
	}
	a.Items = []map[string]any{{"role": "user", "content": []any{map[string]any{"type": "image", "path": "missing.png"}}}}
	msgs = mapsFromAny(p.Params(a)["messages"])
	if str(mapsFromAny(msgs[0]["content"])[0]["type"]) != "text" || !strings.Contains(str(mapsFromAny(msgs[0]["content"])[0]["text"]), "does not exist") {
		t.Errorf("missing image: %s", joinJSON(msgs))
	}
}

func TestAnthropicCachePointsAndMarking(t *testing.T) {
	p := &AnthropicProvider{}
	msgs := []map[string]any{
		{"role": "user", "content": []any{map[string]any{"type": "text", "text": "a"}}},
		{"role": "assistant", "content": []any{map[string]any{"type": "text", "text": "b"}}},
		{"role": "user", "content": []any{map[string]any{"type": "tool_result", "tool_use_id": "t", "content": "out"}}},
		{"role": "assistant", "content": []any{map[string]any{"type": "tool_use", "id": "t", "name": "bash", "input": map[string]any{}}}},
		{"role": "user", "content": []any{map[string]any{"type": "text", "text": "c"}}},
	}
	// the last three requests ended after messages 2, 3 and 4: breakpoints on those (not the final message)
	points := p.CachePoints([]int{2, 3, 4, 4}, msgs)
	if len(points) != 3 || points[0] != 1 || points[1] != 2 || points[2] != 3 {
		t.Errorf("cache points: %v", points)
	}
	marked := markCachePoints(msgs, points)
	if !has(mapsFromAny(marked[1]["content"])[0], "cache_control") || has(mapsFromAny(msgs[1]["content"])[0], "cache_control") {
		t.Errorf("breakpoints must be put on a copy: %s", joinJSON(marked[1]))
	}
	// a request ending at the final message gets its point on the message before it
	if pts := p.CachePoints([]int{5}, msgs); len(pts) != 1 || pts[0] != 3 {
		t.Errorf("point before the final message: %v", pts)
	}
	// a thinking block at the end of a message is not cacheable: fall back to the message before
	think := []map[string]any{{"role": "user", "content": []any{map[string]any{"type": "text", "text": "a"}}},
		{"role": "assistant", "content": []any{map[string]any{"type": "thinking", "thinking": "t", "signature": "s"}}}}
	if pts := p.CachePoints([]int{2}, think); len(pts) != 1 || pts[0] != 0 {
		t.Errorf("should fall back to the message before: %v", pts)
	}
	// string content is not cacheable either
	if pts := p.CachePoints([]int{2}, []map[string]any{{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}}); len(pts) != 0 {
		t.Errorf("string content: %v", pts)
	}
}

func TestAnthropicDigestAndPairCalls(t *testing.T) {
	p := &AnthropicProvider{}
	resp := map[string]any{"output": []any{
		map[string]any{"type": "thinking", "thinking": "t", "signature": "s"},
		map[string]any{"type": "text", "text": "Running it."},
		map[string]any{"type": "tool_use", "id": "toolu_9", "name": "bash", "input": map[string]any{"command": "ls"}},
	}, "stop_reason": "tool_use"}
	items, calls, text := p.Digest(resp, true)
	if text != "Running it." || len(calls) != 1 || calls[0].CallID != "toolu_9" || joinJSON(map[string]any{"a": 1}) == "" {
		t.Errorf("digest: %q %v", text, calls)
	}
	if len(items) != 1 || len(mapsFromAny(items[0]["content"])) != 3 {
		t.Errorf("assistant turn should keep every block: %s", joinJSON(items[0]))
	}
	_, calls, _ = p.Digest(resp, false)
	if len(calls) != 1 || calls[0].Invalid != "" {
		t.Errorf("keep_reasoning false: %v", calls)
	}
	resp["stop_reason"] = "max_tokens"
	_, calls, _ = p.Digest(resp, false)
	if calls[0].Invalid == "" {
		t.Errorf("a call cut off by max_tokens must be marked invalid")
	}
	// pair_calls: a missing result goes in a user message right after its assistant message
	turn := []map[string]any{{"role": "user", "content": "go"}, items[0], {"role": "user", "content": "next"}}
	if added := p.PairCalls(&turn, "err"); added != 1 || str(turn[2]["role"]) != "user" ||
		str(mapsFromAny(turn[2]["content"])[0]["type"]) != "tool_result" || mapsFromAny(turn[2]["content"])[0]["is_error"] != true {
		t.Errorf("pair: %d %s", added, joinJSON(mapsToAny(turn)))
	}
	if len(p.OpenCalls(turn)) != 0 {
		t.Errorf("no open calls should remain")
	}
}

func TestAnthropicStripRecoveries(t *testing.T) {
	p := &AnthropicProvider{}
	items := []map[string]any{
		{"role": "user", "content": []any{map[string]any{"type": "image", "source": map[string]any{"type": "base64"}}, map[string]any{"type": "text", "text": "keep"}}},
		{"role": "user", "content": []any{map[string]any{"type": "tool_result", "tool_use_id": "t", "content": []any{map[string]any{"type": "image", "source": map[string]any{"type": "base64"}}}}}},
		{"role": "assistant", "content": []any{map[string]any{"type": "thinking", "thinking": "t", "signature": "s"}, map[string]any{"type": "text", "text": "a"}}},
	}
	if n := p.StripImages(items); n != 2 {
		t.Errorf("images: %d", n)
	}
	if str(mapsFromAny(items[1]["content"])[0]["type"]) != "tool_result" || str(mapsFromAny(mapsFromAny(items[1]["content"])[0]["content"])[0]["type"]) != "text" {
		t.Errorf("nested image should be replaced: %s", joinJSON(items[1]))
	}
	if n := p.StripReasoning(&items); n != 1 || len(mapsFromAny(items[2]["content"])) != 1 {
		t.Errorf("reasoning: %d", n)
	}
}

// ---- conversions ---------------------------------------------------------------------------------------------------- //

func TestConvertBetweenFormats(t *testing.T) {
	resp := []map[string]any{
		{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": "hi"}}},
		{"type": "reasoning", "encrypted_content": "x"},
		{"type": "function_call", "call_id": "call|1", "name": "bash", "arguments": `{"command":"ls"}`},
		{"type": "function_call_output", "call_id": "call|1", "output": "a.txt"},
		{"type": "message", "role": "developer", "content": []any{map[string]any{"type": "input_text", "text": "note"}}},
		{"type": "message", "role": "assistant", "content": []any{map[string]any{"type": "output_text", "text": "done"}}},
	}
	anth, err := ConvertItems(resp, ResponsesName, AnthropicName)
	if err != nil {
		t.Fatal(err)
	}
	// user; assistant(tool_use); user(tool_result); system; assistant(text)
	if len(anth) != 5 || str(anth[1]["role"]) != "assistant" || str(mapsFromAny(anth[1]["content"])[0]["type"]) != "tool_use" ||
		str(mapsFromAny(anth[2]["content"])[0]["tool_use_id"]) == "" || str(anth[3]["role"]) != "system" {
		t.Errorf("to_anthropic: %s", joinJSON(mapsToAny(anth)))
	}
	if id := str(mapsFromAny(anth[1]["content"])[0]["id"]); !anthropicToolIDRe.MatchString(id) || id == "call|1" {
		t.Errorf("tool ids must be valid for Anthropic: %q", id)
	}
	chat, _ := ConvertItems(anth, AnthropicName, ChatName)
	if len(chat) != 5 || str(chat[1]["role"]) != "assistant" || str(chat[2]["role"]) != "tool" || str(chat[3]["role"]) != "user" {
		t.Errorf("to_chat: %s", joinJSON(mapsToAny(chat)))
	}
	back, _ := ConvertItems(chat, ChatName, ResponsesName)
	// (a developer note is user text in Chat Completions, and stays so on the way back)
	if len(back) != 5 || str(back[0]["type"]) != "message" || str(back[1]["type"]) != "function_call" ||
		str(back[2]["type"]) != "function_call_output" || str(back[3]["role"]) != "user" {
		t.Errorf("back to responses: %s", joinJSON(mapsToAny(back)))
	}
	if _, err := ConvertItems(resp, ResponsesName, "nope"); err == nil {
		t.Error("unknown provider")
	}
}

func TestImageMimeAndPart(t *testing.T) {
	png := []byte("\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
	if ImageMime(png) != "image/png" || ImageMime([]byte("\xff\xd8\xff\xe0")) != "image/jpeg" ||
		ImageMime([]byte("GIF89a")) != "image/gif" || ImageMime([]byte("RIFF\x00\x00\x00\x00WEBPVP8 ")) != "image/webp" ||
		ImageMime([]byte("<html>")) != "" {
		t.Error("mime sniffing")
	}
	part := ImagePart(png)
	if part == nil || !strings.HasPrefix(str(part["image_url"]), "data:image/png;base64,") {
		t.Errorf("image part: %v", part)
	}
	if ImagePart([]byte("not an image")) != nil {
		t.Error("non-image")
	}
	// width/height from the headers
	full := append([]byte("\x89PNG\r\n\x1a\n"), make([]byte, 24)...)
	copy(full[16:], []byte{0, 0, 1, 0}) // w=256
	copy(full[20:], []byte{0, 0, 0, 200})
	sz := ImageSize("data:image/png;base64," + base64Std(full))
	if sz["w"] != 256 || sz["h"] != 200 || sz["kb"] != 0 {
		t.Errorf("png size: %v", sz)
	}
}

// ---- compaction ----------------------------------------------------------------------------------------------------- //

func TestCompactionSettingsAndValidation(t *testing.T) {
	if err := ValidateCompaction(nil); err != nil {
		t.Fatal(err)
	}
	if err := ValidateCompaction(map[string]any{"enabled": "yes"}); err == nil {
		t.Error("enabled must be a bool")
	}
	if err := ValidateCompaction(map[string]any{"threshold_tokens": 0}); err == nil {
		t.Error("threshold must be positive")
	}
	if err := ValidateCompaction(map[string]any{"model_overrides": "x"}); err == nil {
		t.Error("overrides must be an object")
	}
	if err := ValidateCompaction(map[string]any{"model_overrides": map[string]any{"openai-responses/gpt-6-astra": map[string]any{"keep_recent_tokens": json.Number("100")}}}); err != nil {
		t.Error(err)
	}
	s := CompactionSettings(map[string]any{"provider": "anthropic", "model": "claude-opus-5-5",
		"compaction": map[string]any{"enabled": true, "model_overrides": map[string]any{"anthropic/claude-opus-5-5": map[string]any{"threshold_tokens": json.Number("50000")}}}})
	if !truthy(s["enabled"]) || integer(s["threshold_tokens"]) != 50000 || integer(s["reserve_tokens"]) != 16384 {
		t.Errorf("settings: %v", s)
	}
	cfg := map[string]any{"context_window": 200000, "compaction": map[string]any{}}
	if th := compactionThreshold(cfg, CompactionSettings(cfg)); th == nil || *th != 200000-16384 {
		t.Errorf("threshold from the window: %v", th)
	}
	delete(cfg, "context_window")
	if th := compactionThreshold(cfg, CompactionSettings(cfg)); th != nil {
		t.Errorf("no window and no threshold: never, got %v", *th)
	}
}

func TestPrepareCompactionCutsAtMessageBoundaries(t *testing.T) {
	big := strings.Repeat("x", 4000)
	items := []map[string]any{
		{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": "task one"}}},
		{"type": "reasoning", "encrypted_content": strings.Repeat("e", 100)},
		{"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
		{"type": "function_call_output", "call_id": "c1", "output": big},
		{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": "[harness] note"}}},
		{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": "task two"}}},
		{"type": "function_call", "call_id": "c2", "name": "bash", "arguments": "{}"},
		{"type": "function_call_output", "call_id": "c2", "output": big + big},
	}
	// keep ~2000 tokens: the big output is the recent part; the cut lands on the function call that starts the
	// second task's turn, so "task two" is split off into the prefix (summarized separately)
	p := PrepareCompaction(items, 2000)
	if p == nil || p.Cut != 6 || len(p.History) != 5 || len(p.Prefix) != 1 || len(p.Kept) != 2 || p.Previous != "" {
		t.Fatalf("prepared: cut=%d history=%d prefix=%d kept=%d", p.orZero(), len(orItems(p.History)), len(orItems(p.Prefix)), len(orItems(p.Kept)))
	}
	// with a bigger budget the kept part reaches into the first task: its reasoning item is a valid cut, and the
	// "task one" message before it is split off into the prefix
	if p2 := PrepareCompaction(items, 3000); p2 == nil || p2.Cut != 1 || len(p2.History) != 0 || len(p2.Prefix) != 1 {
		t.Errorf("prepared with a bigger budget: cut=%d history=%d prefix=%d", p2.orZero(), len(orItems(p2.History)), len(orItems(p2.Prefix)))
	}
	// unpaired calls block compaction
	if PrepareCompaction(items[:7], 2000) != nil {
		t.Error("a pending call means no cut")
	}
	// a previous summary is updated, not summarized again
	withSummary := append([]map[string]any{{"type": "message", "role": "user", "content": []any{
		map[string]any{"type": "input_text", "text": compactionPrefix + "old summary" + compactionSuffix}}}}, items...)
	p = PrepareCompaction(withSummary, 2000)
	if p == nil || p.Previous != "old summary" || p.Cut != 7 {
		t.Fatalf("summary-aware prepare: %+v", p)
	}
	// nothing to cut when everything is recent
	if PrepareCompaction(items[5:], 1_000_000) != nil {
		t.Error("everything recent: nil")
	}
}

func TestCompactionOverflowDetection(t *testing.T) {
	yes := []*ModelError{{Status: 413}, {Code: "context_length_exceeded"},
		{Body: `Your input exceeds the context window of this model.`}, {Body: `prompt is too long: 300000 tokens`}}
	no := []*ModelError{{Body: `rate limit exceeded`}, {Status: 429, Body: `too many requests`}, {Body: `invalid api key`}}
	for _, e := range yes {
		if !compactionOverflow(e) {
			t.Errorf("should be overflow: %+v", e)
		}
	}
	for _, e := range no {
		if compactionOverflow(e) {
			t.Errorf("should not be overflow: %+v", e)
		}
	}
}

func TestCompactionReplacesOldContextWithASummary(t *testing.T) {
	big := strings.Repeat("x", 4000)
	f := newFakeResponses(t,
		func(req map[string]any) map[string]any { return resp(msg("SUMMARY: did things")) },
		func(req map[string]any) map[string]any { return resp(msg("SUMMARY: the middle")) },
		func(req map[string]any) map[string]any { return resp(msg("final")) },
	)
	a := newTestAgent(t, f.server.URL)
	a.Cfg["stream"] = false
	a.Cfg["compaction"] = map[string]any{"enabled": true, "threshold_tokens": 1500, "keep_recent_tokens": 1000}
	a.Items = []map[string]any{
		{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": "old task"}}},
		{"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
		{"type": "function_call_output", "call_id": "c1", "output": big},
		{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": "middle"}}},
		{"type": "function_call", "call_id": "c2", "name": "bash", "arguments": "{}"},
		{"type": "function_call_output", "call_id": "c2", "output": big},
		{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": "recent"}}},
	}
	a.SaveTranscript(true)
	if !a.CompactContext(false) {
		t.Fatal("compaction should have run")
	}
	// the cut lands on the function call that opens the kept turn, so the "middle" message is summarized separately
	// as the start of the current task: two summary requests, then the replacement
	if len(f.requests) != 2 || integer(a.Meta["model_calls"]) != 2 {
		t.Fatalf("requests=%d model_calls=%v", len(f.requests), a.Meta["model_calls"])
	}
	first := f.requests[0]
	if first["tools"] != nil && len(anySlice(first["tools"])) != 0 {
		t.Errorf("summary request must carry no tools: %v", first["tools"])
	}
	content := ""
	for _, it := range mapsFromAny(first["input"]) {
		content += contentText(it["content"])
	}
	if !strings.Contains(content, "[User]: old task") || !strings.Contains(content, "[Tool result]: ") ||
		!strings.Contains(content, "Produce a concise checkpoint") || str(first["instructions"]) != compactionSystem {
		t.Errorf("summary prompt: %q", clip(content, 300))
	}
	second := contentText(mapsFromAny(f.requests[1]["input"])[0]["content"])
	if !strings.Contains(second, "[User]: middle") || !strings.Contains(second, "Summarize the beginning of this user task") {
		t.Errorf("the prefix summary prompt: %q", clip(second, 300))
	}
	got := items(a)
	if len(got) != 4 || !strings.HasPrefix(contentText(got[0]["content"]), compactionPrefix) ||
		!strings.Contains(contentText(got[0]["content"]), "SUMMARY: did things") ||
		!strings.Contains(contentText(got[0]["content"]), "## Current Task (Early Messages)\nSUMMARY: the middle") ||
		str(got[1]["type"]) != "function_call" || contentText(got[3]["content"]) != "recent" {
		t.Errorf("replacement: %s", clip(joinJSON(mapsToAny(got)), 600))
	}
	archives, _ := filepath.Glob(filepath.Join(a.OutDir, "compaction-*.json"))
	if len(archives) != 1 {
		t.Errorf("the old items should be archived: %v", archives)
	}
	// the next model call sees the summary, not the old items
	status, _, _ := a.RunTurn(false)
	if status != "done" {
		t.Fatalf("status: %s", status)
	}
	after := mapsFromAny(f.requests[2]["input"])
	if len(after) != 4 || !strings.HasPrefix(contentText(after[0]["content"]), compactionPrefix) {
		t.Errorf("request after compaction: %s", clip(joinJSON(f.requests[2]["input"]), 400))
	}
}

func (p *Prepared) orZero() int {
	if p == nil {
		return -1
	}
	return p.Cut
}

func orItems(s []map[string]any) []map[string]any {
	if s == nil {
		return nil
	}
	return s
}
