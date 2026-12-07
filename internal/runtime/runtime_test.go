package runtime

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// fakeResponses is a scripted Responses API: each script entry is a function returning the output items for one
// request. Streams server-sent events when the request asks for it, otherwise returns one JSON response.
type fakeResponses struct {
	t          *testing.T
	script     []func(req map[string]any) map[string]any
	requests   []map[string]any
	server     *httptest.Server
	calls      int
	status     int
	reject     string // an error body to answer instead, once
	rejectType string // answer reject when an input item has this type
}

func newFakeResponses(t *testing.T, script ...func(req map[string]any) map[string]any) *fakeResponses {
	f := &fakeResponses{t: t, script: script}
	mux := http.NewServeMux()
	mux.HandleFunc("/responses", func(w http.ResponseWriter, r *http.Request) {
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		f.requests = append(f.requests, req)
		if f.rejectType != "" {
			for _, it := range mapsFromAny(req["input"]) {
				if str(it["type"]) == f.rejectType {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(400)
					_, _ = w.Write([]byte(`{"error": {"message": "Invalid type: ` + f.rejectType + `", "type": "invalid_request_error"}}`))
					return
				}
			}
		}
		if f.status != 0 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(f.status)
			_, _ = w.Write([]byte(f.reject))
			return
		}
		if f.calls >= len(f.script) {
			w.WriteHeader(500)
			_, _ = w.Write([]byte(`{"error": {"message": "script exhausted"}}`))
			return
		}
		resp := f.script[f.calls](req)
		f.calls++
		if resp == nil {
			w.WriteHeader(500)
			_, _ = w.Write([]byte(`{"error": {"message": "scripted failure"}}`))
			return
		}
		stream, _ := req["stream"].(bool)
		if !stream {
			raw, _ := json.Marshal(resp)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(raw)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		send := func(ev map[string]any) {
			raw, _ := json.Marshal(ev)
			fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ev["type"], raw)
			if flusher != nil {
				flusher.Flush()
			}
		}
		send(map[string]any{"type": "response.created", "response": map[string]any{"id": resp["id"], "status": "in_progress", "output": []any{}}})
		for i, item := range mapsFromAny(resp["output"]) {
			send(map[string]any{"type": "response.output_item.added", "output_index": i, "item": item})
			if str(item["type"]) == "message" {
				for _, part := range mapsFromAny(item["content"]) {
					send(map[string]any{"type": "response.output_text.delta", "output_index": i, "delta": str(part["text"])})
				}
			}
			send(map[string]any{"type": "response.output_item.done", "output_index": i, "item": item})
		}
		final := copyMap(resp)
		final["output"] = []any{}
		send(map[string]any{"type": "response.completed", "response": final})
	})
	f.server = httptest.NewServer(mux)
	t.Cleanup(f.server.Close)
	return f
}

func resp(output ...map[string]any) map[string]any {
	return map[string]any{"id": "resp_1", "status": "completed", "output": output,
		"usage": map[string]any{"input_tokens": 1000, "input_tokens_details": map[string]any{"cached_tokens": 400},
			"output_tokens": 50, "output_tokens_details": map[string]any{"reasoning_tokens": 10}},
		"model": "gpt-6-astra"}
}

func msg(text string) map[string]any {
	return map[string]any{"type": "message", "role": "assistant", "id": "msg_1",
		"content": []any{map[string]any{"type": "output_text", "text": text}}}
}

func call(id, args string) map[string]any {
	return map[string]any{"type": "function_call", "id": "fc_" + id, "call_id": "call_" + id, "name": "bash", "arguments": args}
}

func reasoning() map[string]any {
	return map[string]any{"type": "reasoning", "id": "rs_1", "summary": []any{},
		"encrypted_content": "encrypted-blob"}
}

func newTestAgent(t *testing.T, apiBase string) *Agent {
	t.Setenv("GOHAN_SESSION", filepath.Join(t.TempDir(), "sess"))
	t.Setenv("GOHAN_HOME", t.TempDir())
	t.Setenv("GOHAN_TEST_KEY", "test-key")
	a := New(SessionRoot())
	a.LogToStderr = false
	a.LoadConfig()
	a.Cfg["api_base"] = apiBase
	a.Cfg["api_key_env"] = "GOHAN_TEST_KEY"
	a.Cfg["auth"] = "api_key"
	a.Cfg["status_line"] = true
	a.Cfg["max_turns"] = 10
	a.Cfg["workdir"] = t.TempDir()
	_ = os.WriteFile(filepath.Join(a.H, "prompt.md"), []byte(defaultPromptMD), 0o644) // as session.Create lays it out
	a.LoadPrompt()
	_, _ = WriteJSON(filepath.Join(a.H, "config.json"), a.Cfg) // Run() reloads the config from disk
	t.Cleanup(a.releaseLock)
	return a
}

func items(a *Agent) []map[string]any {
	raw, _ := os.ReadFile(filepath.Join(a.H, "transcript.json"))
	v, _ := ParseJSON(raw)
	if m := asMap(v); m != nil {
		return mapsFromAny(m["items"])
	}
	return mapsFromAny(v)
}

func TestLoopRunsBashThenFinishesAndCarriesReasoning(t *testing.T) {
	for _, stream := range []bool{true, false} {
		t.Run(fmt.Sprintf("stream=%v", stream), func(t *testing.T) {
			f := newFakeResponses(t,
				func(req map[string]any) map[string]any {
					return resp(reasoning(), call("1", `{"command": "echo hello > out.txt; cat out.txt"}`))
				},
				func(req map[string]any) map[string]any {
					return resp(reasoning(), msg("done"))
				},
			)
			a := newTestAgent(t, f.server.URL)
			a.Cfg["stream"] = stream
			a.Items = []map[string]any{a.provider.User([]map[string]any{{"type": "input_text", "text": "say hi"}})}
			a.SaveTranscript(true)
			status, summary, err := a.RunTurn(false)
			if err != nil || status != "done" || summary != "done" {
				t.Fatalf("got (%q, %q, %v)", status, summary, err)
			}
			got := items(a)
			// user, reasoning, function_call, function_call_output, status note, reasoning, message, status note
			if len(got) != 8 {
				t.Fatalf("want 8 items, got %d: %s", len(got), joinJSON(mapsToAny(got)))
			}
			if str(got[1]["type"]) != "reasoning" || str(got[1]["encrypted_content"]) != "encrypted-blob" {
				t.Errorf("reasoning not kept: %s", joinJSON(got[1]))
			}
			out := got[3]
			if str(out["type"]) != "function_call_output" || !strings.Contains(str(out["output"]), "hello") ||
				!strings.Contains(str(out["output"]), "[exit 0,") {
				t.Errorf("tool output wrong: %s", joinJSON(out))
			}
			if num(a.Meta["cost_usd"]) == 0 {
				t.Errorf("cost should be known for gpt-6-astra: %v", a.Meta["cost_usd"])
			}
			// the second request carried the reasoning item and the function call without their IDs
			input := mapsFromAny(f.requests[1]["input"])
			if len(input) != 5 || str(input[1]["type"]) != "reasoning" || has(input[2], "id") {
				t.Errorf("second request input wrong: %s", joinJSON(f.requests[1]["input"]))
			}
			if str(f.requests[1]["instructions"]) != a.Prompt || !strings.Contains(a.Prompt, filepath.Join(a.H, "transcript.json")) {
				t.Errorf("instructions should be the prompt naming the transcript path")
			}
			if str(f.requests[0]["model"]) != "gpt-6-astra" || str(f.requests[0]["reasoning"].(map[string]any)["effort"]) != "high" {
				t.Errorf("model/effort wrong: %v", f.requests[0]["model"])
			}
			if f.requests[0]["store"] != false {
				t.Errorf("store must be false")
			}
			if str(a.StatusLine()) == "" || !strings.Contains(a.StatusLine(), "turn 2") {
				t.Errorf("status line: %q", a.StatusLine())
			}
			// the status line was appended as a developer note after the last turn
			last := items(a)[len(items(a))-1]
			if str(last["role"]) != "developer" || !strings.HasPrefix(contentText(last["content"]), "[harness] turn 2") {
				t.Errorf("last item should be the status note: %s", joinJSON(last))
			}
		})
	}
}

func TestReplyWithoutToolCallEndsHeadlessRun(t *testing.T) {
	f := newFakeResponses(t, func(map[string]any) map[string]any { return resp(msg("the end")) })
	a := newTestAgent(t, f.server.URL)
	if rc := a.Run(); rc != 0 {
		t.Fatalf("rc=%d", rc)
	}
	if str(a.Meta["status"]) != "done" || str(a.Meta["finish_summary"]) != "the end" {
		t.Errorf("status=%v summary=%v", a.Meta["status"], a.Meta["finish_summary"])
	}
	if _, err := os.Stat(filepath.Join(a.LogDir, "result.md")); err != nil {
		t.Errorf("result.md not written")
	}
	if got := items(a); len(got) != 3 { // task.md ("No task given.") + reply + status line
		t.Errorf("items: %s", joinJSON(mapsToAny(got)))
	}
}

func TestReplyCutOffByOutputLimitDoesNotEndTheRun(t *testing.T) {
	cut := f_resp_cut()
	f := newFakeResponses(t,
		func(map[string]any) map[string]any { return cut },
		func(map[string]any) map[string]any { return resp(msg("continued")) },
	)
	a := newTestAgent(t, f.server.URL)
	a.Cfg["stream"] = false
	status, summary, err := a.RunTurn(false)
	if err != nil || status != "done" || summary != "continued" {
		t.Fatalf("got (%q, %q, %v)", status, summary, err)
	}
	if f.calls != 2 {
		t.Errorf("the cut-off reply should get another call: %d calls", f.calls)
	}
}

func f_resp_cut() map[string]any {
	return map[string]any{"id": "r", "status": "incomplete",
		"incomplete_details": map[string]any{"reason": "max_output_tokens"},
		"output":             []any{msg("partial")},
		"usage":              map[string]any{"input_tokens": 10, "output_tokens": 5}}
}

func TestEmptyReplyIsRetriedWithoutPollutingContext(t *testing.T) {
	f := newFakeResponses(t,
		func(map[string]any) map[string]any { return resp() },
		func(map[string]any) map[string]any { return resp() },
		func(map[string]any) map[string]any { return resp() },
	)
	a := newTestAgent(t, f.server.URL)
	a.Cfg["stream"] = false
	a.Items = []map[string]any{a.provider.User([]map[string]any{{"type": "input_text", "text": "go"}})}
	a.SaveTranscript(true)
	status, summary, _ := a.RunTurn(false)
	if status != "error" || !strings.Contains(summary, "3 consecutive responses") {
		t.Errorf("status=%q summary=%q", status, summary)
	}
	if f.calls != 3 {
		t.Errorf("want 3 attempts, got %d", f.calls)
	}
	if got := items(a); len(got) != 1 {
		t.Errorf("no assistant items or notes should be kept: %s", joinJSON(mapsToAny(got)))
	}
}

func TestRefusalStopsTheTurnAndKeepsNothing(t *testing.T) {
	f := newFakeResponses(t, func(map[string]any) map[string]any {
		return resp(map[string]any{"type": "message", "role": "assistant", "id": "m",
			"content": []any{map[string]any{"type": "refusal", "refusal": "no"}}})
	})
	a := newTestAgent(t, f.server.URL)
	a.Cfg["stream"] = false
	a.Items = []map[string]any{a.provider.User([]map[string]any{{"type": "input_text", "text": "go"}})}
	a.SaveTranscript(true)
	status, summary, _ := a.RunTurn(false)
	if status != "stopped_refusal" || !strings.Contains(summary, "safety classifier") {
		t.Errorf("(%q, %q)", status, summary)
	}
	if got := items(a); len(got) != 1 || str(got[0]["role"]) != "user" {
		t.Errorf("refused output must not be kept: %s", joinJSON(mapsToAny(got)))
	}
}

func TestBashTimeoutKillsProcessGroup(t *testing.T) {
	a := newTestAgent(t, "http://127.0.0.1:1")
	out := a.ToolBash(map[string]any{"command": "sleep 30 & wait", "timeout_s": json.Number("1")}, 1)
	if !strings.Contains(out, "[killed after 1s timeout]") {
		t.Errorf("output: %q", out)
	}
	raw, _ := os.ReadFile(a.OutPath(1))
	if !strings.HasPrefix(string(raw), "$ sleep 30 & wait\n") {
		t.Errorf("output file should start with the command: %q", raw)
	}
}

func TestTruncateMiddleKeepsHeadAndTail(t *testing.T) {
	s := strings.Repeat("a", 100) + strings.Repeat("b", 100) + strings.Repeat("c", 100)
	out := TruncateMiddle(s, 120, "/x")
	if !strings.HasPrefix(out, strings.Repeat("a", 60)) || !strings.HasSuffix(out, strings.Repeat("c", 60)) ||
		!strings.Contains(out, "180 chars truncated; full output: /x") {
		t.Errorf("out: %q", out)
	}
	if TruncateMiddle("short", 10, "") != "short" {
		t.Errorf("short text must be unchanged")
	}
}

func TestGatewayModelNamesGetTheBuiltinPrice(t *testing.T) {
	for model, want := range map[string]string{"gw-gpt-6-astra": "gpt-6-astra", "deepseek/deepseek-reasoner": "deepseek-reasoner",
		"my-gateway-claude-opus-5-5": "claude-opus-5-5", "openai/gpt-oss-120b": "gpt-oss-120b", "unknown-model": "unknown-model"} {
		if got := BaseModel(model); got != want {
			t.Errorf("BaseModel(%q) = %q, want %q", model, got, want)
		}
	}
	accounts := map[string]any{"gw-": "team-a"}
	if got := Deployment("gw-gpt-6-astra", accounts); got != "gw/gpt-6-astra@team-a" {
		t.Errorf("deployment: %q", got)
	}
	if got := Deployment("gpt-6-astra", accounts); got != "gpt-6-astra" {
		t.Errorf("deployment without prefix: %q", got)
	}
}

func TestUnknownModelShowsNoCostAndKnownModelUsesBuiltinPrice(t *testing.T) {
	a := newTestAgent(t, "http://127.0.0.1:1")
	a.Cfg["model"] = "mystery-model"
	a.Account(map[string]any{"usage": map[string]any{"input_tokens": 100, "output_tokens": 10}, "status": "completed"})
	if truthy(a.Meta["cost_known"]) {
		t.Errorf("unknown model should make the cost unknown")
	}
	b := newTestAgent(t, "http://127.0.0.1:1")
	b.Cfg["model"] = "gpt-6-astra"
	b.Account(map[string]any{"usage": map[string]any{"input_tokens": 1_000_000, "output_tokens": 1_000_000,
		"input_tokens_details": map[string]any{"cached_tokens": 500_000}}, "status": "completed"})
	// 1M input tokens is above the long-context threshold: 500k plain * $20/M + 500k cached * $2/M + 1M out * $75/M
	if diff := num(b.Meta["cost_usd"]) - 86.0; diff > 1e-6 || diff < -1e-6 {
		t.Errorf("cost = %v, want 86", b.Meta["cost_usd"])
	}
	c := newTestAgent(t, "http://127.0.0.1:1")
	c.Cfg["model"] = "gpt-6-astra"
	c.Account(map[string]any{"usage": map[string]any{"input_tokens": 400_000, "output_tokens": 1_000_000}, "status": "completed"})
	// long context: 400k * $20/M + 1M * $75/M = 8 + 75
	if diff := num(c.Meta["cost_usd"]) - 83.0; diff > 1e-6 || diff < -1e-6 {
		t.Errorf("long cost = %v, want 83", c.Meta["cost_usd"])
	}
}

func TestContextSuffixEditPreservesPrefixWithoutReloadingFramework(t *testing.T) {
	// The model edits transcript.json through bash mid-turn: the edit is adopted before the next call.
	var a *Agent
	f := newFakeResponses(t,
		func(req map[string]any) map[string]any {
			script := fmt.Sprintf("cat > %s <<'EOF'\n{\"items\": [{\"type\": \"message\", \"role\": \"user\", \"content\": [{\"type\": \"input_text\", \"text\": \"edited\"}]}]}\nEOF\necho edited",
				filepath.Join(a.H, "transcript.json"))
			return resp(call("1", mustJSON(map[string]any{"command": script})))
		},
		func(req map[string]any) map[string]any { return resp(msg("ok")) },
	)
	a = newTestAgent(t, f.server.URL)
	a.Cfg["stream"] = false
	a.Items = []map[string]any{a.provider.User([]map[string]any{{"type": "input_text", "text": "original"}}),
		a.provider.User([]map[string]any{{"type": "input_text", "text": "second"}})}
	a.SaveTranscript(true)
	status, _, err := a.RunTurn(false)
	if err != nil || status != "done" {
		t.Fatalf("(%q, %v)", status, err)
	}
	second := mapsFromAny(f.requests[1]["input"])
	if len(second) == 0 || contentText(second[0]["content"]) != "edited" {
		t.Errorf("the second request should start with the edited item: %s", joinJSON(f.requests[1]["input"]))
	}
	if integer(a.Meta["transcript_edits"]) != 1 {
		t.Errorf("transcript_edits = %v", a.Meta["transcript_edits"])
	}
	notes := ""
	for _, it := range items(a) {
		if str(it["role"]) == "developer" {
			notes += contentText(it["content"])
		}
	}
	if !strings.Contains(notes, "loaded your edited transcript.json (2 -> 1 items; the 2 items of the current turn were appended after them)") {
		t.Errorf("notes: %q", notes)
	}
}

func mustJSON(v any) string {
	raw, _ := json.Marshal(v)
	return string(raw)
}

func TestInvalidTranscriptJSONKeepsThePreviousContext(t *testing.T) {
	var a *Agent
	f := newFakeResponses(t,
		func(req map[string]any) map[string]any {
			return resp(call("1", mustJSON(map[string]any{"command": "echo not json > " + filepath.Join(a.H, "transcript.json")})))
		},
		func(req map[string]any) map[string]any { return resp(msg("ok")) },
	)
	a = newTestAgent(t, f.server.URL)
	a.Cfg["stream"] = false
	a.Items = []map[string]any{a.provider.User([]map[string]any{{"type": "input_text", "text": "original"}})}
	a.SaveTranscript(true)
	status, _, err := a.RunTurn(false)
	if err != nil || status != "done" {
		t.Fatalf("(%q, %v)", status, err)
	}
	second := mapsFromAny(f.requests[1]["input"])
	if len(second) < 2 || contentText(second[0]["content"]) != "original" {
		t.Errorf("previous context must be kept: %s", joinJSON(f.requests[1]["input"]))
	}
	// the next save rewrites the file with the valid transcript
	a.SaveTranscript(true)
	if _, err := ParseJSON(readFile(t, filepath.Join(a.H, "transcript.json"))); err != nil {
		t.Errorf("transcript.json should be valid again: %v", err)
	}
}

func readFile(t *testing.T, p string) []byte {
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestAPIRejectedTranscriptEditRestoresLastAcceptedContext(t *testing.T) {
	var a *Agent
	f := newFakeResponses(t,
		func(req map[string]any) map[string]any {
			script := fmt.Sprintf("cat > %s <<'EOF'\n{\"items\": [{\"type\": \"message\", \"role\": \"user\", \"content\": [{\"type\": \"input_text\", \"text\": \"bad edit\"}]}, {\"type\": \"bogus\"}]}\nEOF",
				filepath.Join(a.H, "transcript.json"))
			return resp(call("1", mustJSON(map[string]any{"command": script})))
		},
		func(req map[string]any) map[string]any { return resp(msg("recovered")) },
	)
	f.rejectType = "bogus" // the service rejects the edited transcript (the bogus item) with HTTP 400
	a = newTestAgent(t, f.server.URL)
	a.Cfg["stream"] = false
	a.Items = []map[string]any{a.provider.User([]map[string]any{{"type": "input_text", "text": "original"}})}
	a.SaveTranscript(true)
	status, summary, err := a.RunTurn(false)
	if err != nil || status != "done" || summary != "recovered" {
		t.Fatalf("(%q, %q, %v)", status, summary, err)
	}
	// the restored transcript is the last accepted one (before the edit: the turn's call and output were only in
	// the edited, unaccepted version), then the note and the reply
	got := items(a)
	if len(got) != 4 || contentText(got[0]["content"]) != "original" || str(got[1]["role"]) != "developer" ||
		str(got[2]["role"]) != "assistant" || str(got[3]["role"]) != "developer" {
		t.Errorf("restored transcript wrong: %s", joinJSON(mapsToAny(got)))
	}
	notes := ""
	for _, it := range got {
		if str(it["role"]) == "developer" {
			notes += contentText(it["content"])
		}
	}
	if !strings.Contains(notes, "the API rejected your edited transcript (HTTP 400); the last accepted transcript was restored") {
		t.Errorf("notes: %q", notes)
	}
	// the request after the rejection carried the restored transcript; three requests were made in all
	if len(f.requests) != 3 {
		t.Fatalf("requests: %d", len(f.requests))
	}
	third := mapsFromAny(f.requests[2]["input"])
	if len(third) != 2 || contentText(third[0]["content"]) != "original" || str(third[1]["role"]) != "developer" {
		t.Errorf("the request after the rejection should carry the restored transcript: %s", joinJSON(f.requests[2]["input"]))
	}
}

func TestToolCallLeftWithoutAResultIsRepairedOnResume(t *testing.T) {
	f := newFakeResponses(t, func(map[string]any) map[string]any { return resp(msg("ok")) })
	a := newTestAgent(t, f.server.URL)
	a.Cfg["stream"] = false
	a.Items = []map[string]any{a.provider.User([]map[string]any{{"type": "input_text", "text": "go"}}),
		{"type": "function_call", "call_id": "call_x", "name": "bash", "arguments": `{"command":"echo"}`}}
	a.SaveTranscript(true)
	a.SaveMeta()
	b := New(a.H)
	b.LogToStderr = false
	resumed, _ := b.Start()
	if !resumed {
		t.Fatalf("should have resumed")
	}
	got := items(b)
	if len(got) != 3 || str(got[2]["type"]) != "function_call_output" || str(got[2]["output"]) != noResultText {
		t.Errorf("repaired transcript wrong: %s", joinJSON(mapsToAny(got)))
	}
	if len(b.notes) != 1 || !strings.Contains(b.notes[0], "1 tool call(s) had no result") {
		t.Errorf("the model should be told about the repair on its next turn: %q", b.notes)
	}
	if integer(b.Meta["restarts"]) != 1 || integer(b.Meta["turn"]) != 0 {
		t.Errorf("meta: restarts=%v turn=%v", b.Meta["restarts"], b.Meta["turn"])
	}
}

func TestInvalidToolArgumentsAreReportedToTheModel(t *testing.T) {
	f := newFakeResponses(t,
		func(map[string]any) map[string]any {
			return resp(call("1", "{not json"), call("2", `{"command": 5}`), call("3", `{"command":"echo fine","timeout_s":"x"}`))
		},
		func(map[string]any) map[string]any { return resp(msg("ok")) },
	)
	a := newTestAgent(t, f.server.URL)
	a.Cfg["stream"] = false
	a.RunTurn(false)
	second := mapsFromAny(f.requests[1]["input"])
	outs := []string{}
	for _, it := range second {
		if str(it["type"]) == "function_call_output" {
			outs = append(outs, str(it["output"]))
		}
	}
	if len(outs) != 3 || !strings.Contains(outs[0], "not valid JSON") || !strings.Contains(outs[1], "missing or invalid argument") ||
		!strings.Contains(outs[2], "timeout_s must be a number") {
		t.Errorf("outputs: %q", outs)
	}
	if integer(a.Meta["bash_calls"]) != 0 {
		t.Errorf("no command should have run")
	}
}

func TestMaxTurnsStopsTheRun(t *testing.T) {
	n := 0
	f := newFakeResponses(t, func(map[string]any) map[string]any {
		n++
		return resp(call(fmt.Sprint(n), `{"command":"echo x"}`))
	}, func(map[string]any) map[string]any { return resp(call("2", `{"command":"echo x"}`)) },
		func(map[string]any) map[string]any { return resp(call("3", `{"command":"echo x"}`)) },
		func(map[string]any) map[string]any { return resp(call("4", `{"command":"echo x"}`)) })
	a := newTestAgent(t, f.server.URL)
	a.Cfg["stream"] = false
	a.Cfg["max_turns"] = 3
	status, summary, _ := a.RunTurn(false)
	if status != "stopped_max_turns" || !strings.Contains(summary, "max_turns=3") {
		t.Errorf("(%q, %q)", status, summary)
	}
	if f.calls != 3 {
		t.Errorf("calls=%d", f.calls)
	}
}

func TestModelErrorTexts(t *testing.T) {
	a := newTestAgent(t, "http://127.0.0.1:1")
	a.Cfg["api_base"] = "https://api.example.com/v1"
	a.Cfg["model"] = "m"
	cases := map[int]string{401: "did not accept the API key", 403: "refused the request", 404: "does not know the model m",
		429: "limiting requests", 500: "is failing", 413: "too large"}
	for status, want := range cases {
		got := a.FailureText(&ModelError{Status: status, Body: `{"error": {"message": "boom"}}`})
		if !strings.Contains(got, want) || !strings.Contains(got, "api.example.com") || !strings.Contains(got, "boom.") {
			t.Errorf("%d: %q", status, got)
		}
	}
	if got := a.FailureText(&ModelError{Status: 0, Body: "the connection was refused (is the service running at that address?)"}); !strings.HasPrefix(got, "No answer from api.example.com: the connection was refused") {
		t.Errorf("status 0: %q", got)
	}
}

func TestErrorDetailUnwrapsGatewayBodies(t *testing.T) {
	cases := map[string]string{
		`{"error": {"message": "You have exceeded your monthly quota"}}`: "You have exceeded your monthly quota",
		`{"error": "plain"}`:                          "plain",
		`[{"error": {"message": "google style"}}]`:    "google style",
		"<html><title>502 Bad Gateway</title></html>": "502 Bad Gateway",
		`{"error": {"message": "litellm.APIError: {\"error\": {\"message\": \"inner says it\"}} model group failed"}}`: "inner says it",
		`{"detail": "fastapi"}`: "fastapi",
	}
	for body, want := range cases {
		if got := errorDetail(body); got != want {
			t.Errorf("errorDetail(%q) = %q, want %q", body, got, want)
		}
	}
}

func TestRefusedLocalAddressGivesAnActionableMessage(t *testing.T) {
	f := newFakeResponses(t, func(map[string]any) map[string]any { return resp(msg("x")) })
	_ = f
	a := newTestAgent(t, "http://127.0.0.1:1")
	a.Cfg["stream"] = false
	a.Cfg["request_max_retries"] = 2
	start := time.Now()
	status, summary, _ := a.RunTurn(false)
	if status != "error" || !strings.Contains(summary, "nothing is listening at 127.0.0.1:1") {
		t.Fatalf("(%q, %q)", status, summary)
	}
	if time.Since(start) > 30*time.Second {
		t.Errorf("a refused local address should not be retried for long")
	}
}

func TestHTTPErrorsAreRetriedThenReported(t *testing.T) {
	n := 0
	f := newFakeResponses(t, func(map[string]any) map[string]any { return resp(msg("x")) })
	f.server.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n++
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(503)
		_, _ = w.Write([]byte(`{"error": {"message": "overloaded", "code": "server_overloaded"}}`))
	})
	a := newTestAgent(t, f.server.URL)
	a.Cfg["stream"] = false
	a.Cfg["request_max_retries"] = 2
	a.Cfg["stream_max_retries"] = 0
	status, summary, _ := a.RunTurn(false)
	if status != "error" || !strings.Contains(summary, "is failing (HTTP 503)") || !strings.Contains(summary, "overloaded") {
		t.Errorf("(%q, %q)", status, summary)
	}
	if n != 3 {
		t.Errorf("1 attempt + 2 retries = 3 requests, got %d", n)
	}
}

func TestEstimateTokensCountsImagesNotTheirBytes(t *testing.T) {
	before := []map[string]any{{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": strings.Repeat("a", 1000)}}}}
	after := []map[string]any{{"type": "message", "role": "user", "content": []any{
		map[string]any{"type": "input_text", "text": strings.Repeat("a", 1000)},
		map[string]any{"type": "input_image", "image_url": "data:image/png;base64," + strings.Repeat("A", 500000)}}}}
	est, bi, ai := EstimateTokens(1000, before, after)
	if est == nil || bi != 0 || ai != 1 {
		t.Fatalf("est=%v bi=%d ai=%d", est, bi, ai)
	}
	// the text is the same and an image (~1500 tokens by the rough figure) was added; the JSON framing grows a
	// little, but the image's 500 KB of base64 must not count as text (that would be ~375,000 tokens)
	if *est < 2400 || *est > 2600 {
		t.Errorf("estimate should be about %d, got %d (image bytes must not count as text)", 1000+imageTokensEst, *est)
	}
	if v := viewedImages(before, after); len(asMapsAny(v)) != 1 {
		t.Errorf("adding an image counts as viewing: %v", v)
	}
	after2 := []map[string]any{{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": strings.Repeat("b", 1000)},
		map[string]any{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}}}}
	if v := viewedImages(before, after2); v != nil {
		t.Errorf("editing text too is not viewing: %v", v)
	}
}

func asMapsAny(v any) []map[string]any {
	if s, ok := v.([]map[string]int); ok {
		out := make([]map[string]any, len(s))
		for i, m := range s {
			mm := map[string]any{}
			for k, x := range m {
				mm[k] = x
			}
			out[i] = mm
		}
		return out
	}
	return mapsFromAny(v)
}

func TestFilterEnv(t *testing.T) {
	env := map[string]string{"HOME": "/h", "PATH": "/p", "OPENAI_API_KEY": "k", "MY_SECRET": "s", "OTHER": "o"}
	if got := FilterEnv(env, nil); len(got) != 5 {
		t.Errorf("no policy = inherit everything: %v", got)
	}
	if got := FilterEnv(env, map[string]any{"inherit": "core"}); len(got) != 2 || got["HOME"] != "/h" {
		t.Errorf("core: %v", got)
	}
	got := FilterEnv(env, map[string]any{"ignore_default_excludes": false})
	if _, ok := got["OPENAI_API_KEY"]; ok {
		t.Errorf("default excludes should drop *KEY*: %v", got)
	}
	if _, ok := got["MY_SECRET"]; ok {
		t.Errorf("default excludes should drop *SECRET*: %v", got)
	}
	if _, ok := got["OTHER"]; !ok {
		t.Errorf("OTHER must stay: %v", got)
	}
	got = FilterEnv(env, map[string]any{"inherit": "none", "set": map[string]any{"FOO": "bar"}})
	if len(got) != 1 || got["FOO"] != "bar" {
		t.Errorf("none + set: %v", got)
	}
	got = FilterEnv(env, map[string]any{"include_only": []any{"*KEY*"}})
	if len(got) != 1 || got["OPENAI_API_KEY"] != "k" {
		t.Errorf("include_only: %v", got)
	}
	rangeEnv := map[string]string{"ALPHA": "1", "BETA_2": "2", "DELTA": "3"}
	got = FilterEnv(rangeEnv, map[string]any{"exclude": []any{"*[0-9]*", "[A-C]*"}})
	if len(got) != 1 || got["DELTA"] != "3" {
		t.Errorf("glob range exclude should keep only DELTA: %v", got)
	}
}
