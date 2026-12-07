// Package runtime is the gohan agent runtime: one ReAct loop; the model decides everything else, including what
// stays in its context. It is a Go port of FreeHand's Python runtime (microsoft/FreeHand, MIT license).
//
// A run lives in a session directory, $GOHAN_SESSION (default /freehand). Only transcript edits are adopted at run
// time:
//
//	prompt.md         system prompt; loaded once at startup
//	config.json       runtime settings; loaded once at startup (each key documented in the file)
//	task.md           the task statement (first user message)
//	transcript.json   the input items sent to the model, rewritten after every turn; an edited file replaces the
//	                  in-memory transcript before the next call (reverted, with the error shown, if the API rejects it)
//	log/              journal.jsonl (every call/tool/note), harness.log, outputs/ (full tool outputs), result.md
//	.state/           meta.json (counters, hashes), transcript.last_good.json, last_error.txt
//
// The call trace (every request as sent, every outcome, every context edit) is kept outside this tree, beside the
// session directory, where the model does not look for the context it removed.
package runtime

import (
	"context"
	_ "embed"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

//go:embed prompt.md
var defaultPromptMD string

const (
	Version    = "0.1.3"
	userAgent  = "gohan/" + Version
	retryDelay = 0.2
	// Error codes retrying cannot fix (sign-in with ChatGPT errors-and-recovery, plus quota exhaustion).
	usageLimitCode = "subscription_sharing_usage_limit_exceeded"
)

// ErrCancelled is the person stopping the turn (Agent.Cancel from another goroutine).
var ErrCancelled = errors.New("cancelled")

// SessionBusyError: another gohan process is currently running a turn in this session directory.
var SessionBusyError = errors.New("session busy in another gohan process")

// SessionRoot is where a headless run lives (task containers set GOHAN_SESSION).
func SessionRoot() string {
	if v := os.Getenv("GOHAN_SESSION"); v != "" {
		return v
	}
	return "/freehand"
}

// DefaultConfig is the runtime's settings; each key is documented for config.json.
var DefaultConfig = map[string]any{
	"model":                "gpt-6-astra",
	"api_base":             "https://api.openai.com/v1",
	"provider":             "openai-responses",
	"api_key_env":          "OPENAI_API_KEY",
	"auth":                 "auto",
	"stream":               true,
	"prompt_cache_key":     true,
	"reasoning_effort":     "high",
	"reasoning_summary":    nil,
	"service_tier":         nil,
	"progress_updates":     false,
	"max_output_tokens":    nil,
	"parallel_tool_calls":  true,
	"keep_reasoning_items": true,
	"compaction": map[string]any{"enabled": false, "threshold_tokens": nil, "reserve_tokens": 16384,
		"keep_recent_tokens": 20000},
	"workdir":                      "/app",
	"bash_timeout_s":               120,
	"tool_output_max_chars":        40000,
	"image_max_bytes":              4000000,
	"status_line":                  true,
	"max_turns":                    1000,
	"max_cost_usd":                 nil,
	"pricing_per_token":            nil,
	"context_window":               nil,
	"shell_environment_policy":     nil,
	"send_reasoning":               "auto",
	"request_extra":                nil,
	"retry_budget_s":               nil,
	"request_max_retries":          4,
	"stream_max_retries":           5,
	"unbounded_connection_retries": true,
	"stream_idle_timeout_ms":       300000,
}

// configDoc is the _doc field written into a fresh config.json.
var configDoc = map[string]any{
	"_doc": map[string]any{
		"model":       "logical model name sent to the API (the proxy at api_base maps it to deployments)",
		"api_base":    "OpenAI-compatible Responses API base URL including the version; POST {api_base}/responses",
		"provider":    "openai-responses | anthropic | openai-chat: the API, and the native format of transcript.json",
		"api_key_env": "environment variable holding the API key; unset = no key (e.g. behind a proxy)",
		"auth": "auto | chatgpt | api_key | none: auto uses the ChatGPT sign-in (gohan login) when there is one, " +
			"otherwise the API key from api_key_env, otherwise no Authorization header",
		"stream": "stream responses as server-sent events; always on with a ChatGPT sign-in, which requires it",
		"prompt_cache_key": "send the session ID as prompt_cache_key and as the session_id header, so the provider " +
			"routes every turn of the session to the same prompt cache",
		"reasoning_effort":     "low | medium | high: reasoning effort of every model call",
		"reasoning_summary":    "auto | concise | detailed: ask for reasoning summaries to show the person; null = none",
		"service_tier":         "openai-responses: processing tier sent unchanged, e.g. priority; null = omit the field",
		"progress_updates":     "progress instructions and bounded silence reminders; interactive sessions default to true",
		"max_output_tokens":    "cap on output tokens per model call; null = no cap",
		"parallel_tool_calls":  "whether the model may emit several tool calls in one turn (they run in order)",
		"keep_reasoning_items": "keep encrypted reasoning items in the transcript (continuity of reasoning across turns)",
		"workdir":              "cwd of bash and the base for relative paths",
		"bash_timeout_s":       "default seconds before a bash command is killed (bash may pass timeout_s per call)",
		"tool_output_max_chars": "a tool result longer than this is truncated in the middle in the transcript; the " +
			"full text is saved under log/outputs/",
		"image_max_bytes": "largest image file attached from the person's message (pasted, dropped or named)",
		"status_line":     "append a one-line status (turn, context size, tokens, cost, elapsed) after every turn",
		"max_turns":       "maximum loop iterations per run or user message; null = unlimited",
		"max_cost_usd":    "the loop stops when the accumulated cost exceeds this; null = unlimited",
		"pricing_per_token": "USD per token used for the cost shown to you: input, cached_input, output and " +
			"optionally cache_write; null = the built-in price of the model, or no cost shown when it is unknown",
		"context_window": "the model's context window in tokens, shown to you in the status line; null = not shown",
		"shell_environment_policy": "subprocess env filter: inherit (all|core|none), ignore_default_excludes, " +
			"exclude, include_only, set",
		"send_reasoning":               "openai-chat: auto | true | false: send earlier reasoning back where the model expects it",
		"request_extra":                "openai-chat: extra request fields for the service",
		"retry_budget_s":               "optional cap on accumulated retry waits per model call; null = use retry counts",
		"request_max_retries":          "HTTP request retries (0-100, default 4)",
		"stream_max_retries":           "stream reconnection retries per transport (0-100, default 5)",
		"unbounded_connection_retries": "keep waiting for failed remote connections until cancelled",
		"stream_idle_timeout_ms":       "milliseconds without response data before reconnecting (default 300000)",
	},
}

// ToolCall is one call the model made; Invalid carries why it cannot run, if it cannot.
type ToolCall struct {
	CallID    string
	Name      string
	Arguments string
	Invalid   string // empty when the call is runnable
}

// Queued pairs a person's message with its image parts.
type Queued struct {
	Text   string
	Images []map[string]any
}

// Agent runs one loop in one session directory.
type Agent struct {
	H        string // the session root
	LogDir   string
	StateDir string
	OutDir   string

	Cfg           map[string]any
	Prompt        string
	Items         []map[string]any
	provider      Provider
	transcriptSHA string
	savedLen      int      // items in the transcript.json we last wrote
	savedBytes    int      // its size
	editedPending bool     // an edited transcript has not yet been accepted by the API
	contextEst    *int     // estimated context after an edit, until a request reports usage
	notes         []string // harness notes queued for the next turn
	Meta          map[string]any

	streamListener   func(kind string, data map[string]any)
	pendingSummaries []string

	ctx      context.Context
	cancelFn context.CancelFunc
	procMu   sync.Mutex
	proc     *exec.Cmd // the running bash command, so Cancel can kill it
	inbox    []Queued
	inboxMu  sync.Mutex

	trace           *Trace
	reqNo           int // the request being sent in this attempt (trace number)
	summary         string
	compacting      bool
	summaryReq      *summaryRequest
	requestEnds     []int
	retryWaited     float64
	responseStarted bool
	lastTransport   string
	noStreamOptions bool

	Observer     func(kind string, data map[string]any) // a display: model calls, tools, edits, logs
	PreBashHook  func(cmd string) string                // returns why a command is blocked, "" when not
	PostBashHook func(cmd string, rc int, durS float64)
	LogToStderr  bool
	LoginHint    string
	User         string

	toolsOverride func() []map[string]any // a summary request's (empty) tool list
	toolsGate     chan struct{}           // set once the files' snapshot is taken (unused by the CLI; kept for parity)
	steerable     bool
}

// New builds an agent rooted at dir.
func New(dir string) *Agent {
	a := &Agent{
		H:        dir,
		LogDir:   filepath.Join(dir, "log"),
		StateDir: filepath.Join(dir, ".state"),
		OutDir:   filepath.Join(dir, "log", "outputs"),
		Cfg:      copyMap(DefaultConfig),
		Meta: map[string]any{
			"turn": 0, "t0": float64(timeNow().Unix()), "status": "running", "finish_summary": nil, "model_calls": 0,
			"input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
			"cost_usd":            0.0,
			"last_context_tokens": 0, "model_latency_s": 0.0, "throttle_waits": 0, "throttle_wait_s": 0.0,
			"tool_calls": 0, "bash_calls": 0, "patches": 0, "images": 0,
			"restarts": 0, "crashes": 0, "transcript_edits": 0, "config_reloads": 0, "prompt_reloads": 0,
			"src_hash": "", "transcript_sha": "", "version": Version, "cost_known": true,
			"session_id": hex32(), "auth": nil,
		},
		LogToStderr: true,
		LoginHint:   "`gohan login`",
		User:        currentUser(),
	}
	for _, d := range []string{a.LogDir, a.StateDir, a.OutDir} {
		_ = os.MkdirAll(d, 0o755)
	}
	a.ctx, a.cancelFn = context.WithCancel(context.Background())
	a.trace = NewTrace(TraceDir(dir))
	a.provider = GetProvider(nil)
	return a
}

// Provider returns the active provider.
func (a *Agent) Provider() Provider { return a.provider }

func currentUser() string {
	if u := os.Getenv("USER"); u != "" {
		return u
	}
	if out, err := exec.Command("id", "-un").Output(); err == nil {
		return strings.TrimSpace(string(out))
	}
	return "the current user"
}

// ---- files --------------------------------------------------------------------------------------------------------- //

// Log appends to harness.log, echoes to stderr, and notifies the observer.
func (a *Agent) Log(msg string) {
	line := timeNow().Format("15:04:05") + " " + msg
	if f, err := os.OpenFile(filepath.Join(a.LogDir, "harness.log"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644); err == nil {
		_, _ = f.WriteString(line + "\n")
		_ = f.Close()
	}
	if a.LogToStderr {
		fmt.Fprintln(os.Stderr, line)
	}
	a.Observe("log", map[string]any{"message": msg})
}

// Observe notifies the display; a display problem must never stop the agent.
func (a *Agent) Observe(kind string, data map[string]any) {
	if a.Observer != nil {
		a.Observer(kind, data)
	}
}

// ---- control from another goroutine (interactive UI) --------------------------------------------------------------- //

// ResetCancel clears the cancellation flag before a new turn.
func (a *Agent) ResetCancel() {
	a.procMu.Lock()
	a.cancelFn()
	a.ctx, a.cancelFn = context.WithCancel(context.Background())
	a.procMu.Unlock()
}

// Cancel stops the running turn: cut the model response, kill the running command; Submit returns ErrCancelled.
func (a *Agent) Cancel() {
	a.procMu.Lock()
	a.cancelFn()
	proc := a.proc
	a.procMu.Unlock()
	if proc != nil && proc.Process != nil {
		_ = killProcessGroup(proc)
	}
}

// CheckCancel returns ErrCancelled when the turn was cancelled.
func (a *Agent) CheckCancel() error {
	a.procMu.Lock()
	ctx := a.ctx
	a.procMu.Unlock()
	if ctx.Err() != nil {
		return ErrCancelled
	}
	return nil
}

// Sleep waits, or returns ErrCancelled when cancelled while waiting.
func (a *Agent) Sleep(seconds float64) error {
	a.procMu.Lock()
	ctx := a.ctx
	a.procMu.Unlock()
	select {
	case <-ctx.Done():
		return ErrCancelled
	case <-time.After(time.Duration(seconds * float64(time.Second))):
		return nil
	}
}

// QueueMessage keeps a whole message for the next call.
func (a *Agent) QueueMessage(text string, images []map[string]any) {
	a.inboxMu.Lock()
	a.inbox = append(a.inbox, Queued{text, images})
	a.inboxMu.Unlock()
}

// Unqueue takes back the latest matching message. Returns false when it may already be in flight.
func (a *Agent) Unqueue(text string) bool {
	a.inboxMu.Lock()
	defer a.inboxMu.Unlock()
	for i := len(a.inbox) - 1; i >= 0; i-- {
		if a.inbox[i].Text == text {
			a.inbox = append(a.inbox[:i], a.inbox[i+1:]...)
			return true
		}
	}
	return false
}

// TakePending takes queued messages with their image parts, in delivery order.
func (a *Agent) TakePending(limit int) []Queued {
	a.inboxMu.Lock()
	defer a.inboxMu.Unlock()
	if limit <= 0 || limit > len(a.inbox) {
		limit = len(a.inbox)
	}
	taken := copyList(a.inbox[:limit])
	a.inbox = append([]Queued{}, a.inbox[limit:]...)
	return taken
}

// OnStream sees every streamed event; providers call it.
func (a *Agent) OnStream(kind string, data map[string]any) {
	if a.CheckCancel() != nil {
		return
	}
	if a.compacting {
		return
	}
	if kind == "response.reasoning_summary_text.delta" {
		a.summary += str(data["delta"])
	} else if kind == "response.reasoning_summary_part.done" && a.summary != "" {
		a.trace.Note(a.reqNo, "summary", map[string]any{"text": a.summary})
		// A failed attempt's thoughts must not reappear after reloading the conversation.
		a.pendingSummaries = append(a.pendingSummaries, clip(a.summary, 20000))
		a.summary = ""
	}
	if a.streamListener != nil {
		a.streamListener(kind, data)
	}
	a.Observe("stream", map[string]any{"event": kind, "data": data})
}

// Journal appends one record to journal.jsonl.
func (a *Agent) Journal(kind string, fields map[string]any) {
	rec := map[string]any{"ts": round3(timeNow()), "turn": integer(a.Meta["turn"]), "kind": kind}
	for k, v := range fields {
		rec[k] = v
	}
	if raw, err := MarshalJSON(rec); err == nil {
		if f, err := os.OpenFile(filepath.Join(a.LogDir, "journal.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644); err == nil {
			_, _ = f.Write(append(raw, '\n'))
			_ = f.Close()
		}
	}
}

// LoadConfig reads config.json, or writes the default one when it is missing.
func (a *Agent) LoadConfig() {
	p := filepath.Join(a.H, "config.json")
	raw, err := os.ReadFile(p)
	if err != nil {
		cfg := copyMap(DefaultConfig)
		for k, v := range configDoc {
			cfg[k] = v
		}
		raw, _ = WriteJSON(p, cfg)
	}
	data, err := ParseJSON(raw)
	if err != nil {
		a.notes = append(a.notes, "[harness] config.json is not valid JSON ("+err.Error()+"); the previous settings stay in effect.")
		return
	}
	cfgMap := asMap(data)
	if cfgMap == nil {
		a.notes = append(a.notes, "[harness] config.json must be a JSON object; the previous settings stay in effect.")
		return
	}
	if err := ValidateCompaction(cfgMap["compaction"]); err != nil {
		a.notes = append(a.notes, "[harness] config.json is not valid JSON ("+err.Error()+"); the previous settings stay in effect.")
		return
	}
	if v, ok := cfgMap["progress_updates"]; ok {
		if _, isBool := v.(bool); !isBool {
			a.notes = append(a.notes, "[harness] config.json is not valid JSON (progress_updates must be true or false); the previous settings stay in effect.")
			return
		}
	}
	cfg := copyMap(DefaultConfig)
	for k, v := range cfgMap {
		cfg[k] = v
	}
	a.Cfg = cfg
}

// LoadPrompt reads prompt.md (writing a default when missing) and substitutes the real paths.
func (a *Agent) LoadPrompt() {
	p := filepath.Join(a.H, "prompt.md")
	raw, err := os.ReadFile(p)
	if err != nil {
		raw = []byte("You are a coding agent.\n")
		_ = os.WriteFile(p, raw, 0o644)
	}
	// The prompt names the transcript by its real path, wherever this session lives, and an image in the words of
	// the API whose format transcript.json is in.
	a.Prompt = strings.ReplaceAll(string(raw), "{transcript_path}", filepath.Join(a.H, "transcript.json"))
	a.Prompt = strings.ReplaceAll(a.Prompt, "{image_part}", a.provider.ImagePart())
	if truthy(a.Cfg["progress_updates"]) {
		a.Prompt += progressPrompt
	}
}

// SwitchAPI moves the session to another API; transcript.json is converted to that API's format.
func (a *Agent) SwitchAPI(model, provider string, settings map[string]any) error {
	a.LoadTranscriptIfEdited("between turns")
	old := a.provider.Name()
	items, err := ConvertItems(a.Items, old, provider)
	if err != nil {
		return fmt.Errorf("a session cannot move from %s to %s; start a new one", old, provider)
	}
	before, previous := len(a.Items), str(a.Cfg["model"])
	a.Items = items
	a.Cfg["model"] = model
	a.Cfg["provider"] = provider
	for k, v := range settings {
		a.Cfg[k] = v
	}
	a.provider = GetProvider(strPtr(provider))
	a.LoadPrompt() // the image note names the new format
	a.requestEnds = nil
	a.editedPending = false
	if before > 0 {
		a.notes = append(a.notes, "[harness] the person switched the model from "+previous+" to "+model+". "+
			filepath.Join(a.H, "transcript.json")+" was converted to the "+FormatName(provider)+
			" API format; earlier reasoning could not be carried over.")
		a.Journal("api_switch", map[string]any{"model": model, "before": old, "after": provider,
			"items_before": before, "items_after": len(items)})
		a.SaveTranscript(true)
		a.SaveMeta()
	}
	return nil
}

// AppendNote adds a harness note: a developer message, on Claude a mid-conversation system message where the model
// takes one (else user text), on Chat Completions user text.
func (a *Agent) AppendNote(text string) { a.provider.AddNote(a, text) }

// FlushNotes sends the queued notes as one.
func (a *Agent) FlushNotes() {
	if len(a.notes) > 0 {
		a.AppendNote(strings.Join(a.notes, "\n"))
		a.notes = nil
	}
}

// RepairToolPairs gives tool calls left without a result (a crash mid-turn) an error result, so the next request is
// valid. Returns how many were added.
func (a *Agent) RepairToolPairs() int {
	added := a.provider.PairCalls(&a.Items, noResultText)
	if added > 0 {
		a.notes = append(a.notes, fmt.Sprintf("[harness] %d tool call(s) had no result because the agent process "+
			"stopped before they returned; each got an error result. Re-run them if still needed.", added))
		a.Journal("tool_result_repair", map[string]any{"added": added})
		a.SaveTranscript(true)
		a.SaveMeta()
	}
	return added
}

// HandleRefusal: a response a safety classifier stopped ends the turn; nothing of it is kept or run.
func (a *Agent) HandleRefusal(resp map[string]any) string {
	details := get(resp, "refusal")
	if details == nil {
		for _, item := range anySlice(resp["output"]) {
			m := asMap(item)
			if m == nil || getStr(m, "type") != "message" {
				continue
			}
			for _, part := range anySlice(m["content"]) {
				if pm := asMap(part); pm != nil && getStr(pm, "type") == "refusal" {
					details = map[string]any{"type": "refusal"}
					break
				}
			}
			if details != nil {
				break
			}
		}
	}
	if details == nil {
		return ""
	}
	category := ""
	if dm := asMap(details); dm != nil {
		category = getStr(dm, "category")
	}
	a.Journal("refusal", map[string]any{"details": details, "discarded_blocks": len(anySlice(resp["output"]))})
	a.trace.Note(a.reqNo, "refusal", map[string]any{"category": category, "discarded_blocks": len(anySlice(resp["output"]))})
	a.Log("classifier refusal [" + orDefault(category, "unknown") + "] on " + str(a.Cfg["model"]) + ": stopped")
	out := "the model's safety classifier declined this turn"
	if category != "" {
		out += " (" + category + ")"
	}
	return out + "; nothing from that response was kept or run"
}

// SaveTranscript writes transcript.json; good=false never promotes it to last_good (a crashed turn).
func (a *Agent) SaveTranscript(good bool) {
	a.Meta["transcript_edit_pending"] = a.editedPending
	raw, err := WriteJSON(filepath.Join(a.H, "transcript.json"), map[string]any{"items": mapsToAny(a.Items)})
	if err != nil {
		a.Log("could not write transcript.json: " + err.Error())
		return
	}
	a.savedBytes = len(raw)
	a.transcriptSHA = sha256Hex(raw)
	a.savedLen = len(a.Items)
	a.Meta["transcript_sha"] = a.transcriptSHA
	// An edited transcript becomes "last good" only once the API has accepted it; a crashed turn never does.
	if good && !a.editedPending {
		_ = copyFile(filepath.Join(a.H, "transcript.json"), filepath.Join(a.StateDir, "transcript.last_good.json"))
	}
}

// LoadTranscriptIfEdited adopts an edited transcript.json. Items appended since the file was written are kept after
// the edited items.
func (a *Agent) LoadTranscriptIfEdited(when string) {
	p := filepath.Join(a.H, "transcript.json")
	raw, err := os.ReadFile(p)
	if err != nil {
		return
	}
	if sha256Hex(raw) == a.transcriptSHA {
		return
	}
	tail := a.Items[min(a.savedLen, len(a.Items)):]
	data, err := ParseJSON(raw)
	if err != nil {
		a.notes = append(a.notes, "[harness] transcript.json was edited but could not be loaded ("+err.Error()+
			"); the previous transcript is used.")
		a.transcriptSHA = sha256Hex(raw)
		return
	}
	var items []map[string]any
	if dm := asMap(data); dm != nil {
		items = mapsFromAny(dm["items"])
	} else {
		items = mapsFromAny(data)
	}
	if items == nil {
		a.notes = append(a.notes, `[harness] transcript.json was edited but could not be loaded (expected {"items": [ {...}, ... ]}); `+
			"the previous transcript is used.")
		a.transcriptSHA = sha256Hex(raw)
		return
	}
	before := a.savedLen
	old := a.Items[:min(before, len(a.Items))]
	a.trace.Edit(integer(a.Meta["turn"]), when, old, items)
	a.Items = append(append([]map[string]any{}, items...), tail...)
	a.transcriptSHA = sha256Hex(raw)
	a.editedPending = true
	a.Meta["transcript_edits"] = integer(a.Meta["transcript_edits"]) + 1
	kept := ""
	if len(tail) > 0 {
		kept = fmt.Sprintf("; the %d items of the current turn were appended after them", len(tail))
	}
	a.notes = append(a.notes, fmt.Sprintf("[harness] loaded your edited transcript.json (%d -> %d items%s).",
		before, len(items), kept))
	// Tokens: the context before the edit (the last request's real input, or the previous edit's estimate), and an
	// estimate of the edited context until the next request.
	t0 := 0
	if a.contextEst != nil {
		t0 = *a.contextEst
	} else {
		t0 = integer(a.Meta["last_context_tokens"])
	}
	t1, i0, i1 := EstimateTokens(t0, old, items)
	a.contextEst = t1
	var viewed any
	if when != "between turns" {
		viewed = viewedImages(old, items)
	}
	a.Journal("transcript_edit", map[string]any{"when": when, "items_before": before, "items_after": len(items),
		"tail": len(tail), "bytes_before": a.savedBytes, "bytes_after": len(raw),
		"tokens_before": nilIfZero(t0), "tokens_after_est": nilIntPtr(t1), "images_before": i0, "images_after": i1,
		"viewed": viewed})
	a.Observe("transcript_edit", map[string]any{"when": when, "before": before, "after": len(items),
		"bytes_before": a.savedBytes, "bytes_after": len(raw), "tokens_before": nilIfZero(t0),
		"tokens_after_est": nilIntPtr(t1), "images_before": i0, "images_after": i1, "viewed": viewed})
}

// Sync takes up what another gohan process did with this session since this one last saved it.
func (a *Agent) Sync() bool {
	disk := asMap(ReadJSONFile(filepath.Join(a.StateDir, "meta.json"), nil))
	theirs := ""
	if disk != nil {
		theirs = str(disk["transcript_sha"])
	}
	if theirs == "" || theirs == a.transcriptSHA {
		return false
	}
	raw, err := os.ReadFile(filepath.Join(a.H, "transcript.json"))
	if err != nil || sha256Hex(raw) != theirs {
		return false
	}
	a.LoadState()
	a.contextEst = nil
	return true
}

// SaveMeta writes .state/meta.json.
func (a *Agent) SaveMeta() {
	a.Meta["elapsed_s"] = round1(timeNow().Sub(unixTime(a.Meta["t0"])).Seconds())
	_, _ = WriteJSON(filepath.Join(a.StateDir, "meta.json"), a.Meta)
}

// LoadState resumes after a restart; returns whether a previous state existed.
func (a *Agent) LoadState() bool {
	meta := asMap(ReadJSONFile(filepath.Join(a.StateDir, "meta.json"), nil))
	if meta == nil {
		return false
	}
	for k, v := range meta {
		if k == "t0" {
			continue // the run's clock starts now; the session's counters continue
		}
		a.Meta[k] = v
	}
	a.Meta["restarts"] = integer(a.Meta["restarts"]) + 1
	a.editedPending = truthy(a.Meta["transcript_edit_pending"])
	p := filepath.Join(a.H, "transcript.json")
	if raw, err := os.ReadFile(p); err == nil {
		if data, err := ParseJSON(raw); err == nil {
			if dm := asMap(data); dm != nil {
				a.Items = mapsFromAny(dm["items"])
				a.transcriptSHA = sha256Hex(raw)
				a.savedLen = len(a.Items)
				return true
			}
		}
		good, err := os.ReadFile(filepath.Join(a.StateDir, "transcript.last_good.json"))
		if err == nil {
			if data, err := ParseJSON(good); err == nil {
				if dm := asMap(data); dm != nil {
					a.Items = mapsFromAny(dm["items"])
					a.transcriptSHA = ""
					a.savedLen = len(a.Items)
				}
			}
		}
	}
	return true
}

func strPtr(s string) *string { return &s }

func orDefault(s, def string) string {
	if s == "" {
		return def
	}
	return s
}

func nilIfZero(n int) any {
	if n == 0 {
		return nil
	}
	return n
}

func nilIntPtr(n *int) any {
	if n == nil {
		return nil
	}
	return *n
}

func clip(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n]
}

func unixTime(v any) time.Time { return time.Unix(int64(num(v)), 0) }

func round1(v any) float64 {
	return float64(int64(num(v)*10)) / 10
}

func round3(t time.Time) float64 {
	return float64(t.UnixNano()) / 1e9
}

func copyFile(src, dst string) error {
	raw, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	return os.WriteFile(dst, raw, 0o644)
}
