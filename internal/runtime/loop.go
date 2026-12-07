package runtime

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"
)

// ---- compaction ---------------------------------------------------------------------------------------------------- //

func (a *Agent) compactionEvent(kind string, fields map[string]any) {
	a.Journal(kind, fields)
	a.Observe(kind, fields)
}

// CompactContext summarizes the older part of the conversation when the configured threshold is passed (or forced
// after an overflow error). Returns whether the context was replaced by a summary.
func (a *Agent) CompactContext(force bool) bool {
	opts := CompactionSettings(a.Cfg)
	if !truthy(opts["enabled"]) {
		return false
	}
	before := ContextTokens(a)
	limit := compactionThreshold(a.Cfg, opts)
	if !force && (limit == nil || before <= *limit) {
		return false
	}
	prepared := PrepareCompaction(a.Items, integer(opts["keep_recent_tokens"]))
	if prepared == nil {
		return false
	}
	if a.CheckCancel() != nil {
		return false
	}
	original, originalCfg := a.Items, copyMap(a.Cfg)
	lastContext, contextEst := integer(a.Meta["last_context_tokens"]), a.contextEst
	originalSHA := a.transcriptSHA
	reason := "threshold"
	if force {
		reason = "overflow"
	}
	a.Observe("compaction_start", map[string]any{"tokens_before": before, "reason": reason})
	summary := ""
	type task struct {
		messages []map[string]any
		previous string
		split    bool
	}
	tasks := []task{{prepared.History, prepared.Previous, false}}
	if len(prepared.Prefix) > 0 {
		tasks = append(tasks, task{prepared.Prefix, "", true})
	}
	for _, t := range tasks {
		if len(t.messages) == 0 && t.previous == "" {
			continue
		}
		content := compactionPrompt(t.messages, a.provider, t.previous, t.split)
		req := &summaryRequest{agent: a, cfg: copyMap(originalCfg), prompt: compactionSystem, tools: nil}
		req.items = []map[string]any{a.provider.User([]map[string]any{{"type": "input_text", "text": content}})}
		cap := 16384
		if truthy(originalCfg["max_output_tokens"]) {
			cap = integer(originalCfg["max_output_tokens"])
		}
		if w := integer(originalCfg["context_window"]); w > 0 {
			cap = min(cap, w-Estimate(mapsToAny(req.items))-Estimate(req.prompt)-1024)
		}
		if cap < 256 {
			a.compactionEvent("compaction_failed", map[string]any{"error": "not enough context space to generate a summary"})
			a.Meta["last_context_tokens"], a.contextEst = lastContext, contextEst
			a.SaveMeta()
			return false
		}
		extra := copyMap(asMap(originalCfg["request_extra"]))
		for _, key := range []string{"tools", "tool_choice", "parallel_tool_calls", "messages", "input", "system",
			"instructions", "max_tokens", "max_completion_tokens", "max_output_tokens", "response_format", "text"} {
			delete(extra, key)
		}
		req.cfg["max_output_tokens"] = cap
		req.cfg["parallel_tool_calls"] = true
		req.cfg["request_extra"] = extra
		a.compacting = true
		a.summaryReq = req
		resp, err := a.callModelAs(req)
		a.compacting = false
		a.summaryReq = nil
		if err != nil {
			var me *ModelError
			if errors.As(err, &me) {
				a.compactionEvent("compaction_failed", map[string]any{"error": a.FailureText(me)})
			} else if err == ErrCancelled {
				a.Meta["last_context_tokens"], a.contextEst = lastContext, contextEst
				a.SaveMeta()
				return false
			} else {
				a.compactionEvent("compaction_failed", map[string]any{"error": err.Error()})
			}
			a.Meta["last_context_tokens"], a.contextEst = lastContext, contextEst
			a.SaveMeta()
			return false
		}
		a.Account(resp)
		a.Meta["last_context_tokens"], a.contextEst = lastContext, contextEst
		_, calls, reply := a.provider.Digest(resp, false)
		bad := str(resp["status"]) != "completed" || len(calls) > 0 || strings.TrimSpace(reply) == "" ||
			resp["refusal"] != nil || str(resp["stop_reason"]) == "refusal"
		if !bad {
			for _, item := range mapsFromAny(resp["output"]) {
				for _, part := range mapsFromAny(item["content"]) {
					if str(part["type"]) == "refusal" {
						bad = true
					}
				}
			}
		}
		if bad {
			// Keep the error out of model context; the person's original history remains authoritative.
			a.compactionEvent("compaction_failed", map[string]any{
				"error": "the summary was empty, incomplete, refused, or contained tool calls"})
			a.Meta["last_context_tokens"], a.contextEst = lastContext, contextEst
			a.SaveMeta()
			return false
		}
		prefix := ""
		if t.split {
			prefix = "## Current Task (Early Messages)\n"
		}
		summary += prefix + strings.TrimSpace(reply) + "\n\n"
	}
	summary = strings.TrimSuffix(summary, "\n\n")
	a.Meta["last_context_tokens"], a.contextEst = lastContext, contextEst
	a.SaveMeta()
	if a.CheckCancel() != nil {
		return false
	}
	replacement := []map[string]any{a.provider.User([]map[string]any{{"type": "input_text",
		"text": compactionPrefix + summary + compactionSuffix}})}
	replacement = append(replacement, prepared.Kept...)
	if summary == "" || Estimate(mapsToAny(replacement)) >= Estimate(mapsToAny(original)) {
		a.compactionEvent("compaction_failed", map[string]any{"error": "the summary would not reduce the context"})
		return false
	}
	// A concurrent transcript edit must win over the summary of the old version.
	a.LoadTranscriptIfEdited("before the call")
	if a.transcriptSHA != originalSHA {
		a.compactionEvent("compaction_failed", map[string]any{"error": "the transcript changed while summarizing; kept the edit"})
		return false
	}
	archive := filepath.Join(a.OutDir, fmt.Sprintf("compaction-%04d-%s.json", integer(a.Meta["turn"]), hex32()[:8]))
	_, _ = WriteJSON(archive, map[string]any{"items": mapsToAny(original)})
	a.trace.Edit(integer(a.Meta["turn"]), "compaction", original, replacement)
	a.Items = replacement
	a.requestEnds = nil
	delete(a.Meta, "compaction_usage")
	a.contextEst = nil
	ct := ContextTokens(a)
	a.contextEst = &ct
	a.editedPending = true
	a.SaveTranscript(true)
	a.SaveMeta()
	a.compactionEvent("compaction", map[string]any{"tokens_before": before, "estimated_tokens_after": ct,
		"old_items": len(original), "new_items": len(replacement), "archive": archive, "reason": reason})
	return true
}

// callModelAs makes a model call with another request's input (a summary), sharing cancellation, transport and
// accounting with the agent.
func (a *Agent) callModelAs(req *summaryRequest) (map[string]any, error) {
	savedItems, savedCfg, savedPrompt, savedTools := a.Items, a.Cfg, a.Prompt, a.toolsOverride
	a.Items, a.Cfg, a.Prompt = req.items, req.cfg, req.prompt
	a.toolsOverride = func() []map[string]any { return req.tools }
	resp, err := a.CallModel()
	a.Items, a.Cfg, a.Prompt, a.toolsOverride = savedItems, savedCfg, savedPrompt, savedTools
	return resp, err
}

// ---- the loop ------------------------------------------------------------------------------------------------------- //

// StatusLine is the one-line status appended after every turn.
func (a *Agent) StatusLine() string {
	m := a.Meta
	cost := ""
	if truthy(m["cost_known"]) {
		cost = fmt.Sprintf(" | $%s", fmt2(num(m["cost_usd"])))
	}
	window := ""
	if w := integer(a.Cfg["context_window"]); w > 0 {
		window = fmt.Sprintf(" / %s", comma(w))
	}
	elapsed := (float64(timeNow().Unix()) - num(m["t0"])) / 60
	return fmt.Sprintf("[harness] turn %d | context %s%s tokens | total in %s (cached %s) out %s%s | %s min elapsed",
		integer(m["turn"]), comma(integer(m["last_context_tokens"])), window, comma(integer(m["input_tokens"])),
		comma(integer(m["cached_tokens"])), comma(integer(m["output_tokens"])), cost, fmt1(elapsed))
}

// Finish ends a run: writes result.md and the journal record.
func (a *Agent) Finish(status, summary string) {
	a.Meta["status"] = status
	a.Meta["finish_summary"] = summary
	_ = os.WriteFile(filepath.Join(a.LogDir, "result.md"), []byte("# "+status+"\n\n"+summary+"\n"), 0o644)
	a.Journal("finish", map[string]any{"status": status, "summary": clip(summary, 2000)})
	a.SaveTranscript(true)
	a.SaveMeta()
	cost := fmt.Sprintf("$%s", fmt2(num(a.Meta["cost_usd"])))
	if !truthy(a.Meta["cost_known"]) {
		cost = "cost unknown"
	}
	a.Log(fmt.Sprintf("finished: %s after %d turns, %s", status, integer(a.Meta["turn"]), cost))
}

// Start loads state, config and prompt; returns whether an earlier run of this session was resumed.
func (a *Agent) Start() (bool, error) {
	resumed := a.LoadState()
	a.LoadConfig()
	a.provider = GetProvider(strPtr(str(a.Cfg["provider"])))
	a.LoadPrompt()
	if resumed {
		a.RepairToolPairs()
	}
	return resumed, nil
}

// Run is headless: work on task.md until the model replies without a tool call or a stop condition is reached.
func (a *Agent) Run() int {
	if err := a.sessionLock(); err != nil {
		a.Log(err.Error())
		return 1
	}
	defer a.releaseLock()
	resumed, err := a.Start()
	if err != nil {
		a.Log(err.Error())
		return 1
	}
	if !resumed {
		task := "No task given."
		if raw, err := os.ReadFile(filepath.Join(a.H, "task.md")); err == nil {
			task = string(raw)
		}
		a.Items = []map[string]any{a.provider.User([]map[string]any{{"type": "input_text", "text": task}})}
		a.SaveTranscript(true)
		a.Log(fmt.Sprintf("start: model=%s effort=%s api=%s", str(a.Cfg["model"]), str(a.Cfg["reasoning_effort"]),
			str(a.Cfg["api_base"])))
	} else {
		a.Log(fmt.Sprintf("resumed at turn %d (%d items)", integer(a.Meta["turn"]), len(a.Items)))
	}
	status, summary, err := a.RunTurn(false)
	if err != nil {
		if errors.Is(err, ErrCancelled) {
			a.Finish("interrupted", "interrupted by the user")
			return 130
		}
		a.Log("crash: " + err.Error())
		a.Meta["status"] = "error"
		a.Meta["crashes"] = integer(a.Meta["crashes"]) + 1
		a.Meta["finish_summary"] = "harness process crashed; see .state/last_error.txt"
		_ = os.WriteFile(filepath.Join(a.StateDir, "last_error.txt"), []byte(err.Error()), 0o644)
		a.SaveTranscript(false)
		a.SaveMeta()
		return 1
	}
	a.Finish(status, summary)
	if status == "error" || status == "stopped_usage_limit" {
		return 1
	}
	return 0
}

// AddUserContext: interactive, between turns: something the person shares without asking for a turn (e.g. !command).
func (a *Agent) AddUserContext(text string) {
	a.LoadTranscriptIfEdited("between turns")
	a.Items = append(a.Items, a.provider.User([]map[string]any{{"type": "input_text", "text": text}}))
	a.Journal("user", map[string]any{"text": text, "context_only": true})
	a.SaveTranscript(true)
}

// Submit is interactive: add the person's message (and any images) and run one turn. Returns (status, reply or
// summary).
func (a *Agent) Submit(text string, images []map[string]any) (string, string, error) {
	a.ResetCancel()
	if err := a.CheckCancel(); err != nil {
		return "", "", err
	}
	a.Sync()
	a.LoadTranscriptIfEdited("between turns") // e.g. edited by the person with /context
	a.FlushNotes()
	parts := []map[string]any{{"type": "input_text", "text": text}}
	parts = append(parts, images...)
	a.Items = append(a.Items, a.provider.User(parts))
	a.Journal("user", map[string]any{"text": text, "images": len(images)})
	a.Meta["status"] = "running"
	a.SaveTranscript(true)
	status, summary, err := a.RunTurn(true)
	if err != nil {
		return status, summary, err
	}
	if status == "replied" || status == "done" {
		a.Meta["status"] = "idle"
		a.Meta["finish_summary"] = nil
	} else {
		a.Meta["status"] = status
		a.Meta["finish_summary"] = summary
	}
	if status == "error" {
		a.Journal("turn_end", map[string]any{"status": status, "summary": summary})
	}
	a.SaveMeta()
	return status, summary, nil
}

// Interrupted: the person stopped the turn. Close tool calls left without a result so the transcript stays valid.
func (a *Agent) Interrupted() {
	for _, callID := range a.provider.OpenCalls(a.Items) {
		a.Items = append(a.Items, a.provider.ToolResult(callID, "[interrupted by the user before this finished]"))
	}
	a.notes = append(a.notes, "[harness] the user interrupted your previous turn.")
	a.Journal("interrupt", nil)
	a.Meta["status"] = "idle"
	a.ResetCancel()
	a.SaveTranscript(true)
	a.SaveMeta()
}

var (
	effortRe      = regexp.MustCompile(`(?i)\beffort\b|\breasoning_effort\b`)
	imageRe       = regexp.MustCompile(`(?i)image|vision|multimodal`)
	reasoningRe   = regexp.MustCompile(`(?i)reasoning|encrypted|thinking|signature|thought`)
	contextFullRe = regexp.MustCompile(`(?i)context (length|window)|maximum context|prompt is too long|` +
		`input token count.*exceeds|exceeded the model's context size`)
)

// RunTurn calls the model and runs its tools until the turn ends; returns (status, summary). A turn ends when the
// model replies without a tool call (summary = the reply; status "done" headless, "replied" interactive) or a stop
// condition is reached.
func (a *Agent) RunTurn(interactive bool) (string, string, error) {
	startTurn := integer(a.Meta["turn"])
	emptyReplies := 0
	var progress *Reminder
	if truthy(a.Cfg["progress_updates"]) {
		progress = NewReminder()
	}
	overflowCompacted := false
	for {
		m := a.Meta
		maxTurns := integer(a.Cfg["max_turns"])
		if a.Cfg["max_turns"] == nil {
			maxTurns = 1_000_000_000
		}
		if integer(m["turn"])-startTurn >= maxTurns {
			return "stopped_max_turns", fmt.Sprintf("max_turns=%s reached", str(a.Cfg["max_turns"])), nil
		}
		if a.Cfg["max_cost_usd"] != nil && num(m["cost_usd"]) >= num(a.Cfg["max_cost_usd"]) {
			return "stopped_max_cost", fmt.Sprintf("max_cost_usd=%s reached", str(a.Cfg["max_cost_usd"])), nil
		}
		if err := a.CheckCancel(); err != nil {
			return "", "", err
		}
		a.LoadTranscriptIfEdited("before the call")
		a.FlushNotes()
		for _, q := range a.TakePending(0) {
			parts := []map[string]any{{"type": "input_text", "text": q.Text}}
			parts = append(parts, q.Images...)
			a.Items = append(a.Items, a.provider.User(parts))
			a.Journal("user", map[string]any{"text": q.Text, "queued": true, "images": len(q.Images)})
			a.Observe("delivered", map[string]any{"text": q.Text, "images": mapsToAny(q.Images)})
		}
		m["turn"] = integer(m["turn"]) + 1
		if !overflowCompacted {
			a.CompactContext(false)
		}
		if a.Cfg["max_cost_usd"] != nil && num(m["cost_usd"]) >= num(a.Cfg["max_cost_usd"]) {
			return "stopped_max_cost", fmt.Sprintf("max_cost_usd=%s reached", str(a.Cfg["max_cost_usd"])), nil
		}
		if progress != nil {
			if note := progress.Note(); note != "" {
				a.notes = append(a.notes, note)
				a.Journal("progress_reminder", map[string]any{"count": progress.Sent})
				a.SaveTranscript(true)
			}
		}
		a.Observe("model_call", map[string]any{"turn": integer(m["turn"])})
		var checkpoint map[string]any
		if truthy(CompactionSettings(a.Cfg)["enabled"]) {
			checkpoint = usageCheckpoint(a)
		}
		resp, err := a.CallModel()
		if err != nil {
			var me *ModelError
			if !errors.As(err, &me) {
				var needLogin interface{ Error() string }
				if errors.As(err, &needLogin) || true {
					if errors.Is(err, ErrCancelled) {
						return "", "", err
					}
					// sign-in problems (NeedLogin / AuthError) end the turn with their message
					return "error", err.Error(), nil
				}
			}
			// An effort validation error cannot be repaired by rewriting the conversation or dropping thinking.
			if me.Status == 400 && effortRe.MatchString(me.Body) {
				return "error", a.FailureText(me), nil
			}
			if truthy(CompactionSettings(a.Cfg)["enabled"]) && compactionOverflow(me) {
				if !overflowCompacted && a.CompactContext(true) {
					overflowCompacted = true
					continue
				}
				window := ""
				if w := integer(a.Cfg["context_window"]); w > 0 {
					window = fmt.Sprintf(" of %s", comma(w))
				}
				return "context_full", fmt.Sprintf("the context no longer fits the model's window%s tokens "+
					"(last request: %s tokens before this turn)", window, comma(integer(m["last_context_tokens"]))), nil
			}
			lastGood := filepath.Join(a.StateDir, "transcript.last_good.json")
			if a.editedPending && me.rejectsTranscriptEdit() && fileExists(lastGood) {
				if data := asMap(ReadJSONFile(lastGood, nil)); data != nil {
					a.Items = mapsFromAny(data["items"])
					reason := "stream validation"
					if me.Status == 400 || me.Status == 422 {
						reason = fmt.Sprintf("HTTP %d", me.Status)
					}
					a.notes = append(a.notes, fmt.Sprintf("[harness] the API rejected your edited transcript (%s); "+
						"the last accepted transcript was restored. Error: %s", reason, clip(me.Body, 1500)))
					a.Journal("transcript_revert", map[string]any{"error": clip(me.Body, 1500)})
					a.editedPending = false
					a.SaveTranscript(true)
					a.SaveMeta()
					continue
				}
			}
			if me.Status == 400 && unpairedRe.MatchString(me.Body) && a.RepairToolPairs() > 0 {
				continue
			}
			if ((me.Status == 400 || me.Status == 422) && imageRe.MatchString(me.Body) ||
				(me.Status == 200 && imageInputError(me.Body))) && a.provider.StripImages(a.Items) > 0 {
				// A rejected image part poisons every later request, including crash resumes: drop the attachments
				// and keep going rather than losing the run.
				if me.Status == 400 || me.Status == 422 {
					a.notes = append(a.notes, fmt.Sprintf("[harness] the API rejected an attached image (HTTP %d), "+
						"so every image attached so far was removed from your transcript. Inspect such files with "+
						"bash before viewing them. Error: %s", me.Status, clip(me.Body, 1000)))
				}
				a.Journal("image_strip", map[string]any{"error": clip(me.Body, 1000)})
				a.SaveTranscript(true)
				a.SaveMeta()
				continue
			}
			if me.Status == 400 && reasoningRe.MatchString(me.Body) && a.provider.StripReasoning(&a.Items) > 0 {
				// Encrypted reasoning only verifies for the model that produced it, e.g. after /model.
				a.notes = append(a.notes, "[harness] the API rejected earlier reasoning items (HTTP 400), so "+
					"they were removed from your transcript. Error: "+clip(me.Body, 1000))
				a.Journal("reasoning_strip", map[string]any{"error": clip(me.Body, 1000)})
				a.SaveTranscript(true)
				a.SaveMeta()
				continue
			}
			if me.Code == usageLimitCode {
				return "stopped_usage_limit", "Usage limit reached on your ChatGPT plan (or on Freehand's share " +
					"of it). Manage usage: https://chatgpt.com/settings/usage", nil
			}
			if me.Code == "context_length_exceeded" || contextFullRe.MatchString(me.Body) {
				window := ""
				if w := integer(a.Cfg["context_window"]); w > 0 {
					window = fmt.Sprintf(" of %s", comma(w))
				}
				return "context_full", fmt.Sprintf("the context no longer fits the model's window%s tokens "+
					"(last request: %s tokens before this turn)", window, comma(integer(m["last_context_tokens"]))), nil
			}
			return "error", a.FailureText(me), nil
		}
		a.editedPending = false // the API accepted what we sent
		a.Account(resp)
		overflowCompacted = false
		if checkpoint != nil {
			cp := copyMap(checkpoint)
			cp["tokens"] = integer(m["last_context_tokens"])
			a.Meta["compaction_usage"] = cp
		}
		if refused := a.HandleRefusal(resp); refused != "" {
			a.SaveTranscript(true)
			a.SaveMeta()
			return "stopped_refusal", refused, nil
		}
		newItems, calls, reply := a.provider.Digest(resp, truthy(a.Cfg["keep_reasoning_items"]))
		if len(calls) == 0 && strings.TrimSpace(reply) == "" && str(resp["status"]) != "incomplete" {
			// A completed API request can still contain no answer. Retry without adding empty assistant turns
			// or extra harness notes to the context; the trace and usage keep every attempt.
			emptyReplies++
			for _, item := range newItems {
				if str(item["role"]) == "user" {
					a.Items = append(a.Items, item)
				}
			}
			a.SaveTranscript(true)
			a.SaveMeta()
			if emptyReplies >= 3 {
				return "error", "the model returned no assistant text or tool calls in 3 consecutive responses; " +
					"no final answer was received", nil
			}
			a.Log(fmt.Sprintf("model returned no assistant text or tool calls; retrying in %gs (%d/2)", retryDelay,
				emptyReplies))
			a.Observe("retry", map[string]any{"reason": "the model sent an empty reply", "status": nil,
				"wait_s": retryDelay, "attempt": emptyReplies, "max_retries": 2, "layer": "empty"})
			if err := a.Sleep(retryDelay); err != nil {
				return "", "", err
			}
			continue
		}
		emptyReplies = 0
		if progress != nil {
			progress.Observe(reply)
		}
		a.Items = append(a.Items, newItems...)
		if str(resp["status"]) == "incomplete" {
			a.notes = append(a.notes, "[harness] the model response was cut off: "+joinJSON(resp["incomplete_details"]))
		}
		if reply != "" {
			a.Journal("assistant", map[string]any{"text": reply})
		}
		if resp["input_transformations"] != nil { // Anthropic: thinking blocks the API dropped (e.g. after edits)
			a.Journal("input_transformations", map[string]any{"entries": resp["input_transformations"]})
		}
		for k, call := range calls {
			if err := a.CheckCancel(); err != nil {
				return "", "", err
			}
			name := call.Name
			var args map[string]any
			var result string
			if err := jsonUnmarshal([]byte(orDefault(call.Arguments, "{}")), &args); err != nil {
				args = map[string]any{}
				result = fmt.Sprintf("%s: arguments are not valid JSON (%v)", name, err)
			} else if call.Invalid != "" {
				result = call.Invalid
			} else {
				result = InvalidArguments(name, args)
			}
			m["tool_calls"] = integer(m["tool_calls"]) + 1
			a.Journal("tool_call", map[string]any{"tool": name, "args": joinJSON(args)}) // whole: replay needs it
			outPath := ""
			if name == "bash" && result == "" {
				outPath = a.OutPath(k + 1)
			}
			a.Observe("tool_start", map[string]any{"name": name, "args": args, "output": nilIfStr(outPath)})
			if result == "" {
				switch name {
				case "bash":
					result = a.ToolBash(args, k+1)
				default:
					result = "unknown tool " + name
				}
			}
			if a.CheckCancel() != nil {
				return "", "", err
			}
			a.Items = append(a.Items, a.provider.ToolResult(call.CallID, result))
			a.Observe("tool_end", map[string]any{"name": name, "args": args, "result": result})
		}
		a.LoadTranscriptIfEdited("mid-turn") // edited through bash during this turn: keep the edit
		a.FlushNotes()                       // so transcript.json is exactly what the next call sends
		if truthy(a.Cfg["status_line"]) {
			a.AppendNote(a.StatusLine())
		}
		a.SaveTranscript(true)
		a.SaveMeta()
		a.Log(strings.TrimPrefix(a.StatusLine(), "[harness] ") + fmt.Sprintf(" | %d tool calls | %d items",
			len(calls), len(a.Items)))
		// A reply cut off by the output limit is not the model's decision to stop: it gets another call.
		if len(calls) == 0 && str(resp["status"]) != "incomplete" {
			if interactive {
				return "replied", reply, nil
			}
			return "done", reply, nil
		}
	}
}

func nilIfStr(s string) any {
	if s == "" {
		return nil
	}
	return s
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// ---- the session lock ----------------------------------------------------------------------------------------------- //

var lockFH *os.File

// sessionLock takes an advisory lock per session directory so two processes cannot corrupt one session.
func (a *Agent) sessionLock() error {
	_ = os.MkdirAll(a.StateDir, 0o755)
	f, err := os.OpenFile(filepath.Join(a.StateDir, "session.lock"), os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		return fmt.Errorf("session %s is already running in another gohan process", filepath.Base(a.H))
	}
	lockFH = f
	return nil
}

func (a *Agent) releaseLock() {
	if lockFH != nil {
		_ = syscall.Flock(int(lockFH.Fd()), syscall.LOCK_UN)
		_ = lockFH.Close()
		lockFH = nil
	}
}

func jsonUnmarshal(b []byte, v any) error { return jsonUnmarshalImpl(b, v) }
