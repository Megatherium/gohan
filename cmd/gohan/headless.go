package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"gohan/internal/runtime"
	"gohan/internal/session"
)

const jsonSchema = 1

// jsonEvents prints one JSON object per line on stdout for what the agent does (`gohan -p --json`).
type jsonEvents struct{ out io.Writer }

var streamEvents = map[string]string{"response.output_text.delta": "text",
	"response.reasoning_summary_text.delta": "reasoning"}

func (j *jsonEvents) emit(obj map[string]any) {
	raw, _ := json.Marshal(obj)
	_, _ = j.out.Write(append(raw, '\n'))
}

func (j *jsonEvents) observe(kind string, data map[string]any) {
	switch kind {
	case "stream":
		if name := streamEvents[fmt.Sprint(data["event"])]; name != "" {
			delta := ""
			if d, ok := data["data"].(map[string]any); ok {
				delta = fmt.Sprint(d["delta"])
			}
			j.emit(map[string]any{"type": name, "delta": delta})
		}
	case "model_call":
		j.emit(map[string]any{"type": "model_call", "turn": data["turn"]})
	case "tool_start":
		j.emit(map[string]any{"type": "tool_start", "name": data["name"], "args": data["args"]})
	case "tool_end":
		j.emit(map[string]any{"type": "tool_end", "name": data["name"], "result": fmt.Sprint(data["result"])})
	case "transcript_edit":
		m := map[string]any{"type": "context_edit"}
		for k, v := range data {
			m[k] = v
		}
		j.emit(m)
	case "retry", "transport_fallback", "compaction_start", "compaction", "compaction_failed":
		m := map[string]any{"type": kind}
		for k, v := range data {
			m[k] = v
		}
		j.emit(m)
	}
}

// renderer prints activity on stderr for a headless run: one line per model call, tool calls grouped, the status.
type renderer struct{ out io.Writer }

func (r *renderer) observe(kind string, data map[string]any) {
	switch kind {
	case "tool_start":
		args, _ := data["args"].(map[string]any)
		desc := ""
		if args != nil {
			desc = fmt.Sprint(args["description"])
		}
		cmd := ""
		if args != nil {
			cmd = fmt.Sprint(args["command"])
		}
		if desc != "" && desc != "<nil>" {
			fmt.Fprintf(r.out, "· %s\n", desc)
		} else {
			fmt.Fprintf(r.out, "$ %s\n", clipLine(cmd, 120))
		}
	case "tool_end":
		result := fmt.Sprint(data["result"])
		lines := strings.Split(strings.TrimRight(result, "\n"), "\n")
		if len(lines) > 3 {
			lines = append(lines[:3], "…")
		}
		for _, l := range lines {
			fmt.Fprintf(r.out, "  %s\n", clipLine(l, 200))
		}
	case "transcript_edit":
		fmt.Fprintf(r.out, "· context edited (%v -> %v items)\n", data["before"], data["after"])
	case "retry":
		fmt.Fprintf(r.out, "· retrying (%v) in %vs\n", data["reason"], data["wait_s"])
	case "compaction":
		fmt.Fprintf(r.out, "· context compacted (%v -> %v tokens)\n", data["tokens_before"], data["estimated_tokens_after"])
	}
}

func clipLine(s string, n int) string {
	s = strings.ReplaceAll(s, "\n", " ")
	if len(s) > n {
		return s[:n] + "…"
	}
	return s
}

// runPrint: headless: one task, activity on stderr, the model's final reply on stdout. With -c or --resume the task
// is the next message of an earlier session; `-` reads the task from standard input.
func runPrint(task string, cwd string, opts *options) int {
	if strings.TrimSpace(task) == "-" {
		raw, _ := io.ReadAll(os.Stdin)
		task = string(raw)
	}
	if strings.TrimSpace(task) == "" {
		fmt.Fprintln(os.Stderr, "No task: give it after -p, or use `-p -` and write it to standard input.")
		return 2
	}
	var d string
	if opts.resume != nil && *opts.resume != "" {
		d = session.Find(*opts.resume)
		if d == "" {
			fmt.Fprintf(os.Stderr, "No single session matches %q (see `gohan sessions --all`).\n", *opts.resume)
			return 2
		}
	} else if opts.cont || opts.resume != nil {
		if found := session.ForCWD(cwd, false); len(found) > 0 {
			d = fmt.Sprint(found[0]["path"])
		} else {
			fmt.Fprintln(os.Stderr, "No earlier session in this directory; starting a new one.")
		}
	}
	var out io.Writer = os.Stderr
	var ev *jsonEvents
	if opts.json {
		ev = &jsonEvents{out: os.Stdout}
	}
	rend := &renderer{out: out}
	if d != "" {
		bound := opts.provider != "" || opts.apiBase != "" || opts.apiKeyEnv != ""
		if bound {
			fmt.Fprintln(os.Stderr, "Ignored for a resumed session: --provider, --api-base, --api-key-env.")
		}
		rc, summary := runHeadless(d, rend, ev, strings.TrimSpace(task), opts.overrides(false))
		if summary != "" {
			if rc == 0 {
				fmt.Println(summary)
			} else {
				fmt.Fprintln(os.Stderr, summary)
			}
		}
		return rc
	}
	trusted := session.Trust(cwd) == true
	if !trusted && len(session.ProjectFiles(cwd)) > 0 {
		fmt.Fprintln(os.Stderr, "This folder is not trusted, so its AGENTS.md and project skills are left out. "+
			"To load them, start an interactive session and answer the trust prompt.")
	}
	nd, err := session.Create(cwd, false, opts.overrides(true))
	if err != nil {
		return fail(err.Error())
	}
	d = nd
	agent := runtime.New(d)
	agent.LogToStderr = false
	agent.LoadConfig()
	if problem := session.CredentialsProblem(agent.Cfg); problem != "" {
		os.RemoveAll(d)
		os.RemoveAll(runtime.TraceDir(d))
		fmt.Fprintln(os.Stderr, problem)
		if ev != nil {
			ev.emit(map[string]any{"type": "result", "status": "error", "summary": problem})
		}
		return 2
	}
	_ = os.WriteFile(filepath.Join(d, "task.md"), []byte(session.ContextBlock(cwd, trusted)+strings.TrimSpace(task)+"\n"), 0o644)
	rc, summary := runHeadless(d, rend, ev, "", nil)
	if summary != "" {
		if rc == 0 {
			fmt.Println(summary)
		} else {
			fmt.Fprintln(os.Stderr, summary)
		}
	}
	return rc
}

// runHeadless runs a session without the interface. A new one works on its task.md; with message an earlier one
// gets that as its next message and ends when the model replies.
func runHeadless(dir string, rend *renderer, ev *jsonEvents, message string, overrides map[string]any) (int, string) {
	agent := runtime.New(dir)
	agent.LogToStderr = false
	agent.Observer = func(kind string, data map[string]any) {
		rend.observe(kind, data)
		if ev != nil {
			ev.observe(kind, data)
		}
	}
	if ev != nil {
		ev.emit(map[string]any{"type": "session", "schema": jsonSchema, "id": filepath.Base(dir), "path": dir,
			"version": runtime.Version, "resumed": message != ""})
	}
	rc, status, summary := 0, "", ""
	if message == "" {
		rc = agent.Run()
		status, summary = fmt.Sprint(agent.Meta["status"]), fmt.Sprint(agent.Meta["finish_summary"])
		if summary == "<nil>" {
			summary = ""
		}
	} else {
		agent.Start()
		for k, v := range overrides {
			agent.Cfg[k] = v
		}
		if problem := session.CredentialsProblem(agent.Cfg); problem != "" {
			fmt.Fprintln(os.Stderr, problem)
			if ev != nil {
				ev.emit(map[string]any{"type": "result", "status": "error", "summary": problem, "session": dir})
			}
			return 2, ""
		}
		var err error
		status, summary, err = agent.Submit(message, nil)
		if err != nil {
			fmt.Fprintln(os.Stderr, err.Error())
			status = "error"
		}
		if status == "error" || status == "stopped_usage_limit" {
			rc = 1
		}
	}
	if ev != nil {
		m := agent.Meta
		ev.emit(map[string]any{"type": "result", "status": status, "summary": summary, "session": dir,
			"model": agent.Cfg["model"],
			"usage": map[string]any{"model_calls": m["model_calls"], "tool_calls": m["tool_calls"],
				"input_tokens": m["input_tokens"], "cached_tokens": m["cached_tokens"],
				"cache_write_tokens": m["cache_write_tokens"], "output_tokens": m["output_tokens"],
				"cost_usd": m["cost_usd"]}})
		return rc, ""
	}
	fmt.Fprintf(os.Stderr, "· %s · session %s\n", status, dir)
	return rc, summary
}
