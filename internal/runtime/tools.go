package runtime

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

const (
	requiredArgsBash = "command"
	noResultText     = "[harness] this tool call has no result: the agent process stopped before it returned"
)

var requiredArgs = map[string][]string{"bash": {"command"}}

// ToolSpecs is the one tool, bash. Its description names the account commands run as.
func ToolSpecs(user string) []map[string]any {
	specs := toolSpecs(user)
	params := asMap(specs[0]["parameters"])
	props := asMap(params["properties"])
	props["description"] = map[string]any{
		"type": "string",
		"description": "Required: a clear, concise description of what this command does, in active voice and in the " +
			"person's language. Never use words like 'complex' or 'risk'; just describe what it does. " +
			"Use plain words, not internal reasoning. Do not echo the command's text, flags or file paths: " +
			"the person often reads this description without seeing the command. " +
			"For simple commands (git, npm, standard CLI tools), keep it brief (about 5–10 English words, " +
			"or similarly concise in the person's language): " +
			"ls → 'List files in current directory'; git status → 'Show working tree status'; " +
			"npm install → 'Install package dependencies'. " +
			"For commands harder to parse at a glance (pipes, obscure flags, etc.), add enough context to " +
			"clarify what they do: find . -name '*.tmp' -delete → 'Find and delete temporary files recursively'; " +
			"git reset --hard origin/main → 'Discard all local changes and match remote main'; " +
			"curl -s url | jq '.data[]' → 'Fetch JSON from URL and extract data array elements'.",
	}
	req := anySlice(params["required"])
	params["required"] = append(req, "description")
	return specs
}

func toolSpecs(user string) []map[string]any {
	return []map[string]any{{
		"type": "function",
		"name": "bash",
		"description": fmt.Sprintf("Run a bash command (bash -lc) as %s in the workdir from config.json. Returns "+
			"combined stdout+stderr and the exit code; the process group is killed after timeout_s seconds "+
			"(default from config.json). For a job that should keep running, start it detached and log to a file: "+
			"nohup CMD > LOG 2>&1 &  then read LOG later.", user),
		"parameters": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"command":   map[string]any{"type": "string"},
				"timeout_s": map[string]any{"type": "integer", "description": "seconds before the command is killed"},
			},
			"required":             []any{"command"},
			"additionalProperties": false,
		},
	}}
}

// InvalidArguments is why a tool call cannot run as given, or "". Streamed tool inputs can arrive truncated.
func InvalidArguments(name string, args any) string {
	m, ok := args.(map[string]any)
	if !ok {
		return name + ": arguments must be a JSON object; nothing was run"
	}
	var missing []string
	for _, k := range requiredArgs[name] {
		if _, ok := m[k].(string); !ok {
			missing = append(missing, k)
		}
	}
	if len(missing) > 0 {
		return fmt.Sprintf("%s: missing or invalid argument(s) %s; nothing was run. Received: %s", name,
			strings.Join(missing, ", "), clip(joinJSON(m), 500))
	}
	if name == "bash" {
		if t, ok := m["timeout_s"]; ok && t != nil {
			valid := false
			switch tv := t.(type) {
			case json.Number, float64, int:
				valid = true
			case string:
				valid = strings.TrimSpace(tv) != "" && isDigits(strings.TrimSpace(tv))
			}
			if !valid {
				return "bash: timeout_s must be a number of seconds; nothing was run"
			}
		}
	}
	return ""
}

func isDigits(s string) bool {
	for _, c := range s {
		if c < '0' || c > '9' {
			return false
		}
	}
	return true
}

// OutPath is where a bash command's full output goes.
func (a *Agent) OutPath(k int) string {
	return filepath.Join(a.OutDir, fmt.Sprintf("t%03d_c%d.txt", integer(a.Meta["turn"]), k))
}

// ToolBash runs one bash command as the configured user in the workdir; returns its combined output and exit line.
func (a *Agent) ToolBash(args map[string]any, k int) string {
	select {
	case <-a.toolsGate:
	default:
	}
	cmd := str(args["command"])
	rawTimeout := args["timeout_s"]
	if rawTimeout == nil {
		rawTimeout = a.Cfg["bash_timeout_s"]
		if rawTimeout == nil || num(rawTimeout) == 0 {
			rawTimeout = 120
		}
	}
	if num(rawTimeout) <= 0 || num(rawTimeout) != float64(int(num(rawTimeout))) {
		return fmt.Sprintf("bash: timeout_s must be a number of seconds, got %s; the command was not run",
			clip(joinJSON(rawTimeout), 200))
	}
	timeout := int(num(rawTimeout))
	if timeout < 1 || timeout > 86400 {
		return fmt.Sprintf("bash: timeout_s must be between 1 and 86400 seconds, got %d; the command was not run", timeout)
	}
	cwd := orDefault(str(a.Cfg["workdir"]), "/app")
	_ = os.MkdirAll(cwd, 0o755)
	outfile := a.OutPath(k)
	env := FilterEnv(EnvMap(), asMap(a.Cfg["shell_environment_policy"]))
	env["GOHAN_SESSION"] = a.H
	if a.PreBashHook != nil {
		if blocked := a.PreBashHook(cmd); blocked != "" {
			return "bash: blocked by hook: " + blocked
		}
	}
	t1 := timeNow()
	shell := "bash"
	for _, s := range []string{"bash", "sh"} {
		if _, err := exec.LookPath(s); err == nil {
			shell = s
			break
		}
	}
	f, err := os.Create(outfile)
	if err != nil {
		return fmt.Sprintf("bash: could not open the output file (%v)", err)
	}
	_, _ = f.WriteString("$ " + cmd + "\n")
	_ = f.Sync()
	c := exec.Command(shell, "-lc", cmd)
	c.Dir = cwd
	c.Stdout = f
	c.Stderr = f
	c.Stdin = nil
	c.Env = envSlice(env)
	c.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := c.Start(); err != nil {
		_ = f.Close()
		return fmt.Sprintf("bash: could not start (%v)", err)
	}
	a.procMu.Lock()
	a.proc = c
	cancelled := a.ctx.Err() != nil
	a.procMu.Unlock()
	if cancelled {
		_ = killProcessGroup(c)
	}
	killed := false
	done := make(chan error, 1)
	go func() { done <- c.Wait() }()
	var werr error
	select {
	case werr = <-done:
	case <-time.After(time.Duration(timeout) * time.Second):
		killed = true
		_ = killProcessGroup(c)
		werr = <-done
	case <-a.ctx.Done():
		_ = killProcessGroup(c)
		werr = <-done
	}
	a.procMu.Lock()
	a.proc = nil
	a.procMu.Unlock()
	_ = f.Close()
	if a.CheckCancel() != nil { // cancel killed it: the turn ends, the output is not shown to the model
		return ""
	}
	dur := timeNow().Sub(t1).Seconds()
	if a.PostBashHook != nil {
		a.PostBashHook(cmd, exitCode(werr), dur)
	}
	raw := readOutput(outfile)
	text := strings.ReplaceAll(string(raw), "\x00", "")
	prefix := "$ " + cmd + "\n"
	text = strings.TrimPrefix(text, prefix)
	a.Meta["bash_calls"] = integer(a.Meta["bash_calls"]) + 1
	a.Journal("tool_result", map[string]any{"tool": "bash", "exit_code": exitCode(werr), "killed": killed,
		"duration_s": round1(dur), "chars": len(text), "output": outfile})
	limit := integer(a.Cfg["tool_output_max_chars"])
	if limit == 0 {
		limit = 40000
	}
	shown := TruncateMiddle(text, limit, outfile)
	tail := fmt.Sprintf("[exit %d, %.1fs]", exitCode(werr), dur)
	if killed {
		tail = fmt.Sprintf("[killed after %ds timeout]", timeout)
	}
	if strings.TrimSpace(shown) != "" {
		return strings.TrimRight(shown, "\n") + "\n" + tail
	}
	return tail
}

func exitCode(err error) int {
	if err == nil {
		return 0
	}
	var ee *exec.ExitError
	if errorsAs(err, &ee) {
		return ee.ExitCode()
	}
	return -1
}

// readOutput reads at most 4 MB of a command's output, middle-truncated when longer.
func readOutput(path string) []byte {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer func() { _ = f.Close() }()
	st, _ := f.Stat()
	size := st.Size()
	if size <= 4_000_000 {
		raw, _ := os.ReadFile(path)
		return raw
	}
	head := make([]byte, 2_000_000)
	_, _ = f.Read(head)
	_, _ = f.Seek(size-2_000_000, 0)
	tail := make([]byte, 2_000_000)
	_, _ = f.Read(tail)
	note := fmt.Sprintf("\n…[%d bytes omitted here; full output: %s]…\n", size-4_000_000, path)
	return append(append(head, []byte(note)...), tail...)
}

func envSlice(env map[string]string) []string {
	keys := make([]string, 0, len(env))
	for k := range env {
		keys = append(keys, k)
	}
	sortStrings(keys)
	out := make([]string, 0, len(keys))
	for _, k := range keys {
		out = append(out, k+"="+env[k])
	}
	return out
}

func killProcessGroup(c *exec.Cmd) error {
	if c == nil || c.Process == nil {
		return nil
	}
	return syscall.Kill(-c.Process.Pid, syscall.SIGKILL)
}
