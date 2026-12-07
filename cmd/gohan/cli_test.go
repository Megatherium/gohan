package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

type writerFunc func([]byte) (int, error)

func (f writerFunc) Write(p []byte) (int, error) { return f(p) }

var binary string

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "gohan-bin")
	if err != nil {
		panic(err)
	}
	binary = filepath.Join(dir, "gohan")
	build := exec.Command("go", "build", "-o", binary, ".")
	build.Stderr = os.Stderr
	if err := build.Run(); err != nil {
		fmt.Fprintln(os.Stderr, "build failed:", err)
		os.RemoveAll(dir)
		os.Exit(1)
	}
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

// fakeAPI scripts a Responses API: the first call runs a command, the second replies.
func fakeAPI(t *testing.T) *httptest.Server {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/responses" {
			http.NotFound(w, r)
			return
		}
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		var out []any
		if len(req["input"].([]any)) <= 1 {
			out = append(out, map[string]any{"type": "function_call", "call_id": "c1", "name": "bash",
				"arguments": `{"command": "echo ported > port.txt; cat port.txt", "description": "Write and show a file"}`})
		} else {
			out = append(out, map[string]any{"type": "message", "role": "assistant", "id": "m",
				"content": []any{map[string]any{"type": "output_text", "text": "The file says ported."}}})
		}
		raw, _ := json.Marshal(map[string]any{"id": "r", "status": "completed", "output": out, "model": "gpt-6-astra",
			"usage": map[string]any{"input_tokens": 10, "output_tokens": 5}})
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(raw)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func runCLI(t *testing.T, dir string, args ...string) (string, string, int) {
	t.Helper()
	cmd := exec.Command(binary, args...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOHAN_HOME="+filepath.Join(dir, "home"), "GOHAN_TEST_KEY=test",
		"OPENAI_API_KEY=", "HOME="+dir)
	var stdout, stderr strings.Builder
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err := cmd.Run()
	rc := 0
	if ee, ok := err.(*exec.ExitError); ok {
		rc = ee.ExitCode()
	} else if err != nil {
		t.Fatal(err)
	}
	return stdout.String(), stderr.String(), rc
}

func TestHeadlessRunPrintsTheReplyOnStdout(t *testing.T) {
	srv := fakeAPI(t)
	dir := t.TempDir()
	stdout, stderr, rc := runCLI(t, dir, "-p", "write port.txt and tell me what it says", "--api-base", srv.URL,
		"--api-key-env", "GOHAN_TEST_KEY")
	_ = stderr
	if rc != 0 {
		t.Fatalf("rc=%d stdout=%q stderr=%q", rc, stdout, stderr)
	}
	if strings.TrimSpace(stdout) != "The file says ported." {
		t.Errorf("stdout should be only the final reply: %q", stdout)
	}
	if raw, err := os.ReadFile(filepath.Join(dir, "port.txt")); err != nil || strings.TrimSpace(string(raw)) != "ported" {
		t.Errorf("the command should have run in the session's workdir: %q %v", raw, err)
	}
	sessions := filepath.Join(dir, "home", "sessions")
	entries, _ := os.ReadDir(sessions)
	if len(entries) != 1 {
		t.Fatalf("one session directory expected: %v", entries)
	}
	sd := filepath.Join(sessions, entries[0].Name())
	for _, name := range []string{"transcript.json", "config.json", "prompt.md", "task.md", "log/journal.jsonl",
		"log/outputs/t001_c1.txt", ".state/meta.json", "log/result.md"} {
		if _, err := os.Stat(filepath.Join(sd, name)); err != nil {
			t.Errorf("%s missing: %v", name, err)
		}
	}
	task, _ := os.ReadFile(filepath.Join(sd, "task.md"))
	if !strings.HasPrefix(string(task), "<context>\n<environment>\ncwd: "+dir) {
		t.Errorf("task.md should start with the context block: %q", task)
	}
	if _, err := os.Stat(filepath.Join(dir, "home", "trace")); err != nil {
		t.Errorf("the call trace lives beside the sessions: %v", err)
	}
	// `gohan -c -p ...` continues that session; the fake replies without a tool call on the second message
	stdout, _, rc = runCLI(t, dir, "-c", "-p", "and now?", "--api-base", srv.URL, "--api-key-env", "GOHAN_TEST_KEY")
	if rc != 0 || !strings.HasPrefix(stdout, "The file says ported.") {
		t.Errorf("continue: rc=%d stdout=%q", rc, stdout)
	}
	entries, _ = os.ReadDir(sessions)
	if len(entries) != 1 {
		t.Errorf("-c must reuse the session: %d sessions", len(entries))
	}
}

func TestHeadlessJSONEvents(t *testing.T) {
	srv := fakeAPI(t)
	dir := t.TempDir()
	stdout, stderr, rc := runCLI(t, dir, "-p", "go", "--json", "--api-base", srv.URL, "--api-key-env", "GOHAN_TEST_KEY")
	if rc != 0 {
		t.Fatalf("rc=%d stderr=%q", rc, stderr)
	}
	var types []string
	for _, line := range strings.Split(strings.TrimSpace(stdout), "\n") {
		var ev map[string]any
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			t.Fatalf("not JSON: %q (%v)", line, err)
		}
		types = append(types, fmt.Sprint(ev["type"]))
	}
	want := "session model_call tool_start tool_end model_call result"
	if strings.Join(types, " ") != want {
		t.Errorf("events: %v", types)
	}
	if strings.TrimSpace(stderr) == "" {
		t.Error("activity goes to stderr")
	}
}

func TestInteractiveSessionTypesReceivesAndExits(t *testing.T) {
	srv := fakeAPI(t)
	dir := t.TempDir()
	cmd := exec.Command(binary, "--api-base", srv.URL, "--api-key-env", "GOHAN_TEST_KEY")
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOHAN_HOME="+filepath.Join(dir, "home"), "GOHAN_TEST_KEY=test", "HOME="+dir)
	stdinReader, stdin := io.Pipe()
	cmd.Stdin = stdinReader
	var mu sync.Mutex
	var out strings.Builder
	cmd.Stdout = writerFunc(func(p []byte) (int, error) { mu.Lock(); defer mu.Unlock(); return out.Write(p) })
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	_, _ = stdin.Write([]byte("hello there\n"))
	snapshot := func() string { mu.Lock(); defer mu.Unlock(); return out.String() }
	deadline := time.Now().Add(20 * time.Second)
	for time.Now().Before(deadline) && !strings.Contains(snapshot(), "[harness] turn") {
		time.Sleep(50 * time.Millisecond)
	}
	_, _ = stdin.Write([]byte("/quit\n"))
	_ = stdin.Close()
	if err := cmd.Wait(); err != nil {
		t.Fatalf("interactive run: %v\n%s", err, snapshot())
	}
	s := snapshot()
	if !strings.Contains(s, "The file says ported.") || !strings.Contains(s, "[harness] turn") ||
		!strings.Contains(s, "Write and show a file") || !strings.Contains(s, "ported") {
		t.Errorf("interactive output should show the tool call, the reply and the status line:\n%s", s)
	}
}

func TestStatusDoctorAndSessionsCommands(t *testing.T) {
	dir := t.TempDir()
	out, _, rc := runCLI(t, dir, "--version")
	if rc != 0 || !strings.HasPrefix(out, "gohan ") {
		t.Errorf("version: %q", out)
	}
	out, _, rc = runCLI(t, dir, "doctor")
	if rc != 0 || !strings.Contains(out, "home directory writable") {
		t.Errorf("doctor: rc=%d %q", rc, out)
	}
	out, _, rc = runCLI(t, dir, "status")
	if rc != 0 || !strings.Contains(out, "Home: "+filepath.Join(dir, "home")) || !strings.Contains(out, "ChatGPT sign-in: none") {
		t.Errorf("status: rc=%d %q", rc, out)
	}
	out, _, rc = runCLI(t, dir, "sessions")
	if rc != 0 || !strings.Contains(out, "No sessions") {
		t.Errorf("sessions: rc=%d %q", rc, out)
	}
	if _, _, rc = runCLI(t, dir, "-p"); rc != 2 {
		t.Errorf("no task: rc=%d", rc)
	}
	if _, stderr, rc := runCLI(t, dir, "login", "nope"); rc != 2 || !strings.Contains(stderr, "Unknown service") {
		t.Errorf("login: rc=%d %q", rc, stderr)
	}
	if _, _, rc = runCLI(t, dir, "--unknown-flag"); rc != 2 {
		t.Errorf("unknown flag: rc=%d", rc)
	}
	if out, _, rc = runCLI(t, dir, "login", "--help"); rc != 0 || !strings.Contains(out, "--key-env") {
		t.Errorf("login --help: rc=%d %q", rc, out)
	}
	if out, _, rc = runCLI(t, dir, "gc", "--dry-run"); rc != 0 || !strings.Contains(out, "would reclaim") {
		t.Errorf("gc --dry-run: rc=%d %q", rc, out)
	}
	// --flag=value and --resume=ID forms work via Cobra/pflag
	srv := fakeAPI(t)
	stdout, stderr, rc := runCLI(t, dir, "-p=say ok", "--api-base="+srv.URL, "--api-key-env=GOHAN_TEST_KEY")
	if rc != 0 || strings.TrimSpace(stdout) != "The file says ported." {
		t.Fatalf("flag=value: rc=%d stdout=%q stderr=%q", rc, stdout, stderr)
	}
	sessionsDir := filepath.Join(dir, "home", "sessions")
	entries, _ := os.ReadDir(sessionsDir)
	if len(entries) != 1 {
		t.Fatalf("expected 1 session, got %v", entries)
	}
	sid := entries[0].Name()
	out, _, rc = runCLI(t, dir, "sessions")
	if rc != 0 {
		t.Errorf("sessions list: rc=%d %q", rc, out)
	}
	out, _, rc = runCLI(t, dir, "sessions", "export", sid[:8])
	if rc != 0 || !strings.Contains(out, "The file says ported.") {
		t.Errorf("sessions export: rc=%d %q", rc, out)
	}
	out, _, rc = runCLI(t, dir, "-p", "continue", "--resume", sid[:8], "--api-base", srv.URL, "--api-key-env", "GOHAN_TEST_KEY")
	if rc != 0 || strings.TrimSpace(out) != "The file says ported." {
		t.Errorf("resume space-arg: rc=%d %q", rc, out)
	}
	out, _, rc = runCLI(t, dir, "-p", "continue2", "--resume="+sid[:8], "--api-base="+srv.URL, "--api-key-env=GOHAN_TEST_KEY")
	if rc != 0 || strings.TrimSpace(out) != "The file says ported." {
		t.Errorf("resume=ID: rc=%d %q", rc, out)
	}
	out, _, rc = runCLI(t, dir, "sessions", "rm", sid[:8])
	if rc != 0 || !strings.Contains(out, "moved to") {
		t.Errorf("sessions rm: rc=%d %q", rc, out)
	}
}
