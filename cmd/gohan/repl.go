package main

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"

	"gohan/internal/auth"
	"gohan/internal/runtime"
	"gohan/internal/session"

	"github.com/atotto/clipboard"
	"github.com/chzyer/readline"
	"golang.org/x/sys/unix"
	"golang.org/x/term"
)

type turnResult struct {
	status, summary string
	err             error
}

// runInteractive: an interactive session in cwd. A reply without a tool call ends the turn; the next message
// continues the session. Ctrl-C stops the turn; Ctrl-D quits.
func runInteractive(cwd string, opts *options) int {
	isTTY := term.IsTerminal(int(os.Stdin.Fd()))

	var d string
	if opts.resume != nil && *opts.resume != "" {
		d = session.Find(*opts.resume)
		if d == "" {
			return fail("No single session matches " + *opts.resume)
		}
	} else if opts.resume != nil && *opts.resume == "" {
		found := session.ForCWD(cwd, true)
		if len(found) == 0 {
			fmt.Fprintln(os.Stderr, "No earlier session in this directory; starting a new one.")
		} else if isTTY {
			if picked, ok := pickResumeSession(found); ok && picked != "" {
				d = picked
			}
		} else {
			d = fmt.Sprint(found[0]["path"])
		}
	} else if opts.cont {
		if found := session.ForCWD(cwd, true); len(found) > 0 {
			d = fmt.Sprint(found[0]["path"])
		} else {
			fmt.Fprintln(os.Stderr, "No earlier session in this directory; starting a new one.")
		}
	}

	if d != "" && opts.fork {
		before := filepath.Base(d)
		forked, err := session.Fork(d)
		if err != nil {
			return fail(err.Error())
		}
		d = forked
		fmt.Fprintf(os.Stderr, "Forked %s into %s.\n", before, filepath.Base(d))
	}

	if d == "" {
		if session.Trust(cwd) == nil && (len(session.ProjectFiles(cwd)) > 0 || len(session.Skills(cwd, true)) > len(session.Skills(cwd, false))) {
			if isTTY {
				trusted, ok := askTrustHuh(cwd)
				if !ok {
					return 0
				}
				_ = session.SetTrust(cwd, trusted)
			} else {
				fmt.Println("This folder has an AGENTS.md or project skills. Load them into the model's context?")
				fmt.Print("Trust this folder? [y/N]: ")
				sc := bufio.NewScanner(os.Stdin)
				if sc.Scan() {
					ans := strings.ToLower(strings.TrimSpace(sc.Text()))
					_ = session.SetTrust(cwd, ans == "y" || ans == "yes")
				}
			}
		}
		nd, err := session.Create(cwd, true, opts.overrides(true))
		if err != nil {
			return fail(err.Error())
		}
		d = nd
		if opts.task != "" {
			_ = os.WriteFile(filepath.Join(d, "task.md"), []byte(session.ContextBlock(cwd, session.Trust(cwd) == true)+
				strings.TrimSpace(opts.task)+"\n"), 0o644)
		}
	}

	agent := runtime.New(d)
	agent.LogToStderr = false
	rend := &renderer{out: os.Stdout} // tool calls and context edits as they happen
	agent.Observer = rend.observe
	if _, err := agent.Start(); err != nil {
		return fail(err.Error())
	}
	for k, v := range opts.overrides(false) {
		agent.Cfg[k] = v
	}

	sess := newInteractiveSession(agent, d, cwd, os.Stdout)
	setupDue := session.CredentialsProblem(sess.agent.Cfg) != ""
	if setupDue && !isTTY {
		fmt.Fprintln(os.Stderr, session.CredentialsProblem(sess.agent.Cfg))
		return 2
	}

	fmt.Printf("gohan %s · %s via %s · %s\n", runtime.Version, sess.agent.Cfg["model"], runtime.FormatName(sess.agent.Provider().Name()), sess.dir)
	fmt.Println("Type a message. /help lists commands, Ctrl-C stops the turn, Ctrl-D quits.")

	if setupDue && isTTY {
		sess.login()
	}

	if isTTY {
		return runInteractiveTTY(sess, opts.task)
	}
	return runInteractivePipe(sess, opts.task)
}

func printTurnResult(sess *interactiveSession, r turnResult) {
	if r.err != nil {
		fmt.Println("·", r.err.Error())
	} else if r.status == "replied" {
		fmt.Println()
		fmt.Println(r.summary)
		fmt.Println()
	} else {
		fmt.Printf("· %s: %s\n", r.status, clipLine(r.summary, 400))
	}
	fmt.Println(dim(sess.agent.StatusLine()))
}

func runShellCommand(sess *interactiveSession, text string) {
	cmd := strings.TrimPrefix(text, "!")
	cmd = strings.TrimPrefix(cmd, "!")
	c := exec.Command("bash", "-lc", cmd)
	c.Dir = sess.cwd
	out, err := c.CombinedOutput()
	fmt.Print(string(out))
	if err != nil {
		fmt.Println("[exit]", err)
	}
	sess.agent.AddUserContext("The person ran `" + cmd + "` themselves in the terminal; its output:\n\n" + string(out))
}

func slashCompleter() *readline.PrefixCompleter {
	return readline.NewPrefixCompleter(
		readline.PcItem("/help"),
		readline.PcItem("/quit"),
		readline.PcItem("/exit"),
		readline.PcItem("/new"),
		readline.PcItem("/resume"),
		readline.PcItem("/login"),
		readline.PcItem("/logout"),
		readline.PcItem("/model"),
		readline.PcItem("/effort",
			readline.PcItem("none"),
			readline.PcItem("low"),
			readline.PcItem("medium"),
			readline.PcItem("high"),
			readline.PcItem("xhigh"),
			readline.PcItem("max"),
		),
		readline.PcItem("/provider",
			readline.PcItem("openai-responses"),
			readline.PcItem("anthropic"),
			readline.PcItem("openai-chat"),
		),
		readline.PcItem("/context"),
		readline.PcItem("/status"),
		readline.PcItem("/compact"),
		readline.PcItem("/copy"),
	)
}

func runInteractiveTTY(sess *interactiveSession, first string) int {
	_ = os.MkdirAll(auth.Home(), 0o700)
	rl, err := readline.NewEx(&readline.Config{
		Prompt:          "\n› ",
		HistoryFile:     filepath.Join(auth.Home(), "history"),
		HistoryLimit:    500,
		AutoComplete:    slashCompleter(),
		InterruptPrompt: "^C",
		EOFPrompt:       "",
	})
	if err != nil {
		return runInteractivePipe(sess, first)
	}
	defer func() { _ = rl.Close() }()

	if first != "" {
		if rc, quit := runTurnTTY(sess, first); quit {
			return rc
		}
	}

	idleInterrupts := 0
	for {
		line, err := rl.Readline()
		if err != nil {
			if errors.Is(err, readline.ErrInterrupt) {
				idleInterrupts++
				if idleInterrupts >= 2 {
					fmt.Println()
					return 130
				}
				fmt.Println("· Ctrl-C again to quit; Ctrl-D also quits.")
				continue
			}
			if errors.Is(err, io.EOF) {
				fmt.Println()
				return 0
			}
			return 0
		}
		idleInterrupts = 0
		text := strings.TrimSpace(line)
		if text == "" {
			continue
		}
		if strings.HasPrefix(text, "/") {
			if rc, quit := slash(sess, text); quit {
				return rc
			}
			continue
		}
		if strings.HasPrefix(text, "!") {
			runShellCommand(sess, text)
			continue
		}
		if session.CredentialsProblem(sess.agent.Cfg) != "" {
			if sess.login() {
				sess.say("Your message is back in the input: Enter sends it.", styleDim)
				_, _ = rl.WriteStdin([]byte(text))
			}
			continue
		}
		if rc, quit := runTurnTTY(sess, text); quit {
			return rc
		}
	}
}

// runTurnTTY runs a single agent turn while polling stdin non-destructively for mid-turn queued messages and
// catching SIGINT/SIGTERM to cancel the turn cleanly before handing stdin back to readline.
func runTurnTTY(sess *interactiveSession, text string) (int, bool) {
	done := make(chan turnResult, 1)
	go func() {
		s, m, err := sess.agent.Submit(text, nil)
		done <- turnResult{s, m, err}
	}()

	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGINT, syscall.SIGTERM)
	defer signal.Stop(sigs)

	stopR, stopW, pipeErr := os.Pipe()
	lines := make(chan string)
	readerDone := make(chan struct{})
	if pipeErr == nil {
		go pollStdinLines(int(os.Stdin.Fd()), int(stopR.Fd()), lines, readerDone)
	} else {
		close(readerDone)
	}
	stopReader := func() {
		if pipeErr == nil {
			_ = stopW.Close()
			<-readerDone
			_ = stopR.Close()
		}
	}

	for {
		select {
		case r := <-done:
			stopReader()
			printTurnResult(sess, r)
			return 0, false
		case line, ok := <-lines:
			if !ok {
				lines = nil
				continue
			}
			q := strings.TrimSpace(line)
			if q == "" {
				continue
			}
			if strings.HasPrefix(q, "/") {
				fmt.Println("· (a command is ignored while the model works; Ctrl-C stops the turn)")
				continue
			}
			sess.agent.QueueMessage(q, nil)
			fmt.Println("· queued for the model's next step (↑ to take back is not available; it is sent as written)")
		case <-sigs:
			sess.agent.Cancel()
			<-done
			stopReader()
			sess.agent.Interrupted()
			fmt.Println("· interrupted")
			fmt.Println(dim(sess.agent.StatusLine()))
			return 0, false
		}
	}
}

func pollStdinLines(stdinFd, stopFd int, lines chan<- string, done chan<- struct{}) {
	defer close(done)
	defer close(lines)
	var lineBuf []byte
	readBuf := make([]byte, 256)
	fds := []unix.PollFd{
		{Fd: int32(stdinFd), Events: unix.POLLIN},
		{Fd: int32(stopFd), Events: unix.POLLIN},
	}
	for {
		fds[0].Revents = 0
		fds[1].Revents = 0
		_, err := unix.Poll(fds, -1)
		if err != nil {
			if errors.Is(err, unix.EINTR) {
				continue
			}
			return
		}
		if fds[1].Revents != 0 {
			return
		}
		if fds[0].Revents&unix.POLLIN == 0 {
			if fds[0].Revents&(unix.POLLHUP|unix.POLLERR) != 0 {
				return
			}
			continue
		}
		n, err := unix.Read(stdinFd, readBuf)
		if n <= 0 || err != nil {
			return
		}
		for _, b := range readBuf[:n] {
			if b == '\n' {
				lines <- string(lineBuf)
				lineBuf = lineBuf[:0]
			} else if b != '\r' {
				lineBuf = append(lineBuf, b)
			}
		}
	}
}

func runInteractivePipe(sess *interactiveSession, first string) int {
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGINT, syscall.SIGTERM)
	defer signal.Stop(sigs)

	done := make(chan turnResult, 1)
	running := false
	lines := make(chan string)
	go func() {
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 64*1024), 16<<20)
		for sc.Scan() {
			lines <- sc.Text()
		}
		close(lines)
	}()
	idleInterrupts := 0
	for {
		if first != "" {
			text := first
			first = ""
			running = true
			idleInterrupts = 0
			go func() {
				s, m, err := sess.agent.Submit(text, nil)
				done <- turnResult{s, m, err}
			}()
		} else {
			if !running {
				fmt.Print("\n› ")
			}
			select {
			case line, ok := <-lines:
				if !ok {
					if running {
						sess.agent.Cancel()
						continue
					}
					fmt.Println()
					return 0
				}
				text := strings.TrimSpace(line)
				if text == "" {
					continue
				}
				if running {
					if strings.HasPrefix(text, "/") {
						fmt.Println("· (a command is ignored while the model works; Ctrl-C stops the turn)")
						continue
					}
					sess.agent.QueueMessage(text, nil)
					fmt.Println("· queued for the model's next step (↑ to take back is not available; it is sent as written)")
					continue
				}
				if strings.HasPrefix(text, "/") {
					if rc, quit := slash(sess, text); quit {
						return rc
					}
					continue
				}
				if strings.HasPrefix(text, "!") {
					runShellCommand(sess, text)
					continue
				}
				running = true
				idleInterrupts = 0
				go func() {
					s, m, err := sess.agent.Submit(text, nil)
					done <- turnResult{s, m, err}
				}()
			case r := <-done:
				running = false
				printTurnResult(sess, r)
			case <-sigs:
				if running {
					sess.agent.Cancel()
					<-done
					running = false
					sess.agent.Interrupted()
					fmt.Println("· interrupted")
					fmt.Println(dim(sess.agent.StatusLine()))
					continue
				}
				idleInterrupts++
				if idleInterrupts >= 2 {
					fmt.Println()
					return 130
				}
				fmt.Println("· Ctrl-C again to quit; Ctrl-D also quits.")
			}
		}
	}
}

// slash handles /commands between turns; returns (exit code, quit).
func slash(sess *interactiveSession, text string) (int, bool) {
	fields := strings.Fields(text)
	cmd := fields[0]
	arg := strings.TrimSpace(strings.TrimPrefix(text, cmd))
	switch cmd {
	case "/quit", "/exit", "/q":
		return 0, true
	case "/help", "/?":
		fmt.Println(`/help              this list
/quit, /exit       leave (Ctrl-D)
/new               start a new session in this folder (run ` + "`gohan`" + ` again)
/resume ID         continue another session (run ` + "`gohan --resume ID`" + `)
/login             sign in with ChatGPT, or save an API key
/logout            remove the ChatGPT sign-in or a saved API key
/model NAME        switch the model for the next turn
/effort LEVEL      none | low | medium | high | xhigh | max
/provider NAME     openai-responses | anthropic | openai-chat
/context           open transcript.json in $EDITOR; your edits are adopted before the next turn
/status            the session's status line
/compact           summarize the older context now (needs compaction.enabled)
/copy              copy the last reply to the clipboard`)
	case "/login":
		sess.login()
	case "/logout":
		sess.logout()
	case "/status":
		fmt.Println(sess.agent.StatusLine())
	case "/model":
		if arg == "" {
			fmt.Println("model:", sess.agent.Cfg["model"])
			break
		}
		sess.agent.Cfg["model"] = arg
		sess.agent.Cfg["context_window"] = session.ContextWindow(arg)
		fmt.Println("model:", arg)
	case "/effort":
		if arg == "" {
			fmt.Println("effort:", sess.agent.Cfg["reasoning_effort"])
			break
		}
		sess.agent.Cfg["reasoning_effort"] = arg
		fmt.Println("effort:", arg)
	case "/provider":
		if arg == "" {
			fmt.Println("provider:", sess.agent.Cfg["provider"])
			break
		}
		if err := sess.agent.SwitchAPI(fmt.Sprint(sess.agent.Cfg["model"]), arg, nil); err != nil {
			fmt.Println("·", err.Error())
		} else {
			fmt.Println("provider:", arg, "(transcript converted to", runtime.FormatName(arg), "format)")
		}
	case "/compact":
		if sess.agent.CompactContext(true) {
			fmt.Println("· context compacted")
		} else {
			fmt.Println("· compaction did not run (is compaction.enabled true in config.json, and is there older context?)")
		}
	case "/context":
		sess.agent.SaveTranscript(true)
		editor := os.Getenv("EDITOR")
		if editor == "" {
			editor = os.Getenv("VISUAL")
		}
		if editor == "" {
			editor = "vi"
		}
		path := filepath.Join(sess.agent.H, "transcript.json")
		fmt.Println("transcript:", path)
		c := exec.Command("bash", "-lc", editor+" "+fmt.Sprintf("%q", path))
		c.Stdin, c.Stdout, c.Stderr = os.Stdin, os.Stdout, os.Stderr
		_ = c.Run()
	case "/copy":
		last := ""
		for i := len(sess.agent.Items) - 1; i >= 0; i-- {
			if fmt.Sprint(sess.agent.Items[i]["role"]) == "assistant" {
				last = contentOf(sess.agent.Items[i]["content"])
				break
			}
		}
		if last == "" {
			fmt.Println("· no reply to copy yet")
			break
		}
		if err := clipboard.WriteAll(last); err != nil {
			fmt.Println("·", err)
		} else {
			fmt.Println("· copied")
		}
	default:
		fmt.Println("unknown command", cmd, "(/help lists them)")
	}
	return 0, false
}

func contentOf(content any) string {
	switch t := content.(type) {
	case string:
		return t
	case []any:
		var sb strings.Builder
		for _, p := range t {
			if m, ok := p.(map[string]any); ok {
				if s, ok := m["text"].(string); ok {
					sb.WriteString(s)
				}
			}
		}
		return sb.String()
	}
	return ""
}
