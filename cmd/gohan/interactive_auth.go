package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"gohan/internal/auth"
	"gohan/internal/runtime"
	"gohan/internal/session"

	"charm.land/bubbles/v2/key"
	tea "charm.land/bubbletea/v2"
	"charm.land/huh/v2"
	"charm.land/huh/v2/spinner"
	"charm.land/lipgloss/v2"
	"github.com/atotto/clipboard"
)

var (
	styleDim    = lipgloss.NewStyle().Faint(true)
	styleBold   = lipgloss.NewStyle().Bold(true)
	styleAccent = lipgloss.NewStyle().Foreground(lipgloss.Color("12"))
	styleOK     = lipgloss.NewStyle().Foreground(lipgloss.Color("10"))
	styleWarn   = lipgloss.NewStyle().Foreground(lipgloss.Color("11"))
	styleErr    = lipgloss.NewStyle().Foreground(lipgloss.Color("9"))
)

func dim(s string) string { return styleDim.Render(s) }

type selectOption struct {
	label string
	value string
}

type authPrompter interface {
	Select(title, subtitle string, options []selectOption, filterable bool) (string, bool)
	Secret(title, subtitle string) (string, bool)
	Confirm(title, subtitle, yesLabel, noLabel string) (bool, bool)
	Wait(label string, fn func(ctx context.Context) error) (bool, error)
}

type huhPrompter struct{}

func huhKeyMap(allowEscQuit bool) *huh.KeyMap {
	km := huh.NewDefaultKeyMap()
	if allowEscQuit {
		km.Quit = key.NewBinding(key.WithKeys("esc", "ctrl+c"))
	} else {
		km.Quit = key.NewBinding(key.WithKeys("ctrl+c"))
	}
	return km
}

func (huhPrompter) Select(title, subtitle string, options []selectOption, filterable bool) (string, bool) {
	if len(options) == 0 {
		return "", false
	}
	huhOpts := make([]huh.Option[string], 0, len(options))
	for _, opt := range options {
		huhOpts = append(huhOpts, huh.NewOption(opt.label, opt.value))
	}
	chosen := options[0].value
	sel := huh.NewSelect[string]().
		Title(title).
		Description(subtitle).
		Options(huhOpts...).
		Filtering(filterable).
		Value(&chosen)
	form := huh.NewForm(huh.NewGroup(sel)).
		WithKeyMap(huhKeyMap(!filterable)).
		WithShowHelp(true)
	if err := form.Run(); err != nil {
		return "", false
	}
	return chosen, true
}

func (huhPrompter) Secret(title, subtitle string) (string, bool) {
	var val string
	inp := huh.NewInput().
		Title(title).
		Description(subtitle).
		EchoMode(huh.EchoModePassword).
		Value(&val)
	form := huh.NewForm(huh.NewGroup(inp)).
		WithKeyMap(huhKeyMap(true)).
		WithShowHelp(true)
	if err := form.Run(); err != nil {
		return "", false
	}
	cleaned := strings.Join(strings.Fields(val), "")
	return cleaned, true
}

func (huhPrompter) Confirm(title, subtitle, yesLabel, noLabel string) (bool, bool) {
	chosen := true
	sel := huh.NewSelect[bool]().
		Title(title).
		Description(subtitle).
		Options(
			huh.NewOption(yesLabel, true),
			huh.NewOption(noLabel, false),
		).
		Filtering(false).
		Value(&chosen)
	form := huh.NewForm(huh.NewGroup(sel)).
		WithKeyMap(huhKeyMap(true)).
		WithShowHelp(true)
	if err := form.Run(); err != nil {
		return false, false
	}
	return chosen, true
}

func (huhPrompter) Wait(label string, fn func(ctx context.Context) error) (bool, error) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	err := spinner.New().
		Title(" " + label + " (Ctrl-C to cancel)").
		Context(ctx).
		ActionWithErr(fn).
		Run()
	if err != nil {
		if errors.Is(err, tea.ErrInterrupted) || errors.Is(err, context.Canceled) {
			return false, nil
		}
		return true, err
	}
	return true, nil
}

type interactiveSession struct {
	agent          *runtime.Agent
	dir            string
	cwd            string
	prompter       authPrompter
	out            io.Writer
	openBrowser    func(string) error
	clipboardWrite func(string) error
}

func newInteractiveSession(agent *runtime.Agent, dir, cwd string, out io.Writer) *interactiveSession {
	return &interactiveSession{
		agent:          agent,
		dir:            dir,
		cwd:            cwd,
		prompter:       huhPrompter{},
		out:            out,
		clipboardWrite: clipboard.WriteAll,
	}
}

func (s *interactiveSession) say(text string, style lipgloss.Style) {
	if text == "" {
		return
	}
	fmt.Fprintln(s.out, style.Render(text))
}

func (s *interactiveSession) sayPlain(text string) {
	if text == "" {
		return
	}
	fmt.Fprintln(s.out, text)
}

func (s *interactiveSession) login() bool {
	missing := session.CredentialsProblem(s.agent.Cfg) != ""
	title := "Sign in"
	subtitle := "Pick how the model is reached; /login brings this list back."
	if missing {
		title = "Set up gohan"
		subtitle = "Nothing to sign requests with yet. " + subtitle
	}
	rows := []selectOption{
		{label: "Continue with ChatGPT — your Plus or Pro plan; opens the browser", value: "chatgpt"},
		{label: "Paste an OpenAI API key — kept in auth.json, never shown", value: "openai"},
		{label: "Paste an Anthropic API key — for Claude models; kept the same way", value: "anthropic"},
		{label: "Another service: OpenRouter, DeepSeek, Gemini… — paste its API key; or a gateway or local server", value: "other"},
	}
	pick, ok := s.prompter.Select(title, subtitle, rows, false)
	if !ok {
		if missing {
			s.say("Nothing to sign requests with yet: /login brings the choices back.", styleWarn)
		}
		return !missing
	}
	switch pick {
	case "other":
		var otherRows []selectOption
		for _, k := range session.KeyServices {
			if k == "openai" || k == "anthropic" {
				continue
			}
			svc := session.Services[k]
			lbl := svc.Label
			if svc.Model != "" {
				lbl += " (" + svc.Model + ")"
			}
			otherRows = append(otherRows, selectOption{label: lbl, value: k})
		}
		otherRows = append(otherRows, selectOption{
			label: "A gateway or a local server — LiteLLM, Ollama, vLLM: how to set one up",
			value: "__gateway__",
		})
		got, ok := s.prompter.Select("Which service?", "Its API key is asked for next and kept in auth.json.", otherRows, true)
		if !ok {
			return !missing
		}
		if got == "__gateway__" {
			s.sayPlain(fmt.Sprintf("A gateway (LiteLLM, OpenRouter) or a local server (Ollama, vLLM) is configured in %s: "+
				"set \"api_base\" and \"provider\" (e.g. \"openai-chat\"). `gohan login --key-env NAME` saves its key.",
				session.SettingsPath()))
			return !missing
		}
		s.loginKey(got, true)
		return s.adoptCredentials()
	case "chatgpt":
		s.loginChatGPT()
	case "openai", "anthropic":
		s.loginKey(pick, false)
	}
	ready := s.adoptCredentials()
	if missing && !ready {
		s.say("Nothing to sign requests with yet: /login brings the choices back.", styleWarn)
	}
	return ready
}

func (s *interactiveSession) loginChatGPT() {
	store := auth.NewStore("")
	hint := auth.RemoteSignIn(auth.DefaultPort)

	notify := func(text string) {
		words, link, _ := strings.Cut(text, "\n")
		s.sayPlain(words)
		if link != "" {
			s.say(link, styleAccent)
			if s.clipboardWrite != nil {
				if err := s.clipboardWrite(link); err == nil {
					s.say("The link is on the clipboard too.", styleDim)
				}
			}
		}
		if hint != "" {
			s.say(hint, styleWarn)
		}
	}

	browserFn := s.openBrowser
	if browserFn == nil && hint != "" {
		browserFn = func(string) error { return nil }
	}

	var acct map[string]any
	var first bool
	done, err := s.prompter.Wait("Waiting for the sign-in in your browser", func(ctx context.Context) error {
		var loginErr error
		acct, first, loginErr = auth.LoginContext(ctx, store, false, auth.DefaultPort, browserFn, notify, 10*time.Minute)
		return loginErr
	})
	if !done {
		s.say("Stopped waiting for the browser; nothing was changed.", styleDim)
		return
	}
	if err != nil {
		s.say("Sign-in failed: "+err.Error(), styleErr)
		return
	}
	if acct == nil || acct["plan_usage"] != true {
		s.say("Plan usage was not granted, so gohan cannot use your ChatGPT plan with this sign-in. "+
			"/login again and allow it, or save an API key.", styleWarn)
		return
	}
	who := fmt.Sprint(acct["email"])
	if who == "" || who == "<nil>" {
		who = fmt.Sprint(acct["subject"])
	}
	s.say("Signed in with ChatGPT as "+who+".", styleOK)
	if first {
		s.say("You're using your ChatGPT plan — gohan's requests count toward your ChatGPT plan usage. Manage usage: "+auth.UsageURL, styleBold)
	}
	// If the current default provider isn't openai-responses, ensure new sessions can use ChatGPT.
	settings := session.LoadSettings()
	curProvider, _ := settings["provider"].(string)
	if curProvider != "" && curProvider != "openai-responses" {
		if yes, ok := s.prompter.Confirm(
			"Use ChatGPT for new sessions?",
			"Switch the default provider to OpenAI Responses (ChatGPT plan)",
			"Yes — new sessions use your ChatGPT plan",
			"No — keep "+curProvider+" as default",
		); ok && yes {
			_, _ = session.SetDefaultProvider("openai-responses", nil)
		}
	} else if curProvider == "" {
		_, _ = session.SetDefaultProvider("openai-responses", nil)
	}
}

func (s *interactiveSession) loginKey(service string, defaultProvider bool) {
	svc, ok := session.Services[service]
	if !ok {
		s.say("Unknown service: "+service, styleErr)
		return
	}
	where := auth.NewStore("").Path()
	key, ok := s.prompter.Secret(
		svc.Label+" API key",
		fmt.Sprintf("Paste or type it; it is not shown. It is saved in %s, which only your account can read.", where),
	)
	if !ok || key == "" {
		s.say("No key given; nothing was saved.", styleDim)
		return
	}
	said, otherDefault, err := session.SaveAPIKey(svc.Label, svc.Provider, svc.APIKeyEnv, key, defaultProvider, service)
	if err != nil {
		s.say("Could not save the key: "+err.Error(), styleErr)
		return
	}
	s.say(fmt.Sprintf("%s API key saved in %s.", svc.Label, where), styleOK)
	for _, line := range said[1:] {
		s.say(line, styleDim)
	}
	if os.Getenv(svc.APIKeyEnv) != "" {
		s.say(fmt.Sprintf("%s is set in the environment and comes first; the saved key is used when it is not.", svc.APIKeyEnv), styleDim)
	}
	if otherDefault {
		yes, ok := s.prompter.Confirm(
			fmt.Sprintf("Use %s for new sessions?", svc.Label),
			"Choose whether new sessions switch to this service",
			fmt.Sprintf("Yes — new sessions use %s and its models", svc.Label),
			fmt.Sprintf("No — keep the provider you have; `gohan --provider %s` uses this key", svc.Provider),
		)
		if ok && yes {
			dropped, err := session.SetDefaultProvider(svc.Provider, session.ServiceSettings(service))
			if err != nil {
				s.say("Could not update default provider: "+err.Error(), styleErr)
				return
			}
			msg := fmt.Sprintf("New sessions use %s", svc.Label)
			if len(dropped) > 0 {
				msg += fmt.Sprintf(" (removed the previous provider's %s from %s)", strings.Join(dropped, ", "), session.SettingsPath())
			}
			s.say(msg+".", styleDim)
		}
	}
}

func (s *interactiveSession) adoptCredentials() bool {
	if session.CredentialsProblem(s.agent.Cfg) == "" {
		return true
	}
	if len(s.agent.Items) > 0 {
		return false
	}
	nd, err := session.Create(s.cwd, true, nil)
	if err != nil {
		return false
	}
	raw, err := os.ReadFile(filepath.Join(nd, "config.json"))
	if err != nil {
		_ = os.RemoveAll(nd)
		return false
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		_ = os.RemoveAll(nd)
		return false
	}
	if session.CredentialsProblem(cfg) != "" {
		_ = os.RemoveAll(nd)
		return false
	}
	oldDir := s.dir
	nextAgent := runtime.New(nd)
	nextAgent.LogToStderr = false
	nextAgent.Observer = s.agent.Observer
	if _, err := nextAgent.Start(); err != nil {
		_ = os.RemoveAll(nd)
		return false
	}
	s.agent = nextAgent
	s.dir = nd
	_ = os.RemoveAll(oldDir)
	_ = os.RemoveAll(runtime.TraceDir(oldDir))
	s.say(fmt.Sprintf("This session now uses %v (%v).", cfg["model"], cfg["provider"]), styleDim)
	return true
}

func (s *interactiveSession) logout() {
	store := auth.NewStore("")
	type credEntry struct {
		what  string
		label string
	}
	var found []credEntry
	if acct := store.Active(); acct != nil && acct["refresh_token"] != nil && fmt.Sprint(acct["refresh_token"]) != "" {
		email := fmt.Sprint(acct["email"])
		lbl := "ChatGPT sign-in"
		if email != "" && email != "<nil>" {
			lbl += " — " + email
		}
		found = append(found, credEntry{what: "chatgpt", label: lbl})
	}
	keys := store.APIKeys()
	keyNames := make([]string, 0, len(keys))
	for k := range keys {
		keyNames = append(keyNames, k)
	}
	sort.Strings(keyNames)
	for _, env := range keyNames {
		svcLabel := ""
		for _, k := range session.KeyServices {
			if session.Services[k].APIKeyEnv == env {
				svcLabel = session.Services[k].Label
				break
			}
		}
		lbl := fmt.Sprintf("API key %s — saved as %s", env, env)
		if svcLabel != "" {
			lbl = fmt.Sprintf("%s API key — saved as %s", svcLabel, env)
		}
		found = append(found, credEntry{what: env, label: lbl})
	}
	if len(found) == 0 {
		msg := "Nothing to remove: no ChatGPT sign-in and no saved API key."
		if len(session.APIKeysInEnv()) > 0 {
			msg += " A key in the environment is not gohan's to remove."
		}
		s.say(msg, styleDim)
		return
	}

	chosen := found
	if len(found) > 1 {
		opts := make([]selectOption, 0, len(found)+1)
		for _, f := range found {
			opts = append(opts, selectOption{label: f.label, value: f.what})
		}
		opts = append(opts, selectOption{label: "All of them — the sign-in and every saved key", value: "__all__"})
		pick, ok := s.prompter.Select(
			"Remove which credential?",
			"It is removed from auth.json; a key in the environment is not touched.",
			opts,
			false,
		)
		if !ok {
			return
		}
		if pick != "__all__" {
			chosen = nil
			for _, f := range found {
				if f.what == pick {
					chosen = append(chosen, f)
					break
				}
			}
		}
	}

	for _, c := range chosen {
		if c.what == "chatgpt" {
			done, err := s.prompter.Wait("Revoking the ChatGPT sign-in", func(ctx context.Context) error {
				revoked, err := auth.LogoutContext(ctx, store)
				if err != nil {
					return err
				}
				if !revoked {
					return errors.New("revocation was not confirmed")
				}
				return nil
			})
			switch {
			case !done:
				s.sayPlain("Stopped waiting for revocation; local tokens may remain until completed.")
			case err == nil:
				s.say("Signed out of ChatGPT.", styleOK)
			default:
				s.sayPlain("Signed out of ChatGPT here; revocation was not confirmed.")
			}
		} else {
			_, _ = store.SetAPIKey(c.what, "")
			msg := "Removed the saved " + c.what + "."
			if os.Getenv(c.what) != "" {
				msg += fmt.Sprintf(" %s is still set in the environment and stays in use.", c.what)
			}
			s.sayPlain(msg)
		}
	}
	if session.CredentialsProblem(s.agent.Cfg) != "" {
		s.say("This session has nothing to sign requests with now: /login.", styleWarn)
	}
}

func askTrustHuh(cwd string) (bool, bool) {
	subtitle := session.ProjectKey(cwd) + "\nEither way, commands run with your permissions: gohan has no sandbox. Use a container for code you do not trust."
	return (huhPrompter{}).Confirm(
		"Do you trust the files in this folder?",
		subtitle,
		"Yes, I trust this folder — its AGENTS.md and project skills are loaded",
		"No — its AGENTS.md and project skills are left out",
	)
}

func pickResumeSession(found []map[string]any) (string, bool) {
	opts := make([]selectOption, 0, len(found))
	for _, s := range found {
		p := fmt.Sprint(s["path"])
		updated := time.Unix(int64(numAny(s["updated"])), 0).Format("2006-01-02 15:04")
		title := fmt.Sprint(s["title"])
		if title == "" || title == "<nil>" {
			title = filepath.Base(p)
		}
		label := fmt.Sprintf("%s  (%s · %d turns · %s)", title, updated, int(numAny(s["turns"])), filepath.Base(p))
		opts = append(opts, selectOption{label: label, value: p})
	}
	return (huhPrompter{}).Select("Resume a session", "Esc starts a new session", opts, true)
}
