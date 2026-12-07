package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"gohan/internal/auth"
	"gohan/internal/runtime"
	"gohan/internal/session"
)

type fakePrompter struct {
	selects  []string
	secrets  []string
	confirms []bool
	cancelAt int // 1-based Wait call index to simulate cancellation
	waitCalls int
}

func (f *fakePrompter) Select(title, subtitle string, options []selectOption, filterable bool) (string, bool) {
	if len(f.selects) == 0 {
		return "", false
	}
	v := f.selects[0]
	f.selects = f.selects[1:]
	if v == "" {
		return "", false
	}
	return v, true
}

func (f *fakePrompter) Secret(title, subtitle string) (string, bool) {
	if len(f.secrets) == 0 {
		return "", false
	}
	v := f.secrets[0]
	f.secrets = f.secrets[1:]
	if v == "" {
		return "", false
	}
	return v, true
}

func (f *fakePrompter) Confirm(title, subtitle, yesLabel, noLabel string) (bool, bool) {
	if len(f.confirms) == 0 {
		return false, false
	}
	v := f.confirms[0]
	f.confirms = f.confirms[1:]
	return v, true
}

func (f *fakePrompter) Wait(label string, fn func(ctx context.Context) error) (bool, error) {
	f.waitCalls++
	if f.cancelAt == f.waitCalls {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_ = fn(ctx)
		return false, nil
	}
	err := fn(context.Background())
	return true, err
}

func setupInteractiveTest(t *testing.T) (*interactiveSession, *bytes.Buffer) {
	t.Helper()
	t.Setenv("GOHAN_HOME", t.TempDir())
	for _, env := range session.KnownAPIKeyEnvs() {
		t.Setenv(env, "")
	}
	cwd := t.TempDir()
	d, err := session.Create(cwd, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	ag := runtime.New(d)
	ag.LogToStderr = false
	if _, err := ag.Start(); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	sess := newInteractiveSession(ag, d, cwd, &out)
	sess.clipboardWrite = func(string) error { return nil }
	return sess, &out
}

func makeTestJWT(claims map[string]any) string {
	enc := func(v any) string {
		raw, _ := json.Marshal(v)
		return base64.RawURLEncoding.EncodeToString(raw)
	}
	return enc(map[string]any{"alg": "none"}) + "." + enc(claims) + "."
}

func TestInteractiveLoginOpenAIAnthropicOtherAndLogout(t *testing.T) {
	t.Run("openai", func(t *testing.T) {
		sess, out := setupInteractiveTest(t)
		sess.prompter = &fakePrompter{
			selects: []string{"openai"},
			secrets: []string{"sk-openai-test"},
		}
		if !sess.login() {
			t.Fatalf("expected openai login to make session ready; output:\n%s", out.String())
		}
		if auth.APIKey("OPENAI_API_KEY") != "sk-openai-test" {
			t.Fatalf("OPENAI_API_KEY not saved")
		}
		if p := session.CredentialsProblem(sess.agent.Cfg); p != "" {
			t.Fatalf("expected no credential problem, got %q", p)
		}
	})

	t.Run("anthropic_switches_unused_session", func(t *testing.T) {
		sess, out := setupInteractiveTest(t)
		// Seed another provider's key so saving Anthropic prompts to make Anthropic default and adopts the unused session.
		if _, _, err := session.SaveAPIKey("OpenRouter", "openai-chat", "OPENROUTER_API_KEY", "sk-or-old", false, "openrouter"); err != nil {
			t.Fatal(err)
		}
		// Reset provider back to openai-responses with no OpenAI key so session still lacks creds before login.
		if _, err := session.SetDefaultProvider("openai-responses", nil); err != nil {
			t.Fatal(err)
		}
		sess.prompter = &fakePrompter{
			selects:  []string{"anthropic"},
			secrets:  []string{"sk-ant-test"},
			confirms: []bool{true},
		}
		if !sess.login() {
			t.Fatalf("expected anthropic login to succeed; output:\n%s", out.String())
		}
		if auth.APIKey("ANTHROPIC_API_KEY") != "sk-ant-test" {
			t.Fatalf("ANTHROPIC_API_KEY not saved")
		}
		if sess.agent.Cfg["provider"] != "anthropic" {
			t.Errorf("expected unused session to switch to anthropic, got %v", sess.agent.Cfg["provider"])
		}
	})

	t.Run("other_service_and_logout", func(t *testing.T) {
		sess, out := setupInteractiveTest(t)
		sess.prompter = &fakePrompter{
			selects: []string{"other", "openrouter"},
			secrets: []string{"sk-or-test"},
		}
		if !sess.login() {
			t.Fatalf("expected openrouter login to succeed; output:\n%s", out.String())
		}
		if sess.agent.Cfg["provider"] != "openai-chat" || sess.agent.Cfg["api_base"] != "https://openrouter.ai/api/v1" {
			t.Errorf("unexpected openrouter session cfg: %v", sess.agent.Cfg)
		}
		out.Reset()
		sess.logout()
		if auth.APIKey("OPENROUTER_API_KEY") != "" {
			t.Error("expected OPENROUTER_API_KEY to be removed")
		}
		if !strings.Contains(out.String(), "Removed the saved OPENROUTER_API_KEY") {
			t.Errorf("unexpected logout output: %q", out.String())
		}
	})

	t.Run("cancelled_setup", func(t *testing.T) {
		sess, out := setupInteractiveTest(t)
		sess.prompter = &fakePrompter{selects: []string{""}}
		if sess.login() {
			t.Error("expected cancelled setup to return false")
		}
		if !strings.Contains(out.String(), "/login brings the choices back") {
			t.Errorf("expected missing-creds warning, got %q", out.String())
		}
	})
}

func TestInteractiveLoginChatGPTAndMultiLogout(t *testing.T) {
	sess, out := setupInteractiveTest(t)
	var issued, nonce string
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/accounts/oauth/token":
			_ = r.ParseForm()
			claims := map[string]any{
				"sub": "sub-1", "email": "ada@example.com", "aud": issued,
				"nonce": nonce, "iss": srv.URL, "exp": time.Now().Add(time.Hour).Unix(),
			}
			_, _ = fmt.Fprintf(w, `{"access_token":"at-1","refresh_token":"rt-1","expires_in":3600,"id_token":%q,"scope":%q}`,
				makeTestJWT(claims), "openid "+auth.PlanScope)
		case "/.well-known/openid-configuration":
			_, _ = fmt.Fprintf(w, `{"revocation_endpoint": %q}`, srv.URL+"/revoke")
		case "/revoke":
			w.WriteHeader(http.StatusOK)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	t.Setenv("GOHAN_AUTH_BASE", srv.URL)

	var copiedURL string
	sess.clipboardWrite = func(s string) error {
		copiedURL = s
		return nil
	}
	sess.openBrowser = func(u string) error {
		parsed, err := url.Parse(u)
		if err != nil {
			return err
		}
		q := parsed.Query()
		nonce = q.Get("nonce")
		issued = "issued-cid"
		resp, err := http.Get(q.Get("redirect_uri") + "?code=ok-code&state=" + url.QueryEscape(q.Get("state")) + "&client_id=" + issued)
		if err != nil {
			return err
		}
		return resp.Body.Close()
	}
	sess.prompter = &fakePrompter{selects: []string{"chatgpt"}}
	if !sess.login() {
		t.Fatalf("expected chatgpt login to succeed; output:\n%s", out.String())
	}
	if !auth.NewStore("").HasLogin() || !strings.Contains(copiedURL, "/api/accounts/authorize?") {
		t.Fatalf("expected ChatGPT login saved and URL copied: hasLogin=%v copied=%q", auth.NewStore("").HasLogin(), copiedURL)
	}
	if !strings.Contains(out.String(), "Signed in with ChatGPT as ada@example.com.") {
		t.Errorf("expected signed-in confirmation, got:\n%s", out.String())
	}

	// Add an API key so logout offers "All of them"
	if _, err := auth.NewStore("").SetAPIKey("OPENAI_API_KEY", "sk-extra"); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	sess.prompter = &fakePrompter{selects: []string{"__all__"}}
	sess.logout()
	if auth.NewStore("").HasLogin() || auth.APIKey("OPENAI_API_KEY") != "" {
		t.Errorf("expected all credentials removed")
	}
	if !strings.Contains(out.String(), "Signed out of ChatGPT.") || !strings.Contains(out.String(), "Removed the saved OPENAI_API_KEY.") {
		t.Errorf("unexpected multi-logout output:\n%s", out.String())
	}
}
