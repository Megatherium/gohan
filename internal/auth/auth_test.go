package auth

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"
)

func TestStoreSavesKeysPrivatelyAndReportsLogin(t *testing.T) {
	t.Setenv("GOHAN_HOME", t.TempDir())
	store := NewStore("")
	changed, err := store.SetAPIKey("OPENAI_API_KEY", "sk-1")
	if err != nil || !changed {
		t.Fatalf("changed=%v err=%v", changed, err)
	}
	if _, err := store.SetAPIKey("OPENAI_API_KEY", "sk-2"); err != nil {
		t.Fatal(err)
	}
	if APIKey("OPENAI_API_KEY") != "sk-2" {
		t.Error("a new key replaces the old one")
	}
	if APIKey("OPENAI_API_KEY") != "sk-2" {
		t.Errorf("APIKey: %q", APIKey("OPENAI_API_KEY"))
	}
	t.Setenv("OPENAI_API_KEY", "from-env")
	if APIKey("OPENAI_API_KEY") != "from-env" {
		t.Error("the environment wins over the saved key")
	}
	if HasLogin := store.HasLogin(); HasLogin {
		t.Error("no ChatGPT login yet")
	}
	fi, err := stat(store.Path())
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm()&0o077 != 0 {
		t.Errorf("auth.json must be private: %v", fi.Mode())
	}
	if changed, _ := store.SetAPIKey("OPENAI_API_KEY", ""); !changed {
		t.Error("removing a saved key is a change")
	}
	if changed, _ := store.SetAPIKey("NOPE", ""); changed {
		t.Error("removing an absent key is not a change")
	}
	if id := store.HostID(); !strings.HasPrefix(id, "urn:uuid:") || store.HostID() != id {
		t.Errorf("host id: %q", id)
	}
}

func TestErrorCode(t *testing.T) {
	cases := map[string]string{
		`{"error": {"code": "invalid_api_key", "type": "x"}}`: "invalid_api_key",
		`{"error": {"type": "authentication_error"}}`:         "authentication_error",
		`{"error": "plain"}`:                                  "plain",
		`{"code": "top"}`:                                     "top",
		`not json`:                                            "",
	}
	for body, want := range cases {
		if got := ErrorCode(body); got != want {
			t.Errorf("ErrorCode(%q) = %q, want %q", body, got, want)
		}
	}
}

func makeJWT(claims map[string]any) string {
	enc := func(v any) string { raw, _ := json.Marshal(v); return base64.RawURLEncoding.EncodeToString(raw) }
	return enc(map[string]any{"alg": "none"}) + "." + enc(claims) + "."
}

// fakeAuth is a sign-in service: /api/accounts/oauth/token answers refresh and code exchanges.
func fakeAuth(t *testing.T, idToken string, refreshErrStatus int) *httptest.Server {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/accounts/oauth/token" {
			http.NotFound(w, r)
			return
		}
		_ = r.ParseForm()
		if r.Form.Get("grant_type") == "refresh_token" {
			if refreshErrStatus != 0 {
				w.WriteHeader(refreshErrStatus)
				_, _ = w.Write([]byte(`{"error": {"code": "invalid_grant"}}`))
				return
			}
			_, _ = w.Write([]byte(`{"access_token": "fresh", "refresh_token": "r2", "expires_in": 3600, "scope": "openid ` + PlanScope + `"}`))
			return
		}
		if r.Form.Get("code") != "the-code" || r.Form.Get("code_verifier") == "" {
			w.WriteHeader(400)
			_, _ = w.Write([]byte(`{"error": {"code": "bad_code"}}`))
			return
		}
		_, _ = w.Write([]byte(`{"access_token": "at", "refresh_token": "r1", "expires_in": 3600, "id_token": "` + idToken + `", "scope": "` + PlanScope + `"}`))
	}))
	t.Cleanup(srv.Close)
	t.Setenv("GOHAN_AUTH_BASE", srv.URL)
	return srv
}

func TestLoginRunsTheBrowserFlowAndRefreshesTokens(t *testing.T) {
	t.Setenv("GOHAN_HOME", t.TempDir())
	var issued string
	var srv *httptest.Server
	srv = fakeAuth(t, "", 0)
	srv.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/accounts/oauth/token" {
			http.NotFound(w, r)
			return
		}
		_ = r.ParseForm()
		if r.Form.Get("grant_type") == "refresh_token" {
			_, _ = w.Write([]byte(`{"access_token": "fresh", "refresh_token": "r2", "expires_in": 3600, "scope": "` + PlanScope + `"}`))
			return
		}
		// check the PKCE verifier against the challenge the authorize URL carried
		if issued == "" || r.Form.Get("client_id") != issued || r.Form.Get("code") != "the-code" {
			w.WriteHeader(400)
			_, _ = w.Write([]byte(`{"error": {"code": "bad_exchange"}}`))
			return
		}
		claims := map[string]any{
			"sub": "user-1", "email": "me@example.com", "aud": issued, "nonce": nonce,
			"iss": srv.URL, "exp": time.Now().Add(time.Hour).Unix(),
		}
		_, _ = w.Write([]byte(`{"access_token": "at", "refresh_token": "r1", "expires_in": 3600, "id_token": "` + makeJWT(claims) + `", "scope": "` + PlanScope + `"}`))
	})
	nonce = ""
	store := NewStore("")
	// the "browser" parses the authorize URL, then calls the loopback redirect with a code and the issued client id
	browser := func(u string) error {
		parsed, err := url.Parse(u)
		if err != nil {
			return err
		}
		q := parsed.Query()
		nonce = q.Get("nonce")
		if q.Get("code_challenge_method") != "S256" || q.Get("client_id") != DynamicClientID ||
			q.Get("agent_name_hint") != AgentName || !strings.Contains(q.Get("scope"), PlanScope) ||
			!strings.HasPrefix(q.Get("ext_agent_host_id"), "urn:uuid:") {
			return fmt.Errorf("authorize parameters wrong: %s", u)
		}
		issued = "issued-client-123"
		redirect := q.Get("redirect_uri")
		resp, err := http.Get(redirect + "?code=the-code&state=" + url.QueryEscape(q.Get("state")) + "&client_id=" + issued)
		if err != nil {
			return err
		}
		return resp.Body.Close()
	}
	port := freePort(t)
	acct, first, err := Login(store, false, port, browser, func(string) {}, 10*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if !first || str(acct["email"]) != "me@example.com" || acct["plan_usage"] != true {
		t.Errorf("account: %v", acct)
	}
	if !store.HasLogin() {
		t.Error("should have a login")
	}
	// a token near expiry is refreshed, rotating the refresh token
	expireSoon := func() {
		data := store.Load()
		acct := asMap(asMap(data["accounts"])[str(data["active"])])
		acct["expires_at"] = float64(time.Now().Unix() + 10)
		_ = store.Save(data)
	}
	expireSoon()
	tok, err := store.AccessToken(false, 10*time.Second)
	if err != nil || tok != "fresh" {
		t.Fatalf("token=%q err=%v", tok, err)
	}
	if str(store.Active()["refresh_token"]) != "r2" {
		t.Errorf("refresh token should rotate: %v", store.Active()["refresh_token"])
	}
	// a terminal refresh error clears the tokens and asks for a login
	expireSoon()
	srv.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(400)
		_, _ = w.Write([]byte(`{"error": {"code": "invalid_grant"}}`))
	})
	_, err = store.AccessToken(false, 10*time.Second)
	if _, ok := err.(*NeedLoginError); !ok {
		t.Errorf("want NeedLogin, got %v", err)
	}
	if store.HasLogin() || str(store.Active()["client_id"]) != "issued-client-123" {
		t.Errorf("tokens cleared, client id kept: %v", store.Active())
	}
}

var nonce string

func freePort(t *testing.T) int {
	l, err := netListen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port
}

func TestLoginRejectsAMismatchedAudience(t *testing.T) {
	t.Setenv("GOHAN_HOME", t.TempDir())
	issued := "issued-1"
	srv := fakeAuth(t, "", 0)
	srv.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = r.ParseForm()
		_, _ = w.Write([]byte(`{"access_token": "at", "refresh_token": "r1", "expires_in": 3600, "id_token": "` +
			makeJWT(map[string]any{"sub": "u", "aud": "someone-else", "nonce": "n", "iss": srv.URL, "exp": time.Now().Add(time.Hour).Unix()}) + `"}`))
	})
	browser := func(u string) error {
		q := mustParse(u).Query()
		_, err := http.Get(q.Get("redirect_uri") + "?code=the-code&state=" + url.QueryEscape(q.Get("state")) + "&client_id=" + issued)
		return err
	}
	_, _, err := Login(NewStore(""), false, freePort(t), browser, func(string) {}, 10*time.Second)
	if err == nil || !strings.Contains(err.Error(), "audience") {
		t.Errorf("want an audience error, got %v", err)
	}
	if NewStore("").HasLogin() {
		t.Error("nothing should be saved")
	}
}

func mustParse(u string) *url.URL {
	p, _ := url.Parse(u)
	return p
}

func TestCheckIDTokenValidatesOIDCClaims(t *testing.T) {
	t.Setenv("GOHAN_AUTH_BASE", "https://auth.example.test")
	validExp := time.Now().Add(time.Hour).Unix()

	if _, err := checkIDToken(makeJWT(map[string]any{
		"iss": "https://wrong.test", "aud": "c1", "exp": validExp, "nonce": "n1", "sub": "u1",
	}), "c1", "n1"); err == nil || !strings.Contains(err.Error(), "issuer") {
		t.Errorf("want issuer error, got %v", err)
	}
	if _, err := checkIDToken(makeJWT(map[string]any{
		"iss": "https://auth.example.test", "aud": "c1", "exp": time.Now().Add(-5 * time.Minute).Unix(), "nonce": "n1", "sub": "u1",
	}), "c1", "n1"); err == nil || !strings.Contains(err.Error(), "expired") {
		t.Errorf("want expired error, got %v", err)
	}
	if _, err := checkIDToken(makeJWT(map[string]any{
		"iss": "https://auth.example.test", "aud": "c1", "exp": validExp, "nonce": "n1",
	}), "c1", "n1"); err == nil || !strings.Contains(err.Error(), "subject") {
		t.Errorf("want subject error, got %v", err)
	}
	claims, err := checkIDToken(makeJWT(map[string]any{
		"iss": "https://auth.example.test", "aud": []string{"other", "c1"}, "exp": validExp, "nonce": "n1", "sub": "u1",
	}), "c1", "n1")
	if err != nil || str(claims["sub"]) != "u1" {
		t.Errorf("array audience should succeed: claims=%v err=%v", claims, err)
	}
}

func TestLogoutRevokesViaDiscoveryAndKeepsClientID(t *testing.T) {
	t.Setenv("GOHAN_HOME", t.TempDir())
	var gotToken, gotHint, gotClient string
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/.well-known/openid-configuration":
			_, _ = fmt.Fprintf(w, `{"revocation_endpoint": %q}`, srv.URL+"/oauth/revoke")
		case "/oauth/revoke":
			_ = r.ParseForm()
			gotToken = r.Form.Get("token")
			gotHint = r.Form.Get("token_type_hint")
			gotClient = r.Form.Get("client_id")
			w.WriteHeader(http.StatusOK)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	t.Setenv("GOHAN_AUTH_BASE", srv.URL)

	store := NewStore("")
	err := store.Save(map[string]any{
		"active": "u1",
		"accounts": map[string]any{
			"u1": map[string]any{
				"subject": "u1", "client_id": "cid-1", "access_token": "at-1",
				"refresh_token": "rt-1", "expires_at": float64(time.Now().Add(time.Hour).Unix()),
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	revoked, err := Logout(store)
	if err != nil || !revoked {
		t.Fatalf("revoked=%v err=%v", revoked, err)
	}
	if gotToken != "rt-1" || gotHint != "refresh_token" || gotClient != "cid-1" {
		t.Errorf("revocation form = (%q, %q, %q)", gotToken, gotHint, gotClient)
	}
	acct := store.Active()
	if str(acct["client_id"]) != "cid-1" || str(acct["refresh_token"]) != "" || str(acct["access_token"]) != "" {
		t.Errorf("tokens should be cleared while keeping client_id: %v", acct)
	}
}

func TestLoginContextCancellationAndCallbackFallback(t *testing.T) {
	t.Setenv("GOHAN_HOME", t.TempDir())
	busy, err := netListen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer busy.Close()
	busyPort := busy.Addr().(*net.TCPAddr).Port

	cb, err := newCallback("s1", busyPort)
	if err != nil {
		t.Fatalf("newCallback should fall back when port is busy: %v", err)
	}
	defer cb.close()
	if !strings.HasPrefix(cb.redirectURI(), "http://127.0.0.1:") || cb.port == busyPort {
		t.Errorf("unexpected fallback redirectURI: %s", cb.redirectURI())
	}

	ctx, cancel := context.WithCancel(context.Background())
	_, _, err = LoginContext(ctx, NewStore(""), false, freePort(t), func(string) error {
		cancel()
		return nil
	}, func(string) {}, 5*time.Second)
	if !errors.Is(err, context.Canceled) {
		t.Errorf("want context.Canceled, got %v", err)
	}
}
