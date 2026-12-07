package auth

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/pkg/browser"
)

// StatusError carries an HTTP error status and body from the sign-in service.
type StatusError struct {
	Status int
	Body   string
}

func (e *StatusError) Error() string { return fmt.Sprintf("HTTP %d", e.Status) }

func newRequest(method, u string, body io.Reader) (*http.Request, error) {
	return http.NewRequest(method, u, body)
}

func doRequest(req *http.Request, timeout time.Duration) ([]byte, error) {
	client := &http.Client{Timeout: timeout}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 400 {
		return nil, &StatusError{Status: resp.StatusCode, Body: string(raw)}
	}
	return raw, nil
}

// openBrowser opens u with the desktop's browser using pkg/browser.
func openBrowser(u string) error {
	browser.Stdout = io.Discard
	browser.Stderr = io.Discard
	return browser.OpenURL(u)
}

// RemoteSignIn explains how to complete loopback sign-in when running over SSH or inside a container.
func RemoteSignIn(port int) string {
	if port <= 0 {
		port = DefaultPort
	}
	if os.Getenv("SSH_CONNECTION") != "" || os.Getenv("SSH_TTY") != "" {
		return fmt.Sprintf("This is a remote machine: the sign-in ends at 127.0.0.1:%d here. Forward that port from "+
			"your own computer first (ssh -L %d:127.0.0.1:%d <this host>), then open the link there.", port, port, port)
	}
	if fileExists("/.dockerenv") || fileExists("/run/.containerenv") {
		return fmt.Sprintf("This is a container: the sign-in ends at 127.0.0.1:%d inside it, which your browser cannot "+
			"reach. Sign in on your own machine instead, or publish the port.", port)
	}
	return ""
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// ---- the browser sign-in ------------------------------------------------------------------------------------------- //

// Login runs the browser sign-in. Returns (account record, first sign-in).
func Login(store *Store, newAccount bool, port int, openFn func(string) error,
	notify func(string), timeout time.Duration) (map[string]any, bool, error) {
	return LoginContext(context.Background(), store, newAccount, port, openFn, notify, timeout)
}

// LoginContext runs the browser sign-in with cancellation support. Returns (account record, first sign-in).
func LoginContext(ctx context.Context, store *Store, newAccount bool, port int, openFn func(string) error,
	notify func(string), timeout time.Duration) (map[string]any, bool, error) {
	if openFn == nil {
		openFn = openBrowser
	}
	if notify == nil {
		notify = func(s string) { fmt.Println(s) }
	}
	hostID := store.HostID()
	var existing map[string]any
	if !newAccount {
		existing = store.Active()
	}
	reauth := existing != nil && str(existing["client_id"]) != ""
	clientID := DynamicClientID
	if reauth {
		clientID = str(existing["client_id"])
	}
	verifier := b64url(randomBytes(32))
	state, nonce := tokenURLSafe(32), tokenURLSafe(32)
	cb, err := newCallback(state, port)
	if err != nil {
		return nil, false, &AuthError{msg: "could not start sign-in callback listener (" + err.Error() + ")"}
	}
	defer cb.close()

	params := map[string]string{
		"client_id": clientID, "response_type": "code", "redirect_uri": cb.redirectURI(),
		"scope": scope, "resource": Resource, "state": state, "nonce": nonce,
		"code_challenge": b64url(sha256Sum([]byte(verifier))), "code_challenge_method": "S256",
		"ext_agent_host_id": hostID,
	}
	if reauth {
		if email := str(existing["email"]); email != "" {
			params["login_hint"] = email
		}
	} else {
		params["agent_name_hint"] = AgentName // first registration only
	}
	u := AuthBase() + "/api/accounts/authorize?" + encodeParams(params)
	notify("Continue with ChatGPT in your browser. If it does not open, visit:\n" + u)
	if err := openFn(u); err != nil {
		notify("(could not open a browser: " + err.Error() + ")")
	}
	result, err := cb.wait(ctx, timeout)
	if err != nil {
		if ctx.Err() != nil {
			return nil, false, ctx.Err()
		}
		return nil, false, &AuthError{msg: err.Error()}
	}
	if code := str(result["error"]); code != "" {
		return nil, false, &AuthError{msg: "ChatGPT sign-in was not completed (" + code + ")"}
	}
	issued := str(result["client_id"])
	if reauth {
		if issued != "" && issued != clientID {
			return nil, false, &AuthError{msg: "the callback returned a different client ID than this registration; not saved"}
		}
		issued = clientID
	} else if issued == "" || issued == DynamicClientID {
		return nil, false, &AuthError{msg: "registration incomplete: the callback did not contain an issued client ID"}
	}
	token, err := postForm(AuthBase()+"/api/accounts/oauth/token", map[string]string{
		"grant_type": "authorization_code", "client_id": issued, "code": str(result["code"]),
		"code_verifier": verifier, "redirect_uri": cb.redirectURI(), "resource": Resource,
	}, 60*time.Second)
	if err != nil {
		code := ""
		if se, ok := err.(*StatusError); ok {
			code = ErrorCode(se.Body)
			return nil, false, &AuthError{msg: fmt.Sprintf("code exchange failed (HTTP %d, %s); run `gohan login` again",
				se.Status, orDefault(code, "no error code"))}
		}
		return nil, false, &AuthError{msg: "code exchange failed (" + err.Error() + "); run `gohan login` again"}
	}
	if str(token["id_token"]) == "" {
		return nil, false, &AuthError{msg: "token response did not contain an ID token"}
	}
	claims, err := checkIDToken(str(token["id_token"]), issued, nonce)
	if err != nil {
		return nil, false, err
	}
	if reauth && str(existing["subject"]) != "" && str(claims["sub"]) != str(existing["subject"]) {
		return nil, false, &AuthError{msg: "signed in as a different account; use `gohan login --new-account` to add it"}
	}
	data := store.Load()
	accounts := asMap(data["accounts"])
	if accounts == nil {
		accounts = map[string]any{}
	}
	acct := asMap(accounts[str(claims["sub"])])
	if acct == nil {
		acct = map[string]any{}
	}
	first := str(acct["client_id"]) == ""
	acct["subject"] = str(claims["sub"])
	acct["email"] = claims["email"]
	acct["issuer"] = claims["iss"]
	acct["client_id"] = issued
	acct["ext_agent_host_id"] = hostID
	if err := applyTokenResponse(acct, token); err != nil {
		return nil, false, err
	}
	accounts[str(claims["sub"])] = acct
	data["accounts"] = accounts
	data["active"] = str(claims["sub"])
	if err := store.Save(data); err != nil {
		return nil, false, err
	}
	return acct, first, nil
}

func encodeParams(params map[string]string) string {
	form := url.Values{}
	for k, v := range params {
		form.Set(k, v)
	}
	return form.Encode()
}

// checkIDToken validates the ID token's claims. It comes straight from the token endpoint over TLS, which OpenID
// Connect Core (3.1.3.7) accepts in place of checking the signature.
func checkIDToken(idToken, clientID, nonce string) (map[string]any, error) {
	claims, err := jwtClaims(idToken)
	if err != nil {
		return nil, err
	}
	iss, _ := claims.GetIssuer()
	if iss != AuthBase() {
		return nil, &AuthError{msg: "ID token issuer does not match"}
	}
	aud, _ := claims.GetAudience()
	if !slices.Contains(aud, clientID) {
		return nil, &AuthError{msg: "ID token audience does not match this client"}
	}
	exp, err := claims.GetExpirationTime()
	if err != nil || exp == nil || exp.Time.Before(timeNow().Add(-60*time.Second)) {
		return nil, &AuthError{msg: "ID token has expired"}
	}
	if n := str(claims["nonce"]); n != nonce {
		return nil, &AuthError{msg: "ID token nonce does not match this sign-in"}
	}
	sub, _ := claims.GetSubject()
	if sub == "" {
		return nil, &AuthError{msg: "ID token has no subject"}
	}
	return map[string]any(claims), nil
}

// Logout revokes the refresh token, then clears the tokens; the issued client ID and host ID stay.
func Logout(store *Store) (bool, error) {
	return LogoutContext(context.Background(), store)
}

// LogoutContext revokes the refresh token via OIDC revocation_endpoint with retries, then clears local tokens.
func LogoutContext(ctx context.Context, store *Store) (bool, error) {
	data := store.Load()
	accounts := asMap(data["accounts"])
	sub := str(data["active"])
	acct := asMap(accounts[sub])
	if acct == nil || str(acct["refresh_token"]) == "" {
		return true, nil
	}
	revoked := false
	for attempt := 0; attempt < 3; attempt++ {
		if ctx.Err() != nil {
			return false, ctx.Err()
		}
		meta, err := getJSON(AuthBase()+"/.well-known/openid-configuration", "", 15*time.Second)
		if err == nil {
			endpoint := str(asMap(meta)["revocation_endpoint"])
			if endpoint != "" {
				_, err = postForm(endpoint, map[string]string{
					"token":           str(acct["refresh_token"]),
					"token_type_hint": "refresh_token",
					"client_id":       str(acct["client_id"]),
				}, 30*time.Second)
				if err == nil {
					revoked = true
					break
				}
			}
		}
		if se, ok := err.(*StatusError); ok && se.Status < 500 {
			break
		}
		if attempt < 2 {
			select {
			case <-ctx.Done():
				return false, ctx.Err()
			case <-time.After(time.Duration(attempt+1) * time.Second):
			}
		}
	}
	clearTokens(acct)
	accounts[sub] = acct
	data["accounts"] = accounts
	if err := store.Save(data); err != nil {
		return revoked, err
	}
	return revoked, nil
}

// ListModels lists the models the token can call: GET {api_base}/models.
func ListModels(token, apiBase string, timeout time.Duration) ([]map[string]any, error) {
	v, err := getJSON(strings.TrimRight(apiBase, "/")+"/models", token, timeout)
	if err != nil {
		return nil, err
	}
	m := asMap(v)
	if m == nil {
		return nil, &AuthError{msg: "unexpected models response"}
	}
	var out []map[string]any
	if models := sliceOf(m["models"]); models != nil {
		for _, item := range models {
			mm := asMap(item)
			if mm == nil {
				continue
			}
			vis := str(mm["visibility"])
			if vis == "" {
				vis = "list"
			}
			slug := str(mm["slug"])
			if vis == "list" && slug != "" {
				out = append(out, map[string]any{
					"slug": slug,
					"name": orDefault(str(mm["display_name"]), slug),
				})
			}
		}
		return out, nil
	}
	for _, item := range sliceOf(m["data"]) {
		if mm := asMap(item); mm != nil {
			out = append(out, mm)
		}
	}
	return out, nil
}

func sliceOf(v any) []any {
	if s, ok := v.([]any); ok {
		return s
	}
	return nil
}

// ---- the loopback callback listener -------------------------------------------------------------------------------- //

type callback struct {
	state  string
	port   int
	result map[string]string
	done   chan struct{}
	once   sync.Once
	server *http.Server
}

func newCallback(state string, port int) (*callback, error) {
	ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		if port == 0 {
			return nil, err
		}
		ln, err = net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			return nil, err
		}
	}
	actualPort := ln.Addr().(*net.TCPAddr).Port
	cb := &callback{state: state, port: actualPort, done: make(chan struct{})}
	mux := http.NewServeMux()
	mux.HandleFunc(CallbackPath, func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		res := map[string]string{}
		for _, k := range []string{"code", "error", "error_description", "state", "client_id"} {
			if v := q.Get(k); v != "" {
				res[k] = v
			}
		}
		writePage := func(status int, text string) {
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			w.WriteHeader(status)
			_, _ = fmt.Fprintf(w, "<!doctype html><meta charset=utf-8><title>gohan</title>"+
				"<body style='font-family:system-ui;padding:3em'><p>%s</p></body>", text)
		}
		if res["state"] != cb.state {
			writePage(http.StatusBadRequest, "This sign-in link does not match the pending sign-in.")
			return
		}
		switch {
		case res["error"] != "":
			writePage(http.StatusBadRequest, "ChatGPT was not connected. You can close this window.")
		case res["code"] == "":
			writePage(http.StatusBadRequest, "The callback did not contain an authorization code.")
			res = map[string]string{"error": "missing_code"}
		default:
			writePage(http.StatusOK, "Signed in. You can close this window and return to the terminal.")
		}
		cb.once.Do(func() {
			cb.result = res
			close(cb.done)
		})
	})
	cb.server = &http.Server{Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	go func() { _ = cb.server.Serve(ln) }()
	return cb, nil
}

func (cb *callback) redirectURI() string {
	return fmt.Sprintf("http://127.0.0.1:%d%s", cb.port, CallbackPath)
}

func (cb *callback) wait(ctx context.Context, timeout time.Duration) (map[string]string, error) {
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case <-cb.done:
		return cb.result, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-timer.C:
		return nil, &AuthError{msg: "timed out waiting for the browser sign-in"}
	}
}

func (cb *callback) close() {
	if cb.server != nil {
		_ = cb.server.Close()
	}
}

func randomBytes(n int) []byte {
	b := make([]byte, n)
	_, _ = rand.Read(b)
	return b
}

func tokenURLSafe(n int) string {
	b := make([]byte, n)
	_, _ = rand.Read(b)
	return b64url(b)
}

func sha256Sum(b []byte) []byte {
	sum := sha256.Sum256(b)
	return sum[:]
}
