// Package auth: sign in with ChatGPT (OpenAI's documented self-serve flow for open-source, locally run apps) and
// API keys saved under the environment variable they stand in for.
//
// Docs: developers.openai.com/siwc/token-sharing-open-source (sign-in, token-reference, errors-and-recovery). The
// first sign-in registers this app with client_id=dynamic_agent_client; OpenAI returns an issued client ID bound to
// the user and workspace, which every later sign-in and refresh uses. The access token is a Bearer token for the
// normal api.openai.com/v1/responses endpoint and draws on the user's ChatGPT plan usage.
//
// Credentials live in $GOHAN_HOME/auth.json (default ~/.gohan), written atomically with mode 0600. Tokens are never
// logged or printed.
package auth

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/gofrs/flock"
	"github.com/golang-jwt/jwt/v5"
	"github.com/google/uuid"
)

const (
	AgentName         = "Freehand" // the agent name registered at the first ChatGPT sign-in
	DynamicClientID   = "dynamic_agent_client"
	Resource          = "https://api.openai.com/v1"
	PlanScope         = "chatgpt.tokens.use.direct"
	CallbackPath      = "/auth/callback"
	DefaultPort       = 1455
	UsageURL          = "https://chatgpt.com/settings/usage"
	RefreshMarginSecs = 300 // refresh this close to expiry so no request starts with a token about to lapse
)

var scope = "openid profile email offline_access resource.invoke " + PlanScope

// Refresh errors after which the token set is unusable: clear it and sign in again with the issued client ID.
var terminalRefreshErrors = map[string]bool{
	"invalid_grant": true, "invalid_refresh_token": true, "token_expired": true, "refresh_token_expired": true,
	"refresh_token_invalidated": true, "refresh_token_reused": true,
}

// AuthError is a sign-in or refresh problem; temporary unless it is a NeedLoginError.
type AuthError struct{ msg string }

func (e *AuthError) Error() string { return e.msg }

// NeedLoginError: no usable credentials; the user has to run `gohan login`.
type NeedLoginError struct{ msg string }

func (e *NeedLoginError) Error() string { return e.msg }

// Home is $GOHAN_HOME (default ~/.gohan).
func Home() string {
	if v := os.Getenv("GOHAN_HOME"); v != "" {
		return v
	}
	h, err := os.UserHomeDir()
	if err != nil {
		return ".gohan"
	}
	return filepath.Join(h, ".gohan")
}

// AuthBase is the sign-in service's address.
func AuthBase() string {
	if v := os.Getenv("GOHAN_AUTH_BASE"); v != "" {
		return strings.TrimRight(v, "/")
	}
	return "https://auth.openai.com"
}

// ---- tiny JSON helpers (the package stays dependency-free) -------------------------------------------------------- //

func parseJSON(data []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	return v, nil
}

func asMap(v any) map[string]any {
	if m, ok := v.(map[string]any); ok {
		return m
	}
	return nil
}

func str(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	if n, ok := v.(json.Number); ok {
		return n.String()
	}
	return ""
}

func num(v any) float64 {
	switch t := v.(type) {
	case json.Number:
		f, _ := t.Float64()
		return f
	case float64:
		return t
	case int:
		return float64(t)
	case string:
		f, _ := strconv.ParseFloat(strings.TrimSpace(t), 64)
		return f
	}
	return 0
}

func b64url(data []byte) string {
	return base64.RawURLEncoding.EncodeToString(data)
}

// jwtClaims decodes a JWT's payload without verifying its signature (received directly over TLS from token endpoint).
func jwtClaims(token string) (jwt.MapClaims, error) {
	claims := jwt.MapClaims{}
	parser := jwt.NewParser(jwt.WithJSONNumber())
	if _, _, err := parser.ParseUnverified(token, &claims); err != nil {
		return nil, &AuthError{msg: "malformed ID token (" + err.Error() + ")"}
	}
	return claims, nil
}

// ErrorCode pulls the error code out of an error body: {"error": {"code" | "type"}} or {"code"}.
func ErrorCode(body string) string {
	v, err := parseJSON([]byte(body))
	if err != nil {
		return ""
	}
	data := asMap(v)
	if data == nil {
		return ""
	}
	if errMap := asMap(data["error"]); errMap != nil {
		if c := str(errMap["code"]); c != "" {
			return c
		}
		return str(errMap["type"])
	}
	if s, ok := data["error"].(string); ok {
		return s
	}
	return str(data["code"])
}

func postForm(u string, fields map[string]string, timeout time.Duration) (map[string]any, error) {
	form := url.Values{}
	for k, v := range fields {
		form.Set(k, v)
	}
	req, err := newRequest("POST", u, strings.NewReader(form.Encode()))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")
	body, err := doRequest(req, timeout)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(string(body)) == "" {
		return map[string]any{}, nil
	}
	v, err := parseJSON(body)
	if err != nil {
		return nil, err
	}
	m := asMap(v)
	if m == nil {
		return nil, &AuthError{msg: "unexpected token response"}
	}
	return m, nil
}

func getJSON(u, token string, timeout time.Duration) (any, error) {
	req, err := newRequest("GET", u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	body, err := doRequest(req, timeout)
	if err != nil {
		return nil, err
	}
	return parseJSON(body)
}

// ---- the store ----------------------------------------------------------------------------------------------------- //

// Store is auth.json: {"active": <subject>, "accounts": {<subject>: record}}, plus a stable per-install host ID.
type Store struct {
	root string
	path string
}

// NewStore builds a store rooted at root (default Home()).
func NewStore(root string) *Store {
	if root == "" {
		root = Home()
	}
	return &Store{root: root, path: filepath.Join(root, "auth.json")}
}

// Root is the store's directory.
func (s *Store) Root() string { return s.root }

// Path is the auth.json path.
func (s *Store) Path() string { return s.path }

// Load reads auth.json, tolerating a missing file.
func (s *Store) Load() map[string]any {
	raw, err := os.ReadFile(s.path)
	if err != nil {
		return map[string]any{"active": nil, "accounts": map[string]any{}}
	}
	v, err := parseJSON(raw)
	if err != nil {
		return map[string]any{"active": nil, "accounts": map[string]any{}}
	}
	data := asMap(v)
	if data == nil {
		return map[string]any{"active": nil, "accounts": map[string]any{}}
	}
	if data["active"] == nil {
		data["active"] = nil
	}
	if asMap(data["accounts"]) == nil {
		data["accounts"] = map[string]any{}
	}
	return data
}

func (s *Store) writePrivate(path, text string) error {
	if err := os.MkdirAll(s.root, 0o700); err != nil {
		return err
	}
	tmp := filepath.Join(filepath.Dir(path), fmt.Sprintf(".%s.%d.tmp", filepath.Base(path), os.Getpid()))
	f, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	if _, err := f.WriteString(text); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		return err
	}
	return os.Chmod(path, 0o600)
}

// Save writes auth.json atomically with 0600 permissions.
func (s *Store) Save(data map[string]any) error {
	raw, err := marshalIndent(data)
	if err != nil {
		return err
	}
	return s.writePrivate(s.path, string(raw)+"\n")
}

func marshalIndent(v any) ([]byte, error) {
	raw, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	var out bytes.Buffer
	if err := json.Indent(&out, raw, "", " "); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}

// HostID is an opaque, stable, per-install ID (urn:uuid form), created once before the first sign-in.
func (s *Store) HostID() string {
	path := filepath.Join(s.root, "host_id")
	if raw, err := os.ReadFile(path); err == nil {
		if v := strings.TrimSpace(string(raw)); strings.HasPrefix(v, "urn:uuid:") {
			return v
		}
	}
	value := "urn:uuid:" + uuid.NewString()
	_ = s.writePrivate(path, value+"\n")
	return value
}

// Active returns the active account record, or nil.
func (s *Store) Active() map[string]any {
	data := s.Load()
	accounts := asMap(data["accounts"])
	if accounts == nil {
		return nil
	}
	sub := str(data["active"])
	if sub == "" {
		return nil
	}
	return asMap(accounts[sub])
}

// HasLogin: whether the ChatGPT sign-in signs calls (an account with a refresh token on the plan).
func (s *Store) HasLogin() bool {
	acct := s.Active()
	return acct != nil && str(acct["refresh_token"]) != "" && truthy(acct["plan_usage"])
}

func truthy(v any) bool {
	switch t := v.(type) {
	case nil:
		return false
	case bool:
		return t
	case string:
		return t != "" && t != "false" && t != "no"
	case json.Number:
		return t.String() != "0"
	default:
		return true
	}
}

// APIKeys are the keys saved with `gohan login <provider>`, each under the name of the environment variable it
// stands in for (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...).
func (s *Store) APIKeys() map[string]string {
	keys := asMap(s.Load()["api_keys"])
	out := map[string]string{}
	if keys == nil {
		return out
	}
	for k, v := range keys {
		if sv, ok := v.(string); ok && sv != "" {
			out[k] = sv
		}
	}
	return out
}

// SetAPIKey saves a key under name, or removes it with an empty value. Returns whether anything changed.
func (s *Store) SetAPIKey(name, value string) (bool, error) {
	var changed bool
	err := s.withLock(func() error {
		data := s.Load()
		keys := asMap(data["api_keys"])
		if keys == nil {
			keys = map[string]any{}
		}
		if value == "" {
			if _, ok := keys[name]; !ok {
				return nil
			}
			delete(keys, name)
			changed = true
		} else {
			keys[name] = value
			changed = true
		}
		data["api_keys"] = keys
		return s.Save(data)
	})
	return changed, err
}

// withLock serializes refreshes across processes: refresh tokens rotate, and a race invalidates one of them.
func (s *Store) withLock(fn func() error) error {
	if err := os.MkdirAll(s.root, 0o700); err != nil {
		return err
	}
	fl := flock.New(filepath.Join(s.root, "auth.lock"))
	if err := fl.Lock(); err != nil {
		return err
	}
	defer func() { _ = fl.Unlock() }()
	return fn()
}

// AccessToken is a valid access token for the active account, refreshing it when near expiry (or when forced).
func (s *Store) AccessToken(forceRefresh bool, timeout time.Duration) (string, error) {
	acct := s.Active()
	if acct == nil || str(acct["refresh_token"]) == "" {
		return "", &NeedLoginError{msg: "not signed in with ChatGPT; run `gohan login`"}
	}
	if !forceRefresh && num(acct["expires_at"])-RefreshMarginSecs > nowF() {
		return str(acct["access_token"]), nil
	}
	seen := str(acct["access_token"])
	var out string
	err := s.withLock(func() error {
		data := s.Load() // another process may have refreshed while we waited
		accounts := asMap(data["accounts"])
		acct = asMap(accounts[str(data["active"])])
		if acct == nil || str(acct["refresh_token"]) == "" {
			return &NeedLoginError{msg: "not signed in with ChatGPT; run `gohan login`"}
		}
		fresh := num(acct["expires_at"])-RefreshMarginSecs > nowF()
		if fresh && (!forceRefresh || str(acct["access_token"]) != seen) {
			out = str(acct["access_token"])
			return nil
		}
		token, err := postForm(AuthBase()+"/api/accounts/oauth/token", map[string]string{
			"grant_type": "refresh_token", "client_id": str(acct["client_id"]),
			"refresh_token": str(acct["refresh_token"]), "resource": Resource,
		}, timeout) // no scope: keep the grant
		if err != nil {
			if statusErr, ok := err.(*StatusError); ok {
				code := ErrorCode(statusErr.Body)
				if terminalRefreshErrors[code] {
					clearTokens(acct)
					_ = s.Save(data)
					return &NeedLoginError{msg: "the ChatGPT sign-in is no longer valid (" + code + "); run `gohan login`"}
				}
				return &AuthError{msg: fmt.Sprintf("token refresh failed (HTTP %d, %s)", statusErr.Status,
					orDefault(code, "no error code"))}
			}
			return &AuthError{msg: "token refresh failed (" + err.Error() + ")"}
		}
		if err := applyTokenResponse(acct, token); err != nil {
			return err
		}
		if err := s.Save(data); err != nil {
			return err
		}
		out = str(acct["access_token"])
		return nil
	})
	return out, err
}

func orDefault(s, def string) string {
	if s == "" {
		return def
	}
	return s
}

func clearTokens(acct map[string]any) {
	for _, key := range []string{"access_token", "refresh_token", "id_token", "expires_at"} {
		delete(acct, key)
	}
}

// applyTokenResponse replaces access token, expiry, scopes and (rotated) refresh token together.
func applyTokenResponse(acct map[string]any, token map[string]any) error {
	for _, field := range []string{"access_token", "refresh_token", "expires_in"} {
		if str(token[field]) == "" {
			return &AuthError{msg: "token response is missing " + field}
		}
	}
	scopes := strings.Fields(str(token["scope"]))
	if len(scopes) == 0 {
		if prev, ok := acct["scopes"].([]any); ok && len(prev) > 0 {
			scopes = nil
			for _, s := range prev {
				scopes = append(scopes, str(s))
			}
		}
	}
	acct["access_token"] = str(token["access_token"])
	acct["refresh_token"] = str(token["refresh_token"])
	acct["token_type"] = orDefault(str(token["token_type"]), "Bearer")
	acct["expires_at"] = nowF() + num(token["expires_in"])
	scopesAny := []any{}
	planUsage := false
	for _, s := range scopes {
		scopesAny = append(scopesAny, s)
		if s == PlanScope {
			planUsage = true
		}
	}
	acct["scopes"] = scopesAny
	acct["plan_usage"] = planUsage
	acct["saved_at"] = timeNow().UTC().Format("2006-01-02T15:04:05Z")
	if id := str(token["id_token"]); id != "" {
		acct["id_token"] = id
	}
	return nil
}

// APIKey is the key named by envName: from the environment, else the one saved under that name.
func APIKey(envName string) string {
	if envName == "" {
		return ""
	}
	if v := os.Getenv(envName); v != "" {
		return v
	}
	return NewStore("").APIKeys()[envName]
}

var timeNow = time.Now // seam for tests

func nowF() float64 { return float64(timeNow().Unix()) }
