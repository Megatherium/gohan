// Package session: sessions on disk, user settings, and the context the first message carries (environment,
// AGENTS.md, skills). A session is a runtime directory under $GOHAN_HOME/sessions/<id>/ with the runtime's usual
// layout (prompt.md, config.json, transcript.json, log/, .state/) plus session.json (cwd, created, mode).
package session

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"gohan/internal/auth"
	rt "gohan/internal/runtime"

	"github.com/gofrs/flock"
	"gopkg.in/yaml.v3"
)

//go:embed prompt.md
var promptMD string

const (
	DefaultModel      = "gpt-6.1-sol"
	TrashedAt         = ".trashed-at"
	modelsTTLSecs     = 24 * 3600
	defaultCatalogURL = "https://models.dev/api.json"
	interactiveNote   = "\nThis is an interactive session with a person. A reply without a tool call ends your turn and is " +
		"shown to them; their next message continues the session.\n"
)

// DefaultModels is the model each provider starts with.
var DefaultModels = map[string]any{
	"openai-responses": DefaultModel, "anthropic": "claude-opus-5-5", "openai-chat": nil,
}

// Service is a built-in sign-in preset for `gohan login <service>`.
type Service struct {
	Label     string
	Provider  string
	APIKeyEnv string
	APIBase   string
	Model     string
}

// Services are the built-in presets.
var Services = map[string]Service{
	"openai":     {"OpenAI", "openai-responses", "OPENAI_API_KEY", "", DefaultModel},
	"anthropic":  {"Anthropic", "anthropic", "ANTHROPIC_API_KEY", "", "claude-opus-5-5"},
	"openrouter": {"OpenRouter", "openai-chat", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1", "anthropic/claude-opus-5-5"},
	"gemini":     {"Google Gemini", "openai-chat", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-4-neon"},
	"deepseek":   {"DeepSeek", "openai-chat", "DEEPSEEK_API_KEY", "https://api.deepseek.com/v1", "deepseek-v4-pro"},
	"kimi":       {"Moonshot Kimi", "openai-chat", "MOONSHOT_API_KEY", "https://api.moonshot.ai/v1", "kimi-k3.1-pro"},
	"kimi-cn":    {"Moonshot Kimi (CN)", "openai-chat", "MOONSHOT_API_KEY", "https://api.moonshot.cn/v1", "kimi-k3.1-pro"},
	"qwen":       {"Alibaba Qwen", "openai-chat", "DASHSCOPE_API_KEY", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "qwen3.8-max"},
	"qwen-cn":    {"Alibaba Qwen (CN)", "openai-chat", "DASHSCOPE_API_KEY", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen3.8-max"},
	"zai":        {"Z.ai GLM", "openai-chat", "ZAI_API_KEY", "https://api.z.ai/api/paas/v4", "glm-5.3"},
	"zhipu":      {"Zhipu GLM (CN)", "openai-chat", "ZHIPU_API_KEY", "https://open.bigmodel.cn/api/paas/v4", "glm-5.3"},
	"minimax":    {"MiniMax", "openai-chat", "MINIMAX_API_KEY", "https://api.minimax.io/v1", "MiniMax-M3"},
	"minimax-cn": {"MiniMax (CN)", "openai-chat", "MINIMAX_API_KEY", "https://api.minimax.cn/v1", "MiniMax-M3"},
	"xai":        {"xAI", "openai-chat", "XAI_API_KEY", "https://api.x.ai/v1", "grok-4.7"},
	"groq":       {"Groq", "openai-chat", "GROQ_API_KEY", "https://api.groq.com/openai/v1", "openai/gpt-oss-120b"},
	"mistral":    {"Mistral", "openai-chat", "MISTRAL_API_KEY", "https://api.mistral.ai/v1", "mistral-large-4"},
}

// KeyServices are the presets that take an API key, in display order.
var KeyServices = []string{"openai", "anthropic", "openrouter", "gemini", "deepseek", "kimi", "kimi-cn", "qwen",
	"qwen-cn", "zai", "zhipu", "minimax", "minimax-cn", "xai", "groq", "mistral"}

var projectFiles = []string{"AGENTS.md", "CLAUDE.md"} // per directory, the first that exists

// userSettings are the keys of ~/.gohan/config.json a session's config takes over.
var userSettings = map[string]bool{"model": true, "reasoning_effort": true, "api_base": true, "auth": true,
	"api_key_env": true, "bash_timeout_s": true, "request_extra": true, "shell_environment_policy": true,
	"retry_budget_s": true, "request_max_retries": true, "stream_max_retries": true,
	"unbounded_connection_retries": true, "stream_idle_timeout_ms": true, "compaction": true,
	"progress_updates": true, "context_window": true, "max_output_tokens": true, "model_options": true,
	"service_tier": true, "provider": true, "send_reasoning": true}
var providerSettings = map[string]bool{"model": true, "api_base": true, "auth": true, "api_key_env": true,
	"request_extra": true, "context_window": true, "max_output_tokens": true, "model_options": true, "service_tier": true}

// ContextWindows: context windows reported by GET /v1/models on the ChatGPT plan, 2026-10-11; the cache in
// models.json is preferred.
var ContextWindows = map[string]int{
	"gpt-6.2-astra": 1050000, "gpt-6.2-sol": 1050000, "gpt-6.1-terra": 1050000,
	"gpt-6.1-sol": 500000, "gpt-6-astra": 272000, "gpt-6-sol": 272000, "gpt-6-luna": 272000,
	"gpt-5.6-sol": 272000, "gpt-5.6-terra": 272000, "gpt-5.6-luna": 272000,
	"claude-fable-5-2": 1000000, "claude-fable-5-1": 1000000, "claude-fable-5": 1000000, "claude-opus-5-5": 1000000,
	"claude-opus-5": 1000000, "claude-opus-4-8": 1000000, "claude-opus-4-7": 1000000, "claude-opus-4-6": 1000000,
	"claude-sonnet-4-6": 1000000, "claude-sonnet-5-5": 1000000, "claude-sonnet-5": 1000000,
	"claude-haiku-5-5": 1000000, "claude-haiku-4-5": 200000, "claude-sonnet-4-5": 200000, "claude-opus-4-5": 200000,
	"gemini-4-neon": 1048576, "gemini-4-hydrogen": 1048576, "gemini-4-carbon": 1048576, "gemini-4-argon": 1048576,
	"gemini-3.8-flash": 1048576, "gemini-3.1-pro-preview": 1048576, "gemini-2.5-pro": 1048576,
	"gemini-2.5-flash": 1048576,
	"deepseek-v4-pro":  1048576, "deepseek-v4.1-flash": 1048576, "deepseek-v4-flash": 1048576,
	"deepseek-chat": 128000, "deepseek-reasoner": 128000,
	"kimi-k3.1-pro": 1048576, "kimi-k3": 1048576, "kimi-k2.7-code": 262144, "kimi-k2.6": 262144,
	"qwen4-max": 1000000, "qwen3.8-max": 1000000, "qwen3.8-flash": 1000000,
	"glm-5.3": 1048576, "glm-5.3-flash": 1048576, "glm-5": 200000, "glm-4.7": 200000,
	"MiniMax-M3": 1000000, "MiniMax-M3.1-Flash": 1048576, "minimax-m3": 1000000, "minimax-m3.1-flash": 1048576,
	"mistral-large-4": 1048576, "mistral-large-4-0": 1048576, "devstral-2512": 262144, "gpt-oss-120b": 131072,
	"grok-4.7": 500000, "grok-4.6": 500000, "grok-4.5": 500000, "grok-4": 256000,
}

// ---- JSON helpers (small, dependency-free) ------------------------------------------------------------------------ //

func parse(b []byte) (any, error) {
	dec := json.NewDecoder(strings.NewReader(string(b)))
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

func asMaps(v any) []map[string]any {
	var out []map[string]any
	switch t := v.(type) {
	case []any:
		for _, x := range t {
			if m := asMap(x); m != nil {
				out = append(out, m)
			}
		}
	case []map[string]any:
		out = append(out, t...)
	}
	return out
}

func str(v any) string {
	switch t := v.(type) {
	case string:
		return t
	case json.Number:
		return t.String()
	}
	return ""
}

func num(v any) float64 {
	if n, ok := v.(json.Number); ok {
		f, _ := n.Float64()
		return f
	}
	if f, ok := v.(float64); ok {
		return f
	}
	if i, ok := v.(int); ok {
		return float64(i)
	}
	return 0
}

func writeJSON(path string, data any) error {
	raw, err := json.MarshalIndent(data, "", " ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func readJSON(path string) map[string]any {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	v, err := parse(raw)
	if err != nil {
		return nil
	}
	return asMap(v)
}

// ---- settings ------------------------------------------------------------------------------------------------------ //

// SessionsDir is where sessions live.
func SessionsDir() string { return filepath.Join(auth.Home(), "sessions") }

// SettingsError: config.json is there but cannot be used; the message says where and why.
type SettingsError struct{ msg string }

func (e *SettingsError) Error() string { return e.msg }

// SettingsPath is the user's settings file.
func SettingsPath() string { return filepath.Join(auth.Home(), "config.json") }

// ReadSettings is the person's settings; empty when there is no file. A file that is not a JSON object returns a
// SettingsError, so nothing goes on as if the settings were the defaults.
func ReadSettings() (map[string]any, error) {
	path := SettingsPath()
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return map[string]any{}, nil
		}
		return nil, &SettingsError{msg: fmt.Sprintf("%s cannot be read (%v).", path, err)}
	}
	v, err := parse(raw)
	if err != nil {
		return nil, &SettingsError{msg: fmt.Sprintf("%s is not valid JSON (%v). Fix it, or move the file away to start from the defaults.", path, err)}
	}
	data := asMap(v)
	if data == nil {
		return nil, &SettingsError{msg: fmt.Sprintf("%s must hold a JSON object ({...}). Fix it, or move the file away to start from the defaults.", path)}
	}
	if err := rt.ValidateCompaction(data["compaction"]); err != nil {
		return nil, &SettingsError{msg: fmt.Sprintf("%s: %v", path, err)}
	}
	return data, nil
}

// LoadSettings is the settings, or empty when the file cannot be used.
func LoadSettings() map[string]any {
	data, err := ReadSettings()
	if err != nil {
		return map[string]any{}
	}
	return data
}

// WriteSettings saves the settings file atomically.
func WriteSettings(data map[string]any) error {
	if err := os.MkdirAll(auth.Home(), 0o700); err != nil {
		return err
	}
	return writeJSON(SettingsPath(), data)
}

func withSettingsLock(fn func() error) error {
	if err := os.MkdirAll(auth.Home(), 0o700); err != nil {
		return err
	}
	fl := flock.New(filepath.Join(auth.Home(), "config.lock"))
	if err := fl.Lock(); err != nil {
		return err
	}
	defer func() { _ = fl.Unlock() }()
	return fn()
}

// SaveSetting sets one key.
func SaveSetting(key string, value any) error {
	return withSettingsLock(func() error {
		data, err := ReadSettings()
		if err != nil {
			return err
		}
		data[key] = value
		return WriteSettings(data)
	})
}

// ServiceSettings returns preset settings for a built-in service (empty for openai/anthropic whose provider defaults apply).
func ServiceSettings(service string) map[string]any {
	svc, ok := Services[service]
	if !ok || svc.APIBase == "" {
		return map[string]any{}
	}
	out := map[string]any{"api_base": svc.APIBase}
	if svc.APIKeyEnv != "" {
		out["api_key_env"] = svc.APIKeyEnv
	}
	if svc.Model != "" {
		out["model"] = svc.Model
	}
	return out
}

func isSameService(settings map[string]any, provider string, extra map[string]any) bool {
	current := orStr(settings["provider"], "openai-responses")
	if current != provider {
		return false
	}
	if len(extra) == 0 {
		return settings["api_base"] == nil
	}
	for k, v := range extra {
		if k == "model" {
			continue
		}
		if fmt.Sprint(settings[k]) != fmt.Sprint(v) {
			return false
		}
	}
	return true
}

// SetDefaultProvider updates config.json to use provider and extra settings, dropping stale provider settings when switching.
func SetDefaultProvider(name string, extra map[string]any) ([]string, error) {
	var dropped []string
	err := withSettingsLock(func() error {
		data, err := ReadSettings()
		if err != nil {
			return err
		}
		if !isSameService(data, name, extra) {
			for k := range providerSettings {
				if _, keep := extra[k]; !keep {
					if _, exists := data[k]; exists {
						delete(data, k)
						dropped = append(dropped, k)
					}
				}
			}
			sort.Strings(dropped)
		}
		data["provider"] = name
		for k, v := range extra {
			if v != nil {
				data[k] = v
			}
		}
		return WriteSettings(data)
	})
	return dropped, err
}

// SaveAPIKey stores an API key in auth.json and sets its provider as default when requested or when no other credentials exist.
func SaveAPIKey(label, provider, envName, key string, setDefault bool, service string) ([]string, bool, error) {
	store := auth.NewStore("")
	others := store.HasLogin()
	if !others {
		for _, svc := range Services {
			if rt.APIKey(svc.APIKeyEnv) != "" {
				others = true
				break
			}
		}
	}
	if _, err := store.SetAPIKey(envName, key); err != nil {
		return nil, false, err
	}
	said := []string{fmt.Sprintf("Saved in %s (only your account can read it). It is used when %s is not set in the environment.",
		store.Path(), envName)}
	if provider == "" {
		said = append(said, fmt.Sprintf("Name it in the settings that use it: \"api_key_env\": %q.", envName))
		return said, false, nil
	}
	extra := ServiceSettings(service)
	settings := LoadSettings()
	same := isSameService(settings, provider, extra)
	if setDefault || (!same && !others) {
		dropped, err := SetDefaultProvider(provider, extra)
		if err != nil {
			return nil, false, err
		}
		msg := fmt.Sprintf("New sessions will use %s (%s)", label, provider)
		if len(dropped) > 0 {
			msg += fmt.Sprintf(" (removed the previous provider's %s from %s)", strings.Join(dropped, ", "), SettingsPath())
		}
		said = append(said, msg+".")
		return said, false, nil
	}
	return said, !same, nil
}

// ---- models cache -------------------------------------------------------------------------------------------------- //

// ModelsCache is $GOHAN_HOME/models.json (populated by `gohan models --sync`).
func ModelsCache() map[string]any { return readJSON(filepath.Join(auth.Home(), "models.json")) }

// RefreshModels fetches the model list with its metadata (context windows) and caches it.
func RefreshModels(token, apiBase, provider string, timeout time.Duration) ([]map[string]any, error) {
	var models []map[string]any
	if provider == "anthropic" {
		data, err := getJSON(strings.TrimRight(apiBase, "/")+"/v1/models?limit=1000", map[string]string{
			"x-api-key": token, "anthropic-version": "2023-06-01"}, timeout)
		if err != nil {
			return nil, err
		}
		for _, m := range asMaps(data["data"]) {
			models = append(models, map[string]any{"slug": m["id"], "display_name": m["display_name"],
				"context_window": orNum(m["max_input_tokens"], m["context_window"]), "visibility": "list"})
		}
	} else {
		data, err := getJSON(strings.TrimRight(apiBase, "/")+"/models", map[string]string{"Authorization": "Bearer " + token}, timeout)
		if err != nil {
			return nil, err
		}
		if ms := asMap(data["models"]); ms != nil {
			for slug, m := range ms {
				if mm := asMap(m); mm != nil {
					models = append(models, map[string]any{"slug": slug, "display_name": orStr(mm["display_name"], mm["name"]),
						"context_window": mm["context_window"]})
				}
			}
		} else {
			for _, m := range asMaps(data["data"]) {
				top := asMap(m["top_provider"])
				cw := m["context_window"]
				if cw == nil {
					cw = m["context_length"]
				}
				if cw == nil {
					cw = m["max_model_len"]
				}
				if cw == nil {
					cw = m["input_token_limit"]
				}
				if cw == nil && top != nil {
					cw = top["context_length"]
				}
				models = append(models, map[string]any{"slug": m["id"],
					"display_name": orStr(m["name"], m["display_name"]), "context_window": cw})
			}
		}
	}
	previous := ModelsCache()
	known := asMap(previous["models"])
	if known == nil {
		known = map[string]any{}
	}
	for _, m := range models {
		slug := str(m["slug"])
		if slug == "" {
			continue
		}
		prev := asMap(known[slug])
		if prev == nil {
			prev = map[string]any{}
		}
		merged := map[string]any{}
		for k, v := range prev {
			merged[k] = v
		}
		for _, k := range []string{"display_name", "context_window", "visibility", "input_modalities"} {
			if v := m[k]; v != nil {
				merged[k] = v
			}
		}
		known[slug] = merged
	}
	cache := map[string]any{"fetched": float64(time.Now().Unix()), "models": known}
	if e := previous["efforts"]; e != nil {
		cache["efforts"] = e
	}
	if err := os.MkdirAll(auth.Home(), 0o700); err != nil {
		return nil, err
	}
	return models, writeJSON(filepath.Join(auth.Home(), "models.json"), cache)
}

// SyncCatalog syncs per-token pricing and context windows from an external JSON catalog (default models.dev) into
// models.json. Returns the number of updated model entries.
func SyncCatalog(url string, timeout time.Duration) (int, error) {
	if url == "" {
		if s := LoadSettings(); s["model_catalog_url"] != nil {
			url = str(s["model_catalog_url"])
		} else {
			url = defaultCatalogURL
		}
	}
	if url == "" {
		return 0, nil
	}
	raw, err := getJSON(url, nil, timeout)
	if err != nil {
		return 0, err
	}
	updates := map[string]map[string]any{}
	for _, prov := range raw {
		pm := asMap(prov)
		if pm == nil {
			continue
		}
		models := asMap(pm["models"])
		if models == nil {
			continue
		}
		for slug, info := range models {
			im := asMap(info)
			if im == nil {
				continue
			}
			entry := map[string]any{}
			if name := str(im["name"]); name != "" {
				entry["display_name"] = name
			}
			if limits := asMap(im["limit"]); limits != nil {
				if n := int(num(limits["context"])); n > 0 {
					entry["context_window"] = n
				}
			}
			if cost := asMap(im["cost"]); cost != nil && cost["input"] != nil && cost["output"] != nil {
				inp := num(cost["input"]) / 1e6
				out := num(cost["output"]) / 1e6
				cr := num(cost["cache_read"]) / 1e6
				cw := inp
				if cost["cache_write"] != nil {
					cw = num(cost["cache_write"]) / 1e6
				}
				entry["pricing"] = map[string]any{"input": inp, "cached_input": cr, "cache_write": cw, "output": out}
			}
			if len(entry) > 0 {
				for _, key := range []string{slug, lastSegment(slug)} {
					if updates[key] == nil {
						updates[key] = map[string]any{}
					}
					for k, v := range entry {
						updates[key][k] = v
					}
				}
			}
		}
	}
	cache := ModelsCache()
	known := asMap(cache["models"])
	if known == nil {
		known = map[string]any{}
	}
	for slug, entry := range updates {
		prev := asMap(known[slug])
		if prev == nil {
			prev = map[string]any{}
		}
		merged := map[string]any{}
		for k, v := range prev {
			merged[k] = v
		}
		for k, v := range entry {
			merged[k] = v
		}
		known[slug] = merged
	}
	out := map[string]any{"fetched": cache["fetched"], "catalog_synced": float64(time.Now().Unix()), "models": known}
	if e := cache["efforts"]; e != nil {
		out["efforts"] = e
	} else {
		out["efforts"] = map[string]any{}
	}
	if out["fetched"] == nil {
		out["fetched"] = float64(time.Now().Unix())
	}
	return len(updates), writeJSON(filepath.Join(auth.Home(), "models.json"), out)
}

func orStr(a, b any) string {
	if s := str(a); s != "" {
		return s
	}
	return str(b)
}

func orNum(a, b any) any {
	if num(a) > 0 {
		return a
	}
	return b
}

func lastSegment(s string) string {
	if i := strings.LastIndex(s, "/"); i >= 0 {
		return s[i+1:]
	}
	return s
}

func getJSON(u string, headers map[string]string, timeout time.Duration) (map[string]any, error) {
	client := &http.Client{Timeout: timeout}
	req, err := http.NewRequest("GET", u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw))[:min(500, len(raw))])
	}
	v, err := parse(raw)
	if err != nil {
		return nil, err
	}
	return asMap(v), nil
}

// ModelsStale: whether the models cache is older than a day.
func ModelsStale() bool {
	return float64(time.Now().Unix())-num(ModelsCache()["fetched"]) > modelsTTLSecs
}

// ContextWindow for a model: the cache first, then the built-in table.
func ContextWindow(model string) any {
	bm := rt.BaseModel(model)
	if cached := asMap(asMap(ModelsCache()["models"])[model]); cached != nil {
		if n := int(num(cached["context_window"])); n > 0 {
			return n
		}
	}
	for _, k := range []string{model, bm, strings.ToLower(bm)} {
		if n, ok := ContextWindows[k]; ok {
			return n
		}
	}
	return nil
}

// CredentialsProblem: why a session with this config has nothing to sign its requests with, in words for the person.
// Empty when it has, and for any service but the two public ones: a gateway or a local server may need no key.
func CredentialsProblem(cfg map[string]any) string {
	name := orStr(cfg["provider"], "openai-responses")
	mode := orStr(cfg["auth"], "auto")
	var env, defBase string
	switch name {
	case "anthropic":
		env, defBase = "ANTHROPIC_API_KEY", "https://api.anthropic.com"
	case "openai-chat":
		env = "OPENAI_API_KEY"
	default:
		env, defBase = "OPENAI_API_KEY", "https://api.openai.com/v1"
	}
	env = orStr(cfg["api_key_env"], env)
	if mode == "none" || name == "openai-chat" {
		return ""
	}
	if strings.TrimRight(str(cfg["api_base"]), "/") != strings.TrimRight(defBase, "/") {
		return ""
	}
	if name == "openai-responses" && (mode == "auto" || mode == "chatgpt") && auth.NewStore("").HasLogin() {
		return "" // (only OpenAI's own address gets the sign-in: runtime.planSigns)
	}
	if (mode == "auto" || mode == "api_key") && rt.APIKey(env) != "" {
		return ""
	}
	if name == "anthropic" {
		return fmt.Sprintf("No Anthropic API key. Save one with `gohan login anthropic`, or set %s.\n"+
			"(Claude subscriptions cannot be used; Claude models need an API key.)", env)
	}
	if mode == "chatgpt" {
		return "Not signed in with ChatGPT. Run `gohan login`."
	}
	return "Not signed in. One of these sets gohan up:\n" +
		"  gohan login             sign in with ChatGPT (uses your Plus or Pro plan)\n" +
		fmt.Sprintf("  gohan login openai      save an OpenAI API key (or set %s)\n", env) +
		"  gohan login anthropic   save an Anthropic API key and use Claude models"
}

// ---- creating sessions --------------------------------------------------------------------------------------------- //

// NewConfig is the config.json a session started in cwd now would get: the settings and the overrides.
func NewConfig(cwd string, interactive bool, overrides map[string]any) map[string]any {
	settings := LoadSettings()
	name := orStr(overrides["provider"], orStr(settings["provider"], "openai-responses"))
	p := providerByName(name)
	config := map[string]any{"provider": name, "model": DefaultModels[name],
		"reasoning_effort": rt.DefaultConfig["reasoning_effort"], "workdir": cwd, "auth": "auto",
		"api_key_env": p.APIKeyEnv(), "retry_budget_s": nil}
	if p.DefaultAPIBase() != "" {
		config["api_base"] = p.DefaultAPIBase()
	}
	same := orStr(settings["provider"], "openai-responses") == name
	for k, v := range settings {
		if userSettings[k] && (same || !providerSettings[k]) {
			config[k] = v
		}
	}
	if interactive {
		config["max_turns"] = nil
		config["reasoning_summary"] = "auto" // no turn cap: the person can interrupt any time
		if config["progress_updates"] == nil {
			config["progress_updates"] = true // someone is watching: tell them what is happening
		}
	}
	for k, v := range overrides {
		config[k] = v
	}
	if config["context_window"] == nil {
		if m := str(config["model"]); m != "" {
			config["context_window"] = ContextWindow(m)
		}
	}
	return config
}

func providerByName(name string) rt.Provider {
	n := name
	return rt.GetProvider(&n)
}

// Create makes a new session directory for cwd and returns its path.
func Create(cwd string, interactive bool, overrides map[string]any) (string, error) {
	sid := time.Now().Format("20060102-150405") + "-" + randHex(3)
	d := filepath.Join(SessionsDir(), sid)
	if err := os.MkdirAll(d, 0o755); err != nil {
		return "", err
	}
	project := true
	if cwd == "" {
		// Outside the session: trashing its conversation must not remove files a branch still works on.
		cwd = filepath.Join(auth.Home(), "workspaces", sid)
		if err := os.MkdirAll(cwd, 0o755); err != nil {
			return "", err
		}
		project = false
	}
	prompt := promptMD
	if interactive {
		prompt += interactiveNote
	}
	if err := os.WriteFile(filepath.Join(d, "prompt.md"), []byte(prompt), 0o644); err != nil {
		return "", err
	}
	config := NewConfig(cwd, interactive, overrides)
	// Decided once, when the session starts: a folder the person has not said they trust keeps its AGENTS.md and
	// project skills out of the context, wherever the session was started from.
	config["project_instructions"] = project && Trust(cwd) == true
	if !project {
		config["workdir"] = cwd
		config["project_instructions"] = false
	}
	if err := writeJSON(filepath.Join(d, "config.json"), config); err != nil {
		return "", err
	}
	info := map[string]any{"id": sid, "cwd": cwd, "project": nil, "created": time.Now().Format(time.RFC3339),
		"interactive": interactive}
	if project {
		info["project"] = cwd
	}
	if err := writeJSON(filepath.Join(d, "session.json"), info); err != nil {
		return "", err
	}
	return d, nil
}

// Info is a session's session.json plus its counters; path is the directory.
func Info(d string) map[string]any {
	data := readJSON(filepath.Join(d, "session.json"))
	if data == nil {
		return map[string]any{}
	}
	meta := readJSON(filepath.Join(d, ".state", "meta.json"))
	if meta == nil {
		meta = map[string]any{}
	}
	data["turns"] = orNum(meta["turn"], 0)
	st, err := os.Stat(filepath.Join(d, ".state", "meta.json"))
	if err != nil {
		if st2, err2 := os.Stat(filepath.Join(d, "session.json")); err2 == nil {
			st = st2
		}
	}
	var updated float64
	if st != nil {
		updated = float64(st.ModTime().UnixNano()) / 1e9
	}
	data["updated"] = updated
	data["asked"] = float64(updated)
	data["has_messages"] = updated > 0
	data["title"] = orStr(data["title"], FirstUserText(d))
	data["path"] = d
	data["meta"] = meta
	return data
}

func transcriptItems(d string) []map[string]any {
	raw, err := os.ReadFile(filepath.Join(d, "transcript.json"))
	if err != nil {
		return nil
	}
	v, err := parse(raw)
	if err != nil {
		return nil
	}
	if m := asMap(v); m != nil {
		return asMaps(m["items"])
	}
	return asMaps(v)
}

// FirstUserText is the person's first words in the session, without the context block that precedes them.
func FirstUserText(d string) string {
	for _, it := range transcriptItems(d) {
		if str(it["role"]) != "user" {
			continue
		}
		text := ""
		switch c := it["content"].(type) {
		case string:
			text = c
		case []any:
			for _, p := range c {
				if pm := asMap(p); pm != nil {
					if s, ok := pm["text"].(string); ok {
						text += s
					}
				}
			}
		}
		if i := strings.LastIndex(text, "</context>"); i >= 0 {
			text = text[i+len("</context>"):]
		}
		text = strings.TrimSpace(text)
		if text == "" {
			return ""
		}
		return ClipTitle(strings.SplitN(text, "\n", 2)[0], 80)
	}
	return ""
}

// ClipTitle cuts a first line too long to be a title at a word with an ellipsis.
func ClipTitle(line string, limit int) string {
	if len([]rune(line)) <= limit {
		return line
	}
	r := []rune(line)
	cut := string(r[:limit-1])
	space := strings.LastIndex(cut, " ")
	if space > limit/2 {
		cut = cut[:space]
	}
	return strings.TrimRight(cut, " ,;:-") + "…"
}

// AllSessions is every session the person has sent a message in, or that has run a model call; the one they wrote
// to last first.
func AllSessions() []map[string]any {
	root := SessionsDir()
	entries, err := os.ReadDir(root)
	if err != nil {
		return nil
	}
	var found []map[string]any
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		d := filepath.Join(root, e.Name())
		if _, err := os.Stat(filepath.Join(d, "session.json")); err != nil {
			continue
		}
		s := Info(d)
		if num(s["turns"]) > 0 || s["has_messages"] == true {
			found = append(found, s)
		}
	}
	sort.SliceStable(found, func(i, j int) bool { return num(found[i]["asked"]) > num(found[j]["asked"]) })
	return found
}

// Find returns the one session whose ID starts with prefix, or "".
func Find(prefix string) string {
	root := SessionsDir()
	entries, err := os.ReadDir(root)
	if err != nil {
		return ""
	}
	var matches []string
	for _, e := range entries {
		if e.IsDir() && strings.HasPrefix(e.Name(), prefix) {
			matches = append(matches, filepath.Join(root, e.Name()))
		}
	}
	if len(matches) == 1 {
		return matches[0]
	}
	return ""
}

// ForCWD lists the sessions started in cwd (only interactive ones by default), newest first.
func ForCWD(cwd string, interactiveOnly bool) []map[string]any {
	var out []map[string]any
	for _, s := range AllSessions() {
		if interactiveOnly && s["interactive"] != true {
			continue
		}
		if str(s["cwd"]) == cwd || str(s["project"]) == cwd {
			out = append(out, s)
		}
	}
	return out
}

// Fork makes a new session in d's folder holding d's conversation, titled "… (branch)". d is left as it is.
func Fork(d string) (string, error) {
	src := Info(d)
	cwd := str(src["cwd"])
	if cwd == "" {
		cwd, _ = os.Getwd()
	}
	new, err := Create(cwd, src["interactive"] == true, nil)
	if err != nil {
		return "", err
	}
	items := transcriptItems(d)
	if err := writeJSON(filepath.Join(new, "transcript.json"), map[string]any{"items": items}); err != nil {
		return "", err
	}
	title := str(src["title"])
	SetTitle(new, title+" (branch)")
	for _, name := range []string{"task.md", "messages.json"} {
		if raw, err := os.ReadFile(filepath.Join(d, name)); err == nil {
			_ = os.WriteFile(filepath.Join(new, name), raw, 0o644)
		}
	}
	_ = os.MkdirAll(filepath.Join(new, ".state"), 0o755)
	if raw, err := os.ReadFile(filepath.Join(d, ".state", "meta.json")); err == nil {
		_ = os.WriteFile(filepath.Join(new, ".state", "meta.json"), raw, 0o644)
	}
	return new, nil
}

// Trash moves a session to $GOHAN_HOME/trash (what `sessions rm` and /resume Ctrl-D do).
func Trash(d string) string {
	trash := filepath.Join(auth.Home(), "trash")
	_ = os.MkdirAll(trash, 0o700)
	target := filepath.Join(trash, filepath.Base(d))
	_ = os.WriteFile(filepath.Join(d, TrashedAt), []byte(time.Now().Format(time.RFC3339)), 0o644)
	if err := os.Rename(d, target); err != nil {
		return ""
	}
	return target
}

// SetTitle names a session.
func SetTitle(d, title string) {
	p := filepath.Join(d, "session.json")
	data := readJSON(p)
	if data == nil {
		data = map[string]any{}
	}
	data["title"] = title
	_ = writeJSON(p, data)
}

// AutoTitle derives a title from the model's first reply.
func AutoTitle(d string) string {
	for _, it := range transcriptItems(d) {
		if str(it["role"]) != "assistant" {
			continue
		}
		text := ""
		for _, p := range asMaps(it["content"]) {
			if str(p["type"]) == "output_text" || str(p["type"]) == "text" {
				text += str(p["text"])
			}
		}
		line := strings.TrimSpace(strings.SplitN(text, "\n", 2)[0])
		line = strings.Trim(line, "#*`> ")
		if line == "" {
			continue
		}
		return ClipTitle(line, 80)
	}
	return ""
}

// ---- the first message's context ----------------------------------------------------------------------------------- //

// GitRoot is the repository root above cwd, or "".
func GitRoot(cwd string) string {
	out, err := exec.Command("git", "-C", cwd, "rev-parse", "--show-toplevel").Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

// ProjectKey identifies the folder in the settings' trust map.
func ProjectKey(cwd string) string {
	if r, err := filepath.EvalSymlinks(cwd); err == nil {
		return r
	}
	return cwd
}

// Trust: whether the person said they trust this folder (nil = never asked).
func Trust(cwd string) any {
	projects := asMap(LoadSettings()["projects"])
	if projects == nil {
		return nil
	}
	v, ok := projects[ProjectKey(cwd)]
	if !ok {
		return nil
	}
	return v == "trusted"
}

// SetTrust records whether the person trusts this folder's AGENTS.md and project skills.
func SetTrust(cwd string, trusted bool) error {
	return withSettingsLock(func() error {
		data, err := ReadSettings()
		if err != nil {
			return err
		}
		projects := asMap(data["projects"])
		if projects == nil {
			projects = map[string]any{}
		}
		key := "untrusted"
		if trusted {
			key = "trusted"
		}
		projects[ProjectKey(cwd)] = key
		data["projects"] = projects
		return WriteSettings(data)
	})
}

// ProjectFiles: AGENTS.md (or CLAUDE.md) from the repository root down to cwd, outermost first.
func ProjectFiles(cwd string) []string {
	cwd = ProjectKey(cwd)
	root := GitRoot(cwd)
	if root == "" {
		root = cwd
	}
	var dirs []string
	for d := cwd; ; d = filepath.Dir(d) {
		dirs = append(dirs, d)
		if d == filepath.Dir(d) {
			break
		}
		if !strings.HasPrefix(filepath.Dir(d)+string(os.PathSeparator), root+string(os.PathSeparator)) && d != root {
			break
		}
	}
	var found []string
	for i := len(dirs) - 1; i >= 0; i-- {
		for _, name := range projectFiles {
			p := filepath.Join(dirs[i], name)
			if st, err := os.Stat(p); err == nil && !st.IsDir() {
				found = append(found, p)
				break
			}
		}
	}
	return found
}

// Environment is the <environment> block of the first message.
func Environment(cwd string) string {
	osName := runtime.GOOS + " (" + runtime.GOARCH + ")"
	if runtime.GOOS == "darwin" {
		osName = "macOS (" + runtime.GOARCH + ")"
	} else if v := kernelRelease(); v != "" {
		osName = runtime.GOOS + " " + v + " (" + runtime.GOARCH + ")"
	}
	shell := filepath.Base(orStr(os.Getenv("SHELL"), "sh"))
	lines := []string{"cwd: " + cwd, "os: " + osName, "shell: " + shell + " (commands run in bash -lc)",
		"date: " + time.Now().Format("2006-01-02")}
	if root := GitRoot(cwd); root != "" {
		lines = append(lines, "git repository: "+root)
	}
	return strings.Join(lines, "\n")
}

// UserFile is the person's own instructions for every session: AGENTS.md in $GOHAN_HOME.
func UserFile() string {
	f := filepath.Join(auth.Home(), "AGENTS.md")
	if st, err := os.Stat(f); err == nil && !st.IsDir() {
		return f
	}
	return ""
}

// Skill is one Agent Skills directory with a SKILL.md.
type Skill struct {
	Name            string
	Description     string
	Path            string
	ModelInvocation bool
}

// FrontMatter reads the YAML fields between the two --- lines that open a SKILL.md.
func FrontMatter(text string) map[string]string {
	lines := strings.Split(text, "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return map[string]string{}
	}
	end := -1
	for i := 1; i < len(lines); i++ {
		if strings.TrimSpace(lines[i]) == "---" {
			end = i
			break
		}
	}
	if end < 0 {
		return map[string]string{}
	}
	var raw map[string]any
	if err := yaml.Unmarshal([]byte(strings.Join(lines[1:end], "\n")), &raw); err != nil || raw == nil {
		return map[string]string{}
	}
	out := make(map[string]string, len(raw))
	for k, v := range raw {
		if v == nil {
			continue
		}
		out[strings.TrimSpace(k)] = strings.TrimSpace(fmt.Sprint(v))
	}
	return out
}

// Skills lists the skills this folder's sessions are told about: the person's own, then (in a folder they trust)
// the repository's and cwd's. One entry per name; a later directory replaces an earlier one.
func Skills(cwd string, project bool) []Skill {
	var dirs []string
	dirs = append(dirs, filepath.Join(auth.Home(), "skills"))
	if project {
		cwd = ProjectKey(cwd)
		bases := []string{orStr(GitRoot(cwd), cwd), cwd}
		seen := map[string]bool{}
		for _, base := range bases {
			if seen[base] {
				continue
			}
			seen[base] = true
			dirs = append(dirs, filepath.Join(base, ".agents", "skills"), filepath.Join(base, ".freehand", "skills"))
		}
	}
	found := map[string]Skill{}
	var order []string
	for _, root := range dirs {
		entries, err := os.ReadDir(root)
		if err != nil {
			continue
		}
		var names []string
		for _, e := range entries {
			names = append(names, e.Name())
		}
		sort.Strings(names)
		for _, name := range names {
			f := filepath.Join(root, name, "SKILL.md")
			raw, err := os.ReadFile(f)
			if err != nil {
				continue
			}
			text := string(raw)
			if len(text) > 8000 {
				text = text[:8000]
			}
			meta := FrontMatter(text)
			skillName := orStr(meta["name"], name)
			if _, ok := found[skillName]; !ok {
				order = append(order, skillName)
			}
			desc := strings.Join(strings.Fields(meta["description"]), " ")
			if len(desc) > 500 {
				desc = desc[:500]
			}
			dmv := strings.ToLower(strings.TrimSpace(meta["disable-model-invocation"]))
			found[skillName] = Skill{Name: skillName, Description: desc, Path: f,
				ModelInvocation: dmv != "true" && dmv != "yes" && dmv != "1"}
		}
	}
	out := make([]Skill, 0, len(order))
	for _, n := range order {
		out = append(out, found[n])
	}
	return out
}

// ContextBlock is environment and instructions, sent once at the start of a session as part of the first message.
// project is false in a folder the person does not trust, whose AGENTS.md and skills are then left out.
func ContextBlock(cwd string, project bool) string {
	parts := []string{"<environment>\n" + Environment(cwd) + "\n</environment>"}
	files := []string{}
	if mine := UserFile(); mine != "" {
		files = append(files, mine)
	}
	if project {
		files = append(files, ProjectFiles(cwd)...)
	}
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		text := string(raw)
		tag := "project_instructions"
		if f == UserFile() {
			tag = "user_instructions"
		}
		if len(text) > 40000 {
			text = text[:40000] + fmt.Sprintf("\n…[truncated; full file: %s]", f)
		}
		parts = append(parts, fmt.Sprintf("<%s path=\"%s\">\n%s\n</%s>", tag, f, strings.TrimSpace(text), tag))
	}
	var listed []Skill
	for _, s := range Skills(cwd, project) {
		if s.ModelInvocation {
			listed = append(listed, s)
		}
	}
	if len(listed) > 0 {
		var rows []string
		for _, s := range listed {
			rows = append(rows, fmt.Sprintf("- %s: %s (%s)", s.Name, s.Description, s.Path))
		}
		parts = append(parts, "<skills>\nInstructions the person keeps for particular kinds of task, one file each. "+
			"Read a file when your task matches its description.\n"+strings.Join(rows, "\n")+"\n</skills>")
	}
	return "<context>\n" + strings.Join(parts, "\n") + "\n</context>\n\n"
}

func randHex(n int) string {
	b := make([]byte, n)
	_, _ = cryptRead(b)
	return fmt.Sprintf("%x", b)
}

// ---- export -------------------------------------------------------------------------------------------------------- //

// ExportMarkdown renders a session's conversation as Markdown.
func ExportMarkdown(d string, maxOutputLines int) string {
	var sb strings.Builder
	cfg := readJSON(filepath.Join(d, "config.json"))
	if t := str(readJSON(filepath.Join(d, "session.json"))["title"]); t != "" {
		sb.WriteString("# " + t + "\n\n")
	}
	sb.WriteString(fmt.Sprintf("_Model: %s · Provider: %s · Session: %s_\n\n", str(cfg["model"]), str(cfg["provider"]),
		filepath.Base(d)))
	for _, it := range transcriptItems(d) {
		switch {
		case str(it["role"]) == "user" && str(it["type"]) != "function_call_output":
			text := contentText(it["content"])
			if strings.HasPrefix(strings.TrimSpace(text), "<context>") {
				if i := strings.LastIndex(text, "</context>"); i >= 0 { // the context block is not conversation
					text = strings.TrimSpace(text[i+len("</context>"):])
				}
			}
			if strings.HasPrefix(text, "[harness]") || text == "" {
				continue
			}
			for _, b := range asMaps(it["content"]) {
				if str(b["type"]) == "tool_result" {
					text = ""
				}
			}
			if text == "" {
				continue
			}
			sb.WriteString("## You\n\n" + strings.TrimSpace(text) + "\n\n")
		case str(it["role"]) == "assistant":
			text := contentText(it["content"])
			if text != "" {
				sb.WriteString("## " + orStr(cfg["model"], "Assistant") + "\n\n" + strings.TrimSpace(text) + "\n\n")
			}
		case str(it["type"]) == "function_call":
			sb.WriteString("```console\n$ " + str(it["name"]) + " " + str(it["arguments"]) + "\n```\n\n")
		}
	}
	return sb.String()
}

func contentText(content any) string {
	switch t := content.(type) {
	case string:
		return t
	case []any:
		var sb strings.Builder
		for _, p := range t {
			if pm := asMap(p); pm != nil {
				switch str(pm["type"]) {
				case "text", "input_text", "output_text":
					sb.WriteString(str(pm["text"]))
				}
			}
		}
		return sb.String()
	}
	return ""
}
