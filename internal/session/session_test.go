package session

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gohan/internal/auth"
)

func setup(t *testing.T) string {
	t.Setenv("GOHAN_HOME", t.TempDir())
	t.Setenv("GOHAN_SESSION", "")
	t.Setenv("OPENAI_API_KEY", "")
	cwd := t.TempDir()
	t.Cleanup(func() { _ = os.RemoveAll(auth.Home()) })
	return cwd
}

func TestCreateLaysOutTheSessionDirectory(t *testing.T) {
	cwd := setup(t)
	d, err := Create(cwd, false, map[string]any{"model": "gpt-6-astra"})
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"prompt.md", "config.json", "session.json"} {
		if _, err := os.Stat(filepath.Join(d, name)); err != nil {
			t.Errorf("%s missing: %v", name, err)
		}
	}
	cfg := readJSON(filepath.Join(d, "config.json"))
	if str(cfg["model"]) != "gpt-6-astra" || str(cfg["provider"]) != "openai-responses" || str(cfg["workdir"]) != cwd ||
		cfg["project_instructions"] != false || num(cfg["context_window"]) != 272000 {
		t.Errorf("config: %v", cfg)
	}
	prompt, _ := os.ReadFile(filepath.Join(d, "prompt.md"))
	if strings.Contains(string(prompt), "interactive session with a person") {
		t.Error("headless sessions keep prompt.md as the paper gives it")
	}
	d2, _ := Create(cwd, true, nil)
	prompt, _ = os.ReadFile(filepath.Join(d2, "prompt.md"))
	if !strings.Contains(string(prompt), "interactive session with a person") {
		t.Error("interactive sessions get the interactive note")
	}
	cfg = readJSON(filepath.Join(d2, "config.json"))
	if cfg["max_turns"] != nil || str(cfg["reasoning_summary"]) != "auto" || cfg["progress_updates"] != true {
		t.Errorf("interactive config: %v", cfg)
	}
	if str(filepath.Base(d)) == str(filepath.Base(d2)) {
		t.Error("session ids must differ")
	}
}

func TestSettingsDriveNewConfigs(t *testing.T) {
	cwd := setup(t)
	if err := WriteSettings(map[string]any{"provider": "anthropic", "model": "claude-opus-5-5", "reasoning_effort": "low",
		"bash_timeout_s": json.Number("60")}); err != nil {
		t.Fatal(err)
	}
	cfg := NewConfig(cwd, false, nil)
	if str(cfg["provider"]) != "anthropic" || str(cfg["model"]) != "claude-opus-5-5" || str(cfg["reasoning_effort"]) != "low" ||
		num(cfg["bash_timeout_s"]) != 60 || str(cfg["api_base"]) != "https://api.anthropic.com" || str(cfg["api_key_env"]) != "ANTHROPIC_API_KEY" {
		t.Errorf("config: %v", cfg)
	}
	// an override of the provider keeps only the provider-neutral settings
	cfg = NewConfig(cwd, false, map[string]any{"provider": "openai-responses"})
	if str(cfg["model"]) != DefaultModel || str(cfg["reasoning_effort"]) != "low" || num(cfg["bash_timeout_s"]) != 60 {
		t.Errorf("override: %v", cfg)
	}
	// a settings file that is not an object refuses to start
	if err := os.WriteFile(SettingsPath(), []byte("[1]"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadSettings(); err == nil {
		t.Error("SettingsError expected")
	}
}

func TestContextBlockCarriesEnvironmentAndInstructions(t *testing.T) {
	cwd := setup(t)
	if err := os.WriteFile(filepath.Join(cwd, "AGENTS.md"), []byte("# Rules\nuse tabs\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(cwd, ".agents", "skills", "review"), 0o755); err != nil {
		t.Fatal(err)
	}
	skill := "---\nname: review\ndescription: >\n  Review a diff\n  carefully\ndisable-model-invocation: false\n---\n# Review\n"
	if err := os.WriteFile(filepath.Join(cwd, ".agents", "skills", "review", "SKILL.md"), []byte(skill), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(auth.Home(), "skills", "hidden"), 0o755); err != nil {
		t.Fatal(err)
	}
	hidden := "---\nname: hidden\ndescription: Not offered to the model\ndisable-model-invocation: yes\n---\n"
	if err := os.WriteFile(filepath.Join(auth.Home(), "skills", "hidden", "SKILL.md"), []byte(hidden), 0o644); err != nil {
		t.Fatal(err)
	}
	block := ContextBlock(cwd, true)
	if !strings.HasPrefix(block, "<context>\n<environment>\ncwd: "+cwd+"\nos: linux") || !strings.Contains(block, "shell: ") ||
		!strings.Contains(block, "date: ") {
		t.Errorf("environment: %q", block)
	}
	if !strings.Contains(block, `<project_instructions path="`+filepath.Join(cwd, "AGENTS.md")+`">`+"\n# Rules\nuse tabs\n</project_instructions>") {
		t.Errorf("project instructions: %q", block)
	}
	if !strings.Contains(block, "- review: Review a diff carefully (") || strings.Contains(block, "hidden:") {
		t.Errorf("skills: %q", block)
	}
	// an untrusted folder leaves the project's instructions and skills out
	block = ContextBlock(cwd, false)
	if strings.Contains(block, "AGENTS.md") || strings.Contains(block, "review:") || !strings.Contains(block, "<environment>") {
		t.Errorf("untrusted: %q", block)
	}
	if Trust(cwd) != nil {
		t.Error("never asked")
	}
	if err := SetTrust(cwd, true); err != nil {
		t.Fatal(err)
	}
	if Trust(cwd) != true {
		t.Error("trusted")
	}
	// the person's own AGENTS.md is always included
	if err := os.WriteFile(filepath.Join(auth.Home(), "AGENTS.md"), []byte("be brief"), 0o644); err != nil {
		t.Fatal(err)
	}
	block = ContextBlock(cwd, false)
	if !strings.Contains(block, "<user_instructions") || !strings.Contains(block, "be brief") {
		t.Errorf("user instructions: %q", block)
	}
	// front matter with folded values, quotes, booleans, comments
	fm := FrontMatter("---\n# comment\nname: \"x: y\"\ndescription: >\n  a\n  b\nother: \"q\"\ndisable-model-invocation: true\n---\nbody")
	if fm["name"] != "x: y" || fm["description"] != "a b" || fm["other"] != "q" || fm["disable-model-invocation"] != "true" {
		t.Errorf("front matter: %v", fm)
	}
}

func TestSetDefaultProviderAndSaveAPIKey(t *testing.T) {
	setup(t)
	for _, env := range KnownAPIKeyEnvs() {
		t.Setenv(env, "")
	}
	// First saved key automatically becomes the default provider when no other credentials exist.
	said, otherDefault, err := SaveAPIKey("OpenRouter", "openai-chat", "OPENROUTER_API_KEY", "sk-or-1", false, "openrouter")
	if err != nil {
		t.Fatal(err)
	}
	if otherDefault || len(said) < 2 {
		t.Errorf("sole credential should auto-default: otherDefault=%v said=%v", otherDefault, said)
	}
	cfg := LoadSettings()
	if cfg["provider"] != "openai-chat" || cfg["api_base"] != "https://openrouter.ai/api/v1" || cfg["api_key_env"] != "OPENROUTER_API_KEY" {
		t.Errorf("unexpected settings after SaveAPIKey: %v", cfg)
	}

	// Saving a second key without --default keeps the existing default and signals otherDefault=true.
	_, otherDefault, err = SaveAPIKey("Anthropic", "anthropic", "ANTHROPIC_API_KEY", "sk-ant-1", false, "anthropic")
	if err != nil {
		t.Fatal(err)
	}
	if !otherDefault {
		t.Error("expected otherDefault=true when switching is not requested")
	}

	// Explicit SetDefaultProvider drops stale provider keys (api_base, api_key_env, model) from OpenRouter.
	dropped, err := SetDefaultProvider("anthropic", ServiceSettings("anthropic"))
	if err != nil {
		t.Fatal(err)
	}
	if len(dropped) != 3 {
		t.Errorf("expected api_base, api_key_env, model dropped, got %v", dropped)
	}
	cfg = LoadSettings()
	if cfg["provider"] != "anthropic" || cfg["api_base"] != nil || cfg["api_key_env"] != nil {
		t.Errorf("stale provider fields should be dropped: %v", cfg)
	}
}

func TestSessionListingForkAndTrash(t *testing.T) {
	cwd := setup(t)
	d1, _ := Create(cwd, true, nil)
	writeTranscript(t, d1, "first question")
	d2, _ := Create(cwd, false, nil)
	writeTranscript(t, d2, "second "+strings.Repeat("word ", 40))
	if s := Info(d1); str(s["title"]) != "first question" || s["interactive"] != true {
		t.Errorf("info: %v", s)
	}
	if ClipTitle(strings.Repeat("abc def ", 30), 80) == strings.Repeat("abc def ", 30) {
		t.Error("long titles are clipped at a word")
	}
	all := AllSessions()
	if len(all) != 2 || str(all[0]["path"]) != d2 || str(all[1]["path"]) != d1 {
		t.Errorf("newest first: %v", all)
	}
	if len(ForCWD(cwd, true)) != 1 || len(ForCWD(cwd, false)) != 2 {
		t.Errorf("for_cwd")
	}
	if Find(filepath.Base(d1)) != d1 {
		t.Errorf("find by prefix")
	}
	if Find("2") != "" {
		t.Error("an ambiguous or unknown prefix finds nothing")
	}
	forked, err := Fork(d1)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(str(Info(forked)["title"]), " (branch)") || FirstUserText(forked) != "first question" {
		t.Errorf("fork: %v", Info(forked))
	}
	if len(transcriptItems(forked)) != len(transcriptItems(d1)) {
		t.Error("the fork carries the conversation")
	}
	SetTitle(d1, "renamed")
	if str(Info(d1)["title"]) != "renamed" {
		t.Error("set_title")
	}
	trash := Trash(d2)
	if trash == "" {
		t.Fatal("trash")
	}
	if _, err := os.Stat(filepath.Join(trash, TrashedAt)); err != nil {
		t.Errorf("trashed marker: %v", err)
	}
	if len(AllSessions()) != 2 {
		t.Errorf("a trashed session is not listed: %v", AllSessions())
	}
	md := ExportMarkdown(d1, 60)
	if !strings.Contains(md, "## You\n\nfirst question") || !strings.Contains(md, "_Model:") {
		t.Errorf("export: %q", md)
	}
}

func writeTranscript(t *testing.T, d, text string) {
	t.Helper()
	items := []map[string]any{{"type": "message", "role": "user", "content": []any{
		map[string]any{"type": "input_text", "text": "<context>\n</context>\n\n" + text}}},
		{"type": "message", "role": "assistant", "content": []any{map[string]any{"type": "output_text", "text": "sure"}}}}
	if err := writeJSON(filepath.Join(d, "transcript.json"), map[string]any{"items": items}); err != nil {
		t.Fatal(err)
	}
	_ = os.MkdirAll(filepath.Join(d, ".state"), 0o755)
	_ = writeJSON(filepath.Join(d, ".state", "meta.json"), map[string]any{"turn": 1})
}

func TestCredentialsProblem(t *testing.T) {
	cwd := setup(t)
	base := NewConfig(cwd, false, nil)
	if p := CredentialsProblem(base); !strings.Contains(p, "Not signed in") {
		t.Errorf("no credentials: %q", p)
	}
	t.Setenv("OPENAI_API_KEY", "k")
	if p := CredentialsProblem(base); p != "" {
		t.Errorf("env key: %q", p)
	}
	anth := NewConfig(cwd, false, map[string]any{"provider": "anthropic"})
	if p := CredentialsProblem(anth); !strings.Contains(p, "No Anthropic API key") {
		t.Errorf("anthropic: %q", p)
	}
	t.Setenv("ANTHROPIC_API_KEY", "a")
	if p := CredentialsProblem(anth); p != "" {
		t.Errorf("anthropic key: %q", p)
	}
	// a gateway or a local server may need no key at all
	gw := NewConfig(cwd, false, map[string]any{"api_base": "http://localhost:8080/v1"})
	if p := CredentialsProblem(gw); p != "" {
		t.Errorf("gateway: %q", p)
	}
	chat := NewConfig(cwd, false, map[string]any{"provider": "openai-chat"})
	if p := CredentialsProblem(chat); p != "" {
		t.Errorf("chat: %q", p)
	}
	if ContextWindow("gw-gpt-6-astra") != 272000 && ContextWindow("gpt-6-astra") != 272000 {
		t.Errorf("context window: %v", ContextWindow("gpt-6-astra"))
	}
}

func TestModelsCacheRefreshAndCatalogSync(t *testing.T) {
	home := setup(t)
	srv := httptestNew(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/models" {
			_, _ = w.Write([]byte(`{"data": [{"id": "gpt-x", "context_window": 123456}]}`))
			return
		}
		_, _ = w.Write([]byte(`{"openai": {"models": {"gpt-x": {"name": "GPT X", "limit": {"context": 123456},
			"cost": {"input": 1000000, "output": 2000000, "cache_read": 100000}}}}}`))
	}))
	defer srv.Close()
	models, err := RefreshModels("k", srv.URL+"/v1", "openai-responses", 1e9)
	if err != nil || len(models) != 1 || str(models[0]["slug"]) != "gpt-x" {
		t.Fatalf("%v %v", err, models)
	}
	if num(ContextWindow("gpt-x")) != 123456 || ModelsStale() {
		t.Errorf("cache: %v", ModelsCache())
	}
	n, err := SyncCatalog(srv.URL+"/catalog", 1e9)
	if err != nil || n != 1 { // the slug and its last segment are one key
		t.Fatalf("sync: %d %v", n, err)
	}
	cached := asMapAny(ModelsCache()["models"])["gpt-x"]
	if str(cached["display_name"]) != "GPT X" || num(asMap(cached["pricing"])["input"]) != 1 {
		t.Errorf("catalog entry: %v", cached)
	}
	if _, err := os.Stat(filepath.Join(home, "..")); err != nil {
		_ = err
	}
}
