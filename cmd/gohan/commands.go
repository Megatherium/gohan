package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"gohan/internal/auth"
	"gohan/internal/runtime"
	"gohan/internal/session"

	"github.com/spf13/cobra"
	"golang.org/x/term"
)

func readSecret(prompt string) string {
	fd := int(os.Stdin.Fd())
	if term.IsTerminal(fd) {
		if prompt != "" {
			fmt.Print(prompt)
		}
		raw, err := term.ReadPassword(fd)
		fmt.Println()
		if err != nil {
			return ""
		}
		return strings.TrimSpace(string(raw))
	}
	sc := bufio.NewScanner(os.Stdin)
	if sc.Scan() {
		return strings.TrimSpace(sc.Text())
	}
	return ""
}

// ---- login / logout ------------------------------------------------------------------------------------------------ //

func newLoginCmd() *cobra.Command {
	var keyEnv string
	var setDefault, newAccount, noBrowser bool
	var port int
	cmd := &cobra.Command{
		Use:   "login [chatgpt|openai|anthropic|openrouter|gemini|deepseek|kimi|qwen|zai|minimax|xai|groq|mistral]",
		Short: "sign in with ChatGPT, or save an API key",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			service := ""
			if len(args) > 0 {
				service = args[0]
			}
			if rc := runLogin(service, keyEnv, setDefault, newAccount, noBrowser, port); rc != 0 {
				return &exitError{code: rc}
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&keyEnv, "key-env", "", "save the key under this environment variable name")
	cmd.Flags().BoolVar(&setDefault, "default", false, "make this service the default for new sessions")
	cmd.Flags().BoolVar(&newAccount, "new-account", false, "sign in to an additional ChatGPT account")
	cmd.Flags().IntVar(&port, "port", auth.DefaultPort, "loopback callback port")
	cmd.Flags().BoolVar(&noBrowser, "no-browser", false, "print the sign-in link instead of opening a browser")
	return cmd
}

func runLogin(service, keyEnv string, setDefault, newAccount, noBrowser bool, port int) int {
	if (service == "" || service == "chatgpt") && keyEnv == "" {
		store := auth.NewStore("")
		hint := auth.RemoteSignIn(port)
		if hint != "" {
			fmt.Fprintln(os.Stderr, hint)
		}
		var browserFn func(string) error
		if noBrowser || hint != "" {
			browserFn = func(string) error { return nil }
		}
		acct, first, err := auth.Login(store, newAccount, port, browserFn, func(s string) { fmt.Println(s) }, 10*time.Minute)
		if err != nil {
			fmt.Fprintln(os.Stderr, "Sign-in failed:", err.Error())
			return 1
		}
		if acct == nil || acct["plan_usage"] != true {
			fmt.Fprintln(os.Stderr, "Plan usage was not granted, so gohan cannot use your ChatGPT plan with this sign-in. "+
				"Run `gohan login` again and allow it, or use your own API key (`gohan login openai`).")
			return 1
		}
		who := fmt.Sprint(acct["email"])
		if who == "" || who == "<nil>" {
			who = fmt.Sprint(acct["subject"])
		}
		fmt.Printf("Signed in with ChatGPT as %s.\n", who)
		if first {
			fmt.Printf("\nYou're using your ChatGPT plan — gohan's requests count toward your ChatGPT plan usage. "+
				"Manage usage: %s\n\n", auth.UsageURL)
		}
		fmt.Printf("Using ChatGPT plan · Manage usage: %s\n", auth.UsageURL)
		if setDefault || session.LoadSettings()["provider"] == nil {
			if _, err := session.SetDefaultProvider("openai-responses", nil); err != nil {
				fmt.Fprintln(os.Stderr, err.Error())
				return 1
			}
			fmt.Println("New sessions will use OpenAI Responses (openai-responses).")
		}
		return 0
	}

	var label, provider, env string
	if keyEnv != "" {
		label, provider, env = keyEnv, "", keyEnv
	} else {
		svc, ok := session.Services[service]
		if !ok {
			fmt.Fprintf(os.Stderr, "Unknown service %q. Choose one of: chatgpt, %s\n", service, strings.Join(session.KeyServices, ", "))
			return 2
		}
		label, provider, env = svc.Label, svc.Provider, svc.APIKeyEnv
	}

	prompt := fmt.Sprintf("%s API key (not shown), or Enter to use $%s if it is set: ", label, env)
	key := readSecret(prompt)
	if key == "" {
		key = os.Getenv(env)
	}
	if key == "" {
		fmt.Fprintln(os.Stderr, "No key given; nothing saved.")
		return 1
	}
	said, otherDefault, err := session.SaveAPIKey(label, provider, env, key, setDefault, service)
	if err != nil {
		fmt.Fprintln(os.Stderr, "could not save the key:", err)
		return 1
	}
	for _, line := range said {
		fmt.Println(line)
	}
	if otherDefault {
		extra := session.ServiceSettings(service)
		flags := "--provider " + provider
		if base, ok := extra["api_base"].(string); ok && base != "" {
			flags += fmt.Sprintf(" --api-base %s --api-key-env %s", base, env)
		}
		fmt.Printf("Use it with `gohan %s`, or make it the default: `gohan login %s --default`.\n", flags, service)
	}
	return 0
}

func newLogoutCmd() *cobra.Command {
	var keyEnv string
	cmd := &cobra.Command{
		Use:   "logout [service]",
		Short: "remove a saved API key, or sign out of ChatGPT",
		Args:  cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			service := ""
			if len(args) > 0 {
				service = args[0]
			}
			if rc := runLogout(service, keyEnv); rc != 0 {
				return &exitError{code: rc}
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&keyEnv, "key-env", "", "remove the key saved under this environment variable name")
	return cmd
}

func runLogout(service, keyEnv string) int {
	store := auth.NewStore("")
	if (service == "" || service == "chatgpt") && keyEnv == "" {
		acct := store.Active()
		if acct == nil || fmt.Sprint(acct["refresh_token"]) == "" || acct["refresh_token"] == nil {
			fmt.Println("Not signed in.")
			return 0
		}
		revoked, err := auth.Logout(store)
		if err != nil {
			fmt.Fprintln(os.Stderr, err.Error())
			return 1
		}
		if revoked {
			fmt.Println("Signed out of ChatGPT; the refresh token was revoked.")
		} else {
			fmt.Println("Signed out locally, but revocation could not be confirmed.")
		}
		return 0
	}
	env := keyEnv
	if env == "" {
		if svc, ok := session.Services[service]; ok {
			env = svc.APIKeyEnv
		}
	}
	if env == "" {
		return fail("name the service or pass --key-env NAME")
	}
	changed, err := store.SetAPIKey(env, "")
	if err != nil {
		fmt.Fprintln(os.Stderr, err.Error())
		return 1
	}
	if changed {
		fmt.Printf("Removed the key saved under %s.\n", env)
	} else {
		fmt.Printf("No key was saved under %s.\n", env)
	}
	return 0
}

// ---- status -------------------------------------------------------------------------------------------------------- //

func newStatusCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "status",
		Short: "show saved credentials and default settings",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			if rc := runStatus(); rc != 0 {
				return &exitError{code: rc}
			}
			return nil
		},
	}
}

func runStatus() int {
	store := auth.NewStore("")
	fmt.Println("Home:", auth.Home())
	if acct := store.Active(); acct != nil && acct["refresh_token"] != nil {
		email := fmt.Sprint(acct["email"])
		plan := "no"
		if acct["plan_usage"] == true {
			plan = "yes"
		}
		fmt.Printf("ChatGPT sign-in: %s (plan usage: %s)\n", email, plan)
		if exp := numAny(acct["expires_at"]); exp > 0 {
			left := int((exp - float64(time.Now().Unix())) / 60)
			if left > 0 {
				fmt.Printf("Access token: valid for %d min (refreshed automatically)\n", left)
			} else {
				fmt.Println("Access token: expired (refreshed automatically)")
			}
		}
	} else {
		fmt.Println("ChatGPT sign-in: none")
	}
	keys := store.APIKeys()
	names := make([]string, 0, len(keys))
	for k := range keys {
		names = append(names, k)
	}
	sort.Strings(names)
	for _, k := range names {
		fmt.Printf("API key: %s (saved)\n", k)
	}
	for _, env := range session.APIKeysInEnv() {
		fmt.Printf("API key: %s (from the environment)\n", env)
	}
	settings := session.LoadSettings()
	if p := settings["provider"]; p != nil {
		fmt.Printf("Default provider: %s\n", p)
	}
	if m := settings["model"]; m != nil {
		fmt.Printf("Default model: %s\n", m)
	}
	if len(keys) == 0 && !store.HasLogin() && len(session.APIKeysInEnv()) == 0 {
		fmt.Println("\nNot signed in. Run `gohan login` (ChatGPT), or `gohan login openai|anthropic` (API key).")
	}
	return 0
}

// ---- models -------------------------------------------------------------------------------------------------------- //

func newModelsCmd() *cobra.Command {
	var provider, catalogURL string
	var sync bool
	cmd := &cobra.Command{
		Use:   "models",
		Short: "list available models (and optionally sync catalog)",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			if rc := runModels(provider, sync, catalogURL); rc != 0 {
				return &exitError{code: rc}
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&provider, "provider", "", "provider name")
	cmd.Flags().BoolVar(&sync, "sync", false, "refresh models and sync models.dev catalog")
	cmd.Flags().StringVar(&catalogURL, "catalog-url", "", "override catalog JSON URL")
	return cmd
}

func runModels(provider string, sync bool, catalogURL string) int {
	if provider == "" {
		provider = fmt.Sprint(orStr(session.LoadSettings()["provider"], "openai-responses"))
	}
	name := provider
	p := runtime.GetProvider(&name)
	cache := session.ModelsCache()
	models := map[string]map[string]any{}
	if m := asMapAny(cache["models"]); m != nil {
		models = m
	}
	if sync || len(models) == 0 {
		key := runtime.APIKey(p.APIKeyEnv())
		if key == "" && name == "openai-responses" && auth.NewStore("").HasLogin() {
			if tok, err := auth.NewStore("").AccessToken(false, 60*time.Second); err == nil {
				key = tok
			}
		}
		if key == "" {
			fmt.Fprintln(os.Stderr, "No key to list models with; run `gohan login`.")
			return 2
		}
		base := p.DefaultAPIBase()
		if s := session.LoadSettings(); s["api_base"] != nil {
			base = fmt.Sprint(s["api_base"])
		}
		if _, err := session.RefreshModels(key, base, provider, 60*time.Second); err != nil {
			fmt.Fprintln(os.Stderr, "could not list models:", err)
			return 1
		}
		if n, err := session.SyncCatalog(catalogURL, 30*time.Second); err == nil {
			fmt.Fprintf(os.Stderr, "Catalog synced (%d entries updated).\n", n)
		}
		cache = session.ModelsCache()
		models = asMapAny(cache["models"])
	}
	names := make([]string, 0, len(models))
	for k := range models {
		names = append(names, k)
	}
	sort.Strings(names)
	fmt.Printf("Models (cached, %s):\n", filepath.Join(auth.Home(), "models.json"))
	for _, n := range names {
		m := models[n]
		line := "  " + n
		if dn := fmt.Sprint(m["display_name"]); dn != "" && dn != "<nil>" {
			line += "  (" + dn + ")"
		}
		if cw := m["context_window"]; cw != nil {
			line += fmt.Sprintf("  [%v ctx]", cw)
		}
		fmt.Println(line)
	}
	return 0
}

func asMapAny(v any) map[string]map[string]any {
	m, ok := v.(map[string]any)
	if !ok {
		return nil
	}
	out := map[string]map[string]any{}
	for k, x := range m {
		if mm, ok := x.(map[string]any); ok {
			out[k] = mm
		}
	}
	return out
}

func orStr(a, b any) any {
	if a != nil && a != "" {
		return a
	}
	return b
}

// ---- check --------------------------------------------------------------------------------------------------------- //

func newCheckCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "check",
		Short: "live check that sign-in and credentials work",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			if rc := runCheck(); rc != 0 {
				return &exitError{code: rc}
			}
			return nil
		},
	}
}

func runCheck() int {
	ok := true
	store := auth.NewStore("")
	if store.HasLogin() {
		tok, err := store.AccessToken(true, 60*time.Second)
		if err != nil {
			fmt.Println("✗ ChatGPT sign-in refresh failed:", err)
			ok = false
		} else {
			models, err := auth.ListModels(tok, "https://api.openai.com/v1", 20*time.Second)
			if err != nil {
				fmt.Println("✗ ChatGPT models request failed:", err)
				ok = false
			} else {
				fmt.Printf("✓ ChatGPT sign-in: token refreshed, %d models listed\n", len(models))
			}
		}
	} else {
		fmt.Println("· ChatGPT sign-in: none")
	}
	for _, env := range []string{"OPENAI_API_KEY", "ANTHROPIC_API_KEY"} {
		if runtime.APIKey(env) == "" {
			continue
		}
		fmt.Printf("✓ %s is set\n", env)
	}
	if !ok {
		return 1
	}
	return 0
}

// ---- sessions ------------------------------------------------------------------------------------------------------ //

func newSessionsCmd() *cobra.Command {
	var all bool
	var outFile string
	cmd := &cobra.Command{
		Use:   "sessions [list|export ID|rm ID]",
		Short: "list, export, or remove saved sessions",
		Args:  cobra.MaximumNArgs(2),
		RunE: func(cmd *cobra.Command, args []string) error {
			action := "list"
			id := ""
			if len(args) > 0 {
				switch args[0] {
				case "list", "export", "rm":
					action = args[0]
					if len(args) > 1 {
						id = args[1]
					}
				default:
					return &exitError{code: 2, msg: fmt.Sprintf("unknown sessions action %q", args[0])}
				}
			}
			if rc := runSessions(action, id, outFile, all); rc != 0 {
				return &exitError{code: rc}
			}
			return nil
		},
	}
	cmd.Flags().BoolVar(&all, "all", false, "include sessions from every directory")
	cmd.Flags().StringVarP(&outFile, "output", "o", "", "output file for export")
	return cmd
}

func runSessions(action, id, outFile string, all bool) int {
	switch action {
	case "export":
		d := session.Find(id)
		if d == "" {
			return fail("no single session matches " + id)
		}
		md := session.ExportMarkdown(d, 60)
		if outFile != "" {
			if err := os.WriteFile(outFile, []byte(md), 0o644); err != nil {
				return fail(err.Error())
			}
			fmt.Println(outFile)
		} else {
			fmt.Print(md)
		}
	case "rm":
		d := session.Find(id)
		if d == "" {
			return fail("no single session matches " + id)
		}
		if t := session.Trash(d); t != "" {
			fmt.Println("moved to", t)
		} else {
			return fail("could not move the session to the trash")
		}
	default:
		cwd, _ := os.Getwd()
		list := session.ForCWD(cwd, true)
		if all {
			list = session.AllSessions()
		}
		if len(list) == 0 {
			fmt.Println("No sessions." + map[bool]string{false: " (--all lists every folder's)", true: ""}[all])
			return 0
		}
		for _, s := range list {
			updated := time.Unix(int64(numAny(s["updated"])), 0).Format("2006-01-02 15:04")
			fmt.Printf("%s  %s  %d turns  %s\n", filepath.Base(fmt.Sprint(s["path"])), updated, int(numAny(s["turns"])),
				fmt.Sprint(s["title"]))
		}
	}
	return 0
}

func numAny(v any) float64 {
	switch t := v.(type) {
	case float64:
		return t
	case json.Number:
		f, _ := t.Float64()
		return f
	case int:
		return float64(t)
	}
	return 0
}

// ---- doctor -------------------------------------------------------------------------------------------------------- //

func newDoctorCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "doctor",
		Short: "offline environment self-check (no API calls)",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			if rc := runDoctor(); rc != 0 {
				return &exitError{code: rc}
			}
			return nil
		},
	}
}

func runDoctor() int {
	home := auth.Home()
	fmt.Println("gohan", runtime.Version)
	fmt.Println("home:", home)
	ok := true
	if err := os.MkdirAll(home, 0o700); err != nil {
		fmt.Println("✗ cannot create", home, err)
		ok = false
	} else {
		fmt.Println("✓ home directory writable")
	}
	for _, env := range []string{"OPENAI_API_KEY", "ANTHROPIC_API_KEY"} {
		if os.Getenv(env) != "" {
			fmt.Printf("✓ %s set\n", env)
		}
	}
	if auth.NewStore("").HasLogin() {
		fmt.Println("✓ ChatGPT sign-in saved")
	}
	if _, err := os.Stat(auth.NewStore("").Path()); err == nil {
		if fi, _ := os.Stat(auth.NewStore("").Path()); fi.Mode().Perm()&0o077 != 0 {
			fmt.Println("✗ auth.json is readable by others; run: chmod 600", auth.NewStore("").Path())
			ok = false
		} else {
			fmt.Println("✓ auth.json permissions 0600")
		}
	}
	bashPath, err := exec.LookPath("bash")
	if err != nil {
		fmt.Println("✗ bash not found")
		ok = false
	} else {
		fmt.Println("✓ bash at", bashPath)
	}
	fmt.Println("· no sandbox: the model's commands run with your permissions; use a container for code you do not trust")
	if !ok {
		return 1
	}
	return 0
}

// ---- gc ------------------------------------------------------------------------------------------------------------ //

func newGCCmd() *cobra.Command {
	var days int
	var dry bool
	cmd := &cobra.Command{
		Use:   "gc",
		Short: "reclaim disk space under $GOHAN_HOME",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			if rc := runGC(days, dry); rc != 0 {
				return &exitError{code: rc}
			}
			return nil
		},
	}
	cmd.Flags().IntVar(&days, "days", 30, "remove trash/trace items older than N days")
	cmd.Flags().BoolVar(&dry, "dry-run", false, "show what would be removed without deleting")
	return cmd
}

func runGC(days int, dry bool) int {
	home := auth.Home()
	var freed int64
	var removed []string
	cutoff := time.Now().AddDate(0, 0, -days)
	roots := []string{filepath.Join(home, "trash"), filepath.Join(home, "trace")}
	for _, root := range roots {
		entries, err := os.ReadDir(root)
		if err != nil {
			continue
		}
		for _, e := range entries {
			p := filepath.Join(root, e.Name())
			st, err := os.Stat(p)
			if err != nil || st.ModTime().After(cutoff) {
				continue
			}
			size := dirBytes(p)
			removed = append(removed, fmt.Sprintf("%s (%s)", p, fmtBytes(size)))
			freed += size
			if !dry {
				_ = os.RemoveAll(p)
			}
		}
	}
	for _, r := range removed {
		if dry {
			fmt.Println("would remove", r)
		} else {
			fmt.Println("removed", r)
		}
	}
	verb := "reclaimed"
	if dry {
		verb = "would reclaim"
	}
	fmt.Printf("%s %s\n", verb, fmtBytes(freed))
	return 0
}

func newVersionCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "version",
		Short: "print version and exit",
		Args:  cobra.NoArgs,
		Run: func(cmd *cobra.Command, args []string) {
			fmt.Println("gohan " + runtime.Version + " (FreeHand port)")
		},
	}
}

func dirBytes(path string) int64 {
	var n int64
	_ = filepath.Walk(path, func(p string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() {
			n += info.Size()
		}
		return nil
	})
	return n
}

func fmtBytes(n int64) string {
	switch {
	case n >= 1<<30:
		return fmt.Sprintf("%.1f GB", float64(n)/(1<<30))
	case n >= 1<<20:
		return fmt.Sprintf("%.1f MB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KB", float64(n)/(1<<10))
	}
	return fmt.Sprintf("%d B", n)
}
