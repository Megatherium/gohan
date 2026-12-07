// Package runtime: the environment bash commands get (shell_environment_policy).
//
// gohan does not sandbox commands, so this is not a security boundary; it keeps API keys and tokens out of commands
// for people who ask for that, so the model does not see them in a command's output by accident.
package runtime

import (
	"os"
	"sort"
	"strings"

	"github.com/gobwas/glob"
)

var coreEnv = map[string]bool{"HOME": true, "LANG": true, "LC_ALL": true, "LC_CTYPE": true, "LOGNAME": true,
	"PATH": true, "SHELL": true, "TERM": true, "TMPDIR": true, "USER": true, "TZ": true,
	"GOHAN_HOME": true, "GOHAN_SESSION": true}

var defaultEnvExcludes = []string{"*KEY*", "*SECRET*", "*TOKEN*"}

// FilterEnv filters a subprocess environment according to policy. Defaults to inherit=all with
// ignore_default_excludes=true, so user workflows keep working out of the box; ignore_default_excludes=false drops
// variables matching *KEY*, *SECRET*, *TOKEN* (case-insensitive).
func FilterEnv(env map[string]string, policy map[string]any) map[string]string {
	if len(policy) == 0 {
		return copyEnv(env)
	}
	inherit := strings.ToLower(str(policy["inherit"]))
	if inherit == "" {
		inherit = "all"
	}
	var out map[string]string
	switch inherit {
	case "none":
		out = map[string]string{}
	case "core":
		out = map[string]string{}
		for k, v := range env {
			if coreEnv[k] {
				out[k] = v
			}
		}
	default:
		out = copyEnv(env)
	}
	excludes := []string{}
	if isExactlyFalse(policy["ignore_default_excludes"]) {
		excludes = append(excludes, defaultEnvExcludes...)
	}
	for _, p := range anySlice(policy["exclude"]) {
		if s, ok := p.(string); ok {
			excludes = append(excludes, s)
		}
	}
	if len(excludes) > 0 {
		pats := make([]string, len(excludes))
		for i, p := range excludes {
			pats[i] = strings.ToUpper(p)
		}
		for k := range out {
			if matchAnyPattern(strings.ToUpper(k), pats) {
				delete(out, k)
			}
		}
	}
	only := []string{}
	for _, p := range anySlice(policy["include_only"]) {
		if s, ok := p.(string); ok {
			only = append(only, strings.ToUpper(s))
		}
	}
	if len(only) > 0 {
		for k := range out {
			if !matchAnyPattern(strings.ToUpper(k), only) {
				delete(out, k)
			}
		}
	}
	if sets, ok := policy["set"].(map[string]any); ok {
		names := make([]string, 0, len(sets))
		for k := range sets {
			names = append(names, k)
		}
		sort.Strings(names)
		for _, k := range names {
			if v := sets[k]; v != nil {
				out[k] = str(v)
			}
		}
	}
	return out
}

// EnvMap turns the process environment into a map.
func EnvMap() map[string]string {
	out := map[string]string{}
	for _, kv := range os.Environ() {
		if i := strings.IndexByte(kv, '='); i > 0 {
			out[kv[:i]] = kv[i+1:]
		}
	}
	return out
}

func copyEnv(env map[string]string) map[string]string {
	out := make(map[string]string, len(env))
	for k, v := range env {
		out[k] = v
	}
	return out
}

func isExactlyFalse(v any) bool {
	b, ok := v.(bool)
	return ok && !b
}

func matchAnyPattern(name string, patterns []string) bool {
	for _, p := range patterns {
		if fnmatch(p, name) {
			return true
		}
	}
	return false
}

// fnmatch matches shell-style glob patterns (*, ?, [a-z]) against upper-cased env var names.
func fnmatch(pattern, name string) bool {
	g, err := glob.Compile(pattern)
	if err != nil {
		return false
	}
	return g.Match(name)
}
