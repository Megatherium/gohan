package session

import "os"

// KnownAPIKeyEnvs returns the deduplicated API key environment variable names across built-in services in display order.
func KnownAPIKeyEnvs() []string {
	seen := map[string]bool{}
	var out []string
	for _, name := range KeyServices {
		env := Services[name].APIKeyEnv
		if env != "" && !seen[env] {
			seen[env] = true
			out = append(out, env)
		}
	}
	return out
}

// APIKeysInEnv lists the well-known API key variables that are set in the environment.
func APIKeysInEnv() []string {
	var out []string
	for _, env := range KnownAPIKeyEnvs() {
		if os.Getenv(env) != "" {
			out = append(out, env)
		}
	}
	return out
}
