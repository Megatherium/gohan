package runtime

import (
	"strings"
)

// USD per token, the prices the model sees in its status line; unknown models show no cost rather than a wrong one.
// Official standard rates (developers.openai.com/api/docs/pricing, read 2026-10-11): input, cached input, cache
// write, output. A request with more than longContextAbove input tokens is billed entirely at its "long" rates.
// Prices change: pricing_per_token in a session's config.json overrides this table.
const longContextAbove = 272_000

func perMillion(in, cached, write, out float64) map[string]any {
	return map[string]any{"input": in / 1e6, "cached_input": cached / 1e6, "cache_write": write / 1e6, "output": out / 1e6}
}

func withLong(base map[string]any, long map[string]any, above int) map[string]any {
	for k, v := range long {
		base[k] = v
	}
	if above != 0 {
		base["long_above"] = above
	}
	return base
}

// Pricing is the built-in price table (USD per token).
var Pricing = map[string]map[string]any{
	"gpt-6.2-astra":         withLong(perMillion(8, 0.40, 10, 40), perMillion(16, 0.80, 20, 60), 0),
	"gpt-6.2-sol":           withLong(perMillion(2, 0.10, 2.50, 10), perMillion(4, 0.20, 5, 15), 0),
	"gpt-6.1-sol":           withLong(perMillion(2, 0.10, 2.50, 10), perMillion(4, 0.20, 5, 15), 0),
	"gpt-6.1-terra":         withLong(perMillion(1, 0.05, 1.25, 5), perMillion(2, 0.10, 2.50, 7.50), 0),
	"gpt-6-astra":           withLong(perMillion(10, 1, 12.50, 50), perMillion(20, 2, 25, 75), 0),
	"gpt-6-sol":             withLong(perMillion(2, 0.20, 2.50, 10), perMillion(4, 0.40, 5, 15), 0),
	"gpt-6-luna":            withLong(perMillion(0.10, 0.01, 0.125, 0.50), perMillion(0.20, 0.02, 0.25, 0.75), 0),
	"gpt-5.6-sol":           withLong(perMillion(4, 0.40, 5, 20), perMillion(8, 0.80, 10, 30), 0), // promotional price
	"gpt-5.6-terra":         withLong(perMillion(2, 0.20, 2.50, 12), perMillion(4, 0.40, 5, 18), 0),
	"gpt-5.6-luna":          withLong(perMillion(0.20, 0.02, 0.25, 1.20), perMillion(0.40, 0.04, 0.50, 1.80), 0),
	"claude-fable-5-2":      perMillion(8, 0.20, 10, 40),
	"claude-fable-5-1":      perMillion(10, 0.25, 12.50, 50),
	"claude-fable-5":        perMillion(10, 1, 12.50, 50),
	"claude-opus-5-5":       perMillion(4, 0.20, 5, 20),
	"claude-opus-5":         perMillion(5, 0.50, 6.25, 25),
	"claude-opus-4-8":       perMillion(5, 0.50, 6.25, 25),
	"claude-opus-4-7":       perMillion(5, 0.50, 6.25, 25),
	"claude-opus-4-6":       perMillion(5, 0.50, 6.25, 25),
	"claude-sonnet-4-6":     perMillion(3, 0.30, 3.75, 15),
	"claude-sonnet-5-5":     perMillion(2, 0.20, 2.50, 10),
	"claude-sonnet-5":       perMillion(2, 0.20, 2.50, 10),
	"claude-haiku-5-5":      withLong(perMillion(0.10, 0.01, 0.125, 0.50), perMillion(0.50, 0.05, 0.625, 2.50), 100_000),
	"claude-haiku-4-5":      perMillion(1, 0.10, 1.25, 5),
	"claude-sonnet-4-5":     perMillion(3, 0.30, 3.75, 15),
	"claude-opus-4-5":       perMillion(5, 0.50, 6.25, 25),
	"gemini-4-neon":         perMillion(3.00, 0.15, 3.00, 15.00),
	"gemini-4-hydrogen":     perMillion(1.50, 0.075, 1.50, 7.50),
	"gemini-4-carbon":       perMillion(2.00, 0.10, 2.00, 10.00),
	"gemini-4-argon":        perMillion(2.00, 0.10, 2.00, 10.00),
	"gemini-2.5-pro":        withLong(perMillion(1.25, 0.125, 1.25, 10), perMillion(2.50, 0.25, 2.50, 15), 200_000),
	"gemini-2.5-flash":      perMillion(0.30, 0.03, 0.30, 2.50),
	"gemini-2.5-flash-lite": perMillion(0.10, 0.01, 0.10, 0.40),
	"deepseek-v4-pro":       perMillion(0.66, 0.022, 0.66, 1.98),
	"deepseek-v4.1-flash":   perMillion(0.15, 0.003, 0.15, 0.60),
	"deepseek-v4-flash":     perMillion(0.15, 0.003, 0.15, 0.60),
	"deepseek-chat":         perMillion(0.28, 0.028, 0.28, 0.42),
	"deepseek-reasoner":     perMillion(0.28, 0.028, 0.28, 0.42),
	"kimi-k3.1-pro":         perMillion(2.00, 0.20, 2.00, 10.00),
	"kimi-k3":               perMillion(2.00, 0.20, 3.00, 10.00),
	"kimi-k2.7-code":        perMillion(0.60, 0.10, 0.60, 3.50),
	"kimi-k2.6":             perMillion(0.60, 0.10, 0.60, 3.00),
	"qwen3.8-max":           perMillion(2.00, 0.25, 2.50, 6.00),
	"qwen3.8-flash":         perMillion(0.15, 0.016, 0.20, 0.47),
	"glm-5.3":               perMillion(1.40, 0.26, 1.40, 4.40),
	"glm-5":                 perMillion(1.00, 0.20, 1.00, 3.20),
	"glm-4.7":               perMillion(0.60, 0.11, 0.60, 2.20),
	"minimax-m3":            withLong(perMillion(0.30, 0.06, 0.30, 1.20), perMillion(0.60, 0.12, 0.60, 2.40), 512_000),
	"minimax-m3.1-flash":    perMillion(0.15, 0.015, 0.15, 0.60),
	"mistral-large-4":       perMillion(0.70, 0.07, 0.70, 2.10),
	"gpt-oss-120b":          perMillion(0.15, 0.075, 0.15, 0.60),
	"grok-4.7":              withLong(perMillion(2.00, 0.50, 2.00, 6.00), perMillion(4.00, 1.00, 4.00, 12.00), 200_000),
	"grok-4":                perMillion(3.00, 0.75, 3.00, 15.00),
}

// CachedPricing is per-token pricing from models.json (populated by `gohan models --sync`), when not built in.
func CachedPricing(model string) map[string]any {
	data := asMap(ReadJSONFile(modelsJSONPath(), nil))
	if data == nil {
		return nil
	}
	models := asMap(data["models"])
	if models == nil {
		return nil
	}
	bm := BaseModel(model)
	for _, key := range []string{model, bm, strings.ToLower(bm)} {
		if entry := asMap(models[key]); entry != nil {
			if p := asMap(entry["pricing"]); p != nil {
				return p
			}
		}
	}
	return nil
}

// BaseModel is the model's own name without a gateway or provider prefix, for the built-in tables:
// gw-gpt-6-astra -> gpt-6-astra, deepseek/deepseek-reasoner -> deepseek-reasoner.
func BaseModel(model any) string {
	name := strings.SplitN(str(model), "@", 2)[0]
	if i := strings.LastIndex(name, "/"); i >= 0 {
		name = name[i+1:]
	}
	if i := strings.Index(name, ":"); i >= 0 {
		name = name[:i]
	}
	low := strings.ToLower(name)
	if _, ok := Pricing[low]; ok {
		return low
	}
	for _, fam := range []string{"claude-", "gemini-", "deepseek-", "kimi-", "qwen", "glm-", "minimax-", "grok-"} {
		if i := strings.Index(low, fam); i >= 0 {
			return low[i:]
		}
	}
	best, bestLen := low, 0
	for k := range Pricing {
		if strings.HasSuffix(low, "-"+k) && len(k) > bestLen {
			best, bestLen = k, len(k)
		}
	}
	return best
}

func modelsJSONPath() string {
	return filePath(HomeDir(), "models.json")
}

// HomeDir is $GOHAN_HOME (default ~/.gohan); the runtime keeps its models cache there.
func HomeDir() string { return homeDir() }
