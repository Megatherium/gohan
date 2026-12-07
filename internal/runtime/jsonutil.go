package runtime

// JSON helpers: the transcript is edited by hand and by the model, so it is kept as plain decoded values
// (maps, slices, json.Number) rather than structs. Numbers are decoded with UseNumber so integer values survive a
// read/write round trip unchanged, exactly as Python's json keeps ints.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// ParseJSON decodes bytes keeping numbers as json.Number.
func ParseJSON(data []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	return v, nil
}

// MarshalJSON marshals compactly without HTML escaping (like json.dumps(ensure_ascii=False)).
func MarshalJSON(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

// MarshalIndentJSON marshals with a one-space indent, matching the transcript files' layout.
func MarshalIndentJSON(v any) ([]byte, error) {
	raw, err := MarshalJSON(v)
	if err != nil {
		return nil, err
	}
	var out bytes.Buffer
	if err := json.Indent(&out, raw, "", " "); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}

// WriteJSON writes data as pretty JSON atomically (tmp file + rename); returns the bytes written.
func WriteJSON(path string, data any) ([]byte, error) {
	raw, err := MarshalIndentJSON(data)
	if err != nil {
		return nil, err
	}
	raw = append(raw, '\n')
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return nil, err
	}
	if err := os.Rename(tmp, path); err != nil {
		return nil, err
	}
	return raw, nil
}

// ReadJSONFile reads a JSON file, or returns def when it does not exist.
func ReadJSONFile(path string, def any) any {
	raw, err := os.ReadFile(path)
	if err != nil {
		return def
	}
	v, err := ParseJSON(raw)
	if err != nil {
		return def
	}
	return v
}

// ---- accessors over decoded JSON (map[string]any with json.Number values) ----------------------------------------- //

func asMap(v any) map[string]any {
	if m, ok := v.(map[string]any); ok {
		return m
	}
	return nil
}

func anySlice(v any) []any {
	switch s := v.(type) {
	case []any:
		return s
	case []map[string]any:
		return mapsToAny(s)
	}
	return nil
}

func str(v any) string {
	switch t := v.(type) {
	case nil:
		return ""
	case string:
		return t
	case json.Number:
		return t.String()
	case bool:
		if t {
			return "True"
		}
		return "False"
	case float64:
		return strconv.FormatFloat(t, 'g', -1, 64)
	case int:
		return strconv.Itoa(t)
	case int64:
		return strconv.FormatInt(t, 10)
	default:
		return ""
	}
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
	case float64:
		return t != 0
	case int, int64:
		return num(t) != 0
	default:
		return true
	}
}

func num(v any) float64 {
	switch t := v.(type) {
	case nil:
		return 0
	case json.Number:
		f, _ := t.Float64()
		return f
	case float64:
		return t
	case int:
		return float64(t)
	case int64:
		return float64(t)
	case string:
		f, _ := strconv.ParseFloat(strings.TrimSpace(t), 64)
		return f
	case bool:
		if t {
			return 1
		}
		return 0
	default:
		return 0
	}
}

func integer(v any) int {
	f := num(v)
	return int(f)
}

// get fetches a key from a map (nil map tolerated).
func get(m map[string]any, key string) any {
	if m == nil {
		return nil
	}
	return m[key]
}

func getStr(m map[string]any, key string) string { return str(get(m, key)) }

func has(m map[string]any, key string) bool {
	if m == nil {
		return false
	}
	_, ok := m[key]
	return ok
}

// set stores a value under key, creating the map when needed.
func set(m map[string]any, key string, value any) {
	if m == nil {
		return
	}
	m[key] = value
}

func mapKeys(m map[string]any) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	return out
}

func copyMap(m map[string]any) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}

func copyList[T any](s []T) []T {
	out := make([]T, len(s))
	copy(out, s)
	return out
}

// jsonMapList converts []map[string]any to []any for marshaling.
func mapsToAny(items []map[string]any) []any {
	out := make([]any, len(items))
	for i, it := range items {
		out[i] = it
	}
	return out
}

func mapsFromAny(v any) []map[string]any {
	if s, ok := v.([]map[string]any); ok {
		return s
	}
	var out []map[string]any
	for _, x := range anySlice(v) {
		if m := asMap(x); m != nil {
			out = append(out, m)
		}
	}
	return out
}

// joinJSON marshals compactly for sizes and fingerprints.
func joinJSON(v any) string {
	raw, err := MarshalJSON(v)
	if err != nil {
		return ""
	}
	return string(raw)
}

func toString(v any) string {
	switch t := v.(type) {
	case string:
		return t
	case nil:
		return ""
	default:
		return joinJSON(v)
	}
}

func hex32() string { // a random hex id, like uuid4().hex
	b := make([]byte, 16)
	if _, err := randRead(b); err != nil {
		return fmt.Sprintf("%016x%016x", timeNow().UnixNano(), timeNow().UnixNano())
	}
	return fmt.Sprintf("%x", b)
}

// UUIDForm renders a 32-hex session id in the dashed UUID form the session_id header uses.
func UUIDForm(hexID string) string {
	if len(hexID) != 32 {
		return hexID
	}
	return hexID[0:8] + "-" + hexID[8:12] + "-" + hexID[12:16] + "-" + hexID[16:20] + "-" + hexID[20:32]
}

// sha256Hex hashes bytes.
func sha256Hex(data []byte) string {
	return fmt.Sprintf("%x", sha256Sum(data))
}

// filePath joins path elements.
func filePath(parts ...string) string { return filepath.Join(parts...) }
