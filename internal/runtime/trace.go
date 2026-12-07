package runtime

import (
	"os"
	"path/filepath"
	"sync"
)

// Trace is a lossless record of what the model was sent and what came back, kept for every call. It lives outside
// every directory the model reads or edits (TraceDir): it holds the context the model removed, so the model must
// not be able to look it up there. One file, requests.jsonl, with one record per line:
//
//	{"n": 7, "kind": "request", "ts": ..., "turn": 5, "key": "input", "body": {the whole request}}
//	{"n": 7, "kind": "response", "ts": ..., "ok": true, "latency_s": ..., "status": ..., "usage": {...}, "output": [...]}
//	{"n": 8, "kind": "response", "ts": ..., "ok": false, "status": 429, "error": "<the whole error body>"}
//	{"kind": "edit", "ts": ..., "turn": 9, "when": "mid-turn", "removed": [...], "added": [...], "after": [...]}
//	{"n": 7, "kind": "summary", "ts": ..., "text": "..."}
//
// Nothing here is shown to the model; the record only grows (resumed sessions continue it).
type Trace struct {
	dir string
	mu  sync.Mutex
	n   int
}

// TraceDir is where the trace of a run rooted at root goes: beside it, never inside. A gohan session
// ($GOHAN_HOME/sessions/<id>) uses $GOHAN_HOME/trace/<id>; anything else a hidden sibling, .<name>.trace.
func TraceDir(root string) string {
	root = filepath.Clean(root)
	if filepath.Base(filepath.Dir(root)) == "sessions" {
		return filepath.Join(filepath.Dir(filepath.Dir(root)), "trace", filepath.Base(root))
	}
	return filepath.Join(filepath.Dir(root), "."+filepath.Base(root)+".trace")
}

// NewTrace opens (and resumes) the trace for a session directory.
func NewTrace(dir string) *Trace {
	_ = os.MkdirAll(dir, 0o700)
	t := &Trace{dir: dir}
	// resume numbering
	if f, err := os.Open(filepath.Join(dir, "requests.jsonl")); err == nil {
		defer func() { _ = f.Close() }()
		buf := make([]byte, 64<<10)
		var last []byte
		for {
			n, err := f.Read(buf)
			last = append(last, buf[:n]...)
			if err != nil {
				break
			}
		}
		for _, line := range splitLines(last) {
			if v, err := ParseJSON(line); err == nil {
				if m := asMap(v); m != nil {
					if n := integer(m["n"]); n > t.n {
						t.n = n
					}
				}
			}
		}
	}
	return t
}

func splitLines(b []byte) [][]byte {
	var out [][]byte
	start := 0
	for i, c := range b {
		if c == '\n' {
			if i > start {
				out = append(out, b[start:i])
			}
			start = i + 1
		}
	}
	if start < len(b) {
		out = append(out, b[start:])
	}
	return out
}

func (t *Trace) write(rec map[string]any) {
	t.mu.Lock()
	defer t.mu.Unlock()
	rec["ts"] = round3(timeNow())
	raw, err := MarshalJSON(rec)
	if err != nil {
		return
	}
	f, err := os.OpenFile(filepath.Join(t.dir, "requests.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return
	}
	defer func() { _ = f.Close() }()
	_, _ = f.Write(append(raw, '\n'))
}

// Request records a request as it is about to go out; returns its trace number.
func (t *Trace) Request(body map[string]any, key string, turn int, cachePoints []int) int {
	t.mu.Lock()
	t.n++
	n := t.n
	t.mu.Unlock()
	rec := map[string]any{"n": n, "kind": "request", "turn": turn, "key": key, "body": body}
	if len(cachePoints) > 0 {
		rec["cache_points"] = cachePoints
	}
	t.write(rec)
	return n
}

// Response records the outcome of request n.
func (t *Trace) Response(n int, ok bool, fields map[string]any) {
	rec := map[string]any{"n": n, "kind": "response", "ok": ok}
	for k, v := range fields {
		rec[k] = v
	}
	t.write(rec)
}

// Edit records a context edit: what it removed, what it added, and the list after it.
func (t *Trace) Edit(turn int, when string, removed, added []map[string]any) {
	t.write(map[string]any{"kind": "edit", "turn": turn, "when": when,
		"removed": mapsToAny(removed), "added": mapsToAny(added),
		"after": mapsToAny(append(append([]map[string]any{}, added...), removed[:0]...))})
}

// Note records a note about a request, such as a streamed reasoning summary or a refusal.
func (t *Trace) Note(n int, kind string, fields map[string]any) {
	rec := map[string]any{"n": n, "kind": kind}
	for k, v := range fields {
		rec[k] = v
	}
	t.write(rec)
}
