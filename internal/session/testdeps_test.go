package session

import (
	"net/http"
	"net/http/httptest"
)

func httptestNew(h http.HandlerFunc) *httptest.Server { return httptest.NewServer(h) }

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
