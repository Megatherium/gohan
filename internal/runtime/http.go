package runtime

import (
	"errors"
	"io"
	"net/http"
	"net/url"
	"time"
)

func newHTTPRequest(method, u string, body io.Reader) (*http.Request, error) {
	return http.NewRequest(method, u, body)
}

// unwrapURLError strips url.Error so error classification sees the transport error itself.
func unwrapURLError(err error) error {
	var ue *url.Error
	if errors.As(err, &ue) {
		return ue
	}
	return err
}

// responseTimeout: how long a single HTTP request may take in total (idle stream timeout is enforced by the reader).
func responseTimeout(a *Agent) (d time.Duration) {
	ms := num(a.Cfg["stream_idle_timeout_ms"])
	if ms <= 0 {
		ms = 300000
	}
	return time.Duration(ms * float64(time.Millisecond))
}

func (a *Agent) setResponseStarted(v bool) { a.responseStarted = v }
