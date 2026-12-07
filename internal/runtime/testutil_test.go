package runtime

import (
	"encoding/base64"
	"io"
	"os"
	"path/filepath"
	"strings"
)

var base64StdEncoding = base64.StdEncoding

func io_NopCloser(r io.Reader) io.ReadCloser { return io.NopCloser(r) }

func writeFile(p string, b []byte) error { return os.WriteFile(p, b, 0o644) }

func filepath_Glob(p string) ([]string, error) { return filepath.Glob(p) }

func base64Std(b []byte) string { return base64StdEncoding.EncodeToString(b) }

var _ = strings.TrimSpace
