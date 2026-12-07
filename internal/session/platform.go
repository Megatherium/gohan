package session

import (
	"crypto/rand"
	"os"
	"strings"
)

func cryptRead(b []byte) (int, error) { return rand.Read(b) }

// kernelRelease is the OS release Linux reports (like platform.release()).
func kernelRelease() string {
	raw, err := os.ReadFile("/proc/sys/kernel/osrelease")
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(raw))
}
