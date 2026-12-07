package runtime

import (
	"crypto/rand"
	"crypto/sha256"
	"strconv"
	"time"

	"github.com/dustin/go-humanize"
)

// Injectable seams (tests substitute them) for time and randomness.
var (
	randRead = rand.Read
	timeNow  = time.Now
)

func sha256Sum(b []byte) []byte {
	sum := sha256.Sum256(b)
	return sum[:]
}

// comma formats an integer with thousands separators, like Python's f"{n:,}".
func comma(n int) string {
	return humanize.Comma(int64(n))
}

func fmt2(f float64) string { return strconv.FormatFloat(f, 'f', 2, 64) }

func fmt1(f float64) string { return strconv.FormatFloat(f, 'f', 1, 64) }

func fmtG(f float64) string { return strconv.FormatFloat(f, 'g', -1, 64) }
