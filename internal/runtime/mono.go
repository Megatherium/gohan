package runtime

import "time"

var monotonicNow = time.Now

func monotonic() float64 { return float64(monotonicNow().UnixNano()) / 1e9 }
