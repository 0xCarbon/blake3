// SPDX-License-Identifier: Apache-2.0 OR MIT

// Package parallel contains internal concurrency and cache-line padding
// helpers shared across github.com/0xCarbon/blake3 packages.
//
// Purely internal runtime plumbing lives here rather than in the exported
// core package so external callers depend only on algorithmic BLAKE3/Bao
// primitives.
package parallel

import (
	"math"
	"runtime"
)

// PaddedCV wraps an 8-word chaining value padded to a 64-byte cache line
// to prevent false sharing across parallel workers.
type PaddedCV struct {
	CV [8]uint32
	_  [8]uint32
}

// ResolveWorkers returns the effective concurrency limit for maxThreads
// (<= 0 defaults to runtime.GOMAXPROCS(0); values above GOMAXPROCS are clamped).
func ResolveWorkers(maxThreads int) int {
	procs := runtime.GOMAXPROCS(0)
	if maxThreads <= 0 || maxThreads > procs {
		return procs
	}
	return maxThreads
}

// ClampMaxThreads clamps a caller-supplied thread cap to the non-negative
// int32 range stored on Hasher and OutputReader (<= 0 means default).
func ClampMaxThreads(n int) int32 {
	if n <= 0 {
		return 0
	}
	if n > math.MaxInt32 {
		return math.MaxInt32
	}
	return int32(n)
}
