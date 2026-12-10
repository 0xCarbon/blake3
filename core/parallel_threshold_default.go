// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build !arm64

package core

// minBufsPerWorker is the fewest 16 KiB buffers worth assigning to a parallel
// worker (64 KiB = 4 buffers per worker matches physical core counts on 1 MiB
// inputs and avoids goroutine overhead on <= 64 KiB inputs on amd64).
const minBufsPerWorker = 4
