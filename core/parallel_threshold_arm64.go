// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build arm64

package core

// minBufsPerWorker is the fewest 16 KiB buffers worth assigning to a parallel
// worker. On ARM64 (4-way NEON), single-threaded 64 KiB takes ~30 us, so
// fanning out at 4 buffers (64 KiB = 2 buffers/worker) doubles throughput on
// multi-core hosts while keeping <= 32 KiB zero-alloc serial.
const minBufsPerWorker = 2
