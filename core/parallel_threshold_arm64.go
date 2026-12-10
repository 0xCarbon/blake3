// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build arm64

package core

// minBufsPerWorker is the fewest 16 KiB buffers worth assigning to a parallel
// worker once an input crosses minParallelBufs (128 KiB). On multi-core ARM64
// (4-way NEON), splitting >= 128 KiB inputs into 32 KiB (2-buffer) tasks
// improves load balance across heterogeneous cores (+46% at 1 MiB on 20-core
// GB10) while <= 64 KiB stays serial with 0 allocs/op.
const minBufsPerWorker = 2
