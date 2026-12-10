// SPDX-License-Identifier: Apache-2.0 OR MIT

// Package blake3 implements the BLAKE3 cryptographic hash function in pure Go
// with no dependencies outside the Go standard library.
//
// All four BLAKE3 modes are supported:
//
//   - Regular hashing via [Sum256], [Sum256Into], [Sum256String], [Sum512], and
//     [New](size, nil).
//   - Keyed hashing (MAC) via [KeyedSum256], [KeyedSum512], and [New](size, key)
//     with a 32-byte key.
//   - Key derivation via [DeriveKey](subKey, ctx, srcKey).
//   - Extendable output (XOF) via [Hasher.XOF] and zero-allocation
//     [Hasher.InitXOF], producing a seekable [*OutputReader] of up to
//     2⁶⁴ − 1 bytes.
//
// [Hasher] implements [hash.Hash], [hash.Cloner], [encoding.BinaryMarshaler],
// [encoding.BinaryUnmarshaler], [encoding.BinaryAppender], [io.StringWriter],
// and [io.ReaderFrom] (reading in pooled 256 KiB batches so [io.Copy] engages
// multi-core SIMD hashing).
//
// For BLAKE3 verified streaming (combined and outboard Merkle trees, zero-alloc
// append encoders/verifiers, slice extraction, and chunk verification), see
// subpackage [github.com/0xCarbon/blake3/bao]. For homomorphic multiset hashing
// (LtHash16/LtHash32), see [github.com/0xCarbon/blake3/lthash]. For low-level
// tree and compression primitives, see [github.com/0xCarbon/blake3/core].
//
// # Pure Go and SIMD
//
// The module requires Go 1.27.1 or newer and compiles with CGO_ENABLED=0,
// zero unsafe code, and zero hand-written assembly. Building with
// GOEXPERIMENT=simd enables hardware-accelerated pure-Go kernels via the
// standard simd/archsimd package (AVX-512, AVX2, and AVX on amd64; NEON on
// arm64; SIMD128 on wasm). Building without GOEXPERIMENT=simd uses portable
// scalar kernels. Both profiles produce bit-identical outputs on every
// platform.
//
// # Parallelism
//
// Single-shot helpers ([Sum256], [Sum512], [KeyedSum256], [KeyedSum512]),
// large streaming writes to [Hasher.Write] / [Hasher.ReadFrom], and large reads
// from [OutputReader.Read] automatically fan out across available CPU cores for
// inputs or outputs of 128 KiB and above, while smaller inputs run serially
// with zero heap allocations. Callers can cap or disable fan-out per operation
// with [Sum256Threads], [Sum512Threads], [Hasher.SetMaxThreads], and
// [OutputReader.SetMaxThreads] (pass 1 for strictly serial zero-allocation
// execution).
package blake3

import (
	"encoding"
	"hash"
	"io"
)

var (
	_ hash.Hash                  = (*Hasher)(nil)
	_ hash.Cloner                = (*Hasher)(nil)
	_ encoding.BinaryMarshaler   = (*Hasher)(nil)
	_ encoding.BinaryUnmarshaler = (*Hasher)(nil)
	_ encoding.BinaryAppender    = (*Hasher)(nil)
	_ io.StringWriter            = (*Hasher)(nil)
	_ io.ReaderFrom              = (*Hasher)(nil)
	_ io.ReadSeeker              = (*OutputReader)(nil)
)
