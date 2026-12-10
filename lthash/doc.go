// SPDX-License-Identifier: Apache-2.0 OR MIT

// Package lthash implements homomorphic multiset hashing (LtHash16 and
// LtHash32) built on BLAKE3 extendable output (XOF) and accelerated with
// Go 1.27's standard simd/archsimd package.
//
// An LtHash represents a cryptographic multiset (or signed Z-set) as a
// fixed-size 2048-byte vector of little-endian modular lanes:
//
//   - [Hash16] maintains 1024 uint16 lanes modulo 2¹⁶ (LtHash16).
//   - [Hash32] maintains 512 uint32 lanes modulo 2³² (LtHash32).
//
// Each item is expanded via BLAKE3-XOF into 2048 pseudorandom bytes and added
// or subtracted lane-wise into the accumulator. Because lane addition is
// commutative, associative, and invertible, elements can be inserted, removed,
// weighted, and merged across replicas in any order in O(1) time per delta
// without re-hashing the underlying collection.
//
// # Domain Separation and Secret-Free Serialization
//
// Constructors separate independent applications and variants:
//
//   - Context-derived hashers ([New16], [New32]) derive their item expansion
//     domain using BLAKE3's key-derivation mode with the caller's context
//     string, and derive a separate variant-tagged checksum domain so empty or
//     non-empty [Hash16] and [Hash32] digests never collide with one another or
//     with item hashes.
//   - Keyed hashers ([NewKeyed16], [NewKeyed32]) expand items using BLAKE3
//     keyed mode under the caller's 32-byte secret key and compute [Hash16.Checksum]
//     / [Hash32.Checksum] under a variant-specific subkey derived from that key.
//
// For streaming or multi-part items, [Hash16.NewItemHasher] and
// [Hash32.NewItemHasher] return a [*github.com/0xCarbon/blake3.Hasher]
// pre-configured with the accumulator's exact item domain so
// AddHash / RemoveHash / AddHashWeighted produce bit-identical results to
// single-shot Add / Remove / AddWeighted.
//
// # Parallel Bulk Ingestion
//
// [Hash16.AddBatch], [Hash16.RemoveBatch], [Hash16.AddWeightedBatch] (and the
// matching [Hash32] methods using [WeightedItem]) ingest slices of items with
// bit-identical results to serial single-item calls in any order. Small batches
// execute serially directly into the accumulator with zero allocations; large
// batches shard across worker goroutines with per-worker local accumulators and
// a single SIMD reduction. Call [Hash16.SetMaxThreads] or [Hash32.SetMaxThreads]
// to cap concurrency (1 forces strictly serial zero-allocation execution).
//
// Both [Hash16] and [Hash32] implement [encoding.BinaryMarshaler],
// [encoding.BinaryUnmarshaler], and [encoding.BinaryAppender] using a fixed
// 2056-byte little-endian wire format that carries only the versioned header,
// variant tag, and 2048-byte accumulator state. Secret keys and domain contexts
// are never serialized; receivers must be constructed with the matching
// constructor before calling UnmarshalBinary.
//
// # Pure Go and SIMD
//
// Package lthash uses pure Go with zero external dependencies, zero unsafe
// code, and zero assembly. When built with GOEXPERIMENT=simd, vector
// accumulation uses simd/archsimd (AVX-512, AVX2, and AVX on amd64; NEON on
// arm64; SIMD128 on wasm). Without GOEXPERIMENT=simd (or on other
// architectures), portable little-endian scalar kernels are used. Both
// profiles produce bit-identical state and checksums on every architecture,
// including big-endian targets.
package lthash

import "encoding"

var (
	_ encoding.BinaryMarshaler   = (*Hash16)(nil)
	_ encoding.BinaryUnmarshaler = (*Hash16)(nil)
	_ encoding.BinaryAppender    = (*Hash16)(nil)
	_ encoding.BinaryMarshaler   = (*Hash32)(nil)
	_ encoding.BinaryUnmarshaler = (*Hash32)(nil)
	_ encoding.BinaryAppender    = (*Hash32)(nil)
)
