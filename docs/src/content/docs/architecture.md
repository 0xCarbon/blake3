---
title: Architecture
description: Package layering (exported core/ vs. private internal/), simd/archsimd confinement, parallelism, and isolated documentation boundaries.
---

## Package Layering (`core/` vs. `internal/`)

`github.com/0xCarbon/blake3` is one Go module with zero external runtime dependencies and a mechanically enforced acyclic package graph (`tools/checkdeps`):

```text
         internal/parallel  (stdlib only: ResolveWorkers, ClampMaxThreads, PaddedCV)
             /    |    \
            /     |     \
          core    |      \     (stdlib + simd/archsimd in core/*_simd.go)
         / | \    |       \
        /  |  \   |        \
   blake3  |   bao          \
      ^    |                 (all packages stay pure Go, 0 external deps)
      |    +--> lthash       (stdlib + simd/archsimd in lthash/*_simd.go)
      +---------+
```

| Package | Visibility | Role | Permitted In-Module Imports |
| --- | --- | --- | --- |
| `github.com/0xCarbon/blake3` | Exported | High-level hashing, MAC, `KeyDeriver`, `Hasher`, seekable `OutputReader` | `core/*`, `internal/*` |
| `github.com/0xCarbon/blake3/bao` | Exported | Bao verified streaming and O(log N) `io.ReaderAt` range proofs | `bao/*`, `core/*`, `internal/*` (`blake3` in tests) |
| `github.com/0xCarbon/blake3/lthash` | Exported | Homomorphic multiset / Z-set hashing (`Hash16`, `Hash32`) | `lthash/*`, `blake3`, `core/*`, `internal/*` |
| `github.com/0xCarbon/blake3/core` | Exported | Low-level compression kernels, `Node`, `TreeStack`, `CompressBlocksAcc` | `core/*`, `internal/*` |
| `github.com/0xCarbon/blake3/internal/parallel` | Internal | Concurrency sizing and cache-line padding (`ResolveWorkers`, `ClampMaxThreads`, `PaddedCV`) | `internal/*` |

### Why `core/` Is Exported Instead of `internal/`

Go's `internal/` visibility rule prevents external modules from importing internal packages. `core/` is **intentionally exported** so downstream callers can compose raw BLAKE3 compression kernels, `Node`, `TreeStack`, fused XOF-accumulate (`CompressBlocksAcc`), and parallel Merkle-tree primitives directly without duplicating code.

Purely internal runtime and concurrency plumbing (`ResolveWorkers`, `ClampMaxThreads`, `PaddedCV`) stays isolated under `internal/parallel` so `core`'s exported API stays focused on cryptographic and algorithmic primitives.

## `simd/archsimd` Dispatch and Confinement

Hardware acceleration uses Go 1.27's standard `simd/archsimd` package strictly inside `core/*_simd.go` and `lthash/*_simd.go` behind `//go:build <arch> && goexperiment.simd` tags and runtime CPU feature checks (`archsimd.X86.AVX512()`, `AVX2()`, `AVX()`):

| Profile | Target | Active Kernels | Width |
| --- | --- | --- | --- |
| `GOEXPERIMENT=simd` | `amd64` (AVX-512F+VL+BW) | `core/compress_amd64_avx512_simd.go`, `lthash/vec_amd64_simd.go` | 16 chunks / 16+4 parents / 16 XOF blocks / 512-bit ZMM lanes |
| `GOEXPERIMENT=simd` | `amd64` (AVX2) | `core/compress_amd64_simd.go`, `lthash/vec_amd64_simd.go` | 8 chunks / 8+4+2 parents / 8 XOF blocks / 256-bit YMM lanes |
| `GOEXPERIMENT=simd` | `amd64` (AVX) | `core/compress_amd64_simd.go`, `core/xof_acc_amd64_simd.go`, `lthash/vec_amd64_simd.go` | 1-node 4-wide row SIMD + 128-bit XMM lanes |
| `GOEXPERIMENT=simd` | `arm64` | `core/compress_arm64_simd.go`, `core/compress_4way_simd.go`, `lthash/vec_arm64_simd.go` | 4 chunks / 4 parents / 4 XOF blocks + NEON `VMLA` lanes |
| `GOEXPERIMENT=simd` | `wasm` (`js`, `wasip1`) | `core/compress_wasm_simd.go`, `core/compress_4way_simd.go`, `lthash/vec_wasm_simd.go` | 4 chunks / 4 parents / 4 XOF blocks + SIMD128 lanes |
| `GOEXPERIMENT=` or other arch | all targets (`386`, `arm`, `riscv64`, `s390x`, …) | `*_nosimd.go` → `*_generic.go` | Portable little-endian scalar / SWAR |

The portable `"simd"` package is prohibited everywhere by `tools/checkdeps` (Go 1.27 compiler bugs and emulation overhead), `"unsafe"` and `"C"` imports are prohibited, and `archsimd` types never leak into exported signatures.

## Parallelism and Allocation Model

- **Zero-allocation small/medium paths:** inputs up to 64 KiB run serially with `0 allocs/op` across `Sum256`, `Sum512`, `KeyedSum256`, `KeyDeriver`, `InitXOF`, `lthash` single-item ops, and Bao verification paths.
- **Single-barrier multi-core Merkle trees (`>= 128 KiB`):** `core` partitions both power-of-2 and arbitrary-length inputs (such as 3 MiB or 15 MiB) into aligned power-of-2 eigentree tasks executed in one hybrid static/dynamic work-stealing wave and folded onto cache-line-aligned `TreeStack`.
- **Dynamic work-stealing XOF & adaptive `ReadFrom`:** large XOF reads claim 64 KiB slabs atomically to avoid heterogeneous-core stragglers, and `Hasher.ReadFrom` promotes pooled batches from 256 KiB → 1 MiB → 4 MiB so `io.Copy` engages full multi-core SIMD hashing.

## Isolated Documentation Boundary

The Astro Starlight documentation site under `docs/` and `tools/docs/` uses Node/npm locked in `package-lock.json` strictly as a build-time documentation workspace. Node never enters the Go runtime or module graph, `make check` and `make ci` remain 100% pure Go, and `tools/checkdeps` skips `node_modules`, `dist`, `.astro`, and `.cache`.

See [BLAKE3 Hashing](../guides/blake3/), [Contributing](../engineering/contributing/), and [Security Policy](../engineering/security/).
