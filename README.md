# blake3

[![CI](https://github.com/0xCarbon/blake3/actions/workflows/ci.yml/badge.svg?event=push)](https://github.com/0xCarbon/blake3/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/0xCarbon/blake3.svg)](https://pkg.go.dev/github.com/0xCarbon/blake3)
[![Go Version](https://img.shields.io/badge/Go-%3E%3D1.27.5-00ADD8.svg)](https://go.dev/dl/)
[![License: Apache-2.0 OR MIT](https://img.shields.io/badge/License-Apache--2.0%20OR%20MIT-blue.svg)](LICENSE-APACHE)

High-performance [BLAKE3](https://github.com/BLAKE3-team/BLAKE3) cryptographic
hashing, [Bao](https://github.com/oconnor663/bao) verified streaming with
O(log N) random-access range proofs, and homomorphic multiset hashing
(`lthash`) for Go, written in **100% pure Go** with zero dependencies outside
the Go standard library.

- **Zero external dependencies.** No third-party modules (`go.mod` has no
  `require` directives), verified across 20 target configurations (including
  big-endian `linux/s390x`) by `make checkdeps`.
- **100% pure Go — no assembly, no `cgo`, no `unsafe`.** Built for Go 1.27.5+
  with `CGO_ENABLED=0`. Hardware acceleration uses Go 1.27's standard
  `simd/archsimd` package behind `GOEXPERIMENT=simd` (AVX-512, AVX2, and AVX
  on `amd64`; NEON on `arm64`; SIMD128 on `wasm`), with a portable scalar
  fallback when `GOEXPERIMENT=simd` is not set. Both profiles produce
  bit-identical outputs on every platform, including big-endian targets.
- **Full BLAKE3, Bao & LtHash support.**
  - Regular hashing (`Sum256`, `Sum256Into`, `Sum256String`, `Sum256Threads`,
    `Sum512`, `Sum512Threads`, `Hasher`), keyed MAC (`KeyedSum256`,
    `KeyedSum512`, `New(size, key)`), single-shot and reusable key derivation
    (`DeriveKey`, `NewKeyDeriver` / `KeyDeriver.{Derive, Derive32, DeriveParts,
    NewHasher}`), and seekable extendable output (`Hasher.XOF`, zero-alloc
    `Hasher.InitXOF`).
  - Bao verified streaming (`bao.Encode`, `bao.EncodeBuf`, `bao.EncodeAppend`,
    `bao.Decode`, `bao.VerifyBuf`, `bao.ExtractSlice`, `bao.VerifySlice`,
    `bao.VerifySliceAppend`, `bao.VerifyChunk`, `bao.Options`) plus O(log N)
    random-access `io.ReaderAt` range proofs (`bao.SliceOutboardRanges`,
    `bao.SliceOutboardRangesAppend`, `bao.SliceDataRange`, `bao.ExtractSliceAt`,
    `bao.VerifyChunkWithProof`).
  - Homomorphic multiset / Z-set hashing (`lthash.Hash16`, `lthash.Hash32`,
    `New16`/`New32`, `NewKeyed16`/`NewKeyed32`, O(1) `AddWeighted` /
    `AddHashWeighted`, parallel bulk `AddBatch` / `RemoveBatch` /
    `AddWeightedBatch` with `WeightedItem` and `SetMaxThreads`, streaming
    `NewItemHasher`, variant-separated `Checksum`, and secret-free 2056-byte
    binary serialization).
- **Go 1.27 stdlib interface parity & slim memory footprint.** `Hasher` is
  under 3 KiB (cache-line-aligned `core.TreeStack`, inline 1 KiB chunk buffer
  with lazy 16 KiB SIMD buffer) and implements `hash.Hash`, `hash.Cloner`,
  `encoding.BinaryMarshaler`, `encoding.BinaryUnmarshaler`,
  `encoding.BinaryAppender` (across unkeyed, keyed, and derive-key modes),
  `io.StringWriter`, and `io.ReaderFrom` (adaptive 256 KiB → 1 MiB → 4 MiB
  pooled batches so `io.Copy` engages full multi-core SIMD hashing).
- **Allocation-disciplined & single-barrier multi-core parallelism.** Small and
  medium paths (`Sum256`/`Sum512`/`KeyedSum256`/`Sum256String` up to 64 KiB,
  `KeyDeriver.{Derive, Derive32, DeriveParts}`, `Write`, `WriteString`,
  `InitXOF` up to 64 KiB, `lthash` ops up to 64 KiB, `bao.EncodeAppend`/
  `VerifyBuf` up to 64 KiB, `bao.VerifySliceAppend`, `bao.VerifyChunk`,
  `bao.ExtractSliceAt`, `bao.VerifyChunkWithProof`) run with zero heap
  allocations. Inputs and outputs at 128 KiB and above fan out in a single
  barrier with O(1) auxiliary memory across arbitrary power-of-2 and
  non-power-of-2 sizes, and callers can cap or disable fan-out per operation
  (`SetMaxThreads(1)` / `Sum256Threads` / `bao.Options.MaxThreads`).

## Install

```sh
go get github.com/0xCarbon/blake3
```

Requires **Go 1.27.5** or newer.

To enable pure-Go SIMD acceleration (AVX-512/AVX2/AVX, NEON, WASM SIMD128),
build with `GOEXPERIMENT=simd`:

```sh
GOEXPERIMENT=simd go build ./...
```

A plain `go build ./...` without `GOEXPERIMENT=simd` builds cleanly with the
portable scalar implementation and produces identical results.

## Quick Start

### Hashing, Reusable `KeyDeriver`, and Seekable XOF

```go
package main

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"

	"github.com/0xCarbon/blake3"
)

func main() {
	// Single-shot 256-bit hash.
	sum := blake3.Sum256([]byte("hello world"))
	fmt.Println("sum256:", hex.EncodeToString(sum[:]))

	// Streaming hash.Hash + seekable XOF.
	h := blake3.New(32, nil)
	_, _ = h.Write([]byte("hello "))
	_, _ = h.Write([]byte("world"))
	xof := h.XOF()

	out := make([]byte, 32)
	_, _ = xof.Seek(64, io.SeekStart)
	_, _ = io.ReadFull(xof, out)

	// Reusable KeyDeriver precomputes the context CV once (immutable, concurrency-safe, 0 allocs).
	kd := blake3.NewKeyDeriver("example.com 2026-01-01 chunk encryption v1")
	masterKey := []byte("high-entropy-32-byte-master-key!")
	var counter [8]byte
	binary.LittleEndian.PutUint64(counter[:], 42)
	var chunkKey [32]byte
	kd.DeriveParts(chunkKey[:], masterKey, counter[:])
	fmt.Println("chunkKey:", hex.EncodeToString(chunkKey[:]))
}
```

### Homomorphic Multiset Hashing (`lthash`)

```go
package main

import (
	"fmt"

	"github.com/0xCarbon/blake3/lthash"
)

func main() {
	const ctx = "example.com 2026-01-01 zset ledger v1"

	// Order-independent O(1) adds, removes, signed weights, and streaming items.
	a := lthash.New32(ctx)
	ih := a.NewItemHasher()
	_, _ = ih.Write([]byte("sku:"))
	_, _ = ih.Write([]byte("apple"))
	a.AddHashWeighted(ih, 5)
	a.AddWeighted([]byte("sku:apple"), -2)

	b := lthash.New32(ctx)
	b.AddString("sku:apple")
	b.AddString("sku:apple")
	b.AddString("sku:apple")

	// Secret-free 2056-byte wire format safe to replicate across nodes.
	wire, _ := a.MarshalBinary()
	peer := lthash.New32(ctx)
	_ = peer.UnmarshalBinary(wire)

	fmt.Println("equal:", peer.Equal(b), "checksum match:", peer.Checksum() == b.Checksum())
}
```

### Bao Verified Streaming and O(log N) Range Proofs

```go
package main

import (
	"bytes"
	"fmt"

	"github.com/0xCarbon/blake3"
	"github.com/0xCarbon/blake3/bao"
)

func main() {
	data := bytes.Repeat([]byte("verified streaming with bao!"), 1024)

	// Outboard Merkle tree (hashes stored separately from data, group 0 = 1 KiB chunks).
	outboard, root := bao.EncodeBuf(data, 0, true)
	fmt.Println("root == Sum256:", root == blake3.Sum256(data))
	fmt.Println("outboard valid:", bao.VerifyBuf(data, outboard, 0, root))

	// O(log N) coalesced random-access slice extraction over io.ReaderAt.
	var sliceBuf bytes.Buffer
	const off, length = 1000, 2000
	if err := bao.ExtractSliceAt(&sliceBuf, bytes.NewReader(data), bytes.NewReader(outboard), uint64(len(data)), 0, off, length); err != nil {
		panic(err)
	}
	verified, ok := bao.VerifySlice(sliceBuf.Bytes(), 0, off, length, root)
	fmt.Println("slice valid:   ", ok && bytes.Equal(verified, data[off:off+length]))
}
```

Runnable examples are in [example_test.go](example_test.go),
[bao/example_test.go](bao/example_test.go), and
[lthash/example_test.go](lthash/example_test.go).

## Packages

| Package | Description |
| --- | --- |
| `github.com/0xCarbon/blake3` | High-level hashing (`Sum256`, `Sum256Into`, `Sum256String`, `Sum256Threads`, `Sum512`, `Sum512Threads`, `KeyedSum256`, `KeyedSum512`, `DeriveKey`, `KeyDeriver`, `Hasher`, `OutputReader`) |
| `github.com/0xCarbon/blake3/bao` | BLAKE3 verified streaming (`Encode`, `EncodeBuf`, `EncodeAppend`, `Decode`, `VerifyBuf`, `ExtractSlice`, `ExtractSliceAt`, `SliceOutboardRanges`, `SliceDataRange`, `VerifySlice`, `VerifySliceAppend`, `VerifyChunk`, `VerifyChunkWithProof`, `Options`) |
| `github.com/0xCarbon/blake3/lthash` | Homomorphic multiset hashing (`Hash16`, `Hash32`, `New16`, `New32`, `NewKeyed16`, `NewKeyed32`, `AddWeighted`, `AddHashWeighted`, `AddBatch`, `RemoveBatch`, `AddWeightedBatch`, `WeightedItem`, `SetMaxThreads`, `NewItemHasher`) |
| `github.com/0xCarbon/blake3/core` | Exported low-level compression kernels, direct key-byte loaders, fused XOF-accumulate (`CompressBlocksAcc`, `XOFAccOp`), `Node`, `TreeStack`, and thread-capped parallel Merkle-tree / XOF primitives |

> **Why `core/` instead of `internal/`?** Go's `internal/` visibility rule
> forbids external modules from importing internal packages. `core/` is
> intentionally exported so downstream callers can compose the low-level
> BLAKE3/Bao compression kernels, `Node`, `TreeStack`, and XOF primitives
> directly, while purely internal runtime and concurrency plumbing
> (`ResolveWorkers`, `ClampMaxThreads`, `PaddedCV`) lives under `internal/`.

### Standard Library Interfaces

Compile-time interface assertions live in [doc.go](doc.go) and
[lthash/doc.go](lthash/doc.go):

| Type | Implemented Interfaces |
| --- | --- |
| `*blake3.Hasher` | `hash.Hash`, `hash.Cloner`, `encoding.BinaryMarshaler`, `encoding.BinaryUnmarshaler`, `encoding.BinaryAppender`, `io.StringWriter`, `io.ReaderFrom` |
| `*blake3.OutputReader` | `io.ReadSeeker` (`io.Reader`, `io.Seeker`) |
| `*lthash.Hash16`, `*lthash.Hash32` | `encoding.BinaryMarshaler`, `encoding.BinaryUnmarshaler`, `encoding.BinaryAppender` |

## Performance

Medians of 6 alternating runs (`-benchtime=250ms -count=6`, Go `1.27.5`,
`CGO_ENABLED=0`) on dedicated quiet whole-machine `linux/amd64` (AMD Ryzen 9
9950X, 16C/32T Zen 5, load `0.07`, `avx512f` + `sha_ni`), `linux/amd64` Zen 3
AVX2 (AMD Ryzen 9 5900XT, 16C/32T), and `linux/arm64` (NVIDIA GB10, 20C:
10× Cortex-X925 + 10× Cortex-A725, load `0.07`) hosts, comparing `blake3`
(`GOEXPERIMENT=simd` and portable scalar `GOEXPERIMENT=`) against Go's standard
library `crypto/sha256` (hardware SHA-NI / ARMv8 SHA2), plus `wasip1/wasm`
SIMD128 under `wasmtime 46.0.1`.

### `Sum256` vs `crypto/sha256` — `linux/amd64` (AMD Ryzen 9 9950X, Zen 5, 16C/32T)

| Size | BLAKE3 AVX-512 | BLAKE3 AVX2 (`cpu.avx512f=off`) | BLAKE3 Scalar | SHA-256 (SHA-NI) | AVX-512 vs SHA-NI |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 B | **45.5 ns** (1.41 GB/s) | 58.0 ns (1.10 GB/s) | 49.0 ns (1.31 GB/s) | 73.8 ns (868 MB/s) | **1.62×** |
| 256 B | 223 ns (1.15 GB/s) | 271 ns (943 MB/s) | 187 ns (1.37 GB/s) | **140 ns** (1.83 GB/s) | 0.63× |
| 1 KiB | 933 ns (1.10 GB/s) | 1.12 µs (913 MB/s) | 739 ns (1.39 GB/s) | **412 ns** (2.48 GB/s) | 0.44× |
| 2 KiB | 1.04 µs (1.97 GB/s) | — | — | **777 ns** (2.63 GB/s) | 0.75× |
| 4 KiB | **1.09 µs** (3.78 GB/s) | 1.35 µs (3.03 GB/s) | 3.23 µs (1.27 GB/s) | 1.50 µs (2.72 GB/s) | **1.39×** |
| 16 KiB | **1.60 µs** (10.25 GB/s) | 3.21 µs (5.11 GB/s) | 13.0 µs (1.26 GB/s) | 5.87 µs (2.79 GB/s) | **3.67×** |
| 64 KiB | **5.39 µs** (12.16 GB/s) | 12.4 µs (5.27 GB/s) | 52.6 µs (1.25 GB/s) | 23.4 µs (2.80 GB/s) | **4.34×** |
| 1 MiB | **35.6 µs** (29.45 GB/s) | 53.7 µs (19.53 GB/s) | 150 µs (6.97 GB/s) | 374 µs (2.80 GB/s) | **10.5×** |
| 3 MiB (non-pow2) | **80.3 µs** (39.35 GB/s) | — | — | — | — |
| 15 MiB (non-pow2) | **164 µs** (96.54 GB/s) | 244 µs (64.6 GB/s) | — | 5.61 ms (2.81 GB/s) | **34.3×** |
| 16 MiB | **178 µs** (94.38 GB/s) | — | — | 5.97 ms (2.81 GB/s) | **33.5×** |

On Zen 3 AVX2 (AMD Ryzen 9 5900XT, 16C/32T), `Sum256` reaches `43.9 ns` at
64 B (`2.02×` SHA-NI `88.6 ns`), `12.3 µs` (`5.33 GB/s`) at 64 KiB (`0 allocs`),
`69.1 µs` (`15.2 GB/s`) at 1 MiB, and `302 µs` (`52.1 GB/s`) at 15 MiB.

All `Sum256` runs up to 64 KiB perform `0 allocs/op` on every architecture. At
256 B–1 KiB (a single BLAKE3 chunk of 4–16 sequential chaining blocks), BLAKE3
has no cross-chunk parallelism against fixed-function SHA-NI silicon; from
4 KiB upward, multi-chunk SIMD and single-barrier multi-core tree parallelism
overtake SHA-NI decisively (including non-power-of-2 inputs such as 3 MiB and
15 MiB).

### `Sum256` vs `crypto/sha256` — `linux/arm64` (NVIDIA GB10, 10× Cortex-X925 + 10× Cortex-A725)

| Size | BLAKE3 NEON | BLAKE3 Scalar | SHA-256 (ARMv8 SHA2) | NEON vs Scalar | NEON vs SHA2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 B (`GOMAXPROCS=1`) | **58.8 ns** (1.09 GB/s) | 61.5 ns (1.04 GB/s) | 68.7 ns (931 MB/s) | 1.05× | **1.17×** |
| 256 B | 252 ns (1.02 GB/s) | 226 ns (1.13 GB/s) | **145 ns** (1.76 GB/s) | 0.90× | 0.58× |
| 1 KiB | 947 ns (1.08 GB/s) | 900 ns (1.14 GB/s) | **458 ns** (2.23 GB/s) | 0.95× | 0.48× |
| 2 KiB | 1.86 µs (1.10 GB/s) | — | **875 ns** (2.34 GB/s) | — | 0.47× |
| 4 KiB | 2.00 µs (2.04 GB/s) | 3.99 µs (1.03 GB/s) | **1.71 µs** (2.40 GB/s) | **1.99×** | 0.85× |
| 16 KiB | 7.61 µs (2.15 GB/s) | 16.4 µs (997 MB/s) | **6.76 µs** (2.43 GB/s) | **2.16×** | 0.89× |
| 64 KiB | 30.5 µs (2.15 GB/s) | 71.7 µs (915 MB/s) | **26.7 µs** (2.45 GB/s) | **2.35×** | 0.88× |
| 1 MiB | **209 µs** (5.02 GB/s) | 355 µs (2.96 GB/s) | 424 µs (2.47 GB/s) | **1.70×** | **2.03×** |
| 3 MiB (non-pow2) | **483 µs** (6.52 GB/s) | — | — | — | — |
| 15 MiB (non-pow2) | **1.42 ms** (11.07 GB/s) | — | 6.43 ms (2.45 GB/s) | — | **4.53×** |
| 16 MiB | **1.49 ms** (11.24 GB/s) | — | 6.89 ms (2.44 GB/s) | — | **4.61×** |

### Keyed MAC, `KeyDeriver`, XOF, `lthash`, and `bao`

| Benchmark | AMD64 AVX-512 (Ryzen 9 9950X) | AMD64 AVX2 (Ryzen 9 5900XT) | ARM64 NEON (NVIDIA GB10) |
| --- | ---: | ---: | ---: |
| `KeyedSum256/64` (direct SIMD key load) | **46.3 ns** (1.38 GB/s, 0 allocs) | **46.1 ns** (1.39 GB/s, 0 allocs) | **60.5 ns** (1.06 GB/s, 0 allocs) |
| `KeyedSum256/16KiB` | **1.59 µs** (10.34 GB/s, 0 allocs) | **3.25 µs** (5.04 GB/s, 0 allocs) | **7.88 µs** (2.08 GB/s, 0 allocs) |
| `DeriveKey` (64 B → 32 B) | **147 ns** (436 MB/s, 0 allocs) | **135 ns** (473 MB/s, 0 allocs) | **150 ns** (426 MB/s, 0 allocs) |
| `KeyDeriver.Derive32` (64 B → 32 B) | **46.1 ns** (1.39 GB/s, 0 allocs) | **46.7 ns** (1.37 GB/s, 0 allocs) | **62.3 ns** (1.03 GB/s, 0 allocs) |
| `KeyDeriver.Derive` (64 B → 96 B) | **85.0 ns** (1.13 GB/s, 0 allocs) | **137 ns** (699 MB/s, 0 allocs) | **147 ns** (654 MB/s, 0 allocs) |
| `KeyDeriver.DeriveParts` (32 B+8 B → 32 B) | **70.7 ns** (566 MB/s, 0 allocs) | **65.4 ns** (611 MB/s, 0 allocs) | **67.0 ns** (597 MB/s, 0 allocs) |
| `XOF/1024` | **97.8 ns** (10.47 GB/s, 0 allocs) | **199 ns** (5.14 GB/s, 0 allocs) | **480 ns** (2.13 GB/s, 0 allocs) |
| `XOF/65536` | **4.95 µs** (13.23 GB/s, 0 allocs) | **11.2 µs** (5.85 GB/s, 0 allocs) | **31.7 µs** (2.07 GB/s, 0 allocs) |
| `XOF/1MiB` | **30.7 µs** (34.14 GB/s, 15 allocs) | **60.1 µs** (17.45 GB/s, 15 allocs) | **313 µs** (3.35 GB/s, 15 allocs) |
| `lthash.Hash16.Add` (fused XOF vs scalar) | **205 ns** vs 1.59 µs (**7.8×**, 0 allocs) | **536 ns** vs 2.67 µs (**5.0×**, 0 allocs) | **1.01 µs** vs 1.92 µs (**1.9×**, 0 allocs) |
| `lthash.Hash32.Add` (fused XOF vs scalar) | **206 ns** vs 1.57 µs (**7.6×**, 0 allocs) | **530 ns** vs 2.41 µs (**4.6×**, 0 allocs) | **954 ns** vs 1.90 µs (**2.0×**, 0 allocs) |
| `lthash.Hash16.AddWeighted` (fused XOF) | **217 ns** vs 1.67 µs (**7.7×**, 0 allocs) | **556 ns** vs 2.64 µs (**4.8×**, 0 allocs) | **969 ns** vs 1.95 µs (**2.0×**, 0 allocs) |
| `lthash.Hash16.Combine` (SIMD vs scalar) | **19.6 ns** vs 132 ns (**6.7×**, 0 allocs) | **30.5 ns** vs 188 ns (**6.2×**, 0 allocs) | **30.3 ns** vs 131 ns (**4.3×**, 0 allocs) |
| `lthash.Hash16.AddBatch/4096` (parallel) | **134 µs** (**30.7M items/s**) | **213 µs** (**19.2M items/s**) | **660 µs** (**6.21M items/s**) |
| `lthash.Hash32.AddBatch/4096` (parallel) | **121 µs** (**33.9M items/s**) | **218 µs** (**18.8M items/s**) | **671 µs** (**6.10M items/s**) |
| `bao.EncodeAppend/group=0/outboard/1MiB` | **37.2 µs** (28.2 GB/s) | **88.2 µs** (11.9 GB/s) | **344 µs** (3.05 GB/s) |
| `bao.VerifyBuf/group=4/outboard/1MiB` | **36.6 µs** (28.7 GB/s) | **77.3 µs** (13.6 GB/s) | **304 µs** (3.45 GB/s) |
| `bao.VerifyChunk/1024` | **1.45 µs** (0 allocs) | **1.40 µs** (0 allocs) | **1.68 µs** (0 allocs) |
| `bao.VerifyChunkWithProof/1024` / `16KiB` | **1.45 µs** / **1.95 µs** (0 allocs) | **1.42 µs** / **3.73 µs** (0 allocs) | **1.81 µs** / **8.18 µs** (0 allocs) |
| `bao.VerifySliceAppend/1024` / `64KiB` | **1.48 µs** / **7.32 µs** (0 allocs) | **1.38 µs** / **14.2 µs** (0 allocs) | **1.68 µs** / **34.1 µs** (0 allocs) |
| `bao.ExtractSliceAt/outboard/bytes/4KiB` | **152 ns** (26.9 GB/s, 0 allocs) | **261 ns** (15.7 GB/s, 0 allocs) | **225 ns** (18.2 GB/s, 0 allocs) |

### WebAssembly SIMD128 (`wasip1/wasm`, `wasmtime 46.0.1`, single-threaded)

| Benchmark | WASM SIMD128 (`GOEXPERIMENT=simd`) | vs WASM Scalar |
| --- | ---: | ---: |
| `Sum256/4KiB` | **2.64 µs** (1.45 GiB/s, 0 allocs) | **5.9×** |
| `Sum256/16KiB` | **8.12 µs** (1.88 GiB/s, 0 allocs) | **7.4×** |
| `Sum256/64KiB` | **30.6 µs** (2.00 GiB/s, 0 allocs) | **10.7×** |
| `Sum256/1MiB` | **474 µs** (2.06 GiB/s, 0 allocs) | **10.7×** |
| `XOF/1024` | **603 ns** (1.58 GiB/s, 0 allocs) | — |
| `bao.EncodeAppend/group=0/outboard/16KiB` | **8.23 µs** (1.85 GiB/s, 0 allocs) | — |
| `bao.VerifyBuf/group=0/outboard/16KiB` | **8.30 µs** (1.84 GiB/s, 0 allocs) | — |
| `bao.VerifySliceAppend/64KiB` | **36.8 µs** (1.66 GiB/s, 0 allocs) | — |
| `lthash.Hash16.Add` (fused SIMD128 XOF) | **1.14 µs** (0 allocs) | **7.2×** (scalar: 8.19 µs) |
| `lthash.Hash32.Add` (fused SIMD128 XOF) | **1.12 µs** (0 allocs) | **7.5×** (scalar: 8.39 µs) |
| `lthash.Hash32.Combine` | **54.6 ns** (0 allocs) | **9.7×** (scalar: 528 ns) |

To reproduce benchmarks on your machine:

```sh
make bench-simd BENCH_COUNT=6
make bench-scalar BENCH_COUNT=6
```

## Development

### Go Quality and Verification Targets (Pure Go, `CGO_ENABLED=0`)

```sh
make setup    # warm pinned golangci-lint v2 tool binary and enable .githooks
make check    # fmt-check, modernize-check (go fix -diff), golangci-lint v2, vet, docs-check, check-deps, and test (SIMD + scalar)
make fix      # apply Go 1.27 modernization (go fix) and gofmt -s formatting
make ci       # check, race detector (both profiles), and 22-target cross-check (incl. riscv64 & big-endian s390x)
make fuzz     # run all 8 Fuzz targets (default FUZZTIME=10s per target)
make race     # go test -race (SIMD + scalar)
make bench    # run benchmarks with -benchmem
make bench-ab # interleaved A/B benchmark loop (OLD_BIN=dist/old.test [NEW_BIN=dist/new.test])
make api-docs # launch local Go package documentation server (go doc -http)
```

### Documentation Site Targets (Isolated Astro Starlight Workspace)

The Starlight documentation site under `docs/` uses Node.js (`>= 22.12.0`)
locked in `package-lock.json` strictly as a build-time documentation tool.
`make check` and `make ci` remain 100% pure Go and never require Node.

```sh
npm ci                # install isolated Starlight documentation dependencies
make docs             # start the local Astro Starlight dev server (npm run dev)
make docs-site-check  # run Astro and TypeScript diagnostics (npm run check)
make docs-build       # build dist/site/ and verify HTML links, fragments, and Pagefind index (npm run build)
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for repository layout, SIMD dispatch,
and parallelism details, and [CHANGELOG.md](CHANGELOG.md) for release history.

## Contributing

Contributions are focused on **bug fixes, conformance/correctness tests,
performance improvements (with interleaved A/B benchmark evidence),
documentation, and platform enablement**. New features and exported API
additions carry permanent maintenance cost (*"free as in puppy"*) and require
an approved **Feature Proposal** issue before any code is written.

See [CONTRIBUTING.md](CONTRIBUTING.md) for full guidelines.

## Security

Report security vulnerabilities **exclusively** via
[GitHub Security Advisories](https://github.com/0xCarbon/blake3/security/advisories/new)
(do not open public issues; there is no email fallback). Please allow up to
**30 days** for an initial response and triage.

See [SECURITY.md](SECURITY.md) for the full policy and threat model across
`blake3`, `core`, `bao`, and `lthash`.

## Code of Conduct

Participation in this project is governed by the
[Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md).

## License

Dual-licensed under either of:

- [Apache License, Version 2.0](LICENSE-APACHE)
- [MIT License](LICENSE-MIT)

at your option.
