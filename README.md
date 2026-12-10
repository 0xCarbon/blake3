# blake3

[![Go Reference](https://pkg.go.dev/badge/github.com/0xCarbon/blake3.svg)](https://pkg.go.dev/github.com/0xCarbon/blake3)

High-performance [BLAKE3](https://github.com/BLAKE3-team/BLAKE3) cryptographic
hashing and [Bao](https://github.com/oconnor663/bao) verified streaming for Go,
written in **100% pure Go** with zero dependencies outside the Go standard
library.

- **Zero external dependencies.** No third-party modules (`go.mod` has no
  `require` directives), verified across 18 target configurations by
  `make checkdeps`.
- **100% pure Go — no assembly, no `cgo`, no `unsafe`.** Built for Go 1.27.1+
  with `CGO_ENABLED=0`. Hardware acceleration uses Go 1.27's standard
  `simd/archsimd` package behind `GOEXPERIMENT=simd` (AVX-512, AVX2, and AVX
  on `amd64`; NEON on `arm64`; SIMD128 on `wasm`), with a portable scalar
  fallback when `GOEXPERIMENT=simd` is not set. Both profiles produce
  bit-identical outputs on every platform.
- **Full BLAKE3 & Bao support.** Regular hashing (`Sum256`, `Sum256Into`,
  `Sum256String`, `Sum256Threads`, `Sum512`, `Sum512Threads`, `Hasher`), keyed
  MAC (`KeyedSum256`, `KeyedSum512`, `New(size, key)`), key derivation
  (`DeriveKey`), seekable extendable output (`Hasher.XOF`, zero-alloc
  `Hasher.InitXOF`), and Bao verified streaming (`bao.Encode`, `bao.EncodeBuf`,
  `bao.EncodeAppend`, `bao.Decode`, `bao.VerifyBuf`, `bao.ExtractSlice`,
  `bao.VerifySlice`, `bao.VerifySliceAppend`, `bao.VerifyChunk`, `bao.Options`).
- **Go 1.27 stdlib interface parity & slim memory footprint.** `Hasher` is
  under 2.9 KiB (inline 1 KiB chunk buffer with lazy 16 KiB SIMD buffer) and
  implements `hash.Hash`, `hash.Cloner`, `encoding.BinaryMarshaler`,
  `encoding.BinaryUnmarshaler`, `encoding.BinaryAppender`, `io.StringWriter`,
  and `io.ReaderFrom` (pooled 256 KiB batches so `io.Copy` engages multi-core
  SIMD hashing).
- **Allocation-disciplined & multi-core with explicit thread caps.** Small and
  medium paths (`Sum256`/`Sum512`/`KeyedSum256`/`Sum256String` up to 64 KiB,
  `Write`, `WriteString`, `DeriveKey`, `InitXOF` up to 64 KiB, `bao.EncodeAppend`
  and `bao.VerifyBuf` up to 64 KiB, `bao.VerifySliceAppend`, `bao.VerifyChunk`)
  run with zero heap allocations. Inputs and outputs at 128 KiB and above
  automatically fan out across CPU cores with O(1) auxiliary memory for
  arbitrary input sizes, and callers can cap or disable fan-out per operation
  (`SetMaxThreads(1)` / `Sum256Threads` / `bao.Options.MaxThreads`) for strict
  serial zero-allocation execution at any size.

## Install

```sh
go get github.com/0xCarbon/blake3
```

Requires **Go 1.27.1** or newer.

To enable pure-Go SIMD acceleration (AVX-512/AVX2/AVX, NEON, WASM SIMD128),
build with `GOEXPERIMENT=simd`:

```sh
GOEXPERIMENT=simd go build ./...
```

A plain `go build ./...` without `GOEXPERIMENT=simd` builds cleanly with the
portable scalar implementation and produces identical results.

## Quick Start

### Hashing, MAC, Key Derivation, and Seekable XOF

```go
package main

import (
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

	// Key derivation.
	var subKey [32]byte
	blake3.DeriveKey(
		subKey[:],
		"example.com 2026-01-01 00:00:00 session tokens v1",
		[]byte("high-entropy-source-key-material"),
	)
	fmt.Println("subkey:", hex.EncodeToString(subKey[:]))
}
```

### Bao Verified Streaming and Slice Proofs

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

	// Combined encoding + random-access verified slice proof.
	combined, _ := bao.EncodeBuf(data, 0, false)
	var sliceBuf bytes.Buffer
	const off, length = 1000, 2000
	if err := bao.ExtractSlice(&sliceBuf, bytes.NewReader(combined), nil, 0, off, length); err != nil {
		panic(err)
	}
	verified, ok := bao.VerifySlice(sliceBuf.Bytes(), 0, off, length, root)
	fmt.Println("slice valid:   ", ok && bytes.Equal(verified, data[off:off+length]))
}
```

Runnable examples are in [example_test.go](example_test.go) and
[bao/example_test.go](bao/example_test.go).

## Packages

| Package | Description |
| --- | --- |
| `github.com/0xCarbon/blake3` | High-level hashing (`Sum256`, `Sum256Into`, `Sum256String`, `Sum256Threads`, `Sum512`, `Sum512Threads`, `KeyedSum256`, `KeyedSum512`, `DeriveKey`, `KeyDeriver`, `Hasher`, `OutputReader`) |
| `github.com/0xCarbon/blake3/bao` | BLAKE3 verified streaming (`Encode`, `EncodeBuf`, `EncodeAppend`, `Decode`, `VerifyBuf`, `ExtractSlice`, `ExtractSliceAt`, `SliceOutboardRanges`, `SliceDataRange`, `VerifySlice`, `VerifySliceAppend`, `VerifyChunk`, `VerifyChunkWithProof`, `Options`) |
| `github.com/0xCarbon/blake3/lthash` | Homomorphic multiset hashing (`Hash16`, `Hash32`, `New16`, `New32`, `NewKeyed16`, `NewKeyed32`, `AddWeighted`, `NewItemHasher`) |
| `github.com/0xCarbon/blake3/core` | Exported low-level compression kernels, `Node`, `TreeStack`, and thread-capped parallel Merkle-tree / XOF primitives |

> **Why `core/` instead of `internal/`?** Go's `internal/` visibility rule
> forbids external modules from importing internal packages. `core/` is
> intentionally exported so downstream callers can compose the low-level
> BLAKE3/Bao compression kernels, `Node`, `TreeStack`, and XOF primitives
> directly, while purely internal runtime and concurrency plumbing
> (`ResolveWorkers`, `ClampMaxThreads`, `PaddedCV`) lives under `internal/`.

### Standard Library Interfaces

`(*blake3.Hasher)` and `(*blake3.OutputReader)` are compile-time checked in
[doc.go](doc.go) against:

| Type | Implemented Interfaces |
| --- | --- |
| `*blake3.Hasher` | `hash.Hash`, `hash.Cloner`, `encoding.BinaryMarshaler`, `encoding.BinaryUnmarshaler`, `encoding.BinaryAppender`, `io.StringWriter`, `io.ReaderFrom` |
| `*blake3.OutputReader` | `io.ReadSeeker` (`io.Reader`, `io.Seeker`) |

## Performance

Medians of 6 runs (`-benchtime=250ms -count=6`, Go 1.27.1, `CGO_ENABLED=0`) on
dedicated quiet `linux/amd64` (load `0.09`) and `linux/arm64` (load `0.39`)
hosts, comparing `blake3` (`GOEXPERIMENT=simd` and portable scalar
`GOEXPERIMENT=`) against Go's standard library `crypto/sha256` (both with
hardware SHA instructions enabled and with software fallback via `GODEBUG`),
plus `wasip1/wasm` SIMD128 under `wasmtime`.

### `Sum256` vs `crypto/sha256` — `linux/amd64` (AMD Ryzen 9 7950X, Zen 4, 32 threads)

| Size | BLAKE3 AVX-512 | BLAKE3 AVX2 (`cpu.avx512f=off`) | BLAKE3 Scalar | SHA-256 (SHA-NI) | SHA-256 (`cpu.sha=off`) | AVX-512 vs SHA-NI |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 B | **37.8 ns** (1.70 GB/s) | 41.2 ns (1.55 GB/s) | 62.3 ns (1.03 GB/s) | 79.2 ns (808 MB/s) | 216 ns (296 MB/s) | **2.10×** |
| 256 B | 163 ns (1.57 GB/s) | 173 ns (1.48 GB/s) | 242 ns (1.06 GB/s) | **150 ns** (1.71 GB/s) | 471 ns (544 MB/s) | 0.92× |
| 1 KiB | 664 ns (1.54 GB/s) | 700 ns (1.46 GB/s) | 957 ns (1.07 GB/s) | **436 ns** (2.35 GB/s) | 1.52 µs (674 MB/s) | 0.66× |
| 2 KiB | **804 ns** (2.55 GB/s) | 780 ns (2.63 GB/s) | 2.07 µs (991 MB/s) | 814 ns (2.52 GB/s) | 2.89 µs (709 MB/s) | **1.01×** |
| 4 KiB | **961 ns** (4.26 GB/s) | 1.05 µs (3.90 GB/s) | 4.22 µs (970 MB/s) | 1.57 µs (2.60 GB/s) | 5.75 µs (712 MB/s) | **1.64×** |
| 16 KiB | **2.12 µs** (7.75 GB/s) | 2.95 µs (5.55 GB/s) | 17.0 µs (965 MB/s) | 6.14 µs (2.67 GB/s) | 22.3 µs (735 MB/s) | **2.90×** |
| 64 KiB | **8.49 µs** (7.72 GB/s) | 12.0 µs (5.46 GB/s) | 68.3 µs (959 MB/s) | 24.4 µs (2.69 GB/s) | 88.8 µs (738 MB/s) | **2.87×** |
| 1 MiB | **45.8 µs** (22.9 GB/s) | 57.5 µs (18.2 GB/s) | 200 µs (5.24 GB/s) | 390 µs (2.69 GB/s) | 1.42 ms (737 MB/s) | **8.52×** |
| 16 MiB | **223 µs** (75.4 GB/s) | 288 µs (58.2 GB/s) | 1.25 ms (13.4 GB/s) | 6.25 ms (2.68 GB/s) | 22.9 ms (734 MB/s) | **28.0×** |

All `Sum256` runs up to 64 KiB perform `0 allocs/op`. At 256 B–1 KiB (a single
BLAKE3 chunk, 4–16 sequential chaining blocks), BLAKE3 has no cross-chunk
parallelism and runs near the Zen 4 single-block SIMD latency floor (~38 ns per
64 B block) against fixed-function SHA-NI silicon; from 2 KiB upward, multi-chunk
SIMD and multi-core tree parallelism overtake SHA-NI decisively. Without SHA-NI
(`cpu.sha=off`), even portable scalar BLAKE3 beats stdlib SHA-256 at every size.

### `Sum256` vs `crypto/sha256` — `linux/arm64` (NVIDIA GB10, 10× Cortex-X925 + 10× Cortex-A725)

| Size | BLAKE3 NEON | BLAKE3 Scalar | SHA-256 (ARMv8 SHA2) | SHA-256 (`cpu.sha2=off`) | NEON vs SHA2 | NEON vs sw SHA-256 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 B | **59.0 ns** (1.08 GB/s) | 61.5 ns (1.04 GB/s) | 70.4 ns (911 MB/s) | 324 ns (197 MB/s) | **1.19×** | **5.49×** |
| 256 B | 228 ns (1.12 GB/s) | 229 ns (1.12 GB/s) | **146 ns** (1.75 GB/s) | 773 ns (331 MB/s) | 0.64× | **3.39×** |
| 1 KiB | 904 ns (1.13 GB/s) | 905 ns (1.13 GB/s) | **461 ns** (2.22 GB/s) | 2.56 µs (400 MB/s) | 0.51× | **2.83×** |
| 2 KiB | 1.90 µs (1.08 GB/s) | 1.97 µs (1.04 GB/s) | **880 ns** (2.33 GB/s) | 4.94 µs (415 MB/s) | 0.46× | **2.60×** |
| 4 KiB | 2.03 µs (2.02 GB/s) | 3.98 µs (1.03 GB/s) | **1.72 µs** (2.38 GB/s) | 9.70 µs (422 MB/s) | 0.85× | **4.78×** |
| 16 KiB | 7.83 µs (2.09 GB/s) | 16.1 µs (1.02 GB/s) | **6.75 µs** (2.43 GB/s) | 38.2 µs (429 MB/s) | 0.86× | **4.88×** |
| 64 KiB | 31.5 µs (2.08 GB/s) | 65.4 µs (1.00 GB/s) | **26.9 µs** (2.44 GB/s) | 153 µs (429 MB/s) | 0.85× | **4.86×** |
| 1 MiB | **304 µs** (3.46 GB/s) | 567 µs (1.85 GB/s) | 430 µs (2.44 GB/s) | 2.48 ms (423 MB/s) | **1.41×** | **8.16×** |
| 16 MiB | **1.51 ms** (11.1 GB/s) | 2.22 ms (7.55 GB/s) | 7.03 ms (2.39 GB/s) | 39.5 ms (425 MB/s) | **4.66×** | **26.2×** |

### Streaming, XOF, Non-Power-of-2, and Bao (`github.com/0xCarbon/blake3` & `bao`)

| Benchmark | AMD64 AVX-512 (Ryzen 9 7950X) | ARM64 NEON (NVIDIA GB10) |
| --- | ---: | ---: |
| `Write` (1 KiB streaming) | **123 ns** (8.31 GB/s, 0 allocs) | **458 ns** (2.24 GB/s, 0 allocs) |
| `ReadFrom` (`io.Copy`, 64 KiB) | **8.31 µs** (7.89 GB/s, 0 allocs) | **31.3 µs** (2.09 GB/s, 0 allocs) |
| `ReadFrom` (`io.Copy`, 1 MiB) | **51.0 µs** (20.5 GB/s, 11 allocs) | **375 µs** (2.80 GB/s, 11 allocs) |
| `Sum256NonPow2` (15 MiB, O(1) allocs) | **390 µs** (40.4 GB/s) | — |
| `Sum256String/64` (no `unsafe`) | **39.4 ns** (1.62 GB/s, 0 allocs) | **60.1 ns** (1.07 GB/s, 0 allocs) |
| `KeyedSum256/64` (one-shot MAC) | **78.5 ns** (815 MB/s, 0 allocs) | **91.7 ns** (698 MB/s, 0 allocs) |
| `DeriveKey` | **144 ns** (444 MB/s, 0 allocs) | **172 ns** (372 MB/s, 0 allocs) |
| `XOF/64-cold` | **40.1 ns** (1.60 GB/s, 0 allocs) | **61.7 ns** (1.04 GB/s, 0 allocs) |
| `XOF/1024` | **168 ns** (6.10 GB/s, 0 allocs) | **468 ns** (2.19 GB/s, 0 allocs) |
| `XOF/65536` | **8.38 µs** (7.82 GB/s, 0 allocs) | **29.2 µs** (2.25 GB/s, 0 allocs) |
| `XOF/1MiB` | **43.8 µs** (23.9 GB/s, 16 allocs) | **304 µs** (3.45 GB/s, 16 allocs) |
| `bao.EncodeAppend/group=0/combined/16KiB` | **2.40 µs** (6.83 GB/s, 0 allocs) | **8.70 µs** (1.88 GB/s, 0 allocs) |
| `bao.EncodeAppend/group=0/combined/1MiB` | **79.6 µs** (13.2 GB/s, 18 allocs) | **361 µs** (2.91 GB/s, 18 allocs) |
| `bao.EncodeAppend/group=0/outboard/1MiB` | **60.4 µs** (17.4 GB/s, 18 allocs) | **337 µs** (3.11 GB/s, 18 allocs) |
| `bao.EncodeBuf/group=0/outboard/1MiB` | **71.7 µs** (14.6 GB/s, 19 allocs) | **354 µs** (2.96 GB/s, 19 allocs) |
| `bao.VerifyBuf/group=0/combined/16KiB` | **2.45 µs** (6.67 GB/s, 0 allocs) | **8.09 µs** (2.03 GB/s, 0 allocs) |
| `bao.VerifyBuf/group=0/combined/1MiB` | **58.0 µs** (18.1 GB/s, 18 allocs) | **378 µs** (2.77 GB/s, 18 allocs) |
| `bao.VerifyBuf/group=0/outboard/1MiB` | **58.1 µs** (18.1 GB/s, 18 allocs) | **370 µs** (2.84 GB/s, 18 allocs) |
| `bao.VerifyBuf/group=4/combined/1MiB` | **56.6 µs** (18.5 GB/s, 18 allocs) | — |
| `bao.VerifySliceAppend/64KiB` | **10.6 µs** (6.21 GB/s, 0 allocs) | **33.6 µs** (1.95 GB/s, 0 allocs) |
| `bao.Decode/group=0/1MiB` | **178 µs** (5.88 GB/s, 1 alloc) | **554 µs** (1.89 GB/s, 1 alloc) |
| `bao.VerifyChunk/16KiB` | **2.84 µs** (5.77 GB/s, 0 allocs) | **8.60 µs** (1.91 GB/s, 0 allocs) |
| `bao.ExtractSlice/outboard/bytes` | **337 ns** (2 allocs) | **377 ns** (2 allocs) |
| `core.CompressBuffer` (16 KiB) | **2.07 µs** (7.91 GB/s) | **8.24 µs** (1.99 GB/s) |
| `core.CompressBlocks` (1 KiB XOF) | **150 ns** (6.81 GB/s) | **471 ns** (2.17 GB/s) |

### WebAssembly SIMD128 (`wasip1/wasm`, `wasmtime`, single-threaded)

| Benchmark | WASM SIMD128 (`GOEXPERIMENT=simd`) |
| --- | ---: |
| `Sum256/4KiB` | **3.33 µs** (1.23 GB/s, 0 allocs) |
| `Sum256/16KiB` | **10.7 µs** (1.52 GB/s, 0 allocs) |
| `Sum256/1MiB` | **690 µs** (1.52 GB/s, 0 allocs) |
| `core.CompressBlocks` (1 KiB XOF) | **579 ns** (1.77 GB/s) |
| `bao.EncodeAppend/group=0/combined/16KiB` | **11.6 µs** (1.42 GB/s) |
| `bao.VerifyBuf/group=0/combined/16KiB` | **11.9 µs** (1.38 GB/s, 0 allocs) |

To reproduce benchmarks on your machine:

```sh
make bench-simd BENCH_COUNT=6
make bench-scalar BENCH_COUNT=6
```

## Development

```sh
make check   # fmt-check, modernize-check (go fix -diff), golangci-lint v2, vet, docs-check, check-deps, and test (SIMD + scalar)
make fix     # apply Go 1.27 modernization (go fix) and gofmt -s formatting
make ci      # check, race detector (both profiles), and 18-target cross-check
make fuzz    # run all Fuzz targets (default FUZZTIME=10s per target)
make race    # go test -race (SIMD + scalar)
make bench   # run benchmarks with -benchmem
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for repository layout, SIMD dispatch,
and parallelism details, [CONTRIBUTING.md](CONTRIBUTING.md) for contribution
guidelines, and [SECURITY.md](SECURITY.md) for the security policy.

## License

Dual-licensed under the [Apache License 2.0](LICENSE-APACHE) and the
[MIT License](LICENSE-MIT).
