# blake3

[![Go Reference](https://pkg.go.dev/badge/github.com/0xCarbon/blake3.svg)](https://pkg.go.dev/badge/github.com/0xCarbon/blake3)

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
    `AddHashWeighted`, streaming `NewItemHasher`, variant-separated `Checksum`,
    and secret-free 2056-byte binary serialization).
- **Go 1.27 stdlib interface parity & slim memory footprint.** `Hasher` is
  under 3 KiB (cache-line-aligned `core.TreeStack`, inline 1 KiB chunk buffer
  with lazy 16 KiB SIMD buffer) and implements `hash.Hash`, `hash.Cloner`,
  `encoding.BinaryMarshaler`, `encoding.BinaryUnmarshaler`,
  `encoding.BinaryAppender` (across unkeyed, keyed, and derive-key modes),
  `io.StringWriter`, and `io.ReaderFrom` (adaptive 256 KiB → 1 MiB pooled
  batches so `io.Copy` engages full multi-core SIMD hashing).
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
| `github.com/0xCarbon/blake3/lthash` | Homomorphic multiset hashing (`Hash16`, `Hash32`, `New16`, `New32`, `NewKeyed16`, `NewKeyed32`, `AddWeighted`, `AddHashWeighted`, `NewItemHasher`) |
| `github.com/0xCarbon/blake3/core` | Exported low-level compression kernels, `Node`, `TreeStack`, and thread-capped parallel Merkle-tree / XOF primitives |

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

Medians of 6 runs (`-benchtime=250ms -count=6`, Go 1.27.1, `CGO_ENABLED=0`) on
dedicated quiet whole-machine `linux/amd64` (AMD Ryzen 9 7900X, 12C/24T Zen 4,
load `0.75`) and `linux/arm64` (NVIDIA GB10, 20C: 10× Cortex-X925 +
10× Cortex-A725, load `0.05`) hosts, comparing `blake3` (`GOEXPERIMENT=simd`
and portable scalar `GOEXPERIMENT=`) against Go's standard library
`crypto/sha256` (hardware SHA-NI / ARMv8 SHA2), plus `wasip1/wasm` SIMD128
under `wasmtime 46.0.1`.

### `Sum256` vs `crypto/sha256` — `linux/amd64` (AMD Ryzen 9 7900X, Zen 4, 24 threads)

| Size | BLAKE3 AVX-512 | BLAKE3 AVX2 (`cpu.avx512f=off`) | BLAKE3 Scalar | SHA-256 (SHA-NI) | AVX-512 vs SHA-NI |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 B | **36.1 ns** (1.77 GB/s) | 40.2 ns (1.59 GB/s) | 58.4 ns (1.10 GB/s) | 77.3 ns (827 MB/s) | **2.14×** |
| 256 B | 161 ns (1.59 GB/s) | 170 ns (1.50 GB/s) | 228 ns (1.12 GB/s) | **145 ns** (1.77 GB/s) | 0.90× |
| 1 KiB | 658 ns (1.56 GB/s) | 691 ns (1.48 GB/s) | 902 ns (1.14 GB/s) | **432 ns** (2.37 GB/s) | 0.66× |
| 2 KiB | **734 ns** (2.79 GB/s) | 772 ns (2.65 GB/s) | — | 811 ns (2.52 GB/s) | **1.10×** |
| 4 KiB | **952 ns** (4.30 GB/s) | 997 ns (4.11 GB/s) | 3.93 µs (1.04 GB/s) | 1.56 µs (2.62 GB/s) | **1.64×** |
| 16 KiB | **2.08 µs** (7.87 GB/s) | 2.84 µs (5.77 GB/s) | 16.2 µs (1.01 GB/s) | 6.08 µs (2.69 GB/s) | **2.92×** |
| 64 KiB | **7.76 µs** (8.45 GB/s) | 11.0 µs (5.95 GB/s) | 64.6 µs (1.01 GB/s) | 24.2 µs (2.71 GB/s) | **3.12×** |
| 1 MiB | **47.0 µs** (22.3 GB/s) | 58.5 µs (17.9 GB/s) | 193 µs (5.45 GB/s) | 386 µs (2.72 GB/s) | **8.21×** |
| 3 MiB (non-pow2) | **95.1 µs** (33.1 GB/s) | 109 µs (29.0 GB/s) | — | — | — |
| 15 MiB (non-pow2) | **250 µs** (62.9 GB/s) | 345 µs (45.6 GB/s) | — | 5.80 ms (2.71 GB/s) | **23.2×** |
| 16 MiB | **282 µs** (59.4 GB/s) | 352 µs (47.7 GB/s) | — | 6.20 ms (2.71 GB/s) | **22.0×** |

All `Sum256` runs up to 64 KiB perform `0 allocs/op`. At 256 B–1 KiB (a single
BLAKE3 chunk of 4–16 sequential chaining blocks), BLAKE3 has no cross-chunk
parallelism against fixed-function SHA-NI silicon; from 2 KiB upward,
multi-chunk SIMD and single-barrier multi-core tree parallelism overtake SHA-NI
decisively (including non-power-of-2 inputs such as 3 MiB and 15 MiB).

### `Sum256` vs `crypto/sha256` — `linux/arm64` (NVIDIA GB10, 10× Cortex-X925 + 10× Cortex-A725)

| Size | BLAKE3 NEON | BLAKE3 Scalar | SHA-256 (ARMv8 SHA2) | NEON vs Scalar | NEON vs SHA2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 B | **58.9 ns** (1.09 GB/s) | 59.5 ns (1.08 GB/s) | 67.5 ns (948 MB/s) | 1.01× | **1.15×** |
| 256 B | 249 ns (1.03 GB/s) | 228 ns (1.12 GB/s) | **145 ns** (1.77 GB/s) | 0.91× | 0.58× |
| 1 KiB | 905 ns (1.13 GB/s) | 906 ns (1.13 GB/s) | **459 ns** (2.23 GB/s) | 1.00× | 0.51× |
| 2 KiB | 1.89 µs (1.08 GB/s) | — | **880 ns** (2.33 GB/s) | — | 0.47× |
| 4 KiB | 1.97 µs (2.08 GB/s) | 4.04 µs (1.01 GB/s) | **1.71 µs** (2.39 GB/s) | **2.05×** | 0.87× |
| 16 KiB | 7.63 µs (2.15 GB/s) | 16.5 µs (993 MB/s) | **6.72 µs** (2.44 GB/s) | **2.16×** | 0.88× |
| 64 KiB | 30.2 µs (2.17 GB/s) | 65.5 µs (1.00 GB/s) | **26.6 µs** (2.47 GB/s) | **2.17×** | 0.88× |
| 1 MiB | **312 µs** (3.36 GB/s) | 510 µs (2.06 GB/s) | 426 µs (2.46 GB/s) | **1.63×** | **1.36×** |
| 3 MiB (non-pow2) | **454 µs** (6.94 GB/s) | — | — | — | — |
| 15 MiB (non-pow2) | **1.44 ms** (10.9 GB/s) | — | 6.42 ms (2.45 GB/s) | — | **4.46×** |
| 16 MiB | **1.46 ms** (11.5 GB/s) | — | 6.83 ms (2.46 GB/s) | — | **4.67×** |

### Streaming, `KeyDeriver`, XOF, `lthash`, and `bao`

| Benchmark | AMD64 AVX-512 (Ryzen 9 7900X) | ARM64 NEON (NVIDIA GB10) |
| --- | ---: | ---: |
| `Sum256String/64` (no `unsafe`) | **37.5 ns** (1.71 GB/s, 0 allocs) | **60.2 ns** (1.06 GB/s, 0 allocs) |
| `Sum256String/1MiB` (parallel) | **80.1 µs** (13.1 GB/s, 15 allocs) | **455 µs** (2.30 GB/s, 15 allocs) |
| `ReadFrom` (`io.Copy`, 64 KiB) | **8.16 µs** (8.03 GB/s, 0 allocs) | **34.1 µs** (1.92 GB/s, 0 allocs) |
| `ReadFrom` (`io.Copy`, 1 MiB) | **50.2 µs** (20.9 GB/s, 15 allocs) | **403 µs** (2.60 GB/s, 15 allocs) |
| `KeyedSum256/64` (one-shot MAC) | **49.2 ns** (1.30 GB/s, 0 allocs) | **70.2 ns** (912 MB/s, 0 allocs) |
| `DeriveKey` (64 B → 32 B) | **111 ns** (578 MB/s, 0 allocs) | **143 ns** (447 MB/s, 0 allocs) |
| `KeyDeriver.Derive32` (64 B → 32 B) | **36.9 ns** (1.74 GB/s, 0 allocs) | **58.8 ns** (1.09 GB/s, 0 allocs) |
| `KeyDeriver.Derive` (64 B → 96 B) | **70.9 ns** (1.35 GB/s, 0 allocs) | **145 ns** (663 MB/s, 0 allocs) |
| `KeyDeriver.DeriveParts` (32 B+8 B → 32 B) | **54.6 ns** (733 MB/s, 0 allocs) | **66.3 ns** (604 MB/s, 0 allocs) |
| `XOF/1024` | **136 ns** (7.53 GB/s, 0 allocs) | **458 ns** (2.24 GB/s, 0 allocs) |
| `XOF/65536` | **6.88 µs** (9.53 GB/s, 0 allocs) | **30.3 µs** (2.17 GB/s, 0 allocs) |
| `XOF/1MiB` | **46.6 µs** (22.5 GB/s, 15 allocs) | **300 µs** (3.50 GB/s, 15 allocs) |
| `lthash.Hash16.Add` (SIMD vs scalar) | **309 ns** vs 2.02 µs (**6.5×**, 0 allocs) | **1.01 µs** vs 1.98 µs (**2.0×**, 0 allocs) |
| `lthash.Hash16.AddWeighted` (SIMD vs scalar) | **295 ns** vs 2.17 µs (**7.4×**, 0 allocs) | **1.05 µs** vs 2.10 µs (**2.0×**, 0 allocs) |
| `lthash.Hash16.Combine` (SIMD vs scalar) | **23.1 ns** vs 143 ns (**6.2×**, 0 allocs) | **28.1 ns** vs 124 ns (**4.4×**, 0 allocs) |
| `lthash.Hash16.Checksum` (SIMD vs scalar) | **757 ns** vs 1.98 µs (**2.6×**, 0 allocs) | **1.87 µs** vs 2.00 µs (0 allocs) |
| `bao.EncodeAppend/group=0/outboard/1MiB` | **53.3 µs** (19.7 GB/s, 15 allocs) | **345 µs** (3.04 GB/s, 15 allocs) |
| `bao.EncodeAppend/group=4/outboard/1MiB` | **52.3 µs** (20.0 GB/s, 15 allocs) | **347 µs** (3.02 GB/s, 15 allocs) |
| `bao.VerifyBuf/group=0/combined/1MiB` | **56.9 µs** (18.4 GB/s, 15 allocs) | **349 µs** (3.01 GB/s, 15 allocs) |
| `bao.VerifyBuf/group=4/combined/1MiB` | **55.8 µs** (18.8 GB/s, 15 allocs) | **325 µs** (3.23 GB/s, 15 allocs) |
| `bao.Decode/group=4/outboard/1MiB` | **143 µs** (7.35 GB/s, 2 allocs) | **526 µs** (1.99 GB/s, 2 allocs) |
| `bao.ExtractSliceAt/outboard/bytes/4KiB` | **354 ns** (11.6 GB/s, 0 allocs) | **415 ns** (9.86 GB/s, 0 allocs) |
| `bao.VerifyChunkWithProof/16KiB` | **2.67 µs** (6.14 GB/s, 0 allocs) | **8.36 µs** (1.96 GB/s, 0 allocs) |
| `core.CompressBuffer` (16 KiB) | **2.03 µs** (8.08 GB/s, 0 allocs) | **7.81 µs** (2.10 GB/s, 0 allocs) |
| `core.CompressBlocks` (1 KiB XOF) | **146 ns** (7.04 GB/s, 0 allocs) | **481 ns** (2.13 GB/s, 0 allocs) |

### WebAssembly SIMD128 (`wasip1/wasm`, `wasmtime 46.0.1`, single-threaded)

| Benchmark | WASM SIMD128 (`GOEXPERIMENT=simd`) |
| --- | ---: |
| `Sum256/4KiB` | **2.51 µs** (1.52 GiB/s, 0 allocs) |
| `Sum256/16KiB` | **7.86 µs** (1.94 GiB/s, 0 allocs) |
| `Sum256/64KiB` | **29.7 µs** (2.05 GiB/s, 0 allocs) |
| `Sum256/1MiB` | **464 µs** (2.10 GiB/s, 0 allocs) |
| `XOF/1024` | **586 ns** (1.63 GiB/s, 0 allocs) |
| `bao.EncodeAppend/group=0/combined/16KiB` | **8.64 µs** (1.77 GiB/s, 0 allocs) |
| `bao.VerifyBuf/group=0/combined/16KiB` | **8.91 µs** (1.71 GiB/s, 0 allocs) |
| `lthash.Hash16.Add` (SIMD128 vs scalar) | **1.12 µs** vs 7.01 µs (**6.3×**, 0 allocs) |
| `lthash.Hash32.Combine` (SIMD128 vs scalar) | **54.2 ns** vs 482 ns (**8.9×**, 0 allocs) |

To reproduce benchmarks on your machine:

```sh
make bench-simd BENCH_COUNT=6
make bench-scalar BENCH_COUNT=6
```

## Development

```sh
make check   # fmt-check, modernize-check (go fix -diff), golangci-lint v2, vet, docs-check, check-deps, and test (SIMD + scalar)
make fix     # apply Go 1.27 modernization (go fix) and gofmt -s formatting
make ci      # check, race detector (both profiles), and 22-target cross-check (incl. riscv64 & big-endian s390x)
make fuzz    # run all 8 Fuzz targets (default FUZZTIME=10s per target)
make race    # go test -race (SIMD + scalar)
make bench   # run benchmarks with -benchmem
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for repository layout, SIMD dispatch,
and parallelism details, [CONTRIBUTING.md](CONTRIBUTING.md) for contribution
guidelines, and [SECURITY.md](SECURITY.md) for the security policy.

## License

Dual-licensed under the [Apache License 2.0](LICENSE-APACHE) and the
[MIT License](LICENSE-MIT).
