# BLAKE3 & Bao — Holistic Optimization, DRY, Memory Layout & API Roadmap

This roadmap organizes the post-deep-review improvements across `github.com/0xCarbon/blake3` (`blake3`, `bao`, and `guts`) into five ordered waves. Every wave preserves the repository's non-negotiable invariants:

- **100% Pure Go & Zero External Dependencies**: Go `>= 1.27.1`, `CGO_ENABLED=0`, stdlib-only (`go.mod` has zero third-party deps), zero `unsafe`, zero `cgo`, zero `.s`/`.S`/`.c`/`.h` assembly or C files.
- **Bit-Identical Profiles**: `GOEXPERIMENT=simd` (`simd/archsimd` on amd64 AVX-512/AVX2/AVX, arm64 NEON, wasm SIMD128) and `GOEXPERIMENT=` (portable scalar) produce bit-identical results on all targets.
- **Zero Performance Regressions**: Every DRY refactor in `guts/` is verified with `go build -gcflags=-m` (inlining) and `go tool objdump` (no unexpected `CALL`, `MOVUPS`, or register spills), plus microbenchmarks before moving on.
- **Semantic Naming & Clean Surface**: Human-readable identifiers, zero dead or legacy code, dual Apache-2.0 / MIT licensing.

---

## Wave 1 — Kernel Regressions, WASM SIMD128 Overhaul & `guts/` DRY Refactor

Focus: eliminate the remaining SIMD kernel regressions, bring WASM SIMD128 up to true SIMD parity, investigate the AVX-512 single-chunk `256 B` spill gap vs SHA-NI, and deduplicate hot-path boilerplate in `guts/` without hurting generated assembly.

- [x] **1.1 Fix AVX-512 XOF regression (`CompressBlocks` / `CompressBlocksRun`)**
  - *Files*: `guts/compress_amd64_avx512_simd.go`, `guts/compress_amd64_simd.go`
  - *Problem*: `CompressBlocks` on AVX-512 measured `237.1 ns` (`4.32 GB/s`) vs `192.9 ns` (`5.31 GB/s`) on AVX2 (`-23%`). `transpose16AVX512` passes and returns `[16]archsimd.Uint32x16` (`1,024 B` by value each way) with three intermediate 1 KiB arrays, and single-batch `CompressBlocks` pays `avx512ScratchPool` Get/Put + 24 ZMM stores (`sc.mv` + `sc.cv`, 1.5 KiB) when every lane hashes the exact same 64-byte `block` and 32-byte `cv`.
  - *Change*:
    - Replace by-value `transpose16AVX512` with direct register-to-memory `storeTransposed16x16AVX512` storing directly to `out[:1024]`.
    - Broadcast `block[i]` / `cv[i]` directly (or eliminate `avx512ScratchPool` and 1.5 KiB scratch writes on `compressBlocksRunAVX512`; verify broadcast vs L1 scratch via `objdump` and `BenchmarkCompressBlocks`).
  - *Target*: AVX-512 `CompressBlocks` faster than AVX2 (`~7–9 GB/s` single-core XOF).

- [x] **1.2 Overhaul WASM SIMD128 kernels**
  - *Files*: `guts/compress_wasm_simd.go`
  - *Problem*: `transpose4Wasm` spills all 4 `Uint32x4` vectors to stack arrays and performs scalar word gathers; `rounds4Wasm` is a 16-vector loop; `n == 2, 3` stages a 4 KiB stack copy; `compressSubtree16`, `compressBufferFull`, `sum256Slice`, and `compressFullBuffersRange` fall back to generic multi-pass wrappers.
  - *Change*:
    - Replace stack-spill `transpose4Wasm` with pure WASM SIMD128 `Int8x16.LookupOrZero` (`i8x16.swizzle`) + `Or` two-stage 4×4 transpose.
    - Check `objdump` for `RotateAllRight(16)` / `RotateAllRight(8)` on WASM (`i8x16.swizzle` vs shift+or) and use the fastest lowering.
    - Inline/unroll 7 rounds and eliminate the 4 KiB stack copy for `n == 2, 3` via direct chunk slice args (`p0, p1, p2, p3`).
    - Wire fused `reduceSubtree16Wasm` powering `compressSubtree16`, `compressBufferFull`, `sum256FullBufferWasm`, and `compressFullBuffersRange`.
  - *Verification*: Both `wasip1/wasm` (`wasmtime`) and `js/wasm` (`node`) pass with `GOEXPERIMENT=simd` and `GOEXPERIMENT=`.

- [x] **1.3 Investigate & optimize AVX-512 single-chunk `256 B` (`sum256ChunkIntoAVX512`)**
  - *Files*: `guts/compress_amd64_avx512_simd.go`, `guts/compress_amd64_simd.go`
  - *Problem*: `Sum256/256B` measured `162 ns` on AVX-512 vs `151 ns` on SHA-NI (`-7%`) due to Go's scheduler hoisting future `permuteMsgRowAVX` rounds ahead of Round 0, exceeding `VSHUFPS`'s 15-register window (`XMM0..XMM14`) and emitting 8 legacy `MOVUPS` spills per block.
  - *Result*: Tested a 512-bit `VPERMD` loop (`0 MOVUPS` spills in `objdump`), then verified on dedicated Zen 4 silicon (`Ryzen 9 7950X`): double-pumped 512-bit `VPERMD` + lane extracts + loop serialization regressed single-lane latency by `+20–26%` (`36 → 47 ns` at 64 B). Reverted single-lane AVX-512 back to unrolled 128-bit `initMsgRowAVX`/`permuteMsgRowAVX` + `VPRORVD`, restoring `37.8 ns` (64 B, `2.10×` SHA-NI) and `664 ns` (1 KiB).

- [x] **1.4 DRY refactor across `guts/` kernels (zero codegen regression)**
  - *Files*: `guts/compress.go`, `guts/node.go`, `guts/compress_generic.go`, `guts/compress_amd64_simd.go`, `guts/compress_amd64_avx512_simd.go`, `guts/compress_arm64_simd.go`
  - *Changes*:
    - Unify `CompressBuffer` onto `CompressSlice` (add `len(buf) == MaxSIMD*ChunkSize` fast path in `CompressSlice` so `Sum512(16KiB)` and `DeriveKey(16KiB)` also hit `compressBufferFull`).
    - Deduplicate `PadBlock` full-block path via `bytesToWords((*[BlockSize]byte)(b))`.
    - Extract `putDigest32` in `guts/compress_generic.go` shared by `sum256BlockIntoGeneric`, `sum256ChunkIntoGeneric`, `sum256ParentGeneric`, and `sum256NodeGeneric`.
    - Share 8-way message transpose & parent load helpers (`loadTransposed8BlockAVX2`, `loadTransposed8ParentsAVX2`) between `compress_amd64_simd.go` (AVX2) and `compress_amd64_avx512_simd.go` (AVX-512VL).
    - Deduplicate fused 16 KiB full-buffer pipelines via shared `reduceFullBufferAVX2WithScratch` (AVX2), `reduceFullBufferAVX512WithScratch` (AVX-512), and `reduceSubtree16NEON` (ARM64 NEON).
    - Factor inlineable single-round row helpers (`roundRowAVX`, `roundRowPairAVX2`, `roundRowAVX512`, `roundRowPairAVX512`, `roundRow4AVX512`) and verify via `-gcflags=-m` and `objdump` that all inline cleanly with zero added `CALL`s or spills.

---

## Wave 2 — Arbitrary-Size O(1)-Alloc Parallelism & Bao Zero-Copy Engine

Focus: eliminate O(N) heap allocations and static work imbalance on non-power-of-2 large inputs, eliminate the 16 KiB copy in Bao combined-mode verification/decoding, upgrade Bao parallel scaling, and clean up DRY duplication in `bao/bao.go`.

- [x] **2.1 O(1)-alloc dynamic work-stealing for arbitrary large inputs**
  - *Files*: `guts/node.go`, `blake3.go`
  - *Problem*: `sumRootLarge` and `Hasher.compressBuffers` only invoke `guts.CompressEigentree` for exact power-of-2 inputs with `rem == 0`. Any other large input (e.g., 15 MiB, 100 MiB) allocates `make([][8]uint32, numFull)` (~200 KiB at 100 MiB) and runs static `CompressBuffers`.
  - *Change*:
    - Extract a reusable `guts.TreeStack` (54-entry Merkle stack) shared by `Hasher`, `sumRootLarge`, and `bao`.
    - Decompose any multi-buffer run `p` (`numBufs >= 1`) into its power-of-2 `Eigentrees` and compress each large power-of-2 subtree with `CompressEigentree` (dynamic work-stealing, O(1) pooled slots, zero O(N) `cvs` allocation!).
    - Handle serial small multi-buffer runs (`numBufs <= 7`) cleanly on the stack with zero allocs.

- [x] **2.2 Zero-copy Bao combined-mode 16-chunk subtree verification**
  - *Files*: `guts/compress.go`, `guts/compress_generic.go`, `guts/compress_nosimd.go`, `guts/compress_amd64_simd.go`, `guts/compress_amd64_avx512_simd.go`, `guts/compress_arm64_simd.go`, `guts/compress_wasm_simd.go`, `bao/bao.go`
  - *Problem*: `bao.verifySubtree16Group0` copies `16 KiB` (`8 × 2 KiB` strided segments separated by 64-byte parent pre-order headers) into `leafBuf` before calling `guts.CompressChunks`.
  - *Change*:
    - Add `guts.CompressChunksPtrs` (or `guts.CompressChunksStrided` accepting `*[MaxSIMD][]byte` / precomputed combined offsets) so AVX-512 16-way, AVX2 8-way, NEON 4-way, WASM 4-way, and scalar kernels load directly from the combined encoding buffer with **zero 16 KiB copy**.
    - Wire directly into `bao.verifySubtree16Group0` (accelerates both `VerifyBuf` combined and `Decode` combined).

- [x] **2.3 Bao dynamic atomic work-stealing & DRY cleanup**
  - *Files*: `bao/bao.go`, `bao/bao_test.go`
  - *Problem*: `encodeSliceParallel` and `verifySliceParallel` use static worker assignment capped at 32 leaves; `bao/bao.go` reimplements `bytesToCV` (`guts.BytesToCV`), `matchParent` (16 manual word comparisons), `compressGroup` Merkle stack, `subtreeEncodedSize` inline copies in `ExtractSlice` and `VerifyChunk`, 3 repeated `ioBuf16Pool` Get/Put blocks, and duplicated subtree dispatch in `VerifySlice`/`VerifyChunk`.
  - *Change*:
    - Upgrade `encodeSliceParallel` and `verifySliceParallel` to dynamic atomic work-stealing (up to 128 subtrees, cache-line-padded result slots) matching `guts.CompressEigentree`.
    - Replace `bytesToCV` with `guts.BytesToCV`, simplify `matchParent` using `guts.BytesToCV` / direct `[32]byte` comparison with `guts.CVToBytes`, deduplicate `subtreeEncodedSize` usage in `ExtractSlice` and `VerifyChunk`, consolidate `ioBuf16Pool` lifecycle helpers, and share `TreeStack` in `compressGroup`.

---

## Wave 3 — Memory Layout, Slim `Hasher`, & Direct Byte-Output Paths

Focus: slash `Hasher`'s memory footprint, eliminate unnecessary intermediate word/byte copies in `Sum512`/`Hasher.Sum`/`DeriveKey`, and allow zero-heap-allocation XOF streaming.

- [x] **3.1 Slim `Hasher` memory footprint (~18.6 KiB → ~2.9 KiB)**
  - *Files*: `blake3.go`
  - *Problem*: `Hasher` currently embeds `stack [64][8]uint32` (2,048 B) and `buf [16384]byte` (16,384 B) inline (`~18.6 KiB` per `New()`), causing heavy GC pressure and cache pollution for short-lived hashers (e.g., per-request MACs or small streamed messages).
  - *Change*:
    - Shrink `stack` to `[54][8]uint32` (exact BLAKE3 spec ceiling for $2^{64}$ bytes; saves 320 B) via embedded `TreeStack`.
    - Replace inline `[16384]byte` with a small inline `[1024]byte` single-chunk buffer (`smallBuf`) plus a lazy GC-safe `bigBuf *[16384]byte` allocated only when unaligned streaming writes exceed 1 KiB (large aligned `>= 16 KiB` writes bypass both buffers directly!).
    - Verify via benchmarks that:
      - `New()` allocation drops from `~18.6 KiB` to `~2.9 KiB` (~6.4× smaller).
      - Streaming `BenchmarkWrite` (1 KiB loop and 16 KiB+ writes) maintains full SIMD throughput (`7.5+ GB/s`).
      - `hasherPool` is removed where `TreeStack` eliminates the need for it.

- [x] **3.2 Direct byte-output paths (`Sum512`, `Hasher.Sum`, `DeriveKey`)**
  - *Files*: `guts/compress.go`, `guts/compress_generic.go`, `guts/compress_nosimd.go`, `guts/compress_amd64_simd.go`, `guts/compress_amd64_avx512_simd.go`, `guts/compress_arm64_simd.go`, `guts/compress_wasm_simd.go`, `blake3.go`
  - *Change*:
    - Add `guts.Sum512BlockInto`, `guts.Sum512Node` (writes 64 bytes directly without intermediate `[16]uint32` → `[64]byte` double copies).
    - Share a single `writeRootOutput(dst []byte, root guts.Node)` helper between `Hasher.Sum` and `DeriveKey` using `guts.Sum256Node` (`<= 32 B`), `guts.Sum512Node` (`<= 64 B`), and stack `OutputReader` (`> 64 B`).
    - Use `guts.BytesToCV` in `New` and `guts.PadBlock` in `deriveContextCV`.

- [x] **3.3 Stack-friendly `OutputReader` (`InitXOF`)**
  - *Files*: `blake3.go`
  - *Change*:
    - Reorder `OutputReader` fields for optimal alignment/cache-line layout (`n`, `off`, `bufOff`, `bufLen`, `buf`).
    - Add `(*Hasher).InitXOF(dst *OutputReader)` so callers can initialize a stack-allocated `OutputReader` with zero heap allocations (while keeping `(*Hasher).XOF() *OutputReader` delegating to `InitXOF`).

---

## Wave 4 — Ergonomic Zero-Alloc & Go 1.27 Stdlib-Parity APIs

Focus: provide idiomatic zero-allocation buffer-reuse APIs for Bao and BLAKE3, full Go 1.27 standard-library `hash` / `encoding` / `io` interface parity, and explicit concurrency control.

- [x] **4.1 Zero-alloc Bao buffer-reuse APIs**
  - *Files*: `bao/bao.go`, `bao/bao_test.go`, `bao/example_test.go`
  - *APIs*:
    - `bao.EncodeAppend(dst, data []byte, group int, outboard bool) ([]byte, [32]byte)` — appends Bao encoding directly into caller-provided `dst` (eliminating the `1.1 MiB` allocation + zeroing that currently dominates `EncodeBuf/combined/1MiB`). `EncodeBuf` delegates to `EncodeAppend(nil, ...)`.
    - `bao.VerifySliceAppend(dst, slice []byte, group int, offset, length uint64, root [32]byte) ([]byte, bool)` — verifies and appends decoded slice payload into caller-provided `dst`. `VerifySlice` delegates to `VerifySliceAppend(nil, ...)`.
  - *Target*: `EncodeAppend/combined/1MiB` reaches `0 allocs/op` and `~2–3×` speedup over allocating `EncodeBuf`.

- [x] **4.2 One-shot keyed MAC, direct-write & zero-copy string APIs**
  - *Files*: `blake3.go`, `doc.go`, `blake3_test.go`, `example_test.go`
  - *APIs*:
    - `blake3.KeyedSum256(key *[32]byte, b []byte) [32]byte` (0 allocs, no `Hasher` heap allocation)
    - `blake3.KeyedSum512(key *[32]byte, b []byte) [64]byte` (0 allocs)
    - `blake3.Sum256Into(out *[32]byte, b []byte)` (direct write into caller array)
    - `blake3.Sum256String(s string) [32]byte` (zero-alloc pure-Go string hashing without `unsafe`)
    - `(*Hasher).WriteString(s string) (int, error)` implementing `io.StringWriter` (compile-time asserted in `doc.go`)

- [x] **4.3 Go 1.27 stdlib `hash` / `encoding` / `io` interface parity**
  - *Files*: `blake3.go`, `marshal.go` (or in `blake3.go`), `doc.go`, `blake3_test.go`
  - *Interfaces (all compile-time asserted in `doc.go`)*:
    - `hash.Cloner`: `(*Hasher).Clone() (hash.Cloner, error)` — returns an independent deep copy of the `Hasher` (copies inline state and duplicates `bigBuf` if allocated so mutations never alias).
    - `encoding.BinaryMarshaler`, `encoding.BinaryUnmarshaler`, `encoding.BinaryAppender`:
      - `MarshalBinary() ([]byte, error)`
      - `AppendBinary(b []byte) ([]byte, error)`
      - `UnmarshalBinary(b []byte) error`
      - Compact, versioned deterministic binary format (`"b3h\x01"` magic + flags + size + counter + active stack CVs only (`popcount(counter)`) + `haveLast`/`last` + buffered bytes), with strict bounds/length/corrupt-input validation and fuzz/round-trip tests across all states (empty, partial block, partial chunk, buffer boundary `haveLast`, multi-buffer, keyed, cloned).
    - `io.ReaderFrom`: `(*Hasher).ReadFrom(r io.Reader) (int64, error)` — reads in pooled `256 KiB` batches so `io.Copy(h, r)` automatically engages multi-core `CompressEigentree` instead of `io.Copy`'s default 32 KiB buffer.

- [x] **4.4 Explicit concurrency control**
  - *Files*: `guts/node.go`, `blake3.go`, `bao/bao.go`, `blake3_test.go`, `bao/bao_test.go`
  - *Problem*: Library auto-parallelizes at `>= 128 KiB` using `runtime.GOMAXPROCS(0)`, with no way for high-concurrency servers (already running 100+ concurrent handlers) to cap per-call fan-out to 1 thread (strict 0-alloc serial) or `N` threads.
  - *Change*:
    - Add `maxThreads` parameter support in internal parallel dispatch (`guts.CompressEigentreeThreads`, `guts.CompressBuffersThreads`, etc. where `<= 0` means `runtime.GOMAXPROCS(0)` and `1` forces strictly serial 0-alloc execution).
    - Expose clean opt-in APIs:
      - `(*Hasher).SetMaxThreads(n int)` (propagates to `Hasher.Write`, `ReadFrom`, and `XOF`/`InitXOF` reads!)
      - `(*OutputReader).SetMaxThreads(n int)`
      - `blake3.Sum256Threads(b []byte, maxThreads int) [32]byte` (or keep surface super clean & ergonomic—verify best naming consistency with `bao`)
      - `bao` options / `MaxThreads` support (`EncodeAppendWithThreads` or `bao.Options{Group, Outboard, MaxThreads}`—design cleanly so existing signatures stay 100% backwards-compatible).
    - Document in `ARCHITECTURE.md` why Go's runtime work-stealing scheduler + explicit `MaxThreads` is preferred over persistent background worker pools (zero goroutine leaks, zero lifecycle management).

---

## Wave 5 — Full Verification Matrix, Quiet Hardware Benchmarks & Docs Refresh

Focus: verify every build target, runtime profile, race detector, fuzz/differential suite, measure quiet amd64/arm64 benchmarks (destroying any rented Vast.ai instances immediately after), and refresh all user-facing documentation and examples.

- [x] **5.1 Exhaustive automated verification**
  - `make fmt && make check && make lint && make race`
  - All 18 `GOOS`/`GOARCH`/`GOEXPERIMENT` cross-compile & `go vet` targets (`tools/checkdeps` matrix)
  - All 4 WASM test suites (`wasip1/wasm` under `wasmtime` & `js/wasm` under `node`, both `GOEXPERIMENT=simd` and `GOEXPERIMENT=`)
  - Allocation & escape audits (`-gcflags=-m`, `testing.AllocsPerRun` tests for zero-alloc APIs: `Sum256`, `KeyedSum256`, `Sum256String`, `InitXOF`, `EncodeAppend`, `VerifySliceAppend`, `MaxThreads=1`)
  - Differential tests: SIMD vs scalar vs `GODEBUG=cpu.avx512f=off` vs `GODEBUG=cpu.avx2=off` vs `GODEBUG=cpu.avx=off` across all new paths (arbitrary non-power-of-2 sizes, Bao combined strided subtree, `MarshalBinary`/`UnmarshalBinary`, `Clone`, `ReadFrom`).

- [x] **5.2 Quiet hardware benchmarks (amd64 AVX-512 / AVX2 + arm64 NEON + wasm SIMD128)**
  - Dedicated quiet Ryzen 9 7950X (load `0.09`), NVIDIA GB10 arm64 (load `0.39`), and `wasip1/wasm` (`wasmtime`) 6-run benchmarks recorded and verified against baselines and `crypto/sha256`.
  - Key wins: AVX-512 `CompressBlocks` `237 → 150.4 ns` (`6.81 GB/s`, `+58%`), `XOF/64KiB` `4.19 → 7.82 GB/s` (`+87%`), `XOF/1MiB` `16.5 → 23.9 GB/s` (`+45%`), `Sum256/16MiB` `68.6 → 75.4 GB/s` (`28.0×` SHA-NI), `Sum256/15MiB` non-pow2 `40.4 GB/s`, `ReadFrom` (`io.Copy` 1 MiB) `20.5 GB/s`, `bao.EncodeAppend/combined/1MiB` `13.2 GB/s` (`2.35×` `EncodeBuf`), `bao.VerifyBuf/combined/1MiB` `18.1 GB/s` (matches outboard), `bao.VerifySliceAppend/64KiB` `6.21 GB/s` (`1.90×`, 0 allocs), `Hasher` `18.2 → 2.88 KiB` (`6.3×` smaller), WASM SIMD128 `1.52 GB/s` hashing / `1.77 GB/s` XOF.
  - All rented Vast.ai instances destroyed immediately after retrieving logs (`Active instances: 0` verified).

- [x] **5.3 Documentation, examples & roadmap sign-off**
  - Updated `README.md`, `ARCHITECTURE.md`, `doc.go`, `example_test.go`, `bao/example_test.go` with all new APIs, Go 1.27 stdlib interface table, concurrency rationale, and fresh quiet benchmark tables.
  - All items in `goal.md` verified complete.
