# Architecture

How `github.com/0xCarbon/blake3` is organized, how pure-Go SIMD dispatch and
parallel execution work, and how correctness and dependency invariants are
enforced.

## Layout

One Go module, `github.com/0xCarbon/blake3`, requiring Go 1.27.1+,
`CGO_ENABLED=0`, zero external dependencies, zero `unsafe`, and zero
hand-written assembly.

| Path | Role |
| --- | --- |
| `doc.go` | Root package overview and compile-time interface assertions |
| `blake3.go` | High-level API: `Sum256`, `Sum256Into`, `Sum256String`, `Sum256Threads`, `Sum512`, `Sum512Threads`, `KeyedSum256`, `KeyedSum512`, `DeriveKey`, slim `Hasher` (`~2.9 KiB`, `hash.Hash`, `io.StringWriter`, `io.ReaderFrom`), and stack-friendly `OutputReader` (`InitXOF`, `io.ReadSeeker`) |
| `marshal.go` | `Hasher.Clone` (`hash.Cloner`) and compact versioned binary state serialization (`MarshalBinary`, `AppendBinary`, `UnmarshalBinary`, `"b3h\x01"`) |
| `blake3_test.go` | Official BLAKE3 vectors, streaming/chunking parity, non-power-of-2 large tree tests, `Clone`/binary marshal/`ReadFrom`/`SetMaxThreads` tests, XOF seek/read tests, zero-alloc assertions, and benchmarks |
| `bao/bao.go` | BLAKE3 verified streaming (`Encode`, `EncodeBuf`, `EncodeAppend`, `Decode`, `VerifyBuf`, `ExtractSlice`, `VerifySlice`, `VerifySliceAppend`, `VerifyChunk`, `Options`) with fused 16-chunk SIMD subtree batching, zero-copy combined 16-chunk verification, and dynamic work-stealing parallel encode/verify |
| `bao/bao_test.go` | Official Bao golden vectors, chunk-group vectors, seekable slice extraction tests, combined every-offset corruption tests, parallel/truncation/corruption/overflow edge cases, zero-alloc assertions, and benchmarks |
| `guts/node.go` | Low-level BLAKE3 Merkle-tree types (`Node`, `ParentNode`, `TreeStack`, `Eigentrees`), single-buffer `CompressSlice`, and thread-capped parallel `CompressBuffers[Threads]` / `CompressEigentree[Threads]` |
| `guts/compress.go` | Shared compression API (`Compress`, `CompressNode`, `ChainingValue`, `CompressCV`, `Sum256Block[Into]`, `Sum256Chunk[Into]`, `Sum256Slice`, `Sum256Node`, `Sum512BlockInto`, `Sum512Node[Into]`, `CompressChunk`, `CompressBuffer`, `CompressChunks`, `CompressParents`, `CompressSubtree16[Combined]`, `CompressBlocks`, `CompressBlocksRun`) |
| `guts/compress_generic.go` | Pure-Go zero-spill scalar compression kernels used on non-SIMD builds, non-SIMD architectures, single-node ARM64 paths, and as the differential reference oracle in tests |
| `guts/compress_nosimd.go` | Build-tagged fallback (`!goexperiment.simd \|\| (!amd64 && !arm64 && !wasm)`) forwarding to the scalar kernels |
| `guts/compress_amd64_simd.go` | Go 1.27 `simd/archsimd` runtime dispatcher (`archsimd.X86`), AVX single-lane row kernels, AVX2 dual-pair 4-way and 15-YMM register-scheduled 8-way kernels, and fused AVX2 buffer/subtree paths |
| `guts/compress_amd64_avx512_simd.go` | Go 1.27 `simd/archsimd` AVX-512F/VL kernels using hardware `VPRORVD` rotations: 1-lane XMM, 2-lane YMM, 4-lane ZMM, 8-way YMM, 16-way ZMM, and fused AVX-512 buffer/subtree paths |
| `guts/compress_arm64_simd.go` | Go 1.27 `simd/archsimd` NEON kernels for `arm64`: unrolled 4-way chunks/parents/XOF blocks using pre-loaded `VUSHL` shifts and `VTBL` byte shuffles, fused buffer/subtree paths, and zero-spill scalar single-node paths |
| `guts/compress_wasm_simd.go` | Go 1.27 `simd/archsimd` SIMD128 kernels for `wasm` (`js/wasm` and `wasip1/wasm`, 4-way chunks/parents/blocks) |
| `guts/compress_test.go`, `guts/compress_amd64_test.go` | Differential tests pinning every SIMD tier and AVX-512 transpose table against the scalar oracle, plus low-level kernel benchmarks |
| `testdata/` | Official BLAKE3 test vectors (`vectors.json`) and Bao golden encodings (`bao-golden.bao`, `bao-golden.obao`) |
| `tools/checkdeps/` | Standard-library-only policy auditor enforcing zero external deps, zero `unsafe`/`cgo`/assembly, and `simd/archsimd` isolation across all shipped targets |

## SIMD Dispatch and Build Profiles

The module ships under two build profiles that produce bit-identical results:

| Profile | Target | Active Kernels | Width |
| --- | --- | --- | --- |
| `GOEXPERIMENT=simd` | `amd64` (AVX-512F+VL+BW) | `compress_amd64_avx512_simd.go` (`archsimd.X86.AVX512()`) | 16 chunks / 8+4+2 parents / 16 XOF blocks |
| `GOEXPERIMENT=simd` | `amd64` (AVX2) | `compress_amd64_simd.go` (`archsimd.X86.AVX2()`) | 8 chunks / 8+4+2 parents / 8 XOF blocks |
| `GOEXPERIMENT=simd` | `amd64` (AVX) | `compress_amd64_simd.go` (`archsimd.X86.AVX()`) | 1-node 4-wide row SIMD + direct `Sum256BlockInto`/`Sum256ChunkInto` |
| `GOEXPERIMENT=simd` | `arm64` | `compress_arm64_simd.go` (NEON) | 4 chunks / 4 parents / 4 XOF blocks + scalar single-node |
| `GOEXPERIMENT=simd` | `wasm` (`js`, `wasip1`) | `compress_wasm_simd.go` (SIMD128) | 4 chunks / 4 parents / 4 XOF blocks |
| `GOEXPERIMENT=simd` | other (`386`, `riscv64`, …) | `compress_nosimd.go` → `compress_generic.go` | Scalar |
| `GOEXPERIMENT=` | all architectures | `compress_nosimd.go` → `compress_generic.go` | Scalar |

### AMD64 AVX2 and AVX-512 Codegen Invariants

Several structural choices in `guts/compress_amd64_simd.go` and
`guts/compress_amd64_avx512_simd.go` are deliberate to keep Go 1.27's SSA
backend generating dense VEX/EVEX machine code:

- **15-YMM register-scheduled unrolled AVX2 kernels.** On AVX2 (15 usable YMM
  registers), `avx2Scratch` (pooled in `avx2ScratchPool`) places the `rot8`
  `VPSHUFB` mask at offset `0x00` (zero-displacement memory fold), explicit
  row-3 state slots `d[0..3]` right behind it (`disp8`), counter vectors,
  transposed messages `mv[0..15]`, and broadcasted XOF CVs `cv[0..7]`. Unrolling
  all 7 rounds in optimal column (`0,1,2,3`) → diagonal (`0,2,3,1`) order keeps
  `v0..v11`, `r16`, and the active `d` register live with zero compiler spills
  and zero schedule-table lookups.
- **Hardware `VPRORVD` rotations and 32-ZMM AVX-512 kernels.** In Go 1.27
  `simd/archsimd` on `amd64`, `RotateAllRight(imm)` is emulated as 3 shift/or
  instructions, whereas `RotateRight(vec)` lowers directly to single-cycle
  baseline AVX-512F/VL `VPRORVD`. Single-lane AVX-512 kernels keep all 7 rounds
  unrolled in 128-bit XMM registers (`initMsgRowAVX`/`permuteMsgRowAVX` +
  `VPRORVD`, avoiding double-pumped 512-bit `VPERMD` latency on Zen 4).
  Multi-lane 16-way ZMM kernels share a 1,536 B pooled `avx512Scratch` for
  chunk/parent hashing, while `compressBlocksRunAVX512` uses stack-local
  broadcasts and direct `store4x16HalfAVX512` stores to `out[:1024]` with zero
  pool traffic and zero 1 KiB by-value array copies.
- **Zero-STLF single-chunk and constant-stride multi-chunk loads.** Single-block
  (`Sum256BlockInto`, `Sum512BlockInto`) and single-chunk (`Sum256ChunkInto`)
  fast paths load pre-built constant `row3` vectors directly and store digests
  straight to `[32]byte`/`[64]byte` outputs, while multi-chunk transposes
  advance a single base slice (`p = p[BlockSize:]`) per block so both contiguous
  and Bao combined-mode offsets fold into constant displacements.
- **Fused buffer and Bao subtree pipelines.** Full 16 KiB buffers (`Sum256Slice`,
  `compressBufferFull`, `compressFullBuffersRange`, `CompressSubtree16`,
  `CompressSubtree16Combined`) reuse one pooled scratch per worker across chunk
  hashing and all parent tree levels with zero intermediate copies.
- **Pure SIMD128 WASM kernels.** `guts/compress_wasm_simd.go` performs 4×4
  transposes and 16-/8-bit rotates purely in SIMD128 registers via
  `Int8x16.LookupOrZero` (`i8x16.swizzle`) + `Or`, unrolls all 7 rounds inline,
  avoids staging copies on 2-/3-chunk and Bao combined lanes, and fuses 16 KiB
  subtrees through `reduceSubtree16Wasm`.

### ARM64 NEON and Scalar Codegen Invariants

- **Pre-loaded `VUSHL` shift vectors.** In Go 1.27 on `arm64`,
  `ShiftAllRight`/`ShiftAllLeft`/`RotateAllRight` expand to an 11-instruction
  GP-to-NEON broadcast sequence; preloading `shiftR12NEON`/`shiftL20NEON`/
  `shiftR7NEON`/`shiftL25NEON` for `Uint32x4.Shift` emits 3-instruction
  `VUSHL+VUSHL+VORR` rotations alongside 1-instruction `VTBL` byte shuffles for
  16- and 8-bit rotates. Unrolling all 7 rounds directly inside
  `compressChunks4SlicesNEON`, `compressParents4OutNEON`, and
  `compressBlocksRunNEON` eliminates per-block call overhead and keeps all 16
  state vectors plus masks inside the 32 NEON registers.
- **Zero-copy 2- and 3-chunk lanes.** `compressChunks` passes slice pointers
  directly into `compressChunks4SlicesNEON` without copying partial groups into
  a 4 KiB staging buffer.
- **Direct scalar single-node paths.** `compressRoundsGeneric` indexes
  `block[0..15]` directly (avoiding 16 extra live locals) and
  `sum256BlockIntoGeneric`/`sum256ChunkIntoGeneric` write directly to `[32]byte`
  output pointers, allowing ARM64 single-block hashing to leverage single-cycle
  hardware `RORW` and outrun ARMv8 SHA2 at 64 B.

## Parallelism and Memory Model

- **O(1)-alloc arbitrary-size eigentree fan-out.** `guts.TreeStack.PushBuffers`
  decomposes any multi-buffer input (power-of-2 or arbitrary length such as
  15 MiB or 100 MiB) into aligned power-of-2 eigentrees. Subtrees of 1 MiB and
  above run through `guts.CompressEigentree` using pooled cache-line-padded
  slots (`eigentreeSlotsPool`): smaller parallel trees where each worker owns
  one subtree dispatch statically with zero atomic contention, while larger
  trees split into up to 128 power-of-2 subtrees claimed dynamically via an
  atomic counter so non-power-of-2 and heterogeneous big.LITTLE CPUs achieve
  full utilization with O(1) auxiliary CV memory (zero O(N) CV slices). Small
  trailing batches (`<= 7` buffers) run serially on the stack with zero escapes.
- **Dynamic work-stealing in Bao.** `bao.EncodeAppend`/`EncodeBuf` and
  `bao.VerifyBuf` mirror `CompressEigentree`: inputs `>= 128 KiB` oversubscribe
  up to 128 subtrees (4× workers), using static dispatch when `subtrees <= workers`
  and dynamic atomic work-stealing when `subtrees > workers`, with
  cache-line-padded output CVs.
- **Runtime work-stealing + explicit concurrency caps (no background worker pools).**
  Parallel operations spawn short-lived goroutines on demand via Go's own
  work-stealing runtime scheduler rather than maintaining persistent background
  worker pools, guaranteeing zero goroutine leaks, zero lifecycle/shutdown
  state, and clean composition with `GOMAXPROCS` and container CPU quotas.
  High-concurrency servers that already parallelize across requests can cap or
  disable per-call fan-out via `Sum256Threads`, `Sum512Threads`,
  `Hasher.SetMaxThreads`, `OutputReader.SetMaxThreads`, and `bao.Options.MaxThreads`
  (`1` forces strictly serial zero-allocation execution at any input size).
- **Slim `Hasher` and stack-friendly `OutputReader`.** `Hasher` embeds a 54-slot
  `guts.TreeStack` (exact ceiling for $2^{64}$ bytes, with `Key`/`Counter`/`Flags`
  packed into the first cache line) and an inline 1 KiB `smallBuf`, keeping
  `sizeof(Hasher)` under 3 KiB (~6.3× smaller than an inline 16 KiB buffer).
  A 16 KiB `bigBuf` is allocated lazily only when unaligned streaming writes
  accumulate past 1 KiB; aligned `>= 16 KiB` writes bypass both buffers
  directly, and `Hasher.ReadFrom` reads in pooled 256 KiB batches so `io.Copy`
  automatically engages multi-core `CompressEigentree`. `Hasher.InitXOF`
  initializes a caller-owned `OutputReader` on the stack without zeroing its
  1 KiB output buffer.
- **Zero-allocation small/medium and buffer-reuse paths.** `Sum256`/`Sum512`/
  `KeyedSum256`/`KeyedSum512`/`Sum256String` up to 64 KiB, `DeriveKey`, `XOF`
  up to 64 KiB, `Hasher.Write`/`WriteString`/`AppendBinary`, `bao.EncodeAppend`
  up to 64 KiB (or any size with `MaxThreads: 1`), `bao.VerifyBuf` up to 64 KiB,
  `bao.VerifySliceAppend` (zero-closure stack `sliceVerifier`), and
  `bao.VerifyChunk` perform zero heap allocations.
- **Zero-copy Bao combined-mode 16-chunk subtree verification.** Complete
  16-chunk group=0 subtrees use fused `guts.CompressSubtree16` (outboard) and
  `guts.CompressSubtree16Combined` (combined), loading all 16 leaf chunks
  directly from the interleaved pre-order layout across AVX-512, AVX2, NEON,
  WASM SIMD128, and scalar backends without a 16 KiB staging copy. In
  `bao.Decode`, combined 16-chunk subtrees are read in a single `io.ReadFull`
  call and verified zero-copy before extracting payload bytes; on any mismatch or
  short read, `Decode` falls back to a strict top-down pre-order walk over the
  bytes already read so unverified data is never written to `dst` and
  `io.EOF` / `io.ErrUnexpectedEOF` boundaries match serial decoding exactly.

## Import Rules and Verification

- `guts` imports only the Go standard library (`simd/archsimd` strictly in
  `guts/*_simd.go`).
- `bao` imports only the Go standard library and `github.com/0xCarbon/blake3/guts`.
- `blake3` (root) imports only the Go standard library and
  `github.com/0xCarbon/blake3/guts`.
- `tools/checkdeps` enforces this policy across 18 `GOOS`/`GOARCH`/`GOEXPERIMENT`
  configurations (`make check-deps`).
- `make check` runs `fmt-check`, `modernize-check` (`go fix -diff` in both
  profiles), `golangci-lint` v2 (pinned in `tools/golangci-lint.mod`, verified
  across `amd64` SIMD/scalar, `arm64`, and `wasm`), `go vet`, `docs-check`,
  `check-deps`, and `go test` in both profiles; `make ci` adds `-race` and
  18-target `cross-check`; `make fuzz` runs all 5 differential and
  untrusted-input fuzz targets (`blake3`, `bao`, and `guts`).
