# Architecture

How `github.com/0xCarbon/blake3` is organized, how pure-Go SIMD dispatch and
parallel execution work, and how correctness and dependency invariants are
enforced.

## Layout

One Go module, `github.com/0xCarbon/blake3`, requiring Go 1.27.5+,
`CGO_ENABLED=0`, zero external dependencies, zero `unsafe`, and zero
hand-written assembly.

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

| Path | Role |
| --- | --- |
| `doc.go` | Root package overview and compile-time interface assertions |
| `blake3.go` | High-level API: `Sum256`, `Sum256Into`, `Sum256String`, `Sum256Threads`, `Sum512`, `Sum512Threads`, `KeyedSum256`, `KeyedSum512`, `DeriveKey`, slim `Hasher` (`< 3 KiB`, `hash.Hash`, `io.StringWriter`, adaptive `io.ReaderFrom`), and stack-friendly `OutputReader` (`InitXOF`, `io.ReadSeeker`, dynamic work-stealing parallel XOF) |
| `derive.go` | Unified direct-CV pipeline (`sum256CVInto`, `sum512CVInto`, `sumXOFCV`) and reusable immutable `KeyDeriver` (`NewKeyDeriver`, `Derive`, `Derive32`, `DeriveParts`, `NewHasher`) |
| `marshal.go` | `Hasher.Clone` (`hash.Cloner`) and compact versioned binary state serialization (`MarshalBinary`, `AppendBinary`, `UnmarshalBinary`, `"b3h\x01"`) across unkeyed, keyed, and derive-key modes |
| `blake3_test.go`, `fuzz_test.go`, `example_test.go` | Official BLAKE3 vectors, streaming/chunking parity, non-power-of-2 large tree tests, `KeyDeriver` parity/concurrency/zero-alloc tests, `Clone`/marshal/`ReadFrom`/`SetMaxThreads` tests, XOF seek/read tests, fuzz targets, examples, and benchmarks |
| `core/node.go`, `core/parallel_threshold_*.go` | Exported low-level BLAKE3 Merkle-tree types (`Node`, `ParentNode`, cache-line-aligned `TreeStack`, `Eigentrees`), vectorized `MergeEigentree`, single-buffer `CompressSlice`, unified single-barrier parallel `CompressRoot` / `CompressTree` / `PushBuffers[Threads]` / `FinalizeTailBuffers[Threads]`, and build-tagged parallel task granularity (`minParallelBufs = 8` everywhere; `minBufsPerWorker = 2` on `arm64`, `4` otherwise) |
| `core/compress.go` | Shared `msgSchedule [7][16]uint8` and compression API (`Compress`, `CompressNode`, `ChainingValue`, `CompressCVBlock`, `Sum256Block[CV\|KeyBytes]Into`, `Sum256Chunk[CV\|KeyBytes]Into`, `Sum256Slice`, `Sum256Node`, `Sum512Block[CV\|KeyBytes]Into`, `Sum512Node[Into]`, `CompressChunk`, `CompressChunks`, `CompressParents`, `CompressSubtree16[Combined]`, `CompressBlocks`, `CompressBlocksN`, `CompressBlocksRun`) |
| `core/xof_acc.go`, `core/xof_acc_*.go` | Fused XOF-into-state accumulation (`CompressBlocksAcc`, `XOFAccOp`) expanding 16-/8-/4-block XOF runs directly into `[2048]byte` lane accumulators on AVX-512, AVX2, AVX, NEON, WASM SIMD128, and scalar without intermediate stack-buffer round-trips |
| `core/compress_generic.go` | Pure-Go zero-spill scalar compression kernels used on non-SIMD builds, non-SIMD architectures, single-node ARM64 paths, and as the differential reference oracle in tests |
| `core/compress_nosimd.go` | Build-tagged fallback (`!goexperiment.simd \|\| (!amd64 && !arm64 && !wasm)`) forwarding to the scalar kernels |
| `core/compress_4way_simd.go` | Shared 4-way SIMD orchestration (`(arm64 \|\| wasm) && goexperiment.simd`) for chunk/parent/2-buffer/Bao-subtree batching |
| `core/compress_amd64_simd.go` | Go 1.27 `simd/archsimd` runtime dispatcher (`archsimd.X86`), AVX single-lane row kernels (including `compressParentCVAVX` and `compressBlocksRunAVX` wired for AVX-only CPUs), AVX2 dual-pair 4-way and 15-YMM register-scheduled 8-way kernels, direct `LoadUint8x16` key-byte loaders, and fused AVX2 buffer/subtree paths |
| `core/compress_amd64_avx512_simd.go` | Go 1.27 `simd/archsimd` AVX-512F/VL kernels using hardware `VPRORVD` rotations: 1-lane XMM (with direct `LoadUint8x16` key-byte loading), 2-lane YMM, 4-lane ZMM, low-spill 16-way ZMM (`rounds16AVX512` + stack-allocated `avx512Scratch`), 4-buffer ZMM parent batching (`compressParents16AVX512`), and fused AVX-512 buffer/subtree paths |
| `core/compress_arm64_simd.go` | Go 1.27 `simd/archsimd` NEON kernels for `arm64`: 0-spill 7-round `rounds4NEON` 4-way chunks/parents/XOF blocks using pre-loaded `VUSHL` shifts and `VTBL` byte shuffles, plus zero-spill scalar single-node paths |
| `core/compress_wasm_simd.go` | Go 1.27 `simd/archsimd` SIMD128 kernels for `wasm` (`js/wasm` and `wasip1/wasm`, 4-way chunks/parents/blocks) |
| `core/compress_test.go`, `core/compress_amd64_test.go`, `core/fuzz_test.go` | Differential tests pinning every SIMD tier, direct-CV kernel, and `CompressBlocksN` against the scalar oracle, plus fuzzing and kernel benchmarks |
| `bao/bao.go`, `bao/slice_at.go` | BLAKE3 verified streaming (`Encode`, `EncodeBuf`, `EncodeAppend`, `Decode`, `VerifyBuf`, `ExtractSlice`, `VerifySlice`, `VerifySliceAppend`, `VerifyChunk`, `Options`) and O(log N) random-access range proofs (`SliceOutboardRanges[Append]`, `SliceDataRange`, `ExtractSliceAt`, `VerifyChunkWithProof`) sharing one overflow-hardened tree-geometry engine, compact `subtreeLevels`, single-read 16-chunk outboard/combined `Decode`, and pooled parallel state |
| `bao/bao_test.go`, `bao/fuzz_test.go`, `bao/example_test.go` | Official Bao golden vectors, chunk-group vectors, O(log N) `ReaderAt` I/O proofs, empty/zero-length root-auth and overflow regression tests, fuzz targets (`FuzzBao*`, `FuzzExtractSliceAtParity`), examples, and benchmarks |
| `lthash/lthash.go`, `lthash/batch.go`, `lthash/doc.go`, `lthash/vec_*.go` | Homomorphic multiset / Z-set hashing (`Hash16` / `Hash32`) over a shared `ltCore` (`[2048]byte` canonical little-endian state, variant-domain-separated `Checksum`, secret-free 2056-byte `"b3lt\x01"` wire format, `NewItemHasher` streaming parity, fused `core.CompressBlocksAcc` item accumulation, and parallel bulk ingestion `AddBatch` / `RemoveBatch` / `AddWeightedBatch` with `WeightedItem` and `SetMaxThreads`) with `simd/archsimd` vector accumulators (AMD64 AVX-512/AVX2/AVX, ARM64 NEON `VMLA`, WASM SIMD128) and endian-independent SWAR/scalar fallback |
| `lthash/lthash_test.go`, `lthash/fuzz_test.go`, `lthash/example_test.go` | Algebraic/domain/wire-format/zero-alloc tests, SIMD-vs-scalar differential tests, fuzz targets (`FuzzLtHashOps`, `FuzzLtHashUnmarshalBinary`), examples, and benchmarks |
| `internal/parallel/` | Strictly internal concurrency and cache-line padding helpers (`ResolveWorkers`, `ClampMaxThreads`, `PaddedCV`) shared across `core`, `blake3`, and `bao` |
| `testdata/` | Official BLAKE3 test vectors (`vectors.json`) and Bao golden encodings (`bao-golden.bao`, `bao-golden.obao`) |
| `tools/checkdeps/` | Standard-library-only policy auditor enforcing zero external deps, zero `unsafe`/`cgo`/assembly, and `simd/archsimd` isolation across 20 shipped target configurations |

## SIMD Dispatch and Build Profiles

The module ships under two build profiles that produce bit-identical results on
little- and big-endian architectures:

| Profile | Target | Active Kernels | Width |
| --- | --- | --- | --- |
| `GOEXPERIMENT=simd` | `amd64` (AVX-512F+VL+BW) | `core/compress_amd64_avx512_simd.go`, `lthash/vec_amd64_simd.go` | 16 chunks / 16+4 parents / 16 XOF blocks / 512-bit ZMM accumulators |
| `GOEXPERIMENT=simd` | `amd64` (AVX2) | `core/compress_amd64_simd.go`, `lthash/vec_amd64_simd.go` | 8 chunks / 8+4+2 parents / 8 XOF blocks / 256-bit YMM accumulators |
| `GOEXPERIMENT=simd` | `amd64` (AVX) | `core/compress_amd64_simd.go`, `core/xof_acc_amd64_simd.go`, `lthash/vec_amd64_simd.go` | 1-node 4-wide row SIMD + AVX parents & XOF runs + direct-CV/key-byte block/chunk / 128-bit XMM accumulators |
| `GOEXPERIMENT=simd` | `arm64` | `core/compress_arm64_simd.go`, `core/compress_4way_simd.go`, `lthash/vec_arm64_simd.go` | 4 chunks / 4 parents / 4 XOF blocks + NEON `VMLA` accumulators |
| `GOEXPERIMENT=simd` | `wasm` (`js`, `wasip1`) | `core/compress_wasm_simd.go`, `core/compress_4way_simd.go`, `lthash/vec_wasm_simd.go` | 4 chunks / 4 parents / 4 XOF blocks + SIMD128 accumulators |
| `GOEXPERIMENT=simd` | other (`386`, `arm`, `riscv64`, `s390x`, …) | `*_nosimd.go` → `*_generic.go` | Portable little-endian scalar / SWAR |
| `GOEXPERIMENT=` | all architectures | `*_nosimd.go` → `*_generic.go` | Portable little-endian scalar / SWAR |

### AMD64 AVX-512 and AVX2 Codegen Invariants

Several structural choices in `core/compress_amd64_avx512_simd.go` and
`core/compress_amd64_simd.go` keep Go 1.27's SSA backend generating dense
EVEX/VEX machine code with zero unintended register spills:

- **Stack-allocated `avx512Scratch` and minimal-spill 16-way AVX-512 ZMM core.**
  All 6 AVX-512 callers stack-allocate `avx512Scratch` (1,024 B, zero heap
  escapes, removing `sync.Pool` overhead). Inlining the 2-half 16-way transpose
  directly inside the 16-block loop eliminates 32 non-inlined caller-save
  `CALL`s per 16 KiB, and splitting contiguous vs combined Bao chunk loops
  removes per-block branching. One shared 7-round `for r := range 7` loop over
  `core.msgSchedule` breaks cross-round SSA CSE of `mv[0..15]`, keeping all 16
  state ZMMs + rotation masks resident inside 32 ZMM registers with 0 inner-loop
  spills (4 outer-loop ZMM SP ops total, down from ~18) and folded L1 `VPADDD`
  loads.
- **Avoiding the 15-YMM VEX register trap on AVX-512VL.** Because Go 1.27 lowers
  256-bit `Uint32x8` ops to VEX (`Y0..Y14`), AVX-512 parent reductions use
  0-spill 512-bit ZMM `compressParents16AVX512` (batching 4×16 KiB = 64 KiB
  buffers across 6 full-width ZMM parent calls) and `compressParents4OutAVX512`.
- **Hardware `VPRORVD` rotations, direct key-byte loads, and fused XOF-accumulate.**
  Single-lane AVX-512/AVX kernels keep all 7 rounds unrolled in 128-bit XMM
  registers (`RotateRight(vec)` → `VPRORVD` on AVX-512) and serve unkeyed
  (`Sum256BlockInto`/`Sum256ChunkInto`), arbitrary-CV
  (`Sum256BlockCVInto`, `Sum512BlockCVInto`, `Sum256ChunkCVInto`,
  `CompressCVBlock`), and direct `LoadUint8x16` key-byte
  (`Sum256BlockKeyBytesInto`, `Sum512BlockKeyBytesInto`,
  `Sum256ChunkKeyBytesInto`) entry points with zero `PadBlock`/`Node` copies.
  `core/xof_acc_amd64_simd.go` expands 16-block (AVX-512) and 8-block (AVX2)
  XOF runs directly into `[2048]byte` LtHash state without round-tripping
  through a temporary stack buffer.
- **Small-XOF fast path (`CompressBlocksN`).** XOF outputs between 65 and
  1,023 bytes run only the required 2–15 blocks via 2-/4-way SIMD rather than
  wasting a full 16-block batch.
- **15-YMM register-scheduled AVX2 kernels.** `avx2Scratch` places the `rot8`
  `VPSHUFB` mask at offset `0x00` (zero-displacement fold) and row-3 state slots
  `d[0..3]` at `disp8` behind it so 8-way AVX2 chunks, parents, and XOF blocks
  avoid spill thrashing.

### ARM64 NEON, WASM SIMD128, and Scalar Codegen Invariants

- **Shared 4-way orchestration (`core/compress_4way_simd.go`).** ARM64 NEON and
  WASM SIMD128 share one 4-way dispatch, 2-buffer parent batching, and Bao
  subtree glue layer, leaving each ISA file with only its 3 core 4-way kernels.
- **Zero-spill NEON 7-round loop (`rounds4NEON`).** Iterating `for r := range 7`
  over `msgSchedule` with pre-loaded `VUSHL` shift vectors and `VTBL` byte
  shuffles breaks cross-round SSA CSE of `mv[0..15]`, dropping per-block NEON
  `FMOVQ` stack spills from 110–120 down to ~0.
- **Pure SIMD128 WASM kernels.** `core/compress_wasm_simd.go` performs 4×4
  transposes and 16-/8-bit rotates purely in SIMD128 registers via
  `Int8x16.LookupOrZero` (`i8x16.swizzle`) + `Or`, eliminating staging copies on
  2-/3-chunk and Bao combined lanes.
- **Direct scalar single-node paths & SWAR LtHash fallback.**
  `compressRoundsGeneric` indexes `block[0..15]` directly for single-cycle
  hardware `RORW`, and `lthash/vec_generic.go` uses endian-independent
  little-endian SWAR (`uint64`) lane arithmetic so scalar builds produce
  bit-identical results on big-endian `s390x`.

## Parallelism and Memory Model

- **Unified single-barrier parallel tree engine (`core/node.go`, `core/parallel_threshold_*.go`).**
  `CompressRoot`, `CompressTree`, `PushBuffersThreads`, and
  `FinalizeTailBuffersThreads` share one eigentree-range scheduler: inputs
  below `minParallelBufs = 8` (`<= 64 KiB`) run serially with `0 allocs/op` on
  all architectures, while any `numBufs >= 8` (power-of-2 or arbitrary length
  such as 3 MiB or 15 MiB) is partitioned into `<= 128` aligned power-of-2
  tasks down to `minBufsPerWorker` buffers per worker (`2` = 32 KiB on `arm64`
  for finer load balance across heterogeneous cores, `4` = 64 KiB elsewhere),
  executed in **one** hybrid static/dynamic work-stealing goroutine wave with
  **one** `wg.Wait()` barrier into pooled cache-line-padded
  `internal/parallel.PaddedCV` slots, and folded onto `TreeStack` using
  vectorized `MergeEigentree`.
- **Dynamic work-stealing XOF & adaptive streaming (`blake3.go`, `derive.go`).**
  Large XOF reads (`>= 128 KiB`) claim 64 KiB slabs atomically to eliminate
  stragglers on heterogeneous ARM64 big.LITTLE and hybrid x86 CPUs;
  `writeRootOutput` bypasses stack-zeroing `OutputReader` for `> 64 B` outputs.
  `Hasher.ReadFrom` adaptively promotes its pooled read buffer from 256 KiB to
  1 MiB and 4 MiB after consecutive full reads, and `Hasher.WriteString` /
  `Sum256String` engage pooled parallel staging at `>= 128 KiB` while keeping
  `<= 64 KiB` strictly zero-alloc.
- **Slim `Hasher` and cache-line-aligned `TreeStack`.** `TreeStack.Stack` is
  padded to byte offset 64 so every pair of 32-byte CVs shares one 64-byte cache
  line without split loads, while `Hasher` stays under 3 KiB with lazy 16 KiB
  `bigBuf` allocation.
- **Reusable `KeyDeriver` and derive-key state marshaling (`derive.go`, `marshal.go`).**
  `KeyDeriver` stores only the precomputed `[8]uint32` context CV (immutable,
  lock-free concurrent use), routes `Derive`/`Derive32`/`DeriveParts` through
  direct-CV stack paths (0 allocs up to 64 KiB without escaping caller slices),
  and produces streaming `*Hasher`s via `NewHasher` that cleanly support
  `Clone`, `MarshalBinary`, `AppendBinary`, and `UnmarshalBinary`.
- **Homomorphic multiset hashing & parallel bulk ingestion (`lthash/`).** Both
  `Hash16` (1024 `uint16` lanes mod $2^{16}$) and `Hash32` (512 `uint32` lanes
  mod $2^{32}$) embed one `ltCore` with canonical little-endian
  `state [2048]byte` for zero-copy constant-time `Equal`, zero-copy `Checksum`
  (precomputed variant- and context/key-separated CV so empty or non-empty
  `Hash16`/`Hash32` never collide with each other or item hashes), fused
  `core.CompressBlocksAcc` XOF-into-state accumulation, `NewItemHasher`
  streaming parity, parallel bulk ingestion (`AddBatch` / `RemoveBatch` /
  `AddWeightedBatch` with `WeightedItem` and `SetMaxThreads`, serial 0-alloc
  below threshold and per-worker `[2048]byte` accumulators with a single SIMD
  reduction above), and a secret-free 2056-byte wire format
  (`"b3lt\x01" | variant | 0,0 | state`) that never serializes secret keys.
- **Unified Bao tree geometry, hardening, and O(log N) range proofs (`bao/`).**
  One geometry engine (`leftSplit`, `validateGroup`, overflow-safe
  `subtreeEncodedSize`, `effectiveSliceSpan`, `nodeOverlaps`) powers every Bao
  encoder, decoder, and verifier—rejecting `uint64`-wrapping headers and always
  authenticating the root on empty files and `length == 0` slices per the Bao
  spec. Compact `subtreeLevels` (960 B vs 2,560 B), pooled `encTreeState` /
  `verifyTaskState`, single-read 16-chunk outboard & combined `Decode`, and
  2-/4-chunk SIMD slice fast paths minimize stack zeroing, heap escapes, and
  syscalls. `bao/slice_at.go` adds O(log N) coalesced `io.ReaderAt` planning
  (`SliceOutboardRanges[Append]`, `SliceDataRange`), `ExtractSliceAt`, and
  zero-copy sparse `VerifyChunkWithProof`.

## Import Rules, Package Visibility, and Verification

The low-level BLAKE3/Bao package is named `core/` rather than `internal/` by
design: Go's `internal/` visibility rule forbids external modules from importing
internal packages, whereas `core/` is intentionally exported so downstream
callers can compose the raw compression kernels, `Node`, `TreeStack`, and XOF
primitives directly. Purely internal runtime and concurrency plumbing
(`ResolveWorkers`, `ClampMaxThreads`, `PaddedCV`) is isolated under
`internal/parallel` so `core`'s public API stays focused on cryptographic and
algorithmic primitives.

- `internal/parallel` imports only the Go standard library (zero `unsafe`, zero
  `cgo`, zero `simd/archsimd`).
- `core` imports only the Go standard library (`simd/archsimd` strictly in
  `core/*_simd.go`) and `github.com/0xCarbon/blake3/internal/parallel`.
- `bao` imports only the Go standard library, `github.com/0xCarbon/blake3/core`,
  and `github.com/0xCarbon/blake3/internal/parallel`.
- `lthash` imports only the Go standard library (`simd/archsimd` strictly in
  `lthash/*_simd.go`), `github.com/0xCarbon/blake3`,
  `github.com/0xCarbon/blake3/core`, and
  `github.com/0xCarbon/blake3/internal/parallel`.
- `blake3` (root) imports only the Go standard library,
  `github.com/0xCarbon/blake3/core`, and
  `github.com/0xCarbon/blake3/internal/parallel`.
- `tools/checkdeps` enforces this policy across 20 `GOOS`/`GOARCH`/`GOEXPERIMENT`
  configurations (`make check-deps`).
- `make check` runs `fmt-check`, `modernize-check` (`go fix -diff` in both
  profiles), `golangci-lint` v2 (pinned in `tools/golangci-lint.mod`, verified
  across `amd64` SIMD/scalar, `arm64`, and `wasm`), `go vet`, `docs-check`,
  `check-deps`, and `go test` in both profiles; `make ci` adds `-race` and
  22-target `cross-check`; `make fuzz` runs all 8 discovered differential and
  untrusted-input fuzz targets (`blake3`, `bao`, `core`, and `lthash`).
