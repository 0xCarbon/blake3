# BLAKE3, Bao & LtHash — 360-Degree Optimization, Architecture & Issue Roadmap

This roadmap replaces the completed v1 roadmap (`def885b`) after a full 360-degree audit of every package (`core/`, `blake3`, `bao/`, `marshal.go`, `Makefile`), compiler diagnostics (`go tool objdump`, `-gcflags=-m`), quiet multi-architecture benchmarks (Ryzen 9 7950X AVX-512/AVX2, NVIDIA GB10 ARM64 NEON, WASM SIMD128), and all open GitHub issues (`#1`, `#2`, `#3`).

Every wave preserves the repository's non-negotiable invariants:

- **100% Pure Go & Zero External Dependencies**: Go `>= 1.27.1`, `CGO_ENABLED=0`, stdlib-only (`go.mod` has zero third-party deps), zero `unsafe`, zero `cgo`, zero `.s`/`.S`/`.c`/`.h` assembly or C files.
- **Bit-Identical Profiles**: `GOEXPERIMENT=simd` (`simd/archsimd` on `amd64`, `arm64`, `wasm`) and default scalar (`GOEXPERIMENT=`) produce bit-identical outputs across little- and big-endian targets (`amd64`, `386`, `arm64`, `arm`, `riscv64`, `s390x`, `ppc64le`, `js/wasm`, `wasip1/wasm`).
- **Evidence-Driven Codegen**: Every kernel, DRY refactor, or layout change is verified via `go build -gcflags=-m` (escape/inlining), `go tool objdump` (register spills, unexpected `CALL`s, memory folding), and alternating `benchstat` on quiet dedicated silicon.
- **Security, Fuzzing & Hygiene**: Untrusted inputs never panic, OOM, wrap `uint64`, leak secret keys, or bypass root authentication; every wave passes `make check` (`fmt`, `modernize`, `golangci-lint` v2 across 4 build targets, `vet`, `docs-check`, `check-deps`, `test -race`) and `make fuzz`.

---

## Target Package Architecture & Ownership

```text
         core  (stdlib + simd/archsimd only)
        /  |  \
       /   |   \
  blake3  bao  lthash
    ^            |
    +------------+   (lthash imports blake3 for *Hasher/KeyDeriver + core for zero-alloc root/XOF)
```

- **`core`** — Single source of truth for ALL compression kernels, shared `msgSchedule [7][16]uint8`, shared 4-way SIMD orchestration (`compress_4way_simd.go` for `arm64` + `wasm`), `TreeStack`, unified single-barrier parallel scheduler, vectorized `MergeEigentree`, arbitrary-length `CompressRoot` / `CompressTree`, `ResolveWorkers`, and `PaddedCV`.
- **`blake3`** — Thin, idiomatic public facade (`Hasher`, `OutputReader`, `Sum256*`, `Sum512*`, `KeyedSum*`, `DeriveKey`, `KeyDeriver`, `marshal.go`) with zero duplicated tree-decomposition or worker-limit code.
- **`bao`** — Verified streaming and O(log N) random-access range proofs sharing ONE tree-geometry engine (`leftSplit`, `validateGroup`, overflow-safe `subtreeEncodedSize`, `effectiveSliceSpan`), compact `subtreeLevels`, and pooled parallel state; delegates chunk/group compression to `core`.
- **`lthash`** — Homomorphic multiset hashing (`Hash16` / `Hash32`) built on a shared unexported `ltCore` over canonical `[2048]byte`, variant-domain-separated `Checksum`, secret-free 2056-byte binary framing, `NewItemHasher()` for exact `AddHash` parity, and `archsimd` vector accumulators + scalar fallback.

---

## Executive Diagnosis (Baseline `def885b`)

| Area | Measured Bottleneck / Gap | Root Cause (Verified) |
| --- | --- | --- |
| **AVX-512 512-bit ZMM** (`core/compress_amd64_avx512_simd.go`) | Single-core 16 KiB `7.75 GB/s`, XOF `6.81 GB/s`; `avx512Scratch` is `1536 B` | **Two compounding bugs**: (1) `loadTransposed16HalfAVX512` fails to inline → **32 non-inlined `CALL`s per 16 KiB**, forcing caller-save spills/reloads of `14–16` live ZMMs (`~64 KiB` stack traffic per 16 KiB!); (2) cross-round SSA CSE of `&mv[0..15]` copies L1 `sc.mv` onto `(SP)` → **`136`** ZMM SP spills in 16-way chunks, **`82`** in 16-way XOF, `0` memory-folded `VPADDD`s. |
| **AVX-512VL 256-bit** (`core/compress_amd64_avx512_simd.go`) | `Sum256/2KiB` slower on AVX-512 (`804 ns`) than AVX2 (`780 ns`); 8-way kernels heavily spill | Go 1.27 lowers `Uint32x8` ops (`VPADDD`/`VPXOR`/`VSHUFPS`) to VEX (`Y0..Y14` = **15 regs**, not 32) → **`292`** SP spills in `compressParents8OutAVX512WithScratch`, **`191`** in `compressChunks8AVX512WithScratch`, **`52`** in `compressChunkPairAVX512`. |
| **ARM64 NEON** (`core/compress_arm64_simd.go`) | `2.02–2.09 GB/s` at 4–16 KiB (`~1.8×` scalar `1.13 GB/s`; trails ARMv8 SHA2 `2.43 GB/s`) | Unrolled 7 rounds trigger Go SSA CSE across `&mv[0..15]` (`40 > 32` NEON regs) → **`110–120 FMOVQ` stack spills per block** (~1,760 per 4 KiB). Also ~155 lines of 4-way glue duplicated verbatim with `compress_wasm_simd.go`. |
| **AVX2 8-way & WASM SIMD128** | `38`/`34` SP spills in AVX2 8-way (`12/112` folded `VPADDD`); unrolled WASM bytecode bloat | Cross-round SSA CSE on `&mv[0..15]` across 10+ hand-duplicated 7-round unrollings. |
| **Non-power-of-2 & Tree Merging** (`core/node.go`, `blake3.go`) | `Sum256NonPow2/15MiB` = `40.4 GB/s` (`390 µs`, 112 allocs) vs `16MiB` = `75.4 GB/s` (`223 µs`, 32 allocs) | `PushBuffersThreads` dispatches `960 = 512+256+128+64` buffers across **4 sequential `wg.Wait()` barriers**; `MergeEigentree` recurses to scalar `ParentNode` for `len(cvs) = 4, 8, 32, 64, 128`; `resolveWorkers` duplicated 3×, `paddedCV` duplicated 2×. |
| **Keyed / KDF & Streaming** (`blake3.go`, `marshal.go`) | `KeyedSum256/64` `78.5 ns` vs `Sum256/64` `37.8 ns`; `DeriveKey` `144 ns`; `ReadFrom/1MiB` `20.5 GB/s`; `WriteString` serial | Extra `PadBlock` + 112 B `Node` copies; `writeRootOutput` zeroes 1,160 B `OutputReader`; static XOF parallel split; fixed 256 KiB `ReadFrom` batch; no reusable `KeyDeriver` (**Issue #2**); `marshal.go` rejects `FlagDeriveKeyMaterial`. |
| **Bao security, allocs, DRY & random access** (`bao/bao.go`) | `35.5 KiB`/`16.1 KiB` heap escapes on 1 MiB parallel Bao; `2,560 B` stack zeroing per subtree verify; 15 syscalls/16 KiB on outboard `Decode`; O(N) `ExtractSlice`/`VerifyChunk` | `nodes`/`leafNodes`/`tasks` escape via closures; tree-split/slice math duplicated across 10+ functions; `subtreeEncodedSize` can wrap `uint64` on adversarial headers; `length == 0` / empty-file slice verification bypasses `root` check; no O(log N) `ReaderAt` planner/extractor (**Issue #3**). |
| **Multiset hashing** | Missing `lthash` subpackage (**Issue #1**) | Needed for O(delta) order-independent cryptographic multiset / Z-set / replica verification over BLAKE3-XOF + `archsimd`. |

---

## Wave 1 — Core SIMD Kernel Overhaul, `core/` DRY Consolidation & Direct CV Primitives

Focus: eliminate caller-save `CALL` spills, cross-round SSA CSE spills, and the AVX-512VL 15-register VEX trap; unify the 10× duplicated 7-round compression cores and 4-way ARM64/WASM glue; batch SIMD parent reductions; and add direct byte-to-SIMD arbitrary-CV kernels that power Waves 2–5.

- [x] **1.1 Shared `msgSchedule` & unified 4-way SIMD orchestration (`arm64` + `wasm`)**
  - *Files*: `core/compress.go`, `core/compress_4way_simd.go` (new), `core/compress_arm64_simd.go`, `core/compress_wasm_simd.go`
  - *Change*:
    - Define one package-wide `msgSchedule = [7][16]uint8{...}` in `core/compress.go` to replace 10+ hand-copied 7-round index schedules across `core/`.
    - Extract the ~155 lines of identical 4-way dispatch, parent reduction, Bao subtree, and single-node forwarding glue shared between `compress_arm64_simd.go` and `compress_wasm_simd.go` into `core/compress_4way_simd.go` (`//go:build (arm64 || wasm) && goexperiment.simd`), leaving each ISA file with only its 3 core kernels (`compressChunks4Slices`, `compressParents4Out`, `compressBlocksRun4`).
    - Factor a single shared `rounds4NEON` (and `rounds4Wasm`) 7-round `for r := range 7` core over `msgSchedule` shared across chunks, parents, and XOF blocks.
    - Break cross-round SSA CSE on `mv[0..15]` in ARM64 NEON (`compressChunks4SlicesNEON`, `compressParents4OutNEON`, `compressBlocksRunNEON`) so `16 state + 6 rot/shift + 2 ctr = 24 <= 31` NEON regs stay resident with `~0` `FMOVQ` stack spills (`110–120 → <= 8`). Audit WASM SIMD128 (`for r := range 7` vs unrolled) under `wasmtime` and `node` for JIT register spills and bytecode size.
  - *Verification*: `objdump` (`FMOVQ` drop on arm64), quiet ARM64 `benchstat` targeting `2.09 → ~3.0–3.5 GB/s` (beating ARMv8 SHA2 `2.43 GB/s` at 4–64 KiB), WASM `benchstat` under `wasmtime`.

- [x] **1.2 Fix AVX-512 caller-save `CALL`s, ZMM CSE spills & AVX-512VL 15-register VEX trap**
  - *Files*: `core/compress_amd64_avx512_simd.go`, `core/compress_amd64_simd.go`
  - *Change*:
    - **Eliminate 32 non-inlined `CALL`s + per-block branch in 16-way AVX-512**: inline the 2-half `loadTransposed16Half` transpose directly inside the `for blk := range 16` loop (eliminating ~64 KiB/16 KiB of caller-save ZMM stack spills!) and split contiguous (`compressChunks16AVX512`) vs combined Bao (`compressChunks16CombinedAVX512`) so there is zero `if combined` branch inside the hot loop.
    - **Share one `rounds16AVX512` 7-round `for r := range 7` core** over `msgSchedule` across contiguous 16-way chunks, combined Bao 16-way chunks, 16-way parents (1.4), and 16-way XOF (`compressBlocksLoopAVX512`) — breaking cross-round SSA CSE of `mv[0..15]`, keeping `16 state + 4 rot + const <= 25 <= 31` ZMMs spill-free (`136`/`82` SP spills → `~0`), folding L1 `VPADDD` loads, and fitting Zen 4's uOp cache.
    - **Retire spilling 8-way YMM AVX-512 kernels**: replace `compressParents8OutAVX512WithScratch` (`292` SP spills due to Go 1.27's VEX 15-reg YMM limit) with two 0-spill 512-bit ZMM `compressParents4OutAVX512` calls (and 16-way ZMM `compressParents16AVX512` in 1.4), and benchmark replacing `compressChunks8AVX512WithScratch` (`191` SP spills) with two 0-spill `compressChunkQuadAVX512` calls vs a `sc.d`-scheduled 8-way kernel.
    - **Fix `compressChunkPairAVX512` (`52` SP spills)**: bound round hoisting (`for r := range 7` / mask budget fitting in `Y0..Y14`) so `Sum256/2KiB` beats AVX2 (`780 ns`) and SHA-NI (`814 ns`) down toward `~640–700 ns`.
    - **Constraint**: Keep unrolled 128-bit single-lane `roundsRowAVX512` (`37.8 ns` at 64 B); earlier Zen 4 measurements confirmed 512-bit `VPERMD` regresses single-lane latency.
  - *Verification*: `objdump` (`0` non-panic `CALL`s inside hot loops, SP spills `292/191/136/82/52 → ~0`), quiet 7950X `benchstat` targeting 2 KiB `< 700 ns`, single-core 16 KiB `~9–10+ GB/s`, single-core XOF `~8–9+ GB/s`.

- [x] **1.3 Audit & deduplicate AVX2 8-way kernels (`compressChunks8`, `compressParents8`, `compressBlocks8`)**
  - *Files*: `core/compress_amd64_simd.go`
  - *Change*:
    - Evaluate a shared `rounds8AVX2` `for r := range 7` core over `msgSchedule` (with explicit `sc.d` scheduling) across `compressChunks8AVX2Core`, `compressParents8OutAVX2WithScratch`, and `compressBlocks8AVX2WithScratch` to cut the `38`/`34` SP spills, maximize `VPADDD (ptr), Y, Y` memory folding (`12/112 → ~112/112`), and remove ~350 lines of duplicated 7-round unrolling; keep only changes that hold or win on `GODEBUG=cpu.avx512=off` `benchstat`.

- [x] **1.4 Vectorized `MergeEigentree` & cross-buffer 4×16 KiB SIMD parent batching**
  - *Files*: `core/node.go`, `core/compress_amd64_avx512_simd.go`, `core/compress_amd64_simd.go`, `core/compress_4way_simd.go`
  - *Change*:
    - Replace recursive scalar-falling `MergeEigentree` (`len(cvs) = 4, 8, 32, 64, 128`) with an iterative SIMD reduction calling `compressParents` in batches of up to `MaxSIMD/2` (`8` pairs) down to `len == 2`.
    - Add `compressParents16AVX512` (16-way ZMM, reusing `rounds16AVX512`, 0 spills) and batch parent reductions across 4 consecutive 16 KiB buffers (`64 KiB` = `minBufsPerWorker`) inside `compressFullBuffersRangeAVX512`: `4×compressChunks16` → `2×compressParents16` (32) → `1×compressParents16` (16) → `2×compressParents4` (8) → `1×compressParents4` (4) = **6 full-width ZMM parent calls instead of 16 mixed calls**. Apply analogous 2-buffer / 4-way batching to AVX2 and `compress_4way_simd.go` (ARM64 + WASM) where profitable.

- [x] **1.5 Parameterized direct-CV byte-to-SIMD kernels & small-XOF fast path**
  - *Files*: `core/compress.go`, `core/compress_generic.go`, `core/compress_nosimd.go`, `core/compress_4way_simd.go`, `core/compress_amd64_simd.go`, `core/compress_amd64_avx512_simd.go`
  - *Change*:
    - Add `Sum256BlockCVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32)`, `Sum512BlockCVInto(out *[64]byte, cv *[8]uint32, b []byte, flags uint32)`, `Sum256ChunkCVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32)`, and `CompressCVBlock(cv *[8]uint32, b []byte, flags uint32) [8]uint32` backed by parameterized single-lane `roundsRowAVX512` / `roundsRowAVX` / generic helpers (zero `PadBlock` / `Node` copies, without duplicating unkeyed vs keyed single-lane code; keep `Sum256BlockInto` specialized only if benchmarks show >0.5 ns delta on 64 B).
    - Add `CompressBlocksN(dst []byte, n *Node)` for small XOF outputs (`64 < len(dst) < MaxSIMD*BlockSize`, e.g. 96–256 B AEAD key+nonce+IV derivation): runs only the needed 2–4 blocks (via 2-way/4-way SIMD on amd64, 4-way on arm64/wasm, exact block count on scalar) instead of wasting a full 16-block (1024 B) batch.

---

## Wave 2 — Unified Single-Barrier Parallel Engine, Tree Consolidation, Layouts & Streaming

Focus: make `core/node.go` the single source of truth for arbitrary-size Merkle hashing and concurrency, eliminate the `1.75×` non-power-of-2 cliff, remove cross-package duplication (`resolveWorkers`, `paddedCV`, `sumRoot`), upgrade XOF/`ReadFrom`/`WriteString`, and align hot structs.

- [x] **2.1 Unified single-barrier parallel dispatcher & `core.CompressRoot` / `CompressTree`**
  - *Files*: `core/node.go`, `blake3.go`
  - *Change*:
    - Replace the multi-barrier `PushBuffersThreads` loop, separate `CompressEigentreeThreads` / `CompressBuffersThreads` code paths, and `blake3.sumRootLarge` power-of-2 branching with one unified parallel eigentree-range scheduler in `core/node.go`:
      1. Partition any `numBufs >= 8` (from any `MaxSIMD`-aligned `s.Counter`) into its aligned power-of-2 eigentrees (`<= 50` entries).
      2. Repeatedly halve the largest eigentrees until `len(tasks) >= min(4*procs, 128)` or task size reaches `minBufsPerWorker` (`4` buffers = 64 KiB).
      3. Execute **one** hybrid static/dynamic work-stealing goroutine wave (static 1:1 when `len(tasks) <= procs`, dynamic atomic stealing when `len(tasks) > procs`) with **one** `wg.Wait()` barrier into pooled `[128]PaddedCV`.
      4. Fold the `<= 128` `(cv, height)` results left-to-right onto `TreeStack` (using Wave 1.4's vectorized `MergeEigentree` for contiguous sibling runs), supporting both intermediate pushes (`PushBuffersThreads`) and exact `rem == 0` finalization with zero extra barriers.
    - Export `core.CompressRoot(b []byte, key *[8]uint32, flags uint32, maxThreads int) Node` and `core.CompressTree(b []byte, key *[8]uint32, counter uint64, flags uint32, maxThreads int) Node` (without `FlagRoot`, for `bao.compressGroup`!) plus `core.ResolveWorkers(maxThreads int) int` and `core.PaddedCV` so `blake3`, `bao`, and `lthash` share one tree/concurrency engine with zero duplication.
    - Keep `CompressEigentree` / `CompressBuffers` exported signatures intact as thin wrappers.
  - *Target*: `Sum256NonPow2/15MiB` jumps from `40.4 → ~65–72 GB/s` (`~1.7×`), allocs drop `~4×`.

- [x] **2.2 Dynamic work-stealing XOF & zero-overhead `writeRootOutput`**
  - *Files*: `blake3.go`
  - *Change*:
    - Upgrade `compressBlocksParallel` from static worker slicing to dynamic atomic work-stealing (64 KiB slabs) to eliminate stragglers on heterogeneous ARM64 big.LITTLE and Intel P+E CPUs.
    - Optimize `writeRootOutput`: for `len(dst) > 64`, bypass declaring & stack-zeroing a `1,160 B` `OutputReader`; dispatch full `MaxSIMD*BlockSize` prefixes straight to `core.CompressBlocksRun` / `compressBlocksParallel` (directly accelerating 2048 B `lthash` expansion) and short tails (`< 1024 B`) to Wave 1.5's `core.CompressBlocksN`.

- [x] **2.3 Adaptive `ReadFrom` promotion & parallel `WriteString` / `Sum256String`**
  - *Files*: `blake3.go`
  - *Change*:
    - Promote `(*Hasher).ReadFrom` from a pooled 256 KiB buffer to a pooled 1 MiB (or 4 MiB) buffer after consecutive full reads so multi-MB `io.Copy(h, file)` engages full multi-core throughput (`~45–65+ GB/s` vs `20.5 GB/s`) without penalizing small streams.
    - Parallelize `(*Hasher).WriteString` and `Sum256String` for `>= 128 KiB` strings via pooled staging buffers feeding `PushBuffersThreads` / `core.CompressRoot` while preserving the 0-alloc stack path for `<= 64 KiB`.

- [x] **2.4 Struct layout & cache-line alignment pass**
  - *Files*: `core/node.go`, `core/compress_amd64_simd.go`, `blake3.go`
  - *Change*:
    - Shrink `avx512Scratch` from `1536 B → 1024 B` (drop `mv8`, exact 1 KiB size class & 64 B aligned).
    - Align `TreeStack.Stack` to byte offset 64 (`_ [5]uint32` pad after `Flags` so every pair of 32-byte CVs sits on one 64-byte cache line without split loads/stores; `Hasher` stays in the same 3 KiB size class).
    - Audit `-gcflags=-m` across `.` and `./core` to ensure zero unintended escapes.

---

## Wave 3 — Issue #2: Reusable `KeyDeriver` & Unified Direct-CV Pipeline (`blake3`, `marshal.go`)

Focus: resolve **GitHub Issue #2** (`blake3: add reusable KeyDeriver with precomputed context CV for zero-alloc per-chunk key/nonce derivation`) and unify `Sum256*`, `KeyedSum*`, `DeriveKey`, `KeyDeriver`, and `marshal.go` onto one shared direct-CV pipeline.

- [x] **3.1 Shared CV single-shot helpers & `KeyDeriver` API**
  - *Files*: `derive.go` (new), `blake3.go`
  - *Internal DRY helpers*:
    - `sum256CVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int)`
    - `sum512CVInto(out *[64]byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int)`
    - `sumXOFCV(dst []byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int)`
    - Deduplicate `Sum256` / `Sum256Into` / `Sum256Threads` dispatch.
  - *Public API*:
    - `type KeyDeriver struct { cv [8]uint32 }` — immutable value type, safe for lock-free concurrent use.
    - `func NewKeyDeriver(ctx string) KeyDeriver` — computes `deriveContextCV(ctx)` once (using Wave 1.5's `core.CompressCVBlock` for `<= 64 B` context strings with zero double-copy).
    - `func (d KeyDeriver) Derive(dst, keyMaterial []byte)` — zero-alloc single-shot derivation into `dst` (`sum256CVInto` for `<= 32 B`, `sum512CVInto` for `<= 64 B`, `sumXOFCV` using `CompressBlocksN` / `CompressBlocksRun` for `> 64 B`).
    - `func (d KeyDeriver) Derive32(keyMaterial []byte) [32]byte` — stack-returned 32-byte subkey (`~40 ns`, 0 allocs).
    - `func (d KeyDeriver) DeriveParts(dst []byte, parts ...[]byte)` — derives directly from multi-part material with documented raw byte-concatenation semantics identical to `DeriveKey(dst, ctx, concat(parts...))`: 0-alloc stack `[64]byte` fast path when total length `<= 64 B`, stack `[1024]byte` fast path when `<= 1 KiB`, and streaming stack `TreeStack` for larger inputs (0 allocs up to `<= 64 KiB`, never allocating a concatenated copy).
    - `func (d KeyDeriver) NewHasher(size int) *Hasher` — returns a streaming `*Hasher` pre-initialized with `d.cv` and `core.FlagDeriveKeyMaterial`.

- [x] **3.2 Route `KeyedSum256`, `KeyedSum512`, `DeriveKey` & extend `marshal.go`**
  - *Files*: `blake3.go`, `marshal.go`
  - *Change*:
    - Route `KeyedSum256` → `sum256CVInto`, `KeyedSum512` → `sum512CVInto`, and `DeriveKey(subKey, ctx, srcKey)` → `NewKeyDeriver(ctx).Derive(subKey, srcKey)` (`KeyedSum256/64`: `78.5 → ~42 ns`; `DeriveKey`: `144 → ~85 ns`; `KeyDeriver.Derive32/64`: `~40 ns`).
    - Extend `(*Hasher).AppendBinary` and `(*Hasher).UnmarshalBinary` in `marshal.go` to accept `core.FlagDeriveKeyMaterial` (alongside `0` and `FlagKeyedHash`) so hashers created by `KeyDeriver.NewHasher` cleanly support `Clone`, `MarshalBinary`, `AppendBinary`, and `UnmarshalBinary`.

- [x] **3.3 Tests, fuzzing & `benchstat` (Issue #2 acceptance criteria)**
  - *Files*: `blake3_test.go`, `fuzz_test.go`
  - *Checks*:
    - Bit-identical parity between `DeriveKey` and `KeyDeriver.{Derive, Derive32, DeriveParts, NewHasher}` across empty, short, single-block, multi-block, multi-chunk (`> 1 KiB`), and multi-core (`>= 128 KiB`) inputs and outputs (including empty/odd `parts` splits).
    - Zero-alloc tests (`testing.AllocsPerRun == 0`) for `NewKeyDeriver`, `Derive` (`<= 64 KiB`), `Derive32`, `DeriveParts` (`<= 64 KiB`).
    - Extend `FuzzSumAndStreaming` and `FuzzHasherUnmarshalBinary` for `KeyDeriver` and `FlagDeriveKeyMaterial`.
    - Alternating `benchstat` comparing `DeriveKey` vs `KeyDeriver.Derive` / `Derive32` / `DeriveParts` on 32 B and 64 B key material (expect `>= 1.8–3.5×` speedup).

---

## Wave 4 — Issue #1: Homomorphic Multiset Hashing (`lthash/`)

Focus: resolve **GitHub Issue #1** (`lthash: add homomorphic multiset hashing (LtHash16/LtHash32) over BLAKE3-XOF with archsimd acceleration`) with strong domain separation, secret-free serialization, DRY `ltCore` sharing between `Hash16` and `Hash32`, and multi-arch `archsimd` vector accumulators.

- [x] **4.1 Shared `ltCore`, canonical `[2048]byte` layout & domain/key security (`lthash/lthash.go`)**
  - *Shared core (`type ltCore struct`)* embedded in both `Hash16` and `Hash32`:
    - `state [2048]byte` — canonical little-endian state (1024 `uint16` lanes mod $2^{16}$ for `Hash16`, 512 `uint32` lanes mod $2^{32}$ for `Hash32`):
      - Zero-copy `Equal` via `crypto/subtle.ConstantTimeCompare(h.state[:], other.state[:]) == 1`.
      - Zero-copy `Checksum()` directly over `h.state[:]`.
      - Zero-copy binary serialization.
    - **Domain & variant separation**:
      - Item expansion stores precomputed `(itemCV [8]uint32, itemFlags uint32)`: `New16(ctx)` / `New32(ctx)` uses `blake3.NewKeyDeriver(ctx)` (`FlagDeriveKeyMaterial`); `NewKeyed16(key)` / `NewKeyed32(key)` uses `core.BytesToCV(key[:])` (`FlagKeyedHash`). Expanding any item computes `root := core.CompressRoot(item, &c.itemCV, c.itemFlags, 0)` and `core.CompressBlocksRun(xofBuf[:], &root)` directly into a stack `[2048]byte` buffer (0 heap allocs for `<= 64 KiB`, automatic multi-core for large items!).
      - `Checksum()` stores a separate precomputed `(checksumCV [8]uint32, checksumFlags uint32)` domain-separated by variant (`"lthash16"` vs `"lthash32"`) + caller `ctx`/`key` so empty `Hash16(ctx)` and empty `Hash32(ctx)` never collide and checksums never collide with item hashes.
    - **Secret-free binary wire format (2056 bytes)**:
      - `[magic "b3lt\x01" (5 B) | variant (1 B: 16 or 32) | reserved (2 B: 0,0) | state (2048 B)]`.
      - **Never serializes secret keys** from `NewKeyed16`/`NewKeyed32` (safe to replicate across network/S3). `UnmarshalBinary` validates magic, variant match, reserved bytes, exact 2056-byte length, and initialized receiver while preserving the receiver's pre-configured domain/key.

- [x] **4.2 Full `Hash16` & `Hash32` API (`lthash/lthash.go`, `lthash/doc.go`)**
  - *Constructors*: `New16(context string) *Hash16`, `NewKeyed16(key *[32]byte) *Hash16`, `New32(context string) *Hash32`, `NewKeyed32(key *[32]byte) *Hash32`.
  - *Streaming item parity*: `NewItemHasher() *blake3.Hasher` (returns a `*blake3.Hasher` pre-configured with the `Hash16`/`Hash32` domain/key so streaming `ih := lt.NewItemHasher(); ih.Write(...); lt.AddHash(ih)` produces bit-identical output to `lt.Add(item)`).
  - *Item operations*: `Add(item []byte)`, `AddString(s string)`, `AddHash(h *blake3.Hasher)`, `Remove(item []byte)`, `RemoveString(s string)`, `RemoveHash(h *blake3.Hasher)`, `AddWeighted(item []byte, weight int64)` (O(1) modular multiply-accumulate via `uint16(weight)` / `uint32(weight)` with fast paths for `0`, `+1`, `-1`, plus `AddHashWeighted(h *blake3.Hasher, weight int64)` for zero-copy streaming Z-set rows).
  - *Multiset algebra*: `Combine(other)`, `Subtract(other)` (handles `other == h` aliasing cleanly).
  - *Digest, comparison & lifecycle*: `Checksum() [32]byte`, `Equal(other) bool`, `Reset()`, `Clone()`, `MarshalBinary()`, `UnmarshalBinary([]byte)`, `AppendBinary([]byte)`.

- [x] **4.3 Multi-architecture `simd/archsimd` vector kernels + scalar fallback**
  - *Files*: `lthash/vec_amd64_simd.go`, `lthash/vec_arm64_simd.go`, `lthash/vec_wasm_simd.go`, `lthash/vec_nosimd.go`, `lthash/vec_generic.go`
  - *Kernels* (`add16`, `sub16`, `mulAdd16`, `add32`, `sub32`, `mulAdd32` operating directly on `*[2048]byte`):
    - **AMD64**: runtime dispatch across AVX-512 (`Uint16x32` / `Uint32x16`, 32 ZMM iterations = `~15 ns` per 2 KiB), AVX2 (`Uint16x16` / `Uint32x8`), AVX (`Uint16x8` / `Uint32x4`), scalar fallback.
    - **ARM64**: NEON (`Uint16x8` / `Uint32x4`, using fused `MulAdd` for `AddWeighted`).
    - **WASM**: SIMD128 (`Uint16x8` / `Uint32x4`).
    - **Scalar fallback**: endian-independent `binary.LittleEndian` lane ops, bit-identical across little- and big-endian architectures.

- [x] **4.4 Property tests, fuzz targets, zero-alloc checks, tooling & `benchstat` (Issue #1 acceptance criteria)**
  - *Files*: `lthash/lthash_test.go`, `lthash/fuzz_test.go`, `lthash/example_test.go`, `lthash/race_test.go`, `lthash/norace_test.go`, `Makefile`
  - *Checks*:
    - Update `Makefile` `lint` (`arm64`/`wasm` cross-lint includes `./lthash`) and `docs-check` (`go doc -all -ex ./lthash`).
    - Bit-identical state and `Checksum()` across `GOEXPERIMENT=simd` and scalar on `amd64`, `386`, `arm64`, `js/wasm`, `wasip1/wasm`.
    - Property tests: commutativity, associativity, invertibility (`Add(x)+Remove(x) == zero`), `AddWeighted` equivalence (including negative and large `int64` weights), `AddString`/`AddHash`/`NewItemHasher` parity, `Combine`/`Subtract` self-aliasing, variant checksum separation, secret-free `MarshalBinary` round-trips & corruption rejection.
    - Zero heap allocations (`testing.AllocsPerRun == 0`) on `Add`, `AddString`, `AddHash`, `Remove`, `AddWeighted`, `Combine`, `Subtract`, `Checksum`, `Equal`.
    - Add `FuzzLtHashOps` and `FuzzLtHashUnmarshalBinary` (auto-discovered by `make fuzz`).
    - Alternating `benchstat` scalar vs `GOEXPERIMENT=simd` (target `~250–300 ns/op` for `Hash16.Add`, `~15–30 ns/op` for `Hash16.Combine`).

---

## Wave 5 — Bao Unified Tree Geometry, Security Hardening, Performance & Issue #3 (`bao/`)

Focus: unify 13 duplicated tree-traversal/slice-math sites into ONE geometry engine, fix both security/spec bugs from our 360-degree audit, resolve **GitHub Issue #3** (O(log N) random-access range proofs over `io.ReaderAt` / S3 `GetRange`), and eliminate Bao's remaining heap escapes and I/O bottlenecks.

- [x] **5.1 Unified Bao tree-geometry engine & security/spec hardening**
  - *Files*: `bao/bao.go`, `bao/bao_test.go`, `bao/fuzz_test.go`
  - *Shared geometry primitives* (used across `encodeSlice`, `Encode`, `Decode`, `encodeSliceParallel`, `verifySliceSerial`, `verifySliceParallel`, `ExtractSlice`, `DecodeSlice`, `VerifySliceAppend`, `VerifyChunk`, and Issue #3's `SliceOutboardRanges`/`ExtractSliceAt`/`VerifyChunkWithProof`):
    - `leftSplit(bufLen uint64) uint64` (`1 << (bits.Len64(bufLen-1) - 1)`).
    - `validateGroup(group int) (groupSize uint64, ok bool)` (`0 <= group <= 53`, preventing negative/overflow shift panics and div-by-zero).
    - Overflow-safe `subtreeEncodedSize(dataLen, groupSize uint64, outboard bool) (uint64, bool)`: uses `(dataLen-1)/groupSize + 1` with explicit overflow guards + header bounds checks (`combined && dataLen > uint64(len(outboard)-8)`).
    - `effectiveSliceSpan(dataLen, offset, length uint64) (effStart, effEnd uint64, ok bool)` + `nodeOverlaps`: enforces official Bao spec semantics for `dataLen == 0` (verifies empty root chunk against `root`) and `dataLen > 0 && length == 0` (authenticates the single chunk covering `min(offset, dataLen-1)` while emitting 0 output bytes) so **no** verifier (`DecodeSlice`, `VerifySlice`, `VerifySliceAppend`, `VerifyChunk`, `VerifyChunkWithProof`) ever vacuously returns `true` on a wrong root.
    - Replace `bao.compressGroup`'s manual `TreeStack` loop with Wave 2.1's `core.CompressTree` (giving `group >= 5` batched SIMD hashing and deleting 18 lines of duplicated stack code) and replace duplicated `resolveWorkers`/`paddedCV` with `core.ResolveWorkers`/`core.PaddedCV`.
    - Validate group alignment in `VerifyChunk` / `VerifyChunkWithProof`.

- [x] **5.2 Issue #3: O(log N) outboard byte-range planner, coalesced `ExtractSliceAt`, and `VerifyChunkWithProof`**
  - *Files*: `bao/slice_at.go` (new)
  - *API*:
    - `type ByteRange struct { Offset, Length uint64 }`
    - `func SliceDataRange(dataLen uint64, group int, offset, length uint64) ByteRange` — O(1) aligned chunk-group data range covering `[offset, offset+length)` (consistent with `effectiveSliceSpan`).
    - `func SliceOutboardRanges(dataLen uint64, group int, offset, length uint64) []ByteRange` and zero-alloc `func SliceOutboardRangesAppend(dst []ByteRange, dataLen uint64, group int, offset, length uint64) []ByteRange` — O(log N) deterministic pre-order planner skipping disjoint subtrees in O(1), emitting whole contained subtrees as one contiguous range, and coalescing adjacent byte ranges starting with the 8-byte length prefix `{Offset: 0, Length: 8}`.
    - `func ExtractSliceAt(dst io.Writer, data, outboard io.ReaderAt, dataLen uint64, group int, offset, length uint64) error` — built directly on `SliceOutboardRangesAppend` (stack `[128]ByteRange`, 0 allocs for normal slices) + `SliceDataRange`: issues **1 `outboard.ReadAt` per coalesced range** (not 1 syscall per 64 B parent!) and batched 16–64 KiB `data.ReadAt` reads (supports both outboard `outboard != nil` and combined `outboard == nil` modes), emitting **byte-for-byte identical** Bao slice bytes as `ExtractSlice` in **O(log N)** I/O and **O(log N)** RAM.
    - `func VerifyChunkWithProof(chunks, proofParents []byte, dataLen uint64, group int, offset uint64, root [32]byte) bool` — zero-copy sparse verification directly over aligned `chunks` and pre-order concatenated 64-byte parent pairs (`fetched[8:]` from `SliceOutboardRanges`) without building an intermediate slice buffer, dispatching complete 2/4/8/16-chunk subtrees through SIMD `parseAndVerifySubtreeBuf`.

- [x] **5.3 Eliminate parallel Bao heap escapes, shrink stack zeroing & accelerate `Decode` / `VerifySlice` / `VerifyChunk`**
  - *Files*: `bao/bao.go`
  - *Change*:
    - **Compact `subtreeLevels` struct** (`lvl3 [16]`, `lvl2 [8]`, `lvl1 [4]`, `lvl0 [2]` = `960 B` vs `5 × [16] = 2,560 B`, cutting stack zeroing by **62%**) shared across `encodeSubtree*Buf` and `parseAndVerifySubtreeBuf`.
    - **Eliminate `35.5 KiB` / `16.1 KiB` parallel Bao heap escapes**: compact `encNode` (`leftIdx`, `rightIdx`, `leafSlot` as `int16`: `120 B → 104 B`), pool `encTreeState` (`nodes [255]encNode` + `leafNodes [128]int16` + `cvs [128]core.PaddedCV`) and `verifyTaskState` (`tasks [128]verifyTask`), and replace capturing `build`/`collect` closures with stack methods — dropping 1 MiB parallel heap traffic to `~0.5 KiB`.
    - **Single-read SIMD outboard `Decode`**: unify streaming outboard `Decode` with `decodeSubtree16Combined` by reading all `15*64 = 960` bytes of a complete 16-chunk `group == 0` outboard subtree in **1 `io.ReadFull` call** + `verifySubtree16Group0` (with exact top-down prefix fallback on truncation/mismatch), eliminating 15 syscalls + 15 serial parent hashes per 16 KiB.
    - **4-chunk & 2-chunk SIMD slice fast paths + zero-alloc `VerifyChunk`**: add 4-chunk and 2-chunk SIMD fast paths to `sliceVerifier.verify`, `VerifyChunk`, and `VerifyChunkWithProof` (accelerating 4–12 KiB S3/DB page proofs), and convert `VerifyChunk` to a zero-alloc stack verifier (evaluating parallel dispatch for `>= 128 KiB` spans).

- [x] **5.4 Tests, O(log N) I/O proofs & `FuzzExtractSliceAtParity` (Issue #3 acceptance criteria)**
  - *Files*: `bao/bao_test.go`, `bao/fuzz_test.go`, `bao/example_test.go`
  - *Checks*:
    - Byte-for-byte parity between `ExtractSliceAt` and `ExtractSlice` across `group = 0..8`, boundary lengths (`0`, `1`, `1024`, `1025`, powers of 2 ± 1, multi-MB), and all slice positions (start, middle, end, empty/EOF).
    - Counting `io.ReaderAt` test proving O(log N) outboard I/O and coalesced `ReadAt` call counts (e.g., 4 KiB slice near end of 64 MiB object reads `< 4 KiB` from `outboard`, not 64 MiB).
    - Negative tests confirming `DecodeSlice`, `VerifySlice`, `VerifySliceAppend`, `VerifyChunk`, and `VerifyChunkWithProof` reject wrong roots on `length == 0` and empty files, and reject adversarial `uint64`-wrapping headers.
    - Add `FuzzExtractSliceAtParity` (valid parity + malformed/truncated `ReadAt` responses + single-bit parent/chunk corruption rejection, auto-discovered by `make fuzz`).

---

## Wave 6 — Cross-Architecture Verification, Quiet Benchmarks & Documentation

Focus: prove correctness, zero regressions, and measured wins on quiet AMD64, ARM64, and WASM hardware, then update all documentation and runnable examples.

- [x] **6.1 Full build, lint, race, cross-arch (including big-endian) & fuzz matrix**
  - Extended `Makefile` `cross-check` to 22 configs (including `linux/riscv64` and big-endian `linux/s390x`) and `tools/checkdeps` to 20 configs allowing `simd/archsimd` only in `core/*_simd.go` and `lthash/*_simd.go`.
  - Renamed `core/` (from legacy internal name) and extracted strictly internal concurrency/cache-line plumbing (`ResolveWorkers`, `ClampMaxThreads`, `PaddedCV`) into `internal/parallel` so `core/` exports only cryptographic/algorithmic primitives.
  - Verified `make ci`, `GODEBUG` CPU tiers (`cpu.avx512f=off`, `cpu.avx2=off`, `cpu.avx=off`), all 4 WASM suites (`wasmtime` 46.0.1 & `node` v24.20.0, SIMD & scalar, 20/20), real-silicon tests on Vast.ai Zen 4 AVX-512 and GB10 ARM64 NEON, and all 8 fuzz targets (`make fuzz FUZZTIME=5s`, ~12.2M execs).

- [x] **6.2 Quiet dedicated hardware benchmarks (`benchstat`)**
  - Collected alternating `def885b` vs `cc75916` `benchstat` (`count=6`, `250ms`) on dedicated whole-machine AMD64 AVX-512 (Ryzen 9 7900X 24/24, load `0.75`), AMD64 AVX2 (Ryzen 9 5900XT), dedicated ARM64 NEON (NVIDIA GB10 20/20, load `0.05`), and WASM SIMD128 (`wasmtime 46.0.1`):
    - **AMD64 AVX-512**: root geomean `-9.06%`, `Sum256/2KiB` `734 ns` (beats SHA-NI `811 ns`), `Sum256/64KiB` `8.45 GB/s` (`-6.42%`), `Sum256NonPow2/15MiB` `62.9 GB/s` (`-43.67%`), `XOF/64KiB` `9.53 GB/s` (`-15.58%`), `KeyedSum256/64` `49.2 ns` (`-34.25%`), `KeyDeriver.Derive32` `36.9 ns` (`3.0×` vs `DeriveKey`, 0 allocs), `lthash.Hash16.Add` `309 ns` (`-84.7%` vs scalar, 0 allocs), `bao.EncodeAppend/1MiB` `20.0 GB/s` (`-13.0%`), `bao.ExtractSliceAt/4KiB` `354 ns` (0 allocs).
    - **ARM64 NEON**: root geomean `-6.11%`, `Sum256/16–64KiB` `2.15–2.17 GB/s` (`+117%` vs scalar), `Sum256NonPow2/15MiB` `10.9 GB/s` (`-35.7%`, `4.46×` SHA2), `KeyDeriver.Derive32` `58.8 ns` (`2.45×` vs `DeriveKey`), `lthash` `-52.0%` geomean (`Hash16.Combine` `28.1 ns`), `bao` `-4.15%` geomean.
    - **WASM SIMD128**: `Sum256/4KiB..1MiB` `-11.9%..-18.4%` (`2.10 GiB/s`), `bao` 16 KiB `-23.4%..-23.6%`, `lthash` `-82.8%` geomean (`5.8×` vs scalar).
  - Destroyed all temporary Vast.ai instances (`65095335`, `65095336`, `65096216`) and confirmed `0` rented instances active.

- [x] **6.3 Documentation, examples & issue traceability**
  - Updated `README.md`, `ARCHITECTURE.md`, `doc.go`, `example_test.go`, `bao/example_test.go`, `lthash/doc.go`, and `lthash/example_test.go` with verified Wave 6.2 quiet benchmark tables, `core/` vs `internal/parallel` visibility rationale, and full Issue `#1`, `#2`, and `#3` acceptance coverage.
