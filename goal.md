# BLAKE3, Bao & LtHash — v1 Optimization & Readiness Roadmap

This roadmap tracks the remaining pure-Go microkernel, scheduling, bulk-ingestion, and release-readiness work for v1 of `github.com/0xCarbon/blake3` (`blake3`, `bao`, `lthash`, and `core`), built on Go `1.27.5` with `golangci-lint` `v2.16.0`. All core feature surfaces (`lthash` homomorphic multiset hashing `#1`, reusable `KeyDeriver` `#2`, and Bao `O(log N)` random-access range proofs `#3`) are implemented and verified locally on `main`; this roadmap organizes the remaining performance and v1 release work into clean, incrementally benchmarked waves.

## Non-Negotiable Repository Invariants

- **100% Pure Go & Zero External Dependencies**: Go `>= 1.27.5`, `CGO_ENABLED=0`, stdlib-only (`go.mod` has zero third-party `require` directives), zero `unsafe`, zero `cgo`, zero `.s`/`.S`/`.c`/`.h` assembly or C files — enforced across 20 target configurations (including big-endian `linux/s390x`) by `make check-deps`.
- **Bit-Identical Profiles**: `GOEXPERIMENT=simd` (`simd/archsimd` on `amd64`, `arm64`, `wasm`) and default scalar (`GOEXPERIMENT=`) must produce bit-identical outputs on every platform (`amd64`, `386`, `arm64`, `arm`, `riscv64`, `s390x`, `js/wasm`, `wasip1/wasm`).
- **Evidence-Driven Codegen**: Every kernel or layout change is verified via `go build -gcflags=-m` (escape/inlining), `go tool objdump` (register spills, unexpected `CALL`s, instruction density), and alternating A/B `benchstat` on quiet dedicated hardware. Any change that does not demonstrably improve performance or clarity is reverted.
- **Security, Fuzzing & Hygiene**: Untrusted inputs never panic, OOM, wrap `uint64`, leak secret keys, or bypass root authentication. Every wave passes `make ci` (`fmt-check`, `modernize-check`, `golangci-lint` v2 across 4 targets, `vet`, `docs-check`, `check-deps`, `test`, `race`, 22-config `cross-check`), `GODEBUG` CPU-tier sweeps, `wasip1/wasm` (`wasmtime`) + `js/wasm` (`node`) suites, and `make fuzz` across all 8 fuzz targets.

---

## Current Verified Baseline

- **Toolchain**: Go `1.27.5` (`linux/amd64`) and `golangci-lint` `v2.16.0`; full `make ci`, `wasip1/wasm` (`wasmtime`) SIMD+scalar suites, and local Zen 3 AVX2 sanity benchmarks verified with zero regressions.
- **Archived Quiet Whole-Machine Baselines** (`-benchtime=250ms -count=6`, `CGO_ENABLED=0`, `cpu_cores_effective == cpu_cores`):

| Workload | Zen 4 AVX-512 (7900X, 12C/24T) | Zen 3 AVX2 (5900XT, 16C/32T) | ARM64 NEON (GB10, 20C) | WASM SIMD128 (`wasmtime 46.0.1`) |
| --- | ---: | ---: | ---: | ---: |
| `Sum256/64` | 36.11 ns (1.65 GiB/s, 2.14× SHA-NI) | 43.8 ns* (1.46 GB/s) | 58.94 ns (1.01 GiB/s, 1.15× SHA2) | — |
| `Sum256/2KiB` | 734.4 ns (2.60 GiB/s, 1.10× SHA-NI) | — | — | — |
| `Sum256/4096` | 952.4 ns (4.01 GiB/s, 1.64× SHA-NI) | — | 1.973 µs (1.93 GiB/s, 0.87× SHA2) | 2.508 µs (1.52 GiB/s) |
| `Sum256/16384` | 2.083 µs (7.33 GiB/s, 2.92× SHA-NI) | — | 7.631 µs (2.00 GiB/s, 0.88× SHA2) | 7.858 µs (1.94 GiB/s) |
| `Sum256/65536` | 7.756 µs (7.87 GiB/s / 8.45 GB/s) | 12.11 µs (5.04 GiB/s) | 30.19 µs (2.02 GiB/s, 0.88× SHA2) | 29.74 µs (2.05 GiB/s) |
| `Sum256/1048576` | 47.03 µs (20.76 GiB/s / 22.29 GB/s) | — | 311.8 µs (3.13 GiB/s, 1.36× SHA2) | 464.4 µs (2.10 GiB/s) |
| `Sum256NonPow2` (15 MiB) | 250.1 µs (58.60 GiB/s / 62.92 GB/s) | 302.4 µs* (52.0 GB/s) | 1.438 ms (10.19 GiB/s, 4.46× SHA2) | — |
| `XOF/1024` / `XOF/65536` | 136.1 ns / 6.877 µs (9.53 GB/s) | — | — | 586.0 ns / — |
| `KeyedSum256/64` | 49.23 ns (1.21 GiB/s) | 55.19 ns | 70.20 ns (869.5 MiB/s) | — |
| `KeyDeriver.Derive32` (64 B) | 36.85 ns (0 allocs) | 44.9 ns* (0 allocs) | 58.76–60.15 ns (0 allocs) | — |
| `lthash.Hash16Add` | 308.6 ns (0 allocs) | 490.4 ns (0 allocs) | 1.006 µs (0 allocs) | 1.12 µs (0 allocs) |
| `lthash.Hash16Combine` | 23.07 ns (AVX2: 21.89 ns, 0 allocs) | 25.81 ns (0 allocs) | 28.06 ns (0 allocs) | — (`Hash32`: 54.2 ns) |
| `bao.EncodeAppend/group=4/outboard/1MiB` | 52.33 µs (18.66 GiB/s) | 13.84 GiB/s | — (`group=0/combined`: -8.9%) | — (`16KiB`: 8.643 µs) |
| `bao.VerifyBuf/group=0/outboard/1MiB` | 16.75–17.50 GiB/s | 70.3 µs* (14.91 GB/s) | — | — (`16KiB`: 8.908 µs) |
| `bao.VerifyChunk/1024` / `VerifySliceAppend/65536` | 1.465 µs / 10.172 µs | — | — | — |

\*Measured locally on Go `1.27.5` (`-count=3 -benchtime=150ms`); remaining cells are archived Go `1.27.1` quiet whole-machine medians.

---

## Wave 1 — Core Microkernel & Latency Wins (`core/`, `blake3.go`)

- [ ] **1.1 AVX-512 16-way outer-loop spills & single-buffer scratch pool (`core/compress_amd64_avx512_simd.go`)**
  - **Baseline**: On Zen 4 AVX-512, `XOF/65536` reaches `9.53 GB/s` (`6.877 µs`, `-15.6%`) via stack-allocated `compressBlocksRunAVX512`, whereas `Sum256/16384` stayed flat at `2.083 µs` (`7.33 GiB/s`) and `Sum256/65536` sits at `7.756 µs` (`8.45 GB/s`).
  - **Root cause**: `compressChunks16AVX512WithScratch` still incurs ~18 outer-loop `VecSP` spills between the two-half transpose and the 7-round compression loop, and single-buffer `sum256FullBufferAVX512` (as well as single-buffer `compressBufferFullAVX512`, `compressSubtree16AVX512`, `compressSubtree16CombinedAVX512`, and `compressChunksDispatchAVX512`) pays `avx512ScratchPool.Get()`/`Put()` overhead instead of using a non-escaping stack `avx512Scratch`.
  - **Work**:
    - Stack-allocate `avx512Scratch` on single-buffer `sum256FullBufferAVX512` (and evaluate the same for `compressBufferFullAVX512`, `compressSubtree16AVX512`, `compressSubtree16CombinedAVX512`, and `compressChunksDispatchAVX512`), verifying via `go build -gcflags=-m ./core` that `avx512Scratch` does not escape to the heap.
    - Inspect `go tool objdump -s compressChunks16AVX512WithScratch` under Go `1.27.5` and restructure the transpose/loop register live ranges to eliminate or minimize outer-loop ZMM stack spills.
  - **Verification**: `objdump` spill count drop, `0 allocs/op` preserved for `<= 64 KiB`, alternating `benchstat` on Zen 4 AVX-512.
  - **Target**: `Sum256/16384` `7.33 → ~8.0–8.5 GiB/s`, `Sum256/65536` `8.45 → ~9.2 GB/s`.

- [ ] **1.2 Direct SIMD key-byte loading & keyed-hash latency parity (`blake3.go`, `core/compress.go`, `core/compress_amd64_simd.go`, `core/compress_amd64_avx512_simd.go`, `core/compress_arm64_simd.go`, `core/compress_wasm_simd.go`, `core/compress_generic.go`, `core/compress_nosimd.go`)**
  - **Baseline**: On Zen 4 AVX-512, `KeyedSum256/64` takes `49.23 ns` versus `KeyDeriver.Derive32` (`36.85 ns`) and `Sum256/64` (`36.11 ns`) — a `+12.4 ns` gap caused by scalar `core.BytesToCV(key[:])` in `KeyedSum256` / `KeyedSum512` before SIMD loading.
  - **Work**:
    - Add direct byte-to-SIMD key loading helpers (`Sum256BlockKeyBytesInto` and `Sum512BlockKeyBytesInto`) using two `LoadUint8x16` loads directly into the chaining-value vector registers on `amd64` (AVX-512 / AVX), `arm64` (NEON), and `wasm` (SIMD128), with portable scalar fallback, and wire `KeyedSum256` / `KeyedSum512` for `<= BlockSize` (and evaluate `<= ChunkSize`) directly into them.
    - Evaluate a clean, zero-allocation reusable keyed-MAC helper (analogous to `KeyDeriver` in `derive.go`) that precomputes the 8-word key CV once for repeated MACs; adopt only if it fits the minimal public API surface without bloat.
  - **Verification**: Differential tests against scalar `KeyedSum256`/`KeyedSum512` across lengths `0..2048` and `0 allocs/op` checks in `blake3_test.go`.
  - **Target**: Zen 4 `KeyedSum256/64` `49.23 ns → ~37–39 ns` (parity with `Sum256/64` and `KeyDeriver.Derive32`).

- [ ] **1.3 Pre-2013 AVX-only (`haveAVX && !haveAVX2`) kernel wiring (`core/compress_amd64_simd.go`)**
  - **Baseline**: `compressParentCVAVX` and `sum512NodeCtrIntoAVX` already exist in `core/compress_amd64_simd.go`, but `compressParents` and `compressBlocksRun` only dispatch on `haveAVX512` and `haveAVX2`, falling back to scalar on AVX-only CPUs (Sandy Bridge / Ivy Bridge / Bulldozer).
  - **Work**:
    - Wire `haveAVX` branches into `compressParents` (using `compressParentCVAVX`) and `compressBlocksRun` (using `sum512NodeCtrIntoAVX`) so AVX-only hosts execute the 128-bit AVX kernels instead of scalar fallback.
  - **Verification**: Run full `core` and root test suites plus targeted benchmarks under `GODEBUG=cpu.avx512f=off,cpu.avx2=off` and confirm bit-identical parity with `GODEBUG=cpu.avx512f=off,cpu.avx2=off,cpu.avx=off`.

---

## Wave 2 — Architecture-Tuned Parallelism & Bao Micro-Optimization (`core/`, `bao/`)

- [ ] **2.1 Architecture-tuned parallel threshold on ARM64 (`core/node.go`, new build-tagged `core/parallel_threshold_*.go`)**
  - **Baseline**: On NVIDIA GB10 ARM64 (20 cores), `Sum256/65536` runs single-threaded at `30.19 µs` (`2.02 GiB/s`, `0.88×` ARMv8 SHA2 `2.29 GiB/s`) because `minBufsPerWorker = 4` (`128 KiB` parallel fan-out threshold in `core/node.go`) is tuned for Zen 4 AVX-512 (`7.76 µs` at 64 KiB).
  - **Work**:
    - Extract `minBufsPerWorker` out of `core/node.go` into build-tagged files (`core/parallel_threshold_arm64.go` with `minBufsPerWorker = 2` → 64 KiB threshold, and `core/parallel_threshold_default.go` keeping `minBufsPerWorker = 4` → 128 KiB on `amd64` and other targets).
    - Update allocation assertions and documentation comments if 64 KiB on `arm64` now fans out when `GOMAXPROCS > 1` while strictly preserving `0 allocs/op` serial execution at `<= 32 KiB` (and for `SetMaxThreads(1)` / `Sum256Threads(..., 1)` at any size).
  - **Verification**: Benchmark on quiet multi-core ARM64 (`GOMAXPROCS=20` and `GOMAXPROCS=1`) to confirm zero single-core regression and zero `amd64` behavior change.
  - **Target**: Multi-core ARM64 `Sum256/65536` `2.02 GiB/s → ~4–5 GiB/s` (`~2×` ARMv8 SHA2).

- [ ] **2.2 Streamline Bao small-proof bounds validation (`bao/bao.go`, `bao/slice_at.go`)**
  - **Baseline**: Bounds-hardening validation in `validateGroup`, `effectiveSliceSpan`, `subtreeEncodedSize`, `verifyAlignedChunks`, `VerifyChunk`, and `VerifySliceAppend` added `+59 ns` (`+4.16%`, `1.406 → 1.465 µs`) on `VerifyChunk/1024` and `+3.52%` (`9.827 → 10.172 µs`) on `VerifySliceAppend/65536`.
  - **Work**:
    - Profile and streamline O(1) header, group, tree-size, and span validation across `bao/bao.go` and `bao/slice_at.go` (`VerifyChunk`, `VerifyChunkWithProof`, `VerifySliceAppend`, `verifyAlignedChunks`, `effectiveSliceSpan`, `subtreeEncodedSize`), removing redundant per-call recomputation and division/modulo checks where bit operations suffice.
    - Strictly preserve every overflow guard, `dataLen == 0` / `length == 0` check, trailing-byte rejection, and root authentication invariant.
  - **Verification**: Full `bao` tests, `FuzzBaoUntrustedInput` + `FuzzBaoRoundTrip` + `FuzzExtractSliceAtParity`, and `benchstat` confirming `VerifyChunk/1024` and `VerifySliceAppend/65536` recover the `+3.5–4.2%` overhead with `0 allocs/op`.

---

## Wave 3 — `lthash` Bulk Ingestion & Fused XOF-Accumulation (`lthash/`, `core/`)

- [ ] **3.1 Parallel bulk ingestion (`AddBatch` / `RemoveBatch` / `AddWeightedBatch`) (`lthash/lthash.go`, `lthash/lthash_test.go`)**
  - **Baseline**: Single-threaded `Hash16Add` takes `308.6 ns` on Zen 4 AVX-512 (~3.2M items/s), `490.4 ns` on Zen 3 AVX2 (~2.0M items/s), and `1.006 µs` on ARM64 NEON (~1.0M items/s).
  - **Work**:
    - Add batch ingestion methods (`AddBatch`, `RemoveBatch`, and `AddWeightedBatch` / weighted entry slices — confirm ergonomic signatures on both `Hash16` and `Hash32`, plus optional `maxThreads` or respecting `GOMAXPROCS`) exploiting homomorphic associativity and commutativity.
    - For small batches (`len(items) < threshold`), execute serially with `0 allocs/op` directly into `h.core.state`.
    - For large batches, shard across `internal/parallel.ResolveWorkers` goroutines with per-worker local accumulators (`[2048]byte`) and a single final `Combine` reduction (`add16`/`add32`), preserving exact bit-for-bit commutativity and zero shared-state contention.
  - **Verification**: Differential tests (serial `Add` loop vs `AddBatch`, random permutations, empty/nil items, race detector, `0 allocs/op` below threshold) and multi-core throughput benchmarks.
  - **Target**: Multi-core bulk ingestion scaling to `20M–50M+ items/s` on 12–20 core hosts.

- [ ] **3.2 Fused XOF-into-state accumulation (`core/`, `lthash/`)**
  - **Baseline**: Each `Hash16.Add` / `Hash32.Add` spends ~37 ns on root compression, ~250 ns expanding 2 KiB XOF (`32 × 64 B` blocks) into a stack `[2048]byte` buffer (`h.core.expandItem`), and ~23 ns reading that buffer back in `add16`/`sub16`/`add32`/`sub32`.
  - **Work**:
    - Prototype a fused XOF-accumulate primitive (expanding 16-block / 32-block XOF runs directly into `[2048]byte` state via SIMD add/sub without round-tripping through a `[2048]byte` stack buffer).
    - **Strict keep-gate**: Keep ONLY if the implementation remains clean and maintainable (no sprawling code duplication across 4 ISAs) AND alternating `benchstat` verifies a clear win (~5–8% on `Hash16Add`/`Hash32Add`/`Remove`) across AVX-512, AVX2, ARM64 NEON, and WASM SIMD128 without regressing `AddWeighted` or readability.

---

## Wave 4 — Go 1.27.5 Codegen Re-Audit, Quiet Hardware Verification & v1 Release Docs

- [ ] **4.1 Go 1.27.5 codegen & gate audit**
  - Inspect `go tool objdump` and `go build -gcflags=-m` across `core/` and `lthash/` under Go `1.27.5` (`amd64` AVX-512 & AVX2, `arm64` NEON, `wasip1/wasm` SIMD128) to confirm zero unexpected heap escapes, inlining regressions, or register spill regressions.
  - Verify all gates pass cleanly:
    - `make ci` (`fmt-check`, `modernize-check`, `golangci-lint` v2.16.0 across 4 targets, `vet`, `docs-check`, `check-deps`, `test`, `race`, 22-config `cross-check`)
    - `GODEBUG` CPU-tier sweeps (`cpu.avx512f=off`, `cpu.avx2=off`, `cpu.avx=off`)
    - WASM test suites in all 4 configs (`wasip1/wasm` via `wasmtime` and `js/wasm` via `node`, both `GOEXPERIMENT=simd` and `GOEXPERIMENT=`)
    - `make fuzz` across all 8 fuzz targets (`FuzzSumAndStreaming`, `FuzzHasherUnmarshalBinary`, `FuzzBaoRoundTrip`, `FuzzExtractSliceAtParity`, `FuzzBaoUntrustedInput`, `FuzzCompressSIMDvsGeneric`, `FuzzLtHashOps`, `FuzzLtHashUnmarshalBinary`)

- [ ] **4.2 Quiet dedicated hardware verification & v1 release docs**
  - Run alternating A/B `benchstat` (`-benchtime=250ms -count=6 -benchmem`) on quiet whole-machine dedicated hosts (`cpu_cores_effective == cpu_cores`):
    - `linux/amd64` AVX-512 & AVX2 (`GODEBUG=cpu.avx512f=off`)
    - `linux/arm64` NEON
    - `wasip1/wasm` SIMD128 (`wasmtime`)
  - Operational rule for temporary cloud hosts: verify `cpu_cores_effective == cpu_cores` before benchmarking, destroy all temporary Vast.ai instances immediately after collecting logs, and confirm `0` active temporary instances via API.
  - Refresh `README.md` and `ARCHITECTURE.md` with the verified Go `1.27.5` benchmark tables and any new Wave 1–3 APIs (`lthash` batch methods, etc.) ready for v1 release.

---

## Compiler & ISA Watch-Items (Go 1.28+ / `simd` Experiment Tracking)

These items are constrained by Go `1.27`'s `simd/archsimd` intrinsic coverage and compiler support rather than repository code; track them on future Go releases rather than blocking Waves 1–4:

1. **ARM64 NEON single-core 4–64 KiB throughput (`2.02 GiB/s` vs ARMv8 SHA2 `2.29 GiB/s`)**:
   - Currently `core/compress_arm64_simd.go` uses pre-loaded `VUSHL` shift+OR pairs and `VTBL` byte shuffles (0 spills) because Go `1.27` `simd/archsimd` lacks immediate `USHR`/`SHL`/`SLI` and `REV32`/`VEXT` byte-rotate intrinsics. Re-benchmark as soon as Go `1.28+` exposes immediate NEON shifts and `VEXT`/`REV32`.
2. **WASM SIMD128 `transpose4Wasm` (`core/compress_wasm_simd.go`)**:
   - Waiting on constant-lane `i8x16.shuffle` in `simd/archsimd` for `wasm` to replace the multi-instruction transpose sequence in `transpose4Wasm` and byte-aligned rotates (`ROTR16`/`ROTR8`).
3. **Portable `simd` package (`GOEXPERIMENT=simd go doc simd`)**:
   - In Go `1.27`, the portable `simd` package carries compiler `BUG:` notices (`Calls won't work`, `SIMD-dependent var initializers don't work`), falls back to pure-Go emulation outside `amd64`/`arm64`/`wasm`, and lacks hardware permute/rotate intrinsics. Continue targeting `simd/archsimd` directly and re-evaluate once Go `1.28+` stabilizes portable `simd`.
