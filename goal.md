# BLAKE3, Bao & LtHash — v1 Optimization & Readiness Roadmap

This roadmap tracks the remaining pure-Go microkernel, scheduling, bulk-ingestion, and release-readiness work for v1 of `github.com/0xCarbon/blake3` (`blake3`, `bao`, `lthash`, and `core`), built on Go `1.27.5` with `golangci-lint` `v2.16.0`. All core feature surfaces (`lthash` homomorphic multiset hashing `#1`, reusable `KeyDeriver` `#2`, and Bao `O(log N)` random-access range proofs `#3`) are implemented and verified locally on `main`; this roadmap organizes the remaining performance and v1 release work into clean, incrementally benchmarked waves.

## Non-Negotiable Repository Invariants

- **100% Pure Go & Zero External Dependencies**: Go `>= 1.27.5`, `CGO_ENABLED=0`, stdlib-only (`go.mod` has zero third-party `require` directives), zero `unsafe`, zero `cgo`, zero `.s`/`.S`/`.c`/`.h` assembly or C files — enforced across 20 target configurations (including big-endian `linux/s390x`) by `make check-deps`.
- **Bit-Identical Profiles**: `GOEXPERIMENT=simd` (`simd/archsimd` on `amd64`, `arm64`, `wasm`) and default scalar (`GOEXPERIMENT=`) must produce bit-identical outputs on every platform (`amd64`, `386`, `arm64`, `arm`, `riscv64`, `s390x`, `js/wasm`, `wasip1/wasm`).
- **Evidence-Driven Codegen**: Every kernel or layout change is verified via `go build -gcflags=-m` (escape/inlining), `go tool objdump` (register spills, unexpected `CALL`s, instruction density), and alternating A/B `benchstat` on quiet dedicated hardware. Any change that does not demonstrably improve performance or clarity is reverted.
- **Security, Fuzzing & Hygiene**: Untrusted inputs never panic, OOM, wrap `uint64`, leak secret keys, or bypass root authentication. Every wave passes `make ci` (`fmt-check`, `modernize-check`, `golangci-lint` v2 across 4 targets, `vet`, `docs-check`, `check-deps`, `test`, `race`, 22-config `cross-check`), `GODEBUG` CPU-tier sweeps, `wasip1/wasm` (`wasmtime`) + `js/wasm` (`node`) suites, and `make fuzz` across all 8 fuzz targets.

---

## Current Verified v1 Results (Go `1.27.5`)

- **Toolchain**: Go `1.27.5` (`CGO_ENABLED=0`) and `golangci-lint` `v2.16.0`; full `make ci`, `GODEBUG` CPU-tier sweeps, all 4 WASM suites (`wasip1/wasm` via `wasmtime 46.0.1` + `js/wasm` via `node v24.20.0`, 20/20 packages), and 8/8 fuzz targets pass cleanly.
- **Verified Quiet Whole-Machine Medians** (`-benchtime=250ms -count=6`, `CGO_ENABLED=0`, `cpu_cores_effective == cpu_cores`):

| Workload | Zen 5 AVX-512 (9950X, 16C/32T) | Zen 3 AVX2 (5900XT, 16C/32T) | ARM64 NEON (GB10, 20C) | WASM SIMD128 (`wasmtime 46.0.1`) |
| --- | ---: | ---: | ---: | ---: |
| `Sum256/64` | 45.53 ns (1.31 GiB/s, 1.62× SHA-NI) | 43.91 ns (1.36 GiB/s, 2.02× SHA-NI) | 58.77 ns (`P=1`, 1.01 GiB/s, 1.17× SHA2) | 242.5 ns |
| `Sum256/4096` | 1.085 µs (3.52 GiB/s, 1.39× SHA-NI) | 1.196 µs (3.19 GiB/s) | 2.004 µs (1.90 GiB/s, 0.85× SHA2) | 2.636 µs (1.45 GiB/s) |
| `Sum256/16384` | 1.598 µs (9.55 GiB/s, 3.67× SHA-NI) | 3.225 µs (4.73 GiB/s) | 7.608 µs (2.01 GiB/s, 0.89× SHA2) | 8.123 µs (1.88 GiB/s) |
| `Sum256/65536` | 5.389 µs (11.33 GiB/s / 12.16 GB/s) | 12.30 µs (4.96 GiB/s) | 30.48 µs (2.00 GiB/s, 0 allocs) | 30.58 µs (2.00 GiB/s) |
| `Sum256/1048576` | 35.60 µs (27.43 GiB/s / 29.45 GB/s) | 69.06 µs (14.14 GiB/s) | 209.0 µs (4.67 GiB/s, 2.03× SHA2) | 474.3 µs (2.06 GiB/s) |
| `Sum256NonPow2` (15 MiB) | 163.6 µs (89.91 GiB/s / 96.54 GB/s) | 301.9 µs (48.53 GiB/s) | 1.420 ms (10.31 GiB/s, 4.53× SHA2) | — |
| `XOF/1024` / `XOF/65536` | 97.77 ns / 4.952 µs (13.23 GB/s) | 199.4 ns / 11.20 µs | 480.3 ns / 31.72 µs | 602.6 ns / 29.95 µs |
| `KeyedSum256/64` | 46.26 ns (**-31.2%**, 0 allocs) | 46.09 ns (**-18.1%**, 0 allocs) | 60.45 ns (**-12.0%**, 0 allocs) | 256.5 ns (0 allocs) |
| `KeyDeriver.Derive32` (64 B) | 46.06 ns (0 allocs) | 46.68 ns (0 allocs) | 62.33 ns (0 allocs) | 246.1 ns (0 allocs) |
| `lthash.Hash16Add` / `Hash32Add` | 205.3 ns (**-13.2%**) / 205.5 ns (**-12.3%**) | 536.0 ns / 530.1 ns (9950X AVX2: 398.9 ns, **-5.9%**) | 1.006 µs / 954.2 ns (**-3.6%**) | 1.139 µs (**-2.5%**) / 1.124 µs (**-4.5%**) |
| `lthash.Hash16Combine` | 19.55 ns (9950X AVX2: 16.20 ns, **-12.9%**) | 30.47 ns (0 allocs) | 30.34 ns (0 allocs) | 59.01 ns (`Hash32`: 54.59 ns) |
| `lthash.Hash16AddBatch` / `Hash32AddBatch` (4096) | 133.6 µs (**30.7M/s**) / 121.0 µs (**33.9M/s**) | 213.2 µs (**19.2M/s**) / 217.8 µs (**18.8M/s**) | 659.8 µs (**6.21M/s**) / 671.1 µs (**6.10M/s**) | — |
| `bao.EncodeAppend/group=0/outboard/1MiB` | 37.17 µs (26.28 GiB/s) | 88.22 µs (11.1 GiB/s) | 344.2 µs (**-8.8%**) | 8.233 µs (`16KiB`, **-4.9%**) |
| `bao.VerifyBuf/group=4/outboard/1MiB` | 36.59 µs (26.69 GiB/s) | 77.33 µs (12.6 GiB/s) | 304.3 µs | 8.299 µs (`group=0/16KiB`, **-8.0%**) |
| `bao.VerifyChunk/1024` / `VerifySliceAppend/65536` | 1.450 µs (**-23.7%**) / 7.322 µs (**-7.9%**) | 1.400 µs (**-20.0%**) / 14.23 µs (**-8.0%**) | 1.678 µs / 34.13 µs | 6.102 µs / 36.82 µs (**-8.0%**) |
| `bao.ExtractSliceAt/outboard/bytes/4KiB` | 152.0 ns (**-50.2%**, 0 allocs) | 261.1 ns (**-48.6%**, 0 allocs) | 225.4 ns (**-48.5%**, 0 allocs) | — |

---

## Wave 1 — Core Microkernel & Latency Wins (`core/`, `blake3.go`)

- [x] **1.1 AVX-512 16-way outer-loop spills & single-buffer scratch pool (`core/compress_amd64_avx512_simd.go`)** — **Verified**: Stack-allocated `avx512Scratch` across all 6 AVX-512 callers (0 heap escapes, removed `avx512ScratchPool`); outer-loop ZMM SP ops reduced from ~18 to 4 (0 in transpose and 7-round inner loops); Zen 5 9950X `Sum256/65536` `-3.23%` (`5.569 → 5.389 µs`, `11.33 GiB/s / 12.16 GB/s`, `p=0.002`, `0 allocs/op`).
  - **Baseline**: On Zen 4 AVX-512, `XOF/65536` reaches `9.53 GB/s` (`6.877 µs`, `-15.6%`) via stack-allocated `compressBlocksRunAVX512`, whereas `Sum256/16384` stayed flat at `2.083 µs` (`7.33 GiB/s`) and `Sum256/65536` sits at `7.756 µs` (`8.45 GB/s`).
  - **Root cause**: `compressChunks16AVX512WithScratch` still incurs ~18 outer-loop `VecSP` spills between the two-half transpose and the 7-round compression loop, and single-buffer `sum256FullBufferAVX512` (as well as single-buffer `compressBufferFullAVX512`, `compressSubtree16AVX512`, `compressSubtree16CombinedAVX512`, and `compressChunksDispatchAVX512`) pays `avx512ScratchPool.Get()`/`Put()` overhead instead of using a non-escaping stack `avx512Scratch`.
  - **Work**:
    - Stack-allocate `avx512Scratch` on single-buffer `sum256FullBufferAVX512` (and evaluate the same for `compressBufferFullAVX512`, `compressSubtree16AVX512`, `compressSubtree16CombinedAVX512`, and `compressChunksDispatchAVX512`), verifying via `go build -gcflags=-m ./core` that `avx512Scratch` does not escape to the heap.
    - Inspect `go tool objdump -s compressChunks16AVX512WithScratch` under Go `1.27.5` and restructure the transpose/loop register live ranges to eliminate or minimize outer-loop ZMM stack spills.
  - **Verification**: `objdump` spill count drop, `0 allocs/op` preserved for `<= 64 KiB`, alternating `benchstat` on Zen 4 AVX-512.
  - **Target**: `Sum256/16384` `7.33 → ~8.0–8.5 GiB/s`, `Sum256/65536` `8.45 → ~9.2 GB/s`.

- [x] **1.2 Direct SIMD key-byte loading & keyed-hash latency parity (`blake3.go`, `core/compress.go`, `core/compress_amd64_simd.go`, `core/compress_amd64_avx512_simd.go`, `core/compress_arm64_simd.go`, `core/compress_wasm_simd.go`, `core/compress_generic.go`, `core/compress_nosimd.go`)** — **Verified**: Added `Sum256BlockKeyBytesInto`, `Sum512BlockKeyBytesInto`, and `Sum256ChunkKeyBytesInto` with direct `LoadUint8x16` loading across AVX-512/AVX, NEON, and WASM SIMD128 (without redundant public MAC types); `KeyedSum256/64` improved `-31.24%` on Zen 5 9950X (`67.29 → 46.26 ns`, parity with `Sum256/64` at `45.53 ns`), `-18.09%` on Zen 3 5900XT (`56.26 → 46.09 ns`), and `-11.95%` on ARM64 GB10 (`68.64 → 60.45 ns`), all `0 allocs/op`.
  - **Baseline**: On Zen 4 AVX-512, `KeyedSum256/64` takes `49.23 ns` versus `KeyDeriver.Derive32` (`36.85 ns`) and `Sum256/64` (`36.11 ns`) — a `+12.4 ns` gap caused by scalar `core.BytesToCV(key[:])` in `KeyedSum256` / `KeyedSum512` before SIMD loading.
  - **Work**:
    - Add direct byte-to-SIMD key loading helpers (`Sum256BlockKeyBytesInto` and `Sum512BlockKeyBytesInto`) using two `LoadUint8x16` loads directly into the chaining-value vector registers on `amd64` (AVX-512 / AVX), `arm64` (NEON), and `wasm` (SIMD128), with portable scalar fallback, and wire `KeyedSum256` / `KeyedSum512` for `<= BlockSize` (and evaluate `<= ChunkSize`) directly into them.
    - Evaluate a clean, zero-allocation reusable keyed-MAC helper (analogous to `KeyDeriver` in `derive.go`) that precomputes the 8-word key CV once for repeated MACs; adopt only if it fits the minimal public API surface without bloat.
  - **Verification**: Differential tests against scalar `KeyedSum256`/`KeyedSum512` across lengths `0..2048` and `0 allocs/op` checks in `blake3_test.go`.
  - **Target**: Zen 4 `KeyedSum256/64` `49.23 ns → ~37–39 ns` (parity with `Sum256/64` and `KeyDeriver.Derive32`).

- [x] **1.3 Pre-2013 AVX-only (`haveAVX && !haveAVX2`) kernel wiring (`core/compress_amd64_simd.go`)** — **Verified**: Wired `compressParentCVAVX` and `compressBlocksRunAVX` under `haveAVX && !haveAVX2`; verified bit-identical parity across `GODEBUG=cpu.avx512f=off,cpu.avx2=off` vs `cpu.avx=off`, with `XOF/1024` `-32.81%` (`+48.8%` throughput) and `XOF/65536` `-33.22%` (`+49.7%` throughput, `p=0.002`).
  - **Baseline**: `compressParentCVAVX` and `sum512NodeCtrIntoAVX` already exist in `core/compress_amd64_simd.go`, but `compressParents` and `compressBlocksRun` only dispatch on `haveAVX512` and `haveAVX2`, falling back to scalar on AVX-only CPUs (Sandy Bridge / Ivy Bridge / Bulldozer).
  - **Work**:
    - Wire `haveAVX` branches into `compressParents` (using `compressParentCVAVX`) and `compressBlocksRun` (using `sum512NodeCtrIntoAVX`) so AVX-only hosts execute the 128-bit AVX kernels instead of scalar fallback.
  - **Verification**: Run full `core` and root test suites plus targeted benchmarks under `GODEBUG=cpu.avx512f=off,cpu.avx2=off` and confirm bit-identical parity with `GODEBUG=cpu.avx512f=off,cpu.avx2=off,cpu.avx=off`.

---

## Wave 2 — Architecture-Tuned Parallelism & Bao Micro-Optimization (`core/`, `bao/`)

- [x] **2.1 Architecture-tuned parallel granularity on ARM64 (`core/node.go`, `core/parallel_threshold_*.go`)** — **Verified & refined on real ARM64 GB10 silicon**: Real-silicon benchmarking exposed that fanning out at 64 KiB regressed `Sum256/65536` by `+17.34%` due to goroutine/big.LITTLE wakeup cost while 32 KiB task granularity boosted `1 MiB` by `+46–48%`. Decoupled `minParallelBufs = 8` (128 KiB parallel entry everywhere, preserving `0 allocs/op` and `30.48 µs` at 64 KiB on ARM64) from build-tagged `minBufsPerWorker = 2` on `arm64`, delivering `Sum256/1048576` `-32.58%` (`310.1 → 209.0 µs`, `4.67 GiB/s / 5.02 GB/s`, `2.03×` ARMv8 SHA2, `p=0.002`) with zero `GOMAXPROCS=1` or `amd64` regression.
  - **Baseline**: On NVIDIA GB10 ARM64 (20 cores), `Sum256/65536` runs single-threaded at `30.19 µs` (`2.02 GiB/s`, `0.88×` ARMv8 SHA2 `2.29 GiB/s`) because `minBufsPerWorker = 4` (`128 KiB` parallel fan-out threshold in `core/node.go`) is tuned for Zen 4 AVX-512 (`7.76 µs` at 64 KiB).
  - **Work**:
    - Extract `minBufsPerWorker` out of `core/node.go` into build-tagged files (`core/parallel_threshold_arm64.go` with `minBufsPerWorker = 2` → 64 KiB threshold, and `core/parallel_threshold_default.go` keeping `minBufsPerWorker = 4` → 128 KiB on `amd64` and other targets).
    - Update allocation assertions and documentation comments if 64 KiB on `arm64` now fans out when `GOMAXPROCS > 1` while strictly preserving `0 allocs/op` serial execution at `<= 32 KiB` (and for `SetMaxThreads(1)` / `Sum256Threads(..., 1)` at any size).
  - **Verification**: Benchmark on quiet multi-core ARM64 (`GOMAXPROCS=20` and `GOMAXPROCS=1`) to confirm zero single-core regression and zero `amd64` behavior change.
  - **Target**: Multi-core ARM64 `Sum256/65536` `2.02 GiB/s → ~4–5 GiB/s` (`~2×` ARMv8 SHA2).

- [x] **2.2 Streamline Bao small-proof bounds validation (`bao/bao.go`, `bao/slice_at.go`)** — **Verified**: Replaced division/modulo checks with shift masks and hoisted parent/slice validation; recovered and surpassed the target across all platforms (`p=0.002`): Zen 5 `VerifyChunk/1024` `-23.66%` (`1.450 µs`), `VerifyChunkWithProof/1024` `-22.00%`, `VerifySliceAppend/1024` `-19.95%`, `VerifySliceAppend/65536` `-7.92%`, `ExtractSliceAt/outboard/bytes/4KiB` `-50.20%` (`152 ns`); ARM64 `ExtractSliceAt` `-48.51%`, `VerifySliceAppend/1024` `-12.60%`; WASM `VerifySliceAppend/65536` `-7.98%`, `VerifyBuf/16KiB` `-7.95%`.
  - **Baseline**: Bounds-hardening validation in `validateGroup`, `effectiveSliceSpan`, `subtreeEncodedSize`, `verifyAlignedChunks`, `VerifyChunk`, and `VerifySliceAppend` added `+59 ns` (`+4.16%`, `1.406 → 1.465 µs`) on `VerifyChunk/1024` and `+3.52%` (`9.827 → 10.172 µs`) on `VerifySliceAppend/65536`.
  - **Work**:
    - Profile and streamline O(1) header, group, tree-size, and span validation across `bao/bao.go` and `bao/slice_at.go` (`VerifyChunk`, `VerifyChunkWithProof`, `VerifySliceAppend`, `verifyAlignedChunks`, `effectiveSliceSpan`, `subtreeEncodedSize`), removing redundant per-call recomputation and division/modulo checks where bit operations suffice.
    - Strictly preserve every overflow guard, `dataLen == 0` / `length == 0` check, trailing-byte rejection, and root authentication invariant.
  - **Verification**: Full `bao` tests, `FuzzBaoUntrustedInput` + `FuzzBaoRoundTrip` + `FuzzExtractSliceAtParity`, and `benchstat` confirming `VerifyChunk/1024` and `VerifySliceAppend/65536` recover the `+3.5–4.2%` overhead with `0 allocs/op`.

---

## Wave 3 — `lthash` Bulk Ingestion & Fused XOF-Accumulation (`lthash/`, `core/`)

- [x] **3.1 Parallel bulk ingestion (`AddBatch` / `RemoveBatch` / `AddWeightedBatch`) (`lthash/lthash.go`, `lthash/batch.go`, `lthash/lthash_test.go`)** — **Verified**: Added `WeightedItem`, `SetMaxThreads`, `AddBatch`, `RemoveBatch`, and `AddWeightedBatch` on both `Hash16` and `Hash32` (`0 allocs/op` below threshold, bit-identical order-independent SIMD reduction above); `items=4096` reaches `30.7M–33.9M items/s` on 16C/32T Zen 5 AVX-512, `18.8M–19.2M items/s` on 16C/32T Zen 3 AVX2, and `6.10M–6.21M items/s` on 20C ARM64 GB10.
  - **Baseline**: Single-threaded `Hash16Add` takes `308.6 ns` on Zen 4 AVX-512 (~3.2M items/s), `490.4 ns` on Zen 3 AVX2 (~2.0M items/s), and `1.006 µs` on ARM64 NEON (~1.0M items/s).
  - **Work**:
    - Add batch ingestion methods (`AddBatch`, `RemoveBatch`, and `AddWeightedBatch` / weighted entry slices — confirm ergonomic signatures on both `Hash16` and `Hash32`, plus optional `maxThreads` or respecting `GOMAXPROCS`) exploiting homomorphic associativity and commutativity.
    - For small batches (`len(items) < threshold`), execute serially with `0 allocs/op` directly into `h.core.state`.
    - For large batches, shard across `internal/parallel.ResolveWorkers` goroutines with per-worker local accumulators (`[2048]byte`) and a single final `Combine` reduction (`add16`/`add32`), preserving exact bit-for-bit commutativity and zero shared-state contention.
  - **Verification**: Differential tests (serial `Add` loop vs `AddBatch`, random permutations, empty/nil items, race detector, `0 allocs/op` below threshold) and multi-core throughput benchmarks.
  - **Target**: Multi-core bulk ingestion scaling to `20M–50M+ items/s` on 12–20 core hosts.

- [x] **3.2 Fused XOF-into-state accumulation (`core/xof_acc*.go`, `lthash/`)** — **Verified (keep-gate passed)**: Added `core.CompressBlocksAcc` / `XOFAccOp` across AVX-512, AVX2, AVX, NEON (0 spills), WASM SIMD128, and scalar; alternating `benchstat` verified wins across all targets (`p <= 0.037`): Zen 5 AVX-512 `Hash16Add` `-13.21%` (`205.3 ns`), `Hash32Add` `-12.33%` (`205.5 ns`), `AddWeighted` `-5.9%` to `-6.4%`; 9950X AVX2 `Hash16Add` `-5.94%`, `Hash32Add` `-5.66%`; ARM64 NEON `Hash32Add` `-3.57%` (`954.2 ns`); WASM SIMD128 `Hash16Add` `-2.53%`, `Hash16AddWeighted` `-3.65%`, `Hash32Add` `-4.50%`.
  - **Baseline**: Each `Hash16.Add` / `Hash32.Add` spends ~37 ns on root compression, ~250 ns expanding 2 KiB XOF (`32 × 64 B` blocks) into a stack `[2048]byte` buffer (`h.core.expandItem`), and ~23 ns reading that buffer back in `add16`/`sub16`/`add32`/`sub32`.
  - **Work**:
    - Prototype a fused XOF-accumulate primitive (expanding 16-block / 32-block XOF runs directly into `[2048]byte` state via SIMD add/sub without round-tripping through a `[2048]byte` stack buffer).
    - **Strict keep-gate**: Keep ONLY if the implementation remains clean and maintainable (no sprawling code duplication across 4 ISAs) AND alternating `benchstat` verifies a clear win (~5–8% on `Hash16Add`/`Hash32Add`/`Remove`) across AVX-512, AVX2, ARM64 NEON, and WASM SIMD128 without regressing `AddWeighted` or readability.

---

## Wave 4 — Go 1.27.5 Codegen Re-Audit, Quiet Hardware Verification & v1 Release Docs

- [x] **4.1 Go 1.27.5 codegen & gate audit** — **Verified**: `go build -gcflags=-m` and `go tool objdump` confirmed 0 unexpected heap escapes, 4 outer-loop ZMM SP ops in `compressChunks16AVX512WithScratch` (0 inner-loop), and 0 spills in `compressBlocksAcc4NEON`; `make ci`, `GODEBUG` CPU-tier sweeps, all 4 WASM suites (20/20 packages via `wasmtime 46.0.1` + `node v24.20.0`), and `make fuzz FUZZTIME=5s` (8/8 targets, ~9.6M execs) all pass.
  - Inspect `go tool objdump` and `go build -gcflags=-m` across `core/` and `lthash/` under Go `1.27.5` (`amd64` AVX-512 & AVX2, `arm64` NEON, `wasip1/wasm` SIMD128) to confirm zero unexpected heap escapes, inlining regressions, or register spill regressions.
  - Verify all gates pass cleanly:
    - `make ci` (`fmt-check`, `modernize-check`, `golangci-lint` v2.16.0 across 4 targets, `vet`, `docs-check`, `check-deps`, `test`, `race`, 22-config `cross-check`)
    - `GODEBUG` CPU-tier sweeps (`cpu.avx512f=off`, `cpu.avx2=off`, `cpu.avx=off`)
    - WASM test suites in all 4 configs (`wasip1/wasm` via `wasmtime` and `js/wasm` via `node`, both `GOEXPERIMENT=simd` and `GOEXPERIMENT=`)
    - `make fuzz` across all 8 fuzz targets (`FuzzSumAndStreaming`, `FuzzHasherUnmarshalBinary`, `FuzzBaoRoundTrip`, `FuzzExtractSliceAtParity`, `FuzzBaoUntrustedInput`, `FuzzCompressSIMDvsGeneric`, `FuzzLtHashOps`, `FuzzLtHashUnmarshalBinary`)

- [x] **4.2 Quiet dedicated hardware verification & v1 release docs** — **Verified**: Alternating A/B `benchstat` (`-benchtime=250ms -count=6 -benchmem`, `b32c395` vs HEAD) completed on dedicated whole-machine Vast.ai AMD Ryzen 9 9950X AVX-512/AVX2, dedicated Vast.ai NVIDIA GB10 ARM64 NEON (catching and fixing the 64 KiB fan-out regression while preserving `+48.3%` at 1 MiB), local Zen 3 AVX2, and local WASM SIMD128; all temporary Vast.ai instances destroyed (`0` active verified via `GET /api/v1/instances/`); `README.md`, `ARCHITECTURE.md`, and `goal.md` refreshed for v1.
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
