# AGENTS.md

Standing engineering rules for humans and coding agents working in
`github.com/0xCarbon/blake3`.

- **Go >= 1.27.5, `CGO_ENABLED=0` everywhere.** Build, vet, lint, test, and
  benchmark with `CGO_ENABLED=0`, `GOTOOLCHAIN=local`, `GOWORK=off`, and
  `GOFLAGS=-mod=readonly`. The only `CGO_ENABLED=1` exception is Go's
  diagnostic race detector (`make race`), which never ships build artifacts or
  benchmark evidence.
- **Dual-profile parity (`GOEXPERIMENT=simd` and `GOEXPERIMENT=`).** Both the
  SIMD profile (`GOEXPERIMENT=simd`, the `Makefile` default) and the portable
  scalar profile (`GOEXPERIMENT=`, plain `go build`) must compile cleanly and
  pass every test with bit-identical results across all supported targets
  (including 32-bit `386`/`arm`, `js/wasm`, `wasip1/wasm`, and big-endian
  `s390x`).
- **`simd/archsimd` confinement — no portable `simd`, `unsafe`, `cgo`, or
  assembly.** Direct `simd/archsimd` imports are permitted strictly inside
  `core/*_simd.go` and `lthash/*_simd.go` behind explicit
  `//go:build <arch> && goexperiment.simd` tags and runtime CPU feature checks
  (`archsimd.X86.AVX512()`, `AVX2()`, `AVX()`). Never import portable `"simd"`
  (Go 1.27 compiler bugs / emulation overhead), `"unsafe"`, or `"C"`, never add
  `.s`/`.S`/`.sx`/`.syso`/`.c`/`.h` files, and never leak `archsimd` types into
  exported APIs.
- **Exported `core/` vs. private `internal/` and acyclic layering.** Enforced
  mechanically by `tools/checkdeps`:
  - `internal/` (`internal/parallel`): strictly internal concurrency and
    cache-line padding plumbing hidden from external modules. May import stdlib
    and `internal/*` only — never `core/`, root (`blake3`), `bao/`, or
    `lthash/`.
  - `core/`: intentionally **exported** (not `internal/`) so external consumers
    can compose low-level BLAKE3 compression kernels, `Node`, `TreeStack`, and
    XOF primitives directly without Go's `internal/` import restriction. May
    import stdlib, `core/*`, and `internal/*` only — never root, `bao/`, or
    `lthash/`.
  - Root (`blake3`): idiomatic public hashing facade (`Sum*`, `KeyedSum*`,
    `DeriveKey`, `KeyDeriver`, `Hasher`, `OutputReader`). May import stdlib,
    `core/*`, and `internal/*` only — never `bao/`, `lthash/`, or `tools/`.
  - `bao/` and `lthash/`: higher-level verified streaming and homomorphic
    multiset hashing packages built on `core/`, `internal/`, and root without
    importing each other or `tools/`.
- **Zero external Go dependencies (stdlib only).** `go.mod` carries zero
  `require` directives; `make check-deps` audits all 20
  `GOOS`/`GOARCH` × `[simd, scalar]` configs. `tools/golangci-lint.mod` pins
  the dev-only `golangci-lint v2` tool binary and is never imported by any
  library package.
- **Isolated documentation toolchain.** The Astro Starlight site under `docs/`
  and `tools/docs/` uses Node/npm locked in `package-lock.json` strictly as a
  documentation-only dev tool. It must never enter the Go runtime or Go module
  graph, and `make check` / `make ci` must remain 100% pure Go without Node.
- **Greenfield v1 hygiene — no legacy or compatibility shims.** Unless a
  published major version contract explicitly requires backward compatibility,
  never add legacy shims, dead fallback branches, or compatibility glue. Keep
  code direct, minimal, and idiomatic Go 1.27.
- **RED/GREEN and adversarial testing.** Start bug fixes with a test that fails
  for the exact defect before the fix. Pin fast paths (SIMD, buffer reuse,
  parallelism) to the scalar reference and official BLAKE3/Bao vectors across
  boundary sizes, aliasing cases, `GODEBUG=cpu.*=off` tiers, and fuzz targets.
- **Evidence-only benchmarks.** Never claim speedups without measured
  interleaved A/B runs (`make bench-ab`) on quiet hardware, reporting the exact
  command, `go version`, `GOEXPERIMENT`, CPU, OS, and raw output.
- **SPDX headers and Conventional Commits.** Every `.go` file begins with
  `// SPDX-License-Identifier: Apache-2.0 OR MIT`; Makefiles and scripts begin
  with `# SPDX-License-Identifier: Apache-2.0 OR MIT`. Use Conventional Commits
  (`feat:`, `fix:`, `perf:`, `docs:`, `test:`, `refactor:`, `chore:`).
- **Verification before finishing.** Run `make check` (and `make ci` +
  `GODEBUG` CPU-tier sweeps + WASM tests when touching kernels or build logic,
  and `make docs-site-check && make docs-build` when touching `docs/` or
  `tools/docs/`).
