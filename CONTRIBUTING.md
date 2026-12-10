# Contributing to blake3

Thank you for contributing to `github.com/0xCarbon/blake3`. Before opening a
pull request, read this guide carefully — especially our policy on scope and
new features.

## Contribution Philosophy

This project welcomes and prioritizes contributions in five areas:

1. **Bug fixes** (with a regression test that fails before the fix).
2. **Conformance and correctness tests** (official BLAKE3/Bao test vectors,
   edge cases, aliasing, differential oracles, fuzz seeds, property tests).
3. **Performance improvements** (backed by interleaved A/B benchmark evidence
   at public entry points).
4. **Documentation** (package docs, runnable examples, architecture notes,
   Starlight documentation site improvements).
5. **Platform enablement** (OS, CPU architecture, ISA / `simd/archsimd`
   support, cross-compilation fixes, CI portability).

### New Features Are "Free as in Puppy"

New features and additions to the exported API require **extensive
justification**.

Following Richard Hipp's well-known SQLite principle: bug fixes and
optimizations are *free as in beer*, whereas new features and public API
surface are *free as in puppy*. Accepting a feature does not end when a pull
request merges — someone has to feed, maintain, document, test across every
OS/architecture/build profile, optimize, secure, and evolve that surface for
the entire lifetime of the project.

Therefore:

- **Open a Feature Proposal issue first.** Before writing code for any new
  feature, exported type/function, or behavioral expansion, open a
  [Feature Proposal](https://github.com/0xCarbon/blake3/issues/new?template=feature_proposal.yml)
  and secure **explicit maintainer approval**.
- **Explain why it belongs inside the library.** Show why the capability cannot
  live cleanly in caller code or an external package built on `blake3`, `bao`,
  `lthash`, or exported `core/`, analyze its long-term API and maintenance
  cost, and explain its impact on zero-dependency guarantees, security surface,
  and SIMD/scalar parity.
- **Unsolicited feature PRs may be closed without review.** Submitting code
  without prior design agreement wastes both your time and maintainer review
  capacity.

## Setup

You need **Go 1.27.5 or newer**. Every authoritative build and test runs with
`CGO_ENABLED=0`; the [Makefile](Makefile) enforces `CGO_ENABLED=0`,
`GOTOOLCHAIN=local`, `GOWORK=off`, and `GOFLAGS=-mod=readonly`, and defaults to
`GOEXPERIMENT=simd`.

```sh
make setup        # warm pinned golangci-lint v2 tool binary and enable .githooks
make check        # fmt-check, modernize-check, lint, vet, docs-check, check-deps, test (simd + scalar)
make ci           # check, race (both profiles), and 22-target cross-check
make fuzz         # auto-discover and fuzz every Fuzz* target (FUZZTIME=10s)
```

Run `make check` locally (and `make ci` for cross-platform, concurrency, or
SIMD changes) before opening a pull request.

### Documentation Site Setup (Optional)

The Astro Starlight documentation site under `docs/` uses Node.js (`>= 22.12.0`)
as an **isolated documentation-only development toolchain** locked in
`package-lock.json`. Node and npm dependencies never enter the Go runtime, and
`make check` / `make ci` remain 100% pure Go.

If your change touches `docs/` or `tools/docs/`:

```sh
npm ci
make docs             # start the local Astro Starlight dev server
make docs-site-check  # Astro and TypeScript diagnostics
make docs-build       # build dist/site/ and verify links, fragments, and Pagefind index
```

## Engineering Rules

- **Standard library only.** The Go library module imports nothing outside the
  Go standard library; `make check-deps` enforces zero external dependencies
  across all 20 shipped `GOOS`/`GOARCH` × `[simd, scalar]` target
  configurations.
- **Pure Go only — no `cgo`, no `unsafe`, no assembly.** No `.s`, `.S`, `.sx`,
  `.syso`, `.c`, or `.h` files, and no `"unsafe"` or `"C"` imports anywhere.
- **Direct `simd/archsimd`, never portable `simd`.** Hardware acceleration uses
  Go 1.27's standard `simd/archsimd` package strictly inside `core/*_simd.go`
  and `lthash/*_simd.go` files guarded by
  `//go:build <arch> && goexperiment.simd` and runtime CPU feature checks.
  Never import the portable `simd` package (Go 1.27 compiler bugs / emulation
  overhead) and never leak `archsimd` vector types into exported signatures.
- **Clean acyclic package layering.** Enforced mechanically by
  `make check-deps`:
  - `internal/` imports only stdlib and `internal/*` (never `core/`, root,
    `bao/`, or `lthash/`).
  - `core/` is intentionally exported for low-level algorithmic composition and
    imports only stdlib, `core/*`, and `internal/*` (never root, `bao/`, or
    `lthash/`).
  - Root (`blake3`) imports only stdlib, `core/`, and `internal/` (never `bao/`,
    `lthash/`, or `tools/`).
  - `bao/` and `lthash/` build on top of `core/`, `internal/`, and root without
    importing each other or `tools/`.
- **Both build profiles must match bit-for-bit.** `GOEXPERIMENT=simd` and
  scalar `GOEXPERIMENT=` (plain `go build`) must compile cleanly and pass the
  full test suite with identical outputs on every architecture, including
  32-bit (`386`, `arm`), WebAssembly (`js/wasm`, `wasip1/wasm`), and
  big-endian (`s390x`).
- **Fast paths never own semantics.** Every SIMD kernel, buffer-reuse path, or
  parallel fan-out must be pinned by differential tests against the portable
  scalar reference and official BLAKE3 and Bao test vectors across boundary
  sizes, aliasing cases, `GODEBUG=cpu.*=off` tiers, single-bit corruptions, and
  stream truncations.
- **Allocation discipline.** Hot paths (`Sum256`, `Write`, `DeriveKey`,
  `KeyDeriver`, `InitXOF`, `lthash` ops, `bao.EncodeAppend`, `bao.VerifyBuf`,
  `bao.VerifySliceAppend`, `bao.VerifyChunk`, `bao.ExtractSliceAt`,
  `bao.VerifyChunkWithProof`) are verified with allocation tests and
  `-benchmem`; avoid introducing unintended heap escapes.
- **SPDX headers.** Every `.go` file begins with
  `// SPDX-License-Identifier: Apache-2.0 OR MIT`; Makefiles and shell scripts
  begin with `# SPDX-License-Identifier: Apache-2.0 OR MIT`.

## Benchmarks and Performance Evidence

Performance pull requests must include measured, reproducible evidence on a
quiet machine at public entry points (`blake3`, `bao`, `lthash`, and `core`) —
never extrapolated or unmeasured claims.

Use interleaved A/B runs (`make bench-ab`) to cancel thermal throttling and
background noise:

```sh
# 1. Build baseline binary from main (or before your change):
go test -c -o dist/old.test .

# 2. Apply your change and run interleaved A/B rounds:
make bench-ab OLD_BIN=dist/old.test BENCH=. BENCH_COUNT=10 BENCH_TIME=250ms

# 3. Compare with benchstat:
go run golang.org/x/perf/cmd/benchstat@latest dist/ab-old.txt dist/ab-new.txt
```

To benchmark another package (for example `./bao`, `./lthash`, or `./core`),
pass `BENCH_AB_PKG=./bao` to `make bench-ab` after compiling the baseline test
binary for that package.

Include in your pull request description:

- Exact command(s) run
- `go version` and `GOEXPERIMENT` profile(s)
- CPU model and OS/architecture
- Raw benchmark / `benchstat` output (including `-benchmem` allocation counts)

## Commit Messages and Pull Requests

- Follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)
  (for example: `fix(bao): ...`, `perf(core): ...`, `docs: ...`,
  `test(lthash): ...`, `chore(ci): ...`).
- Keep each pull request focused on a single concern.
- Start every bug fix with a regression test that fails on the current code for
  the intended defect.
- Add an entry under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for any
  user-visible change.

## Licensing and Code of Conduct

By submitting a contribution, you agree that your contribution is dual-licensed
under the [Apache License 2.0](LICENSE-APACHE) and the
[MIT License](LICENSE-MIT), at the recipient's option, with no additional terms
or conditions.

Participation in this project is governed by our
[Code of Conduct](CODE_OF_CONDUCT.md).
