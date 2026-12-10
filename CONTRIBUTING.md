# Contributing to blake3

Thank you for contributing to `github.com/0xCarbon/blake3`. Contributions are
welcome for bug fixes, specification conformance tests, SIMD and scalar
optimizations, documentation, and cross-platform coverage.

## Setup

You need **Go 1.27.5 or newer**. Every build uses `CGO_ENABLED=0`; the
[Makefile](Makefile) sets it automatically and runs both the SIMD profile
(`GOEXPERIMENT=simd`) and the portable scalar profile (`GOEXPERIMENT=`).

```sh
make check   # fmt-check, modernize-check, golangci-lint v2, vet, docs-check, check-deps, and test (both profiles)
make race    # go test -race in both profiles
make ci      # check, race, and 22-target cross-check
make bench   # run benchmarks with -benchmem
```

Run `make check` and `make race` locally before opening a pull request.

## Rules

- **Standard library only.** The module imports nothing outside the Go
  standard library; `make checkdeps` enforces zero external dependencies
  across every shipped `GOOS`/`GOARCH` and both build profiles.
- **Pure Go only — no `unsafe`, `cgo`, or assembly.** Hardware acceleration
  uses Go 1.27's standard `simd/archsimd` package strictly inside
  `core/*_simd.go` and `lthash/*_simd.go` files guarded by
  `//go:build goexperiment.simd`, each with a portable scalar fallback in
  `*_generic.go` and `*_nosimd.go`.
- **SIMD and scalar parity.** Both `GOEXPERIMENT=simd` and `GOEXPERIMENT=`
  must compile cleanly and produce bit-identical results across all tests
  and target architectures (`amd64`, `arm64`, `386`, `riscv64`, `wasm`).
- **Fast paths never own semantics.** Every SIMD kernel, buffer-reuse path,
  or parallel fan-out must be pinned by differential tests against the
  scalar path and the official BLAKE3 and Bao test vectors, including
  boundary sizes, single-bit corruptions, and stream truncations.
- **Allocation discipline.** Hot paths (`Sum256`, `Write`, `DeriveKey`,
  `XOF`, `bao.VerifyBuf`, `bao.VerifyChunk`) are checked with
  `-gcflags=-m` and `-benchmem`; avoid introducing unintended heap escapes.

## Benchmarks

Measure performance changes at the public API entry points (`blake3`, `bao`,
and `core`) on a quiet machine with at least 6 runs per configuration:

```sh
make bench-simd BENCH_COUNT=6
make bench-scalar BENCH_COUNT=6
```

Include the Go version, `GOEXPERIMENT`, CPU model, OS/arch, and raw
benchmark output in the pull request description.

## Pull Requests

1. Fork the repository and create a focused branch.
2. Start bug fixes with a regression test that fails before the fix.
3. Verify `make check`, `make race`, and `make lint` pass cleanly.
4. Keep changes focused on one concern and update documentation if
   observable behavior or architecture changes.

By contributing, you agree that your contributions are licensed under the
repository's licensing terms ([LICENSE-APACHE](LICENSE-APACHE) and
[LICENSE-MIT](LICENSE-MIT)).
