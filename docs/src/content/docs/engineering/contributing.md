---
title: Contributing
description: Contribution scope, the "free as in puppy" standard for new features, interleaved A/B benchmarking, and verification gates.
---

## Contribution Philosophy

Contributions to `github.com/0xCarbon/blake3` are focused on five high-leverage areas:

1. **Bug fixes** (starting with a regression test that fails before the fix)
2. **Conformance and correctness tests** (official BLAKE3/Bao vectors, differential oracles, boundary lengths, aliasing, fuzzing)
3. **Performance improvements** (backed by interleaved A/B benchmark evidence at public entry points)
4. **Documentation** (package docs, runnable examples, architecture notes, and this Starlight site)
5. **Platform enablement** (OS/arch/ISA support, `simd/archsimd` kernels, cross-compilation, CI portability)

### New Features Are "Free as in Puppy"

Following Richard Hipp's SQLite principle, bug fixes and optimizations are *free as in beer*, whereas new features and exported API surface are *free as in puppy*: accepting a feature commits maintainers to feeding, testing, optimizing, securing, and evolving it across every OS, architecture, and build profile for the project's lifetime.

Open a **Feature Proposal** issue and obtain explicit maintainer approval **before** writing code for any new feature or exported API addition. Unsolicited feature pull requests may be closed without review.

## Quality Gates

```sh title="Terminal"
make setup            # warm pinned golangci-lint v2 and enable .githooks
make check            # fmt-check, modernize-check, lint, vet, docs-check, check-deps, test (simd + scalar)
make ci               # check, race (both profiles), 22-target cross-check
make fuzz FUZZTIME=5s # auto-discovered Fuzz* targets across blake3, bao, core, lthash
make docs-site-check  # Astro / TypeScript check (isolated Node workspace)
make docs-build       # build dist/site/ and verify HTML links + Pagefind index
```

## Interleaved A/B Benchmarks

Measure performance changes on a quiet machine at public entry points (`blake3`, `bao`, `lthash`, `core`) with `make bench-ab`:

```sh title="Terminal"
go test -c -o dist/old.test .
make bench-ab OLD_BIN=dist/old.test BENCH=. BENCH_COUNT=10 BENCH_TIME=250ms
go run golang.org/x/perf/cmd/benchstat@latest dist/ab-old.txt dist/ab-new.txt
```

See the root `CONTRIBUTING.md` for full Conventional Commit and dual `Apache-2.0 OR MIT` licensing details, and [Security Policy](../security/) for vulnerability reporting.
