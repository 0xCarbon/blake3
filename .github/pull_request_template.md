## Summary

Describe what changed and why. Link the related issue (`Fixes #...` or approved Feature Proposal `#...`).

## Checklist

- [ ] `make check` passes cleanly across both `GOEXPERIMENT=simd` and `GOEXPERIMENT=` (scalar) profiles.
- [ ] Bug fixes include a regression test that fails before the fix.
- [ ] Performance changes include interleaved A/B benchmark evidence (`make bench-ab` + `benchstat`) with command, `go version`, `GOEXPERIMENT`, CPU, OS, and raw output.
- [ ] Zero new external Go dependencies, zero `unsafe`, zero `cgo`, zero assembly, and `simd/archsimd` stays confined to `core/*_simd.go` and `lthash/*_simd.go`.
- [ ] New features or exported API additions reference a prior **approved Feature Proposal** issue.
- [ ] Documentation site changes (if any) pass `make docs-site-check` and `make docs-build`.
- [ ] User-visible changes are recorded under `## [Unreleased]` in `CHANGELOG.md`.
- [ ] I agree that this contribution is dual-licensed under `Apache-2.0 OR MIT`.
