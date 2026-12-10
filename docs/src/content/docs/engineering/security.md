---
title: Security Policy
description: Private vulnerability reporting exclusively through GitHub Security Advisories, 30-day response SLA, and threat model across blake3, core, bao, and lthash.
---

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

Report vulnerabilities **exclusively** through GitHub Security Advisories:

- [Open a private security advisory](https://github.com/0xCarbon/blake3/security/advisories/new) (or select **Security → Report a vulnerability** in the repository).

There is no email fallback. Please **allow up to 30 days** for an initial response and triage assessment.

## What to Include

- Affected commit SHA or release tag
- Output of `go version`
- Active build profile (`GOEXPERIMENT=simd` vs `GOEXPERIMENT=`) and any `GODEBUG` CPU flags
- Target `GOOS`/`GOARCH` and CPU model or WASM runtime (when ISA-specific)
- Minimal Go reproducer or failing test case

## Threat Model Summary

`github.com/0xCarbon/blake3` audits four exported packages (`blake3`, `core`, `bao`, and `lthash`):

- **Bit-identical spec conformance and SIMD/scalar parity** across `GOEXPERIMENT=simd` and portable scalar `GOEXPERIMENT=` on every supported little- and big-endian architecture.
- **Authentic streaming output and tamper detection (`bao`)**: `bao.Decode` never writes unverified bytes to `dst`, and every verifier rejects modified payload bytes, parent hashes, overflowing/malformed headers, truncations, or trailing bytes without panicking.
- **Domain separation, constant-time `Equal`, and secret-free serialization (`lthash`)**: `Hash16` and `Hash32` maintain strict item/checksum and variant separation, compare state in constant time, and never serialize secret keys or domain contexts.
- **Hardened binary unmarshaling and aliasing safety (`blake3`, `core`, `lthash`)**: malformed serialized states and aliased/boundary-sized buffers fail safely without panics or out-of-bounds writes.

## Minimal Trusted Computing Base

Verified mechanically by `make check-deps`:

- Pure Go (`Go >= 1.27.5`, `CGO_ENABLED=0`)
- Zero external Go runtime dependencies (standard library only)
- Zero `unsafe`, zero `cgo`, and zero C/assembly/object files
- `simd/archsimd` strictly confined to `core/*_simd.go` and `lthash/*_simd.go` with bit-identical scalar fallbacks
- Isolated Node/Astro documentation workspace that never enters the Go runtime

See [Architecture](../../architecture/) and [Contributing](../contributing/) for engineering invariants.
