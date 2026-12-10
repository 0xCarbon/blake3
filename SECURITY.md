# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `main` / latest release | yes |
| older releases | no |

## Reporting a Vulnerability

**Do NOT open a public GitHub issue for security vulnerabilities.**

Report vulnerabilities **exclusively** through GitHub Security Advisories:

- Open a private advisory directly at
  [https://github.com/0xCarbon/blake3/security/advisories/new](https://github.com/0xCarbon/blake3/security/advisories/new)
  (or navigate to the repository's **Security** tab and click **Report a
  vulnerability**).

There is no email fallback; all vulnerability reports, triage, and coordinated
disclosure happen inside GitHub Security Advisories so reports remain
authenticated, encrypted in transit, and tracked with the maintainer team.

### Response Timeline

Please **allow up to 30 days** for an initial response and triage assessment.
We will communicate triage findings, fix timelines, and coordinated disclosure
details directly on the private advisory thread.

### What to Include in Your Report

To help maintainers reproduce and validate the issue quickly, please include:

- Affected commit SHA or release tag
- Output of `go version`
- Build profile (`GOEXPERIMENT=simd` vs `GOEXPERIMENT=`) and any `GODEBUG` CPU
  flags
- Target `GOOS` and `GOARCH` (and CPU model or WASM runtime if ISA-specific)
- A minimal Go reproducer or failing test case (ideal)
- Expected behavior vs. observed behavior and potential security impact

## Threat Model

`github.com/0xCarbon/blake3` provides four exported packages: cryptographic
hashing (`blake3`), low-level compression and Merkle-tree primitives (`core`),
verified streaming (`bao`), and homomorphic multiset hashing (`lthash`).

### Untrusted-Input Surfaces

- **Package `blake3`:** untrusted message bytes, keys, context strings, XOF
  offsets, and serialized hasher states passed to `Hasher.UnmarshalBinary`.
- **Package `core`:** untrusted blocks, chunks, chaining values, parent pairs,
  and aliased input/output buffers passed to compression, tree-reduction, and
  fused XOF-accumulation entry points (`Compress*`, `Sum256*`, `Sum512*`,
  `TreeStack`, `MergeEigentree`, `CompressBlocksAcc`).
- **Package `bao`:** untrusted combined or outboard Bao encodings, slices,
  range-proof streams, length headers, and chunk proofs passed to `bao.VerifyBuf`,
  `bao.Decode`, `bao.ExtractSlice`, `bao.ExtractSliceAt`, `bao.VerifySlice`,
  `bao.VerifySliceAppend`, `bao.VerifyChunk`, and `bao.VerifyChunkWithProof`.
- **Package `lthash`:** untrusted multiset items, signed weights, item batches,
  streaming item hashers, and 2056-byte serialized accumulator states passed to
  `Hash16.UnmarshalBinary` and `Hash32.UnmarshalBinary`.

### Security Guarantees

What counts as a security vulnerability in this repository:

- **Specification conformance and SIMD/scalar parity.** Outputs across `blake3`
  (regular, keyed MAC, key derivation, `KeyDeriver`, seekable XOF), `core`,
  `bao`, and `lthash` must match the official BLAKE3 and Bao specifications and
  produce bit-identical results across `GOEXPERIMENT=simd` (AVX-512, AVX2, AVX,
  NEON, WASM SIMD128) and portable scalar `GOEXPERIMENT=` on every supported
  little- and big-endian architecture.
- **Authentic streaming output (`bao`).** `bao.Decode` must never write
  unverified bytes to `dst`. On any hash mismatch, truncation, or root failure,
  `Decode` returns `ok == false` and emits at most the verified authentic prefix
  preceding the failure.
- **Tamper detection (`bao`).** `bao.VerifyBuf`, `bao.VerifySlice`,
  `bao.VerifySliceAppend`, `bao.VerifyChunk`, and `bao.VerifyChunkWithProof`
  must reject any modified payload byte, parent hash, length header, truncated
  stream, or trailing bytes, and must always authenticate the root on empty
  files and zero-length slices.
- **Domain separation, constant-time equality, and secret-free serialization
  (`lthash`).** Context-derived and keyed `Hash16`/`Hash32` accumulators must
  maintain strict domain separation between item hashes and checksums and
  between `Hash16` and `Hash32` variants; `Equal` must compare state in
  constant time; and `MarshalBinary` / `AppendBinary` must never serialize
  secret keys or domain contexts.
- **No panics or memory-safety bugs on untrusted inputs.** Malformed,
  truncated, oversized, or integer-overflowing headers and serialized states
  in `blake3.Hasher.UnmarshalBinary`, `bao.*`, and `lthash.*.UnmarshalBinary`,
  as well as aliased or boundary-sized buffers in `core`, must return `false`
  or an error rather than panicking or corrupting unrelated memory.
- **Minimal trusted computing base.** Enforced mechanically by `make check-deps`:
  100% pure Go targeting Go 1.27.5+ with `CGO_ENABLED=0`, zero external Go
  dependencies (standard library only), zero `unsafe`, zero `cgo`, zero
  C/assembly/object files, and `simd/archsimd` strictly confined to
  `core/*_simd.go` and `lthash/*_simd.go`. The Astro Starlight documentation
  workspace under `docs/` is a build-time tool only and never enters the Go
  runtime or published module graph.
