# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `main` / latest release | yes |

## Reporting a Vulnerability

Report vulnerabilities privately through
[GitHub security advisories](https://github.com/0xCarbon/blake3/security/advisories/new)
("Report a vulnerability" on the repository's Security tab) or email
[fabio@bealore.com](mailto:fabio@bealore.com). Do not open a public issue.

Include the input, the call, the build profile (`GOEXPERIMENT=simd` vs
`GOEXPERIMENT=`), the target `GOOS`/`GOARCH`, and what you observed; a
failing Go test is ideal. We aim to acknowledge reports within 48 hours and
provide an initial evaluation within 5 business days.

## Threat Model

`github.com/0xCarbon/blake3` provides cryptographic hashing (`blake3`),
low-level tree primitives (`guts`), and verified streaming (`bao`). Its
primary untrusted-input surfaces are:

- message bytes, keys, context strings, and XOF offsets passed to `blake3`;
- untrusted combined or outboard Bao encodings, slices, and chunk ranges
  passed to `bao.VerifyBuf`, `bao.Decode`, `bao.ExtractSlice`,
  `bao.VerifySlice`, and `bao.VerifyChunk`.

The library's security guarantees, and therefore what counts as a
vulnerability:

- **Specification conformance.** Outputs for regular hashing, keyed hashing,
  key derivation, XOF seeking/reading, and Bao encoding/verification must
  match the official BLAKE3 and Bao specifications bit-for-bit across all
  supported architectures and build profiles (`GOEXPERIMENT=simd` and
  `GOEXPERIMENT=`).
- **Authentic streaming output.** `bao.Decode` must never write unverified
  bytes to `dst`. On any hash mismatch, truncation, or root failure, `Decode`
  returns `ok == false` and emits at most the verified authentic prefix
  preceding the failure.
- **Tamper detection.** `bao.VerifyBuf`, `bao.VerifySlice`, and
  `bao.VerifyChunk` must reject any modified payload byte, parent hash,
  length header, truncated stream, or trailing bytes.
- **No panics on untrusted Bao input.** Malformed, truncated, or oversized
  headers in `VerifyBuf`, `VerifySlice`, `VerifyChunk`, and `Decode` must
  return `false` or an error rather than panicking.
- **Minimal trusted computing base.** Pure Go standard library only: zero
  external dependencies, zero `unsafe`, zero `cgo`, and zero hand-written
  assembly.
