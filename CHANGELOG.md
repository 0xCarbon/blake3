# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-10

### Added

- **Pure-Go BLAKE3 (`github.com/0xCarbon/blake3`)**: zero-dependency Go 1.27.5+
  implementation (`CGO_ENABLED=0`, zero `unsafe`, zero assembly) supporting
  regular hashing (`Sum256`, `Sum256Into`, `Sum256String`, `Sum256Threads`,
  `Sum512`, `Sum512Threads`), keyed MAC (`KeyedSum256`, `KeyedSum512`,
  `New(size, key)`), single-shot and reusable key derivation (`DeriveKey`,
  `NewKeyDeriver`, `KeyDeriver.{Derive, Derive32, DeriveParts, NewHasher}`),
  slim `< 3 KiB` streaming `Hasher` (`hash.Hash`, `hash.Cloner`,
  `encoding.BinaryMarshaler`/`BinaryUnmarshaler`/`BinaryAppender`,
  `io.StringWriter`, adaptive `io.ReaderFrom`), and seekable `OutputReader`
  (`XOF`, zero-alloc `InitXOF`, dynamic work-stealing parallel XOF).
- **Exported low-level primitives (`github.com/0xCarbon/blake3/core`)**:
  hardware-accelerated `simd/archsimd` kernels behind `GOEXPERIMENT=simd`
  (AVX-512F/VL/BW, AVX2, and AVX on `amd64`; NEON on `arm64`; SIMD128 on
  `wasm`) paired with bit-identical portable scalar fallbacks, fused
  XOF-accumulate (`CompressBlocksAcc`, `XOFAccOp`), cache-line-aligned
  `TreeStack`, `Node`, `Eigentrees`, and unified single-barrier parallel tree
  hashing.
- **Bao verified streaming (`github.com/0xCarbon/blake3/bao`)**: combined and
  outboard encoding/decoding (`Encode`, `EncodeBuf`, `EncodeAppend`, `Decode`,
  `VerifyBuf`), slice and chunk verification (`ExtractSlice`, `VerifySlice`,
  `VerifySliceAppend`, `VerifyChunk`, `Options`), and O(log N) random-access
  `io.ReaderAt` range proofs (`SliceOutboardRanges`,
  `SliceOutboardRangesAppend`, `SliceDataRange`, `ExtractSliceAt`,
  `VerifyChunkWithProof`).
- **Homomorphic multiset hashing (`github.com/0xCarbon/blake3/lthash`)**:
  `Hash16` (1024 `uint16` lanes) and `Hash32` (512 `uint32` lanes) with
  context-derived (`New16`, `New32`) and keyed (`NewKeyed16`, `NewKeyed32`)
  domain separation, O(1) signed weights (`AddWeighted`, `AddHashWeighted`),
  streaming `NewItemHasher`, parallel bulk ingestion (`AddBatch`,
  `RemoveBatch`, `AddWeightedBatch`, `WeightedItem`, `SetMaxThreads`),
  constant-time `Equal`, variant-separated `Checksum`, fused SIMD accumulation,
  and secret-free 2056-byte binary serialization.
- **Repository governance, CI, and documentation site**: `AGENTS.md`,
  `CODE_OF_CONDUCT.md`, GitHub Security Advisories-only `SECURITY.md`,
  `CONTRIBUTING.md`, `.githooks/pre-commit`, SHA-pinned GitHub Actions CI,
  Documentation, and Release workflows, upgraded `tools/checkdeps` layering
  and SIMD confinement checks, and an isolated Astro Starlight documentation
  workspace (`docs/` and `tools/docs/`).

[Unreleased]: https://github.com/0xCarbon/blake3/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/0xCarbon/blake3/releases/tag/v1.0.0
