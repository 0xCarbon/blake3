---
title: Getting Started
description: Install github.com/0xCarbon/blake3, choose between GOEXPERIMENT=simd and scalar profiles, and verify locally.
---

## Prerequisites

- **Go 1.27.5 or newer** (required for `simd/archsimd`, `go fix`, and Go 1.27 stdlib interfaces)
- **Node.js 22.12.0 or newer** (optional — required only when editing or building this documentation site)

## Installation

Add the module to your Go project:

```sh title="Terminal"
go get github.com/0xCarbon/blake3
```

## Build Profiles (`simd` vs. Scalar)

`github.com/0xCarbon/blake3` builds cleanly under both Go 1.27 profiles and produces bit-identical results across every supported architecture (including 32-bit `386`/`arm`, `js/wasm`, `wasip1/wasm`, and big-endian `s390x`):

```sh title="Terminal"
# Hardware-accelerated pure-Go SIMD profile (AVX-512, AVX2, AVX, NEON, WASM SIMD128):
GOEXPERIMENT=simd go build ./...

# Portable scalar profile (plain go build default):
go build ./...
```

## Quick Example

```go title="main.go"
package main

import (
	"encoding/hex"
	"fmt"

	"github.com/0xCarbon/blake3"
)

func main() {
	sum := blake3.Sum256([]byte("hello world"))
	fmt.Println(hex.EncodeToString(sum[:]))
}
```

## Local Verification

When developing inside this repository, run the pure-Go quality gates (zero Node dependency):

```sh title="Terminal"
make setup
make check
make ci
make fuzz FUZZTIME=5s
```

To check or build this isolated Astro Starlight site locally:

```sh title="Terminal"
npm ci
make docs-site-check
make docs-build
```

Continue to [Architecture](../architecture/), or jump directly to the package guides for [BLAKE3 Hashing](../guides/blake3/), [Bao Verified Streaming](../guides/bao/), and [LtHash Multiset Hashing](../guides/lthash/).
