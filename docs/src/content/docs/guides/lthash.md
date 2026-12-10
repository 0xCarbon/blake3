---
title: LtHash Multiset Hashing
description: Homomorphic multiset and signed Z-set hashing (Hash16 and Hash32) with fused SIMD XOF accumulation, parallel batches, and secret-free serialization.
---

## Homomorphic Multisets and Z-Sets

Package `github.com/0xCarbon/blake3/lthash` implements BLAKE3-based homomorphic multiset hashing over a fixed 2048-byte little-endian lane vector:

- `lthash.Hash16`: 1024 `uint16` lanes modulo $2^{16}$ (`New16`, `NewKeyed16`)
- `lthash.Hash32`: 512 `uint32` lanes modulo $2^{32}$ (`New32`, `NewKeyed32`)

Insertions, deletions, signed weights (`AddWeighted`, `AddHashWeighted`), and state merges (`Combine`, `Subtract`) are commutative, associative, and O(1) per delta — replicas that process updates in any order converge to identical state and checksums.

```go title="lthash.go"
package main

import (
	"fmt"

	"github.com/0xCarbon/blake3/lthash"
)

func main() {
	const ctx = "example.com 2026-01-01 zset ledger v1"

	// Signed Z-set updates + streaming NewItemHasher parity.
	a := lthash.New32(ctx)
	ih := a.NewItemHasher()
	_, _ = ih.Write([]byte("sku:"))
	_, _ = ih.Write([]byte("apple"))
	a.AddHashWeighted(ih, 5)
	a.AddWeighted([]byte("sku:apple"), -2)

	b := lthash.New32(ctx)
	b.AddString("sku:apple")
	b.AddString("sku:apple")
	b.AddString("sku:apple")

	fmt.Println("equal:", a.Equal(b), "checksum match:", a.Checksum() == b.Checksum())
}
```

## Parallel Bulk Ingestion

`AddBatch`, `RemoveBatch`, and `AddWeightedBatch` (with `lthash.WeightedItem`) shard large item slices across worker goroutines with per-worker local 2048-byte accumulators and a single SIMD reduction, producing bit-identical results to serial single-item calls in any order:

```go title="batch.go"
items := []lthash.WeightedItem{
	{Data: []byte("record:1"), Weight: 2},
	{Data: []byte("record:2"), Weight: -1},
}
h := lthash.New16("example.com 2026-01-01 bulk sync v1")
h.SetMaxThreads(0) // 0 = GOMAXPROCS(0); 1 = strictly serial zero-alloc
h.AddWeightedBatch(items)
```

## Domain Separation and Secret-Free Serialization

- Context-derived and keyed constructors domain-separate item expansions from `Checksum` digests and separate `Hash16` from `Hash32`, so empty or non-empty states never collide across variants.
- `Equal` compares the 2048-byte state in constant time (`crypto/subtle`).
- `MarshalBinary` / `AppendBinary` emit a fixed 2056-byte little-endian format (`"b3lt\x01"` + variant + state) that **never serializes secret keys or context strings**. Construct the receiving peer with the matching constructor before calling `UnmarshalBinary`.

See also [BLAKE3 Hashing](../blake3/), [Bao Verified Streaming](../bao/), and [Architecture](../../architecture/).
