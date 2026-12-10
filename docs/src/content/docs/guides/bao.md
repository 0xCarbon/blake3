---
title: Bao Verified Streaming
description: Combined and outboard Bao Merkle trees, zero-allocation verification, and O(log N) io.ReaderAt range proofs.
---

## Combined and Outboard Encoding

Package `github.com/0xCarbon/blake3/bao` implements the [Bao](https://github.com/oconnor663/bao) verified streaming format over BLAKE3 Merkle trees (including chunk-group exponents via `group` and explicit concurrency caps via `bao.Options`).

- **Outboard mode (`outboard = true`)** stores only the length header and internal Merkle tree hashes separately from the raw data file.
- **Combined mode (`outboard = false`)** interleaves tree hashes and data into one self-contained stream.
- In both modes, the Bao root hash for `group = 0` matches `blake3.Sum256(data)` bit-for-bit.

```go title="encode_verify.go"
package main

import (
	"bytes"
	"fmt"

	"github.com/0xCarbon/blake3"
	"github.com/0xCarbon/blake3/bao"
)

func main() {
	data := bytes.Repeat([]byte("verified streaming with bao!"), 1024)

	// Outboard encoding (group 0 = 1 KiB chunks).
	outboard, root := bao.EncodeBuf(data, 0, true)
	fmt.Println("root == Sum256:", root == blake3.Sum256(data))
	fmt.Println("outboard valid:", bao.VerifyBuf(data, outboard, 0, root))

	// Reuse a pre-allocated buffer with EncodeAppend (0 output allocations).
	dst := make([]byte, 0, bao.EncodedSize(len(data), 0, false))
	combined, root2 := bao.EncodeAppend(dst[:0], data, 0, false)
	fmt.Println("combined valid:", root2 == root && bao.VerifyBuf(combined, nil, 0, root2))
}
```

## O(log N) Random-Access Range Proofs (`io.ReaderAt`)

When serving byte ranges from large files or object storage (such as S3 `GetObject` range reads), `bao.ExtractSliceAt`, `bao.SliceOutboardRanges`, `bao.SliceDataRange`, and `bao.VerifyChunkWithProof` extract and verify slices in O(log N) I/O without scanning the full tree:

```go title="range_proof.go"
package main

import (
	"bytes"
	"fmt"

	"github.com/0xCarbon/blake3/bao"
)

func main() {
	data := bytes.Repeat([]byte("random-access range proofs!"), 2048)
	outboard, root := bao.EncodeBuf(data, 0, true)
	dataLen := uint64(len(data))

	const off, length = 20000, 4096

	// 1. Extract a self-contained Bao slice proof directly over io.ReaderAt.
	var sliceBuf bytes.Buffer
	if err := bao.ExtractSliceAt(&sliceBuf, bytes.NewReader(data), bytes.NewReader(outboard), dataLen, 0, off, length); err != nil {
		panic(err)
	}
	verified, ok := bao.VerifySlice(sliceBuf.Bytes(), 0, off, length, root)
	fmt.Println("slice valid:", ok && bytes.Equal(verified, data[off:off+length]))

	// 2. Or plan exact coalesced outboard/data byte ranges for remote range fetches.
	obRanges := bao.SliceOutboardRanges(dataLen, 0, off, length)
	dataRange := bao.SliceDataRange(dataLen, 0, off, length)
	var fetchedOb []byte
	for _, rg := range obRanges {
		fetchedOb = append(fetchedOb, outboard[rg.Offset:rg.Offset+rg.Length]...)
	}
	chunks := data[dataRange.Offset : dataRange.Offset+dataRange.Length]
	fmt.Println("proof valid:", bao.VerifyChunkWithProof(chunks, fetchedOb[8:], dataLen, 0, dataRange.Offset, root))
}
```

## Streaming Decode Guarantees

`bao.Decode` authenticates every chunk against the trusted root before writing to `dst`. On any tampered byte, invalid parent hash, length overflow, or truncation, `Decode` returns `ok == false` and never emits unverified bytes.

See also [BLAKE3 Hashing](../blake3/), [LtHash Multiset Hashing](../lthash/), and [Security Policy](../../engineering/security/).
