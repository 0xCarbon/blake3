---
title: BLAKE3 Hashing
description: Regular hashing, keyed MAC, reusable KeyDeriver, slim streaming Hasher, state marshaling, and seekable XOF.
---

## Regular and Keyed Hashing

The root package `github.com/0xCarbon/blake3` provides zero-allocation single-shot helpers (`<= 64 KiB`) with automatic multi-core parallelism at `>= 128 KiB`:

```go title="hash.go"
package main

import (
	"encoding/hex"
	"fmt"

	"github.com/0xCarbon/blake3"
)

func main() {
	// Regular 256-bit digest (zero-alloc up to 64 KiB).
	sum := blake3.Sum256([]byte("hello world"))
	fmt.Println("sum256:", hex.EncodeToString(sum[:]))

	// String fast path (no []byte copy).
	sumStr := blake3.Sum256String("hello world")
	fmt.Println("match: ", sum == sumStr)

	// Keyed MAC with a 32-byte key.
	var key [32]byte
	for i := range key {
		key[i] = byte(i)
	}
	mac := blake3.KeyedSum256(&key, []byte("authenticated message"))
	fmt.Println("mac:   ", hex.EncodeToString(mac[:]))
}
```

Use `Sum256Threads(data, maxThreads)` or `Sum512Threads(data, maxThreads)` (pass `1` for strictly serial zero-allocation execution) to bound fan-out explicitly.

## Reusable `KeyDeriver`

For repeated derivations under a fixed context string (such as per-chunk AEAD keys), `NewKeyDeriver` precomputes the context chaining value once into an immutable, concurrency-safe value:

```go title="kdf.go"
package main

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"

	"github.com/0xCarbon/blake3"
)

func main() {
	kd := blake3.NewKeyDeriver("example.com 2026-01-01 chunk encryption v1")
	masterKey := []byte("high-entropy-32-byte-master-key!")

	var counter [8]byte
	binary.LittleEndian.PutUint64(counter[:], 42)

	// Multi-part derivation with zero heap allocations.
	var chunkKey [32]byte
	kd.DeriveParts(chunkKey[:], masterKey, counter[:])
	fmt.Println("chunkKey:", hex.EncodeToString(chunkKey[:]))

	// Streaming derive-key Hasher matches DeriveParts bit-for-bit.
	h := kd.NewHasher(32)
	_, _ = h.Write(masterKey)
	_, _ = h.Write(counter[:])
	fmt.Println("match:   ", hex.EncodeToString(h.Sum(nil)) == hex.EncodeToString(chunkKey[:]))
}
```

## Streaming `Hasher`, Cloning, Marshaling, and Seekable XOF

`*blake3.Hasher` stays under 3 KiB and implements `hash.Hash`, `hash.Cloner`, `encoding.BinaryMarshaler`, `encoding.BinaryUnmarshaler`, `encoding.BinaryAppender` (across unkeyed, keyed, and derive-key modes), `io.StringWriter`, and adaptive `io.ReaderFrom`.

For extendable output (up to $2^{64} - 1$ bytes), call `h.XOF()` or stack-allocate an `OutputReader` with `h.InitXOF(&xof)`:

```go title="xof.go"
package main

import (
	"encoding/hex"
	"fmt"
	"io"

	"github.com/0xCarbon/blake3"
)

func main() {
	h := blake3.New(32, nil)
	_, _ = h.WriteString("hello world")

	// Zero-allocation stack OutputReader with arbitrary random-access seeking.
	var xof blake3.OutputReader
	h.InitXOF(&xof)

	var out [32]byte
	_, _ = xof.Seek(64, io.SeekStart)
	_, _ = io.ReadFull(&xof, out[:])
	fmt.Println("xof@64:", hex.EncodeToString(out[:]))
}
```

Next: [Bao Verified Streaming](../bao/), [LtHash Multiset Hashing](../lthash/), or [Architecture](../../architecture/).
