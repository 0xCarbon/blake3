// SPDX-License-Identifier: Apache-2.0 OR MIT

package lthash_test

import (
	"fmt"

	"github.com/0xCarbon/blake3/lthash"
)

func ExampleHash16() {
	const ctx = "example.com 2026-01-01 inventory multiset v1"

	// Two replicas insert the same records in different orders.
	replicaA := lthash.New16(ctx)
	replicaA.AddString("row:1")
	replicaA.AddString("row:2")
	replicaA.AddString("row:3")

	replicaB := lthash.New16(ctx)
	replicaB.AddString("row:3")
	replicaB.AddString("row:1")
	replicaB.AddString("row:2")

	fmt.Println("equal after out-of-order inserts:", replicaA.Equal(replicaB))
	fmt.Println("checksums match:", replicaA.Checksum() == replicaB.Checksum())

	// Incremental O(1) delete without re-hashing the remaining rows.
	replicaA.RemoveString("row:2")
	replicaB.RemoveString("row:2")
	fmt.Println("equal after delete:", replicaA.Equal(replicaB))

	// Output:
	// equal after out-of-order inserts: true
	// checksums match: true
	// equal after delete: true
}

func ExampleHash32_AddWeighted() {
	const ctx = "example.com 2026-01-01 zset ledger v1"

	// Signed Z-set updates using O(1) modular multiply-accumulate and streaming
	// NewItemHasher parity.
	batch := lthash.New32(ctx)
	ih := batch.NewItemHasher()
	_, _ = ih.Write([]byte("sku:"))
	_, _ = ih.Write([]byte("apple"))
	batch.AddHashWeighted(ih, 5)
	batch.AddWeighted([]byte("sku:apple"), -2)

	incremental := lthash.New32(ctx)
	incremental.Add([]byte("sku:apple"))
	incremental.Add([]byte("sku:apple"))
	incremental.Add([]byte("sku:apple"))

	fmt.Println("weighted matches repeated adds:", batch.Equal(incremental))

	// Output:
	// weighted matches repeated adds: true
}

func ExampleNewKeyed16() {
	var key [32]byte
	copy(key[:], "super-secret-32-byte-key-0123456")

	// Stream a large item through NewItemHasher and feed it via AddHash.
	src := lthash.NewKeyed16(&key)
	ih := src.NewItemHasher()
	_, _ = ih.Write([]byte("chunk-1:"))
	_, _ = ih.Write([]byte("chunk-2"))
	src.AddHash(ih)

	// Serialize the 2056-byte secret-free state and restore into a keyed peer.
	wire, err := src.MarshalBinary()
	if err != nil {
		panic(err)
	}
	peer := lthash.NewKeyed16(&key)
	if err := peer.UnmarshalBinary(wire); err != nil {
		panic(err)
	}

	// Peer's single-shot Remove matches the streamed AddHash bit-for-bit.
	peer.Remove([]byte("chunk-1:chunk-2"))
	fmt.Println("wire bytes:", len(wire))
	fmt.Println("empty after remove:", peer.Equal(lthash.NewKeyed16(&key)))

	// Output:
	// wire bytes: 2056
	// empty after remove: true
}

func ExampleHash16_AddBatch() {
	const ctx = "example.com 2026-01-01 bulk sync v1"

	rows := [][]byte{
		[]byte("record:1"),
		[]byte("record:2"),
		[]byte("record:3"),
	}

	bulk := lthash.New16(ctx)
	bulk.AddBatch(rows)

	weighted := lthash.New16(ctx)
	weighted.AddWeightedBatch([]lthash.WeightedItem{
		{Data: []byte("record:3"), Weight: 1},
		{Data: []byte("record:1"), Weight: 1},
		{Data: []byte("record:2"), Weight: 1},
	})

	fmt.Println("batch matches weighted batch:", bulk.Equal(weighted))
	bulk.RemoveBatch(rows)
	fmt.Println("empty after RemoveBatch:", bulk.Equal(lthash.New16(ctx)))

	// Output:
	// batch matches weighted batch: true
	// empty after RemoveBatch: true
}
