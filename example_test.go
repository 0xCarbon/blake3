package blake3_test

import (
	"encoding/hex"
	"fmt"
	"io"

	"github.com/0xCarbon/blake3"
)

func ExampleSum256() {
	sum := blake3.Sum256([]byte("hello world"))
	fmt.Println(hex.EncodeToString(sum[:]))
	// Output:
	// d74981efa70a0c880b8d8c1985d075dbcbf679b99a5f9914e5aaf96b831a9e24
}

func ExampleNew() {
	// Streaming regular hash.
	h := blake3.New(32, nil)
	_, _ = h.Write([]byte("hello "))
	_, _ = h.Write([]byte("world"))
	fmt.Println("regular:", hex.EncodeToString(h.Sum(nil)))

	// Keyed hash (MAC) with a 32-byte key.
	var key [32]byte
	for i := range key {
		key[i] = byte(i)
	}
	mac := blake3.New(32, key[:])
	_, _ = mac.Write([]byte("authenticated message"))
	fmt.Println("keyed:  ", len(mac.Sum(nil)), "bytes")
	// Output:
	// regular: d74981efa70a0c880b8d8c1985d075dbcbf679b99a5f9914e5aaf96b831a9e24
	// keyed:   32 bytes
}

func ExampleHasher_XOF() {
	h := blake3.New(32, nil)
	_, _ = h.Write([]byte("hello world"))
	xof := h.XOF()

	// Read the first 32 bytes (identical to Sum256).
	first := make([]byte, 32)
	_, _ = io.ReadFull(xof, first)

	// Seek directly to byte offset 64 and read 16 bytes.
	_, _ = xof.Seek(64, io.SeekStart)
	at64 := make([]byte, 16)
	_, _ = io.ReadFull(xof, at64)

	fmt.Println("first32:", hex.EncodeToString(first))
	fmt.Println("len@64: ", len(at64))
	// Output:
	// first32: d74981efa70a0c880b8d8c1985d075dbcbf679b99a5f9914e5aaf96b831a9e24
	// len@64:  16
}

func ExampleDeriveKey() {
	var subKey [32]byte
	blake3.DeriveKey(
		subKey[:],
		"example.com 2026-01-01 00:00:00 session tokens v1",
		[]byte("high-entropy-source-key-material"),
	)
	fmt.Println(len(subKey), "bytes derived")
	// Output:
	// 32 bytes derived
}

func ExampleKeyedSum256() {
	var key [32]byte
	for i := range key {
		key[i] = byte(i)
	}
	mac := blake3.KeyedSum256(&key, []byte("authenticated message"))
	fmt.Println(hex.EncodeToString(mac[:]))
	// Output:
	// e2ce3b011da2c3d9e7bbf944127f75514987dbc7868f59dd9c5f6188a43b8db6
}

func ExampleSum256String() {
	sum := blake3.Sum256String("hello world")
	fmt.Println(hex.EncodeToString(sum[:]))
	// Output:
	// d74981efa70a0c880b8d8c1985d075dbcbf679b99a5f9914e5aaf96b831a9e24
}

func ExampleHasher_Clone() {
	h := blake3.New(32, nil)
	_, _ = h.WriteString("hello ")

	cloned, err := h.Clone()
	if err != nil {
		panic(err)
	}
	_, _ = h.WriteString("world")
	_, _ = cloned.Write([]byte("blake3"))

	fmt.Println("orig: ", hex.EncodeToString(h.Sum(nil)))
	fmt.Println("clone:", hex.EncodeToString(cloned.Sum(nil))[:16])
	// Output:
	// orig:  d74981efa70a0c880b8d8c1985d075dbcbf679b99a5f9914e5aaf96b831a9e24
	// clone: 8fe8463b2ec476b9
}

func ExampleHasher_MarshalBinary() {
	h := blake3.New(32, nil)
	_, _ = h.WriteString("hello ")
	state, err := h.MarshalBinary()
	if err != nil {
		panic(err)
	}

	var restored blake3.Hasher
	if err := restored.UnmarshalBinary(state); err != nil {
		panic(err)
	}
	_, _ = restored.WriteString("world")
	fmt.Println(hex.EncodeToString(restored.Sum(nil)))
	// Output:
	// d74981efa70a0c880b8d8c1985d075dbcbf679b99a5f9914e5aaf96b831a9e24
}

func ExampleHasher_InitXOF() {
	h := blake3.New(32, nil)
	_, _ = h.WriteString("hello world")

	// Stack-allocated OutputReader avoids heap allocation.
	var xof blake3.OutputReader
	h.InitXOF(&xof)

	var out [32]byte
	_, _ = io.ReadFull(&xof, out[:])
	fmt.Println(hex.EncodeToString(out[:]))
	// Output:
	// d74981efa70a0c880b8d8c1985d075dbcbf679b99a5f9914e5aaf96b831a9e24
}

func ExampleKeyDeriver() {
	// Precompute the context CV once and reuse across many per-chunk derivations.
	kd := blake3.NewKeyDeriver("example.com 2026-01-01 00:00:00 chunk-aead v1")
	masterKey := []byte("high-entropy-master-key-material")
	chunkID := []byte{0, 0, 0, 0, 0, 0, 0, 1}

	// Single-shot 32-byte key derivation.
	key32 := kd.Derive32(masterKey)

	// Multi-part derivation without allocating a concatenated buffer.
	var keyAndNonce [44]byte
	kd.DeriveParts(keyAndNonce[:], masterKey, chunkID)

	// Streaming Hasher in derive-key mode matches DeriveParts bit-for-bit.
	h := kd.NewHasher(len(keyAndNonce))
	_, _ = h.Write(masterKey)
	_, _ = h.Write(chunkID)

	fmt.Println("key32 non-zero:", key32 != [32]byte{})
	fmt.Println("streaming matches DeriveParts:", hex.EncodeToString(h.Sum(nil)) == hex.EncodeToString(keyAndNonce[:]))
	// Output:
	// key32 non-zero: true
	// streaming matches DeriveParts: true
}
