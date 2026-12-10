package bao_test

import (
	"bytes"
	"fmt"

	"github.com/0xCarbon/blake3"
	"github.com/0xCarbon/blake3/bao"
)

func ExampleEncodeBuf() {
	data := bytes.Repeat([]byte("verified streaming with bao!"), 1024)

	// Outboard encoding (tree hashes stored separately from data).
	outboard, root := bao.EncodeBuf(data, 0, true)
	fmt.Println("root matches Sum256:", root == blake3.Sum256(data))
	fmt.Println("outboard valid:     ", bao.VerifyBuf(data, outboard, 0, root))

	// Combined encoding (interleaved tree hashes and data) + slice proof.
	combined, _ := bao.EncodeBuf(data, 0, false)
	var sliceBuf bytes.Buffer
	const off, length = 1000, 2000
	if err := bao.ExtractSlice(&sliceBuf, bytes.NewReader(combined), nil, 0, off, length); err != nil {
		panic(err)
	}
	verified, ok := bao.VerifySlice(sliceBuf.Bytes(), 0, off, length, root)
	fmt.Println("slice valid:        ", ok && bytes.Equal(verified, data[off:off+length]))
	// Output:
	// root matches Sum256: true
	// outboard valid:      true
	// slice valid:         true
}

func ExampleEncodeAppend() {
	data := bytes.Repeat([]byte("zero-alloc bao append!"), 1024)

	// Pre-allocate once and reuse across calls with zero output allocations.
	dst := make([]byte, 0, bao.EncodedSize(len(data), 0, false))
	combined, root := bao.EncodeAppend(dst[:0], data, 0, false)
	fmt.Println("valid:", bao.VerifyBuf(combined, nil, 0, root))

	// Explicit concurrency cap (MaxThreads: 1 forces serial zero-alloc execution).
	opts := bao.Options{Group: 0, Outboard: false, MaxThreads: 1}
	combined2, root2 := opts.EncodeAppend(dst[:0], data)
	fmt.Println("match:", root2 == root && opts.VerifyBuf(combined2, nil, root2))
	// Output:
	// valid: true
	// match: true
}
