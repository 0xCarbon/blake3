// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build !race

package core

import "testing"

func TestAuditZeroAllocs(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping alloc assertions in short mode")
	}

	var out16 [16]uint32
	var blk16 [16]uint32
	if n := testing.AllocsPerRun(50, func() {
		Compress(&out16, (*[8]uint32)(out16[:8]), &blk16, 0, BlockSize, FlagRoot)
	}); n != 0 {
		t.Fatalf("Compress(aliased): got %v allocs/op, want 0", n)
	}

	node := Node{CV: IV, Block: blk16, BlockLen: BlockSize, Flags: FlagRoot}
	var dst2048 [2048]byte
	// Warm any sync.Pool scratch once before measuring steady-state allocs.
	CompressBlocksAcc(dst2048[:], &node, XOFAccAdd16, 1)
	for _, op := range []XOFAccOp{XOFAccAdd16, XOFAccSub16, XOFAccMulAdd16, XOFAccAdd32, XOFAccSub32, XOFAccMulAdd32} {
		if n := testing.AllocsPerRun(50, func() {
			CompressBlocksAcc(dst2048[:], &node, op, 7)
		}); n != 0 {
			t.Fatalf("CompressBlocksAcc(2048B, op=%d): got %v allocs/op, want 0", op, n)
		}
		if n := testing.AllocsPerRun(50, func() {
			CompressBlocksAcc(dst2048[:1025], &node, op, 7)
		}); n != 0 {
			t.Fatalf("CompressBlocksAcc(1025B tail, op=%d): got %v allocs/op, want 0", op, n)
		}
	}

	var cvs33 [33][8]uint32
	if n := testing.AllocsPerRun(20, func() {
		_ = MergeEigentree(cvs33[:32], &IV, 0)
	}); n != 0 {
		t.Fatalf("MergeEigentree(32): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() {
		_ = MergeEigentree(cvs33[:], &IV, 0)
	}); n != 0 {
		t.Fatalf("MergeEigentree(33): got %v allocs/op, want 0", n)
	}

	big := make([]byte, 512*1024+7)
	// Warm scratch pool.
	_ = CompressTree(big, &IV, 16, 0, 1)
	if n := testing.AllocsPerRun(10, func() {
		_ = CompressTree(big, &IV, 16, 0, 1)
	}); n != 0 {
		t.Fatalf("CompressTree(512KiB+7, serial): got %v allocs/op, want 0", n)
	}
}
