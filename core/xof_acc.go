// SPDX-License-Identifier: Apache-2.0 OR MIT

package core

// XOFAccOp selects the lane-wise modular accumulation applied to little-endian
// XOF output blocks in [CompressBlocksAcc].
type XOFAccOp uint8

const (
	// XOFAccAdd16 adds little-endian uint16 lanes modulo 2^16 (dst += xof).
	XOFAccAdd16 XOFAccOp = iota
	// XOFAccSub16 subtracts little-endian uint16 lanes modulo 2^16 (dst -= xof).
	XOFAccSub16
	// XOFAccMulAdd16 adds weight*xof on little-endian uint16 lanes modulo 2^16.
	XOFAccMulAdd16
	// XOFAccAdd32 adds little-endian uint32 lanes modulo 2^32 (dst += xof).
	XOFAccAdd32
	// XOFAccSub32 subtracts little-endian uint32 lanes modulo 2^32 (dst -= xof).
	XOFAccSub32
	// XOFAccMulAdd32 adds weight*xof on little-endian uint32 lanes modulo 2^32.
	XOFAccMulAdd32
)

// CompressBlocksAcc expands XOF output starting from n.Counter and accumulates
// it directly into dst using op (and weight for XOFAccMulAdd16 / XOFAccMulAdd32)
// without an intermediate XOF buffer and without mutating n.
//
// Full MaxSIMD*BlockSize prefixes use the fused SIMD kernels; shorter lengths
// and trailing partial blocks are accumulated in-place without panicking.
// Complete little-endian uint16 (2-byte) or uint32 (4-byte) lanes are updated;
// any trailing partial lane bytes (len(dst)%2 for 16-bit ops or len(dst)%4 for
// 32-bit ops) are left unchanged, and unrecognized op values are a no-op.
func CompressBlocksAcc(dst []byte, n *Node, op XOFAccOp, weight uint32) {
	if op > XOFAccMulAdd32 || len(dst) == 0 {
		return
	}
	full := len(dst) &^ (MaxSIMD*BlockSize - 1)
	if full > 0 {
		compressBlocksAcc(dst[:full], n, op, weight)
	}
	if tail := dst[full:]; len(tail) > 0 {
		compressBlocksAccTail(tail, n, n.Counter+uint64(full/BlockSize), op, weight)
	}
}
