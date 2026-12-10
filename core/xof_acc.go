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

// CompressBlocksAcc expands consecutive MaxSIMD*BlockSize XOF batches starting
// from n.Counter and accumulates them directly into dst using op (and weight
// for XOFAccMulAdd16 / XOFAccMulAdd32) without an intermediate XOF buffer.
// len(dst) must be a multiple of MaxSIMD*BlockSize.
func CompressBlocksAcc(dst []byte, n *Node, op XOFAccOp, weight uint32) {
	if len(dst) == 0 {
		return
	}
	compressBlocksAcc(dst, n, op, weight)
}
