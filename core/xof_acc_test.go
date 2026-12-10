// SPDX-License-Identifier: Apache-2.0 OR MIT

package core

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"
)

func naiveAcc(dst, xof []byte, op XOFAccOp, weight uint32) {
	switch op {
	case XOFAccAdd16:
		for i := 0; i < len(dst); i += 2 {
			a := binary.LittleEndian.Uint16(dst[i:])
			b := binary.LittleEndian.Uint16(xof[i:])
			binary.LittleEndian.PutUint16(dst[i:], a+b)
		}
	case XOFAccSub16:
		for i := 0; i < len(dst); i += 2 {
			a := binary.LittleEndian.Uint16(dst[i:])
			b := binary.LittleEndian.Uint16(xof[i:])
			binary.LittleEndian.PutUint16(dst[i:], a-b)
		}
	case XOFAccMulAdd16:
		w := uint16(weight)
		for i := 0; i < len(dst); i += 2 {
			a := binary.LittleEndian.Uint16(dst[i:])
			b := binary.LittleEndian.Uint16(xof[i:])
			binary.LittleEndian.PutUint16(dst[i:], a+b*w)
		}
	case XOFAccAdd32:
		for i := 0; i < len(dst); i += 4 {
			a := binary.LittleEndian.Uint32(dst[i:])
			b := binary.LittleEndian.Uint32(xof[i:])
			binary.LittleEndian.PutUint32(dst[i:], a+b)
		}
	case XOFAccSub32:
		for i := 0; i < len(dst); i += 4 {
			a := binary.LittleEndian.Uint32(dst[i:])
			b := binary.LittleEndian.Uint32(xof[i:])
			binary.LittleEndian.PutUint32(dst[i:], a-b)
		}
	case XOFAccMulAdd32:
		for i := 0; i < len(dst); i += 4 {
			a := binary.LittleEndian.Uint32(dst[i:])
			b := binary.LittleEndian.Uint32(xof[i:])
			binary.LittleEndian.PutUint32(dst[i:], a+b*weight)
		}
	}
}

func TestCompressBlocksAccParity(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 99))
	var node Node
	for i := range node.CV {
		node.CV[i] = rng.Uint32()
	}
	for i := range node.Block {
		node.Block[i] = rng.Uint32()
	}
	node.BlockLen = 37
	node.Flags = FlagChunkStart | FlagChunkEnd | FlagRoot | FlagDeriveKeyMaterial

	counters := []uint64{0, 1, 7, 15, math.MaxUint32 - 3, math.MaxUint32, math.MaxUint32 + 1}
	sizes := []int{0, MaxSIMD * BlockSize, 2 * MaxSIMD * BlockSize, 4 * MaxSIMD * BlockSize}
	ops := []XOFAccOp{XOFAccAdd16, XOFAccSub16, XOFAccMulAdd16, XOFAccAdd32, XOFAccSub32, XOFAccMulAdd32}
	weights := []uint32{0, 1, 7, 0xffff, 0x12345678, 0xffffffff}

	for _, sz := range sizes {
		initState := make([]byte, sz)
		for i := range initState {
			initState[i] = byte(rng.Uint32())
		}
		xof := make([]byte, sz)
		for _, ctr := range counters {
			node.Counter = ctr
			CompressBlocksRun(xof, &node)

			for _, op := range ops {
				ws := weights[:1]
				if op == XOFAccMulAdd16 || op == XOFAccMulAdd32 {
					ws = weights
				}
				for _, w := range ws {
					want := bytes.Clone(initState)
					naiveAcc(want, xof, op, w)

					got := bytes.Clone(initState)
					CompressBlocksAcc(got, &node, op, w)
					if !bytes.Equal(got, want) {
						t.Fatalf("CompressBlocksAcc mismatch: sz=%d ctr=%d op=%d w=%#x", sz, ctr, op, w)
					}

					gotGen := bytes.Clone(initState)
					compressBlocksAccGeneric(gotGen, &node, op, w)
					if !bytes.Equal(gotGen, want) {
						t.Fatalf("compressBlocksAccGeneric mismatch: sz=%d ctr=%d op=%d w=%#x", sz, ctr, op, w)
					}
				}
			}
		}
	}
}
