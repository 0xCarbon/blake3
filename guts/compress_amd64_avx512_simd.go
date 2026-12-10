//go:build amd64 && goexperiment.simd

package guts

import (
	"math"
	"simd/archsimd"
)

// -----------------------------------------------------------------------------
// AVX-512 kernels (1-lane XMM, 2-lane YMM, 4-lane ZMM, 8-way YMM, 16-way ZMM)
//
// In Go 1.27 simd/archsimd on amd64, RotateAllRight(imm) is emulated as
// ShiftAllLeft+ShiftAllRight+Or (3 instructions), whereas RotateRight(vec)
// lowers directly to baseline AVX-512F/VL hardware VPRORVD (1 instruction,
// 1-cycle latency). Preloading the four rotation count vectors into XMM/YMM/ZMM
// registers keeps all 16 state vectors + 4 rotation vectors well inside the
// 32 EVEX SIMD registers with zero state spills and zero per-block calls.
// -----------------------------------------------------------------------------

var (
	rot16Vec4  = [4]uint32{16, 16, 16, 16}
	rot12Vec4  = [4]uint32{12, 12, 12, 12}
	rot8Vec4   = [4]uint32{8, 8, 8, 8}
	rot7Vec4   = [4]uint32{7, 7, 7, 7}
	rot16Vec8  = [8]uint32{16, 16, 16, 16, 16, 16, 16, 16}
	rot12Vec8  = [8]uint32{12, 12, 12, 12, 12, 12, 12, 12}
	rot8Vec8   = [8]uint32{8, 8, 8, 8, 8, 8, 8, 8}
	rot7Vec8   = [8]uint32{7, 7, 7, 7, 7, 7, 7, 7}
	rot16Vec16 = [16]uint32{16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16}
	rot12Vec16 = [16]uint32{12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12}
	rot8Vec16  = [16]uint32{8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8}
	rot7Vec16  = [16]uint32{7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7}
	inc16Vec16 = [16]uint32{16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16}
)

func gRowStepAVX512(a, b, c, d, mx, my, r16, r12, r8, r7 archsimd.Uint32x4) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	a = a.Add(mx).Add(b)
	d = d.Xor(a).RotateRight(r16)
	c = c.Add(d)
	b = b.Xor(c).RotateRight(r12)
	a = a.Add(my).Add(b)
	d = d.Xor(a).RotateRight(r8)
	c = c.Add(d)
	b = b.Xor(c).RotateRight(r7)
	return a, b, c, d
}

func gRowColAVX512(a, b, c, d, mx, my, r16, r12, r8, r7 archsimd.Uint32x4) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	a, b, c, d = gRowStepAVX512(a, b, c, d, mx, my, r16, r12, r8, r7)
	return a.PermuteScalars(3, 0, 1, 2), b, c.PermuteScalars(1, 2, 3, 0), d.PermuteScalars(2, 3, 0, 1)
}

func gRowDiagAVX512(a, b, c, d, mx, my, r16, r12, r8, r7 archsimd.Uint32x4) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	a, b, c, d = gRowStepAVX512(a, b, c, d, mx, my, r16, r12, r8, r7)
	return a.PermuteScalars(1, 2, 3, 0), b, c.PermuteScalars(3, 0, 1, 2), d.PermuteScalars(2, 3, 0, 1)
}

func roundsRowAVX512(a, b, c, d, m0, m1, m2, m3 archsimd.Uint32x4) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	r16 := archsimd.LoadUint32x4Array(&rot16Vec4)
	r12 := archsimd.LoadUint32x4Array(&rot12Vec4)
	r8 := archsimd.LoadUint32x4Array(&rot8Vec4)
	r7 := archsimd.LoadUint32x4Array(&rot7Vec4)
	m0, m1, m2, m3 = initMsgRowAVX(m0, m1, m2, m3)

	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	return a, b, c, d
}

func sum256BlockIntoAVX512(out *[32]byte, src []byte) {
	if len(src) != BlockSize {
		sum256ShortBlockIntoAVX512(out, src)
		return
	}
	_ = src[63]
	m0 := archsimd.LoadUint8x16(src[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(src[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(src[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(src[48:64]).ReshapeToUint32s()
	a := archsimd.LoadUint32x4Array(&ivLo4)
	b := archsimd.LoadUint32x4Array(&ivHi4)
	c := archsimd.LoadUint32x4Array(&iv4)
	d := archsimd.LoadUint32x4Array(&row3Block64Root)
	r16 := archsimd.LoadUint32x4Array(&rot16Vec4)
	r12 := archsimd.LoadUint32x4Array(&rot12Vec4)
	r8 := archsimd.LoadUint32x4Array(&rot8Vec4)
	r7 := archsimd.LoadUint32x4Array(&rot7Vec4)

	m0, m1, m2, m3 = initMsgRowAVX(m0, m1, m2, m3)

	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)

	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
}

//go:noinline
func sum256ShortBlockIntoAVX512(out *[32]byte, src []byte) {
	var pad [BlockSize]byte
	copy(pad[:], src)
	m0 := archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	a := archsimd.LoadUint32x4Array(&ivLo4)
	b := archsimd.LoadUint32x4Array(&ivHi4)
	c := archsimd.LoadUint32x4Array(&iv4)
	d := archsimd.LoadUint32x4Array(&row3BlockRootZero).SetElem(2, uint32(len(src)))
	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
}

func sum256ChunkIntoAVX512(out *[32]byte, src []byte) {
	if len(src) <= BlockSize {
		sum256BlockIntoAVX512(out, src)
		return
	}
	a := archsimd.LoadUint32x4Array(&ivLo4)
	b := archsimd.LoadUint32x4Array(&ivHi4)
	r16 := archsimd.LoadUint32x4Array(&rot16Vec4)
	r12 := archsimd.LoadUint32x4Array(&rot12Vec4)
	r8 := archsimd.LoadUint32x4Array(&rot8Vec4)
	r7 := archsimd.LoadUint32x4Array(&rot7Vec4)
	first := true

	for len(src) >= BlockSize {
		_ = src[63]
		last := len(src) == BlockSize
		c := archsimd.LoadUint32x4Array(&iv4)
		var d archsimd.Uint32x4
		if first {
			d = archsimd.LoadUint32x4Array(&row3ChunkStart)
			first = false
		} else if last {
			d = archsimd.LoadUint32x4Array(&row3ChunkEndRoot)
		} else {
			d = archsimd.LoadUint32x4Array(&row3ChunkMid)
		}
		m0 := archsimd.LoadUint8x16(src[0:16]).ReshapeToUint32s()
		m1 := archsimd.LoadUint8x16(src[16:32]).ReshapeToUint32s()
		m2 := archsimd.LoadUint8x16(src[32:48]).ReshapeToUint32s()
		m3 := archsimd.LoadUint8x16(src[48:64]).ReshapeToUint32s()
		m0, m1, m2, m3 = initMsgRowAVX(m0, m1, m2, m3)

		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)

		a = a.Xor(c)
		b = b.Xor(d)
		if last {
			a.ReshapeToUint8s().Store(out[0:16])
			b.ReshapeToUint8s().Store(out[16:32])
			return
		}
		src = src[BlockSize:]
	}
	sum256ChunkShortTailIntoAVX512(out, a, b, src)
}

//go:noinline
func sum256ChunkShortTailIntoAVX512(out *[32]byte, a, b archsimd.Uint32x4, src []byte) {
	var pad [BlockSize]byte
	copy(pad[:], src)
	m0 := archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	c := archsimd.LoadUint32x4Array(&iv4)
	d := archsimd.LoadUint32x4Array(&row3ChunkEndZero).SetElem(2, uint32(len(src)))
	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
}

func sum256ParentAVX512(left, right *[8]uint32) (out [32]byte) {
	a := archsimd.LoadUint32x4Array(&ivLo4)
	b := archsimd.LoadUint32x4Array(&ivHi4)
	c := archsimd.LoadUint32x4Array(&iv4)
	d := archsimd.LoadUint32x4Array(&row3ParentRoot)
	m0 := archsimd.LoadUint32x4(left[0:4])
	m1 := archsimd.LoadUint32x4(left[4:8])
	m2 := archsimd.LoadUint32x4(right[0:4])
	m3 := archsimd.LoadUint32x4(right[4:8])
	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
	return out
}

func sum256NodeAVX512(n *Node) (out [32]byte) {
	a := archsimd.LoadUint32x4(n.CV[0:4])
	b := archsimd.LoadUint32x4(n.CV[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(n.Counter, n.BlockLen, n.Flags)
	m0 := archsimd.LoadUint32x4(n.Block[0:4])
	m1 := archsimd.LoadUint32x4(n.Block[4:8])
	m2 := archsimd.LoadUint32x4(n.Block[8:12])
	m3 := archsimd.LoadUint32x4(n.Block[12:16])
	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
	return out
}

func sum512BlockIntoAVX512(out *[64]byte, src []byte) {
	var m0, m1, m2, m3, d archsimd.Uint32x4
	if len(src) == BlockSize {
		_ = src[63]
		m0 = archsimd.LoadUint8x16(src[0:16]).ReshapeToUint32s()
		m1 = archsimd.LoadUint8x16(src[16:32]).ReshapeToUint32s()
		m2 = archsimd.LoadUint8x16(src[32:48]).ReshapeToUint32s()
		m3 = archsimd.LoadUint8x16(src[48:64]).ReshapeToUint32s()
		d = archsimd.LoadUint32x4Array(&row3Block64Root)
	} else {
		var pad [BlockSize]byte
		copy(pad[:], src)
		m0 = archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
		m1 = archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
		m2 = archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
		m3 = archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
		d = archsimd.LoadUint32x4Array(&row3BlockRootZero).SetElem(2, uint32(len(src)))
	}
	ivLo := archsimd.LoadUint32x4Array(&ivLo4)
	ivHi := archsimd.LoadUint32x4Array(&ivHi4)
	a, b, c, d := roundsRowAVX512(ivLo, ivHi, archsimd.LoadUint32x4Array(&iv4), d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
	c.Xor(ivLo).ReshapeToUint8s().Store(out[32:48])
	d.Xor(ivHi).ReshapeToUint8s().Store(out[48:64])
}

func sum512NodeIntoAVX512(out *[64]byte, n *Node) {
	cv0 := archsimd.LoadUint32x4(n.CV[0:4])
	cv1 := archsimd.LoadUint32x4(n.CV[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(n.Counter, n.BlockLen, n.Flags)
	m0 := archsimd.LoadUint32x4(n.Block[0:4])
	m1 := archsimd.LoadUint32x4(n.Block[4:8])
	m2 := archsimd.LoadUint32x4(n.Block[8:12])
	m3 := archsimd.LoadUint32x4(n.Block[12:16])
	a, b, c, d := roundsRowAVX512(cv0, cv1, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
	c.Xor(cv0).ReshapeToUint8s().Store(out[32:48])
	d.Xor(cv1).ReshapeToUint8s().Store(out[48:64])
}

func compressParentCVAVX512(left, right, key *[8]uint32, flags uint32) (out [8]uint32) {
	a := archsimd.LoadUint32x4(key[0:4])
	b := archsimd.LoadUint32x4(key[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(0, BlockSize, flags|FlagParent)
	m0 := archsimd.LoadUint32x4(left[0:4])
	m1 := archsimd.LoadUint32x4(left[4:8])
	m2 := archsimd.LoadUint32x4(right[0:4])
	m3 := archsimd.LoadUint32x4(right[4:8])
	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).Store(out[0:4])
	b.Xor(d).Store(out[4:8])
	return out
}

func compressNodeAVX512(out *[16]uint32, cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) {
	a := archsimd.LoadUint32x4(cv[0:4])
	b := archsimd.LoadUint32x4(cv[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(counter, blockLen, flags)
	m0 := archsimd.LoadUint32x4(block[0:4])
	m1 := archsimd.LoadUint32x4(block[4:8])
	m2 := archsimd.LoadUint32x4(block[8:12])
	m3 := archsimd.LoadUint32x4(block[12:16])

	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).Store(out[0:4])
	b.Xor(d).Store(out[4:8])
	c.Xor(archsimd.LoadUint32x4(cv[0:4])).Store(out[8:12])
	d.Xor(archsimd.LoadUint32x4(cv[4:8])).Store(out[12:16])
}

func compressCVAVX512(cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) (out [8]uint32) {
	a := archsimd.LoadUint32x4(cv[0:4])
	b := archsimd.LoadUint32x4(cv[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(counter, blockLen, flags)
	m0 := archsimd.LoadUint32x4(block[0:4])
	m1 := archsimd.LoadUint32x4(block[4:8])
	m2 := archsimd.LoadUint32x4(block[8:12])
	m3 := archsimd.LoadUint32x4(block[12:16])

	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).Store(out[0:4])
	b.Xor(d).Store(out[4:8])
	return out
}

func compressChunkBlocksAVX512(cv *[8]uint32, blocks []byte, counter uint64, flags uint32) {
	a := archsimd.LoadUint32x4(cv[0:4])
	b := archsimd.LoadUint32x4(cv[4:8])
	r16 := archsimd.LoadUint32x4Array(&rot16Vec4)
	r12 := archsimd.LoadUint32x4Array(&rot12Vec4)
	r8 := archsimd.LoadUint32x4Array(&rot8Vec4)
	r7 := archsimd.LoadUint32x4Array(&rot7Vec4)
	dMid := makeRow3AVX(counter, BlockSize, flags)
	d := dMid.Or(archsimd.LoadUint32x4Array(&row3FlagStartVec))

	for ; len(blocks) >= BlockSize; blocks = blocks[BlockSize:] {
		_ = blocks[63]
		c := archsimd.LoadUint32x4Array(&iv4)
		m0 := archsimd.LoadUint8x16(blocks[0:16]).ReshapeToUint32s()
		m1 := archsimd.LoadUint8x16(blocks[16:32]).ReshapeToUint32s()
		m2 := archsimd.LoadUint8x16(blocks[32:48]).ReshapeToUint32s()
		m3 := archsimd.LoadUint8x16(blocks[48:64]).ReshapeToUint32s()
		m0, m1, m2, m3 = initMsgRowAVX(m0, m1, m2, m3)

		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)

		a = a.Xor(c)
		b = b.Xor(d)
		d = dMid
	}
	a.Store(cv[0:4])
	b.Store(cv[4:8])
}

// -----------------------------------------------------------------------------
// 256-bit AVX-512VL row-wise pair kernels (2 chunks, 2 parents)
// -----------------------------------------------------------------------------

func gRowStepPairAVX512(a, b, c, d, mx, my, r16, r12, r8, r7 archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	a = a.Add(mx).Add(b)
	d = d.Xor(a).RotateRight(r16)
	c = c.Add(d)
	b = b.Xor(c).RotateRight(r12)
	a = a.Add(my).Add(b)
	d = d.Xor(a).RotateRight(r8)
	c = c.Add(d)
	b = b.Xor(c).RotateRight(r7)
	return a, b, c, d
}

func gRowColPairAVX512(a, b, c, d, mx, my, r16, r12, r8, r7 archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	a, b, c, d = gRowStepPairAVX512(a, b, c, d, mx, my, r16, r12, r8, r7)
	return a.PermuteScalarsGrouped(3, 0, 1, 2), b, c.PermuteScalarsGrouped(1, 2, 3, 0), d.PermuteScalarsGrouped(2, 3, 0, 1)
}

func gRowDiagPairAVX512(a, b, c, d, mx, my, r16, r12, r8, r7 archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	a, b, c, d = gRowStepPairAVX512(a, b, c, d, mx, my, r16, r12, r8, r7)
	return a.PermuteScalarsGrouped(1, 2, 3, 0), b, c.PermuteScalarsGrouped(3, 0, 1, 2), d.PermuteScalarsGrouped(2, 3, 0, 1)
}

func roundsRowPairAVX512(a, b, c, d, m0, m1, m2, m3 archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	r16 := archsimd.LoadUint32x8Array(&rot16Vec8)
	r12 := archsimd.LoadUint32x8Array(&rot12Vec8)
	r8 := archsimd.LoadUint32x8Array(&rot8Vec8)
	r7 := archsimd.LoadUint32x8Array(&rot7Vec8)
	m0, m1, m2, m3 = initMsgRowPairAVX2(m0, m1, m2, m3)

	a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	return a, b, c, d
}

func compressChunkPairAVX512(cvs *[2][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	_ = buf[2*ChunkSize-1]

	a := dup128To256(archsimd.LoadUint32x4(key[0:4]))
	b := dup128To256(archsimd.LoadUint32x4(key[4:8]))
	ivVec := dup128To256(archsimd.LoadUint32x4Array(&iv4))
	r16 := archsimd.LoadUint32x8Array(&rot16Vec8)
	r12 := archsimd.LoadUint32x8Array(&rot12Vec8)
	r8 := archsimd.LoadUint32x8Array(&rot8Vec8)
	r7 := archsimd.LoadUint32x8Array(&rot7Vec8)

	var dMid archsimd.Uint32x8
	dMid = dMid.SetLo(makeRow3AVX(counter, BlockSize, flags))
	dMid = dMid.SetHi(makeRow3AVX(counter+1, BlockSize, flags))
	d := dMid.Or(archsimd.LoadUint32x8Array(&row3FlagStartVec8))

	p := buf
	for blk := range 16 {
		_ = p[ChunkSize+63]
		if blk == 15 {
			d = dMid.Or(archsimd.LoadUint32x8Array(&row3FlagEndVec8))
		}
		m0 := loadPair256(p[0:16], p[ChunkSize+0:ChunkSize+16])
		m1 := loadPair256(p[16:32], p[ChunkSize+16:ChunkSize+32])
		m2 := loadPair256(p[32:48], p[ChunkSize+32:ChunkSize+48])
		m3 := loadPair256(p[48:64], p[ChunkSize+48:ChunkSize+64])
		p = p[BlockSize:]

		c := ivVec
		m0, m1, m2, m3 = initMsgRowPairAVX2(m0, m1, m2, m3)

		a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)

		a = a.Xor(c)
		b = b.Xor(d)
		d = dMid
	}

	a.GetLo().Store(cvs[0][0:4])
	b.GetLo().Store(cvs[0][4:8])
	a.GetHi().Store(cvs[1][0:4])
	b.GetHi().Store(cvs[1][4:8])
}

func compressParentPairOutAVX512(out *[2][8]uint32, in *[4][8]uint32, key *[8]uint32, flags uint32) {
	a := dup128To256(archsimd.LoadUint32x4(key[0:4]))
	b := dup128To256(archsimd.LoadUint32x4(key[4:8]))
	c := dup128To256(archsimd.LoadUint32x4Array(&iv4))
	d := dup128To256(makeRow3AVX(0, BlockSize, flags|FlagParent))

	var m0, m1, m2, m3 archsimd.Uint32x8
	m0 = m0.SetLo(archsimd.LoadUint32x4(in[0][0:4])).SetHi(archsimd.LoadUint32x4(in[2][0:4]))
	m1 = m1.SetLo(archsimd.LoadUint32x4(in[0][4:8])).SetHi(archsimd.LoadUint32x4(in[2][4:8]))
	m2 = m2.SetLo(archsimd.LoadUint32x4(in[1][0:4])).SetHi(archsimd.LoadUint32x4(in[3][0:4]))
	m3 = m3.SetLo(archsimd.LoadUint32x4(in[1][4:8])).SetHi(archsimd.LoadUint32x4(in[3][4:8]))

	a, b, c, d = roundsRowPairAVX512(a, b, c, d, m0, m1, m2, m3)
	a = a.Xor(c)
	b = b.Xor(d)
	a.GetLo().Store(out[0][0:4])
	b.GetLo().Store(out[0][4:8])
	a.GetHi().Store(out[1][0:4])
	b.GetHi().Store(out[1][4:8])
}

// -----------------------------------------------------------------------------
// 512-bit AVX-512 row-wise quad kernels (4 chunks, 4 parents)
// -----------------------------------------------------------------------------

func dup128To512(x archsimd.Uint32x4) archsimd.Uint32x16 {
	h := dup128To256(x)
	var v archsimd.Uint32x16
	return v.SetLo(h).SetHi(h)
}

func gRowStep4AVX512(a, b, c, d, mx, my, r16, r12, r8, r7 archsimd.Uint32x16) (archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16) {
	a = a.Add(mx).Add(b)
	d = d.Xor(a).RotateRight(r16)
	c = c.Add(d)
	b = b.Xor(c).RotateRight(r12)
	a = a.Add(my).Add(b)
	d = d.Xor(a).RotateRight(r8)
	c = c.Add(d)
	b = b.Xor(c).RotateRight(r7)
	return a, b, c, d
}

func initMsgRow4AVX512(m0, m1, m2, m3 archsimd.Uint32x16) (archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16) {
	t0 := m0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, m1)
	t1 := m0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, m1)
	t2 := m2.ConcatPermuteScalarsGrouped(0, 2, 4, 6, m3).PermuteScalarsGrouped(3, 0, 1, 2)
	t3 := m2.ConcatPermuteScalarsGrouped(1, 3, 5, 7, m3).PermuteScalarsGrouped(3, 0, 1, 2)
	return t0, t1, t2, t3
}

func permuteMsgRow4AVX512(m0, m1, m2, m3 archsimd.Uint32x16) (archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16) {
	t0 := m0.ConcatPermuteScalarsGrouped(2, 1, 5, 7, m1).PermuteScalarsGrouped(1, 2, 3, 0)
	t1 := m0.ConcatPermuteScalarsGrouped(3, 3, 6, 6, m2).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m0.ConcatPermuteScalarsGrouped(0, 0, 7, 7, m3))
	t2 := m3.ConcatPermuteScalarsGrouped(0, 0, 4, 4, m1).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m2.ConcatPermuteScalarsGrouped(3, 3, 5, 5, m3))
	t3 := m2.ConcatPermuteScalarsGrouped(1, 1, 6, 6, m3).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m1.ConcatPermuteScalarsGrouped(2, 2, 4, 4, m2))
	return t0, t1, t2, t3
}

func gRowCol4AVX512(a, b, c, d, mx, my, r16, r12, r8, r7 archsimd.Uint32x16) (archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16) {
	a, b, c, d = gRowStep4AVX512(a, b, c, d, mx, my, r16, r12, r8, r7)
	return a.PermuteScalarsGrouped(3, 0, 1, 2), b, c.PermuteScalarsGrouped(1, 2, 3, 0), d.PermuteScalarsGrouped(2, 3, 0, 1)
}

func gRowDiag4AVX512(a, b, c, d, mx, my, r16, r12, r8, r7 archsimd.Uint32x16) (archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16) {
	a, b, c, d = gRowStep4AVX512(a, b, c, d, mx, my, r16, r12, r8, r7)
	return a.PermuteScalarsGrouped(1, 2, 3, 0), b, c.PermuteScalarsGrouped(3, 0, 1, 2), d.PermuteScalarsGrouped(2, 3, 0, 1)
}

func roundsRow4AVX512(a, b, c, d, m0, m1, m2, m3 archsimd.Uint32x16) (archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16) {
	r16 := archsimd.LoadUint32x16Array(&rot16Vec16)
	r12 := archsimd.LoadUint32x16Array(&rot12Vec16)
	r8 := archsimd.LoadUint32x16Array(&rot8Vec16)
	r7 := archsimd.LoadUint32x16Array(&rot7Vec16)
	m0, m1, m2, m3 = initMsgRow4AVX512(m0, m1, m2, m3)

	a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
	a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
	a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
	a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
	a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
	a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
	a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
	a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
	return a, b, c, d
}

func compressParents4OutAVX512(out *[4][8]uint32, in *[8][8]uint32, key *[8]uint32, flags uint32) {
	a := dup128To512(archsimd.LoadUint32x4(key[0:4]))
	b := dup128To512(archsimd.LoadUint32x4(key[4:8]))
	c := dup128To512(archsimd.LoadUint32x4Array(&iv4))
	d := dup128To512(makeRow3AVX(0, BlockSize, flags|FlagParent))

	var lo, hi archsimd.Uint32x8
	var m0, m1, m2, m3 archsimd.Uint32x16
	lo = lo.SetLo(archsimd.LoadUint32x4(in[0][0:4])).SetHi(archsimd.LoadUint32x4(in[2][0:4]))
	hi = hi.SetLo(archsimd.LoadUint32x4(in[4][0:4])).SetHi(archsimd.LoadUint32x4(in[6][0:4]))
	m0 = m0.SetLo(lo).SetHi(hi)
	lo = lo.SetLo(archsimd.LoadUint32x4(in[0][4:8])).SetHi(archsimd.LoadUint32x4(in[2][4:8]))
	hi = hi.SetLo(archsimd.LoadUint32x4(in[4][4:8])).SetHi(archsimd.LoadUint32x4(in[6][4:8]))
	m1 = m1.SetLo(lo).SetHi(hi)
	lo = lo.SetLo(archsimd.LoadUint32x4(in[1][0:4])).SetHi(archsimd.LoadUint32x4(in[3][0:4]))
	hi = hi.SetLo(archsimd.LoadUint32x4(in[5][0:4])).SetHi(archsimd.LoadUint32x4(in[7][0:4]))
	m2 = m2.SetLo(lo).SetHi(hi)
	lo = lo.SetLo(archsimd.LoadUint32x4(in[1][4:8])).SetHi(archsimd.LoadUint32x4(in[3][4:8]))
	hi = hi.SetLo(archsimd.LoadUint32x4(in[5][4:8])).SetHi(archsimd.LoadUint32x4(in[7][4:8]))
	m3 = m3.SetLo(lo).SetHi(hi)

	a, b, c, d = roundsRow4AVX512(a, b, c, d, m0, m1, m2, m3)
	a = a.Xor(c)
	b = b.Xor(d)

	alo, ahi := a.GetLo(), a.GetHi()
	blo, bhi := b.GetLo(), b.GetHi()
	alo.GetLo().Store(out[0][0:4])
	blo.GetLo().Store(out[0][4:8])
	alo.GetHi().Store(out[1][0:4])
	blo.GetHi().Store(out[1][4:8])
	ahi.GetLo().Store(out[2][0:4])
	bhi.GetLo().Store(out[2][4:8])
	ahi.GetHi().Store(out[3][0:4])
	bhi.GetHi().Store(out[3][4:8])
}

func compressChunkQuadAVX512(cvs *[4][8]uint32, p0, p1, p2, p3 []byte, key *[8]uint32, counter uint64, flags uint32) {
	b0 := (*[ChunkSize]byte)(p0)
	b1 := (*[ChunkSize]byte)(p1)
	b2 := (*[ChunkSize]byte)(p2)
	b3 := (*[ChunkSize]byte)(p3)

	a := dup128To512(archsimd.LoadUint32x4(key[0:4]))
	b := dup128To512(archsimd.LoadUint32x4(key[4:8]))
	ivVec := dup128To512(archsimd.LoadUint32x4Array(&iv4))
	r16 := archsimd.LoadUint32x16Array(&rot16Vec16)
	r12 := archsimd.LoadUint32x16Array(&rot12Vec16)
	r8 := archsimd.LoadUint32x16Array(&rot8Vec16)
	r7 := archsimd.LoadUint32x16Array(&rot7Vec16)

	var dLo, dHi archsimd.Uint32x8
	dLo = dLo.SetLo(makeRow3AVX(counter, BlockSize, flags)).SetHi(makeRow3AVX(counter+1, BlockSize, flags))
	dHi = dHi.SetLo(makeRow3AVX(counter+2, BlockSize, flags)).SetHi(makeRow3AVX(counter+3, BlockSize, flags))
	var dMid archsimd.Uint32x16
	dMid = dMid.SetLo(dLo).SetHi(dHi)
	d := dMid.Or(archsimd.LoadUint32x16Array(&row3FlagStartVec16))

	for blk := range 16 {
		off := blk * BlockSize
		if blk == 15 {
			d = dMid.Or(archsimd.LoadUint32x16Array(&row3FlagEndVec16))
		}
		var m0, m1, m2, m3 archsimd.Uint32x16
		m0 = m0.SetLo(loadPair256(b0[off:off+16], b1[off:off+16])).SetHi(loadPair256(b2[off:off+16], b3[off:off+16]))
		m1 = m1.SetLo(loadPair256(b0[off+16:off+32], b1[off+16:off+32])).SetHi(loadPair256(b2[off+16:off+32], b3[off+16:off+32]))
		m2 = m2.SetLo(loadPair256(b0[off+32:off+48], b1[off+32:off+48])).SetHi(loadPair256(b2[off+32:off+48], b3[off+32:off+48]))
		m3 = m3.SetLo(loadPair256(b0[off+48:off+64], b1[off+48:off+64])).SetHi(loadPair256(b2[off+48:off+64], b3[off+48:off+64]))

		c := ivVec
		m0, m1, m2, m3 = initMsgRow4AVX512(m0, m1, m2, m3)

		a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
		a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
		a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
		a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
		a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
		a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)
		m0, m1, m2, m3 = permuteMsgRow4AVX512(m0, m1, m2, m3)
		a, b, c, d = gRowCol4AVX512(a, b, c, d, m0, m1, r16, r12, r8, r7)
		a, b, c, d = gRowDiag4AVX512(a, b, c, d, m2, m3, r16, r12, r8, r7)

		a = a.Xor(c)
		b = b.Xor(d)
		d = dMid
	}

	alo, ahi := a.GetLo(), a.GetHi()
	blo, bhi := b.GetLo(), b.GetHi()
	alo.GetLo().Store(cvs[0][0:4])
	blo.GetLo().Store(cvs[0][4:8])
	alo.GetHi().Store(cvs[1][0:4])
	blo.GetHi().Store(cvs[1][4:8])
	ahi.GetLo().Store(cvs[2][0:4])
	bhi.GetLo().Store(cvs[2][4:8])
	ahi.GetHi().Store(cvs[3][0:4])
	bhi.GetHi().Store(cvs[3][4:8])
}

// -----------------------------------------------------------------------------
// 8-way AVX-512VL YMM kernels (32 YMM registers + VPRORVD, zero state spills)
// -----------------------------------------------------------------------------

func g8AVX512(a, b, c, d archsimd.Uint32x8, mx, my *[8]uint32, r16, r12, r8, r7 archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	a = a.Add(archsimd.LoadUint32x8Array(mx)).Add(b)
	d = d.Xor(a).RotateRight(r16)
	c = c.Add(d)
	b = b.Xor(c).RotateRight(r12)
	a = a.Add(archsimd.LoadUint32x8Array(my)).Add(b)
	d = d.Xor(a).RotateRight(r8)
	c = c.Add(d)
	b = b.Xor(c).RotateRight(r7)
	return a, b, c, d
}

func compressChunks8AVX512WithScratch(cvs *[8][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32, sc *avx512Scratch) {
	_ = buf[8*ChunkSize-1]

	v0 := archsimd.BroadcastUint32x8(key[0])
	v1 := archsimd.BroadcastUint32x8(key[1])
	v2 := archsimd.BroadcastUint32x8(key[2])
	v3 := archsimd.BroadcastUint32x8(key[3])
	v4 := archsimd.BroadcastUint32x8(key[4])
	v5 := archsimd.BroadcastUint32x8(key[5])
	v6 := archsimd.BroadcastUint32x8(key[6])
	v7 := archsimd.BroadcastUint32x8(key[7])

	ctrLo, ctrHi := counters8(counter)
	r16 := archsimd.LoadUint32x8Array(&rot16Vec8)
	r12 := archsimd.LoadUint32x8Array(&rot12Vec8)
	r8 := archsimd.LoadUint32x8Array(&rot8Vec8)
	r7 := archsimd.LoadUint32x8Array(&rot7Vec8)
	mv := &sc.mv8
	p := buf
	for blk := range 16 {
		_ = p[7*ChunkSize+63]
		for q := range 4 {
			o := q * 16
			r0 := loadPair256(p[0*ChunkSize+o:0*ChunkSize+o+16], p[4*ChunkSize+o:4*ChunkSize+o+16])
			r1 := loadPair256(p[1*ChunkSize+o:1*ChunkSize+o+16], p[5*ChunkSize+o:5*ChunkSize+o+16])
			r2 := loadPair256(p[2*ChunkSize+o:2*ChunkSize+o+16], p[6*ChunkSize+o:6*ChunkSize+o+16])
			r3 := loadPair256(p[3*ChunkSize+o:3*ChunkSize+o+16], p[7*ChunkSize+o:7*ChunkSize+o+16])
			storeTransposed4x8AVX2((*[4][8]uint32)(mv[q*4:q*4+4]), r0, r1, r2, r3)
		}
		p = p[BlockSize:]

		f := flags
		if blk == 0 {
			f |= FlagChunkStart
		}
		if blk == 15 {
			f |= FlagChunkEnd
		}

		v8 := archsimd.LoadUint32x8Array(&iv0Vec8)
		v9 := archsimd.LoadUint32x8Array(&iv1Vec8)
		v10 := archsimd.LoadUint32x8Array(&iv2Vec8)
		v11 := archsimd.LoadUint32x8Array(&iv3Vec8)
		v12 := ctrLo
		v13 := ctrHi
		v14 := archsimd.LoadUint32x8Array(&blockLenVec8)
		v15 := archsimd.BroadcastUint32x8(f)

		// Round 0
		v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[0], &mv[1], r16, r12, r8, r7)
		v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[2], &mv[3], r16, r12, r8, r7)
		v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[4], &mv[5], r16, r12, r8, r7)
		v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[6], &mv[7], r16, r12, r8, r7)
		v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[8], &mv[9], r16, r12, r8, r7)
		v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[10], &mv[11], r16, r12, r8, r7)
		v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[12], &mv[13], r16, r12, r8, r7)
		v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[14], &mv[15], r16, r12, r8, r7)

		// Round 1
		v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[2], &mv[6], r16, r12, r8, r7)
		v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[3], &mv[10], r16, r12, r8, r7)
		v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[7], &mv[0], r16, r12, r8, r7)
		v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[4], &mv[13], r16, r12, r8, r7)
		v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[1], &mv[11], r16, r12, r8, r7)
		v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[12], &mv[5], r16, r12, r8, r7)
		v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[9], &mv[14], r16, r12, r8, r7)
		v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[15], &mv[8], r16, r12, r8, r7)

		// Round 2
		v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[3], &mv[4], r16, r12, r8, r7)
		v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[10], &mv[12], r16, r12, r8, r7)
		v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[13], &mv[2], r16, r12, r8, r7)
		v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[7], &mv[14], r16, r12, r8, r7)
		v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[6], &mv[5], r16, r12, r8, r7)
		v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[9], &mv[0], r16, r12, r8, r7)
		v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[11], &mv[15], r16, r12, r8, r7)
		v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[8], &mv[1], r16, r12, r8, r7)

		// Round 3
		v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[10], &mv[7], r16, r12, r8, r7)
		v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[12], &mv[9], r16, r12, r8, r7)
		v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[14], &mv[3], r16, r12, r8, r7)
		v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[13], &mv[15], r16, r12, r8, r7)
		v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[4], &mv[0], r16, r12, r8, r7)
		v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[11], &mv[2], r16, r12, r8, r7)
		v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[5], &mv[8], r16, r12, r8, r7)
		v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[1], &mv[6], r16, r12, r8, r7)

		// Round 4
		v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[12], &mv[13], r16, r12, r8, r7)
		v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[9], &mv[11], r16, r12, r8, r7)
		v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[15], &mv[10], r16, r12, r8, r7)
		v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[14], &mv[8], r16, r12, r8, r7)
		v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[7], &mv[2], r16, r12, r8, r7)
		v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[5], &mv[3], r16, r12, r8, r7)
		v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[0], &mv[1], r16, r12, r8, r7)
		v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[6], &mv[4], r16, r12, r8, r7)

		// Round 5
		v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[9], &mv[14], r16, r12, r8, r7)
		v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[11], &mv[5], r16, r12, r8, r7)
		v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[8], &mv[12], r16, r12, r8, r7)
		v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[15], &mv[1], r16, r12, r8, r7)
		v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[13], &mv[3], r16, r12, r8, r7)
		v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[0], &mv[10], r16, r12, r8, r7)
		v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[2], &mv[6], r16, r12, r8, r7)
		v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[4], &mv[7], r16, r12, r8, r7)

		// Round 6
		v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[11], &mv[15], r16, r12, r8, r7)
		v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[5], &mv[0], r16, r12, r8, r7)
		v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[1], &mv[9], r16, r12, r8, r7)
		v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[8], &mv[6], r16, r12, r8, r7)
		v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[14], &mv[10], r16, r12, r8, r7)
		v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[2], &mv[12], r16, r12, r8, r7)
		v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[3], &mv[4], r16, r12, r8, r7)
		v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[7], &mv[13], r16, r12, r8, r7)

		v0 = v0.Xor(v8)
		v1 = v1.Xor(v9)
		v2 = v2.Xor(v10)
		v3 = v3.Xor(v11)
		v4 = v4.Xor(v12)
		v5 = v5.Xor(v13)
		v6 = v6.Xor(v14)
		v7 = v7.Xor(v15)
	}

	o0, o1, o2, o3, o4, o5, o6, o7 := transpose8AVX2(v0, v1, v2, v3, v4, v5, v6, v7)
	o0.StoreArray(&cvs[0])
	o1.StoreArray(&cvs[1])
	o2.StoreArray(&cvs[2])
	o3.StoreArray(&cvs[3])
	o4.StoreArray(&cvs[4])
	o5.StoreArray(&cvs[5])
	o6.StoreArray(&cvs[6])
	o7.StoreArray(&cvs[7])
}

func compressParents8OutAVX512WithScratch(out *[8][8]uint32, in *[16][8]uint32, key *[8]uint32, flags uint32, sc *avx512Scratch) {
	mv := &sc.mv8
	loadTransposed8ParentsAVX2(mv, in)

	v0 := archsimd.BroadcastUint32x8(key[0])
	v1 := archsimd.BroadcastUint32x8(key[1])
	v2 := archsimd.BroadcastUint32x8(key[2])
	v3 := archsimd.BroadcastUint32x8(key[3])
	v4 := archsimd.BroadcastUint32x8(key[4])
	v5 := archsimd.BroadcastUint32x8(key[5])
	v6 := archsimd.BroadcastUint32x8(key[6])
	v7 := archsimd.BroadcastUint32x8(key[7])
	v8 := archsimd.LoadUint32x8Array(&iv0Vec8)
	v9 := archsimd.LoadUint32x8Array(&iv1Vec8)
	v10 := archsimd.LoadUint32x8Array(&iv2Vec8)
	v11 := archsimd.LoadUint32x8Array(&iv3Vec8)
	var v12, v13 archsimd.Uint32x8
	v14 := archsimd.LoadUint32x8Array(&blockLenVec8)
	v15 := archsimd.BroadcastUint32x8(flags | FlagParent)
	r16 := archsimd.LoadUint32x8Array(&rot16Vec8)
	r12 := archsimd.LoadUint32x8Array(&rot12Vec8)
	r8 := archsimd.LoadUint32x8Array(&rot8Vec8)
	r7 := archsimd.LoadUint32x8Array(&rot7Vec8)

	// Round 0
	v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[0], &mv[1], r16, r12, r8, r7)
	v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[2], &mv[3], r16, r12, r8, r7)
	v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[4], &mv[5], r16, r12, r8, r7)
	v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[6], &mv[7], r16, r12, r8, r7)
	v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[8], &mv[9], r16, r12, r8, r7)
	v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[10], &mv[11], r16, r12, r8, r7)
	v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[12], &mv[13], r16, r12, r8, r7)
	v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[14], &mv[15], r16, r12, r8, r7)

	// Round 1
	v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[2], &mv[6], r16, r12, r8, r7)
	v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[3], &mv[10], r16, r12, r8, r7)
	v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[7], &mv[0], r16, r12, r8, r7)
	v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[4], &mv[13], r16, r12, r8, r7)
	v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[1], &mv[11], r16, r12, r8, r7)
	v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[12], &mv[5], r16, r12, r8, r7)
	v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[9], &mv[14], r16, r12, r8, r7)
	v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[15], &mv[8], r16, r12, r8, r7)

	// Round 2
	v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[3], &mv[4], r16, r12, r8, r7)
	v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[10], &mv[12], r16, r12, r8, r7)
	v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[13], &mv[2], r16, r12, r8, r7)
	v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[7], &mv[14], r16, r12, r8, r7)
	v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[6], &mv[5], r16, r12, r8, r7)
	v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[9], &mv[0], r16, r12, r8, r7)
	v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[11], &mv[15], r16, r12, r8, r7)
	v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[8], &mv[1], r16, r12, r8, r7)

	// Round 3
	v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[10], &mv[7], r16, r12, r8, r7)
	v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[12], &mv[9], r16, r12, r8, r7)
	v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[14], &mv[3], r16, r12, r8, r7)
	v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[13], &mv[15], r16, r12, r8, r7)
	v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[4], &mv[0], r16, r12, r8, r7)
	v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[11], &mv[2], r16, r12, r8, r7)
	v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[5], &mv[8], r16, r12, r8, r7)
	v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[1], &mv[6], r16, r12, r8, r7)

	// Round 4
	v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[12], &mv[13], r16, r12, r8, r7)
	v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[9], &mv[11], r16, r12, r8, r7)
	v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[15], &mv[10], r16, r12, r8, r7)
	v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[14], &mv[8], r16, r12, r8, r7)
	v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[7], &mv[2], r16, r12, r8, r7)
	v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[5], &mv[3], r16, r12, r8, r7)
	v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[0], &mv[1], r16, r12, r8, r7)
	v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[6], &mv[4], r16, r12, r8, r7)

	// Round 5
	v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[9], &mv[14], r16, r12, r8, r7)
	v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[11], &mv[5], r16, r12, r8, r7)
	v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[8], &mv[12], r16, r12, r8, r7)
	v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[15], &mv[1], r16, r12, r8, r7)
	v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[13], &mv[3], r16, r12, r8, r7)
	v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[0], &mv[10], r16, r12, r8, r7)
	v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[2], &mv[6], r16, r12, r8, r7)
	v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[4], &mv[7], r16, r12, r8, r7)

	// Round 6
	v0, v4, v8, v12 = g8AVX512(v0, v4, v8, v12, &mv[11], &mv[15], r16, r12, r8, r7)
	v1, v5, v9, v13 = g8AVX512(v1, v5, v9, v13, &mv[5], &mv[0], r16, r12, r8, r7)
	v2, v6, v10, v14 = g8AVX512(v2, v6, v10, v14, &mv[1], &mv[9], r16, r12, r8, r7)
	v3, v7, v11, v15 = g8AVX512(v3, v7, v11, v15, &mv[8], &mv[6], r16, r12, r8, r7)
	v0, v5, v10, v15 = g8AVX512(v0, v5, v10, v15, &mv[14], &mv[10], r16, r12, r8, r7)
	v1, v6, v11, v12 = g8AVX512(v1, v6, v11, v12, &mv[2], &mv[12], r16, r12, r8, r7)
	v2, v7, v8, v13 = g8AVX512(v2, v7, v8, v13, &mv[3], &mv[4], r16, r12, r8, r7)
	v3, v4, v9, v14 = g8AVX512(v3, v4, v9, v14, &mv[7], &mv[13], r16, r12, r8, r7)

	o0, o1, o2, o3, o4, o5, o6, o7 := transpose8AVX2(
		v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11),
		v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15),
	)
	o0.StoreArray(&out[0])
	o1.StoreArray(&out[1])
	o2.StoreArray(&out[2])
	o3.StoreArray(&out[3])
	o4.StoreArray(&out[4])
	o5.StoreArray(&out[5])
	o6.StoreArray(&out[6])
	o7.StoreArray(&out[7])
}

// -----------------------------------------------------------------------------
// 16-way AVX-512 ZMM kernels (32 ZMM registers + VPRORVD, zero state spills)
// -----------------------------------------------------------------------------

func counters16(counter uint64) (lo, hi archsimd.Uint32x16) {
	if uint32(counter) <= math.MaxUint32-15 {
		lo = archsimd.BroadcastUint32x16(uint32(counter)).Add(archsimd.LoadUint32x16Array(&seq16))
		hi = archsimd.BroadcastUint32x16(uint32(counter >> 32))
		return lo, hi
	}
	return counters16Wrap(counter)
}

//go:noinline
func counters16Wrap(counter uint64) (archsimd.Uint32x16, archsimd.Uint32x16) {
	var loArr, hiArr [16]uint32
	for i := range 16 {
		c := counter + uint64(i)
		loArr[i] = uint32(c)
		hiArr[i] = uint32(c >> 32)
	}
	return archsimd.LoadUint32x16Array(&loArr), archsimd.LoadUint32x16Array(&hiArr)
}

func loadPair512(lo, hi []byte) archsimd.Uint32x16 {
	var z archsimd.Uint32x16
	z = z.SetLo(archsimd.LoadUint8x32(lo).ReshapeToUint32s())
	return z.SetHi(archsimd.LoadUint8x32(hi).ReshapeToUint32s())
}

func transposeStore16HalfAVX512(dst *[8][16]uint32, s0, s1, s2, s3, s4, s5, s6, s7 archsimd.Uint32x16, evenIdx, oddIdx archsimd.Uint64x8) {
	u0 := s0.InterleaveLoGrouped(s1).ReshapeToUint64s()
	u1 := s0.InterleaveHiGrouped(s1).ReshapeToUint64s()
	u2 := s2.InterleaveLoGrouped(s3).ReshapeToUint64s()
	u3 := s2.InterleaveHiGrouped(s3).ReshapeToUint64s()
	u4 := s4.InterleaveLoGrouped(s5).ReshapeToUint64s()
	u5 := s4.InterleaveHiGrouped(s5).ReshapeToUint64s()
	u6 := s6.InterleaveLoGrouped(s7).ReshapeToUint64s()
	u7 := s6.InterleaveHiGrouped(s7).ReshapeToUint64s()

	b0 := u0.InterleaveLoGrouped(u2)
	b1 := u0.InterleaveHiGrouped(u2)
	b2 := u1.InterleaveLoGrouped(u3)
	b3 := u1.InterleaveHiGrouped(u3)
	b4 := u4.InterleaveLoGrouped(u6)
	b5 := u4.InterleaveHiGrouped(u6)
	b6 := u5.InterleaveLoGrouped(u7)
	b7 := u5.InterleaveHiGrouped(u7)

	b0.ConcatPermute(b4, evenIdx).ReshapeToUint32s().StoreArray(&dst[0])
	b0.ConcatPermute(b4, oddIdx).ReshapeToUint32s().StoreArray(&dst[4])
	b1.ConcatPermute(b5, evenIdx).ReshapeToUint32s().StoreArray(&dst[1])
	b1.ConcatPermute(b5, oddIdx).ReshapeToUint32s().StoreArray(&dst[5])
	b2.ConcatPermute(b6, evenIdx).ReshapeToUint32s().StoreArray(&dst[2])
	b2.ConcatPermute(b6, oddIdx).ReshapeToUint32s().StoreArray(&dst[6])
	b3.ConcatPermute(b7, evenIdx).ReshapeToUint32s().StoreArray(&dst[3])
	b3.ConcatPermute(b7, oddIdx).ReshapeToUint32s().StoreArray(&dst[7])
}

func loadTransposed16HalfAVX512(p []byte, dst *[8][16]uint32, evenIdx, oddIdx archsimd.Uint64x8) {
	_ = p[15*ChunkSize+31]
	s0 := loadPair512(p[0*ChunkSize:], p[4*ChunkSize:])
	s1 := loadPair512(p[1*ChunkSize:], p[5*ChunkSize:])
	s2 := loadPair512(p[2*ChunkSize:], p[6*ChunkSize:])
	s3 := loadPair512(p[3*ChunkSize:], p[7*ChunkSize:])
	s4 := loadPair512(p[8*ChunkSize:], p[12*ChunkSize:])
	s5 := loadPair512(p[9*ChunkSize:], p[13*ChunkSize:])
	s6 := loadPair512(p[10*ChunkSize:], p[14*ChunkSize:])
	s7 := loadPair512(p[11*ChunkSize:], p[15*ChunkSize:])
	transposeStore16HalfAVX512(dst, s0, s1, s2, s3, s4, s5, s6, s7, evenIdx, oddIdx)
}

func loadTransposed16HalfCombinedAVX512(p []byte, dst *[8][16]uint32, evenIdx, oddIdx archsimd.Uint64x8) {
	_ = p[16320+31]
	s0 := loadPair512(p[256:], p[4544:])
	s1 := loadPair512(p[1280:], p[5568:])
	s2 := loadPair512(p[2368:], p[6656:])
	s3 := loadPair512(p[3392:], p[7680:])
	s4 := loadPair512(p[8896:], p[13184:])
	s5 := loadPair512(p[9920:], p[14208:])
	s6 := loadPair512(p[11008:], p[15296:])
	s7 := loadPair512(p[12032:], p[16320:])
	transposeStore16HalfAVX512(dst, s0, s1, s2, s3, s4, s5, s6, s7, evenIdx, oddIdx)
}

func storeTransposed8x16AVX512(cvs *[16][8]uint32, v0, v1, v2, v3, v4, v5, v6, v7 archsimd.Uint32x16) {
	a0 := v0.InterleaveLoGrouped(v1).ReshapeToUint64s()
	a1 := v0.InterleaveHiGrouped(v1).ReshapeToUint64s()
	a2 := v2.InterleaveLoGrouped(v3).ReshapeToUint64s()
	a3 := v2.InterleaveHiGrouped(v3).ReshapeToUint64s()
	a4 := v4.InterleaveLoGrouped(v5).ReshapeToUint64s()
	a5 := v4.InterleaveHiGrouped(v5).ReshapeToUint64s()
	a6 := v6.InterleaveLoGrouped(v7).ReshapeToUint64s()
	a7 := v6.InterleaveHiGrouped(v7).ReshapeToUint64s()

	b0 := a0.InterleaveLoGrouped(a2)
	b1 := a0.InterleaveHiGrouped(a2)
	b2 := a1.InterleaveLoGrouped(a3)
	b3 := a1.InterleaveHiGrouped(a3)
	b4 := a4.InterleaveLoGrouped(a6)
	b5 := a4.InterleaveHiGrouped(a6)
	b6 := a5.InterleaveLoGrouped(a7)
	b7 := a5.InterleaveHiGrouped(a7)

	loIdx := archsimd.LoadUint64x8Array(&cvLoIdx64)
	hiIdx := archsimd.LoadUint64x8Array(&cvHiIdx64)

	p0 := b0.ConcatPermute(b4, loIdx).ReshapeToUint32s()
	q0 := b0.ConcatPermute(b4, hiIdx).ReshapeToUint32s()
	p0.GetLo().StoreArray(&cvs[0])
	p0.GetHi().StoreArray(&cvs[8])
	q0.GetLo().StoreArray(&cvs[4])
	q0.GetHi().StoreArray(&cvs[12])

	p1 := b1.ConcatPermute(b5, loIdx).ReshapeToUint32s()
	q1 := b1.ConcatPermute(b5, hiIdx).ReshapeToUint32s()
	p1.GetLo().StoreArray(&cvs[1])
	p1.GetHi().StoreArray(&cvs[9])
	q1.GetLo().StoreArray(&cvs[5])
	q1.GetHi().StoreArray(&cvs[13])

	p2 := b2.ConcatPermute(b6, loIdx).ReshapeToUint32s()
	q2 := b2.ConcatPermute(b6, hiIdx).ReshapeToUint32s()
	p2.GetLo().StoreArray(&cvs[2])
	p2.GetHi().StoreArray(&cvs[10])
	q2.GetLo().StoreArray(&cvs[6])
	q2.GetHi().StoreArray(&cvs[14])

	p3 := b3.ConcatPermute(b7, loIdx).ReshapeToUint32s()
	q3 := b3.ConcatPermute(b7, hiIdx).ReshapeToUint32s()
	p3.GetLo().StoreArray(&cvs[3])
	p3.GetHi().StoreArray(&cvs[11])
	q3.GetLo().StoreArray(&cvs[7])
	q3.GetHi().StoreArray(&cvs[15])
}

func store4x16HalfAVX512(out []byte, off int, bLo, bHi, loIdx, hiIdx archsimd.Uint64x8) {
	p := bLo.ConcatPermute(bHi, loIdx).ReshapeToUint32s()
	q := bLo.ConcatPermute(bHi, hiIdx).ReshapeToUint32s()
	p.GetLo().ReshapeToUint8s().Store(out[0*64+off:])
	p.GetHi().ReshapeToUint8s().Store(out[8*64+off:])
	q.GetLo().ReshapeToUint8s().Store(out[4*64+off:])
	q.GetHi().ReshapeToUint8s().Store(out[12*64+off:])
}

func g16AVX512(a, b, c, d archsimd.Uint32x16, mx, my *[16]uint32, r16, r12, r8, r7 archsimd.Uint32x16) (archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16, archsimd.Uint32x16) {
	a = a.Add(archsimd.LoadUint32x16Array(mx)).Add(b)
	d = d.Xor(a).RotateRight(r16)
	c = c.Add(d)
	b = b.Xor(c).RotateRight(r12)
	a = a.Add(archsimd.LoadUint32x16Array(my)).Add(b)
	d = d.Xor(a).RotateRight(r8)
	c = c.Add(d)
	b = b.Xor(c).RotateRight(r7)
	return a, b, c, d
}

func compressChunks16AVX512WithScratch(cvs *[16][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32, sc *avx512Scratch) {
	compressChunks16AVX512Core(cvs, buf, key, counter, flags, sc, false)
}

func compressChunks16AVX512Core(cvs *[16][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32, sc *avx512Scratch, combined bool) {
	if combined {
		_ = buf[BaoCombined16Size-1]
	} else {
		_ = buf[16*ChunkSize-1]
	}

	ctrLo, ctrHi := counters16(counter)

	v0 := archsimd.BroadcastUint32x16(key[0])
	v1 := archsimd.BroadcastUint32x16(key[1])
	v2 := archsimd.BroadcastUint32x16(key[2])
	v3 := archsimd.BroadcastUint32x16(key[3])
	v4 := archsimd.BroadcastUint32x16(key[4])
	v5 := archsimd.BroadcastUint32x16(key[5])
	v6 := archsimd.BroadcastUint32x16(key[6])
	v7 := archsimd.BroadcastUint32x16(key[7])
	r16 := archsimd.LoadUint32x16Array(&rot16Vec16)
	r12 := archsimd.LoadUint32x16Array(&rot12Vec16)
	r8 := archsimd.LoadUint32x16Array(&rot8Vec16)
	r7 := archsimd.LoadUint32x16Array(&rot7Vec16)
	evenIdx := archsimd.LoadUint64x8Array(&evenLanes64)
	oddIdx := archsimd.LoadUint64x8Array(&oddLanes64)
	mv := &sc.mv
	p := buf

	for blk := range 16 {
		if combined {
			loadTransposed16HalfCombinedAVX512(p, (*[8][16]uint32)(mv[0:8]), evenIdx, oddIdx)
			loadTransposed16HalfCombinedAVX512(p[32:], (*[8][16]uint32)(mv[8:16]), evenIdx, oddIdx)
		} else {
			loadTransposed16HalfAVX512(p, (*[8][16]uint32)(mv[0:8]), evenIdx, oddIdx)
			loadTransposed16HalfAVX512(p[32:], (*[8][16]uint32)(mv[8:16]), evenIdx, oddIdx)
		}
		p = p[BlockSize:]

		f := flags
		if blk == 0 {
			f |= FlagChunkStart
		}
		if blk == 15 {
			f |= FlagChunkEnd
		}

		v8 := archsimd.LoadUint32x16Array(&iv0Vec16)
		v9 := archsimd.LoadUint32x16Array(&iv1Vec16)
		v10 := archsimd.LoadUint32x16Array(&iv2Vec16)
		v11 := archsimd.LoadUint32x16Array(&iv3Vec16)
		v12 := ctrLo
		v13 := ctrHi
		v14 := archsimd.LoadUint32x16Array(&blockLenVec16)
		v15 := archsimd.BroadcastUint32x16(f)

		// Round 0
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[0], &mv[1], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[2], &mv[3], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[4], &mv[5], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[6], &mv[7], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[8], &mv[9], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[10], &mv[11], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[12], &mv[13], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[14], &mv[15], r16, r12, r8, r7)

		// Round 1
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[2], &mv[6], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[3], &mv[10], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[7], &mv[0], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[4], &mv[13], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[1], &mv[11], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[12], &mv[5], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[9], &mv[14], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[15], &mv[8], r16, r12, r8, r7)

		// Round 2
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[3], &mv[4], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[10], &mv[12], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[13], &mv[2], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[7], &mv[14], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[6], &mv[5], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[9], &mv[0], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[11], &mv[15], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[8], &mv[1], r16, r12, r8, r7)

		// Round 3
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[10], &mv[7], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[12], &mv[9], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[14], &mv[3], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[13], &mv[15], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[4], &mv[0], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[11], &mv[2], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[5], &mv[8], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[1], &mv[6], r16, r12, r8, r7)

		// Round 4
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[12], &mv[13], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[9], &mv[11], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[15], &mv[10], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[14], &mv[8], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[7], &mv[2], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[5], &mv[3], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[0], &mv[1], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[6], &mv[4], r16, r12, r8, r7)

		// Round 5
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[9], &mv[14], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[11], &mv[5], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[8], &mv[12], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[15], &mv[1], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[13], &mv[3], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[0], &mv[10], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[2], &mv[6], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[4], &mv[7], r16, r12, r8, r7)

		// Round 6
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[11], &mv[15], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[5], &mv[0], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[1], &mv[9], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[8], &mv[6], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[14], &mv[10], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[2], &mv[12], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[3], &mv[4], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[7], &mv[13], r16, r12, r8, r7)

		v0 = v0.Xor(v8)
		v1 = v1.Xor(v9)
		v2 = v2.Xor(v10)
		v3 = v3.Xor(v11)
		v4 = v4.Xor(v12)
		v5 = v5.Xor(v13)
		v6 = v6.Xor(v14)
		v7 = v7.Xor(v15)
	}

	storeTransposed8x16AVX512(cvs, v0, v1, v2, v3, v4, v5, v6, v7)
}

// -----------------------------------------------------------------------------
// Fused 16 KiB full-buffer, Bao subtree, and dispatch helpers for AVX-512
// -----------------------------------------------------------------------------

func reduceFullBufferAVX512WithScratch(buf []byte, key *[8]uint32, counter uint64, flags uint32, sc *avx512Scratch) (left, right [8]uint32) {
	var lvl3 [16][8]uint32
	var lvl2 [8][8]uint32
	var lvl1 [4][8]uint32
	var lvl0 [2][8]uint32
	compressChunks16AVX512WithScratch(&lvl3, buf, key, counter, flags, sc)
	compressParents8OutAVX512WithScratch(&lvl2, &lvl3, key, flags, sc)
	compressParents4OutAVX512(&lvl1, &lvl2, key, flags)
	compressParentPairOutAVX512(&lvl0, &lvl1, key, flags)
	return lvl0[0], lvl0[1]
}

func sum256FullBufferAVX512(b []byte) [32]byte {
	sc := avx512ScratchPool.Get().(*avx512Scratch)
	left, right := reduceFullBufferAVX512WithScratch(b, &IV, 0, 0, sc)
	avx512ScratchPool.Put(sc)
	return sum256ParentAVX512(&left, &right)
}

func compressBufferFullAVX512(buf *[MaxSIMD * ChunkSize]byte, key *[8]uint32, counter uint64, flags uint32) Node {
	sc := avx512ScratchPool.Get().(*avx512Scratch)
	left, right := reduceFullBufferAVX512WithScratch(buf[:], key, counter, flags, sc)
	avx512ScratchPool.Put(sc)
	return ParentNode(left, right, key, flags)
}

func compressFullBuffersRangeAVX512(cvs [][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	const bufsize = MaxSIMD * ChunkSize
	sc := avx512ScratchPool.Get().(*avx512Scratch)
	for i := range cvs {
		b := buf[i*bufsize : (i+1)*bufsize]
		left, right := reduceFullBufferAVX512WithScratch(b, key, counter+uint64(i)*MaxSIMD, flags, sc)
		cvs[i] = compressParentCVAVX512(&left, &right, key, flags)
	}
	avx512ScratchPool.Put(sc)
}

func reduceSubtree16ParentsAVX512(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, rootFlags uint32, sc *avx512Scratch) [8]uint32 {
	compressParents8OutAVX512WithScratch(lvl2, lvl3, &IV, 0, sc)
	avx512ScratchPool.Put(sc)
	compressParents4OutAVX512(lvl1, lvl2, &IV, 0)
	compressParentPairOutAVX512(lvl0, lvl1, &IV, 0)
	return compressParentCVAVX512(&lvl0[0], &lvl0[1], &IV, rootFlags)
}

func compressSubtree16AVX512(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, counter uint64, rootFlags uint32) [8]uint32 {
	sc := avx512ScratchPool.Get().(*avx512Scratch)
	compressChunks16AVX512Core(lvl3, buf, &IV, counter, 0, sc, false)
	return reduceSubtree16ParentsAVX512(lvl0, lvl1, lvl2, lvl3, rootFlags, sc)
}

func compressSubtree16CombinedAVX512(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, enc []byte, counter uint64, rootFlags uint32) [8]uint32 {
	sc := avx512ScratchPool.Get().(*avx512Scratch)
	compressChunks16AVX512Core(lvl3, enc, &IV, counter, 0, sc, true)
	return reduceSubtree16ParentsAVX512(lvl0, lvl1, lvl2, lvl3, rootFlags, sc)
}

func compressChunksDispatchAVX512(cvs *[MaxSIMD][8]uint32, buf []byte, n int, key *[8]uint32, counter uint64, flags uint32) {
	switch {
	case n == 1:
		cvs[0] = ChainingValue(compressChunk(buf[:ChunkSize], key, counter, flags))
	case n == 2:
		compressChunkPairAVX512((*[2][8]uint32)(cvs[:2]), buf[:2*ChunkSize], key, counter, flags)
	case n == 3:
		compressChunkQuadAVX512((*[4][8]uint32)(cvs[:4]), buf[0:ChunkSize], buf[ChunkSize:2*ChunkSize], buf[2*ChunkSize:3*ChunkSize], buf[2*ChunkSize:3*ChunkSize], key, counter, flags)
	case n == 4:
		compressChunkQuadAVX512((*[4][8]uint32)(cvs[:4]), buf[0:ChunkSize], buf[ChunkSize:2*ChunkSize], buf[2*ChunkSize:3*ChunkSize], buf[3*ChunkSize:4*ChunkSize], key, counter, flags)
	case n <= 8:
		sc := avx512ScratchPool.Get().(*avx512Scratch)
		if len(buf) >= 8*ChunkSize {
			compressChunks8AVX512WithScratch((*[8][8]uint32)(cvs[:8]), buf[:8*ChunkSize], key, counter, flags, sc)
		} else {
			var tmp [8 * ChunkSize]byte
			copy(tmp[:], buf[:n*ChunkSize])
			compressChunks8AVX512WithScratch((*[8][8]uint32)(cvs[:8]), tmp[:], key, counter, flags, sc)
		}
		avx512ScratchPool.Put(sc)
	case len(buf) >= 16*ChunkSize:
		sc := avx512ScratchPool.Get().(*avx512Scratch)
		compressChunks16AVX512WithScratch(cvs, buf[:16*ChunkSize], key, counter, flags, sc)
		avx512ScratchPool.Put(sc)
	default:
		sc := avx512ScratchPool.Get().(*avx512Scratch)
		compressChunks8AVX512WithScratch((*[8][8]uint32)(cvs[:8]), buf[:8*ChunkSize], key, counter, flags, sc)
		tail := buf[8*ChunkSize:]
		rem := n - 8
		switch rem {
		case 1:
			cvs[8] = ChainingValue(compressChunk(tail[:ChunkSize], key, counter+8, flags))
		case 2:
			compressChunkPairAVX512((*[2][8]uint32)(cvs[8:10]), tail[:2*ChunkSize], key, counter+8, flags)
		case 3:
			compressChunkQuadAVX512((*[4][8]uint32)(cvs[8:12]), tail[0:ChunkSize], tail[ChunkSize:2*ChunkSize], tail[2*ChunkSize:3*ChunkSize], tail[2*ChunkSize:3*ChunkSize], key, counter+8, flags)
		case 4:
			compressChunkQuadAVX512((*[4][8]uint32)(cvs[8:12]), tail[0:ChunkSize], tail[ChunkSize:2*ChunkSize], tail[2*ChunkSize:3*ChunkSize], tail[3*ChunkSize:4*ChunkSize], key, counter+8, flags)
		default:
			var tmp [8 * ChunkSize]byte
			copy(tmp[:], tail[:rem*ChunkSize])
			compressChunks8AVX512WithScratch((*[8][8]uint32)(cvs[8:16]), tmp[:], key, counter+8, flags, sc)
		}
		avx512ScratchPool.Put(sc)
	}
}

func compressBlocks16AVX512(out *[1024]byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32) {
	compressBlocksRunAVX512(out[:], block, cv, counter, blockLen, flags)
}

func compressBlocksRunAVX512(dst []byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32) {
	if len(dst) == 0 {
		return
	}
	numBlocks := uint64(len(dst) / BlockSize)
	if uint64(uint32(counter))+numBlocks > math.MaxUint32+1 {
		n := Node{CV: *cv, Block: *block, Counter: counter, BlockLen: blockLen, Flags: flags}
		compressBlocksRunGeneric(dst, &n)
		return
	}
	// Stack-local broadcast tables stay non-escaping on the stack (0 allocs,
	// 0 sync.Pool overhead); passing pointers across a noinline boundary lets
	// every g16AVX512 step memory-fold VPADDD directly from L1 with zero ZMM spills.
	var mv [16][16]uint32
	for i := range 16 {
		archsimd.BroadcastUint32x16(block[i]).StoreArray(&mv[i])
	}
	var cvVec [8][16]uint32
	for i := range 8 {
		archsimd.BroadcastUint32x16(cv[i]).StoreArray(&cvVec[i])
	}
	compressBlocksLoopAVX512(dst, &mv, &cvVec, counter, blockLen, flags)
}

//go:noinline
func compressBlocksLoopAVX512(dst []byte, mv *[16][16]uint32, cvVec *[8][16]uint32, counter uint64, blockLen uint32, flags uint32) {
	ctrLo := archsimd.BroadcastUint32x16(uint32(counter)).Add(archsimd.LoadUint32x16Array(&seq16))
	ctrHi := archsimd.BroadcastUint32x16(uint32(counter >> 32))
	inc16 := archsimd.LoadUint32x16Array(&inc16Vec16)
	blVec := archsimd.BroadcastUint32x16(blockLen)
	flVec := archsimd.BroadcastUint32x16(flags)
	r16 := archsimd.LoadUint32x16Array(&rot16Vec16)
	r12 := archsimd.LoadUint32x16Array(&rot12Vec16)
	r8 := archsimd.LoadUint32x16Array(&rot8Vec16)
	r7 := archsimd.LoadUint32x16Array(&rot7Vec16)

	for off := 0; off < len(dst); off += MaxSIMD * BlockSize {
		v0 := archsimd.LoadUint32x16Array(&cvVec[0])
		v1 := archsimd.LoadUint32x16Array(&cvVec[1])
		v2 := archsimd.LoadUint32x16Array(&cvVec[2])
		v3 := archsimd.LoadUint32x16Array(&cvVec[3])
		v4 := archsimd.LoadUint32x16Array(&cvVec[4])
		v5 := archsimd.LoadUint32x16Array(&cvVec[5])
		v6 := archsimd.LoadUint32x16Array(&cvVec[6])
		v7 := archsimd.LoadUint32x16Array(&cvVec[7])
		v8 := archsimd.LoadUint32x16Array(&iv0Vec16)
		v9 := archsimd.LoadUint32x16Array(&iv1Vec16)
		v10 := archsimd.LoadUint32x16Array(&iv2Vec16)
		v11 := archsimd.LoadUint32x16Array(&iv3Vec16)
		v12 := ctrLo
		v13 := ctrHi
		v14 := blVec
		v15 := flVec

		// Round 0
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[0], &mv[1], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[2], &mv[3], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[4], &mv[5], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[6], &mv[7], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[8], &mv[9], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[10], &mv[11], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[12], &mv[13], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[14], &mv[15], r16, r12, r8, r7)

		// Round 1
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[2], &mv[6], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[3], &mv[10], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[7], &mv[0], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[4], &mv[13], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[1], &mv[11], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[12], &mv[5], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[9], &mv[14], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[15], &mv[8], r16, r12, r8, r7)

		// Round 2
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[3], &mv[4], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[10], &mv[12], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[13], &mv[2], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[7], &mv[14], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[6], &mv[5], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[9], &mv[0], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[11], &mv[15], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[8], &mv[1], r16, r12, r8, r7)

		// Round 3
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[10], &mv[7], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[12], &mv[9], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[14], &mv[3], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[13], &mv[15], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[4], &mv[0], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[11], &mv[2], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[5], &mv[8], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[1], &mv[6], r16, r12, r8, r7)

		// Round 4
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[12], &mv[13], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[9], &mv[11], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[15], &mv[10], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[14], &mv[8], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[7], &mv[2], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[5], &mv[3], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[0], &mv[1], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[6], &mv[4], r16, r12, r8, r7)

		// Round 5
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[9], &mv[14], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[11], &mv[5], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[8], &mv[12], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[15], &mv[1], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[13], &mv[3], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[0], &mv[10], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[2], &mv[6], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[4], &mv[7], r16, r12, r8, r7)

		// Round 6
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[11], &mv[15], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[5], &mv[0], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[1], &mv[9], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[8], &mv[6], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[14], &mv[10], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[2], &mv[12], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[3], &mv[4], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[7], &mv[13], r16, r12, r8, r7)

		out := dst[off : off+MaxSIMD*BlockSize]
		_ = out[MaxSIMD*BlockSize-1]
		loIdx := archsimd.LoadUint64x8Array(&cvLoIdx64)
		hiIdx := archsimd.LoadUint64x8Array(&cvHiIdx64)

		// First half of each 64-byte output block (words 0..7): v0^v8 .. v7^v15.
		v0 = v0.Xor(v8)
		v1 = v1.Xor(v9)
		v2 = v2.Xor(v10)
		v3 = v3.Xor(v11)
		v4 = v4.Xor(v12)
		v5 = v5.Xor(v13)
		v6 = v6.Xor(v14)
		v7 = v7.Xor(v15)
		{
			a0 := v0.InterleaveLoGrouped(v1).ReshapeToUint64s()
			a1 := v0.InterleaveHiGrouped(v1).ReshapeToUint64s()
			a2 := v2.InterleaveLoGrouped(v3).ReshapeToUint64s()
			a3 := v2.InterleaveHiGrouped(v3).ReshapeToUint64s()
			a4 := v4.InterleaveLoGrouped(v5).ReshapeToUint64s()
			a5 := v4.InterleaveHiGrouped(v5).ReshapeToUint64s()
			a6 := v6.InterleaveLoGrouped(v7).ReshapeToUint64s()
			a7 := v6.InterleaveHiGrouped(v7).ReshapeToUint64s()
			store4x16HalfAVX512(out[0*64:], 0, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx)
			store4x16HalfAVX512(out[1*64:], 0, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx)
			store4x16HalfAVX512(out[2*64:], 0, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx)
			store4x16HalfAVX512(out[3*64:], 0, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx)
		}

		// Second half of each 64-byte output block (words 8..15): v8^cv0 .. v15^cv7.
		v8 = v8.Xor(archsimd.LoadUint32x16Array(&cvVec[0]))
		v9 = v9.Xor(archsimd.LoadUint32x16Array(&cvVec[1]))
		v10 = v10.Xor(archsimd.LoadUint32x16Array(&cvVec[2]))
		v11 = v11.Xor(archsimd.LoadUint32x16Array(&cvVec[3]))
		v12 = v12.Xor(archsimd.LoadUint32x16Array(&cvVec[4]))
		v13 = v13.Xor(archsimd.LoadUint32x16Array(&cvVec[5]))
		v14 = v14.Xor(archsimd.LoadUint32x16Array(&cvVec[6]))
		v15 = v15.Xor(archsimd.LoadUint32x16Array(&cvVec[7]))
		{
			a0 := v8.InterleaveLoGrouped(v9).ReshapeToUint64s()
			a1 := v8.InterleaveHiGrouped(v9).ReshapeToUint64s()
			a2 := v10.InterleaveLoGrouped(v11).ReshapeToUint64s()
			a3 := v10.InterleaveHiGrouped(v11).ReshapeToUint64s()
			a4 := v12.InterleaveLoGrouped(v13).ReshapeToUint64s()
			a5 := v12.InterleaveHiGrouped(v13).ReshapeToUint64s()
			a6 := v14.InterleaveLoGrouped(v15).ReshapeToUint64s()
			a7 := v14.InterleaveHiGrouped(v15).ReshapeToUint64s()
			store4x16HalfAVX512(out[0*64:], 32, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx)
			store4x16HalfAVX512(out[1*64:], 32, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx)
			store4x16HalfAVX512(out[2*64:], 32, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx)
			store4x16HalfAVX512(out[3*64:], 32, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx)
		}

		ctrLo = ctrLo.Add(inc16)
	}
}
