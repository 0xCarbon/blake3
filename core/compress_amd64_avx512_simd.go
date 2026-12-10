//go:build amd64 && goexperiment.simd

package core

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
	rot16Vec4      = [4]uint32{16, 16, 16, 16}
	rot12Vec4      = [4]uint32{12, 12, 12, 12}
	rot8Vec4       = [4]uint32{8, 8, 8, 8}
	rot7Vec4       = [4]uint32{7, 7, 7, 7}
	rot16Vec8      = [8]uint32{16, 16, 16, 16, 16, 16, 16, 16}
	rot12Vec8      = [8]uint32{12, 12, 12, 12, 12, 12, 12, 12}
	rot8Vec8       = [8]uint32{8, 8, 8, 8, 8, 8, 8, 8}
	rot7Vec8       = [8]uint32{7, 7, 7, 7, 7, 7, 7, 7}
	rot16Vec16     = [16]uint32{16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16}
	rot12Vec16     = [16]uint32{12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12}
	rot8Vec16      = [16]uint32{8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8}
	rot7Vec16      = [16]uint32{7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7}
	inc16Vec16     = [16]uint32{16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16}
	flagStartVec16 = [16]uint32{
		FlagChunkStart, FlagChunkStart, FlagChunkStart, FlagChunkStart,
		FlagChunkStart, FlagChunkStart, FlagChunkStart, FlagChunkStart,
		FlagChunkStart, FlagChunkStart, FlagChunkStart, FlagChunkStart,
		FlagChunkStart, FlagChunkStart, FlagChunkStart, FlagChunkStart,
	}
	flagEndVec16 = [16]uint32{
		FlagChunkEnd, FlagChunkEnd, FlagChunkEnd, FlagChunkEnd,
		FlagChunkEnd, FlagChunkEnd, FlagChunkEnd, FlagChunkEnd,
		FlagChunkEnd, FlagChunkEnd, FlagChunkEnd, FlagChunkEnd,
		FlagChunkEnd, FlagChunkEnd, FlagChunkEnd, FlagChunkEnd,
	}
	ivPair8 = [8]uint32{
		0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
		0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
	}
	ivQuad16 = [16]uint32{
		0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
		0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
		0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
		0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
	}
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

func sum256BlockVecsIntoAVX512(out *[32]byte, a, b archsimd.Uint32x4, src []byte, flags uint32) {
	if len(src) != BlockSize {
		sum256ShortBlockVecsIntoAVX512(out, a, b, src, flags)
		return
	}
	_ = src[63]
	c := archsimd.LoadUint32x4Array(&iv4)
	d := archsimd.LoadUint32x4Array(&row3Block64Root).SetElem(3, flags|FlagChunkStart|FlagChunkEnd|FlagRoot)
	m0 := archsimd.LoadUint8x16(src[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(src[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(src[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(src[48:64]).ReshapeToUint32s()
	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
}

//go:noinline
func sum256ShortBlockVecsIntoAVX512(out *[32]byte, a, b archsimd.Uint32x4, src []byte, flags uint32) {
	var pad [BlockSize]byte
	copy(pad[:], src)
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(0, uint32(len(src)), flags|FlagChunkStart|FlagChunkEnd|FlagRoot)
	m0 := archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
}

func sum256BlockCVIntoAVX512(out *[32]byte, cv *[8]uint32, src []byte, flags uint32) {
	a := archsimd.LoadUint32x4(cv[0:4])
	b := archsimd.LoadUint32x4(cv[4:8])
	sum256BlockVecsIntoAVX512(out, a, b, src, flags)
}

func sum256BlockKeyBytesIntoAVX512(out *[32]byte, key *[32]byte, src []byte, flags uint32) {
	a := archsimd.LoadUint8x16(key[0:16]).ReshapeToUint32s()
	b := archsimd.LoadUint8x16(key[16:32]).ReshapeToUint32s()
	sum256BlockVecsIntoAVX512(out, a, b, src, flags)
}

func sum512BlockVecsIntoAVX512(out *[64]byte, cv0, cv1 archsimd.Uint32x4, src []byte, flags uint32) {
	var m0, m1, m2, m3 archsimd.Uint32x4
	if len(src) == BlockSize {
		_ = src[63]
		m0 = archsimd.LoadUint8x16(src[0:16]).ReshapeToUint32s()
		m1 = archsimd.LoadUint8x16(src[16:32]).ReshapeToUint32s()
		m2 = archsimd.LoadUint8x16(src[32:48]).ReshapeToUint32s()
		m3 = archsimd.LoadUint8x16(src[48:64]).ReshapeToUint32s()
	} else {
		var pad [BlockSize]byte
		copy(pad[:], src)
		m0 = archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
		m1 = archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
		m2 = archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
		m3 = archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	}
	d := makeRow3AVX(0, uint32(len(src)), flags|FlagChunkStart|FlagChunkEnd|FlagRoot)
	a, b, c, d := roundsRowAVX512(cv0, cv1, archsimd.LoadUint32x4Array(&iv4), d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
	c.Xor(cv0).ReshapeToUint8s().Store(out[32:48])
	d.Xor(cv1).ReshapeToUint8s().Store(out[48:64])
}

func sum512BlockCVIntoAVX512(out *[64]byte, cv *[8]uint32, src []byte, flags uint32) {
	cv0 := archsimd.LoadUint32x4(cv[0:4])
	cv1 := archsimd.LoadUint32x4(cv[4:8])
	sum512BlockVecsIntoAVX512(out, cv0, cv1, src, flags)
}

func sum512BlockKeyBytesIntoAVX512(out *[64]byte, key *[32]byte, src []byte, flags uint32) {
	cv0 := archsimd.LoadUint8x16(key[0:16]).ReshapeToUint32s()
	cv1 := archsimd.LoadUint8x16(key[16:32]).ReshapeToUint32s()
	sum512BlockVecsIntoAVX512(out, cv0, cv1, src, flags)
}

func sum256ChunkVecsIntoAVX512(out *[32]byte, a, b archsimd.Uint32x4, src []byte, flags uint32) {
	if len(src) <= BlockSize {
		sum256BlockVecsIntoAVX512(out, a, b, src, flags)
		return
	}
	dStart := makeRow3AVX(0, BlockSize, flags|FlagChunkStart)
	dMid := makeRow3AVX(0, BlockSize, flags)
	dEnd := makeRow3AVX(0, BlockSize, flags|FlagChunkEnd|FlagRoot)
	first := true

	for len(src) >= BlockSize {
		_ = src[63]
		last := len(src) == BlockSize
		c := archsimd.LoadUint32x4Array(&iv4)
		var d archsimd.Uint32x4
		if first {
			d = dStart
			first = false
		} else if last {
			d = dEnd
		} else {
			d = dMid
		}
		m0 := archsimd.LoadUint8x16(src[0:16]).ReshapeToUint32s()
		m1 := archsimd.LoadUint8x16(src[16:32]).ReshapeToUint32s()
		m2 := archsimd.LoadUint8x16(src[32:48]).ReshapeToUint32s()
		m3 := archsimd.LoadUint8x16(src[48:64]).ReshapeToUint32s()
		a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
		a = a.Xor(c)
		b = b.Xor(d)
		if last {
			a.ReshapeToUint8s().Store(out[0:16])
			b.ReshapeToUint8s().Store(out[16:32])
			return
		}
		src = src[BlockSize:]
	}
	sum256ChunkShortTailCVIntoAVX512(out, a, b, src, flags)
}

func sum256ChunkCVIntoAVX512(out *[32]byte, cv *[8]uint32, src []byte, flags uint32) {
	a := archsimd.LoadUint32x4(cv[0:4])
	b := archsimd.LoadUint32x4(cv[4:8])
	sum256ChunkVecsIntoAVX512(out, a, b, src, flags)
}

func sum256ChunkKeyBytesIntoAVX512(out *[32]byte, key *[32]byte, src []byte, flags uint32) {
	a := archsimd.LoadUint8x16(key[0:16]).ReshapeToUint32s()
	b := archsimd.LoadUint8x16(key[16:32]).ReshapeToUint32s()
	sum256ChunkVecsIntoAVX512(out, a, b, src, flags)
}

//go:noinline
func sum256ChunkShortTailCVIntoAVX512(out *[32]byte, a, b archsimd.Uint32x4, src []byte, flags uint32) {
	var pad [BlockSize]byte
	copy(pad[:], src)
	m0 := archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(0, uint32(len(src)), flags|FlagChunkEnd|FlagRoot)
	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
}

func compressCVBlockAVX512(cv *[8]uint32, src []byte, flags uint32) (out [8]uint32) {
	if len(src) != BlockSize {
		return compressShortCVBlockAVX512(cv, src, flags)
	}
	_ = src[63]
	a := archsimd.LoadUint32x4(cv[0:4])
	b := archsimd.LoadUint32x4(cv[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(0, BlockSize, flags)
	m0 := archsimd.LoadUint8x16(src[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(src[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(src[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(src[48:64]).ReshapeToUint32s()
	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).Store(out[0:4])
	b.Xor(d).Store(out[4:8])
	return out
}

//go:noinline
func compressShortCVBlockAVX512(cv *[8]uint32, src []byte, flags uint32) (out [8]uint32) {
	var pad [BlockSize]byte
	copy(pad[:], src)
	a := archsimd.LoadUint32x4(cv[0:4])
	b := archsimd.LoadUint32x4(cv[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(0, uint32(len(src)), flags)
	m0 := archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	a, b, c, d = roundsRowAVX512(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).Store(out[0:4])
	b.Xor(d).Store(out[4:8])
	return out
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
	sum512NodeCtrIntoAVX512(out, n, n.Counter)
}

func sum512NodeCtrIntoAVX512(out *[64]byte, n *Node, ctr uint64) {
	cv0 := archsimd.LoadUint32x4(n.CV[0:4])
	cv1 := archsimd.LoadUint32x4(n.CV[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(ctr, n.BlockLen, n.Flags)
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
	// Load cv before writing out so cv aliasing out[0:8] is safe.
	hi0 := c.Xor(archsimd.LoadUint32x4(cv[0:4]))
	hi1 := d.Xor(archsimd.LoadUint32x4(cv[4:8]))
	a.Xor(c).Store(out[0:4])
	b.Xor(d).Store(out[4:8])
	hi0.Store(out[8:12])
	hi1.Store(out[12:16])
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
	dMid := makeRow3AVX(counter, BlockSize, flags&^FlagChunkStart)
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
//
// Go 1.27 lowers 256-bit VEX ops (VPADDD/VPXOR/VSHUFPS) to Y0..Y14 (15 usable
// YMM registers), so folding the rotation count vectors directly into EVEX
// VPRORVD memory operands and keeping rounds in a 7-iteration loop prevents
// cross-round message-schedule hoisting and keeps pair kernels spill-free.
// -----------------------------------------------------------------------------

func gRowStepPairAVX512(a, b, c, d, mx, my archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	a = a.Add(mx).Add(b)
	d = d.Xor(a).RotateRight(archsimd.LoadUint32x8Array(&rot16Vec8))
	c = c.Add(d)
	b = b.Xor(c).RotateRight(archsimd.LoadUint32x8Array(&rot12Vec8))
	a = a.Add(my).Add(b)
	d = d.Xor(a).RotateRight(archsimd.LoadUint32x8Array(&rot8Vec8))
	c = c.Add(d)
	b = b.Xor(c).RotateRight(archsimd.LoadUint32x8Array(&rot7Vec8))
	return a, b, c, d
}

func gRowColPairAVX512(a, b, c, d, mx, my archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	a, b, c, d = gRowStepPairAVX512(a, b, c, d, mx, my)
	return a.PermuteScalarsGrouped(3, 0, 1, 2), b, c.PermuteScalarsGrouped(1, 2, 3, 0), d.PermuteScalarsGrouped(2, 3, 0, 1)
}

func gRowDiagPairAVX512(a, b, c, d, mx, my archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	a, b, c, d = gRowStepPairAVX512(a, b, c, d, mx, my)
	return a.PermuteScalarsGrouped(1, 2, 3, 0), b, c.PermuteScalarsGrouped(3, 0, 1, 2), d.PermuteScalarsGrouped(2, 3, 0, 1)
}

func roundsRowPairAVX512(a, b, c, d, m0, m1, m2, m3 archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	m0, m1, m2, m3 = initMsgRowPairAVX2(m0, m1, m2, m3)

	for r := range 7 {
		a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1)
		a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3)
		if r < 6 {
			m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		}
	}
	return a, b, c, d
}

func compressChunkPairAVX512(cvs *[2][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	_ = buf[2*ChunkSize-1]

	a := dup128To256(archsimd.LoadUint32x4(key[0:4]))
	b := dup128To256(archsimd.LoadUint32x4(key[4:8]))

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

		c := archsimd.LoadUint32x8Array(&ivPair8)
		m0, m1, m2, m3 = initMsgRowPairAVX2(m0, m1, m2, m3)

		for r := range 7 {
			a, b, c, d = gRowColPairAVX512(a, b, c, d, m0, m1)
			a, b, c, d = gRowDiagPairAVX512(a, b, c, d, m2, m3)
			if r < 6 {
				m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
			}
		}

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

		c := archsimd.LoadUint32x16Array(&ivQuad16)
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

func loadPair512With(base archsimd.Uint32x16, lo, hi []byte) archsimd.Uint32x16 {
	return base.SetLo(archsimd.LoadUint8x32(lo).ReshapeToUint32s()).SetHi(archsimd.LoadUint8x32(hi).ReshapeToUint32s())
}

func loadCVPair512(lo, hi *[8]uint32) archsimd.Uint32x16 {
	var z archsimd.Uint32x16
	z = z.SetLo(archsimd.LoadUint32x8Array(lo))
	return z.SetHi(archsimd.LoadUint32x8Array(hi))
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
	_ = buf[16*ChunkSize-1]

	ctrLo, ctrHi := counters16(counter)
	flagsVec := archsimd.BroadcastUint32x16(flags)

	v0 := archsimd.BroadcastUint32x16(key[0])
	v1 := archsimd.BroadcastUint32x16(key[1])
	v2 := archsimd.BroadcastUint32x16(key[2])
	v3 := archsimd.BroadcastUint32x16(key[3])
	v4 := archsimd.BroadcastUint32x16(key[4])
	v5 := archsimd.BroadcastUint32x16(key[5])
	v6 := archsimd.BroadcastUint32x16(key[6])
	v7 := archsimd.BroadcastUint32x16(key[7])
	mv := &sc.mv
	p := buf

	for blk := range 16 {
		for h := range 2 {
			q := p[h*32:]
			_ = q[15*ChunkSize+31]
			s0 := loadPair512With(v0, q[0*ChunkSize:], q[4*ChunkSize:])
			s1 := loadPair512With(v0, q[1*ChunkSize:], q[5*ChunkSize:])
			u0 := s0.InterleaveLoGrouped(s1).ReshapeToUint64s()
			u1 := s0.InterleaveHiGrouped(s1).ReshapeToUint64s()
			s2 := loadPair512With(v0, q[2*ChunkSize:], q[6*ChunkSize:])
			s3 := loadPair512With(v0, q[3*ChunkSize:], q[7*ChunkSize:])
			u2 := s2.InterleaveLoGrouped(s3).ReshapeToUint64s()
			u3 := s2.InterleaveHiGrouped(s3).ReshapeToUint64s()
			b0 := u0.InterleaveLoGrouped(u2)
			b1 := u0.InterleaveHiGrouped(u2)
			b2 := u1.InterleaveLoGrouped(u3)
			b3 := u1.InterleaveHiGrouped(u3)

			s4 := loadPair512With(v0, q[8*ChunkSize:], q[12*ChunkSize:])
			s5 := loadPair512With(v0, q[9*ChunkSize:], q[13*ChunkSize:])
			u4 := s4.InterleaveLoGrouped(s5).ReshapeToUint64s()
			u5 := s4.InterleaveHiGrouped(s5).ReshapeToUint64s()
			s6 := loadPair512With(v0, q[10*ChunkSize:], q[14*ChunkSize:])
			s7 := loadPair512With(v0, q[11*ChunkSize:], q[15*ChunkSize:])
			u6 := s6.InterleaveLoGrouped(s7).ReshapeToUint64s()
			u7 := s6.InterleaveHiGrouped(s7).ReshapeToUint64s()

			dst := (*[8][16]uint32)(mv[h*8 : h*8+8])
			b4 := u4.InterleaveLoGrouped(u6)
			b0.ConcatPermute(b4, archsimd.LoadUint64x8Array(&evenLanes64)).ReshapeToUint32s().StoreArray(&dst[0])
			b0.ConcatPermute(b4, archsimd.LoadUint64x8Array(&oddLanes64)).ReshapeToUint32s().StoreArray(&dst[4])
			b5 := u4.InterleaveHiGrouped(u6)
			b1.ConcatPermute(b5, archsimd.LoadUint64x8Array(&evenLanes64)).ReshapeToUint32s().StoreArray(&dst[1])
			b1.ConcatPermute(b5, archsimd.LoadUint64x8Array(&oddLanes64)).ReshapeToUint32s().StoreArray(&dst[5])
			b6 := u5.InterleaveLoGrouped(u7)
			b2.ConcatPermute(b6, archsimd.LoadUint64x8Array(&evenLanes64)).ReshapeToUint32s().StoreArray(&dst[2])
			b2.ConcatPermute(b6, archsimd.LoadUint64x8Array(&oddLanes64)).ReshapeToUint32s().StoreArray(&dst[6])
			b7 := u5.InterleaveHiGrouped(u7)
			b3.ConcatPermute(b7, archsimd.LoadUint64x8Array(&evenLanes64)).ReshapeToUint32s().StoreArray(&dst[3])
			b3.ConcatPermute(b7, archsimd.LoadUint64x8Array(&oddLanes64)).ReshapeToUint32s().StoreArray(&dst[7])
		}
		p = p[BlockSize:]

		v15 := flagsVec
		if blk == 0 {
			v15 = v15.Or(archsimd.LoadUint32x16Array(&flagStartVec16))
		} else if blk == 15 {
			v15 = v15.Or(archsimd.LoadUint32x16Array(&flagEndVec16))
		}
		v8 := archsimd.LoadUint32x16Array(&iv0Vec16)
		v9 := archsimd.LoadUint32x16Array(&iv1Vec16)
		v10 := archsimd.LoadUint32x16Array(&iv2Vec16)
		v11 := archsimd.LoadUint32x16Array(&iv3Vec16)
		v12 := ctrLo
		v13 := ctrHi
		v14 := archsimd.LoadUint32x16Array(&blockLenVec16)
		r16 := archsimd.LoadUint32x16Array(&rot16Vec16)
		r12 := archsimd.LoadUint32x16Array(&rot12Vec16)
		r8 := archsimd.LoadUint32x16Array(&rot8Vec16)
		r7 := archsimd.LoadUint32x16Array(&rot7Vec16)

		for r := range 7 {
			s := &msgSchedule[r]
			v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[s[0]&15], &mv[s[1]&15], r16, r12, r8, r7)
			v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[s[2]&15], &mv[s[3]&15], r16, r12, r8, r7)
			v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[s[4]&15], &mv[s[5]&15], r16, r12, r8, r7)
			v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[s[6]&15], &mv[s[7]&15], r16, r12, r8, r7)
			v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[s[8]&15], &mv[s[9]&15], r16, r12, r8, r7)
			v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[s[10]&15], &mv[s[11]&15], r16, r12, r8, r7)
			v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[s[12]&15], &mv[s[13]&15], r16, r12, r8, r7)
			v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[s[14]&15], &mv[s[15]&15], r16, r12, r8, r7)
		}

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

func compressChunks16CombinedAVX512WithScratch(cvs *[16][8]uint32, enc []byte, key *[8]uint32, counter uint64, flags uint32, sc *avx512Scratch) {
	_ = enc[BaoCombined16Size-1]

	ctrLo, ctrHi := counters16(counter)
	flagsVec := archsimd.BroadcastUint32x16(flags)

	v0 := archsimd.BroadcastUint32x16(key[0])
	v1 := archsimd.BroadcastUint32x16(key[1])
	v2 := archsimd.BroadcastUint32x16(key[2])
	v3 := archsimd.BroadcastUint32x16(key[3])
	v4 := archsimd.BroadcastUint32x16(key[4])
	v5 := archsimd.BroadcastUint32x16(key[5])
	v6 := archsimd.BroadcastUint32x16(key[6])
	v7 := archsimd.BroadcastUint32x16(key[7])
	mv := &sc.mv
	p := enc

	for blk := range 16 {
		for h := range 2 {
			q := p[h*32:]
			_ = q[16320+31]
			s0 := loadPair512With(v0, q[256:], q[4544:])
			s1 := loadPair512With(v0, q[1280:], q[5568:])
			u0 := s0.InterleaveLoGrouped(s1).ReshapeToUint64s()
			u1 := s0.InterleaveHiGrouped(s1).ReshapeToUint64s()
			s2 := loadPair512With(v0, q[2368:], q[6656:])
			s3 := loadPair512With(v0, q[3392:], q[7680:])
			u2 := s2.InterleaveLoGrouped(s3).ReshapeToUint64s()
			u3 := s2.InterleaveHiGrouped(s3).ReshapeToUint64s()
			b0 := u0.InterleaveLoGrouped(u2)
			b1 := u0.InterleaveHiGrouped(u2)
			b2 := u1.InterleaveLoGrouped(u3)
			b3 := u1.InterleaveHiGrouped(u3)

			s4 := loadPair512With(v0, q[8896:], q[13184:])
			s5 := loadPair512With(v0, q[9920:], q[14208:])
			u4 := s4.InterleaveLoGrouped(s5).ReshapeToUint64s()
			u5 := s4.InterleaveHiGrouped(s5).ReshapeToUint64s()
			s6 := loadPair512With(v0, q[11008:], q[15296:])
			s7 := loadPair512With(v0, q[12032:], q[16320:])
			u6 := s6.InterleaveLoGrouped(s7).ReshapeToUint64s()
			u7 := s6.InterleaveHiGrouped(s7).ReshapeToUint64s()

			dst := (*[8][16]uint32)(mv[h*8 : h*8+8])
			b4 := u4.InterleaveLoGrouped(u6)
			b0.ConcatPermute(b4, archsimd.LoadUint64x8Array(&evenLanes64)).ReshapeToUint32s().StoreArray(&dst[0])
			b0.ConcatPermute(b4, archsimd.LoadUint64x8Array(&oddLanes64)).ReshapeToUint32s().StoreArray(&dst[4])
			b5 := u4.InterleaveHiGrouped(u6)
			b1.ConcatPermute(b5, archsimd.LoadUint64x8Array(&evenLanes64)).ReshapeToUint32s().StoreArray(&dst[1])
			b1.ConcatPermute(b5, archsimd.LoadUint64x8Array(&oddLanes64)).ReshapeToUint32s().StoreArray(&dst[5])
			b6 := u5.InterleaveLoGrouped(u7)
			b2.ConcatPermute(b6, archsimd.LoadUint64x8Array(&evenLanes64)).ReshapeToUint32s().StoreArray(&dst[2])
			b2.ConcatPermute(b6, archsimd.LoadUint64x8Array(&oddLanes64)).ReshapeToUint32s().StoreArray(&dst[6])
			b7 := u5.InterleaveHiGrouped(u7)
			b3.ConcatPermute(b7, archsimd.LoadUint64x8Array(&evenLanes64)).ReshapeToUint32s().StoreArray(&dst[3])
			b3.ConcatPermute(b7, archsimd.LoadUint64x8Array(&oddLanes64)).ReshapeToUint32s().StoreArray(&dst[7])
		}
		p = p[BlockSize:]

		v15 := flagsVec
		if blk == 0 {
			v15 = v15.Or(archsimd.LoadUint32x16Array(&flagStartVec16))
		} else if blk == 15 {
			v15 = v15.Or(archsimd.LoadUint32x16Array(&flagEndVec16))
		}
		v8 := archsimd.LoadUint32x16Array(&iv0Vec16)
		v9 := archsimd.LoadUint32x16Array(&iv1Vec16)
		v10 := archsimd.LoadUint32x16Array(&iv2Vec16)
		v11 := archsimd.LoadUint32x16Array(&iv3Vec16)
		v12 := ctrLo
		v13 := ctrHi
		v14 := archsimd.LoadUint32x16Array(&blockLenVec16)
		r16 := archsimd.LoadUint32x16Array(&rot16Vec16)
		r12 := archsimd.LoadUint32x16Array(&rot12Vec16)
		r8 := archsimd.LoadUint32x16Array(&rot8Vec16)
		r7 := archsimd.LoadUint32x16Array(&rot7Vec16)

		for r := range 7 {
			s := &msgSchedule[r]
			v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[s[0]&15], &mv[s[1]&15], r16, r12, r8, r7)
			v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[s[2]&15], &mv[s[3]&15], r16, r12, r8, r7)
			v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[s[4]&15], &mv[s[5]&15], r16, r12, r8, r7)
			v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[s[6]&15], &mv[s[7]&15], r16, r12, r8, r7)
			v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[s[8]&15], &mv[s[9]&15], r16, r12, r8, r7)
			v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[s[10]&15], &mv[s[11]&15], r16, r12, r8, r7)
			v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[s[12]&15], &mv[s[13]&15], r16, r12, r8, r7)
			v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[s[14]&15], &mv[s[15]&15], r16, r12, r8, r7)
		}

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

// compressParents16AVX512WithScratch merges 16 pairs of child CVs (in[0..31])
// into 16 parent CVs (out[0..15]) in one 512-bit ZMM pass. All inputs are
// transposed into sc.mv before any outputs are written, so out may safely
// alias in[:16].
func compressParents16AVX512WithScratch(out *[16][8]uint32, in *[32][8]uint32, key *[8]uint32, flags uint32, sc *avx512Scratch) {
	evenIdx := archsimd.LoadUint64x8Array(&evenLanes64)
	oddIdx := archsimd.LoadUint64x8Array(&oddLanes64)
	mv := &sc.mv

	for h := range 2 {
		s0 := loadCVPair512(&in[0+h], &in[8+h])
		s1 := loadCVPair512(&in[2+h], &in[10+h])
		u0 := s0.InterleaveLoGrouped(s1).ReshapeToUint64s()
		u1 := s0.InterleaveHiGrouped(s1).ReshapeToUint64s()
		s2 := loadCVPair512(&in[4+h], &in[12+h])
		s3 := loadCVPair512(&in[6+h], &in[14+h])
		u2 := s2.InterleaveLoGrouped(s3).ReshapeToUint64s()
		u3 := s2.InterleaveHiGrouped(s3).ReshapeToUint64s()
		b0 := u0.InterleaveLoGrouped(u2)
		b1 := u0.InterleaveHiGrouped(u2)
		b2 := u1.InterleaveLoGrouped(u3)
		b3 := u1.InterleaveHiGrouped(u3)

		s4 := loadCVPair512(&in[16+h], &in[24+h])
		s5 := loadCVPair512(&in[18+h], &in[26+h])
		u4 := s4.InterleaveLoGrouped(s5).ReshapeToUint64s()
		u5 := s4.InterleaveHiGrouped(s5).ReshapeToUint64s()
		s6 := loadCVPair512(&in[20+h], &in[28+h])
		s7 := loadCVPair512(&in[22+h], &in[30+h])
		u6 := s6.InterleaveLoGrouped(s7).ReshapeToUint64s()
		u7 := s6.InterleaveHiGrouped(s7).ReshapeToUint64s()
		b4 := u4.InterleaveLoGrouped(u6)
		b5 := u4.InterleaveHiGrouped(u6)
		b6 := u5.InterleaveLoGrouped(u7)
		b7 := u5.InterleaveHiGrouped(u7)

		dst := (*[8][16]uint32)(mv[h*8 : h*8+8])
		b0.ConcatPermute(b4, evenIdx).ReshapeToUint32s().StoreArray(&dst[0])
		b0.ConcatPermute(b4, oddIdx).ReshapeToUint32s().StoreArray(&dst[4])
		b1.ConcatPermute(b5, evenIdx).ReshapeToUint32s().StoreArray(&dst[1])
		b1.ConcatPermute(b5, oddIdx).ReshapeToUint32s().StoreArray(&dst[5])
		b2.ConcatPermute(b6, evenIdx).ReshapeToUint32s().StoreArray(&dst[2])
		b2.ConcatPermute(b6, oddIdx).ReshapeToUint32s().StoreArray(&dst[6])
		b3.ConcatPermute(b7, evenIdx).ReshapeToUint32s().StoreArray(&dst[3])
		b3.ConcatPermute(b7, oddIdx).ReshapeToUint32s().StoreArray(&dst[7])
	}

	var zero archsimd.Uint32x16
	v0 := archsimd.BroadcastUint32x16(key[0])
	v1 := archsimd.BroadcastUint32x16(key[1])
	v2 := archsimd.BroadcastUint32x16(key[2])
	v3 := archsimd.BroadcastUint32x16(key[3])
	v4 := archsimd.BroadcastUint32x16(key[4])
	v5 := archsimd.BroadcastUint32x16(key[5])
	v6 := archsimd.BroadcastUint32x16(key[6])
	v7 := archsimd.BroadcastUint32x16(key[7])
	v15 := archsimd.BroadcastUint32x16(flags | FlagParent)
	v8 := archsimd.LoadUint32x16Array(&iv0Vec16)
	v9 := archsimd.LoadUint32x16Array(&iv1Vec16)
	v10 := archsimd.LoadUint32x16Array(&iv2Vec16)
	v11 := archsimd.LoadUint32x16Array(&iv3Vec16)
	v12 := zero
	v13 := zero
	v14 := archsimd.LoadUint32x16Array(&blockLenVec16)
	r16 := archsimd.LoadUint32x16Array(&rot16Vec16)
	r12 := archsimd.LoadUint32x16Array(&rot12Vec16)
	r8 := archsimd.LoadUint32x16Array(&rot8Vec16)
	r7 := archsimd.LoadUint32x16Array(&rot7Vec16)

	for r := range 7 {
		s := &msgSchedule[r]
		v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[s[0]&15], &mv[s[1]&15], r16, r12, r8, r7)
		v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[s[2]&15], &mv[s[3]&15], r16, r12, r8, r7)
		v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[s[4]&15], &mv[s[5]&15], r16, r12, r8, r7)
		v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[s[6]&15], &mv[s[7]&15], r16, r12, r8, r7)
		v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[s[8]&15], &mv[s[9]&15], r16, r12, r8, r7)
		v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[s[10]&15], &mv[s[11]&15], r16, r12, r8, r7)
		v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[s[12]&15], &mv[s[13]&15], r16, r12, r8, r7)
		v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[s[14]&15], &mv[s[15]&15], r16, r12, r8, r7)
	}

	storeTransposed8x16AVX512(
		out,
		v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11),
		v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15),
	)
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
	compressParents4OutAVX512((*[4][8]uint32)(lvl2[0:4]), (*[8][8]uint32)(lvl3[0:8]), key, flags)
	compressParents4OutAVX512((*[4][8]uint32)(lvl2[4:8]), (*[8][8]uint32)(lvl3[8:16]), key, flags)
	compressParents4OutAVX512(&lvl1, &lvl2, key, flags)
	compressParentPairOutAVX512(&lvl0, &lvl1, key, flags)
	return lvl0[0], lvl0[1]
}

func sum256FullBufferAVX512(b []byte) [32]byte {
	var sc avx512Scratch
	left, right := reduceFullBufferAVX512WithScratch(b, &IV, 0, 0, &sc)
	return sum256ParentAVX512(&left, &right)
}

func compressBufferFullAVX512(buf *[MaxSIMD * ChunkSize]byte, key *[8]uint32, counter uint64, flags uint32) Node {
	var sc avx512Scratch
	left, right := reduceFullBufferAVX512WithScratch(buf[:], key, counter, flags, &sc)
	return ParentNode(left, right, key, flags)
}

func compressFullBuffersRangeAVX512(cvs [][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	const bufsize = MaxSIMD * ChunkSize
	var sc avx512Scratch

	// Batch parent reductions across 4 consecutive 16 KiB buffers (64 KiB =
	// minBufsPerWorker): 4x16-way chunks -> 2x16-way parents (64->32) ->
	// 1x16-way parents (32->16) -> 2x4-way parents (16->8) -> 1x4-way parents (8->4).
	var lvl [64][8]uint32
	i := 0
	for i+4 <= len(cvs) {
		compressChunks16AVX512WithScratch((*[16][8]uint32)(lvl[0:16]), buf[(i+0)*bufsize:], key, counter+uint64(i+0)*MaxSIMD, flags, &sc)
		compressChunks16AVX512WithScratch((*[16][8]uint32)(lvl[16:32]), buf[(i+1)*bufsize:], key, counter+uint64(i+1)*MaxSIMD, flags, &sc)
		compressChunks16AVX512WithScratch((*[16][8]uint32)(lvl[32:48]), buf[(i+2)*bufsize:], key, counter+uint64(i+2)*MaxSIMD, flags, &sc)
		compressChunks16AVX512WithScratch((*[16][8]uint32)(lvl[48:64]), buf[(i+3)*bufsize:], key, counter+uint64(i+3)*MaxSIMD, flags, &sc)
		compressParents16AVX512WithScratch((*[16][8]uint32)(lvl[0:16]), (*[32][8]uint32)(lvl[0:32]), key, flags, &sc)
		compressParents16AVX512WithScratch((*[16][8]uint32)(lvl[16:32]), (*[32][8]uint32)(lvl[32:64]), key, flags, &sc)
		compressParents16AVX512WithScratch((*[16][8]uint32)(lvl[0:16]), (*[32][8]uint32)(lvl[0:32]), key, flags, &sc)
		compressParents4OutAVX512((*[4][8]uint32)(lvl[0:4]), (*[8][8]uint32)(lvl[0:8]), key, flags)
		compressParents4OutAVX512((*[4][8]uint32)(lvl[4:8]), (*[8][8]uint32)(lvl[8:16]), key, flags)
		compressParents4OutAVX512((*[4][8]uint32)(cvs[i:i+4]), (*[8][8]uint32)(lvl[0:8]), key, flags)
		i += 4
	}
	if i+2 <= len(cvs) {
		compressChunks16AVX512WithScratch((*[16][8]uint32)(lvl[0:16]), buf[(i+0)*bufsize:], key, counter+uint64(i+0)*MaxSIMD, flags, &sc)
		compressChunks16AVX512WithScratch((*[16][8]uint32)(lvl[16:32]), buf[(i+1)*bufsize:], key, counter+uint64(i+1)*MaxSIMD, flags, &sc)
		compressParents16AVX512WithScratch((*[16][8]uint32)(lvl[0:16]), (*[32][8]uint32)(lvl[0:32]), key, flags, &sc)
		compressParents4OutAVX512((*[4][8]uint32)(lvl[0:4]), (*[8][8]uint32)(lvl[0:8]), key, flags)
		compressParents4OutAVX512((*[4][8]uint32)(lvl[4:8]), (*[8][8]uint32)(lvl[8:16]), key, flags)
		compressParents4OutAVX512((*[4][8]uint32)(lvl[0:4]), (*[8][8]uint32)(lvl[0:8]), key, flags)
		compressParentPairOutAVX512((*[2][8]uint32)(cvs[i:i+2]), (*[4][8]uint32)(lvl[0:4]), key, flags)
		i += 2
	}
	for ; i < len(cvs); i++ {
		b := buf[i*bufsize : (i+1)*bufsize]
		left, right := reduceFullBufferAVX512WithScratch(b, key, counter+uint64(i)*MaxSIMD, flags, &sc)
		cvs[i] = compressParentCVAVX512(&left, &right, key, flags)
	}
}

func reduceSubtree16ParentsAVX512(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, rootFlags uint32) [8]uint32 {
	compressParents4OutAVX512((*[4][8]uint32)(lvl2[0:4]), (*[8][8]uint32)(lvl3[0:8]), &IV, 0)
	compressParents4OutAVX512((*[4][8]uint32)(lvl2[4:8]), (*[8][8]uint32)(lvl3[8:16]), &IV, 0)
	compressParents4OutAVX512(lvl1, lvl2, &IV, 0)
	compressParentPairOutAVX512(lvl0, lvl1, &IV, 0)
	return compressParentCVAVX512(&lvl0[0], &lvl0[1], &IV, rootFlags)
}

func compressSubtree16AVX512(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, counter uint64, rootFlags uint32) [8]uint32 {
	var sc avx512Scratch
	compressChunks16AVX512WithScratch(lvl3, buf, &IV, counter, 0, &sc)
	return reduceSubtree16ParentsAVX512(lvl0, lvl1, lvl2, lvl3, rootFlags)
}

func compressSubtree16CombinedAVX512(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, enc []byte, counter uint64, rootFlags uint32) [8]uint32 {
	var sc avx512Scratch
	compressChunks16CombinedAVX512WithScratch(lvl3, enc, &IV, counter, 0, &sc)
	return reduceSubtree16ParentsAVX512(lvl0, lvl1, lvl2, lvl3, rootFlags)
}

func compressChunksDispatchAVX512(cvs *[MaxSIMD][8]uint32, buf []byte, n int, key *[8]uint32, counter uint64, flags uint32) {
	if n >= 9 && len(buf) >= 16*ChunkSize {
		var sc avx512Scratch
		compressChunks16AVX512WithScratch(cvs, buf[:16*ChunkSize], key, counter, flags, &sc)
		return
	}
	i := 0
	for i+4 <= n {
		p := buf[i*ChunkSize:]
		compressChunkQuadAVX512((*[4][8]uint32)(cvs[i:i+4]), p[0:ChunkSize], p[ChunkSize:2*ChunkSize], p[2*ChunkSize:3*ChunkSize], p[3*ChunkSize:4*ChunkSize], key, counter+uint64(i), flags)
		i += 4
	}
	rem := n - i
	if rem == 0 {
		return
	}
	tail := buf[i*ChunkSize:]
	switch rem {
	case 1:
		cvs[i] = ChainingValue(compressChunk(tail[:ChunkSize], key, counter+uint64(i), flags))
	case 2:
		compressChunkPairAVX512((*[2][8]uint32)(cvs[i:i+2]), tail[:2*ChunkSize], key, counter+uint64(i), flags)
	case 3:
		compressChunkQuadAVX512((*[4][8]uint32)(cvs[i:i+4]), tail[0:ChunkSize], tail[ChunkSize:2*ChunkSize], tail[2*ChunkSize:3*ChunkSize], tail[2*ChunkSize:3*ChunkSize], key, counter+uint64(i), flags)
	}
}

func compressBlocks2AVX512(out *[2 * BlockSize]byte, n *Node, ctr uint64) {
	cv0 := dup128To256(archsimd.LoadUint32x4(n.CV[0:4]))
	cv1 := dup128To256(archsimd.LoadUint32x4(n.CV[4:8]))
	c := archsimd.LoadUint32x8Array(&ivPair8)
	var d archsimd.Uint32x8
	d = d.SetLo(makeRow3AVX(ctr, n.BlockLen, n.Flags)).SetHi(makeRow3AVX(ctr+1, n.BlockLen, n.Flags))
	m0 := dup128To256(archsimd.LoadUint32x4(n.Block[0:4]))
	m1 := dup128To256(archsimd.LoadUint32x4(n.Block[4:8]))
	m2 := dup128To256(archsimd.LoadUint32x4(n.Block[8:12]))
	m3 := dup128To256(archsimd.LoadUint32x4(n.Block[12:16]))

	a, b, c, d := roundsRowPairAVX512(cv0, cv1, c, d, m0, m1, m2, m3)
	a = a.Xor(c)
	b = b.Xor(d)
	c = c.Xor(cv0)
	d = d.Xor(cv1)

	a.GetLo().ReshapeToUint8s().Store(out[0:16])
	b.GetLo().ReshapeToUint8s().Store(out[16:32])
	c.GetLo().ReshapeToUint8s().Store(out[32:48])
	d.GetLo().ReshapeToUint8s().Store(out[48:64])
	a.GetHi().ReshapeToUint8s().Store(out[64:80])
	b.GetHi().ReshapeToUint8s().Store(out[80:96])
	c.GetHi().ReshapeToUint8s().Store(out[96:112])
	d.GetHi().ReshapeToUint8s().Store(out[112:128])
}

func compressBlocks4AVX512(out *[4 * BlockSize]byte, n *Node, ctr uint64) {
	cv0 := dup128To512(archsimd.LoadUint32x4(n.CV[0:4]))
	cv1 := dup128To512(archsimd.LoadUint32x4(n.CV[4:8]))
	c := archsimd.LoadUint32x16Array(&ivQuad16)
	var dLo, dHi archsimd.Uint32x8
	dLo = dLo.SetLo(makeRow3AVX(ctr, n.BlockLen, n.Flags)).SetHi(makeRow3AVX(ctr+1, n.BlockLen, n.Flags))
	dHi = dHi.SetLo(makeRow3AVX(ctr+2, n.BlockLen, n.Flags)).SetHi(makeRow3AVX(ctr+3, n.BlockLen, n.Flags))
	var d archsimd.Uint32x16
	d = d.SetLo(dLo).SetHi(dHi)
	m0 := dup128To512(archsimd.LoadUint32x4(n.Block[0:4]))
	m1 := dup128To512(archsimd.LoadUint32x4(n.Block[4:8]))
	m2 := dup128To512(archsimd.LoadUint32x4(n.Block[8:12]))
	m3 := dup128To512(archsimd.LoadUint32x4(n.Block[12:16]))

	a, b, c, d := roundsRow4AVX512(cv0, cv1, c, d, m0, m1, m2, m3)
	a = a.Xor(c)
	b = b.Xor(d)
	c = c.Xor(cv0)
	d = d.Xor(cv1)

	alo, ahi := a.GetLo(), a.GetHi()
	blo, bhi := b.GetLo(), b.GetHi()
	clo, chi := c.GetLo(), c.GetHi()
	dlo, dhi := d.GetLo(), d.GetHi()

	alo.GetLo().ReshapeToUint8s().Store(out[0:16])
	blo.GetLo().ReshapeToUint8s().Store(out[16:32])
	clo.GetLo().ReshapeToUint8s().Store(out[32:48])
	dlo.GetLo().ReshapeToUint8s().Store(out[48:64])
	alo.GetHi().ReshapeToUint8s().Store(out[64:80])
	blo.GetHi().ReshapeToUint8s().Store(out[80:96])
	clo.GetHi().ReshapeToUint8s().Store(out[96:112])
	dlo.GetHi().ReshapeToUint8s().Store(out[112:128])
	ahi.GetLo().ReshapeToUint8s().Store(out[128:144])
	bhi.GetLo().ReshapeToUint8s().Store(out[144:160])
	chi.GetLo().ReshapeToUint8s().Store(out[160:176])
	dhi.GetLo().ReshapeToUint8s().Store(out[176:192])
	ahi.GetHi().ReshapeToUint8s().Store(out[192:208])
	bhi.GetHi().ReshapeToUint8s().Store(out[208:224])
	chi.GetHi().ReshapeToUint8s().Store(out[224:240])
	dhi.GetHi().ReshapeToUint8s().Store(out[240:256])
}

func compressBlocks2TailAVX512(dst []byte, n *Node, ctr uint64) {
	cv0 := dup128To256(archsimd.LoadUint32x4(n.CV[0:4]))
	cv1 := dup128To256(archsimd.LoadUint32x4(n.CV[4:8]))
	c := archsimd.LoadUint32x8Array(&ivPair8)
	var d archsimd.Uint32x8
	d = d.SetLo(makeRow3AVX(ctr, n.BlockLen, n.Flags)).SetHi(makeRow3AVX(ctr+1, n.BlockLen, n.Flags))
	m0 := dup128To256(archsimd.LoadUint32x4(n.Block[0:4]))
	m1 := dup128To256(archsimd.LoadUint32x4(n.Block[4:8]))
	m2 := dup128To256(archsimd.LoadUint32x4(n.Block[8:12]))
	m3 := dup128To256(archsimd.LoadUint32x4(n.Block[12:16]))

	a, b, c, d := roundsRowPairAVX512(cv0, cv1, c, d, m0, m1, m2, m3)
	a = a.Xor(c)
	b = b.Xor(d)
	c = c.Xor(cv0)
	d = d.Xor(cv1)

	a.GetLo().ReshapeToUint8s().Store(dst[0:16])
	b.GetLo().ReshapeToUint8s().Store(dst[16:32])
	c.GetLo().ReshapeToUint8s().Store(dst[32:48])
	d.GetLo().ReshapeToUint8s().Store(dst[48:64])
	storePartialBlock128(dst[64:], a.GetHi(), b.GetHi(), c.GetHi(), d.GetHi())
}

func compressBlocksNAVX512(dst []byte, n *Node) {
	ctr := n.Counter
	if full := len(dst) &^ (MaxSIMD*BlockSize - 1); full > 0 {
		compressBlocksRunAVX512(dst[:full], &n.Block, &n.CV, ctr, n.BlockLen, n.Flags)
		dst = dst[full:]
		ctr += uint64(full / BlockSize)
	}
	if len(dst) == 0 {
		return
	}
	if len(dst) > 12*BlockSize {
		var tmp [MaxSIMD * BlockSize]byte
		compressBlocksRunAVX512(tmp[:], &n.Block, &n.CV, ctr, n.BlockLen, n.Flags)
		copy(dst, tmp[:])
		return
	}
	for len(dst) >= 4*BlockSize {
		compressBlocks4AVX512((*[4 * BlockSize]byte)(dst[:4*BlockSize]), n, ctr)
		dst = dst[4*BlockSize:]
		ctr += 4
	}
	if len(dst) == 0 {
		return
	}
	switch {
	case len(dst) <= BlockSize:
		if len(dst) == BlockSize {
			sum512NodeCtrIntoAVX512((*[BlockSize]byte)(dst), n, ctr)
		} else {
			var tmp [BlockSize]byte
			sum512NodeCtrIntoAVX512(&tmp, n, ctr)
			copy(dst, tmp[:])
		}
	case len(dst) <= 2*BlockSize:
		if len(dst) == 2*BlockSize {
			compressBlocks2AVX512((*[2 * BlockSize]byte)(dst), n, ctr)
		} else {
			compressBlocks2TailAVX512(dst, n, ctr)
		}
	default:
		var tmp [4 * BlockSize]byte
		compressBlocks4AVX512(&tmp, n, ctr)
		copy(dst, tmp[:])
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
	ctrHiWord := uint32(counter >> 32)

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
		v13 := archsimd.BroadcastUint32x16(ctrHiWord)
		v14 := archsimd.BroadcastUint32x16(blockLen)
		v15 := archsimd.BroadcastUint32x16(flags)
		r16 := archsimd.LoadUint32x16Array(&rot16Vec16)
		r12 := archsimd.LoadUint32x16Array(&rot12Vec16)
		r8 := archsimd.LoadUint32x16Array(&rot8Vec16)
		r7 := archsimd.LoadUint32x16Array(&rot7Vec16)

		for r := range 7 {
			s := &msgSchedule[r]
			v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[s[0]&15], &mv[s[1]&15], r16, r12, r8, r7)
			v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[s[2]&15], &mv[s[3]&15], r16, r12, r8, r7)
			v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[s[4]&15], &mv[s[5]&15], r16, r12, r8, r7)
			v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[s[6]&15], &mv[s[7]&15], r16, r12, r8, r7)
			v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[s[8]&15], &mv[s[9]&15], r16, r12, r8, r7)
			v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[s[10]&15], &mv[s[11]&15], r16, r12, r8, r7)
			v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[s[12]&15], &mv[s[13]&15], r16, r12, r8, r7)
			v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[s[14]&15], &mv[s[15]&15], r16, r12, r8, r7)
		}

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

		ctrLo = ctrLo.Add(archsimd.LoadUint32x16Array(&inc16Vec16))
	}
}
