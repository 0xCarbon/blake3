//go:build amd64 && goexperiment.simd

package core

import (
	"math"
	"simd/archsimd"
	"sync"
)

var (
	haveAVX    = archsimd.X86.AVX()
	haveAVX2   = archsimd.X86.AVX2()
	haveAVX512 = archsimd.X86.AVX512()
)

var (
	iv4   = [4]uint32{0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A}
	ivLo4 = [4]uint32{0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A}
	ivHi4 = [4]uint32{0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19}

	row3Block64Root    = [4]uint32{0, 0, BlockSize, FlagChunkStart | FlagChunkEnd | FlagRoot}
	row3BlockRootZero  = [4]uint32{0, 0, 0, FlagChunkStart | FlagChunkEnd | FlagRoot}
	row3ChunkStart     = [4]uint32{0, 0, BlockSize, FlagChunkStart}
	row3ChunkMid       = [4]uint32{0, 0, BlockSize, 0}
	row3ChunkEndRoot   = [4]uint32{0, 0, BlockSize, FlagChunkEnd | FlagRoot}
	row3ChunkEndZero   = [4]uint32{0, 0, 0, FlagChunkEnd | FlagRoot}
	row3ParentRoot     = [4]uint32{0, 0, BlockSize, FlagParent | FlagRoot}
	row3FlagStartVec   = [4]uint32{0, 0, 0, FlagChunkStart}
	row3FlagStartVec8  = [8]uint32{0, 0, 0, FlagChunkStart, 0, 0, 0, FlagChunkStart}
	row3FlagEndVec8    = [8]uint32{0, 0, 0, FlagChunkEnd, 0, 0, 0, FlagChunkEnd}
	row3FlagStartVec16 = [16]uint32{
		0, 0, 0, FlagChunkStart,
		0, 0, 0, FlagChunkStart,
		0, 0, 0, FlagChunkStart,
		0, 0, 0, FlagChunkStart,
	}
	row3FlagEndVec16 = [16]uint32{
		0, 0, 0, FlagChunkEnd,
		0, 0, 0, FlagChunkEnd,
		0, 0, 0, FlagChunkEnd,
		0, 0, 0, FlagChunkEnd,
	}

	iv0Vec8      = [8]uint32{0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667}
	iv1Vec8      = [8]uint32{0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85}
	iv2Vec8      = [8]uint32{0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372}
	iv3Vec8      = [8]uint32{0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A}
	blockLenVec8 = [8]uint32{BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize}

	iv0Vec16      = [16]uint32{0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667}
	iv1Vec16      = [16]uint32{0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85}
	iv2Vec16      = [16]uint32{0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372}
	iv3Vec16      = [16]uint32{0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A}
	blockLenVec16 = [16]uint32{BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize, BlockSize}

	seq8  = [8]uint32{0, 1, 2, 3, 4, 5, 6, 7}
	seq16 = [16]uint32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}

	rot16Mask16 = [16]int8{
		2, 3, 0, 1, 6, 7, 4, 5,
		10, 11, 8, 9, 14, 15, 12, 13,
	}
	rot8Mask16 = [16]int8{
		1, 2, 3, 0, 5, 6, 7, 4,
		9, 10, 11, 8, 13, 14, 15, 12,
	}
	rot16Mask32 = [32]int8{
		2, 3, 0, 1, 6, 7, 4, 5,
		10, 11, 8, 9, 14, 15, 12, 13,
		2, 3, 0, 1, 6, 7, 4, 5,
		10, 11, 8, 9, 14, 15, 12, 13,
	}
	rot8Mask32 = [32]int8{
		1, 2, 3, 0, 5, 6, 7, 4,
		9, 10, 11, 8, 13, 14, 15, 12,
		1, 2, 3, 0, 5, 6, 7, 4,
		9, 10, 11, 8, 13, 14, 15, 12,
	}

	// 128-bit lane shuffles for 512-bit transposes via VPERMI2Q.
	evenLanes64 = [8]uint64{0, 1, 4, 5, 8, 9, 12, 13}
	oddLanes64  = [8]uint64{2, 3, 6, 7, 10, 11, 14, 15}
	// Direct 8x16 chaining-value output shuffles (packs complete 8-word CVs
	// into the low and high 256-bit halves in a single VPERMI2Q stage).
	cvLoIdx64 = [8]uint64{0, 1, 8, 9, 4, 5, 12, 13}
	cvHiIdx64 = [8]uint64{2, 3, 10, 11, 6, 7, 14, 15}
)

// avx512Scratch provides stack-local scratch storage (1024 bytes) for
// 16-way AVX-512 ZMM kernels:
//   - mv[0..15]: transposed 16-way message words (1024 bytes)
type avx512Scratch struct {
	mv [16][16]uint32
}

// avx2Scratch provides 64-byte-aligned heap scratch storage (992 bytes, in
// Go's 1024-byte size class) for 8-way and dual-pair AVX2 kernels:
//   - r8:        rot8 VPSHUFB mask at offset 0x00 (zero-disp memory fold)
//   - d[0..3]:   explicit register-scheduled state row 3 (v12..v15), d[0..2] disp8
//   - ctr[0..1]: block-invariant counter low/high vectors (v12/v13 initial)
//   - mv[0..15]: transposed message words (or ping-pong dual-pair messages)
//   - cv[0..7]:  pre-broadcasted chaining value words for multi-block XOF runs
type avx2Scratch struct {
	r8  [32]int8
	d   [4][8]uint32
	ctr [2][8]uint32
	mv  [16][8]uint32
	cv  [8][8]uint32
}

var avx2ScratchPool = sync.Pool{
	New: func() any {
		return &avx2Scratch{r8: rot8Mask32}
	},
}

func compressNode(out *[16]uint32, cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) {
	if haveAVX512 {
		compressNodeAVX512(out, cv, block, counter, blockLen, flags)
	} else if haveAVX {
		compressNodeAVX(out, cv, block, counter, blockLen, flags)
	} else {
		compressNodeGeneric(out, cv, block, counter, blockLen, flags)
	}
}

func compressChainingValue(cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) [8]uint32 {
	if haveAVX512 {
		return compressCVAVX512(cv, block, counter, blockLen, flags)
	} else if haveAVX {
		return compressCVAVX(cv, block, counter, blockLen, flags)
	}
	return compressChainingValueGeneric(cv, block, counter, blockLen, flags)
}

func sum256BlockInto(out *[32]byte, b []byte) {
	if haveAVX512 {
		sum256BlockIntoAVX512(out, b)
		return
	}
	if haveAVX && len(b) == BlockSize {
		_ = b[63]
		m0 := archsimd.LoadUint8x16(b[0:16]).ReshapeToUint32s()
		m1 := archsimd.LoadUint8x16(b[16:32]).ReshapeToUint32s()
		m2 := archsimd.LoadUint8x16(b[32:48]).ReshapeToUint32s()
		m3 := archsimd.LoadUint8x16(b[48:64]).ReshapeToUint32s()
		a := archsimd.LoadUint32x4Array(&ivLo4)
		bv := archsimd.LoadUint32x4Array(&ivHi4)
		c := archsimd.LoadUint32x4Array(&iv4)
		d := archsimd.LoadUint32x4Array(&row3Block64Root)
		r16 := archsimd.LoadInt8x16Array(&rot16Mask16)
		r8 := archsimd.LoadInt8x16Array(&rot8Mask16)

		m0, m1, m2, m3 = initMsgRowAVX(m0, m1, m2, m3)

		a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
		a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
		a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
		a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
		a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
		a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
		a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
		a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)

		a.Xor(c).ReshapeToUint8s().Store(out[0:16])
		bv.Xor(d).ReshapeToUint8s().Store(out[16:32])
		return
	}
	sum256BlockIntoSlow(out, b)
}

//go:noinline
func sum256BlockIntoSlow(out *[32]byte, b []byte) {
	if haveAVX {
		*out = sum256ShortBlockAVX(b)
	} else {
		sum256BlockIntoGeneric(out, b)
	}
}

func sum256BlockCVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32) {
	if haveAVX512 {
		sum256BlockCVIntoAVX512(out, cv, b, flags)
		return
	}
	if haveAVX {
		sum256BlockCVIntoAVX(out, cv, b, flags)
		return
	}
	sum256BlockCVIntoGeneric(out, cv, b, flags)
}

func sum512BlockCVInto(out *[64]byte, cv *[8]uint32, b []byte, flags uint32) {
	if haveAVX512 {
		sum512BlockCVIntoAVX512(out, cv, b, flags)
		return
	}
	if haveAVX {
		sum512BlockCVIntoAVX(out, cv, b, flags)
		return
	}
	sum512BlockCVIntoGeneric(out, cv, b, flags)
}

func sum256BlockKeyBytesInto(out *[32]byte, key *[32]byte, b []byte, flags uint32) {
	if haveAVX512 {
		sum256BlockKeyBytesIntoAVX512(out, key, b, flags)
		return
	}
	if haveAVX {
		sum256BlockKeyBytesIntoAVX(out, key, b, flags)
		return
	}
	cv := BytesToCV(key[:])
	sum256BlockCVIntoGeneric(out, &cv, b, flags)
}

func sum512BlockKeyBytesInto(out *[64]byte, key *[32]byte, b []byte, flags uint32) {
	if haveAVX512 {
		sum512BlockKeyBytesIntoAVX512(out, key, b, flags)
		return
	}
	if haveAVX {
		sum512BlockKeyBytesIntoAVX(out, key, b, flags)
		return
	}
	cv := BytesToCV(key[:])
	sum512BlockCVIntoGeneric(out, &cv, b, flags)
}

func sum256ChunkCVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32) {
	if haveAVX512 {
		sum256ChunkCVIntoAVX512(out, cv, b, flags)
		return
	}
	if haveAVX {
		sum256ChunkCVIntoAVX(out, cv, b, flags)
		return
	}
	sum256ChunkCVIntoGeneric(out, cv, b, flags)
}

func sum256ChunkKeyBytesInto(out *[32]byte, key *[32]byte, b []byte, flags uint32) {
	if haveAVX512 {
		sum256ChunkKeyBytesIntoAVX512(out, key, b, flags)
		return
	}
	if haveAVX {
		sum256ChunkKeyBytesIntoAVX(out, key, b, flags)
		return
	}
	cv := BytesToCV(key[:])
	sum256ChunkCVIntoGeneric(out, &cv, b, flags)
}

func compressCVBlock(cv *[8]uint32, b []byte, flags uint32) [8]uint32 {
	if haveAVX512 {
		return compressCVBlockAVX512(cv, b, flags)
	}
	if haveAVX {
		return compressCVBlockAVX(cv, b, flags)
	}
	return compressCVBlockGeneric(cv, b, flags)
}

func sum256ChunkInto(out *[32]byte, b []byte) {
	if haveAVX512 {
		sum256ChunkIntoAVX512(out, b)
		return
	}
	if haveAVX && len(b) > BlockSize {
		a := archsimd.LoadUint32x4Array(&ivLo4)
		bv := archsimd.LoadUint32x4Array(&ivHi4)
		r16 := archsimd.LoadInt8x16Array(&rot16Mask16)
		r8 := archsimd.LoadInt8x16Array(&rot8Mask16)
		first := true

		for len(b) >= BlockSize {
			_ = b[63]
			last := len(b) == BlockSize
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
			m0 := archsimd.LoadUint8x16(b[0:16]).ReshapeToUint32s()
			m1 := archsimd.LoadUint8x16(b[16:32]).ReshapeToUint32s()
			m2 := archsimd.LoadUint8x16(b[32:48]).ReshapeToUint32s()
			m3 := archsimd.LoadUint8x16(b[48:64]).ReshapeToUint32s()
			m0, m1, m2, m3 = initMsgRowAVX(m0, m1, m2, m3)

			a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
			a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
			m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
			a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
			a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
			m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
			a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
			a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
			m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
			a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
			a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
			m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
			a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
			a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
			m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
			a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
			a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)
			m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
			a, bv, c, d = gRowColAVX(a, bv, c, d, m0, m1, r16, r8)
			a, bv, c, d = gRowDiagAVX(a, bv, c, d, m2, m3, r16, r8)

			a = a.Xor(c)
			bv = bv.Xor(d)
			if last {
				a.ReshapeToUint8s().Store(out[0:16])
				bv.ReshapeToUint8s().Store(out[16:32])
				return
			}
			b = b[BlockSize:]
		}
		sum256ChunkShortTailIntoAVX(out, a, bv, b)
		return
	}
	sum256ChunkIntoSlow(out, b)
}

//go:noinline
func sum256ChunkIntoSlow(out *[32]byte, b []byte) {
	if haveAVX {
		sum256BlockInto(out, b)
	} else {
		sum256ChunkIntoGeneric(out, b)
	}
}

func sum256Parent(left, right *[8]uint32) [32]byte {
	if haveAVX512 {
		return sum256ParentAVX512(left, right)
	} else if haveAVX {
		return sum256ParentAVX(left, right)
	}
	return sum256ParentGeneric(left, right)
}

func sum256Node(n *Node) [32]byte {
	if haveAVX512 {
		return sum256NodeAVX512(n)
	} else if haveAVX {
		return sum256NodeAVX(n)
	}
	return sum256NodeGeneric(n)
}

func sum512BlockInto(out *[64]byte, b []byte) {
	if haveAVX512 {
		sum512BlockIntoAVX512(out, b)
		return
	} else if haveAVX {
		sum512BlockIntoAVX(out, b)
		return
	}
	sum512BlockIntoGeneric(out, b)
}

func sum512NodeInto(out *[64]byte, n *Node) {
	if haveAVX512 {
		sum512NodeIntoAVX512(out, n)
		return
	} else if haveAVX {
		sum512NodeIntoAVX(out, n)
		return
	}
	sum512NodeIntoGeneric(out, n)
}

func sum256Slice(b []byte) [32]byte {
	if len(b) <= ChunkSize {
		var out [32]byte
		sum256ChunkInto(&out, b)
		return out
	}
	if len(b) == MaxSIMD*ChunkSize {
		if haveAVX512 {
			return sum256FullBufferAVX512(b)
		}
		if haveAVX2 {
			return sum256FullBufferAVX2(b)
		}
	}
	return sum256SliceDefault(b)
}

func compressFullBuffersRange(cvs [][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	if haveAVX512 {
		compressFullBuffersRangeAVX512(cvs, buf, key, counter, flags)
		return
	}
	if haveAVX2 {
		compressFullBuffersRangeAVX2(cvs, buf, key, counter, flags)
		return
	}
	compressFullBuffersRangeDefault(cvs, buf, key, counter, flags)
}

func compressBufferFull(buf *[MaxSIMD * ChunkSize]byte, key *[8]uint32, counter uint64, flags uint32) Node {
	if haveAVX512 {
		return compressBufferFullAVX512(buf, key, counter, flags)
	}
	if haveAVX2 {
		return compressBufferFullAVX2(buf, key, counter, flags)
	}
	return compressBufferFullDefault(buf, key, counter, flags)
}

func compressSubtree16(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, counter uint64, rootFlags uint32) [8]uint32 {
	if haveAVX512 {
		return compressSubtree16AVX512(lvl0, lvl1, lvl2, lvl3, buf, counter, rootFlags)
	}
	if haveAVX2 {
		return compressSubtree16AVX2(lvl0, lvl1, lvl2, lvl3, buf, counter, rootFlags)
	}
	return compressSubtree16Default(lvl0, lvl1, lvl2, lvl3, buf, counter, rootFlags)
}

func compressSubtree16Combined(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, enc []byte, counter uint64, rootFlags uint32) [8]uint32 {
	if haveAVX512 {
		return compressSubtree16CombinedAVX512(lvl0, lvl1, lvl2, lvl3, enc, counter, rootFlags)
	}
	if haveAVX2 {
		return compressSubtree16CombinedAVX2(lvl0, lvl1, lvl2, lvl3, enc, counter, rootFlags)
	}
	return compressSubtree16CombinedDefault(lvl0, lvl1, lvl2, lvl3, enc, counter, rootFlags)
}

func compressChunkBlocks(cv *[8]uint32, blocks []byte, counter uint64, flags uint32) {
	if haveAVX512 {
		compressChunkBlocksAVX512(cv, blocks, counter, flags)
	} else if haveAVX {
		compressChunkBlocksAVX(cv, blocks, counter, flags)
	} else {
		compressChunkBlocksGeneric(cv, blocks, counter, flags)
	}
}

func compressChunks(cvs *[MaxSIMD][8]uint32, buf []byte, n int, key *[8]uint32, counter uint64, flags uint32) {
	switch {
	case haveAVX512:
		compressChunksDispatchAVX512(cvs, buf, n, key, counter, flags)
	case haveAVX2:
		compressChunksDispatchAVX2(cvs, buf, n, key, counter, flags)
	default:
		compressChunksGeneric(cvs, buf, n, key, counter, flags)
	}
}

func compressParents(cvs *[MaxSIMD][8]uint32, n int, key *[8]uint32, flags uint32) {
	switch {
	case haveAVX512 && n == 1:
		cvs[0] = compressParentCVAVX512(&cvs[0], &cvs[1], key, flags)
	case haveAVX512 && n == 2:
		compressParentPairOutAVX512((*[2][8]uint32)(cvs[0:2]), (*[4][8]uint32)(cvs[0:4]), key, flags)
	case haveAVX512 && n <= 4:
		compressParents4OutAVX512((*[4][8]uint32)(cvs[0:4]), (*[8][8]uint32)(cvs[0:8]), key, flags)
	case haveAVX512:
		compressParents4OutAVX512((*[4][8]uint32)(cvs[0:4]), (*[8][8]uint32)(cvs[0:8]), key, flags)
		compressParents4OutAVX512((*[4][8]uint32)(cvs[4:8]), (*[8][8]uint32)(cvs[8:16]), key, flags)
	case haveAVX2 && n == 1:
		cvs[0] = compressParentCVAVX(&cvs[0], &cvs[1], key, flags)
	case haveAVX2 && n == 2:
		compressParentPairAVX2(cvs, key, flags)
	case haveAVX2 && n <= 4:
		compressParentPair4AVX2((*[2][8]uint32)(cvs[0:2]), (*[4][8]uint32)(cvs[0:4]), key, flags)
		compressParentPair4AVX2((*[2][8]uint32)(cvs[2:4]), (*[4][8]uint32)(cvs[4:8]), key, flags)
	case haveAVX2:
		compressParents8AVX2(cvs, key, flags)
	case haveAVX:
		for i := range cvs[:n] {
			cvs[i] = compressParentCVAVX(&cvs[i*2], &cvs[i*2+1], key, flags)
		}
	default:
		compressParentsGeneric(cvs, n, key, flags)
	}
}

func compressBlocks(out *[MaxSIMD * BlockSize]byte, n Node) {
	switch {
	case haveAVX512:
		compressBlocks16AVX512(out, &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags)
	case haveAVX2:
		compressBlocks16AVX2(out, &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags)
	case haveAVX:
		compressBlocksRunAVX(out[:], &n)
	default:
		compressBlocksGeneric(out, n)
	}
}

func compressBlocksRun(dst []byte, n *Node) {
	switch {
	case haveAVX512:
		compressBlocksRunAVX512(dst, &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags)
	case haveAVX2:
		compressBlocksRunAVX2(dst, &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags)
	case haveAVX:
		compressBlocksRunAVX(dst, n)
	default:
		compressBlocksRunGeneric(dst, n)
	}
}

func compressBlocksN(dst []byte, n *Node) {
	switch {
	case haveAVX512:
		compressBlocksNAVX512(dst, n)
	case haveAVX2:
		compressBlocksNAVX2(dst, n)
	case haveAVX:
		compressBlocksNAVX(dst, n)
	default:
		compressBlocksNGeneric(dst, n)
	}
}

// -----------------------------------------------------------------------------
// 128-bit AVX row-wise kernels (single node, Sum256Block, Sum256Chunk, single chunk blocks)
// -----------------------------------------------------------------------------

func gRowStepAVX(a, b, c, d, mx, my archsimd.Uint32x4, r16, r8 archsimd.Int8x16) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	a = a.Add(mx).Add(b)
	d = d.Xor(a).ReshapeToUint8s().PermuteOrZero(r16).ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c)
	b = b.ShiftAllRight(12).Or(b.ShiftAllLeft(20))
	a = a.Add(my).Add(b)
	d = d.Xor(a).ReshapeToUint8s().PermuteOrZero(r8).ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c)
	b = b.ShiftAllRight(7).Or(b.ShiftAllLeft(25))
	return a, b, c, d
}

func initMsgRowAVX(m0, m1, m2, m3 archsimd.Uint32x4) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	t0 := m0.ConcatPermuteScalars(0, 2, 4, 6, m1)
	t1 := m0.ConcatPermuteScalars(1, 3, 5, 7, m1)
	t2 := m2.ConcatPermuteScalars(0, 2, 4, 6, m3).PermuteScalars(3, 0, 1, 2)
	t3 := m2.ConcatPermuteScalars(1, 3, 5, 7, m3).PermuteScalars(3, 0, 1, 2)
	return t0, t1, t2, t3
}

func permuteMsgRowAVX(m0, m1, m2, m3 archsimd.Uint32x4) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	t0 := m0.ConcatPermuteScalars(2, 1, 5, 7, m1).PermuteScalars(1, 2, 3, 0)
	t1 := m0.ConcatPermuteScalars(3, 3, 6, 6, m2).ConcatPermuteScalars(0, 2, 4, 6, m0.ConcatPermuteScalars(0, 0, 7, 7, m3))
	t2 := m3.ConcatPermuteScalars(0, 0, 4, 4, m1).ConcatPermuteScalars(0, 2, 4, 6, m2.ConcatPermuteScalars(3, 3, 5, 5, m3))
	t3 := m2.ConcatPermuteScalars(1, 1, 6, 6, m3).ConcatPermuteScalars(0, 2, 4, 6, m1.ConcatPermuteScalars(2, 2, 4, 4, m2))
	return t0, t1, t2, t3
}

func gRowColAVX(a, b, c, d, mx, my archsimd.Uint32x4, r16, r8 archsimd.Int8x16) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	a, b, c, d = gRowStepAVX(a, b, c, d, mx, my, r16, r8)
	return a.PermuteScalars(3, 0, 1, 2), b, c.PermuteScalars(1, 2, 3, 0), d.PermuteScalars(2, 3, 0, 1)
}

func gRowDiagAVX(a, b, c, d, mx, my archsimd.Uint32x4, r16, r8 archsimd.Int8x16) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	a, b, c, d = gRowStepAVX(a, b, c, d, mx, my, r16, r8)
	return a.PermuteScalars(1, 2, 3, 0), b, c.PermuteScalars(3, 0, 1, 2), d.PermuteScalars(2, 3, 0, 1)
}

func roundsRowAVX(a, b, c, d, m0, m1, m2, m3 archsimd.Uint32x4) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	r16 := archsimd.LoadInt8x16Array(&rot16Mask16)
	r8 := archsimd.LoadInt8x16Array(&rot8Mask16)

	// Unrolled 7 rounds: avoids loop back-edge XMM phi copies (which Go lowers
	// to legacy non-VEX MOVUPS) and keeps all state and masks register-resident.
	m0, m1, m2, m3 = initMsgRowAVX(m0, m1, m2, m3)

	a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
	a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
	a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
	a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
	a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
	a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
	a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
	m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
	a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
	a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)

	return a, b, c, d
}

//go:noinline
func sum256ShortBlockAVX(b []byte) (out [32]byte) {
	var pad [BlockSize]byte
	copy(pad[:], b)
	m0 := archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	a := archsimd.LoadUint32x4Array(&ivLo4)
	bv := archsimd.LoadUint32x4Array(&ivHi4)
	c := archsimd.LoadUint32x4Array(&iv4)
	d := archsimd.LoadUint32x4Array(&row3BlockRootZero).SetElem(2, uint32(len(b)))
	a, bv, c, d = roundsRowAVX(a, bv, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	bv.Xor(d).ReshapeToUint8s().Store(out[16:32])
	return out
}

//go:noinline
func sum256ChunkShortTailIntoAVX(out *[32]byte, a, bv archsimd.Uint32x4, b []byte) {
	var pad [BlockSize]byte
	copy(pad[:], b)
	m0 := archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	c := archsimd.LoadUint32x4Array(&iv4)
	d := archsimd.LoadUint32x4Array(&row3ChunkEndZero).SetElem(2, uint32(len(b)))
	a, bv, c, d = roundsRowAVX(a, bv, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	bv.Xor(d).ReshapeToUint8s().Store(out[16:32])
}

func sum256BlockVecsIntoAVX(out *[32]byte, a, bv archsimd.Uint32x4, b []byte, flags uint32) {
	if len(b) != BlockSize {
		sum256ShortBlockVecsIntoAVX(out, a, bv, b, flags)
		return
	}
	_ = b[63]
	c := archsimd.LoadUint32x4Array(&iv4)
	d := archsimd.LoadUint32x4Array(&row3Block64Root).SetElem(3, flags|FlagChunkStart|FlagChunkEnd|FlagRoot)
	m0 := archsimd.LoadUint8x16(b[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(b[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(b[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(b[48:64]).ReshapeToUint32s()
	a, bv, c, d = roundsRowAVX(a, bv, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	bv.Xor(d).ReshapeToUint8s().Store(out[16:32])
}

//go:noinline
func sum256ShortBlockVecsIntoAVX(out *[32]byte, a, bv archsimd.Uint32x4, b []byte, flags uint32) {
	var pad [BlockSize]byte
	copy(pad[:], b)
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(0, uint32(len(b)), flags|FlagChunkStart|FlagChunkEnd|FlagRoot)
	m0 := archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	a, bv, c, d = roundsRowAVX(a, bv, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	bv.Xor(d).ReshapeToUint8s().Store(out[16:32])
}

func sum256BlockCVIntoAVX(out *[32]byte, cv *[8]uint32, b []byte, flags uint32) {
	a := archsimd.LoadUint32x4(cv[0:4])
	bv := archsimd.LoadUint32x4(cv[4:8])
	sum256BlockVecsIntoAVX(out, a, bv, b, flags)
}

func sum256BlockKeyBytesIntoAVX(out *[32]byte, key *[32]byte, b []byte, flags uint32) {
	a := archsimd.LoadUint8x16(key[0:16]).ReshapeToUint32s()
	bv := archsimd.LoadUint8x16(key[16:32]).ReshapeToUint32s()
	sum256BlockVecsIntoAVX(out, a, bv, b, flags)
}

func sum512BlockVecsIntoAVX(out *[64]byte, cv0, cv1 archsimd.Uint32x4, b []byte, flags uint32) {
	var m0, m1, m2, m3 archsimd.Uint32x4
	if len(b) == BlockSize {
		_ = b[63]
		m0 = archsimd.LoadUint8x16(b[0:16]).ReshapeToUint32s()
		m1 = archsimd.LoadUint8x16(b[16:32]).ReshapeToUint32s()
		m2 = archsimd.LoadUint8x16(b[32:48]).ReshapeToUint32s()
		m3 = archsimd.LoadUint8x16(b[48:64]).ReshapeToUint32s()
	} else {
		var pad [BlockSize]byte
		copy(pad[:], b)
		m0 = archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
		m1 = archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
		m2 = archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
		m3 = archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	}
	d := makeRow3AVX(0, uint32(len(b)), flags|FlagChunkStart|FlagChunkEnd|FlagRoot)
	a, bv, c, d := roundsRowAVX(cv0, cv1, archsimd.LoadUint32x4Array(&iv4), d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	bv.Xor(d).ReshapeToUint8s().Store(out[16:32])
	c.Xor(cv0).ReshapeToUint8s().Store(out[32:48])
	d.Xor(cv1).ReshapeToUint8s().Store(out[48:64])
}

func sum512BlockCVIntoAVX(out *[64]byte, cv *[8]uint32, b []byte, flags uint32) {
	cv0 := archsimd.LoadUint32x4(cv[0:4])
	cv1 := archsimd.LoadUint32x4(cv[4:8])
	sum512BlockVecsIntoAVX(out, cv0, cv1, b, flags)
}

func sum512BlockKeyBytesIntoAVX(out *[64]byte, key *[32]byte, b []byte, flags uint32) {
	cv0 := archsimd.LoadUint8x16(key[0:16]).ReshapeToUint32s()
	cv1 := archsimd.LoadUint8x16(key[16:32]).ReshapeToUint32s()
	sum512BlockVecsIntoAVX(out, cv0, cv1, b, flags)
}

func sum256ChunkVecsIntoAVX(out *[32]byte, a, bv archsimd.Uint32x4, b []byte, flags uint32) {
	if len(b) <= BlockSize {
		sum256BlockVecsIntoAVX(out, a, bv, b, flags)
		return
	}
	dStart := makeRow3AVX(0, BlockSize, flags|FlagChunkStart)
	dMid := makeRow3AVX(0, BlockSize, flags)
	dEnd := makeRow3AVX(0, BlockSize, flags|FlagChunkEnd|FlagRoot)
	first := true

	for len(b) >= BlockSize {
		_ = b[63]
		last := len(b) == BlockSize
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
		m0 := archsimd.LoadUint8x16(b[0:16]).ReshapeToUint32s()
		m1 := archsimd.LoadUint8x16(b[16:32]).ReshapeToUint32s()
		m2 := archsimd.LoadUint8x16(b[32:48]).ReshapeToUint32s()
		m3 := archsimd.LoadUint8x16(b[48:64]).ReshapeToUint32s()
		a, bv, c, d = roundsRowAVX(a, bv, c, d, m0, m1, m2, m3)
		a = a.Xor(c)
		bv = bv.Xor(d)
		if last {
			a.ReshapeToUint8s().Store(out[0:16])
			bv.ReshapeToUint8s().Store(out[16:32])
			return
		}
		b = b[BlockSize:]
	}
	sum256ChunkShortTailCVIntoAVX(out, a, bv, b, flags)
}

func sum256ChunkCVIntoAVX(out *[32]byte, cv *[8]uint32, b []byte, flags uint32) {
	a := archsimd.LoadUint32x4(cv[0:4])
	bv := archsimd.LoadUint32x4(cv[4:8])
	sum256ChunkVecsIntoAVX(out, a, bv, b, flags)
}

func sum256ChunkKeyBytesIntoAVX(out *[32]byte, key *[32]byte, b []byte, flags uint32) {
	a := archsimd.LoadUint8x16(key[0:16]).ReshapeToUint32s()
	bv := archsimd.LoadUint8x16(key[16:32]).ReshapeToUint32s()
	sum256ChunkVecsIntoAVX(out, a, bv, b, flags)
}

//go:noinline
func sum256ChunkShortTailCVIntoAVX(out *[32]byte, a, bv archsimd.Uint32x4, b []byte, flags uint32) {
	var pad [BlockSize]byte
	copy(pad[:], b)
	m0 := archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(0, uint32(len(b)), flags|FlagChunkEnd|FlagRoot)
	a, bv, c, d = roundsRowAVX(a, bv, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	bv.Xor(d).ReshapeToUint8s().Store(out[16:32])
}

func compressCVBlockAVX(cv *[8]uint32, b []byte, flags uint32) (out [8]uint32) {
	if len(b) != BlockSize {
		return compressShortCVBlockAVX(cv, b, flags)
	}
	_ = b[63]
	a := archsimd.LoadUint32x4(cv[0:4])
	bv := archsimd.LoadUint32x4(cv[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(0, BlockSize, flags)
	m0 := archsimd.LoadUint8x16(b[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(b[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(b[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(b[48:64]).ReshapeToUint32s()
	a, bv, c, d = roundsRowAVX(a, bv, c, d, m0, m1, m2, m3)
	a.Xor(c).Store(out[0:4])
	bv.Xor(d).Store(out[4:8])
	return out
}

//go:noinline
func compressShortCVBlockAVX(cv *[8]uint32, b []byte, flags uint32) (out [8]uint32) {
	var pad [BlockSize]byte
	copy(pad[:], b)
	a := archsimd.LoadUint32x4(cv[0:4])
	bv := archsimd.LoadUint32x4(cv[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(0, uint32(len(b)), flags)
	m0 := archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
	m1 := archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
	m2 := archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
	m3 := archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
	a, bv, c, d = roundsRowAVX(a, bv, c, d, m0, m1, m2, m3)
	a.Xor(c).Store(out[0:4])
	bv.Xor(d).Store(out[4:8])
	return out
}

func compressBlocksRunAVX(dst []byte, n *Node) {
	ctr := n.Counter
	for i := 0; i < len(dst); i += BlockSize {
		sum512NodeCtrIntoAVX((*[BlockSize]byte)(dst[i:i+BlockSize]), n, ctr)
		ctr++
	}
}

func compressBlocksNAVX(dst []byte, n *Node) {
	ctr := n.Counter
	for len(dst) >= BlockSize {
		sum512NodeCtrIntoAVX((*[BlockSize]byte)(dst[:BlockSize]), n, ctr)
		dst = dst[BlockSize:]
		ctr++
	}
	if len(dst) > 0 {
		var tmp [BlockSize]byte
		sum512NodeCtrIntoAVX(&tmp, n, ctr)
		copy(dst, tmp[:])
	}
}

func makeRow3AVX(counter uint64, blockLen, flags uint32) archsimd.Uint32x4 {
	var d archsimd.Uint32x4
	d = d.SetElem(0, uint32(counter))
	d = d.SetElem(1, uint32(counter>>32))
	d = d.SetElem(2, blockLen)
	return d.SetElem(3, flags)
}

func compressNodeAVX(out *[16]uint32, cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) {
	a := archsimd.LoadUint32x4(cv[0:4])
	b := archsimd.LoadUint32x4(cv[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(counter, blockLen, flags)

	m0 := archsimd.LoadUint32x4(block[0:4])
	m1 := archsimd.LoadUint32x4(block[4:8])
	m2 := archsimd.LoadUint32x4(block[8:12])
	m3 := archsimd.LoadUint32x4(block[12:16])

	a, b, c, d = roundsRowAVX(a, b, c, d, m0, m1, m2, m3)
	// Load cv before writing out so cv aliasing out[0:8] is safe.
	hi0 := c.Xor(archsimd.LoadUint32x4(cv[0:4]))
	hi1 := d.Xor(archsimd.LoadUint32x4(cv[4:8]))
	a.Xor(c).Store(out[0:4])
	b.Xor(d).Store(out[4:8])
	hi0.Store(out[8:12])
	hi1.Store(out[12:16])
}

func compressCVAVX(cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) (out [8]uint32) {
	a := archsimd.LoadUint32x4(cv[0:4])
	b := archsimd.LoadUint32x4(cv[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(counter, blockLen, flags)

	m0 := archsimd.LoadUint32x4(block[0:4])
	m1 := archsimd.LoadUint32x4(block[4:8])
	m2 := archsimd.LoadUint32x4(block[8:12])
	m3 := archsimd.LoadUint32x4(block[12:16])

	a, b, c, d = roundsRowAVX(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).Store(out[0:4])
	b.Xor(d).Store(out[4:8])
	return out
}

func compressParentCVAVX(left, right, key *[8]uint32, flags uint32) (out [8]uint32) {
	a := archsimd.LoadUint32x4(key[0:4])
	b := archsimd.LoadUint32x4(key[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(0, BlockSize, flags|FlagParent)
	m0 := archsimd.LoadUint32x4(left[0:4])
	m1 := archsimd.LoadUint32x4(left[4:8])
	m2 := archsimd.LoadUint32x4(right[0:4])
	m3 := archsimd.LoadUint32x4(right[4:8])
	a, b, c, d = roundsRowAVX(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).Store(out[0:4])
	b.Xor(d).Store(out[4:8])
	return out
}

func sum256ParentAVX(left, right *[8]uint32) (out [32]byte) {
	a := archsimd.LoadUint32x4Array(&ivLo4)
	b := archsimd.LoadUint32x4Array(&ivHi4)
	c := archsimd.LoadUint32x4Array(&iv4)
	d := archsimd.LoadUint32x4Array(&row3ParentRoot)
	m0 := archsimd.LoadUint32x4(left[0:4])
	m1 := archsimd.LoadUint32x4(left[4:8])
	m2 := archsimd.LoadUint32x4(right[0:4])
	m3 := archsimd.LoadUint32x4(right[4:8])
	a, b, c, d = roundsRowAVX(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
	return out
}

func sum256NodeAVX(n *Node) (out [32]byte) {
	a := archsimd.LoadUint32x4(n.CV[0:4])
	b := archsimd.LoadUint32x4(n.CV[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(n.Counter, n.BlockLen, n.Flags)
	m0 := archsimd.LoadUint32x4(n.Block[0:4])
	m1 := archsimd.LoadUint32x4(n.Block[4:8])
	m2 := archsimd.LoadUint32x4(n.Block[8:12])
	m3 := archsimd.LoadUint32x4(n.Block[12:16])
	a, b, c, d = roundsRowAVX(a, b, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
	return out
}

func sum512BlockIntoAVX(out *[64]byte, b []byte) {
	var m0, m1, m2, m3, d archsimd.Uint32x4
	if len(b) == BlockSize {
		_ = b[63]
		m0 = archsimd.LoadUint8x16(b[0:16]).ReshapeToUint32s()
		m1 = archsimd.LoadUint8x16(b[16:32]).ReshapeToUint32s()
		m2 = archsimd.LoadUint8x16(b[32:48]).ReshapeToUint32s()
		m3 = archsimd.LoadUint8x16(b[48:64]).ReshapeToUint32s()
		d = archsimd.LoadUint32x4Array(&row3Block64Root)
	} else {
		var pad [BlockSize]byte
		copy(pad[:], b)
		m0 = archsimd.LoadUint8x16(pad[0:16]).ReshapeToUint32s()
		m1 = archsimd.LoadUint8x16(pad[16:32]).ReshapeToUint32s()
		m2 = archsimd.LoadUint8x16(pad[32:48]).ReshapeToUint32s()
		m3 = archsimd.LoadUint8x16(pad[48:64]).ReshapeToUint32s()
		d = archsimd.LoadUint32x4Array(&row3BlockRootZero).SetElem(2, uint32(len(b)))
	}
	ivLo := archsimd.LoadUint32x4Array(&ivLo4)
	ivHi := archsimd.LoadUint32x4Array(&ivHi4)
	a, bv, c, d := roundsRowAVX(ivLo, ivHi, archsimd.LoadUint32x4Array(&iv4), d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	bv.Xor(d).ReshapeToUint8s().Store(out[16:32])
	c.Xor(ivLo).ReshapeToUint8s().Store(out[32:48])
	d.Xor(ivHi).ReshapeToUint8s().Store(out[48:64])
}

func sum512NodeIntoAVX(out *[64]byte, n *Node) {
	sum512NodeCtrIntoAVX(out, n, n.Counter)
}

func sum512NodeCtrIntoAVX(out *[64]byte, n *Node, ctr uint64) {
	cv0 := archsimd.LoadUint32x4(n.CV[0:4])
	cv1 := archsimd.LoadUint32x4(n.CV[4:8])
	c := archsimd.LoadUint32x4Array(&iv4)
	d := makeRow3AVX(ctr, n.BlockLen, n.Flags)
	m0 := archsimd.LoadUint32x4(n.Block[0:4])
	m1 := archsimd.LoadUint32x4(n.Block[4:8])
	m2 := archsimd.LoadUint32x4(n.Block[8:12])
	m3 := archsimd.LoadUint32x4(n.Block[12:16])
	a, b, c, d := roundsRowAVX(cv0, cv1, c, d, m0, m1, m2, m3)
	a.Xor(c).ReshapeToUint8s().Store(out[0:16])
	b.Xor(d).ReshapeToUint8s().Store(out[16:32])
	c.Xor(cv0).ReshapeToUint8s().Store(out[32:48])
	d.Xor(cv1).ReshapeToUint8s().Store(out[48:64])
}

func compressChunkBlocksAVX(cv *[8]uint32, blocks []byte, counter uint64, flags uint32) {
	a := archsimd.LoadUint32x4(cv[0:4])
	b := archsimd.LoadUint32x4(cv[4:8])
	ivVec := archsimd.LoadUint32x4Array(&iv4)
	r16 := archsimd.LoadInt8x16Array(&rot16Mask16)
	r8 := archsimd.LoadInt8x16Array(&rot8Mask16)
	dMid := makeRow3AVX(counter, BlockSize, flags&^FlagChunkStart)
	d := dMid.Or(archsimd.LoadUint32x4Array(&row3FlagStartVec))

	for ; len(blocks) >= BlockSize; blocks = blocks[BlockSize:] {
		_ = blocks[63]
		m0 := archsimd.LoadUint8x16(blocks[0:16]).ReshapeToUint32s()
		m1 := archsimd.LoadUint8x16(blocks[16:32]).ReshapeToUint32s()
		m2 := archsimd.LoadUint8x16(blocks[32:48]).ReshapeToUint32s()
		m3 := archsimd.LoadUint8x16(blocks[48:64]).ReshapeToUint32s()
		c := ivVec

		m0, m1, m2, m3 = initMsgRowAVX(m0, m1, m2, m3)

		a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowAVX(m0, m1, m2, m3)
		a, b, c, d = gRowColAVX(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagAVX(a, b, c, d, m2, m3, r16, r8)

		a = a.Xor(c)
		b = b.Xor(d)
		d = dMid
	}
	a.Store(cv[0:4])
	b.Store(cv[4:8])
}

// -----------------------------------------------------------------------------
// 256-bit AVX2 row-wise pair & dual-pair kernels (2 or 4 chunks, 2 parents)
// -----------------------------------------------------------------------------

func loadPair256(lo, hi []byte) archsimd.Uint32x8 {
	var v archsimd.Uint32x8
	v = v.SetLo(archsimd.LoadUint8x16(lo).ReshapeToUint32s())
	return v.SetHi(archsimd.LoadUint8x16(hi).ReshapeToUint32s())
}

func dup128To256(x archsimd.Uint32x4) archsimd.Uint32x8 {
	var v archsimd.Uint32x8
	v = v.SetLo(x)
	return v.SetHi(x)
}

func gRowStepPairAVX2(a, b, c, d, mx, my archsimd.Uint32x8, r16, r8 archsimd.Int8x32) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	a = a.Add(mx).Add(b)
	d = d.Xor(a).ReshapeToUint8s().PermuteOrZeroGrouped(r16).ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c)
	b = b.ShiftAllRight(12).Or(b.ShiftAllLeft(20))
	a = a.Add(my).Add(b)
	d = d.Xor(a).ReshapeToUint8s().PermuteOrZeroGrouped(r8).ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c)
	b = b.ShiftAllRight(7).Or(b.ShiftAllLeft(25))
	return a, b, c, d
}

func initMsgRowPairAVX2(m0, m1, m2, m3 archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	t0 := m0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, m1)
	t1 := m0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, m1)
	t2 := m2.ConcatPermuteScalarsGrouped(0, 2, 4, 6, m3).PermuteScalarsGrouped(3, 0, 1, 2)
	t3 := m2.ConcatPermuteScalarsGrouped(1, 3, 5, 7, m3).PermuteScalarsGrouped(3, 0, 1, 2)
	return t0, t1, t2, t3
}

func permuteMsgRowPairAVX2(m0, m1, m2, m3 archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	t0 := m0.ConcatPermuteScalarsGrouped(2, 1, 5, 7, m1).PermuteScalarsGrouped(1, 2, 3, 0)
	t1 := m0.ConcatPermuteScalarsGrouped(3, 3, 6, 6, m2).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m0.ConcatPermuteScalarsGrouped(0, 0, 7, 7, m3))
	t2 := m3.ConcatPermuteScalarsGrouped(0, 0, 4, 4, m1).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m2.ConcatPermuteScalarsGrouped(3, 3, 5, 5, m3))
	t3 := m2.ConcatPermuteScalarsGrouped(1, 1, 6, 6, m3).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m1.ConcatPermuteScalarsGrouped(2, 2, 4, 4, m2))
	return t0, t1, t2, t3
}

func gRowColPairAVX2(a, b, c, d, mx, my archsimd.Uint32x8, r16, r8 archsimd.Int8x32) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, mx, my, r16, r8)
	return a.PermuteScalarsGrouped(3, 0, 1, 2), b, c.PermuteScalarsGrouped(1, 2, 3, 0), d.PermuteScalarsGrouped(2, 3, 0, 1)
}

func gRowDiagPairAVX2(a, b, c, d, mx, my archsimd.Uint32x8, r16, r8 archsimd.Int8x32) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, mx, my, r16, r8)
	return a.PermuteScalarsGrouped(1, 2, 3, 0), b, c.PermuteScalarsGrouped(3, 0, 1, 2), d.PermuteScalarsGrouped(2, 3, 0, 1)
}

func compressChunkPairAVX2(cvs *[2][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	_ = buf[2*ChunkSize-1]

	a := dup128To256(archsimd.LoadUint32x4(key[0:4]))
	b := dup128To256(archsimd.LoadUint32x4(key[4:8]))
	r16 := archsimd.LoadInt8x32Array(&rot16Mask32)
	r8 := archsimd.LoadInt8x32Array(&rot8Mask32)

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

		c := dup128To256(archsimd.LoadUint32x4Array(&iv4))
		m0, m1, m2, m3 = initMsgRowPairAVX2(m0, m1, m2, m3)

		a, b, c, d = gRowColPairAVX2(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagPairAVX2(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX2(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagPairAVX2(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX2(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagPairAVX2(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX2(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagPairAVX2(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX2(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagPairAVX2(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX2(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagPairAVX2(a, b, c, d, m2, m3, r16, r8)
		m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		a, b, c, d = gRowColPairAVX2(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagPairAVX2(a, b, c, d, m2, m3, r16, r8)

		a = a.Xor(c)
		b = b.Xor(d)
		d = dMid
	}

	a.GetLo().Store(cvs[0][0:4])
	b.GetLo().Store(cvs[0][4:8])
	a.GetHi().Store(cvs[1][0:4])
	b.GetHi().Store(cvs[1][4:8])
}

// compressChunks4DualPairAVX2 compresses 4 contiguous full chunks simultaneously
// as two interleaved 256-bit row-wise pairs (chunks 0&1 and chunks 2&3).
func compressChunks4DualPairAVX2(cvs *[4][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	sc := avx2ScratchPool.Get().(*avx2Scratch)
	compressChunks4DualPairAVX2WithScratch(cvs, buf, key, counter, flags, &sc.mv)
	avx2ScratchPool.Put(sc)
}

func compressChunks4DualPairAVX2WithScratch(cvs *[4][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32, msg *[16][8]uint32) {
	_ = buf[4*ChunkSize-1]

	kLo := dup128To256(archsimd.LoadUint32x4(key[0:4]))
	kHi := dup128To256(archsimd.LoadUint32x4(key[4:8]))
	a0, b0 := kLo, kHi
	a1, b1 := kLo, kHi

	var dMid [2][8]uint32
	var d0Init, d1Init archsimd.Uint32x8
	d0Init = d0Init.SetLo(makeRow3AVX(counter, BlockSize, flags)).SetHi(makeRow3AVX(counter+1, BlockSize, flags))
	d1Init = d1Init.SetLo(makeRow3AVX(counter+2, BlockSize, flags)).SetHi(makeRow3AVX(counter+3, BlockSize, flags))
	d0Init.StoreArray(&dMid[0])
	d1Init.StoreArray(&dMid[1])

	r16 := archsimd.LoadInt8x32Array(&rot16Mask32)
	r8 := archsimd.LoadInt8x32Array(&rot8Mask32)

	p := buf
	for blk := range 16 {
		_ = p[3*ChunkSize+63]

		// Load and pre-shuffle initial round messages into 64B-aligned msg[0..7]
		// using a single advancing pointer p for constant-displacement loads.
		{
			m0 := loadPair256(p[0*ChunkSize+0:0*ChunkSize+16], p[1*ChunkSize+0:1*ChunkSize+16])
			m1 := loadPair256(p[0*ChunkSize+16:0*ChunkSize+32], p[1*ChunkSize+16:1*ChunkSize+32])
			m2 := loadPair256(p[0*ChunkSize+32:0*ChunkSize+48], p[1*ChunkSize+32:1*ChunkSize+48])
			m3 := loadPair256(p[0*ChunkSize+48:0*ChunkSize+64], p[1*ChunkSize+48:1*ChunkSize+64])
			m0, m1, m2, m3 = initMsgRowPairAVX2(m0, m1, m2, m3)
			m0.StoreArray(&msg[0])
			m1.StoreArray(&msg[1])
			m2.StoreArray(&msg[2])
			m3.StoreArray(&msg[3])
		}
		{
			m0 := loadPair256(p[2*ChunkSize+0:2*ChunkSize+16], p[3*ChunkSize+0:3*ChunkSize+16])
			m1 := loadPair256(p[2*ChunkSize+16:2*ChunkSize+32], p[3*ChunkSize+16:3*ChunkSize+32])
			m2 := loadPair256(p[2*ChunkSize+32:2*ChunkSize+48], p[3*ChunkSize+32:3*ChunkSize+48])
			m3 := loadPair256(p[2*ChunkSize+48:2*ChunkSize+64], p[3*ChunkSize+48:3*ChunkSize+64])
			m0, m1, m2, m3 = initMsgRowPairAVX2(m0, m1, m2, m3)
			m0.StoreArray(&msg[4])
			m1.StoreArray(&msg[5])
			m2.StoreArray(&msg[6])
			m3.StoreArray(&msg[7])
		}
		p = p[BlockSize:]

		ivVec := dup128To256(archsimd.LoadUint32x4Array(&iv4))
		c0, c1 := ivVec, ivVec
		d0 := archsimd.LoadUint32x8Array(&dMid[0])
		d1 := archsimd.LoadUint32x8Array(&dMid[1])
		if blk == 0 {
			sm := archsimd.LoadUint32x8Array(&row3FlagStartVec8)
			d0 = d0.Or(sm)
			d1 = d1.Or(sm)
		} else if blk == 15 {
			em := archsimd.LoadUint32x8Array(&row3FlagEndVec8)
			d0 = d0.Or(em)
			d1 = d1.Or(em)
		}

		cur := (*[8][8]uint32)(msg[0:8])
		nxt := (*[8][8]uint32)(msg[8:16])
		for r := range 7 {
			// Interleaved column half-round across Pair 0 and Pair 1.
			a0 = a0.Add(archsimd.LoadUint32x8Array(&cur[0])).Add(b0)
			a1 = a1.Add(archsimd.LoadUint32x8Array(&cur[4])).Add(b1)
			d0 = d0.Xor(a0).ReshapeToUint8s().PermuteOrZeroGrouped(r16).ReshapeToUint32s()
			d1 = d1.Xor(a1).ReshapeToUint8s().PermuteOrZeroGrouped(r16).ReshapeToUint32s()
			c0 = c0.Add(d0)
			c1 = c1.Add(d1)
			b0 = b0.Xor(c0)
			b1 = b1.Xor(c1)
			b0 = b0.ShiftAllRight(12).Or(b0.ShiftAllLeft(20))
			b1 = b1.ShiftAllRight(12).Or(b1.ShiftAllLeft(20))

			a0 = a0.Add(archsimd.LoadUint32x8Array(&cur[1])).Add(b0)
			a1 = a1.Add(archsimd.LoadUint32x8Array(&cur[5])).Add(b1)
			d0 = d0.Xor(a0).ReshapeToUint8s().PermuteOrZeroGrouped(r8).ReshapeToUint32s()
			d1 = d1.Xor(a1).ReshapeToUint8s().PermuteOrZeroGrouped(r8).ReshapeToUint32s()
			c0 = c0.Add(d0)
			c1 = c1.Add(d1)
			b0 = b0.Xor(c0)
			b1 = b1.Xor(c1)
			b0 = b0.ShiftAllRight(7).Or(b0.ShiftAllLeft(25))
			b1 = b1.ShiftAllRight(7).Or(b1.ShiftAllLeft(25))

			a0 = a0.PermuteScalarsGrouped(3, 0, 1, 2)
			a1 = a1.PermuteScalarsGrouped(3, 0, 1, 2)
			d0 = d0.PermuteScalarsGrouped(2, 3, 0, 1)
			d1 = d1.PermuteScalarsGrouped(2, 3, 0, 1)
			c0 = c0.PermuteScalarsGrouped(1, 2, 3, 0)
			c1 = c1.PermuteScalarsGrouped(1, 2, 3, 0)

			// Interleaved diagonal half-round across Pair 0 and Pair 1.
			a0 = a0.Add(archsimd.LoadUint32x8Array(&cur[2])).Add(b0)
			a1 = a1.Add(archsimd.LoadUint32x8Array(&cur[6])).Add(b1)
			d0 = d0.Xor(a0).ReshapeToUint8s().PermuteOrZeroGrouped(r16).ReshapeToUint32s()
			d1 = d1.Xor(a1).ReshapeToUint8s().PermuteOrZeroGrouped(r16).ReshapeToUint32s()
			c0 = c0.Add(d0)
			c1 = c1.Add(d1)
			b0 = b0.Xor(c0)
			b1 = b1.Xor(c1)
			b0 = b0.ShiftAllRight(12).Or(b0.ShiftAllLeft(20))
			b1 = b1.ShiftAllRight(12).Or(b1.ShiftAllLeft(20))

			a0 = a0.Add(archsimd.LoadUint32x8Array(&cur[3])).Add(b0)
			a1 = a1.Add(archsimd.LoadUint32x8Array(&cur[7])).Add(b1)
			d0 = d0.Xor(a0).ReshapeToUint8s().PermuteOrZeroGrouped(r8).ReshapeToUint32s()
			d1 = d1.Xor(a1).ReshapeToUint8s().PermuteOrZeroGrouped(r8).ReshapeToUint32s()
			c0 = c0.Add(d0)
			c1 = c1.Add(d1)
			b0 = b0.Xor(c0)
			b1 = b1.Xor(c1)
			b0 = b0.ShiftAllRight(7).Or(b0.ShiftAllLeft(25))
			b1 = b1.ShiftAllRight(7).Or(b1.ShiftAllLeft(25))

			a0 = a0.PermuteScalarsGrouped(1, 2, 3, 0)
			a1 = a1.PermuteScalarsGrouped(1, 2, 3, 0)
			d0 = d0.PermuteScalarsGrouped(2, 3, 0, 1)
			d1 = d1.PermuteScalarsGrouped(2, 3, 0, 1)
			c0 = c0.PermuteScalarsGrouped(3, 0, 1, 2)
			c1 = c1.PermuteScalarsGrouped(3, 0, 1, 2)

			if r < 6 {
				// Inline ping-pong message schedule permutation (zero CALLs,
				// peak 3 scratch YMMs -> zero state spills across all 7 rounds).
				{
					m0 := archsimd.LoadUint32x8Array(&cur[0])
					m1 := archsimd.LoadUint32x8Array(&cur[1])
					m0.ConcatPermuteScalarsGrouped(2, 1, 5, 7, m1).PermuteScalarsGrouped(1, 2, 3, 0).StoreArray(&nxt[0])
					m2 := archsimd.LoadUint32x8Array(&cur[2])
					m3 := archsimd.LoadUint32x8Array(&cur[3])
					m0.ConcatPermuteScalarsGrouped(3, 3, 6, 6, m2).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m0.ConcatPermuteScalarsGrouped(0, 0, 7, 7, m3)).StoreArray(&nxt[1])
					m3.ConcatPermuteScalarsGrouped(0, 0, 4, 4, m1).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m2.ConcatPermuteScalarsGrouped(3, 3, 5, 5, m3)).StoreArray(&nxt[2])
					m2.ConcatPermuteScalarsGrouped(1, 1, 6, 6, m3).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m1.ConcatPermuteScalarsGrouped(2, 2, 4, 4, m2)).StoreArray(&nxt[3])
				}
				{
					m0 := archsimd.LoadUint32x8Array(&cur[4])
					m1 := archsimd.LoadUint32x8Array(&cur[5])
					m0.ConcatPermuteScalarsGrouped(2, 1, 5, 7, m1).PermuteScalarsGrouped(1, 2, 3, 0).StoreArray(&nxt[4])
					m2 := archsimd.LoadUint32x8Array(&cur[6])
					m3 := archsimd.LoadUint32x8Array(&cur[7])
					m0.ConcatPermuteScalarsGrouped(3, 3, 6, 6, m2).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m0.ConcatPermuteScalarsGrouped(0, 0, 7, 7, m3)).StoreArray(&nxt[5])
					m3.ConcatPermuteScalarsGrouped(0, 0, 4, 4, m1).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m2.ConcatPermuteScalarsGrouped(3, 3, 5, 5, m3)).StoreArray(&nxt[6])
					m2.ConcatPermuteScalarsGrouped(1, 1, 6, 6, m3).ConcatPermuteScalarsGrouped(0, 2, 4, 6, m1.ConcatPermuteScalarsGrouped(2, 2, 4, 4, m2)).StoreArray(&nxt[7])
				}
				cur, nxt = nxt, cur
			}
		}

		a0 = a0.Xor(c0)
		b0 = b0.Xor(d0)
		a1 = a1.Xor(c1)
		b1 = b1.Xor(d1)
	}

	a0.GetLo().Store(cvs[0][0:4])
	b0.GetLo().Store(cvs[0][4:8])
	a0.GetHi().Store(cvs[1][0:4])
	b0.GetHi().Store(cvs[1][4:8])
	a1.GetLo().Store(cvs[2][0:4])
	b1.GetLo().Store(cvs[2][4:8])
	a1.GetHi().Store(cvs[3][0:4])
	b1.GetHi().Store(cvs[3][4:8])
}

func roundsRowPairAVX2(a, b, c, d, m0, m1, m2, m3 archsimd.Uint32x8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	r16 := archsimd.LoadInt8x32Array(&rot16Mask32)
	r8 := archsimd.LoadInt8x32Array(&rot8Mask32)
	m0, m1, m2, m3 = initMsgRowPairAVX2(m0, m1, m2, m3)

	for r := range 7 {
		a, b, c, d = gRowColPairAVX2(a, b, c, d, m0, m1, r16, r8)
		a, b, c, d = gRowDiagPairAVX2(a, b, c, d, m2, m3, r16, r8)
		if r < 6 {
			m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
		}
	}
	return a, b, c, d
}

func compressBlocks2AVX2(out *[2 * BlockSize]byte, n *Node, ctr uint64) {
	cv0 := dup128To256(archsimd.LoadUint32x4(n.CV[0:4]))
	cv1 := dup128To256(archsimd.LoadUint32x4(n.CV[4:8]))
	c := archsimd.LoadUint32x8Array(&ivPair8)
	var d archsimd.Uint32x8
	d = d.SetLo(makeRow3AVX(ctr, n.BlockLen, n.Flags)).SetHi(makeRow3AVX(ctr+1, n.BlockLen, n.Flags))
	m0 := dup128To256(archsimd.LoadUint32x4(n.Block[0:4]))
	m1 := dup128To256(archsimd.LoadUint32x4(n.Block[4:8]))
	m2 := dup128To256(archsimd.LoadUint32x4(n.Block[8:12]))
	m3 := dup128To256(archsimd.LoadUint32x4(n.Block[12:16]))

	a, b, c, d := roundsRowPairAVX2(cv0, cv1, c, d, m0, m1, m2, m3)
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

//go:noinline
func storePartial16(dst []byte, w archsimd.Uint32x4) {
	var tail [16]byte
	w.ReshapeToUint8s().Store(tail[:])
	copy(dst, tail[:])
}

// storePartialBlock128 writes the first len(dst) bytes (1 <= len(dst) < 64)
// of the four 16-byte XMM words (w0..w3) into dst with zero XMM phi copies
// (avoiding legacy non-VEX MOVUPS AVX-SSE stalls on 256-bit paths).
func storePartialBlock128(dst []byte, w0, w1, w2, w3 archsimd.Uint32x4) {
	if len(dst) < 16 {
		storePartial16(dst, w0)
		return
	}
	w0.ReshapeToUint8s().Store(dst[0:16])
	if len(dst) == 16 {
		return
	}
	if len(dst) < 32 {
		storePartial16(dst[16:], w1)
		return
	}
	w1.ReshapeToUint8s().Store(dst[16:32])
	if len(dst) == 32 {
		return
	}
	if len(dst) < 48 {
		storePartial16(dst[32:], w2)
		return
	}
	w2.ReshapeToUint8s().Store(dst[32:48])
	if len(dst) > 48 {
		storePartial16(dst[48:], w3)
	}
}

func compressBlocks2TailAVX2(dst []byte, n *Node, ctr uint64) {
	cv0 := dup128To256(archsimd.LoadUint32x4(n.CV[0:4]))
	cv1 := dup128To256(archsimd.LoadUint32x4(n.CV[4:8]))
	c := archsimd.LoadUint32x8Array(&ivPair8)
	var d archsimd.Uint32x8
	d = d.SetLo(makeRow3AVX(ctr, n.BlockLen, n.Flags)).SetHi(makeRow3AVX(ctr+1, n.BlockLen, n.Flags))
	m0 := dup128To256(archsimd.LoadUint32x4(n.Block[0:4]))
	m1 := dup128To256(archsimd.LoadUint32x4(n.Block[4:8]))
	m2 := dup128To256(archsimd.LoadUint32x4(n.Block[8:12]))
	m3 := dup128To256(archsimd.LoadUint32x4(n.Block[12:16]))

	a, b, c, d := roundsRowPairAVX2(cv0, cv1, c, d, m0, m1, m2, m3)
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

//go:noinline
func compressBlocks8TailAVX2(dst []byte, n *Node, ctr uint64) {
	var tmp [8 * BlockSize]byte
	compressBlocksRunAVX2(tmp[:], &n.Block, &n.CV, ctr, n.BlockLen, n.Flags)
	copy(dst, tmp[:])
}

func compressBlocksNAVX2(dst []byte, n *Node) {
	ctr := n.Counter
	if full := len(dst) &^ (8*BlockSize - 1); full > 0 {
		compressBlocksRunAVX2(dst[:full], &n.Block, &n.CV, ctr, n.BlockLen, n.Flags)
		dst = dst[full:]
		ctr += uint64(full / BlockSize)
	}
	if len(dst) == 0 {
		return
	}
	if len(dst) > 4*BlockSize {
		compressBlocks8TailAVX2(dst, n, ctr)
		return
	}
	for len(dst) >= 2*BlockSize {
		compressBlocks2AVX2((*[2 * BlockSize]byte)(dst[:2*BlockSize]), n, ctr)
		dst = dst[2*BlockSize:]
		ctr += 2
	}
	if len(dst) == 0 {
		return
	}
	if len(dst) <= BlockSize {
		if len(dst) == BlockSize {
			sum512NodeCtrIntoAVX((*[BlockSize]byte)(dst), n, ctr)
		} else {
			var tmp [BlockSize]byte
			sum512NodeCtrIntoAVX(&tmp, n, ctr)
			copy(dst, tmp[:])
		}
		return
	}
	compressBlocks2TailAVX2(dst, n, ctr)
}

func compressParentPair4AVX2(out *[2][8]uint32, in *[4][8]uint32, key *[8]uint32, flags uint32) {
	a := dup128To256(archsimd.LoadUint32x4(key[0:4]))
	b := dup128To256(archsimd.LoadUint32x4(key[4:8]))
	c := dup128To256(archsimd.LoadUint32x4Array(&iv4))
	d := dup128To256(makeRow3AVX(0, BlockSize, flags|FlagParent))
	r16 := archsimd.LoadInt8x32Array(&rot16Mask32)
	r8 := archsimd.LoadInt8x32Array(&rot8Mask32)

	var m0, m1, m2, m3 archsimd.Uint32x8
	m0 = m0.SetLo(archsimd.LoadUint32x4(in[0][0:4])).SetHi(archsimd.LoadUint32x4(in[2][0:4]))
	m1 = m1.SetLo(archsimd.LoadUint32x4(in[0][4:8])).SetHi(archsimd.LoadUint32x4(in[2][4:8]))
	m2 = m2.SetLo(archsimd.LoadUint32x4(in[1][0:4])).SetHi(archsimd.LoadUint32x4(in[3][0:4]))
	m3 = m3.SetLo(archsimd.LoadUint32x4(in[1][4:8])).SetHi(archsimd.LoadUint32x4(in[3][4:8]))

	m0, m1, m2, m3 = initMsgRowPairAVX2(m0, m1, m2, m3)

	// Unrolled 7 rounds.
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m0, m1, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(3, 0, 1, 2), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(1, 2, 3, 0)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m2, m3, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(1, 2, 3, 0), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(3, 0, 1, 2)

	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m0, m1, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(3, 0, 1, 2), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(1, 2, 3, 0)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m2, m3, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(1, 2, 3, 0), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(3, 0, 1, 2)

	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m0, m1, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(3, 0, 1, 2), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(1, 2, 3, 0)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m2, m3, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(1, 2, 3, 0), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(3, 0, 1, 2)

	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m0, m1, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(3, 0, 1, 2), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(1, 2, 3, 0)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m2, m3, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(1, 2, 3, 0), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(3, 0, 1, 2)

	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m0, m1, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(3, 0, 1, 2), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(1, 2, 3, 0)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m2, m3, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(1, 2, 3, 0), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(3, 0, 1, 2)

	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m0, m1, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(3, 0, 1, 2), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(1, 2, 3, 0)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m2, m3, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(1, 2, 3, 0), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(3, 0, 1, 2)

	m0, m1, m2, m3 = permuteMsgRowPairAVX2(m0, m1, m2, m3)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m0, m1, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(3, 0, 1, 2), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(1, 2, 3, 0)
	a, b, c, d = gRowStepPairAVX2(a, b, c, d, m2, m3, r16, r8)
	a, d, c = a.PermuteScalarsGrouped(1, 2, 3, 0), d.PermuteScalarsGrouped(2, 3, 0, 1), c.PermuteScalarsGrouped(3, 0, 1, 2)

	a = a.Xor(c)
	b = b.Xor(d)

	a.GetLo().Store(out[0][0:4])
	b.GetLo().Store(out[0][4:8])
	a.GetHi().Store(out[1][0:4])
	b.GetHi().Store(out[1][4:8])
}

func compressParentPairAVX2(cvs *[MaxSIMD][8]uint32, key *[8]uint32, flags uint32) {
	compressParentPair4AVX2((*[2][8]uint32)(cvs[0:2]), (*[4][8]uint32)(cvs[0:4]), key, flags)
}

// -----------------------------------------------------------------------------
// 256-bit AVX2 8-way column-wise kernels (8 chunks, 8 parents, 8 XOF blocks)
// -----------------------------------------------------------------------------

//go:noinline
func counters8Slow(counter uint64) (archsimd.Uint32x8, archsimd.Uint32x8) {
	var loArr, hiArr [8]uint32
	for i := range 8 {
		c := counter + uint64(i)
		loArr[i] = uint32(c)
		hiArr[i] = uint32(c >> 32)
	}
	return archsimd.LoadUint32x8Array(&loArr), archsimd.LoadUint32x8Array(&hiArr)
}

func counters8(counter uint64) (lo, hi archsimd.Uint32x8) {
	if uint32(counter) <= math.MaxUint32-7 {
		lo = archsimd.BroadcastUint32x8(uint32(counter)).Add(archsimd.LoadUint32x8Array(&seq8))
		hi = archsimd.BroadcastUint32x8(uint32(counter >> 32))
		return lo, hi
	}
	return counters8Slow(counter)
}

func transpose8AVX2(s0, s1, s2, s3, s4, s5, s6, s7 archsimd.Uint32x8) (o0, o1, o2, o3, o4, o5, o6, o7 archsimd.Uint32x8) {
	d0 := s0.InterleaveLoGrouped(s1)
	d1 := s0.InterleaveHiGrouped(s1)
	d2 := s2.InterleaveLoGrouped(s3)
	d3 := s2.InterleaveHiGrouped(s3)
	d4 := s4.InterleaveLoGrouped(s5)
	d5 := s4.InterleaveHiGrouped(s5)
	d6 := s6.InterleaveLoGrouped(s7)
	d7 := s6.InterleaveHiGrouped(s7)

	q0 := d0.ReshapeToUint64s().InterleaveLoGrouped(d2.ReshapeToUint64s()).ReshapeToUint32s()
	q1 := d0.ReshapeToUint64s().InterleaveHiGrouped(d2.ReshapeToUint64s()).ReshapeToUint32s()
	q2 := d1.ReshapeToUint64s().InterleaveLoGrouped(d3.ReshapeToUint64s()).ReshapeToUint32s()
	q3 := d1.ReshapeToUint64s().InterleaveHiGrouped(d3.ReshapeToUint64s()).ReshapeToUint32s()
	q4 := d4.ReshapeToUint64s().InterleaveLoGrouped(d6.ReshapeToUint64s()).ReshapeToUint32s()
	q5 := d4.ReshapeToUint64s().InterleaveHiGrouped(d6.ReshapeToUint64s()).ReshapeToUint32s()
	q6 := d5.ReshapeToUint64s().InterleaveLoGrouped(d7.ReshapeToUint64s()).ReshapeToUint32s()
	q7 := d5.ReshapeToUint64s().InterleaveHiGrouped(d7.ReshapeToUint64s()).ReshapeToUint32s()

	o0 = q0.ConcatPermute128Scalars(0, 2, q4)
	o4 = q0.ConcatPermute128Scalars(1, 3, q4)
	o1 = q1.ConcatPermute128Scalars(0, 2, q5)
	o5 = q1.ConcatPermute128Scalars(1, 3, q5)
	o2 = q2.ConcatPermute128Scalars(0, 2, q6)
	o6 = q2.ConcatPermute128Scalars(1, 3, q6)
	o3 = q3.ConcatPermute128Scalars(0, 2, q7)
	o7 = q3.ConcatPermute128Scalars(1, 3, q7)
	return
}

// g8AVX2 executes one full BLAKE3 quarter-round G on 4 lanes in 256-bit AVX2.
// Taking mx, my, and r8 by pointer lets Go fold VPADDD and VPSHUFB directly
// against sc without consuming YMMs, fitting v0..v11 (12) + r16 (1) + d (1) +
// shift tmp (1) = 15 usable YMMs (Y0..Y14; Go reserves Y15 as zero).
func g8AVX2(a, b, c, d archsimd.Uint32x8, mx, my *[8]uint32, r16 archsimd.Int8x32, r8 *[32]int8) (archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8, archsimd.Uint32x8) {
	a = a.Add(archsimd.LoadUint32x8Array(mx)).Add(b)
	d = d.Xor(a).ReshapeToUint8s().PermuteOrZeroGrouped(r16).ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c)
	b = b.ShiftAllRight(12).Or(b.ShiftAllLeft(20))

	a = a.Add(archsimd.LoadUint32x8Array(my)).Add(b)
	d = d.Xor(a).ReshapeToUint8s().PermuteOrZeroGrouped(archsimd.LoadInt8x32Array(r8)).ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c)
	b = b.ShiftAllRight(7).Or(b.ShiftAllLeft(25))
	return a, b, c, d
}

func compressChunks8AVX2WithScratch(cvs *[8][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32, sc *avx2Scratch) {
	compressChunks8AVX2Core(cvs, buf, key, counter, flags, sc, false)
}

func compressChunks8AVX2Core(cvs *[8][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32, sc *avx2Scratch, combined bool) {
	if combined {
		_ = buf[7424+ChunkSize-1]
	} else {
		_ = buf[8*ChunkSize-1]
	}
	mv := &sc.mv

	ctrLo, ctrHi := counters8(counter)
	ctrLo.StoreArray(&sc.ctr[0])
	ctrHi.StoreArray(&sc.ctr[1])

	v0 := archsimd.BroadcastUint32x8(key[0])
	v1 := archsimd.BroadcastUint32x8(key[1])
	v2 := archsimd.BroadcastUint32x8(key[2])
	v3 := archsimd.BroadcastUint32x8(key[3])
	v4 := archsimd.BroadcastUint32x8(key[4])
	v5 := archsimd.BroadcastUint32x8(key[5])
	v6 := archsimd.BroadcastUint32x8(key[6])
	v7 := archsimd.BroadcastUint32x8(key[7])

	p := buf
	for b := range 16 {
		if combined {
			// Group=0 combined half-subtree offsets relative to enc[256:] or enc[8896:]:
			// chunks 0..7 lie at 0, 1024, 2112, 3136, 4288, 5312, 6400, 7424.
			_ = p[7424+63]
			{
				r0 := loadPair256(p[0+0:0+16], p[4288+0:4288+16])
				r1 := loadPair256(p[1024+0:1024+16], p[5312+0:5312+16])
				r2 := loadPair256(p[2112+0:2112+16], p[6400+0:6400+16])
				r3 := loadPair256(p[3136+0:3136+16], p[7424+0:7424+16])
				storeTransposed4x8AVX2((*[4][8]uint32)(mv[0:4]), r0, r1, r2, r3)
			}
			{
				r0 := loadPair256(p[0+16:0+32], p[4288+16:4288+32])
				r1 := loadPair256(p[1024+16:1024+32], p[5312+16:5312+32])
				r2 := loadPair256(p[2112+16:2112+32], p[6400+16:6400+32])
				r3 := loadPair256(p[3136+16:3136+32], p[7424+16:7424+32])
				storeTransposed4x8AVX2((*[4][8]uint32)(mv[4:8]), r0, r1, r2, r3)
			}
			{
				r0 := loadPair256(p[0+32:0+48], p[4288+32:4288+48])
				r1 := loadPair256(p[1024+32:1024+48], p[5312+32:5312+48])
				r2 := loadPair256(p[2112+32:2112+48], p[6400+32:6400+48])
				r3 := loadPair256(p[3136+32:3136+48], p[7424+32:7424+48])
				storeTransposed4x8AVX2((*[4][8]uint32)(mv[8:12]), r0, r1, r2, r3)
			}
			{
				r0 := loadPair256(p[0+48:0+64], p[4288+48:4288+64])
				r1 := loadPair256(p[1024+48:1024+64], p[5312+48:5312+64])
				r2 := loadPair256(p[2112+48:2112+64], p[6400+48:6400+64])
				r3 := loadPair256(p[3136+48:3136+64], p[7424+48:7424+64])
				storeTransposed4x8AVX2((*[4][8]uint32)(mv[12:16]), r0, r1, r2, r3)
			}
		} else {
			_ = p[7*ChunkSize+63]

			// Unrolled 4x transposed load (64 bytes from each of 8 chunks) using a
			// single advancing pointer p so constant offsets fold directly into
			// VINSERTI128 displacements with zero pointer spills.
			{
				r0 := loadPair256(p[0*ChunkSize+0:0*ChunkSize+16], p[4*ChunkSize+0:4*ChunkSize+16])
				r1 := loadPair256(p[1*ChunkSize+0:1*ChunkSize+16], p[5*ChunkSize+0:5*ChunkSize+16])
				r2 := loadPair256(p[2*ChunkSize+0:2*ChunkSize+16], p[6*ChunkSize+0:6*ChunkSize+16])
				r3 := loadPair256(p[3*ChunkSize+0:3*ChunkSize+16], p[7*ChunkSize+0:7*ChunkSize+16])
				storeTransposed4x8AVX2((*[4][8]uint32)(mv[0:4]), r0, r1, r2, r3)
			}
			{
				r0 := loadPair256(p[0*ChunkSize+16:0*ChunkSize+32], p[4*ChunkSize+16:4*ChunkSize+32])
				r1 := loadPair256(p[1*ChunkSize+16:1*ChunkSize+32], p[5*ChunkSize+16:5*ChunkSize+32])
				r2 := loadPair256(p[2*ChunkSize+16:2*ChunkSize+32], p[6*ChunkSize+16:6*ChunkSize+32])
				r3 := loadPair256(p[3*ChunkSize+16:3*ChunkSize+32], p[7*ChunkSize+16:7*ChunkSize+32])
				storeTransposed4x8AVX2((*[4][8]uint32)(mv[4:8]), r0, r1, r2, r3)
			}
			{
				r0 := loadPair256(p[0*ChunkSize+32:0*ChunkSize+48], p[4*ChunkSize+32:4*ChunkSize+48])
				r1 := loadPair256(p[1*ChunkSize+32:1*ChunkSize+48], p[5*ChunkSize+32:5*ChunkSize+48])
				r2 := loadPair256(p[2*ChunkSize+32:2*ChunkSize+48], p[6*ChunkSize+32:6*ChunkSize+48])
				r3 := loadPair256(p[3*ChunkSize+32:3*ChunkSize+48], p[7*ChunkSize+32:7*ChunkSize+48])
				storeTransposed4x8AVX2((*[4][8]uint32)(mv[8:12]), r0, r1, r2, r3)
			}
			{
				r0 := loadPair256(p[0*ChunkSize+48:0*ChunkSize+64], p[4*ChunkSize+48:4*ChunkSize+64])
				r1 := loadPair256(p[1*ChunkSize+48:1*ChunkSize+64], p[5*ChunkSize+48:5*ChunkSize+64])
				r2 := loadPair256(p[2*ChunkSize+48:2*ChunkSize+64], p[6*ChunkSize+48:6*ChunkSize+64])
				r3 := loadPair256(p[3*ChunkSize+48:3*ChunkSize+64], p[7*ChunkSize+48:7*ChunkSize+64])
				storeTransposed4x8AVX2((*[4][8]uint32)(mv[12:16]), r0, r1, r2, r3)
			}
		}
		p = p[BlockSize:]

		f := flags
		if b == 0 {
			f |= FlagChunkStart
		}
		if b == 15 {
			f |= FlagChunkEnd
		}
		v8 := archsimd.LoadUint32x8Array(&iv0Vec8)
		v9 := archsimd.LoadUint32x8Array(&iv1Vec8)
		v10 := archsimd.LoadUint32x8Array(&iv2Vec8)
		v11 := archsimd.LoadUint32x8Array(&iv3Vec8)
		d := archsimd.LoadUint32x8Array(&sc.ctr[0])
		archsimd.LoadUint32x8Array(&sc.ctr[1]).StoreArray(&sc.d[1])
		archsimd.LoadUint32x8Array(&blockLenVec8).StoreArray(&sc.d[2])
		archsimd.BroadcastUint32x8(f).StoreArray(&sc.d[3])
		r16 := archsimd.LoadInt8x32Array(&rot16Mask32)
		r8 := &sc.r8

		// Unrolled 7 rounds with optimal column (0,1,2,3) -> diagonal (0,2,3,1)
		// order keeping v15 live across the half-round boundary and v12 live
		// across the round boundary, with compile-time constant &mv[k] offsets.
		// Round 0: 0,1,2,3,4,5,6,7 | 8,9,10,11,12,13,14,15
		v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[0], &mv[1], r16, r8)
		d.StoreArray(&sc.d[0])
		v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[2], &mv[3], r16, r8)
		d.StoreArray(&sc.d[1])
		v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[4], &mv[5], r16, r8)
		d.StoreArray(&sc.d[2])
		v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[6], &mv[7], r16, r8)
		v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[8], &mv[9], r16, r8)
		d.StoreArray(&sc.d[3])
		v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[12], &mv[13], r16, r8)
		d.StoreArray(&sc.d[1])
		v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[14], &mv[15], r16, r8)
		d.StoreArray(&sc.d[2])
		v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[10], &mv[11], r16, r8)

		// Round 1: 2,6,3,10,7,0,4,13 | 1,11,12,5,9,14,15,8
		v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[2], &mv[6], r16, r8)
		d.StoreArray(&sc.d[0])
		v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[3], &mv[10], r16, r8)
		d.StoreArray(&sc.d[1])
		v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[7], &mv[0], r16, r8)
		d.StoreArray(&sc.d[2])
		v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[4], &mv[13], r16, r8)
		v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[1], &mv[11], r16, r8)
		d.StoreArray(&sc.d[3])
		v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[9], &mv[14], r16, r8)
		d.StoreArray(&sc.d[1])
		v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[15], &mv[8], r16, r8)
		d.StoreArray(&sc.d[2])
		v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[12], &mv[5], r16, r8)

		// Round 2: 3,4,10,12,13,2,7,14 | 6,5,9,0,11,15,8,1
		v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[3], &mv[4], r16, r8)
		d.StoreArray(&sc.d[0])
		v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[10], &mv[12], r16, r8)
		d.StoreArray(&sc.d[1])
		v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[13], &mv[2], r16, r8)
		d.StoreArray(&sc.d[2])
		v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[7], &mv[14], r16, r8)
		v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[6], &mv[5], r16, r8)
		d.StoreArray(&sc.d[3])
		v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[11], &mv[15], r16, r8)
		d.StoreArray(&sc.d[1])
		v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[8], &mv[1], r16, r8)
		d.StoreArray(&sc.d[2])
		v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[9], &mv[0], r16, r8)

		// Round 3: 10,7,12,9,14,3,13,15 | 4,0,11,2,5,8,1,6
		v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[10], &mv[7], r16, r8)
		d.StoreArray(&sc.d[0])
		v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[12], &mv[9], r16, r8)
		d.StoreArray(&sc.d[1])
		v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[14], &mv[3], r16, r8)
		d.StoreArray(&sc.d[2])
		v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[13], &mv[15], r16, r8)
		v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[4], &mv[0], r16, r8)
		d.StoreArray(&sc.d[3])
		v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[5], &mv[8], r16, r8)
		d.StoreArray(&sc.d[1])
		v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[1], &mv[6], r16, r8)
		d.StoreArray(&sc.d[2])
		v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[11], &mv[2], r16, r8)

		// Round 4: 12,13,9,11,15,10,14,8 | 7,2,5,3,0,1,6,4
		v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[12], &mv[13], r16, r8)
		d.StoreArray(&sc.d[0])
		v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[9], &mv[11], r16, r8)
		d.StoreArray(&sc.d[1])
		v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[15], &mv[10], r16, r8)
		d.StoreArray(&sc.d[2])
		v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[14], &mv[8], r16, r8)
		v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[7], &mv[2], r16, r8)
		d.StoreArray(&sc.d[3])
		v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[0], &mv[1], r16, r8)
		d.StoreArray(&sc.d[1])
		v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[6], &mv[4], r16, r8)
		d.StoreArray(&sc.d[2])
		v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[5], &mv[3], r16, r8)

		// Round 5: 9,14,11,5,8,12,15,1 | 13,3,0,10,2,6,4,7
		v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[9], &mv[14], r16, r8)
		d.StoreArray(&sc.d[0])
		v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[11], &mv[5], r16, r8)
		d.StoreArray(&sc.d[1])
		v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[8], &mv[12], r16, r8)
		d.StoreArray(&sc.d[2])
		v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[15], &mv[1], r16, r8)
		v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[13], &mv[3], r16, r8)
		d.StoreArray(&sc.d[3])
		v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[2], &mv[6], r16, r8)
		d.StoreArray(&sc.d[1])
		v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[4], &mv[7], r16, r8)
		d.StoreArray(&sc.d[2])
		v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[0], &mv[10], r16, r8)

		// Round 6: 11,15,5,0,1,9,8,6 | 14,10,2,12,3,4,7,13
		v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[11], &mv[15], r16, r8)
		d.StoreArray(&sc.d[0])
		v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[5], &mv[0], r16, r8)
		d.StoreArray(&sc.d[1])
		v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[1], &mv[9], r16, r8)
		d.StoreArray(&sc.d[2])
		v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[8], &mv[6], r16, r8)
		v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[14], &mv[10], r16, r8)
		d.StoreArray(&sc.d[3])
		v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[3], &mv[4], r16, r8)
		d.StoreArray(&sc.d[1])
		v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[7], &mv[13], r16, r8)
		d.StoreArray(&sc.d[2])
		v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[2], &mv[12], r16, r8)

		v0 = v0.Xor(v8)
		v1 = v1.Xor(v9)
		v2 = v2.Xor(v10)
		v3 = v3.Xor(v11)
		v4 = v4.Xor(d)
		v5 = v5.Xor(archsimd.LoadUint32x8Array(&sc.d[1]))
		v6 = v6.Xor(archsimd.LoadUint32x8Array(&sc.d[2]))
		v7 = v7.Xor(archsimd.LoadUint32x8Array(&sc.d[3]))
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

func compressChunksDispatchAVX2(cvs *[MaxSIMD][8]uint32, buf []byte, n int, key *[8]uint32, counter uint64, flags uint32) {
	if n == 1 {
		cvs[0] = ChainingValue(compressChunk(buf[:ChunkSize], key, counter, flags))
		return
	}
	if n == 2 {
		compressChunkPairAVX2((*[2][8]uint32)(cvs[:2]), buf[:2*ChunkSize], key, counter, flags)
		return
	}
	if n == 3 {
		if len(buf) >= 4*ChunkSize {
			var tmp4 [4][8]uint32
			compressChunks4DualPairAVX2(&tmp4, buf[:4*ChunkSize], key, counter, flags)
			cvs[0], cvs[1], cvs[2] = tmp4[0], tmp4[1], tmp4[2]
			return
		}
		compressChunkPairAVX2((*[2][8]uint32)(cvs[:2]), buf[:2*ChunkSize], key, counter, flags)
		cvs[2] = ChainingValue(compressChunk(buf[2*ChunkSize:3*ChunkSize], key, counter+2, flags))
		return
	}
	if n == 4 {
		compressChunks4DualPairAVX2((*[4][8]uint32)(cvs[0:4]), buf[:4*ChunkSize], key, counter, flags)
		return
	}

	sc := avx2ScratchPool.Get().(*avx2Scratch)
	if len(buf) >= 8*ChunkSize {
		compressChunks8AVX2WithScratch((*[8][8]uint32)(cvs[:8]), buf[:8*ChunkSize], key, counter, flags, sc)
	} else {
		var tmp [8 * ChunkSize]byte
		copy(tmp[:], buf[:n*ChunkSize])
		compressChunks8AVX2WithScratch((*[8][8]uint32)(cvs[:8]), tmp[:], key, counter, flags, sc)
	}
	if n <= 8 {
		avx2ScratchPool.Put(sc)
		return
	}
	rem := n - 8
	tail := buf[8*ChunkSize:]
	switch {
	case rem == 1:
		avx2ScratchPool.Put(sc)
		cvs[8] = ChainingValue(compressChunk(tail[:ChunkSize], key, counter+8, flags))
	case rem == 2:
		avx2ScratchPool.Put(sc)
		compressChunkPairAVX2((*[2][8]uint32)(cvs[8:10]), tail[:2*ChunkSize], key, counter+8, flags)
	case rem == 3:
		if len(tail) >= 4*ChunkSize {
			var tmp4 [4][8]uint32
			compressChunks4DualPairAVX2WithScratch(&tmp4, tail[:4*ChunkSize], key, counter+8, flags, &sc.mv)
			avx2ScratchPool.Put(sc)
			cvs[8], cvs[9], cvs[10] = tmp4[0], tmp4[1], tmp4[2]
		} else {
			avx2ScratchPool.Put(sc)
			compressChunkPairAVX2((*[2][8]uint32)(cvs[8:10]), tail[:2*ChunkSize], key, counter+8, flags)
			cvs[10] = ChainingValue(compressChunk(tail[2*ChunkSize:3*ChunkSize], key, counter+10, flags))
		}
	case rem == 4:
		compressChunks4DualPairAVX2WithScratch((*[4][8]uint32)(cvs[8:12]), tail[:4*ChunkSize], key, counter+8, flags, &sc.mv)
		avx2ScratchPool.Put(sc)
	case len(tail) >= 8*ChunkSize:
		compressChunks8AVX2WithScratch((*[8][8]uint32)(cvs[8:16]), tail[:8*ChunkSize], key, counter+8, flags, sc)
		avx2ScratchPool.Put(sc)
	default:
		var tmp [8 * ChunkSize]byte
		copy(tmp[:], tail[:rem*ChunkSize])
		compressChunks8AVX2WithScratch((*[8][8]uint32)(cvs[8:16]), tmp[:], key, counter+8, flags, sc)
		avx2ScratchPool.Put(sc)
	}
}

func compressParents8AVX2(cvs *[MaxSIMD][8]uint32, key *[8]uint32, flags uint32) {
	sc := avx2ScratchPool.Get().(*avx2Scratch)
	compressParents8OutAVX2WithScratch((*[8][8]uint32)(cvs[:8]), cvs, key, flags, sc)
	avx2ScratchPool.Put(sc)
}

func storeTransposed4x8AVX2(dst *[4][8]uint32, r0, r1, r2, r3 archsimd.Uint32x8) {
	t0 := r0.ReshapeToUint64s().InterleaveLoGrouped(r1.ReshapeToUint64s()).ReshapeToUint32s()
	t1 := r0.ReshapeToUint64s().InterleaveHiGrouped(r1.ReshapeToUint64s()).ReshapeToUint32s()
	t2 := r2.ReshapeToUint64s().InterleaveLoGrouped(r3.ReshapeToUint64s()).ReshapeToUint32s()
	t3 := r2.ReshapeToUint64s().InterleaveHiGrouped(r3.ReshapeToUint64s()).ReshapeToUint32s()
	t0.ConcatPermuteScalarsGrouped(0, 2, 4, 6, t2).StoreArray(&dst[0])
	t0.ConcatPermuteScalarsGrouped(1, 3, 5, 7, t2).StoreArray(&dst[1])
	t1.ConcatPermuteScalarsGrouped(0, 2, 4, 6, t3).StoreArray(&dst[2])
	t1.ConcatPermuteScalarsGrouped(1, 3, 5, 7, t3).StoreArray(&dst[3])
}

func loadTransposed8ParentsAVX2(mv *[16][8]uint32, in *[16][8]uint32) {
	for q := range 4 {
		var r0, r1, r2, r3 archsimd.Uint32x8
		if q < 2 {
			off := q * 4
			r0 = r0.SetLo(archsimd.LoadUint32x4(in[0][off : off+4])).SetHi(archsimd.LoadUint32x4(in[8][off : off+4]))
			r1 = r1.SetLo(archsimd.LoadUint32x4(in[2][off : off+4])).SetHi(archsimd.LoadUint32x4(in[10][off : off+4]))
			r2 = r2.SetLo(archsimd.LoadUint32x4(in[4][off : off+4])).SetHi(archsimd.LoadUint32x4(in[12][off : off+4]))
			r3 = r3.SetLo(archsimd.LoadUint32x4(in[6][off : off+4])).SetHi(archsimd.LoadUint32x4(in[14][off : off+4]))
		} else {
			off := (q - 2) * 4
			r0 = r0.SetLo(archsimd.LoadUint32x4(in[1][off : off+4])).SetHi(archsimd.LoadUint32x4(in[9][off : off+4]))
			r1 = r1.SetLo(archsimd.LoadUint32x4(in[3][off : off+4])).SetHi(archsimd.LoadUint32x4(in[11][off : off+4]))
			r2 = r2.SetLo(archsimd.LoadUint32x4(in[5][off : off+4])).SetHi(archsimd.LoadUint32x4(in[13][off : off+4]))
			r3 = r3.SetLo(archsimd.LoadUint32x4(in[7][off : off+4])).SetHi(archsimd.LoadUint32x4(in[15][off : off+4]))
		}
		storeTransposed4x8AVX2((*[4][8]uint32)(mv[q*4:q*4+4]), r0, r1, r2, r3)
	}
}

func compressParents8OutAVX2WithScratch(out *[8][8]uint32, cvs *[MaxSIMD][8]uint32, key *[8]uint32, flags uint32, sc *avx2Scratch) {
	mv := &sc.mv
	loadTransposed8ParentsAVX2(mv, cvs)

	var zero archsimd.Uint32x8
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
	d := zero
	zero.StoreArray(&sc.d[1])
	archsimd.LoadUint32x8Array(&blockLenVec8).StoreArray(&sc.d[2])
	archsimd.BroadcastUint32x8(flags | FlagParent).StoreArray(&sc.d[3])
	r16 := archsimd.LoadInt8x32Array(&rot16Mask32)
	r8 := &sc.r8

	// Unrolled 7 rounds with compile-time constant &mv[k] offsets.
	// Round 0: 0,1,2,3,4,5,6,7 | 8,9,10,11,12,13,14,15
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[0], &mv[1], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[2], &mv[3], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[4], &mv[5], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[6], &mv[7], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[8], &mv[9], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[12], &mv[13], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[14], &mv[15], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[10], &mv[11], r16, r8)

	// Round 1: 2,6,3,10,7,0,4,13 | 1,11,12,5,9,14,15,8
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[2], &mv[6], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[3], &mv[10], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[7], &mv[0], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[4], &mv[13], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[1], &mv[11], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[9], &mv[14], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[15], &mv[8], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[12], &mv[5], r16, r8)

	// Round 2: 3,4,10,12,13,2,7,14 | 6,5,9,0,11,15,8,1
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[3], &mv[4], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[10], &mv[12], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[13], &mv[2], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[7], &mv[14], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[6], &mv[5], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[11], &mv[15], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[8], &mv[1], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[9], &mv[0], r16, r8)

	// Round 3: 10,7,12,9,14,3,13,15 | 4,0,11,2,5,8,1,6
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[10], &mv[7], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[12], &mv[9], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[14], &mv[3], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[13], &mv[15], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[4], &mv[0], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[5], &mv[8], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[1], &mv[6], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[11], &mv[2], r16, r8)

	// Round 4: 12,13,9,11,15,10,14,8 | 7,2,5,3,0,1,6,4
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[12], &mv[13], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[9], &mv[11], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[15], &mv[10], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[14], &mv[8], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[7], &mv[2], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[0], &mv[1], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[6], &mv[4], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[5], &mv[3], r16, r8)

	// Round 5: 9,14,11,5,8,12,15,1 | 13,3,0,10,2,6,4,7
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[9], &mv[14], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[11], &mv[5], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[8], &mv[12], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[15], &mv[1], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[13], &mv[3], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[2], &mv[6], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[4], &mv[7], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[0], &mv[10], r16, r8)

	// Round 6: 11,15,5,0,1,9,8,6 | 14,10,2,12,3,4,7,13
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[11], &mv[15], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[5], &mv[0], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[1], &mv[9], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[8], &mv[6], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[14], &mv[10], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[3], &mv[4], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[7], &mv[13], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[2], &mv[12], r16, r8)

	o0, o1, o2, o3, o4, o5, o6, o7 := transpose8AVX2(
		v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11),
		v4.Xor(d), v5.Xor(archsimd.LoadUint32x8Array(&sc.d[1])),
		v6.Xor(archsimd.LoadUint32x8Array(&sc.d[2])), v7.Xor(archsimd.LoadUint32x8Array(&sc.d[3])),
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

func reduceFullBufferAVX2WithScratch(buf []byte, key *[8]uint32, counter uint64, flags uint32, sc *avx2Scratch) (left, right [8]uint32) {
	var cvs [MaxSIMD][8]uint32
	compressChunks8AVX2WithScratch((*[8][8]uint32)(cvs[:8]), buf[:8*ChunkSize], key, counter, flags, sc)
	compressChunks8AVX2WithScratch((*[8][8]uint32)(cvs[8:16]), buf[8*ChunkSize:16*ChunkSize], key, counter+8, flags, sc)
	compressParents8OutAVX2WithScratch((*[8][8]uint32)(cvs[:8]), &cvs, key, flags, sc)
	compressParentPair4AVX2((*[2][8]uint32)(cvs[0:2]), (*[4][8]uint32)(cvs[0:4]), key, flags)
	compressParentPair4AVX2((*[2][8]uint32)(cvs[2:4]), (*[4][8]uint32)(cvs[4:8]), key, flags)
	compressParentPair4AVX2((*[2][8]uint32)(cvs[0:2]), (*[4][8]uint32)(cvs[0:4]), key, flags)
	return cvs[0], cvs[1]
}

func compressBufferFullAVX2(buf *[MaxSIMD * ChunkSize]byte, key *[8]uint32, counter uint64, flags uint32) Node {
	sc := avx2ScratchPool.Get().(*avx2Scratch)
	left, right := reduceFullBufferAVX2WithScratch(buf[:], key, counter, flags, sc)
	avx2ScratchPool.Put(sc)
	return ParentNode(left, right, key, flags)
}

func reduceSubtree16ParentsAVX2(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, rootFlags uint32, sc *avx2Scratch) [8]uint32 {
	compressParents8OutAVX2WithScratch(lvl2, lvl3, &IV, 0, sc)
	avx2ScratchPool.Put(sc)
	compressParentPair4AVX2((*[2][8]uint32)(lvl1[0:2]), (*[4][8]uint32)(lvl2[0:4]), &IV, 0)
	compressParentPair4AVX2((*[2][8]uint32)(lvl1[2:4]), (*[4][8]uint32)(lvl2[4:8]), &IV, 0)
	compressParentPair4AVX2(lvl0, lvl1, &IV, 0)
	return compressParentCVAVX(&lvl0[0], &lvl0[1], &IV, rootFlags)
}

func compressSubtree16AVX2(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, counter uint64, rootFlags uint32) [8]uint32 {
	_ = buf[MaxSIMD*ChunkSize-1]
	sc := avx2ScratchPool.Get().(*avx2Scratch)
	compressChunks8AVX2Core((*[8][8]uint32)(lvl3[:8]), buf[:8*ChunkSize], &IV, counter, 0, sc, false)
	compressChunks8AVX2Core((*[8][8]uint32)(lvl3[8:16]), buf[8*ChunkSize:16*ChunkSize], &IV, counter+8, 0, sc, false)
	return reduceSubtree16ParentsAVX2(lvl0, lvl1, lvl2, lvl3, rootFlags, sc)
}

func compressSubtree16CombinedAVX2(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, enc []byte, counter uint64, rootFlags uint32) [8]uint32 {
	_ = enc[BaoCombined16Size-1]
	sc := avx2ScratchPool.Get().(*avx2Scratch)
	compressChunks8AVX2Core((*[8][8]uint32)(lvl3[:8]), enc[256:], &IV, counter, 0, sc, true)
	compressChunks8AVX2Core((*[8][8]uint32)(lvl3[8:16]), enc[8896:], &IV, counter+8, 0, sc, true)
	return reduceSubtree16ParentsAVX2(lvl0, lvl1, lvl2, lvl3, rootFlags, sc)
}

func compressFullBuffersRangeAVX2(cvs [][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	const bufsize = MaxSIMD * ChunkSize
	sc := avx2ScratchPool.Get().(*avx2Scratch)
	var lvl [32][8]uint32
	i := 0
	for i+2 <= len(cvs) {
		b0 := buf[i*bufsize:]
		b1 := buf[(i+1)*bufsize:]
		c0 := counter + uint64(i)*MaxSIMD
		c1 := c0 + MaxSIMD
		compressChunks8AVX2WithScratch((*[8][8]uint32)(lvl[0:8]), b0[:8*ChunkSize], key, c0, flags, sc)
		compressChunks8AVX2WithScratch((*[8][8]uint32)(lvl[8:16]), b0[8*ChunkSize:16*ChunkSize], key, c0+8, flags, sc)
		compressChunks8AVX2WithScratch((*[8][8]uint32)(lvl[16:24]), b1[:8*ChunkSize], key, c1, flags, sc)
		compressChunks8AVX2WithScratch((*[8][8]uint32)(lvl[24:32]), b1[8*ChunkSize:16*ChunkSize], key, c1+8, flags, sc)
		compressParents8OutAVX2WithScratch((*[8][8]uint32)(lvl[0:8]), (*[16][8]uint32)(lvl[0:16]), key, flags, sc)
		compressParents8OutAVX2WithScratch((*[8][8]uint32)(lvl[8:16]), (*[16][8]uint32)(lvl[16:32]), key, flags, sc)
		compressParents8OutAVX2WithScratch((*[8][8]uint32)(lvl[0:8]), (*[16][8]uint32)(lvl[0:16]), key, flags, sc)
		compressParentPair4AVX2((*[2][8]uint32)(lvl[0:2]), (*[4][8]uint32)(lvl[0:4]), key, flags)
		compressParentPair4AVX2((*[2][8]uint32)(lvl[2:4]), (*[4][8]uint32)(lvl[4:8]), key, flags)
		compressParentPair4AVX2((*[2][8]uint32)(cvs[i:i+2]), (*[4][8]uint32)(lvl[0:4]), key, flags)
		i += 2
	}
	for ; i < len(cvs); i++ {
		left, right := reduceFullBufferAVX2WithScratch(buf[i*bufsize:(i+1)*bufsize], key, counter+uint64(i)*MaxSIMD, flags, sc)
		cvs[i] = compressParentCVAVX(&left, &right, key, flags)
	}
	avx2ScratchPool.Put(sc)
}

func sum256FullBufferAVX2(buf []byte) [32]byte {
	sc := avx2ScratchPool.Get().(*avx2Scratch)
	left, right := reduceFullBufferAVX2WithScratch(buf, &IV, 0, 0, sc)
	avx2ScratchPool.Put(sc)
	return sum256ParentAVX(&left, &right)
}

func compressBlocks16AVX2(out *[MaxSIMD * BlockSize]byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32) {
	sc := avx2ScratchPool.Get().(*avx2Scratch)
	for i := range 16 {
		archsimd.BroadcastUint32x8(block[i]).StoreArray(&sc.mv[i])
	}
	for i := range 8 {
		archsimd.BroadcastUint32x8(cv[i]).StoreArray(&sc.cv[i])
	}
	compressBlocks8AVX2WithScratch(out[:512], sc, counter, blockLen, flags)
	compressBlocks8AVX2WithScratch(out[512:], sc, counter+8, blockLen, flags)
	avx2ScratchPool.Put(sc)
}

func compressBlocksRunAVX2(dst []byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32) {
	sc := avx2ScratchPool.Get().(*avx2Scratch)
	for i := range 16 {
		archsimd.BroadcastUint32x8(block[i]).StoreArray(&sc.mv[i])
	}
	for i := range 8 {
		archsimd.BroadcastUint32x8(cv[i]).StoreArray(&sc.cv[i])
	}
	for off := 0; off < len(dst); off += 512 {
		compressBlocks8AVX2WithScratch(dst[off:off+512], sc, counter, blockLen, flags)
		counter += 8
	}
	avx2ScratchPool.Put(sc)
}

func compressBlocks8AVX2WithScratch(out []byte, sc *avx2Scratch, counter uint64, blockLen uint32, flags uint32) {
	_ = out[511]
	mv := &sc.mv
	d, ctrHi := counters8(counter)
	ctrHi.StoreArray(&sc.d[1])
	archsimd.BroadcastUint32x8(blockLen).StoreArray(&sc.d[2])
	archsimd.BroadcastUint32x8(flags).StoreArray(&sc.d[3])

	v0 := archsimd.LoadUint32x8Array(&sc.cv[0])
	v1 := archsimd.LoadUint32x8Array(&sc.cv[1])
	v2 := archsimd.LoadUint32x8Array(&sc.cv[2])
	v3 := archsimd.LoadUint32x8Array(&sc.cv[3])
	v4 := archsimd.LoadUint32x8Array(&sc.cv[4])
	v5 := archsimd.LoadUint32x8Array(&sc.cv[5])
	v6 := archsimd.LoadUint32x8Array(&sc.cv[6])
	v7 := archsimd.LoadUint32x8Array(&sc.cv[7])
	v8 := archsimd.LoadUint32x8Array(&iv0Vec8)
	v9 := archsimd.LoadUint32x8Array(&iv1Vec8)
	v10 := archsimd.LoadUint32x8Array(&iv2Vec8)
	v11 := archsimd.LoadUint32x8Array(&iv3Vec8)

	r16 := archsimd.LoadInt8x32Array(&rot16Mask32)
	r8 := &sc.r8

	// Unrolled 7 rounds with compile-time constant &mv[k] offsets.
	// Round 0: 0,1,2,3,4,5,6,7 | 8,9,10,11,12,13,14,15
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[0], &mv[1], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[2], &mv[3], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[4], &mv[5], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[6], &mv[7], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[8], &mv[9], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[12], &mv[13], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[14], &mv[15], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[10], &mv[11], r16, r8)

	// Round 1: 2,6,3,10,7,0,4,13 | 1,11,12,5,9,14,15,8
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[2], &mv[6], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[3], &mv[10], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[7], &mv[0], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[4], &mv[13], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[1], &mv[11], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[9], &mv[14], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[15], &mv[8], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[12], &mv[5], r16, r8)

	// Round 2: 3,4,10,12,13,2,7,14 | 6,5,9,0,11,15,8,1
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[3], &mv[4], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[10], &mv[12], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[13], &mv[2], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[7], &mv[14], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[6], &mv[5], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[11], &mv[15], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[8], &mv[1], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[9], &mv[0], r16, r8)

	// Round 3: 10,7,12,9,14,3,13,15 | 4,0,11,2,5,8,1,6
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[10], &mv[7], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[12], &mv[9], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[14], &mv[3], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[13], &mv[15], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[4], &mv[0], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[5], &mv[8], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[1], &mv[6], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[11], &mv[2], r16, r8)

	// Round 4: 12,13,9,11,15,10,14,8 | 7,2,5,3,0,1,6,4
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[12], &mv[13], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[9], &mv[11], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[15], &mv[10], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[14], &mv[8], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[7], &mv[2], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[0], &mv[1], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[6], &mv[4], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[5], &mv[3], r16, r8)

	// Round 5: 9,14,11,5,8,12,15,1 | 13,3,0,10,2,6,4,7
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[9], &mv[14], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[11], &mv[5], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[8], &mv[12], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[15], &mv[1], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[13], &mv[3], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[2], &mv[6], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[4], &mv[7], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[0], &mv[10], r16, r8)

	// Round 6: 11,15,5,0,1,9,8,6 | 14,10,2,12,3,4,7,13
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[11], &mv[15], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[5], &mv[0], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[1], &mv[9], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[8], &mv[6], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[14], &mv[10], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[3], &mv[4], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[7], &mv[13], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[2], &mv[12], r16, r8)

	v13 := archsimd.LoadUint32x8Array(&sc.d[1])
	v14 := archsimd.LoadUint32x8Array(&sc.d[2])
	v15 := archsimd.LoadUint32x8Array(&sc.d[3])
	lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7 := transpose8AVX2(
		v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11),
		v4.Xor(d), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15),
	)
	lo0.ReshapeToUint8s().Store(out[0*64:])
	lo1.ReshapeToUint8s().Store(out[1*64:])
	lo2.ReshapeToUint8s().Store(out[2*64:])
	lo3.ReshapeToUint8s().Store(out[3*64:])
	lo4.ReshapeToUint8s().Store(out[4*64:])
	lo5.ReshapeToUint8s().Store(out[5*64:])
	lo6.ReshapeToUint8s().Store(out[6*64:])
	lo7.ReshapeToUint8s().Store(out[7*64:])

	hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7 := transpose8AVX2(
		v8.Xor(archsimd.LoadUint32x8Array(&sc.cv[0])),
		v9.Xor(archsimd.LoadUint32x8Array(&sc.cv[1])),
		v10.Xor(archsimd.LoadUint32x8Array(&sc.cv[2])),
		v11.Xor(archsimd.LoadUint32x8Array(&sc.cv[3])),
		d.Xor(archsimd.LoadUint32x8Array(&sc.cv[4])),
		v13.Xor(archsimd.LoadUint32x8Array(&sc.cv[5])),
		v14.Xor(archsimd.LoadUint32x8Array(&sc.cv[6])),
		v15.Xor(archsimd.LoadUint32x8Array(&sc.cv[7])),
	)
	hi0.ReshapeToUint8s().Store(out[0*64+32:])
	hi1.ReshapeToUint8s().Store(out[1*64+32:])
	hi2.ReshapeToUint8s().Store(out[2*64+32:])
	hi3.ReshapeToUint8s().Store(out[3*64+32:])
	hi4.ReshapeToUint8s().Store(out[4*64+32:])
	hi5.ReshapeToUint8s().Store(out[5*64+32:])
	hi6.ReshapeToUint8s().Store(out[6*64+32:])
	hi7.ReshapeToUint8s().Store(out[7*64+32:])
}
