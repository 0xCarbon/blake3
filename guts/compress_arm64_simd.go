//go:build arm64 && goexperiment.simd

package guts

import (
	"math"
	"simd/archsimd"
)

var (
	seq4NEON      = [4]uint32{0, 1, 2, 3}
	rot16MaskNEON = [16]uint8{2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13}
	rot8MaskNEON  = [16]uint8{1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12}

	// Pre-loaded shift counts for Uint32x4.Shift (single VUSHL instruction on
	// arm64, avoiding Go 1.27's multi-instruction GP->NEON broadcast sequence
	// emitted for ShiftAllRight / ShiftAllLeft / RotateAllRight).
	shiftR12NEON = [4]int32{-12, -12, -12, -12}
	shiftL20NEON = [4]int32{20, 20, 20, 20}
	shiftR7NEON  = [4]int32{-7, -7, -7, -7}
	shiftL25NEON = [4]int32{25, 25, 25, 25}

	iv0Vec4NEON   = [4]uint32{0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667}
	iv1Vec4NEON   = [4]uint32{0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85}
	iv2Vec4NEON   = [4]uint32{0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372}
	iv3Vec4NEON   = [4]uint32{0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A}
	blockLen4NEON = [4]uint32{BlockSize, BlockSize, BlockSize, BlockSize}
)

// On arm64, scalar registers have single-cycle hardware RORW and wider issue
// than NEON for a single node, so single-node paths use zero-spill scalar code.
func compressNode(out *[16]uint32, cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) {
	compressNodeGeneric(out, cv, block, counter, blockLen, flags)
}

func compressChainingValue(cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) [8]uint32 {
	return compressChainingValueGeneric(cv, block, counter, blockLen, flags)
}

func sum256Block(b []byte) [32]byte {
	return sum256BlockGeneric(b)
}

func sum256BlockInto(out *[32]byte, b []byte) {
	sum256BlockIntoGeneric(out, b)
}

func sum256Chunk(b []byte) [32]byte {
	return sum256ChunkGeneric(b)
}

func sum256ChunkInto(out *[32]byte, b []byte) {
	sum256ChunkIntoGeneric(out, b)
}

func sum256Parent(left, right *[8]uint32) [32]byte {
	return sum256ParentGeneric(left, right)
}

func sum256Node(n *Node) [32]byte {
	return sum256NodeGeneric(n)
}

func sum512BlockInto(out *[64]byte, b []byte) {
	sum512BlockIntoGeneric(out, b)
}

func sum512NodeInto(out *[64]byte, n *Node) {
	sum512NodeIntoGeneric(out, n)
}

func sum256Slice(b []byte) [32]byte {
	if len(b) <= ChunkSize {
		return sum256ChunkGeneric(b)
	}
	if len(b) == MaxSIMD*ChunkSize {
		return sum256FullBufferNEON(b)
	}
	return sum256SliceDefault(b)
}

func reduceParents16NEON(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, key *[8]uint32, flags uint32) {
	compressParents4OutNEON((*[4][8]uint32)(lvl2[0:4]), (*[8][8]uint32)(lvl3[0:8]), key, flags)
	compressParents4OutNEON((*[4][8]uint32)(lvl2[4:8]), (*[8][8]uint32)(lvl3[8:16]), key, flags)
	compressParents4OutNEON(lvl1, lvl2, key, flags)
	lvl0[0] = compressParentCVGeneric(&lvl1[0], &lvl1[1], key, flags)
	lvl0[1] = compressParentCVGeneric(&lvl1[2], &lvl1[3], key, flags)
}

func reduceSubtree16NEON(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	compressChunks4SlicesNEON((*[4][8]uint32)(lvl3[0:4]), buf[0*ChunkSize:], buf[1*ChunkSize:], buf[2*ChunkSize:], buf[3*ChunkSize:], key, counter, flags)
	compressChunks4SlicesNEON((*[4][8]uint32)(lvl3[4:8]), buf[4*ChunkSize:], buf[5*ChunkSize:], buf[6*ChunkSize:], buf[7*ChunkSize:], key, counter+4, flags)
	compressChunks4SlicesNEON((*[4][8]uint32)(lvl3[8:12]), buf[8*ChunkSize:], buf[9*ChunkSize:], buf[10*ChunkSize:], buf[11*ChunkSize:], key, counter+8, flags)
	compressChunks4SlicesNEON((*[4][8]uint32)(lvl3[12:16]), buf[12*ChunkSize:], buf[13*ChunkSize:], buf[14*ChunkSize:], buf[15*ChunkSize:], key, counter+12, flags)
	reduceParents16NEON(lvl0, lvl1, lvl2, lvl3, key, flags)
}

func compressSubtree16Combined(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, enc []byte, counter uint64, rootFlags uint32) [8]uint32 {
	_ = enc[BaoCombined16Size-1]
	compressChunks4SlicesNEON((*[4][8]uint32)(lvl3[0:4]), enc[256:], enc[1280:], enc[2368:], enc[3392:], &IV, counter, 0)
	compressChunks4SlicesNEON((*[4][8]uint32)(lvl3[4:8]), enc[4544:], enc[5568:], enc[6656:], enc[7680:], &IV, counter+4, 0)
	compressChunks4SlicesNEON((*[4][8]uint32)(lvl3[8:12]), enc[8896:], enc[9920:], enc[11008:], enc[12032:], &IV, counter+8, 0)
	compressChunks4SlicesNEON((*[4][8]uint32)(lvl3[12:16]), enc[13184:], enc[14208:], enc[15296:], enc[16320:], &IV, counter+12, 0)
	reduceParents16NEON(lvl0, lvl1, lvl2, lvl3, &IV, 0)
	return compressParentCVGeneric(&lvl0[0], &lvl0[1], &IV, rootFlags)
}

func compressFullBuffersRange(cvs [][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	const bufsize = MaxSIMD * ChunkSize
	var lvl3 [16][8]uint32
	var lvl2 [8][8]uint32
	var lvl1 [4][8]uint32
	var lvl0 [2][8]uint32
	for i := range cvs {
		b := buf[i*bufsize : (i+1)*bufsize]
		reduceSubtree16NEON(&lvl0, &lvl1, &lvl2, &lvl3, b, key, counter+uint64(i)*MaxSIMD, flags)
		cvs[i] = compressParentCVGeneric(&lvl0[0], &lvl0[1], key, flags)
	}
}

func compressBufferFull(buf *[MaxSIMD * ChunkSize]byte, key *[8]uint32, counter uint64, flags uint32) Node {
	var lvl3 [16][8]uint32
	var lvl2 [8][8]uint32
	var lvl1 [4][8]uint32
	var lvl0 [2][8]uint32
	reduceSubtree16NEON(&lvl0, &lvl1, &lvl2, &lvl3, buf[:], key, counter, flags)
	return ParentNode(lvl0[0], lvl0[1], key, flags)
}

func sum256FullBufferNEON(b []byte) [32]byte {
	var lvl3 [16][8]uint32
	var lvl2 [8][8]uint32
	var lvl1 [4][8]uint32
	var lvl0 [2][8]uint32
	reduceSubtree16NEON(&lvl0, &lvl1, &lvl2, &lvl3, b, &IV, 0, 0)
	return sum256ParentGeneric(&lvl0[0], &lvl0[1])
}

func compressSubtree16(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, counter uint64, rootFlags uint32) [8]uint32 {
	reduceSubtree16NEON(lvl0, lvl1, lvl2, lvl3, buf, &IV, counter, 0)
	return compressParentCVGeneric(&lvl0[0], &lvl0[1], &IV, rootFlags)
}

func compressChunkBlocks(cv *[8]uint32, blocks []byte, counter uint64, flags uint32) {
	compressChunkBlocksGeneric(cv, blocks, counter, flags)
}

func compressChunks(cvs *[MaxSIMD][8]uint32, buf []byte, n int, key *[8]uint32, counter uint64, flags uint32) {
	for i := 0; i < n; i += 4 {
		rem := n - i
		base := i * ChunkSize
		switch rem {
		case 1:
			cvs[i] = ChainingValue(compressChunk(buf[base:base+ChunkSize], key, counter+uint64(i), flags))
		case 2:
			c0, c1 := buf[base:], buf[base+ChunkSize:]
			compressChunks4SlicesNEON((*[4][8]uint32)(cvs[i:i+4]), c0, c1, c1, c1, key, counter+uint64(i), flags)
		case 3:
			c0, c1, c2 := buf[base:], buf[base+ChunkSize:], buf[base+2*ChunkSize:]
			compressChunks4SlicesNEON((*[4][8]uint32)(cvs[i:i+4]), c0, c1, c2, c2, key, counter+uint64(i), flags)
		default:
			compressChunks4SlicesNEON((*[4][8]uint32)(cvs[i:i+4]), buf[base:], buf[base+ChunkSize:], buf[base+2*ChunkSize:], buf[base+3*ChunkSize:], key, counter+uint64(i), flags)
		}
	}
}

func compressParents(cvs *[MaxSIMD][8]uint32, n int, key *[8]uint32, flags uint32) {
	for i := 0; i < n; i += 4 {
		rem := n - i
		switch rem {
		case 1:
			cvs[i] = compressParentCVGeneric(&cvs[i*2], &cvs[i*2+1], key, flags)
		case 2:
			cvs[i] = compressParentCVGeneric(&cvs[i*2], &cvs[i*2+1], key, flags)
			cvs[i+1] = compressParentCVGeneric(&cvs[i*2+2], &cvs[i*2+3], key, flags)
		default:
			compressParents4OutNEON((*[4][8]uint32)(cvs[i:i+4]), (*[8][8]uint32)(cvs[i*2:i*2+8]), key, flags)
		}
	}
}

func compressBlocks(out *[MaxSIMD * BlockSize]byte, n Node) {
	compressBlocksRunNEON(out[:], &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags)
}

func compressBlocksRun(dst []byte, n *Node) {
	compressBlocksRunNEON(dst, &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags)
}

func counters4NEON(counter uint64) (lo, hi archsimd.Uint32x4) {
	if uint32(counter) <= math.MaxUint32-3 {
		lo = archsimd.BroadcastUint32x4(uint32(counter)).Add(archsimd.LoadUint32x4Array(&seq4NEON))
		hi = archsimd.BroadcastUint32x4(uint32(counter >> 32))
		return lo, hi
	}
	var loArr, hiArr [4]uint32
	for i := range 4 {
		c := counter + uint64(i)
		loArr[i] = uint32(c)
		hiArr[i] = uint32(c >> 32)
	}
	return archsimd.LoadUint32x4Array(&loArr), archsimd.LoadUint32x4Array(&hiArr)
}

func transpose4NEON(r0, r1, r2, r3 archsimd.Uint32x4) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	t0 := r0.InterleaveLo(r1)
	t1 := r0.InterleaveHi(r1)
	t2 := r2.InterleaveLo(r3)
	t3 := r2.InterleaveHi(r3)
	o0 := t0.ReshapeToUint64s().InterleaveLo(t2.ReshapeToUint64s()).ReshapeToUint32s()
	o1 := t0.ReshapeToUint64s().InterleaveHi(t2.ReshapeToUint64s()).ReshapeToUint32s()
	o2 := t1.ReshapeToUint64s().InterleaveLo(t3.ReshapeToUint64s()).ReshapeToUint32s()
	o3 := t1.ReshapeToUint64s().InterleaveHi(t3.ReshapeToUint64s()).ReshapeToUint32s()
	return o0, o1, o2, o3
}

func g4NEON(
	a, b, c, d archsimd.Uint32x4,
	mx, my *[4]uint32,
	r16, r8 archsimd.Uint8x16,
	shR12, shL20, shR7, shL25 archsimd.Int32x4,
) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	a = a.Add(archsimd.LoadUint32x4Array(mx)).Add(b)
	d = d.Xor(a).ReshapeToUint8s().LookupOrZero(r16).ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c)
	b = b.Shift(shR12).Or(b.Shift(shL20))
	a = a.Add(archsimd.LoadUint32x4Array(my)).Add(b)
	d = d.Xor(a).ReshapeToUint8s().LookupOrZero(r8).ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c)
	b = b.Shift(shR7).Or(b.Shift(shL25))
	return a, b, c, d
}

func compressChunks4SlicesNEON(cvs *[4][8]uint32, s0, s1, s2, s3 []byte, key *[8]uint32, counter uint64, flags uint32) {
	b0 := (*[ChunkSize]byte)(s0)
	b1 := (*[ChunkSize]byte)(s1)
	b2 := (*[ChunkSize]byte)(s2)
	b3 := (*[ChunkSize]byte)(s3)

	v0 := archsimd.BroadcastUint32x4(key[0])
	v1 := archsimd.BroadcastUint32x4(key[1])
	v2 := archsimd.BroadcastUint32x4(key[2])
	v3 := archsimd.BroadcastUint32x4(key[3])
	v4 := archsimd.BroadcastUint32x4(key[4])
	v5 := archsimd.BroadcastUint32x4(key[5])
	v6 := archsimd.BroadcastUint32x4(key[6])
	v7 := archsimd.BroadcastUint32x4(key[7])

	ctrLo, ctrHi := counters4NEON(counter)
	r16 := archsimd.LoadUint8x16Array(&rot16MaskNEON)
	r8 := archsimd.LoadUint8x16Array(&rot8MaskNEON)
	shR12 := archsimd.LoadInt32x4Array(&shiftR12NEON)
	shL20 := archsimd.LoadInt32x4Array(&shiftL20NEON)
	shR7 := archsimd.LoadInt32x4Array(&shiftR7NEON)
	shL25 := archsimd.LoadInt32x4Array(&shiftL25NEON)

	var mv [16][4]uint32
	for blk := range 16 {
		base := blk * BlockSize
		for q := range 4 {
			o := base + q*16
			m0, m1, m2, m3 := transpose4NEON(
				archsimd.LoadUint8x16(b0[o:o+16]).ReshapeToUint32s(),
				archsimd.LoadUint8x16(b1[o:o+16]).ReshapeToUint32s(),
				archsimd.LoadUint8x16(b2[o:o+16]).ReshapeToUint32s(),
				archsimd.LoadUint8x16(b3[o:o+16]).ReshapeToUint32s(),
			)
			m0.StoreArray(&mv[q*4+0])
			m1.StoreArray(&mv[q*4+1])
			m2.StoreArray(&mv[q*4+2])
			m3.StoreArray(&mv[q*4+3])
		}
		f := flags
		if blk == 0 {
			f |= FlagChunkStart
		}
		if blk == 15 {
			f |= FlagChunkEnd
		}

		v8 := archsimd.LoadUint32x4Array(&iv0Vec4NEON)
		v9 := archsimd.LoadUint32x4Array(&iv1Vec4NEON)
		v10 := archsimd.LoadUint32x4Array(&iv2Vec4NEON)
		v11 := archsimd.LoadUint32x4Array(&iv3Vec4NEON)
		v12 := ctrLo
		v13 := ctrHi
		v14 := archsimd.LoadUint32x4Array(&blockLen4NEON)
		v15 := archsimd.BroadcastUint32x4(f)

		// Round 0
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[0], &mv[1], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[2], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[4], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[6], &mv[7], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[8], &mv[9], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[10], &mv[11], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[12], &mv[13], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[14], &mv[15], r16, r8, shR12, shL20, shR7, shL25)

		// Round 1
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[2], &mv[6], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[3], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[7], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[4], &mv[13], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[1], &mv[11], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[12], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[9], &mv[14], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[15], &mv[8], r16, r8, shR12, shL20, shR7, shL25)

		// Round 2
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[3], &mv[4], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[10], &mv[12], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[13], &mv[2], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[7], &mv[14], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[6], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[9], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[11], &mv[15], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[8], &mv[1], r16, r8, shR12, shL20, shR7, shL25)

		// Round 3
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[10], &mv[7], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[12], &mv[9], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[14], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[13], &mv[15], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[4], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[11], &mv[2], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[5], &mv[8], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[1], &mv[6], r16, r8, shR12, shL20, shR7, shL25)

		// Round 4
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[12], &mv[13], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[9], &mv[11], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[15], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[14], &mv[8], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[7], &mv[2], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[5], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[0], &mv[1], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[6], &mv[4], r16, r8, shR12, shL20, shR7, shL25)

		// Round 5
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[9], &mv[14], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[11], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[8], &mv[12], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[15], &mv[1], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[13], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[0], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[2], &mv[6], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[4], &mv[7], r16, r8, shR12, shL20, shR7, shL25)

		// Round 6
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[11], &mv[15], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[5], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[1], &mv[9], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[8], &mv[6], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[14], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[2], &mv[12], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[3], &mv[4], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[7], &mv[13], r16, r8, shR12, shL20, shR7, shL25)

		v0 = v0.Xor(v8)
		v1 = v1.Xor(v9)
		v2 = v2.Xor(v10)
		v3 = v3.Xor(v11)
		v4 = v4.Xor(v12)
		v5 = v5.Xor(v13)
		v6 = v6.Xor(v14)
		v7 = v7.Xor(v15)
	}

	o0, o1, o2, o3 := transpose4NEON(v0, v1, v2, v3)
	o0.Store(cvs[0][0:4])
	o1.Store(cvs[1][0:4])
	o2.Store(cvs[2][0:4])
	o3.Store(cvs[3][0:4])
	o4, o5, o6, o7 := transpose4NEON(v4, v5, v6, v7)
	o4.Store(cvs[0][4:8])
	o5.Store(cvs[1][4:8])
	o6.Store(cvs[2][4:8])
	o7.Store(cvs[3][4:8])
}

func compressParents4OutNEON(parents *[4][8]uint32, cvs *[8][8]uint32, key *[8]uint32, flags uint32) {
	var mv [16][4]uint32
	m0, m1, m2, m3 := transpose4NEON(
		archsimd.LoadUint32x4(cvs[0][0:4]),
		archsimd.LoadUint32x4(cvs[2][0:4]),
		archsimd.LoadUint32x4(cvs[4][0:4]),
		archsimd.LoadUint32x4(cvs[6][0:4]),
	)
	m0.StoreArray(&mv[0])
	m1.StoreArray(&mv[1])
	m2.StoreArray(&mv[2])
	m3.StoreArray(&mv[3])

	m0, m1, m2, m3 = transpose4NEON(
		archsimd.LoadUint32x4(cvs[0][4:8]),
		archsimd.LoadUint32x4(cvs[2][4:8]),
		archsimd.LoadUint32x4(cvs[4][4:8]),
		archsimd.LoadUint32x4(cvs[6][4:8]),
	)
	m0.StoreArray(&mv[4])
	m1.StoreArray(&mv[5])
	m2.StoreArray(&mv[6])
	m3.StoreArray(&mv[7])

	m0, m1, m2, m3 = transpose4NEON(
		archsimd.LoadUint32x4(cvs[1][0:4]),
		archsimd.LoadUint32x4(cvs[3][0:4]),
		archsimd.LoadUint32x4(cvs[5][0:4]),
		archsimd.LoadUint32x4(cvs[7][0:4]),
	)
	m0.StoreArray(&mv[8])
	m1.StoreArray(&mv[9])
	m2.StoreArray(&mv[10])
	m3.StoreArray(&mv[11])

	m0, m1, m2, m3 = transpose4NEON(
		archsimd.LoadUint32x4(cvs[1][4:8]),
		archsimd.LoadUint32x4(cvs[3][4:8]),
		archsimd.LoadUint32x4(cvs[5][4:8]),
		archsimd.LoadUint32x4(cvs[7][4:8]),
	)
	m0.StoreArray(&mv[12])
	m1.StoreArray(&mv[13])
	m2.StoreArray(&mv[14])
	m3.StoreArray(&mv[15])

	v0 := archsimd.BroadcastUint32x4(key[0])
	v1 := archsimd.BroadcastUint32x4(key[1])
	v2 := archsimd.BroadcastUint32x4(key[2])
	v3 := archsimd.BroadcastUint32x4(key[3])
	v4 := archsimd.BroadcastUint32x4(key[4])
	v5 := archsimd.BroadcastUint32x4(key[5])
	v6 := archsimd.BroadcastUint32x4(key[6])
	v7 := archsimd.BroadcastUint32x4(key[7])
	v8 := archsimd.LoadUint32x4Array(&iv0Vec4NEON)
	v9 := archsimd.LoadUint32x4Array(&iv1Vec4NEON)
	v10 := archsimd.LoadUint32x4Array(&iv2Vec4NEON)
	v11 := archsimd.LoadUint32x4Array(&iv3Vec4NEON)
	var v12, v13 archsimd.Uint32x4
	v14 := archsimd.LoadUint32x4Array(&blockLen4NEON)
	v15 := archsimd.BroadcastUint32x4(flags | FlagParent)

	r16 := archsimd.LoadUint8x16Array(&rot16MaskNEON)
	r8 := archsimd.LoadUint8x16Array(&rot8MaskNEON)
	shR12 := archsimd.LoadInt32x4Array(&shiftR12NEON)
	shL20 := archsimd.LoadInt32x4Array(&shiftL20NEON)
	shR7 := archsimd.LoadInt32x4Array(&shiftR7NEON)
	shL25 := archsimd.LoadInt32x4Array(&shiftL25NEON)

	// Round 0
	v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[0], &mv[1], r16, r8, shR12, shL20, shR7, shL25)
	v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[2], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
	v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[4], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
	v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[6], &mv[7], r16, r8, shR12, shL20, shR7, shL25)
	v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[8], &mv[9], r16, r8, shR12, shL20, shR7, shL25)
	v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[10], &mv[11], r16, r8, shR12, shL20, shR7, shL25)
	v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[12], &mv[13], r16, r8, shR12, shL20, shR7, shL25)
	v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[14], &mv[15], r16, r8, shR12, shL20, shR7, shL25)

	// Round 1
	v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[2], &mv[6], r16, r8, shR12, shL20, shR7, shL25)
	v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[3], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
	v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[7], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
	v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[4], &mv[13], r16, r8, shR12, shL20, shR7, shL25)
	v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[1], &mv[11], r16, r8, shR12, shL20, shR7, shL25)
	v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[12], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
	v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[9], &mv[14], r16, r8, shR12, shL20, shR7, shL25)
	v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[15], &mv[8], r16, r8, shR12, shL20, shR7, shL25)

	// Round 2
	v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[3], &mv[4], r16, r8, shR12, shL20, shR7, shL25)
	v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[10], &mv[12], r16, r8, shR12, shL20, shR7, shL25)
	v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[13], &mv[2], r16, r8, shR12, shL20, shR7, shL25)
	v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[7], &mv[14], r16, r8, shR12, shL20, shR7, shL25)
	v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[6], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
	v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[9], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
	v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[11], &mv[15], r16, r8, shR12, shL20, shR7, shL25)
	v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[8], &mv[1], r16, r8, shR12, shL20, shR7, shL25)

	// Round 3
	v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[10], &mv[7], r16, r8, shR12, shL20, shR7, shL25)
	v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[12], &mv[9], r16, r8, shR12, shL20, shR7, shL25)
	v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[14], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
	v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[13], &mv[15], r16, r8, shR12, shL20, shR7, shL25)
	v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[4], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
	v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[11], &mv[2], r16, r8, shR12, shL20, shR7, shL25)
	v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[5], &mv[8], r16, r8, shR12, shL20, shR7, shL25)
	v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[1], &mv[6], r16, r8, shR12, shL20, shR7, shL25)

	// Round 4
	v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[12], &mv[13], r16, r8, shR12, shL20, shR7, shL25)
	v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[9], &mv[11], r16, r8, shR12, shL20, shR7, shL25)
	v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[15], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
	v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[14], &mv[8], r16, r8, shR12, shL20, shR7, shL25)
	v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[7], &mv[2], r16, r8, shR12, shL20, shR7, shL25)
	v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[5], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
	v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[0], &mv[1], r16, r8, shR12, shL20, shR7, shL25)
	v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[6], &mv[4], r16, r8, shR12, shL20, shR7, shL25)

	// Round 5
	v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[9], &mv[14], r16, r8, shR12, shL20, shR7, shL25)
	v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[11], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
	v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[8], &mv[12], r16, r8, shR12, shL20, shR7, shL25)
	v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[15], &mv[1], r16, r8, shR12, shL20, shR7, shL25)
	v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[13], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
	v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[0], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
	v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[2], &mv[6], r16, r8, shR12, shL20, shR7, shL25)
	v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[4], &mv[7], r16, r8, shR12, shL20, shR7, shL25)

	// Round 6
	v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[11], &mv[15], r16, r8, shR12, shL20, shR7, shL25)
	v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[5], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
	v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[1], &mv[9], r16, r8, shR12, shL20, shR7, shL25)
	v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[8], &mv[6], r16, r8, shR12, shL20, shR7, shL25)
	v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[14], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
	v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[2], &mv[12], r16, r8, shR12, shL20, shR7, shL25)
	v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[3], &mv[4], r16, r8, shR12, shL20, shR7, shL25)
	v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[7], &mv[13], r16, r8, shR12, shL20, shR7, shL25)

	o0, o1, o2, o3 := transpose4NEON(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
	o0.Store(parents[0][0:4])
	o1.Store(parents[1][0:4])
	o2.Store(parents[2][0:4])
	o3.Store(parents[3][0:4])
	o4, o5, o6, o7 := transpose4NEON(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
	o4.Store(parents[0][4:8])
	o5.Store(parents[1][4:8])
	o6.Store(parents[2][4:8])
	o7.Store(parents[3][4:8])
}

func compressBlocksRunNEON(dst []byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32) {
	var mv [16][4]uint32
	for i := range 16 {
		archsimd.BroadcastUint32x4(block[i]).StoreArray(&mv[i])
	}
	var cvVec [8][4]uint32
	for i := range 8 {
		archsimd.BroadcastUint32x4(cv[i]).StoreArray(&cvVec[i])
	}
	r16 := archsimd.LoadUint8x16Array(&rot16MaskNEON)
	r8 := archsimd.LoadUint8x16Array(&rot8MaskNEON)
	shR12 := archsimd.LoadInt32x4Array(&shiftR12NEON)
	shL20 := archsimd.LoadInt32x4Array(&shiftL20NEON)
	shR7 := archsimd.LoadInt32x4Array(&shiftR7NEON)
	shL25 := archsimd.LoadInt32x4Array(&shiftL25NEON)

	for off := 0; off < len(dst); off += 4 * BlockSize {
		out := dst[off : off+4*BlockSize]
		_ = out[255]
		v0 := archsimd.LoadUint32x4Array(&cvVec[0])
		v1 := archsimd.LoadUint32x4Array(&cvVec[1])
		v2 := archsimd.LoadUint32x4Array(&cvVec[2])
		v3 := archsimd.LoadUint32x4Array(&cvVec[3])
		v4 := archsimd.LoadUint32x4Array(&cvVec[4])
		v5 := archsimd.LoadUint32x4Array(&cvVec[5])
		v6 := archsimd.LoadUint32x4Array(&cvVec[6])
		v7 := archsimd.LoadUint32x4Array(&cvVec[7])
		v8 := archsimd.LoadUint32x4Array(&iv0Vec4NEON)
		v9 := archsimd.LoadUint32x4Array(&iv1Vec4NEON)
		v10 := archsimd.LoadUint32x4Array(&iv2Vec4NEON)
		v11 := archsimd.LoadUint32x4Array(&iv3Vec4NEON)
		v12, v13 := counters4NEON(counter)
		v14 := archsimd.BroadcastUint32x4(blockLen)
		v15 := archsimd.BroadcastUint32x4(flags)

		// Round 0
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[0], &mv[1], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[2], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[4], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[6], &mv[7], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[8], &mv[9], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[10], &mv[11], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[12], &mv[13], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[14], &mv[15], r16, r8, shR12, shL20, shR7, shL25)

		// Round 1
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[2], &mv[6], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[3], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[7], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[4], &mv[13], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[1], &mv[11], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[12], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[9], &mv[14], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[15], &mv[8], r16, r8, shR12, shL20, shR7, shL25)

		// Round 2
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[3], &mv[4], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[10], &mv[12], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[13], &mv[2], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[7], &mv[14], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[6], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[9], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[11], &mv[15], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[8], &mv[1], r16, r8, shR12, shL20, shR7, shL25)

		// Round 3
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[10], &mv[7], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[12], &mv[9], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[14], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[13], &mv[15], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[4], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[11], &mv[2], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[5], &mv[8], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[1], &mv[6], r16, r8, shR12, shL20, shR7, shL25)

		// Round 4
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[12], &mv[13], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[9], &mv[11], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[15], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[14], &mv[8], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[7], &mv[2], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[5], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[0], &mv[1], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[6], &mv[4], r16, r8, shR12, shL20, shR7, shL25)

		// Round 5
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[9], &mv[14], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[11], &mv[5], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[8], &mv[12], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[15], &mv[1], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[13], &mv[3], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[0], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[2], &mv[6], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[4], &mv[7], r16, r8, shR12, shL20, shR7, shL25)

		// Round 6
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[11], &mv[15], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[5], &mv[0], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[1], &mv[9], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[8], &mv[6], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[14], &mv[10], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[2], &mv[12], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[3], &mv[4], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[7], &mv[13], r16, r8, shR12, shL20, shR7, shL25)

		o0, o1, o2, o3 := transpose4NEON(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
		o0.ReshapeToUint8s().Store(out[0*64:])
		o1.ReshapeToUint8s().Store(out[1*64:])
		o2.ReshapeToUint8s().Store(out[2*64:])
		o3.ReshapeToUint8s().Store(out[3*64:])
		o0, o1, o2, o3 = transpose4NEON(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
		o0.ReshapeToUint8s().Store(out[0*64+16:])
		o1.ReshapeToUint8s().Store(out[1*64+16:])
		o2.ReshapeToUint8s().Store(out[2*64+16:])
		o3.ReshapeToUint8s().Store(out[3*64+16:])
		o0, o1, o2, o3 = transpose4NEON(
			v8.Xor(archsimd.LoadUint32x4Array(&cvVec[0])),
			v9.Xor(archsimd.LoadUint32x4Array(&cvVec[1])),
			v10.Xor(archsimd.LoadUint32x4Array(&cvVec[2])),
			v11.Xor(archsimd.LoadUint32x4Array(&cvVec[3])),
		)
		o0.ReshapeToUint8s().Store(out[0*64+32:])
		o1.ReshapeToUint8s().Store(out[1*64+32:])
		o2.ReshapeToUint8s().Store(out[2*64+32:])
		o3.ReshapeToUint8s().Store(out[3*64+32:])
		o0, o1, o2, o3 = transpose4NEON(
			v12.Xor(archsimd.LoadUint32x4Array(&cvVec[4])),
			v13.Xor(archsimd.LoadUint32x4Array(&cvVec[5])),
			v14.Xor(archsimd.LoadUint32x4Array(&cvVec[6])),
			v15.Xor(archsimd.LoadUint32x4Array(&cvVec[7])),
		)
		o0.ReshapeToUint8s().Store(out[0*64+48:])
		o1.ReshapeToUint8s().Store(out[1*64+48:])
		o2.ReshapeToUint8s().Store(out[2*64+48:])
		o3.ReshapeToUint8s().Store(out[3*64+48:])
		counter += 4
	}
}
