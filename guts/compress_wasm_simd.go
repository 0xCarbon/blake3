//go:build wasm && goexperiment.simd

package guts

import (
	"math"
	"simd/archsimd"
)

var (
	seq4Wasm      = [4]uint32{0, 1, 2, 3}
	rot16MaskWasm = [16]int8{2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13}
	rot8MaskWasm  = [16]int8{1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12}

	// Byte-swizzle masks for pure SIMD128 4x4 uint32 transpose via i8x16.swizzle.
	// Index 16 is out of range (0..15) so LookupOrZero emits zero bytes cleanly.
	swzEvenLoWasm = [16]int8{0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16}
	swzOddLoWasm  = [16]int8{16, 16, 16, 16, 0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7}
	swzEvenHiWasm = [16]int8{8, 9, 10, 11, 16, 16, 16, 16, 12, 13, 14, 15, 16, 16, 16, 16}
	swzOddHiWasm  = [16]int8{16, 16, 16, 16, 8, 9, 10, 11, 16, 16, 16, 16, 12, 13, 14, 15}
	swzLo64LWasm  = [16]int8{0, 1, 2, 3, 4, 5, 6, 7, 16, 16, 16, 16, 16, 16, 16, 16}
	swzLo64RWasm  = [16]int8{16, 16, 16, 16, 16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7}
	swzHi64LWasm  = [16]int8{8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 16, 16, 16, 16, 16, 16}
	swzHi64RWasm  = [16]int8{16, 16, 16, 16, 16, 16, 16, 16, 8, 9, 10, 11, 12, 13, 14, 15}

	iv0Vec4Wasm   = [4]uint32{0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667}
	iv1Vec4Wasm   = [4]uint32{0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85}
	iv2Vec4Wasm   = [4]uint32{0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372}
	iv3Vec4Wasm   = [4]uint32{0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A}
	blockLen4Wasm = [4]uint32{BlockSize, BlockSize, BlockSize, BlockSize}
)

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
		return sum256FullBufferWasm(b)
	}
	return sum256SliceDefault(b)
}

func reduceParents16Wasm(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, key *[8]uint32, flags uint32) {
	compressParents4OutWasm((*[4][8]uint32)(lvl2[0:4]), (*[8][8]uint32)(lvl3[0:8]), key, flags)
	compressParents4OutWasm((*[4][8]uint32)(lvl2[4:8]), (*[8][8]uint32)(lvl3[8:16]), key, flags)
	compressParents4OutWasm(lvl1, lvl2, key, flags)
	lvl0[0] = compressParentCVGeneric(&lvl1[0], &lvl1[1], key, flags)
	lvl0[1] = compressParentCVGeneric(&lvl1[2], &lvl1[3], key, flags)
}

func reduceSubtree16Wasm(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	compressChunks4SlicesWasm((*[4][8]uint32)(lvl3[0:4]), buf[0*ChunkSize:], buf[1*ChunkSize:], buf[2*ChunkSize:], buf[3*ChunkSize:], key, counter, flags)
	compressChunks4SlicesWasm((*[4][8]uint32)(lvl3[4:8]), buf[4*ChunkSize:], buf[5*ChunkSize:], buf[6*ChunkSize:], buf[7*ChunkSize:], key, counter+4, flags)
	compressChunks4SlicesWasm((*[4][8]uint32)(lvl3[8:12]), buf[8*ChunkSize:], buf[9*ChunkSize:], buf[10*ChunkSize:], buf[11*ChunkSize:], key, counter+8, flags)
	compressChunks4SlicesWasm((*[4][8]uint32)(lvl3[12:16]), buf[12*ChunkSize:], buf[13*ChunkSize:], buf[14*ChunkSize:], buf[15*ChunkSize:], key, counter+12, flags)
	reduceParents16Wasm(lvl0, lvl1, lvl2, lvl3, key, flags)
}

func compressSubtree16Combined(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, enc []byte, counter uint64, rootFlags uint32) [8]uint32 {
	_ = enc[BaoCombined16Size-1]
	compressChunks4SlicesWasm((*[4][8]uint32)(lvl3[0:4]), enc[256:], enc[1280:], enc[2368:], enc[3392:], &IV, counter, 0)
	compressChunks4SlicesWasm((*[4][8]uint32)(lvl3[4:8]), enc[4544:], enc[5568:], enc[6656:], enc[7680:], &IV, counter+4, 0)
	compressChunks4SlicesWasm((*[4][8]uint32)(lvl3[8:12]), enc[8896:], enc[9920:], enc[11008:], enc[12032:], &IV, counter+8, 0)
	compressChunks4SlicesWasm((*[4][8]uint32)(lvl3[12:16]), enc[13184:], enc[14208:], enc[15296:], enc[16320:], &IV, counter+12, 0)
	reduceParents16Wasm(lvl0, lvl1, lvl2, lvl3, &IV, 0)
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
		reduceSubtree16Wasm(&lvl0, &lvl1, &lvl2, &lvl3, b, key, counter+uint64(i)*MaxSIMD, flags)
		cvs[i] = compressParentCVGeneric(&lvl0[0], &lvl0[1], key, flags)
	}
}

func compressBufferFull(buf *[MaxSIMD * ChunkSize]byte, key *[8]uint32, counter uint64, flags uint32) Node {
	var lvl3 [16][8]uint32
	var lvl2 [8][8]uint32
	var lvl1 [4][8]uint32
	var lvl0 [2][8]uint32
	reduceSubtree16Wasm(&lvl0, &lvl1, &lvl2, &lvl3, buf[:], key, counter, flags)
	return ParentNode(lvl0[0], lvl0[1], key, flags)
}

func sum256FullBufferWasm(b []byte) [32]byte {
	var lvl3 [16][8]uint32
	var lvl2 [8][8]uint32
	var lvl1 [4][8]uint32
	var lvl0 [2][8]uint32
	reduceSubtree16Wasm(&lvl0, &lvl1, &lvl2, &lvl3, b, &IV, 0, 0)
	return sum256ParentGeneric(&lvl0[0], &lvl0[1])
}

func compressSubtree16(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, counter uint64, rootFlags uint32) [8]uint32 {
	reduceSubtree16Wasm(lvl0, lvl1, lvl2, lvl3, buf, &IV, counter, 0)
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
			compressChunks4SlicesWasm((*[4][8]uint32)(cvs[i:i+4]), c0, c1, c1, c1, key, counter+uint64(i), flags)
		case 3:
			c0, c1, c2 := buf[base:], buf[base+ChunkSize:], buf[base+2*ChunkSize:]
			compressChunks4SlicesWasm((*[4][8]uint32)(cvs[i:i+4]), c0, c1, c2, c2, key, counter+uint64(i), flags)
		default:
			compressChunks4SlicesWasm((*[4][8]uint32)(cvs[i:i+4]), buf[base:], buf[base+ChunkSize:], buf[base+2*ChunkSize:], buf[base+3*ChunkSize:], key, counter+uint64(i), flags)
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
			compressParents4OutWasm((*[4][8]uint32)(cvs[i:i+4]), (*[8][8]uint32)(cvs[i*2:i*2+8]), key, flags)
		}
	}
}

func compressBlocks(out *[MaxSIMD * BlockSize]byte, n Node) {
	compressBlocksRunWasm(out[:], &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags)
}

func compressBlocksRun(dst []byte, n *Node) {
	compressBlocksRunWasm(dst, &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags)
}

func counters4Wasm(counter uint64) (lo, hi archsimd.Uint32x4) {
	if uint32(counter) <= math.MaxUint32-3 {
		lo = archsimd.BroadcastUint32x4(uint32(counter)).Add(archsimd.LoadUint32x4Array(&seq4Wasm))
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

func transpose4Wasm(r0, r1, r2, r3 archsimd.Uint32x4) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	b0 := r0.ReshapeToUint8s().BitsToInt8()
	b1 := r1.ReshapeToUint8s().BitsToInt8()
	b2 := r2.ReshapeToUint8s().BitsToInt8()
	b3 := r3.ReshapeToUint8s().BitsToInt8()

	evenLo := archsimd.LoadInt8x16Array(&swzEvenLoWasm)
	oddLo := archsimd.LoadInt8x16Array(&swzOddLoWasm)
	evenHi := archsimd.LoadInt8x16Array(&swzEvenHiWasm)
	oddHi := archsimd.LoadInt8x16Array(&swzOddHiWasm)
	lo64L := archsimd.LoadInt8x16Array(&swzLo64LWasm)
	lo64R := archsimd.LoadInt8x16Array(&swzLo64RWasm)
	hi64L := archsimd.LoadInt8x16Array(&swzHi64LWasm)
	hi64R := archsimd.LoadInt8x16Array(&swzHi64RWasm)

	t0 := b0.LookupOrZero(evenLo).Or(b1.LookupOrZero(oddLo))
	t1 := b0.LookupOrZero(evenHi).Or(b1.LookupOrZero(oddHi))
	t2 := b2.LookupOrZero(evenLo).Or(b3.LookupOrZero(oddLo))
	t3 := b2.LookupOrZero(evenHi).Or(b3.LookupOrZero(oddHi))

	o0 := t0.LookupOrZero(lo64L).Or(t2.LookupOrZero(lo64R)).ToBits().ReshapeToUint32s()
	o1 := t0.LookupOrZero(hi64L).Or(t2.LookupOrZero(hi64R)).ToBits().ReshapeToUint32s()
	o2 := t1.LookupOrZero(lo64L).Or(t3.LookupOrZero(lo64R)).ToBits().ReshapeToUint32s()
	o3 := t1.LookupOrZero(hi64L).Or(t3.LookupOrZero(hi64R)).ToBits().ReshapeToUint32s()
	return o0, o1, o2, o3
}

func g4Wasm(a, b, c, d archsimd.Uint32x4, mx, my *[4]uint32, r16, r8 archsimd.Int8x16) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	a = a.Add(archsimd.LoadUint32x4Array(mx)).Add(b)
	d = d.Xor(a).ReshapeToUint8s().BitsToInt8().LookupOrZero(r16).ToBits().ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c).RotateAllRight(12)
	a = a.Add(archsimd.LoadUint32x4Array(my)).Add(b)
	d = d.Xor(a).ReshapeToUint8s().BitsToInt8().LookupOrZero(r8).ToBits().ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c).RotateAllRight(7)
	return a, b, c, d
}

func compressChunks4SlicesWasm(cvs *[4][8]uint32, s0, s1, s2, s3 []byte, key *[8]uint32, counter uint64, flags uint32) {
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

	ctrLo, ctrHi := counters4Wasm(counter)
	r16 := archsimd.LoadInt8x16Array(&rot16MaskWasm)
	r8 := archsimd.LoadInt8x16Array(&rot8MaskWasm)

	var mv [16][4]uint32
	for blk := range 16 {
		base := blk * BlockSize
		for q := range 4 {
			o := base + q*16
			m0, m1, m2, m3 := transpose4Wasm(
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

		v8 := archsimd.LoadUint32x4Array(&iv0Vec4Wasm)
		v9 := archsimd.LoadUint32x4Array(&iv1Vec4Wasm)
		v10 := archsimd.LoadUint32x4Array(&iv2Vec4Wasm)
		v11 := archsimd.LoadUint32x4Array(&iv3Vec4Wasm)
		v12 := ctrLo
		v13 := ctrHi
		v14 := archsimd.LoadUint32x4Array(&blockLen4Wasm)
		v15 := archsimd.BroadcastUint32x4(f)

		// Round 0
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[0], &mv[1], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[2], &mv[3], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[4], &mv[5], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[6], &mv[7], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[8], &mv[9], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[10], &mv[11], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[12], &mv[13], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[14], &mv[15], r16, r8)

		// Round 1
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[2], &mv[6], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[3], &mv[10], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[7], &mv[0], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[4], &mv[13], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[1], &mv[11], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[12], &mv[5], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[9], &mv[14], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[15], &mv[8], r16, r8)

		// Round 2
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[3], &mv[4], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[10], &mv[12], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[13], &mv[2], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[7], &mv[14], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[6], &mv[5], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[9], &mv[0], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[11], &mv[15], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[8], &mv[1], r16, r8)

		// Round 3
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[10], &mv[7], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[12], &mv[9], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[14], &mv[3], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[13], &mv[15], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[4], &mv[0], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[11], &mv[2], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[5], &mv[8], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[1], &mv[6], r16, r8)

		// Round 4
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[12], &mv[13], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[9], &mv[11], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[15], &mv[10], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[14], &mv[8], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[7], &mv[2], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[5], &mv[3], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[0], &mv[1], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[6], &mv[4], r16, r8)

		// Round 5
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[9], &mv[14], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[11], &mv[5], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[8], &mv[12], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[15], &mv[1], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[13], &mv[3], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[0], &mv[10], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[2], &mv[6], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[4], &mv[7], r16, r8)

		// Round 6
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[11], &mv[15], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[5], &mv[0], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[1], &mv[9], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[8], &mv[6], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[14], &mv[10], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[2], &mv[12], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[3], &mv[4], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[7], &mv[13], r16, r8)

		v0 = v0.Xor(v8)
		v1 = v1.Xor(v9)
		v2 = v2.Xor(v10)
		v3 = v3.Xor(v11)
		v4 = v4.Xor(v12)
		v5 = v5.Xor(v13)
		v6 = v6.Xor(v14)
		v7 = v7.Xor(v15)
	}

	r0, r1, r2, r3 := transpose4Wasm(v0, v1, v2, v3)
	r0.Store(cvs[0][0:4])
	r1.Store(cvs[1][0:4])
	r2.Store(cvs[2][0:4])
	r3.Store(cvs[3][0:4])
	r4, r5, r6, r7 := transpose4Wasm(v4, v5, v6, v7)
	r4.Store(cvs[0][4:8])
	r5.Store(cvs[1][4:8])
	r6.Store(cvs[2][4:8])
	r7.Store(cvs[3][4:8])
}

func compressParents4OutWasm(parents *[4][8]uint32, cvs *[8][8]uint32, key *[8]uint32, flags uint32) {
	var mv [16][4]uint32
	m0, m1, m2, m3 := transpose4Wasm(
		archsimd.LoadUint32x4(cvs[0][0:4]),
		archsimd.LoadUint32x4(cvs[2][0:4]),
		archsimd.LoadUint32x4(cvs[4][0:4]),
		archsimd.LoadUint32x4(cvs[6][0:4]),
	)
	m0.StoreArray(&mv[0])
	m1.StoreArray(&mv[1])
	m2.StoreArray(&mv[2])
	m3.StoreArray(&mv[3])
	m0, m1, m2, m3 = transpose4Wasm(
		archsimd.LoadUint32x4(cvs[0][4:8]),
		archsimd.LoadUint32x4(cvs[2][4:8]),
		archsimd.LoadUint32x4(cvs[4][4:8]),
		archsimd.LoadUint32x4(cvs[6][4:8]),
	)
	m0.StoreArray(&mv[4])
	m1.StoreArray(&mv[5])
	m2.StoreArray(&mv[6])
	m3.StoreArray(&mv[7])
	m0, m1, m2, m3 = transpose4Wasm(
		archsimd.LoadUint32x4(cvs[1][0:4]),
		archsimd.LoadUint32x4(cvs[3][0:4]),
		archsimd.LoadUint32x4(cvs[5][0:4]),
		archsimd.LoadUint32x4(cvs[7][0:4]),
	)
	m0.StoreArray(&mv[8])
	m1.StoreArray(&mv[9])
	m2.StoreArray(&mv[10])
	m3.StoreArray(&mv[11])
	m0, m1, m2, m3 = transpose4Wasm(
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
	v8 := archsimd.LoadUint32x4Array(&iv0Vec4Wasm)
	v9 := archsimd.LoadUint32x4Array(&iv1Vec4Wasm)
	v10 := archsimd.LoadUint32x4Array(&iv2Vec4Wasm)
	v11 := archsimd.LoadUint32x4Array(&iv3Vec4Wasm)
	var v12, v13 archsimd.Uint32x4
	v14 := archsimd.LoadUint32x4Array(&blockLen4Wasm)
	v15 := archsimd.BroadcastUint32x4(flags | FlagParent)
	r16 := archsimd.LoadInt8x16Array(&rot16MaskWasm)
	r8 := archsimd.LoadInt8x16Array(&rot8MaskWasm)

	// Round 0
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[0], &mv[1], r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[2], &mv[3], r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[4], &mv[5], r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[6], &mv[7], r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[8], &mv[9], r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[10], &mv[11], r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[12], &mv[13], r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[14], &mv[15], r16, r8)

	// Round 1
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[2], &mv[6], r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[3], &mv[10], r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[7], &mv[0], r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[4], &mv[13], r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[1], &mv[11], r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[12], &mv[5], r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[9], &mv[14], r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[15], &mv[8], r16, r8)

	// Round 2
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[3], &mv[4], r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[10], &mv[12], r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[13], &mv[2], r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[7], &mv[14], r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[6], &mv[5], r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[9], &mv[0], r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[11], &mv[15], r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[8], &mv[1], r16, r8)

	// Round 3
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[10], &mv[7], r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[12], &mv[9], r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[14], &mv[3], r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[13], &mv[15], r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[4], &mv[0], r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[11], &mv[2], r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[5], &mv[8], r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[1], &mv[6], r16, r8)

	// Round 4
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[12], &mv[13], r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[9], &mv[11], r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[15], &mv[10], r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[14], &mv[8], r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[7], &mv[2], r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[5], &mv[3], r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[0], &mv[1], r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[6], &mv[4], r16, r8)

	// Round 5
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[9], &mv[14], r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[11], &mv[5], r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[8], &mv[12], r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[15], &mv[1], r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[13], &mv[3], r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[0], &mv[10], r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[2], &mv[6], r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[4], &mv[7], r16, r8)

	// Round 6
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[11], &mv[15], r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[5], &mv[0], r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[1], &mv[9], r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[8], &mv[6], r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[14], &mv[10], r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[2], &mv[12], r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[3], &mv[4], r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[7], &mv[13], r16, r8)

	r0, r1, r2, r3 := transpose4Wasm(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
	r0.Store(parents[0][0:4])
	r1.Store(parents[1][0:4])
	r2.Store(parents[2][0:4])
	r3.Store(parents[3][0:4])
	r4, r5, r6, r7 := transpose4Wasm(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
	r4.Store(parents[0][4:8])
	r5.Store(parents[1][4:8])
	r6.Store(parents[2][4:8])
	r7.Store(parents[3][4:8])
}

func compressBlocksRunWasm(dst []byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32) {
	var mv [16][4]uint32
	for i := range 16 {
		archsimd.BroadcastUint32x4(block[i]).StoreArray(&mv[i])
	}
	cv0 := archsimd.BroadcastUint32x4(cv[0])
	cv1 := archsimd.BroadcastUint32x4(cv[1])
	cv2 := archsimd.BroadcastUint32x4(cv[2])
	cv3 := archsimd.BroadcastUint32x4(cv[3])
	cv4 := archsimd.BroadcastUint32x4(cv[4])
	cv5 := archsimd.BroadcastUint32x4(cv[5])
	cv6 := archsimd.BroadcastUint32x4(cv[6])
	cv7 := archsimd.BroadcastUint32x4(cv[7])
	blVec := archsimd.BroadcastUint32x4(blockLen)
	flVec := archsimd.BroadcastUint32x4(flags)
	r16 := archsimd.LoadInt8x16Array(&rot16MaskWasm)
	r8 := archsimd.LoadInt8x16Array(&rot8MaskWasm)

	for off := 0; off < len(dst); off += 4 * BlockSize {
		out := dst[off : off+4*BlockSize]
		_ = out[255]
		v0, v1, v2, v3, v4, v5, v6, v7 := cv0, cv1, cv2, cv3, cv4, cv5, cv6, cv7
		v8 := archsimd.LoadUint32x4Array(&iv0Vec4Wasm)
		v9 := archsimd.LoadUint32x4Array(&iv1Vec4Wasm)
		v10 := archsimd.LoadUint32x4Array(&iv2Vec4Wasm)
		v11 := archsimd.LoadUint32x4Array(&iv3Vec4Wasm)
		v12, v13 := counters4Wasm(counter)
		v14 := blVec
		v15 := flVec

		// Round 0
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[0], &mv[1], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[2], &mv[3], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[4], &mv[5], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[6], &mv[7], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[8], &mv[9], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[10], &mv[11], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[12], &mv[13], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[14], &mv[15], r16, r8)

		// Round 1
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[2], &mv[6], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[3], &mv[10], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[7], &mv[0], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[4], &mv[13], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[1], &mv[11], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[12], &mv[5], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[9], &mv[14], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[15], &mv[8], r16, r8)

		// Round 2
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[3], &mv[4], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[10], &mv[12], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[13], &mv[2], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[7], &mv[14], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[6], &mv[5], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[9], &mv[0], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[11], &mv[15], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[8], &mv[1], r16, r8)

		// Round 3
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[10], &mv[7], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[12], &mv[9], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[14], &mv[3], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[13], &mv[15], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[4], &mv[0], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[11], &mv[2], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[5], &mv[8], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[1], &mv[6], r16, r8)

		// Round 4
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[12], &mv[13], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[9], &mv[11], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[15], &mv[10], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[14], &mv[8], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[7], &mv[2], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[5], &mv[3], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[0], &mv[1], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[6], &mv[4], r16, r8)

		// Round 5
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[9], &mv[14], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[11], &mv[5], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[8], &mv[12], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[15], &mv[1], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[13], &mv[3], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[0], &mv[10], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[2], &mv[6], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[4], &mv[7], r16, r8)

		// Round 6
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, &mv[11], &mv[15], r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, &mv[5], &mv[0], r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, &mv[1], &mv[9], r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, &mv[8], &mv[6], r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, &mv[14], &mv[10], r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, &mv[2], &mv[12], r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, &mv[3], &mv[4], r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, &mv[7], &mv[13], r16, r8)

		r0, r1, r2, r3 := transpose4Wasm(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
		r0.ReshapeToUint8s().Store(out[0*64:])
		r1.ReshapeToUint8s().Store(out[1*64:])
		r2.ReshapeToUint8s().Store(out[2*64:])
		r3.ReshapeToUint8s().Store(out[3*64:])
		r0, r1, r2, r3 = transpose4Wasm(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
		r0.ReshapeToUint8s().Store(out[0*64+16:])
		r1.ReshapeToUint8s().Store(out[1*64+16:])
		r2.ReshapeToUint8s().Store(out[2*64+16:])
		r3.ReshapeToUint8s().Store(out[3*64+16:])
		r0, r1, r2, r3 = transpose4Wasm(v8.Xor(cv0), v9.Xor(cv1), v10.Xor(cv2), v11.Xor(cv3))
		r0.ReshapeToUint8s().Store(out[0*64+32:])
		r1.ReshapeToUint8s().Store(out[1*64+32:])
		r2.ReshapeToUint8s().Store(out[2*64+32:])
		r3.ReshapeToUint8s().Store(out[3*64+32:])
		r0, r1, r2, r3 = transpose4Wasm(v12.Xor(cv4), v13.Xor(cv5), v14.Xor(cv6), v15.Xor(cv7))
		r0.ReshapeToUint8s().Store(out[0*64+48:])
		r1.ReshapeToUint8s().Store(out[1*64+48:])
		r2.ReshapeToUint8s().Store(out[2*64+48:])
		r3.ReshapeToUint8s().Store(out[3*64+48:])
		counter += 4
	}
}
