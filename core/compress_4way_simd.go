//go:build (arm64 || wasm) && goexperiment.simd

package core

import (
	"math"
	"simd/archsimd"
)

var (
	seq4      = [4]uint32{0, 1, 2, 3}
	iv0Vec4   = [4]uint32{0x6A09E667, 0x6A09E667, 0x6A09E667, 0x6A09E667}
	iv1Vec4   = [4]uint32{0xBB67AE85, 0xBB67AE85, 0xBB67AE85, 0xBB67AE85}
	iv2Vec4   = [4]uint32{0x3C6EF372, 0x3C6EF372, 0x3C6EF372, 0x3C6EF372}
	iv3Vec4   = [4]uint32{0xA54FF53A, 0xA54FF53A, 0xA54FF53A, 0xA54FF53A}
	blockLen4 = [4]uint32{BlockSize, BlockSize, BlockSize, BlockSize}
)

// On 4-way SIMD targets (arm64 and wasm), single-node paths use zero-spill
// scalar code because hardware scalar rotates/issue outperform 1-lane SIMD.
func compressNode(out *[16]uint32, cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) {
	compressNodeGeneric(out, cv, block, counter, blockLen, flags)
}

func compressChainingValue(cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) [8]uint32 {
	return compressChainingValueGeneric(cv, block, counter, blockLen, flags)
}

func sum256BlockInto(out *[32]byte, b []byte) {
	sum256BlockIntoGeneric(out, b)
}

func sum256BlockCVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32) {
	sum256BlockCVIntoGeneric(out, cv, b, flags)
}

func sum512BlockCVInto(out *[64]byte, cv *[8]uint32, b []byte, flags uint32) {
	sum512BlockCVIntoGeneric(out, cv, b, flags)
}

func loadKeyBytes4Way(cv *[8]uint32, key *[32]byte) {
	archsimd.LoadUint8x16(key[0:16]).ReshapeToUint32s().Store(cv[0:4])
	archsimd.LoadUint8x16(key[16:32]).ReshapeToUint32s().Store(cv[4:8])
}

func sum256BlockKeyBytesInto(out *[32]byte, key *[32]byte, b []byte, flags uint32) {
	var cv [8]uint32
	loadKeyBytes4Way(&cv, key)
	sum256BlockCVIntoGeneric(out, &cv, b, flags)
}

func sum512BlockKeyBytesInto(out *[64]byte, key *[32]byte, b []byte, flags uint32) {
	var cv [8]uint32
	loadKeyBytes4Way(&cv, key)
	sum512BlockCVIntoGeneric(out, &cv, b, flags)
}

func sum256ChunkInto(out *[32]byte, b []byte) {
	sum256ChunkIntoGeneric(out, b)
}

func sum256ChunkCVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32) {
	sum256ChunkCVIntoGeneric(out, cv, b, flags)
}

func sum256ChunkKeyBytesInto(out *[32]byte, key *[32]byte, b []byte, flags uint32) {
	var cv [8]uint32
	loadKeyBytes4Way(&cv, key)
	sum256ChunkCVIntoGeneric(out, &cv, b, flags)
}

func compressCVBlock(cv *[8]uint32, b []byte, flags uint32) [8]uint32 {
	return compressCVBlockGeneric(cv, b, flags)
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

func compressChunkBlocks(cv *[8]uint32, blocks []byte, counter uint64, flags uint32) {
	compressChunkBlocksGeneric(cv, blocks, counter, flags)
}

func sum256Slice(b []byte) [32]byte {
	if len(b) <= ChunkSize {
		var out [32]byte
		sum256ChunkIntoGeneric(&out, b)
		return out
	}
	if len(b) == MaxSIMD*ChunkSize {
		return sum256FullBuffer4Way(b)
	}
	return sum256SliceDefault(b)
}

func reduceParents16(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, key *[8]uint32, flags uint32) {
	compressParents4Out((*[4][8]uint32)(lvl2[0:4]), (*[8][8]uint32)(lvl3[0:8]), key, flags)
	compressParents4Out((*[4][8]uint32)(lvl2[4:8]), (*[8][8]uint32)(lvl3[8:16]), key, flags)
	compressParents4Out(lvl1, lvl2, key, flags)
	lvl0[0] = compressParentCVGeneric(&lvl1[0], &lvl1[1], key, flags)
	lvl0[1] = compressParentCVGeneric(&lvl1[2], &lvl1[3], key, flags)
}

func reduceBufferToLvl1(lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	compressChunks4Slices((*[4][8]uint32)(lvl3[0:4]), buf[0*ChunkSize:], buf[1*ChunkSize:], buf[2*ChunkSize:], buf[3*ChunkSize:], key, counter, flags)
	compressChunks4Slices((*[4][8]uint32)(lvl3[4:8]), buf[4*ChunkSize:], buf[5*ChunkSize:], buf[6*ChunkSize:], buf[7*ChunkSize:], key, counter+4, flags)
	compressChunks4Slices((*[4][8]uint32)(lvl3[8:12]), buf[8*ChunkSize:], buf[9*ChunkSize:], buf[10*ChunkSize:], buf[11*ChunkSize:], key, counter+8, flags)
	compressChunks4Slices((*[4][8]uint32)(lvl3[12:16]), buf[12*ChunkSize:], buf[13*ChunkSize:], buf[14*ChunkSize:], buf[15*ChunkSize:], key, counter+12, flags)
	compressParents4Out((*[4][8]uint32)(lvl2[0:4]), (*[8][8]uint32)(lvl3[0:8]), key, flags)
	compressParents4Out((*[4][8]uint32)(lvl2[4:8]), (*[8][8]uint32)(lvl3[8:16]), key, flags)
	compressParents4Out(lvl1, lvl2, key, flags)
}

func reduceSubtree16(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	reduceBufferToLvl1(lvl1, lvl2, lvl3, buf, key, counter, flags)
	lvl0[0] = compressParentCVGeneric(&lvl1[0], &lvl1[1], key, flags)
	lvl0[1] = compressParentCVGeneric(&lvl1[2], &lvl1[3], key, flags)
}

func compressSubtree16Combined(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, enc []byte, counter uint64, rootFlags uint32) [8]uint32 {
	_ = enc[BaoCombined16Size-1]
	compressChunks4Slices((*[4][8]uint32)(lvl3[0:4]), enc[256:], enc[1280:], enc[2368:], enc[3392:], &IV, counter, 0)
	compressChunks4Slices((*[4][8]uint32)(lvl3[4:8]), enc[4544:], enc[5568:], enc[6656:], enc[7680:], &IV, counter+4, 0)
	compressChunks4Slices((*[4][8]uint32)(lvl3[8:12]), enc[8896:], enc[9920:], enc[11008:], enc[12032:], &IV, counter+8, 0)
	compressChunks4Slices((*[4][8]uint32)(lvl3[12:16]), enc[13184:], enc[14208:], enc[15296:], enc[16320:], &IV, counter+12, 0)
	reduceParents16(lvl0, lvl1, lvl2, lvl3, &IV, 0)
	return compressParentCVGeneric(&lvl0[0], &lvl0[1], &IV, rootFlags)
}

func compressFullBuffersRange(cvs [][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	const bufsize = MaxSIMD * ChunkSize
	var lvl3 [MaxSIMD][8]uint32
	var lvl2 [8][8]uint32
	var lvl1 [8][8]uint32
	var lvl0 [8][8]uint32

	i := 0
	// Batch 4 consecutive 16 KiB buffers (64 chunks) so every parent level
	// (lvl2, lvl1, lvl0, and buffer root) executes at full 4-way SIMD width
	// with zero scalar parent compressions.
	for ; i+4 <= len(cvs); i += 4 {
		baseCtr := counter + uint64(i)*MaxSIMD
		reduceBufferToLvl1((*[4][8]uint32)(lvl1[0:4]), &lvl2, &lvl3, buf[i*bufsize:(i+1)*bufsize], key, baseCtr, flags)
		reduceBufferToLvl1((*[4][8]uint32)(lvl1[4:8]), &lvl2, &lvl3, buf[(i+1)*bufsize:(i+2)*bufsize], key, baseCtr+MaxSIMD, flags)
		compressParents4Out((*[4][8]uint32)(lvl0[0:4]), &lvl1, key, flags)

		reduceBufferToLvl1((*[4][8]uint32)(lvl1[0:4]), &lvl2, &lvl3, buf[(i+2)*bufsize:(i+3)*bufsize], key, baseCtr+2*MaxSIMD, flags)
		reduceBufferToLvl1((*[4][8]uint32)(lvl1[4:8]), &lvl2, &lvl3, buf[(i+3)*bufsize:(i+4)*bufsize], key, baseCtr+3*MaxSIMD, flags)
		compressParents4Out((*[4][8]uint32)(lvl0[4:8]), &lvl1, key, flags)

		compressParents4Out((*[4][8]uint32)(cvs[i:i+4]), &lvl0, key, flags)
	}
	// Batch 2 remaining buffers so lvl0 uses one 4-way SIMD parent call.
	if i+2 <= len(cvs) {
		baseCtr := counter + uint64(i)*MaxSIMD
		reduceBufferToLvl1((*[4][8]uint32)(lvl1[0:4]), &lvl2, &lvl3, buf[i*bufsize:(i+1)*bufsize], key, baseCtr, flags)
		reduceBufferToLvl1((*[4][8]uint32)(lvl1[4:8]), &lvl2, &lvl3, buf[(i+1)*bufsize:(i+2)*bufsize], key, baseCtr+MaxSIMD, flags)
		compressParents4Out((*[4][8]uint32)(lvl0[0:4]), &lvl1, key, flags)
		cvs[i] = compressParentCVGeneric(&lvl0[0], &lvl0[1], key, flags)
		cvs[i+1] = compressParentCVGeneric(&lvl0[2], &lvl0[3], key, flags)
		i += 2
	}
	if i < len(cvs) {
		b := buf[i*bufsize : (i+1)*bufsize]
		reduceSubtree16((*[2][8]uint32)(lvl0[0:2]), (*[4][8]uint32)(lvl1[0:4]), &lvl2, &lvl3, b, key, counter+uint64(i)*MaxSIMD, flags)
		cvs[i] = compressParentCVGeneric(&lvl0[0], &lvl0[1], key, flags)
	}
}

func compressBufferFull(buf *[MaxSIMD * ChunkSize]byte, key *[8]uint32, counter uint64, flags uint32) Node {
	var lvl3 [MaxSIMD][8]uint32
	var lvl2 [8][8]uint32
	var lvl1 [4][8]uint32
	var lvl0 [2][8]uint32
	reduceSubtree16(&lvl0, &lvl1, &lvl2, &lvl3, buf[:], key, counter, flags)
	return ParentNode(lvl0[0], lvl0[1], key, flags)
}

func sum256FullBuffer4Way(b []byte) [32]byte {
	var lvl3 [MaxSIMD][8]uint32
	var lvl2 [8][8]uint32
	var lvl1 [4][8]uint32
	var lvl0 [2][8]uint32
	reduceSubtree16(&lvl0, &lvl1, &lvl2, &lvl3, b, &IV, 0, 0)
	return sum256ParentGeneric(&lvl0[0], &lvl0[1])
}

func compressSubtree16(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, counter uint64, rootFlags uint32) [8]uint32 {
	reduceSubtree16(lvl0, lvl1, lvl2, lvl3, buf, &IV, counter, 0)
	return compressParentCVGeneric(&lvl0[0], &lvl0[1], &IV, rootFlags)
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
			compressChunks4Slices((*[4][8]uint32)(cvs[i:i+4]), c0, c1, c1, c1, key, counter+uint64(i), flags)
		case 3:
			c0, c1, c2 := buf[base:], buf[base+ChunkSize:], buf[base+2*ChunkSize:]
			compressChunks4Slices((*[4][8]uint32)(cvs[i:i+4]), c0, c1, c2, c2, key, counter+uint64(i), flags)
		default:
			compressChunks4Slices((*[4][8]uint32)(cvs[i:i+4]), buf[base:], buf[base+ChunkSize:], buf[base+2*ChunkSize:], buf[base+3*ChunkSize:], key, counter+uint64(i), flags)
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
			compressParents4Out((*[4][8]uint32)(cvs[i:i+4]), (*[8][8]uint32)(cvs[i*2:i*2+8]), key, flags)
		}
	}
}

func compressBlocks(out *[MaxSIMD * BlockSize]byte, n Node) {
	compressBlocksRun4(out[:], &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags)
}

func compressBlocksRun(dst []byte, n *Node) {
	compressBlocksRun4(dst, &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags)
}

func compressBlocksN(dst []byte, n *Node) {
	ctr := n.Counter
	if full := len(dst) &^ (4*BlockSize - 1); full > 0 {
		compressBlocksRun4(dst[:full], &n.Block, &n.CV, ctr, n.BlockLen, n.Flags)
		dst = dst[full:]
		ctr += uint64(full / BlockSize)
	}
	if len(dst) == 0 {
		return
	}
	if len(dst) > 2*BlockSize {
		var tmp [4 * BlockSize]byte
		compressBlocksRun4(tmp[:], &n.Block, &n.CV, ctr, n.BlockLen, n.Flags)
		copy(dst, tmp[:])
		return
	}
	tmpNode := *n
	tmpNode.Counter = ctr
	compressBlocksNGeneric(dst, &tmpNode)
}

func counters4(counter uint64) (lo, hi archsimd.Uint32x4) {
	if uint32(counter) <= math.MaxUint32-3 {
		lo = archsimd.BroadcastUint32x4(uint32(counter)).Add(archsimd.LoadUint32x4Array(&seq4))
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
