// Package bao implements BLAKE3 verified streaming (Bao).
//
// Bao encodes the interior chaining values of a BLAKE3 Merkle tree in
// pre-order, either interleaved with content bytes (combined mode) or stored
// separately (outboard mode). Encodings support incremental verification
// ([Decode]), full-buffer verification ([VerifyBuf]), random-access slice
// proofs ([ExtractSlice], [VerifySlice], [DecodeSlice]), and chunk-range
// verification against an outboard tree ([VerifyChunk]).
//
// Standard Bao uses chunk group 0 (1 KiB leaf chunks). Larger group values
// reduce tree overhead by hashing 2^group chunks per leaf group (for example,
// group 4 uses 16 KiB leaf groups).
package bao

import (
	"encoding/binary"
	"errors"
	"io"
	"math/bits"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/0xCarbon/blake3/guts"
)

func matchParent(src []byte, l, r [8]uint32) bool {
	return guts.BytesToCV(src[0:32]) == l && guts.BytesToCV(src[32:64]) == r
}

func putParent(dst []byte, l, r [8]uint32) {
	_ = dst[63]
	guts.PutCV(dst[0:32], l)
	guts.PutCV(dst[32:64], r)
}

func compressGroup(p []byte, counter uint64) guts.Node {
	const bufsize = guts.MaxSIMD * guts.ChunkSize
	if len(p) <= guts.ChunkSize {
		return guts.CompressChunk(p, &guts.IV, counter, 0)
	}
	if len(p) <= bufsize {
		return guts.CompressSlice(p, &guts.IV, counter, 0)
	}

	ts := guts.TreeStack{Key: guts.IV}
	for len(p) > bufsize {
		cv := guts.ChainingValue(guts.CompressBuffer((*[bufsize]byte)(p), bufsize, &guts.IV, counter+ts.Counter*guts.MaxSIMD, 0))
		ts.PushSubtree(cv, 0)
		p = p[bufsize:]
	}
	n := guts.CompressSlice(p, &guts.IV, counter+ts.Counter*guts.MaxSIMD, 0)
	return ts.MergeFinal(n)
}

// EncodedSize returns the size of a Bao encoding for the provided quantity
// of data.
func EncodedSize(dataLen int, group int, outboard bool) int {
	groupSize := guts.ChunkSize << group
	size := 8
	if dataLen > 0 {
		chunks := (dataLen + groupSize - 1) / groupSize
		cvs := 2*chunks - 2
		size += cvs * 32
	}
	if !outboard {
		size += dataLen
	}
	return size
}

// subtreeEncodedSize returns the encoded byte length (excluding the 8-byte
// header) for a Bao subtree covering dataLen bytes.
func subtreeEncodedSize(dataLen, groupSize uint64, outboard bool) uint64 {
	if dataLen == 0 {
		return 0
	}
	groups := (dataLen + groupSize - 1) / groupSize
	size := (groups - 1) * 64
	if !outboard {
		size += dataLen
	}
	return size
}

// encodeSubtree16Buf encodes a complete 16-chunk (16 KiB) subtree with group < 4
// in pre-order directly into dst using SIMD chunk and parent compression.
// Returns the subtree root CV and bytes written to dst.
func encodeSubtree16Buf(dst, data []byte, group int, counter uint64, flags uint32, outboard bool) ([8]uint32, int) {
	var lvl0 [2][8]uint32            // 2 parent CVs (8 chunks each)
	var lvl1 [4][8]uint32            // 4 parent CVs (4 chunks each)
	var lvl2 [8][8]uint32            // 8 parent CVs (2 chunks each)
	var lvl3 [guts.MaxSIMD][8]uint32 // 16 leaf chunk CVs
	rootCV := guts.CompressSubtree16(&lvl0, &lvl1, &lvl2, &lvl3, data, counter, flags)

	if group == 0 {
		if outboard {
			_ = dst[15*64-1]
			putParent(dst[0*64:], lvl0[0], lvl0[1])
			putParent(dst[1*64:], lvl1[0], lvl1[1])
			putParent(dst[2*64:], lvl2[0], lvl2[1])
			putParent(dst[3*64:], lvl3[0], lvl3[1])
			putParent(dst[4*64:], lvl3[2], lvl3[3])
			putParent(dst[5*64:], lvl2[2], lvl2[3])
			putParent(dst[6*64:], lvl3[4], lvl3[5])
			putParent(dst[7*64:], lvl3[6], lvl3[7])
			putParent(dst[8*64:], lvl1[2], lvl1[3])
			putParent(dst[9*64:], lvl2[4], lvl2[5])
			putParent(dst[10*64:], lvl3[8], lvl3[9])
			putParent(dst[11*64:], lvl3[10], lvl3[11])
			putParent(dst[12*64:], lvl2[6], lvl2[7])
			putParent(dst[13*64:], lvl3[12], lvl3[13])
			putParent(dst[14*64:], lvl3[14], lvl3[15])
			return rootCV, 15 * 64
		}
		// Combined group=0: 15 parents + 16 chunks = 17344 bytes.
		const total = 15*64 + 16*guts.ChunkSize
		_ = dst[total-1]
		_ = data[16*guts.ChunkSize-1]
		putParent(dst[0:], lvl0[0], lvl0[1])
		putParent(dst[64:], lvl1[0], lvl1[1])
		putParent(dst[128:], lvl2[0], lvl2[1])
		putParent(dst[192:], lvl3[0], lvl3[1])
		copy(dst[256:256+2048], data[0:2048])
		putParent(dst[2304:], lvl3[2], lvl3[3])
		copy(dst[2368:2368+2048], data[2048:4096])
		putParent(dst[4416:], lvl2[2], lvl2[3])
		putParent(dst[4480:], lvl3[4], lvl3[5])
		copy(dst[4544:4544+2048], data[4096:6144])
		putParent(dst[6592:], lvl3[6], lvl3[7])
		copy(dst[6656:6656+2048], data[6144:8192])
		putParent(dst[8704:], lvl1[2], lvl1[3])
		putParent(dst[8768:], lvl2[4], lvl2[5])
		putParent(dst[8832:], lvl3[8], lvl3[9])
		copy(dst[8896:8896+2048], data[8192:10240])
		putParent(dst[10944:], lvl3[10], lvl3[11])
		copy(dst[11008:11008+2048], data[10240:12288])
		putParent(dst[13056:], lvl2[6], lvl2[7])
		putParent(dst[13120:], lvl3[12], lvl3[13])
		copy(dst[13184:13184+2048], data[12288:14336])
		putParent(dst[15232:], lvl3[14], lvl3[15])
		copy(dst[15296:15296+2048], data[14336:16384])
		return rootCV, total
	}

	pos := emitPreorder16(dst, data, lvl0[:], lvl1[:], lvl2[:], lvl3[:], 0, 3-group, 0, guts.ChunkSize<<group, outboard)
	return rootCV, pos
}

func emitPreorder16(
	dst, data []byte,
	lvl0, lvl1, lvl2, lvl3 [][8]uint32,
	depth, maxDepth, idx, groupSize int,
	outboard bool,
) int {
	var l, r [8]uint32
	switch depth {
	case 0:
		l, r = lvl0[2*idx], lvl0[2*idx+1]
	case 1:
		l, r = lvl1[2*idx], lvl1[2*idx+1]
	case 2:
		l, r = lvl2[2*idx], lvl2[2*idx+1]
	case 3:
		l, r = lvl3[2*idx], lvl3[2*idx+1]
	}
	putParent(dst[:64], l, r)
	pos := 64
	if depth == maxDepth {
		if !outboard {
			off := 2 * idx * groupSize
			pos += copy(dst[pos:], data[off:off+2*groupSize])
		}
		return pos
	}
	pos += emitPreorder16(dst[pos:], data, lvl0, lvl1, lvl2, lvl3, depth+1, maxDepth, 2*idx, groupSize, outboard)
	pos += emitPreorder16(dst[pos:], data, lvl0, lvl1, lvl2, lvl3, depth+1, maxDepth, 2*idx+1, groupSize, outboard)
	return pos
}

// encodeSubtree8Buf encodes a complete 8-chunk (8 KiB) subtree with group < 3
// in pre-order directly into dst using SIMD chunk and parent compression.
func encodeSubtree8Buf(dst, data []byte, group int, counter uint64, flags uint32, outboard bool) ([8]uint32, int) {
	var lvl2 [guts.MaxSIMD][8]uint32 // 8 leaf chunk CVs
	guts.CompressChunks(&lvl2, data, 8, &guts.IV, counter, 0)

	var lvl1 [guts.MaxSIMD][8]uint32 // 4 parent CVs (2 chunks each)
	copy(lvl1[:8], lvl2[:8])
	guts.CompressParents(&lvl1, 4, &guts.IV, 0)

	var lvl0 [guts.MaxSIMD][8]uint32 // 2 parent CVs (4 chunks each)
	copy(lvl0[:4], lvl1[:4])
	guts.CompressParents(&lvl0, 2, &guts.IV, 0)

	rootCV := guts.ChainingValue(guts.ParentNode(lvl0[0], lvl0[1], &guts.IV, flags))

	pos := emitPreorder16(dst, data, lvl0[:], lvl1[:], lvl2[:], lvl2[:], 0, 2-group, 0, guts.ChunkSize<<group, outboard)
	return rootCV, pos
}

// encodeSubtree4Buf encodes a complete 4-chunk (4 KiB) subtree with group < 2.
func encodeSubtree4Buf(dst, data []byte, group int, counter uint64, flags uint32, outboard bool) ([8]uint32, int) {
	var lvl1 [guts.MaxSIMD][8]uint32
	guts.CompressChunks(&lvl1, data, 4, &guts.IV, counter, 0)

	var lvl0 [guts.MaxSIMD][8]uint32
	copy(lvl0[:4], lvl1[:4])
	guts.CompressParents(&lvl0, 2, &guts.IV, 0)

	rootCV := guts.ChainingValue(guts.ParentNode(lvl0[0], lvl0[1], &guts.IV, flags))
	pos := emitPreorder16(dst, data, lvl0[:], lvl1[:], lvl1[:], lvl1[:], 0, 1-group, 0, guts.ChunkSize<<group, outboard)
	return rootCV, pos
}

// encodeSubtree2Buf encodes a complete 2-chunk (2 KiB) subtree with group == 0.
func encodeSubtree2Buf(dst, data []byte, counter uint64, flags uint32, outboard bool) ([8]uint32, int) {
	var lvl0 [guts.MaxSIMD][8]uint32
	guts.CompressChunks(&lvl0, data, 2, &guts.IV, counter, 0)
	rootCV := guts.ChainingValue(guts.ParentNode(lvl0[0], lvl0[1], &guts.IV, flags))
	putParent(dst[:64], lvl0[0], lvl0[1])
	pos := 64
	if !outboard {
		pos += copy(dst[64:], data[:2*guts.ChunkSize])
	}
	return rootCV, pos
}

// encodeSlice encodes data[:bufLen] into dst starting at byte 0, returning the
// root CV. dst must have length >= subtreeEncodedSize(len(data), groupSize, outboard).
func encodeSlice(dst, data []byte, group int, counter uint64, flags uint32, outboard bool) [8]uint32 {
	groupSize := uint64(guts.ChunkSize << group)
	bufLen := uint64(len(data))
	if bufLen <= groupSize {
		if !outboard {
			copy(dst, data)
		}
		n := compressGroup(data, counter)
		n.Flags |= flags
		return guts.ChainingValue(n)
	}
	if group < 4 && bufLen == 16*guts.ChunkSize {
		cv, _ := encodeSubtree16Buf(dst, data, group, counter, flags, outboard)
		return cv
	}
	if group < 3 && bufLen == 8*guts.ChunkSize {
		cv, _ := encodeSubtree8Buf(dst, data, group, counter, flags, outboard)
		return cv
	}
	if group < 2 && bufLen == 4*guts.ChunkSize {
		cv, _ := encodeSubtree4Buf(dst, data, group, counter, flags, outboard)
		return cv
	}
	if group == 0 && bufLen == 2*guts.ChunkSize {
		cv, _ := encodeSubtree2Buf(dst, data, counter, flags, outboard)
		return cv
	}
	mid := uint64(1) << (bits.Len64(bufLen-1) - 1)
	llen := subtreeEncodedSize(mid, groupSize, outboard)
	l := encodeSlice(dst[64:64+llen], data[:mid], group, counter, 0, outboard)
	r := encodeSlice(dst[64+llen:], data[mid:], group, counter+mid/guts.ChunkSize, 0, outboard)
	putParent(dst[:64], l, r)
	return guts.ChainingValue(guts.ParentNode(l, r, &guts.IV, flags))
}

// ioBuf16Pool holds a 16-chunk buffer plus 64 bytes for parentBuf and 8 bytes
// for hdr, eliminating heap escapes in Encode, Decode, and DecodeSlice.
const (
	ioBufDataSize  = guts.MaxSIMD * guts.ChunkSize
	ioBufParentOff = ioBufDataSize
	ioBufHdrOff    = ioBufDataSize + 64
	ioBufTotalSize = ioBufDataSize + 72
)

var ioBuf16Pool = sync.Pool{
	New: func() any { return new([ioBufTotalSize]byte) },
}

var encodeOut16Pool = sync.Pool{
	New: func() any { return new([15*64 + guts.MaxSIMD*guts.ChunkSize]byte) },
}

// Encode computes the intermediate BLAKE3 tree hashes of data and writes them
// to dst. If outboard is false, the contents of data are also written to dst,
// interleaved with the tree hashes. It also returns the tree root, i.e. the
// 256-bit BLAKE3 hash. The group parameter controls how many chunks are hashed
// per "group," as a power of 2; for standard Bao, use 0.
//
// Note that dst is not written sequentially, and therefore must be initialized
// with sufficient capacity to hold the encoding; see EncodedSize.
func Encode(dst io.WriterAt, data io.Reader, dataLen int64, group int, outboard bool) ([32]byte, error) {
	groupSize := uint64(guts.ChunkSize << group)
	pooled := ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
	defer ioBuf16Pool.Put(pooled)
	var buf []byte
	if groupSize <= ioBufDataSize {
		buf = pooled[:ioBufDataSize]
	} else {
		buf = make([]byte, groupSize)
	}
	parentBuf := pooled[ioBufParentOff : ioBufParentOff+64]
	hdr := pooled[ioBufHdrOff : ioBufHdrOff+8]
	var out16 *([15*64 + guts.MaxSIMD*guts.ChunkSize]byte)
	if group < 4 && dataLen >= 8*guts.ChunkSize {
		out16 = encodeOut16Pool.Get().(*[15*64 + guts.MaxSIMD*guts.ChunkSize]byte)
		defer encodeOut16Pool.Put(out16)
	}

	var err error
	read := func(p []byte) []byte {
		if err == nil {
			_, err = io.ReadFull(data, p)
		}
		return p
	}
	write := func(p []byte, off uint64) {
		if err == nil {
			_, err = dst.WriteAt(p, int64(off))
		}
	}
	var counter uint64

	var rec func(bufLen uint64, flags uint32, off uint64) (uint64, [8]uint32)
	rec = func(bufLen uint64, flags uint32, off uint64) (uint64, [8]uint32) {
		if err != nil {
			return 0, [8]uint32{}
		}
		if bufLen <= groupSize {
			g := read(buf[:bufLen])
			if err != nil {
				return 0, [8]uint32{}
			}
			if !outboard {
				write(g, off)
			}
			n := compressGroup(g, counter)
			counter += bufLen / guts.ChunkSize
			n.Flags |= flags
			return 0, guts.ChainingValue(n)
		}
		if group < 4 && bufLen == 16*guts.ChunkSize {
			g := read(buf[:16*guts.ChunkSize])
			if err != nil {
				return 0, [8]uint32{}
			}
			cv, n := encodeSubtree16Buf(out16[:], g, group, counter, flags, outboard)
			counter += 16
			write(out16[:n], off)
			return 2*(16>>group) - 2, cv
		}
		if group < 3 && bufLen == 8*guts.ChunkSize {
			g := read(buf[:8*guts.ChunkSize])
			if err != nil {
				return 0, [8]uint32{}
			}
			cv, n := encodeSubtree8Buf(out16[:], g, group, counter, flags, outboard)
			counter += 8
			write(out16[:n], off)
			return 2*(8>>group) - 2, cv
		}
		mid := uint64(1) << (bits.Len64(bufLen-1) - 1)
		lchildren, l := rec(mid, 0, off+64)
		llen := lchildren * 32
		if !outboard {
			llen += mid
		}
		rchildren, r := rec(bufLen-mid, 0, off+64+llen)
		putParent(parentBuf, l, r)
		write(parentBuf, off)
		return 2 + lchildren + rchildren, guts.ChainingValue(guts.ParentNode(l, r, &guts.IV, flags))
	}

	binary.LittleEndian.PutUint64(hdr, uint64(dataLen))
	write(hdr, 0)
	_, root := rec(uint64(dataLen), guts.FlagRoot, 8)
	return guts.CVToBytes(root), err
}

// copyCombined16Payload extracts the 16 contiguous KiB of content from a
// complete 16-chunk group=0 combined Bao subtree encoding into dst[:16384].
func copyCombined16Payload(dst, enc []byte) {
	_ = dst[16*guts.ChunkSize-1]
	_ = enc[guts.BaoCombined16Size-1]
	copy(dst[0:2048], enc[256:256+2048])
	copy(dst[2048:4096], enc[2368:2368+2048])
	copy(dst[4096:6144], enc[4544:4544+2048])
	copy(dst[6144:8192], enc[6656:6656+2048])
	copy(dst[8192:10240], enc[8896:8896+2048])
	copy(dst[10240:12288], enc[11008:11008+2048])
	copy(dst[12288:14336], enc[13184:13184+2048])
	copy(dst[14336:16384], enc[15296:15296+2048])
}

// verifySubtree16Group0 verifies a complete 16-chunk group=0 subtree bottom-up
// using fused SIMD subtree hashing directly over combined or outboard bytes
// with zero staging copies and direct parent word comparisons.
func verifySubtree16Group0(data, outboard []byte, cv [8]uint32, counter uint64, flags uint32, combined bool) bool {
	var lvl0 [2][8]uint32
	var lvl1 [4][8]uint32
	var lvl2 [8][8]uint32
	var lvl3 [guts.MaxSIMD][8]uint32
	if combined {
		_ = outboard[guts.BaoCombined16Size-1]
		if guts.CompressSubtree16Combined(&lvl0, &lvl1, &lvl2, &lvl3, outboard, counter, flags) != cv {
			return false
		}
		return matchParent(outboard[0:], lvl0[0], lvl0[1]) &&
			matchParent(outboard[64:], lvl1[0], lvl1[1]) &&
			matchParent(outboard[128:], lvl2[0], lvl2[1]) &&
			matchParent(outboard[192:], lvl3[0], lvl3[1]) &&
			matchParent(outboard[2304:], lvl3[2], lvl3[3]) &&
			matchParent(outboard[4416:], lvl2[2], lvl2[3]) &&
			matchParent(outboard[4480:], lvl3[4], lvl3[5]) &&
			matchParent(outboard[6592:], lvl3[6], lvl3[7]) &&
			matchParent(outboard[8704:], lvl1[2], lvl1[3]) &&
			matchParent(outboard[8768:], lvl2[4], lvl2[5]) &&
			matchParent(outboard[8832:], lvl3[8], lvl3[9]) &&
			matchParent(outboard[10944:], lvl3[10], lvl3[11]) &&
			matchParent(outboard[13056:], lvl2[6], lvl2[7]) &&
			matchParent(outboard[13120:], lvl3[12], lvl3[13]) &&
			matchParent(outboard[15232:], lvl3[14], lvl3[15])
	}

	_ = outboard[15*64-1]
	if guts.CompressSubtree16(&lvl0, &lvl1, &lvl2, &lvl3, data, counter, flags) != cv {
		return false
	}
	return matchParent(outboard[0*64:], lvl0[0], lvl0[1]) &&
		matchParent(outboard[1*64:], lvl1[0], lvl1[1]) &&
		matchParent(outboard[2*64:], lvl2[0], lvl2[1]) &&
		matchParent(outboard[3*64:], lvl3[0], lvl3[1]) &&
		matchParent(outboard[4*64:], lvl3[2], lvl3[3]) &&
		matchParent(outboard[5*64:], lvl2[2], lvl2[3]) &&
		matchParent(outboard[6*64:], lvl3[4], lvl3[5]) &&
		matchParent(outboard[7*64:], lvl3[6], lvl3[7]) &&
		matchParent(outboard[8*64:], lvl1[2], lvl1[3]) &&
		matchParent(outboard[9*64:], lvl2[4], lvl2[5]) &&
		matchParent(outboard[10*64:], lvl3[8], lvl3[9]) &&
		matchParent(outboard[11*64:], lvl3[10], lvl3[11]) &&
		matchParent(outboard[12*64:], lvl2[6], lvl2[7]) &&
		matchParent(outboard[13*64:], lvl3[12], lvl3[13]) &&
		matchParent(outboard[14*64:], lvl3[14], lvl3[15])
}

func extractPreorderLeaves(leafBuf, enc []byte, depth, maxDepth, groupSize int, obPos, leafPos *int) {
	*obPos += 64
	if depth == maxDepth {
		n := 2 * groupSize
		copy(leafBuf[*leafPos:*leafPos+n], enc[*obPos:*obPos+n])
		*obPos += n
		*leafPos += n
		return
	}
	extractPreorderLeaves(leafBuf, enc, depth+1, maxDepth, groupSize, obPos, leafPos)
	extractPreorderLeaves(leafBuf, enc, depth+1, maxDepth, groupSize, obPos, leafPos)
}

func matchPreorderTree(
	outboard []byte,
	lvl0, lvl1, lvl2, lvl3 *[guts.MaxSIMD][8]uint32,
	depth, maxDepth, idx, groupSize int,
	combined bool,
	obPos *int,
) bool {
	var l, r [8]uint32
	switch depth {
	case 0:
		l, r = lvl0[2*idx], lvl0[2*idx+1]
	case 1:
		l, r = lvl1[2*idx], lvl1[2*idx+1]
	case 2:
		l, r = lvl2[2*idx], lvl2[2*idx+1]
	case 3:
		l, r = lvl3[2*idx], lvl3[2*idx+1]
	}
	if !matchParent(outboard[*obPos:*obPos+64], l, r) {
		return false
	}
	*obPos += 64
	if depth == maxDepth {
		if combined {
			*obPos += 2 * groupSize
		}
		return true
	}
	return matchPreorderTree(outboard, lvl0, lvl1, lvl2, lvl3, depth+1, maxDepth, 2*idx, groupSize, combined, obPos) &&
		matchPreorderTree(outboard, lvl0, lvl1, lvl2, lvl3, depth+1, maxDepth, 2*idx+1, groupSize, combined, obPos)
}

// parseAndVerifySubtreeBuf verifies a complete power-of-2 (2, 4, 8, or 16)
// chunk subtree using SIMD chunk and parent hashing.
func parseAndVerifySubtreeBuf(
	data, outboard []byte,
	group int,
	nChunks int,
	cv [8]uint32,
	counter uint64,
	flags uint32,
	combined bool,
	leafBuf []byte,
) bool {
	if group == 0 && nChunks == 16 {
		return verifySubtree16Group0(data, outboard, cv, counter, flags, combined)
	}
	groupSize := guts.ChunkSize << group
	numGroups := nChunks >> group
	maxDepth := bits.TrailingZeros(uint(numGroups)) - 1 // 0..3

	src := data
	if combined {
		obPos, leafPos := 0, 0
		extractPreorderLeaves(leafBuf, outboard, 0, maxDepth, groupSize, &obPos, &leafPos)
		src = leafBuf[:nChunks*guts.ChunkSize]
	}

	var cur [guts.MaxSIMD][8]uint32
	guts.CompressChunks(&cur, src, nChunks, &guts.IV, counter, 0)
	n := nChunks
	for range group {
		n /= 2
		guts.CompressParents(&cur, n, &guts.IV, 0)
	}

	var lvl0, lvl1, lvl2, lvl3 [guts.MaxSIMD][8]uint32
	switch maxDepth {
	case 0:
		copy(lvl0[:2], cur[:2])
	case 1:
		copy(lvl1[:4], cur[:4])
		guts.CompressParents(&cur, 2, &guts.IV, 0)
		copy(lvl0[:2], cur[:2])
	case 2:
		copy(lvl2[:8], cur[:8])
		guts.CompressParents(&cur, 4, &guts.IV, 0)
		copy(lvl1[:4], cur[:4])
		guts.CompressParents(&cur, 2, &guts.IV, 0)
		copy(lvl0[:2], cur[:2])
	case 3:
		copy(lvl3[:16], cur[:16])
		guts.CompressParents(&cur, 8, &guts.IV, 0)
		copy(lvl2[:8], cur[:8])
		guts.CompressParents(&cur, 4, &guts.IV, 0)
		copy(lvl1[:4], cur[:4])
		guts.CompressParents(&cur, 2, &guts.IV, 0)
		copy(lvl0[:2], cur[:2])
	}

	if guts.ChainingValue(guts.ParentNode(lvl0[0], lvl0[1], &guts.IV, flags)) != cv {
		return false
	}
	obPos := 0
	return matchPreorderTree(outboard, &lvl0, &lvl1, &lvl2, &lvl3, 0, maxDepth, 0, groupSize, combined, &obPos)
}

// Decode reads content and tree data from the provided reader(s), and
// streams the verified content to dst. It returns false if verification fails.
// If the content and tree data are interleaved, outboard should be nil.
func Decode(dst io.Writer, data, outboard io.Reader, group int, root [32]byte) (bool, error) {
	combined := outboard == nil
	if combined {
		outboard = data
	}
	groupSize := uint64(guts.ChunkSize << group)
	pooled := ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
	defer ioBuf16Pool.Put(pooled)
	var buf []byte
	if groupSize <= ioBufDataSize {
		buf = pooled[:ioBufDataSize]
	} else {
		buf = make([]byte, groupSize)
	}
	parentBuf := pooled[ioBufParentOff : ioBufParentOff+64]
	hdr := pooled[ioBufHdrOff : ioBufHdrOff+8]

	var err error
	read := func(r io.Reader, p []byte) []byte {
		if err == nil {
			_, err = io.ReadFull(r, p)
		}
		return p
	}
	write := func(w io.Writer, p []byte) {
		if err == nil {
			_, err = w.Write(p)
		}
	}
	readParent := func() (l, r [8]uint32) {
		read(outboard, parentBuf)
		return guts.BytesToCV(parentBuf[:32]), guts.BytesToCV(parentBuf[32:])
	}

	read(outboard, hdr)
	if err != nil {
		return false, err
	}
	dataLen := binary.LittleEndian.Uint64(hdr)

	var enc16 *([15*64 + guts.MaxSIMD*guts.ChunkSize]byte)
	if combined && group == 0 && dataLen >= 16*guts.ChunkSize {
		enc16 = encodeOut16Pool.Get().(*[15*64 + guts.MaxSIMD*guts.ChunkSize]byte)
		defer encodeOut16Pool.Put(enc16)
	}
	var counter uint64

	// decodeSubtree16Combined reads a full 16-chunk group=0 combined subtree
	// (17,344 bytes) in a single ReadFull call, verifies it in SIMD, and writes
	// all 16 KiB in a single Write call. On truncation or corruption it falls
	// back to strict streaming verification over the prefix already read.
	decodeSubtree16Combined := func(cv [8]uint32, flags uint32) bool {
		const total = guts.BaoCombined16Size
		n, rerr := io.ReadFull(data, enc16[:total])
		if rerr == nil && verifySubtree16Group0(enc16[:total], enc16[:total], cv, counter, flags, true) {
			counter += 16
			copyCombined16Payload(buf[:16*guts.ChunkSize], enc16[:total])
			write(dst, buf[:16*guts.ChunkSize])
			return err == nil
		}
		// Fallback: strict top-down streaming decode over enc16[:n].
		pos := 0
		var walkErr bool
		var walk func(nodeCV [8]uint32, bufLen uint64, nodeFlags uint32) bool
		walk = func(nodeCV [8]uint32, bufLen uint64, nodeFlags uint32) bool {
			if bufLen <= guts.ChunkSize {
				if n-pos < int(bufLen) {
					walkErr = true
					return false
				}
				g := enc16[pos : pos+int(bufLen)]
				pos += int(bufLen)
				nd := compressGroup(g, counter)
				counter++
				nd.Flags |= nodeFlags
				if guts.ChainingValue(nd) != nodeCV {
					return false
				}
				write(dst, g)
				return err == nil
			}
			if n-pos < 64 {
				walkErr = true
				return false
			}
			l := guts.BytesToCV(enc16[pos : pos+32])
			r := guts.BytesToCV(enc16[pos+32 : pos+64])
			pos += 64
			if guts.ChainingValue(guts.ParentNode(l, r, &guts.IV, nodeFlags)) != nodeCV {
				return false
			}
			mid := bufLen / 2
			return walk(l, mid, 0) && walk(r, bufLen-mid, 0)
		}
		ok := walk(cv, 16*guts.ChunkSize, flags)
		if walkErr && err == nil {
			if rerr == io.ErrUnexpectedEOF && pos == n {
				err = io.EOF
			} else {
				err = rerr
			}
		}
		return ok
	}

	// decodeSubtreeSIMD verifies a complete nChunks (8 or 16) subtree in SIMD
	// while preserving strict streaming safety: parents are verified top-down
	// before reading their children, and leaf groups are written to dst only
	// after their CV matches (stopping immediately at the first invalid group).
	decodeSubtreeSIMD := func(cv [8]uint32, nChunks int, flags uint32) bool {
		numGroups := nChunks >> group
		maxDepth := bits.TrailingZeros(uint(numGroups)) - 1
		var expected [guts.MaxSIMD][8]uint32
		leafRead := 0
		gSize := int(groupSize)

		// Verify internal parents top-down while reading pre-order stream.
		var walk func(nodeCV [8]uint32, depth, idx int, nodeFlags uint32) bool
		walk = func(nodeCV [8]uint32, depth, idx int, nodeFlags uint32) bool {
			l, r := readParent()
			if err != nil {
				return false
			}
			if guts.ChainingValue(guts.ParentNode(l, r, &guts.IV, nodeFlags)) != nodeCV {
				return false
			}
			if depth == maxDepth {
				expected[2*idx] = l
				expected[2*idx+1] = r
				if combined {
					if _, rerr := io.ReadFull(data, buf[leafRead:leafRead+gSize]); rerr != nil {
						err = rerr
						return false
					}
					leafRead += gSize
					if _, rerr := io.ReadFull(data, buf[leafRead:leafRead+gSize]); rerr != nil {
						err = rerr
						return false
					}
					leafRead += gSize
				}
				return true
			}
			return walk(l, depth+1, 2*idx, 0) && walk(r, depth+1, 2*idx+1, 0)
		}

		if !walk(cv, 0, 0, flags) {
			// If we read some complete leaf groups before hitting an error or
			// parent mismatch on a later sibling, verify and flush only the
			// valid prefix groups so streaming semantics match serial Decode.
			if leafRead > 0 {
				readErr := err
				err = nil
				nRead := leafRead / gSize
				for i := range nRead {
					g := buf[i*gSize : (i+1)*gSize]
					n := compressGroup(g, counter)
					counter += uint64(gSize / guts.ChunkSize)
					if guts.ChainingValue(n) != expected[i] {
						return false
					}
					write(dst, g)
					if err != nil {
						return false
					}
				}
				err = readErr
			}
			return false
		}

		if !combined {
			// Outboard: read all nChunks contiguous bytes in one call.
			n, rerr := io.ReadFull(data, buf[:nChunks*guts.ChunkSize])
			if rerr != nil {
				// Partial read: verify complete groups that arrived before EOF.
				nComplete := n / gSize
				for i := range nComplete {
					g := buf[i*gSize : (i+1)*gSize]
					node := compressGroup(g, counter)
					counter += uint64(gSize / guts.ChunkSize)
					if guts.ChainingValue(node) != expected[i] {
						return false
					}
					write(dst, g)
					if err != nil {
						return false
					}
				}
				err = rerr
				return false
			}
		}

		// Hash all nChunks in SIMD!
		var got [guts.MaxSIMD][8]uint32
		guts.CompressChunks(&got, buf[:nChunks*guts.ChunkSize], nChunks, &guts.IV, counter, 0)
		counter += uint64(nChunks)
		cur := nChunks
		for range group {
			cur /= 2
			guts.CompressParents(&got, cur, &guts.IV, 0)
		}
		for i := range numGroups {
			if got[i] != expected[i] {
				if i > 0 {
					write(dst, buf[:i*gSize])
				}
				return false
			}
		}
		write(dst, buf[:nChunks*guts.ChunkSize])
		return err == nil
	}

	var rec func(cv [8]uint32, bufLen uint64, flags uint32) bool
	rec = func(cv [8]uint32, bufLen uint64, flags uint32) bool {
		if err != nil {
			return false
		}
		if bufLen <= groupSize {
			g := read(data, buf[:bufLen])
			if err != nil {
				return false
			}
			n := compressGroup(g, counter)
			counter += bufLen / guts.ChunkSize
			n.Flags |= flags
			valid := cv == guts.ChainingValue(n)
			if valid {
				write(dst, g)
			}
			return valid
		}
		if group < 4 && bufLen == 16*guts.ChunkSize {
			if combined && group == 0 {
				return decodeSubtree16Combined(cv, flags)
			}
			return decodeSubtreeSIMD(cv, 16, flags)
		}
		if group < 3 && bufLen == 8*guts.ChunkSize {
			return decodeSubtreeSIMD(cv, 8, flags)
		}
		l, r := readParent()
		if err != nil {
			return false
		}
		n := guts.ParentNode(l, r, &guts.IV, flags)
		mid := uint64(1) << (bits.Len64(bufLen-1) - 1)
		return guts.ChainingValue(n) == cv && rec(l, mid, 0) && rec(r, bufLen-mid, 0)
	}

	ok := rec(guts.BytesToCV(root[:]), dataLen, guts.FlagRoot)
	return ok, err
}

const (
	// parallelBaoMinSubtree is the minimum subtree size assigned to a parallel
	// Bao worker (64 KiB matches physical core counts on 1 MiB inputs while
	// keeping 64 KiB inputs zero-overhead serial).
	parallelBaoMinSubtree  = 64 * guts.ChunkSize
	parallelBaoMinInputLen = 128 * guts.ChunkSize
	parallelBaoMaxSubtrees = 128
)

type encNode struct {
	dst      []byte
	data     []byte
	counter  uint64
	flags    uint32
	leftIdx  int
	rightIdx int
	leafSlot int
	cv       [8]uint32
}

// paddedCV places each subtree's output CV on its own 64-byte cache line to
// eliminate false sharing during parallel Bao encoding.
type paddedCV struct {
	cv [8]uint32
	_  [32]byte
}

var paddedCVPool = sync.Pool{
	New: func() any { return new([parallelBaoMaxSubtrees]paddedCV) },
}

func encodeLeafStaticWorker(dst, data []byte, group int, counter uint64, flags uint32, outboard bool, out *[8]uint32, wg *sync.WaitGroup) {
	defer wg.Done()
	*out = encodeSlice(dst, data, group, counter, flags, outboard)
}

func encodeLeafDynamicLoop(nodes []encNode, leafNodes []int, cvs *[parallelBaoMaxSubtrees]paddedCV, next *atomic.Uint64, group int, outboard bool) {
	for {
		i := int(next.Add(1) - 1)
		if i >= len(leafNodes) {
			return
		}
		nd := &nodes[leafNodes[i]]
		cvs[i].cv = encodeSlice(nd.dst, nd.data, group, nd.counter, nd.flags, outboard)
	}
}

func encodeLeafDynamicWorker(nodes []encNode, leafNodes []int, cvs *[parallelBaoMaxSubtrees]paddedCV, next *atomic.Uint64, group int, outboard bool, wg *sync.WaitGroup) {
	defer wg.Done()
	encodeLeafDynamicLoop(nodes, leafNodes, cvs, next, group, outboard)
}

// Options configures optional Bao encoding and verification behavior.
type Options struct {
	// Group controls how many chunks are hashed per leaf group as a power of 2
	// (2^Group KiB per leaf group). Zero selects standard Bao (1 KiB chunks).
	Group int
	// Outboard omits content bytes from the encoding, storing only the 8-byte
	// length header and pre-order interior parent chaining values.
	Outboard bool
	// MaxThreads caps parallel worker goroutines for inputs >= 128 KiB.
	// Values <= 0 use runtime.GOMAXPROCS(0); 1 forces strictly serial
	// zero-allocation execution.
	MaxThreads int
}

func resolveWorkers(maxThreads int) int {
	procs := runtime.GOMAXPROCS(0)
	if maxThreads <= 0 || maxThreads > procs {
		return procs
	}
	return maxThreads
}

func encodeSliceParallel(dst, data []byte, group int, outboard bool, maxThreads int) [8]uint32 {
	groupSize := uint64(guts.ChunkSize << group)
	bufLen := uint64(len(data))
	procs := resolveWorkers(maxThreads)
	if procs <= 1 || bufLen <= groupSize || bufLen < parallelBaoMinInputLen {
		return encodeSlice(dst, data, group, 0, guts.FlagRoot, outboard)
	}
	// Oversubscribe subtrees up to 4x procs (capped at parallelBaoMaxSubtrees)
	// so large inputs dynamically balance across heterogeneous or >32-core CPUs,
	// while keeping small parallel inputs statically mapped 1:1 per core.
	desired := min(procs*4, parallelBaoMaxSubtrees)
	target := max(uint64(parallelBaoMinSubtree), (bufLen+uint64(desired)-1)/uint64(desired), groupSize)
	target = uint64(1) << bits.Len64(target-1)

	var nodes [2*parallelBaoMaxSubtrees - 1]encNode
	var leafNodes [parallelBaoMaxSubtrees]int
	numNodes := 0
	numLeaves := 0

	var build func(d, in []byte, counter uint64, flags uint32) int
	build = func(d, in []byte, counter uint64, flags uint32) int {
		idx := numNodes
		numNodes++
		bl := uint64(len(in))
		if bl <= target || bl <= groupSize || numNodes+2 > len(nodes) {
			slot := numLeaves
			leafNodes[slot] = idx
			numLeaves++
			nodes[idx] = encNode{
				dst:      d,
				data:     in,
				counter:  counter,
				flags:    flags,
				leftIdx:  -1,
				rightIdx: -1,
				leafSlot: slot,
			}
			return idx
		}
		mid := uint64(1) << (bits.Len64(bl-1) - 1)
		llen := subtreeEncodedSize(mid, groupSize, outboard)
		lIdx := build(d[64:64+llen], in[:mid], counter, 0)
		rIdx := build(d[64+llen:], in[mid:], counter+mid/guts.ChunkSize, 0)
		nodes[idx] = encNode{
			dst:      d,
			flags:    flags,
			leftIdx:  lIdx,
			rightIdx: rIdx,
			leafSlot: -1,
		}
		return idx
	}
	build(dst, data, 0, guts.FlagRoot)

	if numLeaves <= 1 {
		return encodeSlice(dst, data, group, 0, guts.FlagRoot, outboard)
	}

	cvs := paddedCVPool.Get().(*[parallelBaoMaxSubtrees]paddedCV)
	var wg sync.WaitGroup
	if numLeaves <= procs {
		for i := range numLeaves - 1 {
			nd := &nodes[leafNodes[i]]
			wg.Add(1)
			go encodeLeafStaticWorker(nd.dst, nd.data, group, nd.counter, nd.flags, outboard, &cvs[i].cv, &wg)
		}
		lastNd := &nodes[leafNodes[numLeaves-1]]
		cvs[numLeaves-1].cv = encodeSlice(lastNd.dst, lastNd.data, group, lastNd.counter, lastNd.flags, outboard)
		wg.Wait()
	} else {
		var next atomic.Uint64
		workers := min(procs, numLeaves)
		activeLeaves := leafNodes[:numLeaves]
		for range workers - 1 {
			wg.Add(1)
			go encodeLeafDynamicWorker(nodes[:numNodes], activeLeaves, cvs, &next, group, outboard, &wg)
		}
		encodeLeafDynamicLoop(nodes[:numNodes], activeLeaves, cvs, &next, group, outboard)
		wg.Wait()
	}

	for i := numNodes - 1; i >= 0; i-- {
		nd := &nodes[i]
		if nd.leftIdx < 0 {
			nd.cv = cvs[nd.leafSlot].cv
			continue
		}
		l := nodes[nd.leftIdx].cv
		r := nodes[nd.rightIdx].cv
		putParent(nd.dst[:64], l, r)
		nd.cv = guts.ChainingValue(guts.ParentNode(l, r, &guts.IV, nd.flags))
	}
	root := nodes[0].cv
	paddedCVPool.Put(cvs)
	return root
}

// EncodeAppend appends the Bao encoding of data to dst using o and returns the
// extended slice along with the 256-bit BLAKE3 root hash. When dst has
// sufficient spare capacity (at least EncodedSize(len(data), o.Group, o.Outboard)),
// no output buffer allocation occurs.
func (o Options) EncodeAppend(dst, data []byte) ([]byte, [32]byte) {
	encSize := EncodedSize(len(data), o.Group, o.Outboard)
	dst = slices.Grow(dst, encSize)
	oldLen := len(dst)
	dst = dst[:oldLen+encSize]
	out := dst[oldLen:]
	binary.LittleEndian.PutUint64(out[:8], uint64(len(data)))
	var root [8]uint32
	if uint64(len(data)) >= parallelBaoMinInputLen && resolveWorkers(o.MaxThreads) > 1 {
		root = encodeSliceParallel(out[8:], data, o.Group, o.Outboard, o.MaxThreads)
	} else {
		root = encodeSlice(out[8:], data, o.Group, 0, guts.FlagRoot, o.Outboard)
	}
	return dst, guts.CVToBytes(root)
}

// EncodeBuf returns the Bao encoding and root (i.e. BLAKE3 hash) for data
// using o.
func (o Options) EncodeBuf(data []byte) ([]byte, [32]byte) {
	return o.EncodeAppend(nil, data)
}

// EncodeAppend appends the Bao encoding of data to dst and returns the
// extended slice and 256-bit BLAKE3 root hash. Reusing a pre-sized dst avoids
// allocating and zeroing the encoded output buffer.
func EncodeAppend(dst, data []byte, group int, outboard bool) ([]byte, [32]byte) {
	return (Options{Group: group, Outboard: outboard}).EncodeAppend(dst, data)
}

// EncodeBuf returns the Bao encoding and root (i.e. BLAKE3 hash) for data.
func EncodeBuf(data []byte, group int, outboard bool) ([]byte, [32]byte) {
	return EncodeAppend(nil, data, group, outboard)
}

// needsVerifyLeafBuf reports whether verifying a combined Bao slice of length
// bufLen requires a staging leafBuf (group=0 full 16-chunk subtrees verify
// zero-copy via guts.CompressSubtree16Combined, so multiples of 16 KiB need none).
func needsVerifyLeafBuf(group int, bufLen uint64, combined bool) bool {
	if !combined || group >= 4 || bufLen < 2*guts.ChunkSize {
		return false
	}
	if group == 0 && bufLen%(16*guts.ChunkSize) == 0 {
		return false
	}
	return true
}

func verifySliceWithPool(cv [8]uint32, d, ob []byte, group int, groupSize, bufLen, counter uint64, flags uint32, combined bool) bool {
	var leafBuf []byte
	if needsVerifyLeafBuf(group, bufLen, combined) {
		pooled := ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
		defer ioBuf16Pool.Put(pooled)
		leafBuf = pooled[:ioBufDataSize]
	}
	return verifySliceSerial(cv, d, ob, group, groupSize, bufLen, counter, flags, combined, leafBuf)
}

func verifySliceSerial(cv [8]uint32, d, ob []byte, group int, groupSize, bufLen, counter uint64, flags uint32, combined bool, leafBuf []byte) bool {
	if bufLen <= groupSize {
		n := compressGroup(d[:bufLen], counter)
		n.Flags |= flags
		return cv == guts.ChainingValue(n)
	}
	if group < 4 && bufLen == 16*guts.ChunkSize {
		return parseAndVerifySubtreeBuf(d, ob, group, 16, cv, counter, flags, combined, leafBuf)
	}
	if group < 3 && bufLen == 8*guts.ChunkSize {
		return parseAndVerifySubtreeBuf(d, ob, group, 8, cv, counter, flags, combined, leafBuf)
	}
	if group < 2 && bufLen == 4*guts.ChunkSize {
		return parseAndVerifySubtreeBuf(d, ob, group, 4, cv, counter, flags, combined, leafBuf)
	}
	if group == 0 && bufLen == 2*guts.ChunkSize {
		return parseAndVerifySubtreeBuf(d, ob, group, 2, cv, counter, flags, combined, leafBuf)
	}
	l := guts.BytesToCV(ob[0:32])
	r := guts.BytesToCV(ob[32:64])
	if guts.ChainingValue(guts.ParentNode(l, r, &guts.IV, flags)) != cv {
		return false
	}
	mid := uint64(1) << (bits.Len64(bufLen-1) - 1)
	lObLen := subtreeEncodedSize(mid, groupSize, !combined)
	if combined {
		return verifySliceSerial(l, ob[64:64+lObLen], ob[64:64+lObLen], group, groupSize, mid, counter, 0, true, leafBuf) &&
			verifySliceSerial(r, ob[64+lObLen:], ob[64+lObLen:], group, groupSize, bufLen-mid, counter+mid/guts.ChunkSize, 0, true, leafBuf)
	}
	return verifySliceSerial(l, d[:mid], ob[64:64+lObLen], group, groupSize, mid, counter, 0, false, leafBuf) &&
		verifySliceSerial(r, d[mid:], ob[64+lObLen:], group, groupSize, bufLen-mid, counter+mid/guts.ChunkSize, 0, false, leafBuf)
}

type verifyTask struct {
	cv      [8]uint32
	d       []byte
	ob      []byte
	bufLen  uint64
	counter uint64
	flags   uint32
}

func verifyLeafStaticWorker(t verifyTask, group int, groupSize uint64, combined bool, failed *atomic.Bool, wg *sync.WaitGroup) {
	defer wg.Done()
	if failed.Load() {
		return
	}
	if !verifySliceWithPool(t.cv, t.d, t.ob, group, groupSize, t.bufLen, t.counter, t.flags, combined) {
		failed.Store(true)
	}
}

func verifyLeafDynamicLoop(tasks []verifyTask, next *atomic.Uint64, group int, groupSize uint64, combined bool, failed *atomic.Bool) {
	var pooled *([ioBufTotalSize]byte)
	var leafBuf []byte
	defer func() {
		if pooled != nil {
			ioBuf16Pool.Put(pooled)
		}
	}()
	for {
		if failed.Load() {
			return
		}
		i := int(next.Add(1) - 1)
		if i >= len(tasks) {
			return
		}
		t := tasks[i]
		if leafBuf == nil && needsVerifyLeafBuf(group, t.bufLen, combined) {
			pooled = ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
			leafBuf = pooled[:ioBufDataSize]
		}
		if !verifySliceSerial(t.cv, t.d, t.ob, group, groupSize, t.bufLen, t.counter, t.flags, combined, leafBuf) {
			failed.Store(true)
			return
		}
	}
}

func verifyLeafDynamicWorker(tasks []verifyTask, next *atomic.Uint64, group int, groupSize uint64, combined bool, failed *atomic.Bool, wg *sync.WaitGroup) {
	defer wg.Done()
	verifyLeafDynamicLoop(tasks, next, group, groupSize, combined, failed)
}

func verifySliceParallel(rootCV [8]uint32, d, ob []byte, group int, groupSize, dataLen uint64, combined bool, maxThreads int) bool {
	procs := resolveWorkers(maxThreads)
	if procs <= 1 || dataLen <= groupSize || dataLen < parallelBaoMinInputLen {
		return verifySliceWithPool(rootCV, d, ob, group, groupSize, dataLen, 0, guts.FlagRoot, combined)
	}
	desired := min(procs*4, parallelBaoMaxSubtrees)
	target := max(uint64(parallelBaoMinSubtree), (dataLen+uint64(desired)-1)/uint64(desired), groupSize)
	target = uint64(1) << bits.Len64(target-1)

	var tasks [parallelBaoMaxSubtrees]verifyTask
	numTasks := 0

	var collect func(cv [8]uint32, dataSlice, obSlice []byte, bufLen, counter uint64, flags uint32) bool
	collect = func(cv [8]uint32, dataSlice, obSlice []byte, bufLen, counter uint64, flags uint32) bool {
		if bufLen <= target || bufLen <= groupSize || numTasks >= len(tasks)-1 {
			tasks[numTasks] = verifyTask{
				cv:      cv,
				d:       dataSlice,
				ob:      obSlice,
				bufLen:  bufLen,
				counter: counter,
				flags:   flags,
			}
			numTasks++
			return true
		}
		l := guts.BytesToCV(obSlice[0:32])
		r := guts.BytesToCV(obSlice[32:64])
		if guts.ChainingValue(guts.ParentNode(l, r, &guts.IV, flags)) != cv {
			return false
		}
		mid := uint64(1) << (bits.Len64(bufLen-1) - 1)
		lObLen := subtreeEncodedSize(mid, groupSize, !combined)
		if combined {
			return collect(l, obSlice[64:64+lObLen], obSlice[64:64+lObLen], mid, counter, 0) &&
				collect(r, obSlice[64+lObLen:], obSlice[64+lObLen:], bufLen-mid, counter+mid/guts.ChunkSize, 0)
		}
		return collect(l, dataSlice[:mid], obSlice[64:64+lObLen], mid, counter, 0) &&
			collect(r, dataSlice[mid:], obSlice[64+lObLen:], bufLen-mid, counter+mid/guts.ChunkSize, 0)
	}

	if !collect(rootCV, d, ob, dataLen, 0, guts.FlagRoot) {
		return false
	}

	var failed atomic.Bool
	var wg sync.WaitGroup
	if numTasks <= procs {
		for i := range numTasks - 1 {
			wg.Add(1)
			go verifyLeafStaticWorker(tasks[i], group, groupSize, combined, &failed, &wg)
		}
		last := tasks[numTasks-1]
		if !failed.Load() && !verifySliceWithPool(last.cv, last.d, last.ob, group, groupSize, last.bufLen, last.counter, last.flags, combined) {
			failed.Store(true)
		}
		wg.Wait()
	} else {
		var next atomic.Uint64
		workers := min(procs, numTasks)
		activeTasks := tasks[:numTasks]
		for range workers - 1 {
			wg.Add(1)
			go verifyLeafDynamicWorker(activeTasks, &next, group, groupSize, combined, &failed, &wg)
		}
		verifyLeafDynamicLoop(activeTasks, &next, group, groupSize, combined, &failed)
		wg.Wait()
	}
	return !failed.Load()
}

// VerifyBuf verifies the Bao encoding and root (i.e. BLAKE3 hash) for data
// using o.Group and o.MaxThreads. If the content and tree data are interleaved,
// outboard should be nil.
func (o Options) VerifyBuf(data, outboard []byte, root [32]byte) bool {
	combined := outboard == nil
	if combined {
		outboard = data
	}
	if len(outboard) < 8 {
		return false
	}
	dataLen := binary.LittleEndian.Uint64(outboard[:8])
	groupSize := uint64(guts.ChunkSize << o.Group)
	if dataLen > uint64(len(data)) && !combined {
		return false
	}
	expectedOutboardLen := uint64(8) + subtreeEncodedSize(dataLen, groupSize, !combined)
	if uint64(len(outboard)) != expectedOutboardLen {
		return false
	}
	if !combined && uint64(len(data)) != dataLen {
		return false
	}

	rootCV := guts.BytesToCV(root[:])
	if dataLen >= parallelBaoMinInputLen && resolveWorkers(o.MaxThreads) > 1 {
		if combined {
			return verifySliceParallel(rootCV, outboard[8:], outboard[8:], o.Group, groupSize, dataLen, true, o.MaxThreads)
		}
		return verifySliceParallel(rootCV, data, outboard[8:], o.Group, groupSize, dataLen, false, o.MaxThreads)
	}
	if combined {
		return verifySliceWithPool(rootCV, outboard[8:], outboard[8:], o.Group, groupSize, dataLen, 0, guts.FlagRoot, true)
	}
	return verifySliceWithPool(rootCV, data, outboard[8:], o.Group, groupSize, dataLen, 0, guts.FlagRoot, false)
}

// VerifyBuf verifies the Bao encoding and root (i.e. BLAKE3 hash) for data.
// If the content and tree data are interleaved, outboard should be nil.
func VerifyBuf(data, outboard []byte, group int, root [32]byte) bool {
	return (Options{Group: group}).VerifyBuf(data, outboard, root)
}

// ExtractSlice returns the slice encoding for the given offset and length. When
// extracting from an outboard encoding, data should contain only the chunk
// groups that will be present in the slice.
//
// If the encoding (outboard, or data for a combined encoding) implements
// io.Seeker, the subtrees outside the slice are skipped instead of read.
func ExtractSlice(dst io.Writer, data, outboard io.Reader, group int, offset uint64, length uint64) error {
	combinedEncoding := outboard == nil
	if combinedEncoding {
		outboard = data
	}
	// Not every io.Seeker can seek (os.Stdin cannot), so try an innocent seek
	// first, as archive/tar does.
	seeker, _ := outboard.(io.Seeker)
	if seeker != nil {
		if _, err := seeker.Seek(0, io.SeekCurrent); err != nil {
			seeker = nil
		}
	}
	groupSize := uint64(guts.ChunkSize << group)
	var buf []byte
	var pooled *([ioBufTotalSize]byte)
	if groupSize <= ioBufDataSize {
		pooled = ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
		defer ioBuf16Pool.Put(pooled)
		buf = pooled[:groupSize]
	} else {
		buf = make([]byte, groupSize)
	}

	var err error
	read := func(r io.Reader, n uint64, copyOut bool) {
		if err == nil {
			_, err = io.ReadFull(r, buf[:n])
			if err == nil && copyOut {
				_, err = dst.Write(buf[:n])
			}
		}
	}
	skip := func(n uint64) {
		// seek to the last byte and read it, so a truncated encoding is
		// still reported
		if err == nil && n > 0 {
			if _, err = seeker.Seek(int64(n-1), io.SeekCurrent); err == nil {
				read(outboard, 1, false)
			}
		}
	}
	var rec func(pos, bufLen uint64)
	rec = func(pos, bufLen uint64) {
		inSlice := pos < (offset+length) && offset < (pos+bufLen)
		if err != nil {
			return
		} else if !inSlice && seeker != nil && bufLen < 1<<62 { // n fits in an int64
			skip(subtreeEncodedSize(bufLen, groupSize, !combinedEncoding))
			return
		} else if bufLen <= groupSize {
			if combinedEncoding || inSlice {
				read(data, bufLen, inSlice)
			}
			return
		}
		read(outboard, 64, inSlice)
		mid := uint64(1) << (bits.Len64(bufLen-1) - 1)
		rec(pos, mid)
		rec(pos+mid, bufLen-mid)
	}
	read(outboard, 8, true)
	dataLen := binary.LittleEndian.Uint64(buf[:8])
	if offset > dataLen || length > dataLen-offset {
		return errors.New("invalid slice length")
	}
	rec(0, dataLen)
	return err
}

// DecodeSlice reads from data, which must contain a slice encoding for the
// given offset and length, and streams verified content to dst. It returns
// false if verification fails.
func DecodeSlice(dst io.Writer, data io.Reader, group int, offset, length uint64, root [32]byte) (bool, error) {
	groupSize := uint64(guts.ChunkSize << group)
	pooled := ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
	defer ioBuf16Pool.Put(pooled)
	var buf []byte
	if groupSize <= ioBufDataSize {
		buf = pooled[:groupSize]
	} else {
		buf = make([]byte, groupSize)
	}
	parentBuf := pooled[ioBufParentOff : ioBufParentOff+64]
	hdr := pooled[ioBufHdrOff : ioBufHdrOff+8]

	var err error
	read := func(n uint64) []byte {
		if err == nil {
			_, err = io.ReadFull(data, buf[:n])
		}
		return buf[:n]
	}
	readParent := func() (l, r [8]uint32) {
		if err == nil {
			_, err = io.ReadFull(data, parentBuf)
		}
		return guts.BytesToCV(parentBuf[:32]), guts.BytesToCV(parentBuf[32:])
	}
	write := func(p []byte) {
		if err == nil {
			_, err = dst.Write(p)
		}
	}
	var rec func(cv [8]uint32, pos, bufLen uint64, flags uint32) bool
	rec = func(cv [8]uint32, pos, bufLen uint64, flags uint32) bool {
		inSlice := pos < (offset+length) && offset < (pos+bufLen)
		if err != nil {
			return false
		} else if bufLen <= groupSize {
			if !inSlice {
				return true
			}
			g := read(bufLen)
			if err != nil {
				return false
			}
			n := compressGroup(g, pos/guts.ChunkSize)
			n.Flags |= flags
			valid := cv == guts.ChainingValue(n)
			if valid {
				p := g
				if pos+bufLen > offset+length {
					p = p[:offset+length-pos]
				}
				if pos < offset {
					p = p[offset-pos:]
				}
				write(p)
			}
			return valid
		}
		if !inSlice {
			return true
		}
		l, r := readParent()
		if err != nil {
			return false
		}
		n := guts.ParentNode(l, r, &guts.IV, flags)
		mid := uint64(1) << (bits.Len64(bufLen-1) - 1)
		return guts.ChainingValue(n) == cv && rec(l, pos, mid, 0) && rec(r, pos+mid, bufLen-mid, 0)
	}

	if _, err = io.ReadFull(data, hdr); err != nil {
		return false, err
	}
	dataLen := binary.LittleEndian.Uint64(hdr)
	if offset > dataLen || length > dataLen-offset {
		return false, errors.New("invalid slice length")
	}
	ok := rec(guts.BytesToCV(root[:]), 0, dataLen, guts.FlagRoot)
	return ok, err
}

type sliceVerifier struct {
	data      []byte
	out       []byte
	inPos     int
	group     int
	groupSize uint64
	offset    uint64
	length    uint64
	pooled    *[ioBufTotalSize]byte
	leafBuf   []byte
}

func (sv *sliceVerifier) getLeafBuf() []byte {
	if sv.leafBuf == nil {
		sv.pooled = ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
		sv.leafBuf = sv.pooled[:ioBufDataSize]
	}
	return sv.leafBuf
}

func (sv *sliceVerifier) verify(cv [8]uint32, pos, bufLen uint64, flags uint32) bool {
	inSlice := pos < (sv.offset+sv.length) && sv.offset < (pos+bufLen)
	if !inSlice {
		return true
	}
	if bufLen <= sv.groupSize {
		if len(sv.data)-sv.inPos < int(bufLen) {
			return false
		}
		g := sv.data[sv.inPos : sv.inPos+int(bufLen)]
		sv.inPos += int(bufLen)
		n := compressGroup(g, pos/guts.ChunkSize)
		n.Flags |= flags
		if cv != guts.ChainingValue(n) {
			return false
		}
		p := g
		if pos+bufLen > sv.offset+sv.length {
			p = p[:sv.offset+sv.length-pos]
		}
		if pos < sv.offset {
			p = p[sv.offset-pos:]
		}
		sv.out = append(sv.out, p...)
		return true
	}
	// Fast path: full 16-chunk or 8-chunk subtree contained entirely within [offset, offset+length).
	if sv.group < 4 && bufLen == 16*guts.ChunkSize && pos >= sv.offset && pos+bufLen <= sv.offset+sv.length {
		subLen := int(subtreeEncodedSize(bufLen, sv.groupSize, false))
		if len(sv.data)-sv.inPos < subLen {
			return false
		}
		sub := sv.data[sv.inPos : sv.inPos+subLen]
		sv.inPos += subLen
		if sv.group == 0 {
			if !verifySubtree16Group0(sub, sub, cv, pos/guts.ChunkSize, flags, true) {
				return false
			}
			oldLen := len(sv.out)
			sv.out = sv.out[:oldLen+16*guts.ChunkSize]
			copyCombined16Payload(sv.out[oldLen:], sub)
			return true
		}
		lb := sv.getLeafBuf()
		if !parseAndVerifySubtreeBuf(sub, sub, sv.group, 16, cv, pos/guts.ChunkSize, flags, true, lb) {
			return false
		}
		sv.out = append(sv.out, lb[:16*guts.ChunkSize]...)
		return true
	}
	if sv.group < 3 && bufLen == 8*guts.ChunkSize && pos >= sv.offset && pos+bufLen <= sv.offset+sv.length {
		subLen := int(subtreeEncodedSize(bufLen, sv.groupSize, false))
		if len(sv.data)-sv.inPos < subLen {
			return false
		}
		sub := sv.data[sv.inPos : sv.inPos+subLen]
		sv.inPos += subLen
		lb := sv.getLeafBuf()
		if !parseAndVerifySubtreeBuf(sub, sub, sv.group, 8, cv, pos/guts.ChunkSize, flags, true, lb) {
			return false
		}
		sv.out = append(sv.out, lb[:8*guts.ChunkSize]...)
		return true
	}
	if len(sv.data)-sv.inPos < 64 {
		return false
	}
	l := guts.BytesToCV(sv.data[sv.inPos : sv.inPos+32])
	r := guts.BytesToCV(sv.data[sv.inPos+32 : sv.inPos+64])
	sv.inPos += 64
	if guts.ChainingValue(guts.ParentNode(l, r, &guts.IV, flags)) != cv {
		return false
	}
	mid := uint64(1) << (bits.Len64(bufLen-1) - 1)
	return sv.verify(l, pos, mid, 0) && sv.verify(r, pos+mid, bufLen-mid, 0)
}

// VerifySliceAppend verifies the Bao slice encoding in data and appends the
// verified bytes to dst. When dst has at least length bytes of spare capacity,
// no output buffer allocation occurs. On verification failure, it returns
// dst[:len(dst)], false without exposing unverified bytes.
func VerifySliceAppend(dst, data []byte, group int, offset, length uint64, root [32]byte) ([]byte, bool) {
	oldLen := len(dst)
	if len(data) < 8 {
		return dst, false
	}
	dataLen := binary.LittleEndian.Uint64(data[:8])
	if offset > dataLen || length > dataLen-offset || length > uint64(len(data)-8) {
		return dst, false
	}
	sv := sliceVerifier{
		data:      data,
		out:       slices.Grow(dst, int(length)),
		inPos:     8,
		group:     group,
		groupSize: uint64(guts.ChunkSize << group),
		offset:    offset,
		length:    length,
	}
	ok := sv.verify(guts.BytesToCV(root[:]), 0, dataLen, guts.FlagRoot) && sv.inPos == len(data)
	if sv.pooled != nil {
		ioBuf16Pool.Put(sv.pooled)
	}
	if !ok {
		return sv.out[:oldLen], false
	}
	return sv.out, true
}

// VerifySlice verifies the Bao slice encoding in data, returning the
// verified bytes.
func VerifySlice(data []byte, group int, offset uint64, length uint64, root [32]byte) ([]byte, bool) {
	out, ok := VerifySliceAppend(nil, data, group, offset, length, root)
	if !ok {
		return nil, false
	}
	return out, true
}

// VerifyChunk verifies the provided chunks with a full outboard encoding.
func VerifyChunk(chunks, outboard []byte, group int, offset uint64, root [32]byte) bool {
	if len(outboard) < 8 {
		return false
	}
	dataLen := binary.LittleEndian.Uint64(outboard[:8])
	groupSize := uint64(guts.ChunkSize << group)
	length := uint64(len(chunks))
	if offset > dataLen || length > dataLen-offset || uint64(len(outboard)-8) != subtreeEncodedSize(dataLen, groupSize, true) {
		return false
	}

	obPos := 8
	cPos := 0

	var rec func(cv [8]uint32, pos, bufLen uint64, flags uint32) bool
	rec = func(cv [8]uint32, pos, bufLen uint64, flags uint32) bool {
		inSlice := pos < (offset+length) && offset < (pos+bufLen)
		if bufLen <= groupSize {
			if !inSlice {
				return true
			}
			take := int(min(groupSize, uint64(len(chunks)-cPos)))
			g := chunks[cPos : cPos+take]
			cPos += take
			n := compressGroup(g, pos/guts.ChunkSize)
			n.Flags |= flags
			return cv == guts.ChainingValue(n)
		}
		if !inSlice {
			obPos += int(subtreeEncodedSize(bufLen, groupSize, true))
			return true
		}
		// Fast path: full 16-chunk or 8-chunk subtree contained within chunks.
		if group < 4 && bufLen == 16*guts.ChunkSize && pos >= offset && pos+bufLen <= offset+length && len(chunks)-cPos >= 16*guts.ChunkSize {
			obLen := int(subtreeEncodedSize(bufLen, groupSize, true))
			d := chunks[cPos : cPos+16*guts.ChunkSize]
			ob := outboard[obPos : obPos+obLen]
			cPos += 16 * guts.ChunkSize
			obPos += obLen
			return parseAndVerifySubtreeBuf(d, ob, group, 16, cv, pos/guts.ChunkSize, flags, false, nil)
		}
		if group < 3 && bufLen == 8*guts.ChunkSize && pos >= offset && pos+bufLen <= offset+length && len(chunks)-cPos >= 8*guts.ChunkSize {
			obLen := int(subtreeEncodedSize(bufLen, groupSize, true))
			d := chunks[cPos : cPos+8*guts.ChunkSize]
			ob := outboard[obPos : obPos+obLen]
			cPos += 8 * guts.ChunkSize
			obPos += obLen
			return parseAndVerifySubtreeBuf(d, ob, group, 8, cv, pos/guts.ChunkSize, flags, false, nil)
		}
		l := guts.BytesToCV(outboard[obPos : obPos+32])
		r := guts.BytesToCV(outboard[obPos+32 : obPos+64])
		obPos += 64
		if guts.ChainingValue(guts.ParentNode(l, r, &guts.IV, flags)) != cv {
			return false
		}
		mid := uint64(1) << (bits.Len64(bufLen-1) - 1)
		return rec(l, pos, mid, 0) && rec(r, pos+mid, bufLen-mid, 0)
	}

	return rec(guts.BytesToCV(root[:]), 0, dataLen, guts.FlagRoot)
}
