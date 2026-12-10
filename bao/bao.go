// Package bao implements BLAKE3 verified streaming (Bao).
//
// Bao encodes the interior chaining values of a BLAKE3 Merkle tree in
// pre-order, either interleaved with content bytes (combined mode) or stored
// separately (outboard mode). Encodings support incremental verification
// ([Decode]), full-buffer verification ([VerifyBuf]), random-access slice
// proofs ([ExtractSlice], [ExtractSliceAt], [VerifySlice], [VerifySliceAppend],
// [DecodeSlice]), O(log N) outboard byte-range planning ([SliceOutboardRanges],
// [SliceOutboardRangesAppend], [SliceDataRange]), and chunk-range verification
// ([VerifyChunk], [VerifyChunkWithProof]).
//
// Standard Bao uses chunk group 0 (1 KiB leaf chunks). Larger group values
// reduce tree overhead by hashing 2^group chunks per leaf group (for example,
// group 4 uses 16 KiB leaf groups).
package bao

import (
	"encoding/binary"
	"errors"
	"io"
	"math"
	"math/bits"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/0xCarbon/blake3/core"
	"github.com/0xCarbon/blake3/internal/parallel"
)

const maxGroup = 53 // 1024 << 53 == 1 << 63 (largest groupSize fitting in uint64)

// emptyRoot is the 256-bit BLAKE3 root hash of the empty input (0 bytes),
// used by O(1) dataLen == 0 authentication paths.
var emptyRoot = [32]byte{
	0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6,
	0xa0, 0x40, 0x4d, 0xea, 0x36, 0xdc, 0xc9, 0x49,
	0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1, 0x12, 0xb7,
	0xcc, 0x9a, 0x93, 0xca, 0xe4, 0x1f, 0x32, 0x62,
}

var (
	errInvalidGroup    = errors.New("bao: invalid group")
	errInvalidSlice    = errors.New("invalid slice length")
	errNegativeDataLen = errors.New("bao: negative data length")
	errHeaderMismatch  = errors.New("bao: length header mismatch")
	errNilDataReader   = errors.New("bao: nil data reader")
)

func cvEqual(a, b *[8]uint32) bool {
	return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3] &&
		a[4] == b[4] && a[5] == b[5] && a[6] == b[6] && a[7] == b[7]
}

func matchParent(src []byte, l, r *[8]uint32) bool {
	_ = src[63]
	d := (binary.LittleEndian.Uint32(src[0:4]) ^ l[0]) |
		(binary.LittleEndian.Uint32(src[4:8]) ^ l[1]) |
		(binary.LittleEndian.Uint32(src[8:12]) ^ l[2]) |
		(binary.LittleEndian.Uint32(src[12:16]) ^ l[3]) |
		(binary.LittleEndian.Uint32(src[16:20]) ^ l[4]) |
		(binary.LittleEndian.Uint32(src[20:24]) ^ l[5]) |
		(binary.LittleEndian.Uint32(src[24:28]) ^ l[6]) |
		(binary.LittleEndian.Uint32(src[28:32]) ^ l[7]) |
		(binary.LittleEndian.Uint32(src[32:36]) ^ r[0]) |
		(binary.LittleEndian.Uint32(src[36:40]) ^ r[1]) |
		(binary.LittleEndian.Uint32(src[40:44]) ^ r[2]) |
		(binary.LittleEndian.Uint32(src[44:48]) ^ r[3]) |
		(binary.LittleEndian.Uint32(src[48:52]) ^ r[4]) |
		(binary.LittleEndian.Uint32(src[52:56]) ^ r[5]) |
		(binary.LittleEndian.Uint32(src[56:60]) ^ r[6]) |
		(binary.LittleEndian.Uint32(src[60:64]) ^ r[7])
	return d == 0
}

func putParent(dst []byte, l, r *[8]uint32) {
	_ = dst[63]
	binary.LittleEndian.PutUint32(dst[0:4], l[0])
	binary.LittleEndian.PutUint32(dst[4:8], l[1])
	binary.LittleEndian.PutUint32(dst[8:12], l[2])
	binary.LittleEndian.PutUint32(dst[12:16], l[3])
	binary.LittleEndian.PutUint32(dst[16:20], l[4])
	binary.LittleEndian.PutUint32(dst[20:24], l[5])
	binary.LittleEndian.PutUint32(dst[24:28], l[6])
	binary.LittleEndian.PutUint32(dst[28:32], l[7])
	binary.LittleEndian.PutUint32(dst[32:36], r[0])
	binary.LittleEndian.PutUint32(dst[36:40], r[1])
	binary.LittleEndian.PutUint32(dst[40:44], r[2])
	binary.LittleEndian.PutUint32(dst[44:48], r[3])
	binary.LittleEndian.PutUint32(dst[48:52], r[4])
	binary.LittleEndian.PutUint32(dst[52:56], r[5])
	binary.LittleEndian.PutUint32(dst[56:60], r[6])
	binary.LittleEndian.PutUint32(dst[60:64], r[7])
}

// leftSplit returns the largest power of two strictly less than bufLen.
// Caller must ensure bufLen > 1.
func leftSplit(bufLen uint64) uint64 {
	return uint64(1) << (bits.Len64(bufLen-1) - 1)
}

// validateGroup checks that 0 <= group <= 53 and returns the leaf group size
// (1024 << group) and its power-of-two shift (10 + group, in [10, 63]) without
// shift overflow or division-by-zero hazards.
func validateGroup(group int) (groupSize uint64, groupShift uint, ok bool) {
	if uint(group) > maxGroup {
		return 0, 0, false
	}
	shift := uint(10 + group)
	return uint64(1) << shift, shift, true
}

// subtreeEncodedSize returns the encoded byte length (excluding the 8-byte
// header) for a Bao subtree covering dataLen bytes, guarding against uint64
// arithmetic overflow on untrusted headers. Caller must pass a validated
// groupShift in [10, 63] from validateGroup.
func subtreeEncodedSize(dataLen uint64, groupShift uint, outboard bool) (uint64, bool) {
	if dataLen == 0 {
		return 0, true
	}
	// Since groupShift >= 10, parents == (dataLen-1)>>groupShift <= (1<<54)-1,
	// so parents*64 == parents<<6 <= (1<<60)-64 and cannot overflow uint64.
	size := ((dataLen - 1) >> (groupShift & 63)) << 6
	if !outboard {
		if size > math.MaxUint64-dataLen {
			return 0, false
		}
		size += dataLen
	}
	return size, true
}

// encodedSizeU64 returns the total Bao encoded size including the 8-byte
// little-endian length prefix, guarding against uint64 overflow.
func encodedSizeU64(dataLen uint64, groupShift uint, outboard bool) (uint64, bool) {
	sub, ok := subtreeEncodedSize(dataLen, groupShift, outboard)
	if !ok || sub > math.MaxUint64-8 {
		return 0, false
	}
	return 8 + sub, true
}

// effectiveSliceSpan validates [offset, offset+length) against dataLen and
// returns the half-open byte span [effStart, effEnd) that MUST be authenticated
// to verify the root hash per the official Bao specification:
//   - If dataLen == 0: returns (0, 0, true); the empty root chunk is verified.
//   - If dataLen > 0 && length == 0: returns (s, s+1, true) where
//     s = min(offset, dataLen-1), authenticating that single chunk while
//     emitting 0 output bytes so no verifier can vacuously accept a wrong root.
//   - Otherwise: returns (offset, offset+length, true).
func effectiveSliceSpan(dataLen, offset, length uint64) (effStart, effEnd uint64, ok bool) {
	if offset > dataLen || length > dataLen-offset {
		return 0, 0, false
	}
	if dataLen == 0 {
		return 0, 0, true
	}
	if length == 0 {
		start := offset
		if start == dataLen {
			start = dataLen - 1
		}
		return start, start + 1, true
	}
	return offset, offset + length, true
}

// nodeOverlaps reports whether a tree node covering [pos, pos+bufLen) overlaps
// the effective authentication span [effStart, effEnd). For an empty file
// (bufLen == 0), the empty root chunk always overlaps so it is authenticated.
func nodeOverlaps(pos, bufLen, effStart, effEnd uint64) bool {
	if bufLen == 0 {
		return true
	}
	return pos < effEnd && effStart < pos+bufLen
}

func compressGroup(p []byte, counter uint64) core.Node {
	if len(p) <= core.ChunkSize {
		return core.CompressChunk(p, &core.IV, counter, 0)
	}
	return core.CompressTree(p, &core.IV, counter, 0, 1)
}

// verifyLeafGroup hashes a single leaf group and checks its chaining value.
// Kept out of recursive verifier frames so parent traversal stays compact.
//
//go:noinline
func verifyLeafGroup(p []byte, counter uint64, flags uint32, cv [8]uint32) bool {
	n := compressGroup(p, counter)
	n.Flags |= flags
	got := core.ChainingValue(n)
	return cvEqual(&got, &cv)
}

// EncodedSize returns the size of a Bao encoding for the provided quantity
// of data.
func EncodedSize(dataLen int, group int, outboard bool) int {
	_, groupShift, ok := validateGroup(group)
	if !ok || dataLen < 0 {
		return 0
	}
	sz, ok := encodedSizeU64(uint64(dataLen), groupShift, outboard)
	if !ok || sz > math.MaxInt {
		return 0
	}
	return int(sz)
}

// subtreeLevels holds the interior chaining-value pyramid for a complete
// subtree of up to 16 chunks in 960 bytes (30 CVs), replacing five [16][8]uint32
// arrays (2,560 bytes) and cutting stack zeroing by 62%.
type subtreeLevels struct {
	lvl3 [core.MaxSIMD][8]uint32 // 16 CVs (512 B); also scratch for CompressChunks/CompressParents
	lvl2 [8][8]uint32            // 8 CVs (256 B)
	lvl1 [4][8]uint32            // 4 CVs (128 B)
	lvl0 [2][8]uint32            // 2 CVs (64 B)
}

// encodeSubtree16Buf encodes a complete 16-chunk (16 KiB) subtree with group < 4
// in pre-order directly into dst using SIMD chunk and parent compression.
// Returns the subtree root CV and bytes written to dst.
func encodeSubtree16Buf(dst, data []byte, group int, counter uint64, flags uint32, outboard bool) ([8]uint32, int) {
	var lvls subtreeLevels
	rootCV := core.CompressSubtree16(&lvls.lvl0, &lvls.lvl1, &lvls.lvl2, &lvls.lvl3, data, counter, flags)

	if group == 0 {
		if outboard {
			_ = dst[15*64-1]
			putParent(dst[0*64:], &lvls.lvl0[0], &lvls.lvl0[1])
			putParent(dst[1*64:], &lvls.lvl1[0], &lvls.lvl1[1])
			putParent(dst[2*64:], &lvls.lvl2[0], &lvls.lvl2[1])
			putParent(dst[3*64:], &lvls.lvl3[0], &lvls.lvl3[1])
			putParent(dst[4*64:], &lvls.lvl3[2], &lvls.lvl3[3])
			putParent(dst[5*64:], &lvls.lvl2[2], &lvls.lvl2[3])
			putParent(dst[6*64:], &lvls.lvl3[4], &lvls.lvl3[5])
			putParent(dst[7*64:], &lvls.lvl3[6], &lvls.lvl3[7])
			putParent(dst[8*64:], &lvls.lvl1[2], &lvls.lvl1[3])
			putParent(dst[9*64:], &lvls.lvl2[4], &lvls.lvl2[5])
			putParent(dst[10*64:], &lvls.lvl3[8], &lvls.lvl3[9])
			putParent(dst[11*64:], &lvls.lvl3[10], &lvls.lvl3[11])
			putParent(dst[12*64:], &lvls.lvl2[6], &lvls.lvl2[7])
			putParent(dst[13*64:], &lvls.lvl3[12], &lvls.lvl3[13])
			putParent(dst[14*64:], &lvls.lvl3[14], &lvls.lvl3[15])
			return rootCV, 15 * 64
		}
		// Combined group=0: 15 parents + 16 chunks = 17344 bytes.
		const total = 15*64 + 16*core.ChunkSize
		_ = dst[total-1]
		_ = data[16*core.ChunkSize-1]
		putParent(dst[0:], &lvls.lvl0[0], &lvls.lvl0[1])
		putParent(dst[64:], &lvls.lvl1[0], &lvls.lvl1[1])
		putParent(dst[128:], &lvls.lvl2[0], &lvls.lvl2[1])
		putParent(dst[192:], &lvls.lvl3[0], &lvls.lvl3[1])
		copy(dst[256:256+2048], data[0:2048])
		putParent(dst[2304:], &lvls.lvl3[2], &lvls.lvl3[3])
		copy(dst[2368:2368+2048], data[2048:4096])
		putParent(dst[4416:], &lvls.lvl2[2], &lvls.lvl2[3])
		putParent(dst[4480:], &lvls.lvl3[4], &lvls.lvl3[5])
		copy(dst[4544:4544+2048], data[4096:6144])
		putParent(dst[6592:], &lvls.lvl3[6], &lvls.lvl3[7])
		copy(dst[6656:6656+2048], data[6144:8192])
		putParent(dst[8704:], &lvls.lvl1[2], &lvls.lvl1[3])
		putParent(dst[8768:], &lvls.lvl2[4], &lvls.lvl2[5])
		putParent(dst[8832:], &lvls.lvl3[8], &lvls.lvl3[9])
		copy(dst[8896:8896+2048], data[8192:10240])
		putParent(dst[10944:], &lvls.lvl3[10], &lvls.lvl3[11])
		copy(dst[11008:11008+2048], data[10240:12288])
		putParent(dst[13056:], &lvls.lvl2[6], &lvls.lvl2[7])
		putParent(dst[13120:], &lvls.lvl3[12], &lvls.lvl3[13])
		copy(dst[13184:13184+2048], data[12288:14336])
		putParent(dst[15232:], &lvls.lvl3[14], &lvls.lvl3[15])
		copy(dst[15296:15296+2048], data[14336:16384])
		return rootCV, total
	}

	pos := emitPreorderLevels(dst, data, &lvls, 0, 3-group, 0, core.ChunkSize<<group, outboard)
	return rootCV, pos
}

func emitPreorderLevels(
	dst, data []byte,
	lvls *subtreeLevels,
	depth, maxDepth, idx, groupSize int,
	outboard bool,
) int {
	var l, r *[8]uint32
	switch depth {
	case 0:
		l, r = &lvls.lvl0[2*idx], &lvls.lvl0[2*idx+1]
	case 1:
		l, r = &lvls.lvl1[2*idx], &lvls.lvl1[2*idx+1]
	case 2:
		l, r = &lvls.lvl2[2*idx], &lvls.lvl2[2*idx+1]
	case 3:
		l, r = &lvls.lvl3[2*idx], &lvls.lvl3[2*idx+1]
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
	pos += emitPreorderLevels(dst[pos:], data, lvls, depth+1, maxDepth, 2*idx, groupSize, outboard)
	pos += emitPreorderLevels(dst[pos:], data, lvls, depth+1, maxDepth, 2*idx+1, groupSize, outboard)
	return pos
}

// encodeSubtree8Buf encodes a complete 8-chunk (8 KiB) subtree with group < 3
// in pre-order directly into dst using SIMD chunk and parent compression.
func encodeSubtree8Buf(dst, data []byte, group int, counter uint64, flags uint32, outboard bool) ([8]uint32, int) {
	var lvls subtreeLevels
	core.CompressChunks(&lvls.lvl3, data, 8, &core.IV, counter, 0)
	copy(lvls.lvl2[:], lvls.lvl3[:8])
	core.CompressParents(&lvls.lvl3, 4, &core.IV, 0)
	copy(lvls.lvl1[:], lvls.lvl3[:4])
	core.CompressParents(&lvls.lvl3, 2, &core.IV, 0)
	copy(lvls.lvl0[:], lvls.lvl3[:2])

	rootCV := core.ChainingValue(core.ParentNode(lvls.lvl0[0], lvls.lvl0[1], &core.IV, flags))
	pos := emitPreorderLevels(dst, data, &lvls, 0, 2-group, 0, core.ChunkSize<<group, outboard)
	return rootCV, pos
}

// encodeSubtree4Buf encodes a complete 4-chunk (4 KiB) subtree with group < 2.
func encodeSubtree4Buf(dst, data []byte, group int, counter uint64, flags uint32, outboard bool) ([8]uint32, int) {
	var lvls subtreeLevels
	core.CompressChunks(&lvls.lvl3, data, 4, &core.IV, counter, 0)
	copy(lvls.lvl1[:], lvls.lvl3[:4])
	core.CompressParents(&lvls.lvl3, 2, &core.IV, 0)
	copy(lvls.lvl0[:], lvls.lvl3[:2])

	rootCV := core.ChainingValue(core.ParentNode(lvls.lvl0[0], lvls.lvl0[1], &core.IV, flags))
	pos := emitPreorderLevels(dst, data, &lvls, 0, 1-group, 0, core.ChunkSize<<group, outboard)
	return rootCV, pos
}

// encodeSubtree2Buf encodes a complete 2-chunk (2 KiB) subtree with group == 0.
func encodeSubtree2Buf(dst, data []byte, counter uint64, flags uint32, outboard bool) ([8]uint32, int) {
	var cur [core.MaxSIMD][8]uint32
	core.CompressChunks(&cur, data, 2, &core.IV, counter, 0)
	rootCV := core.ChainingValue(core.ParentNode(cur[0], cur[1], &core.IV, flags))
	putParent(dst[:64], &cur[0], &cur[1])
	pos := 64
	if !outboard {
		pos += copy(dst[64:], data[:2*core.ChunkSize])
	}
	return rootCV, pos
}

// encodeSlice encodes data[:bufLen] into dst starting at byte 0, returning the
// root CV. dst must have length >= subtreeEncodedSize(len(data), groupShift, outboard).
func encodeSlice(dst, data []byte, group int, counter uint64, flags uint32, outboard bool) [8]uint32 {
	groupShift := uint(10 + group)
	groupSize := uint64(1) << (groupShift & 63)
	bufLen := uint64(len(data))
	if bufLen <= groupSize {
		if !outboard {
			copy(dst, data)
		}
		n := compressGroup(data, counter)
		n.Flags |= flags
		return core.ChainingValue(n)
	}
	if group < 4 && bufLen == 16*core.ChunkSize {
		cv, _ := encodeSubtree16Buf(dst, data, group, counter, flags, outboard)
		return cv
	}
	if group < 3 && bufLen == 8*core.ChunkSize {
		cv, _ := encodeSubtree8Buf(dst, data, group, counter, flags, outboard)
		return cv
	}
	if group < 2 && bufLen == 4*core.ChunkSize {
		cv, _ := encodeSubtree4Buf(dst, data, group, counter, flags, outboard)
		return cv
	}
	if group == 0 && bufLen == 2*core.ChunkSize {
		cv, _ := encodeSubtree2Buf(dst, data, counter, flags, outboard)
		return cv
	}
	mid := leftSplit(bufLen)
	llen, _ := subtreeEncodedSize(mid, groupShift, outboard)
	l := encodeSlice(dst[64:64+llen], data[:mid], group, counter, 0, outboard)
	r := encodeSlice(dst[64+llen:], data[mid:], group, counter+mid/core.ChunkSize, 0, outboard)
	putParent(dst[:64], &l, &r)
	return core.ChainingValue(core.ParentNode(l, r, &core.IV, flags))
}

// ioBuf16Pool holds a 16-chunk buffer plus 64 bytes for parentBuf and 8 bytes
// for hdr, eliminating heap escapes in Encode, Decode, and DecodeSlice.
const (
	ioBufDataSize  = core.MaxSIMD * core.ChunkSize
	ioBufParentOff = ioBufDataSize
	ioBufHdrOff    = ioBufDataSize + 64
	ioBufTotalSize = ioBufDataSize + 72
)

var ioBuf16Pool = sync.Pool{
	New: func() any { return new([ioBufTotalSize]byte) },
}

var encodeOut16Pool = sync.Pool{
	New: func() any { return new([15*64 + core.MaxSIMD*core.ChunkSize]byte) },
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
	groupSize, groupShift, ok := validateGroup(group)
	if !ok {
		return [32]byte{}, errInvalidGroup
	}
	if dataLen < 0 {
		return [32]byte{}, errNegativeDataLen
	}
	uDataLen := uint64(dataLen)
	if uDataLen > 0 && data == nil {
		return [32]byte{}, errNilDataReader
	}
	if sz, ok := encodedSizeU64(uDataLen, groupShift, outboard); !ok || sz > math.MaxInt64 {
		return [32]byte{}, errInvalidSlice
	}
	pooled := ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
	defer ioBuf16Pool.Put(pooled)
	buf := pooled[:ioBufDataSize]
	parentBuf := pooled[ioBufParentOff : ioBufParentOff+64]
	hdr := pooled[ioBufHdrOff : ioBufHdrOff+8]
	var out16 *([15*64 + core.MaxSIMD*core.ChunkSize]byte)
	if group < 4 && uDataLen >= 8*core.ChunkSize {
		out16 = encodeOut16Pool.Get().(*[15*64 + core.MaxSIMD*core.ChunkSize]byte)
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
			if bufLen <= ioBufDataSize {
				g := read(buf[:bufLen])
				if err != nil {
					return 0, [8]uint32{}
				}
				if !outboard && bufLen > 0 {
					write(g, off)
				}
				n := compressGroup(g, counter)
				counter += bufLen / core.ChunkSize
				n.Flags |= flags
				return 0, core.ChainingValue(n)
			}
			// Stream leaf groups larger than 16 KiB (group >= 5) incrementally
			// via core.TreeStack so Encode stays O(1) memory for all groups 0..53.
			ts := core.TreeStack{Key: core.IV}
			rem := bufLen
			writeOff := off
			for rem > ioBufDataSize {
				g := read(buf[:ioBufDataSize])
				if err != nil {
					return 0, [8]uint32{}
				}
				if !outboard {
					write(g, writeOff)
					writeOff += ioBufDataSize
				}
				n := core.CompressSlice(g, &core.IV, counter, 0)
				ts.PushSubtree(core.ChainingValue(n), 4)
				counter += core.MaxSIMD
				rem -= ioBufDataSize
			}
			g := read(buf[:rem])
			if err != nil {
				return 0, [8]uint32{}
			}
			if !outboard {
				write(g, writeOff)
			}
			n := core.CompressSlice(g, &core.IV, counter, 0)
			counter += rem / core.ChunkSize
			n = ts.MergeFinal(n)
			n.Flags |= flags
			return 0, core.ChainingValue(n)
		}
		if group < 4 && bufLen == 16*core.ChunkSize {
			g := read(buf[:16*core.ChunkSize])
			if err != nil {
				return 0, [8]uint32{}
			}
			cv, n := encodeSubtree16Buf(out16[:], g, group, counter, flags, outboard)
			counter += 16
			write(out16[:n], off)
			return 2*(16>>group) - 2, cv
		}
		if group < 3 && bufLen == 8*core.ChunkSize {
			g := read(buf[:8*core.ChunkSize])
			if err != nil {
				return 0, [8]uint32{}
			}
			cv, n := encodeSubtree8Buf(out16[:], g, group, counter, flags, outboard)
			counter += 8
			write(out16[:n], off)
			return 2*(8>>group) - 2, cv
		}
		mid := leftSplit(bufLen)
		lchildren, l := rec(mid, 0, off+64)
		llen := lchildren * 32
		if !outboard {
			llen += mid
		}
		rchildren, r := rec(bufLen-mid, 0, off+64+llen)
		putParent(parentBuf, &l, &r)
		write(parentBuf, off)
		return 2 + lchildren + rchildren, core.ChainingValue(core.ParentNode(l, r, &core.IV, flags))
	}

	binary.LittleEndian.PutUint64(hdr, uDataLen)
	write(hdr, 0)
	_, root := rec(uDataLen, core.FlagRoot, 8)
	return core.CVToBytes(root), err
}

// copyCombined16Payload extracts the 16 contiguous KiB of content from a
// complete 16-chunk group=0 combined Bao subtree encoding into dst[:16384].
func copyCombined16Payload(dst, enc []byte) {
	_ = dst[16*core.ChunkSize-1]
	_ = enc[core.BaoCombined16Size-1]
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
	var lvls subtreeLevels
	if combined {
		_ = outboard[core.BaoCombined16Size-1]
		if core.CompressSubtree16Combined(&lvls.lvl0, &lvls.lvl1, &lvls.lvl2, &lvls.lvl3, outboard, counter, flags) != cv {
			return false
		}
		return matchParent(outboard[0:], &lvls.lvl0[0], &lvls.lvl0[1]) &&
			matchParent(outboard[64:], &lvls.lvl1[0], &lvls.lvl1[1]) &&
			matchParent(outboard[128:], &lvls.lvl2[0], &lvls.lvl2[1]) &&
			matchParent(outboard[192:], &lvls.lvl3[0], &lvls.lvl3[1]) &&
			matchParent(outboard[2304:], &lvls.lvl3[2], &lvls.lvl3[3]) &&
			matchParent(outboard[4416:], &lvls.lvl2[2], &lvls.lvl2[3]) &&
			matchParent(outboard[4480:], &lvls.lvl3[4], &lvls.lvl3[5]) &&
			matchParent(outboard[6592:], &lvls.lvl3[6], &lvls.lvl3[7]) &&
			matchParent(outboard[8704:], &lvls.lvl1[2], &lvls.lvl1[3]) &&
			matchParent(outboard[8768:], &lvls.lvl2[4], &lvls.lvl2[5]) &&
			matchParent(outboard[8832:], &lvls.lvl3[8], &lvls.lvl3[9]) &&
			matchParent(outboard[10944:], &lvls.lvl3[10], &lvls.lvl3[11]) &&
			matchParent(outboard[13056:], &lvls.lvl2[6], &lvls.lvl2[7]) &&
			matchParent(outboard[13120:], &lvls.lvl3[12], &lvls.lvl3[13]) &&
			matchParent(outboard[15232:], &lvls.lvl3[14], &lvls.lvl3[15])
	}

	_ = outboard[15*64-1]
	if core.CompressSubtree16(&lvls.lvl0, &lvls.lvl1, &lvls.lvl2, &lvls.lvl3, data, counter, flags) != cv {
		return false
	}
	return matchParent(outboard[0*64:], &lvls.lvl0[0], &lvls.lvl0[1]) &&
		matchParent(outboard[1*64:], &lvls.lvl1[0], &lvls.lvl1[1]) &&
		matchParent(outboard[2*64:], &lvls.lvl2[0], &lvls.lvl2[1]) &&
		matchParent(outboard[3*64:], &lvls.lvl3[0], &lvls.lvl3[1]) &&
		matchParent(outboard[4*64:], &lvls.lvl3[2], &lvls.lvl3[3]) &&
		matchParent(outboard[5*64:], &lvls.lvl2[2], &lvls.lvl2[3]) &&
		matchParent(outboard[6*64:], &lvls.lvl3[4], &lvls.lvl3[5]) &&
		matchParent(outboard[7*64:], &lvls.lvl3[6], &lvls.lvl3[7]) &&
		matchParent(outboard[8*64:], &lvls.lvl1[2], &lvls.lvl1[3]) &&
		matchParent(outboard[9*64:], &lvls.lvl2[4], &lvls.lvl2[5]) &&
		matchParent(outboard[10*64:], &lvls.lvl3[8], &lvls.lvl3[9]) &&
		matchParent(outboard[11*64:], &lvls.lvl3[10], &lvls.lvl3[11]) &&
		matchParent(outboard[12*64:], &lvls.lvl2[6], &lvls.lvl2[7]) &&
		matchParent(outboard[13*64:], &lvls.lvl3[12], &lvls.lvl3[13]) &&
		matchParent(outboard[14*64:], &lvls.lvl3[14], &lvls.lvl3[15])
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

func matchPreorderLevels(
	outboard []byte,
	lvls *subtreeLevels,
	depth, maxDepth, idx, groupSize int,
	combined bool,
	obPos *int,
) bool {
	var l, r *[8]uint32
	switch depth {
	case 0:
		l, r = &lvls.lvl0[2*idx], &lvls.lvl0[2*idx+1]
	case 1:
		l, r = &lvls.lvl1[2*idx], &lvls.lvl1[2*idx+1]
	case 2:
		l, r = &lvls.lvl2[2*idx], &lvls.lvl2[2*idx+1]
	case 3:
		l, r = &lvls.lvl3[2*idx], &lvls.lvl3[2*idx+1]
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
	return matchPreorderLevels(outboard, lvls, depth+1, maxDepth, 2*idx, groupSize, combined, obPos) &&
		matchPreorderLevels(outboard, lvls, depth+1, maxDepth, 2*idx+1, groupSize, combined, obPos)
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
	groupSize := core.ChunkSize << group
	numGroups := nChunks >> group
	maxDepth := bits.TrailingZeros(uint(numGroups)) - 1 // 0..2 (3 handled above)

	src := data
	if combined {
		if maxDepth == 0 {
			// Single parent + 2 contiguous leaf groups: verify directly without leafBuf copy.
			src = outboard[64 : 64+nChunks*core.ChunkSize]
		} else {
			obPos, leafPos := 0, 0
			extractPreorderLeaves(leafBuf, outboard, 0, maxDepth, groupSize, &obPos, &leafPos)
			src = leafBuf[:nChunks*core.ChunkSize]
		}
	}

	var lvls subtreeLevels
	core.CompressChunks(&lvls.lvl3, src, nChunks, &core.IV, counter, 0)
	n := nChunks
	for range group {
		n /= 2
		core.CompressParents(&lvls.lvl3, n, &core.IV, 0)
	}

	switch maxDepth {
	case 0:
		copy(lvls.lvl0[:], lvls.lvl3[:2])
	case 1:
		copy(lvls.lvl1[:], lvls.lvl3[:4])
		core.CompressParents(&lvls.lvl3, 2, &core.IV, 0)
		copy(lvls.lvl0[:], lvls.lvl3[:2])
	case 2:
		copy(lvls.lvl2[:], lvls.lvl3[:8])
		core.CompressParents(&lvls.lvl3, 4, &core.IV, 0)
		copy(lvls.lvl1[:], lvls.lvl3[:4])
		core.CompressParents(&lvls.lvl3, 2, &core.IV, 0)
		copy(lvls.lvl0[:], lvls.lvl3[:2])
	}

	if core.ChainingValue(core.ParentNode(lvls.lvl0[0], lvls.lvl0[1], &core.IV, flags)) != cv {
		return false
	}
	obPos := 0
	return matchPreorderLevels(outboard, &lvls, 0, maxDepth, 0, groupSize, combined, &obPos)
}

// readLeafGroup reads exactly bufLen bytes from r, using pooled[:bufLen] with
// zero allocations when bufLen <= len(pooled). For larger leaf groups
// (group >= 5), it reads incrementally and grows *largeBuf only as bytes
// actually arrive from r so an untrusted length header cannot trigger upfront
// OOM or makeslice panics. Preserves io.ReadFull's io.EOF vs io.ErrUnexpectedEOF
// semantics.
func readLeafGroup(r io.Reader, pooled []byte, largeBuf *[]byte, bufLen uint64) ([]byte, error) {
	if bufLen == 0 {
		return pooled[:0], nil
	}
	if bufLen <= uint64(len(pooled)) {
		_, err := io.ReadFull(r, pooled[:bufLen])
		return pooled[:bufLen], err
	}
	if bufLen > math.MaxInt {
		if _, err := io.ReadFull(r, pooled); err != nil {
			return nil, err
		}
		return nil, errInvalidSlice
	}
	target := int(bufLen)
	if cap(*largeBuf) >= target {
		b := (*largeBuf)[:target]
		_, err := io.ReadFull(r, b)
		return b, err
	}
	// Probe the first 16 KiB into pooled so empty/short untrusted streams fail
	// with zero heap allocations.
	first := len(pooled)
	if _, err := io.ReadFull(r, pooled[:first]); err != nil {
		return nil, err
	}
	have := first
	initCap := min(target, first*2)
	b := make([]byte, have, initCap)
	copy(b, pooled[:first])
	for have < target {
		chunk := min(target-have, max(have, first))
		if cap(b) < have+chunk {
			newCap := min(target, max(cap(b)*2, have+chunk))
			nb := make([]byte, have, newCap)
			copy(nb, b)
			b = nb
		}
		b = b[:have+chunk]
		n, err := io.ReadFull(r, b[have:])
		have += n
		if err != nil {
			if errors.Is(err, io.EOF) {
				return nil, io.ErrUnexpectedEOF
			}
			return nil, err
		}
	}
	*largeBuf = b
	return b, nil
}

// Decode reads content and tree data from the provided reader(s), and
// streams the verified content to dst. It returns false if verification fails.
// If the content and tree data are interleaved, outboard should be nil.
func Decode(dst io.Writer, data, outboard io.Reader, group int, root [32]byte) (bool, error) {
	groupSize, groupShift, ok := validateGroup(group)
	if !ok {
		return false, errInvalidGroup
	}
	combined := outboard == nil
	if combined {
		if data == nil {
			return false, errNilDataReader
		}
		outboard = data
	}
	pooled := ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
	defer ioBuf16Pool.Put(pooled)
	buf := pooled[:ioBufDataSize]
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
	readParent := func(cv [8]uint32, flags uint32) (l, r [8]uint32, ok bool) {
		read(outboard, parentBuf)
		if err != nil || core.CompressCVBlock(&core.IV, parentBuf, core.FlagParent|flags) != cv {
			return [8]uint32{}, [8]uint32{}, false
		}
		return core.BytesToCV(parentBuf[:32]), core.BytesToCV(parentBuf[32:]), true
	}

	read(outboard, hdr)
	if err != nil {
		return false, err
	}
	dataLen := binary.LittleEndian.Uint64(hdr)
	if dataLen > 0 && data == nil {
		return false, errNilDataReader
	}

	var largeBuf []byte

	var enc16 *([15*64 + core.MaxSIMD*core.ChunkSize]byte)
	if group == 0 && dataLen >= 16*core.ChunkSize {
		enc16 = encodeOut16Pool.Get().(*[15*64 + core.MaxSIMD*core.ChunkSize]byte)
		defer encodeOut16Pool.Put(enc16)
	}
	var counter uint64

	// decodeSubtree16Group0 reads a full 16-chunk group=0 subtree in a single
	// ReadFull call per stream (17,344 bytes combined; 960 B outboard + 16 KiB
	// data in outboard mode), verifies it in fused SIMD, and writes all 16 KiB
	// in a single Write call. On truncation or corruption it falls back to
	// strict top-down streaming verification over the prefix already read.
	decodeSubtree16Group0 := func(cv [8]uint32, flags uint32) bool {
		if combined {
			const total = core.BaoCombined16Size
			n, rerr := io.ReadFull(data, enc16[:total])
			if rerr == nil && verifySubtree16Group0(enc16[:total], enc16[:total], cv, counter, flags, true) {
				counter += 16
				copyCombined16Payload(buf[:16*core.ChunkSize], enc16[:total])
				write(dst, buf[:16*core.ChunkSize])
				return err == nil
			}
			// Fallback: strict top-down streaming decode over enc16[:n].
			pos := 0
			var walkErr bool
			var walk func(nodeCV [8]uint32, bufLen uint64, nodeFlags uint32) bool
			walk = func(nodeCV [8]uint32, bufLen uint64, nodeFlags uint32) bool {
				if bufLen <= core.ChunkSize {
					if n-pos < int(bufLen) {
						walkErr = true
						return false
					}
					g := enc16[pos : pos+int(bufLen)]
					pos += int(bufLen)
					nd := compressGroup(g, counter)
					counter++
					nd.Flags |= nodeFlags
					if core.ChainingValue(nd) != nodeCV {
						return false
					}
					write(dst, g)
					return err == nil
				}
				if n-pos < 64 {
					walkErr = true
					return false
				}
				l := core.BytesToCV(enc16[pos : pos+32])
				r := core.BytesToCV(enc16[pos+32 : pos+64])
				pos += 64
				if core.ChainingValue(core.ParentNode(l, r, &core.IV, nodeFlags)) != nodeCV {
					return false
				}
				mid := bufLen / 2
				return walk(l, mid, 0) && walk(r, bufLen-mid, 0)
			}
			ok := walk(cv, 16*core.ChunkSize, flags)
			if walkErr && err == nil {
				if rerr == io.ErrUnexpectedEOF && pos == n {
					err = io.EOF
				} else {
					err = rerr
				}
			}
			return ok
		}

		// Outboard group=0: 1 ReadFull of 15*64 = 960 B parents + 1 ReadFull of 16 KiB data.
		const obTotal = 15 * 64
		const dataTotal = 16 * core.ChunkSize
		obN, obErr := io.ReadFull(outboard, enc16[:obTotal])
		dataN := 0
		var dataErr error
		dataLoaded := false
		if obErr == nil {
			dataLoaded = true
			dataN, dataErr = io.ReadFull(data, buf[:dataTotal])
			if dataErr == nil && verifySubtree16Group0(buf[:dataTotal], enc16[:obTotal], cv, counter, flags, false) {
				counter += 16
				write(dst, buf[:dataTotal])
				return err == nil
			}
		}

		// Fallback: strict top-down streaming verification over already-read
		// outboard prefix enc16[:obN] and data prefix (or live data reader).
		obPos := 0
		dataPos := 0
		var obWalkErr, dataWalkErr bool
		var walk func(nodeCV [8]uint32, bufLen uint64, nodeFlags uint32) bool
		walk = func(nodeCV [8]uint32, bufLen uint64, nodeFlags uint32) bool {
			if bufLen <= core.ChunkSize {
				var g []byte
				if dataLoaded {
					if dataN-dataPos < int(bufLen) {
						dataWalkErr = true
						return false
					}
					g = buf[dataPos : dataPos+int(bufLen)]
					dataPos += int(bufLen)
				} else {
					g = read(data, buf[:bufLen])
					if err != nil {
						return false
					}
				}
				nd := compressGroup(g, counter)
				counter++
				nd.Flags |= nodeFlags
				if core.ChainingValue(nd) != nodeCV {
					return false
				}
				write(dst, g)
				return err == nil
			}
			if obN-obPos < 64 {
				obWalkErr = true
				return false
			}
			l := core.BytesToCV(enc16[obPos : obPos+32])
			r := core.BytesToCV(enc16[obPos+32 : obPos+64])
			obPos += 64
			if core.ChainingValue(core.ParentNode(l, r, &core.IV, nodeFlags)) != nodeCV {
				return false
			}
			mid := bufLen / 2
			return walk(l, mid, 0) && walk(r, bufLen-mid, 0)
		}
		ok := walk(cv, dataTotal, flags)
		if err == nil {
			if obWalkErr {
				if obErr == io.ErrUnexpectedEOF && obPos == obN {
					err = io.EOF
				} else {
					err = obErr
				}
			} else if dataWalkErr {
				if dataErr == io.ErrUnexpectedEOF && dataPos == dataN {
					err = io.EOF
				} else {
					err = dataErr
				}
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
		var expected [core.MaxSIMD][8]uint32
		leafRead := 0
		gSize := int(groupSize)

		// Verify internal parents top-down while reading pre-order stream.
		var walk func(nodeCV [8]uint32, depth, idx int, nodeFlags uint32) bool
		walk = func(nodeCV [8]uint32, depth, idx int, nodeFlags uint32) bool {
			l, r, ok := readParent(nodeCV, nodeFlags)
			if !ok {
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
				nRead := leafRead >> (groupShift & 63)
				for i := range nRead {
					g := buf[i*gSize : (i+1)*gSize]
					n := compressGroup(g, counter)
					counter += uint64(1) << uint(group)
					if core.ChainingValue(n) != expected[i] {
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
			n, rerr := io.ReadFull(data, buf[:nChunks*core.ChunkSize])
			if rerr != nil {
				// Partial read: verify complete groups that arrived before EOF.
				nComplete := n >> (groupShift & 63)
				for i := range nComplete {
					g := buf[i*gSize : (i+1)*gSize]
					node := compressGroup(g, counter)
					counter += uint64(1) << uint(group)
					if core.ChainingValue(node) != expected[i] {
						return false
					}
					write(dst, g)
					if err != nil {
						return false
					}
				}
				if rerr == io.ErrUnexpectedEOF && n == nComplete*gSize {
					err = io.EOF
				} else {
					err = rerr
				}
				return false
			}
		}

		// Hash all nChunks in SIMD!
		var got [core.MaxSIMD][8]uint32
		core.CompressChunks(&got, buf[:nChunks*core.ChunkSize], nChunks, &core.IV, counter, 0)
		counter += uint64(nChunks)
		cur := nChunks
		for range group {
			cur /= 2
			core.CompressParents(&got, cur, &core.IV, 0)
		}
		for i := range numGroups {
			if got[i] != expected[i] {
				if i > 0 {
					write(dst, buf[:i*gSize])
				}
				return false
			}
		}
		write(dst, buf[:nChunks*core.ChunkSize])
		return err == nil
	}

	var rec func(cv [8]uint32, bufLen uint64, flags uint32) bool
	rec = func(cv [8]uint32, bufLen uint64, flags uint32) bool {
		if err != nil {
			return false
		}
		if bufLen <= groupSize {
			var g []byte
			g, err = readLeafGroup(data, buf, &largeBuf, bufLen)
			if err != nil {
				return false
			}
			n := compressGroup(g, counter)
			counter += bufLen / core.ChunkSize
			n.Flags |= flags
			valid := cv == core.ChainingValue(n)
			if valid && len(g) > 0 {
				write(dst, g)
			}
			return valid && err == nil
		}
		if group < 4 && bufLen == 16*core.ChunkSize {
			if group == 0 {
				return decodeSubtree16Group0(cv, flags)
			}
			return decodeSubtreeSIMD(cv, 16, flags)
		}
		if group < 3 && bufLen == 8*core.ChunkSize {
			return decodeSubtreeSIMD(cv, 8, flags)
		}
		l, r, ok := readParent(cv, flags)
		if !ok {
			return false
		}
		mid := leftSplit(bufLen)
		return rec(l, mid, 0) && rec(r, bufLen-mid, 0)
	}

	valid := rec(core.BytesToCV(root[:]), dataLen, core.FlagRoot)
	return valid, err
}

const (
	// parallelBaoMinSubtree is the minimum subtree size assigned to a parallel
	// Bao worker (64 KiB matches physical core counts on 1 MiB inputs while
	// keeping 64 KiB inputs zero-overhead serial).
	parallelBaoMinSubtree  = 64 * core.ChunkSize
	parallelBaoMinInputLen = 128 * core.ChunkSize
	parallelBaoMaxSubtrees = 128
)

// encNode is compactly laid out (104 B vs 120 B) using int16 tree indices.
type encNode struct {
	dst      []byte
	data     []byte
	counter  uint64
	cv       [8]uint32
	flags    uint32
	leftIdx  int16
	rightIdx int16
	leafSlot int16
}

// encTreeState pools all parallel Bao encoding metadata so encodeSliceParallel
// avoids ~35.5 KiB of per-call heap allocations.
type encTreeState struct {
	nodes      [2*parallelBaoMaxSubtrees - 1]encNode
	leafNodes  [parallelBaoMaxSubtrees]int16
	cvs        [parallelBaoMaxSubtrees]parallel.PaddedCV
	numNodes   int
	numLeaves  int
	target     uint64
	groupSize  uint64
	groupShift uint
	outboard   bool
	next       atomic.Uint64
	wg         sync.WaitGroup
}

var encTreeStatePool = sync.Pool{
	New: func() any { return new(encTreeState) },
}

func (s *encTreeState) build(d, in []byte, counter uint64, flags uint32) int16 {
	idx := int16(s.numNodes)
	s.numNodes++
	bl := uint64(len(in))
	if bl <= s.target || bl <= s.groupSize || s.numNodes+2 > len(s.nodes) {
		slot := int16(s.numLeaves)
		s.leafNodes[slot] = idx
		s.numLeaves++
		s.nodes[idx] = encNode{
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
	mid := leftSplit(bl)
	llen, _ := subtreeEncodedSize(mid, s.groupShift, s.outboard)
	lIdx := s.build(d[64:64+llen], in[:mid], counter, 0)
	rIdx := s.build(d[64+llen:], in[mid:], counter+mid/core.ChunkSize, 0)
	s.nodes[idx] = encNode{
		dst:      d,
		flags:    flags,
		leftIdx:  lIdx,
		rightIdx: rIdx,
		leafSlot: -1,
	}
	return idx
}

func encodeLeafStaticWorker(s *encTreeState, slot int, group int) {
	defer s.wg.Done()
	nd := &s.nodes[s.leafNodes[slot]]
	s.cvs[slot].CV = encodeSlice(nd.dst, nd.data, group, nd.counter, nd.flags, s.outboard)
}

func encodeLeafDynamicLoop(s *encTreeState, group int) {
	for {
		i := int(s.next.Add(1) - 1)
		if i >= s.numLeaves {
			return
		}
		nd := &s.nodes[s.leafNodes[i]]
		s.cvs[i].CV = encodeSlice(nd.dst, nd.data, group, nd.counter, nd.flags, s.outboard)
	}
}

func encodeLeafDynamicWorker(s *encTreeState, group int) {
	defer s.wg.Done()
	encodeLeafDynamicLoop(s, group)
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

func encodeSliceParallel(dst, data []byte, group int, outboard bool, maxThreads int) [8]uint32 {
	groupShift := uint(10 + group)
	groupSize := uint64(1) << (groupShift & 63)
	bufLen := uint64(len(data))
	procs := parallel.ResolveWorkers(maxThreads)
	if procs <= 1 || bufLen <= groupSize || bufLen < parallelBaoMinInputLen {
		return encodeSlice(dst, data, group, 0, core.FlagRoot, outboard)
	}
	// Oversubscribe subtrees up to 4x procs (capped at parallelBaoMaxSubtrees)
	// so large inputs dynamically balance across heterogeneous or >32-core CPUs,
	// while keeping small parallel inputs statically mapped 1:1 per core.
	desired := min(procs*4, parallelBaoMaxSubtrees)
	target := max(uint64(parallelBaoMinSubtree), (bufLen+uint64(desired)-1)/uint64(desired), groupSize)
	target = uint64(1) << bits.Len64(target-1)

	s := encTreeStatePool.Get().(*encTreeState)
	s.numNodes = 0
	s.numLeaves = 0
	s.target = target
	s.groupSize = groupSize
	s.groupShift = groupShift
	s.outboard = outboard

	s.build(dst, data, 0, core.FlagRoot)
	if s.numLeaves <= 1 {
		clear(s.nodes[:s.numNodes])
		encTreeStatePool.Put(s)
		return encodeSlice(dst, data, group, 0, core.FlagRoot, outboard)
	}

	if s.numLeaves <= procs {
		for i := range s.numLeaves - 1 {
			s.wg.Add(1)
			go encodeLeafStaticWorker(s, i, group)
		}
		lastNd := &s.nodes[s.leafNodes[s.numLeaves-1]]
		s.cvs[s.numLeaves-1].CV = encodeSlice(lastNd.dst, lastNd.data, group, lastNd.counter, lastNd.flags, outboard)
		s.wg.Wait()
	} else {
		s.next.Store(0)
		workers := min(procs, s.numLeaves)
		for range workers - 1 {
			s.wg.Add(1)
			go encodeLeafDynamicWorker(s, group)
		}
		encodeLeafDynamicLoop(s, group)
		s.wg.Wait()
	}

	for i := s.numNodes - 1; i >= 0; i-- {
		nd := &s.nodes[i]
		if nd.leftIdx < 0 {
			nd.cv = s.cvs[nd.leafSlot].CV
			continue
		}
		l := &s.nodes[nd.leftIdx].cv
		r := &s.nodes[nd.rightIdx].cv
		putParent(nd.dst[:64], l, r)
		nd.cv = core.ChainingValue(core.ParentNode(*l, *r, &core.IV, nd.flags))
	}
	root := s.nodes[0].cv
	clear(s.nodes[:s.numNodes])
	encTreeStatePool.Put(s)
	return root
}

// EncodeAppend appends the Bao encoding of data to dst using o and returns the
// extended slice along with the 256-bit BLAKE3 root hash. When dst has
// sufficient spare capacity (at least EncodedSize(len(data), o.Group, o.Outboard)),
// no output buffer allocation occurs.
func (o Options) EncodeAppend(dst, data []byte) ([]byte, [32]byte) {
	_, groupShift, ok := validateGroup(o.Group)
	if !ok {
		panic(errInvalidGroup)
	}
	sz, ok := encodedSizeU64(uint64(len(data)), groupShift, o.Outboard)
	if !ok || sz > math.MaxInt {
		panic(errInvalidSlice)
	}
	encSize := int(sz)
	dst = slices.Grow(dst, encSize)
	oldLen := len(dst)
	dst = dst[:oldLen+encSize]
	out := dst[oldLen:]
	binary.LittleEndian.PutUint64(out[:8], uint64(len(data)))
	var root [8]uint32
	if uint64(len(data)) >= parallelBaoMinInputLen && parallel.ResolveWorkers(o.MaxThreads) > 1 {
		root = encodeSliceParallel(out[8:], data, o.Group, o.Outboard, o.MaxThreads)
	} else {
		root = encodeSlice(out[8:], data, o.Group, 0, core.FlagRoot, o.Outboard)
	}
	return dst, core.CVToBytes(root)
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
// zero-copy via core.CompressSubtree16Combined, and 2-group subtrees verify
// directly without staging).
func needsVerifyLeafBuf(group int, bufLen uint64, combined bool) bool {
	if !combined || group >= 4 || bufLen <= uint64(core.ChunkSize)<<uint(group+1) {
		return false
	}
	if group == 0 && bufLen&(16*core.ChunkSize-1) == 0 {
		return false
	}
	return true
}

func verifySliceWithPool(cv [8]uint32, d, ob []byte, group int, groupSize uint64, groupShift uint, bufLen, counter uint64, flags uint32, combined bool) bool {
	var leafBuf []byte
	if needsVerifyLeafBuf(group, bufLen, combined) {
		pooled := ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
		defer ioBuf16Pool.Put(pooled)
		leafBuf = pooled[:ioBufDataSize]
	}
	return verifySliceSerial(cv, d, ob, group, groupSize, groupShift, bufLen, counter, flags, combined, leafBuf)
}

func verifySliceSerial(cv [8]uint32, d, ob []byte, group int, groupSize uint64, groupShift uint, bufLen, counter uint64, flags uint32, combined bool, leafBuf []byte) bool {
	if bufLen <= groupSize {
		return verifyLeafGroup(d[:bufLen], counter, flags, cv)
	}
	if group < 4 && bufLen == 16*core.ChunkSize {
		return parseAndVerifySubtreeBuf(d, ob, group, 16, cv, counter, flags, combined, leafBuf)
	}
	if group < 3 && bufLen == 8*core.ChunkSize {
		return parseAndVerifySubtreeBuf(d, ob, group, 8, cv, counter, flags, combined, leafBuf)
	}
	if group < 2 && bufLen == 4*core.ChunkSize {
		return parseAndVerifySubtreeBuf(d, ob, group, 4, cv, counter, flags, combined, leafBuf)
	}
	if group == 0 && bufLen == 2*core.ChunkSize {
		return parseAndVerifySubtreeBuf(d, ob, group, 2, cv, counter, flags, combined, leafBuf)
	}
	p := ob[:64]
	if core.CompressCVBlock(&core.IV, p, core.FlagParent|flags) != cv {
		return false
	}
	l := core.BytesToCV(p[:32])
	r := core.BytesToCV(p[32:64])
	mid := leftSplit(bufLen)
	lObLen, _ := subtreeEncodedSize(mid, groupShift, !combined)
	if combined {
		return verifySliceSerial(l, ob[64:64+lObLen], ob[64:64+lObLen], group, groupSize, groupShift, mid, counter, 0, true, leafBuf) &&
			verifySliceSerial(r, ob[64+lObLen:], ob[64+lObLen:], group, groupSize, groupShift, bufLen-mid, counter+mid/core.ChunkSize, 0, true, leafBuf)
	}
	return verifySliceSerial(l, d[:mid], ob[64:64+lObLen], group, groupSize, groupShift, mid, counter, 0, false, leafBuf) &&
		verifySliceSerial(r, d[mid:], ob[64+lObLen:], group, groupSize, groupShift, bufLen-mid, counter+mid/core.ChunkSize, 0, false, leafBuf)
}

type verifyTask struct {
	cv      [8]uint32
	d       []byte
	ob      []byte
	bufLen  uint64
	counter uint64
	flags   uint32
}

// verifyTaskState pools parallel Bao verification tasks and synchronization
// state, eliminating ~16.1 KiB of per-call heap allocations.
type verifyTaskState struct {
	tasks      [parallelBaoMaxSubtrees]verifyTask
	numTasks   int
	target     uint64
	groupSize  uint64
	groupShift uint
	combined   bool
	next       atomic.Uint64
	failed     atomic.Bool
	wg         sync.WaitGroup
}

var verifyTaskStatePool = sync.Pool{
	New: func() any { return new(verifyTaskState) },
}

func (s *verifyTaskState) collect(cv [8]uint32, dataSlice, obSlice []byte, bufLen, counter uint64, flags uint32) bool {
	if bufLen <= s.target || bufLen <= s.groupSize || s.numTasks >= len(s.tasks)-1 {
		s.tasks[s.numTasks] = verifyTask{
			cv:      cv,
			d:       dataSlice,
			ob:      obSlice,
			bufLen:  bufLen,
			counter: counter,
			flags:   flags,
		}
		s.numTasks++
		return true
	}
	p := obSlice[:64]
	if core.CompressCVBlock(&core.IV, p, core.FlagParent|flags) != cv {
		return false
	}
	l := core.BytesToCV(p[:32])
	r := core.BytesToCV(p[32:64])
	mid := leftSplit(bufLen)
	lObLen, _ := subtreeEncodedSize(mid, s.groupShift, !s.combined)
	if s.combined {
		return s.collect(l, obSlice[64:64+lObLen], obSlice[64:64+lObLen], mid, counter, 0) &&
			s.collect(r, obSlice[64+lObLen:], obSlice[64+lObLen:], bufLen-mid, counter+mid/core.ChunkSize, 0)
	}
	return s.collect(l, dataSlice[:mid], obSlice[64:64+lObLen], mid, counter, 0) &&
		s.collect(r, dataSlice[mid:], obSlice[64+lObLen:], bufLen-mid, counter+mid/core.ChunkSize, 0)
}

func verifyLeafStaticWorker(s *verifyTaskState, idx int, group int) {
	defer s.wg.Done()
	if s.failed.Load() {
		return
	}
	t := s.tasks[idx]
	if !verifySliceWithPool(t.cv, t.d, t.ob, group, s.groupSize, s.groupShift, t.bufLen, t.counter, t.flags, s.combined) {
		s.failed.Store(true)
	}
}

func verifyLeafDynamicLoop(s *verifyTaskState, group int) {
	var pooled *([ioBufTotalSize]byte)
	var leafBuf []byte
	defer func() {
		if pooled != nil {
			ioBuf16Pool.Put(pooled)
		}
	}()
	for {
		if s.failed.Load() {
			return
		}
		i := int(s.next.Add(1) - 1)
		if i >= s.numTasks {
			return
		}
		t := s.tasks[i]
		if leafBuf == nil && needsVerifyLeafBuf(group, t.bufLen, s.combined) {
			pooled = ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
			leafBuf = pooled[:ioBufDataSize]
		}
		if !verifySliceSerial(t.cv, t.d, t.ob, group, s.groupSize, s.groupShift, t.bufLen, t.counter, t.flags, s.combined, leafBuf) {
			s.failed.Store(true)
			return
		}
	}
}

func verifyLeafDynamicWorker(s *verifyTaskState, group int) {
	defer s.wg.Done()
	verifyLeafDynamicLoop(s, group)
}

func verifySliceParallel(rootCV [8]uint32, d, ob []byte, group int, groupSize uint64, groupShift uint, dataLen uint64, combined bool, maxThreads int) bool {
	procs := parallel.ResolveWorkers(maxThreads)
	if procs <= 1 || dataLen <= groupSize || dataLen < parallelBaoMinInputLen {
		return verifySliceWithPool(rootCV, d, ob, group, groupSize, groupShift, dataLen, 0, core.FlagRoot, combined)
	}
	desired := min(procs*4, parallelBaoMaxSubtrees)
	target := max(uint64(parallelBaoMinSubtree), (dataLen+uint64(desired)-1)/uint64(desired), groupSize)
	target = uint64(1) << bits.Len64(target-1)

	s := verifyTaskStatePool.Get().(*verifyTaskState)
	s.numTasks = 0
	s.target = target
	s.groupSize = groupSize
	s.groupShift = groupShift
	s.combined = combined
	s.failed.Store(false)

	if !s.collect(rootCV, d, ob, dataLen, 0, core.FlagRoot) {
		clear(s.tasks[:s.numTasks])
		verifyTaskStatePool.Put(s)
		return false
	}

	if s.numTasks <= procs {
		for i := range s.numTasks - 1 {
			s.wg.Add(1)
			go verifyLeafStaticWorker(s, i, group)
		}
		last := s.tasks[s.numTasks-1]
		if !s.failed.Load() && !verifySliceWithPool(last.cv, last.d, last.ob, group, groupSize, groupShift, last.bufLen, last.counter, last.flags, combined) {
			s.failed.Store(true)
		}
		s.wg.Wait()
	} else {
		s.next.Store(0)
		workers := min(procs, s.numTasks)
		for range workers - 1 {
			s.wg.Add(1)
			go verifyLeafDynamicWorker(s, group)
		}
		verifyLeafDynamicLoop(s, group)
		s.wg.Wait()
	}
	ok := !s.failed.Load()
	clear(s.tasks[:s.numTasks])
	verifyTaskStatePool.Put(s)
	return ok
}

// VerifyBuf verifies the Bao encoding and root (i.e. BLAKE3 hash) for data
// using o.Group and o.MaxThreads. If the content and tree data are interleaved,
// outboard should be nil.
func (o Options) VerifyBuf(data, outboard []byte, root [32]byte) bool {
	groupSize, groupShift, ok := validateGroup(o.Group)
	if !ok {
		return false
	}
	combined := outboard == nil
	if combined {
		outboard = data
	}
	if len(outboard) < 8 {
		return false
	}
	dataLen := binary.LittleEndian.Uint64(outboard[:8])
	if combined {
		if dataLen > uint64(len(outboard)-8) {
			return false
		}
	} else if uint64(len(data)) != dataLen {
		return false
	}
	subLen, ok := subtreeEncodedSize(dataLen, groupShift, !combined)
	if !ok || uint64(len(outboard)-8) != subLen {
		return false
	}
	if dataLen == 0 {
		return root == emptyRoot
	}
	if dataLen <= core.ChunkSize {
		src := data
		if combined {
			src = outboard[8:]
		}
		var got [32]byte
		core.Sum256ChunkInto(&got, src)
		return got == root
	}

	rootCV := core.BytesToCV(root[:])
	if dataLen >= parallelBaoMinInputLen && parallel.ResolveWorkers(o.MaxThreads) > 1 {
		if combined {
			return verifySliceParallel(rootCV, outboard[8:], outboard[8:], o.Group, groupSize, groupShift, dataLen, true, o.MaxThreads)
		}
		return verifySliceParallel(rootCV, data, outboard[8:], o.Group, groupSize, groupShift, dataLen, false, o.MaxThreads)
	}
	if combined {
		return verifySliceWithPool(rootCV, outboard[8:], outboard[8:], o.Group, groupSize, groupShift, dataLen, 0, core.FlagRoot, true)
	}
	return verifySliceWithPool(rootCV, data, outboard[8:], o.Group, groupSize, groupShift, dataLen, 0, core.FlagRoot, false)
}

// VerifyBuf verifies the Bao encoding and root (i.e. BLAKE3 hash) for data.
// If the content and tree data are interleaved, outboard should be nil.
func VerifyBuf(data, outboard []byte, group int, root [32]byte) bool {
	return (Options{Group: group}).VerifyBuf(data, outboard, root)
}

// ExtractSlice returns the slice encoding for the given offset and length. When
// extracting from an outboard encoding, data should contain only the chunk
// groups that will be present in the slice (see [SliceDataRange]).
//
// If the encoding (outboard, or data for a combined encoding) implements
// io.Seeker, the subtrees outside the slice are skipped instead of read.
func ExtractSlice(dst io.Writer, data, outboard io.Reader, group int, offset uint64, length uint64) error {
	groupSize, groupShift, ok := validateGroup(group)
	if !ok {
		return errInvalidGroup
	}
	combinedEncoding := outboard == nil
	if combinedEncoding {
		if data == nil {
			return errNilDataReader
		}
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

	pooled := ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
	defer ioBuf16Pool.Put(pooled)
	hdr := pooled[ioBufHdrOff : ioBufHdrOff+8]
	if _, err := io.ReadFull(outboard, hdr); err != nil {
		return err
	}
	dataLen := binary.LittleEndian.Uint64(hdr)
	if dataLen > 0 && data == nil {
		return errNilDataReader
	}
	effStart, effEnd, ok := effectiveSliceSpan(dataLen, offset, length)
	if !ok {
		return errInvalidSlice
	}
	if _, ok := encodedSizeU64(dataLen, groupShift, !combinedEncoding); !ok {
		return errInvalidSlice
	}
	if _, err := dst.Write(hdr); err != nil {
		return err
	}

	buf := pooled[:ioBufDataSize]

	var err error
	read := func(r io.Reader, n uint64, copyOut bool) {
		var copied uint64
		for err == nil && n > 0 {
			chunk := min(n, ioBufDataSize)
			var m int
			m, err = io.ReadFull(r, buf[:chunk])
			if errors.Is(err, io.EOF) && copied > 0 {
				err = io.ErrUnexpectedEOF
			}
			if err == nil && copyOut {
				_, err = dst.Write(buf[:m])
			}
			copied += uint64(m)
			n -= chunk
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
		inSlice := nodeOverlaps(pos, bufLen, effStart, effEnd)
		if err != nil {
			return
		} else if !inSlice && seeker != nil {
			if subLen, ok := subtreeEncodedSize(bufLen, groupShift, !combinedEncoding); ok && subLen <= math.MaxInt64 {
				skip(subLen)
				return
			}
		}
		if bufLen <= groupSize {
			if combinedEncoding || inSlice {
				read(data, bufLen, inSlice)
			}
			return
		}
		read(outboard, 64, inSlice)
		mid := leftSplit(bufLen)
		rec(pos, mid)
		rec(pos+mid, bufLen-mid)
	}
	rec(0, dataLen)
	return err
}

// DecodeSlice reads from data, which must contain a slice encoding for the
// given offset and length, and streams verified content to dst. It returns
// false if verification fails.
func DecodeSlice(dst io.Writer, data io.Reader, group int, offset, length uint64, root [32]byte) (bool, error) {
	if data == nil {
		return false, errNilDataReader
	}
	groupSize, _, ok := validateGroup(group)
	if !ok {
		return false, errInvalidGroup
	}
	pooled := ioBuf16Pool.Get().(*[ioBufTotalSize]byte)
	defer ioBuf16Pool.Put(pooled)
	buf := pooled[:ioBufDataSize]
	parentBuf := pooled[ioBufParentOff : ioBufParentOff+64]
	hdr := pooled[ioBufHdrOff : ioBufHdrOff+8]

	var err error
	if _, err = io.ReadFull(data, hdr); err != nil {
		return false, err
	}
	dataLen := binary.LittleEndian.Uint64(hdr)
	effStart, effEnd, ok := effectiveSliceSpan(dataLen, offset, length)
	if !ok {
		return false, errInvalidSlice
	}

	var largeBuf []byte

	read := func(n uint64) []byte {
		if err != nil {
			return nil
		}
		var g []byte
		g, err = readLeafGroup(data, buf, &largeBuf, n)
		return g
	}
	readParent := func(cv [8]uint32, flags uint32) (l, r [8]uint32, ok bool) {
		if err == nil {
			_, err = io.ReadFull(data, parentBuf)
		}
		if err != nil || core.CompressCVBlock(&core.IV, parentBuf, core.FlagParent|flags) != cv {
			return [8]uint32{}, [8]uint32{}, false
		}
		return core.BytesToCV(parentBuf[:32]), core.BytesToCV(parentBuf[32:]), true
	}
	write := func(p []byte) {
		if err == nil && len(p) > 0 {
			_, err = dst.Write(p)
		}
	}
	var rec func(cv [8]uint32, pos, bufLen uint64, flags uint32) bool
	rec = func(cv [8]uint32, pos, bufLen uint64, flags uint32) bool {
		inSlice := nodeOverlaps(pos, bufLen, effStart, effEnd)
		if err != nil {
			return false
		}
		if !inSlice {
			return true
		}
		if bufLen <= groupSize {
			g := read(bufLen)
			if err != nil {
				return false
			}
			n := compressGroup(g, pos/core.ChunkSize)
			n.Flags |= flags
			valid := cv == core.ChainingValue(n)
			if valid && length > 0 {
				p := g
				end := offset + length
				if pos+bufLen > end {
					p = p[:end-pos]
				}
				if pos < offset {
					p = p[offset-pos:]
				}
				write(p)
			}
			return valid && err == nil
		}
		l, r, ok := readParent(cv, flags)
		if !ok {
			return false
		}
		mid := leftSplit(bufLen)
		return rec(l, pos, mid, 0) && rec(r, pos+mid, bufLen-mid, 0)
	}

	valid := rec(core.BytesToCV(root[:]), 0, dataLen, core.FlagRoot)
	return valid, err
}

type sliceVerifier struct {
	data      []byte
	out       []byte
	inPos     int
	group     int
	groupSize uint64
	offset    uint64
	end       uint64
	length    uint64
	effStart  uint64
	effEnd    uint64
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

func (sv *sliceVerifier) verifyCompleteSubtree(nChunks int, cv [8]uint32, pos uint64, flags uint32) bool {
	subLen := ((nChunks>>sv.group)-1)*64 + nChunks*core.ChunkSize
	if len(sv.data)-sv.inPos < subLen {
		return false
	}
	sub := sv.data[sv.inPos : sv.inPos+subLen]
	sv.inPos += subLen
	if sv.group == 0 && nChunks == 16 {
		if !verifySubtree16Group0(sub, sub, cv, pos/core.ChunkSize, flags, true) {
			return false
		}
		oldLen := len(sv.out)
		sv.out = sv.out[:oldLen+16*core.ChunkSize]
		copyCombined16Payload(sv.out[oldLen:], sub)
		return true
	}
	if nChunks>>sv.group == 2 {
		// Single parent + 2 contiguous leaf groups: verify zero-copy without leafBuf.
		if !parseAndVerifySubtreeBuf(sub, sub, sv.group, nChunks, cv, pos/core.ChunkSize, flags, true, nil) {
			return false
		}
		sv.out = append(sv.out, sub[64:64+nChunks*core.ChunkSize]...)
		return true
	}
	lb := sv.getLeafBuf()
	if !parseAndVerifySubtreeBuf(sub, sub, sv.group, nChunks, cv, pos/core.ChunkSize, flags, true, lb) {
		return false
	}
	sv.out = append(sv.out, lb[:nChunks*core.ChunkSize]...)
	return true
}

func (sv *sliceVerifier) verifyLeaf(cv [8]uint32, pos, bufLen uint64, flags uint32) bool {
	if bufLen > uint64(len(sv.data)-sv.inPos) {
		return false
	}
	g := sv.data[sv.inPos : sv.inPos+int(bufLen)]
	sv.inPos += int(bufLen)
	if !verifyLeafGroup(g, pos/core.ChunkSize, flags, cv) {
		return false
	}
	if sv.length > 0 {
		p := g
		if pos+bufLen > sv.end {
			p = p[:sv.end-pos]
		}
		if pos < sv.offset {
			p = p[sv.offset-pos:]
		}
		sv.out = append(sv.out, p...)
	}
	return true
}

// verify authenticates the subtree [pos, pos+bufLen) against cv.
// Caller guarantees [pos, pos+bufLen) overlaps [sv.effStart, sv.effEnd) with bufLen > 0.
func (sv *sliceVerifier) verify(cv [8]uint32, pos, bufLen uint64, flags uint32) bool {
	for {
		if bufLen <= sv.groupSize {
			return sv.verifyLeaf(cv, pos, bufLen, flags)
		}
		// Fast paths: complete 16-, 8-, 4-, or 2-chunk subtree contained entirely
		// within [offset, offset+length).
		if sv.length > 0 && pos >= sv.offset && pos+bufLen <= sv.end {
			switch {
			case sv.group < 4 && bufLen == 16*core.ChunkSize:
				return sv.verifyCompleteSubtree(16, cv, pos, flags)
			case sv.group < 3 && bufLen == 8*core.ChunkSize:
				return sv.verifyCompleteSubtree(8, cv, pos, flags)
			case sv.group < 2 && bufLen == 4*core.ChunkSize:
				return sv.verifyCompleteSubtree(4, cv, pos, flags)
			case sv.group == 0 && bufLen == 2*core.ChunkSize:
				return sv.verifyCompleteSubtree(2, cv, pos, flags)
			}
		}
		if len(sv.data)-sv.inPos < 64 {
			return false
		}
		p := sv.data[sv.inPos : sv.inPos+64]
		sv.inPos += 64
		got := core.CompressCVBlock(&core.IV, p, core.FlagParent|flags)
		if !cvEqual(&got, &cv) {
			return false
		}
		mid := leftSplit(bufLen)
		leftEnd := pos + mid
		leftOverlaps := sv.effStart < leftEnd
		rightOverlaps := leftEnd < sv.effEnd
		if leftOverlaps {
			l := core.BytesToCV(p[:32])
			if !rightOverlaps {
				cv = l
				bufLen = mid
				flags = 0
				continue
			}
			r := core.BytesToCV(p[32:64])
			if !sv.verify(l, pos, mid, 0) {
				return false
			}
			cv = r
			pos = leftEnd
			bufLen -= mid
			flags = 0
			continue
		}
		cv = core.BytesToCV(p[32:64])
		pos = leftEnd
		bufLen -= mid
		flags = 0
	}
}

// VerifySliceAppend verifies the Bao slice encoding in data and appends the
// verified bytes to dst. When dst has at least length bytes of spare capacity,
// no output buffer allocation occurs. On verification failure, it returns
// dst[:len(dst)], false without exposing unverified bytes.
func VerifySliceAppend(dst, data []byte, group int, offset, length uint64, root [32]byte) ([]byte, bool) {
	oldLen := len(dst)
	groupSize, _, ok := validateGroup(group)
	if !ok || len(data) < 8 {
		return dst, false
	}
	dataLen := binary.LittleEndian.Uint64(data[:8])
	effStart, effEnd, ok := effectiveSliceSpan(dataLen, offset, length)
	if !ok || length > uint64(len(data)-8) {
		return dst, false
	}
	if dataLen == 0 {
		return dst, len(data) == 8 && root == emptyRoot
	}
	sv := sliceVerifier{
		data:      data,
		out:       slices.Grow(dst, int(length)),
		inPos:     8,
		group:     group,
		groupSize: groupSize,
		offset:    offset,
		end:       offset + length,
		length:    length,
		effStart:  effStart,
		effEnd:    effEnd,
	}
	valid := sv.verify(core.BytesToCV(root[:]), 0, dataLen, core.FlagRoot) && sv.inPos == len(data)
	if sv.pooled != nil {
		ioBuf16Pool.Put(sv.pooled)
	}
	if !valid {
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

// chunkRangeVerifier is a zero-allocation stack verifier shared by VerifyChunk
// (full outboard, sparse=false) and VerifyChunkWithProof (sparse pre-order
// parents, sparse=true).
type chunkRangeVerifier struct {
	chunks     []byte
	parents    []byte
	cPos       int
	pPos       int
	group      int
	groupShift uint
	groupSize  uint64
	offset     uint64
	end        uint64
	sparse     bool
}

func (v *chunkRangeVerifier) verifyCompleteSubtree(nChunks int, cv [8]uint32, pos uint64, flags uint32) bool {
	obLen := ((nChunks >> v.group) - 1) * 64
	dataBytes := nChunks * core.ChunkSize
	if len(v.chunks)-v.cPos < dataBytes || len(v.parents)-v.pPos < obLen {
		return false
	}
	d := v.chunks[v.cPos : v.cPos+dataBytes]
	ob := v.parents[v.pPos : v.pPos+obLen]
	v.cPos += dataBytes
	v.pPos += obLen
	return parseAndVerifySubtreeBuf(d, ob, v.group, nChunks, cv, pos/core.ChunkSize, flags, false, nil)
}

// verify authenticates the subtree [pos, pos+bufLen) against cv.
// Caller guarantees [pos, pos+bufLen) overlaps [v.offset, v.end) with bufLen > 0.
func (v *chunkRangeVerifier) verify(cv [8]uint32, pos, bufLen uint64, flags uint32) bool {
	var trailSkip uint64
	for {
		if bufLen <= v.groupSize {
			if bufLen > uint64(len(v.chunks)-v.cPos) {
				return false
			}
			g := v.chunks[v.cPos : v.cPos+int(bufLen)]
			v.cPos += int(bufLen)
			if !verifyLeafGroup(g, pos/core.ChunkSize, flags, cv) {
				return false
			}
			break
		}
		// Fast paths: complete 16-, 8-, 4-, or 2-chunk subtree contained within chunks.
		if pos >= v.offset && pos+bufLen <= v.end {
			switch {
			case v.group < 4 && bufLen == 16*core.ChunkSize:
				if !v.verifyCompleteSubtree(16, cv, pos, flags) {
					return false
				}
				goto done
			case v.group < 3 && bufLen == 8*core.ChunkSize:
				if !v.verifyCompleteSubtree(8, cv, pos, flags) {
					return false
				}
				goto done
			case v.group < 2 && bufLen == 4*core.ChunkSize:
				if !v.verifyCompleteSubtree(4, cv, pos, flags) {
					return false
				}
				goto done
			case v.group == 0 && bufLen == 2*core.ChunkSize:
				if !v.verifyCompleteSubtree(2, cv, pos, flags) {
					return false
				}
				goto done
			}
		}
		if len(v.parents)-v.pPos < 64 {
			return false
		}
		p := v.parents[v.pPos : v.pPos+64]
		v.pPos += 64
		got := core.CompressCVBlock(&core.IV, p, core.FlagParent|flags)
		if !cvEqual(&got, &cv) {
			return false
		}
		mid := leftSplit(bufLen)
		leftEnd := pos + mid
		leftOverlaps := v.offset < leftEnd
		rightOverlaps := leftEnd < v.end
		if leftOverlaps {
			l := core.BytesToCV(p[:32])
			if !rightOverlaps {
				if !v.sparse {
					subLen, _ := subtreeEncodedSize(bufLen-mid, v.groupShift, true)
					trailSkip += subLen
				}
				cv = l
				bufLen = mid
				flags = 0
				continue
			}
			r := core.BytesToCV(p[32:64])
			if !v.verify(l, pos, mid, 0) {
				return false
			}
			cv = r
			pos = leftEnd
			bufLen -= mid
			flags = 0
			continue
		}
		if !v.sparse {
			subLen, _ := subtreeEncodedSize(mid, v.groupShift, true)
			if subLen > uint64(len(v.parents)-v.pPos) {
				return false
			}
			v.pPos += int(subLen)
		}
		cv = core.BytesToCV(p[32:64])
		pos = leftEnd
		bufLen -= mid
		flags = 0
	}
done:
	if trailSkip > 0 {
		if trailSkip > uint64(len(v.parents)-v.pPos) {
			return false
		}
		v.pPos += int(trailSkip)
	}
	return true
}

func verifyAlignedChunks(chunks, parents []byte, dataLen uint64, group int, offset uint64, root [32]byte, sparse bool) bool {
	groupSize, groupShift, ok := validateGroup(group)
	if !ok {
		return false
	}
	length := uint64(len(chunks))
	if offset > dataLen || length > dataLen-offset {
		return false
	}
	if dataLen == 0 {
		return len(parents) == 0 && root == emptyRoot
	}
	if length == 0 {
		return false
	}
	end := offset + length
	groupMask := groupSize - 1
	if offset&groupMask != 0 || (end&groupMask != 0 && end != dataLen) {
		return false
	}
	if sparse {
		if len(parents)&63 != 0 {
			return false
		}
	} else {
		subLen, ok := subtreeEncodedSize(dataLen, groupShift, true)
		if !ok || uint64(len(parents)) != subLen {
			return false
		}
	}

	v := chunkRangeVerifier{
		chunks:     chunks,
		parents:    parents,
		group:      group,
		groupShift: groupShift,
		groupSize:  groupSize,
		offset:     offset,
		end:        end,
		sparse:     sparse,
	}
	return v.verify(core.BytesToCV(root[:]), 0, dataLen, core.FlagRoot) &&
		v.cPos == len(chunks) &&
		v.pPos == len(parents)
}

// VerifyChunk verifies the provided group-aligned chunks against a full
// outboard encoding. offset must be a multiple of 1024<<group, and
// offset+len(chunks) must be a multiple of 1024<<group or equal to the encoded
// data length. For empty inputs (dataLen == 0), chunks must be empty and the
// empty root hash is verified against root.
func VerifyChunk(chunks, outboard []byte, group int, offset uint64, root [32]byte) bool {
	if len(outboard) < 8 {
		return false
	}
	dataLen := binary.LittleEndian.Uint64(outboard[:8])
	return verifyAlignedChunks(chunks, outboard[8:], dataLen, group, offset, root, false)
}
