package core

import "encoding/binary"

// msgSchedule holds the BLAKE3 7-round message word permutation table shared
// across SIMD compression kernels.
var msgSchedule = [7][16]uint8{
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
	{2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
	{3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
	{10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
	{12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
	{9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
	{11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
}

// Each platform provides compressNode, which compresses a single node into a
// 16-word output; compressChainingValue, which compresses a single node into
// its 8-word chaining value; compressChunkBlocks, which compresses the leading
// blocks of a chunk (the first of which starts the chunk), replacing cv with
// the result; and three kernels that compress many nodes at once:
//
//   - compressChunks stores the chaining values of the first n full chunks of
//     buf in cvs.
//   - compressParents merges the first n pairs of cvs, storing the chaining
//     value of each pair's parent node in the first n elements of cvs.
//   - compressBlocks compresses MaxSIMD copies of a node with successive
//     counter values, storing the results in out.
//
// A kernel may process more nodes than requested, clobbering unused elements
// of cvs.

// Compress compresses a node, specified by its fields, into a 16-word output.
// It is equivalent to CompressNode, but avoids copying.
func Compress(out *[16]uint32, cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) {
	compressNode(out, cv, block, counter, blockLen, flags)
}

// CompressNode compresses a node into a 16-word output.
func CompressNode(n Node) (out [16]uint32) {
	compressNode(&out, &n.CV, &n.Block, n.Counter, n.BlockLen, n.Flags)
	return
}

// ChainingValue compresses n and returns the first 8 output words.
func ChainingValue(n Node) [8]uint32 {
	return compressChainingValue(&n.CV, &n.Block, n.Counter, n.BlockLen, n.Flags)
}

// Sum256BlockInto writes the unkeyed 256-bit BLAKE3 digest of a single block
// (len(b) <= BlockSize) directly into out, avoiding intermediate copies.
func Sum256BlockInto(out *[32]byte, b []byte) {
	sum256BlockInto(out, b)
}

// Sum256BlockCVInto writes the 256-bit BLAKE3 digest of a single root block
// (0 <= len(b) <= BlockSize) with arbitrary chaining value cv and domain flags
// directly into out. FlagChunkStart|FlagChunkEnd|FlagRoot are ORed with flags.
func Sum256BlockCVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32) {
	sum256BlockCVInto(out, cv, b, flags)
}

// Sum512BlockCVInto writes the 512-bit BLAKE3 digest of a single root block
// (0 <= len(b) <= BlockSize) with arbitrary chaining value cv and domain flags
// directly into out. FlagChunkStart|FlagChunkEnd|FlagRoot are ORed with flags.
func Sum512BlockCVInto(out *[64]byte, cv *[8]uint32, b []byte, flags uint32) {
	sum512BlockCVInto(out, cv, b, flags)
}

// Sum256BlockKeyBytesInto writes the 256-bit BLAKE3 digest of a single root
// block (0 <= len(b) <= BlockSize) with a 32-byte little-endian key and domain
// flags directly into out. FlagChunkStart|FlagChunkEnd|FlagRoot are ORed with
// flags.
func Sum256BlockKeyBytesInto(out *[32]byte, key *[32]byte, b []byte, flags uint32) {
	sum256BlockKeyBytesInto(out, key, b, flags)
}

// Sum512BlockKeyBytesInto writes the 512-bit BLAKE3 digest of a single root
// block (0 <= len(b) <= BlockSize) with a 32-byte little-endian key and domain
// flags directly into out. FlagChunkStart|FlagChunkEnd|FlagRoot are ORed with
// flags.
func Sum512BlockKeyBytesInto(out *[64]byte, key *[32]byte, b []byte, flags uint32) {
	sum512BlockKeyBytesInto(out, key, b, flags)
}

// Sum256ChunkInto writes the unkeyed 256-bit BLAKE3 digest of a single chunk
// (len(b) <= ChunkSize) directly into out, avoiding intermediate copies.
func Sum256ChunkInto(out *[32]byte, b []byte) {
	sum256ChunkInto(out, b)
}

// Sum256ChunkCVInto writes the 256-bit BLAKE3 digest of a single root chunk
// (0 <= len(b) <= ChunkSize) with arbitrary chaining value cv and domain flags
// directly into out.
func Sum256ChunkCVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32) {
	sum256ChunkCVInto(out, cv, b, flags)
}

// Sum256ChunkKeyBytesInto writes the 256-bit BLAKE3 digest of a single root
// chunk (0 <= len(b) <= ChunkSize) with a 32-byte little-endian key and domain
// flags directly into out.
func Sum256ChunkKeyBytesInto(out *[32]byte, key *[32]byte, b []byte, flags uint32) {
	sum256ChunkKeyBytesInto(out, key, b, flags)
}

// CompressCVBlock compresses a single byte block (0 <= len(b) <= BlockSize)
// directly into an 8-word chaining value using counter 0 and the caller's exact
// flags (no flags are implicitly added).
func CompressCVBlock(cv *[8]uint32, b []byte, flags uint32) [8]uint32 {
	return compressCVBlock(cv, b, flags)
}

// Sum256Slice computes the unkeyed 256-bit BLAKE3 digest of up to MaxSIMD
// chunks (len(b) <= MaxSIMD*ChunkSize) directly from bytes to bytes.
func Sum256Slice(b []byte) [32]byte {
	return sum256Slice(b)
}

// Sum256Node computes the 256-bit digest directly from a finalized root Node.
func Sum256Node(n *Node) [32]byte {
	return sum256Node(n)
}

// Sum512BlockInto writes the unkeyed 512-bit BLAKE3 digest of a single block
// (len(b) <= BlockSize) directly into out, avoiding intermediate copies.
func Sum512BlockInto(out *[64]byte, b []byte) {
	sum512BlockInto(out, b)
}

// Sum512NodeInto writes the 512-bit digest directly from a finalized root Node
// into out, avoiding intermediate copies.
func Sum512NodeInto(out *[64]byte, n *Node) {
	sum512NodeInto(out, n)
}

// Sum512Node computes the 512-bit digest directly from a finalized root Node.
func Sum512Node(n *Node) (out [64]byte) {
	sum512NodeInto(&out, n)
	return out
}

func sum256SliceDefault(b []byte) [32]byte {
	if len(b) <= ChunkSize {
		var out [32]byte
		sum256ChunkInto(&out, b)
		return out
	}
	var cvs [MaxSIMD][8]uint32
	numChunks := uint64(len(b) / ChunkSize)
	compressChunks(&cvs, b, int(numChunks), &IV, 0, 0)
	if rem := len(b) % ChunkSize; rem != 0 {
		cvs[numChunks] = ChainingValue(compressChunk(b[len(b)-rem:], &IV, numChunks, 0))
		numChunks++
	}
	for numChunks > 2 {
		last := cvs[numChunks-1]
		compressParents(&cvs, int(numChunks/2), &IV, 0)
		if numChunks%2 != 0 {
			cvs[numChunks/2] = last
		}
		numChunks = (numChunks + 1) / 2
	}
	return sum256Parent(&cvs[0], &cvs[1])
}

func compressFullBuffersRangeDefault(cvs [][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	const bufsize = MaxSIMD * ChunkSize
	for i := range cvs {
		cvs[i] = ChainingValue(CompressSlice(buf[i*bufsize:(i+1)*bufsize], key, counter+uint64(i)*MaxSIMD, flags))
	}
}

// BaoCombined16Size is the exact encoded byte length of a complete 16-chunk
// group=0 Bao combined subtree (15 parent nodes + 16 leaf chunks).
const BaoCombined16Size = 15*64 + MaxSIMD*ChunkSize

// baoCombined16Offsets holds the byte offsets of the 16 leaf chunks inside a
// complete 16-chunk group=0 Bao combined subtree encoding.
var baoCombined16Offsets = [MaxSIMD]int{
	256, 1280, 2368, 3392, 4544, 5568, 6656, 7680,
	8896, 9920, 11008, 12032, 13184, 14208, 15296, 16320,
}

// CompressSubtree16 computes all four tree levels of a complete 16-chunk
// (16 KiB) unkeyed subtree (16 leaf chunks in lvl3, 8 parents in lvl2,
// 4 in lvl1, 2 in lvl0) and returns the root chaining value with rootFlags.
func CompressSubtree16(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, counter uint64, rootFlags uint32) [8]uint32 {
	return compressSubtree16(lvl0, lvl1, lvl2, lvl3, buf, counter, rootFlags)
}

// CompressSubtree16Combined computes all four tree levels of a complete
// 16-chunk group=0 Bao combined subtree directly from enc (len >= BaoCombined16Size)
// without copying the 16 KiB payload into a contiguous staging buffer.
func CompressSubtree16Combined(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, enc []byte, counter uint64, rootFlags uint32) [8]uint32 {
	return compressSubtree16Combined(lvl0, lvl1, lvl2, lvl3, enc, counter, rootFlags)
}

func reduceSubtree16ParentsDefault(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, rootFlags uint32) [8]uint32 {
	var scratch [MaxSIMD][8]uint32
	copy(scratch[:16], lvl3[:16])
	compressParents(&scratch, 8, &IV, 0)
	copy(lvl2[:8], scratch[:8])
	compressParents(&scratch, 4, &IV, 0)
	copy(lvl1[:4], scratch[:4])
	compressParents(&scratch, 2, &IV, 0)
	copy(lvl0[:2], scratch[:2])
	return ChainingValue(ParentNode(lvl0[0], lvl0[1], &IV, rootFlags))
}

func compressSubtree16Default(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, counter uint64, rootFlags uint32) [8]uint32 {
	compressChunks(lvl3, buf, MaxSIMD, &IV, counter, 0)
	return reduceSubtree16ParentsDefault(lvl0, lvl1, lvl2, lvl3, rootFlags)
}

func compressSubtree16CombinedDefault(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, enc []byte, counter uint64, rootFlags uint32) [8]uint32 {
	_ = enc[BaoCombined16Size-1]
	for i, off := range baoCombined16Offsets {
		lvl3[i] = ChainingValue(compressChunk(enc[off:off+ChunkSize], &IV, counter+uint64(i), 0))
	}
	return reduceSubtree16ParentsDefault(lvl0, lvl1, lvl2, lvl3, rootFlags)
}

func compressBufferFullDefault(buf *[MaxSIMD * ChunkSize]byte, key *[8]uint32, counter uint64, flags uint32) Node {
	var cvs [MaxSIMD][8]uint32
	compressChunks(&cvs, buf[:], MaxSIMD, key, counter, flags)
	return mergeSubtrees(&cvs, MaxSIMD, key, flags)
}

// PadBlock returns the words of b, which must be no longer than a block,
// padded with zeros.
func PadBlock(b []byte) (block [16]uint32) {
	if len(b) == BlockSize {
		return bytesToWords((*[BlockSize]byte)(b))
	}
	var bytes [BlockSize]byte
	copy(bytes[:], b)
	return bytesToWords(&bytes)
}

// CompressChunk compresses a single chunk of at most ChunkSize bytes and
// returns its unfinalized root Node.
func CompressChunk(chunk []byte, key *[8]uint32, counter uint64, flags uint32) Node {
	return compressChunk(chunk, key, counter, flags)
}

// CompressChunks compresses the first n full ChunkSize chunks of buf into cvs[:n].
// Caller must ensure 1 <= n <= MaxSIMD and len(buf) >= n*ChunkSize.
func CompressChunks(cvs *[MaxSIMD][8]uint32, buf []byte, n int, key *[8]uint32, counter uint64, flags uint32) {
	compressChunks(cvs, buf, n, key, counter, flags)
}

// CompressParents merges the first n pairs of cvs into cvs[:n].
// Caller must ensure 1 <= n <= MaxSIMD/2.
func CompressParents(cvs *[MaxSIMD][8]uint32, n int, key *[8]uint32, flags uint32) {
	compressParents(cvs, n, key, flags)
}

func compressChunk(chunk []byte, key *[8]uint32, counter uint64, flags uint32) Node {
	n := Node{
		CV:       *key,
		Counter:  counter,
		BlockLen: BlockSize,
		Flags:    flags | FlagChunkStart,
	}
	// compress every block but the last
	if rest := (len(chunk) - 1) / BlockSize * BlockSize; rest > 0 {
		compressChunkBlocks(&n.CV, chunk[:rest], counter, flags)
		chunk = chunk[rest:]
		n.Flags &^= FlagChunkStart
	}
	n.Block = PadBlock(chunk)
	n.BlockLen = uint32(len(chunk))
	n.Flags |= FlagChunkEnd
	return n
}

// CompressBlocks compresses MaxSIMD copies of n with successive counter values,
// storing the results in out.
func CompressBlocks(out *[MaxSIMD * BlockSize]byte, n Node) {
	compressBlocks(out, n)
}

// CompressBlocksRun fills dst with consecutive MaxSIMD*BlockSize XOF batches
// starting from n.Counter. len(dst) must be a multiple of MaxSIMD*BlockSize.
func CompressBlocksRun(dst []byte, n *Node) {
	if len(dst) == 0 {
		return
	}
	compressBlocksRun(dst, n)
}

// CompressBlocksN fills dst with arbitrary-length XOF output starting from
// n.Counter, computing only the ceil(len(dst)/BlockSize) blocks needed without
// overflowing dst or mutating n.
func CompressBlocksN(dst []byte, n *Node) {
	if len(dst) == 0 {
		return
	}
	compressBlocksN(dst, n)
}

// mergeSubtrees merges numCVs chaining values, returning their root node.
func mergeSubtrees(cvs *[MaxSIMD][8]uint32, numCVs uint64, key *[8]uint32, flags uint32) Node {
	for numCVs > 2 {
		// an odd CV is carried up to the next level
		last := cvs[numCVs-1]
		compressParents(cvs, int(numCVs/2), key, flags)
		if numCVs%2 != 0 {
			cvs[numCVs/2] = last
		}
		numCVs = (numCVs + 1) / 2
	}
	return ParentNode(cvs[0], cvs[1], key, flags)
}

func bytesToWords(b *[BlockSize]byte) (words [16]uint32) {
	words[0] = binary.LittleEndian.Uint32(b[0:])
	words[1] = binary.LittleEndian.Uint32(b[4:])
	words[2] = binary.LittleEndian.Uint32(b[8:])
	words[3] = binary.LittleEndian.Uint32(b[12:])
	words[4] = binary.LittleEndian.Uint32(b[16:])
	words[5] = binary.LittleEndian.Uint32(b[20:])
	words[6] = binary.LittleEndian.Uint32(b[24:])
	words[7] = binary.LittleEndian.Uint32(b[28:])
	words[8] = binary.LittleEndian.Uint32(b[32:])
	words[9] = binary.LittleEndian.Uint32(b[36:])
	words[10] = binary.LittleEndian.Uint32(b[40:])
	words[11] = binary.LittleEndian.Uint32(b[44:])
	words[12] = binary.LittleEndian.Uint32(b[48:])
	words[13] = binary.LittleEndian.Uint32(b[52:])
	words[14] = binary.LittleEndian.Uint32(b[56:])
	words[15] = binary.LittleEndian.Uint32(b[60:])
	return words
}

// WordsToBytes converts an array of 16 words to an array of 64 bytes.
func WordsToBytes(words [16]uint32) (b [64]byte) {
	binary.LittleEndian.PutUint32(b[0:], words[0])
	binary.LittleEndian.PutUint32(b[4:], words[1])
	binary.LittleEndian.PutUint32(b[8:], words[2])
	binary.LittleEndian.PutUint32(b[12:], words[3])
	binary.LittleEndian.PutUint32(b[16:], words[4])
	binary.LittleEndian.PutUint32(b[20:], words[5])
	binary.LittleEndian.PutUint32(b[24:], words[6])
	binary.LittleEndian.PutUint32(b[28:], words[7])
	binary.LittleEndian.PutUint32(b[32:], words[8])
	binary.LittleEndian.PutUint32(b[36:], words[9])
	binary.LittleEndian.PutUint32(b[40:], words[10])
	binary.LittleEndian.PutUint32(b[44:], words[11])
	binary.LittleEndian.PutUint32(b[48:], words[12])
	binary.LittleEndian.PutUint32(b[52:], words[13])
	binary.LittleEndian.PutUint32(b[56:], words[14])
	binary.LittleEndian.PutUint32(b[60:], words[15])
	return b
}

// CVToBytes converts an 8-word chaining value to 32 little-endian bytes.
func CVToBytes(cv [8]uint32) (b [32]byte) {
	PutCV(b[:], cv)
	return b
}

// BytesToCV converts 32 little-endian bytes into an 8-word chaining value.
func BytesToCV(b []byte) (cv [8]uint32) {
	_ = b[31]
	cv[0] = binary.LittleEndian.Uint32(b[0:])
	cv[1] = binary.LittleEndian.Uint32(b[4:])
	cv[2] = binary.LittleEndian.Uint32(b[8:])
	cv[3] = binary.LittleEndian.Uint32(b[12:])
	cv[4] = binary.LittleEndian.Uint32(b[16:])
	cv[5] = binary.LittleEndian.Uint32(b[20:])
	cv[6] = binary.LittleEndian.Uint32(b[24:])
	cv[7] = binary.LittleEndian.Uint32(b[28:])
	return cv
}

// PutCV writes an 8-word chaining value into b[:32] in little-endian order.
func PutCV(b []byte, cv [8]uint32) {
	_ = b[31]
	binary.LittleEndian.PutUint32(b[0:], cv[0])
	binary.LittleEndian.PutUint32(b[4:], cv[1])
	binary.LittleEndian.PutUint32(b[8:], cv[2])
	binary.LittleEndian.PutUint32(b[12:], cv[3])
	binary.LittleEndian.PutUint32(b[16:], cv[4])
	binary.LittleEndian.PutUint32(b[20:], cv[5])
	binary.LittleEndian.PutUint32(b[24:], cv[6])
	binary.LittleEndian.PutUint32(b[28:], cv[7])
}
