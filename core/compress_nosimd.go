//go:build !goexperiment.simd || (!amd64 && !arm64 && !wasm)

package core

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

func sum256BlockKeyBytesInto(out *[32]byte, key *[32]byte, b []byte, flags uint32) {
	cv := BytesToCV(key[:])
	sum256BlockCVIntoGeneric(out, &cv, b, flags)
}

func sum512BlockKeyBytesInto(out *[64]byte, key *[32]byte, b []byte, flags uint32) {
	cv := BytesToCV(key[:])
	sum512BlockCVIntoGeneric(out, &cv, b, flags)
}

func sum256ChunkInto(out *[32]byte, b []byte) {
	sum256ChunkIntoGeneric(out, b)
}

func sum256ChunkCVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32) {
	sum256ChunkCVIntoGeneric(out, cv, b, flags)
}

func sum256ChunkKeyBytesInto(out *[32]byte, key *[32]byte, b []byte, flags uint32) {
	cv := BytesToCV(key[:])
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

func sum256Slice(b []byte) [32]byte {
	return sum256SliceDefault(b)
}

func compressFullBuffersRange(cvs [][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	compressFullBuffersRangeDefault(cvs, buf, key, counter, flags)
}

func compressBufferFull(buf *[MaxSIMD * ChunkSize]byte, key *[8]uint32, counter uint64, flags uint32) Node {
	return compressBufferFullDefault(buf, key, counter, flags)
}

func compressSubtree16(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, buf []byte, counter uint64, rootFlags uint32) [8]uint32 {
	return compressSubtree16Default(lvl0, lvl1, lvl2, lvl3, buf, counter, rootFlags)
}

func compressSubtree16Combined(lvl0 *[2][8]uint32, lvl1 *[4][8]uint32, lvl2 *[8][8]uint32, lvl3 *[MaxSIMD][8]uint32, enc []byte, counter uint64, rootFlags uint32) [8]uint32 {
	return compressSubtree16CombinedDefault(lvl0, lvl1, lvl2, lvl3, enc, counter, rootFlags)
}

func compressChunkBlocks(cv *[8]uint32, blocks []byte, counter uint64, flags uint32) {
	compressChunkBlocksGeneric(cv, blocks, counter, flags)
}

func compressChunks(cvs *[MaxSIMD][8]uint32, buf []byte, n int, key *[8]uint32, counter uint64, flags uint32) {
	compressChunksGeneric(cvs, buf, n, key, counter, flags)
}

func compressParents(cvs *[MaxSIMD][8]uint32, n int, key *[8]uint32, flags uint32) {
	compressParentsGeneric(cvs, n, key, flags)
}

func compressBlocks(out *[MaxSIMD * BlockSize]byte, n Node) {
	compressBlocksGeneric(out, n)
}

func compressBlocksRun(dst []byte, n *Node) {
	compressBlocksRunGeneric(dst, n)
}

func compressBlocksN(dst []byte, n *Node) {
	compressBlocksNGeneric(dst, n)
}
