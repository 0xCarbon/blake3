// Package guts provides low-level compression and Merkle-tree primitives for
// the BLAKE3 cryptographic hash function.
//
// Most callers should use [github.com/0xCarbon/blake3] or
// [github.com/0xCarbon/blake3/bao] instead. Package guts exposes the raw
// compression kernels, [Node] representation, and parallel buffer/tree helpers
// used by those packages.
//
// When compiled with GOEXPERIMENT=simd on amd64, arm64, or wasm, kernels use
// Go 1.27's standard simd/archsimd package with runtime feature dispatch where
// applicable (AVX-512, AVX2, AVX on amd64). Otherwise portable pure-Go scalar
// kernels are used.
package guts

import (
	"iter"
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"
)

// Various constants.
const (
	FlagChunkStart = 1 << iota
	FlagChunkEnd
	FlagParent
	FlagRoot
	FlagKeyedHash
	FlagDeriveKeyContext
	FlagDeriveKeyMaterial

	BlockSize = 64
	ChunkSize = 1024

	MaxSIMD = 16 // AVX-512 vectors can store 16 words
)

// IV is the BLAKE3 initialization vector.
var IV = [8]uint32{
	0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
	0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
}

// A Node represents a chunk or parent in the BLAKE3 Merkle tree.
type Node struct {
	CV       [8]uint32 // chaining value from previous node
	Block    [16]uint32
	Counter  uint64
	BlockLen uint32
	Flags    uint32
}

// ParentNode returns a Node that incorporates the chaining values of two child
// nodes.
func ParentNode(left, right [8]uint32, key *[8]uint32, flags uint32) Node {
	n := Node{
		CV:       *key,
		Counter:  0,         // counter is reset for parents
		BlockLen: BlockSize, // block is full
		Flags:    flags | FlagParent,
	}
	copy(n.Block[:8], left[:])
	copy(n.Block[8:], right[:])
	return n
}

// TreeStack maintains the incremental BLAKE3 Merkle stack for up to 2^64 bytes
// (at most 54 subtree chaining values, one per tree height).
type TreeStack struct {
	Key     [8]uint32
	Counter uint64 // number of chunks hashed; also serves as a bit vector of occupied stack slots
	Flags   uint32
	Stack   [54][8]uint32
}

// Reset clears the stack counter while preserving Key and Flags.
func (s *TreeStack) Reset() {
	s.Counter = 0
}

// HasSubtreeAtHeight reports whether a pending subtree CV is stored at height i.
func (s *TreeStack) HasSubtreeAtHeight(i int) bool {
	return s.Counter&(1<<i) != 0
}

// PushSubtree pushes a subtree chaining value of 2^height chunks onto s,
// merging leftwards with any existing subtrees at the same height.
func (s *TreeStack) PushSubtree(cv [8]uint32, height int) {
	i := height
	for s.HasSubtreeAtHeight(i) {
		cv = ChainingValue(ParentNode(s.Stack[i], cv, &s.Key, s.Flags))
		i++
	}
	s.Stack[i] = cv
	s.Counter += 1 << height
}

// PushEigentrees merges the chaining values of consecutive MaxSIMD-chunk
// buffers into eigentrees and pushes each onto s. It overwrites cvs.
// Caller must ensure s.Counter is a multiple of MaxSIMD.
func (s *TreeStack) PushEigentrees(cvs [][8]uint32) {
	const bufHeight = 4 // log2(MaxSIMD)
	for height := range Eigentrees(s.Counter, uint64(len(cvs))*MaxSIMD) {
		tree := cvs[:1<<(height-bufHeight)]
		cv := tree[0]
		if len(tree) > 1 {
			cv = ChainingValue(MergeEigentree(tree, &s.Key, s.Flags))
		}
		s.PushSubtree(cv, height)
		cvs = cvs[len(tree):]
	}
}

// MergeFinal merges n, the root node of the final subtree, with all pending
// subtrees in s without setting FlagRoot.
func (s *TreeStack) MergeFinal(n Node) Node {
	for i := bits.TrailingZeros64(s.Counter); i < bits.Len64(s.Counter); i++ {
		if s.HasSubtreeAtHeight(i) {
			n = ParentNode(s.Stack[i], ChainingValue(n), &s.Key, s.Flags)
		}
	}
	return n
}

// Finalize merges n, the root node of the final subtree, with all pending
// subtrees in s and sets FlagRoot on the resulting root Node.
func (s *TreeStack) Finalize(n Node) Node {
	n = s.MergeFinal(n)
	n.Flags |= FlagRoot
	return n
}

// FinalizeCV merges cv, the chaining value of the final non-root subtree, with
// the non-empty stack and sets FlagRoot. Caller must ensure s.Counter > 0.
func (s *TreeStack) FinalizeCV(cv [8]uint32) Node {
	var n Node
	haveNode := false
	for i := bits.TrailingZeros64(s.Counter); i < bits.Len64(s.Counter); i++ {
		if s.HasSubtreeAtHeight(i) {
			if haveNode {
				cv = ChainingValue(n)
			}
			n = ParentNode(s.Stack[i], cv, &s.Key, s.Flags)
			haveNode = true
		}
	}
	n.Flags |= FlagRoot
	return n
}

// cvsPool avoids heap allocations when compressing up to 64 full buffers in parallel.
var cvsPool = sync.Pool{
	New: func() any { return new([64][8]uint32) },
}

// resolveWorkers returns the effective concurrency limit for maxThreads
// (<= 0 defaults to runtime.GOMAXPROCS(0); values above GOMAXPROCS are clamped).
func resolveWorkers(maxThreads int) int {
	procs := runtime.GOMAXPROCS(0)
	if maxThreads <= 0 || maxThreads > procs {
		return procs
	}
	return maxThreads
}

// pushBuffersSerial compresses len(p)/bufsize full buffers serially on the
// stack with zero heap allocations and pushes them onto s.
//
//go:noinline
func (s *TreeStack) pushBuffersSerial(p []byte, numBufs int) {
	const bufsize = MaxSIMD * ChunkSize
	var stackCVs [32][8]uint32
	for off := 0; off < numBufs; {
		batch := min(numBufs-off, len(stackCVs))
		cvs := stackCVs[:batch]
		compressBufferRange(cvs, p[off*bufsize:(off+batch)*bufsize], s.Key, s.Counter, s.Flags)
		s.PushEigentrees(cvs)
		off += batch
	}
}

// finalizeTailBuffersSerial compresses 2..64 full buffers serially on the stack
// with zero heap allocations, pushes all but the last onto s, and returns the
// finalized root Node.
//
//go:noinline
func (s *TreeStack) finalizeTailBuffersSerial(p []byte, numBufs int) Node {
	const bufsize = MaxSIMD * ChunkSize
	var stackCVs [64][8]uint32
	cvs := stackCVs[:numBufs]
	compressBufferRange(cvs, p[:numBufs*bufsize], s.Key, s.Counter, s.Flags)
	s.PushEigentrees(cvs[:numBufs-1])
	return s.FinalizeCV(cvs[numBufs-1])
}

// PushBuffers compresses all full MaxSIMD*ChunkSize buffers in p and pushes
// the resulting eigentrees onto s with O(1) auxiliary memory, using dynamic
// work-stealing CompressEigentree for every >= 1 MiB power-of-2 subtree.
// Caller must ensure s.Counter is a multiple of MaxSIMD.
func (s *TreeStack) PushBuffers(p []byte) {
	s.PushBuffersThreads(p, 0)
}

// PushBuffersThreads is like PushBuffers, capping parallel worker goroutines
// to maxThreads (<= 0 uses runtime.GOMAXPROCS(0); 1 runs strictly serially
// with zero heap allocations).
func (s *TreeStack) PushBuffersThreads(p []byte, maxThreads int) {
	const (
		bufsize   = MaxSIMD * ChunkSize
		bufHeight = 4 // log2(MaxSIMD)
		maxPooled = 64
	)
	numBufs := len(p) / bufsize
	if numBufs == 0 {
		return
	}
	if numBufs == 1 {
		buf := (*[bufsize]byte)(p)
		cv := ChainingValue(compressBufferFull(buf, &s.Key, s.Counter, s.Flags))
		s.PushSubtree(cv, bufHeight)
		return
	}
	if numBufs <= 7 {
		var stackCVs [7][8]uint32
		cvs := stackCVs[:numBufs]
		compressBufferRange(cvs, p[:numBufs*bufsize], s.Key, s.Counter, s.Flags)
		s.PushEigentrees(cvs)
		return
	}
	if resolveWorkers(maxThreads) <= 1 {
		s.pushBuffersSerial(p, numBufs)
		return
	}
	if numBufs <= maxPooled {
		pooled := cvsPool.Get().(*[maxPooled][8]uint32)
		cvs := pooled[:numBufs]
		CompressBuffersThreads(cvs, p[:numBufs*bufsize], &s.Key, s.Counter, s.Flags, maxThreads)
		s.PushEigentrees(cvs)
		cvsPool.Put(pooled)
		return
	}

	rem := numBufs
	off := 0
	for rem > 0 {
		smallBufs := 0
		simCounter := s.Counter
		for smallBufs < rem {
			bite := min(bits.TrailingZeros64(simCounter), bits.Len64(uint64(rem-smallBufs)*MaxSIMD)-1)
			treeBufs := 1 << (bite - bufHeight)
			if treeBufs >= maxPooled || smallBufs+treeBufs > maxPooled {
				break
			}
			smallBufs += treeBufs
			simCounter += uint64(treeBufs) * MaxSIMD
		}
		if smallBufs > 0 {
			s.PushBuffersThreads(p[off:off+smallBufs*bufsize], maxThreads)
			off += smallBufs * bufsize
			rem -= smallBufs
			continue
		}
		bite := min(bits.TrailingZeros64(s.Counter), bits.Len64(uint64(rem)*MaxSIMD)-1)
		treeBufs := 1 << (bite - bufHeight)
		treeBytes := treeBufs * bufsize
		node := CompressEigentreeThreads(p[off:off+treeBytes], &s.Key, s.Counter, s.Flags, maxThreads)
		s.PushSubtree(ChainingValue(node), bite)
		off += treeBytes
		rem -= treeBufs
	}
}

// FinalizeTailBuffers compresses len(p)/bufsize full buffers (which must fit
// in 1..64 buffers) with O(1) pooled storage, pushes all but the last buffer
// onto s, and returns the finalized root Node. Caller must ensure s.Counter is
// a multiple of MaxSIMD and either len(p) >= 2*bufsize or s.Counter > 0.
func (s *TreeStack) FinalizeTailBuffers(p []byte) Node {
	return s.FinalizeTailBuffersThreads(p, 0)
}

// FinalizeTailBuffersThreads is like FinalizeTailBuffers, capping parallel
// worker goroutines to maxThreads (<= 0 uses runtime.GOMAXPROCS(0); 1 runs
// strictly serially with zero heap allocations).
func (s *TreeStack) FinalizeTailBuffersThreads(p []byte, maxThreads int) Node {
	const bufsize = MaxSIMD * ChunkSize
	numBufs := len(p) / bufsize
	if numBufs == 1 {
		buf := (*[bufsize]byte)(p)
		return s.Finalize(compressBufferFull(buf, &s.Key, s.Counter, s.Flags))
	}
	if numBufs <= 7 {
		var stackCVs [7][8]uint32
		cvs := stackCVs[:numBufs]
		compressBufferRange(cvs, p[:numBufs*bufsize], s.Key, s.Counter, s.Flags)
		s.PushEigentrees(cvs[:numBufs-1])
		return s.FinalizeCV(cvs[numBufs-1])
	}
	if resolveWorkers(maxThreads) <= 1 {
		return s.finalizeTailBuffersSerial(p, numBufs)
	}
	pooled := cvsPool.Get().(*[64][8]uint32)
	cvs := pooled[:numBufs]
	CompressBuffersThreads(cvs, p[:numBufs*bufsize], &s.Key, s.Counter, s.Flags, maxThreads)
	s.PushEigentrees(cvs[:numBufs-1])
	n := s.FinalizeCV(cvs[numBufs-1])
	cvsPool.Put(pooled)
	return n
}

// Eigentrees returns the sequence of eigentree heights that increment counter
// to counter+chunks.
func Eigentrees(counter uint64, chunks uint64) iter.Seq[int] {
	return func(yield func(int) bool) {
		for i := counter; i < counter+chunks; {
			bite := min(bits.TrailingZeros64(i), bits.Len64(counter+chunks-i)-1)
			if !yield(bite) {
				return
			}
			i += 1 << bite
		}
	}
}

// CompressSlice compresses up to MaxSIMD chunks in parallel and returns their
// root node. It is like CompressBuffer, but accepts a slice of any length up to
// MaxSIMD*ChunkSize without copying.
func CompressSlice(buf []byte, key *[8]uint32, counter uint64, flags uint32) Node {
	if len(buf) == MaxSIMD*ChunkSize {
		return compressBufferFull((*[MaxSIMD * ChunkSize]byte)(buf), key, counter, flags)
	}
	if len(buf) <= ChunkSize {
		return compressChunk(buf, key, counter, flags)
	}
	var cvs [MaxSIMD][8]uint32
	numChunks := uint64(len(buf) / ChunkSize)
	compressChunks(&cvs, buf, int(numChunks), key, counter, flags)
	if rem := len(buf) % ChunkSize; rem != 0 {
		cvs[numChunks] = ChainingValue(compressChunk(buf[len(buf)-rem:], key, counter+numChunks, flags))
		numChunks++
	}
	return mergeSubtrees(&cvs, numChunks, key, flags)
}

// minBufsPerWorker is the fewest 16 KiB buffers worth assigning to a parallel
// worker (64 KiB = 4 buffers per worker matches physical core counts on 1 MiB
// inputs, avoids goroutine overhead on 64 KiB inputs, and keeps adjacent
// workers on disjoint 64-byte cache lines in cvs).
const minBufsPerWorker = 4

// CompressBuffers compresses len(cvs) full buffers in parallel, storing their
// chaining values in cvs.
func CompressBuffers(cvs [][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32) {
	CompressBuffersThreads(cvs, buf, key, counter, flags, 0)
}

// CompressBuffersThreads is like CompressBuffers, capping parallel worker
// goroutines to maxThreads (<= 0 uses runtime.GOMAXPROCS(0); 1 runs serially).
func CompressBuffersThreads(cvs [][8]uint32, buf []byte, key *[8]uint32, counter uint64, flags uint32, maxThreads int) {
	numBufs := len(cvs)
	keyVal := *key
	workers := min(numBufs/minBufsPerWorker, resolveWorkers(maxThreads))
	if workers <= 1 {
		compressBufferRange(cvs, buf, keyVal, counter, flags)
		return
	}
	// Flat fan-out onto even-aligned contiguous slices with caller executing
	// the final slice (one fewer goroutine allocation and zero false sharing).
	perWorker := (numBufs + workers - 1) / workers
	if perWorker%2 != 0 {
		perWorker++
	}
	const bufsize = MaxSIMD * ChunkSize
	var wg sync.WaitGroup
	start := 0
	for start+perWorker < numBufs {
		end := start + perWorker
		wg.Add(1)
		go compressBufferWorker(cvs[start:end], buf[start*bufsize:end*bufsize], keyVal, counter+uint64(start)*MaxSIMD, flags, &wg)
		start = end
	}
	compressBufferRange(cvs[start:numBufs], buf[start*bufsize:numBufs*bufsize], keyVal, counter+uint64(start)*MaxSIMD, flags)
	wg.Wait()
}

func compressBufferWorker(cvs [][8]uint32, buf []byte, key [8]uint32, counter uint64, flags uint32, wg *sync.WaitGroup) {
	defer wg.Done()
	compressBufferRange(cvs, buf, key, counter, flags)
}

func compressBufferRange(cvs [][8]uint32, buf []byte, key [8]uint32, counter uint64, flags uint32) {
	compressFullBuffersRange(cvs, buf, &key, counter, flags)
}

const maxEigentreeSubtrees = 128

type paddedCV struct {
	cv [8]uint32
	_  [8]uint32
}

var eigentreeSlotsPool = sync.Pool{
	New: func() any { return new([maxEigentreeSubtrees]paddedCV) },
}

func compressEigentreeWorker(
	slots *[maxEigentreeSubtrees]paddedCV,
	next *atomic.Uint64,
	buf []byte,
	numSubtrees, bufsPerSubtree int,
	key [8]uint32,
	counter uint64,
	flags uint32,
	wg *sync.WaitGroup,
) {
	defer wg.Done()
	compressEigentreeDynamicLoop(slots, next, buf, numSubtrees, bufsPerSubtree, &key, counter, flags)
}

func compressEigentreeDynamicLoop(
	slots *[maxEigentreeSubtrees]paddedCV,
	next *atomic.Uint64,
	buf []byte,
	numSubtrees, bufsPerSubtree int,
	key *[8]uint32,
	counter uint64,
	flags uint32,
) {
	const bufsize = MaxSIMD * ChunkSize
	subBytes := bufsPerSubtree * bufsize
	subChunks := uint64(bufsPerSubtree) * MaxSIMD
	for {
		idx := int(next.Add(1) - 1)
		if idx >= numSubtrees {
			return
		}
		off := idx * subBytes
		slots[idx].cv = ChainingValue(compressEigentreeSerial(buf[off:off+subBytes], bufsPerSubtree, key, counter+uint64(idx)*subChunks, flags))
	}
}

// compressEigentreeSerial compresses a power-of-2 number of full buffers
// (numBufs >= 2) into a single root Node using stack-only storage and batched
// SIMD buffer/parent compression.
func compressEigentreeSerial(buf []byte, numBufs int, key *[8]uint32, counter uint64, flags uint32) Node {
	const bufsize = MaxSIMD * ChunkSize
	if numBufs <= 32 {
		var cvs [32][8]uint32
		compressFullBuffersRange(cvs[:numBufs], buf, key, counter, flags)
		return MergeEigentree(cvs[:numBufs], key, flags)
	}
	// Iterative power-of-2 reduction in 32-buffer blocks with zero heap allocs.
	ts := TreeStack{Key: *key, Flags: flags}
	var blockCVs [32][8]uint32
	numBlocks := numBufs / 32
	for bi := range numBlocks {
		off := bi * 32
		compressFullBuffersRange(blockCVs[:], buf[off*bufsize:(off+32)*bufsize], key, counter+uint64(off)*MaxSIMD, flags)
		node := MergeEigentree(blockCVs[:], key, flags)
		if bi == numBlocks-1 {
			return ts.MergeFinal(node)
		}
		ts.PushSubtree(ChainingValue(node), 0)
	}
	panic("blake3/guts: unreachable")
}

func compressEigentreeStaticWorker(
	dst *[8]uint32,
	buf []byte,
	numBufs int,
	key [8]uint32,
	counter uint64,
	flags uint32,
	wg *sync.WaitGroup,
) {
	defer wg.Done()
	*dst = ChainingValue(compressEigentreeSerial(buf, numBufs, &key, counter, flags))
}

// CompressEigentree compresses an aligned power-of-2 slice of full buffers
// (len(buf) == 2^k * MaxSIMD * ChunkSize, k >= 1) in parallel. Small parallel
// trees where every worker owns a single subtree dispatch statically with zero
// atomic contention; larger trees split into finer power-of-2 subtrees claimed
// dynamically via an atomic index to saturate non-power-of-2 and heterogeneous
// big.LITTLE topologies while keeping CV storage and top-level merging O(1).
func CompressEigentree(buf []byte, key *[8]uint32, counter uint64, flags uint32) Node {
	return CompressEigentreeThreads(buf, key, counter, flags, 0)
}

// CompressEigentreeThreads is like CompressEigentree, capping parallel worker
// goroutines to maxThreads (<= 0 uses runtime.GOMAXPROCS(0); 1 runs strictly
// serially with zero heap allocations).
func CompressEigentreeThreads(buf []byte, key *[8]uint32, counter uint64, flags uint32, maxThreads int) Node {
	const bufsize = MaxSIMD * ChunkSize
	numBufs := len(buf) / bufsize
	procs := resolveWorkers(maxThreads)
	if numBufs < 2*minBufsPerWorker || procs <= 1 {
		return compressEigentreeSerial(buf, numBufs, key, counter, flags)
	}
	maxSubtrees := min(numBufs/minBufsPerWorker, maxEigentreeSubtrees)
	target := procs * 4
	numSubtrees := min(1<<bits.Len(uint(target-1)), maxSubtrees)
	bufsPerSubtree := numBufs / numSubtrees
	workers := min(numSubtrees, procs)
	keyVal := *key

	slots := eigentreeSlotsPool.Get().(*[maxEigentreeSubtrees]paddedCV)
	var wg sync.WaitGroup
	if numSubtrees == workers {
		subBytes := bufsPerSubtree * bufsize
		subChunks := uint64(bufsPerSubtree) * MaxSIMD
		for w := range workers - 1 {
			off := w * subBytes
			wg.Add(1)
			go compressEigentreeStaticWorker(&slots[w].cv, buf[off:off+subBytes], bufsPerSubtree, keyVal, counter+uint64(w)*subChunks, flags, &wg)
		}
		last := workers - 1
		off := last * subBytes
		slots[last].cv = ChainingValue(compressEigentreeSerial(buf[off:off+subBytes], bufsPerSubtree, &keyVal, counter+uint64(last)*subChunks, flags))
		wg.Wait()
	} else {
		var next atomic.Uint64
		for range workers - 1 {
			wg.Add(1)
			go compressEigentreeWorker(slots, &next, buf, numSubtrees, bufsPerSubtree, keyVal, counter, flags, &wg)
		}
		compressEigentreeDynamicLoop(slots, &next, buf, numSubtrees, bufsPerSubtree, &keyVal, counter, flags)
		wg.Wait()
	}

	var top [maxEigentreeSubtrees][8]uint32
	for i := range numSubtrees {
		top[i] = slots[i].cv
	}
	eigentreeSlotsPool.Put(slots)
	return MergeEigentree(top[:numSubtrees], key, flags)
}

// MergeEigentree merges the chaining values of 2^n buffers, returning the
// root node of their eigentree. It overwrites cvs.
func MergeEigentree(cvs [][8]uint32, key *[8]uint32, flags uint32) Node {
	if len(cvs) == 2 {
		return ParentNode(cvs[0], cvs[1], key, flags)
	} else if len(cvs) == MaxSIMD {
		return mergeSubtrees((*[MaxSIMD][8]uint32)(cvs), MaxSIMD, key, flags)
	}
	l := ChainingValue(MergeEigentree(cvs[:len(cvs)/2], key, flags))
	r := ChainingValue(MergeEigentree(cvs[len(cvs)/2:], key, flags))
	return ParentNode(l, r, key, flags)
}
