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
	_       [5]uint32 // aligns Stack to byte offset 64 (one cache line per pair of 32-byte CVs)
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

// mergeFinalCV merges cv, the chaining value of the final non-root subtree,
// with the non-empty stack without setting FlagRoot. Caller must ensure s.Counter > 0.
func (s *TreeStack) mergeFinalCV(cv [8]uint32) Node {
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
	return n
}

// FinalizeCV merges cv, the chaining value of the final non-root subtree, with
// the non-empty stack and sets FlagRoot. Caller must ensure s.Counter > 0.
func (s *TreeStack) FinalizeCV(cv [8]uint32) Node {
	n := s.mergeFinalCV(cv)
	n.Flags |= FlagRoot
	return n
}

// PaddedCV wraps an 8-word chaining value padded to a 64-byte cache line
// to prevent false sharing between parallel worker goroutines.
type PaddedCV struct {
	CV [8]uint32
	_  [8]uint32
}

// ResolveWorkers returns the effective concurrency limit for maxThreads
// (<= 0 defaults to runtime.GOMAXPROCS(0); values above GOMAXPROCS are clamped).
func ResolveWorkers(maxThreads int) int {
	procs := runtime.GOMAXPROCS(0)
	if maxThreads <= 0 || maxThreads > procs {
		return procs
	}
	return maxThreads
}

// minBufsPerWorker is the fewest 16 KiB buffers worth assigning to a parallel
// worker (64 KiB = 4 buffers per worker matches physical core counts on 1 MiB
// inputs and avoids goroutine overhead on <= 64 KiB inputs).
const (
	minBufsPerWorker     = 4
	maxEigentreeSubtrees = 128
)

type eigentreePlan struct {
	bufOff int
	bufs   int
	parts  int
	height uint8
}

type eigentreeTask struct {
	bufOff int
	bufs   int
}

type taskRange struct {
	start uint8
	end   uint8
}

type parallelWork struct {
	slots     [maxEigentreeSubtrees]PaddedCV
	tasks     [maxEigentreeSubtrees]eigentreeTask
	ranges    [maxEigentreeSubtrees]taskRange
	next      atomic.Uint64
	_         [7]uint64 // isolate next on its own 64-byte cache line
	wg        sync.WaitGroup
	buf       []byte
	key       [8]uint32
	counter   uint64
	flags     uint32
	numGroups int
}

var parallelWorkPool = sync.Pool{
	New: func() any { return new(parallelWork) },
}

func (pw *parallelWork) runTask(idx int) {
	const bufsize = MaxSIMD * ChunkSize
	t := pw.tasks[idx]
	off := t.bufOff * bufsize
	sub := pw.buf[off : off+t.bufs*bufsize]
	ctr := pw.counter + uint64(t.bufOff)*MaxSIMD
	if t.bufs == 1 {
		pw.slots[idx].CV = ChainingValue(compressBufferFull((*[bufsize]byte)(sub), &pw.key, ctr, pw.flags))
		return
	}
	pw.slots[idx].CV = ChainingValue(compressEigentreeSerial(sub, t.bufs, &pw.key, ctr, pw.flags))
}

func (pw *parallelWork) runRange(g int) {
	r := pw.ranges[g]
	for idx := int(r.start); idx < int(r.end); idx++ {
		pw.runTask(idx)
	}
}

func (pw *parallelWork) staticRangeWorker(g int) {
	defer pw.wg.Done()
	pw.runRange(g)
}

func (pw *parallelWork) dynamicWorker() {
	defer pw.wg.Done()
	pw.dynamicLoop()
}

func (pw *parallelWork) dynamicLoop() {
	for {
		g := int(pw.next.Add(1) - 1)
		if g >= pw.numGroups {
			return
		}
		pw.runRange(g)
	}
}

// pushOrFinalizeBuffersSerial processes numBufs full buffers serially on the
// stack with zero heap allocations.
//
//go:noinline
func (s *TreeStack) pushOrFinalizeBuffersSerial(p []byte, numBufs int, chunkCounter uint64, finalize bool) Node {
	const bufsize = MaxSIMD * ChunkSize
	if finalize && s.Counter == 0 && numBufs >= 2 && numBufs&(numBufs-1) == 0 {
		return compressEigentreeSerial(p[:numBufs*bufsize], numBufs, &s.Key, chunkCounter, s.Flags)
	}
	var stackCVs [32][8]uint32
	for off := 0; off < numBufs; {
		batch := min(numBufs-off, len(stackCVs))
		cvs := stackCVs[:batch]
		compressFullBuffersRange(cvs, p[off*bufsize:(off+batch)*bufsize], &s.Key, chunkCounter+uint64(off)*MaxSIMD, s.Flags)
		off += batch
		if finalize && off == numBufs {
			s.PushEigentrees(cvs[:batch-1])
			return s.mergeFinalCV(cvs[batch-1])
		}
		s.PushEigentrees(cvs)
	}
	return Node{}
}

// pushOrFinalizeBuffersParallel partitions numBufs >= 8 full buffers from any
// MaxSIMD-aligned s.Counter into <= 128 aligned power-of-2 work units, executes
// one hybrid static/dynamic work-stealing goroutine wave with a single wg.Wait
// barrier, and folds the resulting CVs left-to-right onto s using vectorized
// MergeEigentree.
//
//go:noinline
func (s *TreeStack) pushOrFinalizeBuffersParallel(p []byte, numBufs int, chunkCounter uint64, procs int, finalize bool) Node {
	const (
		bufsize   = MaxSIMD * ChunkSize
		bufHeight = 4 // log2(MaxSIMD)
	)
	var trees [maxEigentreeSubtrees]eigentreePlan
	numTrees := 0
	curCounter := s.Counter
	remChunks := uint64(numBufs) * MaxSIMD
	bufOff := 0
	for remChunks > 0 {
		bite := min(bits.TrailingZeros64(curCounter), bits.Len64(remChunks)-1)
		treeBufs := 1 << (bite - bufHeight)
		trees[numTrees] = eigentreePlan{
			bufOff: bufOff,
			bufs:   treeBufs,
			parts:  1,
			height: uint8(bite),
		}
		numTrees++
		bufOff += treeBufs
		curCounter += uint64(treeBufs) * MaxSIMD
		remChunks -= uint64(treeBufs) * MaxSIMD
	}

	target := min(4*procs, maxEigentreeSubtrees)
	totalTasks := numTrees
	for totalTasks < target {
		best := -1
		bestTaskBufs := 2*minBufsPerWorker - 1
		for i := range numTrees {
			if totalTasks+trees[i].parts > maxEigentreeSubtrees {
				continue
			}
			if tb := trees[i].bufs / trees[i].parts; tb > bestTaskBufs {
				bestTaskBufs = tb
				best = i
			}
		}
		if best < 0 {
			break
		}
		totalTasks += trees[best].parts
		trees[best].parts *= 2
	}

	pw := parallelWorkPool.Get().(*parallelWork)
	tIdx := 0
	for i := range numTrees {
		tr := trees[i]
		step := tr.bufs / tr.parts
		off := tr.bufOff
		for range tr.parts {
			pw.tasks[tIdx] = eigentreeTask{bufOff: off, bufs: step}
			tIdx++
			off += step
		}
	}
	numGroups := 0
	for i := 0; i < totalTasks; {
		start := i
		sum := pw.tasks[i].bufs
		i++
		for i < totalTasks && sum+pw.tasks[i].bufs <= minBufsPerWorker {
			sum += pw.tasks[i].bufs
			i++
		}
		pw.ranges[numGroups] = taskRange{start: uint8(start), end: uint8(i)}
		numGroups++
	}
	pw.buf = p[:numBufs*bufsize]
	pw.key = s.Key
	pw.counter = chunkCounter
	pw.flags = s.Flags
	pw.numGroups = numGroups

	if numGroups <= 1 {
		pw.runRange(0)
	} else if numGroups <= procs {
		pw.wg.Add(numGroups - 1)
		for g := range numGroups - 1 {
			go pw.staticRangeWorker(g)
		}
		pw.runRange(numGroups - 1)
		pw.wg.Wait()
	} else {
		pw.next.Store(0)
		pw.wg.Add(procs - 1)
		for range procs - 1 {
			go pw.dynamicWorker()
		}
		pw.dynamicLoop()
		pw.wg.Wait()
	}

	var top [maxEigentreeSubtrees][8]uint32
	for i := range totalTasks {
		top[i] = pw.slots[i].CV
	}
	pw.buf = nil
	parallelWorkPool.Put(pw)

	if finalize && numTrees == 1 && s.Counter == 0 {
		return MergeEigentree(top[:totalTasks], &s.Key, s.Flags)
	}
	pos := 0
	limit := numTrees
	if finalize {
		limit = numTrees - 1
	}
	for i := range limit {
		tr := trees[i]
		var cv [8]uint32
		if tr.parts == 1 {
			cv = top[pos]
		} else {
			cv = ChainingValue(MergeEigentree(top[pos:pos+tr.parts], &s.Key, s.Flags))
		}
		s.PushSubtree(cv, int(tr.height))
		pos += tr.parts
	}
	if !finalize {
		return Node{}
	}
	last := trees[numTrees-1]
	var lastCV [8]uint32
	if last.parts == 1 {
		lastCV = top[pos]
	} else {
		lastCV = ChainingValue(MergeEigentree(top[pos:pos+last.parts], &s.Key, s.Flags))
	}
	return s.mergeFinalCV(lastCV)
}

func (s *TreeStack) pushOrFinalizeBuffers(p []byte, numBufs int, chunkCounter uint64, maxThreads int, finalize bool) Node {
	const (
		bufsize   = MaxSIMD * ChunkSize
		bufHeight = 4 // log2(MaxSIMD)
	)
	if numBufs == 0 {
		return Node{}
	}
	if numBufs == 1 {
		n := compressBufferFull((*[bufsize]byte)(p), &s.Key, chunkCounter, s.Flags)
		if finalize {
			return s.MergeFinal(n)
		}
		s.PushSubtree(ChainingValue(n), bufHeight)
		return Node{}
	}
	if numBufs <= 7 {
		var stackCVs [7][8]uint32
		cvs := stackCVs[:numBufs]
		compressFullBuffersRange(cvs, p[:numBufs*bufsize], &s.Key, chunkCounter, s.Flags)
		if !finalize {
			s.PushEigentrees(cvs)
			return Node{}
		}
		if s.Counter == 0 && numBufs&(numBufs-1) == 0 {
			return MergeEigentree(cvs, &s.Key, s.Flags)
		}
		s.PushEigentrees(cvs[:numBufs-1])
		return s.mergeFinalCV(cvs[numBufs-1])
	}
	procs := ResolveWorkers(maxThreads)
	if procs <= 1 {
		return s.pushOrFinalizeBuffersSerial(p, numBufs, chunkCounter, finalize)
	}
	return s.pushOrFinalizeBuffersParallel(p, numBufs, chunkCounter, procs, finalize)
}

// PushBuffers compresses all full MaxSIMD*ChunkSize buffers in p and pushes
// the resulting eigentrees onto s with O(1) auxiliary memory using a single
// parallel synchronization barrier.
// Caller must ensure s.Counter is a multiple of MaxSIMD.
func (s *TreeStack) PushBuffers(p []byte) {
	s.PushBuffersThreads(p, 0)
}

// PushBuffersThreads is like PushBuffers, capping parallel worker goroutines
// to maxThreads (<= 0 uses runtime.GOMAXPROCS(0); 1 runs strictly serially
// with zero heap allocations).
func (s *TreeStack) PushBuffersThreads(p []byte, maxThreads int) {
	const bufsize = MaxSIMD * ChunkSize
	numBufs := len(p) / bufsize
	if numBufs == 0 {
		return
	}
	s.pushOrFinalizeBuffers(p, numBufs, s.Counter, maxThreads, false)
}

// FinalizeTailBuffers compresses all full MaxSIMD*ChunkSize buffers in p with
// O(1) pooled storage, pushes all prefix subtrees onto s, and returns the
// finalized root Node. Caller must ensure s.Counter is a multiple of MaxSIMD
// and either len(p) >= 2*MaxSIMD*ChunkSize or s.Counter > 0.
func (s *TreeStack) FinalizeTailBuffers(p []byte) Node {
	return s.FinalizeTailBuffersThreads(p, 0)
}

// FinalizeTailBuffersThreads is like FinalizeTailBuffers, capping parallel
// worker goroutines to maxThreads (<= 0 uses runtime.GOMAXPROCS(0); 1 runs
// strictly serially with zero heap allocations).
func (s *TreeStack) FinalizeTailBuffersThreads(p []byte, maxThreads int) Node {
	const bufsize = MaxSIMD * ChunkSize
	numBufs := len(p) / bufsize
	n := s.pushOrFinalizeBuffers(p, numBufs, s.Counter, maxThreads, true)
	n.Flags |= FlagRoot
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

// CompressTree compresses an arbitrary-length byte slice b starting at leaf
// chunk counter and returns its unfinalized root Node (without FlagRoot).
// Parallel worker goroutines are capped to maxThreads (<= 0 uses
// runtime.GOMAXPROCS(0); 1 runs strictly serially with zero heap allocations).
func CompressTree(b []byte, key *[8]uint32, counter uint64, flags uint32, maxThreads int) Node {
	if len(b) <= BlockSize {
		return Node{
			CV:       *key,
			Block:    PadBlock(b),
			Counter:  counter,
			BlockLen: uint32(len(b)),
			Flags:    FlagChunkStart | FlagChunkEnd | flags,
		}
	}
	if len(b) <= MaxSIMD*ChunkSize {
		return CompressSlice(b, key, counter, flags)
	}
	return compressTreeLarge(b, key, counter, flags, maxThreads)
}

// CompressRoot compresses an arbitrary-length byte slice b starting at chunk
// counter 0 and returns its finalized root Node (with FlagRoot set).
// Parallel worker goroutines are capped to maxThreads (<= 0 uses
// runtime.GOMAXPROCS(0); 1 runs strictly serially with zero heap allocations).
func CompressRoot(b []byte, key *[8]uint32, flags uint32, maxThreads int) Node {
	n := CompressTree(b, key, 0, flags, maxThreads)
	n.Flags |= FlagRoot
	return n
}

func compressTreeLarge(b []byte, key *[8]uint32, counter uint64, flags uint32, maxThreads int) Node {
	const bufsize = MaxSIMD * ChunkSize
	numFull := len(b) / bufsize
	rem := len(b) % bufsize
	ts := TreeStack{Key: *key, Flags: flags}
	if rem == 0 {
		return ts.pushOrFinalizeBuffers(b, numFull, counter, maxThreads, true)
	}
	ts.pushOrFinalizeBuffers(b[:numFull*bufsize], numFull, counter, maxThreads, false)
	return ts.MergeFinal(CompressSlice(b[numFull*bufsize:], key, counter+uint64(numFull)*MaxSIMD, flags))
}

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
	workers := min(numBufs/minBufsPerWorker, ResolveWorkers(maxThreads))
	if workers <= 1 {
		compressFullBuffersRange(cvs, buf, &keyVal, counter, flags)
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
	compressFullBuffersRange(cvs[start:numBufs], buf[start*bufsize:numBufs*bufsize], &keyVal, counter+uint64(start)*MaxSIMD, flags)
	wg.Wait()
}

func compressBufferWorker(cvs [][8]uint32, buf []byte, key [8]uint32, counter uint64, flags uint32, wg *sync.WaitGroup) {
	defer wg.Done()
	compressFullBuffersRange(cvs, buf, &key, counter, flags)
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

// CompressEigentree compresses an aligned power-of-2 slice of full buffers
// (len(buf) == 2^k * MaxSIMD * ChunkSize, k >= 1) in parallel.
func CompressEigentree(buf []byte, key *[8]uint32, counter uint64, flags uint32) Node {
	return CompressEigentreeThreads(buf, key, counter, flags, 0)
}

// CompressEigentreeThreads is like CompressEigentree, capping parallel worker
// goroutines to maxThreads (<= 0 uses runtime.GOMAXPROCS(0); 1 runs strictly
// serially with zero heap allocations).
func CompressEigentreeThreads(buf []byte, key *[8]uint32, counter uint64, flags uint32, maxThreads int) Node {
	return CompressTree(buf, key, counter, flags, maxThreads)
}

// MergeEigentree merges the chaining values of 2^n buffers, returning the
// root node of their eigentree. It overwrites cvs.
func MergeEigentree(cvs [][8]uint32, key *[8]uint32, flags uint32) Node {
	n := len(cvs)
	if n == 2 {
		return ParentNode(cvs[0], cvs[1], key, flags)
	}
	if n < MaxSIMD {
		return mergeEigentreeSmall(cvs, key, flags)
	}
	for n > MaxSIMD {
		for i := 0; i < n; i += MaxSIMD {
			compressParents((*[MaxSIMD][8]uint32)(cvs[i:]), MaxSIMD/2, key, flags)
			if i > 0 {
				copy(cvs[i/2:i/2+MaxSIMD/2], cvs[i:i+MaxSIMD/2])
			}
		}
		n /= 2
	}
	return mergeSubtrees((*[MaxSIMD][8]uint32)(cvs), MaxSIMD, key, flags)
}

func mergeEigentreeSmall(cvs [][8]uint32, key *[8]uint32, flags uint32) Node {
	var tmp [MaxSIMD][8]uint32
	n := copy(tmp[:], cvs)
	return mergeSubtrees(&tmp, uint64(n), key, flags)
}
