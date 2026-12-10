package blake3

import (
	"errors"
	"io"
	"math"
	"runtime"
	"sync"

	"github.com/0xCarbon/blake3/guts"
)

const simdBufSize = guts.MaxSIMD * guts.ChunkSize

// Hasher implements hash.Hash, hash.Cloner, encoding.BinaryMarshaler,
// encoding.BinaryUnmarshaler, encoding.BinaryAppender, io.StringWriter, and
// io.ReaderFrom.
type Hasher struct {
	// Lazy 16 KiB SIMD accumulation buffer; allocated only when unaligned
	// streaming writes accumulate more than one chunk (1 KiB).
	bigBuf     *[simdBufSize]byte
	size       int // output size, for Sum
	buflen     int
	maxThreads int32
	haveLast   bool

	// Inline single-chunk buffer keeps small Hashers under ~2.9 KiB.
	smallBuf [guts.ChunkSize]byte

	// If the input so far ends on a buffer boundary, last is the root node of
	// its final buffer, which is not merged into the stack until more input
	// arrives: if it is the end of the input, it is merged differently.
	last guts.Node
	tree guts.TreeStack
}

func clampMaxThreads(n int) int32 {
	if n <= 0 {
		return 0
	}
	if n > math.MaxInt32 {
		return math.MaxInt32
	}
	return int32(n)
}

func resolveWorkers(maxThreads int32) int {
	procs := runtime.GOMAXPROCS(0)
	if maxThreads <= 0 || int(maxThreads) > procs {
		return procs
	}
	return int(maxThreads)
}

// SetMaxThreads caps the number of worker goroutines used by h for parallel
// hashing (Write, ReadFrom, and XOF/InitXOF reads derived from h). Values <= 0
// restore the default (runtime.GOMAXPROCS(0)); 1 forces strictly serial
// execution with zero goroutine fan-out.
func (h *Hasher) SetMaxThreads(n int) {
	h.maxThreads = clampMaxThreads(n)
}

// rootNode computes the root of the Merkle tree. It does not modify the
// stack.
func (h *Hasher) rootNode() guts.Node {
	if h.haveLast {
		return h.tree.Finalize(h.last)
	}
	if h.bigBuf != nil {
		return h.tree.Finalize(guts.CompressSlice(h.bigBuf[:h.buflen], &h.tree.Key, h.tree.Counter, h.tree.Flags))
	}
	return h.tree.Finalize(guts.CompressChunk(h.smallBuf[:h.buflen], &h.tree.Key, h.tree.Counter, h.tree.Flags))
}

// Write implements hash.Hash.
func (h *Hasher) Write(p []byte) (int, error) {
	const bufHeight = 4 // log2(guts.MaxSIMD)
	lenp := len(p)
	if lenp == 0 {
		return 0, nil
	}

	// more input has arrived, so the last buffer was not the final one
	if h.haveLast {
		h.tree.PushSubtree(guts.ChainingValue(h.last), bufHeight)
		h.haveLast = false
	}

	// fill the partial buffer, if non-empty
	if h.buflen > 0 {
		if h.bigBuf == nil {
			if h.buflen+len(p) <= guts.ChunkSize {
				h.buflen += copy(h.smallBuf[h.buflen:], p)
				return lenp, nil
			}
			h.bigBuf = new([simdBufSize]byte)
			copy(h.bigBuf[:h.buflen], h.smallBuf[:h.buflen])
		}
		n := copy(h.bigBuf[h.buflen:], p)
		h.buflen += n
		p = p[n:]
		if h.buflen < simdBufSize {
			return lenp, nil
		}
		node := guts.CompressBuffer(h.bigBuf, simdBufSize, &h.tree.Key, h.tree.Counter, h.tree.Flags)
		h.buflen = 0
		if len(p) == 0 {
			h.last, h.haveLast = node, true
			return lenp, nil
		}
		h.tree.PushSubtree(guts.ChainingValue(node), bufHeight)
	}

	// compress full 16 KiB SIMD buffers directly from p
	if len(p) >= simdBufSize {
		full := p[:len(p)-len(p)%simdBufSize]
		p = p[len(full):]
		if len(p) == 0 {
			// p ends on a buffer boundary
			final := (*[simdBufSize]byte)(full[len(full)-simdBufSize:])
			h.tree.PushBuffersThreads(full[:len(full)-simdBufSize], int(h.maxThreads))
			h.last = guts.CompressBuffer(final, simdBufSize, &h.tree.Key, h.tree.Counter, h.tree.Flags)
			h.haveLast = true
			return lenp, nil
		}
		h.tree.PushBuffersThreads(full, int(h.maxThreads))
	}

	// buffer the remainder
	if h.bigBuf != nil {
		h.buflen = copy(h.bigBuf[:], p)
	} else if len(p) <= guts.ChunkSize {
		h.buflen = copy(h.smallBuf[:], p)
	} else {
		h.bigBuf = new([simdBufSize]byte)
		h.buflen = copy(h.bigBuf[:], p)
	}

	return lenp, nil
}

// WriteString implements io.StringWriter without copying s to a heap byte
// slice.
func (h *Hasher) WriteString(s string) (int, error) {
	const bufHeight = 4 // log2(guts.MaxSIMD)
	lens := len(s)
	if lens == 0 {
		return 0, nil
	}

	if h.haveLast {
		h.tree.PushSubtree(guts.ChainingValue(h.last), bufHeight)
		h.haveLast = false
	}

	if h.bigBuf == nil && h.buflen+len(s) <= guts.ChunkSize {
		h.buflen += copy(h.smallBuf[h.buflen:], s)
		return lens, nil
	}
	if h.bigBuf == nil {
		h.bigBuf = new([simdBufSize]byte)
		copy(h.bigBuf[:h.buflen], h.smallBuf[:h.buflen])
	}
	for len(s) > 0 {
		n := copy(h.bigBuf[h.buflen:], s)
		h.buflen += n
		s = s[n:]
		if h.buflen < simdBufSize {
			return lens, nil
		}
		node := guts.CompressBuffer(h.bigBuf, simdBufSize, &h.tree.Key, h.tree.Counter, h.tree.Flags)
		h.buflen = 0
		if len(s) == 0 {
			h.last, h.haveLast = node, true
			return lens, nil
		}
		h.tree.PushSubtree(guts.ChainingValue(node), bufHeight)
	}
	return lens, nil
}

const readFromBufSize = 256 * 1024 // 16 * 16 KiB: aligned eigentree batch for multi-core ReadFrom

var readFromBufPool = sync.Pool{
	New: func() any { return new([readFromBufSize]byte) },
}

// ReadFrom implements io.ReaderFrom, reading from r in pooled 256 KiB batches
// so io.Copy(h, r) automatically engages multi-core SIMD hashing.
func (h *Hasher) ReadFrom(r io.Reader) (int64, error) {
	buf := readFromBufPool.Get().(*[readFromBufSize]byte)
	defer readFromBufPool.Put(buf)
	var total int64
	fill := 0
	for {
		n, err := r.Read(buf[fill:])
		if n > 0 {
			fill += n
			total += int64(n)
		}
		if fill == len(buf) || (err != nil && fill > 0) {
			h.Write(buf[:fill])
			fill = 0
		}
		if err != nil {
			if err == io.EOF {
				return total, nil
			}
			return total, err
		}
	}
}

// writeRootOutput writes len(dst) output bytes derived from finalized root.
func writeRootOutput(dst []byte, root guts.Node, maxThreads int32) {
	if len(dst) <= 32 {
		out := guts.Sum256Node(&root)
		copy(dst, out[:])
	} else if len(dst) <= 64 {
		out := guts.Sum512Node(&root)
		copy(dst, out[:])
	} else {
		var or OutputReader
		or.n = root
		or.maxThreads = maxThreads
		or.Read(dst)
	}
}

// Sum implements hash.Hash.
func (h *Hasher) Sum(b []byte) (sum []byte) {
	// We need to append h.Size() bytes to b. Reuse b's capacity if possible;
	// otherwise, allocate a new slice.
	if total := len(b) + h.Size(); cap(b) >= total {
		sum = b[:total]
	} else {
		sum = make([]byte, total)
		copy(sum, b)
	}
	writeRootOutput(sum[len(b):], h.rootNode(), h.maxThreads)
	return
}

// Reset implements hash.Hash.
func (h *Hasher) Reset() {
	h.tree.Reset()
	h.buflen = 0
	h.haveLast = false
}

// BlockSize implements hash.Hash.
func (h *Hasher) BlockSize() int { return 64 }

// Size implements hash.Hash.
func (h *Hasher) Size() int { return h.size }

// InitXOF initializes dst as an OutputReader for the current hash state
// without heap-allocating the reader.
func (h *Hasher) InitXOF(dst *OutputReader) {
	dst.n = h.rootNode()
	dst.off = 0
	dst.bufOff = 0
	dst.bufLen = 0
	dst.maxThreads = h.maxThreads
}

// XOF returns an OutputReader initialized with the current hash state.
func (h *Hasher) XOF() *OutputReader {
	or := new(OutputReader)
	h.InitXOF(or)
	return or
}

func newHasher(key [8]uint32, flags uint32, size int) *Hasher {
	return &Hasher{
		tree: guts.TreeStack{Key: key, Flags: flags},
		size: size,
	}
}

// New returns a Hasher for the specified digest size and key. If key is nil,
// the hash is unkeyed. Otherwise, len(key) must be 32.
func New(size int, key []byte) *Hasher {
	if key == nil {
		return newHasher(guts.IV, 0, size)
	}
	return newHasher(guts.BytesToCV(key), guts.FlagKeyedHash, size)
}

// sumRootLarge computes the root node for len(b) > MaxSIMD*ChunkSize with O(1)
// auxiliary memory by decomposing arbitrary lengths into power-of-2 eigentrees.
func sumRootLarge(b []byte, key [8]uint32, flags uint32, maxThreads int) guts.Node {
	const bufsize = simdBufSize
	numFull := len(b) / bufsize
	rem := len(b) % bufsize

	if rem == 0 && numFull >= 2 && numFull&(numFull-1) == 0 {
		n := guts.CompressEigentreeThreads(b, &key, 0, flags, maxThreads)
		n.Flags |= guts.FlagRoot
		return n
	}

	ts := guts.TreeStack{Key: key, Flags: flags}
	if rem > 0 {
		ts.PushBuffersThreads(b[:numFull*bufsize], maxThreads)
		return ts.Finalize(guts.CompressSlice(b[numFull*bufsize:], &key, ts.Counter, flags))
	}

	// rem == 0 and numFull is not a power of 2 (so numFull >= 3).
	if numFull <= 64 {
		return ts.FinalizeTailBuffersThreads(b, maxThreads)
	}
	lastBufs := numFull & -numFull
	if lastBufs >= 64 {
		prefix := (numFull - lastBufs) * bufsize
		ts.PushBuffersThreads(b[:prefix], maxThreads)
		last := guts.CompressEigentreeThreads(b[prefix:], &key, ts.Counter, flags, maxThreads)
		return ts.Finalize(last)
	}
	bigBufs := numFull &^ 63
	ts.PushBuffersThreads(b[:bigBufs*bufsize], maxThreads)
	return ts.FinalizeTailBuffersThreads(b[bigBufs*bufsize:], maxThreads)
}

func sumRoot(b []byte, key [8]uint32, flags uint32, maxThreads int) guts.Node {
	if len(b) <= guts.BlockSize {
		return guts.Node{
			CV:       key,
			Block:    guts.PadBlock(b),
			BlockLen: uint32(len(b)),
			Flags:    guts.FlagChunkStart | guts.FlagChunkEnd | guts.FlagRoot | flags,
		}
	}
	if len(b) <= simdBufSize {
		n := guts.CompressSlice(b, &key, 0, flags)
		n.Flags |= guts.FlagRoot
		return n
	}
	return sumRootLarge(b, key, flags, maxThreads)
}

// Sum256 returns the unkeyed BLAKE3 hash of b, truncated to 256 bits.
func Sum256(b []byte) (out [32]byte) {
	if len(b) <= guts.BlockSize {
		guts.Sum256BlockInto(&out, b)
		return out
	}
	if len(b) <= guts.ChunkSize {
		guts.Sum256ChunkInto(&out, b)
		return out
	}
	if len(b) <= simdBufSize {
		return guts.Sum256Slice(b)
	}
	n := sumRootLarge(b, guts.IV, 0, 0)
	return guts.Sum256Node(&n)
}

// Sum256Into writes the unkeyed 256-bit BLAKE3 hash of b directly into out.
func Sum256Into(out *[32]byte, b []byte) {
	if len(b) <= guts.BlockSize {
		guts.Sum256BlockInto(out, b)
		return
	}
	if len(b) <= guts.ChunkSize {
		guts.Sum256ChunkInto(out, b)
		return
	}
	if len(b) <= simdBufSize {
		*out = guts.Sum256Slice(b)
		return
	}
	n := sumRootLarge(b, guts.IV, 0, 0)
	*out = guts.Sum256Node(&n)
}

// Sum256Threads returns the unkeyed 256-bit BLAKE3 hash of b, capping parallel
// worker goroutines to maxThreads (<= 0 uses runtime.GOMAXPROCS(0); 1 runs
// strictly serially with zero heap allocations).
func Sum256Threads(b []byte, maxThreads int) (out [32]byte) {
	if len(b) <= guts.BlockSize {
		guts.Sum256BlockInto(&out, b)
		return out
	}
	if len(b) <= guts.ChunkSize {
		guts.Sum256ChunkInto(&out, b)
		return out
	}
	if len(b) <= simdBufSize {
		return guts.Sum256Slice(b)
	}
	n := sumRootLarge(b, guts.IV, 0, maxThreads)
	return guts.Sum256Node(&n)
}

// Sum256String returns the unkeyed 256-bit BLAKE3 hash of s with zero heap
// allocations and without unsafe conversions.
func Sum256String(s string) (out [32]byte) {
	if len(s) <= guts.BlockSize {
		var buf [guts.BlockSize]byte
		copy(buf[:], s)
		guts.Sum256BlockInto(&out, buf[:len(s)])
		return out
	}
	if len(s) <= guts.ChunkSize {
		var buf [guts.ChunkSize]byte
		copy(buf[:], s)
		guts.Sum256ChunkInto(&out, buf[:len(s)])
		return out
	}
	sum256StringLarge(&out, s)
	return out
}

//go:noinline
func sum256StringLarge(out *[32]byte, s string) {
	var buf [simdBufSize]byte
	if len(s) <= simdBufSize {
		n := copy(buf[:], s)
		*out = guts.Sum256Slice(buf[:n])
		return
	}
	ts := guts.TreeStack{Key: guts.IV}
	for len(s) > simdBufSize {
		copy(buf[:], s[:simdBufSize])
		cv := guts.ChainingValue(guts.CompressBuffer(&buf, simdBufSize, &ts.Key, ts.Counter, 0))
		ts.PushSubtree(cv, 4)
		s = s[simdBufSize:]
	}
	n := copy(buf[:], s)
	root := ts.Finalize(guts.CompressSlice(buf[:n], &ts.Key, ts.Counter, 0))
	*out = guts.Sum256Node(&root)
}

// Sum512 returns the unkeyed BLAKE3 hash of b, truncated to 512 bits.
func Sum512(b []byte) [64]byte {
	return Sum512Threads(b, 0)
}

// Sum512Threads returns the unkeyed 512-bit BLAKE3 hash of b, capping parallel
// worker goroutines to maxThreads (<= 0 uses runtime.GOMAXPROCS(0); 1 runs
// strictly serially with zero heap allocations).
func Sum512Threads(b []byte, maxThreads int) (out [64]byte) {
	if len(b) <= guts.BlockSize {
		guts.Sum512BlockInto(&out, b)
		return out
	}
	var n guts.Node
	if len(b) <= simdBufSize {
		n = guts.CompressSlice(b, &guts.IV, 0, 0)
		n.Flags |= guts.FlagRoot
	} else {
		n = sumRootLarge(b, guts.IV, 0, maxThreads)
	}
	guts.Sum512NodeInto(&out, &n)
	return out
}

// KeyedSum256 returns the 256-bit BLAKE3 keyed hash (MAC) of b under the
// 32-byte key with zero heap allocations for inputs under 128 KiB.
func KeyedSum256(key *[32]byte, b []byte) [32]byte {
	n := sumRoot(b, guts.BytesToCV(key[:]), guts.FlagKeyedHash, 0)
	return guts.Sum256Node(&n)
}

// KeyedSum512 returns the 512-bit BLAKE3 keyed hash (MAC) of b under the
// 32-byte key with zero heap allocations for inputs under 128 KiB.
func KeyedSum512(key *[32]byte, b []byte) (out [64]byte) {
	n := sumRoot(b, guts.BytesToCV(key[:]), guts.FlagKeyedHash, 0)
	guts.Sum512NodeInto(&out, &n)
	return out
}

func deriveContextCV(ctx string) [8]uint32 {
	if len(ctx) <= guts.BlockSize {
		var buf [guts.BlockSize]byte
		copy(buf[:], ctx)
		block := guts.PadBlock(buf[:])
		return guts.CompressCV(&guts.IV, &block, 0, uint32(len(ctx)), guts.FlagChunkStart|guts.FlagChunkEnd|guts.FlagRoot|guts.FlagDeriveKeyContext)
	}
	ts := guts.TreeStack{Key: guts.IV, Flags: guts.FlagDeriveKeyContext}
	var chunk [guts.ChunkSize]byte
	for len(ctx) > guts.ChunkSize {
		copy(chunk[:], ctx[:guts.ChunkSize])
		cv := guts.ChainingValue(guts.CompressChunk(chunk[:], &ts.Key, ts.Counter, ts.Flags))
		ts.PushSubtree(cv, 0)
		ctx = ctx[guts.ChunkSize:]
	}
	n := copy(chunk[:], ctx)
	return guts.ChainingValue(ts.Finalize(guts.CompressChunk(chunk[:n], &ts.Key, ts.Counter, ts.Flags)))
}

// DeriveKey derives a subkey from ctx and srcKey. ctx should be hardcoded,
// globally unique, and application-specific. A good format for ctx strings is:
//
//	[application] [commit timestamp] [purpose]
//
// e.g.:
//
//	example.com 2019-12-25 16:18:03 session tokens v1
//
// The purpose of these requirements is to ensure that an attacker cannot trick
// two different applications into using the same context string.
func DeriveKey(subKey []byte, ctx string, srcKey []byte) {
	if len(subKey) == 0 {
		return
	}
	root := sumRoot(srcKey, deriveContextCV(ctx), guts.FlagDeriveKeyMaterial, 0)
	writeRootOutput(subKey, root, 0)
}

// An OutputReader produces a seekable stream of 2^64 - 1 pseudorandom output
// bytes.
type OutputReader struct {
	n          guts.Node
	off        uint64
	bufOff     uint64 // stream offset corresponding to buf[0]
	bufLen     int32  // valid bytes in buf[0:bufLen]
	maxThreads int32
	buf        [guts.MaxSIMD * guts.BlockSize]byte
}

// SetMaxThreads caps the number of worker goroutines used for large parallel
// XOF reads (>= 128 KiB). Values <= 0 restore the default
// (runtime.GOMAXPROCS(0)); 1 forces strictly serial zero-allocation reads.
func (or *OutputReader) SetMaxThreads(n int) {
	or.maxThreads = clampMaxThreads(n)
}

// Read implements io.Reader. Callers may assume that Read returns len(p), nil
// unless the read would extend beyond the end of the stream.
func (or *OutputReader) Read(p []byte) (int, error) {
	if or.off == math.MaxUint64 {
		return 0, io.EOF
	} else if rem := math.MaxUint64 - or.off; uint64(len(p)) > rem {
		p = p[:rem]
	}
	lenp := len(p)
	if lenp == 0 {
		return 0, nil
	}

	// Drain valid buffered bytes if current offset falls inside buf.
	if or.bufLen > 0 && or.off >= or.bufOff && or.off-or.bufOff < uint64(or.bufLen) {
		start := int(or.off - or.bufOff)
		n := copy(p, or.buf[start:or.bufLen])
		p = p[n:]
		or.off += uint64(n)
	}

	const bufsize = guts.MaxSIMD * guts.BlockSize
	for len(p) > 0 {
		blockStart := (or.off / guts.BlockSize) * guts.BlockSize
		inBlock := int(or.off - blockStart)
		or.n.Counter = or.off / guts.BlockSize

		if inBlock == 0 && len(p) >= bufsize {
			numBufs := len(p) / bufsize
			n := numBufs * bufsize
			if numBufs < 2*xofMinBufsPerWorker {
				guts.CompressBlocksRun(p[:n], &or.n)
			} else if workers := min(numBufs/xofMinBufsPerWorker, resolveWorkers(or.maxThreads)); workers <= 1 {
				guts.CompressBlocksRun(p[:n], &or.n)
			} else {
				compressBlocksParallel(p[:n], or.n, workers)
			}
			p = p[n:]
			or.off += uint64(n)
			continue
		}

		// Single-block fast path on fresh/post-seek small reads within one block.
		if or.bufLen == 0 && inBlock+len(p) <= guts.BlockSize {
			guts.Sum512NodeInto((*[guts.BlockSize]byte)(or.buf[:guts.BlockSize]), &or.n)
			or.bufOff = blockStart
			or.bufLen = guts.BlockSize
			n := copy(p, or.buf[inBlock:guts.BlockSize])
			p = p[n:]
			or.off += uint64(n)
			continue
		}

		// Fill full SIMD buffer starting at blockStart.
		guts.CompressBlocks(&or.buf, or.n)
		or.bufOff = blockStart
		or.bufLen = bufsize
		n := copy(p, or.buf[inBlock:bufsize])
		p = p[n:]
		or.off += uint64(n)
	}
	return lenp, nil
}

// xofMinBufsPerWorker is the fewest 1 KiB SIMD batches worth assigning to a
// parallel XOF worker (64 KiB per worker keeps 64 KiB reads zero-alloc serial
// and fans out across 16 workers on 1 MiB reads).
const xofMinBufsPerWorker = 64

func compressBlocksParallel(p []byte, n guts.Node, workers int) {
	const bufsize = guts.MaxSIMD * guts.BlockSize
	numBufs := len(p) / bufsize
	perWorker := (numBufs + workers - 1) / workers
	var wg sync.WaitGroup
	start := 0
	for start+perWorker < numBufs {
		end := start + perWorker
		subNode := n
		subNode.Counter += uint64(start) * guts.MaxSIMD
		wg.Add(1)
		go compressBlocksWorker(p[start*bufsize:end*bufsize], subNode, &wg)
		start = end
	}
	subNode := n
	subNode.Counter += uint64(start) * guts.MaxSIMD
	guts.CompressBlocksRun(p[start*bufsize:numBufs*bufsize], &subNode)
	wg.Wait()
}

func compressBlocksWorker(dst []byte, n guts.Node, wg *sync.WaitGroup) {
	defer wg.Done()
	guts.CompressBlocksRun(dst, &n)
}

// Seek implements io.Seeker.
func (or *OutputReader) Seek(offset int64, whence int) (int64, error) {
	off := or.off
	switch whence {
	case io.SeekStart:
		if offset < 0 {
			return 0, errors.New("seek position cannot be negative")
		}
		off = uint64(offset)
	case io.SeekCurrent:
		if offset < 0 {
			if uint64(-offset) > off {
				return 0, errors.New("seek position cannot be negative")
			}
			off -= uint64(-offset)
		} else {
			off += uint64(offset)
		}
	case io.SeekEnd:
		off = uint64(offset) - 1
	default:
		panic("invalid whence")
	}
	or.off = off
	if or.bufLen > 0 && (off < or.bufOff || off-or.bufOff >= uint64(or.bufLen)) {
		or.bufLen = 0
	}
	// NOTE: or.off >= 2^63 will result in a negative return value.
	// Nothing we can do about this.
	return int64(or.off), nil
}
