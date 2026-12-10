package bao

import (
	"encoding/binary"
	"errors"
	"io"
	"math"
	"sync"
)

// ByteRange represents a half-open byte range [Offset, Offset+Length) within
// a data blob or Bao encoding.
type ByteRange struct {
	Offset uint64
	Length uint64
}

// SliceDataRange returns the aligned chunk-group byte range in the original
// content required to authenticate the slice [offset, offset+length) of a
// dataLen-byte object with the given chunk group.
//
// Per the Bao specification, when dataLen > 0 and length == 0, the returned
// range covers the single chunk group containing min(offset, dataLen-1) so
// that the slice still proves the root hash. For invalid arguments or
// dataLen == 0, it returns a zero ByteRange.
func SliceDataRange(dataLen uint64, group int, offset, length uint64) ByteRange {
	groupSize, ok := validateGroup(group)
	if !ok {
		return ByteRange{}
	}
	effStart, effEnd, ok := effectiveSliceSpan(dataLen, offset, length)
	if !ok || dataLen == 0 {
		return ByteRange{}
	}
	start := (effStart / groupSize) * groupSize
	rem := dataLen - start
	span := effEnd - start
	groups := (span-1)/groupSize + 1
	var alignedLen uint64
	if groups > rem/groupSize {
		alignedLen = rem
	} else {
		alignedLen = groups * groupSize
	}
	return ByteRange{Offset: start, Length: alignedLen}
}

func appendCoalescedRange(dst []ByteRange, base int, off, length uint64) []ByteRange {
	if length == 0 {
		return dst
	}
	if len(dst) > base {
		last := &dst[len(dst)-1]
		if last.Offset+last.Length == off {
			last.Length += length
			return dst
		}
	}
	return append(dst, ByteRange{Offset: off, Length: length})
}

type planFrame struct {
	pos    uint64
	bufLen uint64
	encOff uint64
}

func planSliceRangesAppend(dst []ByteRange, dataLen uint64, group int, offset, length uint64, outboard bool) ([]ByteRange, bool) {
	groupSize, ok := validateGroup(group)
	if !ok {
		return dst, false
	}
	effStart, effEnd, ok := effectiveSliceSpan(dataLen, offset, length)
	if !ok {
		return dst, false
	}
	if _, ok := encodedSizeU64(dataLen, groupSize, outboard); !ok {
		return dst, false
	}

	dataRange := SliceDataRange(dataLen, group, offset, length)
	dataStart := dataRange.Offset
	dataEnd := dataRange.Offset + dataRange.Length

	base := len(dst)
	dst = appendCoalescedRange(dst, base, 0, 8)
	if dataLen == 0 {
		return dst, true
	}

	// Explicit stack for O(log N) pre-order traversal (max depth <= 54).
	var stack [64]planFrame
	sp := 1
	stack[0] = planFrame{pos: 0, bufLen: dataLen, encOff: 8}
	for sp > 0 {
		sp--
		f := stack[sp]
		if !nodeOverlaps(f.pos, f.bufLen, effStart, effEnd) {
			continue
		}
		if f.bufLen <= groupSize {
			if !outboard {
				dst = appendCoalescedRange(dst, base, f.encOff, f.bufLen)
			}
			continue
		}
		if f.pos >= dataStart && f.pos+f.bufLen <= dataEnd {
			subLen, _ := subtreeEncodedSize(f.bufLen, groupSize, outboard)
			dst = appendCoalescedRange(dst, base, f.encOff, subLen)
			continue
		}
		dst = appendCoalescedRange(dst, base, f.encOff, 64)
		mid := leftSplit(f.bufLen)
		lLen, _ := subtreeEncodedSize(mid, groupSize, outboard)
		// Push right first so left is popped first (pre-order).
		stack[sp] = planFrame{pos: f.pos + mid, bufLen: f.bufLen - mid, encOff: f.encOff + 64 + lLen}
		sp++
		stack[sp] = planFrame{pos: f.pos, bufLen: mid, encOff: f.encOff + 64}
		sp++
	}
	return dst, true
}

// SliceOutboardRangesAppend appends the sorted, contiguous-coalesced byte
// ranges in an outboard encoding required to prove [offset, offset+length) of a
// dataLen-byte object.
//
// The returned ranges always start with the 8-byte length prefix at offset 0
// (coalesced with immediately following parent hashes when contiguous). Disjoint
// subtrees are skipped in O(1) and wholly-contained subtrees are emitted as a
// single contiguous range, so planning runs in O(log N) time and emits at most
// 55 ranges for any valid uint64 object size.
//
// For invalid arguments, dst is returned unchanged.
func SliceOutboardRangesAppend(dst []ByteRange, dataLen uint64, group int, offset, length uint64) []ByteRange {
	out, _ := planSliceRangesAppend(dst, dataLen, group, offset, length, true)
	return out
}

// SliceOutboardRanges returns the sorted, contiguous-coalesced byte ranges in
// an outboard encoding required to prove [offset, offset+length) of a
// dataLen-byte object. See [SliceOutboardRangesAppend] for details.
func SliceOutboardRanges(dataLen uint64, group int, offset, length uint64) []ByteRange {
	return SliceOutboardRangesAppend(nil, dataLen, group, offset, length)
}

const sliceAtBufSize = 64 * 1024

var sliceAtBufPool = sync.Pool{
	New: func() any { return new([sliceAtBufSize]byte) },
}

func readAtFull(r io.ReaderAt, p []byte, off uint64) error {
	if len(p) == 0 {
		return nil
	}
	if off > math.MaxInt64 {
		return errInvalidSlice
	}
	n, err := r.ReadAt(p, int64(off))
	if n == len(p) && (err == nil || errors.Is(err, io.EOF)) {
		return nil
	}
	if err != nil {
		return err
	}
	return io.ErrUnexpectedEOF
}

// rangeReader streams concatenated bytes from a list of ByteRanges using
// exactly one ReadAt call per range (chunked to len(buf) only if a single
// coalesced range exceeds len(buf)).
type rangeReader struct {
	ranges []ByteRange
	idx    int
	rgOff  uint64 // bytes already read from ranges[idx]
	pos    int
	end    int
}

func (rr *rangeReader) refill(r io.ReaderAt, buf []byte) error {
	for rr.idx < len(rr.ranges) {
		rg := rr.ranges[rr.idx]
		rem := rg.Length - rr.rgOff
		if rem == 0 {
			rr.idx++
			rr.rgOff = 0
			continue
		}
		n := int(min(rem, uint64(len(buf))))
		if err := readAtFull(r, buf[:n], rg.Offset+rr.rgOff); err != nil {
			return err
		}
		rr.rgOff += uint64(n)
		if rr.rgOff == rg.Length {
			rr.idx++
			rr.rgOff = 0
		}
		rr.pos = 0
		rr.end = n
		return nil
	}
	return io.EOF
}

func (rr *rangeReader) readExact(r io.ReaderAt, buf, dst []byte) error {
	for len(dst) > 0 {
		if rr.pos == rr.end {
			if err := rr.refill(r, buf); err != nil {
				if errors.Is(err, io.EOF) {
					return io.ErrUnexpectedEOF
				}
				return err
			}
		}
		n := copy(dst, buf[rr.pos:rr.end])
		rr.pos += n
		dst = dst[n:]
	}
	return nil
}

// spanReader streams a single contiguous ByteRange from an io.ReaderAt in
// batched reads of up to len(buf) bytes without requiring a []ByteRange slice.
type spanReader struct {
	off uint64
	rem uint64
	pos int
	end int
}

func (sr *spanReader) refill(r io.ReaderAt, buf []byte) error {
	if sr.rem == 0 {
		return io.EOF
	}
	n := int(min(sr.rem, uint64(len(buf))))
	if err := readAtFull(r, buf[:n], sr.off); err != nil {
		return err
	}
	sr.off += uint64(n)
	sr.rem -= uint64(n)
	sr.pos = 0
	sr.end = n
	return nil
}

// sliceOutWriter buffers small parent/chunk writes before flushing to dst.
type sliceOutWriter struct {
	dst io.Writer
	buf []byte
	pos int
}

func (w *sliceOutWriter) flush() error {
	if w.pos == 0 {
		return nil
	}
	_, err := w.dst.Write(w.buf[:w.pos])
	w.pos = 0
	return err
}

func (w *sliceOutWriter) write(p []byte) error {
	for len(p) > 0 {
		if w.pos == 0 && len(p) >= len(w.buf) {
			_, err := w.dst.Write(p)
			return err
		}
		n := copy(w.buf[w.pos:], p)
		w.pos += n
		p = p[n:]
		if w.pos == len(w.buf) {
			if err := w.flush(); err != nil {
				return err
			}
		}
	}
	return nil
}

func (w *sliceOutWriter) copyFromRange(r io.ReaderAt, buf []byte, rr *rangeReader, count uint64) error {
	for count > 0 {
		if rr.pos == rr.end {
			if err := rr.refill(r, buf); err != nil {
				if errors.Is(err, io.EOF) {
					return io.ErrUnexpectedEOF
				}
				return err
			}
		}
		avail := uint64(rr.end - rr.pos)
		n := int(min(count, avail))
		if err := w.write(buf[rr.pos : rr.pos+n]); err != nil {
			return err
		}
		rr.pos += n
		count -= uint64(n)
	}
	return nil
}

func (w *sliceOutWriter) copyFromSpan(r io.ReaderAt, buf []byte, sr *spanReader, count uint64) error {
	for count > 0 {
		if sr.pos == sr.end {
			if err := sr.refill(r, buf); err != nil {
				if errors.Is(err, io.EOF) {
					return io.ErrUnexpectedEOF
				}
				return err
			}
		}
		avail := uint64(sr.end - sr.pos)
		n := int(min(count, avail))
		if err := w.write(buf[sr.pos : sr.pos+n]); err != nil {
			return err
		}
		sr.pos += n
		count -= uint64(n)
	}
	return nil
}

type emitFrame struct {
	pos    uint64
	bufLen uint64
}

// ExtractSliceAt extracts a Bao slice proof for [offset, offset+length) from
// random-access readers in O(log N) I/O and O(1) memory, writing bytes
// identical to [ExtractSlice] into dst.
//
// In outboard mode (outboard != nil), data must provide the original content
// bytes at their true object offsets and outboard must provide the outboard
// encoding; ExtractSliceAt plans coalesced ranges via
// [SliceOutboardRangesAppend] and [SliceDataRange], issuing one ReadAt per
// coalesced outboard range and batched 64 KiB data reads.
//
// In combined mode (outboard == nil), data must provide the combined Bao
// encoding; ExtractSliceAt issues one ReadAt per coalesced byte range directly
// from data.
func ExtractSliceAt(dst io.Writer, data, outboard io.ReaderAt, dataLen uint64, group int, offset, length uint64) error {
	if data == nil {
		return errNilDataReader
	}
	groupSize, ok := validateGroup(group)
	if !ok {
		return errInvalidGroup
	}
	effStart, effEnd, ok := effectiveSliceSpan(dataLen, offset, length)
	if !ok {
		return errInvalidSlice
	}

	combined := outboard == nil
	var rangeBuf [128]ByteRange
	ranges, ok := planSliceRangesAppend(rangeBuf[:0], dataLen, group, offset, length, !combined)
	if !ok {
		return errInvalidSlice
	}

	obPooled := sliceAtBufPool.Get().(*[sliceAtBufSize]byte)
	defer sliceAtBufPool.Put(obPooled)
	outPooled := sliceAtBufPool.Get().(*[sliceAtBufSize]byte)
	defer sliceAtBufPool.Put(outPooled)

	outW := sliceOutWriter{dst: dst, buf: outPooled[:]}

	if combined {
		rr := rangeReader{ranges: ranges}
		if err := rr.readExact(data, obPooled[:], outPooled[:8]); err != nil {
			return err
		}
		if binary.LittleEndian.Uint64(outPooled[:8]) != dataLen {
			return errHeaderMismatch
		}
		outW.pos = 8
		var total uint64
		for _, rg := range ranges {
			total += rg.Length
		}
		if total > 8 {
			if err := outW.copyFromRange(data, obPooled[:], &rr, total-8); err != nil {
				return err
			}
		}
		return outW.flush()
	}

	// Outboard mode: interleave planned pre-order parents from outboard with
	// aligned leaf chunk groups from data.
	obRR := rangeReader{ranges: ranges}
	if err := obRR.readExact(outboard, obPooled[:], outPooled[:8]); err != nil {
		return err
	}
	if binary.LittleEndian.Uint64(outPooled[:8]) != dataLen {
		return errHeaderMismatch
	}
	outW.pos = 8
	if dataLen == 0 {
		return outW.flush()
	}

	dataPooled := sliceAtBufPool.Get().(*[sliceAtBufSize]byte)
	defer sliceAtBufPool.Put(dataPooled)
	dr := SliceDataRange(dataLen, group, offset, length)
	dataSR := spanReader{off: dr.Offset, rem: dr.Length}

	// Iterative pre-order walk (max depth <= 54) keeps all state on the stack.
	var stack [64]emitFrame
	sp := 1
	stack[0] = emitFrame{pos: 0, bufLen: dataLen}
	for sp > 0 {
		sp--
		f := stack[sp]
		if !nodeOverlaps(f.pos, f.bufLen, effStart, effEnd) {
			continue
		}
		if f.bufLen <= groupSize {
			if err := outW.copyFromSpan(data, dataPooled[:], &dataSR, f.bufLen); err != nil {
				return err
			}
			continue
		}
		if err := outW.copyFromRange(outboard, obPooled[:], &obRR, 64); err != nil {
			return err
		}
		mid := leftSplit(f.bufLen)
		stack[sp] = emitFrame{pos: f.pos + mid, bufLen: f.bufLen - mid}
		sp++
		stack[sp] = emitFrame{pos: f.pos, bufLen: mid}
		sp++
	}
	return outW.flush()
}

// VerifyChunkWithProof verifies group-aligned content bytes directly against
// sparse pre-order 64-byte parent pairs (typically fetched[8:] from
// [SliceOutboardRanges]) and root without constructing an intermediate slice
// buffer.
//
// offset must be a multiple of 1024<<group, and offset+len(chunks) must be a
// multiple of 1024<<group or equal to dataLen. For empty inputs (dataLen == 0),
// chunks and proofParents must be empty and the empty root hash is verified
// against root.
func VerifyChunkWithProof(chunks, proofParents []byte, dataLen uint64, group int, offset uint64, root [32]byte) bool {
	return verifyAlignedChunks(chunks, proofParents, dataLen, group, offset, root, true)
}
