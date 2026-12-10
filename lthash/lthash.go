// SPDX-License-Identifier: Apache-2.0 OR MIT

package lthash

import (
	"crypto/subtle"
	"errors"
	"slices"
	"sync"

	"github.com/0xCarbon/blake3"
	"github.com/0xCarbon/blake3/guts"
)

const (
	stateSize   = 2048
	headerSize  = 8
	encodedSize = headerSize + stateSize // 2056 bytes
	wireMagic   = "b3lt\x01"
	variant16   = 16
	variant32   = 32

	simdBufSize = guts.MaxSIMD * guts.ChunkSize

	checksumCtxPrefix16 = "blake3.lthash16.v1.checksum\x00"
	checksumCtxPrefix32 = "blake3.lthash32.v1.checksum\x00"

	keyedChecksumCtx16 = "blake3.lthash16.v1.keyed-checksum"
	keyedChecksumCtx32 = "blake3.lthash32.v1.keyed-checksum"
)

var (
	errUninitialized  = errors.New("lthash: uninitialized hash state")
	errInvalidMagic   = errors.New("lthash: invalid binary header")
	errInvalidVariant = errors.New("lthash: binary variant mismatch")
	errInvalidData    = errors.New("lthash: invalid binary encoding")

	keyedChecksumDomainCV16 = deriveContextCVParts(keyedChecksumCtx16, "")
	keyedChecksumDomainCV32 = deriveContextCVParts(keyedChecksumCtx32, "")

	// xofBufPool avoids heap-allocating a 2048-byte staging buffer on AddHash /
	// RemoveHash / AddHashWeighted, since (*blake3.OutputReader).Read escapes
	// its destination slice parameter through its parallel XOF goroutine path.
	xofBufPool = sync.Pool{
		New: func() any { return new([stateSize]byte) },
	}
)

// ltCore holds the canonical little-endian accumulator state and precomputed
// item/checksum domain parameters shared by Hash16 and Hash32.
type ltCore struct {
	state         [stateSize]byte
	itemCV        [8]uint32
	checksumCV    [8]uint32
	itemFlags     uint32
	checksumFlags uint32
	variant       uint8
}

func newCoreContext(context string, variant uint8, checksumPrefix string) ltCore {
	// TODO(wave3): simplify context CV derivation to blake3.NewKeyDeriver once Wave 3 lands.
	return ltCore{
		itemCV:        deriveContextCVParts("", context),
		checksumCV:    deriveContextCVParts(checksumPrefix, context),
		itemFlags:     guts.FlagDeriveKeyMaterial,
		checksumFlags: guts.FlagDeriveKeyMaterial,
		variant:       variant,
	}
}

func newCoreKeyed(key *[32]byte, variant uint8, domainCV *[8]uint32) ltCore {
	if key == nil {
		panic("lthash: nil key")
	}
	block := guts.PadBlock(key[:])
	checksumCV := guts.CompressCV(
		domainCV,
		&block,
		0,
		uint32(len(key)),
		guts.FlagChunkStart|guts.FlagChunkEnd|guts.FlagRoot|guts.FlagDeriveKeyMaterial,
	)
	return ltCore{
		itemCV:        guts.BytesToCV(key[:]),
		checksumCV:    checksumCV,
		itemFlags:     guts.FlagKeyedHash,
		checksumFlags: guts.FlagKeyedHash,
		variant:       variant,
	}
}

func (c *ltCore) initialized(expectedVariant uint8) bool {
	return c.variant == expectedVariant &&
		(c.itemFlags == guts.FlagDeriveKeyMaterial || c.itemFlags == guts.FlagKeyedHash)
}

func (c *ltCore) expandItem(out *[stateSize]byte, item []byte) {
	root := compressRoot(item, &c.itemCV, c.itemFlags)
	guts.CompressBlocksRun(out[:], &root)
}

func (c *ltCore) expandString(out *[stateSize]byte, s string) {
	root := compressRootString(s, &c.itemCV, c.itemFlags)
	guts.CompressBlocksRun(out[:], &root)
}

func expandHash(out *[stateSize]byte, ih *blake3.Hasher) {
	var xof blake3.OutputReader
	ih.InitXOF(&xof)
	_, _ = xof.Read(out[:])
}

func (c *ltCore) checksum() [32]byte {
	root := guts.CompressSlice(c.state[:], &c.checksumCV, 0, c.checksumFlags)
	root.Flags |= guts.FlagRoot
	return guts.Sum256Node(&root)
}

func (c *ltCore) reset() {
	clear(c.state[:])
}

func (c *ltCore) appendBinary(b []byte, expectedVariant uint8) ([]byte, error) {
	if !c.initialized(expectedVariant) {
		return nil, errUninitialized
	}
	b = slices.Grow(b, encodedSize)
	start := len(b)
	b = b[:start+encodedSize]
	dst := b[start:]

	copy(dst[0:5], wireMagic)
	dst[5] = expectedVariant
	dst[6] = 0
	dst[7] = 0
	copy(dst[headerSize:], c.state[:])
	return b, nil
}

func (c *ltCore) unmarshalBinary(data []byte, expectedVariant uint8) error {
	if !c.initialized(expectedVariant) {
		return errUninitialized
	}
	if len(data) < len(wireMagic) || string(data[:5]) != wireMagic {
		return errInvalidMagic
	}
	if len(data) != encodedSize {
		return errInvalidData
	}
	if data[5] != expectedVariant {
		return errInvalidVariant
	}
	if data[6] != 0 || data[7] != 0 {
		return errInvalidData
	}
	copy(c.state[:], data[headerSize:])
	return nil
}

// deriveContextCVParts computes the BLAKE3 context chaining value for the
// concatenation prefix + ctx without allocating a combined string.
func deriveContextCVParts(prefix, ctx string) [8]uint32 {
	total := len(prefix) + len(ctx)
	if total <= guts.BlockSize {
		var buf [guts.BlockSize]byte
		n := copy(buf[:], prefix)
		copy(buf[n:], ctx)
		block := guts.PadBlock(buf[:])
		return guts.CompressCV(
			&guts.IV,
			&block,
			0,
			uint32(total),
			guts.FlagChunkStart|guts.FlagChunkEnd|guts.FlagRoot|guts.FlagDeriveKeyContext,
		)
	}
	ts := guts.TreeStack{Key: guts.IV, Flags: guts.FlagDeriveKeyContext}
	var chunk [guts.ChunkSize]byte
	fill := 0
	rem := total
	feed := func(s string) {
		for len(s) > 0 {
			n := copy(chunk[fill:], s)
			fill += n
			s = s[n:]
			rem -= n
			if fill == guts.ChunkSize && rem > 0 {
				cv := guts.ChainingValue(guts.CompressChunk(chunk[:], &ts.Key, ts.Counter, ts.Flags))
				ts.PushSubtree(cv, 0)
				fill = 0
			}
		}
	}
	feed(prefix)
	feed(ctx)
	return guts.ChainingValue(ts.Finalize(guts.CompressChunk(chunk[:fill], &ts.Key, ts.Counter, ts.Flags)))
}

// compressRoot computes the finalized root Node for b under (key, flags),
// staying zero-allocation on the stack for <= 112 KiB and engaging multi-core
// parallelism for >= 128 KiB.
// TODO(wave2): replace with guts.CompressRoot(b, key, flags, 0) once Wave 2 lands.
func compressRoot(b []byte, key *[8]uint32, flags uint32) guts.Node {
	if len(b) <= guts.BlockSize {
		return guts.Node{
			CV:       *key,
			Block:    guts.PadBlock(b),
			BlockLen: uint32(len(b)),
			Flags:    guts.FlagChunkStart | guts.FlagChunkEnd | guts.FlagRoot | flags,
		}
	}
	if len(b) <= simdBufSize {
		n := guts.CompressSlice(b, key, 0, flags)
		n.Flags |= guts.FlagRoot
		return n
	}
	return compressRootLarge(b, key, flags)
}

//go:noinline
func compressRootLarge(b []byte, key *[8]uint32, flags uint32) guts.Node {
	numFull := len(b) / simdBufSize
	rem := len(b) % simdBufSize

	if rem == 0 && numFull >= 2 && numFull&(numFull-1) == 0 {
		n := guts.CompressEigentreeThreads(b, key, 0, flags, 0)
		n.Flags |= guts.FlagRoot
		return n
	}

	ts := guts.TreeStack{Key: *key, Flags: flags}
	if rem > 0 {
		ts.PushBuffersThreads(b[:numFull*simdBufSize], 0)
		return ts.Finalize(guts.CompressSlice(b[numFull*simdBufSize:], key, ts.Counter, flags))
	}

	if numFull <= 64 {
		return ts.FinalizeTailBuffersThreads(b, 0)
	}
	lastBufs := numFull & -numFull
	if lastBufs >= 64 {
		prefix := (numFull - lastBufs) * simdBufSize
		ts.PushBuffersThreads(b[:prefix], 0)
		last := guts.CompressEigentreeThreads(b[prefix:], key, ts.Counter, flags, 0)
		return ts.Finalize(last)
	}
	bigBufs := numFull &^ 63
	ts.PushBuffersThreads(b[:bigBufs*simdBufSize], 0)
	return ts.FinalizeTailBuffersThreads(b[bigBufs*simdBufSize:], 0)
}

func compressRootString(s string, key *[8]uint32, flags uint32) guts.Node {
	if len(s) <= guts.BlockSize {
		var buf [guts.BlockSize]byte
		copy(buf[:], s)
		return guts.Node{
			CV:       *key,
			Block:    guts.PadBlock(buf[:]),
			BlockLen: uint32(len(s)),
			Flags:    guts.FlagChunkStart | guts.FlagChunkEnd | guts.FlagRoot | flags,
		}
	}
	if len(s) <= guts.ChunkSize {
		var buf [guts.ChunkSize]byte
		n := copy(buf[:], s)
		node := guts.CompressChunk(buf[:n], key, 0, flags)
		node.Flags |= guts.FlagRoot
		return node
	}
	return compressRootStringLarge(s, key, flags)
}

//go:noinline
func compressRootStringLarge(s string, key *[8]uint32, flags uint32) guts.Node {
	var buf [simdBufSize]byte
	if len(s) <= simdBufSize {
		n := copy(buf[:], s)
		node := guts.CompressSlice(buf[:n], key, 0, flags)
		node.Flags |= guts.FlagRoot
		return node
	}
	ts := guts.TreeStack{Key: *key, Flags: flags}
	for len(s) > simdBufSize {
		copy(buf[:], s[:simdBufSize])
		cv := guts.ChainingValue(guts.CompressBuffer(&buf, simdBufSize, &ts.Key, ts.Counter, ts.Flags))
		ts.PushSubtree(cv, 4)
		s = s[simdBufSize:]
	}
	n := copy(buf[:], s)
	return ts.Finalize(guts.CompressSlice(buf[:n], &ts.Key, ts.Counter, ts.Flags))
}

// Hash16 is an incremental homomorphic multiset hash (LtHash16) over 1024
// little-endian uint16 lanes modulo 2¹⁶ backed by BLAKE3-XOF.
//
// Zero values of Hash16 are not ready for use; construct instances with [New16]
// or [NewKeyed16].
type Hash16 struct {
	core ltCore
}

// New16 returns a new empty [Hash16] domain-separated by context using BLAKE3
// key-derivation mode.
func New16(context string) *Hash16 {
	return &Hash16{core: newCoreContext(context, variant16, checksumCtxPrefix16)}
}

// NewKeyed16 returns a new empty [Hash16] keyed with the 32-byte secret key
// using BLAKE3 keyed mode. It panics if key is nil.
func NewKeyed16(key *[32]byte) *Hash16 {
	return &Hash16{core: newCoreKeyed(key, variant16, &keyedChecksumDomainCV16)}
}

// TODO(wave3): add (*Hash16).NewItemHasher() *blake3.Hasher using
// blake3.KeyDeriver.NewHasher(32) for context mode and blake3.New(32, key)
// for keyed mode once Wave 3 lands.

// Add inserts item into the multiset.
func (h *Hash16) Add(item []byte) {
	var buf [stateSize]byte
	h.core.expandItem(&buf, item)
	add16(&h.core.state, &buf)
}

// AddString inserts s into the multiset without copying s to a heap byte slice.
func (h *Hash16) AddString(s string) {
	var buf [stateSize]byte
	h.core.expandString(&buf, s)
	add16(&h.core.state, &buf)
}

// AddHash inserts the item represented by the streaming BLAKE3 hasher ih into
// the multiset without mutating ih.
func (h *Hash16) AddHash(ih *blake3.Hasher) {
	buf := xofBufPool.Get().(*[stateSize]byte)
	expandHash(buf, ih)
	add16(&h.core.state, buf)
	xofBufPool.Put(buf)
}

// Remove deletes one occurrence of item from the multiset.
func (h *Hash16) Remove(item []byte) {
	var buf [stateSize]byte
	h.core.expandItem(&buf, item)
	sub16(&h.core.state, &buf)
}

// RemoveString deletes one occurrence of s from the multiset without copying s
// to a heap byte slice.
func (h *Hash16) RemoveString(s string) {
	var buf [stateSize]byte
	h.core.expandString(&buf, s)
	sub16(&h.core.state, &buf)
}

// RemoveHash deletes one occurrence of the item represented by ih from the
// multiset without mutating ih.
func (h *Hash16) RemoveHash(ih *blake3.Hasher) {
	buf := xofBufPool.Get().(*[stateSize]byte)
	expandHash(buf, ih)
	sub16(&h.core.state, buf)
	xofBufPool.Put(buf)
}

// AddWeighted adds item with signed multiplicity weight in O(1) time via
// lane-wise modular multiply-accumulate modulo 2¹⁶.
func (h *Hash16) AddWeighted(item []byte, weight int64) {
	w := uint16(weight)
	switch w {
	case 0:
		return
	case 1:
		h.Add(item)
		return
	case 0xffff:
		h.Remove(item)
		return
	}
	var buf [stateSize]byte
	h.core.expandItem(&buf, item)
	mulAdd16(&h.core.state, &buf, w)
}

// AddHashWeighted adds the item represented by ih with signed multiplicity
// weight in O(1) time without mutating ih.
func (h *Hash16) AddHashWeighted(ih *blake3.Hasher, weight int64) {
	w := uint16(weight)
	switch w {
	case 0:
		return
	case 1:
		h.AddHash(ih)
		return
	case 0xffff:
		h.RemoveHash(ih)
		return
	}
	buf := xofBufPool.Get().(*[stateSize]byte)
	expandHash(buf, ih)
	mulAdd16(&h.core.state, buf, w)
	xofBufPool.Put(buf)
}

// Combine merges other's multiset state into h (h += other). It is safe when
// other == h (doubling all lanes) and is a no-op if other is nil.
func (h *Hash16) Combine(other *Hash16) {
	if other == nil {
		return
	}
	add16(&h.core.state, &other.core.state)
}

// Subtract removes other's multiset state from h (h -= other). It is safe when
// other == h (clearing h to the empty state) and is a no-op if other is nil.
func (h *Hash16) Subtract(other *Hash16) {
	if other == nil {
		return
	}
	if h == other {
		h.Reset()
		return
	}
	sub16(&h.core.state, &other.core.state)
}

// Checksum returns the domain-separated 256-bit BLAKE3 digest of h's current
// multiset state.
func (h *Hash16) Checksum() [32]byte {
	return h.core.checksum()
}

// Equal reports whether h and other hold identical accumulator states using a
// constant-time comparison.
func (h *Hash16) Equal(other *Hash16) bool {
	if h == nil || other == nil {
		return h == other
	}
	return subtle.ConstantTimeCompare(h.core.state[:], other.core.state[:]) == 1
}

// Reset clears the multiset accumulator back to the empty state while
// preserving h's configured context or key.
func (h *Hash16) Reset() {
	h.core.reset()
}

// Clone returns an independent deep copy of h.
func (h *Hash16) Clone() *Hash16 {
	cp := *h
	return &cp
}

// MarshalBinary implements [encoding.BinaryMarshaler], returning the 2056-byte
// secret-free wire encoding of h's accumulator state.
func (h *Hash16) MarshalBinary() ([]byte, error) {
	return h.AppendBinary(nil)
}

// AppendBinary implements [encoding.BinaryAppender], appending the 2056-byte
// secret-free wire encoding of h's accumulator state to b.
func (h *Hash16) AppendBinary(b []byte) ([]byte, error) {
	return h.core.appendBinary(b, variant16)
}

// UnmarshalBinary implements [encoding.BinaryUnmarshaler], restoring h's
// accumulator state from a 2056-byte wire encoding while preserving h's
// pre-configured context or key. If data is invalid or h is uninitialized, h is
// left unmodified.
func (h *Hash16) UnmarshalBinary(data []byte) error {
	return h.core.unmarshalBinary(data, variant16)
}

// Hash32 is an incremental homomorphic multiset hash (LtHash32) over 512
// little-endian uint32 lanes modulo 2³² backed by BLAKE3-XOF.
//
// Zero values of Hash32 are not ready for use; construct instances with [New32]
// or [NewKeyed32].
type Hash32 struct {
	core ltCore
}

// New32 returns a new empty [Hash32] domain-separated by context using BLAKE3
// key-derivation mode.
func New32(context string) *Hash32 {
	return &Hash32{core: newCoreContext(context, variant32, checksumCtxPrefix32)}
}

// NewKeyed32 returns a new empty [Hash32] keyed with the 32-byte secret key
// using BLAKE3 keyed mode. It panics if key is nil.
func NewKeyed32(key *[32]byte) *Hash32 {
	return &Hash32{core: newCoreKeyed(key, variant32, &keyedChecksumDomainCV32)}
}

// TODO(wave3): add (*Hash32).NewItemHasher() *blake3.Hasher using
// blake3.KeyDeriver.NewHasher(32) for context mode and blake3.New(32, key)
// for keyed mode once Wave 3 lands.

// Add inserts item into the multiset.
func (h *Hash32) Add(item []byte) {
	var buf [stateSize]byte
	h.core.expandItem(&buf, item)
	add32(&h.core.state, &buf)
}

// AddString inserts s into the multiset without copying s to a heap byte slice.
func (h *Hash32) AddString(s string) {
	var buf [stateSize]byte
	h.core.expandString(&buf, s)
	add32(&h.core.state, &buf)
}

// AddHash inserts the item represented by the streaming BLAKE3 hasher ih into
// the multiset without mutating ih.
func (h *Hash32) AddHash(ih *blake3.Hasher) {
	buf := xofBufPool.Get().(*[stateSize]byte)
	expandHash(buf, ih)
	add32(&h.core.state, buf)
	xofBufPool.Put(buf)
}

// Remove deletes one occurrence of item from the multiset.
func (h *Hash32) Remove(item []byte) {
	var buf [stateSize]byte
	h.core.expandItem(&buf, item)
	sub32(&h.core.state, &buf)
}

// RemoveString deletes one occurrence of s from the multiset without copying s
// to a heap byte slice.
func (h *Hash32) RemoveString(s string) {
	var buf [stateSize]byte
	h.core.expandString(&buf, s)
	sub32(&h.core.state, &buf)
}

// RemoveHash deletes one occurrence of the item represented by ih from the
// multiset without mutating ih.
func (h *Hash32) RemoveHash(ih *blake3.Hasher) {
	buf := xofBufPool.Get().(*[stateSize]byte)
	expandHash(buf, ih)
	sub32(&h.core.state, buf)
	xofBufPool.Put(buf)
}

// AddWeighted adds item with signed multiplicity weight in O(1) time via
// lane-wise modular multiply-accumulate modulo 2³².
func (h *Hash32) AddWeighted(item []byte, weight int64) {
	w := uint32(weight)
	switch w {
	case 0:
		return
	case 1:
		h.Add(item)
		return
	case 0xffffffff:
		h.Remove(item)
		return
	}
	var buf [stateSize]byte
	h.core.expandItem(&buf, item)
	mulAdd32(&h.core.state, &buf, w)
}

// AddHashWeighted adds the item represented by ih with signed multiplicity
// weight in O(1) time without mutating ih.
func (h *Hash32) AddHashWeighted(ih *blake3.Hasher, weight int64) {
	w := uint32(weight)
	switch w {
	case 0:
		return
	case 1:
		h.AddHash(ih)
		return
	case 0xffffffff:
		h.RemoveHash(ih)
		return
	}
	buf := xofBufPool.Get().(*[stateSize]byte)
	expandHash(buf, ih)
	mulAdd32(&h.core.state, buf, w)
	xofBufPool.Put(buf)
}

// Combine merges other's multiset state into h (h += other). It is safe when
// other == h (doubling all lanes) and is a no-op if other is nil.
func (h *Hash32) Combine(other *Hash32) {
	if other == nil {
		return
	}
	add32(&h.core.state, &other.core.state)
}

// Subtract removes other's multiset state from h (h -= other). It is safe when
// other == h (clearing h to the empty state) and is a no-op if other is nil.
func (h *Hash32) Subtract(other *Hash32) {
	if other == nil {
		return
	}
	if h == other {
		h.Reset()
		return
	}
	sub32(&h.core.state, &other.core.state)
}

// Checksum returns the domain-separated 256-bit BLAKE3 digest of h's current
// multiset state.
func (h *Hash32) Checksum() [32]byte {
	return h.core.checksum()
}

// Equal reports whether h and other hold identical accumulator states using a
// constant-time comparison.
func (h *Hash32) Equal(other *Hash32) bool {
	if h == nil || other == nil {
		return h == other
	}
	return subtle.ConstantTimeCompare(h.core.state[:], other.core.state[:]) == 1
}

// Reset clears the multiset accumulator back to the empty state while
// preserving h's configured context or key.
func (h *Hash32) Reset() {
	h.core.reset()
}

// Clone returns an independent deep copy of h.
func (h *Hash32) Clone() *Hash32 {
	cp := *h
	return &cp
}

// MarshalBinary implements [encoding.BinaryMarshaler], returning the 2056-byte
// secret-free wire encoding of h's accumulator state.
func (h *Hash32) MarshalBinary() ([]byte, error) {
	return h.AppendBinary(nil)
}

// AppendBinary implements [encoding.BinaryAppender], appending the 2056-byte
// secret-free wire encoding of h's accumulator state to b.
func (h *Hash32) AppendBinary(b []byte) ([]byte, error) {
	return h.core.appendBinary(b, variant32)
}

// UnmarshalBinary implements [encoding.BinaryUnmarshaler], restoring h's
// accumulator state from a 2056-byte wire encoding while preserving h's
// pre-configured context or key. If data is invalid or h is uninitialized, h is
// left unmodified.
func (h *Hash32) UnmarshalBinary(data []byte) error {
	return h.core.unmarshalBinary(data, variant32)
}
