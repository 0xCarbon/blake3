// SPDX-License-Identifier: Apache-2.0 OR MIT

package lthash

import (
	"crypto/subtle"
	"errors"
	"slices"
	"sync"

	"github.com/0xCarbon/blake3"
	"github.com/0xCarbon/blake3/core"
	"github.com/0xCarbon/blake3/internal/parallel"
)

const (
	stateSize   = 2048
	headerSize  = 8
	encodedSize = headerSize + stateSize // 2056 bytes
	wireMagic   = "b3lt\x01"
	variant16   = 16
	variant32   = 32

	simdBufSize = core.MaxSIMD * core.ChunkSize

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
	itemDeriver   blake3.KeyDeriver
	itemFlags     uint32
	checksumFlags uint32
	maxThreads    int32
	variant       uint8
}

func newCoreContext(context string, variant uint8, checksumPrefix string) ltCore {
	return ltCore{
		itemCV:        deriveContextCVParts("", context),
		checksumCV:    deriveContextCVParts(checksumPrefix, context),
		itemDeriver:   blake3.NewKeyDeriver(context),
		itemFlags:     core.FlagDeriveKeyMaterial,
		checksumFlags: core.FlagDeriveKeyMaterial,
		variant:       variant,
	}
}

func newCoreKeyed(key *[32]byte, variant uint8, domainCV *[8]uint32) ltCore {
	if key == nil {
		panic("lthash: nil key")
	}
	checksumCV := core.CompressCVBlock(
		domainCV,
		key[:],
		core.FlagChunkStart|core.FlagChunkEnd|core.FlagRoot|core.FlagDeriveKeyMaterial,
	)
	return ltCore{
		itemCV:        core.BytesToCV(key[:]),
		checksumCV:    checksumCV,
		itemFlags:     core.FlagKeyedHash,
		checksumFlags: core.FlagKeyedHash,
		variant:       variant,
	}
}

func (c *ltCore) initialized(expectedVariant uint8) bool {
	return c.variant == expectedVariant &&
		(c.itemFlags == core.FlagDeriveKeyMaterial || c.itemFlags == core.FlagKeyedHash)
}

func (c *ltCore) newItemHasher(expectedVariant uint8) *blake3.Hasher {
	if !c.initialized(expectedVariant) {
		panic(errUninitialized)
	}
	var ih *blake3.Hasher
	if c.itemFlags == core.FlagDeriveKeyMaterial {
		ih = c.itemDeriver.NewHasher(32)
	} else {
		var key [32]byte
		core.PutCV(key[:], c.itemCV)
		ih = blake3.New(32, key[:])
	}
	if c.maxThreads != 0 {
		ih.SetMaxThreads(int(c.maxThreads))
	}
	return ih
}

func (c *ltCore) expandItem(out *[stateSize]byte, item []byte) {
	root := core.CompressRoot(item, &c.itemCV, c.itemFlags, int(c.maxThreads))
	core.CompressBlocksRun(out[:], &root)
}

func (c *ltCore) accItem(dst *[stateSize]byte, item []byte, op core.XOFAccOp, weight uint32, maxThreads int) {
	root := core.CompressRoot(item, &c.itemCV, c.itemFlags, maxThreads)
	core.CompressBlocksAcc(dst[:], &root, op, weight)
}

func (c *ltCore) accString(dst *[stateSize]byte, s string, op core.XOFAccOp) {
	root := compressRootString(s, &c.itemCV, c.itemFlags)
	core.CompressBlocksAcc(dst[:], &root, op, 1)
}

func expandHash(out *[stateSize]byte, ih *blake3.Hasher) {
	var xof blake3.OutputReader
	ih.InitXOF(&xof)
	_, _ = xof.Read(out[:])
}

func (c *ltCore) checksum() [32]byte {
	root := core.CompressRoot(c.state[:], &c.checksumCV, c.checksumFlags, 0)
	return core.Sum256Node(&root)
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
	if total <= core.BlockSize {
		var buf [core.BlockSize]byte
		n := copy(buf[:], prefix)
		copy(buf[n:], ctx)
		return core.CompressCVBlock(
			&core.IV,
			buf[:total],
			core.FlagChunkStart|core.FlagChunkEnd|core.FlagRoot|core.FlagDeriveKeyContext,
		)
	}
	ts := core.TreeStack{Key: core.IV, Flags: core.FlagDeriveKeyContext}
	var chunk [core.ChunkSize]byte
	fill := 0
	rem := total
	feed := func(s string) {
		for len(s) > 0 {
			n := copy(chunk[fill:], s)
			fill += n
			s = s[n:]
			rem -= n
			if fill == core.ChunkSize && rem > 0 {
				cv := core.ChainingValue(core.CompressChunk(chunk[:], &ts.Key, ts.Counter, ts.Flags))
				ts.PushSubtree(cv, 0)
				fill = 0
			}
		}
	}
	feed(prefix)
	feed(ctx)
	return core.ChainingValue(ts.Finalize(core.CompressChunk(chunk[:fill], &ts.Key, ts.Counter, ts.Flags)))
}

func compressRootString(s string, key *[8]uint32, flags uint32) core.Node {
	if len(s) <= core.BlockSize {
		var buf [core.BlockSize]byte
		copy(buf[:], s)
		return core.Node{
			CV:       *key,
			Block:    core.PadBlock(buf[:]),
			BlockLen: uint32(len(s)),
			Flags:    core.FlagChunkStart | core.FlagChunkEnd | core.FlagRoot | flags,
		}
	}
	if len(s) <= core.ChunkSize {
		var buf [core.ChunkSize]byte
		n := copy(buf[:], s)
		node := core.CompressChunk(buf[:n], key, 0, flags)
		node.Flags |= core.FlagRoot
		return node
	}
	return compressRootStringLarge(s, key, flags)
}

//go:noinline
func compressRootStringLarge(s string, key *[8]uint32, flags uint32) core.Node {
	var buf [simdBufSize]byte
	if len(s) <= simdBufSize {
		n := copy(buf[:], s)
		node := core.CompressSlice(buf[:n], key, 0, flags)
		node.Flags |= core.FlagRoot
		return node
	}
	ts := core.TreeStack{Key: *key, Flags: flags}
	for len(s) > simdBufSize {
		copy(buf[:], s[:simdBufSize])
		cv := core.ChainingValue(core.CompressSlice(buf[:], &ts.Key, ts.Counter, ts.Flags))
		ts.PushSubtree(cv, 4)
		s = s[simdBufSize:]
	}
	n := copy(buf[:], s)
	return ts.Finalize(core.CompressSlice(buf[:n], &ts.Key, ts.Counter, ts.Flags))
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

// NewItemHasher returns a streaming [*blake3.Hasher] pre-configured with h's
// item domain (derive-key context or 32-byte secret key). Writing an item to
// the returned hasher and passing it to [Hash16.AddHash], [Hash16.RemoveHash],
// or [Hash16.AddHashWeighted] produces output bit-identical to [Hash16.Add],
// [Hash16.Remove], or [Hash16.AddWeighted]. It panics if h is uninitialized.
func (h *Hash16) NewItemHasher() *blake3.Hasher {
	return h.core.newItemHasher(variant16)
}

// SetMaxThreads caps the number of worker goroutines used by h for parallel
// operations ([Hash16.AddBatch], [Hash16.RemoveBatch],
// [Hash16.AddWeightedBatch], and multi-chunk single items). Values <= 0 restore
// the default (runtime.GOMAXPROCS(0)); 1 forces strictly serial execution with
// zero goroutine fan-out.
func (h *Hash16) SetMaxThreads(n int) {
	h.core.maxThreads = parallel.ClampMaxThreads(n)
}

// Add inserts item into the multiset.
func (h *Hash16) Add(item []byte) {
	h.core.accItem(&h.core.state, item, core.XOFAccAdd16, 1, int(h.core.maxThreads))
}

// AddString inserts s into the multiset without copying s to a heap byte slice.
func (h *Hash16) AddString(s string) {
	h.core.accString(&h.core.state, s, core.XOFAccAdd16)
}

// AddHash inserts the item represented by the streaming BLAKE3 hasher ih into
// the multiset without mutating ih. It panics if ih is nil.
func (h *Hash16) AddHash(ih *blake3.Hasher) {
	if ih == nil {
		panic("lthash: nil item hasher")
	}
	buf := xofBufPool.Get().(*[stateSize]byte)
	expandHash(buf, ih)
	add16(&h.core.state, buf)
	xofBufPool.Put(buf)
}

// Remove deletes one occurrence of item from the multiset.
func (h *Hash16) Remove(item []byte) {
	h.core.accItem(&h.core.state, item, core.XOFAccSub16, 1, int(h.core.maxThreads))
}

// RemoveString deletes one occurrence of s from the multiset without copying s
// to a heap byte slice.
func (h *Hash16) RemoveString(s string) {
	h.core.accString(&h.core.state, s, core.XOFAccSub16)
}

// RemoveHash deletes one occurrence of the item represented by ih from the
// multiset without mutating ih. It panics if ih is nil.
func (h *Hash16) RemoveHash(ih *blake3.Hasher) {
	if ih == nil {
		panic("lthash: nil item hasher")
	}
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
		h.core.accItem(&h.core.state, item, core.XOFAccAdd16, 1, int(h.core.maxThreads))
		return
	case 0xffff:
		h.core.accItem(&h.core.state, item, core.XOFAccSub16, 1, int(h.core.maxThreads))
		return
	}
	h.core.accItem(&h.core.state, item, core.XOFAccMulAdd16, uint32(w), int(h.core.maxThreads))
}

// AddHashWeighted adds the item represented by ih with signed multiplicity
// weight in O(1) time without mutating ih. It panics if ih is nil.
func (h *Hash16) AddHashWeighted(ih *blake3.Hasher, weight int64) {
	if ih == nil {
		panic("lthash: nil item hasher")
	}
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

// AddBatch inserts all elements of items into the multiset, producing output
// bit-identical to calling [Hash16.Add] for each element in any order. Large
// batches fan out across worker goroutines up to h's max-threads limit; small
// batches run serially with zero allocations.
func (h *Hash16) AddBatch(items [][]byte) {
	h.core.applyBatch(items, batchAdd16)
}

// RemoveBatch deletes one occurrence of each element of items from the
// multiset, producing output bit-identical to calling [Hash16.Remove] for each
// element in any order. Large batches fan out across worker goroutines up to
// h's max-threads limit; small batches run serially with zero allocations.
func (h *Hash16) RemoveBatch(items [][]byte) {
	h.core.applyBatch(items, batchSub16)
}

// AddWeightedBatch adds each weighted item in items to the multiset, producing
// output bit-identical to calling [Hash16.AddWeighted] for each element in any
// order. Large batches fan out across worker goroutines up to h's max-threads
// limit; small batches run serially with zero allocations.
func (h *Hash16) AddWeightedBatch(items []WeightedItem) {
	h.core.applyWeightedBatch(items, batchWeighted16)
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

// NewItemHasher returns a streaming [*blake3.Hasher] pre-configured with h's
// item domain (derive-key context or 32-byte secret key). Writing an item to
// the returned hasher and passing it to [Hash32.AddHash], [Hash32.RemoveHash],
// or [Hash32.AddHashWeighted] produces output bit-identical to [Hash32.Add],
// [Hash32.Remove], or [Hash32.AddWeighted]. It panics if h is uninitialized.
func (h *Hash32) NewItemHasher() *blake3.Hasher {
	return h.core.newItemHasher(variant32)
}

// SetMaxThreads caps the number of worker goroutines used by h for parallel
// operations ([Hash32.AddBatch], [Hash32.RemoveBatch],
// [Hash32.AddWeightedBatch], and multi-chunk single items). Values <= 0 restore
// the default (runtime.GOMAXPROCS(0)); 1 forces strictly serial execution with
// zero goroutine fan-out.
func (h *Hash32) SetMaxThreads(n int) {
	h.core.maxThreads = parallel.ClampMaxThreads(n)
}

// Add inserts item into the multiset.
func (h *Hash32) Add(item []byte) {
	h.core.accItem(&h.core.state, item, core.XOFAccAdd32, 1, int(h.core.maxThreads))
}

// AddString inserts s into the multiset without copying s to a heap byte slice.
func (h *Hash32) AddString(s string) {
	h.core.accString(&h.core.state, s, core.XOFAccAdd32)
}

// AddHash inserts the item represented by the streaming BLAKE3 hasher ih into
// the multiset without mutating ih. It panics if ih is nil.
func (h *Hash32) AddHash(ih *blake3.Hasher) {
	if ih == nil {
		panic("lthash: nil item hasher")
	}
	buf := xofBufPool.Get().(*[stateSize]byte)
	expandHash(buf, ih)
	add32(&h.core.state, buf)
	xofBufPool.Put(buf)
}

// Remove deletes one occurrence of item from the multiset.
func (h *Hash32) Remove(item []byte) {
	h.core.accItem(&h.core.state, item, core.XOFAccSub32, 1, int(h.core.maxThreads))
}

// RemoveString deletes one occurrence of s from the multiset without copying s
// to a heap byte slice.
func (h *Hash32) RemoveString(s string) {
	h.core.accString(&h.core.state, s, core.XOFAccSub32)
}

// RemoveHash deletes one occurrence of the item represented by ih from the
// multiset without mutating ih. It panics if ih is nil.
func (h *Hash32) RemoveHash(ih *blake3.Hasher) {
	if ih == nil {
		panic("lthash: nil item hasher")
	}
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
		h.core.accItem(&h.core.state, item, core.XOFAccAdd32, 1, int(h.core.maxThreads))
		return
	case 0xffffffff:
		h.core.accItem(&h.core.state, item, core.XOFAccSub32, 1, int(h.core.maxThreads))
		return
	}
	h.core.accItem(&h.core.state, item, core.XOFAccMulAdd32, w, int(h.core.maxThreads))
}

// AddHashWeighted adds the item represented by ih with signed multiplicity
// weight in O(1) time without mutating ih. It panics if ih is nil.
func (h *Hash32) AddHashWeighted(ih *blake3.Hasher, weight int64) {
	if ih == nil {
		panic("lthash: nil item hasher")
	}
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

// AddBatch inserts all elements of items into the multiset, producing output
// bit-identical to calling [Hash32.Add] for each element in any order. Large
// batches fan out across worker goroutines up to h's max-threads limit; small
// batches run serially with zero allocations.
func (h *Hash32) AddBatch(items [][]byte) {
	h.core.applyBatch(items, batchAdd32)
}

// RemoveBatch deletes one occurrence of each element of items from the
// multiset, producing output bit-identical to calling [Hash32.Remove] for each
// element in any order. Large batches fan out across worker goroutines up to
// h's max-threads limit; small batches run serially with zero allocations.
func (h *Hash32) RemoveBatch(items [][]byte) {
	h.core.applyBatch(items, batchSub32)
}

// AddWeightedBatch adds each weighted item in items to the multiset, producing
// output bit-identical to calling [Hash32.AddWeighted] for each element in any
// order. Large batches fan out across worker goroutines up to h's max-threads
// limit; small batches run serially with zero allocations.
func (h *Hash32) AddWeightedBatch(items []WeightedItem) {
	h.core.applyWeightedBatch(items, batchWeighted32)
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
