// SPDX-License-Identifier: Apache-2.0 OR MIT

package blake3

import "github.com/0xCarbon/blake3/guts"

func sum256CVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int) {
	if len(b) <= guts.BlockSize {
		guts.Sum256BlockCVInto(out, cv, b, flags)
		return
	}
	if len(b) <= guts.ChunkSize {
		guts.Sum256ChunkCVInto(out, cv, b, flags)
		return
	}
	sum256CVLargeInto(out, cv, b, flags, maxThreads)
}

//go:noinline
func sum256CVLargeInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int) {
	n := guts.CompressRoot(b, cv, flags, maxThreads)
	*out = guts.Sum256Node(&n)
}

func sum512CVInto(out *[64]byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int) {
	if len(b) <= guts.BlockSize {
		guts.Sum512BlockCVInto(out, cv, b, flags)
		return
	}
	sum512CVLargeInto(out, cv, b, flags, maxThreads)
}

//go:noinline
func sum512CVLargeInto(out *[64]byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int) {
	n := guts.CompressRoot(b, cv, flags, maxThreads)
	guts.Sum512NodeInto(out, &n)
}

func sumXOFCV(dst []byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int) {
	if len(dst) == 0 {
		return
	}
	if len(dst) == 32 {
		sum256CVInto((*[32]byte)(dst), cv, b, flags, maxThreads)
		return
	}
	if len(dst) < 32 {
		var out [32]byte
		sum256CVInto(&out, cv, b, flags, maxThreads)
		copy(dst, out[:])
		return
	}
	if len(dst) == 64 {
		sum512CVInto((*[64]byte)(dst), cv, b, flags, maxThreads)
		return
	}
	if len(dst) < 64 {
		var out [64]byte
		sum512CVInto(&out, cv, b, flags, maxThreads)
		copy(dst, out[:])
		return
	}
	sumXOFCVLarge(dst, cv, b, flags, maxThreads)
}

//go:noinline
func sumXOFCVLarge(dst []byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int) {
	root := guts.CompressRoot(b, cv, flags, maxThreads)
	writeRootOutputLarge(dst, root, clampMaxThreads(maxThreads))
}

// sumXOFCVBlock derives len(dst) bytes from a single block (len(b) <= BlockSize)
// without leaking b, allowing stack-buffered callers like DeriveParts to stay
// completely allocation-free.
func sumXOFCVBlock(dst []byte, cv *[8]uint32, b []byte, flags uint32) {
	if len(dst) == 0 {
		return
	}
	if len(dst) == 32 {
		guts.Sum256BlockCVInto((*[32]byte)(dst), cv, b, flags)
		return
	}
	if len(dst) < 32 {
		var out [32]byte
		guts.Sum256BlockCVInto(&out, cv, b, flags)
		copy(dst, out[:])
		return
	}
	if len(dst) == 64 {
		guts.Sum512BlockCVInto((*[64]byte)(dst), cv, b, flags)
		return
	}
	if len(dst) < 64 {
		var out [64]byte
		guts.Sum512BlockCVInto(&out, cv, b, flags)
		copy(dst, out[:])
		return
	}
	root := guts.CompressChunk(b, cv, 0, flags)
	root.Flags |= guts.FlagRoot
	writeRootOutputLarge(dst, root, 0)
}

// sumXOFCVChunk derives len(dst) bytes from a single chunk (len(b) <= ChunkSize)
// without leaking b.
func sumXOFCVChunk(dst []byte, cv *[8]uint32, b []byte, flags uint32) {
	if len(dst) == 0 {
		return
	}
	if len(dst) == 32 {
		guts.Sum256ChunkCVInto((*[32]byte)(dst), cv, b, flags)
		return
	}
	if len(dst) < 32 {
		var out [32]byte
		guts.Sum256ChunkCVInto(&out, cv, b, flags)
		copy(dst, out[:])
		return
	}
	root := guts.CompressChunk(b, cv, 0, flags)
	root.Flags |= guts.FlagRoot
	writeRootOutput(dst, root, 0)
}

func deriveContextCV(ctx string) [8]uint32 {
	if len(ctx) <= guts.BlockSize {
		var buf [guts.BlockSize]byte
		copy(buf[:], ctx)
		return guts.CompressCVBlock(&guts.IV, buf[:len(ctx)], guts.FlagChunkStart|guts.FlagChunkEnd|guts.FlagRoot|guts.FlagDeriveKeyContext)
	}
	return deriveContextCVLarge(ctx)
}

//go:noinline
func deriveContextCVLarge(ctx string) [8]uint32 {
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

// KeyDeriver derives subkeys for a fixed BLAKE3 key-derivation context string
// without recomputing the context chaining value on each call.
//
// KeyDeriver is an immutable value type and is safe for concurrent use by
// multiple goroutines without synchronization.
type KeyDeriver struct {
	cv [8]uint32
}

// NewKeyDeriver returns a reusable KeyDeriver pre-initialized with the BLAKE3
// context chaining value derived from ctx. As with [DeriveKey], ctx should be
// hardcoded, globally unique, and application-specific.
func NewKeyDeriver(ctx string) KeyDeriver {
	return KeyDeriver{cv: deriveContextCV(ctx)}
}

// Derive derives len(dst) subkey bytes from keyMaterial under d's context,
// producing output identical to [DeriveKey](dst, ctx, keyMaterial).
// It performs zero heap allocations for inputs under 128 KiB.
func (d KeyDeriver) Derive(dst, keyMaterial []byte) {
	sumXOFCV(dst, &d.cv, keyMaterial, guts.FlagDeriveKeyMaterial, 0)
}

// Derive32 derives a 32-byte subkey from keyMaterial under d's context,
// producing output identical to [DeriveKey](out[:], ctx, keyMaterial).
// It performs zero heap allocations for inputs under 128 KiB.
func (d KeyDeriver) Derive32(keyMaterial []byte) (out [32]byte) {
	sum256CVInto(&out, &d.cv, keyMaterial, guts.FlagDeriveKeyMaterial, 0)
	return out
}

// DeriveParts derives len(dst) subkey bytes from the raw byte concatenation of
// parts under d's context, producing output identical to
// [DeriveKey](dst, ctx, bytes.Join(parts, nil)) without allocating a
// concatenated buffer. Callers requiring unambiguous separation between
// variable-length fields should include explicit delimiters or length prefixes.
// It performs zero heap allocations for any input length when len(dst) <= 64 KiB
// and does not cause caller part slices to escape to the heap.
func (d KeyDeriver) DeriveParts(dst []byte, parts ...[]byte) {
	if len(dst) == 0 {
		return
	}
	if len(parts) == 0 {
		sumXOFCVBlock(dst, &d.cv, nil, guts.FlagDeriveKeyMaterial)
		return
	}
	if len(parts) == 1 && len(parts[0]) <= guts.BlockSize {
		sumXOFCVBlock(dst, &d.cv, parts[0], guts.FlagDeriveKeyMaterial)
		return
	}
	total := 0
	for _, p := range parts {
		if len(p) > guts.ChunkSize-total {
			d.derivePartsLarge(dst, parts)
			return
		}
		total += len(p)
	}
	if total <= guts.BlockSize {
		var buf [guts.BlockSize]byte
		off := 0
		for _, p := range parts {
			off += copy(buf[off:], p)
		}
		sumXOFCVBlock(dst, &d.cv, buf[:off], guts.FlagDeriveKeyMaterial)
		return
	}
	d.derivePartsChunk(dst, parts)
}

//go:noinline
func (d KeyDeriver) derivePartsChunk(dst []byte, parts [][]byte) {
	var buf [guts.ChunkSize]byte
	off := 0
	for _, p := range parts {
		off += copy(buf[off:], p)
	}
	sumXOFCVChunk(dst, &d.cv, buf[:off], guts.FlagDeriveKeyMaterial)
}

//go:noinline
func (d KeyDeriver) derivePartsLarge(dst []byte, parts [][]byte) {
	const bufHeight = 4 // log2(guts.MaxSIMD)
	ts := guts.TreeStack{Key: d.cv, Flags: guts.FlagDeriveKeyMaterial}
	var buf [simdBufSize]byte
	buflen := 0
	haveLast := false
	var last guts.Node

	for _, p := range parts {
		if len(p) == 0 {
			continue
		}
		if haveLast {
			ts.PushSubtree(guts.ChainingValue(last), bufHeight)
			haveLast = false
		}
		if buflen > 0 {
			n := copy(buf[buflen:], p)
			buflen += n
			p = p[n:]
			if buflen < simdBufSize {
				continue
			}
			node := guts.CompressBuffer(&buf, simdBufSize, &ts.Key, ts.Counter, ts.Flags)
			buflen = 0
			if len(p) == 0 {
				last, haveLast = node, true
				continue
			}
			ts.PushSubtree(guts.ChainingValue(node), bufHeight)
		}
		for len(p) >= simdBufSize {
			if len(p) == simdBufSize {
				last = guts.CompressBuffer((*[simdBufSize]byte)(p), simdBufSize, &ts.Key, ts.Counter, ts.Flags)
				haveLast = true
				p = nil
				break
			}
			cv := guts.ChainingValue(guts.CompressBuffer((*[simdBufSize]byte)(p), simdBufSize, &ts.Key, ts.Counter, ts.Flags))
			ts.PushSubtree(cv, bufHeight)
			p = p[simdBufSize:]
		}
		if len(p) > 0 {
			buflen = copy(buf[:], p)
		}
	}

	var root guts.Node
	if haveLast {
		root = ts.Finalize(last)
	} else {
		root = ts.Finalize(guts.CompressSlice(buf[:buflen], &ts.Key, ts.Counter, ts.Flags))
	}
	writeRootOutput(dst, root, 0)
}

// NewHasher returns a streaming [*Hasher] pre-initialized in BLAKE3
// derive-key mode for d's context and the requested output size.
// The returned Hasher supports [Hasher.Clone], [Hasher.MarshalBinary],
// [Hasher.AppendBinary], [Hasher.UnmarshalBinary], and [Hasher.XOF].
func (d KeyDeriver) NewHasher(size int) *Hasher {
	return newHasher(d.cv, guts.FlagDeriveKeyMaterial, size)
}
