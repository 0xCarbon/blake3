// SPDX-License-Identifier: Apache-2.0 OR MIT

package blake3

import (
	"github.com/0xCarbon/blake3/core"
	"github.com/0xCarbon/blake3/internal/parallel"
)

func sum256CVInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int) {
	if len(b) <= core.BlockSize {
		core.Sum256BlockCVInto(out, cv, b, flags)
		return
	}
	if len(b) <= core.ChunkSize {
		core.Sum256ChunkCVInto(out, cv, b, flags)
		return
	}
	sum256CVLargeInto(out, cv, b, flags, maxThreads)
}

//go:noinline
func sum256CVLargeInto(out *[32]byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int) {
	n := core.CompressRoot(b, cv, flags, maxThreads)
	*out = core.Sum256Node(&n)
}

func sum512CVInto(out *[64]byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int) {
	if len(b) <= core.BlockSize {
		core.Sum512BlockCVInto(out, cv, b, flags)
		return
	}
	sum512CVLargeInto(out, cv, b, flags, maxThreads)
}

//go:noinline
func sum512CVLargeInto(out *[64]byte, cv *[8]uint32, b []byte, flags uint32, maxThreads int) {
	n := core.CompressRoot(b, cv, flags, maxThreads)
	core.Sum512NodeInto(out, &n)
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
	root := core.CompressRoot(b, cv, flags, maxThreads)
	writeRootOutputLarge(dst, root, parallel.ClampMaxThreads(maxThreads))
}

// sumXOFCVBlock derives len(dst) bytes from a single block (len(b) <= BlockSize)
// without leaking b, allowing stack-buffered callers like DeriveParts to stay
// completely allocation-free.
func sumXOFCVBlock(dst []byte, cv *[8]uint32, b []byte, flags uint32) {
	if len(dst) == 0 {
		return
	}
	if len(dst) == 32 {
		core.Sum256BlockCVInto((*[32]byte)(dst), cv, b, flags)
		return
	}
	if len(dst) < 32 {
		var out [32]byte
		core.Sum256BlockCVInto(&out, cv, b, flags)
		copy(dst, out[:])
		return
	}
	if len(dst) == 64 {
		core.Sum512BlockCVInto((*[64]byte)(dst), cv, b, flags)
		return
	}
	if len(dst) < 64 {
		var out [64]byte
		core.Sum512BlockCVInto(&out, cv, b, flags)
		copy(dst, out[:])
		return
	}
	root := core.CompressChunk(b, cv, 0, flags)
	root.Flags |= core.FlagRoot
	writeRootOutputLarge(dst, root, 0)
}

// sumXOFCVChunk derives len(dst) bytes from a single chunk (len(b) <= ChunkSize)
// without leaking b.
func sumXOFCVChunk(dst []byte, cv *[8]uint32, b []byte, flags uint32) {
	if len(dst) == 0 {
		return
	}
	if len(dst) == 32 {
		core.Sum256ChunkCVInto((*[32]byte)(dst), cv, b, flags)
		return
	}
	if len(dst) < 32 {
		var out [32]byte
		core.Sum256ChunkCVInto(&out, cv, b, flags)
		copy(dst, out[:])
		return
	}
	root := core.CompressChunk(b, cv, 0, flags)
	root.Flags |= core.FlagRoot
	writeRootOutput(dst, root, 0)
}

func deriveContextCV(ctx string) [8]uint32 {
	if len(ctx) <= core.BlockSize {
		var buf [core.BlockSize]byte
		copy(buf[:], ctx)
		return core.CompressCVBlock(&core.IV, buf[:len(ctx)], core.FlagChunkStart|core.FlagChunkEnd|core.FlagRoot|core.FlagDeriveKeyContext)
	}
	return deriveContextCVLarge(ctx)
}

//go:noinline
func deriveContextCVLarge(ctx string) [8]uint32 {
	ts := core.TreeStack{Key: core.IV, Flags: core.FlagDeriveKeyContext}
	var chunk [core.ChunkSize]byte
	for len(ctx) > core.ChunkSize {
		copy(chunk[:], ctx[:core.ChunkSize])
		cv := core.ChainingValue(core.CompressChunk(chunk[:], &ts.Key, ts.Counter, ts.Flags))
		ts.PushSubtree(cv, 0)
		ctx = ctx[core.ChunkSize:]
	}
	n := copy(chunk[:], ctx)
	return core.ChainingValue(ts.Finalize(core.CompressChunk(chunk[:n], &ts.Key, ts.Counter, ts.Flags)))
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
// It performs zero heap allocations below the parallel threshold (under 128 KiB
// on amd64; under 64 KiB on arm64).
func (d KeyDeriver) Derive(dst, keyMaterial []byte) {
	sumXOFCV(dst, &d.cv, keyMaterial, core.FlagDeriveKeyMaterial, 0)
}

// Derive32 derives a 32-byte subkey from keyMaterial under d's context,
// producing output identical to [DeriveKey](out[:], ctx, keyMaterial).
// It performs zero heap allocations below the parallel threshold (under 128 KiB
// on amd64; under 64 KiB on arm64).
func (d KeyDeriver) Derive32(keyMaterial []byte) (out [32]byte) {
	sum256CVInto(&out, &d.cv, keyMaterial, core.FlagDeriveKeyMaterial, 0)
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
		sumXOFCVBlock(dst, &d.cv, nil, core.FlagDeriveKeyMaterial)
		return
	}
	if len(parts) == 1 && len(parts[0]) <= core.BlockSize {
		sumXOFCVBlock(dst, &d.cv, parts[0], core.FlagDeriveKeyMaterial)
		return
	}
	total := 0
	for _, p := range parts {
		if len(p) > core.ChunkSize-total {
			d.derivePartsLarge(dst, parts)
			return
		}
		total += len(p)
	}
	if total <= core.BlockSize {
		var buf [core.BlockSize]byte
		off := 0
		for _, p := range parts {
			off += copy(buf[off:], p)
		}
		sumXOFCVBlock(dst, &d.cv, buf[:off], core.FlagDeriveKeyMaterial)
		return
	}
	d.derivePartsChunk(dst, parts)
}

//go:noinline
func (d KeyDeriver) derivePartsChunk(dst []byte, parts [][]byte) {
	var buf [core.ChunkSize]byte
	off := 0
	for _, p := range parts {
		off += copy(buf[off:], p)
	}
	sumXOFCVChunk(dst, &d.cv, buf[:off], core.FlagDeriveKeyMaterial)
}

//go:noinline
func (d KeyDeriver) derivePartsLarge(dst []byte, parts [][]byte) {
	const bufHeight = 4 // log2(core.MaxSIMD)
	ts := core.TreeStack{Key: d.cv, Flags: core.FlagDeriveKeyMaterial}
	var buf [simdBufSize]byte
	buflen := 0
	haveLast := false
	var last core.Node

	for _, p := range parts {
		if len(p) == 0 {
			continue
		}
		if haveLast {
			ts.PushSubtree(core.ChainingValue(last), bufHeight)
			haveLast = false
		}
		if buflen > 0 {
			n := copy(buf[buflen:], p)
			buflen += n
			p = p[n:]
			if buflen < simdBufSize {
				continue
			}
			node := core.CompressSlice(buf[:], &ts.Key, ts.Counter, ts.Flags)
			buflen = 0
			if len(p) == 0 {
				last, haveLast = node, true
				continue
			}
			ts.PushSubtree(core.ChainingValue(node), bufHeight)
		}
		for len(p) >= simdBufSize {
			if len(p) == simdBufSize {
				last = core.CompressSlice(p, &ts.Key, ts.Counter, ts.Flags)
				haveLast = true
				p = nil
				break
			}
			cv := core.ChainingValue(core.CompressSlice(p[:simdBufSize], &ts.Key, ts.Counter, ts.Flags))
			ts.PushSubtree(cv, bufHeight)
			p = p[simdBufSize:]
		}
		if len(p) > 0 {
			buflen = copy(buf[:], p)
		}
	}

	var root core.Node
	if haveLast {
		root = ts.Finalize(last)
	} else {
		root = ts.Finalize(core.CompressSlice(buf[:buflen], &ts.Key, ts.Counter, ts.Flags))
	}
	writeRootOutput(dst, root, 0)
}

// NewHasher returns a streaming [*Hasher] pre-initialized in BLAKE3
// derive-key mode for d's context and the requested output size.
// The returned Hasher supports [Hasher.Clone], [Hasher.MarshalBinary],
// [Hasher.AppendBinary], [Hasher.UnmarshalBinary], and [Hasher.XOF].
func (d KeyDeriver) NewHasher(size int) *Hasher {
	return newHasher(d.cv, core.FlagDeriveKeyMaterial, size)
}
