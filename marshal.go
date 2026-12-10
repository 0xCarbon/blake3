// SPDX-License-Identifier: Apache-2.0 OR MIT

package blake3

import (
	"encoding/binary"
	"errors"
	"hash"
	"math"
	"math/bits"
	"slices"

	"github.com/0xCarbon/blake3/core"
)

const (
	marshalMagic      = "b3h\x01"
	marshalHeaderSize = 56
	marshalNodeSize   = 112
)

var (
	errInvalidMagic = errors.New("blake3: invalid hash state identifier")
	errInvalidState = errors.New("blake3: invalid hash state")
)

// Clone implements hash.Cloner, returning an independent deep copy of h.
func (h *Hasher) Clone() (hash.Cloner, error) {
	cp := *h
	if h.bigBuf != nil {
		buf := new([simdBufSize]byte)
		copy(buf[:h.buflen], h.bigBuf[:h.buflen])
		cp.bigBuf = buf
	}
	return &cp, nil
}

// MarshalBinary implements encoding.BinaryMarshaler.
func (h *Hasher) MarshalBinary() ([]byte, error) {
	return h.AppendBinary(nil)
}

// AppendBinary implements encoding.BinaryAppender.
//
// The binary encoding stores the versioned magic header, mode flags, output
// size, chunk counter, key words, active Merkle stack chaining values
// (popcount(counter) entries), optional boundary node, and buffered input
// bytes. It never retains or mutates b[:len(b)].
func (h *Hasher) AppendBinary(b []byte) ([]byte, error) {
	if h.size < 0 || uint64(h.size) > math.MaxUint32 {
		return nil, errInvalidState
	}
	if h.tree.Flags != 0 && h.tree.Flags != core.FlagKeyedHash && h.tree.Flags != core.FlagDeriveKeyMaterial {
		return nil, errInvalidState
	}
	if h.tree.Flags == 0 && h.tree.Key != core.IV {
		return nil, errInvalidState
	}
	if h.tree.Counter%core.MaxSIMD != 0 || h.tree.Counter >= (1<<54) {
		return nil, errInvalidState
	}
	if h.buflen < 0 || h.buflen >= simdBufSize {
		return nil, errInvalidState
	}
	if h.haveLast {
		if h.buflen != 0 || h.tree.Counter >= (1<<54)-core.MaxSIMD ||
			h.last.CV != h.tree.Key || h.last.Counter != 0 ||
			h.last.BlockLen != core.BlockSize || h.last.Flags != h.tree.Flags|core.FlagParent {
			return nil, errInvalidState
		}
	}

	stackEntries := bits.OnesCount64(h.tree.Counter)
	need := marshalHeaderSize + stackEntries*32 + h.buflen
	if h.haveLast {
		need += marshalNodeSize
	}

	b = slices.Grow(b, need)
	start := len(b)
	b = b[:start+need]
	dst := b[start:]

	copy(dst[0:4], marshalMagic)
	binary.LittleEndian.PutUint32(dst[4:8], h.tree.Flags)
	binary.LittleEndian.PutUint32(dst[8:12], uint32(h.size))
	binary.LittleEndian.PutUint64(dst[12:20], h.tree.Counter)
	core.PutCV(dst[20:52], h.tree.Key)
	binary.LittleEndian.PutUint16(dst[52:54], uint16(h.buflen))
	if h.haveLast {
		dst[54] = 1
	} else {
		dst[54] = 0
	}
	dst[55] = 0

	pos := marshalHeaderSize
	for c := h.tree.Counter; c != 0; c &= c - 1 {
		i := bits.TrailingZeros64(c)
		core.PutCV(dst[pos:pos+32], h.tree.Stack[i])
		pos += 32
	}

	if h.haveLast {
		core.PutCV(dst[pos:pos+32], h.last.CV)
		pos += 32
		for i := range h.last.Block {
			binary.LittleEndian.PutUint32(dst[pos:pos+4], h.last.Block[i])
			pos += 4
		}
		binary.LittleEndian.PutUint64(dst[pos:pos+8], h.last.Counter)
		pos += 8
		binary.LittleEndian.PutUint32(dst[pos:pos+4], h.last.BlockLen)
		pos += 4
		binary.LittleEndian.PutUint32(dst[pos:pos+4], h.last.Flags)
		pos += 4
	}

	if h.buflen > 0 {
		if h.bigBuf != nil {
			copy(dst[pos:], h.bigBuf[:h.buflen])
		} else {
			copy(dst[pos:], h.smallBuf[:h.buflen])
		}
	}
	return b, nil
}

// UnmarshalBinary implements encoding.BinaryUnmarshaler. If data is invalid,
// h is left unmodified.
func (h *Hasher) UnmarshalBinary(data []byte) error {
	if len(data) < len(marshalMagic) || string(data[:4]) != marshalMagic {
		return errInvalidMagic
	}
	if len(data) < marshalHeaderSize {
		return errInvalidState
	}

	flags := binary.LittleEndian.Uint32(data[4:8])
	if flags != 0 && flags != core.FlagKeyedHash && flags != core.FlagDeriveKeyMaterial {
		return errInvalidState
	}
	sizeU32 := binary.LittleEndian.Uint32(data[8:12])
	if uint64(sizeU32) > math.MaxInt {
		return errInvalidState
	}
	counter := binary.LittleEndian.Uint64(data[12:20])
	if counter%core.MaxSIMD != 0 || counter >= (1<<54) {
		return errInvalidState
	}
	key := core.BytesToCV(data[20:52])
	if flags == 0 && key != core.IV {
		return errInvalidState
	}
	buflen := int(binary.LittleEndian.Uint16(data[52:54]))
	haveLastByte := data[54]
	if haveLastByte > 1 || data[55] != 0 {
		return errInvalidState
	}
	haveLast := haveLastByte == 1
	if buflen >= simdBufSize || (haveLast && (buflen != 0 || counter >= (1<<54)-core.MaxSIMD)) {
		return errInvalidState
	}

	stackEntries := bits.OnesCount64(counter)
	expectedLen := marshalHeaderSize + stackEntries*32 + buflen
	if haveLast {
		expectedLen += marshalNodeSize
	}
	if len(data) != expectedLen {
		return errInvalidState
	}

	var stack [54][8]uint32
	pos := marshalHeaderSize
	for c := counter; c != 0; c &= c - 1 {
		i := bits.TrailingZeros64(c)
		stack[i] = core.BytesToCV(data[pos : pos+32])
		pos += 32
	}

	var last core.Node
	if haveLast {
		last.CV = core.BytesToCV(data[pos : pos+32])
		pos += 32
		for i := range last.Block {
			last.Block[i] = binary.LittleEndian.Uint32(data[pos : pos+4])
			pos += 4
		}
		last.Counter = binary.LittleEndian.Uint64(data[pos : pos+8])
		pos += 8
		last.BlockLen = binary.LittleEndian.Uint32(data[pos : pos+4])
		pos += 4
		last.Flags = binary.LittleEndian.Uint32(data[pos : pos+4])
		pos += 4

		if last.CV != key || last.Counter != 0 || last.BlockLen != core.BlockSize || last.Flags != flags|core.FlagParent {
			return errInvalidState
		}
	}

	// All validation succeeded; commit state atomically while preserving
	// runtime configuration (maxThreads) and any existing bigBuf allocation.
	h.tree = core.TreeStack{
		Key:     key,
		Counter: counter,
		Flags:   flags,
		Stack:   stack,
	}
	h.size = int(sizeU32)
	h.buflen = buflen
	h.haveLast = haveLast
	h.last = last
	if buflen > 0 {
		if h.bigBuf != nil {
			copy(h.bigBuf[:buflen], data[pos:])
		} else if buflen <= core.ChunkSize {
			copy(h.smallBuf[:buflen], data[pos:])
		} else {
			h.bigBuf = new([simdBufSize]byte)
			copy(h.bigBuf[:buflen], data[pos:])
		}
	}
	return nil
}
