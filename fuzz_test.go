// SPDX-License-Identifier: Apache-2.0 OR MIT

package blake3_test

import (
	"bytes"
	"encoding/binary"
	"io"
	"testing"

	"github.com/0xCarbon/blake3"
	"github.com/0xCarbon/blake3/core"
)

func FuzzSumAndStreaming(f *testing.F) {
	f.Add([]byte{}, uint16(0), uint16(0), false)
	f.Add([]byte("a"), uint16(1), uint16(0), false)
	f.Add(bytes.Repeat([]byte{0x5a}, 64), uint16(31), uint16(17), true)
	f.Add(bytes.Repeat([]byte{0xa5}, 1024), uint16(500), uint16(600), false)
	f.Add(bytes.Repeat([]byte{0x3c}, 1025), uint16(1024), uint16(1), true)
	f.Add(bytes.Repeat([]byte{0x7e}, 16384), uint16(500), uint16(15884), false)
	f.Add(bytes.Repeat([]byte{0x91}, 16385), uint16(16384), uint16(1), false)
	f.Add(bytes.Repeat([]byte{0x2b}, 32768+77), uint16(16384), uint16(16384), true)

	f.Fuzz(func(t *testing.T, data []byte, split1, split2 uint16, keyed bool) {
		// Cap length so each fuzz iteration stays fast while covering multi-buffer trees.
		if len(data) > 40*1024 {
			data = data[:40*1024]
		}

		var key [32]byte
		var keySlice []byte
		keyWords := core.IV
		var flags uint32
		if keyed {
			for i := range key {
				key[i] = byte(i*7 + int(split1))
			}
			keySlice = key[:]
			keyWords = core.BytesToCV(key[:])
			flags = core.FlagKeyedHash
		}

		ref := referenceRoot(data, keyWords, flags)
		want256 := core.Sum256Node(&ref)
		want512 := core.Sum512Node(&ref)

		if !keyed {
			if got := blake3.Sum256(data); got != want256 {
				t.Fatalf("Sum256(len=%d) mismatch", len(data))
			}
			var gotInto [32]byte
			blake3.Sum256Into(&gotInto, data)
			if gotInto != want256 {
				t.Fatalf("Sum256Into(len=%d) mismatch", len(data))
			}
			if got := blake3.Sum256String(string(data)); got != want256 {
				t.Fatalf("Sum256String(len=%d) mismatch", len(data))
			}
			if got := blake3.Sum256Threads(data, 1); got != want256 {
				t.Fatalf("Sum256Threads(len=%d, 1) mismatch", len(data))
			}
			if got := blake3.Sum512(data); got != want512 {
				t.Fatalf("Sum512(len=%d) mismatch", len(data))
			}
		} else {
			if got := blake3.KeyedSum256(&key, data); got != want256 {
				t.Fatalf("KeyedSum256(len=%d) mismatch", len(data))
			}
			if got := blake3.KeyedSum512(&key, data); got != want512 {
				t.Fatalf("KeyedSum512(len=%d) mismatch", len(data))
			}
		}

		// Compute split points inside [0, len(data)].
		p1 := 0
		p2 := len(data)
		if len(data) > 0 {
			p1 = int(split1) % (len(data) + 1)
			p2 = p1 + int(split2)%(len(data)-p1+1)
		}

		// Streaming Write + WriteString + Clone + Marshal/Unmarshal round-trip.
		h := blake3.New(64, keySlice)
		_, _ = h.Write(data[:p1])

		cl, err := h.Clone()
		if err != nil {
			t.Fatalf("Clone: %v", err)
		}
		state, err := h.MarshalBinary()
		if err != nil {
			t.Fatalf("MarshalBinary: %v", err)
		}
		var restored blake3.Hasher
		if err := restored.UnmarshalBinary(state); err != nil {
			t.Fatalf("UnmarshalBinary: %v", err)
		}

		_, _ = h.WriteString(string(data[p1:p2]))
		_, _ = h.Write(data[p2:])
		_, _ = cl.Write(data[p1:])
		_, _ = restored.ReadFrom(bytes.NewReader(data[p1:]))

		if !bytes.Equal(h.Sum(nil), want512[:]) {
			t.Fatalf("streamed Sum512 mismatch (len=%d p1=%d p2=%d keyed=%v)", len(data), p1, p2, keyed)
		}
		if !bytes.Equal(cl.Sum(nil), want512[:]) {
			t.Fatalf("cloned Sum512 mismatch (len=%d p1=%d keyed=%v)", len(data), p1, keyed)
		}
		if !bytes.Equal(restored.Sum(nil), want512[:]) {
			t.Fatalf("unmarshaled+ReadFrom Sum512 mismatch (len=%d p1=%d keyed=%v)", len(data), p1, keyed)
		}

		// Stack InitXOF vs heap XOF at arbitrary seek offset.
		seekOff := int64(split2 % 2048)
		var stackXOF blake3.OutputReader
		h.InitXOF(&stackXOF)
		heapXOF := h.XOF()
		if _, err := stackXOF.Seek(seekOff, io.SeekStart); err != nil {
			t.Fatalf("stackXOF.Seek: %v", err)
		}
		if _, err := heapXOF.Seek(seekOff, io.SeekStart); err != nil {
			t.Fatalf("heapXOF.Seek: %v", err)
		}
		var a, b [97]byte
		_, _ = io.ReadFull(&stackXOF, a[:])
		_, _ = io.ReadFull(heapXOF, b[:])
		if a != b {
			t.Fatalf("InitXOF vs XOF mismatch at offset %d", seekOff)
		}

		// Verify KeyDeriver parity across Derive, Derive32, DeriveParts, NewHasher, Clone, and MarshalBinary.
		const dkCtx = "fuzz derive key context v1"
		kd := blake3.NewKeyDeriver(dkCtx)
		var wantDK32 [32]byte
		blake3.DeriveKey(wantDK32[:], dkCtx, data)
		if gotDK32 := kd.Derive32(data); gotDK32 != wantDK32 {
			t.Fatalf("KeyDeriver.Derive32(len=%d) mismatch", len(data))
		}
		var wantDK96 [96]byte
		var gotDK96 [96]byte
		var gotParts96 [96]byte
		blake3.DeriveKey(wantDK96[:], dkCtx, data)
		kd.Derive(gotDK96[:], data)
		kd.DeriveParts(gotParts96[:], data[:p1], data[p1:p2], data[p2:])
		if gotDK96 != wantDK96 || gotParts96 != wantDK96 {
			t.Fatalf("KeyDeriver.Derive/DeriveParts(len=%d) mismatch", len(data))
		}
		dh := kd.NewHasher(96)
		_, _ = dh.Write(data[:p1])
		dState, err := dh.MarshalBinary()
		if err != nil {
			t.Fatalf("KeyDeriver.NewHasher.MarshalBinary: %v", err)
		}
		var dRestored blake3.Hasher
		if err := dRestored.UnmarshalBinary(dState); err != nil {
			t.Fatalf("KeyDeriver.NewHasher.UnmarshalBinary: %v", err)
		}
		_, _ = dh.Write(data[p1:])
		_, _ = dRestored.Write(data[p1:])
		if !bytes.Equal(dh.Sum(nil), wantDK96[:]) || !bytes.Equal(dRestored.Sum(nil), wantDK96[:]) {
			t.Fatalf("KeyDeriver.NewHasher round-trip mismatch (len=%d)", len(data))
		}
	})
}

func FuzzHasherUnmarshalBinary(f *testing.F) {
	// Seed valid marshaled states across empty, smallBuf, bigBuf, boundary, and keyed modes.
	addState := func(key []byte, n int) {
		h := blake3.New(32, key)
		if n > 0 {
			_, _ = h.Write(bytes.Repeat([]byte{0x42}, n))
		}
		if raw, err := h.MarshalBinary(); err == nil {
			f.Add(raw, []byte("tail"))
		}
	}
	var key [32]byte
	addState(nil, 0)
	addState(nil, 37)
	addState(nil, 5000)
	addState(nil, 16384)
	addState(nil, 33000)
	addState(key[:], 16384)
	kd := blake3.NewKeyDeriver("fuzz marshal derive context v1")
	for _, n := range []int{0, 37, 16384, 33000} {
		dh := kd.NewHasher(32)
		if n > 0 {
			_, _ = dh.Write(bytes.Repeat([]byte{0x24}, n))
		}
		if raw, err := dh.MarshalBinary(); err == nil {
			f.Add(raw, []byte("tail"))
		}
	}
	f.Add([]byte("b3h\x01"), []byte{})
	f.Add([]byte("bad!"), []byte("x"))

	f.Fuzz(func(t *testing.T, raw, tail []byte) {
		if len(tail) > 2048 {
			tail = tail[:2048]
		}
		h := blake3.New(32, nil)
		_, _ = h.Write([]byte("sentinel"))
		before := h.Sum(nil)

		err := h.UnmarshalBinary(raw)
		if err != nil {
			// Failed UnmarshalBinary must leave receiver untouched.
			if !bytes.Equal(h.Sum(nil), before) {
				t.Fatal("failed UnmarshalBinary mutated Hasher")
			}
			return
		}

		// Valid unmarshaled state must safely support Clone, MarshalBinary, Write, and Sum.
		// Clamp huge declared digest sizes before calling Sum to avoid OOM in fuzzing.
		if h.Size() > 1024 {
			return
		}
		remarshaled, err := h.MarshalBinary()
		if err != nil {
			t.Fatalf("re-MarshalBinary failed after valid UnmarshalBinary: %v", err)
		}
		var h2 blake3.Hasher
		if err := h2.UnmarshalBinary(remarshaled); err != nil {
			t.Fatalf("re-UnmarshalBinary failed: %v", err)
		}
		cl, err := h.Clone()
		if err != nil {
			t.Fatalf("Clone after UnmarshalBinary failed: %v", err)
		}
		preSum := h.Sum(nil)
		preXOF := make([]byte, len(preSum))
		if _, err := io.ReadFull(h.XOF(), preXOF); err != nil {
			t.Fatalf("XOF after UnmarshalBinary failed: %v", err)
		}
		if !bytes.Equal(preSum, preXOF) {
			t.Fatal("Sum vs XOF mismatch after UnmarshalBinary")
		}
		// Skip Write if appending tail would exceed BLAKE3's 2^64-1 byte input limit.
		counter := binary.LittleEndian.Uint64(remarshaled[12:20])
		buflen := int(binary.LittleEndian.Uint16(remarshaled[52:54]))
		if counter >= (1<<54)-core.MaxSIMD && buflen+len(tail) >= core.MaxSIMD*core.ChunkSize {
			return
		}
		_, _ = h.Write(tail)
		_, _ = h2.Write(tail)
		_, _ = cl.Write(tail)

		s1 := h.Sum(nil)
		if !bytes.Equal(s1, h2.Sum(nil)) || !bytes.Equal(s1, cl.Sum(nil)) {
			t.Fatal("digest mismatch after UnmarshalBinary round-trip")
		}
		postXOF := make([]byte, len(s1))
		if _, err := io.ReadFull(h.XOF(), postXOF); err != nil {
			t.Fatalf("post-Write XOF failed: %v", err)
		}
		if !bytes.Equal(s1, postXOF) {
			t.Fatal("post-Write Sum vs XOF mismatch after UnmarshalBinary")
		}
	})
}
