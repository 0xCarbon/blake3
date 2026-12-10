// SPDX-License-Identifier: Apache-2.0 OR MIT

package lthash

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func FuzzLtHashOps(f *testing.F) {
	f.Add("ctx", []byte("alpha"), []byte("beta"), int64(3), int64(-2))
	f.Add("", []byte{}, []byte("x"), int64(0), int64(1))
	f.Add("long-context-string-for-lthash-fuzzing-v1", make([]byte, 1025), make([]byte, 65), int64(65537), int64(-65535))

	f.Fuzz(func(t *testing.T, ctx string, a, b []byte, wa, wb int64) {
		// Clamp huge fuzzer slices to keep fuzz iterations fast while exercising
		// multi-chunk boundaries.
		if len(a) > 20*1024 {
			a = a[:20*1024]
		}
		if len(b) > 20*1024 {
			b = b[:20*1024]
		}

		// Hash16: commutativity, weighted inverse, Combine/Subtract, binary round-trip.
		h16ab := New16(ctx)
		h16ab.AddWeighted(a, wa)
		h16ab.AddWeighted(b, wb)

		h16ba := New16(ctx)
		h16ba.AddWeighted(b, wb)
		h16ba.AddWeighted(a, wa)

		if !h16ab.Equal(h16ba) || h16ab.Checksum() != h16ba.Checksum() {
			t.Fatal("Hash16 weighted commutativity failed")
		}

		// Split via Combine / Subtract.
		partA16 := New16(ctx)
		partA16.AddWeighted(a, wa)
		partB16 := New16(ctx)
		partB16.AddWeighted(b, wb)

		combined16 := partA16.Clone()
		combined16.Combine(partB16)
		if !combined16.Equal(h16ab) {
			t.Fatal("Hash16 Combine mismatch")
		}
		combined16.Subtract(partA16)
		if !combined16.Equal(partB16) {
			t.Fatal("Hash16 Subtract mismatch")
		}

		// AddString parity.
		s16 := New16(ctx)
		s16.AddString(string(a))
		s16.Remove(a)
		if !s16.Equal(New16(ctx)) {
			t.Fatal("Hash16 AddString/Remove parity failed")
		}

		// Binary round-trip.
		enc16, err := h16ab.MarshalBinary()
		if err != nil {
			t.Fatalf("Hash16.MarshalBinary: %v", err)
		}
		dec16 := New16(ctx)
		if err := dec16.UnmarshalBinary(enc16); err != nil {
			t.Fatalf("Hash16.UnmarshalBinary: %v", err)
		}
		if !dec16.Equal(h16ab) || dec16.Checksum() != h16ab.Checksum() {
			t.Fatal("Hash16 binary round-trip mismatch")
		}

		// Verify scalar reference parity for the combined state.
		var ref16 [stateSize]byte
		var expA, expB [stateSize]byte
		h16ab.core.expandItem(&expA, a)
		h16ab.core.expandItem(&expB, b)
		mulAdd16Generic(&ref16, &expA, uint16(wa))
		mulAdd16Generic(&ref16, &expB, uint16(wb))
		if h16ab.core.state != ref16 {
			t.Fatal("Hash16 SIMD vs generic state mismatch")
		}

		// Hash32: same algebraic and SIMD/generic parity checks.
		h32ab := New32(ctx)
		h32ab.AddWeighted(a, wa)
		h32ab.AddWeighted(b, wb)

		h32ba := New32(ctx)
		h32ba.AddWeighted(b, wb)
		h32ba.AddWeighted(a, wa)

		if !h32ab.Equal(h32ba) || h32ab.Checksum() != h32ba.Checksum() {
			t.Fatal("Hash32 weighted commutativity failed")
		}

		var ref32 [stateSize]byte
		mulAdd32Generic(&ref32, &expA, uint32(wa))
		mulAdd32Generic(&ref32, &expB, uint32(wb))
		if h32ab.core.state != ref32 {
			t.Fatal("Hash32 SIMD vs generic state mismatch")
		}

		enc32, err := h32ab.MarshalBinary()
		if err != nil {
			t.Fatalf("Hash32.MarshalBinary: %v", err)
		}
		dec32 := New32(ctx)
		if err := dec32.UnmarshalBinary(enc32); err != nil {
			t.Fatalf("Hash32.UnmarshalBinary: %v", err)
		}
		if !dec32.Equal(h32ab) || dec32.Checksum() != h32ab.Checksum() {
			t.Fatal("Hash32 binary round-trip mismatch")
		}
	})
}

func FuzzLtHashUnmarshalBinary(f *testing.F) {
	valid16, _ := New16("fuzz").MarshalBinary()
	valid32, _ := New32("fuzz").MarshalBinary()
	f.Add(valid16)
	f.Add(valid32)
	f.Add([]byte(wireMagic))
	f.Add([]byte{})

	f.Fuzz(func(t *testing.T, data []byte) {
		h16 := New16("fuzz-unmarshal")
		h16.Add([]byte("sentinel"))
		before16 := h16.Clone()

		err16 := h16.UnmarshalBinary(data)
		if err16 != nil {
			if !h16.Equal(before16) {
				t.Fatal("failed Hash16.UnmarshalBinary mutated receiver")
			}
		} else {
			if len(data) != encodedSize || string(data[:5]) != wireMagic || data[5] != variant16 || data[6] != 0 || data[7] != 0 {
				t.Fatal("Hash16.UnmarshalBinary accepted malformed encoding")
			}
			re, err := h16.MarshalBinary()
			if err != nil || !bytes.Equal(re, data) {
				t.Fatal("Hash16 re-marshaled bytes differ from accepted input")
			}
		}

		h32 := New32("fuzz-unmarshal")
		h32.Add([]byte("sentinel"))
		before32 := h32.Clone()

		err32 := h32.UnmarshalBinary(data)
		if err32 != nil {
			if !h32.Equal(before32) {
				t.Fatal("failed Hash32.UnmarshalBinary mutated receiver")
			}
		} else {
			if len(data) != encodedSize || string(data[:5]) != wireMagic || data[5] != variant32 || data[6] != 0 || data[7] != 0 {
				t.Fatal("Hash32.UnmarshalBinary accepted malformed encoding")
			}
			re, err := h32.MarshalBinary()
			if err != nil || !bytes.Equal(re, data) {
				t.Fatal("Hash32 re-marshaled bytes differ from accepted input")
			}
		}

		// Never accept the same encoding in both variants.
		if err16 == nil && err32 == nil {
			t.Fatal("same encoding accepted by both Hash16 and Hash32")
		}

		// Sanity-check canonical little-endian lane decoding never panics.
		if len(data) >= 8 {
			_ = binary.LittleEndian.Uint32(data[4:8])
		}
	})
}
