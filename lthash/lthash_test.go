// SPDX-License-Identifier: Apache-2.0 OR MIT

package lthash

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/0xCarbon/blake3"
)

func naiveAdd16(dst, src *[stateSize]byte) {
	for i := 0; i < stateSize; i += 2 {
		a := binary.LittleEndian.Uint16(dst[i : i+2])
		b := binary.LittleEndian.Uint16(src[i : i+2])
		binary.LittleEndian.PutUint16(dst[i:i+2], a+b)
	}
}

func naiveSub16(dst, src *[stateSize]byte) {
	for i := 0; i < stateSize; i += 2 {
		a := binary.LittleEndian.Uint16(dst[i : i+2])
		b := binary.LittleEndian.Uint16(src[i : i+2])
		binary.LittleEndian.PutUint16(dst[i:i+2], a-b)
	}
}

func naiveMulAdd16(dst, src *[stateSize]byte, weight uint16) {
	for i := 0; i < stateSize; i += 2 {
		a := binary.LittleEndian.Uint16(dst[i : i+2])
		b := binary.LittleEndian.Uint16(src[i : i+2])
		binary.LittleEndian.PutUint16(dst[i:i+2], a+b*weight)
	}
}

func naiveAdd32(dst, src *[stateSize]byte) {
	for i := 0; i < stateSize; i += 4 {
		a := binary.LittleEndian.Uint32(dst[i : i+4])
		b := binary.LittleEndian.Uint32(src[i : i+4])
		binary.LittleEndian.PutUint32(dst[i:i+4], a+b)
	}
}

func naiveSub32(dst, src *[stateSize]byte) {
	for i := 0; i < stateSize; i += 4 {
		a := binary.LittleEndian.Uint32(dst[i : i+4])
		b := binary.LittleEndian.Uint32(src[i : i+4])
		binary.LittleEndian.PutUint32(dst[i:i+4], a-b)
	}
}

func naiveMulAdd32(dst, src *[stateSize]byte, weight uint32) {
	for i := 0; i < stateSize; i += 4 {
		a := binary.LittleEndian.Uint32(dst[i : i+4])
		b := binary.LittleEndian.Uint32(src[i : i+4])
		binary.LittleEndian.PutUint32(dst[i:i+4], a+b*weight)
	}
}

func TestVecKernelsParity(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))

	edge16 := []uint16{0, 1, 2, 0x7ffe, 0x7fff, 0x8000, 0x8001, 0xfffe, 0xffff}
	edge32 := []uint32{0, 1, 2, 0x7ffffffe, 0x7fffffff, 0x80000000, 0x80000001, 0xfffffffe, 0xffffffff}

	var aEdge16, bEdge16 [stateSize]byte
	for i := range stateSize / 2 {
		binary.LittleEndian.PutUint16(aEdge16[2*i:], edge16[i%len(edge16)])
		binary.LittleEndian.PutUint16(bEdge16[2*i:], edge16[(i/len(edge16))%len(edge16)])
	}
	var aEdge32, bEdge32 [stateSize]byte
	for i := range stateSize / 4 {
		binary.LittleEndian.PutUint32(aEdge32[4*i:], edge32[i%len(edge32)])
		binary.LittleEndian.PutUint32(bEdge32[4*i:], edge32[(i/len(edge32))%len(edge32)])
	}

	var aRand, bRand [stateSize]byte
	for i := range stateSize {
		aRand[i] = byte(rng.Uint32())
		bRand[i] = byte(rng.Uint32())
	}

	pairs16 := [][2][stateSize]byte{{aEdge16, bEdge16}, {aRand, bRand}, {aRand, aRand}}
	for idx, p := range pairs16 {
		dSimd, dGen, dRef := p[0], p[0], p[0]
		add16(&dSimd, &p[1])
		add16Generic(&dGen, &p[1])
		naiveAdd16(&dRef, &p[1])
		if dSimd != dRef || dGen != dRef {
			t.Fatalf("pair %d add16 mismatch: simd==ref %v, gen==ref %v", idx, dSimd == dRef, dGen == dRef)
		}

		dSimd, dGen, dRef = p[0], p[0], p[0]
		sub16(&dSimd, &p[1])
		sub16Generic(&dGen, &p[1])
		naiveSub16(&dRef, &p[1])
		if dSimd != dRef || dGen != dRef {
			t.Fatalf("pair %d sub16 mismatch: simd==ref %v, gen==ref %v", idx, dSimd == dRef, dGen == dRef)
		}

		for _, w := range []uint16{0, 1, 2, 3, 7, 255, 0x7fff, 0x8000, 0xfffe, 0xffff} {
			dSimd, dGen, dRef = p[0], p[0], p[0]
			mulAdd16(&dSimd, &p[1], w)
			mulAdd16Generic(&dGen, &p[1], w)
			naiveMulAdd16(&dRef, &p[1], w)
			if dSimd != dRef || dGen != dRef {
				t.Fatalf("pair %d mulAdd16(%d) mismatch: simd==ref %v, gen==ref %v", idx, w, dSimd == dRef, dGen == dRef)
			}
		}
	}

	pairs32 := [][2][stateSize]byte{{aEdge32, bEdge32}, {aRand, bRand}, {aRand, aRand}}
	for idx, p := range pairs32 {
		dSimd, dGen, dRef := p[0], p[0], p[0]
		add32(&dSimd, &p[1])
		add32Generic(&dGen, &p[1])
		naiveAdd32(&dRef, &p[1])
		if dSimd != dRef || dGen != dRef {
			t.Fatalf("pair %d add32 mismatch: simd==ref %v, gen==ref %v", idx, dSimd == dRef, dGen == dRef)
		}

		dSimd, dGen, dRef = p[0], p[0], p[0]
		sub32(&dSimd, &p[1])
		sub32Generic(&dGen, &p[1])
		naiveSub32(&dRef, &p[1])
		if dSimd != dRef || dGen != dRef {
			t.Fatalf("pair %d sub32 mismatch: simd==ref %v, gen==ref %v", idx, dSimd == dRef, dGen == dRef)
		}

		for _, w := range []uint32{0, 1, 2, 3, 7, 65535, 0x7fffffff, 0x80000000, 0xfffffffe, 0xffffffff} {
			dSimd, dGen, dRef = p[0], p[0], p[0]
			mulAdd32(&dSimd, &p[1], w)
			mulAdd32Generic(&dGen, &p[1], w)
			naiveMulAdd32(&dRef, &p[1], w)
			if dSimd != dRef || dGen != dRef {
				t.Fatalf("pair %d mulAdd32(%d) mismatch: simd==ref %v, gen==ref %v", idx, w, dSimd == dRef, dGen == dRef)
			}
		}
	}

	// Self-aliasing dst == src on all kernels.
	dSimd, dGen, dRef := aRand, aRand, aRand
	add16(&dSimd, &dSimd)
	add16Generic(&dGen, &dGen)
	naiveAdd16(&dRef, &dRef)
	if dSimd != dRef || dGen != dRef {
		t.Fatal("self-aliased add16 mismatch")
	}

	dSimd, dGen, dRef = aRand, aRand, aRand
	sub16(&dSimd, &dSimd)
	sub16Generic(&dGen, &dGen)
	naiveSub16(&dRef, &dRef)
	if dSimd != dRef || dGen != dRef || dSimd != ([stateSize]byte{}) {
		t.Fatal("self-aliased sub16 mismatch")
	}

	dSimd, dGen, dRef = aRand, aRand, aRand
	add32(&dSimd, &dSimd)
	add32Generic(&dGen, &dGen)
	naiveAdd32(&dRef, &dRef)
	if dSimd != dRef || dGen != dRef {
		t.Fatal("self-aliased add32 mismatch")
	}

	dSimd, dGen, dRef = aRand, aRand, aRand
	sub32(&dSimd, &dSimd)
	sub32Generic(&dGen, &dGen)
	naiveSub32(&dRef, &dRef)
	if dSimd != dRef || dGen != dRef || dSimd != ([stateSize]byte{}) {
		t.Fatal("self-aliased sub32 mismatch")
	}
}

func TestItemExpansionMatchesBlake3DeriveKeyAndKeyed(t *testing.T) {
	contexts := []string{
		"",
		"short",
		strings.Repeat("a", 63),
		strings.Repeat("b", 64),
		strings.Repeat("c", 65),
		strings.Repeat("d", 1024),
		strings.Repeat("e", 1025),
		strings.Repeat("f", 2500),
	}
	sizes := []int{0, 1, 31, 63, 64, 65, 1023, 1024, 1025, 16384, 16385, 32768, 65536, 131072, 140000}

	for _, ctx := range contexts {
		h16 := New16(ctx)
		h32 := New32(ctx)
		for _, sz := range sizes {
			item := makeTestBytes(sz, byte(len(ctx)))
			var want [stateSize]byte
			blake3.DeriveKey(want[:], ctx, item)

			var got16, got32 [stateSize]byte
			h16.core.expandItem(&got16, item)
			h32.core.expandItem(&got32, item)
			if got16 != want || got32 != want {
				t.Fatalf("ctx len=%d item len=%d: expandItem mismatch with blake3.DeriveKey", len(ctx), sz)
			}

			// Checksum expansion parity with blake3.DeriveKey(prefix+ctx, state)
			h16.Reset()
			h16.Add(item)
			var wantSum16 [32]byte
			blake3.DeriveKey(wantSum16[:], checksumCtxPrefix16+ctx, h16.core.state[:])
			if got := h16.Checksum(); got != wantSum16 {
				t.Fatalf("ctx len=%d item len=%d: Hash16.Checksum mismatch", len(ctx), sz)
			}

			h32.Reset()
			h32.Add(item)
			var wantSum32 [32]byte
			blake3.DeriveKey(wantSum32[:], checksumCtxPrefix32+ctx, h32.core.state[:])
			if got := h32.Checksum(); got != wantSum32 {
				t.Fatalf("ctx len=%d item len=%d: Hash32.Checksum mismatch", len(ctx), sz)
			}
		}
	}

	var key [32]byte
	for i := range key {
		key[i] = byte(i*7 + 3)
	}
	hk16 := NewKeyed16(&key)
	hk32 := NewKeyed32(&key)
	for _, sz := range sizes {
		item := makeTestBytes(sz, 0x5a)
		ih := blake3.New(32, key[:])
		_, _ = ih.Write(item)

		hk16.Reset()
		hk16.Add(item)
		hk16Hash := NewKeyed16(&key)
		hk16Hash.AddHash(ih)
		if !hk16.Equal(hk16Hash) || hk16.Checksum() != hk16Hash.Checksum() {
			t.Fatalf("keyed Hash16 Add vs AddHash mismatch at len=%d", sz)
		}

		hk32.Reset()
		hk32.Add(item)
		hk32Hash := NewKeyed32(&key)
		hk32Hash.AddHash(ih)
		if !hk32.Equal(hk32Hash) || hk32.Checksum() != hk32Hash.Checksum() {
			t.Fatalf("keyed Hash32 Add vs AddHash mismatch at len=%d", sz)
		}
	}
}

func TestHash16AlgebraicProperties(t *testing.T) {
	ctx := "lthash test algebra 16"
	items := [][]byte{
		nil,
		{},
		[]byte("alpha"),
		[]byte("beta"),
		makeTestBytes(64, 1),
		makeTestBytes(1025, 2),
		makeTestBytes(16385, 3),
		makeTestBytes(131072+17, 4),
	}

	// Commutativity: forward vs reverse vs shuffled order.
	fwd := New16(ctx)
	for _, it := range items {
		fwd.Add(it)
	}
	rev := New16(ctx)
	for _, item := range slices.Backward(items) {
		rev.Add(item)
	}
	if !fwd.Equal(rev) || fwd.Checksum() != rev.Checksum() {
		t.Fatal("Hash16 commutativity failed")
	}

	// Associativity via Combine.
	a, b, c := New16(ctx), New16(ctx), New16(ctx)
	a.Add(items[0])
	a.Add(items[1])
	a.Add(items[2])
	b.Add(items[3])
	b.Add(items[4])
	c.Add(items[5])
	c.Add(items[6])
	c.Add(items[7])

	abThenC := a.Clone()
	abThenC.Combine(b)
	abThenC.Combine(c)

	bc := b.Clone()
	bc.Combine(c)
	aThenBC := a.Clone()
	aThenBC.Combine(bc)

	if !abThenC.Equal(fwd) || !aThenBC.Equal(fwd) || abThenC.Checksum() != aThenBC.Checksum() {
		t.Fatal("Hash16 associativity failed")
	}

	// Invertibility: Remove cancels Add, Subtract cancels Combine.
	inv := fwd.Clone()
	for _, it := range items {
		inv.Remove(it)
	}
	empty := New16(ctx)
	if !inv.Equal(empty) || inv.Checksum() != empty.Checksum() {
		t.Fatal("Hash16 invertibility (Remove) failed")
	}

	sub := fwd.Clone()
	sub.Subtract(a)
	sub.Subtract(b)
	if !sub.Equal(c) || sub.Checksum() != c.Checksum() {
		t.Fatal("Hash16 Subtract failed")
	}

	// Self-aliasing Combine and Subtract.
	doubled := a.Clone()
	doubled.Combine(doubled)
	manualDouble := a.Clone()
	manualDouble.Combine(a)
	if !doubled.Equal(manualDouble) {
		t.Fatal("Hash16 self-aliased Combine failed")
	}

	zeroed := a.Clone()
	zeroed.Subtract(zeroed)
	if !zeroed.Equal(empty) {
		t.Fatal("Hash16 self-aliased Subtract failed")
	}

	// Nil safety.
	beforeNil := a.Clone()
	a.Combine(nil)
	a.Subtract(nil)
	if !a.Equal(beforeNil) {
		t.Fatal("Hash16 Combine/Subtract(nil) mutated state")
	}
	if a.Equal(nil) || (*Hash16)(nil).Equal(a) || !(*Hash16)(nil).Equal(nil) {
		t.Fatal("Hash16 Equal nil handling failed")
	}

	// Clone independence and Reset.
	cp := fwd.Clone()
	cp.Add([]byte("extra"))
	if cp.Equal(fwd) {
		t.Fatal("Hash16 Clone mutated original")
	}
	cp.Reset()
	if !cp.Equal(empty) || cp.Checksum() != empty.Checksum() {
		t.Fatal("Hash16 Reset failed")
	}
}

func TestHash32AlgebraicProperties(t *testing.T) {
	ctx := "lthash test algebra 32"
	items := [][]byte{
		nil,
		{},
		[]byte("alpha"),
		[]byte("beta"),
		makeTestBytes(64, 11),
		makeTestBytes(1025, 12),
		makeTestBytes(16385, 13),
		makeTestBytes(131072+17, 14),
	}

	fwd := New32(ctx)
	for _, it := range items {
		fwd.Add(it)
	}
	rev := New32(ctx)
	for _, item := range slices.Backward(items) {
		rev.Add(item)
	}
	if !fwd.Equal(rev) || fwd.Checksum() != rev.Checksum() {
		t.Fatal("Hash32 commutativity failed")
	}

	a, b, c := New32(ctx), New32(ctx), New32(ctx)
	a.Add(items[0])
	a.Add(items[1])
	a.Add(items[2])
	b.Add(items[3])
	b.Add(items[4])
	c.Add(items[5])
	c.Add(items[6])
	c.Add(items[7])

	abThenC := a.Clone()
	abThenC.Combine(b)
	abThenC.Combine(c)

	bc := b.Clone()
	bc.Combine(c)
	aThenBC := a.Clone()
	aThenBC.Combine(bc)

	if !abThenC.Equal(fwd) || !aThenBC.Equal(fwd) || abThenC.Checksum() != aThenBC.Checksum() {
		t.Fatal("Hash32 associativity failed")
	}

	inv := fwd.Clone()
	for _, it := range items {
		inv.Remove(it)
	}
	empty := New32(ctx)
	if !inv.Equal(empty) || inv.Checksum() != empty.Checksum() {
		t.Fatal("Hash32 invertibility (Remove) failed")
	}

	sub := fwd.Clone()
	sub.Subtract(a)
	sub.Subtract(b)
	if !sub.Equal(c) || sub.Checksum() != c.Checksum() {
		t.Fatal("Hash32 Subtract failed")
	}

	doubled := a.Clone()
	doubled.Combine(doubled)
	manualDouble := a.Clone()
	manualDouble.Combine(a)
	if !doubled.Equal(manualDouble) {
		t.Fatal("Hash32 self-aliased Combine failed")
	}

	zeroed := a.Clone()
	zeroed.Subtract(zeroed)
	if !zeroed.Equal(empty) {
		t.Fatal("Hash32 self-aliased Subtract failed")
	}

	beforeNil := a.Clone()
	a.Combine(nil)
	a.Subtract(nil)
	if !a.Equal(beforeNil) {
		t.Fatal("Hash32 Combine/Subtract(nil) mutated state")
	}
	if a.Equal(nil) || (*Hash32)(nil).Equal(a) || !(*Hash32)(nil).Equal(nil) {
		t.Fatal("Hash32 Equal nil handling failed")
	}

	cp := fwd.Clone()
	cp.Add([]byte("extra"))
	if cp.Equal(fwd) {
		t.Fatal("Hash32 Clone mutated original")
	}
	cp.Reset()
	if !cp.Equal(empty) || cp.Checksum() != empty.Checksum() {
		t.Fatal("Hash32 Reset failed")
	}
}

func TestAddStringAndRemoveStringParity(t *testing.T) {
	ctx := "lthash string parity"
	sizes := []int{0, 1, 17, 63, 64, 65, 512, 1023, 1024, 1025, 16383, 16384, 16385, 32768, 40000}

	for _, sz := range sizes {
		b := makeTestBytes(sz, 0x33)
		s := string(b)

		h16Bytes := New16(ctx)
		h16Str := New16(ctx)
		h16Bytes.Add(b)
		h16Str.AddString(s)
		if !h16Bytes.Equal(h16Str) {
			t.Fatalf("Hash16 AddString mismatch at len=%d", sz)
		}
		h16Str.RemoveString(s)
		if !h16Str.Equal(New16(ctx)) {
			t.Fatalf("Hash16 RemoveString failed at len=%d", sz)
		}

		h32Bytes := New32(ctx)
		h32Str := New32(ctx)
		h32Bytes.Add(b)
		h32Str.AddString(s)
		if !h32Bytes.Equal(h32Str) {
			t.Fatalf("Hash32 AddString mismatch at len=%d", sz)
		}
		h32Str.RemoveString(s)
		if !h32Str.Equal(New32(ctx)) {
			t.Fatalf("Hash32 RemoveString failed at len=%d", sz)
		}
	}
}

func TestAddWeightedAndAddHashWeighted(t *testing.T) {
	ctx := "lthash weighted test"
	item := []byte("z-set row payload")

	// Small positive/negative weights match repeated Add/Remove.
	smallWeights := []int64{0, 1, -1, 2, -2, 7, -7, 19, -19}
	for _, w := range smallWeights {
		got16 := New16(ctx)
		got16.AddWeighted(item, w)
		want16 := New16(ctx)
		if w > 0 {
			for range w {
				want16.Add(item)
			}
		} else {
			for range -w {
				want16.Remove(item)
			}
		}
		if !got16.Equal(want16) {
			t.Fatalf("Hash16.AddWeighted(%d) mismatch", w)
		}

		got32 := New32(ctx)
		got32.AddWeighted(item, w)
		want32 := New32(ctx)
		if w > 0 {
			for range w {
				want32.Add(item)
			}
		} else {
			for range -w {
				want32.Remove(item)
			}
		}
		if !got32.Equal(want32) {
			t.Fatalf("Hash32.AddWeighted(%d) mismatch", w)
		}
	}

	// Extreme and modular wraparound weights: MinInt64, MaxInt64, ±(1<<16), ±(1<<32), arbitrary large.
	extremeWeights := []int64{
		0, 1, -1,
		1 << 16, -(1 << 16), (1 << 16) + 1, (1 << 16) - 1,
		1 << 32, -(1 << 32), (1 << 32) + 1, (1 << 32) - 1,
		1234567890123, -1234567890123,
		math.MaxInt64, math.MinInt64, math.MinInt64 + 1,
	}
	for _, w := range extremeWeights {
		h16 := New16(ctx)
		h16.AddWeighted(item, w)
		// Adding -w cancels w (except MinInt64 whose negation overflows, but uint16(MinInt64)==0).
		if w == math.MinInt64 {
			if !h16.Equal(New16(ctx)) {
				t.Fatal("Hash16.AddWeighted(MinInt64) should be 0 mod 2^16")
			}
		} else {
			h16.AddWeighted(item, -w)
			if !h16.Equal(New16(ctx)) {
				t.Fatalf("Hash16.AddWeighted(%d) + AddWeighted(%d) != 0", w, -w)
			}
		}

		h32 := New32(ctx)
		h32.AddWeighted(item, w)
		if w == math.MinInt64 {
			if !h32.Equal(New32(ctx)) {
				t.Fatal("Hash32.AddWeighted(MinInt64) should be 0 mod 2^32")
			}
		} else {
			h32.AddWeighted(item, -w)
			if !h32.Equal(New32(ctx)) {
				t.Fatalf("Hash32.AddWeighted(%d) + AddWeighted(%d) != 0", w, -w)
			}
		}
	}

	// MaxInt64 ≡ -1 (mod 2^16 and mod 2^32).
	h16Max := New16(ctx)
	h16Max.AddWeighted(item, math.MaxInt64)
	h16Neg1 := New16(ctx)
	h16Neg1.Remove(item)
	if !h16Max.Equal(h16Neg1) {
		t.Fatal("Hash16.AddWeighted(MaxInt64) != Remove")
	}

	h32Max := New32(ctx)
	h32Max.AddWeighted(item, math.MaxInt64)
	h32Neg1 := New32(ctx)
	h32Neg1.Remove(item)
	if !h32Max.Equal(h32Neg1) {
		t.Fatal("Hash32.AddWeighted(MaxInt64) != Remove")
	}

	// AddHashWeighted / RemoveHash parity with keyed mode and streaming writes.
	var key [32]byte
	for i := range key {
		key[i] = byte(i + 1)
	}
	ih := blake3.New(32, key[:])
	_, _ = ih.Write(item[:5])
	_, _ = ih.Write(item[5:])

	for _, w := range []int64{0, 1, -1, 5, -5, 42, -99999} {
		k16a := NewKeyed16(&key)
		k16a.AddWeighted(item, w)
		k16b := NewKeyed16(&key)
		k16b.AddHashWeighted(ih, w)
		if !k16a.Equal(k16b) {
			t.Fatalf("Hash16 AddHashWeighted(%d) mismatch", w)
		}

		k32a := NewKeyed32(&key)
		k32a.AddWeighted(item, w)
		k32b := NewKeyed32(&key)
		k32b.AddHashWeighted(ih, w)
		if !k32a.Equal(k32b) {
			t.Fatalf("Hash32 AddHashWeighted(%d) mismatch", w)
		}
	}

	// Verify RemoveHash cancels AddHash without mutating ih.
	k16 := NewKeyed16(&key)
	k16.AddHash(ih)
	k16.RemoveHash(ih)
	if !k16.Equal(NewKeyed16(&key)) {
		t.Fatal("Hash16 AddHash/RemoveHash did not cancel")
	}
	k32 := NewKeyed32(&key)
	k32.AddHash(ih)
	k32.RemoveHash(ih)
	if !k32.Equal(NewKeyed32(&key)) {
		t.Fatal("Hash32 AddHash/RemoveHash did not cancel")
	}
}

func TestNewItemHasherParity(t *testing.T) {
	sizes := []int{0, 1, 63, 64, 65, 1024, 1025, 16384, 16385, 131072, 140000}
	weights := []int64{0, 1, -1, 5, -7}

	var key [32]byte
	for i := range key {
		key[i] = byte(i*11 + 5)
	}

	writeSplit := func(ih *blake3.Hasher, data []byte) {
		if len(data) == 0 {
			return
		}
		cut := len(data) / 3
		_, _ = ih.Write(data[:cut])
		_, _ = ih.Write(data[cut:])
	}

	check16 := func(name string, ctor func() *Hash16) {
		t.Helper()
		for _, sz := range sizes {
			item := makeTestBytes(sz, 0x42)
			hSingle := ctor()
			hStream := ctor()
			ih := hStream.NewItemHasher()
			writeSplit(ih, item)

			hSingle.Add(item)
			hStream.AddHash(ih)
			if !hSingle.Equal(hStream) || hSingle.Checksum() != hStream.Checksum() {
				t.Fatalf("%s Add vs NewItemHasher+AddHash mismatch at len=%d", name, sz)
			}

			// Verify cloned item hasher and RemoveHash cancel cleanly without mutating ih.
			cloned, err := ih.Clone()
			if err != nil {
				t.Fatalf("%s ih.Clone: %v", name, err)
			}
			hStream.RemoveHash(cloned.(*blake3.Hasher))
			if !hStream.Equal(ctor()) {
				t.Fatalf("%s RemoveHash failed at len=%d", name, sz)
			}

			for _, w := range weights {
				hwSingle := ctor()
				hwStream := ctor()
				hwSingle.AddWeighted(item, w)
				hwStream.AddHashWeighted(ih, w)
				if !hwSingle.Equal(hwStream) || hwSingle.Checksum() != hwStream.Checksum() {
					t.Fatalf("%s AddWeighted(%d) vs AddHashWeighted mismatch at len=%d", name, w, sz)
				}
			}
		}
	}

	check32 := func(name string, ctor func() *Hash32) {
		t.Helper()
		for _, sz := range sizes {
			item := makeTestBytes(sz, 0x73)
			hSingle := ctor()
			hStream := ctor()
			ih := hStream.NewItemHasher()
			writeSplit(ih, item)

			hSingle.Add(item)
			hStream.AddHash(ih)
			if !hSingle.Equal(hStream) || hSingle.Checksum() != hStream.Checksum() {
				t.Fatalf("%s Add vs NewItemHasher+AddHash mismatch at len=%d", name, sz)
			}

			cloned, err := ih.Clone()
			if err != nil {
				t.Fatalf("%s ih.Clone: %v", name, err)
			}
			hStream.RemoveHash(cloned.(*blake3.Hasher))
			if !hStream.Equal(ctor()) {
				t.Fatalf("%s RemoveHash failed at len=%d", name, sz)
			}

			for _, w := range weights {
				hwSingle := ctor()
				hwStream := ctor()
				hwSingle.AddWeighted(item, w)
				hwStream.AddHashWeighted(ih, w)
				if !hwSingle.Equal(hwStream) || hwSingle.Checksum() != hwStream.Checksum() {
					t.Fatalf("%s AddWeighted(%d) vs AddHashWeighted mismatch at len=%d", name, w, sz)
				}
			}
		}
	}

	check16("New16(short)", func() *Hash16 { return New16("lthash item hasher ctx") })
	check16("New16(long)", func() *Hash16 { return New16(strings.Repeat("ctx-", 40)) })
	check16("NewKeyed16", func() *Hash16 { return NewKeyed16(&key) })
	check32("New32(short)", func() *Hash32 { return New32("lthash item hasher ctx") })
	check32("New32(long)", func() *Hash32 { return New32(strings.Repeat("ctx-", 40)) })
	check32("NewKeyed32", func() *Hash32 { return NewKeyed32(&key) })

	// Uninitialized receivers must panic on NewItemHasher.
	for _, tc := range []struct {
		name string
		fn   func()
	}{
		{"zero Hash16.NewItemHasher", func() { var h Hash16; _ = h.NewItemHasher() }},
		{"zero Hash32.NewItemHasher", func() { var h Hash32; _ = h.NewItemHasher() }},
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Fatalf("%s did not panic", tc.name)
				}
			}()
			tc.fn()
		}()
	}
}

func TestDomainAndVariantSeparation(t *testing.T) {
	var key1, key2 [32]byte
	key1[0] = 1
	key2[0] = 2

	// Empty Checksums must all be distinct across variants, contexts, and keys.
	digests := map[[32]byte]string{}
	record := func(name string, d [32]byte) {
		if prev, ok := digests[d]; ok {
			t.Fatalf("checksum collision between %q and %q", prev, name)
		}
		digests[d] = name
	}

	record("New16('')", New16("").Checksum())
	record("New32('')", New32("").Checksum())
	record("New16('ctxA')", New16("ctxA").Checksum())
	record("New32('ctxA')", New32("ctxA").Checksum())
	record("New16('ctxB')", New16("ctxB").Checksum())
	record("New32('ctxB')", New32("ctxB").Checksum())
	record("NewKeyed16(k1)", NewKeyed16(&key1).Checksum())
	record("NewKeyed32(k1)", NewKeyed32(&key1).Checksum())
	record("NewKeyed16(k2)", NewKeyed16(&key2).Checksum())
	record("NewKeyed32(k2)", NewKeyed32(&key2).Checksum())

	// Same item under different contexts/keys produces different states & checksums.
	item := []byte("shared item")
	a16 := New16("ctxA")
	b16 := New16("ctxB")
	a16.Add(item)
	b16.Add(item)
	if a16.Equal(b16) || a16.Checksum() == b16.Checksum() {
		t.Fatal("different contexts produced identical Hash16 state/checksum")
	}

	k1 := NewKeyed16(&key1)
	k2 := NewKeyed16(&key2)
	k1.Add(item)
	k2.Add(item)
	if k1.Equal(k2) || k1.Checksum() == k2.Checksum() {
		t.Fatal("different keys produced identical Hash16 state/checksum")
	}

	// Nil key panics cleanly.
	assertPanics := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s did not panic on nil key", name)
			}
		}()
		fn()
	}
	assertPanics("NewKeyed16(nil)", func() { _ = NewKeyed16(nil) })
	assertPanics("NewKeyed32(nil)", func() { _ = NewKeyed32(nil) })
}

func TestBinaryMarshalUnmarshalAndSecretFree(t *testing.T) {
	var secret [32]byte
	for i := range secret {
		secret[i] = byte(0xA0 + i)
	}

	// Keyed Hash16 round-trip + secret-free check.
	k16 := NewKeyed16(&secret)
	k16.Add([]byte("doc-1"))
	k16.Add([]byte("doc-2"))
	raw16, err := k16.MarshalBinary()
	if err != nil {
		t.Fatalf("Hash16.MarshalBinary: %v", err)
	}
	if len(raw16) != encodedSize {
		t.Fatalf("Hash16 encoded length = %d, want %d", len(raw16), encodedSize)
	}
	if string(raw16[:5]) != wireMagic || raw16[5] != variant16 || raw16[6] != 0 || raw16[7] != 0 {
		t.Fatalf("unexpected Hash16 wire header: %x", raw16[:8])
	}
	if bytes.Contains(raw16, secret[:]) {
		t.Fatal("Hash16.MarshalBinary leaked secret key bytes")
	}
	// Empty keyed state must serialize as all-zero state payload (no key material).
	emptyKeyed16, err := NewKeyed16(&secret).MarshalBinary()
	if err != nil {
		t.Fatalf("empty NewKeyed16.MarshalBinary: %v", err)
	}
	if !bytes.Equal(emptyKeyed16[headerSize:], make([]byte, stateSize)) {
		t.Fatal("empty keyed Hash16 binary payload is non-zero")
	}

	// AppendBinary preserves existing prefix without mutating it.
	prefix := []byte("PREFIX:")
	appended, err := k16.AppendBinary(prefix)
	if err != nil {
		t.Fatalf("Hash16.AppendBinary: %v", err)
	}
	if !bytes.Equal(appended[:len(prefix)], prefix) || !bytes.Equal(appended[len(prefix):], raw16) {
		t.Fatal("Hash16.AppendBinary output mismatch")
	}

	// UnmarshalBinary restores state and preserves receiver's key/domain.
	recv16 := NewKeyed16(&secret)
	if err := recv16.UnmarshalBinary(raw16); err != nil {
		t.Fatalf("Hash16.UnmarshalBinary: %v", err)
	}
	if !recv16.Equal(k16) || recv16.Checksum() != k16.Checksum() {
		t.Fatal("Hash16 round-trip state/checksum mismatch")
	}
	// Subsequent operations on recv16 still use the preserved secret key.
	recv16.Remove([]byte("doc-1"))
	wantAfterRemove := NewKeyed16(&secret)
	wantAfterRemove.Add([]byte("doc-2"))
	if !recv16.Equal(wantAfterRemove) || recv16.Checksum() != wantAfterRemove.Checksum() {
		t.Fatal("Hash16.UnmarshalBinary did not preserve receiver key")
	}

	// Keyed Hash32 round-trip + secret-free check.
	k32 := NewKeyed32(&secret)
	k32.Add([]byte("doc-1"))
	raw32, err := k32.MarshalBinary()
	if err != nil {
		t.Fatalf("Hash32.MarshalBinary: %v", err)
	}
	if len(raw32) != encodedSize || raw32[5] != variant32 {
		t.Fatalf("unexpected Hash32 encoding len=%d variant=%d", len(raw32), raw32[5])
	}
	if bytes.Contains(raw32, secret[:]) {
		t.Fatal("Hash32.MarshalBinary leaked secret key bytes")
	}
	recv32 := NewKeyed32(&secret)
	if err := recv32.UnmarshalBinary(raw32); err != nil {
		t.Fatalf("Hash32.UnmarshalBinary: %v", err)
	}
	if !recv32.Equal(k32) || recv32.Checksum() != k32.Checksum() {
		t.Fatal("Hash32 round-trip state/checksum mismatch")
	}

	// Cross-variant rejection (does not mutate receiver).
	before := recv16.Clone()
	if err := recv16.UnmarshalBinary(raw32); !errors.Is(err, errInvalidVariant) {
		t.Fatalf("Hash16 accepted Hash32 bytes: err=%v", err)
	}
	if !recv16.Equal(before) {
		t.Fatal("failed Hash16.UnmarshalBinary mutated receiver")
	}
	before32 := recv32.Clone()
	if err := recv32.UnmarshalBinary(raw16); !errors.Is(err, errInvalidVariant) {
		t.Fatalf("Hash32 accepted Hash16 bytes: err=%v", err)
	}
	if !recv32.Equal(before32) {
		t.Fatal("failed Hash32.UnmarshalBinary mutated receiver")
	}

	// Uninitialized receiver rejection.
	var zero16 Hash16
	if _, err := zero16.MarshalBinary(); !errors.Is(err, errUninitialized) {
		t.Fatalf("zero Hash16.MarshalBinary err=%v, want errUninitialized", err)
	}
	if err := zero16.UnmarshalBinary(raw16); !errors.Is(err, errUninitialized) {
		t.Fatalf("zero Hash16.UnmarshalBinary err=%v, want errUninitialized", err)
	}
	var zero32 Hash32
	if _, err := zero32.MarshalBinary(); !errors.Is(err, errUninitialized) {
		t.Fatalf("zero Hash32.MarshalBinary err=%v, want errUninitialized", err)
	}
	if err := zero32.UnmarshalBinary(raw32); !errors.Is(err, errUninitialized) {
		t.Fatalf("zero Hash32.UnmarshalBinary err=%v, want errUninitialized", err)
	}

	// Header corruption and length rejection.
	badMagic := bytes.Clone(raw16)
	badMagic[0] ^= 0xff
	if err := recv16.UnmarshalBinary(badMagic); !errors.Is(err, errInvalidMagic) {
		t.Fatalf("bad magic err=%v, want errInvalidMagic", err)
	}

	badVersion := bytes.Clone(raw16)
	badVersion[4] = 2
	if err := recv16.UnmarshalBinary(badVersion); !errors.Is(err, errInvalidMagic) {
		t.Fatalf("bad version err=%v, want errInvalidMagic", err)
	}

	badReserved6 := bytes.Clone(raw16)
	badReserved6[6] = 1
	if err := recv16.UnmarshalBinary(badReserved6); !errors.Is(err, errInvalidData) {
		t.Fatalf("bad reserved[6] err=%v, want errInvalidData", err)
	}

	badReserved7 := bytes.Clone(raw16)
	badReserved7[7] = 1
	if err := recv16.UnmarshalBinary(badReserved7); !errors.Is(err, errInvalidData) {
		t.Fatalf("bad reserved[7] err=%v, want errInvalidData", err)
	}

	if err := recv16.UnmarshalBinary(raw16[:encodedSize-1]); !errors.Is(err, errInvalidData) {
		t.Fatalf("truncated err=%v, want errInvalidData", err)
	}
	if err := recv16.UnmarshalBinary(append(bytes.Clone(raw16), 0)); !errors.Is(err, errInvalidData) {
		t.Fatalf("trailing byte err=%v, want errInvalidData", err)
	}
	if err := recv16.UnmarshalBinary(nil); !errors.Is(err, errInvalidMagic) {
		t.Fatalf("nil data err=%v, want errInvalidMagic", err)
	}
}

func TestZeroAllocs(t *testing.T) {
	if raceEnabled {
		t.Skip("skipping zero-alloc assertions under -race")
	}

	item64 := makeTestBytes(64, 1)
	item64KiB := makeTestBytes(64*1024, 2)
	str64 := string(item64)
	str64KiB := string(item64KiB)

	var key [32]byte
	for i := range key {
		key[i] = byte(i)
	}
	ih := blake3.New(32, key[:])
	_, _ = ih.Write(item64)

	h16a := New16("zero-alloc-16")
	h16b := New16("zero-alloc-16")
	h16b.Add(item64)

	h32a := New32("zero-alloc-32")
	h32b := New32("zero-alloc-32")
	h32b.Add(item64)

	check := func(name string, fn func()) {
		t.Helper()
		// Warm up sync.Pool (e.g., AVX2 scratch pool) before measuring steady-state allocs.
		fn()
		allocs := testing.AllocsPerRun(50, fn)
		if allocs != 0 {
			t.Errorf("%s allocated %.1f times/op, want 0", name, allocs)
		}
	}

	check("Hash16.Add(64B)", func() { h16a.Add(item64) })
	check("Hash16.Add(64KiB)", func() { h16a.Add(item64KiB) })
	check("Hash16.AddString(64B)", func() { h16a.AddString(str64) })
	check("Hash16.AddString(64KiB)", func() { h16a.AddString(str64KiB) })
	check("Hash16.AddHash", func() { h16a.AddHash(ih) })
	check("Hash16.Remove(64B)", func() { h16a.Remove(item64) })
	check("Hash16.RemoveString(64B)", func() { h16a.RemoveString(str64) })
	check("Hash16.RemoveHash", func() { h16a.RemoveHash(ih) })
	check("Hash16.AddWeighted(5)", func() { h16a.AddWeighted(item64, 5) })
	check("Hash16.AddHashWeighted(5)", func() { h16a.AddHashWeighted(ih, 5) })
	check("Hash16.Combine", func() { h16a.Combine(h16b) })
	check("Hash16.Subtract", func() { h16a.Subtract(h16b) })
	check("Hash16.Checksum", func() { _ = h16a.Checksum() })
	check("Hash16.Equal", func() { _ = h16a.Equal(h16b) })

	check("Hash32.Add(64B)", func() { h32a.Add(item64) })
	check("Hash32.Add(64KiB)", func() { h32a.Add(item64KiB) })
	check("Hash32.AddString(64B)", func() { h32a.AddString(str64) })
	check("Hash32.AddString(64KiB)", func() { h32a.AddString(str64KiB) })
	check("Hash32.AddHash", func() { h32a.AddHash(ih) })
	check("Hash32.Remove(64B)", func() { h32a.Remove(item64) })
	check("Hash32.RemoveString(64B)", func() { h32a.RemoveString(str64) })
	check("Hash32.RemoveHash", func() { h32a.RemoveHash(ih) })
	check("Hash32.AddWeighted(5)", func() { h32a.AddWeighted(item64, 5) })
	check("Hash32.AddHashWeighted(5)", func() { h32a.AddHashWeighted(ih, 5) })
	check("Hash32.Combine", func() { h32a.Combine(h32b) })
	check("Hash32.Subtract", func() { h32a.Subtract(h32b) })
	check("Hash32.Checksum", func() { _ = h32a.Checksum() })
	check("Hash32.Equal", func() { _ = h32a.Equal(h32b) })
}

func makeTestBytes(n int, seed byte) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(i*31+int(seed)*17) ^ byte(i>>8)
	}
	return b
}

func BenchmarkHash16Add(b *testing.B) {
	item := makeTestBytes(64, 1)
	h := New16("bench-16")
	b.ReportAllocs()
	for b.Loop() {
		h.Add(item)
	}
}

func BenchmarkHash16AddWeighted(b *testing.B) {
	item := makeTestBytes(64, 1)
	h := New16("bench-16")
	b.ReportAllocs()
	for b.Loop() {
		h.AddWeighted(item, 7)
	}
}

func BenchmarkHash16Combine(b *testing.B) {
	a := New16("bench-16")
	other := New16("bench-16")
	other.Add(makeTestBytes(64, 2))
	b.ReportAllocs()
	for b.Loop() {
		a.Combine(other)
	}
}

func BenchmarkHash16Checksum(b *testing.B) {
	h := New16("bench-16")
	h.Add(makeTestBytes(64, 1))
	b.ReportAllocs()
	var sink [32]byte
	for b.Loop() {
		sink = h.Checksum()
	}
	_ = sink
}

func BenchmarkHash32Add(b *testing.B) {
	item := makeTestBytes(64, 1)
	h := New32("bench-32")
	b.ReportAllocs()
	for b.Loop() {
		h.Add(item)
	}
}

func BenchmarkHash32AddWeighted(b *testing.B) {
	item := makeTestBytes(64, 1)
	h := New32("bench-32")
	b.ReportAllocs()
	for b.Loop() {
		h.AddWeighted(item, 7)
	}
}

func BenchmarkHash32Combine(b *testing.B) {
	a := New32("bench-32")
	other := New32("bench-32")
	other.Add(makeTestBytes(64, 2))
	b.ReportAllocs()
	for b.Loop() {
		a.Combine(other)
	}
}

func BenchmarkHash32Checksum(b *testing.B) {
	h := New32("bench-32")
	h.Add(makeTestBytes(64, 1))
	b.ReportAllocs()
	var sink [32]byte
	for b.Loop() {
		sink = h.Checksum()
	}
	_ = sink
}
