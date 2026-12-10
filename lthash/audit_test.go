// SPDX-License-Identifier: Apache-2.0 OR MIT

package lthash

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/0xCarbon/blake3"
)

func fillState16(pattern ...uint16) [stateSize]byte {
	var s [stateSize]byte
	for i := range stateSize / 2 {
		binary.LittleEndian.PutUint16(s[2*i:], pattern[i%len(pattern)])
	}
	return s
}

func fillState32(pattern ...uint32) [stateSize]byte {
	var s [stateSize]byte
	for i := range stateSize / 4 {
		binary.LittleEndian.PutUint32(s[4*i:], pattern[i%len(pattern)])
	}
	return s
}

func assertPanicsWith(t *testing.T, name, wantSubstr string, fn func()) {
	t.Helper()
	defer func() {
		r := recover()
		if r == nil {
			t.Fatalf("%s did not panic (want %q)", name, wantSubstr)
		}
		if wantSubstr != "" {
			if msg, ok := r.(string); !ok || !strings.Contains(msg, wantSubstr) {
				t.Fatalf("%s panicked with %v (%T), want string containing %q", name, r, r, wantSubstr)
			}
		}
	}()
	fn()
}

func TestExtremeWeightArithmetic(t *testing.T) {
	weights := []int64{
		0, 1, -1, 2, -2,
		65535, 65536, -65535, -65536, 65537, -65537,
		(1 << 31) - 1, -(1 << 31), 1 << 31,
		(1 << 32) - 1, 1 << 32, -(1 << 32), (1 << 32) + 1, -(1 << 32) - 1,
		math.MaxInt64, math.MinInt64,
		math.MaxInt64 - 1, math.MinInt64 + 1, math.MinInt64 + 2,
	}

	var key [32]byte
	for i := range key {
		key[i] = byte(0x31 + i*5)
	}
	item := []byte("adversarial-extreme-weight-item")

	// Reference XOF expansion for both context-derived and keyed modes.
	runHash16 := func(name string, ctor func() *Hash16) {
		t.Helper()
		base := ctor()
		var expanded [stateSize]byte
		base.core.expandItem(&expanded, item)

		ih := base.NewItemHasher()
		_, _ = ih.Write(item)

		add1 := ctor()
		add1.Add(item)
		rem1 := ctor()
		rem1.Remove(item)
		empty := ctor()

		// Non-zero adversarial starting state to verify wraparound from non-zero lanes.
		initState := fillState16(0xffff, 0x0000, 0x8000, 0x7fff, 0xfffe, 0x0001)

		for _, w := range weights {
			var want [stateSize]byte
			naiveMulAdd16(&want, &expanded, uint16(w))

			// Single-shot AddWeighted from empty state.
			h := ctor()
			h.AddWeighted(item, w)
			if h.core.state != want {
				t.Fatalf("%s AddWeighted(%d) != naiveMulAdd16(uint16=%#x)", name, w, uint16(w))
			}

			// Streaming AddHashWeighted from empty state.
			hh := ctor()
			hh.AddHashWeighted(ih, w)
			if hh.core.state != want {
				t.Fatalf("%s AddHashWeighted(%d) != naiveMulAdd16(uint16=%#x)", name, w, uint16(w))
			}

			// Serial AddWeightedBatch (<64 items).
			hb := ctor()
			hb.AddWeightedBatch([]WeightedItem{{Data: item, Weight: w}})
			if hb.core.state != want {
				t.Fatalf("%s serial AddWeightedBatch(%d) mismatch", name, w)
			}

			// Exact algebraic identities for special values mod 2^16.
			switch w {
			case 0, 65536, -65536, -(1 << 31), 1 << 31, 1 << 32, -(1 << 32), math.MinInt64:
				if !h.Equal(empty) {
					t.Fatalf("%s AddWeighted(%d) must be zero mod 2^16", name, w)
				}
			case 1, -65535, 65537, (1 << 32) + 1, math.MinInt64 + 1:
				if !h.Equal(add1) {
					t.Fatalf("%s AddWeighted(%d) must equal Add", name, w)
				}
			case -1, 65535, -65537, (1 << 31) - 1, (1 << 32) - 1, -(1 << 32) - 1, math.MaxInt64:
				if !h.Equal(rem1) {
					t.Fatalf("%s AddWeighted(%d) must equal Remove", name, w)
				}
			}

			// Cancellation: AddWeighted(w) + AddWeighted(-w) == 0 (even for MinInt64 where -MinInt64 == MinInt64 ≡ 0).
			hc := h.Clone()
			hc.AddWeighted(item, -w)
			if !hc.Equal(empty) {
				t.Fatalf("%s AddWeighted(%d) + AddWeighted(%d) != 0", name, w, -w)
			}

			// Starting from non-zero adversarial state.
			wantAdv := initState
			naiveMulAdd16(&wantAdv, &expanded, uint16(w))
			hAdv := ctor()
			hAdv.core.state = initState
			hAdv.AddWeighted(item, w)
			if hAdv.core.state != wantAdv {
				t.Fatalf("%s adversarial-init AddWeighted(%d) mismatch", name, w)
			}
		}

		// Homomorphic additivity: AddWeighted(a) then AddWeighted(b) == AddWeighted(a+b),
		// including wrapping int64 sums like MaxInt64 + 1 == MinInt64.
		for _, a := range weights {
			for _, b := range weights {
				hPair := ctor()
				hPair.AddWeighted(item, a)
				hPair.AddWeighted(item, b)

				hSum := ctor()
				hSum.AddWeighted(item, a+b)

				if !hPair.Equal(hSum) {
					t.Fatalf("%s AddWeighted(%d)+AddWeighted(%d) != AddWeighted(%d)", name, a, b, a+b)
				}
			}
		}

		// Parallel AddWeightedBatch (both static and dynamic work-stealing) with every extreme weight.
		for _, tc := range []struct {
			label      string
			count      int
			maxThreads int
		}{
			{"static-parallel", 72, 4},
			{"dynamic-parallel", 260, 4}, // 260/(16*4) == 4 >= 4 -> dynamic
		} {
			batch := make([]WeightedItem, tc.count)
			var wantState [stateSize]byte
			for i := range tc.count {
				w := weights[i%len(weights)]
				batch[i] = WeightedItem{Data: item, Weight: w}
				naiveMulAdd16(&wantState, &expanded, uint16(w))
			}
			h := ctor()
			h.SetMaxThreads(tc.maxThreads)
			h.AddWeightedBatch(batch)
			if h.core.state != wantState {
				t.Fatalf("%s %s AddWeightedBatch mismatch", name, tc.label)
			}
		}
	}

	runHash32 := func(name string, ctor func() *Hash32) {
		t.Helper()
		base := ctor()
		var expanded [stateSize]byte
		base.core.expandItem(&expanded, item)

		ih := base.NewItemHasher()
		_, _ = ih.Write(item)

		add1 := ctor()
		add1.Add(item)
		rem1 := ctor()
		rem1.Remove(item)
		empty := ctor()

		initState := fillState32(0xffffffff, 0x00000000, 0x80000000, 0x7fffffff, 0xfffffffe, 0x00000001)

		for _, w := range weights {
			var want [stateSize]byte
			naiveMulAdd32(&want, &expanded, uint32(w))

			h := ctor()
			h.AddWeighted(item, w)
			if h.core.state != want {
				t.Fatalf("%s AddWeighted(%d) != naiveMulAdd32(uint32=%#x)", name, w, uint32(w))
			}

			hh := ctor()
			hh.AddHashWeighted(ih, w)
			if hh.core.state != want {
				t.Fatalf("%s AddHashWeighted(%d) != naiveMulAdd32(uint32=%#x)", name, w, uint32(w))
			}

			hb := ctor()
			hb.AddWeightedBatch([]WeightedItem{{Data: item, Weight: w}})
			if hb.core.state != want {
				t.Fatalf("%s serial AddWeightedBatch(%d) mismatch", name, w)
			}

			switch w {
			case 0, 1 << 32, -(1 << 32), math.MinInt64:
				if !h.Equal(empty) {
					t.Fatalf("%s AddWeighted(%d) must be zero mod 2^32", name, w)
				}
			case 1, (1 << 32) + 1, math.MinInt64 + 1:
				if !h.Equal(add1) {
					t.Fatalf("%s AddWeighted(%d) must equal Add", name, w)
				}
			case -1, (1 << 32) - 1, -(1 << 32) - 1, math.MaxInt64:
				if !h.Equal(rem1) {
					t.Fatalf("%s AddWeighted(%d) must equal Remove", name, w)
				}
			}

			hc := h.Clone()
			hc.AddWeighted(item, -w)
			if !hc.Equal(empty) {
				t.Fatalf("%s AddWeighted(%d) + AddWeighted(%d) != 0", name, w, -w)
			}

			wantAdv := initState
			naiveMulAdd32(&wantAdv, &expanded, uint32(w))
			hAdv := ctor()
			hAdv.core.state = initState
			hAdv.AddWeighted(item, w)
			if hAdv.core.state != wantAdv {
				t.Fatalf("%s adversarial-init AddWeighted(%d) mismatch", name, w)
			}
		}

		for _, a := range weights {
			for _, b := range weights {
				hPair := ctor()
				hPair.AddWeighted(item, a)
				hPair.AddWeighted(item, b)

				hSum := ctor()
				hSum.AddWeighted(item, a+b)

				if !hPair.Equal(hSum) {
					t.Fatalf("%s AddWeighted(%d)+AddWeighted(%d) != AddWeighted(%d)", name, a, b, a+b)
				}
			}
		}

		for _, tc := range []struct {
			label      string
			count      int
			maxThreads int
		}{
			{"static-parallel", 72, 4},
			{"dynamic-parallel", 260, 4},
		} {
			batch := make([]WeightedItem, tc.count)
			var wantState [stateSize]byte
			for i := range tc.count {
				w := weights[i%len(weights)]
				batch[i] = WeightedItem{Data: item, Weight: w}
				naiveMulAdd32(&wantState, &expanded, uint32(w))
			}
			h := ctor()
			h.SetMaxThreads(tc.maxThreads)
			h.AddWeightedBatch(batch)
			if h.core.state != wantState {
				t.Fatalf("%s %s AddWeightedBatch mismatch", name, tc.label)
			}
		}
	}

	runHash16("New16", func() *Hash16 { return New16("audit-weights-16") })
	runHash16("NewKeyed16", func() *Hash16 { return NewKeyed16(&key) })
	runHash32("New32", func() *Hash32 { return New32("audit-weights-32") })
	runHash32("NewKeyed32", func() *Hash32 { return NewKeyed32(&key) })
}

func TestCrossLaneCarryIsolationAndAdversarialStates(t *testing.T) {
	// 1. Exhaustive single-lane carry & borrow isolation across EVERY adjacent
	//    lane boundary in [0, 1023] (uint16) and [0, 511] (uint32).
	for lane := range stateSize/2 - 1 {
		var dst, src [stateSize]byte
		binary.LittleEndian.PutUint16(dst[2*lane:], 0xffff)
		binary.LittleEndian.PutUint16(src[2*lane:], 0x0001)

		dSimd, dGen := dst, dst
		add16(&dSimd, &src)
		add16Generic(&dGen, &src)
		if dSimd != ([stateSize]byte{}) || dGen != ([stateSize]byte{}) {
			t.Fatalf("add16 carry leaked out of lane %d", lane)
		}

		// Borrow isolation: lane = 0x0000, lane+1 = 0x0001; subtract 1 from lane.
		var bDst, bSrc, want [stateSize]byte
		binary.LittleEndian.PutUint16(bDst[2*(lane+1):], 0x0001)
		binary.LittleEndian.PutUint16(bSrc[2*lane:], 0x0001)
		binary.LittleEndian.PutUint16(want[2*lane:], 0xffff)
		binary.LittleEndian.PutUint16(want[2*(lane+1):], 0x0001)

		dSimd, dGen = bDst, bDst
		sub16(&dSimd, &bSrc)
		sub16Generic(&dGen, &bSrc)
		if dSimd != want || dGen != want {
			t.Fatalf("sub16 borrow leaked from lane %d into lane %d", lane, lane+1)
		}

		// MulAdd carry isolation: lane = 0xffff + 0xffff*0xffff = 0xffff + 0x0001 = 0x0000 (mod 2^16).
		var mDst, mSrc [stateSize]byte
		binary.LittleEndian.PutUint16(mDst[2*lane:], 0xffff)
		binary.LittleEndian.PutUint16(mSrc[2*lane:], 0xffff)
		dSimd, dGen = mDst, mDst
		mulAdd16(&dSimd, &mSrc, 0xffff)
		mulAdd16Generic(&dGen, &mSrc, 0xffff)
		if dSimd != ([stateSize]byte{}) || dGen != ([stateSize]byte{}) {
			t.Fatalf("mulAdd16 carry leaked out of lane %d", lane)
		}
	}

	for lane := range stateSize/4 - 1 {
		var dst, src [stateSize]byte
		binary.LittleEndian.PutUint32(dst[4*lane:], 0xffffffff)
		binary.LittleEndian.PutUint32(src[4*lane:], 0x00000001)

		dSimd, dGen := dst, dst
		add32(&dSimd, &src)
		add32Generic(&dGen, &src)
		if dSimd != ([stateSize]byte{}) || dGen != ([stateSize]byte{}) {
			t.Fatalf("add32 carry leaked out of lane %d", lane)
		}

		var bDst, bSrc, want [stateSize]byte
		binary.LittleEndian.PutUint32(bDst[4*(lane+1):], 0x00000001)
		binary.LittleEndian.PutUint32(bSrc[4*lane:], 0x00000001)
		binary.LittleEndian.PutUint32(want[4*lane:], 0xffffffff)
		binary.LittleEndian.PutUint32(want[4*(lane+1):], 0x00000001)

		dSimd, dGen = bDst, bDst
		sub32(&dSimd, &bSrc)
		sub32Generic(&dGen, &bSrc)
		if dSimd != want || dGen != want {
			t.Fatalf("sub32 borrow leaked from lane %d into lane %d", lane, lane+1)
		}

		var mDst, mSrc [stateSize]byte
		binary.LittleEndian.PutUint32(mDst[4*lane:], 0xffffffff)
		binary.LittleEndian.PutUint32(mSrc[4*lane:], 0xffffffff)
		dSimd, dGen = mDst, mDst
		mulAdd32(&dSimd, &mSrc, 0xffffffff)
		mulAdd32Generic(&dGen, &mSrc, 0xffffffff)
		if dSimd != ([stateSize]byte{}) || dGen != ([stateSize]byte{}) {
			t.Fatalf("mulAdd32 carry leaked out of lane %d", lane)
		}
	}

	// 2. Adversarial accumulator patterns across Combine, Subtract, Add, Remove,
	//    AddWeighted, and AddBatch/RemoveBatch/AddWeightedBatch.
	patterns16 := [][stateSize]byte{
		fillState16(0xffff),
		fillState16(0xfffe),
		fillState16(0x0000),
		fillState16(0x0001),
		fillState16(0x8000),
		fillState16(0x7fff),
		fillState16(0xffff, 0x0000),
		fillState16(0x0000, 0xffff),
		fillState16(0x8000, 0x7fff),
		fillState16(0x7fff, 0x8000),
	}
	patterns32 := [][stateSize]byte{
		fillState32(0xffffffff),
		fillState32(0xfffffffe),
		fillState32(0x00000000),
		fillState32(0x00000001),
		fillState32(0x80000000),
		fillState32(0x7fffffff),
		fillState32(0xffffffff, 0x00000000),
		fillState32(0x00000000, 0xffffffff),
		fillState32(0x80000000, 0x7fffffff),
		fillState32(0x7fffffff, 0x80000000),
	}

	// Pairwise Combine and Subtract on all adversarial patterns.
	for i, a := range patterns16 {
		for j, b := range patterns16 {
			ha, hb := New16("adv16"), New16("adv16")
			ha.core.state = a
			hb.core.state = b
			ha.Combine(hb)
			want := a
			naiveAdd16(&want, &b)
			if ha.core.state != want {
				t.Fatalf("Hash16.Combine pattern (%d,%d) mismatch", i, j)
			}

			ha.core.state = a
			ha.Subtract(hb)
			want = a
			naiveSub16(&want, &b)
			if ha.core.state != want {
				t.Fatalf("Hash16.Subtract pattern (%d,%d) mismatch", i, j)
			}
		}
	}

	for i, a := range patterns32 {
		for j, b := range patterns32 {
			ha, hb := New32("adv32"), New32("adv32")
			ha.core.state = a
			hb.core.state = b
			ha.Combine(hb)
			want := a
			naiveAdd32(&want, &b)
			if ha.core.state != want {
				t.Fatalf("Hash32.Combine pattern (%d,%d) mismatch", i, j)
			}

			ha.core.state = a
			ha.Subtract(hb)
			want = a
			naiveSub32(&want, &b)
			if ha.core.state != want {
				t.Fatalf("Hash32.Subtract pattern (%d,%d) mismatch", i, j)
			}
		}
	}

	// Adversarial starting state through fused Core XOF accumulation (Add, Remove,
	// AddWeighted) and parallel batch APIs (AddBatch, RemoveBatch, AddWeightedBatch).
	item := []byte("carry-test-payload")
	batchItems := make([][]byte, 72)
	weightedItems := make([]WeightedItem, 72)
	for i := range batchItems {
		batchItems[i] = []byte{byte(i), byte(i * 3), byte(i ^ 0xaa)}
		weightedItems[i] = WeightedItem{Data: batchItems[i], Weight: int64(i) - 36}
	}

	ref16 := New16("adv-ops-16")
	var expItem16 [stateSize]byte
	ref16.core.expandItem(&expItem16, item)
	batchDelta16 := New16("adv-ops-16")
	for _, it := range batchItems {
		batchDelta16.Add(it)
	}
	wBatchDelta16 := New16("adv-ops-16")
	for _, it := range weightedItems {
		wBatchDelta16.AddWeighted(it.Data, it.Weight)
	}

	for idx, pat := range patterns16 {
		h := New16("adv-ops-16")
		h.core.state = pat
		h.Add(item)
		want := pat
		naiveAdd16(&want, &expItem16)
		if h.core.state != want {
			t.Fatalf("Hash16.Add from adversarial pattern %d mismatch", idx)
		}

		h.core.state = pat
		h.Remove(item)
		want = pat
		naiveSub16(&want, &expItem16)
		if h.core.state != want {
			t.Fatalf("Hash16.Remove from adversarial pattern %d mismatch", idx)
		}

		h.core.state = pat
		h.AddWeighted(item, 0x7fff)
		want = pat
		naiveMulAdd16(&want, &expItem16, 0x7fff)
		if h.core.state != want {
			t.Fatalf("Hash16.AddWeighted from adversarial pattern %d mismatch", idx)
		}

		h.core.state = pat
		h.AddBatch(batchItems)
		want = pat
		naiveAdd16(&want, &batchDelta16.core.state)
		if h.core.state != want {
			t.Fatalf("Hash16.AddBatch from adversarial pattern %d mismatch", idx)
		}

		h.core.state = pat
		h.RemoveBatch(batchItems)
		want = pat
		naiveSub16(&want, &batchDelta16.core.state)
		if h.core.state != want {
			t.Fatalf("Hash16.RemoveBatch from adversarial pattern %d mismatch", idx)
		}

		h.core.state = pat
		h.AddWeightedBatch(weightedItems)
		want = pat
		naiveAdd16(&want, &wBatchDelta16.core.state)
		if h.core.state != want {
			t.Fatalf("Hash16.AddWeightedBatch from adversarial pattern %d mismatch", idx)
		}
	}

	ref32 := New32("adv-ops-32")
	var expItem32 [stateSize]byte
	ref32.core.expandItem(&expItem32, item)
	batchDelta32 := New32("adv-ops-32")
	for _, it := range batchItems {
		batchDelta32.Add(it)
	}
	wBatchDelta32 := New32("adv-ops-32")
	for _, it := range weightedItems {
		wBatchDelta32.AddWeighted(it.Data, it.Weight)
	}

	for idx, pat := range patterns32 {
		h := New32("adv-ops-32")
		h.core.state = pat
		h.Add(item)
		want := pat
		naiveAdd32(&want, &expItem32)
		if h.core.state != want {
			t.Fatalf("Hash32.Add from adversarial pattern %d mismatch", idx)
		}

		h.core.state = pat
		h.Remove(item)
		want = pat
		naiveSub32(&want, &expItem32)
		if h.core.state != want {
			t.Fatalf("Hash32.Remove from adversarial pattern %d mismatch", idx)
		}

		h.core.state = pat
		h.AddWeighted(item, 0x7fffffff)
		want = pat
		naiveMulAdd32(&want, &expItem32, 0x7fffffff)
		if h.core.state != want {
			t.Fatalf("Hash32.AddWeighted from adversarial pattern %d mismatch", idx)
		}

		h.core.state = pat
		h.AddBatch(batchItems)
		want = pat
		naiveAdd32(&want, &batchDelta32.core.state)
		if h.core.state != want {
			t.Fatalf("Hash32.AddBatch from adversarial pattern %d mismatch", idx)
		}

		h.core.state = pat
		h.RemoveBatch(batchItems)
		want = pat
		naiveSub32(&want, &batchDelta32.core.state)
		if h.core.state != want {
			t.Fatalf("Hash32.RemoveBatch from adversarial pattern %d mismatch", idx)
		}

		h.core.state = pat
		h.AddWeightedBatch(weightedItems)
		want = pat
		naiveAdd32(&want, &wBatchDelta32.core.state)
		if h.core.state != want {
			t.Fatalf("Hash32.AddWeightedBatch from adversarial pattern %d mismatch", idx)
		}
	}

	// 3. Explicit little-endian wire layout verification (host-endian independent).
	var leA, leB [stateSize]byte
	// Lane 0 = 0x1234 -> bytes [0x34, 0x12]; Lane 1 = 0xABCD -> bytes [0xCD, 0xAB]
	leA[0], leA[1] = 0x34, 0x12
	leA[2], leA[3] = 0xcd, 0xab
	leB[0], leB[1] = 0xcc, 0xed // 0xEDCC; 0x1234 + 0xEDCC = 0x10000 -> 0x0000 mod 2^16
	leB[2], leB[3] = 0x01, 0x00 // 0x0001; 0xABCD + 0x0001 = 0xABCE -> [0xCE, 0xAB]
	add16(&leA, &leB)
	if leA[0] != 0x00 || leA[1] != 0x00 || leA[2] != 0xce || leA[3] != 0xab {
		t.Fatalf("add16 LE lane bytes = %x, want 0000ceab", leA[:4])
	}

	var le32A, le32B [stateSize]byte
	le32A[0], le32A[1], le32A[2], le32A[3] = 0x78, 0x56, 0x34, 0x12 // 0x12345678
	le32A[4], le32A[5], le32A[6], le32A[7] = 0x01, 0x00, 0x00, 0x00 // 0x00000001
	le32B[0], le32B[1], le32B[2], le32B[3] = 0x88, 0xa9, 0xcb, 0xed // 0xEDCBA988 -> wraps to 0
	le32B[4], le32B[5], le32B[6], le32B[7] = 0x02, 0x00, 0x00, 0x00 // -> 0x00000003
	add32(&le32A, &le32B)
	if !bytes.Equal(le32A[:8], []byte{0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00}) {
		t.Fatalf("add32 LE lane bytes = %x, want 0000000003000000", le32A[:8])
	}
}

func TestSelfAliasingNilAndReceiverEdgeCases(t *testing.T) {
	// 1. Self-aliasing Combine(h) & Subtract(h) on adversarial states.
	adv16 := fillState16(0xffff, 0x8000, 0x7fff, 0x0001, 0x0000, 0xfffe)
	h16 := New16("self-alias-16")
	h16.core.state = adv16
	h16.Combine(h16)
	want16 := adv16
	naiveAdd16(&want16, &adv16)
	if h16.core.state != want16 {
		t.Fatal("Hash16 self-aliased Combine on adversarial state mismatch")
	}
	h16.Subtract(h16)
	if !h16.Equal(New16("self-alias-16")) {
		t.Fatal("Hash16 self-aliased Subtract did not zero state")
	}
	// Verify raw sub16 kernel self-aliasing directly (bypassing h == other fast path).
	rawSub16 := adv16
	sub16(&rawSub16, &rawSub16)
	if rawSub16 != ([stateSize]byte{}) {
		t.Fatal("raw self-aliased sub16 did not zero adversarial state")
	}

	adv32 := fillState32(0xffffffff, 0x80000000, 0x7fffffff, 0x00000001, 0x00000000, 0xfffffffe)
	h32 := New32("self-alias-32")
	h32.core.state = adv32
	h32.Combine(h32)
	want32 := adv32
	naiveAdd32(&want32, &adv32)
	if h32.core.state != want32 {
		t.Fatal("Hash32 self-aliased Combine on adversarial state mismatch")
	}
	h32.Subtract(h32)
	if !h32.Equal(New32("self-alias-32")) {
		t.Fatal("Hash32 self-aliased Subtract did not zero state")
	}
	rawSub32 := adv32
	sub32(&rawSub32, &rawSub32)
	if rawSub32 != ([stateSize]byte{}) {
		t.Fatal("raw self-aliased sub32 did not zero adversarial state")
	}

	// 2. Nil argument consistency across Combine, Subtract, AddHash, RemoveHash, AddHashWeighted.
	h16.Add([]byte("keep"))
	snap16 := h16.Clone()
	h16.Combine(nil)
	h16.Subtract(nil)
	(*Hash16)(nil).Combine(nil)
	(*Hash16)(nil).Subtract(nil)
	if !h16.Equal(snap16) {
		t.Fatal("Hash16 Combine/Subtract(nil) mutated state")
	}

	h32.Add([]byte("keep"))
	snap32 := h32.Clone()
	h32.Combine(nil)
	h32.Subtract(nil)
	(*Hash32)(nil).Combine(nil)
	(*Hash32)(nil).Subtract(nil)
	if !h32.Equal(snap32) {
		t.Fatal("Hash32 Combine/Subtract(nil) mutated state")
	}

	// NewKeyed16(nil) / NewKeyed32(nil) panic with "lthash: nil key".
	assertPanicsWith(t, "NewKeyed16(nil)", "nil key", func() { _ = NewKeyed16(nil) })
	assertPanicsWith(t, "NewKeyed32(nil)", "nil key", func() { _ = NewKeyed32(nil) })

	// AddHash(nil), RemoveHash(nil), and AddHashWeighted(nil, w) MUST consistently
	// panic with "lthash: nil item hasher" for EVERY weight including 0 and modular zeros.
	assertPanicsWith(t, "Hash16.AddHash(nil)", "nil item hasher", func() { h16.AddHash(nil) })
	assertPanicsWith(t, "Hash16.RemoveHash(nil)", "nil item hasher", func() { h16.RemoveHash(nil) })
	assertPanicsWith(t, "Hash32.AddHash(nil)", "nil item hasher", func() { h32.AddHash(nil) })
	assertPanicsWith(t, "Hash32.RemoveHash(nil)", "nil item hasher", func() { h32.RemoveHash(nil) })
	for _, w := range []int64{0, 1, -1, 2, 65536, -65536, 1 << 32, -(1 << 32), math.MinInt64, math.MaxInt64} {
		assertPanicsWith(t, "Hash16.AddHashWeighted(nil)", "nil item hasher", func() { h16.AddHashWeighted(nil, w) })
		assertPanicsWith(t, "Hash32.AddHashWeighted(nil)", "nil item hasher", func() { h32.AddHashWeighted(nil, w) })
	}
	if !h16.Equal(snap16) || !h32.Equal(snap32) {
		t.Fatal("panicking AddHash/RemoveHash/AddHashWeighted(nil) mutated receiver")
	}

	// 3. Equal self/nil edge cases (empty and non-empty).
	if !h16.Equal(h16) || h16.Equal(nil) || (*Hash16)(nil).Equal(h16) || !(*Hash16)(nil).Equal(nil) {
		t.Fatal("Hash16.Equal edge case failed")
	}
	if !New16("empty").Equal(New16("empty")) {
		t.Fatal("empty Hash16.Equal self failed")
	}
	if !h32.Equal(h32) || h32.Equal(nil) || (*Hash32)(nil).Equal(h32) || !(*Hash32)(nil).Equal(nil) {
		t.Fatal("Hash32.Equal edge case failed")
	}
	if !New32("empty").Equal(New32("empty")) {
		t.Fatal("empty Hash32.Equal self failed")
	}

	// 4. Clone mutation isolation, Reset preservation, Checksum idempotence, and key-copy isolation.
	var key [32]byte
	for i := range key {
		key[i] = byte(0x70 + i)
	}
	keyCopy := key
	k16 := NewKeyed16(&key)
	k32 := NewKeyed32(&key)
	// Wipe caller's key buffer immediately after construction.
	clear(key[:])

	k16.SetMaxThreads(3)
	k16.Add([]byte("alpha"))
	c1 := k16.Checksum()
	c2 := k16.Checksum()
	cp16 := k16.Clone()
	if c1 != c2 || c1 != cp16.Checksum() {
		t.Fatal("Hash16.Checksum is not idempotent or differs from Clone")
	}
	// Mutate clone in every way; original must stay untouched.
	cp16.SetMaxThreads(1)
	cp16.Add([]byte("beta"))
	cp16.Reset()
	if k16.core.maxThreads != 3 || k16.Checksum() != c1 {
		t.Fatal("Hash16 Clone mutation leaked to original")
	}
	// Reset preserves key + maxThreads while clearing state.
	k16.Reset()
	refK16 := NewKeyed16(&keyCopy)
	if k16.core.maxThreads != 3 || !k16.Equal(refK16) || k16.Checksum() != refK16.Checksum() {
		t.Fatal("Hash16.Reset did not preserve key/maxThreads or clear state")
	}
	k16.Add([]byte("after-reset"))
	refK16.Add([]byte("after-reset"))
	if !k16.Equal(refK16) || k16.Checksum() != refK16.Checksum() {
		t.Fatal("Hash16 key was affected by caller key mutation or Reset")
	}

	k32.SetMaxThreads(3)
	k32.Add([]byte("alpha"))
	c32a := k32.Checksum()
	c32b := k32.Checksum()
	cp32 := k32.Clone()
	if c32a != c32b || c32a != cp32.Checksum() {
		t.Fatal("Hash32.Checksum is not idempotent or differs from Clone")
	}
	cp32.SetMaxThreads(1)
	cp32.Add([]byte("beta"))
	cp32.Reset()
	if k32.core.maxThreads != 3 || k32.Checksum() != c32a {
		t.Fatal("Hash32 Clone mutation leaked to original")
	}
	k32.Reset()
	refK32 := NewKeyed32(&keyCopy)
	if k32.core.maxThreads != 3 || !k32.Equal(refK32) || k32.Checksum() != refK32.Checksum() {
		t.Fatal("Hash32.Reset did not preserve key/maxThreads or clear state")
	}
	k32.Add([]byte("after-reset"))
	refK32.Add([]byte("after-reset"))
	if !k32.Equal(refK32) || k32.Checksum() != refK32.Checksum() {
		t.Fatal("Hash32 key was affected by caller key mutation or Reset")
	}
}

func TestDomainSeparationAndWireFormatAdversarial(t *testing.T) {
	var zeroKey, key [32]byte
	copy(key[:], "0123456789abcdef0123456789abcdef")

	item1 := []byte("domain-sep-item-1")
	item2 := []byte("domain-sep-item-2")

	// 1. Zero collisions across ALL domain pairs — empty, 1 item, and 2 items.
	for _, stage := range []string{"empty", "one-item", "two-items"} {
		seen := make(map[[32]byte]string)
		record := func(name string, d [32]byte) {
			t.Helper()
			if prev, ok := seen[d]; ok {
				t.Fatalf("stage=%s checksum collision between %q and %q", stage, prev, name)
			}
			seen[d] = name
		}

		apply16 := func(h *Hash16) *Hash16 {
			if stage == "one-item" || stage == "two-items" {
				h.Add(item1)
			}
			if stage == "two-items" {
				h.Add(item2)
			}
			return h
		}
		apply32 := func(h *Hash32) *Hash32 {
			if stage == "one-item" || stage == "two-items" {
				h.Add(item1)
			}
			if stage == "two-items" {
				h.Add(item2)
			}
			return h
		}

		for _, ctx := range []string{"", "a", "a\x00b", string(key[:]), strings.Repeat("x", 100), strings.Repeat("y", 1100)} {
			h16 := apply16(New16(ctx))
			h32 := apply32(New32(ctx))
			record("New16("+ctx+")", h16.Checksum())
			record("New32("+ctx+")", h32.Checksum())
		}
		zk16 := apply16(NewKeyed16(&zeroKey))
		zk32 := apply32(NewKeyed32(&zeroKey))
		k16 := apply16(NewKeyed16(&key))
		k32 := apply32(NewKeyed32(&key))
		record("NewKeyed16(zero)", zk16.Checksum())
		record("NewKeyed32(zero)", zk32.Checksum())
		record("NewKeyed16(key)", k16.Checksum())
		record("NewKeyed32(key)", k32.Checksum())

		// Non-empty item-expansion states must also differ between derive-key and keyed modes.
		if stage != "empty" {
			if apply16(New16("")).Equal(zk16) {
				t.Fatalf("stage=%s New16('') state collided with NewKeyed16(zero)", stage)
			}
			if apply16(New16(string(key[:]))).Equal(k16) {
				t.Fatalf("stage=%s New16(key) state collided with NewKeyed16(key)", stage)
			}
			if apply32(New32("")).Equal(zk32) {
				t.Fatalf("stage=%s New32('') state collided with NewKeyed32(zero)", stage)
			}
			if apply32(New32(string(key[:]))).Equal(k32) {
				t.Fatalf("stage=%s New32(key) state collided with NewKeyed32(key)", stage)
			}
		}
	}

	// 2. Exact chunk-boundary verification for deriveContextCVParts (len(prefix)+len(ctx) at 64, 65, 1024, 1025, 2048, 2049).
	prefixLen := len(checksumCtxPrefix16)
	for _, total := range []int{prefixLen, 63, 64, 65, 1023, 1024, 1025, 2047, 2048, 2049} {
		ctx := strings.Repeat("Z", total-prefixLen)
		h16 := New16(ctx)
		h16.Add(item1)
		var want16 [32]byte
		blake3.DeriveKey(want16[:], checksumCtxPrefix16+ctx, h16.core.state[:])
		if h16.Checksum() != want16 {
			t.Fatalf("Hash16 deriveContextCVParts mismatch at total=%d", total)
		}

		h32 := New32(ctx)
		h32.Add(item1)
		var want32 [32]byte
		blake3.DeriveKey(want32[:], checksumCtxPrefix32+ctx, h32.core.state[:])
		if h32.Checksum() != want32 {
			t.Fatalf("Hash32 deriveContextCVParts mismatch at total=%d", total)
		}
	}

	// 3. Secret-free wire format: never leaks secret key OR context string bytes.
	secretCtx := "SUPER-SECRET-CONTEXT-MARKER-9876543210"
	c16 := New16(secretCtx)
	c32 := New32(secretCtx)
	for _, empty := range []bool{true, false} {
		if !empty {
			c16.Add(item1)
			c32.Add(item1)
		}
		w16, err := c16.MarshalBinary()
		if err != nil || len(w16) != encodedSize {
			t.Fatalf("Hash16.MarshalBinary len=%d err=%v", len(w16), err)
		}
		if bytes.Contains(w16, []byte(secretCtx)) {
			t.Fatal("Hash16.MarshalBinary leaked context string bytes")
		}
		w32, err := c32.MarshalBinary()
		if err != nil || len(w32) != encodedSize {
			t.Fatalf("Hash32.MarshalBinary len=%d err=%v", len(w32), err)
		}
		if bytes.Contains(w32, []byte(secretCtx)) {
			t.Fatal("Hash32.MarshalBinary leaked context string bytes")
		}
	}

	// 4. AppendBinary preserves prefix (both reallocation and dirty spare capacity)
	//    and leaves caller slice untouched on error.
	raw16, err := c16.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}
	raw32, err := c32.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}

	dirtyBuf := make([]byte, 8, encodedSize+64)
	for i := range dirtyBuf[:cap(dirtyBuf)] {
		dirtyBuf[:cap(dirtyBuf)][i] = 0xee
	}
	copy(dirtyBuf, "HEAD1234")
	out16, err := c16.AppendBinary(dirtyBuf)
	if err != nil {
		t.Fatalf("Hash16.AppendBinary(dirtyBuf): %v", err)
	}
	if string(out16[:8]) != "HEAD1234" || !bytes.Equal(out16[8:], raw16) {
		t.Fatal("Hash16.AppendBinary corrupted prefix or spare capacity")
	}

	var zero16 Hash16
	prefixCopy := []byte("UNTOUCHED")
	if got, err := zero16.AppendBinary(prefixCopy); !errors.Is(err, errUninitialized) || got != nil || string(prefixCopy) != "UNTOUCHED" {
		t.Fatalf("uninitialized AppendBinary got=%v err=%v prefix=%q", got, err, prefixCopy)
	}

	// 5. Exhaustive UnmarshalBinary error matrix: EVERY truncated length 0..2055,
	//    oversized lengths, flipped magic, bad version, cross/invalid variants,
	//    non-zero reserved bytes — verifying receiver stays UNMODIFIED on every error.
	checkUnmarshalRejects := func(name string, recv16 *Hash16, recv32 *Hash32, bad []byte, wantErr error) {
		t.Helper()
		snap16, sum16 := recv16.Clone(), recv16.Checksum()
		if err := recv16.UnmarshalBinary(bad); !errors.Is(err, wantErr) {
			t.Fatalf("Hash16 %s: err=%v, want %v", name, err, wantErr)
		}
		if !recv16.Equal(snap16) || recv16.Checksum() != sum16 {
			t.Fatalf("Hash16 %s: mutated receiver on error", name)
		}

		snap32, sum32 := recv32.Clone(), recv32.Checksum()
		if err := recv32.UnmarshalBinary(bad); !errors.Is(err, wantErr) {
			t.Fatalf("Hash32 %s: err=%v, want %v", name, err, wantErr)
		}
		if !recv32.Equal(snap32) || recv32.Checksum() != sum32 {
			t.Fatalf("Hash32 %s: mutated receiver on error", name)
		}
	}

	r16 := New16("preserve-me-16")
	r16.Add([]byte("sentinel-16"))
	r16.SetMaxThreads(2)

	r32 := New32("preserve-me-32")
	r32.Add([]byte("sentinel-32"))
	r32.SetMaxThreads(2)

	// Every truncated length 0..2055.
	for l := range encodedSize {
		wantErr := errInvalidData
		if l < len(wireMagic) {
			wantErr = errInvalidMagic
		}
		checkUnmarshalRejects("truncated", r16, r32, raw16[:l], wantErr)
	}
	// Oversized lengths.
	for _, extra := range []int{1, 2, 64, 2056} {
		oversized := append(bytes.Clone(raw16), make([]byte, extra)...)
		checkUnmarshalRejects("oversized", r16, r32, oversized, errInvalidData)
	}
	// Flipped magic and version bytes.
	for i := range len(wireMagic) {
		bad := bytes.Clone(raw16)
		bad[i] ^= 0x01
		checkUnmarshalRejects("magic/version", r16, r32, bad, errInvalidMagic)
	}
	// Invalid variants.
	for _, v := range []byte{0, 1, 8, 64, 255} {
		bad := bytes.Clone(raw16)
		bad[5] = v
		checkUnmarshalRejects("bad-variant", r16, r32, bad, errInvalidVariant)
	}
	// Non-zero reserved bytes (must use each variant's own valid header so the reserved check is reached).
	for _, idx := range []int{6, 7} {
		bad16 := bytes.Clone(raw16)
		bad16[idx] = 0x80
		snap16, sum16 := r16.Clone(), r16.Checksum()
		if err := r16.UnmarshalBinary(bad16); !errors.Is(err, errInvalidData) || !r16.Equal(snap16) || r16.Checksum() != sum16 {
			t.Fatalf("Hash16 reserved[%d] err=%v", idx, err)
		}

		bad32 := bytes.Clone(raw32)
		bad32[idx] = 0x80
		snap32, sum32 := r32.Clone(), r32.Checksum()
		if err := r32.UnmarshalBinary(bad32); !errors.Is(err, errInvalidData) || !r32.Equal(snap32) || r32.Checksum() != sum32 {
			t.Fatalf("Hash32 reserved[%d] err=%v", idx, err)
		}
	}
	// Cross-variant rejection.
	snap16 := r16.Clone()
	if err := r16.UnmarshalBinary(raw32); !errors.Is(err, errInvalidVariant) || !r16.Equal(snap16) {
		t.Fatalf("Hash16 cross-variant err=%v", err)
	}
	snap32 := r32.Clone()
	if err := r32.UnmarshalBinary(raw16); !errors.Is(err, errInvalidVariant) || !r32.Equal(snap32) {
		t.Fatalf("Hash32 cross-variant err=%v", err)
	}
	if r16.core.maxThreads != 2 || r32.core.maxThreads != 2 {
		t.Fatalf("failed UnmarshalBinary altered maxThreads: h16=%d h32=%d", r16.core.maxThreads, r32.core.maxThreads)
	}

	// 6. Wire-slice mutation isolation after UnmarshalBinary and MarshalBinary.
	mutWire := bytes.Clone(raw16)
	dst16 := New16(secretCtx)
	if err := dst16.UnmarshalBinary(mutWire); err != nil {
		t.Fatalf("UnmarshalBinary: %v", err)
	}
	clear(mutWire)
	if !dst16.Equal(c16) || dst16.Checksum() != c16.Checksum() {
		t.Fatal("mutating input slice after UnmarshalBinary affected Hash16")
	}
	savedWire := bytes.Clone(raw16)
	c16.Add([]byte("mutate-after-marshal"))
	if !bytes.Equal(raw16, savedWire) {
		t.Fatal("mutating Hash16 after MarshalBinary affected wire slice")
	}
}

func TestStreamingItemHasherAndParallelBatchAudit(t *testing.T) {
	var key [32]byte
	for i := range key {
		key[i] = byte(0x90 + i)
	}

	// 1. Streaming NewItemHasher multi-chunk parity across boundary sizes up to 131073 B.
	streamSizes := []int{0, 1, 64, 65, 1024, 16384, 131073}
	chunkPlan := []int{0, 1, 7, 31, 64, 0, 1021, 4093, 16381, 65521}
	writeChunked := func(ih *blake3.Hasher, data []byte) {
		pos := 0
		for step := 0; pos < len(data); step++ {
			n := chunkPlan[step%len(chunkPlan)]
			if n == 0 {
				_, _ = ih.Write(nil)
				_, _ = ih.Write([]byte{})
				continue
			}
			end := min(pos+n, len(data))
			_, _ = ih.Write(data[pos:end])
			pos = end
		}
		if len(data) == 0 {
			_, _ = ih.Write(nil)
			_, _ = ih.Write([]byte{})
		}
	}

	for _, sz := range streamSizes {
		data := makeTestBytes(sz, 0x55)

		for _, tc := range []struct {
			name string
			ctor func() *Hash16
		}{
			{"New16", func() *Hash16 { return New16("stream-audit-16") }},
			{"NewKeyed16", func() *Hash16 { return NewKeyed16(&key) }},
		} {
			hSingle := tc.ctor()
			hSingle.Add(data)
			hStream := tc.ctor()
			ih := hStream.NewItemHasher()
			writeChunked(ih, data)
			beforeSum := ih.Sum(nil)
			hStream.AddHash(ih)
			afterSum := ih.Sum(nil)
			if !bytes.Equal(beforeSum, afterSum) {
				t.Fatalf("%s AddHash mutated ih at len=%d", tc.name, sz)
			}
			if !hStream.Equal(hSingle) || hStream.Checksum() != hSingle.Checksum() {
				t.Fatalf("%s AddHash mismatch at len=%d", tc.name, sz)
			}
			hStream.RemoveHash(ih)
			if !hStream.Equal(tc.ctor()) {
				t.Fatalf("%s RemoveHash did not cancel at len=%d", tc.name, sz)
			}
			hW1, hW2 := tc.ctor(), tc.ctor()
			hW1.AddWeighted(data, -7)
			hW2.AddHashWeighted(ih, -7)
			if !hW1.Equal(hW2) {
				t.Fatalf("%s AddHashWeighted(-7) mismatch at len=%d", tc.name, sz)
			}
		}

		for _, tc := range []struct {
			name string
			ctor func() *Hash32
		}{
			{"New32", func() *Hash32 { return New32("stream-audit-32") }},
			{"NewKeyed32", func() *Hash32 { return NewKeyed32(&key) }},
		} {
			hSingle := tc.ctor()
			hSingle.Add(data)
			hStream := tc.ctor()
			ih := hStream.NewItemHasher()
			writeChunked(ih, data)
			hStream.AddHash(ih)
			if !hStream.Equal(hSingle) || hStream.Checksum() != hSingle.Checksum() {
				t.Fatalf("%s AddHash mismatch at len=%d", tc.name, sz)
			}
			hStream.RemoveHash(ih)
			if !hStream.Equal(tc.ctor()) {
				t.Fatalf("%s RemoveHash did not cancel at len=%d", tc.name, sz)
			}
			hW1, hW2 := tc.ctor(), tc.ctor()
			hW1.AddWeighted(data, -7)
			hW2.AddHashWeighted(ih, -7)
			if !hW1.Equal(hW2) {
				t.Fatalf("%s AddHashWeighted(-7) mismatch at len=%d", tc.name, sz)
			}
		}
	}

	// 2. SetMaxThreads propagation to NewItemHasher (verified via zero-alloc serial
	//    Write on a 256 KiB payload that would otherwise spawn parallel workers).
	large256 := makeTestBytes(256*1024, 0x22)
	for _, mt := range []int{-1, 0, 1, 2, 4, 32} {
		h16 := New16("mt-prop-16")
		h16.SetMaxThreads(mt)
		ih16 := h16.NewItemHasher()
		_, _ = ih16.Write(large256)
		h16.AddHash(ih16)
		ref16 := New16("mt-prop-16")
		ref16.Add(large256)
		if !h16.Equal(ref16) {
			t.Fatalf("Hash16 NewItemHasher SetMaxThreads(%d) mismatch", mt)
		}

		h32 := NewKeyed32(&key)
		h32.SetMaxThreads(mt)
		ih32 := h32.NewItemHasher()
		_, _ = ih32.Write(large256)
		h32.AddHash(ih32)
		ref32 := NewKeyed32(&key)
		ref32.Add(large256)
		if !h32.Equal(ref32) {
			t.Fatalf("Hash32 NewItemHasher SetMaxThreads(%d) mismatch", mt)
		}
	}
	if !raceEnabled {
		h16 := New16("mt-prop-alloc-16")
		h16.SetMaxThreads(1)
		ih16 := h16.NewItemHasher()
		allocs16 := testing.AllocsPerRun(5, func() {
			ih16.Reset()
			_, _ = ih16.Write(large256)
		})
		if allocs16 != 0 {
			t.Fatalf("Hash16(mt=1).NewItemHasher().Write(256KiB) allocated %.1f times/op, want 0", allocs16)
		}

		h32 := NewKeyed32(&key)
		h32.SetMaxThreads(1)
		ih32 := h32.NewItemHasher()
		allocs32 := testing.AllocsPerRun(5, func() {
			ih32.Reset()
			_, _ = ih32.Write(large256)
		})
		if allocs32 != 0 {
			t.Fatalf("Hash32(mt=1).NewItemHasher().Write(256KiB) allocated %.1f times/op, want 0", allocs32)
		}
	}

	// 3. AddString / RemoveString parity on keyed mode AND >128 KiB strings.
	for _, sz := range []int{0, 64, 1024, 16384, 131072, 131073} {
		b := makeTestBytes(sz, 0x7a)
		s := string(b)

		k16a, k16b := NewKeyed16(&key), NewKeyed16(&key)
		k16a.Add(b)
		k16b.AddString(s)
		if !k16a.Equal(k16b) {
			t.Fatalf("Keyed Hash16 AddString mismatch at len=%d", sz)
		}
		k16b.RemoveString(s)
		if !k16b.Equal(NewKeyed16(&key)) {
			t.Fatalf("Keyed Hash16 RemoveString failed at len=%d", sz)
		}

		k32a, k32b := NewKeyed32(&key), NewKeyed32(&key)
		k32a.Add(b)
		k32b.AddString(s)
		if !k32a.Equal(k32b) {
			t.Fatalf("Keyed Hash32 AddString mismatch at len=%d", sz)
		}
		k32b.RemoveString(s)
		if !k32b.Equal(NewKeyed32(&key)) {
			t.Fatalf("Keyed Hash32 RemoveString failed at len=%d", sz)
		}
	}

	// 4. Overflow-free batchSplit verification including MaxInt32 and MaxInt.
	for _, tc := range []struct {
		n, workers int
	}{
		{64, 4},
		{65, 4},
		{1000, 16},
		{math.MaxInt32, 32},
		{math.MaxInt32 - 1, 17},
		{math.MaxInt, 64},
	} {
		prev := 0
		for idx := range tc.workers {
			lo := batchSplit(tc.n, idx, tc.workers)
			hi := batchSplit(tc.n, idx+1, tc.workers)
			if lo != prev || hi < lo || hi > tc.n {
				t.Fatalf("batchSplit(%d, %d, %d) produced invalid [%d:%d] (prev=%d)", tc.n, idx, tc.workers, lo, hi, prev)
			}
			prev = hi
		}
		if prev != tc.n {
			t.Fatalf("batchSplit(%d, ..., %d) ended at %d, want %d", tc.n, tc.workers, prev, tc.n)
		}
	}

	// 5. Boundary batch sizes: 0, 1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 255, 256, 1000.
	boundarySizes := []int{0, 1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 255, 256, 1000}
	for _, n := range boundarySizes {
		items := makeBatchItems(n, uint64(n+901))
		weighted := makeWeightedItems(items, uint64(n+902))

		s16, b16 := New16("boundary-16"), New16("boundary-16")
		for _, it := range items {
			s16.Add(it)
		}
		b16.AddBatch(items)
		if !b16.Equal(s16) {
			t.Fatalf("Hash16 AddBatch(%d) mismatch", n)
		}
		b16.RemoveBatch(items)
		if !b16.Equal(New16("boundary-16")) {
			t.Fatalf("Hash16 RemoveBatch(%d) did not cancel", n)
		}

		ws16, wb16 := New16("boundary-16"), New16("boundary-16")
		for _, it := range weighted {
			ws16.AddWeighted(it.Data, it.Weight)
		}
		wb16.AddWeightedBatch(weighted)
		if !wb16.Equal(ws16) {
			t.Fatalf("Hash16 AddWeightedBatch(%d) mismatch", n)
		}

		s32, b32 := New32("boundary-32"), New32("boundary-32")
		for _, it := range items {
			s32.Add(it)
		}
		b32.AddBatch(items)
		if !b32.Equal(s32) {
			t.Fatalf("Hash32 AddBatch(%d) mismatch", n)
		}
		b32.RemoveBatch(items)
		if !b32.Equal(New32("boundary-32")) {
			t.Fatalf("Hash32 RemoveBatch(%d) did not cancel", n)
		}

		ws32, wb32 := New32("boundary-32"), New32("boundary-32")
		for _, it := range weighted {
			ws32.AddWeighted(it.Data, it.Weight)
		}
		wb32.AddWeightedBatch(weighted)
		if !wb32.Equal(ws32) {
			t.Fatalf("Hash32 AddWeightedBatch(%d) mismatch", n)
		}
	}

	// 6. Skewed workloads (mix of nil, [], 1 B, and 256 KiB items) exercising BOTH
	//    static and dynamic work-stealing paths, plus SetMaxThreads(-1,0,1,2,4,32).
	skewed := make([][]byte, 260)
	for i := range skewed {
		switch i % 4 {
		case 0:
			skewed[i] = nil
		case 1:
			skewed[i] = []byte{}
		case 2:
			skewed[i] = []byte{byte(i)}
		default:
			skewed[i] = []byte{byte(i), byte(i ^ 0x55)}
		}
	}
	// Inject 256 KiB heavy items at skewed positions (front, middle, end).
	skewed[0] = large256
	skewed[13] = makeTestBytes(256*1024, 0x33)
	skewed[129] = makeTestBytes(256*1024, 0x44)
	skewed[259] = makeTestBytes(256*1024, 0x66)

	skewedWeighted := makeWeightedItems(skewed, 4242)

	serialSkew16 := New16("skew-16")
	serialSkew16.SetMaxThreads(1)
	for _, it := range skewed {
		serialSkew16.Add(it)
	}
	serialSkewW16 := New16("skew-16")
	serialSkewW16.SetMaxThreads(1)
	for _, it := range skewedWeighted {
		serialSkewW16.AddWeighted(it.Data, it.Weight)
	}

	serialSkew32 := New32("skew-32")
	serialSkew32.SetMaxThreads(1)
	for _, it := range skewed {
		serialSkew32.Add(it)
	}
	serialSkewW32 := New32("skew-32")
	serialSkewW32.SetMaxThreads(1)
	for _, it := range skewedWeighted {
		serialSkewW32.AddWeighted(it.Data, it.Weight)
	}

	for _, mt := range []int{-1, 0, 1, 2, 4, 32} {
		h16 := New16("skew-16")
		h16.SetMaxThreads(mt)
		h16.AddBatch(skewed)
		if !h16.Equal(serialSkew16) {
			t.Fatalf("skewed Hash16 AddBatch(mt=%d) mismatch", mt)
		}
		h16.RemoveBatch(skewed)
		if !h16.Equal(New16("skew-16")) {
			t.Fatalf("skewed Hash16 RemoveBatch(mt=%d) did not cancel", mt)
		}
		h16.AddWeightedBatch(skewedWeighted)
		if !h16.Equal(serialSkewW16) {
			t.Fatalf("skewed Hash16 AddWeightedBatch(mt=%d) mismatch", mt)
		}

		h32 := New32("skew-32")
		h32.SetMaxThreads(mt)
		h32.AddBatch(skewed)
		if !h32.Equal(serialSkew32) {
			t.Fatalf("skewed Hash32 AddBatch(mt=%d) mismatch", mt)
		}
		h32.RemoveBatch(skewed)
		if !h32.Equal(New32("skew-32")) {
			t.Fatalf("skewed Hash32 RemoveBatch(mt=%d) did not cancel", mt)
		}
		h32.AddWeightedBatch(skewedWeighted)
		if !h32.Equal(serialSkewW32) {
			t.Fatalf("skewed Hash32 AddWeightedBatch(mt=%d) mismatch", mt)
		}
	}

	// 7. Repeated identical aliased items + canceling AddBatch/RemoveBatch +
	//    canceling AddWeightedBatch with positive/negative/zero/extreme weights.
	shared := []byte("repeated-identical-aliased-item")
	const repCount = 300
	repeated := slices.Repeat([][]byte{shared}, repCount)

	r16 := New16("repeat-16")
	r16.SetMaxThreads(4) // 300/64 >= 4 -> dynamic
	r16.AddBatch(repeated)
	expR16 := New16("repeat-16")
	expR16.AddWeighted(shared, repCount)
	if !r16.Equal(expR16) {
		t.Fatal("Hash16 repeated identical AddBatch mismatch")
	}
	r16.RemoveBatch(repeated)
	if !r16.Equal(New16("repeat-16")) {
		t.Fatal("Hash16 repeated identical RemoveBatch did not cancel")
	}

	r32 := New32("repeat-32")
	r32.SetMaxThreads(4)
	r32.AddBatch(repeated)
	expR32 := New32("repeat-32")
	expR32.AddWeighted(shared, repCount)
	if !r32.Equal(expR32) {
		t.Fatal("Hash32 repeated identical AddBatch mismatch")
	}
	r32.RemoveBatch(repeated)
	if !r32.Equal(New32("repeat-32")) {
		t.Fatal("Hash32 repeated identical RemoveBatch did not cancel")
	}

	// Paired canceling weighted batch (every +w paired with -w, plus 0 and MinInt64).
	cancelWeights := []int64{
		0, math.MinInt64,
		1, -1, 7, -7, 65535, -65535, 65536, -65536,
		(1 << 31) - 1, -((1 << 31) - 1), (1 << 32) - 1, -((1 << 32) - 1),
		math.MaxInt64, -math.MaxInt64,
	}
	var cancelBatch []WeightedItem
	for range 20 {
		for _, w := range cancelWeights {
			cancelBatch = append(cancelBatch, WeightedItem{Data: shared, Weight: w})
		}
	}
	cw16 := New16("cancel-w-16")
	cw16.SetMaxThreads(4)
	cw16.AddWeightedBatch(cancelBatch)
	if !cw16.Equal(New16("cancel-w-16")) {
		t.Fatal("Hash16 canceling AddWeightedBatch did not cancel to zero")
	}
	cw32 := New32("cancel-w-32")
	cw32.SetMaxThreads(4)
	cw32.AddWeightedBatch(cancelBatch)
	if !cw32.Equal(New32("cancel-w-32")) {
		t.Fatal("Hash32 canceling AddWeightedBatch did not cancel to zero")
	}

	// 8. Concurrent independent hashers hammering batchWorkPool & xofBufPool under -race.
	var wg sync.WaitGroup
	concItems := makeBatchItems(260, 12345)
	concWeighted := makeWeightedItems(concItems, 54321)
	wantC16 := New16("conc-pool-16")
	wantC16.SetMaxThreads(1)
	wantC16.AddBatch(concItems)
	wantCW32 := New32("conc-pool-32")
	wantCW32.SetMaxThreads(1)
	wantCW32.AddWeightedBatch(concWeighted)

	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			h16 := New16("conc-pool-16")
			h16.SetMaxThreads((id % 4) + 1)
			h16.AddBatch(concItems)
			if !h16.Equal(wantC16) {
				t.Errorf("worker %d concurrent Hash16 AddBatch mismatch", id)
			}
			ih := h16.NewItemHasher()
			_, _ = ih.Write([]byte("extra"))
			h16.AddHash(ih)
			h16.RemoveHash(ih)
			if !h16.Equal(wantC16) {
				t.Errorf("worker %d concurrent Hash16 AddHash/RemoveHash mismatch", id)
			}

			h32 := New32("conc-pool-32")
			h32.SetMaxThreads((id % 4) + 1)
			h32.AddWeightedBatch(concWeighted)
			if !h32.Equal(wantCW32) {
				t.Errorf("worker %d concurrent Hash32 AddWeightedBatch mismatch", id)
			}
		}(g)
	}
	wg.Wait()

	// 9. Exact threshold boundary 0 allocs/op (<64 items, specifically n=0,1,63)
	//    and SetMaxThreads(1) (n=64, 1000).
	if !raceEnabled {
		batch63 := makeBatchItems(63, 63)
		batch63W := makeWeightedItems(batch63, 64)
		batch64 := makeBatchItems(64, 65)
		batch64W := makeWeightedItems(batch64, 66)

		h16 := New16("zero-boundary-16")
		h16mt1 := New16("zero-boundary-16")
		h16mt1.SetMaxThreads(1)

		h32 := New32("zero-boundary-32")
		h32mt1 := New32("zero-boundary-32")
		h32mt1.SetMaxThreads(1)

		assertZero := func(name string, fn func()) {
			t.Helper()
			fn()
			if a := testing.AllocsPerRun(20, fn); a != 0 {
				t.Errorf("%s allocated %.1f times/op, want 0", name, a)
			}
		}

		assertZero("Hash16.AddBatch(0)", func() { h16.AddBatch(nil) })
		assertZero("Hash16.AddBatch(1)", func() { h16.AddBatch(batch63[:1]) })
		assertZero("Hash16.AddBatch(63)", func() { h16.AddBatch(batch63) })
		assertZero("Hash16.RemoveBatch(63)", func() { h16.RemoveBatch(batch63) })
		assertZero("Hash16.AddWeightedBatch(63)", func() { h16.AddWeightedBatch(batch63W) })
		assertZero("Hash16(mt=1).AddBatch(64)", func() { h16mt1.AddBatch(batch64) })
		assertZero("Hash16(mt=1).RemoveBatch(64)", func() { h16mt1.RemoveBatch(batch64) })
		assertZero("Hash16(mt=1).AddWeightedBatch(64)", func() { h16mt1.AddWeightedBatch(batch64W) })

		assertZero("Hash32.AddBatch(0)", func() { h32.AddBatch(nil) })
		assertZero("Hash32.AddBatch(1)", func() { h32.AddBatch(batch63[:1]) })
		assertZero("Hash32.AddBatch(63)", func() { h32.AddBatch(batch63) })
		assertZero("Hash32.RemoveBatch(63)", func() { h32.RemoveBatch(batch63) })
		assertZero("Hash32.AddWeightedBatch(63)", func() { h32.AddWeightedBatch(batch63W) })
		assertZero("Hash32(mt=1).AddBatch(64)", func() { h32mt1.AddBatch(batch64) })
		assertZero("Hash32(mt=1).RemoveBatch(64)", func() { h32mt1.RemoveBatch(batch64) })
		assertZero("Hash32(mt=1).AddWeightedBatch(64)", func() { h32mt1.AddWeightedBatch(batch64W) })
	}
}
