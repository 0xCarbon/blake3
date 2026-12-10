// SPDX-License-Identifier: Apache-2.0 OR MIT

package lthash

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
)

func makeBatchItems(n int, seed uint64) [][]byte {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	items := make([][]byte, n)
	for i := range n {
		var sz int
		switch i % 16 {
		case 0:
			sz = 0
		case 1:
			sz = 1
		case 2:
			sz = 64
		case 3:
			sz = 65
		case 4:
			sz = 1025
		default:
			sz = 16 + rng.IntN(128)
		}
		if i%16 == 0 && (i/16)%2 == 0 {
			items[i] = nil
			continue
		}
		items[i] = makeTestBytes(sz, byte(i^int(seed)))
	}
	return items
}

func makeWeightedItems(items [][]byte, seed uint64) []WeightedItem {
	edgeWeights := []int64{
		0, 1, -1, 2, -2, 7, -13,
		1 << 16, -(1 << 16), (1 << 16) + 1,
		1 << 32, -(1 << 32), (1 << 32) - 1,
		math.MaxInt64, math.MinInt64, math.MinInt64 + 1,
	}
	rng := rand.New(rand.NewPCG(seed^0x5555, seed+17))
	out := make([]WeightedItem, len(items))
	for i, it := range items {
		var w int64
		if i < len(edgeWeights) {
			w = edgeWeights[i]
		} else {
			w = int64(rng.IntN(201)) - 100
		}
		out[i] = WeightedItem{Data: it, Weight: w}
	}
	return out
}

func TestHash16BatchParity(t *testing.T) {
	var key [32]byte
	for i := range key {
		key[i] = byte(i*13 + 7)
	}

	ctors := []struct {
		name string
		fn   func() *Hash16
	}{
		{"New16", func() *Hash16 { return New16("batch-parity-16") }},
		{"NewKeyed16", func() *Hash16 { return NewKeyed16(&key) }},
	}

	sizes := []int{0, 1, 2, 15, 31, 63, 64, 65, 127, 128, 256, 600, 2050}

	for _, ctor := range ctors {
		t.Run(ctor.name, func(t *testing.T) {
			// Nil and empty batches are no-ops.
			h := ctor.fn()
			h.AddBatch(nil)
			h.AddBatch([][]byte{})
			h.RemoveBatch(nil)
			h.RemoveBatch([][]byte{})
			h.AddWeightedBatch(nil)
			h.AddWeightedBatch([]WeightedItem{})
			if !h.Equal(ctor.fn()) {
				t.Fatal("empty/nil batches mutated state")
			}

			for _, n := range sizes {
				items := makeBatchItems(n, uint64(n+1))
				if n >= 64 {
					// Include a multi-chunk (>128 KiB) item to verify skewed-size parallel workers.
					items[n/2] = makeTestBytes(140000, 0xaa)
				}

				serial := ctor.fn()
				for _, it := range items {
					serial.Add(it)
				}

				batch := ctor.fn()
				batch.AddBatch(items)
				if !batch.Equal(serial) || batch.Checksum() != serial.Checksum() {
					t.Fatalf("AddBatch(n=%d) mismatch with serial Add", n)
				}

				// Random permutation must match bit-for-bit.
				perm := slices.Clone(items)
				rng := rand.New(rand.NewPCG(uint64(n+100), 9))
				rng.Shuffle(len(perm), func(i, j int) { perm[i], perm[j] = perm[j], perm[i] })
				shuffled := ctor.fn()
				shuffled.AddBatch(perm)
				if !shuffled.Equal(serial) || shuffled.Checksum() != serial.Checksum() {
					t.Fatalf("AddBatch(n=%d) shuffled permutation mismatch", n)
				}

				// RemoveBatch in shuffled order cancels AddBatch back to empty.
				batch.RemoveBatch(perm)
				if !batch.Equal(ctor.fn()) || batch.Checksum() != ctor.fn().Checksum() {
					t.Fatalf("RemoveBatch(n=%d) did not cancel AddBatch", n)
				}

				// RemoveBatch parity from non-empty baseline.
				remSerial := serial.Clone()
				for _, it := range perm {
					remSerial.Remove(it)
				}
				remBatch := serial.Clone()
				remBatch.RemoveBatch(perm)
				if !remBatch.Equal(remSerial) {
					t.Fatalf("RemoveBatch(n=%d) mismatch with serial Remove", n)
				}

				// AddWeightedBatch parity and random permutation.
				weighted := makeWeightedItems(items, uint64(n+200))
				wSerial := ctor.fn()
				for _, it := range weighted {
					wSerial.AddWeighted(it.Data, it.Weight)
				}
				wBatch := ctor.fn()
				wBatch.AddWeightedBatch(weighted)
				if !wBatch.Equal(wSerial) || wBatch.Checksum() != wSerial.Checksum() {
					t.Fatalf("AddWeightedBatch(n=%d) mismatch with serial AddWeighted", n)
				}

				wPerm := slices.Clone(weighted)
				rng.Shuffle(len(wPerm), func(i, j int) { wPerm[i], wPerm[j] = wPerm[j], wPerm[i] })
				wShuffled := ctor.fn()
				wShuffled.AddWeightedBatch(wPerm)
				if !wShuffled.Equal(wSerial) {
					t.Fatalf("AddWeightedBatch(n=%d) shuffled mismatch", n)
				}
			}
		})
	}
}

func TestHash32BatchParity(t *testing.T) {
	var key [32]byte
	for i := range key {
		key[i] = byte(i*17 + 3)
	}

	ctors := []struct {
		name string
		fn   func() *Hash32
	}{
		{"New32", func() *Hash32 { return New32("batch-parity-32") }},
		{"NewKeyed32", func() *Hash32 { return NewKeyed32(&key) }},
	}

	sizes := []int{0, 1, 2, 15, 31, 63, 64, 65, 127, 128, 256, 600, 2050}

	for _, ctor := range ctors {
		t.Run(ctor.name, func(t *testing.T) {
			h := ctor.fn()
			h.AddBatch(nil)
			h.AddBatch([][]byte{})
			h.RemoveBatch(nil)
			h.RemoveBatch([][]byte{})
			h.AddWeightedBatch(nil)
			h.AddWeightedBatch([]WeightedItem{})
			if !h.Equal(ctor.fn()) {
				t.Fatal("empty/nil batches mutated state")
			}

			for _, n := range sizes {
				items := makeBatchItems(n, uint64(n+51))
				if n >= 64 {
					items[n/2] = makeTestBytes(140000, 0xbb)
				}

				serial := ctor.fn()
				for _, it := range items {
					serial.Add(it)
				}

				batch := ctor.fn()
				batch.AddBatch(items)
				if !batch.Equal(serial) || batch.Checksum() != serial.Checksum() {
					t.Fatalf("AddBatch(n=%d) mismatch with serial Add", n)
				}

				perm := slices.Clone(items)
				rng := rand.New(rand.NewPCG(uint64(n+300), 11))
				rng.Shuffle(len(perm), func(i, j int) { perm[i], perm[j] = perm[j], perm[i] })
				shuffled := ctor.fn()
				shuffled.AddBatch(perm)
				if !shuffled.Equal(serial) || shuffled.Checksum() != serial.Checksum() {
					t.Fatalf("AddBatch(n=%d) shuffled permutation mismatch", n)
				}

				batch.RemoveBatch(perm)
				if !batch.Equal(ctor.fn()) || batch.Checksum() != ctor.fn().Checksum() {
					t.Fatalf("RemoveBatch(n=%d) did not cancel AddBatch", n)
				}

				weighted := makeWeightedItems(items, uint64(n+400))
				wSerial := ctor.fn()
				for _, it := range weighted {
					wSerial.AddWeighted(it.Data, it.Weight)
				}
				wBatch := ctor.fn()
				wBatch.AddWeightedBatch(weighted)
				if !wBatch.Equal(wSerial) || wBatch.Checksum() != wSerial.Checksum() {
					t.Fatalf("AddWeightedBatch(n=%d) mismatch with serial AddWeighted", n)
				}

				wPerm := slices.Clone(weighted)
				rng.Shuffle(len(wPerm), func(i, j int) { wPerm[i], wPerm[j] = wPerm[j], wPerm[i] })
				wShuffled := ctor.fn()
				wShuffled.AddWeightedBatch(wPerm)
				if !wShuffled.Equal(wSerial) {
					t.Fatalf("AddWeightedBatch(n=%d) shuffled mismatch", n)
				}
			}
		})
	}
}

func TestBatchMaxThreadsAndConcurrentInstances(t *testing.T) {
	items := makeBatchItems(512, 777)
	weighted := makeWeightedItems(items, 888)

	want16 := New16("mt-16")
	want16.SetMaxThreads(1)
	want16.AddBatch(items)

	wantW16 := New16("mt-16")
	wantW16.SetMaxThreads(1)
	wantW16.AddWeightedBatch(weighted)

	want32 := New32("mt-32")
	want32.SetMaxThreads(1)
	want32.AddBatch(items)

	wantW32 := New32("mt-32")
	wantW32.SetMaxThreads(1)
	wantW32.AddWeightedBatch(weighted)

	for _, mt := range []int{-5, 0, 1, 2, 4, 8, 1 << 20} {
		h16 := New16("mt-16")
		h16.SetMaxThreads(mt)
		h16.AddBatch(items)
		if !h16.Equal(want16) {
			t.Fatalf("Hash16 SetMaxThreads(%d) AddBatch mismatch", mt)
		}
		// Clone and Reset preserve maxThreads.
		cp16 := h16.Clone()
		cp16.Reset()
		if cp16.core.maxThreads != h16.core.maxThreads {
			t.Fatalf("Hash16 Clone/Reset altered maxThreads: got %d, want %d", cp16.core.maxThreads, h16.core.maxThreads)
		}
		cp16.AddWeightedBatch(weighted)
		if !cp16.Equal(wantW16) {
			t.Fatalf("Hash16 SetMaxThreads(%d) AddWeightedBatch mismatch", mt)
		}

		h32 := New32("mt-32")
		h32.SetMaxThreads(mt)
		h32.AddBatch(items)
		if !h32.Equal(want32) {
			t.Fatalf("Hash32 SetMaxThreads(%d) AddBatch mismatch", mt)
		}
		cp32 := h32.Clone()
		cp32.Reset()
		if cp32.core.maxThreads != h32.core.maxThreads {
			t.Fatalf("Hash32 Clone/Reset altered maxThreads: got %d, want %d", cp32.core.maxThreads, h32.core.maxThreads)
		}
		cp32.AddWeightedBatch(weighted)
		if !cp32.Equal(wantW32) {
			t.Fatalf("Hash32 SetMaxThreads(%d) AddWeightedBatch mismatch", mt)
		}
	}

	// Concurrent callers on independent instances sharing batchWorkPool (-race).
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			h16 := New16("mt-16")
			h16.AddBatch(items)
			if !h16.Equal(want16) {
				t.Errorf("goroutine %d Hash16 AddBatch mismatch", id)
			}
			h16.RemoveBatch(items)
			if !h16.Equal(New16("mt-16")) {
				t.Errorf("goroutine %d Hash16 RemoveBatch mismatch", id)
			}

			h32 := New32("mt-32")
			h32.AddWeightedBatch(weighted)
			if !h32.Equal(wantW32) {
				t.Errorf("goroutine %d Hash32 AddWeightedBatch mismatch", id)
			}
		}(g)
	}
	wg.Wait()
}

func TestBatchZeroAllocs(t *testing.T) {
	if raceEnabled {
		t.Skip("skipping zero-alloc assertions under -race")
	}

	small := makeBatchItems(16, 10)
	smallW := makeWeightedItems(small, 11)
	large := makeBatchItems(256, 12)
	largeW := makeWeightedItems(large, 13)
	bigItem := makeTestBytes(140000, 14)

	h16 := New16("batch-zero-16")
	h16Serial := New16("batch-zero-16")
	h16Serial.SetMaxThreads(1)

	h32 := New32("batch-zero-32")
	h32Serial := New32("batch-zero-32")
	h32Serial.SetMaxThreads(1)

	check := func(name string, fn func()) {
		t.Helper()
		fn()
		allocs := testing.AllocsPerRun(30, fn)
		if allocs != 0 {
			t.Errorf("%s allocated %.1f times/op, want 0", name, allocs)
		}
	}

	check("Hash16.AddBatch(16)", func() { h16.AddBatch(small) })
	check("Hash16.RemoveBatch(16)", func() { h16.RemoveBatch(small) })
	check("Hash16.AddWeightedBatch(16)", func() { h16.AddWeightedBatch(smallW) })
	check("Hash16(mt=1).AddBatch(256)", func() { h16Serial.AddBatch(large) })
	check("Hash16(mt=1).RemoveBatch(256)", func() { h16Serial.RemoveBatch(large) })
	check("Hash16(mt=1).AddWeightedBatch(256)", func() { h16Serial.AddWeightedBatch(largeW) })
	check("Hash16(mt=1).Add(140KiB)", func() { h16Serial.Add(bigItem) })

	check("Hash32.AddBatch(16)", func() { h32.AddBatch(small) })
	check("Hash32.RemoveBatch(16)", func() { h32.RemoveBatch(small) })
	check("Hash32.AddWeightedBatch(16)", func() { h32.AddWeightedBatch(smallW) })
	check("Hash32(mt=1).AddBatch(256)", func() { h32Serial.AddBatch(large) })
	check("Hash32(mt=1).RemoveBatch(256)", func() { h32Serial.RemoveBatch(large) })
	check("Hash32(mt=1).AddWeightedBatch(256)", func() { h32Serial.AddWeightedBatch(largeW) })
	check("Hash32(mt=1).Add(140KiB)", func() { h32Serial.Add(bigItem) })
}

func makeFixedBatch(n int) [][]byte {
	items := make([][]byte, n)
	for i := range n {
		items[i] = makeTestBytes(64, byte(i))
	}
	return items
}

func makeFixedWeightedBatch(n int) []WeightedItem {
	items := make([]WeightedItem, n)
	for i := range n {
		w := int64((i%11)-5) + 2
		if w == 0 {
			w = 3
		}
		items[i] = WeightedItem{Data: makeTestBytes(64, byte(i)), Weight: w}
	}
	return items
}

func BenchmarkHash16Remove(b *testing.B) {
	item := makeTestBytes(64, 1)
	h := New16("bench-16")
	b.ReportAllocs()
	for b.Loop() {
		h.Remove(item)
	}
}

func BenchmarkHash32Remove(b *testing.B) {
	item := makeTestBytes(64, 1)
	h := New32("bench-32")
	b.ReportAllocs()
	for b.Loop() {
		h.Remove(item)
	}
}

func BenchmarkHash16AddBatch(b *testing.B) {
	for _, n := range []int{16, 64, 256, 4096} {
		b.Run(fmt.Sprintf("items=%d", n), func(b *testing.B) {
			items := makeFixedBatch(n)
			h := New16("bench-batch-16")
			b.ReportAllocs()
			for b.Loop() {
				h.AddBatch(items)
			}
			b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "items/s")
		})
	}
}

func BenchmarkHash16RemoveBatch(b *testing.B) {
	for _, n := range []int{16, 256, 4096} {
		b.Run(fmt.Sprintf("items=%d", n), func(b *testing.B) {
			items := makeFixedBatch(n)
			h := New16("bench-batch-16")
			b.ReportAllocs()
			for b.Loop() {
				h.RemoveBatch(items)
			}
			b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "items/s")
		})
	}
}

func BenchmarkHash16AddWeightedBatch(b *testing.B) {
	for _, n := range []int{16, 256, 4096} {
		b.Run(fmt.Sprintf("items=%d", n), func(b *testing.B) {
			items := makeFixedWeightedBatch(n)
			h := New16("bench-batch-16")
			b.ReportAllocs()
			for b.Loop() {
				h.AddWeightedBatch(items)
			}
			b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "items/s")
		})
	}
}

func BenchmarkHash32AddBatch(b *testing.B) {
	for _, n := range []int{16, 64, 256, 4096} {
		b.Run(fmt.Sprintf("items=%d", n), func(b *testing.B) {
			items := makeFixedBatch(n)
			h := New32("bench-batch-32")
			b.ReportAllocs()
			for b.Loop() {
				h.AddBatch(items)
			}
			b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "items/s")
		})
	}
}

func BenchmarkHash32RemoveBatch(b *testing.B) {
	for _, n := range []int{16, 256, 4096} {
		b.Run(fmt.Sprintf("items=%d", n), func(b *testing.B) {
			items := makeFixedBatch(n)
			h := New32("bench-batch-32")
			b.ReportAllocs()
			for b.Loop() {
				h.RemoveBatch(items)
			}
			b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "items/s")
		})
	}
}

func BenchmarkHash32AddWeightedBatch(b *testing.B) {
	for _, n := range []int{16, 256, 4096} {
		b.Run(fmt.Sprintf("items=%d", n), func(b *testing.B) {
			items := makeFixedWeightedBatch(n)
			h := New32("bench-batch-32")
			b.ReportAllocs()
			for b.Loop() {
				h.AddWeightedBatch(items)
			}
			b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "items/s")
		})
	}
}
