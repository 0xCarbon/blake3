// SPDX-License-Identifier: Apache-2.0 OR MIT

package guts

import (
	"bytes"
	"testing"
)

func FuzzCompressSIMDvsGeneric(f *testing.F) {
	f.Add([]byte{}, uint64(0), uint8(0))
	f.Add([]byte("x"), uint64(1), uint8(FlagKeyedHash))
	f.Add(bytes.Repeat([]byte{0xab}, BlockSize), uint64(0), uint8(0))
	f.Add(bytes.Repeat([]byte{0xcd}, ChunkSize), uint64(7), uint8(0))
	f.Add(bytes.Repeat([]byte{0xef}, 3*ChunkSize+19), uint64((1<<32)-2), uint8(0))
	f.Add(bytes.Repeat([]byte{0x55}, BaoCombined16Size), uint64((1<<32)-8), uint8(FlagRoot))

	f.Fuzz(func(t *testing.T, buf []byte, counter uint64, flagsRaw uint8) {
		flags := uint32(flagsRaw & FlagKeyedHash)

		if len(buf) <= BlockSize {
			var got256, want256 [32]byte
			Sum256BlockInto(&got256, buf)
			sum256BlockIntoGeneric(&want256, buf)
			if got256 != want256 {
				t.Fatalf("Sum256BlockInto(len=%d) SIMD != generic", len(buf))
			}

			var got512, want512 [64]byte
			Sum512BlockInto(&got512, buf)
			sum512BlockIntoGeneric(&want512, buf)
			if got512 != want512 {
				t.Fatalf("Sum512BlockInto(len=%d) SIMD != generic", len(buf))
			}
		}

		if len(buf) <= ChunkSize {
			var got, want [32]byte
			Sum256ChunkInto(&got, buf)
			sum256ChunkIntoGeneric(&want, buf)
			if got != want {
				t.Fatalf("Sum256ChunkInto(len=%d) SIMD != generic", len(buf))
			}
		}

		// Differential test Compress / ChainingValue / Sum256Node / Sum512Node / CompressBlocks.
		blkSrc := buf
		if len(blkSrc) > BlockSize {
			blkSrc = blkSrc[:BlockSize]
		}
		block := PadBlock(blkSrc)
		n := Node{
			CV:       IV,
			Block:    block,
			Counter:  counter,
			BlockLen: uint32(len(blkSrc)),
			Flags:    flags | FlagChunkStart | FlagChunkEnd | FlagRoot,
		}
		var gotWords, wantWords [16]uint32
		Compress(&gotWords, &n.CV, &n.Block, n.Counter, n.BlockLen, n.Flags)
		compressNodeGeneric(&wantWords, &n.CV, &n.Block, n.Counter, n.BlockLen, n.Flags)
		if gotWords != wantWords {
			t.Fatal("Compress SIMD != generic")
		}
		if Sum256Node(&n) != sum256NodeGeneric(&n) {
			t.Fatal("Sum256Node SIMD != generic")
		}
		var gotN512, wantN512 [64]byte
		Sum512NodeInto(&gotN512, &n)
		sum512NodeIntoGeneric(&wantN512, &n)
		if gotN512 != wantN512 {
			t.Fatal("Sum512NodeInto SIMD != generic")
		}

		var gotBlocks, wantBlocks [MaxSIMD * BlockSize]byte
		CompressBlocks(&gotBlocks, n)
		compressBlocksGeneric(&wantBlocks, n)
		if gotBlocks != wantBlocks {
			t.Fatal("CompressBlocks SIMD != generic")
		}

		// Multi-chunk slice & 16-chunk subtree / combined subtree differential checks.
		if len(buf) <= MaxSIMD*ChunkSize {
			if Sum256Slice(buf) != sum256SliceDefault(buf) {
				t.Fatalf("Sum256Slice(len=%d) SIMD != default", len(buf))
			}
		}
		if len(buf) >= MaxSIMD*ChunkSize {
			slice16 := buf[:MaxSIMD*ChunkSize]
			var got0, want0 [2][8]uint32
			var got1, want1 [4][8]uint32
			var got2, want2 [8][8]uint32
			var got3, want3 [MaxSIMD][8]uint32
			rootFlags := uint32(flagsRaw & FlagRoot)
			gr := CompressSubtree16(&got0, &got1, &got2, &got3, slice16, counter, rootFlags)
			wr := compressSubtree16Default(&want0, &want1, &want2, &want3, slice16, counter, rootFlags)
			if gr != wr || got0 != want0 || got1 != want1 || got2 != want2 || got3 != want3 {
				t.Fatal("CompressSubtree16 SIMD != default")
			}
		}
		if len(buf) >= BaoCombined16Size {
			enc16 := buf[:BaoCombined16Size]
			var got0, want0 [2][8]uint32
			var got1, want1 [4][8]uint32
			var got2, want2 [8][8]uint32
			var got3, want3 [MaxSIMD][8]uint32
			rootFlags := uint32(flagsRaw & FlagRoot)
			gr := CompressSubtree16Combined(&got0, &got1, &got2, &got3, enc16, counter, rootFlags)
			wr := compressSubtree16CombinedDefault(&want0, &want1, &want2, &want3, enc16, counter, rootFlags)
			if gr != wr || got0 != want0 || got1 != want1 || got2 != want2 || got3 != want3 {
				t.Fatal("CompressSubtree16Combined SIMD != default")
			}
		}
	})
}
