//go:build amd64 && goexperiment.simd

package core

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestAMD64DispatchTiers(t *testing.T) {
	origAVX, origAVX2, origAVX512 := haveAVX, haveAVX2, haveAVX512
	t.Cleanup(func() {
		haveAVX, haveAVX2, haveAVX512 = origAVX, origAVX2, origAVX512
	})

	type tier struct {
		name              string
		avx, avx2, avx512 bool
		supported         bool
	}
	tiers := []tier{
		{"scalar", false, false, false, true},
		{"avx", true, false, false, origAVX},
		{"avx2", true, true, false, origAVX2},
		{"avx512", true, true, true, origAVX512},
	}

	var buf [MaxSIMD * ChunkSize]byte
	for i := range buf {
		buf[i] = byte(i*31 + 17)
	}
	key := IV
	for i := range key {
		key[i] ^= uint32(i+1) * 0x9e3779b9
	}

	for _, tc := range tiers {
		if !tc.supported {
			continue
		}
		t.Run(tc.name, func(t *testing.T) {
			haveAVX, haveAVX2, haveAVX512 = tc.avx, tc.avx2, tc.avx512

			// Sum256BlockInto across all lengths 0..64.
			for n := 0; n <= BlockSize; n++ {
				var got, want [32]byte
				Sum256BlockInto(&got, buf[:n])
				sum256BlockIntoGeneric(&want, buf[:n])
				if got != want {
					t.Fatalf("Sum256BlockInto(len=%d): got %x, want %x", n, got, want)
				}
			}

			// Sum256ChunkInto across all lengths 0..1024.
			for n := 0; n <= ChunkSize; n++ {
				var got, want [32]byte
				Sum256ChunkInto(&got, buf[:n])
				sum256ChunkIntoGeneric(&want, buf[:n])
				if got != want {
					t.Fatalf("Sum256ChunkInto(len=%d): got %x, want %x", n, got, want)
				}
			}

			// Sum256Slice across key multi-chunk boundaries up to 16 KiB.
			for _, n := range []int{0, 64, 65, 1024, 1025, 2048, 3071, 3072, 4096, 5120, 8192, 9216, 12288, 16383, 16384} {
				got := Sum256Slice(buf[:n])
				refNode := CompressSlice(buf[:n], &IV, 0, 0)
				refNode.Flags |= FlagRoot
				want := CVToBytes(ChainingValue(refNode))
				if got != want {
					t.Fatalf("Sum256Slice(len=%d): got %x, want %x", n, got, want)
				}
				if gotNode := Sum256Node(&refNode); gotNode != want {
					t.Fatalf("Sum256Node(len=%d): got %x, want %x", n, gotNode, want)
				}
			}

			// CompressSubtree16 exact equivalence against scalar chunks + parents.
			var lvl0 [2][8]uint32
			var lvl1 [4][8]uint32
			var lvl2 [8][8]uint32
			var lvl3 [MaxSIMD][8]uint32
			gotRoot := CompressSubtree16(&lvl0, &lvl1, &lvl2, &lvl3, buf[:], 7, FlagRoot)
			var ref3 [MaxSIMD][8]uint32
			compressChunksGeneric(&ref3, buf[:], MaxSIMD, &IV, 7, 0)
			if lvl3 != ref3 {
				t.Fatalf("CompressSubtree16 lvl3 mismatch")
			}
			var ref2 [MaxSIMD][8]uint32
			copy(ref2[:], ref3[:])
			compressParentsGeneric(&ref2, 8, &IV, 0)
			for i := range 8 {
				if lvl2[i] != ref2[i] {
					t.Fatalf("CompressSubtree16 lvl2[%d] mismatch", i)
				}
			}
			var ref1 [MaxSIMD][8]uint32
			copy(ref1[:8], ref2[:8])
			compressParentsGeneric(&ref1, 4, &IV, 0)
			for i := range 4 {
				if lvl1[i] != ref1[i] {
					t.Fatalf("CompressSubtree16 lvl1[%d] mismatch", i)
				}
			}
			var ref0 [MaxSIMD][8]uint32
			copy(ref0[:4], ref1[:4])
			compressParentsGeneric(&ref0, 2, &IV, 0)
			for i := range 2 {
				if lvl0[i] != ref0[i] {
					t.Fatalf("CompressSubtree16 lvl0[%d] mismatch", i)
				}
			}
			wantRoot := ChainingValue(ParentNode(ref0[0], ref0[1], &IV, FlagRoot))
			if gotRoot != wantRoot {
				t.Fatalf("CompressSubtree16 root mismatch")
			}

			// CompressTree / CompressRoot across serial (32 KiB, 64 KiB) and parallel (128 KiB, 512 KiB) sizes,
			// plus compressFullBuffersRange across 1..7 buffers to cover 4-buf, 2-buf, and 1-buf paths.
			for _, numBufs := range []int{1, 2, 3, 4, 5, 6, 7} {
				big := make([]byte, numBufs*MaxSIMD*ChunkSize)
				for i := range big {
					big[i] = byte(i*19 + 11)
				}
				gotCVs := make([][8]uint32, numBufs)
				wantCVs := make([][8]uint32, numBufs)
				compressFullBuffersRange(gotCVs, big, &key, 32, FlagKeyedHash)
				compressFullBuffersRangeDefault(wantCVs, big, &key, 32, FlagKeyedHash)
				for i := range numBufs {
					if gotCVs[i] != wantCVs[i] {
						t.Fatalf("compressFullBuffersRange(numBufs=%d)[%d] mismatch", numBufs, i)
					}
				}
			}
			for _, numBufs := range []int{2, 4, 8, 32} {
				big := make([]byte, numBufs*MaxSIMD*ChunkSize)
				for i := range big {
					big[i] = byte(i*13 + 5)
				}
				gotNode := CompressTree(big, &key, 16, FlagKeyedHash, 0)
				gotCV := ChainingValue(gotNode)
				refCVs := make([][8]uint32, numBufs)
				compressFullBuffersRangeDefault(refCVs, big, &key, 16, FlagKeyedHash)
				wantCV := ChainingValue(MergeEigentree(refCVs, &key, FlagKeyedHash))
				if gotCV != wantCV {
					t.Fatalf("CompressTree(numBufs=%d) mismatch", numBufs)
				}
				gotRoot := CompressRoot(big, &key, FlagKeyedHash, 0)
				refRootCVs := make([][8]uint32, numBufs)
				compressFullBuffersRangeDefault(refRootCVs, big, &key, 0, FlagKeyedHash)
				wantRootNode := MergeEigentree(refRootCVs, &key, FlagKeyedHash)
				wantRootNode.Flags |= FlagRoot
				if gotRoot != wantRootNode {
					t.Fatalf("CompressRoot(numBufs=%d) mismatch", numBufs)
				}
			}

			// CompressNode & ChainingValue.
			var block [16]uint32
			for i := range block {
				block[i] = binary.LittleEndian.Uint32(buf[i*4:])
			}
			var gotNode, wantNode [16]uint32
			compressNode(&gotNode, &key, &block, math.MaxUint32-3, 57, FlagChunkStart|FlagRoot)
			compressNodeGeneric(&wantNode, &key, &block, math.MaxUint32-3, 57, FlagChunkStart|FlagRoot)
			if gotNode != wantNode {
				t.Fatalf("compressNode mismatch")
			}

			// Compress aliasing: cv aliasing out[0:8], out[4:12], out[8:16] and block aliasing out.
			for _, off := range []int{0, 4, 8} {
				var wantAlias [16]uint32
				cvCopy := [8]uint32(block[off : off+8])
				blkCopy := block
				compressNodeGeneric(&wantAlias, &cvCopy, &blkCopy, math.MaxUint32-3, 57, FlagChunkStart|FlagRoot)
				aliasBuf := block
				Compress(&aliasBuf, (*[8]uint32)(aliasBuf[off:off+8]), &aliasBuf, math.MaxUint32-3, 57, FlagChunkStart|FlagRoot)
				if aliasBuf != wantAlias {
					t.Fatalf("Compress alias(cv=out[%d:%d]) mismatch", off, off+8)
				}
			}

			// CompressBlocks, CompressBlocksRun, CompressBlocksN, and CompressBlocksAcc across counter wrap boundaries.
			for _, ctr := range []uint64{0, 7, (1 << 32) - 16, (1 << 32) - 15, (1 << 32) - 8, (1 << 32) - 4, (1 << 32) - 2, (1 << 32) - 1, 1 << 32, (1 << 63) - 1, math.MaxUint64 - 15} {
				n := Node{CV: key, Block: block, Counter: ctr, BlockLen: 64, Flags: FlagRoot}
				var gotBlocks, wantBlocks [MaxSIMD * BlockSize]byte
				compressBlocks(&gotBlocks, n)
				compressBlocksGeneric(&wantBlocks, n)
				if gotBlocks != wantBlocks {
					t.Fatalf("compressBlocks(counter=%#x) mismatch", ctr)
				}
				for _, dstLen := range []int{0, 1, 3, 31, 63, 64, 65, 96, 128, 192, 255, 256, 300, 512, 768, 1000, 1023, 1024, 1025, 1500, 2048, 2049} {
					gotN := make([]byte, dstLen)
					wantN := make([]byte, dstLen)
					CompressBlocksN(gotN, &n)
					compressBlocksNGeneric(wantN, &n)
					for i := range dstLen {
						if gotN[i] != wantN[i] {
							t.Fatalf("CompressBlocksN(len=%d, ctr=%#x)[%d]: got %x, want %x", dstLen, ctr, i, gotN[i], wantN[i])
						}
					}
				}
				for _, dstLen := range []int{0, 1, 2, 3, 4, 63, 64, 65, 256, 512, 1023, 1024, 1025, 2048, 2049} {
					for _, op := range []XOFAccOp{XOFAccAdd16, XOFAccSub16, XOFAccMulAdd16, XOFAccAdd32, XOFAccSub32, XOFAccMulAdd32, XOFAccOp(99)} {
						gotAcc := make([]byte, dstLen)
						wantAcc := make([]byte, dstLen)
						for i := range dstLen {
							v := byte(i*37 + 0xA5)
							gotAcc[i], wantAcc[i] = v, v
						}
						CompressBlocksAcc(gotAcc, &n, op, 0x8000FFFF)
						compressBlocksAccGeneric(wantAcc, &n, op, 0x8000FFFF)
						for i := range dstLen {
							if gotAcc[i] != wantAcc[i] {
								t.Fatalf("CompressBlocksAcc(len=%d, ctr=%#x, op=%d)[%d]: got %x, want %x", dstLen, ctr, op, i, gotAcc[i], wantAcc[i])
							}
						}
					}
				}
			}

			// Direct-CV and direct-key-bytes byte-to-SIMD primitives across all block/chunk boundaries.
			keyBytes := CVToBytes(key)
			for _, fl := range []uint32{0, FlagKeyedHash, FlagDeriveKeyMaterial, FlagDeriveKeyContext} {
				for _, n := range []int{0, 1, 31, 32, 63, 64} {
					var got256, want256 [32]byte
					Sum256BlockCVInto(&got256, &key, buf[:n], fl)
					sum256BlockCVIntoGeneric(&want256, &key, buf[:n], fl)
					if got256 != want256 {
						t.Fatalf("Sum256BlockCVInto(len=%d, flags=%d): got %x, want %x", n, fl, got256, want256)
					}
					var gotKey256 [32]byte
					Sum256BlockKeyBytesInto(&gotKey256, &keyBytes, buf[:n], fl)
					if gotKey256 != want256 {
						t.Fatalf("Sum256BlockKeyBytesInto(len=%d, flags=%d): got %x, want %x", n, fl, gotKey256, want256)
					}
					var got512, want512 [64]byte
					Sum512BlockCVInto(&got512, &key, buf[:n], fl)
					sum512BlockCVIntoGeneric(&want512, &key, buf[:n], fl)
					if got512 != want512 {
						t.Fatalf("Sum512BlockCVInto(len=%d, flags=%d): got %x, want %x", n, fl, got512, want512)
					}
					var gotKey512 [64]byte
					Sum512BlockKeyBytesInto(&gotKey512, &keyBytes, buf[:n], fl)
					if gotKey512 != want512 {
						t.Fatalf("Sum512BlockKeyBytesInto(len=%d, flags=%d): got %x, want %x", n, fl, gotKey512, want512)
					}
					gotCV := CompressCVBlock(&key, buf[:n], fl|FlagChunkStart|FlagChunkEnd|FlagRoot)
					wantCV := compressCVBlockGeneric(&key, buf[:n], fl|FlagChunkStart|FlagChunkEnd|FlagRoot)
					if gotCV != wantCV {
						t.Fatalf("CompressCVBlock(len=%d, flags=%d): got %x, want %x", n, fl, gotCV, wantCV)
					}
				}
				for _, n := range []int{0, 1, 63, 64, 65, 128, 255, 512, 1023, 1024} {
					var got256, want256 [32]byte
					Sum256ChunkCVInto(&got256, &key, buf[:n], fl)
					sum256ChunkCVIntoGeneric(&want256, &key, buf[:n], fl)
					if got256 != want256 {
						t.Fatalf("Sum256ChunkCVInto(len=%d, flags=%d): got %x, want %x", n, fl, got256, want256)
					}
					var gotKey256 [32]byte
					Sum256ChunkKeyBytesInto(&gotKey256, &keyBytes, buf[:n], fl)
					if gotKey256 != want256 {
						t.Fatalf("Sum256ChunkKeyBytesInto(len=%d, flags=%d): got %x, want %x", n, fl, gotKey256, want256)
					}
				}
			}

			// CompressChunks + CompressParents for every count 1..16 (both exact slice and full buffer)
			// and across counter wrap boundary.
			for _, ctr := range []uint64{0, math.MaxUint32 - 5} {
				for numChunks := 1; numChunks <= MaxSIMD; numChunks++ {
					for _, exact := range []bool{true, false} {
						src := buf[:]
						if exact {
							src = buf[:numChunks*ChunkSize]
						}
						var gotCVs, wantCVs [MaxSIMD][8]uint32
						compressChunks(&gotCVs, src, numChunks, &key, ctr, FlagKeyedHash)
						compressChunksGeneric(&wantCVs, src, numChunks, &key, ctr, FlagKeyedHash)
						for i := range numChunks {
							if gotCVs[i] != wantCVs[i] {
								t.Fatalf("compressChunks(n=%d, exact=%v, ctr=%d)[%d]: got %x, want %x",
									numChunks, exact, ctr, i, gotCVs[i], wantCVs[i])
							}
						}
					}

					if numChunks >= 2 && numChunks%2 == 0 {
						pairs := numChunks / 2
						var gotCVs, wantCVs [MaxSIMD][8]uint32
						for i := range numChunks {
							for w := range 8 {
								v := uint32(i*17 + w*3 + 1)
								gotCVs[i][w] = v
								wantCVs[i][w] = v
							}
						}
						compressParents(&gotCVs, pairs, &key, FlagKeyedHash)
						compressParentsGeneric(&wantCVs, pairs, &key, FlagKeyedHash)
						for i := range pairs {
							if gotCVs[i] != wantCVs[i] {
								t.Fatalf("compressParents(pairs=%d)[%d]: got %x, want %x", pairs, i, gotCVs[i], wantCVs[i])
							}
						}
					}
				}
			}
		})
	}
}

// TestAVX512TransposeModel mathematically verifies the exact lane-shuffle tables
// (evenLanes64, oddLanes64) and butterfly topology used in loadTransposed16AVX512
// and transpose16AVX512, ensuring correctness even when tested on non-AVX-512 CPUs.
func TestAVX512TransposeModel(t *testing.T) {
	type zmm32 [16]uint32

	interleaveLo32 := func(a, b zmm32) (r zmm32) {
		for lane := range 4 {
			o := lane * 4
			r[o+0], r[o+1], r[o+2], r[o+3] = a[o+0], b[o+0], a[o+1], b[o+1]
		}
		return r
	}
	interleaveHi32 := func(a, b zmm32) (r zmm32) {
		for lane := range 4 {
			o := lane * 4
			r[o+0], r[o+1], r[o+2], r[o+3] = a[o+2], b[o+2], a[o+3], b[o+3]
		}
		return r
	}
	interleaveLo64 := func(a, b zmm32) (r zmm32) {
		for lane := range 4 {
			o := lane * 4
			r[o+0], r[o+1], r[o+2], r[o+3] = a[o+0], a[o+1], b[o+0], b[o+1]
		}
		return r
	}
	interleaveHi64 := func(a, b zmm32) (r zmm32) {
		for lane := range 4 {
			o := lane * 4
			r[o+0], r[o+1], r[o+2], r[o+3] = a[o+2], a[o+3], b[o+2], b[o+3]
		}
		return r
	}
	concatPermute64 := func(a, b zmm32, idx [8]uint64) (r zmm32) {
		var xy [16][2]uint32
		for i := range 8 {
			xy[i] = [2]uint32{a[2*i], a[2*i+1]}
			xy[8+i] = [2]uint32{b[2*i], b[2*i+1]}
		}
		for i := range 8 {
			q := xy[idx[i]&15]
			r[2*i], r[2*i+1] = q[0], q[1]
		}
		return r
	}

	// Verify loadTransposed16AVX512 model: chunk c, word w -> mv[w][c] = (c<<8)|w.
	var chunks [16][16]uint32
	for c := range 16 {
		for w := range 16 {
			chunks[c][w] = uint32((c << 8) | w)
		}
	}
	var mv [16]zmm32
	for h := range 2 {
		var s, u [8]zmm32
		for j := range 8 {
			lo := j + (j/4)*4
			for k := range 8 {
				s[j][k] = chunks[lo][h*8+k]
				s[j][8+k] = chunks[lo+4][h*8+k]
			}
		}
		for i := 0; i < 8; i += 2 {
			u[i] = interleaveLo32(s[i], s[i+1])
			u[i+1] = interleaveHi32(s[i], s[i+1])
		}
		for i := 0; i < 8; i += 4 {
			s[i+0] = interleaveLo64(u[i], u[i+2])
			s[i+1] = interleaveHi64(u[i], u[i+2])
			s[i+2] = interleaveLo64(u[i+1], u[i+3])
			s[i+3] = interleaveHi64(u[i+1], u[i+3])
		}
		for k := range 4 {
			mv[h*8+k] = concatPermute64(s[k], s[4+k], evenLanes64)
			mv[h*8+4+k] = concatPermute64(s[k], s[4+k], oddLanes64)
		}
	}
	for w := range 16 {
		for c := range 16 {
			want := uint32((c << 8) | w)
			if mv[w][c] != want {
				t.Fatalf("loadTransposed16AVX512 mv[%d][%d] = %#x, want %#x", w, c, mv[w][c], want)
			}
		}
	}

	// Verify transpose16AVX512 model: transposing mv recovers chunks[c][w].
	var a, b, out [16]zmm32
	for i := 0; i < 16; i += 2 {
		a[i] = interleaveLo32(mv[i], mv[i+1])
		a[i+1] = interleaveHi32(mv[i], mv[i+1])
	}
	for i := 0; i < 16; i += 4 {
		b[i+0] = interleaveLo64(a[i], a[i+2])
		b[i+1] = interleaveHi64(a[i], a[i+2])
		b[i+2] = interleaveLo64(a[i+1], a[i+3])
		b[i+3] = interleaveHi64(a[i+1], a[i+3])
	}
	for k := range 4 {
		vlo := concatPermute64(b[k], b[4+k], evenLanes64)
		vhi := concatPermute64(b[k], b[4+k], oddLanes64)
		wlo := concatPermute64(b[8+k], b[12+k], evenLanes64)
		whi := concatPermute64(b[8+k], b[12+k], oddLanes64)
		out[k] = concatPermute64(vlo, wlo, evenLanes64)
		out[8+k] = concatPermute64(vlo, wlo, oddLanes64)
		out[4+k] = concatPermute64(vhi, whi, evenLanes64)
		out[12+k] = concatPermute64(vhi, whi, oddLanes64)
	}
	for c := range 16 {
		for w := range 16 {
			want := uint32((c << 8) | w)
			if out[c][w] != want {
				t.Fatalf("transpose16AVX512 out[%d][%d] = %#x, want %#x", c, w, out[c][w], want)
			}
		}
	}

	// Verify storeTransposed8x16AVX512 model using cvLoIdx64 and cvHiIdx64.
	var cvs [16][8]uint32
	for k := range 4 {
		p := concatPermute64(b[k], b[4+k], cvLoIdx64)
		q := concatPermute64(b[k], b[4+k], cvHiIdx64)
		copy(cvs[k][:], p[:8])
		copy(cvs[k+8][:], p[8:])
		copy(cvs[k+4][:], q[:8])
		copy(cvs[k+12][:], q[8:])
	}
	for c := range 16 {
		for w := range 8 {
			want := uint32((c << 8) | w)
			if cvs[c][w] != want {
				t.Fatalf("storeTransposed8x16AVX512 cvs[%d][%d] = %#x, want %#x", c, w, cvs[c][w], want)
			}
		}
	}

	// Verify msgSchedule matches repeated BLAKE3 MSG_PERMUTATION across all 7 rounds.
	perm := [16]uint8{2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8}
	cur := [16]uint8{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
	for r := range 7 {
		if msgSchedule[r] != cur {
			t.Fatalf("msgSchedule[%d] = %v, want %v", r, msgSchedule[r], cur)
		}
		var next [16]uint8
		for i := range 16 {
			next[i] = cur[perm[i]]
		}
		cur = next
	}

	// Verify compressParents16AVX512WithScratch input transpose model:
	// 32 child CVs in[0..31] -> mv[w][p] = in[2*p][w] (w<8) and in[2*p+1][w-8] (w>=8).
	var inCVs [32][8]uint32
	for idx := range 32 {
		for w := range 8 {
			inCVs[idx][w] = uint32((idx << 8) | w)
		}
	}
	var pmv [16]zmm32
	for h := range 2 {
		var s, u [8]zmm32
		for j := range 8 {
			loParent := j + (j/4)*4
			hiParent := loParent + 4
			copy(s[j][:8], inCVs[2*loParent+h][:])
			copy(s[j][8:], inCVs[2*hiParent+h][:])
		}
		for i := 0; i < 8; i += 2 {
			u[i] = interleaveLo32(s[i], s[i+1])
			u[i+1] = interleaveHi32(s[i], s[i+1])
		}
		for i := 0; i < 8; i += 4 {
			s[i+0] = interleaveLo64(u[i], u[i+2])
			s[i+1] = interleaveHi64(u[i], u[i+2])
			s[i+2] = interleaveLo64(u[i+1], u[i+3])
			s[i+3] = interleaveHi64(u[i+1], u[i+3])
		}
		for k := range 4 {
			pmv[h*8+k] = concatPermute64(s[k], s[4+k], evenLanes64)
			pmv[h*8+4+k] = concatPermute64(s[k], s[4+k], oddLanes64)
		}
	}
	for p := range 16 {
		for w := range 8 {
			if got, want := pmv[w][p], inCVs[2*p][w]; got != want {
				t.Fatalf("compressParents16 left mv[%d][%d] = %#x, want %#x", w, p, got, want)
			}
			if got, want := pmv[8+w][p], inCVs[2*p+1][w]; got != want {
				t.Fatalf("compressParents16 right mv[%d][%d] = %#x, want %#x", 8+w, p, got, want)
			}
		}
	}

	// Verify acc4x16*AVX512 / store4x16HalfAVX512 output mapping across all 16 blocks x 16 words.
	var xofOut [MaxSIMD * BlockSize]byte
	for half := range 2 {
		baseWord := half * 8
		baseOff := half * 32
		for k := range 4 {
			p := concatPermute64(b[baseWord+k], b[baseWord+4+k], cvLoIdx64)
			q := concatPermute64(b[baseWord+k], b[baseWord+4+k], cvHiIdx64)
			write8 := func(off int, words []uint32) {
				for i, w := range words {
					binary.LittleEndian.PutUint32(xofOut[off+i*4:], w)
				}
			}
			off := k*64 + baseOff
			write8(0*64+off, p[:8])
			write8(8*64+off, p[8:])
			write8(4*64+off, q[:8])
			write8(12*64+off, q[8:])
		}
	}
	for blk := range 16 {
		for w := range 16 {
			got := binary.LittleEndian.Uint32(xofOut[blk*64+w*4:])
			want := uint32((blk << 8) | w)
			if got != want {
				t.Fatalf("acc4x16AVX512 xofOut[blk=%d][w=%d] = %#x, want %#x", blk, w, got, want)
			}
		}
	}
}
