// SPDX-License-Identifier: Apache-2.0 OR MIT

package core

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/bits"
	"math/rand/v2"
	"testing"
)

var auditCounterBoundaries = []uint64{
	0,
	1,
	(1 << 32) - 16,
	(1 << 32) - 15,
	(1 << 32) - 8,
	(1 << 32) - 4,
	(1 << 32) - 2,
	(1 << 32) - 1,
	1 << 32,
	(1 << 63) - 1,
	math.MaxUint64 - 15,
	math.MaxUint64 - 7,
	math.MaxUint64 - 3,
	math.MaxUint64 - 1,
	math.MaxUint64,
}

func refMergeLeftBalanced(cvs [][8]uint32, key *[8]uint32, flags uint32) Node {
	if len(cvs) == 2 {
		return ParentNode(cvs[0], cvs[1], key, flags)
	}
	left := 1 << (bits.Len(uint(len(cvs)-1)) - 1)
	var lCV, rCV [8]uint32
	if left == 1 {
		lCV = cvs[0]
	} else {
		lCV = compressChainingValueGenericRef(refMergeLeftBalanced(cvs[:left], key, flags))
	}
	if len(cvs)-left == 1 {
		rCV = cvs[left]
	} else {
		rCV = compressChainingValueGenericRef(refMergeLeftBalanced(cvs[left:], key, flags))
	}
	return ParentNode(lCV, rCV, key, flags)
}

func compressChainingValueGenericRef(n Node) [8]uint32 {
	return compressChainingValueGeneric(&n.CV, &n.Block, n.Counter, n.BlockLen, n.Flags)
}

func refCompressChunkScalar(chunk []byte, key *[8]uint32, counter uint64, flags uint32) Node {
	n := Node{
		CV:       *key,
		Counter:  counter,
		BlockLen: BlockSize,
		Flags:    flags | FlagChunkStart,
	}
	if rest := (len(chunk) - 1) / BlockSize * BlockSize; rest > 0 {
		compressChunkBlocksGeneric(&n.CV, chunk[:rest], counter, flags)
		chunk = chunk[rest:]
		n.Flags &^= FlagChunkStart
	}
	n.Block = PadBlock(chunk)
	n.BlockLen = uint32(len(chunk))
	n.Flags |= FlagChunkEnd
	return n
}

func refTreeScalar(b []byte, key *[8]uint32, counter uint64, flags uint32) Node {
	if len(b) <= ChunkSize {
		return refCompressChunkScalar(b, key, counter, flags)
	}
	chunks := uint64(1) << (bits.Len(uint((len(b)-1)/ChunkSize)) - 1)
	l := compressChainingValueGenericRef(refTreeScalar(b[:chunks*ChunkSize], key, counter, flags))
	r := compressChainingValueGenericRef(refTreeScalar(b[chunks*ChunkSize:], key, counter+chunks, flags))
	return ParentNode(l, r, key, flags)
}

func TestCounterCarryBoundaries(t *testing.T) {
	rng := rand.New(rand.NewPCG(101, 202))
	var raw [MaxSIMD * ChunkSize]byte
	for i := range raw {
		raw[i] = byte(rng.Uint32())
	}
	var enc [BaoCombined16Size]byte
	for i := range enc {
		enc[i] = byte(rng.Uint32())
	}
	for i, off := range baoCombined16Offsets {
		copy(enc[off:off+ChunkSize], raw[i*ChunkSize:(i+1)*ChunkSize])
	}
	var key [8]uint32
	for i := range key {
		key[i] = rng.Uint32()
	}
	var block [16]uint32
	for i := range block {
		block[i] = rng.Uint32()
	}

	for _, ctr := range auditCounterBoundaries {
		// Single-node primitives.
		n := Node{CV: key, Block: block, Counter: ctr, BlockLen: 53, Flags: FlagKeyedHash | FlagRoot}
		var gotWords, wantWords [16]uint32
		Compress(&gotWords, &n.CV, &n.Block, n.Counter, n.BlockLen, n.Flags)
		compressNodeGeneric(&wantWords, &n.CV, &n.Block, n.Counter, n.BlockLen, n.Flags)
		if gotWords != wantWords {
			t.Fatalf("Compress(ctr=%#x) mismatch", ctr)
		}
		if ChainingValue(n) != compressChainingValueGeneric(&n.CV, &n.Block, n.Counter, n.BlockLen, n.Flags) {
			t.Fatalf("ChainingValue(ctr=%#x) mismatch", ctr)
		}
		if Sum256Node(&n) != sum256NodeGeneric(&n) {
			t.Fatalf("Sum256Node(ctr=%#x) mismatch", ctr)
		}
		var got512, want512 [64]byte
		Sum512NodeInto(&got512, &n)
		sum512NodeIntoGeneric(&want512, &n)
		if got512 != want512 {
			t.Fatalf("Sum512NodeInto(ctr=%#x) mismatch", ctr)
		}

		// CompressChunks across all widths 1..MaxSIMD.
		for numChunks := 1; numChunks <= MaxSIMD; numChunks++ {
			var gotCVs, wantCVs [MaxSIMD][8]uint32
			CompressChunks(&gotCVs, raw[:numChunks*ChunkSize], numChunks, &key, ctr, FlagKeyedHash)
			compressChunksGeneric(&wantCVs, raw[:numChunks*ChunkSize], numChunks, &key, ctr, FlagKeyedHash)
			for i := range numChunks {
				if gotCVs[i] != wantCVs[i] {
					t.Fatalf("CompressChunks(n=%d, ctr=%#x)[%d] mismatch", numChunks, ctr, i)
				}
			}
		}

		// CompressSlice across multi-chunk widths.
		for _, sz := range []int{0, 64, 1024, 2048, 3072, 4096, 8192, 12288, 16383, 16384} {
			got := CompressSlice(raw[:sz], &key, ctr, FlagKeyedHash)
			want := refTreeScalar(raw[:sz], &key, ctr, FlagKeyedHash)
			if got != want {
				t.Fatalf("CompressSlice(sz=%d, ctr=%#x) mismatch", sz, ctr)
			}
		}

		// CompressBlocks (16 blocks) and CompressBlocksRun (32 blocks = 2048 bytes).
		var gotBlk16, wantBlk16 [MaxSIMD * BlockSize]byte
		CompressBlocks(&gotBlk16, n)
		compressBlocksGeneric(&wantBlk16, n)
		if gotBlk16 != wantBlk16 {
			t.Fatalf("CompressBlocks(ctr=%#x) mismatch", ctr)
		}
		gotRun := make([]byte, 2*MaxSIMD*BlockSize)
		wantRun := make([]byte, 2*MaxSIMD*BlockSize)
		CompressBlocksRun(gotRun, &n)
		compressBlocksRunGeneric(wantRun, &n)
		if !bytes.Equal(gotRun, wantRun) {
			t.Fatalf("CompressBlocksRun(2048, ctr=%#x) mismatch", ctr)
		}

		// CompressBlocksN across odd and multi-batch lengths.
		for _, sz := range []int{0, 1, 63, 64, 65, 128, 256, 512, 1023, 1024, 1025, 2048} {
			gotN := make([]byte, sz)
			wantN := make([]byte, sz)
			CompressBlocksN(gotN, &n)
			compressBlocksNGeneric(wantN, &n)
			if !bytes.Equal(gotN, wantN) {
				t.Fatalf("CompressBlocksN(sz=%d, ctr=%#x) mismatch", sz, ctr)
			}
		}

		// CompressSubtree16 and CompressSubtree16Combined.
		for _, rootFlags := range []uint32{0, FlagRoot} {
			var g0, w0, c0 [2][8]uint32
			var g1, w1, c1 [4][8]uint32
			var g2, w2, c2 [8][8]uint32
			var g3, w3, c3 [MaxSIMD][8]uint32
			// Reference computed purely via scalar compressChunksGeneric + compressParentsGeneric.
			compressChunksGeneric(&w3, raw[:], MaxSIMD, &IV, ctr, 0)
			var scratch [MaxSIMD][8]uint32
			copy(scratch[:], w3[:])
			compressParentsGeneric(&scratch, 8, &IV, 0)
			copy(w2[:], scratch[:8])
			compressParentsGeneric(&scratch, 4, &IV, 0)
			copy(w1[:], scratch[:4])
			compressParentsGeneric(&scratch, 2, &IV, 0)
			copy(w0[:], scratch[:2])
			wantRoot := compressChainingValueGenericRef(ParentNode(w0[0], w0[1], &IV, rootFlags))

			gotRoot := CompressSubtree16(&g0, &g1, &g2, &g3, raw[:], ctr, rootFlags)
			if gotRoot != wantRoot || g0 != w0 || g1 != w1 || g2 != w2 || g3 != w3 {
				t.Fatalf("CompressSubtree16(ctr=%#x, flags=%#x) mismatch", ctr, rootFlags)
			}
			combRoot := CompressSubtree16Combined(&c0, &c1, &c2, &c3, enc[:], ctr, rootFlags)
			if combRoot != wantRoot || c0 != w0 || c1 != w1 || c2 != w2 || c3 != w3 {
				t.Fatalf("CompressSubtree16Combined(ctr=%#x, flags=%#x) mismatch", ctr, rootFlags)
			}
		}
	}
}

func TestDirectKeyBytesCVAndAliasing(t *testing.T) {
	rng := rand.New(rand.NewPCG(303, 404))
	var buf [ChunkSize]byte
	for i := range buf {
		buf[i] = byte(rng.Uint32())
	}
	var key [8]uint32
	for i := range key {
		key[i] = rng.Uint32()
	}
	keyBytes := CVToBytes(key)
	if BytesToCV(keyBytes[:]) != key {
		t.Fatal("BytesToCV(CVToBytes(key)) roundtrip mismatch")
	}

	// Little-endian serialization check for BytesToCV / CVToBytes / PutCV / WordsToBytes / PadBlock.
	leCV := [8]uint32{
		0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c,
		0x13121110, 0x17161514, 0x1b1a1918, 0x1f1e1d1c,
	}
	gotBytes := CVToBytes(leCV)
	for i := range 32 {
		if gotBytes[i] != byte(i) {
			t.Fatalf("CVToBytes little-endian byte %d = %#x, want %#x", i, gotBytes[i], i)
		}
	}
	if BytesToCV(gotBytes[:]) != leCV {
		t.Fatal("BytesToCV little-endian mismatch")
	}
	var putDst [32]byte
	PutCV(putDst[:], leCV)
	if putDst != gotBytes {
		t.Fatal("PutCV mismatch")
	}
	var w16 [16]uint32
	for i := range 16 {
		w16[i] = uint32(4*i) | uint32(4*i+1)<<8 | uint32(4*i+2)<<16 | uint32(4*i+3)<<24
	}
	wBytes := WordsToBytes(w16)
	for i := range 64 {
		if wBytes[i] != byte(i) {
			t.Fatalf("WordsToBytes byte %d = %#x, want %#x", i, wBytes[i], i)
		}
	}
	if PadBlock(wBytes[:]) != w16 {
		t.Fatal("PadBlock full-block little-endian mismatch")
	}

	flagsList := []uint32{
		0,
		FlagKeyedHash,
		FlagDeriveKeyContext,
		FlagDeriveKeyMaterial,
		FlagParent,
		FlagRoot,
		FlagKeyedHash | FlagRoot,
		FlagParent | FlagRoot,
	}

	// Exhaustive 0..64 block lengths across all flag combinations.
	for _, flags := range flagsList {
		for n := 0; n <= BlockSize; n++ {
			var want256 [32]byte
			var want512 [64]byte
			sum256BlockCVIntoGeneric(&want256, &key, buf[:n], flags)
			sum512BlockCVIntoGeneric(&want512, &key, buf[:n], flags)
			wantCV := compressCVBlockGeneric(&key, buf[:n], flags)

			var got256, gotKey256 [32]byte
			var got512, gotKey512 [64]byte
			Sum256BlockCVInto(&got256, &key, buf[:n], flags)
			Sum256BlockKeyBytesInto(&gotKey256, &keyBytes, buf[:n], flags)
			Sum512BlockCVInto(&got512, &key, buf[:n], flags)
			Sum512BlockKeyBytesInto(&gotKey512, &keyBytes, buf[:n], flags)
			gotCV := CompressCVBlock(&key, buf[:n], flags)

			if got256 != want256 || gotKey256 != want256 {
				t.Fatalf("Sum256Block*(len=%d, flags=%#x) mismatch", n, flags)
			}
			if got512 != want512 || gotKey512 != want512 {
				t.Fatalf("Sum512Block*(len=%d, flags=%#x) mismatch", n, flags)
			}
			if gotCV != wantCV {
				t.Fatalf("CompressCVBlock(len=%d, flags=%#x) mismatch", n, flags)
			}

			// Aliasing: out aliases b and/or key.
			var alias64 [64]byte
			copy(alias64[:], buf[:n])
			Sum256BlockCVInto((*[32]byte)(alias64[:32]), &key, alias64[:n], flags)
			if (*[32]byte)(alias64[:32]) != nil && [32]byte(alias64[:32]) != want256 {
				t.Fatalf("Sum256BlockCVInto alias(out==b[:32], len=%d, flags=%#x) mismatch", n, flags)
			}

			copy(alias64[:], buf[:n])
			Sum512BlockCVInto(&alias64, &key, alias64[:n], flags)
			if alias64 != want512 {
				t.Fatalf("Sum512BlockCVInto alias(out==b, len=%d, flags=%#x) mismatch", n, flags)
			}

			keyAlias32 := keyBytes
			Sum256BlockKeyBytesInto(&keyAlias32, &keyAlias32, buf[:n], flags)
			if keyAlias32 != want256 {
				t.Fatalf("Sum256BlockKeyBytesInto alias(out==key, len=%d, flags=%#x) mismatch", n, flags)
			}

			var keyAlias64 [64]byte
			copy(keyAlias64[0:32], keyBytes[:])
			Sum512BlockKeyBytesInto(&keyAlias64, (*[32]byte)(keyAlias64[0:32]), buf[:n], flags)
			if keyAlias64 != want512 {
				t.Fatalf("Sum512BlockKeyBytesInto alias(out[0:32]==key, len=%d, flags=%#x) mismatch", n, flags)
			}
			copy(keyAlias64[32:64], keyBytes[:])
			Sum512BlockKeyBytesInto(&keyAlias64, (*[32]byte)(keyAlias64[32:64]), buf[:n], flags)
			if keyAlias64 != want512 {
				t.Fatalf("Sum512BlockKeyBytesInto alias(out[32:64]==key, len=%d, flags=%#x) mismatch", n, flags)
			}
			if n <= 32 {
				// Triple alias: out[0:32] == key == b prefix.
				copy(keyAlias64[0:32], keyBytes[:])
				var wantSelf256 [32]byte
				var wantSelf512 [64]byte
				sum256BlockCVIntoGeneric(&wantSelf256, &key, keyBytes[:n], flags)
				sum512BlockCVIntoGeneric(&wantSelf512, &key, keyBytes[:n], flags)
				Sum256BlockKeyBytesInto((*[32]byte)(keyAlias64[0:32]), (*[32]byte)(keyAlias64[0:32]), keyAlias64[:n], flags)
				if [32]byte(keyAlias64[0:32]) != wantSelf256 {
					t.Fatalf("Sum256BlockKeyBytesInto triple-alias(len=%d, flags=%#x) mismatch", n, flags)
				}
				copy(keyAlias64[0:32], keyBytes[:])
				Sum512BlockKeyBytesInto(&keyAlias64, (*[32]byte)(keyAlias64[0:32]), keyAlias64[:n], flags)
				if keyAlias64 != wantSelf512 {
					t.Fatalf("Sum512BlockKeyBytesInto triple-alias(len=%d, flags=%#x) mismatch", n, flags)
				}
			}
		}

		// Chunk lengths 0..1024 (every boundary +/- 1 and full sweep).
		for n := 0; n <= ChunkSize; n++ {
			var want, gotCV, gotKey [32]byte
			sum256ChunkCVIntoGeneric(&want, &key, buf[:n], flags)
			Sum256ChunkCVInto(&gotCV, &key, buf[:n], flags)
			Sum256ChunkKeyBytesInto(&gotKey, &keyBytes, buf[:n], flags)
			if gotCV != want || gotKey != want {
				t.Fatalf("Sum256Chunk*(len=%d, flags=%#x) mismatch", n, flags)
			}
		}

		// Chunk aliasing: out aliases key and out aliases b head/tail.
		for _, n := range []int{0, 1, 32, 64, 65, 128, 512, 1023, 1024} {
			var want [32]byte
			sum256ChunkCVIntoGeneric(&want, &key, buf[:n], flags)

			aliasKey := keyBytes
			Sum256ChunkKeyBytesInto(&aliasKey, &aliasKey, buf[:n], flags)
			if aliasKey != want {
				t.Fatalf("Sum256ChunkKeyBytesInto alias(out==key, len=%d, flags=%#x) mismatch", n, flags)
			}

			var chunkAlias [ChunkSize]byte
			copy(chunkAlias[:], buf[:n])
			Sum256ChunkKeyBytesInto((*[32]byte)(chunkAlias[:32]), &keyBytes, chunkAlias[:n], flags)
			if [32]byte(chunkAlias[:32]) != want {
				t.Fatalf("Sum256ChunkKeyBytesInto alias(out==b[:32], len=%d, flags=%#x) mismatch", n, flags)
			}

			if n >= 32 {
				copy(chunkAlias[:], buf[:n])
				Sum256ChunkCVInto((*[32]byte)(chunkAlias[n-32:n]), &key, chunkAlias[:n], flags)
				if [32]byte(chunkAlias[n-32:n]) != want {
					t.Fatalf("Sum256ChunkCVInto alias(out==b[n-32:n], len=%d, flags=%#x) mismatch", n, flags)
				}
			}
		}
	}

	// Compress aliasing: cv aliasing out[0:8], out[4:12], out[8:16] and block aliasing out.
	var block [16]uint32
	for i := range block {
		block[i] = rng.Uint32()
	}
	for _, off := range []int{0, 4, 8} {
		var want [16]uint32
		cvCopy := [8]uint32(block[off : off+8])
		blkCopy := block
		compressNodeGeneric(&want, &cvCopy, &blkCopy, math.MaxUint32, 47, FlagKeyedHash|FlagRoot)

		// Alias out, cv, and block simultaneously.
		buf16 := block
		Compress(&buf16, (*[8]uint32)(buf16[off:off+8]), &buf16, math.MaxUint32, 47, FlagKeyedHash|FlagRoot)
		if buf16 != want {
			t.Fatalf("Compress alias(cv=out[%d:%d], block=out) mismatch:\ngot  %x\nwant %x", off, off+8, buf16, want)
		}

		// Also verify generic directly under aliasing.
		buf16Gen := block
		compressNodeGeneric(&buf16Gen, (*[8]uint32)(buf16Gen[off:off+8]), &buf16Gen, math.MaxUint32, 47, FlagKeyedHash|FlagRoot)
		if buf16Gen != want {
			t.Fatalf("compressNodeGeneric alias(cv=out[%d:%d], block=out) mismatch", off, off+8)
		}
	}
}

func TestCompressBlocksAccBoundariesAndWraparound(t *testing.T) {
	rng := rand.New(rand.NewPCG(505, 606))
	var node Node
	for i := range node.CV {
		node.CV[i] = rng.Uint32()
	}
	for i := range node.Block {
		node.Block[i] = rng.Uint32()
	}
	node.BlockLen = 41
	node.Flags = FlagChunkStart | FlagChunkEnd | FlagRoot | FlagKeyedHash

	boundaryLens := []int{0, 1, 2, 3, 4, 62, 63, 64, 65, 128, 255, 256, 512, 1023, 1024, 1025, 2048, 2049, 4096}
	ops := []XOFAccOp{XOFAccAdd16, XOFAccSub16, XOFAccMulAdd16, XOFAccAdd32, XOFAccSub32, XOFAccMulAdd32}
	weights := []uint32{0, 1, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF}

	naiveAccSafe := func(dst, xof []byte, op XOFAccOp, weight uint32) {
		switch op {
		case XOFAccAdd16:
			for i := 0; i+2 <= len(dst); i += 2 {
				binary.LittleEndian.PutUint16(dst[i:], binary.LittleEndian.Uint16(dst[i:])+binary.LittleEndian.Uint16(xof[i:]))
			}
		case XOFAccSub16:
			for i := 0; i+2 <= len(dst); i += 2 {
				binary.LittleEndian.PutUint16(dst[i:], binary.LittleEndian.Uint16(dst[i:])-binary.LittleEndian.Uint16(xof[i:]))
			}
		case XOFAccMulAdd16:
			w := uint16(weight)
			for i := 0; i+2 <= len(dst); i += 2 {
				binary.LittleEndian.PutUint16(dst[i:], binary.LittleEndian.Uint16(dst[i:])+binary.LittleEndian.Uint16(xof[i:])*w)
			}
		case XOFAccAdd32:
			for i := 0; i+4 <= len(dst); i += 4 {
				binary.LittleEndian.PutUint32(dst[i:], binary.LittleEndian.Uint32(dst[i:])+binary.LittleEndian.Uint32(xof[i:]))
			}
		case XOFAccSub32:
			for i := 0; i+4 <= len(dst); i += 4 {
				binary.LittleEndian.PutUint32(dst[i:], binary.LittleEndian.Uint32(dst[i:])-binary.LittleEndian.Uint32(xof[i:]))
			}
		case XOFAccMulAdd32:
			for i := 0; i+4 <= len(dst); i += 4 {
				binary.LittleEndian.PutUint32(dst[i:], binary.LittleEndian.Uint32(dst[i:])+binary.LittleEndian.Uint32(xof[i:])*weight)
			}
		}
	}

	// Test every boundary length, counter carry boundary, op, and guard bytes.
	const guard = byte(0x5A)
	for _, ctr := range []uint64{0, 1, (1 << 32) - 16, (1 << 32) - 15, (1 << 32) - 8, (1 << 32) - 4, (1 << 32) - 1, 1 << 32, (1 << 63) - 1, math.MaxUint64 - 15, math.MaxUint64 - 1} {
		node.Counter = ctr
		fullXOF := make([]byte, 4096)
		compressBlocksNGeneric(fullXOF, &node)

		for _, sz := range boundaryLens {
			initBuf := make([]byte, sz)
			for i := range initBuf {
				initBuf[i] = byte(rng.Uint32())
			}
			for _, op := range ops {
				ws := weights[:1]
				if op == XOFAccMulAdd16 || op == XOFAccMulAdd32 {
					ws = weights
				}
				for _, w := range ws {
					want := bytes.Clone(initBuf)
					naiveAccSafe(want, fullXOF[:sz], op, w)

					backing := make([]byte, sz+16)
					copy(backing, initBuf)
					for i := sz; i < len(backing); i++ {
						backing[i] = guard
					}
					origNode := node
					CompressBlocksAcc(backing[:sz], &node, op, w)
					if node != origNode {
						t.Fatal("CompressBlocksAcc mutated input Node")
					}
					if !bytes.Equal(backing[:sz], want) {
						t.Fatalf("CompressBlocksAcc mismatch: sz=%d ctr=%#x op=%d w=%#x", sz, ctr, op, w)
					}
					for i := sz; i < len(backing); i++ {
						if backing[i] != guard {
							t.Fatalf("CompressBlocksAcc overflowed guard byte: sz=%d op=%d +%d", sz, op, i-sz)
						}
					}

					// Generic path parity on exact same length & tail.
					gotGen := bytes.Clone(initBuf)
					compressBlocksAccGeneric(gotGen, &node, op, w)
					if !bytes.Equal(gotGen, want) {
						t.Fatalf("compressBlocksAccGeneric mismatch: sz=%d ctr=%#x op=%d w=%#x", sz, ctr, op, w)
					}
				}
			}
		}
	}

	// Explicit wraparound & zero cross-lane carry leakage check on 0xFFFF/0x0000/0xFFFFFFFF lanes.
	node.Counter = 0
	xof2048 := make([]byte, 2048)
	compressBlocksNGeneric(xof2048, &node)
	for _, fill := range []byte{0x00, 0xFF, 0x80, 0x7F} {
		initState := bytes.Repeat([]byte{fill}, 2048)
		for _, op := range ops {
			for _, w := range []uint32{0, 1, 0xFFFF, 0xFFFFFFFF} {
				want := bytes.Clone(initState)
				naiveAccSafe(want, xof2048, op, w)

				got := bytes.Clone(initState)
				CompressBlocksAcc(got, &node, op, w)
				if !bytes.Equal(got, want) {
					t.Fatalf("wraparound mismatch: fill=%#x op=%d w=%#x", fill, op, w)
				}
				gotGen := bytes.Clone(initState)
				compressBlocksAccGeneric(gotGen, &node, op, w)
				if !bytes.Equal(gotGen, want) {
					t.Fatalf("generic wraparound mismatch: fill=%#x op=%d w=%#x", fill, op, w)
				}
			}
		}
	}

	// Exact adversarial 0xFFFF+1, 0-1, 0xFFFFFFFF+1 targeted lane wraparound:
	// set dst lanes to (0 - xof) for Add (forces exact carry to 0x0000 across every lane),
	// and to (xof - 1) for Sub (forces exact borrow to 0xFFFF/0xFFFFFFFF across every lane).
	{
		dstAdd16 := make([]byte, 2048)
		dstSub16 := make([]byte, 2048)
		for i := 0; i < 2048; i += 2 {
			x := binary.LittleEndian.Uint16(xof2048[i:])
			binary.LittleEndian.PutUint16(dstAdd16[i:], -x)
			binary.LittleEndian.PutUint16(dstSub16[i:], x-1)
		}
		CompressBlocksAcc(dstAdd16, &node, XOFAccAdd16, 0)
		for i := 0; i < 2048; i += 2 {
			if got := binary.LittleEndian.Uint16(dstAdd16[i:]); got != 0 {
				t.Fatalf("Add16 lane %d carry leakage: got %#04x, want 0x0000", i/2, got)
			}
		}
		CompressBlocksAcc(dstSub16, &node, XOFAccSub16, 0)
		for i := 0; i < 2048; i += 2 {
			if got := binary.LittleEndian.Uint16(dstSub16[i:]); got != 0xFFFF {
				t.Fatalf("Sub16 lane %d borrow leakage: got %#04x, want 0xffff", i/2, got)
			}
		}

		dstAdd32 := make([]byte, 2048)
		dstSub32 := make([]byte, 2048)
		for i := 0; i < 2048; i += 4 {
			x := binary.LittleEndian.Uint32(xof2048[i:])
			binary.LittleEndian.PutUint32(dstAdd32[i:], -x)
			binary.LittleEndian.PutUint32(dstSub32[i:], x-1)
		}
		CompressBlocksAcc(dstAdd32, &node, XOFAccAdd32, 0)
		for i := 0; i < 2048; i += 4 {
			if got := binary.LittleEndian.Uint32(dstAdd32[i:]); got != 0 {
				t.Fatalf("Add32 lane %d carry leakage: got %#08x, want 0x00000000", i/4, got)
			}
		}
		CompressBlocksAcc(dstSub32, &node, XOFAccSub32, 0)
		for i := 0; i < 2048; i += 4 {
			if got := binary.LittleEndian.Uint32(dstSub32[i:]); got != 0xFFFFFFFF {
				t.Fatalf("Sub32 lane %d borrow leakage: got %#08x, want 0xffffffff", i/4, got)
			}
		}
	}

	// Invalid ops must never panic and must leave dst unchanged.
	for _, invalidOp := range []XOFAccOp{XOFAccOp(6), XOFAccOp(7), XOFAccOp(255)} {
		for _, sz := range []int{0, 1, 3, 64, 1024, 2048} {
			orig := bytes.Repeat([]byte{0xCC}, sz)
			got := bytes.Clone(orig)
			CompressBlocksAcc(got, &node, invalidOp, 0xFFFFFFFF)
			if !bytes.Equal(got, orig) {
				t.Fatalf("invalid op %d mutated dst (sz=%d)", invalidOp, sz)
			}
		}
	}
}

func TestTreeStackMergeEigentreeAndParallelEngine(t *testing.T) {
	rng := rand.New(rand.NewPCG(707, 808))
	var key [8]uint32
	for i := range key {
		key[i] = rng.Uint32()
	}

	// 1. MergeEigentree must panic explicitly for len < 2 (never fabricate zero sibling).
	for _, badLen := range []int{0, 1} {
		cvs := make([][8]uint32, badLen)
		if badLen == 1 {
			cvs[0] = key
		}
		func() {
			defer func() {
				if r := recover(); r == nil {
					t.Fatalf("MergeEigentree(len=%d) did not panic", badLen)
				}
			}()
			_ = MergeEigentree(cvs, &key, FlagKeyedHash)
		}()
	}

	// 2. MergeEigentree and CompressParents parity across both power-of-2 and arbitrary non-power-of-2 lengths.
	for pairs := 1; pairs <= MaxSIMD/2; pairs++ {
		var gotCVs, wantCVs [MaxSIMD][8]uint32
		for i := range 2 * pairs {
			for w := range 8 {
				v := rng.Uint32()
				gotCVs[i][w], wantCVs[i][w] = v, v
			}
		}
		CompressParents(&gotCVs, pairs, &key, FlagKeyedHash)
		compressParentsGeneric(&wantCVs, pairs, &key, FlagKeyedHash)
		for i := range pairs {
			if gotCVs[i] != wantCVs[i] {
				t.Fatalf("CompressParents(pairs=%d, FlagKeyedHash)[%d] mismatch", pairs, i)
			}
		}
	}
	for _, n := range []int{2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 128} {
		orig := make([][8]uint32, n)
		for i := range orig {
			for w := range 8 {
				orig[i][w] = rng.Uint32()
			}
		}
		for _, tc := range []struct {
			k     *[8]uint32
			flags uint32
		}{
			{&IV, 0},
			{&key, FlagKeyedHash},
		} {
			work := append([][8]uint32(nil), orig...)
			got := MergeEigentree(work, tc.k, tc.flags)
			want := refMergeLeftBalanced(orig, tc.k, tc.flags)
			if got != want {
				t.Fatalf("MergeEigentree(len=%d, flags=%#x) mismatch", n, tc.flags)
			}
		}
	}

	// 3. TreeStack monotonicity, Reset, and 54-level max depth safety (up to 2^54 - 1 pushed chunks).
	{
		ts := TreeStack{Key: key, Flags: FlagKeyedHash}
		for i := range 53 {
			ts.Stack[i] = [8]uint32{uint32(i + 1), uint32(i + 2), 3, 4, 5, 6, 7, 8}
		}
		ts.Counter = (1 << 53) - 1
		prev := ts.Counter
		leafCV := [8]uint32{9, 8, 7, 6, 5, 4, 3, 2}
		ts.PushSubtree(leafCV, 0)
		if ts.Counter != prev+1 || ts.Counter != 1<<53 {
			t.Fatalf("TreeStack counter after 53-carry = %#x, want %#x", ts.Counter, uint64(1<<53))
		}
		if !ts.HasSubtreeAtHeight(53) || ts.HasSubtreeAtHeight(0) {
			t.Fatalf("TreeStack height bits wrong after 53-carry: counter=%#x", ts.Counter)
		}

		// Fill all 54 slots (bits 0..53 set, Counter == (1<<54)-1) and Finalize.
		ts.Counter = (1 << 54) - 2
		for i := 1; i < 54; i++ {
			ts.Stack[i] = [8]uint32{uint32(i * 11), uint32(i * 13), 1, 2, 3, 4, 5, 6}
		}
		ts.PushSubtree(leafCV, 0)
		if ts.Counter != (1<<54)-1 {
			t.Fatalf("TreeStack max counter = %#x, want %#x", ts.Counter, uint64((1<<54)-1))
		}
		finalLeaf := CompressChunk([]byte("final-chunk"), &key, ts.Counter, FlagKeyedHash)
		gotRoot := ts.Finalize(finalLeaf)
		if gotRoot.Flags&FlagRoot == 0 {
			t.Fatal("TreeStack.Finalize did not set FlagRoot")
		}
		// Manual fold from height 0 to 53.
		wantNode := finalLeaf
		for i := range 54 {
			wantNode = ParentNode(ts.Stack[i], ChainingValue(wantNode), &key, FlagKeyedHash)
		}
		wantNode.Flags |= FlagRoot
		if gotRoot != wantNode {
			t.Fatal("TreeStack 54-level Finalize mismatch")
		}

		ts.Reset()
		if ts.Counter != 0 || ts.Key != key || ts.Flags != FlagKeyedHash {
			t.Fatal("TreeStack.Reset did not clear Counter while preserving Key and Flags")
		}
	}

	// 4. Eigentrees overflow safety near math.MaxUint64.
	{
		type etCase struct {
			counter uint64
			chunks  uint64
			want    []int
		}
		cases := []etCase{
			{0, 0, nil},
			{1 << 63, 1 << 63, []int{63}},
			{math.MaxUint64 - 15, 16, []int{4}},
			{math.MaxUint64 - 15, 15, []int{3, 2, 1, 0}},
			{16, 144, []int{4, 5, 6, 5}},
		}
		for _, tc := range cases {
			var got []int
			for h := range Eigentrees(tc.counter, tc.chunks) {
				got = append(got, h)
			}
			if len(got) != len(tc.want) {
				t.Fatalf("Eigentrees(%#x, %#x) = %v, want %v", tc.counter, tc.chunks, got, tc.want)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Fatalf("Eigentrees(%#x, %#x) = %v, want %v", tc.counter, tc.chunks, got, tc.want)
				}
			}
		}
	}

	// 5. CompressTree & CompressRoot across non-power-of-2 sizes, arbitrary/high counters, and maxThreads.
	maxSize := 540*1024 + 19 // > 512 KiB (exercises serial, <minParallelBufs, parallel static, parallel dynamic, and >32-buf serial)
	if !testing.Short() {
		maxSize = 2*1024*1024 + 13
	}
	big := make([]byte, maxSize)
	for i := 0; i < len(big); i += 19 {
		big[i] = byte(i*29 + i>>7)
	}
	sizes := []int{0, 1, 63, 64, 65, 1024, 1025, 16384, 16385, 32768, 49152, 65536, 131072, 131073, 147456, 262144, 540*1024 + 19}
	if !testing.Short() {
		sizes = append(sizes, 1048576+13, maxSize)
	}
	threads := []int{-1, 0, 1, 2, 3, 64}
	treeCounters := []uint64{0, 1, 7, (1 << 32) - 15, (1 << 32) - 1, 1 << 32, math.MaxUint64 - 200}

	for _, sz := range sizes {
		in := big[:sz]
		wantRoot := refTreeScalar(in, &key, 0, FlagKeyedHash)
		wantRoot.Flags |= FlagRoot
		for _, mt := range threads {
			if got := CompressRoot(in, &key, FlagKeyedHash, mt); got != wantRoot {
				t.Fatalf("CompressRoot(sz=%d, mt=%d) mismatch", sz, mt)
			}
		}
	}
	for _, sz := range []int{64, 16384, 131072, 147456, 540*1024 + 19} {
		in := big[:sz]
		for _, ctr := range treeCounters {
			want := refTreeScalar(in, &key, ctr, FlagKeyedHash)
			for _, mt := range threads {
				got := CompressTree(in, &key, ctr, FlagKeyedHash, mt)
				if got != want {
					t.Fatalf("CompressTree(sz=%d, ctr=%#x, mt=%d) mismatch", sz, ctr, mt)
				}
			}
		}
	}

	// 6. PushBuffersThreads & FinalizeTailBuffersThreads with non-zero aligned s.Counter.
	const bufsize = MaxSIMD * ChunkSize
	for _, prefixBufs := range []int{0, 1, 3, 8} {
		for _, tailBufs := range []int{1, 2, 7, 8, 9, 17} {
			totalBufs := prefixBufs + tailBufs
			if totalBufs < 2 || totalBufs*bufsize > len(big) {
				continue
			}
			in := big[:totalBufs*bufsize]
			want := refTreeScalar(in, &key, 0, FlagKeyedHash)
			want.Flags |= FlagRoot
			for _, mt := range threads {
				ts := TreeStack{Key: key, Flags: FlagKeyedHash}
				if prefixBufs > 0 {
					ts.PushBuffersThreads(in[:prefixBufs*bufsize], mt)
				}
				got := ts.FinalizeTailBuffersThreads(in[prefixBufs*bufsize:], mt)
				if got != want {
					t.Fatalf("PushBuffers/FinalizeTail(prefix=%d, tail=%d, mt=%d) mismatch", prefixBufs, tailBufs, mt)
				}
			}
		}
	}
}
