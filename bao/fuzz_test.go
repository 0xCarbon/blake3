// SPDX-License-Identifier: Apache-2.0 OR MIT

package bao_test

import (
	"bytes"
	"encoding/binary"
	"io"
	"testing"

	"github.com/0xCarbon/blake3"
	"github.com/0xCarbon/blake3/bao"
)

func FuzzBaoRoundTrip(f *testing.F) {
	f.Add([]byte{}, uint8(0), false, uint16(0), uint16(0))
	f.Add([]byte("hello bao"), uint8(0), false, uint16(2), uint16(5))
	f.Add(bytes.Repeat([]byte{0x11}, 1024), uint8(0), true, uint16(0), uint16(1024))
	f.Add(bytes.Repeat([]byte{0x22}, 16384), uint8(0), false, uint16(1000), uint16(8000))
	f.Add(bytes.Repeat([]byte{0x33}, 16385), uint8(1), false, uint16(4096), uint16(12289))
	f.Add(bytes.Repeat([]byte{0x44}, 32768+13), uint8(0), true, uint16(0), uint16(32768))
	f.Add(bytes.Repeat([]byte{0x55}, 20000), uint8(4), false, uint16(100), uint16(19000))

	f.Fuzz(func(t *testing.T, data []byte, groupRaw uint8, outboard bool, sliceOff, sliceLen uint16) {
		if len(data) > 40*1024 {
			data = data[:40*1024]
		}
		group := int(groupRaw % 5)
		expRoot := blake3.Sum256(data)

		enc, root := bao.EncodeBuf(data, group, outboard)
		if root != expRoot {
			t.Fatalf("root mismatch (group=%d outboard=%v len=%d)", group, outboard, len(data))
		}
		if len(enc) != bao.EncodedSize(len(data), group, outboard) {
			t.Fatalf("EncodedSize=%d got %d", bao.EncodedSize(len(data), group, outboard), len(enc))
		}

		// EncodeAppend and serial Options must produce identical bytes.
		appended, rootA := bao.EncodeAppend([]byte("p:"), data, group, outboard)
		if rootA != root || !bytes.Equal(appended[2:], enc) {
			t.Fatal("EncodeAppend mismatch")
		}
		serialOpts := bao.Options{Group: group, Outboard: outboard, MaxThreads: 1}
		serialEnc, rootS := serialOpts.EncodeBuf(data)
		if rootS != root || !bytes.Equal(serialEnc, enc) {
			t.Fatal("Options(MaxThreads=1).EncodeBuf mismatch")
		}

		// Streaming Encode must match EncodeBuf byte-for-byte.
		streamOut := make([]byte, len(enc))
		streamRoot, err := bao.Encode(&sliceWriterAt{streamOut}, bytes.NewReader(data), int64(len(data)), group, outboard)
		if err != nil || streamRoot != root || !bytes.Equal(streamOut, enc) {
			t.Fatalf("streaming Encode mismatch: err=%v", err)
		}

		// VerifyBuf + Decode + single-bit corruption rejection.
		var decoded bytes.Buffer
		if outboard {
			if !bao.VerifyBuf(data, enc, group, root) || !serialOpts.VerifyBuf(data, enc, root) {
				t.Fatal("outboard VerifyBuf rejected valid encoding")
			}
			if ok, err := bao.Decode(&decoded, bytes.NewReader(data), bytes.NewReader(enc), group, root); err != nil || !ok {
				t.Fatalf("outboard Decode failed: ok=%v err=%v", ok, err)
			}
			if len(data) > 0 {
				bad := bytes.Clone(data)
				bad[int(sliceOff)%len(bad)] ^= 1
				if bao.VerifyBuf(bad, enc, group, root) {
					t.Fatal("outboard VerifyBuf accepted corrupted data")
				}
			}
		} else {
			if !bao.VerifyBuf(enc, nil, group, root) || !serialOpts.VerifyBuf(enc, nil, root) {
				t.Fatal("combined VerifyBuf rejected valid encoding")
			}
			if ok, err := bao.Decode(&decoded, bytes.NewReader(enc), nil, group, root); err != nil || !ok {
				t.Fatalf("combined Decode failed: ok=%v err=%v", ok, err)
			}
			if len(enc) > 8 {
				bad := bytes.Clone(enc)
				bad[8+int(sliceOff)%(len(bad)-8)] ^= 1
				if bao.VerifyBuf(bad, nil, group, root) {
					t.Fatal("combined VerifyBuf accepted corrupted encoding")
				}
			}
		}
		if !bytes.Equal(decoded.Bytes(), data) {
			t.Fatal("Decode output mismatch")
		}

		// Random-access slice proof round-trip on combined encodings.
		if !outboard && len(data) > 0 {
			off := uint64(int(sliceOff) % len(data))
			length := uint64(int(sliceLen)%(len(data)-int(off)) + 1)
			var sliceBuf bytes.Buffer
			if err := bao.ExtractSlice(&sliceBuf, bytes.NewReader(enc), nil, group, off, length); err != nil {
				t.Fatalf("ExtractSlice(off=%d len=%d): %v", off, length, err)
			}
			sb := sliceBuf.Bytes()
			got, ok := bao.VerifySlice(sb, group, off, length, root)
			if !ok || !bytes.Equal(got, data[off:off+length]) {
				t.Fatalf("VerifySlice mismatch (off=%d len=%d ok=%v)", off, length, ok)
			}
			gotA, okA := bao.VerifySliceAppend([]byte("x"), sb, group, off, length, root)
			if !okA || !bytes.Equal(gotA[1:], data[off:off+length]) {
				t.Fatalf("VerifySliceAppend mismatch (off=%d len=%d ok=%v)", off, length, okA)
			}
			var decSlice bytes.Buffer
			if okD, err := bao.DecodeSlice(&decSlice, bytes.NewReader(sb), group, off, length, root); err != nil || !okD || !bytes.Equal(decSlice.Bytes(), data[off:off+length]) {
				t.Fatalf("DecodeSlice mismatch: ok=%v err=%v", okD, err)
			}
		}

		// Aligned chunk verification on outboard encodings.
		if outboard && len(data) > 0 {
			groupSize := uint64(1024 << group)
			numGroups := (uint64(len(data)) + groupSize - 1) / groupSize
			gIdx := uint64(sliceOff) % numGroups
			off := gIdx * groupSize
			end := min(off+groupSize, uint64(len(data)))
			if !bao.VerifyChunk(data[off:end], enc, group, off, root) {
				t.Fatalf("VerifyChunk rejected valid group (group=%d off=%d)", group, off)
			}
		}
	})
}

func FuzzExtractSliceAtParity(f *testing.F) {
	f.Add([]byte{}, uint8(0), uint16(0), uint16(0), uint16(0))
	f.Add([]byte("a"), uint8(0), uint16(0), uint16(0), uint16(0))
	f.Add(bytes.Repeat([]byte{0x11}, 1025), uint8(0), uint16(1025), uint16(0), uint16(1))
	f.Add(bytes.Repeat([]byte{0x22}, 16384), uint8(0), uint16(1000), uint16(8000), uint16(7))
	f.Add(bytes.Repeat([]byte{0x33}, 32769), uint8(1), uint16(4095), uint16(12290), uint16(33))
	f.Add(bytes.Repeat([]byte{0x44}, 25000), uint8(4), uint16(100), uint16(19000), uint16(5))

	f.Fuzz(func(t *testing.T, data []byte, groupRaw uint8, offRaw, lenRaw, corruptPos uint16) {
		if len(data) > 40*1024 {
			data = data[:40*1024]
		}
		group := int(groupRaw % 7)
		dataLen := uint64(len(data))
		var off, length uint64
		if dataLen > 0 {
			off = uint64(offRaw) % (dataLen + 1)
			length = uint64(lenRaw) % (dataLen - off + 1)
		}

		combined, root := bao.EncodeBuf(data, group, false)
		outboard, _ := bao.EncodeBuf(data, group, true)

		// ExtractSliceAt (outboard + combined) must match ExtractSlice byte-for-byte.
		var wantBuf, gotObBuf, gotCombBuf bytes.Buffer
		if err := bao.ExtractSlice(&wantBuf, bytes.NewReader(combined), nil, group, off, length); err != nil {
			t.Fatalf("ExtractSlice: %v", err)
		}
		if err := bao.ExtractSliceAt(&gotObBuf, bytes.NewReader(data), bytes.NewReader(outboard), dataLen, group, off, length); err != nil {
			t.Fatalf("ExtractSliceAt outboard: %v", err)
		}
		if err := bao.ExtractSliceAt(&gotCombBuf, bytes.NewReader(combined), nil, dataLen, group, off, length); err != nil {
			t.Fatalf("ExtractSliceAt combined: %v", err)
		}
		want := wantBuf.Bytes()
		if !bytes.Equal(gotObBuf.Bytes(), want) {
			t.Fatalf("outboard ExtractSliceAt mismatch (group=%d len=%d [%d,+%d))", group, dataLen, off, length)
		}
		if !bytes.Equal(gotCombBuf.Bytes(), want) {
			t.Fatalf("combined ExtractSliceAt mismatch (group=%d len=%d [%d,+%d))", group, dataLen, off, length)
		}

		// VerifySlice + DecodeSlice + wrong-root rejection.
		got, ok := bao.VerifySlice(want, group, off, length, root)
		if !ok || !bytes.Equal(got, data[off:off+length]) {
			t.Fatalf("VerifySlice failed (group=%d len=%d [%d,+%d))", group, dataLen, off, length)
		}
		badRoot := root
		badRoot[0] ^= 1
		if _, ok := bao.VerifySlice(want, group, off, length, badRoot); ok {
			t.Fatalf("VerifySlice accepted wrong root (group=%d len=%d [%d,+%d))", group, dataLen, off, length)
		}
		var decBuf bytes.Buffer
		if okD, err := bao.DecodeSlice(&decBuf, bytes.NewReader(want), group, off, length, root); err != nil || !okD || !bytes.Equal(decBuf.Bytes(), data[off:off+length]) {
			t.Fatalf("DecodeSlice failed: ok=%v err=%v", okD, err)
		}

		// Sparse VerifyChunkWithProof parity + single-bit corruption rejection.
		ranges := bao.SliceOutboardRanges(dataLen, group, off, length)
		dr := bao.SliceDataRange(dataLen, group, off, length)
		proofParents := fetchProofParents(outboard, ranges)
		chunks := data[dr.Offset : dr.Offset+dr.Length]
		if !bao.VerifyChunkWithProof(chunks, proofParents, dataLen, group, dr.Offset, root) {
			t.Fatalf("VerifyChunkWithProof rejected valid proof (group=%d len=%d [%d,+%d))", group, dataLen, off, length)
		}
		if bao.VerifyChunkWithProof(chunks, proofParents, dataLen, group, dr.Offset, badRoot) {
			t.Fatalf("VerifyChunkWithProof accepted wrong root")
		}
		if len(chunks) > 0 {
			badChunks := bytes.Clone(chunks)
			badChunks[int(corruptPos)%len(badChunks)] ^= 1
			if bao.VerifyChunkWithProof(badChunks, proofParents, dataLen, group, dr.Offset, root) {
				t.Fatalf("VerifyChunkWithProof accepted corrupted chunk")
			}
		}
		if len(proofParents) > 0 {
			badParents := bytes.Clone(proofParents)
			badParents[int(corruptPos)%len(badParents)] ^= 1
			if bao.VerifyChunkWithProof(chunks, badParents, dataLen, group, dr.Offset, root) {
				t.Fatalf("VerifyChunkWithProof accepted corrupted parent")
			}
		}

		// Truncated ReadAt responses must return an error and never panic.
		if len(outboard) > 0 {
			cut := int(corruptPos) % len(outboard)
			_ = bao.ExtractSliceAt(io.Discard, bytes.NewReader(data), bytes.NewReader(outboard[:cut]), dataLen, group, off, length)
		}
		if len(combined) > 0 {
			cut := int(corruptPos) % len(combined)
			_ = bao.ExtractSliceAt(io.Discard, bytes.NewReader(combined[:cut]), nil, dataLen, group, off, length)
		}
	})
}

func FuzzBaoUntrustedInput(f *testing.F) {
	sample := bytes.Repeat([]byte("bao-fuzz-seed!"), 1200)
	comb, _ := bao.EncodeBuf(sample, 0, false)
	ob, _ := bao.EncodeBuf(sample, 0, true)
	var forged [8]byte
	binary.LittleEndian.PutUint64(forged[:], 1<<40)
	var maxHdr [8]byte
	binary.LittleEndian.PutUint64(maxHdr[:], ^uint64(0))

	f.Add(comb, sample, int8(0), uint64(0), uint64(len(sample)))
	f.Add(ob, sample, int8(0), uint64(1024), uint64(2048))
	f.Add(forged[:], []byte{}, int8(0), uint64(0), uint64(1<<32))
	f.Add(maxHdr[:], []byte{}, int8(0), uint64(0), uint64(0))
	f.Add([]byte{}, []byte{}, int8(-1), uint64(0), uint64(0))
	f.Add(ob, sample, int8(60), uint64(0), uint64(1024))

	f.Add(forged[:], []byte{}, int8(53), uint64(0), uint64(0))
	f.Add(maxHdr[:], []byte{}, int8(53), uint64(0), uint64(0))
	f.Add(maxHdr[:], []byte{}, int8(30), uint64(0), uint64(0))

	f.Fuzz(func(t *testing.T, enc, data []byte, groupRaw int8, offset, length uint64) {
		if len(enc) > 40*1024 {
			enc = enc[:40*1024]
		}
		if len(data) > 40*1024 {
			data = data[:40*1024]
		}
		group := int(groupRaw)
		root := blake3.Sum256(data)

		// Untrusted inputs must never panic or OOM across any Bao verifier/decoder/planner.
		_ = bao.VerifyBuf(enc, nil, group, root)
		_ = bao.VerifyBuf(data, enc, group, root)
		_, _ = bao.Decode(io.Discard, bytes.NewReader(enc), nil, group, root)
		_, _ = bao.Decode(io.Discard, bytes.NewReader(data), bytes.NewReader(enc), group, root)
		_, _ = bao.VerifySlice(enc, group, offset, length, root)
		_, _ = bao.VerifySliceAppend(nil, enc, group, offset, length, root)
		_, _ = bao.DecodeSlice(io.Discard, bytes.NewReader(enc), group, offset, length, root)
		_ = bao.VerifyChunk(data, enc, group, offset, root)
		_ = bao.VerifyChunkWithProof(data, enc, uint64(len(data)), group, offset, root)
		_ = bao.ExtractSlice(io.Discard, bytes.NewReader(enc), nil, group, offset, length)
		_ = bao.ExtractSliceAt(io.Discard, bytes.NewReader(enc), nil, uint64(len(data)), group, offset, length)
		_ = bao.ExtractSliceAt(io.Discard, bytes.NewReader(data), bytes.NewReader(enc), uint64(len(data)), group, offset, length)
		_ = bao.SliceDataRange(uint64(len(data)), group, offset, length)
		_ = bao.SliceOutboardRanges(uint64(len(data)), group, offset, length)
	})
}
