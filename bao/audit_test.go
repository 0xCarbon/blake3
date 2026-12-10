package bao_test

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"math"
	"math/bits"
	"os"
	"sync"
	"testing"

	"github.com/0xCarbon/blake3"
	"github.com/0xCarbon/blake3/bao"
	"github.com/0xCarbon/blake3/core"
)

// refBaoEncode is an independent, textbook implementation of the official Bao
// specification (pre-order tree layout with 8-byte LE length prefix and
// leftSplit = largest power of two strictly less than bufLen).
func refBaoEncode(data []byte, group int, outboard bool) ([]byte, [32]byte) {
	groupSize := 1024 << uint(group)
	var out []byte
	out = binary.LittleEndian.AppendUint64(out, uint64(len(data)))

	var hashLeaf func(p []byte, chunkCounter uint64, flags uint32) [8]uint32
	hashLeaf = func(p []byte, chunkCounter uint64, flags uint32) [8]uint32 {
		if len(p) <= core.ChunkSize {
			n := core.CompressChunk(p, &core.IV, chunkCounter, 0)
			n.Flags |= flags
			return core.ChainingValue(n)
		}
		mid := 1 << (bits.Len(uint(len(p)-1)) - 1)
		l := hashLeaf(p[:mid], chunkCounter, 0)
		r := hashLeaf(p[mid:], chunkCounter+uint64(mid/core.ChunkSize), 0)
		return core.ChainingValue(core.ParentNode(l, r, &core.IV, flags))
	}

	var rec func(p []byte, chunkCounter uint64, flags uint32) ([8]uint32, []byte)
	rec = func(p []byte, chunkCounter uint64, flags uint32) ([8]uint32, []byte) {
		if len(p) <= groupSize {
			cv := hashLeaf(p, chunkCounter, flags)
			if outboard {
				return cv, nil
			}
			return cv, bytes.Clone(p)
		}
		mid := 1 << (bits.Len(uint(len(p)-1)) - 1)
		lcv, lbytes := rec(p[:mid], chunkCounter, 0)
		rcv, rbytes := rec(p[mid:], chunkCounter+uint64(mid/core.ChunkSize), 0)
		var buf []byte
		lraw := core.CVToBytes(lcv)
		rraw := core.CVToBytes(rcv)
		buf = append(buf, lraw[:]...)
		buf = append(buf, rraw[:]...)
		buf = append(buf, lbytes...)
		buf = append(buf, rbytes...)
		return core.ChainingValue(core.ParentNode(lcv, rcv, &core.IV, flags)), buf
	}

	rootCV, body := rec(data, 0, core.FlagRoot)
	out = append(out, body...)
	return out, core.CVToBytes(rootCV)
}

// refBaoSlice is a textbook Bao specification slice extractor operating
// directly on raw input bytes.
func refBaoSlice(data []byte, group int, offset, length uint64) []byte {
	dataLen := uint64(len(data))
	groupSize := uint64(1024) << uint(group)
	var effStart, effEnd uint64
	if dataLen > 0 {
		if length == 0 {
			s := offset
			if s == dataLen {
				s = dataLen - 1
			}
			effStart, effEnd = s, s+1
		} else {
			effStart, effEnd = offset, offset+length
		}
	}

	var hashLeaf func(p []byte, chunkCounter uint64, flags uint32) [8]uint32
	hashLeaf = func(p []byte, chunkCounter uint64, flags uint32) [8]uint32 {
		if len(p) <= core.ChunkSize {
			n := core.CompressChunk(p, &core.IV, chunkCounter, 0)
			n.Flags |= flags
			return core.ChainingValue(n)
		}
		mid := 1 << (bits.Len(uint(len(p)-1)) - 1)
		l := hashLeaf(p[:mid], chunkCounter, 0)
		r := hashLeaf(p[mid:], chunkCounter+uint64(mid/core.ChunkSize), 0)
		return core.ChainingValue(core.ParentNode(l, r, &core.IV, flags))
	}

	overlaps := func(pos, n uint64) bool {
		if n == 0 {
			return true
		}
		return pos < effEnd && effStart < pos+n
	}

	var rec func(pos uint64, p []byte, flags uint32) ([8]uint32, []byte)
	rec = func(pos uint64, p []byte, flags uint32) ([8]uint32, []byte) {
		n := uint64(len(p))
		in := overlaps(pos, n)
		if n <= groupSize {
			cv := hashLeaf(p, pos/core.ChunkSize, flags)
			if !in {
				return cv, nil
			}
			return cv, bytes.Clone(p)
		}
		mid := uint64(1) << (bits.Len64(n-1) - 1)
		lcv, lbytes := rec(pos, p[:mid], 0)
		rcv, rbytes := rec(pos+mid, p[mid:], 0)
		cv := core.ChainingValue(core.ParentNode(lcv, rcv, &core.IV, flags))
		if !in {
			return cv, nil
		}
		var buf []byte
		lraw := core.CVToBytes(lcv)
		rraw := core.CVToBytes(rcv)
		buf = append(buf, lraw[:]...)
		buf = append(buf, rraw[:]...)
		buf = append(buf, lbytes...)
		buf = append(buf, rbytes...)
		return cv, buf
	}

	out := binary.LittleEndian.AppendUint64(nil, dataLen)
	_, body := rec(0, data, core.FlagRoot)
	return append(out, body...)
}

func makeSpecPattern(n int) []byte {
	// Official BLAKE3/Bao test-vector byte pattern: i % 251.
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(i % 251)
	}
	return b
}

func TestAuditOfficialBaoSpecCompatibility(t *testing.T) {
	// 1. Parse official BLAKE3/Bao test vectors from testdata/vectors.json
	//    (pattern byte(i % 251)) and verify exact root and tree encodings.
	rawVec, err := os.ReadFile("../testdata/vectors.json")
	if err != nil {
		t.Fatal(err)
	}
	var vectors struct {
		Cases []struct {
			InputLen int    `json:"input_len"`
			Hash     string `json:"hash"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(rawVec, &vectors); err != nil {
		t.Fatal(err)
	}

	full := makeSpecPattern(131073)
	for _, tc := range vectors.Cases {
		in := full[:tc.InputLen]
		wantHex := tc.Hash[:64]
		comb, rootC := bao.EncodeBuf(in, 0, false)
		ob, rootO := bao.EncodeBuf(in, 0, true)
		if toHex(rootC[:]) != wantHex || rootC != rootO {
			t.Fatalf("vector input_len=%d: bao root=%x/%x want %s", tc.InputLen, rootC, rootO, wantHex)
		}
		refComb, refRoot := refBaoEncode(in, 0, false)
		refOb, _ := refBaoEncode(in, 0, true)
		if refRoot != rootC || !bytes.Equal(comb, refComb) || !bytes.Equal(ob, refOb) {
			t.Fatalf("vector input_len=%d: ref Bao encoding mismatch", tc.InputLen)
		}
	}

	// Verify exact bit-for-bit parity against the independent spec reference across
	// combined, outboard, streaming Encode, Decode, ExtractSlice, ExtractSliceAt,
	// VerifySlice, and DecodeSlice.
	sizes := []int{
		0, 1, 63, 64, 65, 1023, 1024, 1025,
		2047, 2048, 2049, 3072, 4095, 4096, 4097,
		8191, 8192, 8193, 16383, 16384, 16385,
		32768, 32769, 65536, 131072, 131073,
	}

	for _, group := range []int{0, 1, 2, 4, 5, 6} {
		for _, size := range sizes {
			in := full[:size]
			for _, outboard := range []bool{false, true} {
				refEnc, refRoot := refBaoEncode(in, group, outboard)
				gotEnc, gotRoot := bao.EncodeBuf(in, group, outboard)
				if gotRoot != refRoot {
					t.Fatalf("group=%d size=%d outboard=%v: root mismatch", group, size, outboard)
				}
				if !bytes.Equal(gotEnc, refEnc) {
					t.Fatalf("group=%d size=%d outboard=%v: encoding mismatch (got %d B want %d B)", group, size, outboard, len(gotEnc), len(refEnc))
				}
				if gotSz := bao.EncodedSize(size, group, outboard); gotSz != len(refEnc) {
					t.Fatalf("EncodedSize(%d, %d, %v)=%d want %d", size, group, outboard, gotSz, len(refEnc))
				}

				// Streaming Encode parity (including group >= 5 TreeStack streaming path).
				streamEnc := make([]byte, len(refEnc))
				streamRoot, err := bao.Encode(&sliceWriterAt{streamEnc}, bytes.NewReader(in), int64(size), group, outboard)
				if err != nil || streamRoot != refRoot || !bytes.Equal(streamEnc, refEnc) {
					t.Fatalf("streaming Encode(group=%d size=%d outboard=%v): err=%v match=%v", group, size, outboard, err, bytes.Equal(streamEnc, refEnc))
				}

				// Decode parity (including group >= 5 readLeafGroup path).
				var dec bytes.Buffer
				var ok bool
				if outboard {
					ok, err = bao.Decode(&dec, bytes.NewReader(in), bytes.NewReader(gotEnc), group, gotRoot)
				} else {
					ok, err = bao.Decode(&dec, bytes.NewReader(gotEnc), nil, group, gotRoot)
				}
				if err != nil || !ok || !bytes.Equal(dec.Bytes(), in) {
					t.Fatalf("Decode(group=%d size=%d outboard=%v): ok=%v err=%v", group, size, outboard, ok, err)
				}
			}

			// Reference slice parity for representative ranges.
			if size <= 32769 && (group == 0 || group == 1 || group == 4 || group == 5) {
				comb, root := bao.EncodeBuf(in, group, false)
				ob, _ := bao.EncodeBuf(in, group, true)
				var sliceCases [][2]uint64
				if size == 0 {
					sliceCases = [][2]uint64{{0, 0}}
				} else {
					s := uint64(size)
					sliceCases = [][2]uint64{
						{0, 0},
						{0, 1},
						{0, s},
						{s / 2, 0},
						{s / 2, 1},
						{s / 2, s - s/2},
						{s - 1, 1},
						{s, 0},
					}
					if s > 2050 {
						sliceCases = append(sliceCases, [2]uint64{1023, 1026}, [2]uint64{1024, 1025})
					}
				}
				for _, sc := range sliceCases {
					off, length := sc[0], sc[1]
					wantSlice := refBaoSlice(in, group, off, length)
					var gotComb, gotOb, gotEx bytes.Buffer
					if err := bao.ExtractSlice(&gotEx, bytes.NewReader(comb), nil, group, off, length); err != nil {
						t.Fatalf("ExtractSlice(g=%d sz=%d [%d,+%d)): %v", group, size, off, length, err)
					}
					if err := bao.ExtractSliceAt(&gotComb, bytes.NewReader(comb), nil, uint64(size), group, off, length); err != nil {
						t.Fatalf("ExtractSliceAt combined(g=%d sz=%d [%d,+%d)): %v", group, size, off, length, err)
					}
					if err := bao.ExtractSliceAt(&gotOb, bytes.NewReader(in), bytes.NewReader(ob), uint64(size), group, off, length); err != nil {
						t.Fatalf("ExtractSliceAt outboard(g=%d sz=%d [%d,+%d)): %v", group, size, off, length, err)
					}
					if !bytes.Equal(gotEx.Bytes(), wantSlice) || !bytes.Equal(gotComb.Bytes(), wantSlice) || !bytes.Equal(gotOb.Bytes(), wantSlice) {
						t.Fatalf("slice spec mismatch (g=%d sz=%d [%d,+%d))", group, size, off, length)
					}
					got, ok := bao.VerifySlice(wantSlice, group, off, length, root)
					if !ok || !bytes.Equal(got, in[off:off+length]) {
						t.Fatalf("VerifySlice failed (g=%d sz=%d [%d,+%d))", group, size, off, length)
					}
					var ds bytes.Buffer
					if ok, err := bao.DecodeSlice(&ds, bytes.NewReader(wantSlice), group, off, length, root); err != nil || !ok || !bytes.Equal(ds.Bytes(), in[off:off+length]) {
						t.Fatalf("DecodeSlice failed (g=%d sz=%d [%d,+%d)): ok=%v err=%v", group, size, off, length, ok, err)
					}
				}
			}
		}
	}

	// Verify golden files from testdata/ decode and slice-verify identically.
	goldenComb, err := os.ReadFile("../testdata/bao-golden.bao")
	if err != nil {
		t.Fatal(err)
	}
	goldenOb, err := os.ReadFile("../testdata/bao-golden.obao")
	if err != nil {
		t.Fatal(err)
	}
	goldenRoot := blake3.Sum256(rawVec)
	if !bao.VerifyBuf(goldenComb, nil, 0, goldenRoot) || !bao.VerifyBuf(rawVec, goldenOb, 0, goldenRoot) {
		t.Fatal("golden vectors failed VerifyBuf")
	}
	var decGolden bytes.Buffer
	if ok, err := bao.Decode(&decGolden, bytes.NewReader(goldenComb), nil, 0, goldenRoot); err != nil || !ok || !bytes.Equal(decGolden.Bytes(), rawVec) {
		t.Fatalf("golden combined Decode failed: ok=%v err=%v", ok, err)
	}
	decGolden.Reset()
	if ok, err := bao.Decode(&decGolden, bytes.NewReader(rawVec), bytes.NewReader(goldenOb), 0, goldenRoot); err != nil || !ok || !bytes.Equal(decGolden.Bytes(), rawVec) {
		t.Fatalf("golden outboard Decode failed: ok=%v err=%v", ok, err)
	}
	var goldenSlice bytes.Buffer
	if err := bao.ExtractSliceAt(&goldenSlice, bytes.NewReader(rawVec), bytes.NewReader(goldenOb), uint64(len(rawVec)), 0, 1000, 5000); err != nil {
		t.Fatal(err)
	}
	if got, ok := bao.VerifySlice(goldenSlice.Bytes(), 0, 1000, 5000, goldenRoot); !ok || !bytes.Equal(got, rawVec[1000:6000]) {
		t.Fatal("golden slice VerifySlice failed")
	}
}

func TestAuditEncodedSizeExhaustiveAndBounds(t *testing.T) {
	// Exhaustively check EncodedSize across all dataLen in [0, 131073] and group in [0, 6].
	for group := range 7 {
		groupSize := 1024 << uint(group)
		for dataLen := range 131074 {
			parents := 0
			if dataLen > 0 {
				parents = (dataLen - 1) / groupSize
			}
			wantOb := 8 + parents*64
			wantComb := wantOb + dataLen
			if got := bao.EncodedSize(dataLen, group, true); got != wantOb {
				t.Fatalf("EncodedSize(%d, %d, true) = %d, want %d", dataLen, group, got, wantOb)
			}
			if got := bao.EncodedSize(dataLen, group, false); got != wantComb {
				t.Fatalf("EncodedSize(%d, %d, false) = %d, want %d", dataLen, group, got, wantComb)
			}
		}
	}

	// Negative dataLen, invalid groups, and int overflow must return 0 without panicking.
	for _, badLen := range []int{-1, -1024, math.MinInt} {
		for _, g := range []int{0, 4, 53} {
			for _, ob := range []bool{false, true} {
				if got := bao.EncodedSize(badLen, g, ob); got != 0 {
					t.Fatalf("EncodedSize(%d, %d, %v) = %d, want 0", badLen, g, ob, got)
				}
			}
		}
	}
	for _, badGroup := range []int{math.MinInt, -100, -1, 54, 55, 63, 64, 65, 1000, math.MaxInt} {
		if got := bao.EncodedSize(1024, badGroup, false); got != 0 {
			t.Fatalf("EncodedSize(1024, %d, false) = %d, want 0", badGroup, got)
		}
		if got := bao.EncodedSize(1024, badGroup, true); got != 0 {
			t.Fatalf("EncodedSize(1024, %d, true) = %d, want 0", badGroup, got)
		}
	}
	// Combined overflow at math.MaxInt and math.MaxInt - 7 (even for group=53).
	if got := bao.EncodedSize(math.MaxInt, 0, false); got != 0 {
		t.Fatalf("EncodedSize(MaxInt, 0, false) = %d, want 0", got)
	}
	if got := bao.EncodedSize(math.MaxInt-7, 53, false); got != 0 {
		t.Fatalf("EncodedSize(MaxInt-7, 53, false) = %d, want 0", got)
	}
	if got := bao.EncodedSize(math.MaxInt-8, 53, false); got != math.MaxInt {
		t.Fatalf("EncodedSize(MaxInt-8, 53, false) = %d, want %d", got, math.MaxInt)
	}
	if got := bao.EncodedSize(math.MaxInt, 53, true); got != 8 {
		t.Fatalf("EncodedSize(MaxInt, 53, true) = %d, want 8", got)
	}
}

func TestAuditSingleBitFlipExhaustion(t *testing.T) {
	// Exhaustive bit-flip verification:
	// - Every single BIT of header, parents, and chunks for small/medium trees.
	// - Every single BYTE (with multiple bit masks) for multi-level trees (group=0 and group=4).
	full := makeSpecPattern(49153)

	bitExhaustCases := []struct {
		group int
		size  int
	}{
		{0, 1},
		{0, 1024},
		{0, 1025},
		{0, 2048},
		{0, 2049},
	}
	for _, tc := range bitExhaustCases {
		in := full[:tc.size]
		comb, root := bao.EncodeBuf(in, tc.group, false)
		ob, _ := bao.EncodeBuf(in, tc.group, true)
		dataLen := uint64(tc.size)

		// Flip EVERY SINGLE BIT in combined encoding (under -race, every bit of
		// header+parents and rotating bit per payload byte so scalar -race stays crisp).
		for pos := range comb {
			for bit := range uint(8) {
				if raceEnabled && pos >= 200 && bit != uint(pos&7) {
					continue
				}
				mask := byte(1 << bit)
				comb[pos] ^= mask
				if bao.VerifyBuf(comb, nil, tc.group, root) {
					t.Fatalf("comb VerifyBuf accepted bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				if ok, _ := bao.Decode(io.Discard, bytes.NewReader(comb), nil, tc.group, root); ok {
					t.Fatalf("comb Decode accepted bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				if _, ok := bao.VerifySlice(comb, tc.group, 0, dataLen, root); ok {
					t.Fatalf("VerifySlice accepted bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				if _, ok := bao.VerifySliceAppend(nil, comb, tc.group, 0, dataLen, root); ok {
					t.Fatalf("VerifySliceAppend accepted bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				if ok, _ := bao.DecodeSlice(io.Discard, bytes.NewReader(comb), tc.group, 0, dataLen, root); ok {
					t.Fatalf("DecodeSlice accepted bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				comb[pos] ^= mask
			}
		}

		// Flip EVERY SINGLE BIT in outboard encoding (header + parents).
		for pos := range ob {
			for bit := range uint(8) {
				mask := byte(1 << bit)
				ob[pos] ^= mask
				if bao.VerifyBuf(in, ob, tc.group, root) {
					t.Fatalf("ob VerifyBuf accepted bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				if ok, _ := bao.Decode(io.Discard, bytes.NewReader(in), bytes.NewReader(ob), tc.group, root); ok {
					t.Fatalf("ob Decode accepted bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				if bao.VerifyChunk(in, ob, tc.group, 0, root) {
					t.Fatalf("VerifyChunk accepted ob bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				if pos >= 8 {
					if bao.VerifyChunkWithProof(in, ob[8:], dataLen, tc.group, 0, root) {
						t.Fatalf("VerifyChunkWithProof accepted parent bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
					}
				}
				ob[pos] ^= mask
			}
		}

		// Flip EVERY SINGLE BIT in raw data (outboard mode).
		dataCopy := bytes.Clone(in)
		for pos := range dataCopy {
			for bit := range uint(8) {
				if raceEnabled && bit != uint(pos&7) {
					continue
				}
				mask := byte(1 << bit)
				dataCopy[pos] ^= mask
				if bao.VerifyBuf(dataCopy, ob, tc.group, root) {
					t.Fatalf("ob VerifyBuf accepted data bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				if ok, _ := bao.Decode(io.Discard, bytes.NewReader(dataCopy), bytes.NewReader(ob), tc.group, root); ok {
					t.Fatalf("ob Decode accepted data bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				if bao.VerifyChunk(dataCopy, ob, tc.group, 0, root) {
					t.Fatalf("VerifyChunk accepted data bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				if bao.VerifyChunkWithProof(dataCopy, ob[8:], dataLen, tc.group, 0, root) {
					t.Fatalf("VerifyChunkWithProof accepted data bit flip (g=%d sz=%d byte=%d bit=%d)", tc.group, tc.size, pos, bit)
				}
				dataCopy[pos] ^= mask
			}
		}
	}

	// Multi-level trees (group=0: 4 KiB+1, 16 KiB SIMD subtree, 16 KiB+1;
	// group=4: 16 KiB+1, 32 KiB+1 multi-level):
	// flip EVERY single byte position in header, parents, and chunks, plus every
	// byte of interior slice proofs and sparse VerifyChunkWithProof.
	multiCases := []struct {
		group int
		size  int
		off   uint64
		len   uint64
	}{
		{0, 4097, 1024, 2049},
		{0, 16384, 2048, 8192},
		{0, 16385, 1024, 15361},
		{4, 16385, 0, 16385},
		{4, 32769, 16384, 16385},
	}
	for _, tc := range multiCases {
		in := full[:tc.size]
		dataLen := uint64(tc.size)
		comb, root := bao.EncodeBuf(in, tc.group, false)
		ob, _ := bao.EncodeBuf(in, tc.group, true)

		// Every byte position in full combined encoding (VerifyBuf on all bytes;
		// VerifySlice/VerifySliceAppend/Decode/DecodeSlice on header + all parents + strided chunks,
		// and all bytes for size <= 4097).
		for pos := range comb {
			if raceEnabled && pos >= 8+256 && pos%19 != 0 {
				continue
			}
			comb[pos] ^= 0x01
			if bao.VerifyBuf(comb, nil, tc.group, root) {
				t.Fatalf("multi comb VerifyBuf accepted flip at %d (g=%d sz=%d)", pos, tc.group, tc.size)
			}
			fullCheck := tc.size <= 4097 || pos < 8+256 || pos%17 == 0
			if fullCheck {
				if _, ok := bao.VerifySlice(comb, tc.group, 0, dataLen, root); ok {
					t.Fatalf("multi VerifySlice accepted flip at %d (g=%d sz=%d)", pos, tc.group, tc.size)
				}
				if _, ok := bao.VerifySliceAppend(nil, comb, tc.group, 0, dataLen, root); ok {
					t.Fatalf("multi VerifySliceAppend accepted flip at %d (g=%d sz=%d)", pos, tc.group, tc.size)
				}
			}
			if pos < 8+256 || pos%67 == 0 {
				if ok, _ := bao.Decode(io.Discard, bytes.NewReader(comb), nil, tc.group, root); ok {
					t.Fatalf("multi comb Decode accepted flip at %d (g=%d sz=%d)", pos, tc.group, tc.size)
				}
				if ok, _ := bao.DecodeSlice(io.Discard, bytes.NewReader(comb), tc.group, 0, dataLen, root); ok {
					t.Fatalf("multi DecodeSlice accepted flip at %d (g=%d sz=%d)", pos, tc.group, tc.size)
				}
			}
			comb[pos] ^= 0x01
		}

		// Every byte position in full outboard encoding (header + every parent byte).
		for pos := range ob {
			ob[pos] ^= 0x80
			if bao.VerifyBuf(in, ob, tc.group, root) {
				t.Fatalf("multi ob VerifyBuf accepted flip at %d (g=%d sz=%d)", pos, tc.group, tc.size)
			}
			if bao.VerifyChunk(in, ob, tc.group, 0, root) {
				t.Fatalf("multi VerifyChunk accepted ob flip at %d (g=%d sz=%d)", pos, tc.group, tc.size)
			}
			if pos >= 8 && bao.VerifyChunkWithProof(in, ob[8:], dataLen, tc.group, 0, root) {
				t.Fatalf("multi VerifyChunkWithProof accepted parent flip at %d (g=%d sz=%d)", pos, tc.group, tc.size)
			}
			if pos < 8 || pos%7 == 0 {
				if ok, _ := bao.Decode(io.Discard, bytes.NewReader(in), bytes.NewReader(ob), tc.group, root); ok {
					t.Fatalf("multi ob Decode accepted flip at %d (g=%d sz=%d)", pos, tc.group, tc.size)
				}
			}
			ob[pos] ^= 0x80
		}

		// Every byte position in interior slice proof (parents + chunks) and sparse proof.
		var sliceBuf bytes.Buffer
		if err := bao.ExtractSliceAt(&sliceBuf, bytes.NewReader(in), bytes.NewReader(ob), dataLen, tc.group, tc.off, tc.len); err != nil {
			t.Fatal(err)
		}
		sb := sliceBuf.Bytes()
		for pos := 8; pos < len(sb); pos++ {
			if raceEnabled && pos >= 8+256 && pos%19 != 0 {
				continue
			}
			sb[pos] ^= 0x04
			if _, ok := bao.VerifySliceAppend(nil, sb, tc.group, tc.off, tc.len, root); ok {
				t.Fatalf("interior VerifySliceAppend accepted flip at %d (g=%d sz=%d [%d,+%d))", pos, tc.group, tc.size, tc.off, tc.len)
			}
			if pos < 8+256 || pos%61 == 0 {
				if _, ok := bao.VerifySlice(sb, tc.group, tc.off, tc.len, root); ok {
					t.Fatalf("interior VerifySlice accepted flip at %d (g=%d sz=%d [%d,+%d))", pos, tc.group, tc.size, tc.off, tc.len)
				}
				if ok, _ := bao.DecodeSlice(io.Discard, bytes.NewReader(sb), tc.group, tc.off, tc.len, root); ok {
					t.Fatalf("interior DecodeSlice accepted flip at %d (g=%d sz=%d [%d,+%d))", pos, tc.group, tc.size, tc.off, tc.len)
				}
			}
			sb[pos] ^= 0x04
		}

		ranges := bao.SliceOutboardRanges(dataLen, tc.group, tc.off, tc.len)
		dr := bao.SliceDataRange(dataLen, tc.group, tc.off, tc.len)
		proofParents := fetchProofParents(ob, ranges)
		chunks := bytes.Clone(in[dr.Offset : dr.Offset+dr.Length])
		for pos := range proofParents {
			proofParents[pos] ^= 0x02
			if bao.VerifyChunkWithProof(chunks, proofParents, dataLen, tc.group, dr.Offset, root) {
				t.Fatalf("sparse VerifyChunkWithProof accepted parent flip at %d (g=%d sz=%d)", pos, tc.group, tc.size)
			}
			proofParents[pos] ^= 0x02
		}
		for pos := range chunks {
			if raceEnabled && pos%19 != 0 {
				continue
			}
			chunks[pos] ^= 0x10
			if bao.VerifyChunkWithProof(chunks, proofParents, dataLen, tc.group, dr.Offset, root) {
				t.Fatalf("sparse VerifyChunkWithProof accepted chunk flip at %d (g=%d sz=%d)", pos, tc.group, tc.size)
			}
			chunks[pos] ^= 0x10
		}
	}
}

func TestAuditEmptyAndZeroLengthRootAuthentication(t *testing.T) {
	// 1. Empty file (dataLen == 0): flip EVERY single bit of emptyRoot (256 bits) across groups.
	for _, group := range []int{0, 1, 4, 53} {
		emptyComb, emptyRoot := bao.EncodeBuf(nil, group, false)
		emptyOb, _ := bao.EncodeBuf(nil, group, true)
		for b := range 32 {
			for bit := range uint(8) {
				badRoot := emptyRoot
				badRoot[b] ^= 1 << bit
				if bao.VerifyBuf(emptyComb, nil, group, badRoot) {
					t.Fatalf("VerifyBuf combined accepted empty wrong root (g=%d byte=%d bit=%d)", group, b, bit)
				}
				if bao.VerifyBuf(nil, emptyOb, group, badRoot) {
					t.Fatalf("VerifyBuf outboard accepted empty wrong root (g=%d byte=%d bit=%d)", group, b, bit)
				}
				if ok, err := bao.Decode(io.Discard, bytes.NewReader(emptyComb), nil, group, badRoot); ok || err != nil {
					t.Fatalf("Decode combined empty wrong root: ok=%v err=%v", ok, err)
				}
				if ok, err := bao.Decode(io.Discard, bytes.NewReader(nil), bytes.NewReader(emptyOb), group, badRoot); ok || err != nil {
					t.Fatalf("Decode outboard empty wrong root: ok=%v err=%v", ok, err)
				}
				if bao.VerifyChunk(nil, emptyOb, group, 0, badRoot) {
					t.Fatalf("VerifyChunk accepted empty wrong root (g=%d)", group)
				}
				if bao.VerifyChunkWithProof(nil, nil, 0, group, 0, badRoot) {
					t.Fatalf("VerifyChunkWithProof accepted empty wrong root (g=%d)", group)
				}
				if _, ok := bao.VerifySlice(emptyComb, group, 0, 0, badRoot); ok {
					t.Fatalf("VerifySlice accepted empty wrong root (g=%d)", group)
				}
				if _, ok := bao.VerifySliceAppend(nil, emptyComb, group, 0, 0, badRoot); ok {
					t.Fatalf("VerifySliceAppend accepted empty wrong root (g=%d)", group)
				}
				if ok, err := bao.DecodeSlice(io.Discard, bytes.NewReader(emptyComb), group, 0, 0, badRoot); ok || err != nil {
					t.Fatalf("DecodeSlice empty wrong root: ok=%v err=%v", ok, err)
				}
			}
		}

		// Out-of-bounds zero-length offsets on empty file MUST be rejected everywhere.
		for _, badOff := range []uint64{1, 500, 1024, math.MaxUint64} {
			if err := bao.ExtractSlice(io.Discard, bytes.NewReader(emptyComb), nil, group, badOff, 0); err == nil {
				t.Fatalf("ExtractSlice accepted empty off=%d", badOff)
			}
			if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(emptyComb), nil, 0, group, badOff, 0); err == nil {
				t.Fatalf("ExtractSliceAt accepted empty off=%d", badOff)
			}
			if _, ok := bao.VerifySlice(emptyComb, group, badOff, 0, emptyRoot); ok {
				t.Fatalf("VerifySlice accepted empty off=%d", badOff)
			}
			if _, ok := bao.VerifySliceAppend(nil, emptyComb, group, badOff, 0, emptyRoot); ok {
				t.Fatalf("VerifySliceAppend accepted empty off=%d", badOff)
			}
			if ok, err := bao.DecodeSlice(io.Discard, bytes.NewReader(emptyComb), group, badOff, 0, emptyRoot); ok || err == nil {
				t.Fatalf("DecodeSlice accepted empty off=%d: ok=%v err=%v", badOff, ok, err)
			}
			if bao.VerifyChunk(nil, emptyOb, group, badOff, emptyRoot) {
				t.Fatalf("VerifyChunk accepted empty off=%d", badOff)
			}
			if bao.VerifyChunkWithProof(nil, nil, 0, group, badOff, emptyRoot) {
				t.Fatalf("VerifyChunkWithProof accepted empty off=%d", badOff)
			}
		}
	}

	// 2. Non-empty files: zero-length slices at 0, 500, 1024, dataLen, dataLen+1, MaxUint64.
	full := makeSpecPattern(32769)
	for _, group := range []int{0, 4} {
		for _, size := range []int{1, 1024, 1025, 16385, 32769} {
			in := full[:size]
			dataLen := uint64(size)
			comb, root := bao.EncodeBuf(in, group, false)
			ob, _ := bao.EncodeBuf(in, group, true)
			badRoot := root
			badRoot[0] ^= 1

			for _, off := range []uint64{0, 500, 1024, dataLen, dataLen + 1, math.MaxUint64} {
				inBounds := off <= dataLen
				var sb bytes.Buffer
				errComb := bao.ExtractSliceAt(&sb, bytes.NewReader(comb), nil, dataLen, group, off, 0)
				var sbOb bytes.Buffer
				errOb := bao.ExtractSliceAt(&sbOb, bytes.NewReader(in), bytes.NewReader(ob), dataLen, group, off, 0)
				var sbEx bytes.Buffer
				errEx := bao.ExtractSlice(&sbEx, bytes.NewReader(comb), nil, group, off, 0)
				if !inBounds {
					if errComb == nil || errOb == nil || errEx == nil {
						t.Fatalf("out-of-bounds len=0 accepted (g=%d sz=%d off=%d)", group, size, off)
					}
					if _, ok := bao.VerifySlice(comb, group, off, 0, root); ok {
						t.Fatalf("VerifySlice accepted out-of-bounds off=%d", off)
					}
					if ok, err := bao.DecodeSlice(io.Discard, bytes.NewReader(comb), group, off, 0, root); ok || err == nil {
						t.Fatalf("DecodeSlice accepted out-of-bounds off=%d", off)
					}
					continue
				}
				if errComb != nil || errOb != nil || errEx != nil {
					t.Fatalf("in-bounds len=0 failed (g=%d sz=%d off=%d): %v %v %v", group, size, off, errComb, errOb, errEx)
				}
				slice := sb.Bytes()
				if !bytes.Equal(sbOb.Bytes(), slice) || !bytes.Equal(sbEx.Bytes(), slice) {
					t.Fatalf("in-bounds len=0 slice mismatch (g=%d sz=%d off=%d)", group, size, off)
				}
				if got, ok := bao.VerifySlice(slice, group, off, 0, root); !ok || len(got) != 0 {
					t.Fatalf("VerifySlice valid len=0 failed (g=%d sz=%d off=%d): ok=%v len=%d", group, size, off, ok, len(got))
				}
				if _, ok := bao.VerifySlice(slice, group, off, 0, badRoot); ok {
					t.Fatalf("VerifySlice accepted wrong root for len=0 (g=%d sz=%d off=%d)", group, size, off)
				}
				if _, ok := bao.VerifySliceAppend([]byte("keep"), slice, group, off, 0, badRoot); ok {
					t.Fatalf("VerifySliceAppend accepted wrong root for len=0 (g=%d sz=%d off=%d)", group, size, off)
				}
				if ok, err := bao.DecodeSlice(io.Discard, bytes.NewReader(slice), group, off, 0, badRoot); ok || err != nil {
					t.Fatalf("DecodeSlice wrong root len=0 (g=%d sz=%d off=%d): ok=%v err=%v", group, size, off, ok, err)
				}
				var ds bytes.Buffer
				if ok, err := bao.DecodeSlice(&ds, bytes.NewReader(slice), group, off, 0, root); err != nil || !ok || ds.Len() != 0 {
					t.Fatalf("DecodeSlice valid len=0 (g=%d sz=%d off=%d): ok=%v err=%v len=%d", group, size, off, ok, err, ds.Len())
				}
			}
		}
	}
}

func TestAuditTrailingBytesAndTruncation(t *testing.T) {
	full := makeSpecPattern(32769)
	for _, group := range []int{0, 1, 4, 5} {
		for _, size := range []int{0, 1, 1024, 1025, 16384, 16385, 32769} {
			in := full[:size]
			dataLen := uint64(size)
			comb, root := bao.EncodeBuf(in, group, false)
			ob, _ := bao.EncodeBuf(in, group, true)

			// 1. Appending 1 trailing byte MUST be rejected by all buffer verifiers.
			combExtra := append(bytes.Clone(comb), 0x00)
			obExtra := append(bytes.Clone(ob), 0x00)
			if bao.VerifyBuf(combExtra, nil, group, root) {
				t.Fatalf("VerifyBuf combined accepted trailing byte (g=%d sz=%d)", group, size)
			}
			if bao.VerifyBuf(in, obExtra, group, root) {
				t.Fatalf("VerifyBuf outboard accepted trailing byte (g=%d sz=%d)", group, size)
			}
			if _, ok := bao.VerifySlice(combExtra, group, 0, dataLen, root); ok {
				t.Fatalf("VerifySlice accepted trailing byte (g=%d sz=%d)", group, size)
			}
			if _, ok := bao.VerifySliceAppend(nil, combExtra, group, 0, dataLen, root); ok {
				t.Fatalf("VerifySliceAppend accepted trailing byte (g=%d sz=%d)", group, size)
			}
			if bao.VerifyChunk(in, obExtra, group, 0, root) {
				t.Fatalf("VerifyChunk accepted trailing byte (g=%d sz=%d)", group, size)
			}
			if bao.VerifyChunkWithProof(in, append(bytes.Clone(ob[8:]), 0x00), dataLen, group, 0, root) {
				t.Fatalf("VerifyChunkWithProof accepted 1 trailing byte (g=%d sz=%d)", group, size)
			}
			if bao.VerifyChunkWithProof(in, append(bytes.Clone(ob[8:]), make([]byte, 64)...), dataLen, group, 0, root) {
				t.Fatalf("VerifyChunkWithProof accepted trailing 64B parent (g=%d sz=%d)", group, size)
			}

			// 2. Truncating 1 byte MUST be rejected everywhere.
			combShort := comb[:len(comb)-1]
			obShort := ob[:len(ob)-1]
			if bao.VerifyBuf(combShort, nil, group, root) {
				t.Fatalf("VerifyBuf combined accepted 1B truncation (g=%d sz=%d)", group, size)
			}
			if bao.VerifyBuf(in, obShort, group, root) {
				t.Fatalf("VerifyBuf outboard accepted 1B truncation (g=%d sz=%d)", group, size)
			}
			if ok, err := bao.Decode(io.Discard, bytes.NewReader(combShort), nil, group, root); ok || err == nil {
				t.Fatalf("Decode combined 1B truncation: ok=%v err=%v (g=%d sz=%d)", ok, err, group, size)
			}
			if ok, err := bao.Decode(io.Discard, bytes.NewReader(in), bytes.NewReader(obShort), group, root); ok || err == nil {
				t.Fatalf("Decode outboard 1B truncation: ok=%v err=%v (g=%d sz=%d)", ok, err, group, size)
			}
			if _, ok := bao.VerifySlice(combShort, group, 0, dataLen, root); ok {
				t.Fatalf("VerifySlice accepted 1B truncation (g=%d sz=%d)", group, size)
			}
			if _, ok := bao.VerifySliceAppend(nil, combShort, group, 0, dataLen, root); ok {
				t.Fatalf("VerifySliceAppend accepted 1B truncation (g=%d sz=%d)", group, size)
			}
			if ok, err := bao.DecodeSlice(io.Discard, bytes.NewReader(combShort), group, 0, dataLen, root); ok || err == nil {
				t.Fatalf("DecodeSlice 1B truncation: ok=%v err=%v (g=%d sz=%d)", ok, err, group, size)
			}
			if bao.VerifyChunk(in, obShort, group, 0, root) {
				t.Fatalf("VerifyChunk accepted 1B truncation (g=%d sz=%d)", group, size)
			}
			if len(ob) > 8 && bao.VerifyChunkWithProof(in, ob[8:len(ob)-1], dataLen, group, 0, root) {
				t.Fatalf("VerifyChunkWithProof accepted 1B truncation (g=%d sz=%d)", group, size)
			}
			if err := bao.ExtractSlice(io.Discard, bytes.NewReader(combShort), nil, group, 0, dataLen); err == nil {
				t.Fatalf("ExtractSlice combined accepted 1B truncation (g=%d sz=%d)", group, size)
			}
			if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(combShort), nil, dataLen, group, 0, dataLen); err == nil {
				t.Fatalf("ExtractSliceAt combined accepted 1B truncation (g=%d sz=%d)", group, size)
			}
			if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(in), bytes.NewReader(obShort), dataLen, group, 0, dataLen); err == nil {
				t.Fatalf("ExtractSliceAt outboard accepted 1B truncation (g=%d sz=%d)", group, size)
			}
			if size > 0 {
				if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(in[:size-1]), bytes.NewReader(ob), dataLen, group, 0, dataLen); err == nil {
					t.Fatalf("ExtractSliceAt outboard accepted 1B data truncation (g=%d sz=%d)", group, size)
				}
			}
		}
	}

	// 3. Regression test for decodeSubtreeSIMD (group=1..3) outboard boundary truncation:
	// truncating cleanly on a group boundary must report io.EOF (matching serial Decode),
	// while mid-group truncation must report io.ErrUnexpectedEOF.
	for _, group := range []int{1, 2, 3} {
		groupSize := 1024 << uint(group)
		in := full[:16384]
		ob, root := bao.EncodeBuf(in, group, true)
		var out bytes.Buffer
		ok, err := bao.Decode(&out, bytes.NewReader(in[:groupSize]), bytes.NewReader(ob), group, root)
		if ok || !errors.Is(err, io.EOF) || !bytes.Equal(out.Bytes(), in[:groupSize]) {
			t.Fatalf("decodeSubtreeSIMD group=%d boundary trunc: ok=%v err=%v wrote=%d", group, ok, err, out.Len())
		}
		out.Reset()
		ok, err = bao.Decode(&out, bytes.NewReader(in[:groupSize+17]), bytes.NewReader(ob), group, root)
		if ok || !errors.Is(err, io.ErrUnexpectedEOF) || !bytes.Equal(out.Bytes(), in[:groupSize]) {
			t.Fatalf("decodeSubtreeSIMD group=%d mid-group trunc: ok=%v err=%v wrote=%d", group, ok, err, out.Len())
		}
	}

	// 4. Regression test for group >= 5 incremental readLeafGroup truncation semantics:
	// truncating at 0 B returns io.EOF; truncating at exact 16 KiB (first chunk) or mid-leaf returns io.ErrUnexpectedEOF.
	in32K := full[:32768]
	comb5, root5 := bao.EncodeBuf(in32K, 5, false)
	ob5, _ := bao.EncodeBuf(in32K, 5, true)
	for _, tc := range []struct {
		name    string
		cut     int
		wantErr error
	}{
		{"empty_leaf", 0, io.EOF},
		{"mid_first_16k", 100, io.ErrUnexpectedEOF},
		{"exact_first_16k", 16384, io.ErrUnexpectedEOF},
		{"mid_second_16k", 20000, io.ErrUnexpectedEOF},
	} {
		if ok, err := bao.Decode(io.Discard, bytes.NewReader(comb5[:8+tc.cut]), nil, 5, root5); ok || !errors.Is(err, tc.wantErr) {
			t.Fatalf("group=5 Decode combined %s: ok=%v err=%v want %v", tc.name, ok, err, tc.wantErr)
		}
		if ok, err := bao.Decode(io.Discard, bytes.NewReader(in32K[:tc.cut]), bytes.NewReader(ob5), 5, root5); ok || !errors.Is(err, tc.wantErr) {
			t.Fatalf("group=5 Decode outboard %s: ok=%v err=%v want %v", tc.name, ok, err, tc.wantErr)
		}
		if ok, err := bao.DecodeSlice(io.Discard, bytes.NewReader(comb5[:8+tc.cut]), 5, 0, 32768, root5); ok || !errors.Is(err, tc.wantErr) {
			t.Fatalf("group=5 DecodeSlice %s: ok=%v err=%v want %v", tc.name, ok, err, tc.wantErr)
		}
		if err := bao.ExtractSlice(io.Discard, bytes.NewReader(comb5[:8+tc.cut]), nil, 5, 0, 32768); !errors.Is(err, tc.wantErr) {
			t.Fatalf("group=5 ExtractSlice %s: err=%v want %v", tc.name, err, tc.wantErr)
		}
	}
}

func TestAuditAdversarialOverflowLargeGroupAndNilGuards(t *testing.T) {
	sample := makeSpecPattern(4096)
	_, root := bao.EncodeBuf(sample, 0, false)

	// 1. CRITICAL REGRESSION: Valid large groups (5..53, including group=53 where
	//    groupSize == 1<<63 > math.MaxInt) with forged huge 8-byte headers MUST NOT
	//    panic (makeslice: len out of range) or OOM!
	advLens := []uint64{
		math.MaxUint64,
		math.MaxUint64 - 1,
		math.MaxUint64 - 7,
		1 << 63,
		(1 << 63) + 1024,
		1 << 62,
		((1 << 54) - 1) * 1024,
		(1 << 53) * 1024,
		1 << 40,
	}
	for _, group := range []int{0, 4, 5, 10, 20, 30, 52, 53} {
		for _, advLen := range advLens {
			var hdr [8]byte
			binary.LittleEndian.PutUint64(hdr[:], advLen)
			// Bare 8-byte header and 8-byte header + 64 zero bytes.
			for _, payload := range [][]byte{hdr[:], append(bytes.Clone(hdr[:]), make([]byte, 64)...)} {
				if bao.VerifyBuf(payload, nil, group, root) {
					t.Fatalf("VerifyBuf comb accepted advLen=%d g=%d", advLen, group)
				}
				if bao.VerifyBuf(nil, payload, group, root) {
					t.Fatalf("VerifyBuf ob accepted advLen=%d g=%d", advLen, group)
				}
				if ok, _ := bao.Decode(io.Discard, bytes.NewReader(payload), nil, group, root); ok {
					t.Fatalf("Decode comb accepted advLen=%d g=%d", advLen, group)
				}
				if ok, _ := bao.Decode(io.Discard, bytes.NewReader(nil), bytes.NewReader(payload), group, root); ok {
					t.Fatalf("Decode ob accepted advLen=%d g=%d", advLen, group)
				}
				if _, ok := bao.VerifySlice(payload, group, 0, 0, root); ok {
					t.Fatalf("VerifySlice accepted advLen=%d g=%d", advLen, group)
				}
				if _, ok := bao.VerifySliceAppend(nil, payload, group, 0, 1024, root); ok {
					t.Fatalf("VerifySliceAppend accepted advLen=%d g=%d", advLen, group)
				}
				if ok, _ := bao.DecodeSlice(io.Discard, bytes.NewReader(payload), group, 0, 0, root); ok {
					t.Fatalf("DecodeSlice accepted advLen=%d g=%d", advLen, group)
				}
				if advLen > 0 {
					var exDst bytes.Buffer
					if err := bao.ExtractSlice(&exDst, bytes.NewReader(payload), nil, group, 0, 0); err == nil {
						t.Fatalf("ExtractSlice comb accepted advLen=%d g=%d", advLen, group)
					}
					if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(payload), nil, advLen, group, 0, 0); err == nil {
						t.Fatalf("ExtractSliceAt comb accepted advLen=%d g=%d", advLen, group)
					}
					if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(nil), bytes.NewReader(payload), advLen, group, 0, 0); err == nil {
						t.Fatalf("ExtractSliceAt ob accepted advLen=%d g=%d", advLen, group)
					}
				}
				if bao.VerifyChunk(sample[:1024], payload, group, 0, root) {
					t.Fatalf("VerifyChunk accepted advLen=%d g=%d", advLen, group)
				}
			}
		}
	}

	// Also verify group=53 with infinite reader and dataLen=1<<63 fails cleanly in Decode/DecodeSlice without OOM/hang.
	var hdrMax63 [8]byte
	binary.LittleEndian.PutUint64(hdrMax63[:], 1<<63)
	infReader := io.MultiReader(bytes.NewReader(hdrMax63[:]), zeroReader{})
	if ok, err := bao.Decode(io.Discard, infReader, nil, 53, root); ok || err == nil {
		t.Fatalf("Decode(group=53, 1<<63, zeroReader): ok=%v err=%v", ok, err)
	}
	infReader = io.MultiReader(bytes.NewReader(hdrMax63[:]), zeroReader{})
	if ok, err := bao.DecodeSlice(io.Discard, infReader, 53, 0, 0, root); ok || err == nil {
		t.Fatalf("DecodeSlice(group=53, 1<<63, zeroReader): ok=%v err=%v", ok, err)
	}

	// 2. Encode with huge dataLen (int64 overflow on combined encodedSizeU64 > MaxInt64)
	//    and huge group with empty reader MUST NOT OOM or wrap WriteAt offset!
	if _, err := bao.Encode(&sliceWriterAt{make([]byte, 16)}, bytes.NewReader(nil), math.MaxInt64, 0, false); err == nil {
		t.Fatal("Encode accepted combined dataLen=MaxInt64 whose encoded size exceeds MaxInt64")
	}
	if _, err := bao.Encode(&sliceWriterAt{make([]byte, 16)}, bytes.NewReader(nil), 1<<40, 30, true); err == nil {
		t.Fatal("Encode accepted empty reader for dataLen=1<<40 group=30")
	}
	if _, err := bao.Encode(&sliceWriterAt{make([]byte, 16)}, bytes.NewReader(nil), -1, 0, false); err == nil {
		t.Fatal("Encode accepted negative dataLen")
	}

	// 3. offset + length wraparound tests across all slice/chunk APIs.
	comb, _ := bao.EncodeBuf(sample, 0, false)
	ob, _ := bao.EncodeBuf(sample, 0, true)
	wrapRanges := [][2]uint64{
		{math.MaxUint64 - 10, 20},
		{math.MaxUint64, 1},
		{1 << 63, 1 << 63},
		{math.MaxUint64, math.MaxUint64},
	}
	for _, wr := range wrapRanges {
		off, length := wr[0], wr[1]
		if _, ok := bao.VerifySlice(comb, 0, off, length, root); ok {
			t.Fatalf("VerifySlice accepted wrap [%d,+%d)", off, length)
		}
		if _, ok := bao.VerifySliceAppend(nil, comb, 0, off, length, root); ok {
			t.Fatalf("VerifySliceAppend accepted wrap [%d,+%d)", off, length)
		}
		if ok, err := bao.DecodeSlice(io.Discard, bytes.NewReader(comb), 0, off, length, root); ok || err == nil {
			t.Fatalf("DecodeSlice accepted wrap [%d,+%d)", off, length)
		}
		if err := bao.ExtractSlice(io.Discard, bytes.NewReader(comb), nil, 0, off, length); err == nil {
			t.Fatalf("ExtractSlice accepted wrap [%d,+%d)", off, length)
		}
		if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(comb), nil, uint64(len(sample)), 0, off, length); err == nil {
			t.Fatalf("ExtractSliceAt accepted wrap [%d,+%d)", off, length)
		}
		if rg := bao.SliceDataRange(math.MaxUint64, 0, off, length); rg != (bao.ByteRange{}) {
			t.Fatalf("SliceDataRange accepted wrap [%d,+%d): %+v", off, length, rg)
		}
		if rgs := bao.SliceOutboardRanges(math.MaxUint64, 0, off, length); len(rgs) != 0 {
			t.Fatalf("SliceOutboardRanges accepted wrap [%d,+%d): %v", off, length, rgs)
		}
	}

	// 4. VerifyChunk / VerifyChunkWithProof unaligned offset, wrong span, and valid 8-EiB sparse proof.
	ob4, root4 := bao.EncodeBuf(makeSpecPattern(32768+500), 4, true)
	data4 := makeSpecPattern(32768 + 500)
	ranges4 := bao.SliceOutboardRanges(uint64(len(data4)), 4, 0, 16384)
	proof4 := fetchProofParents(ob4, ranges4)
	// Unaligned offset for group=4 (1024 is chunk-aligned but NOT 16 KiB group-aligned).
	if bao.VerifyChunk(data4[1024:17408], ob4, 4, 1024, root4) {
		t.Fatal("VerifyChunk accepted group=4 unaligned offset 1024")
	}
	if bao.VerifyChunkWithProof(data4[1024:17408], proof4, uint64(len(data4)), 4, 1024, root4) {
		t.Fatal("VerifyChunkWithProof accepted group=4 unaligned offset 1024")
	}
	// Interior non-group-multiple length (1024 < 16384, not at EOF).
	if bao.VerifyChunk(data4[:1024], ob4, 4, 0, root4) {
		t.Fatal("VerifyChunk accepted partial interior group=4 chunk")
	}
	if bao.VerifyChunkWithProof(data4[:1024], proof4, uint64(len(data4)), 4, 0, root4) {
		t.Fatal("VerifyChunkWithProof accepted partial interior group=4 chunk")
	}
	// Valid partial EOF tail for group=4 (500 bytes at offset 32768).
	rangesTail4 := bao.SliceOutboardRanges(uint64(len(data4)), 4, 32768, 500)
	proofTail4 := fetchProofParents(ob4, rangesTail4)
	if !bao.VerifyChunk(data4[32768:], ob4, 4, 32768, root4) {
		t.Fatal("VerifyChunk rejected valid partial EOF tail for group=4")
	}
	if !bao.VerifyChunkWithProof(data4[32768:], proofTail4, uint64(len(data4)), 4, 32768, root4) {
		t.Fatal("VerifyChunkWithProof rejected valid partial EOF tail for group=4")
	}
	// Synthesize a valid 8-EiB + 1 KiB (group=53) sparse proof at offset 1<<63!
	const hugeLen = (uint64(1) << 63) + 1024
	const hugeOff = uint64(1) << 63
	rightChunk := makeSpecPattern(1024)
	leftFakeCV := [8]uint32{1, 2, 3, 4, 5, 6, 7, 8}
	rightNode := core.CompressChunk(rightChunk, &core.IV, hugeOff/core.ChunkSize, 0)
	rightCV := core.ChainingValue(rightNode)
	hugeRoot := core.CVToBytes(core.ChainingValue(core.ParentNode(leftFakeCV, rightCV, &core.IV, core.FlagRoot)))
	lBytes, rBytes := core.CVToBytes(leftFakeCV), core.CVToBytes(rightCV)
	hugeParent := append(lBytes[:], rBytes[:]...)
	hugeOb := binary.LittleEndian.AppendUint64(nil, hugeLen)
	hugeOb = append(hugeOb, hugeParent...)
	if !bao.VerifyChunkWithProof(rightChunk, hugeParent, hugeLen, 53, hugeOff, hugeRoot) {
		t.Fatal("VerifyChunkWithProof rejected valid 8-EiB+1KiB group=53 sparse proof")
	}
	if !bao.VerifyChunk(rightChunk, hugeOb, 53, hugeOff, hugeRoot) {
		t.Fatal("VerifyChunk rejected valid 8-EiB+1KiB group=53 proof")
	}
	badRight := bytes.Clone(rightChunk)
	badRight[511] ^= 1
	if bao.VerifyChunkWithProof(badRight, hugeParent, hugeLen, 53, hugeOff, hugeRoot) {
		t.Fatal("VerifyChunkWithProof accepted corrupted 8-EiB+1KiB chunk")
	}

	// 5. Nil reader guards must return errors cleanly instead of panicking.
	if _, err := bao.Encode(&sliceWriterAt{make([]byte, 16)}, nil, 8, 0, false); err == nil {
		t.Fatal("Encode accepted nil data reader with dataLen > 0")
	}
	if ok, err := bao.Decode(io.Discard, nil, nil, 0, root); ok || err == nil {
		t.Fatalf("Decode accepted nil combined reader: ok=%v err=%v", ok, err)
	}
	if ok, err := bao.Decode(io.Discard, nil, bytes.NewReader(ob), 0, root); ok || err == nil {
		t.Fatalf("Decode accepted nil data reader with non-empty outboard: ok=%v err=%v", ok, err)
	}
	if err := bao.ExtractSlice(io.Discard, nil, nil, 0, 0, 0); err == nil {
		t.Fatal("ExtractSlice accepted nil combined reader")
	}
	if err := bao.ExtractSlice(io.Discard, nil, bytes.NewReader(ob), 0, 0, 1024); err == nil {
		t.Fatal("ExtractSlice accepted nil data reader with non-empty outboard")
	}
	if err := bao.ExtractSliceAt(io.Discard, nil, nil, 0, 0, 0, 0); err == nil {
		t.Fatal("ExtractSliceAt accepted nil data reader")
	}
	if ok, err := bao.DecodeSlice(io.Discard, nil, 0, 0, 0, root); ok || err == nil {
		t.Fatalf("DecodeSlice accepted nil reader: ok=%v err=%v", ok, err)
	}

	// 6. Regression test: failing dst.Write on the last leaf MUST return (false, writeErr) in Decode & DecodeSlice.
	writeErr := errors.New("disk full")
	comb1K, root1K := bao.EncodeBuf(sample[:1024], 0, false)
	if ok, err := bao.Decode(failWriter{writeErr}, bytes.NewReader(comb1K), nil, 0, root1K); ok || !errors.Is(err, writeErr) {
		t.Fatalf("Decode failing writer: got ok=%v err=%v, want false, %v", ok, err, writeErr)
	}
	if ok, err := bao.DecodeSlice(failWriter{writeErr}, bytes.NewReader(comb1K), 0, 0, 1024, root1K); ok || !errors.Is(err, writeErr) {
		t.Fatalf("DecodeSlice failing writer: got ok=%v err=%v, want false, %v", ok, err, writeErr)
	}
}

type zeroReader struct{}

func (zeroReader) Read(p []byte) (int, error) {
	clear(p)
	return len(p), nil
}

type failWriter struct{ err error }

func (w failWriter) Write([]byte) (int, error) { return 0, w.err }

// customReaderAt simulates tricky io.ReaderAt implementations allowed or forbidden by the spec.
type customReaderAt struct {
	data          []byte
	eofOnExactEnd bool
	shortNoErr    bool
	errOnOffset   int64
	injectErr     error
}

func (c *customReaderAt) ReadAt(p []byte, off int64) (int, error) {
	if c.injectErr != nil && off >= c.errOnOffset {
		return min(len(p), 1), c.injectErr
	}
	if off < 0 || off >= int64(len(c.data)) {
		return 0, io.EOF
	}
	n := copy(p, c.data[off:])
	if c.shortNoErr && n > 1 {
		return n - 1, nil
	}
	if n < len(p) {
		return n, io.EOF
	}
	if c.eofOnExactEnd && off+int64(n) == int64(len(c.data)) {
		return n, io.EOF
	}
	return n, nil
}

// eofWithDataReader returns (n > 0, io.EOF) on the final chunk read (valid per io.Reader spec).
type eofWithDataReader struct {
	data    []byte
	maxStep int
}

func (r *eofWithDataReader) Read(p []byte) (int, error) {
	if len(r.data) == 0 {
		return 0, io.EOF
	}
	step := min(len(p), len(r.data))
	if r.maxStep > 0 && step > r.maxStep {
		step = r.maxStep
	}
	n := copy(p[:step], r.data[:step])
	r.data = r.data[n:]
	if len(r.data) == 0 {
		return n, io.EOF
	}
	return n, nil
}

func TestAuditExtractSliceAtAndEncodeReaderEdgeCases(t *testing.T) {
	// 1. Exhaustive differential parity across all checklist sizes and groups.
	full := makeSpecPattern(131073)
	sizes := []uint64{
		0, 1, 1023, 1024, 1025, 2048, 2049, 4095, 4096,
		16383, 16384, 16385, 32768, 32769, 65536, 131072, 131073,
	}
	for _, group := range []int{0, 1, 2, 4} {
		groupSize := uint64(1024) << uint(group)
		for _, size := range sizes {
			data := full[:size]
			comb, root := bao.EncodeBuf(data, group, false)
			ob, _ := bao.EncodeBuf(data, group, true)

			var spans [][2]uint64
			if size == 0 {
				spans = [][2]uint64{{0, 0}}
			} else {
				spans = [][2]uint64{
					{0, 0},
					{0, 1},
					{0, size},
					{size - 1, 1},
					{size, 0},
					{size / 2, 0},
					{size / 2, 1},
					{size / 2, size - size/2},
				}
				// Cross subtree boundaries when large enough.
				for _, boundary := range []uint64{groupSize, 2 * groupSize, 16384, 65536} {
					if boundary > 1 && boundary < size {
						spans = append(spans,
							[2]uint64{boundary - 1, min(uint64(2), size-(boundary-1))},
							[2]uint64{boundary - 1, min(groupSize+2, size-(boundary-1))},
							[2]uint64{boundary, min(groupSize, size-boundary)},
						)
					}
				}
			}

			for _, sp := range spans {
				off, length := sp[0], sp[1]
				// Check SliceOutboardRanges / SliceOutboardRangesAppend invariants.
				prefix := []bao.ByteRange{{Offset: 999, Length: 1}}
				rgs := bao.SliceOutboardRangesAppend(prefix, size, group, off, length)
				if len(rgs) < 2 || rgs[0] != prefix[0] {
					t.Fatalf("SliceOutboardRangesAppend clobbered prefix: %v", rgs)
				}
				rgs = rgs[1:]
				if len(rgs) > 55 {
					t.Fatalf("too many ranges %d > 55", len(rgs))
				}
				if rgs[0].Offset != 0 || rgs[0].Length < 8 {
					t.Fatalf("bad ranges[0]=%v", rgs[0])
				}
				var obBytes uint64
				for i, rg := range rgs {
					if rg.Length == 0 || rg.Offset+rg.Length > uint64(len(ob)) {
						t.Fatalf("range %d out of bounds %+v (obLen=%d)", i, rg, len(ob))
					}
					if i > 0 && rgs[i-1].Offset+rgs[i-1].Length >= rg.Offset {
						t.Fatalf("ranges not strictly sorted/coalesced: %v", rgs)
					}
					obBytes += rg.Length
				}

				// Differential parity: ExtractSlice vs ExtractSliceAt (combined & outboard).
				var want, gotComb, gotOb bytes.Buffer
				if err := bao.ExtractSlice(&want, bytes.NewReader(comb), nil, group, off, length); err != nil {
					t.Fatalf("ExtractSlice(g=%d sz=%d [%d,+%d)): %v", group, size, off, length, err)
				}
				if err := bao.ExtractSliceAt(&gotComb, bytes.NewReader(comb), nil, size, group, off, length); err != nil {
					t.Fatalf("ExtractSliceAt comb(g=%d sz=%d [%d,+%d)): %v", group, size, off, length, err)
				}
				if err := bao.ExtractSliceAt(&gotOb, bytes.NewReader(data), bytes.NewReader(ob), size, group, off, length); err != nil {
					t.Fatalf("ExtractSliceAt ob(g=%d sz=%d [%d,+%d)): %v", group, size, off, length, err)
				}
				if !bytes.Equal(gotComb.Bytes(), want.Bytes()) || !bytes.Equal(gotOb.Bytes(), want.Bytes()) {
					t.Fatalf("ExtractSliceAt parity mismatch (g=%d sz=%d [%d,+%d))", group, size, off, length)
				}
				// Verify exact outboard byte coverage: slice size == planned outboard bytes + SliceDataRange.Length.
				dr := bao.SliceDataRange(size, group, off, length)
				if uint64(want.Len()) != obBytes+dr.Length {
					t.Fatalf("byte coverage mismatch: slice=%d obRanges=%d dataRange=%d", want.Len(), obBytes, dr.Length)
				}
				if got, ok := bao.VerifySlice(want.Bytes(), group, off, length, root); !ok || !bytes.Equal(got, data[off:off+length]) {
					t.Fatalf("VerifySlice mismatch (g=%d sz=%d [%d,+%d))", group, size, off, length)
				}
			}

			// Past-EOF slice must error.
			if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(comb), nil, size, group, size, 1); err == nil {
				t.Fatalf("ExtractSliceAt accepted past-EOF (g=%d sz=%d)", group, size)
			}
		}
	}

	// 2. Worst-case uint64 SliceOutboardRanges invariant check (<= 55 ranges, sorted, non-overlapping, coalesced).
	for _, group := range []int{0, 1, 4, 53} {
		obTotal := uint64(8) + (((math.MaxUint64 - 1) >> uint(10+group)) << 6)
		for _, sc := range [][2]uint64{
			{0, 1},
			{math.MaxUint64 - 1, 1},
			{math.MaxUint64, 0},
			{1 << 62, 1 << 61},
			{(1 << 63) - 1025, 4096},
		} {
			rgs := bao.SliceOutboardRanges(math.MaxUint64, group, sc[0], sc[1])
			if len(rgs) == 0 || len(rgs) > 55 {
				t.Fatalf("MaxUint64 group=%d [%d,+%d): len(ranges)=%d", group, sc[0], sc[1], len(rgs))
			}
			for i, rg := range rgs {
				if rg.Length == 0 || rg.Offset+rg.Length > obTotal {
					t.Fatalf("MaxUint64 range out of bounds: %+v vs %d", rg, obTotal)
				}
				if i > 0 && rgs[i-1].Offset+rgs[i-1].Length >= rg.Offset {
					t.Fatalf("MaxUint64 ranges overlap/uncoalesced: %v", rgs)
				}
			}
		}
	}

	// 3. ExtractSliceAt with custom io.ReaderAt (EOF on exact end, buggy short read, partial error).
	data := full[:65536]
	comb, root := bao.EncodeBuf(data, 0, false)
	ob, _ := bao.EncodeBuf(data, 0, true)

	// Valid final read returning (len(p), io.EOF) MUST succeed!
	var outEOF bytes.Buffer
	err := bao.ExtractSliceAt(&outEOF, &customReaderAt{data: data, eofOnExactEnd: true}, &customReaderAt{data: ob, eofOnExactEnd: true}, uint64(len(data)), 0, 60000, 5536)
	if err != nil {
		t.Fatalf("ExtractSliceAt outboard failed on valid (n==len(p), io.EOF): %v", err)
	}
	if got, ok := bao.VerifySlice(outEOF.Bytes(), 0, 60000, 5536, root); !ok || !bytes.Equal(got, data[60000:]) {
		t.Fatal("ExtractSliceAt outboard EOF-on-exact-end produced invalid slice")
	}
	outEOF.Reset()
	err = bao.ExtractSliceAt(&outEOF, &customReaderAt{data: comb, eofOnExactEnd: true}, nil, uint64(len(data)), 0, 60000, 5536)
	if err != nil {
		t.Fatalf("ExtractSliceAt combined failed on valid (n==len(p), io.EOF): %v", err)
	}
	if got, ok := bao.VerifySlice(outEOF.Bytes(), 0, 60000, 5536, root); !ok || !bytes.Equal(got, data[60000:]) {
		t.Fatal("ExtractSliceAt combined EOF-on-exact-end produced invalid slice")
	}

	// Buggy ReaderAt returning (n < len(p), nil) MUST return io.ErrUnexpectedEOF.
	if err := bao.ExtractSliceAt(io.Discard, &customReaderAt{data: data, shortNoErr: true}, bytes.NewReader(ob), uint64(len(data)), 0, 0, 4096); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("ExtractSliceAt short-nil data: got %v, want ErrUnexpectedEOF", err)
	}
	if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(data), &customReaderAt{data: ob, shortNoErr: true}, uint64(len(data)), 0, 0, 4096); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("ExtractSliceAt short-nil ob: got %v, want ErrUnexpectedEOF", err)
	}

	// Partial custom error MUST propagate (both on first range and on a later non-contiguous range).
	boom := errors.New("storage io error")
	if err := bao.ExtractSliceAt(io.Discard, &customReaderAt{data: data, errOnOffset: 1024, injectErr: boom}, bytes.NewReader(ob), uint64(len(data)), 0, 1024, 4096); !errors.Is(err, boom) {
		t.Fatalf("ExtractSliceAt custom data err: got %v, want %v", err, boom)
	}
	if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(data), &customReaderAt{data: ob, errOnOffset: 0, injectErr: boom}, uint64(len(data)), 0, 1024, 4096); !errors.Is(err, boom) {
		t.Fatalf("ExtractSliceAt custom ob err (first range): got %v, want %v", err, boom)
	}
	if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(data), &customReaderAt{data: ob, errOnOffset: 64, injectErr: boom}, uint64(len(data)), 0, 32768, 4096); !errors.Is(err, boom) {
		t.Fatalf("ExtractSliceAt custom ob err (later range): got %v, want %v", err, boom)
	}
	if err := bao.ExtractSliceAt(io.Discard, &customReaderAt{data: comb, errOnOffset: 64, injectErr: boom}, nil, uint64(len(data)), 0, 32768, 4096); !errors.Is(err, boom) {
		t.Fatalf("ExtractSliceAt custom comb err (later range): got %v, want %v", err, boom)
	}

	// 4. Encode with io.Reader returning (n > 0, io.EOF), trickle reader, and dataLen mismatch.
	for _, group := range []int{0, 1, 4, 5} {
		for _, size := range []int{1, 1024, 16384, 32769, 65536} {
			in := full[:size]
			wantEnc, wantRoot := bao.EncodeBuf(in, group, false)
			for _, step := range []int{0, 13, 1024} {
				dst := make([]byte, len(wantEnc))
				gotRoot, err := bao.Encode(&sliceWriterAt{dst}, &eofWithDataReader{data: in, maxStep: step}, int64(size), group, false)
				if err != nil || gotRoot != wantRoot || !bytes.Equal(dst, wantEnc) {
					t.Fatalf("Encode eofWithDataReader(g=%d sz=%d step=%d): err=%v match=%v", group, size, step, err, bytes.Equal(dst, wantEnc))
				}
			}
			// Reader shorter than dataLen MUST error.
			shortDst := make([]byte, len(wantEnc))
			if _, err := bao.Encode(&sliceWriterAt{shortDst}, bytes.NewReader(in[:size-1]), int64(size), group, false); err == nil {
				t.Fatalf("Encode accepted short reader (g=%d sz=%d)", group, size)
			}
			// Reader longer than dataLen encodes exact dataLen prefix.
			longData := append(bytes.Clone(in), 0xDE, 0xAD, 0xBE, 0xEF)
			longDst := make([]byte, len(wantEnc))
			gotRoot, err := bao.Encode(&sliceWriterAt{longDst}, bytes.NewReader(longData), int64(size), group, false)
			if err != nil || gotRoot != wantRoot || !bytes.Equal(longDst, wantEnc) {
				t.Fatalf("Encode longer reader(g=%d sz=%d): err=%v", group, size, err)
			}
		}
	}
}

func TestAuditConcurrencyPoolingAndBufferAliasing(t *testing.T) {
	// 1. Options.MaxThreads parity (-1, 0, 1, 2, 4, 16) up to 2 MiB across combined/outboard & group 0/4.
	maxBuf := makeSpecPattern(2 << 20)
	sizes := []int{0, 1024, 16384, 128<<10 - 1, 128 << 10, 128<<10 + 1, 512<<10 + 13, 1 << 20, 2 << 20}
	threads := []int{-1, 0, 1, 2, 4, 16}

	for _, group := range []int{0, 4} {
		for _, outboard := range []bool{false, true} {
			for _, sz := range sizes {
				in := maxBuf[:sz]
				baseOpts := bao.Options{Group: group, Outboard: outboard, MaxThreads: 1}
				wantEnc, wantRoot := baseOpts.EncodeBuf(in)
				for _, mt := range threads {
					opts := bao.Options{Group: group, Outboard: outboard, MaxThreads: mt}
					gotEnc, gotRoot := opts.EncodeBuf(in)
					if gotRoot != wantRoot || !bytes.Equal(gotEnc, wantEnc) {
						t.Fatalf("MaxThreads=%d g=%d ob=%v sz=%d EncodeBuf mismatch", mt, group, outboard, sz)
					}
					// Dirty spare capacity + prefix preservation in EncodeAppend.
					buf := make([]byte, len(wantEnc)+5)
					for i := range buf {
						buf[i] = 0xAA
					}
					copy(buf[:5], "PREF:")
					appEnc, appRoot := opts.EncodeAppend(buf[:5], in)
					if appRoot != wantRoot || string(appEnc[:5]) != "PREF:" || !bytes.Equal(appEnc[5:], wantEnc) {
						t.Fatalf("MaxThreads=%d g=%d ob=%v sz=%d EncodeAppend mismatch", mt, group, outboard, sz)
					}
					if outboard {
						if !opts.VerifyBuf(in, gotEnc, gotRoot) {
							t.Fatalf("MaxThreads=%d g=%d ob=true sz=%d VerifyBuf failed", mt, group, sz)
						}
					} else {
						if !opts.VerifyBuf(gotEnc, nil, gotRoot) {
							t.Fatalf("MaxThreads=%d g=%d ob=false sz=%d VerifyBuf failed", mt, group, sz)
						}
					}
				}
			}
		}
	}

	// 2. VerifySliceAppend dirty spare capacity + prefix preservation on success and failure.
	data64 := maxBuf[:65536]
	comb64, root64 := bao.EncodeBuf(data64, 0, false)
	var sliceBuf bytes.Buffer
	if err := bao.ExtractSliceAt(&sliceBuf, bytes.NewReader(comb64), nil, 65536, 0, 1000, 40000); err != nil {
		t.Fatal(err)
	}
	sliceBytes := sliceBuf.Bytes()
	dirtyDst := bytes.Repeat([]byte{0xCC}, 6+40000)
	copy(dirtyDst[:6], "HDR:::")
	gotSlice, ok := bao.VerifySliceAppend(dirtyDst[:6], sliceBytes, 0, 1000, 40000, root64)
	if !ok || string(gotSlice[:6]) != "HDR:::" || !bytes.Equal(gotSlice[6:], data64[1000:41000]) {
		t.Fatalf("VerifySliceAppend dirty-cap mismatch: ok=%v len=%d", ok, len(gotSlice))
	}
	badSlice := bytes.Clone(sliceBytes)
	badSlice[len(badSlice)-1] ^= 1
	gotBad, ok := bao.VerifySliceAppend(dirtyDst[:6], badSlice, 0, 1000, 40000, root64)
	if ok || string(gotBad) != "HDR:::" {
		t.Fatalf("VerifySliceAppend bad slice corrupted prefix: ok=%v got=%q", ok, gotBad)
	}

	// 3. Concurrent hammer under -race across ALL pooled paths simultaneously.
	type fixture struct {
		data  []byte
		comb  []byte
		ob    []byte
		root  [32]byte
		group int
		off   uint64
		len   uint64
		slice []byte
	}
	var fixtures []fixture
	for _, cfg := range []struct {
		group int
		size  int
		off   uint64
		len   uint64
	}{
		{0, 16384, 1024, 14336},
		{0, 196608, 1000, 70000},
		{1, 16384, 2048, 8192},
		{4, 262144, 16384, 65536},
		{5, 65537, 100, 40000},
	} {
		d := bytes.Clone(maxBuf[:cfg.size])
		c, r := bao.EncodeBuf(d, cfg.group, false)
		o, _ := bao.EncodeBuf(d, cfg.group, true)
		var sb bytes.Buffer
		if err := bao.ExtractSliceAt(&sb, bytes.NewReader(d), bytes.NewReader(o), uint64(len(d)), cfg.group, cfg.off, cfg.len); err != nil {
			t.Fatal(err)
		}
		fixtures = append(fixtures, fixture{
			data: d, comb: c, ob: o, root: r,
			group: cfg.group, off: cfg.off, len: cfg.len, slice: sb.Bytes(),
		})
	}

	const workers = 12
	const iters = 12
	var wg sync.WaitGroup
	errCh := make(chan error, workers)
	for w := range workers {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			var encDst, sliceDst []byte
			var scratchBuf bytes.Buffer
			for iter := range iters {
				fx := fixtures[(id+iter)%len(fixtures)]
				opts := bao.Options{Group: fx.group, Outboard: (id+iter)%2 == 1, MaxThreads: (id % 4)}
				encDst, root := opts.EncodeAppend(encDst[:0], fx.data)
				if root != fx.root {
					errCh <- errors.New("concurrent EncodeAppend root mismatch")
					return
				}
				if opts.Outboard {
					if !bytes.Equal(encDst, fx.ob) || !opts.VerifyBuf(fx.data, encDst, root) {
						errCh <- errors.New("concurrent outboard VerifyBuf failed")
						return
					}
				} else {
					if !bytes.Equal(encDst, fx.comb) || !opts.VerifyBuf(encDst, nil, root) {
						errCh <- errors.New("concurrent combined VerifyBuf failed")
						return
					}
				}

				scratchBuf.Reset()
				if err := bao.ExtractSliceAt(&scratchBuf, bytes.NewReader(fx.data), bytes.NewReader(fx.ob), uint64(len(fx.data)), fx.group, fx.off, fx.len); err != nil {
					errCh <- err
					return
				}
				if !bytes.Equal(scratchBuf.Bytes(), fx.slice) {
					errCh <- errors.New("concurrent ExtractSliceAt mismatch")
					return
				}

				var ok bool
				sliceDst, ok = bao.VerifySliceAppend(sliceDst[:0], scratchBuf.Bytes(), fx.group, fx.off, fx.len, fx.root)
				if !ok || !bytes.Equal(sliceDst, fx.data[fx.off:fx.off+fx.len]) {
					errCh <- errors.New("concurrent VerifySliceAppend failed")
					return
				}

				scratchBuf.Reset()
				if ok, err := bao.Decode(&scratchBuf, bytes.NewReader(fx.comb), nil, fx.group, fx.root); err != nil || !ok || !bytes.Equal(scratchBuf.Bytes(), fx.data) {
					errCh <- errors.New("concurrent Decode combined failed")
					return
				}

				scratchBuf.Reset()
				if ok, err := bao.Decode(&scratchBuf, bytes.NewReader(fx.data), bytes.NewReader(fx.ob), fx.group, fx.root); err != nil || !ok || !bytes.Equal(scratchBuf.Bytes(), fx.data) {
					errCh <- errors.New("concurrent Decode outboard failed")
					return
				}

				scratchBuf.Reset()
				if ok, err := bao.DecodeSlice(&scratchBuf, bytes.NewReader(fx.slice), fx.group, fx.off, fx.len, fx.root); err != nil || !ok || !bytes.Equal(scratchBuf.Bytes(), fx.data[fx.off:fx.off+fx.len]) {
					errCh <- errors.New("concurrent DecodeSlice failed")
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
}
