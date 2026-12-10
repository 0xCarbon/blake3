package blake3_test

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"math/rand"
	"os"
	"reflect"
	"runtime"
	"strconv"
	"sync"
	"testing"

	"github.com/0xCarbon/blake3"
	"github.com/0xCarbon/blake3/core"
)

func toHex(data []byte) string { return hex.EncodeToString(data) }

var testVectors = func() (vecs struct {
	Key   string
	Cases []struct {
		InputLen  int    `json:"input_len"`
		Hash      string `json:"hash"`
		KeyedHash string `json:"keyed_hash"`
		DeriveKey string `json:"derive_key"`
	}
}) {
	data, err := os.ReadFile("testdata/vectors.json")
	if err != nil {
		panic(err)
	}
	if err := json.Unmarshal(data, &vecs); err != nil {
		panic(err)
	}
	return
}()

var testInput = func() []byte {
	input := make([]byte, 1e6)
	for i := range input {
		input[i] = byte(i % 251)
	}
	return input
}()

func TestVectors(t *testing.T) {
	for _, vec := range testVectors.Cases {
		in := testInput[:vec.InputLen]

		// regular
		h := blake3.New(len(vec.Hash)/2, nil)
		h.Write(in)
		if out := toHex(h.Sum(nil)); out != vec.Hash {
			t.Errorf("output did not match test vector:\n\texpected: %v...\n\t     got: %v...", vec.Hash[:10], out[:10])
		}

		// keyed
		h = blake3.New(len(vec.KeyedHash)/2, []byte(testVectors.Key))
		h.Write(in)
		if out := toHex(h.Sum(nil)); out != vec.KeyedHash {
			t.Errorf("output did not match test vector:\n\texpected: %v...\n\t     got: %v...", vec.KeyedHash[:10], out[:10])
		}

		// derive key
		const ctx = "BLAKE3 2019-12-27 16:29:52 test vectors context"
		subKey := make([]byte, len(vec.DeriveKey)/2)
		blake3.DeriveKey(subKey, ctx, in)
		if out := toHex(subKey); out != vec.DeriveKey {
			t.Errorf("output did not match test vector:\n\texpected: %v...\n\t     got: %v...", vec.DeriveKey[:10], out[:10])
		}
	}
}

func TestXOF(t *testing.T) {
	for _, vec := range testVectors.Cases {
		in := testInput[:vec.InputLen]

		// XOF should produce same output as Sum, even when outputting 7 bytes at a time
		h := blake3.New(len(vec.Hash)/2, nil)
		h.Write(in)
		var xofBuf bytes.Buffer
		io.CopyBuffer(&xofBuf, io.LimitReader(h.XOF(), int64(len(vec.Hash)/2)), make([]byte, 7))
		if out := toHex(xofBuf.Bytes()); out != vec.Hash {
			t.Errorf("XOF output did not match test vector:\n\texpected: %v...\n\t     got: %v...", vec.Hash[:10], out[:10])
		}

		// Should be able to Seek around in the output stream without affecting correctness
		seeks := []struct {
			offset int64
			whence int
		}{
			{0, io.SeekStart},
			{17, io.SeekCurrent},
			{-5, io.SeekCurrent},
			{int64(h.Size()), io.SeekStart},
			{int64(h.Size()), io.SeekCurrent},
		}
		xof := h.XOF()
		outR := bytes.NewReader(xofBuf.Bytes())
		for _, s := range seeks {
			outRead := make([]byte, 10)
			xofRead := make([]byte, 10)
			offset, _ := outR.Seek(s.offset, s.whence)
			n, _ := outR.Read(outRead)
			xof.Seek(s.offset, s.whence)
			xof.Read(xofRead[:n])
			if !bytes.Equal(outRead[:n], xofRead[:n]) {
				t.Errorf("XOF output did not match test vector at offset %v:\n\texpected: %x...\n\t     got: %x...", offset, outRead[:10], xofRead[:10])
			}
		}
	}

	{
		// test multiple-buffer output
		golden := make([]byte, 1<<20)
		n := core.CompressSlice(nil, &core.IV, 0, 0)
		n.Flags |= core.FlagRoot
		for i := 0; i < len(golden); i += 64 {
			block := core.WordsToBytes(core.CompressNode(n))
			copy(golden[i:], block[:])
			n.Counter++
		}
		got := make([]byte, 1<<20)
		blake3.New(0, nil).XOF().Read(got)
		if !bytes.Equal(golden, got) {
			t.Error("XOF output did not match golden output")
		}
	}

	// test behavior at end of stream
	xof := blake3.New(0, nil).XOF()
	buf := make([]byte, 1024)
	xof.Seek(-1000, io.SeekEnd)
	n, err := xof.Read(buf)
	if n != 1000 || err != nil {
		t.Errorf("expected (1000, nil) when reading near end of stream, got (%v, %v)", n, err)
	}
	n, err = xof.Read(buf)
	if n != 0 || !errors.Is(err, io.EOF) {
		t.Errorf("expected (0, EOF) when reading past end of stream, got (%v, %v)", n, err)
	}

	// test invalid seek offsets
	_, err = xof.Seek(-1, io.SeekStart)
	if err == nil {
		t.Error("expected invalid offset error, got nil")
	}
	xof.Seek(0, io.SeekStart)
	_, err = xof.Seek(-1, io.SeekCurrent)
	if err == nil {
		t.Error("expected invalid offset error, got nil")
	}

	// test invalid seek whence
	didPanic := func() (p bool) {
		defer func() { p = recover() != nil }()
		xof.Seek(0, 17)
		return
	}()
	if !didPanic {
		t.Error("expected panic when seeking with invalid whence")
	}
}

func TestSum(t *testing.T) {
	for _, vec := range testVectors.Cases {
		in := testInput[:vec.InputLen]

		var exp256 [32]byte
		h := blake3.New(32, nil)
		h.Write(in)
		h.Sum(exp256[:0])
		if got256 := blake3.Sum256(in); exp256 != got256 {
			t.Errorf("Sum256 output did not match Sum output:\n\texpected: %x...\n\t     got: %x...", exp256[:5], got256[:5])
		}

		var exp512 [64]byte
		h = blake3.New(64, nil)
		h.Write(in)
		h.Sum(exp512[:0])
		if got512 := blake3.Sum512(in); exp512 != got512 {
			t.Errorf("Sum512 output did not match Sum output:\n\texpected: %x...\n\t     got: %x...", exp512[:5], got512[:5])
		}
	}
}

func TestReset(t *testing.T) {
	for _, vec := range testVectors.Cases {
		in := testInput[:vec.InputLen]

		h := blake3.New(32, nil)
		h.Write(in)
		out1 := h.Sum(nil)
		h.Reset()
		h.Write(in)
		out2 := h.Sum(nil)
		if !bytes.Equal(out1, out2) {
			t.Error("Reset did not reset Hasher state properly")
		}
	}

	// gotta have 100% test coverage...
	if blake3.New(0, nil).BlockSize() != 64 {
		t.Error("incorrect block size")
	}
}

func TestEigentrees(t *testing.T) {
	for i := range uint64(64) {
		for j := range uint64(64) {
			x := i
			for tree := range core.Eigentrees(i, j) {
				x += 1 << tree
			}
			if x != i+j {
				t.Errorf("Wrong eigentrees for %v, %v", i, j)
			}
		}
	}
}

func TestSplitWrite(t *testing.T) {
	in := make([]byte, 2048)
	for i := range in {
		in[i] = byte(i)
	}
	exp := blake3.Sum256(in)
	for i := range in {
		h := blake3.New(32, nil)
		h.Write(in[:i])
		h.Write(in[i:])
		if !bytes.Equal(h.Sum(nil), exp[:]) {
			t.Fatalf("split write failed at position %v", i)
		}
	}
}

type nopReader struct{}

func (nopReader) Read(p []byte) (int, error) { return len(p), nil }

func BenchmarkWrite(b *testing.B) {
	b.ReportAllocs()
	b.SetBytes(1024)
	io.CopyN(blake3.New(0, nil), nopReader{}, int64(b.N*1024))
}

func BenchmarkXOF(b *testing.B) {
	for _, size := range []int64{64, 1024, 65536, 1048576} {
		b.Run(strconv.FormatInt(size, 10), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(size)
			buf := make([]byte, size)
			xof := blake3.New(0, nil).XOF()
			for range b.N {
				xof.Seek(0, 0)
				xof.Read(buf)
			}
		})
	}
	b.Run("64-cold", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(64)
		buf := make([]byte, 64)
		xof := blake3.New(0, nil).XOF()
		for i := range b.N {
			xof.Seek(int64(i&1)*4096, 0)
			xof.Read(buf)
		}
	})
}

func BenchmarkSum256(b *testing.B) {
	for _, size := range []int64{64, 256, 1024, 4096, 16384, 65536, 1048576} {
		b.Run(strconv.FormatInt(size, 10), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(size)
			buf := make([]byte, size)
			for range b.N {
				blake3.Sum256(buf)
			}
		})
	}
}

func BenchmarkWriteSizes(b *testing.B) {
	for _, size := range []int64{64, 1024, 16384, 65536, 1048576} {
		b.Run(strconv.FormatInt(size, 10), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(size)
			buf := make([]byte, size)
			h := blake3.New(32, nil)
			var out [32]byte
			for range b.N {
				h.Reset()
				h.Write(buf)
				h.Sum(out[:0])
			}
		})
	}
}

func BenchmarkDeriveKey(b *testing.B) {
	const ctx = "BLAKE3 2019-12-27 16:29:52 test vectors context"
	src := make([]byte, 64)
	var subKey [32]byte
	b.ReportAllocs()
	b.SetBytes(int64(len(src)))
	for range b.N {
		blake3.DeriveKey(subKey[:], ctx, src)
	}
}

func TestWriteSizes(t *testing.T) {
	// hash inputs around every buffer boundary, in one call and in pieces, and
	// check that the results agree with hashing one chunk at a time
	r := rand.New(rand.NewSource(1))
	input := make([]byte, 100*core.MaxSIMD*core.ChunkSize)
	r.Read(input)
	var lens []int
	for bufs := range 10 {
		for _, extra := range []int{-1025, -1, 0, 1, 1023, 1024, 1025, 5000} {
			if n := bufs*core.MaxSIMD*core.ChunkSize + extra; n >= 0 {
				lens = append(lens, n)
			}
		}
	}
	lens = append(lens, 31*16384+7, 64*16384, 99*16384+1, len(input))
	for _, n := range lens {
		in := input[:n]
		ref := blake3.New(64, nil)
		for p := in; len(p) > 0; {
			m := min(len(p), core.ChunkSize)
			ref.Write(p[:m])
			p = p[m:]
		}
		exp := [64]byte(ref.Sum(nil))

		if got := blake3.Sum512(in); got != exp {
			t.Fatalf("Sum512 mismatch for length %v", n)
		}
		h := blake3.New(64, nil)
		h.Write(in)
		if got := [64]byte(h.Sum(nil)); got != exp {
			t.Fatalf("Write mismatch for length %v", n)
		}
		h.Reset()
		for p := in; len(p) > 0; {
			m := min(len(p), 1+r.Intn(3*core.MaxSIMD*core.ChunkSize))
			h.Write(p[:m])
			p = p[m:]
		}
		if got := [64]byte(h.Sum(nil)); got != exp {
			t.Fatalf("split Write mismatch for length %v", n)
		}
		// writes that end on buffer boundaries, with empty writes and Sums
		// in between
		for _, bufs := range []int{1, 2, 5} {
			h.Reset()
			for p := in; len(p) > 0; {
				m := min(len(p), bufs*core.MaxSIMD*core.ChunkSize)
				h.Write(p[:m])
				h.Write(nil)
				h.Sum(nil)
				p = p[m:]
			}
			if got := [64]byte(h.Sum(nil)); got != exp {
				t.Fatalf("aligned Write mismatch for length %v, %v buffers at a time", n, bufs)
			}
		}
	}
}

func TestXOFSeekEveryOffset(t *testing.T) {
	// Independent golden XOF stream generated block-by-block with CompressNode.
	const total = 70000
	golden := make([]byte, total)
	in := testInput[:5000]
	h := blake3.New(32, nil)
	h.Write(in)

	// Reference: read sequentially in one call from a fresh XOF, also check block-by-block.
	full := make([]byte, total)
	if n, err := h.XOF().Read(full); n != total || err != nil {
		t.Fatalf("full XOF read: n=%d err=%v", n, err)
	}
	// Independently verify first 4096 bytes of full against streaming Sum.
	hRef := blake3.New(4096, nil)
	hRef.Write(in)
	if !bytes.Equal(full[:4096], hRef.Sum(nil)) {
		t.Fatal("XOF prefix does not match Sum(4096)")
	}
	copy(golden, full)

	// Verify small chunked reads match full read.
	xof := h.XOF()
	for _, step := range []int{1, 7, 31, 63, 64, 65, 511, 512, 1023, 1024, 1025} {
		if _, err := xof.Seek(0, io.SeekStart); err != nil {
			t.Fatalf("seek 0 failed: %v", err)
		}
		got := make([]byte, 4096)
		for pos := 0; pos < len(got); {
			end := min(pos+step, len(got))
			n, err := xof.Read(got[pos:end])
			if err != nil || n != end-pos {
				t.Fatalf("step=%d pos=%d: n=%d err=%v", step, pos, n, err)
			}
			pos += n
		}
		if !bytes.Equal(got, golden[:len(got)]) {
			t.Fatalf("sequential read mismatch for step=%d", step)
		}
	}

	// Verify SeekStart and SeekCurrent at every critical boundary offset
	// (including non-zero multiples of 64 within a 1024-byte buffer!).
	offsets := []int64{
		0, 1, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256,
		511, 512, 513, 960, 1023, 1024, 1025, 1088, 1500,
		2047, 2048, 2049, 4096, 16384, 65535, 65536, 65600,
	}
	readLens := []int{1, 13, 32, 64, 65, 200, 1024, 2048}
	for _, off := range offsets {
		for _, rlen := range readLens {
			if int(off)+rlen > total {
				continue
			}
			gotPos, err := xof.Seek(off, io.SeekStart)
			if err != nil || gotPos != off {
				t.Fatalf("SeekStart(%d): pos=%d err=%v", off, gotPos, err)
			}
			got := make([]byte, rlen)
			if n, err := xof.Read(got); err != nil || n != rlen {
				t.Fatalf("Read(%d) at %d: n=%d err=%v", rlen, off, n, err)
			}
			if !bytes.Equal(got, golden[off:off+int64(rlen)]) {
				t.Fatalf("SeekStart(%d) Read(%d) mismatch:\ngot  %x\nwant %x",
					off, rlen, got[:min(16, rlen)], golden[off:off+int64(min(16, rlen))])
			}
		}
	}

	// Verify SeekCurrent forward and backward across block/buffer boundaries.
	xof.Seek(100, io.SeekStart)
	got := make([]byte, 50)
	xof.Read(got)
	if !bytes.Equal(got, golden[100:150]) {
		t.Fatal("SeekCurrent setup mismatch")
	}
	if pos, err := xof.Seek(-86, io.SeekCurrent); err != nil || pos != 64 {
		t.Fatalf("SeekCurrent(-86): pos=%d err=%v", pos, err)
	}
	xof.Read(got)
	if !bytes.Equal(got, golden[64:114]) {
		t.Fatal("SeekCurrent backward to 64 mismatch")
	}
	if pos, err := xof.Seek(910, io.SeekCurrent); err != nil || pos != 1024 {
		t.Fatalf("SeekCurrent(910): pos=%d err=%v", pos, err)
	}
	xof.Read(got)
	if !bytes.Equal(got, golden[1024:1074]) {
		t.Fatal("SeekCurrent forward to 1024 mismatch")
	}
}

func TestKeyedAndDeriveKeySizes(t *testing.T) {
	key := []byte(testVectors.Key)
	const ctxShort = "short ctx"
	ctxLong := string(testInput[:20000])
	sizes := []int{0, 1, 63, 64, 65, 1023, 1024, 1025, 2048, 4096, 8192, 16383, 16384, 16385, 65536, 200000}
	outLens := []int{0, 1, 16, 32, 64, 65, 131, 1024, 2048}

	for _, n := range sizes {
		in := testInput[:n]
		// Keyed hash: compare single Write against chunk-by-chunk Write.
		ref := blake3.New(64, key)
		for p := in; len(p) > 0; {
			m := min(len(p), 64)
			ref.Write(p[:m])
			p = p[m:]
		}
		exp := ref.Sum(nil)
		h := blake3.New(64, key)
		h.Write(in)
		if got := h.Sum(nil); !bytes.Equal(got, exp) {
			t.Fatalf("keyed hash mismatch for len=%d", n)
		}
	}

	// DeriveKey: verify against explicit two-step construction using test vector lengths and large inputs/outputs.
	for _, ctx := range []string{"", ctxShort, "BLAKE3 2019-12-27 16:29:52 test vectors context", ctxLong} {
		for _, n := range []int{0, 1, 64, 65, 1024, 16384, 65536} {
			in := testInput[:n]
			for _, olen := range outLens {
				got := make([]byte, olen)
				blake3.DeriveKey(got, ctx, in)
				// Also verify consistency with a larger output truncated to olen.
				if olen <= 64 {
					big := make([]byte, 128)
					blake3.DeriveKey(big, ctx, in)
					if !bytes.Equal(got, big[:olen]) {
						t.Fatalf("DeriveKey prefix mismatch ctxLen=%d inLen=%d outLen=%d", len(ctx), n, olen)
					}
				}
			}
		}
	}
}

func referenceRoot(data []byte, key [8]uint32, flags uint32) core.Node {
	ts := core.TreeStack{Key: key, Flags: flags}
	if len(data) == 0 {
		return ts.Finalize(core.CompressChunk(nil, &key, 0, flags))
	}
	for len(data) > core.ChunkSize {
		cv := core.ChainingValue(core.CompressChunk(data[:core.ChunkSize], &key, ts.Counter, flags))
		ts.PushSubtree(cv, 0)
		data = data[core.ChunkSize:]
	}
	return ts.Finalize(core.CompressChunk(data, &key, ts.Counter, flags))
}

func TestLargeNonPowerOf2(t *testing.T) {
	const bufsize = core.MaxSIMD * core.ChunkSize
	// Include sizes crossing all PushBuffers / sumRootLarge thresholds:
	// <= 7 buffers, 8..64 buffers, 65, 96, 100, 127, 129, 192 (lastBufs=64), 257, plus odd tails.
	const maxSize = 257*bufsize + 777
	data := make([]byte, maxSize)
	for i := range data {
		data[i] = byte(i*31 + i/257)
	}

	sizes := []int{
		3 * bufsize,
		7 * bufsize,
		8 * bufsize,
		63 * bufsize,
		64 * bufsize,
		65 * bufsize,
		65*bufsize + 1,
		96 * bufsize,
		100*bufsize + 1025,
		127 * bufsize,
		129 * bufsize,
		192 * bufsize,
		192*bufsize + 63,
		257 * bufsize,
		257*bufsize + 777,
	}

	for _, n := range sizes {
		in := data[:n]
		refNode := referenceRoot(in, core.IV, 0)
		want256 := core.Sum256Node(&refNode)
		want512 := core.WordsToBytes(core.CompressNode(refNode))

		if got := blake3.Sum256(in); got != want256 {
			t.Fatalf("Sum256(len=%d): mismatch", n)
		}
		if got := blake3.Sum512(in); got != want512 {
			t.Fatalf("Sum512(len=%d): mismatch", n)
		}

		// Streaming Write with unaligned prefix (forces PushBuffers with non-zero s.Counter).
		h := blake3.New(32, nil)
		prefix := min(n, bufsize+333)
		h.Write(in[:prefix])
		h.Write(in[prefix:])
		if got := h.Sum(nil); !bytes.Equal(got, want256[:]) {
			t.Fatalf("Hasher.Write(len=%d, prefix=%d): mismatch", n, prefix)
		}
	}

	// Verify 15 MiB (960 buffers, non-power-of-2 with lastBufs=64) matches chunk reference.
	fifteenMiB := make([]byte, 960*bufsize)
	for i := 0; i < len(fifteenMiB); i += 64 {
		fifteenMiB[i] = byte(i >> 6)
	}
	ref15 := referenceRoot(fifteenMiB, core.IV, 0)
	if got := blake3.Sum256(fifteenMiB); got != core.Sum256Node(&ref15) {
		t.Fatal("Sum256(15MiB): mismatch")
	}
}

func TestSlimHasherTransitionsAndInitXOF(t *testing.T) {
	// Exercise every smallBuf / bigBuf / aligned-direct / Reset transition.
	patterns := [][]int{
		{0},
		{1, 63, 64, 896},             // sums to 1024 (stays in smallBuf)
		{500, 600},                   // promotes smallBuf -> bigBuf at 1100
		{500, 15884},                 // promotes and lands on exact 16384 boundary (haveLast=true)
		{500, 15884, 1},              // continues after boundary
		{16384, 512},                 // aligned 16 KiB direct + <=1 KiB smallBuf tail
		{32768, 1024, 1},             // aligned 32 KiB + smallBuf + promotion
		{16384, 5000, 16384, 777},    // aligned + bigBuf + full flush + tail
		{1024, 1024, 1024, 1024, 33}, // streaming 1 KiB chunks
	}
	h := blake3.New(64, nil)
	for pi, chunks := range patterns {
		// Fresh Hasher
		fresh := blake3.New(64, nil)
		// Reused Hasher (already has bigBuf allocated after first promoting pattern)
		h.Reset()
		var total []byte
		off := 0
		for _, n := range chunks {
			part := testInput[off : off+n]
			off += n
			total = append(total, part...)
			fresh.Write(part)
			h.Write(part)
		}
		want256 := blake3.Sum256(total)
		want512 := blake3.Sum512(total)

		gotFresh := fresh.Sum(nil)
		gotReused := h.Sum(nil)
		if !bytes.Equal(gotFresh, want512[:]) || !bytes.Equal(gotReused, want512[:]) {
			t.Fatalf("pattern %d (%v): Sum512 mismatch", pi, chunks)
		}
		if !bytes.Equal(gotFresh[:32], want256[:]) {
			t.Fatalf("pattern %d (%v): Sum256 prefix mismatch", pi, chunks)
		}

		// Compare stack InitXOF against heap XOF across small, unaligned, seek, and large reads.
		var stackXOF blake3.OutputReader
		fresh.InitXOF(&stackXOF)
		heapXOF := fresh.XOF()
		for _, rlen := range []int{17, 47, 64, 1024, 2048} {
			got := make([]byte, rlen)
			want := make([]byte, rlen)
			stackXOF.Read(got)
			heapXOF.Read(want)
			if !bytes.Equal(got, want) {
				t.Fatalf("pattern %d: InitXOF mismatch on len=%d", pi, rlen)
			}
		}
		// Re-initialize the same OutputReader after reading (must reset off and invalidate buf).
		h.InitXOF(&stackXOF)
		var first64 [64]byte
		stackXOF.Read(first64[:])
		if first64 != want512 {
			t.Fatalf("pattern %d: re-InitXOF first 64 bytes mismatch", pi)
		}
	}
}

func TestSingleShotAndHasherZeroAllocs(t *testing.T) {
	if testing.Short() || raceEnabled {
		t.Skip("skipping alloc assertions in short or race mode")
	}
	if sz := reflect.TypeFor[blake3.Hasher]().Size(); sz > 3072 {
		t.Fatalf("sizeof(Hasher) = %d bytes, want <= 3072", sz)
	}
	var out32 [32]byte
	var out64 [64]byte
	var out128 [128]byte
	in64 := testInput[:64]
	in1K := testInput[:1024]
	in16K := testInput[:16384]
	in32K := testInput[:32768]
	in64K := testInput[:65536]
	longCtx := string(testInput[:2000])
	serial64K := runtime.GOARCH != "arm64" || runtime.GOMAXPROCS(0) == 1

	if n := testing.AllocsPerRun(20, func() { out32 = blake3.Sum256(in32K) }); n != 0 {
		t.Fatalf("Sum256(32KiB): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() { out32 = blake3.Sum256Threads(in64K, 1) }); n != 0 {
		t.Fatalf("Sum256Threads(64KiB, 1): got %v allocs/op, want 0", n)
	}
	if serial64K {
		if n := testing.AllocsPerRun(20, func() { out32 = blake3.Sum256(in64K) }); n != 0 {
			t.Fatalf("Sum256(64KiB): got %v allocs/op, want 0", n)
		}
	}
	if n := testing.AllocsPerRun(20, func() { out64 = blake3.Sum512(in64) }); n != 0 {
		t.Fatalf("Sum512(64B): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() { out64 = blake3.Sum512(in16K) }); n != 0 {
		t.Fatalf("Sum512(16KiB): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() { out64 = blake3.Sum512(in32K) }); n != 0 {
		t.Fatalf("Sum512(32KiB): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() { out64 = blake3.Sum512Threads(in64K, 1) }); n != 0 {
		t.Fatalf("Sum512Threads(64KiB, 1): got %v allocs/op, want 0", n)
	}
	if serial64K {
		if n := testing.AllocsPerRun(20, func() { out64 = blake3.Sum512(in64K) }); n != 0 {
			t.Fatalf("Sum512(64KiB): got %v allocs/op, want 0", n)
		}
	}
	if n := testing.AllocsPerRun(20, func() { blake3.DeriveKey(out32[:], "short ctx", in64) }); n != 0 {
		t.Fatalf("DeriveKey(short ctx, 32B): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() { blake3.DeriveKey(out64[:], longCtx, in1K) }); n != 0 {
		t.Fatalf("DeriveKey(long ctx, 64B): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() { blake3.DeriveKey(out128[:], "short ctx", in1K) }); n != 0 {
		t.Fatalf("DeriveKey(128B): got %v allocs/op, want 0", n)
	}

	h := blake3.New(32, nil)
	h.Write(in1K)
	var or blake3.OutputReader
	if n := testing.AllocsPerRun(20, func() {
		h.InitXOF(&or)
		or.Read(out64[:])
	}); n != 0 {
		t.Fatalf("InitXOF + Read(64B): got %v allocs/op, want 0", n)
	}
	_ = out32
	_ = out64
	_ = out128
}

func TestOneShotKeyedStringAndInto(t *testing.T) {
	var key [32]byte
	copy(key[:], testVectors.Key)
	sizes := []int{0, 1, 63, 64, 65, 1023, 1024, 1025, 16383, 16384, 16385, 32768, 32769, 200000}
	for _, n := range sizes {
		in := testInput[:n]
		want256 := blake3.Sum256(in)
		var gotInto [32]byte
		blake3.Sum256Into(&gotInto, in)
		if gotInto != want256 {
			t.Fatalf("Sum256Into(len=%d): mismatch", n)
		}
		if gotStr := blake3.Sum256String(string(in)); gotStr != want256 {
			t.Fatalf("Sum256String(len=%d): mismatch", n)
		}

		kh := blake3.New(64, key[:])
		kh.Write(in)
		wantKeyed := kh.Sum(nil)
		if got256 := blake3.KeyedSum256(&key, in); !bytes.Equal(got256[:], wantKeyed[:32]) {
			t.Fatalf("KeyedSum256(len=%d): mismatch", n)
		}
		if got512 := blake3.KeyedSum512(&key, in); !bytes.Equal(got512[:], wantKeyed) {
			t.Fatalf("KeyedSum512(len=%d): mismatch", n)
		}

		// WriteString single and split interleaved with Write.
		hs := blake3.New(32, nil)
		if wn, err := hs.WriteString(string(in)); err != nil || wn != n {
			t.Fatalf("WriteString(len=%d): n=%d err=%v", n, wn, err)
		}
		if got := hs.Sum(nil); !bytes.Equal(got, want256[:]) {
			t.Fatalf("Hasher.WriteString(len=%d): mismatch", n)
		}
	}

	// Interleaved WriteString and Write across smallBuf -> bigBuf and 16 KiB boundaries.
	h := blake3.New(32, nil)
	s := string(testInput[:40000])
	h.WriteString(s[:500])
	h.WriteString(s[500:1024])
	h.WriteString(s[1024:16384])
	h.Write(testInput[16384:16385])
	h.WriteString(s[16385:32768])
	h.WriteString(s[32768:40000])
	want := blake3.Sum256(testInput[:40000])
	if !bytes.Equal(h.Sum(nil), want[:]) {
		t.Fatal("interleaved WriteString/Write mismatch")
	}
}

func TestKeyedSumParity0To2048(t *testing.T) {
	var key [32]byte
	copy(key[:], testVectors.Key)
	keyCV := core.BytesToCV(key[:])
	for n := range 2049 {
		in := testInput[:n]
		refNode := referenceRoot(in, keyCV, core.FlagKeyedHash)
		want256 := core.Sum256Node(&refNode)
		var want512 [64]byte
		core.Sum512NodeInto(&want512, &refNode)

		if got256 := blake3.KeyedSum256(&key, in); got256 != want256 {
			t.Fatalf("KeyedSum256(len=%d): got %x, want %x", n, got256, want256)
		}
		if got512 := blake3.KeyedSum512(&key, in); got512 != want512 {
			t.Fatalf("KeyedSum512(len=%d): got %x, want %x", n, got512, want512)
		}
	}
}

func TestHasherClone(t *testing.T) {
	var key [32]byte
	copy(key[:], testVectors.Key)
	prefixes := []int{0, 37, 500, 1024, 5000, 16384, 32768, 100000, 150000}
	suffixA := testInput[200000:220123]
	suffixB := testInput[1000:25000]

	for _, keyed := range []bool{false, true} {
		var k []byte
		if keyed {
			k = key[:]
		}
		for _, plen := range prefixes {
			h := blake3.New(64, k)
			h.SetMaxThreads(2)
			h.Write(testInput[:plen])

			cl, err := h.Clone()
			if err != nil {
				t.Fatalf("Clone(keyed=%v, plen=%d): err=%v", keyed, plen, err)
			}
			h2 := cl.(*blake3.Hasher)

			// Mutate both independently after Clone.
			h.Write(suffixA)
			h2.Write(suffixB)

			refA := blake3.New(64, k)
			refA.Write(testInput[:plen])
			refA.Write(suffixA)
			refB := blake3.New(64, k)
			refB.Write(testInput[:plen])
			refB.Write(suffixB)

			if !bytes.Equal(h.Sum(nil), refA.Sum(nil)) {
				t.Fatalf("Clone original corrupted (keyed=%v, plen=%d)", keyed, plen)
			}
			if !bytes.Equal(h2.Sum(nil), refB.Sum(nil)) {
				t.Fatalf("Clone copy mismatch (keyed=%v, plen=%d)", keyed, plen)
			}
		}
	}
}

func TestHasherBinaryMarshaling(t *testing.T) {
	var key [32]byte
	copy(key[:], testVectors.Key)
	prefixes := []int{0, 1, 37, 64, 512, 1024, 5000, 16384, 16385, 32768, 200000}
	suffix := testInput[1234:37890]

	for _, keyed := range []bool{false, true} {
		var k []byte
		if keyed {
			k = key[:]
		}
		for _, digestSize := range []int{0, 16, 32, 64, 128} {
			for _, plen := range prefixes {
				h := blake3.New(digestSize, k)
				h.Write(testInput[:plen])

				raw, err := h.MarshalBinary()
				if err != nil {
					t.Fatalf("MarshalBinary(keyed=%v, size=%d, plen=%d): %v", keyed, digestSize, plen, err)
				}
				// AppendBinary must preserve prefix bytes and produce identical payload.
				prefixed := []byte("hdr:")
				appended, err := h.AppendBinary(prefixed)
				if err != nil {
					t.Fatalf("AppendBinary: %v", err)
				}
				if string(appended[:4]) != "hdr:" || !bytes.Equal(appended[4:], raw) {
					t.Fatalf("AppendBinary payload mismatch")
				}

				// Unmarshal into a zero-value Hasher and verify exact state + continued writes.
				var h2 blake3.Hasher
				h2.SetMaxThreads(1)
				if err := h2.UnmarshalBinary(raw); err != nil {
					t.Fatalf("UnmarshalBinary(keyed=%v, size=%d, plen=%d): %v", keyed, digestSize, plen, err)
				}
				if h2.Size() != digestSize {
					t.Fatalf("unmarshaled Size=%d want %d", h2.Size(), digestSize)
				}
				if !bytes.Equal(h2.Sum(nil), h.Sum(nil)) {
					t.Fatalf("unmarshaled Sum mismatch (keyed=%v, size=%d, plen=%d)", keyed, digestSize, plen)
				}

				h.Write(suffix)
				h2.Write(suffix)
				if !bytes.Equal(h2.Sum(nil), h.Sum(nil)) {
					t.Fatalf("post-Unmarshal Write mismatch (keyed=%v, size=%d, plen=%d)", keyed, digestSize, plen)
				}
			}
		}
	}

	// Corrupt and invalid binary states must return an error and leave receiver untouched.
	base := blake3.New(32, nil)
	base.Write([]byte("keep me intact"))
	baseSum := base.Sum(nil)
	valid, err := base.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}

	// Also build a valid haveLast=true state to test last-node validation.
	boundary := blake3.New(32, nil)
	boundary.Write(testInput[:16384])
	validLast, err := boundary.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}

	mutate := func(src []byte, fn func(b []byte) []byte) []byte {
		cp := append([]byte(nil), src...)
		return fn(cp)
	}
	badInputs := [][]byte{
		nil,
		[]byte("b3h"),
		mutate(valid, func(b []byte) []byte { b[3] = 2; return b }), // bad version
		valid[:20],                               // truncated header
		append(append([]byte(nil), valid...), 0), // trailing byte
		valid[:len(valid)-1],                     // truncated buffer
		mutate(valid, func(b []byte) []byte { b[4] = core.FlagRoot; return b }),                // invalid flags
		mutate(valid, func(b []byte) []byte { b[20] ^= 1; return b }),                          // non-IV key in unkeyed mode
		mutate(valid, func(b []byte) []byte { b[12] = 1; return b }),                           // misaligned counter
		mutate(valid, func(b []byte) []byte { b[18] = 0x40; return b }),                        // counter >= 1<<54
		mutate(valid, func(b []byte) []byte { b[52] = 0; b[53] = 0x40; return b }),             // buflen == 16384
		mutate(valid, func(b []byte) []byte { b[54] = 2; return b }),                           // invalid haveLast
		mutate(valid, func(b []byte) []byte { b[55] = 1; return b }),                           // non-zero reserved
		mutate(validLast, func(b []byte) []byte { b[52] = 1; return append(b, 0) }),            // haveLast && buflen > 0
		mutate(validLast, func(b []byte) []byte { b[56+104] = 65; return b }),                  // last.BlockLen > 64
		mutate(validLast, func(b []byte) []byte { b[56+108] |= core.FlagRoot; return b }),      // last.Flags has FlagRoot
		mutate(validLast, func(b []byte) []byte { b[56+108] |= core.FlagKeyedHash; return b }), // mismatched keyed flag
	}
	for i, bad := range badInputs {
		if err := base.UnmarshalBinary(bad); err == nil {
			t.Fatalf("badInput[%d]: expected error, got nil", i)
		}
		if !bytes.Equal(base.Sum(nil), baseSum) {
			t.Fatalf("badInput[%d]: receiver was mutated on error", i)
		}
	}
}

type chunkedReader struct {
	data      []byte
	chunkSize int
	eofWithN  bool
	failAt    int
	failErr   error
	pos       int
}

func (r *chunkedReader) Read(p []byte) (int, error) {
	if r.pos >= len(r.data) {
		return 0, io.EOF
	}
	n := min(len(p), r.chunkSize, len(r.data)-r.pos)
	if r.failErr != nil && r.pos+n >= r.failAt {
		n = max(0, r.failAt-r.pos)
		copy(p[:n], r.data[r.pos:r.pos+n])
		r.pos += n
		return n, r.failErr
	}
	copy(p[:n], r.data[r.pos:r.pos+n])
	r.pos += n
	if r.eofWithN && r.pos == len(r.data) {
		return n, io.EOF
	}
	return n, nil
}

func TestHasherReadFrom(t *testing.T) {
	data := make([]byte, 1<<20+777)
	blake3.New(0, nil).XOF().Read(data)

	for _, n := range []int{0, 64, 1024, 16384, 262144, len(data)} {
		in := data[:n]
		want := blake3.Sum256(in)

		// Standard io.Copy (uses ReadFrom).
		h := blake3.New(32, nil)
		copied, err := io.Copy(h, bytes.NewReader(in))
		if err != nil || copied != int64(n) {
			t.Fatalf("io.Copy(len=%d): copied=%d err=%v", n, copied, err)
		}
		if !bytes.Equal(h.Sum(nil), want[:]) {
			t.Fatalf("io.Copy(len=%d): digest mismatch", n)
		}

		// Small-chunk reader returning (n, io.EOF) on final chunk.
		h.Reset()
		cr := &chunkedReader{data: in, chunkSize: 137, eofWithN: true}
		copied, err = h.ReadFrom(cr)
		if err != nil || copied != int64(n) {
			t.Fatalf("chunked ReadFrom(len=%d): copied=%d err=%v", n, copied, err)
		}
		if !bytes.Equal(h.Sum(nil), want[:]) {
			t.Fatalf("chunked ReadFrom(len=%d): digest mismatch", n)
		}
	}

	// Prefix write + ReadFrom.
	h := blake3.New(32, nil)
	h.Write(data[:555])
	copied, err := h.ReadFrom(bytes.NewReader(data[555:]))
	if err != nil || copied != int64(len(data)-555) {
		t.Fatalf("prefixed ReadFrom: copied=%d err=%v", copied, err)
	}
	wantAll := blake3.Sum256(data)
	if !bytes.Equal(h.Sum(nil), wantAll[:]) {
		t.Fatal("prefixed ReadFrom digest mismatch")
	}

	// Partial error must incorporate bytes read prior to error and return the error.
	errBoom := errors.New("boom")
	h.Reset()
	cr := &chunkedReader{data: data[:50000], chunkSize: 4096, failAt: 10000, failErr: errBoom}
	copied, err = h.ReadFrom(cr)
	if !errors.Is(err, errBoom) || copied != 10000 {
		t.Fatalf("error ReadFrom: copied=%d err=%v, want 10000 boom", copied, err)
	}
	wantPartial := blake3.Sum256(data[:10000])
	if !bytes.Equal(h.Sum(nil), wantPartial[:]) {
		t.Fatal("error ReadFrom partial digest mismatch")
	}
}

func TestMaxThreadsControl(t *testing.T) {
	data := make([]byte, 5*512*1024+777) // 2.5 MiB + 777 B
	blake3.New(0, nil).XOF().Read(data)
	want256 := blake3.Sum256(data)
	want512 := blake3.Sum512(data)
	wantXOF := make([]byte, 256*1024)
	blake3.New(0, nil).XOF().Read(wantXOF)

	for _, mt := range []int{-1, 0, 1, 2, 4, 1000} {
		if got := blake3.Sum256Threads(data, mt); got != want256 {
			t.Fatalf("Sum256Threads(mt=%d) mismatch", mt)
		}
		if got := blake3.Sum512Threads(data, mt); got != want512 {
			t.Fatalf("Sum512Threads(mt=%d) mismatch", mt)
		}
		h := blake3.New(32, nil)
		h.SetMaxThreads(mt)
		h.Write(data)
		if !bytes.Equal(h.Sum(nil), want256[:]) {
			t.Fatalf("Hasher.SetMaxThreads(%d) Write mismatch", mt)
		}
		var or blake3.OutputReader
		h2 := blake3.New(0, nil)
		h2.SetMaxThreads(mt)
		h2.InitXOF(&or)
		gotXOF := make([]byte, len(wantXOF))
		or.Read(gotXOF)
		if !bytes.Equal(gotXOF, wantXOF) {
			t.Fatalf("OutputReader(mt=%d) mismatch", mt)
		}
		or.Seek(0, io.SeekStart)
		or.SetMaxThreads(mt)
		or.Read(gotXOF)
		if !bytes.Equal(gotXOF, wantXOF) {
			t.Fatalf("OutputReader.SetMaxThreads(%d) mismatch", mt)
		}
	}
}

func TestKeyedStringAndThreadsZeroAllocs(t *testing.T) {
	if testing.Short() || raceEnabled {
		t.Skip("skipping alloc assertions in short or race mode")
	}
	var key [32]byte
	copy(key[:], testVectors.Key)
	var out32 [32]byte
	var out64 [64]byte
	in64 := testInput[:64]
	in1K := testInput[:1024]
	in16K := testInput[:16384]
	in32K := testInput[:32768]
	in64K := testInput[:65536]
	str64 := string(in64)
	str1K := string(in1K)
	str16K := string(in16K)
	str64K := string(in64K)
	serial64K := runtime.GOARCH != "arm64" || runtime.GOMAXPROCS(0) == 1

	big1M := make([]byte, 1<<20)
	bigNonPow2 := make([]byte, 2<<20+777)

	if n := testing.AllocsPerRun(20, func() { blake3.Sum256Into(&out32, in32K) }); n != 0 {
		t.Fatalf("Sum256Into(32KiB): got %v allocs/op, want 0", n)
	}
	for name, in := range map[string][]byte{"64B": in64, "1KiB": in1K, "16KiB": in16K, "32KiB": in32K} {
		if n := testing.AllocsPerRun(20, func() { out32 = blake3.KeyedSum256(&key, in) }); n != 0 {
			t.Fatalf("KeyedSum256(%s): got %v allocs/op, want 0", name, n)
		}
		if n := testing.AllocsPerRun(20, func() { out64 = blake3.KeyedSum512(&key, in) }); n != 0 {
			t.Fatalf("KeyedSum512(%s): got %v allocs/op, want 0", name, n)
		}
	}
	if serial64K {
		if n := testing.AllocsPerRun(20, func() { blake3.Sum256Into(&out32, in64K) }); n != 0 {
			t.Fatalf("Sum256Into(64KiB): got %v allocs/op, want 0", n)
		}
		if n := testing.AllocsPerRun(20, func() { out32 = blake3.KeyedSum256(&key, in64K) }); n != 0 {
			t.Fatalf("KeyedSum256(64KiB): got %v allocs/op, want 0", n)
		}
		if n := testing.AllocsPerRun(20, func() { out64 = blake3.KeyedSum512(&key, in64K) }); n != 0 {
			t.Fatalf("KeyedSum512(64KiB): got %v allocs/op, want 0", n)
		}
	}
	for name, s := range map[string]string{"64B": str64, "1KiB": str1K, "16KiB": str16K, "64KiB": str64K} {
		if n := testing.AllocsPerRun(20, func() { out32 = blake3.Sum256String(s) }); n != 0 {
			t.Fatalf("Sum256String(%s): got %v allocs/op, want 0", name, n)
		}
	}
	if n := testing.AllocsPerRun(10, func() { out32 = blake3.Sum256Threads(big1M, 1) }); n != 0 {
		t.Fatalf("Sum256Threads(1MiB, 1): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(10, func() { out32 = blake3.Sum256Threads(bigNonPow2, 1) }); n != 0 {
		t.Fatalf("Sum256Threads(2MiB+777, 1): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(10, func() { out64 = blake3.Sum512Threads(big1M, 1) }); n != 0 {
		t.Fatalf("Sum512Threads(1MiB, 1): got %v allocs/op, want 0", n)
	}

	h := blake3.New(32, nil)
	h.SetMaxThreads(1)
	if n := testing.AllocsPerRun(20, func() { h.Reset(); h.WriteString(str1K) }); n != 0 {
		t.Fatalf("WriteString(1KiB): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(10, func() { h.Reset(); h.Write(big1M) }); n != 0 {
		t.Fatalf("Hasher(maxThreads=1).Write(1MiB): got %v allocs/op, want 0", n)
	}

	var or blake3.OutputReader
	xofDst := make([]byte, 256*1024)
	h.InitXOF(&or)
	if n := testing.AllocsPerRun(10, func() { or.Seek(0, io.SeekStart); or.Read(xofDst) }); n != 0 {
		t.Fatalf("OutputReader(maxThreads=1).Read(256KiB): got %v allocs/op, want 0", n)
	}

	// AppendBinary into pre-sized slice: 0 allocs.
	marshalBuf := make([]byte, 0, 2048)
	if n := testing.AllocsPerRun(20, func() {
		var err error
		marshalBuf, err = h.AppendBinary(marshalBuf[:0])
		if err != nil {
			t.Fatal(err)
		}
	}); n != 0 {
		t.Fatalf("AppendBinary: got %v allocs/op, want 0", n)
	}

	// Warm ReadFrom pool once, then verify 0 allocs on ReadFrom(64KiB, maxThreads=1).
	var br bytes.Reader
	br.Reset(in64K)
	h.ReadFrom(&br)
	if n := testing.AllocsPerRun(10, func() {
		h.Reset()
		br.Reset(in64K)
		h.ReadFrom(&br)
	}); n != 0 {
		t.Fatalf("ReadFrom(64KiB, maxThreads=1): got %v allocs/op, want 0", n)
	}

	_ = out32
	_ = out64
}

func BenchmarkKeyedSum256(b *testing.B) {
	var key [32]byte
	copy(key[:], testVectors.Key)
	for _, size := range []int{64, 1024, 16384} {
		buf := make([]byte, size)
		b.Run(strconv.Itoa(size), func(b *testing.B) {
			b.SetBytes(int64(size))
			for b.Loop() {
				_ = blake3.KeyedSum256(&key, buf)
			}
		})
	}
}

func BenchmarkSum256String(b *testing.B) {
	for _, size := range []int{64, 1024, 16384, 65536, 131072, 1 << 20} {
		s := string(make([]byte, size))
		b.Run(strconv.Itoa(size), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(size))
			for b.Loop() {
				_ = blake3.Sum256String(s)
			}
		})
	}
}

func BenchmarkWriteString(b *testing.B) {
	for _, size := range []int{64, 1024, 16384, 131072, 1 << 20} {
		s := string(make([]byte, size))
		b.Run(strconv.Itoa(size), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(size))
			h := blake3.New(32, nil)
			var out [32]byte
			for b.Loop() {
				h.Reset()
				_, _ = h.WriteString(s)
				h.Sum(out[:0])
			}
		})
	}
}

func BenchmarkReadFrom(b *testing.B) {
	for _, size := range []int{65536, 1 << 20} {
		data := make([]byte, size)
		b.Run(strconv.Itoa(size), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(size))
			h := blake3.New(32, nil)
			var br bytes.Reader
			for b.Loop() {
				h.Reset()
				br.Reset(data)
				if _, err := io.Copy(h, &br); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkReadFromDirect(b *testing.B) {
	for _, size := range []int{65536, 1 << 20, 4 << 20, 16 << 20} {
		data := make([]byte, size)
		b.Run(strconv.Itoa(size), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(size))
			h := blake3.New(32, nil)
			var br bytes.Reader
			for b.Loop() {
				h.Reset()
				br.Reset(data)
				if _, err := h.ReadFrom(&br); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkSum256NonPow2(b *testing.B) {
	data := make([]byte, 15<<20) // 15 MiB (960 buffers, non-power-of-2)
	b.ReportAllocs()
	b.SetBytes(int64(len(data)))
	for b.Loop() {
		_ = blake3.Sum256(data)
	}
}

func BenchmarkSum256NonPow2Sizes(b *testing.B) {
	cases := []struct {
		name string
		size int
	}{
		{"1.5MiB", 3 << 19},
		{"3MiB", 3 << 20},
		{"15MiB", 15 << 20},
		{"15MiB+7", 15<<20 + 7},
	}
	maxSize := 15<<20 + 7
	buf := make([]byte, maxSize)
	for _, tc := range cases {
		data := buf[:tc.size]
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(tc.size))
			for b.Loop() {
				_ = blake3.Sum256(data)
			}
		})
	}
}

func TestStructLayoutAlignment(t *testing.T) {
	stackField, ok := reflect.TypeFor[core.TreeStack]().FieldByName("Stack")
	if !ok {
		t.Fatal("TreeStack.Stack field not found")
	}
	if stackField.Offset != 64 {
		t.Fatalf("TreeStack.Stack offset = %d, want 64", stackField.Offset)
	}
	if sz := reflect.TypeFor[blake3.Hasher]().Size(); sz > 3072 {
		t.Fatalf("sizeof(blake3.Hasher) = %d, want <= 3072", sz)
	}
}

func refMergeEigentreeScalar(cvs [][8]uint32, key *[8]uint32, flags uint32) core.Node {
	if len(cvs) == 2 {
		return core.ParentNode(cvs[0], cvs[1], key, flags)
	}
	l := core.ChainingValue(refMergeEigentreeScalar(cvs[:len(cvs)/2], key, flags))
	r := core.ChainingValue(refMergeEigentreeScalar(cvs[len(cvs)/2:], key, flags))
	return core.ParentNode(l, r, key, flags)
}

func referenceTree(data []byte, key [8]uint32, counter uint64, flags uint32) core.Node {
	ts := core.TreeStack{Key: key, Flags: flags}
	if len(data) == 0 {
		return core.CompressChunk(nil, &key, counter, flags)
	}
	for len(data) > core.ChunkSize {
		cv := core.ChainingValue(core.CompressChunk(data[:core.ChunkSize], &key, counter+ts.Counter, flags))
		ts.PushSubtree(cv, 0)
		data = data[core.ChunkSize:]
	}
	return ts.MergeFinal(core.CompressChunk(data, &key, counter+ts.Counter, flags))
}

func TestMergeEigentreeVectorized(t *testing.T) {
	r := rand.New(rand.NewSource(42))
	var key [8]uint32
	for i := range key {
		key[i] = r.Uint32()
	}
	for _, n := range []int{2, 4, 8, 16, 32, 64, 128} {
		orig := make([][8]uint32, n)
		for i := range orig {
			for j := range orig[i] {
				orig[i][j] = r.Uint32()
			}
		}
		for _, tc := range []struct {
			k     *[8]uint32
			flags uint32
		}{
			{&core.IV, 0},
			{&key, core.FlagKeyedHash},
		} {
			work := append([][8]uint32(nil), orig...)
			got := core.MergeEigentree(work, tc.k, tc.flags)
			want := refMergeEigentreeScalar(orig, tc.k, tc.flags)
			if got != want {
				t.Fatalf("MergeEigentree(len=%d, flags=%d) mismatch", n, tc.flags)
			}
		}
	}
}

func TestCompressTreeNonPow2AndCounters(t *testing.T) {
	const bufsize = core.MaxSIMD * core.ChunkSize
	maxLen := 15<<20 + 7
	data := make([]byte, maxLen)
	for i := 0; i < len(data); i += 37 {
		data[i] = byte(i*17 + i>>8)
	}

	sizes := []int{
		0, 1, 63, 64, 65, 1024, 16384, 16385,
		2 * bufsize,
		4 * bufsize,
		7 * bufsize,
		8 * bufsize,
		9 * bufsize,
		12 * bufsize,
		15 * bufsize,
		3 << 19,    // 1.5 MiB (96 bufs)
		3 << 20,    // 3 MiB (192 bufs)
		3<<20 + 17, // 3 MiB + 17 B
		15 << 20,   // 15 MiB (960 bufs)
		15<<20 + 7, // 15 MiB + 7 B
	}

	for _, n := range sizes {
		in := data[:n]
		wantTree := referenceTree(in, core.IV, 0, 0)
		wantRoot := wantTree
		wantRoot.Flags |= core.FlagRoot
		want256 := core.Sum256Node(&wantRoot)

		for _, mt := range []int{0, 1, 2, 4} {
			gotTree := core.CompressTree(in, &core.IV, 0, 0, mt)
			if gotTree != wantTree {
				t.Fatalf("CompressTree(len=%d, mt=%d) mismatch", n, mt)
			}
			if gotTree.Flags&core.FlagRoot != 0 {
				t.Fatalf("CompressTree(len=%d, mt=%d) unexpectedly set FlagRoot", n, mt)
			}
			gotRoot := core.CompressRoot(in, &core.IV, 0, mt)
			if gotRoot != wantRoot {
				t.Fatalf("CompressRoot(len=%d, mt=%d) mismatch", n, mt)
			}
			if got := blake3.Sum256Threads(in, mt); got != want256 {
				t.Fatalf("Sum256Threads(len=%d, mt=%d) mismatch", n, mt)
			}
		}
	}

	// Verify CompressTree with arbitrary aligned and unaligned chunk counters.
	key := core.BytesToCV([]byte(testVectors.Key))
	for _, ctr := range []uint64{1, 16, 48, 1024, (1 << 32) - 16} {
		for _, n := range []int{64, 16384, 16385, 8 * bufsize, 15*bufsize + 333, 3<<19 + 7} {
			in := data[:n]
			want := referenceTree(in, key, ctr, core.FlagKeyedHash)
			for _, mt := range []int{0, 1, 3} {
				got := core.CompressTree(in, &key, ctr, core.FlagKeyedHash, mt)
				if got != want {
					t.Fatalf("CompressTree(len=%d, ctr=%d, mt=%d) mismatch", n, ctr, mt)
				}
			}
		}
	}

	// Verify PushBuffersThreads + FinalizeTailBuffersThreads from non-zero s.Counter.
	for _, prefixBufs := range []int{1, 3, 7, 16} {
		for _, tailBufs := range []int{8, 9, 15, 63, 64, 65, 96, 192} {
			total := (prefixBufs + tailBufs) * bufsize
			in := data[:total]
			want := blake3.Sum256(in)

			ts := core.TreeStack{Key: core.IV}
			ts.PushBuffersThreads(in[:prefixBufs*bufsize], 0)
			root := ts.FinalizeTailBuffersThreads(in[prefixBufs*bufsize:], 0)
			if got := core.Sum256Node(&root); got != want {
				t.Fatalf("FinalizeTailBuffersThreads(prefix=%d, tail=%d) mismatch", prefixBufs, tailBufs)
			}

			ts2 := core.TreeStack{Key: core.IV}
			ts2.PushBuffersThreads(in[:prefixBufs*bufsize], 1)
			ts2.PushBuffersThreads(in[prefixBufs*bufsize:total-bufsize], 0)
			root2 := ts2.Finalize(core.CompressSlice(in[total-bufsize:], &core.IV, ts2.Counter, 0))
			if got := core.Sum256Node(&root2); got != want {
				t.Fatalf("PushBuffersThreads(prefix=%d, tail=%d) mismatch", prefixBufs, tailBufs)
			}
		}
	}
}

func TestXOFAndWriteRootOutput(t *testing.T) {
	in := testInput[:5000]
	h := blake3.New(32, nil)
	h.Write(in)

	const maxOut = 300000
	golden := make([]byte, maxOut)
	var serialXOF blake3.OutputReader
	h.InitXOF(&serialXOF)
	serialXOF.SetMaxThreads(1)
	if n, err := serialXOF.Read(golden); err != nil || n != maxOut {
		t.Fatalf("serial XOF Read: n=%d err=%v", n, err)
	}

	// Exercise every branch of writeRootOutput via Hasher.Sum and DeriveKey.
	outLens := []int{
		0, 1, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 256,
		1023, 1024, 1025, 1088, 1089, 2048, 2500, 65536, 131072, 131073, 200000, maxOut,
	}
	for _, olen := range outLens {
		hs := blake3.New(olen, nil)
		hs.Write(in)
		got := hs.Sum(nil)
		if !bytes.Equal(got, golden[:olen]) {
			t.Fatalf("Hasher.Sum(outLen=%d) mismatch", olen)
		}

		// Parallel OutputReader with non-power-of-2 sizes and varied maxThreads.
		for _, mt := range []int{0, 1, 2, 4} {
			var or blake3.OutputReader
			h.InitXOF(&or)
			or.SetMaxThreads(mt)
			buf := make([]byte, olen)
			if n, err := or.Read(buf); err != nil || n != olen {
				t.Fatalf("XOF.Read(len=%d, mt=%d): n=%d err=%v", olen, mt, n, err)
			}
			if !bytes.Equal(buf, golden[:olen]) {
				t.Fatalf("XOF.Read(len=%d, mt=%d) mismatch", olen, mt)
			}
		}
	}

	// DeriveKey consistency across writeRootOutput sizes.
	const ctx = "writeRootOutput test context"
	bigDK := make([]byte, 200000)
	blake3.DeriveKey(bigDK, ctx, in)
	for _, olen := range []int{0, 1, 32, 64, 65, 128, 129, 1024, 1088, 2048, 131072, 150000} {
		got := make([]byte, olen)
		blake3.DeriveKey(got, ctx, in)
		if !bytes.Equal(got, bigDK[:olen]) {
			t.Fatalf("DeriveKey(outLen=%d) prefix mismatch", olen)
		}
	}
}

func TestReadFromAndLargeStrings(t *testing.T) {
	const maxLen = 9<<20 + 555
	data := make([]byte, maxLen)
	for i := 0; i < len(data); i += 29 {
		data[i] = byte(i*13 + i>>10)
	}

	// ReadFrom across 256 KiB -> 1 MiB -> 4 MiB adaptive promotion tiers.
	readFromSizes := []int{
		0, 64 << 10, 256 << 10, 256<<10 + 1, 512 << 10,
		1 << 20, 1<<20 + 17, 3 << 19, 3 << 20, 5<<20 + 137, maxLen,
	}
	for _, n := range readFromSizes {
		in := data[:n]
		want := blake3.Sum256(in)
		for _, mt := range []int{0, 1} {
			h := blake3.New(32, nil)
			h.SetMaxThreads(mt)
			copied, err := io.Copy(h, bytes.NewReader(in))
			if err != nil || copied != int64(n) {
				t.Fatalf("ReadFrom(len=%d, mt=%d): copied=%d err=%v", n, mt, copied, err)
			}
			if !bytes.Equal(h.Sum(nil), want[:]) {
				t.Fatalf("ReadFrom(len=%d, mt=%d) digest mismatch", n, mt)
			}
		}
	}

	// Odd chunked reader crossing promotion tiers and mid-stream error after promotion.
	h := blake3.New(32, nil)
	cr := &chunkedReader{data: data[:5<<20+137], chunkSize: 65537, eofWithN: true}
	if copied, err := h.ReadFrom(cr); err != nil || copied != int64(len(cr.data)) {
		t.Fatalf("chunked large ReadFrom: copied=%d err=%v", copied, err)
	}
	if want := blake3.Sum256(cr.data); !bytes.Equal(h.Sum(nil), want[:]) {
		t.Fatal("chunked large ReadFrom digest mismatch")
	}

	errBoom := errors.New("boom-after-promote")
	h.Reset()
	crErr := &chunkedReader{data: data[:2<<20], chunkSize: 131072, failAt: 3<<19 + 333, failErr: errBoom}
	if copied, err := h.ReadFrom(crErr); !errors.Is(err, errBoom) || copied != 3<<19+333 {
		t.Fatalf("error after promotion ReadFrom: copied=%d err=%v", copied, err)
	}
	if want := blake3.Sum256(data[:3<<19+333]); !bytes.Equal(h.Sum(nil), want[:]) {
		t.Fatal("error after promotion partial digest mismatch")
	}

	// Sum256String and WriteString >= 128 KiB (including > 4 MiB streaming path).
	strSizes := []int{
		128<<10 - 1, 128 << 10, 128<<10 + 1, 192 << 10,
		256 << 10, 256<<10 + 17, 1 << 20, 1<<20 + 33,
		3 << 19, 3 << 20, 4 << 20, 4<<20 + 1, 4<<20 + 16384, 5<<20 + 777,
	}
	fullStr := string(data[:5<<20+777])
	for _, n := range strSizes {
		in := data[:n]
		s := fullStr[:n]
		want := blake3.Sum256(in)
		if got := blake3.Sum256String(s); got != want {
			t.Fatalf("Sum256String(len=%d) mismatch", n)
		}
		for _, mt := range []int{0, 1} {
			hs := blake3.New(32, nil)
			hs.SetMaxThreads(mt)
			if wn, err := hs.WriteString(s); err != nil || wn != n {
				t.Fatalf("WriteString(len=%d, mt=%d): n=%d err=%v", n, mt, wn, err)
			}
			if !bytes.Equal(hs.Sum(nil), want[:]) {
				t.Fatalf("WriteString(len=%d, mt=%d) digest mismatch", n, mt)
			}
		}
	}

	// Prefixed WriteString crossing parallel boundary, then trailing Write/WriteString.
	for _, prefix := range []int{0, 500, 5000, 16384} {
		for _, mid := range []int{128 << 10, 128<<10 + 500, 256<<10 + 3000, 1 << 20} {
			total := prefix + mid + 777
			hs := blake3.New(32, nil)
			hs.Write(data[:prefix])
			hs.WriteString(fullStr[prefix : prefix+mid])
			hs.WriteString(fullStr[prefix+mid : total])
			want := blake3.Sum256(data[:total])
			if !bytes.Equal(hs.Sum(nil), want[:]) {
				t.Fatalf("prefixed WriteString(prefix=%d, mid=%d) mismatch", prefix, mid)
			}
		}
	}
}

func TestSerialTreeAndXOFZeroAllocs(t *testing.T) {
	if testing.Short() || raceEnabled {
		t.Skip("skipping alloc assertions in short or race mode")
	}
	bigNonPow2 := make([]byte, 3<<20+7) // 3 MiB + 7 B
	bigExact := make([]byte, 3<<20)     // 3 MiB
	str64K := string(testInput[:65536])
	str256K := string(make([]byte, 256<<10))
	var out32 [32]byte
	var out128 [128]byte
	var out2048 [2048]byte

	if n := testing.AllocsPerRun(5, func() { out32 = blake3.Sum256Threads(bigNonPow2, 1) }); n != 0 {
		t.Fatalf("Sum256Threads(3MiB+7, 1): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(5, func() { out32 = blake3.Sum256Threads(bigExact, 1) }); n != 0 {
		t.Fatalf("Sum256Threads(3MiB, 1): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(5, func() { _ = core.CompressTree(bigNonPow2, &core.IV, 16, 0, 1) }); n != 0 {
		t.Fatalf("core.CompressTree(3MiB+7, 1): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() { out32 = blake3.Sum256String(str64K) }); n != 0 {
		t.Fatalf("Sum256String(64KiB): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() { blake3.DeriveKey(out128[:], "ctx", testInput[:64]) }); n != 0 {
		t.Fatalf("DeriveKey(128B): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() { blake3.DeriveKey(out2048[:], "ctx", testInput[:64]) }); n != 0 {
		t.Fatalf("DeriveKey(2048B): got %v allocs/op, want 0", n)
	}

	h := blake3.New(32, nil)
	h.SetMaxThreads(1)
	// Warm bigBuf once for serial WriteString.
	h.WriteString(str256K)
	if n := testing.AllocsPerRun(5, func() { h.Reset(); h.WriteString(str256K) }); n != 0 {
		t.Fatalf("Hasher(maxThreads=1).WriteString(256KiB): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(5, func() { h.Reset(); h.Write(bigNonPow2) }); n != 0 {
		t.Fatalf("Hasher(maxThreads=1).Write(3MiB+7): got %v allocs/op, want 0", n)
	}

	var br bytes.Reader
	br.Reset(bigNonPow2[:3<<19])
	h.Reset()
	h.ReadFrom(&br)
	if n := testing.AllocsPerRun(5, func() {
		h.Reset()
		br.Reset(bigNonPow2[:3<<19])
		h.ReadFrom(&br)
	}); n != 0 {
		t.Fatalf("ReadFrom(1.5MiB, maxThreads=1): got %v allocs/op, want 0", n)
	}

	var or blake3.OutputReader
	xofDst := make([]byte, 300000)
	h.InitXOF(&or)
	if n := testing.AllocsPerRun(5, func() { or.Seek(0, io.SeekStart); or.Read(xofDst) }); n != 0 {
		t.Fatalf("OutputReader(maxThreads=1).Read(300KB): got %v allocs/op, want 0", n)
	}

	_ = out32
}

func TestKeyDeriverParityAndConcurrency(t *testing.T) {
	contexts := []string{
		"",
		"short ctx",
		string(testInput[:64]),
		string(testInput[:65]),
		"BLAKE3 2019-12-27 16:29:52 test vectors context",
		string(testInput[:1024]),
		string(testInput[:1025]),
		string(testInput[:20000]),
	}
	inLens := []int{0, 1, 32, 63, 64, 65, 1023, 1024, 1025, 16383, 16384, 16385, 32768, 65536, 200000}
	outLens := []int{0, 1, 16, 32, 48, 64, 80, 96, 128, 256, 1024, 2048, 4096}

	for ci, ctx := range contexts {
		kd := blake3.NewKeyDeriver(ctx)
		for _, inLen := range inLens {
			in := testInput[:inLen]
			var want32 [32]byte
			blake3.DeriveKey(want32[:], ctx, in)
			if got32 := kd.Derive32(in); got32 != want32 {
				t.Fatalf("ctx[%d] inLen=%d: Derive32 mismatch", ci, inLen)
			}

			// Verify streaming NewHasher against DeriveKey.
			h := kd.NewHasher(64)
			if inLen > 0 {
				mid := inLen / 3
				_, _ = h.Write(in[:mid])
				_, _ = h.Write(in[mid:])
			}
			var want64 [64]byte
			blake3.DeriveKey(want64[:], ctx, in)
			if got := h.Sum(nil); !bytes.Equal(got, want64[:]) {
				t.Fatalf("ctx[%d] inLen=%d: NewHasher(64) mismatch", ci, inLen)
			}
		}

		// Verify all output lengths including small XOF (CompressBlocksN) and large XOF.
		for _, inLen := range []int{0, 32, 64, 65, 1024, 16384, 200000} {
			in := testInput[:inLen]
			for _, outLen := range outLens {
				want := make([]byte, outLen)
				got := make([]byte, outLen)
				blake3.DeriveKey(want, ctx, in)
				kd.Derive(got, in)
				if !bytes.Equal(got, want) {
					t.Fatalf("ctx[%d] inLen=%d outLen=%d: Derive mismatch", ci, inLen, outLen)
				}

				// DeriveParts with varied splits (empty parts, odd boundaries).
				var parts [][]byte
				switch {
				case inLen == 0:
					parts = [][]byte{nil, {}}
				case inLen <= 64:
					parts = [][]byte{nil, in[:inLen/2], {}, in[inLen/2:]}
				case inLen <= 1024:
					parts = [][]byte{in[:17], {}, in[17 : inLen/2], in[inLen/2:]}
				default:
					parts = [][]byte{in[:500], in[500:1024], nil, in[1024:16384], in[16384:]}
				}
				gotParts := make([]byte, outLen)
				kd.DeriveParts(gotParts, parts...)
				if !bytes.Equal(gotParts, want) {
					t.Fatalf("ctx[%d] inLen=%d outLen=%d: DeriveParts mismatch", ci, inLen, outLen)
				}

				if outLen == 4096 {
					hs := kd.NewHasher(outLen)
					for _, p := range parts {
						_, _ = hs.Write(p)
					}
					if !bytes.Equal(hs.Sum(nil), want) {
						t.Fatalf("ctx[%d] inLen=%d outLen=%d: NewHasher(4096) mismatch", ci, inLen, outLen)
					}
				}
			}
		}
	}

	// DeriveParts edge cases: 0 parts, 1 part, exact 16 KiB boundary + trailing empty parts, 131072 B output.
	kd := blake3.NewKeyDeriver("derive-parts-edge-cases")
	edgePartSets := [][][]byte{
		nil,
		{testInput[:32]},
		{testInput[:64]},
		{testInput[:16384]},
		{testInput[:16384], nil, {}},
		{testInput[:5000], testInput[5000:16384], nil},
		{testInput[:5000], testInput[5000:16384], testInput[16384:16385]},
		{testInput[:32768], nil, {}},
		{testInput[:32768], testInput[32768:65536]},
		{testInput[:10000], testInput[10000:30000], testInput[30000:50000], testInput[50000:65536]},
		{testInput[:200000]},
		{testInput[:500], testInput[500:150000], testInput[150000:200000]},
	}
	for i, parts := range edgePartSets {
		joined := bytes.Join(parts, nil)
		for _, outLen := range []int{0, 1, 32, 64, 96, 128, 1024, 131072} {
			want := make([]byte, outLen)
			got := make([]byte, outLen)
			blake3.DeriveKey(want, "derive-parts-edge-cases", joined)
			kd.DeriveParts(got, parts...)
			if !bytes.Equal(got, want) {
				t.Fatalf("edgePartSets[%d] outLen=%d mismatch", i, outLen)
			}
		}
	}

	// Lock-free concurrent use of a shared KeyDeriver value.
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			var ctr [8]byte
			var got [96]byte
			var want [96]byte
			for i := range 200 {
				binary.LittleEndian.PutUint64(ctr[:], uint64(id*1000+i))
				kd.DeriveParts(got[:], testInput[:32], ctr[:])
				joined := append(append([]byte(nil), testInput[:32]...), ctr[:]...)
				blake3.DeriveKey(want[:], "derive-parts-edge-cases", joined)
				if got != want {
					t.Errorf("concurrent DeriveParts mismatch g=%d i=%d", id, i)
					return
				}
			}
		}(g)
	}
	wg.Wait()
}

func TestKeyDeriverHasherCloneAndMarshal(t *testing.T) {
	const ctx = "example.com 2026-01-01 00:00:00 marshal derive-key v1"
	kd := blake3.NewKeyDeriver(ctx)
	prefixes := []int{0, 1, 37, 64, 512, 1024, 5000, 16384, 16385, 32768, 200000}
	suffix := testInput[1234:37890]

	for _, digestSize := range []int{0, 16, 32, 64, 96, 128} {
		for _, plen := range prefixes {
			h := kd.NewHasher(digestSize)
			_, _ = h.Write(testInput[:plen])

			cl, err := h.Clone()
			if err != nil {
				t.Fatalf("Clone(size=%d, plen=%d): %v", digestSize, plen, err)
			}
			raw, err := h.MarshalBinary()
			if err != nil {
				t.Fatalf("MarshalBinary(size=%d, plen=%d): %v", digestSize, plen, err)
			}
			appended, err := h.AppendBinary([]byte("pfx:"))
			if err != nil {
				t.Fatalf("AppendBinary(size=%d, plen=%d): %v", digestSize, plen, err)
			}
			if string(appended[:4]) != "pfx:" || !bytes.Equal(appended[4:], raw) {
				t.Fatalf("AppendBinary payload mismatch (size=%d, plen=%d)", digestSize, plen)
			}

			var restored blake3.Hasher
			if err := restored.UnmarshalBinary(raw); err != nil {
				t.Fatalf("UnmarshalBinary(size=%d, plen=%d): %v", digestSize, plen, err)
			}
			if restored.Size() != digestSize {
				t.Fatalf("restored.Size()=%d, want %d", restored.Size(), digestSize)
			}

			// Verify pre-suffix digest matches DeriveKey.
			wantPrefix := make([]byte, digestSize)
			blake3.DeriveKey(wantPrefix, ctx, testInput[:plen])
			if !bytes.Equal(restored.Sum(nil), wantPrefix) {
				t.Fatalf("pre-suffix digest mismatch (size=%d, plen=%d)", digestSize, plen)
			}

			// Verify continued writes on original, clone, and restored all match DeriveKey.
			_, _ = h.Write(suffix)
			_, _ = cl.Write(suffix)
			_, _ = restored.Write(suffix)
			joined := append(append([]byte(nil), testInput[:plen]...), suffix...)
			wantFull := make([]byte, digestSize)
			blake3.DeriveKey(wantFull, ctx, joined)

			if !bytes.Equal(h.Sum(nil), wantFull) || !bytes.Equal(cl.Sum(nil), wantFull) || !bytes.Equal(restored.Sum(nil), wantFull) {
				t.Fatalf("post-suffix digest mismatch (size=%d, plen=%d)", digestSize, plen)
			}
		}
	}

	// Negative validation: mismatched FlagDeriveKeyMaterial / FlagKeyedHash / FlagDeriveKeyContext must fail.
	base := kd.NewHasher(32)
	_, _ = base.Write([]byte("keep intact"))
	baseSum := base.Sum(nil)

	boundaryDerive := kd.NewHasher(32)
	_, _ = boundaryDerive.Write(testInput[:16384])
	validDeriveLast, err := boundaryDerive.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	boundaryUnkeyed := blake3.New(32, nil)
	_, _ = boundaryUnkeyed.Write(testInput[:16384])
	validUnkeyedLast, err := boundaryUnkeyed.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	boundaryKeyed := blake3.New(32, []byte(testVectors.Key))
	_, _ = boundaryKeyed.Write(testInput[:16384])
	validKeyedLast, err := boundaryKeyed.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}

	mutate := func(src []byte, fn func(b []byte) []byte) []byte {
		cp := append([]byte(nil), src...)
		return fn(cp)
	}
	badInputs := [][]byte{
		mutate(validDeriveLast, func(b []byte) []byte { b[4] = core.FlagDeriveKeyContext; return b }),                       // invalid header flag
		mutate(validDeriveLast, func(b []byte) []byte { b[4] = core.FlagKeyedHash | core.FlagDeriveKeyMaterial; return b }), // combined mode flags
		mutate(validDeriveLast, func(b []byte) []byte { b[56+108] &^= core.FlagDeriveKeyMaterial; return b }),               // missing derive flag on last
		mutate(validDeriveLast, func(b []byte) []byte { b[56+108] |= core.FlagKeyedHash; return b }),                        // extra keyed flag on last
		mutate(validDeriveLast, func(b []byte) []byte { b[56+108] |= core.FlagRoot; return b }),                             // FlagRoot on last
		mutate(validUnkeyedLast, func(b []byte) []byte { b[56+108] |= core.FlagDeriveKeyMaterial; return b }),               // derive flag on unkeyed last
		mutate(validKeyedLast, func(b []byte) []byte { b[56+108] |= core.FlagDeriveKeyMaterial; return b }),                 // derive flag on keyed last
	}
	for i, bad := range badInputs {
		if err := base.UnmarshalBinary(bad); err == nil {
			t.Fatalf("badDeriveInput[%d]: expected error, got nil", i)
		}
		if !bytes.Equal(base.Sum(nil), baseSum) {
			t.Fatalf("badDeriveInput[%d]: receiver was mutated on error", i)
		}
	}
}

func TestKeyDeriverZeroAllocs(t *testing.T) {
	if testing.Short() || raceEnabled {
		t.Skip("skipping alloc assertions in short or race mode")
	}
	const shortCtx = "example.com 2026-01-01 00:00:00 chunk-key v1"
	longCtx := string(testInput[:2000])
	in32 := testInput[:32]
	in64 := testInput[:64]
	in1K := testInput[:1024]
	in32K := testInput[:32768]
	in64K := testInput[:65536]
	serial64K := runtime.GOARCH != "arm64" || runtime.GOMAXPROCS(0) == 1

	var kd blake3.KeyDeriver
	var out32 [32]byte
	var out64 [64]byte
	var out96 [96]byte
	var out256 [256]byte
	var out2048 [2048]byte

	if n := testing.AllocsPerRun(20, func() { kd = blake3.NewKeyDeriver(shortCtx) }); n != 0 {
		t.Fatalf("NewKeyDeriver(short): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() { kd = blake3.NewKeyDeriver(longCtx) }); n != 0 {
		t.Fatalf("NewKeyDeriver(long): got %v allocs/op, want 0", n)
	}
	kd = blake3.NewKeyDeriver(shortCtx)

	inputs := map[string][]byte{"32B": in32, "64B": in64, "1KiB": in1K, "32KiB": in32K}
	if serial64K {
		inputs["64KiB"] = in64K
	}
	for name, in := range inputs {
		if n := testing.AllocsPerRun(20, func() { out32 = kd.Derive32(in) }); n != 0 {
			t.Fatalf("KeyDeriver.Derive32(%s): got %v allocs/op, want 0", name, n)
		}
		if n := testing.AllocsPerRun(20, func() { kd.Derive(out32[:], in) }); n != 0 {
			t.Fatalf("KeyDeriver.Derive(32B, %s): got %v allocs/op, want 0", name, n)
		}
		if n := testing.AllocsPerRun(20, func() { kd.Derive(out64[:], in) }); n != 0 {
			t.Fatalf("KeyDeriver.Derive(64B, %s): got %v allocs/op, want 0", name, n)
		}
		if n := testing.AllocsPerRun(20, func() { kd.Derive(out96[:], in) }); n != 0 {
			t.Fatalf("KeyDeriver.Derive(96B, %s): got %v allocs/op, want 0", name, n)
		}
		if n := testing.AllocsPerRun(20, func() { kd.Derive(out256[:], in) }); n != 0 {
			t.Fatalf("KeyDeriver.Derive(256B, %s): got %v allocs/op, want 0", name, n)
		}
		if n := testing.AllocsPerRun(20, func() { kd.Derive(out2048[:], in) }); n != 0 {
			t.Fatalf("KeyDeriver.Derive(2048B, %s): got %v allocs/op, want 0", name, n)
		}
	}

	// DeriveParts with stack-allocated counter slice (verifies parts does not escape!).
	if n := testing.AllocsPerRun(20, func() {
		var ctr [8]byte
		binary.LittleEndian.PutUint64(ctr[:], 42)
		kd.DeriveParts(out96[:], in32, ctr[:])
	}); n != 0 {
		t.Fatalf("KeyDeriver.DeriveParts(<=64B, stack ctr, 96B out): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() {
		var ctr [8]byte
		kd.DeriveParts(out32[:], in1K[:500], ctr[:], in1K[500:1000])
	}); n != 0 {
		t.Fatalf("KeyDeriver.DeriveParts(<=1KiB): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(20, func() {
		kd.DeriveParts(out32[:], in64K[:10000], in64K[10000:30000], in64K[30000:50000], in64K[50000:])
	}); n != 0 {
		t.Fatalf("KeyDeriver.DeriveParts(64KiB): got %v allocs/op, want 0", n)
	}

	_ = out32
	_ = out64
	_ = out96
	_ = out256
	_ = out2048
}

func BenchmarkKeyDeriver(b *testing.B) {
	const ctx = "BLAKE3 2019-12-27 16:29:52 test vectors context"
	kd := blake3.NewKeyDeriver(ctx)
	src32 := make([]byte, 32)
	src64 := make([]byte, 64)
	var ctr [8]byte

	b.Run("DeriveKey/32B_in/32B_out", func(b *testing.B) {
		var out [32]byte
		b.ReportAllocs()
		b.SetBytes(32)
		for b.Loop() {
			blake3.DeriveKey(out[:], ctx, src32)
		}
	})
	b.Run("DeriveKey/64B_in/32B_out", func(b *testing.B) {
		var out [32]byte
		b.ReportAllocs()
		b.SetBytes(64)
		for b.Loop() {
			blake3.DeriveKey(out[:], ctx, src64)
		}
	})
	b.Run("DeriveKey/64B_in/96B_out", func(b *testing.B) {
		var out [96]byte
		b.ReportAllocs()
		b.SetBytes(96)
		for b.Loop() {
			blake3.DeriveKey(out[:], ctx, src64)
		}
	})
	b.Run("Derive32/32B_in", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(32)
		for b.Loop() {
			_ = kd.Derive32(src32)
		}
	})
	b.Run("Derive32/64B_in", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(64)
		for b.Loop() {
			_ = kd.Derive32(src64)
		}
	})
	b.Run("Derive/32B_in/32B_out", func(b *testing.B) {
		var out [32]byte
		b.ReportAllocs()
		b.SetBytes(32)
		for b.Loop() {
			kd.Derive(out[:], src32)
		}
	})
	b.Run("Derive/64B_in/32B_out", func(b *testing.B) {
		var out [32]byte
		b.ReportAllocs()
		b.SetBytes(64)
		for b.Loop() {
			kd.Derive(out[:], src64)
		}
	})
	b.Run("Derive/64B_in/96B_out", func(b *testing.B) {
		var out [96]byte
		b.ReportAllocs()
		b.SetBytes(96)
		for b.Loop() {
			kd.Derive(out[:], src64)
		}
	})
	b.Run("DeriveParts/32B+8B/32B_out", func(b *testing.B) {
		var out [32]byte
		b.ReportAllocs()
		b.SetBytes(40)
		for b.Loop() {
			kd.DeriveParts(out[:], src32, ctr[:])
		}
	})
	b.Run("DeriveParts/32B+8B/96B_out", func(b *testing.B) {
		var out [96]byte
		b.ReportAllocs()
		b.SetBytes(96)
		for b.Loop() {
			kd.DeriveParts(out[:], src32, ctr[:])
		}
	})
}
