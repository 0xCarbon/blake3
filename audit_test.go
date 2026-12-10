// SPDX-License-Identifier: Apache-2.0 OR MIT

package blake3_test

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"math/bits"
	"runtime"
	"slices"
	"sync"
	"testing"

	"github.com/0xCarbon/blake3"
	"github.com/0xCarbon/blake3/core"
)

// -----------------------------------------------------------------------------
// Independent spec-literal BLAKE3 reference implementation
//
// Transcribed directly from the BLAKE3 specification (Section 2 & Appendix A)
// with zero code shared with github.com/0xCarbon/blake3 or blake3/core.
// -----------------------------------------------------------------------------

const (
	specBlockLen  = 64
	specChunkLen  = 1024
	specFlagStart = 1 << 0
	specFlagEnd   = 1 << 1
	specFlagPar   = 1 << 2
	specFlagRoot  = 1 << 3
	specFlagKeyed = 1 << 4
	specFlagDKCtx = 1 << 5
	specFlagDKMat = 1 << 6
)

var (
	specIV = [8]uint32{
		0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
		0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
	}
	specMsgPerm = [16]int{2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8}
)

func specG(state *[16]uint32, a, b, c, d int, mx, my uint32) {
	state[a] = state[a] + state[b] + mx
	state[d] = bits.RotateLeft32(state[d]^state[a], -16)
	state[c] += state[d]
	state[b] = bits.RotateLeft32(state[b]^state[c], -12)
	state[a] = state[a] + state[b] + my
	state[d] = bits.RotateLeft32(state[d]^state[a], -8)
	state[c] += state[d]
	state[b] = bits.RotateLeft32(state[b]^state[c], -7)
}

func specRound(state *[16]uint32, m *[16]uint32) {
	specG(state, 0, 4, 8, 12, m[0], m[1])
	specG(state, 1, 5, 9, 13, m[2], m[3])
	specG(state, 2, 6, 10, 14, m[4], m[5])
	specG(state, 3, 7, 11, 15, m[6], m[7])
	specG(state, 0, 5, 10, 15, m[8], m[9])
	specG(state, 1, 6, 11, 12, m[10], m[11])
	specG(state, 2, 7, 8, 13, m[12], m[13])
	specG(state, 3, 4, 9, 14, m[14], m[15])
}

func specPermute(m *[16]uint32) {
	var permuted [16]uint32
	for i := range 16 {
		permuted[i] = m[specMsgPerm[i]]
	}
	*m = permuted
}

func specCompress(cv [8]uint32, blockWords [16]uint32, counter uint64, blockLen, flags uint32) [16]uint32 {
	state := [16]uint32{
		cv[0], cv[1], cv[2], cv[3],
		cv[4], cv[5], cv[6], cv[7],
		specIV[0], specIV[1], specIV[2], specIV[3],
		uint32(counter), uint32(counter >> 32), blockLen, flags,
	}
	m := blockWords
	specRound(&state, &m)
	specPermute(&m)
	specRound(&state, &m)
	specPermute(&m)
	specRound(&state, &m)
	specPermute(&m)
	specRound(&state, &m)
	specPermute(&m)
	specRound(&state, &m)
	specPermute(&m)
	specRound(&state, &m)
	specPermute(&m)
	specRound(&state, &m)
	for i := range 8 {
		state[i] ^= state[i+8]
		state[i+8] ^= cv[i]
	}
	return state
}

type specOutput struct {
	inputCV    [8]uint32
	blockWords [16]uint32
	counter    uint64
	blockLen   uint32
	flags      uint32
}

func (o specOutput) chainingValue() [8]uint32 {
	out := specCompress(o.inputCV, o.blockWords, o.counter, o.blockLen, o.flags)
	return [8]uint32(out[:8])
}

func (o specOutput) rootOutputBlock(outputBlockCounter uint64) [64]byte {
	words := specCompress(o.inputCV, o.blockWords, outputBlockCounter, o.blockLen, o.flags|specFlagRoot)
	var b [64]byte
	for i, w := range words {
		binary.LittleEndian.PutUint32(b[i*4:], w)
	}
	return b
}

func (o specOutput) rootOutputBytes(outLen int) []byte {
	dst := make([]byte, outLen)
	var ctr uint64
	for off := 0; off < outLen; off += 64 {
		blk := o.rootOutputBlock(ctr)
		copy(dst[off:], blk[:])
		ctr++
	}
	return dst
}

func specBytesToWords16(src []byte) (words [16]uint32) {
	var padded [64]byte
	copy(padded[:], src)
	for i := range 16 {
		words[i] = binary.LittleEndian.Uint32(padded[i*4:])
	}
	return words
}

func specBytesToWords8(src []byte) (words [8]uint32) {
	for i := range 8 {
		words[i] = binary.LittleEndian.Uint32(src[i*4:])
	}
	return words
}

func specChunkOutput(key [8]uint32, chunk []byte, chunkCounter uint64, flags uint32) specOutput {
	cv := key
	blocksCompressed := 0
	for len(chunk) > specBlockLen {
		var startFlag uint32
		if blocksCompressed == 0 {
			startFlag = specFlagStart
		}
		out := specCompress(cv, specBytesToWords16(chunk[:specBlockLen]), chunkCounter, specBlockLen, flags|startFlag)
		cv = [8]uint32(out[:8])
		chunk = chunk[specBlockLen:]
		blocksCompressed++
	}
	var startFlag uint32
	if blocksCompressed == 0 {
		startFlag = specFlagStart
	}
	return specOutput{
		inputCV:    cv,
		blockWords: specBytesToWords16(chunk),
		counter:    chunkCounter,
		blockLen:   uint32(len(chunk)),
		flags:      flags | startFlag | specFlagEnd,
	}
}

func specParentOutput(left, right, key [8]uint32, flags uint32) specOutput {
	var blockWords [16]uint32
	copy(blockWords[:8], left[:])
	copy(blockWords[8:], right[:])
	return specOutput{
		inputCV:    key,
		blockWords: blockWords,
		counter:    0,
		blockLen:   specBlockLen,
		flags:      flags | specFlagPar,
	}
}

func specRootOutput(key [8]uint32, data []byte, flags uint32) specOutput {
	var cvStack [][8]uint32
	var chunkCounter uint64
	for len(data) > specChunkLen {
		cv := specChunkOutput(key, data[:specChunkLen], chunkCounter, flags).chainingValue()
		chunkCounter++
		totalChunks := chunkCounter
		for totalChunks&1 == 0 {
			left := cvStack[len(cvStack)-1]
			cvStack = cvStack[:len(cvStack)-1]
			cv = specParentOutput(left, cv, key, flags).chainingValue()
			totalChunks >>= 1
		}
		cvStack = append(cvStack, cv)
		data = data[specChunkLen:]
	}
	out := specChunkOutput(key, data, chunkCounter, flags)
	for _, c := range slices.Backward(cvStack) {
		out = specParentOutput(c, out.chainingValue(), key, flags)
	}
	return out
}

func specHash(input []byte, outLen int) []byte {
	return specRootOutput(specIV, input, 0).rootOutputBytes(outLen)
}

func specKeyedHash(key *[32]byte, input []byte, outLen int) []byte {
	return specRootOutput(specBytesToWords8(key[:]), input, specFlagKeyed).rootOutputBytes(outLen)
}

func specDeriveKey(ctx string, input []byte, outLen int) []byte {
	ctxCV := specRootOutput(specIV, []byte(ctx), specFlagDKCtx).rootOutputBytes(32)
	return specRootOutput(specBytesToWords8(ctxCV), input, specFlagDKMat).rootOutputBytes(outLen)
}

func specXOFSlice(out specOutput, offset uint64, length int) []byte {
	res := make([]byte, length)
	pos := 0
	for pos < length {
		cur := offset + uint64(pos)
		blk := out.rootOutputBlock(cur / 64)
		inBlk := int(cur % 64)
		n := copy(res[pos:], blk[inBlk:])
		pos += n
	}
	return res
}

// -----------------------------------------------------------------------------
// 1. Spec-literal parity across all public APIs and boundary sizes
// -----------------------------------------------------------------------------

func TestAuditSpecParityAllAPIs(t *testing.T) {
	boundarySizes := []int{
		0, 1, 63, 64, 65, 1023, 1024, 1025, 2048, 4096,
		16383, 16384, 16385, 32768, 65536,
		131071, 131072, 131073, 262144, 300000,
	}
	var key [32]byte
	copy(key[:], officialVectorKey)
	const ctx = "audit 2026-12-10 spec-literal parity context"
	kd := blake3.NewKeyDeriver(ctx)

	for _, n := range boundarySizes {
		in := testInput[:n]
		inStr := string(in)

		wantHash := specHash(in, 96)
		wantKeyed := specKeyedHash(&key, in, 96)
		wantDerive := specDeriveKey(ctx, in, 96)

		// Unkeyed one-shot APIs.
		if got := blake3.Sum256(in); !bytes.Equal(got[:], wantHash[:32]) {
			t.Fatalf("Sum256(len=%d) mismatch", n)
		}
		var gotInto [32]byte
		blake3.Sum256Into(&gotInto, in)
		if !bytes.Equal(gotInto[:], wantHash[:32]) {
			t.Fatalf("Sum256Into(len=%d) mismatch", n)
		}
		if got := blake3.Sum256String(inStr); !bytes.Equal(got[:], wantHash[:32]) {
			t.Fatalf("Sum256String(len=%d) mismatch", n)
		}
		if got := blake3.Sum512(in); !bytes.Equal(got[:], wantHash[:64]) {
			t.Fatalf("Sum512(len=%d) mismatch", n)
		}
		for _, mt := range []int{-1, 0, 1, 2, 4} {
			if got := blake3.Sum256Threads(in, mt); !bytes.Equal(got[:], wantHash[:32]) {
				t.Fatalf("Sum256Threads(len=%d, mt=%d) mismatch", n, mt)
			}
			if got := blake3.Sum512Threads(in, mt); !bytes.Equal(got[:], wantHash[:64]) {
				t.Fatalf("Sum512Threads(len=%d, mt=%d) mismatch", n, mt)
			}
		}

		// Keyed one-shot APIs.
		if got := blake3.KeyedSum256(&key, in); !bytes.Equal(got[:], wantKeyed[:32]) {
			t.Fatalf("KeyedSum256(len=%d) mismatch", n)
		}
		if got := blake3.KeyedSum512(&key, in); !bytes.Equal(got[:], wantKeyed[:64]) {
			t.Fatalf("KeyedSum512(len=%d) mismatch", n)
		}

		// DeriveKey & KeyDeriver APIs.
		gotDK := make([]byte, 96)
		blake3.DeriveKey(gotDK, ctx, in)
		if !bytes.Equal(gotDK, wantDerive) {
			t.Fatalf("DeriveKey(len=%d) mismatch", n)
		}
		gotKD := make([]byte, 96)
		kd.Derive(gotKD, in)
		if !bytes.Equal(gotKD, wantDerive) {
			t.Fatalf("KeyDeriver.Derive(len=%d) mismatch", n)
		}
		if got32 := kd.Derive32(in); !bytes.Equal(got32[:], wantDerive[:32]) {
			t.Fatalf("KeyDeriver.Derive32(len=%d) mismatch", n)
		}
		gotParts := make([]byte, 96)
		p1 := n / 5
		p2 := (2 * n) / 5
		kd.DeriveParts(gotParts, in[:p1], nil, in[p1:p2], []byte{}, in[p2:])
		if !bytes.Equal(gotParts, wantDerive) {
			t.Fatalf("KeyDeriver.DeriveParts(len=%d) mismatch", n)
		}

		// Streaming Hasher in all 3 modes (96-byte XOF Sum).
		h := blake3.New(96, nil)
		_, _ = h.Write(in)
		if !bytes.Equal(h.Sum(nil), wantHash) {
			t.Fatalf("Hasher(unkeyed, len=%d) mismatch", n)
		}
		kh := blake3.New(96, key[:])
		_, _ = kh.Write(in)
		if !bytes.Equal(kh.Sum(nil), wantKeyed) {
			t.Fatalf("Hasher(keyed, len=%d) mismatch", n)
		}
		dh := kd.NewHasher(96)
		_, _ = dh.Write(in)
		if !bytes.Equal(dh.Sum(nil), wantDerive) {
			t.Fatalf("KeyDeriver.NewHasher(len=%d) mismatch", n)
		}
	}
}

// -----------------------------------------------------------------------------
// 2. Hasher, io.ReaderFrom, hash.Hash, hash.Cloner contract audit
// -----------------------------------------------------------------------------

type scriptedRead struct {
	data []byte
	err  error
	neg  bool
}

type scriptedReader struct {
	steps []scriptedRead
	idx   int
	sizes []int // recorded len(p) passed to Read, to verify adaptive promotion
}

func (r *scriptedReader) Read(p []byte) (int, error) {
	r.sizes = append(r.sizes, len(p))
	if r.idx >= len(r.steps) {
		return 0, io.EOF
	}
	st := r.steps[r.idx]
	r.idx++
	if st.neg {
		return -1, st.err
	}
	if len(st.data) > len(p) {
		// Split oversized scripted step safely so we honor io.Reader contract.
		n := copy(p, st.data)
		r.steps[r.idx-1].data = st.data[n:]
		r.idx--
		return n, nil
	}
	n := copy(p, st.data)
	return n, st.err
}

func TestAuditHasherReadFromEdgeCases(t *testing.T) {
	data := make([]byte, 7<<20+1234)
	blake3.New(0, nil).XOF().Read(data)
	errCustom := errors.New("custom io failure")

	t.Run("DataAndEOFOnSameCall", func(t *testing.T) {
		for _, sz := range []int{1, 64, 1024, 16384, 262144} {
			h := blake3.New(32, nil)
			sr := &scriptedReader{steps: []scriptedRead{{data: data[:sz], err: io.EOF}}}
			n, err := h.ReadFrom(sr)
			if err != nil || n != int64(sz) {
				t.Fatalf("sz=%d: got (%d, %v), want (%d, nil)", sz, n, err, sz)
			}
			want := blake3.Sum256(data[:sz])
			if !bytes.Equal(h.Sum(nil), want[:]) {
				t.Fatalf("sz=%d: digest mismatch", sz)
			}
		}
	})

	t.Run("DataAndCustomErrorOnSameCall", func(t *testing.T) {
		h := blake3.New(32, nil)
		sr := &scriptedReader{steps: []scriptedRead{
			{data: data[:1000], err: nil},
			{data: data[1000:1500], err: errCustom},
		}}
		n, err := h.ReadFrom(sr)
		if !errors.Is(err, errCustom) || n != 1500 {
			t.Fatalf("got (%d, %v), want (1500, %v)", n, err, errCustom)
		}
		want := blake3.Sum256(data[:1500])
		if !bytes.Equal(h.Sum(nil), want[:]) {
			t.Fatal("digest mismatch on (n>0, errCustom)")
		}
	})

	t.Run("MultipleEmptyReadsBeforeAndBetweenData", func(t *testing.T) {
		h := blake3.New(32, nil)
		sr := &scriptedReader{steps: []scriptedRead{
			{data: nil, err: nil},
			{data: nil, err: nil},
			{data: nil, err: nil},
			{data: data[:77], err: nil},
			{data: nil, err: nil},
			{data: data[77:1200], err: nil},
			{data: nil, err: nil},
			{data: data[1200:2000], err: io.EOF},
		}}
		n, err := h.ReadFrom(sr)
		if err != nil || n != 2000 {
			t.Fatalf("got (%d, %v), want (2000, nil)", n, err)
		}
		want := blake3.Sum256(data[:2000])
		if !bytes.Equal(h.Sum(nil), want[:]) {
			t.Fatal("digest mismatch after empty reads")
		}
	})

	t.Run("PreBufferedAndPartialTreeState", func(t *testing.T) {
		// Cover smallBuf (500), bigBuf (5000), exact boundary haveLast (16384),
		// and partial tree Counter>0 + haveLast (32768) and Counter>0 + buflen>0 (32768+777).
		prefixes := []int{500, 1024, 5000, 16384, 32768, 32768 + 777}
		tails := []int{0, 1, 777, 16384, 300000}
		for _, plen := range prefixes {
			for _, tlen := range tails {
				h := blake3.New(64, nil)
				_, _ = h.Write(data[:plen])
				sr := &scriptedReader{steps: []scriptedRead{
					{data: nil, err: nil},
					{data: data[plen : plen+tlen], err: io.EOF},
				}}
				n, err := h.ReadFrom(sr)
				if err != nil || n != int64(tlen) {
					t.Fatalf("plen=%d tlen=%d: got (%d, %v)", plen, tlen, n, err)
				}
				want := blake3.Sum512(data[:plen+tlen])
				if !bytes.Equal(h.Sum(nil), want[:]) {
					t.Fatalf("plen=%d tlen=%d: digest mismatch", plen, tlen)
				}
			}
		}
	})

	t.Run("AdaptivePromotionThenShortReadEOFAndError", func(t *testing.T) {
		const (
			s256 = 256 << 10
			s1M  = 1 << 20
		)
		// 2x 256 KiB triggers promotion to 1 MiB, then short read + (n, io.EOF).
		h := blake3.New(32, nil)
		sr := &scriptedReader{steps: []scriptedRead{
			{data: data[:s256], err: nil},
			{data: data[s256 : 2*s256], err: nil},
			{data: data[2*s256 : 2*s256+333], err: nil},
			{data: data[2*s256+333 : 2*s256+777], err: io.EOF},
		}}
		n, err := h.ReadFrom(sr)
		wantLen := int64(2*s256 + 777)
		if err != nil || n != wantLen {
			t.Fatalf("promote->EOF: got (%d, %v), want (%d, nil)", n, err, wantLen)
		}
		want := blake3.Sum256(data[:wantLen])
		if !bytes.Equal(h.Sum(nil), want[:]) {
			t.Fatal("promote->EOF digest mismatch")
		}
		if runtime.GOMAXPROCS(0) > 1 && (len(sr.sizes) < 3 || sr.sizes[2] != s1M) {
			t.Fatalf("expected promotion to 1 MiB on 3rd read, observed read sizes %v", sr.sizes)
		}

		// Promote 256 KiB -> 1 MiB, then hit (n > 0, errCustom) mid-1MiB buffer.
		h.Reset()
		srErr := &scriptedReader{steps: []scriptedRead{
			{data: data[:s256], err: nil},
			{data: data[s256 : 2*s256], err: nil},
			{data: data[2*s256 : 2*s256+4096], err: nil},
			{data: data[2*s256+4096 : 2*s256+5000], err: errCustom},
		}}
		n, err = h.ReadFrom(srErr)
		wantErrLen := int64(2*s256 + 5000)
		if !errors.Is(err, errCustom) || n != wantErrLen {
			t.Fatalf("promote->err: got (%d, %v), want (%d, %v)", n, err, wantErrLen, errCustom)
		}
		wantErr := blake3.Sum256(data[:wantErrLen])
		if !bytes.Equal(h.Sum(nil), wantErr[:]) {
			t.Fatal("promote->err partial digest mismatch")
		}

		// Promote 256 KiB -> 1 MiB -> 4 MiB, then partial fill + (0, errCustom).
		h.Reset()
		off := 0
		steps := []scriptedRead{
			{data: data[off : off+s256]},
		}
		off += s256
		steps = append(steps, scriptedRead{data: data[off : off+s256]})
		off += s256
		steps = append(steps, scriptedRead{data: data[off : off+s1M]})
		off += s1M
		steps = append(steps, scriptedRead{data: data[off : off+s1M]})
		off += s1M
		steps = append(steps,
			scriptedRead{data: data[off : off+12345]},
			scriptedRead{data: nil, err: errCustom},
		)
		off += 12345
		sr4M := &scriptedReader{steps: steps}
		n, err = h.ReadFrom(sr4M)
		if !errors.Is(err, errCustom) || n != int64(off) {
			t.Fatalf("promote4M->err: got (%d, %v), want (%d, %v)", n, err, off, errCustom)
		}
		want4M := blake3.Sum256(data[:off])
		if !bytes.Equal(h.Sum(nil), want4M[:]) {
			t.Fatal("promote4M->err partial digest mismatch")
		}
		if runtime.GOMAXPROCS(0) > 1 && (len(sr4M.sizes) < 5 || sr4M.sizes[4] != 4<<20) {
			t.Fatalf("expected promotion to 4 MiB on 5th read, observed read sizes %v", sr4M.sizes)
		}
	})

	t.Run("NegativeReadCountPanics", func(t *testing.T) {
		h := blake3.New(32, nil)
		sr := &scriptedReader{steps: []scriptedRead{{neg: true}}}
		didPanic := func() (p bool) {
			defer func() { p = recover() != nil }()
			_, _ = h.ReadFrom(sr)
			return false
		}()
		if !didPanic {
			t.Fatal("expected panic on negative Read count")
		}
	})
}

func TestAuditHasherSumContracts(t *testing.T) {
	var key [32]byte
	copy(key[:], officialVectorKey)
	kd := blake3.NewKeyDeriver("audit sum contracts context")

	// Idempotence and Sum -> Write -> Sum across chunk, 16 KiB, and 128 KiB boundaries.
	splits := []int{0, 1, 63, 64, 65, 1023, 1024, 1025, 16383, 16384, 16385, 65536, 131072, 131073, 200000}
	for mode := range 3 {
		var h *blake3.Hasher
		switch mode {
		case 0:
			h = blake3.New(64, nil)
		case 1:
			h = blake3.New(64, key[:])
		case 2:
			h = kd.NewHasher(64)
		}
		written := 0
		for _, target := range splits {
			_, _ = h.Write(testInput[written:target])
			written = target
			var want []byte
			switch mode {
			case 0:
				want = specHash(testInput[:written], 64)
			case 1:
				want = specKeyedHash(&key, testInput[:written], 64)
			case 2:
				want = specDeriveKey("audit sum contracts context", testInput[:written], 64)
			}
			// Calling Sum repeatedly without intervening writes must be idempotent.
			s1 := h.Sum(nil)
			s2 := h.Sum(nil)
			s3 := h.Sum(nil)
			if !bytes.Equal(s1, want) || !bytes.Equal(s2, want) || !bytes.Equal(s3, want) {
				t.Fatalf("mode=%d target=%d: Sum mismatch or non-idempotent", mode, written)
			}
		}
	}

	// Sum(prefix) with spare capacity (reuses backing array) and without spare capacity.
	h := blake3.New(32, nil)
	_, _ = h.Write([]byte("prefix-test"))
	want := blake3.Sum256([]byte("prefix-test"))

	bufSpare := make([]byte, 5, 64)
	copy(bufSpare, "HDR::")
	gotSpare := h.Sum(bufSpare)
	if string(gotSpare[:5]) != "HDR::" || !bytes.Equal(gotSpare[5:], want[:]) {
		t.Fatal("Sum(prefix with spare cap) mismatch")
	}
	if &gotSpare[0] != &bufSpare[0] {
		t.Fatal("Sum(prefix with spare cap) unexpectedly reallocated")
	}

	bufTight := []byte("TIGHT")[:5:5]
	gotTight := h.Sum(bufTight)
	if string(gotTight[:5]) != "TIGHT" || !bytes.Equal(gotTight[5:], want[:]) {
		t.Fatal("Sum(prefix without spare cap) mismatch")
	}
	if string(bufTight) != "TIGHT" {
		t.Fatal("Sum mutated caller prefix slice")
	}

	// Edge digest sizes in New(size, key).
	in := testInput[:5000]
	fullSpec := specHash(in, 2048)
	for _, sz := range []int{0, 1, 31, 32, 33, 64, 65, 1024, 2048} {
		hs := blake3.New(sz, nil)
		if hs.Size() != sz {
			t.Fatalf("New(%d, nil).Size() = %d", sz, hs.Size())
		}
		_, _ = hs.Write(in)
		if got := hs.Sum(nil); !bytes.Equal(got, fullSpec[:sz]) {
			t.Fatalf("New(%d, nil).Sum mismatch", sz)
		}
	}

	// New and KeyDeriver.NewHasher must panic on negative size or invalid non-nil key length.
	assertPanics := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Fatalf("%s: expected panic, got none", name)
			}
		}()
		fn()
	}
	assertPanics("New(-1, nil)", func() { _ = blake3.New(-1, nil) })
	assertPanics("New(MinInt, nil)", func() { _ = blake3.New(math.MinInt, nil) })
	assertPanics("KeyDeriver.NewHasher(-1)", func() { _ = kd.NewHasher(-1) })
	assertPanics("New(32, empty non-nil key)", func() { _ = blake3.New(32, []byte{}) })
	assertPanics("New(32, 16-byte key)", func() { _ = blake3.New(32, make([]byte, 16)) })
	assertPanics("New(32, 31-byte key)", func() { _ = blake3.New(32, make([]byte, 31)) })
	assertPanics("New(32, 33-byte key)", func() { _ = blake3.New(32, make([]byte, 33)) })
	assertPanics("New(32, 64-byte key)", func() { _ = blake3.New(32, make([]byte, 64)) })
}

func TestAuditHasherCloneAndReset(t *testing.T) {
	var key [32]byte
	copy(key[:], officialVectorKey)
	const ctx = "audit clone reset context"
	kd := blake3.NewKeyDeriver(ctx)

	prefixes := []int{0, 37, 64, 500, 1024, 5000, 16384, 16385, 131072, 200000}
	suffixA := testInput[210000:245000]
	suffixB := testInput[5000:40123]

	for mode := range 3 {
		newH := func() *blake3.Hasher {
			switch mode {
			case 0:
				return blake3.New(64, nil)
			case 1:
				return blake3.New(64, key[:])
			default:
				return kd.NewHasher(64)
			}
		}
		for _, plen := range prefixes {
			h := newH()
			h.SetMaxThreads(1)
			_, _ = h.Write(testInput[:plen])
			preSum := h.Sum(nil) // call Sum BEFORE Clone

			cl, err := h.Clone()
			if err != nil {
				t.Fatalf("mode=%d plen=%d Clone: %v", mode, plen, err)
			}
			h2 := cl.(*blake3.Hasher)
			if !bytes.Equal(h2.Sum(nil), preSum) {
				t.Fatalf("mode=%d plen=%d clone pre-Sum mismatch", mode, plen)
			}

			_, _ = h.Write(suffixA)
			_, _ = h2.Write(suffixB)

			refA := newH()
			_, _ = refA.Write(testInput[:plen])
			_, _ = refA.Write(suffixA)
			refB := newH()
			_, _ = refB.Write(testInput[:plen])
			_, _ = refB.Write(suffixB)

			if !bytes.Equal(h.Sum(nil), refA.Sum(nil)) {
				t.Fatalf("mode=%d plen=%d original corrupted after Clone", mode, plen)
			}
			if !bytes.Equal(h2.Sum(nil), refB.Sum(nil)) {
				t.Fatalf("mode=%d plen=%d clone diverged", mode, plen)
			}

			// Reset on all 3 modes (after bigBuf / haveLast / multi-128KiB) must restore initial mode cleanly.
			h.Reset()
			_, _ = h.Write(testInput[:plen])
			if !bytes.Equal(h.Sum(nil), preSum) {
				t.Fatalf("mode=%d plen=%d Reset failed to preserve key/flags/size", mode, plen)
			}
		}
	}

	// Verify Clone preserves SetMaxThreads(1) (0 allocs on serial 256 KiB Write and XOF Read).
	if !testing.Short() && !raceEnabled {
		orig := blake3.New(32, nil)
		orig.SetMaxThreads(1)
		cl, err := orig.Clone()
		if err != nil {
			t.Fatal(err)
		}
		cloned := cl.(*blake3.Hasher)
		big := testInput[:262144]
		if n := testing.AllocsPerRun(10, func() {
			cloned.Reset()
			_, _ = cloned.Write(big)
		}); n != 0 {
			t.Fatalf("cloned Hasher did not preserve SetMaxThreads(1): got %v allocs/op on 256 KiB Write", n)
		}
		var xof blake3.OutputReader
		cloned.InitXOF(&xof)
		dst := make([]byte, 262144)
		if n := testing.AllocsPerRun(10, func() {
			_, _ = xof.Seek(0, io.SeekStart)
			_, _ = xof.Read(dst)
		}); n != 0 {
			t.Fatalf("cloned Hasher XOF did not preserve SetMaxThreads(1): got %v allocs/op on 256 KiB Read", n)
		}
	}
}

func TestAuditWriteWriteStringInterleaving(t *testing.T) {
	// Arbitrary tiny/huge splits across 0 B, 1 B, 63 B, 16 KiB, 128 KiB, 300 KiB.
	parts := []int{0, 1, 63, 0, 16384, 1, 131072, 63, 300000, 16384, 0, 1, 131072, 17}
	total := 0
	for _, n := range parts {
		total += n
	}
	in := testInput[:total]
	inStr := string(in)
	want := specHash(in, 64)

	for _, mt := range []int{0, 1} {
		h := blake3.New(64, nil)
		h.SetMaxThreads(mt)
		off := 0
		for i, n := range parts {
			if i%2 == 0 {
				wn, err := h.Write(in[off : off+n])
				if err != nil || wn != n {
					t.Fatalf("mt=%d step=%d Write(%d): (%d, %v)", mt, i, n, wn, err)
				}
			} else {
				wn, err := h.WriteString(inStr[off : off+n])
				if err != nil || wn != n {
					t.Fatalf("mt=%d step=%d WriteString(%d): (%d, %v)", mt, i, n, wn, err)
				}
			}
			off += n
		}
		if !bytes.Equal(h.Sum(nil), want) {
			t.Fatalf("mt=%d interleaved Write/WriteString mismatch", mt)
		}
	}
}

// -----------------------------------------------------------------------------
// 3. OutputReader (XOF & InitXOF) & Seek edge cases
// -----------------------------------------------------------------------------

func TestAuditOutputReaderAndSeek(t *testing.T) {
	in := testInput[:5000]
	h := blake3.New(32, nil)
	_, _ = h.Write(in)
	specRoot := specRootOutput(specIV, in, 0)

	t.Run("ZeroLenAndOddReadLengths", func(t *testing.T) {
		xof := h.XOF()
		if n, err := xof.Read(nil); n != 0 || err != nil {
			t.Fatalf("Read(nil) at 0: got (%d, %v)", n, err)
		}
		if n, err := xof.Read([]byte{}); n != 0 || err != nil {
			t.Fatalf("Read(empty) at 0: got (%d, %v)", n, err)
		}

		// Odd lengths including 1, 3, 63, 64, 65, 1023, 1024, 1025, 131072, 131073.
		lens := []int{1, 3, 63, 64, 65, 1023, 1024, 1025, 131072, 131073}
		total := 0
		for _, l := range lens {
			total += l
		}
		want := specXOFSlice(specRoot, 0, total)
		got := make([]byte, 0, total)
		for _, l := range lens {
			buf := make([]byte, l)
			n, err := xof.Read(buf)
			if err != nil || n != l {
				t.Fatalf("Read(%d): got (%d, %v)", l, n, err)
			}
			got = append(got, buf...)
		}
		if !bytes.Equal(got, want) {
			t.Fatal("odd-length sequential XOF reads mismatch")
		}
		// Zero-len read mid-stream.
		if n, err := xof.Read(nil); n != 0 || err != nil {
			t.Fatalf("Read(nil) mid-stream: got (%d, %v)", n, err)
		}
	})

	t.Run("ConcurrentIndependentXOFsAndInitXOFReuse", func(t *testing.T) {
		// Derive multiple independent OutputReaders from the same Hasher, then mutate/Reset Hasher.
		hMut := blake3.New(32, nil)
		_, _ = hMut.Write(in)
		xofs := make([]*blake3.OutputReader, 8)
		for i := range xofs {
			xofs[i] = hMut.XOF()
		}
		hMut.Reset()
		_, _ = hMut.Write([]byte("completely different input"))

		want := specXOFSlice(specRoot, 0, 4096)
		var wg sync.WaitGroup
		for i, xr := range xofs {
			wg.Add(1)
			go func(id int, r *blake3.OutputReader) {
				defer wg.Done()
				off := int64(id * 137)
				if pos, err := r.Seek(off, io.SeekStart); err != nil || pos != off {
					t.Errorf("goroutine %d Seek(%d): pos=%d err=%v", id, off, pos, err)
					return
				}
				buf := make([]byte, 1500)
				if n, err := r.Read(buf); err != nil || n != len(buf) {
					t.Errorf("goroutine %d Read: n=%d err=%v", id, n, err)
					return
				}
				if !bytes.Equal(buf, want[off:off+1500]) {
					t.Errorf("goroutine %d XOF mismatch after Hasher.Reset", id)
				}
			}(i, xr)
		}
		wg.Wait()

		// InitXOF reuse after Hasher.Reset() must invalidate buffered state cleanly.
		var stackXOF blake3.OutputReader
		hReuse := blake3.New(32, nil)
		_, _ = hReuse.Write([]byte("message A"))
		hReuse.InitXOF(&stackXOF)
		var bufA [100]byte
		_, _ = stackXOF.Read(bufA[:37]) // populates internal buf

		hReuse.Reset()
		_, _ = hReuse.Write([]byte("message B"))
		hReuse.InitXOF(&stackXOF)
		var bufB [100]byte
		if n, err := stackXOF.Read(bufB[:]); err != nil || n != 100 {
			t.Fatalf("reused InitXOF Read: n=%d err=%v", n, err)
		}
		wantB := specHash([]byte("message B"), 100)
		if !bytes.Equal(bufB[:], wantB) {
			t.Fatal("reused InitXOF after Hasher.Reset leaked prior state")
		}
	})

	t.Run("SeekBoundariesAndOverflowErrors", func(t *testing.T) {
		xof := h.XOF()

		// SeekStart negative and MinInt64 must error and leave position unchanged.
		if _, err := xof.Seek(123, io.SeekStart); err != nil {
			t.Fatal(err)
		}
		for _, bad := range []int64{-1, -100, math.MinInt64} {
			if _, err := xof.Seek(bad, io.SeekStart); err == nil {
				t.Fatalf("SeekStart(%d): expected error, got nil", bad)
			}
			pos, err := xof.Seek(0, io.SeekCurrent)
			if err != nil || pos != 123 {
				t.Fatalf("SeekStart(%d) mutated position to %d", bad, pos)
			}
		}

		// SeekEnd positive MUST error (regression: previously wrapped to offset-1 at stream start!).
		for _, bad := range []int64{1, 64, 1000, math.MaxInt64} {
			if _, err := xof.Seek(bad, io.SeekEnd); err == nil {
				t.Fatalf("SeekEnd(%d): expected overflow error, got nil", bad)
			}
			pos, err := xof.Seek(0, io.SeekCurrent)
			if err != nil || pos != 123 {
				t.Fatalf("SeekEnd(%d) mutated position to %d", bad, pos)
			}
		}

		// SeekEnd(0) lands at exact EOF (2^64-1); Read returns (0, io.EOF) even for 0-len slice.
		if _, err := xof.Seek(0, io.SeekEnd); err != nil {
			t.Fatalf("SeekEnd(0): %v", err)
		}
		if n, err := xof.Read(nil); n != 0 || !errors.Is(err, io.EOF) {
			t.Fatalf("Read(nil) at EOF: got (%d, %v), want (0, io.EOF)", n, err)
		}
		if n, err := xof.Read(make([]byte, 16)); n != 0 || !errors.Is(err, io.EOF) {
			t.Fatalf("Read(16) at EOF: got (%d, %v), want (0, io.EOF)", n, err)
		}
		// SeekCurrent positive from EOF MUST error (regression: previously wrapped to 0!).
		if _, err := xof.Seek(1, io.SeekCurrent); err == nil {
			t.Fatal("SeekCurrent(1) at EOF: expected overflow error, got nil")
		}
		if n, err := xof.Read(make([]byte, 1)); n != 0 || !errors.Is(err, io.EOF) {
			t.Fatalf("failed SeekCurrent(1) at EOF mutated position: (%d, %v)", n, err)
		}

		// SeekEnd(-10) + SeekCurrent(11) overflows uint64 -> must error and leave 10 bytes readable.
		if _, err := xof.Seek(-10, io.SeekEnd); err != nil {
			t.Fatal(err)
		}
		if _, err := xof.Seek(11, io.SeekCurrent); err == nil {
			t.Fatal("SeekCurrent(11) from MaxUint64-10: expected overflow error, got nil")
		}
		tail10 := make([]byte, 20)
		if n, err := xof.Read(tail10); err != nil || n != 10 {
			t.Fatalf("Read after failed SeekCurrent overflow: got (%d, %v), want (10, nil)", n, err)
		}
		wantTail10 := specXOFSlice(specRoot, math.MaxUint64-10, 10)
		if !bytes.Equal(tail10[:10], wantTail10) {
			t.Fatal("final 10 bytes of 2^64-1 stream mismatch")
		}

		// SeekStart(MaxInt64) + SeekCurrent(MaxInt64) = 2^64-2 (1 byte before EOF!), then +1 = EOF, +1 = error.
		if pos, err := xof.Seek(math.MaxInt64, io.SeekStart); err != nil || pos != math.MaxInt64 {
			t.Fatalf("SeekStart(MaxInt64): pos=%d err=%v", pos, err)
		}
		if _, err := xof.Seek(math.MaxInt64, io.SeekCurrent); err != nil {
			t.Fatalf("SeekCurrent(MaxInt64) from MaxInt64: %v", err)
		}
		if _, err := xof.Seek(2, io.SeekCurrent); err == nil {
			t.Fatal("SeekCurrent(2) from 2^64-2: expected overflow error, got nil")
		}
		var lastByte [2]byte
		if n, err := xof.Read(lastByte[:]); err != nil || n != 1 {
			t.Fatalf("Read final byte: got (%d, %v), want (1, nil)", n, err)
		}
		wantLast1 := specXOFSlice(specRoot, math.MaxUint64-1, 1)
		if lastByte[0] != wantLast1[0] {
			t.Fatal("final byte at offset 2^64-2 mismatch")
		}

		// SeekEnd(MinInt64) lands at exact math.MaxInt64; SeekCurrent(MinInt64) from there errors.
		if pos, err := xof.Seek(math.MinInt64, io.SeekEnd); err != nil || pos != math.MaxInt64 {
			t.Fatalf("SeekEnd(MinInt64): pos=%d err=%v, want %d", pos, err, int64(math.MaxInt64))
		}
		if _, err := xof.Seek(math.MinInt64, io.SeekCurrent); err == nil {
			t.Fatal("SeekCurrent(MinInt64) from MaxInt64: expected negative position error")
		}
		// SeekCurrent(1) reaches 2^63, from which SeekCurrent(MinInt64) lands exactly on 0!
		if _, err := xof.Seek(1, io.SeekCurrent); err != nil {
			t.Fatal(err)
		}
		if pos, err := xof.Seek(math.MinInt64, io.SeekCurrent); err != nil || pos != 0 {
			t.Fatalf("SeekCurrent(MinInt64) from 2^63: pos=%d err=%v, want 0", pos, err)
		}

		// Invalid whence values panic.
		for _, badWhence := range []int{-1, 3, 17} {
			panicked := func() (p bool) {
				defer func() { p = recover() != nil }()
				_, _ = xof.Seek(0, badWhence)
				return false
			}()
			if !panicked {
				t.Fatalf("Seek with invalid whence %d did not panic", badWhence)
			}
		}
	})

	t.Run("Counter32BitBoundaryAndHigh64BitOffsets", func(t *testing.T) {
		const blk32 = uint64(1) << 32
		// Test small, medium, mid-block, and 16-block SIMD reads right across block counter 2^32
		// and at very high offsets (>= 1<<38, near MaxInt64, and near 2^64-1).
		cases := []struct {
			name   string
			offset uint64
			rlen   int
		}{
			{"cross32_minus2_exact", (blk32 - 2) * 64, 256},
			{"cross32_minus2_midblock", (blk32-2)*64 + 19, 257},
			{"cross32_minus16_fullbuf", (blk32 - 16) * 64, 2048},
			{"cross32_minus1_small", (blk32 - 1) * 64, 128},
			{"cross32_minus1_midblock", (blk32-1)*64 + 63, 65},
			{"high_1shl38_exact", 1 << 38, 1089},
			{"high_1shl38_midblock", (1 << 38) + 37, 200},
			{"high_1shl50_midblock", (1 << 50) + 13, 1500},
			{"near_maxint64", uint64(math.MaxInt64) - 100, 300},
		}
		for _, tc := range cases {
			xof := h.XOF()
			if pos, err := xof.Seek(int64(tc.offset), io.SeekStart); err != nil || uint64(pos) != tc.offset {
				t.Fatalf("%s: Seek(%d): pos=%d err=%v", tc.name, tc.offset, pos, err)
			}
			got := make([]byte, tc.rlen)
			if n, err := xof.Read(got); err != nil || n != tc.rlen {
				t.Fatalf("%s: Read(%d): n=%d err=%v", tc.name, tc.rlen, n, err)
			}
			want := specXOFSlice(specRoot, tc.offset, tc.rlen)
			if !bytes.Equal(got, want) {
				t.Fatalf("%s: output mismatch at offset %d", tc.name, tc.offset)
			}
		}

		// Large parallel read (256 KiB) directly crossing the 2^32 block counter boundary!
		crossOff := (blk32 - 512) * 64
		for _, mt := range []int{0, 1, 4} {
			var xof blake3.OutputReader
			h.InitXOF(&xof)
			xof.SetMaxThreads(mt)
			if _, err := xof.Seek(int64(crossOff), io.SeekStart); err != nil {
				t.Fatal(err)
			}
			got := make([]byte, 256*1024)
			if n, err := xof.Read(got); err != nil || n != len(got) {
				t.Fatalf("parallel cross32 mt=%d: n=%d err=%v", mt, n, err)
			}
			// Verify sample windows before, right across 2^32, and after the boundary.
			for _, rel := range []int{0, 510 * 64, 511 * 64, 512 * 64, 65536, 131072, len(got) - 128} {
				wantWin := specXOFSlice(specRoot, crossOff+uint64(rel), 128)
				if !bytes.Equal(got[rel:rel+128], wantWin) {
					t.Fatalf("parallel cross32 mt=%d mismatch at rel=%d", mt, rel)
				}
			}
		}

		// Near end of 2^64-1 stream: Seek(-2048, SeekEnd) and read to exact EOF in multiple chunks.
		xofEnd := h.XOF()
		if _, err := xofEnd.Seek(-2048, io.SeekEnd); err != nil {
			t.Fatal(err)
		}
		wantEnd := specXOFSlice(specRoot, math.MaxUint64-2048, 2048)
		var gotEnd []byte
		for _, step := range []int{17, 64, 1024, 500, 1000} {
			buf := make([]byte, step)
			n, err := xofEnd.Read(buf)
			if err != nil {
				t.Fatalf("end-of-stream step=%d: err=%v", step, err)
			}
			gotEnd = append(gotEnd, buf[:n]...)
		}
		if !bytes.Equal(gotEnd, wantEnd) {
			t.Fatalf("end-of-stream multi-read mismatch: got %d bytes", len(gotEnd))
		}
		if n, err := xofEnd.Read(make([]byte, 1)); n != 0 || !errors.Is(err, io.EOF) {
			t.Fatalf("expected EOF after draining 2048 tail bytes, got (%d, %v)", n, err)
		}
	})
}

// -----------------------------------------------------------------------------
// 4. KeyDeriver (derive.go), Aliasing, and Concurrency
// -----------------------------------------------------------------------------

func TestAuditKeyDeriverExhaustive(t *testing.T) {
	ctxLens := []int{0, 64, 65, 1024, 16385, 131073}
	subLens := []int{0, 1, 31, 32, 33, 63, 64, 65, 96, 1024, 1025, 65536, 131073}
	srcLens := []int{0, 1, 64, 65, 1024, 1025, 16384, 16385, 131073}

	// Verify all context lengths against DeriveKey AND spec-literal reference.
	for _, clen := range ctxLens {
		ctx := string(testInput[:clen])
		kd := blake3.NewKeyDeriver(ctx)
		for _, slen := range []int{0, 64, 1025, 16385} {
			src := testInput[:slen]
			want := specDeriveKey(ctx, src, 96)
			gotDK := make([]byte, 96)
			blake3.DeriveKey(gotDK, ctx, src)
			if !bytes.Equal(gotDK, want) {
				t.Fatalf("DeriveKey(ctxLen=%d, srcLen=%d) mismatch vs spec", clen, slen)
			}
			gotKD := make([]byte, 96)
			kd.Derive(gotKD, src)
			if !bytes.Equal(gotKD, want) {
				t.Fatalf("KeyDeriver.Derive(ctxLen=%d, srcLen=%d) mismatch vs spec", clen, slen)
			}
			if got32 := kd.Derive32(src); !bytes.Equal(got32[:], want[:32]) {
				t.Fatalf("KeyDeriver.Derive32(ctxLen=%d, srcLen=%d) mismatch vs spec", clen, slen)
			}
		}
	}

	// Verify full subLen x srcLen matrix.
	const ctx = "audit 2026-12-10 key-deriver matrix context"
	kd := blake3.NewKeyDeriver(ctx)
	for _, slen := range srcLens {
		src := testInput[:slen]
		fullWant := specDeriveKey(ctx, src, 131073)
		for _, dlen := range subLens {
			got := make([]byte, dlen)
			kd.Derive(got, src)
			if !bytes.Equal(got, fullWant[:dlen]) {
				t.Fatalf("Derive(subLen=%d, srcLen=%d) mismatch", dlen, slen)
			}
			gotDK := make([]byte, dlen)
			blake3.DeriveKey(gotDK, ctx, src)
			if !bytes.Equal(gotDK, fullWant[:dlen]) {
				t.Fatalf("DeriveKey(subLen=%d, srcLen=%d) mismatch", dlen, slen)
			}
		}
	}

	// DeriveParts edge cases: 0 parts, all-empty, nil slices, single part, many parts crossing 64/1024/16KiB/128KiB.
	partSets := [][][]byte{
		nil,
		{},
		{nil},
		{{}},
		{nil, {}, nil, {}},
		{testInput[:1]},
		{testInput[:64]},
		{testInput[:65]},
		{testInput[:30], testInput[30:64]},
		{testInput[:30], nil, testInput[30:65]},
		{testInput[:500], {}, testInput[500:1024]},
		{testInput[:500], testInput[500:1024], testInput[1024:1025]},
		{testInput[:63], testInput[63:1024], testInput[1024:16384], testInput[16384:131073]},
		// Many tiny slices crossing 64 B, 1024 B, and 16 KiB boundaries.
		func() [][]byte {
			var ps [][]byte
			for off := 0; off < 17000; off += 37 {
				end := min(off+37, 17000)
				ps = append(ps, testInput[off:end])
				if off%111 == 0 {
					ps = append(ps, nil, []byte{})
				}
			}
			return ps
		}(),
	}
	for i, parts := range partSets {
		joined := bytes.Join(parts, nil)
		want := specDeriveKey(ctx, joined, 1025)
		for _, dlen := range []int{0, 1, 32, 64, 65, 1025} {
			got := make([]byte, dlen)
			kd.DeriveParts(got, parts...)
			if !bytes.Equal(got, want[:dlen]) {
				t.Fatalf("DeriveParts set[%d] dlen=%d mismatch", i, dlen)
			}
		}
	}
}

func TestAuditAliasing(t *testing.T) {
	const ctx = "audit 2026-12-10 aliasing context"
	kd := blake3.NewKeyDeriver(ctx)

	// Overlapping subKey and srcKey in kd.Derive and DeriveKey across every size tier.
	aliasCases := []struct {
		dstStart, dstLen int
		srcStart, srcLen int
	}{
		{0, 32, 0, 64},
		{0, 64, 0, 32},
		{16, 32, 0, 64},
		{0, 64, 0, 64},
		{0, 32, 0, 1024},
		{0, 1024, 0, 1024},
		{17, 96, 0, 1025},
		{0, 16385, 0, 16385},
		{0, 131073, 0, 131073},
	}
	for _, tc := range aliasCases {
		bufLen := max(tc.dstStart+tc.dstLen, tc.srcStart+tc.srcLen)
		orig := append([]byte(nil), testInput[:bufLen]...)
		want := specDeriveKey(ctx, orig[tc.srcStart:tc.srcStart+tc.srcLen], tc.dstLen)

		buf1 := append([]byte(nil), orig...)
		kd.Derive(buf1[tc.dstStart:tc.dstStart+tc.dstLen], buf1[tc.srcStart:tc.srcStart+tc.srcLen])
		if !bytes.Equal(buf1[tc.dstStart:tc.dstStart+tc.dstLen], want) {
			t.Fatalf("kd.Derive aliasing (%+v) mismatch", tc)
		}

		buf2 := append([]byte(nil), orig...)
		blake3.DeriveKey(buf2[tc.dstStart:tc.dstStart+tc.dstLen], ctx, buf2[tc.srcStart:tc.srcStart+tc.srcLen])
		if !bytes.Equal(buf2[tc.dstStart:tc.dstStart+tc.dstLen], want) {
			t.Fatalf("DeriveKey aliasing (%+v) mismatch", tc)
		}
	}

	// Overlapping dst and parts in DeriveParts across block, chunk, and large paths.
	for _, n := range []int{64, 1024, 20000} {
		buf := append([]byte(nil), testInput[:max(n, 96)]...)
		want := specDeriveKey(ctx, buf[:n], 96)
		kd.DeriveParts(buf[:96], buf[:n/2], buf[n/2:n])
		if !bytes.Equal(buf[:96], want) {
			t.Fatalf("DeriveParts aliasing (n=%d) mismatch", n)
		}
	}

	// Sum256Into aliasing: &arr with arr[:] AND overlapping slice prefix/interior across all tiers.
	var arr [32]byte
	copy(arr[:], testInput[:32])
	wantArr := specHash(arr[:], 32)
	blake3.Sum256Into(&arr, arr[:])
	if !bytes.Equal(arr[:], wantArr) {
		t.Fatal("Sum256Into(&arr, arr[:]) mismatch")
	}
	for _, n := range []int{32, 64, 65, 1024, 1025, 16384, 16385, 131073} {
		want := specHash(testInput[:n], 32)
		buf := append([]byte(nil), testInput[:n]...)
		blake3.Sum256Into((*[32]byte)(buf[:32]), buf)
		if !bytes.Equal(buf[:32], want) {
			t.Fatalf("Sum256Into prefix alias (n=%d) mismatch", n)
		}
		if n >= 64 {
			buf2 := append([]byte(nil), testInput[:n]...)
			blake3.Sum256Into((*[32]byte)(buf2[17:49]), buf2)
			if !bytes.Equal(buf2[17:49], want) {
				t.Fatalf("Sum256Into interior alias (n=%d) mismatch", n)
			}
		}
	}

	// KeyedSum256 / KeyedSum512 aliasing (&key with key[:]).
	var key [32]byte
	copy(key[:], officialVectorKey)
	wantK256 := specKeyedHash(&key, key[:], 32)
	wantK512 := specKeyedHash(&key, key[:], 64)
	if got := blake3.KeyedSum256(&key, key[:]); !bytes.Equal(got[:], wantK256) {
		t.Fatal("KeyedSum256(&key, key[:]) mismatch")
	}
	if got := blake3.KeyedSum512(&key, key[:]); !bytes.Equal(got[:], wantK512) {
		t.Fatal("KeyedSum512(&key, key[:]) mismatch")
	}
	keyCopy := key
	keyCopy = blake3.KeyedSum256(&keyCopy, keyCopy[:])
	if !bytes.Equal(keyCopy[:], wantK256) {
		t.Fatal("key = KeyedSum256(&key, key[:]) mismatch")
	}
}

func TestAuditKeyDeriverConcurrency(t *testing.T) {
	const ctx = "audit 2026-12-10 concurrent key-deriver context"
	kd := blake3.NewKeyDeriver(ctx)

	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			var ctr [8]byte
			var out96 [96]byte
			for i := range 50 {
				binary.LittleEndian.PutUint64(ctr[:], uint64(id*1000+i))
				in := append(append([]byte(nil), testInput[:64+i*17]...), ctr[:]...)
				want := specDeriveKey(ctx, in, 96)

				kd.Derive(out96[:], in)
				if !bytes.Equal(out96[:], want) {
					t.Errorf("g=%d i=%d Derive mismatch", id, i)
					return
				}
				if got32 := kd.Derive32(in); !bytes.Equal(got32[:], want[:32]) {
					t.Errorf("g=%d i=%d Derive32 mismatch", id, i)
					return
				}
				kd.DeriveParts(out96[:], testInput[:64+i*17], ctr[:])
				if !bytes.Equal(out96[:], want) {
					t.Errorf("g=%d i=%d DeriveParts mismatch", id, i)
					return
				}
				h := kd.NewHasher(96)
				_, _ = h.Write(testInput[:64+i*17])
				_, _ = h.Write(ctr[:])
				if !bytes.Equal(h.Sum(nil), want) {
					t.Errorf("g=%d i=%d NewHasher mismatch", id, i)
					return
				}
			}
		}(g)
	}
	wg.Wait()
}

// -----------------------------------------------------------------------------
// 5. marshal.go exhaustive round-trip and adversarial corruption tests
// -----------------------------------------------------------------------------

func TestAuditMarshalRoundTripAndCorrupt(t *testing.T) {
	var key [32]byte
	copy(key[:], officialVectorKey)
	const ctx = "audit 2026-12-10 marshal context"
	kd := blake3.NewKeyDeriver(ctx)

	data := make([]byte, 1<<20+40000)
	blake3.New(0, nil).XOF().Read(data)
	boundaries := []int{0, 1, 64, 1024, 16384, 16385, 131072, 1 << 20}
	suffix := data[1<<20 : 1<<20+20000]

	for mode := range 3 {
		newH := func() *blake3.Hasher {
			switch mode {
			case 0:
				return blake3.New(64, nil)
			case 1:
				return blake3.New(64, key[:])
			default:
				return kd.NewHasher(64)
			}
		}
		for _, plen := range boundaries {
			h := newH()
			_, _ = h.Write(data[:plen])

			raw, err := h.MarshalBinary()
			if err != nil {
				t.Fatalf("mode=%d plen=%d MarshalBinary: %v", mode, plen, err)
			}

			// AppendBinary with non-empty prefix (both with spare cap and without).
			pfxSpare := make([]byte, 6, len(raw)+32)
			copy(pfxSpare, "PREFIX")
			appSpare, err := h.AppendBinary(pfxSpare)
			if err != nil {
				t.Fatalf("mode=%d plen=%d AppendBinary(spare): %v", mode, plen, err)
			}
			if string(appSpare[:6]) != "PREFIX" || !bytes.Equal(appSpare[6:], raw) {
				t.Fatalf("mode=%d plen=%d AppendBinary(spare) mismatch", mode, plen)
			}
			if &appSpare[0] != &pfxSpare[0] {
				t.Fatalf("mode=%d plen=%d AppendBinary(spare) unexpectedly reallocated", mode, plen)
			}

			pfxTight := []byte("TIGHT!")[:6:6]
			appTight, err := h.AppendBinary(pfxTight)
			if err != nil {
				t.Fatalf("mode=%d plen=%d AppendBinary(tight): %v", mode, plen, err)
			}
			if string(appTight[:6]) != "TIGHT!" || !bytes.Equal(appTight[6:], raw) {
				t.Fatalf("mode=%d plen=%d AppendBinary(tight) mismatch", mode, plen)
			}

			// Unmarshal into BOTH a zero-value Hasher AND a dirty Hasher with existing bigBuf/haveLast.
			var zeroDst blake3.Hasher
			dirtyDst := blake3.New(32, nil)
			_, _ = dirtyDst.Write(data[:20000]) // forces bigBuf != nil and Counter > 0

			for _, dst := range []*blake3.Hasher{&zeroDst, dirtyDst} {
				if err := dst.UnmarshalBinary(raw); err != nil {
					t.Fatalf("mode=%d plen=%d UnmarshalBinary: %v", mode, plen, err)
				}
				if !bytes.Equal(dst.Sum(nil), h.Sum(nil)) {
					t.Fatalf("mode=%d plen=%d pre-Write Sum mismatch", mode, plen)
				}
				_, _ = dst.Write(suffix)
			}
			_, _ = h.Write(suffix)

			wantSum := h.Sum(nil)
			wantXOF := make([]byte, 200)
			hx := h.XOF()
			_, _ = hx.Seek(73, io.SeekStart)
			_, _ = io.ReadFull(hx, wantXOF)

			for di, dst := range []*blake3.Hasher{&zeroDst, dirtyDst} {
				if !bytes.Equal(dst.Sum(nil), wantSum) {
					t.Fatalf("mode=%d plen=%d dst=%d post-Write Sum mismatch", mode, plen, di)
				}
				gotXOF := make([]byte, 200)
				dx := dst.XOF()
				_, _ = dx.Seek(73, io.SeekStart)
				_, _ = io.ReadFull(dx, gotXOF)
				if !bytes.Equal(gotXOF, wantXOF) {
					t.Fatalf("mode=%d plen=%d dst=%d post-Write XOF mismatch", mode, plen, di)
				}
			}
		}
	}

	// Zero-value Hasher.MarshalBinary must return error.
	var zero blake3.Hasher
	if _, err := zero.MarshalBinary(); err == nil {
		t.Fatal("zero-value Hasher.MarshalBinary: expected error, got nil")
	}

	// Build valid baseline states to mutate into corrupt payloads.
	receiver := blake3.New(32, nil)
	_, _ = receiver.Write([]byte("receiver sentinel payload"))
	wantBeforeSum := receiver.Sum(nil)
	wantBeforeXOF := make([]byte, 128)
	_, _ = io.ReadFull(receiver.XOF(), wantBeforeXOF)

	boundary := blake3.New(32, nil)
	_, _ = boundary.Write(data[:16384])
	validLast, err := boundary.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	multiChunk := blake3.New(32, nil)
	_, _ = multiChunk.Write(data[:32768+500]) // counter=32 (1 stack entry), buflen=500
	validStack, err := multiChunk.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}

	// Craft the malicious counter=(1<<54)-16 + haveLast=1 payload (50 stack entries).
	// Previously accepted by UnmarshalBinary and caused Stack[54] out-of-bounds panic on 1-byte Write!
	const maxCounter = (uint64(1) << 54) - core.MaxSIMD
	maxCtrStackEntries := bits.OnesCount64(maxCounter) // 50
	craftedMaxHaveLast := make([]byte, 56+maxCtrStackEntries*32+112)
	copy(craftedMaxHaveLast[0:4], "b3h\x01")
	binary.LittleEndian.PutUint32(craftedMaxHaveLast[4:8], 0)
	binary.LittleEndian.PutUint32(craftedMaxHaveLast[8:12], 32)
	binary.LittleEndian.PutUint64(craftedMaxHaveLast[12:20], maxCounter)
	core.PutCV(craftedMaxHaveLast[20:52], core.IV)
	binary.LittleEndian.PutUint16(craftedMaxHaveLast[52:54], 0)
	craftedMaxHaveLast[54] = 1
	craftedMaxHaveLast[55] = 0
	lastOff := 56 + maxCtrStackEntries*32
	core.PutCV(craftedMaxHaveLast[lastOff:lastOff+32], core.IV)
	binary.LittleEndian.PutUint64(craftedMaxHaveLast[lastOff+96:lastOff+104], 0)
	binary.LittleEndian.PutUint32(craftedMaxHaveLast[lastOff+104:lastOff+108], core.BlockSize)
	binary.LittleEndian.PutUint32(craftedMaxHaveLast[lastOff+108:lastOff+112], core.FlagParent)

	cloneMut := func(src []byte, fn func([]byte) []byte) []byte {
		cp := append([]byte(nil), src...)
		return fn(cp)
	}

	badPayloads := []struct {
		name string
		raw  []byte
	}{
		{"nil", nil},
		{"short_magic", []byte("b3h")},
		{"wrong_magic", []byte("xxxx")},
		{"truncated_header", validLast[:55]},
		{"trailing_byte", append(append([]byte(nil), validLast...), 0)},
		{"truncated_stack", validStack[:len(validStack)-32]},
		{"extra_stack_entry", append(append([]byte(nil), validStack...), make([]byte, 32)...)},
		{"counter_max_with_haveLast", craftedMaxHaveLast},
		{"counter_1shl54", cloneMut(validLast, func(b []byte) []byte {
			binary.LittleEndian.PutUint64(b[12:20], 1<<54)
			return b
		})},
		{"counter_maxuint64", cloneMut(validLast, func(b []byte) []byte {
			binary.LittleEndian.PutUint64(b[12:20], math.MaxUint64)
			return b
		})},
		{"last_cv_mismatch", cloneMut(validLast, func(b []byte) []byte {
			b[56] ^= 1
			return b
		})},
		{"last_counter_nonzero", cloneMut(validLast, func(b []byte) []byte {
			binary.LittleEndian.PutUint64(b[56+96:56+104], 42)
			return b
		})},
		{"last_blocklen_zero", cloneMut(validLast, func(b []byte) []byte {
			binary.LittleEndian.PutUint32(b[56+104:56+108], 0)
			return b
		})},
		{"last_blocklen_63", cloneMut(validLast, func(b []byte) []byte {
			binary.LittleEndian.PutUint32(b[56+104:56+108], 63)
			return b
		})},
		{"last_blocklen_65", cloneMut(validLast, func(b []byte) []byte {
			binary.LittleEndian.PutUint32(b[56+104:56+108], 65)
			return b
		})},
		{"last_flags_chunk_instead_of_parent", cloneMut(validLast, func(b []byte) []byte {
			binary.LittleEndian.PutUint32(b[56+108:56+112], core.FlagChunkStart|core.FlagChunkEnd)
			return b
		})},
		{"last_flags_parent_and_chunkstart", cloneMut(validLast, func(b []byte) []byte {
			binary.LittleEndian.PutUint32(b[56+108:56+112], core.FlagParent|core.FlagChunkStart)
			return b
		})},
		{"last_flags_missing_parent", cloneMut(validLast, func(b []byte) []byte {
			binary.LittleEndian.PutUint32(b[56+108:56+112], 0)
			return b
		})},
		{"invalid_flags_all_bits", cloneMut(validStack, func(b []byte) []byte {
			binary.LittleEndian.PutUint32(b[4:8], 0xFFFFFFFF)
			return b
		})},
		{"buflen_65535", cloneMut(validLast, func(b []byte) []byte {
			binary.LittleEndian.PutUint16(b[52:54], 65535)
			return b
		})},
	}

	for _, tc := range badPayloads {
		if err := receiver.UnmarshalBinary(tc.raw); err == nil {
			t.Fatalf("bad payload %q: expected error, got nil", tc.name)
		}
		if !bytes.Equal(receiver.Sum(nil), wantBeforeSum) {
			t.Fatalf("bad payload %q: corrupted receiver Sum", tc.name)
		}
		gotXOF := make([]byte, 128)
		_, _ = io.ReadFull(receiver.XOF(), gotXOF)
		if !bytes.Equal(gotXOF, wantBeforeXOF) {
			t.Fatalf("bad payload %q: corrupted receiver XOF", tc.name)
		}
	}

	// Verify receiver still accepts subsequent writes identically to fresh reference.
	_, _ = receiver.Write([]byte(" after errors"))
	wantFinal := blake3.Sum256([]byte("receiver sentinel payload after errors"))
	if !bytes.Equal(receiver.Sum(nil), wantFinal[:]) {
		t.Fatal("receiver corrupted for subsequent Write after failed UnmarshalBinary calls")
	}
}
