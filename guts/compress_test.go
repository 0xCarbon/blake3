package guts

import (
	"fmt"
	"math/bits"
	"math/rand"
	"testing"
)

// refRoot returns the root node of b, computed serially.
func refRoot(b []byte, key *[8]uint32, counter uint64, flags uint32) Node {
	if len(b) <= ChunkSize {
		return compressChunk(b, key, counter, flags)
	}
	// the left subtree contains the largest power of two chunks that leaves
	// at least one byte for the right subtree
	chunks := uint64(1) << (bits.Len(uint((len(b)-1)/ChunkSize)) - 1)
	l := ChainingValue(refRoot(b[:chunks*ChunkSize], key, counter, flags))
	r := ChainingValue(refRoot(b[chunks*ChunkSize:], key, counter+chunks, flags))
	return ParentNode(l, r, key, flags)
}

func TestCompressBuffer(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	var buf [MaxSIMD * ChunkSize]byte
	r.Read(buf[:])
	var key [8]uint32
	for i := range key {
		key[i] = r.Uint32()
	}
	for _, counter := range []uint64{0, 1<<32 - 1, 1<<64 - MaxSIMD} {
		for chunks := 0; chunks <= MaxSIMD; chunks++ {
			for _, extra := range []int{-1, 0, 1, ChunkSize / 2} {
				buflen := chunks*ChunkSize + extra
				if buflen < 0 || buflen > len(buf) {
					continue
				}
				got := CompressBuffer(&buf, buflen, &key, counter, FlagKeyedHash)
				exp := refRoot(buf[:buflen], &key, counter, FlagKeyedHash)
				if got != exp {
					t.Fatalf("counter %#x, buflen %v:\ngot  %x\nwant %x", counter, buflen, got, exp)
				}
			}
		}
	}
}

func TestCompressBlocks(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	for _, counter := range []uint64{0, 1<<32 - 1, 1<<32 - MaxSIMD/2, 1<<64 - MaxSIMD} {
		n := Node{Counter: counter, BlockLen: uint32(r.Intn(BlockSize + 1)), Flags: uint32(r.Intn(128))}
		for i := range n.CV {
			n.CV[i] = r.Uint32()
		}
		for i := range n.Block {
			n.Block[i] = r.Uint32()
		}
		var got, exp [MaxSIMD * BlockSize]byte
		CompressBlocks(&got, n)
		compressBlocksGeneric(&exp, n)
		if got != exp {
			t.Fatalf("counter %#x:\ngot  %x\nwant %x", counter, got, exp)
		}
	}
}

func TestCompressChunk(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	var chunk [ChunkSize]byte
	r.Read(chunk[:])
	var key [8]uint32
	for i := range key {
		key[i] = r.Uint32()
	}
	for _, counter := range []uint64{0, 1<<32 - 1, 1<<64 - 1} {
		for n := 0; n <= ChunkSize; n++ {
			// compress one block at a time with the generic code
			exp := Node{CV: key, Counter: counter, BlockLen: BlockSize, Flags: FlagKeyedHash | FlagChunkStart}
			rest := chunk[:n]
			for ; len(rest) > BlockSize; rest = rest[BlockSize:] {
				var b [BlockSize]byte
				copy(b[:], rest)
				exp.Block = bytesToWords(&b)
				var out [16]uint32
				compressNodeGeneric(&out, &exp.CV, &exp.Block, exp.Counter, exp.BlockLen, exp.Flags)
				exp.CV = [8]uint32(out[:8])
				exp.Flags &^= FlagChunkStart
			}
			var block [BlockSize]byte
			exp.BlockLen = uint32(copy(block[:], rest))
			exp.Block = bytesToWords(&block)
			exp.Flags |= FlagChunkEnd

			if got := compressChunk(chunk[:n], &key, counter, FlagKeyedHash); got != exp {
				t.Fatalf("counter %#x, length %v:\ngot  %x\nwant %x", counter, n, got, exp)
			}
		}
	}
}

func TestCompressNode(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for _, counter := range []uint64{0, 1, 1<<32 - 1, 1 << 32, 1<<64 - 1} {
		for range 100 {
			n := Node{Counter: counter, BlockLen: uint32(r.Intn(BlockSize + 1)), Flags: uint32(r.Intn(128))}
			for i := range n.CV {
				n.CV[i] = r.Uint32()
			}
			for i := range n.Block {
				n.Block[i] = r.Uint32()
			}
			var exp [16]uint32
			compressNodeGeneric(&exp, &n.CV, &n.Block, n.Counter, n.BlockLen, n.Flags)
			if got := CompressNode(n); got != exp {
				t.Fatalf("counter %#x:\ngot  %x\nwant %x", counter, got, exp)
			}
		}
	}
}

func TestSum256FastPaths(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	var buf [MaxSIMD * ChunkSize]byte
	r.Read(buf[:])

	for n := 0; n <= BlockSize; n++ {
		want := sum256BlockGeneric(buf[:n])
		if got := Sum256Block(buf[:n]); got != want {
			t.Fatalf("Sum256Block(len=%d): got %x, want %x", n, got, want)
		}
		var gotInto [32]byte
		Sum256BlockInto(&gotInto, buf[:n])
		if gotInto != want {
			t.Fatalf("Sum256BlockInto(len=%d): got %x, want %x", n, gotInto, want)
		}
	}

	for _, n := range []int{0, 1, 63, 64, 65, 128, 255, 256, 512, 1023, 1024} {
		want := sum256ChunkGeneric(buf[:n])
		if got := Sum256Chunk(buf[:n]); got != want {
			t.Fatalf("Sum256Chunk(len=%d): got %x, want %x", n, got, want)
		}
		var gotInto [32]byte
		Sum256ChunkInto(&gotInto, buf[:n])
		if gotInto != want {
			t.Fatalf("Sum256ChunkInto(len=%d): got %x, want %x", n, gotInto, want)
		}
	}

	for _, n := range []int{0, 64, 65, 1024, 1025, 2048, 3071, 3072, 4096, 5120, 8192, 9216, 12288, 16383, 16384} {
		ref := refRoot(buf[:n], &IV, 0, 0)
		ref.Flags |= FlagRoot
		want := CVToBytes(ChainingValue(ref))
		if got := Sum256Slice(buf[:n]); got != want {
			t.Fatalf("Sum256Slice(len=%d): got %x, want %x", n, got, want)
		}
		if got := Sum256Node(&ref); got != want {
			t.Fatalf("Sum256Node(len=%d): got %x, want %x", n, got, want)
		}
	}
}

func TestCompressSubtree16(t *testing.T) {
	r := rand.New(rand.NewSource(9))
	var buf [MaxSIMD * ChunkSize]byte
	r.Read(buf[:])

	var lvl0 [2][8]uint32
	var lvl1 [4][8]uint32
	var lvl2 [8][8]uint32
	var lvl3 [MaxSIMD][8]uint32
	gotRoot := CompressSubtree16(&lvl0, &lvl1, &lvl2, &lvl3, buf[:], 11, FlagRoot)

	var ref3 [MaxSIMD][8]uint32
	compressChunksGeneric(&ref3, buf[:], MaxSIMD, &IV, 11, 0)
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
}

func TestCompressSubtree16Combined(t *testing.T) {
	r := rand.New(rand.NewSource(17))
	var raw [MaxSIMD * ChunkSize]byte
	r.Read(raw[:])

	// Build a valid group=0 combined 16-chunk layout with arbitrary parent header bytes
	// (CompressSubtree16Combined only reads the 16 payload chunks at baoCombined16Offsets).
	var enc [BaoCombined16Size]byte
	r.Read(enc[:])
	for i, off := range baoCombined16Offsets {
		copy(enc[off:off+ChunkSize], raw[i*ChunkSize:(i+1)*ChunkSize])
	}

	counters := []uint64{0, 16, 1024, (1 << 32) - 8}
	flagsList := []uint32{0, FlagRoot}
	for _, ctr := range counters {
		for _, flags := range flagsList {
			var want0, got0 [2][8]uint32
			var want1, got1 [4][8]uint32
			var want2, got2 [8][8]uint32
			var want3, got3 [MaxSIMD][8]uint32
			wantRoot := CompressSubtree16(&want0, &want1, &want2, &want3, raw[:], ctr, flags)
			gotRoot := CompressSubtree16Combined(&got0, &got1, &got2, &got3, enc[:], ctr, flags)
			if gotRoot != wantRoot || got0 != want0 || got1 != want1 || got2 != want2 || got3 != want3 {
				t.Fatalf("CompressSubtree16Combined(ctr=%d, flags=%d) mismatch", ctr, flags)
			}
			var def0 [2][8]uint32
			var def1 [4][8]uint32
			var def2 [8][8]uint32
			var def3 [MaxSIMD][8]uint32
			if defRoot := compressSubtree16Default(&def0, &def1, &def2, &def3, raw[:], ctr, flags); defRoot != wantRoot || def0 != want0 || def1 != want1 || def2 != want2 || def3 != want3 {
				t.Fatalf("compressSubtree16Default(ctr=%d, flags=%d) mismatch", ctr, flags)
			}
			if defRoot := compressSubtree16CombinedDefault(&def0, &def1, &def2, &def3, enc[:], ctr, flags); defRoot != wantRoot || def0 != want0 || def1 != want1 || def2 != want2 || def3 != want3 {
				t.Fatalf("compressSubtree16CombinedDefault(ctr=%d, flags=%d) mismatch", ctr, flags)
			}
		}
	}
	if defNode, gotNode := compressBufferFullDefault(&raw, &IV, 16, 0), CompressBuffer(&raw, len(raw), &IV, 16, 0); defNode != gotNode {
		t.Fatal("compressBufferFullDefault mismatch")
	}
}

func TestCompressEigentree(t *testing.T) {
	r := rand.New(rand.NewSource(11))
	var key [8]uint32
	for i := range key {
		key[i] = r.Uint32()
	}
	for _, numBufs := range []int{2, 4, 8, 16, 32} {
		data := make([]byte, numBufs*MaxSIMD*ChunkSize)
		r.Read(data)
		got := ChainingValue(CompressEigentree(data, &key, 32, FlagKeyedHash))
		refCVs := make([][8]uint32, numBufs)
		compressFullBuffersRangeDefault(refCVs, data, &key, 32, FlagKeyedHash)
		want := ChainingValue(MergeEigentree(refCVs, &key, FlagKeyedHash))
		if got != want {
			t.Fatalf("CompressEigentree(numBufs=%d): got %x, want %x", numBufs, got, want)
		}
	}
}

func BenchmarkCompressNode(b *testing.B) {
	n := Node{BlockLen: BlockSize}
	b.SetBytes(BlockSize)
	for b.Loop() {
		n.CV = ChainingValue(n)
	}
}

func BenchmarkCompressBuffer(b *testing.B) {
	var buf [MaxSIMD * ChunkSize]byte
	b.SetBytes(int64(len(buf)))
	for b.Loop() {
		CompressBuffer(&buf, len(buf), &IV, 0, 0)
	}
}

func BenchmarkCompressBlocks(b *testing.B) {
	var out [MaxSIMD * BlockSize]byte
	b.SetBytes(int64(len(out)))
	for b.Loop() {
		CompressBlocks(&out, Node{BlockLen: BlockSize})
	}
}

func BenchmarkCompressChunk(b *testing.B) {
	var buf [MaxSIMD * ChunkSize]byte
	b.SetBytes(ChunkSize)
	for b.Loop() {
		CompressBuffer(&buf, ChunkSize, &IV, 0, 0)
	}
}

func BenchmarkCompressBufferSizes(b *testing.B) {
	var buf [MaxSIMD * ChunkSize]byte
	for _, chunks := range []int{2, 4, 8, 16} {
		size := chunks * ChunkSize
		b.Run(fmt.Sprintf("%02dchunks", chunks), func(b *testing.B) {
			b.SetBytes(int64(size))
			for b.Loop() {
				CompressBuffer(&buf, size, &IV, 0, 0)
			}
		})
	}
}
