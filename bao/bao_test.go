package bao_test

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"strconv"
	"testing"

	"github.com/0xCarbon/blake3"
	"github.com/0xCarbon/blake3/bao"
)

func toHex(data []byte) string { return hex.EncodeToString(data) }

func TestGoldenVectors(t *testing.T) {
	data, err := os.ReadFile("../testdata/vectors.json")
	if err != nil {
		t.Fatal(err)
	}
	goldenInterleaved, err := os.ReadFile("../testdata/bao-golden.bao")
	if err != nil {
		t.Fatal(err)
	}
	goldenOutboard, err := os.ReadFile("../testdata/bao-golden.obao")
	if err != nil {
		t.Fatal(err)
	}

	interleaved, root := bao.EncodeBuf(data, 0, false)
	if toHex(root[:]) != "6654fbd1836b531b25e2782c9cc9b792c80abb36b024f59db5d5f6bd3187ddfe" {
		t.Errorf("bad root: %x", root)
	} else if !bytes.Equal(interleaved, goldenInterleaved) {
		t.Error("bad interleaved encoding")
	}

	outboard, root := bao.EncodeBuf(data, 0, true)
	if toHex(root[:]) != "6654fbd1836b531b25e2782c9cc9b792c80abb36b024f59db5d5f6bd3187ddfe" {
		t.Errorf("bad root: %x", root)
	} else if !bytes.Equal(outboard, goldenOutboard) {
		t.Error("bad outboard encoding")
	}

	// test empty input
	interleaved, root = bao.EncodeBuf(nil, 0, false)
	if toHex(root[:]) != "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262" {
		t.Errorf("bad root: %x", root)
	} else if toHex(interleaved[:]) != "0000000000000000" {
		t.Errorf("bad interleaved encoding: %x", interleaved)
	} else if !bao.VerifyBuf(interleaved, nil, 0, root) {
		t.Error("verify failed")
	}
	outboard, root = bao.EncodeBuf(nil, 0, true)
	if toHex(root[:]) != "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262" {
		t.Errorf("bad root: %x", root)
	} else if toHex(outboard[:]) != "0000000000000000" {
		t.Errorf("bad outboard encoding: %x", outboard)
	} else if !bao.VerifyBuf(nil, outboard, 0, root) {
		t.Error("verify failed")
	}
}

func TestCombinedEncoding(t *testing.T) {
	data := make([]byte, 1<<20)
	blake3.New(0, nil).XOF().Read(data)

	for group := range 10 {
		interleaved, root := bao.EncodeBuf(data, group, false)
		if !bao.VerifyBuf(interleaved, nil, group, root) {
			t.Fatal("verify failed")
		}
		badRoot := root
		badRoot[0] ^= 1
		if bao.VerifyBuf(interleaved, nil, group, badRoot) {
			t.Fatal("verify succeeded with bad root")
		}
		badPrefix := append([]byte(nil), interleaved...)
		badPrefix[0] ^= 1
		if bao.VerifyBuf(badPrefix, nil, group, root) {
			t.Fatal("verify succeeded with bad length prefix")
		}
		badCVs := append([]byte(nil), interleaved...)
		badCVs[8] ^= 1
		if bao.VerifyBuf(badCVs, nil, group, root) {
			t.Fatal("verify succeeded with bad cv data")
		}
		badData := append([]byte(nil), interleaved...)
		badData[len(badData)-1] ^= 1
		if bao.VerifyBuf(badData, nil, group, root) {
			t.Fatal("verify succeeded with bad content")
		}
		extraData := append(append([]byte(nil), interleaved...), 1, 2, 3)
		if bao.VerifyBuf(extraData, nil, group, root) {
			t.Fatal("verify succeeded with extra data")
		}
	}
}

func TestOutboardEncoding(t *testing.T) {
	data := make([]byte, 1<<20)
	blake3.New(0, nil).XOF().Read(data)

	for group := range 10 {
		outboard, root := bao.EncodeBuf(data, group, true)
		if !bao.VerifyBuf(data, outboard, group, root) {
			t.Fatal("verify failed")
		}
		badRoot := root
		badRoot[0] ^= 1
		if bao.VerifyBuf(data, outboard, group, badRoot) {
			t.Fatal("verify succeeded with bad root")
		}
		badPrefix := append([]byte(nil), outboard...)
		badPrefix[0] ^= 1
		if bao.VerifyBuf(data, badPrefix, group, root) {
			t.Fatal("verify succeeded with bad length prefix")
		}
		badCVs := append([]byte(nil), outboard...)
		badCVs[8] ^= 1
		if bao.VerifyBuf(data, badCVs, group, root) {
			t.Fatal("verify succeeded with bad cv data")
		}
	}
}

func TestChunkGroups(t *testing.T) {
	// from https://github.com/n0-computer/abao/blob/9b756ec8097afc782d76f7aec0a5ac9f4b82329a/tests/test_vectors.json
	const group = 4 // 16 KiB
	baoInput := func(n int) (in []byte) {
		for i := uint32(1); len(in) < n; i++ {
			in = binary.LittleEndian.AppendUint32(in, i)
		}
		return in[:n]
	}
	for _, test := range []struct {
		inputLen int
		exp      string
	}{
		{0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"},
		{1, "48fc721fbbc172e0925fa27af1671de225ba927134802998b10a1568a188652b"},
		{1023, "15f8c1ae1049fe7e837186612c8ce732e66835841a4569b71e4ac3e3d3411b90"},
		{1024, "f749c19181983b839cd97fe121cebaf076bc951e8c8e6d64accfedad5951ec22"},
		{1025, "3613596275c4ea790774dedf20835b2daf86cacc892feef6ce720c121572f1f9"},
		{16383, "f0970fbfe2f1c5145fa6aa31833779803d5c53743a8443ed1395218f511834ba"},
		{16384, "b318758645c4467406c829a5f3da7cab00010fccccf4b7c314525cd85e2d0af8"},
		{16385, "12a6a6b0554e7f3eed485f668bfd3b37382a2beee5e7ed5594c4a91c4c70f4aa"},
		{32768, "8008de557073cab60f851191359ad9dc1afe9dc6152668ee01825c56ac5a754e"},
		{49152, "91823357fefc308b57bb85ebed1d1edeba3c355e804dc63fa98fcb82554b1566"},
		{180224, "4742cbae9485ce1b86ab359c1a84e203f819795d018b22a5c70c5c4577dd732e"},
		{212992, "760c549edfe95c734b1d6a9b846d81692ed3ca022b541442949a0e42fe570df2"},
	} {
		input := baoInput(test.inputLen)
		_, root := bao.EncodeBuf(input, group, false)
		if out := hex.EncodeToString(root[:]); out != test.exp {
			t.Errorf("output %v did not match test vector:\n\texpected: %v...\n\t     got: %v...", test.inputLen, test.exp[:10], out[:10])
		}
	}
}

func TestStreamingDecode(t *testing.T) {
	data := make([]byte, 1<<20)
	blake3.New(0, nil).XOF().Read(data)

	enc, root := bao.EncodeBuf(data, 0, false)
	if root != blake3.Sum256(data) {
		t.Fatal("bad root")
	}
	var buf bytes.Buffer
	if ok, err := bao.Decode(&buf, bytes.NewReader(enc), nil, 0, root); err != nil || !ok {
		t.Fatal("decode failed")
	} else if !bytes.Equal(buf.Bytes(), data) {
		t.Fatal("bad decode")
	}

	// corrupt root; nothing should be written to buf
	buf.Reset()
	if ok, err := bao.Decode(&buf, bytes.NewReader(enc), nil, 0, [32]byte{}); err != nil {
		t.Fatal("decode failed")
	} else if ok {
		t.Fatal("decode succeeded with bad root")
	} else if buf.Len() != 0 {
		t.Fatal("buf was written with bad root")
	}

	// corrupt a byte halfway through; buf should only be partially written
	buf.Reset()
	enc[len(enc)/2] ^= 1
	if ok, err := bao.Decode(&buf, bytes.NewReader(enc), nil, 0, root); err != nil {
		t.Fatal("decode failed")
	} else if ok {
		t.Fatal("decode succeeded with bad data")
	} else if !bytes.Equal(buf.Bytes(), data[:buf.Len()]) {
		t.Fatal("invalid data was written to buf")
	}
}

func TestSliceProofs(t *testing.T) {
	data := make([]byte, 1<<20)
	blake3.New(0, nil).XOF().Read(data)

	for _, test := range []struct {
		off, len uint64
	}{
		{0, uint64(len(data))},
		{0, 1024},
		{1024, 1024},
		{0, 10},
		{1020, 10},
		{1030, uint64(len(data) - 1030)},
	} {
		// combined encoding
		{
			enc, root := bao.EncodeBuf(data, 0, false)
			var buf bytes.Buffer
			if err := bao.ExtractSlice(&buf, bytes.NewReader(enc), nil, 0, test.off, test.len); err != nil {
				t.Error(err)
			} else if vdata, ok := bao.VerifySlice(buf.Bytes(), 0, test.off, test.len, root); !ok {
				t.Error("combined verify failed", test)
			} else if !bytes.Equal(vdata, data[test.off:][:test.len]) {
				t.Error("combined bad decode", test, vdata, data[test.off:][:test.len])
			}
		}
		// outboard encoding
		{
			enc, root := bao.EncodeBuf(data, 0, true)
			start, end := (test.off/1024)*1024, ((test.off+test.len+1024-1)/1024)*1024
			if end > uint64(len(data)) {
				end = uint64(len(data))
			}
			var buf bytes.Buffer
			if err := bao.ExtractSlice(&buf, bytes.NewReader(data[start:end]), bytes.NewReader(enc), 0, test.off, test.len); err != nil {
				t.Error(err)
			} else if vdata, ok := bao.VerifySlice(buf.Bytes(), 0, test.off, test.len, root); !ok {
				t.Error("outboard verify failed", test)
			} else if !bytes.Equal(vdata, data[test.off:][:test.len]) {
				t.Error("outboard bad decode", test, vdata, data[test.off:][:test.len])
			}
		}
	}
}

// sequential hides the Seek method of r, so that ExtractSlice reads the whole
// encoding.
type sequential struct{ io.Reader }

// noSeek has a Seek method that always fails, like os.Stdin.
type noSeek struct{ io.Reader }

func (noSeek) Seek(int64, int) (int64, error) { return 0, errors.New("illegal seek") }

// sliceGroups returns the chunk groups of data that ExtractSlice needs from an
// outboard encoding.
func sliceGroups(data []byte, groupSize, off, length uint64) []byte {
	var groups []byte
	for pos := uint64(0); pos < uint64(len(data)); pos += groupSize {
		end := min(pos+groupSize, uint64(len(data)))
		if pos < off+length && off < end {
			groups = append(groups, data[pos:end]...)
		}
	}
	return groups
}

func TestExtractSliceSeek(t *testing.T) {
	// extracting from a seekable encoding must produce the same slice, and
	// leave the encoding at the same position, as reading it sequentially
	r := rand.New(rand.NewSource(1))
	data := make([]byte, 300*1024+7)
	r.Read(data)
	for _, group := range []int{0, 2} {
		groupSize := uint64(1024 << group)
		for _, size := range []uint64{0, 1, 1023, 1024, 1025, 4096, 4097, 9*1024 + 1, 64 * 1024, uint64(len(data))} {
			data := data[:size]
			combined, _ := bao.EncodeBuf(data, group, false)
			outboard, _ := bao.EncodeBuf(data, group, true)
			var ranges [][2]uint64
			for _, off := range []uint64{0, 1, groupSize - 1, groupSize, groupSize + 1, size / 2, size - 1, size} {
				for _, length := range []uint64{0, 1, groupSize, 2*groupSize + 3, size - off} {
					ranges = append(ranges, [2]uint64{off, length})
				}
			}
			for range 20 {
				off := uint64(r.Int63n(int64(size) + 1))
				ranges = append(ranges, [2]uint64{off, uint64(r.Int63n(int64(size-off) + 1))})
			}
			for _, rg := range ranges {
				off, length := rg[0], rg[1]
				if off > size || length > size-off {
					continue
				}
				groups := sliceGroups(data, groupSize, off, length)
				for _, enc := range []struct {
					name           string
					data, outboard []byte
				}{
					{"combined", combined, nil},
					{"outboard", groups, outboard},
				} {
					extract := func(wrap func(io.Reader) io.Reader) ([]byte, int, error) {
						var buf bytes.Buffer
						d, o := bytes.NewReader(enc.data), bytes.NewReader(enc.outboard)
						var err error
						if enc.outboard == nil {
							err = bao.ExtractSlice(&buf, wrap(d), nil, group, off, length)
						} else {
							err = bao.ExtractSlice(&buf, d, wrap(o), group, off, length)
						}
						return buf.Bytes(), d.Len() + o.Len(), err
					}
					want, wantLeft, err := extract(func(r io.Reader) io.Reader { return sequential{r} })
					if err != nil {
						t.Fatal(err)
					}
					for _, w := range []struct {
						name string
						wrap func(io.Reader) io.Reader
					}{
						{"seek", func(r io.Reader) io.Reader { return r }},
						{"failing seek", func(r io.Reader) io.Reader { return noSeek{r} }},
					} {
						got, left, err := extract(w.wrap)
						if err != nil || !bytes.Equal(got, want) || left != wantLeft {
							t.Errorf("%s %s: group %d, size %d, slice [%d, +%d): err %v, slice equal %v, %d bytes left (want %d)",
								enc.name, w.name, group, size, off, length, err, bytes.Equal(got, want), left, wantLeft)
						}
					}
				}
			}
		}
	}
}

func TestExtractSliceSeekTruncated(t *testing.T) {
	// a truncated encoding is still reported when the missing part is skipped
	data := make([]byte, 64*1024)
	combined, _ := bao.EncodeBuf(data, 0, false)
	outboard, _ := bao.EncodeBuf(data, 0, true)
	for _, cut := range []int{1, 64, 1024} {
		if err := bao.ExtractSlice(io.Discard, bytes.NewReader(combined[:len(combined)-cut]), nil, 0, 0, 1024); err == nil {
			t.Error("combined: no error for an encoding missing", cut, "bytes")
		}
		if err := bao.ExtractSlice(io.Discard, bytes.NewReader(data[:1024]), bytes.NewReader(outboard[:len(outboard)-cut]), 0, 0, 1024); err == nil {
			t.Error("outboard: no error for an encoding missing", cut, "bytes")
		}
	}
}

// countingReader counts the bytes read through it.
type countingReader struct {
	*bytes.Reader
	n int
}

func (c *countingReader) Read(p []byte) (int, error) {
	n, err := c.Reader.Read(p)
	c.n += n
	return n, err
}

func TestExtractSliceSeekSkips(t *testing.T) {
	// only the parents on the path to the slice are read: 8 bytes of header,
	// 64 per level (10 levels), and one byte to check the end of each skipped
	// subtree that has parents (all right siblings but the last, a leaf)
	data := make([]byte, 1<<20)
	outboard, _ := bao.EncodeBuf(data, 0, true)
	o := &countingReader{Reader: bytes.NewReader(outboard)}
	if err := bao.ExtractSlice(io.Discard, bytes.NewReader(data[:1024]), o, 0, 0, 1024); err != nil {
		t.Fatal(err)
	} else if want := 8 + 10*64 + 9; o.n != want {
		t.Errorf("read %d bytes of a %d-byte outboard, want %d", o.n, len(outboard), want)
	}
}

func BenchmarkExtractSlice(b *testing.B) {
	// a 1 KiB slice from the middle of a 16 MiB blob
	data := make([]byte, 16<<20)
	off := uint64(len(data) / 2)
	const length = 1024
	combined, _ := bao.EncodeBuf(data, 0, false)
	outboard, _ := bao.EncodeBuf(data, 0, true)
	file := func(b *testing.B, enc []byte) *os.File {
		f, err := os.CreateTemp(b.TempDir(), "bao")
		if err != nil {
			b.Fatal(err)
		}
		b.Cleanup(func() { f.Close() })
		if _, err := f.Write(enc); err != nil {
			b.Fatal(err)
		}
		return f
	}
	b.Run("outboard/bytes", func(b *testing.B) {
		b.ReportAllocs()
		for range b.N {
			bao.ExtractSlice(io.Discard, bytes.NewReader(data[off:][:length]), bytes.NewReader(outboard), 0, off, length)
		}
	})
	b.Run("outboard/file", func(b *testing.B) {
		b.ReportAllocs()
		f := file(b, outboard)
		for range b.N {
			f.Seek(0, io.SeekStart)
			bao.ExtractSlice(io.Discard, bytes.NewReader(data[off:][:length]), f, 0, off, length)
		}
	})
	b.Run("combined/file", func(b *testing.B) {
		b.ReportAllocs()
		f := file(b, combined)
		for range b.N {
			f.Seek(0, io.SeekStart)
			bao.ExtractSlice(io.Discard, f, nil, 0, off, length)
		}
	})
}

func BenchmarkEncodeBuf(b *testing.B) {
	for _, group := range []int{0, 4} {
		for _, outboard := range []bool{false, true} {
			mode := "combined"
			if outboard {
				mode = "outboard"
			}
			for _, size := range []int{1024, 16384, 65536, 1048576} {
				b.Run(fmt.Sprintf("group=%d/%s/%d", group, mode, size), func(b *testing.B) {
					data := make([]byte, size)
					b.ReportAllocs()
					b.SetBytes(int64(size))
					for range b.N {
						bao.EncodeBuf(data, group, outboard)
					}
				})
			}
		}
	}
}

func BenchmarkVerifyBuf(b *testing.B) {
	for _, group := range []int{0, 4} {
		for _, outboard := range []bool{false, true} {
			mode := "combined"
			if outboard {
				mode = "outboard"
			}
			for _, size := range []int{1024, 16384, 65536, 1048576} {
				data := make([]byte, size)
				enc, root := bao.EncodeBuf(data, group, outboard)
				b.Run(fmt.Sprintf("group=%d/%s/%d", group, mode, size), func(b *testing.B) {
					b.ReportAllocs()
					b.SetBytes(int64(size))
					for range b.N {
						var ok bool
						if outboard {
							ok = bao.VerifyBuf(data, enc, group, root)
						} else {
							ok = bao.VerifyBuf(enc, nil, group, root)
						}
						if !ok {
							b.Fatal("verify failed")
						}
					}
				})
			}
		}
	}
}

func BenchmarkDecode(b *testing.B) {
	for _, group := range []int{0, 4} {
		for _, size := range []int{65536, 1048576} {
			data := make([]byte, size)
			enc, root := bao.EncodeBuf(data, group, false)
			b.Run(fmt.Sprintf("group=%d/%d", group, size), func(b *testing.B) {
				b.ReportAllocs()
				b.SetBytes(int64(size))
				for range b.N {
					ok, err := bao.Decode(io.Discard, bytes.NewReader(enc), nil, group, root)
					if err != nil || !ok {
						b.Fatalf("decode failed: ok=%v err=%v", ok, err)
					}
				}
			})
		}
	}
}

func BenchmarkVerifySlice(b *testing.B) {
	data := make([]byte, 1<<20)
	enc, root := bao.EncodeBuf(data, 0, false)
	for _, length := range []uint64{1024, 65536} {
		var sliceBuf bytes.Buffer
		off := uint64(len(data) / 2)
		if err := bao.ExtractSlice(&sliceBuf, bytes.NewReader(enc), nil, 0, off, length); err != nil {
			b.Fatal(err)
		}
		sliceBytes := sliceBuf.Bytes()
		b.Run(strconv.FormatUint(length, 10), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(length))
			for range b.N {
				if _, ok := bao.VerifySlice(sliceBytes, 0, off, length, root); !ok {
					b.Fatal("verify slice failed")
				}
			}
		})
	}
}

func BenchmarkVerifyChunk(b *testing.B) {
	data := make([]byte, 1<<20)
	outboard, root := bao.EncodeBuf(data, 0, true)
	off := uint64(len(data) / 2)
	for _, length := range []int{1024, 16384} {
		chunks := data[off : off+uint64(length)]
		b.Run(strconv.Itoa(length), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(length))
			for range b.N {
				if !bao.VerifyChunk(chunks, outboard, 0, off, root) {
					b.Fatal("verify chunk failed")
				}
			}
		})
	}
}

func TestSizesAndRoundTrip(t *testing.T) {
	r := rand.New(rand.NewSource(42))
	data := make([]byte, 300*1024+13)
	r.Read(data)

	sizes := []int{
		0, 1, 63, 64, 65, 1023, 1024, 1025,
		2047, 2048, 2049, 3072, 4095, 4096, 4097,
		8191, 8192, 8193, 15*1024 + 500, 16383, 16384, 16385,
		17*1024 + 7, 32768, 49152, 65535, 65536, 65537,
		131072, 262144, len(data),
	}
	for _, group := range []int{0, 1, 2, 4} {
		for _, n := range sizes {
			in := data[:n]
			expRoot := blake3.Sum256(in)

			combined, rootC := bao.EncodeBuf(in, group, false)
			if rootC != expRoot {
				t.Fatalf("group=%d len=%d combined root mismatch", group, n)
			}
			if len(combined) != bao.EncodedSize(n, group, false) {
				t.Fatalf("group=%d len=%d combined size=%d want %d", group, n, len(combined), bao.EncodedSize(n, group, false))
			}
			if !bao.VerifyBuf(combined, nil, group, rootC) {
				t.Fatalf("group=%d len=%d combined VerifyBuf failed", group, n)
			}
			var decBuf bytes.Buffer
			if ok, err := bao.Decode(&decBuf, bytes.NewReader(combined), nil, group, rootC); err != nil || !ok {
				t.Fatalf("group=%d len=%d combined Decode failed: ok=%v err=%v", group, n, ok, err)
			}
			if !bytes.Equal(decBuf.Bytes(), in) {
				t.Fatalf("group=%d len=%d combined decoded content mismatch", group, n)
			}

			outboard, rootO := bao.EncodeBuf(in, group, true)
			if rootO != expRoot {
				t.Fatalf("group=%d len=%d outboard root mismatch", group, n)
			}
			if len(outboard) != bao.EncodedSize(n, group, true) {
				t.Fatalf("group=%d len=%d outboard size=%d want %d", group, n, len(outboard), bao.EncodedSize(n, group, true))
			}
			if !bao.VerifyBuf(in, outboard, group, rootO) {
				t.Fatalf("group=%d len=%d outboard VerifyBuf failed", group, n)
			}
			decBuf.Reset()
			if ok, err := bao.Decode(&decBuf, bytes.NewReader(in), bytes.NewReader(outboard), group, rootO); err != nil || !ok {
				t.Fatalf("group=%d len=%d outboard Decode failed: ok=%v err=%v", group, n, ok, err)
			}
			if !bytes.Equal(decBuf.Bytes(), in) {
				t.Fatalf("group=%d len=%d outboard decoded content mismatch", group, n)
			}

			// Verify streaming Encode produces identical bytes to EncodeBuf.
			streamOut := make([]byte, len(combined))
			streamRoot, err := bao.Encode(&sliceWriterAt{streamOut}, bytes.NewReader(in), int64(n), group, false)
			if err != nil || streamRoot != rootC || !bytes.Equal(streamOut, combined) {
				t.Fatalf("group=%d len=%d streaming combined Encode mismatch: err=%v", group, n, err)
			}
			streamOb := make([]byte, len(outboard))
			streamObRoot, err := bao.Encode(&sliceWriterAt{streamOb}, bytes.NewReader(in), int64(n), group, true)
			if err != nil || streamObRoot != rootO || !bytes.Equal(streamOb, outboard) {
				t.Fatalf("group=%d len=%d streaming outboard Encode mismatch: err=%v", group, n, err)
			}
		}
	}
}

type sliceWriterAt struct{ buf []byte }

func (w *sliceWriterAt) WriteAt(p []byte, off int64) (int, error) {
	return copy(w.buf[off:], p), nil
}

func TestVerifyChunk(t *testing.T) {
	data := make([]byte, 100*1024+513)
	blake3.New(0, nil).XOF().Read(data)

	for _, group := range []int{0, 2, 4} {
		groupSize := uint64(1024 << group)
		outboard, root := bao.EncodeBuf(data, group, true)

		// Verify single-group and multi-group chunks at start, middle, and tail.
		offsets := []uint64{0, groupSize, 5 * groupSize, (uint64(len(data)) / groupSize) * groupSize}
		for _, off := range offsets {
			if off >= uint64(len(data)) {
				continue
			}
			for _, groups := range []uint64{1, 3, 16} {
				end := min(off+groups*groupSize, uint64(len(data)))
				chunk := data[off:end]
				if !bao.VerifyChunk(chunk, outboard, group, off, root) {
					t.Fatalf("group=%d off=%d len=%d: VerifyChunk failed", group, off, len(chunk))
				}
				// Corrupt one byte of chunk -> must fail.
				bad := append([]byte(nil), chunk...)
				bad[len(bad)/2] ^= 0x80
				if bao.VerifyChunk(bad, outboard, group, off, root) {
					t.Fatalf("group=%d off=%d len=%d: VerifyChunk accepted corrupted chunk", group, off, len(chunk))
				}
			}
		}
		// Corrupt outboard -> must fail.
		if len(outboard) > 8 {
			badOb := append([]byte(nil), outboard...)
			badOb[8] ^= 1
			if bao.VerifyChunk(data[:groupSize], badOb, group, 0, root) {
				t.Fatalf("group=%d: VerifyChunk accepted corrupted outboard", group)
			}
		}
		// Truncated outboard -> must fail.
		if bao.VerifyChunk(data[:groupSize], outboard[:4], group, 0, root) {
			t.Fatalf("group=%d: VerifyChunk accepted truncated outboard", group)
		}
	}
}

func TestDecodePartialCorruption(t *testing.T) {
	data := make([]byte, 64*1024)
	blake3.New(0, nil).XOF().Read(data)
	enc, root := bao.EncodeBuf(data, 0, false)

	// Corrupt each of several data positions and verify Decode never outputs corrupted bytes.
	for _, pos := range []int{8, 100, len(enc) / 4, len(enc) / 2, len(enc) - 1} {
		bad := append([]byte(nil), enc...)
		bad[pos] ^= 1
		var out bytes.Buffer
		ok, err := bao.Decode(&out, bytes.NewReader(bad), nil, 0, root)
		if err != nil {
			t.Fatalf("pos=%d: unexpected err=%v", pos, err)
		}
		if ok {
			t.Fatalf("pos=%d: Decode succeeded on corrupted input", pos)
		}
		if !bytes.Equal(out.Bytes(), data[:out.Len()]) {
			t.Fatalf("pos=%d: Decode emitted invalid bytes (len=%d)", pos, out.Len())
		}
	}
}

func TestParallelAndDecodeEdgeCases(t *testing.T) {
	maxSize := 2<<20 + 17
	fullData := make([]byte, maxSize)
	blake3.New(0, nil).XOF().Read(fullData)

	sizes := []int{
		128<<10 - 1,
		128 << 10,
		128<<10 + 1,
		256<<10 - 1,
		256<<10 + 1,
		512<<10 + 37,
		1<<20 - 1,
		1 << 20,
		1<<20 + 1,
		maxSize,
	}

	for _, group := range []int{0, 1, 4} {
		for _, n := range sizes {
			in := fullData[:n]
			expRoot := blake3.Sum256(in)

			for _, outboard := range []bool{false, true} {
				enc, root := bao.EncodeBuf(in, group, outboard)
				if root != expRoot {
					t.Fatalf("group=%d outboard=%v len=%d: root mismatch", group, outboard, n)
				}
				if len(enc) != bao.EncodedSize(n, group, outboard) {
					t.Fatalf("group=%d outboard=%v len=%d: encoded size=%d want %d", group, outboard, n, len(enc), bao.EncodedSize(n, group, outboard))
				}

				// Streaming Encode must match parallel EncodeBuf byte-for-byte.
				streamEnc := make([]byte, len(enc))
				streamRoot, err := bao.Encode(&sliceWriterAt{streamEnc}, bytes.NewReader(in), int64(n), group, outboard)
				if err != nil || streamRoot != root || !bytes.Equal(streamEnc, enc) {
					t.Fatalf("group=%d outboard=%v len=%d: streaming Encode mismatch (err=%v)", group, outboard, n, err)
				}

				if outboard {
					if !bao.VerifyBuf(in, enc, group, root) {
						t.Fatalf("group=%d outboard=true len=%d: VerifyBuf failed", group, n)
					}
					// Corrupt data at start, middle, end.
					for _, idx := range []int{0, n / 2, n - 1} {
						badData := append([]byte(nil), in...)
						badData[idx] ^= 0x01
						if bao.VerifyBuf(badData, enc, group, root) {
							t.Fatalf("group=%d outboard=true len=%d: accepted corrupt data at %d", group, n, idx)
						}
					}
					// Corrupt outboard parent hash at start, middle, end.
					for _, idx := range []int{8, len(enc) / 2, len(enc) - 1} {
						badOb := append([]byte(nil), enc...)
						badOb[idx] ^= 0x01
						if bao.VerifyBuf(in, badOb, group, root) {
							t.Fatalf("group=%d outboard=true len=%d: accepted corrupt outboard at %d", group, n, idx)
						}
					}
					var dec bytes.Buffer
					if ok, err := bao.Decode(&dec, bytes.NewReader(in), bytes.NewReader(enc), group, root); err != nil || !ok {
						t.Fatalf("group=%d outboard=true len=%d: Decode failed: ok=%v err=%v", group, n, ok, err)
					} else if !bytes.Equal(dec.Bytes(), in) {
						t.Fatalf("group=%d outboard=true len=%d: Decode output mismatch", group, n)
					}
				} else {
					if !bao.VerifyBuf(enc, nil, group, root) {
						t.Fatalf("group=%d outboard=false len=%d: VerifyBuf failed", group, n)
					}
					// Corrupt combined encoding at start (parent), middle, and end (data).
					for _, idx := range []int{8, len(enc) / 2, len(enc) - 1} {
						badEnc := append([]byte(nil), enc...)
						badEnc[idx] ^= 0x01
						if bao.VerifyBuf(badEnc, nil, group, root) {
							t.Fatalf("group=%d outboard=false len=%d: accepted corrupt combined at %d", group, n, idx)
						}
					}
					var dec bytes.Buffer
					if ok, err := bao.Decode(&dec, bytes.NewReader(enc), nil, group, root); err != nil || !ok {
						t.Fatalf("group=%d outboard=false len=%d: Decode failed: ok=%v err=%v", group, n, ok, err)
					} else if !bytes.Equal(dec.Bytes(), in) {
						t.Fatalf("group=%d outboard=false len=%d: Decode output mismatch", group, n)
					}
				}
			}
		}
	}

	// Test decodeSubtree16Combined corruption and truncation semantics in detail.
	// Use a 32 KiB input (two 16-chunk subtrees after a 64-byte root parent + 8-byte header).
	subData := fullData[:32*1024]
	enc, root := bao.EncodeBuf(subData, 0, false)
	// Offset of second 16-chunk subtree: 8 (header) + 64 (root parent) + (15*64 + 16*1024) = 17416.
	const sub1Off = 8 + 64
	const sub2Off = sub1Off + 15*64 + 16*1024

	// Corrupt chunk 3 (0-indexed) inside subtree 1: chunks 0..2 (3 KiB) must be written, chunk 3 rejected.
	// In pre-order 16-chunk subtree:
	//   [0..255]: 4 parents (depth 0,1,2,3) -> chunk 0 at +256..+1279, chunk 1 at +1280..+2303
	//   [2304..2367]: parent for (2,3) -> chunk 2 at +2368..+3391, chunk 3 at +3392..+4415
	badChunk3 := append([]byte(nil), enc...)
	badChunk3[sub1Off+3392+17] ^= 0x40
	var out bytes.Buffer
	ok, err := bao.Decode(&out, bytes.NewReader(badChunk3), nil, 0, root)
	if err != nil || ok {
		t.Fatalf("corrupt chunk 3: got ok=%v err=%v, want ok=false err=nil", ok, err)
	}
	if out.Len() != 3*1024 || !bytes.Equal(out.Bytes(), subData[:3*1024]) {
		t.Fatalf("corrupt chunk 3: wrote %d bytes (exact prefix=%v), want 3072", out.Len(), bytes.Equal(out.Bytes(), subData[:out.Len()]))
	}

	// Corrupt parent of (2,3) inside subtree 1: chunks 0..1 (2 KiB) must be written, then parent rejected.
	badParent23 := append([]byte(nil), enc...)
	badParent23[sub1Off+2304+5] ^= 0x01
	out.Reset()
	ok, err = bao.Decode(&out, bytes.NewReader(badParent23), nil, 0, root)
	if err != nil || ok {
		t.Fatalf("corrupt parent (2,3): got ok=%v err=%v, want ok=false err=nil", ok, err)
	}
	if out.Len() != 2*1024 || !bytes.Equal(out.Bytes(), subData[:2*1024]) {
		t.Fatalf("corrupt parent (2,3): wrote %d bytes, want 2048", out.Len())
	}

	// Truncations inside subtree 2 (after 16 KiB already verified and emitted).
	truncCases := []struct {
		name    string
		cutAt   int
		wantLen int
		wantErr error
	}{
		{"subtree2_empty", sub2Off, 16 * 1024, io.EOF},
		{"subtree2_mid_parent", sub2Off + 31, 16 * 1024, io.ErrUnexpectedEOF},
		{"subtree2_after_parent0", sub2Off + 64, 16 * 1024, io.EOF},
		{"subtree2_mid_chunk0", sub2Off + 256 + 500, 16 * 1024, io.ErrUnexpectedEOF},
		{"subtree2_after_chunk0", sub2Off + 256 + 1024, 17 * 1024, io.EOF},
		{"subtree2_mid_chunk1", sub2Off + 256 + 1024 + 10, 17 * 1024, io.ErrUnexpectedEOF},
		{"subtree2_after_chunk1", sub2Off + 256 + 2048, 18 * 1024, io.EOF},
	}
	for _, tc := range truncCases {
		out.Reset()
		ok, err := bao.Decode(&out, bytes.NewReader(enc[:tc.cutAt]), nil, 0, root)
		if ok || !errors.Is(err, tc.wantErr) {
			t.Fatalf("%s: got ok=%v err=%v, want ok=false err=%v", tc.name, ok, err, tc.wantErr)
		}
		if out.Len() != tc.wantLen || !bytes.Equal(out.Bytes(), subData[:tc.wantLen]) {
			t.Fatalf("%s: wrote %d bytes (prefix=%v), want %d", tc.name, out.Len(), bytes.Equal(out.Bytes(), subData[:out.Len()]), tc.wantLen)
		}
	}
}

func TestCombinedSubtree16EveryOffsetCorruption(t *testing.T) {
	// 16 KiB = single complete 16-chunk group=0 subtree (17,344 bytes after 8-byte header).
	data := make([]byte, 16*1024)
	blake3.New(0, nil).XOF().Read(data)
	enc, root := bao.EncodeBuf(data, 0, false)

	// Parent offsets inside the 16-chunk combined subtree (plus 8-byte header).
	parentOffsets := []int{0, 64, 128, 192, 2304, 4416, 4480, 6592, 8704, 8768, 8832, 10944, 13056, 13120, 15232}
	for i, off := range parentOffsets {
		bad := append([]byte(nil), enc...)
		bad[8+off+17] ^= 0x80
		if bao.VerifyBuf(bad, nil, 0, root) {
			t.Fatalf("parent[%d] at +%d: VerifyBuf accepted corruption", i, off)
		}
		if _, ok := bao.VerifySlice(bad, 0, 0, uint64(len(data)), root); ok {
			t.Fatalf("parent[%d] at +%d: VerifySlice accepted corruption", i, off)
		}
		var out bytes.Buffer
		if ok, err := bao.Decode(&out, bytes.NewReader(bad), nil, 0, root); err != nil || ok {
			t.Fatalf("parent[%d] at +%d: Decode got ok=%v err=%v", i, off, ok, err)
		}
	}

	// Chunk payload offsets inside the 16-chunk combined subtree (plus 8-byte header).
	chunkOffsets := []int{256, 1280, 2368, 3392, 4544, 5568, 6656, 7680, 8896, 9920, 11008, 12032, 13184, 14208, 15296, 16320}
	for i, off := range chunkOffsets {
		bad := append([]byte(nil), enc...)
		bad[8+off+511] ^= 0x04
		if bao.VerifyBuf(bad, nil, 0, root) {
			t.Fatalf("chunk[%d] at +%d: VerifyBuf accepted corruption", i, off)
		}
		if _, ok := bao.VerifySlice(bad, 0, 0, uint64(len(data)), root); ok {
			t.Fatalf("chunk[%d] at +%d: VerifySlice accepted corruption", i, off)
		}
		var out bytes.Buffer
		if ok, err := bao.Decode(&out, bytes.NewReader(bad), nil, 0, root); err != nil || ok {
			t.Fatalf("chunk[%d] at +%d: Decode got ok=%v err=%v", i, off, ok, err)
		}
	}
}

func TestDynamicWorkStealingLargeAndOverflowBounds(t *testing.T) {
	// 2.5 MiB + 777 B exercises dynamic work-stealing (> procs subtrees on <= 32-core machines).
	data := make([]byte, 5*512*1024+777)
	blake3.New(0, nil).XOF().Read(data)
	wantRoot := blake3.Sum256(data)

	for _, group := range []int{0, 4} {
		for _, outboard := range []bool{false, true} {
			enc, root := bao.EncodeBuf(data, group, outboard)
			if root != wantRoot {
				t.Fatalf("group=%d outboard=%v: root mismatch", group, outboard)
			}
			if outboard {
				if !bao.VerifyBuf(data, enc, group, root) {
					t.Fatalf("group=%d outboard=true: VerifyBuf failed", group)
				}
				bad := append([]byte(nil), data...)
				bad[len(bad)-1] ^= 1
				if bao.VerifyBuf(bad, enc, group, root) {
					t.Fatalf("group=%d outboard=true: accepted corrupt tail", group)
				}
			} else {
				if !bao.VerifyBuf(enc, nil, group, root) {
					t.Fatalf("group=%d outboard=false: VerifyBuf failed", group)
				}
				bad := append([]byte(nil), enc...)
				bad[len(bad)-1] ^= 1
				if bao.VerifyBuf(bad, nil, group, root) {
					t.Fatalf("group=%d outboard=false: accepted corrupt tail", group)
				}
			}
		}
	}

	// Overflow-safe slice bounds validation.
	small := make([]byte, 4096)
	enc, root := bao.EncodeBuf(small, 0, false)
	ob, _ := bao.EncodeBuf(small, 0, true)
	if _, ok := bao.VerifySlice(enc, 0, math.MaxUint64, 1, root); ok {
		t.Fatal("VerifySlice accepted overflowing offset+length")
	}
	if bao.VerifyChunk(small[:1024], ob, 0, math.MaxUint64, root) {
		t.Fatal("VerifyChunk accepted overflowing offset+length")
	}
	if err := bao.ExtractSlice(io.Discard, bytes.NewReader(enc), nil, 0, math.MaxUint64, 1); err == nil {
		t.Fatal("ExtractSlice accepted overflowing offset+length")
	}
	if ok, err := bao.DecodeSlice(io.Discard, bytes.NewReader(enc), 0, math.MaxUint64, 1, root); ok || err == nil {
		t.Fatal("DecodeSlice accepted overflowing offset+length")
	}
}

func TestEncodeAppendVerifySliceAppendAndOptions(t *testing.T) {
	data := make([]byte, 1<<20+777)
	blake3.New(0, nil).XOF().Read(data)

	for _, group := range []int{0, 1, 4} {
		for _, outboard := range []bool{false, true} {
			for _, n := range []int{0, 1024, 16384, 65536, 200000} {
				in := data[:n]
				wantEnc, wantRoot := bao.EncodeBuf(in, group, outboard)

				// Pre-sized empty buffer reuse.
				buf := make([]byte, 0, len(wantEnc))
				gotEnc, gotRoot := bao.EncodeAppend(buf, in, group, outboard)
				if gotRoot != wantRoot || !bytes.Equal(gotEnc, wantEnc) {
					t.Fatalf("EncodeAppend(group=%d outboard=%v len=%d) mismatch", group, outboard, n)
				}

				// Non-empty prefix preservation.
				pref := []byte("prefix:")
				gotPref, gotPrefRoot := bao.EncodeAppend(pref, in, group, outboard)
				if gotPrefRoot != wantRoot || string(gotPref[:7]) != "prefix:" || !bytes.Equal(gotPref[7:], wantEnc) {
					t.Fatalf("EncodeAppend prefixed (group=%d outboard=%v len=%d) mismatch", group, outboard, n)
				}
			}
		}
	}

	// VerifySliceAppend: valid, prefixed, corrupt, and forged length DoS check.
	enc64K, root64K := bao.EncodeBuf(data[:65536], 0, false)
	var sliceBuf bytes.Buffer
	if err := bao.ExtractSlice(&sliceBuf, bytes.NewReader(enc64K), nil, 0, 16384, 32768); err != nil {
		t.Fatal(err)
	}
	sliceBytes := sliceBuf.Bytes()
	dst := make([]byte, 0, 32768+6)
	dst = append(dst, "magic:"...)
	got, ok := bao.VerifySliceAppend(dst, sliceBytes, 0, 16384, 32768, root64K)
	if !ok || string(got[:6]) != "magic:" || !bytes.Equal(got[6:], data[16384:16384+32768]) {
		t.Fatalf("VerifySliceAppend valid mismatch: ok=%v len=%d", ok, len(got))
	}
	// Corruption must fail and return unchanged prefix dst[:6].
	badSlice := append([]byte(nil), sliceBytes...)
	badSlice[len(badSlice)-1] ^= 1
	gotBad, ok := bao.VerifySliceAppend(dst, badSlice, 0, 16384, 32768, root64K)
	if ok || string(gotBad) != "magic:" {
		t.Fatalf("VerifySliceAppend corrupt: ok=%v got=%q", ok, gotBad)
	}
	// Forged huge dataLen / length > len(data)-8 must fail immediately without OOM.
	var forged [8]byte
	binary.LittleEndian.PutUint64(forged[:], 1<<40)
	if _, ok := bao.VerifySliceAppend(nil, forged[:], 0, 0, 1<<32, root64K); ok {
		t.Fatal("VerifySliceAppend accepted forged huge length")
	}

	// Options.MaxThreads parity.
	wantEnc, wantRoot := bao.EncodeBuf(data, 0, false)
	for _, mt := range []int{-1, 0, 1, 2, 4} {
		opts := bao.Options{Group: 0, Outboard: false, MaxThreads: mt}
		gotEnc, gotRoot := opts.EncodeBuf(data)
		if gotRoot != wantRoot || !bytes.Equal(gotEnc, wantEnc) {
			t.Fatalf("Options(MaxThreads=%d).EncodeBuf mismatch", mt)
		}
		if !opts.VerifyBuf(gotEnc, nil, gotRoot) {
			t.Fatalf("Options(MaxThreads=%d).VerifyBuf failed", mt)
		}
	}

	if testing.Short() || raceEnabled {
		return
	}
	// Zero-alloc assertions for append and serial MaxThreads=1 paths.
	encDst := make([]byte, 0, bao.EncodedSize(len(data), 0, false))
	if n := testing.AllocsPerRun(10, func() {
		encDst, _ = bao.EncodeAppend(encDst[:0], data[:65536], 0, false)
	}); n != 0 {
		t.Fatalf("EncodeAppend(64KiB): got %v allocs/op, want 0", n)
	}
	serialOpts := bao.Options{Group: 0, Outboard: false, MaxThreads: 1}
	if n := testing.AllocsPerRun(5, func() {
		encDst, _ = serialOpts.EncodeAppend(encDst[:0], data[:1<<20])
	}); n != 0 {
		t.Fatalf("Options(MaxThreads=1).EncodeAppend(1MiB): got %v allocs/op, want 0", n)
	}
	enc1M, root1M := serialOpts.EncodeBuf(data[:1<<20])
	if n := testing.AllocsPerRun(5, func() {
		if !serialOpts.VerifyBuf(enc1M, nil, root1M) {
			t.Fatal("VerifyBuf failed")
		}
	}); n != 0 {
		t.Fatalf("Options(MaxThreads=1).VerifyBuf(1MiB): got %v allocs/op, want 0", n)
	}
	sliceOut := make([]byte, 0, 32768)
	if n := testing.AllocsPerRun(20, func() {
		var ok bool
		sliceOut, ok = bao.VerifySliceAppend(sliceOut[:0], sliceBytes, 0, 16384, 32768, root64K)
		if !ok {
			t.Fatal("VerifySliceAppend failed")
		}
	}); n != 0 {
		t.Fatalf("VerifySliceAppend(32KiB): got %v allocs/op, want 0", n)
	}
}

func BenchmarkEncodeAppend(b *testing.B) {
	for _, group := range []int{0, 4} {
		for _, outboard := range []bool{false, true} {
			mode := "combined"
			if outboard {
				mode = "outboard"
			}
			for _, size := range []int{16384, 65536, 1 << 20} {
				data := make([]byte, size)
				dst := make([]byte, 0, bao.EncodedSize(size, group, outboard))
				b.Run(fmt.Sprintf("group=%d/%s/%d", group, mode, size), func(b *testing.B) {
					b.SetBytes(int64(size))
					for b.Loop() {
						dst, _ = bao.EncodeAppend(dst[:0], data, group, outboard)
					}
				})
			}
		}
	}
}

func BenchmarkVerifySliceAppend(b *testing.B) {
	data := make([]byte, 1<<20)
	enc, root := bao.EncodeBuf(data, 0, false)
	for _, size := range []int{1024, 65536} {
		var sb bytes.Buffer
		if err := bao.ExtractSlice(&sb, bytes.NewReader(enc), nil, 0, 65536, uint64(size)); err != nil {
			b.Fatal(err)
		}
		slice := sb.Bytes()
		dst := make([]byte, 0, size)
		b.Run(strconv.Itoa(size), func(b *testing.B) {
			b.SetBytes(int64(size))
			for b.Loop() {
				var ok bool
				dst, ok = bao.VerifySliceAppend(dst[:0], slice, 0, 65536, uint64(size), root)
				if !ok {
					b.Fatal("VerifySliceAppend failed")
				}
			}
		})
	}
}
