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
func sliceGroups(data []byte, group int, off, length uint64) []byte {
	rg := bao.SliceDataRange(uint64(len(data)), group, off, length)
	return data[rg.Offset : rg.Offset+rg.Length]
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
				groups := sliceGroups(data, group, off, length)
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
		for _, outboard := range []bool{false, true} {
			mode := "combined"
			if outboard {
				mode = "outboard"
			}
			for _, size := range []int{65536, 1048576} {
				data := make([]byte, size)
				enc, root := bao.EncodeBuf(data, group, outboard)
				b.Run(fmt.Sprintf("group=%d/%s/%d", group, mode, size), func(b *testing.B) {
					b.ReportAllocs()
					b.SetBytes(int64(size))
					for range b.N {
						var ok bool
						var err error
						if outboard {
							ok, err = bao.Decode(io.Discard, bytes.NewReader(data), bytes.NewReader(enc), group, root)
						} else {
							ok, err = bao.Decode(io.Discard, bytes.NewReader(enc), nil, group, root)
						}
						if err != nil || !ok {
							b.Fatalf("decode failed: ok=%v err=%v", ok, err)
						}
					}
				})
			}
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
	for _, length := range []int{1024, 2048, 4096, 16384} {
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
	for _, size := range []int{1024, 2048, 4096, 65536} {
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

// countingReaderAt counts ReadAt calls and total bytes read.
type countingReaderAt struct {
	r     io.ReaderAt
	calls int
	bytes int64
}

func (c *countingReaderAt) ReadAt(p []byte, off int64) (int, error) {
	n, err := c.r.ReadAt(p, off)
	c.calls++
	c.bytes += int64(n)
	return n, err
}

func fetchProofParents(outboard []byte, ranges []bao.ByteRange) []byte {
	var fetched []byte
	for _, rg := range ranges {
		fetched = append(fetched, outboard[rg.Offset:rg.Offset+rg.Length]...)
	}
	return fetched[8:]
}

func TestExtractSliceAtParityAndProofs(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	// 2 MiB + 19 bytes covers multi-MB, non-power-of-2, and group=0..8.
	full := make([]byte, 2<<20+19)
	r.Read(full)

	sizes := []uint64{
		0, 1, 1023, 1024, 1025,
		2047, 2048, 2049,
		4095, 4096, 4097,
		8191, 8192, 8193,
		16383, 16384, 16385,
		32767, 32768, 32769,
		65535, 65536, 65537,
		uint64(len(full)),
	}

	for group := range 9 {
		groupSize := uint64(1024) << uint(group)
		for _, size := range sizes {
			// For large groups on multi-MB test a subset of small sizes to keep runtime crisp.
			if group >= 5 && size > 65537 && size < uint64(len(full)) {
				continue
			}
			data := full[:size]
			combined, root := bao.EncodeBuf(data, group, false)
			outboard, rootOb := bao.EncodeBuf(data, group, true)
			if root != rootOb {
				t.Fatalf("group=%d size=%d: root mismatch", group, size)
			}

			offsets := []uint64{0, 1, groupSize - 1, groupSize, groupSize + 1, size / 2, size - 1, size}
			for _, off := range offsets {
				if off > size {
					continue
				}
				lengths := []uint64{0, 1, 1024, 2048, 4096, groupSize, 2*groupSize + 3, size - off}
				for _, length := range lengths {
					if length > size-off {
						continue
					}

					// Validate SliceOutboardRanges invariants.
					ranges := bao.SliceOutboardRanges(size, group, off, length)
					if len(ranges) == 0 || ranges[0].Offset != 0 || ranges[0].Length < 8 {
						t.Fatalf("group=%d size=%d [%d,+%d): bad ranges[0]=%v", group, size, off, length, ranges)
					}
					for i := 1; i < len(ranges); i++ {
						prevEnd := ranges[i-1].Offset + ranges[i-1].Length
						if prevEnd >= ranges[i].Offset {
							t.Fatalf("group=%d size=%d [%d,+%d): ranges not strictly sorted/coalesced: %v", group, size, off, length, ranges)
						}
					}

					// Reference slice from ExtractSlice (combined).
					var wantBuf bytes.Buffer
					if err := bao.ExtractSlice(&wantBuf, bytes.NewReader(combined), nil, group, off, length); err != nil {
						t.Fatalf("ExtractSlice combined group=%d size=%d [%d,+%d): %v", group, size, off, length, err)
					}
					want := wantBuf.Bytes()

					// Reference slice from ExtractSlice (outboard).
					dr := bao.SliceDataRange(size, group, off, length)
					var wantObBuf bytes.Buffer
					if err := bao.ExtractSlice(&wantObBuf, bytes.NewReader(data[dr.Offset:dr.Offset+dr.Length]), bytes.NewReader(outboard), group, off, length); err != nil {
						t.Fatalf("ExtractSlice outboard group=%d size=%d [%d,+%d): %v", group, size, off, length, err)
					}
					if !bytes.Equal(wantObBuf.Bytes(), want) {
						t.Fatalf("ExtractSlice combined vs outboard mismatch group=%d size=%d [%d,+%d)", group, size, off, length)
					}

					// ExtractSliceAt combined must match byte-for-byte.
					var gotComb bytes.Buffer
					if err := bao.ExtractSliceAt(&gotComb, bytes.NewReader(combined), nil, size, group, off, length); err != nil {
						t.Fatalf("ExtractSliceAt combined group=%d size=%d [%d,+%d): %v", group, size, off, length, err)
					}
					if !bytes.Equal(gotComb.Bytes(), want) {
						t.Fatalf("ExtractSliceAt combined mismatch group=%d size=%d [%d,+%d): got %d B want %d B", group, size, off, length, gotComb.Len(), len(want))
					}

					// ExtractSliceAt outboard must match byte-for-byte.
					var gotOb bytes.Buffer
					if err := bao.ExtractSliceAt(&gotOb, bytes.NewReader(data), bytes.NewReader(outboard), size, group, off, length); err != nil {
						t.Fatalf("ExtractSliceAt outboard group=%d size=%d [%d,+%d): %v", group, size, off, length, err)
					}
					if !bytes.Equal(gotOb.Bytes(), want) {
						t.Fatalf("ExtractSliceAt outboard mismatch group=%d size=%d [%d,+%d): got %d B want %d B", group, size, off, length, gotOb.Len(), len(want))
					}

					// VerifySlice, VerifySliceAppend, and DecodeSlice must all accept and match.
					got, ok := bao.VerifySlice(want, group, off, length, root)
					if !ok || !bytes.Equal(got, data[off:off+length]) {
						t.Fatalf("VerifySlice failed group=%d size=%d [%d,+%d): ok=%v len=%d", group, size, off, length, ok, len(got))
					}
					var decBuf bytes.Buffer
					if okD, err := bao.DecodeSlice(&decBuf, bytes.NewReader(want), group, off, length, root); err != nil || !okD || !bytes.Equal(decBuf.Bytes(), data[off:off+length]) {
						t.Fatalf("DecodeSlice failed group=%d size=%d [%d,+%d): ok=%v err=%v", group, size, off, length, okD, err)
					}

					// VerifyChunkWithProof over SliceOutboardRanges + SliceDataRange.
					proofParents := fetchProofParents(outboard, ranges)
					chunks := data[dr.Offset : dr.Offset+dr.Length]
					if !bao.VerifyChunkWithProof(chunks, proofParents, size, group, dr.Offset, root) {
						t.Fatalf("VerifyChunkWithProof failed group=%d size=%d [%d,+%d) dr=%+v", group, size, off, length, dr)
					}
					if !bao.VerifyChunk(chunks, outboard, group, dr.Offset, root) {
						t.Fatalf("VerifyChunk failed group=%d size=%d [%d,+%d) dr=%+v", group, size, off, length, dr)
					}
				}
			}
		}
	}
}

func TestExtractSliceAtLogNIO64MiB(t *testing.T) {
	// 64 MiB object: verify a 4 KiB slice near the end reads < 4 KiB from
	// outboard with 1 ReadAt per coalesced range (not 64 MiB / 4 MiB).
	const size = 64 << 20
	data := make([]byte, size)
	// Fill non-zero deterministic pattern without spending long in XOF.
	for i := 0; i < len(data); i += 1024 {
		binary.LittleEndian.PutUint64(data[i:], uint64(i))
	}
	outboard, root := bao.EncodeBuf(data, 0, true)

	const off = size - 8*1024 // near end of 64 MiB object
	const length = 4096

	ranges := bao.SliceOutboardRanges(size, 0, off, length)
	dr := bao.SliceDataRange(size, 0, off, length)
	if dr.Offset != off || dr.Length != length {
		t.Fatalf("unexpected SliceDataRange: %+v", dr)
	}

	var plannedBytes uint64
	for _, rg := range ranges {
		plannedBytes += rg.Length
	}
	if plannedBytes >= 4096 {
		t.Fatalf("planned outboard bytes = %d, want < 4096 for 4 KiB slice in 64 MiB object", plannedBytes)
	}

	cData := &countingReaderAt{r: bytes.NewReader(data)}
	cOb := &countingReaderAt{r: bytes.NewReader(outboard)}
	var sliceBuf bytes.Buffer
	if err := bao.ExtractSliceAt(&sliceBuf, cData, cOb, size, 0, off, length); err != nil {
		t.Fatalf("ExtractSliceAt(64MiB): %v", err)
	}

	if cOb.bytes != int64(plannedBytes) {
		t.Fatalf("outboard bytes read = %d, want exact planned %d", cOb.bytes, plannedBytes)
	}
	if cOb.bytes >= 4096 {
		t.Fatalf("outboard bytes read = %d, want < 4096", cOb.bytes)
	}
	if cOb.calls != len(ranges) {
		t.Fatalf("outboard ReadAt calls = %d, want 1 per coalesced range (%d)", cOb.calls, len(ranges))
	}
	if cData.bytes != length || cData.calls != 1 {
		t.Fatalf("data reads = %d bytes in %d calls, want %d bytes in 1 call", cData.bytes, cData.calls, length)
	}

	// Verify the extracted slice and sparse VerifyChunkWithProof.
	got, ok := bao.VerifySlice(sliceBuf.Bytes(), 0, off, length, root)
	if !ok || !bytes.Equal(got, data[off:off+length]) {
		t.Fatalf("VerifySlice(64MiB) failed: ok=%v", ok)
	}
	proofParents := fetchProofParents(outboard, ranges)
	if !bao.VerifyChunkWithProof(data[off:off+length], proofParents, size, 0, off, root) {
		t.Fatal("VerifyChunkWithProof(64MiB) failed")
	}
}

func TestSecurityHardening(t *testing.T) {
	// 1. Wrong root MUST be rejected on empty file (dataLen == 0) and
	//    zero-length slices (dataLen > 0, length == 0) at start, mid, and EOF.
	emptyComb, emptyRoot := bao.EncodeBuf(nil, 0, false)
	emptyOb, _ := bao.EncodeBuf(nil, 0, true)
	badEmptyRoot := emptyRoot
	badEmptyRoot[0] ^= 1

	if bao.VerifyBuf(emptyComb, nil, 0, badEmptyRoot) {
		t.Fatal("VerifyBuf accepted wrong root on empty combined")
	}
	if bao.VerifyBuf(nil, emptyOb, 0, badEmptyRoot) {
		t.Fatal("VerifyBuf accepted wrong root on empty outboard")
	}
	if _, ok := bao.VerifySlice(emptyComb, 0, 0, 0, badEmptyRoot); ok {
		t.Fatal("VerifySlice accepted wrong root on empty file")
	}
	if _, ok := bao.VerifySliceAppend(nil, emptyComb, 0, 0, 0, badEmptyRoot); ok {
		t.Fatal("VerifySliceAppend accepted wrong root on empty file")
	}
	if ok, err := bao.DecodeSlice(io.Discard, bytes.NewReader(emptyComb), 0, 0, 0, badEmptyRoot); ok || err != nil {
		t.Fatalf("DecodeSlice on empty wrong root: ok=%v err=%v", ok, err)
	}
	if bao.VerifyChunk(nil, emptyOb, 0, 0, badEmptyRoot) {
		t.Fatal("VerifyChunk accepted wrong root on empty file")
	}
	if !bao.VerifyChunk(nil, emptyOb, 0, 0, emptyRoot) {
		t.Fatal("VerifyChunk rejected valid empty file")
	}
	if bao.VerifyChunkWithProof(nil, nil, 0, 0, 0, badEmptyRoot) {
		t.Fatal("VerifyChunkWithProof accepted wrong root on empty file")
	}
	if !bao.VerifyChunkWithProof(nil, nil, 0, 0, 0, emptyRoot) {
		t.Fatal("VerifyChunkWithProof rejected valid empty file")
	}
	// Trailing bytes on empty file must be rejected.
	if _, ok := bao.VerifySliceAppend(nil, append(bytes.Clone(emptyComb), 0), 0, 0, 0, emptyRoot); ok {
		t.Fatal("VerifySliceAppend accepted trailing byte on empty file")
	}
	if bao.VerifyChunk(nil, append(bytes.Clone(emptyOb), 0), 0, 0, emptyRoot) {
		t.Fatal("VerifyChunk accepted trailing byte on empty file")
	}
	if bao.VerifyChunkWithProof(nil, make([]byte, 64), 0, 0, 0, emptyRoot) {
		t.Fatal("VerifyChunkWithProof accepted trailing parent on empty file")
	}

	// Non-empty file, length == 0 slices at start, middle, and EOF.
	data := make([]byte, 8192+123)
	blake3.New(0, nil).XOF().Read(data)
	comb, root := bao.EncodeBuf(data, 0, false)
	ob, _ := bao.EncodeBuf(data, 0, true)
	badRoot := root
	badRoot[31] ^= 0x80

	for _, off := range []uint64{0, 17, 4096, uint64(len(data)) - 1, uint64(len(data))} {
		var sb bytes.Buffer
		if err := bao.ExtractSliceAt(&sb, bytes.NewReader(data), bytes.NewReader(ob), uint64(len(data)), 0, off, 0); err != nil {
			t.Fatalf("ExtractSliceAt(off=%d, len=0): %v", off, err)
		}
		slice := sb.Bytes()
		// Must succeed with correct root and emit 0 bytes.
		if got, ok := bao.VerifySlice(slice, 0, off, 0, root); !ok || len(got) != 0 {
			t.Fatalf("VerifySlice(off=%d, len=0) valid failed: ok=%v len=%d", off, ok, len(got))
		}
		// Must REJECT wrong root!
		if _, ok := bao.VerifySlice(slice, 0, off, 0, badRoot); ok {
			t.Fatalf("VerifySlice(off=%d, len=0) accepted wrong root", off)
		}
		if _, ok := bao.VerifySliceAppend(nil, slice, 0, off, 0, badRoot); ok {
			t.Fatalf("VerifySliceAppend(off=%d, len=0) accepted wrong root", off)
		}
		if ok, err := bao.DecodeSlice(io.Discard, bytes.NewReader(slice), 0, off, 0, badRoot); ok || err != nil {
			t.Fatalf("DecodeSlice(off=%d, len=0) wrong root: ok=%v err=%v", off, ok, err)
		}
		// Also reject bare 8-byte header with length == 0 for non-empty file!
		if _, ok := bao.VerifySlice(comb[:8], 0, off, 0, root); ok {
			t.Fatalf("VerifySlice(off=%d, len=0) accepted bare 8-byte header", off)
		}
		if ok, _ := bao.DecodeSlice(io.Discard, bytes.NewReader(comb[:8]), 0, off, 0, root); ok {
			t.Fatalf("DecodeSlice(off=%d, len=0) accepted bare 8-byte header", off)
		}
		// VerifyChunk / VerifyChunkWithProof must reject empty chunks for non-empty file.
		if bao.VerifyChunk(nil, ob, 0, off, badRoot) || bao.VerifyChunk(nil, ob, 0, off, root) {
			t.Fatalf("VerifyChunk(off=%d) accepted empty chunks on non-empty file", off)
		}
		if bao.VerifyChunkWithProof(nil, nil, uint64(len(data)), 0, off, badRoot) || bao.VerifyChunkWithProof(nil, nil, uint64(len(data)), 0, off, root) {
			t.Fatalf("VerifyChunkWithProof(off=%d) accepted empty chunks on non-empty file", off)
		}
	}

	// 2. Adversarial uint64-wrapping 8-byte headers (must reject cleanly without panic/OOM).
	// Specifically include the combined wraparound header where (groups-1)*64 + dataLen wraps mod 2^64.
	const combinedWrapGroups = uint64(16954728193669498) // ~2^64 / 1088
	const combinedWrapLen = combinedWrapGroups * 1024
	adversarialLens := []uint64{
		math.MaxUint64,
		math.MaxUint64 - 1,
		math.MaxUint64 - 63,
		math.MaxUint64 - 1022,
		math.MaxUint64 - 1023,
		1 << 63,
		(1 << 63) + 1024,
		combinedWrapLen,
		combinedWrapLen + 64,
		combinedWrapLen - 1024,
	}
	for _, advLen := range adversarialLens {
		var hdr [8]byte
		binary.LittleEndian.PutUint64(hdr[:], advLen)
		if bao.VerifyBuf(hdr[:], nil, 0, root) {
			t.Fatalf("VerifyBuf combined accepted adversarial len %d", advLen)
		}
		if bao.VerifyBuf(nil, hdr[:], 0, root) {
			t.Fatalf("VerifyBuf outboard accepted adversarial len %d", advLen)
		}
		if bao.VerifyChunk(data[:1024], hdr[:], 0, 0, root) {
			t.Fatalf("VerifyChunk accepted adversarial len %d", advLen)
		}
		if _, ok := bao.VerifySlice(hdr[:], 0, 0, 0, root); ok {
			t.Fatalf("VerifySlice accepted adversarial len %d", advLen)
		}
		if _, ok := bao.VerifySliceAppend(nil, hdr[:], 0, 0, 1024, root); ok {
			t.Fatalf("VerifySliceAppend accepted adversarial len %d", advLen)
		}
		if ok, _ := bao.DecodeSlice(io.Discard, bytes.NewReader(hdr[:]), 0, 0, 0, root); ok {
			t.Fatalf("DecodeSlice accepted adversarial len %d", advLen)
		}
		if err := bao.ExtractSlice(io.Discard, bytes.NewReader(hdr[:]), nil, 0, 0, 0); err == nil {
			t.Fatalf("ExtractSlice accepted adversarial len %d", advLen)
		}
		if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(hdr[:]), nil, advLen, 0, 0, 0); err == nil {
			t.Fatalf("ExtractSliceAt accepted adversarial len %d", advLen)
		}
	}

	// 3. Group alignment enforcement in VerifyChunk & VerifyChunkWithProof.
	ranges0 := bao.SliceOutboardRanges(uint64(len(data)), 0, 0, 1024)
	proof0 := fetchProofParents(ob, ranges0)
	// Unaligned offset (512).
	if bao.VerifyChunk(data[512:1536], ob, 0, 512, root) {
		t.Fatal("VerifyChunk accepted unaligned offset")
	}
	if bao.VerifyChunkWithProof(data[512:1536], proof0, uint64(len(data)), 0, 512, root) {
		t.Fatal("VerifyChunkWithProof accepted unaligned offset")
	}
	// Partial chunk length (500 bytes, not at EOF).
	if bao.VerifyChunk(data[:500], ob, 0, 0, root) {
		t.Fatal("VerifyChunk accepted partial non-EOF chunk")
	}
	if bao.VerifyChunkWithProof(data[:500], proof0, uint64(len(data)), 0, 0, root) {
		t.Fatal("VerifyChunkWithProof accepted partial non-EOF chunk")
	}
	// Trailing garbage in proofParents.
	if bao.VerifyChunkWithProof(data[:1024], append(bytes.Clone(proof0), make([]byte, 64)...), uint64(len(data)), 0, 0, root) {
		t.Fatal("VerifyChunkWithProof accepted trailing proofParents")
	}
	// Wrong header in ExtractSliceAt.
	if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(data), bytes.NewReader(ob), uint64(len(data))-1, 0, 0, 1024); err == nil {
		t.Fatal("ExtractSliceAt accepted mismatched dataLen header")
	}

	// 4. Invalid group bounds (< 0 or > 53) must never panic.
	for _, badGroup := range []int{math.MinInt, -1, -100, 54, 64, 1000} {
		if bao.VerifyBuf(comb, nil, badGroup, root) {
			t.Fatalf("VerifyBuf accepted bad group %d", badGroup)
		}
		if _, ok := bao.VerifySlice(comb, badGroup, 0, 10, root); ok {
			t.Fatalf("VerifySlice accepted bad group %d", badGroup)
		}
		if bao.VerifyChunk(data[:1024], ob, badGroup, 0, root) {
			t.Fatalf("VerifyChunk accepted bad group %d", badGroup)
		}
		if bao.VerifyChunkWithProof(data[:1024], proof0, uint64(len(data)), badGroup, 0, root) {
			t.Fatalf("VerifyChunkWithProof accepted bad group %d", badGroup)
		}
		if _, err := bao.Encode(&sliceWriterAt{make([]byte, 16)}, bytes.NewReader(data[:16]), 16, badGroup, true); err == nil {
			t.Fatalf("Encode accepted bad group %d", badGroup)
		}
		if ok, err := bao.Decode(io.Discard, bytes.NewReader(comb), nil, badGroup, root); ok || err == nil {
			t.Fatalf("Decode accepted bad group %d", badGroup)
		}
		if err := bao.ExtractSlice(io.Discard, bytes.NewReader(comb), nil, badGroup, 0, 10); err == nil {
			t.Fatalf("ExtractSlice accepted bad group %d", badGroup)
		}
		if err := bao.ExtractSliceAt(io.Discard, bytes.NewReader(comb), nil, uint64(len(data)), badGroup, 0, 10); err == nil {
			t.Fatalf("ExtractSliceAt accepted bad group %d", badGroup)
		}
		if ok, err := bao.DecodeSlice(io.Discard, bytes.NewReader(comb), badGroup, 0, 10, root); ok || err == nil {
			t.Fatalf("DecodeSlice accepted bad group %d", badGroup)
		}
		if rg := bao.SliceDataRange(uint64(len(data)), badGroup, 0, 10); rg != (bao.ByteRange{}) {
			t.Fatalf("SliceDataRange accepted bad group %d: %+v", badGroup, rg)
		}
		if rgs := bao.SliceOutboardRanges(uint64(len(data)), badGroup, 0, 10); len(rgs) != 0 {
			t.Fatalf("SliceOutboardRanges accepted bad group %d: %v", badGroup, rgs)
		}
	}
}

func TestOutboardDecodeSubtree16CorruptionAndTruncation(t *testing.T) {
	// 32 KiB = two 16-chunk group=0 subtrees after 8 B header + 64 B root parent.
	subData := make([]byte, 32*1024)
	blake3.New(0, nil).XOF().Read(subData)
	ob, root := bao.EncodeBuf(subData, 0, true)

	const sub1ObOff = 8 + 64
	const sub2ObOff = sub1ObOff + 15*64

	// Corrupt chunk 3 in data: chunks 0..2 (3 KiB) must be emitted, then fail.
	badData3 := bytes.Clone(subData)
	badData3[3*1024+17] ^= 0x40
	var out bytes.Buffer
	ok, err := bao.Decode(&out, bytes.NewReader(badData3), bytes.NewReader(ob), 0, root)
	if err != nil || ok {
		t.Fatalf("outboard corrupt chunk 3: got ok=%v err=%v", ok, err)
	}
	if out.Len() != 3*1024 || !bytes.Equal(out.Bytes(), subData[:3*1024]) {
		t.Fatalf("outboard corrupt chunk 3: wrote %d B, want 3072", out.Len())
	}

	// Corrupt parent (2,3) in outboard (index 4 inside subtree 1): chunks 0..1 (2 KiB) emitted.
	badParent23 := bytes.Clone(ob)
	badParent23[sub1ObOff+4*64+5] ^= 0x01
	out.Reset()
	ok, err = bao.Decode(&out, bytes.NewReader(subData), bytes.NewReader(badParent23), 0, root)
	if err != nil || ok {
		t.Fatalf("outboard corrupt parent (2,3): got ok=%v err=%v", ok, err)
	}
	if out.Len() != 2*1024 || !bytes.Equal(out.Bytes(), subData[:2*1024]) {
		t.Fatalf("outboard corrupt parent (2,3): wrote %d B, want 2048", out.Len())
	}

	// Outboard truncations in subtree 2 (after 16 KiB emitted).
	obTruncs := []struct {
		name    string
		cutAt   int
		wantLen int
		wantErr error
	}{
		{"ob_sub2_empty", sub2ObOff, 16 * 1024, io.EOF},
		{"ob_sub2_mid_p0", sub2ObOff + 31, 16 * 1024, io.ErrUnexpectedEOF},
		{"ob_sub2_after_p0", sub2ObOff + 64, 16 * 1024, io.EOF},
		{"ob_sub2_after_4p", sub2ObOff + 4*64, 18 * 1024, io.EOF},
		{"ob_sub2_mid_p4", sub2ObOff + 4*64 + 10, 18 * 1024, io.ErrUnexpectedEOF},
	}
	for _, tc := range obTruncs {
		out.Reset()
		ok, err := bao.Decode(&out, bytes.NewReader(subData), bytes.NewReader(ob[:tc.cutAt]), 0, root)
		if ok || !errors.Is(err, tc.wantErr) {
			t.Fatalf("%s: got ok=%v err=%v, want ok=false err=%v", tc.name, ok, err, tc.wantErr)
		}
		if out.Len() != tc.wantLen || !bytes.Equal(out.Bytes(), subData[:tc.wantLen]) {
			t.Fatalf("%s: wrote %d B, want %d", tc.name, out.Len(), tc.wantLen)
		}
	}

	// Data truncations in subtree 2 with full outboard.
	dataTruncs := []struct {
		name    string
		cutAt   int
		wantLen int
		wantErr error
	}{
		{"data_sub2_empty", 16 * 1024, 16 * 1024, io.EOF},
		{"data_sub2_mid_c0", 16*1024 + 500, 16 * 1024, io.ErrUnexpectedEOF},
		{"data_sub2_after_c0", 17 * 1024, 17 * 1024, io.EOF},
		{"data_sub2_mid_c1", 17*1024 + 10, 17 * 1024, io.ErrUnexpectedEOF},
	}
	for _, tc := range dataTruncs {
		out.Reset()
		ok, err := bao.Decode(&out, bytes.NewReader(subData[:tc.cutAt]), bytes.NewReader(ob), 0, root)
		if ok || !errors.Is(err, tc.wantErr) {
			t.Fatalf("%s: got ok=%v err=%v, want ok=false err=%v", tc.name, ok, err, tc.wantErr)
		}
		if out.Len() != tc.wantLen || !bytes.Equal(out.Bytes(), subData[:tc.wantLen]) {
			t.Fatalf("%s: wrote %d B, want %d", tc.name, out.Len(), tc.wantLen)
		}
	}
}

func TestZeroAllocSliceAtAndVerifyChunk(t *testing.T) {
	if testing.Short() || raceEnabled {
		return
	}
	data := make([]byte, 1<<20)
	blake3.New(0, nil).XOF().Read(data)
	outboard, root := bao.EncodeBuf(data, 0, true)
	combined, _ := bao.EncodeBuf(data, 0, false)

	const off = 512 * 1024
	const length = 4096

	var rangeBuf [128]bao.ByteRange
	if n := testing.AllocsPerRun(50, func() {
		_ = bao.SliceOutboardRangesAppend(rangeBuf[:0], uint64(len(data)), 0, off, length)
	}); n != 0 {
		t.Fatalf("SliceOutboardRangesAppend: got %v allocs/op, want 0", n)
	}

	ranges := bao.SliceOutboardRangesAppend(rangeBuf[:0], uint64(len(data)), 0, off, length)
	proofParents := fetchProofParents(outboard, ranges)
	chunks := data[off : off+length]

	if n := testing.AllocsPerRun(50, func() {
		if !bao.VerifyChunk(chunks, outboard, 0, off, root) {
			t.Fatal("VerifyChunk failed")
		}
	}); n != 0 {
		t.Fatalf("VerifyChunk(4KiB): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(50, func() {
		if !bao.VerifyChunkWithProof(chunks, proofParents, uint64(len(data)), 0, off, root) {
			t.Fatal("VerifyChunkWithProof failed")
		}
	}); n != 0 {
		t.Fatalf("VerifyChunkWithProof(4KiB): got %v allocs/op, want 0", n)
	}

	dataR := bytes.NewReader(data)
	obR := bytes.NewReader(outboard)
	combR := bytes.NewReader(combined)
	if n := testing.AllocsPerRun(50, func() {
		if err := bao.ExtractSliceAt(io.Discard, dataR, obR, uint64(len(data)), 0, off, length); err != nil {
			t.Fatal(err)
		}
	}); n != 0 {
		t.Fatalf("ExtractSliceAt(outboard, 4KiB): got %v allocs/op, want 0", n)
	}
	if n := testing.AllocsPerRun(50, func() {
		if err := bao.ExtractSliceAt(io.Discard, combR, nil, uint64(len(data)), 0, off, length); err != nil {
			t.Fatal(err)
		}
	}); n != 0 {
		t.Fatalf("ExtractSliceAt(combined, 4KiB): got %v allocs/op, want 0", n)
	}
}

func BenchmarkExtractSliceAt(b *testing.B) {
	data := make([]byte, 16<<20)
	off := uint64(len(data) / 2)
	const length = 4096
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

	b.Run("outboard/bytes/4KiB", func(b *testing.B) {
		dataR := bytes.NewReader(data)
		obR := bytes.NewReader(outboard)
		b.ReportAllocs()
		b.SetBytes(length)
		for b.Loop() {
			if err := bao.ExtractSliceAt(io.Discard, dataR, obR, uint64(len(data)), 0, off, length); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("outboard/file/4KiB", func(b *testing.B) {
		df := file(b, data)
		obf := file(b, outboard)
		b.ReportAllocs()
		b.SetBytes(length)
		for b.Loop() {
			if err := bao.ExtractSliceAt(io.Discard, df, obf, uint64(len(data)), 0, off, length); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("combined/file/4KiB", func(b *testing.B) {
		cf := file(b, combined)
		b.ReportAllocs()
		b.SetBytes(length)
		for b.Loop() {
			if err := bao.ExtractSliceAt(io.Discard, cf, nil, uint64(len(data)), 0, off, length); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkVerifyChunkWithProof(b *testing.B) {
	data := make([]byte, 1<<20)
	outboard, root := bao.EncodeBuf(data, 0, true)
	off := uint64(len(data) / 2)
	for _, length := range []int{1024, 2048, 4096, 16384, 65536} {
		ranges := bao.SliceOutboardRanges(uint64(len(data)), 0, off, uint64(length))
		proofParents := fetchProofParents(outboard, ranges)
		chunks := data[off : off+uint64(length)]
		b.Run(strconv.Itoa(length), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(length))
			for b.Loop() {
				if !bao.VerifyChunkWithProof(chunks, proofParents, uint64(len(data)), 0, off, root) {
					b.Fatal("VerifyChunkWithProof failed")
				}
			}
		})
	}
}
