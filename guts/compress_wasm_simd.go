//go:build wasm && goexperiment.simd

package guts

import "simd/archsimd"

var (
	rot16MaskWasm = [16]int8{2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13}
	rot8MaskWasm  = [16]int8{1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12}

	// Byte-swizzle masks for pure SIMD128 4x4 uint32 transpose via i8x16.swizzle.
	// Index 16 is out of range (0..15) so LookupOrZero emits zero bytes cleanly.
	swzEvenLoWasm = [16]int8{0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7, 16, 16, 16, 16}
	swzOddLoWasm  = [16]int8{16, 16, 16, 16, 0, 1, 2, 3, 16, 16, 16, 16, 4, 5, 6, 7}
	swzEvenHiWasm = [16]int8{8, 9, 10, 11, 16, 16, 16, 16, 12, 13, 14, 15, 16, 16, 16, 16}
	swzOddHiWasm  = [16]int8{16, 16, 16, 16, 8, 9, 10, 11, 16, 16, 16, 16, 12, 13, 14, 15}
	swzLo64LWasm  = [16]int8{0, 1, 2, 3, 4, 5, 6, 7, 16, 16, 16, 16, 16, 16, 16, 16}
	swzLo64RWasm  = [16]int8{16, 16, 16, 16, 16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7}
	swzHi64LWasm  = [16]int8{8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 16, 16, 16, 16, 16, 16}
	swzHi64RWasm  = [16]int8{16, 16, 16, 16, 16, 16, 16, 16, 8, 9, 10, 11, 12, 13, 14, 15}
)

func transpose4Wasm(r0, r1, r2, r3 archsimd.Uint32x4) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	b0 := r0.ReshapeToUint8s().BitsToInt8()
	b1 := r1.ReshapeToUint8s().BitsToInt8()
	b2 := r2.ReshapeToUint8s().BitsToInt8()
	b3 := r3.ReshapeToUint8s().BitsToInt8()

	evenLo := archsimd.LoadInt8x16Array(&swzEvenLoWasm)
	oddLo := archsimd.LoadInt8x16Array(&swzOddLoWasm)
	evenHi := archsimd.LoadInt8x16Array(&swzEvenHiWasm)
	oddHi := archsimd.LoadInt8x16Array(&swzOddHiWasm)
	lo64L := archsimd.LoadInt8x16Array(&swzLo64LWasm)
	lo64R := archsimd.LoadInt8x16Array(&swzLo64RWasm)
	hi64L := archsimd.LoadInt8x16Array(&swzHi64LWasm)
	hi64R := archsimd.LoadInt8x16Array(&swzHi64RWasm)

	t0 := b0.LookupOrZero(evenLo).Or(b1.LookupOrZero(oddLo))
	t1 := b0.LookupOrZero(evenHi).Or(b1.LookupOrZero(oddHi))
	t2 := b2.LookupOrZero(evenLo).Or(b3.LookupOrZero(oddLo))
	t3 := b2.LookupOrZero(evenHi).Or(b3.LookupOrZero(oddHi))

	o0 := t0.LookupOrZero(lo64L).Or(t2.LookupOrZero(lo64R)).ToBits().ReshapeToUint32s()
	o1 := t0.LookupOrZero(hi64L).Or(t2.LookupOrZero(hi64R)).ToBits().ReshapeToUint32s()
	o2 := t1.LookupOrZero(lo64L).Or(t3.LookupOrZero(lo64R)).ToBits().ReshapeToUint32s()
	o3 := t1.LookupOrZero(hi64L).Or(t3.LookupOrZero(hi64R)).ToBits().ReshapeToUint32s()
	return o0, o1, o2, o3
}

func g4Wasm(a, b, c, d, mx, my archsimd.Uint32x4, r16, r8 archsimd.Int8x16) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	a = a.Add(mx).Add(b)
	d = d.Xor(a).ReshapeToUint8s().BitsToInt8().LookupOrZero(r16).ToBits().ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c).RotateAllRight(12)
	a = a.Add(my).Add(b)
	d = d.Xor(a).ReshapeToUint8s().BitsToInt8().LookupOrZero(r8).ToBits().ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c).RotateAllRight(7)
	return a, b, c, d
}

// compressChunks4Slices keeps the 7 BLAKE3 rounds unrolled with transposed
// message vectors m0..m15 held directly in v128 locals. Measured under
// wasmtime, an indexed 7-round loop adds 112 linear-memory schedule+message
// loads per block (~20% slower on 16 KiB), whereas register-resident unrolled
// rounds eliminate the 256-byte mv scratch array and gain +15-24% on Sum256.
func compressChunks4Slices(cvs *[4][8]uint32, s0, s1, s2, s3 []byte, key *[8]uint32, counter uint64, flags uint32) {
	b0 := (*[ChunkSize]byte)(s0)
	b1 := (*[ChunkSize]byte)(s1)
	b2 := (*[ChunkSize]byte)(s2)
	b3 := (*[ChunkSize]byte)(s3)

	v0 := archsimd.BroadcastUint32x4(key[0])
	v1 := archsimd.BroadcastUint32x4(key[1])
	v2 := archsimd.BroadcastUint32x4(key[2])
	v3 := archsimd.BroadcastUint32x4(key[3])
	v4 := archsimd.BroadcastUint32x4(key[4])
	v5 := archsimd.BroadcastUint32x4(key[5])
	v6 := archsimd.BroadcastUint32x4(key[6])
	v7 := archsimd.BroadcastUint32x4(key[7])

	ctrLo, ctrHi := counters4(counter)
	r16 := archsimd.LoadInt8x16Array(&rot16MaskWasm)
	r8 := archsimd.LoadInt8x16Array(&rot8MaskWasm)

	for blk := range 16 {
		base := blk * BlockSize
		m0, m1, m2, m3 := transpose4Wasm(
			archsimd.LoadUint8x16(b0[base+0:base+16]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b1[base+0:base+16]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b2[base+0:base+16]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b3[base+0:base+16]).ReshapeToUint32s(),
		)
		m4, m5, m6, m7 := transpose4Wasm(
			archsimd.LoadUint8x16(b0[base+16:base+32]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b1[base+16:base+32]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b2[base+16:base+32]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b3[base+16:base+32]).ReshapeToUint32s(),
		)
		m8, m9, m10, m11 := transpose4Wasm(
			archsimd.LoadUint8x16(b0[base+32:base+48]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b1[base+32:base+48]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b2[base+32:base+48]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b3[base+32:base+48]).ReshapeToUint32s(),
		)
		m12, m13, m14, m15 := transpose4Wasm(
			archsimd.LoadUint8x16(b0[base+48:base+64]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b1[base+48:base+64]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b2[base+48:base+64]).ReshapeToUint32s(),
			archsimd.LoadUint8x16(b3[base+48:base+64]).ReshapeToUint32s(),
		)

		f := flags
		if blk == 0 {
			f |= FlagChunkStart
		}
		if blk == 15 {
			f |= FlagChunkEnd
		}

		v8 := archsimd.LoadUint32x4Array(&iv0Vec4)
		v9 := archsimd.LoadUint32x4Array(&iv1Vec4)
		v10 := archsimd.LoadUint32x4Array(&iv2Vec4)
		v11 := archsimd.LoadUint32x4Array(&iv3Vec4)
		v12 := ctrLo
		v13 := ctrHi
		v14 := archsimd.LoadUint32x4Array(&blockLen4)
		v15 := archsimd.BroadcastUint32x4(f)

		// Round 0
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m0, m1, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m2, m3, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m4, m5, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m6, m7, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m8, m9, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m10, m11, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m12, m13, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m14, m15, r16, r8)

		// Round 1
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m2, m6, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m3, m10, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m7, m0, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m4, m13, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m1, m11, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m12, m5, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m9, m14, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m15, m8, r16, r8)

		// Round 2
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m3, m4, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m10, m12, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m13, m2, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m7, m14, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m6, m5, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m9, m0, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m11, m15, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m8, m1, r16, r8)

		// Round 3
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m10, m7, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m12, m9, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m14, m3, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m13, m15, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m4, m0, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m11, m2, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m5, m8, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m1, m6, r16, r8)

		// Round 4
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m12, m13, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m9, m11, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m15, m10, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m14, m8, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m7, m2, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m5, m3, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m0, m1, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m6, m4, r16, r8)

		// Round 5
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m9, m14, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m11, m5, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m8, m12, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m15, m1, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m13, m3, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m0, m10, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m2, m6, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m4, m7, r16, r8)

		// Round 6
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m11, m15, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m5, m0, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m1, m9, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m8, m6, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m14, m10, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m2, m12, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m3, m4, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m7, m13, r16, r8)

		v0 = v0.Xor(v8)
		v1 = v1.Xor(v9)
		v2 = v2.Xor(v10)
		v3 = v3.Xor(v11)
		v4 = v4.Xor(v12)
		v5 = v5.Xor(v13)
		v6 = v6.Xor(v14)
		v7 = v7.Xor(v15)
	}

	r0, r1, r2, r3 := transpose4Wasm(v0, v1, v2, v3)
	r0.Store(cvs[0][0:4])
	r1.Store(cvs[1][0:4])
	r2.Store(cvs[2][0:4])
	r3.Store(cvs[3][0:4])
	r4, r5, r6, r7 := transpose4Wasm(v4, v5, v6, v7)
	r4.Store(cvs[0][4:8])
	r5.Store(cvs[1][4:8])
	r6.Store(cvs[2][4:8])
	r7.Store(cvs[3][4:8])
}

func compressParents4Out(parents *[4][8]uint32, cvs *[8][8]uint32, key *[8]uint32, flags uint32) {
	m0, m1, m2, m3 := transpose4Wasm(
		archsimd.LoadUint32x4(cvs[0][0:4]),
		archsimd.LoadUint32x4(cvs[2][0:4]),
		archsimd.LoadUint32x4(cvs[4][0:4]),
		archsimd.LoadUint32x4(cvs[6][0:4]),
	)
	m4, m5, m6, m7 := transpose4Wasm(
		archsimd.LoadUint32x4(cvs[0][4:8]),
		archsimd.LoadUint32x4(cvs[2][4:8]),
		archsimd.LoadUint32x4(cvs[4][4:8]),
		archsimd.LoadUint32x4(cvs[6][4:8]),
	)
	m8, m9, m10, m11 := transpose4Wasm(
		archsimd.LoadUint32x4(cvs[1][0:4]),
		archsimd.LoadUint32x4(cvs[3][0:4]),
		archsimd.LoadUint32x4(cvs[5][0:4]),
		archsimd.LoadUint32x4(cvs[7][0:4]),
	)
	m12, m13, m14, m15 := transpose4Wasm(
		archsimd.LoadUint32x4(cvs[1][4:8]),
		archsimd.LoadUint32x4(cvs[3][4:8]),
		archsimd.LoadUint32x4(cvs[5][4:8]),
		archsimd.LoadUint32x4(cvs[7][4:8]),
	)

	v0 := archsimd.BroadcastUint32x4(key[0])
	v1 := archsimd.BroadcastUint32x4(key[1])
	v2 := archsimd.BroadcastUint32x4(key[2])
	v3 := archsimd.BroadcastUint32x4(key[3])
	v4 := archsimd.BroadcastUint32x4(key[4])
	v5 := archsimd.BroadcastUint32x4(key[5])
	v6 := archsimd.BroadcastUint32x4(key[6])
	v7 := archsimd.BroadcastUint32x4(key[7])
	v8 := archsimd.LoadUint32x4Array(&iv0Vec4)
	v9 := archsimd.LoadUint32x4Array(&iv1Vec4)
	v10 := archsimd.LoadUint32x4Array(&iv2Vec4)
	v11 := archsimd.LoadUint32x4Array(&iv3Vec4)
	var v12, v13 archsimd.Uint32x4
	v14 := archsimd.LoadUint32x4Array(&blockLen4)
	v15 := archsimd.BroadcastUint32x4(flags | FlagParent)
	r16 := archsimd.LoadInt8x16Array(&rot16MaskWasm)
	r8 := archsimd.LoadInt8x16Array(&rot8MaskWasm)

	// Round 0
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m0, m1, r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m2, m3, r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m4, m5, r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m6, m7, r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m8, m9, r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m10, m11, r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m12, m13, r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m14, m15, r16, r8)

	// Round 1
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m2, m6, r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m3, m10, r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m7, m0, r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m4, m13, r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m1, m11, r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m12, m5, r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m9, m14, r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m15, m8, r16, r8)

	// Round 2
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m3, m4, r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m10, m12, r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m13, m2, r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m7, m14, r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m6, m5, r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m9, m0, r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m11, m15, r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m8, m1, r16, r8)

	// Round 3
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m10, m7, r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m12, m9, r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m14, m3, r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m13, m15, r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m4, m0, r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m11, m2, r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m5, m8, r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m1, m6, r16, r8)

	// Round 4
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m12, m13, r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m9, m11, r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m15, m10, r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m14, m8, r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m7, m2, r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m5, m3, r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m0, m1, r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m6, m4, r16, r8)

	// Round 5
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m9, m14, r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m11, m5, r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m8, m12, r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m15, m1, r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m13, m3, r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m0, m10, r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m2, m6, r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m4, m7, r16, r8)

	// Round 6
	v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m11, m15, r16, r8)
	v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m5, m0, r16, r8)
	v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m1, m9, r16, r8)
	v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m8, m6, r16, r8)
	v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m14, m10, r16, r8)
	v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m2, m12, r16, r8)
	v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m3, m4, r16, r8)
	v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m7, m13, r16, r8)

	r0, r1, r2, r3 := transpose4Wasm(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
	r0.Store(parents[0][0:4])
	r1.Store(parents[1][0:4])
	r2.Store(parents[2][0:4])
	r3.Store(parents[3][0:4])
	r4, r5, r6, r7 := transpose4Wasm(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
	r4.Store(parents[0][4:8])
	r5.Store(parents[1][4:8])
	r6.Store(parents[2][4:8])
	r7.Store(parents[3][4:8])
}

func compressBlocksRun4(dst []byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32) {
	var mv [16][4]uint32
	for i := range 16 {
		archsimd.BroadcastUint32x4(block[i]).StoreArray(&mv[i])
	}
	cv0 := archsimd.BroadcastUint32x4(cv[0])
	cv1 := archsimd.BroadcastUint32x4(cv[1])
	cv2 := archsimd.BroadcastUint32x4(cv[2])
	cv3 := archsimd.BroadcastUint32x4(cv[3])
	cv4 := archsimd.BroadcastUint32x4(cv[4])
	cv5 := archsimd.BroadcastUint32x4(cv[5])
	cv6 := archsimd.BroadcastUint32x4(cv[6])
	cv7 := archsimd.BroadcastUint32x4(cv[7])
	blVec := archsimd.BroadcastUint32x4(blockLen)
	flVec := archsimd.BroadcastUint32x4(flags)
	r16 := archsimd.LoadInt8x16Array(&rot16MaskWasm)
	r8 := archsimd.LoadInt8x16Array(&rot8MaskWasm)

	for off := 0; off < len(dst); off += 4 * BlockSize {
		out := dst[off : off+4*BlockSize]
		_ = out[255]
		m0 := archsimd.LoadUint32x4Array(&mv[0])
		m1 := archsimd.LoadUint32x4Array(&mv[1])
		m2 := archsimd.LoadUint32x4Array(&mv[2])
		m3 := archsimd.LoadUint32x4Array(&mv[3])
		m4 := archsimd.LoadUint32x4Array(&mv[4])
		m5 := archsimd.LoadUint32x4Array(&mv[5])
		m6 := archsimd.LoadUint32x4Array(&mv[6])
		m7 := archsimd.LoadUint32x4Array(&mv[7])
		m8 := archsimd.LoadUint32x4Array(&mv[8])
		m9 := archsimd.LoadUint32x4Array(&mv[9])
		m10 := archsimd.LoadUint32x4Array(&mv[10])
		m11 := archsimd.LoadUint32x4Array(&mv[11])
		m12 := archsimd.LoadUint32x4Array(&mv[12])
		m13 := archsimd.LoadUint32x4Array(&mv[13])
		m14 := archsimd.LoadUint32x4Array(&mv[14])
		m15 := archsimd.LoadUint32x4Array(&mv[15])
		v0, v1, v2, v3, v4, v5, v6, v7 := cv0, cv1, cv2, cv3, cv4, cv5, cv6, cv7
		v8 := archsimd.LoadUint32x4Array(&iv0Vec4)
		v9 := archsimd.LoadUint32x4Array(&iv1Vec4)
		v10 := archsimd.LoadUint32x4Array(&iv2Vec4)
		v11 := archsimd.LoadUint32x4Array(&iv3Vec4)
		v12, v13 := counters4(counter)
		v14 := blVec
		v15 := flVec

		// Round 0
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m0, m1, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m2, m3, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m4, m5, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m6, m7, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m8, m9, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m10, m11, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m12, m13, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m14, m15, r16, r8)

		// Round 1
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m2, m6, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m3, m10, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m7, m0, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m4, m13, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m1, m11, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m12, m5, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m9, m14, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m15, m8, r16, r8)

		// Round 2
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m3, m4, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m10, m12, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m13, m2, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m7, m14, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m6, m5, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m9, m0, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m11, m15, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m8, m1, r16, r8)

		// Round 3
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m10, m7, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m12, m9, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m14, m3, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m13, m15, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m4, m0, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m11, m2, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m5, m8, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m1, m6, r16, r8)

		// Round 4
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m12, m13, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m9, m11, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m15, m10, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m14, m8, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m7, m2, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m5, m3, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m0, m1, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m6, m4, r16, r8)

		// Round 5
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m9, m14, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m11, m5, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m8, m12, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m15, m1, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m13, m3, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m0, m10, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m2, m6, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m4, m7, r16, r8)

		// Round 6
		v0, v4, v8, v12 = g4Wasm(v0, v4, v8, v12, m11, m15, r16, r8)
		v1, v5, v9, v13 = g4Wasm(v1, v5, v9, v13, m5, m0, r16, r8)
		v2, v6, v10, v14 = g4Wasm(v2, v6, v10, v14, m1, m9, r16, r8)
		v3, v7, v11, v15 = g4Wasm(v3, v7, v11, v15, m8, m6, r16, r8)
		v0, v5, v10, v15 = g4Wasm(v0, v5, v10, v15, m14, m10, r16, r8)
		v1, v6, v11, v12 = g4Wasm(v1, v6, v11, v12, m2, m12, r16, r8)
		v2, v7, v8, v13 = g4Wasm(v2, v7, v8, v13, m3, m4, r16, r8)
		v3, v4, v9, v14 = g4Wasm(v3, v4, v9, v14, m7, m13, r16, r8)

		r0, r1, r2, r3 := transpose4Wasm(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
		r0.ReshapeToUint8s().Store(out[0*64:])
		r1.ReshapeToUint8s().Store(out[1*64:])
		r2.ReshapeToUint8s().Store(out[2*64:])
		r3.ReshapeToUint8s().Store(out[3*64:])
		r0, r1, r2, r3 = transpose4Wasm(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
		r0.ReshapeToUint8s().Store(out[0*64+16:])
		r1.ReshapeToUint8s().Store(out[1*64+16:])
		r2.ReshapeToUint8s().Store(out[2*64+16:])
		r3.ReshapeToUint8s().Store(out[3*64+16:])
		r0, r1, r2, r3 = transpose4Wasm(v8.Xor(cv0), v9.Xor(cv1), v10.Xor(cv2), v11.Xor(cv3))
		r0.ReshapeToUint8s().Store(out[0*64+32:])
		r1.ReshapeToUint8s().Store(out[1*64+32:])
		r2.ReshapeToUint8s().Store(out[2*64+32:])
		r3.ReshapeToUint8s().Store(out[3*64+32:])
		r0, r1, r2, r3 = transpose4Wasm(v12.Xor(cv4), v13.Xor(cv5), v14.Xor(cv6), v15.Xor(cv7))
		r0.ReshapeToUint8s().Store(out[0*64+48:])
		r1.ReshapeToUint8s().Store(out[1*64+48:])
		r2.ReshapeToUint8s().Store(out[2*64+48:])
		r3.ReshapeToUint8s().Store(out[3*64+48:])
		counter += 4
	}
}
