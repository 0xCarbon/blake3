//go:build arm64 && goexperiment.simd

package guts

import "simd/archsimd"

// msgSchedule4Way holds the BLAKE3 7-round message word permutation table.
// Indexing mv[s[i]&15] inside an explicit 7-round loop breaks Go SSA
// cross-round CSE on mv[0..15], keeping 16 state + 6 rot/shift + 2 ctr = 24
// NEON registers resident with zero stack spills.
var msgSchedule4Way = [7][16]uint8{
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
	{2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
	{3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
	{10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
	{12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
	{9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
	{11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
}

var (
	rot16MaskNEON = [16]uint8{2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13}
	rot8MaskNEON  = [16]uint8{1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12}

	// Pre-loaded shift counts for Uint32x4.Shift (single VUSHL instruction on
	// arm64, avoiding Go 1.27's multi-instruction GP->NEON broadcast sequence
	// emitted for ShiftAllRight / ShiftAllLeft / RotateAllRight).
	shiftR12NEON = [4]int32{-12, -12, -12, -12}
	shiftL20NEON = [4]int32{20, 20, 20, 20}
	shiftR7NEON  = [4]int32{-7, -7, -7, -7}
	shiftL25NEON = [4]int32{25, 25, 25, 25}
)

func transpose4NEON(r0, r1, r2, r3 archsimd.Uint32x4) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	t0 := r0.InterleaveLo(r1)
	t1 := r0.InterleaveHi(r1)
	t2 := r2.InterleaveLo(r3)
	t3 := r2.InterleaveHi(r3)
	o0 := t0.ReshapeToUint64s().InterleaveLo(t2.ReshapeToUint64s()).ReshapeToUint32s()
	o1 := t0.ReshapeToUint64s().InterleaveHi(t2.ReshapeToUint64s()).ReshapeToUint32s()
	o2 := t1.ReshapeToUint64s().InterleaveLo(t3.ReshapeToUint64s()).ReshapeToUint32s()
	o3 := t1.ReshapeToUint64s().InterleaveHi(t3.ReshapeToUint64s()).ReshapeToUint32s()
	return o0, o1, o2, o3
}

func g4NEON(
	a, b, c, d archsimd.Uint32x4,
	mx, my *[4]uint32,
	r16, r8 archsimd.Uint8x16,
	shR12, shL20, shR7, shL25 archsimd.Int32x4,
) (archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4, archsimd.Uint32x4) {
	a = a.Add(archsimd.LoadUint32x4Array(mx)).Add(b)
	d = d.Xor(a).ReshapeToUint8s().LookupOrZero(r16).ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c)
	b = b.Shift(shR12).Or(b.Shift(shL20))
	a = a.Add(archsimd.LoadUint32x4Array(my)).Add(b)
	d = d.Xor(a).ReshapeToUint8s().LookupOrZero(r8).ReshapeToUint32s()
	c = c.Add(d)
	b = b.Xor(c)
	b = b.Shift(shR7).Or(b.Shift(shL25))
	return a, b, c, d
}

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
	r16 := archsimd.LoadUint8x16Array(&rot16MaskNEON)
	r8 := archsimd.LoadUint8x16Array(&rot8MaskNEON)
	shR12 := archsimd.LoadInt32x4Array(&shiftR12NEON)
	shL20 := archsimd.LoadInt32x4Array(&shiftL20NEON)
	shR7 := archsimd.LoadInt32x4Array(&shiftR7NEON)
	shL25 := archsimd.LoadInt32x4Array(&shiftL25NEON)

	var mv [16][4]uint32
	for blk := range 16 {
		base := blk * BlockSize
		for q := range 4 {
			o := base + q*16
			m0, m1, m2, m3 := transpose4NEON(
				archsimd.LoadUint8x16(b0[o:o+16]).ReshapeToUint32s(),
				archsimd.LoadUint8x16(b1[o:o+16]).ReshapeToUint32s(),
				archsimd.LoadUint8x16(b2[o:o+16]).ReshapeToUint32s(),
				archsimd.LoadUint8x16(b3[o:o+16]).ReshapeToUint32s(),
			)
			m0.StoreArray(&mv[q*4+0])
			m1.StoreArray(&mv[q*4+1])
			m2.StoreArray(&mv[q*4+2])
			m3.StoreArray(&mv[q*4+3])
		}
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

		// Loop over msgSchedule4Way to break Go SSA cross-round CSE on mv[0..15],
		// keeping 16 state + 6 rot/shift + 2 ctr = 24 <= 31 NEON regs spill-free.
		for r := range 7 {
			s := &msgSchedule4Way[r]
			v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[s[0]&15], &mv[s[1]&15], r16, r8, shR12, shL20, shR7, shL25)
			v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[s[2]&15], &mv[s[3]&15], r16, r8, shR12, shL20, shR7, shL25)
			v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[s[4]&15], &mv[s[5]&15], r16, r8, shR12, shL20, shR7, shL25)
			v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[s[6]&15], &mv[s[7]&15], r16, r8, shR12, shL20, shR7, shL25)
			v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[s[8]&15], &mv[s[9]&15], r16, r8, shR12, shL20, shR7, shL25)
			v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[s[10]&15], &mv[s[11]&15], r16, r8, shR12, shL20, shR7, shL25)
			v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[s[12]&15], &mv[s[13]&15], r16, r8, shR12, shL20, shR7, shL25)
			v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[s[14]&15], &mv[s[15]&15], r16, r8, shR12, shL20, shR7, shL25)
		}

		v0 = v0.Xor(v8)
		v1 = v1.Xor(v9)
		v2 = v2.Xor(v10)
		v3 = v3.Xor(v11)
		v4 = v4.Xor(v12)
		v5 = v5.Xor(v13)
		v6 = v6.Xor(v14)
		v7 = v7.Xor(v15)
	}

	o0, o1, o2, o3 := transpose4NEON(v0, v1, v2, v3)
	o0.Store(cvs[0][0:4])
	o1.Store(cvs[1][0:4])
	o2.Store(cvs[2][0:4])
	o3.Store(cvs[3][0:4])
	o4, o5, o6, o7 := transpose4NEON(v4, v5, v6, v7)
	o4.Store(cvs[0][4:8])
	o5.Store(cvs[1][4:8])
	o6.Store(cvs[2][4:8])
	o7.Store(cvs[3][4:8])
}

func compressParents4Out(parents *[4][8]uint32, cvs *[8][8]uint32, key *[8]uint32, flags uint32) {
	var mv [16][4]uint32
	m0, m1, m2, m3 := transpose4NEON(
		archsimd.LoadUint32x4(cvs[0][0:4]),
		archsimd.LoadUint32x4(cvs[2][0:4]),
		archsimd.LoadUint32x4(cvs[4][0:4]),
		archsimd.LoadUint32x4(cvs[6][0:4]),
	)
	m0.StoreArray(&mv[0])
	m1.StoreArray(&mv[1])
	m2.StoreArray(&mv[2])
	m3.StoreArray(&mv[3])

	m0, m1, m2, m3 = transpose4NEON(
		archsimd.LoadUint32x4(cvs[0][4:8]),
		archsimd.LoadUint32x4(cvs[2][4:8]),
		archsimd.LoadUint32x4(cvs[4][4:8]),
		archsimd.LoadUint32x4(cvs[6][4:8]),
	)
	m0.StoreArray(&mv[4])
	m1.StoreArray(&mv[5])
	m2.StoreArray(&mv[6])
	m3.StoreArray(&mv[7])

	m0, m1, m2, m3 = transpose4NEON(
		archsimd.LoadUint32x4(cvs[1][0:4]),
		archsimd.LoadUint32x4(cvs[3][0:4]),
		archsimd.LoadUint32x4(cvs[5][0:4]),
		archsimd.LoadUint32x4(cvs[7][0:4]),
	)
	m0.StoreArray(&mv[8])
	m1.StoreArray(&mv[9])
	m2.StoreArray(&mv[10])
	m3.StoreArray(&mv[11])

	m0, m1, m2, m3 = transpose4NEON(
		archsimd.LoadUint32x4(cvs[1][4:8]),
		archsimd.LoadUint32x4(cvs[3][4:8]),
		archsimd.LoadUint32x4(cvs[5][4:8]),
		archsimd.LoadUint32x4(cvs[7][4:8]),
	)
	m0.StoreArray(&mv[12])
	m1.StoreArray(&mv[13])
	m2.StoreArray(&mv[14])
	m3.StoreArray(&mv[15])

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

	r16 := archsimd.LoadUint8x16Array(&rot16MaskNEON)
	r8 := archsimd.LoadUint8x16Array(&rot8MaskNEON)
	shR12 := archsimd.LoadInt32x4Array(&shiftR12NEON)
	shL20 := archsimd.LoadInt32x4Array(&shiftL20NEON)
	shR7 := archsimd.LoadInt32x4Array(&shiftR7NEON)
	shL25 := archsimd.LoadInt32x4Array(&shiftL25NEON)

	for r := range 7 {
		s := &msgSchedule4Way[r]
		v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[s[0]&15], &mv[s[1]&15], r16, r8, shR12, shL20, shR7, shL25)
		v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[s[2]&15], &mv[s[3]&15], r16, r8, shR12, shL20, shR7, shL25)
		v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[s[4]&15], &mv[s[5]&15], r16, r8, shR12, shL20, shR7, shL25)
		v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[s[6]&15], &mv[s[7]&15], r16, r8, shR12, shL20, shR7, shL25)
		v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[s[8]&15], &mv[s[9]&15], r16, r8, shR12, shL20, shR7, shL25)
		v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[s[10]&15], &mv[s[11]&15], r16, r8, shR12, shL20, shR7, shL25)
		v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[s[12]&15], &mv[s[13]&15], r16, r8, shR12, shL20, shR7, shL25)
		v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[s[14]&15], &mv[s[15]&15], r16, r8, shR12, shL20, shR7, shL25)
	}

	o0, o1, o2, o3 := transpose4NEON(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
	o0.Store(parents[0][0:4])
	o1.Store(parents[1][0:4])
	o2.Store(parents[2][0:4])
	o3.Store(parents[3][0:4])
	o4, o5, o6, o7 := transpose4NEON(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
	o4.Store(parents[0][4:8])
	o5.Store(parents[1][4:8])
	o6.Store(parents[2][4:8])
	o7.Store(parents[3][4:8])
}

func compressBlocksRun4(dst []byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32) {
	var mv [16][4]uint32
	for i := range 16 {
		archsimd.BroadcastUint32x4(block[i]).StoreArray(&mv[i])
	}
	var cvVec [8][4]uint32
	for i := range 8 {
		archsimd.BroadcastUint32x4(cv[i]).StoreArray(&cvVec[i])
	}
	r16 := archsimd.LoadUint8x16Array(&rot16MaskNEON)
	r8 := archsimd.LoadUint8x16Array(&rot8MaskNEON)
	shR12 := archsimd.LoadInt32x4Array(&shiftR12NEON)
	shL20 := archsimd.LoadInt32x4Array(&shiftL20NEON)
	shR7 := archsimd.LoadInt32x4Array(&shiftR7NEON)
	shL25 := archsimd.LoadInt32x4Array(&shiftL25NEON)
	blVec := archsimd.BroadcastUint32x4(blockLen)
	flVec := archsimd.BroadcastUint32x4(flags)

	for off := 0; off < len(dst); off += 4 * BlockSize {
		out := dst[off : off+4*BlockSize]
		_ = out[255]
		v0 := archsimd.LoadUint32x4Array(&cvVec[0])
		v1 := archsimd.LoadUint32x4Array(&cvVec[1])
		v2 := archsimd.LoadUint32x4Array(&cvVec[2])
		v3 := archsimd.LoadUint32x4Array(&cvVec[3])
		v4 := archsimd.LoadUint32x4Array(&cvVec[4])
		v5 := archsimd.LoadUint32x4Array(&cvVec[5])
		v6 := archsimd.LoadUint32x4Array(&cvVec[6])
		v7 := archsimd.LoadUint32x4Array(&cvVec[7])
		v8 := archsimd.LoadUint32x4Array(&iv0Vec4)
		v9 := archsimd.LoadUint32x4Array(&iv1Vec4)
		v10 := archsimd.LoadUint32x4Array(&iv2Vec4)
		v11 := archsimd.LoadUint32x4Array(&iv3Vec4)
		v12, v13 := counters4(counter)
		v14 := blVec
		v15 := flVec

		for r := range 7 {
			s := &msgSchedule4Way[r]
			v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[s[0]&15], &mv[s[1]&15], r16, r8, shR12, shL20, shR7, shL25)
			v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[s[2]&15], &mv[s[3]&15], r16, r8, shR12, shL20, shR7, shL25)
			v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[s[4]&15], &mv[s[5]&15], r16, r8, shR12, shL20, shR7, shL25)
			v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[s[6]&15], &mv[s[7]&15], r16, r8, shR12, shL20, shR7, shL25)
			v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[s[8]&15], &mv[s[9]&15], r16, r8, shR12, shL20, shR7, shL25)
			v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[s[10]&15], &mv[s[11]&15], r16, r8, shR12, shL20, shR7, shL25)
			v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[s[12]&15], &mv[s[13]&15], r16, r8, shR12, shL20, shR7, shL25)
			v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[s[14]&15], &mv[s[15]&15], r16, r8, shR12, shL20, shR7, shL25)
		}

		o0, o1, o2, o3 := transpose4NEON(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
		o0.ReshapeToUint8s().Store(out[0*64:])
		o1.ReshapeToUint8s().Store(out[1*64:])
		o2.ReshapeToUint8s().Store(out[2*64:])
		o3.ReshapeToUint8s().Store(out[3*64:])
		o0, o1, o2, o3 = transpose4NEON(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
		o0.ReshapeToUint8s().Store(out[0*64+16:])
		o1.ReshapeToUint8s().Store(out[1*64+16:])
		o2.ReshapeToUint8s().Store(out[2*64+16:])
		o3.ReshapeToUint8s().Store(out[3*64+16:])
		o0, o1, o2, o3 = transpose4NEON(
			v8.Xor(archsimd.LoadUint32x4Array(&cvVec[0])),
			v9.Xor(archsimd.LoadUint32x4Array(&cvVec[1])),
			v10.Xor(archsimd.LoadUint32x4Array(&cvVec[2])),
			v11.Xor(archsimd.LoadUint32x4Array(&cvVec[3])),
		)
		o0.ReshapeToUint8s().Store(out[0*64+32:])
		o1.ReshapeToUint8s().Store(out[1*64+32:])
		o2.ReshapeToUint8s().Store(out[2*64+32:])
		o3.ReshapeToUint8s().Store(out[3*64+32:])
		o0, o1, o2, o3 = transpose4NEON(
			v12.Xor(archsimd.LoadUint32x4Array(&cvVec[4])),
			v13.Xor(archsimd.LoadUint32x4Array(&cvVec[5])),
			v14.Xor(archsimd.LoadUint32x4Array(&cvVec[6])),
			v15.Xor(archsimd.LoadUint32x4Array(&cvVec[7])),
		)
		o0.ReshapeToUint8s().Store(out[0*64+48:])
		o1.ReshapeToUint8s().Store(out[1*64+48:])
		o2.ReshapeToUint8s().Store(out[2*64+48:])
		o3.ReshapeToUint8s().Store(out[3*64+48:])
		counter += 4
	}
}
