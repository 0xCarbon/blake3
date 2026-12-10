// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build arm64 && goexperiment.simd

package core

import "simd/archsimd"

func compressBlocksAcc(dst []byte, n *Node, op XOFAccOp, weight uint32) {
	compressBlocksAcc4NEON(dst, &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags, op, weight)
}

func accAdd16QuadNEON(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	archsimd.LoadUint8x16Array(d0).ReshapeToUint16s().Add(v0.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d0)
	archsimd.LoadUint8x16Array(d1).ReshapeToUint16s().Add(v1.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d1)
	archsimd.LoadUint8x16Array(d2).ReshapeToUint16s().Add(v2.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d2)
	archsimd.LoadUint8x16Array(d3).ReshapeToUint16s().Add(v3.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d3)
}

func accSub16QuadNEON(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	archsimd.LoadUint8x16Array(d0).ReshapeToUint16s().Sub(v0.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d0)
	archsimd.LoadUint8x16Array(d1).ReshapeToUint16s().Sub(v1.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d1)
	archsimd.LoadUint8x16Array(d2).ReshapeToUint16s().Sub(v2.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d2)
	archsimd.LoadUint8x16Array(d3).ReshapeToUint16s().Sub(v3.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d3)
}

func accMulAdd16QuadNEON(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4, wv archsimd.Uint16x8) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	v0.ReshapeToUint16s().MulAdd(wv, archsimd.LoadUint8x16Array(d0).ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d0)
	v1.ReshapeToUint16s().MulAdd(wv, archsimd.LoadUint8x16Array(d1).ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d1)
	v2.ReshapeToUint16s().MulAdd(wv, archsimd.LoadUint8x16Array(d2).ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d2)
	v3.ReshapeToUint16s().MulAdd(wv, archsimd.LoadUint8x16Array(d3).ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d3)
}

func accAdd32QuadNEON(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	archsimd.LoadUint8x16Array(d0).ReshapeToUint32s().Add(v0).ReshapeToUint8s().StoreArray(d0)
	archsimd.LoadUint8x16Array(d1).ReshapeToUint32s().Add(v1).ReshapeToUint8s().StoreArray(d1)
	archsimd.LoadUint8x16Array(d2).ReshapeToUint32s().Add(v2).ReshapeToUint8s().StoreArray(d2)
	archsimd.LoadUint8x16Array(d3).ReshapeToUint32s().Add(v3).ReshapeToUint8s().StoreArray(d3)
}

func accSub32QuadNEON(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	archsimd.LoadUint8x16Array(d0).ReshapeToUint32s().Sub(v0).ReshapeToUint8s().StoreArray(d0)
	archsimd.LoadUint8x16Array(d1).ReshapeToUint32s().Sub(v1).ReshapeToUint8s().StoreArray(d1)
	archsimd.LoadUint8x16Array(d2).ReshapeToUint32s().Sub(v2).ReshapeToUint8s().StoreArray(d2)
	archsimd.LoadUint8x16Array(d3).ReshapeToUint32s().Sub(v3).ReshapeToUint8s().StoreArray(d3)
}

func accMulAdd32QuadNEON(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4, wv archsimd.Uint32x4) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	v0.MulAdd(wv, archsimd.LoadUint8x16Array(d0).ReshapeToUint32s()).ReshapeToUint8s().StoreArray(d0)
	v1.MulAdd(wv, archsimd.LoadUint8x16Array(d1).ReshapeToUint32s()).ReshapeToUint8s().StoreArray(d1)
	v2.MulAdd(wv, archsimd.LoadUint8x16Array(d2).ReshapeToUint32s()).ReshapeToUint8s().StoreArray(d2)
	v3.MulAdd(wv, archsimd.LoadUint8x16Array(d3).ReshapeToUint32s()).ReshapeToUint8s().StoreArray(d3)
}

func compressBlocksAcc4NEON(dst []byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32, op XOFAccOp, weight uint32) {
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
		out := (*[4 * BlockSize]byte)(dst[off : off+4*BlockSize])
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
			s := &msgSchedule[r]
			v0, v4, v8, v12 = g4NEON(v0, v4, v8, v12, &mv[s[0]&15], &mv[s[1]&15], r16, r8, shR12, shL20, shR7, shL25)
			v1, v5, v9, v13 = g4NEON(v1, v5, v9, v13, &mv[s[2]&15], &mv[s[3]&15], r16, r8, shR12, shL20, shR7, shL25)
			v2, v6, v10, v14 = g4NEON(v2, v6, v10, v14, &mv[s[4]&15], &mv[s[5]&15], r16, r8, shR12, shL20, shR7, shL25)
			v3, v7, v11, v15 = g4NEON(v3, v7, v11, v15, &mv[s[6]&15], &mv[s[7]&15], r16, r8, shR12, shL20, shR7, shL25)
			v0, v5, v10, v15 = g4NEON(v0, v5, v10, v15, &mv[s[8]&15], &mv[s[9]&15], r16, r8, shR12, shL20, shR7, shL25)
			v1, v6, v11, v12 = g4NEON(v1, v6, v11, v12, &mv[s[10]&15], &mv[s[11]&15], r16, r8, shR12, shL20, shR7, shL25)
			v2, v7, v8, v13 = g4NEON(v2, v7, v8, v13, &mv[s[12]&15], &mv[s[13]&15], r16, r8, shR12, shL20, shR7, shL25)
			v3, v4, v9, v14 = g4NEON(v3, v4, v9, v14, &mv[s[14]&15], &mv[s[15]&15], r16, r8, shR12, shL20, shR7, shL25)
		}

		switch op {
		case XOFAccAdd16:
			o0, o1, o2, o3 := transpose4NEON(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
			accAdd16QuadNEON(out, 0, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accAdd16QuadNEON(out, 16, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(
				v8.Xor(archsimd.LoadUint32x4Array(&cvVec[0])),
				v9.Xor(archsimd.LoadUint32x4Array(&cvVec[1])),
				v10.Xor(archsimd.LoadUint32x4Array(&cvVec[2])),
				v11.Xor(archsimd.LoadUint32x4Array(&cvVec[3])),
			)
			accAdd16QuadNEON(out, 32, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(
				v12.Xor(archsimd.LoadUint32x4Array(&cvVec[4])),
				v13.Xor(archsimd.LoadUint32x4Array(&cvVec[5])),
				v14.Xor(archsimd.LoadUint32x4Array(&cvVec[6])),
				v15.Xor(archsimd.LoadUint32x4Array(&cvVec[7])),
			)
			accAdd16QuadNEON(out, 48, o0, o1, o2, o3)
		case XOFAccSub16:
			o0, o1, o2, o3 := transpose4NEON(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
			accSub16QuadNEON(out, 0, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accSub16QuadNEON(out, 16, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(
				v8.Xor(archsimd.LoadUint32x4Array(&cvVec[0])),
				v9.Xor(archsimd.LoadUint32x4Array(&cvVec[1])),
				v10.Xor(archsimd.LoadUint32x4Array(&cvVec[2])),
				v11.Xor(archsimd.LoadUint32x4Array(&cvVec[3])),
			)
			accSub16QuadNEON(out, 32, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(
				v12.Xor(archsimd.LoadUint32x4Array(&cvVec[4])),
				v13.Xor(archsimd.LoadUint32x4Array(&cvVec[5])),
				v14.Xor(archsimd.LoadUint32x4Array(&cvVec[6])),
				v15.Xor(archsimd.LoadUint32x4Array(&cvVec[7])),
			)
			accSub16QuadNEON(out, 48, o0, o1, o2, o3)
		case XOFAccMulAdd16:
			wv := archsimd.BroadcastUint16x8(uint16(weight))
			o0, o1, o2, o3 := transpose4NEON(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
			accMulAdd16QuadNEON(out, 0, o0, o1, o2, o3, wv)
			o0, o1, o2, o3 = transpose4NEON(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accMulAdd16QuadNEON(out, 16, o0, o1, o2, o3, wv)
			o0, o1, o2, o3 = transpose4NEON(
				v8.Xor(archsimd.LoadUint32x4Array(&cvVec[0])),
				v9.Xor(archsimd.LoadUint32x4Array(&cvVec[1])),
				v10.Xor(archsimd.LoadUint32x4Array(&cvVec[2])),
				v11.Xor(archsimd.LoadUint32x4Array(&cvVec[3])),
			)
			accMulAdd16QuadNEON(out, 32, o0, o1, o2, o3, wv)
			o0, o1, o2, o3 = transpose4NEON(
				v12.Xor(archsimd.LoadUint32x4Array(&cvVec[4])),
				v13.Xor(archsimd.LoadUint32x4Array(&cvVec[5])),
				v14.Xor(archsimd.LoadUint32x4Array(&cvVec[6])),
				v15.Xor(archsimd.LoadUint32x4Array(&cvVec[7])),
			)
			accMulAdd16QuadNEON(out, 48, o0, o1, o2, o3, wv)
		case XOFAccAdd32:
			o0, o1, o2, o3 := transpose4NEON(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
			accAdd32QuadNEON(out, 0, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accAdd32QuadNEON(out, 16, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(
				v8.Xor(archsimd.LoadUint32x4Array(&cvVec[0])),
				v9.Xor(archsimd.LoadUint32x4Array(&cvVec[1])),
				v10.Xor(archsimd.LoadUint32x4Array(&cvVec[2])),
				v11.Xor(archsimd.LoadUint32x4Array(&cvVec[3])),
			)
			accAdd32QuadNEON(out, 32, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(
				v12.Xor(archsimd.LoadUint32x4Array(&cvVec[4])),
				v13.Xor(archsimd.LoadUint32x4Array(&cvVec[5])),
				v14.Xor(archsimd.LoadUint32x4Array(&cvVec[6])),
				v15.Xor(archsimd.LoadUint32x4Array(&cvVec[7])),
			)
			accAdd32QuadNEON(out, 48, o0, o1, o2, o3)
		case XOFAccSub32:
			o0, o1, o2, o3 := transpose4NEON(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
			accSub32QuadNEON(out, 0, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accSub32QuadNEON(out, 16, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(
				v8.Xor(archsimd.LoadUint32x4Array(&cvVec[0])),
				v9.Xor(archsimd.LoadUint32x4Array(&cvVec[1])),
				v10.Xor(archsimd.LoadUint32x4Array(&cvVec[2])),
				v11.Xor(archsimd.LoadUint32x4Array(&cvVec[3])),
			)
			accSub32QuadNEON(out, 32, o0, o1, o2, o3)
			o0, o1, o2, o3 = transpose4NEON(
				v12.Xor(archsimd.LoadUint32x4Array(&cvVec[4])),
				v13.Xor(archsimd.LoadUint32x4Array(&cvVec[5])),
				v14.Xor(archsimd.LoadUint32x4Array(&cvVec[6])),
				v15.Xor(archsimd.LoadUint32x4Array(&cvVec[7])),
			)
			accSub32QuadNEON(out, 48, o0, o1, o2, o3)
		case XOFAccMulAdd32:
			wv := archsimd.BroadcastUint32x4(weight)
			o0, o1, o2, o3 := transpose4NEON(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
			accMulAdd32QuadNEON(out, 0, o0, o1, o2, o3, wv)
			o0, o1, o2, o3 = transpose4NEON(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accMulAdd32QuadNEON(out, 16, o0, o1, o2, o3, wv)
			o0, o1, o2, o3 = transpose4NEON(
				v8.Xor(archsimd.LoadUint32x4Array(&cvVec[0])),
				v9.Xor(archsimd.LoadUint32x4Array(&cvVec[1])),
				v10.Xor(archsimd.LoadUint32x4Array(&cvVec[2])),
				v11.Xor(archsimd.LoadUint32x4Array(&cvVec[3])),
			)
			accMulAdd32QuadNEON(out, 32, o0, o1, o2, o3, wv)
			o0, o1, o2, o3 = transpose4NEON(
				v12.Xor(archsimd.LoadUint32x4Array(&cvVec[4])),
				v13.Xor(archsimd.LoadUint32x4Array(&cvVec[5])),
				v14.Xor(archsimd.LoadUint32x4Array(&cvVec[6])),
				v15.Xor(archsimd.LoadUint32x4Array(&cvVec[7])),
			)
			accMulAdd32QuadNEON(out, 48, o0, o1, o2, o3, wv)
		}
		counter += 4
	}
}
