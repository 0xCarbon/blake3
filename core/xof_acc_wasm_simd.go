// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build wasm && goexperiment.simd

package core

import "simd/archsimd"

func compressBlocksAcc(dst []byte, n *Node, op XOFAccOp, weight uint32) {
	compressBlocksAcc4Wasm(dst, &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags, op, weight)
}

func accAdd16QuadWasm(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	archsimd.LoadUint8x16Array(d0).ReshapeToUint16s().Add(v0.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d0)
	archsimd.LoadUint8x16Array(d1).ReshapeToUint16s().Add(v1.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d1)
	archsimd.LoadUint8x16Array(d2).ReshapeToUint16s().Add(v2.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d2)
	archsimd.LoadUint8x16Array(d3).ReshapeToUint16s().Add(v3.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d3)
}

func accSub16QuadWasm(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	archsimd.LoadUint8x16Array(d0).ReshapeToUint16s().Sub(v0.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d0)
	archsimd.LoadUint8x16Array(d1).ReshapeToUint16s().Sub(v1.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d1)
	archsimd.LoadUint8x16Array(d2).ReshapeToUint16s().Sub(v2.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d2)
	archsimd.LoadUint8x16Array(d3).ReshapeToUint16s().Sub(v3.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(d3)
}

func accMulAdd16QuadWasm(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4, wv archsimd.Uint16x8) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	archsimd.LoadUint8x16Array(d0).ReshapeToUint16s().Add(v0.ReshapeToUint16s().Mul(wv)).ReshapeToUint8s().StoreArray(d0)
	archsimd.LoadUint8x16Array(d1).ReshapeToUint16s().Add(v1.ReshapeToUint16s().Mul(wv)).ReshapeToUint8s().StoreArray(d1)
	archsimd.LoadUint8x16Array(d2).ReshapeToUint16s().Add(v2.ReshapeToUint16s().Mul(wv)).ReshapeToUint8s().StoreArray(d2)
	archsimd.LoadUint8x16Array(d3).ReshapeToUint16s().Add(v3.ReshapeToUint16s().Mul(wv)).ReshapeToUint8s().StoreArray(d3)
}

func accAdd32QuadWasm(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	archsimd.LoadUint8x16Array(d0).ReshapeToUint32s().Add(v0).ReshapeToUint8s().StoreArray(d0)
	archsimd.LoadUint8x16Array(d1).ReshapeToUint32s().Add(v1).ReshapeToUint8s().StoreArray(d1)
	archsimd.LoadUint8x16Array(d2).ReshapeToUint32s().Add(v2).ReshapeToUint8s().StoreArray(d2)
	archsimd.LoadUint8x16Array(d3).ReshapeToUint32s().Add(v3).ReshapeToUint8s().StoreArray(d3)
}

func accSub32QuadWasm(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	archsimd.LoadUint8x16Array(d0).ReshapeToUint32s().Sub(v0).ReshapeToUint8s().StoreArray(d0)
	archsimd.LoadUint8x16Array(d1).ReshapeToUint32s().Sub(v1).ReshapeToUint8s().StoreArray(d1)
	archsimd.LoadUint8x16Array(d2).ReshapeToUint32s().Sub(v2).ReshapeToUint8s().StoreArray(d2)
	archsimd.LoadUint8x16Array(d3).ReshapeToUint32s().Sub(v3).ReshapeToUint8s().StoreArray(d3)
}

func accMulAdd32QuadWasm(out *[4 * BlockSize]byte, off int, v0, v1, v2, v3 archsimd.Uint32x4, wv archsimd.Uint32x4) {
	d0 := (*[16]byte)(out[0*64+off : 0*64+off+16])
	d1 := (*[16]byte)(out[1*64+off : 1*64+off+16])
	d2 := (*[16]byte)(out[2*64+off : 2*64+off+16])
	d3 := (*[16]byte)(out[3*64+off : 3*64+off+16])
	archsimd.LoadUint8x16Array(d0).ReshapeToUint32s().Add(v0.Mul(wv)).ReshapeToUint8s().StoreArray(d0)
	archsimd.LoadUint8x16Array(d1).ReshapeToUint32s().Add(v1.Mul(wv)).ReshapeToUint8s().StoreArray(d1)
	archsimd.LoadUint8x16Array(d2).ReshapeToUint32s().Add(v2.Mul(wv)).ReshapeToUint8s().StoreArray(d2)
	archsimd.LoadUint8x16Array(d3).ReshapeToUint32s().Add(v3.Mul(wv)).ReshapeToUint8s().StoreArray(d3)
}

func compressBlocksAcc4Wasm(dst []byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32, op XOFAccOp, weight uint32) {
	m0 := archsimd.BroadcastUint32x4(block[0])
	m1 := archsimd.BroadcastUint32x4(block[1])
	m2 := archsimd.BroadcastUint32x4(block[2])
	m3 := archsimd.BroadcastUint32x4(block[3])
	m4 := archsimd.BroadcastUint32x4(block[4])
	m5 := archsimd.BroadcastUint32x4(block[5])
	m6 := archsimd.BroadcastUint32x4(block[6])
	m7 := archsimd.BroadcastUint32x4(block[7])
	m8 := archsimd.BroadcastUint32x4(block[8])
	m9 := archsimd.BroadcastUint32x4(block[9])
	m10 := archsimd.BroadcastUint32x4(block[10])
	m11 := archsimd.BroadcastUint32x4(block[11])
	m12 := archsimd.BroadcastUint32x4(block[12])
	m13 := archsimd.BroadcastUint32x4(block[13])
	m14 := archsimd.BroadcastUint32x4(block[14])
	m15 := archsimd.BroadcastUint32x4(block[15])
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
		out := (*[4 * BlockSize]byte)(dst[off : off+4*BlockSize])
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

		w16v := archsimd.BroadcastUint16x8(uint16(weight))
		w32v := archsimd.BroadcastUint32x4(weight)
		r0, r1, r2, r3 := transpose4Wasm(v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11))
		switch op {
		case XOFAccAdd16:
			accAdd16QuadWasm(out, 0, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accAdd16QuadWasm(out, 16, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v8.Xor(cv0), v9.Xor(cv1), v10.Xor(cv2), v11.Xor(cv3))
			accAdd16QuadWasm(out, 32, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v12.Xor(cv4), v13.Xor(cv5), v14.Xor(cv6), v15.Xor(cv7))
			accAdd16QuadWasm(out, 48, r0, r1, r2, r3)
		case XOFAccSub16:
			accSub16QuadWasm(out, 0, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accSub16QuadWasm(out, 16, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v8.Xor(cv0), v9.Xor(cv1), v10.Xor(cv2), v11.Xor(cv3))
			accSub16QuadWasm(out, 32, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v12.Xor(cv4), v13.Xor(cv5), v14.Xor(cv6), v15.Xor(cv7))
			accSub16QuadWasm(out, 48, r0, r1, r2, r3)
		case XOFAccMulAdd16:
			accMulAdd16QuadWasm(out, 0, r0, r1, r2, r3, w16v)
			r0, r1, r2, r3 = transpose4Wasm(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accMulAdd16QuadWasm(out, 16, r0, r1, r2, r3, w16v)
			r0, r1, r2, r3 = transpose4Wasm(v8.Xor(cv0), v9.Xor(cv1), v10.Xor(cv2), v11.Xor(cv3))
			accMulAdd16QuadWasm(out, 32, r0, r1, r2, r3, w16v)
			r0, r1, r2, r3 = transpose4Wasm(v12.Xor(cv4), v13.Xor(cv5), v14.Xor(cv6), v15.Xor(cv7))
			accMulAdd16QuadWasm(out, 48, r0, r1, r2, r3, w16v)
		case XOFAccAdd32:
			accAdd32QuadWasm(out, 0, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accAdd32QuadWasm(out, 16, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v8.Xor(cv0), v9.Xor(cv1), v10.Xor(cv2), v11.Xor(cv3))
			accAdd32QuadWasm(out, 32, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v12.Xor(cv4), v13.Xor(cv5), v14.Xor(cv6), v15.Xor(cv7))
			accAdd32QuadWasm(out, 48, r0, r1, r2, r3)
		case XOFAccSub32:
			accSub32QuadWasm(out, 0, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accSub32QuadWasm(out, 16, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v8.Xor(cv0), v9.Xor(cv1), v10.Xor(cv2), v11.Xor(cv3))
			accSub32QuadWasm(out, 32, r0, r1, r2, r3)
			r0, r1, r2, r3 = transpose4Wasm(v12.Xor(cv4), v13.Xor(cv5), v14.Xor(cv6), v15.Xor(cv7))
			accSub32QuadWasm(out, 48, r0, r1, r2, r3)
		case XOFAccMulAdd32:
			accMulAdd32QuadWasm(out, 0, r0, r1, r2, r3, w32v)
			r0, r1, r2, r3 = transpose4Wasm(v4.Xor(v12), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15))
			accMulAdd32QuadWasm(out, 16, r0, r1, r2, r3, w32v)
			r0, r1, r2, r3 = transpose4Wasm(v8.Xor(cv0), v9.Xor(cv1), v10.Xor(cv2), v11.Xor(cv3))
			accMulAdd32QuadWasm(out, 32, r0, r1, r2, r3, w32v)
			r0, r1, r2, r3 = transpose4Wasm(v12.Xor(cv4), v13.Xor(cv5), v14.Xor(cv6), v15.Xor(cv7))
			accMulAdd32QuadWasm(out, 48, r0, r1, r2, r3, w32v)
		}
		counter += 4
	}
}
