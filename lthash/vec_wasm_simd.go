// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build wasm && goexperiment.simd

package lthash

import "simd/archsimd"

func add16(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 64 {
		d := dst[i : i+64]
		s := src[i : i+64]
		a0 := archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint16s()
		a1 := archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint16s()
		a2 := archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint16s()
		a3 := archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint16s()
		b0 := archsimd.LoadUint8x16Array((*[16]byte)(s[0:16])).ReshapeToUint16s()
		b1 := archsimd.LoadUint8x16Array((*[16]byte)(s[16:32])).ReshapeToUint16s()
		b2 := archsimd.LoadUint8x16Array((*[16]byte)(s[32:48])).ReshapeToUint16s()
		b3 := archsimd.LoadUint8x16Array((*[16]byte)(s[48:64])).ReshapeToUint16s()
		a0.Add(b0).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		a1.Add(b1).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		a2.Add(b2).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		a3.Add(b3).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	}
}

func sub16(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 64 {
		d := dst[i : i+64]
		s := src[i : i+64]
		a0 := archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint16s()
		a1 := archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint16s()
		a2 := archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint16s()
		a3 := archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint16s()
		b0 := archsimd.LoadUint8x16Array((*[16]byte)(s[0:16])).ReshapeToUint16s()
		b1 := archsimd.LoadUint8x16Array((*[16]byte)(s[16:32])).ReshapeToUint16s()
		b2 := archsimd.LoadUint8x16Array((*[16]byte)(s[32:48])).ReshapeToUint16s()
		b3 := archsimd.LoadUint8x16Array((*[16]byte)(s[48:64])).ReshapeToUint16s()
		a0.Sub(b0).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		a1.Sub(b1).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		a2.Sub(b2).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		a3.Sub(b3).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	}
}

func mulAdd16(dst, src *[stateSize]byte, weight uint16) {
	_, _ = dst[0], src[0]
	wv := archsimd.BroadcastUint16x8(weight)
	for i := 0; i < stateSize; i += 64 {
		d := dst[i : i+64]
		s := src[i : i+64]
		a0 := archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint16s()
		a1 := archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint16s()
		a2 := archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint16s()
		a3 := archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint16s()
		b0 := archsimd.LoadUint8x16Array((*[16]byte)(s[0:16])).ReshapeToUint16s()
		b1 := archsimd.LoadUint8x16Array((*[16]byte)(s[16:32])).ReshapeToUint16s()
		b2 := archsimd.LoadUint8x16Array((*[16]byte)(s[32:48])).ReshapeToUint16s()
		b3 := archsimd.LoadUint8x16Array((*[16]byte)(s[48:64])).ReshapeToUint16s()
		a0.Add(b0.Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		a1.Add(b1.Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		a2.Add(b2.Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		a3.Add(b3.Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	}
}

func add32(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 64 {
		d := dst[i : i+64]
		s := src[i : i+64]
		a0 := archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint32s()
		a1 := archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint32s()
		a2 := archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint32s()
		a3 := archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint32s()
		b0 := archsimd.LoadUint8x16Array((*[16]byte)(s[0:16])).ReshapeToUint32s()
		b1 := archsimd.LoadUint8x16Array((*[16]byte)(s[16:32])).ReshapeToUint32s()
		b2 := archsimd.LoadUint8x16Array((*[16]byte)(s[32:48])).ReshapeToUint32s()
		b3 := archsimd.LoadUint8x16Array((*[16]byte)(s[48:64])).ReshapeToUint32s()
		a0.Add(b0).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		a1.Add(b1).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		a2.Add(b2).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		a3.Add(b3).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	}
}

func sub32(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 64 {
		d := dst[i : i+64]
		s := src[i : i+64]
		a0 := archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint32s()
		a1 := archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint32s()
		a2 := archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint32s()
		a3 := archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint32s()
		b0 := archsimd.LoadUint8x16Array((*[16]byte)(s[0:16])).ReshapeToUint32s()
		b1 := archsimd.LoadUint8x16Array((*[16]byte)(s[16:32])).ReshapeToUint32s()
		b2 := archsimd.LoadUint8x16Array((*[16]byte)(s[32:48])).ReshapeToUint32s()
		b3 := archsimd.LoadUint8x16Array((*[16]byte)(s[48:64])).ReshapeToUint32s()
		a0.Sub(b0).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		a1.Sub(b1).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		a2.Sub(b2).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		a3.Sub(b3).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	}
}

func mulAdd32(dst, src *[stateSize]byte, weight uint32) {
	_, _ = dst[0], src[0]
	wv := archsimd.BroadcastUint32x4(weight)
	for i := 0; i < stateSize; i += 64 {
		d := dst[i : i+64]
		s := src[i : i+64]
		a0 := archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint32s()
		a1 := archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint32s()
		a2 := archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint32s()
		a3 := archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint32s()
		b0 := archsimd.LoadUint8x16Array((*[16]byte)(s[0:16])).ReshapeToUint32s()
		b1 := archsimd.LoadUint8x16Array((*[16]byte)(s[16:32])).ReshapeToUint32s()
		b2 := archsimd.LoadUint8x16Array((*[16]byte)(s[32:48])).ReshapeToUint32s()
		b3 := archsimd.LoadUint8x16Array((*[16]byte)(s[48:64])).ReshapeToUint32s()
		a0.Add(b0.Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		a1.Add(b1.Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		a2.Add(b2.Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		a3.Add(b3.Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	}
}
