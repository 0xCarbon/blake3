// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build amd64 && goexperiment.simd

package lthash

import "simd/archsimd"

var (
	haveAVX    = archsimd.X86.AVX()
	haveAVX2   = archsimd.X86.AVX2()
	haveAVX512 = archsimd.X86.AVX512()
)

func add16(dst, src *[stateSize]byte) {
	switch {
	case haveAVX512:
		add16AVX512(dst, src)
	case haveAVX2:
		add16AVX2(dst, src)
	case haveAVX:
		add16AVX(dst, src)
	default:
		add16Generic(dst, src)
	}
}

func sub16(dst, src *[stateSize]byte) {
	switch {
	case haveAVX512:
		sub16AVX512(dst, src)
	case haveAVX2:
		sub16AVX2(dst, src)
	case haveAVX:
		sub16AVX(dst, src)
	default:
		sub16Generic(dst, src)
	}
}

func mulAdd16(dst, src *[stateSize]byte, weight uint16) {
	switch {
	case haveAVX512:
		mulAdd16AVX512(dst, src, weight)
	case haveAVX2:
		mulAdd16AVX2(dst, src, weight)
	case haveAVX:
		mulAdd16AVX(dst, src, weight)
	default:
		mulAdd16Generic(dst, src, weight)
	}
}

func add32(dst, src *[stateSize]byte) {
	switch {
	case haveAVX512:
		add32AVX512(dst, src)
	case haveAVX2:
		add32AVX2(dst, src)
	case haveAVX:
		add32AVX(dst, src)
	default:
		add32Generic(dst, src)
	}
}

func sub32(dst, src *[stateSize]byte) {
	switch {
	case haveAVX512:
		sub32AVX512(dst, src)
	case haveAVX2:
		sub32AVX2(dst, src)
	case haveAVX:
		sub32AVX(dst, src)
	default:
		sub32Generic(dst, src)
	}
}

func mulAdd32(dst, src *[stateSize]byte, weight uint32) {
	switch {
	case haveAVX512:
		mulAdd32AVX512(dst, src, weight)
	case haveAVX2:
		mulAdd32AVX2(dst, src, weight)
	case haveAVX:
		mulAdd32AVX(dst, src, weight)
	default:
		mulAdd32Generic(dst, src, weight)
	}
}

// -----------------------------------------------------------------------------
// AVX-512 (512-bit ZMM: 32x uint16 / 16x uint32 per vector, 4x unrolled)
// -----------------------------------------------------------------------------

func add16AVX512(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 256 {
		d := dst[i : i+256]
		s := src[i : i+256]
		a0 := archsimd.LoadUint8x64Array((*[64]byte)(d[0:64])).ReshapeToUint16s()
		a1 := archsimd.LoadUint8x64Array((*[64]byte)(d[64:128])).ReshapeToUint16s()
		a2 := archsimd.LoadUint8x64Array((*[64]byte)(d[128:192])).ReshapeToUint16s()
		a3 := archsimd.LoadUint8x64Array((*[64]byte)(d[192:256])).ReshapeToUint16s()
		b0 := archsimd.LoadUint8x64Array((*[64]byte)(s[0:64])).ReshapeToUint16s()
		b1 := archsimd.LoadUint8x64Array((*[64]byte)(s[64:128])).ReshapeToUint16s()
		b2 := archsimd.LoadUint8x64Array((*[64]byte)(s[128:192])).ReshapeToUint16s()
		b3 := archsimd.LoadUint8x64Array((*[64]byte)(s[192:256])).ReshapeToUint16s()
		a0.Add(b0).ReshapeToUint8s().StoreArray((*[64]byte)(d[0:64]))
		a1.Add(b1).ReshapeToUint8s().StoreArray((*[64]byte)(d[64:128]))
		a2.Add(b2).ReshapeToUint8s().StoreArray((*[64]byte)(d[128:192]))
		a3.Add(b3).ReshapeToUint8s().StoreArray((*[64]byte)(d[192:256]))
	}
}

func sub16AVX512(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 256 {
		d := dst[i : i+256]
		s := src[i : i+256]
		a0 := archsimd.LoadUint8x64Array((*[64]byte)(d[0:64])).ReshapeToUint16s()
		a1 := archsimd.LoadUint8x64Array((*[64]byte)(d[64:128])).ReshapeToUint16s()
		a2 := archsimd.LoadUint8x64Array((*[64]byte)(d[128:192])).ReshapeToUint16s()
		a3 := archsimd.LoadUint8x64Array((*[64]byte)(d[192:256])).ReshapeToUint16s()
		b0 := archsimd.LoadUint8x64Array((*[64]byte)(s[0:64])).ReshapeToUint16s()
		b1 := archsimd.LoadUint8x64Array((*[64]byte)(s[64:128])).ReshapeToUint16s()
		b2 := archsimd.LoadUint8x64Array((*[64]byte)(s[128:192])).ReshapeToUint16s()
		b3 := archsimd.LoadUint8x64Array((*[64]byte)(s[192:256])).ReshapeToUint16s()
		a0.Sub(b0).ReshapeToUint8s().StoreArray((*[64]byte)(d[0:64]))
		a1.Sub(b1).ReshapeToUint8s().StoreArray((*[64]byte)(d[64:128]))
		a2.Sub(b2).ReshapeToUint8s().StoreArray((*[64]byte)(d[128:192]))
		a3.Sub(b3).ReshapeToUint8s().StoreArray((*[64]byte)(d[192:256]))
	}
}

func mulAdd16AVX512(dst, src *[stateSize]byte, weight uint16) {
	_, _ = dst[0], src[0]
	wv := archsimd.BroadcastUint16x32(weight)
	for i := 0; i < stateSize; i += 256 {
		d := dst[i : i+256]
		s := src[i : i+256]
		a0 := archsimd.LoadUint8x64Array((*[64]byte)(d[0:64])).ReshapeToUint16s()
		a1 := archsimd.LoadUint8x64Array((*[64]byte)(d[64:128])).ReshapeToUint16s()
		a2 := archsimd.LoadUint8x64Array((*[64]byte)(d[128:192])).ReshapeToUint16s()
		a3 := archsimd.LoadUint8x64Array((*[64]byte)(d[192:256])).ReshapeToUint16s()
		b0 := archsimd.LoadUint8x64Array((*[64]byte)(s[0:64])).ReshapeToUint16s()
		b1 := archsimd.LoadUint8x64Array((*[64]byte)(s[64:128])).ReshapeToUint16s()
		b2 := archsimd.LoadUint8x64Array((*[64]byte)(s[128:192])).ReshapeToUint16s()
		b3 := archsimd.LoadUint8x64Array((*[64]byte)(s[192:256])).ReshapeToUint16s()
		a0.Add(b0.Mul(wv)).ReshapeToUint8s().StoreArray((*[64]byte)(d[0:64]))
		a1.Add(b1.Mul(wv)).ReshapeToUint8s().StoreArray((*[64]byte)(d[64:128]))
		a2.Add(b2.Mul(wv)).ReshapeToUint8s().StoreArray((*[64]byte)(d[128:192]))
		a3.Add(b3.Mul(wv)).ReshapeToUint8s().StoreArray((*[64]byte)(d[192:256]))
	}
}

func add32AVX512(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 256 {
		d := dst[i : i+256]
		s := src[i : i+256]
		a0 := archsimd.LoadUint8x64Array((*[64]byte)(d[0:64])).ReshapeToUint32s()
		a1 := archsimd.LoadUint8x64Array((*[64]byte)(d[64:128])).ReshapeToUint32s()
		a2 := archsimd.LoadUint8x64Array((*[64]byte)(d[128:192])).ReshapeToUint32s()
		a3 := archsimd.LoadUint8x64Array((*[64]byte)(d[192:256])).ReshapeToUint32s()
		b0 := archsimd.LoadUint8x64Array((*[64]byte)(s[0:64])).ReshapeToUint32s()
		b1 := archsimd.LoadUint8x64Array((*[64]byte)(s[64:128])).ReshapeToUint32s()
		b2 := archsimd.LoadUint8x64Array((*[64]byte)(s[128:192])).ReshapeToUint32s()
		b3 := archsimd.LoadUint8x64Array((*[64]byte)(s[192:256])).ReshapeToUint32s()
		a0.Add(b0).ReshapeToUint8s().StoreArray((*[64]byte)(d[0:64]))
		a1.Add(b1).ReshapeToUint8s().StoreArray((*[64]byte)(d[64:128]))
		a2.Add(b2).ReshapeToUint8s().StoreArray((*[64]byte)(d[128:192]))
		a3.Add(b3).ReshapeToUint8s().StoreArray((*[64]byte)(d[192:256]))
	}
}

func sub32AVX512(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 256 {
		d := dst[i : i+256]
		s := src[i : i+256]
		a0 := archsimd.LoadUint8x64Array((*[64]byte)(d[0:64])).ReshapeToUint32s()
		a1 := archsimd.LoadUint8x64Array((*[64]byte)(d[64:128])).ReshapeToUint32s()
		a2 := archsimd.LoadUint8x64Array((*[64]byte)(d[128:192])).ReshapeToUint32s()
		a3 := archsimd.LoadUint8x64Array((*[64]byte)(d[192:256])).ReshapeToUint32s()
		b0 := archsimd.LoadUint8x64Array((*[64]byte)(s[0:64])).ReshapeToUint32s()
		b1 := archsimd.LoadUint8x64Array((*[64]byte)(s[64:128])).ReshapeToUint32s()
		b2 := archsimd.LoadUint8x64Array((*[64]byte)(s[128:192])).ReshapeToUint32s()
		b3 := archsimd.LoadUint8x64Array((*[64]byte)(s[192:256])).ReshapeToUint32s()
		a0.Sub(b0).ReshapeToUint8s().StoreArray((*[64]byte)(d[0:64]))
		a1.Sub(b1).ReshapeToUint8s().StoreArray((*[64]byte)(d[64:128]))
		a2.Sub(b2).ReshapeToUint8s().StoreArray((*[64]byte)(d[128:192]))
		a3.Sub(b3).ReshapeToUint8s().StoreArray((*[64]byte)(d[192:256]))
	}
}

func mulAdd32AVX512(dst, src *[stateSize]byte, weight uint32) {
	_, _ = dst[0], src[0]
	wv := archsimd.BroadcastUint32x16(weight)
	for i := 0; i < stateSize; i += 256 {
		d := dst[i : i+256]
		s := src[i : i+256]
		a0 := archsimd.LoadUint8x64Array((*[64]byte)(d[0:64])).ReshapeToUint32s()
		a1 := archsimd.LoadUint8x64Array((*[64]byte)(d[64:128])).ReshapeToUint32s()
		a2 := archsimd.LoadUint8x64Array((*[64]byte)(d[128:192])).ReshapeToUint32s()
		a3 := archsimd.LoadUint8x64Array((*[64]byte)(d[192:256])).ReshapeToUint32s()
		b0 := archsimd.LoadUint8x64Array((*[64]byte)(s[0:64])).ReshapeToUint32s()
		b1 := archsimd.LoadUint8x64Array((*[64]byte)(s[64:128])).ReshapeToUint32s()
		b2 := archsimd.LoadUint8x64Array((*[64]byte)(s[128:192])).ReshapeToUint32s()
		b3 := archsimd.LoadUint8x64Array((*[64]byte)(s[192:256])).ReshapeToUint32s()
		a0.Add(b0.Mul(wv)).ReshapeToUint8s().StoreArray((*[64]byte)(d[0:64]))
		a1.Add(b1.Mul(wv)).ReshapeToUint8s().StoreArray((*[64]byte)(d[64:128]))
		a2.Add(b2.Mul(wv)).ReshapeToUint8s().StoreArray((*[64]byte)(d[128:192]))
		a3.Add(b3.Mul(wv)).ReshapeToUint8s().StoreArray((*[64]byte)(d[192:256]))
	}
}

// -----------------------------------------------------------------------------
// AVX2 (256-bit YMM: 16x uint16 / 8x uint32 per vector, 4x unrolled)
// -----------------------------------------------------------------------------

func add16AVX2(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 128 {
		d := dst[i : i+128]
		s := src[i : i+128]
		a0 := archsimd.LoadUint8x32Array((*[32]byte)(d[0:32])).ReshapeToUint16s()
		a1 := archsimd.LoadUint8x32Array((*[32]byte)(d[32:64])).ReshapeToUint16s()
		a2 := archsimd.LoadUint8x32Array((*[32]byte)(d[64:96])).ReshapeToUint16s()
		a3 := archsimd.LoadUint8x32Array((*[32]byte)(d[96:128])).ReshapeToUint16s()
		b0 := archsimd.LoadUint8x32Array((*[32]byte)(s[0:32])).ReshapeToUint16s()
		b1 := archsimd.LoadUint8x32Array((*[32]byte)(s[32:64])).ReshapeToUint16s()
		b2 := archsimd.LoadUint8x32Array((*[32]byte)(s[64:96])).ReshapeToUint16s()
		b3 := archsimd.LoadUint8x32Array((*[32]byte)(s[96:128])).ReshapeToUint16s()
		a0.Add(b0).ReshapeToUint8s().StoreArray((*[32]byte)(d[0:32]))
		a1.Add(b1).ReshapeToUint8s().StoreArray((*[32]byte)(d[32:64]))
		a2.Add(b2).ReshapeToUint8s().StoreArray((*[32]byte)(d[64:96]))
		a3.Add(b3).ReshapeToUint8s().StoreArray((*[32]byte)(d[96:128]))
	}
}

func sub16AVX2(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 128 {
		d := dst[i : i+128]
		s := src[i : i+128]
		a0 := archsimd.LoadUint8x32Array((*[32]byte)(d[0:32])).ReshapeToUint16s()
		a1 := archsimd.LoadUint8x32Array((*[32]byte)(d[32:64])).ReshapeToUint16s()
		a2 := archsimd.LoadUint8x32Array((*[32]byte)(d[64:96])).ReshapeToUint16s()
		a3 := archsimd.LoadUint8x32Array((*[32]byte)(d[96:128])).ReshapeToUint16s()
		b0 := archsimd.LoadUint8x32Array((*[32]byte)(s[0:32])).ReshapeToUint16s()
		b1 := archsimd.LoadUint8x32Array((*[32]byte)(s[32:64])).ReshapeToUint16s()
		b2 := archsimd.LoadUint8x32Array((*[32]byte)(s[64:96])).ReshapeToUint16s()
		b3 := archsimd.LoadUint8x32Array((*[32]byte)(s[96:128])).ReshapeToUint16s()
		a0.Sub(b0).ReshapeToUint8s().StoreArray((*[32]byte)(d[0:32]))
		a1.Sub(b1).ReshapeToUint8s().StoreArray((*[32]byte)(d[32:64]))
		a2.Sub(b2).ReshapeToUint8s().StoreArray((*[32]byte)(d[64:96]))
		a3.Sub(b3).ReshapeToUint8s().StoreArray((*[32]byte)(d[96:128]))
	}
}

func mulAdd16AVX2(dst, src *[stateSize]byte, weight uint16) {
	_, _ = dst[0], src[0]
	wv := archsimd.BroadcastUint16x16(weight)
	for i := 0; i < stateSize; i += 128 {
		d := dst[i : i+128]
		s := src[i : i+128]
		a0 := archsimd.LoadUint8x32Array((*[32]byte)(d[0:32])).ReshapeToUint16s()
		a1 := archsimd.LoadUint8x32Array((*[32]byte)(d[32:64])).ReshapeToUint16s()
		a2 := archsimd.LoadUint8x32Array((*[32]byte)(d[64:96])).ReshapeToUint16s()
		a3 := archsimd.LoadUint8x32Array((*[32]byte)(d[96:128])).ReshapeToUint16s()
		b0 := archsimd.LoadUint8x32Array((*[32]byte)(s[0:32])).ReshapeToUint16s()
		b1 := archsimd.LoadUint8x32Array((*[32]byte)(s[32:64])).ReshapeToUint16s()
		b2 := archsimd.LoadUint8x32Array((*[32]byte)(s[64:96])).ReshapeToUint16s()
		b3 := archsimd.LoadUint8x32Array((*[32]byte)(s[96:128])).ReshapeToUint16s()
		a0.Add(b0.Mul(wv)).ReshapeToUint8s().StoreArray((*[32]byte)(d[0:32]))
		a1.Add(b1.Mul(wv)).ReshapeToUint8s().StoreArray((*[32]byte)(d[32:64]))
		a2.Add(b2.Mul(wv)).ReshapeToUint8s().StoreArray((*[32]byte)(d[64:96]))
		a3.Add(b3.Mul(wv)).ReshapeToUint8s().StoreArray((*[32]byte)(d[96:128]))
	}
}

func add32AVX2(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 128 {
		d := dst[i : i+128]
		s := src[i : i+128]
		a0 := archsimd.LoadUint8x32Array((*[32]byte)(d[0:32])).ReshapeToUint32s()
		a1 := archsimd.LoadUint8x32Array((*[32]byte)(d[32:64])).ReshapeToUint32s()
		a2 := archsimd.LoadUint8x32Array((*[32]byte)(d[64:96])).ReshapeToUint32s()
		a3 := archsimd.LoadUint8x32Array((*[32]byte)(d[96:128])).ReshapeToUint32s()
		b0 := archsimd.LoadUint8x32Array((*[32]byte)(s[0:32])).ReshapeToUint32s()
		b1 := archsimd.LoadUint8x32Array((*[32]byte)(s[32:64])).ReshapeToUint32s()
		b2 := archsimd.LoadUint8x32Array((*[32]byte)(s[64:96])).ReshapeToUint32s()
		b3 := archsimd.LoadUint8x32Array((*[32]byte)(s[96:128])).ReshapeToUint32s()
		a0.Add(b0).ReshapeToUint8s().StoreArray((*[32]byte)(d[0:32]))
		a1.Add(b1).ReshapeToUint8s().StoreArray((*[32]byte)(d[32:64]))
		a2.Add(b2).ReshapeToUint8s().StoreArray((*[32]byte)(d[64:96]))
		a3.Add(b3).ReshapeToUint8s().StoreArray((*[32]byte)(d[96:128]))
	}
}

func sub32AVX2(dst, src *[stateSize]byte) {
	_, _ = dst[0], src[0]
	for i := 0; i < stateSize; i += 128 {
		d := dst[i : i+128]
		s := src[i : i+128]
		a0 := archsimd.LoadUint8x32Array((*[32]byte)(d[0:32])).ReshapeToUint32s()
		a1 := archsimd.LoadUint8x32Array((*[32]byte)(d[32:64])).ReshapeToUint32s()
		a2 := archsimd.LoadUint8x32Array((*[32]byte)(d[64:96])).ReshapeToUint32s()
		a3 := archsimd.LoadUint8x32Array((*[32]byte)(d[96:128])).ReshapeToUint32s()
		b0 := archsimd.LoadUint8x32Array((*[32]byte)(s[0:32])).ReshapeToUint32s()
		b1 := archsimd.LoadUint8x32Array((*[32]byte)(s[32:64])).ReshapeToUint32s()
		b2 := archsimd.LoadUint8x32Array((*[32]byte)(s[64:96])).ReshapeToUint32s()
		b3 := archsimd.LoadUint8x32Array((*[32]byte)(s[96:128])).ReshapeToUint32s()
		a0.Sub(b0).ReshapeToUint8s().StoreArray((*[32]byte)(d[0:32]))
		a1.Sub(b1).ReshapeToUint8s().StoreArray((*[32]byte)(d[32:64]))
		a2.Sub(b2).ReshapeToUint8s().StoreArray((*[32]byte)(d[64:96]))
		a3.Sub(b3).ReshapeToUint8s().StoreArray((*[32]byte)(d[96:128]))
	}
}

func mulAdd32AVX2(dst, src *[stateSize]byte, weight uint32) {
	_, _ = dst[0], src[0]
	wv := archsimd.BroadcastUint32x8(weight)
	for i := 0; i < stateSize; i += 128 {
		d := dst[i : i+128]
		s := src[i : i+128]
		a0 := archsimd.LoadUint8x32Array((*[32]byte)(d[0:32])).ReshapeToUint32s()
		a1 := archsimd.LoadUint8x32Array((*[32]byte)(d[32:64])).ReshapeToUint32s()
		a2 := archsimd.LoadUint8x32Array((*[32]byte)(d[64:96])).ReshapeToUint32s()
		a3 := archsimd.LoadUint8x32Array((*[32]byte)(d[96:128])).ReshapeToUint32s()
		b0 := archsimd.LoadUint8x32Array((*[32]byte)(s[0:32])).ReshapeToUint32s()
		b1 := archsimd.LoadUint8x32Array((*[32]byte)(s[32:64])).ReshapeToUint32s()
		b2 := archsimd.LoadUint8x32Array((*[32]byte)(s[64:96])).ReshapeToUint32s()
		b3 := archsimd.LoadUint8x32Array((*[32]byte)(s[96:128])).ReshapeToUint32s()
		a0.Add(b0.Mul(wv)).ReshapeToUint8s().StoreArray((*[32]byte)(d[0:32]))
		a1.Add(b1.Mul(wv)).ReshapeToUint8s().StoreArray((*[32]byte)(d[32:64]))
		a2.Add(b2.Mul(wv)).ReshapeToUint8s().StoreArray((*[32]byte)(d[64:96]))
		a3.Add(b3.Mul(wv)).ReshapeToUint8s().StoreArray((*[32]byte)(d[96:128]))
	}
}

// -----------------------------------------------------------------------------
// AVX (128-bit XMM: 8x uint16 / 4x uint32 per vector, 4x unrolled)
// -----------------------------------------------------------------------------

func add16AVX(dst, src *[stateSize]byte) {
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

func sub16AVX(dst, src *[stateSize]byte) {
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

func mulAdd16AVX(dst, src *[stateSize]byte, weight uint16) {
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

func add32AVX(dst, src *[stateSize]byte) {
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

func sub32AVX(dst, src *[stateSize]byte) {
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

func mulAdd32AVX(dst, src *[stateSize]byte, weight uint32) {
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
