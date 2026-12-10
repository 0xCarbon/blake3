// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build amd64 && goexperiment.simd

package core

import (
	"math"
	"simd/archsimd"
	"sync"
)

func compressBlocksAcc(dst []byte, n *Node, op XOFAccOp, weight uint32) {
	switch {
	case haveAVX512:
		compressBlocksAccAVX512(dst, &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags, op, weight)
	case haveAVX2:
		compressBlocksAccAVX2(dst, &n.Block, &n.CV, n.Counter, n.BlockLen, n.Flags, op, weight)
	case haveAVX:
		compressBlocksAccAVX(dst, n, op, weight)
	default:
		compressBlocksAccGeneric(dst, n, op, weight)
	}
}

func accAdd16YMM(dst *[32]byte, v archsimd.Uint32x8) {
	archsimd.LoadUint8x32Array(dst).ReshapeToUint16s().Add(v.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(dst)
}

func accSub16YMM(dst *[32]byte, v archsimd.Uint32x8) {
	archsimd.LoadUint8x32Array(dst).ReshapeToUint16s().Sub(v.ReshapeToUint16s()).ReshapeToUint8s().StoreArray(dst)
}

func accMulAdd16YMM(dst *[32]byte, v archsimd.Uint32x8, wv archsimd.Uint16x16) {
	archsimd.LoadUint8x32Array(dst).ReshapeToUint16s().Add(v.ReshapeToUint16s().Mul(wv)).ReshapeToUint8s().StoreArray(dst)
}

func accAdd32YMM(dst *[32]byte, v archsimd.Uint32x8) {
	archsimd.LoadUint8x32Array(dst).ReshapeToUint32s().Add(v).ReshapeToUint8s().StoreArray(dst)
}

func accSub32YMM(dst *[32]byte, v archsimd.Uint32x8) {
	archsimd.LoadUint8x32Array(dst).ReshapeToUint32s().Sub(v).ReshapeToUint8s().StoreArray(dst)
}

func accMulAdd32YMM(dst *[32]byte, v archsimd.Uint32x8, wv archsimd.Uint32x8) {
	archsimd.LoadUint8x32Array(dst).ReshapeToUint32s().Add(v.Mul(wv)).ReshapeToUint8s().StoreArray(dst)
}

// -----------------------------------------------------------------------------
// AVX-512 (16-way fused XOF-accumulate)
// -----------------------------------------------------------------------------

func acc4x16Add16AVX512(out *[MaxSIMD * BlockSize]byte, off int, bLo, bHi, loIdx, hiIdx archsimd.Uint64x8) {
	p := bLo.ConcatPermute(bHi, loIdx).ReshapeToUint32s()
	q := bLo.ConcatPermute(bHi, hiIdx).ReshapeToUint32s()
	accAdd16YMM((*[32]byte)(out[0*64+off:0*64+off+32]), p.GetLo())
	accAdd16YMM((*[32]byte)(out[8*64+off:8*64+off+32]), p.GetHi())
	accAdd16YMM((*[32]byte)(out[4*64+off:4*64+off+32]), q.GetLo())
	accAdd16YMM((*[32]byte)(out[12*64+off:12*64+off+32]), q.GetHi())
}

func acc4x16Sub16AVX512(out *[MaxSIMD * BlockSize]byte, off int, bLo, bHi, loIdx, hiIdx archsimd.Uint64x8) {
	p := bLo.ConcatPermute(bHi, loIdx).ReshapeToUint32s()
	q := bLo.ConcatPermute(bHi, hiIdx).ReshapeToUint32s()
	accSub16YMM((*[32]byte)(out[0*64+off:0*64+off+32]), p.GetLo())
	accSub16YMM((*[32]byte)(out[8*64+off:8*64+off+32]), p.GetHi())
	accSub16YMM((*[32]byte)(out[4*64+off:4*64+off+32]), q.GetLo())
	accSub16YMM((*[32]byte)(out[12*64+off:12*64+off+32]), q.GetHi())
}

func acc4x16MulAdd16AVX512(out *[MaxSIMD * BlockSize]byte, off int, bLo, bHi, loIdx, hiIdx archsimd.Uint64x8, wv archsimd.Uint16x16) {
	p := bLo.ConcatPermute(bHi, loIdx).ReshapeToUint32s()
	q := bLo.ConcatPermute(bHi, hiIdx).ReshapeToUint32s()
	accMulAdd16YMM((*[32]byte)(out[0*64+off:0*64+off+32]), p.GetLo(), wv)
	accMulAdd16YMM((*[32]byte)(out[8*64+off:8*64+off+32]), p.GetHi(), wv)
	accMulAdd16YMM((*[32]byte)(out[4*64+off:4*64+off+32]), q.GetLo(), wv)
	accMulAdd16YMM((*[32]byte)(out[12*64+off:12*64+off+32]), q.GetHi(), wv)
}

func acc4x16Add32AVX512(out *[MaxSIMD * BlockSize]byte, off int, bLo, bHi, loIdx, hiIdx archsimd.Uint64x8) {
	p := bLo.ConcatPermute(bHi, loIdx).ReshapeToUint32s()
	q := bLo.ConcatPermute(bHi, hiIdx).ReshapeToUint32s()
	accAdd32YMM((*[32]byte)(out[0*64+off:0*64+off+32]), p.GetLo())
	accAdd32YMM((*[32]byte)(out[8*64+off:8*64+off+32]), p.GetHi())
	accAdd32YMM((*[32]byte)(out[4*64+off:4*64+off+32]), q.GetLo())
	accAdd32YMM((*[32]byte)(out[12*64+off:12*64+off+32]), q.GetHi())
}

func acc4x16Sub32AVX512(out *[MaxSIMD * BlockSize]byte, off int, bLo, bHi, loIdx, hiIdx archsimd.Uint64x8) {
	p := bLo.ConcatPermute(bHi, loIdx).ReshapeToUint32s()
	q := bLo.ConcatPermute(bHi, hiIdx).ReshapeToUint32s()
	accSub32YMM((*[32]byte)(out[0*64+off:0*64+off+32]), p.GetLo())
	accSub32YMM((*[32]byte)(out[8*64+off:8*64+off+32]), p.GetHi())
	accSub32YMM((*[32]byte)(out[4*64+off:4*64+off+32]), q.GetLo())
	accSub32YMM((*[32]byte)(out[12*64+off:12*64+off+32]), q.GetHi())
}

func acc4x16MulAdd32AVX512(out *[MaxSIMD * BlockSize]byte, off int, bLo, bHi, loIdx, hiIdx archsimd.Uint64x8, wv archsimd.Uint32x8) {
	p := bLo.ConcatPermute(bHi, loIdx).ReshapeToUint32s()
	q := bLo.ConcatPermute(bHi, hiIdx).ReshapeToUint32s()
	accMulAdd32YMM((*[32]byte)(out[0*64+off:0*64+off+32]), p.GetLo(), wv)
	accMulAdd32YMM((*[32]byte)(out[8*64+off:8*64+off+32]), p.GetHi(), wv)
	accMulAdd32YMM((*[32]byte)(out[4*64+off:4*64+off+32]), q.GetLo(), wv)
	accMulAdd32YMM((*[32]byte)(out[12*64+off:12*64+off+32]), q.GetHi(), wv)
}

func compressBlocksAccAVX512(dst []byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32, op XOFAccOp, weight uint32) {
	numBlocks := uint64(len(dst) / BlockSize)
	if uint64(uint32(counter))+numBlocks > math.MaxUint32+1 {
		n := Node{CV: *cv, Block: *block, Counter: counter, BlockLen: blockLen, Flags: flags}
		compressBlocksAccGeneric(dst, &n, op, weight)
		return
	}
	var mv [16][16]uint32
	for i := range 16 {
		archsimd.BroadcastUint32x16(block[i]).StoreArray(&mv[i])
	}
	var cvVec [8][16]uint32
	for i := range 8 {
		archsimd.BroadcastUint32x16(cv[i]).StoreArray(&cvVec[i])
	}
	compressBlocksAccLoopAVX512(dst, &mv, &cvVec, counter, blockLen, flags, op, weight)
}

//go:noinline
func compressBlocksAccLoopAVX512(dst []byte, mv *[16][16]uint32, cvVec *[8][16]uint32, counter uint64, blockLen uint32, flags uint32, op XOFAccOp, weight uint32) {
	ctrLo := archsimd.BroadcastUint32x16(uint32(counter)).Add(archsimd.LoadUint32x16Array(&seq16))
	ctrHiWord := uint32(counter >> 32)

	for off := 0; off < len(dst); off += MaxSIMD * BlockSize {
		v0 := archsimd.LoadUint32x16Array(&cvVec[0])
		v1 := archsimd.LoadUint32x16Array(&cvVec[1])
		v2 := archsimd.LoadUint32x16Array(&cvVec[2])
		v3 := archsimd.LoadUint32x16Array(&cvVec[3])
		v4 := archsimd.LoadUint32x16Array(&cvVec[4])
		v5 := archsimd.LoadUint32x16Array(&cvVec[5])
		v6 := archsimd.LoadUint32x16Array(&cvVec[6])
		v7 := archsimd.LoadUint32x16Array(&cvVec[7])
		v8 := archsimd.LoadUint32x16Array(&iv0Vec16)
		v9 := archsimd.LoadUint32x16Array(&iv1Vec16)
		v10 := archsimd.LoadUint32x16Array(&iv2Vec16)
		v11 := archsimd.LoadUint32x16Array(&iv3Vec16)
		v12 := ctrLo
		v13 := archsimd.BroadcastUint32x16(ctrHiWord)
		v14 := archsimd.BroadcastUint32x16(blockLen)
		v15 := archsimd.BroadcastUint32x16(flags)
		r16 := archsimd.LoadUint32x16Array(&rot16Vec16)
		r12 := archsimd.LoadUint32x16Array(&rot12Vec16)
		r8 := archsimd.LoadUint32x16Array(&rot8Vec16)
		r7 := archsimd.LoadUint32x16Array(&rot7Vec16)

		for r := range 7 {
			s := &msgSchedule[r]
			v0, v4, v8, v12 = g16AVX512(v0, v4, v8, v12, &mv[s[0]&15], &mv[s[1]&15], r16, r12, r8, r7)
			v1, v5, v9, v13 = g16AVX512(v1, v5, v9, v13, &mv[s[2]&15], &mv[s[3]&15], r16, r12, r8, r7)
			v2, v6, v10, v14 = g16AVX512(v2, v6, v10, v14, &mv[s[4]&15], &mv[s[5]&15], r16, r12, r8, r7)
			v3, v7, v11, v15 = g16AVX512(v3, v7, v11, v15, &mv[s[6]&15], &mv[s[7]&15], r16, r12, r8, r7)
			v0, v5, v10, v15 = g16AVX512(v0, v5, v10, v15, &mv[s[8]&15], &mv[s[9]&15], r16, r12, r8, r7)
			v1, v6, v11, v12 = g16AVX512(v1, v6, v11, v12, &mv[s[10]&15], &mv[s[11]&15], r16, r12, r8, r7)
			v2, v7, v8, v13 = g16AVX512(v2, v7, v8, v13, &mv[s[12]&15], &mv[s[13]&15], r16, r12, r8, r7)
			v3, v4, v9, v14 = g16AVX512(v3, v4, v9, v14, &mv[s[14]&15], &mv[s[15]&15], r16, r12, r8, r7)
		}

		out := (*[MaxSIMD * BlockSize]byte)(dst[off : off+MaxSIMD*BlockSize])
		loIdx := archsimd.LoadUint64x8Array(&cvLoIdx64)
		hiIdx := archsimd.LoadUint64x8Array(&cvHiIdx64)

		v0 = v0.Xor(v8)
		v1 = v1.Xor(v9)
		v2 = v2.Xor(v10)
		v3 = v3.Xor(v11)
		v4 = v4.Xor(v12)
		v5 = v5.Xor(v13)
		v6 = v6.Xor(v14)
		v7 = v7.Xor(v15)
		{
			a0 := v0.InterleaveLoGrouped(v1).ReshapeToUint64s()
			a1 := v0.InterleaveHiGrouped(v1).ReshapeToUint64s()
			a2 := v2.InterleaveLoGrouped(v3).ReshapeToUint64s()
			a3 := v2.InterleaveHiGrouped(v3).ReshapeToUint64s()
			a4 := v4.InterleaveLoGrouped(v5).ReshapeToUint64s()
			a5 := v4.InterleaveHiGrouped(v5).ReshapeToUint64s()
			a6 := v6.InterleaveLoGrouped(v7).ReshapeToUint64s()
			a7 := v6.InterleaveHiGrouped(v7).ReshapeToUint64s()
			switch op {
			case XOFAccAdd16:
				acc4x16Add16AVX512(out, 0*64, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx)
				acc4x16Add16AVX512(out, 1*64, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx)
				acc4x16Add16AVX512(out, 2*64, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx)
				acc4x16Add16AVX512(out, 3*64, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx)
			case XOFAccSub16:
				acc4x16Sub16AVX512(out, 0*64, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx)
				acc4x16Sub16AVX512(out, 1*64, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx)
				acc4x16Sub16AVX512(out, 2*64, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx)
				acc4x16Sub16AVX512(out, 3*64, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx)
			case XOFAccMulAdd16:
				wv := archsimd.BroadcastUint16x16(uint16(weight))
				acc4x16MulAdd16AVX512(out, 0*64, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx, wv)
				acc4x16MulAdd16AVX512(out, 1*64, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx, wv)
				acc4x16MulAdd16AVX512(out, 2*64, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx, wv)
				acc4x16MulAdd16AVX512(out, 3*64, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx, wv)
			case XOFAccAdd32:
				acc4x16Add32AVX512(out, 0*64, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx)
				acc4x16Add32AVX512(out, 1*64, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx)
				acc4x16Add32AVX512(out, 2*64, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx)
				acc4x16Add32AVX512(out, 3*64, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx)
			case XOFAccSub32:
				acc4x16Sub32AVX512(out, 0*64, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx)
				acc4x16Sub32AVX512(out, 1*64, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx)
				acc4x16Sub32AVX512(out, 2*64, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx)
				acc4x16Sub32AVX512(out, 3*64, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx)
			case XOFAccMulAdd32:
				wv := archsimd.BroadcastUint32x8(weight)
				acc4x16MulAdd32AVX512(out, 0*64, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx, wv)
				acc4x16MulAdd32AVX512(out, 1*64, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx, wv)
				acc4x16MulAdd32AVX512(out, 2*64, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx, wv)
				acc4x16MulAdd32AVX512(out, 3*64, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx, wv)
			}
		}

		v8 = v8.Xor(archsimd.LoadUint32x16Array(&cvVec[0]))
		v9 = v9.Xor(archsimd.LoadUint32x16Array(&cvVec[1]))
		v10 = v10.Xor(archsimd.LoadUint32x16Array(&cvVec[2]))
		v11 = v11.Xor(archsimd.LoadUint32x16Array(&cvVec[3]))
		v12 = v12.Xor(archsimd.LoadUint32x16Array(&cvVec[4]))
		v13 = v13.Xor(archsimd.LoadUint32x16Array(&cvVec[5]))
		v14 = v14.Xor(archsimd.LoadUint32x16Array(&cvVec[6]))
		v15 = v15.Xor(archsimd.LoadUint32x16Array(&cvVec[7]))
		{
			a0 := v8.InterleaveLoGrouped(v9).ReshapeToUint64s()
			a1 := v8.InterleaveHiGrouped(v9).ReshapeToUint64s()
			a2 := v10.InterleaveLoGrouped(v11).ReshapeToUint64s()
			a3 := v10.InterleaveHiGrouped(v11).ReshapeToUint64s()
			a4 := v12.InterleaveLoGrouped(v13).ReshapeToUint64s()
			a5 := v12.InterleaveHiGrouped(v13).ReshapeToUint64s()
			a6 := v14.InterleaveLoGrouped(v15).ReshapeToUint64s()
			a7 := v14.InterleaveHiGrouped(v15).ReshapeToUint64s()
			switch op {
			case XOFAccAdd16:
				acc4x16Add16AVX512(out, 0*64+32, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx)
				acc4x16Add16AVX512(out, 1*64+32, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx)
				acc4x16Add16AVX512(out, 2*64+32, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx)
				acc4x16Add16AVX512(out, 3*64+32, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx)
			case XOFAccSub16:
				acc4x16Sub16AVX512(out, 0*64+32, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx)
				acc4x16Sub16AVX512(out, 1*64+32, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx)
				acc4x16Sub16AVX512(out, 2*64+32, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx)
				acc4x16Sub16AVX512(out, 3*64+32, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx)
			case XOFAccMulAdd16:
				wv := archsimd.BroadcastUint16x16(uint16(weight))
				acc4x16MulAdd16AVX512(out, 0*64+32, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx, wv)
				acc4x16MulAdd16AVX512(out, 1*64+32, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx, wv)
				acc4x16MulAdd16AVX512(out, 2*64+32, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx, wv)
				acc4x16MulAdd16AVX512(out, 3*64+32, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx, wv)
			case XOFAccAdd32:
				acc4x16Add32AVX512(out, 0*64+32, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx)
				acc4x16Add32AVX512(out, 1*64+32, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx)
				acc4x16Add32AVX512(out, 2*64+32, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx)
				acc4x16Add32AVX512(out, 3*64+32, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx)
			case XOFAccSub32:
				acc4x16Sub32AVX512(out, 0*64+32, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx)
				acc4x16Sub32AVX512(out, 1*64+32, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx)
				acc4x16Sub32AVX512(out, 2*64+32, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx)
				acc4x16Sub32AVX512(out, 3*64+32, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx)
			case XOFAccMulAdd32:
				wv := archsimd.BroadcastUint32x8(weight)
				acc4x16MulAdd32AVX512(out, 0*64+32, a0.InterleaveLoGrouped(a2), a4.InterleaveLoGrouped(a6), loIdx, hiIdx, wv)
				acc4x16MulAdd32AVX512(out, 1*64+32, a0.InterleaveHiGrouped(a2), a4.InterleaveHiGrouped(a6), loIdx, hiIdx, wv)
				acc4x16MulAdd32AVX512(out, 2*64+32, a1.InterleaveLoGrouped(a3), a5.InterleaveLoGrouped(a7), loIdx, hiIdx, wv)
				acc4x16MulAdd32AVX512(out, 3*64+32, a1.InterleaveHiGrouped(a3), a5.InterleaveHiGrouped(a7), loIdx, hiIdx, wv)
			}
		}

		ctrLo = ctrLo.Add(archsimd.LoadUint32x16Array(&inc16Vec16))
	}
}

// -----------------------------------------------------------------------------
// AVX2 (8-way fused XOF-accumulate, stack-local scratch with zero sync.Pool)
// -----------------------------------------------------------------------------

// xofAccAVX2Scratch occupies Go's 1024-byte heap size class (928 bytes),
// guaranteeing 64-byte alignment so 256-bit YMM loads/stores to r8/d/mv/cv
// never split cache lines on Zen 3 / Haswell+ AVX2 hosts.
type xofAccAVX2Scratch struct {
	r8 [32]int8
	d  [4][8]uint32
	mv [16][8]uint32
	cv [8][8]uint32
}

var xofAccAVX2ScratchPool = sync.Pool{
	New: func() any {
		return &xofAccAVX2Scratch{r8: rot8Mask32}
	},
}

func acc8HalfAdd16AVX2(out []byte, off int, v0, v1, v2, v3, v4, v5, v6, v7 archsimd.Uint32x8) {
	accAdd16YMM((*[32]byte)(out[0*64+off:0*64+off+32]), v0)
	accAdd16YMM((*[32]byte)(out[1*64+off:1*64+off+32]), v1)
	accAdd16YMM((*[32]byte)(out[2*64+off:2*64+off+32]), v2)
	accAdd16YMM((*[32]byte)(out[3*64+off:3*64+off+32]), v3)
	accAdd16YMM((*[32]byte)(out[4*64+off:4*64+off+32]), v4)
	accAdd16YMM((*[32]byte)(out[5*64+off:5*64+off+32]), v5)
	accAdd16YMM((*[32]byte)(out[6*64+off:6*64+off+32]), v6)
	accAdd16YMM((*[32]byte)(out[7*64+off:7*64+off+32]), v7)
}

func acc8HalfSub16AVX2(out []byte, off int, v0, v1, v2, v3, v4, v5, v6, v7 archsimd.Uint32x8) {
	accSub16YMM((*[32]byte)(out[0*64+off:0*64+off+32]), v0)
	accSub16YMM((*[32]byte)(out[1*64+off:1*64+off+32]), v1)
	accSub16YMM((*[32]byte)(out[2*64+off:2*64+off+32]), v2)
	accSub16YMM((*[32]byte)(out[3*64+off:3*64+off+32]), v3)
	accSub16YMM((*[32]byte)(out[4*64+off:4*64+off+32]), v4)
	accSub16YMM((*[32]byte)(out[5*64+off:5*64+off+32]), v5)
	accSub16YMM((*[32]byte)(out[6*64+off:6*64+off+32]), v6)
	accSub16YMM((*[32]byte)(out[7*64+off:7*64+off+32]), v7)
}

func acc8HalfMulAdd16AVX2(out []byte, off int, v0, v1, v2, v3, v4, v5, v6, v7 archsimd.Uint32x8, weight uint16) {
	wv := archsimd.BroadcastUint16x16(weight)
	accMulAdd16YMM((*[32]byte)(out[0*64+off:0*64+off+32]), v0, wv)
	accMulAdd16YMM((*[32]byte)(out[1*64+off:1*64+off+32]), v1, wv)
	accMulAdd16YMM((*[32]byte)(out[2*64+off:2*64+off+32]), v2, wv)
	accMulAdd16YMM((*[32]byte)(out[3*64+off:3*64+off+32]), v3, wv)
	accMulAdd16YMM((*[32]byte)(out[4*64+off:4*64+off+32]), v4, wv)
	accMulAdd16YMM((*[32]byte)(out[5*64+off:5*64+off+32]), v5, wv)
	accMulAdd16YMM((*[32]byte)(out[6*64+off:6*64+off+32]), v6, wv)
	accMulAdd16YMM((*[32]byte)(out[7*64+off:7*64+off+32]), v7, wv)
}

func acc8HalfAdd32AVX2(out []byte, off int, v0, v1, v2, v3, v4, v5, v6, v7 archsimd.Uint32x8) {
	accAdd32YMM((*[32]byte)(out[0*64+off:0*64+off+32]), v0)
	accAdd32YMM((*[32]byte)(out[1*64+off:1*64+off+32]), v1)
	accAdd32YMM((*[32]byte)(out[2*64+off:2*64+off+32]), v2)
	accAdd32YMM((*[32]byte)(out[3*64+off:3*64+off+32]), v3)
	accAdd32YMM((*[32]byte)(out[4*64+off:4*64+off+32]), v4)
	accAdd32YMM((*[32]byte)(out[5*64+off:5*64+off+32]), v5)
	accAdd32YMM((*[32]byte)(out[6*64+off:6*64+off+32]), v6)
	accAdd32YMM((*[32]byte)(out[7*64+off:7*64+off+32]), v7)
}

func acc8HalfSub32AVX2(out []byte, off int, v0, v1, v2, v3, v4, v5, v6, v7 archsimd.Uint32x8) {
	accSub32YMM((*[32]byte)(out[0*64+off:0*64+off+32]), v0)
	accSub32YMM((*[32]byte)(out[1*64+off:1*64+off+32]), v1)
	accSub32YMM((*[32]byte)(out[2*64+off:2*64+off+32]), v2)
	accSub32YMM((*[32]byte)(out[3*64+off:3*64+off+32]), v3)
	accSub32YMM((*[32]byte)(out[4*64+off:4*64+off+32]), v4)
	accSub32YMM((*[32]byte)(out[5*64+off:5*64+off+32]), v5)
	accSub32YMM((*[32]byte)(out[6*64+off:6*64+off+32]), v6)
	accSub32YMM((*[32]byte)(out[7*64+off:7*64+off+32]), v7)
}

func acc8HalfMulAdd32AVX2(out []byte, off int, v0, v1, v2, v3, v4, v5, v6, v7 archsimd.Uint32x8, weight uint32) {
	wv := archsimd.BroadcastUint32x8(weight)
	accMulAdd32YMM((*[32]byte)(out[0*64+off:0*64+off+32]), v0, wv)
	accMulAdd32YMM((*[32]byte)(out[1*64+off:1*64+off+32]), v1, wv)
	accMulAdd32YMM((*[32]byte)(out[2*64+off:2*64+off+32]), v2, wv)
	accMulAdd32YMM((*[32]byte)(out[3*64+off:3*64+off+32]), v3, wv)
	accMulAdd32YMM((*[32]byte)(out[4*64+off:4*64+off+32]), v4, wv)
	accMulAdd32YMM((*[32]byte)(out[5*64+off:5*64+off+32]), v5, wv)
	accMulAdd32YMM((*[32]byte)(out[6*64+off:6*64+off+32]), v6, wv)
	accMulAdd32YMM((*[32]byte)(out[7*64+off:7*64+off+32]), v7, wv)
}

func compressBlocksAccAVX2(dst []byte, block *[16]uint32, cv *[8]uint32, counter uint64, blockLen uint32, flags uint32, op XOFAccOp, weight uint32) {
	sc := xofAccAVX2ScratchPool.Get().(*xofAccAVX2Scratch)
	for i := range 16 {
		archsimd.BroadcastUint32x8(block[i]).StoreArray(&sc.mv[i])
	}
	for i := range 8 {
		archsimd.BroadcastUint32x8(cv[i]).StoreArray(&sc.cv[i])
	}
	for off := 0; off < len(dst); off += 512 {
		compressBlocksAcc8AVX2(dst[off:off+512], sc, counter, blockLen, flags, op, weight)
		counter += 8
	}
	xofAccAVX2ScratchPool.Put(sc)
}

//go:noinline
func compressBlocksAcc8AVX2(out []byte, sc *xofAccAVX2Scratch, counter uint64, blockLen uint32, flags uint32, op XOFAccOp, weight uint32) {
	_ = out[511]
	mv := &sc.mv
	d, ctrHi := counters8(counter)
	ctrHi.StoreArray(&sc.d[1])
	archsimd.BroadcastUint32x8(blockLen).StoreArray(&sc.d[2])
	archsimd.BroadcastUint32x8(flags).StoreArray(&sc.d[3])

	v0 := archsimd.LoadUint32x8Array(&sc.cv[0])
	v1 := archsimd.LoadUint32x8Array(&sc.cv[1])
	v2 := archsimd.LoadUint32x8Array(&sc.cv[2])
	v3 := archsimd.LoadUint32x8Array(&sc.cv[3])
	v4 := archsimd.LoadUint32x8Array(&sc.cv[4])
	v5 := archsimd.LoadUint32x8Array(&sc.cv[5])
	v6 := archsimd.LoadUint32x8Array(&sc.cv[6])
	v7 := archsimd.LoadUint32x8Array(&sc.cv[7])
	v8 := archsimd.LoadUint32x8Array(&iv0Vec8)
	v9 := archsimd.LoadUint32x8Array(&iv1Vec8)
	v10 := archsimd.LoadUint32x8Array(&iv2Vec8)
	v11 := archsimd.LoadUint32x8Array(&iv3Vec8)

	r16 := archsimd.LoadInt8x32Array(&rot16Mask32)
	r8 := &sc.r8

	// Unrolled 7 rounds with compile-time constant &mv[k] offsets.
	// Round 0: 0,1,2,3,4,5,6,7 | 8,9,10,11,12,13,14,15
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[0], &mv[1], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[2], &mv[3], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[4], &mv[5], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[6], &mv[7], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[8], &mv[9], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[12], &mv[13], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[14], &mv[15], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[10], &mv[11], r16, r8)

	// Round 1: 2,6,3,10,7,0,4,13 | 1,11,12,5,9,14,15,8
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[2], &mv[6], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[3], &mv[10], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[7], &mv[0], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[4], &mv[13], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[1], &mv[11], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[9], &mv[14], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[15], &mv[8], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[12], &mv[5], r16, r8)

	// Round 2: 3,4,10,12,13,2,7,14 | 6,5,9,0,11,15,8,1
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[3], &mv[4], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[10], &mv[12], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[13], &mv[2], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[7], &mv[14], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[6], &mv[5], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[11], &mv[15], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[8], &mv[1], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[9], &mv[0], r16, r8)

	// Round 3: 10,7,12,9,14,3,13,15 | 4,0,11,2,5,8,1,6
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[10], &mv[7], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[12], &mv[9], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[14], &mv[3], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[13], &mv[15], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[4], &mv[0], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[5], &mv[8], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[1], &mv[6], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[11], &mv[2], r16, r8)

	// Round 4: 12,13,9,11,15,10,14,8 | 7,2,5,3,0,1,6,4
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[12], &mv[13], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[9], &mv[11], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[15], &mv[10], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[14], &mv[8], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[7], &mv[2], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[0], &mv[1], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[6], &mv[4], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[5], &mv[3], r16, r8)

	// Round 5: 9,14,11,5,8,12,15,1 | 13,3,0,10,2,6,4,7
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[9], &mv[14], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[11], &mv[5], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[8], &mv[12], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[15], &mv[1], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[13], &mv[3], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[2], &mv[6], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[4], &mv[7], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[0], &mv[10], r16, r8)

	// Round 6: 11,15,5,0,1,9,8,6 | 14,10,2,12,3,4,7,13
	v0, v4, v8, d = g8AVX2(v0, v4, v8, d, &mv[11], &mv[15], r16, r8)
	d.StoreArray(&sc.d[0])
	v1, v5, v9, d = g8AVX2(v1, v5, v9, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[5], &mv[0], r16, r8)
	d.StoreArray(&sc.d[1])
	v2, v6, v10, d = g8AVX2(v2, v6, v10, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[1], &mv[9], r16, r8)
	d.StoreArray(&sc.d[2])
	v3, v7, v11, d = g8AVX2(v3, v7, v11, archsimd.LoadUint32x8Array(&sc.d[3]), &mv[8], &mv[6], r16, r8)
	v0, v5, v10, d = g8AVX2(v0, v5, v10, d, &mv[14], &mv[10], r16, r8)
	d.StoreArray(&sc.d[3])
	v2, v7, v8, d = g8AVX2(v2, v7, v8, archsimd.LoadUint32x8Array(&sc.d[1]), &mv[3], &mv[4], r16, r8)
	d.StoreArray(&sc.d[1])
	v3, v4, v9, d = g8AVX2(v3, v4, v9, archsimd.LoadUint32x8Array(&sc.d[2]), &mv[7], &mv[13], r16, r8)
	d.StoreArray(&sc.d[2])
	v1, v6, v11, d = g8AVX2(v1, v6, v11, archsimd.LoadUint32x8Array(&sc.d[0]), &mv[2], &mv[12], r16, r8)

	v13 := archsimd.LoadUint32x8Array(&sc.d[1])
	v14 := archsimd.LoadUint32x8Array(&sc.d[2])
	v15 := archsimd.LoadUint32x8Array(&sc.d[3])

	lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7 := transpose8AVX2(
		v0.Xor(v8), v1.Xor(v9), v2.Xor(v10), v3.Xor(v11),
		v4.Xor(d), v5.Xor(v13), v6.Xor(v14), v7.Xor(v15),
	)
	switch op {
	case XOFAccAdd16:
		acc8HalfAdd16AVX2(out, 0, lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7)
	case XOFAccSub16:
		acc8HalfSub16AVX2(out, 0, lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7)
	case XOFAccMulAdd16:
		acc8HalfMulAdd16AVX2(out, 0, lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7, uint16(weight))
	case XOFAccAdd32:
		acc8HalfAdd32AVX2(out, 0, lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7)
	case XOFAccSub32:
		acc8HalfSub32AVX2(out, 0, lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7)
	case XOFAccMulAdd32:
		acc8HalfMulAdd32AVX2(out, 0, lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7, weight)
	}

	hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7 := transpose8AVX2(
		v8.Xor(archsimd.LoadUint32x8Array(&sc.cv[0])),
		v9.Xor(archsimd.LoadUint32x8Array(&sc.cv[1])),
		v10.Xor(archsimd.LoadUint32x8Array(&sc.cv[2])),
		v11.Xor(archsimd.LoadUint32x8Array(&sc.cv[3])),
		d.Xor(archsimd.LoadUint32x8Array(&sc.cv[4])),
		v13.Xor(archsimd.LoadUint32x8Array(&sc.cv[5])),
		v14.Xor(archsimd.LoadUint32x8Array(&sc.cv[6])),
		v15.Xor(archsimd.LoadUint32x8Array(&sc.cv[7])),
	)
	switch op {
	case XOFAccAdd16:
		acc8HalfAdd16AVX2(out, 32, hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7)
	case XOFAccSub16:
		acc8HalfSub16AVX2(out, 32, hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7)
	case XOFAccMulAdd16:
		acc8HalfMulAdd16AVX2(out, 32, hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7, uint16(weight))
	case XOFAccAdd32:
		acc8HalfAdd32AVX2(out, 32, hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7)
	case XOFAccSub32:
		acc8HalfSub32AVX2(out, 32, hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7)
	case XOFAccMulAdd32:
		acc8HalfMulAdd32AVX2(out, 32, hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7, weight)
	}
}

// -----------------------------------------------------------------------------
// AVX-only (128-bit XMM fallback for pre-AVX2 x86-64 CPUs)
// -----------------------------------------------------------------------------

func compressBlocksAccAVX(dst []byte, n *Node, op XOFAccOp, weight uint32) {
	ctr := n.Counter
	var blk [BlockSize]byte
	for off := 0; off < len(dst); off += BlockSize {
		sum512NodeCtrIntoAVX(&blk, n, ctr)
		accBlock64AVX(dst[off:off+BlockSize], &blk, op, weight)
		ctr++
	}
}

func accBlock64AVX(d []byte, s *[BlockSize]byte, op XOFAccOp, weight uint32) {
	_ = d[BlockSize-1]
	b0 := archsimd.LoadUint8x16Array((*[16]byte)(s[0:16]))
	b1 := archsimd.LoadUint8x16Array((*[16]byte)(s[16:32]))
	b2 := archsimd.LoadUint8x16Array((*[16]byte)(s[32:48]))
	b3 := archsimd.LoadUint8x16Array((*[16]byte)(s[48:64]))
	switch op {
	case XOFAccAdd16:
		archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint16s().Add(b0.ReshapeToUint16s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint16s().Add(b1.ReshapeToUint16s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint16s().Add(b2.ReshapeToUint16s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint16s().Add(b3.ReshapeToUint16s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	case XOFAccSub16:
		archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint16s().Sub(b0.ReshapeToUint16s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint16s().Sub(b1.ReshapeToUint16s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint16s().Sub(b2.ReshapeToUint16s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint16s().Sub(b3.ReshapeToUint16s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	case XOFAccMulAdd16:
		wv := archsimd.BroadcastUint16x8(uint16(weight))
		archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint16s().Add(b0.ReshapeToUint16s().Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint16s().Add(b1.ReshapeToUint16s().Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint16s().Add(b2.ReshapeToUint16s().Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint16s().Add(b3.ReshapeToUint16s().Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	case XOFAccAdd32:
		archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint32s().Add(b0.ReshapeToUint32s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint32s().Add(b1.ReshapeToUint32s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint32s().Add(b2.ReshapeToUint32s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint32s().Add(b3.ReshapeToUint32s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	case XOFAccSub32:
		archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint32s().Sub(b0.ReshapeToUint32s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint32s().Sub(b1.ReshapeToUint32s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint32s().Sub(b2.ReshapeToUint32s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint32s().Sub(b3.ReshapeToUint32s()).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	case XOFAccMulAdd32:
		wv := archsimd.BroadcastUint32x4(weight)
		archsimd.LoadUint8x16Array((*[16]byte)(d[0:16])).ReshapeToUint32s().Add(b0.ReshapeToUint32s().Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[0:16]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[16:32])).ReshapeToUint32s().Add(b1.ReshapeToUint32s().Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[16:32]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[32:48])).ReshapeToUint32s().Add(b2.ReshapeToUint32s().Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[32:48]))
		archsimd.LoadUint8x16Array((*[16]byte)(d[48:64])).ReshapeToUint32s().Add(b3.ReshapeToUint32s().Mul(wv)).ReshapeToUint8s().StoreArray((*[16]byte)(d[48:64]))
	}
}
