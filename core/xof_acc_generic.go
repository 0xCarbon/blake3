// SPDX-License-Identifier: Apache-2.0 OR MIT

package core

import "encoding/binary"

const (
	xofSWAR16Lo = 0x7fff7fff7fff7fff
	xofSWAR16Hi = 0x8000800080008000
	xofSWAR32Lo = 0x7fffffff7fffffff
	xofSWAR32Hi = 0x8000000080000000
)

func accAdd16Pair(out []byte, w0, w1 uint32) {
	a := binary.LittleEndian.Uint64(out[:8])
	b := uint64(w0) | uint64(w1)<<32
	binary.LittleEndian.PutUint64(out[:8], (a&xofSWAR16Lo+b&xofSWAR16Lo)^((a^b)&xofSWAR16Hi))
}

func accSub16Pair(out []byte, w0, w1 uint32) {
	a := binary.LittleEndian.Uint64(out[:8])
	b := uint64(w0) | uint64(w1)<<32
	binary.LittleEndian.PutUint64(out[:8], ((a|xofSWAR16Hi)-(b&xofSWAR16Lo))^((^a^b)&xofSWAR16Hi))
}

func accMulAdd16Word(out []byte, w uint32, w16 uint16) {
	d0 := binary.LittleEndian.Uint16(out[0:2])
	d1 := binary.LittleEndian.Uint16(out[2:4])
	binary.LittleEndian.PutUint16(out[0:2], d0+uint16(w)*w16)
	binary.LittleEndian.PutUint16(out[2:4], d1+uint16(w>>16)*w16)
}

func accAdd32Pair(out []byte, w0, w1 uint32) {
	a := binary.LittleEndian.Uint64(out[:8])
	b := uint64(w0) | uint64(w1)<<32
	binary.LittleEndian.PutUint64(out[:8], (a&xofSWAR32Lo+b&xofSWAR32Lo)^((a^b)&xofSWAR32Hi))
}

func accSub32Pair(out []byte, w0, w1 uint32) {
	a := binary.LittleEndian.Uint64(out[:8])
	b := uint64(w0) | uint64(w1)<<32
	binary.LittleEndian.PutUint64(out[:8], ((a|xofSWAR32Hi)-(b&xofSWAR32Lo))^((^a^b)&xofSWAR32Hi))
}

func accMulAdd32Word(out []byte, w, weight uint32) {
	a := binary.LittleEndian.Uint32(out[:4])
	binary.LittleEndian.PutUint32(out[:4], a+w*weight)
}

func compressBlocksAccGeneric(dst []byte, n *Node, op XOFAccOp, weight uint32) {
	compressBlocksAccGenericCtr(dst, n, n.Counter, op, weight)
}

//go:noinline
func compressBlocksAccTail(dst []byte, n *Node, ctr uint64, op XOFAccOp, weight uint32) {
	compressBlocksAccGenericCtr(dst, n, ctr, op, weight)
}

func compressBlocksAccGenericCtr(dst []byte, n *Node, ctr uint64, op XOFAccOp, weight uint32) {
	if op > XOFAccMulAdd32 || len(dst) == 0 {
		return
	}
	cv := &n.CV
	full := len(dst) &^ (BlockSize - 1)
	switch op {
	case XOFAccAdd16:
		for off := 0; off < full; off += BlockSize {
			s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(cv, &n.Block, ctr, n.BlockLen, n.Flags)
			out := dst[off : off+BlockSize]
			_ = out[BlockSize-1]
			accAdd16Pair(out[0:], s0^s8, s1^s9)
			accAdd16Pair(out[8:], s2^s10, s3^s11)
			accAdd16Pair(out[16:], s4^s12, s5^s13)
			accAdd16Pair(out[24:], s6^s14, s7^s15)
			accAdd16Pair(out[32:], s8^cv[0], s9^cv[1])
			accAdd16Pair(out[40:], s10^cv[2], s11^cv[3])
			accAdd16Pair(out[48:], s12^cv[4], s13^cv[5])
			accAdd16Pair(out[56:], s14^cv[6], s15^cv[7])
			ctr++
		}
	case XOFAccSub16:
		for off := 0; off < full; off += BlockSize {
			s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(cv, &n.Block, ctr, n.BlockLen, n.Flags)
			out := dst[off : off+BlockSize]
			_ = out[BlockSize-1]
			accSub16Pair(out[0:], s0^s8, s1^s9)
			accSub16Pair(out[8:], s2^s10, s3^s11)
			accSub16Pair(out[16:], s4^s12, s5^s13)
			accSub16Pair(out[24:], s6^s14, s7^s15)
			accSub16Pair(out[32:], s8^cv[0], s9^cv[1])
			accSub16Pair(out[40:], s10^cv[2], s11^cv[3])
			accSub16Pair(out[48:], s12^cv[4], s13^cv[5])
			accSub16Pair(out[56:], s14^cv[6], s15^cv[7])
			ctr++
		}
	case XOFAccMulAdd16:
		w16 := uint16(weight)
		for off := 0; off < full; off += BlockSize {
			s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(cv, &n.Block, ctr, n.BlockLen, n.Flags)
			out := dst[off : off+BlockSize]
			_ = out[BlockSize-1]
			accMulAdd16Word(out[0:], s0^s8, w16)
			accMulAdd16Word(out[4:], s1^s9, w16)
			accMulAdd16Word(out[8:], s2^s10, w16)
			accMulAdd16Word(out[12:], s3^s11, w16)
			accMulAdd16Word(out[16:], s4^s12, w16)
			accMulAdd16Word(out[20:], s5^s13, w16)
			accMulAdd16Word(out[24:], s6^s14, w16)
			accMulAdd16Word(out[28:], s7^s15, w16)
			accMulAdd16Word(out[32:], s8^cv[0], w16)
			accMulAdd16Word(out[36:], s9^cv[1], w16)
			accMulAdd16Word(out[40:], s10^cv[2], w16)
			accMulAdd16Word(out[44:], s11^cv[3], w16)
			accMulAdd16Word(out[48:], s12^cv[4], w16)
			accMulAdd16Word(out[52:], s13^cv[5], w16)
			accMulAdd16Word(out[56:], s14^cv[6], w16)
			accMulAdd16Word(out[60:], s15^cv[7], w16)
			ctr++
		}
	case XOFAccAdd32:
		for off := 0; off < full; off += BlockSize {
			s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(cv, &n.Block, ctr, n.BlockLen, n.Flags)
			out := dst[off : off+BlockSize]
			_ = out[BlockSize-1]
			accAdd32Pair(out[0:], s0^s8, s1^s9)
			accAdd32Pair(out[8:], s2^s10, s3^s11)
			accAdd32Pair(out[16:], s4^s12, s5^s13)
			accAdd32Pair(out[24:], s6^s14, s7^s15)
			accAdd32Pair(out[32:], s8^cv[0], s9^cv[1])
			accAdd32Pair(out[40:], s10^cv[2], s11^cv[3])
			accAdd32Pair(out[48:], s12^cv[4], s13^cv[5])
			accAdd32Pair(out[56:], s14^cv[6], s15^cv[7])
			ctr++
		}
	case XOFAccSub32:
		for off := 0; off < full; off += BlockSize {
			s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(cv, &n.Block, ctr, n.BlockLen, n.Flags)
			out := dst[off : off+BlockSize]
			_ = out[BlockSize-1]
			accSub32Pair(out[0:], s0^s8, s1^s9)
			accSub32Pair(out[8:], s2^s10, s3^s11)
			accSub32Pair(out[16:], s4^s12, s5^s13)
			accSub32Pair(out[24:], s6^s14, s7^s15)
			accSub32Pair(out[32:], s8^cv[0], s9^cv[1])
			accSub32Pair(out[40:], s10^cv[2], s11^cv[3])
			accSub32Pair(out[48:], s12^cv[4], s13^cv[5])
			accSub32Pair(out[56:], s14^cv[6], s15^cv[7])
			ctr++
		}
	case XOFAccMulAdd32:
		for off := 0; off < full; off += BlockSize {
			s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(cv, &n.Block, ctr, n.BlockLen, n.Flags)
			out := dst[off : off+BlockSize]
			_ = out[BlockSize-1]
			accMulAdd32Word(out[0:], s0^s8, weight)
			accMulAdd32Word(out[4:], s1^s9, weight)
			accMulAdd32Word(out[8:], s2^s10, weight)
			accMulAdd32Word(out[12:], s3^s11, weight)
			accMulAdd32Word(out[16:], s4^s12, weight)
			accMulAdd32Word(out[20:], s5^s13, weight)
			accMulAdd32Word(out[24:], s6^s14, weight)
			accMulAdd32Word(out[28:], s7^s15, weight)
			accMulAdd32Word(out[32:], s8^cv[0], weight)
			accMulAdd32Word(out[36:], s9^cv[1], weight)
			accMulAdd32Word(out[40:], s10^cv[2], weight)
			accMulAdd32Word(out[44:], s11^cv[3], weight)
			accMulAdd32Word(out[48:], s12^cv[4], weight)
			accMulAdd32Word(out[52:], s13^cv[5], weight)
			accMulAdd32Word(out[56:], s14^cv[6], weight)
			accMulAdd32Word(out[60:], s15^cv[7], weight)
			ctr++
		}
	}
	if tail := dst[full:]; len(tail) > 0 {
		var blk [BlockSize]byte
		s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(cv, &n.Block, ctr, n.BlockLen, n.Flags)
		putDigest64(&blk, cv, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
		switch op {
		case XOFAccAdd16:
			for i := 0; i+2 <= len(tail); i += 2 {
				binary.LittleEndian.PutUint16(tail[i:], binary.LittleEndian.Uint16(tail[i:])+binary.LittleEndian.Uint16(blk[i:]))
			}
		case XOFAccSub16:
			for i := 0; i+2 <= len(tail); i += 2 {
				binary.LittleEndian.PutUint16(tail[i:], binary.LittleEndian.Uint16(tail[i:])-binary.LittleEndian.Uint16(blk[i:]))
			}
		case XOFAccMulAdd16:
			w16 := uint16(weight)
			for i := 0; i+2 <= len(tail); i += 2 {
				binary.LittleEndian.PutUint16(tail[i:], binary.LittleEndian.Uint16(tail[i:])+binary.LittleEndian.Uint16(blk[i:])*w16)
			}
		case XOFAccAdd32:
			for i := 0; i+4 <= len(tail); i += 4 {
				binary.LittleEndian.PutUint32(tail[i:], binary.LittleEndian.Uint32(tail[i:])+binary.LittleEndian.Uint32(blk[i:]))
			}
		case XOFAccSub32:
			for i := 0; i+4 <= len(tail); i += 4 {
				binary.LittleEndian.PutUint32(tail[i:], binary.LittleEndian.Uint32(tail[i:])-binary.LittleEndian.Uint32(blk[i:]))
			}
		case XOFAccMulAdd32:
			for i := 0; i+4 <= len(tail); i += 4 {
				binary.LittleEndian.PutUint32(tail[i:], binary.LittleEndian.Uint32(tail[i:])+binary.LittleEndian.Uint32(blk[i:])*weight)
			}
		}
	}
}
