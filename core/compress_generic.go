package core

import (
	"encoding/binary"
	"math/bits"
)

func loadBlockWords(block *[16]uint32, src []byte) {
	_ = src[63]
	block[0] = binary.LittleEndian.Uint32(src[0:])
	block[1] = binary.LittleEndian.Uint32(src[4:])
	block[2] = binary.LittleEndian.Uint32(src[8:])
	block[3] = binary.LittleEndian.Uint32(src[12:])
	block[4] = binary.LittleEndian.Uint32(src[16:])
	block[5] = binary.LittleEndian.Uint32(src[20:])
	block[6] = binary.LittleEndian.Uint32(src[24:])
	block[7] = binary.LittleEndian.Uint32(src[28:])
	block[8] = binary.LittleEndian.Uint32(src[32:])
	block[9] = binary.LittleEndian.Uint32(src[36:])
	block[10] = binary.LittleEndian.Uint32(src[40:])
	block[11] = binary.LittleEndian.Uint32(src[44:])
	block[12] = binary.LittleEndian.Uint32(src[48:])
	block[13] = binary.LittleEndian.Uint32(src[52:])
	block[14] = binary.LittleEndian.Uint32(src[56:])
	block[15] = binary.LittleEndian.Uint32(src[60:])
}

func compressRoundsGeneric(cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) (
	s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 uint32,
) {
	s0, s1, s2, s3 = cv[0], cv[1], cv[2], cv[3]
	s4, s5, s6, s7 = cv[4], cv[5], cv[6], cv[7]
	s8, s9, s10, s11 = IV[0], IV[1], IV[2], IV[3]
	s12, s13, s14, s15 = uint32(counter), uint32(counter>>32), blockLen, flags

	// Round 1
	// columns
	s0 += s4 + block[0]
	s12 = bits.RotateLeft32(s12^s0, 16)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 20)
	s0 += s4 + block[1]
	s12 = bits.RotateLeft32(s12^s0, 24)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 25)
	s1 += s5 + block[2]
	s13 = bits.RotateLeft32(s13^s1, 16)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 20)
	s1 += s5 + block[3]
	s13 = bits.RotateLeft32(s13^s1, 24)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 25)
	s2 += s6 + block[4]
	s14 = bits.RotateLeft32(s14^s2, 16)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 20)
	s2 += s6 + block[5]
	s14 = bits.RotateLeft32(s14^s2, 24)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 25)
	s3 += s7 + block[6]
	s15 = bits.RotateLeft32(s15^s3, 16)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 20)
	s3 += s7 + block[7]
	s15 = bits.RotateLeft32(s15^s3, 24)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 25)
	// diagonals
	s0 += s5 + block[8]
	s15 = bits.RotateLeft32(s15^s0, 16)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 20)
	s0 += s5 + block[9]
	s15 = bits.RotateLeft32(s15^s0, 24)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 25)
	s1 += s6 + block[10]
	s12 = bits.RotateLeft32(s12^s1, 16)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 20)
	s1 += s6 + block[11]
	s12 = bits.RotateLeft32(s12^s1, 24)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 25)
	s2 += s7 + block[12]
	s13 = bits.RotateLeft32(s13^s2, 16)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 20)
	s2 += s7 + block[13]
	s13 = bits.RotateLeft32(s13^s2, 24)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 25)
	s3 += s4 + block[14]
	s14 = bits.RotateLeft32(s14^s3, 16)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 20)
	s3 += s4 + block[15]
	s14 = bits.RotateLeft32(s14^s3, 24)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 25)

	// Round 2
	s0 += s4 + block[2]
	s12 = bits.RotateLeft32(s12^s0, 16)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 20)
	s0 += s4 + block[6]
	s12 = bits.RotateLeft32(s12^s0, 24)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 25)
	s1 += s5 + block[3]
	s13 = bits.RotateLeft32(s13^s1, 16)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 20)
	s1 += s5 + block[10]
	s13 = bits.RotateLeft32(s13^s1, 24)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 25)
	s2 += s6 + block[7]
	s14 = bits.RotateLeft32(s14^s2, 16)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 20)
	s2 += s6 + block[0]
	s14 = bits.RotateLeft32(s14^s2, 24)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 25)
	s3 += s7 + block[4]
	s15 = bits.RotateLeft32(s15^s3, 16)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 20)
	s3 += s7 + block[13]
	s15 = bits.RotateLeft32(s15^s3, 24)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 25)
	s0 += s5 + block[1]
	s15 = bits.RotateLeft32(s15^s0, 16)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 20)
	s0 += s5 + block[11]
	s15 = bits.RotateLeft32(s15^s0, 24)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 25)
	s1 += s6 + block[12]
	s12 = bits.RotateLeft32(s12^s1, 16)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 20)
	s1 += s6 + block[5]
	s12 = bits.RotateLeft32(s12^s1, 24)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 25)
	s2 += s7 + block[9]
	s13 = bits.RotateLeft32(s13^s2, 16)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 20)
	s2 += s7 + block[14]
	s13 = bits.RotateLeft32(s13^s2, 24)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 25)
	s3 += s4 + block[15]
	s14 = bits.RotateLeft32(s14^s3, 16)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 20)
	s3 += s4 + block[8]
	s14 = bits.RotateLeft32(s14^s3, 24)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 25)

	// Round 3
	s0 += s4 + block[3]
	s12 = bits.RotateLeft32(s12^s0, 16)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 20)
	s0 += s4 + block[4]
	s12 = bits.RotateLeft32(s12^s0, 24)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 25)
	s1 += s5 + block[10]
	s13 = bits.RotateLeft32(s13^s1, 16)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 20)
	s1 += s5 + block[12]
	s13 = bits.RotateLeft32(s13^s1, 24)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 25)
	s2 += s6 + block[13]
	s14 = bits.RotateLeft32(s14^s2, 16)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 20)
	s2 += s6 + block[2]
	s14 = bits.RotateLeft32(s14^s2, 24)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 25)
	s3 += s7 + block[7]
	s15 = bits.RotateLeft32(s15^s3, 16)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 20)
	s3 += s7 + block[14]
	s15 = bits.RotateLeft32(s15^s3, 24)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 25)
	s0 += s5 + block[6]
	s15 = bits.RotateLeft32(s15^s0, 16)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 20)
	s0 += s5 + block[5]
	s15 = bits.RotateLeft32(s15^s0, 24)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 25)
	s1 += s6 + block[9]
	s12 = bits.RotateLeft32(s12^s1, 16)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 20)
	s1 += s6 + block[0]
	s12 = bits.RotateLeft32(s12^s1, 24)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 25)
	s2 += s7 + block[11]
	s13 = bits.RotateLeft32(s13^s2, 16)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 20)
	s2 += s7 + block[15]
	s13 = bits.RotateLeft32(s13^s2, 24)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 25)
	s3 += s4 + block[8]
	s14 = bits.RotateLeft32(s14^s3, 16)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 20)
	s3 += s4 + block[1]
	s14 = bits.RotateLeft32(s14^s3, 24)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 25)

	// Round 4
	s0 += s4 + block[10]
	s12 = bits.RotateLeft32(s12^s0, 16)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 20)
	s0 += s4 + block[7]
	s12 = bits.RotateLeft32(s12^s0, 24)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 25)
	s1 += s5 + block[12]
	s13 = bits.RotateLeft32(s13^s1, 16)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 20)
	s1 += s5 + block[9]
	s13 = bits.RotateLeft32(s13^s1, 24)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 25)
	s2 += s6 + block[14]
	s14 = bits.RotateLeft32(s14^s2, 16)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 20)
	s2 += s6 + block[3]
	s14 = bits.RotateLeft32(s14^s2, 24)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 25)
	s3 += s7 + block[13]
	s15 = bits.RotateLeft32(s15^s3, 16)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 20)
	s3 += s7 + block[15]
	s15 = bits.RotateLeft32(s15^s3, 24)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 25)
	s0 += s5 + block[4]
	s15 = bits.RotateLeft32(s15^s0, 16)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 20)
	s0 += s5 + block[0]
	s15 = bits.RotateLeft32(s15^s0, 24)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 25)
	s1 += s6 + block[11]
	s12 = bits.RotateLeft32(s12^s1, 16)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 20)
	s1 += s6 + block[2]
	s12 = bits.RotateLeft32(s12^s1, 24)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 25)
	s2 += s7 + block[5]
	s13 = bits.RotateLeft32(s13^s2, 16)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 20)
	s2 += s7 + block[8]
	s13 = bits.RotateLeft32(s13^s2, 24)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 25)
	s3 += s4 + block[1]
	s14 = bits.RotateLeft32(s14^s3, 16)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 20)
	s3 += s4 + block[6]
	s14 = bits.RotateLeft32(s14^s3, 24)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 25)

	// Round 5
	s0 += s4 + block[12]
	s12 = bits.RotateLeft32(s12^s0, 16)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 20)
	s0 += s4 + block[13]
	s12 = bits.RotateLeft32(s12^s0, 24)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 25)
	s1 += s5 + block[9]
	s13 = bits.RotateLeft32(s13^s1, 16)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 20)
	s1 += s5 + block[11]
	s13 = bits.RotateLeft32(s13^s1, 24)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 25)
	s2 += s6 + block[15]
	s14 = bits.RotateLeft32(s14^s2, 16)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 20)
	s2 += s6 + block[10]
	s14 = bits.RotateLeft32(s14^s2, 24)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 25)
	s3 += s7 + block[14]
	s15 = bits.RotateLeft32(s15^s3, 16)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 20)
	s3 += s7 + block[8]
	s15 = bits.RotateLeft32(s15^s3, 24)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 25)
	s0 += s5 + block[7]
	s15 = bits.RotateLeft32(s15^s0, 16)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 20)
	s0 += s5 + block[2]
	s15 = bits.RotateLeft32(s15^s0, 24)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 25)
	s1 += s6 + block[5]
	s12 = bits.RotateLeft32(s12^s1, 16)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 20)
	s1 += s6 + block[3]
	s12 = bits.RotateLeft32(s12^s1, 24)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 25)
	s2 += s7 + block[0]
	s13 = bits.RotateLeft32(s13^s2, 16)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 20)
	s2 += s7 + block[1]
	s13 = bits.RotateLeft32(s13^s2, 24)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 25)
	s3 += s4 + block[6]
	s14 = bits.RotateLeft32(s14^s3, 16)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 20)
	s3 += s4 + block[4]
	s14 = bits.RotateLeft32(s14^s3, 24)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 25)

	// Round 6
	s0 += s4 + block[9]
	s12 = bits.RotateLeft32(s12^s0, 16)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 20)
	s0 += s4 + block[14]
	s12 = bits.RotateLeft32(s12^s0, 24)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 25)
	s1 += s5 + block[11]
	s13 = bits.RotateLeft32(s13^s1, 16)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 20)
	s1 += s5 + block[5]
	s13 = bits.RotateLeft32(s13^s1, 24)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 25)
	s2 += s6 + block[8]
	s14 = bits.RotateLeft32(s14^s2, 16)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 20)
	s2 += s6 + block[12]
	s14 = bits.RotateLeft32(s14^s2, 24)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 25)
	s3 += s7 + block[15]
	s15 = bits.RotateLeft32(s15^s3, 16)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 20)
	s3 += s7 + block[1]
	s15 = bits.RotateLeft32(s15^s3, 24)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 25)
	s0 += s5 + block[13]
	s15 = bits.RotateLeft32(s15^s0, 16)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 20)
	s0 += s5 + block[3]
	s15 = bits.RotateLeft32(s15^s0, 24)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 25)
	s1 += s6 + block[0]
	s12 = bits.RotateLeft32(s12^s1, 16)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 20)
	s1 += s6 + block[10]
	s12 = bits.RotateLeft32(s12^s1, 24)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 25)
	s2 += s7 + block[2]
	s13 = bits.RotateLeft32(s13^s2, 16)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 20)
	s2 += s7 + block[6]
	s13 = bits.RotateLeft32(s13^s2, 24)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 25)
	s3 += s4 + block[4]
	s14 = bits.RotateLeft32(s14^s3, 16)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 20)
	s3 += s4 + block[7]
	s14 = bits.RotateLeft32(s14^s3, 24)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 25)

	// Round 7
	s0 += s4 + block[11]
	s12 = bits.RotateLeft32(s12^s0, 16)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 20)
	s0 += s4 + block[15]
	s12 = bits.RotateLeft32(s12^s0, 24)
	s8 += s12
	s4 = bits.RotateLeft32(s4^s8, 25)
	s1 += s5 + block[5]
	s13 = bits.RotateLeft32(s13^s1, 16)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 20)
	s1 += s5 + block[0]
	s13 = bits.RotateLeft32(s13^s1, 24)
	s9 += s13
	s5 = bits.RotateLeft32(s5^s9, 25)
	s2 += s6 + block[1]
	s14 = bits.RotateLeft32(s14^s2, 16)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 20)
	s2 += s6 + block[9]
	s14 = bits.RotateLeft32(s14^s2, 24)
	s10 += s14
	s6 = bits.RotateLeft32(s6^s10, 25)
	s3 += s7 + block[8]
	s15 = bits.RotateLeft32(s15^s3, 16)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 20)
	s3 += s7 + block[6]
	s15 = bits.RotateLeft32(s15^s3, 24)
	s11 += s15
	s7 = bits.RotateLeft32(s7^s11, 25)
	s0 += s5 + block[14]
	s15 = bits.RotateLeft32(s15^s0, 16)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 20)
	s0 += s5 + block[10]
	s15 = bits.RotateLeft32(s15^s0, 24)
	s10 += s15
	s5 = bits.RotateLeft32(s5^s10, 25)
	s1 += s6 + block[2]
	s12 = bits.RotateLeft32(s12^s1, 16)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 20)
	s1 += s6 + block[12]
	s12 = bits.RotateLeft32(s12^s1, 24)
	s11 += s12
	s6 = bits.RotateLeft32(s6^s11, 25)
	s2 += s7 + block[3]
	s13 = bits.RotateLeft32(s13^s2, 16)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 20)
	s2 += s7 + block[4]
	s13 = bits.RotateLeft32(s13^s2, 24)
	s8 += s13
	s7 = bits.RotateLeft32(s7^s8, 25)
	s3 += s4 + block[7]
	s14 = bits.RotateLeft32(s14^s3, 16)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 20)
	s3 += s4 + block[13]
	s14 = bits.RotateLeft32(s14^s3, 24)
	s9 += s14
	s4 = bits.RotateLeft32(s4^s9, 25)
	return
}

func compressNodeGeneric(out *[16]uint32, cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) {
	s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(cv, block, counter, blockLen, flags)
	*out = [16]uint32{
		s0 ^ s8, s1 ^ s9, s2 ^ s10, s3 ^ s11,
		s4 ^ s12, s5 ^ s13, s6 ^ s14, s7 ^ s15,
		s8 ^ cv[0], s9 ^ cv[1], s10 ^ cv[2], s11 ^ cv[3],
		s12 ^ cv[4], s13 ^ cv[5], s14 ^ cv[6], s15 ^ cv[7],
	}
}

func compressChainingValueGeneric(cv *[8]uint32, block *[16]uint32, counter uint64, blockLen uint32, flags uint32) [8]uint32 {
	s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(cv, block, counter, blockLen, flags)
	return [8]uint32{
		s0 ^ s8, s1 ^ s9, s2 ^ s10, s3 ^ s11,
		s4 ^ s12, s5 ^ s13, s6 ^ s14, s7 ^ s15,
	}
}

func putDigest32(out *[32]byte, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 uint32) {
	_ = out[31]
	binary.LittleEndian.PutUint32(out[0:], s0^s8)
	binary.LittleEndian.PutUint32(out[4:], s1^s9)
	binary.LittleEndian.PutUint32(out[8:], s2^s10)
	binary.LittleEndian.PutUint32(out[12:], s3^s11)
	binary.LittleEndian.PutUint32(out[16:], s4^s12)
	binary.LittleEndian.PutUint32(out[20:], s5^s13)
	binary.LittleEndian.PutUint32(out[24:], s6^s14)
	binary.LittleEndian.PutUint32(out[28:], s7^s15)
}

func putDigest64(out *[64]byte, cv *[8]uint32, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 uint32) {
	_ = out[63]
	binary.LittleEndian.PutUint32(out[0:], s0^s8)
	binary.LittleEndian.PutUint32(out[4:], s1^s9)
	binary.LittleEndian.PutUint32(out[8:], s2^s10)
	binary.LittleEndian.PutUint32(out[12:], s3^s11)
	binary.LittleEndian.PutUint32(out[16:], s4^s12)
	binary.LittleEndian.PutUint32(out[20:], s5^s13)
	binary.LittleEndian.PutUint32(out[24:], s6^s14)
	binary.LittleEndian.PutUint32(out[28:], s7^s15)
	binary.LittleEndian.PutUint32(out[32:], s8^cv[0])
	binary.LittleEndian.PutUint32(out[36:], s9^cv[1])
	binary.LittleEndian.PutUint32(out[40:], s10^cv[2])
	binary.LittleEndian.PutUint32(out[44:], s11^cv[3])
	binary.LittleEndian.PutUint32(out[48:], s12^cv[4])
	binary.LittleEndian.PutUint32(out[52:], s13^cv[5])
	binary.LittleEndian.PutUint32(out[56:], s14^cv[6])
	binary.LittleEndian.PutUint32(out[60:], s15^cv[7])
}

func sum256BlockCVIntoGeneric(out *[32]byte, cv *[8]uint32, src []byte, flags uint32) {
	var block [16]uint32
	if len(src) == BlockSize {
		loadBlockWords(&block, src)
	} else {
		var pad [BlockSize]byte
		copy(pad[:], src)
		loadBlockWords(&block, pad[:])
	}
	s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(cv, &block, 0, uint32(len(src)), flags|FlagChunkStart|FlagChunkEnd|FlagRoot)
	putDigest32(out, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
}

func sum256BlockIntoGeneric(out *[32]byte, src []byte) {
	sum256BlockCVIntoGeneric(out, &IV, src, 0)
}

func sum256BlockGeneric(src []byte) (out [32]byte) {
	sum256BlockIntoGeneric(&out, src)
	return out
}

func sum256ChunkCVIntoGeneric(out *[32]byte, key *[8]uint32, src []byte, flags uint32) {
	if len(src) <= BlockSize {
		sum256BlockCVIntoGeneric(out, key, src, flags)
		return
	}
	cv := *key
	blockFlags := flags | FlagChunkStart
	var block [16]uint32
	for len(src) > BlockSize {
		loadBlockWords(&block, src)
		s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(&cv, &block, 0, BlockSize, blockFlags)
		cv[0], cv[1], cv[2], cv[3] = s0^s8, s1^s9, s2^s10, s3^s11
		cv[4], cv[5], cv[6], cv[7] = s4^s12, s5^s13, s6^s14, s7^s15
		blockFlags = flags
		src = src[BlockSize:]
	}
	if len(src) == BlockSize {
		loadBlockWords(&block, src)
	} else {
		var pad [BlockSize]byte
		copy(pad[:], src)
		loadBlockWords(&block, pad[:])
	}
	s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(&cv, &block, 0, uint32(len(src)), flags|FlagChunkEnd|FlagRoot)
	putDigest32(out, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
}

func sum256ChunkIntoGeneric(out *[32]byte, src []byte) {
	sum256ChunkCVIntoGeneric(out, &IV, src, 0)
}

func compressCVBlockGeneric(cv *[8]uint32, src []byte, flags uint32) [8]uint32 {
	var block [16]uint32
	if len(src) == BlockSize {
		loadBlockWords(&block, src)
	} else {
		var pad [BlockSize]byte
		copy(pad[:], src)
		loadBlockWords(&block, pad[:])
	}
	return compressChainingValueGeneric(cv, &block, 0, uint32(len(src)), flags)
}

func sum256ChunkGeneric(src []byte) (out [32]byte) {
	sum256ChunkIntoGeneric(&out, src)
	return out
}

func compressParentCVGeneric(left, right, key *[8]uint32, flags uint32) [8]uint32 {
	var block [16]uint32
	copy(block[:8], left[:])
	copy(block[8:], right[:])
	return compressChainingValueGeneric(key, &block, 0, BlockSize, flags|FlagParent)
}

func sum256ParentGeneric(left, right *[8]uint32) (out [32]byte) {
	var block [16]uint32
	copy(block[:8], left[:])
	copy(block[8:], right[:])
	s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(&IV, &block, 0, BlockSize, FlagParent|FlagRoot)
	putDigest32(&out, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
	return out
}

func sum256NodeGeneric(n *Node) (out [32]byte) {
	s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(&n.CV, &n.Block, n.Counter, n.BlockLen, n.Flags)
	putDigest32(&out, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
	return out
}

func sum512BlockCVIntoGeneric(out *[64]byte, cv *[8]uint32, src []byte, flags uint32) {
	var block [16]uint32
	if len(src) == BlockSize {
		loadBlockWords(&block, src)
	} else {
		var pad [BlockSize]byte
		copy(pad[:], src)
		loadBlockWords(&block, pad[:])
	}
	s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(cv, &block, 0, uint32(len(src)), flags|FlagChunkStart|FlagChunkEnd|FlagRoot)
	putDigest64(out, cv, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
}

func sum512BlockIntoGeneric(out *[64]byte, src []byte) {
	sum512BlockCVIntoGeneric(out, &IV, src, 0)
}

func sum512NodeIntoGeneric(out *[64]byte, n *Node) {
	s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(&n.CV, &n.Block, n.Counter, n.BlockLen, n.Flags)
	putDigest64(out, &n.CV, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
}

func compressChunkBlocksGeneric(cv *[8]uint32, blocks []byte, counter uint64, flags uint32) {
	cur := *cv
	blockFlags := flags | FlagChunkStart
	var block [16]uint32
	for ; len(blocks) >= BlockSize; blocks = blocks[BlockSize:] {
		loadBlockWords(&block, blocks)
		s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(&cur, &block, counter, BlockSize, blockFlags)
		cur[0], cur[1], cur[2], cur[3] = s0^s8, s1^s9, s2^s10, s3^s11
		cur[4], cur[5], cur[6], cur[7] = s4^s12, s5^s13, s6^s14, s7^s15
		blockFlags &^= FlagChunkStart
	}
	*cv = cur
}

func compressChunksGeneric(cvs *[MaxSIMD][8]uint32, buf []byte, n int, key *[8]uint32, counter uint64, flags uint32) {
	for i := range cvs[:n] {
		cvs[i] = ChainingValue(compressChunk(buf[i*ChunkSize:(i+1)*ChunkSize], key, counter+uint64(i), flags))
	}
}

func compressParentsGeneric(cvs *[MaxSIMD][8]uint32, n int, key *[8]uint32, flags uint32) {
	for i := range cvs[:n] {
		cvs[i] = compressParentCVGeneric(&cvs[i*2], &cvs[i*2+1], key, flags)
	}
}

func compressBlocksGeneric(out *[MaxSIMD * BlockSize]byte, n Node) {
	compressBlocksRunGeneric(out[:], &n)
}

func compressBlocksRunGeneric(dst []byte, n *Node) {
	ctr := n.Counter
	for i := 0; i < len(dst); i += BlockSize {
		s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(&n.CV, &n.Block, ctr, n.BlockLen, n.Flags)
		putDigest64((*[64]byte)(dst[i:i+BlockSize]), &n.CV, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
		ctr++
	}
}

func compressBlocksNGeneric(dst []byte, n *Node) {
	ctr := n.Counter
	for len(dst) >= BlockSize {
		s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(&n.CV, &n.Block, ctr, n.BlockLen, n.Flags)
		putDigest64((*[64]byte)(dst[:BlockSize]), &n.CV, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
		dst = dst[BlockSize:]
		ctr++
	}
	if len(dst) > 0 {
		var tmp [BlockSize]byte
		s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15 := compressRoundsGeneric(&n.CV, &n.Block, ctr, n.BlockLen, n.Flags)
		putDigest64(&tmp, &n.CV, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
		copy(dst, tmp[:])
	}
}
