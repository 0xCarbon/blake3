// SPDX-License-Identifier: Apache-2.0 OR MIT

package lthash

import "encoding/binary"

const (
	swar16Lo = 0x7fff7fff7fff7fff
	swar16Hi = 0x8000800080008000
	swar32Lo = 0x7fffffff7fffffff
	swar32Hi = 0x8000000080000000
)

func add16Generic(dst, src *[stateSize]byte) {
	for i := 0; i < stateSize; i += 8 {
		a := binary.LittleEndian.Uint64(dst[i : i+8])
		b := binary.LittleEndian.Uint64(src[i : i+8])
		sum := (a&swar16Lo + b&swar16Lo) ^ ((a ^ b) & swar16Hi)
		binary.LittleEndian.PutUint64(dst[i:i+8], sum)
	}
}

func sub16Generic(dst, src *[stateSize]byte) {
	for i := 0; i < stateSize; i += 8 {
		a := binary.LittleEndian.Uint64(dst[i : i+8])
		b := binary.LittleEndian.Uint64(src[i : i+8])
		diff := ((a | swar16Hi) - (b & swar16Lo)) ^ ((^a ^ b) & swar16Hi)
		binary.LittleEndian.PutUint64(dst[i:i+8], diff)
	}
}

func mulAdd16Generic(dst, src *[stateSize]byte, weight uint16) {
	for i := 0; i < stateSize; i += 8 {
		d0 := binary.LittleEndian.Uint16(dst[i+0 : i+2])
		d1 := binary.LittleEndian.Uint16(dst[i+2 : i+4])
		d2 := binary.LittleEndian.Uint16(dst[i+4 : i+6])
		d3 := binary.LittleEndian.Uint16(dst[i+6 : i+8])
		s0 := binary.LittleEndian.Uint16(src[i+0 : i+2])
		s1 := binary.LittleEndian.Uint16(src[i+2 : i+4])
		s2 := binary.LittleEndian.Uint16(src[i+4 : i+6])
		s3 := binary.LittleEndian.Uint16(src[i+6 : i+8])
		binary.LittleEndian.PutUint16(dst[i+0:i+2], d0+s0*weight)
		binary.LittleEndian.PutUint16(dst[i+2:i+4], d1+s1*weight)
		binary.LittleEndian.PutUint16(dst[i+4:i+6], d2+s2*weight)
		binary.LittleEndian.PutUint16(dst[i+6:i+8], d3+s3*weight)
	}
}

func add32Generic(dst, src *[stateSize]byte) {
	for i := 0; i < stateSize; i += 8 {
		a := binary.LittleEndian.Uint64(dst[i : i+8])
		b := binary.LittleEndian.Uint64(src[i : i+8])
		sum := (a&swar32Lo + b&swar32Lo) ^ ((a ^ b) & swar32Hi)
		binary.LittleEndian.PutUint64(dst[i:i+8], sum)
	}
}

func sub32Generic(dst, src *[stateSize]byte) {
	for i := 0; i < stateSize; i += 8 {
		a := binary.LittleEndian.Uint64(dst[i : i+8])
		b := binary.LittleEndian.Uint64(src[i : i+8])
		diff := ((a | swar32Hi) - (b & swar32Lo)) ^ ((^a ^ b) & swar32Hi)
		binary.LittleEndian.PutUint64(dst[i:i+8], diff)
	}
}

func mulAdd32Generic(dst, src *[stateSize]byte, weight uint32) {
	for i := 0; i < stateSize; i += 8 {
		d0 := binary.LittleEndian.Uint32(dst[i+0 : i+4])
		d1 := binary.LittleEndian.Uint32(dst[i+4 : i+8])
		s0 := binary.LittleEndian.Uint32(src[i+0 : i+4])
		s1 := binary.LittleEndian.Uint32(src[i+4 : i+8])
		binary.LittleEndian.PutUint32(dst[i+0:i+4], d0+s0*weight)
		binary.LittleEndian.PutUint32(dst[i+4:i+8], d1+s1*weight)
	}
}
