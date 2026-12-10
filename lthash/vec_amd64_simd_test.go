// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build amd64 && goexperiment.simd

package lthash

import "testing"

func TestAMD64VecTiersParity(t *testing.T) {
	type tier16 struct {
		name    string
		enabled bool
		add     func(dst, src *[stateSize]byte)
		sub     func(dst, src *[stateSize]byte)
		mulAdd  func(dst, src *[stateSize]byte, weight uint16)
	}
	type tier32 struct {
		name    string
		enabled bool
		add     func(dst, src *[stateSize]byte)
		sub     func(dst, src *[stateSize]byte)
		mulAdd  func(dst, src *[stateSize]byte, weight uint32)
	}

	tiers16 := []tier16{
		{"AVX", haveAVX, add16AVX, sub16AVX, mulAdd16AVX},
		{"AVX2", haveAVX2, add16AVX2, sub16AVX2, mulAdd16AVX2},
		{"AVX512", haveAVX512, add16AVX512, sub16AVX512, mulAdd16AVX512},
	}
	tiers32 := []tier32{
		{"AVX", haveAVX, add32AVX, sub32AVX, mulAdd32AVX},
		{"AVX2", haveAVX2, add32AVX2, sub32AVX2, mulAdd32AVX2},
		{"AVX512", haveAVX512, add32AVX512, sub32AVX512, mulAdd32AVX512},
	}

	a16 := fillState16(0xffff, 0xfffe, 0x0000, 0x0001, 0x8000, 0x7fff, 0xffff, 0x0000)
	b16 := fillState16(0x0001, 0xffff, 0xffff, 0x8000, 0x8000, 0x7fff, 0x0001, 0xffff)
	for _, tier := range tiers16 {
		if !tier.enabled {
			continue
		}
		got, want := a16, a16
		tier.add(&got, &b16)
		naiveAdd16(&want, &b16)
		if got != want {
			t.Fatalf("%s add16 mismatch", tier.name)
		}

		got, want = a16, a16
		tier.sub(&got, &b16)
		naiveSub16(&want, &b16)
		if got != want {
			t.Fatalf("%s sub16 mismatch", tier.name)
		}

		// Self-aliasing on adversarial state.
		got, want = a16, a16
		tier.add(&got, &got)
		naiveAdd16(&want, &want)
		if got != want {
			t.Fatalf("%s self-aliased add16 mismatch", tier.name)
		}
		got = a16
		tier.sub(&got, &got)
		if got != ([stateSize]byte{}) {
			t.Fatalf("%s self-aliased sub16 mismatch", tier.name)
		}

		for _, w := range []uint16{0, 1, 2, 0x7fff, 0x8000, 0xfffe, 0xffff} {
			got, want = a16, a16
			tier.mulAdd(&got, &b16, w)
			naiveMulAdd16(&want, &b16, w)
			if got != want {
				t.Fatalf("%s mulAdd16(%#x) mismatch", tier.name, w)
			}
			got, want = a16, a16
			tier.mulAdd(&got, &got, w)
			naiveMulAdd16(&want, &want, w)
			if got != want {
				t.Fatalf("%s self-aliased mulAdd16(%#x) mismatch", tier.name, w)
			}
		}
	}

	a32 := fillState32(0xffffffff, 0xfffffffe, 0x00000000, 0x00000001, 0x80000000, 0x7fffffff, 0xffffffff, 0x00000000)
	b32 := fillState32(0x00000001, 0xffffffff, 0xffffffff, 0x80000000, 0x80000000, 0x7fffffff, 0x00000001, 0xffffffff)
	for _, tier := range tiers32 {
		if !tier.enabled {
			continue
		}
		got, want := a32, a32
		tier.add(&got, &b32)
		naiveAdd32(&want, &b32)
		if got != want {
			t.Fatalf("%s add32 mismatch", tier.name)
		}

		got, want = a32, a32
		tier.sub(&got, &b32)
		naiveSub32(&want, &b32)
		if got != want {
			t.Fatalf("%s sub32 mismatch", tier.name)
		}

		got, want = a32, a32
		tier.add(&got, &got)
		naiveAdd32(&want, &want)
		if got != want {
			t.Fatalf("%s self-aliased add32 mismatch", tier.name)
		}
		got = a32
		tier.sub(&got, &got)
		if got != ([stateSize]byte{}) {
			t.Fatalf("%s self-aliased sub32 mismatch", tier.name)
		}

		for _, w := range []uint32{0, 1, 2, 0xffff, 0x7fffffff, 0x80000000, 0xfffffffe, 0xffffffff} {
			got, want = a32, a32
			tier.mulAdd(&got, &b32, w)
			naiveMulAdd32(&want, &b32, w)
			if got != want {
				t.Fatalf("%s mulAdd32(%#x) mismatch", tier.name, w)
			}
			got, want = a32, a32
			tier.mulAdd(&got, &got, w)
			naiveMulAdd32(&want, &want, w)
			if got != want {
				t.Fatalf("%s self-aliased mulAdd32(%#x) mismatch", tier.name, w)
			}
		}
	}
}
