// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build !goexperiment.simd || (!amd64 && !arm64 && !wasm)

package lthash

func add16(dst, src *[stateSize]byte)                   { add16Generic(dst, src) }
func sub16(dst, src *[stateSize]byte)                   { sub16Generic(dst, src) }
func mulAdd16(dst, src *[stateSize]byte, weight uint16) { mulAdd16Generic(dst, src, weight) }
func add32(dst, src *[stateSize]byte)                   { add32Generic(dst, src) }
func sub32(dst, src *[stateSize]byte)                   { sub32Generic(dst, src) }
func mulAdd32(dst, src *[stateSize]byte, weight uint32) { mulAdd32Generic(dst, src, weight) }
