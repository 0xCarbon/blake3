// SPDX-License-Identifier: Apache-2.0 OR MIT

//go:build !goexperiment.simd || (!amd64 && !arm64 && !wasm)

package core

func compressBlocksAcc(dst []byte, n *Node, op XOFAccOp, weight uint32) {
	compressBlocksAccGeneric(dst, n, op, weight)
}
