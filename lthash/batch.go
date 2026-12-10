// SPDX-License-Identifier: Apache-2.0 OR MIT

package lthash

import (
	"sync"
	"sync/atomic"

	"github.com/0xCarbon/blake3/core"
	"github.com/0xCarbon/blake3/internal/parallel"
)

const (
	// parallelBatchMinItems is the minimum batch length that fans out across
	// worker goroutines. Smaller batches run serially directly into the
	// receiver's accumulator with zero heap allocations.
	parallelBatchMinItems = 64

	// parallelItemsPerWorker bounds goroutine fan-out so medium batches do not
	// pay more scheduling/merge overhead than compute time.
	parallelItemsPerWorker = 16

	// batchDynamicChunk is the work-stealing granularity for large batches so
	// skewed item sizes (e.g. mixed 64 B and multi-MiB payloads) stay balanced.
	batchDynamicChunk = 16
)

// WeightedItem pairs an item payload with a signed multiplicity weight for
// bulk weighted ingestion via [Hash16.AddWeightedBatch] and
// [Hash32.AddWeightedBatch].
type WeightedItem struct {
	Data   []byte
	Weight int64
}

type batchOp uint8

const (
	batchAdd16 batchOp = iota
	batchSub16
	batchAdd32
	batchSub32
	batchWeighted16
	batchWeighted32
)

type batchWork struct {
	wg       sync.WaitGroup
	next     atomic.Int64
	core     *ltCore
	items    [][]byte
	weighted []WeightedItem
	locals   [][stateSize]byte
	workers  int
	op       batchOp
	dynamic  bool
}

var batchWorkPool = sync.Pool{
	New: func() any { return new(batchWork) },
}

func (c *ltCore) batchWorkers(n int) int {
	if n < parallelBatchMinItems {
		return 1
	}
	maxW := parallel.ResolveWorkers(int(c.maxThreads))
	if maxW <= 1 {
		return 1
	}
	return min(maxW, n/parallelItemsPerWorker)
}

func (c *ltCore) applyBatch(items [][]byte, op batchOp) {
	n := len(items)
	if n == 0 {
		return
	}
	workers := c.batchWorkers(n)
	if workers <= 1 {
		c.applyItemsRange(&c.state, items, op, int(c.maxThreads))
		return
	}

	w := batchWorkPool.Get().(*batchWork)
	need := workers - 1
	if cap(w.locals) < need {
		w.locals = make([][stateSize]byte, need)
	} else {
		w.locals = w.locals[:need]
	}
	w.core = c
	w.items = items
	w.weighted = nil
	w.workers = workers
	w.op = op
	w.dynamic = n/(batchDynamicChunk*4) >= workers

	if w.dynamic {
		w.next.Store(0)
		w.wg.Add(need)
		for idx := range need {
			go runBatchDynamicWorker(w, idx)
		}
		w.runDynamic(&c.state, op)
	} else {
		w.wg.Add(need)
		for idx := range need {
			go runBatchStaticWorker(w, idx)
		}
		lo := batchSplit(n, need, workers)
		c.applyItemsRange(&c.state, items[lo:n], op, 1)
	}
	w.wg.Wait()

	for idx := range need {
		switch op {
		case batchAdd16:
			add16(&c.state, &w.locals[idx])
		case batchSub16:
			sub16(&c.state, &w.locals[idx])
		case batchAdd32:
			add32(&c.state, &w.locals[idx])
		case batchSub32:
			sub32(&c.state, &w.locals[idx])
		}
	}

	w.core = nil
	w.items = nil
	batchWorkPool.Put(w)
}

func (c *ltCore) applyWeightedBatch(items []WeightedItem, op batchOp) {
	n := len(items)
	if n == 0 {
		return
	}
	workers := c.batchWorkers(n)
	if workers <= 1 {
		c.applyWeightedRange(&c.state, items, op, int(c.maxThreads))
		return
	}

	w := batchWorkPool.Get().(*batchWork)
	need := workers - 1
	if cap(w.locals) < need {
		w.locals = make([][stateSize]byte, need)
	} else {
		w.locals = w.locals[:need]
	}
	w.core = c
	w.items = nil
	w.weighted = items
	w.workers = workers
	w.op = op
	w.dynamic = n/(batchDynamicChunk*4) >= workers

	if w.dynamic {
		w.next.Store(0)
		w.wg.Add(need)
		for idx := range need {
			go runBatchDynamicWorker(w, idx)
		}
		w.runDynamic(&c.state, op)
	} else {
		w.wg.Add(need)
		for idx := range need {
			go runBatchStaticWorker(w, idx)
		}
		lo := batchSplit(n, need, workers)
		c.applyWeightedRange(&c.state, items[lo:n], op, 1)
	}
	w.wg.Wait()

	for idx := range need {
		if op == batchWeighted16 {
			add16(&c.state, &w.locals[idx])
		} else {
			add32(&c.state, &w.locals[idx])
		}
	}

	w.core = nil
	w.weighted = nil
	batchWorkPool.Put(w)
}

// workerOp maps batchSub16/batchSub32 to additive accumulation into a worker's
// zero-initialized local state; the final merge subtracts the local sum.
func workerOp(op batchOp) batchOp {
	switch op {
	case batchSub16:
		return batchAdd16
	case batchSub32:
		return batchAdd32
	default:
		return op
	}
}

// batchSplit computes the idx-th partition boundary of [0, n) across workers
// without intermediate multiplication overflow on 32-bit platforms.
func batchSplit(n, idx, workers int) int {
	q, r := n/workers, n%workers
	return q*idx + min(idx, r)
}

func runBatchStaticWorker(w *batchWork, idx int) {
	defer w.wg.Done()
	local := &w.locals[idx]
	clear(local[:])
	op := workerOp(w.op)
	if w.weighted != nil {
		n := len(w.weighted)
		lo := batchSplit(n, idx, w.workers)
		hi := batchSplit(n, idx+1, w.workers)
		w.core.applyWeightedRange(local, w.weighted[lo:hi], op, 1)
		return
	}
	n := len(w.items)
	lo := batchSplit(n, idx, w.workers)
	hi := batchSplit(n, idx+1, w.workers)
	w.core.applyItemsRange(local, w.items[lo:hi], op, 1)
}

func runBatchDynamicWorker(w *batchWork, idx int) {
	defer w.wg.Done()
	local := &w.locals[idx]
	clear(local[:])
	w.runDynamic(local, workerOp(w.op))
}

func (w *batchWork) runDynamic(dst *[stateSize]byte, op batchOp) {
	if w.weighted != nil {
		n := len(w.weighted)
		for {
			start := w.next.Add(batchDynamicChunk) - batchDynamicChunk
			if start >= int64(n) {
				return
			}
			lo := int(start)
			hi := lo + min(batchDynamicChunk, n-lo)
			w.core.applyWeightedRange(dst, w.weighted[lo:hi], op, 1)
		}
	}
	n := len(w.items)
	for {
		start := w.next.Add(batchDynamicChunk) - batchDynamicChunk
		if start >= int64(n) {
			return
		}
		lo := int(start)
		hi := lo + min(batchDynamicChunk, n-lo)
		w.core.applyItemsRange(dst, w.items[lo:hi], op, 1)
	}
}

func (c *ltCore) applyItemsRange(dst *[stateSize]byte, items [][]byte, op batchOp, maxThreads int) {
	var accOp core.XOFAccOp
	switch op {
	case batchAdd16:
		accOp = core.XOFAccAdd16
	case batchSub16:
		accOp = core.XOFAccSub16
	case batchAdd32:
		accOp = core.XOFAccAdd32
	case batchSub32:
		accOp = core.XOFAccSub32
	}
	for _, item := range items {
		c.accItem(dst, item, accOp, 1, maxThreads)
	}
}

func (c *ltCore) applyWeightedRange(dst *[stateSize]byte, items []WeightedItem, op batchOp, maxThreads int) {
	if op == batchWeighted16 {
		for _, it := range items {
			w := uint16(it.Weight)
			switch w {
			case 0:
				continue
			case 1:
				c.accItem(dst, it.Data, core.XOFAccAdd16, 1, maxThreads)
			case 0xffff:
				c.accItem(dst, it.Data, core.XOFAccSub16, 1, maxThreads)
			default:
				c.accItem(dst, it.Data, core.XOFAccMulAdd16, uint32(w), maxThreads)
			}
		}
		return
	}
	for _, it := range items {
		w := uint32(it.Weight)
		switch w {
		case 0:
			continue
		case 1:
			c.accItem(dst, it.Data, core.XOFAccAdd32, 1, maxThreads)
		case 0xffffffff:
			c.accItem(dst, it.Data, core.XOFAccSub32, 1, maxThreads)
		default:
			c.accItem(dst, it.Data, core.XOFAccMulAdd32, w, maxThreads)
		}
	}
}
