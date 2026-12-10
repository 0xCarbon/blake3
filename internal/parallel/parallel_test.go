// SPDX-License-Identifier: Apache-2.0 OR MIT

package parallel

import (
	"math"
	"reflect"
	"testing"
)

func TestPaddedCVSize(t *testing.T) {
	if sz := reflect.TypeFor[PaddedCV]().Size(); sz != 64 {
		t.Fatalf("sizeof(PaddedCV) = %d, want 64", sz)
	}
}

func TestResolveWorkers(t *testing.T) {
	if w := ResolveWorkers(1); w != 1 {
		t.Fatalf("ResolveWorkers(1) = %d, want 1", w)
	}
	def := ResolveWorkers(0)
	if def < 1 {
		t.Fatalf("ResolveWorkers(0) = %d, want >= 1", def)
	}
	if w := ResolveWorkers(-1); w != def {
		t.Fatalf("ResolveWorkers(-1) = %d, want %d", w, def)
	}
	if w := ResolveWorkers(-5); w != def {
		t.Fatalf("ResolveWorkers(-5) = %d, want %d", w, def)
	}
	if w := ResolveWorkers(math.MinInt); w != def {
		t.Fatalf("ResolveWorkers(MinInt) = %d, want %d", w, def)
	}
	if w := ResolveWorkers(1 << 20); w != def {
		t.Fatalf("ResolveWorkers(1<<20) = %d, want %d", w, def)
	}
	if w := ResolveWorkers(math.MaxInt); w != def {
		t.Fatalf("ResolveWorkers(MaxInt) = %d, want %d", w, def)
	}
	if def >= 2 {
		if w := ResolveWorkers(2); w != 2 {
			t.Fatalf("ResolveWorkers(2) = %d, want 2", w)
		}
	}
}

func TestClampMaxThreads(t *testing.T) {
	if got := ClampMaxThreads(math.MinInt); got != 0 {
		t.Fatalf("ClampMaxThreads(MinInt) = %d, want 0", got)
	}
	if got := ClampMaxThreads(-10); got != 0 {
		t.Fatalf("ClampMaxThreads(-10) = %d, want 0", got)
	}
	if got := ClampMaxThreads(0); got != 0 {
		t.Fatalf("ClampMaxThreads(0) = %d, want 0", got)
	}
	if got := ClampMaxThreads(1); got != 1 {
		t.Fatalf("ClampMaxThreads(1) = %d, want 1", got)
	}
	if got := ClampMaxThreads(4); got != 4 {
		t.Fatalf("ClampMaxThreads(4) = %d, want 4", got)
	}
	if got := ClampMaxThreads(math.MaxInt32); got != math.MaxInt32 {
		t.Fatalf("ClampMaxThreads(MaxInt32) = %d, want %d", got, math.MaxInt32)
	}
	if got := ClampMaxThreads(math.MaxInt); got != math.MaxInt32 {
		t.Fatalf("ClampMaxThreads(MaxInt) = %d, want %d", got, math.MaxInt32)
	}
}
