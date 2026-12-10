# SPDX-License-Identifier: Apache-2.0 OR MIT
#
# Development targets for github.com/0xCarbon/blake3 (Go >= 1.27.5).
# Every authoritative target builds with CGO_ENABLED=0. The default build
# profile is GOEXPERIMENT=simd; the scalar profile (GOEXPERIMENT=) must build
# and pass the same suite with bit-identical results.

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

export CGO_ENABLED := 0
export GOTOOLCHAIN := local
export GOWORK := off
export GOFLAGS := -mod=readonly
GOEXPERIMENT ?= simd
export GOEXPERIMENT

GO ?= go
GOLANGCI_LINT := $(GO) tool -modfile=tools/golangci-lint.mod golangci-lint

BENCH ?= .
BENCH_PKG ?= ./...
BENCH_AB_PKG ?= .
BENCH_COUNT ?= 6
BENCH_TIME ?= 250ms

FUZZTIME ?= 10s
FUZZMINIMIZETIME ?= 100x

.PHONY: all ci help setup tools hooks check test test-simd test-scalar \
	race race-simd race-scalar vet cross-check lint modernize modernize-check \
	fix fix-check fmt fmt-check docs-check check-deps checkdeps fuzz \
	bench bench-simd bench-scalar bench-ab docs docs-build docs-site-check \
	api-docs clean

all: check

ci: check race cross-check

help:
	@echo "Go quality and verification targets (pure Go, CGO_ENABLED=0):"
	@echo "  make setup            Warm pinned Go tools and configure .githooks"
	@echo "  make tools            Warm the pinned golangci-lint v2 tool binary"
	@echo "  make hooks            Point git core.hooksPath to .githooks"
	@echo "  make check            Run full local gate (fmt-check, modernize-check, lint, vet, docs-check, check-deps, test)"
	@echo "  make ci               Run check, race detector (both profiles), and 22-target cross-check"
	@echo "  make fix              Apply Go 1.27 modernization (go fix) and gofmt -s formatting"
	@echo "  make fix-check        Fail if go fix -diff or gofmt -s reports diffs"
	@echo "  make modernize        Run go fix ./... in the simd and scalar profiles"
	@echo "  make modernize-check  Fail if go fix -diff ./... reports modernization diffs"
	@echo "  make fmt              Format all Go files with gofmt -s -w ."
	@echo "  make fmt-check        Fail on unformatted Go files"
	@echo "  make lint             Run golangci-lint v2 across simd, scalar, linux/arm64, and wasip1/wasm"
	@echo "  make vet              Run go vet ./... in the simd and scalar profiles"
	@echo "  make docs-check       Verify go doc output and runnable Example tests in both profiles"
	@echo "  make check-deps       Audit zero-dep, acyclic layering, zero-unsafe, zero-cgo, zero-asm, and simd/archsimd policy"
	@echo "  make test             Run go test -count=1 ./... in the simd and scalar profiles"
	@echo "  make test-simd        Run go test -count=1 ./... with GOEXPERIMENT=simd"
	@echo "  make test-scalar      Run go test -count=1 ./... with GOEXPERIMENT="
	@echo "  make race             Run go test -race ./... in both profiles (diagnostic only; sets CGO_ENABLED=1)"
	@echo "  make cross-check      Vet all 22 GOOS/GOARCH x [simd, scalar] target configurations"
	@echo "  make fuzz             Auto-discover and fuzz every Fuzz* target (FUZZTIME=$(FUZZTIME))"
	@echo "  make bench            Run benchmarks in the active GOEXPERIMENT profile"
	@echo "  make bench-simd       Run benchmarks with GOEXPERIMENT=simd"
	@echo "  make bench-scalar     Run benchmarks with GOEXPERIMENT="
	@echo "  make bench-ab         Interleaved A/B benchmark run (OLD_BIN=dist/old.test [NEW_BIN=dist/new.test])"
	@echo "  make api-docs         Launch local Go package documentation server (go doc -http)"
	@echo "  make clean            Remove dist/ and Astro build outputs"
	@echo ""
	@echo "Documentation site targets (isolated Node/Astro Starlight workspace):"
	@echo "  make docs             Start the Astro Starlight local dev server (npm run dev)"
	@echo "  make docs-site-check  Type-check the Astro Starlight workspace (npm run check)"
	@echo "  make docs-build       Build dist/site/ and verify HTML links and Pagefind index (npm run build)"

setup: tools hooks

tools:
	$(GOLANGCI_LINT) version

hooks:
	@chmod +x .githooks/pre-commit
	@if git rev-parse --git-dir >/dev/null 2>&1; then \
		git config core.hooksPath .githooks; \
		echo "==> Configured git core.hooksPath=.githooks"; \
	else \
		echo "==> Not inside a git repository yet; run 'git config core.hooksPath .githooks' after git init"; \
	fi

check: fmt-check modernize-check lint vet docs-check check-deps test

test: test-simd test-scalar

test-simd:
	GOEXPERIMENT=simd $(GO) test -count=1 ./...

test-scalar:
	GOEXPERIMENT= $(GO) test -count=1 ./...

race: race-simd race-scalar

# Diagnostic only: Go's race detector runtime requires CGO_ENABLED=1.
# The library itself uses zero cgo and ships with CGO_ENABLED=0 everywhere.
race-simd:
	CGO_ENABLED=1 GOEXPERIMENT=simd $(GO) test -race -count=1 ./...

race-scalar:
	CGO_ENABLED=1 GOEXPERIMENT= $(GO) test -race -count=1 ./...

vet:
	GOEXPERIMENT=simd $(GO) vet ./...
	GOEXPERIMENT= $(GO) vet ./...

cross-check:
	@for pair in linux/amd64 linux/arm64 linux/386 linux/arm linux/riscv64 linux/s390x darwin/amd64 darwin/arm64 windows/amd64 wasip1/wasm js/wasm; do \
		os="$${pair%/*}"; arch="$${pair#*/}"; \
		for exp in simd ""; do \
			GOOS="$$os" GOARCH="$$arch" GOEXPERIMENT="$$exp" $(GO) vet ./...; \
		done; \
	done
	@echo "==> All 22 cross-compilation targets compile and vet cleanly"

lint:
	$(GOLANGCI_LINT) config verify
	GOEXPERIMENT=simd $(GOLANGCI_LINT) run --timeout 10m ./...
	GOEXPERIMENT= $(GOLANGCI_LINT) run --timeout 10m ./...
	@linter=$$($(GO) tool -n -modfile=tools/golangci-lint.mod golangci-lint); \
	GOOS=linux GOARCH=arm64 GOEXPERIMENT=simd "$$linter" run --timeout 5m ./core ./lthash; \
	GOOS=wasip1 GOARCH=wasm GOEXPERIMENT=simd "$$linter" run --timeout 5m ./core ./lthash

modernize:
	GOEXPERIMENT=simd $(GO) fix ./...
	GOEXPERIMENT= $(GO) fix ./...

modernize-check:
	@for exp in simd ""; do \
		modernize_status=0; \
		modernize_diff=$$(GOEXPERIMENT="$$exp" $(GO) fix -diff ./...) || modernize_status=$$?; \
		if [ -n "$$modernize_diff" ]; then \
			echo "Modernization violations detected (GOEXPERIMENT=$$exp). Run 'make fix':"; \
			printf '%s\n' "$$modernize_diff"; \
			exit 1; \
		fi; \
		if [ "$$modernize_status" -ne 0 ]; then \
			exit "$$modernize_status"; \
		fi; \
	done

fix: modernize fmt

fix-check: modernize-check fmt-check

fmt:
	gofmt -s -w .

fmt-check:
	@unformatted=$$(gofmt -s -l .); \
	test -z "$$unformatted" || { echo "Unformatted Go files detected. Run 'make fmt':"; echo "$$unformatted"; exit 1; }

docs-check:
	$(GO) doc -all -ex . >/dev/null
	$(GO) doc -all -ex ./bao >/dev/null
	$(GO) doc -all -ex ./core >/dev/null
	$(GO) doc -all -ex ./lthash >/dev/null
	GOEXPERIMENT=simd $(GO) test -count=1 -run='^Example' ./...
	GOEXPERIMENT= $(GO) test -count=1 -run='^Example' ./...

check-deps:
	$(GO) run ./tools/checkdeps

checkdeps: check-deps

# Bounded fuzz gate: discovers every Fuzz target across the tree via go test -list,
# runs each for FUZZTIME (default 10s), and reports every failing target at the end.
fuzz:
	@targets=$$($(GO) test -list '^Fuzz' ./... | awk '/^Fuzz/ { names = names " " $$1; next } /^ok/ { n = split(names, list, " "); for (i = 1; i <= n; i++) print $$2, list[i]; names = "" }'); \
	test -n "$$targets" || { echo "fuzz: no Fuzz target was discovered"; exit 1; }; \
	echo "==> $$(printf '%s\n' "$$targets" | wc -l) Fuzz target(s), $(FUZZTIME) each"; \
	failed=""; \
	while read -r package target; do \
		echo "==> $$package $$target"; \
		if ! $(GO) test -run '^$$' -fuzz "^$$target\$$" -fuzztime $(FUZZTIME) -fuzzminimizetime $(FUZZMINIMIZETIME) "$$package" < /dev/null; then \
			failed="$$failed $$package:$$target"; \
		fi; \
	done <<< "$$targets"; \
	test -z "$$failed" || { echo "fuzz: failing targets:$$failed"; exit 1; }

bench:
	@mkdir -p dist
	$(GO) test -run '^$$' -bench '$(BENCH)' -benchtime $(BENCH_TIME) -count $(BENCH_COUNT) -benchmem $(BENCH_PKG) | tee dist/bench.txt

bench-simd:
	@mkdir -p dist
	GOEXPERIMENT=simd $(GO) test -run '^$$' -bench '$(BENCH)' -benchtime $(BENCH_TIME) -count $(BENCH_COUNT) -benchmem $(BENCH_PKG) | tee dist/bench-simd.txt

bench-scalar:
	@mkdir -p dist
	GOEXPERIMENT= $(GO) test -run '^$$' -bench '$(BENCH)' -benchtime $(BENCH_TIME) -count $(BENCH_COUNT) -benchmem $(BENCH_PKG) | tee dist/bench-scalar.txt

# Interleaved A/B comparison binary loop to cancel thermal drift and background noise.
# Build baseline binary first: go test -c -o dist/old.test .
bench-ab:
	@if [ -z "$${OLD_BIN:-}" ]; then \
		echo "usage: make bench-ab OLD_BIN=dist/old.test [NEW_BIN=dist/new.test] [BENCH=.] [BENCH_AB_PKG=.] [BENCH_COUNT=10] [BENCH_TIME=250ms]" >&2; \
		echo "  build a baseline binary: $(GO) test -c -o dist/old.test $(BENCH_AB_PKG)" >&2; \
		exit 2; \
	fi; \
	mkdir -p dist; \
	old_bin="$$OLD_BIN"; case "$$old_bin" in */*) ;; *) old_bin="./$$old_bin" ;; esac; \
	new_bin="$${NEW_BIN:-}"; \
	if [ -z "$$new_bin" ]; then \
		new_bin="./dist/ab-new.test"; \
		$(GO) test -c -o "$$new_bin" $(BENCH_AB_PKG); \
	else \
		case "$$new_bin" in */*) ;; *) new_bin="./$$new_bin" ;; esac; \
	fi; \
	rm -f dist/ab-old.txt dist/ab-new.txt; \
	for i in $$(seq 1 $(BENCH_COUNT)); do \
		echo "==> bench-ab round $$i/$(BENCH_COUNT)"; \
		"$$old_bin" -test.run '^$$' -test.bench '$(BENCH)' -test.benchtime $(BENCH_TIME) -test.count 1 -test.benchmem >> dist/ab-old.txt; \
		"$$new_bin" -test.run '^$$' -test.bench '$(BENCH)' -test.benchtime $(BENCH_TIME) -test.count 1 -test.benchmem >> dist/ab-new.txt; \
	done; \
	echo "==> Saved interleaved runs to dist/ab-old.txt and dist/ab-new.txt"; \
	echo "==> Compare with: go run golang.org/x/perf/cmd/benchstat@latest dist/ab-old.txt dist/ab-new.txt"

docs:
	npm run dev

docs-build:
	npm run build

docs-site-check:
	npm run check

api-docs:
	$(GO) doc -http

clean:
	rm -rf dist docs/dist docs/.astro
