# SPDX-License-Identifier: Apache-2.0 OR MIT
#
# Development targets for github.com/0xCarbon/blake3. Every target builds
# with CGO_ENABLED=0. The default build profile is GOEXPERIMENT=simd; the
# scalar profile (GOEXPERIMENT=) must build and pass the same suite.

SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

export CGO_ENABLED := 0
GOEXPERIMENT ?= simd
export GOEXPERIMENT
GO ?= go
GOLANGCI_LINT := $(GO) tool -modfile=tools/golangci-lint.mod golangci-lint

BENCH ?= .
BENCH_COUNT ?= 6
BENCH_TIME ?= 250ms

FUZZTIME ?= 10s
FUZZMINIMIZETIME ?= 100x

.PHONY: all ci help tools check test test-simd test-scalar race race-simd race-scalar \
	vet cross-check fmt fmt-check fix fix-check modernize modernize-check lint \
	docs-check check-deps checkdeps fuzz bench bench-simd bench-scalar clean

all: check

ci: check race cross-check

help:
	@echo "make check            Run the full local quality gate (fmt-check, modernize-check, lint, vet, docs-check, check-deps, test)"
	@echo "make ci               Run check, race detector (both profiles), and cross-platform vet"
	@echo "make fix              Apply Go 1.27 modernization (go fix) and gofmt -s formatting"
	@echo "make modernize        Run go fix ./... in the simd and scalar profiles"
	@echo "make modernize-check  Fail if go fix -diff ./... reports modernization diffs"
	@echo "make lint             Run golangci-lint v2 across simd, scalar, arm64, and wasm profiles"
	@echo "make vet              Run go vet ./... in the simd and scalar profiles"
	@echo "make cross-check      Vet every supported cross-compilation target in both profiles"
	@echo "make docs-check       Verify go doc output and runnable Example tests"
	@echo "make check-deps       Audit stdlib-only, zero-unsafe, zero-cgo, and zero-assembly policy"
	@echo "make test             Run go test ./... in the simd and scalar profiles"
	@echo "make race             Run go test -race ./... in the simd and scalar profiles"
	@echo "make fuzz             Fuzz every Fuzz target for FUZZTIME (default $(FUZZTIME))"
	@echo "make tools            Warm the pinned golangci-lint v2 tool binary"
	@echo "make bench            Run benchmarks in the active GOEXPERIMENT profile"
	@echo "make bench-simd       Run benchmarks with GOEXPERIMENT=simd"
	@echo "make bench-scalar     Run benchmarks with GOEXPERIMENT="

tools:
	$(GOLANGCI_LINT) version

check: fmt-check modernize-check lint vet docs-check check-deps test

test: test-simd test-scalar

test-simd:
	GOEXPERIMENT=simd $(GO) test -count=1 ./...

test-scalar:
	GOEXPERIMENT= $(GO) test -count=1 ./...

race: race-simd race-scalar

# Go's race detector runtime requires CGO_ENABLED=1; the library itself has no cgo.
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
	@echo "==> All cross-compilation targets compile and vet"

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

fix-check: modernize-check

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
	echo "==> $$(printf '%s\n' "$$targets" | wc -l) Fuzz targets, $(FUZZTIME) each"; \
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
	$(GO) test -run '^$$' -bench '$(BENCH)' -benchtime $(BENCH_TIME) -count $(BENCH_COUNT) -benchmem ./... | tee dist/bench.txt

bench-simd:
	@mkdir -p dist
	GOEXPERIMENT=simd $(GO) test -run '^$$' -bench '$(BENCH)' -benchtime $(BENCH_TIME) -count $(BENCH_COUNT) -benchmem ./... | tee dist/bench-simd.txt

bench-scalar:
	@mkdir -p dist
	GOEXPERIMENT= $(GO) test -run '^$$' -bench '$(BENCH)' -benchtime $(BENCH_TIME) -count $(BENCH_COUNT) -benchmem ./... | tee dist/bench-scalar.txt

clean:
	rm -rf dist
