// SPDX-License-Identifier: Apache-2.0 OR MIT

package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTierImports(t *testing.T) {
	const mod = "github.com/0xCarbon/blake3"

	tests := []struct {
		name    string
		fromDir string
		target  string
		wantErr bool
	}{
		{"root->core", ".", mod + "/core", false},
		{"root->internal", ".", mod + "/internal/parallel", false},
		{"root->stdlib", ".", "encoding/binary", false},
		{"root->bao forbidden", ".", mod + "/bao", true},
		{"root->lthash forbidden", ".", mod + "/lthash", true},
		{"root->tools forbidden", ".", mod + "/tools/checkdeps", true},

		{"bao->core", "bao", mod + "/core", false},
		{"bao->internal", "bao", mod + "/internal/parallel", false},
		{"bao->root", "bao", mod, false},
		{"bao->lthash forbidden", "bao", mod + "/lthash", true},
		{"bao->tools forbidden", "bao", mod + "/tools/checkdeps", true},

		{"lthash->root", "lthash", mod, false},
		{"lthash->core", "lthash", mod + "/core", false},
		{"lthash->internal", "lthash", mod + "/internal/parallel", false},
		{"lthash->bao forbidden", "lthash", mod + "/bao", true},
		{"lthash->tools forbidden", "lthash", mod + "/tools/checkdeps", true},

		{"core->core subpkg", "core", mod + "/core/sub", false},
		{"core->internal", "core", mod + "/internal/parallel", false},
		{"core->stdlib", "core", "simd/archsimd", false},
		{"core->root forbidden", "core", mod, true},
		{"core->bao forbidden", "core", mod + "/bao", true},
		{"core->lthash forbidden", "core", mod + "/lthash", true},
		{"core->tools forbidden", "core", mod + "/tools/checkdeps", true},

		{"internal->internal", "internal/parallel", mod + "/internal/other", false},
		{"internal->stdlib", "internal/parallel", "runtime", false},
		{"internal->core forbidden", "internal/parallel", mod + "/core", true},
		{"internal->root forbidden", "internal/parallel", mod, true},
		{"internal->bao forbidden", "internal/parallel", mod + "/bao", true},
		{"internal->lthash forbidden", "internal/parallel", mod + "/lthash", true},
		{"internal->tools forbidden", "internal/parallel", mod + "/tools/checkdeps", true},

		{"tools->root allowed", "tools/checkdeps", mod, false},
		{"tools->core allowed", "tools/checkdeps", mod + "/core", false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := checkTierImport(tc.fromDir, dirTier(tc.fromDir), tc.target, mod)
			if tc.wantErr && err == nil {
				t.Fatalf("expected error for %s -> %s, got nil", tc.fromDir, tc.target)
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("unexpected error for %s -> %s: %v", tc.fromDir, tc.target, err)
			}
		})
	}
}

func TestAllowlistedImports(t *testing.T) {
	tests := []struct {
		name    string
		relFile string
		imp     string
		wantErr bool
	}{
		{"archsimd in core/*_simd.go", "core/compress_amd64_simd.go", "simd/archsimd", false},
		{"archsimd in lthash/*_simd.go", "lthash/vec_arm64_simd.go", "simd/archsimd", false},
		{"archsimd in core non-simd file", "core/compress.go", "simd/archsimd", true},
		{"archsimd in lthash non-simd file", "lthash/lthash.go", "simd/archsimd", true},
		{"archsimd in root _simd.go", "blake3_simd.go", "simd/archsimd", true},
		{"archsimd in bao _simd.go", "bao/bao_simd.go", "simd/archsimd", true},
		{"archsimd in internal/parallel", "internal/parallel/foo_simd.go", "simd/archsimd", true},
		{"portable simd in core _simd.go", "core/compress_amd64_simd.go", "simd", true},
		{"portable simd in lthash _simd.go", "lthash/vec_amd64_simd.go", "simd", true},
		{"portable simd in root", "blake3.go", "simd", true},
		{"unsafe in core", "core/compress.go", "unsafe", true},
		{"unsafe in internal", "internal/parallel/parallel.go", "unsafe", true},
		{"cgo C import", "blake3.go", "C", true},
		{"stdlib binary", "core/compress_generic.go", "encoding/binary", false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := checkAllowlistedImport(tc.relFile, tc.imp)
			if tc.wantErr && err == nil {
				t.Fatalf("expected error for %s importing %q, got nil", tc.relFile, tc.imp)
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("unexpected error for %s importing %q: %v", tc.relFile, tc.imp, err)
			}
		})
	}
}

func TestAuditGraph(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		policy  policy
		wantErr string
	}{
		{
			name:   "main module only",
			input:  `{"Path":"github.com/0xCarbon/blake3","Main":true}`,
			policy: stdlibOnly,
		},
		{
			name:    "external dep rejected in stdlibOnly",
			input:   `{"Path":"github.com/0xCarbon/blake3","Main":true}{"Path":"golang.org/x/sys"}`,
			policy:  stdlibOnly,
			wantErr: "prohibited external dependency",
		},
		{
			name:   "golang.org/x allowed in toolPolicy",
			input:  `{"Path":"github.com/0xCarbon/blake3/tools/bench","Main":true}{"Path":"golang.org/x/perf"}`,
			policy: toolPolicy,
		},
		{
			name:   "0xCarbon module allowed in toolPolicy",
			input:  `{"Path":"github.com/0xCarbon/blake3/tools/bench","Main":true}{"Path":"github.com/0xCarbon/decimal"}`,
			policy: toolPolicy,
		},
		{
			name:    "third-party rejected in toolPolicy",
			input:   `{"Path":"github.com/0xCarbon/blake3/tools/bench","Main":true}{"Path":"github.com/evil/dep"}`,
			policy:  toolPolicy,
			wantErr: "prohibited external tool dependency",
		},
		{
			name:    "unapproved replacement rejected in toolPolicy",
			input:   `{"Path":"github.com/0xCarbon/blake3/tools/bench","Main":true}{"Path":"golang.org/x/sys","Replace":{"Path":"github.com/evil/fork"}}`,
			policy:  toolPolicy,
			wantErr: "prohibited replacement",
		},
		{
			name:    "empty graph rejected",
			input:   ``,
			policy:  stdlibOnly,
			wantErr: "empty module graph",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := auditGraph([]byte(tc.input), tc.policy)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("got error %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}

func TestCheckAcyclic(t *testing.T) {
	const mod = "github.com/0xCarbon/blake3"

	dag := map[string][]string{
		mod + "/lthash":            {mod, mod + "/core", mod + "/internal/parallel"},
		mod + "/bao":               {mod + "/core", mod + "/internal/parallel"},
		mod:                        {mod + "/core", mod + "/internal/parallel"},
		mod + "/core":              {mod + "/internal/parallel"},
		mod + "/internal/parallel": nil,
	}
	if err := checkAcyclic(dag); err != nil {
		t.Fatalf("valid DAG rejected: %v", err)
	}

	cyclic := map[string][]string{
		mod + "/core/a": {mod + "/core/b"},
		mod + "/core/b": {mod + "/core/a"},
	}
	if err := checkAcyclic(cyclic); err == nil {
		t.Fatal("expected cycle detection error, got nil")
	}
}

func TestAuditListedPackages(t *testing.T) {
	const mod = "github.com/0xCarbon/blake3"

	valid := `
{"ImportPath":"runtime","Standard":true}
{"ImportPath":"github.com/0xCarbon/blake3/internal/parallel","Module":{"Path":"github.com/0xCarbon/blake3","Main":true},"Imports":["runtime"]}
{"ImportPath":"github.com/0xCarbon/blake3/core","Module":{"Path":"github.com/0xCarbon/blake3","Main":true},"Imports":["simd/archsimd","github.com/0xCarbon/blake3/internal/parallel"]}
{"ImportPath":"github.com/0xCarbon/blake3","Module":{"Path":"github.com/0xCarbon/blake3","Main":true},"Imports":["github.com/0xCarbon/blake3/core","github.com/0xCarbon/blake3/internal/parallel"],"XTestImports":["github.com/0xCarbon/blake3"]}
{"ImportPath":"github.com/0xCarbon/blake3/bao","Module":{"Path":"github.com/0xCarbon/blake3","Main":true},"Imports":["github.com/0xCarbon/blake3/core","github.com/0xCarbon/blake3/internal/parallel"],"XTestImports":["github.com/0xCarbon/blake3"]}
{"ImportPath":"github.com/0xCarbon/blake3/lthash","Module":{"Path":"github.com/0xCarbon/blake3","Main":true},"Imports":["simd/archsimd","github.com/0xCarbon/blake3","github.com/0xCarbon/blake3/core","github.com/0xCarbon/blake3/internal/parallel"]}
`
	if err := auditListedPackages([]byte(valid), mod, "GOOS=linux GOARCH=amd64 GOEXPERIMENT=simd"); err != nil {
		t.Fatalf("valid listed packages failed: %v", err)
	}

	badExternal := `{"ImportPath":"github.com/third/party","Module":{"Path":"github.com/third/party"}}`
	if err := auditListedPackages([]byte(badExternal), mod, "test"); err == nil {
		t.Fatal("expected non-standard dependency error, got nil")
	}

	badTestTier := `{"ImportPath":"github.com/0xCarbon/blake3/core","Module":{"Path":"github.com/0xCarbon/blake3","Main":true},"XTestImports":["github.com/0xCarbon/blake3"]}`
	if err := auditListedPackages([]byte(badTestTier), mod, "test"); err == nil {
		t.Fatal("expected core test importing root to fail, got nil")
	}

	badArchSIMD := `{"ImportPath":"github.com/0xCarbon/blake3/bao","Module":{"Path":"github.com/0xCarbon/blake3","Main":true},"Imports":["simd/archsimd"]}`
	if err := auditListedPackages([]byte(badArchSIMD), mod, "test"); err == nil {
		t.Fatal("expected bao importing simd/archsimd to fail, got nil")
	}

	badPortableSIMD := `{"ImportPath":"github.com/0xCarbon/blake3/core","Module":{"Path":"github.com/0xCarbon/blake3","Main":true},"Imports":["simd"]}`
	if err := auditListedPackages([]byte(badPortableSIMD), mod, "test"); err == nil {
		t.Fatal("expected portable simd import to fail, got nil")
	}
}

func TestAuditWalkRejectsForbiddenFilesAndSkipsDocsArtifacts(t *testing.T) {
	dir := t.TempDir()

	// Files inside node_modules/, .astro/, or dist/ must be skipped so isolated
	// docs tooling never triggers Go source/C/assembly violations.
	for _, rel := range []string{
		filepath.Join("docs", "node_modules", "native-addon", "shim.c"),
		filepath.Join("docs", ".astro", "generated.c"),
		filepath.Join("docs", "dist", "bundle.s"),
	} {
		full := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte("int x = 0;\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := audit(dir); err != nil {
		t.Fatalf("audit failed on ignored docs artifacts: %v", err)
	}

	// An assembly file outside skipped directories must be rejected.
	asmPath := filepath.Join(dir, "bad.s")
	if err := os.WriteFile(asmPath, []byte("TEXT ·foo(SB),$0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := audit(dir); err == nil || !strings.Contains(err.Error(), "assembly, C, or object file prohibited") {
		t.Fatalf("expected assembly rejection, got: %v", err)
	}
	if err := os.Remove(asmPath); err != nil {
		t.Fatal(err)
	}

	// A Go file importing unsafe must be rejected regardless of build tags.
	badGo := filepath.Join(dir, "bad.go")
	src := "//go:build ignore\n\npackage p\n\nimport _ \"unsafe\"\n"
	if err := os.WriteFile(badGo, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := audit(dir); err == nil || !strings.Contains(err.Error(), `"unsafe" import prohibited`) {
		t.Fatalf("expected unsafe rejection, got: %v", err)
	}
}
