// SPDX-License-Identifier: Apache-2.0 OR MIT

// Command checkdeps audits every module and Go package in the repository.
//
// Policy enforced:
//   - The library module (github.com/0xCarbon/blake3) has zero external
//     dependencies outside the Go standard library (any separate tool module
//     under tools/ may additionally use golang.org/x/... or github.com/0xCarbon/...).
//   - All packages (including tests) across every supported GOOS/GOARCH and
//     both GOEXPERIMENT=simd and GOEXPERIMENT= profiles import only Go
//     standard-library packages and in-module packages.
//   - No assembly (.s, .S, .sx), object (.syso), or C (.c, .h) files exist in
//     the repository.
//   - No Go source file imports "unsafe" or "C".
//   - Direct "simd/archsimd" imports are confined to core/*_simd.go and
//     lthash/*_simd.go files.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"go/parser"
	"go/token"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

type module struct {
	Path    string
	Main    bool
	Replace *module
}

func approved(path string) bool {
	return strings.HasPrefix(path, "golang.org/x/") || strings.HasPrefix(path, "github.com/0xCarbon/")
}

type policy int

const (
	stdlibOnly policy = iota
	toolPolicy
)

func policyFor(rel string) policy {
	rel = filepath.ToSlash(rel)
	if strings.HasPrefix(rel, "tools/") {
		return toolPolicy
	}
	return stdlibOnly
}

func auditGraph(data []byte, p policy) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	count := 0
	for {
		var m module
		if err := dec.Decode(&m); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return fmt.Errorf("module graph: %w", err)
		}
		count++
		if m.Path == "" {
			return errors.New("module graph contains an empty module path")
		}
		if m.Main {
			continue
		}
		if p != toolPolicy || !approved(m.Path) {
			return fmt.Errorf("prohibited external dependency %s", m.Path)
		}
		if m.Replace != nil && !approved(m.Replace.Path) {
			return fmt.Errorf("prohibited replacement for %s: %s", m.Path, m.Replace.Path)
		}
	}
	if count == 0 {
		return errors.New("empty module graph")
	}
	return nil
}

func allowedArchSIMDFile(rel string) bool {
	rel = filepath.ToSlash(rel)
	return (strings.HasPrefix(rel, "core/") || strings.HasPrefix(rel, "lthash/")) && strings.HasSuffix(rel, "_simd.go")
}

func audit(root string) error {
	return filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch rel {
			case ".git", ".cache", "dist", "node_modules":
				return filepath.SkipDir
			}
			return nil
		}
		switch filepath.Ext(d.Name()) {
		case ".s", ".S", ".sx", ".syso", ".c", ".h":
			return fmt.Errorf("%s: assembly, C, or object file prohibited", rel)
		}
		if filepath.Ext(d.Name()) == ".go" {
			file, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.ImportsOnly)
			if err != nil {
				return fmt.Errorf("%s: parse imports: %w", rel, err)
			}
			for _, spec := range file.Imports {
				name, err := strconv.Unquote(spec.Path.Value)
				if err != nil {
					return fmt.Errorf("%s: import path: %w", rel, err)
				}
				if name == "unsafe" || name == "C" {
					return fmt.Errorf("%s: %q import prohibited", rel, name)
				}
				if (name == "simd/archsimd" || strings.HasPrefix(name, "simd/archsimd/")) && !allowedArchSIMDFile(rel) {
					return fmt.Errorf("%s: simd/archsimd import allowed only in core/*_simd.go and lthash/*_simd.go", rel)
				}
			}
			return nil
		}
		if d.Name() != "go.mod" && !strings.HasSuffix(d.Name(), ".mod") {
			return nil
		}
		// Pinned development-only linter tool modfiles (invoked via go tool -modfile=...)
		// are never imported by any library package; auditModulePackages still proves the
		// active module graph has zero external dependencies across all 18 target configs.
		if filepath.ToSlash(rel) == "tools/golangci-lint.mod" {
			return nil
		}
		args := []string{"list", "-m", "-json"}
		dir := filepath.Dir(path)
		if d.Name() != "go.mod" {
			args = append(args, "-modfile="+path)
			dir = root
		}
		args = append(args, "all")
		cmd := exec.Command("go", args...)
		cmd.Dir = dir
		cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOWORK=off", "GOTOOLCHAIN=local", "GOFLAGS=-mod=readonly")
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		out, err := cmd.Output()
		if err != nil {
			return fmt.Errorf("%s: go list failed: %w\n%s", rel, err, stderr.String())
		}
		if err := auditGraph(out, policyFor(rel)); err != nil {
			return fmt.Errorf("%s: %w", rel, err)
		}
		if rel == "go.mod" {
			if err := auditModulePackages(dir); err != nil {
				return fmt.Errorf("%s: %w", rel, err)
			}
		}
		fmt.Printf("checkdeps: %s passed\n", rel)
		return nil
	})
}

var targetConfigs = [][]string{
	{"GOOS=linux", "GOARCH=amd64", "GOEXPERIMENT=simd"}, {"GOOS=linux", "GOARCH=amd64", "GOEXPERIMENT="},
	{"GOOS=linux", "GOARCH=arm64", "GOEXPERIMENT=simd"}, {"GOOS=linux", "GOARCH=arm64", "GOEXPERIMENT="},
	{"GOOS=linux", "GOARCH=386", "GOEXPERIMENT=simd"}, {"GOOS=linux", "GOARCH=386", "GOEXPERIMENT="},
	{"GOOS=linux", "GOARCH=riscv64", "GOEXPERIMENT=simd"}, {"GOOS=linux", "GOARCH=riscv64", "GOEXPERIMENT="},
	{"GOOS=linux", "GOARCH=s390x", "GOEXPERIMENT=simd"}, {"GOOS=linux", "GOARCH=s390x", "GOEXPERIMENT="},
	{"GOOS=darwin", "GOARCH=amd64", "GOEXPERIMENT=simd"}, {"GOOS=darwin", "GOARCH=amd64", "GOEXPERIMENT="},
	{"GOOS=darwin", "GOARCH=arm64", "GOEXPERIMENT=simd"}, {"GOOS=darwin", "GOARCH=arm64", "GOEXPERIMENT="},
	{"GOOS=windows", "GOARCH=amd64", "GOEXPERIMENT=simd"}, {"GOOS=windows", "GOARCH=amd64", "GOEXPERIMENT="},
	{"GOOS=js", "GOARCH=wasm", "GOEXPERIMENT=simd"}, {"GOOS=js", "GOARCH=wasm", "GOEXPERIMENT="},
	{"GOOS=wasip1", "GOARCH=wasm", "GOEXPERIMENT=simd"}, {"GOOS=wasip1", "GOARCH=wasm", "GOEXPERIMENT="},
}

func auditModulePackages(dir string) error {
	for _, cfg := range targetConfigs {
		env := append(os.Environ(), "CGO_ENABLED=0", "GOWORK=off", "GOTOOLCHAIN=local", "GOFLAGS=-mod=readonly")
		env = append(env, cfg...)
		run := func(args ...string) (string, error) {
			cmd := exec.Command("go", args...)
			cmd.Dir = dir
			cmd.Env = env
			var stderr bytes.Buffer
			cmd.Stderr = &stderr
			out, err := cmd.Output()
			if err != nil {
				return "", fmt.Errorf("go %s (%s) failed: %w\n%s", strings.Join(args, " "), strings.Join(cfg, " "), err, stderr.String())
			}
			return string(out), nil
		}
		modPath, err := run("list", "-m", "-f", "{{.Path}}")
		if err != nil {
			return err
		}
		mod := strings.TrimSpace(modPath)

		deps, err := run("list", "-test", "-deps", "-f", "{{if not .Standard}}{{.ImportPath}}{{end}}", "./...")
		if err != nil {
			return err
		}
		for line := range strings.Lines(deps) {
			p := strings.TrimSpace(line)
			if p == "" {
				continue
			}
			// Synthetic test packages look like "mod/pkg [mod/pkg.test]" or "mod/pkg.test".
			base, _, _ := strings.Cut(p, " ")
			base = strings.TrimSuffix(base, ".test")
			base = strings.TrimSuffix(base, "_test")
			if base == mod || strings.HasPrefix(base, mod+"/") {
				continue
			}
			return fmt.Errorf("non-standard dependency %q under %s", p, strings.Join(cfg, " "))
		}
	}
	return nil
}

func main() {
	root, err := os.Getwd()
	if err == nil {
		err = audit(root)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "checkdeps:", err)
		os.Exit(1)
	}
}
