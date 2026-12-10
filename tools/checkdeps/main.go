// SPDX-License-Identifier: Apache-2.0 OR MIT

// Command checkdeps audits every module and Go package in the repository.
//
// Policy enforced:
//   - The library module (github.com/0xCarbon/blake3) has zero external
//     dependencies outside the Go standard library across all 20 shipped
//     GOOS/GOARCH × [simd, scalar] configurations.
//   - Separate tool modules under tools/ may additionally use golang.org/x/...
//     or github.com/0xCarbon/... (tools/golangci-lint.mod is skipped because it
//     pins a dev-only go tool -modfile binary never imported by the library).
//   - The main module enforces clean acyclic package layering:
//     internal/* packages may import stdlib and internal/* only (never core/*, root, bao/*, or lthash/*).
//     core/* packages may import stdlib, core/*, and internal/* only (never root, bao/*, or lthash/*).
//     root (blake3) may import stdlib, core/*, and internal/* only (never bao/*, lthash/*, or tools/*).
//     bao/* and lthash/* may import stdlib, root, core/*, internal/*, and their own subpackages (never each other or tools/*).
//   - No assembly (.s, .S, .sx), object (.syso), or C (.c, .h) files exist
//     anywhere in the repository.
//   - No Go source file imports "unsafe" or "C".
//   - The portable "simd" package is prohibited everywhere (Go 1.27 compiler
//     bugs and emulation overhead); direct "simd/archsimd" imports are
//     allowlisted strictly inside core/*_simd.go and lthash/*_simd.go.
//
// Generated outputs and isolated Node/Astro documentation directories
// (.git, .cache, dist, node_modules, .astro) are skipped.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"go/parser"
	"go/token"
	"io"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

type module struct {
	Path    string
	Main    bool
	Replace *module
}

// approvedLibraryModule reports whether an external module path is explicitly
// permitted in the main library go.mod. github.com/0xCarbon/blake3 is strictly
// standard-library-only.
func approvedLibraryModule(_ string) bool {
	return false
}

// approvedToolModule reports whether a separate tool module under tools/ may
// depend on modPath.
func approvedToolModule(modPath string) bool {
	return strings.HasPrefix(modPath, "golang.org/x/") || strings.HasPrefix(modPath, "github.com/0xCarbon/")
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

type tier int

const (
	tierExternal tier = iota
	tierRoot
	tierBao
	tierLtHash
	tierCore
	tierInternal
	tierTools
	tierOtherInModule
)

func dirTier(relDir string) tier {
	relDir = path.Clean(filepath.ToSlash(relDir))
	switch {
	case relDir == ".":
		return tierRoot
	case relDir == "bao" || strings.HasPrefix(relDir, "bao/"):
		return tierBao
	case relDir == "lthash" || strings.HasPrefix(relDir, "lthash/"):
		return tierLtHash
	case relDir == "core" || strings.HasPrefix(relDir, "core/"):
		return tierCore
	case relDir == "internal" || strings.HasPrefix(relDir, "internal/"):
		return tierInternal
	case relDir == "tools" || strings.HasPrefix(relDir, "tools/"):
		return tierTools
	default:
		return tierOtherInModule
	}
}

func pkgTier(importPath, modPath string) tier {
	if modPath == "" {
		return tierExternal
	}
	if importPath == modPath {
		return tierRoot
	}
	if !strings.HasPrefix(importPath, modPath+"/") {
		return tierExternal
	}
	return dirTier(strings.TrimPrefix(importPath, modPath+"/"))
}

func checkTierImport(fromDesc string, fromTier tier, targetImport, modPath string) error {
	toTier := pkgTier(targetImport, modPath)
	if toTier == tierExternal {
		return nil
	}
	switch fromTier {
	case tierInternal:
		switch toTier {
		case tierInternal:
			return nil
		case tierRoot:
			return fmt.Errorf("%s: internal package must not import root %s", fromDesc, targetImport)
		case tierCore:
			return fmt.Errorf("%s: internal package must not import core package %s", fromDesc, targetImport)
		default:
			return fmt.Errorf("%s: internal package must not import %s", fromDesc, targetImport)
		}
	case tierCore:
		switch toTier {
		case tierCore, tierInternal:
			return nil
		case tierRoot:
			return fmt.Errorf("%s: core package must not import root %s", fromDesc, targetImport)
		default:
			return fmt.Errorf("%s: core package must not import %s", fromDesc, targetImport)
		}
	case tierRoot:
		switch toTier {
		case tierRoot, tierCore, tierInternal:
			return nil
		default:
			return fmt.Errorf("%s: root package must not import %s", fromDesc, targetImport)
		}
	case tierBao:
		switch toTier {
		case tierBao, tierRoot, tierCore, tierInternal:
			return nil
		default:
			return fmt.Errorf("%s: bao package must not import %s", fromDesc, targetImport)
		}
	case tierLtHash:
		switch toTier {
		case tierLtHash, tierRoot, tierCore, tierInternal:
			return nil
		default:
			return fmt.Errorf("%s: lthash package must not import %s", fromDesc, targetImport)
		}
	default:
		return nil
	}
}

func allowedArchSIMDFile(rel string) bool {
	rel = filepath.ToSlash(rel)
	if !strings.HasSuffix(rel, "_simd.go") {
		return false
	}
	return strings.HasPrefix(rel, "core/") || strings.HasPrefix(rel, "lthash/")
}

func allowedArchSIMDPkg(importPath, modPath string) bool {
	if modPath == "" {
		return false
	}
	return importPath == modPath+"/core" ||
		strings.HasPrefix(importPath, modPath+"/core/") ||
		importPath == modPath+"/lthash" ||
		strings.HasPrefix(importPath, modPath+"/lthash/")
}

func checkAllowlistedImport(relFile, name string) error {
	if name == "unsafe" || name == "C" {
		return fmt.Errorf("%s: %q import prohibited", relFile, name)
	}
	if name == "simd" || (strings.HasPrefix(name, "simd/") && name != "simd/archsimd" && !strings.HasPrefix(name, "simd/archsimd/")) {
		return fmt.Errorf("%s: portable %q import prohibited (Go 1.27 compiler bugs and emulation overhead); use simd/archsimd strictly in core/*_simd.go or lthash/*_simd.go", relFile, name)
	}
	if (name == "simd/archsimd" || strings.HasPrefix(name, "simd/archsimd/")) && !allowedArchSIMDFile(relFile) {
		return fmt.Errorf("%s: simd/archsimd import allowed only in core/*_simd.go and lthash/*_simd.go", relFile)
	}
	return nil
}

func readModulePath(goModPath string) (string, error) {
	f, err := os.Open(goModPath)
	if errors.Is(err, os.ErrNotExist) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if idx := strings.Index(line, "//"); idx >= 0 {
			line = strings.TrimSpace(line[:idx])
		}
		if line == "" {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[0] == "module" {
			p := fields[1]
			if unq, err := strconv.Unquote(p); err == nil {
				return unq, nil
			}
			return p, nil
		}
	}
	return "", sc.Err()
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
		switch p {
		case toolPolicy:
			if !approvedToolModule(m.Path) {
				return fmt.Errorf("prohibited external tool dependency %s", m.Path)
			}
			if m.Replace != nil && !approvedToolModule(m.Replace.Path) {
				return fmt.Errorf("prohibited replacement for %s: %s", m.Path, m.Replace.Path)
			}
		default:
			if !approvedLibraryModule(m.Path) {
				return fmt.Errorf("prohibited external dependency %s", m.Path)
			}
			if m.Replace != nil && !approvedLibraryModule(m.Replace.Path) {
				return fmt.Errorf("prohibited replacement for %s: %s", m.Path, m.Replace.Path)
			}
		}
	}
	if count == 0 {
		return errors.New("empty module graph")
	}
	return nil
}

func skipDirName(name string) bool {
	switch name {
	case ".git", ".cache", "dist", "node_modules", ".astro":
		return true
	default:
		return false
	}
}

func audit(root string) error {
	rootModPath, err := readModulePath(filepath.Join(root, "go.mod"))
	if err != nil {
		return fmt.Errorf("go.mod: %w", err)
	}
	return filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(root, p)
		if err != nil {
			return err
		}
		relSlash := filepath.ToSlash(rel)
		if d.IsDir() {
			if rel != "." && skipDirName(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		switch filepath.Ext(d.Name()) {
		case ".s", ".S", ".sx", ".syso", ".c", ".h":
			return fmt.Errorf("%s: assembly, C, or object file prohibited", relSlash)
		}
		if filepath.Ext(d.Name()) == ".go" {
			file, err := parser.ParseFile(token.NewFileSet(), p, nil, parser.ImportsOnly)
			if err != nil {
				return fmt.Errorf("%s: parse imports: %w", relSlash, err)
			}
			fromTier := dirTier(path.Dir(relSlash))
			for _, spec := range file.Imports {
				name, err := strconv.Unquote(spec.Path.Value)
				if err != nil {
					return fmt.Errorf("%s: import path: %w", relSlash, err)
				}
				if err := checkAllowlistedImport(relSlash, name); err != nil {
					return err
				}
				if err := checkTierImport(relSlash, fromTier, name, rootModPath); err != nil {
					return err
				}
			}
			return nil
		}
		if d.Name() != "go.mod" && !strings.HasSuffix(d.Name(), ".mod") {
			return nil
		}
		// Pinned development-only linter tool modfiles (invoked via go tool -modfile=...)
		// are never imported by any library package; auditModulePackages still proves the
		// active module graph has zero external dependencies across all 20 target configs.
		if relSlash == "tools/golangci-lint.mod" {
			return nil
		}
		args := []string{"list", "-m", "-json"}
		dir := filepath.Dir(p)
		if d.Name() != "go.mod" {
			args = append(args, "-modfile="+p)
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
			return fmt.Errorf("%s: go list failed: %w\n%s", relSlash, err, stderr.String())
		}
		if err := auditGraph(out, policyFor(relSlash)); err != nil {
			return fmt.Errorf("%s: %w", relSlash, err)
		}
		if relSlash == "go.mod" {
			if err := auditModulePackages(dir, rootModPath); err != nil {
				return fmt.Errorf("%s: %w", relSlash, err)
			}
		}
		fmt.Printf("checkdeps: %s passed\n", relSlash)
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

type listedPackage struct {
	ImportPath   string
	Standard     bool
	ForTest      string
	Imports      []string
	TestImports  []string
	XTestImports []string
	Module       *struct {
		Path string
		Main bool
	}
	Error *struct {
		Err string
	}
}

func auditModulePackages(dir, modPath string) error {
	for _, cfg := range targetConfigs {
		env := append(os.Environ(), "CGO_ENABLED=0", "GOWORK=off", "GOTOOLCHAIN=local", "GOFLAGS=-mod=readonly")
		env = append(env, cfg...)
		cmd := exec.Command("go", "list", "-test", "-deps", "-json", "./...")
		cmd.Dir = dir
		cmd.Env = env
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		out, err := cmd.Output()
		if err != nil {
			return fmt.Errorf("go list -test -deps -json (%s) failed: %w\n%s", strings.Join(cfg, " "), err, stderr.String())
		}
		if err := auditListedPackages(out, modPath, strings.Join(cfg, " ")); err != nil {
			return err
		}
	}
	return nil
}

func normalizeImportPath(p string) string {
	base, _, _ := strings.Cut(p, " ")
	base = strings.TrimSuffix(base, ".test")
	base = strings.TrimSuffix(base, "_test")
	return base
}

func auditListedPackages(data []byte, modPath, cfgLabel string) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	inModGraph := map[string][]string{}
	for {
		var pkg listedPackage
		if err := dec.Decode(&pkg); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return fmt.Errorf("decode go list (%s): %w", cfgLabel, err)
		}
		if pkg.Error != nil {
			return fmt.Errorf("%s (%s): %s", pkg.ImportPath, cfgLabel, pkg.Error.Err)
		}
		if pkg.Standard {
			continue
		}
		if modPath == "" && pkg.Module != nil && pkg.Module.Main {
			modPath = pkg.Module.Path
		}
		base := normalizeImportPath(pkg.ImportPath)
		inMod := base == modPath || strings.HasPrefix(base, modPath+"/")
		if !inMod {
			modAllowed := pkg.Module != nil && approvedLibraryModule(pkg.Module.Path)
			if !modAllowed {
				return fmt.Errorf("non-standard dependency %q under %s", pkg.ImportPath, cfgLabel)
			}
			continue
		}
		// Synthetic test binaries ("mod/pkg.test", "mod/pkg [mod/pkg.test]") have
		// ForTest set or a space / .test suffix; audit the canonical package nodes
		// (plus their TestImports and XTestImports) for DAG and allowlist rules.
		if pkg.ForTest != "" || strings.Contains(pkg.ImportPath, " ") || strings.HasSuffix(pkg.ImportPath, ".test") {
			continue
		}
		fromTier := pkgTier(pkg.ImportPath, modPath)
		for _, imp := range pkg.Imports {
			if imp == "unsafe" || imp == "C" {
				return fmt.Errorf("%s: %q import prohibited under %s", pkg.ImportPath, imp, cfgLabel)
			}
			if imp == "simd" || (strings.HasPrefix(imp, "simd/") && imp != "simd/archsimd" && !strings.HasPrefix(imp, "simd/archsimd/")) {
				return fmt.Errorf("%s: portable %q import prohibited under %s", pkg.ImportPath, imp, cfgLabel)
			}
			if (imp == "simd/archsimd" || strings.HasPrefix(imp, "simd/archsimd/")) && !allowedArchSIMDPkg(pkg.ImportPath, modPath) {
				return fmt.Errorf("%s: simd/archsimd import prohibited outside core/ or lthash/ under %s", pkg.ImportPath, cfgLabel)
			}
			if err := checkTierImport(pkg.ImportPath, fromTier, imp, modPath); err != nil {
				return fmt.Errorf("%w (under %s)", err, cfgLabel)
			}
			if imp == modPath || strings.HasPrefix(imp, modPath+"/") {
				inModGraph[pkg.ImportPath] = append(inModGraph[pkg.ImportPath], imp)
			}
		}
		for _, imp := range slices.Concat(pkg.TestImports, pkg.XTestImports) {
			if err := checkTierImport(pkg.ImportPath+" (test)", fromTier, imp, modPath); err != nil {
				return fmt.Errorf("%w (under %s)", err, cfgLabel)
			}
		}
	}
	if err := checkAcyclic(inModGraph); err != nil {
		return fmt.Errorf("%w (under %s)", err, cfgLabel)
	}
	return nil
}

func checkAcyclic(graph map[string][]string) error {
	const (
		unvisited = 0
		visiting  = 1
		visited   = 2
	)
	state := make(map[string]int, len(graph))
	var visit func(node string, stack []string) error
	visit = func(node string, stack []string) error {
		state[node] = visiting
		stack = append(stack, node)
		for _, next := range graph[node] {
			switch state[next] {
			case visiting:
				return fmt.Errorf("import cycle detected: %s -> %s", strings.Join(stack, " -> "), next)
			case unvisited:
				if err := visit(next, stack); err != nil {
					return err
				}
			}
		}
		state[node] = visited
		return nil
	}
	for node := range graph {
		if state[node] == unvisited {
			if err := visit(node, nil); err != nil {
				return err
			}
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
