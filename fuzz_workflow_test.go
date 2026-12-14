package zarr

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestFuzzWorkflow checks that the nightly fuzz workflow lists every fuzz
// target in the module, each once.
func TestFuzzWorkflow(t *testing.T) {
	yml, err := os.ReadFile(".github/workflows/fuzz.yml")
	if err != nil {
		t.Fatal(err)
	}
	var listed []string
	ids := map[string]bool{}
	for _, m := range regexp.MustCompile(`\{ id: ([\w-]+), pkg: (\S+), name: (\w+) \}`).FindAllStringSubmatch(string(yml), -1) {
		if ids[m[1]] {
			t.Errorf("id %s is listed twice", m[1])
		}
		ids[m[1]] = true
		listed = append(listed, m[2]+" "+m[3])
	}
	var found []string
	fuzzFunc := regexp.MustCompile(`(?m)^func (Fuzz\w+)\(\w+ \*testing\.F\)`)
	err = filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() && path != "." && (strings.HasPrefix(d.Name(), ".") || d.Name() == "testdata") {
			return filepath.SkipDir
		}
		if !strings.HasSuffix(path, "_test.go") {
			return nil
		}
		src, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		pkg := "."
		if dir := filepath.Dir(path); dir != "." {
			pkg = "./" + filepath.ToSlash(dir)
		}
		for _, m := range fuzzFunc.FindAllStringSubmatch(string(src), -1) {
			found = append(found, pkg+" "+m[1])
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	slices.Sort(listed)
	slices.Sort(found)
	if !slices.Equal(listed, found) {
		t.Errorf("fuzz.yml lists\n  %s\nbut the fuzz targets are\n  %s", strings.Join(listed, "\n  "), strings.Join(found, "\n  "))
	}
}
