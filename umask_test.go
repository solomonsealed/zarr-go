//go:build unix

package zarr

import (
	"context"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"syscall"
	"testing"
)

// New files and directories have the modes that the umask leaves of 0666 and
// 0777, as with zarr-python 3.4.1 (#160). They were 0644 and 0755 at most. An
// archive that replaces a file keeps the mode of that file. The umask belongs
// to the whole process, so the test sets it in processes of their own.
func TestUmask(t *testing.T) {
	const key = "ZARR_GO_TEST_UMASK"
	if os.Getenv(key) == "" {
		for _, umask := range []string{"022", "002", "027", "077"} {
			t.Run(umask, func(t *testing.T) {
				cmd := exec.Command(os.Args[0], "-test.run=^TestUmask$")
				cmd.Env = append(os.Environ(), key+"="+umask)
				if out, err := cmd.CombinedOutput(); err != nil {
					t.Fatalf("%v\n%s", err, out)
				}
			})
		}
		return
	}
	umask, err := strconv.ParseUint(os.Getenv(key), 8, 9)
	must(t, err)
	root := filepath.Join(t.TempDir(), "root")
	syscall.Umask(int(umask))

	ctx := context.Background()
	s := NewLocalStore(root)
	must(t, s.Set(ctx, "a/c/0", nil))
	must(t, s.Set(ctx, "a/c/0", nil))
	must(t, s.SetIfNotExists(ctx, "a/zarr.json", nil))
	linkFile = func(string, string) error { return syscall.EPERM } // no hard links
	must(t, s.SetIfNotExists(ctx, "b/zarr.json", nil))
	archive := func() string {
		name := filepath.Join(root, "a.zip")
		z, err := CreateZipStore(name)
		must(t, err)
		must(t, z.Close())
		return name
	}
	archive()
	seen := 0
	must(t, filepath.WalkDir(root, func(name string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		fi, err := d.Info()
		if err != nil {
			return err
		}
		want := fs.FileMode(0o666)
		if d.IsDir() {
			want = 0o777
		}
		if want &^= fs.FileMode(umask); fi.Mode().Perm() != want {
			t.Errorf("%s: mode %04o, want %04o", name, fi.Mode().Perm(), want)
		}
		seen++
		return nil
	}))
	if seen != 8 {
		t.Errorf("%d files and directories, want 8", seen)
	}
	for _, mode := range []fs.FileMode{0o600, 0o644} {
		must(t, os.Chmod(filepath.Join(root, "a.zip"), mode))
		if fi, err := os.Stat(archive()); err != nil || fi.Mode().Perm() != mode {
			t.Errorf("an archive that replaces one of mode %04o: %v, %v", mode, fi.Mode(), err)
		}
	}
}
