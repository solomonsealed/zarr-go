package zarr

import (
	"encoding/json"
	"testing"
)

// TestBytesJSON checks that the JSON of a variable-length bytes array holds
// every byte of its elements, as that of fixed-length bytes does: bytes
// that are not UTF-8 have no place in a JSON string.
func TestBytesJSON(t *testing.T) {
	n, err := FromValues([]uint64{3}, MustDataType("variable_length_bytes"), [][]byte{{0xff, 0xfe, 0x00, 0x41}, []byte("ok"), {}})
	must(t, err)
	b, err := json.Marshal(n)
	if want := `{"shape":[3],"dtype":"variable_length_bytes","data":["//4AQQ==","b2s=",""]}`; err != nil || string(b) != want {
		t.Errorf("json = %s, %v\nwant   %s", b, err, want)
	}
	// An array without elements has a list without elements, not null.
	n, err = FromValues([]uint64{0}, MustDataType("variable_length_bytes"), [][]byte{})
	must(t, err)
	b, err = json.Marshal(n)
	if want := `{"shape":[0],"dtype":"variable_length_bytes","data":[]}`; err != nil || string(b) != want {
		t.Errorf("json = %s, %v\nwant   %s", b, err, want)
	}
	// Text stays text.
	n, err = FromValues([]uint64{2}, MustDataType("string"), []string{"ok", "é"})
	must(t, err)
	b, err = json.Marshal(n)
	if want := `{"shape":[2],"dtype":"string","data":["ok","é"]}`; err != nil || string(b) != want {
		t.Errorf("json = %s, %v\nwant   %s", b, err, want)
	}
}
