package zarr

import (
	"bytes"
	"cmp"
	"encoding"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/big"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// ErrNotUTF8 means that text to store is not valid UTF-8: the name or value of
// an attribute, a dimension name, a string element or fill value, other text
// in the metadata of an array or group, or the path of a node in consolidated
// metadata. Documents that hold such text already can be read, with U+FFFD in
// place of each byte that is not UTF-8.
var ErrNotUTF8 = errors.New("zarr: not valid UTF-8")

// Metadata documents are written the way zarr-python writes them
// (json.dumps(doc, indent=2)): keys in insertion order, non-ASCII escaped,
// floats in Python's repr, so the same array definition produces the same
// bytes from either implementation.

// jsonObject is a JSON object that keeps its key order.
type jsonObject []jsonMember

type jsonMember struct {
	Key   string
	Value any
}

// get returns the value of key.
func (o jsonObject) get(key string) (any, bool) {
	for _, m := range o {
		if m.Key == key {
			return m.Value, true
		}
	}
	return nil, false
}

// set replaces key's value, or appends it.
func (o *jsonObject) set(key string, v any) {
	for i, m := range *o {
		if m.Key == key {
			(*o)[i].Value = v
			return
		}
	}
	*o = append(*o, jsonMember{key, v})
}

func (o *jsonObject) del(key string) {
	*o = slices.DeleteFunc(*o, func(m jsonMember) bool { return m.Key == key })
}

// byteList is a list of bytes that is written as a JSON array of their
// numbers, as the fill value of a raw type is. It shares the bytes it is
// made from: an element of r8388608 is a megabyte, and a []any of it would
// take sixteen.
type byteList []byte

// MarshalJSON lets jsonObject values be passed to encoding/json too.
func (o jsonObject) MarshalJSON() ([]byte, error) { return marshalPython(o, -1) }

// maxNesting is how deep the arrays and objects of a document can be nested:
// as deep as encoding/json decodes them. Python 3.12's json stops at 9,997.
const maxNesting = 10000

// checkNesting refuses a document nested deeper than maxNesting. Unlike the
// other decoders of encoding/json, Decoder.Token has no limit before Go 1.27,
// and parseOrderedValue calls itself for each level: a few megabytes of
// brackets would overflow the stack, which ends the program.
func checkNesting(doc []byte) error {
	if len(doc) <= maxNesting {
		return nil
	}
	depth := 0
	for i := 0; i < len(doc); i++ {
		switch doc[i] {
		case '"':
			for i++; i < len(doc) && doc[i] != '"'; i++ {
				if doc[i] == '\\' {
					i++
				}
			}
		case '[', '{':
			if depth++; depth > maxNesting {
				return fmt.Errorf("%w: JSON nested more than %d levels deep", ErrUnsupported, maxNesting)
			}
		case ']', '}':
			depth--
		}
	}
	return nil
}

// parseOrdered decodes JSON keeping object key order (as jsonObject) and
// numbers exact (as json.Number). Python's bare NaN, Infinity and
// -Infinity become float64 values.
func parseOrdered(raw []byte) (any, error) {
	if err := checkNesting(raw); err != nil {
		return nil, err
	}
	v, err := parseOrderedStrict(raw)
	if err == nil {
		return v, nil
	}
	fixed, marks, ok := pythonNonFinite(raw)
	if !ok {
		return nil, err
	}
	v, err2 := parseOrderedStrict(fixed)
	if err2 != nil {
		return nil, err
	}
	return marks.floats(v), nil
}

func parseOrderedStrict(raw []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	v, err := parseOrderedValue(dec)
	if err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err == nil {
		return nil, fmt.Errorf("zarr: trailing data after JSON value")
	}
	return v, nil
}

// unmarshalPython is json.Unmarshal for documents Python's json wrote:
// it also accepts bare NaN, Infinity and -Infinity, which json.RawMessage
// and json.Number values in v then hold as written (strconv.ParseFloat
// reads all three). json.RawMessage values hold U+FFFD in place of bytes that
// are not UTF-8, as strings do, so that they can be written back.
func unmarshalPython(doc []byte, v any) error {
	err := json.Unmarshal(doc, v)
	if !utf8.Valid(doc) {
		doc = []byte(string(bytes.Runes(doc)))
		if err == nil {
			return json.Unmarshal(doc, v)
		}
	}
	if err == nil {
		return nil
	}
	if nested := checkNesting(doc); nested != nil {
		return nested // callers can test for this one
	}
	fixed, marks, ok := pythonNonFinite(doc)
	if !ok || json.Unmarshal(fixed, v) != nil {
		return err
	}
	marks.restore(reflect.ValueOf(v))
	return nil
}

// Python's json writes non-finite floats as bare NaN, Infinity and
// -Infinity, which encoding/json refuses. To decode a document holding
// them, pythonNonFinite replaces them by numbers that occur nowhere in the
// document, so that no value it holds (string or number) can be taken for
// one: nonFiniteMarks turns them back into float64 values, or into the
// original tokens within json.RawMessage values.
type nonFiniteMarks [3]string

var nonFiniteTokens = [3]string{"NaN", "Infinity", "-Infinity"}

var nonFiniteFloats = [3]float64{math.NaN(), math.Inf(1), math.Inf(-1)}

// pythonNonFinite returns raw with its bare NaN, Infinity and -Infinity
// tokens replaced by marks, or false if it has none.
func pythonNonFinite(raw []byte) ([]byte, nonFiniteMarks, bool) {
	// The marks share an exponent that raw does not contain, and overflow
	// float64, so that decoding one into a float64 fails: E+99999999 and
	// the first number that does not follow it anywhere in raw. If it
	// occurs n times, one of the n+1 numbers up to n is free, so the marks
	// stay short whatever raw holds.
	exp := "E+99999999"
	n := bytes.Count(raw, []byte(exp))
	width := len(strconv.Itoa(n))
	used := make([]bool, n+1)
	for rest := raw; ; {
		_, after, ok := bytes.Cut(rest, []byte(exp))
		if !ok {
			break
		}
		if len(after) >= width {
			if d, err := strconv.ParseUint(string(after[:width]), 10, 64); err == nil && d <= uint64(n) {
				used[d] = true
			}
		}
		rest = after
	}
	exp += fmt.Sprintf("%0*d", width, slices.Index(used, false))
	marks := nonFiniteMarks{"1" + exp, "2" + exp, "3" + exp}
	// A token touching a letter, digit, sign or point, as in -NaN or
	// NaN1, is not one: it is left for the decoder to refuse.
	word := func(i int) bool {
		if i < 0 || i >= len(raw) {
			return false
		}
		c := raw[i]
		return c >= '0' && c <= '9' || c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z' || c == '+' || c == '-' || c == '.'
	}
	var out bytes.Buffer
	found := false
	inString := false
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		if inString {
			out.WriteByte(c)
			if c == '\\' && i+1 < len(raw) {
				i++
				out.WriteByte(raw[i])
			} else if c == '"' {
				inString = false
			}
			continue
		}
		if c == '"' {
			inString = true
		}
		k := -1
		for j, tok := range nonFiniteTokens {
			if bytes.HasPrefix(raw[i:], []byte(tok)) && !word(i-1) && !word(i+len(tok)) {
				k = j
			}
		}
		if k < 0 {
			out.WriteByte(c)
			continue
		}
		out.WriteString(marks[k])
		i += len(nonFiniteTokens[k]) - 1
		found = true
	}
	return out.Bytes(), marks, found
}

// floats returns v (as parseOrderedStrict decodes it) with the marks
// replaced by float64 values.
func (m nonFiniteMarks) floats(v any) any {
	switch x := v.(type) {
	case jsonObject:
		for i := range x {
			x[i].Value = m.floats(x[i].Value)
		}
	case []any:
		for i := range x {
			x[i] = m.floats(x[i])
		}
	case json.Number:
		if f, ok := m.float(x); ok {
			return f
		}
	}
	return v
}

// float returns the value n stands for, if it is one of the marks.
func (m nonFiniteMarks) float(n json.Number) (float64, bool) {
	for i, mark := range m {
		if string(n) == mark {
			return nonFiniteFloats[i], true
		}
	}
	return 0, false
}

var (
	rawMessageType = reflect.TypeFor[json.RawMessage]()
	numberType     = reflect.TypeFor[json.Number]()
)

// restore puts the original tokens back into the json.RawMessage and
// json.Number values in v, which json.Unmarshal filled.
func (m nonFiniteMarks) restore(v reflect.Value) {
	if v.Type() == numberType {
		for i, mark := range m {
			if v.String() == mark {
				v.SetString(nonFiniteTokens[i])
			}
		}
		return
	}
	if v.Type() == rawMessageType {
		b := v.Bytes()
		for i, mark := range m {
			b = bytes.ReplaceAll(b, []byte(mark), []byte(nonFiniteTokens[i]))
		}
		v.SetBytes(b)
		return
	}
	switch v.Kind() {
	case reflect.Pointer:
		if !v.IsNil() {
			m.restore(v.Elem())
		}
	case reflect.Struct:
		for i := range v.NumField() {
			if v.Type().Field(i).IsExported() {
				m.restore(v.Field(i))
			}
		}
	case reflect.Slice, reflect.Array:
		for i := range v.Len() {
			m.restore(v.Index(i))
		}
	case reflect.Map:
		for it := v.MapRange(); it.Next(); {
			e := reflect.New(v.Type().Elem()).Elem()
			e.Set(it.Value())
			m.restore(e)
			v.SetMapIndex(it.Key(), e)
		}
	}
}

// indexedKeys is how many members an object has when the parser starts to
// keep an index of them.
const indexedKeys = 16

func parseOrderedValue(dec *json.Decoder) (any, error) {
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	switch t := tok.(type) {
	case json.Delim:
		switch t {
		case '{':
			obj := jsonObject{}
			// Where each key is, once the object has so many that looking
			// through its members for every new one would add up: the
			// consolidated metadata of a large hierarchy has a key a node.
			var at map[string]int
			for dec.More() {
				kt, err := dec.Token()
				if err != nil {
					return nil, err
				}
				k, _ := kt.(string)
				v, err := parseOrderedValue(dec)
				if err != nil {
					return nil, err
				}
				if at == nil && len(obj) == indexedKeys {
					at = make(map[string]int, 2*indexedKeys)
					for i, m := range obj {
						at[m.Key] = i
					}
				}
				if at == nil {
					obj.set(k, v)
				} else if i, ok := at[k]; ok {
					obj[i].Value = v
				} else {
					at[k] = len(obj)
					obj = append(obj, jsonMember{k, v})
				}
			}
			_, err := dec.Token()
			return obj, err
		case '[':
			arr := []any{}
			for dec.More() {
				v, err := parseOrderedValue(dec)
				if err != nil {
					return nil, err
				}
				arr = append(arr, v)
			}
			_, err := dec.Token()
			return arr, err
		}
		return nil, fmt.Errorf("zarr: unexpected JSON delimiter %v", t)
	}
	return tok, nil
}

// marshalPython encodes v like Python's json.dumps(v, indent=indent);
// indent < 0 means indent=None (compact, ", " and ": " separators).
func marshalPython(v any, indent int) ([]byte, error) {
	var buf pythonWriter
	if err := writePython(&buf, v, indent, 0); err != nil {
		return nil, err
	}
	if buf.notUTF8 != "" {
		return nil, fmt.Errorf("%w: %q", ErrNotUTF8, buf.notUTF8)
	}
	return buf.Bytes(), nil
}

// marshalConfig encodes a codec configuration for the functions that make a
// CodecSpec and return no error. Text that is not UTF-8 stays as it is, and
// marshalPython refuses the metadata that the configuration becomes part of.
func marshalConfig(v any) json.RawMessage {
	var buf pythonWriter
	if writePython(&buf, v, -1, 0) != nil {
		return nil
	}
	return buf.Bytes()
}

// pythonWriter holds a JSON document while it is written.
type pythonWriter struct {
	bytes.Buffer
	// notUTF8 is the first text in the document that is not UTF-8. Its bytes
	// are written as they are.
	notUTF8 string
}

func writePython(buf *pythonWriter, v any, indent, depth int) error {
	newline := func(d int) {
		if indent >= 0 {
			buf.WriteByte('\n')
			buf.WriteString(strings.Repeat(" ", indent*d))
		}
	}
	sep := ", "
	if indent >= 0 {
		sep = ","
	}
	switch x := v.(type) {
	case nil:
		buf.WriteString("null")
		return nil
	case bool:
		if x {
			buf.WriteString("true")
		} else {
			buf.WriteString("false")
		}
		return nil
	case string:
		writePythonString(buf, x)
		return nil
	case json.Number:
		s := x.String()
		if strings.ContainsAny(s, ".eE") {
			f, err := x.Float64()
			if err != nil && !math.IsInf(f, 0) {
				return err
			}
			buf.WriteString(pythonFloat(f))
		} else {
			// As Python's int: "-0" is 0.
			n, ok := new(big.Int).SetString(s, 10)
			if !ok {
				return fmt.Errorf("zarr: invalid JSON number %q", s)
			}
			buf.WriteString(n.String())
		}
		return nil
	case float64:
		buf.WriteString(pythonFloat(x))
		return nil
	case float32:
		buf.WriteString(pythonFloat(float64(x)))
		return nil
	case int:
		buf.WriteString(strconv.Itoa(x))
		return nil
	case int64:
		buf.WriteString(strconv.FormatInt(x, 10))
		return nil
	case uint64:
		buf.WriteString(strconv.FormatUint(x, 10))
		return nil
	case json.RawMessage:
		if !utf8.Valid(x) {
			buf.notUTF8 = cmp.Or(buf.notUTF8, string(x))
			buf.Write(x)
			return nil
		}
		p, err := parseOrdered(x)
		if err != nil {
			return err
		}
		return writePython(buf, p, indent, depth)
	case jsonObject:
		if len(x) == 0 {
			buf.WriteString("{}")
			return nil
		}
		buf.WriteByte('{')
		for i, m := range x {
			if i > 0 {
				buf.WriteString(sep)
			}
			newline(depth + 1)
			writePythonString(buf, m.Key)
			buf.WriteString(": ")
			if err := writePython(buf, m.Value, indent, depth+1); err != nil {
				return err
			}
		}
		newline(depth)
		buf.WriteByte('}')
		return nil
	case map[string]any:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		obj := make(jsonObject, len(keys))
		for i, k := range keys {
			obj[i] = jsonMember{k, x[k]}
		}
		return writePython(buf, obj, indent, depth)
	case []any:
		if len(x) == 0 {
			buf.WriteString("[]")
			return nil
		}
		buf.WriteByte('[')
		for i, e := range x {
			if i > 0 {
				buf.WriteString(sep)
			}
			newline(depth + 1)
			if err := writePython(buf, e, indent, depth+1); err != nil {
				return err
			}
		}
		newline(depth)
		buf.WriteByte(']')
		return nil
	case byteList:
		if len(x) == 0 {
			buf.WriteString("[]")
			return nil
		}
		// The line break and the indentation before each number.
		pad := ""
		if indent >= 0 {
			pad = "\n" + strings.Repeat(" ", indent*(depth+1))
		}
		buf.Grow(len(x) * (len(sep) + len(pad) + 3))
		buf.WriteByte('[')
		for i, b := range x {
			if i > 0 {
				buf.WriteString(sep)
			}
			buf.WriteString(pad)
			buf.Write(strconv.AppendUint(buf.AvailableBuffer(), uint64(b), 10))
		}
		newline(depth)
		buf.WriteByte(']')
		return nil
	case json.Marshaler:
		raw, err := x.MarshalJSON()
		if err != nil {
			return err
		}
		return writePython(buf, json.RawMessage(raw), indent, depth)
	}
	// Other slices, maps and numbers via reflection.
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Slice, reflect.Array:
		if rv.Kind() == reflect.Slice && rv.IsNil() {
			buf.WriteString("null")
			return nil
		}
		items := make([]any, rv.Len())
		for i := range items {
			items[i] = rv.Index(i).Interface()
		}
		return writePython(buf, items, indent, depth)
	case reflect.Map:
		if rv.Type().Key().Kind() != reflect.String {
			break
		}
		m := make(map[string]any, rv.Len())
		for it := rv.MapRange(); it.Next(); {
			m[it.Key().String()] = it.Value().Interface()
		}
		return writePython(buf, m, indent, depth)
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		buf.WriteString(strconv.FormatInt(rv.Int(), 10))
		return nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		buf.WriteString(strconv.FormatUint(rv.Uint(), 10))
		return nil
	case reflect.Float32, reflect.Float64:
		buf.WriteString(pythonFloat(rv.Float()))
		return nil
	case reflect.Bool:
		return writePython(buf, rv.Bool(), indent, depth)
	case reflect.String:
		writePythonString(buf, rv.String())
		return nil
	case reflect.Pointer, reflect.Interface:
		if rv.IsNil() {
			buf.WriteString("null")
			return nil
		}
		return writePython(buf, rv.Elem().Interface(), indent, depth)
	}
	// Structs and anything else: through encoding/json.
	raw, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if s := notUTF8In(rv); s != "" {
		writePythonString(buf, s)
		return nil
	}
	return writePython(buf, json.RawMessage(raw), indent, depth)
}

var (
	jsonMarshaler = reflect.TypeFor[json.Marshaler]()
	textMarshaler = reflect.TypeFor[encoding.TextMarshaler]()
)

// notUTF8In returns the first text that is not UTF-8 in a value that
// json.Marshal has encoded (which has no cycles, then), or "". Marshal writes
// U+FFFD for such bytes and reports nothing. What a json.Marshaler returns it
// writes as it is, so writePython finds it there. What an
// encoding.TextMarshaler returns is not checked.
func notUTF8In(v reflect.Value) string {
	switch v.Kind() {
	case reflect.Invalid: // the value of a nil interface or pointer
		return ""
	case reflect.Interface:
		return notUTF8In(v.Elem())
	}
	if p := reflect.PointerTo(v.Type()); p.Implements(jsonMarshaler) || p.Implements(textMarshaler) {
		return ""
	}
	switch v.Kind() {
	case reflect.String:
		if s := v.String(); !utf8.ValidString(s) {
			return s
		}
	case reflect.Pointer:
		return notUTF8In(v.Elem())
	case reflect.Slice, reflect.Array:
		for i := range v.Len() {
			if s := notUTF8In(v.Index(i)); s != "" {
				return s
			}
		}
	case reflect.Map:
		for it := v.MapRange(); it.Next(); {
			if s := cmp.Or(notUTF8In(it.Key()), notUTF8In(it.Value())); s != "" {
				return s
			}
		}
	case reflect.Struct:
		for i := range v.NumField() {
			f := v.Type().Field(i)
			encoded := f.IsExported() || f.Anonymous && f.Type.Kind() == reflect.Struct
			if !encoded || f.Tag.Get("json") == "-" {
				continue
			}
			if s := notUTF8In(v.Field(i)); s != "" {
				return s
			}
		}
	}
	return ""
}

// writePythonString writes s as json.dumps does with ensure_ascii=True.
func writePythonString(buf *pythonWriter, s string) {
	buf.WriteByte('"')
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		i += size
		switch {
		case r == utf8.RuneError && size == 1:
			buf.notUTF8 = cmp.Or(buf.notUTF8, s)
			buf.WriteByte(s[i-1])
		case r == '"':
			buf.WriteString(`\"`)
		case r == '\\':
			buf.WriteString(`\\`)
		case r == '\n':
			buf.WriteString(`\n`)
		case r == '\r':
			buf.WriteString(`\r`)
		case r == '\t':
			buf.WriteString(`\t`)
		case r == '\b':
			buf.WriteString(`\b`)
		case r == '\f':
			buf.WriteString(`\f`)
		case r < 0x20 || (r >= 0x7f && r < 0x10000): // ensure_ascii: all but " " to "~"
			fmt.Fprintf(buf, `\u%04x`, r)
		case r >= 0x10000:
			r -= 0x10000
			fmt.Fprintf(buf, `\u%04x\u%04x`, 0xd800+(r>>10), 0xdc00+(r&0x3ff))
		default:
			buf.WriteRune(r)
		}
	}
	buf.WriteByte('"')
}

// pythonFloat formats f as Python's float.__repr__ (and json.dumps).
func pythonFloat(f float64) string {
	switch {
	case math.IsNaN(f):
		return "NaN"
	case math.IsInf(f, 1):
		return "Infinity"
	case math.IsInf(f, -1):
		return "-Infinity"
	}
	// Shortest round-trip digits and decimal exponent.
	e := strconv.FormatFloat(f, 'e', -1, 64) // e.g. "-1.2345e+06"
	neg := strings.HasPrefix(e, "-")
	e = strings.TrimPrefix(e, "-")
	mant, expStr, _ := strings.Cut(e, "e")
	exp, _ := strconv.Atoi(expStr)
	digits := strings.Replace(mant, ".", "", 1)
	var s string
	if exp < -4 || exp >= 16 {
		s = digits[:1]
		if len(digits) > 1 {
			s += "." + digits[1:]
		}
		sign := "+"
		if exp < 0 {
			sign, exp = "-", -exp
		}
		s += fmt.Sprintf("e%s%02d", sign, exp)
	} else if exp < 0 {
		s = "0." + strings.Repeat("0", -exp-1) + digits
	} else if len(digits) <= exp+1 {
		s = digits + strings.Repeat("0", exp+1-len(digits)) + ".0"
	} else {
		s = digits[:exp+1] + "." + digits[exp+1:]
	}
	if neg {
		s = "-" + s
	}
	return s
}
