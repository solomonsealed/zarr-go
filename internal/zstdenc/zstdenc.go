// Package zstdenc compresses with zstd encoders that it reuses.
package zstdenc

import (
	"bytes"
	"math"
	"math/bits"
	"runtime"
	"slices"
	"sync"

	"github.com/klauspost/compress/zstd"
)

// Options are the settings of an encoder. The output for the same options and
// input is always the same.
type Options struct {
	Level zstd.EncoderLevel
	// Checksum adds the frame checksum.
	Checksum bool
	// AllLiterals codes the literals of blocks without matches, as C zstd
	// does, instead of storing such blocks as they are.
	AllLiterals bool
}

// Compress compresses src into one frame, a slice without room to spare.
func Compress(src []byte, o Options) ([]byte, error) {
	if len(src) == 0 {
		// The frame is the same with all options, and every new array encodes
		// an empty chunk to check them.
		o = Options{Level: zstd.SpeedFastest}
	}
	e, err := Get(o, len(src))
	if err != nil {
		return nil, err
	}
	defer e.Release()
	// EncodeAll would grow a slice of its own from nothing.
	e.buf = e.Append(slices.Grow(e.buf[:0], e.enc.MaxEncodedSize(len(src))), src)
	return bytes.Clone(e.buf), nil
}

// An Encoder compresses one input after another.
type Encoder struct {
	enc  *zstd.Encoder
	pool *sync.Pool
	fits int    // the longest input it is meant for
	buf  []byte // for Compress
}

var (
	// pools holds the encoders that are not in use, by their options. The
	// garbage collector removes them from there. One takes 3 to 7 MiB for
	// chunks of 1 MiB, and 37 at the best level.
	pools [zstd.SpeedBestCompression + 1][2][2]sync.Pool
	// slots has room for as many encoders in use as can run at once. More
	// would only take memory.
	slots = sync.OnceValue(func() chan struct{} { return make(chan struct{}, runtime.GOMAXPROCS(0)) })
)

// Get returns an encoder for inputs of up to n bytes, which Release has to
// follow. It waits while there are as many in use as can run at once, so the
// caller must not hold one already.
func Get(o Options, n int) (*Encoder, error) {
	slots() <- struct{}{}
	pool := &pools[o.Level][index(o.Checksum)][index(o.AllLiterals)]
	e, _ := pool.Get().(*Encoder)
	// Leave one that is too small to the garbage collector, so that chunks of
	// several sizes do not keep an encoder each.
	if e == nil || e.fits < n {
		var err error
		if e, err = newEncoder(o, n); err != nil {
			<-slots()
			return nil, err
		}
		e.pool = pool
	}
	return e, nil
}

// Release gives the encoder back for others to use.
func (e *Encoder) Release() {
	if cap(e.buf) > 2*maxWindow { // more than any history
		e.buf = nil
	}
	e.pool.Put(e)
	<-slots()
}

// Append compresses src into one frame and appends it to dst.
func (e *Encoder) Append(dst, src []byte) []byte { return e.enc.EncodeAll(src, dst) }

// AppendParts is Append, but ends a zstd block after every n bytes of src. The
// last part also has what is left over of less than n bytes. A block has one code for all of its literals, so this helps if the bytes of one
// part differ widely from those of the next. C zstd finds such places by itself.
func (e *Encoder) AppendParts(dst, src []byte, n int) ([]byte, error) {
	out := &appender{dst}
	e.enc.ResetContentSize(out, int64(len(src)))
	for len(src) > 0 {
		part := src
		if len(src) >= 2*n {
			part = src[:n]
		}
		if _, err := e.enc.Write(part); err != nil {
			return nil, err
		}
		if src = src[len(part):]; len(src) > 0 {
			if err := e.enc.Flush(); err != nil {
				return nil, err
			}
		}
	}
	if err := e.enc.Close(); err != nil {
		return nil, err
	}
	dst, out.buf = out.buf, nil // the library's encoder keeps out
	return dst, nil
}

// An appender is a writer that appends to a slice.
type appender struct{ buf []byte }

func (a *appender) Write(p []byte) (int, error) {
	a.buf = append(a.buf, p...)
	return len(p), nil
}

func index(b bool) int {
	if b {
		return 1
	}
	return 0
}

const (
	maxWindow = 8 << 20 // the window of the library's encoders
	minWindow = 128 << 10
)

// newEncoder returns an encoder for inputs of up to n bytes. Its output is the
// same as with the default window and buffers, but it takes less memory.
//
// An encoder copies its input to a history of twice the window, 16 MiB by
// default, however short the input is. A window that is as long as the input
// finds the same matches. The history then never has to make room, so that
// the smaller one of WithLowerEncoderMem costs no time. For a longer input it
// does, because the history moves for each block of 128 KiB. In WebAssembly,
// where memory is scarce, it is still used.
func newEncoder(o Options, n int) (*Encoder, error) {
	window, fits, lowMem := maxWindow, math.MaxInt, runtime.GOARCH == "wasm"
	if o.Level == zstd.SpeedFastest {
		window /= 2
	}
	if n <= window {
		window = max(minWindow, 1<<bits.Len(uint(max(n, 1)-1)))
		fits, lowMem = window, true
	}
	enc, err := zstd.NewWriter(nil,
		zstd.WithEncoderLevel(o.Level), // sets a window and a block size
		zstd.WithWindowSize(window),
		zstd.WithEncoderCRC(o.Checksum),
		zstd.WithAllLitEntropyCompression(o.AllLiterals || o.Level > zstd.SpeedDefault),
		zstd.WithEncoderConcurrency(1),
		zstd.WithLowerEncoderMem(lowMem),
		zstd.WithZeroFrames(true))
	if err != nil {
		return nil, err
	}
	return &Encoder{enc: enc, fits: fits}, nil
}
