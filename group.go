package zarr

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
)

// ErrNotFound is returned when a node does not exist.
var ErrNotFound = errors.New("zarr: node not found")

// ErrExists is returned when creating a node where one exists.
var ErrExists = errors.New("zarr: node exists")

// Node is an *Array or a *Group.
type Node interface {
	Path() string
	ZarrFormat() int
	Attributes() map[string]any
}

// CreateOptions tunes array and group creation.
type CreateOptions struct {
	Options
	// Overwrite deletes everything under the path first, whether or not a
	// node is there, as zarr-python does; a DirDeleter deletes what its
	// DeleteDir does. Without it, creating over an existing node fails
	// with ErrExists. A store that can neither list (ListableStore) nor
	// delete a directory cannot find a node's chunks to delete them, so
	// there creating over a node fails with ErrExists even with Overwrite.
	// Either way, a path inside an array is refused before anything is
	// deleted. So is a path that is a symbolic link in a LocalStore. Links
	// below the path are removed, and what they point to is kept.
	Overwrite bool
}

// Group is a Zarr group.
type Group struct {
	store  Store
	path   string
	format int
	attrs  map[string]any
	raw    any        // ordered attributes
	doc    jsonObject // v3 zarr.json
	// extra holds the extra fields of a v3 group (objects with
	// "must_understand": false), kept and written back unchanged.
	extra jsonObject
	// consolidated maps member paths (relative to the group) to their
	// metadata, when the group has consolidated metadata (an empty map
	// when it lists no members).
	consolidated map[string]consolidatedEntry
	// inherited reports that consolidated is the part of its parent's
	// consolidated metadata below the group, not its own.
	inherited bool
	// rebuild ignores consolidated metadata, the group's and that of the
	// groups below it, so that every member comes from the store: what
	// ConsolidateMetadata gathers, as zarr-python does with
	// use_consolidated_for_children=False.
	rebuild bool
	opts    Options // captured at open for lazily opened members
}

type consolidatedEntry struct {
	format int
	array  bool
	doc    []byte // zarr.json or .zarray
	attrs  []byte // v2 .zattrs
}

func (g *Group) Path() string    { return g.path }
func (g *Group) ZarrFormat() int { return g.format }

// Attributes returns a copy of the user attributes, which the caller may
// change.
func (g *Group) Attributes() map[string]any { return copyAttributes(g.attrs) }

// Consolidated reports whether the group was opened with consolidated
// metadata, which then answers member lookups.
func (g *Group) Consolidated() bool { return g.consolidated != nil }

// ---------------------------------------------------------------------------
// Reading metadata

// nodeDocs is the metadata of a node.
type nodeDocs struct {
	format   int
	nodeType string
	doc      []byte // zarr.json, .zarray or .zgroup
	attrs    []byte // v2 .zattrs
}

// readNode reads the metadata of the node at p with up to limit store calls
// at once. With format 0, Zarr v3 zarr.json wins over Zarr v2 documents, as
// in zarr-python's zarr.open; with 3 or 2, only that format's documents
// count, as for the members of a group in zarr-python.
func readNode(ctx context.Context, store Store, p string, format, limit int) (*nodeDocs, error) {
	if format != 2 {
		doc, ok, err := store.Get(ctx, joinKey(p, "zarr.json"), ByteRange{})
		if err != nil {
			return nil, err
		}
		if ok {
			nodeType, err := nodeTypeV3(p, doc)
			if err != nil {
				return nil, err
			}
			return &nodeDocs{format: 3, nodeType: nodeType, doc: doc}, nil
		}
		if format == 3 {
			return nil, fmt.Errorf("%w: no Zarr v3 node at %q", ErrNotFound, p)
		}
	}
	n := &nodeDocs{format: 2}
	var attrs, array []byte
	var hasAttrs, isArray bool
	err := each(ctx, limit, 2, func(i int) (err error) {
		if i == 0 {
			attrs, hasAttrs, err = store.Get(ctx, joinKey(p, ".zattrs"), ByteRange{})
		} else {
			array, isArray, err = store.Get(ctx, joinKey(p, ".zarray"), ByteRange{})
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	if hasAttrs {
		n.attrs = attrs
	}
	if isArray {
		n.nodeType, n.doc = "array", array
		return n, nil
	}
	if doc, ok, err := store.Get(ctx, joinKey(p, ".zgroup"), ByteRange{}); err != nil {
		return nil, err
	} else if ok {
		n.nodeType, n.doc = "group", doc
		return n, nil
	}
	return nil, fmt.Errorf("%w: %q", ErrNotFound, p)
}

// nodeTypeV3 returns the node_type of doc, the zarr.json at p.
func nodeTypeV3(p string, doc []byte) (string, error) {
	var probe struct {
		ZarrFormat int    `json:"zarr_format"`
		NodeType   string `json:"node_type"`
	}
	if err := unmarshalPython(doc, &probe); err != nil {
		return "", fmt.Errorf("zarr: invalid %s: %w", joinKey(p, "zarr.json"), err)
	}
	return probe.NodeType, nil
}

// each calls f with 0 to n-1, up to limit calls at once, and returns the
// error that calling it in a loop would: that of the first call to fail in
// this order, not in time. So once a call has failed or ctx is done, no more
// start, but those in progress finish before each returns.
func each(ctx context.Context, limit, n int, f func(i int) error) error {
	var (
		mu     sync.Mutex
		next   int
		failed = n // the first to fail
		err    error
	)
	take := func() (i int, ok bool) {
		mu.Lock()
		defer mu.Unlock()
		i = next
		next++
		return i, i < failed
	}
	call := func(i int) (err error) {
		// As in a pool: a panic in a goroutine would end the program.
		defer func() {
			if r := recover(); r != nil {
				err = fmt.Errorf("zarr: panic while processing a node: %v", r)
			}
		}()
		if err := ctx.Err(); err != nil {
			return err
		}
		return f(i)
	}
	work := func() {
		for i, ok := take(); ok; i, ok = take() {
			if e := call(i); e != nil {
				mu.Lock()
				if i < failed {
					failed, err = i, e
				}
				mu.Unlock()
			}
		}
	}
	var others sync.WaitGroup
	for range min(limit, n) - 1 {
		others.Go(work)
	}
	work()
	others.Wait()
	return err
}

// defaultConcurrency is what a zero Options.Concurrency means.
const defaultConcurrency = 16

func (o *Options) concurrency() int {
	if o == nil || o.Concurrency <= 0 {
		return defaultConcurrency
	}
	return o.Concurrency
}

// Open opens the array or group at path.
func Open(ctx context.Context, store Store, p string, opts *Options) (Node, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p, err := normalizePath(p)
	if err != nil {
		return nil, err
	}
	n, err := readNode(ctx, store, p, 0, opts.concurrency())
	if err != nil {
		return nil, err
	}
	return openNode(ctx, store, p, n, opts, true)
}

// openNode opens the node at p from its metadata. A group's consolidated
// metadata is read only if consolidated is true; otherwise another
// group's replaces it, or it is ignored.
func openNode(ctx context.Context, store Store, p string, n *nodeDocs, opts *Options, consolidated bool) (Node, error) {
	switch n.nodeType {
	case "array":
		return arrayFromDocs(store, p, n, opts)
	case "group":
		return groupFromDocs(ctx, store, p, n, opts, consolidated)
	}
	return nil, fmt.Errorf("zarr: %q has node_type %q", p, n.nodeType)
}

// OpenArray opens the array at path in store.
func OpenArray(ctx context.Context, store Store, p string, opts *Options) (*Array, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	node, err := Open(ctx, store, p, opts)
	if err != nil {
		return nil, err
	}
	a, ok := node.(*Array)
	if !ok {
		return nil, fmt.Errorf("zarr: %q is a group, not an array", p)
	}
	return a, nil
}

// OpenGroup opens the group at path in store, using its consolidated
// metadata if it has any.
func OpenGroup(ctx context.Context, store Store, p string, opts *Options) (*Group, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	node, err := Open(ctx, store, p, opts)
	if err != nil {
		return nil, err
	}
	g, ok := node.(*Group)
	if !ok {
		return nil, fmt.Errorf("zarr: %q is an array, not a group", p)
	}
	return g, nil
}

func arrayFromDocs(store Store, p string, n *nodeDocs, opts *Options) (*Array, error) {
	var m *Metadata
	var err error
	if n.format == 2 {
		m, err = ParseMetadataV2WithOptions(n.doc, n.attrs, opts)
	} else {
		m, err = parseV3Metadata(n.doc, opts)
	}
	if err != nil {
		return nil, fmt.Errorf("zarr: array %q: %w", p, err)
	}
	a, err := NewArrayFromMetadata(m, StoreChunks(store, p, m.ChunkKeyEncoding), opts)
	if err != nil {
		return nil, fmt.Errorf("zarr: array %q: %w", p, err)
	}
	a.store, a.path = store, p
	return a, nil
}

func groupFromDocs(ctx context.Context, store Store, p string, n *nodeDocs, opts *Options, consolidated bool) (*Group, error) {
	g := &Group{store: store, path: p, format: n.format}
	if opts != nil {
		g.opts = *opts
	}
	var err error
	if n.format == 3 {
		o, err := parseOrdered(n.doc)
		if err != nil {
			return nil, fmt.Errorf("zarr: group %q: %w", p, err)
		}
		g.doc, _ = o.(jsonObject)
		if g.extra, err = groupExtraFields(g.doc); err != nil {
			return nil, fmt.Errorf("zarr: group %q: %w", p, err)
		}
		var raw struct {
			ZarrFormat   int             `json:"zarr_format"`
			Attributes   json.RawMessage `json:"attributes"`
			Consolidated *struct {
				Kind     string                     `json:"kind"`
				Metadata map[string]json.RawMessage `json:"metadata"`
			} `json:"consolidated_metadata"`
		}
		if err := unmarshalPython(n.doc, &raw); err != nil {
			return nil, fmt.Errorf("zarr: group %q: %w", p, err)
		}
		if raw.ZarrFormat != 3 {
			return nil, fmt.Errorf("zarr: group %q: %w: zarr_format %d", p, ErrUnsupported, raw.ZarrFormat)
		}
		if g.attrs, err = decodeAttributes(raw.Attributes); err != nil {
			return nil, err
		}
		g.raw, _ = g.doc.get("attributes")
		if c := raw.Consolidated; consolidated && c != nil && c.Metadata != nil {
			g.consolidated = map[string]consolidatedEntry{}
			for k, v := range c.Metadata {
				var probe struct {
					NodeType string `json:"node_type"`
				}
				unmarshalPython(v, &probe)
				g.consolidated[k] = consolidatedEntry{format: 3, array: probe.NodeType == "array", doc: v}
			}
		}
		return g, nil
	}
	var zg struct {
		ZarrFormat int `json:"zarr_format"`
	}
	if err := unmarshalPython(n.doc, &zg); err != nil {
		return nil, fmt.Errorf("zarr: group %q: invalid .zgroup: %w", p, err)
	}
	if zg.ZarrFormat != 2 {
		return nil, fmt.Errorf("zarr: group %q: .zgroup has zarr_format %d", p, zg.ZarrFormat)
	}
	if n.attrs != nil {
		if g.attrs, err = decodeAttributes(n.attrs); err != nil {
			return nil, err
		}
		g.raw, _ = parseOrdered(n.attrs)
	} else {
		g.attrs = map[string]any{}
	}
	if !consolidated {
		return g, nil
	}
	// Zarr v2 consolidated metadata lives in .zmetadata.
	zm, ok, err := store.Get(ctx, joinKey(p, ".zmetadata"), ByteRange{})
	if err != nil {
		return nil, err
	}
	if ok {
		var raw struct {
			Metadata map[string]json.RawMessage `json:"metadata"`
		}
		if err := unmarshalPython(zm, &raw); err != nil {
			return nil, fmt.Errorf("zarr: invalid .zmetadata: %w", err)
		}
		g.consolidated = map[string]consolidatedEntry{}
		for k, v := range raw.Metadata {
			dir, file := path.Split(k)
			dir = strings.TrimSuffix(dir, "/")
			if dir == "" {
				continue // the group itself
			}
			e := g.consolidated[dir]
			e.format = 2
			switch file {
			case ".zarray":
				e.array, e.doc = true, v
			case ".zgroup":
				e.doc = v
			case ".zattrs":
				e.attrs = v
			}
			g.consolidated[dir] = e
		}
	}
	return g, nil
}

// ---------------------------------------------------------------------------
// Members

// Member opens a member (a child, or a descendant with a "/"-separated
// relative path). As in zarr-python, members are nodes of the group's
// Zarr format (Open finds either), and with consolidated metadata, only
// nodes it lists are found.
func (g *Group) Member(ctx context.Context, name string) (Node, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	name, full, err := g.memberPath(name)
	if err != nil {
		return nil, err
	}
	var n *nodeDocs
	if g.consolidated != nil {
		e, ok := g.consolidated[name]
		if !ok || e.doc == nil {
			return nil, fmt.Errorf("%w: %q not in consolidated metadata", ErrNotFound, name)
		}
		n = e.nodeDocs()
	} else if n, err = readNode(ctx, g.store, full, g.format, g.opts.concurrency()); err != nil {
		return nil, err
	}
	return g.openMember(ctx, name, full, n)
}

// openMember opens the member at rel (full in the store) from its
// metadata.
func (g *Group) openMember(ctx context.Context, rel, full string, n *nodeDocs) (Node, error) {
	// A member group's own consolidated metadata is not read when this
	// group's replaces it or is being rebuilt.
	node, err := openNode(ctx, g.store, full, n, &g.opts, g.consolidated == nil && !g.rebuild)
	sub, ok := node.(*Group)
	if !ok || err != nil {
		return node, err
	}
	if g.consolidated != nil {
		// The group inherits its descendants' metadata and stores that
		// snapshot with its attributes, as zarr-python does.
		sub.consolidated = map[string]consolidatedEntry{}
		for k, v := range g.consolidated {
			if rest, ok := strings.CutPrefix(k, rel+"/"); ok {
				sub.consolidated[rest] = v
			}
		}
		sub.inherited = true
	} else if g.rebuild {
		sub.consolidated, sub.rebuild = nil, true
	}
	return node, nil
}

func (e consolidatedEntry) nodeDocs() *nodeDocs {
	n := &nodeDocs{format: e.format, nodeType: "group", doc: e.doc, attrs: e.attrs}
	if e.array {
		n.nodeType = "array"
	}
	return n
}

// memberPath checks a member's relative path, which must name a node
// below the group (not "", "/" or one with empty, "." or ".." parts), and
// returns it cleaned and joined to the group's path.
func (g *Group) memberPath(name string) (rel, full string, err error) {
	rel, err = normalizePath(name)
	if err != nil || rel == "" {
		return "", "", fmt.Errorf("zarr: invalid member name %q", name)
	}
	return rel, joinKey(g.path, rel), nil
}

// OpenArray opens a member array.
func (g *Group) OpenArray(ctx context.Context, name string) (*Array, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	n, err := g.Member(ctx, name)
	if err != nil {
		return nil, err
	}
	a, ok := n.(*Array)
	if !ok {
		return nil, fmt.Errorf("zarr: %q is a group, not an array", name)
	}
	return a, nil
}

// OpenGroup opens a member group.
func (g *Group) OpenGroup(ctx context.Context, name string) (*Group, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	n, err := g.Member(ctx, name)
	if err != nil {
		return nil, err
	}
	sub, ok := n.(*Group)
	if !ok {
		return nil, fmt.Errorf("zarr: %q is an array, not a group", name)
	}
	return sub, nil
}

// MemberNames returns the names of the group's children, sorted. Without
// consolidated metadata the store must be listable; entries without Zarr
// metadata of the group's format (implicit groups, nodes of the other
// format) are skipped, as in zarr-python.
func (g *Group) MemberNames(ctx context.Context) ([]string, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	members, err := g.members(ctx)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, m := range members {
		out = append(out, m.name)
	}
	return out, nil
}

// member is a child of a group and its metadata.
type member struct {
	name string
	docs *nodeDocs
}

// members returns the group's children, as MemberNames lists them, with
// their metadata: from the consolidated metadata, or from the store.
func (g *Group) members(ctx context.Context) ([]member, error) {
	if g.consolidated != nil {
		var out []member
		for k, e := range g.consolidated {
			if !strings.Contains(k, "/") && e.doc != nil {
				out = append(out, member{k, e.nodeDocs()})
			}
		}
		slices.SortFunc(out, func(a, b member) int { return strings.Compare(a.name, b.name) })
		return out, nil
	}
	found, err := storedMembers(ctx, g.store, g.opts.concurrency(), g)
	if err != nil {
		return nil, err
	}
	return found[0], nil
}

// storedMembers returns the children of each of the groups in store. It reads
// their metadata once each, with up to limit store calls at once.
func storedMembers(ctx context.Context, store Store, limit int, groups ...*Group) ([][]member, error) {
	ls, ok := store.(ListableStore)
	if !ok {
		return nil, fmt.Errorf("zarr: listing members needs a listable store or consolidated metadata")
	}
	names := make([][]string, len(groups))
	err := each(ctx, limit, len(groups), func(i int) (err error) {
		prefix := groups[i].path
		if prefix != "" {
			prefix += "/"
		}
		names[i], err = ls.ListDir(ctx, prefix)
		return err
	})
	if err != nil {
		return nil, err
	}
	type child struct {
		of int // the group
		member
	}
	var children []child
	for i := range groups {
		for _, n := range names[i] {
			switch n {
			case "zarr.json", ".zattrs", ".zgroup", ".zarray", ".zmetadata":
				continue
			}
			children = append(children, child{i, member{name: n}})
		}
	}
	// A few children leave calls for reading two documents of each at once.
	perNode := max(limit/max(len(children), 1), 1)
	err = each(ctx, limit, len(children), func(i int) (err error) {
		c := &children[i]
		g := groups[c.of]
		c.docs, err = readNode(ctx, store, joinKey(g.path, c.name), g.format, perNode)
		if errors.Is(err, ErrNotFound) {
			return nil
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	out := make([][]member, len(groups))
	for _, c := range children {
		if c.docs != nil {
			out[c.of] = append(out[c.of], c.member)
		}
	}
	return out, nil
}

// Members opens the group's children.
func (g *Group) Members(ctx context.Context) ([]Node, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	members, err := g.members(ctx)
	if err != nil {
		return nil, err
	}
	return g.openMembers(ctx, members)
}

// openMembers opens the members, which reads the .zmetadata of Zarr v2 groups.
func (g *Group) openMembers(ctx context.Context, members []member) ([]Node, error) {
	out := make([]Node, len(members))
	err := each(ctx, g.opts.concurrency(), len(members), func(i int) error {
		rel, full, err := g.memberPath(members[i].name)
		if err != nil {
			return err
		}
		out[i], err = g.openMember(ctx, rel, full, members[i].docs)
		return err
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// Walk visits every descendant of the group (depth first, sorted by name)
// with its path relative to the group.
func (g *Group) Walk(ctx context.Context, fn func(rel string, n Node) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	var walk func(sub *Group, prefix string) error
	walk = func(sub *Group, prefix string) error {
		nodes, err := sub.Members(ctx)
		if err != nil {
			return err
		}
		for _, n := range nodes {
			if err := ctx.Err(); err != nil {
				return err
			}
			rel := joinKey(prefix, path.Base(n.Path()))
			if err := fn(rel, n); err != nil {
				return err
			}
			if child, ok := n.(*Group); ok {
				if err := walk(child, rel); err != nil {
					return err
				}
			}
		}
		return nil
	}
	return walk(g, "")
}

// ---------------------------------------------------------------------------
// Creating nodes

// GroupSpec describes a new group.
type GroupSpec struct {
	// ZarrFormat is 3 (default) or 2.
	ZarrFormat int
	Attributes map[string]any
}

func groupDocs(format int, attrs any) (map[string][]byte, error) {
	if format == 2 {
		zg, _ := marshalPython(jsonObject{{"zarr_format", 2}}, 2)
		za, err := marshalPython(attrs, 2)
		if err != nil {
			return nil, err
		}
		return map[string][]byte{".zgroup": zg, ".zattrs": za}, nil
	}
	doc, err := marshalPython(groupDocument(attrs, nil, nil), 2)
	if err != nil {
		return nil, err
	}
	return map[string][]byte{"zarr.json": doc}, nil
}

// groupDocument is a Zarr v3 group's zarr.json as zarr-python writes it:
// attributes, zarr_format, consolidated_metadata (if any), node_type, then
// the extra fields.
func groupDocument(attrs, consolidated any, extra jsonObject) jsonObject {
	doc := jsonObject{{"attributes", attrs}, {"zarr_format", 3}}
	if consolidated != nil {
		doc = append(doc, jsonMember{"consolidated_metadata", consolidated})
	}
	doc = append(doc, jsonMember{"node_type", "group"})
	return append(doc, extra...)
}

// groupExtraFields returns the extra fields of a Zarr v3 group document.
// The specification allows only objects with "must_understand": false;
// others are refused, as zarr-python (3.4.1) and arrays here refuse them.
func groupExtraFields(doc jsonObject) (jsonObject, error) {
	var extra jsonObject
	for _, mem := range doc {
		switch mem.Key {
		case "zarr_format", "node_type", "attributes", "consolidated_metadata":
			continue
		}
		if obj, ok := mem.Value.(jsonObject); ok {
			if mu, _ := obj.get("must_understand"); mu == false {
				extra = append(extra, mem)
				continue
			}
		}
		return nil, fmt.Errorf("%w: group metadata field %q", ErrUnsupported, mem.Key)
	}
	return extra, nil
}

// CreateGroup creates a group at path (and any missing parent groups).
func CreateGroup(ctx context.Context, store WritableStore, p string, spec GroupSpec, opts *CreateOptions) (*Group, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p, err := normalizePath(p)
	if err != nil {
		return nil, err
	}
	format, err := specFormat(spec.ZarrFormat)
	if err != nil {
		return nil, err
	}
	// Rendered before anything is deleted, so a group that cannot be
	// stored leaves an existing node intact (as zarr-python 3.4.1 does).
	docs, err := groupDocs(format, attrsJSON(spec.Attributes))
	if err != nil {
		return nil, err
	}
	if err := prepareNode(ctx, store, p, format, opts); err != nil {
		return nil, err
	}
	if err := setDocs(ctx, store, p, docs); err != nil {
		return nil, err
	}
	var o *Options
	if opts != nil {
		o = &opts.Options
	}
	return OpenGroup(ctx, store, p, o)
}

// CreateArray creates an array at path (and any missing parent groups).
func CreateArray(ctx context.Context, store WritableStore, p string, spec ArraySpec, opts *CreateOptions) (*Array, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p, err := normalizePath(p)
	if err != nil {
		return nil, err
	}
	var o *Options
	if opts != nil {
		o = &opts.Options
	}
	m, err := spec.buildWithOptions(o)
	if err != nil {
		return nil, err
	}
	if err := prepareNode(ctx, store, p, m.ZarrFormat, opts); err != nil {
		return nil, err
	}
	if err := writeMetadata(ctx, store, p, m); err != nil {
		return nil, err
	}
	return OpenArray(ctx, store, p, o)
}

// CreateGroup creates a member group.
func (g *Group) CreateGroup(ctx context.Context, name string, spec GroupSpec, opts *CreateOptions) (*Group, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ws, ok := g.store.(WritableStore)
	if !ok {
		return nil, ErrReadOnly
	}
	_, full, err := g.memberPath(name)
	if err != nil {
		return nil, err
	}
	if spec.ZarrFormat == 0 {
		spec.ZarrFormat = g.format
	}
	return CreateGroup(ctx, ws, full, spec, opts)
}

// CreateArray creates a member array.
func (g *Group) CreateArray(ctx context.Context, name string, spec ArraySpec, opts *CreateOptions) (*Array, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ws, ok := g.store.(WritableStore)
	if !ok {
		return nil, ErrReadOnly
	}
	_, full, err := g.memberPath(name)
	if err != nil {
		return nil, err
	}
	if spec.ZarrFormat == 0 {
		spec.ZarrFormat = g.format
	}
	return CreateArray(ctx, ws, full, spec, opts)
}

// SetAttributes replaces the group's attributes.
func (g *Group) SetAttributes(ctx context.Context, attrs map[string]any) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	ws, ok := g.store.(WritableStore)
	if !ok {
		return ErrReadOnly
	}
	raw, values, err := attributesSnapshot(attrs)
	if err != nil {
		return err
	}
	var docs map[string][]byte
	if g.format == 3 {
		cm, _ := g.doc.get("consolidated_metadata")
		if g.inherited {
			if cm, err = consolidatedV3(g.consolidated); err != nil {
				return err
			}
		}
		doc := groupDocument(raw, cm, g.extra)
		b, err := marshalPython(doc, 2)
		if err != nil {
			return err
		}
		docs = map[string][]byte{"zarr.json": b}
		g.doc = doc
	} else {
		if docs, err = groupDocs(2, raw); err != nil {
			return err
		}
		// zarr-python stores a consolidated group's .zmetadata, with the
		// new attributes, too.
		if g.consolidated != nil {
			if docs[".zmetadata"], err = consolidatedV2(raw, g.consolidated); err != nil {
				return err
			}
		}
	}
	if err := setDocs(ctx, ws, g.path, docs); err != nil {
		return err
	}
	g.attrs, g.raw = values, raw
	return nil
}

// SetAttributes replaces the array's attributes (for arrays opened from a
// writable store).
func (a *Array) SetAttributes(ctx context.Context, attrs map[string]any) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	ws, ok := a.store.(WritableStore)
	if !ok {
		return fmt.Errorf("%w: updating attributes needs a writable store", ErrReadOnly)
	}
	m := *a.meta
	m.doc = slices.Clone(a.meta.doc)
	if err := m.setAttributes(attrs); err != nil {
		return err
	}
	if err := writeMetadata(ctx, ws, a.path, &m); err != nil {
		return err
	}
	m.stored = nil // the repair, if any, is stored
	*a.meta = m
	return nil
}

func writeMetadata(ctx context.Context, store WritableStore, p string, m *Metadata) error {
	docs, err := m.documents()
	if err != nil {
		return err
	}
	return setDocs(ctx, store, p, docs)
}

// setDocs stores a node's documents, the one that makes it a node
// (zarr.json, .zarray or .zgroup) last: a creation that fails part way
// leaves no node, and can be retried. It stops at the first document once
// ctx is done, whether or not the store looks at ctx.
func setDocs(ctx context.Context, store WritableStore, p string, docs map[string][]byte) error {
	return putDocs(ctx, p, docs, store.Set)
}

// putDocs is setDocs storing each document with put.
func putDocs(ctx context.Context, p string, docs map[string][]byte, put func(context.Context, string, []byte) error) error {
	names := make([]string, 0, len(docs))
	for n := range docs {
		names = append(names, n)
	}
	rank := func(n string) int {
		if n == "zarr.json" || n == ".zarray" || n == ".zgroup" {
			return 1
		}
		return 0
	}
	slices.SortFunc(names, func(a, b string) int { return cmp.Or(cmp.Compare(rank(a), rank(b)), strings.Compare(a, b)) })
	for _, n := range names {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := put(ctx, joinKey(p, n), docs[n]); err != nil {
			return err
		}
	}
	return nil
}

// prepareNode checks that p is free (or clears it when overwriting) and
// creates missing parent groups, as zarr-python does: with
// SetIfNotExists, so that a parent another caller created since it was
// found missing is kept, attributes and all. Overwriting deletes
// everything under p, whether or not a node is there, as zarr-python
// does (see deleteNode for stores that cannot list). Unlike zarr-python
// (3.4.2), it refuses a p inside an array before deleting anything, so
// the array's chunks survive: a parent is an array if either format's
// documents say so, even where a document of the other format would win
// when opening it.
func prepareNode(ctx context.Context, store WritableStore, p string, format int, opts *CreateOptions) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	var parts []string
	if p != "" {
		parts = strings.Split(p, "/")
	}
	var o *Options
	overwrite := false
	if opts != nil {
		o, overwrite = &opts.Options, opts.Overwrite
	}
	// Look for a node at each parent and, unless it is overwritten, at p.
	nodes := len(parts)
	if !overwrite {
		nodes++
	}
	isGroup := make([]atomic.Bool, len(parts))
	docs := []string{"zarr.json", ".zarray", ".zgroup"}
	err := each(ctx, o.concurrency(), nodes*len(docs), func(i int) error {
		depth, name := i/len(docs), docs[i%len(docs)]
		at := strings.Join(parts[:depth], "/")
		doc, ok, err := store.Get(ctx, joinKey(at, name), ByteRange{})
		if err != nil || !ok {
			return err
		}
		isArray := name == ".zarray"
		if name == "zarr.json" {
			nodeType, err := nodeTypeV3(at, doc)
			if err != nil {
				return err
			}
			isArray = nodeType == "array"
		}
		switch {
		case depth == len(parts):
			return fmt.Errorf("%w: %q", ErrExists, p)
		case isArray:
			return fmt.Errorf("zarr: cannot create %q inside array %q", p, at)
		}
		isGroup[depth].Store(true)
		return nil
	})
	if err != nil {
		return err
	}
	if overwrite {
		if err := deleteNode(ctx, store, p, o.concurrency()); err != nil {
			return err
		}
	}
	for i := range parts {
		if isGroup[i].Load() {
			continue
		}
		parent := strings.Join(parts[:i], "/")
		docs, err := groupDocs(format, jsonObject{})
		if err != nil {
			return err
		}
		err = putDocs(ctx, parent, docs, func(ctx context.Context, key string, value []byte) error {
			return setIfNotExists(ctx, store, key, value)
		})
		if err != nil {
			return err
		}
	}
	return nil
}

// deleteNode removes everything under p: zarr-python's Store.delete_dir,
// unless the store has its own (DirDeleter). A store that cannot list
// shows only a node's metadata, and deleting that alone would leave
// chunks for the next node at p to read, so it refuses p if a node is
// there and otherwise removes just the metadata names. The documents that
// make p a node go first and its chunks last, so that a failure leaves no
// node at p that has lost its attributes or some of its chunks.
func deleteNode(ctx context.Context, store WritableStore, p string, limit int) error {
	if dd, ok := store.(DirDeleter); ok {
		if err := ctx.Err(); err != nil {
			return err
		}
		return dd.DeleteDir(ctx, p)
	}
	if s, ok := store.(interface{ checkOverwrite(key string) error }); ok { // LocalStore, or a store that embeds it
		if err := s.checkOverwrite(p); err != nil {
			return err
		}
	}
	ls, listable := store.(ListableStore)
	if !listable {
		if _, err := readNode(ctx, store, p, 0, limit); err == nil {
			return fmt.Errorf("%w: %q, and the store cannot list the keys below it to delete them", ErrExists, p)
		} else if !errors.Is(err, ErrNotFound) {
			return err
		}
	}
	remove := func(keys []string) error {
		return each(ctx, limit, len(keys), func(i int) error { return store.Delete(ctx, keys[i]) })
	}
	for _, docs := range [][]string{{"zarr.json", ".zarray", ".zgroup"}, {".zattrs", ".zmetadata"}} {
		for i := range docs {
			docs[i] = joinKey(p, docs[i])
		}
		if err := remove(docs); err != nil {
			return err
		}
	}
	if !listable {
		return nil
	}
	prefix := p
	if prefix != "" {
		prefix += "/"
	}
	keys, err := ls.List(ctx, prefix)
	if err != nil {
		return err
	}
	return remove(keys)
}

// ---------------------------------------------------------------------------
// Consolidated metadata

// ConsolidateMetadata gathers the metadata of every node below the group
// at path into the group's metadata, in zarr-python's formats: inline
// "consolidated_metadata" in zarr.json (Zarr v3) or .zmetadata (Zarr v2).
// The nodes are read from the store, not from consolidated metadata stored
// for the group or the groups below it, which may be older. The store must
// be listable, and up to 16 calls to it are in progress at once. Later
// changes are not reflected until it is called again: a group opened with
// consolidated metadata lists only the members it held, none if it held
// none.
func ConsolidateMetadata(ctx context.Context, store WritableStore, p string) (*Group, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p, err := normalizePath(p)
	if err != nil {
		return nil, err
	}
	n, err := readNode(ctx, store, p, 0, defaultConcurrency)
	if err != nil {
		return nil, err
	}
	if n.nodeType != "group" {
		return nil, fmt.Errorf("zarr: %q is not a group", p)
	}
	// Open without consolidated metadata to discover the real members.
	if n.format == 3 {
		o, err := parseOrdered(n.doc)
		if err != nil {
			return nil, err
		}
		doc := o.(jsonObject)
		doc.del("consolidated_metadata")
		n.doc, _ = marshalPython(doc, 2)
	}
	root, err := groupFromDocs(ctx, store, p, n, nil, false)
	if err != nil {
		return nil, err
	}
	root.consolidated, root.rebuild = nil, true
	type entry struct {
		rel  string
		node Node
	}
	var entries []entry
	for level := []*Group{root}; len(level) > 0; { // the groups of one depth at once
		found, err := storedMembers(ctx, store, defaultConcurrency, level...)
		if err != nil {
			return nil, err
		}
		var next []*Group
		for i, g := range level {
			nodes, err := g.openMembers(ctx, found[i])
			if err != nil {
				return nil, err
			}
			for _, n := range nodes {
				entries = append(entries, entry{strings.Trim(strings.TrimPrefix(n.Path(), p), "/"), n})
				if sub, ok := n.(*Group); ok {
					next = append(next, sub)
				}
			}
		}
		level = next
	}
	sort.SliceStable(entries, func(i, j int) bool {
		di, dj := strings.Count(entries[i].rel, "/"), strings.Count(entries[j].rel, "/")
		if di != dj {
			return di < dj
		}
		return strings.ToLower(entries[i].rel) < strings.ToLower(entries[j].rel)
	})
	emptyConsolidated := jsonObject{{"kind", "inline"}, {"must_understand", false}, {"metadata", jsonObject{}}}
	if root.format == 3 {
		meta := jsonObject{}
		for _, e := range entries {
			switch node := e.node.(type) {
			case *Array:
				meta = append(meta, jsonMember{e.rel, consolidatedArrayDoc(node)})
			case *Group:
				meta = append(meta, jsonMember{e.rel, groupDocument(groupAttrs(node), emptyConsolidated, node.extra)})
			}
		}
		doc := groupDocument(groupAttrs(root), jsonObject{{"kind", "inline"}, {"must_understand", false}, {"metadata", meta}}, root.extra)
		b, err := marshalPython(doc, 2)
		if err != nil {
			return nil, err
		}
		if err := setDocs(ctx, store, p, map[string][]byte{"zarr.json": b}); err != nil {
			return nil, err
		}
	} else {
		meta := jsonObject{{".zgroup", jsonObject{{"zarr_format", 2}}}, {".zattrs", groupAttrs(root)}}
		for _, e := range entries {
			switch node := e.node.(type) {
			case *Array:
				meta = append(meta, jsonMember{e.rel + "/.zattrs", arrayAttrs(node)}, jsonMember{e.rel + "/.zarray", consolidatedArrayDoc(node)})
			case *Group:
				meta = append(meta, jsonMember{e.rel + "/.zattrs", groupAttrs(node)},
					jsonMember{e.rel + "/.zgroup", jsonObject{{"zarr_format", 2}, {"consolidated_metadata", jsonObject{{"metadata", jsonObject{}}, {"must_understand", false}, {"kind", "inline"}}}}})
			}
		}
		docs, err := groupDocs(2, groupAttrs(root))
		if err != nil {
			return nil, err
		}
		docs[".zmetadata"], err = marshalPython(jsonObject{{"metadata", meta}, {"zarr_consolidated_format", 1}}, -1)
		if err != nil {
			return nil, err
		}
		if err := setDocs(ctx, store, p, docs); err != nil {
			return nil, err
		}
	}
	return OpenGroup(ctx, store, p, nil)
}

// consolidatedPaths returns the paths of consolidated metadata entries in
// the order ConsolidateMetadata and zarr-python write them: by depth, then
// by name ignoring case.
func consolidatedPaths(c map[string]consolidatedEntry) []string {
	paths := make([]string, 0, len(c))
	for p := range c {
		paths = append(paths, p)
	}
	slices.SortFunc(paths, func(a, b string) int {
		return cmp.Or(cmp.Compare(strings.Count(a, "/"), strings.Count(b, "/")),
			strings.Compare(strings.ToLower(a), strings.ToLower(b)), strings.Compare(a, b))
	})
	return paths
}

// consolidatedV3 is a Zarr v3 group's "consolidated_metadata" listing
// the entries c.
func consolidatedV3(c map[string]consolidatedEntry) (jsonObject, error) {
	meta := jsonObject{}
	for _, p := range consolidatedPaths(c) {
		doc, err := parseOrdered(c[p].doc)
		if err != nil {
			return nil, err
		}
		meta = append(meta, jsonMember{p, doc})
	}
	return jsonObject{{"kind", "inline"}, {"must_understand", false}, {"metadata", meta}}, nil
}

// consolidatedV2 is a Zarr v2 group's .zmetadata with its attributes and
// the entries c.
func consolidatedV2(attrs any, c map[string]consolidatedEntry) ([]byte, error) {
	meta := jsonObject{{".zgroup", jsonObject{{"zarr_format", 2}}}, {".zattrs", attrs}}
	for _, p := range consolidatedPaths(c) {
		e := c[p]
		var za any = jsonObject{}
		if e.attrs != nil {
			var err error
			if za, err = parseOrdered(e.attrs); err != nil {
				return nil, err
			}
		}
		meta = append(meta, jsonMember{p + "/.zattrs", za})
		if e.doc == nil {
			continue // only .zattrs was listed
		}
		doc, err := parseOrdered(e.doc)
		if err != nil {
			return nil, err
		}
		name := p + "/.zgroup"
		if e.array {
			name = p + "/.zarray"
		}
		meta = append(meta, jsonMember{name, doc})
	}
	return marshalPython(jsonObject{{"metadata", meta}, {"zarr_consolidated_format", 1}}, -1)
}

// consolidatedArrayDoc is an array's document in consolidated metadata:
// as stored if reading it needed a repair that moves chunks, so that
// readers of the consolidated metadata repair it again (as zarr-python
// does), else as the array writes it.
func consolidatedArrayDoc(a *Array) jsonObject {
	if a.meta.stored != nil {
		return a.meta.stored
	}
	return a.meta.doc
}

func groupAttrs(g *Group) any {
	if g.raw != nil {
		return g.raw
	}
	return attrsJSON(g.attrs)
}

func arrayAttrs(a *Array) any {
	if a.meta.rawAttrs != nil {
		return a.meta.rawAttrs
	}
	return attrsJSON(a.meta.Attributes)
}
