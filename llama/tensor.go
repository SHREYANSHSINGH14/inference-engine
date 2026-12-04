package llama

import (
	"fmt"
	"strings"
)

// Tensor is a view over a flat, shared []float32.
//
// The reason to carry Strides and Offset rather than just a shape is that a
// transpose, a column slice, or one attention head's slab of a larger matrix all
// become arithmetic on those two fields. Nothing is copied, and every view reads
// and writes the same backing array:
//
//	address of (i, j, ...) = Offset + i*Strides[0] + j*Strides[1] + ...
//
// Because views share Data, a write through one view is visible through all of
// them. That is the point, but it means a view is not a snapshot.
type Tensor struct {
	Data    []float32
	Shape   []int
	Strides []int // element offsets, not byte offsets, one per dimension
	Offset  int   // index in Data of element (0, 0, ..., 0)
}

// product returns the number of elements a shape describes.
func product(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// contiguousStrides returns row-major strides for shape.
//
// The rule is: strides[i] is the product of every dimension to the RIGHT of i.
// Stepping one along axis i means skipping over a whole block of everything nested
// inside it, and the last axis is the innermost, so its stride is always 1.
//
// For shape (2, 3): strides[0] = 3, because moving to the next row skips 3 elements.
// strides[1] = 1, because the next column is the next element in memory.
func contiguousStrides(shape []int) []int {
	strides := make([]int, len(shape))
	acc := 1
	for i := len(shape) - 1; i >= 0; i-- {
		strides[i] = acc
		acc *= shape[i]
	}
	return strides
}

// NewTensor returns a zeroed, contiguous, row-major tensor of the given shape.
func NewTensor(shape ...int) *Tensor {
	return &Tensor{
		Data:    make([]float32, product(shape)),
		Shape:   append([]int(nil), shape...),
		Strides: contiguousStrides(shape),
	}
}

// FromSlice wraps an existing slice as a contiguous tensor WITHOUT copying it.
// The caller and the tensor then share that memory.
func FromSlice(data []float32, shape ...int) (*Tensor, error) {
	if n := product(shape); len(data) != n {
		return nil, fmt.Errorf("FromSlice: len(data) is %d but shape %v needs %d elements", len(data), shape, n)
	}
	return &Tensor{
		Data:    data,
		Shape:   append([]int(nil), shape...),
		Strides: contiguousStrides(shape),
	}, nil
}

// Rank is the number of dimensions.
func (t *Tensor) Rank() int { return len(t.Shape) }

// address maps an index tuple to a position in Data, and is the single place the
// bounds checks live so At and Set cannot disagree about them.
func (t *Tensor) address(idx []int) int {
	addr := t.Offset
	for i, v := range idx {
		if v < 0 || v >= t.Shape[i] {
			panic(fmt.Sprintf("tensor: index %d out of range on axis %d (size %d) of %v", v, i, t.Shape[i], t.Shape))
		}
		addr += v * t.Strides[i]
	}
	return addr
}

// At reads one element.
func (t *Tensor) At(idx ...int) float32 { return t.Data[t.address(idx)] }

// Set writes one element. It writes through to the shared Data, so every other
// view of that memory sees the change.
func (t *Tensor) Set(v float32, idx ...int) { t.Data[t.address(idx)] = v }

// Add adds other into t elementwise, in place. Shapes must match exactly; there is
// no broadcasting.
//
// In place rather than returning a new tensor because the caller is the residual
// stream: x accumulates each block's output, twice per layer, so 60 times per token
// for SmolLM2. Allocating a fresh buffer for each of those would be 60 throwaway
// allocations per token in the hot loop.
//
// Both sides are read through their own strides, so a view works on either side,
// and writing through a view updates the memory it is a view of.
func (t *Tensor) Add(other *Tensor) {
	// The shapes have to be compared explicitly. Relying on the bounds check inside
	// address() is not enough: if other is merely LARGER than t, every index t walks
	// is valid for other too, and the add would silently use a sub-block of it.
	if len(t.Shape) != len(other.Shape) {
		panic(fmt.Sprintf("Add: rank %d and rank %d", len(t.Shape), len(other.Shape)))
	}
	for i := range t.Shape {
		if t.Shape[i] != other.Shape[i] {
			panic(fmt.Sprintf("Add: shape %v and shape %v", t.Shape, other.Shape))
		}
	}

	idx := make([]int, len(t.Shape))
	for i := product(t.Shape); i > 0; i-- {
		t.Data[t.address(idx)] += other.Data[other.address(idx)]

		// Odometer over the index tuple, rightmost axis moving fastest.
		for axis := len(idx) - 1; axis >= 0; axis-- {
			idx[axis]++
			if idx[axis] < t.Shape[axis] {
				break
			}
			idx[axis] = 0
		}
	}
}

func (t *Tensor) Mul(other *Tensor) {
	// The shapes have to be compared explicitly. Relying on the bounds check inside
	// address() is not enough: if other is merely LARGER than t, every index t walks
	// is valid for other too, and the multiply would silently use a sub-block of it.
	if len(t.Shape) != len(other.Shape) {
		panic(fmt.Sprintf("Mul: rank %d and rank %d", len(t.Shape), len(other.Shape)))
	}
	for i := range t.Shape {
		if t.Shape[i] != other.Shape[i] {
			panic(fmt.Sprintf("Mul: shape %v and shape %v", t.Shape, other.Shape))
		}
	}
	idx := make([]int, len(t.Shape))
	for i := product(t.Shape); i > 0; i-- {
		t.Data[t.address(idx)] *= other.Data[other.address(idx)]

		// Odometer over the index tuple, rightmost axis moving fastest.
		for axis := len(idx) - 1; axis >= 0; axis-- {
			idx[axis]++
			if idx[axis] < t.Shape[axis] {
				break
			}
			idx[axis] = 0
		}
	}
}

// Transpose swaps two axes in O(1) by swapping their entries in Shape and Strides.
// No element moves; the returned tensor is another view of the same Data.
//
// Shape and Strides are copied rather than shared, so swapping axes on the view
// cannot corrupt the original's own metadata.
func (t *Tensor) Transpose(d0, d1 int) *Tensor {
	shape := append([]int(nil), t.Shape...)
	strides := append([]int(nil), t.Strides...)
	shape[d0], shape[d1] = shape[d1], shape[d0]
	strides[d0], strides[d1] = strides[d1], strides[d0]
	return &Tensor{Data: t.Data, Shape: shape, Strides: strides, Offset: t.Offset}
}

// T is Transpose(0, 1) for a 2D tensor.
func (t *Tensor) T() *Tensor {
	return t.Transpose(0, 1)
}

// Slice narrows one axis to [start, end) in O(1), by moving Offset to where that
// axis now begins and shortening that entry in Shape. Strides are untouched: the
// gap between neighbours along every axis is exactly what it was.
func (t *Tensor) Slice(dim, start, end int) *Tensor {
	shape := append([]int(nil), t.Shape...)
	shape[dim] = end - start
	return &Tensor{
		Data:    t.Data,
		Shape:   shape,
		Strides: append([]int(nil), t.Strides...),
		Offset:  t.Offset + start*t.Strides[dim],
	}
}

// IsContiguous reports whether Strides are exactly the row-major strides for
// Shape, i.e. whether walking Data forward from Offset visits the elements in
// index order with no gaps.
//
// Offset is deliberately not part of this: a view starting partway into Data can
// still be laid out contiguously from there.
func (t *Tensor) IsContiguous() bool {
	want := contiguousStrides(t.Shape)
	for i := range want {
		if t.Strides[i] != want[i] {
			return false
		}
	}
	return true
}

// Reshape reinterprets the same elements under a new shape, sharing Data.
//
// It is only valid on a contiguous tensor: for a transposed or strided view, the
// elements are not in index order in memory, so a new shape over the same strides
// would address the wrong values. Rather than silently copying, that case is an
// error, so the cost of a copy is always something the caller asked for.
func (t *Tensor) Reshape(shape ...int) (*Tensor, error) {
	if !t.IsContiguous() {
		return nil, fmt.Errorf("Reshape: tensor is not contiguous (shape %v, strides %v)", t.Shape, t.Strides)
	}
	if product(shape) != product(t.Shape) {
		return nil, fmt.Errorf("Reshape: shape %v has %d elements but %v has %d", shape, product(shape), t.Shape, product(t.Shape))
	}
	return &Tensor{
		Data:    t.Data,
		Shape:   append([]int(nil), shape...),
		Strides: contiguousStrides(shape),
		Offset:  t.Offset,
	}, nil
}

// Concat joins tensors along axis 0 into a NEW contiguous tensor: the rows of
// parts[0], then the rows of parts[1], and so on. Every part must have the same
// shape after axis 0.
//
// Each part must be contiguous (Offset may be anything). Then its elements are one
// unbroken run of Data starting at Offset, already in row order, so joining is just
// copying each run in after the previous one -- no index arithmetic per element.
// That is why blockAttend promises a contiguous result: it is what makes this a
// plain append.
func Concat(parts ...*Tensor) *Tensor {
	rows := 0
	for _, p := range parts {
		rows += p.Shape[0]
	}
	shape := append([]int{rows}, parts[0].Shape[1:]...)
	out := NewTensor(shape...)

	dst := 0
	for _, p := range parts {
		n := product(p.Shape)
		copy(out.Data[dst:dst+n], p.Data[p.Offset:p.Offset+n])
		dst += n
	}
	return out
}

// valid reports whether every element this tensor claims to describe is actually
// inside Data. Assumes non-negative strides, so the furthest reachable address is
// the one with every index at its maximum.
func (t *Tensor) valid() bool {
	if t.Offset < 0 || len(t.Shape) != len(t.Strides) {
		return false
	}
	max := t.Offset
	for i, n := range t.Shape {
		if n <= 0 {
			return false
		}
		max += (n - 1) * t.Strides[i]
	}
	return max < len(t.Data)
}

func (t *Tensor) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "Tensor(shape=%v, strides=%v)\n", t.Shape, t.Strides)

	if len(t.Shape) == 0 { // scalar
		fmt.Fprintf(&b, "%g", t.Data[t.Offset])
		return b.String()
	}

	t.format(&b, 0, t.Offset)
	return b.String()
}

// format prints the sub-tensor that starts at dimension `dim`, whose first
// element sits at Data[off].
func (t *Tensor) format(b *strings.Builder, dim, off int) {
	last := len(t.Shape) - 1
	b.WriteByte('[')

	for i := 0; i < t.Shape[dim]; i++ {
		pos := off + i*t.Strides[dim] // ← the whole stride idea, one dim at a time

		if dim == last {
			if i > 0 {
				b.WriteString(", ")
			}
			fmt.Fprintf(b, "%g", t.Data[pos])
			continue
		}

		if i > 0 {
			b.WriteByte(',')
			b.WriteString(strings.Repeat("\n", last-dim)) // more blank lines between bigger blocks
			b.WriteString(strings.Repeat(" ", dim+1))     // line up under the open brackets
		}
		t.format(b, dim+1, pos)
	}

	b.WriteByte(']')
}
