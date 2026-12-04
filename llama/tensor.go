package llama

import (
	"fmt"
	"strings"
)

// Tensor is a strided view over a flat, shared []float32.
// Details: docs/llama/tensor.md#tensor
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
// Details: docs/llama/tensor.md#contiguousstrides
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

// address maps an index tuple to a position in Data; the one home of bounds checks.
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

// Set writes one element, through to the shared Data.
func (t *Tensor) Set(v float32, idx ...int) { t.Data[t.address(idx)] = v }

// Add adds other into t elementwise, in place. Shapes must match; no broadcasting.
// Details: docs/llama/tensor.md#add
func (t *Tensor) Add(other *Tensor) {
	// explicit shape check: a LARGER other passes every bounds check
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

		// odometer over the index tuple, rightmost axis fastest
		for axis := len(idx) - 1; axis >= 0; axis-- {
			idx[axis]++
			if idx[axis] < t.Shape[axis] {
				break
			}
			idx[axis] = 0
		}
	}
}

// Mul multiplies other into t elementwise, in place. Shapes must match.
// Details: docs/llama/tensor.md#mul
func (t *Tensor) Mul(other *Tensor) {
	// explicit shape check: a LARGER other passes every bounds check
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

		// odometer over the index tuple, rightmost axis fastest
		for axis := len(idx) - 1; axis >= 0; axis-- {
			idx[axis]++
			if idx[axis] < t.Shape[axis] {
				break
			}
			idx[axis] = 0
		}
	}
}

// Transpose swaps two axes in O(1); the result is a view of the same Data.
// Details: docs/llama/tensor.md#transpose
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

// Slice narrows one axis to [start, end) in O(1); the result is a view.
// Details: docs/llama/tensor.md#slice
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

// IsContiguous reports whether Strides are the row-major strides for Shape.
// Details: docs/llama/tensor.md#iscontiguous
func (t *Tensor) IsContiguous() bool {
	want := contiguousStrides(t.Shape)
	for i := range want {
		if t.Strides[i] != want[i] {
			return false
		}
	}
	return true
}

// Reshape reinterprets a contiguous tensor under a new shape, sharing Data.
// Details: docs/llama/tensor.md#reshape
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

// Concat joins contiguous tensors along axis 0 into a NEW contiguous tensor.
// Details: docs/llama/tensor.md#concat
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

// valid reports whether every element the tensor describes lies inside Data.
// Details: docs/llama/tensor.md#valid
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

// String pretty-prints the tensor, nested brackets per axis.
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
