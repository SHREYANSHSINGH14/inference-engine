package llama

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestFromSlice(t *testing.T) {
	slice := []float32{10, 20, 30, 40, 50, 60}
	shape := []int{2, 3}
	tensor, err := FromSlice(slice, shape...)
	if err != nil {
		t.Fatalf("Failed to create tensor: %v", err)
	}
	if tensor == nil {
		t.Fatalf("Failed to create tensor: nil")
	}
	expectedStrides := []int{3, 1}
	assert.Equal(t, expectedStrides, tensor.Strides, "Strides do not match expected values")
	assert.Equal(t, slice, tensor.Data, "Data does not match expected values")
	assert.Equal(t, shape, tensor.Shape, "Shape does not match expected values")
}

func TestFromSliceShapeLenMismatch(t *testing.T) {
	slice := []float32{10, 20, 30, 40, 50, 60}
	shape := []int{2, 4}
	_, err := FromSlice(slice, shape...)
	assert.Error(t, err, "Expected an error due to shape length mismatch")
}

// 2 heads, 2 rows, 3 columns over one flat slice of 12.
func TestAt3D(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	if err != nil {
		t.Fatalf("Failed to create tensor: %v", err)
	}

	assert.Equal(t, float32(10), x.At(0, 0, 0), "first element of head 0")
	assert.Equal(t, float32(60), x.At(0, 1, 2), "last element of head 0")
	assert.Equal(t, float32(120), x.At(1, 1, 2), "last element of head 1")
}

// Axis 1 has size 2, so index 2 on it is out of range.
func TestAtOutOfRange(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	if err != nil {
		t.Fatalf("Failed to create tensor: %v", err)
	}

	assert.Panics(t, func() { x.At(1, 2, 0) }, "axis 1 has size 2, so index 2 is out of range")
}

// Transpose(1, 2) swaps rows and columns inside each head: (2,2,3) -> (2,3,2).
func TestTransposeShapeAndStrides(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	if err != nil {
		t.Fatalf("Failed to create tensor: %v", err)
	}
	xt := x.Transpose(1, 2)

	assert.Equal(t, []int{2, 3, 2}, xt.Shape, "the two named axes should swap, axis 0 should not move")
	assert.Equal(t, []int{6, 1, 3}, xt.Strides, "strides should swap with their axes")
}

// After swapping axes 1 and 2, the element at (h, r, c) is reached by (h, c, r).
func TestTransposeValueAtIndex(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	if err != nil {
		t.Fatalf("Failed to create tensor: %v", err)
	}
	xt := x.Transpose(1, 2)

	assert.Equal(t, float32(60), xt.At(0, 2, 1), "same element as x.At(0,1,2)")
	assert.Equal(t, float32(120), xt.At(1, 2, 1), "same element as x.At(1,1,2)")
}

// (0,0,2) is a valid index before the transpose and out of range after it, because
// axis 2 goes from size 3 to size 2.
func TestTransposeOutOfRange(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	if err != nil {
		t.Fatalf("Failed to create tensor: %v", err)
	}

	assert.Equal(t, float32(30), x.At(0, 0, 2), "(0,0,2) is valid before the transpose")

	xt := x.Transpose(1, 2)
	assert.Panics(t, func() { xt.At(0, 0, 2) }, "axis 2 is size 2 after the transpose")
}

// contiguousStrides: strides[i] is the product of every dimension to the right of
// i, so the innermost axis is always 1.
func TestContiguousStrides(t *testing.T) {
	cases := []struct {
		shape []int
		want  []int
	}{
		{shape: []int{5}, want: []int{1}},
		{shape: []int{2, 3}, want: []int{3, 1}},
		{shape: []int{2, 2, 3}, want: []int{6, 3, 1}},
		{shape: []int{2, 3, 4, 5}, want: []int{60, 20, 5, 1}},
	}

	for _, c := range cases {
		assert.Equal(t, c.want, contiguousStrides(c.shape), "shape %v", c.shape)
	}
}

func TestSlice(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	assert.NoError(t, err, "Failed to create tensor")

	sliced := x.Slice(0, 1, 2)
	assert.Equal(t, []int{1, 2, 3}, sliced.Shape, "Sliced shape should be [1, 2, 3]")
	assert.Equal(t, 6, sliced.Offset, "Sliced offset should be 6")
	assert.Equal(t, []int{6, 3, 1}, sliced.Strides, "Sliced strides should be [6, 3, 1]")
	assert.Equal(t, float32(70), sliced.At(0, 0, 0), "Sliced element at (0,0,0) should be 70")
	assert.Equal(t, float32(120), sliced.At(0, 1, 2), "Sliced element at (0,1,2) should be 120")
}

func TestIsContiguous(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	assert.True(t, x.IsContiguous(), "a fresh tensor is row-major")

	// Transposed: strides (6,1,3) against row-major (6,2,1) for shape (2,3,2).
	assert.False(t, x.Transpose(1, 2).IsContiguous(), "a transposed view is not row-major")

	// Slicing whole heads keeps row-major strides. Offset is 6, which is not part of
	// the question: the elements are still in index order from there.
	assert.True(t, x.Slice(0, 1, 2).IsContiguous(), "a whole-head slice stays row-major")

	// Slicing columns leaves gaps: strides stay (6,3,1) but shape (2,2,2) wants (4,2,1).
	assert.False(t, x.Slice(2, 1, 3).IsContiguous(), "a column slice leaves gaps")
}

func TestReshape(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	flat, err := x.Reshape(12)
	if !assert.NoError(t, err, "Reshape to (12)") {
		return
	}
	assert.Equal(t, []int{12}, flat.Shape, "new shape")
	assert.Equal(t, []int{1}, flat.Strides, "a 1D tensor has stride 1")
	assert.Equal(t, float32(120), flat.At(11), "last element")
	assert.Same(t, &x.Data[0], &flat.Data[0], "Reshape shares Data, it does not copy")

	grid, err := x.Reshape(3, 4)
	if !assert.NoError(t, err, "Reshape to (3,4)") {
		return
	}
	assert.Equal(t, []int{4, 1}, grid.Strides, "row-major strides for (3,4)")
	assert.Equal(t, float32(120), grid.At(2, 3), "same element, new indices")

	d := []float32{0, 1, 2, 3, 4, 5, 6, 7, 8}
	x, err = FromSlice(d, 1, 9)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}
	matrix, err := x.Reshape(3, 3)
	if !assert.NoError(t, err, "Reshape to (3,3)") {
		return
	}
	assert.Equal(t, []int{3, 1}, matrix.Strides, "row-major strides for (3,3)")
	assert.Equal(t, float32(8), matrix.At(2, 2), "same element, new indices")

	d = []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26}
	x, err = FromSlice(d, 3, 9)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}
	matrix, err = x.Reshape(9, 3)
	if !assert.NoError(t, err, "Reshape to (9,3)") {
		return
	}
	assert.Equal(t, []int{3, 1}, matrix.Strides, "row-major strides for (9,3)")
	assert.Equal(t, float32(8), matrix.At(2, 2))
	assert.Equal(t, float32(17), matrix.At(5, 2))
	assert.Equal(t, float32(26), matrix.At(8, 2), "same element, new indices")
}

// Offset survives a reshape, so reshaping a slice still addresses that slice.
func TestReshapePreservesOffset(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	head1 := x.Slice(0, 1, 2) // shape (1,2,3), offset 6
	flat, err := head1.Reshape(6)
	if !assert.NoError(t, err, "Reshape a whole-head slice") {
		return
	}

	assert.Equal(t, 6, flat.Offset, "offset is carried over")
	assert.Equal(t, float32(70), flat.At(0), "first element of head 1")
	assert.Equal(t, float32(120), flat.At(5), "last element of head 1")
}

func TestReshapeRejectsNonContiguous(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	_, err = x.Transpose(1, 2).Reshape(12)
	assert.Error(t, err, "a transposed view cannot be reshaped without copying")
}

func TestReshapeRejectsElementCountMismatch(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	_, err = x.Reshape(2, 5)
	assert.Error(t, err, "(2,5) is 10 elements, the tensor has 12")
}

func TestValid(t *testing.T) {
	data := []float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}
	x, err := FromSlice(data, 2, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	assert.True(t, x.valid(), "a fresh tensor addresses only its own data")
	assert.True(t, x.Transpose(1, 2).valid(), "a transpose reaches the same elements")
	assert.True(t, x.Slice(0, 1, 2).valid(), "a slice reaches fewer elements")

	// Furthest address is 0 + 1*3 + 2*1 = 5, which is not < len(Data) == 5.
	tooBig := &Tensor{Data: make([]float32, 5), Shape: []int{2, 3}, Strides: []int{3, 1}}
	assert.False(t, tooBig.valid(), "shape reaches past the end of Data")

	negative := &Tensor{Data: data, Shape: []int{2, 3}, Strides: []int{3, 1}, Offset: -1}
	assert.False(t, negative.valid(), "a negative offset is never valid")
}

func TestAdd(t *testing.T) {
	x, err := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	y, err := FromSlice([]float32{10, 20, 30, 40, 50, 60}, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor y") {
		return
	}

	x.Add(y)

	assert.Equal(t, []float32{11, 22, 33, 44, 55, 66}, x.Data, "x holds the sum")
	assert.Equal(t, []float32{10, 20, 30, 40, 50, 60}, y.Data, "y is left alone")
}

// Adding into a view writes through to the memory the view came from, and touches
// nothing outside it.
func TestAddThroughSlice(t *testing.T) {
	x, err := FromSlice([]float32{
		1, 2, 3, 4,
		5, 6, 7, 8,
	}, 2, 4)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	y, err := FromSlice([]float32{10, 20, 30, 40}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor y") {
		return
	}

	middle := x.Slice(1, 1, 3) // columns 1 and 2, Offset 1, Strides (4,1)
	middle.Add(y)

	assert.Equal(t, []float32{
		1, 12, 23, 4,
		5, 36, 47, 8,
	}, x.Data, "only the sliced columns changed")
}

// A transposed right-hand side is read through its own strides, so the elements
// pair up by index rather than by memory position.
func TestAddTransposedOperand(t *testing.T) {
	x, err := FromSlice([]float32{1, 2, 3, 4}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	y, err := FromSlice([]float32{10, 20, 30, 40}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor y") {
		return
	}

	// y.T() is [[10,30],[20,40]], so the sum is [[11,32],[23,44]].
	x.Add(y.T())

	assert.Equal(t, []float32{11, 32, 23, 44}, x.Data, "paired by index, not by address")
}

func TestAddRejectsShapeMismatch(t *testing.T) {
	x, err := FromSlice([]float32{1, 2, 3, 4}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	bigger, err := FromSlice([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, 3)
	if !assert.NoError(t, err, "Failed to create tensor bigger") {
		return
	}

	assert.Panics(t, func() { x.Add(bigger) }, "a larger operand would silently add a sub-block")
}

func TestMul(t *testing.T) {
	x, err := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	y, err := FromSlice([]float32{10, 20, 30, 40, 50, 60}, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor y") {
		return
	}

	x.Mul(y)

	assert.Equal(t, []float32{10, 40, 90, 160, 250, 360}, x.Data, "x holds the elementwise product")
	assert.Equal(t, []float32{10, 20, 30, 40, 50, 60}, y.Data, "y is left alone")
}

// Multiplying into a view writes through to the memory the view came from, and
// touches nothing outside it.
func TestMulThroughSlice(t *testing.T) {
	x, err := FromSlice([]float32{
		1, 2, 3, 4,
		5, 6, 7, 8,
	}, 2, 4)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	y, err := FromSlice([]float32{10, 20, 30, 40}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor y") {
		return
	}

	middle := x.Slice(1, 1, 3) // columns 1 and 2, Offset 1, Strides (4,1)
	middle.Mul(y)

	assert.Equal(t, []float32{
		1, 20, 60, 4,
		5, 180, 280, 8,
	}, x.Data, "only the sliced columns changed")
}

// A transposed right-hand side is read through its own strides, so elements pair up
// by index rather than by memory position.
func TestMulTransposedOperand(t *testing.T) {
	x, err := FromSlice([]float32{1, 2, 3, 4}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	y, err := FromSlice([]float32{10, 20, 30, 40}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor y") {
		return
	}

	// y.T() is [[10,30],[20,40]], so the product is [[10,60],[60,160]].
	x.Mul(y.T())

	assert.Equal(t, []float32{10, 60, 60, 160}, x.Data, "paired by index, not by address")
}

func TestMulRejectsShapeMismatch(t *testing.T) {
	x, err := FromSlice([]float32{1, 2, 3, 4}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	bigger, err := FromSlice([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9}, 3, 3)
	if !assert.NoError(t, err, "Failed to create tensor bigger") {
		return
	}

	assert.PanicsWithValue(t, "Mul: shape [2 2] and shape [3 3]", func() { x.Mul(bigger) },
		"a larger operand would silently multiply by a sub-block")
}

func TestScenario(t *testing.T) {
	qs := []float32{1, 0, 0, 1, 1, 0, 1, 1}
	ks := []float32{1, 0, 0, 1, 1, 1, 1, -1}
	vs := []float32{10, 0, 0, 10, 4, 0, 0, 4}

	q, err := FromSlice(qs, 4, 1, 2)
	assert.NoError(t, err)
	k, err := FromSlice(ks, 2, 2, 2)
	assert.NoError(t, err)
	v, err := FromSlice(vs, 2, 2, 2)
	assert.NoError(t, err)

	fmt.Println("================")
	fmt.Println(q)
	fmt.Println(k)
	fmt.Println(v)
	fmt.Println("================")

	q, err = q.Reshape(2, 2, 1, 2)
	assert.NoError(t, err)
	k, err = k.Reshape(2, 1, 2, 2)
	assert.NoError(t, err)
	v, err = v.Reshape(2, 1, 2, 2)
	assert.NoError(t, err)

	fmt.Println("================")
	fmt.Println(q)
	fmt.Println(k)
	fmt.Println(v)
	fmt.Println("================")
}
