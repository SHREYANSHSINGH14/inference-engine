package llama

import (
	"fmt"
	"math"
	"sync"
)

// MatMul multiplies two rank-2 tensors, read through their strides, into a new tensor.
// Details: docs/llama/compute.md#matmul
func MatMul(a, b *Tensor) *Tensor {
	if len(a.Shape) != 2 || len(b.Shape) != 2 {
		panic(fmt.Sprintf("MatMul: want two rank-2 tensors, got rank %d and rank %d", len(a.Shape), len(b.Shape)))
	}
	if a.Shape[1] != b.Shape[0] {
		panic(fmt.Sprintf("MatMul: incompatible dimensions %v and %v", a.Shape, b.Shape))
	}
	if !a.valid() {
		panic(fmt.Sprintf("MatMul: left operand is out of bounds (shape %v, strides %v, offset %d, len(data) %d)", a.Shape, a.Strides, a.Offset, len(a.Data)))
	}
	if !b.valid() {
		panic(fmt.Sprintf("MatMul: right operand is out of bounds (shape %v, strides %v, offset %d, len(data) %d)", b.Shape, b.Strides, b.Offset, len(b.Data)))
	}

	out := NewTensor(a.Shape[0], b.Shape[1])
	matmulInto(out, a, b)
	return out
}

// BatchedMatMul: [..., M, K] @ [..., K, N] -> [..., M, N], size-1 batch axes broadcast.
// Details: docs/llama/compute.md#batchedmatmul
func BatchedMatMul(a, b *Tensor) *Tensor {
	rank := len(a.Shape)
	if rank < 2 || len(b.Shape) != rank {
		panic(fmt.Sprintf("BatchedMatMul: want two tensors of equal rank >= 2, got shapes %v and %v", a.Shape, b.Shape))
	}

	m, k := a.Shape[rank-2], a.Shape[rank-1]
	k2, n := b.Shape[rank-2], b.Shape[rank-1]
	if k != k2 {
		panic(fmt.Sprintf("BatchedMatMul: inner dimensions differ, %v and %v", a.Shape, b.Shape))
	}

	// resolve batch axes, broadcasting a size-1 axis against the other side
	outShape := make([]int, rank)
	for d := 0; d < rank-2; d++ {
		sa, sb := a.Shape[d], b.Shape[d]
		switch {
		case sa == sb:
			outShape[d] = sa
		case sa == 1:
			outShape[d] = sb
		case sb == 1:
			outShape[d] = sa
		default:
			panic(fmt.Sprintf("BatchedMatMul: batch axis %d incompatible, %v and %v", d, a.Shape, b.Shape))
		}
	}
	outShape[rank-2] = m
	outShape[rank-1] = n

	out := NewTensor(outShape...)
	var wg sync.WaitGroup
	batchRecurse(a, b, out, 0, a.Offset, b.Offset, 0, &wg)
	wg.Wait()
	return out
}

// batchRecurse walks the batch axes, then hands 2-D views to matmulInto.
// Details: docs/llama/compute.md#batchrecurse
func batchRecurse(a, b, out *Tensor, dim, aBase, bBase, oBase int, wg *sync.WaitGroup) {
	rank := len(out.Shape)

	// base case: no batch axes left, one 2-D matmul
	if dim == rank-2 {
		aView := &Tensor{Data: a.Data, Offset: aBase, Shape: a.Shape[rank-2:], Strides: a.Strides[rank-2:]}
		bView := &Tensor{Data: b.Data, Offset: bBase, Shape: b.Shape[rank-2:], Strides: b.Strides[rank-2:]}
		oView := &Tensor{Data: out.Data, Offset: oBase, Shape: out.Shape[rank-2:], Strides: out.Strides[rank-2:]}
		matmulInto(oView, aView, bView)
		return
	}

	for i := 0; i < out.Shape[dim]; i++ {
		// broadcast: a size-1 axis stays at index 0
		wg.Add(1)
		go func() {
			defer wg.Done()
			aIdx, bIdx := i, i
			if a.Shape[dim] == 1 {
				aIdx = 0
			}
			if b.Shape[dim] == 1 {
				bIdx = 0
			}

			aChild := aBase + aIdx*a.Strides[dim]
			bChild := bBase + bIdx*b.Strides[dim]
			oChild := oBase + i*out.Strides[dim]

			batchRecurse(a, b, out, dim+1, aChild, bChild, oChild, wg)
		}()
	}
}

// matmulInto computes a [M, K] @ b [K, N] into dst [M, N], all three strided.
// Details: docs/llama/compute.md#matmulinto
func matmulInto(dst, a, b *Tensor) {
	rows, inner, cols := a.Shape[0], a.Shape[1], b.Shape[1]

	var wg sync.WaitGroup
	for i := 0; i < rows; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()

			// row bases hoisted out of the k loop
			aRow := a.Offset + i*a.Strides[0]
			dRow := dst.Offset + i*dst.Strides[0]

			for j := 0; j < cols; j++ {
				bCol := b.Offset + j*b.Strides[1]

				var sum float32
				for k := 0; k < inner; k++ {
					sum += a.Data[aRow+k*a.Strides[1]] * b.Data[bCol+k*b.Strides[0]]
				}

				dst.Data[dRow+j*dst.Strides[1]] = sum
			}
		}(i)
	}
	wg.Wait()
}

// rmsNormRow normalizes one row: out = x / rms(x) * w. All three have the same length.
func rmsNormRow(out, x, w []float32, eps float32) {
	if len(x) != len(w) || len(out) != len(x) {
		panic(fmt.Sprintf("rmsNormRow: len mismatch x=%d w=%d out=%d", len(x), len(w), len(out)))
	}
	var sum float32
	for _, v := range x {
		sum += v * v
	}
	scale := float32(1.0 / math.Sqrt(float64(sum/float32(len(x)))+float64(eps)))
	for i, v := range x {
		out[i] = v * scale * w[i]
	}
}

// rmsNorm applies rmsNormRow to each row of a contiguous x [seq, dim].
// Details: docs/llama/compute.md#rmsnorm
func rmsNorm(x, w *Tensor, eps float32) *Tensor {
	if x.Rank() != 2 {
		panic(fmt.Sprintf("rmsNorm: x must be rank 2 [seq, dim], got shape %v", x.Shape))
	}
	if !x.IsContiguous() {
		panic(fmt.Sprintf("rmsNorm: x is not contiguous (shape %v, strides %v)", x.Shape, x.Strides))
	}
	if !w.IsContiguous() {
		panic(fmt.Sprintf("rmsNorm: w is not contiguous (shape %v, strides %v)", w.Shape, w.Strides))
	}

	seq, dim := x.Shape[0], x.Shape[1]

	// raw slices start at Offset: contiguous does not mean it begins at Data[0]
	wRow := w.Data[w.Offset : w.Offset+dim]

	out := NewTensor(seq, dim)
	for r := 0; r < seq; r++ {
		base := x.Offset + r*dim
		rmsNormRow(out.Data[r*dim:(r+1)*dim], x.Data[base:base+dim], wRow, eps)
	}
	return out
}

// rope rotates element pairs of x [seq, dim] in place; row r is at position pos+r.
// Details: docs/llama/compute.md#rope
func rope(x *Tensor, headDim int, theta float32, pos, rotaryDim int, interleaved bool) {
	if x.Rank() != 2 {
		panic(fmt.Sprintf("rope: x must be rank 2 [seq, dim], got shape %v", x.Shape))
	}
	seq, dim := x.Shape[0], x.Shape[1]
	half := rotaryDim / 2

	for r := 0; r < seq; r++ {
		p := pos + r // absolute position of this row

		for base := 0; base < dim; base += headDim {
			for j := 0; j < half; j++ {
				// j == 0 fastest rotation, j == half-1 slowest; same ladder in every head
				freq := 1.0 / math.Pow(float64(theta), float64(2*j)/float64(rotaryDim))
				angle := float64(p) * freq
				cos := float32(math.Cos(angle))
				sin := float32(math.Sin(angle))

				var lo, hi int
				if interleaved {
					lo, hi = base+2*j, base+2*j+1
				} else {
					lo, hi = base+j, base+j+half
				}

				a, b := x.At(r, lo), x.At(r, hi)
				x.Set(a*cos-b*sin, r, lo)
				x.Set(a*sin+b*cos, r, hi)
			}
		}
	}
}

// applyCausalMask sets scores [seq, kvLen] to -Inf right of each row's position, in place.
// Details: docs/llama/compute.md#applycausalmask
func applyCausalMask(scores *Tensor, pos int) {
	if scores.Rank() != 2 {
		panic(fmt.Sprintf("applyCausalMask: scores must be rank 2 [seq, kvLen], got shape %v", scores.Shape))
	}
	seq, kvLen := scores.Shape[0], scores.Shape[1]
	negInf := float32(math.Inf(-1))

	for r := 0; r < seq; r++ {
		// start one past this row's own position
		for c := pos + r + 1; c < kvLen; c++ {
			scores.Set(negInf, r, c)
		}
	}
}

// silu applies x / (1 + e^-x) elementwise to t [seq, dim], returning a new tensor.
// Details: docs/llama/compute.md#silu
func silu(t *Tensor) *Tensor {
	if t.Rank() != 2 {
		panic(fmt.Sprintf("silu: t must be rank 2 [seq, dim], got shape %v", t.Shape))
	}
	seq, dim := t.Shape[0], t.Shape[1]
	out := NewTensor(seq, dim)

	for r := 0; r < seq; r++ {
		for c := 0; c < dim; c++ {
			x := float64(t.At(r, c))
			out.Set(float32(x/(1+math.Exp(-x))), r, c)
		}
	}

	return out
}

// softmax normalizes each ROW of z [seq, size] into a distribution, into a new tensor.
// Details: docs/llama/compute.md#softmax
func softmax(z *Tensor) *Tensor {
	if z.Rank() != 2 {
		panic(fmt.Sprintf("softmax: z must be rank 2 [seq, size], got shape %v", z.Shape))
	}
	seq, size := z.Shape[0], z.Shape[1]
	if size == 0 {
		return nil
	}

	out := NewTensor(seq, size)

	for r := 0; r < seq; r++ {
		// row max, seeded with the first element
		m := float64(z.At(r, 0))
		for i := 1; i < size; i++ {
			if v := float64(z.At(r, i)); v > m {
				m = v
			}
		}

		var sum float64
		for i := 0; i < size; i++ {
			e := math.Exp(float64(z.At(r, i)) - m)
			out.Set(float32(e), r, i)
			sum += e
		}
		for i := 0; i < size; i++ {
			out.Set(float32(float64(out.At(r, i))/sum), r, i)
		}
	}

	return out
}

// argMax returns the index of the largest value in a single row [1, size].
// Details: docs/llama/compute.md#argmax
func argMax(t *Tensor) int {
	if t.Rank() != 2 || t.Shape[0] != 1 {
		panic(fmt.Sprintf("argMax: t must be a single row [1, size], got shape %v", t.Shape))
	}

	best := 0
	m := t.At(0, 0)
	for i := 1; i < t.Shape[1]; i++ {
		if v := t.At(0, i); v > m {
			m, best = v, i
		}
	}
	return best
}
