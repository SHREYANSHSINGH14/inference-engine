package llama

import (
	"fmt"
	"math"
	"sync"
)

// MatMul multiplies two rank-2 tensors and returns a new contiguous tensor.
//
// Every read goes through the operands' own strides, which is what lets a caller
// pass a transposed or per-head view directly instead of materialising it. A
// weight matrix stored as [out, in] can be multiplied as [in, out] by handing in
// w.T(), and no bytes move.
//
// Panics on a rank, dimension or bounds problem. By the time a matmul runs, the
// shapes came from a model that was already checked when it loaded, so any of
// these means the layer loop passed the wrong tensor, not that the input was bad.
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

// BatchedMatMul multiplies two tensors of equal rank >= 2 over their last two axes,
// treating every leading axis as a batch: [..., M, K] @ [..., K, N] -> [..., M, N].
//
// Batch axes broadcast: a size-1 batch axis on either side is reused against every
// index on the other side, so [1, M, K] @ [3, K, N] does three matmuls sharing one A.
// That is what lets several query heads share one KV band without copying it.
//
// The result is a new contiguous tensor. The operands are read through their own
// strides at every level, batch axes included, so any view works.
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

	// Resolve the batch axes, broadcasting a size-1 axis against the other side.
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

// batchRecurse walks the batch axes one at a time, carrying each operand's base
// address down. When only the matrix axes remain, it builds 2-D views at those bases
// and hands them to matmulInto.
//
// The bases are passed by value and a fresh child offset is computed every
// iteration, so nothing accumulates across siblings.
func batchRecurse(a, b, out *Tensor, dim, aBase, bBase, oBase int, wg *sync.WaitGroup) {
	rank := len(out.Shape)

	// Base case: no batch axes left, so this is one 2-D matmul.
	if dim == rank-2 {
		aView := &Tensor{Data: a.Data, Offset: aBase, Shape: a.Shape[rank-2:], Strides: a.Strides[rank-2:]}
		bView := &Tensor{Data: b.Data, Offset: bBase, Shape: b.Shape[rank-2:], Strides: b.Strides[rank-2:]}
		oView := &Tensor{Data: out.Data, Offset: oBase, Shape: out.Shape[rank-2:], Strides: out.Strides[rank-2:]}
		matmulInto(oView, aView, bView)
		return
	}

	for i := 0; i < out.Shape[dim]; i++ {
		// Broadcast: a size-1 axis stays at index 0, so its offset does not move.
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

// matmulInto computes a @ b into dst. a is [M, K], b is [K, N], dst is [M, N], and
// all three may have any offset and strides -- including dst, which is what lets
// BatchedMatMul write each batch element straight into its slab of the output.
//
// One goroutine per output row, carried over from the original MatMul.
//
// TODO: one goroutine per output row gives no parallelism at all during decode.
// There a.Shape[0] == 1, so a single goroutine does the entire matmul while the
// other cores idle. Splitting over output columns, or over `inner` with a
// reduction, would fix it. Left as-is deliberately.
func matmulInto(dst, a, b *Tensor) {
	rows, inner, cols := a.Shape[0], a.Shape[1], b.Shape[1]

	var wg sync.WaitGroup
	for i := 0; i < rows; i++ {
		wg.Add(1)
		// i is passed explicitly rather than captured, so the goroutine's row does
		// not depend on Go's loop-variable scoping rules.
		go func(i int) {
			defer wg.Done()

			// Hoisted out of the k loop: for a fixed row i, a's row base address does
			// not change as k advances, and for a fixed column j, b's column base does
			// not either. Computing them inside the innermost loop would redo the same
			// multiply-add `inner` times for no reason.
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

// rmsNorm applies rmsNormRow to each row of x [seq, dim].
//
// Both operands must be contiguous. rmsNormRow takes plain []float32 and walks it
// one element at a time, which can only express a stride of 1; a transposed or
// column-sliced view has gaps that a slice cannot represent, so handing one over
// would normalize the wrong numbers rather than fail. Call Contiguous() first if
// that is what you have.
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

	// Offset still matters even though both are contiguous: IsContiguous only says the
	// strides are row-major, not that the view begins at Data[0]. Slicing whole rows
	// off a bigger tensor leaves it contiguous with a non-zero Offset, so every raw
	// slice has to start from there. Contiguity is what guarantees Strides[0] == dim.
	wRow := w.Data[w.Offset : w.Offset+dim]

	out := NewTensor(seq, dim)
	for r := 0; r < seq; r++ {
		base := x.Offset + r*dim
		rmsNormRow(out.Data[r*dim:(r+1)*dim], x.Data[base:base+dim], wRow, eps)
	}
	return out
}

// rope folds absolute position into a query or key tensor by rotating pairs of
// elements, in place.
//
// x is [seq, dim]: one row per token, every head laid end to end within a row. Each
// row is rotated by its own position, so row r uses position pos+r. pos is where
// this batch of rows starts in the sequence -- 0 when running a prompt from the
// beginning, and the current cache length when decoding one token at a time.
//
// Within a head only the first rotaryDim elements rotate; anything past that is left
// exactly as it was, which is how partial-rotary architectures are expressed. Pass
// rotaryDim == headDim to rotate everything.
//
// interleaved picks which elements are paired, and the two conventions are not
// interchangeable:
//
//   - false: rotate_half, what HuggingFace Llama uses. Pair j with j+rotaryDim/2.
//   - true:  GPT-J style. Pair adjacent elements, 2j with 2j+1.
//
// Config.RopeInterleaved holds the right value for a given model. Choosing wrongly
// produces fluent-looking nonsense rather than an error.
func rope(x *Tensor, headDim int, theta float32, pos, rotaryDim int, interleaved bool) {
	if x.Rank() != 2 {
		panic(fmt.Sprintf("rope: x must be rank 2 [seq, dim], got shape %v", x.Shape))
	}
	seq, dim := x.Shape[0], x.Shape[1]
	half := rotaryDim / 2

	for r := 0; r < seq; r++ {
		// Absolute position of this row in the sequence, which is what the angle is
		// proportional to.
		p := pos + r

		for base := 0; base < dim; base += headDim {
			for j := 0; j < half; j++ {
				// The exponent is 2j/rotaryDim, so j == 0 is the fastest rotation (freq 1,
				// fine positional detail) and j == half-1 the slowest (coarse, long-range).
				// base is not involved: every head walks the same ladder from the top.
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

// applyCausalMask blanks out the scores a token is not allowed to see, in place.
//
// scores is [seq, kvLen]: one row per query token, one column per key available to
// attend to. Row r is the query at absolute position pos+r, so it may only look at
// keys for positions 0..pos+r; everything to the right of that is set to negative
// infinity. exp(-Inf) is 0, so those columns contribute nothing to the softmax and
// drop out of the weighted average entirely.
//
// pos is where this batch of query rows starts, the same meaning it has in rope.
// With pos == 0 and kvLen == seq this is the plain lower-triangular mask used when
// running a prompt from the beginning. During decode there is one row and kvLen is
// the cache length, so pos+r lands on the last column and nothing gets masked --
// the cache only ever holds the past.
//
// Row r always keeps at least column pos+r, its own position, so no row can be
// fully masked. That matters because an all-masked row would make the softmax
// divide zero by zero.
func applyCausalMask(scores *Tensor, pos int) {
	if scores.Rank() != 2 {
		panic(fmt.Sprintf("applyCausalMask: scores must be rank 2 [seq, kvLen], got shape %v", scores.Shape))
	}
	seq, kvLen := scores.Shape[0], scores.Shape[1]
	negInf := float32(math.Inf(-1))

	for r := 0; r < seq; r++ {
		// Start one past this row's own position, so the loop only touches the columns
		// that are actually masked and needs no test inside it.
		for c := pos + r + 1; c < kvLen; c++ {
			scores.Set(negInf, r, c)
		}
	}
}

// silu applies x / (1 + e^-x) elementwise to every element of t [seq, dim],
// returning a new tensor of the same shape.
//
// Purely elementwise, so there is no row structure to respect -- unlike softmax,
// which has to group by row. The nested loop just covers all Shape[0]*Shape[1]
// elements, going through At/Set so a view works as input.
//
// The arithmetic is done in float64 and stored back as float32.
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

// softmax turns each ROW of z into a probability distribution. z is [seq, size] and
// the result is a new tensor of the same shape; every row is normalized against its
// own max and sum, independently of the others.
//
// Row-wise is what attention needs: a [T, n] score matrix where row r holds one
// query's scores against every key, and each of those rows has to sum to 1 alone.
//
// There is deliberately no temperature parameter. Temperature is z/T applied to the
// INPUT, which is a sampling policy, not part of softmax -- and attention is the
// only caller in the engine, where it must always be 1. A parameter every correct
// caller sets to the identity is a footgun, not an API. Whatever samples divides the
// logits first and calls this.
//
// The row max is subtracted before exp() purely for numerical safety. It does not
// change the result mathematically, but it keeps exp() from overflowing on large
// scores and makes masked -Inf entries underflow to exactly 0.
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
		// Seed with the row's first element so m is always a real member of the row,
		// then scan the rest. Starting the loop at 0 would compare it with itself.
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

// argMax returns the index of the largest value in t, which must be a single row
// [1, size]. That is the shape of a logits tensor, so the result is a token ID.
//
// Ties go to the lowest index, matching numpy and torch.
//
// The running max is seeded with the first element rather than with zero, so a row
// of entirely negative values reports its real maximum instead of index 0. Note
// that NaN never compares greater than anything, so a row containing one does not
// report it -- that hides upstream damage rather than surfacing it.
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
