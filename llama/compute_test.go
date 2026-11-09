package llama

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestMatMulRejectsRankGreaterThan2(t *testing.T) {
	a, err := FromSlice([]float32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}, 2, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor a") {
		return
	}
	b, err := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 3, 2)
	if !assert.NoError(t, err, "Failed to create tensor b") {
		return
	}

	assert.Panics(t, func() { MatMul(a, b) }, "a is rank 3, MatMul is 2D only")
}

func TestMatMulRejectsDimensionMismatch(t *testing.T) {
	a, err := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor a") {
		return
	}
	b, err := FromSlice([]float32{1, 2, 3, 4}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor b") {
		return
	}

	assert.Panics(t, func() { MatMul(a, b) }, "a has 3 columns, b has 2 rows")
}

// A (2x3) @ B (3x2) = (2x2)
//
//	| 1 2 3 |   |  7  8 |   |  58  64 |
//	| 4 5 6 | @ |  9 10 | = | 139 154 |
//	            | 11 12 |
//
// 1*7 + 2*9 + 3*11 = 58     1*8 + 2*10 + 3*12 = 64
// 4*7 + 5*9 + 6*11 = 139    4*8 + 5*10 + 6*12 = 154
func TestMatMul(t *testing.T) {
	a, err := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor a") {
		return
	}
	b, err := FromSlice([]float32{7, 8, 9, 10, 11, 12}, 3, 2)
	if !assert.NoError(t, err, "Failed to create tensor b") {
		return
	}

	got := MatMul(a, b)

	assert.Equal(t, []int{2, 2}, got.Shape, "rows of a by columns of b")
	assert.Equal(t, float32(58), got.At(0, 0), "At(0,0)")
	assert.Equal(t, float32(64), got.At(0, 1), "At(0,1)")
	assert.Equal(t, float32(139), got.At(1, 0), "At(1,0)")
	assert.Equal(t, float32(154), got.At(1, 1), "At(1,1)")
}

// The right operand transposed: the same matrix as TestMatMul, but stored the way a
// checkpoint stores weights -- [out, in] instead of [in, out].
//
//	stored 2x3:  | 7  9 11 |      .T() gives  |  7  8 |
//	             | 8 10 12 |                  |  9 10 |
//	                                          | 11 12 |
//
// Nothing is copied: B.T() has shape (3,2) with strides (1,3), so b.Strides[0] is 1
// rather than 2. The answer must still be the one TestMatMul expects.
func TestMatMulTransposedRightOperand(t *testing.T) {
	a, err := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor a") {
		return
	}
	b, err := FromSlice([]float32{7, 9, 11, 8, 10, 12}, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor b") {
		return
	}

	bt := b.T()
	assert.Equal(t, []int{3, 2}, bt.Shape, "transposed shape")
	assert.Equal(t, []int{1, 3}, bt.Strides, "transposed strides, not row-major for (3,2)")

	got := MatMul(a, bt)

	assert.Equal(t, []int{2, 2}, got.Shape, "rows of a by columns of b")
	assert.Equal(t, float32(58), got.At(0, 0), "At(0,0)")
	assert.Equal(t, float32(64), got.At(0, 1), "At(0,1)")
	assert.Equal(t, float32(139), got.At(1, 0), "At(1,0)")
	assert.Equal(t, float32(154), got.At(1, 1), "At(1,1)")
}

// The left operand transposed, so a.Strides[1] is 3 rather than 1.
//
//	| 1 4 |   | 1 2 |   | 13 18 |
//	| 2 5 | @ | 3 4 | = | 17 24 |
//	| 3 6 |             | 21 30 |
//
// 1*1 + 4*3 = 13    2*1 + 5*3 = 17    3*1 + 6*3 = 21
// 1*2 + 4*4 = 18    2*2 + 5*4 = 24    3*2 + 6*4 = 30
func TestMatMulTransposedLeftOperand(t *testing.T) {
	a, err := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor a") {
		return
	}
	b, err := FromSlice([]float32{1, 2, 3, 4}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor b") {
		return
	}

	at := a.T()
	assert.Equal(t, []int{1, 3}, at.Strides, "left operand walks columns with stride 3")

	got := MatMul(at, b)

	assert.Equal(t, []int{3, 2}, got.Shape, "columns of a by columns of b")
	assert.Equal(t, float32(13), got.At(0, 0), "At(0,0)")
	assert.Equal(t, float32(18), got.At(0, 1), "At(0,1)")
	assert.Equal(t, float32(17), got.At(1, 0), "At(1,0)")
	assert.Equal(t, float32(24), got.At(1, 1), "At(1,1)")
	assert.Equal(t, float32(21), got.At(2, 0), "At(2,0)")
	assert.Equal(t, float32(30), got.At(2, 1), "At(2,1)")
}

// Both operands are views with a non-zero Offset: one attention head's slab of a
// bigger matrix, never copied out.
//
// 0..7 as (2,4) is two positions of two heads with head_dim 2:
//
//	row 0: | 0 1 | 2 3 |      head 1 is the right half:  | 2 3 |
//	row 1: | 4 5 | 6 7 |                                 | 6 7 |
//
// Slicing columns 2..4 gives Offset 2 and keeps the original row pitch of 4.
// Q_h1 @ Q_h1^T is symmetric, which is a free extra check on the arithmetic.
func TestMatMulPerHeadView(t *testing.T) {
	x, err := FromSlice([]float32{0, 1, 2, 3, 4, 5, 6, 7}, 2, 4)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	head1 := x.Slice(1, 2, 4)
	assert.Equal(t, 2, head1.Offset, "the head starts two elements in")
	assert.Equal(t, []int{2, 2}, head1.Shape, "two positions, head_dim 2")
	assert.Equal(t, []int{4, 1}, head1.Strides, "row pitch stays 4, not 2")

	got := MatMul(head1, head1.T())

	// [[2,3],[6,7]] @ [[2,6],[3,7]]
	// 2*2+3*3 = 13   2*6+3*7 = 33
	// 6*2+7*3 = 33   6*6+7*7 = 85
	assert.Equal(t, []int{2, 2}, got.Shape, "positions by positions")
	assert.Equal(t, float32(13), got.At(0, 0), "At(0,0)")
	assert.Equal(t, float32(33), got.At(0, 1), "At(0,1)")
	assert.Equal(t, float32(33), got.At(1, 0), "At(1,0) mirrors At(0,1)")
	assert.Equal(t, float32(85), got.At(1, 1), "At(1,1)")
}

// headDim 4, rotaryDim 4, theta 10000 makes both frequencies exact:
//
//	j=0 -> exponent 2*0/4 = 0    -> freq = 1/10000^0   = 1
//	j=1 -> exponent 2*1/4 = 0.5  -> freq = 1/10000^0.5 = 0.01
//
// At pos 1 that is 1 radian for the first pair and 0.01 for the second, so
// cos(1) = 0.5403023 and sin(1) = 0.84147096.
const (
	ropeCos1 = float32(0.5403023)
	ropeSin1 = float32(0.84147096)
)

// rotaryDim 2 inside headDim 4: half is 1, so only j=0 runs and only elements 0
// and 1 rotate. Elements 2 and 3 must come out exactly as they went in.
func TestRopePartialRotary(t *testing.T) {
	vec, err := FromSlice([]float32{1, 0, 9, 9}, 1, 4)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	rope(vec, 4, 10000, 1, 2, false)

	assert.InDelta(t, ropeCos1, vec.At(0, 0), 1e-6, "element 0 rotates")
	assert.InDelta(t, ropeSin1, vec.At(0, 1), 1e-6, "element 1 is element 0's partner")
	assert.Equal(t, float32(9), vec.At(0, 2), "element 2 is past rotaryDim, untouched")
	assert.Equal(t, float32(9), vec.At(0, 3), "element 3 is past rotaryDim, untouched")
}

// The same input under both conventions. rotate_half pairs j with j+half, so j=0
// pairs element 0 with element 2. Interleaved pairs 2j with 2j+1, so j=0 pairs
// element 0 with element 1. sin(1) therefore lands in a different slot.
func TestRopeInterleavedVsRotateHalf(t *testing.T) {
	half, err := FromSlice([]float32{1, 0, 0, 0}, 1, 4)
	if !assert.NoError(t, err, "Failed to create tensor half") {
		return
	}
	inter, err := FromSlice([]float32{1, 0, 0, 0}, 1, 4)
	if !assert.NoError(t, err, "Failed to create tensor inter") {
		return
	}

	rope(half, 4, 10000, 1, 4, false)
	rope(inter, 4, 10000, 1, 4, true)

	assert.InDelta(t, ropeCos1, half.At(0, 0), 1e-6, "rotate_half: cos in element 0")
	assert.InDelta(t, float32(0), half.At(0, 1), 1e-6, "rotate_half: element 1 untouched by j=0")
	assert.InDelta(t, ropeSin1, half.At(0, 2), 1e-6, "rotate_half: sin in element 2")

	assert.InDelta(t, ropeCos1, inter.At(0, 0), 1e-6, "interleaved: cos in element 0")
	assert.InDelta(t, ropeSin1, inter.At(0, 1), 1e-6, "interleaved: sin in element 1")
	assert.InDelta(t, float32(0), inter.At(0, 2), 1e-6, "interleaved: element 2 untouched by j=0")

	assert.NotEqual(t, half.Data, inter.Data, "the two conventions must not agree")
}

// rope takes a flat vector: every head laid end to end, with vec.Shape[0] as the
// total element count. Here that is 2 heads of headDim 4 in 8 elements.
//
// The frequency a pair receives depends only on where it sits inside its own head,
// so two heads holding the same values must come out identical. base never enters
// the freq calculation -- the ladder restarts at every head boundary.
func TestRopeLadderRestartsPerHead(t *testing.T) {
	vec, err := FromSlice([]float32{
		1, 0, 0, 0,
		1, 0, 0, 0,
	}, 1, 8)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	rope(vec, 4, 10000, 1, 4, false)

	// Head 0: j=0 pairs element 0 with element 2, j=1 pairs 1 with 3 (both zero).
	assert.InDelta(t, ropeCos1, vec.At(0, 0), 1e-6, "head 0 element 0")
	assert.InDelta(t, float32(0), vec.At(0, 1), 1e-6, "head 0 element 1")
	assert.InDelta(t, ropeSin1, vec.At(0, 2), 1e-6, "head 0 element 2")
	assert.InDelta(t, float32(0), vec.At(0, 3), 1e-6, "head 0 element 3")

	// Head 1 is the same arithmetic over elements 4..7.
	assert.Equal(t, vec.At(0, 0), vec.At(0, 4), "head 1 element 0 matches head 0")
	assert.Equal(t, vec.At(0, 1), vec.At(0, 5), "head 1 element 1 matches head 0")
	assert.Equal(t, vec.At(0, 2), vec.At(0, 6), "head 1 element 2 matches head 0")
	assert.Equal(t, vec.At(0, 3), vec.At(0, 7), "head 1 element 3 matches head 0")
}

// silu(x) = x / (1 + e^-x), which is the same as x * sigmoid(x).
//
//	silu(-2) = -2 / (1 + e^2)   = -2 / 8.389056  = -0.23840584
//	silu(-1) = -1 / (1 + e^1)   = -1 / 3.7182818 = -0.26894143
//	silu( 0) =  0 / (1 + 1)     =  0
//	silu( 1) =  1 / (1 + e^-1)  =  1 / 1.3678794 =  0.73105857
//	silu( 2) =  2 / (1 + e^-2)  =  2 / 1.1353353 =  1.7615942
func TestSilu(t *testing.T) {
	in, err := FromSlice([]float32{-2, -1, 0, 1, 2}, 1, 5)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	out := silu(in)

	assert.Equal(t, []int{1, 5}, out.Shape, "shape is preserved")
	assert.InDelta(t, float32(-0.23840584), out.At(0, 0), 1e-6, "silu(-2)")
	assert.InDelta(t, float32(-0.26894143), out.At(0, 1), 1e-6, "silu(-1)")
	assert.Equal(t, float32(0), out.At(0, 2), "silu(0) is exactly 0")
	assert.InDelta(t, float32(0.73105857), out.At(0, 3), 1e-6, "silu(1)")
	assert.InDelta(t, float32(1.7615942), out.At(0, 4), 1e-6, "silu(2)")
}

// softmax([1,2,3]). Subtracting the row max first does not change the
// result, so these are the plain exp ratios:
//
//	e^-2 = 0.13533528   e^-1 = 0.36787944   e^0 = 1
//	sum  = 1.50321472
//	-> 0.09003057, 0.24472847, 0.66524096
func TestSoftmax(t *testing.T) {
	z, err := FromSlice([]float32{1, 2, 3}, 1, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	out := softmax(z)

	assert.Equal(t, []int{1, 3}, out.Shape, "shape is preserved")
	assert.InDelta(t, float32(0.09003057), out.At(0, 0), 1e-6, "softmax[0]")
	assert.InDelta(t, float32(0.24472847), out.At(0, 1), 1e-6, "softmax[1]")
	assert.InDelta(t, float32(0.66524096), out.At(0, 2), 1e-6, "softmax[2]")

	var sum float32
	for _, v := range out.Data {
		sum += v
	}
	assert.InDelta(t, float32(1), sum, 1e-6, "probabilities sum to 1")
}

// Adding a constant to every score leaves the distribution unchanged, which is what
// the max subtraction is for. Without it, e^1000 overflows to +Inf and every element
// comes back NaN -- so this is the test that the stabilization is actually there.
func TestSoftmaxIsShiftInvariant(t *testing.T) {
	small, err := FromSlice([]float32{1, 2, 3}, 1, 3)
	if !assert.NoError(t, err, "Failed to create tensor small") {
		return
	}
	large, err := FromSlice([]float32{1000, 1001, 1002}, 1, 3)
	if !assert.NoError(t, err, "Failed to create tensor large") {
		return
	}

	wantSmall := softmax(small)
	gotLarge := softmax(large)

	assert.InDelta(t, wantSmall.At(0, 0), gotLarge.At(0, 0), 1e-6, "shifted[0]")
	assert.InDelta(t, wantSmall.At(0, 1), gotLarge.At(0, 1), 1e-6, "shifted[1]")
	assert.InDelta(t, wantSmall.At(0, 2), gotLarge.At(0, 2), 1e-6, "shifted[2]")
}

// rmsNormRow on [3,4] with a gain of 1 and eps 0, so the arithmetic is exact:
//
//	sum of squares = 9 + 16    = 25
//	mean           = 25 / 2    = 12.5
//	rms            = sqrt(12.5) = 3.5355339
//	scale          = 1 / rms   = 0.28284271
//	out = [3 * 0.28284271, 4 * 0.28284271] = [0.84852815, 1.1313709]
func TestRmsNormRow(t *testing.T) {
	out := make([]float32, 2)
	rmsNormRow(out, []float32{3, 4}, []float32{1, 1}, 0)

	assert.InDelta(t, float32(0.84852815), out[0], 1e-6, "out[0]")
	assert.InDelta(t, float32(1.1313709), out[1], 1e-6, "out[1]")

	// The whole point: the result has an RMS of 1.
	rms := math.Sqrt((float64(out[0])*float64(out[0]) + float64(out[1])*float64(out[1])) / 2)
	assert.InDelta(t, 1.0, rms, 1e-6, "normalized output has rms 1")
}

func TestRmsNormRowRejectsLenMismatch(t *testing.T) {
	out := make([]float32, 2)
	assert.Panics(t, func() {
		rmsNormRow(out, []float32{3, 4}, []float32{1}, 0)
	}, "the gain vector is shorter than x")
}

// Each row is normalized against its own rms, independently of the others. Row 1 is
// exactly 2x row 0, and rms normalization is scale invariant, so both rows must come
// out identical -- which checks per-row independence and scale invariance at once.
func TestRmsNormNormalizesEachRowIndependently(t *testing.T) {
	x, err := FromSlice([]float32{
		3, 4,
		6, 8,
	}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	w, err := FromSlice([]float32{1, 1}, 2)
	if !assert.NoError(t, err, "Failed to create tensor w") {
		return
	}

	out := rmsNorm(x, w, 0)

	assert.Equal(t, []int{2, 2}, out.Shape, "shape is preserved")
	assert.InDelta(t, float32(0.84852815), out.At(0, 0), 1e-6, "row 0, element 0")
	assert.InDelta(t, float32(1.1313709), out.At(0, 1), 1e-6, "row 0, element 1")
	assert.InDelta(t, out.At(0, 0), out.At(1, 0), 1e-6, "row 1 element 0 matches row 0")
	assert.InDelta(t, out.At(0, 1), out.At(1, 1), 1e-6, "row 1 element 1 matches row 0")
}

// An input whose rms is already 1 is left alone by the rescale, so whatever comes out
// is the gain itself. That isolates w from the normalization.
func TestRmsNormAppliesGain(t *testing.T) {
	x, err := FromSlice([]float32{1, -1, 1, -1}, 1, 4)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	w, err := FromSlice([]float32{1, 2, 3, 4}, 4)
	if !assert.NoError(t, err, "Failed to create tensor w") {
		return
	}

	out := rmsNorm(x, w, 0)

	// sum of squares = 4, mean = 1, rms = 1, scale = 1.
	assert.InDelta(t, float32(1), out.At(0, 0), 1e-6, "1 * 1")
	assert.InDelta(t, float32(-2), out.At(0, 1), 1e-6, "-1 * 2")
	assert.InDelta(t, float32(3), out.At(0, 2), 1e-6, "1 * 3")
	assert.InDelta(t, float32(-4), out.At(0, 3), 1e-6, "-1 * 4")
}

// eps is what stops an all-zero row from dividing by zero. Without it the scale is
// 1/sqrt(0) = +Inf, and 0 * Inf is NaN.
func TestRmsNormEpsPreventsDivideByZero(t *testing.T) {
	zeros, err := FromSlice([]float32{0, 0, 0, 0}, 1, 4)
	if !assert.NoError(t, err, "Failed to create tensor zeros") {
		return
	}
	w, err := FromSlice([]float32{1, 1, 1, 1}, 4)
	if !assert.NoError(t, err, "Failed to create tensor w") {
		return
	}

	withoutEps := rmsNorm(zeros, w, 0)
	assert.True(t, math.IsNaN(float64(withoutEps.At(0, 0))), "eps 0 on a zero row gives NaN")

	withEps := rmsNorm(zeros, w, 1e-5)
	assert.Equal(t, float32(0), withEps.At(0, 0), "eps keeps a zero row at zero")
}

// A whole-row slice is contiguous but has a non-zero Offset. Normalizing it must
// give the same answer as normalizing that row on its own; if Offset were dropped,
// this would normalize the 100s instead.
func TestRmsNormRespectsOffset(t *testing.T) {
	big, err := FromSlice([]float32{
		100, 100,
		3, 4,
	}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor big") {
		return
	}
	w, err := FromSlice([]float32{1, 1}, 2)
	if !assert.NoError(t, err, "Failed to create tensor w") {
		return
	}

	row := big.Slice(0, 1, 2)
	assert.Equal(t, 2, row.Offset, "the slice starts past row 0")
	assert.True(t, row.IsContiguous(), "a whole-row slice is still contiguous")

	out := rmsNorm(row, w, 0)

	assert.InDelta(t, float32(0.84852815), out.At(0, 0), 1e-6, "same as normalizing [3,4]")
	assert.InDelta(t, float32(1.1313709), out.At(0, 1), 1e-6, "same as normalizing [3,4]")
}

func TestRmsNormRejectsNonContiguous(t *testing.T) {
	x, err := FromSlice([]float32{3, 4, 6, 8}, 2, 2)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	w, err := FromSlice([]float32{1, 1}, 2)
	if !assert.NoError(t, err, "Failed to create tensor w") {
		return
	}

	assert.Panics(t, func() {
		rmsNorm(x.T(), w, 0)
	}, "rmsNormRow takes a plain slice, which cannot express a stride")
}

// Reference values from LlamaRMSNorm.forward in reference/modeling_llama_v4.40.1.py:
//
//	hidden_states = hidden_states.to(torch.float32)
//	variance      = hidden_states.pow(2).mean(-1, keepdim=True)
//	hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
//	return self.weight * hidden_states
//
// With x = [-4,-3,-2,-1,0,1,2,3] and eps = 1e-5 (SmolLM2's rms_norm_eps):
//
//	variance = (16+9+4+1+0+1+4+9) / 8 = 5.5
//	scale    = 1 / sqrt(5.5 + 1e-5)   = 0.42640105
//
// Every x and w value here is exactly representable in float32, so the only
// rounding is in the scale itself. Replicating HF's formula with float64 and with
// float32 accumulation gives bit-identical results, so there is no tolerance owed
// to accumulation order -- 1e-6 covers the rsqrt alone.
func TestRmsNormMatchesHuggingFace(t *testing.T) {
	x, err := FromSlice([]float32{-4, -3, -2, -1, 0, 1, 2, 3}, 1, 8)
	if !assert.NoError(t, err, "Failed to create tensor x") {
		return
	}
	w, err := FromSlice([]float32{0.5, 1, 1.5, 2, -0.5, -1, -1.5, -2}, 8)
	if !assert.NoError(t, err, "Failed to create tensor w") {
		return
	}

	out := rmsNorm(x, w, 1e-5)

	want := []float32{
		-0.8528021, -1.2792032, -1.2792032, -0.8528021,
		0, -0.42640105, -1.2792032, -2.5584064,
	}
	for i, v := range want {
		assert.InDelta(t, v, out.At(0, i), 1e-6, "out[%d]", i)
	}
}

// With pos 0 and as many keys as queries, the mask is lower-triangular: row r keeps
// columns 0..r and loses everything after. The diagonal always survives, so no row
// is ever fully masked.
func TestApplyCausalMask(t *testing.T) {
	scores, err := FromSlice([]float32{
		1, 1, 1, 1,
		2, 2, 2, 2,
		3, 3, 3, 3,
		4, 4, 4, 4,
	}, 4, 4)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	applyCausalMask(scores, 0)

	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			got := scores.At(r, c)
			if c <= r {
				assert.Equal(t, float32(r+1), got, "(%d,%d) is at or before the diagonal, must be untouched", r, c)
			} else {
				assert.True(t, math.IsInf(float64(got), -1), "(%d,%d) is in the future, must be -Inf", r, c)
			}
		}
	}
}

// During decode there is one query row and the cache holds only the past, so pos
// lands on the last column and nothing is masked at all.
func TestApplyCausalMaskDecodeMasksNothing(t *testing.T) {
	scores, err := FromSlice([]float32{5, 5, 5}, 1, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	applyCausalMask(scores, 2) // two keys already cached, this is the third position

	assert.Equal(t, []float32{5, 5, 5}, scores.Data, "the cache only holds the past, nothing to mask")
}

// The reason -Inf is the right fill value: exp(-Inf - max) underflows to exactly 0,
// so masked columns carry no weight at all rather than a small residue.
func TestApplyCausalMaskDropsMaskedColumnsFromSoftmax(t *testing.T) {
	scores, err := FromSlice([]float32{
		1, 1, 1, 1,
		2, 2, 2, 2,
	}, 2, 4)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	applyCausalMask(scores, 0)

	row0, err := FromSlice(scores.Data[0:4], 1, 4)
	if !assert.NoError(t, err, "Failed to wrap row 0") {
		return
	}
	assert.Equal(t, []float32{1, 0, 0, 0}, softmax(row0).Data,
		"the first token can only see itself, so all its weight lands on column 0")

	row1, err := FromSlice(scores.Data[4:8], 1, 4)
	if !assert.NoError(t, err, "Failed to wrap row 1") {
		return
	}
	assert.Equal(t, []float32{0.5, 0.5, 0, 0}, softmax(row1).Data,
		"two equal visible scores split the weight evenly, the masked two get none")
}

func TestArgMax(t *testing.T) {
	logits, err := FromSlice([]float32{1, 5, 3}, 1, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	assert.Equal(t, 1, argMax(logits), "5 is the largest, at index 1")
}

// Seeding the running max with the first element rather than zero is what makes an
// all-negative row work. Seeded with 0, this would wrongly report index 0 -- and
// logits are negative across most of the vocabulary.
func TestArgMaxAllNegative(t *testing.T) {
	logits, err := FromSlice([]float32{-5, -1, -3}, 1, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	assert.Equal(t, 1, argMax(logits), "-1 is the largest, at index 1")
}

func TestArgMaxTieTakesLowestIndex(t *testing.T) {
	logits, err := FromSlice([]float32{2, 9, 9, 1}, 1, 4)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	assert.Equal(t, 1, argMax(logits), "strict > keeps the first of equal values")
}

func TestArgMaxRejectsNonRank2(t *testing.T) {
	flat, err := FromSlice([]float32{1, 5, 3}, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	assert.Panics(t, func() { argMax(flat) }, "argMax takes [1, size], not a bare vector")
}

// More than one row is ambiguous -- which row's max? The caller slices the row it
// wants first.
func TestArgMaxRejectsMultipleRows(t *testing.T) {
	logits, err := FromSlice([]float32{1, 9, 2, 7, 3, 4}, 2, 3)
	if !assert.NoError(t, err, "Failed to create tensor") {
		return
	}

	assert.Panics(t, func() { argMax(logits) }, "two rows, no single answer")
}

// --- BatchedMatMul ---------------------------------------------------------------

// Two independent 2-D matmuls, one per batch index.
//
//	batch 0: | 1 2 3 |   |  7  8 |   |  58  64 |
//	         | 4 5 6 | @ |  9 10 | = | 139 154 |
//	                     | 11 12 |
//
//	batch 1: | 1 0 0 |   | 1 2 |   | 1 2 |
//	         | 0 1 0 | @ | 3 4 | = | 3 4 |     (first two rows of B)
//	                     | 5 6 |
func TestBatchedMatMul(t *testing.T) {
	a, err := FromSlice([]float32{
		1, 2, 3, 4, 5, 6,
		1, 0, 0, 0, 1, 0,
	}, 2, 2, 3)
	if !assert.NoError(t, err, "Failed to create a") {
		return
	}
	b, err := FromSlice([]float32{
		7, 8, 9, 10, 11, 12,
		1, 2, 3, 4, 5, 6,
	}, 2, 3, 2)
	if !assert.NoError(t, err, "Failed to create b") {
		return
	}

	got := BatchedMatMul(a, b)

	assert.Equal(t, []int{2, 2, 2}, got.Shape, "[batch, M, N]")
	assert.Equal(t, []float32{58, 64, 139, 154, 1, 2, 3, 4}, got.Data, "each batch multiplied on its own")
}

// A size-1 batch axis on B is reused against every batch of A -- one weight shared
// by several inputs.
func TestBatchedMatMulBroadcastsB(t *testing.T) {
	a, err := FromSlice([]float32{
		1, 2, 3, 4, 5, 6,
		1, 0, 0, 0, 1, 0,
	}, 2, 2, 3)
	if !assert.NoError(t, err, "Failed to create a") {
		return
	}
	b, err := FromSlice([]float32{7, 8, 9, 10, 11, 12}, 1, 3, 2)
	if !assert.NoError(t, err, "Failed to create b") {
		return
	}

	got := BatchedMatMul(a, b)

	// batch 1 picks rows 0 and 1 of the shared B: [7 8], [9 10]
	assert.Equal(t, []int{2, 2, 2}, got.Shape, "batch axis resolves to 2")
	assert.Equal(t, []float32{58, 64, 139, 154, 7, 8, 9, 10}, got.Data, "B reused for both batches")
}

// Broadcasting works from the left operand too.
//
//	A @ B1 = | 1 2 3 |   | 1 2 |   | 22 28 |
//	         | 4 5 6 | @ | 3 4 | = | 49 64 |
//	                     | 5 6 |
func TestBatchedMatMulBroadcastsA(t *testing.T) {
	a, err := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 1, 2, 3)
	if !assert.NoError(t, err, "Failed to create a") {
		return
	}
	b, err := FromSlice([]float32{
		7, 8, 9, 10, 11, 12,
		1, 2, 3, 4, 5, 6,
	}, 2, 3, 2)
	if !assert.NoError(t, err, "Failed to create b") {
		return
	}

	got := BatchedMatMul(a, b)

	assert.Equal(t, []int{2, 2, 2}, got.Shape, "batch axis resolves to 2")
	assert.Equal(t, []float32{58, 64, 139, 154, 22, 28, 49, 64}, got.Data, "A reused for both batches")
}

// Rank 2 has no batch axes, so it must agree with plain MatMul exactly.
func TestBatchedMatMulRank2MatchesMatMul(t *testing.T) {
	a, err := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if !assert.NoError(t, err, "Failed to create a") {
		return
	}
	b, err := FromSlice([]float32{7, 8, 9, 10, 11, 12}, 3, 2)
	if !assert.NoError(t, err, "Failed to create b") {
		return
	}

	assert.Equal(t, MatMul(a, b).Data, BatchedMatMul(a, b).Data, "no batch axes, same answer")
}

// Two batch axes, broadcasting on a different one each side, so the recursion has to
// go two levels deep and pick the right index at each. With 1x1 matrices every
// "matmul" is a single multiply, so out[i][j] = a[i] * b[j].
func TestBatchedMatMulTwoBatchAxes(t *testing.T) {
	a, err := FromSlice([]float32{2, 3}, 2, 1, 1, 1) // varies on axis 0
	if !assert.NoError(t, err, "Failed to create a") {
		return
	}
	b, err := FromSlice([]float32{10, 100}, 1, 2, 1, 1) // varies on axis 1
	if !assert.NoError(t, err, "Failed to create b") {
		return
	}

	got := BatchedMatMul(a, b)

	assert.Equal(t, []int{2, 2, 1, 1}, got.Shape, "both batch axes resolve to 2")
	assert.Equal(t, []float32{20, 200, 30, 300}, got.Data, "an outer product across the two batch axes")
}

// The case BatchedMatMul exists for: grouped-query attention with no copies.
//
// q is [2 tokens, 8] = 4 heads of 2. Group 0 is heads 0 and 1, which share one KV
// band. Viewed as [head, token, dim] that group is strides (2, 8, 1) over q's own
// memory -- a column band can't be a rank-2 view, but it can be a rank-3 one. The KV
// band is broadcast across the head axis with a batch stride of 0, so it is read once
// for both heads rather than copied.
//
// The answer must match running each head on its own through MatMul.
func TestBatchedMatMulGQAView(t *testing.T) {
	qData := []float32{
		1, 2, 3, 4, 5, 6, 7, 8,
		9, 10, 11, 12, 13, 14, 15, 16,
	}
	kData := []float32{1, 0, 0, 1, 1, 1} // [n=3, head_dim=2]

	q, err := FromSlice(qData, 2, 8)
	if !assert.NoError(t, err, "Failed to create q") {
		return
	}
	k, err := FromSlice(kData, 3, 2)
	if !assert.NoError(t, err, "Failed to create k") {
		return
	}

	for g := 0; g < 2; g++ {
		group := &Tensor{Data: qData, Shape: []int{2, 2, 2}, Strides: []int{2, 8, 1}, Offset: g * 4}
		kT := &Tensor{Data: kData, Shape: []int{1, 2, 3}, Strides: []int{0, 1, 2}}

		got := BatchedMatMul(group, kT)
		assert.Equal(t, []int{2, 2, 3}, got.Shape, "[head, token, key]")

		for i := 0; i < 2; i++ {
			h := g*2 + i
			want := MatMul(q.Slice(1, h*2, h*2+2), k.T())
			for r := 0; r < 2; r++ {
				for c := 0; c < 3; c++ {
					assert.Equal(t, want.At(r, c), got.At(i, r, c), "group %d head %d (%d,%d)", g, h, r, c)
				}
			}
		}
	}
}

func TestBatchedMatMulRejectsRankMismatch(t *testing.T) {
	a := NewTensor(2, 2, 3)
	b := NewTensor(3, 2)

	assert.Panics(t, func() { BatchedMatMul(a, b) }, "rank 3 against rank 2")
}

func TestBatchedMatMulRejectsRank1(t *testing.T) {
	a := NewTensor(3)
	b := NewTensor(3)

	assert.Panics(t, func() { BatchedMatMul(a, b) }, "needs at least the two matrix axes")
}

func TestBatchedMatMulRejectsInnerMismatch(t *testing.T) {
	a := NewTensor(2, 2, 3)
	b := NewTensor(2, 4, 2)

	assert.Panics(t, func() { BatchedMatMul(a, b) }, "K is 3 on the left and 4 on the right")
}

// 2 against 3 on a batch axis can't broadcast: neither side is 1.
func TestBatchedMatMulRejectsIncompatibleBatch(t *testing.T) {
	a := NewTensor(2, 2, 3)
	b := NewTensor(3, 3, 2)

	assert.Panics(t, func() { BatchedMatMul(a, b) }, "batch sizes 2 and 3")
}

// --- matmulInto ------------------------------------------------------------------

// The destination can itself be a strided view. Writing into the middle two columns
// of a [2, 4] buffer must fill exactly those and leave the rest untouched -- that is
// how BatchedMatMul lands each batch element in its own slab of the output.
func TestMatmulIntoStridedDestination(t *testing.T) {
	buf := NewTensor(2, 4)
	dst := buf.Slice(1, 1, 3) // [2, 2], Offset 1, Strides (4, 1)

	a, err := FromSlice([]float32{1, 2, 3, 4}, 2, 2)
	if !assert.NoError(t, err, "Failed to create a") {
		return
	}
	identity, err := FromSlice([]float32{1, 0, 0, 1}, 2, 2)
	if !assert.NoError(t, err, "Failed to create identity") {
		return
	}

	matmulInto(dst, a, identity)

	assert.Equal(t, []float32{
		0, 1, 2, 0,
		0, 3, 4, 0,
	}, buf.Data, "only the viewed columns were written")
}
