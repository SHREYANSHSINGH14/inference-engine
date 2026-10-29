package llama

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// A toy config with the same proportions as SmolLM2: head_dim 2, 2 query heads,
// 1 kv head, so kvDim is 2 and a cache row is 4 wide.
func toyCacheConfig() Config {
	return Config{Dim: 4, NHeads: 2, NKVHeads: 1, NLayers: 3}
}

func TestNewKVCache(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	assert.Equal(t, 3, len(c.layers), "one tensor per layer")
	assert.Equal(t, 2, c.kvDim, "NKVHeads * (Dim / NHeads) = 1 * 2")
	assert.Equal(t, []int{5, 4}, c.layers[0].Shape, "[maxT, 2*kvDim]")
	assert.Equal(t, 0, c.N(), "nothing cached yet")
}

func TestKVCacheSetAndGet(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	k, err := FromSlice([]float32{10, 11}, 1, 2)
	if !assert.NoError(t, err, "k") {
		return
	}
	v, err := FromSlice([]float32{20, 21}, 1, 2)
	if !assert.NoError(t, err, "v") {
		return
	}

	c.Advance(1) // advance first, so the getters can see the row being written
	c.SetKV(1, 0, k, v)

	gotK := c.GetK(1)
	gotV := c.GetV(1)

	assert.Equal(t, []int{1, 2}, gotK.Shape, "one live row, kvDim wide")
	assert.Equal(t, float32(10), gotK.At(0, 0), "K column 0")
	assert.Equal(t, float32(11), gotK.At(0, 1), "K column 1")
	assert.Equal(t, float32(20), gotV.At(0, 0), "V column 0")
	assert.Equal(t, float32(21), gotV.At(0, 1), "V column 1")
}

// K occupies the low columns and V the high ones in the same row, so the backing
// data interleaves them per token.
func TestKVCacheRowLayout(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	k, _ := FromSlice([]float32{10, 11}, 1, 2)
	v, _ := FromSlice([]float32{20, 21}, 1, 2)
	c.SetKV(0, 0, k, v)

	assert.Equal(t, []float32{10, 11, 20, 21, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
		c.layers[0].Data, "row 0 is [k0 k1 v0 v1], the rest untouched")
}

// Writing at row pos leaves earlier rows alone, which is what makes decode work:
// each step appends one row without disturbing the history.
func TestKVCacheWritesAtPos(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	first, _ := FromSlice([]float32{1, 2}, 1, 2)
	firstV, _ := FromSlice([]float32{3, 4}, 1, 2)
	c.SetKV(0, 0, first, firstV)

	second, _ := FromSlice([]float32{5, 6}, 1, 2)
	secondV, _ := FromSlice([]float32{7, 8}, 1, 2)
	c.SetKV(0, 1, second, secondV)

	c.Advance(2)
	gotK := c.GetK(0)

	assert.Equal(t, []int{2, 2}, gotK.Shape, "two live rows")
	assert.Equal(t, float32(1), gotK.At(0, 0), "row 0 survived the second write")
	assert.Equal(t, float32(5), gotK.At(1, 0), "row 1 holds the second key")
}

// Prefill writes T rows in one call.
func TestKVCacheSetManyRows(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	k, _ := FromSlice([]float32{1, 2, 3, 4, 5, 6}, 3, 2)
	v, _ := FromSlice([]float32{7, 8, 9, 10, 11, 12}, 3, 2)

	c.Advance(3)
	c.SetKV(2, 0, k, v)

	gotK := c.GetK(2)
	gotV := c.GetV(2)

	assert.Equal(t, []int{3, 2}, gotK.Shape, "three live rows")
	assert.Equal(t, float32(5), gotK.At(2, 0), "last key row")
	assert.Equal(t, float32(12), gotV.At(2, 1), "last value row")
}

// The getters return views, so the unwritten tail of the buffer is never visible.
// Those rows are zeros, and a zero score gets real weight under softmax.
func TestKVCacheHidesUnwrittenRows(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	k, _ := FromSlice([]float32{1, 2}, 1, 2)
	v, _ := FromSlice([]float32{3, 4}, 1, 2)
	c.Advance(1)
	c.SetKV(0, 0, k, v)

	assert.Equal(t, []int{1, 2}, c.GetK(0).Shape, "1 of 5 rows live, not 5")
}

// Strides come from the parent, so K rows are strided -- V sits between them.
func TestKVCacheGettersAreViews(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)
	c.Advance(2)

	gotK := c.GetK(0)
	gotV := c.GetV(0)

	assert.Equal(t, []int{4, 1}, gotK.Strides, "row pitch is 2*kvDim, not kvDim")
	assert.Equal(t, 0, gotK.Offset, "K starts at column 0")
	assert.Equal(t, 2, gotV.Offset, "V starts at column kvDim")
	assert.Same(t, &c.layers[0].Data[0], &gotK.Data[0], "shares the cache's backing array")
}

// Layers are independent: writing one must not touch another.
func TestKVCacheLayersAreIndependent(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	k, _ := FromSlice([]float32{1, 2}, 1, 2)
	v, _ := FromSlice([]float32{3, 4}, 1, 2)
	c.Advance(1)
	c.SetKV(1, 0, k, v)

	assert.Equal(t, float32(1), c.GetK(1).At(0, 0), "layer 1 was written")
	assert.Equal(t, float32(0), c.GetK(0).At(0, 0), "layer 0 untouched")
	assert.Equal(t, float32(0), c.GetK(2).At(0, 0), "layer 2 untouched")
}

// n is shared by every layer, so it advances once per pass and not once per layer.
func TestKVCacheAdvanceIsPerPassNotPerLayer(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	pos := c.N()
	for l := 0; l < 3; l++ {
		k, _ := FromSlice([]float32{1, 2}, 1, 2)
		v, _ := FromSlice([]float32{3, 4}, 1, 2)
		c.SetKV(l, pos, k, v)
	}
	c.Advance(1)

	assert.Equal(t, 1, c.N(), "three layers written, one token cached")
}

func TestKVCacheRejectsOverflow(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 2)

	k, _ := FromSlice([]float32{1, 2}, 1, 2)
	v, _ := FromSlice([]float32{3, 4}, 1, 2)

	assert.Panics(t, func() { c.SetKV(0, 2, k, v) }, "row 2 is past maxT 2")

	c.Advance(2)
	assert.Panics(t, func() { c.Advance(1) }, "advancing past maxT")
}

func TestKVCacheRejectsWrongWidth(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	wide, _ := FromSlice([]float32{1, 2, 3, 4}, 1, 4) // kvDim is 2, not 4
	v, _ := FromSlice([]float32{3, 4}, 1, 2)

	assert.Panics(t, func() { c.SetKV(0, 0, wide, v) }, "k is the wrong width")
}

func TestKVCacheRejectsBadLayer(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	assert.Panics(t, func() { c.GetK(3) }, "only layers 0..2 exist")
}

func TestKVCacheReset(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	k, _ := FromSlice([]float32{1, 2}, 1, 2)
	v, _ := FromSlice([]float32{3, 4}, 1, 2)
	c.Advance(1)
	c.SetKV(0, 0, k, v)
	assert.Equal(t, 1, c.N(), "one token cached")

	c.Reset()

	assert.Equal(t, 0, c.N(), "sequence dropped")
	assert.Equal(t, []int{0, 2}, c.GetK(0).Shape, "no live rows to read")
}

// The scenario Reset exists for: Advance ran, then a layer died partway through the
// loop, so n claims a token that most layers never got.
func TestKVCacheResetAfterPartialPass(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	pos := c.N()
	c.Advance(1)

	k, _ := FromSlice([]float32{1, 2}, 1, 2)
	v, _ := FromSlice([]float32{3, 4}, 1, 2)
	c.SetKV(0, pos, k, v) // layer 0 written, then "layer 1 panics"

	// Inconsistent: n says a token is cached, but layers 1 and 2 hold zeros that
	// GetK would report as a real key.
	assert.Equal(t, 1, c.N(), "n advanced")
	assert.Equal(t, []int{1, 2}, c.GetK(2).Shape, "layer 2 exposes an unwritten row")
	assert.Equal(t, float32(0), c.GetK(2).At(0, 0), "which is zeros")

	c.Reset()
	assert.Equal(t, []int{0, 2}, c.GetK(2).Shape, "nothing exposed any more")
}

// Reset only moves n; it does not scrub the buffers, because nothing can read past n.
func TestKVCacheResetLeavesBuffersAlone(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	k, _ := FromSlice([]float32{1, 2}, 1, 2)
	v, _ := FromSlice([]float32{3, 4}, 1, 2)
	c.SetKV(0, 0, k, v)
	c.Reset()

	assert.Equal(t, float32(1), c.layers[0].Data[0], "the bytes are still there")
	assert.Equal(t, []int{0, 2}, c.GetK(0).Shape, "but unreachable through the getter")
}

// After a Reset the cache is usable again from position 0, overwriting the old rows.
func TestKVCacheReusableAfterReset(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	old, _ := FromSlice([]float32{1, 2}, 1, 2)
	oldV, _ := FromSlice([]float32{3, 4}, 1, 2)
	c.Advance(1)
	c.SetKV(0, 0, old, oldV)
	c.Reset()

	fresh, _ := FromSlice([]float32{9, 9}, 1, 2)
	freshV, _ := FromSlice([]float32{8, 8}, 1, 2)
	c.Advance(1)
	c.SetKV(0, 0, fresh, freshV)

	assert.Equal(t, float32(9), c.GetK(0).At(0, 0), "the new sequence overwrote the old")
}
