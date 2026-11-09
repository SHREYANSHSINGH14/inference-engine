package llama

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// A toy config with 2 KV heads of headDim 2, so kvDim is 4 and the head-major layout
// is actually distinguishable from a token-major one. With a single KV head the two
// would coincide and the tests could not tell them apart.
func toyCacheConfig() Config {
	return Config{Dim: 4, NHeads: 2, NKVHeads: 2, NLayers: 3}
}

// One token's projection row: [kvDim] = head 0 is cols 0..2, head 1 is cols 2..4.
func toyKV(t *testing.T, kRow, vRow []float32) (*Tensor, *Tensor) {
	t.Helper()
	k, err := FromSlice(kRow, len(kRow)/4, 4)
	if !assert.NoError(t, err, "k") {
		t.FailNow()
	}
	v, err := FromSlice(vRow, len(vRow)/4, 4)
	if !assert.NoError(t, err, "v") {
		t.FailNow()
	}
	return k, v
}

func TestNewKVCache(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	assert.Equal(t, 3, len(c.k), "one K tensor per layer")
	assert.Equal(t, 3, len(c.v), "one V tensor per layer")
	assert.Equal(t, 2, c.nKV, "NKVHeads")
	assert.Equal(t, 2, c.headDim, "Dim / NHeads")
	assert.Equal(t, []int{2, 5, 2}, c.k[0].Shape, "[nKV, maxT, headDim]")
	assert.Equal(t, []int{2, 5, 2}, c.v[0].Shape, "[nKV, maxT, headDim]")
	assert.Equal(t, 0, c.N(), "nothing cached yet")
}

// The projection row is token-major; the cache is head-major. Head 0's half of the
// row and head 1's half land in different blocks.
func TestKVCacheSetAndGet(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)
	k, v := toyKV(t, []float32{10, 11, 12, 13}, []float32{20, 21, 22, 23})

	c.Advance(1)
	c.SetKV(1, 0, k, v)

	gotK, gotV := c.GetK(1), c.GetV(1)

	assert.Equal(t, []int{2, 1, 2}, gotK.Shape, "[nKV, n, headDim]")
	assert.Equal(t, float32(10), gotK.At(0, 0, 0), "head 0, token 0, dim 0")
	assert.Equal(t, float32(11), gotK.At(0, 0, 1), "head 0, token 0, dim 1")
	assert.Equal(t, float32(12), gotK.At(1, 0, 0), "head 1 gets the second half of the row")
	assert.Equal(t, float32(13), gotK.At(1, 0, 1), "head 1, token 0, dim 1")
	assert.Equal(t, float32(22), gotV.At(1, 0, 0), "V scattered the same way")
}

// Pins the raw layout. With maxT 3, each head's block is 3 tokens * 2 dims = 6
// floats, and token 0 of each head sits at the start of its block.
func TestKVCacheHeadMajorLayout(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 3)
	k, v := toyKV(t, []float32{10, 11, 12, 13}, []float32{20, 21, 22, 23})

	c.SetKV(0, 0, k, v)

	assert.Equal(t, []float32{
		10, 11, 0, 0, 0, 0, // head 0: tokens 0, 1, 2
		12, 13, 0, 0, 0, 0, // head 1: tokens 0, 1, 2
	}, c.k[0].Data, "each head's keys are one contiguous block")
	assert.Equal(t, []float32{
		20, 21, 0, 0, 0, 0,
		22, 23, 0, 0, 0, 0,
	}, c.v[0].Data, "V is its own tensor, not interleaved with K")
}

// GetK is laid out exactly as attention wants it: element (g, t, d) is head g's
// slice of token t's projection row. This is the property that removes the need
// for any reshape.
func TestKVCacheGetKMatchesProjectionByHead(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)
	k, v := toyKV(t,
		[]float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
		[]float32{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
	) // 3 tokens

	c.Advance(3)
	c.SetKV(0, 0, k, v)
	got := c.GetK(0)

	for g := 0; g < 2; g++ {
		for tok := 0; tok < 3; tok++ {
			for d := 0; d < 2; d++ {
				assert.Equal(t, k.At(tok, g*2+d), got.At(g, tok, d), "head %d token %d dim %d", g, tok, d)
			}
		}
	}
}

// Writing at pos leaves earlier positions alone, which is what makes decode work:
// each step adds one token without disturbing the history.
func TestKVCacheWritesAtPos(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	k0, v0 := toyKV(t, []float32{1, 2, 3, 4}, []float32{0, 0, 0, 0})
	c.SetKV(0, 0, k0, v0)

	k1, v1 := toyKV(t, []float32{5, 6, 7, 8}, []float32{0, 0, 0, 0})
	c.SetKV(0, 1, k1, v1)

	c.Advance(2)
	got := c.GetK(0)

	assert.Equal(t, []int{2, 2, 2}, got.Shape, "two live tokens")
	assert.Equal(t, float32(1), got.At(0, 0, 0), "token 0 survived the second write")
	assert.Equal(t, float32(5), got.At(0, 1, 0), "token 1, head 0")
	assert.Equal(t, float32(7), got.At(1, 1, 0), "token 1, head 1")
}

// Only the first n positions are visible; the unwritten tail is zeros, and a zero
// score gets real weight under softmax.
func TestKVCacheHidesUnwrittenPositions(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)
	k, v := toyKV(t, []float32{1, 2, 3, 4}, []float32{0, 0, 0, 0})

	c.Advance(1)
	c.SetKV(0, 0, k, v)

	assert.Equal(t, []int{2, 1, 2}, c.GetK(0).Shape, "1 of 5 positions live, not 5")
}

// The getters are views. Slicing the token axis -- an inner axis -- keeps the gap
// between head blocks, so the row pitch stays maxT*headDim.
func TestKVCacheGettersAreViews(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)
	c.Advance(2)

	gotK := c.GetK(0)
	gotV := c.GetV(0)

	assert.Equal(t, []int{10, 2, 1}, gotK.Strides, "head stride is maxT*headDim, not n*headDim")
	assert.Equal(t, 0, gotK.Offset, "starts at head 0, token 0")
	assert.Same(t, &c.k[0].Data[0], &gotK.Data[0], "shares the cache's K buffer")
	assert.Same(t, &c.v[0].Data[0], &gotV.Data[0], "shares the cache's V buffer")
	assert.NotSame(t, &gotK.Data[0], &gotV.Data[0], "K and V are separate buffers")
}

// Layers are independent: writing one must not touch another.
func TestKVCacheLayersAreIndependent(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)
	k, v := toyKV(t, []float32{1, 2, 3, 4}, []float32{5, 6, 7, 8})

	c.Advance(1)
	c.SetKV(1, 0, k, v)

	assert.Equal(t, float32(1), c.GetK(1).At(0, 0, 0), "layer 1 was written")
	assert.Equal(t, float32(0), c.GetK(0).At(0, 0, 0), "layer 0 untouched")
	assert.Equal(t, float32(0), c.GetK(2).At(0, 0, 0), "layer 2 untouched")
}

// n is shared by every layer, so it advances once per pass and not once per layer.
func TestKVCacheAdvanceIsPerPassNotPerLayer(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	pos := c.N()
	for l := 0; l < 3; l++ {
		k, v := toyKV(t, []float32{1, 2, 3, 4}, []float32{5, 6, 7, 8})
		c.SetKV(l, pos, k, v)
	}
	c.Advance(1)

	assert.Equal(t, 1, c.N(), "three layers written, one token cached")
}

func TestKVCacheRejectsOverflow(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 2)
	k, v := toyKV(t, []float32{1, 2, 3, 4}, []float32{5, 6, 7, 8})

	assert.Panics(t, func() { c.SetKV(0, 2, k, v) }, "position 2 is past maxT 2")

	c.Advance(2)
	assert.Panics(t, func() { c.Advance(1) }, "advancing past maxT")
}

func TestKVCacheRejectsWrongWidth(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	narrow, _ := FromSlice([]float32{1, 2}, 1, 2) // kvDim is 4
	v, _ := FromSlice([]float32{1, 2, 3, 4}, 1, 4)

	assert.Panics(t, func() { c.SetKV(0, 0, narrow, v) }, "k is the wrong width")
}

func TestKVCacheRejectsBadLayer(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	assert.Panics(t, func() { c.GetK(3) }, "only layers 0..2 exist")
}

func TestKVCacheReset(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)
	k, v := toyKV(t, []float32{1, 2, 3, 4}, []float32{5, 6, 7, 8})

	c.Advance(1)
	c.SetKV(0, 0, k, v)
	assert.Equal(t, 1, c.N(), "one token cached")

	c.Reset()

	assert.Equal(t, 0, c.N(), "sequence dropped")
	assert.Equal(t, []int{2, 0, 2}, c.GetK(0).Shape, "no live positions to read")
}

// The scenario Reset exists for: Advance ran, then a layer died partway through the
// loop, so n claims a token that most layers never got.
func TestKVCacheResetAfterPartialPass(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	pos := c.N()
	c.Advance(1)

	k, v := toyKV(t, []float32{1, 2, 3, 4}, []float32{5, 6, 7, 8})
	c.SetKV(0, pos, k, v) // layer 0 written, then "layer 1 panics"

	assert.Equal(t, []int{2, 1, 2}, c.GetK(2).Shape, "layer 2 exposes an unwritten position")
	assert.Equal(t, float32(0), c.GetK(2).At(0, 0, 0), "which is zeros")

	c.Reset()
	assert.Equal(t, []int{2, 0, 2}, c.GetK(2).Shape, "nothing exposed any more")
}

// Reset only moves n; it does not scrub the buffers, because nothing can read past n.
func TestKVCacheResetLeavesBuffersAlone(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)
	k, v := toyKV(t, []float32{1, 2, 3, 4}, []float32{5, 6, 7, 8})

	c.SetKV(0, 0, k, v)
	c.Reset()

	assert.Equal(t, float32(1), c.k[0].Data[0], "the bytes are still there")
	assert.Equal(t, []int{2, 0, 2}, c.GetK(0).Shape, "but unreachable through the getter")
}

// After a Reset the cache is usable again from position 0, overwriting the old data.
func TestKVCacheReusableAfterReset(t *testing.T) {
	c := NewKVCache(toyCacheConfig(), 5)

	old, oldV := toyKV(t, []float32{1, 2, 3, 4}, []float32{5, 6, 7, 8})
	c.Advance(1)
	c.SetKV(0, 0, old, oldV)
	c.Reset()

	fresh, freshV := toyKV(t, []float32{9, 9, 9, 9}, []float32{8, 8, 8, 8})
	c.Advance(1)
	c.SetKV(0, 0, fresh, freshV)

	assert.Equal(t, float32(9), c.GetK(0).At(0, 0, 0), "the new sequence overwrote the old")
}
