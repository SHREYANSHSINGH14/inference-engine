package llama

import "fmt"

// KVCache holds one sequence's keys and values for every layer, head-major.
// Details: docs/llama/kvcache.md#kvcache
type KVCache struct {
	k       []*Tensor // per layer, [nKV, maxT, headDim]
	v       []*Tensor // per layer, [nKV, maxT, headDim]
	nKV     int
	headDim int
	maxT    int

	// tokens cached = absolute position of the next token; one counter for all layers
	n int
}

// NewKVCache allocates a cache for a sequence of up to maxT tokens.
// Details: docs/llama/kvcache.md#newkvcache
func NewKVCache(c Config, maxT int) *KVCache {
	headDim := c.Dim / c.NHeads

	k := make([]*Tensor, c.NLayers)
	v := make([]*Tensor, c.NLayers)
	for i := range k {
		k[i] = NewTensor(c.NKVHeads, maxT, headDim)
		v[i] = NewTensor(c.NKVHeads, maxT, headDim)
	}

	return &KVCache{k: k, v: v, nKV: c.NKVHeads, headDim: headDim, maxT: maxT}
}

// N is how many tokens are cached, and so the absolute position of the next token.
func (c *KVCache) N() int { return c.n }

// Advance records that t more tokens are in the cache. Once per pass, not per layer.
// Details: docs/llama/kvcache.md#advance
func (c *KVCache) Advance(t int) {
	if c.n+t > c.maxT {
		panic(fmt.Sprintf("KVCache: %d cached + %d new exceeds maxT %d", c.n, t, c.maxT))
	}
	c.n += t
}

// Reset drops the whole sequence, so the cache can be reused from position 0.
// Details: docs/llama/kvcache.md#reset
func (c *KVCache) Reset() {
	c.n = 0
}

// SetKV scatters rotated k and v [T, kvDim] into a layer's head blocks at position pos.
// Details: docs/llama/kvcache.md#setkv
func (c *KVCache) SetKV(layer, pos int, k, v *Tensor) {
	if layer < 0 || layer >= len(c.k) {
		panic(fmt.Sprintf("KVCache: layer %d out of range [0, %d)", layer, len(c.k)))
	}
	if k.Rank() != 2 || v.Rank() != 2 {
		panic(fmt.Sprintf("KVCache: k and v must be rank 2, got %v and %v", k.Shape, v.Shape))
	}
	kvDim := c.nKV * c.headDim
	if k.Shape[1] != kvDim || v.Shape[1] != kvDim {
		panic(fmt.Sprintf("KVCache: k and v must be %d wide, got %d and %d", kvDim, k.Shape[1], v.Shape[1]))
	}
	if k.Shape[0] != v.Shape[0] {
		panic(fmt.Sprintf("KVCache: k has %d rows but v has %d", k.Shape[0], v.Shape[0]))
	}

	rows := k.Shape[0]
	if pos < 0 || pos+rows > c.maxT {
		panic(fmt.Sprintf("KVCache: writing %d tokens at %d exceeds maxT %d", rows, pos, c.maxT))
	}

	kDst, vDst := c.k[layer], c.v[layer]
	for t := 0; t < rows; t++ {
		for g := 0; g < c.nKV; g++ {
			for d := 0; d < c.headDim; d++ {
				col := g*c.headDim + d
				kDst.Set(k.At(t, col), g, pos+t, d)
				vDst.Set(v.At(t, col), g, pos+t, d)
			}
		}
	}
}

// GetK returns the cached keys for a layer as a view, [nKV, n, headDim].
// Details: docs/llama/kvcache.md#getk
func (c *KVCache) GetK(layer int) *Tensor {
	return c.live(c.k, layer)
}

// GetV returns the cached values for a layer as a view, [nKV, n, headDim].
func (c *KVCache) GetV(layer int) *Tensor {
	return c.live(c.v, layer)
}

// live slices a layer's buffer to the first n positions.
// Details: docs/llama/kvcache.md#live
func (c *KVCache) live(store []*Tensor, layer int) *Tensor {
	if layer < 0 || layer >= len(store) {
		panic(fmt.Sprintf("KVCache: layer %d out of range [0, %d)", layer, len(store)))
	}
	return store[layer].Slice(1, 0, c.n)
}
