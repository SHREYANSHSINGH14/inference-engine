package llama

import "fmt"

// KVCache holds the keys and values of one sequence, for every layer.
//
// This is per-request state and deliberately not part of the model: the weights are
// shared and read-only, this is neither. One cache per sequence.
//
// One tensor per layer, shaped [maxT, 2*kvDim], with K in columns [0, kvDim) and V
// in [kvDim, 2*kvDim). Packing them into one tensor halves the number of buffers,
// and every view that comes back out is rank 2, so MatMul takes it directly.
//
// The whole thing is allocated once. Nothing grows during generation, which is why
// SetKV takes the row to write rather than appending.
type KVCache struct {
	layers []*Tensor
	kvDim  int
	maxT   int

	// n is how many tokens' keys and values are present. It is also the absolute
	// position of the next token to arrive, which is what rope and applyCausalMask
	// need. One counter for all layers, because every layer writes the same rows in
	// the same pass -- a per-layer count would be 30 copies of one number and 30
	// ways for it to disagree.
	n int
}

// NewKVCache allocates a cache for a sequence of up to maxT tokens.
//
// maxT is a parameter rather than Config.MaxSeqLen because the full 8192 would be
// 30 layers * 8192 rows * 384 floats * 4 bytes = 377 MB, on top of the 540 MB of
// weights. Callers pick what they actually need.
func NewKVCache(c Config, maxT int) *KVCache {
	kvDim := c.NKVHeads * (c.Dim / c.NHeads)

	layers := make([]*Tensor, c.NLayers)
	for i := range layers {
		layers[i] = NewTensor(maxT, 2*kvDim)
	}

	return &KVCache{layers: layers, kvDim: kvDim, maxT: maxT}
}

// N is how many tokens are cached, and so the absolute position of the next token.
func (c *KVCache) N() int { return c.n }

// Advance records that t more tokens are now in the cache.
//
// Called once per forward pass, not once per layer: all 30 layers write the same
// rows, so a per-layer advance would move n by 30*t.
func (c *KVCache) Advance(t int) {
	if c.n+t > c.maxT {
		panic(fmt.Sprintf("KVCache: %d cached + %d new exceeds maxT %d", c.n, t, c.maxT))
	}
	c.n += t
}

// Reset drops the whole sequence, so the cache can be reused from position 0.
//
// Also the recovery path for a pass that died partway through. Advance runs before
// the layer loop, so if layer 7 panics, n says T more tokens are cached while
// layers 7..29 were never written -- their getters would hand back zero rows as if
// they were real. Reset puts n back to 0 and the inconsistency is gone.
//
// It deliberately does not zero the buffers. Every read goes through GetK/GetV,
// which slice to n, so rows at or past n are unreachable and the next write
// overwrites them. Zeroing 30 layers of maxT rows would be real work to hide data
// nothing can see.
//
// Note this only runs if something recovers the panic -- the kernels panic rather
// than returning errors, so without a recover() the process dies and cache
// consistency is moot. If you want a pass to be recoverable, Forward is the place
// to catch it, and this belongs in that defer.
func (c *KVCache) Reset() {
	c.n = 0
}

// SetKV writes k and v, both [T, kvDim], into the given layer starting at row pos.
//
// pos is explicit rather than taken from n so that every layer in a pass writes the
// same rows, and so the write is a pure function of its arguments -- nothing here
// mutates the counter.
//
// k must already be rotated at its absolute position. A key is rotated once, on the
// way in, and read back untouched forever after; rotating on read would re-rotate
// the whole history by a different angle every step.
func (c *KVCache) SetKV(layer, pos int, k, v *Tensor) {
	if layer < 0 || layer >= len(c.layers) {
		panic(fmt.Sprintf("KVCache: layer %d out of range [0, %d)", layer, len(c.layers)))
	}
	if k.Rank() != 2 || v.Rank() != 2 {
		panic(fmt.Sprintf("KVCache: k and v must be rank 2, got %v and %v", k.Shape, v.Shape))
	}
	if k.Shape[1] != c.kvDim || v.Shape[1] != c.kvDim {
		panic(fmt.Sprintf("KVCache: k and v must be %d wide, got %d and %d", c.kvDim, k.Shape[1], v.Shape[1]))
	}
	if k.Shape[0] != v.Shape[0] {
		panic(fmt.Sprintf("KVCache: k has %d rows but v has %d", k.Shape[0], v.Shape[0]))
	}

	rows := k.Shape[0]
	if pos < 0 || pos+rows > c.maxT {
		panic(fmt.Sprintf("KVCache: writing %d rows at %d exceeds maxT %d", rows, pos, c.maxT))
	}

	dst := c.layers[layer]
	for t := 0; t < rows; t++ {
		for j := 0; j < c.kvDim; j++ {
			dst.Set(k.At(t, j), pos+t, j)
			dst.Set(v.At(t, j), pos+t, c.kvDim+j)
		}
	}
}

// GetK returns the cached keys for a layer as [n, kvDim].
//
// A view, not a copy: strides are (2*kvDim, 1), so the rows are strided because each
// layer's V sits between consecutive K rows. MatMul reads strides, and the per-head
// Slice composes on top of this one.
func (c *KVCache) GetK(layer int) *Tensor {
	return c.view(layer, 0)
}

// GetV returns the cached values for a layer as [n, kvDim].
func (c *KVCache) GetV(layer int) *Tensor {
	return c.view(layer, c.kvDim)
}

func (c *KVCache) view(layer, colStart int) *Tensor {
	if layer < 0 || layer >= len(c.layers) {
		panic(fmt.Sprintf("KVCache: layer %d out of range [0, %d)", layer, len(c.layers)))
	}
	// Rows first so only the live tokens are visible -- the rest of the buffer is
	// still zeros, and zeros score 0, which softmax would give real weight to.
	return c.layers[layer].
		Slice(0, 0, c.n).
		Slice(1, colStart, colStart+c.kvDim)
}
