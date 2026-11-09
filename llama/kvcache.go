package llama

import "fmt"

// KVCache holds the keys and values of one sequence, for every layer.
//
// This is per-request state and deliberately not part of the model: the weights are
// shared and read-only, this is neither. One cache per sequence.
//
// Layout: per layer, K and V are SEPARATE tensors, each head-major:
//
//	K[layer]  [nKV, maxT, headDim]      e.g. [3, maxT, 64]
//	V[layer]  [nKV, maxT, headDim]
//
// The layout is chosen for how the cache is READ, not how it is written. Every
// decode step reads all n cached tokens; each token is written exactly once. So:
//
//   - Head-major means each KV head's keys are already one block. GetK is a single
//     Slice on the token axis and comes back as [nKV, n, headDim] -- the grouped
//     shape attention wants -- with no Reshape and no copy.
//   - K and V separate means neither is interleaved with the other. An earlier
//     version packed them as [maxT, 2*kvDim] rows, which made every K view strided
//     by V and therefore never contiguous, so it could not be reshaped into groups.
//
// The cost lands on the write side: SetKV scatters one token's kvDim values across
// nKV head blocks instead of writing one row. That is one token per step, against n
// tokens read per step.
//
// Everything is allocated once. Nothing grows during generation, which is why SetKV
// takes the position to write rather than appending.
type KVCache struct {
	k       []*Tensor // per layer, [nKV, maxT, headDim]
	v       []*Tensor // per layer, [nKV, maxT, headDim]
	nKV     int
	headDim int
	maxT    int

	// n is how many tokens' keys and values are present. It is also the absolute
	// position of the next token to arrive, which is what rope and applyCausalMask
	// need. One counter for all layers, because every layer writes the same positions
	// in the same pass -- a per-layer count would be 30 copies of one number and 30
	// ways for it to disagree.
	n int
}

// NewKVCache allocates a cache for a sequence of up to maxT tokens.
//
// maxT is a parameter rather than Config.MaxSeqLen because the full 8192 would be
// 30 layers * 2 (K and V) * 3 heads * 8192 * 64 * 4 bytes = 377 MB, on top of the
// 540 MB of weights. Callers pick what they actually need.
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

// Advance records that t more tokens are now in the cache.
//
// Called once per forward pass, not once per layer: all 30 layers write the same
// positions, so a per-layer advance would move n by 30*t.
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
// layers 7..29 were never written -- their getters would hand back zeros as if they
// were real. Reset puts n back to 0 and the inconsistency is gone.
//
// It deliberately does not zero the buffers. Every read goes through GetK/GetV,
// which slice to n, so positions at or past n are unreachable and the next write
// overwrites them.
//
// Note this only runs if something recovers the panic -- the kernels panic rather
// than returning errors, so without a recover() the process dies and cache
// consistency is moot.
func (c *KVCache) Reset() {
	c.n = 0
}

// SetKV writes k and v, both [T, kvDim] as they come out of the projections, into
// the given layer starting at token position pos.
//
// The projection output is token-major -- one row per token, all heads side by side
// -- while the cache is head-major. So each token's row is split into nKV pieces of
// headDim and each piece goes to its own head's block:
//
//	k[t, g*headDim + d]   ->   K[layer][g, pos+t, d]
//
// pos is explicit rather than taken from n so that every layer in a pass writes the
// same positions, and so the write is a pure function of its arguments -- nothing
// here mutates the counter.
//
// k must already be rotated at its absolute position. A key is rotated once, on the
// way in, and read back untouched forever after; rotating on read would re-rotate
// the whole history by a different angle every step.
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

// GetK returns the cached keys for a layer as [nKV, n, headDim].
//
// A view, not a copy: one Slice on the token axis. Strides are (maxT*headDim,
// headDim, 1). It is contiguous only when n == maxT, because slicing an inner axis
// leaves the gap between head blocks in place -- but nothing needs it contiguous:
// the head grouping is already in the layout, and MatMul reads strides.
func (c *KVCache) GetK(layer int) *Tensor {
	return c.live(c.k, layer)
}

// GetV returns the cached values for a layer as [nKV, n, headDim].
func (c *KVCache) GetV(layer int) *Tensor {
	return c.live(c.v, layer)
}

func (c *KVCache) live(store []*Tensor, layer int) *Tensor {
	if layer < 0 || layer >= len(store) {
		panic(fmt.Sprintf("KVCache: layer %d out of range [0, %d)", layer, len(store)))
	}
	// Only the first n positions are live -- the rest of the buffer is still zeros,
	// and zeros score 0, which softmax would give real weight to.
	return store[layer].Slice(1, 0, c.n)
}
