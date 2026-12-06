package llama

import (
	"fmt"
	"math"
	"sync"
)

// Segment is one session's run of consecutive rows in a batched x.
// A session may appear in at most one segment per batch.
// Details: docs/llama/infer.md#segment
type Segment struct {
	Cache *KVCache
	Len   int
}

// segmentRun is a Segment resolved for one pass, fixed before layer 0.
type segmentRun struct {
	cache *KVCache
	off   int // first row in x
	n     int // number of rows
	pos   int // absolute position of row off in this session's sequence
}

// Infer runs all decoder layers and the final norm over a packed x [T, dim].
// Details: docs/llama/infer.md#infer
func (m *LlamaForCausalLM) Infer(segs []Segment, x *Tensor) *Tensor {
	// per segment: read pos once, advance once, both before any layer writes
	runs := make([]segmentRun, len(segs))
	off := 0
	for i, s := range segs {
		runs[i] = segmentRun{cache: s.Cache, off: off, n: s.Len, pos: s.Cache.N()}
		s.Cache.Advance(s.Len)
		off += s.Len
	}

	blockCount := m.Config().NLayers
	for i := 0; i < blockCount; i++ {
		m.Block(runs, x, i)
	}

	// final norm, model.norm.weight                            -> [T, 576]
	modelNormW := m.weight(finalNormKey)

	x = rmsNorm(x, modelNormW, m.Config().NormEps)

	return x
}

// Block runs one decoder layer over x [T, dim], in place: project, attend per session, output.
// Details: docs/llama/infer.md#block
func (m *LlamaForCausalLM) Block(runs []segmentRun, x *Tensor, blockIdx int) *Tensor {
	q, k, v := m.blockProject(x, blockIdx)

	// each segment attends over its own cache, through row views, one goroutine per segment
	parts := make([]*Tensor, len(runs))
	var wg sync.WaitGroup
	for i, r := range runs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			qi := q.Slice(0, r.off, r.off+r.n)
			ki := k.Slice(0, r.off, r.off+r.n)
			vi := v.Slice(0, r.off, r.off+r.n)
			parts[i] = m.blockAttend(r.cache, qi, ki, vi, blockIdx, r.pos)
		}()
	}
	wg.Wait()

	// rejoin in segment order                                  -> [T, 576]
	o := Concat(parts...)

	return m.blockOutput(x, o, blockIdx)
}

// blockProject is part 1: attention pre-norm and q/k/v projections. x is only read.
// Details: docs/llama/infer.md#blockproject
func (m *LlamaForCausalLM) blockProject(x *Tensor, blockIdx int) (q, k, v *Tensor) {
	normW := m.weight(inputLayerNormKey(blockIdx))
	qProjW := m.weight(qProjKey(blockIdx))
	kProjW := m.weight(kProjKey(blockIdx))
	vProjW := m.weight(vProjKey(blockIdx))

	// input_layernorm; a NEW tensor, x stays the residual stream -> a [T, 576]
	a := rmsNorm(x, normW, m.Config().NormEps)

	// q -> [T, 576]    k, v -> [T, 192]
	q = MatMul(a, qProjW.T())
	k = MatMul(a, kProjW.T())
	v = MatMul(a, vProjW.T())
	return q, k, v
}

// blockAttend is part 2, for ONE session's rows: RoPE, KV write, attention -> new [T, 576].
// Details: docs/llama/infer.md#blockattend
func (m *LlamaForCausalLM) blockAttend(cache *KVCache, q, k, v *Tensor, blockIdx, pos int) *Tensor {
	qHeadDim := q.Shape[1] / m.Config().NHeads
	kHeadDim := k.Shape[1] / m.Config().NKVHeads

	// q and k rotated at the SAME positions, in place
	rope(q, qHeadDim, m.Config().RopeTheta, pos, qHeadDim, m.Config().RopeInterleaved)
	rope(k, kHeadDim, m.Config().RopeTheta, pos, kHeadDim, m.Config().RopeInterleaved)

	// store AFTER rope; a key is rotated exactly once
	cache.SetKV(blockIdx, pos, k, v)

	// attend over the whole cache                              -> [NKVHeads, n, head_dim] views
	cachedK := cache.GetK(blockIdx)
	cachedV := cache.GetV(blockIdx)

	//                                                          -> [T, 576]
	return m.attention(q, cachedK, cachedV, pos)
}

// blockOutput is part 3: o_proj + residual, then the feedforward branch + residual.
// Details: docs/llama/infer.md#blockoutput
func (m *LlamaForCausalLM) blockOutput(x, o *Tensor, blockIdx int) *Tensor {
	oProjW := m.weight(oProjKey(blockIdx))
	postNormW := m.weight(postAttentionLayerNormKey(blockIdx))
	gateProjW := m.weight(gateProjKey(blockIdx))
	downProjW := m.weight(downProjKey(blockIdx))
	upProjW := m.weight(upProjKey(blockIdx))

	// o_proj                                                   -> [T, 576]
	out := MatMul(o, oProjW.T())

	// residual
	x.Add(out)

	// --- feedforward branch --------------------------------------------------

	// post_attention_layernorm                                 -> b [T, 576]
	b := rmsNorm(x, postNormW, m.Config().NormEps)

	// gate, up                                                 -> [T, 1536] each
	gate := MatMul(b, gateProjW.T())
	up := MatMul(b, upProjW.T())

	// SwiGLU: silu(gate) * up                                  -> [T, 1536]
	gate = silu(gate)
	gate.Mul(up)

	// down_proj                                                -> [T, 576]
	down := MatMul(gate, downProjW.T())

	// residual
	x.Add(down)
	return x
}

// attention runs grouped-query attention for one session and returns [T, dim].
// Details: docs/llama/infer.md#attention
//
//	q       [T, G, H, 64]    scores [T, G, H, n]    out [T, G, H, 64] -> [T, 576]
//	K^T     [1, G, 64, n]    V      [1, G, n, 64]
func (m *LlamaForCausalLM) attention(q, k, v *Tensor, pos int) *Tensor {
	seq := q.Shape[0]
	cachedSeq := k.Shape[1] // n, cached tokens including this pass

	nHeads := m.Config().NHeads
	headDim := q.Shape[1] / nHeads

	// captured before Reshape, which returns nil on failure
	qIn := q.Shape

	// split 576 into (group, head, dim)                        -> [T, G, H, 64]
	q, err := q.Reshape(seq, m.c.NKVHeads, nHeads/m.c.NKVHeads, headDim)
	if err != nil {
		panic(fmt.Errorf("attention: reshaping q %v into groups: %w", qIn, err))
	}

	// size-1 token axis by hand; cache views are not contiguous -> [1, G, n, 64]
	k.Shape = []int{1, m.c.NKVHeads, cachedSeq, headDim}
	k.Strides = append([]int{k.Strides[0]}, k.Strides...)
	v.Shape = []int{1, m.c.NKVHeads, cachedSeq, headDim}
	v.Strides = append([]int{v.Strides[0]}, v.Strides...)

	//                                                          -> [1, G, 64, n]
	kt := k.Transpose(len(k.Shape)-2, len(k.Shape)-1)

	out := BatchedMatMul(q, kt) // -> [T, G, H, n]

	// scale by 1/sqrt(head_dim)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	for i := range out.Data {
		out.Data[i] *= scale
	}

	// merge (group, head)                                      -> [T, 9, n]
	outShapes := []int{out.Shape[0], out.Shape[1], out.Shape[2], out.Shape[3]}
	out, err = out.Reshape(out.Shape[0], out.Shape[1]*out.Shape[2], out.Shape[3])
	if err != nil {
		panic(fmt.Errorf("attention: stacking score slabs %v: %w", outShapes, err))
	}

	// one goroutine per head, disjoint memory
	var wg sync.WaitGroup
	for i := 0; i < out.Shape[1]; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			outi := out.Slice(1, i, i+1)

			// drop the head axis, keep row pitch 9n                -> [T, n]
			outi.Shape = []int{outi.Shape[0], outi.Shape[2]}
			outi.Strides = []int{outi.Strides[0], outi.Strides[2]}

			applyCausalMask(outi, pos)

			// softmax returns a new tensor; copy back row by row
			probs := softmax(outi)
			n := outi.Shape[1]
			for r := 0; r < outi.Shape[0]; r++ {
				dst := outi.Offset + r*outi.Strides[0]
				copy(outi.Data[dst:dst+n], probs.Data[r*n:(r+1)*n])
			}
		}()
	}
	wg.Wait()

	out, err = out.Reshape(outShapes...) // -> [T, G, H, n]
	if err != nil {
		panic(fmt.Errorf("attention: restoring scores to %v: %w", outShapes, err))
	}

	// weighted average of values                               -> [T, G, H, 64]
	out = BatchedMatMul(out, v)

	// concatenate heads, a free relabel                        -> [T, 576]
	headsShape := out.Shape
	out, err = out.Reshape(seq, headDim*out.Shape[1]*out.Shape[2])
	if err != nil {
		panic(fmt.Errorf("attention: merging heads %v back to [%d, %d]: %w", headsShape, seq, headDim*nHeads, err))
	}
	return out
}
