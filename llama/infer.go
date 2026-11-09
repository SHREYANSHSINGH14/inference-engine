package llama

import (
	"fmt"
	"math"
	"sync"
)

// Infer runs the stack of decoder layers over x [T, dim] and applies the final
// norm, returning [T, dim].
//
// x comes in as the embedding rows for the T token IDs and comes out as the
// hidden state the classifier reads. Every block has the same shape in and out,
// which is what lets them be stacked in a plain loop.
//
// What is not here yet: turning token IDs into x, and turning the result into
// per-token logits. Both sit outside this function.
func (m *LlamaForCausalLM) Infer(x *Tensor) *Tensor {
	// pos is the absolute position of x's first row, read ONCE before anything
	// writes. All 30 layers need the same value, and the three places that care --
	// rope on q, rope on k, and the causal mask -- must agree exactly.
	pos := m.kv.N()

	// Advance once per pass, not once per layer: every layer writes the same rows,
	// so advancing inside Block would move n by 30*T. Doing it before the loop is
	// also what lets GetK/GetV see the rows this pass is about to write.
	m.kv.Advance(x.Shape[0])

	// 30 identical blocks, each one reading the previous one's output
	blockCount := m.Config().NLayers
	for i := 0; i < blockCount; i++ {
		m.Block(x, i, pos)
	}

	// final norm, with model.norm.weight -- one for the whole model rather than
	// per layer                                                -> [T, 576]
	modelNormW := m.weight(finalNormKey)

	x = rmsNorm(x, modelNormW, m.Config().NormEps)

	return x
}

// Block runs one decoder layer over x [T, dim] and returns the result, also
// [T, dim], where T is the number of tokens being processed at once.
//
// Two residual branches in sequence. Each one normalizes a copy of x, does its
// work, and adds the result back into x -- x itself is only ever accumulated into,
// and that running sum is the residual stream.
//
// x is mutated IN PLACE and also returned. That is deliberate: the stream should be
// one buffer that every layer accumulates into, not 30 fresh allocations. Callers
// must not rely on x being unchanged after the call.
//
//	attention branch:    norm -> q/k/v -> RoPE -> per-head attention -> o_proj -> +x
//	feedforward branch:  norm -> gate/up -> SwiGLU -> down_proj -> +x
//
// For SmolLM2 the shapes are dim 576, 9 query heads and 3 kv heads of head_dim 64,
// and an MLP inner width of 1536.
func (m *LlamaForCausalLM) Block(x *Tensor, blockIdx, pos int) *Tensor {
	// --- the nine weights for this layer -------------------------------------
	// Read straight from the mapped file every call, which is correct but means
	// re-reading 4.5 MB per layer per token. Hoisting these into a typed Model at
	// load time is what the design rules are about.
	normW := m.weight(inputLayerNormKey(blockIdx))
	qProjW := m.weight(qProjKey(blockIdx))

	kProjW := m.weight(kProjKey(blockIdx))

	vProjW := m.weight(vProjKey(blockIdx))

	oProjW := m.weight(oProjKey(blockIdx))
	postNormW := m.weight(postAttentionLayerNormKey(blockIdx))
	gateProjW := m.weight(gateProjKey(blockIdx))
	downProjW := m.weight(downProjKey(blockIdx))
	upProjW := m.weight(upProjKey(blockIdx))

	// --- attention branch ----------------------------------------------------

	// attention pre-norm, with input_layernorm.weight          -> a [T, 576]
	//
	// a gets its own name on purpose. rmsNorm returns a NEW tensor, so writing
	// x = rmsNorm(x, ...) would repoint x at the normalized copy and lose the
	// residual stream -- the thing the branch result has to be added back into.
	a := rmsNorm(x, normW, m.Config().NormEps)

	// q/k/v projections. Weights are stored [out, in], so .T() reads them as
	// [in, out] with no copy.
	//   q -> [T, 576] = 9 heads x 64      k, v -> [T, 192] = 3 heads x 64
	q := MatMul(a, qProjW.T())
	k := MatMul(a, kProjW.T())
	v := MatMul(a, vProjW.T())

	// dbg("\nK ", k)
	// dbg("V ", v)

	// head_dim is the same 64 for q and k even though their widths differ: q is
	// NHeads*head_dim wide and k is NKVHeads*head_dim wide. rope walks the rows
	// itself, starting from position 0 for a prompt run from the beginning.
	qHeadDim := q.Shape[1] / m.Config().NHeads
	kHeadDim := k.Shape[1] / m.Config().NKVHeads

	// q and k must be rotated at the SAME position, or the relative-distance
	// property that makes RoPE work is broken.
	rope(q, qHeadDim, m.Config().RopeTheta, pos, qHeadDim, m.Config().RopeInterleaved)
	rope(k, kHeadDim, m.Config().RopeTheta, pos, kHeadDim, m.Config().RopeInterleaved)
	// dbg("\nRopeK ", k)

	// Store k and v AFTER rope, at this token's absolute position. A key is rotated
	// exactly once, on the way in; everything already cached keeps the angle it was
	// written with and is never touched again.
	m.kv.SetKV(blockIdx, pos, k, v)

	// Attend over the whole cache rather than over the k and v just computed. During
	// decode those are a single row while the cache holds every earlier token -- that
	// is the entire point. Both come back as [n, kv_dim] views, nothing copied.
	cachedK := m.kv.GetK(blockIdx)
	cachedV := m.kv.GetV(blockIdx)

	// dbg("\n\nCacheK ", cachedK)
	// dbg("CacheV ", cachedV)
	// per-head scores, scale, mask, softmax, weighted v, and the heads
	// concatenated back together                              -> [T, 576]
	o := m.attention(q, cachedK, cachedV, pos)

	// o_proj over the concatenated heads                       -> [T, 576]
	out := MatMul(o, oProjW.T())

	// residual: the attention branch's result goes back into the stream, which has
	// passed the normalization by untouched
	x.Add(out)

	// --- feedforward branch --------------------------------------------------

	// ffn pre-norm, with post_attention_layernorm.weight       -> b [T, 576]
	b := rmsNorm(x, postNormW, m.Config().NormEps)

	// the two parallel MLP projections                         -> [T, 1536] each
	gate := MatMul(b, gateProjW.T())
	up := MatMul(b, upProjW.T())

	// SwiGLU: silu(gate) elementwise-times up                  -> [T, 1536]
	gate = silu(gate)
	gate.Mul(up)

	// down_proj back to the model width                        -> [T, 576]
	down := MatMul(gate, downProjW.T())

	// residual: the feedforward branch's result goes back into the stream
	x.Add(down)
	return x
}

// attention runs multi-head attention and returns [T, dim].
//
// q is this pass's queries, [T, NHeads*head_dim], already rotated. k and v are the
// KV cache's views, [n, NKVHeads*head_dim], holding every token so far including
// this one. During decode T is 1 while n keeps growing -- that asymmetry is what
// the cache buys.
//
// pos is the absolute position of q's first row, so the mask knows which columns
// each query row is allowed to see.
//
// There is one q/k/v weight matrix per layer, not one per head. A head is a band of
// columns in their output, taken as a Slice -- a view with an Offset, never a copy.
//
// Grouped-query attention means several query heads read the same k and v band:
// qPerKV of them, 3 for SmolLM2, so 9 query heads over 3 kv bands. That is the only
// place GQA appears, as integer division when picking the band.
func (m *LlamaForCausalLM) attention(q, k, v *Tensor, pos int) *Tensor {
	seq := q.Shape[0]
	cachedSeq := k.Shape[1] // n, the number of cached tokens including this one
	// out := NewTensor(seq, q.Shape[1])

	nHeads := m.Config().NHeads
	// head_dim comes from q's width; k and v are narrower but share the same value.
	headDim := q.Shape[1] / nHeads
	// How many query heads share one kv head.
	// qPerKV := m.Config().NHeads / m.Config().NKVHeads

	// A slice, not a map. Nine goroutines writing distinct slice indices is safe --
	// each index is its own memory and nothing shared is touched. Distinct map KEYS
	// are not safe: mapassign mutates the shared bucket metadata and can trigger a
	// grow, so the runtime throws a fatal "concurrent map writes" that recover()
	// cannot catch. Same reasoning MatMul relies on for its output rows.
	// headStore := make([]*Tensor, nHeads)
	// wg := sync.WaitGroup{}
	// for h := 0; h < m.Config().NKVHeads; h++ {
	// 	wg.Add(1)
	// 	go func(h int) {
	// 		defer wg.Done()
	// 		// This head's band of q, and the kv band it shares. All three are views:
	// 		// Offset moves to the band, Strides stay the parent's row pitch -- which for
	// 		// the cache views is 2*kv_dim, since V sits between consecutive K rows.
	// 		qh, err := q.Slice(1, h*qPerKV*headDim, (h+1)*qPerKV*headDim).Reshape(qPerKV*seq, headDim)
	// 		if err != nil {
	// 			panic(err)
	// 		}
	// 		kh := k.Slice(1, h*headDim, (h+1)*headDim)
	// 		vh := v.Slice(1, h*headDim, (h+1)*headDim)

	// 		// qh is [T, head_dim], kh is [n, head_dim]. Transposing kh to [head_dim, n]
	// 		// gives scores of [T, n] -- every query row against every cached key.
	// 		attn := MatMul(qh, kh.T())
	// 		attn, err = attn.Reshape(seq, cachedSeq*qPerKV)

	// 		// Divide by sqrt(head_dim) -- 8 here. A dot product over head_dim terms has
	// 		// a spread of about sqrt(head_dim), so without this softmax saturates.
	// 		//
	// 		// Ranging over Data rather than counting seq*seq: with a cache the score
	// 		// matrix is [T, n], not square, and attn is freshly allocated so its Data is
	// 		// exactly the elements to scale.
	// 		scale := float32(1.0 / math.Sqrt(float64(headDim)))
	// 		for i := range attn.Data {
	// 			attn.Data[i] *= scale
	// 		}

	// 		for i := 0; i < qPerKV; i++ {
	// 			// Blank out the future: query row r sits at absolute position pos+r and may
	// 			// only see cached keys 0..pos+r. During decode that is the whole cache, so
	// 			// nothing gets masked.
	// 			applyCausalMask(attn.Slice(1, i*cachedSeq, (i+1)*cachedSeq), pos)

	// 			// Turn each row of scores into weights that sum to 1.
	// 			// No temperature here. The model was trained with scores scaled by
	// 			// 1/sqrt(head_dim) and nothing else, so anything other than a plain softmax
	// 			// is running the weights under arithmetic they never saw.
	// 			attn = softmax(attn.Slice(1, i*cachedSeq, (i+1)*cachedSeq))
	// 		}
	// 		// Average this head's value vectors by those weights  -> [T, head_dim]
	// 		attn, err = attn.Reshape(seq*qPerKV, cachedSeq)
	// 		headOut := MatMul(attn, vh)

	// 		headOut, err = headOut.Reshape(seq, qPerKV*headDim)
	// 		if err != nil {
	// 			panic(err)
	// 		}
	// 		headStore[h] = headOut
	// 	}(h)
	// }
	// wg.Wait()

	// Write each head's [T, head_dim] result into its own column band of out, which
	// is what "concatenate the heads" means once the destination already exists.
	// for h := 0; h < nHeads; h++ {
	// 	headOut := headStore[h]
	// 	for i := 0; i < seq; i++ {
	// 		for j := 0; j < headDim; j++ {
	// 			out.Set(headOut.At(i, j), i, h*headDim+j)
	// 		}
	// 	}
	// }

	// dbg("\n\n  q in", q)
	// dbg("k in", k)
	// dbg("v in", v)

	// Shapes are captured BEFORE each Reshape, because a failed Reshape returns nil
	// and the error message would otherwise dereference it.
	qIn, _, _ := q.Shape, k.Shape, v.Shape

	q, err := q.Reshape(seq, m.c.NKVHeads, nHeads/m.c.NKVHeads, headDim)
	if err != nil {
		panic(fmt.Errorf("attention: reshaping q %v into groups: %w", qIn, err))
	}
	// dbg("q grouped", q)

	// k, err = k.Reshape(m.c.NKVHeads, 1, cachedSeq, headDim)
	// if err != nil {
	// 	panic(fmt.Errorf("attention: reshaping k %v into groups: %w", kIn, err))
	// }
	k.Shape = []int{1, m.c.NKVHeads, cachedSeq, headDim}
	k.Strides = append([]int{k.Shape[0]}, k.Strides...)
	// dbg("k grouped", k)

	// v, err = v.Reshape(m.c.NKVHeads, 1, cachedSeq, headDim)
	// if err != nil {
	// 	panic(fmt.Errorf("attention: reshaping v %v into groups: %w", vIn, err))
	// }
	v.Shape = []int{1, m.c.NKVHeads, cachedSeq, headDim}
	v.Strides = append([]int{v.Strides[0]}, v.Strides...)
	// dbg("\n\nv grouped", v)

	kt := k.Transpose(len(k.Shape)-2, len(k.Shape)-1)
	// dbg("kt", kt)

	out := BatchedMatMul(q, kt)
	// dbg("\n\nscores", out)

	// Divide by sqrt(head_dim) -- 8 here. A dot product over head_dim terms has a
	// spread of about sqrt(head_dim), so without this softmax saturates toward
	// one-hot. Ranging over Data is safe: out is freshly allocated by BatchedMatMul,
	// so its Data is exactly the score elements, every slab of every group and head.
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	for i := range out.Data {
		out.Data[i] *= scale
	}

	outShapes := []int{out.Shape[0], out.Shape[1], out.Shape[2], out.Shape[3]}
	out, err = out.Reshape(out.Shape[0], out.Shape[1]*out.Shape[2], out.Shape[3])
	if err != nil {
		panic(fmt.Errorf("attention: stacking score slabs %v: %w", outShapes, err))
	}
	// dbg("scores stacked", out)

	var wg sync.WaitGroup
	for i := 0; i < out.Shape[1]; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			outi := out.Slice(1, i, i+1)
			// dbg("\n\nouti", outi)
			// outi, err := outi.Reshape(outi.Shape[0], outi.Shape[2])
			// if err != nil {
			// 	panic(fmt.Errorf("attention: flattening score slab %d: %w", i, err))
			// }
			// Drop the size-1 head axis: [T, 1, n] -> [T, n]. Keep axis 0's and axis 2's
			// strides as they are -- the row pitch is still 9n, because consecutive
			// tokens of this head are a whole token's worth of rows apart.
			outi.Shape = []int{outi.Shape[0], outi.Shape[2]}
			outi.Strides = []int{outi.Strides[0], outi.Strides[2]}
			// dbg(fmt.Sprintf("\n\nouti squeeze %d", i), outi)

			// applyCausalMask writes in place, so it already lands in out's memory.
			applyCausalMask(outi, pos)

			// softmax returns a NEW contiguous [T, n], so reassigning outi would only
			// repoint the local variable. Copy it back into the slab instead -- one row
			// at a time, because the slab's rows are 9n apart, not n. Each row on its own
			// is n contiguous floats (last stride 1).
			probs := softmax(outi)
			n := outi.Shape[1]
			for r := 0; r < outi.Shape[0]; r++ {
				dst := outi.Offset + r*outi.Strides[0]
				copy(outi.Data[dst:dst+n], probs.Data[r*n:(r+1)*n])
			}
		}()
	}
	wg.Wait()

	// dbg("\n\nprobs stacked", out)

	out, err = out.Reshape(outShapes...)
	if err != nil {
		panic(fmt.Errorf("attention: restoring scores to %v: %w", outShapes, err))
	}
	// dbg("\n\nprobs", out)

	out = BatchedMatMul(out, v)
	// dbg("\n\nheads out", out)

	headsShape := out.Shape
	out, err = out.Reshape(seq, headDim*out.Shape[1]*out.Shape[2])
	if err != nil {
		panic(fmt.Errorf("attention: merging heads %v back to [%d, %d]: %w", headsShape, seq, headDim*nHeads, err))
	}
	// dbg("merged", out)
	return out
}

// debugAttention turns on the dbg prints inside attention. It prints on every call,
// so with 30 layers expect 30 blocks per forward pass -- run with -max 1.
var debugAttention = true

// dbg prints a tensor's layout: shape, strides, offset, and whether it is contiguous.
// Those four are what decide whether a Reshape will be accepted and whether a view
// means what you think it means.
func dbg(label string, t *Tensor) {
	if !debugAttention {
		return
	}
	if t == nil {
		fmt.Printf("  %-15s <nil>\n", label)
		return
	}
	// Sprint first: a width verb on a slice pads each element, not the whole thing.
	fmt.Printf("  %-15s shape %-14s strides %-16s offset %-6d contiguous %v\n",
		label, fmt.Sprint(t.Shape), fmt.Sprint(t.Strides), t.Offset, t.IsContiguous())
}
