package llama

import (
	"fmt"
	"math"
	"sync"
)

// Segment is one session's run of consecutive rows in a batched x: the cache those
// rows extend, and how many rows there are.
//
// A batch is a []Segment in row order. Row offsets are not stored: segment i starts
// where segment i-1 ended, so they are the running sum of Len.
//
// A session may appear in AT MOST ONE segment per batch. Infer reads each cache's
// position and advances it once per segment, so two segments on one cache would
// both start at the same position and overwrite each other's keys and values. The
// scheduler guarantees this -- one in-flight request per conversation, as in any
// chat application -- and Infer assumes it.
type Segment struct {
	Cache *KVCache
	Len   int
}

// segmentRun is a Segment resolved for one pass: where its rows start in x, and the
// absolute position of its first row in its own sequence. Both are fixed before
// layer 0 and shared by all 30 layers.
type segmentRun struct {
	cache *KVCache
	off   int // first row in x
	n     int // number of rows
	pos   int // absolute position of row off in this session's sequence
}

// Infer runs the stack of decoder layers over x [T, dim] and applies the final
// norm, returning [T, dim]. x packs the rows of several sessions back to back, laid
// out as segs describes; T is the sum of their Len. Each segment's rows are written
// into its own cache at that cache's next free positions, and its attention reads
// only that cache.
//
// x comes in as the embedding rows for the T token IDs and comes out as the
// hidden state the classifier reads. Every block has the same shape in and out,
// which is what lets them be stacked in a plain loop.
//
// What is not here: turning token IDs into x, and turning the result into logits.
// Both sit outside this function.
func (m *LlamaForCausalLM) Infer(segs []Segment, x *Tensor) *Tensor {
	// Resolve every segment before anything writes. Per segment this is the same
	// rule the single-session version had, applied N times:
	//
	//   pos is read ONCE, before any layer writes. All 30 layers need the same value,
	//   and the three places that care -- rope on q, rope on k, and the causal mask
	//   -- must agree exactly.
	//
	//   Advance once per pass, not once per layer: every layer writes the same rows,
	//   so advancing inside Block would move n by 30*len. Doing it before the loop is
	//   also what lets GetK/GetV see the rows this pass is about to write.
	//
	// Reading and advancing in the same iteration is only safe because each cache
	// appears in one segment (see Segment).
	runs := make([]segmentRun, len(segs))
	off := 0
	for i, s := range segs {
		runs[i] = segmentRun{cache: s.Cache, off: off, n: s.Len, pos: s.Cache.N()}
		s.Cache.Advance(s.Len)
		off += s.Len
	}

	// 30 identical blocks, each one reading the previous one's output
	blockCount := m.Config().NLayers
	for i := 0; i < blockCount; i++ {
		m.Block(runs, x, i)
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
//	attention branch:    norm -> q/k/v -> RoPE -> grouped attention -> o_proj -> +x
//	feedforward branch:  norm -> gate/up -> SwiGLU -> down_proj -> +x
//
// The layer is split into three parts at the one place where rows stop being
// independent. Every op in parts 1 and 3 -- norms, projections, SwiGLU, residual
// adds -- computes row r from row r alone. Only attention (part 2) makes a row read
// other rows, through the KV cache. That boundary is what continuous batching cuts
// along: parts 1 and 3 run once over every session's rows together, so each weight
// is read once per batch rather than once per session, and only part 2 runs per
// session.
//
//	part 1  blockProject      x            -> q, k, v        all rows at once
//	part 2  blockAttend       q, k, v      -> o              once per segment
//	part 3  blockOutput       o, x         -> x (in place)   all rows at once
//
// For SmolLM2 the shapes are dim 576, 9 query heads and 3 kv heads of head_dim 64,
// and an MLP inner width of 1536.
func (m *LlamaForCausalLM) Block(runs []segmentRun, x *Tensor, blockIdx int) *Tensor {
	q, k, v := m.blockProject(x, blockIdx)

	// Each segment attends over its own cache only. Its rows of q, k and v are row
	// views -- Slice on axis 0 moves Offset, copies nothing -- and rope, SetKV and
	// attention all read through strides and Offset, so a view behaves exactly like
	// a standalone [n, width] tensor. rope rotates those rows in place in the shared
	// q and k, which is fine: no other segment touches them.
	parts := make([]*Tensor, len(runs))
	for i, r := range runs {
		qi := q.Slice(0, r.off, r.off+r.n)
		ki := k.Slice(0, r.off, r.off+r.n)
		vi := v.Slice(0, r.off, r.off+r.n)
		parts[i] = m.blockAttend(r.cache, qi, ki, vi, blockIdx, r.pos)
	}

	// Rejoin in segment order, so row r of o is row r of x again.   -> [T, 576]
	o := Concat(parts...)

	return m.blockOutput(x, o, blockIdx)
}

// blockProject is part 1: the attention pre-norm and the q/k/v projections.
//
// It returns q [T, 576], k [T, 192] and v [T, 192], all unrotated. RoPE is left to
// part 2 because it needs each row's absolute position, and position is a property
// of the session a row belongs to, not of the row's place in x.
//
// x is only read. Part 3 adds into the same x, so it must still hold the residual
// stream as it entered the layer.
func (m *LlamaForCausalLM) blockProject(x *Tensor, blockIdx int) (q, k, v *Tensor) {
	// Looked up by name in the weights loaded once at startup. A map lookup per
	// weight per layer is cheap next to the matmuls, but resolving them to struct
	// fields at load time is what the design rules ask for.
	normW := m.weight(inputLayerNormKey(blockIdx))
	qProjW := m.weight(qProjKey(blockIdx))
	kProjW := m.weight(kProjKey(blockIdx))
	vProjW := m.weight(vProjKey(blockIdx))

	// attention pre-norm, with input_layernorm.weight          -> a [T, 576]
	//
	// a gets its own name on purpose. rmsNorm returns a NEW tensor, so writing
	// x = rmsNorm(x, ...) would repoint x at the normalized copy and lose the
	// residual stream -- the thing the branch result has to be added back into.
	a := rmsNorm(x, normW, m.Config().NormEps)

	// q/k/v projections. Weights are stored [out, in], so .T() reads them as
	// [in, out] with no copy.
	//   q -> [T, 576] = 9 heads x 64      k, v -> [T, 192] = 3 heads x 64
	q = MatMul(a, qProjW.T())
	k = MatMul(a, kProjW.T())
	v = MatMul(a, vProjW.T())
	return q, k, v
}

// blockAttend is part 2: RoPE, the KV cache write, and grouped attention, for the
// rows of ONE session. q, k, v are that session's rows from part 1, and pos is the
// absolute position of their first row in that session's sequence.
//
// It returns o [T, 576], a NEW contiguous tensor with Offset 0: the heads already
// concatenated, rows back to back in token order. That layout is what lets several
// sessions' outputs be joined along the token axis by appending their Data.
//
// q and k are rotated IN PLACE.
func (m *LlamaForCausalLM) blockAttend(cache *KVCache, q, k, v *Tensor, blockIdx, pos int) *Tensor {
	// head_dim is the same 64 for q and k even though their widths differ: q is
	// NHeads*head_dim wide and k is NKVHeads*head_dim wide. rope walks the rows
	// itself, starting from position 0 for a prompt run from the beginning.
	qHeadDim := q.Shape[1] / m.Config().NHeads
	kHeadDim := k.Shape[1] / m.Config().NKVHeads

	// q and k must be rotated at the SAME position, or the relative-distance
	// property that makes RoPE work is broken.
	rope(q, qHeadDim, m.Config().RopeTheta, pos, qHeadDim, m.Config().RopeInterleaved)
	rope(k, kHeadDim, m.Config().RopeTheta, pos, kHeadDim, m.Config().RopeInterleaved)

	// Store k and v AFTER rope, at this token's absolute position. A key is rotated
	// exactly once, on the way in; everything already cached keeps the angle it was
	// written with and is never touched again.
	cache.SetKV(blockIdx, pos, k, v)

	// Attend over the whole cache rather than over the k and v just computed. During
	// decode those are a single row while the cache holds every earlier token -- that
	// is the entire point. Both come back as [NKVHeads, n, head_dim] views, nothing
	// copied.
	cachedK := cache.GetK(blockIdx)
	cachedV := cache.GetV(blockIdx)

	// scores, scale, mask, softmax, weighted v, and the heads concatenated back
	// together                                                 -> [T, 576]
	return m.attention(q, cachedK, cachedV, pos)
}

// blockOutput is part 3: o_proj and the attention residual, then the whole
// feedforward branch and its residual. x is updated IN PLACE and returned.
//
// x must be the same tensor that went into part 1, untouched since: both residual
// adds accumulate into it.
func (m *LlamaForCausalLM) blockOutput(x, o *Tensor, blockIdx int) *Tensor {
	oProjW := m.weight(oProjKey(blockIdx))
	postNormW := m.weight(postAttentionLayerNormKey(blockIdx))
	gateProjW := m.weight(gateProjKey(blockIdx))
	downProjW := m.weight(downProjKey(blockIdx))
	upProjW := m.weight(upProjKey(blockIdx))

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

// attention runs grouped-query attention and returns [T, dim].
//
// q is this pass's queries, [T, NHeads*head_dim], already rotated. k and v are the
// KV cache's views, [NKVHeads, n, head_dim], holding every token so far including
// this one. During decode T is 1 while n keeps growing -- that asymmetry is what
// the cache buys.
//
// pos is the absolute position of q's first row, so the mask knows which columns
// each query row is allowed to see.
//
// Layout (docs/shape-journey.md, section 4): token and group are batch axes, and the
// query heads that share a KV head are the ROWS of one matmul, so each cached key is
// read once per group rather than once per query head. q stays token-first, so the
// output comes back token-first and merging the heads is a free Reshape.
//
//	q       [T, G, H, 64]    scores [T, G, H, n]    out [T, G, H, 64] -> [T, 576]
//	K^T     [1, G, 64, n]    V      [1, G, n, 64]
func (m *LlamaForCausalLM) attention(q, k, v *Tensor, pos int) *Tensor {
	seq := q.Shape[0]
	// k arrives from the cache as [G, n, 64], before the size-1 axis and the
	// transpose that turn it into the K^T [1, G, 64, n] above. So axis 1 is n, the
	// number of cached tokens including this one.
	cachedSeq := k.Shape[1]

	nHeads := m.Config().NHeads
	// head_dim comes from q's width; k and v are narrower but share the same value.
	headDim := q.Shape[1] / nHeads

	// Captured BEFORE the Reshape, because a failed Reshape returns nil and the
	// error message would otherwise dereference it.
	qIn := q.Shape

	// Split 576 into (group, head, dim) in the order it already is in memory. Only
	// splitting, never moving T, is what keeps this a correct relabel.  -> [T, G, H, 64]
	q, err := q.Reshape(seq, m.c.NKVHeads, nHeads/m.c.NKVHeads, headDim)
	if err != nil {
		panic(fmt.Errorf("attention: reshaping q %v into groups: %w", qIn, err))
	}

	// Insert a size-1 token axis in front of k and v, so they broadcast against all
	// T tokens. Not Reshape: the cache views are not contiguous (the maxT gap), and
	// Reshape would refuse. Every existing stride is kept; the new axis's stride is
	// never used, because its only index is 0.                       -> [1, G, n, 64]
	k.Shape = []int{1, m.c.NKVHeads, cachedSeq, headDim}
	k.Strides = append([]int{k.Strides[0]}, k.Strides...)
	v.Shape = []int{1, m.c.NKVHeads, cachedSeq, headDim}
	v.Strides = append([]int{v.Strides[0]}, v.Strides...)

	// The summed axis must be K's second-to-last, so swap n and dim.  -> [1, G, 64, n]
	kt := k.Transpose(len(k.Shape)-2, len(k.Shape)-1)

	out := BatchedMatMul(q, kt) // -> [T, G, H, n]

	// Divide by sqrt(head_dim) -- 8 here. A dot product over head_dim terms has a
	// spread of about sqrt(head_dim), so without this softmax saturates toward
	// one-hot. Ranging over Data is safe: out is freshly allocated by BatchedMatMul,
	// so its Data is exactly the score elements, every slab of every group and head.
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	for i := range out.Data {
		out.Data[i] *= scale
	}

	// Merge (group, head) into one axis of 9. Token stays first, so this is a
	// free relabel.                                                   -> [T, 9, n]
	outShapes := []int{out.Shape[0], out.Shape[1], out.Shape[2], out.Shape[3]}
	out, err = out.Reshape(out.Shape[0], out.Shape[1]*out.Shape[2], out.Shape[3])
	if err != nil {
		panic(fmt.Errorf("attention: stacking score slabs %v: %w", outShapes, err))
	}

	// One goroutine per head. Each slab touches disjoint memory, so no locking.
	var wg sync.WaitGroup
	for i := 0; i < out.Shape[1]; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			outi := out.Slice(1, i, i+1)

			// Drop the size-1 head axis: [T, 1, n] -> [T, n]. Keep axis 0's and axis 2's
			// strides as they are -- the row pitch is still 9n, because consecutive
			// tokens of this head are a whole token's worth of rows apart.
			outi.Shape = []int{outi.Shape[0], outi.Shape[2]}
			outi.Strides = []int{outi.Strides[0], outi.Strides[2]}

			// Rows are tokens, so row r really is position pos+r, which is what the mask
			// assumes. It writes in place, so it already lands in out's memory.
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

	out, err = out.Reshape(outShapes...) // -> [T, G, H, n]
	if err != nil {
		panic(fmt.Errorf("attention: restoring scores to %v: %w", outShapes, err))
	}

	// Average each head's value vectors by its weights.               -> [T, G, H, 64]
	out = BatchedMatMul(out, v)

	// Same layout as q, so concatenating the heads is a free relabel. -> [T, 576]
	headsShape := out.Shape
	out, err = out.Reshape(seq, headDim*out.Shape[1]*out.Shape[2])
	if err != nil {
		panic(fmt.Errorf("attention: merging heads %v back to [%d, %d]: %w", headsShape, seq, headDim*nHeads, err))
	}
	return out
}
