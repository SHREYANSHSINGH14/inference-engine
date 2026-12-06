# infer.go

Details behind the doc comments in [`llama/infer.go`](../../llama/infer.go): the layer loop, the
three-part decoder block, and grouped-query attention.

## Segment

One session's run of consecutive rows in a batched `x`: the cache those rows extend, and how
many rows there are.

A batch is a `[]Segment` in row order. Row offsets are not stored: segment `i` starts where
segment `i-1` ended, so they are the running sum of `Len`.

**At most one segment per session per batch.** `Infer` reads each cache's position and advances
it once per segment, so two segments on one cache would both start at the same position and
overwrite each other's keys and values. The scheduler guarantees this (one in-flight request per
conversation, as in any chat application) and `Infer` assumes it without checking.

A long prompt can still span several batches (chunked prefill): each batch holds one chunk, and
the next chunk only runs after the previous one has written its K/V.

**segmentRun** is a `Segment` resolved for one pass: where its rows start in `x` (`off`), and the
absolute position of its first row in its own sequence (`pos`). Both are fixed before layer 0 and
shared by all 30 layers.

## Infer

`x` packs the rows of several sessions back to back, laid out as `segs` describes; `T` is the sum
of their `Len`. Each segment's rows are written into its own cache at that cache's next free
positions, and its attention reads only that cache. Returns `[T, dim]`.

`x` comes in as the embedding rows for the T token IDs and comes out as the hidden state the
classifier reads. Every block has the same shape in and out, which is what lets them be stacked
in a plain loop.

Not here: turning token IDs into `x`, and turning the result into logits. Both sit in
`forward.go`.

**Resolving segments before anything writes.** Per segment this is the same rule the
single-session version had, applied N times:

- `pos` is read **once**, before any layer writes. All 30 layers need the same value, and the
  three places that care (rope on q, rope on k, and the causal mask) must agree exactly.
- `Advance` happens once per pass, not once per layer: every layer writes the same rows, so
  advancing inside `Block` would move `n` by `30*len`. Doing it before the loop is also what lets
  `GetK`/`GetV` see the rows this pass is about to write.

Reading and advancing in the same loop iteration is only safe because each cache appears in one
segment (see [Segment](#segment)).

The final norm uses `model.norm.weight`: one for the whole model rather than per layer.

## Block

Runs one decoder layer over `x [T, dim]`. `x` is mutated **in place** and also returned. That is
deliberate: the stream should be one buffer that every layer accumulates into, not 30 fresh
allocations. Callers must not rely on `x` being unchanged after the call.

Two residual branches in sequence. Each one normalizes a copy of `x`, does its work, and adds the
result back into `x`. `x` itself is only ever accumulated into, and that running sum is the
residual stream.

```
attention branch:    norm -> q/k/v -> RoPE -> grouped attention -> o_proj -> +x
feedforward branch:  norm -> gate/up -> SwiGLU -> down_proj -> +x
```

**Why three parts.** The layer is split at the one place where rows stop being independent.
Every op in parts 1 and 3 (norms, projections, SwiGLU, residual adds) computes row `r` from row
`r` alone. Only attention (part 2) makes a row read other rows, through the KV cache. That
boundary is what continuous batching cuts along: parts 1 and 3 run once over every session's rows
together, so each weight is read once per batch rather than once per session, and only part 2
runs per session.

```
part 1  blockProject      x            -> q, k, v        all rows at once
part 2  blockAttend       q, k, v      -> o              once per segment
part 3  blockOutput       o, x         -> x (in place)   all rows at once
```

**Per-segment views.** Each segment's rows of q, k and v are row views: `Slice` on axis 0 moves
`Offset` and copies nothing. `rope`, `SetKV` and `attention` all read through strides and
`Offset`, so a view behaves exactly like a standalone `[n, width]` tensor. `rope` rotates those
rows in place in the shared q and k, which is fine: no other segment touches them.

**Segments attend in parallel.** Each segment's `blockAttend` runs in its own goroutine, and
`Block` waits for all of them before `Concat`. Nothing they write overlaps:

| What a goroutine writes | Why no other goroutine touches it |
|---|---|
| its rows of q and k (`rope`, in place) | segments cover disjoint row ranges `[off, off+n)` |
| its cache (`SetKV`) | at most one segment per session per batch, so no two segments share a cache |
| `parts[i]` | each goroutine owns one index |
| the k/v view's `Shape`/`Strides` (`attention` adds an axis) | `GetK`/`GetV` return a fresh view per call |

All of them only read the weights. The one-segment-per-session invariant now matters for memory
safety as well as correctness: two segments of the same session in one batch would be a data race
on that cache, not just a wrong position. `go test -race` with two or more sessions would catch
it, but no test runs that today. Results stay bit-identical to the sequential loop, because each
segment's arithmetic is unchanged and only the order in which segments run differs.

**Rejoining.** The per-segment outputs are joined with `Concat` in segment order, so row `r` of
`o` lines up with row `r` of `x` again.

**Why batched equals solo, bit for bit.** Parts 1 and 3 are per-row (each matmul output row is
one sequential dot product of that input row; RMSNorm normalizes each row alone), and part 2 only
ever sees one session's rows and cache. So adding other sessions' rows cannot change a single bit
of this session's values.

For SmolLM2 the shapes are dim 576, 9 query heads and 3 kv heads of head_dim 64, and an MLP inner
width of 1536.

The nine weights per layer are looked up by name in the weights loaded once at startup. A map
lookup per weight per layer is cheap next to the matmuls, but resolving them to struct fields at
load time is what the design rules ask for.

## blockProject

Part 1: the attention pre-norm and the q/k/v projections. Returns `q [T, 576]`, `k [T, 192]` and
`v [T, 192]`, all **unrotated**. RoPE is left to part 2 because it needs each row's absolute
position, and position is a property of the session a row belongs to, not of the row's place in
`x`.

`x` is only read. Part 3 adds into the same `x`, so it must still hold the residual stream as it
entered the layer.

**`a` gets its own name on purpose.** `rmsNorm` returns a **new** tensor, so writing
`x = rmsNorm(x, ...)` would repoint `x` at the normalized copy and lose the residual stream, the
thing the branch result has to be added back into.

Weights are stored `[out, in]`, so `.T()` reads them as `[in, out]` with no copy.
q is 9 heads × 64 = 576 wide; k and v are 3 heads × 64 = 192.

## blockAttend

Part 2, for the rows of **one** session. `q`, `k`, `v` are that session's rows from part 1, and
`pos` is the absolute position of their first row in that session's sequence.

Returns `o [T, 576]`, a **new contiguous tensor with Offset 0**: the heads already concatenated,
rows back to back in token order. That layout is what lets several sessions' outputs be joined
along the token axis by appending their `Data` (see `Concat`).

q and k are rotated **in place**.

**head_dim** is the same 64 for q and k even though their widths differ: q is `NHeads*head_dim`
wide and k is `NKVHeads*head_dim` wide. `rope` walks the rows itself, starting from `pos`.

**Same position for q and k.** They must be rotated at the same position, or the
relative-distance property that makes RoPE work is broken.

**Store after rope.** k and v are stored after rotation, at the token's absolute position. A key
is rotated exactly once, on the way in; everything already cached keeps the angle it was written
with and is never touched again.

**Attend over the whole cache**, not over the k and v just computed. During decode those are a
single row while the cache holds every earlier token: that is the entire point. Both come back as
`[NKVHeads, n, head_dim]` views, nothing copied.

## blockOutput

Part 3: `o_proj` and the attention residual, then the whole feedforward branch and its residual.
`x` is updated in place and returned.

`x` must be the same tensor that went into part 1, untouched since: both residual adds accumulate
into it.

- The attention residual adds the branch result back into the stream, which has passed the
  normalization by untouched.
- `post_attention_layernorm` is the FFN pre-norm.
- gate and up are the two **parallel** MLP projections, each `[T, 1536]`.
- SwiGLU is `silu(gate)` elementwise-times `up`.
- `down_proj` brings it back to the model width, and the result goes back into the stream.

## attention

Grouped-query attention for one session.

`q` is this pass's queries, `[T, NHeads*head_dim]`, already rotated. `k` and `v` are the KV
cache's views, `[NKVHeads, n, head_dim]`, holding every token so far including this pass's.
During decode T is 1 while n keeps growing: that asymmetry is what the cache buys.

`pos` is the absolute position of q's first row, so the mask knows which columns each query row
is allowed to see.

**Layout** (see `docs/shape-journey.md`, section 4): token and group are batch axes, and the query
heads that share a KV head are the **rows** of one matmul, so each cached key is read once per
group rather than once per query head. q stays token-first, so the output comes back token-first
and merging the heads is a free Reshape.

```
q       [T, G, H, 64]    scores [T, G, H, n]    out [T, G, H, 64] -> [T, 576]
K^T     [1, G, 64, n]    V      [1, G, n, 64]
```

Step by step:

1. **`cachedSeq`.** k arrives from the cache as `[G, n, 64]`, before the size-1 axis and the
   transpose that turn it into `K^T [1, G, 64, n]`. So axis 1 is n, the number of cached tokens
   including this pass.
2. **head_dim** comes from q's width; k and v are narrower but share the same value.
3. **`qIn`** is captured **before** the Reshape, because a failed Reshape returns nil and the
   error message would otherwise dereference it.
4. **Split q** 576 into (group, head, dim) in the order it already is in memory. Only splitting,
   never moving T, is what keeps this a correct relabel.
5. **Size-1 token axis on k and v**, so they broadcast against all T tokens. Not Reshape: the cache
   views are not contiguous (the maxT gap), and Reshape would refuse. Every existing stride is
   kept; the new axis's stride is never used, because its only index is 0.
6. **Transpose K.** The summed axis must be K's second-to-last, so swap n and dim.
7. **Scale by 1/sqrt(head_dim)**, 1/8 here. A dot product over head_dim terms has a spread of about
   sqrt(head_dim), so without this softmax saturates toward one-hot. Ranging over `Data` is safe:
   `out` is freshly allocated by BatchedMatMul, so its `Data` is exactly the score elements.
8. **Merge (group, head)** into one axis of 9. Token stays first, so this is a free relabel.
9. **One goroutine per head.** Each slab touches disjoint memory, so no locking.
   - Drop the size-1 head axis: `[T, 1, n] -> [T, n]`. Keep axis 0's and axis 2's strides as they
     are: the row pitch is still 9n, because consecutive tokens of this head are a whole token's
     worth of rows apart.
   - Rows are tokens, so row r really is position pos+r, which is what the mask assumes. It writes
     in place, so it already lands in out's memory.
   - `softmax` returns a **new** contiguous `[T, n]`, so reassigning `outi` would only repoint the
     local variable. Copy it back into the slab instead, one row at a time, because the slab's
     rows are 9n apart, not n. Each row on its own is n contiguous floats (last stride 1).
10. **Weighted values.** Average each head's value vectors by its weights.
11. **Concatenate heads.** Same layout as q, so this is a free relabel back to `[T, 576]`.
