# kvcache.go

Details behind the doc comments in [`llama/kvcache.go`](../../llama/kvcache.go).

## KVCache

Holds the keys and values of one sequence, for every layer.

This is per-request state and deliberately not part of the model: the weights are shared and
read-only, this is neither. One cache per sequence.

**Layout.** Per layer, K and V are **separate** tensors, each head-major:

```
K[layer]  [nKV, maxT, headDim]      e.g. [3, maxT, 64]
V[layer]  [nKV, maxT, headDim]
```

The layout is chosen for how the cache is **read**, not how it is written. Every decode step
reads all `n` cached tokens; each token is written exactly once. So:

- **Head-major** means each KV head's keys are already one block. `GetK` is a single `Slice` on
  the token axis and comes back as `[nKV, n, headDim]`, the grouped shape attention wants, with
  no Reshape and no copy.
- **K and V separate** means neither is interleaved with the other. An earlier version packed
  them as `[maxT, 2*kvDim]` rows, which made every K view strided by V and therefore never
  contiguous, so it could not be reshaped into groups.

The cost lands on the write side: `SetKV` scatters one token's `kvDim` values across `nKV` head
blocks instead of writing one row. That is one token per step, against `n` tokens read per step.

Everything is allocated once. Nothing grows during generation, which is why `SetKV` takes the
position to write rather than appending.

**The `n` field** is how many tokens' keys and values are present. It is also the absolute
position of the next token to arrive, which is what `rope` and `applyCausalMask` need. One
counter for all layers, because every layer writes the same positions in the same pass: a
per-layer count would be 30 copies of one number and 30 ways for it to disagree.

## NewKVCache

`maxT` is a parameter rather than `Config.MaxSeqLen` because the full 8192 would be
30 layers × 2 (K and V) × 3 heads × 8192 × 64 × 4 bytes = 377 MB, on top of the 540 MB of
weights. Callers pick what they actually need.

## Advance

Called once per forward pass, not once per layer: all 30 layers write the same positions, so a
per-layer advance would move `n` by `30*t`.

In a batched pass, `Infer` calls it once per segment, each on that segment's own cache.

## Reset

Also the recovery path for a pass that died partway through. `Advance` runs before the layer
loop, so if layer 7 panics, `n` says T more tokens are cached while layers 7..29 were never
written: their getters would hand back zeros as if they were real. `Reset` puts `n` back to 0 and
the inconsistency is gone.

It deliberately does not zero the buffers. Every read goes through `GetK`/`GetV`, which slice to
`n`, so positions at or past `n` are unreachable and the next write overwrites them.

Note this only runs if something recovers the panic: the kernels panic rather than returning
errors, so without a `recover()` the process dies and cache consistency is moot.

## SetKV

Writes `k` and `v`, both `[T, kvDim]` as they come out of the projections, into the given layer
starting at token position `pos`.

The projection output is token-major (one row per token, all heads side by side) while the cache
is head-major. So each token's row is split into `nKV` pieces of `headDim` and each piece goes to
its own head's block:

```
k[t, g*headDim + d]   ->   K[layer][g, pos+t, d]
```

`pos` is explicit rather than taken from `n` so that every layer in a pass writes the same
positions, and so the write is a pure function of its arguments: nothing here mutates the
counter.

`k` must already be rotated at its absolute position. A key is rotated once, on the way in, and
read back untouched forever after; rotating on read would re-rotate the whole history by a
different angle every step.

`k` and `v` may be row views of a larger batched tensor: they are read through `At`, which
respects `Offset` and strides.

## GetK

A view, not a copy: one `Slice` on the token axis. Strides are `(maxT*headDim, headDim, 1)`. It
is contiguous only when `n == maxT`, because slicing an inner axis leaves the gap between head
blocks in place. Nothing needs it contiguous: the head grouping is already in the layout, and
MatMul reads strides.

`GetV` is the same for values.

## live

Only the first `n` positions are live. The rest of the buffer is still zeros, and zeros score 0,
which softmax would give real weight to.
