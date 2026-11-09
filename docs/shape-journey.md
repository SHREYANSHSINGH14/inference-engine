# The shape journey

How `MatMul` went from 2-D to batched, how the KV cache went from one packed tensor
to separate head-major ones, how batched attention was laid out and debugged, what
it did to speed, what was tried along the way, and why each attempt failed or worked.

All numbers are SmolLM2-135M unless stated: `dim 576`, `9` query heads, `3` KV heads,
`head_dim 64`, so `kv_dim = 192` and `3` query heads share each KV head.

---

## 0. The one idea everything rests on

A `Tensor` is a flat `[]float32` plus a recipe for reading it:

```
address of (i, j, k, ...) = Offset + i·Strides[0] + j·Strides[1] + k·Strides[2] + ...
```

- **`Offset` controls *where* you start.** Changing it shifts every address by the
  same amount.
- **`Strides` control the *step* along each axis.** Changing a stride changes which
  memory you read. It never moves data.

So: **an offset change can fix *where* a view starts, but never the *gap* between
rows.** Most of what follows comes back to this.

**Row-major / contiguous** means the strides are what you'd get from laying the
shape out row by row with no gaps: `Strides[i]` is the product of every dimension to
the right of `i`. For `[2, 3]` that's `(3, 1)`.

---

## 1. MatMul: from 2-D to batched

### 1.1 Starting point: 2-D, stride-based

`MatMul(a, b)` takes two rank-2 tensors and reads every element through its strides:

```go
sum += a.Data[aRow + k*a.Strides[1]] * b.Data[bCol + k*b.Strides[0]]
```

That one decision is what makes views free:

- Weights are stored `[out, in]`. Every projection is `MatMul(x, W.T())`, and `.T()`
  just swaps two entries in `Shape` and `Strides`. No copy.
- A single head is a column band of `q`: `q.Slice(1, h*64, (h+1)*64)` → `[T, 64]`
  with strides `(576, 1)` and `Offset h*64`. Not contiguous, but `MatMul` doesn't care.

Tested with contiguous inputs, both transposes, and per-head views with a non-zero
`Offset`, so a hardcoded row-major `MatMul` would fail 3 of the 6 tests.

### 1.2 Attention v1: one matmul per head

```
for h in 0..8:
    qh  = q.Slice(1, h*64, (h+1)*64)        [T, 64]
    kvh = h / 3                              ← GQA lives entirely here
    kh  = k.Slice(1, kvh*64, (kvh+1)*64)    [n, 64]
    scores = MatMul(qh, kh.T())             [T, n]
```

Nine matmuls per layer, one goroutine each. Correct, and every view is free.

**What prompted the change.** Working on the KV cache made the mismatch obvious. GQA
already saves *memory*: one KV head is stored for every 3 query heads. But attention
still ran one matmul per **query** head, 9 per layer, so each stored KV band was used
3 times over by separate matmuls. The cache was grouped and the computation wasn't,
so GQA was only being half used.

### 1.3 The idea: group the 3 query heads that share a KV band

Heads 0, 1 and 2 all read KV band 0. So why not run one matmul for all three instead
of three separate ones?

**First check: does it save arithmetic?**

```
9 × [T,64]@[64,n]   = 9 · T·64·n
3 × [3T,64]@[64,n]  = 3 · 3T·64·n   = the same
```

No. The number of multiply-adds is identical. The only possible saving is **memory
traffic**: today each KV band is read 3 times (once per head that shares it); grouped,
it's read once.

### 1.4 Attempt: `q.Slice(...).Reshape(3T, 64)` — panicked

```
q.Slice(1, 0, 192)   ->  [T, 192]   strides (576, 1)
       .Reshape(3T, 64)
panic: Reshape: tensor is not contiguous
```

Removing the contiguity check moved the failure somewhere else:

```
panic: index out of range [191844] with length 191844     (inside softmax)
```

`191844 = 438 × 438`: the view claimed exactly one element more than its data had,
and the error surfaced two functions away from its cause.

**Why it can't work, on paper.** Toy `q` = 2 tokens × 4 heads of 2:

```
          h0      h1      h2      h3
row 0:   1  2 |  3  4 |  5  6 |  7  8      addr  0..7
row 1:   9 10 | 11 12 | 13 14 | 15 16      addr  8..15
```

Group 0 (`h0, h1`) as `[4, 2]` should be rows starting at addresses `0, 2, 8, 10`.
The gaps between them are `2, 6, 2`, which aren't constant. A rank-2 tensor has
**one** `Strides[0]` for the gap between rows, so no rank-2 view can express this.

What `Reshape` would actually produce (contiguous strides `(2, 1)`):
row 2 = addresses `4, 5` = `5, 6`, which is **h2 of token 0, from group 1**. Valid
shape, wrong data, no error.

### 1.5 Attempt: fix it by adjusting `Offset` and `Strides` — wrong

Hypothesis: for `q.Slice(1, 4, 8)` (shape `[2,4]`, offset 4, strides `(8,1)`), use
offset 8, strides `(4,1)` instead.

| index | real (offset 4, strides 8,1) | proposed (offset 8, strides 4,1) |
|---|---|---|
`(0,0)` | addr 4 → **5** | addr 8 → **9** ✗ |
`(1,0)` | addr 12 → **13** | addr 12 → **13** ✓ |

Row 1 matched only because `8 + 4` happens to equal `4 + 8`. Row 0 read token 1's
data.

**Rule:** a column slice of width `w` from a parent of width `W` has rows `W` apart.
A contiguous `[T, w]` needs them `w` apart. Offset can't change a gap. **A column
slice can never be made contiguous by metadata alone.**

A row slice can, though: slicing the *outermost* axis keeps the strides row-major,
so it stays contiguous.

### 1.6 The cost analysis: grouping *with a copy* is a net loss

At `T = n = 438`:

| | amount |
|---|---|
KV band | `64 × 438 × 4` = 112 KiB |
reads saved by grouping | 6 per layer × 30 layers = **19.25 MiB / token** |
cost of copying `q` to make it contiguous | `438 × 576 × 4` × 30 = **28.87 MiB / token** |

You'd spend 28 MiB to save 19. And the 19 is optimistic: a 112 KiB band fits easily
in a 1 MiB L2, and the three heads read it at the same time, so it's really **one**
trip to RAM plus two cache hits.

### 1.7 But copy-free grouping is worth it, and it scales

The saving grows with context length; the weight traffic doesn't:

| context `n` | KV re-reads saved per token | vs ~515 MiB of weights |
|---|---|---|
438 | 19 MiB | 4% |
2048 | 90 MiB | 17% |
8192 | **360 MiB** | **70%** |

On Llama-3-8B (4 query heads per KV head, `head_dim` 128) at 32k context, it's
~12.9 GB/token against 16 GB of bf16 weights. This is why FlashAttention and the
GQA kernels in vLLM and llama.cpp are built around not re-reading KV per query head.

**So the conclusion was never "don't group". It was "don't group by copying."**

### 1.8 The way out: a rank-3 view

Viewed as `[token, head, dim]`, group 0 of the toy *is* expressible:

```
address(t, i, d) = t·8 + i·2 + d·1      ->  strides (8, 2, 1)
```

A separate stride for the head axis is exactly what the rank-2 version was missing.
For real `q`: `[T, 3, 64]`, strides `(576, 64, 1)`.

But a rank-3 view needs a matmul that understands rank 3.

### 1.9 `BatchedMatMul`

```
[..., M, K] @ [..., K, N]  ->  [..., M, N]
```

- Leading axes are batch axes. It recurses over them, passing each operand's base
  offset down and computing a new child offset each iteration.
- A size-1 batch axis **broadcasts**: it stays at index 0, so one KV band can be used
  against three query heads. Giving it a batch stride of `0` does the same thing.
- At the bottom of the recursion it calls `matmulInto(dst, a, b)`, which writes
  into a **strided destination**, so each batch element lands directly in its slab
  of the output.

`MatMul` is now a 2-D wrapper over `matmulInto`. `TestBatchedMatMulGQAView` builds
the grouped view with strides `(2, 8, 1)` and a stride-0 KV broadcast, then checks
it element by element against per-head `MatMul`. Zero copies.

**This settled the parked rank question in practice:** rank 3 and 4 are used now,
because a batched matmul is what lets grouping happen without a copy.

---

## 2. KV cache: from one packed tensor to separate head-major ones

### 2.1 First attempt: `kvCache [][]float32`

Each token's K and V were concatenated and appended to one list. Three bugs:

1. **Shared across all 30 layers.** Every layer appended to the same list, so layer
   0's keys and layer 29's keys ended up mixed together.
2. **`make([][]float32, 1000)`** creates 1000 *nil* entries, so `len(kvCache)` started
   at **1000**, and that was being passed to `rope` as the position.
3. **q roped at position `0`, k at `len(kvCache)`.** RoPE only works if q and k are
   both rotated at their true absolute positions.

### 2.2 Design v1: one packed tensor per layer

```
per layer:   [maxT, 384]     columns 0..192 = K,  192..384 = V
GetK  ->     Slice(0, 0, n).Slice(1, 0, 192)   =  [n, 192]   strides (384, 1)
```

Decisions that carried forward:

- **Preallocate `maxT` once.** No growing during generation, so no allocation per token.
- **One counter `n`, not one per layer.** All 30 layers write the same rows in the
  same pass, so 30 counters would be 30 copies of one number that could disagree.
- **`SetKV(layer, pos, k, v)` takes the position and never changes `n`.** If it
  advanced `n` itself, `n` would move by `30 × T` per token. `Infer` calls
  `Advance(T)` once, before the layer loop.
- **`pos` is read once in `Infer` and passed down**, because rope on q, rope on k and
  the causal mask must all agree.
- **`GetK` slices to `n`, not `maxT`.** Unwritten rows are zeros, `exp(0) = 1`, so they
  get real softmax weight. Two padding rows against two real ones leaked **6.8%** of
  attention.
- **Store K after rope.** A key is rotated once, when it's written, and never again.

Checked by the strongest test available: generating with the cache gives
**token-for-token identical output** to recomputing the whole prefix each step.

### 2.3 Why packing K and V together stopped working

Every K row has a V row after it, so `GetK` always has strides `(384, 1)` and is
**never contiguous**. That blocked grouping the keys into `[3, 1, n, 64]`.

What packing bought vs what it cost:

| packing K and V into one row | |
|---|---|
benefit: 30 allocations instead of 60 | one-time, trivial |
benefit: one write location per token | writes happen once per token; reads happen every step |
benefit: fewer tensors to track | tidiness, not performance |
**cost: K and V can never be contiguous** | blocks the batched attention |

Bandwidth was *not* the problem: a row is 768 bytes, a multiple of the 64-byte cache
line, so reading K never pulls V into the same line. The cost was to the code, not
to memory traffic.

Also settled here: **view metadata overhead isn't a real cost.** A view is a struct
plus two small slices, a few hundred per token, tens of microseconds against a
~700 ms forward pass. **Copies** are the real cost, and they grow with context.

### 2.4 Design v2: separate K and V, head-major

```
per layer:   K  [nKV, maxT, headDim]  =  [3, maxT, 64]
             V  [nKV, maxT, headDim]
GetK  ->     K.Slice(1, 0, n)  =  [3, n, 64]     strides (maxT·64, 64, 1)
```

The principle: **lay the cache out the way it's read, not the way it's written.**
Each token is written once and read on every later step, so optimize for reading.

- Head-major means each KV head's keys are already one block, so the grouping comes
  from the layout and `GetK` is a single `Slice`.
- `SetKV` now spreads each token across 3 head blocks instead of writing one row:
  `k[t, g·64 + d] → K[g, pos+t, d]`. That's one token per step, against `n` read.

### 2.5 "It's still not contiguous" — and that's correct

```
CacheK   shape [3 438 64]   strides [32768 64 1]   contiguous false
                                     ^^^^^ = 512 × 64 = maxT × headDim
```

Head 1's data starts 32768 floats in, because each head's block is sized for `maxT`.
Only 438 of the 512 slots are filled, so there's a gap between head blocks.

Two tempting fixes, both wrong:

- **Allocate to exactly `n`.** `n` grows every step, so you'd reallocate and copy
  the whole cache every token for all 30 layers. Preallocating exists to avoid that.
- **Change the head stride to `n·64`.** That reads the wrong memory: head 1's token 0
  would come from address `438·64 = 28032`, which is head 0's unwritten tail, so it
  reads zeros. Changing strides never moves data.

The gap is correct. What's wrong is asking for contiguity at all.

---

## 3. Why the contiguity check exists

`Reshape` promises "same elements, same order, different shape." To keep that a
metadata-only change, it **throws away the old strides** and uses
`contiguousStrides(newShape)`. That only gives the right answer if the old tensor's
row-major order is the same as its order in memory, which is what contiguous means.

Without the check, reshaping the cache to `[3, 1, 438, 64]` would silently get
strides `(28032, 28032, 64, 1)`, which is the wrong-memory case from 2.5. **No
panic.** Running off the end of the data is the lucky case; usually you just get
wrong numbers.

| | non-contiguous input |
|---|---|
PyTorch `view()` | refuses (like ours) |
PyTorch `reshape()` | **silently copies** |
PyTorch `unsqueeze()` | always works, inserts an axis |

Our `Reshape` behaves like `view`. Refusing is right for us, because a hidden copy is
exactly the cost we're avoiding.

**Inserting a size-1 axis is different:** it keeps every existing stride and adds
one. A size-1 axis only has index 0, so its stride never contributes to an address
and can be any value. That doesn't need contiguity, so it shouldn't go through
`Reshape`. **This is the operation still missing.**

---

## 4. Batched attention: choosing the layout

### 4.1 What the batched matmul forces

`BatchedMatMul` treats every leading axis as a batch and multiplies the last two:

```
A [..., M, K]  @  B [..., K, N]  ->  [..., M, N]
```

The summed axis is **A's last** and **B's second-to-last**. For attention:

| matmul | summed over | so B must be |
|---|---|---|
| scores = q @ Kᵀ | `dim` (64) | K as `[..., 64, n]` (transposed) |
| out = probs @ V | keys (`n`) | V as `[..., n, 64]` (as stored) |

### 4.2 Which axis goes where

Each axis of attention gets a role:

| axis | role | why |
|---|---|---|
| token `T` | batch | every token attends on its own |
| group `G` (3) | batch | each group has its own K/V |
| head `H` (3 per group) | **matrix rows of A** | the 3 heads of a group share K, so they should share one matmul |
| keys `n` | matrix columns | one score per cached key |
| `dim` (64) | summed | the dot product |

So q is `[T, G, H, 64]`, K is `[1, G, 64, n]`, V is `[1, G, n, 64]`. K and V's size-1
token axis broadcasts against all `T` tokens.

**Correction to an earlier plan.** Before this, the plan was group-first:
`q [3, 3, T, 64]` against `K [3, 1, n, 64]`. That is *correct* but saves nothing. The
head is a batch axis there, so broadcasting runs **three separate matmuls** that each
read the same K band. Broadcasting avoids a copy, but not a re-read. The saving only
appears when the 3 heads are **rows of one matmul**: then each key column is loaded
once and used by all 3 rows.

### 4.3 The layouts, with numbers

Toy sizes: `T = 2`, `G = 2`, `H = 2`, `dim = 2`, `maxT = 4`, `n = 2`.

**Q is token-major.** It comes straight out of `MatMul(a, Wq.T())`, one row per token,
all heads side by side:

```
              g0          g1
          h0     h1    h0     h1
t0     q000   q001  q010   q011        ← one row = one token's 576 floats
t1     q100   q101  q110   q111
```

`[T, G, H, dim]`, strides `(G·H·dim, H·dim, dim, 1)`. Contiguous, freshly allocated,
exactly `T` rows.

**K is group-major.** The projection gives token rows:

```
             g0      g1
           d0 d1   d0 d1
token 0 → [ 1, 2,   3, 4 ]
token 1 → [ 5, 6,   7, 8 ]
```

`SetKV` splits each row by group into the cache `[G, maxT, dim]`, strides `(8, 2, 1)`:

```
          t0      t1      t2      t3
g0     (1,2)   (5,6)   (0,0)   (0,0)
g1     (3,4)   (7,8)   (0,0)   (0,0)

index:  0  1  2  3  4  5  6  7 |  8  9 10 11 12 13 14 15
value:  1  2  5  6  0  0  0  0 |  3  4  7  8  0  0  0  0
        └t0┘ └t1┘ └─t2─┘ └─t3─┘ |  └t0┘ └t1┘ └─t2─┘ └─t3─┘
```

Token 0's row `1 2 3 4` was **split**: `1 2` went to index 0, `3 4` to index 8.

`GetK` = `Slice(1, 0, n)` → `[2, 2, 2]`, strides still `(8, 2, 1)`. Group 1 still
starts at **8**; indices 4..7 are a gap. Then a size-1 axis and `Transpose(2, 3)` give
`[1, G, dim, n]`, strides `(·, 8, 1, 2)`:

```
K[g0]ᵀ       t0  t1          K[g1]ᵀ       t0  t1
      d0  [  1,  5 ]               d0  [  3,  7 ]
      d1  [  2,  6 ]               d1  [  4,  8 ]
```

Check `[0, g=0, d=1, t=1]`: `0·8 + 1·1 + 1·2 = 3`, and `Data[3] = 6`. No data moved.

**V is the same layout as K**, just not transposed.

### 4.4 Why q and K don't share a layout

They come from different places and are used differently:

| | Q | K (and V) |
|---|---|---|
| lifetime | this pass only | written once, read on every later step |
| produced by | `MatMul`, one row per token | `SetKV`, one token at a time |
| outer axis | token | group |
| has a head axis? | yes, `H = 3` per group | **no**: one key per (group, token), shared by the 3 heads. That *is* GQA. |
| capped to the live part by | nothing needed: exactly `T` rows | `Slice` to `n` on an **inner** axis |

The last row is the important one:

```
Q: cap the NUMBER of rows             K: cap the LENGTH of every row
row 0: ████████                        g0: ██ ██ ░░ ░░
row 1: ████████                        g1: ██ ██ ░░ ░░
row 2: ░░░░░░░░  ← one cut                     └gap┘ one cut per row
```

Slicing axis 0 drops a tail off the end of memory, so the result stays contiguous.
Slicing an inner axis leaves a tail behind *every* row, and each tail is a gap. This
is the rule from section 7: *slicing axis 0 is free and contiguous; an inner axis is
free but not contiguous.* Which one you get depends only on which axis the token count
lives on.

The cache is group-major so each group's history is one block (2.4); the price is
that "first `n` tokens" becomes an inner-axis cut. A token-major cache
`[maxT, G, dim]` would have made `GetK` contiguous instead, and the strided matmul
would have handled it too; the difference is locality: group-major keeps one group's
`n` keys in one run, token-major spreads them over 3× the span, interleaved with the
other groups.

### 4.5 Why `Reshape` won't do it: q and K fail for different reasons

`Reshape` throws the old strides away and recomputes row-major ones (section 3).
That's the wrong tool for both, but differently:

| | q | K |
|---|---|---|
| comes from | `MatMul`, fresh | a slice of the cache |
| contiguous? | **yes** | **no**, the `maxT` gap |
| shape change needed | split `576` into `3, 3, 64` | only add a size-1 axis |
| reorder needed | **none** (token-first) | swap the last two axes |
| tool | `Reshape(T, 3, 3, 64)` ✅ | size-1 insert + `Transpose` |
| what `Reshape` does wrong | `Reshape(3, 3, T, 64)` **succeeds silently** with the wrong labels | refuses, even for the harmless size-1 insert |

For q, `Reshape` is fine **as long as it only splits axes in their memory order**.
`Reshape` can't move `T` from first to third; it just relabels memory.

For K, the gap means `Reshape` refuses. Adding a size-1 axis never needs contiguity:
keep every old stride and add one for the new axis (any value; it's always multiplied
by 0). That's done by hand for now (`k.Shape = …; k.Strides = …`), and section 5
shows what that costs.

### 4.6 The pipeline as built

| step | shape | strides | how |
|---|---|---|---|
| q | `[T, 3, 3, 64]` | `(576, 192, 64, 1)` | `Reshape(T, 3, 3, 64)`, free |
| K | `[1, 3, 64, n]` | `(·, 32768, 1, 64)` | `GetK` → size-1 insert → `Transpose(2, 3)` |
| V | `[1, 3, n, 64]` | `(·, 32768, 64, 1)` | `GetV` → size-1 insert |
| scores | `[T, 3, 3, n]` | contiguous | `BatchedMatMul(q, Kᵀ)`, then `× 1/√64` |
| stacked | `[T, 9, n]` | `(9n, n, 1)` | `Reshape`: merges `3, 3`, free |
| one head's slab | `[T, n]` | `(9n, 1)` | `Slice(1, i, i+1)` → drop the size-1 axis |
| mask + softmax | `[T, n]` | | row `r` is token `pos + r`; probs copied back **per row** |
| probs | `[T, 3, 3, n]` | contiguous | `Reshape` back |
| out | `[T, 3, 3, 64]` | contiguous | `BatchedMatMul(probs, V)` |
| merged | `[T, 576]` | `(576, 1)` | `Reshape`, free: same layout as q |

Because q is token-first, the output comes back token-first too, so the final merge is
free. That's the payoff of 4.2: no transposes anywhere on the q side.

---

## 5. Debugging the batched attention

Eight bugs, in the order they were found. Each run used the 438-token "history of
computing" prompt; the text after *"The next chapter in this story"* is the symptom.

| # | bug | symptom |
|---|---|---|
| 1 | `q.Reshape(3, 3, T, 64)` | wrong labels, no error |
| 2 | K/V: hand-set `Strides = contiguousStrides(shape)` | groups 1 and 2 read zeros |
| 3 | `1/√64` scaling dropped in the rewrite | softmax near one-hot |
| 4 | scores stacked with `Reshape(9, T, n)` | bug 1 again, in a new place |
| 5 | slab: set `Shape`, forgot `Strides` | `panic: index out of range [11826] with length 11826` |
| 6 | slab: `Strides = {Shape[0], 1}` | rows read from other heads |
| 7 | `cachedSeq := k.Shape[0]` | every token attends to only 3 keys |
| 8 | probs copied back as one run | overwrote other heads' slabs; data race |

Output along the way:

```
bugs 1–3 present:  "storyâ The� [...]"duate necessit strugg disadvant ..."
after 2, 3 fixed:  "story the plentess â ■ necessit be able to ..."
after 1, 4 fixed:  "storyvings immediately Indo Ulster Ulster Ulster Ulster ..."
all fixed:         "story will examine how computers have evolved since Babbage."
```

### 5.1 Bugs 1 and 4: `Reshape` can't reorder axes

q's memory is `[T, 3, 3, 64]`. `Reshape(3, 3, T, 64)` is legal (q is contiguous), so
it succeeds, and gives the wrong element every time `T > 1`.

**It's correct when `T = 1`.** With one token, "token first" and "token third" are the
same memory. So decode was right and **prefill** was wrong, but prefill writes all
438 prompt tokens' K/V into layers 1–29 of the cache from corrupted hidden states, so
every later decode step read a poisoned history. Garbage started at the very first
generated token.

Bug 4 is the same mistake on the scores: `[T, 3, 3, n]` stacked as `[9, T, n]`.
Fix: stack in memory order, `[T, 9, n]`, and take each head's slab as a strided view
(5.3).

**Lesson:** `Reshape` only splits or merges axes **in the order they already are in
memory**. Moving an axis is `Transpose`, never `Reshape`.

### 5.2 Bug 2: a stride from the shape, not from memory

```go
k.Shape   = []int{3, 1, n, 64}
k.Strides = contiguousStrides(k.Shape)   // (n·64, n·64, 64, 1)
```

The cache's group stride is `maxT·64 = 32768`. The code said `n·64`. In the toy
(`maxT = 4`, `n = 2`): `contiguousStrides([2, 1, 2, 2]) = (4, 4, 2, 1)`, so group 1 was
read from index 4:

```
g1 read as:  Data[4..7] = 0 0 0 0      ← should be 3 4 7 8
```

This is exactly what `Reshape`'s contiguity check prevents (section 3). Setting
`Shape`/`Strides` by hand bypassed the check, and the bug came back.

Fix: keep every old stride and add one for the new size-1 axis.

### 5.3 Bugs 5 and 6: dropping a size-1 axis

One head's slab is `out.Slice(1, i, i+1)`: `[T, 1, n]`, strides `(9n, n, 1)`. Dropping
the size-1 axis must give `[T, n]` with strides `(9n, 1)`: delete the middle stride,
keep the others.

Toy: `T = 2`, 3 heads, `n = 3`, value = `t·100 + h·10 + c`, slab for head 1 at
offset 3:

```
index:  0  1  2 | 3  4  5 | 6  7  8 ‖  9  10  11 | 12  13  14 | 15  16  17
value:  0  1  2 |10 11 12 |20 21 22 ‖100 101 102 |110 111 112 |120 121 122
```

| strides | row 0 reads | row 1 reads | |
|---|---|---|---|
| `(9, 1)` correct | 10 11 12 | 110 111 112 | ✅ |
| `(9, 3)` bug 5: shape changed, strides not | 10 20 100 | 110 120 **idx 18** | 💥 out of range |
| `(2, 1)` bug 6: `Shape[0]` used as a stride | 10 11 12 | 12 20 21 | wrong, silently |

Bug 5's panic surfaced in `softmax`, but before that `applyCausalMask` had already
written `-Inf` through the same wrong strides onto other heads' scores. A smaller case
would have stayed in bounds and given wrong numbers instead of a crash.

Bug 6 is invisible when `T = 1` (only row 0 exists), so again only prefill broke.

**Lesson:** a stride is a **distance in memory**. You can only get it from the old
strides, never from the shape.

### 5.4 Bug 7: a stale index after the cache refactor

```go
cachedSeq := k.Shape[0] // n, the number of cached tokens
```

Correct for the old cache, where `GetK` returned `[n, 192]`. After the refactor it
returns `[3, n, 64]`, so `Shape[0]` is **3**, the number of KV heads. K was then set to
`[1, 3, 3, 64]`: every token, in every layer, attended to **only the first 3 tokens**.
The slab debug print showed `[438, 3]` where `[438, 438]` was expected.

`Reshape` would have refused (`3·438·64` elements can't become `3·3·64`).
Hand-setting `Shape` checks nothing. Losing the context makes the model loop on one
token, which is the "Ulster Ulster Ulster" output: the textbook sign of broken
attention, not a sampling problem.

### 5.5 Bug 8: copying a strided slab as one run

`softmax` returns a fresh contiguous `[T, n]`. The old copy wrote it as one run of
`T·n` floats from the slab's offset. That only works if the slab is contiguous, and
it isn't: its rows are `9n` apart.

```
index:   3    4    5    6    7    8   ...  12   13   14
         p00  p01  p02  p10  p11  p12       110  111  112
         ✅   ✅   ✅   ❌ overwrote head 2  ❌ never got its probs
```

With 9 goroutines doing this at once over overlapping ranges, it's also a data race.
Fix: copy row by row, row `r` to `Offset + r·Strides[0]`; each row on its own is `n`
contiguous floats.

### 5.6 Verification

- Greedy (`-temp 0`), 40-token prompt, 15 new tokens: **identical token IDs** to the
  per-head version (`v0.1-per-head-attention`).
- 438-token prompt: coherent continuation.
- `go run -race`: no race reported.

### 5.7 What this round taught

1. `Reshape` relabels; it never reorders. Split only in memory order.
2. A stride is a distance; derive it from old strides, never from `Shape`.
3. Setting `Shape`/`Strides` by hand bypasses every check `Reshape` has. Four of the
   eight bugs (2, 5, 6, 7) were in hand-set metadata. A `squeeze`/`unsqueeze` pair
   that keeps the old strides would make the rule part of the code.
4. `T = 1` hides layout bugs. Bugs 1, 4 and 6 were invisible during decode, and
   only prefill exposed them. Test with `T > 1`.
5. Where it panics isn't where it broke: bug 5 crashed in `softmax`, but the mistake
   was a line before the mask.

---

## 6. Speed: per-head vs batched

Raw numbers and how to reproduce them: [benchmarks.md](benchmarks.md).

| | per-head (`v0.1`) | batched (`v0.2`) |
|---|---|---|
| decode, 1-token prompt, 60 new | 740 / 746 ms/tok | 720 / 732 ms/tok |
| prefill, 438 tokens | 79.2 s | 73.2 s |

**Not slower, not faster: the same within noise.**

### 6.1 Why it looked slower

- `2.55 s/tok` on the long prompt is **total time / 40**, and ~75 s of the 102 s is
  prefill. Decode alone is `(102 − 75) / 40 ≈ 0.68 s/tok`.
- The run it was compared with (`2.25 s/tok`) had bug 7: each token attended to **3**
  keys instead of up to 478, so it skipped most of the attention work.

### 6.2 Why batching attention barely matters here

Work per decode token at `n ≈ 478`:

| | multiply-adds per token |
|---|---|
| weight matmuls (q, k, v, o, gate, up, down, logits) | ~135 M |
| attention (QKᵀ and PV, 9 heads × 30 layers) | ~16 M |

Attention is ~10% of the work. What batching saves is **re-reading K**, and one
group's K is `478 × 64 × 4 B ≈ 120 KB`, which fits in this CPU's 256 KB-per-core L2.
Re-reading it 3 times was already nearly free. The saving is real but grows with
context (1.7): it starts to matter in the thousands of tokens, not at 438.

The rewrite bought the right *structure* (token-first, GQA as matrix rows, no
transposes on q), not speed at this size.

### 6.3 Where the time actually goes

| phase | work | time | rate |
|---|---|---|---|
| decode | ~270 MFLOP / token | 0.72 s | **0.37 GFLOP/s** |
| prefill (438) | ~118 GFLOP | 73 s | **1.6 GFLOP/s** |

- **Decode** runs on one core. `matmulInto` starts one goroutine per output row, and
  decode has one row, so 7 of 8 cores sit idle (the `TODO` in `matmulInto`).
  Splitting over output columns is the biggest available win, up to ~8×.
- **Prefill** uses all cores but the inner loop is naive: bounds-checked, strided
  indexing, no blocking, no SIMD.

---

## 7. To do: understand how matrices are arranged

Work these by hand before writing the remaining code. The goal is to be able to look
at a shape and strides and know, without tracing, what a view means and what it can
become.

**Fundamentals**

- [x] Explain in one sentence why `contiguousStrides` is "the product of every
      dimension to the right". Check it on `[2,3]`, `[2,2,3]`, `[2,3,4,5]`.
      > A stride is how many elements you skip to move one step along that axis, so
      > it has to skip one whole block of everything nested inside it. For `[2,4,3]`
      > the strides are `(12, 3, 1)`, and index `(1, 3, 2)` is at `1·12 + 3·3 + 2 = 23`:
      > skip the first head, then 3 rows, then 2 columns.
- [x] Fill in: *`Offset` controls \_\_\_ ; `Strides` control \_\_\_ ; so an offset change
      can fix \_\_\_ but never \_\_\_.*
      > `Offset` controls **where the view starts**; `Strides` control **the distance
      > between neighbouring elements along each axis**. So an offset change can fix
      > **where you start reading** but never **the spacing between rows**.
- [x] Why does slicing the outermost axis keep a tensor contiguous while slicing an
      inner axis doesn't? Show it with strides.
      > A stride depends only on the sizes of the axes to its right. Slicing axis 0
      > changes only `Shape[0]`, which no stride depends on, so the slice is still
      > row-major. Slicing an inner axis changes a size that every stride to its left
      > depends on, so those strides are now too big for the smaller shape, and the
      > difference is the gap between rows. That's why the cache, sized for 512 tokens
      > but sliced to 438, is not contiguous.

**Which operations are free**

For each one, say *always free*, *free only if contiguous*, or *needs a copy*, and why:

- [x] `Slice` on axis 0
      > **Always free, and the result stays contiguous.** No stride depends on
      > `Shape[0]`.
- [x] `Slice` on an inner axis
      > **Always free, but the result isn't contiguous.** The outer strides were
      > sized for the bigger axis, so a gap opens between rows.
- [x] `Transpose`
      > **Always free, but the result isn't contiguous.** Two entries in `Shape` and
      > `Strides` swap places; no data moves.
- [x] `Reshape`
      > **Free only if the input is contiguous; the output always is.** It throws away
      > the input's strides and uses row-major ones, which is only correct if the
      > input's elements were already in that order. Otherwise it needs a copy
      > (PyTorch `reshape`) or has to refuse (ours, like PyTorch `view`). The
      > requirement is on the input, not the output.
- [x] insert a size-1 axis
      > **Always free, whether contiguous or not.** A size-1 axis only has index `0`,
      > so its stride is always multiplied by `0` and never affects an address.
- [x] merge two adjacent axes into one
      > **Free only if stepping off the end of axis `i+1` lands exactly on the next
      > step of axis `i`:** `Strides[i] == Shape[i+1] × Strides[i+1]`. Otherwise
      > it needs a copy.
      > `[T,3,64]` strides `(576,64,1)`, merging axes 1,2: `64 == 64×1`, free.
      > Permuted q `[3,3,T,64]` strides `(192,64,576,1)`, merging axes 2,3:
      > `576 ≠ 64×1`, copy. That's why the output gets written straight into a
      > `[T,576]` buffer through a strided view instead of being merged afterwards.

**Trace the real tensors**

Use the toy: `T = 2`, `n = 4`, `pos = 2`, 4 query heads, 2 KV heads, `head_dim 2`.
Write out the flat addresses, then for each step write shape / strides / offset /
contiguous by hand. Turn on `debugAttention` and compare.

- [ ] `q`: `[T, 8]` → `Reshape(T, 2, 2, 2)` (token-first, section 4.6).
      Check element `(token 1, group 1, head 0, dim 0)` against the flat layout.
- [ ] Why does `q.Reshape(2, 2, T, 2)` directly give the wrong elements, even though
      it doesn't error?
- [ ] `GetK` from the head-major cache: `[2, n, 2]`. Then the size-1 axis →
      `[1, 2, n, 2]`, then `Transpose(2, 3)`. What stride did you pick for the size-1
      axis, and why doesn't it matter?
- [ ] The output comes back `[T, 2, 2, 2]`. Why is `Reshape(T, 8)` free here, when it
      would have needed a copy with the old group-first plan?
- [ ] For one `[T, n]` score slab at `pos = 2`: which entries does the mask hide?
      Why does stacking with `Reshape(9, T, n)` get this wrong (bug 4), while
      `Reshape(T, 9, n)` plus a strided slab gets it right?

**Layout as a design choice**

- [ ] For `q`, list what token-first makes free and what it makes expensive. Same for
      head-first.
- [ ] Why does the cache layout favour reads over writes? Put numbers on reads and
      writes per token at `n = 438`.
- [ ] Find one place in the forward pass where writing the output in a different
      layout would remove a later copy.
