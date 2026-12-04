# compute.go

Details behind the doc comments in [`llama/compute.go`](../../llama/compute.go): the numeric
kernels.

## MatMul

Every read goes through the operands' own strides, which is what lets a caller pass a
transposed or per-head view directly instead of materialising it. A weight matrix stored as
`[out, in]` can be multiplied as `[in, out]` by handing in `w.T()`, and no bytes move.

Panics on a rank, dimension or bounds problem. By the time a matmul runs, the shapes came from
a model that was already checked when it loaded, so any of these means the layer loop passed
the wrong tensor, not that the input was bad.

## BatchedMatMul

Multiplies two tensors of equal rank >= 2 over their last two axes, treating every leading
axis as a batch: `[..., M, K] @ [..., K, N] -> [..., M, N]`.

**Broadcasting.** A size-1 batch axis on either side is reused against every index on the
other side, so `[1, M, K] @ [3, K, N]` does three matmuls sharing one A. That is what lets
several query heads share one KV band without copying it.

The result is a new contiguous tensor. The operands are read through their own strides at
every level, batch axes included, so any view works.

## batchRecurse

Walks the batch axes one at a time, carrying each operand's base address down. When only the
matrix axes remain, it builds 2-D views at those bases and hands them to `matmulInto`.

The bases are passed by value and a fresh child offset is computed every iteration, so nothing
accumulates across siblings. A size-1 (broadcast) axis stays at index 0, so its offset does
not move.

## matmulInto

`a` is `[M, K]`, `b` is `[K, N]`, `dst` is `[M, N]`, and all three may have any offset and
strides, including `dst`. That is what lets `BatchedMatMul` write each batch element straight
into its slab of the output.

One goroutine per output row, carried over from the original MatMul. `i` is passed to the
goroutine explicitly rather than captured, so its row does not depend on Go's loop-variable
scoping rules.

**Hoisting.** For a fixed row `i`, a's row base address does not change as `k` advances, and
for a fixed column `j`, b's column base does not either. Computing them inside the innermost
loop would redo the same multiply-add `inner` times for no reason.

**Determinism.** Each output element is one dot product summed sequentially inside one
goroutine, so row `r`'s values depend only on row `r` of `a`: the same bits whatever other rows
are in the batch. This is what makes packed batches bit-identical to solo runs.

**TODO:** one goroutine per output row gives no parallelism at all during decode. There
`a.Shape[0] == 1`, so a single goroutine does the entire matmul while the other cores idle.
Splitting over output columns, or over `inner` with a reduction, would fix it. Left as-is
deliberately.

## rmsNorm

Both operands must be contiguous. `rmsNormRow` takes plain `[]float32` and walks it one element
at a time, which can only express a stride of 1; a transposed or column-sliced view has gaps
that a slice cannot represent, so handing one over would normalize the wrong numbers rather than
fail.

**Offset still matters** even though both are contiguous: `IsContiguous` only says the strides
are row-major, not that the view begins at `Data[0]`. Slicing whole rows off a bigger tensor
leaves it contiguous with a non-zero `Offset`, so every raw slice has to start from there.
Contiguity is what guarantees `Strides[0] == dim`.

## rope

Folds absolute position into a query or key tensor by rotating pairs of elements, in place.

`x` is `[seq, dim]`: one row per token, every head laid end to end within a row. Each row is
rotated by its own position, so row `r` uses position `pos+r`. `pos` is where this batch of rows
starts in the sequence: 0 when running a prompt from the beginning, and the current cache
length when decoding one token at a time.

Within a head only the first `rotaryDim` elements rotate; anything past that is left exactly as
it was, which is how partial-rotary architectures are expressed. Pass `rotaryDim == headDim` to
rotate everything.

**`interleaved`** picks which elements are paired, and the two conventions are not
interchangeable:

- `false`: rotate_half, what HuggingFace Llama uses. Pair `j` with `j + rotaryDim/2`.
- `true`: GPT-J style. Pair adjacent elements, `2j` with `2j+1`.

`Config.RopeInterleaved` holds the right value for a given model. Choosing wrongly produces
fluent-looking nonsense rather than an error.

**The frequency ladder.** The exponent is `2j/rotaryDim`, so `j == 0` is the fastest rotation
(freq 1, fine positional detail) and `j == half-1` the slowest (coarse, long-range). `base` is
not involved: every head walks the same ladder from the top.

## applyCausalMask

Blanks out the scores a token is not allowed to see, in place.

`scores` is `[seq, kvLen]`: one row per query token, one column per key available to attend
to. Row `r` is the query at absolute position `pos+r`, so it may only look at keys for
positions `0..pos+r`; everything to the right of that is set to -Inf. `exp(-Inf)` is 0, so those
columns contribute nothing to the softmax and drop out of the weighted average entirely.

`pos` is where this batch of query rows starts, the same meaning it has in `rope`. With
`pos == 0` and `kvLen == seq` this is the plain lower-triangular mask used when running a
prompt from the beginning. During decode there is one row and `kvLen` is the cache length, so
`pos+r` lands on the last column and nothing gets masked: the cache only ever holds the past.

Row `r` always keeps at least column `pos+r`, its own position, so no row can be fully masked.
That matters because an all-masked row would make the softmax divide zero by zero.

The inner loop starts one past the row's own position, so it only touches the columns that are
actually masked and needs no test inside it.

## silu

Purely elementwise, so there is no row structure to respect, unlike softmax, which has to group
by row. The nested loop just covers all `Shape[0]*Shape[1]` elements, going through `At`/`Set`
so a view works as input.

The arithmetic is done in float64 and stored back as float32.

## softmax

Every row is normalized against its own max and sum, independently of the others. Row-wise is
what attention needs: a `[T, n]` score matrix where row `r` holds one query's scores against
every key, and each of those rows has to sum to 1 alone.

**No temperature parameter, deliberately.** Temperature is `z/T` applied to the **input**,
which is a sampling policy, not part of softmax, and attention is the only caller in the engine,
where it must always be 1. A parameter every correct caller sets to the identity is a footgun,
not an API. Whatever samples divides the logits first and calls this.

**Max subtraction** is purely for numerical safety. It does not change the result
mathematically, but it keeps `exp()` from overflowing on large scores and makes masked -Inf
entries underflow to exactly 0. The max is seeded with the row's first element so it is always
a real member of the row, then the scan starts at 1 (starting at 0 would compare it with
itself).

## argMax

`[1, size]` is the shape of a logits tensor, so the result is a token ID.

Ties go to the lowest index, matching numpy and torch.

The running max is seeded with the first element rather than with zero, so a row of entirely
negative values reports its real maximum instead of index 0. Note that NaN never compares
greater than anything, so a row containing one does not report it: that hides upstream damage
rather than surfacing it.
