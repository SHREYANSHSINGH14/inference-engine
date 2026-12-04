# tensor.go

Details behind the doc comments in [`llama/tensor.go`](../../llama/tensor.go). Each section
matches a function's `// Details:` pointer.

## Tensor

`Tensor` is a view over a flat, shared `[]float32`.

The reason to carry `Strides` and `Offset` rather than just a shape is that a transpose, a
column slice, or one attention head's slab of a larger matrix all become arithmetic on those
two fields. Nothing is copied, and every view reads and writes the same backing array:

```
address of (i, j, ...) = Offset + i*Strides[0] + j*Strides[1] + ...
```

Because views share `Data`, a write through one view is visible through all of them. That is
the point, but it means a view is not a snapshot.

## contiguousStrides

The rule: `strides[i]` is the product of every dimension to the **right** of `i`. Stepping one
along axis `i` means skipping over a whole block of everything nested inside it, and the last
axis is the innermost, so its stride is always 1.

For shape `(2, 3)`: `strides[0] = 3`, because moving to the next row skips 3 elements.
`strides[1] = 1`, because the next column is the next element in memory.

## address

`address` is the single place the bounds checks live, so `At` and `Set` cannot disagree about
them.

`Set` writes through to the shared `Data`, so every other view of that memory sees the change.

## Add

In place rather than returning a new tensor because the caller is the residual stream: `x`
accumulates each block's output, twice per layer, so 60 times per token for SmolLM2.
Allocating a fresh buffer for each of those would be 60 throwaway allocations per token in the
hot loop.

Both sides are read through their own strides, so a view works on either side, and writing
through a view updates the memory it is a view of.

**Why the shapes are compared explicitly.** Relying on the bounds check inside `address()` is
not enough: if `other` is merely **larger** than `t`, every index `t` walks is valid for
`other` too, and the add would silently use a sub-block of it.

The loop is an odometer over the index tuple, rightmost axis moving fastest.

## Mul

Same structure and same reasoning as [Add](#add): in place, strided on both sides, and an
explicit shape check because a larger `other` would pass every bounds check and silently
multiply by a sub-block of it.

## Transpose

O(1): swaps the two axes' entries in `Shape` and `Strides`. No element moves; the returned
tensor is another view of the same `Data`.

`Shape` and `Strides` are copied rather than shared, so swapping axes on the view cannot
corrupt the original's own metadata.

## Slice

Narrows one axis to `[start, end)` in O(1), by moving `Offset` to where that axis now begins
and shortening that entry in `Shape`. Strides are untouched: the gap between neighbours along
every axis is exactly what it was.

## IsContiguous

Reports whether `Strides` are exactly the row-major strides for `Shape`, i.e. whether walking
`Data` forward from `Offset` visits the elements in index order with no gaps.

`Offset` is deliberately not part of this: a view starting partway into `Data` can still be
laid out contiguously from there. (A row range of a contiguous `[T, 576]` is the common case.)

## Reshape

Only valid on a contiguous tensor: for a transposed or strided view, the elements are not in
index order in memory, so a new shape over the same strides would address the wrong values.
Rather than silently copying, that case is an error, so the cost of a copy is always something
the caller asked for.

`Offset` is carried over, so reshaping a row-range view still points at the right rows.

## Concat

Joins tensors along axis 0: the rows of `parts[0]`, then the rows of `parts[1]`, and so on.
Every part must have the same shape after axis 0.

Each part must be contiguous (`Offset` may be anything). Then its elements are one unbroken
run of `Data` starting at `Offset`, already in row order, so joining is just copying each run
in after the previous one, with no index arithmetic per element.

That is why `blockAttend` promises a contiguous result: it is what makes this a plain append.

**Not guarded:** a non-contiguous part, or mismatched trailing shapes, produces wrong values
silently rather than panicking.

## valid

Assumes non-negative strides, so the furthest reachable address is the one with every index at
its maximum. `MatMul` uses it to turn an out-of-bounds view into a clear panic instead of a bare
slice-index error deep in the kernel.
