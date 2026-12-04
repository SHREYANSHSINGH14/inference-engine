# utils.go

Details behind the doc comments in [`llama/utils.go`](../../llama/utils.go).

## Safetensors keys

The key constants and `*Key(layer)` builders name the tensors of a Llama-family checkpoint in
HuggingFace layout.

Load-time only. The loader resolves each of these to a tensor exactly once and stores the result
in a struct field, so none of it runs in the token loop.

The names match `model.safetensors` verbatim, which is what lets you grep any one of them
straight into `header.json`. The per-layer builders are listed in the order `header.json` has
them.

## readTensor

One call per entry in the header map, so 272 calls for SmolLM2.

`dataStart` is where the raw-bytes section begins: 8 bytes of header length plus the header JSON
itself. `LayerHeader.DataOffsets` are relative to that point rather than to the start of the
file, so every read has to be rebased onto it.

**The bf16 widening.** bf16 is literally the top 16 bits of a float32: same sign bit, same 8-bit
exponent, mantissa truncated to 7 bits. Widening is therefore a shift, not a conversion: append
16 zero mantissa bits and the value is exact.
