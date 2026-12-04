# model.go

Details behind the doc comments in [`llama/model.go`](../../llama/model.go).

## DefaultMaxSeqLen

`Config.MaxSeqLen` is 8192, which would be 377 MB of cache per sequence on top of the 540 MB of
weights. 512 is the default the CLI uses instead.

## LlamaForCausalLM

**`weights`** holds every tensor in the checkpoint, decoded to float32 and keyed by its
safetensors name. It is read once at construction and never written to again, so the forward
pass does no file I/O and several requests can share one model.

This is the interim home. The real destination is typed Model/Layer structs with the nine
weights per layer as fields, so the hot loop does no map lookup by name. It stays a map for now
because the names are what the forward pass already reaches for.

**Deliberately no KV cache here.** The model is weights only, read-only after load, so one model
can serve any number of sequences. Each sequence owns its own `*KVCache` and passes it into
`Forward` / `ForwardBatch`.

## weight

The two-value map lookup matters: a missing key would otherwise hand back a nil `*Tensor` and
the failure would surface somewhere else entirely. A typo in a key builder lands here instead.

## hydrateWeights

272 tensors: 269 MB of bf16 on disk becomes roughly 540 MB of float32 in memory. Fine for a
135M model; a large one would mmap the file and convert inside the kernels instead of
materializing everything.
