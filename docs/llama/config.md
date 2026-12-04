# config.go

Details behind the doc comments in [`llama/config.go`](../../llama/config.go).

## Config

Mirrors the fields of `SmolLM2-135M/config.json` that the engine actually needs. The
training-only leftovers in that file (`attention_dropout`, `initializer_range`,
`pretraining_tp`) and the pure metadata (`model_type`, `is_llama_config`,
`transformers_version`, `use_cache`) are deliberately absent: unmarshalling ignores JSON keys
with no matching field.

Each field comment gives the value this model ships with, so the struct doubles as a reference
for the numbers you should expect after loading.

**`Architectures`** is kept so loading can refuse a model this engine wasn't written for.

## InferenceState

(in `state.go`) Per-sequence scratch space for a forward pass. Deliberately not part of the
model: weights are shared and read-only, this is not.
