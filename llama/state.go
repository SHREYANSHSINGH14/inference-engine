package llama

// InferenceState is per-sequence scratch space, kept out of the model on purpose.
// Details: docs/llama/config.md#inferencestate
type InferenceState struct {
	x []float32
}
