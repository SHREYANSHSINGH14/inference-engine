package llama

// InferenceState is the per-sequence scratch space for a forward pass. It is
// deliberately not part of Model: weights are shared and read-only, this is not.
type InferenceState struct {
	x []float32
}
