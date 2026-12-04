package llama

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
)

// Sampler turns a row of logits into a token ID; Temperature 0 is greedy.
// Details: docs/llama/sampler.md#sampler
type Sampler struct {
	// scales logits by 1/Temperature; <= 0 means greedy, no RNG
	Temperature float64

	// draw only from the K highest-scoring tokens; 0 means the whole vocabulary
	TopK int

	rng *rand.Rand
}

// NewSampler builds a sampler with a fixed seed, so a run can be reproduced.
func NewSampler(temperature float64, topK int, seed int64) *Sampler {
	return &Sampler{
		Temperature: temperature,
		TopK:        topK,
		rng:         rand.New(rand.NewSource(seed)),
	}
}

// Sample picks a token from logits, which must be a single row [1, vocab_size].
// Details: docs/llama/sampler.md#sample
func (s *Sampler) Sample(logits *Tensor) int {
	if logits.Rank() != 2 || logits.Shape[0] != 1 {
		panic(fmt.Sprintf("Sample: logits must be a single row [1, vocab], got shape %v", logits.Shape))
	}

	// greedy short-circuit: never touches the RNG
	if s.Temperature <= 0 {
		return argMax(logits)
	}

	size := logits.Shape[1]

	// 1 & 2. raw logits with their IDs attached
	type scored struct {
		id    int
		logit float64
	}
	cand := make([]scored, size)
	for i := 0; i < size; i++ {
		cand[i] = scored{id: i, logit: float64(logits.At(0, i))}
	}

	// 3. top-k, before any exp; sort only if it actually cuts
	if s.TopK > 0 && s.TopK < size {
		sort.Slice(cand, func(a, b int) bool { return cand[a].logit > cand[b].logit })
		cand = cand[:s.TopK]
	}

	// 4a. max, for the overflow guard
	maxLogit := cand[0].logit
	for _, c := range cand[1:] {
		if c.logit > maxLogit {
			maxLogit = c.logit
		}
	}

	// 4b & 5. subtract max, divide by temperature, exp, total
	var sum float64
	probs := make([]float64, len(cand))
	for i, c := range cand {
		probs[i] = math.Exp((c.logit - maxLogit) / s.Temperature)
		sum += probs[i]
	}

	// 6. normalize: skipped, target is scaled by sum instead
	// 7. inverse transform sampling over cumulative bands
	target := s.rng.Float64() * sum
	acc := 0.0
	for i, p := range probs {
		acc += p
		if acc >= target {
			return cand[i].id
		}
	}

	// float rounding fallback
	return cand[len(cand)-1].id
}
