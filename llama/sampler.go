package llama

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
)

// Sampler turns a row of logits into a token ID.
//
// This is where temperature belongs. It is a transformation of the logits before
// they become probabilities, which is a policy decision about how adventurous
// generation should be -- not part of softmax, and meaningless to argMax, where
// dividing every score by the same positive constant cannot change which is largest.
//
// Greedy decoding is the Temperature == 0 case rather than a separate code path, so
// the caller has one knob instead of two.
type Sampler struct {
	// Temperature scales the logits by 1/Temperature before softmax. Below 1 sharpens
	// the distribution toward the top token, above 1 flattens it. Zero or less means
	// pure greedy -- take the argmax and never consult the RNG, which keeps runs
	// reproducible for diffing against a reference.
	Temperature float64

	// TopK restricts the draw to the K highest-scoring tokens. 0 means the whole
	// vocabulary.
	//
	// Without it, temperature sampling eventually draws from the tail: SmolLM2 has
	// 49,152 tokens, and even at a probability of 1e-6 each, the combined tail is
	// large enough to be picked regularly. One absurd token derails everything after
	// it, because the model conditions on its own output.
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
//
// Seven steps, numbered in the body:
//
//  1. take the raw logits -- scores, not probabilities
//  2. attach IDs, because the sort reorders them
//  3. top-k: cut the tail, before any exponentiating
//  4. subtract the max, divide by temperature
//  5. exp each survivor and total them
//  6. normalize -- skipped, see the note there
//  7. walk the cumulative bands against a uniform draw
func (s *Sampler) Sample(logits *Tensor) int {
	if logits.Rank() != 2 || logits.Shape[0] != 1 {
		panic(fmt.Sprintf("Sample: logits must be a single row [1, vocab], got shape %v", logits.Shape))
	}

	// Greedy short-circuit: at Temperature 0 the leader's band would be exactly 1.0,
	// so every draw returns it anyway -- and 1/0 is not computable. Skips steps 2-7
	// entirely, and never touches the RNG, which is what keeps greedy reproducible.
	if s.Temperature <= 0 {
		return argMax(logits)
	}

	size := logits.Shape[1]

	// 1 & 2. Pull the row out with its IDs attached. The ID has to travel with the
	// score, because after the sort in step 3 a slot's position no longer says which
	// token it is.
	type scored struct {
		id    int
		logit float64
	}
	cand := make([]scored, size)
	for i := 0; i < size; i++ {
		cand[i] = scored{id: i, logit: float64(logits.At(0, i))}
	}

	// 3. Top-k. Cutting here, BEFORE the exponential, does two things: exp() runs k
	// times instead of 49,152, and whatever survives renormalizes to sum to 1 on its
	// own, so no separate renormalization is needed. Tokens cut here are not
	// improbable, they are unreachable.
	//
	// Only sort when top-k actually restricts something -- a full sort is pointless
	// when nothing is being cut.
	if s.TopK > 0 && s.TopK < size {
		sort.Slice(cand, func(a, b int) bool { return cand[a].logit > cand[b].logit })
		cand = cand[:s.TopK]
	}

	// 4a. Find the max, to subtract it next. Same overflow guard as everywhere else:
	// exp() of a large logit is +Inf, and Inf/Inf is NaN.
	maxLogit := cand[0].logit
	for _, c := range cand[1:] {
		if c.logit > maxLogit {
			maxLogit = c.logit
		}
	}

	// 4b & 5. Subtract the max, divide by temperature, exponentiate, and total.
	//
	// Temperature acts on the GAPS between logits: spacing of 0,-1,-2 divided by 0.8
	// becomes 0,-1.25,-2.5. Wider gaps after exp mean a more peaked distribution.
	//
	// After the max subtraction the largest term is exactly exp(0) = 1, so sum is
	// always in [1, len(cand)] -- never 1 except degenerately. A sum below 1 would
	// mean the subtraction is broken.
	var sum float64
	probs := make([]float64, len(cand))
	for i, c := range cand {
		probs[i] = math.Exp((c.logit - maxLogit) / s.Temperature)
		sum += probs[i]
	}

	// 6. Normalizing to probs[i]/sum is SKIPPED. Scaling the target by sum below is
	// the same comparison as dividing every probability by it:
	//
	//	acc/sum >= u   is   acc >= u*sum
	//
	// One multiply instead of len(cand) divides.
	//
	// 7. Each token owns a band of [0, sum) whose WIDTH is its probability, so a
	// uniform draw lands in a band exactly as often as that band is wide. The loop
	// just finds which band contains the point -- inverse transform sampling.
	target := s.rng.Float64() * sum
	acc := 0.0
	for i, p := range probs {
		acc += p
		if acc >= target {
			return cand[i].id
		}
	}

	// Only reachable if floating-point rounding leaves acc a hair short of target
	// after the last band. Falling back to the final candidate keeps the function
	// total rather than returning a sentinel nobody checks.
	return cand[len(cand)-1].id
}
