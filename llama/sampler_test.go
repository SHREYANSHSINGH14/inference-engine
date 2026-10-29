package llama

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// logits where token 1 is clearly best, then 2, then 0, and 3 is hopeless.
//
//	softmax at T=1 -> [0.0900, 0.6649, 0.2446, 0.0006]
func samplerLogits(t *testing.T) *Tensor {
	t.Helper()
	logits, err := FromSlice([]float32{0, 2, 1, -5}, 1, 4)
	if !assert.NoError(t, err, "Failed to create logits") {
		t.FailNow()
	}
	return logits
}

// Temperature 0 is greedy: always the argmax, never the RNG.
func TestSamplerGreedyAtZeroTemperature(t *testing.T) {
	logits := samplerLogits(t)
	s := NewSampler(0, 0, 1)

	for i := 0; i < 20; i++ {
		assert.Equal(t, 1, s.Sample(logits), "token 1 has the highest logit")
	}
}

// Negative temperature would be a division by a negative number, so it falls into
// the same greedy branch rather than producing an inverted distribution.
func TestSamplerNegativeTemperatureIsGreedy(t *testing.T) {
	logits := samplerLogits(t)
	s := NewSampler(-1, 0, 1)

	assert.Equal(t, 1, s.Sample(logits), "greedy, not inverted")
}

// Same seed, same draws. This is what makes a sampled run reproducible enough to
// diff against a reference.
func TestSamplerIsReproducible(t *testing.T) {
	logits := samplerLogits(t)

	first := make([]int, 30)
	a := NewSampler(1.0, 0, 42)
	for i := range first {
		first[i] = a.Sample(logits)
	}

	second := make([]int, 30)
	b := NewSampler(1.0, 0, 42)
	for i := range second {
		second[i] = b.Sample(logits)
	}

	assert.Equal(t, first, second, "same seed produces the same sequence")
}

func TestSamplerDifferentSeedsDiffer(t *testing.T) {
	logits := samplerLogits(t)

	a := NewSampler(1.0, 0, 1)
	b := NewSampler(1.0, 0, 2)

	first := make([]int, 30)
	second := make([]int, 30)
	for i := 0; i < 30; i++ {
		first[i] = a.Sample(logits)
		second[i] = b.Sample(logits)
	}

	assert.NotEqual(t, first, second, "different seeds should diverge")
}

// Over many draws the frequencies should follow the probabilities: token 1 most
// often, then 2, then 0, and token 3 essentially never.
func TestSamplerFollowsTheDistribution(t *testing.T) {
	logits := samplerLogits(t)
	s := NewSampler(1.0, 0, 7)

	counts := make([]int, 4)
	const n = 10000
	for i := 0; i < n; i++ {
		counts[s.Sample(logits)]++
	}

	assert.Greater(t, counts[1], counts[2], "token 1 beats token 2")
	assert.Greater(t, counts[2], counts[0], "token 2 beats token 0")
	assert.Greater(t, counts[0], counts[3], "token 0 beats token 3")

	// Roughly 0.6649 of 10000, with room for sampling noise.
	assert.InDelta(t, 6649, counts[1], 300, "token 1's share tracks its probability")
}

// Lower temperature sharpens: the top token should be picked more often than at
// temperature 1.
func TestSamplerLowTemperatureSharpens(t *testing.T) {
	logits := samplerLogits(t)

	count := func(temp float64) int {
		s := NewSampler(temp, 0, 7)
		c := 0
		for i := 0; i < 5000; i++ {
			if s.Sample(logits) == 1 {
				c++
			}
		}
		return c
	}

	assert.Greater(t, count(0.3), count(1.0), "T=0.3 is more decisive than T=1")
	assert.Greater(t, count(1.0), count(5.0), "T=1 is more decisive than T=5")
}

// TopK 1 is greedy by another route: only the best token is a candidate.
func TestSamplerTopKOneIsGreedy(t *testing.T) {
	logits := samplerLogits(t)
	s := NewSampler(5.0, 1, 3) // high temperature, but only one candidate

	for i := 0; i < 20; i++ {
		assert.Equal(t, 1, s.Sample(logits), "nothing else is in the running")
	}
}

// TopK excludes the tail outright, no matter how high the temperature goes.
func TestSamplerTopKExcludesTail(t *testing.T) {
	logits := samplerLogits(t)
	s := NewSampler(100.0, 2, 11) // flat distribution, but only 2 candidates

	counts := make([]int, 4)
	for i := 0; i < 2000; i++ {
		counts[s.Sample(logits)]++
	}

	assert.Zero(t, counts[0], "token 0 is third best, outside the top 2")
	assert.Zero(t, counts[3], "token 3 is worst, outside the top 2")
	assert.Greater(t, counts[1], 0, "token 1 is in")
	assert.Greater(t, counts[2], 0, "token 2 is in, and a flat T gives it real weight")
}

// TopK larger than the vocabulary is the same as no restriction.
func TestSamplerTopKBeyondVocab(t *testing.T) {
	logits := samplerLogits(t)
	s := NewSampler(1.0, 999, 5)

	counts := make([]int, 4)
	for i := 0; i < 5000; i++ {
		counts[s.Sample(logits)]++
	}

	assert.Greater(t, counts[0], 0, "no restriction, so the third token still appears")
}

func TestSamplerRejectsMultipleRows(t *testing.T) {
	logits, err := FromSlice([]float32{0, 2, 1, -5, 0, 1, 2, 3}, 2, 4)
	if !assert.NoError(t, err, "Failed to create logits") {
		return
	}
	s := NewSampler(1.0, 0, 1)

	assert.Panics(t, func() { s.Sample(logits) }, "two rows, no single answer")
}
