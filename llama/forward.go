package llama

import "fmt"

// Forward runs ONE pass over tokens for one session and returns the next token ID.
// Details: docs/llama/forward.md#forward
func (m *LlamaForCausalLM) Forward(cache *KVCache, tokens []int, s *Sampler) int {
	return m.ForwardBatch([]BatchRequest{{Cache: cache, Tokens: tokens, NeedsLogits: true, Sampler: s}})[0]
}

// BatchRequest is one session's share of a batched pass.
// NeedsLogits is false for a prompt chunk with more chunks still to come.
// Details: docs/llama/forward.md#batchrequest
type BatchRequest struct {
	Cache       *KVCache
	Tokens      []int
	NeedsLogits bool
	Sampler     *Sampler
}

// ForwardBatch runs ONE pass over several sessions; returns a token per request, -1 if unsampled.
// Details: docs/llama/forward.md#forwardbatch
func (m *LlamaForCausalLM) ForwardBatch(reqs []BatchRequest) []int {
	var tokens []int
	segs := make([]Segment, len(reqs))
	for i, r := range reqs {
		tokens = append(tokens, r.Tokens...)
		segs[i] = Segment{Cache: r.Cache, Len: len(r.Tokens)}
	}

	x, err := m.embedTokens(tokens)
	if err != nil {
		panic(err)
	}

	x = m.Infer(segs, x)

	// gather each sampled request's LAST row into one [k, dim]
	out := make([]int, len(reqs))
	var last []*Tensor
	var sampled []int // indices into reqs, one per row of last
	end := 0
	for i, r := range reqs {
		end += len(r.Tokens)
		out[i] = -1
		if r.NeedsLogits {
			last = append(last, x.Slice(0, end-1, end))
			sampled = append(sampled, i)
		}
	}
	if len(last) == 0 {
		return out
	}

	scores, err := m.logits(Concat(last...)) // [k, vocab_size]
	if err != nil {
		panic(err)
	}

	// each request samples its own row with its own sampler
	for j, i := range sampled {
		out[i] = reqs[i].Sampler.Sample(scores.Slice(0, j, j+1))
	}
	return out
}

// embedTokens turns token IDs into x [T, dim] by copying embedding-table rows.
// Details: docs/llama/forward.md#embedtokens
func (m *LlamaForCausalLM) embedTokens(tokens []int) (*Tensor, error) {
	embedW := m.weight(embedTokensKey)
	embedList := make([]float32, len(tokens)*m.c.Dim)
	for i, token := range tokens {
		copy(embedList[i*m.c.Dim:(i+1)*m.c.Dim], embedW.Data[token*m.c.Dim:(token+1)*m.c.Dim])
	}
	return FromSlice(embedList, len(tokens), m.c.Dim)
}

// logits turns hidden-state rows x [k, dim] into scores [k, vocab_size].
// Details: docs/llama/forward.md#logits
func (m *LlamaForCausalLM) logits(x *Tensor) (*Tensor, error) {
	if x.Rank() != 2 {
		return nil, fmt.Errorf("logits: x must be rank 2 [k, dim], got shape %v", x.Shape)
	}

	classifier := m.weight(embedTokensKey).T() // [dim, vocab_size]
	return MatMul(x, classifier), nil          // [k, vocab_size]
}
