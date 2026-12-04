package llama

import "fmt"

// Forward runs ONE pass over tokens and returns the next token ID, chosen by s.
//
// One pass, not a generation loop. The first call takes the whole prompt; every call
// after that takes just the one new token, because the KV cache already holds the
// rest. The caller owns the loop and decides when to stop, which keeps this a single
// testable step and keeps printing out of the engine.
//
// cache is the sequence's own state: every earlier token's keys and values, and so
// the position this pass starts at. It is a parameter rather than a field so the
// model stays shared and read-only -- two sequences are two caches against one
// model. Forward writes this pass's tokens into it and advances it.
//
// The sampler is a parameter rather than a field because which token to pick is the
// caller's policy, not the model's. Greedy is a Sampler with Temperature 0.
//
// This is a batch of one: the single-session path and the batched path are the same
// code, so there is nothing for them to disagree about.
func (m *LlamaForCausalLM) Forward(cache *KVCache, tokens []int, s *Sampler) int {
	return m.ForwardBatch([]BatchRequest{{Cache: cache, Tokens: tokens, NeedsLogits: true, Sampler: s}})[0]
}

// BatchRequest is one session's share of a batched pass: the tokens to feed it this
// step and the cache they extend.
//
// NeedsLogits is false for a chunk of a prompt that has more chunks still to come.
// Such a chunk only has to leave its keys and values in the cache; nobody samples
// from it, so it skips the classifier. Sampler is only read when NeedsLogits is set.
type BatchRequest struct {
	Cache       *KVCache
	Tokens      []int
	NeedsLogits bool
	Sampler     *Sampler
}

// ForwardBatch runs ONE pass over several sessions at once and returns, for each
// request in order, the next token ID -- or -1 for a request with NeedsLogits false.
//
// The requests' tokens are packed into one x, back to back, so every weight matrix
// is read once for all of them. Decode is memory-bound, so that shared read is the
// whole gain: k sessions cost about what one does until the batch gets large.
//
// Each cache may appear in at most one request (see Segment).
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

	// Only each sampled request's LAST row goes to the classifier. Row r predicts
	// what follows token r, so every earlier row predicts a token that is already
	// known -- and the classifier is 49152 x 576, about 8x the work of a whole
	// decoder layer per row. The chosen rows are gathered into one [k, dim] so the
	// classifier is read once for all of them, the same reason x is packed.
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

	// Each request samples from its own row with its own sampler: temperature and
	// top-k are per-session policy, and each sampler's RNG is that session's stream.
	for j, i := range sampled {
		out[i] = reqs[i].Sampler.Sample(scores.Slice(0, j, j+1))
	}
	return out
}

// embedTokens turns token IDs into x [T, dim] by copying one row of the embedding
// table per token. A lookup, not a matmul: row `token` of the [vocab_size, dim]
// table is that token's starting vector.
func (m *LlamaForCausalLM) embedTokens(tokens []int) (*Tensor, error) {
	embedW := m.weight(embedTokensKey)
	embedList := make([]float32, len(tokens)*m.c.Dim)
	for i, token := range tokens {
		copy(embedList[i*m.c.Dim:(i+1)*m.c.Dim], embedW.Data[token*m.c.Dim:(token+1)*m.c.Dim])
	}
	return FromSlice(embedList, len(tokens), m.c.Dim)
}

// logits turns final hidden-state rows x [k, dim] into next-token scores,
// [k, vocab_size], one row of scores per row of x. Picking a token from them is the
// sampler's job, and choosing WHICH rows to score is the caller's: pass only the
// rows that will be sampled.
//
// The classifier is the embedding table transposed, because tie_word_embeddings is
// true for this model -- the same weights that turn an ID into a vector turn a
// vector back into per-ID scores. .T() is a view, so nothing is copied.
func (m *LlamaForCausalLM) logits(x *Tensor) (*Tensor, error) {
	if x.Rank() != 2 {
		return nil, fmt.Errorf("logits: x must be rank 2 [k, dim], got shape %v", x.Shape)
	}

	classifier := m.weight(embedTokensKey).T() // [dim, vocab_size]
	return MatMul(x, classifier), nil          // [k, vocab_size]
}
