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
func (m *LlamaForCausalLM) Forward(cache *KVCache, tokens []int, s *Sampler) int {
	x, err := m.embedTokens(tokens)
	if err != nil {
		panic(err)
	}

	x = m.Infer(cache, x)

	scores, err := m.logits(x)
	if err != nil {
		panic(err)
	}

	return s.Sample(scores)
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

// logits turns the final hidden state x [T, dim] into the next-token scores,
// [1, vocab_size]. Picking a token from them is the sampler's job.
//
// Only the LAST row matters: row r predicts what follows token r, and every row but
// the last predicts a token you already have. So the matmul is [1, dim] against the
// classifier rather than [T, dim] -- 49,152 scores instead of T times that.
//
// The classifier is the embedding table transposed, because tie_word_embeddings is
// true for this model -- the same weights that turn an ID into a vector turn a
// vector back into per-ID scores. .T() is a view, so nothing is copied.
func (m *LlamaForCausalLM) logits(x *Tensor) (*Tensor, error) {
	if x.Rank() != 2 {
		return nil, fmt.Errorf("logits: x must be rank 2 [T, dim], got shape %v", x.Shape)
	}

	classifier := m.weight(embedTokensKey).T() // [dim, vocab_size]

	last := x.Slice(0, x.Shape[0]-1, x.Shape[0]) // [1, dim]
	return MatMul(last, classifier), nil         // [1, vocab_size]
}
