# forward.go

Details behind the doc comments in [`llama/forward.go`](../../llama/forward.go): token IDs in,
next token IDs out.

## Forward

One pass, not a generation loop. The first call takes the whole prompt; every call after that
takes just the one new token, because the KV cache already holds the rest. The caller owns the
loop and decides when to stop, which keeps this a single testable step and keeps printing out of
the engine.

`cache` is the sequence's own state: every earlier token's keys and values, and so the position
this pass starts at. It is a parameter rather than a field so the model stays shared and
read-only: two sequences are two caches against one model. Forward writes this pass's tokens into
it and advances it.

The sampler is a parameter rather than a field because which token to pick is the caller's
policy, not the model's. Greedy is a Sampler with Temperature 0.

**A batch of one.** `Forward` just calls `ForwardBatch` with a single request. The
single-session path and the batched path are the same code, so there is nothing for them to
disagree about.

## BatchRequest

One session's share of a batched pass: the tokens to feed it this step and the cache they extend.

`NeedsLogits` is false for a chunk of a prompt that has more chunks still to come. Such a chunk
only has to leave its keys and values in the cache; nobody samples from it, so it skips the
classifier. `Sampler` is only read when `NeedsLogits` is set.

Each cache may appear in at most one request per batch (see
[infer.md#segment](infer.md#segment)).

## ForwardBatch

Runs one pass over several sessions at once and returns, for each request in order, the next
token ID, or -1 for a request with `NeedsLogits` false.

The requests' tokens are packed into one `x`, back to back, so every weight matrix is read once
for all of them. Decode is memory-bound, so that shared read is the whole gain: k sessions cost
about what one does until the batch gets large.

**Only the last row of each sampled request goes to the classifier.** Row `r` predicts what
follows token `r`, so every earlier row predicts a token that is already known. And the
classifier is 49152 × 576, about 8× the work of a whole decoder layer per row. The chosen rows
are gathered into one `[k, dim]` so the classifier is read once for all of them, the same reason
`x` is packed.

**Per-session sampling.** Each request samples from its own row with its own sampler:
temperature and top-k are per-session policy, and each sampler's RNG is that session's stream.

## embedTokens

A lookup, not a matmul: row `token` of the `[vocab_size, dim]` table is that token's starting
vector.

## logits

One row of scores per row of `x`. Picking a token from them is the sampler's job, and choosing
**which** rows to score is the caller's: pass only the rows that will be sampled.

The classifier is the embedding table transposed, because `tie_word_embeddings` is true for this
model: the same weights that turn an ID into a vector turn a vector back into per-ID scores.
`.T()` is a view, so nothing is copied.
