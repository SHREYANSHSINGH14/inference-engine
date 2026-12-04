# sampler.go

Details behind the doc comments in [`llama/sampler.go`](../../llama/sampler.go).

## Sampler

This is where temperature belongs. It is a transformation of the logits before they become
probabilities, which is a policy decision about how adventurous generation should be: not part
of softmax, and meaningless to argMax, where dividing every score by the same positive constant
cannot change which is largest.

Greedy decoding is the `Temperature == 0` case rather than a separate code path, so the caller
has one knob instead of two.

**Temperature** scales the logits by `1/Temperature` before softmax. Below 1 sharpens the
distribution toward the top token, above 1 flattens it. Zero or less means pure greedy: take the
argmax and never consult the RNG, which keeps runs reproducible for diffing against a reference.

**TopK** restricts the draw to the K highest-scoring tokens. 0 means the whole vocabulary.
Without it, temperature sampling eventually draws from the tail: SmolLM2 has 49,152 tokens, and
even at a probability of 1e-6 each, the combined tail is large enough to be picked regularly.
One absurd token derails everything after it, because the model conditions on its own output.

In a batch, each session has its own `Sampler`: temperature and top-k are per-session policy,
and each RNG is that session's stream.

## Sample

Seven steps, numbered in the body:

1. take the raw logits (scores, not probabilities)
2. attach IDs, because the sort reorders them
3. top-k: cut the tail, before any exponentiating
4. subtract the max, divide by temperature
5. exp each survivor and total them
6. normalize: skipped, see below
7. walk the cumulative bands against a uniform draw

**Greedy short-circuit.** At Temperature 0 the leader's band would be exactly 1.0, so every draw
returns it anyway, and 1/0 is not computable. Skips steps 2-7 entirely and never touches the
RNG, which is what keeps greedy reproducible.

**Steps 1 & 2.** The ID has to travel with the score, because after the sort in step 3 a slot's
position no longer says which token it is.

**Step 3, top-k.** Cutting here, **before** the exponential, does two things: `exp()` runs k
times instead of 49,152, and whatever survives renormalizes to sum to 1 on its own, so no
separate renormalization is needed. Tokens cut here are not improbable, they are unreachable.
Only sort when top-k actually restricts something: a full sort is pointless when nothing is
being cut.

**Step 4a, the max.** Same overflow guard as everywhere else: `exp()` of a large logit is +Inf,
and Inf/Inf is NaN.

**Steps 4b & 5.** Temperature acts on the **gaps** between logits: spacing of 0, -1, -2 divided
by 0.8 becomes 0, -1.25, -2.5. Wider gaps after exp mean a more peaked distribution.

After the max subtraction the largest term is exactly `exp(0) = 1`, so `sum` is always in
`[1, len(cand)]`. A sum below 1 would mean the subtraction is broken.

**Step 6, skipped.** Normalizing to `probs[i]/sum` is unnecessary. Scaling the target by `sum` is
the same comparison as dividing every probability by it:

```
acc/sum >= u   is   acc >= u*sum
```

One multiply instead of `len(cand)` divides.

**Step 7.** Each token owns a band of `[0, sum)` whose **width** is its probability, so a
uniform draw lands in a band exactly as often as that band is wide. The loop just finds which
band contains the point: inverse transform sampling.

**The fallback return** is only reachable if floating-point rounding leaves `acc` a hair short
of `target` after the last band. Falling back to the final candidate keeps the function total
rather than returning a sentinel nobody checks.
