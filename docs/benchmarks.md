# Benchmarks

Wall-clock numbers per tagged version, so any two versions can be compared on the
same machine with the same prompts. Why the numbers are what they are:
[shape-journey.md, section 6](shape-journey.md#6-speed-per-head-vs-batched).

## Machine

| | |
|---|---|
| CPU | Intel Core i7-10610U @ 1.80 GHz, 4 cores / 8 threads |
| cache | L2 256 KB per core (1 MiB total), L3 8 MiB |
| RAM | 31 GiB |
| Go | 1.22.5 linux/amd64 |

Laptop CPU with frequency scaling, so expect a few percent of noise between runs.
Run each benchmark at least twice and compare runs from the same sitting.

## Versions

| tag | what changed |
|---|---|
| `v0.1-per-head-attention` | first working engine: one matmul per query head, packed `[maxT, 2·kvDim]` KV cache |
| `v0.2-batched-attention` | head-major KV cache, token-first batched attention (`BatchedMatMul`), GQA heads as matrix rows |

## Results

All greedy (`-temp 0`), so both versions do identical work.

| benchmark | `v0.1-per-head-attention` | `v0.2-batched-attention` |
|---|---|---|
| **A. decode**: 1-token prompt, 60 new | 44.39 s, 44.77 s → **740, 746 ms/tok** | 43.22 s, 43.90 s → **720, 732 ms/tok** |
| **B. short prompt**: 40-token prompt, 15 new | 18.16 s | 17.95 s |
| **C. prefill**: 438-token prompt, 1 new | **79.2 s** | **73.2 s** |
| **D. prefill + decode**: 438-token prompt, 11 new | 85.6 s | 85.9 s |
| greedy token IDs (B) | — | identical to v0.1 |

Same within noise. D minus C would be 10 decode steps at ~478 context, but C's run-to-run
noise (several seconds) is as large as the difference, so A is the decode number to
trust.

Not a valid data point: a run of the batched version **before** the fixes gave
`2.25 s/tok` on the long prompt. It attended to 3 keys instead of up to 478 (bug 7 in
shape-journey section 5), so it skipped most of the attention work.

## How to reproduce

Build any tag into its own binary without touching your working tree:

```sh
TAG=v0.1-per-head-attention
git worktree add /tmp/ie-$TAG $TAG
(cd /tmp/ie-$TAG && go build -o /tmp/llama-$TAG ./cmd/llama)
git worktree remove /tmp/ie-$TAG
```

Then run from `cmd/llama/` (the default `-model` path is relative to the repo):

```sh
B=/tmp/llama-$TAG
P=$(cat ../../docs/bench/prompt-438.txt)

# A. decode
$B -tokens 504 -max 60 -temp 0 | grep generated
# B. short prompt
$B -tokens "$(echo $P | cut -d, -f1-40)" -max 15 -temp 0 | grep -E "all ids|generated"
# C. prefill
$B -tokens "$P" -max 1 -temp 0 | grep generated
# D. prefill + decode
$B -tokens "$P" -max 11 -temp 0 | grep generated
```

`docs/bench/prompt-438.txt` is the 438-token "history of computing" prompt as token
IDs. Token `504` is "The".

When you add a version: tag it, run A–D at least twice, add a column here.
