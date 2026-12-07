# inference-engine

An LLM inference engine written from scratch in Go: no ML libraries, no cgo. It loads
a Hugging Face Llama-architecture checkpoint (safetensors) and runs the forward pass
itself: RMSNorm, RoPE, grouped-query attention with a KV cache, SwiGLU, sampling and a
byte-level BPE tokenizer. Several sessions can share each forward pass through a
continuous-batching scheduler.

It is a learning project. The target model is **SmolLM2-135M**, and the code is
written to be read: each source file in `llama/` has a matching rationale doc in
[docs/llama/](docs/llama/).

## Requirements

- **Go 1.22 or newer** (`go version`)
- **git-lfs**, or the Hugging Face CLI, to download the weights
- About **1 GB of free RAM** for the 135M model. Weights are held as float32, so a model
  needs roughly 4 bytes per parameter.

## 1. Get the code

```sh
git clone git@github.com:SHREYANSHSINGH14/inference-engine.git
cd inference-engine
```

## 2. Download the models

The weights are not in the repo. Download them into the repo root, with these exact
folder names, so the CLI finds them without flags.

The **base** model is used for plain text completion, and the **Instruct** model is used
for chat.

Option A: git + git-lfs

```sh
git lfs install
git clone https://huggingface.co/HuggingFaceTB/SmolLM2-135M
git clone https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
```

Option B: Hugging Face CLI (`pip install -U huggingface_hub`)

```sh
huggingface-cli download HuggingFaceTB/SmolLM2-135M          --local-dir SmolLM2-135M
huggingface-cli download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir SmolLM2-135M-Instruct
```

The engine reads three files from each folder: `config.json`, `model.safetensors`
and `tokenizer.json`. Check that `model.safetensors` is about 269 MB. A file of a few
hundred bytes is an LFS pointer, which means git-lfs was not installed when you cloned.

Your layout should now be:

```
inference-engine/
├── cmd/llama/
├── llama/
├── SmolLM2-135M/            config.json, model.safetensors, tokenizer.json, ...
└── SmolLM2-135M-Instruct/   config.json, model.safetensors, tokenizer.json, ...
```

## 3. Chat

```sh
go run ./cmd/llama -chat
```

This loads `SmolLM2-135M-Instruct` and opens a prompt:

```
you> What is the capital of France?
bot> The capital of France is Paris.
     [7 tokens in 15.3s, context 44/512]
```

That is on a 4-core laptop CPU: expect roughly 1 token per second for one session.

| Input | What it does |
|---|---|
| a line of text + Enter | send a message |
| `"""` on its own line, then text, then `"""` | send a multi-line message, for example a paste |
| `/reset` | forget the conversation and start over |
| `/exit` or Ctrl-D | quit |

Useful flags in chat:

```sh
go run ./cmd/llama -chat -temp 0            # greedy: same answer every time
go run ./cmd/llama -chat -max 400 -ctx 2048 # longer replies, longer memory
```

The session keeps the whole conversation in its KV cache, up to `-ctx` tokens. When a
new message no longer fits, the chat starts a fresh conversation and tells you.

To build a binary instead of using `go run`, give it a name other than `llama`: that
name clashes with the `llama/` source directory.

```sh
go build -o llama-engine ./cmd/llama
./llama-engine -chat
```

## 4. Other modes

**Several prompts at once (batched).** Put one prompt per line in a file. Each prompt
runs in its own session, and they all share the same forward passes:

```sh
printf 'The capital of France is\ndef fibonacci(n):\nOnce upon a time,\n' > prompts.txt
go run ./cmd/llama -prompts prompts.txt -temp 0 -max 30
```

**One-shot completion from token IDs.** This uses the base model and runs on raw token
IDs, not text:

```sh
go run ./cmd/llama -tokens 12809,936,19556 -temp 0 -max 40
```

### All flags

| Flag | Default | Meaning |
|---|---|---|
| `-chat` | off | interactive chat (switches the defaults to the Instruct model, `-temp 0.2`, `-max 200`) |
| `-prompts FILE` | | run every line of FILE as its own session, batched |
| `-tokens IDS` | `12809,936` | comma-separated token IDs for one-shot mode |
| `-model DIR` | `SmolLM2-135M` | model folder |
| `-temp T` | `6` | sampling temperature; `0` is greedy and reproducible |
| `-topk K` | `40` | sample only from the K most likely tokens; `0` means the whole vocabulary |
| `-seed N` | `1` | RNG seed for sampling |
| `-max N` | `40` | most tokens to generate |
| `-ctx N` | `512` | context size per session, in tokens (about 47 KB of cache per token) |
| `-budget N` | `32` | most tokens one forward pass may hold across all sessions |
| `-config` | off | print the parsed model config |

## 5. Check it works

```sh
go test ./llama/              # unit tests: tensor ops, kernels, KV cache, sampler
scripts/check_batch.sh        # batched output must equal each prompt run alone (~5 min)
RACE=1 scripts/check_batch.sh # same check, built with the race detector (much slower)
```

## Supported models

"Same architecture" (`LlamaForCausalLM`) is necessary but not enough. The engine also
assumes these things about a checkpoint. A model that breaks any of them will either
refuse to load or produce wrong text:

| Requirement | Why |
|---|---|
| `architectures: ["LlamaForCausalLM"]` | the forward pass is hand-written for Llama |
| weights stored as **BF16** | the loader decodes BF16 only; F16 and F32 are rejected |
| a single `model.safetensors` | sharded checkpoints (`model-00001-of-0000N`) are not read |
| `tie_word_embeddings: true` | the classifier reuses the embedding table; a separate `lm_head` is ignored, so an untied model gives nonsense |
| no `rope_scaling` | plain RoPE only (Llama 3.1/3.2 use llama3 scaling) |
| `head_dim = hidden_size / num_attention_heads` | an explicit, different `head_dim` is not read |
| no attention bias, `silu` activation | bias tensors and other activations are not implemented |
| a single integer `eos_token_id` | a list of EOS IDs fails to parse |
| byte-level BPE tokenizer with SmolLM's pre-tokenizer | other pre-tokenizer rules encode text differently |
| ChatML template (`<\|im_start\|>`) | for `-chat` only: the template and system prompt are hard-coded |

| Model | Status |
|---|---|
| SmolLM2-135M | **tested** |
| SmolLM2-135M-Instruct | **tested**, in chat |
| SmolLM2-360M, SmolLM2-360M-Instruct | same family: expected to work, **not tested** (~1.5 GB RAM) |
| SmolLM2-1.7B, SmolLM2-1.7B-Instruct | same family: expected to work if its checkpoint is one BF16 file, **not tested** (~7 GB RAM, very slow on CPU) |
| TinyLlama-1.1B | **no**: untied `lm_head`, SentencePiece-style tokenizer |
| Llama 2 / Llama 3.x | **no**: untied heads or `rope_scaling`, sharded weights, different tokenizers |

To try another model, point `-model` at its folder and compare a greedy run (`-temp 0`)
against Hugging Face transformers before trusting the output.

## Repo layout

```
cmd/llama/      CLI: one-shot, -chat and -prompts modes
llama/          the engine: tensors, kernels, model loading, forward pass,
                KV cache, sessions, sampler, tokenizer, scheduler
docs/llama/     why each function is written the way it is, one doc per source file
docs/           shape-journey.md (how attention and the KV cache evolved), benchmarks.md
scripts/        check_batch.sh
simpleengine/   an earlier, separate project: an ONNX graph interpreter
```
