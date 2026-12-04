# tokenizer.go

Details behind the doc comments in [`llama/tokenizer.go`](../../llama/tokenizer.go).

## Tokenizer

Converts between text and token IDs for SmolLM2: byte-level BPE, the same scheme as GPT-2, read
from the model's `tokenizer.json`.

Encoding runs in four stages, each matching one part of `tokenizer.json`:

1. **special tokens** (`added_tokens`): `<|im_start|>` etc. are cut out first and map straight
   to their IDs; they never go through BPE.
2. **pre-tokenize** (`pre_tokenizer`): split the rest into pieces: every digit alone, then
   GPT-2's word/number/punctuation/space rule. BPE never merges across a piece boundary.
3. **byte mapping**: each UTF-8 byte of a piece becomes one printable character (a space becomes
   `Ġ`), so every piece is spelled from the 256 base symbols in the vocabulary.
4. **BPE** (`model.merges`): repeatedly join the adjacent pair with the lowest merge rank, then
   look the final symbols up in the vocabulary.

Decoding is stages 3 and 1 in reverse: look each ID up and map the characters back to bytes.

**`rank`**: lower merges first, because the merges are listed in the order training learned
them, most frequent first.

## Encode

Stage 1 finds the earliest special token. Everything before it is ordinary text; the token
itself is one ID.

## bpe

Stage 3 makes one symbol per byte, spelled with the printable stand-in. Stage 4 finds the
adjacent pair that was learned earliest, joins every occurrence of it, and repeats until no
adjacent pair is a known merge.

**The panic.** Every single byte is in the vocabulary and every merge result is too, so a
symbol missing from the vocabulary means `tokenizer.json` and this code disagree about the
scheme.

## Decode

No separator is inserted: spaces are already inside the tokens, as `Ġ`.

## preTokenize

Two rules, in the order `tokenizer.json` lists them:

1. **Digits, individual_digits**: every digit is its own piece, so "2024" can never become one
   token; numbers are always spelled digit by digit.
2. **ByteLevel with GPT-2's pattern**, on each piece from rule 1:

   ```
   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
   ```

   Go's regexp has no lookahead, so it is written out by hand in `splitGPT2`.

## splitGPT2

At each position the alternatives are tried in order and the first match wins, exactly as the
regex would.

**Whitespace.** `\s+(?!\S)` is the longest run not followed by a non-space, which means
stopping one short so the last space can join the next word. If that leaves nothing (a single
space before a word), `\s+` takes it.

## bytesToUnicode

GPT-2's byte-to-character map. The 188 bytes that are already printable map to themselves; the
other 68 (control characters, space, and a few more) are moved up to codepoints 256..323, so
every token in the vocabulary is made of visible characters. That is why a space shows up as
`Ġ` (256+32).
