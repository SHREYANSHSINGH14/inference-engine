package llama

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode"
)

// Tokenizer converts between text and token IDs for SmolLM2: byte-level BPE, the
// same scheme as GPT-2, read from the model's tokenizer.json.
//
// Encoding runs in four stages, each matching one part of tokenizer.json:
//
//  1. special tokens  ("added_tokens")   <|im_start|> etc. are cut out first and
//     map straight to their IDs; they never go through BPE.
//  2. pre-tokenize    ("pre_tokenizer")  split the rest into pieces: every digit
//     alone, then GPT-2's word/number/punctuation/space rule. BPE never merges
//     across a piece boundary.
//  3. byte mapping                       each UTF-8 byte of a piece becomes one
//     printable character (a space becomes 'Ġ'), so every piece is spelled from
//     the 256 base symbols in the vocabulary.
//  4. BPE             ("model.merges")   repeatedly join the adjacent pair with the
//     lowest merge rank, then look the final symbols up in the vocabulary.
//
// Decoding is stages 3 and 1 in reverse: look each ID up and map the characters
// back to bytes.
type Tokenizer struct {
	idOf    map[string]int // byte-level token string -> ID
	tokenOf []string       // ID -> byte-level token string

	// rank of each merge "a b"; lower merges first, because the merges are listed
	// in the order training learned them, most frequent first
	rank map[string]int

	// special tokens, matched in the raw text before anything else
	special []specialToken

	runeOfByte [256]rune
	byteOfRune map[rune]byte
}

type specialToken struct {
	content string
	id      int
}

// LoadTokenizer reads tokenizer.json from modelDir.
func LoadTokenizer(modelDir string) (*Tokenizer, error) {
	raw, err := os.ReadFile(filepath.Join(modelDir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}

	var file struct {
		AddedTokens []struct {
			ID      int    `json:"id"`
			Content string `json:"content"`
		} `json:"added_tokens"`
		Model struct {
			Type   string         `json:"type"`
			Vocab  map[string]int `json:"vocab"`
			Merges []string       `json:"merges"`
		} `json:"model"`
	}
	if err := json.Unmarshal(raw, &file); err != nil {
		return nil, fmt.Errorf("tokenizer.json: %w", err)
	}
	if file.Model.Type != "BPE" {
		return nil, fmt.Errorf("tokenizer.json: model type %q, only BPE is supported", file.Model.Type)
	}

	t := &Tokenizer{
		idOf:       file.Model.Vocab,
		tokenOf:    make([]string, len(file.Model.Vocab)),
		rank:       make(map[string]int, len(file.Model.Merges)),
		byteOfRune: make(map[rune]byte, 256),
	}
	for s, id := range file.Model.Vocab {
		if id < 0 || id >= len(t.tokenOf) {
			return nil, fmt.Errorf("tokenizer.json: id %d for %q outside [0, %d)", id, s, len(t.tokenOf))
		}
		t.tokenOf[id] = s
	}
	for i, m := range file.Model.Merges {
		t.rank[m] = i
	}
	for _, a := range file.AddedTokens {
		t.special = append(t.special, specialToken{content: a.Content, id: a.ID})
	}

	t.runeOfByte = bytesToUnicode()
	for b, r := range t.runeOfByte {
		t.byteOfRune[r] = byte(b)
	}
	return t, nil
}

// TokenID returns the ID of a token given in its text form, such as "<|im_end|>".
func (t *Tokenizer) TokenID(s string) (int, bool) {
	id, ok := t.idOf[s]
	return id, ok
}

// Encode turns text into token IDs.
func (t *Tokenizer) Encode(text string) []int {
	var ids []int
	for len(text) > 0 {
		// Stage 1: find the earliest special token. Everything before it is ordinary
		// text; the token itself is one ID.
		at, sp := len(text), -1
		for i, s := range t.special {
			if j := strings.Index(text, s.content); j >= 0 && j < at {
				at, sp = j, i
			}
		}

		for _, piece := range preTokenize(text[:at]) {
			ids = append(ids, t.bpe(piece)...)
		}
		if sp < 0 {
			break
		}
		ids = append(ids, t.special[sp].id)
		text = text[at+len(t.special[sp].content):]
	}
	return ids
}

// bpe encodes one pre-tokenized piece (stages 3 and 4).
func (t *Tokenizer) bpe(piece string) []int {
	// Stage 3: one symbol per byte, spelled with the printable stand-in.
	symbols := make([]string, 0, len(piece))
	for i := 0; i < len(piece); i++ {
		symbols = append(symbols, string(t.runeOfByte[piece[i]]))
	}

	// Stage 4: find the adjacent pair that was learned earliest, join every
	// occurrence of it, and repeat until no adjacent pair is a known merge.
	for len(symbols) > 1 {
		best, bestRank := "", -1
		for i := 0; i+1 < len(symbols); i++ {
			pair := symbols[i] + " " + symbols[i+1]
			if r, ok := t.rank[pair]; ok && (bestRank < 0 || r < bestRank) {
				best, bestRank = pair, r
			}
		}
		if bestRank < 0 {
			break
		}

		left, right, _ := strings.Cut(best, " ")
		merged := symbols[:0:0]
		for i := 0; i < len(symbols); i++ {
			if i+1 < len(symbols) && symbols[i] == left && symbols[i+1] == right {
				merged = append(merged, left+right)
				i++
			} else {
				merged = append(merged, symbols[i])
			}
		}
		symbols = merged
	}

	ids := make([]int, len(symbols))
	for i, s := range symbols {
		id, ok := t.idOf[s]
		if !ok {
			// Every single byte is in the vocabulary and every merge result is too,
			// so this means tokenizer.json and this code disagree about the scheme.
			panic(fmt.Sprintf("tokenizer: symbol %q not in vocabulary", s))
		}
		ids[i] = id
	}
	return ids
}

// Decode turns token IDs back into text: look each one up, then map every
// character back to the byte it stands for. No separator is inserted -- spaces are
// already inside the tokens, as 'Ġ'.
func (t *Tokenizer) Decode(ids []int) string {
	var out []byte
	for _, id := range ids {
		if id < 0 || id >= len(t.tokenOf) {
			continue
		}
		for _, r := range t.tokenOf[id] {
			if b, ok := t.byteOfRune[r]; ok {
				out = append(out, b)
			}
		}
	}
	return string(out)
}

// preTokenize splits text into the pieces BPE runs on (stage 2). Two rules, in the
// order tokenizer.json lists them:
//
//  1. Digits, individual_digits: every digit is its own piece, so "2024" can never
//     become one token -- numbers are always spelled digit by digit.
//  2. ByteLevel with GPT-2's pattern, on each piece from rule 1:
//     's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//     Go's regexp has no lookahead, so it is written out by hand in splitGPT2.
func preTokenize(text string) []string {
	var pieces []string
	start := 0
	for i, r := range text {
		if unicode.IsNumber(r) {
			if start < i {
				pieces = append(pieces, splitGPT2(text[start:i])...)
			}
			pieces = append(pieces, string(r))
			start = i + len(string(r))
		}
	}
	if start < len(text) {
		pieces = append(pieces, splitGPT2(text[start:])...)
	}
	return pieces
}

// splitGPT2 applies the GPT-2 pattern. At each position the alternatives are tried
// in order and the first match wins, exactly as the regex would.
func splitGPT2(s string) []string {
	rs := []rune(s)
	var out []string

	isL := unicode.IsLetter
	isN := unicode.IsNumber
	isS := unicode.IsSpace
	isOther := func(r rune) bool { return !isS(r) && !isL(r) && !isN(r) }

	// run returns the end of the run of class-matching runes starting at i.
	run := func(i int, class func(rune) bool) int {
		for i < len(rs) && class(rs[i]) {
			i++
		}
		return i
	}

	for i := 0; i < len(rs); {
		// 's 't 're 've 'm 'll 'd
		if rs[i] == '\'' {
			if n := contraction(rs[i+1:]); n > 0 {
				out = append(out, string(rs[i:i+1+n]))
				i += 1 + n
				continue
			}
		}

		// ' ?\p{L}+', ' ?\p{N}+', ' ?[^\s\p{L}\p{N}]+': a word, number or
		// punctuation run, with at most one space glued to its front.
		j := i
		if rs[i] == ' ' {
			j = i + 1
		}
		if end, ok := matchClass(rs, j, isL, isN, isOther, run); ok {
			out = append(out, string(rs[i:end]))
			i = end
			continue
		}

		// Whitespace. '\s+(?!\S)': the longest run not followed by a non-space,
		// which means stopping one short so the last space can join the next word.
		// If that leaves nothing (a single space before a word), '\s+' takes it.
		end := run(i, isS)
		if end < len(rs) && end-i > 1 {
			end--
		}
		out = append(out, string(rs[i:end]))
		i = end
	}
	return out
}

// matchClass matches one of \p{L}+, \p{N}+ or [^\s\p{L}\p{N}]+ at j, in that order.
func matchClass(rs []rune, j int, isL, isN, isOther func(rune) bool, run func(int, func(rune) bool) int) (int, bool) {
	if j >= len(rs) {
		return 0, false
	}
	for _, class := range []func(rune) bool{isL, isN, isOther} {
		if class(rs[j]) {
			return run(j, class), true
		}
	}
	return 0, false
}

// contraction reports how many runes after an apostrophe form one of GPT-2's
// contractions, or 0.
func contraction(rs []rune) int {
	for _, c := range []string{"re", "ve", "ll", "s", "t", "m", "d"} {
		cr := []rune(c)
		if len(rs) >= len(cr) && string(rs[:len(cr)]) == c {
			return len(cr)
		}
	}
	return 0
}

// bytesToUnicode is GPT-2's byte-to-character map. The 188 bytes that are already
// printable map to themselves; the other 68 (control characters, space, and a few
// more) are moved up to codepoints 256..323, so every token in the vocabulary is
// made of visible characters. That is why a space shows up as 'Ġ' (256+32).
func bytesToUnicode() [256]rune {
	var m [256]rune
	printable := func(b int) bool {
		return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
	}
	next := 0
	for b := 0; b < 256; b++ {
		if printable(b) {
			m[b] = rune(b)
		} else {
			m[b] = rune(256 + next)
			next++
		}
	}
	return m
}
