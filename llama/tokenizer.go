package llama

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode"
)

// Tokenizer is SmolLM2's byte-level BPE (GPT-2 scheme), read from tokenizer.json.
// Details: docs/llama/tokenizer.md#tokenizer
type Tokenizer struct {
	idOf    map[string]int // byte-level token string -> ID
	tokenOf []string       // ID -> byte-level token string

	// rank of each merge "a b"; lower merges first
	rank map[string]int

	// special tokens, matched in the raw text before anything else
	special []specialToken

	runeOfByte [256]rune
	byteOfRune map[rune]byte
}

// specialToken is an added token matched verbatim before BPE.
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
// Details: docs/llama/tokenizer.md#encode
func (t *Tokenizer) Encode(text string) []int {
	var ids []int
	for len(text) > 0 {
		// stage 1: earliest special token; text before it goes through BPE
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
// Details: docs/llama/tokenizer.md#bpe
func (t *Tokenizer) bpe(piece string) []int {
	// Stage 3: one symbol per byte, spelled with the printable stand-in.
	symbols := make([]string, 0, len(piece))
	for i := 0; i < len(piece); i++ {
		symbols = append(symbols, string(t.runeOfByte[piece[i]]))
	}

	// stage 4: join the earliest-learned adjacent pair, repeat until none is a merge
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
			// tokenizer.json and this code disagree about the scheme
			panic(fmt.Sprintf("tokenizer: symbol %q not in vocabulary", s))
		}
		ids[i] = id
	}
	return ids
}

// Decode turns token IDs back into text, mapping each character back to its byte.
// Details: docs/llama/tokenizer.md#decode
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

// preTokenize splits text into the pieces BPE runs on (stage 2): digits, then GPT-2's rule.
// Details: docs/llama/tokenizer.md#pretokenize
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

// splitGPT2 applies the GPT-2 pattern by hand; first matching alternative wins.
// Details: docs/llama/tokenizer.md#splitgpt2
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

		// whitespace: \s+(?!\S), else \s+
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

// bytesToUnicode is GPT-2's byte-to-printable-character map (space -> 'Ġ').
// Details: docs/llama/tokenizer.md#bytestounicode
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
