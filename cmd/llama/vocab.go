package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// This file is a display helper for the CLI, not a tokenizer. It only does the
// decode direction -- IDs back to text -- which is a table lookup plus undoing the
// byte-level mapping. The encode direction needs BPE merges and belongs in the
// llama package when it gets written.

// vocab maps a token ID to its stored string form, which is NOT the text: every
// raw byte was remapped to a printable codepoint so the vocabulary could live in
// JSON. 'Ġ' (U+0120) stands for a space, 'Ċ' (U+010A) for a newline, and so on.
type vocab struct {
	byID       map[int]string
	byteOfRune map[rune]byte
}

// loadVocab reads vocab.json and builds the ID -> token table plus the inverse of
// the byte-level mapping.
func loadVocab(modelDir string) (*vocab, error) {
	raw, err := os.ReadFile(filepath.Join(modelDir, "vocab.json"))
	if err != nil {
		return nil, err
	}

	var byString map[string]int
	if err := json.Unmarshal(raw, &byString); err != nil {
		return nil, fmt.Errorf("vocab.json: %w", err)
	}

	byID := make(map[int]string, len(byString))
	for s, id := range byString {
		byID[id] = s
	}

	return &vocab{byID: byID, byteOfRune: byteDecoder()}, nil
}

// byteDecoder returns the inverse of GPT-2's bytes-to-unicode map.
//
// The forward map sends the 188 bytes that are already printable to themselves, and
// the remaining 68 to codepoints 256..323 so nothing in the vocabulary is a control
// character or a raw space. Decoding has to undo that byte by byte -- replacing only
// 'Ġ' with a space would leave newlines as 'Ċ' and mangle every non-ASCII character.
func byteDecoder() map[rune]byte {
	var bs []int
	for b := '!'; b <= '~'; b++ {
		bs = append(bs, int(b))
	}
	for b := 0xA1; b <= 0xAC; b++ {
		bs = append(bs, b)
	}
	for b := 0xAE; b <= 0xFF; b++ {
		bs = append(bs, b)
	}

	cs := make([]int, len(bs))
	copy(cs, bs)

	// Everything not already covered gets pushed up into the 256+ range.
	inSet := make(map[int]bool, len(bs))
	for _, b := range bs {
		inSet[b] = true
	}
	next := 0
	for b := 0; b < 256; b++ {
		if !inSet[b] {
			bs = append(bs, b)
			cs = append(cs, 256+next)
			next++
		}
	}

	m := make(map[rune]byte, len(bs))
	for i := range bs {
		m[rune(cs[i])] = byte(bs[i])
	}
	return m
}

// decode turns token IDs into text: look each ID up, concatenate the stored forms,
// then map every codepoint back to the byte it stands for. No separator is inserted
// anywhere -- the spaces are already inside the tokens.
func (v *vocab) decode(ids []int) string {
	var out []byte
	for _, id := range ids {
		for _, r := range v.byID[id] {
			if b, ok := v.byteOfRune[r]; ok {
				out = append(out, b)
			}
		}
	}
	return string(out)
}

// token renders one ID as its decoded text, for labelling a single prediction.
func (v *vocab) token(id int) string {
	return v.decode([]int{id})
}
