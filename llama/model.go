package llama

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
)

// DefaultMaxSeqLen is a sensible maxT for NewKVCache (8192 would be 377 MB/sequence).
// Details: docs/llama/model.md#defaultmaxseqlen
const DefaultMaxSeqLen = 512

type Model interface {
	Infer(context.Context) error
}

// LlamaForCausalLM is the model: config plus read-only weights, no per-sequence state.
// Details: docs/llama/model.md#llamaforcausallm
type LlamaForCausalLM struct {
	c Config

	// every checkpoint tensor as float32, by safetensors name; read-only after load
	weights map[string]*Tensor
}

// NewLlamaForCausalLM loads config.json and model.safetensors from modelDir.
func NewLlamaForCausalLM(modelDir string) *LlamaForCausalLM {
	config := hydrateConfigFromJson(modelDir, "config.json", "model.safetensors")
	weights := hydrateWeights(filepath.Join(modelDir, "model.safetensors"), config)
	return &LlamaForCausalLM{
		c:       config,
		weights: weights,
	}
}

// weight returns a loaded tensor by its safetensors name; panics if missing.
// Details: docs/llama/model.md#weight
func (m *LlamaForCausalLM) weight(key string) *Tensor {
	t, ok := m.weights[key]
	if !ok {
		panic("weight not loaded: " + key)
	}
	return t
}

// hydrateWeights reads and decodes every tensor in the checkpoint up front.
// Details: docs/llama/model.md#hydrateweights
func hydrateWeights(weightPath string, config Config) map[string]*Tensor {
	f, err := os.Open(weightPath)
	if err != nil {
		panic(err)
	}
	defer f.Close()

	weights := make(map[string]*Tensor, len(config.Header))
	for name, info := range config.Header {
		if name == "__metadata__" {
			continue // not a tensor
		}
		t, err := readTensor(f, config.DataStart, info)
		if err != nil {
			panic(err)
		}
		weights[name] = t
	}
	return weights
}

// Config returns the parsed config.json.
func (m *LlamaForCausalLM) Config() Config {
	return m.c
}

// hydrateConfigFromJson parses config.json and the safetensors header.
func hydrateConfigFromJson(modelDir, configFileName, weightFileName string) Config {
	configJson, err := os.ReadFile(filepath.Join(modelDir, configFileName))
	if err != nil {
		panic(err)
	}

	var config Config
	if err := json.Unmarshal(configJson, &config); err != nil {
		panic(err)
	}

	f, _ := os.Open(filepath.Join(modelDir, weightFileName))
	defer f.Close()

	// Read exactly 8 bytes. Cursor moves 0 → 8.
	var lenBuf [8]byte
	io.ReadFull(f, lenBuf[:])
	n := binary.LittleEndian.Uint64(lenBuf[:])

	hdr := make([]byte, n)
	io.ReadFull(f, hdr)

	var header map[string]LayerHeader
	if err := json.Unmarshal(hdr, &header); err != nil {
		panic(err)
	}

	config.Header = header
	config.DataStart = 8 + int64(n) // 8 bytes of header length plus the header JSON itself
	return config
}

// hydrateVocabFromJson reads a token -> ID map from a JSON file.
func hydrateVocabFromJson(modelDir, vocabFileName string) map[string]int {
	vocabJson, err := os.ReadFile(filepath.Join(modelDir, vocabFileName))
	if err != nil {
		panic(err)
	}

	var vocab map[string]int
	if err := json.Unmarshal(vocabJson, &vocab); err != nil {
		panic(err)
	}
	return vocab
}
