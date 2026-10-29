package llama

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
)

// defaultMaxSeqLen caps the KV cache. Config.MaxSeqLen is 8192, which would be
// 30 layers * 8192 rows * 384 floats * 4 bytes = 377 MB on top of the 540 MB of
// weights. This should become a flag once it matters.
const defaultMaxSeqLen = 512

type Model interface {
	Infer(context.Context) error
}

type LlamaForCausalLM struct {
	c Config

	// Every tensor in the checkpoint, decoded to float32, keyed by its safetensors
	// name. Read once at construction and never written to again, so the forward
	// pass does no file I/O and several requests can share one Model.
	//
	// This is the interim home. The real destination is typed Model/Layer structs
	// with the nine weights per layer as fields, so the hot loop does no map lookup
	// by name. Keeping it a map for now because the names are what the forward pass
	// already reaches for.
	weights map[string]*Tensor
	// Per-sequence state, parked on the model for now. This ties one model to one
	// sequence; moving it out is what makes concurrent requests possible.
	kv *KVCache
}

func NewLlamaForCausalLM(modelDir string) *LlamaForCausalLM {
	config := hydrateConfigFromJson(modelDir, "config.json", "model.safetensors")
	weights := hydrateWeights(filepath.Join(modelDir, "model.safetensors"), config)
	return &LlamaForCausalLM{
		c:       config,
		weights: weights,
		kv:      NewKVCache(config, defaultMaxSeqLen),
	}
}

// weight returns a loaded tensor by its safetensors name.
//
// The two-value map lookup matters: a missing key would otherwise hand back a nil
// *Tensor and the failure would surface somewhere else entirely. A typo in a key
// builder lands here instead.
func (m *LlamaForCausalLM) weight(key string) *Tensor {
	t, ok := m.weights[key]
	if !ok {
		panic("weight not loaded: " + key)
	}
	return t
}

// hydrateWeights reads and decodes every tensor in the checkpoint up front.
//
// 272 tensors, 269 MB of bf16 on disk becoming roughly 540 MB of float32 in memory.
// Fine for a 135M model; a large one would mmap the file and convert inside the
// kernels instead of materializing everything.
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

func (m *LlamaForCausalLM) Config() Config {
	return m.c
}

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
