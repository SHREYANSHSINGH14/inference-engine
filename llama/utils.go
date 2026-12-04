package llama

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

// Safetensors keys for a Llama-family checkpoint in HuggingFace layout.
// Details: docs/llama/utils.md#safetensors-keys

// Model-level tensors, which carry no layer index.
const (
	embedTokensKey = "model.embed_tokens.weight"
	finalNormKey   = "model.norm.weight"
)

// Per-layer tensors, listed in the order header.json has them.

func inputLayerNormKey(l int) string {
	return fmt.Sprintf("model.layers.%d.input_layernorm.weight", l)
}

func downProjKey(l int) string {
	return fmt.Sprintf("model.layers.%d.mlp.down_proj.weight", l)
}

func gateProjKey(l int) string {
	return fmt.Sprintf("model.layers.%d.mlp.gate_proj.weight", l)
}

func upProjKey(l int) string {
	return fmt.Sprintf("model.layers.%d.mlp.up_proj.weight", l)
}

func postAttentionLayerNormKey(l int) string {
	return fmt.Sprintf("model.layers.%d.post_attention_layernorm.weight", l)
}

func kProjKey(l int) string {
	return fmt.Sprintf("model.layers.%d.self_attn.k_proj.weight", l)
}

func oProjKey(l int) string {
	return fmt.Sprintf("model.layers.%d.self_attn.o_proj.weight", l)
}

func qProjKey(l int) string {
	return fmt.Sprintf("model.layers.%d.self_attn.q_proj.weight", l)
}

func vProjKey(l int) string {
	return fmt.Sprintf("model.layers.%d.self_attn.v_proj.weight", l)
}

// readTensor reads one BF16 tensor from a safetensors file into a new float32 Tensor.
// Details: docs/llama/utils.md#readtensor
func readTensor(f *os.File, dataStart int64, info LayerHeader) (*Tensor, error) {
	if info.Dtype != "BF16" {
		return nil, fmt.Errorf("readTensor: dtype %q is not supported, only BF16", info.Dtype)
	}

	start, end := info.DataOffsets[0], info.DataOffsets[1]
	n := product(info.Shape)
	if want := int64(n) * 2; end-start != want {
		return nil, fmt.Errorf("readTensor: shape %v is %d bf16 values (%d bytes) but data_offsets span %d bytes",
			info.Shape, n, want, end-start)
	}

	raw := make([]byte, end-start)
	if _, err := f.ReadAt(raw, dataStart+start); err != nil {
		return nil, fmt.Errorf("readTensor: reading %d bytes at %d: %w", len(raw), dataStart+start, err)
	}

	out := NewTensor(info.Shape...)
	for i := 0; i < n; i++ {
		// bf16 is the top 16 bits of a float32, so widening is an exact shift
		bits := uint32(binary.LittleEndian.Uint16(raw[i*2:])) << 16
		out.Data[i] = math.Float32frombits(bits)
	}

	return out, nil
}
