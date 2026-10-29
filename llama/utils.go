package llama

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

// Safetensors keys for a Llama-family checkpoint in HuggingFace layout.
//
// Load-time only. The loader resolves each of these to a tensor exactly once and
// stores the result in a struct field, so none of it runs in the token loop.
//
// The names match model.safetensors verbatim, which is what lets you grep any one
// of them straight into header.json.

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

// readTensor reads one tensor out of an open safetensors file and decodes it into a
// new contiguous Tensor. One call per entry in the header map, so 272 calls for
// SmolLM2.
//
// dataStart is where the raw-bytes section begins: 8 bytes of header length plus the
// header JSON itself. LayerHeader.DataOffsets are relative to that point rather than
// to the start of the file, so every read has to be rebased onto it.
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
		// bf16 is literally the top 16 bits of a float32: same sign bit, same 8-bit
		// exponent, mantissa truncated to 7 bits. Widening is therefore a shift, not a
		// conversion -- append 16 zero mantissa bits and the value is exact.
		bits := uint32(binary.LittleEndian.Uint16(raw[i*2:])) << 16
		out.Data[i] = math.Float32frombits(bits)
	}

	return out, nil
}
