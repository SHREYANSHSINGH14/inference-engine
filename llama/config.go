package llama

// Config mirrors the fields of SmolLM2-135M/config.json that the engine actually
// needs. The training-only leftovers in that file (attention_dropout,
// initializer_range, pretraining_tp) and the pure metadata (model_type,
// is_llama_config, transformers_version, use_cache) are deliberately absent:
// unmarshalling ignores JSON keys with no matching field.
//
// Each comment below gives the value this model ships with, so the struct doubles
// as a reference for the numbers you should expect after loading.
type Config struct {
	// ["LlamaForCausalLM"] - which Python class defines the forward pass. Keep it
	// so loading can refuse a model this engine wasn't written for.
	Architectures []string `json:"architectures"`

	// Shapes.
	Dim       int `json:"hidden_size"`             // 576 - width of the vector carrying one token
	HiddenDim int `json:"intermediate_size"`       // 1536 - inner width of the feedforward block
	NLayers   int `json:"num_hidden_layers"`       // 30 - how many blocks are stacked
	NHeads    int `json:"num_attention_heads"`     // 9 - number of query heads
	NKVHeads  int `json:"num_key_value_heads"`     // 3 - number of key/value heads; < NHeads means GQA
	VocabSize int `json:"vocab_size"`              // 49152 - number of distinct tokens
	MaxSeqLen int `json:"max_position_embeddings"` // 8192 - longest sequence trained for; bounds the KV cache

	// Numerics. Must match training exactly or results drift.
	NormEps   float32 `json:"rms_norm_eps"` // 1e-05 - added under the sqrt in RMSNorm
	HiddenAct string  `json:"hidden_act"`   // "silu" - name of the feedforward nonlinearity

	// RoPE.
	RopeTheta       float32 `json:"rope_theta"`       // 100000 - base of the frequency ladder
	RopeInterleaved bool    `json:"rope_interleaved"` // false - which pairing convention to rotate under

	// Structural flags that change what you must load or compute.
	AttentionBias     bool   `json:"attention_bias"`      // false - projections have no bias term
	TieWordEmbeddings bool   `json:"tie_word_embeddings"` // true - classifier reuses the embedding table
	TorchDtype        string `json:"torch_dtype"`         // "bfloat16" - how weights are stored on disk

	// Generation boundaries. Not needed until the sampling loop.
	BOSTokenID int `json:"bos_token_id"` // 0 - same id as EOS in this model
	EOSTokenID int `json:"eos_token_id"` // 0 - same id as BOS in this model

	Header    map[string]LayerHeader `json:"header"` // map of layer name to its header, which describes the weight matrix
	DataStart int64                  // where the raw-bytes section of model.safetensors begins, so LayerHeader.DataOffsets can be resolved
}

type LayerHeader struct {
	Dtype       string   `json:"dtype"` // "bfloat16" - how weights are stored on disk
	Shape       []int    `json:"shape"` // [576, 1536] - shape of the weight matrix
	DataOffsets [2]int64 `json:"data_offsets"`
}
