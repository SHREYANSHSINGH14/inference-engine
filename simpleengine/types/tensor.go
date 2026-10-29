package types

import (
	"encoding/binary"
	"math"
	"simpleengine/onnxpb"
)

type Tensor struct {
	shape []int
	data  []float32
}

func (t *Tensor) GetShape() []int {
	return t.shape
}

func (t *Tensor) GetData() []float32 {
	return t.data
}

func (t *Tensor) SetShape(shape []int) {
	t.shape = shape
}

func (t *Tensor) SetData(data []float32) {
	t.data = data
}

func (t *Tensor) Decode(tensor *onnxpb.TensorProto) {
	shape := make([]int, len(tensor.GetDims()))
	for i, d := range tensor.GetDims() {
		shape[i] = int(d)
	}

	raw := tensor.GetRawData()
	data := make([]float32, len(raw)/4)
	for i := range data {
		bits := binary.LittleEndian.Uint32(raw[i*4 : i*4+4])
		data[i] = math.Float32frombits(bits)
	}
	t.shape = shape
	t.data = data
}
