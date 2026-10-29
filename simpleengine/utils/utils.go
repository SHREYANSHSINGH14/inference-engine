package utils

import "simpleengine/types"

func Transpose(t types.Tensor) types.Tensor {
	rows, cols := t.GetShape()[0], t.GetShape()[1]
	result := types.Tensor{}
	result.SetShape([]int{cols, rows})
	data := make([]float32, len(t.GetData()))
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			data[c*rows+r] = t.GetData()[r*cols+c]
		}
	}
	result.SetData(data)
	return result
}
