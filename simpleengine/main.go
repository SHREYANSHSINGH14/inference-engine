package main

import (
	"encoding/json"
	"fmt"
	"os"

	"simpleengine/onnxpb"
	"simpleengine/types"
	"simpleengine/utils"

	"google.golang.org/protobuf/proto"
)

func main() {
	data, err := os.ReadFile("branch_net.onnx")
	if err != nil {
		panic(err)
	}

	model := &onnxpb.ModelProto{}
	if err := proto.Unmarshal(data, model); err != nil {
		panic(err)
	}

	graph := types.NewGraph(model.GetGraph())

	type BatchFixture struct {
		Input          []float32 `json:"input"`
		InputShape     []int     `json:"input_shape"`
		ExpectedOutput []float32 `json:"expected_output"`
		OutputShape    []int     `json:"output_shape"`
	}

	fdata, err := os.ReadFile("fixture_batch4.json")
	if err != nil {
		panic(err)
	}
	var fix BatchFixture
	if err := json.Unmarshal(fdata, &fix); err != nil {
		panic(err)
	}

	input := types.Tensor{}
	input.SetShape(fix.InputShape) // [4, 64]
	input.SetData(fix.Input)

	out, err := infer(graph, map[string]types.Tensor{"input": input})
	if err != nil {
		panic(err)
	}

	ten := out["output"]
	got := ten.GetData()
	fmt.Println("got shape:", ten.GetShape()) // should be [4, 10]

	for i := range ten.GetShape()[0] {
		t := types.Tensor{}
		sampleStartIdx := i * ten.GetShape()[1]
		sampleEndIdx := (i * ten.GetShape()[1]) + ten.GetShape()[1]
		fmt.Printf("StartIdx: %d, EndIdx: %d\n", sampleStartIdx, sampleEndIdx)
		t.SetShape([]int{1, ten.GetShape()[1]})
		t.SetData(got[sampleStartIdx:sampleEndIdx])
		maxVal, maxIdx := findMax(t)
		fmt.Printf("sample %d: max value = %f at index %d\n", i, maxVal, maxIdx)
	}

	maxDiff := float32(0)
	for i := range got {
		d := got[i] - fix.ExpectedOutput[i]
		if d < 0 {
			d = -d
		}
		if d > maxDiff {
			maxDiff = d
		}
	}
	fmt.Println("max abs diff:", maxDiff)
}

func infer(graph *types.Graph, inputData map[string]types.Tensor) (map[string]types.Tensor, error) {
	sortedNodes := graph.Sort()
	if sortedNodes == nil {
		return nil, fmt.Errorf("graph has a cycle, cannot perform inference")
	}

	env := make(map[string]types.Tensor)
	for _, init := range graph.GetGraph().GetInitializer() {
		t := types.Tensor{}
		t.Decode(init)
		env[init.GetName()] = t
	}

	// from here seperate input based on rows
	// then pass them individually to there own goroutines
	for name, t := range inputData {
		env[name] = t
	}

	for _, node := range sortedNodes {
		if err := processNode(graph.GetGraph().GetNode()[node], env); err != nil {
			return nil, err
		}
	}

	// at the end, add index to output key then merge them
	// processNode will add only output key and seperate out env for each input row
	// then merge them at the end
	out := make(map[string]types.Tensor)
	for _, output := range graph.GetGraph().GetOutput() {
		out[output.GetName()] = env[output.GetName()]
	}
	return out, nil
}

func preview(data []float32) string {
	n := len(data)
	if n > 4 {
		n = 4
	}
	return fmt.Sprintf("%v...", data[:n])
}

func processNode(node *onnxpb.NodeProto, env map[string]types.Tensor) error {
	fmt.Printf("[DEBUG] node %q (%s)\n", node.GetName(), node.GetOpType())
	for _, in := range node.GetInput() {
		if t, ok := env[in]; ok {
			fmt.Printf("[DEBUG]   in  %-30s shape=%v data=%s\n", in, t.GetShape(), preview(t.GetData()))
		} else {
			fmt.Printf("[DEBUG]   in  %-30s MISSING FROM ENV\n", in)
		}
	}

	switch node.GetOpType() {
	case "Gemm":
		attrs := readGemmAttrs(node)
		fmt.Printf("[DEBUG]   attrs alpha=%v beta=%v transA=%v transB=%v\n", attrs.Alpha, attrs.Beta, attrs.TransA, attrs.TransB)
		A := env[node.GetInput()[0]]
		B := env[node.GetInput()[1]]
		var C types.Tensor
		if len(node.GetInput()) > 2 {
			C = env[node.GetInput()[2]]
		}
		env[node.GetOutput()[0]] = gemm(A, B, C, attrs)
	case "Relu":
		input := env[node.GetInput()[0]]
		env[node.GetOutput()[0]] = relu(input)
	case "Add":
		t1 := env[node.GetInput()[0]]
		t2 := env[node.GetInput()[1]]
		env[node.GetOutput()[0]] = add(t1, t2)
	default:
		return fmt.Errorf("unsupported operation type: %s", node.GetOpType())
	}

	for _, o := range node.GetOutput() {
		v := env[o]
		if v.GetShape() == nil || v.GetData() == nil {
			return fmt.Errorf("output tensor %q is not set in the environment", o)
		}
		fmt.Printf("[DEBUG]   out %-30s shape=%v data=%s\n", o, v.GetShape(), preview(v.GetData()))
	}
	return nil
}

type GemmAttrs struct {
	Alpha, Beta    float32
	TransA, TransB bool
}

func readGemmAttrs(node *onnxpb.NodeProto) GemmAttrs {
	attrs := GemmAttrs{Alpha: 1.0, Beta: 1.0} // ONNX spec defaults
	for _, a := range node.GetAttribute() {
		switch a.GetName() {
		case "alpha":
			attrs.Alpha = a.GetF()
		case "beta":
			attrs.Beta = a.GetF()
		case "transA":
			attrs.TransA = a.GetI() != 0
		case "transB":
			attrs.TransB = a.GetI() != 0
		}
	}
	return attrs
}

func gemm(A, B, C types.Tensor, attrs GemmAttrs) types.Tensor {
	if attrs.TransA {
		A = utils.Transpose(A)
	}
	if attrs.TransB {
		B = utils.Transpose(B)
	}
	rowsA, colsA := A.GetShape()[0], A.GetShape()[1]
	rowsB, colsB := B.GetShape()[0], B.GetShape()[1]
	if colsA != rowsB {
		panic("Incompatible shapes for matrix multiplication")
	}
	result := types.Tensor{}
	result.SetShape([]int{rowsA, colsB})
	data := make([]float32, rowsA*colsB)
	for i := 0; i < rowsA; i++ {
		// here start goroutine for each row of A, data then indexes
		// them independently
		for j := 0; j < colsB; j++ {
			sum := float32(0)
			for k := 0; k < colsA; k++ {
				sum += A.GetData()[i*colsA+k] * B.GetData()[k*colsB+j]
			}
			data[i*colsB+j] = attrs.Alpha*sum + attrs.Beta*C.GetData()[j]
		}
	}
	result.SetData(data)
	return result
}

func relu(t types.Tensor) types.Tensor {
	result := types.Tensor{}
	result.SetShape(t.GetShape())
	data := make([]float32, len(t.GetData()))
	for i, v := range t.GetData() {
		if v > 0 {
			data[i] = v
		} else {
			data[i] = 0
		}
	}
	result.SetData(data)
	return result
}

func add(t1, t2 types.Tensor) types.Tensor {
	if len(t1.GetShape()) != len(t2.GetShape()) {
		panic("Tensors must have the same number of dimensions for addition")
	}
	for i := range t1.GetShape() {
		if t1.GetShape()[i] != t2.GetShape()[i] {
			panic("Tensors must have the same shape for addition")
		}
	}
	result := types.Tensor{}
	result.SetShape(t1.GetShape())
	data := make([]float32, len(t1.GetData()))
	for i := range data {
		data[i] = t1.GetData()[i] + t2.GetData()[i]
	}
	result.SetData(data)
	return result
}

func findMax(t types.Tensor) (float32, int) {
	maxVal := float32(-1e30)
	maxIdx := -1
	for i, v := range t.GetData() {
		if v > maxVal {
			maxVal = v
			maxIdx = i
		}
	}
	return maxVal, maxIdx
}
