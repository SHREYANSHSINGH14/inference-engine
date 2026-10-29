package types

import (
	"simpleengine/onnxpb"
	"strconv"
)

type Edges struct {
	Edges map[int][]int
}

func NewEdges(graph *Graph) *Edges {
	edge := map[int][]int{}
	e := &Edges{
		Edges: edge,
	}
	e.getEdges(graph.GetGraph())
	return e
}

func (e *Edges) AddEdge(from, to int) {
	e.Edges[from] = append(e.Edges[from], to)
}

func (e *Edges) GetEdges() map[int][]int {
	return e.Edges
}

func (e *Edges) String() string {
	var result string
	for from, toList := range e.Edges {
		result += strconv.Itoa(from) + " -> "
		for _, to := range toList {
			result += strconv.Itoa(to) + " "
		}
		result += "\n"
	}
	return result
}

func (e *Edges) getEdges(graph *onnxpb.GraphProto) {
	nodeOuputMap := make(map[string]int)
	for i, n := range graph.GetNode() {
		for _, output := range n.GetOutput() {
			nodeOuputMap[output] = i
		}
	}

	for i, n := range graph.GetNode() {
		for _, input := range n.GetInput() {
			if j, ok := nodeOuputMap[input]; ok {
				e.AddEdge(j, i)
			}
		}
	}
}
