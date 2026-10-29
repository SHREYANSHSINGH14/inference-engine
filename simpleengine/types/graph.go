package types

import "simpleengine/onnxpb"

type Graph struct {
	graph *onnxpb.GraphProto
	edges *Edges
}

func NewGraph(graph *onnxpb.GraphProto) *Graph {
	g := &Graph{
		graph: graph,
	}
	g.edges = NewEdges(g)
	return g
}

func (g *Graph) GetGraph() *onnxpb.GraphProto {
	return g.graph
}

func (g *Graph) GetEdges() *Edges {
	return g.edges
}

func (g *Graph) Sort() []int {
	// Implementation for sorting nodes in the graph
	list := make([]int, 0, len(g.graph.GetNode()))
	inDegree := make(map[int]int, len(g.graph.GetNode()))
	queue := make([]int, 0, len(g.GetGraph().GetNode()))
	for _, u := range g.edges.GetEdges() {
		for _, a := range u {
			inDegree[a]++
		}
	}
	for i := range g.graph.GetNode() {
		if _, ok := inDegree[i]; !ok {
			queue = append(queue, i)
		}
	}
	for len(queue) > 0 {
		list = append(list, queue[0])
		queue = queue[1:]
		for _, a := range g.edges.GetEdges()[list[len(list)-1]] {
			inDegree[a]--
			if inDegree[a] == 0 {
				queue = append(queue, a)
			}
		}
	}
	if len(list) != len(g.graph.GetNode()) {
		return nil
	}
	return list
}
