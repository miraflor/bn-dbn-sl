import networkx as nx

dag = nx.DiGraph()
dag.add_nodes_from(list("ABCDE"))
print(dag.nodes())
dag.add_edge("B","A")
dag.add_edge("D","A")
dag.add_edge("D","B")
dag.add_edge("E","D")
dag.add_edge("E","C")

l = list(nx.topological_sort(nx.line_graph(dag)))
print(l)
