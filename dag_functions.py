    # -*- coding: utf-8 -*-
"""
@author: james_miraflor
"""

import numpy as np, networkx as nx, random, math

'''

Functions on DAG encodings

'''

def add_labels(network, nodes):
    """
    Labels a network by mapping the indices to the order of the columns
    of the input data

    Parameters
    ----------
    network: An nx.DiGraph() object with just integer labels.

    nodes: list of nodes for the DAGs. The index of the node shall correspond
        to the integer label of the network.

    Returns
    -------
    dag: The same nx.DiGraph() object but with labels corresponding to the
        the order of node name in nodes

    """
    mapping = {v: k for v, k in enumerate(nodes)}
    new_network = nx.relabel_nodes(network,mapping)
    return new_network

def adjacency_matrix(network, nodes=None):
    """
    Creates an adjency matrix for a list of nodes given a network.
    Note that nx.adjacency_matrix(network).toarray() does not respect
    node order, thus the need for this function.

    Parameters
    ----------
    network: An nx.DiGraph() object.
    nodes: list of nodes to get adjency matrix for (optional)

    Returns
    -------
    adjmat: An adjecency matrix for given nodes

    """
    if nodes == None:
        nodes = network.nodes()
    nodelist = list(network.nodes())
    nodelist.sort()
    adjmat = np.zeros((len(nodelist),len(nodelist)))
    for x in nodelist:
        for y in nodelist:
            if network.has_edge(x,y):
                adjmat[nodes.index(x),nodes.index(y)] = 1
    return adjmat

def random_dag(nodes, edge_prob=None, with_weights=False, mu=0, sigma=1):
    """
    Generates a random directed acyclic graph using the gnp_random_graph()
    creator (implementing an Erdős–Rényi graph) and only keeping edges that
    point from lower indices to higher. Code inspired by and modified
    from: stackoverflow.com/q/13543069.

    The nodes of the random DAG are then relabeled based on the nodes
    parameter.

    If weights are requested, assigns normally distributed random weights 
    of mean mu and variance sigma to the network edges.

    Parameters
    ----------
    nodes: list of nodes for the DAGs
        A list of the node names that the generated DAGs should have.

    edge_prob: probability of any edge existing (optional)
        If not set, will draw a random number from 0 to 1.

    with_weights: the network produced will have edge weights.
        If not set, defaults to False.

    mu: Mean
        If not set, defaults to zero.

    sigma:  Standard deviation
        If not set, defaults to one.
    
    Returns
    -------
    dag: A random acyclic nx.DiGraph object
    """
    if edge_prob == None:
        edge_prob = random.random() # Probability of edge creation
    while True:
        g = nx.fast_gnp_random_graph(len(nodes),edge_prob,directed=True)
        dag = nx.DiGraph([(u,v,{'weight':1}) for (u,v) in g.edges() if u<v])
        #if nx.is_directed_acyclic_graph(dag) and len(dag.edges())>0:
        if nx.is_directed_acyclic_graph(dag):
            rlabels = list(range(0,len(nodes)))
            # Ensure numbering is randomized to remove bias due to order of nodes
            random.shuffle(rlabels)
            mapping = {v: k for v, k in enumerate(rlabels)}
            dag = nx.relabel_nodes(dag,mapping)
            # Ensure that all other "numbers" are included
            for i in rlabels:
                if i not in dag.nodes():
                    dag.add_node(i)
            # Now, label the nodes
            dag = add_labels(network=dag,nodes=nodes)
            # Not all nodes will be represented in the DAG, so ensure that
            # all elements of list nodes are added in the network
            diff = list(set(nodes)-set(dag.nodes()))
            dag.add_nodes_from(diff)
            if with_weights:
                random_normal_weights(dag, mu, sigma)
            return dag

def random_normal_weights(network, mu=0, sigma=1):
    """
    Assigns normally distributed random weights of mean mu and variance sigma
    to the network edges.

    Parameters
    ----------
    network: An nx.DiGraph() object

    mu: Mean
        If not set, defaults to zero.

    sigma:  Standard deviation
        If not set, defaults to one.

    """

    weights = iter(np.random.normal(mu, sigma, len(network.edges())))
    for edge in network.edges():
        network[edge[0]][edge[1]]['weight'] = next(weights)
    #return network


def encode(dag, nodes):
    """
    Encodes a directed acyclic graph into a list of numbers 0, 1, 2 (ternary).
    Consider the adjacency matrix A of the DAG. The list is a result of
    concatenating the rows of the upper triangle of A with entries for
    (X(i),X(i)) removed. Thus, assuming nodes {X(0), X(1), ..., X(n)},
    from the nodes list, you have the list:

        [ X(0)->X(1), X(0)->X(1), X(0)->X(3), ..., X(0)->X(i), ...,
        X(0)->X(n), X(1)->X(2), X(1)->X(3), ..., X(1)->X(i), ...,
        X(1)->X(n), X(2)->X(3), ... X(i)->X(i+1), X(i)->X(i+2), ...,
        X(i)->X(n), ..., X(n-1)->X(n)].

    From the specified DAG, X(i)->X(j) is 1 if there is an
    edge from X(i) to X(j), 2 if there is an edge from X(j) to X(i), and 0
    if there is no edge connecting the two nodes.

    This encoding is used as opposed to the more usual binary encoding because
    it eliminates the possibility of adding edges to self as well as edge B->A
    if there is already an edge A->B. This makes the encoding more robust
    against mutations that threaten the DAG structure.

    Note that the length of the code will be equal to (number of nodes = n):

        (n-1) + (n-2) + (n-3) + ... + 2 + 1 = (n-1) * n / 2

    We will exploit this fact later in the decoding function.

    Parameters
    ----------
    dag: An nx.DiGraph() object.

    nodes: reference list of nodes (since the nodes of the DAG might not
        entirely span the reference list of nodes) (optional)

    Returns
    -------
    code: A list of numbers with elements from {0,1,2} representing the
        encoding of a DAG

    """
    if nodes is None:
        nodes = dag.nodes()
    adjacency = adjacency_matrix(dag,nodes)
    l = adjacency.shape[0]
    code = []
    for i in range(0,l):
        for j in range(i+1,l):
            if adjacency[i][j]==1:
                code.append(1)
            elif adjacency[j][i]==1:
                code.append(2)
            else:
                code.append(0)
    return code

def decode(code, nodes):
    """
    Converts an encoding of the DAG (done using encode function above) into
    the DAG itself. To do this, we try to recover the number of nodes of the
    DAG from the length of the code. Given that the code is an encoding of the
    upper triangle of the adjacency matrix of the DAG, we established that the
    length l of code is: l = (n-1) * n / 2. Solving for n gives us:

        n = (1/2) (1-sqrt(8*l+1)), (1/2) (sqrt(8*l+1)+1)

    Obviously, only the second solution is admissible. We simplify it to
    n = int( 0.5 + sqrt(2*l+0.25) ).

    Given n, we proceed to examine the first (n-1) elements of the code to get
    the adjacency list of the first element with the rest, the second (n-2)
    elements to get the adjency list of the second element with the rest of
    the nodes except the first node, and so on. From the adjacency list,
    we build the network itself. We then label the node according to the
    nodes list parameter.

    Parameters
    ----------
    code: A list of numbers with elements from {0,1,2}, representing the
        encoding of a DAG

    nodes: list of nodes to label the nodes of the constructed nx.DiGraph()
        object with.

    Returns
    -------
    dag: An nx.DiGraph() object, labeled according to nodes list.

    """
    # Figure the number of nodes from the length of code
    # Create network with that number of nodes
    num_nodes = int(math.sqrt(0.25+2*len(code))+0.5)
    network = nx.DiGraph()
    network.add_nodes_from(range(0,num_nodes))

    # Set splice as equal to number of nodes.
    splice, slice, start = num_nodes, 0, 1
    while splice>0:
        from_ = start-1
        edge_list = code[slice:slice+splice-1]
        for i in range(0,len(edge_list)):
            edge = int(edge_list[i])
            if edge>=1:
                to_ = start+i
                if edge==1:
                    network.add_edge(from_,to_)
                elif edge==2:
                    network.add_edge(to_,from_)
        start += 1
        slice = slice+splice-1
        splice -= 1
    dag = add_labels(network=network,nodes=nodes)
    return dag

def random_code(nodes):
    """
    Generates a random code for an encoded DAG with parameter nodes as nodes
    of the DAG.

    Parameters
    ----------
    nodes: list of nodes to label the nodes of the constructed nx.DiGraph()
        object with (passed to the encode function)

    Returns
    -------
    code: A list of numbers with elements from {0,1,2}, representing the
        encoding of the generated network (nx.DiGraph() object)

    """
    return encode(random_dag(nodes=nodes),nodes)
    
