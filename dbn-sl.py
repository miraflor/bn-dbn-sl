# -*- coding: utf-8 -*-
"""
@author: james_miraflor
"""

import time, random, math, re, os, sys, itertools
import numpy as np, pandas as pd
import networkx as nx, pgmpy
import multiprocessing as mp
import matplotlib.pyplot as plt

from deap import creator, tools, base, algorithms
from sklearn.metrics import mutual_info_score
from pgmpy.models import BayesianModel, DynamicBayesianNetwork
from pgmpy.estimators import StructureEstimator, ConstraintBasedEstimator, ExhaustiveSearch
from pgmpy.estimators import BayesianEstimator, BdeuScore, HillClimbSearch, K2Score, BicScore
from pprint import pprint

# CPU cores to use
cores = mp.cpu_count()-2 # uses 5 cores
#cores = 1

# Global Values
scoring_method = None
mutual = {} # mutual information
score_db = {}

def temp_print(string):
    """
    Temporarily prints a string.

    Parameters
    ----------
    string: String to output

    """
    sys.stdout.write(string)
    sys.stdout.flush()
    sys.stdout.write('\r')
    sys.stdout.flush()
    sys.stdout.flush()

def set_scoring_method(_scoring_method):
    """
    Sets the global variable for the preferred scoring method, selected from
    BDeu (Bayesian Dirichlet Equivalent with Uniform Priors), Bayesian
    Information Criterion (BIC), and K2 Score. The Pandas
    DataFrame object is now within the scoring_method, and in the case of
    BdeuScore, the ESS (equivalent Sample size).

    Since the scoring method also contains the DataFrame, then fill_mutual
    is called to create the mutual information table for each variable
    in the DataFrame.

    Parameters
    ----------

    scoring_method: Instance of a `StructureScore`-subclass
        An instance of `K2Score`, `BdeuScore`, or `BicScore`.

    """
    global scoring_method
    scoring_method = _scoring_method
    fill_mutual(_scoring_method.data)

def fill_mutual(data):
    """
    Generates a table containing a list of mutual information for all variables
    pairs in the parameter data in order to avoid recomputation. The table is
    saved in global variable "mutual".

    Parameters
    ----------
    data: A Pandas DataFrame object with specified columns, which will serve
        as variables

    """
    global mutual
    variables = data.columns.values.tolist()
    for x in variables:
        for y in variables:
            _x = data[x].tolist()
            _y = data[y].tolist()
            mutual[x+","+y] = mutual_info_score(_x,_y)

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

def repair_code(code, nodes):
    """
    Following (though deviating a bit from) (Larrañaga et al., 1998) and
    (Friedman, Murphy & Russel, 1998), we introduce the repair operator to
    ensure two things with regards the mutated or cross-overed code:

        1) Ensure the DAG structure. This is done by sorting possible edges
        according to mutual information scores computed from the data, and then
        reversing the said edge in the decoded network if present. If the
        structure is still not DAG, then remove the edge altogether. If still
        not DAG, move to the next edge in the mutual information score list
        and repeat operations until the decoded network is a DAG.

        2) Before doing 1), check if the code  is for a transition network.
        If it is, ensure first that "past" nodes do not have parents, which
        means that there can be no edges from "present" to past" or "past"
        to "past".

    Encode the network and return.

    Parameters
    ----------
    code: A list of numbers with elements from {0,1,2}, representing the
        encoding of a network (nx.DiGraph() object)

    nodes: list of nodes to label the nodes of the constructed nx.DiGraph()
        object with (passed to the decode function)

    Returns
    -------
    code: A list of numbers with elements from {0,1,2}, representing the
        encoding of a repaired network (nx.DiGraph() object)

    """
    network = decode(code,nodes)
    # Check if network is a transition network
    if '_' in nodes[0]:
        # Remove all edges from present to past, past to past
        edges = list(network.edges())
        for edge in edges:
            # Retuple each edge
            t_edge = [(node.split('_')[0],int(node.split('_')[1])) for node in edge]
            if t_edge[0][1]>t_edge[1][1] or (t_edge[0][1]==0 and t_edge[1][1]==0):
                network.remove_edge(edge[0],edge[1])
    # Ensure DAG
    sorted_mutual = sorted(mutual.items(), key=lambda x:x[1])
    for mi in sorted_mutual:
        if nx.is_directed_acyclic_graph(network):
            break
        edge = mi[0].split(",")
        if network.has_edge(edge[0],edge[1]):
            network.remove_edge(edge[0],edge[1])
            #'''
            # Flip edge first. Check if cyclic. If cyclic, remove edge.
            network.add_edge(edge[1],edge[0])
            if not nx.is_directed_acyclic_graph(network):
                network.remove_edge(edge[1],edge[0])
            #'''
    #code[:] = list(encode(network,nodes))
    return list(encode(network,nodes))

def improve_code(code, nodes):
    """
    Decodes the code into its corresponding Bayesian Network, and performs
    Hill-climb search with the Bayesian Network as starting state. The final,
    improved Bayesian Network is encoded and the encoding is returned. This
    is used as an "improve" operator for our DEAP operations.

    Parameters
    ----------
    code: A list of numbers with elements from {0,1,2}, representing the
        encoding of a Bayesian Network

    nodes: list of nodes to label the nodes of the constructed nx.DiGraph()
        object with (passed to the decode function)

    Returns
    -------
    code: A list of numbers with elements from {0,1,2}, representing the
        encoding of an improved Bayesian Network

    """
    network = decode(code,nodes)
    model = BayesianModel()
    model.add_nodes_from(sorted(network.nodes()))
    model.add_edges_from(sorted(network.edges()))
    est = HillClimbSearch(scoring_method.data, scoring_method=scoring_method)
    best_model = est.estimate(start=model)
    new_code = list(encode(best_model,nodes))
    #code[:] = new_code
    return new_code

def score_code(code):
    """
    Computes a score to measure how well the given `BayesianModel`, constructed
    from the DAG structure represented by the code, fits to the data as
    contained in the scoring method. To avoid computing scores for structures
    encountered before, all scores are saved in a dictionary in which the
    key is a string representation of the code (Python dict function is
    optimized for string keys; see
    http://lewk.org/blog/python-dictionary-optimizations for more details)
    and the value is the score. The dictionary is checked first before
    computing the score via the scoring method.

    Parameters
    ----------
    code: A list of numbers with elements from {0,1,2}, representing the
        encoding of a Bayesian Network

    Returns
    -------
    score: Float object representing the score of the structure represented
        by the code

    """
    code_string = ''.join(str(x) for x in code)
    if code_string in score_db:
        score = score_db[code_string]
    else:
        #start = time.time()
        #repair_code(code) # repair first
        nodes = list(scoring_method.state_names)
        network = decode(code,nodes)
        labeded_network = add_labels(network=network,nodes=nodes)
        model = BayesianModel()
        model.add_nodes_from(sorted(labeded_network.nodes()))
        model.add_edges_from(sorted(labeded_network.edges()))
        score = scoring_method.score(model)
        score_db[code_string] = score
        #end = time.time()
        '''
        temp_print(
            "PID "+"{:7.0f}".format(os.getpid())+
            ", Edges "+"{:3.0f}".format(len(list(labeded_network.edges())))+
            ", Time "+"{:7.3f}".format(end-start)+" : "
            +"{:10.10f}".format(score)
            #+str(score)
            +"\t\t"
        )
        '''
    return score

def random_dag(nodes, edge_prob=None):
    """
    Generates a random directed acyclic graph using the gnp_random_graph()
    creator (implementing an Erdős–Rényi graph) and only keeping edges that
    point from lower indices to higher. Code inspired by and modified
    from: stackoverflow.com/q/13543069.

    The nodes of the random DAG are then relabeled based on the nodes
    parameter.

    Parameters
    ----------
    nodes: list of nodes for the DAGs
        A list of the node names that the generated DAGs should have.

    edge_prob: probability of any edge existing (optional)
        If not set, will draw a random number from 0 to 1.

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
            return dag

def random_code(nodes):
    """
    Generates a random code for an encoded DAG with parameter nodes as nodes
    of the DAG. Depending on the nature of the parameter nodes, either a simple
    random DAG is generated, if nodes is just a list of strings, or a random
    DAG representing a "transition network" in a dynamic probabilistic network
    (following [Friedman, Murphy & Russel, 1998], see random_2dag function),
    if nodes is a list of tuples.

    Parameters
    ----------
    nodes: list of nodes to label the nodes of the constructed nx.DiGraph()
        object with (passed to the encode function)

    Returns
    -------
    code: A list of numbers with elements from {0,1,2}, representing the
        encoding of the generated network (nx.DiGraph() object)

    """
    if type(nodes[0]) is tuple:
        return encode(random_2dag(nodes=nodes),nodes)
    else:
        return encode(random_dag(nodes=nodes),nodes)

def random_codes(n):
    """
    Generate n unique random codes, as long as n does not exceed the number of
    all unique DAGS, which is 2^(x(x-1)) where x is the number of nodes,
    retrieved from the DataFrame stored in the scoring methods. The function
    works by producing a valid random code and checking if it is unique.
    If it is, it adds the random code to the list. The loop continues until
    there are n random codes. A max number of iterations is set at 5 times the
    number of all possible unique DAGS, to avoid long loops.

    This is the non-multiprocessing version of random codes generation. Check
    out random_codes_mp() for the multiprocessing version.

    Parameters
    ----------
    n: integer, number of unique codes representing Bayesian Networks/Dynamic
        Bayesian Networks that will be generated

    Returns
    -------
    code: a list of size n of random encodings of unique Bayesian Networks/
        Dynamic Bayesian Networks, wherein each encoding is a list of numbers
        with elements from {0,1,2}, representing a network (nx.DiGraph() object)

    """
    nodes = list(scoring_method.state_names)
    num_all = 2**(len(nodes)*(len(nodes)-1)) # number of all unique dags
    max_iter = 5*num_all # to avoid too long a loop, limit iterations
    iter, init_codes = 0, []
    while len(init_codes)<n and len(init_codes)<num_all and iter<max_iter:
        code = random_code(nodes)
        if code not in init_codes:
            init_codes.append(code)
            temp_print("Number of unique DAGS generated: %r" % len(init_codes))
    l = n if n<num_all else num_all
    return init_codes[0:l]

'''

Multiprocessing way of generating an initial pool of unique random codes.
This is not necessary if user opts to use random_codes() function above,
but this is very useful if generating more than 10,000 codes, especially
since it becomes increasingly slower trying to produce a random code that
is unique from the list of random codes you already produced.

'''

init_codes = [] # unique codes stored here, accessible by multiple processes

def init_random_codes_mp(_init_codes):
    """
    Ensures that multiple processes can access init_codes in pool-map.

    """
    global init_codes
    init_codes = _init_codes

def random_code_mp(nodes):
    """
    Generates a unique random code (not yet in init_codes) for an encoded DAG
    (with parameter nodes as nodes of the DAG) by calling rand_code(). It does
    this by looping while a unique random code is not found.

    Parameters
    ----------
    nodes: list of nodes to label the nodes of the constructed nx.DiGraph()
        object with (passed to the encode function)

    Returns
    -------
    code: A list of numbers with elements from {0,1,2}, representing the
        encoding of the generated network (nx.DiGraph() object)

    """
    while True:
        code = random_code(nodes)
        if code not in init_codes:
            init_codes.append(code)
            return code

def random_codes_mp(n):
    """
    Generate n unique random codes, as long as n does not exceed the number of
    all unique DAGS, which is 2^(x(x-1)) where x is the number of nodes,
    retrieved from the DataFrame stored in the scoring methods. The function
    works by running random_code_mp() processes in parallel via pool map. Each
    random_code_mp() saves a unique random code to the init_codes.

    This is the multiprocessing version of random codes generation. Check
    out random_codes() for the sequential version.

    Parameters
    ----------
    n: integer, number of unique codes representing Bayesian Networks/Dynamic
        Bayesian Networks that will be generated

    Returns
    -------
    code: a list of size n of random encodings of unique Bayesian Networks/
        Dynamic Bayesian Networks, wherein each encoding is a list of numbers
        with elements from {0,1,2}, representing a network (nx.DiGraph() object)

    """
    nodes = list(scoring_method.state_names)
    num_all = 2**(len(nodes)*(len(nodes)-1)) # number of all unique dags
    l = n if n<num_all else num_all
    pool = mp.Pool(
        processes=cores,
        initializer=init_random_codes_mp,
        initargs=(init_codes,)
    )
    rand_codes = pool.map(random_code_mp, [nodes]*l)
    return rand_codes

'''

For generating data

'''

def random_binary_weights(network):
    """
    Assigns random binary weights {-1,1} to the network edges. If edge does
    not exist, weight is assumed to be 0.

    Parameters
    ----------
    network: An nx.DiGraph() object

    """
    categ = [-1,1]
    for edge in network.edges():
        network[edge[0]][edge[1]]['weight'] = random.choice(categ)
    #return network

def random_data(network, obs, cols=None, error_prob=0.5):
    """
    Generates a random binary data based on the network. For each row to be
    generated, all nodes without parents are given random values, and then
    their children are given either the values of their parents or the
    opposites, based on the weight of the edge from the parent to the child,
    with probability (1-error_prob). This is continued until all edges are
    considered. So the flow of the values will be correct, a topological sort
    is first done on the edges.

    Note: This entire module may be replaced by probabilistic logic sampling.

    Parameters
    ----------
    network: a nx.DiGraph() object, with "weight" parameter

    obs: number of rows to be generated

    cols: list of columns for which data will be generated, must be subset
        of network; if not provided, cols = network.nodes() (optional)

    error_prob: probability of generating a wrong parent-child value
        relationship

    Returns
    -------
    data: A Pandas DataFrame object with random binary data for cols

    """
    if cols is None:
        cols = sorted(network.cols())
    # Generate random data of size obs x len(cols)
    data = pd.DataFrame(np.random.randint(0, 2, size=(obs, len(cols))), columns=cols)
    # Topological sort on edges to ensure that the flow of values are valid
    edges = list(nx.topological_sort(nx.line_graph(network)))
    for edge in edges:
        if random.random()<error_prob:
            rel = network[edge[0]][edge[1]]['weight']
            if rel==1:
                data[edge[0]] = data[edge[1]]
            elif rel==-1:
                data[edge[0]] = 1 - data[edge[1]]
    return data

'''

Dynamic functions

'''

def random_2dag(nodes, edge_prob=None):
    """
    Generates a random dynamic acyclic graph representing a "transition network"
    in a dynamic probabilistic network (following [Friedman, Murphy & Russel,
    1998]). The nodes are cloned and converted into tuples as follows:

        ['X1','X2','X3',...] becomes [('X1',0),('X2',0),('X3',0),
        ...,('X1',1),('X2',1),('X3',1)].

    For the second set, ('Xi',1), a random directed graph was generated using
    the random_dag() function above. All possible edges from ('Xi',0) to
    ('Xi',1) are considered and added to the network with probability edge_prob.
    This will ensure that past nodes does not have parents (the initial
    networks will represent this).

    Parameters
    ----------
    nodes: list of nodes for the DAGs
        A list of the node names that the generated DAGs should have. These
        nodes are cloned and converted into tuples.

    edge_prob: probability of any edge existing (optional)
        If not set, will draw a random number from 0 to 1.

    Returns
    -------
    dag: A random acyclic nx.DiGraph object

    """
    # Set parameters
    if edge_prob == None:
        edge_prob = random.random() # Probability of edge creation
    # Creates tuple (Var,0), (Var,1) for nodes to indicate two time periods
    nodes0, nodes1 = [], []
    for node in nodes:
        nodes0.append((node,0))
        nodes1.append((node,1))
    # Creates an initial
    dag0 = nx.DiGraph()
    dag0.add_nodes_from(nodes0)
    dag1 = random_dag(nodes=nodes1,edge_prob=edge_prob)
    dag_new = nx.compose(dag0,dag1)
    # Generate all possible combinations of (Var,0)->(Var,1), but add
    # to dag only with probability edge_prob
    for element in itertools.product(nodes0,nodes1):
        if random.random()<edge_prob:
            dag_new.add_edge(element[0],element[1])
    return dag_new

def increment(dag):
    """
    Increments a transition network by one time step, i.e.:

        [('X1',t), ('X2',t), ('X3',t), ...] becomes [('X1',t+1),('X2',t+1),
        ('X3',t+1), ....]

    Parameters
    ----------
    dag: A random acyclic nx.DiGraph object, with tuples as node names.

    Returns
    -------
    dag: A random acyclic nx.DiGraph object, with the second element of the
        tuple (assumed as integer), incremented by 1.

    """
    mapping = {(node[0],node[1]):(node[0],node[1]+1) for node in dag.nodes()}
    return nx.relabel_nodes(dag,mapping)

def unroll(prior_network, trans_network,T):
    """
    "Unrolls" a prior network and a transition network into a T-period DBN.
    Following (Friedman, Murphy & Russel, 1998), a DBN defined by a pair of
    networks (B(0),B(->)) that corresponds to semi-infinite network over the
    variables X[O], ... , X[oo]. Given that in pratice, we only reason about
    a finite interval 0, ..., T, we just "unroll" the DPN structure
    into a PN over X[O], ..., X[T] as follows:

        "In slice 0, the parents of Xi[O] are those specified in the prior
        network B(0); in slice t + 1, the parents of Xi[t+1] are those nodes
        in slices t and t + 1 corresponding to the parents of Xi[1] in B(->).
        We copy the conditional distributions for these variables in a
        similar manner."

    Parameters
    ----------
    prior_network:  An acyclic nx.DiGraph object representing the Bayesian
        network that specifies the distribution over intial states Xi[0]

    trans_network:  An acyclic nx.DiGraph object representing the Bayesian
        network over variables Xi[0] U Xi[1] that specifies the transition
        probability P(Xi[t+1]|Xj[t+1],Xk[t]) for all i,j,k

    T: A positive integer to control the finite interval [0,T] the network
        will be unrolled.

    Returns
    -------
    u_network: An acyclic nx.DiGraph object representing the unrolled network
        from prior_network and trans_network given interval [0,T]

    """
    u_network = nx.DiGraph()
    # Load initial network, with index 0
    for node in prior_network.nodes():
        u_network.add_node((node,0))
    for edge in prior_network.edges():
        fro = (edge[0],0)
        to = (edge[1],0)
        if 'weight' in prior_network[edge[0]][edge[1]]:
            u_network.add_edge(fro, to, weight=prior_network[edge[0]][edge[1]]['weight'])
        else:
            u_network.add_edge(fro, to)
    # Grow the network across time
    slider_network = trans_network.copy()
    for t in range(1,T):
        for node in slider_network.nodes():
            u_network.add_node(node)
        for edge in slider_network.edges():
            if 'weight' in slider_network[edge[0]][edge[1]]:
                u_network.add_edge(edge[0], edge[1], weight=slider_network[edge[0]][edge[1]]['weight'])
            else:
                u_network.add_edge(edge[0], edge[1])
        slider_network = increment(slider_network)
    return u_network

def dynamic_random_data(prior_network, trans_network, obs, T, cols=None, error_prob=0.05):
    """
    Generates a random binary data based on two networks - a prior network and
    a transition network. The networks are unrolled based on T and then a
    random data is generated from the unrolled network. As with random_data()
    a random binary data is first generated, and this is replaced based on the
    (topologically sorted) edge list of the unrolled network, with probability
    (1-error_prob).

    Note: This entire module may be replaced by probabilistic logic sampling.

    Parameters
    ----------
    prior_network: a nx.DiGraph() object, with "weight" parameter, representing
        the prior network (time 0)

    trans_network: a nx.DiGraph() object, with "weight" parameter, representing
        the transition network (time t,t+1); node names are tuples

    obs: number of rows to be generated for each time period

    T: number of time periods for which the data will be generated

    cols: list of columns for which data will be generated, must be subset
        of network; if not provided, cols = network.nodes() (optional)

    error_prob: probability of generating a wrong parent-child value
        relationship

    Returns
    -------
    data: A Pandas DataFrame object with random binary data for (c,T)
        (c in cols) pairs

    """
    # Create obs_over_time, a list of obs number - time period pairs
    time_series = list(range(0,T))
    obs_series = list(range(0,obs))
    obs_over_time = np.array(list(itertools.product(time_series,obs_series)))
    # Generate random data
    vars_data = np.random.randint(0, 2, size=(T*obs, len(cols)))
    data = pd.DataFrame(np.concatenate((obs_over_time,vars_data),axis=1), columns=['time','obs']+cols)
    data = data.sort_values(by=['time','obs']).reset_index(drop=True)
    # Topological sort on edges of unrolled network to ensure that the flow of values are valid
    dynamic_network = unroll(prior_network,trans_network,T)
    edges = list(nx.topological_sort(nx.line_graph(dynamic_network)))
    for edge in edges:
        for i in range(0,obs):
            if random.random()>error_prob:
                rel = dynamic_network[edge[0]][edge[1]]['weight']
                # time_0 = edge[0][1], time_1 = edge[1][1], obs = i
                obs_ind = data.loc[data['obs']==i]
                row_t_0 = obs_ind.loc[obs_ind['time']==edge[0][1]].index[0]
                row_t_1 = obs_ind.loc[obs_ind['time']==edge[1][1]].index[0]
                if rel==1:
                    data.ix[row_t_1,edge[1][0]] = data.ix[row_t_0,edge[0][0]]
                elif rel==-1:
                    data.ix[row_t_1,edge[1][0]] = 1-data.ix[row_t_0,edge[0][0]]
    return data

def wide_data(dynamic_data,T):
    """
    Transforms dynamic_data into "wide format", in which it has T sets of
    columns representing the values of the variables for each time t in
    [0,T-1]. Note that the dynamic_data should have a column 'obs' and 'time',
    with 'time' as the first column, and 'obs' denoting the observation of the
    variable set at time 'time'. Thus, the number of 'obs' should be constant
    in time.

    Parameters
    ----------
    dynamic_data: Pandas DataFrame object with columns 'time', 'obs', and a
        column for each variable (now have tuples as column names)

    T: Integer denoting time periods

    Returns
    -------
    dynamic_data: Pandas DataFrame object with columns 'obs' and column for
        each 'time'-'obs' pair from 0 to T

    """
    # Sort data by 'time', then by 'obs'
    dynamic_data = dynamic_data.sort_values(by=['time', 'obs'])
    # Get number of observations
    obs = dynamic_data['obs'].max()+1
    # Get a list of variables (by excluding for two columns - 'time' and 'obs')
    cols = list(dynamic_data.columns.values)[2:]
    # "Widening" process: For each t, copy entire data to another set of
    # columns, but shifted by obs*t rows. The last obs rows are then deleted.
    # Repeat from 0 to T.
    for t in range(0,T):
        for col in cols:
            if t>0:
                dynamic_data[(col,t)] = dynamic_data[(col,t-1)].shift(-obs).fillna(-1).astype(int)
            else:
                dynamic_data[(col,t)] = dynamic_data[col]
        if t>0:
            dynamic_data.drop(dynamic_data.tail(obs).index,inplace=True)
    # The original columns are deleted (non-tuples)
    dynamic_data.drop(cols, axis=1, inplace=True)
    return dynamic_data

def detuple_map(obj):
    return {(var[0],var[1]):var[0]+'_'+str(var[1]) for var in list(obj)}

def retuple_map(obj):
    return {var:(var.split('_')[0],int(var.split('_')[1])) for var in list(obj)}

'''

Other functions

'''

def report_model(best_model):
    '''
    pos = nx.spectral_layout(best_model)
    #pos = nx.drawing.nx_agraph.graphviz_layout(best_model)
    nx.draw(best_model, pos, with_labels=True, arrows=True)
    plt.show()
    '''
    print(sorted(best_model.nodes()))
    pprint(sorted(best_model.edges()))
    print("Best Genotype : "+''.join(str(x) for x in encode(best_model,nodes=sorted(best_model.nodes()))))
    score = BdeuScore(data, equivalent_sample_size=ESS).score(best_model)
    print("Bdeu Score : "+str(score))
    score = BicScore(data).score(best_model)
    print("Bic Score : "+str(score))
    score = K2Score(data).score(best_model)
    print("K2 Score : "+str(score))

'''

DEAP Functions

'''

def init_deap_pool(_scoring_method, _score_db, _mutual):
    """
    Ensures that multiple processes can access scoring_method, score_db, and
    mutual in pool-map.

    """
    global scoring_method, mutual, score_db
    scoring_method = _scoring_method
    score_db = _score_db
    mutual = _mutual

def setup_stats():
    """
    Generates the statistics that will be compiled per each generation
    for DEAP.

    Returns
    -------
    stats: A tools.Statistics() object for DEAP

    """
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)
    stats.register("med", np.median)
    return stats

def setup_toolbox():
    """
    Generates the toolbox for the DEAP genetic algorithm. All operators
    for map, mate, mutate, evaluate, repair, improve, and select will be
    set and configured here.

    Returns
    -------
    toolbox: A base.Toolbox() object for DEAP

    """
    toolbox = base.Toolbox()

    # Map for multiprocessing
    pool = mp.Pool(
        processes=cores,
        initializer=init_deap_pool,
        initargs=(scoring_method, score_db, mutual)
    )
    toolbox.register("map", pool.map)

    # Functions from DEAP
    toolbox.register("mate", tools.cxTwoPoint) # Crossover operator
    toolbox.register("mutate", tools.mutUniformInt, low=0, up=2, indpb=0.1) # Mutation operator

    # Custom functions
    nodes = list(scoring_method.state_names)
    toolbox.register("evaluate", score_code) # Objective function
    toolbox.register("repair", repair_code, nodes=nodes) # Repair operator
    toolbox.register("improve", improve_code, nodes=nodes) # Hill climbing operator

    # Operator for selecting individuals for breeding the next
    # generation: each individual of the current generation
    # is replaced by the 'fittest' (best) of three individuals
    # drawn randomly from the current generation.
    toolbox.register("select", tools.selTournament, tournsize=3)

    return toolbox

def ga_for_dbn(toolbox, stats, pop_size=10000, max_iter=1000):

    #CXPB, MUTPB = 0.5, 0.2
    CXPB, MUTPB = 0.5, 1

    print("Start of evolution")

    start = time.time()
    print("Preparing initial population")

    # No direct creation because of error with pool
    codes = random_codes_mp(pop_size)

    # Repair random codes if necessary
    codes = toolbox.map(toolbox.repair, codes)

    print("Time: "+"{:7.3f}".format(time.time()-start))

    print("Initial population generated.")

    '''
    # Do local improvements via hill climbing
    print("Improving initial population.")
    codes = toolbox.map(toolbox.improve, codes)
    print("Initial population improved.")
    '''

    # Evaluate the entire population
    print("Evaluating initial population...")
    fitnesses = list(toolbox.map(toolbox.evaluate, codes))
    population = list(map(creator.Individual, codes))
    for ind, fit in zip(population, fitnesses):
        ind.fitness.values = [fit]

    print("  Evaluated %i individuals" % len(population))
    print("Time: "+"{:7.3f}".format(time.time()-start))

    # Extracting all the fitnesses of
    fits = [ind.fitness.values[0] for ind in population]

    # Variable keeping track of the number of generations
    g = 0

    record = []

    # Begin the evolution
    while g < max_iter:

        # Report generation
        print("-- Generation %i --" % g)

        # Select the next generation individuals
        offspring = toolbox.select(population, len(population))

        # Clone the selected individuals
        offspring = list(map(toolbox.clone, offspring))

        # Apply crossover on the offspring
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            # cross two individuals with probability CXPB
            if random.random() < CXPB:
                toolbox.mate(child1, child2)
                # Fitness values of the children must be recalculated later
                del child1.fitness.values
                del child2.fitness.values

        # Mutate the offspring, Repair if necessary
        for child in offspring:
            # Mutate an individual with probability MUTPB
            if random.random() < MUTPB:
                toolbox.mutate(list(child))
                del child.fitness.values

        # Create a list of mutated offsprings, which can be handled by pool
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        invalid_list = [list(ind) for ind in invalid]

        # Repair if necessary
        n_invalid_list = toolbox.map(toolbox.repair, invalid_list)

        '''
        # Do local improvements via hill climbing
        n_invalid_list = toolbox.map(toolbox.improve, n_invalid_list)
        print("Repaired children improved.")
        '''

        # Map repaired/improved code to old code for revising population
        ind_mapping = {}
        for ind, n_ind in zip(invalid_list,n_invalid_list):
            str_ind = ''.join(str(e) for e in ind)
            str_n_ind = ''.join(str(e) for e in n_ind)
            ind_mapping[str_ind] = str_n_ind

        # Evaluate the individuals with an invalid fitness
        fitnesses = toolbox.map(toolbox.evaluate, n_invalid_list)
        for ind, fit in zip(invalid, fitnesses):
            str_ind = ''.join(str(e) for e in ind)
            ind[:] = list(ind_mapping[str_ind])
            ind.fitness.values = [fit]

        '''
        # The population is entirely replaced by the offspring
        population[:] = offspring
        '''

        # Add offspring to population
        population += offspring

        '''
        # Clone n best from population as elite to be impoved through hill climbing
        n_ = 5
        elite = [list(ind) for ind in tools.selBest(population, n_)]
        imp_elite = toolbox.map(toolbox.improve, elite)
        fitness_elite = toolbox.map(toolbox.evaluate, imp_elite)
        final_elite = list(map(creator.Individual, imp_elite))
        for ind, fit in zip(final_elite, fitness_elite):
            ind.fitness.values = [fit]
        population += final_elite
        print("Elite selected and improved.")
        '''
        # Trim population
        population = tools.selBest(population, pop_size)

        best_ind = tools.selBest(population, 1)[0]
        str_ind = ''.join(str(x) for x in best_ind)
        print("Best individual is %s, %s" % (str_ind, best_ind.fitness.values))
        #best_network = decode(best_ind,list(scoring_method.state_names))
        #pprint(list(best_network.edges()))

        # Gather all the fitnesses in one list and print the stats
        fits = [ind.fitness.values[0] for ind in population]
        record.append(stats.compile(population))
        print(record[-1])

        # Test if statistics are still changing; if not, break
        if len(record)>1:
            delta = {key: record[-2][key] - record[-1].get(key, 0) for key in record[-2].keys()}
            if all(value<1e-8 for value in delta.values()):
                break

        print("Time: "+"{:7.3f}".format(time.time()-start))
        g += 1 # Next generation

    print("-- End of (successful) evolution --")

    best_ind = tools.selBest(population, 1)[0]
    print("Best individual is %s, %s" % (''.join(str(x) for x in best_ind), best_ind.fitness.values))
    best_network = decode(best_ind,list(scoring_method.state_names))

    first_node = list(best_network.nodes())[0]
    if type(first_node) is not tuple and '_' not in first_node:
        print("Improving best individual")
        imp_best_ind = toolbox.improve(list(best_ind))
        final_best_ind = creator.Individual(imp_best_ind)
        final_best_ind.fitness.values = [toolbox.evaluate(final_best_ind)]
        print("Improved Best individual is %s, %s" % (''.join(str(x) for x in final_best_ind), final_best_ind.fitness.values))
        best_network = decode(final_best_ind,list(scoring_method.state_names))
    else:
        best_network = nx.relabel_nodes(best_network, retuple_map(best_network))

    pprint(list(best_network.edges()))


    print("Time: "+"{:7.3f}".format(time.time()-start))
    return best_network



#
# Main driver
#

if __name__ == "__main__":
    random.seed(916)

    #load_data("C:\\Users\\James Matthew\\Documents\\coral_bn.csv")
    #load_data("coral_bn_small.csv")
    #load_data("coral_bn.csv")
    #load_data("econ_2.csv")
    #load_data("econ_.csv")
    #load_data("data_bn.csv")
    #'''

    # data = pd.read_csv(filename)

    nodes = list('ABCDE')
    periods = [0,1]
    nodes_dynamic = list(itertools.product(nodes,periods))
    prob = 0.5

    print("Prior Network")
    g1 = random_dag(nodes=nodes,edge_prob=prob)
    random_binary_weights(g1)
    print(list(g1.nodes()))
    for e in list(nx.topological_sort(nx.line_graph(g1))):
        print("((%r,0),(%r,0))" % (e[0],e[1]) + str(g1.get_edge_data(e[0],e[1])))

    nx.draw_networkx(g1)
    plt.show()
    print()

    print("Transition Network")
    g2 = random_2dag(nodes=nodes,edge_prob=prob)
    random_binary_weights(g2)
    for e in list(nx.topological_sort(nx.line_graph(g2))):
        print("((%r,%r),(%r,%r))" % (e[0][0],e[0][1],e[1][0],e[1][1]) + str(g2.get_edge_data(e[0],e[1])))
    nx.draw_networkx(g2)
    plt.show()
    print()

    print("Dynamic Bayesian Network")
    g3 = unroll(g1,g2,5)
    print(list(g3.nodes()))
    for e in list(nx.topological_sort(nx.line_graph(g3))):
        print("((%r,%r),(%r,%r))" % (e[0][0],e[0][1],e[1][0],e[1][1]) + str(g3.get_edge_data(e[0],e[1])))
    nx.draw_networkx(g3)
    plt.show()
    print()

    print("Data generated from Dynamic Bayesian Network")
    d_data = dynamic_random_data(g1,g2,5,7,nodes,0.1)
    data =  d_data.copy().drop(['time','obs'], 1)
    print(data)
    d_data = wide_data(d_data,2)
    d_data = d_data.drop(['time','obs'], 1)
    d_data = d_data.rename(columns=detuple_map(d_data))
    print(d_data)
    print()

    ESS = 10 # equivalent sample size

    size = int(input("Population? "))

    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    stats = setup_stats()

    print("--------------------------------------------------------------")
    print("Creating prior network")
    method = BdeuScore(data,equivalent_sample_size=ESS)
    #method = BicScore(data)
    #method = K2Score(data)
    set_scoring_method(method) # changes scoring_method (global)
    toolbox = setup_toolbox()
    prior = ga_for_dbn(toolbox=toolbox,stats=stats,pop_size=size)

    print("--------------------------------------------------------------")
    print("Creating transition network")
    method = BdeuScore(d_data,equivalent_sample_size=ESS)
    #method = BicScore(d_data)
    #method = K2Score(d_data)
    set_scoring_method(method) # changes scoring_method (global)
    toolbox = setup_toolbox()
    transition = ga_for_dbn(toolbox=toolbox,stats=stats,pop_size=size)

    print("--------------------------------------------------------------")
    print("Connecting two networks to produce dynamic bayesian network")
    best_network = unroll(prior,transition,2)
    print(list(best_network.nodes()))
    pprint(list(best_network.edges()))

    '''
    distance = nx.graph_edit_distance(rand_dag, best_network)
    print("Edit distance : "+str(distance))
    '''

    model = BayesianModel()
    model.add_nodes_from(sorted(best_network.nodes()))
    model.add_edges_from(sorted(best_network.edges()))
    d_data = d_data.rename(columns=retuple_map(d_data))
    estimator = BayesianEstimator(model, d_data)
    parameter = estimator.get_parameters(prior_type='BDeu', equivalent_sample_size=ESS)
    #parameter = estimator.get_parameters(prior_type='K2')
    for param in parameter:
        print(param)
    cpds = model.get_cpds()
    for cpd in cpds:
        print(cpd)

    '''
    dynamic_model = DynamicBayesianNetwork()
    dynamic_model.add_nodes_from(sorted(best_network.nodes()))
    dynamic_model.add_edges_from(sorted(best_network.edges()))
    estimator = BayesianEstimator(dynamic_model, d_data)
    parameter = estimator.get_parameters(prior_type='BDeu', equivalent_sample_size=ESS)
    #parameter = estimator.get_parameters(prior_type='K2')
    for param in parameter:
        print(param)
    cpds = dynamic_model.get_cpds()
    for cpd in cpds:
        print(cpd)
    '''
