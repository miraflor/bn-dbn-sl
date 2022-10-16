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
from pgmpy.models import BayesianNetwork, DynamicBayesianNetwork
from pgmpy.factors.discrete import TabularCPD, State
#from pgmpy.estimators import StructureEstimator, ConstraintBasedEstimator, ExhaustiveSearch
from pgmpy.estimators import BayesianEstimator, BDeuScore, HillClimbSearch, K2Score, BicScore
from pgmpy.sampling import BayesianModelSampling
from pgmpy.readwrite import XMLBIFReader, XMLBIFWriter
from pprint import pprint

path = 'C:\\Users\\James Matthew\\Documents\\thesis'

# CPU cores to use
cores = mp.cpu_count()-2 # uses 5 cores
#cores = 1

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

# NOTE: review detuple_map, retuple_map

def detuple_map(obj):
    return {(var[0],var[1]):var[0]+'_'+str(var[1]) for var in list(obj)}

def retuple_map(obj):
    return {var:(var.split('_')[0],int(var.split('_')[1])) for var in list(obj)}

'''

Functions on networks and DAGs

'''

def random_normal_weights(network, mu=0, sigma=1):
    """
    Assigns normally distributed random weights of mean mu and variance sigma
    to the network edges.

    Parameters
    ----------
    network: An nx.DiGraph() object

    mu: Mean

    sigma:  Standard deviation

    """

    weights = iter(np.random.normal(mu, sigma, len(network.edges())))
    for edge in network.edges():
        network[edge[0]][edge[1]]['weight'] = next(weights)
    #return network

def sigmoid_binary_cpds(network):
    """
    Creates a list of CPDs by applying the sigmoid function to the weights
    of a network with nodes of binary state.

    Parameters
    ----------
    network: An nx.DiGraph() object

    Returns
    -------
    cpds: a list of objects of type TabularCPD containing the probability
        distribution of nodes based on the combination of values of their
        parent nodes.

    """

    cpds = []
    for node in network.nodes():
        parents = list(network.predecessors(node))
        comb = 2**len(parents)
        table = np.zeros(comb)
        up = comb*2
        for i in range(0,comb):
            c = format(i+up, '#0'+str(len(parents))+'b')[4:]
            sum = 0
            for j in range(0,len(c)):
                weight = network[parents[j]][node]['weight']
                #print(parents[j]+"-"+str(c[j])+"-"+str(weight))
                sum += weight*int(c[j])
            table[i] = 1/(1+math.exp(-sum))
        cpd_table = [table, 1-table]
        cpd = TabularCPD(node,2,cpd_table,evidence=parents,
            evidence_card=[2]*len(parents))
        cpds.append(cpd)
    return cpds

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
    #dag1 = nx.DiGraph()
    #dag1.add_nodes_from(nodes1)
    dag_new = nx.compose(dag0,dag1)
    # Generate all possible combinations of (Var,0)->(Var,1), but add
    # to dag only with probability edge_prob
    for element in itertools.product(nodes0,nodes1):
        if random.random()<edge_prob:
            dag_new.add_edge(element[0],element[1])
    return dag_new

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

Functions on DAG encodings (multiprocessing)

Multiprocessing way of generating an initial pool of unique random codes.
This is not necessary if user opts to use random_codes() function above,
but this is very useful if generating more than 10,000 codes, especially
since it becomes increasingly slower trying to produce a random code that
is unique from the list of random codes you already produced.

'''

# Global Values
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
    count = 0
    while True:
        count += 1
        code = random_code(nodes)
        if code not in init_codes or count>2**(len(nodes)*(len(nodes)-1)):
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
    nodes = list(_scoring_method.state_names)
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

DEAP functions

'''

# Global Values
_mutual = {} # mutual information, needed for the repair operator
_scoring_method = None
_score_db = {}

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
        # Repair all edges from present to past, past to past
        edges = list(network.edges())
        for edge in edges:
            # Retuple each edge
            t_edge = [(node.split('_')[0],int(node.split('_')[1])) for node in edge]
            '''
            if t_edge[0][1]>t_edge[1][1] or (t_edge[0][1]==0 and t_edge[1][1]==0):
                network.remove_edge(edge[0],edge[1])
            '''
            # If past to past, remove edge
            if t_edge[0][1]==0 and t_edge[1][1]==0:
                network.remove_edge(edge[0],edge[1])
            # If present to past, try flipping first
            elif t_edge[0][1]>t_edge[1][1]:
                network.remove_edge(edge[0],edge[1])
                network.add_edge(edge[1],edge[0])
                #  Check if cyclic. If cyclic, remove edge.
                #if not nx.is_directed_acyclic_graph(network):
                #    network.remove_edge(edge[1],edge[0])

    # Ensure DAG
    sorted_mutual = sorted(_mutual.items(), key=lambda x:x[1])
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
    model = BayesianNetwork()
    model.add_nodes_from(sorted(network.nodes()))
    model.add_edges_from(sorted(network.edges()))
    est = HillClimbSearch(_scoring_method.data)
    best_model = est.estimate(start_dag=model, scoring_method=_scoring_method)
    new_code = list(encode(best_model,nodes))
    #code[:] = new_code
    return new_code

def score_code(code):
    """
    Computes a score to measure how well the given `BayesianNetwork`, constructed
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
    if code_string in _score_db:
        score = _score_db[code_string]
    else:
        #start = time.time()
        #repair_code(code) # repair first
        nodes = list(_scoring_method.state_names)
        network = decode(code,nodes)
        labeded_network = add_labels(network=network,nodes=nodes)
        model = BayesianNetwork()
        model.add_nodes_from(sorted(labeded_network.nodes()))
        model.add_edges_from(sorted(labeded_network.edges()))
        score = _scoring_method.score(model)
        _score_db[code_string] = score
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
    global _mutual
    variables = data.columns.values.tolist()
    for x in variables:
        for y in variables:
            _x = data[x].tolist()
            _y = data[y].tolist()
            _mutual[x+","+y] = mutual_info_score(_x,_y)

def init_deap_pool(scoring_method, score_db, mutual):
    """
    Ensures that multiple processes can access scoring_method, score_db, and
    mutual in pool-map.

    """
    global _scoring_method, _mutual, _score_db
    _scoring_method = scoring_method
    _score_db = score_db
    _mutual = mutual

def setup_toolbox(scoring_method):
    """
    Generates the toolbox for the DEAP genetic algorithm. All operators
    for map, mate, mutate, evaluate, repair, improve, and select will be
    set and configured here.

    Before generating the toolbox, 1) the global variable for the preferred
    scoring method, selected from BDeu (Bayesian Dirichlet Equivalent with
    Uniform Priors), Bayesian Information Criterion (BIC), and K2 Score is
    set here. The Pandas DataFrame object is now within the scoring_method,
    and in the case of BDeuScore, the ESS (equivalent Sample size).

    Since the scoring method also contains the DataFrame,2) fill_mutual is
    also called to create the mutual information table for each variable using
    _scoring_method.data.

    Parameters
    ----------

    scoring_method: Instance of a `StructureScore`-subclass
        An instance of `K2Score`, `BDeuScore`, or `BicScore`.


    Returns
    -------
    toolbox: A base.Toolbox() object for DEAP

    """

    global _scoring_method
    _scoring_method = scoring_method # Sets global variable _scoring_method
    fill_mutual(scoring_method.data) # sets global variable _mutual

    # Creates an instance of DEAP toolbox
    toolbox = base.Toolbox()

    # Map for multiprocessing
    pool = mp.Pool(
        processes=cores,
        initializer=init_deap_pool,
        initargs=(_scoring_method, _score_db, _mutual)
    )
    toolbox.register("map", pool.map)

    # Functions from DEAP
    toolbox.register("mate", tools.cxTwoPoint) # Crossover operator
    toolbox.register("mutate", tools.mutUniformInt, low=0, up=2, indpb=0.1) # Mutation operator

    # Custom functions
    nodes = list(_scoring_method.state_names)
    toolbox.register("evaluate", score_code) # Objective function
    toolbox.register("repair", repair_code, nodes=nodes) # Repair operator
    toolbox.register("improve", improve_code, nodes=nodes) # Hill climbing operator

    # Operator for selecting individuals for breeding the next
    # generation: each individual of the current generation
    # is replaced by the 'fittest' (best) of three individuals
    # drawn randomly from the current generation.
    toolbox.register("select", tools.selTournament, tournsize=3)

    return toolbox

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
                if len(child1)>1 and len(child1)>1:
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

        # The population is entirely replaced by the offspring
        population[:] = offspring

        '''
        # Add offspring to population
        population += offspring
        '''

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
    best_network = decode(best_ind,list(_scoring_method.state_names))

    first_node = list(best_network.nodes())[0]
    if type(first_node) is not tuple and '_' not in first_node:
        print("Improving best individual")
        imp_best_ind = toolbox.improve(list(best_ind))
        final_best_ind = creator.Individual(imp_best_ind)
        final_best_ind.fitness.values = [toolbox.evaluate(final_best_ind)]
        print("Improved best individual is %s, %s" % (''.join(str(x) for x in final_best_ind), final_best_ind.fitness.values))
        best_network = decode(final_best_ind,list(_scoring_method.state_names))
    else:
        best_network = nx.relabel_nodes(best_network, retuple_map(best_network))

    pprint(list(best_network.edges()))

    print("Time: "+"{:7.3f}".format(time.time()-start))
    return best_network

'''

Functions on BayesianNetworks
NOTE: Review detuple/retuple.

'''
def detuple_BayesianNetwork(model):
    new_model = BayesianNetwork()
    for node in model.nodes():
        new_model.add_node(node[0]+'_'+str(node[1]))
    for edge in model.edges():
        x = edge[0][0]+'_'+str(edge[0][1])
        y = edge[1][0]+'_'+str(edge[1][1])
        new_model.add_edge(x, y)
    for cpd in model.get_cpds():
        new_variables = [x[0]+'_'+str(x[1]) for x in cpd.variables]
        evidence = new_variables[1:] if len(new_variables)>1 else None
        evidence_card = cpd.cardinality[1:] if len(new_variables)>1 else None
        new_cpd = TabularCPD(new_variables[0], cpd.variable_card, cpd.get_values(),
             evidence=evidence, evidence_card=evidence_card)
        new_model.add_cpds(new_cpd)
    return new_model

def retuple_BayesianNetwork(model):
    new_model = BayesianNetwork()
    for node in model.nodes():
        new_model.add_node((node.split('_')[0],int(node.split('_')[1])))
    for edge in model.edges():
        x = (edge[0].split('_')[0],int(edge[0].split('_')[1]))
        y = (edge[1].split('_')[0],int(edge[1].split('_')[1]))
        new_model.add_edge(x, y)
    for cpd in model.get_cpds():
        new_variables = [(x.split('_')[0],int(x.split('_')[1])) for x in cpd.variables]
        evidence = new_variables[1:] if len(new_variables)>1 else None
        evidence_card = cpd.cardinality[1:] if len(new_variables)>1 else None
        new_cpd = TabularCPD(new_variables[0], cpd.variable_card, cpd.get_values(),
             evidence=evidence, evidence_card=evidence_card)
        new_model.add_cpds(new_cpd)
    return new_model

def create_BayesianNetwork(network, cpds=None, data=None, prior_type='BDeu', equivalent_sample_size=5, pseudo_counts=None):
    """
    Creates a BayesianNetwork object from a specified directed acyclic graph and
    a list of conditional probability distributions (CPD) if provided.

    Parameters
    ----------
    network:  A nx.DiGraph() object representing a DAG that encodes a BN

    cpds:  A list of pgmpy TabularCPD object representing Conditional
        Probability Distributions (CPD) (optional)

    data: A Pandas DataFrame object containing the data from which the CPDs
        will be learned if the CPDs do not exist; if data and cpds are both
        none, then the model won't have any CPDs (optional)

    prior_type: 'dirichlet', 'BDeu', or 'K2'
        string indicting which type of prior to use for the model parameters.
        - If 'prior_type' is 'dirichlet', the following must be provided:
            'pseudo_counts' = dirichlet hyperparameters; a dict containing, for each variable, a list
             with a "virtual" count for each variable state, that is added to the state counts.
             (lexicographic ordering of states assumed)
        - If 'prior_type' is 'BDeu', then an 'equivalent_sample_size'
            must be specified instead of 'pseudo_counts'. This is equivalent to
            'prior_type=dirichlet' and using uniform 'pseudo_counts' of
            `equivalent_sample_size/(node_cardinality*np.prod(parents_cardinalities))` for each node.
            'equivalent_sample_size' can either be a numerical value or a dict that specifies
            the size for each variable seperately.
        - A prior_type of 'K2' is a shorthand for 'dirichlet' + setting every pseudo_count to 1,
            regardless of the cardinality of the variable.
        If cpds list is provided, then these parameters can be left blank.

    Returns
    -------
    model: A pgmpy BayesianNetwork object

    """

    # Create BayesianNetwork
    model = BayesianNetwork()
    model.add_nodes_from(sorted(network.nodes()))
    model.add_edges_from(sorted(network.edges()))
    # Add CPDs from list cpds
    if cpds is not None:
        for cpd in cpds:
            model.add_cpds(cpd)
    # Create CPDs from data if there are no CPDs
    elif data is not None:
        # If there is data, generate CPDs using Bayesian estimation with given
        # prior type, equivalent sample size, and pseudo counts
        estimator = BayesianEstimator(model, data)
        parameter = estimator.get_parameters(
            prior_type=prior_type,
            equivalent_sample_size=equivalent_sample_size,
            pseudo_counts=pseudo_counts
        )
        for param in parameter:
            model.add_cpds(param)
    return model

def unroll_BayesianNetwork(prior_BN, transition_BN, T):
    """
    "Unrolls" a prior BN and a transition BN into a T-period DBN.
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
    prior_BN:  A pgmpy BayesianNetwork object representing the Bayesian
        network that specifies the distribution over initial states Xi[0].
        Note: prior_BN nodes should not be tuples as the function itself
        will convert them into tuples.

    transition_BN:  A pgmpy BayesianNetwork object representing the Bayesian
        network over variables Xi[0] U Xi[1] that specifies the transition
        probability P(Xi[t+1]|Xj[t+1],Xk[t]) for all i,j,k.
        Note: transition_BN nodes should be tuples, with the first element
        corresponding to the nodes of prior_BN and the second element
        taken from [0,1].

    T: A positive integer to control the finite interval [0,T] the network
        will be unrolled.

    Returns
    -------
    dbn: A pgmpy BayesianNetwork object representing the unrolled network
        from prior_BN and transition_BN given interval [0,T]

    """
    dbn = BayesianNetwork()

    # Load prior network (nodes, edges, CPDs), with index 0
    for node in prior_BN.nodes():
        dbn.add_node((node,0))
    for edge in prior_BN.edges():
        dbn.add_edge((edge[0],0), (edge[1],0))
    for cpd in prior_BN.get_cpds():
        new_variables = [(x,0) for x in cpd.variables]
        evidence = new_variables[1:] if len(new_variables)>1 else None
        evidence_card = cpd.cardinality[1:] if len(new_variables)>1 else None
        new_cpd = TabularCPD(new_variables[0], cpd.variable_card, cpd.get_values(),
             evidence=evidence, evidence_card=evidence_card)
        dbn.add_cpds(new_cpd)

    # Grow the network across time, incrementing edges but with same CPDs
    for t in range(0,T+1):
        for node in transition_BN.nodes():
            dbn.add_node((node[0],node[1]+t))
        for edge in transition_BN.edges():
            dbn.add_edge((edge[0][0],edge[0][1]+t),(edge[1][0],edge[1][1]+t))
        for cpd in transition_BN.get_cpds():
            new_variables = [(x[0],x[1]+t) for x in cpd.variables]
            evidence = new_variables[1:] if len(new_variables)>1 else None
            evidence_card = cpd.cardinality[1:] if len(new_variables)>1 else None
            new_cpd = TabularCPD(new_variables[0], cpd.variable_card, cpd.get_values(),
                 evidence=evidence, evidence_card=evidence_card)
            exists = False
            # If dependent variable exists, then don't add CPD anymores
            for existing_cpd in dbn.get_cpds():
                if new_cpd.variable == existing_cpd.variable:
                    exists = True
                    break
            if not exists:
                dbn.add_cpds(new_cpd)

    return dbn

def report_BayesianNetwork(model, print_nodes=True, print_edges=True, print_cpds=True, viz_model=True):
    """
    Reports on a BayesianNetwork object by printing the nodes, edges, and
    conditional probability distributions, as well as visualizing the model.

    Parameters
    ----------
    model: A pgmpy BayesianNetwork object

    print_nodes:  If false, then the nodes will not be printed. (optional)

    print_edges: If false, then the edges will be not printed. (optional)

    print_cpds: If false, then the conditional probability distributions will
        not be not printed. (optional)

    viz_model: If false, then the network will not be visualized (optional)

    """

    print("Model --------------------")
    if print_nodes:
        print("Nodes: ")
        print(list(model.nodes()))
    if print_edges:
        print("Edges: ")
        pprint(list(model.edges()))
        '''
        for e in list(nx.topological_sort(nx.line_graph(model))):
            print("((%r,0),(%r,0))" % (e[0],e[1]) +
                str(model.get_edge_data(e[0],e[1])))
        for e in list(nx.topological_sort(nx.line_graph(model))):
            print("((%r,%r),(%r,%r))" % (e[0][0],e[0][1],e[1][0],e[1][1]) +
                str(g2_model.get_edge_data(e[0],e[1])))
        '''
    if print_cpds and len(list(model.nodes()))<6:
        print("Conditional Probability Tables: ")
        for cpd in model.get_cpds():
            print(cpd)
    print("--------------------------")
    if viz_model:
        pos = nx.shell_layout(model)
        #pos = nx.drawing.nx_agraph.graphviz_layout(model)
        nx.draw(model, pos, with_labels=True, arrows=True)
        #plt.ion()
        plt.show(block=False)

def compare_BayesianNetworks(model1, model2, scoring_method=None):
    """
    Compares two BayesianNetwork objects by checking if their underlying DAGS are
    I-equivalent (Two graphs G1 and G2 are said to be I-equivalent if they have
    same skeleton and have same set of immoralities). The function then computes
    for the edit distance of the underlying DAG. It also gets the skeleton and
    the moralized graphs of the two DAGS and check if they are isomorphic, then
    computes for their edit distance. The immoralities are also compared.
    Finally, the  structure scores of the two are compared using pgmpy's
    StructureScore object (either K2Score, BDeuScore, BicScore).

    Parameters
    ----------
    model1: A pgmpy BayesianNetwork object

    model2: A pgmpy BayesianNetwork object

    scoring_method: Instance of a `StructureScore`-subclass
        An instance of `K2Score`, `BDeuScore`, or `BicScore`.

    """

    print("--------------------------------------------------------------")
    print("Comparing the two models")
    print()

    # I-Equivalence
    print("Is I-equivalent?: " + str(model1.is_iequivalent(model2)))
    distance = nx.graph_edit_distance(model1, model2)
    print("Edit distance of graphs: "+str(distance))
    print("Intersection: ")
    print(list(set(model1.edges()) & set(model2.edges())))
    print("Symmetric difference: ")
    print(list(set(model1.edges()).symmetric_difference(set(model2.edges()))))
    print()

    # Skeleton
    model1_s = model1.to_undirected()
    model2_s = model2.to_undirected()
    #print("Are skeletons isomorphic?: " + str(nx.is_isomorphic(model1_s, model2_s)))
    skeletons = nx.algorithms.isomorphism.GraphMatcher(model1_s, model2_s)
    print("Are skeletons isomorphic?: " + str(skeletons.is_isomorphic()))
    print("Skeletons' mapping")
    print(skeletons.mapping)
    distance = nx.graph_edit_distance(model1_s, model2_s)
    print("Edit distance of skeletons: "+str(distance))
    print("Intersection: ")
    print(list(set(model1_s.edges()) & set(model2_s.edges())))
    print("Symmetric difference: ")
    print(list(set(model1_s.edges()).symmetric_difference(set(model2_s.edges()))))
    print()

    # Moralized graphs and immoralities
    model1_m = model1.moralize()
    model2_m = model2.moralize()
    #print("Are moralized graphs isomorphic?: " + str(nx.is_isomorphic(model1_m, model2_m)))
    moralized_graphs = nx.algorithms.isomorphism.GraphMatcher(model1_m, model2_m)
    print("Are moralized graphs isomorphic?: " + str(moralized_graphs.is_isomorphic()))
    print("Moralized graphs' mapping")
    print(moralized_graphs.mapping)
    model1_im = model1.get_immoralities()
    model2_im = model2.get_immoralities()
    print("Are immoralities the same?: " + str(model1_im==model2_im))
    print("Intersection of immoralities: ")
    print(list(set(model1_im) & set(model2_im)))
    print("Symmetric difference: ")
    print(list(set(model1_im).symmetric_difference(set(model2_im))))
    print()

    # Structure Score
    distance = nx.graph_edit_distance(model1_m, model2_m)
    print("Edit distance of moralized graphs: "+str(distance))
    if scoring_method is not None:
        score1 = scoring_method.score(model1)
        score2 = scoring_method.score(model2)
        print("Score of model 1: "+str(score1))
        print("Score of model 2: "+str(score2))
        print("Difference of scores: "+str(score1-score2))

    print()
    print("--------------------------------------------------------------")

'''

Functions on data

'''

def samples_to_data(samples):
    """
    Transforms samples data (a dataframe object output  of an inference
    procedure on BayesianModelSampling object - either forward_sample,
    likelihood_weighted_sample, or rejection_sample), into a dataframe object
    with column 'obs' and 'time', with 'time' as the first column, and 'obs'
    denoting the observation of the variable set at time 'time'. Thus, the
    number of 'obs' should be constant in time.

    Parameters
    ----------
    samples: Pandas DataFrame object that is an output of an inference
        procedure (forward_sample, likelihood_weighted_sample, or
        rejection_sample) on a BayesianModelSampling object

    Returns
    -------
    data: Pandas DataFrame object with columns 'time', 'obs', and a
        column for each variable (now have tuples as column names)

    """
    vars = list(dict.fromkeys([col.split('_')[0] for col in samples.columns]))
    times = list(dict.fromkeys([col.split('_')[1] for col in samples.columns]))
    data = None
    for time in times:
        slice = samples.filter(regex='_'+time+'$')
        slice.columns = vars
        slice.insert(0, 'time', time)
        slice.insert(1, 'obs', list(range(1,len(slice)+1)))
        if data is None:
            data = slice.copy()
        else:
            pd.concat([data, slice], ignore_index=True)
            #data = data.append(slice, ignore_index=True)
    return data

def unroll_data(dynamic_data, T):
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


'''

Main function

'''
def main():

    #load_data("C:\\Users\\James Matthew\\Documents\\coral_bn.csv")
    #load_data("coral_bn_small.csv")
    #load_data("coral_bn.csv")
    #load_data("econ_2.csv")
    #load_data("econ_.csv")
    #load_data("data_bn.csv")
    #'''

    # data = pd.read_csv(filename)

    var_num = int(input("How many variables?: "))
    nodes = []
    for i in range(0,var_num):
        nodes.append("X"+str(i))
    #nodes = list('A')
    periods = [0,1]
    nodes_dynamic = list(itertools.product(nodes,periods))
    prob = 0.5

    print("Prior Network")
    g1 = random_dag(nodes=nodes,edge_prob=prob)
    random_normal_weights(g1, sigma=2)
    cpds = sigmoid_binary_cpds(g1)
    g1_model = create_BayesianNetwork(g1,cpds=cpds)
    report_BayesianNetwork(g1_model)

    print("Transition Network")
    g2 = random_2dag(nodes=nodes,edge_prob=prob)
    random_normal_weights(g2, sigma=2)
    cpds = sigmoid_binary_cpds(g2)
    g2_model = create_BayesianNetwork(g2,cpds=cpds)
    report_BayesianNetwork(g2_model)

    print("Dynamic Bayesian Network")
    T = int(input("How many time periods to unroll?: "))
    g3_model = unroll_BayesianNetwork(g1_model,g2_model,T)
    report_BayesianNetwork(g3_model)

    '''
    Sampling
    '''

    size = int(input("How many samples per time period?: "))

    g3_model_2 = detuple_BayesianNetwork(g3_model)
    #inference = BayesianModelSampling(g3_model)
    report_BayesianNetwork(g3_model_2)
    input()
    inference = BayesianModelSampling(g3_model_2)
    #samples = inference.forward_sample(size=size)
    #samples = inference.likelihood_weighted_sample(size=size)
    samples = inference.rejection_sample(size=size, show_progress=False)
    samples = samples.reindex(columns=g3_model_2.nodes())
    print(samples)
    input()
    data = samples_to_data(samples)

    static_data =  data.copy().drop(columns=['time','obs'])
    print(data)
    input()
    dynamic_data = unroll_data(data,2)
    df_wide = pd.pivot(data, index='obs', columns='time')

    print("Data generated from Dynamic Bayesian Network")

    print("--------------------------------------------------------------")
    print("Learning the network through Genetic Algorithm")

    size = int(input("Population?: "))

    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    stats = setup_stats()

    ESS = 10 # equivalent sample size

    print("--------------------------------------------------------------")
    print("Creating prior network")
    print(static_data.head())
    prior_method = BDeuScore(static_data,equivalent_sample_size=ESS)
    #prior_method = BicScore(static_data)
    #prior_method = K2Score(static_data)
    toolbox = setup_toolbox(prior_method)
    prior = ga_for_dbn(toolbox=toolbox, stats=stats, pop_size=size)
    prior_BN = create_BayesianNetwork(prior, data=static_data, prior_type='BDeu', equivalent_sample_size=ESS)
    #prior_BN = create_BayesianNetwork(prior, data=static_data, prior_type='K2')

    print("Learned Prior Model: ")
    report_BayesianNetwork(prior_BN)
    print("Original Prior Model: ")
    report_BayesianNetwork(g1_model)
    compare_BayesianNetworks(prior_BN, g1_model, scoring_method=prior_method)

    writer = XMLBIFWriter(prior_BN)
    writer.write_xmlbif(filename=path+'\\prior_BN.xmlbif')
    #distance = nx.graph_edit_distance(prior_BN.moralize(), g1_model.moralize())
    #print("Edit distance : "+str(distance))

    print("--------------------------------------------------------------")
    print("Creating transition network")
    print(dynamic_data.head())
    d_data = dynamic_data.copy().rename(columns=detuple_map(dynamic_data))
    transition_method = BDeuScore(d_data,equivalent_sample_size=ESS)
    #transition_method = BicScore(d_data)
    #transition_method = K2Score(d_data)
    toolbox = setup_toolbox(transition_method)
    transition = ga_for_dbn(toolbox=toolbox, stats=stats, pop_size=size)
    transition = nx.relabel_nodes(transition,detuple_map(transition))
    transition_BN = create_BayesianNetwork(transition, data=d_data, prior_type='BDeu', equivalent_sample_size=ESS)
    #transition_BN = create_BayesianNetwork(transition, data=d_data, prior_type='K2')
    transition_BN = retuple_BayesianNetwork(transition_BN)

    print("Learned Transition Model: ")
    report_BayesianNetwork(transition_BN)
    print("Original Transition Model: ")
    report_BayesianNetwork(g2_model)
    compare_BayesianNetworks(
        detuple_BayesianNetwork(transition_BN),
        detuple_BayesianNetwork(g2_model),
        scoring_method=transition_method
    )

    writer = XMLBIFWriter(detuple_BayesianNetwork(transition_BN))
    writer.write_xmlbif(filename=path+'\\transition_BN.xmlbif')

    print("-----Summary report-------------------------------------------")
    print("Original Model (Prior)")
    report_BayesianNetwork(g1_model, print_cpds=False, viz_model=False)
    print("Learned Model (Prior)")
    report_BayesianNetwork(prior_BN, print_cpds=False, viz_model=False)
    compare_BayesianNetworks(prior_BN, g1_model, scoring_method=prior_method)

    print("-----Summary report-------------------------------------------")
    print("Original Model (Transition)")
    report_BayesianNetwork(g2_model, print_cpds=False, viz_model=False)
    print("Learned Model (Transition)")
    report_BayesianNetwork(transition_BN, print_cpds=False, viz_model=False)
    compare_BayesianNetworks(
        detuple_BayesianNetwork(transition_BN),
        detuple_BayesianNetwork(g2_model),
        scoring_method=transition_method
    )

    print("--------------------------------------------------------------")
    print("Connecting two networks to produce dynamic bayesian network")
    unroll_periods = input("How many periods to unroll: ")
    tbn = unroll_BayesianNetwork(prior_BN,transition_BN,int(unroll_periods))
    report_BayesianNetwork(tbn, print_cpds=False)
    writer = XMLBIFWriter(detuple_BayesianNetwork(tbn))
    writer.write_xmlbif(filename=path+'\\tbn.xmlbif')

#
# Main driver
#

if __name__ == "__main__":
    #random.seed(10311985)
    main()
