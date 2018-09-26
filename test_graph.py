import networkx as nx, pandas as pd, numpy as np, random, itertools, math
import matplotlib.pyplot as plt
from pprint import pprint
from collections import Sequence
from itertools import repeat

# Solve the mutual information matrix
def fill_mutual(data):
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

    nodes: list of nodes for the DAGs

    Returns
    -------
    dag: The same nx.DiGraph() object but with labels corresponding to the
        the order of node name in nodes

    """
    mapping = {v: k for v, k in enumerate(nodes)}
    new_network = nx.relabel_nodes(network,mapping)
    return new_network

def adjacency_matrix(network,nodes):
    # This way of getting adjacency matrix does not respect
    # node order. We need to device a different one
    #return nx.adjacency_matrix(network).toarray()
    nodelist = list(network.nodes())
    nodelist.sort()
    adjmat = np.zeros((len(nodelist),len(nodelist)))
    for x in nodelist:
        for y in nodelist:
            if network.has_edge(x,y):
                adjmat[nodes.index(x),nodes.index(y)] = 1
    return adjmat

def encode(network,nodes):
    adjacency = adjacency_matrix(network,nodes)
    l = adjacency.shape[0]
    chromosome = []
    for i in range(0,l):
        for j in range(i+1,l):
            if adjacency[i][j]==1:
                chromosome.append(1)
            elif adjacency[j][i]==1:
                chromosome.append(2)
            else:
                chromosome.append(0)
    return chromosome

def decode(code,nodes):
    c_size = len(code)
    splice = int(math.sqrt(0.25+2*c_size)-0.5)+1
    g = nx.DiGraph()
    g.add_nodes_from(range(0,splice))
    slice = 0
    start = 1
    while splice>0:
        from_ = start-1
        edgeList = code[slice:slice+splice-1]
        for i in range(0,len(edgeList)):
            edge = int(edgeList[i])
            if edge>=1:
                to_ = start+i
                if edge==1:
                    g.add_edge(from_,to_)
                elif edge==2:
                    g.add_edge(to_,from_)
        start += 1
        slice = slice+splice-1
        splice -= 1
    return add_labels(network=g,nodes=nodes)

def random_dag(nodes, edge_prob=None):
    while True:
        if edge_prob == None:
            edge_prob = random.random() # Probability of edge creation
        g = nx.fast_gnp_random_graph(len(nodes),edge_prob,directed=True)
        dag = nx.DiGraph([(u,v,{'weight':1}) for (u,v) in g.edges() if u<v])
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
            dag = add_labels(dag,nodes)
            random_binary_weights(dag)
            return dag

'''
def random_2dag(nodes, edge_prob=None):
    nodes0, nodes1 = [], []
    for node in nodes:
        nodes0.append((node,0))
        nodes1.append((node,1))
    dag0 = random_dag(nodes0,edge_prob)
    dag1 = random_dag(nodes1,edge_prob)
    dag_new = nx.compose(dag0,dag1)
    return dag_new
'''

def random_2dag(nodes, edge_prob=None):
    nodes0, nodes1 = [], []
    for node in nodes:
        nodes0.append((node,0))
        nodes1.append((node,1))
    dag0 = nx.DiGraph()
    dag0.add_nodes_from(nodes0)
    dag1 = random_dag(nodes1,edge_prob)
    dag_new = nx.compose(dag0,dag1)
    for element in itertools.product(nodes0,nodes1):
        if random.random()<edge_prob:
            dag_new.add_edge(element[0],element[1])
    random_binary_weights(dag_new)
    return dag_new

def increment(dag):
    mapping = {(node[0],node[1]):(node[0],node[1]+1) for node in dag.nodes()}
    return nx.relabel_nodes(dag,mapping)

def repair_code(code):
    network = decode(code,nodes)
    sorted_mutual = sorted(mutual.items(), key=lambda x:x[1])
    for mi in sorted_mutual:
        if nx.is_directed_acyclic_graph(network):
            break
        edge = mi[0].split(",")
        if network.has_edge(edge[0],edge[1]):
            network.remove_edge(edge[0],edge[1])
            # Flip edge first. Check if cyclic. If cyclic, remove edge.
            network.add_edge(edge[1],edge[0])
            if not nx.is_directed_acyclic_graph(network):
                network.remove_edge(edge[1],edge[0])
    code[:] = list(encode(network,nodes))
    #return encode(network)

def repair_code_2dag(code,nodes):
    network = decode(code,nodes)
    # Remove all edges from present to past, past to past
    edges = list(network.edges())
    for edge in edges:
        if edge[0][1]>edge[1][1] or (edge[0][1]==0 and edge[1][1]==0):
            network.remove_edge(edge[0],edge[1])
    '''
    # Ensure DAG
    sorted_mutual = sorted(mutual.items(), key=lambda x:x[1])
    for mi in sorted_mutual:
        if nx.is_directed_acyclic_graph(network):
            break
        edge = mi[0].split(",")
        if network.has_edge(edge[0],edge[1]):
            network.remove_edge(edge[0],edge[1])
            # Flip edge first. Check if cyclic. If cyclic, remove edge.
            network.add_edge(edge[1],edge[0])
            if not nx.is_directed_acyclic_graph(network):
                network.remove_edge(edge[1],edge[0])
    '''
    code[:] = list(encode(network,nodes))
    #return encode(network)


def mutUniformInt(individual, low, up, indpb):
    """Mutate an individual by replacing attributes, with probability *indpb*,
    by a integer uniformly drawn between *low* and *up* inclusively.

    :param individual: :term:`Sequence <sequence>` individual to be mutated.
    :param low: The lower bound or a :term:`python:sequence` of
                of lower bounds of the range from wich to draw the new
                integer.
    :param up: The upper bound or a :term:`python:sequence` of
               of upper bounds of the range from wich to draw the new
               integer.
    :param indpb: Independent probability for each attribute to be mutated.
    :returns: A tuple of one individual.
    """
    size = len(individual)
    if not isinstance(low, Sequence):
        low = repeat(low, size)
    elif len(low) < size:
        raise IndexError("low must be at least the size of individual: %d < %d" % (len(low), size))
    if not isinstance(up, Sequence):
        up = repeat(up, size)
    elif len(up) < size:
        raise IndexError("up must be at least the size of individual: %d < %d" % (len(up), size))

    for i, xl, xu in zip(range(size), low, up):
        if random.random() < indpb:
            individual[i] = random.randint(xl, xu)

    return individual


def add_labels(network,nodes):
    mapping = {v: k for v, k in enumerate(nodes)}
    new_network = nx.relabel_nodes(network,mapping)
    return new_network

def random_binary_weights(network):
    categ = [-1,1]
    for edge in network.edges():
        network[edge[0]][edge[1]]['weight'] = random.choice(categ)
    #return network

'''
def create_rand_data(network,row_num,cols=None,noise=0.5):
    noise_rows = int(noise*row_num)
    non_noise_rows = row_num-noise_rows
    if cols is None:
        cols = sorted(network.cols())
    data = pd.DataFrame(np.random.randint(0, 2, size=(non_noise_rows, len(cols))), columns=cols)

    for node in sorted(network.nodes()):
        input = list(network.predecessors(node))
        not_operator = [random.choice([True, False])]*len(input)
        operator = "AND" if random.choice([True, False]) else "OR"
        print(node)
        print(not_operator)
        print(operator)

    for edge in sorted(network.edges()):
        rel = network[edge[0]][edge[1]]['weight']
        if rel==1:
            data[edge[0]] = data[edge[1]]
        elif rel==-1:
            data[edge[0]] = 1 - data[edge[1]]

    randata = pd.DataFrame(np.random.randint(0, 2, size=(noise_rows, len(cols))), columns=cols)
    data = data.append(randata,ignore_index=True)
    data = data.sample(frac=1).reset_index(drop=True) # Shuffle data
    return data

'''

def unroll(init_network,trans_network,T):
    u_network = nx.DiGraph()
    # Load initial network, with index 0
    for node in init_network.nodes():
        u_network.add_node((node,0))
    for edge in init_network.edges():
        fro = (edge[0],0)
        to = (edge[1],0)
        u_network.add_edge(fro, to, weight=init_network[edge[0]][edge[1]]['weight'])
    # Grow the network across time
    slider_network = trans_network.copy()
    for t in range(1,T):
        for node in slider_network.nodes():
            u_network.add_node(node)
        for edge in slider_network.edges():
            u_network.add_edge(edge[0], edge[1], weight=slider_network[edge[0]][edge[1]]['weight'])
        slider_network = increment(slider_network)
    return u_network

'''
def create_rand_data(network,row_num,cols=None,noise=0.5):
    noise_rows = int(noise*row_num)
    non_noise_rows = row_num-noise_rows
    if cols is None:
        cols = sorted(network.cols())
    data = pd.DataFrame(np.random.randint(0, 2, size=(non_noise_rows, len(cols))), columns=cols)
    # Topological sort on edges to ensure that the flow of values are valid
    edges = list(nx.topological_sort(nx.line_graph(network)))
    for edge in edges:
        rel = network[edge[0]][edge[1]]['weight']
        if rel==1:
            data[edge[0]] = data[edge[1]]
        elif rel==-1:
            data[edge[0]] = 1 - data[edge[1]]
    randata = pd.DataFrame(np.random.randint(0, 2, size=(noise_rows, len(cols))), columns=cols)
    data = data.append(randata,ignore_index=True)
    data = data.sample(frac=1).reset_index(drop=True) # Shuffle data
    return data
'''

def create_rand_data(network,rows,cols=None,error_prob=0.5):
    if cols is None:
        cols = sorted(network.cols())
    data = pd.DataFrame(np.random.randint(0, 2, size=(rows, len(cols))), columns=cols)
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

def create_dynamic_rand_data(init_network,trans_network,obs,T,cols=None,error_prob=0.5):
    # Create random dynamic data
    time_series = list(range(0,T))
    obs_series = list(range(0,obs))
    obs_over_time = np.array(list(itertools.product(time_series,obs_series)))
    vars_data = np.random.randint(0, 2, size=(T*obs, len(cols)))
    data = pd.DataFrame(np.concatenate((obs_over_time,vars_data),axis=1), columns=['time','obs']+cols)
    data = data.sort_values(by=['time','obs']).reset_index(drop=True)
    # Topological sort on edges of unrolled network to ensure that the flow of values are valid
    dynamic_network = unroll(init_network,trans_network,T)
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


'''
Generalize to long and wide??
'''

def wide_data(dynamic_data,T):
    obs = dynamic_data['obs'].max()+1
    cols = list(dynamic_data.columns.values)[2:]
    for t in range(0,T):
        for col in cols:
            if t>0:
                dynamic_data[(col,t)] = dynamic_data[(col,t-1)].shift(-obs).fillna(-1).astype(int)
            else:
                dynamic_data[(col,t)] = dynamic_data[col]
        if t>0:
            dynamic_data.drop(dynamic_data.tail(obs).index,inplace=True)
    dynamic_data.drop(cols, axis=1, inplace=True)
    return dynamic_data

#def long_data(dynamic_data):

'''
g = random_dag(['A','B','C','D','E'],0.5)
print(g.edges())
print()
nx.draw_networkx(g)
plt.show()


for node in sorted(g.nodes()):
    input = list(g.predecessors(node))
    not_operator = [random.choice([True, False])]*len(input)
    operator = "AND" if random.choice([True, False]) else "OR"
    print(node)
    print(not_operator)
    print(operator)


'''
'''
g1 = random_2dag(['A','B','C','D','E'],0.5)
print(g2.nodes())
print(g2.edges())
print()
nx.draw_networkx(g2)
plt.show()

print()
'''
'''
g2 = increment(g2)
print(g2.nodes())
print(g2.edges())
print()
'''

nodes = ['A','B','C']
prob = 0.5
g1 = random_dag(nodes,prob)
pprint(list(g1.nodes()))
for e in sorted(g1.edges()):
    print("("+e[0]+", "+e[1]+") : "+str(g1.get_edge_data(e[0],e[1])))
nx.draw_networkx(g1)
plt.show()

data = create_rand_data(g1,1000,nodes,0.01)
print(data)

g2 = random_2dag(nodes,prob)
pprint(list(g2.nodes()))
for e in sorted(g2.edges()):
    print("((%r,%r),(%r,%r))" % (e[0][0],e[0][1],e[1][0],e[1][1]))
    print(str(g2.get_edge_data(e[0],e[1])))
print()
nx.draw_networkx(g2)
plt.show()

'''
g3 = unroll(g1,g2,5)
pprint(list(g3.nodes()))
for e in list(nx.topological_sort(nx.line_graph(g3))):
    print("((%r,%r),(%r,%r))" % (e[0][0],e[0][1],e[1][0],e[1][1]))
    print(str(g3.get_edge_data(e[0],e[1])))
print()
nx.draw_networkx(g3)
plt.show()

d_data = create_dynamic_rand_data(g1,g2,5,7,nodes,0.1)
print(d_data)

d_data = wide_data(d_data,2)
print(d_data)

enc = encode(g3,list(g3.nodes()))
dec = decode(enc,list(g3.nodes()))
print(enc)
print(g3.edges())
'''

rg = encode(g2,list(g2.nodes()))
rg_mutant = rg
rg_mutant = mutUniformInt(rg, low=0, up=2, indpb=0.1)
repair_code_2dag(rg_mutant,list(g2.nodes()))
g2_new = decode(rg_mutant,list(g2.nodes()))
pprint(list(g2_new.nodes()))
for e in sorted(g2_new.edges()):
    print("((%r,%r),(%r,%r))" % (e[0][0],e[0][1],e[1][0],e[1][1]))
    #print(str(g2_new.get_edge_data(e[0],e[1])))
print()
nx.draw_networkx(g2_new)
plt.show()
