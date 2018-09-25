import networkx as nx, pandas as pd, numpy as np, random, itertools
import matplotlib.pyplot as plt
from pprint import pprint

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
    network = decode(code)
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
    code[:] = list(encode(network))
    #return encode(network)

def repair_code_2dag(code):
    network = decode(code)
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
    code[:] = list(encode(network))
    #return encode(network)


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

def transform_data(dynamic_data):
    mapping, new_cols = {}, []
    cols = list(dynamic_data.columns.values)
    for col in cols:
        if col is 'time' or col is 'obs':
            mapping[col] = col
        else:
            mapping[col] = (col,0)
            new_cols.append((col,1))
    dynamic_data = dynamic_data.rename(columns=mapping)
    for col in new_cols:
        dynamic_data[col] = np.nan
        '''
        obs_ind = dynamic_data.loc[data['obs']==i]
        row_t_0 = obs_ind.loc[obs_ind['time']==edge[0][1]].index[0]
        row_t_1 = obs_ind.loc[obs_ind['time']==edge[1][1]].index[0]
        dynamic_data.ix[row_t_1,edge[1][0]] = dynamic_data.ix[row_t_0,edge[0][0]]
        '''
    print(dynamic_data)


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

#'''
g3 = unroll(g1,g2,5)
pprint(list(g3.nodes()))
for e in list(nx.topological_sort(nx.line_graph(g3))):
    print("((%r,%r),(%r,%r))" % (e[0][0],e[0][1],e[1][0],e[1][1]))
    print(str(g3.get_edge_data(e[0],e[1])))
print()
nx.draw_networkx(g3)
plt.show()
#'''

d_data = create_dynamic_rand_data(g1,g2,5,7,nodes,0.1)
print(d_data)

transform_data(d_data)
