# -*- coding: utf-8 -*-
"""
Created on Mon Feb 12 14:00:44 2018

@author: root
"""

import time, random, math, re, os, sys
import numpy as np, pandas as pd
import networkx as nx, pgmpy
import multiprocessing as mp
import matplotlib.pyplot as plt

from sklearn.metrics import mutual_info_score
from pgmpy.models import BayesianModel
from pgmpy.estimators import StructureEstimator, ConstraintBasedEstimator, ExhaustiveSearch
from pgmpy.estimators import BayesianEstimator, BdeuScore, HillClimbSearch, K2Score, BicScore
from deap import creator, tools, base, algorithms

from pprint import pprint

# CPU cores to use
cores = mp.cpu_count()-2 # uses 5 cores
#cores = 1

# Initial Values
scoring_method = None
mutual = {} # mutual information
score_db = {}
init_codes = [] #

def temp_print(string):
    sys.stdout.write(string)
    sys.stdout.flush()
    sys.stdout.write('\r')
    sys.stdout.flush()
    sys.stdout.flush()

def set_scoring_method(_scoring_method):
    global scoring_method
    scoring_method = _scoring_method
    fill_mutual(_scoring_method.data)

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

def init_score(_scoring_method, _score_db, _mutual):
    global scoring_method, mutual, score_db
    scoring_method = _scoring_method
    score_db = _score_db
    mutual = _mutual

def score_code(code):
    # Note, string is used as key for score_db instead of tuple because
    # Python dict function is optimized for string keys
    # See http://lewk.org/blog/python-dictionary-optimizations for
    # more details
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

def random_dag(nodes, subset=None, edge_prob=None):
    """
    Generates a random dynamic acyclic graph using the gnp_random_graph()
    creator (implementing an Erdős–Rényi graph) and only keeping edges that
    point from lower indices to higher. Code inspired by and modified
    from: stackoverflow.com/q/13543069

    Parameters
    ----------
    nodes: list of nodes for the DAGs
        A list of the node names that the generated DAGs should have.

    edge_prob: probability of any edge existing (optional)
        Probability that any edge will exit, which means that the number of
        edges in the graph

    Returns
    -------
    dag: A random acyclic nx.DiGraph object
    """
    if subset is None:
        subset = nodes
    while True:
        if edge_prob == None:
            edge_prob = random.random() # Probability of edge creation
        g = nx.fast_gnp_random_graph(len(subset),edge_prob,directed=True)
        dag = nx.DiGraph([(u,v,{'weight':1}) for (u,v) in g.edges() if u<v])
        #if nx.is_directed_acyclic_graph(dag) and len(dag.edges())>0:
        if nx.is_directed_acyclic_graph(dag):
            rlabels = list(range(0,len(subset)))
            # Ensure numbering is randomized to remove bias due to order of nodes
            random.shuffle(rlabels)
            mapping = {v: k for v, k in enumerate(rlabels)}
            dag = nx.relabel_nodes(dag,mapping)
            # Ensure that all other "numbers" are included
            for i in rlabels:
                if i not in dag.nodes():
                    dag.add_node(i)
            # Now, label the nodes
            dag = add_labels(network=dag,nodes=subset)
            diff = list(set(nodes)-set(subset))
            dag.add_nodes_from(diff)
            return dag

def random_code(nodes):
    return encode(random_dag(nodes=nodes),nodes)

def random_codes(n):
    nodes = list(scoring_method.state_names)
    num_all = 2**(len(nodes)*(len(nodes)-1)) # number of all unique dags
    max_iter = 5*num_all # to avoid too long a loop, limit iterations
    iter, init_codes = 0, []
    while len(init_codes)<n and len(init_codes)<num_all and iter<max_iter:
        code = random_code()
        if code not in init_codes:
            init_codes.append(code)
            temp_print("Number of unique DAGS generated: %r" % len(init_codes))
    l = n if n<num_all else num_all
    return init_codes[0:l]

def init_random_codes_mp(_init_codes):
    global init_codes
    init_codes = _init_codes

def random_code_mp(nodes):
    while True:
        code = random_code(nodes)
        if code not in init_codes:
            init_codes.append(code)
            return code

def random_codes_mp(n):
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

def repair_code(code,nodes):
    network = decode(code,nodes)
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
    new_code = list(encode(network,nodes))
    #code[:] = new_code
    return new_code

def improve_code(code,nodes):
    network = decode(code,nodes)
    model = BayesianModel()
    model.add_nodes_from(sorted(network.nodes()))
    model.add_edges_from(sorted(network.edges()))
    est = HillClimbSearch(scoring_method.data, scoring_method=scoring_method)
    best_model = est.estimate(start=model)
    new_code = list(encode(best_model,nodes))
    #code[:] = new_code
    return new_code

def rand_w(network):
    categ = [-1,1]
    for edge in network.edges():
        network[edge[0]][edge[1]]['weight'] = random.choice(categ)
    #return network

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

def setup_deap():

    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()

    # Map for multiprocessing
    pool = mp.Pool(
        processes=cores,
        initializer=init_score,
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

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)

    return creator, toolbox, stats


def report_model(best_model,rand_dag):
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
    r = rand_dag.copy()
    r.remove_nodes_from(list(nx.isolates(r)))
    distance = nx.graph_edit_distance(r, best_model)
    print("Edit distance : "+str(distance))
    '''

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

    '''
    data = pd.DataFrame(np.random.randint(0, 2, size=(1000, 12)), columns=list('ABCDEFGHIJKL'))
    data['D'] = data['A']
    data['E'] = data['B']
    data['F'] = 1 - data['D']
    data['G'] = 1 - data['B']
    data['H'] = 1 - data['G']
    #data['I'] = data['D']
    #data['J'] = data['E']
    #data['K'] = data['G']
    #data['L'] = 1-data['J']

    randata = pd.DataFrame(np.random.randint(0, 2, size=(100, 12)), columns=list('ABCDEFGHIJKL'))
    data = data.append(randata,ignore_index=True)
    data = data.sample(frac=1).reset_index(drop=True) # Shuffle data
    '''

    # data = pd.read_csv(filename)

    cols = list('ABCDEFGHIJKL')
    rels = list('ABCDEF')
    rand_dag = random_dag(nodes=cols,subset=rels)
    pprint(sorted(list(rand_dag.edges())))
    rand_w(rand_dag)
    for e in sorted(rand_dag.edges()):
        print("("+e[0]+", "+e[1]+") :"+str(rand_dag.get_edge_data(e[0],e[1])))
    data = create_rand_data(rand_dag,1000,cols,0.01)

    ESS = 10 # equivalent sample size
    method = BdeuScore(data,equivalent_sample_size=ESS)
    #method = BicScore(data)
    #method = K2Score(data)
    set_scoring_method(method)

    #print(data)
    #'''
    start = time.time()
    print("Bdeu - HillClimbSearch")
    est = HillClimbSearch(data, scoring_method=BdeuScore(data,equivalent_sample_size=ESS))
    best_model = est.estimate()
    report_model(best_model,rand_dag)
    end = time.time()
    print("Time: "+"{:7.3f}".format(end-start))
    print()

    start = time.time()
    print("Bic - HillClimbSearch")
    est = HillClimbSearch(data, scoring_method=BicScore(data))
    best_model = est.estimate()
    report_model(best_model,rand_dag)
    end = time.time()
    print("Time: "+"{:7.3f}".format(end-start))
    print()

    start = time.time()
    print("K2 - HillClimbSearch")
    est = HillClimbSearch(data)
    best_model = est.estimate()
    report_model(best_model,rand_dag)
    end = time.time()
    print("Time: "+"{:7.3f}".format(end-start))
    print()

    start = time.time()
    print("ConstraintBasedEstimator")
    est = ConstraintBasedEstimator(data)
    best_model = est.estimate()
    report_model(best_model,rand_dag)
    end = time.time()
    print("Time: "+"{:7.3f}".format(end-start))
    print()


    start = time.time()
    print("Own Model")
    best_model = BayesianModel()
    best_model.add_nodes_from(sorted(rand_dag.nodes()))
    best_model.add_edges_from(sorted(rand_dag.edges()))
    report_model(best_model,rand_dag)
    end = time.time()
    print("Time: "+"{:7.3f}".format(end-start))
    print()

    #print("ExhaustiveSearch")
    #print(sorted(best_model.nodes()))
    #print(sorted(best_model.edges()))
    #est = ExhaustiveSearch(data)
    #best_model = est.estimate()
    #print(''.join(str(x) for x in encode(best_model)))

    #'''
    pop_size = int(input("Population? "))
    iterations = int(input("Iteration? "))

    creator, toolbox, stats = setup_deap()

    #CXPB, MUTPB = 0.5, 0.2
    CXPB, MUTPB = 0.5, 1

    print("Start of evolution")

    start = time.time()
    print("Preparing initial population")

    # No direct creation because of error with pool
    codes = random_codes_mp(pop_size)
    end = time.time()
    print("Time: "+"{:7.3f}".format(end-start))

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
    pop = list(map(creator.Individual, codes))
    for ind, fit in zip(pop, fitnesses):
        ind.fitness.values = [fit]

    print("  Evaluated %i individuals" % len(pop))
    end = time.time()
    print("Time: "+"{:7.3f}".format(end-start))

    # Extracting all the fitnesses of
    fits = [ind.fitness.values[0] for ind in pop]

    # Variable keeping track of the number of generations
    g = 0

    # Begin the evolution
    while g < iterations:
        # A new generation
        g = g + 1
        print("-- Generation %i --" % g)

        # Select the next generation individuals
        offspring = toolbox.select(pop, len(pop))

        # Clone the selected individuals
        offspring = list(map(toolbox.clone, offspring))

        # Apply crossover on the offspring
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            # cross two individuals with probability CXPB
            if random.random() < CXPB:
                toolbox.mate(child1, child2)
                # fitness values of the children
                # must be recalculated later
                del child1.fitness.values
                del child2.fitness.values

        print("Children produced.")

        # Mutate the offspring, Repair if necessary
        for child in offspring:
            # mutate an individual with probability MUTPB
            if random.random() < MUTPB:
                toolbox.mutate(list(child))
                del child.fitness.values
            # repair if necessary
            #toolbox.repair(child)
            #toolbox.improve(child)

        print("Children mutated.")

        # Create a list of mutated offsprings, which can be handled by pool
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        invalid_list = [list(ind) for ind in invalid]

        # Repair if necessary
        n_invalid_list = toolbox.map(toolbox.repair, invalid_list)
        print("Mutated children repaired.")

        '''
        # Do local improvements via hill climbing
        n_invalid_list = toolbox.map(toolbox.improve, n_invalid_list)
        print("Repaired children improved.")
        '''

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

        print("  Evaluated %i individuals" % len(invalid))

        '''
        # The population is entirely replaced by the offspring
        pop[:] = offspring
        '''
        pop += offspring

        '''
        # Clone n best from population as elite to be impoved through hill climbing
        n_ = 5
        elite = [list(ind) for ind in tools.selBest(pop, n_)]
        imp_elite = toolbox.map(toolbox.improve, elite)
        fitness_elite = toolbox.map(toolbox.evaluate, imp_elite)
        final_elite = list(map(creator.Individual, imp_elite))
        for ind, fit in zip(final_elite, fitness_elite):
            ind.fitness.values = [fit]
        pop += final_elite
        print("Elite selected and improved.")
        '''

        # Trim population
        pop = tools.selBest(pop, pop_size)

        best_ind = tools.selBest(pop, 1)[0]
        str_ind = ''.join(str(x) for x in best_ind)
        print("Best individual is %s, %s" % (str_ind, best_ind.fitness.values))
        best_network = decode(best_ind,list(scoring_method.state_names))
        pprint(list(best_network.edges()))

        # Gather all the fitnesses in one list and print the stats
        fits = [ind.fitness.values[0] for ind in pop]
        record = stats.compile(pop)
        print(record)

        #distance = nx.graph_edit_distance(rand_dag, best_network)
        #print("Edit distance : "+str(distance))

        end = time.time()
        print("Time: "+"{:7.3f}".format(end-start))

    print("-- End of (successful) evolution --")

    best_ind = tools.selBest(pop, 1)[0]
    print("Best individual is %s, %s" % (''.join(str(x) for x in best_ind), best_ind.fitness.values))

    print("Improving best individual")
    imp_best_ind = toolbox.improve(list(best_ind))
    final_best_ind = creator.Individual(imp_best_ind)
    final_best_ind.fitness.values = [toolbox.evaluate(final_best_ind)]
    print("Improved Best individual is %s, %s" % (''.join(str(x) for x in final_best_ind), final_best_ind.fitness.values))

    best_network = decode(best_ind,list(scoring_method.state_names))
    pprint(list(best_network.edges()))

    '''
    distance = nx.graph_edit_distance(rand_dag, best_network)
    print("Edit distance : "+str(distance))
    '''

    model = BayesianModel()
    model.add_nodes_from(sorted(best_network.nodes()))
    model.add_edges_from(sorted(best_network.edges()))
    estimator = BayesianEstimator(model, data)
    parameter = estimator.get_parameters(prior_type='BDeu', equivalent_sample_size=ESS)
    #parameter = estimator.get_parameters(prior_type='K2')
    for param in parameter:
        print(param)

    cpds = model.get_cpds()
    for cpd in cpds:
        print(cpd)

    end = time.time()
    print("Time: "+"{:7.3f}".format(end-start))
