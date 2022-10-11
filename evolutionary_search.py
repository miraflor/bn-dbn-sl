    # -*- coding: utf-8 -*-
"""
@author: james_miraflor
"""

import numpy as np, time, random, pprint, os, sys
import networkx as nx, multiprocessing as mp

import dag_functions as df

from deap import creator, tools, base, algorithms
from sklearn.metrics import mutual_info_score
from pgmpy.models import BayesianNetwork
from pgmpy.estimators import HillClimbSearch 

# CPU cores to use
cores = mp.cpu_count()-2 # uses 5 cores
#cores = 1

# Global Values
init_codes = [] # unique codes stored here, accessible by multiple processes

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
    n: integer, number of unique codes representing Bayesian Networks that will
        be generated

    Returns
    -------
    code: a list of size n of random encodings of unique Bayesian Networks
        wherein each encoding is a list of numbers with elements from {0,1,2},
        representing a network (nx.DiGraph() object)

    """
    nodes = list(_scoring_method.state_names)
    num_all = 2**(len(nodes)*(len(nodes)-1)) # number of all unique dags
    max_iter = 5*num_all # to avoid too long a loop, limit iterations
    iter, init_codes = 0, []
    while len(init_codes)<n and len(init_codes)<num_all and iter<max_iter:
        code = df.random_code(nodes)
        if code not in init_codes:
            init_codes.append(code)
            #temp_print("Number of unique DAGS generated: %r" % len(init_codes))
    l = n if n<num_all else num_all
    return init_codes[0:l]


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
        code = df.random_code(nodes)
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
    n: integer, number of unique codes representing Bayesian Networks that will
        be generated

    Returns
    -------
    code: a list of size n of random encodings of unique Bayesian Networks,
        wherein each encoding is a list of numbers with elements from {0,1,2},
        representing a network (nx.DiGraph() object)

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

def init_random_codes_mp(_init_codes):
    """
    Ensures that multiple processes can access init_codes in pool-map.

    """
    global init_codes
    init_codes = _init_codes

# Global Values
_mutual = {} # mutual information, needed for the repair operator
_scoring_method = None
_score_db = {}

def repair_code(code, nodes):
    """
    Following (though deviating a bit from) (Larrañaga et al., 1998) and
    (Friedman, Murphy & Russel, 1998), we introduce the repair operator to
    ensure, with regards the mutated or cross-overed code, the DAG structure.
    This is done by sorting possible edges according to mutual information
    scores computed from the data, and then reversing the said edge in the
    decoded network if present. If the structure is still not DAG, then remove
    the edge altogether. If still not DAG, move to the next edge in the mutual
    information score list and repeat operations until the decoded network is
    a DAG.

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
    network = df.decode(code,nodes)

    # Ensure DAG
    sorted_mutual = sorted(_mutual.items(), key=lambda x:x[1])
    for mi in sorted_mutual:
        if nx.is_directed_acyclic_graph(network):
            break
        edge = mi[0].split("_")
        if network.has_edge(edge[0],edge[1]):
            network.remove_edge(edge[0],edge[1])
            #'''
            # Flip edge first. Check if cyclic. If cyclic, remove edge.
            network.add_edge(edge[1],edge[0])
            if not nx.is_directed_acyclic_graph(network):
                network.remove_edge(edge[1],edge[0])
            #'''
    #code[:] = list(df.encode(network,nodes))
    return list(df.encode(network,nodes))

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
    network = df.decode(code,nodes)
    model = BayesianNetwork()
    model.add_nodes_from(sorted(network.nodes()))
    model.add_edges_from(sorted(network.edges()))
    est = HillClimbSearch(_scoring_method.data)
    best_model = est.estimate(start_dag=model, scoring_method=_scoring_method)
    new_code = list(df.encode(best_model,nodes))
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
    if code_string in _score_db:
        score = _score_db[code_string]
    else:
        start = time.time()
        #repair_code(code) # repair first
        nodes = list(_scoring_method.state_names)
        network = df.decode(code, nodes)
        labeded_network = df.add_labels(network=network,nodes=nodes)
        model = BayesianNetwork()
        model.add_nodes_from(sorted(labeded_network.nodes()))
        model.add_edges_from(sorted(labeded_network.edges()))
        score = _scoring_method.score(model)
        _score_db[code_string] = score
        end = time.time()
        '''
        temp_print(
            "PID "+"{:7.0f}".format(os.getpid())+
            ", Edges "+"{:3.0f}".format(len(list(labeded_network.edges())))+
            ", Time "+"{:7.3f}".format(end-start)+" : "
            +"{:10.10f}".format(score)
            #+str(score)
            +"\t\t\n"
        )
        #'''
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
            _mutual[x+"_"+y] = mutual_info_score(_x,_y)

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

def ga_for_dbn(toolbox, stats, pop_size=10000, max_iter=1000, improve=False):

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
        #best_network = df.decode(best_ind,list(scoring_method.state_names))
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
    best_network = df.decode(best_ind,list(_scoring_method.state_names))

    if improve:
        print("Improving best individual")
        imp_best_ind = toolbox.improve(list(best_ind))
        final_best_ind = creator.Individual(imp_best_ind)
        final_best_ind.fitness.values = [toolbox.evaluate(final_best_ind)]
        print("Improved best individual is %s, %s" % (''.join(str(x) for x in final_best_ind), final_best_ind.fitness.values))
        best_network = df.decode(final_best_ind,list(_scoring_method.state_names))

    #pprint(list(best_network.edges()))
    print(best_network)

    print("Time: "+"{:7.3f}".format(time.time()-start))
    return best_network

def create(size, method):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    stats = setup_stats()
    toolbox = setup_toolbox(method)
    learned = ga_for_dbn(toolbox=toolbox, stats=stats, pop_size=size)
    return learned