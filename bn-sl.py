# -*- coding: utf-8 -*-
"""
Created on Mon Feb 12 14:00:44 2018

@author: root
"""

# Parameters
ESS = 10 # equivalent sample size

import time, random as r, re, math as m, os
import numpy as np, pandas as pd
import networkx as nx, pgmpy
import multiprocessing as mp

from sklearn.metrics import mutual_info_score
from pgmpy.models import BayesianModel
from pgmpy.estimators import BayesianEstimator, BdeuScore
#from pgmpy.estimators import K2Score, BicScore

data = None
mutual = {} # mutual information
variables = []
scoreDict = {}
population = {}
popSize = 0
popX = pd.DataFrame(
    np.empty(0, dtype=[
        ('Chromosome', 'str'),
        ('Fitness', 'float'),
    ])
)

def init(_data,_mutual,_variables,_scoreDict,_population,_popSize,_popX):
    global data, mutual, variables, scoreDict, population, popX
    data = _data
    mutual = _mutual
    scoreDict = _scoreDict
    variables = _variables
    population = _population
    popSize = _popSize
    popX = _popX

def loadData(filename):
    global data, variables
    data = pd.read_csv(filename)
    variables = data.columns.values.tolist()
    print("Data loaded from "+filename+" with variables: ")
    print(variables)
    fillMutual()

# Solve the mutual information matrix
def fillMutual():
    global data, variables, mutual
    for x in variables:
        for y in variables:
            _x = data[x].tolist()
            _y = data[y].tolist()
            mutual[x+","+y] = mutual_info_score(_x,_y)

def addLabels(network):
    mapping = {v: k for v, k in enumerate(variables)}
    new_network = nx.relabel_nodes(network,mapping)
    return new_network

def getAdjacencyMatrix(network):
    global variables
    # This way of getting adjacency matrix does not respect
    # node order. We need to device a different one
    #return nx.adjacency_matrix(network).toarray()
    nodelist = list(network.nodes())
    nodelist.sort()
    adjmat = np.zeros((len(nodelist),len(nodelist)))
    for x in nodelist:
        for y in nodelist:
            if network.has_edge(x,y):
                adjmat[variables.index(x),variables.index(y)] = 1
    return adjmat

def getGenotype(network):
    adjacency = getAdjacencyMatrix(network)
    l = adjacency.shape[0]
    chromosome = ''
    for i in range(0,l):
        for j in range(i+1,l):
            if adjacency[i][j]==1:
                chromosome += str(1)
            elif adjacency[j][i]==1:
                chromosome += str(2)
            else:
                chromosome += str(0)
    return chromosome

def getPhenotype(genotype):
    cSize = len(genotype)
    splice = int(m.sqrt(0.25+2*cSize)-0.5)+1
    G = nx.DiGraph()
    G.add_nodes_from(range(0,splice))
    slice = 0
    start = 1
    #while slice<cSize:
    while splice>0:
        #print("Splice: "+str(splice))
        #print("Slice: "+str(slice))
        #print("cSize:" +str(cSize))
        #input()
        from_ = start-1
        edgeList = genotype[slice:slice+splice-1]
        #print(edgeList)
        for i in range(0,len(edgeList)):
            edge = int(edgeList[i])
            if edge>=1:
                to_ = start+i
                if edge==1:
                    G.add_edge(from_,to_)
                elif edge==2:
                    G.add_edge(to_,from_)
        start += 1
        slice = slice+splice-1
        splice -= 1
    return addLabels(G)

def scoreNetwork(nw):
    network = nw[0]
    networkid = nw[1]
    global data, scoreDict
    start = time.time()
    chromosome = getGenotype(network)
    labeded_network = addLabels(network)
    if chromosome in scoreDict:
        score = scoreDict[chromosome]
        print("Already scored")
    else:
        model = BayesianModel(list(labeded_network.edges()))
        estimator = BayesianEstimator(model, data)
        #estimator.get_parameters(prior_type='BDeu', equivalent_sample_size=ESS)
        score = BdeuScore(data, equivalent_sample_size=ESS).score(model)
    end = time.time()
    print(
        "PID "+"{:7.0f}".format(os.getpid())+
        ", Network "+"{:3.0f}".format(networkid)+
        ", Edges "+"{:3.0f}".format(len(list(labeded_network.edges())))+
        ", Time "+"{:7.3f}".format(end-start)+" : "
        +"{:10.10f}".format(score)
        #+str(score)
    )
    return score

def scoreNetworks(networks):
    global data, mutual, variables, scoreDict, popX, popSize
    start_0 = time.time()
    networks_ = []
    for i, network in enumerate(networks):
        networks_.append((network,i))
    pool = mp.Pool(
        processes=mp.cpu_count()-3, # uses 5 codes
        initializer=init,
        initargs=(data, mutual, variables, scoreDict, popX, popSize)
    )
    scores = pool.map(scoreNetwork,networks_)
    pool.close()
    pool.join()
    '''
    scores = []
    for i, network in enumerate(networks):
        scores.append(scoreNetwork((network,i)))
    '''
    end_0 = time.time()
    print("Time elapsed (sec): "+str(end_0-start_0))
    return scores

def saveGenotype(chromosome,score):
    global popX, scoreDict
    scoreDict[chromosome] = score
    popX.loc[len(popX)] = [chromosome,score]

def createRandomDAGS(size,numNodes):
    adjacencies = []
    DAGS = []
    while len(DAGS)<size:
        '''
        Core code from: stackoverflow.com/q/13543069
        Generate random DAGs using the gnp_random_graph() generator and
        only keeping edges that point from lower indices to higher.
        '''
        edge_prob = r.random() # Probability of edge creation
        G = nx.fast_gnp_random_graph(numNodes,edge_prob,directed=True)
        DAG = nx.DiGraph([(u,v,{'weight':1}) for (u,v) in G.edges() if u<v])
        if nx.is_directed_acyclic_graph(DAG) and len(DAG.edges())>0:
            rlabels = list(range(0,numNodes))
            # Ensure numbering is randomized to remove bias due to order of nodes
            r.shuffle(rlabels)
            mapping = {v: k for v, k in enumerate(rlabels)}
            DAG = nx.relabel_nodes(DAG,mapping)
            # Ensure that all other "numbers" are included
            for i in rlabels:
                if i not in DAG.nodes():
                    DAG.add_node(i)
            # Now, label the nodes
            DAG = addLabels(DAG)
            chromosome = getGenotype(DAG)
            if chromosome not in adjacencies:
                DAGS.append(DAG)
                adjacencies.append(chromosome)
    return DAGS

def scoreAndSave(networks):
    scores = scoreNetworks(networks)
    for i, DAG in enumerate(networks):
        saveGenotype(getGenotype(DAG),scores[i])

def initPopulation():
    global variables, popSize
    numNodes = len(variables)
    print("Initializing population (may take some time): ")
    DAGS = createRandomDAGS(popSize,numNodes)
    scoreAndSave(DAGS)

def getFitnessStats():
    global popX
    values = popX['Fitness'].tolist()
    return {
        "Mean" : np.mean(values),
        "Standard Deviation" : np.std(values),
        "Maximum" : np.nanmax(values),
        "Minimum" : np.nanmin(values)
    }

def diversity():
    global popX
    encodings = popX['Chromosomes'].tolist()
    diversity = 0.0
    k = 0.0
    length = len(encodings[0])
    for i in range(0,len(popX)):
        for j in range(i+1,len(popX)):
            ld = editDistance(encodings[i], encodings[j])
            diversity += ((length-ld)/length)
            k+=1
    return diversity/k

# Example implementation of the Levenshtein Edit Distance
# See https:#stackoverflow.com/q/2460177/
def editDistance(s1, s2):
    if len(s1) > len(s2):
        s1, s2 = s2, s1
    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2+1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                distances_.append(distances[i1])
            else:
                distances_.append(1 + min((distances[i1], distances[i1 + 1], distances_[-1])))
        distances = distances_
    return distances[-1]

def onePointCrossOver(parent1, parent2):
    children = ["",""]
    crossoverPt = r.randint(0, len(parent1)-1)
    for i in range(0,len(parent1)-1):
        if i<crossoverPt:
            children[0] += parent1[i]
            children[1] += parent2[i]
        else:
            children[0] += parent2[i]
            children[1] += parent1[i]
    return children

def mutate(chromosome, probability):
    newChromosome = ""
    for i in range(0,len(chromosome)):
        flip = r.random()<probability
        if not flip:
            newChromosome += chromosome[i]
        #elif chromosome[i]=='1':
        #    newChromosome += '0'
        #else:
        #    newChromosome += '1'
        else:
            cInt = int(chromosome[i])
            if r.random()>0.5:
                x = (cInt+1)%3
            else:
                x = (cInt+2)%3
            newChromosome += str(x)
    return newChromosome

def repairGenotype(chromosome):
    network = getPhenotype(chromosome)
    while not nx.is_directed_acyclic_graph(network):
        minMI = m.inf
        minX = None
        minY = None
        for x, y in network.edges():
            mi = mutual[x+","+y]
            if mi<minMI:
                minMI = mi
                minX = x
                minY = y
        network.remove_edge(minX,minY)
        # Flip edge first. Check if cyclic. If cyclic, remove edge.
        network.add_edge(minY,minX)
        if not nx.is_directed_acyclic_graph(network):
            network.remove_edge(minY,minX)
    return getGenotype(network)

def getBestGenotype():
    global population
    return [k for k,v in population.items() if v == max(population.values())]

def getWorstGenotype():
    global population
    return [k for k,v in population.items() if v == min(population.values())]

def trimPopulation():
    global population
    while len(population)>popSize:
        worst = getWorstGenotype()
        del population[worst]

def runEvolution(mutationRate, iterations):
    global population, popEx

    initPopulation()

    for i in range(0,iterations):
        print("Iteration "+str(i)+" (n="+str(len(popX))+")")
        if i>0:
            print("Best chromosome(s): ")
            print(getBestGenotype())
        fstats = getFitnessStats()
        for key, value in fstats.items():
            print(key+" : "+str(value))
        print("Diversity : "+str(diversity()))

        # Select parents from the population.
        parents = []
        e = enumerate(sorted(population, key=population.get, reverse=True), 1)
        ranks = {key: rank for rank, key in e}
        for chromosome, score in population.items():
            if r.random()>2*ranks[chromosome]/(popSize*(popSize+1)):
                parents.append(chromosome)
        print(str(len(parents))+" parents selected")

        # Produce children from the selected parents.
        children = []
        couplesNum = int(len(parents)/2)
        for j in range(0,couplesNum):
            parent1 = parents[j]
            parent2 = parents[couplesNum-j]
            offspring = onePointCrossOver(parent1,parent2)
            children.extend(offspring)
        print(str(len(children))+" children produced")

        # Mutate the children, and add to population
        mutantNetworks = []
        for child in children:
            mutantChromosome = mutate(child,mutationRate)
            repairedChromosome = repairGenotype(mutantChromosome)
            mutantNetwork = getPhenotype(repairedChromosome)
            mutantNetworks.append(mutantNetwork)
        print("Scoring and saving "+str(len(mutantNetworks))+" mutant children")
        scoreAndSave(mutantNetworks)

        # Reduce the extended population
        trimPopulation()


    '''
    bestChromosome = population[0].encoding
    BayesianNetwork bestBN = new BayesianNetwork(data)
    repairedBestChromosome = bestBN.buildProperBN(bestChromosome)
    bestBN.listEdges()
    print("Original best chromosome: "+bestChromosome)
    print("Repaired best chromosome: "+repairedBestChromosome)
    print(bestBN.graphWillCycle(bestChromosome))
    print(bestBN.graphWillCycle(repairedBestChromosome))
    '''

#
# Main driver
#


if __name__ == "__main__":
    loadData("C:\\Users\\James Matthew\\Documents\\coral_bn.csv")
    popSize = int(input("Population? "))
    mutationRate = 0.05
    iterations = 100

    runEvolution(mutationRate, iterations)

    '''
    initPopulation()
    fstats = getFitnessStats()
    for key, value in fstats.items():
        print(key+" : "+str(value))

    print("Diversity : "+str(diversity()))
    '''
    '''
    for chromosome, score in population.items():
        G = getPhenotype(chromosome)
        print(G.edges())
        print(score)
    '''
