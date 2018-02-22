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

from multiprocessing import Pool, Process
from pgmpy.models import BayesianModel
from pgmpy.estimators import BayesianEstimator, BdeuScore
#from pgmpy.estimators import K2Score, BicScore

data = None
variables = []
population = {}
networkscores = {}
popSize = 0
numVars = 0

def loadData(filename):
    global data, variables, numVars
    data = pd.read_csv(filename)
    variables = data.columns.values.tolist()
    numVars = len(variables)
    print("Data loaded from "+filename+" with variables: ")
    print(variables)

def addLabels(network):
    global variables
    mapping = {v: k for v, k in enumerate(variables)}
    new_network = nx.relabel_nodes(network,mapping)
    return new_network

def getGenotype(network):
    adjacency = nx.adjacency_matrix(network).toarray()
    l = adjacency.shape[0]
    gene = ''
    for i in range(0,l):
        '''
        for j in range(0,l):
            # if i!=j:
                gene += str(adjacency[i][j])
        '''
        for j in range(i+1,l):
            if adjacency[i][j]==1:
                gene += str(1)
            elif adjacency[j][i]==1:
                gene += str(2)
            else:
                gene += str(0)
    return gene

def getPhenotype(genotype):
    cSize = len(genotype)
    splice = int(m.sqrt(0.25+2*cSize)-0.5)+1
    G = nx.DiGraph()
    G.add_nodes_from(range(0,splice))
    slice = 0
    start = 1
    while slice<cSize:
        from_ = start-1
        edgeList = genotype[slice:slice+splice-1]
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
    return G

def scoreGenotype(gene):
    global networkscores
    if gene in networkscores:
        return networkscores[gene]
    else:
        return scorePhenotype(getPhenotype(gene))

def scorePhenotype(network):
    global data, networkscores
    gene = getGenotype(network)
    if gene in networkscores:
        return networkscores[gene]
    else:
        DAG = addLabels(network)
        model = BayesianModel(list(DAG.edges()))
        estimator = BayesianEstimator(model, data)
        #estimator.get_parameters(prior_type='BDeu', equivalent_sample_size=ESS)
        return BdeuScore(data, equivalent_sample_size=ESS).score(model)

def saveGenotype(gene):
    global population, networkscores
    score = scoreGenotype(gene)
    population[gene] = score
    networkscores[gene] = score

def savePhenotype(network):
    saveGenotype(getGenotype(network))

def createRandomDAGS(size):
    global numVars
    adjacencies = []
    DAGS = []
    while len(DAGS)<size:
        # Core code from: https://stackoverflow.com/q/13543069
        edge_prob = r.random() # Probability of edge creation
        G = nx.fast_gnp_random_graph(numVars,edge_prob,directed=True)
        DAG = nx.DiGraph([(u,v,{'weight':1}) for (u,v) in G.edges() if u<v])
        if nx.is_directed_acyclic_graph(DAG) and len(DAG.edges())>0:
            rlabels = list(range(0,numVars))
            '''
            Ensure that labels are randomized
            so that when addLabels is called
            there is no bias due to order of
            variables
            '''
            r.shuffle(rlabels)
            mapping = {v: k for v, k in enumerate(rlabels)}
            DAG = nx.relabel_nodes(DAG,mapping)
            # Ensure that all other nodes are included
            for i in rlabels:
                if i not in DAG.nodes():
                    DAG.add_node(i)
            adjmat = nx.adjacency_matrix(DAG,nodelist=range(0,numVars)).toarray()
            gene = getGenotype(DAG)
            if gene not in adjacencies:
                DAGS.append(DAG)
                adjacencies.append(gene)
    return DAGS


def initPopulation(size):
    global data, variables, population, networkscores, popSize, numVars
    popSize = size
    DAGS = createRandomDAGS(popSize)
    print("Initializing population (may take some time): ")
    #pool = Pool() # Create a multiprocessing Pool

    i = 1
    start_0 = time.time()
    for DAG in DAGS:
        start = time.time()
        savePhenotype(DAG)
        score = scorePhenotype(DAG)
        end = time.time()
        print(
            "Network "+"{:3.0f}".format(i)+
            ", Edges "+"{:3.0f}".format(len(list(DAG.edges())))+
            ", Time "+"{:7.3f}".format(end-start)+
            " (Tot = "+"{:8.3f}".format(end-start_0)+") : "
            +"{:10.10f}".format(score)
            #+str(score)
        )
        '''
        u = nx.adjacency_matrix(DAG).todense()
        gene = ''.join(map(str,[ y for x in u for y in x]))
        gene = ''.join(c for c in gene if c.isdigit())
        '''

        i += 1
    end_0 = time.time()

    print("Time elapsed (sec): "+str(end_0-start_0))

#
# Main driver
#

'''

WHY IS THE FIRST VARIABLE ALWAYS A PARENT??????

'''


if __name__ == "__main__":
    loadData("C:\\Users\\James Matthew\\Documents\\coral_bn.csv")

    pop = int(input("Population? "))
    initPopulation(pop)


    for key, value in population.items():
        gene = key
        G = addLabels(getPhenotype(gene))
        print(G.edges())
        print(value)
