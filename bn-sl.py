    # -*- coding: utf-8 -*-
"""
@author: james_miraflor
"""

import pandas as pd
import evolutionary_search as es
import dag_functions as df
import bn_functions as bf

import time, itertools

from pgmpy.sampling import BayesianModelSampling
from pgmpy.estimators import BDeuScore, HillClimbSearch, K2Score, BicScore
from sklearn.metrics import mutual_info_score

path = 'C:\\Users\\James Matthew\\Documents\\thesis\\bn_ga'

def create_MI_layout(vars, network, data):
    for x in vars:
        for y in vars:
            if x != y and network.has_edge(x, y):
                _x = data[x].tolist()
                _y = data[y].tolist()
                network[x][y]['weight'] = mutual_info_score(_x,_y)
    pos = nx.spring_layout(network, weight='weight')
    return pos

def main():

    #load_data("C:\\Users\\James Matthew\\Documents\\coral_bn.csv")
    #load_data("coral_bn_small.csv")
    #load_data("coral_bn.csv")
    #load_data("econ_2.csv")
    #load_data("econ_.csv")
    #load_data("data_bn.csv")

    load_data = input("Load data? Y/N: ")
    #load_data = "N"

    if load_data == "Y":
        #samples = pd.read_csv("econ_simple.csv") ###
        #samples = pd.read_csv("econ_.csv")
        #samples = pd.read_csv("econ__.csv") ###
        #samples = pd.read_csv("econ___.csv")
        #samples = pd.read_csv("econ____.csv")
        #samples = pd.read_csv("cph.csv")
        samples = pd.read_csv("cph_small.csv")

    else:
        var_num = int(input("How many variables?: "))
        #var_num = 5

        nodes = []
        for i in range(0,var_num):
            nodes.append("X"+str(i))
        #nodes = list('A')
        periods = [0,1]
        nodes_dynamic = list(itertools.product(nodes, periods))
        prob = 0.5
        print("Network")
        g1 = df.random_dag(nodes=nodes, edge_prob=prob, with_weights=True, sigma=2)        
        g1_model = bf.create_BayesianNetwork(g1)
        bf.report_BayesianNetwork(g1_model)

        # Sampling

        #size = int(input("How many samples?: "))
        size = 1000

        inference = BayesianModelSampling(g1_model)
        #samples = inference.forward_sample(size=size)
        #samples = inference.likelihood_weighted_sample(size=size)
        samples = inference.rejection_sample(size=size, show_progress=False)
        samples = samples.reindex(columns=g1_model.nodes())

    print(samples.head())

    print("--------------------------------------------------------------")

    ESS = 10 # equivalent sample size
    method = BDeuScore(samples,equivalent_sample_size=ESS)
    #method = BicScore(samples)
    #method = K2Score(samples)

    variables = samples.columns.values.tolist()

    '''
    # ---------- Hill Climbing -------------------------------------------
    print("Learning the network through Hill Climbing")
    indegree =  int(math.floor(math.sqrt(samples.shape[1])))
    estimator = HillClimbSearch(samples)
    start_hc = time.time()
    learned = estimator.estimate(max_indegree=indegree, scoring_method=method)
    BN = bf.create_BayesianNetwork(learned, data=samples, prior_type='BDeu', equivalent_sample_size=ESS)
    #BN = bf.create_BayesianNetwork(learned, data=samples, prior_type='K2')
    end_hc = time.time()
    print("Time "+"{:7.3f}".format(end_hc-start_hc))
    pos = df.create_MI_layout(variables, learned, samples)
    bf.visualize_BayesianNetwork(BN, pos)
    bf.save_BayesianNetwork(path+'\\cph_hc.xmlbif', BN, pos)
    if load_data == "N":
        print("-----Summary report-------------------------------------------")
        print("Original Model (HC)")
        bf.report_BayesianNetwork(g1_model, print_cpds=False, viz_model=False)
        print("Learned Model (HC)")
        bf.report_BayesianNetwork(BN, print_cpds=False, viz_model=False)
        compare_BayesianModels(BN, g1_model, scoring_method=method)
        input()
    #'''

    #'''
    # ---------- Genetic Algorithm ---------------------------------------
    print("Learning the network through Genetic Algorithm")
    size = int(input("Population?: "))
    #size = 5000
    start_ga = time.time()
    learned = es.create(size, method)
    BN = bf.create_BayesianNetwork(learned, data=samples, prior_type='BDeu', equivalent_sample_size=ESS)
    #BN = bf.create_BayesianNetwork(learned, data=samples, prior_type='K2')
    end_ga = time.time()
    print("Time "+"{:7.3f}".format(end_ga-start_ga))
    pos = df.create_MI_layout(variables, learned, samples)
    bf.visualize_BayesianNetwork(BN, pos)
    bf.save_BayesianNetwork(path+'\\cph_ga.xmlbif', BN, pos)
    if load_data == "N":
        print("-----Summary report-------------------------------------------")
        print("Original Model (GA)")
        bf.report_BayesianNetwork(g1_model, print_cpds=False, viz_model=False)
        print("Learned Model (GA)")
        bf.report_BayesianNetwork(BN, print_cpds=False, viz_model=False)
        bf.compare_BayesianModels(BN, g1_model, scoring_method=method)
        input()
    #'''

    '''
    # ---------- Chow-Liu Trees -----------------------------------------
    print("Learning the network through Chow-Liu Algorithm")
    start_cl = time.time()
    full_graph = nx.Graph()
    for x in variables:
        for y in variables:
            if x != y and not full_graph.has_edge(x, y):
                _x = samples[x].tolist()
                _y = samples[y].tolist()
                full_graph.add_edge(x, y, weight=mutual_info_score(_x,_y))
    learned = nx.maximum_spanning_tree(full_graph)
    nodes_bc = nx.betweenness_centrality(learned,weight='weight')
    #nodes_bc = nx.closeness_centrality(learned)
    #nodes_bc = nx.current_flow_closeness_centrality(learned)
    #nodes_bc = nx.eigenvector_centrality(learned)
    maximum = max(nodes_bc, key=nodes_bc.get)
    print(maximum, nodes_bc[maximum])
    learned = nx.bfs_tree(learned, maximum)
    #learned = learned.reverse()
    BN = bf.create_BayesianNetwork(learned, data=samples, prior_type='BDeu', equivalent_sample_size=ESS)
    #BN = bf.create_BayesianNetwork(learned, data=samples, prior_type='K2')
    end_cl = time.time()
    print("Time "+"{:7.3f}".format(end_cl-start_cl))
    pos = nx.spring_layout(learned, weight='weight')
    bf.visualize_BayesianNetwork(BN, pos)
    bf.save_BayesianNetwork(path+'\\cph_cl.xmlbif', BN, pos)
    if load_data == "N":
        print("-----Summary report-------------------------------------------")
        print("Original Model (CL)")
        bf.report_BayesianNetwork(g1_model, print_cpds=False, viz_model=False)
        print("Learned Model (CL)")
        bf.report_BayesianNetwork(BN, print_cpds=False, viz_model=False)
        compare_BayesianModels(BN, g1_model, scoring_method=method)
        input()
    #'''

    #BN = bf.create_BayesianNetwork(learned, data=samples, prior_type='BDeu', equivalent_sample_size=ESS)
    #bf.eport_BayesianNetwork(BN)

    '''
    print("Improving")
    est = HillClimbSearch(samples, scoring_method=method)
    BN = est.estimate(start=BN)
    bf.report_BayesianNetwork(BN)
    '''


    '''
    if load_data == "N":
        print("-----Summary report-------------------------------------------")
        print("Original Model")
        bf.report_BayesianNetwork(g1_model, print_cpds=False, viz_model=False)
        print("Learned Model")
        bf.report_BayesianNetwork(BN, print_cpds=False, viz_model=False)
        bf.compare_BayesianModels(BN, g1_model, scoring_method=method)
    '''

    # Repeated Sampling
    intervals = 20
    iterations = 100
    inference = BayesianModelSampling(BN)
    size = 100
    #samples = inference.rejection_sample(size=size, show_progress=False)
    #evidence = [State(var='Coastal', state=1)]
    #samples = inference.rejection_sample(evidence=evidence, size=size, show_progress=False)
    #print(samples)

    #evidence1 = [State(var='Coastal', state=0), State(var='Traversed 2011', state=0)]
    #evidence2 = [State(var='Coastal', state=1), State(var='Traversed 2011', state=0)]
    #evidence3 = [State(var='Coastal', state=0), State(var='Traversed 2011', state=1)]
    #evidence4 = [State(var='Coastal', state=1), State(var='Traversed 2011', state=1)]
    #samples = inference.rejection_sample(evidence=evidence3, size=size, show_progress=False)
    #print(samples)


    if load_data == "Y":
        evidences =  pd.read_csv("evidence.csv")
        new_samples = inference.rejection_sample(size=1, show_progress=False)
        for index, row in evidences.iterrows():
            evidence = [State(var='Coastal', state=row['Coastal']), State(var='Traversed 2011', state=row['Traversed 2011'])]
            new_sample_m = inference.rejection_sample(evidence=evidence, size=100, show_progress=False)
            new_sample = new_sample_m.sum(axis=1)
            pd.concat([new_samples, new_sample])
            #new_samples = new_samples.append(new_sample, ignore_index = True)

        new_samples.to_csv("central_luzon_samples.csv")
    
    input("Finished")

    '''
    for i in range(1,iterations):
        print(intervals)
        samples = inference.rejection_sample(evidence=samples, size=size, show_progress=False)
    '''

#
# Main driver
#

if __name__ == "__main__":
    #random.seed(10311985)
    main()
