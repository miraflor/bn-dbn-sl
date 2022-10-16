    # -*- coding: utf-8 -*-
"""
@author: james_miraflor
"""

import pandas as pd
import evolutionary_search as es
import dag_functions as dag
import bn_functions as bf
import time

from pgmpy.sampling import BayesianModelSampling
from pgmpy.estimators import BDeuScore, K2Score, BicScore
from pgmpy.estimators import TreeSearch, HillClimbSearch, MmhcEstimator 
from pgmpy.factors.discrete import State

def main():

    path = 'C:\\Users\\James Matthew\\Documents\\thesis\\bn_ga_lat'

    #load_data("C:\\Users\\James Matthew\\Documents\\coral_bn.csv")
    #load_data("coral_bn_small.csv")
    #load_data("coral_bn.csv")
    #load_data("econ_2.csv")
    #load_data("econ_.csv")
    #load_data("data_bn.csv")

    #load_data = input("Load data? Y/N: ")
    load_data = "N"

    if load_data == "Y":
        #samples = pd.read_csv("econ_simple.csv") ###
        #samples = pd.read_csv("econ_.csv")
        #samples = pd.read_csv("econ__.csv") ###
        #samples = pd.read_csv("econ___.csv")
        #samples = pd.read_csv("econ____.csv")
        #samples = pd.read_csv("cph.csv")
        samples = pd.read_csv(path+"\\cph_small.csv")

    else:
        #var_num = int(input("How many variables?: "))
        var_num = 5

        nodes = []
        for i in range(0,var_num):
            nodes.append("X"+str(i))

        #nodes = list('A')
        #periods = [0,1]
        #nodes_dynamic = list(itertools.product(nodes, periods))

        prob = 0.5
        print("Network")
        g1 = dag.random_dag(nodes=nodes, edge_prob=prob, with_weights=True, sigma=2)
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
    method = BDeuScore(samples, equivalent_sample_size=ESS)
    #method = BicScore(samples)
    #method = K2Score(samples)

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
    bf.visualize_BayesianNetwork(BN, data=samples)
    bf.save_BayesianNetwork('cph_hc.xmlbif', BN)
    model_type = "HC"
    #'''

    #'''
    # ---------- Chow-Liu Trees -----------------------------------------
    print("Learning the network through Chow-Liu Algorithm")
    start_cl = time.time()
    estimator = TreeSearch(samples)
    learned = estimator.estimate(estimator_type='chow-liu')
    BN = bf.create_BayesianNetwork(learned, data=samples, prior_type='BDeu', equivalent_sample_size=ESS)
    #BN = bf.create_BayesianNetwork(learned, data=samples, prior_type='K2')
    end_cl = time.time()
    print("Time "+"{:7.3f}".format(end_cl-start_cl))
    bf.visualize_BayesianNetwork(BN, data=samples)
    #bf.save_BayesianNetwork('cph_cl.xmlbif', BN)
    model_type = "CL"
    #'''

    '''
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
    bf.visualize_BayesianNetwork(BN, data=samples)
    bf.save_BayesianNetwork('cph_ga.xmlbif', BN)
    model_type = "GA"
    #'''

    #BN = bf.create_BayesianNetwork(learned, data=samples, prior_type='BDeu', equivalent_sample_size=ESS)
    #bf.report_BayesianNetwork(BN)

    '''
    print("Improving")
    est = HillClimbSearch(samples, scoring_method=method)
    BN = est.estimate(start=BN)
    bf.report_BayesianNetwork(BN)
    '''

    if load_data == "N":
        print("-----Summary report-------------------------------------------")
        print("Original Model")
        bf.report_BayesianNetwork(g1_model, print_cpds=False, viz_model=False)
        print("Learned Model ("+model_type+")")
        bf.report_BayesianNetwork(BN, print_cpds=False, viz_model=False)
        bf.compare_BayesianModels(BN, g1_model, scoring_method=method)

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
