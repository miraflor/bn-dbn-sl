    # -*- coding: utf-8 -*-
"""
@author: james_miraflor
"""

import random, itertools
import pandas as pd, networkx as nx
import dag_functions as dag
import bn_functions as bf
import dbn_functions as dbf

from pgmpy.factors.discrete import State
from pgmpy.sampling import BayesianModelSampling
from pgmpy.estimators import BDeuScore
from evolutionary_search import EvolutionarySearch

def main():

    path = 'C:\\Users\\James Matthew\\Documents\\thesis\\bn_ga_lat'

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
    g1 = dag.random_dag(nodes=nodes,edge_prob=prob)
    dag.random_normal_weights(g1, sigma=2)
    cpds = bf.sigmoid_binary_cpds(g1)
    g1_model = bf.create_BayesianNetwork(g1,cpds=cpds)
    bf.report_BayesianNetwork(g1_model)

    print("Transition Network")
    g2 = dag.random_2dag(nodes=nodes,edge_prob=prob)
    dag.random_normal_weights(g2, sigma=2)
    cpds = bf.sigmoid_binary_cpds(g2)
    g2_model = bf.create_BayesianNetwork(g2,cpds=cpds)
    bf.report_BayesianNetwork(g2_model)

    print("Dynamic Bayesian Network")
    T = int(input("How many time periods to unroll?: "))
    g3_model = dbf.unroll_BayesianNetwork(g1_model,g2_model,T)
    bf.report_BayesianNetwork(g3_model)

    '''
    Sampling
    '''

    size = int(input("How many samples per time period?: "))

    g3_model_2 = dbf.detuple_BayesianNetwork(g3_model)
    #inference = BayesianModelSampling(g3_model)
    bf.report_BayesianNetwork(g3_model_2)
    #input()
    inference = BayesianModelSampling(g3_model_2)
    #samples = inference.forward_sample(size=size)
    #samples = inference.likelihood_weighted_sample(size=size)
    samples = inference.rejection_sample(size=size, show_progress=False)
    samples = samples.reindex(columns=g3_model_2.nodes())
    print(samples)
    #input()
    data = dbf.samples_to_data(samples)

    static_data =  data.copy().drop(columns=['time','obs'])
    print(data)
    #input()
    dynamic_data = dbf.unroll_data(data,2)
    df_wide = pd.pivot(data, index='obs', columns='time')

    print("Data generated from Dynamic Bayesian Network")

    print("--------------------------------------------------------------")
    print("Learning the network through Genetic Algorithm")

    size = int(input("Population?: "))

    ESS = 10 # equivalent sample size

    print("--------------------------------------------------------------")
    print("Creating prior network")
    print(static_data.head())
    prior_method = BDeuScore(static_data,equivalent_sample_size=ESS)
    #prior_method = BicScore(static_data)
    #prior_method = K2Score(static_data)
    prior = EvolutionarySearch(size, prior_method)
    prior_BN = bf.create_BayesianNetwork(prior, data=static_data, prior_type='BDeu', equivalent_sample_size=ESS)
    #prior_BN = bf.create_BayesianNetwork(prior, data=static_data, prior_type='K2')

    print("Learned Prior Model: ")
    bf.report_BayesianNetwork(prior_BN)
    print("Original Prior Model: ")
    bf.report_BayesianNetwork(g1_model)
    bf.compare_BayesianNetworks(prior_BN, g1_model, scoring_method=prior_method)
    
    #writer = XMLBIFWriter(prior_BN)
    #writer.write_xmlbif(filename=path+'\\prior_BN.xmlbif')
    #distance = nx.graph_edit_distance(prior_BN.moralize(), g1_model.moralize())
    #print("Edit distance : "+str(distance))

    print("--------------------------------------------------------------")
    print("Creating transition network")
    print(dynamic_data.head())
    d_data = dynamic_data.copy().rename(columns=dag.detuple_map(dynamic_data))
    transition_method = BDeuScore(d_data,equivalent_sample_size=ESS)
    #transition_method = BicScore(d_data)
    #transition_method = K2Score(d_data)

    transition = EvolutionarySearch(size, transition_method)
    transition = nx.relabel_nodes(transition, dag.detuple_map(transition))
    transition_BN = bf.create_BayesianNetwork(transition, data=d_data, prior_type='BDeu', equivalent_sample_size=ESS)
    #transition_BN = bf.create_BayesianNetwork(transition, data=d_data, prior_type='K2')
    transition_BN = dbf.retuple_BayesianNetwork(transition_BN)

    print("Learned Transition Model: ")
    bf.report_BayesianNetwork(transition_BN)
    print("Original Transition Model: ")
    bf.report_BayesianNetwork(g2_model)
    bf.compare_BayesianNetworks(
        dbf.detuple_BayesianNetwork(transition_BN),
        dbf.detuple_BayesianNetwork(g2_model),
        scoring_method=transition_method
    )

    #writer = XMLBIFWriter(dbf.detuple_BayesianNetwork(transition_BN))
    #writer.write_xmlbif(filename=path+'\\transition_BN.xmlbif')

    print("-----Summary report-------------------------------------------")
    print("Original Model (Prior)")
    bf.report_BayesianNetwork(g1_model, print_cpds=False, viz_model=False)
    print("Learned Model (Prior)")
    bf.report_BayesianNetwork(prior_BN, print_cpds=False, viz_model=False)
    bf.compare_BayesianNetworks(prior_BN, g1_model, scoring_method=prior_method)

    print("-----Summary report-------------------------------------------")
    print("Original Model (Transition)")
    bf.report_BayesianNetwork(g2_model, print_cpds=False, viz_model=False)
    print("Learned Model (Transition)")
    bf.report_BayesianNetwork(transition_BN, print_cpds=False, viz_model=False)
    bf.compare_BayesianNetworks(
        dbf.detuple_BayesianNetwork(transition_BN),
        dbf.detuple_BayesianNetwork(g2_model),
        scoring_method=transition_method
    )

    print("--------------------------------------------------------------")
    print("Connecting two networks to produce dynamic bayesian network")
    unroll_periods = input("How many periods to unroll: ")
    tbn = dbf.unroll_BayesianNetwork(prior_BN,transition_BN,int(unroll_periods))
    bf.report_BayesianNetwork(tbn, print_cpds=False)
    #writer = XMLBIFWriter(dbf.detuple_BayesianNetwork(tbn))
    #writer.write_xmlbif(filename=path+'\\tbn.xmlbif')

#
# Main driver
#

if __name__ == "__main__":
    random.seed(10311985)
    main()
