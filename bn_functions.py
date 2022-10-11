    # -*- coding: utf-8 -*-
"""
@author: james_miraflor
"""

import numpy as np, networkx as nx, math
import matplotlib.pyplot as plt
import lxml.etree as et

from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD, State
from pgmpy.estimators import BayesianEstimator
#from pgmpy.estimators import StructureEstimator, ConstraintBasedEstimator, ExhaustiveSearch
from pgmpy.readwrite import XMLBIFReader, XMLBIFWriter
from pprint import pprint

'''

Functions on BayesianModels

'''

def create_BayesianNetwork(network, cpds=None, data=None, prior_type='BDeu', equivalent_sample_size=5, pseudo_counts=None):
    """
    Creates a BayesianModel object from a specified directed acyclic graph and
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
    model: A pgmpy BayesianModel object

    """

    # Create BayesianModel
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
    else:
        # If there is no data, generate CPDs by applying the sigmoid function
        # to the weights of a network with nodes of binary state.
        s_cpds = sigmoid_binary_cpds(network)
        for cpd in s_cpds:
            model.add_cpds(cpd)
    return model

def visualize_BayesianNetwork(model, pos=None):
    print("Is weighted? ")
    print(nx.is_weighted(model))
    if pos is None:
        #Check if there are weights
        '''
        if not nx.is_weighted(model):
            # Compute for weights
            for x in variables:
                for y in variables:
                    if x != y and model.has_edge(x, y):
                        _x = samples[x].tolist()
                        _y = samples[y].tolist()
                        model[x][y]['weight'] = mutual_info_score(_x,_y)
        '''
        #pos = nx.shell_layout(model, weight='weight')
        #pos = nx.spring_layout(model, weight='weight') 
        #pos = nx.drawing.nx_agraph.graphviz_layout(model, weight='weight')
        pos = nx.circular_layout(model)
    nx.draw(model, pos, with_labels=True, arrows=True)
    #plt.ion()
    plt.show(block=False)


def report_BayesianNetwork(model, print_nodes=True, print_edges=True, print_cpds=True, viz_model=True):
    """
    Reports on a BayesianModel object by printing the nodes, edges, and
    conditional probability distributions, as well as visualizing the model.

    Parameters
    ----------
    model: A pgmpy BayesianModel object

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
    if print_cpds:
    #if print_cpds and len(list(model.nodes()))<6:
        print("Conditional Probability Tables: ")
        for cpd in model.get_cpds():
            print(cpd)
    print("--------------------------")
    if viz_model:
        visualize_BayesianNetwork(model)

def save_BayesianNetwork(filepath, model, pos=None):

    if pos is None:
        #pos = nx.shell_layout(model, weight='weight')
        pos = nx.spring_layout(model, weight='weight')
        #pos = nx.drawing.nx_agraph.graphviz_layout(model, weight='weight')

    '''
    try:
        import pygraphviz
        from networkx.drawing.nx_agraph import graphviz_layout
    except ImportError:
        try:
            import pydot
            from networkx.drawing.nx_pydot import graphviz_layout
        except ImportError:
            raise ImportError("This example needs Graphviz and either "
                              "PyGraphviz or pydot")

    pos = graphviz_layout(model)
    plt.figure(figsize=(8, 8))
    nx.draw(model, pos, node_size=20, alpha=0.5, node_color="blue", with_labels=False)
    plt.axis('equal')
    plt.show()
    '''

    writer = XMLBIFWriter(model)
    writer.write_xmlbif(filename=filepath)

    # Fix xmlbif
    tree = et.parse(filepath)
    for VARIABLE in tree.xpath('//VARIABLE'):
        VARIABLE[1].text = 'No' # from state0
        VARIABLE[2].text = 'Yes' # from state1
        coords = [int(round(i*1000)) for i in pos.get(VARIABLE[0].text,[0,0])]
        new_str = ['position = (', str(coords[0]), ', ', str(coords[1]), ')']
        VARIABLE[3].text = ''.join(e for e in new_str)
    tree.write(filepath, encoding='utf-8', xml_declaration=True)

def compare_BayesianModels(model1, model2, scoring_method=None):
    """
    Compares two BayesianModel objects by checking if their underlying DAGS are
    I-equivalent (Two graphs G1 and G2 are said to be I-equivalent if they have
    same skeleton and have same set of immoralities). The function then computes
    for the edit distance of the underlying DAG. It also gets the skeleton and
    the moralized graphs of the two DAGS and check if they are isomorphic, then
    computes for their edit distance. The immoralities are also compared.
    Finally, the  structure scores of the two are compared using pgmpy's
    StructureScore object (either K2Score, BDeuScore, BicScore).

    Parameters
    ----------
    model1: A pgmpy BayesianModel object

    model2: A pgmpy BayesianModel object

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
