    # -*- coding: utf-8 -*-
"""
@author: james_miraflor
"""

from symbol import varargslist
import numpy as np, networkx as nx, pandas as pd
import matplotlib.pyplot as plt
import lxml.etree as et
import math

from sklearn.metrics import mutual_info_score
from pprint import pprint
from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.estimators import BayesianEstimator
from pgmpy.readwrite import XMLBIFWriter, XMLBIFReader

import dag_functions as dag
import bn_functions as bf


'''

NOTE: Review detuple/retuple.

'''
def detuple_BayesianNetwork(model):
    new_model = BayesianNetwork()
    for node in model.nodes():
        new_model.add_node(node[0]+'_'+str(node[1]))
    for edge in model.edges():
        x = edge[0][0]+'_'+str(edge[0][1])
        y = edge[1][0]+'_'+str(edge[1][1])
        new_model.add_edge(x, y)
    for cpd in model.get_cpds():
        new_variables = [x[0]+'_'+str(x[1]) for x in cpd.variables]
        evidence = new_variables[1:] if len(new_variables)>1 else None
        evidence_card = cpd.cardinality[1:] if len(new_variables)>1 else None
        new_cpd = TabularCPD(new_variables[0], cpd.variable_card, cpd.get_values(),
             evidence=evidence, evidence_card=evidence_card)
        new_model.add_cpds(new_cpd)
    return new_model

def retuple_BayesianNetwork(model):
    new_model = BayesianNetwork()
    for node in model.nodes():
        new_model.add_node((node.split('_')[0],int(node.split('_')[1])))
    for edge in model.edges():
        x = (edge[0].split('_')[0],int(edge[0].split('_')[1]))
        y = (edge[1].split('_')[0],int(edge[1].split('_')[1]))
        new_model.add_edge(x, y)
    for cpd in model.get_cpds():
        new_variables = [(x.split('_')[0],int(x.split('_')[1])) for x in cpd.variables]
        evidence = new_variables[1:] if len(new_variables)>1 else None
        evidence_card = cpd.cardinality[1:] if len(new_variables)>1 else None
        new_cpd = TabularCPD(new_variables[0], cpd.variable_card, cpd.get_values(),
             evidence=evidence, evidence_card=evidence_card)
        new_model.add_cpds(new_cpd)
    return new_model

def unroll_BayesianNetwork(prior_BN, transition_BN, T):
    """
    "Unrolls" a prior BN and a transition BN into a T-period DBN.
    Following (Friedman, Murphy & Russel, 1998), a DBN defined by a pair of
    networks (B(0),B(->)) that corresponds to semi-infinite network over the
    variables X[O], ... , X[oo]. Given that in pratice, we only reason about
    a finite interval 0, ..., T, we just "unroll" the DPN structure
    into a PN over X[O], ..., X[T] as follows:

        "In slice 0, the parents of Xi[O] are those specified in the prior
        network B(0); in slice t + 1, the parents of Xi[t+1] are those nodes
        in slices t and t + 1 corresponding to the parents of Xi[1] in B(->).
        We copy the conditional distributions for these variables in a
        similar manner."

    Parameters
    ----------
    prior_BN:  A pgmpy BayesianNetwork object representing the Bayesian
        network that specifies the distribution over initial states Xi[0].
        Note: prior_BN nodes should not be tuples as the function itself
        will convert them into tuples.

    transition_BN:  A pgmpy BayesianNetwork object representing the Bayesian
        network over variables Xi[0] U Xi[1] that specifies the transition
        probability P(Xi[t+1]|Xj[t+1],Xk[t]) for all i,j,k.
        Note: transition_BN nodes should be tuples, with the first element
        corresponding to the nodes of prior_BN and the second element
        taken from [0,1].

    T: A positive integer to control the finite interval [0,T] the network
        will be unrolled.

    Returns
    -------
    dbn: A pgmpy BayesianNetwork object representing the unrolled network
        from prior_BN and transition_BN given interval [0,T]

    """
    dbn = BayesianNetwork()

    # Load prior network (nodes, edges, CPDs), with index 0
    for node in prior_BN.nodes():
        dbn.add_node((node,0))
    for edge in prior_BN.edges():
        dbn.add_edge((edge[0],0), (edge[1],0))
    for cpd in prior_BN.get_cpds():
        new_variables = [(x,0) for x in cpd.variables]
        evidence = new_variables[1:] if len(new_variables)>1 else None
        evidence_card = cpd.cardinality[1:] if len(new_variables)>1 else None
        new_cpd = TabularCPD(new_variables[0], cpd.variable_card, cpd.get_values(),
             evidence=evidence, evidence_card=evidence_card)
        dbn.add_cpds(new_cpd)

    # Grow the network across time, incrementing edges but with same CPDs
    for t in range(0,T+1):
        for node in transition_BN.nodes():
            dbn.add_node((node[0],node[1]+t))
        for edge in transition_BN.edges():
            dbn.add_edge((edge[0][0],edge[0][1]+t),(edge[1][0],edge[1][1]+t))
        for cpd in transition_BN.get_cpds():
            new_variables = [(x[0],x[1]+t) for x in cpd.variables]
            evidence = new_variables[1:] if len(new_variables)>1 else None
            evidence_card = cpd.cardinality[1:] if len(new_variables)>1 else None
            new_cpd = TabularCPD(new_variables[0], cpd.variable_card, cpd.get_values(),
                 evidence=evidence, evidence_card=evidence_card)
            exists = False
            # If dependent variable exists, then don't add CPD anymores
            for existing_cpd in dbn.get_cpds():
                if new_cpd.variable == existing_cpd.variable:
                    exists = True
                    break
            if not exists:
                dbn.add_cpds(new_cpd)

    return dbn

'''

Functions on data

'''

def samples_to_data(samples):
    """
    Transforms samples data (a dataframe object output  of an inference
    procedure on BayesianModelSampling object - either forward_sample,
    likelihood_weighted_sample, or rejection_sample), into a dataframe object
    with column 'obs' and 'time', with 'time' as the first column, and 'obs'
    denoting the observation of the variable set at time 'time'. Thus, the
    number of 'obs' should be constant in time.

    Parameters
    ----------
    samples: Pandas DataFrame object that is an output of an inference
        procedure (forward_sample, likelihood_weighted_sample, or
        rejection_sample) on a BayesianModelSampling object

    Returns
    -------
    data: Pandas DataFrame object with columns 'time', 'obs', and a
        column for each variable (now have tuples as column names)

    """
    vars = list(dict.fromkeys([col.split('_')[0] for col in samples.columns]))
    times = list(dict.fromkeys([col.split('_')[1] for col in samples.columns]))
    data = None
    for time in times:
        slice = samples.filter(regex='_'+time+'$')
        slice.columns = vars
        slice.insert(0, 'time', time)
        slice.insert(1, 'obs', list(range(1,len(slice)+1)))
        if data is None:
            data = slice.copy()
        else:
            #pd.concat([data, slice], ignore_index=True, sort=True)
            data = data.append(slice, ignore_index=True)

    return data

def unroll_data(dynamic_data, T):
    """
    Transforms dynamic_data into "wide format", in which it has T sets of
    columns representing the values of the variables for each time t in
    [0,T-1]. Note that the dynamic_data should have a column 'obs' and 'time',
    with 'time' as the first column, and 'obs' denoting the observation of the
    variable set at time 'time'. Thus, the number of 'obs' should be constant
    in time.

    Parameters
    ----------
    dynamic_data: Pandas DataFrame object with columns 'time', 'obs', and a
        column for each variable (now have tuples as column names)

    T: Integer denoting time periods

    Returns
    -------
    dynamic_data: Pandas DataFrame object with columns 'obs' and column for
        each 'time'-'obs' pair from 0 to T

    """
    # Sort data by 'time', then by 'obs'
    dynamic_data = dynamic_data.sort_values(by=['time', 'obs'])

    # Get number of observations
    obs = dynamic_data['obs'].max()+1

    # Get a list of variables (by excluding for two columns - 'time' and 'obs')
    cols = list(dynamic_data.columns.values)[2:]

    # "Widening" process: For each t, copy entire data to another set of
    # columns, but shifted by obs*t rows. The last obs rows are then deleted.
    # Repeat from 0 to T.
    for t in range(0,T):
        for col in cols:
            if t>0:
                dynamic_data[(col,t)] = dynamic_data[(col,t-1)].shift(-obs).fillna(-1).astype(int)
            else:
                dynamic_data[(col,t)] = dynamic_data[col]
        if t>0:
            dynamic_data.drop(dynamic_data.tail(obs).index,inplace=True)
    
    # The original columns are deleted (non-tuples)
    dynamic_data.drop(cols, axis=1, inplace=True)
    dynamic_data.drop(['time', 'obs'], axis=1, inplace=True)
    
    return dynamic_data

