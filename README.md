# BN-DBN Structure Learning

This is an unfinished experiment for evolutionary structure learning for Bayesian networks and dynamic Bayesian networks.

This repository contains code I developed from 2018 to 2022 while working on Bayesian-network structure learning and its extension to dynamic Bayesian networks. The project began as a small experimental implementation for my graduate thesis and gradually grew into a more general collection of routines for graph representation, evolutionary search, temporal constraints, simulation, and model comparison.

The code reflects the libraries and APIs available at the time, especially `pgmpy`, `DEAP`, and `NetworkX`. Historical commits are kept because much of the value of the project is in how the implementation changed as I encountered different structure-learning problems.

## Development

### February 2018 — representation and scoring

The first versions concentrated on representing candidate Bayesian-network structures and evaluating them efficiently.

I used a ternary chromosome with one gene for every unordered pair of variables:

- `0` — no edge
- `1` — edge in one direction
- `2` — edge in the opposite direction

The early code included conversion between chromosomes and DAGs, random DAG generation, population initialization, BDeu scoring through `pgmpy`, score caching, and loading of the coral-community data used in the thesis work.

Structure scoring quickly became the expensive part of the search, so the next versions experimented with Python multiprocessing and reorganized the scoring pipeline around population-level evaluation.

### March 2018 — complete evolutionary BN search

By March the program had become a full genetic structure learner rather than only a representation and scoring prototype.

The implementation added pairwise mutual information, rank-based parent selection, one-point crossover, ternary mutation, survivor selection, population trimming, fitness statistics, diversity tracking, and a complete evolutionary loop.

A recurring problem was feasibility. Ordinary crossover and mutation can produce directed cycles, so I added a repair operator rather than simply discarding every infeasible offspring. Mutual information was used as a guide when deciding which relationship in a cyclic structure to reverse or remove.

### June 2018 — debugging and baseline comparisons

The June versions concentrated on hardening the static BN learner: fixing search operators and population handling, retaining the strongest candidates, timing the search, and constructing controlled synthetic tests.

I also compared the evolutionary learner with `pgmpy` hill-climbing structure search under BDeu, BIC, and K2 scoring. This shifted the work from simply getting the GA to run toward checking how it behaved against a conventional greedy-search baseline.

### September 2018 — DEAP rewrite and dynamic-network experiments

I then rewrote much of the generic evolutionary machinery using `DEAP`, keeping the BN-specific pieces in my own code: graph encoding, Bayesian scoring, feasibility constraints, and repair.

I also experimented with local improvement through `pgmpy` hill climbing. The idea was to let evolutionary search explore globally and occasionally improve an individual through greedy local search. It worked as an experimental operator but was computationally expensive when applied repeatedly across large populations.

At the same time I began working on dynamic Bayesian networks: two-slice graph generation, temporal node handling, DBN unrolling, longitudinal-data transformations, and temporal graph constraints.

### October 2018 — two-slice DBN structure learning

The dynamic work was integrated into the main learner in October.

The implementation separated a DBN into two structure-learning problems:

1. a **prior network**, describing the initial/static structure; and
2. a **transition network**, describing dependencies across adjacent time slices.

The transition network has constraints beyond ordinary acyclicity. The search must also prevent backward-in-time relationships and distinguish dependencies that belong in the prior network from those that belong in the transition model.

I extended the repair procedure to handle these temporal restrictions, added DBN unrolling across multiple periods, and developed transformations between longitudinal observations and the two-slice data used to learn transition structures.

The code was also reorganized into clearer DEAP setup, statistics, and search routines while multiprocessing continued to be used to reduce the cost of scoring candidate structures.

### May 2019 — probabilistic simulation

The 2019 work made the synthetic experiments more principled.

Instead of relying on simple propagation rules, the code began constructing parameterized Bayesian models. Random edge weights were converted into binary conditional probability distributions, Bayesian-network objects were populated with CPDs, and those parameters could be propagated through an unrolled DBN.

The resulting validation loop became:

1. construct a BN or DBN structure;
2. assign probabilistic parameters;
3. sample observations from the generating model;
4. learn structure from those observations; and
5. compare the learned model with the generating model.

### July 2019 — end-to-end DBN recovery

By July the pieces had been connected into an end-to-end recovery experiment.

The code could generate a dynamic model, sample an unrolled network, transform those samples back into longitudinal and two-slice data, learn prior and transition structures, reconstruct a DBN, and compare the recovered network with the model used to generate the data.

Evaluation was expanded beyond exact directed-graph equality. The code included comparisons based on I-equivalence, directed graph edit distance, moralized graph edit distance, and differences in BDeu, BIC, and K2 structure scores.

Scoring was also separated into raw and memoized interfaces so repeated candidate structures could reuse previously computed scores.

### October 2022 — modularization

The final surviving phase was a refactor of the old monolithic thesis scripts into reusable modules.

The project was separated into:

- `dag_functions.py` — graph encoding, DAG generation, temporal DAG utilities, and feasibility repair;
- `bn_functions.py` — Bayesian-network construction, CPDs, model comparison, visualization, and I/O;
- `dbn_functions.py` — two-slice and unrolled DBN utilities and longitudinal-data transformations;
- `evolutionary_search.py` — DEAP setup, population generation, scoring, multiprocessing, repair, local improvement, and evolutionary search;
- `bn-sl.py` — static Bayesian-network experiments and structure-learning driver;
- `dbn-sl.py` — dynamic Bayesian-network experiments and structure-learning driver.

## Main ideas implemented

Across the different versions, the project includes:

- ternary encoding of directed graph structure;
- genotype/phenotype conversion between chromosomes and DAGs;
- Bayesian structure scoring with BDeu and experiments with BIC and K2;
- randomized feasible population generation;
- evolutionary selection, crossover, and mutation;
- mutual-information-guided repair of cyclic offspring;
- multiprocessing for population scoring;
- optional evolutionary/local-search hybridization with hill climbing;
- two-slice DBN representation and temporal feasibility constraints;
- DBN unrolling over time;
- probabilistic CPD generation and sampling;
- synthetic structure-recovery experiments;
- model comparisons that go beyond exact graph equality; and
- later separation of the DAG, BN, DBN, and evolutionary-search code into reusable modules.

## Current repository layout

```text
bn-dbn-sl/
├── bn-sl.py
├── dbn-sl.py
├── dag_functions.py
├── bn_functions.py
├── dbn_functions.py
├── evolutionary_search.py
├── README.md
└── .gitignore
```

Earlier versions are available through the Git history rather than being kept as duplicate dated directories.

## Software context

The historical code reflects Python and library APIs from 2018–2022. Current versions of the dependencies may require compatibility changes before every old revision can run unchanged.

Packages used or referenced across the project include:

- `pgmpy`
- `DEAP`
- `NetworkX`
- `NumPy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `lxml`
- `tqdm`

## Author

**James Matthew Miraflor**
