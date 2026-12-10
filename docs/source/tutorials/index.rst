Tutorials
=========

Guides to the theory and the main APIs, and complete examples you can run.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: :octicon:`book;1.5em` Constrained optimization overview
      :link: copt_overview
      :link-type: doc

      Problem formulation, the Lagrangian, and why primal-dual updates fit deep learning.

   .. grid-item-card:: :octicon:`rocket;1.5em` Basic usage: fairness
      :link: basic_usage
      :link-type: doc

      Train a classifier under a demographic parity constraint with ``ALM``.

   .. grid-item-card:: :octicon:`law;1.5em` Fairness constraints and samplers
      :link: fairness
      :link-type: doc

      The pre-implemented fairness constraints, what they return, and batch
      samplers that control group composition.

   .. grid-item-card:: :octicon:`git-branch;1.5em` Ghost-penalty SQP
      :link: ghost_sqp_fairness
      :link-type: doc

      Solve the same fairness problem with stochastic sequential quadratic programming.

   .. grid-item-card:: :octicon:`share-android;1.5em` DAG structure learning
      :link: learn_DAG
      :link-type: doc

      Recover a causal graph from data, with acyclicity as an equality constraint.

   .. grid-item-card:: :octicon:`beaker;1.5em` Physics-informed networks
      :link: learn_PDE
      :link-type: doc

      Solve a Poisson equation with the boundary conditions as constraints.

   .. grid-item-card:: :octicon:`tools;1.5em` Custom dual optimizers
      :link: custom_algorithms
      :link-type: doc

      Implement your own primal-dual method by subclassing ``DualOptimizer``.

   .. grid-item-card:: :octicon:`light-bulb;1.5em` Tips and tricks
      :link: tips
      :link-type: doc

      Momentum, dampening and other ways to deal with stochastic noise.

.. toctree::
   :hidden:
   :maxdepth: 1

   Constrained Optimization Overview <copt_overview>
   Basic Usage: Fairness <basic_usage>
   Fairness Constraints and Samplers <fairness>
   Ghost-Penalty SQP <ghost_sqp_fairness>
   DAG Structure Learning <learn_DAG>
   Physics-Informed Networks <learn_PDE>
   Custom Dual Optimizers <custom_algorithms>
   Tips and Tricks <tips>
