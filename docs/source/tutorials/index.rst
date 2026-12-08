Tutorials
=========

Step-by-step guides, from the theory behind constrained training to complete,
runnable examples. Each tutorial is a notebook you can also run locally after
``pip install "humancompatible-train[examples]"``.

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

   .. grid-item-card:: :octicon:`git-branch;1.5em` Ghost-penalty SQP
      :link: ghost_sqp_fairness
      :link-type: doc

      Solve the same fairness problem with stochastic sequential quadratic programming.

   .. grid-item-card:: :octicon:`graph;1.5em` Nonsmooth training with NonOpt
      :link: nonopt_nonsmooth
      :link-type: doc

      Minimize nonsmooth, nonconvex objectives with a bundle method.

   .. grid-item-card:: :octicon:`light-bulb;1.5em` Tips and tricks
      :link: tips
      :link-type: doc

      Momentum, dampening and other ways to deal with stochastic noise.

.. toctree::
   :hidden:
   :maxdepth: 1

   Constrained Optimization Overview <copt_overview>
   Basic Usage: Fairness <basic_usage>
   Ghost-Penalty SQP <ghost_sqp_fairness>
   Nonsmooth Training with NonOpt <nonopt_nonsmooth>
   Tips and Tricks <tips>
