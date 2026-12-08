API Reference
=============

The public API of ``humancompatible.train``, generated from the source docstrings.

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card:: :octicon:`stack;1.5em` Dual optimizers
      :link: dual_optimizers
      :link-type: doc

      ``humancompatible.train.dual_optim``: Lagrangian-based multiplier updates
      that pair with any PyTorch optimizer.

   .. grid-item-card:: :octicon:`git-branch;1.5em` SQP methods
      :link: sqp
      :link-type: doc

      ``humancompatible.train.sqp``: stochastic ghost-penalty SQP and the
      ``NonOpt`` nonsmooth solver.

   .. grid-item-card:: :octicon:`law;1.5em` Fairness utilities
      :link: utils
      :link-type: doc

      ``humancompatible.train.fairness``: fairness constraints and batch samplers.

.. toctree::
   :hidden:

   Dual Optimizers <dual_optimizers>
   SQP Methods <sqp>
   Fairness Utilities <utils>
