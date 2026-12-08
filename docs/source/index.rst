:html_theme.sidebar_secondary.remove: true

humancompatible.train
=====================

.. container:: hc-hero

   .. container:: hc-hero-inner

      .. container:: hc-hero-copy

         .. rst-class:: hc-eyebrow

         Constrained learning for PyTorch · v\ |release|

         .. raw:: html

            <h1 class="hc-hero-title">Train neural networks that <span class="hc-grad">respect your constraints</span></h1>
            <p class="hc-hero-lead">
              Stochastic Lagrangian and SQP methods for PyTorch. Add fairness, safety or
              physical constraints to an existing training loop with a one-line change.
            </p>
            <div class="hc-hero-actions">
              <a class="hc-btn hc-btn--primary" href="getting_started.html">Get started <span aria-hidden="true">&rarr;</span></a>
              <a class="hc-btn hc-btn--secondary" href="tutorials/index.html">Tutorials</a>
              <a class="hc-btn hc-btn--secondary" href="https://github.com/humancompatible/train">GitHub</a>
            </div>

         .. code-block:: text
            :class: hc-install

            pip install humancompatible-train

      .. container:: hc-hero-visual

         .. raw:: html

            <div class="hc-window" aria-label="Example training loop">
              <div class="hc-window-bar"><i></i><i></i><i></i><span>train.py</span></div>
            <pre class="hc-window-code"><span class="k">from</span> humancompatible.train.dual_optim <span class="k">import</span> ALM

            optimizer = torch.optim.<span class="f">AdamW</span>(model.<span class="f">parameters</span>())
            dual = <span class="f">ALM</span>(m=<span class="n">1</span>, lr=<span class="n">0.01</span>, is_ineq=<span class="k">True</span>)

            <span class="k">for</span> x, group, y <span class="k">in</span> loader:
                optimizer.<span class="f">zero_grad</span>()
                logit = <span class="f">model</span>(x)
                loss = <span class="f">criterion</span>(logit, y)
                <span class="c"># demographic parity gap must stay below 0.05</span>
                constraint = <span class="f">dp_gap</span>(logit, group) - <span class="n">0.05</span>

                <span class="hl">lagrangian = dual.<span class="f">update_forward</span>(loss, constraint)</span>
                <span class="hl">lagrangian.<span class="f">backward</span>()</span>      <span class="c"># instead of loss.backward()</span>
                optimizer.<span class="f">step</span>()</pre>
            </div>


Why humancompatible.train
-------------------------

.. rst-class:: hc-lead

Constraints are part of the problem statement, not a penalty to tune by hand.
The library keeps the PyTorch workflow you already have and handles the multipliers for you.

.. grid:: 1 2 3 3
   :gutter: 3
   :class-container: hc-features

   .. grid-item-card:: :octicon:`plug;1.5em` Drop-in for PyTorch

      Dual optimizers sit next to any ``torch.optim`` optimizer. Compute the
      Lagrangian, call ``backward()``, and step as usual.

   .. grid-item-card:: :octicon:`arrow-switch;1.5em` Interchangeable methods

      ``ALM``, ``iALM``, ``PBM`` and ``nuPI`` share one interface, so comparing
      algorithms means changing a single line.

   .. grid-item-card:: :octicon:`pulse;1.5em` Built for stochastic constraints

      Designed for expectation constraints estimated on mini-batches, with
      momentum and multiplier clipping to handle noise.

   .. grid-item-card:: :octicon:`git-branch;1.5em` Beyond Lagrangians

      A stochastic ghost-penalty SQP solver and ``NonOpt``, a PyTorch port of a
      bundle method for nonsmooth objectives.

   .. grid-item-card:: :octicon:`law;1.5em` Fairness out of the box

      Demographic parity, equalized odds and loss parity constraints, plus
      group-balanced and proportional batch samplers.

   .. grid-item-card:: :octicon:`server;1.5em` Distributed-ready

      Pass a process group and constraint values are averaged across workers,
      so every replica keeps identical multipliers.


Algorithms
----------

.. rst-class:: hc-lead

Each method is implemented from its paper and exposed through the same PyTorch-style API.

.. list-table::
   :header-rows: 1
   :widths: 38 22 40
   :class: hc-table

   * - Method
     - Class
     - Reference
   * - Smoothed augmented Lagrangian
     - :class:`~humancompatible.train.dual_optim.ALM`
     - `arXiv:2504.07607 <https://doi.org/10.48550/arXiv.2504.07607>`__
   * - Inexact augmented Lagrangian, adaptive step
     - :class:`~humancompatible.train.dual_optim.iALM`
     - `Comput. Optim. Appl. (2024) <https://doi.org/10.1007/s10589-023-00521-z>`__
   * - Penalty-barrier method
     - :class:`~humancompatible.train.dual_optim.PBM`
     -
   * - PI-controlled multipliers
     - :class:`~humancompatible.train.dual_optim.nuPI`
     - `arXiv:2406.04558 <https://doi.org/10.48550/arXiv.2406.04558>`__
   * - Stochastic ghost-penalty SQP
     - :class:`~humancompatible.train.sqp.ghost.GhostSQP`
     - `arXiv:2307.02943 <https://arxiv.org/abs/2307.02943>`__
   * - Nonsmooth bundle method (NonOpt)
     - :class:`~humancompatible.train.sqp.NonOpt`
     - `arXiv:2503.22826 <https://doi.org/10.48550/arXiv.2503.22826>`__
   * - Moreau-envelope smoothing
     - :class:`~humancompatible.train.dual_optim.MoreauEnvelope`
     -


Examples
--------

.. rst-class:: hc-lead

Start from a tutorial in the docs, or open one of the notebooks in the repository.

.. grid:: 1 2 3 3
   :gutter: 3
   :class-container: hc-examples

   .. grid-item-card:: Fair income classification
      :link: tutorials/basic_usage
      :link-type: doc

      Demographic parity on U.S. Census data with ``ALM``.

      .. card-footer::

         Tutorial :octicon:`arrow-right`

   .. grid-item-card:: Ghost-penalty SQP
      :link: tutorials/ghost_sqp_fairness
      :link-type: doc

      The same fairness task solved with stochastic SQP instead of a dual optimizer.

      .. card-footer::

         Tutorial :octicon:`arrow-right`

   .. grid-item-card:: Nonsmooth training
      :link: tutorials/nonopt_nonsmooth
      :link-type: doc

      Minimize kinked, worst-case objectives full-batch with ``NonOpt``.

      .. card-footer::

         Tutorial :octicon:`arrow-right`

   .. grid-item-card:: Physics-informed networks
      :link: https://github.com/humancompatible/train/blob/main/examples/learn_PDE.ipynb

      Solve an anisotropic Poisson equation with boundary conditions as constraints.

      .. card-footer::

         Notebook :octicon:`link-external`

   .. grid-item-card:: DAG structure learning
      :link: https://github.com/humancompatible/train/blob/main/examples/learn_DAG.ipynb

      Learn a directed acyclic graph from data under an acyclicity constraint.

      .. card-footer::

         Notebook :octicon:`link-external`

   .. grid-item-card:: Loss parity
      :link: https://github.com/humancompatible/train/blob/main/examples/fair_loss_constraint.ipynb

      Bound the loss difference between groups, as in the benchmark paper.

      .. card-footer::

         Notebook :octicon:`link-external`


Citing
------

.. rst-class:: hc-lead

If you use humancompatible.train in your research, please cite:

.. code-block:: bibtex

   @inproceedings{kliachkin2026benchmarking,
     title     = {Benchmarking Stochastic Approximation Algorithms for
                  Fairness-Constrained Training of Deep Neural Networks},
     author    = {Kliachkin, Andrii and Lep{\v{s}}ov{\'a}, Jana and
                  Bareilles, Gilles and Mare{\v{c}}ek, Jakub},
     booktitle = {14th International Conference on Learning Representations},
     url       = {https://arxiv.org/abs/2507.04033},
     year      = {2026}
   }


.. toctree::
   :hidden:

   Install <install>
   Get Started <getting_started>
   Tutorials <tutorials/index>
   API Reference <api_reference/index>
   Support <support>
