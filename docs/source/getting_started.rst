Getting Started
===============

Quick Start
-----------

After installing humancompatible-train, import the dual optimizer you want to use:

.. code-block:: python

   from humancompatible.train.dual_optim import ALM

Basic Example
-------------

This is an abstract code sample; :doc:`tutorials/basic_usage` is a complete, runnable
example with an inequality constraint.

.. code-block:: python

    from humancompatible.train.dual_optim import ALM

    device = ...
    num_constraints = ...

    optimizer = torch.optim.Adam(model.parameters(), ...)
    dual_optimizer = ALM(m=num_constraints, ..., device=device)

    for inputs, labels in dataloader:
        # evaluate objective
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        # evaluate tensor of constraints
        constraints = evaluate_constraints(inputs, labels, ...)
        # evaluate lagrangian and update dual variables
        lagrangian = dual_optimizer.update_forward(loss, constraints)
        # backward pass and step
        lagrangian.backward()
        optimizer.step()
        optimizer.zero_grad()

Next Steps
----------

- :doc:`tutorials/copt_overview` explains the constrained problem and the methods.
- :doc:`tutorials/basic_usage` trains a classifier under a fairness constraint.
- :doc:`tutorials/ghost_sqp_fairness` solves the same problem with the SQP method ``GhostSQP``.
- If you encounter issues, see :doc:`support`.
