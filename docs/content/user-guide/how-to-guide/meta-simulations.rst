.. _meta-simulations:

===========================
Setting up meta simulations
===========================

A meta simulation lets you split a forward problem into smaller simulations
and call ``dpred`` once for the whole problem. The choice of class depends on
what each simulation predicts. Does it predict a different set of data, a
contribution to the same data, or the same survey at a different time?

In the examples below, each row of the sensitivity matrix ``G`` represents a
receiver and each column represents a cell. We use a small
:class:`~simpeg.simulation.LinearSimulation` so we can check the predictions
against ``G @ model`` directly.

.. code:: python

    import numpy as np
    from simpeg import maps
    from simpeg.meta import MetaSimulation, RepeatedSimulation, SumMetaSimulation
    from simpeg.simulation import LinearSimulation

    G = np.array([[1.0, 2.0], [3.0, 4.0]])
    model = np.array([2.0, 3.0])

    def make_simulation(matrix):
        model_map = maps.IdentityMap(nP=matrix.shape[1])
        return LinearSimulation(G=matrix, model_map=model_map)

Split the survey by receiver
----------------------------

Use :class:`~simpeg.meta.MetaSimulation` to concatenate predictions from
distinct simulations. Pair each simulation with a mapping that takes the
full model and returns the input model for that simulation. Here both
receivers see both cells, so each mapping passes the full model through
unchanged.

.. code:: python

    simulations = [make_simulation(row) for row in np.vsplit(G, 2)]
    mappings = [maps.IdentityMap(nP=2) for _ in simulations]
    combined = MetaSimulation(simulations, mappings)
    np.testing.assert_allclose(combined.dpred(model), G @ model)

The order of the simulations determines the order of the predicted data.
Use the same order for your observed data when setting up an inversion.

Split the model by cell
-----------------------

For an additive response such as gravity, we can compute each cell's
contribution at both receivers. Use :class:`~simpeg.meta.SumMetaSimulation`
to add these contributions element by element. Every simulation must predict
the same number of data in the same order. Here :class:`~simpeg.maps.Wires`
selects the model parameter for each column of ``G``.

.. code:: python

    simulations = [make_simulation(column) for column in np.hsplit(G, 2)]
    cells = maps.Wires(("left", 1), ("right", 1))
    summed = SumMetaSimulation(simulations, [cells.left, cells.right])
    np.testing.assert_allclose(summed.dpred(model), G @ model)

Repeat a survey over time
-------------------------

If the survey geometry and sensitivity matrix stay the same, use
:class:`~simpeg.meta.RepeatedSimulation` to reuse a single simulation.
Stack the models for the two surveys and supply one mapping per survey.
The predictions are concatenated in the order of the mappings.

.. code:: python

    monitor = np.array([3.0, 5.0])
    epochs = maps.Wires(("baseline", 2), ("monitor", 2))
    simulation = make_simulation(G)
    repeated = RepeatedSimulation(simulation, [epochs.baseline, epochs.monitor])
    predicted = repeated.dpred(np.r_[model, monitor])
    np.testing.assert_allclose(predicted, np.r_[G @ model, G @ monitor])

.. note::

    The classes in :mod:`simpeg.meta` are under active development. You may
    see a warning when you create a meta simulation.
