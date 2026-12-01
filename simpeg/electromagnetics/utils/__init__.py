"""
===================================================================
Electromagnetics Utilities (:mod:`simpeg.electromagnetics.utils`)
===================================================================

.. currentmodule:: simpeg.electromagnetics.utils


Current Utilities
=================

.. autosummary::
  :toctree: generated/

  edge_basis_function
  getStraightLineCurrentIntegral
  segmented_line_current_source_term
  line_through_faces

Waveform Utilities
==================

.. autosummary::
  :toctree: generated/

  omega
  k
  VTEMFun
  convolve_with_waveform
  generate_diffusive_time_steps

"""

from .waveform_utils import (
    omega,
    k,
    VTEMFun,
    convolve_with_waveform,
    generate_diffusive_time_steps,
)

from .current_utils import (
    edge_basis_function,
    getStraightLineCurrentIntegral,
    segmented_line_current_source_term,
    line_through_faces,
)
