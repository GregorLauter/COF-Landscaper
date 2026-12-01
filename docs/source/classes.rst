Classes
=======

The main COF-Landscaper classes are organized below according to the stages of
the workflow. For complete worked examples, see the example workflows provided
in the repository.


Structure Construction
----------------------

Classes for constructing COF structures and generating interlayer-distance
(ILD) and interlayer-slipping (ILS) structure matrices. Matrix generation
starts from one isolated layer and defines zero slip as perpendicular AA
stacking. An explicit ``ils_angle`` is measured from lattice vector **a**,
counterclockwise when viewed from the positive **a** × **b** normal.
Automatic endpoints use the full basal vector length. For sheared input
cells the last sampled slip or its filename can differ from older matrices.

.. autosummary::
   :toctree: _autosummary

   coflandscaper.BuildCOF2D
   coflandscaper.CreateMatrix
   coflandscaper.ChangeIld
   coflandscaper.IlsSerr
   coflandscaper.IlsIncl


Analysis and Visualization
--------------------------

Classes for potential-energy-landscape analysis, structure selection, stacking
analysis, and structure visualization.

.. autosummary::
   :toctree: _autosummary

   coflandscaper.Landscape
   coflandscaper.SelectCofs
   coflandscaper.AnalyzeStacking
   coflandscaper.VisualizeCOF
   coflandscaper.Supercell


Energy Calculations and Optimization
------------------------------------

Classes for single-point energy calculations and geometry
optimization using ASE-compatible calculators.

.. autosummary::
   :toctree: _autosummary

   coflandscaper.SinglePoint
   coflandscaper.GeometryOpt


PXRD Analysis and Refinement
----------------------------

Classes for simulated PXRD generation, comparison with experimental PXRD data,
peak analysis, and PXRD-guided structural refinement.

.. autosummary::
   :toctree: _autosummary

   coflandscaper.PXRD


Optional CRYSTAL/DFT Workflow
-----------------------------

Classes for the optional CRYSTAL23 single-point and geometry-optimization
workflow.

.. autosummary::
   :toctree: _autosummary

   coflandscaper.Crystal
   coflandscaper.CrystalSP
   coflandscaper.CrystalOpt