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


Stacking descriptors
~~~~~~~~~~~~~~~~~~~~

Matrix CIFs encode the parent site and layer of every atom. For example,
``CCL17L1P42N2`` identifies carbon at parent site 17 in layer 1 of a
42-site, two-layer repeat (both indices start at zero). Keep the labels
when editing or converting structures. Analysis requires explicit,
fully occupied P1 sites and a complete identity map for one or two layers.
An unlabelled optimised CIF cannot establish which periodic copies correspond.
For CRYSTAL, retain the original generated ``.d12`` alongside the matching
``.out``. The job title binds its parent-major, layer-minor atom numbering to
the submitted geometry. Extraction checks the initial numbered coordinates
and restores the labels by final atom number.

``AnalyzeStacking.run()`` displays mean ILD and ILS. In
``final_structures.csv`` (or its DFT counterpart), ``Stacking`` records the
initial matrix mode. The filename retains the nominal PES coordinates used
for screening and selection. The remaining geometry columns measure the
actual final structure. Lengths are in Å. Array-valued CSV fields contain
JSON arrays in layer order, including the last interface to the next periodic
cell. Signed basal vectors are expressed along unit **a** and **n** × unit
**a**, where **n** is the unit normal to **a** and **b**.

* ``layers``, ``interface_ILD``, ``ILD``. Each gap is the normal separation
  of corresponding layers. The gaps sum to the normal cell height. Their
  mean equals the absolute normal projection of **c** divided by the layer count.
* ``physical_xy``, ``interface_ILS``, ``ILS``. For each interface, the
  representative translation is the arithmetic mean over corresponding heavy
  atoms after coherent periodic reconstruction. ``translation_rms`` measures
  the RMS three-dimensional departure from that translation for each interface.
  The shortest equivalent basal vector uses the complete in-plane lattice metric.
  Its length is the physical ILS, invariant under equivalent basal translations.
  The reported mean is the arithmetic mean of the individual lengths.
* ``inclined_xy``, ``inclined_magnitude``, ``stored_xy``. The common inclination
  is the lateral projection of the stored **c** divided by the layer count.
  In a bilayer the first stored interface vector is the image closest to that
  common incline. The second completes the stored periodic repeat.
* ``internal_xy``, ``internal_magnitudes``, ``mean_internal``. Subtract the
  common inclination from each stored interface vector. The resulting vectors
  sum to zero. Reindexing **c** by a basal lattice vector can change this
  decomposition while preserving physical ILS. Inclined and internal magnitudes
  are not additive contributions to physical ILS.
* ``physical_image_status`` (one value per interface) and
  ``internal_image_status`` (first interface). Numerical metric ties choose the
  lexicographically largest residual fractional pair in the stored **a**, **b**
  basis. The length tolerance is 64 machine epsilons scaled to the lattice and
  displacement. A distinct runner-up within 0.000001 Å is flagged
  ``near-boundary`` to expose sensitivity to CIF rounding. Only the first
  decomposition image is selected; closure fixes its partner.

The fitter requires a coherent heavy-atom displacement cloud. It reports an
error if normal images cannot be resolved or the basal cloud cannot be
certified inside one quarter of the shortest basal lattice translation.
Large differential deformation can therefore leave correspondence-based
descriptors unavailable even when atom labels survive.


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