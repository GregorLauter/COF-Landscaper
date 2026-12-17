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
peak analysis, and optional peak-position-based cell correction.

.. autosummary::
   :toctree: _autosummary

   coflandscaper.PXRD


Peak-position cell correction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Put one or more COF-Landscaper CIFs with explicit P1 atom, parent and
layer identities and one experimental XY file in ``input/``. Run from its
parent directory. Set the wavelength in Å to match the measurement.

.. code-block:: python

   pxrd = cl.PXRD(wavelength=1.5406)
   pxrd.plot_sim_vs_exp()
   regions = pxrd.suggest_peak_regions(n_basal_regions=2, refine_ild=True)
   # regions[2] = None                      # exclude region 2
   # regions[1] = ("basal", (4.0, 5.5))     # replace its window in degrees 2θ
   pxrd.generate_corrected_cif(peak_regions=regions, model="both")

Review the common windows in the preview. Each structure has its own
indexed reflections. The default ``n_basal_regions=None`` keeps all eligible
basal windows in ascending 2θ order. Stacking windows are additional and
require ``refine_ild=True`` for automatic detection. Without a stacking
assignment the perpendicular repeat stays fixed. You can also supply
manual assignments with the same numbering. Use disjoint reflection groups.

Choose ``"scale"`` or ``"angle"`` for a single model. The ``"both"`` option
fits them independently from each input CIF and the same measurement.
For offsets alone, ``pxrd.peak_position_diagnostics(peak_regions=regions)``
returns region and summary tables without generating candidates.
Use ``pxrd.plot_sim_vs_exp(xlim="region[1]")`` on the same instance to
inspect a fitted region.

The measured centre in each window comes from one bounded pseudo-Voigt
peak (amplitude, centre, FWHM and mixing fraction) on a linear background.
Select a window representing one experimental feature. Unresolved components,
poor assignments or an incorrect wavelength can bias the centre. The fit
does not refine the instrument or determine the correct indexing.

Let :math:`A` have Cartesian lattice vectors as rows,
:math:`n=(a\times b)/|a\times b|`, :math:`H=c\cdot n` and
:math:`c_\parallel=c-Hn`. In the scale model multiply both basal vectors by
:math:`s>0`. In the angle model keep both lengths and the direction of
:math:`a`, and set
:math:`b'=|b|(\cos\gamma'\,\hat a+\sin\gamma'\,(n\times\hat a))`,
with :math:`0<\gamma'<\pi`. In either model :math:`c'=c_\parallel+tHn`;
:math:`t>0` when stacking is adjusted and :math:`t=1` otherwise.
Mean ILD is :math:`|tH|/N` for :math:`N` layers. Fractional coordinates stay
fixed, so Cartesian bonds and the shortest-image physical ILS can change.
Inspect the candidate before any separate fixed-cell relaxation.

For a column of Miller indices :math:`h`,
:math:`1/d_h^2=h^T(AA^T)^{-1}h` and
:math:`q_h=2\arcsin(\lambda/(2d_h))` is converted to degrees.
Each starting window defines a fixed set of positive-intensity reciprocal
points. The two Friedel partners have equal intensities in pymatgen's real
X-ray scattering model and are counted once with their combined weight.
Other coincident contributions retain their individual weights and can split.
At every trial metric pymatgen recalculates their unscaled intensities.
For each region :math:`r`,
:math:`\Delta_r=\sum_{h\in r}I_h q_h/\sum_{h\in r}I_h-q_{\rm exp,r}`.
The objective is :math:`\sum_r\Delta_r^2` with equal weight per region;
the reported RMSE is :math:`\sqrt{\sum_r\Delta_r^2/R}` for :math:`R` regions.

Reports contain the six cell parameters (a, b, c in Å, then α, β, γ in
degrees), mean ILD and ILS (Å), assigned indices, regional offsets,
numerical diagnostics, warnings and file hashes. Both comparison PDFs use
the atomic structure. The initial point is the input cell. Positive length factors are fitted
in logarithmic coordinates and the basal angle increment in radians. A
deficient local Jacobian flags an ambiguous candidate. Full rank alone cannot establish a unique global solution or an
experimental uncertainty. Basal length changes greater than 3% and 10%
trigger progressively stronger inspection advisories. ILS is unavailable
for more than two layers or ambiguous periodic correspondence.
Inspect the ``_scale.cif`` and ``_angle.cif`` candidates in ``corrected/``.
Reports and plots are in ``analysis/``. To relax every candidate separately
at fixed cell and inspect the results, use the following calls.

.. code-block:: python

   cl.GeometryOpt().run_fixed()
   cl.AnalyzeStacking().analyze_folder("optimized")
   pxrd.plot_sim_vs_exp(input_folder="optimized")

The relaxed CIFs retain their filenames in ``optimized/``. Check convergence
in ``energies.csv`` or ``analysis/final_structures.csv``. Relative energies
refer only to the new batch. Original calculator settings are not inferred.
Use a fresh directory for different inputs or settings.


Optional CRYSTAL/DFT Workflow
-----------------------------

Classes for the optional CRYSTAL23 single-point and geometry-optimization
workflow.

.. autosummary::
   :toctree: _autosummary

   coflandscaper.Crystal
   coflandscaper.CrystalSP
   coflandscaper.CrystalOpt