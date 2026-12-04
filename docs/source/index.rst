Rot8 Documentation
==================

.. image:: _static/logo.png
   :width: 200px
   :align: right

**Rot8** is an open-source workflow for the automated prediction of rotational
barriers about single bonds, with a focus on atropisomers.

Given a conformational ensemble and the four atoms :math:`i`--:math:`j`--:math:`k`--:math:`l`
of the stereogenic axis, Rot8

* explores the rotational path with machine-learning interatomic potentials
  (MLIPs) or GFN-xTB, using a relaxed **scan**, a **DyNEB** refinement or the
  single-ended growing string method (**SE-GSM**);
* optimises the conformational ensembles of ground states (GSs) and
  transition states (TSs) at the level of theory chosen by the user, from
  MLIPs to DFT, through `Ensemble Analyzer <https://github.com/andre-cloud/ensemble_analyzer>`_;
* validates every TS through its imaginary normal mode;
* returns Boltzmann-averaged barriers (:math:`\Delta E^{\ddagger}`,
  :math:`\Delta H^{\ddagger}`, :math:`\Delta G^{\ddagger}`) in a single report.

The package provides four command-line programs: the orchestrator ``rot8``, the
path-search engine ``rotobond``, and the analysis tools ``rot8_tscheck`` and
``rot8_timing``. A graphical front end for ``rotobond`` is available in UCSF
ChimeraX.

.. toctree::
   :maxdepth: 2
   :caption: Scientific Background

   theory.md

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   installation.md
   user_guide/workflow.md
   user_guide/protocol.md
   user_guide/ts_validation.md
   user_guide/output.md
   user_guide/cli_command.md
   user_guide/cli_tools.md
   user_guide/chimerax.md

.. toctree::
   :maxdepth: 2
   :caption: Tutorial and Examples

   tutorials/quickstart.md
   tutorials/example_1.md
   tutorials/example_2.md
   tutorials/example_3.md
   tutorials/example_4.md

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api_reference.rst

Citing Rot8
===========

If you use Rot8 in your work, please cite:

   A. Pellegrini, P. Righi, A. Mazzanti, M. Mancinelli, *Rot8: Automated
   Prediction of Rotational Barriers in Atropisomers with Machine-Learning
   Interatomic Potentials* (submitted).

and Ensemble Analyzer, which carries out all the optimisations, frequency
calculations and ensemble refinements of the workflow.

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
