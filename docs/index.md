---
hide-toc: true  # remove RHS sidebar
---

<div style="text-align: center;">

# octavius: The Next Generation Simulation Analysis Toolkit

<div style="margin-bottom: 1.5em;"></div>

[![PyPI](https://img.shields.io/pypi/v/octavius)](https://pypi.org/project/octavius/)
[![DOI](https://zenodo.org/badge/1136349333.svg)](https://doi.org/10.5281/zenodo.22166418)
[![Python](https://img.shields.io/pypi/pyversions/octavius)](https://pypi.org/project/octavius/)
[![CI](https://github.com/jp-duminy/octavius/actions/workflows/ci.yml/badge.svg)](https://github.com/jp-duminy/octavius/actions)
[![codecov](https://codecov.io/gh/jp-duminy/octavius/graph/badge.svg?token=71Y900J2OY)](https://codecov.io/gh/jp-duminy/octavius)
[![Licence](https://img.shields.io/badge/licence-BSD--3--Clause-blue)](https://github.com/jp-duminy/octavius/blob/main/LICENCE)
[![Project Status: Active – The project has reached a stable, usable state and is being actively developed.](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)

</div>

<div style="margin-bottom: 3.0em;"></div>

```{image} _static/banner.webp
:alt: Octavius
:align: center
:width: 700px
```

<div style="margin-bottom: 3.0em;"></div>
<div style="text-align: center;">

**Version:** 0.9.4

**Useful Links:** | [Installation](getting_started/installation.md) | [Quickstart](getting_started/quickstart.md) | [Five-Minute Guide](getting_started/five_minute_guide.md) | [GitHub](https://github.com/jp-duminy/octavius) | [What's New](https://github.com/jp-duminy/octavius/releases)

</div>

<div class="landing-body" markdown="1">

`octavius` is a high-performance, fully-parallelised galaxy simulation analysis toolkit written entirely in Python. When run on a simulation snapshot, `octavius` produces HDF5 analysis cross-matched galaxy/halo catalogues containing a wide range of pre-computed properties along with particle membership information.  It further provides a platform for numerous follow-on science analyses.

Features include:

- Support for [SWIFT](https://swift.strw.leidenuniv.nl/) (EAGLE, KIARA, COLIBRE), [SIMBA](https://ui.adsabs.harvard.edu/abs/2019MNRAS.486.2827D/abstract) and [SIMBA-C](https://academic.oup.com/mnras/article/525/1/1061/7239294), and [TNG](https://www.tng-project.org/) snapshots
- Support for [AHF](https://iopscience.iop.org/article/10.1088/0067-0049/182/2/608), [HBT-HERONS](https://hbt-herons.strw.leidenuniv.nl/) and [SUBFIND](https://www.tng-project.org/data/docs/specifications/#sec2b) halo catalogues, or use the built-in 3DFoF halo finder
- Snapshot-agnostic catalogues with hundreds of homogeneously-calculated properties for (sub)haloes and galaxies
- Built-in galaxy finding with a 6DFoF applied to dense gas and stars, cross-matched (but not equivalent) to subhaloes
- User-friendly units-enabled API for working with output catalogues to access computed properties and halo hierarchies.
- Access to particle membership for each galaxy or (sub)halo, allowing user-defined property calculations
- Photometry computed in all [FSPS](https://dfm.io/python-fsps/current/)-compatible bands with and without line-of-sight dust attenuation
- Ability to output individual galaxy spectra and re-configure FSPS and attenuation options on-the-fly
- Ability to build lightcones from galaxy or halo catalogues, optionally including redshift-space distortions
- Mock X-ray observations of haloes using pyXSIM and SOXS, plus fitting of resulting spectra to extract X-ray properties in annuli
- Thermal and kinetic SZ maps of haloes and mock SZ telescope observations, after pymsz
- Highly optimised for speed, memory, and scalability
- Comprehensive unit and regression tests for stability

To get started, begin with the [installation](getting_started/installation.md) guide, and then to run it see the [five-minute guide](getting_started/five_minute_guide.md).

Octavius is the spiritual successor to [caesar](https://caesar.readthedocs.io/). `caesar` users should please refer to the [Caesar users guide](guide/caesar_users_guide.md).

</div>

<div style="margin-bottom: 3.0em;"></div>

<div style="text-align: center;">
<pre style="display: inline-block; text-align: left;">
████████████████████████████████████
▄                                  ▄
▄ ░█▀█░█▀▀░▀█▀░█▀█░█░█░▀█▀░█░█░█▀▀ ▄
▄ ░█░█░█░░░░█░░█▀█░▀▄▀░░█░░█░█░▀▀█ ▄
▄ ░▀▀▀░▀▀▀░░▀░░▀░▀░░▀░░▀▀▀░▀▀▀░▀▀▀ ▄
▄                                  ▄
████████████████████████████████████
</pre>
</div>

```{toctree}
:hidden:
:caption: Getting Started

getting_started/five_minute_guide
getting_started/installation
getting_started/quickstart
features/index
```

```{toctree}
:hidden:
:caption: User Manual

guide/catalogue_section
guide/analyser
examples/index
```

```{toctree}
:hidden:
:caption: Developer Manual

developers/contributions
api/index
guide/caesar_users_guide
developers/glossary
```
