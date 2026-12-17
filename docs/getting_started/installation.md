# Installation

Octavius is available on [PyPI](https://pypi.org/project/octavius/) and [conda-forge](https://anaconda.org/channels/conda-forge/packages/octavius/overview). 

```bash
conda install -c conda-forge octavius
pip install octavius
```

For photometry, please specify the optional dependency as such:

```bash
pip install "octavius[photometry]"
```

For mock X-ray observations (with moxha), and also their spectral fitting, install the X-ray extras (see [Mock X-ray Observations](../guide/xray.md)):

```bash
pip install "octavius[xray]"
pip install "octavius[xray-fitting]"
```

The SZ maps and mock SZ telescopes need no extras, except CAMB for primary-CMB realisations (see [SZ Maps](../guide/sz.md)):

```bash
pip install "octavius[sz]"
```

For developers, please either clone or fork and specify the developer tools.

```bash
pip install -e ".[dev,docs,test]"
```

The package is currently pinned to relatively recent versions of its dependencies. The package manager [uv](https://docs.astral.sh/uv/) provides a fast, user-friendly installation route and methods for integration into existing projects.

```bash
uv pip install octavius
uv add octavius
```
