# Codebase Principles

## Agnosticism

`run_octavius.py` demonstrates a core principle in the separation between `analyse_snapshot()` and `execute_pipeline()`: the pipeline should be agnostic to its inputs. The core routines do not know whether they receive data from a SWIFT or GIZMO snapshot, or whether the halo IDs came from an external catalogue or the snapshot itself. This is achieved through modular generic classes such as `SnapshotReader` and `HaloSource`. 

Furthermore, the pipeline should be agnostic to any form of MPI communication. You will notice `MPI.COMM_WORLD` is not directly called during `execute_pipeline()`. When writing code called by the pipeline, the only form of parallelism to contend with is the relatively simple `prange` and `parallel=True` flags in `numba`.

The catalogue outputs, such as dataset names and units, should also be agnostic to the inputs. 

This means the read-in classes and functions should be thought of as parsers which translate simulation-specific fields into the domain of Octavius.

## Dataclasses

The codebase contains dozens of [dataclasses](https://docs.python.org/3/library/dataclasses.html). Dataclasses are highly-convenient containers for data with more rigour than a standard dictionary or tuple. They offer typed access to attributes, which enables code editors such as VS code to offer auto-complete and linting. They also allow for better documentation of their contents through type annotations, built-in `__repr__`, and naming. They can be used as follows:

```python
from dataclasses import dataclass

@dataclass(slots=True, frozen=True)  # see below
class Container:
    array: np.ndarray,
    value: int,
    key: str,
```

:::{warning}
`numba` does not yet accept dataclasses. For a similar experience, you can use `namedtuple` provided by the default package `collections`, which is supported. It is generally better to pass arrays directly unless the function signature would become unwieldy.
:::

There are two primary flags you will see on dataclasses in Octavius:

- `slots=True`: this reduces memory usage by removing some dictionary-like behaviour; it should always be enabled.
- `frozen=True`: this makes the dataclass immutable, which is often useful to prevent code accidentally corrupting the contents; only turn this on if the dataclass is not supposed to be modified once instantiated, only accessed.

You can use the `replace` function from the `dataclasses` library to modify a frozen dataclass if needed.

## Documentation

Octavius aims to adhere to high standards of documentation in the codebase. To this end, please type-annotate function signatures and variables with unconventional structure. Docstrings should be include a brief description of what the function does, and what it returns (user-facing functions should please adhere to the [numpy docstring style](https://numpydoc.readthedocs.io/en/latest/format.html)). 

As an example, consider a function which adds a number to an array and returns the array:

```python
def add(x1, x2):
    return x1 + x2
```

In Octavius, we type-annotate the signature and what it returns, so our function might look like:

```python
def add(x1: np.ndarray, x2: float) -> np.ndarray:
    """
    Adds value 'x2' to the input 'x1' array. Returns:

    - result: the resulting array.
    """
    result = x1 + x2
    return result
```

## Performance

Octavius is designed to be a high-performance package. This means the memory profile should be lean, and the runtime fast. To achieve this, you will find most of the codebase is compiled with `numba` for machine-level speed. The membership mapping is maintained through arrays for vectorised slicing operations. It is therefore recommended to consult the [numba performance tips](https://numba.readthedocs.io/en/stable/user/performance-tips.html) to optimise your code. It is helpful to consult the [supported Python](https://numba.readthedocs.io/en/stable/reference/pysupported.html) and [supported numpy](https://numba.readthedocs.io/en/stable/reference/numpysupported.html) features documentation too, as sometimes workarounds are necessary when `njit` does not support the behaviour you might be trying to run.

The index mapping is, in my view, the most difficult aspect of the codebase to learn. Constructing, reordering and indexing the membership arrays is not immediately intuitive and will often require you to work through the process with pen and paper. This is especially true when MPI gets involved at the catalogue-writing step. However, the membership arrays are justified on the basis of the significant performance boosts they provide. 

:::{warning}
Membership arrays are _inclusive_ under substructure, meaning a particle can belong to multiple groups. For this reason, you should always loop over groups and access particles instead of trying to access the group of a particle when writing code.
:::

## pathlib.Path

Octavius relies on the default library `pathlib` instead of raw strings or `os` for file operations. `pathlib.Path` objects provide a modern, object-oriented and intuitive way of working with files in Python.

## Keyword Arguments

There is a general convention of using keyword arguments where possible. This is because, owing to `numba`, function signatures can sometimes get quite long and complex. See [adding a new stage](new_property.md) for more context.
