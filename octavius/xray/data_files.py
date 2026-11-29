"""

Finds the data files that mock X-ray observations need.

SOXS downloads its own instrument files (responses, backgrounds, PSFs, absorption tables) into its data directory when
they are first needed: by default the user's cache directory, or the SOXS_DATA_DIR environment variable or SOXS
configuration file if set. yt's X-ray emissivity fields need an APEC emissivity table, which yt does not download; it
ships with Octavius (octavius/data/apec_emissivity_v3.h5, the file on yt's data server), as the catalogue's X-ray
properties use it too.

The X-ray packages are optional dependencies (pip install octavius[xray]), so they are imported inside the functions.

"""

import os
from importlib.resources import files
from pathlib import Path


def xray_data_dir() -> Path:
    """
    Returns the directory where SOXS keeps its downloaded data files.

    AI-generated: claude-opus-5-5
    """
    from soxs.utils import soxs_cfg

    # SOXS's downloader uses the SOXS_DATA_DIR environment variable when it is set, else the configured directory
    return Path(os.environ.get("SOXS_DATA_DIR") or soxs_cfg.get("soxs", "soxs_data_dir"))


def instrument_file(file_name: str) -> str:
    """
    Returns the path to a SOXS instrument file (e.g. an ARF or RMF), which SOXS downloads if it does not have it yet.

    AI-generated: claude-opus-5-5
    """
    from soxs.utils import get_data_file

    return get_data_file(file_name)


def apec_table_dir() -> Path:
    """
    Returns the directory holding the APEC emissivity table shipped with Octavius (apec_emissivity_v3.h5, version 3 as
    yt expects), to pass as data_dir to yt.add_xray_emissivity_field.

    AI-generated: claude-opus-5-5
    """
    return Path(str(files("octavius").joinpath("data")))
