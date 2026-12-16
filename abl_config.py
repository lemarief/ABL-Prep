"""Translate the single user configuration into existing stage interfaces.

Physical constants remain fixed in the validated Python/Fortran kernels.
Paths are relative to the user configuration, never the working directory.
"""
import json
from pathlib import Path
from copy import deepcopy

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config/abl_prep.json"

def read_config(path):
    return json.loads(Path(path).read_text())

def absolute(base, value):
    return str((Path(base) / Path(value).expanduser()).resolve())

def stage_config(path, stage):
    path = Path(path).resolve()
    cfg = read_config(path)
    if "paths" not in cfg:
        return cfg  # Internal stage configuration or legacy standalone input.
    paths = {k: absolute(path.parent, v) for k, v in cfg["paths"].items()}
    output = deepcopy(cfg["output"])
    output.update(directory=paths["output_dir"], filename_prefix="ABL_ERA5_WORK")
    if stage == "grid":
        return dict(cfg["vertical_grid"], outfile=paths["abl_grid"])
    if stage == "remap":
        return {**{k: paths[k] for k in ("era5_config", "hybrid_coefficients", "abl_grid")},
                **{k: deepcopy(cfg[k]) for k in ("vertical_remapping", "thermodynamics", "land_extrapolation", "surface_pressure_filter", "diagnostics")},
                "output": output}
    common = dict(input_dir=paths["output_dir"], file_pattern="ABL_ERA5_WORK_y????m??d??.nc")
    if stage == "pressure":
        pg = deepcopy(cfg["ABL1d"]["horizontal_pressure_forcing"])
        pg.update(ocean_lsm_max=cfg["land_extrapolation"]["ocean_lsm_max"], overwrite=output["overwrite"])
        if pg["output_mode"] not in ("pressure_gradient", "geostrophic_wind"):
            raise ValueError("Invalid ABL1d.horizontal_pressure_forcing.output_mode")
        return dict(common, pressure_gradient=pg)
    if stage == "turbulence":
        options = deepcopy(cfg["ABL3d"])
        options["io"]["compression_level"] = output["compression_level"]
        return {**common, **{k: paths[k] for k in ("abl_grid", "bulk_library", "tke_library")}, **{k: options[k] for k in ("bulk", "tke", "io")}}
    raise ValueError(f"Unknown stage: {stage}")
