# ABL-Prep

**ABL-Prep** is a collection of Python preprocessing tools designed to prepare
atmospheric data for an Atmospheric Boundary Layer (ABL) model.

The current workflow covers three main preprocessing tasks:

1. generation of the vertical grid used by the ABL model;
2. retrieval of atmospheric and surface data from the ECMWF ERA5 reanalysis;
3. reconstruction and vertical remapping of ERA5 atmospheric fields onto the
   ABL grid, including thermodynamic diagnostics and extrapolation over land.

The ERA5-to-ABL processing is performed by a single user-facing script,
`era5_to_abl.py`, controlled through a JSON configuration file.

## Repository structure

A typical repository layout is

```text
ABL-Prep/
├── data/                 # IFS L137 hybrid-coordinate A/B coefficients
├── era5/                 # ERA5 retrieval scripts and configuration
├── vgrid/                # ABL vertical-grid generation and grid files
├── remap/                # ERA5 -> ABL preprocessing
│   ├── era5_to_abl.py
│   └── era5_to_abl.json
├── final/                # Final daily forcing files (generated locally)
├── .gitignore
├── LICENSE
└── README.md
```

The `data/` directory contains the hybrid-coordinate coefficients required to
reconstruct the pressure of the 137 ERA5/IFS model levels.

Downloaded and generated NetCDF files are not intended to be tracked by Git.

## 1. ABL vertical grid

The vertical-grid utility generates the vertical coordinates required by the
ABL model.

The vertical transformation is based on a normalized coordinate
\(s \in [0,1]\) and is defined as

\[
z(s) = h_c s
+ \frac{h_{\max}-h_c}{\sinh(\theta_s)}\sinh(\theta_s s),
\]

where:

- \(h_{\max}\) is the height of the model domain;
- \(h_c\) controls the approximately uniform part of the grid close to the
  surface;
- \(\theta_s\) controls the stretching of the grid toward the top of the
  domain.

The grid contains both **T levels** and **W levels**, following the vertical
staggering used by the ABL model.

The main generated quantities are

```text
ght     height of T levels
ghw     height of W levels
e3t     vertical scale factor at T levels
e3w     vertical scale factor at W levels
```

The vertical-grid parameters are specified through a JSON configuration file.
A typical configuration is

```json
{
  "jpka": 50,
  "hmax": 2000.0,
  "hc": 400.0,
  "theta_s": 2.5,
  "force_z1": true,
  "z1": 10.0
}
```

The optional `force_z1` parameter can be used to constrain the height of the
first atmospheric model level.

## 2. ERA5 data retrieval

Atmospheric data are obtained from the **ECMWF ERA5 reanalysis** using the
Copernicus Climate Data Store API.

The ERA5 extraction script retrieves atmospheric model-level fields and
surface quantities required to initialize and force the ABL model.

Typical model-level fields include

```text
u       zonal wind
v       meridional wind
t       absolute air temperature
q       specific humidity
```

Surface pressure is obtained from

```text
lnsp    logarithm of surface pressure
```

Surface quantities may include

```text
z       surface geopotential
lsm     land-sea mask
sst     sea-surface temperature
```

together with quantities related to the atmospheric boundary layer and
turbulent air-surface exchanges, such as surface stress, roughness length,
boundary-layer height, and turbulent heat and moisture fluxes.

The geographical domain, time period, temporal sampling, model levels,
requested variables, horizontal resolution, and output directory are controlled
through the ERA5 JSON configuration file.

The ERA5-to-ABL pipeline supports both ERA5 layouts produced by the retrieval
script:

- one NetCDF file per field group (`single_ncdf_file = true`);
- one NetCDF file per analysis time (`single_ncdf_file = false`).

## 3. IFS L137 hybrid vertical coordinate

ERA5 atmospheric fields are provided on the **137-level hybrid sigma-pressure
vertical coordinate** of the ECMWF Integrated Forecasting System (IFS).

Pressure at an IFS half level is reconstructed according to

\[
p_{k+1/2} = A_{k+1/2} + B_{k+1/2}p_s,
\]

where \(p_s\) is surface pressure and \(A_{k+1/2}\) and \(B_{k+1/2}\) are the
fixed IFS hybrid-coordinate coefficients.

The 137-level configuration therefore contains **138 half levels**.

The corresponding A and B coefficients are distributed with ABL-Prep in the
`data/` directory. This avoids extracting the hybrid coefficients from an ERA5
GRIB file each time the preprocessing tools are used.

Surface pressure is reconstructed from ERA5 `lnsp` as

\[
p_s = \exp(\mathrm{lnsp}).
\]

The ERA5 model-level and interface heights are then reconstructed
hydrostatically relative to the local surface. This provides the finite-volume
geometry required by the vertical remapping.

## 4. ERA5 to ABL preprocessing

The complete ERA5-to-ABL transformation is handled by
`remap/era5_to_abl.py`.

For each ERA5 time record, the script performs the following operations in
memory:

1. **ERA5 vertical reconstruction**
   - reconstruct surface pressure from `lnsp`;
   - reconstruct pressure at IFS half levels and model levels;
   - compute dry potential temperature;
   - reconstruct model-level and interface heights above the local surface.

2. **Vertical remapping onto the ABL grid**
   - `theta` and `qv` are remapped with a conservative and monotone
     piecewise-linear finite-volume reconstruction;
   - negative source values of `qv` are clipped to a configurable lower bound,
     normally zero;
   - `u` and `v` are interpolated with a shape-preserving PCHIP interpolation
     by default; linear interpolation is also available.

3. **Thermodynamic diagnostics**
   - virtual potential temperature is computed for a dry-air + water-vapour
     mixture without phase change;
   - Exner pressure is reconstructed hydrostatically on ABL T levels;
   - moist-air density is diagnosed on the same levels.

4. **Horizontal extrapolation over land**
   - the ERA5 land-sea mask is used to distinguish land and ocean points;
   - land columns are filled from the nearest ocean column;
   - nearest-neighbour searches are performed on the sphere using a KD-tree,
     which handles longitude periodicity naturally.

5. **Daily production files**
   - the processed fields are written directly to one NetCDF file per UTC day;
   - no large intermediate NetCDF file is written by default;
   - processing is performed one ERA5 time record at a time so memory usage
     does not grow with the number of forcing times.

### Running the preprocessing

From the `remap/` directory, a typical call is

```bash
python era5_to_abl.py era5_to_abl.json
```

The processing options and file locations are controlled through
`era5_to_abl.json`. A typical configuration is

```json
{
  "era5_config": "../era5/era5.json",
  "data_dir": "../data",
  "hybrid_coefficients": "../data/era5_l137_hybrid_coefficients.npz",
  "abl_grid": "../vgrid/dom_cfg_abl.nc",

  "vertical_remapping": {
    "theta": "conservative_monotone_plm",
    "qv": "conservative_monotone_plm",
    "u": "pchip",
    "v": "pchip",
    "qv_floor": 0.0
  },

  "thermodynamics": {
    "mixture": "dry_air_plus_water_vapour",
    "phase_change": false,
    "exner_location": "ght",
    "density_location": "ght"
  },

  "land_extrapolation": {
    "enabled": true,
    "method": "nearest_ocean",
    "ocean_lsm_max": 0.5
  },

  "output": {
    "directory": "../final",
    "filename_prefix": "ABL_ERA5",
    "one_file_per_day": true,
    "auxiliary_surface_method": "copy_first_level",
    "float_precision": "float32",
    "compression": true,
    "compression_level": 2,
    "time_unlimited": true
  },

  "diagnostics": {
    "verbose": true
  }
}
```

If `data_dir` is omitted, the ERA5 data directory defined by the ERA5 retrieval
configuration is used.

## 5. Final ABL forcing files

The final files contain the following atmospheric variables:

```text
uwnd    eastward wind
vwnd    northward wind
humi    specific humidity
tpot    potential temperature
exnr    Exner pressure
rhom    density of moist air
```

They are stored using the legacy ABL vertical convention with a dimension of
size `jpka + 1`:

- index `0` is an auxiliary surface slot;
- indices `1:jpka+1` contain the physical ABL T-level values.

By default, the auxiliary surface slot is filled by copying the first physical
ABL level (`auxiliary_surface_method = "copy_first_level"`).

The `time` dimension is written as **UNLIMITED**, and one file is produced per
UTC day. With the default prefix, file names follow the pattern

```text
ABL_ERA5_yYYYYmMMdDD.nc
```

## 6. NetCDF files and Git

ERA5 input files and generated ABL forcing files can become large and are
intentionally excluded from the Git repository through `.gitignore`.

A minimal rule is

```text
*.nc
```

Python bytecode caches should also be ignored:

```text
__pycache__/
*.py[cod]
```

## Installation

Clone the repository with

```bash
git clone https://github.com/lemarief/ABL-Prep.git
cd ABL-Prep
```

The main Python dependencies are expected to include

```text
numpy
xarray
netCDF4
scipy
numba
cdsapi
```

They can for example be installed using

```bash
pip install numpy xarray netCDF4 scipy numba cdsapi
```

`numba` is used to accelerate the column-wise vertical remapping. The pipeline
contains a Python fallback, but Numba is recommended for large domains.

## Copernicus CDS configuration

Downloading ERA5 data requires access to the **Copernicus Climate Data Store
(CDS)** and a valid `cdsapi` configuration.

See the Copernicus Climate Data Store documentation for instructions on
installing and configuring the CDS API.

## Current preprocessing workflow

The current ABL-Prep workflow now provides the complete path from ERA5 model
levels to daily atmospheric forcing on the ABL vertical grid:

```text
ABL vertical-grid generation
          |
          v
ERA5 retrieval
          |
          v
era5_to_abl.py
    |-- IFS hybrid-coordinate reconstruction
    |-- conservative vertical remapping
    |-- PCHIP wind interpolation
    |-- Exner pressure and density diagnostics
    |-- nearest-ocean extrapolation over land
    `-- daily ABL NetCDF forcing files
```

The scientific processing stages remain separated internally in the Python
code, while the user-facing workflow is reduced to a single command.

## Development status

**ABL-Prep is currently under development.**

The ERA5-to-ABL atmospheric preprocessing chain is operational. Future
developments may include additional atmospheric boundary-condition tools,
surface forcing, bulk air-sea flux diagnostics, and ERA5/ABL consistency
checks.

## Author

**Florian Lemarié**

## License

Copyright Inria, 2026.

ABL-Prep is distributed under the **European Union Public Licence (EUPL),
version 1.2 or later** (`EUPL-1.2-or-later`).

See the [`LICENSE`](LICENSE) file for licensing information.
