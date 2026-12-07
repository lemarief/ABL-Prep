# ABL-Prep

**ABL-Prep** is a collection of Python preprocessing tools designed to prepare atmospheric data for an Atmospheric Boundary Layer (ABL) model.

The current version of the repository focuses on two main preprocessing steps:

1. generation of the vertical grid used by the ABL model;
2. retrieval of atmospheric and surface data from the ECMWF ERA5 reanalysis.

Future developments will include the vertical interpolation and remapping of ERA5 atmospheric fields onto the ABL vertical grid.

---

## Repository structure

The repository is organized around the following components:

```text
ABL-Prep/
│
├── data/
│   └── ...                         # IFS L137 hybrid-coordinate coefficients
│
├── ...                             # ABL vertical-grid generation script
├── ...                             # ERA5 retrieval script
├── ...json                         # Configuration files
│
├── .gitignore
└── README.md
```

The `data/` directory contains the hybrid-coordinate coefficients required to reconstruct the pressure of the 137 ERA5/IFS model levels.

Downloaded ERA5 NetCDF files are not tracked by Git.

---

## 1. ABL vertical grid

The vertical-grid utility generates the vertical coordinates required by the ABL model.

The vertical transformation is based on a normalized coordinate

\[
s \in [0,1]
\]

and is defined as

\[
z(s)
=
h_c s
+
\frac{h_{\max}-h_c}{\sinh(\theta_s)}
\sinh(\theta_s s),
\]

where:

- \(h_{\max}\) is the height of the model domain;
- \(h_c\) controls the approximately uniform part of the grid close to the surface;
- \(\theta_s\) controls the stretching of the grid toward the top of the domain.

The grid contains both **T levels** and **W levels**, following the vertical staggering used by the ABL model.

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

The optional `force_z1` parameter can be used to constrain the height of the first atmospheric model level.

---

## 2. ERA5 data retrieval

Atmospheric data are obtained from the **ECMWF ERA5 reanalysis** using the Copernicus Climate Data Store API.

The ERA5 extraction script retrieves the atmospheric model-level fields and surface quantities required to initialize and force the ABL model.

### Model-level fields

Typical atmospheric variables include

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

These fields are retrieved on a subset of the 137 IFS model levels covering the lower atmosphere.

### Surface fields

Surface quantities may include

```text
z       surface geopotential
lsm     land-sea mask
sst     sea-surface temperature
```

together with quantities related to the atmospheric boundary layer and turbulent air-surface exchanges, such as surface stress, roughness length, boundary-layer height and turbulent heat and moisture fluxes.

The exact set of downloaded variables is controlled by the ERA5 JSON configuration file.

### Spatial and temporal selection

The configuration file also defines:

- starting and ending dates;
- temporal sampling;
- geographical domain;
- range of IFS model levels;
- horizontal resolution;
- model-level variables;
- surface variables;
- output directory.

This makes it possible to define an ERA5 extraction independently of the Python retrieval code.

---

## 3. IFS L137 hybrid vertical coordinate

ERA5 atmospheric fields are provided on the **137-level hybrid sigma-pressure vertical coordinate** of the ECMWF Integrated Forecasting System (IFS).

Pressure at an IFS half level is reconstructed according to

\[
p_{k+1/2}
=
A_{k+1/2}
+
B_{k+1/2}p_s,
\]

where

- \(p_s\) is surface pressure;
- \(A_{k+1/2}\) and \(B_{k+1/2}\) are the fixed IFS hybrid-coordinate coefficients.

The 137-level configuration therefore contains **138 half levels**.

The corresponding \(A\) and \(B\) coefficients are distributed with ABL-Prep in the

```text
data/
```

directory.

This avoids extracting the hybrid coefficients from an ERA5 GRIB file each time the preprocessing tools are used.

Surface pressure is reconstructed from ERA5 `lnsp` as

\[
p_s = \exp(\mathrm{lnsp}).
\]

The hybrid coefficients and surface pressure can subsequently be used to reconstruct the pressure and geometric height of the ERA5 model levels.

---

## 4. ERA5 output format

ERA5 data are preferably downloaded in **NetCDF format** to facilitate their manipulation with Python and `xarray`.

Typical output files contain separately:

```text
model-level atmospheric fields
surface pressure (lnsp)
surface fields and turbulent fluxes
```

NetCDF files can become large and are therefore intentionally excluded from the Git repository through `.gitignore`:

```text
*.nc
```

ERA5 datasets should consequently be downloaded locally by each user rather than stored in the repository.

---

## Installation

Clone the repository with

```bash
git clone https://github.com/lemarief/ABL-Prep.git
cd ABL-Prep
```

The preprocessing scripts require Python 3 and several commonly used scientific Python packages.

The main dependencies are expected to include

```text
numpy
xarray
netCDF4
cdsapi
```

They can for example be installed using

```bash
pip install numpy xarray netCDF4 cdsapi
```

---

## Copernicus CDS configuration

Downloading ERA5 data requires access to the **Copernicus Climate Data Store (CDS)**.

A CDS account and a valid `cdsapi` configuration are therefore required before running the ERA5 retrieval script.

See the Copernicus Climate Data Store documentation for instructions on installing and configuring the CDS API.

---

## Current preprocessing workflow

The current ABL-Prep workflow can be summarized as

```text
                    ┌─────────────────┐
                    │  ABL grid       │
                    │ configuration   │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Vertical grid   │
                    │   generation    │
                    └────────┬────────┘
                             │
                         ght / ghw
                         e3t / e3w
                             │
                             ▼
                        ABL grid


                       ERA5 / IFS
                             │
              ┌──────────────┴──────────────┐
              │                             │
              ▼                             ▼
      model-level fields              surface fields
       u, v, T, q, ...              SST, fluxes, ...
              │                             │
              └──────────────┬──────────────┘
                             │
                             ▼
                    raw ERA5 dataset
```

At this stage, ABL-Prep therefore provides the two ingredients required for ABL initialization:

1. the target ABL vertical grid;
2. the large-scale atmospheric state obtained from ERA5.

---

## Planned developments

The next preprocessing step will consist in remapping the ERA5 atmospheric state onto the ABL vertical grid.

The intended workflow is

```text
             ERA5 model levels
                    │
                    │  lnsp + A/B coefficients
                    ▼
          pressure reconstruction
                    │
                    ▼
       geometric height reconstruction
                    │
                    ▼
        thermodynamic diagnostics
           (theta, qv, ...)
                    │
                    ▼
          vertical interpolation
                    │
                    ▼
             ABL vertical grid
                    │
                    ▼
          ABL initial conditions
```

Particular attention will be given to the reconstruction of pressure and geometric height on the IFS model levels and to the physically consistent interpolation of thermodynamic variables.

Additional preprocessing tools may subsequently be introduced for:

- vertical interpolation of ERA5 fields;
- generation of ABL initial conditions;
- atmospheric boundary conditions;
- surface forcing;
- bulk air-sea flux diagnostics;
- consistency checks between ERA5 and ABL surface flux formulations.

---

## Development status

**ABL-Prep is currently under development.**

The present repository should therefore be considered a preprocessing framework that will progressively evolve as the ABL initialization and forcing workflow is implemented.

---

## Author

**Florian Lemarié**

---

## License

Please refer to the repository `LICENSE` file for licensing information, if applicable.
