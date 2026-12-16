# ABL-Prep

**ABL-Prep** is a collection of Python and Fortran preprocessing tools designed to prepare atmospheric forcing data for Atmospheric Boundary Layer (ABL) models from the ECMWF ERA5 reanalysis.

Two preparation modes are available:

| Mode | Purpose |
| --- | --- |
| `ABL1d` | Atmospheric profiles and large-scale horizontal pressure forcing, expressed either as a pressure gradient or as geostrophic winds. |
| `ABL3d` | Atmospheric profiles, thermodynamic fields, sea-surface temperature and turbulent momentum and scalar diffusivities. |

Both modes share the same vertical-grid generation, ERA5 reconstruction, vertical remapping and surface processing. The complete preparation workflow is controlled by a single JSON file and launched through `prepare_abl.py`.

## Quick start

Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/lemarief/ABL-Prep.git
cd ABL-Prep
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy xarray netCDF4 scipy numba cdsapi
```

Configure access to the [Copernicus Climate Data Store (CDS)](https://cds.climate.copernicus.eu/how-to-api), including the required credentials and dataset access conditions.

Edit `config/era5.json` to select the geographical domain, time period and ERA5 resolution, then download the data:

```bash
python era5/era5_netcdf.py config/era5.json
```

For **ABL3d only**, compile the Fortran libraries (requires GNU Fortran and Make on a Linux-compatible system):

```bash
make -C turb FC=gfortran
make -C turb check
```

Edit `config/abl_prep.json`, select `"mode": "ABL1d"` or `"mode": "ABL3d"`, and run:

```bash
python prepare_abl.py config/abl_prep.json
```

The driver generates the vertical grid automatically and writes daily forcing files to `final/` with the supplied configuration. ERA5 retrieval remains a separate operation so that downloaded data can be reused for multiple preparation runs.

## Repository structure

```text
ABL-Prep/
├── prepare_abl.py              # Main preparation driver
├── abl_config.py               # Shared configuration interface
├── finalize_abl.py             # Export mode-specific NetCDF products
├── config/
│   ├── era5.json               # ERA5 retrieval configuration
│   └── abl_prep.json           # ABL preparation configuration
├── data/                       # IFS L137 coefficients and downloaded data
├── era5/
│   └── era5_netcdf.py          # ERA5 retrieval
├── vgrid/
│   └── vgrid.py                # ABL vertical-grid generation
├── remap/
│   ├── era5_to_abl.py          # Common atmospheric preprocessing
│   └── diagnose_hpg_or_ugeos.py # Horizontal pressure forcing
├── turb/
│   ├── add_turbulence_to_abl_era5.py
│   ├── abl_tke.py              # Python interface to the TKE closure
│   ├── abltke_python_domain.F90
│   ├── sbcblk_ecmwf_nemo.F90   # ECMWF bulk algorithm
│   └── makefile
├── final/                      # Generated grid and forcing files
├── LICENSE
└── README.md
```

The supported user configurations are in `config/`. An older copy of `era5.json` may still be present under `era5/`; use `config/era5.json` for the workflow described here.

## Configuration

Paths in the centralized configurations are resolved relative to the directory containing the corresponding JSON file, not the current working directory.

### ERA5 retrieval: `config/era5.json`

The retrieval configuration specifies the start and end dates, sampling interval (`period_in_hours`), geographical bounds, model-level range, requested fields, horizontal grid resolution and output directory.

The supplied example uses model levels 98–137, six-hourly sampling and a regular 0.28125° grid. Select a model-level range that extends sufficiently above the requested ABL domain.

Both retrieval layouts are supported by the remapping pipeline:

- `single_ncdf_file: true`: grouped NetCDF files;
- `single_ncdf_file: false`: files separated by analysis time.

Atmospheric inputs include `u`, `v`, `t`, `q` and `lnsp` (logarithm of surface pressure). Surface inputs include geopotential `z`, land-sea mask `lsm`, sea-surface temperature `sst` and sea-ice cover. Additional surface and flux quantities can be retrieved for diagnostic purposes.

### ABL preparation: `config/abl_prep.json`

| Section | Contents |
| --- | --- |
| `mode` | `ABL1d` or `ABL3d` |
| `paths` | ERA5 configuration, hybrid coefficients, grid, output directory and shared libraries |
| `vertical_grid` | Number of levels, domain height and stretching |
| `vertical_remapping` | Scalar and wind remapping methods, humidity lower bound |
| `thermodynamics` | Thermodynamic formulation and diagnostic locations |
| `land_extrapolation` | Land-sea threshold and extrapolation options |
| `surface_pressure_filter` | Masked Gaussian filtering of surface pressure |
| `output` | Precision, compression, overwrite and intermediate-file options |
| `diagnostics` | Verbosity |
| `ABL1d` | Horizontal pressure forcing and Exner smoothing |
| `ABL3d` | Bulk algorithm, TKE closure, latitude chunk size and optional diagnostics |

The mode-specific section of the unselected mode is not used by the main driver. Physical constants are defined in the scientific kernels rather than exposed as a common user-editable configuration.

## Common scientific preprocessing

### ABL vertical grid

The grid uses a normalized coordinate $s\in[0,1]$ and the stretching function

$$
z(s)=h_c s+\frac{h_{\max}-h_c}{\sinh(\theta_s)}\sinh(\theta_s s).
$$

Here $h_{\max}$ is the domain height, $h_c$ controls the approximately uniform near-surface part of the grid, and $\theta_s$ controls stretching towards the domain top.

The supplied `vertical_grid` section is:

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

The optional `force_z1` setting constrains the first atmospheric level height. The grid file (`final/dom_cfg_abl.nc` by default) contains T- and W-level heights (`ght`, `ghw`) and vertical scale factors (`e3t`, `e3w`).

### ERA5 hybrid-coordinate reconstruction

ERA5 uses the IFS L137 hybrid sigma-pressure coordinate, with 137 full levels and 138 half levels. Surface pressure and half-level pressures are reconstructed as

$$
p_s=\exp(\mathrm{lnsp}),\qquad p_{k+1/2}=A_{k+1/2}+B_{k+1/2}p_s.
$$

The fixed hybrid coefficients are distributed in `data/era5_l137_hybrid_coefficients.npz`. Model-level and interface heights are reconstructed hydrostatically relative to the local surface, providing the finite-volume geometry for remapping.

### Vertical remapping and thermodynamics

- Dry potential temperature and specific humidity are remapped using conservative, monotone piecewise-linear finite-volume reconstruction. Source humidity is clipped to the configured lower bound (zero by default).
- Horizontal winds use shape-preserving PCHIP interpolation by default; linear interpolation is also available.
- Virtual potential temperature is computed for a dry-air and water-vapour mixture without phase change. Exner pressure and moist-air density are diagnosed on ABL T levels using hydrostatic reconstruction.

Numba accelerates the column-wise remapping; a Python fallback is available. The common preprocessing operates one ERA5 time record at a time.

### Surface processing and land extrapolation

The land-sea mask distinguishes marine points from land using `land_extrapolation.ocean_lsm_max` (0.5 in the supplied configuration). Atmospheric fields over land are extrapolated from nearest marine columns using a spherical KD-tree. Sea ice does not change this geographical mask: marine atmospheric profiles are retained over ice-covered ocean.

The optional surface-pressure filter applies masked Gaussian smoothing to logarithmic surface pressure before hybrid-coordinate reconstruction. Surface pressure can subsequently be extrapolated over land. Missing SST values are filled from nearest valid SST values, while existing finite SST values are preserved.

## ABL1d: large-scale horizontal pressure forcing

Set `mode` to `ABL1d` and select the forcing representation in the `ABL1d` section:

```json
{
  "horizontal_pressure_forcing": {
    "output_mode": "geostrophic_wind",
    "omega": 7.292115e-5,
    "min_abs_f": 2e-5,
    "smoothing": {
      "enabled": true,
      "length_scale_km": 50.0
    }
  }
}
```

The pressure gradient is diagnosed on the remapped ABL grid at fixed heights over the ocean. An optional masked Gaussian filter smooths Exner pressure before differentiation. Horizontal derivatives account for spherical geometry and use marine neighbours; missing coastal derivatives are filled from valid marine diagnostics before extrapolation over land.

With `output_mode: "pressure_gradient"`, the exported fields are

$$
(uhpg,vhpg)=c_p\theta_v\nabla_h\widetilde\pi,
$$

in m s⁻². The fields represent the **positive pressure-gradient term**; the corresponding pressure-gradient acceleration in the momentum equation has the opposite sign.

With `output_mode: "geostrophic_wind"`, the same variable names represent

$$
uhpg=-\frac{c_p\theta_v}{f}\partial_y\widetilde\pi,\qquad
vhpg=\frac{c_p\theta_v}{f}\partial_x\widetilde\pi,
$$

in m s⁻¹, where $f=2\Omega\sin\varphi$. The global NetCDF attribute `horizontal_pressure_forcing` and variable units distinguish the two representations.

**Equatorial limitation:** geostrophic winds are undefined at marine points where $|f|$ is below `min_abs_f`; these points remain NaN. Land extrapolation uses valid marine donors. Use the pressure-gradient representation when a finite forcing field is required across the equatorial region.

## ABL3d: turbulent diffusivities

Set `mode` to `ABL3d`. The turbulence stage calls two compiled Fortran libraries through Python interfaces:

- `libecmwf_bulk.so`: ECMWF bulk transfer coefficients, effective bulk wind and aerodynamic roughness length;
- `libabl_tke.so`: one-equation turbulent kinetic energy (TKE) closure, mixing lengths and turbulent diffusivities.

The bulk algorithm supplies the surface friction velocity through $u_*^2=C_D U_b|\mathbf U|$ and the roughness length $z_0$. The TKE closure is integrated in pseudo-time with the atmospheric profiles held fixed to approach a stationary solution. Its configuration includes the closure coefficients, mixing-length option, pseudo-time step, iteration limits and absolute and relative convergence tolerances (`atol`, `rtol`).

The Fortran TKE kernel supports OpenMP parallelization over horizontal columns. The `ABL3d.io.latitude_chunk` setting controls the number of latitude rows processed together. The supplied bulk configuration uses `sea_ice_treatment: "ignore"`; this does not remove ice-covered points from the atmospheric domain.

The final forcing contains `avm` and `avt`. Set `ABL3d.write_diagnostics` to `true` to export the additional turbulence quantities in a separate daily file.

## Output files

The main driver produces one NetCDF file per UTC day with the supplied settings:

```text
ABL1d_ERA5_yYYYYmMMdDD.nc
ABL3d_ERA5_yYYYYmMMdDD.nc
ABL3d_DIAG_ERA5_yYYYYmMMdDD.nc  # Optional, ABL3d only
```

| Variable | Description | ABL1d | ABL3d | Diagnostics |
| --- | --- | :---: | :---: | :---: |
| `uwnd` | Eastward wind | ✓ | ✓ | |
| `vwnd` | Northward wind | ✓ | ✓ | |
| `humi` | Specific humidity | ✓ | ✓ | |
| `tpot` | Dry potential temperature | ✓ | ✓ | |
| `patm` | Surface pressure (Pa) | ✓ | ✓ | |
| `uhpg`, `vhpg` | Horizontal pressure forcing or geostrophic wind | ✓ | | |
| `exnr` | Exner pressure | | ✓ | |
| `rhom` | Moist-air density | | ✓ | |
| `sst` | Sea-surface temperature | | ✓ | |
| `avm`, `avt` | Turbulent momentum and scalar diffusivities | | ✓ | |
| `tke` | Turbulent kinetic energy | | | ✓ |
| `z0` | Aerodynamic roughness length | | | ✓ |
| `ustar` | Friction velocity | | | ✓ |
| `bulk_wind` | Effective bulk wind speed | | | ✓ |
| `cd`, `ch`, `ce` | Bulk transfer coefficients | | | ✓ |
| `mxlm`, `mxld` | Turbulence mixing lengths | | | ✓ |

Each product also contains the coordinates `time`, `lat`, `lon` and `ght`. Atmospheric profiles use dimensions `(time, jpka, lat, lon)`, while surface fields use `(time, lat, lon)`. The vertical dimension has size `jpka + 1`, following the legacy ABL convention: index 0 is an auxiliary surface slot, and indices 1 through `jpka` are physical levels. Atmospheric T-level fields copy the first physical level into the auxiliary slot by default; turbulence quantities follow their own vertical staggering and boundary conditions.

With the supplied configuration, fields are stored in single precision with NetCDF compression and an unlimited time dimension. Finalization selects fields from the work files without additional numerical processing, renaming internal `sp` to `patm`. Land-sea mask and sea-ice concentration are internal fields, not part of the final forcing products.

### Intermediate files and overwrite policy

The driver isolates each run in a temporary directory under the configured output directory. Common preprocessing writes `ABL_ERA5_WORK_*.nc`, the selected postprocessing stage enriches these files, and `finalize_abl.py` exports the requested products.

- `output.overwrite: false` protects existing final products.
- `output.keep_intermediate_files: true` retains the enriched work files in a separate `abl-work-*` directory for inspection or debugging. Otherwise the temporary work files are removed.

The vertical grid is generated separately from the daily products.

## Running individual components

The scientific scripts can also be called independently using the centralized configuration. From the repository root:

```bash
python vgrid/vgrid.py config/abl_prep.json
python remap/era5_to_abl.py config/abl_prep.json
# Select the appropriate postprocessing stage:
python remap/diagnose_hpg_or_ugeos.py config/abl_prep.json
# or, after compiling the libraries:
python turb/add_turbulence_to_abl_era5.py config/abl_prep.json
```

In standalone operation, the remapping and postprocessing scripts use `ABL_ERA5_WORK_*.nc` in the configured output directory. Run only the postprocessing stage relevant to the intended product. To export a completed work file manually, for example:

```bash
python finalize_abl.py final/ABL_ERA5_WORK_y2011m09d02.nc \
    final/ABL1d_ERA5_y2011m09d02.nc --mode ABL1d
```

For ABL3d, use `--mode ABL3d` and optionally `--diagnostics PATH` to export turbulence diagnostics. Use `--overwrite` explicitly if replacement is intended.

## Development status

**ABL-Prep is currently under development.** The common ERA5 preprocessing, horizontal pressure-forcing diagnostic and bulk/TKE processing are implemented, together with the mode-specific preparation driver. Further validation, regression testing and detailed scientific documentation are ongoing.

Downloaded and generated NetCDF files, Python caches and compiled libraries should not be committed to the repository. The distributed IFS hybrid coefficients are required input data and should be retained.

## Author

**Florian Lemarié**

## License

Copyright Inria, 2026.

ABL-Prep is distributed under the **European Union Public Licence (EUPL), version 1.2 or later** (`EUPL-1.2-or-later`). See [`LICENSE`](LICENSE) for licensing information.
