# Copyright Inria, 2026
# SPDX-License-Identifier: EUPL-1.2-or-later
#
#!/usr/bin/env python3
"""
Download the ERA5 fields required by the ABL preprocessing workflow.

The requests use the ``reanalysis-era5-complete`` dataset and MARS-style
keywords in order to access ERA5 model-level data. All requests are
returned as NetCDF on the regular latitude/longitude grid specified by
``grid_resolution``.

The scientific choices follow the original workflow:

* analysis fields u, v, t and q on selected ERA5 model levels;
* lnsp on model level 1;
* selected instantaneous surface analysis fields;
* forecast surface fields for radiation/precipitation, using forecast
  reference times 06 and 18 UTC and forecast steps 1--12 h.

Request construction is separated from request execution so that the
requests can be unit-tested without contacting the CDS.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

import cdsapi


LOGGER = logging.getLogger(__name__)

DATASET = "reanalysis-era5-complete"


def load_config(filename: str | Path) -> dict[str, Any]:
    """
    Load and validate the ERA5 extraction configuration.

    Parameters
    ----------
    filename : str or Path
        Path to the JSON configuration file.

    Returns
    -------
    dict
        Validated ERA5 configuration.
    """
    filename = Path(filename)

    with filename.open("r", encoding="utf-8") as file:
        config = json.load(file)

    validate_config(config)

    return config


def validate_config(config: dict[str, Any]) -> None:
    """
    Validate the ERA5 extraction configuration.

    Parameters
    ----------
    config : dict
        ERA5 extraction configuration.

    Raises
    ------
    ValueError
        If one or more configuration parameters are invalid.
    """

    required_keys = {
        "start_date",
        "end_date",
        "period_in_hours",
        "lat_min",
        "lat_max",
        "lon_min",
        "lon_max",
        "model_level_min",
        "model_level_max",
        "model_fields",
        "surface_fields",
        "flux_fields",
        "grid_resolution",
        "single_ncdf_file",
        "output_dir",
    }

    missing_keys = required_keys - config.keys()

    if missing_keys:
        missing = ", ".join(sorted(missing_keys))
        raise ValueError(
            f"Missing configuration keys: {missing}"
        )

    start_date = datetime.fromisoformat(config["start_date"])
    end_date = datetime.fromisoformat(config["end_date"])

    if end_date < start_date:
        raise ValueError(
            "end_date must be later than or equal to start_date."
        )

    period = config["period_in_hours"]

    if not isinstance(period, int) or period <= 0:
        raise ValueError(
            "period_in_hours must be a strictly positive integer."
        )

    if 24 % period != 0:
        raise ValueError(
            "period_in_hours must divide 24 exactly."
        )

    analysis_hours = list(range(0, 24, period))

    if start_date.hour != analysis_hours[0]:
        raise ValueError(
            f"start_date must be at {analysis_hours[0]:02d} UTC "
            "with the current request strategy."
        )

    if end_date.hour != analysis_hours[-1]:
        raise ValueError(
            f"end_date must be at {analysis_hours[-1]:02d} UTC "
            "with the current request strategy."
        )

    if start_date.minute != 0 or start_date.second != 0:
        raise ValueError(
            "start_date must be aligned on a full hour."
        )

    if end_date.minute != 0 or end_date.second != 0:
        raise ValueError(
            "end_date must be aligned on a full hour."
        )

    lat_min = float(config["lat_min"])
    lat_max = float(config["lat_max"])

    if not -90.0 <= lat_min < lat_max <= 90.0:
        raise ValueError(
            "Latitude bounds must satisfy "
            "-90 <= lat_min < lat_max <= 90."
        )

    lon_min = float(config["lon_min"])
    lon_max = float(config["lon_max"])

    if not -180.0 <= lon_min < lon_max <= 180.0:
        raise ValueError(
            "Longitude bounds must satisfy "
            "-180 <= lon_min < lon_max <= 180."
        )

    level_min = config["model_level_min"]
    level_max = config["model_level_max"]

    if not (
        isinstance(level_min, int)
        and isinstance(level_max, int)
        and 1 <= level_min <= level_max <= 137
    ):
        raise ValueError(
            "ERA5 model levels must satisfy "
            "1 <= model_level_min <= model_level_max <= 137."
        )

    resolution = float(config["grid_resolution"])

    if resolution <= 0.0:
        raise ValueError(
            "grid_resolution must be strictly positive."
        )

    for key in (
        "model_fields",
        "surface_fields",
        "flux_fields",
    ):
        fields = config[key]

        if not isinstance(fields, list) or not fields:
            raise ValueError(
                f"{key} must be a non-empty list."
            )

    if not isinstance(config["single_ncdf_file"], bool):
        raise ValueError(
            "single_ncdf_file must be a boolean."
        )


def build_analysis_period(
    start_date: datetime,
    end_date: datetime,
    period_in_hours: int,
) -> tuple[str, list[str]]:
    """
    Build the MARS date range and analysis times.

    Returns
    -------
    date_range : str
        Date range using MARS syntax.
    times : list of str
        Requested UTC analysis hours.
    """

    date_range = (
        f"{start_date:%Y-%m-%d}/to/"
        f"{end_date:%Y-%m-%d}"
    )

    times = [
        f"{hour:02d}"
        for hour in range(0, 24, period_in_hours)
    ]

    return date_range, times


def build_area(config: dict[str, Any]) -> str:
    """
    Build the ERA5 geographical extraction area.

    MARS expects:

        North / West / South / East
    """

    return (
        f"{config['lat_max']}/"
        f"{config['lon_min']}/"
        f"{config['lat_min']}/"
        f"{config['lon_max']}"
    )


def build_grid(config: dict[str, Any]) -> str:
    """
    Build the requested regular latitude/longitude grid.
    """

    resolution = float(config["grid_resolution"])

    return f"{resolution:g}/{resolution:g}"


def build_levelist(config: dict[str, Any]) -> str:
    """
    Build the MARS model-level specification.
    """

    return (
        f"{config['model_level_min']}/to/"
        f"{config['model_level_max']}"
    )


def join_params(params: list[str]) -> str:
    """
    Convert a list of MARS parameters to slash-separated syntax.
    """

    return "/".join(str(param) for param in params)


def build_model_level_request(
    config: dict[str, Any],
    date_range: str,
    times: list[str] | str,
) -> dict[str, Any]:
    """
    Build the ERA5 model-level analysis request.
    """

    return {
        "date": date_range,
        "levelist": build_levelist(config),
        "levtype": "ml",
        "param": join_params(config["model_fields"]),
        "stream": "oper",
        "time": times,
        "type": "an",
        "area": build_area(config),
        "grid": build_grid(config),
        "data_format": "netcdf",
    }


def build_lnsp_request(
    config: dict[str, Any],
    date_range: str,
    times: list[str] | str,
) -> dict[str, Any]:
    """
    Build the ERA5 lnsp analysis request.

    lnsp is archived as a two-dimensional field at model level 1.
    """

    return {
        "date": date_range,
        "levelist": "1",
        "levtype": "ml",
        "param": "lnsp",
        "stream": "oper",
        "time": times,
        "type": "an",
        "area": build_area(config),
        "grid": build_grid(config),
        "data_format": "netcdf",
    }


def build_surface_request(
    config: dict[str, Any],
    date_range: str,
    times: list[str] | str,
) -> dict[str, Any]:
    """
    Build the ERA5 instantaneous surface-analysis request.
    """

    return {
        "date": date_range,
        "levtype": "sfc",
        "param": join_params(config["surface_fields"]),
        "stream": "oper",
        "time": times,
        "type": "an",
        "area": build_area(config),
        "grid": build_grid(config),
        "data_format": "netcdf",
    }


def build_flux_request(
    config: dict[str, Any],
    start_date: datetime,
    end_date: datetime,
) -> dict[str, Any]:
    """
    Build the forecast request for surface flux/accumulated fields.

    The request follows the original workflow:

    * forecast dates start one day before the analysis period;
    * the final forecast date is the final analysis date;
    * forecast reference times are 06 and 18 UTC;
    * forecast steps range from 1 to 12 hours.
    """

    forecast_start_date = start_date - timedelta(days=1)

    date_range = (
        f"{forecast_start_date:%Y-%m-%d}/to/"
        f"{end_date:%Y-%m-%d}"
    )

    forecast_steps = [
        f"{step:02d}"
        for step in range(1, 13)
    ]

    return {
        "date": date_range,
        "levtype": "sfc",
        "param": join_params(config["flux_fields"]),
        "step": forecast_steps,
        "stream": "oper",
        "time": ["06", "18"],
        "type": "fc",
        "area": build_area(config),
        "grid": build_grid(config),
        "data_format": "netcdf",
    }


def analysis_file_tag(
    start_date: datetime,
    end_date: datetime,
    period_in_hours: int,
) -> str:
    """
    Build the filename tag used for analysis data.
    """

    return (
        f"from_{start_date:%Y-%m-%d}_"
        f"at_{start_date:%H}_UTC_"
        f"to_{end_date:%Y-%m-%d}_"
        f"at_{end_date:%H}_UTC_"
        f"every_{period_in_hours:02d}hr"
    )


def forecast_file_tag(
    start_date: datetime,
    end_date: datetime,
) -> str:
    """
    Build the filename tag used for forecast data.

    This reproduces the convention of the original script:
    from D-1 at 07 UTC through D+1 at 06 UTC.
    """

    first_valid_time = (
        start_date
        - timedelta(days=1)
        + timedelta(hours=7)
    )

    last_valid_time = (
        end_date
        + timedelta(hours=12)
    )

    return (
        f"from_{first_valid_time:%Y-%m-%d}_"
        f"at_{first_valid_time:%H}_UTC_"
        f"to_{last_valid_time:%Y-%m-%d}_"
        f"at_{last_valid_time:%H}_UTC_"
        "every_01hr"
    )


def retrieve(
    client: cdsapi.Client,
    request: dict[str, Any],
    target: str | Path,
) -> None:
    """
    Submit one ERA5 request and write the resulting NetCDF file.
    """

    target = Path(target)

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOGGER.info(
        "Downloading %s",
        target.name,
    )

    LOGGER.debug(
        "ERA5 request: %s",
        request,
    )

    client.retrieve(
        DATASET,
        request,
        str(target),
    )


def download_single_files(
    client: cdsapi.Client,
    config: dict[str, Any],
    start_date: datetime,
    end_date: datetime,
) -> None:
    """
    Download one NetCDF file for each ERA5 field group.
    """

    period = config["period_in_hours"]

    output_dir = Path(
        config["output_dir"]
    )

    date_range, times = build_analysis_period(
        start_date,
        end_date,
        period,
    )

    tag = analysis_file_tag(
        start_date,
        end_date,
        period,
    )

    # ---------------------------------------------------------
    # Model-level fields: u, v, t, q
    # ---------------------------------------------------------

    request = build_model_level_request(
        config,
        date_range,
        times,
    )

    retrieve(
        client,
        request,
        output_dir / f"model_levels_uvtq_{tag}.nc",
    )

    # ---------------------------------------------------------
    # Logarithm of surface pressure
    # ---------------------------------------------------------

    request = build_lnsp_request(
        config,
        date_range,
        times,
    )

    retrieve(
        client,
        request,
        output_dir / f"model_levels_lnsp_{tag}.nc",
    )

    # ---------------------------------------------------------
    # Instantaneous surface fields
    # ---------------------------------------------------------

    request = build_surface_request(
        config,
        date_range,
        times,
    )

    retrieve(
        client,
        request,
        output_dir / f"surface_levels_{tag}.nc",
    )

    # ---------------------------------------------------------
    # Forecast surface fluxes / accumulated quantities
    # ---------------------------------------------------------

    flux_tag = forecast_file_tag(
        start_date,
        end_date,
    )

    request = build_flux_request(
        config,
        start_date,
        end_date,
    )

    retrieve(
        client,
        request,
        output_dir / f"flux_{flux_tag}.nc",
    )


def iter_analysis_times(
    start_date: datetime,
    end_date: datetime,
    period_in_hours: int,
) -> Iterator[datetime]:
    """
    Iterate over all requested analysis times.

    Both endpoints are included.
    """

    current_date = start_date

    delta = timedelta(
        hours=period_in_hours
    )

    while current_date <= end_date:
        yield current_date
        current_date += delta


def download_per_analysis_time(
    client: cdsapi.Client,
    config: dict[str, Any],
    start_date: datetime,
    end_date: datetime,
) -> None:
    """
    Download separate NetCDF files for each analysis time.

    This preserves the behavior of the original
    ``single_ncdf_file=False`` branch:

    * model-level u/v/t/q;
    * lnsp;
    * instantaneous surface fields.

    Forecast surface fluxes are not downloaded in this mode.
    """

    output_dir = Path(
        config["output_dir"]
    )

    period = config["period_in_hours"]

    for date in iter_analysis_times(
        start_date,
        end_date,
        period,
    ):
        date_string = f"{date:%Y-%m-%d}"
        time_string = f"{date:%H}"
        file_tag = f"{date:%Y%m%d}.{date:%H}"

        # -----------------------------------------------------
        # Model-level fields
        # -----------------------------------------------------

        request = build_model_level_request(
            config,
            date_string,
            time_string,
        )

        retrieve(
            client,
            request,
            output_dir
            / f"model_levels_uvtq_{file_tag}.nc",
        )

        # -----------------------------------------------------
        # lnsp
        # -----------------------------------------------------

        request = build_lnsp_request(
            config,
            date_string,
            time_string,
        )

        retrieve(
            client,
            request,
            output_dir
            / f"model_levels_lnsp_{file_tag}.nc",
        )

        # -----------------------------------------------------
        # Instantaneous surface fields
        # -----------------------------------------------------

        request = build_surface_request(
            config,
            date_string,
            time_string,
        )

        retrieve(
            client,
            request,
            output_dir
            / f"surface_levels_{file_tag}.nc",
        )


def download_era5(
    config: dict[str, Any],
    client: cdsapi.Client | None = None,
) -> None:
    """
    Download all ERA5 inputs required by the ABL preprocessing.

    Parameters
    ----------
    config : dict
        Validated ERA5 configuration.
    client : cdsapi.Client, optional
        CDS API client. If omitted, a new client is created.
    """

    start_date = datetime.fromisoformat(
        config["start_date"]
    )

    end_date = datetime.fromisoformat(
        config["end_date"]
    )

    if client is None:
        client = cdsapi.Client()

    # ``single_ncdf_file`` means one NetCDF file per field group.
    if config["single_ncdf_file"]:
        download_single_files(
            client,
            config,
            start_date,
            end_date,
        )

    else:
        download_per_analysis_time(
            client,
            config,
            start_date,
            end_date,
        )


def main() -> None:
    """
    Command-line entry point.
    """

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default=Path(__file__).resolve().parents[1] / "config/era5.json")
    config_file = Path(parser.parse_args().config).resolve()

    config = load_config(
        config_file
    )

    config["output_dir"] = str((config_file.parent / config["output_dir"]).resolve())
    download_era5(config)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    main()
