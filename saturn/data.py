"""Read the raw data."""

import polars as pl
from pathlib import Path


def read_data(path):
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        data = pl.read_parquet(path, try_parse_hive_dates=True)
        return data
    if suffix == ".csv":
        data = pl.read_csv(path, try_parse_dates=True)
        return data
    raise ValueError(f"Unsupported file format: {suffix}")


def load_data(path, timestamp, timezone="UTC", group_columns=()):
    """Read a CSV/parquet file and make the timestamp column timezone-aware.

    Timestamps without an offset are read as local times in `timezone`.
    When daylight saving ends, one hour of local times happens twice; the
    first occurrence is taken as summer time and the second as winter time.
    Timestamps that carry an offset are converted to `timezone`. Calendar
    features computed later therefore follow the local clock.
    """
    data = read_data(path)

    ts = pl.col(timestamp)
    if data.schema[timestamp] == pl.Date:  # daily data
        data = data.with_columns(ts.cast(pl.Datetime))
    if data.schema[timestamp].time_zone is not None:
        return data.with_columns(ts.dt.convert_time_zone(timezone))

    seen_before = ts.cum_count().over([timestamp, *group_columns]) > 1
    ambiguous = (
        pl.when(seen_before).then(pl.lit("latest")).otherwise(pl.lit("earliest"))
    )
    return data.with_columns(ts.dt.replace_time_zone(timezone, ambiguous=ambiguous))
