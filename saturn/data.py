"""Read the raw data."""

import polars as pl


def load_data(path, timestamp, timezone="UTC", group_columns=()):
    """Read a CSV file and make the timestamp column timezone-aware.

    Timestamps without an offset are read as local times in `timezone`.
    When daylight saving ends, one hour of local times happens twice; the
    first occurrence is taken as summer time and the second as winter time.
    Timestamps that carry an offset are converted to `timezone`. Calendar
    features computed later therefore follow the local clock.
    """
    data = pl.read_csv(path, try_parse_dates=True)
    ts = pl.col(timestamp)
    if data.schema[timestamp] == pl.Date:  # daily data
        data = data.with_columns(ts.cast(pl.Datetime))
    if data.schema[timestamp].time_zone is not None:
        return data.with_columns(ts.dt.convert_time_zone(timezone))

    seen_before = ts.cum_count().over([timestamp, *group_columns]) > 1
    ambiguous = pl.when(seen_before).then(pl.lit("latest")).otherwise(pl.lit("earliest"))
    return data.with_columns(ts.dt.replace_time_zone(timezone, ambiguous=ambiguous))
