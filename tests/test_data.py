import datetime

from saturn.data import load_data


def test_repeated_hour_at_the_end_of_daylight_saving_is_resolved(tmp_path):
    # 27 Oct 2024 in Berlin: 02:00-02:45 happens twice (summer, then winter time).
    times = ["01:45", "02:00", "02:15", "02:30", "02:45"]
    times += ["02:00", "02:15", "02:30", "02:45", "03:00"]
    path = tmp_path / "dst.csv"
    path.write_text(
        "date,spread\n" + "".join(f"2024-10-27 {time}:00,1.0\n" for time in times)
    )

    data = load_data(path, "date", "Europe/Berlin")

    utc = data["date"].dt.convert_time_zone("UTC")
    assert utc[0] == datetime.datetime(2024, 10, 26, 23, 45, tzinfo=datetime.UTC)
    assert utc[-1] == datetime.datetime(2024, 10, 27, 2, 0, tzinfo=datetime.UTC)
    assert utc.diff().drop_nulls().unique().to_list() == [
        datetime.timedelta(minutes=15)
    ]


def test_default_timezone_is_utc(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("date,spread\n2024-01-01 00:00:00,1.0\n")

    data = load_data(path, "date")

    assert data["date"].dtype.time_zone == "UTC"
    assert data["date"][0].hour == 0


def test_daily_dates_become_timestamps(tmp_path):
    path = tmp_path / "daily.csv"
    path.write_text("day,sales\n2024-01-01,1.0\n2024-01-02,2.0\n")

    data = load_data(path, "day", "Europe/Berlin")

    assert data["day"].dtype.time_zone == "Europe/Berlin"
