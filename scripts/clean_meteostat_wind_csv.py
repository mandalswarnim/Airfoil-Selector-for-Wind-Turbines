#!/usr/bin/env python3
"""Clean Meteostat bulk hourly station data and create wind summaries."""

from __future__ import annotations

import csv
import gzip
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


SECTORS_16 = (
    "N",
    "NNE",
    "NE",
    "ENE",
    "E",
    "ESE",
    "SE",
    "SSE",
    "S",
    "SSW",
    "SW",
    "WSW",
    "W",
    "WNW",
    "NW",
    "NNW",
)

LONDON_TZ = ZoneInfo("Europe/London")


@dataclass(frozen=True)
class WindRecord:
    time_utc: str
    time_local: str
    wind_direction_deg: float
    wind_speed_km_h: float
    wind_gust_km_h: float
    wind_direction_source: str = ""
    wind_speed_source: str = ""
    wind_gust_source: str = ""

    @property
    def date_local(self) -> str:
        return self.time_local[:10]

    @property
    def month_local(self) -> str:
        return self.time_local[:7]


def parse_float(value: str) -> float:
    value = value.strip()
    return float(value) if value else math.nan


def direction_label(degrees: float | None) -> str:
    if degrees is None or math.isnan(degrees):
        return ""
    if degrees == 360:
        degrees = 0
    return SECTORS_16[int((degrees + 11.25) // 22.5) % 16]


def circular_mean_direction(records: list[WindRecord]) -> float | None:
    weighted_sin = 0.0
    weighted_cos = 0.0
    total_weight = 0.0
    for record in records:
        if math.isnan(record.wind_direction_deg) or math.isnan(record.wind_speed_km_h):
            continue
        degrees = 0 if record.wind_direction_deg == 360 else record.wind_direction_deg
        weight = max(record.wind_speed_km_h, 0.0)
        radians = math.radians(degrees)
        weighted_sin += math.sin(radians) * weight
        weighted_cos += math.cos(radians) * weight
        total_weight += weight

    if total_weight == 0:
        return None

    return (math.degrees(math.atan2(weighted_sin, weighted_cos)) + 360.0) % 360.0


def record_from_annual_row(row: dict[str, str], year: int) -> WindRecord | None:
    if int(row["year"]) != year:
        return None

    dt_utc = datetime(
        int(row["year"]),
        int(row["month"]),
        int(row["day"]),
        int(row["hour"]),
        tzinfo=timezone.utc,
    )
    dt_local = dt_utc.astimezone(LONDON_TZ)
    return WindRecord(
        time_utc=dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        time_local=dt_local.strftime("%Y-%m-%dT%H:%M:%S%z"),
        wind_direction_deg=parse_float(row["wdir"]),
        wind_speed_km_h=parse_float(row["wspd"]),
        wind_gust_km_h=parse_float(row["wpgt"]),
        wind_direction_source=row.get("wdir_source", ""),
        wind_speed_source=row.get("wspd_source", ""),
        wind_gust_source=row.get("wpgt_source", ""),
    )


def record_from_legacy_row(row: list[str], year: int) -> WindRecord | None:
    if len(row) < 10 or not row[0].startswith(f"{year}-"):
        return None

    dt_utc = datetime.strptime(f"{row[0]} {row[1]}", "%Y-%m-%d %H").replace(tzinfo=timezone.utc)
    dt_local = dt_utc.astimezone(LONDON_TZ)
    return WindRecord(
        time_utc=dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        time_local=dt_local.strftime("%Y-%m-%dT%H:%M:%S%z"),
        wind_direction_deg=parse_float(row[7]),
        wind_speed_km_h=parse_float(row[8]),
        wind_gust_km_h=parse_float(row[9]),
    )


def read_meteostat_records(path: Path, year: int) -> list[WindRecord]:
    records: list[WindRecord] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as file:
        first_line = file.readline()
        file.seek(0)

        if first_line.startswith("year,month,day,hour,"):
            reader = csv.DictReader(file)
            for row in reader:
                record = record_from_annual_row(row, year)
                if record is not None:
                    records.append(record)
        else:
            reader = csv.reader(file)
            for row in reader:
                record = record_from_legacy_row(row, year)
                if record is not None:
                    records.append(record)
    return records


def write_hourly(records: list[WindRecord], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "time_utc",
                "time_local",
                "wind_speed_km_h",
                "wind_speed_m_s",
                "wind_speed_mph",
                "wind_direction_deg",
                "wind_direction_cardinal",
                "wind_direction_source",
                "wind_speed_source",
                "wind_gust_km_h",
                "wind_gust_m_s",
                "wind_gust_mph",
                "wind_gust_source",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record.time_utc,
                    record.time_local,
                    f"{record.wind_speed_km_h:.1f}" if not math.isnan(record.wind_speed_km_h) else "",
                    f"{record.wind_speed_km_h / 3.6:.2f}" if not math.isnan(record.wind_speed_km_h) else "",
                    f"{record.wind_speed_km_h * 0.621371:.2f}" if not math.isnan(record.wind_speed_km_h) else "",
                    f"{record.wind_direction_deg:.0f}" if not math.isnan(record.wind_direction_deg) else "",
                    direction_label(record.wind_direction_deg),
                    record.wind_direction_source,
                    record.wind_speed_source,
                    f"{record.wind_gust_km_h:.1f}" if not math.isnan(record.wind_gust_km_h) else "",
                    f"{record.wind_gust_km_h / 3.6:.2f}" if not math.isnan(record.wind_gust_km_h) else "",
                    f"{record.wind_gust_km_h * 0.621371:.2f}" if not math.isnan(record.wind_gust_km_h) else "",
                    record.wind_gust_source,
                ]
            )


def write_group_summary(records: list[WindRecord], path: Path, key_name: str) -> None:
    grouped: dict[str, list[WindRecord]] = defaultdict(list)
    for record in records:
        key = record.date_local if key_name == "date_local" else record.month_local
        grouped[key].append(record)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                key_name,
                "record_count",
                "mean_wind_speed_km_h",
                "max_wind_speed_km_h",
                "mean_wind_speed_m_s",
                "max_wind_speed_m_s",
                "dominant_wind_direction_deg",
                "dominant_wind_direction_cardinal",
            ]
        )
        for key in sorted(grouped):
            group = grouped[key]
            speeds = [record.wind_speed_km_h for record in group if not math.isnan(record.wind_speed_km_h)]
            dominant = circular_mean_direction(group)
            writer.writerow(
                [
                    key,
                    len(group),
                    f"{sum(speeds) / len(speeds):.1f}" if speeds else "",
                    f"{max(speeds):.1f}" if speeds else "",
                    f"{(sum(speeds) / len(speeds)) / 3.6:.2f}" if speeds else "",
                    f"{max(speeds) / 3.6:.2f}" if speeds else "",
                    f"{dominant:.0f}" if dominant is not None else "",
                    direction_label(dominant),
                ]
            )


def write_wind_rose(records: list[WindRecord], path: Path) -> None:
    grouped: dict[str, list[WindRecord]] = defaultdict(list)
    for record in records:
        label = direction_label(record.wind_direction_deg)
        if label:
            grouped[label].append(record)

    total = sum(len(group) for group in grouped.values())
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["direction_cardinal", "record_count", "percent_of_year", "mean_speed_km_h", "mean_speed_m_s"])
        for sector in SECTORS_16:
            group = grouped.get(sector, [])
            speeds = [record.wind_speed_km_h for record in group if not math.isnan(record.wind_speed_km_h)]
            writer.writerow(
                [
                    sector,
                    len(group),
                    f"{(len(group) / total * 100.0):.2f}" if total else "0.00",
                    f"{sum(speeds) / len(speeds):.1f}" if speeds else "",
                    f"{(sum(speeds) / len(speeds)) / 3.6:.2f}" if speeds else "",
                ]
            )


def main() -> int:
    if len(sys.argv) != 7:
        print(
            "Usage: clean_meteostat_wind_csv.py RAW_CSV_OR_GZ YEAR HOURLY_CSV DAILY_CSV MONTHLY_CSV WIND_ROSE_CSV",
            file=sys.stderr,
        )
        return 2

    raw_path = Path(sys.argv[1])
    year = int(sys.argv[2])
    hourly_path, daily_path, monthly_path, wind_rose_path = map(Path, sys.argv[3:])

    records = read_meteostat_records(raw_path, year)
    write_hourly(records, hourly_path)
    write_group_summary(records, daily_path, "date_local")
    write_group_summary(records, monthly_path, "month_local")
    write_wind_rose(records, wind_rose_path)

    missing_speed = sum(1 for record in records if math.isnan(record.wind_speed_km_h))
    missing_direction = sum(1 for record in records if math.isnan(record.wind_direction_deg))
    print(f"Processed {len(records)} station records")
    print(f"Missing wind speed: {missing_speed}")
    print(f"Missing wind direction: {missing_direction}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
