#!/usr/bin/env python3
"""Clean Open-Meteo wind CSV exports and create useful summaries."""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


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


@dataclass(frozen=True)
class WindRecord:
    time_local: str
    wind_speed_m_s: float
    wind_direction_deg: float
    wind_gust_m_s: float

    @property
    def date(self) -> str:
        return self.time_local[:10]

    @property
    def month(self) -> str:
        return self.time_local[:7]


def direction_label(degrees: float | None) -> str:
    if degrees is None or math.isnan(degrees):
        return ""
    return SECTORS_16[int((degrees + 11.25) // 22.5) % 16]


def circular_mean_direction(records: list[WindRecord]) -> float | None:
    weighted_sin = 0.0
    weighted_cos = 0.0
    total_weight = 0.0
    for record in records:
        if math.isnan(record.wind_direction_deg):
            continue
        weight = max(record.wind_speed_m_s, 0.0)
        radians = math.radians(record.wind_direction_deg)
        weighted_sin += math.sin(radians) * weight
        weighted_cos += math.cos(radians) * weight
        total_weight += weight

    if total_weight == 0:
        return None

    return (math.degrees(math.atan2(weighted_sin, weighted_cos)) + 360.0) % 360.0


def read_float(value: str) -> float:
    value = value.strip()
    return float(value) if value else math.nan


def read_openmeteo_csv(path: Path) -> list[WindRecord]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header_index = next(i for i, line in enumerate(lines) if line.startswith("time,"))

    reader = csv.DictReader(lines[header_index:])
    records: list[WindRecord] = []
    for row in reader:
        records.append(
            WindRecord(
                time_local=row["time"],
                wind_speed_m_s=read_float(row["wind_speed_10m (m/s)"]),
                wind_direction_deg=read_float(row["wind_direction_10m (°)"]),
                wind_gust_m_s=read_float(row["wind_gusts_10m (m/s)"]),
            )
        )
    return records


def write_hourly(records: list[WindRecord], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "time_local",
                "wind_speed_m_s",
                "wind_speed_km_h",
                "wind_direction_deg",
                "wind_direction_cardinal",
                "wind_gust_m_s",
                "wind_gust_km_h",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record.time_local,
                    f"{record.wind_speed_m_s:.2f}",
                    f"{record.wind_speed_m_s * 3.6:.2f}",
                    f"{record.wind_direction_deg:.0f}",
                    direction_label(record.wind_direction_deg),
                    f"{record.wind_gust_m_s:.2f}",
                    f"{record.wind_gust_m_s * 3.6:.2f}",
                ]
            )


def write_group_summary(records: list[WindRecord], path: Path, key_name: str) -> None:
    grouped: dict[str, list[WindRecord]] = defaultdict(list)
    for record in records:
        key = record.date if key_name == "date" else record.month
        grouped[key].append(record)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                key_name,
                "record_count",
                "mean_wind_speed_m_s",
                "max_wind_speed_m_s",
                "mean_wind_gust_m_s",
                "max_wind_gust_m_s",
                "dominant_wind_direction_deg",
                "dominant_wind_direction_cardinal",
            ]
        )

        for key in sorted(grouped):
            group = grouped[key]
            speeds = [record.wind_speed_m_s for record in group if not math.isnan(record.wind_speed_m_s)]
            gusts = [record.wind_gust_m_s for record in group if not math.isnan(record.wind_gust_m_s)]
            dominant = circular_mean_direction(group)
            writer.writerow(
                [
                    key,
                    len(group),
                    f"{sum(speeds) / len(speeds):.2f}" if speeds else "",
                    f"{max(speeds):.2f}" if speeds else "",
                    f"{sum(gusts) / len(gusts):.2f}" if gusts else "",
                    f"{max(gusts):.2f}" if gusts else "",
                    f"{dominant:.0f}" if dominant is not None else "",
                    direction_label(dominant),
                ]
            )


def write_wind_rose(records: list[WindRecord], path: Path) -> None:
    grouped: dict[str, list[WindRecord]] = defaultdict(list)
    for record in records:
        grouped[direction_label(record.wind_direction_deg)].append(record)

    total = len(records)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["direction_cardinal", "record_count", "percent_of_year", "mean_speed_m_s", "max_gust_m_s"])
        for sector in SECTORS_16:
            group = grouped.get(sector, [])
            speeds = [record.wind_speed_m_s for record in group if not math.isnan(record.wind_speed_m_s)]
            gusts = [record.wind_gust_m_s for record in group if not math.isnan(record.wind_gust_m_s)]
            writer.writerow(
                [
                    sector,
                    len(group),
                    f"{(len(group) / total * 100.0):.2f}" if total else "0.00",
                    f"{sum(speeds) / len(speeds):.2f}" if speeds else "",
                    f"{max(gusts):.2f}" if gusts else "",
                ]
            )


def main() -> int:
    if len(sys.argv) != 6:
        print(
            "Usage: clean_openmeteo_wind_csv.py RAW_CSV HOURLY_CSV DAILY_CSV MONTHLY_CSV WIND_ROSE_CSV",
            file=sys.stderr,
        )
        return 2

    raw_path, hourly_path, daily_path, monthly_path, wind_rose_path = map(Path, sys.argv[1:])
    records = read_openmeteo_csv(raw_path)

    write_hourly(records, hourly_path)
    write_group_summary(records, daily_path, "date")
    write_group_summary(records, monthly_path, "month")
    write_wind_rose(records, wind_rose_path)

    print(f"Processed {len(records)} hourly records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
