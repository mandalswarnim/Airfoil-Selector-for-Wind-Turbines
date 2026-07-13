# London City Airport Wind Data

Provenance and structure of the wind datasets used by the airfoil selector.
For the software itself, see the top-level `README.md`.

This folder contains 2025 wind data for London City Airport / Royal Docks, London.

## Recommended Dataset

Use the Meteostat `EGLC0` observed/station dataset for analysis that needs data close to what WeatherSpark shows:

- `data/london_city_airport_EGLC0_wind_2025_hourly_observed.csv`
- `data/london_city_airport_EGLC0_wind_2025_daily_observed.csv`
- `data/london_city_airport_EGLC0_wind_2025_monthly_observed.csv`
- `data/london_city_airport_EGLC0_wind_2025_wind_rose_observed.csv`
- `data/london_city_airport_EGLC0_hourly_2025_meteostat_source.csv.gz`

Meteostat annual source URL:

```text
https://data.meteostat.net/hourly/2025/EGLC0.csv.gz
```

Meteostat station catalogue metadata checked:

- Station id: `EGLC0`
- ICAO identifier: `EGLC`
- Name: `London / Abbey Wood`
- Country/region: `GB` / `ENG`
- Location in catalogue: latitude `51.5`, longitude `0.1167`, elevation `5 m`
- Time zone: `Europe/London`
- Hourly inventory in catalogue: `1988-01-29` to `2026-03-10`

The 2025 observed/station extract has `8,760` hourly records. Wind speed is complete. Wind direction is missing for `14` hours.

Wind speed source counts in the 2025 file:

- `isd_lite`: `5,581`
- `metar`: `3,156`
- `metno_forecast`: `23`

Wind direction source counts in the 2025 file:

- `isd_lite`: `5,181`
- `metar`: `3,347`
- `metno_forecast`: `218`
- blank/missing: `14`

The July 1, 2025 cross-check matches WeatherSpark closely:

- WeatherSpark chart: measured peak wind speed around `11.5 mph`.
- Meteostat `EGLC0` extract: maximum `18.4 km/h`, equal to `11.43 mph`.
- Open-Meteo reanalysis extract: maximum `3.16 m/s`, equal to `7.1 mph`, so Open-Meteo is not the best match for observed airport data on that date.

## Reanalysis Dataset

Source API URL:

```text
https://archive-api.open-meteo.com/v1/archive?latitude=51.5053&longitude=0.0553&start_date=2025-01-01&end_date=2025-12-31&hourly=wind_speed_10m,wind_direction_10m,wind_gusts_10m&timezone=Europe%2FLondon&wind_speed_unit=ms&format=csv
```

Generated files:

- `data/london_city_airport_wind_2025_raw_openmeteo.csv` - raw Open-Meteo CSV export.
- `data/london_city_airport_wind_2025_hourly.csv` - cleaned hourly wind speed, direction, and gusts.
- `data/london_city_airport_wind_2025_daily.csv` - daily summary.
- `data/london_city_airport_wind_2025_monthly.csv` - monthly summary.
- `data/london_city_airport_wind_2025_wind_rose.csv` - annual count by 16 wind direction sectors.

To regenerate the processed files after downloading the raw CSV:

```bash
python3 scripts/clean_openmeteo_wind_csv.py \
  data/london_city_airport_wind_2025_raw_openmeteo.csv \
  data/london_city_airport_wind_2025_hourly.csv \
  data/london_city_airport_wind_2025_daily.csv \
  data/london_city_airport_wind_2025_monthly.csv \
  data/london_city_airport_wind_2025_wind_rose.csv
```

Notes:

- `time_local` is requested in the `Europe/London` time zone.
- Wind direction is in degrees and labelled as the direction the wind comes from.
- Wind speed and gusts are included in both m/s and km/h in the cleaned hourly file.
- Open-Meteo historical weather data is model/reanalysis-based rather than a direct paid WeatherSpark CSV export.
