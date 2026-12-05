# NASA GPM IMERG ingestion

The ingestion pipeline is separate from src/weather.
Satellite rainfall estimates are not merged with
Open-Meteo or WeatherAPI observations.

## Product

- Product: GPM_3IMERGHH
- Version: extracted from each granule filename (for example, V07B)
- Temporal resolution: 30 minutes
- Format: HDF5
- Expected datasets:
  - Grid/precipitation
  - Grid/lat
  - Grid/lon

## Output columns

- timestamp_utc
- latitude
- longitude
- precip_rate_mm_per_hr
- interval_precip_mm
- source
- product
- version
- source_file

Rainfall rate is in mm/hr.

Half-hour interval accumulation:

interval_precip_mm = precip_rate_mm_per_hr * 0.5

## Storage

Raw files: data/raw/imerg/

Processed files: data/processed/imerg/

Metadata is saved beside the processed CSV.

## Tests

python -m pytest tests/test_imerg_ingestion.py -v
