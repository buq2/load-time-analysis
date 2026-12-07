Example vibecoded tool for estimating load times for jump planes in skydiving.

Install `uv` using instructions from https://docs.astral.sh/uv/getting-started/installation/

Get flight data for `oh-cmt`

```
uv run download_flights.py 2020-04-01 2026-09-01 --registration oh-cmt --samples --output-dir ./oh-cmt-samples
```

Analyze flight data

```
uv run analyze_flight_data_simplified.py ./oh-cmt-samples
```