#!/usr/bin/env python3
"""Download daily aircraft traces from ADS-B Exchange."""

import argparse
from datetime import UTC, date, datetime, timedelta
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

AIRCRAFT_DATABASE = "https://downloads.adsbexchange.com/downloads/basic-ac-db.json.gz"
HISTORICAL_API = "https://gateway.adsbexchange.com/api/aircraft/v2/traces-hist"
SAMPLE_ARCHIVE = "https://samples.adsbexchange.com/traces"
REQUEST_TIMEOUT = (10, 60)
HEX_CODE = re.compile(r"[a-fA-F0-9]{6}")


def parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a YYYY-MM-DD date, got {value!r}") from exc


def parse_hex_code(value: str) -> str:
    if not HEX_CODE.fullmatch(value):
        raise argparse.ArgumentTypeError("Expected a six-digit ICAO hex code")
    return value.lower()


def parse_registration(value: str) -> str:
    value = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]+(?:-[A-Z0-9]+)*", value):
        raise argparse.ArgumentTypeError("Expected an aircraft registration such as EW-544PA")
    return value


def codes_from_local_traces(registration: str) -> set[str]:
    codes = set()
    directory_name = registration.lower().replace("-", "")
    for directory in Path(__file__).resolve().parent.iterdir():
        if not directory.is_dir() or directory.name.lower().replace("-", "") != directory_name:
            continue
        for path in directory.glob("*.json"):
            try:
                trace = json.loads(path.read_bytes())
            except (OSError, ValueError):
                continue
            if isinstance(trace, dict) and str(trace.get("r", "")).upper() == registration:
                code = str(trace.get("icao", trace.get("hex", "")))
                if HEX_CODE.fullmatch(code):
                    codes.add(code.lower())
    return codes


def resolve_registration(session: requests.Session, registration: str) -> str:
    response = session.get(AIRCRAFT_DATABASE, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    matching_codes = set()
    with gzip.open(BytesIO(response.content), "rt", encoding="utf-8") as records:
        for line in records:
            if not line.strip():
                continue
            aircraft = json.loads(line)
            if (aircraft.get("reg") or "").upper() == registration:
                code = aircraft.get("icao") or ""
                if HEX_CODE.fullmatch(code):
                    matching_codes.add(code.lower())

    if not matching_codes:
        matching_codes = codes_from_local_traces(registration)
    if not matching_codes:
        raise ValueError(f"No ICAO hex found for {registration}. Supply it with --hex-code.")
    if len(matching_codes) > 1:
        codes = ", ".join(sorted(matching_codes))
        raise ValueError(f"{registration} matches {codes}. Choose one with --hex-code.")
    return matching_codes.pop()


def trace_url(day: date, hex_code: str, samples: bool) -> str:
    date_path = day.strftime("%Y/%m/%d")
    file_path = f"{hex_code[-2:]}/trace_full_{hex_code}.json"
    if samples:
        return f"{SAMPLE_ARCHIVE}/{date_path}/{file_path}"
    return f"{HISTORICAL_API}/{date_path}/traces/{file_path}"


def download_trace(
    session: requests.Session, url: str, hex_code: str, api_key: str | None
) -> tuple[bytes, int] | None:
    headers = {"X-Api-Key": api_key, "Accept-Encoding": "gzip"} if api_key else None
    response = session.get(
        url, headers=headers, allow_redirects=not api_key, timeout=REQUEST_TIMEOUT
    )
    if response.status_code == 404:
        return None
    if api_key and response.status_code in (401, 403):
        raise ValueError(
            f"ADS-B Exchange returned HTTP {response.status_code}. Check that "
            "ADSBEXCHANGE_API_KEY is valid and includes historical trace access."
        )
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError(f"Unexpected HTTP {response.status_code} from {url}")

    payload = response.content
    if payload.startswith(b"\x1f\x8b"):
        payload = gzip.decompress(payload)
    data = json.loads(payload)
    if (
        not isinstance(data, dict)
        or str(data.get("icao", data.get("hex", ""))).lower() != hex_code
        or not isinstance(data.get("timestamp"), (int, float))
        or not isinstance(data.get("trace"), list)
    ):
        raise ValueError(f"Invalid ADS-B Exchange trace from {url}")
    if not data["trace"]:
        return None
    if "icao" not in data:
        # Older archives use "hex". The batch analyzer looks for "icao".
        data["icao"] = hex_code
        payload = json.dumps(data, separators=(",", ":")).encode("utf-8")
    return payload, len(data["trace"])


def save_trace(destination: Path, payload: bytes) -> bool:
    with NamedTemporaryFile(dir=destination.parent) as temp:
        temp.write(payload)
        temp.flush()
        try:
            # Publish the complete file without replacing a trace from another run.
            os.link(temp.name, destination)
        except FileExistsError:
            if destination.is_file():
                return False
            raise
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start_date", type=parse_date, help="First UTC day (YYYY-MM-DD)")
    parser.add_argument("end_date", type=parse_date, help="Last UTC day (YYYY-MM-DD)")
    aircraft = parser.add_mutually_exclusive_group(required=True)
    aircraft.add_argument("--registration", type=parse_registration)
    aircraft.add_argument("--hex-code", type=parse_hex_code)
    parser.add_argument(
        "--output-dir", type=Path, help="Trace directory (defaults to registration or ICAO hex)"
    )
    parser.add_argument(
        "--samples",
        action="store_true",
        help="Use the public evaluation archive (first day of each month)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List dates without making requests or writing files"
    )
    # This legacy option was accepted by the old sequential downloader.
    parser.add_argument("--max-concurrent", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.start_date > args.end_date:
        parser.error("start_date must be on or before end_date")
    if args.end_date >= datetime.now(UTC).date():
        parser.error("daily historical traces are available for completed UTC days")

    aircraft_name = args.registration or args.hex_code
    output_dir = args.output_dir or Path(aircraft_name.lower())
    days = [
        args.start_date + timedelta(days=offset)
        for offset in range((args.end_date - args.start_date).days + 1)
    ]
    if args.samples:
        days = [day for day in days if day.day == 1]
        if not days:
            print("No sample dates in the range. Samples are available on the first of each month.")
            return 0
    if args.dry_run:
        for day in days:
            print(f"{day}: would fetch {aircraft_name} into {output_dir}")
        return 0

    api_key = None
    if not args.samples:
        api_key = os.environ.get("ADSBEXCHANGE_API_KEY", "").strip()
        if not api_key:
            parser.error("Set ADSBEXCHANGE_API_KEY for historical access or use --samples")

    retries = Retry(
        total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods={"GET"}, raise_on_status=False,
    )
    try:
        with requests.Session() as session:
            session.mount("https://", HTTPAdapter(max_retries=retries))
            hex_code = args.hex_code or resolve_registration(session, args.registration)
            print(f"Downloading {aircraft_name} ({hex_code}) into {output_dir}", flush=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            for day in days:
                destination = output_dir / f"{day}-{hex_code}.json"
                if destination.is_file():
                    print(f"{day}: already downloaded", flush=True)
                    continue
                try:
                    result = download_trace(
                        session, trace_url(day, hex_code, args.samples), hex_code, api_key
                    )
                except (requests.RequestException, OSError, ValueError, EOFError) as exc:
                    raise ValueError(f"{day}: {exc}") from exc
                if result is None:
                    print(f"{day}: no trace available", flush=True)
                    continue
                payload, point_count = result
                if save_trace(destination, payload):
                    print(f"{day}: saved {point_count} points to {destination}", flush=True)
                else:
                    print(f"{day}: already downloaded", flush=True)
    except (requests.RequestException, OSError, ValueError, EOFError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Download interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
