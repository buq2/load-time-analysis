#!/usr/bin/env python3
"""
Simplified Flight Data Analysis
Estimates airborne load times from aircraft traces and reports altitude coverage.
"""

import json
import pandas as pd
import numpy as np
import argparse
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Optional
import matplotlib.pyplot as plt

# =============================================================================
# ANALYSIS CONSTANTS
# =============================================================================

# Flight Detection Parameters
MIN_FLIGHT_DURATION = 5 * 60  # Minimum flight duration in seconds (5 minutes)
MIN_DATA_POINTS = 30  # Minimum data points for valid flight
MAX_TIME_GAP = 3 * 60  # Maximum gap between points for continuity (3 minutes)

# Climb/Descent Thresholds (m/s)
CLIMB_THRESHOLD = 1.0  # Minimum rate to classify as climbing (m/s)
DESCENT_THRESHOLD = -1.0  # Maximum rate to classify as descending (m/s)

# Rate Filtering Limits (m/s)
MAX_REASONABLE_RATE = 30.0  # Maximum reasonable climb/descent rate
MIN_REASONABLE_RATE = -30.0  # Minimum reasonable climb/descent rate

# Conversion Constants
FEET_TO_METERS = 0.3048

# Allow for the climb above the target before the aircraft starts descending.
# A flight to a substantially higher altitude is a different load.
MAX_ALTITUDE_ABOVE_TARGET = 250  # meters

# Altitude Buckets for Climb Rate Analysis (meters MSL)
ALTITUDE_BUCKETS = [
    (0, 500),
    (500, 1000),
    (1000, 1500),
    (1500, 2000),
    (2000, 2500),
    (2500, 3000),
    (3000, 3500),
    (3500, 4000),
    (4000, 4500),
    (4500, 5000),
    (5000, 6000),
    (6000, 7000),
]


class FlightAnalyzer:
    def __init__(
        self,
        data_dir: str = "oh-arr",
        target_altitudes: list = None,
        suffix: str = "_summary",
        enable_plotting: bool = False,
        ground_elevation: float = 0,
    ):
        self.data_dir = Path(data_dir)
        self.target_altitudes = target_altitudes or [4000]
        self.suffix = suffix
        self.enable_plotting = enable_plotting
        self.ground_elevation = ground_elevation
        if not np.isfinite(ground_elevation) or any(
            target <= ground_elevation for target in self.target_altitudes
        ):
            raise ValueError("Ground elevation must be finite and below every target altitude.")
        levels = set(self.target_altitudes) | {ground_elevation}
        levels.update(
            boundary
            for bucket in ALTITUDE_BUCKETS
            for boundary in bucket
            if boundary > ground_elevation
        )
        self.altitude_levels = sorted(levels)
        self.altitude_bands = list(zip(self.altitude_levels, self.altitude_levels[1:]))
        self.flights = []
        self.results = []
        self.plot_counter = 1

    def load_data(self) -> None:
        """Load all JSON flight trace files"""
        json_files = list(self.data_dir.glob("*.json"))
        print(f"Found {len(json_files)} JSON files in {self.data_dir}")

        for file_path in json_files:
            try:
                with open(file_path, "r") as f:
                    data = json.load(f)
                    self.flights.append(
                        {
                            "file": file_path.name,
                            "aircraft": data.get("r", "Unknown"),
                            "type": data.get("t", "Unknown"),
                            "description": data.get("desc", "Unknown"),
                            "trace": data.get("trace", []),
                        }
                    )
            except Exception as e:
                print(f"Error loading {file_path}: {e}")

    def parse_trace_data(self, trace: List) -> pd.DataFrame:
        """
        Parse trace data into DataFrame
        Trace format: [timestamp, lat, lon, altitude, speed, heading, ?, baro_rate, ...]
        """
        if not trace:
            return pd.DataFrame()

        df_data = []
        for point in trace:
            if len(point) >= 4 and point[3] is not None:
                try:
                    altitude_feet = float(point[3])
                    altitude_msl = altitude_feet * FEET_TO_METERS
                except (ValueError, TypeError):
                    continue  # Skip points with invalid altitude data

                df_data.append(
                    {
                        "timestamp": point[0],
                        "latitude": point[1],
                        "longitude": point[2],
                        "altitude_msl": altitude_msl,
                        "speed": point[4] if len(point) > 4 else None,
                        "baro_rate": point[7] if len(point) > 7 else None,
                    }
                )

        df = pd.DataFrame(df_data)

        # Only drop NAs if we have data and the column exists
        if not df.empty and "altitude_msl" in df.columns:
            df = df.dropna(subset=["altitude_msl"])
            df = df.sort_values("timestamp").reset_index(drop=True)

        if len(df) > 1:
            # Calculate time differences and climb rates
            df["time_diff"] = df["timestamp"].diff()
            df["altitude_diff"] = df["altitude_msl"].diff()
            df["climb_rate"] = df["altitude_diff"] / df["time_diff"]

            # Filter unreasonable climb rates
            df.loc[df["climb_rate"] > MAX_REASONABLE_RATE, "climb_rate"] = np.nan
            df.loc[df["climb_rate"] < MIN_REASONABLE_RATE, "climb_rate"] = np.nan

        return df

    def _split_trace(self, df: pd.DataFrame, ground_times: np.ndarray | tuple) -> list:
        if df.empty:
            return []
        timestamps = df["timestamp"].to_numpy()
        ground_counts = np.searchsorted(ground_times, timestamps, side="right")
        breaks = np.flatnonzero(
            (np.diff(timestamps) > MAX_TIME_GAP) | (np.diff(ground_counts) > 0)
        ) + 1
        bounds = [0, *breaks, len(df)]
        return [
            df.iloc[start:end].reset_index(drop=True)
            for start, end in zip(bounds, bounds[1:])
        ]

    def detect_flights(
        self, df: pd.DataFrame, ground_times: np.ndarray | tuple = ()
    ) -> List[pd.DataFrame]:
        """Find flight segments using ground observations and gaps in coverage."""
        flights = []
        for segment in self._split_trace(df, ground_times):
            if len(segment) < MIN_DATA_POINTS:
                continue
            duration = segment["timestamp"].iloc[-1] - segment["timestamp"].iloc[0]
            if duration < MIN_FLIGHT_DURATION:
                continue
            altitude = segment["altitude_msl"]
            if altitude.max() - altitude.min() < 500:
                continue
            # The first rate spans the preceding break and belongs to neither leg.
            rates = segment["climb_rate"].iloc[1:]
            if (rates > CLIMB_THRESHOLD).sum() > 10 or (
                rates < DESCENT_THRESHOLD
            ).sum() > 10:
                flights.append(segment)
        return flights

    def _crossing_times(
        self, timestamps: np.ndarray, altitudes: np.ndarray, direction: int
    ) -> dict:
        """Interpolate the first crossing of each level in the phase's direction."""
        heights = altitudes * direction
        reached = np.maximum.accumulate(heights)
        crossings = {}
        for level in self.altitude_levels:
            height = level * direction
            if height < heights[0] or height > reached[-1]:
                continue
            index = np.searchsorted(reached, height)
            if index == 0:
                crossings[level] = timestamps[0]
                continue
            fraction = (height - heights[index - 1]) / (
                heights[index] - heights[index - 1]
            )
            crossings[level] = timestamps[index - 1] + fraction * (
                timestamps[index] - timestamps[index - 1]
            )
        return crossings

    def _elapsed_band_rates(self, crossings: dict, direction: int) -> dict:
        rates = {}
        for low, high in self.altitude_bands:
            if low not in crossings or high not in crossings:
                continue
            seconds = (crossings[high] - crossings[low]) * direction
            if seconds > 0:
                rates[low, high] = (high - low) / seconds
        return rates

    def analyze_flight(self, df: pd.DataFrame) -> Dict:
        """Get elapsed climb, descent and altitude coverage for one tracked segment."""
        if len(df) < 2:
            return {}

        timestamps = df["timestamp"].to_numpy()
        altitudes = df["altitude_msl"].to_numpy()
        first_peak = int(np.argmax(altitudes))
        last_peak = len(altitudes) - 1 - int(np.argmax(altitudes[::-1]))
        climb_seconds = timestamps[first_peak] - timestamps[0]
        descent_seconds = timestamps[-1] - timestamps[last_peak]
        climb_crossings = self._crossing_times(
            timestamps[:first_peak + 1], altitudes[:first_peak + 1], direction=1
        )
        descent_crossings = self._crossing_times(
            timestamps[last_peak:], altitudes[last_peak:], direction=-1
        )

        return {
            "min_altitude": altitudes.min(),
            "max_altitude": altitudes[first_peak],
            "avg_climb_rate": (
                (altitudes[first_peak] - altitudes[0]) / climb_seconds
                if climb_seconds > 0 else 0
            ),
            "avg_descent_rate": (
                (altitudes[-1] - altitudes[last_peak]) / descent_seconds
                if descent_seconds > 0 else 0
            ),
            "climb_time": climb_seconds / 60,
            "descent_time": descent_seconds / 60,
            "total_flight_time": (timestamps[-1] - timestamps[0]) / 60,
            "data_points": len(df),
            "start_time": timestamps[0],
            "end_time": timestamps[-1],
            "start_altitude": altitudes[0],
            "end_altitude": altitudes[-1],
            "climb_crossings": climb_crossings,
            "descent_crossings": descent_crossings,
            "altitude_buckets": self._elapsed_band_rates(climb_crossings, direction=1),
            "descent_buckets": self._elapsed_band_rates(descent_crossings, direction=-1),
        }

    def _median_band_rates(self, flights: list, key: str) -> dict:
        samples = defaultdict(list)
        for flight in flights:
            for band, rate in flight[key].items():
                samples[band].append(rate)
        return {band: float(np.median(rates)) for band, rates in samples.items()}

    def _estimate_unrecorded_seconds(self, altitude: float, rates: dict) -> float:
        if altitude <= self.ground_elevation:
            return 0
        if not rates:
            return float("inf")

        seconds = 0.0
        for low, high in self.altitude_bands:
            if low >= altitude:
                break
            band = (low, high)
            if band not in rates:
                center = (low + high) / 2
                band = min(
                    rates,
                    key=lambda source: (abs(sum(source) / 2 - center), source),
                )
            seconds += (min(high, altitude) - low) / rates[band]
        return seconds

    def estimate_load_time(self, flights: list, target: int) -> Optional[dict]:
        """Estimate wheels-off to wheels-on time using flights that crossed the target."""
        crossing_flights = [
            flight for flight in flights
            if flight["start_altitude"] < target
            and flight["end_altitude"] < target
            and target in flight["climb_crossings"]
            and target in flight["descent_crossings"]
        ]
        near_target = [
            flight for flight in crossing_flights
            if flight["max_altitude"] <= target + MAX_ALTITUDE_ABOVE_TARGET
        ]
        # Higher flights can show the climb and descent, but have a different top phase.
        matching = near_target or crossing_flights
        climb_rates = {
            band: rate
            for band, rate in self._median_band_rates(matching, "altitude_buckets").items()
            if band[1] <= target
        }
        descent_rates = {
            band: rate
            for band, rate in self._median_band_rates(matching, "descent_buckets").items()
            if band[1] <= target
        }
        estimates = []
        ground_bounds = []
        climb_extrapolated = descent_extrapolated = 0
        for flight in matching:
            start = flight["start_time"]
            end = flight["end_time"]
            ground_before = flight["ground_before"]
            ground_after = flight["ground_after"]
            climb_extension = (
                (start - ground_before) / 2 if ground_before is not None
                else self._estimate_unrecorded_seconds(flight["start_altitude"], climb_rates)
            )
            descent_extension = (
                (ground_after - end) / 2 if ground_after is not None
                else self._estimate_unrecorded_seconds(flight["end_altitude"], descent_rates)
            )
            if not np.isfinite(climb_extension + descent_extension):
                continue

            up = flight["climb_crossings"][target]
            down = flight["descent_crossings"][target]
            climb = (up - start + climb_extension) / 60
            above = (down - up) / 60 if near_target else 0
            descent = (end - down + descent_extension) / 60
            estimates.append((climb, above, descent, climb + above + descent))
            climb_extrapolated += ground_before is None
            descent_extrapolated += ground_after is None
            if near_target and ground_before is not None and ground_after is not None:
                ground_bounds.append(((end - start) / 60, (ground_after - ground_before) / 60))

        if not estimates:
            return None

        climb, above, descent, total = np.median(estimates, axis=0)
        return {
            "climb_time": climb,
            "above_target_time": above if near_target else None,
            "descent_time": descent,
            "total_time": total,
            "flight_count": len(estimates),
            "climb_extrapolated": climb_extrapolated,
            "descent_extrapolated": descent_extrapolated,
            "ground_observed": len(ground_bounds),
            "ground_bounds": np.median(ground_bounds, axis=0) if ground_bounds else None,
        }

    def plot_dataframe(self, df: pd.DataFrame, title_prefix: str = "Flight") -> None:
        """Plot all available columns of a dataframe for debugging"""
        if not self.enable_plotting or df.empty:
            return

        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(
            f"{title_prefix} {self.plot_counter:03d}", fontsize=16, fontweight="bold"
        )

        # Plot 1: Altitude over time
        if "timestamp" in df.columns and "altitude_msl" in df.columns:
            time_relative = (df["timestamp"] - df["timestamp"].min()) / 60  # minutes
            axes[0, 0].plot(time_relative, df["altitude_msl"], "b-", alpha=0.8)
            axes[0, 0].set_title("Altitude MSL vs Time")
            axes[0, 0].set_xlabel("Time (minutes)")
            axes[0, 0].set_ylabel("Altitude MSL (m)")
            axes[0, 0].grid(True, alpha=0.3)

        # Plot 2: Climb rate over time
        if "timestamp" in df.columns and "climb_rate" in df.columns:
            time_relative = (df["timestamp"] - df["timestamp"].min()) / 60  # minutes
            axes[0, 1].plot(time_relative, df["climb_rate"], "r-", alpha=0.8)
            axes[0, 1].set_title("Climb Rate vs Time")
            axes[0, 1].set_xlabel("Time (minutes)")
            axes[0, 1].set_ylabel("Climb Rate (m/s)")
            axes[0, 1].axhline(y=0, color="k", linestyle="--", alpha=0.5)
            axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Altitude vs climb rate scatter
        if "altitude_msl" in df.columns and "climb_rate" in df.columns:
            axes[1, 0].scatter(df["altitude_msl"], df["climb_rate"], alpha=0.6, s=20)
            axes[1, 0].set_title("Climb Rate vs Altitude")
            axes[1, 0].set_xlabel("Altitude MSL (m)")
            axes[1, 0].set_ylabel("Climb Rate (m/s)")
            axes[1, 0].axhline(y=0, color="k", linestyle="--", alpha=0.5)
            axes[1, 0].grid(True, alpha=0.3)

        # Plot 4: Speed over time (if available)
        if (
            "timestamp" in df.columns
            and "speed" in df.columns
            and not df["speed"].isna().all()
        ):
            time_relative = (df["timestamp"] - df["timestamp"].min()) / 60  # minutes
            axes[1, 1].plot(time_relative, df["speed"], "g-", alpha=0.8)
            axes[1, 1].set_title("Speed vs Time")
            axes[1, 1].set_xlabel("Time (minutes)")
            axes[1, 1].set_ylabel("Speed")
            axes[1, 1].grid(True, alpha=0.3)
        else:
            # Alternative: Time differences histogram
            if "time_diff" in df.columns:
                axes[1, 1].hist(
                    df["time_diff"].dropna(), bins=20, alpha=0.7, edgecolor="black"
                )
                axes[1, 1].set_title("Time Differences Distribution")
                axes[1, 1].set_xlabel("Time Diff (seconds)")
                axes[1, 1].set_ylabel("Frequency")
                axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        # Save plot with custom filename
        filename = f"debug_plot_{self.plot_counter:03d}{self.suffix}.png"
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close()  # Close to free memory

        print(f"  Debug plot saved: {filename}")
        self.plot_counter += 1

    def analyze_all_flights(self) -> None:
        """Analyze all loaded flights"""
        if not self.flights:
            print("No flight data loaded")
            return

        results = []
        flight_counter = 1

        for flight_file in self.flights:
            trace = flight_file["trace"]
            df = self.parse_trace_data(trace)
            if df.empty:
                continue

            ground_times = np.sort(
                [point[0] for point in trace if len(point) >= 4 and point[3] == "ground"]
            )
            individual_flights = self.detect_flights(df, ground_times)
            if not individual_flights:
                # Keep short traces, without joining disconnected airborne segments.
                segments = self._split_trace(df, ground_times)
                if len(segments) == 1:
                    individual_flights = segments

            for flight_df in individual_flights:
                # Debug plotting for each flight
                self.plot_dataframe(flight_df, f"Flight_{flight_file['file']}")
                analysis = self.analyze_flight(flight_df)
                if not analysis:
                    continue

                analysis["file"] = flight_file["file"]
                analysis["flight_id"] = f"F{flight_counter}"
                analysis["aircraft"] = flight_file["aircraft"]
                analysis["type"] = flight_file["type"]

                start = analysis["start_time"]
                end = analysis["end_time"]
                before = np.searchsorted(ground_times, start, side="right") - 1
                after = np.searchsorted(ground_times, end)
                analysis["ground_before"] = (
                    ground_times[before]
                    if before >= 0 and start - ground_times[before] <= MAX_TIME_GAP
                    else None
                )
                analysis["ground_after"] = (
                    ground_times[after]
                    if after < len(ground_times) and ground_times[after] - end <= MAX_TIME_GAP
                    else None
                )

                results.append(analysis)
                flight_counter += 1

        self.results = results
        print(f"Analyzed {len(results)} flights")

        # Calculate aggregate statistics
        self._calculate_aggregate_stats()

        if self.results:
            print("\n" + "\n".join(self._load_time_lines()))

    def _calculate_aggregate_stats(self) -> None:
        """Calculate aggregate statistics from all flights and store to self"""
        if not self.results:
            return

        # Aggregate basic statistics
        self.climb_rates = [
            r["avg_climb_rate"] for r in self.results if r["avg_climb_rate"] > 0
        ]
        self.descent_rates = [
            abs(r["avg_descent_rate"])
            for r in self.results
            if r["avg_descent_rate"] < 0
        ]
        self.flight_times = [r["total_flight_time"] for r in self.results]
        self.max_altitudes = [r["max_altitude"] for r in self.results]

        self.med_bucket_rates = self._median_band_rates(self.results, "altitude_buckets")
        self.med_descent_bucket_rates = self._median_band_rates(self.results, "descent_buckets")
        self.load_times = {
            altitude: self.estimate_load_time(self.results, altitude)
            for altitude in self.target_altitudes
        }
        first = self.load_times[self.target_altitudes[0]] or {}
        self.climb_time = first.get("climb_time", float("inf"))
        self.descent_time = first.get("descent_time", float("inf"))
        self.total_time = first.get("total_time", float("inf"))

    def _load_time_lines(self):
        yield "ESTIMATED LOAD TIMES:"
        for target in self.target_altitudes:
            yield f"To {target}m MSL:"
            times = self.load_times[target]
            if times is None:
                yield (
                    "  Insufficient climb and descent coverage "
                    f"(highest recorded altitude: {max(self.max_altitudes):.0f} m MSL)."
                )
                continue

            yield f"  Climb time: {times['climb_time']:.1f} minutes"
            yield f"  Descent time: {times['descent_time']:.1f} minutes"
            yield f"  Total load time: {times['total_time']:.1f} minutes"
            above = times["above_target_time"]
            if above is None:
                yield "  Time above target: unavailable. Estimate assumes descent starts at target."
                cohort = f"{times['flight_count']} flights to higher altitudes"
            else:
                yield f"  Time above target: {above:.1f} minutes"
                cohort = (
                    f"{times['flight_count']} flights peaking within "
                    f"{MAX_ALTITUDE_ABOVE_TARGET} m above target"
                )
            yield (
                f"  Medians from {cohort}. "
                "The total is the median of individual flight totals."
            )
            if times["climb_extrapolated"] or times["descent_extrapolated"]:
                yield (
                    f"  Runway portions extrapolated to {self.ground_elevation:g} m MSL "
                    f"(climb: {times['climb_extrapolated']} flights, "
                    f"descent: {times['descent_extrapolated']} flights)."
                )
            if times["ground_observed"]:
                lower, upper = times["ground_bounds"]
                yield (
                    f"  Both ground transitions bracketed in {times['ground_observed']} flights "
                    f"(median airborne bounds: {lower:.1f}–{upper:.1f} minutes)."
                )

    def write_summary(self, filename: str = None) -> None:
        """Write analysis summary to text file"""
        if not self.results:
            print("No analysis results available")
            return

        # Get aircraft info
        aircraft_reg = (
            self.flights[0].get("aircraft", "Unknown") if self.flights else "Unknown"
        )
        aircraft_type = (
            self.flights[0].get("type", "Unknown") if self.flights else "Unknown"
        )

        if filename is None:
            filename = f"{aircraft_reg}{self.suffix}.txt"

        with open(filename, "w") as f:
            f.write("=" * 60 + "\n")
            f.write("FLIGHT ANALYSIS SUMMARY\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"Aircraft: {aircraft_reg}\n")
            f.write(f"Type: {aircraft_type}\n")
            f.write(f"Number of flights analyzed: {len(self.results)}\n\n")

            if hasattr(self, 'climb_rates') and self.climb_rates:
                f.write(f"Median climb rate: {np.median(self.climb_rates):.2f} m/s\n")
                f.write(f"Max climb rate observed: {max(self.climb_rates):.2f} m/s\n\n")

            if hasattr(self, 'descent_rates') and self.descent_rates:
                f.write(f"Median descent rate: {np.median(self.descent_rates):.2f} m/s\n")
                f.write(f"Max descent rate observed: {max(self.descent_rates):.2f} m/s\n\n")

            if hasattr(self, 'flight_times') and self.flight_times:
                f.write(f"Average recorded flight span: {np.mean(self.flight_times):.1f} minutes\n")
                f.write(f"Average max altitude MSL: {np.mean(self.max_altitudes):.0f} m\n\n")

            f.write("\n".join(self._load_time_lines()) + "\n\n")

            for phase, rates in (
                ("CLIMB", self.med_bucket_rates), ("DESCENT", self.med_descent_bucket_rates)
            ):
                if rates:
                    f.write(f"MEDIAN {phase} RATES BY ALTITUDE (MSL):\n")
                    f.write("-" * 40 + "\n")
                    for (low, high), rate in sorted(rates.items()):
                        f.write(f"  {low:g}-{high:g}m: {rate:.2f} m/s\n")
                    f.write("\n")

            # Individual flight details
            f.write("INDIVIDUAL FLIGHT DETAILS:\n")
            f.write("-" * 40 + "\n")
            for result in self.results:
                f.write(f"\nFlight {result['flight_id']} ({result['file']}):\n")
                f.write(f"  Data points: {result['data_points']}\n")
                f.write(
                    f"  Altitude range: {result['min_altitude']:.0f} - {result['max_altitude']:.0f} m MSL\n"
                )
                f.write(f"  Recorded span: {result['total_flight_time']:.1f} minutes\n")

                if result["avg_climb_rate"] > 0:
                    f.write(f"  Avg climb rate: {result['avg_climb_rate']:.2f} m/s\n")
                if result["avg_descent_rate"] < 0:
                    f.write(
                        f"  Avg descent rate: {result['avg_descent_rate']:.2f} m/s\n"
                    )

        print(f"Summary written to {filename}")


def main():
    parser = argparse.ArgumentParser(description="Simplified Flight Data Analysis")
    parser.add_argument(
        "data_dir",
        nargs="?",
        default="oh-arr",
        help="Directory containing JSON flight trace files (default: oh-arr)",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output filename for summary (default: {aircraft}{suffix}.txt)",
    )
    parser.add_argument(
        "--suffix",
        "-s",
        default="_summary",
        help="Suffix for default output filename (default: _summary)",
    )
    parser.add_argument(
        "--target-altitudes",
        type=int,
        nargs='+',
        default=[3000, 4000],
        help="Target altitudes in meters MSL for load time estimation (default: 3000 4000)",
    )
    parser.add_argument(
        "--debug-plots",
        action="store_true",
        help="Enable debug plotting of flight data (saves PNG files)",
    )
    parser.add_argument(
        "--ground-elevation",
        type=float,
        default=0,
        help="Airfield elevation in meters MSL for unrecorded runway portions (default: 0)",
    )

    args = parser.parse_args()

    try:
        analyzer = FlightAnalyzer(
            args.data_dir,
            target_altitudes=args.target_altitudes,
            suffix=args.suffix,
            enable_plotting=args.debug_plots,
            ground_elevation=args.ground_elevation,
        )
    except ValueError as exc:
        parser.error(str(exc))
    analyzer.load_data()
    analyzer.analyze_all_flights()
    analyzer.write_summary(args.output)


if __name__ == "__main__":
    main()
