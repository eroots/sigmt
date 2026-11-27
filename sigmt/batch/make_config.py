"""
Generate a starting batch config for a Phoenix SigMT project from its folder contents.

Usage::

    sigmt-batch-config C:/path/to/project                 # writes <project>/sigmt_batch_config.yaml
    sigmt-batch-config C:/path/to/project -o runs.yaml
    sigmt-batch-config C:/path/to/project --overwrite

One run is created per station found in ``<project>/time_series``:

* stations with their own Hx/Hy get a plain single-site run;
* stations without Hx/Hy get ``borrow_h_from`` set to the nearest station that
  has Hx/Hy, overlaps in time and has compatible firmware;
* no remote reference is set, but each run lists the overlapping stations
  (nearest first) as a comment to help choose one.

Anything the generator cannot resolve (unreadable metadata, missing coil
calibration files, no station to borrow H from) is written as a comment and
that run is set to ``run: false``. Review the file and run
``sigmt-batch <config> --dry-run`` before processing.
"""

import argparse
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

from sigmt.batch import phoenix_stations
from sigmt.batch.phoenix_batch import DEFAULT_PARAMS
from sigmt.batch.phoenix_stations import PhoenixStation
from sigmt.utils.phoenix import phoenix_utils

DEFAULT_COMMENTS = {
    "sampling_rates": "'all' = rates present in all stations of a run, or e.g. [24000, 150]",
    "notch": "notch filter on/off",
    "notch_frequency": "null = from project setup",
    "decimation": "null, a factor (e.g. 5), or a list applied in turn ([5, 5] = 25); "
                  "use per_rate to decimate one rate only",
    "fft_length": "'auto' or an integer power of 2",
    "parzen_radius": "'auto' (0.25 for fs >= 512 Hz, else 0.4) or a number",
    "md_threshold": "Mahalanobis distance threshold",
    "processing_mode": "null = from project setup; 'MT + Tipper' or 'MT Only'",
    "hz_source": "auto / main / borrowed / none",
    "coherency_threshold": "e.g. 0.9 (min_percent 20) or {threshold: 0.9, min_percent: 20}",
    "pd_threshold": "e.g. {component: Electric, min: -10, max: 10}",
    "coil_serials": "override coil serials, e.g. {hx: 1506, hy: 1504}",
    "segment_time_offsets": "24 kHz only, e.g. {other_site: -1}; a failed run suggests the value",
    "invert_channels": "null = follow metadata polInv; a list (e.g. [hx]) = exactly these, "
                       "polInv ignored; [] = none",
    "save_plots": "save app. res/phase, tipper and coherency PNGs",
    "output_name": "null = <name>-<fs>Hz[_H-<borrow>][_R-<remote>]; or a template, "
                   "e.g. '{site}_{fs}Hz'",
    "if_exists": "existing output: rename (add _run_<n>) / overwrite / skip",
    "max_period": "longest period (s) to estimate, e.g. 200; picks fft_length (keep it 'auto')",
}


def _yaml_scalar(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    return str(value)


def _yaml_str(value: str) -> str:
    """Quote a string only if YAML needs it (e.g. names starting with digits or containing '#')."""
    import yaml
    return yaml.safe_dump(value, default_flow_style=True).strip().removesuffix("\n...").strip()


def _distance_km(a: PhoenixStation, b: PhoenixStation) -> float:
    lat1, lon1, _ = a.location()
    lat2, lon2, _ = b.location()
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def _overlap_hours(a: PhoenixStation, b: PhoenixStation) -> float:
    seconds, _ = phoenix_utils.get_time_overlap(
        a.metadata.get("start"), a.metadata.get("stop"),
        b.metadata.get("start"), b.metadata.get("stop"))
    return seconds / 3600.0


def _firmware_ok(a: PhoenixStation, b: PhoenixStation) -> bool:
    if not a.firmware or not b.firmware:
        return True
    return phoenix_utils.is_firmware_compatible(a.firmware, b.firmware)


def _neighbours(station: PhoenixStation, others: List[PhoenixStation]
                ) -> List[Tuple[PhoenixStation, float, float]]:
    """Other stations that overlap in time and have compatible firmware, nearest first."""
    out = []
    for other in others:
        if other.name == station.name or not _firmware_ok(station, other):
            continue
        hours = _overlap_hours(station, other)
        if hours > 0:
            out.append((other, _distance_km(station, other), hours))
    return sorted(out, key=lambda t: (t[1], -t[2]))


def _has_horizontal_h(station: PhoenixStation) -> bool:
    return station.has_channel("H1") and station.has_channel("H2")


def _calibration_problems(project_dir: str, main: PhoenixStation,
                          borrowed: Optional[PhoenixStation]) -> List[str]:
    try:
        sources, _ = phoenix_stations.plan_channels(main, borrowed, None, "auto")
        phoenix_stations.build_calibration(project_dir, main, sources)
    except (ValueError, FileNotFoundError, KeyError) as e:
        return [str(e)]
    return []


def build_runs(project_dir: str, metadata_source: str) -> Tuple[List[Dict], List[str]]:
    """
    :return: (runs, messages). Each run is a dict with keys site, borrow_h_from, run,
             notes (list of comment lines).
    """
    messages = []
    stations: Dict[str, PhoenixStation] = {}
    failed: Dict[str, str] = {}
    for name in phoenix_utils.load_sites(project_dir):
        try:
            stations[name] = PhoenixStation.load(project_dir, name, metadata_source)
        except Exception as e:  # noqa: BLE001 - report and keep going
            failed[name] = str(e)

    all_stations = list(stations.values())
    runs = []
    for name in sorted(set(stations) | set(failed)):
        if name in failed:
            runs.append({"site": name, "borrow_h_from": None, "run": False,
                         "notes": [f"Could not read station: {failed[name]}"]})
            messages.append(f"{name}: could not read station ({failed[name]})")
            continue

        st = stations[name]
        notes = [f"recording {os.path.basename(st.recording_path)}, "
                 f"{os.path.basename(st.metadata_file)}, firmware {st.firmware}, "
                 f"channels {' '.join(st.available_tags())}, rates {st.sampling_rates()}"]
        notes += st.warnings
        inverted = [tag for tag in st.available_tags() if st.polarity_inverted(tag)]
        if inverted:
            notes.append(f"Metadata marks {', '.join(inverted)} as polarity-inverted (polInv); "
                         f"these will be flipped unless invert_channels is set.")
        neighbours = _neighbours(st, all_stations)
        borrow = None
        run_flag = True

        if not (st.has_channel("E1") and st.has_channel("E2")):
            notes.append("No usable E1/E2 pair: cannot be processed as a main site.")
            run_flag = False
        elif not _has_horizontal_h(st):
            candidates = [(o, d, h) for o, d, h in neighbours if _has_horizontal_h(o)]
            if candidates:
                borrow, dist, hours = candidates[0]
                notes.append(f"No Hx/Hy: borrowing from nearest overlapping station "
                             f"{borrow.name} ({dist:.1f} km, {hours:.1f} h overlap).")
                if borrow.firmware != st.firmware:
                    notes.append(
                        f"Firmware differs ({st.firmware} vs {borrow.firmware}): 24 kHz burst "
                        f"timestamps may need segment_time_offsets; a failed 24 kHz run "
                        f"suggests the value.")
            else:
                notes.append("No Hx/Hy and no overlapping station with Hx/Hy to borrow from.")
                run_flag = False

        if run_flag:
            problems = _calibration_problems(project_dir, st, borrow)
            if problems:
                notes += [f"Calibration: {p}" for p in problems]
                run_flag = False

        if neighbours:
            listing = ", ".join(f"{o.name} ({d:.1f} km, {h:.0f} h)" for o, d, h in neighbours[:5])
            notes.append(f"Overlapping stations for remote reference: {listing}")
        else:
            notes.append("No other station overlaps in time (no remote reference possible).")

        if not run_flag:
            messages.append(f"{name}: set to run: false - see comments in the config")
        runs.append({"site": name, "borrow_h_from": borrow.name if borrow else None,
                     "run": run_flag, "notes": notes})
    return runs, messages


def render_config(project_dir: str, metadata_source: str, runs: List[Dict]) -> str:
    lines = [
        "# SigMT batch config (Phoenix MTU-5C)",
        f"# Generated by sigmt-batch-config on {time.strftime('%Y-%m-%d %H:%M')} from:",
        f"#   {os.path.abspath(project_dir)}",
        "# Review the runs below, then check with:  sigmt-batch <this file> --dry-run",
        "# Full option reference: examples/phoenix_batch_example.yaml in the SigMT repo.",
        "",
        f"project_dir: {_yaml_str(os.path.abspath(project_dir).replace(os.sep, '/'))}",
        "output_dir: null            # null = <project_dir>/edi",
        f"metadata_source: {metadata_source}       # auto / empower / recmeta",
        "",
        "# Applied to every run; any of these can be overridden in a run or under per_rate.",
        "defaults:",
    ]
    for key, value in DEFAULT_PARAMS.items():
        entry = f"  {key}: {_yaml_scalar(value)}"
        lines.append(f"{entry:<34}# {DEFAULT_COMMENTS.get(key, '')}".rstrip())
    lines += [
        "  # per_rate:                       # per-sampling-rate overrides, e.g.",
        "  #   150:",
        "  #     decimation: 5",
        "",
        "# One run per station. Set run: false once a run has been processed.",
        "runs:",
    ]
    for run in runs:
        for note in run["notes"]:
            lines.append(f"  # {note}")
        lines.append(f"  - site: {_yaml_str(run['site'])}")
        if run["borrow_h_from"]:
            lines.append(f"    borrow_h_from: {_yaml_str(run['borrow_h_from'])}")
        lines.append("    remote: null")
        lines.append(f"    run: {_yaml_scalar(run['run'])}")
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None, prog: str = "sigmt-batch-config") -> None:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Generate a starting sigmt-batch config for all stations in a Phoenix "
                    "SigMT project.")
    parser.add_argument("project_dir", help="SigMT Phoenix project folder (contains time_series/).")
    parser.add_argument("-o", "--output",
                        help="Config file to write (default: <project_dir>/sigmt_batch_config.yaml).")
    parser.add_argument("--metadata-source", default="auto", choices=["auto", "empower", "recmeta"],
                        help="Metadata file to read per station (default: auto).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the output file if it already exists.")
    args = parser.parse_args(argv)

    project_dir = args.project_dir
    if not os.path.isdir(os.path.join(project_dir, "time_series")):
        print(f"Error: {project_dir} has no time_series folder.", file=sys.stderr)
        sys.exit(2)
    output = args.output or os.path.join(project_dir, "sigmt_batch_config.yaml")
    if os.path.exists(output) and not args.overwrite:
        print(f"Error: {output} already exists. Use --overwrite to replace it.", file=sys.stderr)
        sys.exit(2)

    runs, messages = build_runs(project_dir, args.metadata_source)
    if not runs:
        print(f"Error: no Phoenix stations found in {project_dir}/time_series.", file=sys.stderr)
        sys.exit(1)

    with open(output, "w", encoding="utf-8") as f:
        f.write(render_config(project_dir, args.metadata_source, runs))

    print(f"Wrote {output} with {len(runs)} run(s):")
    for run in runs:
        borrow = f" (H from {run['borrow_h_from']})" if run["borrow_h_from"] else ""
        print(f"  {run['site']}{borrow}{'' if run['run'] else '  [run: false]'}")
    for msg in messages:
        print(f"  NOTE {msg}")
    print("Review it, then run:  sigmt-batch " + output + " --dry-run")


if __name__ == "__main__":
    main()
