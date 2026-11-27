"""
Batch processing of Phoenix MTU-5C data from a YAML config file.

Usage::

    sigmt-batch config.yaml               # process every run with run: true
    sigmt-batch config.yaml --dry-run     # check stations/channels/calibrations only
    sigmt-batch config.yaml --only atha21_20

The processing steps are the same ones the Phoenix GUI performs (read ->
optional decimation -> band averaging -> data selection tools -> optional
coherency/PD thresholds -> robust estimation -> EDI). The core processing code
is called unchanged; this module only replaces the button clicks.

See ``examples/phoenix_batch_example.yaml`` for a documented config.
"""

import argparse
import copy
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import xarray as xr
import yaml
from scipy import signal

from sigmt.batch import phoenix_stations as stations_mod
from sigmt.batch.phoenix_stations import PhoenixStation

FFT_VALUES = [262144, 131072, 65536, 32768, 16384, 8192, 4096, 2048, 1024, 512, 256]

# Defaults match what the GUI pre-fills.
DEFAULT_PARAMS: Dict[str, Any] = {
    "sampling_rates": "all",        # 'all' (rates present in every station used) or a list
    "notch": False,                 # GUI default: Off
    "notch_frequency": None,        # None -> project setup
    "decimation": None,             # None, an int factor, or a list of factors applied in turn
    "fft_length": "auto",           # 'auto' or an int
    "parzen_radius": "auto",        # 'auto' or a float
    "md_threshold": 1.5,
    "processing_mode": None,        # None -> project setup ('MT + Tipper' / 'MT Only')
    "hz_source": "auto",            # auto / main / borrowed / none
    "coherency_threshold": None,    # None or {threshold: 0.9, min_percent: 20}
    "pd_threshold": None,           # None or {component: Electric, min: -10, max: 10}
    "coil_serials": None,           # None or {hx: serial, hy: serial, hz: ..., rx: ..., ry: ...}
    "segment_time_offsets": None,   # None or {station: seconds} for segmented (>150 Hz) data
    "invert_channels": None,        # None -> follow metadata polInv; a list -> exactly these
                                    # channels are inverted (polInv ignored), [] -> none
    "save_plots": False,
    "max_period": None,             # None, or longest period (s) wanted: picks fft_length
    "output_name": None,            # None -> DEFAULT_OUTPUT_NAME; or a template, see output_name()
    "if_exists": "rename",          # rename / overwrite / skip, when an output already exists
}

IF_EXISTS_MODES = ("rename", "overwrite", "skip")

# Default file name (without extension) for EDIs and plots. Parts for borrowed H and
# remote reference are only added when they are used, e.g.
#   abc1-150Hz                 single site
#   abc1-150Hz_H-abc2          Hx/Hy borrowed from abc2
#   abc1-150Hz_H-abc2_R-abc3   ... and abc3 as remote reference
DEFAULT_OUTPUT_NAME = "{name}-{fs}Hz{h_suffix}{r_suffix}"
INVALID_FILENAME_CHARS = '<>:"/\\|?*'


def output_name(template: Optional[str], run_name: str, site: str, fs: float,
                borrow: Optional[str], remote: Optional[str]) -> str:
    """
    Build the output file name (no extension) from a template.

    Placeholders: {name} run name (default: site), {site}, {fs} sampling rate after
    decimation (e.g. 150, 30, 24000), {borrow} / {remote} station names or empty,
    {h_suffix} '_H-<borrow>' or empty, {r_suffix} '_R-<remote>' or empty.
    """
    fields = {
        "name": run_name, "site": site, "fs": f"{fs:g}",
        "borrow": borrow or "", "remote": remote or "",
        "h_suffix": f"_H-{borrow}" if borrow else "",
        "r_suffix": f"_R-{remote}" if remote else "",
    }
    template = template or DEFAULT_OUTPUT_NAME
    try:
        name = template.format(**fields)
    except (KeyError, IndexError, ValueError) as e:
        raise ValueError(f"Invalid output_name template {template!r}: {e}. "
                         f"Placeholders: {', '.join('{' + k + '}' for k in fields)}") from e
    bad = sorted({c for c in name if c in INVALID_FILENAME_CHARS})
    if not name.strip() or bad:
        raise ValueError(f"output_name {template!r} gives an invalid file name {name!r}"
                         + (f" (contains {' '.join(bad)})" if bad else ""))
    return name


PLOT_KINDS = ("app_res_phase", "tipper", "coherency")


def _output_files(output_dir: str, stem: str) -> List[str]:
    """Files that an output named <stem> writes (EDI and plots)."""
    return ([os.path.join(output_dir, f"{stem}.edi")]
            + [os.path.join(output_dir, "plots", f"{stem}_{kind}.png") for kind in PLOT_KINDS])


def _log_file(output_dir: str, stem: str) -> str:
    return os.path.join(output_dir, f"{stem}_processing_log.yaml")


def _next_run_number(output_dir: str, stem: str, reserved: set) -> int:
    """
    One more than the highest '<stem>_run_<n>' already present (EDI, plots or log, on disk
    or reserved earlier in this batch); 2 if only the un-numbered output exists.
    """
    endings = [".edi", "_processing_log.yaml"] + [f"_{kind}.png" for kind in PLOT_KINDS]
    prefix = f"{stem}_run_"
    names = list(reserved)
    for folder in (output_dir, os.path.join(output_dir, "plots")):
        if os.path.isdir(folder):
            names += os.listdir(folder)
    highest = 1
    for name in names:
        if not name.startswith(prefix):
            continue
        rest = name[len(prefix):]
        for ending in endings:
            if rest.endswith(ending):
                rest = rest[:-len(ending)]
                break
        if rest.isdigit():  # also matches reserved names, which have no ending
            highest = max(highest, int(rest))
    return highest + 1


def resolve_existing(output_dir: str, stem: str, mode: str, reserved: set,
                     is_log: bool = False) -> Tuple[Optional[str], Optional[str]]:
    """
    Decide the final output name when files may already exist.

    :param mode: 'rename' (append _run_<n>), 'overwrite' or 'skip'
    :param reserved: names already planned earlier in this batch (not yet on disk)
    :return: (final stem or None to skip, note for the log or None)
    """
    files = [_log_file(output_dir, stem)] if is_log else _output_files(output_dir, stem)
    existing = [f for f in files if os.path.exists(f)]
    if not existing and stem not in reserved:
        return stem, None
    shown = os.path.basename(existing[0]) if existing else stem
    if mode == "overwrite" and stem not in reserved:
        return stem, f"overwriting existing {shown}"
    if mode == "skip":
        return None, f"{shown} already exists"
    new = f"{stem}_run_{_next_run_number(output_dir, stem, reserved)}"
    return new, f"{shown} already exists; writing {new}"


def _final_fs(rate: int, decimation: Any) -> float:
    factors = [] if not decimation else (decimation if isinstance(decimation, list) else [decimation])
    fs = float(rate)
    for factor in factors:
        fs = fs / int(factor)
    return fs

RUN_ONLY_KEYS = {"site", "name", "borrow_h_from", "remote", "run", "per_rate"}
TOP_LEVEL_KEYS = {"project_dir", "output_dir", "metadata_source", "defaults", "runs"}


# ----------------------------------------------------------------------------
# Config handling
# ----------------------------------------------------------------------------
class ConfigError(ValueError):
    pass


def _check_keys(section: Dict, allowed: set, where: str) -> None:
    unknown = set(section) - allowed
    if unknown:
        raise ConfigError(f"Unknown key(s) in {where}: {sorted(unknown)}. Allowed: {sorted(allowed)}")


def _check_decimation(value: Any, where: str) -> None:
    """decimation must be null, an integer factor >= 2, or a non-empty list of such factors."""
    if value is None:
        return
    factors = value if isinstance(value, list) else [value]
    bad = [f for f in factors
           if isinstance(f, bool) or not isinstance(f, int) or f < 2]
    if not factors or bad:
        raise ConfigError(
            f"Invalid decimation in {where}: {value!r}. Use null, an integer factor >= 2 "
            f"(e.g. 5), or a list of factors applied one after another (e.g. [5, 5]). "
            f"To decimate only one sampling rate, set decimation under per_rate for that rate.")


def _check_invert_channels(value: Any, where: str) -> None:
    """invert_channels must be null or a list of channel names without duplicates."""
    if value is None:
        return
    valid = stations_mod.COMPONENTS
    if (not isinstance(value, list) or any(c not in valid for c in value)
            or len(set(value)) != len(value)):
        raise ConfigError(
            f"Invalid invert_channels in {where}: {value!r}. Use null (follow the polInv flags "
            f"in the metadata) or a list of channels from {list(valid)}, e.g. [hx]; "
            f"[] inverts nothing.")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def normalize_coherency_threshold(value: Any) -> Optional[Dict[str, float]]:
    """
    coherency_threshold may be null, a number (the threshold; min_percent defaults to 20,
    as in the GUI) or {threshold: x, min_percent: y} (either key optional).
    Returns {threshold, min_percent} or None; raises ValueError if invalid.
    """
    if value is None or value is False:
        return None
    if _is_number(value):
        value = {"threshold": value}
    if not isinstance(value, dict) or set(value) - {"threshold", "min_percent"}:
        raise ValueError(
            f"coherency_threshold must be null, a number (e.g. 0.9) or "
            f"{{threshold: 0.9, min_percent: 20}}; got {value!r}")
    out = {"threshold": value.get("threshold", 0.9), "min_percent": value.get("min_percent", 20)}
    if not all(_is_number(v) for v in out.values()):
        raise ValueError(f"coherency_threshold values must be numbers; got {value!r}")
    if not 0 <= out["threshold"] <= 1 or not 0 <= out["min_percent"] <= 100:
        raise ValueError(f"coherency_threshold needs 0 <= threshold <= 1 and "
                         f"0 <= min_percent <= 100; got {value!r}")
    return {k: float(v) for k, v in out.items()}


def normalize_pd_threshold(value: Any) -> Optional[Dict[str, Any]]:
    """
    pd_threshold may be null or {component: Electric|Magnetic, min: deg, max: deg}
    (keys optional; defaults Electric, -10, 10 as in the GUI).
    Returns the filled-in dict or None; raises ValueError if invalid.
    """
    if value is None or value is False:
        return None
    if not isinstance(value, dict) or set(value) - {"component", "min", "max"}:
        raise ValueError(
            f"pd_threshold must be null or {{component: Electric, min: -10, max: 10}}; "
            f"got {value!r}")
    component = str(value.get("component", "Electric")).capitalize()
    lo, hi = value.get("min", -10), value.get("max", 10)
    if component not in ("Electric", "Magnetic"):
        raise ValueError(f"pd_threshold component must be Electric or Magnetic; got {value!r}")
    if not (_is_number(lo) and _is_number(hi)) or lo >= hi:
        raise ValueError(f"pd_threshold min and max must be numbers with min < max; got {value!r}")
    return {"component": component, "min": float(lo), "max": float(hi)}


def _check_thresholds(section: Dict, where: str) -> None:
    for key, fn in (("coherency_threshold", normalize_coherency_threshold),
                    ("pd_threshold", normalize_pd_threshold)):
        try:
            fn(section.get(key))
        except ValueError as e:
            raise ConfigError(f"In {where}: {e}") from e


def _check_max_period(value: Any, where: str) -> None:
    if value is not None and (not _is_number(value) or value <= 0):
        raise ConfigError(f"Invalid max_period in {where}: {value!r}. Use null or a period in "
                          f"seconds greater than 0 (e.g. 200).")


def _check_if_exists(value: Any, where: str) -> None:
    if value is not None and value not in IF_EXISTS_MODES:
        raise ConfigError(f"Invalid if_exists in {where}: {value!r}. "
                          f"Use one of {', '.join(IF_EXISTS_MODES)}.")


def _check_output_name(value: Any, where: str) -> None:
    """output_name must be null or a template string that formats to a valid file name."""
    if value is None:
        return
    if not isinstance(value, str):
        raise ConfigError(f"Invalid output_name in {where}: {value!r} (must be a text template).")
    try:
        output_name(value, "abc1", "abc1", 150.0, "abc2", "abc3")
    except ValueError as e:
        raise ConfigError(f"In {where}: {e}") from e


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    _check_keys(cfg, TOP_LEVEL_KEYS, "top level")
    if "project_dir" not in cfg:
        raise ConfigError("'project_dir' is required.")
    if not cfg.get("runs"):
        raise ConfigError("'runs' must contain at least one run.")

    defaults = cfg.get("defaults") or {}
    _check_keys(defaults, set(DEFAULT_PARAMS) | {"per_rate"}, "defaults")
    for i, run in enumerate(cfg["runs"]):
        if not isinstance(run, dict) or "site" not in run:
            raise ConfigError(f"runs[{i}] must be a mapping with at least a 'site' key.")
        _check_keys(run, set(DEFAULT_PARAMS) | RUN_ONLY_KEYS, f"runs[{i}] ({run['site']})")
    for where, per_rate in [("defaults", defaults.get("per_rate"))] + [
            (f"run {r['site']}", r.get("per_rate")) for r in cfg["runs"]]:
        for rate, params in (per_rate or {}).items():
            _check_keys(params or {}, set(DEFAULT_PARAMS) - {"sampling_rates"},
                        f"{where} per_rate[{rate}]")
            _check_decimation((params or {}).get("decimation"), f"{where} per_rate[{rate}]")
            _check_invert_channels((params or {}).get("invert_channels"),
                                   f"{where} per_rate[{rate}]")
            _check_output_name((params or {}).get("output_name"), f"{where} per_rate[{rate}]")
            _check_thresholds(params or {}, f"{where} per_rate[{rate}]")
            _check_if_exists((params or {}).get("if_exists"), f"{where} per_rate[{rate}]")
            _check_max_period((params or {}).get("max_period"), f"{where} per_rate[{rate}]")
    _check_decimation(defaults.get("decimation"), "defaults")
    _check_invert_channels(defaults.get("invert_channels"), "defaults")
    _check_output_name(defaults.get("output_name"), "defaults")
    _check_thresholds(defaults, "defaults")
    _check_if_exists(defaults.get("if_exists"), "defaults")
    _check_max_period(defaults.get("max_period"), "defaults")
    for run in cfg["runs"]:
        _check_decimation(run.get("decimation"), f"run {run['site']}")
        _check_invert_channels(run.get("invert_channels"), f"run {run['site']}")
        _check_output_name(run.get("output_name"), f"run {run['site']}")
        _check_thresholds(run, f"run {run['site']}")
        _check_if_exists(run.get("if_exists"), f"run {run['site']}")
        _check_max_period(run.get("max_period"), f"run {run['site']}")
    return cfg


def params_for(cfg: Dict, run: Dict, rate: Optional[int]) -> Dict[str, Any]:
    """defaults < defaults.per_rate[rate] < run < run.per_rate[rate]"""
    defaults = cfg.get("defaults") or {}
    params = dict(DEFAULT_PARAMS)
    params.update({k: v for k, v in defaults.items() if k != "per_rate"})
    if rate is not None:
        params.update((defaults.get("per_rate") or {}).get(rate) or {})
    params.update({k: v for k, v in run.items() if k in DEFAULT_PARAMS})
    if rate is not None:
        params.update((run.get("per_rate") or {}).get(rate) or {})
    return params


# ----------------------------------------------------------------------------
# Processing (mirrors sigmt/gui/phoenix/phoenix.py)
# ----------------------------------------------------------------------------
def _fft_candidates(nsamples: int, decimated: bool) -> List[int]:
    """FFT lengths the GUI would offer for this many samples (longest first)."""
    if decimated:
        candidates = [v for v in FFT_VALUES if v <= nsamples]
    else:
        candidates = [v for v in FFT_VALUES if v < nsamples]
    if not candidates:
        raise ValueError(f"Only {nsamples} samples available; too few for any FFT length.")
    return candidates


def longest_period(fs: float, parzen: float, fft_length: int, frequencies_per_decade: int) -> float:
    """Longest period (s) that band averaging will estimate for these settings (0 if none)."""
    from sigmt.utils import utils
    try:
        freqs = utils.get_target_frequency_list(
            sampling_frequency=fs, parzen_window_radius=parzen, fft_length=fft_length,
            frequencies_per_decade=frequencies_per_decade)
    except (ValueError, IndexError):
        return 0.0
    return float(1.0 / freqs.min()) if len(freqs) else 0.0


def fft_length_for_max_period(max_period: float, fs: float, parzen: float,
                              frequencies_per_decade: int,
                              longest_allowed: Optional[int] = None) -> Tuple[int, float, bool]:
    """
    Shortest FFT length whose longest estimated period is >= max_period.

    :param longest_allowed: longest FFT length the data allow (None = no limit)
    :return: (fft_length, longest period it gives, whether max_period was reached). If it
             cannot be reached, the longest allowed FFT length is returned with reached=False.
    """
    best = None
    for length in sorted(FFT_VALUES):
        if longest_allowed is not None and length > longest_allowed:
            break
        period = longest_period(fs, parzen, length, frequencies_per_decade)
        best = (length, period)
        if period >= max_period * (1 - 1e-9):
            return length, period, True
    if best is None:
        raise ValueError("No FFT length is possible for this data.")
    return best[0], best[1], False


def _count_windows(time_series, fft_length: int) -> int:
    """Number of 50 %-overlapping windows over all runs."""
    step = fft_length // 2
    total = 0
    for run in time_series.values():
        n = len(next(iter(run.values())))
        if n >= fft_length:
            total += (n - fft_length) // step + 1
    return total


def _auto_fft_length(nsamples: int, file_type: str, decimated: bool) -> int:
    from sigmt.utils import utils
    candidates = _fft_candidates(nsamples, decimated)
    if file_type == "decimated_segmented":
        return candidates[0]
    suggested = utils.get_fftlength(nsamples)
    return suggested if suggested in candidates else candidates[0]


def _band_average(time_series, procinfo, cal_e, cal_m, file_type):
    from sigmt.core.band_averaging import BandAveraging
    from sigmt.utils.phoenix import phoenix_utils

    process_mt = True
    process_tipper = procinfo["processing_mode"] == "MT + Tipper"
    remote_reference = procinfo["remotesite"] is not None

    if file_type == "decimated_segmented":
        series = phoenix_utils.optimize_time_series_dict(
            time_series_dict=time_series, fft_length=procinfo["fft_length"], overlap=50)
        reshape = False
    else:
        series = time_series
        reshape = True

    datasets = []
    bandavg = None
    for run in series:
        bandavg = BandAveraging(
            time_series=series[run].copy() if reshape else series[run],
            sampling_frequency=procinfo["fs"],
            fft_length=procinfo["fft_length"],
            parzen_window_radius=procinfo["parzen_radius"],
            overlap=50,
            frequencies_per_decade=procinfo["frequencies_per_decade"],
            remote_reference=remote_reference,
            calibrate_electric=True,
            calibrate_magnetic=True,
            calibration_data_electric=cal_e,
            calibration_data_magnetic=cal_m,
            instrument="phoenix",
            apply_notch_filter=procinfo["notch"] == "on",
            notch_frequency=procinfo["notch_frequency"],
            process_mt=process_mt,
            process_tipper=process_tipper,
            reshape=reshape,
        )
        datasets.append(bandavg.band_averaged_dataset)

    combined = xr.concat(datasets, dim="time_window")
    dataset = combined.assign_coords(time_window=np.arange(len(combined.time_window)))
    dataset["dof"] = xr.DataArray(bandavg.dof, coords={"frequency": dataset.coords["frequency"]},
                                  dims="frequency")
    return dataset


def _data_selection(dataset, processing_mode, params, log):
    from sigmt.core import data_selection_tools as dstools
    from sigmt.core import perform_data_selection as pds

    dataset["coh_ex"] = (("time_window", "frequency"), dstools.cohex(dataset))
    dataset["coh_ey"] = (("time_window", "frequency"), dstools.cohey(dataset))
    if processing_mode != "MT Only":
        dataset["coh_hz"] = (("time_window", "frequency"), dstools.cohhz(dataset))
    dataset["alpha_h"], dataset["alpha_e"] = dstools.pdvalues(dataset)

    coh = normalize_coherency_threshold(params.get("coherency_threshold"))
    if coh:
        channels = ["ex", "ey", "hz"] if processing_mode == "MT + Tipper" else ["ex", "ey"]
        dataset = pds.perform_coh_thresh(dataset, coh["threshold"], coh["min_percent"], channels)
        log(f"  Coherency threshold applied: {coh}")

    pd_cfg = normalize_pd_threshold(params.get("pd_threshold"))
    if pd_cfg:
        dataset = pds.perform_pd_selection(dataset, pd_cfg["component"], pd_cfg["min"],
                                           pd_cfg["max"])
        log(f"  PD threshold applied: {pd_cfg}")
    return dataset


def process_rate(
        project_dir: str,
        project_setup: Dict[str, Any],
        output_dir: str,
        run_name: str,
        main: PhoenixStation,
        borrowed_h: Optional[PhoenixStation],
        remote: Optional[PhoenixStation],
        rate: int,
        params: Dict[str, Any],
        log,
        stem: str,
) -> Dict[str, Any]:
    """
    Process one run at one sampling rate and write <stem>.edi (and plots).
    Returns a record for the run log.
    """
    from sigmt.core.robust_estimation import RobustEstimation
    from sigmt.utils import utils
    from sigmt.utils.edi import edi_ops

    record: Dict[str, Any] = {"sampling_rate": rate, "warnings": []}

    sources, warnings = stations_mod.plan_channels(main, borrowed_h, remote, params["hz_source"])
    record["warnings"] += warnings
    record["channels"] = {s.component: f"{s.station.name}:{s.tag}" for s in sources}

    processing_mode = params["processing_mode"] or project_setup["processing_mode"]
    has_hz = any(s.component == "hz" for s in sources)
    if processing_mode == "MT + Tipper" and not has_hz:
        processing_mode = "MT Only"
        record["warnings"].append("No Hz channel in use; processing as 'MT Only'.")
    for w in record["warnings"]:
        log(f"  WARNING: {w}")

    cal_e, cal_m, serials = stations_mod.build_calibration(
        project_dir, main, sources, params.get("coil_serials"))
    record["coil_serials"] = serials
    inversions = stations_mod.resolve_inversions(sources, params.get("invert_channels"))
    record["inverted_channels"] = inversions
    record["e_lines_m"] = {k: dict(v) for k, v in cal_e.items()}

    file_type = "decimated_segmented" if rate > 150 else "decimated_continuous"
    t0 = time.time()
    if file_type == "decimated_continuous":
        time_series, overlap = stations_mod.read_continuous(sources, rate)
    else:
        time_series, overlap = stations_mod.read_segmented(
            sources, rate, params.get("segment_time_offsets"))
    log(f"  Read {file_type.replace('_', ' ')} data: {overlap} [{time.time() - t0:.0f} s]")
    record["overlap"] = overlap
    if inversions:
        stations_mod.apply_inversions(time_series, inversions)
        log("  Polarity inverted: " + ", ".join(f"{c} ({why})" for c, why in inversions.items()))

    fs = float(rate)
    decimation = params.get("decimation")
    factors = [] if not decimation else (decimation if isinstance(decimation, list) else [decimation])
    for factor in factors:
        factor = int(factor)
        for run in time_series:
            for ch in time_series[run]:
                time_series[run][ch] = signal.decimate(time_series[run][ch][:], factor,
                                                       n=None, ftype="iir")
        fs = fs / factor
        log(f"  Decimated by {factor}: fs = {fs} Hz")

    first_run = next(iter(time_series.values()))
    nsamples = len(next(iter(first_run.values())))

    parzen = params["parzen_radius"]
    parzen = utils.get_parzen(fs) if parzen == "auto" else float(parzen)
    frequencies_per_decade = int(project_setup["frequencies_per_decade"])

    fft_length = params["fft_length"]
    max_period = params.get("max_period")
    if max_period is not None:
        if fft_length != "auto":
            raise ValueError(f"Both fft_length ({fft_length}) and max_period ({max_period}) are "
                             f"set for this run/rate; set only one of them.")
        allowed = _fft_candidates(nsamples, bool(factors))[0]
        fft_length, achieved, reached = fft_length_for_max_period(
            float(max_period), fs, parzen, frequencies_per_decade, allowed)
        if reached:
            log(f"  max_period {max_period:g} s -> fft_length {fft_length} "
                f"(longest period estimated: {achieved:.1f} s)")
        else:
            msg = (f"max_period {max_period:g} s cannot be reached: with {nsamples} samples "
                   f"per run at {fs:g} Hz the longest FFT length is {fft_length}, giving "
                   f"{achieved:.1f} s. Decimate further or record longer.")
            log(f"  WARNING: {msg}")
            record["warnings"].append(msg)
    elif fft_length == "auto":
        fft_length = _auto_fft_length(nsamples, file_type, bool(factors))
    else:
        fft_length = int(fft_length)

    n_windows = _count_windows(time_series, fft_length)
    record["longest_period_s"] = round(longest_period(fs, parzen, fft_length,
                                                      frequencies_per_decade), 2)
    record["n_windows"] = n_windows
    if n_windows < 20:
        msg = (f"Only {n_windows} time windows with fft_length {fft_length}; robust estimates "
               f"may be poor. Consider a shorter fft_length / max_period.")
        log(f"  WARNING: {msg}")
        record["warnings"].append(msg)

    lat, lon, elev = main.location()
    notch_frequency = params["notch_frequency"] or project_setup["notch_frequency"]
    procinfo = {
        "fs": fs,
        "nsamples_mostly": nsamples,
        "localsite": run_name,
        "remotesite": remote.name if remote else None,
        "borrowed_h_site": borrowed_h.name if borrowed_h else None,
        "notch": "on" if params["notch"] else "off",
        "processing_mode": processing_mode,
        "fft_length": fft_length,
        "parzen_radius": parzen,
        "md_thresh": float(params["md_threshold"]),
        "notch_frequency": float(notch_frequency),
        "target_frequency_table_type": project_setup.get(
            "target_frequency_table_type", "Default").lower(),
        "frequencies_per_decade": frequencies_per_decade,
        "lat": lat,
        "lon": lon,
        "elev": elev,
        "start_time": main.metadata["start"],
    }
    log(f"  fs={fs} Hz, samples/run={nsamples}, runs={len(time_series)}, fft={fft_length}, "
        f"windows={n_windows}, longest period={record['longest_period_s']} s, "
        f"parzen={parzen}, MD={procinfo['md_thresh']}, notch={procinfo['notch']}, "
        f"mode={processing_mode}")

    t0 = time.time()
    dataset = _band_average(time_series, procinfo, cal_e, cal_m, file_type)
    del time_series
    log(f"  Band averaging done [{time.time() - t0:.0f} s]")

    dataset = _data_selection(dataset, processing_mode, params, log)

    t0 = time.time()
    estimates = RobustEstimation(procinfo, dataset).estimates
    log(f"  Robust estimation done [{time.time() - t0:.0f} s]")

    run_setup = dict(project_setup)
    run_setup["processing_mode"] = processing_mode
    os.makedirs(output_dir, exist_ok=True)
    # save_edi always writes edi_<file_name>.edi; rename it to <stem>.edi
    edi_ops.save_edi(estimates, procinfo, run_setup, save_path=output_dir, file_name=stem)
    edi_path = os.path.join(output_dir, f"{stem}.edi")
    os.replace(os.path.join(output_dir, f"edi_{stem}.edi"), edi_path)
    log(f"  Saved {edi_path}")
    record["edi"] = edi_path

    if params.get("save_plots"):
        record["plots"] = _save_plots(estimates, procinfo, processing_mode,
                                      os.path.join(output_dir, "plots"), stem)
        log(f"  Plots: {', '.join(os.path.basename(p) for p in record['plots'])}")

    record["parameters"] = {k: (float(v) if isinstance(v, np.floating) else v)
                            for k, v in procinfo.items()}
    return record


def _save_plots(estimates, procinfo, processing_mode, plot_dir, stem) -> List[str]:
    """Save the plots as <plot_dir>/<stem>_<kind>.png (plots.py names files by time stamp)."""
    import shutil
    import tempfile
    from sigmt.core import plots

    makers = [("app_res_phase", plots.plot_mt_app_res), ("coherency", plots.plot_coherency)]
    if processing_mode == "MT + Tipper":
        makers.insert(1, ("tipper", plots.plot_tipper))
    os.makedirs(plot_dir, exist_ok=True)
    saved = []
    for kind, maker in makers:
        with tempfile.TemporaryDirectory(dir=plot_dir) as tmp:
            maker(estimates, procinfo, save_path=tmp)
            for png in os.listdir(tmp):
                target = os.path.join(plot_dir, f"{stem}_{kind}.png")
                shutil.move(os.path.join(tmp, png), target)
                saved.append(target)
    return saved


# ----------------------------------------------------------------------------
# Batch driver
# ----------------------------------------------------------------------------
def _resolve_run(cfg, run, station_cache, metadata_source):
    def get(name):
        if name is None:
            return None
        if name not in station_cache:
            station_cache[name] = PhoenixStation.load(cfg["project_dir"], name, metadata_source)
        return station_cache[name]

    main = get(run["site"])
    borrowed = get(run.get("borrow_h_from"))
    remote = get(run.get("remote"))
    used = [s for s in (main, borrowed, remote) if s is not None]
    stations_mod.check_firmware(used)

    params = params_for(cfg, run, None)
    common = sorted(set.intersection(*(set(s.sampling_rates()) for s in used)))
    wanted = params["sampling_rates"]
    if wanted in ("all", None):
        rates = common
    else:
        wanted = [int(r) for r in (wanted if isinstance(wanted, list) else [wanted])]
        missing = [r for r in wanted if r not in common]
        if missing:
            raise ValueError(f"Sampling rate(s) {missing} not available in all stations "
                             f"(common: {common}).")
        rates = wanted
    return main, borrowed, remote, rates


def run_batch(config_path: str, only: Optional[List[str]] = None, dry_run: bool = False,
              if_exists: Optional[str] = None) -> int:
    """
    :param if_exists: overrides the config's if_exists for every output (rename/overwrite/skip).
    """
    from sigmt.utils import utils

    cfg = load_config(config_path)
    project_dir = cfg["project_dir"]
    project_setup = utils.read_yaml_file(os.path.join(project_dir, "project_setup", "setup.yaml"))
    project_setup.setdefault("target_frequency_table_type", "Default")
    if project_setup.get("interface") != "Phoenix":
        raise ConfigError(f"{project_dir} is not a Phoenix SigMT project.")
    output_dir = cfg.get("output_dir") or os.path.join(project_dir, "edi")
    metadata_source = cfg.get("metadata_source", "auto")

    def log(msg):
        print(msg, flush=True)

    station_cache: Dict[str, PhoenixStation] = {}
    summary = []
    used_names: Dict[str, str] = {}  # output file name -> "run @ rate" that produced it
    reserved: set = set()            # final output/log names planned in this batch
    if if_exists is not None and if_exists not in IF_EXISTS_MODES:
        raise ConfigError(f"--if-exists must be one of {', '.join(IF_EXISTS_MODES)}")

    def plan_output(params, name, main, borrowed, remote, rate):
        """-> (configured name, final name or None to skip, note)"""
        stem = output_name(params.get("output_name"), name, main.name,
                           _final_fs(rate, params.get("decimation")),
                           borrowed.name if borrowed else None, remote.name if remote else None)
        claim_name(stem, f"{name} @ {rate} Hz")
        mode = if_exists or params.get("if_exists") or "rename"
        final, note = resolve_existing(output_dir, stem, mode, reserved)
        if final:
            reserved.add(final)
        return stem, final, note

    def claim_name(stem: str, owner: str) -> None:
        if stem in used_names:
            raise ValueError(f"Output name {stem!r} is already used by {used_names[stem]}; "
                             f"set a different output_name or run name.")
        used_names[stem] = owner
    for run in cfg["runs"]:
        name = run.get("name") or run["site"]
        if only and name not in only and run["site"] not in only:
            continue
        # Runs named with --only are processed even if marked run: false.
        if not run.get("run", True) and not only:
            log(f"\n=== {name}: skipped (run: false)")
            summary.append((name, "-", "skipped"))
            continue

        desc = f"E from {run['site']}"
        desc += f", H from {run['borrow_h_from']}" if run.get("borrow_h_from") else ""
        desc += f", remote {run['remote']}" if run.get("remote") else ""
        log(f"\n=== {name}: {desc}")
        try:
            main, borrowed, remote, rates = _resolve_run(cfg, run, station_cache, metadata_source)
        except Exception as e:  # noqa: BLE001 - report and continue with next run
            log(f"  ERROR: {e}")
            summary.append((name, "-", f"failed: {e}"))
            continue

        for st in {s.name: s for s in (main, borrowed, remote) if s}.values():
            log(f"  {st.name}: {os.path.basename(st.recording_path)}, "
                f"metadata {os.path.basename(st.metadata_file)}, fw {st.firmware}, "
                f"channels {st.available_tags()}, rates {st.sampling_rates()}")
            for w in st.warnings:
                log(f"  WARNING: {w}")
        log(f"  Sampling rates to process: {rates}")

        if dry_run:
            for rate in rates:
                try:
                    params = params_for(cfg, run, rate)
                    sources, warnings = stations_mod.plan_channels(
                        main, borrowed, remote, params["hz_source"])
                    _, _, serials = stations_mod.build_calibration(
                        project_dir, main, sources, params.get("coil_serials"))
                    inversions = stations_mod.resolve_inversions(
                        sources, params.get("invert_channels"))
                    chans = ", ".join(f"{s.component}<-{s.station.name}:{s.tag}" for s in sources)
                    inv = (", inverted " + ", ".join(f"{c} ({w})" for c, w in inversions.items())
                           if inversions else "")
                    stem, final, note = plan_output(params, name, main, borrowed, remote, rate)
                    log(f"  [{rate} Hz] {chans}; coil serials {serials}{inv}")
                    if params.get("max_period") is not None:
                        if params["fft_length"] != "auto":
                            raise ValueError("Both fft_length and max_period are set; "
                                             "set only one of them.")
                        fs_out = _final_fs(rate, params.get("decimation"))
                        parzen = (utils.get_parzen(fs_out) if params["parzen_radius"] == "auto"
                                  else float(params["parzen_radius"]))
                        length, period, _ = fft_length_for_max_period(
                            float(params["max_period"]), fs_out, parzen,
                            int(project_setup["frequencies_per_decade"]))
                        log(f"  [{rate} Hz] max_period {params['max_period']:g} s -> fft_length "
                            f"{length} at {fs_out:g} Hz (longest period {period:.1f} s; needs at "
                            f"least {length} samples per run)")
                    if final is None:
                        log(f"  [{rate} Hz] output: would skip ({note})")
                    else:
                        log(f"  [{rate} Hz] output: {final}.edi" + (f" ({note})" if note else ""))
                    for w in warnings:
                        log(f"  WARNING: {w}")
                    summary.append((name, rate, "ok (dry run)" if final else
                                    f"would skip: {note}"))
                except Exception as e:  # noqa: BLE001
                    log(f"  [{rate} Hz] ERROR: {e}")
                    summary.append((name, rate, f"failed: {e}"))
            continue

        run_log = {
            "run": name, "config": os.path.abspath(config_path),
            "processed": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stations": {
                role: None if st is None else {
                    "site": st.name, "recording": os.path.basename(st.recording_path),
                    "metadata_file": os.path.basename(st.metadata_file),
                    "firmware": st.firmware, "warnings": st.warnings}
                for role, st in (("main", main), ("borrowed_h", borrowed), ("remote", remote))},
            "results": [],
        }
        for rate in rates:
            log(f"\n  --- {name} @ {rate} Hz")
            t0 = time.time()
            try:
                params = params_for(cfg, run, rate)
                stem, final, note = plan_output(params, name, main, borrowed, remote, rate)
                if final is None:
                    log(f"  Skipped: {note} (if_exists: skip)")
                    run_log["results"].append({"sampling_rate": rate, "skipped": note})
                    summary.append((name, rate, f"skipped: {note}"))
                    continue
                if note:
                    log(f"  NOTE: {note}")
                record = process_rate(project_dir, project_setup, output_dir, name, main,
                                      borrowed, remote, rate, params, log, final)
                if note:
                    record["output_note"] = note
                record["config_parameters"] = params
                record["elapsed_s"] = round(time.time() - t0, 1)
                run_log["results"].append(record)
                summary.append((name, rate, f"ok -> {os.path.basename(record['edi'])}"))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                log(f"  ERROR at {rate} Hz: {e}")
                run_log["results"].append({"sampling_rate": rate, "error": str(e)})
                summary.append((name, rate, f"failed: {e}"))

        if not any("skipped" not in r for r in run_log["results"]):
            log("  Nothing processed; no processing log written.")
            continue
        os.makedirs(output_dir, exist_ok=True)
        log_stem = output_name("{name}{h_suffix}{r_suffix}", name, main.name, 0,
                               borrowed.name if borrowed else None,
                               remote.name if remote else None)
        # A log is only overwritten in overwrite mode; otherwise (and when several runs in
        # this batch share the same name) it gets _run_<n>, like the outputs.
        log_mode = if_exists or params_for(cfg, run, None).get("if_exists") or "rename"
        log_stem, _ = resolve_existing(output_dir, log_stem,
                                       "overwrite" if log_mode == "overwrite" else "rename",
                                       reserved, is_log=True)
        reserved.add(log_stem)
        log_path = _log_file(output_dir, log_stem)
        with open(log_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(_plain(run_log), f, sort_keys=False)
        log(f"  Processing log: {log_path}")

    log("\n=== Summary")
    for name, rate, status in summary:
        log(f"  {name:20s} {str(rate):>6s}  {status}")
    return 1 if any(s.startswith("failed") for _, _, s in summary) else 0


def _plain(obj):
    """Make an object safe for yaml.safe_dump."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def main(argv: Optional[List[str]] = None, prog: str = "sigmt-batch") -> None:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Batch-process Phoenix MTU-5C data with SigMT from a YAML config.")
    parser.add_argument("config", help="Path to the batch config YAML file.")
    parser.add_argument("--only", nargs="+", metavar="NAME",
                        help="Process only these runs (by name or site), even if run: false.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check stations, channels, sampling rates and calibration files "
                             "without processing.")
    parser.add_argument("--if-exists", choices=IF_EXISTS_MODES,
                        help="What to do when an output file already exists, for every run "
                             "(overrides if_exists in the config): rename (append _run_<n>), "
                             "overwrite, or skip.")
    args = parser.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")  # never open plot windows in batch mode

    try:
        sys.exit(run_batch(args.config, only=args.only, dry_run=args.dry_run,
                           if_exists=args.if_exists))
    except ConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
