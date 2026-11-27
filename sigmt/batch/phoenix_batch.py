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
from typing import Any, Dict, List, Optional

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
}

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
    _check_decimation(defaults.get("decimation"), "defaults")
    _check_invert_channels(defaults.get("invert_channels"), "defaults")
    for run in cfg["runs"]:
        _check_decimation(run.get("decimation"), f"run {run['site']}")
        _check_invert_channels(run.get("invert_channels"), f"run {run['site']}")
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
def _auto_fft_length(nsamples: int, file_type: str, decimated: bool) -> int:
    from sigmt.utils import utils
    if decimated:
        candidates = [v for v in FFT_VALUES if v <= nsamples]
    else:
        candidates = [v for v in FFT_VALUES if v < nsamples]
    if not candidates:
        raise ValueError(f"Only {nsamples} samples available; too few for any FFT length.")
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

    coh = params.get("coherency_threshold")
    if coh:
        channels = ["ex", "ey", "hz"] if processing_mode == "MT + Tipper" else ["ex", "ey"]
        dataset = pds.perform_coh_thresh(dataset, float(coh.get("threshold", 0.9)),
                                         float(coh.get("min_percent", 20)), channels)
        log(f"  Coherency threshold applied: {coh}")

    pd_cfg = params.get("pd_threshold")
    if pd_cfg:
        component = str(pd_cfg.get("component", "Electric")).capitalize()
        dataset = pds.perform_pd_selection(dataset, component, float(pd_cfg.get("min", -10)),
                                           float(pd_cfg.get("max", 10)))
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
) -> Dict[str, Any]:
    """Process one run at one sampling rate. Returns a record for the run log."""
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

    fft_length = params["fft_length"]
    fft_length = (_auto_fft_length(nsamples, file_type, bool(factors))
                  if fft_length == "auto" else int(fft_length))
    parzen = params["parzen_radius"]
    parzen = utils.get_parzen(fs) if parzen == "auto" else float(parzen)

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
        "frequencies_per_decade": int(project_setup["frequencies_per_decade"]),
        "lat": lat,
        "lon": lon,
        "elev": elev,
        "start_time": main.metadata["start"],
    }
    log(f"  fs={fs} Hz, samples/run={nsamples}, runs={len(time_series)}, fft={fft_length}, "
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
    fs_label = f"{fs:g}"
    file_name = f"{run_name}_{fs_label}Hz"
    os.makedirs(output_dir, exist_ok=True)
    edi_ops.save_edi(estimates, procinfo, run_setup, save_path=output_dir, file_name=file_name)
    edi_path = os.path.join(output_dir, f"edi_{file_name}.edi")
    log(f"  Saved {edi_path}")
    record["edi"] = edi_path

    if params.get("save_plots"):
        from sigmt.core import plots
        plot_dir = os.path.join(output_dir, "plots", file_name)
        os.makedirs(plot_dir, exist_ok=True)
        plots.plot_mt_app_res(estimates, procinfo, save_path=plot_dir)
        if processing_mode == "MT + Tipper":
            plots.plot_tipper(estimates, procinfo, save_path=plot_dir)
        plots.plot_coherency(estimates, procinfo, save_path=plot_dir)
        record["plots"] = plot_dir

    record["parameters"] = {k: (float(v) if isinstance(v, np.floating) else v)
                            for k, v in procinfo.items()}
    return record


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


def run_batch(config_path: str, only: Optional[List[str]] = None, dry_run: bool = False) -> int:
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
                    log(f"  [{rate} Hz] {chans}; coil serials {serials}{inv}")
                    for w in warnings:
                        log(f"  WARNING: {w}")
                    summary.append((name, rate, "ok (dry run)"))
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
                record = process_rate(project_dir, project_setup, output_dir, name, main,
                                      borrowed, remote, rate, params, log)
                record["config_parameters"] = params
                record["elapsed_s"] = round(time.time() - t0, 1)
                run_log["results"].append(record)
                summary.append((name, rate, f"ok -> {os.path.basename(record['edi'])}"))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                log(f"  ERROR at {rate} Hz: {e}")
                run_log["results"].append({"sampling_rate": rate, "error": str(e)})
                summary.append((name, rate, f"failed: {e}"))

        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, f"{name}_processing_log.yaml")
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
    args = parser.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")  # never open plot windows in batch mode

    try:
        sys.exit(run_batch(args.config, only=args.only, dry_run=args.dry_run))
    except ConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
