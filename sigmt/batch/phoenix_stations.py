"""
Station handling for headless Phoenix MTU-5C processing.

This module assembles the channel dictionary that ``BandAveraging`` expects
(``ex, ey, hx, hy, hz, rx, ry``) from one or more stations:

* the **main** station supplies the electric channels (and Hz when it has one),
* an optional **borrowed-H** station supplies Hx/Hy (and Hz if requested),
* an optional **remote** station supplies Rx/Ry.

Each channel keeps the calibration of the station/coil it was recorded with:
E-line lengths come from the main station, coil calibrations come from the
station whose coil recorded that channel.

Nothing in here changes the processing itself; it only decides where each
channel's data and calibration come from, and time-aligns the stations.
"""

import json
import os
import pathlib
import re
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sigmt.utils.phoenix import phoenix_utils

RECORDING_PATTERN = re.compile(r"^\d+_\d{4}-\d{2}-\d{2}-\d{6}(?:_.+)?$")

# Phoenix channel tag -> SigMT component name
TAG_TO_COMPONENT = {"E1": "ex", "E2": "ey", "H1": "hx", "H2": "hy", "H3": "hz"}

METADATA_FILES = {
    "empower": "empower_recmeta.json",
    "recmeta": "recmeta.json",
}


def _folder_size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def select_recording(site_path: str) -> Tuple[str, List[str]]:
    """
    Pick the recording folder to use for a site.

    If there is more than one recording folder, the largest one (total size on
    disk) is used and a warning is returned.

    :return: (recording_path, warnings)
    """
    if not os.path.isdir(site_path):
        raise FileNotFoundError(f"Site folder not found: {site_path}")

    recordings = sorted(
        entry for entry in os.listdir(site_path)
        if os.path.isdir(os.path.join(site_path, entry)) and RECORDING_PATTERN.match(entry)
    )
    if not recordings:
        raise FileNotFoundError(f"No Phoenix recording folder found in {site_path}")

    warnings = []
    if len(recordings) == 1:
        return os.path.join(site_path, recordings[0]), warnings

    sizes = {rec: _folder_size(os.path.join(site_path, rec)) for rec in recordings}
    chosen = max(sizes, key=sizes.get)
    listing = ", ".join(f"{rec} ({sizes[rec] / 1e9:.2f} GB)" for rec in recordings)
    warnings.append(
        f"{os.path.basename(site_path)}: {len(recordings)} recording folders found "
        f"[{listing}]. Using the largest: {chosen}."
    )
    return os.path.join(site_path, chosen), warnings


@dataclass
class PhoenixStation:
    """
    One Phoenix station (site folder) and the recording/metadata chosen for it.
    """
    name: str
    recording_path: str
    metadata_file: str
    metadata: Dict[str, Any]
    channel_map: Dict[str, int]
    warnings: List[str] = field(default_factory=list)

    @classmethod
    def load(cls, project_dir: str, name: str, metadata_source: str = "auto") -> "PhoenixStation":
        """
        :param metadata_source: 'auto' (empower_recmeta.json if present, else recmeta.json),
                                'empower' or 'recmeta'.
        """
        site_path = os.path.join(project_dir, "time_series", name)
        recording_path, warnings = select_recording(site_path)

        if metadata_source == "auto":
            candidates = [METADATA_FILES["empower"], METADATA_FILES["recmeta"]]
        elif metadata_source in METADATA_FILES:
            candidates = [METADATA_FILES[metadata_source]]
        else:
            raise ValueError(
                f"metadata_source must be 'auto', 'empower' or 'recmeta', got {metadata_source!r}")

        metadata_file = next(
            (os.path.join(recording_path, c) for c in candidates
             if os.path.isfile(os.path.join(recording_path, c))),
            None)
        if metadata_file is None:
            raise FileNotFoundError(f"None of {candidates} found in {recording_path}")

        with open(metadata_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        channel_map = {ch["tag"]: ch["idx"] for ch in metadata["channel_map"]["mapping"]}
        return cls(name=name, recording_path=recording_path, metadata_file=metadata_file,
                   metadata=metadata, channel_map=channel_map, warnings=warnings)

    # ------------------------------------------------------------------
    def _chan_config(self, tag: str) -> Optional[Dict[str, Any]]:
        idx = self.channel_map.get(tag)
        if idx is None:
            return None
        try:
            return self.metadata["chconfig"]["chans"][idx]
        except (KeyError, IndexError, TypeError):
            return None

    def has_channel(self, tag: str) -> bool:
        """
        A channel is available if it is switched on in the metadata and its
        data folder exists and contains time series files.
        """
        cfg = self._chan_config(tag)
        if cfg is None or not cfg.get("on", 1):
            return False
        folder = os.path.join(self.recording_path, str(self.channel_map[tag]))
        return os.path.isdir(folder) and any(
            name.rpartition(".")[2].startswith("td") for name in os.listdir(folder))

    def available_tags(self) -> List[str]:
        return [tag for tag in TAG_TO_COMPONENT if self.has_channel(tag)]

    def polarity_inverted(self, tag: str) -> bool:
        """True if the metadata marks this channel as polarity-inverted (EMpower 'polInv')."""
        cfg = self._chan_config(tag)
        return bool(cfg.get("polInv", False)) if cfg else False

    def coil_serial(self, tag: str) -> str:
        cfg = self._chan_config(tag)
        serial = None if cfg is None else cfg.get("serial")
        return str(serial) if serial not in (None, "", 0, "0") else ""

    def sampling_rates(self) -> List[int]:
        return sorted(int(v) for v in
                      phoenix_utils.get_sampling_rate_list(recording_path=self.recording_path))

    @property
    def firmware(self) -> Optional[str]:
        return self.metadata.get("sw_version")

    def location(self) -> Tuple[float, float, float]:
        timing = self.metadata["timing"]
        return timing["gps_lat"], timing["gps_lon"], timing["gps_alt"]


@dataclass
class ChannelSource:
    """Where one SigMT component comes from."""
    component: str  # SigMT name used in the processing: ex, ey, hx, hy, hz, rx, ry
    station: PhoenixStation
    tag: str        # Phoenix tag in that station: E1, E2, H1, H2, H3


def plan_channels(
        main: PhoenixStation,
        borrowed_h: Optional[PhoenixStation],
        remote: Optional[PhoenixStation],
        hz_source: str = "auto",
) -> Tuple[List[ChannelSource], List[str]]:
    """
    Decide which station each processing channel is taken from.

    :param hz_source: 'auto' (main station's Hz if recorded, otherwise none),
                      'main', 'borrowed' or 'none'.
    :return: (channel sources, warnings)
    """
    warnings = []
    sources = []

    for tag in ("E1", "E2"):
        if not main.has_channel(tag):
            raise ValueError(f"Main station {main.name} has no usable {tag} channel.")
        sources.append(ChannelSource(TAG_TO_COMPONENT[tag], main, tag))

    h_station = borrowed_h if borrowed_h is not None else main
    for tag in ("H1", "H2"):
        if not h_station.has_channel(tag):
            hint = "" if borrowed_h is not None else " Set 'borrow_h_from' to use another station's coils."
            raise ValueError(f"Station {h_station.name} has no usable {tag} channel.{hint}")
        sources.append(ChannelSource(TAG_TO_COMPONENT[tag], h_station, tag))
    if borrowed_h is not None:
        for tag in ("H1", "H2"):
            if main.has_channel(tag):
                warnings.append(
                    f"Main station {main.name} has its own {tag}, but {tag} is borrowed "
                    f"from {borrowed_h.name} as configured.")

    if hz_source not in ("auto", "main", "borrowed", "none"):
        raise ValueError(f"hz_source must be auto/main/borrowed/none, got {hz_source!r}")
    if hz_source in ("auto", "main"):
        if main.has_channel("H3"):
            sources.append(ChannelSource("hz", main, "H3"))
        elif hz_source == "main":
            raise ValueError(f"hz_source is 'main' but {main.name} has no usable H3 channel.")
    elif hz_source == "borrowed":
        if borrowed_h is None:
            raise ValueError("hz_source is 'borrowed' but no 'borrow_h_from' station is set.")
        if not borrowed_h.has_channel("H3"):
            raise ValueError(f"hz_source is 'borrowed' but {borrowed_h.name} has no usable H3.")
        sources.append(ChannelSource("hz", borrowed_h, "H3"))

    if remote is not None:
        for tag, comp in (("H1", "rx"), ("H2", "ry")):
            if not remote.has_channel(tag):
                raise ValueError(f"Remote station {remote.name} has no usable {tag} channel.")
            sources.append(ChannelSource(comp, remote, tag))

    return sources, warnings


COMPONENTS = ("ex", "ey", "hx", "hy", "hz", "rx", "ry")


def resolve_inversions(
        sources: List[ChannelSource],
        invert_channels: Optional[List[str]] = None,
) -> Dict[str, str]:
    """
    Decide which channels get their polarity flipped (multiplied by -1).

    :param invert_channels: None -> follow each channel's 'polInv' flag in the metadata of
                            the station it comes from. A list (possibly empty) -> exactly these
                            components are inverted and 'polInv' is ignored.
    :return: {component: reason} for every channel to invert; reason is 'polInv' or 'manual'.
    """
    in_use = {src.component for src in sources}
    if invert_channels is None:
        return {src.component: "polInv" for src in sources
                if src.station.polarity_inverted(src.tag)}

    unknown = [c for c in invert_channels if c not in COMPONENTS]
    if unknown:
        raise ValueError(f"invert_channels has unknown channel(s) {unknown}; "
                         f"valid: {list(COMPONENTS)}")
    unused = [c for c in invert_channels if c not in in_use]
    if unused:
        raise ValueError(f"invert_channels lists {unused}, which are not used in this run "
                         f"(channels in use: {sorted(in_use)})")
    return {c: "manual" for c in invert_channels}


def apply_inversions(time_series: Dict[str, Dict[str, np.ndarray]], inversions: Dict[str, str]) -> None:
    """Multiply the given components by -1 in every run (in place)."""
    for run in time_series.values():
        for comp in inversions:
            if comp in run:
                run[comp] = -run[comp]


def check_firmware(stations: List[PhoenixStation]) -> None:
    """All stations must be on the same side of firmware v2.0 (timing changed there)."""
    base = stations[0]
    for other in stations[1:]:
        if base.firmware and other.firmware and not phoenix_utils.is_firmware_compatible(
                base.firmware, other.firmware):
            raise ValueError(
                f"Firmware mismatch: {base.name} is {base.firmware}, {other.name} is "
                f"{other.firmware}. Stations must all be below v2.0 or all v2.0+.")


def _group_by_station(sources: List[ChannelSource]) -> Dict[str, Tuple[PhoenixStation, Dict[str, str]]]:
    """station name -> (station, {tag: component})"""
    groups: Dict[str, Tuple[PhoenixStation, Dict[str, str]]] = {}
    for src in sources:
        station, tags = groups.setdefault(src.station.name, (src.station, {}))
        tags[src.tag] = src.component
    return groups


def read_continuous(
        sources: List[ChannelSource],
        sampling_rate: int,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], str]:
    """
    Read decimated-continuous data from every station involved and trim all of
    them to their common time span.

    :return: ({'run0': {component: array}}, description of overlap)
    """
    extension = phoenix_utils.sampling_rate_to_extension(sampling_rate)
    per_station = []
    for station, tags in _group_by_station(sources).values():
        sub_map = {tag: station.channel_map[tag] for tag in tags}
        ts, timestamp = phoenix_utils.read_decimated_continuous_data(
            recording_path=station.recording_path,
            channel_map=sub_map,
            file_extension=extension,
        )
        data = {tags[tag]: ts["run0"][TAG_TO_COMPONENT[tag]] for tag in tags}
        per_station.append((station.name, data, timestamp))

    if len(per_station) == 1:
        name, data, _ = per_station[0]
        n = min(len(v) for v in data.values())
        return {"run0": {k: v[:n] for k, v in data.items()}}, f"single station ({n} samples)"

    starts = [t for _, _, t in per_station]
    ends = [t + timedelta(seconds=min(len(v) for v in d.values()) / sampling_rate)
            for _, d, t in per_station]
    overlap_start, overlap_end = max(starts), min(ends)
    overlap_n = int(round((overlap_end - overlap_start).total_seconds() * sampling_rate))
    if overlap_n <= 0:
        raise ValueError("Stations do not overlap in time at this sampling rate.")

    merged = {}
    for (name, data, start) in per_station:
        i0 = int(round((overlap_start - start).total_seconds() * sampling_rate))
        for comp, arr in data.items():
            trimmed = arr[i0:i0 + overlap_n]
            if len(trimmed) != overlap_n:
                raise ValueError(
                    f"{name}/{comp}: only {len(trimmed)} of {overlap_n} overlapping samples available.")
            merged[comp] = trimmed

    desc = (f"{overlap_start:%Y-%m-%d %H:%M:%S} to {overlap_end:%Y-%m-%d %H:%M:%S} UTC "
            f"({overlap_n} samples)")
    return {"run0": merged}, desc


class NoCommonSegmentsError(ValueError):
    """
    Raised when no segment timestamps are shared by all stations.

    ``suggested_offsets`` maps station name -> whole-second shift (to add to that
    station's timestamps) that would make the most segments match, and
    ``suggested_matches`` gives how many segments would then match.
    """

    def __init__(self, message: str, suggested_offsets: Dict[str, int],
                 suggested_matches: Dict[str, int]):
        super().__init__(message)
        self.suggested_offsets = suggested_offsets
        self.suggested_matches = suggested_matches


def _suggest_segment_offsets(per_station) -> Tuple[Dict[str, int], Dict[str, int]]:
    """For each non-main station, find the whole-second timestamp shift that matches most segments."""
    _, main_map = per_station[0]
    main_keys = set(main_map)
    offsets, matches = {}, {}
    for name, m in per_station[1:]:
        best = max(range(-5, 6), key=lambda s: len(main_keys & {k + s * 1000 for k in m}))
        n = len(main_keys & {k + best * 1000 for k in m})
        if best != 0 and n:
            offsets[name], matches[name] = best, n
    return offsets, matches


def read_segmented(
        sources: List[ChannelSource],
        sampling_rate: int,
        time_offsets: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], str]:
    """
    Read decimated-segmented data from every station involved and keep only
    segments whose timestamp exists (with equal length) in all stations.

    :param time_offsets: optional {station name: seconds} added to that station's
                         segment timestamps before matching. Different Phoenix firmware
                         versions can label the same burst with timestamps 1 s apart.
    :return: ({'run<n>': {component: array}}, description of overlap)
    """
    time_offsets = time_offsets or {}
    extension = phoenix_utils.sampling_rate_to_extension(sampling_rate)
    per_station = []
    for station, tags in _group_by_station(sources).values():
        sub_map = {tag: station.channel_map[tag] for tag in tags}
        ts = phoenix_utils.read_decimated_segmented_data(
            recording_path=station.recording_path,
            channel_map=sub_map,
            file_extension=extension,
        )
        tsmap = phoenix_utils.build_timestamp_map(ts, name=station.name)
        # Segment timestamps from the reader are in ms (seconds * 1000).
        shift = int(round(float(time_offsets.get(station.name, 0)) * 1000))
        renamed = {
            stamp + shift: {tags[tag]: run[TAG_TO_COMPONENT[tag]] for tag in tags
                    if TAG_TO_COMPONENT[tag] in run}
            for stamp, run in tsmap.items()
        }
        per_station.append((station.name, renamed))

    common = sorted(set.intersection(*(set(m) for _, m in per_station)))
    if not common:
        offsets, matches = _suggest_segment_offsets(per_station)
        hint = "; ".join(
            f"{matches[name]} segments match if {name}'s timestamps are shifted by {s:+d} s "
            f"(segment_time_offsets: {{{name}: {s}}})" for name, s in offsets.items())
        raise NoCommonSegmentsError(
            "No segment timestamps are common to all stations." + (f" Hint: {hint}." if hint else ""),
            offsets, matches)

    merged = {}
    skipped = 0
    for stamp in common:
        run = {}
        for _, m in per_station:
            run.update(m[stamp])
        lengths = {len(v) for v in run.values()}
        if len(lengths) != 1 or len(run) != len(sources):
            skipped += 1
            continue
        merged[f"run{len(merged)}"] = run

    if not merged:
        raise ValueError("No common segments with equal sample counts in all channels.")

    total = max(len(m) for _, m in per_station)
    desc = f"{len(merged)} common segments (of up to {total})"
    if any(time_offsets.get(name) for name, _ in per_station):
        desc += f", timestamp offsets applied: {time_offsets}"
    if skipped:
        desc += f", {skipped} skipped for unequal lengths/missing channels"
    return merged, desc


def _load_coil_calibration(cal_dir: pathlib.Path, serial: str) -> Any:
    """Same file layout/extraction as phoenix_utils.prepare_calibration_data_magnetic."""
    path = cal_dir / f"{serial}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing calibration file: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    try:
        return data["cal_data"][0]["chan_data"][0]
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"Unexpected calibration JSON structure in {path}.") from e


def build_calibration(
        project_dir: str,
        main: PhoenixStation,
        sources: List[ChannelSource],
        serial_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict, Dict, Dict[str, str]]:
    """
    Electric calibration (dipole lengths) from the main station, and magnetic
    calibration for every magnetic channel from the coil that recorded it.

    :param serial_overrides: optional {component: coil serial} to use instead of
                             the serial in the metadata (e.g. {'hx': 1506}).
    :return: (calibration_data_electric, calibration_data_magnetic, {component: serial})
    """
    serial_overrides = {k: str(v) for k, v in (serial_overrides or {}).items()}

    calibration_electric = phoenix_utils.prepare_calibration_data_electric(
        local_recmeta_data=main.metadata,
        channel_map=main.channel_map,
    )

    cal_dir = pathlib.Path(project_dir) / "calibration_files"
    calibration_magnetic: Dict[str, Any] = {"instrument": "phoenix"}
    serials = {}
    for src in sources:
        if src.tag.startswith("E"):
            continue
        serial = serial_overrides.get(src.component) or src.station.coil_serial(src.tag)
        if not serial:
            raise ValueError(
                f"No coil serial for {src.station.name} {src.tag} (used as {src.component}) in "
                f"{os.path.basename(src.station.metadata_file)}. Use metadata_source 'auto'/'empower' "
                f"or set coil_serials: {{{src.component}: <serial>}} for this run.")
        calibration_magnetic[src.component] = {
            "calibration_data": _load_coil_calibration(cal_dir, serial)}
        serials[src.component] = serial

    return calibration_electric, calibration_magnetic, serials
