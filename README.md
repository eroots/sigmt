[![PyPI version](https://img.shields.io/pypi/v/sigmt)](https://pypi.org/project/sigmt/)

# SigMT: An open-source Python package for magnetotelluric data processing

SigMT is an open-source Python package developed for the processing of magnetotelluric (MT) time series data to estimate MT impedance and tipper responses. The package enables data processing with minimal manual intervention by utilizing a Mahalanobis distance–based data selection tool. Final estimation is performed using a robust statistical approach. In addition, SigMT includes noise rejection tools such as coherency thresholding and polarization direction analysis to enhance the reliability of the estimated MT responses. 

The package currently supports Metronix and Phoenix (MTU-5C) time series formats through a graphical user interface. Phoenix data can also be batch processed from a configuration file, including stations that borrow magnetic channels from another station (see the [Batch processing guide](#batch-processing-guide-phoenix-mtu-5c)).

## How to install?

Open anaconda prompt and type:

```
pip install sigmt
```

After installation, type:

```
sigmt
```

## Usage
* <a href="https://ajithabh.com/projects/sigmt/sigmt_metronix_user_guide.html" target="_blank">Read Metronix User Guide</a>
* <a href="https://ajithabh.com/projects/sigmt/sigmt_phoenix_user_guide.html" target="_blank">Read Phoenix User Guide</a>

## Command-line usage

```
sigmt                       # launch the GUI
sigmt --help                # list all commands and options
sigmt batch runs.yaml       # batch processing (same as sigmt-batch)
sigmt config PROJECT_DIR    # generate a batch config (same as sigmt-batch-config)
```

## Batch processing guide (Phoenix MTU-5C)

Phoenix projects can be processed without the GUI: a YAML config file lists the
stations to process (*runs*) and the processing parameters, and `sigmt batch` processes
every run, writing one EDI per sampling rate. The processing itself is exactly the one
the GUI performs (decimation, band averaging, coherency / polarization-direction data
selection, Mahalanobis distance selection, robust estimation); batch mode only replaces
the button clicks, and adds:

- **Station combinations**: borrow horizontal magnetics (Hx/Hy) from another station for
  sites that recorded only E (or E + Hz), optionally together with a remote reference.
- **Batch runs** over all stations, with a run on/off flag so the same config can be kept
  and re-used.
- **Per-sampling-rate settings**, automatic FFT length from a requested maximum period,
  channel polarity correction, and controlled output naming / overwriting.

Contents:
[Installation](#installation) ·
[Project folder](#project-folder) ·
[Workflow](#workflow) ·
[Config file reference](#config-file-reference) ·
[Station combinations](#station-combinations) ·
[Time alignment](#time-alignment) ·
[Channel polarity](#channel-polarity) ·
[FFT length and longest period](#fft-length-and-longest-period) ·
[Outputs](#outputs) ·
[Command reference](#command-reference) ·
[The GUI](#the-gui) ·
[Troubleshooting](#troubleshooting)

### Installation

The batch tools are part of this repository (they are not in the PyPI release). Install
from a clone, preferably into its own conda environment so it stays separate from a
`pip install sigmt` installation:

```
conda create -n sigmt-dev python
conda activate sigmt-dev
git clone <this repository> sigmt
cd sigmt
pip install -e .
```

`pip install -e .` (editable) means the environment always runs the code that is checked
out in the clone. It provides three commands: `sigmt` (GUI and sub-commands),
`sigmt-batch` and `sigmt-batch-config`. Close any running SigMT GUI before re-installing
on Windows, otherwise `sigmt.exe` is locked and the installation fails.

### Project folder

Batch mode uses a normal SigMT Phoenix project (create one in the GUI with
*File → Create a Project*):

```
<project>/
  project_setup/setup.yaml      project settings (processing mode, notch frequency,
                                frequencies per decade, ...) - written by the GUI
  time_series/
    <site>/                     one folder per station
      <serial>_<YYYY-MM-DD-HHMMSS>/       recording folder
        0/ 1/ 2/ 3/ 4/          channel folders with *.td_24k, *.td_150, ... files
        recmeta.json            receiver metadata
        empower_recmeta.json    metadata edited in EMpower (optional, preferred)
  calibration_files/
    <coil serial>.json          Phoenix coil calibration, one per coil
  edi/                          default output folder
```

- If a site contains more than one recording folder, the largest one is used and a
  warning is printed and logged.
- `empower_recmeta.json` is preferred when present because it holds the coil serials,
  E-line lengths and polarity flags as edited in EMpower (the receiver's `recmeta.json`
  often has placeholder values such as coil serial 0 or 50 m dipoles). See
  `metadata_source` below.
- Every coil that is used (including borrowed and remote-reference coils) needs its
  calibration file `<serial>.json` in `calibration_files/`.

### Workflow

**1. Generate a starting config** from the project folder:

```
sigmt config C:/path/to/project
```

This writes `C:/path/to/project/sigmt_batch_config.yaml` with every option at its default
value and one run per station. Stations without Hx/Hy are set to borrow them from the
nearest station that overlaps in time and has compatible firmware; for every station the
overlapping stations are listed (nearest first, with distance and hours of overlap) as
remote-reference candidates. Stations that cannot be set up (unreadable metadata, missing
calibration files, nothing to borrow from) are written with `run: false` and the reason as
a comment. Use `-o other.yaml` to write elsewhere and `--overwrite` to replace an existing
file.

**2. Edit the config**: choose remote references, adjust parameters, and switch off
runs you do not want.

**3. Check it with a dry run**, which reads metadata and calibration files but no time
series:

```
sigmt batch C:/path/to/project/sigmt_batch_config.yaml --dry-run
```

For each run and sampling rate it shows which station and channel each processing
channel comes from, the coil serials, inverted channels, the FFT length `max_period`
selects, and the output file name (or that it would be skipped).

**4. Process**:

```
sigmt batch C:/path/to/project/sigmt_batch_config.yaml
```

Each run and sampling rate is processed in turn; a failure is reported and the batch
continues with the next one. A summary is printed at the end (exit code 1 if anything
failed, 2 for an invalid config). To process only some stations:

```
sigmt batch runs.yaml --only abc1 abc4
```

`--only` processes the named runs (by run name or site) even if they are marked
`run: false`.

**5. Merge** the per-sampling-rate EDIs of each station with the EDI merger
(GUI: *EDI Operations → Open EDI merger*) and remove bad points.

**6. Mark finished runs** with `run: false` so they are not processed again.

### Config file reference

A config has five top-level keys:

```yaml
project_dir: C:/path/to/project   # required
output_dir: null                  # null = <project_dir>/edi
metadata_source: auto             # auto / empower / recmeta
defaults:                         # processing parameters for all runs
  ...
runs:                             # one entry per station combination
  - site: abc1
  ...
```

`metadata_source` selects the metadata file per station: `auto` uses
`empower_recmeta.json` if present, otherwise `recmeta.json`; `empower` and `recmeta` force
one of them.

#### Runs

```yaml
runs:
  - site: abc1             # main station: E channels, Hz if recorded, EDI location
    name: abc1             # optional name for outputs and inside the EDI (default: site)
    borrow_h_from: abc2    # optional: take Hx/Hy (and their coils) from this station
    remote: abc3           # optional: remote reference (uses its own Hx/Hy coils)
    run: true              # false = skip this run
    # any processing parameter (below) to override the defaults for this run
    per_rate:              # optional: overrides for single sampling rates
      24000:
        decimation: 3
```

The same site can appear in several runs (e.g. with different remotes or settings); give
them different `name`s or rely on the default output names, which include the borrowed and
remote stations.

#### Processing parameters

These can be set under `defaults`, in a run, or under `per_rate` (all except
`sampling_rates`). Defaults are the values the GUI pre-fills.

| Parameter | Default | Description |
|---|---|---|
| `sampling_rates` | `all` | Recorded rates to process: `all` (every rate present in all stations of the run) or a list, e.g. `[24000, 150]`. |
| `notch` | `false` | Notch filter on/off. |
| `notch_frequency` | `null` | Notch frequency in Hz; `null` = from project setup. |
| `decimation` | `null` | `null`, a factor (e.g. `5`) or a list of factors applied one after another (`[5, 5]` = 25). Applies to every rate of the run; use `per_rate` to decimate only one rate. |
| `fft_length` | `auto` | `auto` (as in the GUI) or a power of 2. |
| `max_period` | `null` | Longest period (s) to estimate; selects the FFT length. Use with `fft_length: auto`. See [below](#fft-length-and-longest-period). |
| `parzen_radius` | `auto` | Parzen window radius; `auto` = 0.25 for fs ≥ 512 Hz, otherwise 0.4. |
| `md_threshold` | `1.5` | Mahalanobis distance threshold. |
| `processing_mode` | `null` | `null` = from project setup, or `MT + Tipper` / `MT Only`. Switches to `MT Only` automatically if no Hz is in use. |
| `coherency_threshold` | `null` | `null`, a number (threshold with 20 % minimum data, e.g. `0.9`) or `{threshold: 0.9, min_percent: 20}`. |
| `pd_threshold` | `null` | `null` or `{component: Electric, min: -10, max: 10}` (component `Electric` or `Magnetic`). |
| `hz_source` | `auto` | Where Hz comes from: `auto` (main site if recorded, otherwise none), `main`, `borrowed`, `none`. |
| `coil_serials` | `null` | Override coil serials, e.g. `{hx: 1506, hy: 1504}` (keys `hx hy hz rx ry`). |
| `segment_time_offsets` | `null` | Segmented data only: shift a station's burst timestamps, e.g. `{abc2: -1}`. See [Time alignment](#time-alignment). |
| `invert_channels` | `null` | `null` = follow metadata `polInv`; a list = invert exactly these channels; `[]` = none. See [Channel polarity](#channel-polarity). |
| `save_plots` | `false` | Save apparent resistivity/phase, tipper and coherency plots as PNG. |
| `output_name` | `null` | File name template; see [Outputs](#outputs). |
| `if_exists` | `rename` | When an output exists: `rename`, `overwrite` or `skip`; see [Outputs](#outputs). |

All values are checked when the config is loaded (unknown keys, wrong types, invalid
names), so mistakes are reported before any data are read.

#### Which value applies

For each run and sampling rate, settings are combined in this order, later ones winning:

1. `defaults`
2. `defaults.per_rate[rate]`
3. the run's own settings
4. the run's `per_rate[rate]`

- Overrides are per parameter: a run inherits everything it does not set.
- Writing `null` in a run *is* an override (e.g. `coherency_threshold: null` switches off a
  threshold set in `defaults`); leave the key out to inherit.
- Settings with sub-values (`coherency_threshold`, `pd_threshold`, `coil_serials`,
  `segment_time_offsets`) are replaced as a whole, not merged.
- `per_rate` keys are the **recorded** sampling rates (e.g. `150`, `24000`), before any
  decimation.
- The settings actually used are recorded per rate in the processing log
  (`config_parameters`).

Example:

```yaml
defaults:
  notch: true
  notch_frequency: 60
  coherency_threshold: 0.9
  per_rate:
    150:
      decimation: 5          # 150 Hz -> 30 Hz
      max_period: 100        # pick the FFT length for periods up to ~100 s
    24000:
      decimation: 3          # 24 kHz -> 8 kHz
runs:
  - site: abc1
  - site: abc2
    borrow_h_from: abc1
    per_rate:
      24000:
        segment_time_offsets: {abc1: -1}
  - site: abc3
    remote: abc1
    run: false               # already processed
```

[examples/phoenix_batch_example.yaml](examples/phoenix_batch_example.yaml) documents every
option with comments.

### Station combinations

Each run combines up to three stations:

| Channels | Taken from | Calibration |
|---|---|---|
| Ex, Ey | main `site` | E-line lengths from the main site's metadata |
| Hx, Hy | `borrow_h_from` if set, otherwise main site | coils of the station that recorded them |
| Hz | `hz_source` (default: main site if recorded) | coil of the station that recorded it |
| Rx, Ry | `remote` | the remote station's own Hx/Hy coils |

- The EDI location (latitude, longitude, elevation) and start time come from the main site.
- If the main site has no Hz (and `hz_source` is `auto`), the run is processed as
  `MT Only`.
- All stations of a run must be on the same side of Phoenix firmware v2.0 (both below or
  both v2.0+), as in the GUI's remote-reference check.
- Sampling rates offered are those present in every station of the run.

### Time alignment

Data from all stations of a run are aligned before processing:

- **Continuous data** (150 Hz and below) are trimmed to the time span common to all
  stations, using the time stamps of the data files.
- **Segmented data** (24 kHz bursts and other rates above 150 Hz) keep only bursts whose
  time stamp exists, with equal length, in every station.

Different Phoenix firmware versions can label the same burst with time stamps 1 s apart.
If no bursts match, the error message suggests the shift that would make them match, e.g.

```
No segment timestamps are common to all stations. Hint: 3997 segments match if abc2's
timestamps are shifted by -1 s (segment_time_offsets: {abc2: -1}).
```

Add the suggested `segment_time_offsets` to that run (usually under `per_rate` for the
segmented rate) after checking that it is expected for your instruments. The shift is
applied to that station's time stamps before matching; it does not change the data.

### Channel polarity

- Channels marked as polarity-inverted (`polInv: true`) in a station's metadata
  (EMpower) are multiplied by -1 right after reading, before any processing. Each channel
  follows the flag of the station it comes from, so a borrowed coil uses its own
  station's setting.
- `invert_channels` overrides `polInv` completely: `[hx]` inverts exactly Hx (and nothing
  else, whatever `polInv` says), `[]` inverts nothing. Valid names:
  `ex ey hx hy hz rx ry`.
- Inverted channels are shown in dry runs and recorded in the processing log.

Inverting Hx, for example, changes the sign of Zxx, Zyx and Tzx.

### FFT length and longest period

All periods of one sampling rate are estimated from the same FFT windows. The longest
period is not the window length: a period is only estimated if its Parzen window spans at
least about 10 FFT bins, which gives roughly

```
longest period ≤ parzen_radius × fft_length / (5 × fs)
```

With the discrete table of target frequencies, the longest period actually estimated is
in practice about 1/15 of the window length (fft_length / fs) at a Parzen radius of 0.4,
and about 1/25 at 0.25.

- `fft_length: auto` uses the GUI's rule: for continuous data the longest window that
  still gives enough windows (capped at 65536); for segmented data the longest power of 2
  shorter than a burst.
- `max_period: <seconds>` picks the **shortest** FFT length whose longest estimated period
  reaches the requested period (keeping as many time windows as possible). FFT lengths are
  powers of 2, so the result can be up to about twice the requested period. If the data
  are too short, the longest possible FFT length is used with a warning giving the period
  reached. Do not set a numeric `fft_length` together with `max_period`.
- To reach longer periods, decimate further (e.g. `decimation: [5, 5]`) or use longer
  windows; both reduce the number of windows available to the robust estimation. A warning
  is given below 20 windows.
- The number of windows and the longest period estimated are printed and logged for every
  rate.

Example at 30 Hz (150 Hz decimated by 5), Parzen radius 0.4:

| fft_length | Window | Longest period |
|---|---|---|
| 32768 | 1092 s | 68 s |
| 65536 | 2185 s | 147 s |
| 131072 | 4369 s | 316 s |

A useful pattern is two runs per station with different `name`s, one with the default FFT
length for short periods and one with `max_period` for the long-period end, merged
afterwards in the EDI merger.

### Outputs

All outputs go to `output_dir` (default `<project_dir>/edi`).

| Output | Name |
|---|---|
| EDI | `<output name>.edi` |
| Plots (`save_plots: true`) | `plots/<output name>_app_res_phase.png`, `_tipper.png`, `_coherency.png` |
| Processing log, one per run | `<name>[_H-<borrow>][_R-<remote>]_processing_log.yaml` |

**Output name.** By default `<name>-<fs>Hz`, followed by `_H-<station>` when Hx/Hy are
borrowed and `_R-<station>` when a remote reference is used. `<fs>` is the sampling rate
after decimation:

```
abc1-150Hz.edi
abc1-150Hz_H-abc2.edi
abc1-150Hz_H-abc2_R-abc3.edi
abc1-30Hz_R-abc3.edi           (150 Hz decimated by 5)
```

`output_name` changes this with a template. Placeholders: `{name}`, `{site}`, `{fs}`,
`{borrow}`, `{remote}` (station names or empty), `{h_suffix}` (`_H-<borrow>` or empty),
`{r_suffix}` (`_R-<remote>` or empty). Example: `output_name: '{site}_{fs}Hz{r_suffix}'`
gives `abc1_150Hz_R-abc3.edi`. Two outputs with the same name in one batch are refused.

**Existing files** (`if_exists`, or `--if-exists` on the command line for all runs):

- `rename` (default): if `abc1-150Hz.edi` or its plots exist, write
  `abc1-150Hz_run_2.edi`, then `_run_3`, ... (one more than the highest existing number);
  its plots get the same suffix.
- `overwrite`: replace the existing files.
- `skip`: keep the existing files and do not process that run/rate.

Processing logs are only overwritten in `overwrite` mode; otherwise they are numbered the
same way.

**Processing log.** For every run: the stations, recording folders, metadata files and
firmware used, and per sampling rate the channel sources, coil serials, E-line lengths,
inverted channels, time overlap, number of windows, longest period, all processing
parameters, warnings and the output file.

### Command reference

```
sigmt batch CONFIG                     process every run with run: true
sigmt batch CONFIG --dry-run           check without processing
sigmt batch CONFIG --only NAME ...     process only these runs (even if run: false)
sigmt batch CONFIG --if-exists MODE    rename / overwrite / skip for all runs

sigmt config PROJECT                   write PROJECT/sigmt_batch_config.yaml
sigmt config PROJECT -o FILE           write to FILE
sigmt config PROJECT --overwrite       replace an existing file
sigmt config PROJECT --metadata-source auto|empower|recmeta
```

`sigmt-batch` and `sigmt-batch-config` are the same as `sigmt batch` and `sigmt config`.
`sigmt batch --help` and `sigmt config --help` list all options.

### The GUI

The Phoenix window offers the same station handling as batch mode, so both give
identical results for the same settings:

- **Borrow Hx/Hy from** next to the local and remote site selectors; the line below them
  shows which station and channel every processing channel comes from.
- **Metadata file** selector (as `metadata_source`).
- **Invert polarity** check boxes showing the `polInv` flags; tick *Set manually* to choose
  the inverted channels yourself (as `invert_channels`).
- If 24 kHz bursts do not match between stations, the GUI proposes the time stamp shift
  and asks before applying it.

### Troubleshooting

| Message | Cause and fix |
|---|---|
| `Config error: Unknown key(s) in ...` / `Invalid ... in ...` | A misspelt key or invalid value; the message names the place and the allowed values. |
| `No coil serial for <site> H1 ...` | The metadata has no coil serial. Use `metadata_source: auto`/`empower`, or set `coil_serials` for the run. |
| `Missing calibration file: .../calibration_files/<serial>.json` | Add the coil's calibration file. |
| `Station <site> has no usable H1 channel. Set 'borrow_h_from' ...` | The site recorded no Hx/Hy: borrow them from another station. |
| `No segment timestamps are common to all stations. Hint: ...` | Add the suggested `segment_time_offsets` (see [Time alignment](#time-alignment)). |
| `Firmware mismatch: ...` | The stations are on different sides of firmware v2.0 and cannot be combined. |
| `Sampling rate(s) [...] not available in all stations` | Remove the rate from `sampling_rates` or choose other stations. |
| `max_period ... cannot be reached` (warning) | The record is too short for that period: decimate further or accept the period reached. |
| `Only N time windows ...` (warning) | The FFT length is long for the amount of data; estimates may be poor. |
| `Both fft_length and max_period are set` | Keep `fft_length: auto` when using `max_period`. |

## How to cite?
If you use SigMT for publication, please cite the following paper:

Ajithabh, K.S., Patro, P.K., 2023. SigMT: An open-source Python package for magnetotelluric data processing. Computers & Geosciences, 171, 105270. https://doi.org/10.1016/j.cageo.2022.105270

## Issues
If you have any questions, feedback, or suggestions regarding SigMT, feel free to open an issue.

## Downloads
* <a href="https://cloud.geo-metronix.de/s/GcigJA3Zp8zTAif" target="_blank">Metronix Test Data Link</a>
  Download Northern_Mining.zip, use Sarıçam site in the ts folder.

## Contact details
* K. S. Ajithabh

  `Email:` ajithabhks@gmail.com


