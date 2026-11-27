[![PyPI version](https://img.shields.io/pypi/v/sigmt)](https://pypi.org/project/sigmt/)

# SigMT: An open-source Python package for magnetotelluric data processing

SigMT is an open-source Python package developed for the processing of magnetotelluric (MT) time series data to estimate MT impedance and tipper responses. The package enables data processing with minimal manual intervention by utilizing a Mahalanobis distance–based data selection tool. Final estimation is performed using a robust statistical approach. In addition, SigMT includes noise rejection tools such as coherency thresholding and polarization direction analysis to enhance the reliability of the estimated MT responses. 

The package currently supports Metronix and Phoenix (MTU-5C) time series formats through a graphical user interface.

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

## Batch processing (Phoenix)

Phoenix MTU-5C projects can be processed without the GUI from a YAML config.
A starting config with one run per station can be generated from the project folder:

```
sigmt-batch-config C:/path/to/project    # writes <project>/sigmt_batch_config.yaml
```

Stations without Hx/Hy are set to borrow them from the nearest station that overlaps in
time; overlapping stations are listed as comments to help choose remote references.
Then:

```
sigmt-batch my_runs.yaml             # process every run marked run: true
sigmt-batch my_runs.yaml --dry-run   # check stations, channels and calibration files only
sigmt-batch my_runs.yaml --only SITE # process just one run (even if marked run: false)
```

Each run names a main site and, optionally, a station to borrow horizontal
magnetics (Hx/Hy) from and a remote-reference station. E-line lengths come from
the main site; every magnetic channel is calibrated with the coil that recorded
it. Channels marked as polarity-inverted (`polInv`) in the metadata are flipped
automatically; `invert_channels` sets the inverted channels explicitly instead. One EDI is written per sampling rate, named
`<site>-<fs>Hz[_H-<borrowed H site>][_R-<remote site>].edi` (e.g. `abc1-150Hz_H-abc2_R-abc3.edi`;
change it with `output_name`), together with a processing log. Existing outputs are kept:
by default a re-run writes `..._run_2`, `..._run_3` (set `if_exists` to `overwrite` or
`skip`, or use `--if-exists`). Instead of an FFT length, `max_period` can give the longest
period to estimate (in seconds) and the FFT length is chosen to reach it. See
[examples/phoenix_batch_example.yaml](examples/phoenix_batch_example.yaml) for all options.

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


