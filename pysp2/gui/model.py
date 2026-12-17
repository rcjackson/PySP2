"""
Data-handling logic for the PySP2 GUI.

Nothing in this module imports tkinter, so it can be used and tested without
a display.
"""
import os
import warnings

import numpy as np
import xarray as xr

# Dataset kinds
WAVEFORM = 'waveform'      # raw/processed per-particle waveforms
PSD = 'psd'                # time-averaged size distributions
TABLE = 'table'            # per-particle table without waveforms (.dat)
TIMESERIES = 'timeseries'  # housekeeping and other time series

CHANNEL_NAMES = {
    0: 'SCHG ch0', 1: 'BBHG ch1', 2: 'NBHG ch2', 3: 'Split HG ch3',
    4: 'SCLG ch4', 5: 'BBLG ch5', 6: 'NBLG ch6', 7: 'Split LG ch7'}


def classify(ds):
    """Returns the kind of an SP2 dataset based on its content."""
    if 'event_index' in ds.dims and 'Data_ch0' in ds.variables:
        return WAVEFORM
    if 'num_bins' in ds.dims:
        return PSD
    if 'event_index' in ds.dims or 'index' in ds.dims:
        return TABLE
    return TIMESERIES


def primary_dim(ds):
    """The dimension that most 1-D variables of the dataset live on."""
    for d in ('event_index', 'time', 'index'):
        if d in ds.dims:
            return d
    counts = {}
    for v in ds.data_vars.values():
        if v.ndim == 1:
            counts[v.dims[0]] = counts.get(v.dims[0], 0) + 1
    if counts:
        return max(counts, key=counts.get)
    return next(iter(ds.dims), None)


def _is_plottable(da):
    return da.dtype.kind in 'iufbM'


def scalar_vars(ds, numeric_only=False):
    """
    Names of 1-D variables along the primary dimension (including coordinates
    such as ``time``). These are the variables that can be plotted against
    each other.
    """
    dim = primary_dim(ds)
    names = []
    for name, da in ds.variables.items():
        if da.ndim != 1 or da.dims[0] != dim:
            continue
        if not (da.dtype.kind in 'iufb' or (da.dtype.kind == 'M'
                                            and not numeric_only)):
            continue
        names.append(str(name))
    return names


def grid_vars(ds):
    """Names of 2-D (time, num_bins) variables of a size-distribution set."""
    return [str(n) for n, v in ds.data_vars.items()
            if v.ndim == 2 and v.dims[0] == 'time' and v.dims[1] == 'num_bins'
            and _is_plottable(v)]


def time_axis(ds):
    """
    Returns ``(label, values)`` for the horizontal axis of a time series: the
    dataset's time variable if there is one, otherwise the sample index.
    """
    dim = primary_dim(ds)
    for name in ('time',):
        if name in ds.variables and ds[name].ndim == 1 \
                and ds[name].dims[0] == dim \
                and ds[name].dtype.kind == 'M':
            return 'time', ds[name].values
    for name in ds.variables:
        da = ds[name]
        if da.ndim == 1 and da.dims[0] == dim and da.dtype.kind == 'M':
            return str(name), da.values
    return dim or 'index', np.arange(ds.sizes.get(dim, 0))


def label(ds, name):
    """``name [units]`` label for axes."""
    units = ds[name].attrs.get('units', '')
    return '%s [%s]' % (name, units) if units else str(name)


def values(ds, name):
    """The 1-D variable as a numpy array (float for numerics)."""
    da = ds[name]
    v = da.values
    if v.dtype.kind in 'iub':
        v = v.astype(float)
    return v


def event_table(ds, index):
    """
    All the scalar (per-event) values of one record as ``(name, text)`` pairs.
    """
    rows = []
    for name in scalar_vars(ds):
        v = ds[name].values[index]
        if isinstance(v, (np.floating, float)):
            text = '%.6g' % v
        else:
            text = str(v)
        rows.append((name, text))
    return rows


def variable_summary(ds, name):
    """Short statistics string for a variable."""
    da = ds[name]
    v = da.values
    if v.dtype.kind in 'iufb':
        v = v.astype(float)
        good = v[np.isfinite(v)]
        if good.size == 0:
            return '%s: no finite values (%d total)' % (name, v.size)
        return ('%s: min %.6g  max %.6g  mean %.6g  std %.6g  '
                'finite %d / %d' % (name, good.min(), good.max(),
                                    good.mean(), good.std(),
                                    good.size, v.size))
    if v.dtype.kind == 'M' and v.size:
        return '%s: %s  to  %s  (%d values)' % (
            name, np.nanmin(v), np.nanmax(v), v.size)
    return '%s: %s' % (name, da.dtype)


def record_filter(ds, name=None, vmin=None, vmax=None):
    """
    Indices of the records whose variable ``name`` lies within
    ``[vmin, vmax]``. With ``name`` of None every record is returned.
    """
    n = ds.sizes[primary_dim(ds)]
    if not name:
        return np.arange(n)
    v = values(ds, name)
    if v.dtype.kind == 'M':
        raise ValueError('Cannot filter on a time variable')
    mask = np.isfinite(v)
    if vmin is not None:
        mask &= v >= vmin
    if vmax is not None:
        mask &= v <= vmax
    return np.nonzero(mask)[0]


def has_fit(ds):
    return 'FtAmp_ch0' in ds.variables


class Session:
    """Holds the datasets and probe configuration that have been loaded."""

    def __init__(self):
        self.datasets = {}
        self.sources = {}  # name -> recipe that rebuilds the dataset
        self.config = None
        self.config_path = None
        self.calibration = None  # DMTGlobals loaded from a .cal file
        self.calibration_path = None
        self._listeners = []

    def subscribe(self, func):
        self._listeners.append(func)

    def _notify(self):
        for f in self._listeners:
            f()

    def names(self, kinds=None):
        return [n for n, ds in self.datasets.items()
                if kinds is None or classify(ds) in kinds]

    def add(self, name, ds, source=None):
        """
        Adds a dataset, making the name unique. Returns the final name.
        ``source`` is the recipe (see :func:`rebuild`) that recreates it.
        """
        base, i = name, 2
        while name in self.datasets:
            name = '%s (%d)' % (base, i)
            i += 1
        self.datasets[name] = ds
        if source is not None:
            self.sources[name] = source
        self._notify()
        return name

    def source_of(self, name):
        return self.sources.get(name)

    def remove(self, name):
        self.datasets.pop(name, None)
        self.sources.pop(name, None)
        self._notify()

    def remove_many(self, names):
        """Removes several datasets, notifying listeners once."""
        for name in names:
            self.datasets.pop(name, None)
            self.sources.pop(name, None)
        self._notify()

    def get(self, name):
        return self.datasets.get(name)

    def set_config(self, config, path=None):
        self.config = config
        self.config_path = path
        self._notify()

    def set_calibration(self, globals_, path=None):
        """Sets the calibration (None reverts to the DMT defaults)."""
        self.calibration = globals_
        self.calibration_path = path
        self._notify()

    def active_calibration(self):
        """The calibration to process with, never None."""
        from ..util import DMTGlobals
        return self.calibration if self.calibration is not None \
            else DMTGlobals()

    def calibration_name(self):
        return (os.path.basename(self.calibration_path)
                if self.calibration_path else 'DMTGlobals defaults')


def find_sibling_ini(path):
    """Returns the .ini in the directory of ``path`` if there is exactly one."""
    folder = os.path.dirname(os.path.abspath(path))
    inis = [f for f in os.listdir(folder) if f.lower().endswith('.ini')]
    if len(inis) == 1:
        return os.path.join(folder, inis[0])
    return None


def read_sp2_file(path):
    """
    Reads an .sp2b file, which can be named either in the ARM convention
    (``mosaossp2M1.00.20191216.130601.raw.20191216x193.sp2b``) or as the
    instrument writes it (``20191216x193.sp2b``). The date is taken from the
    name.
    """
    import pysp2
    for arm in (True, False):
        try:
            return pysp2.io.read_sp2(path, arm_convention=arm)
        except (IndexError, ValueError):
            continue
    raise ValueError(
        "Cannot get the date from the file name '%s'. SP2 files must be "
        "named like 'mosaossp2M1.00.20191216.130601.raw.20191216x193.sp2b' "
        "or '20191216x193.sp2b'." % os.path.basename(path))


def detect_dat_type(path):
    """
    Which kind of Igor .dat file this is: ``'particle'`` (per-particle
    statistics, starting with ``Instrument Type=SP2``) or ``'conc'``
    (concentration time series with a ``Start DateTime`` column).
    """
    with open(path, 'r', errors='replace') as f:
        head = [f.readline() for _ in range(40)]
    first = head[0].strip()
    if first.startswith('Instrument Type'):
        return 'particle'
    if 'Start DateTime' in first:
        return 'conc'
    if any('SP2_datetime_in_sec' in line for line in head):
        raise ValueError(
            "'%s' is an ARM-archive size distribution file, which the "
            "explorer cannot open (use pysp2.io.read_arm_dat)." %
            os.path.basename(path))
    raise ValueError(
        "'%s' is not a recognised .dat file: it should be a particle file "
        "(starting 'Instrument Type=SP2') or a concentration file (with a "
        "'Start DateTime' column)." % os.path.basename(path))


def load_file(path):
    """
    Loads a file based on its extension.

    Returns
    -------
    (kind, obj): ``kind`` is ``'config'`` for an .ini file (``obj`` is the
        parsed configuration) and ``'dataset'`` otherwise.
    """
    import pysp2
    ext = os.path.splitext(path)[1].lower()
    if ext == '.sp2b':
        return 'dataset', read_sp2_file(path)
    if ext == '.hk':
        return 'dataset', pysp2.io.read_hk_file(path)
    if ext == '.ini':
        return 'config', pysp2.io.read_config(path)
    if ext == '.dat':
        return 'dataset', load_dat(path, detect_dat_type(path))
    if ext in ('.nc', '.cdf', '.netcdf'):
        with xr.open_dataset(path) as ds:
            return 'dataset', ds.load()
    raise ValueError(
        "Don't know how to open '%s'. Supported: .sp2b, .hk, .ini, .dat, "
        ".nc." % os.path.basename(path))


def _say(report, text, done=None, total=None):
    """Sends progress to ``report(text, done, total)`` if there is one."""
    if report:
        report(text, done, total)


def _sub(report, prefix, done, total):
    """A reporter that prefixes messages and keeps the file counts."""
    if not report:
        return None
    return lambda text, *_: report(prefix + text, done, total)


def describe(ds):
    """Short size description such as ``5,877 particles``."""
    dim = primary_dim(ds)
    n = ds.sizes.get(dim, 0)
    unit = {WAVEFORM: 'particles', TABLE: 'particles', PSD: 'time steps',
            TIMESERIES: 'records'}[classify(ds)]
    return '{:,} {}'.format(n, unit)


def load_dat(paths, dat_type, report=None):
    """
    Loads one or more Igor .dat files (``dat_type`` is 'particle' or 'conc')
    and joins them into a single dataset.
    """
    import pysp2
    if isinstance(paths, str):
        paths = [paths]
    parts = []
    for i, p in enumerate(paths):
        name = os.path.basename(p)
        _say(report, 'Reading %s (%d of %d)...' % (name, i + 1, len(paths)),
             i, len(paths))
        parts.append(pysp2.io.read_dat(p, dat_type))
        _say(report, '%s: %s' % (name, describe(parts[-1])), i + 1,
             len(paths))
    if len(parts) == 1:
        return parts[0]
    _say(report, 'Joining %d files in time order...' % len(parts),
         len(paths), len(paths))
    key = 'DateTimeWave' if dat_type.lower() == 'particle' \
        else 'Start DateTime'
    return xr.concat(parts, dim='index').sortby(key)


def save_dat(ds, path):
    """Writes the per-particle statistics as an intermediate .dat file."""
    import pysp2
    if not has_fit(ds):
        raise ValueError('Only waveform data that has been processed '
                         '(Gaussian fits) can be written to a .dat file.')
    if 'event_index' not in ds.dims:
        raise ValueError('This dataset was not produced from raw waveforms.')
    keep = ds.drop_dims([d for d in ds.dims if d != 'event_index'],
                        errors='ignore')
    pysp2.io.write_dat(keep, path)


# -- calibration ---------------------------------------------------------
def load_calibration(path):
    """
    Reads a particle calibration (.cal) file: a tab-separated table with the
    columns ``CalName`` and ``CalValue``.

    Returns
    -------
    (globals, overrides): the :class:`pysp2.util.DMTGlobals` to process with
        and a dict of the coefficients that the file sets.
    """
    import pandas as pd
    from ..util import DMTGlobals
    try:
        df = pd.read_csv(path, sep='\t')
    except Exception as exc:
        raise ValueError("Could not read calibration file '%s': %s" % (
            os.path.basename(path), exc))
    if not {'CalName', 'CalValue'} <= set(df.columns):
        raise ValueError(
            "'%s' is not a calibration file: it needs tab-separated "
            "'CalName' and 'CalValue' columns (found %s)." % (
                os.path.basename(path), list(df.columns)))
    if df.empty:
        raise ValueError("'%s' contains no coefficients." %
                         os.path.basename(path))
    values = pd.to_numeric(df['CalValue'], errors='coerce')
    if values.isna().any():
        bad = df['CalName'][values.isna()].tolist()
        raise ValueError('Non-numeric calibration values for: %s' %
                         ', '.join(map(str, bad)))
    return DMTGlobals(path), dict(zip(df['CalName'].astype(str), values))


def calibration_table(globals_):
    """``(name, default, current)`` rows for every coefficient that differs
    from, or does not exist in, the defaults."""
    from ..util import DMTGlobals
    defaults = vars(DMTGlobals())
    rows = []
    for name, val in sorted(vars(globals_).items()):
        if name not in defaults or not _same(defaults[name], val):
            rows.append((name, defaults.get(name, '(not in defaults)'), val))
    return rows


def _same(a, b):
    try:
        return bool(a == b)
    except Exception:
        return False


# -- processing --------------------------------------------------------------
def _unify_dims(ds):
    """
    ``calc_diams_masses`` puts its results on a dimension called ``index``.
    For waveform data move them onto ``event_index`` so that every
    per-particle variable can be used together.
    """
    if 'event_index' not in ds.dims or 'index' not in ds.dims \
            or ds.sizes['event_index'] != ds.sizes['index']:
        return ds
    moved = [n for n, v in ds.data_vars.items() if v.dims == ('index',)]
    new = {n: (('event_index',), ds[n].values, ds[n].attrs) for n in moved}
    ds = ds.drop_vars(moved + [n for n in ('index',) if n in ds.variables])
    return ds.assign(new)


def calibrate_particles(ds, globals_=None):
    """
    Calculates scattering/incandescence diameters and masses from particle
    peak statistics (processed waveforms or an intermediate .dat file) using
    the calibration ``globals_`` (the defaults if None). The input is not
    modified.
    """
    import pysp2
    from ..util import DMTGlobals
    cal = globals_ if globals_ is not None else DMTGlobals()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = pysp2.util.calc_diams_masses(ds.copy(), debug=False,
                                           Globals=cal)
    return _unify_dims(out)


def fit_waveforms(ds, config):
    """Gaussian peak fits of the waveforms. The input is not modified."""
    import pysp2
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return pysp2.util.gaussian_fit(ds.copy(deep=True), config)


def dat_name(sp2b_path, out_dir):
    """Path of the .dat file written for an .sp2b file."""
    stem = os.path.splitext(os.path.basename(sp2b_path))[0]
    return os.path.join(out_dir, stem + '.dat')


def convert_to_dat(paths, config, out_dir, report=None):
    """
    Converts raw .sp2b files to intermediate .dat particle files, one .dat per
    input file, processing one file at a time so that large sets do not have
    to fit in memory. Returns the .dat paths written.
    """
    return convert_files(paths, config, out_dir, True, None, None, report)


def process_waveforms(ds, config, globals_=None, dat_path=None,
                      report=None):
    """
    Runs the Gaussian fits and the particle size and mass calculations on a
    raw waveform dataset. The input is not modified. If ``dat_path`` is given
    the intermediate particle statistics are also written there.
    """
    _say(report, 'Fitting the waveforms of %s (Gaussian fits)...' %
         describe(ds))
    fitted = fit_waveforms(ds, config)
    if dat_path:
        _say(report, 'Writing %s...' % os.path.basename(dat_path))
        save_dat(fitted, dat_path)
    _say(report, 'Calculating particle sizes and masses...')
    return calibrate_particles(fitted, globals_)


def combine_particles(datasets, globals_=None, report=None):
    """
    Joins several particle datasets (processed waveforms and/or intermediate
    .dat files) into one, in time order. Intermediate datasets get their
    sizes and masses calculated first with ``globals_``. Only the variables
    that all of the datasets have are kept.
    """
    from ..util import DMTGlobals
    datasets = list(datasets)
    if not datasets:
        raise ValueError('No particle datasets to combine.')
    cal = globals_ if globals_ is not None else DMTGlobals()
    if len(datasets) == 1:
        return datasets[0]
    prepared = []
    for i, ds in enumerate(datasets, 1):
        if not has_sizes(ds):
            _say(report, 'Calculating sizes and masses of particle dataset '
                         '%d of %d...' % (i, len(datasets)))
            ds = calibrate_particles(ds, cal)
        ds = ds.drop_dims('columns', errors='ignore')
        if 'event_index' in ds.dims:
            ds = ds.rename({'event_index': 'index'})
        # .dat files number their particles with an 'index' coordinate and
        # waveform datasets do not; the numbers mean nothing once joined
        ds = ds.drop_vars('index', errors='ignore')
        if 'DateTimeWaveUTC' not in ds.variables:
            raise ValueError('A particle dataset has no particle times '
                             '(DateTimeWaveUTC).')
        prepared.append(ds)
    common = [v for v in prepared[0].data_vars
              if all(v in d.data_vars for d in prepared)]
    _say(report, 'Joining %d particle datasets in time order...' %
         len(prepared))
    out = xr.concat([d[common] for d in prepared], dim='index',
                    combine_attrs='drop_conflicts')
    return out.sortby('DateTimeWaveUTC')


def process_size_distributions(particle_ds, hk_ds, config, avg_interval=60,
                               globals_=None, report=None):
    """
    Computes time-averaged size distributions. ``particle_ds`` is a dataset
    or a list of datasets that are joined in time (see
    :func:`combine_particles`). If it is still an intermediate dataset (peak
    statistics only, as in a .dat file) the diameters and masses are
    calculated first with ``globals_``.
    """
    import pysp2
    from ..util import DMTGlobals
    cal = globals_ if globals_ is not None else DMTGlobals()
    if isinstance(particle_ds, (list, tuple)):
        particle_ds = combine_particles(particle_ds, cal, report)
    if not has_sizes(particle_ds):
        particle_ds = calibrate_particles(particle_ds, cal)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return pysp2.util.process_psds(
            particle_ds, hk_ds, config, avg_interval=avg_interval,
            Globals=cal)


def has_sizes(ds):
    return 'ScatDiaSO4' in ds.variables and 'sootMass' in ds.variables


def is_intermediate(ds):
    """True if ``ds`` has peak statistics from which sizes can be derived."""
    return all(v in ds.variables for v in (
        'PkHt_ch0', 'FtAmp_ch0', 'PkFWHM_ch0', 'DateTimeWaveUTC'))


def run_batch(paths, config, globals_=None, out_dir=None, report=None):
    """
    Fully automatic processing of raw .sp2b files: Gaussian fits, optional
    intermediate .dat files, and calibrated particle sizes and masses. The
    particles of all the files are joined into one dataset (without
    waveforms, to save memory).
    """
    import pysp2
    results = []
    for i, path in enumerate(sorted(paths), 1):
        name = os.path.basename(path)
        sub = _sub(report, '%s (%d of %d): ' % (name, i, len(paths)),
                   i - 1, len(paths))
        _say(sub, 'reading...')
        dat = dat_name(path, out_dir) if out_dir else None
        ds = process_waveforms(read_sp2_file(path), config, globals_,
                               dat, sub)
        results.append(ds.drop_dims('columns', errors='ignore'))
        _say(report, '%s done: %s' % (name, describe(ds)), i, len(paths))
    if len(results) > 1:
        _say(report, 'Joining the particles of %d files...' % len(results),
             len(paths), len(paths))
    out = results[0] if len(results) == 1 else xr.concat(
        results, dim='event_index', combine_attrs='drop_conflicts')
    out.attrs['source_files'] = ', '.join(
        os.path.basename(p) for p in sorted(paths))
    return out


# -- ARM aossp2.a0 netCDF export ------------------------------------------
A0_PROC = 'aossp2.a0'
DOD_URL = 'https://pcm.arm.gov/pcm/api/dods/'
_EPOCH_1904_TO_1970 = 2082844800.0
_DOD_TYPES = {'int': 'int32', 'short': 'int16', 'float': 'float32',
              'double': 'float64'}
_A0_SPECIAL = ('base_time', 'time_offset', 'time', 'event_time',
               'lat', 'lon', 'alt')
FILL = -9999.0


def dod_name(name):
    """
    The DOD (snake_case) name of a PySP2 variable, e.g. ``PkHt_ch3`` ->
    ``pk_ht_ch3`` and ``IncanRatioch1ch2`` -> ``incan_ratio_ch1_ch2``.
    """
    import re
    m = re.match(r'^Res(\d)$', name)
    if m:
        return 'res' + m.group(1)
    chans = re.findall(r'ch\d', name)
    prefix = re.split(r'_?ch\d', name)[0] if chans else name
    words = re.findall(r'[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+|\d+', prefix)
    return '_'.join([w.lower() for w in words] + chans)


def dod_cache_path(proc=A0_PROC):
    return os.path.join(os.path.expanduser('~'), '.cache', 'pysp2',
                        proc + '.dod.json')


_dod_downloaded = {}


def get_dod_file(dod_file=None, proc=A0_PROC):
    """
    Path of a local copy of the DOD. Uses ``dod_file`` if given, otherwise
    downloads the current DOD from ARM (and keeps a cached copy that is used
    when ARM cannot be reached).
    """
    import urllib.request
    if dod_file:
        return dod_file
    cache = dod_cache_path(proc)
    if _dod_downloaded.get(proc) and os.path.exists(cache):
        return cache  # already refreshed in this session
    try:
        with urllib.request.urlopen(DOD_URL + proc, timeout=20) as resp:
            text = resp.read().decode()
        import json
        json.loads(text)  # make sure it is a DOD before caching it
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, 'w') as f:
            f.write(text)
        _dod_downloaded[proc] = True
    except Exception as exc:
        if os.path.exists(cache):
            return cache
        raise ValueError(
            "Could not download the %s DOD from ARM (%s) and no cached copy "
            "exists. Choose a local DOD file instead." % (proc, exc))
    return cache


def _load_dod(dod_file):
    import json
    with open(dod_file) as f:
        data = json.load(f)
    version = data['version_numbers'][-1] if data.get('version_numbers') \
        else list(data['versions'])[-1]
    return data['versions'][version], version


def parse_arm_name(path):
    """``(site, facility)`` from an ARM style file name, else (None, None)."""
    import re
    m = re.match(r'^([a-z0-9]{3})aossp2(?:aux)?([A-Z]\d+)\.',
                 os.path.basename(path))
    return (m.group(1), m.group(2)) if m else (None, None)


def a0_filename(ds_out):
    """ARM name ``<site>aossp2<facility>.a0.YYYYMMDD.HHMMSS.nc``."""
    t = np.datetime64(int(ds_out['base_time'].values), 's')
    stamp = str(t).replace('-', '').replace(':', '').replace('T', '.')
    return '%s.%s.nc' % (ds_out.attrs['datastream'], stamp)


def build_a0(ds, config=None, meta=None, dod_file=None, source=None):
    """
    Builds an ARM ``aossp2.a0`` dataset from per-particle data (processed
    waveforms, or an intermediate .dat file) using ACT's
    :func:`act.io.arm.create_ds_from_arm_dod`.

    Parameters
    ----------
    ds : xarray.Dataset
        Particles with peak statistics. Waveforms (``Data_ch0``...) are used
        when present.
    config : configparser.ConfigParser or None
        The probe configuration, used for ``pre_trig_points`` and
        ``one_of_every``.
    meta : dict or None
        ``site_id``, ``facility_id``, ``platform_id``,
        ``location_description``, ``lat``, ``lon``, ``alt``.
    dod_file : str or None
        A local DOD file; downloaded from ARM when None.
    source : str or None
        Name of the file(s) the data came from (``input_source``).

    Returns
    -------
    (dataset, unfilled): the dataset and the names of the DOD variables that
        the input had no data for (left at the fill value).
    """
    import datetime
    import pysp2
    from act.io.arm import create_ds_from_arm_dod

    meta = dict(meta or {})
    if not meta.get('site_id') or not meta.get('facility_id'):
        raise ValueError(
            'The site and facility are needed for the ARM datastream name '
            '(for example site "mos" and facility "M1"). They are read from '
            'ARM-style file names; otherwise enter them in the dialog.')
    dim = primary_dim(ds)
    n = ds.sizes[dim]
    if n == 0:
        raise ValueError('The dataset has no particles to export.')
    ncol = ds.sizes['columns'] if 'columns' in ds.dims else 100

    # Time: seconds since 1970 (UTC) of every particle
    if 'DateTimeWaveUTC' in ds.variables:
        epoch = ds['DateTimeWaveUTC'].values.astype(float) \
            - _EPOCH_1904_TO_1970
    elif 'time' in ds.variables and ds['time'].dtype.kind == 'M':
        epoch = (ds['time'].values - np.datetime64('1970-01-01T00:00:00')) \
            / np.timedelta64(1, 's')
    else:
        raise ValueError('The dataset has no particle times '
                         '(DateTimeWaveUTC or time).')
    if not np.isfinite(epoch).all():
        raise ValueError('Some particles have no valid time.')

    dod_path = get_dod_file(dod_file)
    dod, version = _load_dod(dod_path)
    var_types = {v['name']: _DOD_TYPES.get(v['type'], 'float64')
                 for v in dod['vars']}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = create_ds_from_arm_dod(
            dod_path, {'time': n, 'column': ncol}, version=version,
            fill_value=FILL, local_file=True)

    src = {}
    for name in ds.data_vars:
        if str(name) not in ('time', 'index'):
            src[dod_name(str(name))] = str(name)
    unfilled = []
    for name in list(out.data_vars):
        if name in _A0_SPECIAL:
            continue
        sname = src.get(name)
        if sname is None or ds[sname].dtype.kind not in 'iufb' \
                or ds[sname].shape != out[name].shape:
            unfilled.append(name)
            continue
        vals = ds[sname].values.astype(float)
        out[name].values = np.where(np.isfinite(vals), vals, FILL)

    # Time variables
    base = int(np.floor(epoch.min()))
    midnight = base - base % 86400
    day = str(np.datetime64(midnight, 's'))[:10]
    stamp = str(np.datetime64(base, 's')).replace('T', ' ')
    out['base_time'] = ((), np.array(base), out['base_time'].attrs)
    out['base_time'].attrs['string'] = stamp + ' UTC'
    # ACT drops 'units' for variables that have a 'string' attribute
    out['base_time'].attrs['units'] = 'seconds since 1970-1-1 0:00:00 0:00'
    out['time_offset'] = (('time',), epoch - base, out['time_offset'].attrs)
    out['time_offset'].attrs['units'] = 'seconds since %s 0:00' % stamp
    out['time'] = (('time',), epoch - midnight, out['time'].attrs)
    out['time'].attrs['units'] = 'seconds since %s 00:00:00 0:00' % day
    out['event_time'] = (('time',), epoch, out['event_time'].attrs)
    for k in ('lat', 'lon', 'alt'):
        val = meta.get(k)
        out[k] = ((), np.array(FILL if val in (None, '') else float(val)),
                  out[k].attrs)

    # Global attributes
    site = meta.get('site_id') or ''
    fac = meta.get('facility_id') or ''
    out.attrs.update({
        'command_line': 'pysp2-gui (PySP2 %s)' % pysp2.__version__,
        'process_version': 'pysp2-%s' % pysp2.__version__,
        'dod_version': version,
        'input_source': source or '',
        'site_id': site,
        'platform_id': meta.get('platform_id') or 'aossp2',
        'facility_id': fac,
        'data_level': 'a0',
        'location_description': meta.get('location_description') or '',
        'datastream': '%saossp2%s.a0' % (site, fac),
        'history': 'created by PySP2 %s on %s UTC' % (
            pysp2.__version__,
            datetime.datetime.now(datetime.timezone.utc).strftime(
                '%Y-%m-%d %H:%M:%S')),
    })
    if config is not None:
        try:
            out.attrs['pre_trig_points'] = int(
                config['Acquisition']['Pre-Trig Points'])
            out.attrs['one_of_every'] = int(
                config['Acquisition']['1 of Every'])
        except (KeyError, ValueError):
            pass
    if 'OneofEvery' in ds.variables and 'one_of_every' not in out.attrs:
        out.attrs['one_of_every'] = int(np.nanmax(ds['OneofEvery'].values))

    # Types and fill values exactly as the DOD declares them
    for name in out.data_vars:
        t = np.dtype(var_types.get(name, 'float64'))
        attrs = out[name].attrs
        for k in ('missing_value', 'valid_min', 'valid_max'):
            if k in attrs:
                attrs[k] = t.type(float(attrs[k]))
        enc = {'dtype': t.name,
               '_FillValue': t.type(FILL) if 'missing_value' in attrs
               else None}
        if out[name].ndim:  # compress the arrays (mostly the waveforms)
            enc.update(zlib=True, complevel=4)
        out[name] = out[name].astype(t)
        out[name].attrs = attrs
        out[name].encoding = enc
    return out, unfilled


def write_a0(ds_out, path):
    """Writes a dataset made by :func:`build_a0` to a netCDF file."""
    ds_out.to_netcdf(path, unlimited_dims=['time'])
    return path


def validate_a0(path, dod_file):
    """
    Checks a netCDF file against the DOD. Returns a list of problems
    (empty if it conforms).
    """
    dod, _ = _load_dod(dod_file)
    problems = []
    with xr.open_dataset(path, decode_times=False, mask_and_scale=False,
                         decode_cf=False) as ds:
        want = {v['name']: v for v in dod['vars']}
        for name in sorted(set(want) - set(ds.variables)):
            problems.append('missing variable %s' % name)
        for name in sorted(set(ds.variables) - set(want)):
            problems.append('variable %s is not in the DOD' % name)
        for name, v in want.items():
            if name not in ds.variables:
                continue
            got = ds[name]
            if tuple(got.dims) != tuple(v['dims']):
                problems.append('%s has dims %s, DOD says %s' % (
                    name, got.dims, tuple(v['dims'])))
            if got.dtype != np.dtype(_DOD_TYPES.get(v['type'], 'float64')):
                problems.append('%s is %s, DOD says %s' % (
                    name, got.dtype, v['type']))
            for a in v['atts']:
                if a['name'] in ('string',) or a['value'] is None:
                    continue
                if a['name'] not in got.attrs:
                    problems.append('%s lacks attribute %s' % (
                        name, a['name']))
        for a in dod['atts']:
            if a['name'] not in ds.attrs:
                problems.append('missing global attribute %s' % a['name'])
            elif a['name'] in ('site_id', 'facility_id', 'datastream',
                               'data_level', 'process_version') \
                    and ds.attrs[a['name']] in ('', None):
                problems.append('global attribute %s is empty' % a['name'])
        for d in dod['dims']:
            if d['length'] > 0 and ds.sizes.get(d['name']) != d['length']:
                problems.append('dimension %s has length %s, DOD says %d' % (
                    d['name'], ds.sizes.get(d['name']), d['length']))
    return problems


def convert_files(paths, config, out_dir, write_dat_files=True,
                  a0_meta=None, dod_file=None, report=None):
    """
    Converts raw .sp2b files to intermediate .dat files and/or ARM
    ``aossp2.a0`` netCDF files (``a0_meta`` is None to skip the netCDF).
    Each input gives one output of each kind. Returns the written paths.
    """
    written = []
    for i, path in enumerate(paths, 1):
        name = os.path.basename(path)
        sub = _sub(report, '%s (%d of %d): ' % (name, i, len(paths)),
                   i - 1, len(paths))
        _say(sub, 'reading the raw file...')
        raw_ds = read_sp2_file(path)
        _say(sub, 'fitting the waveforms of %s...' % describe(raw_ds))
        fitted = fit_waveforms(raw_ds, config)
        if write_dat_files:
            written.append(dat_name(path, out_dir))
            _say(sub, 'writing %s...' % os.path.basename(written[-1]))
            save_dat(fitted, written[-1])
        if a0_meta is not None:
            _say(sub, 'building and writing the ARM aossp2.a0 netCDF '
                      '(downloads the DOD the first time)...')
            written.append(_write_a0_for(fitted, config, a0_meta, dod_file,
                                         path, out_dir))
        _say(report, '%s done.' % name, i, len(paths))
    return written


def _write_a0_for(ds, config, meta, dod_file, source_path, out_dir):
    meta = dict(meta)
    site, fac = parse_arm_name(source_path)
    meta['site_id'] = meta.get('site_id') or site
    meta['facility_id'] = meta.get('facility_id') or fac
    out, _ = build_a0(ds, config, meta, dod_file,
                      source=os.path.basename(source_path))
    return write_a0(out, os.path.join(out_dir, a0_filename(out)))


def convert_dat_to_a0(paths, out_dir, meta, config=None, dod_file=None,
                      report=None):
    """
    Converts intermediate .dat files to ARM ``aossp2.a0`` netCDF files, one
    per .dat. A .dat holds no waveforms, so ``data_ch0`` ... ``data_ch7``
    stay at the fill value.

    Returns
    -------
    (written, unfilled): the netCDF paths and the DOD variables that had no
        data.
    """
    written, unfilled = [], []
    for i, path in enumerate(paths, 1):
        name = os.path.basename(path)
        sub = _sub(report, '%s (%d of %d): ' % (name, i, len(paths)),
                   i - 1, len(paths))
        _say(sub, 'reading...')
        ds = load_dat(path, 'particle')
        _say(sub, 'building the ARM aossp2.a0 netCDF for %s '
                  '(downloads the DOD the first time)...' % describe(ds))
        m = dict(meta)
        site, fac = parse_arm_name(path)
        m['site_id'] = m.get('site_id') or site
        m['facility_id'] = m.get('facility_id') or fac
        out, unfilled = build_a0(ds, config, m, dod_file,
                                 source=os.path.basename(path))
        _say(sub, 'writing %s...' % a0_filename(out))
        written.append(write_a0(out, os.path.join(out_dir,
                                                  a0_filename(out))))
        _say(report, '%s done.' % name, i, len(paths))
    return written, unfilled


# -- recipes: how a dataset was made, so that it can be made again -------------
# A recipe is a JSON compatible dict, for example
#   {'op': 'open', 'path': '/data/x.sp2b'}
#   {'op': 'process', 'input': <recipe>, 'config': 'x.ini',
#    'calibration': 'my.cal' or None}
# Inputs are nested, so a recipe is self-contained.

def recipe_open(path):
    return {'op': 'open', 'path': os.path.abspath(path)}


def recipe_open_dat(paths, dat_type):
    return {'op': 'open_dat', 'dat_type': dat_type,
            'paths': [os.path.abspath(p) for p in paths]}


def recipe_process(source, config_path, calibration_path):
    return _derived('process', source, config_path, calibration_path)


def recipe_calibrate(source, calibration_path):
    return _derived('calibrate', source, None, calibration_path)


def recipe_psd(particles, hk, config_path, calibration_path, interval):
    """``particles`` is one recipe or a list of recipes (joined in time)."""
    if isinstance(particles, (list, tuple)):
        if any(r is None for r in particles) or not particles:
            return None
        particles = particles[0] if len(particles) == 1 else list(particles)
    if particles is None or hk is None:
        return None
    return {'op': 'psd', 'particles': particles, 'hk': hk,
            'config': _abs(config_path), 'calibration': _abs(calibration_path),
            'interval': int(interval)}


def recipe_batch(paths, config_path, calibration_path):
    return {'op': 'batch', 'paths': [os.path.abspath(p) for p in paths],
            'config': _abs(config_path), 'calibration': _abs(calibration_path)}


def _abs(path):
    return os.path.abspath(path) if path else None


def _derived(op, source, config_path, calibration_path):
    if source is None:
        return None  # the input cannot be recreated, so neither can this
    out = {'op': op, 'input': source, 'calibration': _abs(calibration_path)}
    if op == 'process':
        out['config'] = _abs(config_path)
    return out


def recipe_key(recipe):
    import json
    return json.dumps(recipe, sort_keys=True)


def recipe_paths(recipe):
    """Every file a recipe needs (recursively)."""
    paths = []
    if not recipe:
        return paths
    for key in ('path', 'config', 'calibration'):
        if recipe.get(key):
            paths.append(recipe[key])
    paths += recipe.get('paths', [])
    for key in ('input', 'particles', 'hk'):
        if key in recipe:
            inner = recipe[key]
            for r in (inner if isinstance(inner, list) else [inner]):
                paths += recipe_paths(r)
    return paths


def make_resolver(folder=None):
    """
    Returns ``resolve(path)`` giving the path if the file exists, otherwise a
    file of the same name next to ``folder`` (where the draft is), otherwise
    None.
    """
    def resolve(path):
        if os.path.exists(path):
            return path
        if folder:
            moved = os.path.join(folder, os.path.basename(path))
            if os.path.exists(moved):
                return moved
        return None
    return resolve


def missing_files(recipes, resolve):
    """Files needed by the recipes that cannot be found."""
    missing = []
    for recipe in recipes:
        for path in recipe_paths(recipe):
            if resolve(path) is None and path not in missing:
                missing.append(path)
    return missing


def rebuild(recipe, resolve=None, have=None, report=None):
    """
    Recreates a dataset from its recipe.

    Parameters
    ----------
    resolve : callable
        ``resolve(path)`` maps a recorded path to an existing one (see
        :func:`make_resolver`); defaults to using the paths as they are.
    have : dict
        ``{recipe_key: dataset}`` of datasets that already exist and are
        reused instead of being made again. Datasets made on the way are
        added to it.
    """
    resolve = resolve or (lambda p: p)
    have = have if have is not None else {}
    key = recipe_key(recipe)
    if key in have:
        return have[key]

    def need(path):
        found = resolve(path)
        if found is None:
            raise FileNotFoundError('File not found: %s' % path)
        return found

    def sub(name):
        return rebuild(recipe[name], resolve, have, report)

    def calibration():
        path = recipe.get('calibration')
        return load_calibration(need(path))[0] if path else None

    def config():
        if not recipe.get('config'):
            raise ValueError('The recipe needs a probe configuration (.ini) '
                             'but none was recorded.')
        return load_file(need(recipe['config']))[1]

    op = recipe['op']
    if op == 'open':
        _say(report, 'Reading %s...' % os.path.basename(recipe['path']))
        kind, ds = load_file(need(recipe['path']))
        if kind != 'dataset':
            raise ValueError('%s is not a data file.' % recipe['path'])
    elif op == 'open_dat':
        ds = load_dat([need(p) for p in recipe['paths']], recipe['dat_type'],
                      report)
    elif op == 'process':
        ds = process_waveforms(sub('input'), config(), calibration(), None,
                               report)
    elif op == 'calibrate':
        _say(report, 'Calculating particle sizes and masses...')
        ds = calibrate_particles(sub('input'), calibration())
    elif op == 'psd':
        wanted = recipe['particles']
        parts = ([rebuild(r, resolve, have, report) for r in wanted]
                 if isinstance(wanted, list) else sub('particles'))
        hk = sub('hk')
        _say(report, 'Computing size distributions...')
        ds = process_size_distributions(parts, hk, config(),
                                        recipe['interval'], calibration(),
                                        report)
    elif op == 'batch':
        ds = run_batch([need(p) for p in recipe['paths']], config(),
                       calibration(), None, report)
    else:
        raise ValueError('Unknown recipe %r' % op)
    if op != 'open' and op != 'open_dat':
        ds.attrs['calibration'] = (os.path.basename(recipe['calibration'])
                                   if recipe.get('calibration')
                                   else 'DMTGlobals defaults')
    have[key] = ds
    return ds
