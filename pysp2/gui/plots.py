"""
Plotting routines for the PySP2 GUI. Each function draws onto a matplotlib
``Figure`` that is passed in, so they work with any backend.
"""
import numpy as np
from matplotlib.colors import LogNorm

from ..util.peak_fit import _gaus
from . import model

# Okabe-Ito colour-blind safe palette, one colour per channel.
CHANNEL_COLORS = {
    0: '#0072B2', 1: '#D55E00', 2: '#E69F00', 3: '#009E73',
    4: '#56B4E9', 5: '#CC79A7', 6: '#8c6d31', 7: '#444444'}

# (title, channels) for each panel of the waveform view
WAVE_PANELS = [
    ('Scattering channels', (0, 4)),
    ('Incandescence channels', (1, 2, 5, 6)),
    ('Split detector channels', (3, 7)),
]


def plot_waveforms(fig, ds, index, channels, show_fit=True):
    """
    Draws the waveforms of record ``index`` for the selected ``channels``.
    Gaussian fits (scattering channels) and split positions are overlaid when
    the dataset has been processed.
    """
    fig.clear()
    panels = [(t, [c for c in chs if c in channels])
              for t, chs in WAVE_PANELS]
    panels = [(t, chs) for t, chs in panels if chs]
    if not panels:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, 'Select at least one channel',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off()
        return []
    axes = fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
    rec = ds.isel(event_index=index)
    processed = model.has_fit(ds)
    for ax, (title, chs) in zip(axes, panels):
        for c in chs:
            y = rec['Data_ch%d' % c].values
            x = np.arange(y.size)
            ax.step(x, y, where='mid', color=CHANNEL_COLORS[c],
                    label=model.CHANNEL_NAMES[c], lw=1.2)
            if show_fit and processed and c in (0, 4):
                _overlay_fit(ax, rec, c, y.size)
            if show_fit and c in (3, 7) and \
                    ('PkSplitPos_ch%d' % c) in rec:
                pos = float(rec['PkSplitPos_ch%d' % c].values)
                if np.isfinite(pos):
                    ax.axvline(pos, color=CHANNEL_COLORS[c], ls=':', lw=1)
        ax.set_title(title, fontsize=10, loc='left')
        ax.set_ylabel('Signal [counts]')
        ax.legend(loc='upper right', fontsize=8, ncol=2)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel('Bin #')
    return axes


def _overlay_fit(ax, rec, c, n):
    if c == 0 and 'ScatRejectKey' in rec and \
            int(rec['ScatRejectKey'].values) == 3:
        return
    try:
        amp = float(rec['FtAmp_ch%d' % c].values)
        pos = float(rec['FtPos_ch%d' % c].values)
        base = float(rec['Base_ch%d' % c].values)
        fwhm = float(rec['PkFWHM_ch%d' % c].values)
    except KeyError:
        return
    if not np.all(np.isfinite([amp, pos, base, fwhm])) or fwhm <= 0:
        return
    xs = np.linspace(0, n - 1, 1000)
    ax.plot(xs, _gaus(xs, amp, pos, fwhm / 2.35482, base),
            color=CHANNEL_COLORS[c], ls='--', lw=1,
            label='ch%d fit' % c)


def _clean_pair(x, y, logx, logy):
    ok = np.ones(x.shape, bool)
    for v, log in ((x, logx), (y, logy)):
        if v is None:
            continue
        if v.dtype.kind == 'M':
            ok &= ~np.isnat(v)
        else:
            ok &= np.isfinite(v)
            if log:
                with np.errstate(invalid='ignore'):
                    ok &= v > 0
    return ok


def plot_scatter(fig, ds, xname, yname, color=None, mode='scatter',
                 logx=False, logy=False, bins=50, max_points=50000):
    """
    Scatter plot, 1-D histogram (of x) or 2-D histogram of per-record
    variables.

    Returns
    -------
    (ax, indices, xs, ys): for ``'scatter'`` mode the record numbers and
        coordinates of the plotted points (used for picking), otherwise None.
    """
    fig.clear()
    ax = fig.add_subplot(111)
    x = model.values(ds, xname)
    if mode == 'hist':
        if x.dtype.kind == 'M':
            raise ValueError('Cannot histogram a time variable.')
        x = x[_clean_pair(x, None, logx, False)]
        if x.size == 0:
            raise ValueError('No valid data to plot.')
        edges = (np.logspace(np.log10(x.min()), np.log10(x.max()), bins + 1)
                 if logx and x.min() < x.max() else bins)
        ax.hist(x, bins=edges, color='#0072B2')
        ax.set_xlabel(model.label(ds, xname))
        ax.set_ylabel('Count')
        ax.set_title('%d values' % x.size, fontsize=10, loc='left')
        if logx:
            ax.set_xscale('log')
        if logy:
            ax.set_yscale('log')
        return ax, None, None, None

    y = model.values(ds, yname)
    ok = _clean_pair(x, y, logx, logy)
    cvals = None
    if color:
        cvals = model.values(ds, color)
        if cvals.dtype.kind == 'M':
            raise ValueError('Cannot colour by a time variable.')
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        raise ValueError('No valid data to plot.')

    if mode == 'hist2d':
        if x.dtype.kind == 'M' or y.dtype.kind == 'M':
            raise ValueError('Cannot make a 2-D histogram of a time variable.')
        xs, ys = x[idx], y[idx]
        xb = (np.logspace(np.log10(xs.min()), np.log10(xs.max()), bins + 1)
              if logx and xs.min() < xs.max() else bins)
        yb = (np.logspace(np.log10(ys.min()), np.log10(ys.max()), bins + 1)
              if logy and ys.min() < ys.max() else bins)
        _, _, _, im = ax.hist2d(xs, ys, bins=[xb, yb], cmin=1,
                                norm=LogNorm(), cmap='viridis')
        fig.colorbar(im, ax=ax, label='Count')
        ax.set_title('%d points' % idx.size, fontsize=10, loc='left')
        result = (ax, None, None, None)
    else:
        total = idx.size
        if total > max_points:
            rng = np.random.default_rng(0)
            idx = np.sort(rng.choice(idx, max_points, replace=False))
        xs, ys = x[idx], y[idx]
        if cvals is not None:
            sc = ax.scatter(xs, ys, c=cvals[idx], s=6, cmap='viridis')
            fig.colorbar(sc, ax=ax, label=model.label(ds, color))
        else:
            ax.scatter(xs, ys, s=6, alpha=0.5, color='#0072B2',
                       linewidths=0)
        title = '%d points' % total
        if total > idx.size:
            title += ' (showing random %d)' % idx.size
        ax.set_title(title, fontsize=10, loc='left')
        result = (ax, idx, xs, ys)

    ax.set_xlabel(model.label(ds, xname))
    ax.set_ylabel(model.label(ds, yname))
    if logx:
        ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')
    ax.grid(alpha=0.3)
    return result


LAYOUT_PANELS = 'panels'    # one panel per line, shared time axis
LAYOUT_OVERLAY = 'overlay'  # all lines on one axis
LAYOUT_AXES = 'axes'        # one plot, each line with its own y-axis


def plot_series(fig, series, layout=LAYOUT_PANELS, markers=False):
    """
    Plots lines against time (or sample index for a single dataset).

    Parameters
    ----------
    series : list of (dataset, variable name, legend label)
        The lines. They may come from different datasets as long as all of
        them have times.
    layout : str
        ``'panels'``, ``'overlay'`` (one shared y-axis) or ``'axes'`` (one
        plot where every line has its own y-axis, for lines with different
        units or magnitudes).

    Returns
    -------
    list of the matplotlib axes.
    """
    fig.clear()
    if not series:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, 'Select variables to plot',
                ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off()
        return []
    axis_info = [model.time_axis(ds) for ds, _, _ in series]
    mixed = len({id(ds) for ds, _, _ in series}) > 1
    if mixed and any(x.dtype.kind != 'M' for _, x in axis_info):
        raise ValueError(
            'Lines from different datasets can only be overlaid when all of '
            'the datasets have times. Remove the lines of the dataset that '
            'only has a sample index.')
    style = dict(marker='.', ms=3, ls='-') if markers else dict(ls='-', lw=1)
    n = len(series)
    colors = ['C%d' % (i % 10) for i in range(n)]

    def draw(ax, i):
        ds, name, label = series[i]
        x = axis_info[i][1]
        y = model.values(ds, name)
        kw = dict(style)
        if markers and len(x) >= 2000:
            kw['ls'] = 'none'  # too many points to join with lines
        return ax.plot(x, y, color=colors[i], label=label, **kw)[0]

    xlabel = axis_info[0][0]
    if layout == LAYOUT_PANELS:
        axes = list(fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0])
        for i, ax in enumerate(axes):
            draw(ax, i)
            ds, name, _ = series[i]
            ax.set_ylabel(model.label(ds, name), fontsize=8)
            ax.grid(alpha=0.3)
    elif layout == LAYOUT_OVERLAY:
        ax = fig.add_subplot(111)
        axes = [ax]
        for i in range(n):
            draw(ax, i)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        units = {ds[name].attrs.get('units', '') for ds, name, _ in series}
        if n == 1:
            ax.set_ylabel(model.label(series[0][0], series[0][1]))
        elif len(units) == 1 and units != {''}:
            ax.set_ylabel(units.pop())
    elif layout == LAYOUT_AXES:
        host = fig.add_subplot(111)
        axes, handles = [host], []
        for i in range(n):
            if i == 0:
                ax = host
            else:
                ax = host.twinx()
                ax.spines['right'].set_position(('outward', 52 * (i - 1)))
                axes.append(ax)
            handles.append(draw(ax, i))
            ds, name, _ = series[i]
            ax.set_ylabel(model.label(ds, name), color=colors[i],
                          fontsize=8)
            ax.tick_params(axis='y', colors=colors[i], labelsize=8)
            side = 'left' if i == 0 else 'right'
            ax.spines[side].set_color(colors[i])
        host.grid(alpha=0.3)
        # the twin axes are drawn over the host, so the legend goes on the
        # top-most one or it would be hidden behind their lines
        axes[-1].legend(handles, [h.get_label() for h in handles],
                        fontsize=8, loc='upper left')
    else:
        raise ValueError('Unknown layout %r' % layout)
    axes[-1 if layout == LAYOUT_PANELS else 0].set_xlabel(xlabel)
    return axes


def plot_timeseries(fig, ds, names, stacked=True, markers=False):
    """Plots 1-D variables of one dataset against time (or sample index)."""
    return plot_series(fig, [(ds, name, name) for name in names],
                       LAYOUT_PANELS if stacked else LAYOUT_OVERLAY, markers)


def plot_psd(fig, ds, var, time_index=None, logc=True, logy=False,
             logvalue=False):
    """
    Top: size distribution ``var`` as a (time, diameter) image. Bottom: the
    distribution at ``time_index`` (and the mean over all times).

    ``logc`` logs the colour scale, ``logy`` the diameter axes and
    ``logvalue`` the value (y) axis of the bottom plot. Values of zero or
    below cannot be shown on a log axis and are left out.

    Returns
    -------
    (ax_top, ax_bottom)
    """
    fig.clear()
    ax, bot = fig.subplots(2, 1, gridspec_kw={'height_ratios': [2, 1]})
    t = ds['time'].values
    d = ds['num_bins'].values
    z = ds[var].values.astype(float)
    z = np.where(np.isfinite(z), z, np.nan)
    positive = z[z > 0]
    norm = None
    if logc and positive.size:
        norm = LogNorm(vmin=positive.min(), vmax=positive.max())
        z = np.where(z > 0, z, np.nan)
    mesh = ax.pcolormesh(t, d, z.T, shading='auto', norm=norm,
                         cmap='viridis')
    units = ds[var].attrs.get('units', '')
    fig.colorbar(mesh, ax=ax, label=var + (' [%s]' % units if units else ''))
    ax.set_ylabel('Diameter [um]')
    has_data = np.nonzero(np.isfinite(z).any(axis=1))[0]
    if has_data.size and has_data[-1] > has_data[0]:
        ax.set_xlim(t[has_data[0]], t[has_data[-1]])  # skip empty periods
    if logy:
        ax.set_yscale('log')
    ax.set_title(var, fontsize=10, loc='left')

    with np.errstate(all='ignore'):
        mean = np.nanmean(ds[var].values.astype(float), axis=0)
    lines = [('mean of all times', mean, dict(color='0.4', ls='--'))]
    if time_index is not None and 0 <= time_index < len(t):
        ax.axvline(t[time_index], color='w', lw=1)
        lines.append((str(t[time_index])[:19],
                      ds[var].values[time_index].astype(float),
                      dict(color='#D55E00')))
    if logvalue:
        lines = [(n, np.where(v > 0, v, np.nan), kw) for n, v, kw in lines]
        if not any(np.isfinite(v).any() for _, v, _ in lines):
            raise ValueError('There are no positive values to show on a '
                             'log y axis.')
    for name, values, kw in lines:
        bot.plot(d, values, label=name, **kw)
    bot.set_xlabel('Diameter [um]')
    bot.set_ylabel(var, fontsize=8)
    bot.set_xscale('log' if logy else 'linear')
    bot.set_yscale('log' if logvalue else 'linear')
    bot.legend(fontsize=8)
    bot.grid(alpha=0.3)
    return ax, bot
