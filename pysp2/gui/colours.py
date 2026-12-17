"""
Colour map, colour scale, colour limits and colour bar label handling for the
PySP2 GUI plots. Nothing here imports tkinter.

The settings are kept as a small dict ("preferences") that is applied after a
plot has been drawn, so they survive redraws and can be saved in drafts:

``cmap``   name of a matplotlib colour map (``'_r'`` suffix = reversed)
``scale``  ``'linear'`` or ``'log'``
``vmin``, ``vmax``  colour limits (absent = automatic)
``label``  colour bar label
"""
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.collections import PathCollection

# colour maps offered in the menu (each also reversible)
CMAPS = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'turbo',
         'Blues', 'Greens', 'Greys', 'YlOrRd', 'coolwarm', 'RdBu', 'Spectral']
SCALES = ('linear', 'log')
LIMIT_KEYS = ('vmin', 'vmax', 'label')  # tied to the data being plotted


def mappables(fig):
    """The colour-mapped artists of a figure that have a colour bar."""
    found = []
    for ax in fig.axes:
        for artist in list(ax.collections) + list(ax.images):
            if isinstance(artist, ScalarMappable) \
                    and artist.get_array() is not None \
                    and getattr(artist, 'colorbar', None) is not None:
                found.append(artist)
    return found


def find_target(fig, event):
    """
    The mappable that a mouse event is on: its colour bar, or the coloured
    data. Images and meshes fill their whole axes; for scatter plots the
    pointer has to be on a point. None if the event is on neither.
    """
    for m in mappables(fig):
        if event.inaxes is m.colorbar.ax:
            return m
        if event.inaxes is m.axes:
            if not isinstance(m, PathCollection):
                return m
            hit, _ = m.contains(event)
            if hit:
                return m
    return None


def current(m):
    """The mappable's present settings in the preference format."""
    cmap = m.get_cmap().name
    m.autoscale_None()
    return {'cmap': cmap,
            'scale': 'log' if isinstance(m.norm, LogNorm) else 'linear',
            'vmin': float(m.norm.vmin), 'vmax': float(m.norm.vmax)}


def toggle_reversed(name):
    return name[:-2] if name.endswith('_r') else name + '_r'


def data_range(m):
    """(smallest, largest, smallest positive) of the mapped data."""
    arr = np.ma.masked_invalid(np.ma.asarray(m.get_array(), float))
    if arr.count() == 0:
        return None, None, None
    pos = arr[arr > 0]
    return (float(arr.min()), float(arr.max()),
            float(pos.min()) if pos.count() else None)


def apply(fig, prefs):
    """
    Applies the preferences to every colour-mapped artist of the figure.
    Raises ValueError if a log scale was asked for but the data (or the
    limits) have no positive values.
    """
    for m in mappables(fig):
        m.autoscale_None()
        if prefs.get('cmap'):
            m.set_cmap(prefs['cmap'])
        scale = prefs.get('scale')
        vmin, vmax = prefs.get('vmin'), prefs.get('vmax')
        if scale is not None or vmin is not None or vmax is not None:
            lo = m.norm.vmin if vmin is None else vmin
            hi = m.norm.vmax if vmax is None else vmax
            log = (scale == 'log') if scale else isinstance(m.norm, LogNorm)
            if log:
                if lo is None or lo <= 0:
                    _, _, lo = data_range(m)
                if lo is None or hi is None or hi <= 0:
                    raise ValueError('There are no positive values to show '
                                     'on a logarithmic colour scale.')
                norm = LogNorm(lo, hi)
            else:
                norm = Normalize(lo, hi)
            if lo is not None and hi is not None and lo >= hi:
                raise ValueError('The colour minimum (%g) must be below the '
                                 'maximum (%g).' % (lo, hi))
            m.set_norm(norm)
            m.colorbar.update_normal(m)
        if prefs.get('label') is not None:
            m.colorbar.set_label(prefs['label'])
