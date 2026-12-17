"""
Editing of figure text and saving/loading of draft figures for the PySP2 GUI.

A draft is a small JSON file that records how a plot was made (which tab, the
datasets and settings used), the titles and axis labels as edited, and the
zoom. It does not contain the data, and it is plain JSON rather than a pickled
figure so that opening a draft can never run code.

Nothing here imports tkinter.
"""
import json
import os

import numpy as np

FORMAT = 'pysp2-gui-draft'
VERSION = 1

MAIN, TWIN, COLORBAR, HIDDEN = 'main', 'twin', 'colorbar', 'hidden'
_TITLE_LOCS = ('left', 'center', 'right')


def axes_info(fig):
    """
    Describes every axes of the figure for editing.

    Returns a list of dicts with ``index`` (position in ``fig.axes``),
    ``kind`` (``main``, ``twin`` for an extra y-axis of the same plot,
    ``colorbar`` or ``hidden``), and the current ``title``, ``title_loc``,
    ``xlabel`` and ``ylabel``.
    """
    infos, seen = [], []
    for i, ax in enumerate(fig.axes):
        if ax.get_label() == '<colorbar>':
            kind = COLORBAR
        elif not ax.axison:
            kind = HIDDEN
        else:
            place = tuple(np.round(ax.get_position().bounds, 5))
            kind = TWIN if place in seen else MAIN
            seen.append(place)
        loc = next((loc for loc in _TITLE_LOCS if ax.get_title(loc)), 'left')
        infos.append({'index': i, 'kind': kind, 'title': ax.get_title(loc),
                      'title_loc': loc, 'xlabel': ax.get_xlabel(),
                      'ylabel': ax.get_ylabel()})
    return infos


def editable(info):
    """The fields of an axes that can be edited, by kind."""
    return {MAIN: ('title', 'xlabel', 'ylabel'), TWIN: ('ylabel',),
            COLORBAR: ('ylabel',), HIDDEN: ()}[info['kind']]


def apply_text(fig, suptitle=None, axes=()):
    """
    Sets the figure title and the axes text.

    ``axes`` is a list of dicts as returned by :func:`axes_info` (only the
    editable fields of each kind are applied).
    """
    if suptitle is not None:
        fig.suptitle(suptitle)
    for entry in axes:
        i = entry['index']
        if not 0 <= i < len(fig.axes):
            continue
        ax = fig.axes[i]
        now = axes_info(fig)[i]
        if now['kind'] != entry.get('kind', now['kind']):
            continue  # the plot has a different structure than the draft
        fields = editable(now)
        if 'title' in fields and 'title' in entry:
            for loc in _TITLE_LOCS:  # one title: clear it wherever it was
                if ax.get_title(loc):
                    ax.set_title('', loc=loc)
            ax.set_title(entry['title'], loc=entry.get('title_loc', 'left'),
                         fontsize=10)
        if 'xlabel' in fields and 'xlabel' in entry:
            ax.set_xlabel(entry['xlabel'])
        if 'ylabel' in fields and 'ylabel' in entry:
            ax.set_ylabel(entry['ylabel'])


def capture(fig):
    """The editable text and the zoom of a figure, ready for JSON."""
    axes = []
    for info in axes_info(fig):
        ax = fig.axes[info['index']]
        if info['kind'] in (MAIN, TWIN):
            info['xlim'] = [float(v) for v in ax.get_xlim()]
            info['ylim'] = [float(v) for v in ax.get_ylim()]
        axes.append(info)
    return {'suptitle': fig.get_suptitle(), 'axes': axes}


def restore(fig, state):
    """Applies text and zoom captured by :func:`capture` to a new figure."""
    apply_text(fig, state.get('suptitle'), state.get('axes', ()))
    infos = axes_info(fig)
    for entry in state.get('axes', ()):
        i = entry['index']
        if i >= len(infos) or infos[i]['kind'] != entry.get('kind'):
            continue
        ax = fig.axes[i]
        if 'xlim' in entry:
            ax.set_xlim(entry['xlim'])
        if 'ylim' in entry:
            ax.set_ylim(entry['ylim'])


def save_draft(path, tab, settings, fig, datasets, sources=None,
               colour=None):
    """
    Writes a draft figure.

    Parameters
    ----------
    tab : str
        Title of the tab the plot was made in.
    settings : dict
        The tab's plot settings (JSON compatible).
    fig : matplotlib.figure.Figure
        The figure whose text and zoom are saved.
    datasets : list of str
        Names of the datasets the plot needs when it is loaded again.
    sources : dict or None
        ``{dataset name: recipe}`` with which the datasets can be recreated
        (file paths and processing steps), so that loading the draft can open
        them automatically.
    colour : dict or None
        The colour map, scale, limits and label settings of the plot.
    """
    import datetime
    import pysp2
    draft = {'format': FORMAT, 'version': VERSION,
             'created': datetime.datetime.now(datetime.timezone.utc)
             .strftime('%Y-%m-%d %H:%M:%S UTC'),
             'pysp2_version': pysp2.__version__,
             'tab': tab, 'datasets': list(datasets),
             'sources': {k: v for k, v in (sources or {}).items()
                         if v is not None},
             'colour': dict(colour or {}),
             'settings': settings, 'figure': capture(fig)}
    with open(path, 'w') as f:
        json.dump(draft, f, indent=2, default=_json_default)
    return path


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError('%r is not JSON serialisable' % (obj,))


def load_draft(path):
    """Reads and checks a draft file. Raises ValueError if it is not one."""
    name = os.path.basename(path)
    try:
        with open(path) as f:
            draft = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("'%s' is not a readable draft figure (%s)." % (
            name, exc))
    if not isinstance(draft, dict) or draft.get('format') != FORMAT:
        raise ValueError("'%s' is not a PySP2 draft figure." % name)
    if draft.get('version', 0) > VERSION:
        raise ValueError(
            "'%s' was saved by a newer version of PySP2 (draft format %s); "
            "this version reads format %d." % (name, draft['version'],
                                               VERSION))
    if not isinstance(draft.get('sources', {}), dict):
        raise ValueError("'%s' is damaged: 'sources' is not a table." % name)
    draft.setdefault('sources', {})
    if not isinstance(draft.setdefault('colour', {}), dict):
        raise ValueError("'%s' is damaged: 'colour' is not a table." % name)
    for key in ('tab', 'datasets', 'settings', 'figure'):
        if key not in draft:
            raise ValueError("'%s' is incomplete: it has no '%s'." % (
                name, key))
    return draft
