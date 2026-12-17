"""
Tkinter application for exploring raw and processed SP2 data.
"""
import argparse
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from matplotlib import dates as mdates
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                               NavigationToolbar2Tk)
from matplotlib.figure import Figure

from . import colours, drafts, model, plots

NONE = '(none)'


def text_colors(dark):
    """Muted-hint and error text colours with good contrast (>= 4.5:1)
    against typical dark and light window backgrounds."""
    if dark:
        return {'muted': '#a8a8a8', 'error': '#ff8a8a'}
    return {'muted': '#595959', 'error': '#b00020'}


def is_dark_background(root):
    """True if the window background of the (themed) UI is dark."""
    style = ttk.Style(root)
    bg = style.lookup('TFrame', 'background') or root.cget('background')
    try:
        r, g, b = (c / 65535 for c in root.winfo_rgb(bg))
    except tk.TclError:
        return False
    return 0.299 * r + 0.587 * g + 0.114 * b < 0.5


class PlotPane(ttk.Frame):
    """
    A matplotlib figure with a navigation toolbar.

    Dragging with the left mouse button zooms to the dragged rectangle (a
    mostly horizontal or vertical drag zooms only that axis), a right click
    resets the view, and a click without dragging is passed to the handlers
    registered with :meth:`on_click`. The toolbar's own zoom and pan tools
    still work and take over while they are active.
    """
    DRAG_PIXELS = 5  # smaller movements are clicks, not drags

    def __init__(self, master):
        super().__init__(master)
        self.figure = Figure(figsize=(7, 5), dpi=100, layout='constrained')
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self,
                                            pack_toolbar=False)
        self.toolbar.pack(side='bottom', fill='x')
        self.footer = ttk.Frame(self)
        self.footer.pack(side='bottom', fill='x')
        ttk.Label(self.footer, text='Drag to zoom to a region  |  '
                  'right-click to reset the view', style='Muted.TLabel',
                  font=('TkDefaultFont', 10)).pack(side='left', padx=6)
        self.canvas.get_tk_widget().pack(side='top', fill='both', expand=True)
        self._click_handlers = []
        self._drag = None
        self.colour_prefs = {}   # see colours.py; kept across redraws
        self.redraw = None       # set by the tab: redraws the plot afresh
        self._menu_vars = []
        self.canvas.mpl_connect('button_press_event', self._press)
        self.canvas.mpl_connect('motion_notify_event', self._motion)
        self.canvas.mpl_connect('button_release_event', self._release)

    def add_actions(self, actions):
        """Adds buttons ``[(text, command), ...]`` under the plot."""
        for text, command in reversed(actions):
            ttk.Button(self.footer, text=text, command=command).pack(
                side='right', padx=2, pady=2)

    def show_message(self, text):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, text, ha='center', va='center', wrap=True,
                transform=ax.transAxes)
        ax.set_axis_off()
        self.canvas.draw_idle()
        self.reset_history()

    def on_click(self, func):
        """Registers ``func(event)`` for clicks that are not drags."""
        self._click_handlers.append(func)

    def reset_history(self):
        """Makes the current view the one that Home / right-click return to
        (call after the figure has been redrawn from scratch)."""
        self.toolbar.update()
        self.toolbar.push_current()

    def reset_view(self):
        self.toolbar.home()
        self.canvas.draw_idle()

    # -- colour menu (right-click on a colour bar or coloured data) -----------
    def show_colour_menu(self, mappable, x_root=None, y_root=None):
        menu = self.build_colour_menu(mappable)
        if x_root is not None:
            try:
                menu.tk_popup(x_root, y_root)
            finally:
                menu.grab_release()
        return menu

    def set_colour_pref(self, **changes):
        """Changes colour preferences (None removes one) and applies them."""
        for key, value in changes.items():
            if value is None:
                self.colour_prefs.pop(key, None)
            else:
                self.colour_prefs[key] = value
        try:
            colours.apply(self.figure, self.colour_prefs)
        except ValueError as exc:
            for key in changes:
                self.colour_prefs.pop(key, None)
            if self.redraw:
                self.redraw()
            self.status_hook(str(exc))
            return
        self.canvas.draw_idle()

    status_hook = staticmethod(lambda text: None)  # set by the tab

    def build_colour_menu(self, mappable):
        now = colours.current(mappable)
        menu = tk.Menu(self, tearoff=False)
        self._menu_vars = []

        cmaps = tk.Menu(menu, tearoff=False)
        base = now['cmap'][:-2] if now['cmap'].endswith('_r') else now['cmap']
        reverse = tk.BooleanVar(master=menu, value=now['cmap'].endswith('_r'))
        chosen = tk.StringVar(master=menu, value=base)
        self._menu_vars += [reverse, chosen]

        def pick_cmap():
            name = chosen.get() + ('_r' if reverse.get() else '')
            self.set_colour_pref(cmap=name)
        for name in colours.CMAPS:
            cmaps.add_radiobutton(label=name, variable=chosen, value=name,
                                  command=pick_cmap)
        cmaps.add_separator()
        cmaps.add_checkbutton(label='Reverse', variable=reverse,
                              command=pick_cmap)
        menu.add_cascade(label='Colour map', menu=cmaps)

        scales = tk.Menu(menu, tearoff=False)
        scale = tk.StringVar(master=menu, value=now['scale'])
        self._menu_vars.append(scale)
        for text, value in (('Linear', 'linear'), ('Logarithmic', 'log')):
            scales.add_radiobutton(
                label=text, variable=scale, value=value,
                command=lambda: self.set_colour_pref(scale=scale.get()))
        menu.add_cascade(label='Colour scale', menu=scales)

        menu.add_command(label='Set colour limits...',
                         command=lambda: self.edit_colour_limits(mappable))
        menu.add_command(label='Edit colourbar label...',
                         command=lambda: self.edit_colour_label(mappable))
        menu.add_command(label='Reset colour settings',
                         command=self.reset_colour_settings)
        menu.add_separator()
        menu.add_command(label='Reset view', command=self.reset_view)
        return menu

    def reset_colour_settings(self):
        self.colour_prefs.clear()
        if self.redraw:
            self.redraw()

    def edit_colour_label(self, mappable):
        text = simpledialog.askstring(
            'Colourbar label', 'Label of the colour bar:', parent=self,
            initialvalue=mappable.colorbar.ax.get_ylabel())
        if text is not None:
            self.set_colour_pref(label=text)

    def edit_colour_limits(self, mappable):
        now = colours.current(mappable)
        dialog = LimitsDialog(self, self.colour_prefs.get('vmin'),
                              self.colour_prefs.get('vmax'),
                              (now['vmin'], now['vmax']))
        self.wait_window(dialog)
        if dialog.result is None:
            return
        vmin, vmax = dialog.result
        if vmin is None and vmax is None:
            for key in ('vmin', 'vmax'):  # automatic again: redraw
                self.colour_prefs.pop(key, None)
            if self.redraw:
                self.redraw()
        else:
            self.set_colour_pref(vmin=vmin, vmax=vmax)

    # -- drag to zoom ---------------------------------------------------------
    @staticmethod
    def _zoomable(ax):
        return (ax is not None and ax.axison and ax.get_navigate()
                and ax.get_label() != '<colorbar>')

    def _press(self, event):
        if self.toolbar.mode or event.dblclick:
            return
        if event.button == 3:
            target = colours.find_target(self.figure, event)
            if target is None:
                self.reset_view()
            else:
                gui = event.guiEvent
                self.show_colour_menu(
                    target, None if gui is None else gui.x_root,
                    None if gui is None else gui.y_root)
        elif event.button == 1 and self._zoomable(event.inaxes):
            gui = event.guiEvent
            self._drag = {'ax': event.inaxes, 'x': event.x, 'y': event.y,
                          'gui': (gui.x, gui.y) if gui is not None else None,
                          'item': None}

    def _motion(self, event):
        drag = self._drag
        if drag is None or drag['gui'] is None or event.guiEvent is None:
            return
        widget = self.canvas.get_tk_widget()
        if drag['item'] is None:
            drag['item'] = widget.create_rectangle(
                *drag['gui'], *drag['gui'], outline='#ff8c00', width=2,
                dash=(4, 2))
        widget.coords(drag['item'], *drag['gui'], event.guiEvent.x,
                      event.guiEvent.y)

    def _release(self, event):
        drag, self._drag = self._drag, None
        if drag is None:
            return
        if drag['item'] is not None:
            self.canvas.get_tk_widget().delete(drag['item'])
        dx, dy = abs(event.x - drag['x']), abs(event.y - drag['y'])
        if dx < self.DRAG_PIXELS and dy < self.DRAG_PIXELS:
            for handler in self._click_handlers:
                handler(event)
            return
        self.zoom_to(drag['ax'], drag['x'], drag['y'], event.x, event.y)

    def zoom_to(self, ax, x0, y0, x1, y1):
        """Zooms to the rectangle given in display (pixel) coordinates. A
        side shorter than the drag threshold leaves that axis unchanged."""
        box = ax.bbox
        x0, x1 = (min(max(v, box.x0), box.x1) for v in (x0, x1))
        y0, y1 = (min(max(v, box.y0), box.y1) for v in (y0, y1))
        zoom_x = abs(x1 - x0) >= self.DRAG_PIXELS
        zoom_y = abs(y1 - y0) >= self.DRAG_PIXELS
        place = np.array(ax.get_position().bounds)
        for other in self.figure.axes:
            # twin axes (separate y-axes of one plot) share the position
            if not other.get_navigate() or not np.allclose(
                    other.get_position().bounds, place, atol=1e-6):
                continue
            (xa, ya), (xb, yb) = other.transData.inverted().transform(
                [(x0, y0), (x1, y1)])
            if zoom_x:
                lo, hi = sorted((xa, xb))
                other.set_xlim((hi, lo) if other.xaxis_inverted()
                               else (lo, hi))
            if zoom_y:
                lo, hi = sorted((ya, yb))
                other.set_ylim((hi, lo) if other.yaxis_inverted()
                               else (lo, hi))
        self.toolbar.push_current()
        self.canvas.draw_idle()


class Tab(ttk.Frame):
    """Base class: controls on the left, plot in the middle, optional side."""
    kinds = None  # dataset kinds this tab can show (None = all)
    supports_drafts = True
    _plot_key = None

    def plot_key(self):
        """Identifies the data being plotted: colour limits and the colour
        bar label are forgotten when it changes."""
        return None

    def __init__(self, app):
        super().__init__(app.notebook)
        self.app = app
        self.session = app.session
        self.controls = ttk.Frame(self, padding=8)
        self.controls.pack(side='left', fill='y')
        self.side = ttk.Frame(self, padding=(0, 8, 8, 8))
        self.side.pack(side='right', fill='y')
        self.pane = PlotPane(self)
        self.pane.pack(side='left', fill='both', expand=True)
        self.pane.add_actions([('Edit titles/labels...', self.edit_labels),
                               ('Save draft...', app.cmd_save_draft),
                               ('Load draft...', app.cmd_load_draft)])

        self.ds_var = tk.StringVar()
        ttk.Label(self.controls, text='Dataset').pack(anchor='w')
        self.ds_combo = ttk.Combobox(self.controls, textvariable=self.ds_var,
                                     state='readonly', width=30)
        self.ds_combo.pack(anchor='w', pady=(0, 8))
        self.ds_combo.bind('<<ComboboxSelected>>',
                           lambda e: self.on_dataset_changed())

    @property
    def ds(self):
        return self.session.get(self.ds_var.get())

    def refresh(self):
        """Called whenever the set of loaded datasets changes."""
        names = self.session.names(self.kinds)
        self.ds_combo['values'] = names
        if self.ds_var.get() not in names:
            self.ds_var.set(names[0] if names else '')
            self.on_dataset_changed()

    def select_dataset(self, name):
        if name in self.ds_combo['values']:
            self.ds_var.set(name)
            self.on_dataset_changed()

    def on_dataset_changed(self):
        self.safe_draw()

    def safe_draw(self):
        if self.ds is None:
            self.pane.show_message('No dataset loaded.\nUse File > Open...')
            return
        self.pane.redraw = self.safe_draw
        self.pane.status_hook = lambda text: self.app.status(text, error=True)
        warning = None
        try:
            key = self.plot_key()
            if key != self._plot_key:  # limits/label belong to the old data
                for name in colours.LIMIT_KEYS:
                    self.pane.colour_prefs.pop(name, None)
                self._plot_key = key
            self.draw()
            try:
                colours.apply(self.pane.figure, self.pane.colour_prefs)
            except ValueError as exc:  # e.g. log scale without positive data
                self.pane.colour_prefs.pop('scale', None)
                warning = str(exc)
            self.pane.canvas.draw_idle()
            self.pane.reset_history()
        except Exception as exc:  # report in the plot area, keep GUI alive
            self.pane.show_message(str(exc))
            self.app.status(str(exc), error=True)
        else:
            if warning:
                self.app.status(warning, error=True)
            elif self.app.status_is_error:
                # clear a stale draw error, but keep 'Done in...' messages
                self.app.status('')

    def draw(self):
        raise NotImplementedError

    # -- drafts and text editing ---------------------------------------------
    def get_state(self):
        """The plot settings as a JSON compatible dict (for drafts)."""
        raise NotImplementedError

    def set_state(self, state):
        """Applies settings from :meth:`get_state` and redraws. Raises
        ValueError if the datasets or variables are not available."""
        raise NotImplementedError

    def draft_datasets(self, state):
        return [state['dataset']] if state.get('dataset') else []

    def _use_dataset(self, name):
        if name not in self.ds_combo['values']:
            raise ValueError("The dataset '%s' is not available here." % name)
        self.select_dataset(name)

    @staticmethod
    def _check_choice(value, choices, what):
        if value not in choices:
            raise ValueError("%s '%s' is not available in this dataset." % (
                what, value))

    def edit_labels(self):
        if not any(drafts.editable(i)
                   for i in drafts.axes_info(self.pane.figure)):
            self.app.status('There is no plot to edit yet.', error=True)
            return
        editor = LabelEditor(self, self.pane, self.safe_draw)
        self.wait_window(editor)

    def labelled_combo(self, text, var, command=None, width=30):
        ttk.Label(self.controls, text=text).pack(anchor='w')
        cb = ttk.Combobox(self.controls, textvariable=var,
                          state='readonly', width=width)
        cb.pack(anchor='w', pady=(0, 8))
        cb.bind('<<ComboboxSelected>>',
                lambda e: (command or self.safe_draw)())
        return cb


# ---------------------------------------------------------------------------
class WaveformTab(Tab):
    kinds = (model.WAVEFORM,)

    def __init__(self, app):
        super().__init__(app)
        self.indices = np.array([], int)
        self.pos = 0

        c = self.controls
        # Record navigation
        nav = ttk.LabelFrame(c, text='Record', padding=6)
        nav.pack(fill='x', pady=(0, 8))
        self.record_label = ttk.Label(nav, text='-')
        self.record_label.pack(anchor='w')
        self.scale = ttk.Scale(nav, from_=0, to=0, orient='horizontal',
                               command=self._on_scale)
        self.scale.pack(fill='x', pady=4)
        buttons = ttk.Frame(nav)
        buttons.pack(fill='x')
        for text, step in (('<<', -10), ('<', -1), ('>', 1), ('>>', 10)):
            ttk.Button(buttons, text=text, width=4,
                       command=lambda s=step: self.step(s)).pack(
                side='left', expand=True)
        goto = ttk.Frame(nav)
        goto.pack(fill='x', pady=(6, 0))
        ttk.Label(goto, text='Go to event #').pack(side='left')
        self.goto_var = tk.StringVar()
        entry = ttk.Entry(goto, textvariable=self.goto_var, width=8)
        entry.pack(side='left', padx=4)
        entry.bind('<Return>', lambda e: self.goto_entry())
        ttk.Label(nav, text='Arrow keys: step (Shift: x10)',
                  style='Muted.TLabel').pack(anchor='w', pady=(4, 0))

        # Record filter
        flt = ttk.LabelFrame(c, text='Only show records where', padding=6)
        flt.pack(fill='x', pady=(0, 8))
        self.filter_var = tk.StringVar(value=NONE)
        self.filter_combo = ttk.Combobox(flt, textvariable=self.filter_var,
                                         state='readonly', width=26)
        self.filter_combo.pack(anchor='w')
        row = ttk.Frame(flt)
        row.pack(fill='x', pady=4)
        self.fmin, self.fmax = tk.StringVar(), tk.StringVar()
        ttk.Entry(row, textvariable=self.fmin, width=8).pack(side='left')
        ttk.Label(row, text=' <= value <= ').pack(side='left')
        ttk.Entry(row, textvariable=self.fmax, width=8).pack(side='left')
        ttk.Button(flt, text='Apply filter',
                   command=self.apply_filter).pack(anchor='w')

        # Channels
        chf = ttk.LabelFrame(c, text='Channels', padding=6)
        chf.pack(fill='x', pady=(0, 8))
        self.chan_vars = []
        for i in range(8):
            order = [0, 4, 1, 5, 2, 6, 3, 7][i]
            var = tk.BooleanVar(value=order in (0, 1, 2, 3))
            self.chan_vars.append((order, var))
            ttk.Checkbutton(chf, text=model.CHANNEL_NAMES[order],
                            variable=var, command=self.safe_draw).grid(
                row=i // 2, column=i % 2, sticky='w')
        self.fit_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(c, text='Show fits / split positions',
                        variable=self.fit_var,
                        command=self.safe_draw).pack(anchor='w')

        # Side: all values of the current record
        ttk.Label(self.side, text='Values for this record').pack(anchor='w')
        self.info_filter = tk.StringVar()
        self.info_filter.trace_add('write', lambda *a: self.refresh_info())
        ttk.Entry(self.side, textvariable=self.info_filter).pack(fill='x')
        frame = ttk.Frame(self.side)
        frame.pack(fill='both', expand=True, pady=4)
        self.info = ttk.Treeview(frame, columns=('value',), height=20,
                                 selectmode='browse')
        self.info.heading('#0', text='Variable')
        self.info.heading('value', text='Value')
        self.info.column('#0', width=150)
        self.info.column('value', width=110)
        sb = ttk.Scrollbar(frame, command=self.info.yview)
        self.info.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self.info.pack(side='left', fill='both', expand=True)

    @property
    def event(self):
        if len(self.indices) == 0:
            return None
        return int(self.indices[self.pos])

    def on_dataset_changed(self):
        ds = self.ds
        if ds is None:
            self.indices = np.array([], int)
            self.safe_draw()
            return
        self.filter_combo['values'] = [NONE] + model.scalar_vars(
            ds, numeric_only=True)
        self.filter_var.set(NONE)
        self.fmin.set('')
        self.fmax.set('')
        self.apply_filter()

    def apply_filter(self):
        ds = self.ds
        if ds is None:
            return
        try:
            name = self.filter_var.get()
            name = None if name == NONE else name
            vmin = float(self.fmin.get()) if self.fmin.get().strip() else None
            vmax = float(self.fmax.get()) if self.fmax.get().strip() else None
            self.indices = model.record_filter(ds, name, vmin, vmax)
        except ValueError as exc:
            self.app.status(str(exc), error=True)
            return
        self.scale.configure(to=max(len(self.indices) - 1, 0))
        self.show(0)
        if len(self.indices) == 0:
            self.app.status('No records match the filter.', error=True)

    def _on_scale(self, value):
        pos = int(round(float(value)))
        if pos != self.pos:
            self.show(pos)

    def step(self, n):
        self.show(self.pos + n)

    def show(self, pos):
        if len(self.indices) == 0:
            self.pos = 0
            self.record_label.configure(text='No records')
            self.safe_draw()
            self.refresh_info()
            return
        self.pos = int(min(max(pos, 0), len(self.indices) - 1))
        self.scale.set(self.pos)
        self.record_label.configure(
            text='Event %d  (%d of %d shown)' % (
                self.event, self.pos + 1, len(self.indices)))
        self.safe_draw()
        self.refresh_info()

    def goto_entry(self):
        try:
            self.goto_event(int(self.goto_var.get()))
        except ValueError:
            self.app.status('Enter an integer event number.', error=True)

    def goto_event(self, event_index):
        """Shows a given event_index, resetting the filter if necessary."""
        n = self.ds.sizes['event_index']
        if not 0 <= event_index < n:
            self.app.status('Event must be between 0 and %d.' % (n - 1),
                            error=True)
            return
        if event_index not in self.indices:
            self.filter_var.set(NONE)
            self.fmin.set('')
            self.fmax.set('')
            self.apply_filter()
        self.show(int(np.searchsorted(self.indices, event_index)))

    def draw(self):
        if self.event is None:
            self.pane.show_message('No records to show.')
            return
        chans = [c for c, v in self.chan_vars if v.get()]
        plots.plot_waveforms(self.pane.figure, self.ds, self.event, chans,
                             self.fit_var.get())
        self.pane.figure.suptitle(
            '%s   event %d   %s' % (
                self.ds_var.get(), self.event,
                str(self.ds['time'].values[self.event])[:23]
                if 'time' in self.ds.variables else ''), fontsize=10)

    def get_state(self):
        return {'dataset': self.ds_var.get(), 'event': self.event,
                'filter': {'var': self.filter_var.get(),
                           'min': self.fmin.get(), 'max': self.fmax.get()},
                'channels': [c for c, v in self.chan_vars if v.get()],
                'fit': bool(self.fit_var.get())}

    def set_state(self, state):
        self._use_dataset(state['dataset'])
        flt = state['filter']
        self._check_choice(flt['var'], self.filter_combo['values'],
                           'Variable')
        self.filter_var.set(flt['var'])
        self.fmin.set(flt['min'])
        self.fmax.set(flt['max'])
        for c, v in self.chan_vars:
            v.set(c in state['channels'])
        self.fit_var.set(state['fit'])
        self.apply_filter()
        event = state.get('event')
        if event is not None:
            n = self.ds.sizes['event_index']
            if not 0 <= event < n:
                raise ValueError('Event %d does not exist (the dataset has '
                                 '%d).' % (event, n))
            self.goto_event(event)

    def refresh_info(self):
        self.info.delete(*self.info.get_children())
        if self.ds is None or self.event is None:
            return
        needle = self.info_filter.get().lower()
        for name, text in model.event_table(self.ds, self.event):
            if needle in name.lower():
                self.info.insert('', 'end', text=name, values=(text,))


# ---------------------------------------------------------------------------
class ScatterTab(Tab):
    def __init__(self, app):
        super().__init__(app)
        self.pick = None
        self.mode = tk.StringVar(value='scatter')
        c = self.controls
        box = ttk.LabelFrame(c, text='Plot type', padding=6)
        box.pack(fill='x', pady=(0, 8))
        for text, val in (('Scatter', 'scatter'), ('Histogram of X', 'hist'),
                          ('2-D histogram', 'hist2d')):
            ttk.Radiobutton(box, text=text, value=val, variable=self.mode,
                            command=self.safe_draw).pack(anchor='w')
        self.x_var, self.y_var, self.c_var = (
            tk.StringVar(), tk.StringVar(), tk.StringVar(value=NONE))
        self.x_combo = self.labelled_combo('X variable', self.x_var)
        self.y_combo = self.labelled_combo('Y variable', self.y_var)
        self.c_combo = self.labelled_combo('Colour by (scatter)', self.c_var)
        self.logx, self.logy = tk.BooleanVar(), tk.BooleanVar()
        ttk.Checkbutton(c, text='Log X', variable=self.logx,
                        command=self.safe_draw).pack(anchor='w')
        ttk.Checkbutton(c, text='Log Y', variable=self.logy,
                        command=self.safe_draw).pack(anchor='w')
        row = ttk.Frame(c)
        row.pack(anchor='w', pady=8)
        ttk.Label(row, text='Bins').pack(side='left')
        self.bins = tk.IntVar(value=50)
        sp = ttk.Spinbox(row, from_=5, to=500, textvariable=self.bins,
                         width=5, command=self.safe_draw)
        sp.pack(side='left', padx=4)
        sp.bind('<Return>', lambda e: self.safe_draw())
        self.hint = ttk.Label(c, text='', style='Muted.TLabel', wraplength=220)
        self.hint.pack(anchor='w')
        self.pane.canvas.mpl_connect('button_press_event', self.on_click)

    def on_dataset_changed(self):
        ds = self.ds
        if ds is not None:
            names = model.scalar_vars(ds)
            self.x_combo['values'] = names
            self.y_combo['values'] = names
            self.c_combo['values'] = [NONE] + model.scalar_vars(
                ds, numeric_only=True)
            self.c_var.set(NONE)
            x, y = self._defaults(names)
            self.x_var.set(x)
            self.y_var.set(y)
            self.hint.configure(
                text='Double-click a point to open its waveform.'
                if model.classify(ds) == model.WAVEFORM else '')
        self.safe_draw()

    def plot_key(self):
        return (self.ds_var.get(), self.mode.get(), self.c_var.get(),
                self.x_var.get(), self.y_var.get())

    def get_state(self):
        return {'dataset': self.ds_var.get(), 'mode': self.mode.get(),
                'x': self.x_var.get(), 'y': self.y_var.get(),
                'color': self.c_var.get(), 'logx': bool(self.logx.get()),
                'logy': bool(self.logy.get()), 'bins': int(self.bins.get())}

    def set_state(self, state):
        self._use_dataset(state['dataset'])
        for key, combo in (('x', self.x_combo), ('y', self.y_combo),
                           ('color', self.c_combo)):
            self._check_choice(state[key], combo['values'], 'Variable')
        self.mode.set(state['mode'])
        self.x_var.set(state['x'])
        self.y_var.set(state['y'])
        self.c_var.set(state['color'])
        self.logx.set(state['logx'])
        self.logy.set(state['logy'])
        self.bins.set(state['bins'])
        self.safe_draw()

    @staticmethod
    def _defaults(names):
        for a, b in (('PkHt_ch0', 'PkHt_ch1'), ('ScatDiaSO4', 'sootDiam'),
                     ('time', None)):
            if a in names and (b is None or b in names):
                rest = [n for n in names if n != a]
                return a, (b or (rest[0] if rest else a))
        return names[0], names[1 if len(names) > 1 else 0]

    def draw(self):
        self.pick = None
        if not self.x_var.get():
            raise ValueError('This dataset has no 1-D variables to plot.')
        color = self.c_var.get()
        ax, idx, xs, ys = plots.plot_scatter(
            self.pane.figure, self.ds, self.x_var.get(), self.y_var.get(),
            color=None if color == NONE else color, mode=self.mode.get(),
            logx=self.logx.get(), logy=self.logy.get(),
            bins=max(int(self.bins.get()), 1))
        if idx is not None:
            self.pick = (ax, idx, xs, ys)

    @staticmethod
    def _numeric(a):
        return mdates.date2num(a) if a.dtype.kind == 'M' else a

    def on_click(self, event):
        if (self.pick is None or not event.dblclick or event.button != 1
                or self.pane.toolbar.mode
                or model.classify(self.ds) != model.WAVEFORM):
            return
        ax, idx, xs, ys = self.pick
        if event.inaxes is not ax:
            return
        pts = ax.transData.transform(
            np.column_stack([self._numeric(xs), self._numeric(ys)]))
        dist = np.hypot(pts[:, 0] - event.x, pts[:, 1] - event.y)
        k = int(np.argmin(dist))
        if dist[k] < 20:
            self.app.open_waveform(self.ds_var.get(), int(idx[k]))


# ---------------------------------------------------------------------------
class TimeSeriesTab(Tab):
    """
    Lines are remembered as (dataset, variable) pairs, so lines from several
    datasets can be overlaid by switching the dataset between selections.
    """
    MAX_OWN_AXES = 8

    def __init__(self, app):
        super().__init__(app)
        self.selected = []  # [(dataset name, variable)]
        self.visible = []
        self.all_names = []
        c = self.controls
        ttk.Label(c, text='Filter variables').pack(anchor='w')
        self.filter_var = tk.StringVar()
        self.filter_var.trace_add('write', lambda *a: self.fill_list())
        ttk.Entry(c, textvariable=self.filter_var).pack(fill='x', pady=(0, 4))
        frame = ttk.Frame(c)
        frame.pack(fill='both', expand=True)
        self.listbox = tk.Listbox(frame, selectmode='extended', height=12,
                                  width=32, exportselection=False)
        sb = ttk.Scrollbar(frame, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self.listbox.pack(side='left', fill='both', expand=True)
        self.listbox.bind('<<ListboxSelect>>', self.on_select)
        ttk.Label(c, text='Ctrl/Shift-click to select several. Switch '
                  'dataset to add lines from another one.',
                  style='Muted.TLabel', wraplength=230).pack(anchor='w',
                                                              pady=(4, 6))

        box = ttk.LabelFrame(c, text='Lines on the plot', padding=4)
        box.pack(fill='x')
        lines = ttk.Frame(box)
        lines.pack(fill='x')
        self.lines_box = tk.Listbox(lines, height=5, width=32,
                                    selectmode='extended',
                                    exportselection=False)
        lsb = ttk.Scrollbar(lines, command=self.lines_box.yview)
        self.lines_box.configure(yscrollcommand=lsb.set)
        lsb.pack(side='right', fill='y')
        self.lines_box.pack(side='left', fill='x', expand=True)
        row = ttk.Frame(box)
        row.pack(fill='x', pady=(4, 0))
        ttk.Button(row, text='Remove', command=self.remove_lines).pack(
            side='left', expand=True, fill='x')
        ttk.Button(row, text='Clear all', command=self.clear_lines).pack(
            side='left', expand=True, fill='x')

        lay = ttk.LabelFrame(c, text='Layout', padding=4)
        lay.pack(fill='x', pady=(6, 0))
        self.layout = tk.StringVar(value=plots.LAYOUT_PANELS)
        for text, val in (('Separate panels', plots.LAYOUT_PANELS),
                          ('One plot, shared y-axis', plots.LAYOUT_OVERLAY),
                          ('One plot, y-axis for each line',
                           plots.LAYOUT_AXES)):
            ttk.Radiobutton(lay, text=text, value=val, variable=self.layout,
                            command=self.safe_draw).pack(anchor='w')
        self.markers = tk.BooleanVar()
        ttk.Checkbutton(c, text='Show markers', variable=self.markers,
                        command=self.safe_draw).pack(anchor='w', pady=(6, 0))

    # -- datasets -----------------------------------------------------------
    def refresh(self):
        before = list(self.selected)
        names = set(self.session.datasets)
        self.selected = [(d, v) for d, v in self.selected if d in names]
        super().refresh()
        self.fill_lines()
        if self.selected != before:
            self.safe_draw()

    def on_dataset_changed(self):
        ds = self.ds
        self.all_names = [n for n in model.scalar_vars(ds, numeric_only=True)
                          ] if ds is not None else []
        self.fill_list()
        self.safe_draw()

    def safe_draw(self):
        if not self.selected and self.ds is None:
            self.pane.show_message('No dataset loaded.\nUse File > Open...')
            return
        super().safe_draw()

    # -- selection ----------------------------------------------------------
    def fill_list(self):
        needle = self.filter_var.get().lower()
        current = self.ds_var.get()
        self.visible = [n for n in self.all_names if needle in n.lower()]
        self.listbox.delete(0, 'end')
        for i, n in enumerate(self.visible):
            self.listbox.insert('end', n)
            if (current, n) in self.selected:
                self.listbox.selection_set(i)

    def fill_lines(self):
        self.lines_box.delete(0, 'end')
        for dsname, var in self.selected:
            self.lines_box.insert('end', '%s   (%s)' % (
                var, self._short(dsname)))

    @staticmethod
    def _short(name, width=30):
        return name if len(name) <= width else name[:width - 1] + '\u2026'

    def on_select(self, event=None):
        current = self.ds_var.get()
        chosen = {self.visible[i] for i in self.listbox.curselection()}
        # lines of this dataset that are hidden by the filter stay as they are
        keep = [(d, v) for d, v in self.selected
                if d != current or v not in self.visible]
        new = [(current, v) for v in self.visible if v in chosen]
        # keep the order lines were added in
        old = [(d, v) for d, v in self.selected if (d, v) in keep + new]
        self.selected = old + [x for x in new if x not in old]
        self.fill_lines()
        self.safe_draw()

    def remove_lines(self):
        drop = set(self.lines_box.curselection())
        self.selected = [x for i, x in enumerate(self.selected)
                         if i not in drop]
        self.fill_lines()
        self.fill_list()
        self.safe_draw()

    def clear_lines(self):
        self.selected = []
        self.fill_lines()
        self.fill_list()
        self.safe_draw()

    # -- drafts -------------------------------------------------------------
    def get_state(self):
        return {'dataset': self.ds_var.get(),
                'lines': [list(x) for x in self.selected],
                'layout': self.layout.get(),
                'markers': bool(self.markers.get())}

    def draft_datasets(self, state):
        names = []
        for dsname, _ in state['lines']:
            if dsname not in names:
                names.append(dsname)
        return names

    def set_state(self, state):
        lines = [tuple(x) for x in state['lines']]
        for dsname, var in lines:
            ds = self.session.get(dsname)
            if ds is None:
                raise ValueError("The dataset '%s' is not loaded." % dsname)
            self._check_choice(var, model.scalar_vars(ds, numeric_only=True),
                               "Variable in '%s'" % dsname)
        self.layout.set(state['layout'])
        self.markers.set(state['markers'])
        self.selected = lines
        if state.get('dataset') in self.ds_combo['values']:
            self.select_dataset(state['dataset'])
        self.fill_lines()
        self.fill_list()
        self.safe_draw()

    # -- drawing ------------------------------------------------------------
    def series(self):
        several = len({d for d, _ in self.selected}) > 1
        return [(self.session.get(d), v,
                 '%s [%s]' % (v, self._short(d, 24)) if several else v)
                for d, v in self.selected]

    def draw(self):
        layout = self.layout.get()
        if layout == plots.LAYOUT_AXES and \
                len(self.selected) > self.MAX_OWN_AXES:
            raise ValueError('At most %d lines can each have their own '
                             'y-axis; use separate panels or a shared '
                             'axis.' % self.MAX_OWN_AXES)
        plots.plot_series(self.pane.figure, self.series(), layout,
                          self.markers.get())


# ---------------------------------------------------------------------------
class PSDTab(Tab):
    kinds = (model.PSD,)

    def __init__(self, app):
        super().__init__(app)
        self.time_index = None
        self.axes = None
        self.var = tk.StringVar()
        self.var_combo = self.labelled_combo('Distribution', self.var,
                                             self.on_var_changed)
        self.logc, self.logy = tk.BooleanVar(value=True), tk.BooleanVar()
        self.logv = tk.BooleanVar()
        ttk.Checkbutton(self.controls, text='Log colour scale',
                        variable=self.logc,
                        command=self._colour_scale_checkbox).pack(anchor='w')
        ttk.Checkbutton(self.controls, text='Log diameter axis',
                        variable=self.logy,
                        command=self.safe_draw).pack(anchor='w')
        ttk.Checkbutton(self.controls, text='Log y axis (distribution plot)',
                        variable=self.logv,
                        command=self.safe_draw).pack(anchor='w')
        nav = ttk.Frame(self.controls)
        nav.pack(anchor='w', pady=8)
        ttk.Button(nav, text='< Earlier', width=9,
                   command=lambda: self.move(-1)).pack(side='left')
        ttk.Button(nav, text='Later >', width=9,
                   command=lambda: self.move(1)).pack(side='left')
        ttk.Label(self.controls, text='Click the image to compare a single '
                  'time with the mean.', style='Muted.TLabel',
                  wraplength=220).pack(anchor='w')
        self.pane.on_click(self.on_click)

    def on_dataset_changed(self):
        self.time_index = None
        ds = self.ds
        names = model.grid_vars(ds) if ds is not None else []
        self.var_combo['values'] = names
        self.var.set(names[0] if names else '')
        self.safe_draw()

    def on_var_changed(self):
        self.safe_draw()

    def _colour_scale_checkbox(self):
        # the checkbox and the right-click menu set the same thing: the
        # latest choice wins
        self.pane.colour_prefs.pop('scale', None)
        self.safe_draw()

    def move(self, step):
        if self.ds is None:
            return
        n = self.ds.sizes['time']
        base = n // 2 if self.time_index is None else self.time_index
        self.time_index = int(min(max(base + step, 0), n - 1))
        self.safe_draw()

    def draw(self):
        if not self.var.get():
            raise ValueError('This dataset has no (time, num_bins) '
                             'distributions.')
        scale = self.pane.colour_prefs.get('scale')
        if scale:  # chosen from the colour bar menu: keep the checkbox true
            self.logc.set(scale == 'log')
        self.axes = plots.plot_psd(self.pane.figure, self.ds, self.var.get(),
                                   self.time_index, self.logc.get(),
                                   self.logy.get(), self.logv.get())

    def plot_key(self):
        return (self.ds_var.get(), self.var.get())

    def get_state(self):
        return {'dataset': self.ds_var.get(), 'var': self.var.get(),
                'logc': bool(self.logc.get()), 'logy': bool(self.logy.get()),
                'logv': bool(self.logv.get()), 'time_index': self.time_index}

    def set_state(self, state):
        self._use_dataset(state['dataset'])
        self._check_choice(state['var'], self.var_combo['values'],
                           'Distribution')
        idx = state.get('time_index')
        if idx is not None and not 0 <= idx < self.ds.sizes['time']:
            raise ValueError('Time step %d does not exist (the dataset has '
                             '%d).' % (idx, self.ds.sizes['time']))
        self.var.set(state['var'])
        self.logc.set(state['logc'])
        self.logy.set(state['logy'])
        self.logv.set(state['logv'])
        self.time_index = idx
        self.safe_draw()

    def on_click(self, event):
        if (self.axes is None or event.inaxes is not self.axes[0]
                or self.pane.toolbar.mode or event.xdata is None):
            return
        clicked = np.datetime64(
            mdates.num2date(event.xdata).replace(tzinfo=None), 'ns')
        times = self.ds['time'].values.astype('datetime64[ns]')
        self.time_index = int(np.argmin(np.abs(times - clicked)))
        self.safe_draw()


# ---------------------------------------------------------------------------
class InfoTab(Tab):
    supports_drafts = False

    def __init__(self, app):
        super().__init__(app)
        cols = ('dims', 'shape', 'dtype', 'units', 'long_name')
        # replace the plot pane by the variable table
        self.pane.pack_forget()
        right = ttk.Frame(self)
        right.pack(side='left', fill='both', expand=True, padx=(0, 8),
                   pady=8)
        self.tree = ttk.Treeview(right, columns=cols, selectmode='browse')
        self.tree.heading('#0', text='Variable')
        self.tree.column('#0', width=200)
        for col, w in zip(cols, (140, 110, 80, 80, 260)):
            self.tree.heading(col, text=col)
            self.tree.column(col, width=w)
        sb = ttk.Scrollbar(right, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.summary = ttk.Label(right, text='', wraplength=900)
        self.summary.pack(side='bottom', fill='x', pady=4)
        sb.pack(side='right', fill='y')
        self.tree.pack(side='left', fill='both', expand=True)
        self.tree.bind('<<TreeviewSelect>>', self.on_select)
        self.attrs = tk.Text(self.side, width=40, height=20, wrap='word')
        ttk.Label(self.side, text='Global attributes').pack(anchor='w')
        self.attrs.pack(fill='both', expand=True)

    def on_dataset_changed(self):
        self.tree.delete(*self.tree.get_children())
        self.attrs.configure(state='normal')
        self.attrs.delete('1.0', 'end')
        ds = self.ds
        if ds is None:
            return
        for name, da in ds.variables.items():
            self.tree.insert('', 'end', iid=str(name), text=str(name),
                             values=(', '.join(map(str, da.dims)),
                                     str(da.shape), str(da.dtype),
                                     da.attrs.get('units', ''),
                                     da.attrs.get('long_name', '')))
        text = '\n'.join('%s: %s' % kv for kv in ds.attrs.items())
        self.attrs.insert('1.0', text or '(none)')
        self.attrs.configure(state='disabled')
        self.summary.configure(text='%s dataset: %s' % (
            model.classify(ds), ', '.join('%s=%d' % kv
                                          for kv in ds.sizes.items())))

    def on_select(self, event=None):
        sel = self.tree.selection()
        if sel and self.ds is not None:
            self.summary.configure(
                text=model.variable_summary(self.ds, sel[0]))

    def safe_draw(self):
        pass


# ---------------------------------------------------------------------------
class LimitsDialog(tk.Toplevel):
    """Asks for the colour limits; an empty box means automatic."""

    def __init__(self, master, vmin, vmax, shown):
        super().__init__(master)
        self.title('Colour limits')
        self.transient(master.winfo_toplevel())
        self.result = None
        self.vmin = tk.StringVar(value='' if vmin is None else '%g' % vmin)
        self.vmax = tk.StringVar(value='' if vmax is None else '%g' % vmax)
        for row, (text, var) in enumerate((('Minimum', self.vmin),
                                           ('Maximum', self.vmax))):
            ttk.Label(self, text=text).grid(row=row, column=0, padx=8,
                                            pady=4, sticky='w')
            ttk.Entry(self, textvariable=var, width=14).grid(
                row=row, column=1, padx=8)
        ttk.Label(self, text='Now showing %g to %g. Leave a box empty for '
                  'automatic.' % shown, style='Muted.TLabel').grid(
            row=2, column=0, columnspan=2, padx=8, pady=(4, 0))
        btns = ttk.Frame(self)
        btns.grid(row=3, column=0, columnspan=2, pady=8)
        ttk.Button(btns, text='OK', command=self.ok).pack(side='left',
                                                          padx=4)
        ttk.Button(btns, text='Cancel', command=self.destroy).pack(
            side='left')
        self.grab_set()

    def ok(self):
        values = []
        for var in (self.vmin, self.vmax):
            text = var.get().strip()
            try:
                values.append(float(text) if text else None)
            except ValueError:
                messagebox.showerror('Colour limits', "'%s' is not a number."
                                     % text, parent=self)
                return
        lo, hi = values
        if lo is not None and hi is not None and lo >= hi:
            messagebox.showerror('Colour limits', 'The minimum must be below '
                                 'the maximum.', parent=self)
            return
        self.result = (lo, hi)
        self.destroy()


# ---------------------------------------------------------------------------
class LabelEditor(tk.Toplevel):
    """Dialog to edit the figure title and the titles/labels of each plot."""

    def __init__(self, master, pane, on_reset):
        super().__init__(master)
        self.title('Edit titles and labels')
        self.transient(master)
        self.pane, self.on_reset = pane, on_reset
        self.infos = [i for i in drafts.axes_info(pane.figure)
                      if i['kind'] != drafts.HIDDEN]
        self.suptitle = tk.StringVar(value=pane.figure.get_suptitle())
        ttk.Label(self, text='Figure title').grid(row=0, column=0, padx=8,
                                                  pady=(8, 4), sticky='w')
        ttk.Entry(self, textvariable=self.suptitle, width=60).grid(
            row=0, column=1, columnspan=3, padx=8, pady=(8, 4), sticky='ew')
        for col, text in enumerate(('Plot', 'Title', 'X label', 'Y label')):
            ttk.Label(self, text=text, font=('TkDefaultFont', 11, 'bold')
                      ).grid(row=1, column=col, padx=8, pady=(8, 2),
                             sticky='w')
        self.vars = {}
        mains = 0
        for row, info in enumerate(self.infos, start=2):
            if info['kind'] == drafts.MAIN:
                mains += 1
                name = 'Plot %d' % mains
            elif info['kind'] == drafts.TWIN:
                name = 'Plot %d, extra y-axis' % mains
            else:
                name = 'Colour bar'
            ttk.Label(self, text=name).grid(row=row, column=0, padx=8,
                                            pady=2, sticky='w')
            for col, field in enumerate(('title', 'xlabel', 'ylabel'),
                                        start=1):
                var = tk.StringVar(value=info[field])
                self.vars[(info['index'], field)] = var
                ttk.Entry(self, textvariable=var, width=28,
                          state='normal' if field in drafts.editable(info)
                          else 'disabled').grid(row=row, column=col, padx=4,
                                                pady=2)
        last = len(self.infos) + 2
        ttk.Label(self, text='Changes apply to this plot until it is redrawn '
                  '(for example when a setting changes). Use Save draft to '
                  'keep them.', style='Muted.TLabel').grid(
            row=last, column=0, columnspan=4, padx=8, pady=(8, 0),
            sticky='w')
        btns = ttk.Frame(self)
        btns.grid(row=last + 1, column=0, columnspan=4, pady=10)
        ttk.Button(btns, text='OK', command=self.ok).pack(side='left',
                                                          padx=4)
        ttk.Button(btns, text='Apply', command=self.apply).pack(side='left',
                                                                padx=4)
        ttk.Button(btns, text='Reset to defaults',
                   command=self.reset).pack(side='left', padx=4)
        ttk.Button(btns, text='Cancel', command=self.destroy).pack(
            side='left', padx=4)
        self.grab_set()

    def apply(self):
        rows = []
        for info in self.infos:
            row = {'index': info['index'], 'kind': info['kind'],
                   'title_loc': info['title_loc']}
            for field in drafts.editable(info):
                row[field] = self.vars[(info['index'], field)].get()
            rows.append(row)
        drafts.apply_text(self.pane.figure, self.suptitle.get(), rows)
        for row in rows:
            if row['kind'] == drafts.COLORBAR:
                self.pane.colour_prefs['label'] = row['ylabel']
        self.pane.canvas.draw_idle()

    def ok(self):
        self.apply()
        self.destroy()

    def reset(self):
        self.destroy()
        self.on_reset()


# ---------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self, paths=()):
        super().__init__()
        self.title('PySP2 Data Explorer')
        self.geometry('1400x850')
        self.session = model.Session()
        self._setup_styles()
        self.results = queue.Queue()
        self.messages = queue.Queue()
        self.task_start, self.task_text = 0.0, ''
        self.task_done = self.task_total = None
        self.busy = False

        self._build_menu()
        self._build_status()
        body = ttk.PanedWindow(self, orient='horizontal')
        body.pack(fill='both', expand=True)
        self._build_sidebar(body)
        self.notebook = ttk.Notebook(body)
        body.add(self.notebook, weight=1)

        self.tabs = {
            'Waveforms': WaveformTab(self),
            'Scatter / histogram': ScatterTab(self),
            'Time series': TimeSeriesTab(self),
            'Size distributions': PSDTab(self),
            'Variables': InfoTab(self),
        }
        for title, tab in self.tabs.items():
            self.notebook.add(tab, text=title)

        self.session.subscribe(self.on_session_changed)
        self.bind('<Left>', lambda e: self._key_step(-1, e))
        self.bind('<Right>', lambda e: self._key_step(1, e))
        self.bind('<Shift-Left>', lambda e: self._key_step(-10, e))
        self.bind('<Shift-Right>', lambda e: self._key_step(10, e))
        self.on_session_changed()
        if paths:
            self.after(100, lambda: self.open_paths(list(paths)))

    # -- layout -----------------------------------------------------------
    def _setup_styles(self):
        """Label styles whose colours stay readable in dark mode. Normal
        text keeps the theme's own colour, which follows the system."""
        self.dark = is_dark_background(self)
        colors = text_colors(self.dark)
        style = ttk.Style(self)
        style.configure('Muted.TLabel', foreground=colors['muted'])
        style.configure('StatusError.TLabel', foreground=colors['error'])

    def _build_menu(self):
        bar = tk.Menu(self)
        file = tk.Menu(bar, tearoff=False)
        file.add_command(label='Open files...', command=self.cmd_open)
        file.add_command(label='Open particle .dat...',
                         command=lambda: self.cmd_open_dat('particle'))
        file.add_command(label='Open concentration .dat...',
                         command=lambda: self.cmd_open_dat('conc'))
        file.add_command(label='Load probe config (.ini)...',
                         command=self.cmd_open_ini)
        file.add_separator()
        file.add_command(label='Load particle calibration (.cal)...',
                         command=self.cmd_open_cal)
        file.add_command(label='View calibration coefficients...',
                         command=self.cmd_view_cal)
        file.add_command(label='Revert to default calibration',
                         command=lambda: self.session.set_calibration(None))
        file.add_separator()
        file.add_command(label='Save selected dataset as netCDF...',
                         command=self.cmd_save)
        file.add_command(label='Save selected dataset as intermediate '
                               '.dat...', command=self.cmd_save_dat)
        file.add_command(label='Export selected dataset as ARM aossp2.a0 '
                               'netCDF...', command=self.cmd_export_a0)
        file.add_command(label='Close selected dataset(s)',
                         command=self.cmd_close)
        file.add_separator()
        file.add_command(label='Quit', command=self.destroy)
        bar.add_cascade(label='File', menu=file)
        analysis = tk.Menu(bar, tearoff=False)
        analysis.add_command(label='Process raw waveforms...',
                             command=self.cmd_process)
        analysis.add_command(label='Convert .sp2b files to .dat / ARM '
                                   'a0 netCDF...',
                             command=self.cmd_convert)
        analysis.add_command(label='Convert .dat files to ARM a0 netCDF...',
                             command=self.cmd_dat_to_a0)
        analysis.add_command(label='Calculate sizes and masses from '
                                   'particle (.dat) data',
                             command=self.cmd_calibrate)
        analysis.add_command(label='Batch: raw files to particle data...',
                             command=self.cmd_batch)
        analysis.add_separator()
        analysis.add_command(label='Compute size distributions...',
                             command=self.cmd_psd)
        bar.add_cascade(label='Analysis', menu=analysis)
        figure = tk.Menu(bar, tearoff=False)
        figure.add_command(label='Edit titles and labels...',
                           command=lambda: self._figure_tab(
                               lambda t: t.edit_labels()))
        figure.add_command(label='Save image...',
                           command=lambda: self._figure_tab(
                               lambda t: t.pane.toolbar.save_figure()))
        figure.add_separator()
        figure.add_command(label='Save draft figure...',
                           command=self.cmd_save_draft)
        figure.add_command(label='Load draft figure...',
                           command=self.cmd_load_draft)
        bar.add_cascade(label='Figure', menu=figure)
        self.config(menu=bar)

    def _build_status(self):
        bar = ttk.Frame(self)
        bar.pack(side='bottom', fill='x')
        self.status_label = ttk.Label(bar, text='', anchor='w')
        self.status_label.pack(side='left', fill='x', expand=True, padx=6)
        self.progress = ttk.Progressbar(bar, mode='indeterminate', length=120)

    def _build_sidebar(self, body):
        side = ttk.Frame(body, padding=8, width=240)
        ttk.Label(side, text='Loaded datasets').pack(anchor='w')
        self.dataset_list = tk.Listbox(side, height=12, width=32,
                                       exportselection=False,
                                       selectmode='extended')
        self.dataset_list.pack(fill='x', pady=4)
        row = ttk.Frame(side)
        row.pack(fill='x')
        ttk.Button(row, text='Open...', command=self.cmd_open).pack(
            side='left', expand=True, fill='x')
        ttk.Button(row, text='Close', command=self.cmd_close).pack(
            side='left', expand=True, fill='x')
        self.config_label = ttk.Label(side, text='', wraplength=220,
                                      style='Muted.TLabel')
        self.config_label.pack(anchor='w', pady=(12, 0))
        self.cal_label = ttk.Label(side, text='', wraplength=220,
                                   style='Muted.TLabel')
        self.cal_label.pack(anchor='w', pady=(8, 2))
        ttk.Button(side, text='Load calibration (.cal)...',
                   command=self.cmd_open_cal).pack(fill='x')
        body.add(side, weight=0)

    # -- state --------------------------------------------------------------
    status_is_error = False

    def status(self, text, error=False):
        self.status_is_error = error
        self.status_label.configure(
            text=text, style='StatusError.TLabel' if error else 'TLabel')

    def on_session_changed(self):
        self.listed = list(self.session.datasets)
        self.dataset_list.delete(0, 'end')
        for name in self.listed:
            self.dataset_list.insert(
                'end', '%s  [%s]' % (name, model.classify(
                    self.session.datasets[name])))
        cfg = self.session.config_path
        self.config_label.configure(
            text='Probe config: ' + (os.path.basename(cfg) if cfg else
                                     'none loaded (needed to process raw '
                                     'waveforms)'))
        self.cal_label.configure(
            text='Particle calibration: ' + self.session.calibration_name())
        for tab in self.tabs.values():
            tab.refresh()

    def selected_name(self):
        sel = self.dataset_list.curselection()
        if sel:
            return self.listed[sel[0]]
        return self.listed[-1] if self.listed else None

    def _key_step(self, n, event):
        if self.notebook.select() != str(self.tabs['Waveforms']):
            return
        if isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text)):
            return
        self.tabs['Waveforms'].step(n)

    def open_waveform(self, name, event_index):
        tab = self.tabs['Waveforms']
        tab.select_dataset(name)
        tab.goto_event(event_index)
        self.notebook.select(tab)

    def show_dataset(self, name):
        """Selects ``name`` in the most relevant tab."""
        kind = model.classify(self.session.get(name))
        title = {model.WAVEFORM: 'Waveforms', model.PSD: 'Size distributions',
                 model.TIMESERIES: 'Time series',
                 model.TABLE: 'Scatter / histogram'}[kind]
        for tab in self.tabs.values():
            tab.select_dataset(name)
        self.notebook.select(self.tabs[title])

    # -- background tasks ---------------------------------------------------
    def report(self, text, done=None, total=None):
        """Progress callback for worker threads (thread-safe)."""
        self.messages.put((text, done, total))

    @staticmethod
    def _clock(seconds):
        seconds = int(round(seconds))
        h, rem = divmod(seconds, 3600)
        m, sec = divmod(rem, 60)
        return '%d:%02d:%02d' % (h, m, sec) if h else '%d:%02d' % (m, sec)

    def _task_status(self):
        """Status line: counts, elapsed time and ETA first, then the step."""
        elapsed = time.monotonic() - self.task_start
        done, total = self.task_done, self.task_total
        if total:
            info = '%d of %d finished, %d%%, %s elapsed' % (
                done, total, 100 * done / total, self._clock(elapsed))
            if done > 0:
                info += ', about %s left' % self._clock(
                    elapsed / done * (total - done))
        else:
            info = '%s elapsed' % self._clock(elapsed)
        self.status('[%s]  %s' % (info, self.task_text))

    def run_task(self, message, func, on_done):
        if self.busy:
            messagebox.showinfo('Busy', 'Please wait for the current task.')
            return
        self.busy = True
        self.task_start = time.monotonic()
        self.task_text = message
        self.task_done = self.task_total = None
        self._task_status()
        self.progress.configure(mode='indeterminate', value=0)
        self.progress.pack(side='right', padx=6, pady=2)
        self.progress.start(12)

        def work():
            try:
                self.results.put((on_done, func(), None))
            except Exception as exc:
                self.results.put((on_done, None, exc))
        threading.Thread(target=work, daemon=True).start()
        self.after(100, self._poll)

    def _poll(self):
        try:
            while True:
                text, done, total = self.messages.get_nowait()
                self.task_text = text
                if total:
                    if str(self.progress.cget('mode')) != 'determinate':
                        self.progress.stop()
                        self.progress.configure(mode='determinate',
                                                maximum=total)
                    self.progress.configure(maximum=total, value=done or 0)
                    self.task_done, self.task_total = done or 0, total
        except queue.Empty:
            pass
        try:
            on_done, result, exc = self.results.get_nowait()
        except queue.Empty:
            self._task_status()  # keeps the elapsed time ticking
            self.after(100, self._poll)
            return
        elapsed = time.monotonic() - self.task_start
        self.busy = False
        self.progress.stop()
        self.progress.pack_forget()
        if exc is not None:
            self.status(str(exc), error=True)
            messagebox.showerror('Error', str(exc))
        else:
            self.status('Done in %s.' % self._clock(elapsed))
            on_done(result)

    # -- commands -----------------------------------------------------------
    def cmd_open(self):
        paths = filedialog.askopenfilenames(
            title='Open SP2 files',
            filetypes=[('SP2 files', '*.sp2b *.hk *.ini *.dat *.nc'),
                       ('All files', '*.*')])
        if paths:
            self.open_paths(list(paths))

    def open_paths(self, paths):
        def load():
            items = []
            for i, p in enumerate(paths):
                name = os.path.basename(p)
                self.report('Reading %s (%d of %d)...' % (
                    name, i + 1, len(paths)), i, len(paths))
                kind, obj = model.load_file(p)
                items.append((p, kind, obj))
                what = ('probe configuration' if kind == 'config'
                        else model.describe(obj))
                self.report('%s: %s' % (name, what), i + 1, len(paths))
            return items

        def done(items):
            last = None
            for path, kind, obj in items:
                if kind == 'config':
                    self.session.set_config(obj, path)
                    continue
                last = self.session.add(os.path.basename(path), obj,
                                        model.recipe_open(path))
                if path.lower().endswith('.sp2b') and \
                        self.session.config is None:
                    ini = model.find_sibling_ini(path)
                    if ini:
                        self.session.set_config(
                            model.load_file(ini)[1], ini)
            if last:
                self.show_dataset(last)
        self.run_task('Loading %d file(s)...' % len(paths), load, done)

    def cmd_open_dat(self, dat_type):
        paths = filedialog.askopenfilenames(
            title='Open %s .dat' % dat_type,
            filetypes=[('Igor .dat', '*.dat'), ('All files', '*.*')])
        if not paths:
            return
        name = os.path.basename(paths[0]) + (
            ' +%d more' % (len(paths) - 1) if len(paths) > 1 else '')

        recipe = model.recipe_open_dat(list(paths), dat_type)

        def done(ds):
            self.show_dataset(self.session.add(name, ds, recipe))
        self.run_task('Loading...',
                      lambda: model.load_dat(list(paths), dat_type, self.report), done)

    def cmd_open_ini(self):
        self.ask_ini()

    def ask_ini(self):
        path = filedialog.askopenfilename(
            title='Select the probe configuration (.ini) file',
            filetypes=[('INI files', '*.ini'), ('All files', '*.*')])
        if not path:
            return None
        try:
            self.session.set_config(model.load_file(path)[1], path)
        except Exception as exc:
            messagebox.showerror('Error', str(exc))
            return None
        return self.session.config

    def cmd_save(self):
        name = self.selected_name()
        if name is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension='.nc', initialfile=name + '.nc',
            filetypes=[('netCDF', '*.nc')])
        if path:
            self.run_task('Saving...',
                          lambda: self.session.get(name).to_netcdf(path),
                          lambda _: None)

    def selected_names(self):
        """All datasets selected in the sidebar (none if nothing is.)"""
        return [self.listed[i] for i in self.dataset_list.curselection()]

    def cmd_close(self):
        names = self.selected_names()
        if not names:
            self.status('Select the dataset(s) to close in the list '
                        '(Shift/Ctrl-click for several).')
            return
        self.session.remove_many(names)
        self.status('Closed %d dataset(s).' % len(names))

    def _tag(self, ds):
        ds.attrs['calibration'] = self.session.calibration_name()
        return ds

    def cmd_open_cal(self):
        path = filedialog.askopenfilename(
            title='Select a particle calibration (.cal) file',
            filetypes=[('Calibration files', '*.cal *.txt'),
                       ('All files', '*.*')])
        if not path:
            return False
        try:
            cal, overrides = model.load_calibration(path)
        except ValueError as exc:
            messagebox.showerror('Calibration', str(exc))
            return False
        self.session.set_calibration(cal, path)
        self.status('Loaded %d calibration coefficients from %s. Results '
                    'you already processed are not changed.' % (
                        len(overrides), os.path.basename(path)))
        return True

    def cmd_view_cal(self):
        win = tk.Toplevel(self)
        win.title('Calibration: ' + self.session.calibration_name())
        tree = ttk.Treeview(win, columns=('default', 'current'), height=16)
        tree.heading('#0', text='Coefficient')
        tree.heading('default', text='Default')
        tree.heading('current', text='In use')
        for col in ('#0', 'default', 'current'):
            tree.column(col, width=170)
        rows = model.calibration_table(self.session.active_calibration())
        for name, default, cur in rows:
            tree.insert('', 'end', text=name, values=(default, cur))
        tree.pack(fill='both', expand=True, padx=8, pady=8)
        ttk.Label(win, text='%d coefficient(s) differ from the defaults.'
                  % len(rows) if rows else 'Using the default coefficients.'
                  ).pack(pady=(0, 8))

    def _need_config(self):
        return self.session.config or self.ask_ini()

    def cmd_process(self):
        name = self.selected_name()
        ds = self.session.get(name) if name else None
        if ds is None or model.classify(ds) != model.WAVEFORM:
            messagebox.showinfo('Process raw waveforms',
                                'Select a raw waveform (.sp2b) dataset in '
                                'the list first.')
            return
        config = self._need_config()
        if config is None:
            return
        cal = self.session.active_calibration()
        label = self.session.calibration_name()
        recipe = model.recipe_process(
            self.session.source_of(name), self.session.config_path,
            self.session.calibration_path)
        self.run_task(
            'Fitting waveforms and calculating sizes and masses '
            '(calibration: %s)...' % label,
            lambda: model.process_waveforms(ds, config, cal, None,
                                            self.report),
            lambda res: self.show_dataset(self.session.add(
                name + ' (processed)', self._tag(res), recipe)))

    def cmd_calibrate(self):
        name = self.selected_name()
        ds = self.session.get(name) if name else None
        if ds is None or not model.is_intermediate(ds):
            messagebox.showinfo(
                'Calculate sizes and masses',
                'Select a particle dataset with peak statistics in the '
                'list first, for example an intermediate .dat file opened '
                'with File > Open particle .dat.')
            return
        cal = self.session.active_calibration()
        recipe = model.recipe_calibrate(self.session.source_of(name),
                                        self.session.calibration_path)
        self.run_task(
            'Calculating sizes and masses (calibration: %s)...' %
            self.session.calibration_name(),
            lambda: model.calibrate_particles(ds, cal),
            lambda res: self.show_dataset(self.session.add(
                name + ' (calibrated)', self._tag(res), recipe)))

    def cmd_save_dat(self):
        name = self.selected_name()
        ds = self.session.get(name) if name else None
        if ds is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension='.dat', filetypes=[('Igor .dat', '*.dat')])
        if path:
            try:
                model.save_dat(ds, path)
            except Exception as exc:
                messagebox.showerror('Error', str(exc))
            else:
                self.status('Wrote %s' % path)

    # -- draft figures ---------------------------------------------------
    def current_tab(self):
        return self.nametowidget(self.notebook.select())

    def _figure_tab(self, action):
        tab = self.current_tab()
        if not tab.supports_drafts:
            messagebox.showinfo('Figure', 'This tab has no figure.')
            return
        action(tab)

    def save_draft(self, path):
        """Saves the current tab's plot as a draft figure."""
        tab = self.current_tab()
        if not tab.supports_drafts:
            raise ValueError('This tab has no figure to save.')
        if not tab.pane.figure.axes:
            raise ValueError('There is no plot to save yet.')
        state = tab.get_state()
        names = tab.draft_datasets(state)
        drafts.save_draft(path, self.notebook.tab(tab, 'text'), state,
                          tab.pane.figure, names,
                          {n: self.session.source_of(n) for n in names},
                          tab.pane.colour_prefs)

    def load_draft(self, path, on_loaded=None):
        """
        Restores a draft figure. Datasets that the draft used and that are
        not loaded are recreated from the file paths and processing steps
        saved with it (in the background if that takes a while, in which
        case the figure appears when they are ready). ``on_loaded`` is called
        when the figure has been restored. Raises ValueError (before
        anything is changed) if the draft cannot be restored.
        """
        draft = drafts.load_draft(path)
        tab = self.tabs.get(draft['tab'])
        if tab is None or not tab.supports_drafts:
            raise ValueError("The draft was made in a '%s' tab, which does "
                             "not exist." % draft['tab'])
        missing = [d for d in draft['datasets']
                   if d not in self.session.datasets]
        recipes = {d: draft['sources'].get(d) for d in missing}
        unknown = [d for d, r in recipes.items() if not r]
        if unknown:
            raise ValueError(
                'Open these datasets first (the draft does not say how to '
                'recreate them; datasets are matched by name):\n' +
                '\n'.join(unknown))
        resolve = model.make_resolver(os.path.dirname(os.path.abspath(path)))
        absent = model.missing_files(list(recipes.values()), resolve)
        if absent:
            raise ValueError('These files are needed by the draft but cannot '
                             'be found:\n' + '\n'.join(absent))

        def apply():
            self.notebook.select(tab)
            tab.set_state(draft['settings'])
            tab.pane.colour_prefs = dict(draft['colour'])
            tab._plot_key = tab.plot_key()  # keep the saved limits/label
            tab.safe_draw()
            drafts.restore(tab.pane.figure, draft['figure'])
            # Back/Home return to the full view, not the loaded zoom
            tab.pane.toolbar.push_current()
            tab.pane.canvas.draw_idle()
            if on_loaded:
                on_loaded()

        if not missing:
            apply()
            return
        # datasets that are already open are reused, not made again
        have = {model.recipe_key(r): self.session.datasets[n]
                for n, r in self.session.sources.items()
                if n in self.session.datasets}

        def build():
            return {n: model.rebuild(r, resolve, have, self.report)
                    for n, r in recipes.items()}

        def done(built):
            try:
                for name, ds in built.items():
                    self.session.add(name, ds, recipes[name])
                apply()
            except (ValueError, KeyError) as exc:
                self.status(str(exc), error=True)
                messagebox.showerror('Load draft', str(exc))
        self.run_task('Opening the %d dataset(s) used by the draft...' %
                      len(missing), build, done)

    def cmd_save_draft(self):
        tab = self.current_tab()
        if not tab.supports_drafts:
            messagebox.showinfo('Save draft', 'This tab has no figure.')
            return
        path = filedialog.asksaveasfilename(
            title='Save draft figure', defaultextension='.json',
            initialfile='figure-draft.json',
            filetypes=[('PySP2 draft figure', '*.json')])
        if not path:
            return
        try:
            self.save_draft(path)
        except (ValueError, OSError) as exc:
            messagebox.showerror('Save draft', str(exc))
        else:
            self.status('Saved draft figure %s' % path)

    def cmd_load_draft(self):
        path = filedialog.askopenfilename(
            title='Load draft figure',
            filetypes=[('PySP2 draft figure', '*.json'),
                       ('All files', '*.*')])
        if not path:
            return
        try:
            self.load_draft(path, lambda: self.status(
                'Loaded draft figure %s' % os.path.basename(path)))
        except (ValueError, OSError, KeyError) as exc:
            messagebox.showerror('Load draft', str(exc))

    # -- ARM aossp2.a0 / .dat conversion -----------------------------------
    a0_meta = {}  # remembered between commands

    def _options_dialog(self, title, formats=False, initialdir=None,
                        defaults=None):
        """
        Asks for the output folder and the metadata of the ARM a0 files.
        Returns a dict or None if cancelled.
        """
        meta = dict(self.a0_meta)
        meta.update({k: v for k, v in (defaults or {}).items() if v})
        win = tk.Toplevel(self)
        win.title(title)
        win.transient(self)
        win.columnconfigure(1, weight=1)
        row = 0
        want_dat = tk.BooleanVar(value=True)
        want_a0 = tk.BooleanVar(value=True)
        if formats:
            ttk.Label(win, text='Write').grid(row=row, column=0, padx=8,
                                              pady=4, sticky='w')
            box = ttk.Frame(win)
            box.grid(row=row, column=1, sticky='w')
            ttk.Checkbutton(box, text='intermediate .dat',
                            variable=want_dat).pack(side='left')
            ttk.Checkbutton(box, text='ARM aossp2.a0 netCDF',
                            variable=want_a0).pack(side='left', padx=8)
            row += 1
        out = tk.StringVar(value=initialdir or '')
        ttk.Label(win, text='Output folder').grid(row=row, column=0, padx=8,
                                                  pady=4, sticky='w')
        ttk.Entry(win, textvariable=out, width=46).grid(row=row, column=1,
                                                        sticky='ew')
        ttk.Button(win, text='Browse...', command=lambda: out.set(
            filedialog.askdirectory(parent=win, initialdir=out.get() or None)
            or out.get())).grid(row=row, column=2, padx=8)
        row += 1
        ttk.Separator(win).grid(row=row, column=0, columnspan=3,
                                sticky='ew', pady=6)
        row += 1
        ttk.Label(win, text='ARM netCDF metadata (site and facility are '
                  'taken from ARM-style file names when left blank)',
                  style='Muted.TLabel').grid(row=row, column=0, columnspan=3,
                                          padx=8, sticky='w')
        row += 1
        fields = {}
        for key, text in (('site_id', 'Site (e.g. mos)'),
                          ('facility_id', 'Facility (e.g. M1)'),
                          ('platform_id', 'Platform'),
                          ('location_description', 'Location description'),
                          ('lat', 'Latitude [deg N]'),
                          ('lon', 'Longitude [deg E]'),
                          ('alt', 'Altitude [m MSL]'),
                          ('dod_file', 'DOD file (optional)')):
            fields[key] = tk.StringVar(value=str(meta.get(key, '') or ''))
            ttk.Label(win, text=text).grid(row=row, column=0, padx=8, pady=2,
                                           sticky='w')
            ttk.Entry(win, textvariable=fields[key]).grid(
                row=row, column=1, sticky='ew')
            if key == 'dod_file':
                ttk.Button(win, text='Browse...', command=lambda: fields[
                    'dod_file'].set(filedialog.askopenfilename(
                        parent=win, title='aossp2.a0 DOD (.json)') or fields[
                        'dod_file'].get())).grid(row=row, column=2, padx=8)
            row += 1
        ttk.Label(win, text='Without a DOD file the current aossp2.a0 DOD '
                  'is downloaded from ARM.', style='Muted.TLabel').grid(
            row=row, column=0, columnspan=3, padx=8, sticky='w')
        row += 1
        result = {}

        def ok():
            vals = {k: v.get().strip() for k, v in fields.items()}
            for k in ('lat', 'lon', 'alt'):
                try:
                    if vals[k]:
                        float(vals[k])
                except ValueError:
                    messagebox.showerror('Metadata', '%s must be a number.'
                                         % k, parent=win)
                    return
            if not os.path.isdir(out.get()):
                messagebox.showerror('Output folder', 'Choose an existing '
                                     'output folder.', parent=win)
                return
            if formats and not (want_dat.get() or want_a0.get()):
                messagebox.showerror('Write', 'Choose at least one format.',
                                     parent=win)
                return
            result.update(vals)
            result.update(out_dir=out.get(), dat=want_dat.get(),
                          a0=want_a0.get())
            win.destroy()
        btns = ttk.Frame(win)
        btns.grid(row=row, column=0, columnspan=3, pady=10)
        ttk.Button(btns, text='OK', command=ok).pack(side='left', padx=4)
        ttk.Button(btns, text='Cancel', command=win.destroy).pack(
            side='left')
        win.grab_set()
        self.wait_window(win)
        if not result:
            return None
        self.a0_meta = {k: v for k, v in result.items()
                        if k in fields and v}
        return result

    @staticmethod
    def _meta_of(opts):
        return {k: opts[k] for k in ('site_id', 'facility_id',
                                     'platform_id', 'location_description',
                                     'lat', 'lon', 'alt')}

    def _check_a0(self, paths, dod_file):
        """Problems of each written .nc against the DOD."""
        if any(p.endswith('.nc') for p in paths):
            self.report('Checking the netCDF file(s) against the DOD...')
        dod = model.get_dod_file(dod_file or None)
        return {p: model.validate_a0(p, dod) for p in paths
                if p.endswith('.nc')}

    def _report_a0(self, problems, unfilled=()):
        bad = {os.path.basename(p): pr for p, pr in problems.items() if pr}
        text = []
        if unfilled:
            text.append('Not available in a .dat file, left at the fill '
                        'value -9999:\n' + ', '.join(unfilled))
        if bad:
            text.append('Does NOT conform to the DOD:\n' + '\n'.join(
                '%s: %s' % (n, '; '.join(pr[:5])) for n, pr in bad.items()))
        if text:
            messagebox.showwarning('ARM aossp2.a0', '\n\n'.join(text))
        return not bad

    def cmd_convert(self):
        paths = filedialog.askopenfilenames(
            title='Select the raw .sp2b files to convert',
            filetypes=[('SP2 raw', '*.sp2b'), ('All files', '*.*')])
        if not paths:
            return
        paths = sorted(paths)
        config = self._need_config()
        if config is None:
            return
        site, fac = model.parse_arm_name(paths[0])
        opts = self._options_dialog(
            'Convert %d raw file(s)' % len(paths), formats=True,
            initialdir=os.path.dirname(paths[0]),
            defaults={'site_id': site, 'facility_id': fac})
        if opts is None:
            return
        out_dir, want_dat, want_a0 = (opts['out_dir'], opts['dat'],
                                      opts['a0'])
        exists = [p for p in paths if want_dat
                  and os.path.exists(model.dat_name(p, out_dir))]
        if exists and not messagebox.askyesno(
                'Overwrite?', '%d of the .dat files already exist in that '
                'folder. Overwrite them?' % len(exists)):
            return
        meta = self._meta_of(opts) if want_a0 else None
        dod = opts['dod_file']

        def work():
            written = model.convert_files(paths, config, out_dir, want_dat,
                                          meta, dod or None,
                                          self.report)
            return written, self._check_a0(written, dod)

        def done(res):
            written, problems = res
            ok = self._report_a0(problems)
            self.status('Wrote %d file(s) to %s%s' % (
                len(written), out_dir,
                '' if ok else ' (see the warning about the DOD)'))
            dats = [w for w in written if w.endswith('.dat')]
            if dats and messagebox.askyesno(
                    'Convert', 'Open the %d .dat file(s) now?' % len(dats)):
                self.show_dataset(self.session.add(
                    '%d .dat file(s)' % len(dats),
                    model.load_dat(dats, 'particle'),
                    model.recipe_open_dat(dats, 'particle')))
        self.run_task('Converting %d file(s)...' % len(paths), work, done)

    def cmd_dat_to_a0(self):
        paths = filedialog.askopenfilenames(
            title='Select intermediate .dat files',
            filetypes=[('Igor .dat', '*.dat'), ('All files', '*.*')])
        if not paths:
            return
        paths = sorted(paths)
        site, fac = model.parse_arm_name(paths[0])
        opts = self._options_dialog(
            'Convert %d .dat file(s) to ARM aossp2.a0' % len(paths),
            initialdir=os.path.dirname(paths[0]),
            defaults={'site_id': site, 'facility_id': fac})
        if opts is None:
            return
        meta, dod, out_dir = (self._meta_of(opts), opts['dod_file'],
                              opts['out_dir'])
        config = self.session.config

        def work():
            written, unfilled = model.convert_dat_to_a0(
                paths, out_dir, meta, config, dod or None, self.report)
            return written, unfilled, self._check_a0(written, dod)

        def done(res):
            written, unfilled, problems = res
            ok = self._report_a0(problems, unfilled)
            self.status('Wrote %d netCDF file(s) to %s%s' % (
                len(written), out_dir,
                '' if ok else ' (see the warning about the DOD)'))
        self.run_task('Converting %d .dat file(s)...' % len(paths), work,
                      done)

    def cmd_export_a0(self):
        name = self.selected_name()
        ds = self.session.get(name) if name else None
        if ds is None or not model.is_intermediate(ds):
            messagebox.showinfo(
                'Export ARM aossp2.a0',
                'Select a processed waveform dataset or an intermediate '
                '.dat dataset in the list first. (To export straight from '
                'raw files use Analysis > Convert .sp2b files.)')
            return
        site, fac = model.parse_arm_name(name)
        opts = self._options_dialog(
            'Export to ARM aossp2.a0', defaults={
                'site_id': site, 'facility_id': fac})
        if opts is None:
            return
        meta, dod, out_dir = (self._meta_of(opts), opts['dod_file'],
                              opts['out_dir'])
        config = self.session.config

        def work():
            m = dict(meta)
            out, unfilled = model.build_a0(ds, config, m, dod or None,
                                           source=name)
            path = model.write_a0(out, os.path.join(
                out_dir, model.a0_filename(out)))
            return path, unfilled, self._check_a0([path], dod)

        def done(res):
            path, unfilled, problems = res
            ok = self._report_a0(problems, unfilled)
            self.status('Wrote %s%s' % (
                path, '' if ok else ' (see the warning about the DOD)'))
        self.run_task('Exporting to ARM aossp2.a0...', work, done)

    def cmd_batch(self):
        win = tk.Toplevel(self)
        win.title('Batch processing')
        win.transient(self)
        files = []
        lb = tk.Listbox(win, width=70, height=8, selectmode='extended')
        lb.grid(row=0, column=0, columnspan=3, padx=8, pady=8)

        def add():
            for p in filedialog.askopenfilenames(
                    parent=win, filetypes=[('SP2 raw', '*.sp2b')]):
                if p not in files:
                    files.append(p)
                    lb.insert('end', p)

        def remove():
            for i in reversed(lb.curselection()):
                lb.delete(i)
                del files[i]
        ttk.Button(win, text='Add .sp2b files...', command=add).grid(
            row=1, column=0, padx=8, sticky='w')
        ttk.Button(win, text='Remove selected', command=remove).grid(
            row=1, column=1, sticky='w')
        cal_text = tk.StringVar()

        def update_cal():
            cal_text.set('Calibration: ' + self.session.calibration_name())
        update_cal()
        ttk.Label(win, textvariable=cal_text).grid(
            row=2, column=0, columnspan=2, padx=8, pady=(10, 0), sticky='w')
        ttk.Button(win, text='Load .cal...',
                   command=lambda: (self.cmd_open_cal(), update_cal())
                   ).grid(row=2, column=2, padx=8, pady=(10, 0))
        write = tk.BooleanVar(value=True)
        ttk.Checkbutton(win, text='Write intermediate .dat files to:',
                        variable=write).grid(row=3, column=0, padx=8,
                                             pady=(10, 0), sticky='w')
        out = tk.StringVar()
        ttk.Entry(win, textvariable=out, width=40).grid(
            row=3, column=1, pady=(10, 0), sticky='ew')
        ttk.Button(win, text='Browse...', command=lambda: out.set(
            filedialog.askdirectory(parent=win) or out.get())).grid(
            row=3, column=2, padx=8, pady=(10, 0))

        def run():
            if not files:
                messagebox.showinfo('Batch', 'Add at least one .sp2b file.',
                                    parent=win)
                return
            if write.get() and not os.path.isdir(out.get()):
                messagebox.showinfo('Batch', 'Choose an existing output '
                                    'folder for the .dat files.', parent=win)
                return
            config = self._need_config()
            if config is None:
                return
            paths, out_dir = list(files), out.get() if write.get() else None
            cal = self.session.active_calibration()
            recipe = model.recipe_batch(paths, self.session.config_path,
                                        self.session.calibration_path)
            win.destroy()
            self.run_task(
                'Processing %d file(s)...' % len(paths),
                lambda: model.run_batch(paths, config, cal, out_dir,
                                        self.report),
                lambda res: self.show_dataset(self.session.add(
                    '%d file(s) (particles)' % len(paths), self._tag(res),
                    recipe)))
        row = ttk.Frame(win)
        row.grid(row=4, column=0, columnspan=3, pady=12)
        ttk.Button(row, text='Run', command=run).pack(side='left', padx=4)
        ttk.Button(row, text='Cancel', command=win.destroy).pack(side='left')

    def _psd_candidates(self):
        """Particle datasets that size distributions can be made from."""
        return [n for n in self.session.names((model.WAVEFORM, model.TABLE))
                if 'DateTimeWaveUTC' in self.session.get(n).variables
                and (model.has_sizes(self.session.get(n))
                     or model.is_intermediate(self.session.get(n)))]

    def cmd_psd(self):
        hks = [n for n in self.session.names((model.TIMESERIES,))
               if 'Timestamp' in self.session.get(n).variables]
        if not hks:
            messagebox.showinfo(
                'Size distributions',
                'This needs a housekeeping (.hk) dataset. Open one first.')
            return
        config = self._need_config()
        if config is None:
            return
        opts = self._psd_dialog(hks)
        if opts is None:
            return
        parts, hk, interval = opts
        if isinstance(parts, str):
            parts = [parts]
        cal = self.session.active_calibration()
        recipe = model.recipe_psd(
            [self.session.source_of(p) for p in parts],
            self.session.source_of(hk), self.session.config_path,
            self.session.calibration_path, interval)
        label = parts[0] + (' +%d more' % (len(parts) - 1)
                            if len(parts) > 1 else '')
        datasets = [self.session.get(p) for p in parts]
        self.run_task(
            'Computing size distributions from %d particle dataset(s) '
            '(calibration: %s)...' % (len(parts),
                                      self.session.calibration_name()),
            lambda: model.process_size_distributions(
                datasets, self.session.get(hk), config, interval, cal,
                self.report),
            lambda res: self.show_dataset(self.session.add(
                label + ' (size distributions)', self._tag(res), recipe)))

    def _psd_dialog(self, hks):
        """Asks which particle datasets (one or several, joined in time),
        which housekeeping dataset and which averaging interval to use."""
        preselect = [n for n in self.selected_names()
                     if n in self._psd_candidates()]
        dialog = PSDDialog(self, hks, preselect)
        self.wait_window(dialog)
        return dialog.result


class PSDDialog(tk.Toplevel):
    """Choice of particle datasets (several allowed), housekeeping dataset
    and averaging interval for the size distributions."""

    def __init__(self, app, hks, preselect=()):
        super().__init__(app)
        self.app = app
        self.title('Size distributions')
        self.transient(app)
        self.result = None
        self.candidates = []
        ttk.Label(self, text='Particle data: select one or several (Shift/'
                  'Ctrl-click). They are joined in time.').grid(
            row=0, column=0, columnspan=3, padx=8, pady=(8, 2), sticky='w')
        frame = ttk.Frame(self)
        frame.grid(row=1, column=0, columnspan=2, padx=8, sticky='nsew')
        self.listbox = tk.Listbox(frame, selectmode='extended', height=8,
                                  width=62, exportselection=False)
        sb = ttk.Scrollbar(frame, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self.listbox.pack(side='left', fill='both', expand=True)
        self.listbox.bind('<<ListboxSelect>>', lambda e: self._count())
        side = ttk.Frame(self)
        side.grid(row=1, column=2, padx=8, sticky='n')
        ttk.Button(side, text='Add .dat files...',
                   command=self.add_dialog).pack(fill='x')
        ttk.Button(side, text='Select all', command=self.select_all).pack(
            fill='x', pady=(4, 0))
        self.count = ttk.Label(self, text='', style='Muted.TLabel')
        self.count.grid(row=2, column=0, columnspan=3, padx=8, sticky='w')

        self.hk = tk.StringVar(value=hks[-1])
        ttk.Label(self, text='Housekeeping data').grid(
            row=3, column=0, padx=8, pady=(8, 2), sticky='w')
        ttk.Combobox(self, textvariable=self.hk, values=list(hks), width=58,
                     state='readonly').grid(row=3, column=1, columnspan=2,
                                            padx=8, pady=(8, 2), sticky='w')
        self.interval = tk.IntVar(value=60)
        ttk.Label(self, text='Averaging interval [s]').grid(
            row=4, column=0, padx=8, pady=2, sticky='w')
        ttk.Spinbox(self, from_=1, to=86400, textvariable=self.interval,
                    width=8).grid(row=4, column=1, padx=8, sticky='w')
        btns = ttk.Frame(self)
        btns.grid(row=5, column=0, columnspan=3, pady=10)
        ttk.Button(btns, text='OK', command=self.ok).pack(side='left',
                                                          padx=4)
        ttk.Button(btns, text='Cancel', command=self.destroy).pack(
            side='left')
        self.refresh(preselect or None)
        self.grab_set()

    def refresh(self, select=None):
        """Re-lists the candidates, selecting ``select`` (default: keep the
        current selection, or the newest dataset)."""
        keep = select if select is not None else self.selected()
        self.candidates = self.app._psd_candidates()
        self.listbox.delete(0, 'end')
        for name in self.candidates:
            self.listbox.insert('end', name)
        chosen = [n for n in (keep or []) if n in self.candidates]
        if not chosen and self.candidates:
            chosen = [self.candidates[-1]]
        for n in chosen:
            self.listbox.selection_set(self.candidates.index(n))
        self._count()

    def selected(self):
        return [self.candidates[i] for i in self.listbox.curselection()]

    def select_all(self):
        self.listbox.selection_set(0, 'end')
        self._count()

    def _count(self):
        n = len(self.selected())
        self.count.configure(text='%d of %d particle dataset(s) selected' % (
            n, len(self.candidates)))

    def add_dialog(self):
        paths = filedialog.askopenfilenames(
            parent=self, title='Add intermediate particle .dat files',
            filetypes=[('Igor .dat', '*.dat'), ('All files', '*.*')])
        if paths:
            errors = self.add_paths(paths)
            if errors:
                messagebox.showerror('Add .dat files', '\n'.join(errors),
                                     parent=self)

    def add_paths(self, paths):
        """Opens particle .dat files as datasets and selects them together
        with the current selection. Returns a list of error messages."""
        added, errors = [], []
        for path in paths:
            try:
                if model.detect_dat_type(path) != 'particle':
                    raise ValueError("'%s' is not a particle .dat file." %
                                     os.path.basename(path))
                ds = model.load_dat(path, 'particle')
                if not model.is_intermediate(ds):
                    raise ValueError("'%s' has no peak statistics." %
                                     os.path.basename(path))
            except (ValueError, OSError) as exc:
                errors.append(str(exc))
                continue
            added.append(self.app.session.add(
                os.path.basename(path), ds,
                model.recipe_open_dat([path], 'particle')))
        self.refresh(self.selected() + added)
        return errors

    def ok(self):
        parts = self.selected()
        if not parts:
            messagebox.showinfo('Size distributions', 'Select at least one '
                                'particle dataset.', parent=self)
            return
        self.result = (parts, self.hk.get(), int(self.interval.get()))
        self.destroy()


def launch(paths=()):
    """Starts the PySP2 data explorer. Optionally opens ``paths`` at start."""
    app = App(paths)
    app.mainloop()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Explore raw and processed SP2 data.')
    parser.add_argument('files', nargs='*',
                        help='.sp2b, .hk, .ini, .dat or netCDF files to open')
    args = parser.parse_args(argv)
    launch(args.files)


if __name__ == '__main__':
    main()
