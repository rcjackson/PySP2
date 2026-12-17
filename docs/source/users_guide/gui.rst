==================
Graphical explorer
==================

PySP2 includes a desktop application for browsing raw and processed SP2 data
without writing any code. It uses tkinter and matplotlib, so there is nothing
extra to install. Start it from a terminal with:

.. code-block:: bash

    pysp2-gui [file1 file2 ...]

or ``python -m pysp2.gui``, or from Python with ``pysp2.gui.launch()``.

Loading data
------------

Use **File > Open files...** (or pass files on the command line) to load
``.sp2b`` waveform files, ``.hk`` housekeeping files, ``.ini`` probe
configurations, Igor ``.dat`` files (per-particle files and concentration
files are told apart automatically) and netCDF files written by PySP2. Each
file becomes its own dataset. To join several per-particle ``.dat`` files into
one dataset, open them together with **File > Open particle .dat...**. Any number of datasets can be loaded at
once; each tab has a drop-down to choose which one to show. When a single
``.ini`` file sits next to an ``.sp2b`` file it is loaded automatically.

Select a raw waveform dataset in the sidebar and choose
**Analysis > Process raw waveforms...** to run
:func:`pysp2.util.gaussian_fit` and :func:`pysp2.util.calc_diams_masses`. The
result is added as a new dataset. Once you have a processed particle dataset
and a housekeeping dataset, **Analysis > Compute size distributions...** runs
:func:`pysp2.util.process_psds`. Datasets can be saved as netCDF from the File
menu.

Converting raw files to intermediate .dat files
------------------------------------------------

**Analysis > Convert .sp2b files to .dat...** turns any number of raw
``.sp2b`` files into intermediate ``.dat`` particle files, one ``.dat`` per
input file with the same base name. It needs the probe configuration
(``.ini``), which is loaded automatically when a single ``.ini`` sits beside
the raw files. Files are converted one at a time, so large sets do not need to
fit in memory (expect roughly half a minute per file of 50,000 particles).
When it finishes you can open the results straight away. The ``.dat`` files
hold peak statistics only; sizes and masses are added later with a
calibration, as described below.

ARM aossp2.a0 netCDF files
--------------------------

The GUI can write netCDF files that follow the ARM ``aossp2.a0`` data object
design (DOD). The dataset is built with
:func:`act.io.arm.create_ds_from_arm_dod` from the current DOD, which is
downloaded from ARM (``pcm.arm.gov``) the first time it is needed and cached
in ``~/.cache/pysp2`` for when ARM cannot be reached. Alternatively give a
local DOD file in the export dialog. Every file that is written is checked
against the DOD afterwards, and a warning is shown if anything does not
conform.

* **Analysis > Convert .sp2b files to .dat / ARM a0 netCDF...** converts raw
  files straight to either or both formats. This gives complete files,
  including the raw waveforms (``data_ch0`` to ``data_ch7``).
* **Analysis > Convert .dat files to ARM a0 netCDF...** converts intermediate
  ``.dat`` files. A ``.dat`` holds peak statistics only, so the waveforms and
  the ``res*`` variables cannot be filled; they are left at the fill value
  (-9999) and the dialog tells you which ones.
* **File > Export selected dataset as ARM aossp2.a0 netCDF...** exports a
  processed waveform dataset or a loaded ``.dat`` dataset.

The site and facility (for example ``mos`` and ``M1``) are read from
ARM-style file names; otherwise enter them in the dialog together with the
platform, location description, and the latitude, longitude and altitude
(left at the fill value when blank). Files are named
``<site>aossp2<facility>.a0.YYYYMMDD.HHMMSS.nc`` after the time of their first
particle, and variables use the types the DOD declares (for example
``float`` for ``date_time_wave_utc``, so use ``time`` or ``event_time`` when
you need precise particle times).

Calibrated particle sizes and masses
------------------------------------

Particle diameters and masses depend on the SP2's calibration. Load the
``.cal`` file for your instrument with **File > Load particle calibration
(.cal)...** (or the button in the sidebar). It is a tab-separated file with
``CalName`` and ``CalValue`` columns, the same file that
:class:`pysp2.util.DMTGlobals` accepts. The sidebar always shows which
calibration is active, **File > View calibration coefficients...** lists the
values that differ from the defaults, and the processed datasets record the
calibration in their ``calibration`` attribute. Without a ``.cal`` file the
default coefficients are used. Changing the calibration does not alter
datasets that were already processed; process them again.

There are three ways to get calibrated sizes and masses:

* **Analysis > Process raw waveforms...** fits the waveforms of the selected
  raw dataset and calibrates the particles.
* **Analysis > Calculate sizes and masses from particle (.dat) data** takes
  an intermediate particle file opened with **File > Open particle .dat...**
  and applies the calibration. These files only hold peak statistics, so
  they have to be calibrated before sizes exist. Several ``.dat`` files can
  be opened at once and are joined in time.
* **Analysis > Batch: raw files to particle data...** does everything for
  many ``.sp2b`` files in one step: it fits and calibrates each one,
  optionally writes the intermediate ``.dat`` files to a folder, and joins
  all the particles into one dataset.

**Analysis > Compute size distributions...** works on processed particles or
directly on an intermediate ``.dat`` dataset, which is calibrated
automatically with the active calibration. In the dialog you can select
several particle datasets (Shift/Ctrl-click); they are joined in time, and
processed waveforms and ``.dat`` files can be mixed. **Add .dat files...** in
the dialog opens more intermediate particle files straight from disk and
selects them. The dialog also asks for a housekeeping (``.hk``) dataset, and
the probe configuration (``.ini``) is needed. Raw ``.sp2b`` files
can be named either in the ARM style or as the instrument writes them, for
example ``20191216x193.sp2b``. Processed raw datasets can be written back out
with **File > Save selected dataset as intermediate .dat...**.

Zooming
-------

On every plot, drag with the left mouse button to zoom to the dragged
rectangle. A drag that is mostly horizontal or mostly vertical zooms only that
axis, which is handy for time series. When one plot has a y-axis for each line,
all of the axes zoom together. Right-click on an empty part of a plot to return
to the full view, or use the toolbar's Home, Back and Forward buttons to step
through your zooms. (Right-clicking a colour bar or coloured data opens the
colour menu described below; its last entry is also "Reset view".) The
toolbar's own zoom and pan tools still work and take over while they are
selected. Changing a plot setting, such as the variable, redraws the plot at
its full extent.

Colour maps, colour scales and colour bars
------------------------------------------

Right-click a colour bar, or the coloured data itself (the size distribution
image, a 2-D histogram, or the points of a scatter plot that is coloured by a
variable), to open a menu with:

* **Colour map**, with a choice of maps and a **Reverse** option,
* **Colour scale**, linear or logarithmic,
* **Set colour limits...**, a minimum and maximum (leave a box empty for
  automatic),
* **Edit colourbar label...**,
* **Reset colour settings**, and **Reset view**.

The settings are kept when the plot is redrawn, for example when you click a
time on the size distribution image. The colour map and scale stay when you
switch to other data, while the limits and the label belong to the data you set
them for and go back to automatic. On the Size distributions tab the "Log
colour scale" checkbox and the menu change the same setting. A logarithmic
scale needs positive values; if there are none you are told and the scale is
left as it was. Colour settings are saved in draft figures.

Editing and saving figures
--------------------------

Under every plot, **Edit titles/labels...** (also **Figure > Edit titles and
labels...**) opens a dialog for the figure title and for the title, X label and
Y label of each plot, including the colour bar and any extra y-axes. Click
Apply to see the result without closing the dialog. Your edits stay on the
plot until it is redrawn, for example when you change a variable or a setting;
**Reset to defaults** also redraws it.

To write the figure to an image, use the Save button of the toolbar (or
**Figure > Save image...**). It saves what you see, including edited text and
zoom, as PNG, PDF, SVG and other formats.

A **draft figure** keeps a plot you are working on so that you can come back
to it. **Save draft...** (or **Figure > Save draft figure...**) writes a small
JSON file with the tab and the plot settings (datasets, variables, layout, log
axes, selected record or time, and so on), your edited titles and labels, and
the zoom. **Load draft...** restores all of that.

The draft also remembers how each dataset was made: the paths of the files it
came from and any processing steps with the probe configuration and
calibration that were used (for example raw file, then processed, then size
distributions). When you load a draft, datasets that are not open are opened
and processed again automatically, which can take a little while for raw files,
and datasets that are already open are reused. The draft does not contain the
data itself, so the files must still be there. If a file has moved, put it in
the same folder as the draft file and it will be found. If something cannot be
found you are told which files are missing, before anything is changed. A
draft of a dataset that was not made by this program, or one saved by an
earlier version, still loads if the dataset is open under the same name. Drafts
are plain JSON, so they are safe to share and to open, and they can be kept
alongside the saved image.

Tabs
----

Waveforms
    Step through particle records (buttons, slider, or the arrow keys; hold
    Shift to move 10 at a time), choose which channels to show, and see the
    Gaussian fits and split positions of processed data. The panel on the right
    lists every value of the current record. A filter restricts the records to
    those where a variable lies within a range, for example only particles with
    ``PkHt_ch1`` above a threshold.

Scatter / histogram
    Scatter, histogram, or 2-D histogram of any per-particle variables with
    optional log axes and colouring. In a scatter plot of a waveform
    dataset, double-click a point to jump to that particle's waveform.

Time series
    Plot any number of housekeeping or per-particle variables against time.
    The layout can be separate panels, all lines on one plot with a shared
    y-axis, or all lines on one plot where every line has its own y-axis
    (coloured to match the line), which keeps variables with different units
    or magnitudes readable. Lines are remembered when you switch dataset, so
    you can overlay, for example, housekeeping variables and per-particle
    variables on the same time axis. The "Lines on the plot" list shows
    everything that is plotted and lets you remove lines. Lines from
    different datasets can be combined as long as all of them have times.

Size distributions
    Time vs. diameter image of the size distributions. Click the image to
    compare the distribution at that time with the mean. The colour scale,
    the diameter axes and the value (y) axis of the distribution plot can each
    be switched to logarithmic. Values of zero or below cannot be shown on a log
    axis and are left out.

Variables
    A table of every variable in a dataset with its dimensions, units and
    summary statistics.
