"""
pysp2.gui
---------

A desktop application for exploring raw and processed SP2 data. Start it
with ``pysp2-gui`` or ``python -m pysp2.gui``, or from Python:

.. code-block:: python

    import pysp2.gui
    pysp2.gui.launch()
"""


def launch(paths=()):
    """Starts the GUI (tkinter is only imported when this is called)."""
    from .app import launch as _launch
    _launch(paths)


def main(argv=None):
    from .app import main as _main
    _main(argv)
