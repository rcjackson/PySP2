import json
import os

import matplotlib
import numpy as np
import pytest
import xarray as xr
from matplotlib.figure import Figure

import pysp2
from pysp2.gui import colours, drafts, model, plots

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def raw():
    return pysp2.io.read_sp2(pysp2.testing.EXAMPLE_SP2B)


@pytest.fixture(scope="module")
def config():
    return pysp2.io.read_config(pysp2.testing.EXAMPLE_INI)


@pytest.fixture(scope="module")
def processed(raw, config):
    return model.process_waveforms(raw.isel(event_index=slice(0, 300)), config)


@pytest.fixture(scope="module")
def hk():
    return pysp2.io.read_hk_file(pysp2.testing.EXAMPLE_HK)


def test_classify(raw, hk):
    assert model.classify(raw) == model.WAVEFORM
    assert model.classify(hk) == model.TIMESERIES
    psd = xr.Dataset({'x': (('time', 'num_bins'), np.zeros((2, 3)))})
    assert model.classify(psd) == model.PSD


def test_load_file_and_session(tmp_path):
    kind, ds = model.load_file(pysp2.testing.EXAMPLE_SP2B)
    assert kind == 'dataset' and model.classify(ds) == model.WAVEFORM
    kind, cfg = model.load_file(pysp2.testing.EXAMPLE_INI)
    assert kind == 'config'
    with pytest.raises(ValueError):
        model.load_file(str(tmp_path / 'x.txt'))
    nc = tmp_path / 'x.nc'
    ds[['Flag', 'time']].to_netcdf(nc)
    assert 'Flag' in model.load_file(str(nc))[1]

    s = model.Session()
    calls = []
    s.subscribe(lambda: calls.append(1))
    assert s.add('a', ds) == 'a'
    assert s.add('a', ds) == 'a (2)'
    assert s.names([model.WAVEFORM]) == ['a', 'a (2)']
    s.remove('a')
    assert s.names() == ['a (2)'] and len(calls) == 3


def test_session_remove_many_notifies_once(raw):
    s = model.Session()
    calls = []
    for n in 'abc':
        s.add(n, raw.isel(event_index=slice(0, 3)))
    s.subscribe(lambda: calls.append(1))
    s.remove_many(['a', 'c', 'missing'])
    assert s.names() == ['b'] and len(calls) == 1


def test_close_multiple_datasets_in_app(raw):
    tk = pytest.importorskip('tkinter')
    from pysp2.gui.app import App
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    try:
        for n in 'abcd':
            app.session.add(n, raw.isel(event_index=slice(0, 3)))
        app.cmd_close()  # nothing selected: nothing closed
        assert len(app.session.datasets) == 4
        app.dataset_list.selection_set(0)
        app.dataset_list.selection_set(2, 3)
        assert app.selected_names() == ['a', 'c', 'd']
        app.cmd_close()
        assert app.session.names() == ['b']
        app.update()
        app.destroy()
    except Exception:
        app.destroy()
        raise


def test_sibling_ini():
    assert model.find_sibling_ini(pysp2.testing.EXAMPLE_SP2B).endswith('.ini')


def test_record_filter_and_event_table(processed):
    all_idx = model.record_filter(processed)
    assert len(all_idx) == 300
    sub = model.record_filter(processed, 'PkHt_ch0', 500, None)
    assert 0 < len(sub) < 300
    assert (processed['PkHt_ch0'].values[sub] >= 500).all()
    with pytest.raises(ValueError):
        model.record_filter(processed, 'time')
    names = dict(model.event_table(processed, 0))
    assert 'PkHt_ch0' in names and 'time' in names
    assert 'PkHt_ch0' in model.variable_summary(processed, 'PkHt_ch0')


def test_scalar_and_time_axis(hk, raw):
    assert 'Sample Flow LFE' in model.scalar_vars(hk)
    label, t = model.time_axis(hk)
    assert label == 'time' and t.dtype.kind == 'M'
    assert 'Data_ch0' not in model.scalar_vars(raw)


def test_plot_waveforms(raw, processed):
    fig = Figure()
    axes = plots.plot_waveforms(fig, raw, 5, [0, 1, 3])
    assert len(axes) == 3
    axes = plots.plot_waveforms(fig, processed, 5, list(range(8)))
    assert len(axes) == 3
    assert plots.plot_waveforms(fig, raw, 5, []) == []


def test_plot_scatter_modes(processed):
    fig = Figure()
    ax, idx, xs, ys = plots.plot_scatter(
        fig, processed, 'PkHt_ch0', 'PkHt_ch1', color='PkHt_ch2')
    assert len(idx) == len(xs) == len(ys) > 0
    plots.plot_scatter(fig, processed, 'PkHt_ch0', 'PkHt_ch1',
                       mode='hist2d', logx=True, logy=True)
    plots.plot_scatter(fig, processed, 'PkHt_ch0', None, mode='hist')
    plots.plot_scatter(fig, processed, 'time', 'PkHt_ch0')
    with pytest.raises(ValueError):
        plots.plot_scatter(fig, processed, 'time', None, mode='hist')


def test_plot_scatter_subsamples(processed):
    ax, idx, _, _ = plots.plot_scatter(fig=Figure(), ds=processed,
                                       xname='PkHt_ch0', yname='PkHt_ch1',
                                       max_points=10)
    assert len(idx) == 10


def test_plot_timeseries(hk):
    fig = Figure()
    axes = plots.plot_timeseries(fig, hk, ['Sample Flow LFE', 'YAG Power'])
    assert len(axes) == 2
    axes = plots.plot_timeseries(fig, hk, ['YAG Power', 'Sample Flow LFE'],
                                 stacked=False, markers=True)
    assert len(axes) == 1
    assert plots.plot_timeseries(fig, hk, []) == []


def test_plot_psd(processed, hk, config):
    psd = model.process_size_distributions(processed, hk, config, 60)
    assert model.classify(psd) == model.PSD
    var = model.grid_vars(psd)[0]
    top, bot = plots.plot_psd(Figure(), psd, var, time_index=3)
    assert top is not bot
    plots.plot_psd(Figure(), psd, var, None, logc=False, logy=True)


CAL = "CalName\tCalValue\nc1Scat1\t90.0\nc1Mass1\t0.0002\nc0Mass3\t1.5\n"


@pytest.fixture
def cal_file(tmp_path):
    f = tmp_path / 'test.cal'
    f.write_text(CAL)
    return str(f)


def test_load_calibration(cal_file, tmp_path):
    cal, overrides = model.load_calibration(cal_file)
    assert cal.c1Scat1 == 90.0 and cal.c1Mass1 == 0.0002
    assert cal.c1Scat2 == 752.53  # untouched defaults remain
    assert overrides == {'c1Scat1': 90.0, 'c1Mass1': 0.0002, 'c0Mass3': 1.5}
    rows = {r[0]: r for r in model.calibration_table(cal)}
    assert set(rows) == {'c1Scat1', 'c1Mass1', 'c0Mass3'}
    assert rows['c1Scat1'][1] == 78.141

    bad = tmp_path / 'bad.cal'
    bad.write_text('a\tb\n1\t2\n')
    with pytest.raises(ValueError, match='CalName'):
        model.load_calibration(str(bad))
    bad.write_text('CalName\tCalValue\nc1Scat1\toops\n')
    with pytest.raises(ValueError, match='c1Scat1'):
        model.load_calibration(str(bad))


def test_processing_puts_results_on_event_index(processed):
    assert set(processed.dims) == {'event_index', 'columns'}
    for name in ('ScatDiaSO4', 'sootMass', 'sootDiam', 'ScatMassSO4'):
        assert processed[name].dims == ('event_index',)
        assert name in model.scalar_vars(processed)
    assert model.has_sizes(processed)


def test_calibration_changes_results(raw, config, processed, cal_file):
    cal, _ = model.load_calibration(cal_file)
    sub = raw.isel(event_index=slice(0, 300))
    custom = model.process_waveforms(sub, config, cal)
    assert not np.allclose(custom['ScatDiaSO4'], processed['ScatDiaSO4'],
                           equal_nan=True)
    # the same particles are accepted, only the sizes scale
    assert np.array_equal(np.isnan(custom['ScatDiaSO4']),
                          np.isnan(processed['ScatDiaSO4']))
    assert 'ScatDiaSO4' not in sub  # input untouched


def test_dat_roundtrip_matches_direct(raw, config, hk, cal_file, tmp_path):
    cal, _ = model.load_calibration(cal_file)
    sub = raw.isel(event_index=slice(0, 1500))
    dat = str(tmp_path / 'p.dat')
    direct = model.process_waveforms(sub, config, cal, dat_path=dat)

    inter = model.load_dat(dat, 'particle')
    assert model.classify(inter) == model.TABLE
    assert model.is_intermediate(inter) and not model.has_sizes(inter)
    calibrated = model.calibrate_particles(inter, cal)
    assert model.has_sizes(calibrated)
    np.testing.assert_allclose(calibrated['ScatDiaSO4'],
                               direct['ScatDiaSO4'], rtol=1e-5)

    # PSD from the intermediate file is calibrated automatically
    psd_dat = model.process_size_distributions(inter, hk, config, 60, cal)
    psd_dir = model.process_size_distributions(direct, hk, config, 60, cal)
    np.testing.assert_allclose(psd_dat['NumConcIncan'],
                               psd_dir['NumConcIncan'], rtol=1e-4)
    # ... and the calibration actually matters
    psd_def = model.process_size_distributions(inter, hk, config, 60)
    assert not np.allclose(psd_def['ScatMassEnsemble'],
                           psd_dat['ScatMassEnsemble'])
    assert model.classify(psd_dat) == model.PSD


def test_load_dat_multiple_files(raw, config, tmp_path):
    sub = raw.isel(event_index=slice(0, 200))
    a, b = str(tmp_path / 'a.dat'), str(tmp_path / 'b.dat')
    model.process_waveforms(sub, config, dat_path=a)
    model.process_waveforms(sub, config, dat_path=b)
    both = model.load_dat([a, b], 'particle')
    assert both.sizes['index'] == 400


def test_save_dat_requires_processed(raw, tmp_path):
    with pytest.raises(ValueError):
        model.save_dat(raw, str(tmp_path / 'x.dat'))


def test_run_batch(raw, config, tmp_path, cal_file):
    import shutil
    src = tmp_path / 'in'
    src.mkdir()
    f1 = str(src / '20191216x001.sp2b')  # native instrument naming
    shutil.copy(pysp2.testing.EXAMPLE_SP2B, f1)
    out = tmp_path / 'out'
    out.mkdir()
    cal, _ = model.load_calibration(cal_file)
    messages = []
    ds = model.run_batch([f1], config, cal, str(out), lambda text, *a: messages.append(text))
    assert (out / '20191216x001.dat').exists() and messages
    assert 'columns' not in ds.dims and model.has_sizes(ds)
    assert model.classify(ds) == model.TABLE
    assert ds.sizes['event_index'] == raw.sizes['event_index']
    f2 = str(src / '20191216x002.sp2b')
    shutil.copy(f1, f2)
    two = model.run_batch([f1, f2], config, cal)
    assert two.sizes['event_index'] == 2 * raw.sizes['event_index']


def test_bad_sp2b_name_gives_clear_error(tmp_path):
    import shutil
    f = tmp_path / 'a.sp2b'
    shutil.copy(pysp2.testing.EXAMPLE_SP2B, f)
    with pytest.raises(ValueError, match='file name'):
        model.load_file(str(f))


def test_app_calibration_flow(tmp_path, cal_file):
    tk = pytest.importorskip('tkinter')
    from pysp2.gui.app import App
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    try:
        cfg = pysp2.io.read_config(pysp2.testing.EXAMPLE_INI)
        app.session.set_config(cfg)
        cal, _ = model.load_calibration(cal_file)
        app.session.set_calibration(cal, cal_file)
        assert 'test.cal' in app.cal_label['text']
        app.session.set_calibration(None)
        assert 'defaults' in app.cal_label['text']
        app.session.set_calibration(cal, cal_file)

        raw = pysp2.io.read_sp2(pysp2.testing.EXAMPLE_SP2B)
        app.session.add('raw', raw.isel(event_index=slice(0, 150)))
        app.dataset_list.selection_set(0)
        app.cmd_process()
        for _ in range(600):
            app.update()
            if len(app.session.datasets) == 2 and not app.busy:
                break
            import time
            time.sleep(0.05)
        proc = app.session.get('raw (processed)')
        assert proc.attrs['calibration'] == 'test.cal'
        assert 'ScatDiaSO4' in app.tabs['Scatter / histogram'].x_combo[
            'values']
        app.cmd_view_cal()
        app.update()
        for w in app.winfo_children():
            if isinstance(w, tk.Toplevel):
                w.destroy()
        app.destroy()
    except Exception:
        app.destroy()
        raise


def test_app_smoke():
    tk = pytest.importorskip('tkinter')
    from pysp2.gui.app import App
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    try:
        _, ds = model.load_file(pysp2.testing.EXAMPLE_SP2B)
        name = app.session.add('raw', ds.isel(event_index=slice(0, 50)))
        app.show_dataset(name)
        wf = app.tabs['Waveforms']
        wf.step(3)
        assert wf.event == 3
        app.open_waveform(name, 10)
        assert wf.event == 10
        app.update()
        app.destroy()
    except Exception:
        app.destroy()
        raise


def test_convert_to_dat(config, tmp_path):
    import shutil
    src = tmp_path / 'in'
    src.mkdir()
    names = ['20191216x001.sp2b', '20191216x002.sp2b']
    paths = []
    for n in names:
        shutil.copy(pysp2.testing.EXAMPLE_SP2B, src / n)
        paths.append(str(src / n))
    out = tmp_path / 'out'
    out.mkdir()
    messages = []
    written = model.convert_to_dat(paths, config, str(out), lambda text, *a: messages.append(text))
    assert [os.path.basename(w) for w in written] == [
        '20191216x001.dat', '20191216x002.dat'] and len(messages) >= 2
    ds = model.load_dat(written, 'particle')
    assert ds.sizes['index'] == 2 * 5877 and model.is_intermediate(ds)
    assert not model.has_sizes(ds)  # sizes come later, with a calibration
    assert not (src / '20191216x001.dat').exists()


# -- ARM aossp2.a0 ----------------------------------------------------------
DOD = os.path.join(os.path.dirname(__file__), 'data', 'aossp2.a0.json')
META = {'site_id': 'mos', 'facility_id': 'M1', 'lat': 71.3, 'lon': -156.6,
        'alt': 10, 'location_description': 'test'}


@pytest.fixture(scope="module")
def fitted(raw, config):
    return model.fit_waveforms(raw.isel(event_index=slice(0, 500)), config)


def test_dod_name_mapping():
    assert model.dod_name('PkHt_ch3') == 'pk_ht_ch3'
    assert model.dod_name('IncanRatioch1ch2') == 'incan_ratio_ch1_ch2'
    assert model.dod_name('IncanPkOffsetch5ch6') == 'incan_pk_offset_ch5_ch6'
    assert model.dod_name('Peak2area_ch1') == 'peak_2_area_ch1'
    assert model.dod_name('GaussChiSq_ch4') == 'gauss_chi_sq_ch4'
    assert model.dod_name('PkFWHM_ch0') == 'pk_fwhm_ch0'
    assert model.dod_name('DateTimeWaveUTC') == 'date_time_wave_utc'
    assert model.dod_name('Res5') == 'res5'
    assert model.dod_name('Data_ch7') == 'data_ch7'


def test_every_dod_variable_has_a_source(fitted):
    out, unfilled = model.build_a0(fitted, None, META, DOD)
    assert unfilled == []  # processed waveforms provide everything


def test_a0_from_waveforms_conforms(fitted, config, tmp_path):
    out, _ = model.build_a0(fitted, config, META, DOD, source='x.sp2b')
    assert out.attrs['datastream'] == 'mosaossp2M1.a0'
    assert out.attrs['pre_trig_points'] == 25 and out.attrs['data_level'] == 'a0'
    path = model.write_a0(out, str(tmp_path / model.a0_filename(out)))
    assert os.path.basename(path) == 'mosaossp2M1.a0.20191216.124250.nc'
    assert model.validate_a0(path, DOD) == []
    with xr.open_dataset(path, decode_times=False,
                         mask_and_scale=False) as r:  # stored dtypes
        assert r.sizes['time'] == 500 and r.sizes['column'] == 100
        # float32 as the DOD declares; NaN is stored as the fill value
        np.testing.assert_allclose(
            r['pk_ht_ch0'], np.nan_to_num(fitted['PkHt_ch0'], nan=-9999),
            rtol=1e-6)
        assert (r['pk_ht_ch0'] == -9999).sum() == np.isnan(
            fitted['PkHt_ch0']).sum()
        np.testing.assert_array_equal(r['data_ch2'], fitted['Data_ch2'])
        assert r['data_ch0'].dtype == np.int32
        assert r['flag'].dtype == np.int16
        assert r['time'].attrs['units'] == 'seconds since 2019-12-16 ' \
                                           '00:00:00 0:00'
        t0 = fitted['time'].values[0]
        epoch = (t0 - np.datetime64('1970-01-01')) / np.timedelta64(1, 's')
        assert abs(float(r['event_time'][0]) - epoch) < 1e-3
        assert float(r['time_offset'][0]) == pytest.approx(epoch - int(
            r['base_time']), abs=1e-3)
        assert float(r['lat']) == pytest.approx(71.3, abs=1e-4)


def test_a0_from_dat_leaves_waveforms_unfilled(fitted, config, tmp_path):
    dat = str(tmp_path / 'p.dat')
    model.save_dat(fitted, dat)
    inter = model.load_dat(dat, 'particle')
    out, unfilled = model.build_a0(inter, config, META, DOD)
    assert set(unfilled) == {'res1', 'res5', 'res6', 'res7', 'res8'} | {
        'data_ch%d' % i for i in range(8)}
    assert (out['data_ch0'] == -9999).all()
    path = model.write_a0(out, str(tmp_path / 'a.nc'))
    assert model.validate_a0(path, DOD) == []
    with xr.open_dataset(path, decode_times=False) as r:
        np.testing.assert_allclose(r['pk_ht_ch1'], fitted['PkHt_ch1'],
                                   rtol=1e-5, equal_nan=True)
        # times survive the .dat round trip to well under a millisecond
        assert np.abs(r['event_time'].values - (
            fitted['time'].values - np.datetime64('1970-01-01')
        ) / np.timedelta64(1, 's')).max() < 1e-2


def test_validate_a0_detects_problems(fitted, tmp_path):
    out, _ = model.build_a0(fitted, None, META, DOD)
    path = model.write_a0(out.drop_vars('pk_ht_ch0'), str(tmp_path / 'b.nc'))
    problems = model.validate_a0(path, DOD)
    assert problems == ['missing variable pk_ht_ch0']
    bad = out.copy()
    bad.attrs.pop('site_id')
    path = model.write_a0(bad, str(tmp_path / 'c.nc'))
    assert any('site_id' in p for p in model.validate_a0(path, DOD))


def test_a0_needs_site_and_facility(fitted):
    with pytest.raises(ValueError, match='site and facility'):
        model.build_a0(fitted, None, {}, DOD)


def test_parse_arm_name():
    assert model.parse_arm_name('/x/dstaossp2M1.00.20260912.002553.raw.'
                                '20260912x001.sp2b') == ('dst', 'M1')
    assert model.parse_arm_name('20191216x193.sp2b') == (None, None)


def test_convert_files_both_formats(config, tmp_path):
    import shutil
    src = tmp_path / 'in'
    src.mkdir()
    f = src / os.path.basename(pysp2.testing.EXAMPLE_SP2B)
    shutil.copy(pysp2.testing.EXAMPLE_SP2B, f)
    out = tmp_path / 'out'
    out.mkdir()
    # site/facility come from the ARM-style file name
    written = model.convert_files([str(f)], config, str(out), True,
                                  {'lat': 1, 'lon': 2, 'alt': 3}, DOD)
    names = sorted(os.path.basename(w) for w in written)
    assert names == ['mosaossp2M1.00.20191216.130601.raw.20191216x193.dat',
                     'mosaossp2M1.a0.20191216.124250.nc']
    assert model.validate_a0(written[1], DOD) == []
    only_nc = model.convert_files([str(f)], config, str(out), False,
                                  META, DOD)
    assert len(only_nc) == 1 and only_nc[0].endswith('.nc')


def test_convert_dat_to_a0(fitted, config, tmp_path):
    dat = str(tmp_path / 'mosaossp2M1.00.20191216.130601.raw.x193.dat')
    model.save_dat(fitted, dat)
    out = tmp_path / 'o'
    out.mkdir()
    written, unfilled = model.convert_dat_to_a0([dat], str(out), {}, config,
                                                DOD)
    assert os.path.basename(written[0]).startswith('mosaossp2M1.a0.')
    assert 'data_ch0' in unfilled
    assert model.validate_a0(written[0], DOD) == []


def test_progress_reports_steps_and_counts(config, tmp_path):
    import shutil
    paths = []
    for n in ('20191216x001.sp2b', '20191216x002.sp2b'):
        shutil.copy(pysp2.testing.EXAMPLE_SP2B, tmp_path / n)
        paths.append(str(tmp_path / n))
    out = tmp_path / 'o'
    out.mkdir()
    log = []
    model.convert_files(paths, config, str(out), True, dict(META), DOD,
                        lambda *a: log.append(a))
    texts = [t for t, _, _ in log]
    # every step of the first file is announced with its name and position
    first = [t for t in texts if t.startswith('20191216x001.sp2b (1 of 2): ')]
    assert [t.split(': ', 1)[1].split(' ')[0] for t in first] == [
        'reading', 'fitting', 'writing', 'building']
    assert any('5,877 particles' in t for t in texts)
    dones = [d for _, d, tot in log if tot]
    assert dones == sorted(dones) and dones[0] == 0 and dones[-1] == 2
    assert {tot for _, _, tot in log} == {2}


def test_load_dat_reports_each_file(fitted, tmp_path):
    a, b = str(tmp_path / 'a.dat'), str(tmp_path / 'b.dat')
    model.save_dat(fitted, a)
    model.save_dat(fitted, b)
    log = []
    model.load_dat([a, b], 'particle', lambda *x: log.append(x))
    assert [x[0] for x in log][:2] == ['Reading a.dat (1 of 2)...',
                                       'a.dat: 500 particles']
    assert log[-1][0].startswith('Joining 2 files')
    assert log[-1][1:] == (2, 2)


def test_app_shows_progress_with_elapsed_and_eta():
    tk = pytest.importorskip('tkinter')
    import threading
    import time
    from pysp2.gui.app import App
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    try:
        assert app._clock(5) == '0:05' and app._clock(3725) == '1:02:05'
        gate = threading.Event()

        def work():
            app.report('Converting x.sp2b (2 of 4): fitting...', 1, 4)
            gate.wait(10)
            return 'ok'
        result = []
        app.run_task('Starting...', work, result.append)
        text = ''
        for _ in range(100):
            app.update()
            text = app.status_label['text']
            if '1 of 4 finished' in text:
                break
            time.sleep(0.05)
        assert 'fitting' in text and '25%' in text and 'elapsed' in text
        assert 'left' in text  # estimate once a file has finished
        assert str(app.progress.cget('mode')) == 'determinate'
        gate.set()
        for _ in range(100):
            app.update()
            if result:
                break
            time.sleep(0.05)
        assert result == ['ok'] and not app.busy
        assert app.status_label['text'].startswith('Done in ')
        app.destroy()
    except Exception:
        app.destroy()
        raise


def _luminance(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))

    def lin(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def _contrast(a, b):
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_status_text_colors_are_readable_in_both_modes():
    pytest.importorskip('tkinter')
    from pysp2.gui.app import text_colors
    backgrounds = {True: ('#323232', '#1e1e1e'), False: ('#ececec', '#ffffff')}
    for dark, bgs in backgrounds.items():
        colors = text_colors(dark)
        for bg in bgs:
            for name, fg in colors.items():
                assert _contrast(fg, bg) >= 4.5, (dark, name, fg, bg)


def test_status_bar_uses_theme_colors():
    tk = pytest.importorskip('tkinter')
    from tkinter import ttk
    from pysp2.gui.app import App
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    try:
        # a themed label: no hard-coded text colour to clash with the theme
        assert isinstance(app.status_label, ttk.Label)
        app.status('working')
        assert str(app.status_label.cget('style')) == 'TLabel'
        app.status('failed', error=True)
        assert str(app.status_label.cget('style')) == 'StatusError.TLabel'
        app.status('ok')
        assert str(app.status_label.cget('style')) == 'TLabel'
        assert ttk.Style(app).lookup('StatusError.TLabel', 'foreground') == \
            __import__('pysp2.gui.app', fromlist=['x']).text_colors(
                app.dark)['error']
        app.update()
        app.destroy()
    except Exception:
        app.destroy()
        raise


# -- time series overlays and log size distributions ---------------------------
def _series(hk, processed):
    return [(hk, 'Sample Flow LFE', 'flow'), (hk, 'YAG Power', 'power'),
            (processed, 'PkHt_ch0', 'PkHt_ch0 [particles]')]


def test_plot_series_layouts(hk, processed):
    series = _series(hk, processed)
    fig = Figure()
    axes = plots.plot_series(fig, series, plots.LAYOUT_PANELS)
    assert len(axes) == 3
    axes = plots.plot_series(fig, series, plots.LAYOUT_OVERLAY)
    assert len(axes) == 1 and len(axes[0].lines) == 3
    assert [t.get_text() for t in axes[0].get_legend().get_texts()] == [
        'flow', 'power', 'PkHt_ch0 [particles]']
    axes = plots.plot_series(fig, series, plots.LAYOUT_AXES, markers=True)
    assert len(axes) == 3  # one y-axis per line
    assert [len(a.lines) for a in axes] == [1, 1, 1]
    assert 'Sample Flow LFE' in axes[0].get_ylabel()
    assert 'PkHt_ch0' in axes[2].get_ylabel()
    # the legend must be on the top-most axes to stay visible
    assert axes[2].get_legend() is not None and axes[0].get_legend() is None
    assert len(axes[2].get_legend().get_texts()) == 3
    # outward offsets keep the right-hand axes from overlapping
    assert axes[1].spines['right'].get_position() == ('outward', 0)
    assert axes[2].spines['right'].get_position() == ('outward', 52)
    with pytest.raises(ValueError, match='Unknown layout'):
        plots.plot_series(fig, series, 'bogus')


def test_plot_series_overlay_shares_units_label(hk):
    fig = Figure()
    ax = plots.plot_series(fig, [(hk, 'Sample Flow LFE', 'a'),
                                 (hk, 'Sample Flow LFE', 'b')],
                           plots.LAYOUT_OVERLAY)[0]
    assert ax.get_ylabel() == hk['Sample Flow LFE'].attrs['units']
    ax = plots.plot_series(fig, [(hk, 'YAG Power', 'a')],
                           plots.LAYOUT_OVERLAY)[0]
    assert 'YAG Power' in ax.get_ylabel()


def test_plot_series_rejects_mixing_index_and_time(hk, fitted, tmp_path):
    dat = str(tmp_path / 'p.dat')
    model.save_dat(fitted, dat)
    table = model.load_dat(dat, 'particle')  # no datetime: sample index axis
    assert model.time_axis(table)[1].dtype.kind != 'M'
    fig = Figure()
    with pytest.raises(ValueError, match='different datasets'):
        plots.plot_series(fig, [(hk, 'YAG Power', 'a'),
                                (table, 'PkHt_ch0', 'b')])
    # one dataset with an index axis is fine
    assert len(plots.plot_series(fig, [(table, 'PkHt_ch0', 'b'),
                                       (table, 'PkHt_ch1', 'c')],
                                 plots.LAYOUT_OVERLAY)) == 1


def test_plot_psd_log_axes(processed, hk, config):
    psd = model.process_size_distributions(processed, hk, config, 60)
    var = 'ScatNumEnsemble'
    top, bot = plots.plot_psd(Figure(), psd, var, time_index=3)
    assert bot.get_yscale() == 'linear' and top.get_yscale() == 'linear'
    top, bot = plots.plot_psd(Figure(), psd, var, 3, logvalue=True)
    assert bot.get_yscale() == 'log' and bot.get_xscale() == 'linear'
    top, bot = plots.plot_psd(Figure(), psd, var, 3, logy=True,
                              logvalue=True)
    assert top.get_yscale() == 'log' and bot.get_xscale() == 'log' \
        and bot.get_yscale() == 'log'
    zero = psd.copy(deep=True)
    zero[var].values[:] = 0
    with pytest.raises(ValueError, match='positive'):
        plots.plot_psd(Figure(), zero, var, None, logvalue=True)


def test_app_timeseries_lines_across_datasets(raw, hk):
    tk = pytest.importorskip('tkinter')
    from pysp2.gui.app import App
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    try:
        particles = raw.isel(event_index=slice(0, 50))
        app.session.add('hk', hk)
        app.session.add('particles', particles)
        tab = app.tabs['Time series']
        tab.select_dataset('hk')
        tab.listbox.selection_set(tab.visible.index('YAG Power'))
        tab.on_select()
        tab.select_dataset('particles')
        assert tab.selected == [('hk', 'YAG Power')]  # kept on switching
        tab.listbox.selection_set(tab.visible.index('Flag'))
        tab.on_select()
        assert tab.selected == [('hk', 'YAG Power'), ('particles', 'Flag')]
        assert tab.lines_box.size() == 2
        tab.layout.set('overlay')
        tab.safe_draw()
        ax = tab.pane.figure.axes[0]
        assert len(tab.pane.figure.axes) == 1 and len(ax.lines) == 2
        assert 'YAG Power [hk]' in [t.get_text() for t in
                                   ax.get_legend().get_texts()]
        tab.layout.set('axes')
        tab.safe_draw()
        assert len(tab.pane.figure.axes) == 2
        # removing a single line
        tab.lines_box.selection_set(0)
        tab.remove_lines()
        assert tab.selected == [('particles', 'Flag')]
        # closing a dataset drops its lines
        app.session.remove('particles')
        assert tab.selected == [] and tab.lines_box.size() == 0
        app.update()
        app.destroy()
    except Exception:
        app.destroy()
        raise


def test_app_timeseries_too_many_own_axes(hk):
    tk = pytest.importorskip('tkinter')
    from pysp2.gui.app import App
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    try:
        app.session.add('hk', hk)
        tab = app.tabs['Time series']
        names = [n for n in tab.all_names][:tab.MAX_OWN_AXES + 1]
        tab.selected = [('hk', n) for n in names]
        tab.layout.set('axes')
        tab.safe_draw()
        assert 'At most' in app.status_label['text']
        app.destroy()
    except Exception:
        app.destroy()
        raise


# -- opening .dat files from the Open button -----------------------------------
CONC_DAT = (
    'Start time\tEnd time\tStart DateTime\tEnd DateTime\t'
    'Scattering conc (#/cm3-STP)\tIncandescent conc (#/cm3-STP)\n'
    '    0\t   60\t 3659000000\t 3659000060\t1.5\t0.2\n'
    '   60\t  120\t 3659000060\t 3659000120\t1.7\t0.3\n')


def test_detect_and_load_dat_files(fitted, tmp_path):
    particle = str(tmp_path / 'p.dat')
    model.save_dat(fitted, particle)
    conc = tmp_path / 'c.dat'
    conc.write_text(CONC_DAT)
    assert model.detect_dat_type(particle) == 'particle'
    assert model.detect_dat_type(str(conc)) == 'conc'

    kind, ds = model.load_file(particle)
    assert kind == 'dataset' and model.is_intermediate(ds)
    assert ds.sizes['index'] == 500
    kind, ds = model.load_file(str(conc))
    assert kind == 'dataset' and ds.sizes['index'] == 2
    assert 'Start DateTime' in ds.variables


def test_unrecognised_dat_files_give_clear_errors(tmp_path):
    arm = tmp_path / 'arm.dat'
    arm.write_text('rBC concentration\n' * 5 + 'SP2_datetime_in_sec\tx\n')
    with pytest.raises(ValueError, match='ARM-archive'):
        model.load_file(str(arm))
    junk = tmp_path / 'junk.dat'
    junk.write_text('hello\nworld\n')
    with pytest.raises(ValueError, match='not a recognised .dat'):
        model.load_file(str(junk))
    empty = tmp_path / 'empty.dat'
    empty.write_text('')
    with pytest.raises(ValueError, match='not a recognised .dat'):
        model.load_file(str(empty))


def test_app_open_handles_dat_files(fitted, tmp_path):
    tk = pytest.importorskip('tkinter')
    import time
    from pysp2.gui.app import App
    particle = str(tmp_path / 'p.dat')
    model.save_dat(fitted, particle)
    conc = tmp_path / 'c.dat'
    conc.write_text(CONC_DAT)
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    try:
        app.open_paths([particle, str(conc)])
        for _ in range(200):
            app.update()
            if len(app.session.datasets) == 2 and not app.busy:
                break
            time.sleep(0.05)
        assert app.session.names() == ['p.dat', 'c.dat']
        assert model.is_intermediate(app.session.get('p.dat'))
        assert app.session.get('c.dat').sizes['index'] == 2
        # the completion message survives the tabs redrawing
        assert 'Done in' in app.status_label['text']
        app.update()
        app.destroy()
    except Exception:
        app.destroy()
        raise


def test_redraw_clears_errors_but_keeps_other_messages(raw):
    tk = pytest.importorskip('tkinter')
    from pysp2.gui.app import App
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    try:
        app.session.add('raw', raw.isel(event_index=slice(0, 20)))
        tab = app.tabs['Waveforms']
        app.status('Done in 0:05.')
        tab.safe_draw()
        assert app.status_label['text'] == 'Done in 0:05.'
        app.status('Event must be between 0 and 19.', error=True)
        tab.safe_draw()
        assert app.status_label['text'] == ''
        app.destroy()
    except Exception:
        app.destroy()
        raise


# -- drag to zoom --------------------------------------------------------------
def _fire(canvas, name, x, y, button=1, dblclick=False):
    from matplotlib.backend_bases import MouseEvent
    event = MouseEvent(name, canvas, x, y, button=button, dblclick=dblclick)
    canvas.callbacks.process(name, event)


def _drag(pane, ax, f0, f1, button=1):
    """Drags between two points given as fractions of the axes box."""
    box = ax.bbox
    p0 = (box.x0 + f0[0] * box.width, box.y0 + f0[1] * box.height)
    p1 = (box.x0 + f1[0] * box.width, box.y0 + f1[1] * box.height)
    canvas = pane.canvas
    _fire(canvas, 'button_press_event', *p0, button=button)
    _fire(canvas, 'motion_notify_event', *p1, button=button)
    _fire(canvas, 'button_release_event', *p1, button=button)
    return p0, p1


def _view(ax):
    return np.array(ax.get_xlim() + ax.get_ylim(), float)


def _same_view(a, b, ax, pixels=2):
    """Views are equal to within a couple of pixels (mouse events are whole
    pixels)."""
    span = np.array([ax.get_xlim()[1] - ax.get_xlim()[0],
                     ax.get_ylim()[1] - ax.get_ylim()[0]])
    width = np.array([ax.bbox.width, ax.bbox.height])
    tol = np.repeat(pixels * span / width, 2)
    return bool(np.all(np.abs(np.asarray(a) - np.asarray(b)) <= tol))


@pytest.fixture
def zoom_app(processed):
    tk = pytest.importorskip('tkinter')
    from pysp2.gui.app import App
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    app.session.add('p', processed)
    yield app
    app.destroy()


def _scatter(app):
    tab = app.tabs['Scatter / histogram']
    tab.select_dataset('p')
    tab.x_var.set('PkHt_ch0')
    tab.y_var.set('PkHt_ch1')
    tab.safe_draw()
    tab.pane.canvas.draw()
    return tab, tab.pane.figure.axes[0]


def test_drag_zooms_to_the_dragged_region(zoom_app):
    tab, ax = _scatter(zoom_app)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    want = [x0 + 0.25 * (x1 - x0), x0 + 0.75 * (x1 - x0),
            y0 + 0.25 * (y1 - y0), y0 + 0.5 * (y1 - y0)]
    _drag(tab.pane, ax, (0.25, 0.25), (0.75, 0.5))
    got = _view(ax)
    span = np.array([x1 - x0, x1 - x0, y1 - y0, y1 - y0])
    assert np.all(np.abs(got - want) < 0.01 * span)  # within ~1% (pixels)
    assert (got[1] - got[0]) < 0.6 * (x1 - x0)
    # dragging backwards (right-to-left, top-to-bottom) gives the same region
    tab.safe_draw()
    tab.pane.canvas.draw()
    ax = tab.pane.figure.axes[0]
    _drag(tab.pane, ax, (0.75, 0.5), (0.25, 0.25))
    again = _view(ax)
    assert again[0] < again[1] and again[2] < again[3]
    assert np.all(np.abs(again - want) < 0.01 * span)


def test_horizontal_drag_zooms_only_x(zoom_app):
    tab, ax = _scatter(zoom_app)
    y_before = ax.get_ylim()
    x_before = ax.get_xlim()
    _drag(tab.pane, ax, (0.2, 0.5), (0.6, 0.5))
    assert ax.get_ylim() == y_before
    assert ax.get_xlim() != x_before


def test_click_is_not_a_zoom_and_reaches_click_handlers(zoom_app):
    tab, ax = _scatter(zoom_app)
    clicks = []
    tab.pane.on_click(clicks.append)
    before = (ax.get_xlim(), ax.get_ylim())
    _drag(tab.pane, ax, (0.5, 0.5), (0.5, 0.5))
    assert (ax.get_xlim(), ax.get_ylim()) == before
    assert len(clicks) == 1 and clicks[0].inaxes is ax


def test_right_click_and_back_restore_the_view(zoom_app):
    tab, ax = _scatter(zoom_app)
    original = _view(ax)
    _drag(tab.pane, ax, (0.1, 0.1), (0.4, 0.4))
    first_zoom = _view(ax)
    assert not np.allclose(first_zoom, original)
    _drag(tab.pane, ax, (0.1, 0.1), (0.5, 0.5))
    assert not np.allclose(_view(ax), first_zoom)
    tab.pane.toolbar.back()  # the toolbar history follows our zooms
    assert np.allclose(_view(ax), first_zoom)
    _fire(tab.pane.canvas, 'button_press_event', ax.bbox.x0 + 10,
          ax.bbox.y0 + 10, button=3)
    assert np.allclose(_view(ax), original)


def test_redraw_starts_a_new_view_history(zoom_app):
    tab, ax = _scatter(zoom_app)
    _drag(tab.pane, ax, (0.1, 0.1), (0.4, 0.4))
    tab.logx.set(False)
    tab.safe_draw()  # e.g. a setting changed: full view again
    tab.pane.canvas.draw()
    ax = tab.pane.figure.axes[0]
    full = _view(ax)
    _drag(tab.pane, ax, (0.1, 0.1), (0.4, 0.4))
    assert not np.allclose(_view(ax), full)
    _fire(tab.pane.canvas, 'button_press_event', ax.bbox.x0 + 10,
          ax.bbox.y0 + 10, button=3)
    assert np.allclose(_view(ax), full)  # the new view, not the old zoom


def test_drag_is_ignored_while_toolbar_tools_are_active(zoom_app):
    tab, ax = _scatter(zoom_app)
    before = _view(ax)
    # a mode that the toolbar itself does not act on: ours must stay out
    tab.pane.toolbar.mode = 'some other tool'
    _drag(tab.pane, ax, (0.1, 0.1), (0.4, 0.4))
    assert np.allclose(_view(ax), before) and tab.pane._drag is None
    tab.pane.toolbar.mode = ''


def test_toolbar_zoom_tool_still_works_without_double_zooming(zoom_app):
    tab, ax = _scatter(zoom_app)
    x0, x1 = ax.get_xlim()
    tab.pane.toolbar.zoom()  # click the toolbar's magnifier
    _drag(tab.pane, ax, (0.25, 0.25), (0.75, 0.75))
    assert tab.pane._drag is None  # our handler stayed out of it
    lo, hi = ax.get_xlim()
    assert (hi - lo) == pytest.approx(0.5 * (x1 - x0), rel=0.02)
    tab.pane.toolbar.zoom()  # tool off again
    assert not tab.pane.toolbar.mode


def test_drag_on_colorbar_does_not_zoom(zoom_app):
    tab, ax = _scatter(zoom_app)
    tab.c_var.set('PkHt_ch2')
    tab.safe_draw()
    tab.pane.canvas.draw()
    ax, cbar = tab.pane.figure.axes[0], tab.pane.figure.axes[1]
    assert cbar.get_label() == '<colorbar>'
    before = (_view(ax), _view(cbar))
    _drag(tab.pane, cbar, (0.5, 0.1), (0.5, 0.5))
    assert np.allclose(_view(ax), before[0])
    assert np.allclose(_view(cbar), before[1])


def test_zoom_with_separate_y_axes_and_panels(zoom_app, hk):
    app = zoom_app
    app.session.add('hk', hk)
    tab = app.tabs['Time series']
    tab.selected = [('hk', 'Sample Flow LFE'), ('hk', 'YAG Power'),
                    ('hk', 'Chamber Temp')]
    tab.layout.set('axes')
    tab.select_dataset('hk')
    tab.safe_draw()
    tab.pane.canvas.draw()
    axes = tab.pane.figure.axes
    assert len(axes) == 3
    spans = [a.get_ylim()[1] - a.get_ylim()[0] for a in axes]
    _drag(tab.pane, axes[-1], (0.2, 0.25), (0.6, 0.75))
    for a, span in zip(axes, spans):  # every line's own axis zooms together
        assert (a.get_ylim()[1] - a.get_ylim()[0]) == pytest.approx(
            span / 2, rel=0.02)
    assert len({a.get_xlim() for a in axes}) == 1

    tab.layout.set('panels')
    tab.safe_draw()
    tab.pane.canvas.draw()
    panels = tab.pane.figure.axes
    y_other = panels[1].get_ylim()
    _drag(tab.pane, panels[0], (0.2, 0.25), (0.6, 0.75))
    assert panels[1].get_ylim() == y_other        # y is per panel...
    assert panels[1].get_xlim() == panels[0].get_xlim()  # ...time is shared


def test_psd_click_selects_time_but_drag_zooms(zoom_app, hk, config,
                                               processed):
    app = zoom_app
    psd = model.process_size_distributions(processed, hk, config, 60)
    name = app.session.add('psd', psd)
    app.show_dataset(name)
    tab = app.tabs['Size distributions']
    tab.pane.canvas.draw()
    top = tab.axes[0]
    assert tab.time_index is None
    _drag(tab.pane, top, (0.5, 0.5), (0.5, 0.5))   # a click
    assert tab.time_index is not None
    picked = tab.time_index
    tab.pane.canvas.draw()
    top = tab.axes[0]
    xlim = top.get_xlim()
    _drag(tab.pane, top, (0.1, 0.1), (0.3, 0.6))   # a drag
    assert tab.time_index == picked
    assert top.get_xlim() != xlim


def test_rubber_band_shows_during_drag_and_is_removed(zoom_app):
    from types import SimpleNamespace
    from matplotlib.backend_bases import MouseEvent
    tab, ax = _scatter(zoom_app)
    canvas, widget = tab.pane.canvas, tab.pane.canvas.get_tk_widget()
    box = ax.bbox
    before = set(widget.find_all())

    def send(name, fx, fy):
        gui = SimpleNamespace(x=int(100 + 200 * fx), y=int(100 + 100 * fy))
        event = MouseEvent(name, canvas, box.x0 + fx * box.width,
                           box.y0 + fy * box.height, button=1, guiEvent=gui)
        canvas.callbacks.process(name, event)
    send('button_press_event', 0.2, 0.2)
    send('motion_notify_event', 0.5, 0.5)
    send('motion_notify_event', 0.7, 0.6)
    added = set(widget.find_all()) - before
    assert len(added) == 1  # one outline, moved rather than re-created
    item = added.pop()
    assert widget.type(item) == 'rectangle'
    assert [int(c) for c in widget.coords(item)] == [140, 120, 240, 160]
    send('button_release_event', 0.7, 0.6)
    assert set(widget.find_all()) == before


# -- editing titles/labels and draft figures -----------------------------------
def test_axes_info_kinds_and_titles(processed, hk):
    fig = Figure(layout='constrained')
    plots.plot_scatter(fig, processed, 'PkHt_ch0', 'PkHt_ch1',
                       color='PkHt_ch2')
    kinds = [i['kind'] for i in drafts.axes_info(fig)]
    assert kinds == [drafts.MAIN, drafts.COLORBAR]
    info = drafts.axes_info(fig)[0]
    assert info['title'].endswith('points') and info['title_loc'] == 'left'
    assert info['xlabel'] == 'PkHt_ch0' and info['ylabel'] == 'PkHt_ch1'
    assert drafts.editable(info) == ('title', 'xlabel', 'ylabel')
    assert drafts.editable(drafts.axes_info(fig)[1]) == ('ylabel',)

    fig = Figure(layout='constrained')
    plots.plot_series(fig, [(hk, 'YAG Power', 'a'), (hk, 'Chamber Temp', 'b')],
                      plots.LAYOUT_AXES)
    infos = drafts.axes_info(fig)
    assert [i['kind'] for i in infos] == [drafts.MAIN, drafts.TWIN]
    assert drafts.editable(infos[1]) == ('ylabel',)

    fig = Figure()
    plots.plot_waveforms(fig, processed, 0, [])  # message only: no plot
    assert [i['kind'] for i in drafts.axes_info(fig)] == [drafts.HIDDEN]


def test_apply_text_changes_only_what_is_editable(processed):
    fig = Figure(layout='constrained')
    plots.plot_scatter(fig, processed, 'PkHt_ch0', 'PkHt_ch1',
                       color='PkHt_ch2')
    infos = drafts.axes_info(fig)
    infos[0].update(title='My title', xlabel='Scatter [counts]',
                    ylabel='Incandescence [counts]')
    infos[1].update(ylabel='Third channel', title='ignored', xlabel='ignored')
    drafts.apply_text(fig, 'Figure heading', infos)
    ax, cbar = fig.axes
    assert fig.get_suptitle() == 'Figure heading'
    assert ax.get_title(loc='left') == 'My title'  # stays where it was
    assert ax.get_title(loc='center') == ''
    assert ax.get_xlabel() == 'Scatter [counts]'
    assert ax.get_ylabel() == 'Incandescence [counts]'
    assert cbar.get_ylabel() == 'Third channel'
    assert cbar.get_title() == '' and cbar.get_xlabel() == ''
    # an emptied label really clears it
    infos[0].update(title='', ylabel='')
    drafts.apply_text(fig, None, infos[:1])
    assert ax.get_title(loc='left') == '' and ax.get_ylabel() == ''
    assert fig.get_suptitle() == 'Figure heading'  # None leaves it alone
    fig.savefig(os.devnull, format='png')  # still renders


def test_capture_and_restore_text_and_zoom(processed):
    fig = Figure(layout='constrained')
    plots.plot_scatter(fig, processed, 'PkHt_ch0', 'PkHt_ch1')
    infos = drafts.axes_info(fig)
    infos[0].update(title='Edited', xlabel='Edited x')
    drafts.apply_text(fig, 'Super', infos)
    fig.axes[0].set_xlim(100, 5000)
    fig.axes[0].set_ylim(50, 9000)
    state = json.loads(json.dumps(drafts.capture(fig)))  # via JSON

    fresh = Figure(layout='constrained')
    plots.plot_scatter(fresh, processed, 'PkHt_ch0', 'PkHt_ch1')
    drafts.restore(fresh, state)
    ax = fresh.axes[0]
    assert fresh.get_suptitle() == 'Super'
    assert ax.get_title(loc='left') == 'Edited'
    assert ax.get_xlabel() == 'Edited x'
    assert ax.get_xlim() == (100, 5000) and ax.get_ylim() == (50, 9000)

    # a structurally different figure is left alone instead of failing
    other = Figure()
    other.add_subplot(111)
    other.add_subplot(212)
    state['axes'][0]['kind'] = drafts.TWIN
    drafts.restore(other, state)
    assert other.axes[0].get_xlabel() == ''


def test_draft_file_roundtrip_and_validation(processed, tmp_path):
    fig = Figure()
    plots.plot_scatter(fig, processed, 'PkHt_ch0', 'PkHt_ch1')
    path = str(tmp_path / 'd.json')
    drafts.save_draft(path, 'Scatter / histogram',
                      {'x': 'PkHt_ch0', 'bins': np.int64(50),
                       'ratio': np.float64(0.5)}, fig, ['p'])
    draft = drafts.load_draft(path)
    assert draft['tab'] == 'Scatter / histogram' and draft['datasets'] == ['p']
    assert draft['settings']['bins'] == 50 and draft['version'] == 1
    assert draft['figure']['axes'][0]['xlabel'] == 'PkHt_ch0'

    bad = tmp_path / 'bad.json'
    bad.write_text('not json at all')
    with pytest.raises(ValueError, match='not a readable'):
        drafts.load_draft(str(bad))
    bad.write_text('{"hello": 1}')
    with pytest.raises(ValueError, match='not a PySP2 draft'):
        drafts.load_draft(str(bad))
    bad.write_text('[1, 2]')
    with pytest.raises(ValueError, match='not a PySP2 draft'):
        drafts.load_draft(str(bad))
    bad.write_text(json.dumps({'format': drafts.FORMAT, 'version': 99}))
    with pytest.raises(ValueError, match='newer version'):
        drafts.load_draft(str(bad))
    bad.write_text(json.dumps({'format': drafts.FORMAT, 'version': 1,
                               'tab': 'x'}))
    with pytest.raises(ValueError, match="no 'datasets'"):
        drafts.load_draft(str(bad))
    with pytest.raises(ValueError, match='not a readable'):
        drafts.load_draft(str(tmp_path / 'missing.json'))


@pytest.fixture
def draft_app(processed, hk, config):
    tk = pytest.importorskip('tkinter')
    from pysp2.gui.app import App
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    app.session.add('p', processed)
    app.session.add('hk', hk)
    app.session.add('psd', model.process_size_distributions(
        processed, hk, config, 60))
    yield app
    app.destroy()


def _label_editor(app, tab, suptitle=None, fields=None):
    """Opens the label editor (non-modal here) and sets its fields."""
    from pysp2.gui.app import LabelEditor
    editor = LabelEditor(tab, tab.pane, tab.safe_draw)
    if suptitle is not None:
        editor.suptitle.set(suptitle)
    for (idx, field), value in (fields or {}).items():
        editor.vars[(idx, field)].set(value)
    return editor


def test_label_editor_applies_edits(draft_app):
    app = draft_app
    tab = app.tabs['Scatter / histogram']
    tab.select_dataset('p')
    tab.c_var.set('PkHt_ch2')
    tab.safe_draw()
    editor = _label_editor(app, tab, suptitle='Draft 1')
    editor.vars[(0, 'title')].set('Peak heights')
    editor.vars[(0, 'xlabel')].set('Scattering [counts]')
    editor.vars[(1, 'ylabel')].set('Channel 2')
    # fields that cannot be edited are disabled
    from tkinter import ttk
    disabled = [w for w in editor.winfo_children()
                if isinstance(w, ttk.Entry) and str(w.cget('state')) ==
                'disabled']
    assert len(disabled) == 2  # colour bar title and x label
    editor.ok()
    fig = tab.pane.figure
    assert fig.get_suptitle() == 'Draft 1'
    assert fig.axes[0].get_title(loc='left') == 'Peak heights'
    assert fig.axes[0].get_xlabel() == 'Scattering [counts]'
    assert fig.axes[1].get_ylabel() == 'Channel 2'

    # 'Reset to defaults' redraws the plot
    editor = _label_editor(app, tab)
    editor.reset()
    assert tab.pane.figure.axes[0].get_xlabel() == 'PkHt_ch0'
    assert tab.pane.figure.get_suptitle() == ''


def test_edit_labels_without_a_plot_reports_it(draft_app):
    tab = draft_app.tabs['Waveforms']
    tab.pane.show_message('nothing')
    tab.edit_labels()  # must not open a (modal) dialog
    assert 'no plot' in draft_app.status_label['text']


def test_draft_roundtrip_scatter(draft_app, tmp_path):
    app = draft_app
    tab = app.tabs['Scatter / histogram']
    tab.select_dataset('p')
    tab.x_var.set('PkHt_ch0')
    tab.y_var.set('PkHt_ch1')
    tab.c_var.set('PkHt_ch2')
    tab.logx.set(True)
    tab.bins.set(33)
    tab.safe_draw()
    tab.pane.canvas.draw()
    _label_editor(app, tab, 'Draft', {(0, 'xlabel'): 'X!'}).ok()
    tab.pane.figure.axes[0].set_xlim(200, 3000)
    app.notebook.select(tab)
    path = str(tmp_path / 'scatter.json')
    app.save_draft(path)

    # change everything, even the tab, then load the draft
    tab.logx.set(False)
    tab.x_var.set('PkHt_ch2')
    tab.c_var.set('(none)')
    tab.bins.set(10)
    tab.safe_draw()
    app.notebook.select(app.tabs['Time series'])
    app.load_draft(path)
    assert app.notebook.select() == str(tab)
    assert tab.logx.get() and tab.x_var.get() == 'PkHt_ch0'
    assert tab.c_var.get() == 'PkHt_ch2' and tab.bins.get() == 33
    fig = tab.pane.figure
    assert fig.get_suptitle() == 'Draft'
    assert fig.axes[0].get_xlabel() == 'X!'
    assert fig.axes[0].get_xlim() == pytest.approx((200, 3000))
    # the toolbar's Back/Home lead to the full view, not the loaded zoom
    tab.pane.toolbar.home()
    assert fig.axes[0].get_xlim() != pytest.approx((200, 3000))


def test_draft_roundtrip_timeseries_psd_and_waveforms(draft_app, tmp_path):
    app = draft_app
    # time series with lines from two datasets
    ts = app.tabs['Time series']
    ts.selected = [('hk', 'YAG Power'), ('p', 'PkHt_ch0')]
    ts.layout.set('overlay')
    ts.markers.set(True)
    ts.select_dataset('hk')
    ts.safe_draw()
    app.notebook.select(ts)
    path = str(tmp_path / 'ts.json')
    app.save_draft(path)
    assert drafts.load_draft(path)['datasets'] == ['hk', 'p']
    ts.selected = []
    ts.layout.set('panels')
    ts.markers.set(False)
    ts.safe_draw()
    app.load_draft(path)
    assert ts.selected == [('hk', 'YAG Power'), ('p', 'PkHt_ch0')]
    assert ts.layout.get() == 'overlay' and ts.markers.get()
    assert len(ts.pane.figure.axes) == 1

    # size distribution with a selected time and log axes
    psd = app.tabs['Size distributions']
    psd.select_dataset('psd')
    psd.logv.set(True)
    psd.logy.set(True)
    psd.time_index = 4
    psd.safe_draw()
    app.notebook.select(psd)
    path = str(tmp_path / 'psd.json')
    app.save_draft(path)
    psd.logv.set(False)
    psd.logy.set(False)
    psd.time_index = None
    app.load_draft(path)
    assert psd.logv.get() and psd.logy.get() and psd.time_index == 4
    assert psd.axes[1].get_yscale() == 'log'

    # waveforms: a record of a filtered list with chosen channels
    wf = app.tabs['Waveforms']
    wf.select_dataset('p')
    wf.filter_var.set('PkHt_ch0')
    wf.fmin.set('2000')
    wf.apply_filter()
    wf.show(2)
    event = wf.event
    for c, v in wf.chan_vars:
        v.set(c in (0, 4))
    wf.fit_var.set(False)
    wf.safe_draw()
    app.notebook.select(wf)
    path = str(tmp_path / 'wf.json')
    app.save_draft(path)
    wf.filter_var.set('(none)')
    wf.fmin.set('')
    wf.apply_filter()
    for c, v in wf.chan_vars:
        v.set(True)
    app.load_draft(path)
    assert wf.event == event and wf.filter_var.get() == 'PkHt_ch0'
    assert [c for c, v in wf.chan_vars if v.get()] == [0, 4]
    assert not wf.fit_var.get()
    assert len(wf.pane.figure.axes) == 1  # only the scattering panel


def test_load_draft_errors_are_clear(draft_app, tmp_path):
    app = draft_app
    tab = app.tabs['Scatter / histogram']
    tab.select_dataset('p')
    tab.safe_draw()
    app.notebook.select(tab)
    path = str(tmp_path / 'd.json')
    app.save_draft(path)
    draft = json.load(open(path))

    # dataset not loaded
    app.session.remove('p')
    with pytest.raises(ValueError, match='Open these datasets first.*\np'):
        app.load_draft(path)
    app.session.add('p', model.process_waveforms(
        pysp2.io.read_sp2(pysp2.testing.EXAMPLE_SP2B).isel(
            event_index=slice(0, 20)),
        pysp2.io.read_config(pysp2.testing.EXAMPLE_INI)))
    # variable missing from the dataset
    draft['settings']['x'] = 'NoSuchVariable'
    json.dump(draft, open(path, 'w'))
    with pytest.raises(ValueError, match="'NoSuchVariable' is not available"):
        app.load_draft(path)
    # unknown tab
    draft['tab'] = 'Nonsense'
    json.dump(draft, open(path, 'w'))
    with pytest.raises(ValueError, match='does not exist'):
        app.load_draft(path)


def test_cannot_save_draft_of_variables_tab_or_empty_plot(draft_app,
                                                          tmp_path):
    app = draft_app
    app.notebook.select(app.tabs['Variables'])
    with pytest.raises(ValueError, match='no figure'):
        app.save_draft(str(tmp_path / 'x.json'))
    tab = app.tabs['Waveforms']
    tab.pane.figure.clear()
    app.notebook.select(tab)
    with pytest.raises(ValueError, match='no plot'):
        app.save_draft(str(tmp_path / 'x.json'))


# -- datasets reopen automatically with a draft --------------------------------
def test_session_tracks_sources(raw):
    s = model.Session()
    sub = raw.isel(event_index=slice(0, 3))
    recipe = model.recipe_open('/some/x.sp2b')
    name = s.add('x', sub, recipe)
    assert s.source_of(name) == recipe and recipe['path'] == '/some/x.sp2b'
    s.add('y', sub)  # no recipe: simply not recreatable
    assert s.source_of('y') is None
    s.remove(name)
    assert name not in s.sources
    s.add('z', sub, recipe)
    s.remove_many(['z'])
    assert s.sources == {}


def test_recipes_nest_and_collect_files():
    raw = model.recipe_open('/d/a.sp2b')
    proc = model.recipe_process(raw, '/d/a.ini', '/d/my.cal')
    hk = model.recipe_open('/d/a.hk')
    psd = model.recipe_psd(proc, hk, '/d/a.ini', None, 60)
    assert set(model.recipe_paths(psd)) == {
        '/d/a.sp2b', '/d/a.ini', '/d/my.cal', '/d/a.hk'}
    assert psd['particles']['input'] == raw and psd['calibration'] is None
    assert model.recipe_key(proc) == model.recipe_key(dict(proc))
    # a dataset that cannot be recreated makes its products unrecreatable
    assert model.recipe_process(None, '/d/a.ini', None) is None
    assert model.recipe_calibrate(None, None) is None
    assert model.recipe_psd(None, hk, '/d/a.ini', None, 60) is None


def test_rebuild_matches_the_original_processing(raw, config, hk, cal_file):
    ini, sp2b = pysp2.testing.EXAMPLE_INI, pysp2.testing.EXAMPLE_SP2B
    r_raw = model.recipe_open(sp2b)
    r_proc = model.recipe_process(r_raw, ini, cal_file)
    ds = model.rebuild(r_proc)
    cal, _ = model.load_calibration(cal_file)
    direct = model.process_waveforms(raw, config, cal)
    np.testing.assert_allclose(ds['ScatDiaSO4'], direct['ScatDiaSO4'],
                               equal_nan=True)
    assert ds.attrs['calibration'] == 'test.cal'
    plain = model.rebuild(model.recipe_process(r_raw, ini, None))
    assert plain.attrs['calibration'] == 'DMTGlobals defaults'

    r_hk = model.recipe_open(pysp2.testing.EXAMPLE_HK)
    psd = model.rebuild(model.recipe_psd(r_proc, r_hk, ini, cal_file, 60))
    assert model.classify(psd) == model.PSD
    assert model.rebuild({'op': 'open', 'path': sp2b}).sizes[
        'event_index'] == raw.sizes['event_index']


def test_rebuild_reuses_existing_datasets_and_rejects_bad_input(config):
    calls = []
    real = model.process_waveforms

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)
    r_raw = model.recipe_open(pysp2.testing.EXAMPLE_SP2B)
    r_proc = model.recipe_process(r_raw, pysp2.testing.EXAMPLE_INI, None)
    have = {}
    model.process_waveforms = counting
    try:
        first = model.rebuild(r_proc, have=have)
        again = model.rebuild(r_proc, have=have)  # served from `have`
    finally:
        model.process_waveforms = real
    assert first is again and len(calls) == 1
    with pytest.raises(ValueError, match='Unknown recipe'):
        model.rebuild({'op': 'nonsense'})
    with pytest.raises(FileNotFoundError, match='nowhere.sp2b'):
        model.rebuild(model.recipe_open('/nowhere.sp2b'))
    with pytest.raises(ValueError, match='probe configuration'):
        model.rebuild({'op': 'process', 'input': r_raw, 'config': None,
                       'calibration': None})


def test_resolver_finds_files_moved_next_to_the_draft(tmp_path):
    import shutil
    folder = tmp_path / 'project'
    folder.mkdir()
    recipe = model.recipe_open('/old/place/data.hk')
    resolve = model.make_resolver(str(folder))
    assert resolve('/old/place/data.hk') is None
    assert model.missing_files([recipe], resolve) == ['/old/place/data.hk']
    shutil.copy(pysp2.testing.EXAMPLE_HK, folder / 'data.hk')
    assert resolve('/old/place/data.hk') == str(folder / 'data.hk')
    assert model.missing_files([recipe], resolve) == []
    assert resolve(pysp2.testing.EXAMPLE_HK) == pysp2.testing.EXAMPLE_HK


def _pump(app, condition, seconds=120):
    import time
    end = time.time() + seconds
    while not condition() and time.time() < end:
        app.update()
        time.sleep(0.05)
    app.update()
    assert condition(), 'timed out'


@pytest.fixture
def real_app():
    tk = pytest.importorskip('tkinter')
    from pysp2.gui.app import App
    try:
        app = App()
    except tk.TclError:
        pytest.skip('no display available')
    yield app
    app.destroy()


def test_draft_reopens_files_processing_and_distributions(real_app,
                                                          tmp_path):
    app = real_app
    app.open_paths([pysp2.testing.EXAMPLE_SP2B, pysp2.testing.EXAMPLE_HK])
    _pump(app, lambda: len(app.session.datasets) == 2 and not app.busy)
    raw_name, hk_name = app.session.names()
    assert app.session.config_path.endswith('.ini')  # found beside the .sp2b
    app.dataset_list.selection_set(0)
    app.cmd_process()
    _pump(app, lambda: len(app.session.datasets) == 3 and not app.busy)
    proc = raw_name + ' (processed)'
    app._psd_dialog = lambda hks: ([proc], hk_name, 60)
    app.cmd_psd()
    _pump(app, lambda: len(app.session.datasets) == 4 and not app.busy)
    psd = proc + ' (size distributions)'
    assert app.session.source_of(psd)['op'] == 'psd'

    ts = app.tabs['Time series']
    ts.selected = [(hk_name, 'YAG Power'), (proc, 'PkHt_ch0')]
    ts.layout.set('overlay')
    ts.select_dataset(hk_name)
    ts.safe_draw()
    app.notebook.select(ts)
    ts_draft = str(tmp_path / 'ts.json')
    app.save_draft(ts_draft)
    sources = drafts.load_draft(ts_draft)['sources']
    assert set(sources) == {hk_name, proc}
    assert sources[proc]['op'] == 'process'
    assert sources[proc]['input']['op'] == 'open'

    ptab = app.tabs['Size distributions']
    ptab.select_dataset(psd)
    ptab.logv.set(True)
    ptab.time_index = 3
    ptab.safe_draw()
    app.notebook.select(ptab)
    psd_draft = str(tmp_path / 'psd.json')
    app.save_draft(psd_draft)

    # close everything, then load the time-series draft: the .hk file and the
    # processed waveforms are recreated from their files and steps
    app.session.remove_many(list(app.session.datasets))
    assert app.session.names() == []
    loaded = []
    app.load_draft(ts_draft, lambda: loaded.append(1))
    _pump(app, lambda: loaded and not app.busy)
    assert set(app.session.names()) == {hk_name, proc}
    assert ts.selected == [(hk_name, 'YAG Power'), (proc, 'PkHt_ch0')]
    assert len(ts.pane.figure.axes) == 1
    assert len(ts.pane.figure.axes[0].lines) == 2
    assert model.classify(app.session.get(proc)) == model.WAVEFORM
    assert model.has_sizes(app.session.get(proc))

    # the distributions draft reuses the datasets that are open now
    calls = []
    real = model.process_waveforms
    model.process_waveforms = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        loaded.clear()
        app.load_draft(psd_draft, lambda: loaded.append(1))
        _pump(app, lambda: loaded and not app.busy)
    finally:
        model.process_waveforms = real
    assert calls == []  # the processed waveforms were not made again
    assert psd in app.session.names()
    assert ptab.logv.get() and ptab.time_index == 3
    assert app.notebook.select() == str(ptab)


def test_draft_with_missing_file_fails_before_changing_anything(real_app,
                                                                tmp_path):
    import shutil
    app = real_app
    copy = tmp_path / os.path.basename(pysp2.testing.EXAMPLE_HK)
    shutil.copy(pysp2.testing.EXAMPLE_HK, copy)
    app.open_paths([str(copy)])
    _pump(app, lambda: len(app.session.datasets) == 1 and not app.busy)
    name = app.session.names()[0]
    tab = app.tabs['Time series']
    tab.selected = [(name, 'YAG Power')]
    tab.select_dataset(name)
    tab.safe_draw()
    app.notebook.select(tab)
    draft = str(tmp_path / 'd.json')
    app.save_draft(draft)
    app.session.remove(name)
    copy.unlink()
    app.notebook.select(app.tabs['Scatter / histogram'])
    with pytest.raises(ValueError, match='cannot be found') as exc:
        app.load_draft(draft)
    assert str(copy) in str(exc.value)
    assert app.session.names() == []
    assert app.notebook.select() == str(app.tabs['Scatter / histogram'])
    # put the file next to the draft instead: it is found there
    moved = tmp_path / 'elsewhere'
    moved.mkdir()
    import shutil as sh
    sh.copy(pysp2.testing.EXAMPLE_HK, moved / copy.name)
    sh.move(draft, moved / 'd.json')
    loaded = []
    app.load_draft(str(moved / 'd.json'), lambda: loaded.append(1))
    _pump(app, lambda: loaded and not app.busy)
    assert app.session.names() == [name]
    assert tab.selected == [(name, 'YAG Power')]


def test_old_drafts_without_sources_still_load_the_old_way(real_app,
                                                           tmp_path):
    app = real_app
    app.session.add('hk', pysp2.io.read_hk_file(pysp2.testing.EXAMPLE_HK))
    tab = app.tabs['Time series']
    tab.selected = [('hk', 'YAG Power')]
    tab.select_dataset('hk')
    tab.safe_draw()
    app.notebook.select(tab)
    path = str(tmp_path / 'd.json')
    app.save_draft(path)
    draft = json.load(open(path))
    assert draft['sources'] == {}  # opened without a recipe: none saved
    del draft['sources']  # what an older draft looks like
    json.dump(draft, open(path, 'w'))
    app.load_draft(path)  # the dataset is open: fine
    app.session.remove('hk')
    with pytest.raises(ValueError, match='does not say how'):
        app.load_draft(path)


# -- size distributions from several particle datasets -------------------------
@pytest.fixture(scope="module")
def two_halves(raw, config, tmp_path_factory):
    """Two intermediate .dat files that together hold 1500 particles."""
    folder = tmp_path_factory.mktemp('halves')
    fitted_all = model.fit_waveforms(raw.isel(event_index=slice(0, 1500)),
                                     config)
    paths = []
    for n, part in enumerate((slice(0, 750), slice(750, 1500))):
        path = str(folder / ('half%d.dat' % n))
        model.save_dat(fitted_all.isel(event_index=part), path)
        paths.append(path)
    return fitted_all, paths


def test_combine_particles_joins_in_time_order(two_halves):
    _, (a, b) = two_halves
    da, db = model.load_dat(a, 'particle'), model.load_dat(b, 'particle')
    joined = model.combine_particles([db, da])  # given out of order
    assert joined.sizes['index'] == 1500 and model.has_sizes(joined)
    times = joined['DateTimeWaveUTC'].values
    assert (np.diff(times) >= 0).all()
    assert model.combine_particles([da]) is da
    with pytest.raises(ValueError, match='No particle datasets'):
        model.combine_particles([])


def test_combine_mixes_processed_waveforms_and_dat_files(two_halves, config):
    fitted, (a, b) = two_halves
    first = model.calibrate_particles(fitted.isel(event_index=slice(0, 750)))
    second = model.load_dat(b, 'particle')  # still intermediate
    assert 'event_index' in first.dims and 'index' in second.dims
    joined = model.combine_particles([second, first])
    assert joined.sizes['index'] == 1500 and model.has_sizes(joined)


def test_distributions_from_several_dat_files_match_the_whole(two_halves, hk,
                                                              config,
                                                              cal_file):
    fitted, (a, b) = two_halves
    cal, _ = model.load_calibration(cal_file)
    parts = [model.load_dat(p, 'particle') for p in (b, a)]
    several = model.process_size_distributions(parts, hk, config, 60, cal)
    whole = model.process_size_distributions(
        model.calibrate_particles(fitted, cal), hk, config, 60, cal)
    for var in ('NumConcIncan', 'NumConcScat', 'ScatNumEnsemble'):
        np.testing.assert_allclose(several[var], whole[var], rtol=1e-6)
    only_one = model.process_size_distributions(parts[1], hk, config, 60, cal)
    assert np.nansum(only_one['NumConcScat']) < np.nansum(
        several['NumConcScat'])  # the second file really adds particles


def test_recipe_for_several_particle_datasets(two_halves, config):
    _, (a, b) = two_halves
    ra, rb = (model.recipe_open_dat([p], 'particle') for p in (a, b))
    rhk = model.recipe_open(pysp2.testing.EXAMPLE_HK)
    ini = pysp2.testing.EXAMPLE_INI
    recipe = model.recipe_psd([ra, rb], rhk, ini, None, 60)
    assert recipe['particles'] == [ra, rb]
    assert set(model.recipe_paths(recipe)) == {
        os.path.abspath(a), os.path.abspath(b),
        os.path.abspath(pysp2.testing.EXAMPLE_HK), os.path.abspath(ini)}
    assert model.recipe_psd([ra], rhk, ini, None, 60)['particles'] == ra
    assert model.recipe_psd([ra, None], rhk, ini, None, 60) is None
    rebuilt = model.rebuild(recipe)
    direct = model.process_size_distributions(
        [model.load_dat(p, 'particle') for p in (a, b)],
        pysp2.io.read_hk_file(pysp2.testing.EXAMPLE_HK), config, 60)
    np.testing.assert_allclose(rebuilt['NumConcIncan'],
                               direct['NumConcIncan'])


def test_psd_dialog_selects_several_and_adds_files(real_app, two_halves,
                                                   tmp_path):
    from pysp2.gui.app import PSDDialog
    app = real_app
    fitted, (a, b) = two_halves
    app.session.add('processed', model.calibrate_particles(
        fitted.isel(event_index=slice(0, 100))))
    dialog = PSDDialog(app, ['hk'], preselect=['processed'])
    assert str(dialog.listbox.cget('selectmode')) == 'extended'
    assert dialog.selected() == ['processed']

    # files are added from disk, opened as datasets, and selected as well
    conc = tmp_path / 'c.dat'
    conc.write_text(CONC_DAT)
    errors = dialog.add_paths([a, b, str(conc), str(tmp_path / 'no.dat')])
    assert len(errors) == 2
    assert 'not a particle .dat' in errors[0]
    assert dialog.selected() == ['processed', 'half0.dat', 'half1.dat']
    assert app.session.source_of('half0.dat')['op'] == 'open_dat'
    assert dialog.count.cget('text').startswith('3 of 3')

    dialog.listbox.selection_clear(0, 'end')
    dialog.listbox.selection_set(1, 2)
    dialog._count()
    dialog.interval.set(120)
    dialog.ok()
    assert dialog.result == (['half0.dat', 'half1.dat'], 'hk', 120)


def test_psd_dialog_select_all_and_cancel(real_app, two_halves):
    from pysp2.gui.app import PSDDialog
    app = real_app
    _, (a, b) = two_halves
    dialog = PSDDialog(app, ['hk'])
    assert dialog.candidates == []  # nothing loaded yet
    assert dialog.add_paths([a, b]) == []
    dialog.select_all()
    assert dialog.selected() == ['half0.dat', 'half1.dat']
    dialog.destroy()
    assert dialog.result is None


def test_cmd_psd_with_several_particle_datasets(real_app, two_halves,
                                                hk, config):
    app = real_app
    _, (a, b) = two_halves
    app.session.add('hk', hk, model.recipe_open(pysp2.testing.EXAMPLE_HK))
    app.session.set_config(config, pysp2.testing.EXAMPLE_INI)
    for n, p in (('half0.dat', a), ('half1.dat', b)):
        app.session.add(n, model.load_dat(p, 'particle'),
                        model.recipe_open_dat([p], 'particle'))
    app._psd_dialog = lambda hks: (['half0.dat', 'half1.dat'], 'hk', 60)
    app.cmd_psd()
    name = 'half0.dat +1 more (size distributions)'
    _pump(app, lambda: name in app.session.datasets and not app.busy)
    recipe = app.session.source_of(name)
    assert recipe['op'] == 'psd' and len(recipe['particles']) == 2
    assert app.session.get(name).attrs['calibration']


# -- colour map, scale, limits and label (right-click menu) --------------------
def _colour_fig(processed, color='PkHt_ch2'):
    fig = Figure(layout='constrained')
    plots.plot_scatter(fig, processed, 'PkHt_ch0', 'PkHt_ch1', color=color)
    return fig


def test_colours_find_and_describe_mappables(processed, hk, config):
    fig = _colour_fig(processed)
    (m,) = colours.mappables(fig)
    assert m.colorbar.ax is fig.axes[1]
    now = colours.current(m)
    assert now['cmap'] == 'viridis' and now['scale'] == 'linear'
    assert now['vmin'] < now['vmax']
    plain = Figure()
    plots.plot_scatter(plain, processed, 'PkHt_ch0', 'PkHt_ch1')
    assert colours.mappables(plain) == []  # nothing is colour mapped
    psd = model.process_size_distributions(processed, hk, config, 60)
    fig = Figure(layout='constrained')
    plots.plot_psd(fig, psd, 'ScatNumEnsemble')
    (mesh,) = colours.mappables(fig)
    assert colours.current(mesh)['scale'] == 'log'
    fig = Figure(layout='constrained')
    plots.plot_scatter(fig, processed, 'PkHt_ch0', 'PkHt_ch1',
                       mode='hist2d')
    assert len(colours.mappables(fig)) == 1


def test_colours_apply_map_scale_limits_and_label(processed):
    fig = _colour_fig(processed)
    (m,) = colours.mappables(fig)
    lo, hi = colours.current(m)['vmin'], colours.current(m)['vmax']
    colours.apply(fig, {'cmap': 'plasma_r'})
    assert m.get_cmap().name == 'plasma_r' and m.norm.vmin == lo
    colours.apply(fig, {'cmap': 'plasma_r', 'vmin': 10, 'vmax': 5000})
    assert (m.norm.vmin, m.norm.vmax) == (10, 5000)
    assert m.colorbar.ax.get_ylim() == pytest.approx((10, 5000))
    colours.apply(fig, {'scale': 'log', 'vmin': 10, 'vmax': 5000})
    from matplotlib.colors import LogNorm
    assert isinstance(m.norm, LogNorm)
    colours.apply(fig, {'scale': 'linear'})
    assert not isinstance(m.norm, LogNorm)
    # limits keep a log scale that is already there
    colours.apply(fig, {'scale': 'log'})
    colours.apply(fig, {'vmin': 20, 'vmax': 4000})
    assert isinstance(m.norm, LogNorm) and m.norm.vmin == 20
    colours.apply(fig, {'label': 'Third channel [counts]'})
    assert m.colorbar.ax.get_ylabel() == 'Third channel [counts]'
    colours.apply(fig, {'label': ''})
    assert m.colorbar.ax.get_ylabel() == ''
    fig.savefig(os.devnull, format='png')  # still draws


def test_colours_log_scale_needs_positive_data_and_sane_limits():
    fig = Figure()
    ax = fig.add_subplot(111)
    sc = ax.scatter([1, 2, 3], [1, 2, 3], c=[-3.0, -2.0, -1.0])
    fig.colorbar(sc, ax=ax)
    with pytest.raises(ValueError, match='positive'):
        colours.apply(fig, {'scale': 'log'})
    with pytest.raises(ValueError, match='below'):
        colours.apply(fig, {'vmin': 5, 'vmax': 1})
    assert colours.toggle_reversed('viridis') == 'viridis_r'
    assert colours.toggle_reversed('viridis_r') == 'viridis'


def _menu_entries(menu):
    out = {}
    for i in range(menu.index('end') + 1):
        if menu.type(i) not in ('separator', 'tearoff'):
            out[menu.entrycget(i, 'label')] = i
    return out


def _submenu(menu, label):
    return menu.nametowidget(menu.entrycget(_menu_entries(menu)[label],
                                            'menu'))


def test_colour_menu_changes_map_and_scale(zoom_app):
    tab, _ = _scatter(zoom_app)
    tab.c_var.set('PkHt_ch2')
    tab.safe_draw()
    pane = tab.pane
    (m,) = colours.mappables(pane.figure)
    menu = pane.build_colour_menu(m)
    assert list(_menu_entries(menu)) == [
        'Colour map', 'Colour scale', 'Set colour limits...',
        'Edit colourbar label...', 'Reset colour settings', 'Reset view']
    cmaps = _submenu(menu, 'Colour map')
    entries = _menu_entries(cmaps)
    assert set(colours.CMAPS) <= set(entries)
    cmaps.invoke(entries['plasma'])
    assert m.get_cmap().name == 'plasma' and pane.colour_prefs['cmap'] == \
        'plasma'
    # 'Reverse' (a checkbutton) flips it, and keeps the chosen map
    last = cmaps.index('end')
    cmaps.invoke(last)
    assert m.get_cmap().name == 'plasma_r'
    scales = _submenu(menu, 'Colour scale')
    scales.invoke(1)  # Logarithmic
    from matplotlib.colors import LogNorm
    assert isinstance(m.norm, LogNorm) and pane.colour_prefs['scale'] == 'log'
    scales.invoke(0)
    assert not isinstance(m.norm, LogNorm)
    # the menu reflects what is set the next time it opens
    again = pane.build_colour_menu(m)
    assert _submenu(again, 'Colour map').index('end') == last


def test_colour_settings_survive_redraws_but_limits_follow_the_data(
        zoom_app):
    tab, _ = _scatter(zoom_app)
    tab.c_var.set('PkHt_ch2')
    tab.safe_draw()
    pane = tab.pane
    pane.set_colour_pref(cmap='magma', scale='log', vmin=50, vmax=9000,
                         label='Mine')
    tab.logx.set(True)
    tab.safe_draw()  # same data: everything is kept
    (m,) = colours.mappables(pane.figure)
    assert m.get_cmap().name == 'magma' and m.norm.vmin == 50
    assert m.colorbar.ax.get_ylabel() == 'Mine'
    tab.c_var.set('PkHt_ch1')  # different data: map/scale stay, rest goes
    tab.safe_draw()
    (m,) = colours.mappables(pane.figure)
    assert m.get_cmap().name == 'magma'
    assert set(pane.colour_prefs) == {'cmap', 'scale'}
    assert m.norm.vmin != 50
    # 'Reset colour settings' goes back to the automatic ones
    pane.reset_colour_settings()
    (m,) = colours.mappables(pane.figure)
    assert pane.colour_prefs == {} and m.get_cmap().name == 'viridis'


def test_log_scale_without_positive_values_is_reported_not_kept(zoom_app):
    tab, _ = _scatter(zoom_app)
    ds = zoom_app.session.get('p').copy()
    ds['Neg'] = -np.abs(ds['PkHt_ch2']) - 1
    zoom_app.session.add('neg', ds)
    tab.select_dataset('neg')
    tab.c_var.set('Neg')
    tab.safe_draw()
    (m,) = colours.mappables(tab.pane.figure)
    tab.pane.set_colour_pref(scale='log')
    assert 'positive' in zoom_app.status_label['text']
    assert 'scale' not in tab.pane.colour_prefs  # not kept
    assert len(colours.mappables(tab.pane.figure)) == 1  # plot still there


def test_colourbar_label_edit_and_label_editor_persist(zoom_app, monkeypatch):
    from tkinter import simpledialog
    tab, _ = _scatter(zoom_app)
    tab.c_var.set('PkHt_ch2')
    tab.safe_draw()
    pane = tab.pane
    (m,) = colours.mappables(pane.figure)
    monkeypatch.setattr(simpledialog, 'askstring',
                        lambda *a, **k: 'Low-gain peak [counts]')
    pane.edit_colour_label(m)
    assert m.colorbar.ax.get_ylabel() == 'Low-gain peak [counts]'
    tab.safe_draw()
    assert colours.mappables(pane.figure)[0].colorbar.ax.get_ylabel() == \
        'Low-gain peak [counts]'
    monkeypatch.setattr(simpledialog, 'askstring', lambda *a, **k: None)
    pane.edit_colour_label(m)  # cancelled: unchanged
    assert pane.colour_prefs['label'] == 'Low-gain peak [counts]'
    # editing the colour bar in the titles/labels dialog also persists
    from pysp2.gui.app import LabelEditor
    editor = LabelEditor(tab, pane, tab.safe_draw)
    editor.vars[(1, 'ylabel')].set('From the dialog')
    editor.ok()
    tab.safe_draw()
    assert colours.mappables(pane.figure)[0].colorbar.ax.get_ylabel() == \
        'From the dialog'


def test_limits_dialog_and_auto_limits(zoom_app, monkeypatch):
    from pysp2.gui import app as app_module
    tab, _ = _scatter(zoom_app)
    tab.c_var.set('PkHt_ch2')
    tab.safe_draw()
    pane = tab.pane
    (m,) = colours.mappables(pane.figure)
    dialog = app_module.LimitsDialog(pane, None, None, (0, 1))
    dialog.vmin.set('abc')
    dialog.result = 'untouched'
    import tkinter.messagebox as mb
    monkeypatch.setattr(mb, 'showerror', lambda *a, **k: None)
    dialog.ok()
    assert dialog.result == 'untouched'  # not a number: dialog stays open
    dialog.vmin.set('20')
    dialog.vmax.set('5')
    dialog.ok()
    assert dialog.result == 'untouched'  # minimum above maximum
    dialog.vmax.set('5000')
    dialog.ok()
    assert dialog.result == (20.0, 5000.0)
    d2 = app_module.LimitsDialog(pane, 20, None, (0, 1))
    assert d2.vmin.get() == '20' and d2.vmax.get() == ''
    d2.vmin.set('')
    d2.ok()
    assert d2.result == (None, None)

    class Fake:
        def __init__(self, result):
            self.result = result
    pane.wait_window = lambda w: None
    monkeypatch.setattr(app_module, 'LimitsDialog',
                        lambda *a, **k: Fake((20.0, 5000.0)))
    pane.edit_colour_limits(m)
    assert (m.norm.vmin, m.norm.vmax) == (20, 5000)
    monkeypatch.setattr(app_module, 'LimitsDialog',
                        lambda *a, **k: Fake((None, None)))
    pane.edit_colour_limits(m)  # both empty: back to automatic limits
    (m,) = colours.mappables(pane.figure)
    assert 'vmin' not in pane.colour_prefs and m.norm.vmin != 20
    monkeypatch.setattr(app_module, 'LimitsDialog',
                        lambda *a, **k: Fake(None))
    pane.edit_colour_limits(m)  # cancelled
    assert 'vmin' not in pane.colour_prefs


def test_right_click_opens_colour_menu_on_colourbar_and_data_only(zoom_app):
    tab, ax = _scatter(zoom_app)  # no colour mapping: right-click resets
    pane = tab.pane
    opened = []
    pane.show_colour_menu = lambda m, x=None, y=None: opened.append(m)
    _drag(pane, ax, (0.1, 0.1), (0.4, 0.4))
    zoomed = _view(ax)
    _fire(pane.canvas, 'button_press_event', ax.bbox.x0 + 10,
          ax.bbox.y0 + 10, button=3)
    assert opened == [] and not np.allclose(_view(ax), zoomed)

    tab.c_var.set('PkHt_ch2')
    tab.safe_draw()
    pane.canvas.draw()
    ax, cbar = pane.figure.axes
    (m,) = colours.mappables(pane.figure)
    _fire(pane.canvas, 'button_press_event', cbar.bbox.x0 + 3,
          cbar.bbox.y0 + 30, button=3)
    assert opened == [m]  # on the colour bar
    # on a data point: find one and click exactly on it
    xy = ax.transData.transform(m.get_offsets()[0])
    _fire(pane.canvas, 'button_press_event', xy[0], xy[1], button=3)
    assert opened == [m, m]
    # in the emptiest spot of the plot the view is reset instead
    pts = ax.transData.transform(m.get_offsets())
    box = ax.bbox
    grid = np.array([(x, y) for x in np.linspace(box.x0 + 3, box.x1 - 3, 60)
                     for y in np.linspace(box.y0 + 3, box.y1 - 3, 40)])
    gaps = [np.hypot(*(pts - g).T).min() for g in grid]
    spot = grid[int(np.argmax(gaps))]
    assert max(gaps) > 10, 'no empty spot found to test with'
    _fire(pane.canvas, 'button_press_event', *spot, button=3)
    assert opened == [m, m]  # no new menu


def test_size_distribution_right_click_and_checkbox_stay_in_sync(
        zoom_app, hk, config, processed):
    app = zoom_app
    name = app.session.add('psd', model.process_size_distributions(
        processed, hk, config, 60))
    app.show_dataset(name)
    tab = app.tabs['Size distributions']
    pane = tab.pane
    pane.canvas.draw()
    opened = []
    pane.show_colour_menu = lambda m, x=None, y=None: opened.append(m)
    top = tab.axes[0]
    _fire(pane.canvas, 'button_press_event', top.bbox.x0 + 40,
          top.bbox.y0 + 40, button=3)  # anywhere on the image
    assert len(opened) == 1
    assert tab.logc.get()
    pane.set_colour_pref(scale='linear')
    tab.safe_draw()
    assert not tab.logc.get()  # the checkbox follows the menu choice
    (m,) = colours.mappables(pane.figure)
    from matplotlib.colors import LogNorm
    assert not isinstance(m.norm, LogNorm)
    tab.logc.set(True)
    tab._colour_scale_checkbox()  # the checkbox wins when used afterwards
    (m,) = colours.mappables(pane.figure)
    assert isinstance(m.norm, LogNorm) and 'scale' not in pane.colour_prefs
    # a cmap chosen from the menu survives choosing a time (a redraw)
    pane.set_colour_pref(cmap='cividis')
    tab.time_index = None
    pane.canvas.draw()
    top = tab.axes[0]
    pane.show_colour_menu = lambda *a, **k: None
    _drag(pane, top, (0.5, 0.5), (0.5, 0.5))  # a click: selects a time
    assert tab.time_index is not None
    assert colours.mappables(pane.figure)[0].get_cmap().name == 'cividis'


def test_draft_keeps_colour_settings(zoom_app, tmp_path):
    app = zoom_app
    tab = app.tabs['Scatter / histogram']
    tab.select_dataset('p')
    tab.c_var.set('PkHt_ch2')
    tab.safe_draw()
    tab.pane.set_colour_pref(cmap='turbo_r', scale='log', vmin=30, vmax=8000,
                             label='Saved label')
    app.notebook.select(tab)
    path = str(tmp_path / 'colour.json')
    app.save_draft(path)
    assert drafts.load_draft(path)['colour']['cmap'] == 'turbo_r'
    tab.pane.reset_colour_settings()
    tab.c_var.set('(none)')
    tab.safe_draw()
    app.load_draft(path)
    (m,) = colours.mappables(tab.pane.figure)
    from matplotlib.colors import LogNorm
    assert m.get_cmap().name == 'turbo_r' and isinstance(m.norm, LogNorm)
    assert (m.norm.vmin, m.norm.vmax) == (30, 8000)
    assert m.colorbar.ax.get_ylabel() == 'Saved label'
    assert tab.pane.colour_prefs['scale'] == 'log'
    # drafts saved before colour settings existed still load
    import json as _json
    draft = _json.load(open(path))
    del draft['colour']
    _json.dump(draft, open(path, 'w'))
    app.load_draft(path)
    assert colours.mappables(tab.pane.figure)[0].get_cmap().name == 'viridis'
