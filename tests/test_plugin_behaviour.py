"""Behaviour tests of instrument plugins against a fake controller: no hardware, no visible GUI.

Here the harness of ``pymodaq.utils.plugin_testing`` is applied to the example fake plugins of ``example_mock_plugins.py``. To test your own plugin, copy
a test and replace the plugin class and the fake controller, for instance::

    from pymodaq_plugins_<name>.daq_move_plugins.daq_move_<Name> import DAQ_Move_<Name>
    actuator = make_actuator(DAQ_Move_<Name>)   # then monkeypatch the controller class with your fake before ini_stage
"""
import pytest
import numpy as np
from collections import deque
from types import SimpleNamespace

from pymodaq.utils.plugin_testing import (make_actuator, make_detector, move_abs_and_wait, move_rel_and_wait,
                                          move_home_and_wait, grab_and_wait, assert_units, wait_for_signal,
                                          SignalTimeout)
from pymodaq_data.data import Axis, DataToExport
from pymodaq.utils.data import DataFromPlugins
from pymodaq_plugins_stresing.daq_viewer_plugins.plugins_1D.daq_1Dviewer_FLCC3001 import (
    DAQ_1DViewer_FLCC3001, stresing)
from pymodaq_plugins_stresing.daq_viewer_plugins.plugins_1D.daq_1Dviewer_FLCC3001_std import (
    DAQ_1DViewer_FLCC3001_std)
from pymodaq_plugins_stresing.hardware.stresing import core as stresing_core
from example_mock_plugins import DAQ_Move_Fake, DAQ_1DViewer_Fake, DAQ_MultiAxes_Fake


class _FakePluginSettings(dict):
    def child(self, *names):
        defaults = {'axis_type': 'Pixel', 'calibration_file': '', 'first_frames_dumped': 0, 'nos': 1000}
        return SimpleNamespace(value=lambda: self.get(names[-1], defaults.get(names[-1])))


@pytest.fixture
def actuator(qapp):
    plugin = make_actuator(DAQ_Move_Fake)
    assert plugin.initialized
    yield plugin
    plugin.close()


@pytest.fixture
def detector(qapp):
    plugin = make_detector(DAQ_1DViewer_Fake, npts=20)
    assert plugin.initialized
    yield plugin
    plugin.close()


class TestActuator:
    def test_ini_returns_info_and_flag(self, actuator):
        assert isinstance(actuator.init_info, str)
        assert actuator.initialized is True

    def test_value_has_units(self, actuator):
        pos = actuator.get_actuator_value()
        assert pos.units == 'mm'

    def test_move_abs(self, actuator):
        pos = move_abs_and_wait(actuator, 2.5)
        assert pos.value('mm') == pytest.approx(2.5, abs=0.01)
        assert actuator.controller.calls[-1] == ('move_at', 2.5)

    def test_move_rel(self, actuator):
        move_abs_and_wait(actuator, 1.)
        pos = move_rel_and_wait(actuator, 0.5)
        assert pos.value('mm') == pytest.approx(1.5, abs=0.01)

    def test_move_home(self, actuator):
        move_abs_and_wait(actuator, 3.)
        pos = move_home_and_wait(actuator)
        assert pos.value('mm') == pytest.approx(0., abs=0.01)

    def test_other_units_are_converted(self, actuator):
        from pymodaq.utils.data import DataActuator
        pos = move_abs_and_wait(actuator, DataActuator(data=1., units='cm'))  # 1 cm = 10 mm
        assert pos.value('mm') == pytest.approx(10., abs=0.01)

    def test_close_releases_the_controller(self, actuator):
        controller = actuator.controller
        actuator.close()
        assert controller.is_open is False

    def test_slave_axis_uses_the_given_controller(self, qapp):
        master = make_actuator(DAQ_MultiAxes_Fake)
        slave = make_actuator(DAQ_MultiAxes_Fake, controller=master.controller)
        assert slave.controller is master.controller
        move_abs_and_wait(slave, 1.)
        assert master.controller.calls[-1] == ('move_at', 1.)
        slave.close()
        assert master.controller.is_open  # only the master releases the shared controller
        master.close()
        assert not master.controller.is_open


class TestDetector:
    def test_grab_returns_data_with_units(self, detector):
        dte = grab_and_wait(detector)
        assert len(dte) == 1
        assert dte[0].shape == (20,)
        assert_units(dte, 'V')

    def test_close_releases_the_controller(self, detector):
        controller = detector.controller
        detector.close()
        assert controller.is_open is False


def test_harness_times_out_when_nothing_happens(qapp, actuator):
    with pytest.raises(SignalTimeout):
        wait_for_signal(actuator.move_done_signal, lambda: None, timeout_ms=100)


def test_flcc3001_emits_each_channel_after_async_acquisition_completes():
    emitted = []
    calls = []
    rows = np.zeros((4, 13))
    rows[:, :2] = [[1, 2], [10, 20], [3, 4], [30, 40]]
    rows[:, 10] = [11, 12, 13, 14]
    rows[:, 12] = [21, 22, 23, 24]
    controller = SimpleNamespace(
        init_measurement=lambda: calls.append('init'),
        start_measurement_nonblocking=lambda: calls.append('start'),
        copy_all_data_2d=lambda drvno: rows,
    )
    plugin = SimpleNamespace(
        controller=controller,
        settings=_FakePluginSettings(output='counts', photodiode_lines=2),
        x_axis=Axis(data=np.arange(13), label='Pixel', units='pixel', index=0),
        _acquisition_active=False,
        dte_signal=SimpleNamespace(emit=emitted.append),
        _process_data_to_export=lambda data_to_export: data_to_export,
    )
    plugin._build_data_to_export = lambda frame_buffer: DAQ_1DViewer_FLCC3001._build_data_to_export(
        plugin, frame_buffer)
    plugin._create_photodiode_data = lambda frame_buffer: DAQ_1DViewer_FLCC3001._create_photodiode_data(
        plugin, frame_buffer)
    DAQ_1DViewer_FLCC3001.grab_data(plugin)

    assert calls == ['init', 'start']
    assert emitted == []

    DAQ_1DViewer_FLCC3001._on_measurement_done(plugin)

    channel_data, output_data, photodiode = emitted[0].data
    data = channel_data
    assert len(data.data) == 2
    np.testing.assert_array_equal(data.data[0][:2], [2, 3])
    np.testing.assert_array_equal(data.data[1][:2], [20, 30])
    assert photodiode.dim == 'Data0D'
    assert photodiode.labels == ['Pixel 10', 'Pixel 12']
    np.testing.assert_array_equal(photodiode.data[0], [11.5])
    np.testing.assert_array_equal(photodiode.data[1], [21.5])
    assert len(output_data.data) == 2


@pytest.mark.parametrize(('nos', 'first_frames_dumped'), [(3, 0), (7, 4)])
def test_flcc3001_rejects_acquisition_with_fewer_than_four_usable_lines(nos, first_frames_dumped):
    calls = []
    plugin = SimpleNamespace(
        controller=SimpleNamespace(
            init_measurement=lambda: calls.append('init'),
            start_measurement_nonblocking=lambda: calls.append('start')),
        settings=_FakePluginSettings(nos=nos, first_frames_dumped=first_frames_dumped),
        _acquisition_active=False,
    )

    with pytest.raises(ValueError, match='At least four camera lines'):
        DAQ_1DViewer_FLCC3001.grab_data(plugin)

    assert calls == []
    assert plugin._acquisition_active is False


def test_flcc3001_allows_minimum_four_line_acquisition():
    calls = []
    plugin = SimpleNamespace(
        controller=SimpleNamespace(
            init_measurement=lambda: calls.append('init'),
            start_measurement_nonblocking=lambda: calls.append('start')),
        settings=_FakePluginSettings(nos=4, first_frames_dumped=0),
        _acquisition_active=False,
    )

    DAQ_1DViewer_FLCC3001.grab_data(plugin)

    assert calls == ['init', 'start']
    assert plugin._acquisition_active is True


@pytest.mark.parametrize(('camcnt', 'effective_camcnt'), [(2, 2), (0, 1)])
def test_stresing_copy_uses_initialized_measurement_dimensions(monkeypatch, camcnt, effective_camcnt):
    settings = SimpleNamespace(
        nos=4,
        nob=2,
        camera_settings=[SimpleNamespace(pixel=5, camcnt=camcnt)],
    )
    copied_buffer_sizes = []

    def init_measurement(_settings):
        return 0

    def copy_all_data(_drvno, buffer):
        copied_buffer_sizes.append(len(buffer))
        for index in range(len(buffer)):
            buffer[index] = index
        return 0

    monkeypatch.setattr(stresing_core, 'settings', settings)
    monkeypatch.setattr(stresing_core, 'dll', SimpleNamespace(
        DLLInitMeasurement=init_measurement,
        DLLCopyAllData=copy_all_data,
    ))
    monkeypatch.setattr(stresing_core, '_measurement_dimensions', None, raising=False)

    stresing_core.init_measurement()
    settings.nos = 2
    settings.nob = 1
    settings.camera_settings[0].pixel = 3

    rows = stresing_core.copy_all_data_2d(0)

    assert copied_buffer_sizes == [5 * 4 * 2 * effective_camcnt]
    assert len(rows) == 4 * 2 * effective_camcnt
    assert all(len(row) == 5 for row in rows)


def test_flcc3001_ignores_unpaired_measurements_at_end_of_acquisition():
    emitted = []
    rows = np.zeros((6, 13))
    rows[:, :2] = [[10, 20], [100, 200], [2, 4], [20, 40], [1000, 2000], [3000, 4000]]
    rows[:, 10] = [10, 20, 30, 40, 500, 700]
    rows[:, 12] = [1, 2, 3, 4, 50, 70]
    plugin = SimpleNamespace(
        controller=SimpleNamespace(copy_all_data_2d=lambda drvno: rows),
        settings=_FakePluginSettings(output='delta_A', photodiode_lines=10),
        x_axis=Axis(data=np.arange(13), label='Pixel', units='pixel', index=0),
        _acquisition_active=True,
        dte_signal=SimpleNamespace(emit=emitted.append),
        _process_data_to_export=lambda data_to_export: data_to_export,
    )
    plugin._build_data_to_export = lambda frame_buffer: DAQ_1DViewer_FLCC3001._build_data_to_export(
        plugin, frame_buffer)
    plugin._create_photodiode_data = lambda frame_buffer: DAQ_1DViewer_FLCC3001._create_photodiode_data(
        plugin, frame_buffer)
    DAQ_1DViewer_FLCC3001._on_measurement_done(plugin)

    channel_data, delta_data, photodiode = emitted[0].data
    np.testing.assert_array_equal(channel_data.data[0][:2], [6, 12])
    np.testing.assert_array_equal(channel_data.data[1][:2], [60, 120])
    np.testing.assert_allclose(delta_data.data[0][:2], -np.log10([5, 5]))
    np.testing.assert_allclose(photodiode.data[0], [1300. / 6])
    np.testing.assert_allclose(photodiode.data[1], [130. / 6])


def test_flcc3001_ignores_configured_initial_lines_in_all_outputs():
    emitted = []
    rows = np.zeros((8, 13))
    rows[:, :2] = [[1, 2], [10, 20], [3, 4], [30, 40],
                   [5, 6], [50, 60], [7, 8], [70, 80]]
    rows[:, 10] = [10, 20, 30, 40, 50, 60, 70, 80]
    rows[:, 12] = [1, 2, 3, 4, 5, 6, 7, 8]
    plugin = SimpleNamespace(
        controller=SimpleNamespace(copy_all_data_2d=lambda drvno: rows),
        settings=_FakePluginSettings(output='delta_A', photodiode_lines=2,
                                     first_frames_dumped=4),
        x_axis=Axis(data=np.arange(13), label='Pixel', units='pixel', index=0),
        _acquisition_active=True,
        dte_signal=SimpleNamespace(emit=emitted.append),
        _process_data_to_export=lambda data_to_export: data_to_export,
    )
    plugin._build_data_to_export = lambda frame_buffer: DAQ_1DViewer_FLCC3001._build_data_to_export(
        plugin, frame_buffer)
    plugin._create_photodiode_data = lambda frame_buffer: DAQ_1DViewer_FLCC3001._create_photodiode_data(
        plugin, frame_buffer)

    DAQ_1DViewer_FLCC3001._on_measurement_done(plugin)

    channel_data, delta_data, photodiode = emitted[0].data
    np.testing.assert_array_equal(channel_data.data[0][:2], [6, 7])
    np.testing.assert_array_equal(channel_data.data[1][:2], [60, 70])
    np.testing.assert_allclose(delta_data.data[0][:2], -np.log10([5 / 7, 6 / 8]))
    np.testing.assert_array_equal(photodiode.data[0], [55])
    np.testing.assert_array_equal(photodiode.data[1], [5.5])


def test_flcc3001_registers_and_retains_done_hook(monkeypatch):
    callbacks = []
    hook_reference = object()
    monkeypatch.setattr(stresing, 'init_driver', lambda: 1)
    monkeypatch.setattr(stresing, 'set_measure_done_hook',
                        lambda callback: callbacks.append(callback) or hook_reference)
    monkeypatch.setattr(stresing, 'settings', SimpleNamespace(
        camera_settings=[SimpleNamespace(pixel=13)]))
    callback = lambda: None
    plugin = SimpleNamespace(
        is_master=True,
        controller=None,
        settings=_FakePluginSettings(output='counts', photodiode_lines=10),
        _measurement_done_hook=None,
        measurement_done_signal=SimpleNamespace(emit=callback),
        dte_signal_temp=SimpleNamespace(emit=lambda data: None),
    )
    plugin._create_preview_data = lambda n_pixels: DAQ_1DViewer_FLCC3001._create_preview_data(
        plugin, n_pixels)
    plugin._create_x_axis = lambda n_pixels: DAQ_1DViewer_FLCC3001._create_x_axis(plugin, n_pixels)
    _, initialized = DAQ_1DViewer_FLCC3001.ini_detector(plugin)

    assert initialized is True
    assert callbacks == [callback]
    assert plugin._measurement_done_hook is hook_reference


@pytest.mark.parametrize(('output', 'output_labels'), [
    ('counts', ['Pump off', 'Pump on']),
    ('delta_A', ['delta A']),
])
def test_flcc3001_initialization_preview_matches_selected_output(monkeypatch, output, output_labels):
    previews = []
    monkeypatch.setattr(stresing, 'init_driver', lambda: 1)
    monkeypatch.setattr(stresing, 'set_measure_done_hook', lambda callback: callback)
    monkeypatch.setattr(stresing, 'settings', SimpleNamespace(
        camera_settings=[SimpleNamespace(pixel=13)]))
    plugin = SimpleNamespace(
        is_master=True,
        controller=None,
        settings=_FakePluginSettings(output=output, photodiode_lines=10),
        _measurement_done_hook=None,
        measurement_done_signal=SimpleNamespace(emit=lambda: None),
        dte_signal_temp=SimpleNamespace(emit=previews.append),
    )
    plugin._create_preview_data = lambda n_pixels: DAQ_1DViewer_FLCC3001._create_preview_data(
        plugin, n_pixels)
    plugin._create_x_axis = lambda n_pixels: DAQ_1DViewer_FLCC3001._create_x_axis(plugin, n_pixels)
    _, initialized = DAQ_1DViewer_FLCC3001.ini_detector(plugin)

    assert initialized is True
    preview_data = previews[0].data
    assert len(preview_data) == 3
    assert preview_data[0].name == 'Camera channels'
    assert preview_data[0].labels == ['Channel A (signal)', 'Channel B (ref)']
    assert preview_data[1].name == 'Calculated output'
    assert preview_data[1].labels == output_labels
    assert len(preview_data[1].data) == len(output_labels)
    assert preview_data[2].dim == 'Data0D'
    assert preview_data[2].name == 'Photodiodes'
    assert preview_data[2].labels == ['Pixel 10', 'Pixel 12']
    assert len(preview_data[2].data) == 2


def test_flcc3001_pixel_axis_is_unchanged():
    plugin = SimpleNamespace(settings=_FakePluginSettings())

    axis = DAQ_1DViewer_FLCC3001._create_x_axis(plugin, 5)

    assert axis.label == 'Pixel'
    assert axis.units == 'pixel'
    np.testing.assert_array_equal(axis.data, np.arange(5))


def test_flcc3001_wavelength_axis_interpolates_calibration_file(tmp_path):
    calibration_file = tmp_path / 'calibration.csv'
    calibration_file.write_text(
        'pixel,wavelength (nm)\n0,400\n2,500\n4,600\n', encoding='utf-8')
    plugin = SimpleNamespace(settings=_FakePluginSettings(
        axis_type='Wavelength', calibration_file=str(calibration_file)))

    axis = DAQ_1DViewer_FLCC3001._create_x_axis(plugin, 5)

    assert axis.label == 'Wavelength'
    assert axis.units == 'nm'
    np.testing.assert_allclose(axis.data, [400, 450, 500, 550, 600])


def test_flcc3001_wavelength_axis_reads_one_value_per_pixel(tmp_path):
    calibration_file = tmp_path / 'wavelengths.txt'
    calibration_file.write_text('400\n425\n450\n475\n500\n', encoding='utf-8')
    plugin = SimpleNamespace(settings=_FakePluginSettings(
        axis_type='Wavelength', calibration_file=str(calibration_file)))

    axis = DAQ_1DViewer_FLCC3001._create_x_axis(plugin, 5)

    assert axis.units == 'nm'
    np.testing.assert_array_equal(axis.data, [400, 425, 450, 475, 500])


@pytest.mark.parametrize(('contents', 'message'), [
    ('pixel,wavelength\n1,400\n4,600\n', 'cover all pixels'),
    ('pixel,wavelength\n0,400\n3,500\n2,600\n', 'strictly increasing'),
])
def test_flcc3001_rejects_invalid_wavelength_calibration(tmp_path, contents, message):
    calibration_file = tmp_path / 'calibration.csv'
    calibration_file.write_text(contents, encoding='utf-8')
    plugin = SimpleNamespace(settings=_FakePluginSettings(
        axis_type='Wavelength', calibration_file=str(calibration_file)))

    with pytest.raises(ValueError, match=message):
        DAQ_1DViewer_FLCC3001._create_x_axis(plugin, 5)


def test_flcc3001_calibration_setting_refreshes_axis_and_preview(tmp_path, monkeypatch):
    calibration_file = tmp_path / 'calibration.csv'
    calibration_file.write_text('0,400\n4,600\n', encoding='utf-8')
    previews = []
    settings = _FakePluginSettings(output='counts', axis_type='Wavelength',
                                   calibration_file=str(calibration_file))
    plugin = SimpleNamespace(
        settings=settings,
        x_axis=Axis(data=np.arange(5), label='Pixel', units='pixel', index=0),
        dte_signal_temp=SimpleNamespace(emit=previews.append),
    )
    plugin._create_x_axis = lambda n_pixels: DAQ_1DViewer_FLCC3001._create_x_axis(plugin, n_pixels)
    plugin._create_preview_data = lambda n_pixels: DAQ_1DViewer_FLCC3001._create_preview_data(
        plugin, n_pixels)
    monkeypatch.setattr(stresing, 'settings', SimpleNamespace(
        camera_settings=[SimpleNamespace(pixel=5)]))

    DAQ_1DViewer_FLCC3001.commit_settings(
        plugin, SimpleNamespace(name=lambda: 'axis_type', value=lambda: 'Wavelength'))

    np.testing.assert_allclose(plugin.x_axis.data, [400, 450, 500, 550, 600])
    assert previews[0].data[0].axes[0].label == 'Wavelength'
    assert previews[0].data[0].axes[0].units == 'nm'
    np.testing.assert_allclose(previews[0].data[0].axes[0].data, plugin.x_axis.data)


def test_flcc3001_std_adds_sliding_deviation_for_every_curve():
    axis = Axis(data=np.arange(2), label='Pixel', units='pixel', index=0)
    setting_values = {'std_toggle': True, 'std_scans': 2}
    settings = SimpleNamespace(
        child=lambda *names: SimpleNamespace(value=lambda: setting_values[names[-1]]))
    plugin = SimpleNamespace(
        settings=settings,
        _scan_buffer=deque(),
        _make_std_data=DAQ_1DViewer_FLCC3001_std._make_std_data,
    )

    def make_data(channel_a, channel_b, delta_a, pixel_10, pixel_12):
        channels = DataFromPlugins(name='Camera channels',
                                   data=[np.asarray(channel_a), np.asarray(channel_b)], dim='Data1D',
                                   labels=['Channel A (signal)', 'Channel B (ref)'], axes=[axis])
        output = DataFromPlugins(name='Calculated output', data=[np.asarray(delta_a)], dim='Data1D',
                                 labels=['delta A'], axes=[axis])
        photodiode = DataFromPlugins(name='Photodiodes',
                                     data=[np.array([pixel_10]), np.array([pixel_12])],
                                     dim='Data0D', labels=['Pixel 10', 'Pixel 12'])
        return DataToExport('stresing', data=[channels, output, photodiode])

    DAQ_1DViewer_FLCC3001_std._add_rolling_std(
        plugin, make_data([1, 2], [10, 20], [2, 4], 100, 200))
    DAQ_1DViewer_FLCC3001_std._add_rolling_std(
        plugin, make_data([3, 4], [12, 22], [6, 8], 200, 400))
    result = DAQ_1DViewer_FLCC3001_std._add_rolling_std(
        plugin, make_data([7, 8], [16, 26], [12, 16], 300, 600))

    assert len(result.data) == 6
    assert result.data[3].name == 'Camera channels std 1'
    assert result.data[4].name == 'Calculated output std 2'
    assert result.data[3].labels == ['std Channel A (signal)', 'std Channel B (ref)']
    assert result.data[4].labels == ['std delta A']
    assert result.data[5].dim == 'Data0D'
    assert result.data[5].labels == ['std Pixel 10', 'std Pixel 12']
    np.testing.assert_allclose(result.data[3].data[0], [2, 2])
    np.testing.assert_allclose(result.data[3].data[1], [2, 2])
    np.testing.assert_allclose(result.data[4].data[0], [3, 4])
    np.testing.assert_allclose(result.data[5].data[0], [50])
    np.testing.assert_allclose(result.data[5].data[1], [100])


def test_flcc3001_std_does_not_restack_the_rolling_window(monkeypatch):
    axis = Axis(data=np.arange(2), label='Pixel', units='pixel', index=0)
    settings = SimpleNamespace(
        child=lambda *names: SimpleNamespace(value=lambda: {'std_toggle': True, 'std_scans': 2}[names[-1]]))
    plugin = SimpleNamespace(
        settings=settings,
        _scan_buffer=deque(),
        _make_std_data=DAQ_1DViewer_FLCC3001_std._make_std_data,
    )

    def forbid_stack(*args, **kwargs):
        pytest.fail('Rolling std should not stack the full acquisition window')

    monkeypatch.setattr(np, 'stack', forbid_stack)

    def make_data(curves):
        data = DataFromPlugins(name='Camera channels', data=curves, dim='Data1D',
                               labels=['A', 'B'], axes=[axis])
        return DataToExport('stresing', data=[data])

    DAQ_1DViewer_FLCC3001_std._add_rolling_std(
        plugin, make_data([np.array([1., 3.]), np.array([2., 6.])]))
    result = DAQ_1DViewer_FLCC3001_std._add_rolling_std(
        plugin, make_data([np.array([3., 7.]), np.array([6., 14.])]))

    np.testing.assert_allclose(result.data[1].data[0], [1., 2.])
    np.testing.assert_allclose(result.data[1].data[1], [2., 4.])


def test_flcc3001_std_completion_handler_is_inherited_from_parent():
    assert '_on_measurement_done' not in DAQ_1DViewer_FLCC3001_std.__dict__


@pytest.mark.parametrize(('viewer_class', 'expected_data_count'), [
    (DAQ_1DViewer_FLCC3001, 3),
    (DAQ_1DViewer_FLCC3001_std, 6),
])
def test_flcc3001_async_hook_delivers_data_through_qt_signal(
        qapp, monkeypatch, viewer_class, expected_data_count):
    callbacks = []
    copy_calls = []
    rows = np.zeros((4, 13))
    rows[:, :2] = [[1, 2], [10, 20], [3, 4], [30, 40]]
    rows[:, 10] = [11, 12, 13, 14]
    rows[:, 12] = [21, 22, 23, 24]
    monkeypatch.setattr(stresing, 'init_driver', lambda: 1)
    monkeypatch.setattr(stresing, 'set_measure_done_hook',
                        lambda callback: callbacks.append(callback) or callback)
    monkeypatch.setattr(stresing, 'settings', SimpleNamespace(
        camera_settings=[SimpleNamespace(pixel=13)]))
    monkeypatch.setattr(stresing, 'init_measurement', lambda: None)
    monkeypatch.setattr(stresing, 'start_measurement_nonblocking', lambda: callbacks[0]())
    monkeypatch.setattr(stresing, 'copy_all_data_2d',
                        lambda drvno: copy_calls.append(drvno) or rows)
    monkeypatch.setattr(stresing, 'exit_driver', lambda: None)

    plugin = make_detector(viewer_class)
    try:
        dte = grab_and_wait(plugin)
    finally:
        plugin.close()

    assert len(dte) == expected_data_count
    assert copy_calls == [0]
    assert dte[0].name == 'Camera channels'
    assert dte[1].name == 'Calculated output'
    np.testing.assert_array_equal(dte[0].data[0][:2], [2, 3])
    np.testing.assert_array_equal(dte[0].data[1][:2], [20, 30])
    assert dte[2].dim == 'Data0D'
    np.testing.assert_array_equal(dte[2].data[0], [12.5])
    np.testing.assert_array_equal(dte[2].data[1], [22.5])
    if viewer_class is DAQ_1DViewer_FLCC3001_std:
        assert [data.name for data in dte.data[3:]] == [
            'Camera channels std 1', 'Calculated output std 2', 'Photodiodes std 3']


def test_flcc3001_stop_ignores_late_completion():
    calls = []
    plugin = SimpleNamespace(
        _acquisition_active=True,
        controller=SimpleNamespace(
            abort_measurement=lambda: calls.append('abort'),
            copy_all_data_2d=lambda drvno: pytest.fail('A stopped acquisition must not copy data'),
        ),
        emit_status=lambda command: None,
    )

    DAQ_1DViewer_FLCC3001.stop(plugin)
    DAQ_1DViewer_FLCC3001._on_measurement_done(plugin)

    assert calls == ['abort']
    assert plugin._acquisition_active is False
