import os
os.environ["QT_API"] = "pyside6" #for pycharm compatibility

from collections import deque

import numpy as np

from pymodaq.control_modules.viewer_utility_classes import main
from pymodaq.utils.data import DataFromPlugins
from pymodaq_data.data import DataToExport

from pymodaq_plugins_stresing.daq_viewer_plugins.plugins_1D.daq_1Dviewer_FLCC3001 import (
    DAQ_1DViewer_FLCC3001)


class DAQ_1DViewer_FLCC3001_std(DAQ_1DViewer_FLCC3001):
    """FLCC3001 viewer that adds the rolling standard deviation of each curve."""

    params = DAQ_1DViewer_FLCC3001.params + [{'title': 'Standard deviation:', 'name': 'std', 'type': 'group', 'children': [
        {'title': 'Toggle std:', 'name': 'std_toggle', 'type': 'bool', 'value': True, 'default': True},
        {'title': 'Scans for rolling std:', 'name': 'std_scans', 'type': 'int', 'value': 10, 'min': 1, 'max': 500},
    ]}]

    def ini_attributes(self):
        super().ini_attributes()
        self._scan_buffer = deque()

    def commit_settings(self, param):
        super().commit_settings(param)
        if param.name() in ('std_toggle', 'std_scans', 'output', 'nos', 'nob', 'first_frames_dumped'):
            self._scan_buffer.clear()
        if param.name() in ('std_toggle', 'output') and self.x_axis is not None:
            self.dte_signal_temp.emit(self._create_preview_data(self.x_axis.size))

    def _create_preview_data(self, n_pixels):
        dte = super()._create_preview_data(n_pixels)
        if not self.settings.child('std', 'std_toggle').value():
            return dte

        std_data = [self._make_std_data(
            plugin_data, [np.zeros_like(data) for data in plugin_data.data], index)
            for index, plugin_data in enumerate(dte.data)]
        return DataToExport('stresing', data=dte.data + std_data)

    @staticmethod
    def _make_std_data(plugin_data, curves, index):
        return DataFromPlugins(
            name=f'{plugin_data.name} std {index + 1}',
            data=list(curves),
            dim=plugin_data.dim,
            labels=[f'std {label}' for label in plugin_data.labels],
            axes=plugin_data.axes,
        )

    def _add_rolling_std(self, dte):
        if not self.settings.child('std', 'std_toggle').value() or not dte.data:
            return dte

        scan_data = np.concatenate([np.asarray(curve).reshape(-1)
                                    for plugin_data in dte.data for curve in plugin_data.data])
        window_size = max(1, int(self.settings.child('std', 'std_scans').value()))
        if (self._scan_buffer.maxlen != window_size
                or (self._scan_buffer and self._scan_buffer[-1].shape != scan_data.shape)):
            self._scan_buffer = deque(maxlen=window_size)
            self._scan_mean = np.zeros_like(scan_data, dtype=float)
            self._scan_m2 = np.zeros_like(scan_data, dtype=float)
        elif not self._scan_buffer:
            self._scan_mean = np.zeros_like(scan_data, dtype=float)
            self._scan_m2 = np.zeros_like(scan_data, dtype=float)

        if len(self._scan_buffer) == window_size:
            oldest_scan = self._scan_buffer.popleft()
            current_count = len(self._scan_buffer) + 1
            remaining_count = current_count - 1
            if remaining_count:
                previous_mean = self._scan_mean.copy()
                self._scan_mean = (current_count * previous_mean - oldest_scan) / remaining_count
                self._scan_m2 -= (oldest_scan - previous_mean) * (oldest_scan - self._scan_mean)
            else:
                self._scan_mean.fill(0)
                self._scan_m2.fill(0)

        count = len(self._scan_buffer) + 1
        delta = scan_data - self._scan_mean
        self._scan_mean += delta / count
        self._scan_m2 += delta * (scan_data - self._scan_mean)
        self._scan_buffer.append(scan_data)
        standard_deviation = np.sqrt(np.maximum(self._scan_m2 / count, 0))

        std_data = []
        first_value = 0
        for index, plugin_data in enumerate(dte.data):
            curves = []
            for curve in plugin_data.data:
                curve_array = np.asarray(curve)
                value_count = curve_array.size
                curves.append(standard_deviation[first_value:first_value + value_count].reshape(curve_array.shape))
                first_value += value_count
            std_data.append(self._make_std_data(
                plugin_data, curves, index))

        return DataToExport('stresing', data=dte.data + std_data)

    def _process_data_to_export(self, data_to_export):
        return self._add_rolling_std(data_to_export)


if __name__ == '__main__':
    main(__file__)