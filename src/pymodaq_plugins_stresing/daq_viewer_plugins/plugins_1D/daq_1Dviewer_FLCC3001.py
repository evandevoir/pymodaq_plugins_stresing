import os
os.environ["QT_API"] = "pyside6" #for pycharm compatibility

import numpy as np
from pathlib import Path
from qtpy.QtCore import Qt, Signal

from pymodaq_utils.utils import ThreadCommand
from pymodaq_data.data import DataToExport, Axis
from pymodaq_gui.parameter import Parameter

from pymodaq.control_modules.viewer_utility_classes import DAQ_Viewer_base, comon_parameters, main
from pymodaq.utils.data import DataFromPlugins


#  Here we suppose that the wrapper is in the hardware/stresing directory.
from pymodaq_plugins_stresing.hardware import stresing

#Read the config.ini file given by Stresing. We assume it is in located in the hardware folder
config_path = Path(stresing.__file__).parent.parent / "config.ini"
config = stresing.load_config_file(str(config_path))
drvno = 0 #do not change that except if you have different PCIE board

class DAQ_1DViewer_FLCC3001(DAQ_Viewer_base):
    """ Instrument plugin class for a 1D viewer.
    
    This object inherits all functionalities to communicate with PyMoDAQ’s DAQ_Viewer module through inheritance via
    DAQ_Viewer_base. It makes a bridge between the DAQ_Viewer module and the Python wrapper of a particular instrument.

    Hardware compatibility and testing
    -----------------------------------
    Intended for the Stresing FLCC3001 camera with two different cameras (channels A and B) two connected photodiodes. Compatibility with other Stresing camera models has not been verified.
    Tested on harware with PyMoDAQ 5.3.16 on Microsoft Windows 11 Famille (build 26300).

    Installation
    ------------
    Install the manufacturer-provided Stresing camera/PCIe-board driver and configure the board in
    ``hardware/config.ini``. The package includes the Windows ``ESLSCDLL.dll`` library and its companion DLLs under
    ``hardware/stresing``. Stresing documents ESLSCDLL for Windows 10/11 (64-bit) and Linux; on Linux, the vendor
    ``libESLSCDLL.so`` and the corresponding driver must be installed separately.

    Attributes:
    -----------
    controller: object
        The particular object that allow the communication with the hardware, in general a python wrapper around the
         hardware library.
         
    # TODO add your particular attributes here if any

    """

    measurement_done_signal = Signal()

    params = comon_parameters+[
        {'title': 'Acquisition Settings:', 'name': 'acq_settings', 'type': 'group', 'children': [

                {'title': 'Number of samples:', 'name': 'nos', 'type': 'int', 'value': 1000, 'default': 1000, 'min': 4, 'max':4294967295,'tip':'At least four camera lines are required; there are (nos-frames dumped)/2 frames for each pump state and each channel'},
                {'title': 'Number of blocks:', 'name': 'nob', 'type': 'int', 'value': 1, 'default': 1, 'min': 1, 'max':4294967295},
                {'title': 'First frames dumped:','name': 'first_frames_dumped','type': 'int','value': 0,'default': 0,'min': 0,'max': stresing.settings.nos, 'tip':'The first frames are overexposed due to detector specificities (see section x.x.x in the documentation)'}
        ]},
        {
            'title': 'Plotted data:',
            'name': 'data_plot',
            'type': 'group',
            'children': [
                {'title': 'Output:', 'name': 'output', 'type': 'list', 'value': 'counts','limits': ['counts', 'delta_A'],
                'tip': 'delta_A = -log10(on/off)'},
        ]},
        {'title': 'Calibration:', 'name': 'calibration', 'type': 'group', 'children': [
            {'title': 'X axis:', 'name': 'axis_type', 'type': 'list', 'value': 'Pixel',
             'limits': ['Pixel', 'Wavelength']},
            {'title': 'Pixel/wavelength file:', 'name': 'calibration_file', 'type': 'browsepath',
             'value': '', 'filetype': True, 'filter': 'Calibration files (*.csv *.txt);;All files (*)',
             'tip': 'One wavelength in nm per pixel, or two columns: zero-based pixel and wavelength in nm.'},
        ]},
        {'title': 'Photodiodes:', 'name': 'photodiodes', 'type': 'group', 'children': [
            {'title': 'Lines to average:', 'name': 'photodiode_lines', 'type': 'int',
             'value': 10, 'default': 10, 'min': 1, 'max': 4294967295},
        ]}
        ]

    def ini_attributes(self):

        self.controller: stresing = None
        self.x_axis = None
        self._acquisition_active = False
        self._measurement_done_hook = None
        self.measurement_done_signal.connect(self._on_measurement_done, Qt.QueuedConnection)
        super().ini_attributes()

    def ini_detector(self, controller=None):
        """Detector communication initialization

        Parameters
        ----------
        controller: (object)
            custom object of a PyMoDAQ plugin (Slave case). None if only one actuator/detector by controller
            (Master case)

        Returns
        -------
        info: str
        initialized: bool
            False if initialization failed otherwise True
        """

        if self.is_master:
            n_boards = stresing.init_driver()  #initiate the driver
            self.controller = stresing
            initialized = n_boards > 0 #True if at least one board is detected
            if initialized:
                self._measurement_done_hook = self.controller.set_measure_done_hook(
                    self.measurement_done_signal.emit)
        else:
            self.controller = controller
            initialized = True


        n_pixels = int(stresing.settings.camera_settings[drvno].pixel) #read in the file the pixel channel
        self.x_axis = self._create_x_axis(n_pixels)

        self.dte_signal_temp.emit(self._create_preview_data(n_pixels))

        info = "Intialization of the cameras."
        return info, initialized

    def _create_x_axis(self, n_pixels):
        calibration = self.settings.child('calibration', 'axis_type').value()
        if calibration == 'Pixel':
            return Axis(data=np.arange(n_pixels), label='Pixel', units='pixel', index=0)
        if calibration != 'Wavelength':
            raise ValueError(f'Unsupported x-axis calibration: {calibration}')

        calibration_file = self.settings.child('calibration', 'calibration_file').value()
        if not calibration_file:
            raise ValueError('Select a pixel/wavelength calibration file.')

        calibration_path = Path(calibration_file)
        if not calibration_path.is_file():
            raise ValueError(f'Calibration file does not exist: {calibration_path}')

        calibration_points = []
        with calibration_path.open(encoding='utf-8-sig') as file:
            for line_number, line in enumerate(file, start=1):
                line = line.split('#', 1)[0].strip()
                if not line:
                    continue
                values = line.replace(',', ' ').split()
                try:
                    numeric_values = [float(value) for value in values]
                except ValueError as exc:
                    if not calibration_points:
                        continue  # Allow one non-numeric header row.
                    raise ValueError(
                        f'Calibration file line {line_number} contains a non-numeric value.') from exc
                if len(numeric_values) not in (1, 2):
                    raise ValueError(
                        f'Calibration file line {line_number} must contain wavelength values or pixel/wavelength pairs.')
                if calibration_points and len(numeric_values) != len(calibration_points[0]):
                    raise ValueError('Calibration file rows must have a consistent number of columns.')
                calibration_points.append(numeric_values)

        if not calibration_points:
            raise ValueError('Calibration file contains no numeric data.')

        calibration_points = np.asarray(calibration_points, dtype=float)
        if not np.all(np.isfinite(calibration_points)):
            raise ValueError('Calibration pixel and wavelength values must be finite.')
        if calibration_points.shape[1] == 1:
            if len(calibration_points) != n_pixels:
                raise ValueError(f'One-column calibration files must contain exactly {n_pixels} wavelengths.')
            wavelength_axis = calibration_points[:, 0]
        else:
            if len(calibration_points) < 2:
                raise ValueError('Calibration file must contain at least two pixel/wavelength rows.')
            pixels, wavelengths = calibration_points.T
            if np.any(np.diff(pixels) <= 0):
                raise ValueError('Calibration pixel positions must be strictly increasing.')
            if pixels[0] > 0 or pixels[-1] < n_pixels - 1:
                raise ValueError(f'Calibration file must cover all pixels from 0 to {n_pixels - 1}.')
            wavelength_axis = np.interp(np.arange(n_pixels), pixels, wavelengths)

        return Axis(data=wavelength_axis, label='Wavelength', units='nm', index=0)

    def _create_preview_data(self, n_pixels):
        data_channels = DataFromPlugins(name='Camera channels',
                                        data=[np.zeros(n_pixels), np.zeros(n_pixels)],
                                        dim='Data1D',
                                        labels=['Channel A (signal)', 'Channel B (ref)'],
                                        axes=[self.x_axis])
        if self.settings.child('data_plot', 'output').value() == 'delta_A':
            data_output = DataFromPlugins(name='Calculated output', data=[np.zeros(n_pixels)],
                                          dim='Data1D', labels=['delta A'], axes=[self.x_axis])
        else:
            data_output = DataFromPlugins(name='Calculated output',
                                          data=[np.zeros(n_pixels), np.zeros(n_pixels)],
                                          dim='Data1D', labels=['Pump off', 'Pump on'], axes=[self.x_axis])
        photodiode = DataFromPlugins(name='Photodiodes', data=[np.array([0.]), np.array([0.])],
                                     dim='Data0D', labels=['Pixel 10', 'Pixel 12'])
        return DataToExport(name='stresing', data=[data_channels, data_output, photodiode])

    def close(self):
        """Terminate the communication protocol"""
        # only the master owns the controller (a slave must not close the shared one) and ini_stage/ini_detector may
        # have failed before creating it, so close can be called while self.controller is still None
        if self.is_master and self.controller is not None:
            self._acquisition_active = False
            if self._measurement_done_hook is not None:
                self._measurement_done_hook = self.controller.set_measure_done_hook(lambda: None)
            self.controller.exit_driver()

    def grab_data(self, Naverage=1, **kwargs):
        """Start a grab from the detector
        """
        if self._acquisition_active:
            raise RuntimeError('An acquisition is already in progress')

        nos = int(self.settings.child('acq_settings', 'nos').value())
        first_frames_dumped = int(self.settings.child('acq_settings', 'first_frames_dumped').value())
        if nos < 4 or first_frames_dumped < 0 or nos - first_frames_dumped < 4:
            raise ValueError('At least four camera lines must remain after discarding the initial lines.')

        self.controller.init_measurement()
        self._acquisition_active = True
        try:
            self.controller.start_measurement_nonblocking()
        except Exception:
            self._acquisition_active = False
            raise

    def _build_data_to_export(self, frame_buffer_2d):
        frame_buffer_2d = np.asarray(frame_buffer_2d)
        if frame_buffer_2d.ndim != 2:
            raise ValueError('The camera data must be a 2D array of lines and pixels.')

        first_frames_dumped = int(self.settings.child('acq_settings', 'first_frames_dumped').value())
        if first_frames_dumped < 0 or first_frames_dumped >= len(frame_buffer_2d):
            raise ValueError('first_frames_dumped must be between zero and the number of acquired lines minus one.')
        frame_buffer_2d = frame_buffer_2d[first_frames_dumped:]
        complete_frame_count = (len(frame_buffer_2d) // 4) * 4
        if complete_frame_count == 0:
            raise ValueError('At least four camera lines must remain after discarding the initial lines.')
        complete_frames = frame_buffer_2d[:complete_frame_count]
        """TODO Add the reference correction (or the B matrix correction)"""
        if self.settings.child('data_plot', 'output').value() == 'delta_A':
            off_sig, on_sig = np.maximum(complete_frames[2::4], 1.0), np.maximum(complete_frames[::4], 1.0)
            arrays, labels = [np.mean(-np.log10(on_sig / off_sig),axis=0)], ['delta A']
        else:
            arrays = [np.maximum(np.mean(complete_frames[2::4],axis=0), 1.0),
                      np.maximum(np.mean(complete_frames[::4],axis=0), 1.0)]
            labels = ['Counts'] if len(arrays) == 1 else ['Pump off', 'Pump on']
        data_dA = DataToExport('stresing', data=[DataFromPlugins(
            name='Calculated output', data=arrays, dim='Data1D', labels=labels, axes=[self.x_axis])])

        avgA, avgB = (np.maximum(np.mean(complete_frames[::2],axis=0), 1.0),
                      np.maximum(np.mean(complete_frames[1::2],axis=0), 1.0))
        data_channel = DataToExport('stresing',
                                    data=[DataFromPlugins(name='Camera channels', data=[avgA, avgB],
                                                          dim='Data1D',
                                                          labels=['Channel A (signal)', 'Channel B (ref)'],
                                                          axes=[self.x_axis])])
        photodiode = self._create_photodiode_data(frame_buffer_2d)
        return DataToExport(name='stresing', data=data_channel.data + data_dA.data + [photodiode])

    def _create_photodiode_data(self, frame_buffer_2d):
        if frame_buffer_2d.ndim != 2 or frame_buffer_2d.shape[1] <= 12:
            raise ValueError('The camera data must contain 2D rows with pixels 10 and 12.')
        if frame_buffer_2d.shape[0] == 0:
            raise ValueError('The camera data contains no lines to average.')

        lines_to_average = max(1, int(self.settings.child('photodiodes', 'photodiode_lines').value()))
        values = [np.mean(frame_buffer_2d[:lines_to_average, pixel]) for pixel in (10, 12)]
        return DataFromPlugins(name='Photodiodes', data=[np.array([value]) for value in values],
                               dim='Data0D', labels=['Pixel 10', 'Pixel 12'])

    def _on_measurement_done(self):
        """Copy and emit data after the wrapper reports that acquisition is complete."""
        if not self._acquisition_active:
            return

        self._acquisition_active = False
        frame_buffer_2d = self.controller.copy_all_data_2d(drvno=drvno)
        data_to_export = self._build_data_to_export(frame_buffer_2d)
        self.dte_signal.emit(self._process_data_to_export(data_to_export))

    def _process_data_to_export(self, data_to_export):
        return data_to_export

    def stop(self):
        """Stop the current grab hardware wise if necessary"""
        self._acquisition_active = False
        if self.controller is not None:
            self.controller.abort_measurement()
        self.emit_status(ThreadCommand('Update_Status', ['Acquisition manually aborted']))
        ##############################
        return ''

    def commit_settings(self, param: Parameter):
        """Apply the consequences of a change of value in the detector settings

        Parameters
        ----------
        param: Parameter
            A given parameter (with   in detector_settings) whose value has been changed by the user
        """

        if param.name() == 'axis_type' or param.name() == 'calibration_file':
            n_pixels = int(stresing.settings.camera_settings[drvno].pixel)
            self.x_axis = self._create_x_axis(n_pixels)
            self.dte_signal_temp.emit(self._create_preview_data(n_pixels))

        elif param.name() == "nos":
            stresing.settings.nos = param.value()

        elif param.name() == "nob":
            stresing.settings.nob = param.value()

if __name__ == '__main__':
    main(__file__)
