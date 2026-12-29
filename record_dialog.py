"""The recording window: both GoPros' state, a button that starts them together and one that stops them, over USB
(gopro_control.py). The cameras are not touched, so they don't move. Opened from the Lab App, and on its own as the
GoPro Recorder (gopro_app.py) - so nothing of the analysis is loaded here."""
import time

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt, Signal

import gopro_control as gc

POLL_MS = 1000
KEEP_AWAKE_S = 3.0


class _Command(QtCore.QThread):
    """Runs one start / stop in the background; failed: why it did not work."""
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.fn()
        except Exception as e:  # noqa: BLE001 - shown to the user
            self.failed.emit(str(e))


class _Watch(QtCore.QThread):
    """Asks both cameras for their state every second."""
    seen = Signal(list)

    def __init__(self, cams):
        super().__init__()
        self.cams, self.go = cams, True

    def run(self):
        last = 0.0
        while self.go:
            if len(self.cams) < 2:                       # no lab setup: whichever GoPros are connected
                self.cams[:] = gc.find_cameras()
            self.seen.emit(gc.states(self.cams) if self.cams else [])
            if self.cams and time.time() - last >= KEEP_AWAKE_S:
                gc.keep_awake(self.cams)
                last = time.time()
            for _ in range(POLL_MS // 100):
                if self.go:
                    self.msleep(100)


class RecordDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, cams=None):
        super().__init__(parent)
        self.setWindowTitle('Record with both cameras')
        self.setMinimumWidth(560)
        self.setWindowModality(Qt.NonModal)
        v = QtWidgets.QVBoxLayout(self)
        self.l_cams = []
        for _ in 'ab':
            x = QtWidgets.QLabel()
            x.setTextFormat(Qt.RichText)
            x.setWordWrap(True)
            v.addWidget(x)
            self.l_cams.append(x)
        self.l_time = QtWidgets.QLabel('')
        self.l_time.setAlignment(Qt.AlignCenter)
        self.l_time.setStyleSheet('font-size:34px; font-weight:bold; padding:10px;')
        v.addWidget(self.l_time)
        row = QtWidgets.QHBoxLayout()
        self.b_start, self.b_stop = QtWidgets.QPushButton(), QtWidgets.QPushButton()
        for b, stopping in ((self.b_start, False), (self.b_stop, True)):
            b.setMinimumHeight(72)
            b.setAutoDefault(False)              # the Enter and space keys must not start / stop a recording
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, stopping=stopping: self.pressed(stopping))
            row.addWidget(b)
        v.addLayout(row)
        self.l_note = QtWidgets.QLabel('')
        self.l_note.setWordWrap(True)
        v.addWidget(self.l_note)
        hint = QtWidgets.QLabel('The videos are lined up by the cameras\' timecodes: sync them in the GoPro Quik app '
                                '(Timecode Sync) before each day and after changing a battery.')
        hint.setWordWrap(True)
        hint.setStyleSheet('color:#6c757d;')
        v.addWidget(hint)
        self.cams = gc.find_cameras(gc.lab_cameras()) if cams is None else cams
        self.sts, self.worker = [], None
        self.watch = _Watch(self.cams)
        self.watch.seen.connect(self.show_states)
        self.show_states([])
        self.l_note.setText('Looking for the cameras…')
        self.watch.start()

    def recording(self):
        return any(s['recording'] for s in self.sts)

    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    def show_states(self, sts):
        self.sts = sts
        for i, x in enumerate(self.l_cams):
            s = sts[i] if i < len(sts) else None
            if s is None:
                x.setText(f'<b>Camera {i + 1}</b>: not found')
            elif not s['connected']:
                x.setText(f'<b>Camera {s["name"]}</b> ({s["serial"][-4:]}): <span style="color:#c0392b">not connected</span>')
            else:
                x.setText(f'<b>Camera {s["name"]}</b> ({s["serial"][-4:]}): '
                          + ('<span style="color:#c0392b"><b>● recording</b></span>' if s['recording'] else 'ready')
                          + f' &nbsp; battery {s["battery"]}% &nbsp; room for {s["minutes_left"] / 60:.1f} h')
        rec = [s for s in sts if s['recording']]
        t = max((s['seconds'] for s in rec), default=0)
        self.l_time.setText(f'{t // 60:02d}:{t % 60:02d}' if rec else '')
        if self.busy():
            return
        errors, warnings = gc.problems(sts)
        if rec:
            self._buttons(False, True)
            one = [s for s in sts if not s['recording']]
            self.l_note.setText('' if not one else f'! Only one camera is recording: camera {one[0]["name"]} is not.')
        else:
            self._buttons(not errors, False)
            self.l_note.setText('\n'.join(errors + warnings))

    def _buttons(self, start, stop, start_text='●  Start', stop_text='■  Stop'):
        for b, on, text, colour in ((self.b_start, start, start_text, '#c0392b'), (self.b_stop, stop, stop_text, '#212529')):
            b.setText(text)
            b.setEnabled(on)
            b.setStyleSheet(f'font-size:22px; font-weight:bold; color:white; border-radius:8px; '
                            f'background:{colour if on else "#ced4da"};')

    def pressed(self, stopping):
        if self.busy():
            return
        if stopping:
            self._buttons(False, False, stop_text='Stopping…')
        else:
            self._buttons(False, False, start_text='Starting…')
        cams = list(self.cams)
        self.worker = _Command(lambda: gc.stop(cams) if stopping else gc.start(cams))
        self.worker.failed.connect(self.failed)
        self.worker.start()

    def failed(self, m):
        QtWidgets.QMessageBox.warning(self, 'Cameras', m)

    def reject(self):                 # Escape / the close button
        self.close()

    def closeEvent(self, e):
        if self.busy():
            e.ignore()
            return
        if self.recording() and QtWidgets.QMessageBox.question(
                self, 'Cameras', 'The cameras keep recording after this window is closed. Close it?') \
                != QtWidgets.QMessageBox.Yes:
            e.ignore()
            return
        self.watch.go = False
        self.watch.wait(8000)
        e.accept()
