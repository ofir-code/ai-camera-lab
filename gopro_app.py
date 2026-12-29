"""GoPro Recorder: a small app that only starts and stops both GoPros together over their USB cables - the Lab App's
recording window on its own (record_dialog.py, gopro_control.py), for when nothing else is needed.

Run:  venv/bin/python gopro_app.py             (or double-click "GoPro Recorder.command" / "GoPro Recorder.bat")
      venv/bin/python gopro_app.py --icon      puts a "GoPro Recorder" icon on the desktop
"""
import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile

from PySide6 import QtCore, QtGui, QtWidgets

NAME = 'GoPro Recorder'
HERE = os.path.dirname(os.path.abspath(__file__))


def picture(size=1024):
    """The app's icon: a red record dot on a dark tile."""
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setPen(QtCore.Qt.NoPen)
    for colour, edge, radius in (('#212529', 0.09, 0.18), ('#ffffff', 0.25, 0.25), ('#c0392b', 0.31, 0.19)):
        p.setBrush(QtGui.QColor(colour))
        r = QtCore.QRectF(edge * size, edge * size, (1 - 2 * edge) * size, (1 - 2 * edge) * size)
        p.drawRoundedRect(r, radius * size, radius * size)
    p.end()
    return pix


def desktop_icon(folder=None):
    """Put the app's icon on the desktop (macOS: a small .app; Windows: a shortcut). Returns its path."""
    folder = folder or QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DesktopLocation)
    if sys.platform == 'win32':
        ico = os.path.join(HERE, 'outputs', 'gopro_recorder.ico')
        os.makedirs(os.path.dirname(ico), exist_ok=True)
        picture(256).save(ico)
        path = os.path.join(folder, NAME + '.lnk')
        quote = lambda s: "'" + s.replace("'", "''") + "'"
        subprocess.run(['powershell', '-NoProfile', '-Command',
                        f'$s = (New-Object -ComObject WScript.Shell).CreateShortcut({quote(path)}); '
                        f'$s.TargetPath = {quote(os.path.join(HERE, NAME + ".bat"))}; $s.WorkingDirectory = {quote(HERE)}; '
                        f'$s.IconLocation = {quote(ico)}; $s.WindowStyle = 7; $s.Save()'], check=True)
        return path
    if sys.platform != 'darwin':
        raise SystemExit('The desktop icon is made on macOS and Windows only.')
    path = os.path.join(folder, NAME + '.app')
    ident = 'lab.reaching.gopro-recorder'
    if os.path.exists(path):                       # replaced only if it is this app's own icon
        try:
            with open(os.path.join(path, 'Contents', 'Info.plist'), 'rb') as f:
                mine = plistlib.load(f).get('CFBundleIdentifier') == ident
        except (OSError, ValueError):
            mine = False
        if not mine:
            raise SystemExit(f'{path} is something else - move it first.')
        shutil.rmtree(path)
    for d in ('MacOS', 'Resources'):
        os.makedirs(os.path.join(path, 'Contents', d))
    with open(os.path.join(path, 'Contents', 'Info.plist'), 'wb') as f:
        plistlib.dump(dict(CFBundleName=NAME, CFBundleDisplayName=NAME, CFBundleIdentifier=ident, CFBundleVersion='1',
                           CFBundleShortVersionString='1.0', CFBundlePackageType='APPL', CFBundleExecutable='run',
                           CFBundleIconFile='icon', NSHighResolutionCapable=True,
                           NSLocalNetworkUsageDescription='To start and stop the GoPros connected by USB.'), f)
    run = os.path.join(path, 'Contents', 'MacOS', 'run')
    with open(run, 'w') as f:
        f.write(f'#!/bin/zsh\ncd {shlex.quote(HERE)} && exec {shlex.quote(sys.executable)} gopro_app.py\n')
    os.chmod(run, 0o755)
    with tempfile.TemporaryDirectory() as tmp:
        icons = os.path.join(tmp, 'icon.iconset')
        os.makedirs(icons)
        for s in (16, 32, 128, 256, 512):
            picture(s).save(os.path.join(icons, f'icon_{s}x{s}.png'))
            picture(2 * s).save(os.path.join(icons, f'icon_{s}x{s}@2x.png'))
        subprocess.run(['iconutil', '-c', 'icns', icons, '-o', os.path.join(path, 'Contents', 'Resources', 'icon.icns')],
                       check=True)
    subprocess.run(['codesign', '--force', '-s', '-', path], check=False, capture_output=True)
    return path


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(NAME)
    app.setWindowIcon(QtGui.QIcon(picture(256)))
    if '--icon' in sys.argv[1:]:
        print('Made', desktop_icon())
        return
    from record_dialog import RecordDialog
    w = RecordDialog()
    w.setWindowTitle(NAME)
    w.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
