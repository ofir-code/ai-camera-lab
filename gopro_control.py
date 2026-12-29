"""Start and stop both GoPros together over their USB cables (GoPro's own HTTP interface, Open GoPro).

Touching a camera to start or stop it moves it (29 Dec 2026: by 22 px as the recording was stopped), so the Lab App
does it instead (record_dialog.py; also on its own as the GoPro Recorder, gopro_app.py). Before starting it checks both cameras: connected, card, battery and the settings
the lab's 3D model was made with. If only one of them starts, it is stopped again, so there is never half a recording.

The two do not have to start at the very same moment: the videos are lined up by their timecodes (Timecode Sync in the
GoPro Quik app). That is also why the cameras' clocks are never set from here - it would undo that sync.

A camera's address over USB comes from its serial number: 172.2X.1YZ.51, XYZ its last three digits.
"""
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PORT = 8080
TIMEOUT_S = 3.0
VIDEO_GROUP = 1000
MIN_BATTERY = 20         # percent
MIN_MINUTES = 30         # recording time left on the card
CONFIRM_S = 8.0          # a camera must say it is recording / stopped within this time
TRIES = 4                # a command a camera refuses (it answers 500 while it is not ready) is sent again

# camera state numbers (Open GoPro): status
BUSY, RECORDING, SECONDS, CARD, CARD_S, BATTERY, HOT, READY, GROUP = '8', '10', '13', '33', '35', '70', '6', '82', '96'
WIRED = '116'            # the camera takes commands over the cable
CARD_TEXT = {1: 'the SD card is full', 2: 'no SD card', 3: 'the SD card needs formatting', 4: 'the SD card is busy',
             8: 'the SD card was swapped', -1: 'the SD card is not read yet'}
# settings the lab records with: (number, wanted value, name, wanted in words)
SETTINGS = (('2', 1, 'resolution', '4K'), ('234', 2, 'frame rate', '100 fps'), ('121', 4, 'lens', 'Linear'),
            ('135', 0, 'HyperSmooth', 'off'))

_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # never through a proxy: it's a cable


def address(serial):
    """The USB address of a GoPro from its serial number."""
    x, y, z = serial[-3:]
    return f'172.2{x}.1{y}{z}.51'


def _get(ip, path, timeout=TIMEOUT_S):
    with _opener.open(f'http://{ip}:{PORT}{path}', timeout=timeout) as r:
        data = r.read()
    return json.loads(data) if data.strip() else {}


def _own_addresses():
    """This computer's addresses on GoPro USB networks (172.2x.1yz.5n)."""
    cmd = ['ipconfig'] if sys.platform == 'win32' else ['ifconfig'] if sys.platform == 'darwin' else ['ip', 'addr']
    try:
        text = subprocess.run(cmd, capture_output=True, text=True, errors='replace', timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted(set(re.findall(r'\b172\.2\d\.1\d\d\.5\d\b', text)))


def lab_cameras(root=None):
    """{'a': serial, 'b': serial} of the newest lab setup ({} without one). Read straight from its setup.json, so that
    the small recorder app opens without loading the analysis."""
    root = root or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab_setups')
    for path in sorted(glob.glob(os.path.join(root, '*', 'setup.json')), key=os.path.getmtime, reverse=True):
        try:
            with open(path, encoding='utf-8') as f:
                cams = json.load(f)['cameras']
            return {c: cams[c]['serial'] for c in 'ab' if cams[c]['serial'][-3:].isdigit()} if len(cams) == 2 else {}
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return {}


def find_cameras(known=None):
    """The two cameras to use: [dict(name, serial, ip)]. known: {'a': serial, 'b': serial} (the lab setup) -> A and B;
    without it, the GoPros connected now, called 1 and 2 (which one is A is not known then)."""
    if known and len(known) == 2:
        return [dict(name=c.upper(), serial=known[c], ip=address(known[c])) for c in 'ab']
    out = []
    for own in _own_addresses():
        ip = own.rsplit('.', 1)[0] + '.51'
        try:
            out.append(dict(serial=_get(ip, '/gopro/camera/info').get('serial_number', ''), ip=ip))
        except (OSError, ValueError):
            continue
    out.sort(key=lambda c: c['serial'])
    return [dict(c, name='12'[i]) for i, c in enumerate(out[:2])]


def state(cam):
    """One camera now: dict(name, serial, connected, recording, seconds, battery, minutes_left, busy, hot, card,
    settings {number: value}, video_mode)."""
    out = dict(name=cam['name'], serial=cam['serial'], connected=False, recording=False)
    try:
        d = _get(cam['ip'], '/gopro/camera/state')
        s = d['status']
    except (OSError, ValueError, KeyError):
        return out
    out.update(connected=True, recording=bool(s.get(RECORDING)), seconds=int(s.get(SECONDS) or 0),
               battery=s.get(BATTERY), minutes_left=(s.get(CARD_S) or 0) / 60, busy=bool(s.get(BUSY)),
               hot=bool(s.get(HOT)), card=s.get(CARD, 0), settings=d.get('settings') or {},
               video_mode=s.get(GROUP) == VIDEO_GROUP)
    return out


def _both(fn, cams):
    """fn on every camera at the same time -> list of results."""
    with ThreadPoolExecutor(max(1, len(cams))) as ex:
        return list(ex.map(fn, cams))


def states(cams):
    return _both(state, cams)


def problems(sts):
    """What stands in the way of a recording: (errors, warnings), each a list of sentences. Errors stop the start."""
    errors, warnings = [], []
    if len(sts) < 2:
        errors.append(f'{len(sts)} GoPro connected - connect both by USB and turn them on.')
    for s in sts:
        n = f'Camera {s["name"]}'
        if not s['connected']:
            errors.append(f'{n} ({s["serial"]}) does not answer - turn it on and check its USB cable.')
            continue
        if s['card'] != 0:
            errors.append(f'{n}: {CARD_TEXT.get(s["card"], "SD card problem")}.')
        elif s['minutes_left'] < 1:
            errors.append(f'{n}: no room left on the SD card.')
        elif s['minutes_left'] < MIN_MINUTES:
            warnings.append(f'{n}: room for only {s["minutes_left"]:.0f} minutes on the SD card.')
        if s['battery'] is not None and s['battery'] < MIN_BATTERY:
            warnings.append(f'{n}: battery {s["battery"]}%.')
        if s['hot']:
            warnings.append(f'{n} is too hot - let it cool down.')
        if not s['video_mode']:
            errors.append(f'{n} is not in video mode.')
        else:
            wrong = [f'{name} is not {words}' for num, want, name, words in SETTINGS
                     if num in s['settings'] and s['settings'][num] != want]
            if wrong:
                errors.append(f'{n}: {", ".join(wrong)} - the lab\'s 3D model needs 4K, 100 fps, Linear, HyperSmooth off.')
    return errors, warnings


def keep_awake(cams):
    """Sent every few seconds while the recording window is open, so the cameras don't go to sleep."""
    def one(cam):
        try:
            _get(cam['ip'], '/gopro/camera/keep_alive', 2.0)
        except (OSError, ValueError):
            pass
    _both(one, cams)


def _shutter(cam, mode):
    """Send start / stop to one camera; '' or what went wrong. Refused: sent again a little later."""
    said = ''
    for k in range(TRIES):
        try:
            _get(cam['ip'], f'/gopro/camera/shutter/{mode}', 5.0)
            return ''
        except (OSError, ValueError) as e:
            said = str(e)
            if state(cam)['recording'] == (mode == 'start'):
                return ''
        time.sleep(0.5)
    return said


def take_control(cam, timeout=5.0):
    """Tell a camera to take commands over the cable and wait until it says it does: a start sent right after is
    refused (HTTP 500; seen on 29 Dec 2026)."""
    end, asked = time.time() + timeout, 0.0
    while time.time() < end:
        try:
            s = _get(cam['ip'], '/gopro/camera/state')['status']
            if s.get(WIRED) == 1 and not s.get(BUSY) and s.get(READY, 1):
                return True
            if time.time() - asked > 2.0:
                asked = time.time()
                _get(cam['ip'], '/gopro/camera/control/wired_usb?p=1')
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(0.2)
    return False


def _wait(cams, recording, timeout=None):
    """Wait until every camera is (not) recording; returns their last states."""
    end = time.time() + (CONFIRM_S if timeout is None else timeout)
    while True:
        sts = states(cams)
        if all(s['connected'] and s['recording'] == recording for s in sts) or time.time() > end:
            return sts
        time.sleep(0.25)


def start(cams):
    """Start both cameras together and make sure both record. Raises ValueError with the reason; then neither records
    (one that did start is stopped again)."""
    sts = states(cams)
    if any(s['recording'] for s in sts):
        raise ValueError('Already recording: ' + ', '.join(f'camera {s["name"]}' for s in sts if s['recording'])
                         + '. Stop it first.')
    errors, _ = problems(sts)
    if errors:
        raise ValueError('\n'.join(errors))
    _both(take_control, cams)                         # (one that did not say so is still asked to start)
    said = _both(lambda c: _shutter(c, 'start'), cams)
    sts = _wait(cams, True)
    off = [s['name'] for s in sts if not s['recording']]
    if off:
        _both(lambda c: _shutter(c, 'stop'), cams)
        left = [s['name'] for s in _wait(cams, False) if s['recording'] or not s['connected']]
        why = '; '.join(f'camera {c["name"]}: {t}' for c, t in zip(cams, said) if t)
        raise ValueError(f'Camera {" and ".join(off)} did not start' + (f' ({why})' if why else '') + '. '
                         + (f'Check camera {" and ".join(left)}: it may still be recording.' if left
                            else 'The other one was stopped too - try again.' if len(off) < len(cams) else 'Try again.'))
    return sts


def stop(cams):
    """Stop both cameras together and make sure both stopped (asked a second time if one did not). Raises ValueError
    naming a camera that may still be recording."""
    _both(lambda c: _shutter(c, 'stop'), cams)
    sts = _wait(cams, False)
    if any(s['recording'] or not s['connected'] for s in sts):
        _both(lambda c: _shutter(c, 'stop'), cams)
        sts = _wait(cams, False)
    bad = [s for s in sts if s['recording'] or not s['connected']]
    if bad:
        raise ValueError('\n'.join(f'Camera {s["name"]} ' + ('is still recording' if s['connected'] else 'does not answer')
                                   + ' - stop it by hand.' for s in bad))
    return sts
