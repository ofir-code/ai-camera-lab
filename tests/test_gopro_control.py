"""Tests of starting / stopping two GoPros together, against two pretend cameras on this computer."""
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import gopro_control as gc  # noqa: E402


class FakeCamera:
    """A GoPro's HTTP answers: state, shutter. deaf: 'start' / 'stop' commands it ignores."""

    def __init__(self, name):
        self.on, self.deaf, self.log, self.wired, self.slow = False, [], [], 0, 0
        self.status = {'1': 1, '6': 0, '8': 0, '13': 0, '33': 0, '35': 20000, '70': 90, '82': 1, '96': 1000}
        self.settings = {'2': 1, '234': 2, '121': 4, '135': 0}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                fake.log.append(self.path)
                body, code = {}, 200
                if self.path == '/gopro/camera/state':
                    body = dict(status=dict(fake.status, **{'10': int(fake.on), '116': fake.wired_now()}), settings=fake.settings)
                elif 'wired_usb' in self.path:
                    fake.wired, fake.slow = 1, 2
                elif '/shutter/' in self.path:
                    mode = self.path.rsplit('/', 1)[1]
                    if mode == 'start' and not fake.wired_now():
                        code = 500
                    elif mode in fake.deaf:
                        fake.deaf.remove(mode)
                    else:
                        fake.on = mode == 'start'
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass
        self.server = HTTPServer(('127.0.0.1', 0), Handler)
        self.cam = dict(name=name, serial='C000000000000' + name, ip='x', port=self.server.server_port)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def wired_now(self):
        """Control over the cable starts only a moment after it is asked for, as on the real camera."""
        if self.slow > 0:
            self.slow -= 1
            return 0
        return self.wired

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class TwoCameras(unittest.TestCase):
    def setUp(self):
        self.a, self.b = FakeCamera('A'), FakeCamera('B')
        self.cams = [self.a.cam, self.b.cam]
        ports = {'A': self.a.cam['port'], 'B': self.b.cam['port']}
        for c in self.cams:
            c['ip'] = c['name']
        self.get, self.confirm = gc._get, gc.CONFIRM_S

        def get(ip, path, timeout=3.0):
            with gc._opener.open(f'http://127.0.0.1:{ports[ip]}{path}', timeout=timeout) as r:
                return json.loads(r.read())
        gc._get, gc.CONFIRM_S = get, 0.6

    def tearDown(self):
        gc._get, gc.CONFIRM_S = self.get, self.confirm
        self.a.close()
        self.b.close()

    def test_start_and_stop(self):
        self.assertTrue(all(s['recording'] for s in gc.start(self.cams)))
        with self.assertRaisesRegex(ValueError, 'Already recording'):
            gc.start(self.cams)
        self.assertFalse(any(s['recording'] for s in gc.stop(self.cams)))
        self.assertFalse(any('date_time' in p for p in self.a.log + self.b.log))      # would undo the timecode sync

    def test_only_one_starts(self):
        self.b.deaf = ['start']
        with self.assertRaisesRegex(ValueError, 'Camera B did not start'):
            gc.start(self.cams)
        self.assertFalse(self.a.on)                      # never half a recording

    def test_stop_is_asked_twice(self):
        gc.start(self.cams)
        self.a.deaf = ['stop']
        gc.stop(self.cams)
        self.assertFalse(self.a.on)
        gc.start(self.cams)
        self.a.deaf = ['stop', 'stop']
        with self.assertRaisesRegex(ValueError, 'Camera A is still recording'):
            gc.stop(self.cams)

    def test_not_ready(self):
        self.a.settings['234'], self.b.status['33'] = 5, 2
        with self.assertRaises(ValueError) as e:
            gc.start(self.cams)
        self.assertIn('frame rate is not 100 fps', str(e.exception))
        self.assertIn('no SD card', str(e.exception))
        self.assertFalse(self.a.on or self.b.on)
        self.b.status['33'], self.b.status['70'], self.a.settings['234'] = 0, 10, 2
        self.assertEqual(gc.problems(gc.states(self.cams)), ([], ['Camera B: battery 10%.']))

    def test_one_missing(self):
        self.assertTrue(gc.problems(gc.states(self.cams[:1]))[0])
        self.assertEqual(gc.address('C0000123456789'), '172.27.189.51')


if __name__ == '__main__':
    unittest.main()
