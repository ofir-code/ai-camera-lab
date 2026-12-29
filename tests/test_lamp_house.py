"""Tests of the lamp house (finding it, numbering its LEDs, using only it for the lights) and of the lab model's fit."""
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import calibrate_cameras as cc  # noqa: E402
import lab_setup as ls  # noqa: E402
import lamp_house as lh  # noqa: E402
import session_analysis as sa  # noqa: E402

# Measured in the lights recording of 29 Dec 2026 (video px); LED k = switch k, checked by when they lit
LAMP = {'a': [(2677, 1160), (2722, 1143), (2729, 1103), (2693, 1066), (2638, 1050)],
        'b': [(2703, 1020), (2758, 1001), (2794, 961), (2786, 922), (2738, 910)]}
SWITCHES = {'a': [(2091, 1589), (2314, 1365), (2372, 1113), (2270, 900), (2082, 776)],
            'b': [(2100, 1324), (2297, 1201), (2423, 1013), (2398, 771), (2196, 557)]}


class Numbering(unittest.TestCase):
    def test_real_places(self):
        rng = np.random.default_rng(0)
        for c in 'ab':
            for _ in range(20):
                mix = rng.permutation(5)
                pts = [LAMP[c][i] for i in mix]
                self.assertEqual([int(mix[i]) for i in lh.order_leds(pts)], [0, 1, 2, 3, 4])
                sw = [SWITCHES[c][i] if i != 4 else None for i in mix]       # switch 5's own LED too weak to be seen
                self.assertEqual([int(mix[i]) for i in lh.order_leds(pts, sw)], [0, 1, 2, 3, 4])

    def test_switches_decide_the_end(self):
        pts, sw = LAMP['a'], SWITCHES['a'][::-1]                # a lamp house standing the other way round
        self.assertEqual(lh.order_leds(pts, sw), [4, 3, 2, 1, 0])


class Finding(unittest.TestCase):
    def test_picks_the_compact_set(self):
        """Lamp and switch LEDs flash together; something red also moves about: the lamp house is picked."""
        rng = np.random.default_rng(1)
        n, stack = 400, np.zeros((400, 270, 480), np.uint8)
        stack += rng.integers(0, 6, stack.shape, dtype=np.uint8)
        seq, t = [0, 2, 4, 1, 3] * 4, 5
        for s in seq:
            for x, y in (LAMP['a'][s], SWITCHES['a'][s]):
                stack[t:t + 10, y // 8 - 1:y // 8 + 1, x // 8 - 1:x // 8 + 1] = 150
            t += 20
            if t + 10 > n:
                break
        c = lh.candidates(stack)
        got = lh.pick_lamp(c)
        self.assertIsNotNone(got)
        pts = [(c[i][0] * 8, c[i][1] * 8) for i in got]
        order = lh.order_leds(pts, lh._twins(c, got))
        for i, want in zip(order, LAMP['a']):
            self.assertLess(np.hypot(pts[i][0] - want[0], pts[i][1] - want[1]), 16)      # 2 cells of 8 px

    def test_too_few(self):
        self.assertIsNone(lh.pick_lamp([(0, 0, np.ones(5, bool))]))


class OnlyTheLamp(unittest.TestCase):
    def test_lights_replaced(self):
        """The switches' own light is not used; an LED one camera can't see is left to the other camera."""
        folder = tempfile.mkdtemp()
        video = os.path.join(folder, 'v.mp4')
        with open(video, 'wb') as f:
            f.write(b'x')
        spots = {str(k): dict(area=[0, 0, 5, 5], pix=[[1, 1]], jump=50.0) for k in range(1, 6)}
        t = np.arange(300) * 10.0
        sig = np.zeros((5, 300), np.float32)
        sig[1, 100:200] = 50
        used = {int(k): v for k, v in spots.items()}
        used[4] = None
        sig[3] = np.nan
        lh.save_lamp(video, folder, used, t, sig, spots)
        s = sa.Session.__new__(sa.Session)
        s.state, s.folder, s.lamp_leds = dict(cam_a=video, lamp=dict(a=spots)), folder, {}
        cache = dict(times=t + 0.4, light=np.full((5, 300), 7.0, np.float32), meta=dict(fps=100.0))
        self.assertTrue(s._use_lamp('a', cache))
        self.assertEqual(s.lamp_leds, {'a': [1, 2, 3, 5]})
        self.assertEqual(cache['light'][3].max(), 0)
        self.assertEqual(int((cache['light'][1] > 25).sum()), 100)
        moved = json.loads(json.dumps(spots))
        moved['1']['area'] = [3, 0, 8, 5]                         # the setup's lamp house changed: measure again
        self.assertIsNone(lh.load_lamp(video, folder, moved))


class Follow(unittest.TestCase):
    def test_turned_camera(self):
        chk = dict(dx=-2.0, dy=-5.0, angle=0.41, zoom=0.997)
        x, y = 2750.0, 960.0
        dx, dy = ls.move_at(chk, x, y, 3840, 2160)
        self.assertGreater(abs(dy - chk['dy']), 4)                # the turn matters away from the middle
        bx, by = ls.move_at(chk, x + dx, y + dy, 3840, 2160, back=True)
        self.assertAlmostEqual(dx + bx, 0, places=6)
        self.assertAlmostEqual(dy + by, 0, places=6)
        self.assertEqual(ls.move_at({}, x, y, 3840, 2160), (0.0, 0.0))


class Buttons(unittest.TestCase):
    def test_fixed_positions(self):
        root = tempfile.mkdtemp()
        folder = os.path.join(root, 'x')
        os.makedirs(folder)
        K, R = np.array([[1840.0, 0, 1920], [0, 1840, 1080], [0, 0, 1]]), cv2.Rodrigues(np.array([0.9, 0.1, 0.05]))[0]
        t = np.array([16.0, 150.0, 138.0])
        lens = dict(K=K, dist=np.zeros(5), size=(3840, 2160))
        cc.save_cameras(os.path.join(folder, 'calibration.json'), lens, lens, R, t, 'cm', 'test', {})
        with open(os.path.join(folder, 'setup.json'), 'w') as f:
            json.dump(dict(name='x', cameras={c: dict(size=[3840, 2160], boxes=None) for c in 'ab'}), f)
        X = np.array([[12.3, 31.4, 131.0], [29.3, 17.6, 141.9], [35.1, -0.2, 156.3], [28.3, -18.2, 171.1], [12.8, -31.3, 183.1]])
        pa, pb = cc.project(X, K, np.zeros(5), np.eye(3), np.zeros(3)), cc.project(X, K, np.zeros(5), R, t)
        got = ls.set_buttons('x', dict(a=pa + 0.5, b=pb), root=root)
        self.assertLess(np.abs(got - X).max(), 0.3)
        s = ls.load_setup('x', root)
        box = s['cameras']['b']['boxes'][2]
        self.assertAlmostEqual((box[0] + box[2]) / 2 * 3840, pb[2][0], delta=1)
        self.assertEqual(s['reach_cm'], ls.BUTTON_REACH_CM)
        pb[3] += (40, 0)
        with self.assertRaises(ValueError):
            ls.set_buttons('x', dict(a=pa, b=pb), root=root)


class LabFit(unittest.TestCase):
    def test_finds_the_true_cameras(self):
        rng = np.random.default_rng(2)
        X = np.array([[i * 38.0, j * 38.0, 0] for j in range(6) for i in range(4)])
        true = [dict(K=np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), dist=np.array([k1, 0.0, 0.001, -0.001, 0.0]))
                for f, cx, cy, k1 in ((1842, 1924, 1090, 0.02), (1838, 1915, 1078, 0.025))]
        R, t = cv2.Rodrigues(np.array([0.9, 0.1, 0.05]))[0], np.array([160.0, 1500.0, 1380.0])
        see = lambda c, r, tt: cv2.projectPoints(X, r, tt, c['K'], c['dist'])[0].reshape(-1, 2) + rng.normal(0, 0.3, (24, 2))
        lens, both = [[], []], []
        while len(both) < 60:
            r, tt = rng.normal(0, 0.4, 3) + [0.45, 0, 0], np.array([rng.uniform(-500, 500), rng.uniform(-300, 300), rng.uniform(1200, 1800)])
            Rb = R @ cv2.Rodrigues(r)[0]
            if (Rb @ X.T).T[:, 2].min() + (R @ tt + t)[2] > 300:
                both.append((X, see(true[0], r, tt), see(true[1], cv2.Rodrigues(Rb)[0], R @ tt + t)))
        for v in range(2):
            for _ in range(60):
                z = rng.uniform(400, 1500)
                lens[v].append((X, see(true[v], rng.normal(0, 0.4, 3), np.array([rng.uniform(-0.9, 0.9) * z, rng.uniform(-0.5, 0.5) * z, z]))))
        start = [dict(K=np.array([[1800.0, 0, 1920], [0, 1800, 1080], [0, 0, 1]]), dist=np.zeros(5)) for _ in range(2)]
        cams, R2, t2, rms = cc.refine_together(start, cv2.Rodrigues(np.array([0.92, 0.08, 0.05]))[0], t + 20, lens, both)
        self.assertLess(rms, 0.5)
        for c, tr in zip(cams, true):
            self.assertAlmostEqual(c['K'][0, 0], tr['K'][0, 0], delta=6)
        self.assertLess(np.linalg.norm(t2 - t), 8)
        self.assertLess(np.degrees(np.linalg.norm(cv2.Rodrigues(R2 @ R.T)[0])), 0.2)


if __name__ == '__main__':
    unittest.main()
