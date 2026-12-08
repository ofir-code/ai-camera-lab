import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import lab_setup as ls  # noqa: E402


def room(w=1920, h=1080, seed=3):
    """A picture with plenty of still detail (random blocks, lines and dots)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 128, np.uint8)
    for _ in range(400):
        x, y = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 60))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(8, 60)), y + int(rng.integers(8, 60))),
                      int(rng.integers(0, 255)), -1)
    for _ in range(200):
        cv2.line(img, tuple(int(v) for v in rng.integers(0, w, 2)), tuple(int(v) for v in rng.integers(0, h, 2)),
                 int(rng.integers(0, 255)), 2)
    return img


def moved(img, dx, dy, angle=0.0):
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[:, 2] += (dx, dy)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


class MeasureMove(unittest.TestCase):
    def test_shift_and_turn(self):
        ref = room()
        mask = ls.still_mask((ref.shape[1], ref.shape[0]), [0.3, 0.2, 0.6, 0.8], 1.0)
        for dx, dy, ang in ((0, 0, 0), (7.0, -3.0, 0), (-20.0, 12.0, 0.3)):
            mv = ls.measure_move(ref, mask, moved(ref, dx, dy, ang), mask)
            self.assertIsNotNone(mv)
            self.assertAlmostEqual(mv['dx'], dx, delta=0.7)
            self.assertAlmostEqual(mv['dy'], dy, delta=0.7)
            self.assertAlmostEqual(mv['angle'], -ang, delta=0.05)    # warpAffine turns the other way round

    def test_nothing_to_match(self):
        flat = np.full((540, 960), 100, np.uint8)
        self.assertIsNone(ls.measure_move(flat, None, flat, None))


class Shifts(unittest.TestCase):
    def test_still_mask(self):
        m = ls.still_mask((100, 50), [0.2, 0.2, 0.6, 0.8], 1.0)
        self.assertEqual(m[25, 40], 0)          # inside the participant area
        self.assertEqual(m[25, 90], 255)
        self.assertEqual(ls.still_mask((10, 10), None, 1.0).min(), 255)

    def test_shift_box_and_spots(self):
        self.assertEqual(ls.shift_box([0.1, 0.2, 0.3, 0.4], 38.4, -21.6, 3840, 2160), [0.11, 0.19, 0.31, 0.39])
        spots = {'1': dict(area=[10, 20, 50, 60], pix=[[1, 2]], jump=30.0), '2': None,
                 '3': dict(area=[3800, 10, 3839, 40], pix=[[0, 0]], jump=20.0)}
        out = ls.shift_spots(spots, 4.4, -5.6, 3840, 2160)
        self.assertEqual(out[1]['area'], [14, 14, 54, 54])
        self.assertEqual(out[1]['pix'], [[1, 2]])
        self.assertNotIn(2, out)
        self.assertNotIn(3, out)                # pushed off the picture

    def test_names(self):
        self.assertEqual(ls.check_name(' lab 1 '), 'lab 1')
        with self.assertRaises(ValueError):
            ls.check_name('../x')



class Turns(unittest.TestCase):
    K = np.array([[2100.0, 0, 1920], [0, 2100.0, 1080], [0, 0, 1]])

    @staticmethod
    def rot(ax, ay, az):
        return cv2.Rodrigues(np.radians([ax, ay, az]))[0]

    def picture_move(self, R):
        """Where the picture's middle goes and how much the picture turns, for a camera turned by R."""
        H = self.K @ R @ np.linalg.inv(self.K)
        def go(p):
            q = H @ np.array([p[0], p[1], 1.0])
            return q[:2] / q[2]
        c = go((1920, 1080))
        e = go((2920, 1080)) - c
        return c[0] - 1920, c[1] - 1080, np.degrees(np.arctan2(e[1], e[0]))

    def test_turn_from_picture_move(self):
        for ang in ((0.3, -0.2, 0.1), (-0.4, 0.5, -0.3), (0, 0, 0)):
            R = self.rot(*ang)
            dx, dy, a = self.picture_move(R)
            got = ls.camera_turn(dx, dy, a, self.K)
            err = np.degrees(np.linalg.norm(cv2.Rodrigues(got @ R.T)[0]))
            self.assertLess(err, 0.02, (ang, err))

    def test_turned_calibration(self):
        import json
        import tempfile
        R, t = self.rot(10, -30, 5), np.array([20.0, -170.0, 150.0])
        d = dict(camera_a=dict(K=self.K.tolist(), dist=[0] * 5, size=[3840, 2160]),
                 camera_b=dict(K=self.K.tolist(), dist=[0] * 5, size=[3840, 2160], R=R.tolist(), t=t.tolist()),
                 method='x', units='cm')
        folder = tempfile.mkdtemp()
        src, out = os.path.join(folder, 'c.json'), os.path.join(folder, 'o.json')
        with open(src, 'w') as f:
            json.dump(d, f)
        Ta, Tb = self.rot(0.2, -0.1, 0.3), self.rot(-0.3, 0.2, 0.0)
        R2, t2 = ls.turned_calibration(src, out, {'a': Ta, 'b': Tb})
        X = np.array([30.0, 50.0, 200.0])                       # a point, in the setup's camera A axes
        want = Tb @ (R @ X + t)                                  # where today's turned camera B has it
        self.assertTrue(np.allclose(R2 @ (Ta @ X) + t2, want))    # ... from today's turned camera A's view of it
        with open(out) as f:
            self.assertGreater(json.load(f)['turned']['a'], 0)
        ls.turned_calibration(src, out, {})
        with open(out) as f:
            self.assertTrue(np.allclose(json.load(f)['camera_b']['R'], R))


if __name__ == '__main__':
    unittest.main()
