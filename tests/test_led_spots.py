"""Tests for led_spots.py: an LED's pixels learned from 'just after on' vs 'just before on', and its light signal."""
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import extract_kinematics as ek  # noqa: E402
import led_spots as ls  # noqa: E402

FPS = 50.0


class SpotFromDiffs(unittest.TestCase):
    def test_spot_found(self):
        rng = np.random.default_rng(0)
        d = rng.normal(0, 4, (20, 60, 60)).astype(np.float32)
        d[:, 28:33, 40:45] += 40                       # the LED: 5 x 5 px, +40 every time
        d[3, 5:15, 5:15] += 80                         # a hand passing once: not consistent
        mask, jump = ls.spot_from_diffs(d)
        self.assertIsNotNone(mask)
        ys, xs = np.nonzero(mask)
        self.assertTrue(26 <= ys.mean() <= 34 and 38 <= xs.mean() <= 46)
        self.assertGreater(jump, 30)

    def test_no_led(self):
        d = np.random.default_rng(1).normal(0, 4, (20, 60, 60)).astype(np.float32)
        self.assertIsNone(ls.spot_from_diffs(d)[0])
        self.assertIsNone(ls.spot_from_diffs(d[:3])[0])          # too few lights


class SpotSeen(unittest.TestCase):
    def test_flat_signal_dropped(self):
        rng = np.random.default_rng(3)
        led = rng.normal(0, 1, (2, 5000))
        for k in range(20):
            led[0, 200 * k:200 * k + 40] += 45        # a real LED: rises about as much as it was learned to
        led[1] += 0.0                                 # a spot that changed with its ring: flat
        spots = {1: dict(jump=50.0, pix=[]), 2: dict(jump=30.0, pix=[])}
        self.assertTrue(ls.spot_seen(led[0], 50.0))
        self.assertFalse(ls.spot_seen(led[1], 30.0))
        self.assertEqual(ls.check_spots(spots, led), [2])
        self.assertIsNone(spots[2])
        self.assertTrue(np.isnan(led[1]).all())


class LearnAndMeasure(unittest.TestCase):
    """A small video: grey table, a dim red LED that blinks at known frames (too dim for the first measure's
    'bright pink' test), noise, and a red button beside it that never changes."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, 'leds.avi')
        w, h, n = 160, 120, 600
        self.on = [40 + 45 * k for k in range(12)]               # light-ons, each lit for 15 frames
        rng = np.random.default_rng(2)
        out = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*'MJPG'), FPS, (w, h))
        for i in range(n):
            f = np.full((h, w, 3), 150, np.uint8)
            cv2.rectangle(f, (70, 50), (90, 70), (30, 30, 170), -1)           # the red button (BGR)
            if any(a <= i < a + 15 for a in self.on):
                cv2.circle(f, (100, 55), 3, (120, 110, 190), -1)              # dim pink LED
            f = np.clip(f.astype(np.int16) + rng.integers(-4, 5, f.shape), 0, 255).astype(np.uint8)
            out.write(f)
        out.release()
        self.box = [60 / w, 40 / h, 110 / w, 80 / h]

    def test_learn_then_signal(self):
        spots = ls.learn_spots(self.path, [self.box], {1: self.on})
        self.assertIsNotNone(spots[1])
        self.assertEqual(len(spots[1]['colour']), 3)
        times, sig = ls.led_signal(self.path, spots, 1, workers=1)
        self.assertEqual(sig.shape[0], 1)
        ev, why = ek.find_light_events(sig[0], FPS)
        self.assertEqual(why, '')
        self.assertEqual([a for a, b in ev], self.on)



class WhiteLed(unittest.TestCase):
    """An LED so bright that the camera sees it white (its centre burns out), with only a faint pink rim: the
    redness test hardly sees it, its own learned colour does."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, 'white.avi')
        w, h, n = 160, 120, 600
        self.on = [40 + 45 * k for k in range(12)]
        rng = np.random.default_rng(5)
        out = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*'MJPG'), FPS, (w, h))
        for i in range(n):
            f = np.full((h, w, 3), 120, np.uint8)
            cv2.rectangle(f, (70, 50), (90, 70), (30, 30, 170), -1)           # the red button
            if any(a <= i < a + 15 for a in self.on):
                cv2.circle(f, (100, 55), 4, (245, 245, 255), -1)              # burnt-out (near white) LED
            f = np.clip(f.astype(np.int16) + rng.integers(-4, 5, f.shape), 0, 255).astype(np.uint8)
            out.write(f)
        out.release()
        self.box = [60 / w, 40 / h, 110 / w, 80 / h]

    def test_colour_is_white(self):
        spots = ls.learn_spots(self.path, [self.box], {1: self.on})
        self.assertIsNotNone(spots[1])
        b, g, r = spots[1]['colour']
        self.assertTrue(min(b, g, r) > 0.5)                                   # all three channels rise
        times, sig = ls.led_signal(self.path, spots, 1, workers=1)
        ev, why = ek.find_light_events(sig[0], FPS)
        self.assertEqual([a for a, b in ev], self.on)

    def test_redness_misses_it(self):
        spots = ls.learn_spots(self.path, [self.box], {1: self.on})
        old = {1: {k: v for k, v in spots[1].items() if k != 'colour'}}       # a spot saved before: redness
        times, sig = ls.led_signal(self.path, old, 1, workers=1)
        self.assertFalse(ls.spot_seen(sig[0], spots[1]['jump']))


class LedColour(unittest.TestCase):
    def test_colour_of_change(self):
        d = np.zeros((10, 30, 30, 3), np.float32)
        d[:, 10:15, 10:15] = [20, 40, 200]                                    # a red LED's change (BGR)
        u = ls.led_colour(d)
        self.assertAlmostEqual(float(np.linalg.norm(u)), 1.0, places=4)
        self.assertGreater(u[2], 0.9)
        self.assertIsNone(ls.led_colour(np.zeros((5, 10, 10, 3), np.float32)))

    def test_project_without_colour_is_redness(self):
        img = np.array([[[10, 20, 200]]], np.uint8)
        self.assertEqual(float(ls.project(img)[0, 0]), 180.0)
        self.assertAlmostEqual(float(ls.project(img, [0, 0, 1])[0, 0]), 200.0)


class EventShare(unittest.TestCase):
    def test_share_of_lights_seen(self):
        row = np.zeros(300)
        for f in (50, 100, 150, 200):
            row[f + 2:f + 5] = 30.0                  # 100 fps: 20-40 ms after the light = frames +2..+4
        self.assertEqual(ls.event_share(row, [50, 100, 150, 200], 100.0, 40.0), 1.0)
        self.assertEqual(ls.event_share(row, [50, 100, 250, 280], 100.0, 40.0), 0.5)
        self.assertIsNone(ls.event_share(row, [2, 299], 100.0, 40.0))     # too close to the ends

    def test_check_events_drops_hidden_spot(self):
        sig = np.zeros((2, 300), np.float32)
        for f in (50, 100, 150, 200):
            sig[0, f + 2:f + 5] = 30.0
        sig[1, 52:55] = 30.0                         # switch 2: only the first light
        spots = {1: dict(jump=40.0), 2: dict(jump=40.0)}
        dropped = ls.check_events(spots, sig, {1: [50, 100, 150, 200], 2: [50, 100, 150, 200]}, 100.0)
        self.assertEqual(dropped, {2: 0.25})
        self.assertIsNone(spots[2])
        self.assertTrue(np.isnan(sig[1]).all())
        self.assertIsNotNone(spots[1])


    def test_check_events_every_part(self):
        sig = np.zeros((1, 2000), np.float32)
        ons = list(range(50, 1950, 50))
        for f in ons[:30]:
            sig[0, f + 2:f + 5] = 30.0                   # parts 1-2 seen, part 3 hidden (the foot over the LED)
        groups = {'p1': ons[:15], 'p2': ons[15:30], 'p3': ons[30:]}
        spots = {1: dict(jump=40.0)}
        self.assertEqual(ls.check_events(dict(spots), sig.copy(), {1: ons}, 100.0), {1: 30 / len(ons)})
        self.assertEqual(ls.check_events(spots, sig, {1: groups}, 100.0), {1: 0.0})
        sig2 = np.zeros((1, 2000), np.float32)
        for f in ons:
            sig2[0, f + 2:f + 5] = 30.0
        sp = {1: dict(jump=40.0)}
        self.assertEqual(ls.check_events(sp, sig2, {1: groups}, 100.0), {})
        self.assertIsNotNone(sp[1])



class PartOk(unittest.TestCase):
    def test_part_read_in_order(self):
        a = np.arange(0, 1000, 10.0)
        self.assertTrue(ls.part_ok(a, None, 100.0))
        self.assertTrue(ls.part_ok(np.arange(1000, 2000, 10.0), a, 100.0))
        jumped = np.arange(1000, 2000, 10.0)
        jumped[40:] += 83140                         # read out of place halfway (as after a disk error)
        self.assertFalse(ls.part_ok(jumped, a, 100.0))
        self.assertFalse(ls.part_ok(np.arange(1530, 2000, 10.0), a, 100.0))   # starts in the wrong place
        self.assertFalse(ls.part_ok(np.zeros(0), a, 100.0))


if __name__ == '__main__':
    unittest.main()
