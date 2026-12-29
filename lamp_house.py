"""The lamp house: a small half-circle with 5 LEDs on the table that light at exactly the same moments as the LEDs on
the 5 switches (LED 1 = switch 1 = the subject's right ... LED 5 = switch 5). Nobody's hand covers it, both cameras see
all of it, and its LEDs are much clearer than the ones on the switches - so with a lamp house the light-ons and
light-offs come only from it. The switch boxes are still used for where the hand is, not for the lights.

Each camera has its own LED pixels (spots, as in led_spots). They are found once from a recording in which the lights
run (find_lamp) and kept in the lab setup; every day measures them in every frame of both cameras (measure). The
analysis merges the two cameras, so a light one camera could not see is taken from the other. If the lamp house or a
camera was bumped and an LED no longer shows in its pixels, it is looked for again in that day's own video.

How the lamp house is told from the switches: every spot of the picture that flashes red is a candidate. Two LEDs of
different switches are never on together, so 5 candidates that never overlap in time are one full set of LEDs; of all
such sets the lamp house is the most compact one (the switches are spread over the table).

Saved next to the caches as <video name>_lamp.npz (times, signal, meta).
"""
import itertools
import json
import multiprocessing as mproc
import os

import cv2
import numpy as np

import extract_kinematics as ek
import led_spots as ls
import video_source as vs

POOL = 4                 # the picture is searched at 1/4 size, keeping the reddest pixel of each 4 x 4
SEARCH_HZ = 10.0         # pictures per second looked at
SEARCH_S = 60.0          # length of one search window ...
SEARCH_STARTS = (0.0, 60.0, 180.0, 300.0, 600.0, 900.0)   # ... tried from these seconds until all 5 LEDs are found
FLASH_MIN = 40.0         # a spot flashes if its redness rises at least this much (0-255) when lit
ON_SHARE = (0.02, 0.5)   # ... and is lit this share of the time
MIN_FLASHES = 2          # ... at least this many separate times
OVERLAP = 0.12           # two LEDs lit together for more than this share of the shorter one's time = the same light
MAX_CANDIDATES = 24
BOX_PX = 13              # half the side of the box an LED's pixels are learned in (4K px; grown by led_spots.GROW)
LEARN_S = 300.0          # at most this much video is read to learn the LED pixels ...
LEARN_ONS = 12           # ... or until each LED has lit this many times (nobody hides them, so fewer than for a switch)


def lamp_path(video, out_dir):
    """The file of a video's lamp house signal: <out_dir>/<video name>_lamp.npz."""
    return os.path.join(out_dir, os.path.splitext(os.path.basename(video))[0] + '_lamp.npz')


def _pooled_redness(frame):
    """Redness of a picture (0-255), the largest value of each POOL x POOL cell."""
    b, g, r = cv2.split(frame)
    red = cv2.subtract(r, cv2.max(g, b))
    red = cv2.dilate(red, np.ones((POOL, POOL), np.uint8), anchor=(0, 0))
    return red[::POOL, ::POOL]


def _runs(on):
    """Number of separate on periods of a yes/no series."""
    on = np.asarray(on, bool)
    return int(np.count_nonzero(on[1:] & ~on[:-1]) + (on[0] if len(on) else 0))


def candidates(stack):
    """Spots that flash red in a (pictures, h, w) stack of pooled redness: [(x, y, lit yes/no per picture)], in
    pooled px, the strongest first."""
    stack = np.asarray(stack)
    low = np.median(stack, axis=0).astype(np.float32)
    rise = np.percentile(stack, 100 * (1 - ON_SHARE[0]), axis=0).astype(np.float32) - low
    n, lab, stats, _ = cv2.connectedComponentsWithStats((rise >= FLASH_MIN).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        w = rise[ys, xs]
        x, y = float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum())
        k = int(np.argmax(w))
        lit = stack[:, ys[k], xs[k]].astype(np.float32) - low[ys[k], xs[k]] > 0.5 * w[k]
        if ON_SHARE[0] <= lit.mean() <= ON_SHARE[1] and _runs(lit) >= MIN_FLASHES:
            out.append((float(w[k]), x, y, lit))
    out.sort(key=lambda c: -c[0])
    return [(x, y, lit) for _, x, y, lit in out[:MAX_CANDIDATES]]


def pick_lamp(cands, n_leds=ek.N_SWITCHES):
    """The lamp house among the flashing spots: the most compact n_leds of them that are never lit together.
    Returns their indices, or None."""
    m = len(cands)
    if m < n_leds:
        return None
    lit = np.array([c[2] for c in cands], bool)
    apart = np.ones((m, m), bool)
    for i, j in itertools.combinations(range(m), 2):
        both = np.count_nonzero(lit[i] & lit[j])
        apart[i, j] = apart[j, i] = both <= OVERLAP * min(lit[i].sum(), lit[j].sum())
    p = np.array([c[:2] for c in cands], float)
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    best = None
    for combo in itertools.combinations(range(m), n_leds):
        ix = np.ix_(combo, combo)
        if not (apart[ix] | np.eye(n_leds, dtype=bool)).all():
            continue
        size = d[ix].max()
        if best is None or size < best[0]:
            best = (size, combo)
    return list(best[1]) if best else None


def order_leds(pts, switch_pts=None):
    """Indices of the lamp house's LEDs as LED 1, 2 ... 5 (the subject's right to left). pts: their places in the
    picture. They stand on a half circle: the order along it is the shortest way through all of them (its two ends are
    closer to each other than to the LEDs opposite, so extract_kinematics.order_switches, made for the flatter arc of
    the switches, can start in its middle); LED 1 is told from the way the half circle bulges, away from the subject.
    switch_pts: for each LED, the place of the switch light that lit at the same times, or None - with 3 or more of
    them, the switches' own order decides which end is LED 1."""
    p = np.asarray(pts, float)
    n = len(p)
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    way = min(itertools.permutations(range(n)), key=lambda o: sum(d[a, b] for a, b in zip(o[:-1], o[1:])))
    way = list(way)
    facing = p[way[1:-1]].mean(axis=0) - (p[way[0]] + p[way[-1]]) / 2
    if np.dot(p[way[-1]] - p[way[0]], [-facing[1], facing[0]]) > 0:       # image y points down
        way.reverse()
    seen = [i for i in way if switch_pts is not None and switch_pts[i] is not None]
    if len(seen) >= 3:
        order = ek.order_switches([switch_pts[i] for i in seen])          # the switches 1, 2 ... among those seen
        steps = np.diff(np.argsort(order))
        if (steps < 0).sum() > (steps > 0).sum():
            way.reverse()
    return way


def _twins(cands, pick):
    """For each picked LED, the flashing spot elsewhere that is lit at the same times (its switch), or None."""
    out = []
    for i in pick:
        best, share = None, 0.6
        for j, (x, y, lit) in enumerate(cands):
            if j in pick:
                continue
            u = np.count_nonzero(lit | cands[i][2])
            s = np.count_nonzero(lit & cands[i][2]) / max(1, u)
            if s > share:
                best, share = (x, y), s
        out.append(best)
    return out


def _region_px(region, w, h):
    if not region:
        return 0, 0, w, h
    x0, y0, x1, y1 = region
    snap = lambda v: int(v) // POOL * POOL
    return max(0, snap(x0 * w)), max(0, snap(y0 * h)), min(w, int(x1 * w)), min(h, int(y1 * h))


def _window(job):
    """Worker: the flashing spots of one search window: (start s, candidates, (x0, y0)) or None if too short."""
    video, region, start = job
    src = vs.VideoSource(video, hardware=True)
    try:
        w, h = int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = src.get(cv2.CAP_PROP_FPS) or 50.0
        step = max(1, int(round(fps / SEARCH_HZ)))
        x0, y0, x1, y1 = _region_px(region, w, h)
        src.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        stack = []
        for i in range(int(SEARCH_S * fps)):
            if not src.grab():
                break
            if i % step == 0:
                ok, frame = src.retrieve()
                if ok:
                    stack.append(_pooled_redness(frame[y0:y1, x0:x1]))
        return (start, candidates(stack), (x0, y0)) if len(stack) >= 20 else None
    finally:
        src.release()


def find_centres(video, region=None, starts=SEARCH_STARTS, progress=None, should_stop=None, workers=3):
    """Look for the lamp house in one video, several windows at the same time. region: only this part of the picture
    (fractions) or None = all of it. Returns (centres [(x, y)] in video px for LEDs 1-5, the second the window
    started) or None if not found."""
    src = vs.VideoSource(video, hardware=False)
    seconds = src.total_frames / (src.get(cv2.CAP_PROP_FPS) or 50.0)
    src.release()
    jobs = [(video, region, s) for s in starts if s < seconds - 5]
    if not jobs:
        return None
    with mproc.get_context('spawn').Pool(min(workers, len(jobs))) as pool:
        results = [pool.apply_async(_window, (j,)) for j in jobs]
        for k, r in enumerate(results):
            while not r.ready():
                r.wait(0.5)
                if should_stop and should_stop():
                    pool.terminate()
                    return None
            got = r.get()
            if progress:
                progress((k + 1) / len(jobs))
            pick = pick_lamp(got[1]) if got else None
            if pick:
                start, c, (x0, y0) = got
                pool.terminate()
                pts = [(x0 + (c[i][0] + 0.5) * POOL, y0 + (c[i][1] + 0.5) * POOL) for i in pick]
                return [pts[i] for i in order_leds(pts, _twins(c, pick))], start
    return None


def _centre_part(job):
    """Worker: the redness around each LED's centre in frames [f0, f1) of a video."""
    video, centres, f0, f1 = job
    src = vs.VideoSource(video, hardware=True)
    src.set(cv2.CAP_PROP_POS_FRAMES, f0)
    r, rows = BOX_PX, []
    for _ in range(f1 - f0):
        ok, frame = src.read()
        if not ok:
            break
        rows.append([float(np.percentile(ls.redness(frame[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]), 90))
                     for x, y in centres])
    src.release()
    return np.array(rows, float).reshape(-1, len(centres))


def _light_ons(video, centres, start_s, should_stop=None, workers=3):
    """{LED: [frames where it came on]} from the redness around each centre, read from start_s, a minute at a time
    (several at once), until every LED has LEARN_ONS of them (or LEARN_S / the end). None = stopped."""
    src = vs.VideoSource(video, hardware=False)
    fps, total = src.get(cv2.CAP_PROP_FPS) or 50.0, src.total_frames
    src.release()
    f0, part = int(start_s * fps), int(60 * fps)
    end = min(total, f0 + int(LEARN_S * fps))
    pts = [(int(round(x)), int(round(y))) for x, y in centres]
    jobs = [(video, pts, a, min(end, a + part)) for a in range(f0, end, part)]
    rows, on = [], {}
    with mproc.get_context('spawn').Pool(min(workers, len(jobs))) as pool:
        results = [pool.apply_async(_centre_part, (j,)) for j in jobs]
        for r in results:
            while not r.ready():
                r.wait(0.5)
                if should_stop and should_stop():
                    pool.terminate()
                    return None
            rows.append(r.get())
            on = _ons(np.concatenate(rows), fps, f0)
            if all(len(v) >= LEARN_ONS for v in on.values()):
                break
        pool.terminate()
    return {k: v[:LEARN_ONS] for k, v in on.items()}


def _ons(sig, fps, f0):
    return {k + 1: [f0 + a for a, _ in ek.find_light_events(sig[:, k], fps)[0] if a > 0] for k in range(sig.shape[1])}


def find_lamp(video, region=None, progress=None, should_stop=None):
    """The lamp house of one camera from a video in which the lights run: {LED 1-5: spot} (as led_spots.learn_spots).
    Raises ValueError if not all 5 LEDs are found."""
    prog = progress or (lambda f: None)
    got = find_centres(video, region, progress=lambda f: prog(0.6 * f), should_stop=should_stop)
    if should_stop and should_stop():
        return None
    name = os.path.basename(video)
    if got is None:
        raise ValueError(f'{name}: the 5 lights of the lamp house were not found - all 5 have to be in view and to '
                         'light up in the video.')
    centres, start = got
    on = _light_ons(video, centres, start, should_stop)
    if on is None:
        return None
    prog(0.8)
    src = vs.VideoSource(video, hardware=False)
    w, h = int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src.release()
    boxes = [[(x - BOX_PX) / w, (y - BOX_PX) / h, (x + BOX_PX) / w, (y + BOX_PX) / h] for x, y in centres]
    spots = ls.learn_spots(video, boxes, on, lambda f: prog(0.8 + 0.2 * f), should_stop)
    if spots is None:
        return None
    bad = [k for k, v in spots.items() if not v]
    if bad:
        raise ValueError(f'{name}: LED(s) {", ".join(map(str, bad))} of the lamp house lit too few times '
                         f'({", ".join(str(len(on.get(k, []))) for k in bad)}) - each needs {ls.LEARN_MIN_EVENTS}.')
    return spots


def spots_region(spots, w, h, pad=6.0):
    """The part of the picture (fractions) around the lamp house's spots, grown by `pad` LED boxes on each side."""
    a = np.array([sp['area'] for sp in spots.values() if sp], float)
    g = pad * 2 * BOX_PX
    return [max(0.0, (a[:, 0].min() - g) / w), max(0.0, (a[:, 1].min() - g) / h),
            min(1.0, (a[:, 2].max() + g) / w), min(1.0, (a[:, 3].max() + g) / h)]


def save_lamp(video, out_dir, spots, times, signal, asked):
    """asked: the spots the day was given (the lab setup's), so that a changed setup is measured again."""
    np.savez_compressed(lamp_path(video, out_dir), times=times, signal=signal,
                        meta=json.dumps(dict(video_size=vs.total_size(video), asked=_areas(asked),
                                             spots={str(k): v for k, v in spots.items()})))


def _areas(spots):
    return {str(k): [v['area'], len(v['pix'])] for k, v in sorted(spots.items(), key=lambda e: int(e[0])) if v}


def load_lamp(video, out_dir, asked=None):
    """(times, signal, spots) of a video's lamp house, or None if missing / of another video / other spots asked."""
    path = lamp_path(video, out_dir)
    if not os.path.exists(path):
        return None
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d['meta']))
    if meta.get('video_size') != vs.total_size(video) or (asked and meta.get('asked') != _areas(asked)):
        return None
    return d['times'], d['signal'], {int(k): v for k, v in meta['spots'].items()}


def measure(video, out_dir, spots, workers=4, progress=None, should_stop=None):
    """Measure the lamp house in every frame of a video and save it. An LED that does not show in its pixels is
    looked for again around the lamp house in this video. Returns (spots used {LED: spot or None}, note) or None."""
    asked = {int(k): v for k, v in spots.items() if v}
    prog = progress or (lambda f: None)
    sig = ls.led_signal(video, asked, ek.N_SWITCHES, workers, lambda f: prog(0.6 * f), should_stop)
    if sig is None:
        return None
    used = {k: asked.get(k) for k in range(1, ek.N_SWITCHES + 1)}
    lost = ls.check_spots(used, sig[1])
    note = ''
    if lost:
        src = vs.VideoSource(video, hardware=False)
        size = int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src.release()
        try:
            again = find_lamp(video, spots_region(asked, *size), should_stop=should_stop)
        except ValueError:
            again = None
        if should_stop and should_stop():
            return None
        if again:
            sig2 = ls.led_signal(video, again, ek.N_SWITCHES, workers, lambda f: prog(0.7 + 0.3 * f), should_stop)
            if sig2 is None:
                return None
            if len(ls.check_spots(again, sig2[1])) < len(lost):
                sig, used = sig2, again
                note = 'the lamp house had moved in the picture - found again in this video'
    save_lamp(video, out_dir, used, sig[0], sig[1], asked)
    return used, note
