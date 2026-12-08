"""Each switch's LED pixels in each camera, learned from the session itself, and a per-frame light signal measured
from only those pixels.

The first light measure (extract_kinematics.light_energy) looks for bright pink pixels anywhere in a switch's box: a
dim LED (seen from the side, or small in the picture) never passes its fixed thresholds, and the red button, tape and
glow in the box raise its background. Here, after a first analysis has found roughly when each light came on (from
the lights it did see, and the fixed pause between trials), the frames just after a light came on are compared with
the frames just before it: the pixels that turn redder every time are that LED (learn_spots). The light signal is
then the redness of only those pixels minus a ring around them (led_signal), which leaves out the room light, the
button and the hand. Checked on one session against the light-switch system: switch 2 in camera 1 went from 0% to
90% of its lights found, its false flashes in camera 2 from 66 to 4.

Saved next to the caches as <video name>_leds.npz; the analysis uses it for the switches that have a learned spot
and keeps the first measure for the others.
"""
import json
import multiprocessing as mproc
import os
import time

import cv2
import numpy as np

import video_source as vs

LEARN_EVENTS = 20        # light-ons per switch used to learn its pixels: the first ones, so that only the start
                         # of the video is read (a few minutes)
LEARN_MIN_EVENTS = 8     # fewer -> that switch is not learned (keeps the first measure)
ON_MS = (20, 40)         # moments after the light came on that are compared (before anyone moves) ...
OFF_MS = 120             # ... with the moment this long before it
GROW = 0.6               # the learning area: the switch box grown by this much of its size on each side
SPOT_T = 4.0             # a pixel belongs to the LED if it turns redder consistently (t value) ...
SPOT_SHARE = 0.4         # ... by at least this share of the strongest pixel's change
SPOT_MAX_PX = 400
MIN_JUMP = 15.0          # mean redness change of the spot (0-255); weaker = no LED found there
RING = (7, 19)           # the ring around the spot: between these two dilation sizes (px)
SIGNAL_SHARE = 0.4       # a learned spot is kept only if its measured signal (spot minus ring) rises above its
                         # median by at least this share of the learned jump. A spot that changed with the whole
                         # area (e.g. learned from jumps that were not that LED) changes with its ring too: its
                         # signal stays flat. Checked on 3 sessions: real LEDs 0.76-1.6, two wrong spots 0.04, 0.15.


def redness(img):
    """Red minus the larger of green and blue, per pixel (signed). A lit pink/red LED raises it; white light doesn't."""
    b, g, r = cv2.split(img.astype(np.int16))
    return (r - np.maximum(g, b)).astype(np.float32)


def learn_area(box, w, h):
    """The area searched for a switch's LED: its box (fractions of the picture) grown by GROW. Returns x0, y0, x1, y1."""
    x0, y0, x1, y1 = box
    bw, bh = (x1 - x0) * w, (y1 - y0) * h
    return (int(max(0, x0 * w - GROW * bw)), int(max(0, y0 * h - GROW * bh)),
            int(min(w, x1 * w + GROW * bw)), int(min(h, y1 * h + GROW * bh)))


def spot_from_diffs(diffs):
    """The LED's pixels from (events, h, w) redness changes (just after on minus just before on): the connected
    group of consistently changing pixels around the strongest one. Returns (mask, mean change) or (None, change)."""
    d = np.asarray(diffs, np.float32)
    if len(d) < LEARN_MIN_EVENTS:
        return None, 0.0
    m = d.mean(axis=0)
    t = m / ((d.std(axis=0) + 1.0) / np.sqrt(len(d)))
    ms = cv2.GaussianBlur(m, (5, 5), 0)
    peak = np.unravel_index(np.argmax(ms * (t > SPOT_T)), ms.shape)
    if ms[peak] <= 0:
        return None, 0.0
    cand = ((ms > SPOT_SHARE * ms[peak]) & (t > SPOT_T)).astype(np.uint8)
    _, lab = cv2.connectedComponents(cand)
    mask = lab == lab[peak]
    if mask.sum() > SPOT_MAX_PX:
        mask &= ms >= np.sort(ms[mask])[-SPOT_MAX_PX]
    jump = float(m[mask].mean())
    return (mask, jump) if jump >= MIN_JUMP else (None, jump)


def learn_spots(video, boxes, light_on_frames, progress=None, should_stop=None):
    """Learn each switch's LED pixels in one camera. light_on_frames: {switch: [this camera's frame where its light
    came on, ...]} (from a first analysis). Reads the needed frames in one forward pass. Returns
    {switch: dict(area=[x0, y0, x1, y1], pix=[[y, x], ...], jump) or None}."""
    src = vs.VideoSource(video, hardware=False)
    w, h = int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = src.get(cv2.CAP_PROP_FPS) or 50.0
    on_frames = sorted({max(1, int(round(ms * fps / 1000))) for ms in ON_MS})
    off_frame = -int(round(OFF_MS * fps / 1000))
    areas = {s: learn_area(boxes[s - 1], w, h) for s in range(1, len(boxes) + 1)}
    picks = {s: sorted(f for f in fr if f + off_frame >= 0)[:LEARN_EVENTS] for s, fr in light_on_frames.items()}
    need = {}                                     # frame -> [(switch, event, role)]
    for s, fr in picks.items():
        for e, f in enumerate(fr):
            for k in on_frames:
                need.setdefault(f + k, []).append((s, e, 'on'))
            need.setdefault(f + off_frame, []).append((s, e, 'off'))
    got = {}                                      # (switch, event) -> {'on': [..], 'off': ..}
    order = sorted(need)
    i, k = 0, 0
    if order:
        src.set(cv2.CAP_PROP_POS_FRAMES, max(0, order[0] - 1))
        i = max(0, order[0] - 1)
    while k < len(order) and src.grab():
        if should_stop and should_stop():
            return None
        if i == order[k]:
            ok, frame = src.retrieve()
            if ok:
                for s, e, role in need[i]:
                    x0, y0, x1, y1 = areas[s]
                    g = got.setdefault((s, e), {'on': []})
                    if role == 'on':
                        g['on'].append(redness(frame[y0:y1, x0:x1]))
                    else:
                        g['off'] = redness(frame[y0:y1, x0:x1])
            k += 1
            if progress and k % 50 == 0:
                progress(k / len(order))
        i += 1
    src.release()
    spots = {}
    for s in areas:
        diffs = [np.mean(g['on'], axis=0) - g['off'] for (s2, _), g in got.items()
                 if s2 == s and g['on'] and 'off' in g]
        mask, jump = spot_from_diffs(diffs) if diffs else (None, 0.0)
        spots[s] = None if mask is None else dict(area=list(areas[s]), pix=np.argwhere(mask).tolist(), jump=round(jump, 1))
    return spots


def _masks(spots):
    out = {}
    for s, sp in spots.items():
        if not sp:
            continue
        x0, y0, x1, y1 = sp['area']
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for y, x in sp['pix']:
            mask[y, x] = 1
        outer = cv2.dilate(mask, np.ones((RING[1], RING[1]), np.uint8))
        inner = cv2.dilate(mask, np.ones((RING[0], RING[0]), np.uint8))
        out[int(s)] = (x0, y0, x1, y1, mask > 0, (outer > 0) & (inner == 0))
    return out


def _signal_part(job):
    """Worker: the LED signal of frames [start, end) of one video. Returns (times ms, signal (switches, frames))."""
    video, spots, n_sw, start, end = job
    masks = _masks({int(k): v for k, v in spots.items()})
    src = vs.VideoSource(video, hardware=False)
    if start > 0:
        src.set(cv2.CAP_PROP_POS_FRAMES, start)
    times, rows = [], []
    for _ in range(end - start):
        ok, frame = src.read()
        if not ok:
            break
        row = np.full(n_sw, np.nan, np.float32)
        for s, (x0, y0, x1, y1, mk, rg) in masks.items():
            e = redness(frame[y0:y1, x0:x1])
            row[s - 1] = e[mk].mean() - e[rg].mean()
        rows.append(row)
        times.append(src.last_ms)
    src.release()
    return np.array(times), np.array(rows, np.float32).reshape(-1, n_sw).T


def led_signal(video, spots, n_switches, workers=4, progress=None, should_stop=None):
    """The LED signal of every frame of a video (switches without a spot: NaN), in parallel parts.
    Returns (times ms, signal (switches, frames))."""
    total = vs.VideoSource(video, hardware=False).total_frames
    workers = max(1, min(workers, total // 1500 or 1))
    edges = [round(k * total / workers) for k in range(workers + 1)]
    jobs = [(video, {str(k): v for k, v in spots.items()}, n_switches, edges[k], edges[k + 1]) for k in range(workers)]
    if workers == 1:
        parts = [_signal_part(jobs[0])]
    else:
        with mproc.get_context('spawn').Pool(workers) as pool:
            res = pool.map_async(_signal_part, jobs)
            t0 = time.time()
            while not res.ready():
                res.wait(1.0)
                if should_stop and should_stop():
                    pool.terminate()
                    return None
                if progress:
                    progress(min(0.99, (time.time() - t0) / max(1.0, total / 60 / workers)))
            parts = res.get()
    fps = vs.VideoSource(video, hardware=False).get(cv2.CAP_PROP_FPS) or 50.0
    for k in range(len(parts)):                       # a part read out of place (a decode / disk error after its
        for _try in range(2):                         # jump into the video) is measured again
            if part_ok(parts[k][0], parts[k - 1][0] if k else None, fps, edges[k]):
                break
            if should_stop and should_stop():
                return None
            parts[k] = _signal_part(jobs[k])
        else:
            raise ValueError(f'{os.path.basename(video)}: frames {edges[k]}-{edges[k + 1]} could not be read in '
                             'order (the video file or disk gave read errors) - check the video and run again.')
    times = np.concatenate([p[0] for p in parts])
    sig = np.concatenate([p[1] for p in parts], axis=1)
    return times, sig


def part_ok(times, before, fps, start=0):
    """True if a part's frame times step by one frame all through and follow the part before it (times of its
    frames, ms). A part that jumped (read out of place) is not."""
    t = np.asarray(times, float)
    if not len(t):
        return False
    step = 1000.0 / fps
    if len(t) > 1 and np.any(np.abs(np.diff(t) - step) > 0.5 * step):
        return False
    if before is None or not len(before):
        return True                                   # the first part: nothing before it to follow
    return abs(t[0] - (before[-1] + step)) <= 0.5 * step


def spot_seen(row, jump):
    """True if a switch's measured LED signal (one row of led_signal) shows its light: its top values rise above
    its median by at least SIGNAL_SHARE of the jump learned for that spot."""
    x = np.asarray(row, float)
    x = x[np.isfinite(x)]
    if not len(x) or not jump:
        return False
    return float(np.percentile(x, 99.5) - np.median(x)) >= SIGNAL_SHARE * float(jump)


EVENT_SHARE = 0.9        # a spot learned from known light-ons must show the light at this share of them


def event_share(row, on_frames, fps, jump):
    """The share of known light-ons (this camera's frames) at which a spot's signal rises by at least
    SIGNAL_SHARE of its jump (ON_MS after the light came on, against OFF_MS before). None if there are none."""
    row = np.asarray(row, float)
    on_k = [max(1, int(round(ms * fps / 1000))) for ms in ON_MS]
    off_k = -int(round(OFF_MS * fps / 1000))
    seen = []
    for f in on_frames:
        if f + off_k < 0 or f + max(on_k) >= len(row):
            continue
        rise = np.nanmean(row[[f + k for k in on_k]]) - row[f + off_k]
        if np.isfinite(rise):
            seen.append(rise >= SIGNAL_SHARE * float(jump))
    return float(np.mean(seen)) if seen else None


EVENT_GROUP_MIN = 5       # parts with fewer known light-ons than this are not judged on their own


def check_events(spots, signal, on_frames, fps):
    """Drop the spots that miss too many of the known light-ons (event_share < EVENT_SHARE: hidden by the hand /
    foot at times, or not the LED). on_frames: {switch: [frames]} or {switch: {part: [frames]}} - then the spot
    must show the lights in every part (a foot that hides the LED in one condition only must not lose its
    lights). Changes spots and signal in place (dropped: None and NaN). Returns {switch: worst share}."""
    dropped = {}
    for s, frames in on_frames.items():
        sp = spots.get(s)
        if not sp:
            continue
        groups = frames if isinstance(frames, dict) else {'': frames}
        shares = [event_share(signal[int(s) - 1], fr, fps, sp.get('jump')) for fr in groups.values()
                  if len(groups) == 1 or len(fr) >= EVENT_GROUP_MIN]
        shares = [x for x in shares if x is not None]
        share = min(shares) if shares else None
        if share is not None and share < EVENT_SHARE:
            spots[s] = None
            signal[int(s) - 1] = np.nan
            dropped[int(s)] = share
    return dropped


def check_spots(spots, signal):
    """Drop the learned spots whose measured signal does not show the light (spot_seen). Changes spots and
    signal in place (dropped: None and NaN). Returns the dropped switches."""
    dropped = []
    for s, sp in spots.items():
        if sp and not spot_seen(signal[int(s) - 1], sp.get('jump')):
            spots[s] = None
            signal[int(s) - 1] = np.nan
            dropped.append(int(s))
    return sorted(dropped)


def leds_path(video, out_dir):
    """The file of a video's learned LED pixels and signal: <out_dir>/<video name>_leds.npz."""
    return os.path.join(out_dir, os.path.splitext(os.path.basename(video))[0] + '_leds.npz')


def save_leds(video, out_dir, boxes, spots, times, signal):
    np.savez_compressed(leds_path(video, out_dir), times=times, signal=signal,
                        meta=json.dumps(dict(boxes=boxes, video_size=vs.total_size(video),
                                             spots={str(k): v for k, v in spots.items()})))


def load_leds(video, out_dir, boxes):
    """(times, signal, spots) of a video, or None if missing or made for other switch boxes / another video."""
    path = leds_path(video, out_dir)
    if not os.path.exists(path):
        return None
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d['meta']))
    if meta.get('video_size') != vs.total_size(video) or \
            np.shape(meta['boxes']) != np.shape(boxes) or not np.allclose(meta['boxes'], boxes):
        return None
    return d['times'], d['signal'], {int(k): v for k, v in meta['spots'].items()}


def spike_onsets(light, fps, n=LEARN_EVENTS):
    """Where the first light measure jumps up sharply (its strongest n jumps), as frames. Used to learn the LED
    pixels when the first measure finds no whole light events - e.g. with a white balance that makes the LEDs look
    orange, its pink test passes only for a frame or two as each light comes on. Each camera on its own (no sync
    needed); learn_spots' consistency test leaves out the jumps that were not that LED."""
    x = np.asarray(light, float)
    step, half = max(1, int(fps // 10)), int(2 * fps)
    coarse = x[::step]
    k = max(1, half // step)
    base = np.array([np.median(coarse[max(0, i - k):i + k]) for i in range(len(coarse))]).repeat(step)[:len(x)]
    s = x - base
    mad = 1.4826 * np.median(np.abs(s - np.median(s))) + 1e-6
    thr = max(0.5 * np.percentile(s, 99.9), 8 * mad)
    up = np.nonzero((s[1:] > thr) & (s[:-1] <= thr))[0] + 1
    keep = []
    for u in up:
        if not keep or u - keep[-1] > 0.5 * fps:
            keep.append(int(u))
    early = keep[:3 * n]                 # the strongest among the first ones: only the start of the video is read
    top = sorted(early, key=lambda u: -s[u:u + 3].max())[:n]
    return sorted(top)
