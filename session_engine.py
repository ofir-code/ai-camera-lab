"""One pass over a session video: everything the analysis needs, per frame, saved to a cache.

For every frame: MediaPipe pose (33 points: x, y px, visibility), the camera movement (first frame -> this
frame), each switch's light level and, per switch, the distance of the closest hand / foot point to the
switch box (in box sizes, <= 0 = inside). The analysis (experiment_design.py, trial_measures.py) then runs in
seconds and can be re-run with other settings.

Speed: on a Mac the video is decoded by the hardware decoder (AVFoundation: ~5 ms per 4K frame instead of
~55 ms); MediaPipe Pose (~25 ms per frame) then runs in several worker processes at the same time, each on its
own part of the video. Parts are cut by time (AVFoundation can't jump to an exact frame number): a worker
jumps 1 s before its part and skips frames until its first timestamp, so the parts join without gaps.

Cache: <output folder>/<video name>_session.npz (re-used if the video and the switch boxes didn't change).
"""
import json
import multiprocessing as mproc
import os
import queue
import threading
import time

import cv2
import numpy as np

import extract_kinematics as ek
import video_source as vs

POSE_MODELS = {'full': 1, 'heavy': 2}   # MediaPipe Pose model_complexity: heavy is ~3x slower, steadier
MP_MAX_SIDE = 1280        # frames are shrunk to this before MediaPipe (its models work on ~256 px crops)
MOTION_EVERY = 10         # camera movement is measured every 10th frame (it changes slowly)
POSE_MAX_FPS = 50         # MediaPipe runs at most this often: at 100 fps on every 2nd frame (the frames between are
                          # filled in from their neighbours); the lights are still measured on every frame
# Pose points that can touch a switch, both sides: wrists, pinky, index, thumb / ankles, heels, toes
TOUCH_POINTS = {limb: sorted(i for side in ('left', 'right') for i in ek.LIMBS[limb]['touch_points'][side])
                for limb in ('upper', 'lower')}


def open_video(path, threads=0):
    """The video (all its GoPro chapters) with the hardware decoder if it is on (video_source.hardware_decoding)
    - sequential reading; jumping is approximate with AVFoundation (see video_source.py)."""
    return vs.VideoSource(path, hardware=True, threads=threads)


def default_workers():
    """Worker processes: one per 2 logical CPUs (each runs MediaPipe and, beside it, the decoding of its part).
    LAB_WORKERS=<n> sets another number (e.g. fewer on a computer with little memory: ~0.5 GB per worker at 4K)."""
    env = os.environ.get('LAB_WORKERS', '').strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    return max(1, (os.cpu_count() or 2) // 2)


def decoder_threads(workers):
    """FFmpeg threads per worker: the CPUs shared out (OpenCV's default, one per CPU in every worker, makes the
    workers' decoders fight over the CPUs)."""
    return max(1, (os.cpu_count() or 2) // workers)


class _Prefetch:
    """Reads the frames of [t_start, t_end) in a thread beside MediaPipe (OpenCV releases Python's lock while
    decoding and resizing, so both run at the same time). Yields (time ms, full frame, RGB copy for MediaPipe)."""
    QUEUE = 3

    def __init__(self, cap, t_start, t_end, scale):
        """Start the reading thread right away.

        Inputs: cap - the open video; t_start, t_end - the part of the video to read (ms); scale - how much to
        shrink the copy given to MediaPipe (e.g. 0.5 = half size; 1 = full size).
        """
        self.cap, self.t_start, self.t_end, self.scale = cap, t_start, t_end, scale
        self.q = queue.Queue(self.QUEUE)
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _put(self, item):
        """Hand one item to the reading side, waiting while the queue is full. Gives up if close() was called.

        Input: item - a frame tuple, or None for "no more frames". Returns: True if handed over, False if stopped.
        """
        while not self.stop.is_set():
            try:
                self.q.put(item, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def _run(self):
        """The reading thread: read frames from t_start to t_end and queue them (time, frame, RGB copy).
        An error is kept in self.error and raised later on the reading side. Returns: nothing.
        """
        try:
            cap, t_start, t_end = self.cap, self.t_start, self.t_end
            skip = 3 if t_start > 1000 else 0      # timestamps right after a jump are not reliable
            while not self.stop.is_set():
                if not cap.grab():
                    break
                t = cap.get(cv2.CAP_PROP_POS_MSEC)
                if skip > 0:
                    skip -= 1
                    continue
                if t < t_start:
                    continue                       # before this part: no need to convert the frame
                if t >= t_end:
                    break
                ok, frame = cap.retrieve()
                if not ok:
                    break
                small = (cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
                         if self.scale < 1 else frame)
                if not self._put((t, frame, cv2.cvtColor(small, cv2.COLOR_BGR2RGB))):
                    return
        except Exception as e:   # handed to the reading side
            self.error = e
        self._put(None)

    def __iter__(self):
        """Loop over the frames: `for t_ms, frame, rgb in prefetch:`. Ends when the part is done; if reading
        failed, raises that error here.
        """
        while True:
            item = self.q.get()
            if item is None:
                if self.error is not None:
                    raise self.error
                return
            yield item

    def close(self):
        """Stop the reading thread and wait for it to finish (call this when done or cancelled)."""
        self.stop.set()
        self.thread.join()


def roi_pixels(roi, w, h):
    """The participant area (x0, y0, x1, y1 as fractions of the frame, or None) in whole pixels, or None."""
    if not roi:
        return None
    x0, y0, x1, y1 = [int(round(v * s)) for v, s in zip(roi, (w, h, w, h))]
    x0, x1 = sorted((max(0, min(w, x0)), max(0, min(w, x1))))
    y0, y1 = sorted((max(0, min(h, y0)), max(0, min(h, y1))))
    return (x0, y0, x1, y1) if x1 - x0 >= 32 and y1 - y0 >= 32 else None


def pose_input(frame, rgb_small, area):
    """The picture MediaPipe gets: the whole (shrunk) frame, or only the participant area cut from the full-size
    frame (so the person also gets more pixels), shrunk to MP_MAX_SIDE at most."""
    if area is None:
        return rgb_small
    x0, y0, x1, y1 = area
    crop = frame[y0:y1, x0:x1]
    sc = min(1.0, MP_MAX_SIDE / max(crop.shape[:2]))
    if sc < 1:
        crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def drop_outside(cache, area):
    """Leave out the frames where the person MediaPipe followed has the middle of the hips outside the participant
    area (x0, y0, x1, y1 as fractions): that is someone else (the experimenter), not the subject. Their body points
    become NaN and their touches none (inf), so they are neither measured nor drawn. MediaPipe still sees the whole
    picture (cutting the picture to the area cut off the subject's head when lying back, and lost the body).
    Changes the cache in place. Returns the number of frames left out."""
    if not area:
        return 0
    pose = np.array(cache['pose'], np.float32)
    w, h = cache['meta']['size']
    hx, hy = pose[:, [23, 24], 0].mean(axis=1) / w, pose[:, [23, 24], 1].mean(axis=1) / h
    x0, y0, x1, y1 = area
    out = np.isfinite(hx) & ~((hx >= x0) & (hx <= x1) & (hy >= y0) & (hy <= y1))
    if out.any():
        pose[out] = np.nan
        for k in ('touch_upper', 'touch_lower'):
            if k in cache:
                t = np.array(cache[k], np.float32)
                t[:, out] = np.inf
                cache[k] = t
        cache['pose'] = pose
    return int(out.sum())


def landmarks_to_pixels(landmarks, w, h, area=None):
    """MediaPipe's landmarks (x, y as fractions of the picture it got, visibility) -> 33 x 3: x, y in the whole
    frame's pixels and visibility."""
    x0, y0, x1, y1 = area if area is not None else (0, 0, w, h)
    return np.array([[x0 + lm.x * (x1 - x0), y0 + lm.y * (y1 - y0), lm.visibility] for lm in landmarks])


def cache_path(video_path, out_dir):
    """The file name of a video's cache (its per-frame data): <out_dir>/<video name>_session.npz.

    Inputs: video_path - the video; out_dir - the session folder. Returns: the cache file's path.
    """
    return os.path.join(out_dir, os.path.splitext(os.path.basename(video_path))[0] + '_session.npz')


def load_cache(video_path, out_dir, boxes=None, model=None, roi='any'):
    """The cached per-frame data, or None if missing/outdated (other video file, other switch boxes, or - when
    `model` is given - made with another pose model)."""
    path = cache_path(video_path, out_dir)
    if not os.path.exists(path) or not os.path.exists(video_path):
        return None
    d = dict(np.load(path, allow_pickle=False))
    meta = json.loads(str(d['meta']))
    if meta.get('video_size') != vs.total_size(video_path):
        return None
    if boxes is not None and (np.shape(meta['boxes']) != np.shape(boxes) or not np.allclose(meta['boxes'], boxes)):
        return None
    if model is not None and meta.get('pose_model', 'full') != model:
        return None
    if roi != 'any' and (meta.get('roi') or None) != (list(roi) if roi else None):
        return None
    if meta.get('pose_step', 1) != pose_step_of(meta.get('fps')):
        return None
    if not meta.get('complete'):   # older caches used a too strict test: check against the video's length
        src = vs.VideoSource(video_path, hardware=False)
        meta['complete'] = _complete(meta['frames'], src, meta['fps'])
    d['meta'] = meta
    return d


def _complete(frames, src, fps):
    """All frames there? (a chapter's frame count can be a little off: up to 1 s per chapter is allowed)"""
    return frames >= src.total_frames - max(2, fps) * len(src.paths)


def _process_range(job, stop=None):
    """Worker: frames [start, end) of the video -> per-frame arrays (saved to a temporary .npz). stop: a
    threading.Event that ends it early (the one-worker case runs in a thread; processes are terminated)."""
    import mediapipe as mp
    video_path, boxes, t_start, t_end, out_file, counter = job[:6]   # this part: frames with t_start <= ms < t_end
    threads = job[6] if len(job) > 6 else 0
    complexity = POSE_MODELS[job[7] if len(job) > 7 else 'full']
    roi = job[8] if len(job) > 8 else None
    pose_step = job[9] if len(job) > 9 else 1
    cap = open_video(video_path, threads)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, first = cap.read()
    camera = ek.CameraMotion(first)
    cap.release()
    cap = open_video(video_path, threads)
    if t_start > 1000:
        cap.set(cv2.CAP_PROP_POS_MSEC, t_start - 1000)
    scale = min(1.0, MP_MAX_SIDE / max(w, h))
    area = roi_pixels(roi, w, h)
    n_sw = len(boxes)
    light_corners, touch_corners, sizes = ek.switch_geometry(boxes, w, h)
    times, pose, motion, light, tu, tl, done = [], [], [], [], [], [], []
    frames = _Prefetch(cap, t_start, t_end, scale)
    try:
        with mp.solutions.pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5,
                                    model_complexity=complexity) as model:
            i = 0
            for t, frame, rgb in frames:
                if stop is not None and stop.is_set():
                    break
                times.append(t)
                if i % MOTION_EVERY == 0:
                    camera.update(frame)
                motion.append(camera.M.copy())
                if i % pose_step == 0:
                    rgb.flags.writeable = False
                    r = model.process(pose_input(frame, rgb, area))
                    p = (landmarks_to_pixels(r.pose_landmarks.landmark, w, h, area)
                         if r.pose_landmarks else np.full((33, 3), np.nan))
                else:
                    p = np.full((33, 3), np.nan)      # filled in from its neighbours after the pass
                pose.append(p)
                done.append(i % pose_step == 0)
                lv, du, dl = np.zeros(n_sw), np.full(n_sw, np.inf), np.full(n_sw, np.inf)
                pts = {k: [q for q in p[v, :2] if not np.isnan(q[0])] for k, v in TOUCH_POINTS.items()}
                for s in range(n_sw):
                    lv[s] = ek.light_energy(frame, camera.apply(light_corners[s]))
                    poly = camera.apply(touch_corners[s]).astype(np.float32)
                    du[s] = ek.touch_distance(poly, pts['upper'], sizes[s])
                    dl[s] = ek.touch_distance(poly, pts['lower'], sizes[s])
                light.append(lv)
                tu.append(du)
                tl.append(dl)
                i += 1
                if counter is not None and i % 15 == 0:
                    with counter.get_lock():
                        counter.value += 15
    finally:
        frames.close()
        cap.release()
    np.savez(out_file, times=np.array(times), pose=np.array(pose, np.float32).reshape(-1, 33, 3),
             motion=np.array(motion, np.float32).reshape(-1, 2, 3), light=np.array(light, np.float32).reshape(-1, n_sw),
             touch_upper=np.array(tu, np.float32).reshape(-1, n_sw), touch_lower=np.array(tl, np.float32).reshape(-1, n_sw),
             pose_done=np.array(done, bool), decoder=np.array(cap.decoder))
    return out_file


def pose_step_of(fps):
    """Every how many frames MediaPipe runs: 1 up to POSE_MAX_FPS, 2 at 100 fps."""
    return max(1, int(round((fps or 30.0) / POSE_MAX_FPS)))


def fill_skipped(pose, done):
    """Frames MediaPipe skipped (done False): x, y halfway between the frames before and after (where both were
    found), visibility the lower of the two. pose: (frames, 33, 3)."""
    pose = np.array(pose, np.float32)
    idx = np.nonzero(~np.asarray(done, bool))[0]
    idx = idx[(idx > 0) & (idx < len(pose) - 1)]
    if len(idx):
        a, b = pose[idx - 1], pose[idx + 1]
        pose[idx, :, :2] = (a[:, :, :2] + b[:, :, :2]) / 2
        pose[idx, :, 2] = np.minimum(a[:, :, 2], b[:, :, 2])
    return pose


def process_video(video_path, boxes, out_dir, progress=None, should_stop=None, workers=None, model='full',
                  roi=None):
    """Run the pass (in parallel parts) and save the cache. `progress(done_frames, total, seconds_left)` is
    called now and then; `should_stop()` -> True stops it (nothing is saved). model: 'full' or 'heavy'
    (POSE_MODELS). roi: the participant area [x0, y0, x1, y1] (fractions) - MediaPipe looks only there (so it
    can't jump to someone else in the picture); None = the whole frame. Returns the cache dict."""
    if model not in POSE_MODELS:
        raise ValueError(f'Unknown pose model {model!r} - use one of {list(POSE_MODELS)}')
    src = vs.VideoSource(video_path, hardware=False)    # all chapters of a GoPro clip
    total = src.total_frames
    fps = src.get(cv2.CAP_PROP_FPS) or 30.0
    size = [int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    workers = workers or default_workers()
    workers = max(1, min(workers, total // 300 or 1))   # parts of at least ~5 s
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    # Part boundaries in ms, half a frame before a frame's time (so each frame falls clearly in one part)
    edges = [-1e9] + [(k * total / workers - 0.5) / fps * 1000 for k in range(1, workers)] + [1e12]
    ctx = mproc.get_context('spawn')
    counter = ctx.Value('i', 0)
    parts = [os.path.join(out_dir, f'.{stem}_part{k}.npz') for k in range(workers)]
    threads = decoder_threads(workers)
    roi = [round(float(v), 4) for v in roi] if roi else None
    step = pose_step_of(fps)
    jobs = [(video_path, boxes, edges[k], edges[k + 1], parts[k], counter, threads, model, roi, step)
            for k in range(workers)]
    t0 = time.time()
    if workers == 1:
        stop_thread, errors = threading.Event(), []

        def run():
            """With one worker the work runs in a thread (not a separate process); an error is saved for the caller."""
            try:
                _process_range(jobs[0], stop_thread)
            except Exception as e:   # raised below, in the caller's thread
                errors.append(e)
        th = threading.Thread(target=run, daemon=True)
        th.start()
        alive = th.is_alive
        pool = None
    else:
        pool = ctx.Pool(workers, initializer=_init_worker, initargs=(counter,))
        res = pool.map_async(_range_with_counter, [j[:5] + (None,) + j[6:] for j in jobs])
        alive = lambda: not res.ready()
    stopped = False
    while alive():
        time.sleep(0.5)
        n = counter.value
        if progress:
            rate = n / max(time.time() - t0, 1e-6)
            progress(n, total, (total - n) / rate if rate > 0 else None)
        if should_stop and should_stop():
            stopped = True
            if pool is not None:
                pool.terminate()
            else:
                stop_thread.set()
            break
    if pool is not None:
        if not stopped:
            res.get()   # raises a worker's error, if any
        pool.close()
        pool.join()
    else:
        th.join()
        if errors and not stopped:
            raise errors[0]
    if stopped:
        for p in parts:
            if os.path.exists(p):
                os.remove(p)
        return None
    chunks = [dict(np.load(p)) for p in parts]
    for p in parts:
        os.remove(p)
    decoders = sorted({str(c.pop('decoder')) for c in chunks})
    d, seams = join_parts(chunks, fps)
    d['pose'] = fill_skipped(d['pose'], d.pop('pose_done')) if 'pose_done' in d else d['pose']
    d['light'], d['touch_upper'], d['touch_lower'] = d['light'].T, d['touch_upper'].T, d['touch_lower'].T
    meta = dict(video=os.path.abspath(video_path), video_size=vs.total_size(video_path), fps=fps, size=size,
                chapters=[os.path.basename(p) for p in src.paths],
                boxes=boxes, frames=len(d['times']), complete=_complete(len(d['times']), src, fps),
                seconds=round(time.time() - t0, 1), workers=workers, decoder='+'.join(decoders), seams=seams,
                pose_model=model, roi=roi, pose_step=step)
    np.savez_compressed(cache_path(video_path, out_dir), meta=json.dumps(meta), **d)
    d['meta'] = meta
    return d


def join_parts(chunks, fps):
    """The workers' parts -> one per-frame dict, checked where they meet: a frame the next part read again
    (a jump by time that landed too early and a timestamp off) is dropped; a gap (> 1.5 frames) is reported.
    Returns (data, seams): seams = [dict(ms, repeated, missing frames)] for the seams that were not clean."""
    seams = []
    for k in range(1, len(chunks)):
        prev = next((c['times'] for c in reversed(chunks[:k]) if len(c['times'])), None)
        cur = chunks[k]
        if prev is None or not len(cur['times']):
            continue
        last = prev[-1]
        repeated = int(np.sum(cur['times'] <= last + 0.25 * 1000 / fps))
        if repeated:
            chunks[k] = cur = {key: v[repeated:] for key, v in cur.items()}
        gap = (cur['times'][0] - last) * fps / 1000 - 1 if len(cur['times']) else 0
        if repeated or gap > 0.5:
            seams.append(dict(ms=round(float(last), 1), repeated=repeated, missing=int(round(max(0, gap)))))
    return {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}, seams


_counter = None


def _init_worker(counter):
    """Pool initializer: the shared frame counter (can't be passed through map's arguments)."""
    global _counter
    _counter = counter


def _range_with_counter(job):
    """Run one worker's part of the video (in a separate process), with the shared frame counter put back in.

    Input: job - the worker's job tuple (see process_video). Returns: what _process_range returns.
    """
    return _process_range(job[:5] + (_counter,) + job[6:])
