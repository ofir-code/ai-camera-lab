"""The lab setup: cameras, table and switches that stay where they are, measured once and reused every session.

A day that came out well (both cameras calibrated with the board, all 5 switches, their LED pixels learned) is
saved as the lab setup (save_setup): the calibration, each camera's switch boxes, LED pixels, the participant area
(only a person whose hips are inside it is measured, so the experimenter is left out) and a picture of the room without the participant
area (the reference). The GoPros' serial numbers, frame size and frame rate are kept too.

Each new day of a participant that uses the setup starts with a check of each camera against its reference
(check_camera): the room's still parts (walls, floor, table, furniture) are matched between the reference and
this day's video.
  same     - moved at most STILL_PX pixels: everything is used as it is.
  shifted  - moved a little (up to SHIFT_MAX_PX, turned < ROT_MAX_DEG): the switches, LED pixels and
             participant area follow the shift, and the 3D model follows the camera's small turn (camera_turn);
             the day is marked: fix the mount if this keeps happening.
  moved    - moved more (or another camera / other settings): the day stops with a clear message - put the
             camera back, or record a new lab calibration (make_lab_setup). It is not calibrated on its own.

The lab's 3D model is made once from a recording for it (make_lab_setup: calibrate_cameras.calibrate_lab - each
camera's own lens, the board carried through the whole room). Such a setup has no switches yet: the first good
day adds them (save_setup keeps the setup's 3D model).
"""
import datetime
import json
import os
import re
import shutil

import cv2
import numpy as np

import video_source as vs

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SETUPS_DIR = os.path.join(PROJECT_DIR, 'lab_setups')
REF_WIDTH = 1920          # the reference picture's width (half of 4K: ~1 px of 4K accuracy)
REF_FRAMES = 12           # frames whose median makes the reference (people moving fade out)
REF_SPAN_S = (5.0, 180.0)  # ... taken between these seconds of the video
STILL_PX = 4.0            # moved at most this (pixels of the video) -> the same position
SHIFT_MAX_PX = 40.0       # moved at most this -> shifted (the setup follows)
ROT_MAX_DEG = 0.5         # ... and turned at most this
MIN_MATCHES = 25          # fewer matched room points -> can't tell (treated as moved)
ROI_PAD = 0.02            # the participant area left out of the reference, grown by this (people lean)


def setup_dir(name, root=None):
    return os.path.join(root or SETUPS_DIR, name)


def check_name(name):
    name = (name or '').strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_\- ]{0,40}', name):
        raise ValueError('A setup name has letters, numbers, spaces, - and _ (up to 40).')
    return name


def list_setups(root=None):
    """The saved setups' names, newest first."""
    root = root or SETUPS_DIR
    out = []
    for name in os.listdir(root) if os.path.isdir(root) else []:
        path = os.path.join(root, name, 'setup.json')
        if os.path.exists(path):
            out.append((os.path.getmtime(path), name))
    return [n for _, n in sorted(out, reverse=True)]


def load_setup(name, root=None):
    """The setup dict (setup.json) with 'folder' added. Raises FileNotFoundError."""
    folder = setup_dir(name, root)
    with open(os.path.join(folder, 'setup.json')) as f:
        s = json.load(f)
    s['folder'] = folder
    return s


# -----------------------------
# The reference picture
# -----------------------------
def _frames_at(video, times_s):
    src = vs.VideoSource(video, hardware=False)
    fps = src.get(cv2.CAP_PROP_FPS) or 30.0
    total = src.total_frames
    out = []
    for t in times_s:
        f = int(min(total - 1, max(0, t * fps)))
        src.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = src.read()
        if ok:
            out.append(frame)
    src.release()
    return out


def still_mask(size, roi, scale):
    """255 where the room is still (outside the participant area), 0 inside it. size: (w, h) of the reference."""
    w, h = size
    mask = np.full((h, w), 255, np.uint8)
    if roi:
        x0, y0, x1, y1 = roi
        x0, y0 = max(0.0, x0 - ROI_PAD), max(0.0, y0 - ROI_PAD)
        x1, y1 = min(1.0, x1 + ROI_PAD), min(1.0, y1 + ROI_PAD)
        mask[int(y0 * h):int(np.ceil(y1 * h)), int(x0 * w):int(np.ceil(x1 * w))] = 0
    return mask


def reference_picture(video, roi=None, span_s=REF_SPAN_S, n=REF_FRAMES):
    """A grey picture of the room (median of n frames, REF_WIDTH wide) and its still-parts mask.
    Returns (picture, mask, scale = reference px per video px)."""
    src = vs.VideoSource(video, hardware=False)
    fps = src.get(cv2.CAP_PROP_FPS) or 30.0
    dur = src.total_frames / fps
    src.release()
    a, b = span_s
    b = min(b, max(a + 1.0, dur - 1.0))
    a = min(a, max(0.0, b - 1.0))
    frames = _frames_at(video, np.linspace(a, b, n))
    if not frames:
        raise ValueError(f"Can't read {video}")
    h, w = frames[0].shape[:2]
    scale = REF_WIDTH / w if w > REF_WIDTH else 1.0
    grey = [cv2.cvtColor(cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            for f in frames]
    pic = np.median(np.stack(grey), axis=0).astype(np.uint8)
    return pic, still_mask((pic.shape[1], pic.shape[0]), roi, scale), scale


def measure_move(ref, ref_mask, pic, pic_mask):
    """How the camera moved between two pictures of the room: matched still points (ORB) -> a turn + shift
    (+ zoom) that fits most of them. Returns dict(dx, dy in picture px, angle degrees, zoom, matches) or None."""
    orb = cv2.ORB_create(4000)
    ka, da = orb.detectAndCompute(ref, ref_mask)
    kb, db = orb.detectAndCompute(pic, pic_mask)
    if da is None or db is None or len(ka) < MIN_MATCHES or len(kb) < MIN_MATCHES:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(matches) < MIN_MATCHES:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=5000,
                                         confidence=0.999)
    if M is None or inl is None or int(inl.sum()) < MIN_MATCHES:
        return None
    zoom = float(np.hypot(M[0, 0], M[1, 0]))
    angle = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    # the shift where the picture's middle went (the turn is about the picture's corner in M)
    c = np.array([ref.shape[1] / 2, ref.shape[0] / 2])
    moved = M[:, :2] @ c + M[:, 2]
    dx, dy = moved - c
    return dict(dx=float(dx), dy=float(dy), angle=angle, zoom=zoom, matches=int(inl.sum()))


# -----------------------------
# Saving a setup
# -----------------------------
def save_setup(st, name, roi=None, root=None, results_dir=None, notes=''):
    """Save a finished day as the lab setup `name` (replaces a setup of that name). The day needs its board
    calibration, both cameras' switch boxes and their learned LED pixels. roi: {camera: participant area}
    (None = the day's own, else learned from the day: session_analysis.suggest_roi). Returns the setup dict."""
    import calibrate_cameras as cc
    import led_spots as ls
    import pipeline as pl
    import session_analysis as sa
    name = check_name(name)
    if not st.get('cam_b'):
        raise ValueError('A lab setup needs two cameras.')
    cal = st.get('calibration')
    if not cal or not os.path.exists(cal):
        raise ValueError('This day has no calibration - run its Calibration step with the board first.')
    with open(cal) as f:
        meta = json.load(f)
    if not pl.calibration_ok(meta):
        raise ValueError('The calibration of this day is not good enough for a lab setup.')
    cc.load_cameras(cal)
    day = pl.day_dir(st['subject'], st['session'], results_dir)
    rois = {c: st.get(f'roi_{c}') for c in 'ab'}
    if roi is None and not all(rois.values()):
        s = sa.Session(st)
        s.analyze()
        learned = sa.suggest_roi(s)
        rois = {c: rois[c] or learned.get(c) for c in 'ab'}
    elif roi is not None:
        rois = {c: roi.get(c) for c in 'ab'}
    folder = setup_dir(name, root)
    tmp = folder + '.saving'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    cams = {}
    for c in 'ab':
        video, boxes = st[f'cam_{c}'], st.get(f'boxes_{c}')
        if not boxes:
            raise ValueError(f'Camera {c.upper()} has no switches.')
        leds = ls.load_leds(video, day, boxes)
        spots = {}
        if leds is not None:
            _, sig, sp = leds
            spots = {str(k): v for k, v in sp.items() if v and ls.spot_seen(sig[k - 1], v.get('jump'))}
        pic, mask, scale = reference_picture(video, rois[c])
        cv2.imwrite(os.path.join(tmp, f'reference_{c}.png'), pic)
        cv2.imwrite(os.path.join(tmp, f'still_{c}.png'), mask)
        src = vs.VideoSource(video, hardware=False)
        w, h = int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(src.get(cv2.CAP_PROP_FPS) or 0)
        src.release()
        cams[c] = dict(serial=vs.camera_serial(video), size=[w, h], fps=round(fps, 3), boxes=boxes, roi=rois[c],
                       leds=spots, lamp={str(k): v for k, v in ((st.get('lamp') or {}).get(c) or {}).items() if v},
                       ref_scale=scale, video=os.path.basename(video), settings=vs.gopro_settings(video))
    shutil.copy(cal, os.path.join(tmp, 'calibration.json'))
    setup = dict(name=name, created=datetime.datetime.now().isoformat(timespec='seconds'),
                 made_from=f"{st['subject']} / {st['session']}", square_mm=st.get('square_mm'),
                 pose_model=st.get('pose_model'), distance_cm=meta.get('distance_cm'), notes=notes, cameras=cams)
    if st.get('reach_cm'):
        setup['reach_cm'] = st['reach_cm']
    try:                                    # the lab calibration's report stays with its 3D model
        before = load_setup(name, root)
        if before.get('calibration') and st.get('calibration_source') == 'setup' and st.get('setup') == name:
            setup['calibration'] = before['calibration']
            if before.get('buttons_cm') and setup.get('reach_cm'):
                setup['buttons_cm'] = before['buttons_cm']
    except (FileNotFoundError, ValueError, KeyError):
        pass
    with open(os.path.join(tmp, 'setup.json'), 'w') as f:
        json.dump(setup, f, indent=1)
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(tmp, folder)
    setup['folder'] = folder
    return setup


# -----------------------------
# Using a setup on a new day
# -----------------------------
def make_lab_setup(name, video_a, video_b, square_mm=None, progress=None, should_stop=None, root=None, notes='',
                   start_s=0.0, seconds=None):
    """A new lab setup from a board recording made for it (both cameras at their fixed places): the 3D model
    (calibrate_cameras.calibrate_lab), the cameras' serial numbers, settings and pictures of the room. The
    switches, participant area and LED pixels come later, from the first good day (save_setup). Returns
    (setup dict, calibration result). Raises ValueError if the recording can't make a usable model."""
    import calibrate_cameras as cc
    import pipeline as pl
    import timecode
    name = check_name(name)
    square_mm = float(square_mm or cc.BOARD_SQUARE_MM)
    try:
        offset_s = timecode.timecode_offset(video_a, video_b)[0]
    except Exception as e:  # noqa: BLE001 - no timecode: the cameras can't be paired in time
        raise ValueError(f'The two videos have no usable timecodes ({e}) - record with both GoPros synced.') from e
    res = cc.calibrate_lab(video_a, video_b, offset_s, square_mm, progress=progress, should_stop=should_stop,
                           start_s=start_s, seconds=seconds)
    if res is None:
        return None, None
    if not pl.calibration_ok(res):
        raise ValueError('The 3D model from this recording is not usable:\n' + cc.board_report(res))
    folder = setup_dir(name, root)
    tmp = folder + '.saving'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    cc.save_board_calibration(os.path.join(tmp, 'calibration.json'), res, video_a, video_b)
    cams = {}
    for c, video in (('a', video_a), ('b', video_b)):
        pic, mask, scale = reference_picture(video, None, span_s=(5.0, 300.0), n=24)
        cv2.imwrite(os.path.join(tmp, f'reference_{c}.png'), pic)
        cv2.imwrite(os.path.join(tmp, f'still_{c}.png'), mask)
        src = vs.VideoSource(video, hardware=False)
        w, h = int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(src.get(cv2.CAP_PROP_FPS) or 0)
        src.release()
        cams[c] = dict(serial=vs.camera_serial(video), size=[w, h], fps=round(fps, 3), settings=vs.gopro_settings(video),
                       boxes=None, roi=None, leds={}, lamp={}, ref_scale=scale, video=os.path.basename(video))
    setup = dict(name=name, created=datetime.datetime.now().isoformat(timespec='seconds'),
                 made_from=f'lab calibration: {os.path.basename(video_a)} / {os.path.basename(video_b)}',
                 square_mm=square_mm, distance_cm=res['distance_cm'], notes=notes, cameras=cams,
                 calibration=dict(method=res['method'], ok=res['ok'], warnings=res['warnings'],
                                  report=cc.board_report(res)))
    with open(os.path.join(tmp, 'setup.json'), 'w') as f:
        json.dump(setup, f, indent=1)
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(tmp, folder)
    setup['folder'] = folder
    return setup, res


def add_lamp(name, videos, root=None, progress=None, should_stop=None):
    """Teach a setup its lamp house from a recording in which the lights run. videos: {'a': path, 'b': path} (one
    camera is enough, both are better: each backs the other up). Returns {camera: 'found' or why not}; at least one
    camera must find it (ValueError)."""
    import lamp_house
    setup = load_setup(name, root)
    out, found = {}, {}
    for i, (c, video) in enumerate(videos.items()):
        chk = check_camera(setup, c, video)
        if chk['state'] == 'moved':
            out[c] = chk['text']
            continue
        try:
            spots = lamp_house.find_lamp(video, progress=(lambda f, i=i: progress((i + f) / len(videos),
                                         f'camera {c.upper()}: looking for the lamp house')) if progress else None,
                                         should_stop=should_stop)
        except ValueError as e:
            out[c] = str(e)
            continue
        if spots is None:
            return None
        w, h = setup['cameras'][c]['size']
        spots = move_spots(spots, chk, w, h, back=True)        # to where the setup has the camera
        found[c] = {str(k): v for k, v in spots.items()}
        out[c] = 'found'
    if not found:
        raise ValueError('The lamp house was not found:\n  ' + '\n  '.join(out.values()))
    edit_setup(name, lambda s: [s['cameras'][c].update(lamp=v) for c, v in found.items()], root)
    return out


BUTTON_REACH_CM = 6.0    # with the switch position on the button's face: the hand reached it this near. In 6 sessions of
                         # Nov 2026 with a sound 3D model the closest hand point was 2.4-3.4 cm (median) from the face
                         # as the light went off, 3.5-8 cm in 9 of 10 presses
BUTTON_AGREE_PX = 5.0    # the two cameras' places of a button may disagree by this much


def set_buttons(name, places, box_px=60.0, root=None):
    """Fixed switch positions, on the buttons themselves. places: {'a': [(x, y)] x 5, 'b': ...} - the middle of each
    button's face (the side that is pressed) in each camera's picture (video px, switch 1-5). Each becomes a small
    switch box around that point, so its 3D position (from both cameras) is the button's face. Raises ValueError if
    the two cameras' places don't meet in 3D. Returns the 3D positions (cm, camera A's axes)."""
    import calibrate_cameras as cc
    setup = load_setup(name, root)
    (ca, cb), _ = cc.load_cameras(os.path.join(setup['folder'], 'calibration.json'))
    pa, pb = np.float64(places['a']), np.float64(places['b'])
    X = cc.triangulate_px(pa, pb, ca['K'], cb['K'], cb['R'], cb['t'], ca['dist'], cb['dist'])
    qa = cc.project(X, ca['K'], ca['dist'], np.eye(3), np.zeros(3))
    qb = cc.project(X, cb['K'], cb['dist'], cb['R'], cb['t'])
    off = np.maximum(np.linalg.norm(qa - pa, axis=1), np.linalg.norm(qb - pb, axis=1))
    if off.max() > BUTTON_AGREE_PX:
        raise ValueError(f'The two cameras do not agree on where button(s) {", ".join(str(i + 1) for i in np.nonzero(off > BUTTON_AGREE_PX)[0])} '
                         f'are ({off.max():.0f} px) - mark the same point of the button in both pictures.')

    def change(s):
        for c, q in (('a', qa), ('b', qb)):
            w, h = s['cameras'][c]['size']
            r = box_px / 2
            s['cameras'][c]['boxes'] = [[round((x - r) / w, 5), round((y - r) / h, 5), round((x + r) / w, 5),
                                         round((y + r) / h, 5)] for x, y in q]
        s['buttons_cm'], s['reach_cm'] = np.round(X, 2).tolist(), BUTTON_REACH_CM
    edit_setup(name, change, root)
    return X


def edit_setup(name, change, root=None):
    """Change a saved setup in place (change: a function that edits the setup dict)."""
    path = os.path.join(setup_dir(name, root), 'setup.json')
    with open(path) as f:
        setup = json.load(f)
    change(setup)
    with open(path + '.tmp', 'w') as f:
        json.dump(setup, f, indent=1)
    os.replace(path + '.tmp', path)
    return setup


def camera_turn(dx, dy, angle_deg, K):
    """The small turn of a fixed camera (3 x 3 rotation, today's camera axes from the setup's) that moves the
    picture's middle by (dx, dy) video px and turns the picture by angle_deg: tilting moves the picture up /
    down by f * tan(angle), panning sideways, and turning about the lens axis turns the picture."""
    K = np.asarray(K, float)
    tilt = -np.arctan2(dy, K[1, 1])
    pan = np.arctan2(dx, K[0, 0])
    return cv2.Rodrigues(np.array([tilt, pan, np.radians(angle_deg)], float))[0]


def turned_calibration(cal_path, out_path, turns):
    """Copy a calibration file with the cameras' small turns applied (turns: {'a': R or None, 'b': R or None}).
    A point X in camera A's axes is at R X + t in camera B's: after A turns by Ta and B by Tb, it is
    Tb R Ta^T X' + Tb t. Returns the new (R, t)."""
    with open(cal_path) as f:
        d = json.load(f)
    Ta = np.asarray(turns.get('a') if turns.get('a') is not None else np.eye(3))
    Tb = np.asarray(turns.get('b') if turns.get('b') is not None else np.eye(3))
    R, t = np.array(d['camera_b']['R']), np.array(d['camera_b']['t'])
    R2, t2 = Tb @ R @ Ta.T, Tb @ t
    d['camera_b']['R'], d['camera_b']['t'] = R2.tolist(), t2.tolist()
    d['turned'] = {c: np.degrees(np.arccos(np.clip((np.trace(np.asarray(T)) - 1) / 2, -1, 1))).round(3)
                   for c, T in (('a', Ta), ('b', Tb))}
    with open(out_path, 'w') as f:
        json.dump(d, f, indent=2)
    return R2, t2


def check_camera(setup, c, video):
    """Has camera c moved since the setup was made? Returns dict(state 'same' | 'shifted' | 'moved', dx, dy
    (video px), angle, text)."""
    cam = setup['cameras'][c]
    name = f'Camera {c.upper()}'
    serial = vs.camera_serial(video)
    if cam.get('serial') and serial and serial != cam['serial']:
        other = [k for k, v in setup['cameras'].items() if k != c and v.get('serial') == serial]
        hint = (f' It is the setup\'s camera {other[0].upper()} - swap the cameras (Videos page).' if other else '')
        return dict(state='moved', text=f'{name}: another GoPro ({serial}) than in the setup ({cam["serial"]}).{hint}')
    src = vs.VideoSource(video, hardware=False)
    w, h = int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(src.get(cv2.CAP_PROP_FPS) or 0)
    src.release()
    if [w, h] != list(cam['size']):
        return dict(state='moved', text=f'{name}: the video is {w}x{h}, the setup {cam["size"][0]}x{cam["size"][1]} '
                                        '- set the camera back to the setup\'s resolution / lens.')
    want, have = cam.get('settings') or {}, vs.gopro_settings(video)
    for key, label in (('stabilization', 'stabilization'), ('lens', 'lens'), ('fov_deg', 'field of view')):
        if key in want and key in have and want[key] != have[key]:
            return dict(state='moved', text=f'{name}: {label} is {have[key]} but the lab calibration was made with '
                                            f'{want[key]} - set the camera back (the 3D model only fits those '
                                            'settings).')
    notes = []
    if cam.get('fps') and abs(fps - cam['fps']) > 0.5:
        notes.append(f'{fps:.0f} fps instead of the setup\'s {cam["fps"]:.0f}')
    ref = cv2.imread(os.path.join(setup['folder'], f'reference_{c}.png'), cv2.IMREAD_GRAYSCALE)
    ref_mask = cv2.imread(os.path.join(setup['folder'], f'still_{c}.png'), cv2.IMREAD_GRAYSCALE)
    pic, mask, scale = reference_picture(video, cam.get('roi'))
    mv = measure_move(ref, ref_mask, pic, mask)
    if mv is None:
        return dict(state='moved', text=f'{name}: could not match the room with the setup\'s picture (moved a lot, '
                                        'or the lights / view changed).')
    dx, dy = mv['dx'] / scale, mv['dy'] / scale
    shift = float(np.hypot(dx, dy))
    out = dict(dx=round(dx, 1), dy=round(dy, 1), angle=round(mv['angle'], 2), zoom=round(mv['zoom'], 4),
               matches=mv['matches'])
    where = f'{shift:.0f} px ({dx:+.0f}, {dy:+.0f}), turned {mv["angle"]:+.2f}°'
    extra = f' Note: {"; ".join(notes)}.' if notes else ''
    if abs(mv['zoom'] - 1) > 0.01:
        out.update(state='moved', text=f'{name}: the picture is {100 * (mv["zoom"] - 1):+.1f}% larger than in the '
                                       f'setup (zoom / lens / distance changed).{extra}')
    elif shift <= STILL_PX and abs(mv['angle']) <= ROT_MAX_DEG / 2:
        out.update(state='same', text=f'{name}: where the setup has it (moved {shift:.1f} px).{extra}')
    elif shift <= SHIFT_MAX_PX and abs(mv['angle']) <= ROT_MAX_DEG:
        out.update(state='shifted', text=f'{name}: moved a little since the setup ({where}) - the switches and LED '
                                         f'pixels follow it.{extra}')
    else:
        out.update(state='moved', text=f'{name}: moved since the setup ({where}).{extra}')
    return out


def move_at(chk, x, y, w, h, back=False):
    """How far a point of the setup's picture (video px) moved in today's picture, from check_camera's result: its
    dx, dy are the move of the picture's middle; away from it the turn and zoom add to that (0.4 degrees is 6 px at
    800 px from the middle - more than an LED's size). back: from today's picture to the setup's."""
    a, z = np.radians(chk.get('angle') or 0.0), chk.get('zoom') or 1.0
    M = z * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    mid, d, p = np.array([w / 2, h / 2]), np.array([chk.get('dx') or 0.0, chk.get('dy') or 0.0]), np.array([x, y], float)
    q = np.linalg.solve(M, p - mid - d) + mid if back else M @ (p - mid) + mid + d
    return float(q[0] - x), float(q[1] - y)


def move_box(box, chk, w, h):
    """A box (fractions of the picture) moved with its own place in the picture (move_at)."""
    return shift_box(box, *move_at(chk, (box[0] + box[2]) / 2 * w, (box[1] + box[3]) / 2 * h, w, h), w, h)


def move_spots(spots, chk, w, h, back=False):
    """LED spots, each moved with its own place in the picture (move_at, shift_spots)."""
    out = {}
    for k, sp in (spots or {}).items():
        if sp:
            x0, y0, x1, y1 = sp['area']
            out.update(shift_spots({k: sp}, *move_at(chk, (x0 + x1) / 2, (y0 + y1) / 2, w, h, back), w, h))
    return out


def shift_box(box, dx, dy, w, h):
    x0, y0, x1, y1 = box
    return [round(x0 + dx / w, 5), round(y0 + dy / h, 5), round(x1 + dx / w, 5), round(y1 + dy / h, 5)]


def shift_spots(spots, dx, dy, w, h):
    """LED spots moved by whole pixels (their area; the pixels inside it stay). Spots pushed off the picture are
    dropped."""
    out = {}
    ix, iy = int(round(dx)), int(round(dy))
    for k, sp in spots.items():
        if not sp:
            continue
        x0, y0, x1, y1 = sp['area']
        if x0 + ix < 0 or y0 + iy < 0 or x1 + ix > w or y1 + iy > h:
            continue
        out[int(k)] = dict(sp, area=[x0 + ix, y0 + iy, x1 + ix, y1 + iy])
    return out


def apply_setup(st, results_dir=None, root=None):
    """Check both cameras against the day's setup (st['setup']) and use what fits: the calibration (copied into
    the day as cameras_setup.json), each camera's switch boxes, participant area and LED pixels (shifted if the
    camera moved a little). A camera that moved keeps its own steps (st['setup_cameras'] lists the cameras that use
    the setup). Returns (status 'ok' | 'warn' | 'moved', detail lines)."""
    import pipeline as pl
    setup = load_setup(st['setup'], root)
    lines, states, shifts = [], {}, {}
    st['setup_cameras'], st['setup_spots'] = [], {}
    lamp = {}
    for c in pl.cameras_of(st):
        if c not in setup['cameras']:
            continue
        chk = check_camera(setup, c, st[f'cam_{c}'])
        states[c] = chk['state']
        lines.append(chk['text'])
        if chk['state'] == 'moved':
            continue
        cam = setup['cameras'][c]
        w, h = cam['size']
        dx, dy = (chk['dx'], chk['dy']) if chk['state'] == 'shifted' else (0.0, 0.0)
        if chk['state'] == 'shifted':
            shifts[c] = (dx, dy, chk.get('angle', 0.0))
        if cam.get('lamp'):
            lamp[c] = {str(k): v for k, v in move_spots(cam['lamp'], chk, w, h).items()}
        if not cam.get('boxes'):                 # a setup made from the lab calibration only: no switches yet
            continue
        moved = chk if chk['state'] == 'shifted' else {}
        st[f'boxes_{c}'] = [move_box(b, moved, w, h) for b in cam['boxes']]
        st[f'roi_{c}'] = shift_box(cam['roi'], dx, dy, w, h) if cam.get('roi') else None
        st['setup_spots'][c] = {str(k): v for k, v in move_spots(cam.get('leds'), moved, w, h).items()}
        st['setup_cameras'].append(c)
    st['setup_check'] = dict(states=states, lines=lines)
    if setup.get('reach_cm') and set(st['setup_cameras']) >= set(pl.cameras_of(st)):
        st['reach_cm'] = setup['reach_cm']       # the boxes sit on the buttons themselves
    else:
        st.pop('reach_cm', None)
    st['lamp'] = lamp                            # the lights come from the lamp house, if the setup has one
    if lamp:
        lines.append('The lights are read from the lamp house (camera ' + ' and '.join(c.upper() for c in sorted(lamp)) + ').')
    if 'moved' in states.values() or len(states) < 2:
        return 'moved', lines
    path = os.path.join(pl.day_dir(st['subject'], st['session'], results_dir), 'cameras_setup.json')
    cal = os.path.join(setup['folder'], 'calibration.json')
    if shifts:
        import calibrate_cameras as cc
        cams, _ = cc.load_cameras(cal)
        turns = {c: camera_turn(dx, dy, ang, cams['ab'.index(c)]['K']) for c, (dx, dy, ang) in shifts.items()}
        turned_calibration(cal, path, turns)
        lines.append('The 3D model follows the small turn of camera(s) ' + ', '.join(c.upper() for c in sorted(turns))
                     + '.')
    else:
        shutil.copy(cal, path)
    st['calibration'] = path
    return ('warn' if 'shifted' in states.values() else 'ok'), lines
