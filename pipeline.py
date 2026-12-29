"""The automatic steps of the Reaching Lab app - no window code, so it can run from the app, a queue, or a test.

A participant has a folder results/<id>/ with participant.json (design, settings, board square size) and one
folder per day: d1 (day 1) and d2 (re-test day). Each day folder holds session.json (see session_analysis.py)
plus the state of the steps below. Each day is 2 videos (camera A and B, GoPro chapters are followed
automatically) that cover the whole session.

Steps of a day, in order (STEPS):
  videos       find the GoPro chapters, check the camera settings, line up the 2 videos by their timecodes
               (one camera only / no timecode -> the day is analysed in 2D with the camera that has video)
  calibration  find the ChArUco board in both videos and compute where the cameras are (3D) - or use a file
  switches     find the 5 switches (their lights) in each video
  processing   MediaPipe + lights + touches on every frame (the slow step: about 1.5 x the video length)
  analysis     lights -> parts / blocks / sequences / trials synced with the design -> RT, MT and flags
  results      <id>_<day>_trials.csv, <id>_<day>_analysis.xlsx, and the all-participants Excel

Each step has a status (STATUS_*) with a message and details. Editing a step by hand (e.g. redrawing a switch
box, choosing another calibration file, changing the parts of the blocks) sets that step's result and marks
the steps that depend on it (DEPENDS) as to-do, so running the day again redoes only those.
"""
import json
import os
import shutil
import time
import traceback

import numpy as np
from dataclasses import asdict

import experiment_design as ed
import session_analysis as sa
import trial_measures as tm

DAYS = ('d1', 'd2')
DAY_NAMES = {'d1': 'Day 1', 'd2': 'Day 2 (re-test)'}
STEPS = ('videos', 'calibration', 'switches', 'processing', 'analysis', 'results')
STEP_NAMES = {'videos': 'Videos & sync', 'calibration': 'Calibration', 'switches': 'Switches',
              'processing': 'Processing', 'analysis': 'Blocks & trials', 'results': 'Results'}
# Steps that must be redone when a step changes
DEPENDS = {'videos': STEPS[1:], 'calibration': ('analysis', 'results'),
           'switches': ('processing', 'analysis', 'results'), 'processing': ('analysis', 'results'),
           'analysis': ('results',), 'results': ()}
STATUS_TODO, STATUS_RUNNING, STATUS_OK, STATUS_WARN, STATUS_ERROR, STATUS_SKIPPED = (
    'todo', 'running', 'ok', 'warn', 'error', 'skipped')
DONE = (STATUS_OK, STATUS_WARN, STATUS_SKIPPED)

# Where the automatic steps look (seconds into camera A's video)
# Where the board is looked for (start s, length s): it is filmed at the start, usually 20-40 s; a longer
# window may add moments where it lies on the table or is half covered, which spoil the fit - so several
# windows are tried and the one with the best check (steadiest squares) is kept
CALIB_WINDOWS = ((0.0, 40.0), (0.0, 90.0), (0.0, 180.0), (180.0, 240.0))
CALIB_GOOD_ENOUGH_SD_MM = 0.35    # a fit this good (squares' spread, mm) ends the search early
CALIB_PER_SECOND = 2.0
SWITCH_WINDOWS = ((0.0, 5.0), (5.0, 5.0))           # (from minute, for minutes): the first trials light them up

DESIGN_DEFAULT = dict(tested_side='right', contralateral=False, practice_limb='upper', practice_side='right',
                      familiarization='practice')     # familiarization with the practice limb, or 'test': tested arm
POSE_MODEL_DEFAULT = 'full'      # MediaPipe Pose model: 'full' or 'heavy' (~3x slower, steadier - see session_engine)


class Stopped(Exception):
    """The user stopped the run."""


# -----------------------------
# Participants
# -----------------------------
def participant_dir(pid, results_dir=None):
    """The folder of a participant: results/<id>."""
    return os.path.join(results_dir or sa.RESULTS_DIR, pid)


def check_id(pid):
    """A participant id must be usable as a folder name. Returns: the cleaned id. Raises ValueError if not."""
    pid = (pid or '').strip()
    if not pid or any(c in pid for c in '/\\:*?"<>|') or pid.startswith('.'):
        raise ValueError(f'"{pid}" can\'t be a participant id - use letters, digits, - or _ (e.g. S01).')
    return pid


def new_participant(pid, design=None, settings=None, square_mm=None, results_dir=None, pose_model=None, setup=None):
    """Create a participant (results/<id>/participant.json). Raises ValueError if the id is taken or not valid.

    Inputs: pid - the id (e.g. 'S01'); design - dict like DESIGN_DEFAULT; settings - experiment_design.Settings
    as a dict (None = the defaults); square_mm - the calibration board's square size (None = the standard board);
    setup - the lab setup its days use (lab_setup; None = each day is calibrated from its own videos).
    Returns: the participant dict.
    """
    import calibrate_cameras as cc
    pid = check_id(pid)
    if os.path.exists(os.path.join(participant_dir(pid, results_dir), 'participant.json')):
        raise ValueError(f'Participant {pid} already exists.')
    p = dict(id=pid, design=dict(DESIGN_DEFAULT, **(design or {})),
             settings=settings or asdict(ed.Settings()), square_mm=square_mm or cc.BOARD_SQUARE_MM,
             pose_model=pose_model or POSE_MODEL_DEFAULT, setup=setup or '', created=_now())
    save_participant(p, results_dir)
    return p


def save_participant(p, results_dir=None):
    """Write participant.json."""
    folder = participant_dir(p['id'], results_dir)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, 'participant.json'), 'w') as f:
        json.dump(p, f, indent=1)


def load_participant(pid, results_dir=None):
    """The participant dict. An older folder made by the earlier app (only <day>/session.json) gets one made from
    its sessions' design. Raises FileNotFoundError if there is neither."""
    folder = participant_dir(pid, results_dir)
    path = os.path.join(folder, 'participant.json')
    if os.path.exists(path):
        with open(path) as f:
            p = json.load(f)
        p['design'] = dict(DESIGN_DEFAULT, **p.get('design', {}))
        p.setdefault('settings', asdict(ed.Settings()))
        p.setdefault('square_mm', 38.0)
        p.setdefault('pose_model', 'full')
        p.setdefault('setup', '')
        p['id'] = pid
        return p
    for day in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if os.path.exists(os.path.join(folder, day, 'session.json')):
            st = sa.load_state(os.path.join(folder, day))
            d = {k: st['design'][k] for k in DESIGN_DEFAULT if k in st['design']}
            p = dict(id=pid, design=dict(DESIGN_DEFAULT, **d), settings=st['settings'], square_mm=38.0,
                     created=_now())
            save_participant(p, results_dir)
            return p
    raise FileNotFoundError(f'No participant {pid} in {os.path.dirname(folder)}.')


def list_participants(results_dir=None):
    """The ids of all participants in the results folder (folders with participant.json or a day's session.json)."""
    root = results_dir or sa.RESULTS_DIR
    out = []
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        folder = os.path.join(root, name)
        if not os.path.isdir(folder) or name.startswith('.'):
            continue
        if os.path.exists(os.path.join(folder, 'participant.json')) or any(
                os.path.exists(os.path.join(folder, d, 'session.json')) for d in os.listdir(folder)):
            out.append(name)
    return out


def update_participant(p, design=None, settings=None, square_mm=None, results_dir=None, pose_model=None, setup=None):
    """Change a participant's design / settings / board size; the days' steps that use them become to-do.

    Returns: the updated participant dict."""
    changed = set()
    if design is not None and dict(DESIGN_DEFAULT, **design) != p['design']:
        p['design'] = dict(DESIGN_DEFAULT, **design)
        changed.add('analysis')
    if settings is not None and settings != p['settings']:
        p['settings'] = settings
        changed.add('analysis')
    if square_mm is not None and abs(float(square_mm) - p['square_mm']) > 1e-9:
        p['square_mm'] = float(square_mm)
        changed.add('calibration')
    if pose_model is not None and pose_model != p.get('pose_model', 'full'):
        p['pose_model'] = pose_model
        changed.add('processing')
    new_setup = setup is not None and setup != p.get('setup', '')
    if new_setup:
        p['setup'] = setup
    save_participant(p, results_dir)
    for day in DAYS:
        if day_exists(p['id'], day, results_dir):
            st = load_day(p['id'], day, results_dir)
            if new_setup:
                st['setup'] = setup
                st['calibration_source'] = 'setup' if setup else 'auto'
                st.pop('setup_cameras', None)
                st.pop('setup_spots', None)
                st.pop('lamp', None)
                st.pop('reach_cm', None)
                mark_todo(st, 'calibration')
            for step in changed:
                if step == 'calibration' and st.get('calibration_source') == 'file':
                    continue
                mark_todo(st, step)
            save_day(st, results_dir)
    return p


def delete_participant(pid, results_dir=None):
    """Remove a participant's folder (videos are not touched - they are only referenced)."""
    shutil.rmtree(participant_dir(check_id(pid), results_dir))


# -----------------------------
# Days
# -----------------------------
def day_dir(pid, day, results_dir=None):
    """The folder of one day: results/<id>/<day>."""
    return os.path.join(participant_dir(pid, results_dir), day)


def day_exists(pid, day, results_dir=None):
    """True if the day has been set up (it has a session.json)."""
    return os.path.exists(os.path.join(day_dir(pid, day, results_dir), 'session.json'))


def new_day_state(p, day):
    """The settings of a day before it has videos (session_analysis.default_state + the steps)."""
    st = sa.default_state(subject=p['id'], session=day)
    st.update(steps={s: _status(STATUS_TODO) for s in STEPS}, offset_source='timecode', calibration_source='auto',
              calib=dict(start_s=None, seconds=None), scan_custom=False, video_notes={})
    _apply_participant(st, p)
    if p.get('setup'):
        st['setup'], st['calibration_source'] = p['setup'], 'setup'
    return st


def _apply_participant(st, p):
    """Copy the participant's design and settings into a day's state (day 2 is the re-test)."""
    st['design'] = dict(p['design'], retest=st['session'] != 'd1')
    st['settings'] = dict(p['settings'])
    st['square_mm'] = p['square_mm']
    st['pose_model'] = p.get('pose_model', 'full')


def load_day(pid, day, results_dir=None):
    """A day's state (session.json); a day made by the earlier app gets step states from what is on disk."""
    folder = day_dir(pid, day, results_dir)
    with open(os.path.join(folder, 'session.json')) as f:
        raw = json.load(f)
    st = sa.default_state(subject=pid, session=day)
    st.update(raw)
    st['subject'], st['session'] = pid, day
    st.setdefault('offset_source', 'timecode')
    st.setdefault('calibration_source', 'file' if st.get('calibration') else 'auto')
    st.setdefault('calib', dict(start_s=None, seconds=None))
    st.setdefault('scan_custom', False)
    st.setdefault('video_notes', {})
    if 'steps' not in raw:
        st['steps'] = _infer_steps(st, folder)
    for s in STEPS:
        st['steps'].setdefault(s, _status(STATUS_TODO))
    return st


def recover_interrupted(results_dir=None):
    """At start-up: a step still marked running was cut off (the app or computer was closed) - to-do again."""
    for pid in list_participants(results_dir):
        for day in DAYS:
            try:
                if not day_exists(pid, day, results_dir):
                    continue
                st = load_day(pid, day, results_dir)
            except (ValueError, OSError):
                continue
            hit = [s for s in STEPS if st['steps'][s]['status'] == STATUS_RUNNING]
            for s in hit:
                st['steps'][s] = _status(STATUS_TODO, 'It was stopped before it finished.')
            if hit:
                save_day(st, results_dir)


def save_day(st, results_dir=None):
    """Write a day's state to results/<id>/<day>/session.json."""
    folder = day_dir(st['subject'], st['session'], results_dir)
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, 'session.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, os.path.join(folder, 'session.json'))


def _infer_steps(st, folder):
    """Step states for a session made by the earlier app, from what it saved."""
    import session_engine as se
    steps = {s: _status(STATUS_TODO) for s in STEPS}
    if st.get('cam_a'):
        steps['videos'] = _status(STATUS_OK, 'From the earlier app.')
        steps['calibration'] = (_status(STATUS_OK, 'Calibration file from the earlier app.') if st.get('calibration')
                                else _status(STATUS_SKIPPED, 'No calibration (2D).'))
        cams = [c for c in 'ab' if st.get(f'cam_{c}')]
        if all(st.get(f'boxes_{c}') for c in cams):
            steps['switches'] = _status(STATUS_OK, 'From the earlier app.')
            caches = [se.load_cache(st[f'cam_{c}'], folder, st[f'boxes_{c}']) for c in cams]
            if all(c is not None and c['meta'].get('complete') for c in caches):
                steps['processing'] = _status(STATUS_OK, 'From the earlier app.')
                if os.path.exists(os.path.join(folder, 'trials.json')):
                    steps['analysis'] = _status(STATUS_OK, 'From the earlier app.')
                    steps['results'] = _status(STATUS_OK, 'From the earlier app.')
    return steps


def set_videos(pid, day, cam_a, cam_b=None, results_dir=None):
    """Choose a day's videos (camera A and B; B may be empty). The first GoPro chapter is used. If the videos
    changed, every step of the day becomes to-do. Returns: the day's state (saved)."""
    import video_source as vs
    p = load_participant(pid, results_dir)
    st = load_day(pid, day, results_dir) if day_exists(pid, day, results_dir) else new_day_state(p, day)
    paths = []
    for v in (cam_a, cam_b):
        v = (v or '').strip()
        paths.append(vs.first_chapter(v) if v and os.path.exists(v) else v)
    if not paths[0] and paths[1]:
        paths = [paths[1], '']
    if (paths[0], paths[1]) != (st['cam_a'], st.get('cam_b') or ''):
        st['cam_a'], st['cam_b'] = paths
        st.update(boxes_a=None, boxes_b=None, roi_a=None, roi_b=None, offset_s=0.0, offset_source='timecode', calibration='',
                  calibration_source='setup' if p.get('setup') else 'auto', setup=p.get('setup') or '',
                  parts_override=None, touse_override={}, video_notes={})
        st.pop('setup_cameras', None)
        st.pop('setup_spots', None)
        st.pop('lamp', None)
        st.pop('reach_cm', None)
        mark_todo(st, 'videos')
    _apply_participant(st, p)
    save_day(st, results_dir)
    return st


def swap_cameras(st, results_dir=None):
    """Make camera A camera B and the other way round (keeps the switch boxes with their video)."""
    if not st.get('cam_b'):
        return st
    st['cam_a'], st['cam_b'] = st['cam_b'], st['cam_a']
    st['boxes_a'], st['boxes_b'] = st.get('boxes_b'), st.get('boxes_a')
    st['roi_a'], st['roi_b'] = st.get('roi_b'), st.get('roi_a')
    lamp = st.get('lamp') or {}
    st['lamp'] = {new: lamp[old] for new, old in (('a', 'b'), ('b', 'a')) if lamp.get(old)}
    st['offset_s'] = -st.get('offset_s', 0.0)
    if st.get('calibration_source') == 'auto':
        st['calibration'] = ''
    mark_todo(st, 'videos')        # processing is quick again: the per-video caches go with their videos
    save_day(st, results_dir)
    return st


def set_offset(st, offset_s=None, results_dir=None):
    """Line up the videos by hand (offset_s = seconds into video A at which video B started), or by the timecodes
    again (offset_s=None). Camera B left out for lack of a timecode is brought back."""
    if st.get('cam_b_unsynced') and not st.get('cam_b'):
        st['cam_b'] = st.pop('cam_b_unsynced')
    if offset_s is None:
        st['offset_source'] = 'timecode'
    else:
        st['offset_source'], st['offset_s'] = 'manual', float(offset_s)
    mark_todo(st, 'videos')
    save_day(st, results_dir)
    return st


# -----------------------------
# Step states
# -----------------------------
def _now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def _status(status, message='', details=None):
    return dict(status=status, message=message, details=list(details or []), time=_now())


def set_status(st, step, status, message='', details=None):
    """Set a step's status (with a short message and detail lines)."""
    st['steps'][step] = _status(status, message, details)


def mark_todo(st, step, include_self=True):
    """A step changed: it (if include_self) and the steps that depend on it become to-do."""
    for s in ((step,) if include_self else ()) + tuple(DEPENDS[step]):
        if st['steps'][s]['status'] != STATUS_TODO:
            st['steps'][s] = _status(STATUS_TODO)


def edited(st, step, message, results_dir=None):
    """A step was edited by hand: it is done (with the message) and the steps after it become to-do."""
    set_status(st, step, STATUS_OK, message, ['Edited by hand.'])
    mark_todo(st, step, include_self=False)
    save_day(st, results_dir)


def next_step(st):
    """The first step that is not done yet (None if all are)."""
    for s in STEPS:
        if st['steps'][s]['status'] not in DONE:
            return s
    return None


def day_summary(st):
    """One word for the whole day: 'done', 'warn' (done with warnings), 'error', 'todo' or 'empty' (no videos)."""
    if not st.get('cam_a'):
        return 'empty'
    statuses = [st['steps'][s]['status'] for s in STEPS]
    if STATUS_ERROR in statuses:
        return 'error'
    if all(x in DONE for x in statuses):
        return 'warn' if STATUS_WARN in statuses else 'done'
    return 'todo'


# -----------------------------
# The steps
# -----------------------------
def cameras_of(st):
    """The cameras of the day that are used: ['a', 'b'], ['a'] (one camera)."""
    return [c for c in 'ab' if st.get(f'cam_{c}')]


def step_videos(st, progress, should_stop):
    """Check the videos and line them up by the GoPro timecodes. Returns (status, message, details)."""
    import timecode
    import video_source as vs
    details, status = [], STATUS_OK
    if not st.get('cam_a'):
        raise ValueError('Choose the videos of this day first.')
    if st.get('cam_b_unsynced') and not st.get('cam_b'):     # left out last time: try again
        st['cam_b'] = st.pop('cam_b_unsynced')
    info, notes = {}, {}
    for c in cameras_of(st):
        path = st[f'cam_{c}']
        if not os.path.exists(path):
            raise FileNotFoundError(f'Camera {c.upper()}: the video is not there any more: {path}')
        src = vs.VideoSource(path, hardware=False)
        ch = src.info[0]
        info[c] = ch
        fmt = vs.video_format(src.paths[0])
        length = src.total_ms / 60000
        codec = f', {fmt["codec"].upper()}{" 10-bit" if fmt["ten_bit"] else ""}' if fmt else ''
        line = (f'Camera {c.upper()}: {os.path.basename(path)} - {ch["width"]}x{ch["height"]}, {ch["fps"]:.3f} fps'
                f'{codec}, {length:.1f} min' + (f', {len(src.paths)} chapters' if len(src.paths) > 1 else ''))
        details.append(line)
        warn = src.check() + timecode.chapter_gaps(path)
        settings = vs.gopro_settings(src.paths[0])
        hints = vs.camera_notes(ch, fmt, settings)
        notes[c] = dict(minutes=round(length, 2), fps=ch['fps'], size=[ch['width'], ch['height']],
                        chapters=[os.path.basename(x) for x in src.paths], warnings=warn, hints=hints,
                        settings=settings)
        for w in warn:
            details.append(f'  ! {w}')
            status = STATUS_WARN
        for h in hints:
            if h.startswith('!'):
                details.append(f'  {h}')
                status = STATUS_WARN
            else:
                details.append(f'  - {h}')
        src.release()
    st['video_notes'] = notes
    progress(0.5, 'timecodes')
    if len(info) == 2:
        a, b = info['a'], info['b']
        if (a['width'], a['height']) != (b['width'], b['height']) or abs(a['fps'] - b['fps']) > 0.01:
            details.append('! The two videos differ in resolution or frame rate - record both cameras with the same '
                           'settings.')
            status = STATUS_WARN
        if st.get('offset_source') == 'manual':
            message = f'Offset set by hand: camera B started {st["offset_s"]:+.3f} s after camera A.'
        else:
            try:
                off, ta, tb = timecode.timecode_offset(st['cam_a'], st['cam_b'])
            except Exception as e:
                # One camera only: keep camera B's video for the record, analyse with camera A
                st['cam_b_unsynced'], st['cam_b'], st['boxes_b'] = st['cam_b'], '', None
                st['offset_s'] = 0.0
                details.append(f'! {str(e).splitlines()[0]}')
                details.append('Camera B is left out: this day is analysed in 2D with camera A only. If you know the '
                               'offset, enter it by hand on this page.')
                return STATUS_WARN, 'The videos can\'t be lined up by their timecodes - camera A only (2D).', details
            st['offset_s'] = off
            later = 'B' if off >= 0 else 'A'
            message = (f'Lined up by the timecodes: A starts {ta["timecode"]}, B starts {tb["timecode"]} - camera '
                       f'{later} started {abs(off):.3f} s later.')
        ma, mb = notes['a']['minutes'], notes['b']['minutes']
        if abs(ma - mb) > 1.0:
            details.append(f'Note: the videos have different lengths ({ma:.1f} / {mb:.1f} min) - where only one '
                           'camera has video, that camera alone is used.')
    else:
        message = 'One camera: this day is analysed in 2D with camera A.'
        if status == STATUS_OK:
            status = STATUS_WARN
    return status, message, details


def step_calibration(st, progress, should_stop, results_dir=None):
    """The lab setup's calibration after checking that the cameras did not move (lab_setup), else: find the board
    in both videos and compute the cameras (or check the chosen calibration file)."""
    if st.get('calibration_source') == 'setup' and st.get('setup') and st.get('cam_b'):
        import lab_setup
        progress(0.0, 'checking the cameras against the lab setup')
        before = [st.get(k) for k in ('boxes_a', 'boxes_b')], [st.get(k) for k in ('roi_a', 'roi_b')]
        state, lines = lab_setup.apply_setup(st, results_dir)
        if [st.get(k) for k in ('boxes_a', 'boxes_b')] != before[0]:
            mark_todo(st, 'switches')              # other switch boxes: processed again
        elif [st.get(k) for k in ('roi_a', 'roi_b')] != before[1]:
            mark_todo(st, 'analysis')              # other participant area: only the analysis changes
        name = st['setup']
        if state == 'ok':
            return STATUS_OK, f'Lab setup "{name}": the cameras did not move - its calibration is used.', lines
        if state == 'warn':
            return (STATUS_WARN, f'Lab setup "{name}": a camera moved a little - the switches and LEDs follow it; '
                    'its calibration is used. Fix the camera mounts if this keeps happening.', lines)
        raise ValueError(f'A camera moved since the lab setup "{name}" (or its settings changed), so the lab\'s 3D '
                         'model does not fit this day:\n  ' + '\n  '.join(lines) + '\nPut the camera back as it was, '
                         'or record a new lab calibration. (To calibrate this one day from its own board views '
                         'instead, choose "Find the board in the session videos" on the Calibration page.)')
    return _calibrate_from_videos(st, progress, should_stop, results_dir)


def _calibrate_from_videos(st, progress, should_stop, results_dir=None):
    """Find the board in both videos and compute the cameras (or check the chosen calibration file)."""
    import calibrate_cameras as cc
    if not st.get('cam_b'):
        st['calibration'] = ''
        return STATUS_SKIPPED, 'One camera - no calibration needed (2D).', []
    if st.get('calibration_source') == 'none':
        st['calibration'] = ''
        return STATUS_SKIPPED, 'No 3D - each camera is analysed in 2D (chosen).', []
    if st.get('calibration_source') == 'file':
        path = st.get('calibration')
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f'The calibration file is not there: {path}')
        cc.load_cameras(path)
        with open(path) as f:
            meta = json.load(f)
        lines = [f'Using the file {path}.']
        for k, label in (('distance_cm', 'Cameras apart (cm)'), ('square_mean_mm', 'Squares measure (mm)'),
                         ('reprojection_px', 'Reprojection error (px)')):
            if isinstance(meta.get(k), (int, float)):
                lines.append(f'{label}: {meta[k]:.2f}')
        lines += [f'! {w}' for w in meta.get('warnings') or []]
        return STATUS_OK, 'Calibration from a file (cameras not moved since).', lines
    c = st.get('calib') or {}
    va, vb, offset = st['cam_a'], st['cam_b'], st.get('offset_s', 0.0)
    if st.get('calibration_source') == 'clips':
        # The board filmed in separate clips (same camera positions), lined up by their own timecodes
        import timecode
        va, vb = st['calib_clips']
        for v in (va, vb):
            if not os.path.exists(v):
                raise FileNotFoundError(f'The board clip is not there: {v}')
        offset = timecode.timecode_offset(va, vb)[0]
        windows = [(0.0, None)]
    elif c.get('start_s') is not None and c.get('seconds'):
        windows = [(c['start_s'], c['seconds'])]
    else:
        windows = list(CALIB_WINDOWS)
    errors, best = [], None
    for k, (start, length) in enumerate(windows):
        if should_stop():
            raise Stopped()
        where = 'the board clips' if length is None else f'{start:.0f}-{start + length:.0f} s'
        try:
            res = cc.calibrate_board(va, vb, offset, st.get('square_mm', 38.0), start, length, CALIB_PER_SECOND,
                                     progress=lambda f, t='': progress((k + f) / len(windows), t),
                                     should_stop=should_stop)
        except ValueError as e:
            if should_stop():
                raise Stopped()
            errors.append(f'{where}: {e}')
            continue
        # A fit that came out wrong (nonsense stereo error, squares far off) is not used
        if not calibration_ok(res):
            errors.append(f'{where}: the fit came out wrong (reprojection {res["reprojection_px"]:.1f} px, squares '
                          f'{res["square_mean_mm"]:.1f} ± {res["square_sd_mm"]:.1f} mm) - not used.')
            continue
        errors.append(f'{where}: squares {res["square_mean_mm"]:.2f} ± {res["square_sd_mm"]:.2f} mm, reprojection '
                      f'{res["reprojection_px"]:.2f} px.')
        if best is None or (res['square_sd_mm'], res['reprojection_px']) < (best[0]['square_sd_mm'], best[0]['reprojection_px']):
            best = (res, where)
        if res['square_sd_mm'] < CALIB_GOOD_ENOUGH_SD_MM and res['ok']:
            break
    if best is not None:
        res, where = best
        path = os.path.join(day_dir(st['subject'], st['session'], results_dir), 'cameras_board.json')
        cc.save_board_calibration(path, res, va, vb)
        st['calibration'] = path
        details = [f'Windows tried - {"; ".join(errors)}', f'Used: {where}.'] + cc.board_report(res).splitlines()
        if res['ok']:
            return STATUS_OK, f'3D: cameras {res["distance_cm"]:.0f} cm apart, squares {res["square_mean_mm"]:.1f} mm.', details
        return STATUS_WARN, f'3D with warnings: cameras {res["distance_cm"]:.0f} cm apart.', details
    # The board views couldn't tell the lenses (e.g. the board only laid flat on the table): each camera's lens
    # from an earlier good calibration of the same GoPro, and only where the cameras are from this recording
    lenses = earlier_lenses(va, vb, results_dir,
                            os.path.join(day_dir(st['subject'], st['session'], results_dir), 'cameras_board.json'))
    if lenses is not None:
        for start, length in windows:
            if should_stop():
                raise Stopped()
            where = 'the board clips' if length is None else f'{start:.0f}-{start + length:.0f} s'
            try:
                res = cc.calibrate_board(va, vb, offset, st.get('square_mm', 38.0), start, length, CALIB_PER_SECOND,
                                         progress=lambda f, t='': progress(f, t), should_stop=should_stop,
                                         lenses=lenses)
            except ValueError as e:
                errors.append(f'{where}, with earlier lenses: {e}')
                continue
            if not calibration_ok(res):
                errors.append(f'{where}, with earlier lenses: the fit came out wrong - not used.')
                continue
            path = os.path.join(day_dir(st['subject'], st['session'], results_dir), 'cameras_board.json')
            cc.save_board_calibration(path, res, va, vb)
            st['calibration'] = path
            details = errors + [f'Board searched in {where}.'] + cc.board_report(res).splitlines()
            return (STATUS_WARN, f'3D with the lenses of an earlier calibration (the board views here could not '
                    f'tell the lenses): cameras {res["distance_cm"]:.0f} cm apart.', details)
    st['calibration'] = ''
    if st.get('calibration_source') == 'clips':
        raise ValueError('The board was not found in the clips.\n' + '\n'.join(errors))
    return (STATUS_WARN, 'The board was not found - each camera is analysed in 2D. Set the time window where the '
            'board is filmed, or use the calibration file of an earlier recording.', errors)


def calibration_ok(res):
    """A board calibration whose check makes sense (squares close to the entered size, small reprojection)."""
    try:
        return bool(np.isfinite(res['stereo_rms_px']) and res['reprojection_px'] < 5 and
                    abs(res['square_mean_mm'] - res['square_mm']) < 1.5 and res['square_sd_mm'] < 1.5)
    except (KeyError, TypeError):
        return False


def earlier_lenses(video_a, video_b, results_dir=None, exclude=None):
    """Each camera's lens from the latest good calibration of that same GoPro (by its serial number) in the
    results folder - the lens doesn't change when a camera is moved (same model and settings). Returns
    [lens of A, lens of B] (dicts K, dist, source) or None."""
    import glob
    import video_source as vs
    want = [vs.camera_serial(video_a), vs.camera_serial(video_b)]
    if None in want:
        return None
    found, best = [None, None], [9.0, 9.0]
    files = glob.glob(os.path.join(results_dir or sa.RESULTS_DIR, '*', '*', 'cameras_board.json'))
    for path in files:
        if exclude and os.path.abspath(path) == os.path.abspath(exclude):
            continue
        try:
            with open(path) as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        if 'lenses from an earlier' in d.get('method', '') or not calibration_ok(d) or \
                max(d.get('lens_rms_px') or [9]) > 1.6:
            continue
        for i, (cam, key) in enumerate((('a', 'camera_a'), ('b', 'camera_b'))):
            serial = d.get(f'serial_{cam}') or vs.camera_serial(d.get(f'video_{cam}', ''))
            for v in range(2):
                if serial == want[v] and d['lens_rms_px'][i] < best[v]:     # the best fit of that camera's lens
                    best[v] = d['lens_rms_px'][i]
                    name = os.path.relpath(os.path.dirname(path), results_dir or sa.RESULTS_DIR)
                    found[v] = dict(K=d[key]['K'], dist=d[key]['dist'], source=f'camera {"AB"[v]} from {name}')
    return found if None not in found else None


def _scan_switches(path, start_min, minutes, progress, should_stop):
    """Scan part of a video for the switch lights. Returns the switch boxes found."""
    import cv2
    import extract_kinematics as ek
    import session_engine as se
    cap = se.open_video(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, first = cap.read()
        if not ok:
            raise ValueError(f'Can\'t read {path}')
        start = int(start_min * 60 * fps)
        if start >= total - fps:
            return []
        bg, pink = ek.scan_video(cap, first, total, fps, lambda f: progress(f), start_frame=start,
                                 max_frames=int(minutes * 60 * fps), should_stop=should_stop)
    finally:
        cap.release()
    if should_stop():
        raise Stopped()
    return ek.find_switches(bg, pink)


def step_switches(st, progress, should_stop):
    """Find the switches of each camera: the first minutes, then later minutes if not all 5 were seen."""
    import extract_kinematics as ek
    cams = cameras_of(st)
    windows = ([(st.get('scan_start_s', 0) / 60, st.get('scan_minutes', 5))] if st.get('scan_custom')
               else list(SWITCH_WINDOWS))
    details, missing = [], []
    for i, c in enumerate(cams):
        if c in (st.get('setup_cameras') or []) and st.get(f'boxes_{c}'):
            details.append(f'Camera {c.upper()}: switches from the lab setup "{st.get("setup")}".')
            continue
        best = []
        for k, (start, minutes) in enumerate(windows):
            boxes = _scan_switches(st[f'cam_{c}'], start, minutes,
                                   lambda f, i=i, k=k: progress((i + (k + f) / len(windows)) / len(cams),
                                                                f'camera {c.upper()}'), should_stop)
            if len(boxes) > len(best):
                best = boxes
                details.append(f'Camera {c.upper()}: {len(boxes)} switches seen in minutes {start:g}-{start + minutes:g}.')
            if len(best) >= ek.N_SWITCHES:
                break
        st[f'boxes_{c}'] = best or None
        if len(best) < ek.N_SWITCHES:
            missing.append(f'camera {c.upper()}: {len(best)} of {ek.N_SWITCHES}')
    if missing:
        raise ValueError(f'Not all switches were found ({"; ".join(missing)}). Draw the missing switch(es) on the '
                         'Switches page, or set the minutes where the lights turn on and run it again.')
    if all(c in (st.get('setup_cameras') or []) for c in cams):
        return STATUS_OK, f'{ek.N_SWITCHES} switches from the lab setup "{st.get("setup")}".', details
    return STATUS_OK, f'{ek.N_SWITCHES} switches found in ' + ' and '.join(f'camera {c.upper()}' for c in cams) + \
        '. Check the numbering: 1-5 from the subject\'s RIGHT to LEFT.', details


def step_processing(st, progress, should_stop, results_dir=None):
    """MediaPipe and the lights / touches on every frame of each video (skips videos already processed)."""
    import session_engine as se
    out = day_dir(st['subject'], st['session'], results_dir)
    cams = cameras_of(st)
    details, status = [], STATUS_OK
    for i, c in enumerate(cams):
        path, boxes = st[f'cam_{c}'], st.get(f'boxes_{c}')
        if not boxes:
            raise ValueError(f'Camera {c.upper()} has no switches marked.')
        model = st.get('pose_model', 'full')
        cache = se.load_cache(path, out, boxes, model, None)        # whole picture (the area is checked later)
        if cache is None or not cache['meta'].get('complete'):
            t0 = time.time()
            cache = se.process_video(path, boxes, out, should_stop=should_stop, model=model,
                                     progress=lambda n, tot, left, i=i: progress(
                                         (i + n / max(tot, 1)) / len(cams),
                                         f'camera {c.upper()}' + (f', {left / 60:.0f} min left' if left else '')))
            if should_stop():
                raise Stopped()
            details.append(f'Camera {c.upper()}: {cache["meta"]["frames"]} frames in {(time.time() - t0) / 60:.1f} min.')
        else:
            details.append(f'Camera {c.upper()}: {cache["meta"]["frames"]} frames (processed before).')
        gaps = [x for x in cache['meta'].get('seams') or [] if x.get('missing')]
        if gaps:
            details.append(f'! Camera {c.upper()}: frames missing where the parallel parts meet ({len(gaps)} places) '
                           '- run with LAB_WORKERS=1 to avoid it.')
            status = STATUS_WARN
    lamp = measure_lamp(st, progress, should_stop, results_dir)
    sync = check_sync(st)
    details += sync
    if lamp is not None:                  # the lights come from the lamp house: nothing to learn from the switches
        details += lamp + lamp_agreement(st)
        if any(x.startswith('!') for x in lamp):
            status = STATUS_WARN
    else:
        details += learn_leds(st, progress, should_stop, results_dir)
    if any(x.startswith('Sync not checked') for x in sync):
        details += [x + ' (with the learned LED pixels)' if x.startswith('Videos lined up') else x
                    for x in check_sync(st) if not x.startswith('Sync not checked')]
    return status, f'Every frame processed ({st.get("pose_model", "full")} pose model).', details


def measure_lamp(st, progress, should_stop, results_dir=None):
    """The lights from the lamp house (lamp_house.py), when the day's lab setup has one: its LEDs measured in every
    frame of both cameras, each camera backing the other up. Returns detail lines, or None without a lamp house."""
    import lamp_house
    cams = [c for c in cameras_of(st) if (st.get('lamp') or {}).get(c)]
    if not cams:
        return None
    out = day_dir(st['subject'], st['session'], results_dir)
    details = []
    for i, c in enumerate(cams):
        video, spots = st[f'cam_{c}'], st['lamp'][c]
        got = lamp_house.load_lamp(video, out, spots)
        if got is not None:
            used, note = got[2], 'measured before'
        else:
            r = lamp_house.measure(video, out, spots, os.cpu_count() or 2, lambda f, i=i: progress(
                (i + f) / len(cams), f'camera {c.upper()}: measuring the lamp house'), should_stop)
            if r is None:
                raise Stopped()
            used, note = r
        lost = [k for k in sorted(used) if not used[k]]
        details.append(f'{"! " if lost else ""}Camera {c.upper()}: lamp house, {len(used) - len(lost)} of '
                       f'{len(used)} LEDs seen' + (f' (not {", ".join(map(str, lost))})' if lost else '')
                       + (f' - {note}' if note else '') + '.')
    return details


def lamp_agreement(st):
    """How the two cameras' lamp house lights agree: seen by both, or by one only (the other backs it up)."""
    s = sa.Session(st)
    if len(s.lamp_leds) < 2:
        return []
    ev = {c: [(sw, s.cam_times[c][f]) for sw, f, _ in ed.light_events(s.cams[c]['light'], s.cams[c]['meta']['fps'])
              if f > 0] for c in 'ab'}
    lo, hi = max(s.coverage[c][0] for c in 'ab') * 1000, min(s.coverage[c][1] for c in 'ab') * 1000
    ev = {c: [e for e in v if lo + 200 < e[1] < hi - 200] for c, v in ev.items()}
    only = {c: sum(not any(s1 == s2 and abs(t1 - t2) < 200 for s2, t2 in ev[o]) for s1, t1 in ev[c])
            for c, o in (('a', 'b'), ('b', 'a'))}
    return [f'Lamp house: {len(ev["a"]) - only["a"]} lights seen by both cameras, {only["a"]} only by camera A, '
            f'{only["b"]} only by camera B.']


def learn_leds(st, progress, should_stop, results_dir=None):
    """After processing: learn each switch's LED pixels in each camera from a first analysis of this session, and
    measure the light of only those pixels in every frame (led_spots). The analysis then uses that signal for the
    switches whose LED was found. Kept until the videos or the switch boxes change. Then a second round learns
    the LEDs a camera missed from the lights the other camera's LEDs found. Returns detail lines."""
    details = _learn_leds_first(st, lambda f, t: progress(0.75 * f, t), should_stop, results_dir)
    if details == ['LED pixels learned before.']:
        return details
    return details + learn_missing_leds(st, lambda f, t: progress(0.75 + 0.25 * f, t), should_stop, results_dir)


def _worst_share(ls, row, groups, fps, jump):
    """The lowest share of known light-ons a spot's signal shows over the parts of the session (led_spots.event_share
    per part with enough lights; None if none)."""
    shares = [ls.event_share(row, fr, fps, jump) for fr in groups.values()
              if len(groups) == 1 or len(fr) >= ls.EVENT_GROUP_MIN]
    shares = [x for x in shares if x is not None]
    return min(shares) if shares else None


def learn_missing_leds(st, progress, should_stop, results_dir=None):
    """Second LED round, from the light-ons of an analysis that uses the LEDs already learned (both cameras, the
    timing between trials). The moments are then known exactly, so for each camera it (re)learns:
      - the switches whose LED that camera did not find (its colour changed too little, or the first light measure
        found too few lights to learn from) - mostly from the other camera's lights;
      - the switches whose LED pixels show fewer than EVENT_SHARE of those light-ons in some part of the session, or
        were learned before each LED's own colour was tried (led_spots: a burnt-out, near-white LED).
    A new spot must pass check_spots / check_events; one that replaces an LED found before must also show at least as
    many of the light-ons as the old one. Returns detail lines."""
    import led_spots as ls
    out = day_dir(st['subject'], st['session'], results_dir)
    cams = [c for c in cameras_of(st) if st.get(f'boxes_{c}')]
    have = {c: ls.load_leds(st[f'cam_{c}'], out, st[f'boxes_{c}']) for c in cams}
    have = {c: h for c, h in have.items() if h is not None}
    if len(cams) < 2 or not have:
        return []
    s = sa.Session(st)
    res = s.analyze()
    details = []
    todo = {}
    for c in have:
        if c not in s.idx:
            continue
        fps = s.cams[c]['meta']['fps']
        on, by_part = {}, {}
        for r in res['trials']:
            if r.get('on_frame') is not None and str(r.get('Light_source', '')).startswith('video') and \
                    s.idx[c][r['on_frame']] > 0:
                f = int(s.idx[c][r['on_frame']])
                on.setdefault(r['Target'], []).append(f)
                by_part.setdefault(r['Target'], {}).setdefault(r.get('Part'), []).append(f)
        times, signal, old = have[c]
        olds = {}
        for k in range(1, len(st[f'boxes_{c}']) + 1):
            sp = old.get(k)
            if len(on.get(k, [])) < ls.LEARN_MIN_EVENTS:
                continue
            share = _worst_share(ls, signal[k - 1], by_part[k], fps, sp['jump']) if sp else None
            if not sp or 'colour' not in sp or share is None or share < ls.EVENT_SHARE:
                olds[k] = share
        if olds:
            todo[c] = (olds, {k: on[k] for k in olds}, {k: by_part[k] for k in olds}, fps)
    for i, (c, (olds, on, by_part, fps)) in enumerate(todo.items()):
        prog = lambda f, text, i=i: progress((i + f) / len(todo), f'camera {c.upper()}: {text}')
        spots = ls.learn_spots(st[f'cam_{c}'], st[f'boxes_{c}'], on,
                               lambda f: prog(0.3 * f, 'finding the LEDs again'), should_stop)
        if spots is None:
            raise Stopped()
        new = {k: v for k, v in spots.items() if k in on and v}
        if not new:
            continue
        sig = ls.led_signal(st[f'cam_{c}'], new, len(st[f'boxes_{c}']), os.cpu_count() or 2,
                            lambda f: prog(0.3 + 0.7 * f, 'measuring the LEDs again'), should_stop)
        if sig is None:
            raise Stopped()
        times, signal, old = have[c]
        if len(sig[0]) != signal.shape[1]:
            continue
        ls.check_spots(new, sig[1])
        weak = ls.check_events(new, sig[1], {k: v for k, v in by_part.items() if k in new}, fps)
        added, better, kept = [], [], []
        for k, v in list(new.items()):
            if not v:
                continue
            share = _worst_share(ls, sig[1][k - 1], by_part[k], fps, v['jump'])
            before = olds.get(k)
            if old.get(k) and before is not None and (share is None or share < before):
                kept.append(k)
                continue
            (better if old.get(k) else added).append((k, before, share))
        signal = np.array(signal, np.float32)
        for k, _, _ in added + better:
            signal[k - 1] = sig[1][k - 1]
            old[k] = new[k]
        if added or better:
            ls.save_leds(st[f'cam_{c}'], out, st[f'boxes_{c}'], old, times, signal)
        missed = sorted(k for k in weak if not old.get(k))
        if missed:
            details.append(f'Camera {c.upper()}: the pixels found for switch(es) {", ".join(map(str, missed))} '
                           f'showed only {", ".join(f"{100 * weak[k]:.0f}%" for k in missed)} of the lights '
                           'the other camera saw in a part of the session (hidden by the hand / foot there) - the '
                           'first light measure is kept there.')
        if added:
            details.append(f'Camera {c.upper()}: LED pixels for switch(es) {", ".join(str(k) for k, _, _ in added)} '
                           'learned from the lights seen in the other camera.')
        if better:
            details.append(f'Camera {c.upper()}: LED pixels for switch(es) {", ".join(str(k) for k, _, _ in better)} '
                           'learned again from the session\'s lights - they now show ' +
                           ', '.join(f'{100 * (a or 0):.0f}% -> {100 * (b or 0):.0f}%' for _, a, b in better) +
                           ' of them.')
    return details


def _learn_leds_first(st, progress, should_stop, results_dir=None):
    import led_spots as ls
    out = day_dir(st['subject'], st['session'], results_dir)
    cams = [c for c in cameras_of(st) if st.get(f'boxes_{c}')]
    todo = [c for c in cams if ls.load_leds(st[f'cam_{c}'], out, st[f'boxes_{c}']) is None]
    if not todo:
        return ['LED pixels learned before.']
    details = []
    from_setup = {c: {int(k): v for k, v in (st.get('setup_spots') or {}).get(c, {}).items()} for c in todo}
    for i, c in enumerate(list(todo)):
        spots = from_setup[c]
        if not spots:
            continue
        sig = ls.led_signal(st[f'cam_{c}'], spots, len(st[f'boxes_{c}']), os.cpu_count() or 2,
                            lambda f, i=i: progress((i + f) / len(todo), f'camera {c.upper()}: measuring the LEDs'),
                            should_stop)
        if sig is None:
            raise Stopped()
        dropped = ls.check_spots(spots, sig[1])
        spots.update({k: None for k in range(1, len(st[f'boxes_{c}']) + 1) if k not in spots})
        ls.save_leds(st[f'cam_{c}'], out, st[f'boxes_{c}'], spots, *sig)
        good = sorted(k for k, v in spots.items() if v)
        lost = sorted(k for k, v in spots.items() if not v)
        details.append(f'Camera {c.upper()}: LED pixels from the lab setup for switch(es) {", ".join(map(str, good))}'
                       + (f'; not seen for {", ".join(map(str, lost))} (hidden or moved - the first light measure is '
                          'kept there)' if lost else '') + '.')
        if dropped:
            details[-1] = '! ' + details[-1]
        todo.remove(c)
    if not todo:
        return details
    s = sa.Session(st, use_leds=False)
    res = s.analyze()
    for i, c in enumerate(todo):
        on = {}
        for r in res['trials']:
            if r.get('on_frame') is not None and c in s.idx and s.idx[c][r['on_frame']] > 0:
                on.setdefault(r['Target'], []).append(int(s.idx[c][r['on_frame']]))
        # Switches the first analysis found too few lights for: learn from the first measure's sharp jumps instead
        short = [k for k in range(1, len(st[f'boxes_{c}']) + 1) if len(on.get(k, [])) < ls.LEARN_MIN_EVENTS]
        if short and c in s.cams:
            fps = s.cams[c]['meta']['fps']
            for k in short:
                on[k] = ls.spike_onsets(s.cams[c]['light'][k - 1], fps)
            details.append(f'Camera {c.upper()}: switch(es) {", ".join(map(str, short))} learned from the sharp jumps of '
                           'the first light measure (it found too few whole lights there).')
        prog = lambda f, text, i=i: progress((i + f) / len(todo), f'camera {c.upper()}: {text}')
        spots = ls.learn_spots(st[f'cam_{c}'], st[f'boxes_{c}'], on, lambda f: prog(0.3 * f, 'finding the LEDs'),
                               should_stop)
        if spots is None:
            raise Stopped()
        found = sorted(k for k, v in spots.items() if v)
        missing = sorted(k for k, v in spots.items() if not v)
        if not found:
            details.append(f'Camera {c.upper()}: no LED found in the switch boxes - the first light measure is used.')
            continue
        sig = ls.led_signal(st[f'cam_{c}'], {k: spots[k] for k in found}, len(st[f'boxes_{c}']),
                            os.cpu_count() or 2, lambda f: prog(0.3 + 0.7 * f, 'measuring the LEDs'), should_stop)
        if sig is None:
            raise Stopped()
        dropped = ls.check_spots(spots, sig[1])
        if dropped:
            found = [k for k in found if k not in dropped]
            missing = sorted(missing + dropped)
            details.append(f'Camera {c.upper()}: the pixels learned for switch(es) {", ".join(map(str, dropped))} were '
                           'not their LED (their light signal stayed flat) - left out.')
        ls.save_leds(st[f'cam_{c}'], out, st[f'boxes_{c}'], spots, *sig)
        if not found:
            details.append(f'Camera {c.upper()}: no LED found in the switch boxes - the first light measure is used.')
            continue
        details.append(f'Camera {c.upper()}: LED pixels learned for switch(es) {", ".join(map(str, found))}'
                       + (f'; not found for {", ".join(map(str, missing))} (the first light measure is kept there)'
                          if missing else '') + '.')
    return details


def check_sync(st):
    """After processing: line the two videos up again from the switch lights both cameras saw come on (the
    timecodes can leave them a frame or two apart, which shifts 3D positions during fast movements). If the
    offset changes, a calibration made from the session videos runs again (it pairs the cameras' frames).
    Returns detail lines."""
    if not st.get('cam_b') or st.get('offset_source') == 'manual':
        return []
    sync = sa.sync_from_lights(st)
    if sync is None:
        return ['Sync not checked: too few lights seen by both cameras.']
    corr, n, share = sync
    fps = 50.0
    try:
        import session_engine as se
        cache = se.load_cache(st['cam_a'], day_dir(st['subject'], st['session']))
        fps = cache['meta']['fps'] if cache is not None else fps
    except Exception:
        pass
    if share < sa.SYNC_AGREE:
        return [f'! Sync not changed: the {n} lights both cameras saw do not agree on one offset '
                f'({share:.0%} within a frame).']
    if abs(corr) < 0.5 / fps:
        return [f'Sync checked with {n} lights both cameras saw: within one frame.']
    st['offset_s'] = round(st.get('offset_s', 0.0) + corr, 4)
    st['offset_source'] = 'timecode + lights'
    out = [f'Videos lined up again from {n} lights both cameras saw: camera B moved by {corr * 1000:+.0f} ms '
           f'(the timecodes left them {abs(corr) * 1000:.0f} ms apart).']
    if st.get('calibration_source', 'auto') == 'auto' and st['steps']['calibration']['status'] in DONE:
        mark_todo(st, 'calibration')
        out.append('The calibration runs again with the corrected sync.')
    return out


def step_analysis(st, progress, should_stop, results_dir=None):
    """Lights -> blocks -> trials -> measures. Returns (status, message, details, session)."""
    s = sa.Session(st)
    if not s.ready:
        raise ValueError('No processed video - run the Processing step first.')
    res = s.analyze()
    trials = res['trials']
    found = [r for r in trials if r['on_frame'] is not None]
    hits = sum(1 for r in found if r['Outcome'] == 'hit')
    flags = dict(miss=sum(1 for r in found if r['Outcome'] == 'miss'),
                 anticipation=sum(1 for r in found if r.get('anticipation')),
                 corrected=sum(1 for r in found if r.get('corrected_from')),
                 not_from_home=sum(1 for r in found if r.get('start_from') not in ('', 'home', None)),
                 not_detected=len(trials) - len(found))
    parts = {}
    for part, _ in res['parts']:
        if part != ed.IGNORE:
            parts[part] = parts.get(part, 0) + 1
    planned = {p.name: p.blocks for p in sa.template_of(st)}
    details = [f"{len(res['blocks'])} groups of lights; switch order {', '.join(map(str, res['pattern'])) or '?'}.",
               'Blocks per part: ' + ', '.join(f'{k} {v}' + ('' if planned.get(k) == v else f' (plan {planned.get(k, 0)})')
                                               for k, v in parts.items()),
               f'{len(found)} trials found: {hits} hits, ' + ', '.join(f'{v} {k.replace("_", " ")}'
                                                                     for k, v in flags.items() if v),
               'Data: ' + s.units]
    for (limb, side), how in (getattr(s, 'track3_how', None) or {}).items():
        sure, agree = int(np.sum(how == 'sure')), int(np.sum(how == 'agree'))
        if sure + agree:
            details.append(f'3D {side} {"wrist" if limb == "upper" else "ankle"}: {sure + agree} frames '
                           f'({agree} of them where MediaPipe was unsure but both cameras agree).')
    check = tm.block_check([r for r in trials if r['Part'] != ed.IGNORE])
    details += tm.block_check_lines(check)
    n_dis = sum(1 for r in found if r.get('cameras_disagree'))
    if n_dis and not (st.get('roi_a') and st.get('roi_b')):
        details.append(f'! In {n_dis} trials the two cameras followed different people (the experimenter in view?). '
                       'Keep the experimenter out of the cameras during blocks, and use a lab setup (its '
                       'participant area tells the subject from others).')
    for c, n in sorted(s.not_subject.items()):
        if n:
            share = n / max(1, len(s.cams[c]['times']))
            details.append(f'{"! " if share > 0.02 else ""}Camera {c.upper()}: {n} frames ({100 * share:.1f}%) left out - '
                           'MediaPipe followed someone outside the participant area (the experimenter?).')
    details += [f'! {w}' for w in res['warnings']]
    status = STATUS_WARN if res['warnings'] or parts != {k: v for k, v in planned.items() if v} or \
        not all(b['ok'] for b in check) else STATUS_OK
    return status, f'{len(found)} trials in {sum(parts.values())} blocks.', details, s


def step_results(st, progress, should_stop, session=None, results_dir=None):
    """Write the day's CSV + Excel, and the Excel of all participants."""
    s = session
    if s is None or s.result is None:
        s = sa.Session(st)
        s.analyze()
    csv, xlsx = s.write_outputs()
    details = [csv, xlsx]
    try:
        path, n = sa.export_all(results_dir or sa.RESULTS_DIR)
        details.append(f'{path} ({n} participants)')
    except PermissionError:            # the all-participants file is open in Excel
        details.append('! The all-participants Excel is open in another program - not updated.')
    return STATUS_OK, 'Saved the trials CSV and the analysis Excel.', details


# -----------------------------
# Running
# -----------------------------
def run_day(pid, day, progress=None, should_stop=None, on_change=None, results_dir=None, steps=None):
    """Run the steps of a day that are not done yet, in order. A step that fails is marked (error) and the steps
    after it wait. Inputs: progress(step, fraction, text); should_stop() -> True stops; on_change(state) after
    each step; steps - only these steps (None = all). Returns: the day's state."""
    progress = progress or (lambda *a: None)
    should_stop = should_stop or (lambda: False)
    on_change = on_change or (lambda st: None)
    st = load_day(pid, day, results_dir)
    _apply_participant(st, load_participant(pid, results_dir))
    for _pass in range(2):      # a second pass when a step was set back to do (calibration after a sync fix)
        if _pass and not any(st['steps'][x]['status'] == STATUS_TODO for x in STEPS):
            break
        st = _run_steps(st, steps, progress, should_stop, on_change, results_dir)
        if st.get('_stopped'):
            st.pop('_stopped')
            return st
    return st


def _run_steps(st, steps, progress, should_stop, on_change, results_dir):
    """One pass over the steps (see run_day)."""
    session = None
    for step in STEPS:
        if steps is not None and step not in steps:
            if st['steps'][step]['status'] not in DONE:
                break
            continue
        if st['steps'][step]['status'] in DONE:
            continue
        if st['steps'][step]['status'] == STATUS_ERROR and steps is None:
            break                           # waits for an edit or "Run again"
        set_status(st, step, STATUS_RUNNING, 'Running...')
        save_day(st, results_dir)
        on_change(st)
        t0 = time.time()
        prog = lambda f, text='', step=step: progress(step, max(0.0, min(1.0, f)), text)
        try:
            if step == 'videos':
                out = step_videos(st, prog, should_stop)
            elif step == 'calibration':
                out = step_calibration(st, prog, should_stop, results_dir)
            elif step == 'switches':
                out = step_switches(st, prog, should_stop)
            elif step == 'processing':
                out = step_processing(st, prog, should_stop, results_dir)
            elif step == 'analysis':
                *out, session = step_analysis(st, prog, should_stop, results_dir)
            else:
                out = step_results(st, prog, should_stop, session, results_dir)
            status, message, details = out
            took = time.time() - t0
            if took > 60:
                details = list(details) + [f'Took {took / 60:.1f} min.']
            set_status(st, step, status, message, details)
        except Stopped:
            set_status(st, step, STATUS_TODO, 'Stopped.')
            save_day(st, results_dir)
            on_change(st)
            st['_stopped'] = True
            return st
        except Exception as e:
            traceback.print_exc()
            set_status(st, step, STATUS_ERROR, str(e).splitlines()[0] if str(e) else type(e).__name__,
                       str(e).splitlines()[1:])
            save_day(st, results_dir)
            on_change(st)
            st['_stopped'] = True
            return st
        save_day(st, results_dir)
        on_change(st)
        if should_stop():
            st['_stopped'] = True
            return st
        if any(st['steps'][x]['status'] == STATUS_TODO for x in STEPS[:STEPS.index(step)]):
            return st                       # an earlier step was set back (sync fix): next pass from there
    return st


def queue_items(results_dir=None):
    """Every (participant, day) that has videos and steps still to do (not stopped on an error)."""
    out = []
    for pid in list_participants(results_dir):
        for day in DAYS:
            if day_exists(pid, day, results_dir):
                try:
                    st = load_day(pid, day, results_dir)
                except (ValueError, OSError):          # a broken session.json: shown in the app, not queued
                    continue
                if day_summary(st) == 'todo':
                    out.append((pid, day))
    return out


def run_queue(items, progress=None, should_stop=None, on_change=None, results_dir=None):
    """Run several days one after the other (e.g. overnight). A day that fails doesn't stop the others.
    progress(index, pid, day, step, fraction, text). Returns: list of (pid, day, summary)."""
    progress = progress or (lambda *a: None)
    should_stop = should_stop or (lambda: False)
    done = []
    for i, (pid, day) in enumerate(items):
        if should_stop():
            break
        try:
            st = run_day(pid, day, lambda step, f, text, i=i, pid=pid, day=day: progress(i, pid, day, step, f, text),
                         should_stop, on_change, results_dir)
            done.append((pid, day, day_summary(st)))
        except Exception as e:      # e.g. a broken session.json - the queue goes on
            traceback.print_exc()
            done.append((pid, day, f'error: {e}'))
    return done


def main():
    """Command line: python pipeline.py [participant [day]] - run the queue (all, one participant, or one day)."""
    import sys
    args = sys.argv[1:]
    if args:
        items = [(args[0], d) for d in ((args[1],) if len(args) > 1 else DAYS) if day_exists(args[0], d)]
    else:
        items = queue_items()
    recover_interrupted()
    print(f'{len(items)} day(s) to run: ' + ', '.join(f'{p}/{d}' for p, d in items))

    def show(i, pid, day, step, f, text):
        print(f'\r[{i + 1}/{len(items)}] {pid} {DAY_NAMES[day]} - {STEP_NAMES[step]} {f:4.0%} {text:40.40s}',
              end='', flush=True)

    for pid, day, summary in run_queue(items, show):
        st = load_day(pid, day)
        print(f'\n{pid} {DAY_NAMES[day]}: {summary}')
        for s in STEPS:
            x = st['steps'][s]
            print(f'  {STEP_NAMES[s]:16s} {x["status"]:8s} {x["message"]}')


if __name__ == '__main__':
    main()
