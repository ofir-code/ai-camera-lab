"""Where two cameras are relative to each other (and their lens settings), for 3D in the Lab App.

The calibration itself runs in the Lab App (step 2, Calibration: the ChArUco board filmed by both cameras at the start
of the session, or in separate clips). This file holds the maths, and prints the calibration board:

    venv/bin/python calibrate_cameras.py make-board
    (outputs/charuco_board.pdf and .png; print the PDF at 100% / actual size on A4, glue it to something flat,
    and measure one black square - it should be 38 mm).
"""
import argparse
import json
import os

import cv2
import numpy as np

import video_source as vs

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')

# ChArUco board: 5 x 7 squares of 38 mm on A4 (190 x 266 mm), 4x4 ArUco markers
BOARD_SQUARES = (5, 7)
BOARD_SQUARE_MM = 38.0
BOARD_MARKER_RATIO = 0.75
BOARD_DICT = cv2.aruco.DICT_4X4_50


def save_cameras(path, cam_a, cam_b, R, t, units, method, extra=None):
    """Camera A at the origin; a point X (camera A coordinates) is at R @ X + t in camera B coordinates."""
    data = dict(method=method, units=units,
                camera_a=dict(K=np.asarray(cam_a['K']).tolist(), dist=np.asarray(cam_a['dist']).ravel().tolist(),
                              size=list(map(int, cam_a['size']))),
                camera_b=dict(K=np.asarray(cam_b['K']).tolist(), dist=np.asarray(cam_b['dist']).ravel().tolist(),
                              size=list(map(int, cam_b['size'])),
                              R=np.asarray(R).tolist(), t=np.asarray(t).ravel().tolist()),
                **(extra or {}))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f'Saved: {path}')


def load_cameras(path):
    """Read a calibration file that save_cameras() wrote.

    Input: path - the calibration .json file.
    Returns: (cameras, units) - a list of the two cameras, each a dict with K (the lens: focal length and
    image centre), dist (lens distortion), R and t (where the camera is; camera A is the reference, so it gets
    "no rotation, no shift"), size (image width, height) - and the length units of t (e.g. 'cm').
    """
    with open(path) as f:
        d = json.load(f)
    a, b = d['camera_a'], d['camera_b']
    cams = [dict(K=np.array(a['K']), dist=np.array(a['dist']), R=np.eye(3), t=np.zeros(3), size=a['size']),
            dict(K=np.array(b['K']), dist=np.array(b['dist']), R=np.array(b['R']), t=np.array(b['t']), size=b['size'])]
    return cams, d['units']


def K_matrix(f, size):
    """The camera's "lens matrix" (K) for a simple lens: focal length f in pixels, image centre in the middle.

    Inputs: f - focal length (pixels); size - image (width, height) in pixels.
    Returns: a 3 x 3 numpy array.
    """
    return np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]], float)


# -----------------------------
# Clicks
# -----------------------------
def project(X, K, dist, R, t):
    """Where 3D points appear in a camera's picture.

    Inputs: X - 3D points (N x 3); K - the camera's lens matrix; dist - lens distortion; R, t - the camera's
    rotation and position.
    Returns: pixel positions, an N x 2 array (x, y).
    """
    p, _ = cv2.projectPoints(np.asarray(X, np.float64).reshape(-1, 1, 3), cv2.Rodrigues(R)[0], np.asarray(t, float),
                             K, np.asarray(dist, float))
    return p.reshape(-1, 2)


def triangulate_px(pa, pb, Ka, Kb, R, t, dist_a=np.zeros(5), dist_b=np.zeros(5)):
    """3D points (camera A coordinates) from pixel positions in both views (lens distortion removed first)."""
    na = cv2.undistortPoints(np.asarray(pa, np.float64).reshape(-1, 1, 2), Ka, dist_a).reshape(-1, 2)
    nb = cv2.undistortPoints(np.asarray(pb, np.float64).reshape(-1, 1, 2), Kb, dist_b).reshape(-1, 2)
    X = cv2.triangulatePoints(np.hstack([np.eye(3), np.zeros((3, 1))]), np.hstack([R, np.reshape(t, (3, 1))]),
                              na.T, nb.T)
    return (X[:3] / X[3]).T


AGREE_FRACTION = 0.0065     # both views' points meet in 3D within this x the image size (25 px at 4K)
DISAGREE_FACTOR = 4.0       # confident points this many times further apart: one view is wrong (e.g. another person)


def track_3d(pa, pb, raw_a, raw_b, ca, cb):
    """3D marker track from two cameras. pa / pb: the points MediaPipe is sure of (NaN otherwise); raw_a / raw_b:
    all its points, sure or not. A moment is used when both views are sure (unless their points clearly don't
    meet in 3D - one view is on something else), or when both views' points meet in 3D even though MediaPipe was
    unsure (an unusual pose, e.g. a leg on the table, lowers its confidence without moving the point).
    Returns (X: frames x 3, NaN where not used; how: array of '' / 'sure' / 'agree' / 'disagree' - both views sure
    but their points don't meet, so one camera is on something else)."""
    n = len(pa)
    X = np.full((n, 3), np.nan)
    how = np.full(n, '', dtype=object)
    ok = ~np.isnan(raw_a[:, 0]) & ~np.isnan(raw_b[:, 0])
    if not ok.any():
        return X, how
    Xr = triangulate_px(raw_a[ok], raw_b[ok], ca['K'], cb['K'], cb['R'], cb['t'], ca['dist'], cb['dist'])
    err = np.maximum(np.linalg.norm(project(Xr, ca['K'], ca['dist'], np.eye(3), np.zeros(3)) - raw_a[ok], axis=1),
                     np.linalg.norm(project(Xr, cb['K'], cb['dist'], cb['R'], cb['t']) - raw_b[ok], axis=1))
    tol = AGREE_FRACTION * max(max(ca['size']), max(cb['size']))
    sure = (~np.isnan(pa[:, 0]) & ~np.isnan(pb[:, 0]))[ok]
    use = (sure & (err < DISAGREE_FACTOR * tol)) | (err < tol)
    idx = np.nonzero(ok)[0]
    X[idx[use]] = Xr[use]
    how[idx[use & sure]] = 'sure'
    how[idx[use & ~sure]] = 'agree'
    how[idx[~use & sure]] = 'disagree'      # both views sure of a point, but not the same one (another person?)
    return X, how


# -----------------------------
# Board
# -----------------------------
def make_board():
    """Create the ChArUco calibration board (black squares with small coded markers) and its detector.

    Returns: (board, detector) - the board's description, and an OpenCV object that finds the board in a frame.
    """
    dictionary = cv2.aruco.getPredefinedDictionary(BOARD_DICT)
    board = cv2.aruco.CharucoBoard(BOARD_SQUARES, BOARD_SQUARE_MM, BOARD_SQUARE_MM * BOARD_MARKER_RATIO, dictionary)
    return board, cv2.aruco.CharucoDetector(board)


A4_MM = (210.0, 297.0)
BOARD_TEXT = f'Print at 100% / Actual size \u2014 each square must measure {BOARD_SQUARE_MM:.0f} mm'
CHECK_BAR_MM = 100.0


def _layout():
    """Board, text and check bar positions on the A4 page (mm from the top-left corner)."""
    bw, bh = BOARD_SQUARES[0] * BOARD_SQUARE_MM, BOARD_SQUARES[1] * BOARD_SQUARE_MM
    x0, y0 = (A4_MM[0] - bw) / 2, (A4_MM[1] - bh) / 2
    return dict(board=(x0, y0, bw, bh), text_y=y0 / 2 + 1.5, bar=(x0, y0 + bh + (A4_MM[1] - y0 - bh) / 2, CHECK_BAR_MM))


def board_image(px_per_square):
    """A picture of the board alone (no page margins), for printing.

    Input: px_per_square - how many pixels each square gets.
    Returns: a black-and-white image (numpy array).
    """
    board, _ = make_board()
    return board.generateImage((BOARD_SQUARES[0] * px_per_square, BOARD_SQUARES[1] * px_per_square), marginSize=0)


def write_board_png(path, dpi=300):
    """Save the printable A4 page (board + "print at 100%" text + 100 mm check bar) as a PNG image.

    Inputs: path - where to save; dpi - pixels per inch (300 = good print quality).
    Returns: nothing (writes the file).
    """
    px = dpi / 25.4
    lay = _layout()
    page = np.full((int(round(A4_MM[1] * px)), int(round(A4_MM[0] * px))), 255, np.uint8)
    x0, y0, bw, bh = lay['board']
    img = board_image(int(round(BOARD_SQUARE_MM * px)))
    X, Y = int(round(x0 * px)), int(round(y0 * px))
    page[Y:Y + img.shape[0], X:X + img.shape[1]] = img
    cv2.putText(page, BOARD_TEXT.replace('\u2014', '-'), (X, int(lay['text_y'] * px)), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, 0, 2, cv2.LINE_AA)
    bx, by, blen = lay['bar']
    x1, x2, yb = int(round(bx * px)), int(round((bx + blen) * px)), int(round(by * px))
    cv2.rectangle(page, (x1, yb - int(0.6 * px)), (x2, yb + int(0.6 * px)), 0, -1)
    for k in range(11):
        xt = int(round((bx + 10 * k) * px))
        cv2.line(page, (xt, yb - int((2.5 if k % 5 == 0 else 1.5) * px)), (xt, yb), 0, 2)
    cv2.putText(page, f'{CHECK_BAR_MM:.0f} mm check bar', (x2 + int(3 * px), yb + int(1 * px)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)
    cv2.imwrite(path, page, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def write_board_pdf(path, px_per_mm=20):
    """One A4 page (595.276 x 841.890 pt): the board as an exact-size image, the text and a 100 mm check bar
    as vector lines - printed at 100% / actual size, every square measures BOARD_SQUARE_MM."""
    import zlib
    pt = 72 / 25.4
    W, H = A4_MM[0] * pt, A4_MM[1] * pt
    lay = _layout()
    x0, y0, bw, bh = lay['board']
    img = board_image(int(round(BOARD_SQUARE_MM * px_per_mm)))   # 760 px per square: whole pixels per marker cell
    data = zlib.compress(img.tobytes(), 9)
    bx, by, blen = lay['bar']
    yb = H - by * pt
    ops = [f'1 g 0 0 {W:.4f} {H:.4f} re f',                     # white page (not transparent)
           f'q {bw * pt:.4f} 0 0 {bh * pt:.4f} {x0 * pt:.4f} {H - (y0 + bh) * pt:.4f} cm /Im1 Do Q',
           f'0 g {bx * pt:.4f} {yb - 0.6 * pt:.4f} {blen * pt:.4f} {1.2 * pt:.4f} re f', '0 G 0.6 w']
    for k in range(11):
        xt = (bx + 10 * k) * pt
        ops.append(f'{xt:.4f} {yb:.4f} m {xt:.4f} {yb + (2.5 if k % 5 == 0 else 1.5) * pt:.4f} l S')
    text = BOARD_TEXT.replace('\u2014', '\\227')            # em dash in WinAnsiEncoding
    ops.append(f'BT /F1 11 Tf {x0 * pt:.4f} {H - lay["text_y"] * pt:.4f} Td ({text}) Tj ET')
    ops.append(f'BT /F1 9 Tf {(bx + blen) * pt + 8:.4f} {yb - 3:.4f} Td ({CHECK_BAR_MM:.0f} mm check bar) Tj ET')
    content = '\n'.join(ops).encode('latin-1')
    objs = [b'<< /Type /Catalog /Pages 2 0 R >>',
            b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
            (f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W:.4f} {H:.4f}] /Contents 4 0 R '
             f'/Resources << /XObject << /Im1 5 0 R >> /Font << /F1 6 0 R >> >> >>').encode(),
            f'<< /Length {len(content)} >>\nstream\n'.encode() + content + b'\nendstream',
            (f'<< /Type /XObject /Subtype /Image /Width {img.shape[1]} /Height {img.shape[0]} /ColorSpace /DeviceGray '
             f'/BitsPerComponent 8 /Interpolate false /Filter /FlateDecode /Length {len(data)} >>\nstream\n').encode()
            + data + b'\nendstream',
            b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>']
    out = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f'{i} 0 obj\n'.encode() + o + b'\nendobj\n'
    xref = len(out)
    out += f'xref\n0 {len(objs) + 1}\n0000000000 65535 f \n'.encode()
    out += b''.join(f'{o:010d} 00000 n \n'.encode() for o in offsets)
    out += f'trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()
    with open(path, 'wb') as f:
        f.write(out)


def run_make_board(args):
    """The "make-board" command: save the printable board as PDF and PNG in the outputs folder.

    Input: args - the command-line arguments (not used). Returns: nothing (writes 2 files, prints their paths).
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    png, pdf = os.path.join(OUT_DIR, 'charuco_board.png'), os.path.join(OUT_DIR, 'charuco_board.pdf')
    write_board_png(png)
    write_board_pdf(pdf)
    print(f'Saved: {pdf} (A4, exact scale - print at 100% / Actual size)\n       {png} (A4, 300 dpi)')


def make_sensitive_detector(board):
    """A board detector that also finds a small board seen at a steep angle (a camera far away / from the side)."""
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMax = 53
    params.minMarkerPerimeterRate = 0.005
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    cp = cv2.aruco.CharucoParameters()
    cp.tryRefineMarkers = True
    return cv2.aruco.CharucoDetector(board, cp, params)


STATIC_BOARD_PX = 30.0     # the board moved less than this (median corner, px) -> it lay still: one position only


def detect_board(detector, frame, min_corners=6):
    """Look for the calibration board in one video frame.

    Inputs: detector - from make_board(); frame - a color video frame; min_corners - how many board corners
    must be seen to count it as found.
    Returns: (corner pixel positions, corner id numbers), or None if the board was not found.
    """
    corners, ids, _, _ = detector.detectBoard(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if ids is None or len(ids) < min_corners:
        return None
    return corners.reshape(-1, 2), ids.ravel()


class _Sequential:
    """Reads a video forward and hands out the frame closest to a time (ms on the video's own clock)."""

    def __init__(self, src, fps):
        """Inputs: src - an open video; fps - its frames per second (used to know how close "closest" must be)."""
        self.src, self.half = src, 500.0 / fps
        self.t, self.done = None, False

    def at(self, target_ms):
        """The frame shown at a given moment, reading forward only (fast; it never jumps back).

        Input: target_ms - the moment, in milliseconds on this video's clock.
        Returns: the frame (image), or None if the video has no frame at that moment.
        """
        while not self.done and (self.t is None or self.t < target_ms - self.half):
            if not self.src.grab():
                self.done = True
                return None
            self.t = self.src.get(cv2.CAP_PROP_POS_MSEC)
        if self.done or self.t is None or self.t > target_ms + self.half:
            return None          # the video has no frame at that moment (ended, or not started yet)
        ok, frame = self.src.retrieve()
        return frame if ok else None


def sample_times(duration_a_s, duration_b_s, offset_s, start_s=0.0, seconds=None, per_second=4):
    """Moments (s, on video A's clock) to check for the board: where both videos recorded, from start_s, for
    `seconds`. Camera B's frame for moment T is the one at T - offset_s on B's clock (offset_s = seconds into
    video A at which video B started)."""
    lo = max(0.0, offset_s, start_s)
    hi = min(duration_a_s, offset_s + duration_b_s)
    if seconds:
        hi = min(hi, max(start_s, lo) + seconds)
    return np.arange(lo, hi, 1.0 / per_second)


def paired_frames(src_a, src_b, offset_s, times_s, fps_a, fps_b):
    """(T, frame of A at T, frame of B at T - offset_s) for each moment T (s on A's clock). Frames are taken
    by time, so videos that started at different moments (timecode-synced GoPros) are paired correctly."""
    a, b = _Sequential(src_a, fps_a), _Sequential(src_b, fps_b)
    for T in times_s:
        yield T, a.at(T * 1000), b.at((T - offset_s) * 1000)


def _grid_neighbors(ids):
    """Pairs of detected corner ids that are next to each other on the board (one square apart)."""
    nx = BOARD_SQUARES[0] - 1
    have = set(int(i) for i in ids)
    return [(i, j) for i in have for j in (i + 1, i + nx) if j in have and (j != i + 1 or (i + 1) % nx)]


def scan_board(srcs, offset_s, times, fps, sizes, detector, sensitive, progress=None, should_stop=None):
    """Look for the board in both videos at each moment (s on A's clock). Returns per camera {moment index:
    (corners px, corner ids)}. The videos are released."""
    seen = [{}, {}]
    for k, (T, fa, fb) in enumerate(paired_frames(srcs[0], srcs[1], offset_s, times, fps[0], fps[1])):
        for v, frame in enumerate((fa, fb)):
            if frame is None:
                continue
            small = cv2.resize(frame, None, fx=0.5, fy=0.5) if max(sizes[v]) > 2000 else frame
            d = detect_board(detector, frame) if detect_board(detector, small) is not None else None
            if d is None:                                      # small / steep board: full size, sensitive detector
                d = detect_board(sensitive, frame)
            if d is not None:
                seen[v][k] = d
        if progress and k % 4 == 0:
            progress((k + 1) / len(times), f'board seen in {len(seen[0])} (A) / {len(seen[1])} (B) frames')
        if should_stop and should_stop():
            break
    for s in srcs:
        s.release()
    return seen


def calibrate_board(video_a, video_b, offset_s=0.0, square_mm=BOARD_SQUARE_MM, start_s=0.0, seconds=60.0,
                    per_second=4.0, progress=None, should_stop=None, lenses=None):
    """Board calibration of two cameras. Returns a dict with the cameras (K, dist, size, R, t in cm), the
    numbers of frames with the board, the fit errors, the check (reconstructed square size, reprojection
    error) and warnings."""
    board, detector = make_board()
    sensitive = make_sensitive_detector(board)
    scale = square_mm / BOARD_SQUARE_MM          # the board's object points at the measured size (mm)
    board_xyz = board.getChessboardCorners().reshape(-1, 3) * scale
    srcs = [vs.VideoSource(video_a, hardware=True), vs.VideoSource(video_b, hardware=True)]
    fps = [s.get(cv2.CAP_PROP_FPS) or 30 for s in srcs]
    sizes = [(int(s.get(cv2.CAP_PROP_FRAME_WIDTH)), int(s.get(cv2.CAP_PROP_FRAME_HEIGHT))) for s in srcs]
    warnings = []
    if sizes[0] != sizes[1]:
        warnings.append(f'The videos have different resolutions ({sizes[0][0]}x{sizes[0][1]} / '
                        f'{sizes[1][0]}x{sizes[1][1]}) - use the same settings on both cameras.')
    if abs(fps[0] - fps[1]) > 0.01:
        warnings.append(f'The videos have different frame rates ({fps[0]:.3f} / {fps[1]:.3f} fps) - use the same '
                        'settings on both cameras.')
    times = sample_times(srcs[0].total_ms / 1000, srcs[1].total_ms / 1000, offset_s, start_s, seconds, per_second)
    if not len(times):
        raise ValueError('The two videos have no common time in that window - check the offset and the time window.')
    seen = scan_board(srcs, offset_s, times, fps, sizes, detector, sensitive, progress, should_stop)
    # Views whose corners lie (nearly) on one line - an edge-on board, or one row of corners - can't tell a
    # lens (OpenCV fails on them): leave them out
    for v in range(2):
        seen[v] = {k: d for k, d in seen[v].items() if _spread_view(board_xyz[d[1]])}
    for v in range(2):
        if len(seen[v]) < 10:
            raise ValueError(f'The board was found in only {len(seen[v])} frames of video {"AB"[v]} - need 10+ '
                             '(is it in view in that time window? is the offset right?).')

    # Did the board move? If it lay still (e.g. on the table), each camera saw it in one position only - that
    # can't tell a camera's lens: then one lens model shared by both cameras (same model and settings)
    both = set(seen[0]) & set(seen[1])                 # the moments both cameras saw it
    moved = [_board_movement({k: seen[v][k] for k in both}) for v in range(2)]
    if lenses is None and len(both) >= 3 and max(moved) < STATIC_BOARD_PX:
        return _calibrate_static_board([{k: seen[v][k] for k in both} for v in range(2)], board_xyz, sizes,
                                       offset_s, times, square_mm, moved, warnings)

    # Each camera's lens (focal length, distortion) from its own board views (up to 60, spread over time); views
    # that fit far worse than the rest (a wrong detection, a blurred board) are dropped and the fit redone
    cams, lens_rms, dropped = [], [], 0
    for v in range(2 if lenses is None else 0):
        keys = sorted(seen[v])
        keys = keys[::max(1, len(keys) // 60)]
        obj = [board_xyz[seen[v][k][1]].astype(np.float32) for k in keys]
        img = [seen[v][k][0].astype(np.float32) for k in keys]
        rms, K, dist, bad = _robust_fit(lambda o, i: cv2.calibrateCameraExtended(
            o, i, sizes[v], None, None, flags=cv2.CALIB_FIX_K3), obj, img)
        for i in bad:                      # not used for the stereo step either
            seen[v].pop(keys[i], None)
        dropped += len(bad)
        cams.append(dict(K=K, dist=dist, size=sizes[v]))
        lens_rms.append(float(rms))
    if lenses is not None:        # each camera's lens from an earlier calibration of the same camera
        for v in range(2):
            cams.append(dict(K=np.asarray(lenses[v]['K'], float), dist=np.asarray(lenses[v]['dist'], float).reshape(-1, 1),
                             size=sizes[v]))
            lens_rms.append(float('nan'))

    # Where camera B is: the moments both cameras saw the board (the same corners in both)
    obj_s, img_a, img_b, common_ids = [], [], [], []
    for k in sorted(set(seen[0]) & set(seen[1])):
        in_a, in_b = dict(zip(seen[0][k][1], seen[0][k][0])), dict(zip(seen[1][k][1], seen[1][k][0]))
        common = sorted(set(in_a) & set(in_b))
        if len(common) < 6:
            continue
        obj_s.append(board_xyz[common].astype(np.float32))
        img_a.append(np.float32([in_a[i] for i in common]))
        img_b.append(np.float32([in_b[i] for i in common]))
        common_ids.append(common)
    if len(obj_s) < 5:
        raise ValueError(f'Both cameras saw the board at the same moment in only {len(obj_s)} frames - need 5+ '
                         '(hold it where both cameras see it; check the offset).')
    def stereo(o, ia, ib):
        r = cv2.stereoCalibrateExtended(o, ia, ib, cams[0]['K'], cams[0]['dist'], cams[1]['K'], cams[1]['dist'],
                                        sizes[0], np.eye(3), np.zeros((3, 1)), flags=cv2.CALIB_FIX_INTRINSIC)
        return r[0], r[5], r[6], r[-1].max(axis=1)      # rms, R, t, per pair: the worse of the two views
    rms, R, t, bad = _robust_fit(lambda o, ab: stereo(o, [x[0] for x in ab], [x[1] for x in ab]), obj_s,
                                 list(zip(img_a, img_b)), errors_last=True)
    for i in sorted(bad, reverse=True):
        del obj_s[i], img_a[i], img_b[i], common_ids[i]
    dropped += len(bad)
    if not np.isfinite(rms) or not np.all(np.isfinite(t)):
        raise ValueError('The two cameras could not be placed from the board views (the fit did not converge) - '
                         'film the board again: slowly, whole in both cameras, at a few tilts.')
    t = np.asarray(t).ravel()

    # Check: triangulate the corners and measure the squares
    sq, reproj = [], []
    for pa, pb, ids in zip(img_a, img_b, common_ids):
        X = triangulate_px(pa, pb, cams[0]['K'], cams[1]['K'], R, t, cams[0]['dist'], cams[1]['dist'])
        pos = dict(zip(ids, X))
        sq += [np.linalg.norm(pos[i] - pos[j]) for i, j in _grid_neighbors(ids)]
        reproj += list(np.linalg.norm(project(X, cams[0]['K'], cams[0]['dist'], np.eye(3), np.zeros(3)) - pa, axis=1))
        reproj += list(np.linalg.norm(project(X, cams[1]['K'], cams[1]['dist'], R, t) - pb, axis=1))
    sq = np.array(sq)
    res = dict(cameras=cams, R=R, t_cm=t / 10, frames_a=len(seen[0]), frames_b=len(seen[1]), frames_both=len(obj_s),
               lens_rms_px=lens_rms, stereo_rms_px=float(rms), distance_cm=float(np.linalg.norm(t) / 10),
               square_mm=float(square_mm), square_mean_mm=float(sq.mean()), square_sd_mm=float(sq.std()),
               reprojection_px=float(np.mean(reproj)), offset_s=float(offset_s), sample_window_s=[float(times[0]),
                                                                                                  float(times[-1])])
    if res['frames_both'] < 20:
        warnings.append(f"Only {res['frames_both']} frames with the board seen by both cameras (20+ is better) - "
                        'film the board longer where both cameras see it.')
    if res['stereo_rms_px'] > 1.0:
        warnings.append(f"Stereo fit error {res['stereo_rms_px']:.2f} px (> 1 px) - check the offset (wrong pairing "
                        'of frames) and that the board is flat.')
    if lenses is not None:
        res['lens_from'] = [l.get('source', '') for l in lenses]
    for v in range(2):
        if lens_rms[v] > 1.0:
            warnings.append(f'Camera {"AB"[v]} lens fit error {lens_rms[v]:.2f} px (> 1 px).')
    if abs(res['square_mean_mm'] - square_mm) > 0.02 * square_mm:
        warnings.append(f"The squares come out {res['square_mean_mm']:.1f} mm instead of {square_mm:.1f} mm.")
    if dropped:
        res['views_dropped'] = dropped
    res['warnings'] = warnings
    res['ok'] = not warnings
    res['method'] = 'board (moving)' if lenses is None else 'board, lenses from an earlier calibration'
    return res


def _robust_fit(fit, obj, img, rounds=3, errors_last=False):
    """Run an OpenCV calibration `fit(obj, img)` (calibrateCameraExtended-style: rms first, per-view errors last),
    dropping views whose error is far above the others' (> 3 x the median and > 2 px) and fitting again.
    Returns (rms, first result, second result, indices of the dropped views) - for calibrateCameraExtended
    (rms, K, dist, dropped); with errors_last the fit returns (rms, a, b, per-view errors)."""
    keep = list(range(len(obj)))
    for _ in range(rounds):
        r = fit([obj[i] for i in keep], [img[i] for i in keep])
        errs = np.asarray(r[3] if errors_last else r[-1]).ravel()
        a, b = (r[1], r[2])
        lim = max(3 * float(np.median(errs)), 2.0)
        bad = errs > lim
        if not bad.any() or len(keep) - bad.sum() < 5:
            break
        keep = [k for k, x in zip(keep, bad) if not x]
    dropped = sorted(set(range(len(obj))) - set(keep))
    return r[0], a, b, dropped


def _spread_view(xyz, min_ratio=0.15):
    """True if the board corners seen are spread over an area, not (nearly) along one line."""
    if len(xyz) < 6:
        return False
    sv = np.linalg.svd(xyz[:, :2] - xyz[:, :2].mean(axis=0), compute_uv=False)
    return sv[0] > 0 and sv[1] / sv[0] > min_ratio


def _board_movement(seen):
    """How far the board moved over the views (median over corners of the largest corner displacement, px)."""
    pos = {}
    for c, ids in seen.values():
        for p, i in zip(c, ids):
            pos.setdefault(int(i), []).append(p)
    spans = [np.ptp(np.array(v), axis=0).max() for v in pos.values() if len(v) >= 3]
    return float(np.median(spans)) if spans else 0.0


def _calibrate_static_board(seen, board_xyz, sizes, offset_s, times, square_mm, moved, warnings):
    """The board lay still: each camera's board position from the median of its views, one lens shared by both
    cameras (focal length fitted, image centre, no distortion - GoPro Linear lens), and from the two board
    positions where camera B is. Less exact than a moving board."""
    obj, img, ids_v = [], [], []
    for v in range(2):
        pos = {}
        for c, ids in seen[v].values():
            for p, i in zip(c, ids):
                pos.setdefault(int(i), []).append(p)
        need = max(3, len(seen[v]) // 2)
        ids = sorted(i for i, p in pos.items() if len(p) >= need)
        if len(ids) < 6:
            raise ValueError(f'The board was seen too rarely in video {"AB"[v]} to calibrate.')
        obj.append(board_xyz[ids].astype(np.float32))
        img.append(np.float32([np.median(pos[i], axis=0) for i in ids]))
        ids_v.append(ids)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
             cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    K0 = K_matrix(0.53 * max(sizes[0]), sizes[0])                # ~ GoPro Linear 4K
    rms, K, _, rv, tv = cv2.calibrateCamera(obj, img, sizes[0], K0, np.zeros(5), flags=flags)
    Ra, Rb = cv2.Rodrigues(rv[0])[0], cv2.Rodrigues(rv[1])[0]
    ta, tb = tv[0].ravel(), tv[1].ravel()
    R, t = Rb @ Ra.T, tb - Rb @ Ra.T @ ta
    lens_rms = []
    for v, (Rv, tvv) in enumerate(((Ra, ta), (Rb, tb))):
        e = np.linalg.norm(project(obj[v], K, np.zeros(5), Rv, tvv) - img[v], axis=1)
        lens_rms.append(float(np.sqrt(np.mean(e ** 2))))
    common = sorted(set(ids_v[0]) & set(ids_v[1]))
    pa = np.float32([img[0][ids_v[0].index(i)] for i in common])
    pb = np.float32([img[1][ids_v[1].index(i)] for i in common])
    X = triangulate_px(pa, pb, K, K, R, t)
    pos = dict(zip(common, X))
    sq = np.array([np.linalg.norm(pos[i] - pos[j]) for i, j in _grid_neighbors(common)])
    reproj = np.concatenate([np.linalg.norm(project(X, K, np.zeros(5), np.eye(3), np.zeros(3)) - pa, axis=1),
                             np.linalg.norm(project(X, K, np.zeros(5), R, t) - pb, axis=1)])
    cams = [dict(K=K, dist=np.zeros(5), size=sizes[0]), dict(K=K, dist=np.zeros(5), size=sizes[1])]
    warnings = warnings + [
        f'The board lay still while both cameras saw it ({len(seen[0])} moments, it moved {max(moved):.0f} px at '
        'most), so they saw it in one position only: one lens model shared by both cameras is assumed. 3D is less '
        'exact - next time hold the board and slowly tilt and move it for 20-30 s where both cameras see it.']
    return dict(cameras=cams, R=R, t_cm=t / 10, frames_a=len(seen[0]), frames_b=len(seen[1]),
                frames_both=len(set(seen[0]) & set(seen[1])), lens_rms_px=lens_rms, stereo_rms_px=float(rms),
                distance_cm=float(np.linalg.norm(t) / 10), square_mm=float(square_mm),
                square_mean_mm=float(sq.mean()), square_sd_mm=float(sq.std()), reprojection_px=float(reproj.mean()),
                offset_s=float(offset_s), sample_window_s=[float(times[0]), float(times[-1])],
                warnings=warnings, ok=False, method='board (one position, shared lens)', focal_px=float(K[0, 0]))


# -----------------------------
# The lab calibration: once, from a recording made for it (fixed cameras)
# -----------------------------
LAB_PER_SECOND = 4.0       # moments per second looked at (the whole recording)
LAB_GRID = (8, 6)          # cells across / down the picture, to judge where the board was seen
LAB_LENS_VIEWS = 80        # views used for each camera's lens (chosen to cover the whole picture)
LAB_STEREO_VIEWS = 200     # views seen by both cameras used to place the cameras (spread over the picture)
LAB_MIN_COVER = 0.6        # share of the picture's cells the board must have been seen in (each camera)
LAB_MIN_BOTH = 40          # moments both cameras saw the board
LAB_MAX_LENS_RMS = 1.0     # px
LAB_MAX_STEREO_RMS = 1.5   # px
LAB_SQUARE_TOL = 0.01      # the squares' mean size within 1 % of the printed size ...
LAB_VIEW_TOL = 0.03        # ... and 95 % of the views' own mean within 3 %


def _cells(corners, size, grid=LAB_GRID):
    """The picture cells (col, row) that a view's corners fall in."""
    gx = np.clip((corners[:, 0] / size[0] * grid[0]).astype(int), 0, grid[0] - 1)
    gy = np.clip((corners[:, 1] / size[1] * grid[1]).astype(int), 0, grid[1] - 1)
    return set(zip(gx.tolist(), gy.tolist()))


def pick_views(views, size, n, grid=LAB_GRID):
    """Up to n view keys chosen to cover the picture: each next view is the one that adds the most corners in
    cells seen least so far (edges and corners of the picture matter most for a lens); then the rest spread over
    time. views: {key: (corners, ids)}."""
    keys = sorted(views)
    if len(keys) <= n:
        return keys
    count = np.zeros(grid[::-1], int)
    cells = {k: _cells(views[k][0], size, grid) for k in keys}
    chosen, left = [], set(keys)
    while len(chosen) < n and left:
        best = max(left, key=lambda k: sum(1.0 / (1 + count[r, c]) for c, r in cells[k]))
        gain = sum(1.0 / (1 + count[r, c]) for c, r in cells[best])
        if gain < 0.5:
            break
        chosen.append(best)
        left.discard(best)
        for c, r in cells[best]:
            count[r, c] += 1
    rest = sorted(left)
    need = n - len(chosen)
    if need > 0 and rest:
        chosen += [rest[i] for i in np.linspace(0, len(rest) - 1, min(need, len(rest))).astype(int)]
    return sorted(set(chosen))


def coverage(views, size, grid=LAB_GRID):
    """Share of the picture's cells in which the board was seen at least once."""
    seen = set()
    for c, _ in views.values():
        seen |= _cells(c, size, grid)
    return len(seen) / float(grid[0] * grid[1])


LAB_STILL_PX = 4.0       # the board moved less than this between two looks (1/4 s): not blurred, and a small error in
                         # the two videos' timing doesn't matter
LAB_STILL_MIN = 80       # only when this many such views are left


def _still_views(views):
    """The views in which the board was held (nearly) still, when there are enough of them; else all."""
    out = {}
    for k, (px, ids) in views.items():
        here = dict(zip(np.ravel(ids).tolist(), np.reshape(px, (-1, 2))))
        for j in (k - 1, k + 1):
            if j not in views:
                continue
            there = dict(zip(np.ravel(views[j][1]).tolist(), np.reshape(views[j][0], (-1, 2))))
            both = set(here) & set(there)
            if both and np.median([np.linalg.norm(here[i] - there[i]) for i in both]) < LAB_STILL_PX:
                out[k] = views[k]
                break
    return out if len(out) >= LAB_STILL_MIN else views


def _project_jac(X, r, t, g):
    """Picture points of board points X at pose (r, t) in a camera with lens numbers g = (f, cx, cy, k1, k2, p1, p2),
    with their derivatives: (points (n, 2), by pose (2n, 6), by lens (2n, 7))."""
    K = np.array([[g[0], 0, g[1]], [0, g[0], g[2]], [0, 0, 1.0]])
    p, J = cv2.projectPoints(X, r, t, K, np.array([g[3], g[4], g[5], g[6], 0.0]))
    return p.reshape(-1, 2), J[:, :6], np.column_stack([J[:, 6] + J[:, 7], J[:, 8], J[:, 9], J[:, 10:14]])


def refine_together(cams, R, t, lens_views, stereo_views, rounds=30, huber=1.0):
    """Both lenses and camera B's place fitted together to all chosen views at once: the board views of one camera
    (they reach the edges of its picture) and the moments both cameras saw the board (they tie the two lenses to one
    3D space). Fitting the lenses first and the place after leaves small lens errors in the 3D distances; fitting
    together only on the shared moments leaves the edges of the pictures free. Pixels are square (one focal length).

    Inputs: cams - [dict(K, dist)] x 2 (start); R, t - camera B's place (start, mm); lens_views - per camera a list of
    (board points mm (n, 3), picture points (n, 2)); stereo_views - a list of (board points, points in A, points in B).
    Returns (cams, R, t, rms px of all the points)."""
    g = np.zeros(20)
    for v in range(2):
        K, d = cams[v]['K'], np.ravel(cams[v]['dist'])
        g[7 * v:7 * v + 7] = [(K[0, 0] + K[1, 1]) / 2, K[0, 2], K[1, 2], d[0], d[1], d[2], d[3]]
    g[14:17], g[17:20] = cv2.Rodrigues(np.asarray(R, float))[0].ravel(), np.ravel(t)
    jobs = [((v,), np.float64(X), (np.float64(p),)) for v in range(2) for X, p in lens_views[v]]
    jobs += [((0, 1), np.float64(X), (np.float64(a), np.float64(b))) for X, a, b in stereo_views]
    poses = []
    for vs_, X, ps in jobs:
        K = np.array([[g[7 * vs_[0]], 0, g[7 * vs_[0] + 1]], [0, g[7 * vs_[0]], g[7 * vs_[0] + 2]], [0, 0, 1.0]])
        _, r, tt = cv2.solvePnP(X, ps[0], K, np.append(g[7 * vs_[0] + 3:7 * vs_[0] + 7], 0.0))
        poses.append(np.concatenate([r.ravel(), tt.ravel()]))

    def view(job, pose, g, jac):
        """Errors (and derivatives by the shared numbers and by this view's pose) of one view."""
        cams_, X, ps = job
        e, Jg, Jp = [], [], []
        for v, p in zip(cams_, ps):
            r, tt = pose[:3], pose[3:]
            if v == 1 and len(cams_) == 2:
                c = cv2.composeRT(r, tt, g[14:17], g[17:20])
                q, J6, Jl = _project_jac(X, c[0], c[1], g[7:14])
                M1 = np.block([[c[2], c[3]], [c[6], c[7]]])          # by the board's pose
                M2 = np.block([[c[4], c[5]], [c[8], c[9]]])          # by camera B's place
            else:
                q, J6, Jl = _project_jac(X, r, tt, g[7 * v:7 * v + 7])
                M1 = M2 = None
            e.append((q - p).ravel())
            if jac:
                G = np.zeros((len(J6), 20))
                G[:, 7 * v:7 * v + 7] = Jl
                if M2 is not None:
                    G[:, 14:20] = J6 @ M2
                Jg.append(G)
                Jp.append(J6 if M1 is None else J6 @ M1)
        e = np.concatenate(e)
        n = np.repeat(np.linalg.norm(e.reshape(-1, 2), axis=1), 2)
        w = np.where(n <= huber, 1.0, huber / np.maximum(n, 1e-9))
        cost = float(np.where(n <= huber, n ** 2, 2 * huber * n - huber ** 2).sum() / 2)
        return (cost, e, w, np.concatenate(Jg), np.concatenate(Jp)) if jac else (cost, e)

    lam, cost = 1e-3, sum(view(j, p, g, False)[0] for j, p in zip(jobs, poses))
    for _ in range(rounds):
        parts = [view(j, p, g, True)[1:] for j, p in zip(jobs, poses)]
        scale = np.maximum(np.sqrt(sum((Jg ** 2 * w[:, None]).sum(axis=0) for _, w, Jg, _ in parts)), 1e-9)
        while True:
            A, b, back = np.zeros((20, 20)), np.zeros(20), []
            for e, w, Jg, Jp in parts:
                Jg = Jg / scale
                U, W, V = Jg.T @ (Jg * w[:, None]), Jg.T @ (Jp * w[:, None]), Jp.T @ (Jp * w[:, None])
                V[np.diag_indices(6)] *= 1 + lam
                Vi = np.linalg.inv(V)
                ep = Jp.T @ (w * e)
                A += U - W @ Vi @ W.T
                b += Jg.T @ (w * e) - W @ Vi @ ep
                back.append((Vi, W, ep))
            A[np.diag_indices(20)] += lam
            dg = -np.linalg.solve(A, b)
            new_p = [p - Vi @ (ep + W.T @ dg) for p, (Vi, W, ep) in zip(poses, back)]
            new_g = g + dg / scale
            new_cost = sum(view(j, p, new_g, False)[0] for j, p in zip(jobs, new_p))
            if np.isfinite(new_cost) and new_cost <= cost:
                break
            lam *= 10
            if lam > 1e8:
                new_g, new_p, new_cost = g, poses, cost
                break
        done = cost - new_cost < 1e-7 * cost
        g, poses, cost, lam = new_g, new_p, new_cost, max(lam / 10, 1e-9)
        if done:
            break
    err = np.concatenate([view(j, p, g, False)[1] for j, p in zip(jobs, poses)])
    out = [dict(cams[v], K=np.array([[g[7 * v], 0, g[7 * v + 1]], [0, g[7 * v], g[7 * v + 2]], [0, 0, 1.0]]),
                dist=np.append(g[7 * v + 3:7 * v + 7], 0.0).reshape(1, 5)) for v in range(2)]
    return out, cv2.Rodrigues(g[14:17])[0], g[17:20].copy(), float(np.sqrt(np.mean(np.sum(err.reshape(-1, 2) ** 2, 1))))


def calibrate_lab(video_a, video_b, offset_s=0.0, square_mm=BOARD_SQUARE_MM, per_second=LAB_PER_SECOND,
                  progress=None, should_stop=None, start_s=0.0, seconds=None):
    """The lab's 3D model, made once from a recording for it (the board carried through the whole room and
    held close to each camera, cameras fixed): each camera's own lens (focal length, centre, distortion) from
    board views chosen to cover its whole picture, then where camera B is from every moment both cameras saw
    the board, all over the work area. Checked by measuring the board's squares in 3D at every place it was
    seen. Returns a dict like calibrate_board's, plus coverage, the views used and per-view square sizes."""
    board, detector = make_board()
    sensitive = make_sensitive_detector(board)
    board_xyz = board.getChessboardCorners().reshape(-1, 3) * (square_mm / BOARD_SQUARE_MM)
    srcs = [vs.VideoSource(video_a, hardware=True), vs.VideoSource(video_b, hardware=True)]
    fps = [s.get(cv2.CAP_PROP_FPS) or 30 for s in srcs]
    sizes = [(int(s.get(cv2.CAP_PROP_FRAME_WIDTH)), int(s.get(cv2.CAP_PROP_FRAME_HEIGHT))) for s in srcs]
    warnings = []
    if sizes[0] != sizes[1] or abs(fps[0] - fps[1]) > 0.01:
        warnings.append('The two cameras recorded with different resolution / frame rate - use the same settings.')
    times = sample_times(srcs[0].total_ms / 1000, srcs[1].total_ms / 1000, offset_s, start_s, seconds, per_second)
    if not len(times):
        raise ValueError('The two videos have no common time - check that both cameras recorded at once.')
    seen = scan_board(srcs, offset_s, times, fps, sizes, detector, sensitive,
                      (lambda f, t: progress(0.85 * f, t)) if progress else None, should_stop)
    if should_stop and should_stop():
        return None
    for v in range(2):
        seen[v] = {k: d for k, d in seen[v].items() if _spread_view(board_xyz[d[1]]) and len(d[1]) >= 8}
        if len(seen[v]) < 20:
            raise ValueError(f'The board was found in only {len(seen[v])} moments of camera {"AB"[v]} - need 20+ '
                             '(carry it slowly through the whole view, and hold it close to the camera too).')
    cover = [coverage(seen[v], sizes[v]) for v in range(2)]
    seen = [_still_views(seen[v]) for v in range(2)]

    # 1. each camera's lens, from views spread over its whole picture
    if progress:
        progress(0.87, 'fitting each camera\'s lens')
    cams, lens_rms, used, dropped, lens_keys = [], [], [], 0, []
    for v in range(2):
        keys = pick_views(seen[v], sizes[v], LAB_LENS_VIEWS)
        obj = [board_xyz[seen[v][k][1]].astype(np.float32) for k in keys]
        img = [seen[v][k][0].astype(np.float32) for k in keys]
        rms, K, dist, bad = _robust_fit(lambda o, i: cv2.calibrateCameraExtended(
            o, i, sizes[v], None, None, flags=cv2.CALIB_FIX_K3), obj, img)
        for i in bad:
            seen[v].pop(keys[i], None)
        dropped += len(bad)
        cams.append(dict(K=K, dist=dist, size=sizes[v]))
        lens_rms.append(float(rms))
        used.append(len(keys) - len(bad))
        lens_keys.append(keys)

    # 2. where camera B is: the moments both saw the board, spread over camera A's picture
    if progress:
        progress(0.93, 'placing the cameras')
    both = {}
    for k in set(seen[0]) & set(seen[1]):
        in_a, in_b = dict(zip(seen[0][k][1], seen[0][k][0])), dict(zip(seen[1][k][1], seen[1][k][0]))
        common = sorted(set(in_a) & set(in_b))
        if len(common) >= 8 and _spread_view(board_xyz[common]):
            both[k] = (np.float32([in_a[i] for i in common]), np.float32([in_b[i] for i in common]), common)
    if len(both) < 5:
        raise ValueError(f'Both cameras saw the board at the same moment only {len(both)} times - carry it where '
                         'both cameras see it (over the table, the chair, the bed, the feet area).')
    keys = pick_views({k: (v[0], v[2]) for k, v in both.items()}, sizes[0], LAB_STEREO_VIEWS)
    obj_s = [board_xyz[both[k][2]].astype(np.float32) for k in keys]
    img_a, img_b, common_ids = [both[k][0] for k in keys], [both[k][1] for k in keys], [both[k][2] for k in keys]

    def stereo(o, ab):
        r = cv2.stereoCalibrateExtended(o, [x[0] for x in ab], [x[1] for x in ab], cams[0]['K'], cams[0]['dist'],
                                        cams[1]['K'], cams[1]['dist'], sizes[0], np.eye(3), np.zeros((3, 1)),
                                        flags=cv2.CALIB_FIX_INTRINSIC)
        return r[0], r[5], r[6], r[-1].max(axis=1)
    rms, R, t, bad = _robust_fit(stereo, obj_s, list(zip(img_a, img_b)), errors_last=True)
    for i in sorted(bad, reverse=True):
        del obj_s[i], img_a[i], img_b[i], common_ids[i]
    dropped += len(bad)
    if not np.isfinite(rms) or not np.all(np.isfinite(t)):
        raise ValueError('The two cameras could not be placed from the board views - record the board again.')
    t = np.asarray(t).ravel()

    # both lenses and camera B's place together, to every chosen view at once (kept only if the fit is sound)
    lens_views = [[(board_xyz[seen[v][k][1]], np.asarray(seen[v][k][0]).reshape(-1, 2)) for k in lens_keys[v]
                   if k in seen[v]] for v in range(2)]
    cams2, R2, t2, rms2 = refine_together(cams, R, t, lens_views, list(zip(obj_s, img_a, img_b)))
    if np.isfinite(rms2) and rms2 <= max(rms, *lens_rms):
        cams, R, t, rms = cams2, R2, np.asarray(t2).ravel(), rms2

    # 3. check: the board's squares measured in 3D, view by view (all over the work area)
    sq, reproj, view_mm, centres = [], [], [], []
    for pa, pb, ids in zip(img_a, img_b, common_ids):
        X = triangulate_px(pa, pb, cams[0]['K'], cams[1]['K'], R, t, cams[0]['dist'], cams[1]['dist'])
        pos = dict(zip(ids, X))
        d = [np.linalg.norm(pos[i] - pos[j]) for i, j in _grid_neighbors(ids)]
        sq += d
        if d:
            view_mm.append(float(np.mean(d)))
            centres.append((X.mean(axis=0) / 10).round(1).tolist())
        reproj += list(np.linalg.norm(project(X, cams[0]['K'], cams[0]['dist'], np.eye(3), np.zeros(3)) - pa, axis=1))
        reproj += list(np.linalg.norm(project(X, cams[1]['K'], cams[1]['dist'], R, t) - pb, axis=1))
    sq, view_mm = np.array(sq), np.array(view_mm)
    p5, p95 = (np.percentile(view_mm, [2.5, 97.5]) if len(view_mm) else (np.nan, np.nan))
    res = dict(cameras=cams, R=R, t_cm=t / 10, frames_a=len(seen[0]), frames_b=len(seen[1]), frames_both=len(obj_s),
               lens_rms_px=lens_rms, lens_views=used, stereo_rms_px=float(rms),
               distance_cm=float(np.linalg.norm(t) / 10), square_mm=float(square_mm),
               square_mean_mm=float(sq.mean()), square_sd_mm=float(sq.std()),
               square_views_mm=[float(p5), float(p95)], reprojection_px=float(np.mean(reproj)),
               coverage=[round(c, 3) for c in cover], offset_s=float(offset_s),
               sample_window_s=[float(times[0]), float(times[-1])], board_centres_cm=centres,
               view_square_mm=[round(x, 2) for x in view_mm.tolist()])
    for v in range(2):
        if cover[v] < LAB_MIN_COVER:
            warnings.append(f'Camera {"AB"[v]}: the board was seen in only {100 * cover[v]:.0f}% of its picture '
                            f'(need {100 * LAB_MIN_COVER:.0f}%) - also hold it near the edges and corners of that '
                            'camera\'s view, and close to it.')
        if lens_rms[v] > LAB_MAX_LENS_RMS:
            warnings.append(f'Camera {"AB"[v]}: lens fit error {lens_rms[v]:.2f} px (> {LAB_MAX_LENS_RMS} px) - '
                            'blurred views? move the board slowly.')
    if len(obj_s) < LAB_MIN_BOTH:
        warnings.append(f'Both cameras saw the board together in only {len(obj_s)} moments (need {LAB_MIN_BOTH}).')
    if rms > LAB_MAX_STEREO_RMS:
        warnings.append(f'Stereo fit error {rms:.2f} px (> {LAB_MAX_STEREO_RMS} px) - the two videos may be paired '
                        'wrongly in time (check the timecodes), or the board bends.')
    if abs(res['square_mean_mm'] - square_mm) > LAB_SQUARE_TOL * square_mm:
        warnings.append(f"The squares measure {res['square_mean_mm']:.2f} mm in 3D instead of {square_mm:.2f} mm "
                        '(is the entered square size right?).')
    if len(view_mm) and (p5 < square_mm * (1 - LAB_VIEW_TOL) or p95 > square_mm * (1 + LAB_VIEW_TOL)):
        warnings.append(f'In some places the squares measure {p5:.1f}-{p95:.1f} mm (more than '
                        f'{100 * LAB_VIEW_TOL:.0f}% off) - the 3D model is less exact there.')
    if dropped:
        res['views_dropped'] = dropped
    res['warnings'] = warnings
    res['ok'] = not warnings
    res['method'] = 'lab calibration (board recording, each camera\'s own lens)'
    return res


def save_board_calibration(path, res, video_a, video_b):
    """Save a board calibration result to a .json file (the cameras plus the quality numbers and warnings).

    Inputs: path - the .json file to write; res - the result of calibrate_board(); video_a, video_b - the two
    calibration videos (their paths are stored in the file for reference).
    Returns: nothing.
    """
    ca, cb = res['cameras']
    save_cameras(path, ca, cb, res['R'], res['t_cm'], 'cm', res.get('method', 'board'),
                 dict(video_a=os.path.abspath(video_a), video_b=os.path.abspath(video_b),
                      serial_a=vs.camera_serial(video_a), serial_b=vs.camera_serial(video_b),
                      **{k: res[k] for k in ('frames_a', 'frames_b', 'frames_both', 'lens_rms_px', 'stereo_rms_px',
                                             'distance_cm', 'square_mm', 'square_mean_mm', 'square_sd_mm',
                                             'reprojection_px', 'offset_s', 'sample_window_s', 'warnings')},
                      **{k: res[k] for k in ('lens_views', 'coverage', 'square_views_mm', 'board_centres_cm',
                                             'view_square_mm', 'views_dropped') if k in res}))


def board_report(res):
    """A short readable text about a board calibration (shown to the user in the Lab App).

    Input: res - the result of calibrate_board().
    Returns: several lines of text: how many frames had the board, fit errors, distance between the cameras,
    the size check of the squares, and PASS or the warnings.
    """
    lines = [f"Method: {res.get('method', 'board')}" + (f" ({', '.join(res['lens_from'])})" if res.get('lens_from') else '') + '.',
             f"Board found in {res['frames_a']} frames of A, {res['frames_b']} of B, {res['frames_both']} of both."
             + (f" {res['views_dropped']} view(s) left out (they fit far worse than the rest)." if res.get('views_dropped') else ''),
             (f"Lens fit error: A {res['lens_rms_px'][0]:.2f} px, B {res['lens_rms_px'][1]:.2f} px; "
              if not res.get('lens_from') else 'Lenses from an earlier calibration of the same cameras; ')
             + f"stereo fit error {res['stereo_rms_px']:.2f} px.",
             f"Cameras are {res['distance_cm']:.1f} cm apart.",
             f"Check: squares measure {res['square_mean_mm']:.2f} ± {res['square_sd_mm']:.2f} mm "
             f"(entered {res['square_mm']:.1f} mm); mean reprojection error {res['reprojection_px']:.2f} px."]
    if res.get('coverage'):
        lines.insert(2, f"Board seen over {100 * res['coverage'][0]:.0f}% of camera A's picture and "
                        f"{100 * res['coverage'][1]:.0f}% of camera B's.")
    if res.get('square_views_mm'):
        lines.append(f"Everywhere it was seen, the squares measure {res['square_views_mm'][0]:.1f}-"
                     f"{res['square_views_mm'][1]:.1f} mm (95% of the places).")
    lines.append('PASS' if res['ok'] else 'WARNING:\n  ' + '\n  '.join(res['warnings']))
    return '\n'.join(lines)


def main():
    """Command line entry: `python calibrate_cameras.py make-board` saves the printable board."""
    parser = argparse.ArgumentParser(description='Print the camera calibration board (the calibration itself is '
                                                 'done in the Lab App).')
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('make-board', help='Save the printable calibration board')
    run_make_board(parser.parse_args())

if __name__ == '__main__':
    main()
