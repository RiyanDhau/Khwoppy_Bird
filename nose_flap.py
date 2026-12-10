"""Khwoppy Bird: a Flappy Bird game steered by your nose (webcam + MediaPipe + OpenCV).

The live camera feed fills the screen as the background, the mascot is drawn on
your nose, and the pillars are generated over the video.

Assets (optional) go in ./assets : character.png  and  background.png

MENU      1 = Practice   2 = Competitive   L = Leaderboard   Q / ESC = quit
ANYTIME   F = fullscreen   S = sound on/off   + / - = sensitivity   M = back to menu
GAME      C = re-center (re-calibrate)   SPACE = play again / next player
STAFF     Shift+R (on the menu or leaderboard) = reset the leaderboard (asks to confirm)

Run with --mouse to test without a camera.
Run with --board to also open a second "Leaderboard" window (drag it to a projector / 2nd monitor).
"""
import json
import math
import os
import random
import re
import secrets
import socket
import string
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from functools import lru_cache

import cv2
import numpy as np

try:                                   # Pillow gives us a nice font; the game still runs without it
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None

# ======================================================================================
#  SETTINGS (everything you might want to tweak lives here)
# ======================================================================================
W, H = 480, 640            # game size in pixels
BASE_W = W
COL_W = W
CS = 64                    # character size (longest side)
R = 20                     # character hit radius (bigger = harder)
BX = 120                   # character x position
ROUND_CROP = False         # True = crop the character image to a circle (good for face photos)
CAM_INDEX = 0              # try 1 if the wrong camera opens

# --- difficulty ---
SPEED0 = 3.4                       # pillar speed at the start
SPEED_RAMP_SCORE = 16              # first 16 points ramp the speed up gently...
SPEED_AT_RAMP = 5.8                # ...to this speed
SPEED_PER_POINT = 0.075            # then every point adds this much speed
SPEED_MAX = 12.0                   # top speed
GAP0, GAP_MIN = 188, 104           # up-down opening between pillars: start / end of the main ramp
GAP_FLOOR = 92                     # openings keep shrinking slowly after RAMP_SCORE, never below this
GAP_LATE_SHRINK = 1.0              # pixels removed from the opening per point after RAMP_SCORE
RAMP_SCORE = 14                    # the opening and terrain finish their main ramp by this score
SPACING0 = 205                     # side-to-side distance between pillars at the start
SPACE_PER_SPEED = 20               # extra pixels of spacing per +1 speed
MIN_SPACING = 165                  # never place two pillars closer than this
WARM_PILLARS, WARM_GAP_BONUS = 2, 24   # the first few pillars have a wider opening

# --- terrain (Perlin noise + randomized course shapes) ---
TERRAIN_SCALE_MIN, TERRAIN_SCALE_MAX = 0.12, 0.28   # how quickly the hills change within a run
TERRAIN_OCTAVES = 4                # layers of noise; more = more small bumps on top of the hills
TERRAIN_GAIN = 0.55                # how much each extra octave contributes
TERRAIN_AMP0 = 0.78                # fraction of the vertical range used at the start
TERRAIN_AMP_MAX = 1.0              # ...and once the difficulty ramp is complete
TERRAIN_CONTRAST = 3.2             # pushes the noise toward the top/bottom of the range

# --- camera / controls ---
CAM_ZOOM = 1.45            # zoom the video a little so head movement fills more of the screen
CAM_DIM = 0.86             # darken the live video slightly so the pillars and mascot pop
SENS_DEFAULT = 6           # 1..10: how tightly the mascot sticks to the nose
FOLLOW = 0.18              # base tracking speed (raised by the sensitivity setting)
MAX_FACES = 4
LOCK_REACH = 1.5
LOST_GRACE_S = 0.4
RELOCK_S = 1.5
NOSE_TIP, EYE_OUTER_L, EYE_OUTER_R = 1, 33, 263
CALIB_FRAMES = 15          # frames of "hold still" needed to calibrate (about half a second)
CALIB_MOVE_FRAMES = 75     # frames of "move your head up and down" (about a second and a bit)
CALIB_MIN_SPAN = 110       # pixels: never calibrate a narrower vertical play area than this
COUNT_STEP = 40            # length of each 3-2-1 beat (in 1/60 s units)

# --- competitive mode ---
NAME_MAX = 12              # longest name a player can type
NAME_TIMEOUT = 60          # seconds of doing nothing on the name screen before it skips
MEDALS = [                 # (score needed, name, BGR colour)
    (5, "BRONZE", (50, 127, 205)),
    (15, "SILVER", (192, 192, 192)),
    (25, "GOLD", (40, 200, 255)),
    (40, "LEGEND", (230, 200, 90)),
]
# Names containing these are refused. Add or remove words as you like (lowercase).
BLOCK_SUBSTR = ["fuck", "bitch", "pussy", "asshole", "whore", "nigg", "cunt", "machikne", "jerkoff"]
BLOCK_WORD = ["shit", "shitty", "dick", "cock", "ass", "sex", "porn", "rape", "fag", "slut", "tit", "tits",
              "muji", "mugi", "randi", "puti", "lado", "gand"]

# --- pillar texture geometry ---
PW = 84                    # pillar texture width
PX0, PX1 = 10, 74          # pillar hit-box x range inside the texture
PASS_W = PX1 - PX0 + 1.7 * R

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
FACE_MODEL = os.path.join(ASSETS, "face_landmarker.task")   # MediaPipe Tasks face model (see assets/README.txt)
DATA = os.path.join(HERE, "leaderboard.json")
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
WIN, BOARD_WIN = "Khwoppy Bird", "Khwoppy Bird - Leaderboard"
SHOTS_DIR = os.path.join(HERE, "shots")
SHARE_PHOTOS = True
SHARE_TAG = "#KhwoppyBird"
SHARE_EVENT = ""
SHARE_QR = True
STAFF_PIN = os.environ.get("KHWOPPY_PIN", "2468")
PIN_TRIES = 3
SHARE_PORT = 8765
CARD_W, CARD_H = 1080, 1920
CARD_PHOTO_W, CARD_PHOTO_H = 704, 880
CARD_MASCOT = 190
CARD_JPEG_QUALITY = 92

# colours (BGR)
CREAM, INK = (227, 246, 253), (14, 20, 32)
BRASS, BRASS_L, BRASS_D = (70, 150, 190), (110, 190, 225), (40, 90, 125)
BRICK, BRICK_D, MORTAR = (50, 68, 146), (38, 48, 100), (52, 62, 78)
SAL_L, SAL, SAL_D = (58, 72, 88), (34, 44, 56), (18, 22, 29)
TILE_L, TILE, TILE_D = (74, 92, 124), (50, 62, 90), (26, 32, 46)
STONE_L, STONE, STONE_D = (176, 184, 188), (140, 150, 156), (86, 96, 104)
VOID = (10, 12, 15)
CARD_STAMP = (40, 150, 255)
CARD_WOOD_L = (92, 112, 134)


# ======================================================================================
#  small helpers
# ======================================================================================
def overlay(dst, src, x, y):
    """Alpha-blend BGRA `src` onto BGR `dst` with its top-left at (x, y); clips at the edges."""
    h, w = src.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[:, :, 3:4].astype(np.float32) / 255.0
    d = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = (s[:, :, :3] * a + d * (1 - a)).astype(np.uint8)


def to_bgra(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def camera_view(cam, center=None):
    """Cover-crop the live camera frame to the game window, with a little zoom.

    `center` is the normalised (x, y) point to keep in the middle of the crop
    (the calibrated nose), so the player is framed correctly.

    Returns (background, to_game). `to_game(nx, ny)` converts a normalised
    MediaPipe landmark into game pixels using exactly the same crop, so the
    mascot can be drawn on the nose and used for collisions.
    """
    ch, cw = cam.shape[:2]
    scale = max(W / cw, H / ch) * CAM_ZOOM
    crop_w = max(1, min(cw, int(round(W / scale))))
    crop_h = max(1, min(ch, int(round(H / scale))))
    cx, cy = center if center is not None else (0.5, 0.5)
    x0 = int(round(cx * cw - crop_w / 2))
    y0 = int(round(cy * ch - crop_h / 2))
    x0 = max(0, min(cw - crop_w, x0))
    y0 = max(0, min(ch - crop_h, y0))
    bg = cv2.resize(cam[y0:y0 + crop_h, x0:x0 + crop_w], (W, H), interpolation=cv2.INTER_LINEAR)

    def to_game(nx, ny):
        return (nx * cw - x0) * W / crop_w, (ny * ch - y0) * H / crop_h

    return bg, to_game


def grad(length, thickness, stops, vertical):
    """BGR gradient block. stops = [(pos 0..1, (b, g, r)), ...]"""
    t = np.linspace(0, 1, length)
    pos = [s[0] for s in stops]
    cols = np.array([s[1] for s in stops], np.float32)
    line = np.stack([np.interp(t, pos, cols[:, c]) for c in range(3)], axis=1)
    block = np.tile(line[:, None, :], (1, thickness, 1)) if vertical else np.tile(line[None, :, :], (thickness, 1, 1))
    return block.astype(np.uint8)


def _font_path(kind):
    """Bundled Poppins first (fonts/ or assets/fonts), then Segoe UI on Windows."""
    name = "Poppins-Bold.ttf" if kind == "bold" else "Poppins-Medium.ttf"
    for p in (os.path.join(HERE, "fonts", name), os.path.join(ASSETS, "fonts", name),
              r"C:\Windows\Fonts\segoeuib.ttf" if kind == "bold" else r"C:\Windows\Fonts\segoeui.ttf"):
        if os.path.isfile(p):
            return p
    return None


@lru_cache(maxsize=None)
def _font(kind, px):
    p = _font_path(kind)
    if ImageFont is None or p is None:
        return None
    try:
        return ImageFont.truetype(p, px)
    except OSError:
        return None


@lru_cache(maxsize=1024)
def _label(s, px, color, kind):
    """Pre-render a piece of text (with a dark outline) as a BGRA patch. Cached, so it is cheap every frame."""
    f = _font(kind, px)
    sw = max(2, px // 11)                                     # outline thickness
    asc, desc = f.getmetrics()
    w, h = int(f.getlength(s)) + 2 * sw + 2, asc + desc + 2 * sw
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((sw + 1, sw + asc), s, font=f, fill=(color[2], color[1], color[0], 255),
                            anchor="ls", stroke_width=sw, stroke_fill=(29, 43, 58, 255))
    cap = -f.getbbox("H", anchor="ls")[1]                     # cap height, used to centre text vertically
    return np.array(im)[:, :, [2, 1, 0, 3]].copy(), sw + 1, sw + asc, cap


def _put_text(img, s, x, cy, scale, th, color, align):
    """Draw text. align: 'c' = x is the centre, 'l' = x is the left edge, 'r' = x is the right edge."""
    kind = "bold" if th >= 2 else "medium"
    px = max(10, int(round(scale * 32)))
    if _font(kind, px) is None:                               # no font available: old OpenCV text
        font = cv2.FONT_HERSHEY_DUPLEX
        (w, h), _ = cv2.getTextSize(s, font, scale, th)
        ox = int(x - w // 2) if align == "c" else int(x - w) if align == "r" else int(x)
        org = (ox, int(cy + h // 2))
        cv2.putText(img, s, org, font, scale, (58, 43, 29), th + 4, cv2.LINE_AA)
        cv2.putText(img, s, org, font, scale, color, th, cv2.LINE_AA)
        return
    patch, ox, base, cap = _label(s, px, tuple(int(c) for c in color), kind)
    w = patch.shape[1]
    x0 = int(x - w / 2) if align == "c" else int(x - w + ox) if align == "r" else int(x - ox)
    overlay(img, patch, x0, int(cy + cap / 2 - base))


def text(img, s, center, scale=0.8, th=2, color=CREAM):
    _put_text(img, s, center[0], center[1], scale, th, color, "c")


def text_l(img, s, x, cy, scale=0.8, th=2, color=CREAM):
    """Left-aligned text, vertically centred on cy."""
    _put_text(img, s, x, cy, scale, th, color, "l")


def text_r(img, s, x, cy, scale=0.8, th=2, color=CREAM):
    """Right-aligned text (right edge at x), vertically centred on cy."""
    _put_text(img, s, x, cy, scale, th, color, "r")


def dim(img, k=0.35):
    img[:] = (img * k).astype(np.uint8)


class PerlinNoise:
    """Dependency-free 1-D Perlin gradient noise.

    The pillar openings are a smooth "height map": each new opening takes its
    vertical centre from this noise, so the course rolls up and down instead of
    jumping between unrelated random heights.
    """

    def __init__(self, seed=None, octaves=TERRAIN_OCTAVES, gain=TERRAIN_GAIN):
        rng = random.Random(seed)
        p = list(range(256))
        rng.shuffle(p)
        self.perm = p + p
        self.octaves = max(1, int(octaves))
        self.gain = gain

    @staticmethod
    def _fade(t):
        return t * t * t * (t * (t * 6 - 15) + 10)

    def noise(self, x):
        """Perlin noise at x, roughly in -0.7 .. 0.7 (0 at every integer)."""
        xf = math.floor(x)
        x0 = int(xf) & 255
        t = x - xf
        g0 = self.perm[x0] / 127.5 - 1.0
        g1 = self.perm[x0 + 1] / 127.5 - 1.0
        u = self._fade(t)
        return g0 * t * (1.0 - u) + g1 * (t - 1.0) * u

    def fbm(self, x):
        """Fractal (multi-octave) Perlin noise, normalised to roughly -0.6 .. 0.6."""
        total = 0.0
        norm = 0.0
        amp = 1.0
        freq = 1.0
        for i in range(self.octaves):
            total += self.noise(x * freq + i * 13.37) * amp
            norm += amp
            amp *= self.gain
            freq *= 2.0
        return total / norm


def level(score):
    """Difficulty curve: the opening shrinks and the terrain gets rougher."""
    t = min(score, RAMP_SCORE) / RAMP_SCORE
    late = max(0, score - RAMP_SCORE)
    gap = max(GAP_FLOOR, GAP0 - (GAP0 - GAP_MIN) * t - GAP_LATE_SHRINK * late)
    return {
        "gap": gap,
        "terrain": TERRAIN_AMP0 + (TERRAIN_AMP_MAX - TERRAIN_AMP0) * t,
        "t": t,
        "chaos": 0.35 + 0.65 * t,
    }


def spacing_for(speed):
    """Faster pillars are placed a bit farther apart, so you still get time to react."""
    return SPACING0 + (speed - SPEED0) * SPACE_PER_SPEED


def medal_for(score):
    """Index of the best medal earned with this score, or None."""
    got = None
    for i, m in enumerate(MEDALS):
        if score >= m[0]:
            got = i
    return got


def next_medal(score):
    for m in MEDALS:
        if score < m[0]:
            return m
    return None


def draw_medal(img, cx, cy, r, tier, ribbon=True):
    col = MEDALS[tier][2]
    dark = tuple(int(c * .45) for c in col)
    light = tuple(min(255, int(c) + 55) for c in col)
    if ribbon:
        for sgn in (-1, 1):
            pts = np.array([[cx + sgn * r, cy - r * 1.9], [cx + sgn * r * .25, cy - r * 1.9],
                            [cx - sgn * r * .15, cy], [cx + sgn * r * .7, cy]], np.int32)
            cv2.fillPoly(img, [pts], (60, 50, 190), cv2.LINE_AA)
            cv2.polylines(img, [pts], True, INK, 1, cv2.LINE_AA)
    if tier == len(MEDALS) - 1:                                    # top tier is a diamond
        pts = np.array([[cx, cy - r * 1.2], [cx + r * 1.05, cy], [cx, cy + r * 1.2], [cx - r * 1.05, cy]], np.int32)
        cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, dark, 2, cv2.LINE_AA)
        cv2.line(img, (int(cx - r * .45), int(cy)), (int(cx), int(cy - r * .55)), light, 2, cv2.LINE_AA)
    else:
        cv2.circle(img, (int(cx), int(cy)), int(r), col, -1, cv2.LINE_AA)
        cv2.circle(img, (int(cx), int(cy)), int(r), dark, 2, cv2.LINE_AA)
        cv2.circle(img, (int(cx), int(cy)), max(1, int(r * .62)), light, 1, cv2.LINE_AA)


# ======================================================================================
#  Newari-style carved pillar (drawn once)
# ======================================================================================
def _shade(t, x0, x1, y0, y1, k):
    t[y0:y1, x0:x1, :3] = np.clip(t[y0:y1, x0:x1, :3].astype(np.float32) * k, 0, 255).astype(np.uint8)


def _fill(t, x0, x1, y0, y1, color):
    t[y0:y1, x0:x1, :3] = color
    t[y0:y1, x0:x1, 3] = 255


def _side_light(width, lit=1.06, shade=0.8):
    return np.linspace(lit, shade, width, dtype=np.float32)[None, :, None]


def _grain(t, rng, sigma):
    a = t[:, :, 3] > 0
    noise = rng.normal(0, sigma, t.shape[:2])
    t[:, :, :3] = np.where(a[..., None], np.clip(t[:, :, :3] + noise[..., None], 0, 255), t[:, :, :3]).astype(np.uint8)


def _bricks(t, rng, x0, x1, y0, y1, course=5, length=15):
    _fill(t, x0, x1, y0, y1, MORTAR)
    for row, y in enumerate(range(y0, y1, course)):
        offset = 0 if row % 2 == 0 else -length // 2
        for bx in range(x0 + offset, x1, length):
            l, r = max(x0, bx + 1), min(x1, bx + length)
            if r - l < 2:
                continue
            base = BRICK_D if rng.rand() < 0.06 else BRICK
            tone = rng.uniform(0.93, 1.07)
            col = tuple(int(min(255, c * tone + rng.randint(-3, 4))) for c in base)
            _fill(t, l, r, y + 1, min(y1, y + course), col)
            _shade(t, l, r, y + 1, min(y1, y + 2), 1.08)
    t[y0:y1, x0:x1, :3] = np.clip(t[y0:y1, x0:x1, :3] * _side_light(x1 - x0), 0, 255).astype(np.uint8)


def _timber_band(t, x0, x1, y0, h, pitch=5):
    _fill(t, x0, x1, y0, y0 + h, SAL)
    _fill(t, x0, x1, y0, y0 + 1, SAL_L)
    _fill(t, x0, x1, y0 + h - 1, y0 + h, SAL_D)
    tooth, inset = max(2, pitch * 2 // 5), max(3, h // 8)
    for x in range(x0 + 3, x1 - 2, pitch):
        _fill(t, x, x + tooth, y0 + inset, y0 + h - inset, SAL_D)
        _fill(t, x, x + tooth, y0 + inset, y0 + inset + max(1, h // 10), SAL_L)
    t[y0:y0 + h, x0:x1, :3] = np.clip(t[y0:y0 + h, x0:x1, :3] * _side_light(x1 - x0, 1.1, 0.85), 0, 255).astype(np.uint8)


def _window(t, cx, y0, y1, w):
    x0, x1 = cx - w // 2, cx + w // 2
    _fill(t, x0 - 9, x1 + 9, y0, y0 + 4, SAL)
    _fill(t, x0 - 9, x1 + 9, y0, y0 + 1, SAL_L)
    _fill(t, x0 - 9, x0 - 6, y0 + 4, y0 + 5, SAL_D)
    _fill(t, x1 + 6, x1 + 9, y0 + 4, y0 + 5, SAL_D)
    _fill(t, x0 - 9, x1 + 9, y1 - 4, y1, SAL)
    _fill(t, x0 - 9, x1 + 9, y1 - 1, y1, SAL_D)
    _fill(t, x0 - 3, x1 + 3, y0 + 4, y1 - 4, SAL)
    _fill(t, x0 - 3, x0 - 2, y0 + 4, y1 - 4, SAL_L)
    _fill(t, x0, x1, y0 + 6, y1 - 6, VOID)
    inner = t[y0 + 6:y1 - 6, x0:x1]
    hh, ww = inner.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww]
    bars = ((xx + yy) % 5 < 2) | ((xx - yy) % 5 < 2)
    inner[bars, :3] = SAL
    inner[bars & ((xx + yy) % 5 == 0), :3] = SAL_L


def _roof(t, rng):
    eave = 20
    roof = np.array([[PX0, 0], [PX1, 0], [PW - 1, eave], [0, eave]], np.int32)
    cv2.fillPoly(t, [roof], TILE + (255,))
    for y in range(1, eave, 4):
        xl = int(PX0 - PX0 * (y + 3) / eave)
        xr = int(PX1 + (PW - 1 - PX1) * (y + 3) / eave)
        shift = (y // 4) % 2 * 2
        for x in range(xl + shift, xr, 5):
            r = min(xr + 1, x + 5)
            _shade(t, x, r, y, y + 3, rng.uniform(0.88, 1.1))
            _fill(t, x, r, y + 3, y + 4, TILE_D)
            _fill(t, x + 1, min(r, x + 4), y + 3, y + 4, TILE)
            _fill(t, x, x + 1, y, y + 4, TILE_D)
    _fill(t, PX0, PX1, 0, 1, TILE_L)
    _fill(t, 0, PW, eave, eave + 3, SAL_D)
    _fill(t, 0, PW, eave, eave + 1, SAL)


def make_pillar():
    t = np.zeros((H, PW, 4), np.uint8)
    rng = np.random.RandomState(11)
    sx0, sx1 = 12, 72
    _bricks(t, rng, sx0, sx1, 92, H)
    for y in range(240, H - 30, 168):
        _timber_band(t, sx0 - 2, sx1 + 2, y, 9)
    _timber_band(t, 7, 77, 82, 10)
    _bricks(t, rng, 9, 75, 32, 82)
    _window(t, PW // 2, 35, 80, 26)
    _fill(t, 6, 78, 23, 32, SAL_D)
    for x in range(7, 77, 5):
        _fill(t, x, x + 3, 24, 30, SAL)
        _fill(t, x, x + 3, 24, 25, SAL_L)
    _shade(t, 6, 78, 30, 32, 0.6)
    _roof(t, rng)
    for x in (sx0, sx1 - 1):
        _shade(t, x, x + 1, 92, H, 0.4)
    for x in (9, 74):
        _shade(t, x, x + 1, 32, 82, 0.4)
    _grain(t, rng, 3.5)
    return t


def make_plinth():
    pw = PW + 16
    t = np.zeros((46, pw, 4), np.uint8)
    rng = np.random.RandomState(5)
    for (y0, y1, x0, x1, block) in ((14, 20, 7, pw - 7, 0), (20, 32, 3, pw - 3, 26), (32, 46, 0, pw, 34)):
        _fill(t, x0, x1, y0, y1, STONE)
        if block:
            start = x0 + (block // 2 if y0 % 2 else 0) - block
            for bx in range(start, x1, block):
                l, r = max(x0, bx + 1), min(x1, bx + block)
                if r > l:
                    _shade(t, l, r, y0, y1, rng.uniform(0.9, 1.08))
                if x0 < bx < x1:
                    _fill(t, bx, bx + 1, y0, y1, STONE_D)
        _fill(t, x0, x1, y0, y0 + 1, STONE_L)
        _fill(t, x0, x1, y1 - 1, y1, STONE_D)
        t[y0:y1, x0:x1, :3] = np.clip(t[y0:y1, x0:x1, :3] * _side_light(x1 - x0, 1.05, 0.85), 0, 255).astype(np.uint8)
    _grain(t, rng, 6)
    return t


# ======================================================================================
#  assets
# ======================================================================================
def find_asset(stem):
    for ext in ("png", "jpg", "jpeg", "webp", "bmp"):
        p = os.path.join(ASSETS, f"{stem}.{ext}")
        if os.path.isfile(p):
            return p
    return None


def default_background():
    sky = grad(H, W, [(0, (232, 211, 143)), (1, (193, 231, 246))], vertical=True)
    for fx, peak, hw in [(0.125, 300, 170), (0.5, 250, 200), (0.875, 320, 160)]:
        x = int(W * fx)
        cv2.fillPoly(sky, [np.array([[x - hw, 480], [x, peak], [x + hw, 480]], np.int32)], (217, 199, 184), cv2.LINE_AA)
        k = int((480 - peak) * .22)
        cv2.fillPoly(sky, [np.array([[x, peak], [x - int(hw * .22), peak + k], [x + int(hw * .22), peak + k]], np.int32)],
                     (255, 255, 255), cv2.LINE_AA)
    return sky


def cover_crop(img):
    h, w = img.shape[:2]
    s = max(W / w, H / h)
    img = cv2.resize(img, (max(W, round(w * s)), max(H, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    y0, x0 = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
    return img[y0:y0 + H, x0:x0 + W]


def load_background():
    p = find_asset("background")
    img = cv2.imread(p, cv2.IMREAD_COLOR) if p else None
    if img is None:
        print("No assets/background.* found, using the built-in background.")
        return default_background()
    return cover_crop(img).copy()


def load_character():
    S = int(CS * 1.5)                      # padded square so rotation never clips
    sprite = np.zeros((S, S, 4), np.uint8)
    p = find_asset("character")
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED) if p else None
    if img is None:
        print("No assets/character.* found, using the built-in bird.")
        c = S // 2
        cv2.circle(sprite, (c, c), R, (63, 210, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(sprite, (c + 7, c - 6), 6, (255, 255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(sprite, (c + 9, c - 6), 3, (58, 43, 29, 255), -1, cv2.LINE_AA)
        cv2.fillPoly(sprite, [np.array([[c + R - 2, c - 2], [c + R + 12, c + 3], [c + R - 2, c + 9]], np.int32)],
                     (61, 122, 255, 255), cv2.LINE_AA)
        return sprite
    img = to_bgra(img)
    h, w = img.shape[:2]
    if ROUND_CROP:
        s = CS / min(w, h)
        img = cv2.resize(img, (max(CS, round(w * s)), max(CS, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        y0, x0 = (img.shape[0] - CS) // 2, (img.shape[1] - CS) // 2
        img = img[y0:y0 + CS, x0:x0 + CS].copy()
        mask = np.zeros((CS, CS), np.uint8)
        cv2.circle(mask, (CS // 2, CS // 2), CS // 2 - 1, 255, -1, cv2.LINE_AA)
        img[:, :, 3] = (img[:, :, 3].astype(np.uint16) * mask // 255).astype(np.uint8)
        cv2.circle(img, (CS // 2, CS // 2), CS // 2 - 2, CREAM + (255,), 2, cv2.LINE_AA)
    else:
        s = CS / max(w, h)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    y0, x0 = (S - h) // 2, (S - w) // 2
    sprite[y0:y0 + h, x0:x0 + w] = img
    return sprite


def load_assets():
    _card_backdrop()
    pillar, plinth = make_pillar(), make_plinth()
    bg = load_background()
    return {"bg": bg, "bg_dim": (bg * 0.3).astype(np.uint8), "tint": np.full((H, W, 3), (40, 110, 235), np.uint8),
            "sprite": load_character(),
            "pillar": pillar, "pillar_f": pillar[::-1].copy(),
            "plinth": plinth, "plinth_f": plinth[::-1].copy()}


# ======================================================================================
#  sound (no files needed: all effects are generated, needs `pip install pygame-ce`)
# ======================================================================================
SR = 44100


def _tone(f0, dur, vol=.5, f1=None, decay=5.0, kind="sine"):
    n = int(SR * dur)
    t = np.arange(n) / SR
    f = np.linspace(f0, f1 if f1 else f0, n)
    w = np.sin(2 * np.pi * np.cumsum(f) / SR)
    if kind == "square":
        w = .6 * np.sign(w) + .4 * w                          # chunky arcade feel
    env = np.minimum(1, t / .004) * np.exp(-decay * t / dur)
    return w * env * vol


def synth():
    """All sound effects as float arrays in -1..1."""
    n = int(SR * .4)
    noise = np.random.RandomState(1).uniform(-1, 1, n) * np.exp(-9 * np.arange(n) / SR / .4) * .5
    return {
        "point": np.concatenate([_tone(880, .07, .35, kind="square"), _tone(1320, .11, .35, kind="square")]),
        "tick": _tone(660, .08, .4, decay=7),
        "go": _tone(990, .25, .45, decay=4),
        "click": _tone(520, .05, .3, decay=8),
        "milestone": np.concatenate([_tone(660, .08, .4), _tone(880, .08, .4), _tone(1100, .16, .4)]),
        "medal": np.concatenate([_tone(523, .1, .45), _tone(659, .1, .45), _tone(784, .1, .45),
                                 _tone(1047, .35, .5, decay=3)]),
        "hit": noise + _tone(220, .4, .6, f1=60, decay=6),
    }


class Sfx:
    def __init__(self):
        self.on, self.snd = True, {}
        try:
            import pygame
            pygame.mixer.pre_init(SR, -16, 2, 512)
            pygame.mixer.init()
            freq, fmt, ch = pygame.mixer.get_init()
            if fmt != -16 or ch not in (1, 2):
                raise RuntimeError("unsupported audio format")
            for name, w in synth().items():
                if freq != SR:                                # resample if the sound card runs at another rate
                    w = np.interp(np.linspace(0, len(w) - 1, int(len(w) * freq / SR)), np.arange(len(w)), w)
                pcm = (np.clip(w, -1, 1) * 32767 * .6).astype(np.int16)
                if ch == 2:
                    pcm = np.repeat(pcm[:, None], 2, axis=1)
                self.snd[name] = pygame.mixer.Sound(buffer=pcm.tobytes())
        except Exception as e:                                # no pygame / no audio device: game still works
            print(f"Sound is off ({e}). Install it with: pip install pygame-ce")
            self.snd = {}

    def play(self, name):
        if self.on and name in self.snd:
            self.snd[name].play()


# ======================================================================================
#  leaderboard (saved to leaderboard.json next to the game)
# ======================================================================================
NAME_CHARS = set(string.ascii_letters + string.digits + " -_.'")
_LEET = str.maketrans("0134578@$", "oieastbas")


def name_ok(name):
    low = name.lower().translate(_LEET)
    squashed = "".join(c for c in low if c.isalpha())
    words = ["".join(c for c in w if c.isalpha()) for w in low.split()]
    return not (any(b in squashed for b in BLOCK_SUBSTR) or any(w in BLOCK_WORD for w in words))


class Leaderboard:
    def __init__(self, path):
        self.path, self.runs, self.sens, self.version = path, [], SENS_DEFAULT, 0
        self.load()

    def load(self):
        if not os.path.isfile(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                d = json.load(fh)
            for r in d.get("runs", []):
                self.runs.append({"name": str(r["name"])[:NAME_MAX], "score": int(r["score"]), "t": float(r.get("t", 0))})
            self.sens = max(1, min(10, int(d.get("sens", SENS_DEFAULT))))
        except Exception:
            self.runs = []
            try:
                os.replace(self.path, self.path + ".bak")
            except OSError:
                pass
            print("leaderboard.json could not be read, a backup was kept as leaderboard.json.bak")

    def save(self):
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"sens": self.sens, "runs": self.runs}, fh, indent=1)
            os.replace(tmp, self.path)                       # replace in one step so a crash can't corrupt it
        except OSError as e:
            print("Could not save leaderboard:", e)

    def add(self, name, score):
        self.runs.append({"name": name, "score": int(score), "t": time.time()})
        self.version += 1
        self.save()

    def reset(self):
        backup = ""
        if self.runs:
            folder = os.path.join(os.path.dirname(os.path.abspath(self.path)), "leaderboard_backups")
            backup = os.path.join(folder, f"leaderboard_{datetime.now():%Y-%m-%d_%H-%M-%S}.json")
            try:
                os.makedirs(folder, exist_ok=True)
                with open(backup, "w", encoding="utf-8") as fh:
                    json.dump({"sens": self.sens, "runs": self.runs}, fh, indent=1)
            except OSError as e:
                print("Could not back up the leaderboard, so it was not cleared:", e)
                return None
            print("Old leaderboard backed up to", backup)
        self.runs = []
        self.version += 1
        self.save()
        return backup

    def best(self):
        """Best run per name (case-insensitive), highest first; ties go to whoever got there first."""
        top = {}
        for r in self.runs:
            k = r["name"].strip().casefold()
            if k not in top or (r["score"], -r["t"]) > (top[k]["score"], -top[k]["t"]):
                top[k] = r
        return sorted(top.values(), key=lambda r: (-r["score"], r["t"]))

    def rank_for_score(self, score):
        return 1 + sum(1 for b in self.best() if b["score"] >= score)

    def entry_for(self, name):
        for i, b in enumerate(self.best()):
            if b["name"].strip().casefold() == name.strip().casefold():
                return i + 1, b
        return None, None


# ======================================================================================
#  drawing
# ======================================================================================
def draw_bird(f, A, y, tilt, x=BX):
    S = A["sprite"].shape[0]
    M = cv2.getRotationMatrix2D((S / 2, S / 2), -math.degrees(tilt * 0.6), 1.0)
    spr = cv2.warpAffine(A["sprite"], M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(0, 0, 0, 0))
    overlay(f, spr, int(x - S // 2), int(y) - S // 2)


def render(A, pipes, bird_x, bird_y, tilt, score, bg=None, show_score=True):
    if bg is not None:                                        # live camera background
        f = cv2.convertScaleAbs(bg, alpha=CAM_DIM)
    else:
        t = min(score, 40) / 40                               # static background slowly turns to dusk
        f = A["bg"].copy() if t == 0 else cv2.addWeighted(A["bg"], 1 - .3 * t, A["tint"], .3 * t, 0)
    for p in pipes:
        x = int(p["x"])
        top_h, bot_y = int(p["gap_y"] - p["gap"] / 2), int(p["gap_y"] + p["gap"] / 2)
        overlay(f, A["pillar"], x, bot_y)                     # lower pillar
        overlay(f, A["plinth"], x - 8, H - 46)
        overlay(f, A["pillar_f"], x, top_h - H)               # upper pillar (flipped)
        overlay(f, A["plinth_f"], x - 8, 0)
    draw_bird(f, A, bird_y, tilt, x=bird_x)
    if show_score:
        text(f, str(score), (W // 2, 80), 1.8, 3)
    return f


def col_x(x):
    return (W - COL_W) // 2 + x


def draw_board(A, rows, hl=None, title="LEADERBOARD", sub=None, footer=None, bg=None):
    f = bg.copy() if bg is not None else A["bg_dim"].copy()
    text(f, title, (W // 2, 55), 1.1, 2)
    cv2.line(f, (col_x(60), 85), (col_x(COL_W - 60), 85), BRASS, 2, cv2.LINE_AA)
    if sub:
        text(f, sub, (W // 2, 112), 0.65, 1, BRASS_L)
    if not rows:
        text(f, "No scores yet", (W // 2, 300), 0.9, 1)
        text(f, "Be the first!", (W // 2, 345), 0.8, 1, BRASS_L)
    rank_cols = [(40, 200, 255), (192, 192, 192), (50, 127, 205)]
    for i, r in enumerate(rows[:10]):
        cy = 150 + i * 44
        mine = hl is not None and r["name"].strip().casefold() == hl.strip().casefold()
        bar = np.zeros((38, COL_W - 60, 3), np.uint8)
        bar[:] = BRASS_D if mine else ((20, 30, 46) if i % 2 == 0 else (30, 42, 62))
        f[cy - 19:cy + 19, col_x(30):col_x(COL_W - 30)] = bar
        text_l(f, str(i + 1), col_x(44), cy, 0.8, 2, rank_cols[i] if i < 3 else CREAM)
        text_l(f, r["name"], col_x(90), cy, 0.7, 1)
        m = medal_for(r["score"])
        if m is not None:
            draw_medal(f, col_x(COL_W - 120), cy, 8, m, ribbon=False)
        text_r(f, str(r["score"]), col_x(COL_W - 44), cy, 0.8, 2, BRASS_L)
    if footer:
        text(f, footer, (W // 2, H - 28), 0.55, 1)
    return f


def _tile_rows(t, rng, x0, x1, y0, y1, row_h, tile_w):
    _fill(t, x0, x1, y0, y1, TILE)
    for row, y in enumerate(range(y0, y1, row_h)):
        yb = min(y1, y + row_h)
        for x in range(x0 - (row % 2) * tile_w // 2, x1, tile_w):
            l, r = max(x0, x), min(x1, x + tile_w)
            if r <= l:
                continue
            _shade(t, l, r, y, yb, rng.uniform(0.85, 1.12))
            _shade(t, l, r, y, y + max(1, row_h // 6), 1.15)
            _fill(t, l, min(r, l + max(1, tile_w // 14)), y, yb, TILE_D)
            cv2.ellipse(t, ((l + r) // 2, yb - row_h // 4), (max(2, (r - l) // 2 - 3), row_h // 4), 0, 0, 180,
                        TILE_D + (255,), max(2, row_h // 8), cv2.LINE_AA)


def _stone_steps(t, rng, y0, steps):
    y = y0
    for i, (inset, h) in enumerate(steps):
        x0, x1 = inset, t.shape[1] - inset
        _fill(t, x0, x1, y, y + h, STONE)
        for bx in range(x0 - (i % 2) * 90, x1, 180):
            l, r = max(x0, bx + 2), min(x1, bx + 180)
            if r > l:
                _shade(t, l, r, y, y + h, rng.uniform(0.9, 1.08))
            if x0 < bx < x1:
                _fill(t, bx, bx + 2, y, y + h, STONE_D)
        _fill(t, x0, x1, y, y + 3, STONE_L)
        _fill(t, x0, x1, y + h - 4, y + h, STONE_D)
        y += h


@lru_cache(maxsize=1)
def _card_backdrop():
    t = np.zeros((CARD_H, CARD_W, 4), np.uint8)
    rng = np.random.RandomState(21)
    _bricks(t, rng, 0, CARD_W, 0, CARD_H, course=24, length=72)
    t[:, :, :3] = (t[:, :, :3] * 0.36).astype(np.uint8)
    _tile_rows(t, rng, 0, CARD_W, 0, 120, 30, 46)
    _timber_band(t, 0, CARD_W, 120, 34, pitch=24)
    _shade(t, 0, CARD_W, 154, 178, 0.55)
    _timber_band(t, 0, CARD_W, CARD_H - 150, 30, pitch=24)
    _stone_steps(t, rng, CARD_H - 120, [(40, 50), (0, 70)])
    _grain(t, rng, 3.0)
    yy, xx = np.mgrid[0:CARD_H, 0:CARD_W].astype(np.float32)
    vignette = 1.0 - 0.35 * (((xx - CARD_W / 2) / (CARD_W / 2)) ** 2 + ((yy - CARD_H / 2) / (CARD_H / 2)) ** 2) / 2
    t[:, :, :3] = np.clip(t[:, :, :3] * vignette[..., None], 0, 255).astype(np.uint8)
    return t


def _dentils(t, x0, x1, y0, h, tooth=20, gap=12):
    _fill(t, x0, x1, y0, y0 + h, SAL_D)
    for x in range(x0 + gap // 2, x1 - tooth, tooth + gap):
        _fill(t, x, x + tooth, y0 + 3, y0 + h - 5, SAL_L)
        _fill(t, x + tooth - 4, x + tooth, y0 + 3, y0 + h - 5, SAL)
        _fill(t, x, x + tooth, y0 + h - 5, y0 + h - 3, SAL_D)


def _beam(t, x0, x1, y0, h, ear):
    _fill(t, x0, x1, y0, y0 + h, SAL_L)
    _fill(t, x0, x1, y0, y0 + 3, CARD_WOOD_L)
    _fill(t, x0, x1, y0 + h - 3, y0 + h, SAL_D)
    for x in (x0, x1 - ear):
        _shade(t, x, x + ear, y0 + 3, y0 + h - 3, 0.82)
        _fill(t, x + ear // 2 - 2, x + ear // 2 + 2, y0 + 6, y0 + h - 6, SAL_D)


def _window_frame(t, x0, y0, x1, y1, frame=26, ear=70, beam=30, teeth=26):
    _fill(t, x0 - frame - 4, x1 + frame + 4, y0 - frame - 4, y1 + frame + 4, SAL_D)
    _fill(t, x0 - frame, x1 + frame, y0 - frame, y1 + frame, SAL_L)
    _fill(t, x0 - frame, x1 + frame, y0 - frame, y0 - frame + 3, CARD_WOOD_L)
    _fill(t, x0 - frame, x0 - frame + 3, y0 - frame, y1 + frame, CARD_WOOD_L)
    for inset in (8, 16):
        cv2.rectangle(t, (x0 - frame + inset, y0 - frame + inset), (x1 + frame - inset - 1, y1 + frame - inset - 1),
                      SAL_D + (255,), 2)
    _fill(t, x0 - 3, x1 + 3, y0 - 3, y1 + 3, SAL_D)
    lx0, lx1 = x0 - frame - ear, x1 + frame + ear
    _dentils(t, lx0 + 12, lx1 - 12, y0 - frame - beam - teeth, teeth)
    _beam(t, lx0, lx1, y0 - frame - beam, beam, ear)
    _beam(t, lx0, lx1, y1 + frame, beam, ear)
    _fill(t, lx0 + 8, lx1 - 8, y1 + frame + beam, y1 + frame + beam + 8, SAL_D)


@lru_cache(maxsize=4)
def _character_art(size):
    p = find_asset("character")
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED) if p else None
    if img is None:
        return None
    img = to_bgra(img)
    s = size / max(img.shape[:2])
    return cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def _death_photo(frame, cx, cy, w, h):
    fh, fw = frame.shape[:2]
    cw = min(fw, round(fh * w / h))
    ch = min(fh, round(cw * h / w))
    x0 = int(max(0, min(fw - cw, cx - cw / 2)))
    y0 = int(max(0, min(fh - ch, cy - ch / 2)))
    photo = cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(photo, (0, 0), 2.0)
    return cv2.addWeighted(photo, 1.35, soft, -0.35, 0)


def _text_width(s, scale, th):
    kind = "bold" if th >= 2 else "medium"
    f = _font(kind, max(10, int(round(scale * 32))))
    if f is None:
        return cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, scale, th)[0][0]
    return int(f.getlength(s))


def make_card(A, death, name=None):
    t = _card_backdrop().copy()
    cx = CARD_W // 2
    px0, py0 = (CARD_W - CARD_PHOTO_W) // 2, 462
    px1, py1 = px0 + CARD_PHOTO_W, py0 + CARD_PHOTO_H
    _window_frame(t, px0, py0, px1, py1)
    card = t[:, :, :3].copy()
    card[py0:py1, px0:px1] = _death_photo(death["frame"], death["x"], death["y"], CARD_PHOTO_W, CARD_PHOTO_H)
    stamp = death["when"].strftime("%d %b %Y  %H:%M").upper()
    text_r(card, "TIME OF DEATH", px1 - 26, py1 - 82, 0.7, 1, CARD_STAMP)
    text_r(card, stamp, px1 - 26, py1 - 42, 1.05, 2, CARD_STAMP)

    text(card, "KHWOPPY BIRD", (cx, 258), 2.7, 3)
    text(card, "Fly with your nose!", (cx, 328), 1.2, 1, BRASS_L)
    art = _character_art(CARD_MASCOT)
    if art is None:
        art = cv2.resize(A["sprite"], (CARD_MASCOT, CARD_MASCOT), interpolation=cv2.INTER_CUBIC)
    overlay(card, art, px1 + 70 - art.shape[1] // 2, py0 - 74 - art.shape[0] + 20)

    y = py1 + 112
    if name:
        text(card, name, (cx, y), 1.5, 2)
        y += 96
    else:
        y += 50
    score = str(death["score"])
    m = medal_for(death["score"])
    sw = _text_width(score, 3.4, 3)
    medal_r, gap = 40, 34
    left = cx - (sw + (2 * medal_r + gap if m is not None else 0)) // 2
    if m is not None:
        draw_medal(card, left + medal_r, y + 10, medal_r, m)
        left += 2 * medal_r + gap
    text_l(card, score, left, y, 3.4, 3, BRASS_L)
    air = f"{death['flew']:.1f} s in the air"
    stats = f"{MEDALS[m][1]} MEDAL  \u00b7  {air}" if m is not None else air
    text(card, stats, (cx, y + 84), 0.95, 1, MEDALS[m][2] if m is not None else CREAM)

    text(card, "Can you beat my score?", (cx, CARD_H - 226), 1.15, 2)
    tag = "  \u00b7  ".join(s for s in (SHARE_TAG, SHARE_EVENT) if s)
    if tag:
        text(card, tag, (cx, CARD_H - 176), 0.95, 1, BRASS_L)
    return card


def card_filename(no, when, score, name=None):
    tag = re.sub(r"[^A-Za-z0-9_-]+", "-", name or "").strip("-")
    return f"{no:04d}_{when:%Y-%m-%d_%H-%M-%S}_{score}pts" + (f"_{tag}" if tag else "") + ".jpg"


def next_shot_number(folder):
    try:
        names = os.listdir(folder)
    except OSError:
        return 1
    return max((int(m.group(1)) for n in names if (m := re.match(r"(\d+)_", n))), default=0) + 1


def write_card(path, card):
    ok, buf = cv2.imencode(".jpg", card, [cv2.IMWRITE_JPEG_QUALITY, CARD_JPEG_QUALITY])
    if not ok:
        print("Could not encode share card:", path)
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(buf.tobytes())
        print("Saved share card:", path)
    except OSError as e:
        print("Could not save share card:", e)

SHARE_PAGE = string.Template("""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Khwoppy Bird photo</title>
<style>
body { margin: 0; background: #20160f; color: #fdf6e3; font-family: system-ui, sans-serif; text-align: center; }
main { max-width: 480px; margin: 0 auto; padding: 16px; }
img { display: block; width: 100%; border-radius: 8px; }
a { display: block; margin: 16px 0; padding: 14px; border-radius: 999px; background: #e1be6e; color: #20160f;
    font-weight: 700; text-decoration: none; }
p { color: #d9c7a6; line-height: 1.5; }
</style>
</head>
<body>
<main>
<img src="$img" alt="Khwoppy Bird photo">
<a href="$img" download="$name">Save photo</a>
<p>On iPhone, tap and hold the photo, then tap <b>Save to Photos</b>.<br>$tagline</p>
</main>
</body>
</html>
""")


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()
    return None if ip.startswith("127.") else ip


class ShareServer:
    def __init__(self, folder, port):
        self.folder, self.links = folder, {}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                owner.respond(self)

            def log_message(self, *args):
                pass

        self.httpd = None
        for p in range(port, port + 10):
            try:
                self.httpd = ThreadingHTTPServer(("0.0.0.0", p), Handler)
                break
            except OSError:
                continue
        if self.httpd is None:
            raise OSError(f"ports {port}-{port + 9} are all in use")
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def publish(self, filename):
        ip = lan_ip()
        if ip is None:
            return None
        token = secrets.token_urlsafe(6)
        self.links[token] = filename
        return f"http://{ip}:{self.port}/p/{token}"

    def respond(self, req):
        m = re.fullmatch(r"/p/([A-Za-z0-9_-]+)(\.jpg)?", req.path.split("?")[0])
        name = self.links.get(m.group(1)) if m else None
        body, kind = None, "text/html; charset=utf-8"
        if name and m.group(2):
            try:
                with open(os.path.join(self.folder, name), "rb") as fh:
                    body, kind = fh.read(), "image/jpeg"
            except OSError:
                body = None
        elif name:
            tagline = f"Post it to your story with {SHARE_TAG}!" if SHARE_TAG else "Post it to your story!"
            body = SHARE_PAGE.substitute(img=f"/p/{m.group(1)}.jpg", name=name, tagline=tagline).encode()
        if body is None:
            req.send_error(404)
            return
        req.send_response(200)
        req.send_header("Content-Type", kind)
        req.send_header("Content-Length", str(len(body)))
        req.send_header("Cache-Control", "no-store")
        req.end_headers()
        req.wfile.write(body)

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def qr_image(url, target):
    m = cv2.QRCodeEncoder.create().encode(url)
    side = m.shape[0] * max(1, target // m.shape[0])
    return cv2.cvtColor(cv2.resize(m, (side, side), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


def open_file(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        print("Could not open the photo:", e)
        return False
    return True

# ======================================================================================
#  the game itself (all the state + rules)
# ======================================================================================
class Game:
    def __init__(self, A, lb, sfx, use_mouse, share=None):
        self.A, self.lb, self.sfx, self.use_mouse = A, lb, sfx, use_mouse
        self.share = share
        self.state, self.mode = "menu", "practice"
        self.now = self.menu_t0 = time.time()
        self.samples, self.sizes, self.move_samples = [], [], []
        self.xs = []
        self.face = None
        self.camera_bg = None                                  # latest full-screen camera frame
        self.cam_center = None                                 # calibrated nose position in the camera
        self.mouse_x, self.mouse_y = W / 2, H / 2
        self.play_lo, self.play_hi = H * 0.28, H * 0.72        # vertical area the nose can reach
        self.lock = None
        self.lock_t = 0.0
        self.best = self.fin = 0
        self.timer, self.last_n = 0.0, None
        self.toast = ("", 0)
        self.name_buf = self.name_err = self.note = self.board_msg = ""
        self.name_t, self.hl, self.board_next = 0, None, False
        self.full = self.quit = False
        self.photos = SHARE_PHOTOS
        self.death = self.card_view = None
        self.after_share = "over"
        self.shot_no = next_shot_number(SHOTS_DIR)
        self.reset_run()

    # ---- flow helpers ----
    def reset_run(self):
        self.bird_x, self.bird_y = W / 2, H / 2
        self.tilt, self.pipes, self.score, self.spawned = 0.0, [], 0, 0
        self.speed = SPEED0
        self.popups = []
        self.run_t = 0.0
        self.rng = random.Random()                             # fresh course every run
        self.terrain = PerlinNoise(self.rng.randrange(1 << 30),
                                   self.rng.randint(3, 5), self.rng.uniform(0.45, 0.65))
        self.terrain_x = self.rng.uniform(0.0, 256.0)
        self.terrain_scale = self.rng.uniform(TERRAIN_SCALE_MIN, TERRAIN_SCALE_MAX)
        self.pattern, self.pattern_left = "smooth", 0
        self.zig_dir = self.rng.choice((-1, 1))
        self.stair_dir = self.rng.choice((-1, 1))
        self.last_center = (self.play_lo + self.play_hi) / 2
        self.next_spacing = self.rng.uniform(SPACING0 * 1.15, SPACING0 * 1.30)

    def background(self, dimmed=False):
        """Live camera frame when available, otherwise the painted backdrop."""
        if self.camera_bg is not None:
            f = cv2.convertScaleAbs(self.camera_bg, alpha=CAM_DIM)
            if dimmed:
                dim(f, .45)
            return f
        return self.A["bg_dim"].copy() if dimmed else self.A["bg"].copy()

    def begin_player(self):
        """Start a turn: calibrate on this player's face, then count down."""
        self.reset_run()
        self.lock = None
        if self.use_mouse:
            self.start_count()
        else:
            self.samples, self.sizes, self.xs, self.move_samples, self.state = [], [], [], [], "calib"

    def start_count(self):
        self.reset_run()
        self.last_center = (self.play_lo + self.play_hi) / 2
        self.timer, self.last_n, self.state = 0.0, None, "count"

    def go_menu(self, now):
        self.save_card(now, show=False)
        self.state, self.menu_t0 = "menu", now
        self.lock = None
        self.reset_run()

    def say(self, msg, now, secs=1.6):
        self.toast = (msg, now + secs)

    def popup(self, msg, tier=None, color=CREAM):
        self.popups.append({"t": msg, "age": 0.0, "life": 80.0, "tier": tier, "col": color})

    def _pick_pattern(self, lv):
        """Choose the next stretch of course shape, never repeating the previous one."""
        pool = ["smooth", "zigzag", "stair", "random"]
        weights = [max(1.0, 4.0 - 3.0 * lv["t"]), 1.0 + lv["t"],
                   1.0 + lv["t"], 1.0 + 1.5 * lv["t"]]
        if self.score >= 5:
            pool.append("pinch")
            weights.append(0.7 + 1.3 * lv["t"])
        choices = [(p, w) for p, w in zip(pool, weights) if p != self.pattern]
        if not choices:
            choices = list(zip(pool, weights))
        r = self.rng.uniform(0.0, sum(w for _, w in choices))
        for p, w in choices:
            r -= w
            if r <= 0:
                return p
        return choices[-1][0]

    def _next_spacing(self, lv):
        """Distance to the next pillar: tighter at higher scores, with random variation."""
        base = spacing_for(self.speed) * (1.0 - 0.20 * lv["t"])
        spacing = self.rng.uniform(base * 0.84, base * 1.12)
        if self.score >= 6 and self.spawned >= WARM_PILLARS and self.rng.random() < 0.18:
            spacing *= 0.78                                    # occasional close pair
        return max(MIN_SPACING, spacing)

    def new_pipe(self):
        lv = level(self.score)
        gap = lv["gap"] + (WARM_GAP_BONUS if self.spawned < WARM_PILLARS else 0)
        if self.spawned >= WARM_PILLARS:
            gap *= self.rng.uniform(0.94, 1.06)                # no two openings are exactly alike
            if self.rng.random() < 0.08 + 0.17 * lv["t"]:
                gap *= 0.90                                    # random squeeze
        gap = max(GAP_FLOOR, min(GAP0 + WARM_GAP_BONUS, gap))

        # Allow gap centres a little beyond the measured nose range: the player
        # only needs to reach the near edge of the opening, not its centre.
        edge = R * .85 + 10
        lo = self.play_lo - gap / 2 + edge
        hi = self.play_hi + gap / 2 - edge
        lo = max(lo, gap / 2 + 10)                         # keep the whole opening on screen
        hi = min(hi, H - gap / 2 - 10)
        if lo >= hi:
            lo = hi = max(gap / 2 + 10, min(H - gap / 2 - 10, (self.play_lo + self.play_hi) / 2))

        # Switch to a new course shape now and then. Each pattern lasts only a
        # short random stretch and is never chosen twice in a row, so the
        # layout never settles into a rhythm.
        if self.spawned < WARM_PILLARS:
            self.pattern = "smooth"
        elif self.pattern_left <= 0:
            self.pattern = self._pick_pattern(lv)
            self.pattern_left = (self.rng.randint(2, 5) if lv["t"] < .5 else self.rng.randint(1, 3))
        self.pattern_left -= 1

        mid, span = (lo + hi) / 2, (hi - lo) / 2
        if self.pattern == "zigzag":
            target = mid + self.zig_dir * span * (0.55 + 0.35 * lv["t"])
            self.zig_dir *= -1
        elif self.pattern == "stair":
            step = span * (0.30 + 0.25 * lv["t"])
            target = self.last_center + self.stair_dir * step
            if not lo <= target <= hi:                      # hit the edge: turn around
                self.stair_dir *= -1
                target = self.last_center + self.stair_dir * step
        elif self.pattern == "random":
            target = self.rng.uniform(lo, hi)
        elif self.pattern == "pinch":
            edge_y = lo if self.last_center > mid else hi
            target = edge_y + self.rng.uniform(-0.15, 0.15) * span * lv["chaos"]
        else:                                                # smooth rolling hills
            n = math.tanh(self.terrain.fbm(self.terrain_x) * TERRAIN_CONTRAST)
            target = mid + n * span * lv["terrain"]
        self.terrain_x += self.terrain_scale

        # A little jitter breaks up any obvious repetition.
        target += self.rng.uniform(-0.10, 0.10) * span * lv["terrain"]

        prev = self.last_center
        jump = max(130, 255 - (self.speed - SPEED0) * 28)   # fast pillars can't jump as far up/down
        target = max(prev - jump, min(prev + jump, target))  # keep every opening reachable
        target = max(lo, min(hi, target))
        self.last_center = target

        self.spawned += 1
        self.next_spacing = self._next_spacing(lv)
        return {"x": float(W), "gap_y": target, "gap": gap, "passed": False}

    def scored(self):
        self.score += 1
        sc = self.score
        if sc % 5 == 0:
            tier = next((i for i, m in enumerate(MEDALS) if m[0] == sc), None)
            if tier is not None:
                self.popup(f"{MEDALS[tier][1]} MEDAL!", tier, MEDALS[tier][2])
                self.sfx.play("medal")
            else:
                words = ["", "Nice!", "Great!", "Awesome!", "Wow!", "Incredible!", "Unstoppable!", "Legendary!"]
                self.popup(words[min(sc // 5, len(words) - 1)])
                self.sfx.play("milestone")
        else:
            self.sfx.play("point")

    def after_death(self, now):
        if self.mode == "practice":
            self.state = "over"
        elif self.fin > 0:
            self.state, self.name_buf, self.name_err, self.name_t = "name", "", "", now
            return
        else:
            self.note, self.state = "No score this time", "next"
        self.save_card(now)

    def capture_death(self):
        if not self.photos:
            self.death = None
            return
        frame = render(self.A, self.pipes, self.bird_x, self.bird_y, self.tilt, self.score, self.camera_bg, False)
        self.death = {"frame": frame, "x": self.bird_x, "y": self.bird_y, "score": self.score,
                      "flew": self.run_t, "when": datetime.now()}

    def save_card(self, now, name=None, show=True):
        death, self.death = self.death, None
        if death is None:
            return
        no, self.shot_no = self.shot_no, self.shot_no + 1
        filename = card_filename(no, death["when"], death["score"], name)
        path = os.path.join(SHOTS_DIR, filename)
        card = make_card(self.A, death, name)
        threading.Thread(target=write_card, args=(path, card)).start()
        if not show:
            self.say(f"Photo #{no:04d} saved", now, 5)
            return
        url = self.share.publish(filename) if self.share else None
        self.card_view = {"no": no, "path": path, "url": url, "card": card, "previews": {},
                          "qr": qr_image(url, 200) if url else None}
        self.after_share, self.state = self.state, "share"

    # ---- per-frame update ----
    def _track(self, dt, face):
        """Move the mascot onto the player's nose (or the mouse)."""
        if self.use_mouse:
            tx, ty = self.mouse_x, self.mouse_y
        elif face is not None:
            tx, ty = face[3], face[4]                           # already mapped to game pixels
        else:
            return False
        sens = getattr(self.lb, "sens", SENS_DEFAULT)
        k = min(1.0, (FOLLOW + 0.055 * sens) * dt)
        self.bird_x += (tx - self.bird_x) * k
        self.bird_y += (ty - self.bird_y) * k
        self.bird_x = max(R, min(W - R, self.bird_x))
        self.bird_y = max(R, min(H - R, self.bird_y))
        return True

    def update(self, dt, now, face):
        """face = (nose_x, nose_y, face_size, game_x, game_y), or None if no face was found."""
        self.now, self.face = now, face
        for p in self.popups:
            p["age"] += dt
        self.popups = [p for p in self.popups if p["age"] < p["life"]]
        st = self.state

        if st in ("calib", "calib_move", "count"):
            self._track(dt, face)

        if st == "calib":
            if face is not None:
                nx, ny, fs = face[0], face[1], face[2]
                if self.samples and abs(ny - sum(self.samples) / len(self.samples)) > 0.04:
                    self.samples, self.sizes, self.xs = [], [], []   # they moved: start counting again
                self.samples.append(ny)
                self.sizes.append(fs)
                self.xs.append(nx)
            if len(self.samples) >= CALIB_FRAMES:
                self.cam_center = (sum(self.xs) / len(self.xs), sum(self.samples) / len(self.samples))
                self.move_samples = []
                self.state = "calib_move"                       # now measure how far the nose can move

        elif st == "calib_move":
            if face is not None:
                self.move_samples.append(face[4])
            if len(self.move_samples) >= CALIB_MOVE_FRAMES:
                ys = self.move_samples
                lo, hi = min(ys), max(ys)
                if hi - lo < CALIB_MIN_SPAN:                   # they barely moved: use a sane minimum
                    mid = (lo + hi) / 2
                    lo, hi = mid - CALIB_MIN_SPAN / 2, mid + CALIB_MIN_SPAN / 2
                pad = max(16.0, (hi - lo) * 0.08)
                self.play_lo = max(R, lo - pad)
                self.play_hi = min(H - R, hi + pad)
                self.start_count()

        elif st == "count":
            self.timer += dt
            n = 3 - int(self.timer // COUNT_STEP)
            if n != self.last_n and n > 0:
                self.sfx.play("tick")
            self.last_n = n
            if n <= 0:
                self.state = "play"
                self.sfx.play("go")
                self.popup("GO!")

        elif st == "play":
            if not self.use_mouse and face is None:
                return                                          # face lost: pause the whole game (fair!)
            self.run_t += dt / 60
            prev_x, prev = self.bird_x, self.bird_y
            self._track(dt, face)
            self.tilt = max(-0.5, min(0.7, (self.bird_y - prev) * 0.08))
            if self.score < SPEED_RAMP_SCORE:                   # first points: a little faster with every point
                self.speed = SPEED0 + (SPEED_AT_RAMP - SPEED0) * self.score / SPEED_RAMP_SCORE
            else:                                               # after that: speed keeps scaling with the score
                by_score = SPEED_AT_RAMP + (self.score - SPEED_RAMP_SCORE) * SPEED_PER_POINT
                self.speed = min(SPEED_MAX, by_score)
            if not self.pipes or self.pipes[-1]["x"] < W - PASS_W - (self.next_spacing - PASS_W) * W / BASE_W:
                self.pipes.append(self.new_pipe())
            speed = self.speed * dt * W / BASE_W
            x_lo = min(prev_x, self.bird_x) - R * .85            # swept horizontally, so a fast nose
            x_hi = max(prev_x, self.bird_x) + R * .85            # cannot tunnel through a pillar
            for p in self.pipes:
                p["x"] -= speed
                if not p["passed"] and p["x"] + PX1 < self.bird_x - R:
                    p["passed"] = True
                    self.scored()
                half = p["gap"] / 2
                hit_x = p["x"] + PX0 < x_hi and p["x"] + speed + PX1 > x_lo
                if hit_x and (self.bird_y - R * .85 < p["gap_y"] - half or self.bird_y + R * .85 > p["gap_y"] + half):
                    self.fin = self.score
                    self.best = max(self.best, self.score)
                    self.capture_death()
                    self.state, self.timer = "dying", 0.0
                    self.sfx.play("hit")
                    break
            self.pipes = [p for p in self.pipes if p["x"] > -PW]

        elif st == "dying":
            self.timer += dt
            if self.timer >= 30:
                self.after_death(now)

        elif st == "name" and now - self.name_t > NAME_TIMEOUT:
            self.note, self.state = "Score not saved", "next"
            self.save_card(now)

    def track(self, faces, now, aspect):
        if self.lock is not None and now - self.lock_t > RELOCK_S:
            self.lock = None
        if self.lock is None:
            pick = max(faces, key=lambda c: c[2], default=None)
        else:
            lx, ly, lfs = self.lock

            def dist(c):
                return math.hypot((c[0] - lx) * aspect, c[1] - ly)

            near = [c for c in faces if dist(c) < LOCK_REACH * lfs]
            pick = min(near, key=dist, default=None)
        if pick is not None:
            self.lock, self.lock_t = pick, now
            return pick
        if self.lock is not None and now - self.lock_t <= LOST_GRACE_S:
            return self.lock
        return None

    # ---- keyboard ----
    def handle_key(self, key, now):
        st = self.state
        if st == "name":
            self.name_key(key, now)
            return
        if st == "confirm":
            self.pin_key(key, now)
            return
        ch = chr(key) if 0 <= key < 256 else ""
        if ch in "fF":
            self.full = not self.full
        elif ch in "pP":
            self.photos = not self.photos
            self.say("Photos " + ("on" if self.photos else "off"), now)
            self.sfx.play("click")
        elif ch in "sS":
            self.sfx.on = not self.sfx.on
            self.say("Sound " + ("on" if self.sfx.on else "off"), now)
            self.sfx.play("click")
        elif ch in "+=":
            self.lb.sens = min(10, self.lb.sens + 1)
            self.lb.save()
            self.say(f"Sensitivity {self.lb.sens}/10", now)
        elif ch in "-_":
            self.lb.sens = max(1, self.lb.sens - 1)
            self.lb.save()
            self.say(f"Sensitivity {self.lb.sens}/10", now)
        elif key == 27 or ch in "qQ":
            if st == "menu":
                self.quit = True
            else:
                self.go_menu(now)
        elif ch == "R" and st in ("menu", "board"):
            self.prev_state, self.state = st, "confirm"
            self.pin_buf, self.pin_err, self.pin_tries = "", "", 0
        elif ch in "mM" and st in ("over", "board", "next", "calib", "calib_move", "count", "share"):
            self.go_menu(now)
        elif st == "share":
            if ch == " ":
                if self.after_share == "over":
                    self.start_count()
                else:
                    self.state = self.after_share
            elif ch in "oO" and not open_file(self.card_view["path"]):
                self.say("Could not open the photo", now)
            elif ch in "cC" and self.after_share == "over":
                self.begin_player()
        elif st == "menu":
            if ch in "12":
                self.mode = "practice" if ch == "1" else "comp"
                self.sfx.play("click")
                self.begin_player()
            elif ch in "lL":
                self.state, self.board_next, self.hl, self.board_msg = "board", False, None, ""
        elif ch in "cC" and st in ("calib", "calib_move", "count", "play", "over"):
            self.begin_player()
        elif st == "over" and ch == " ":
            self.start_count()
        elif st == "board" and ch == " ":
            if self.board_next:
                self.note, self.state = "", "next"
            else:
                self.go_menu(now)
        elif st == "next" and ch == " ":
            self.begin_player()

    def pin_key(self, key, now):
        if key == 27:
            self.state = self.prev_state
        elif key in (8, 127):
            self.pin_buf = self.pin_buf[:-1]
        elif key in (13, 10):
            if self.pin_buf != STAFF_PIN:
                self.pin_tries += 1
                self.pin_buf, self.pin_err = "", "Wrong PIN"
                if self.pin_tries >= PIN_TRIES:
                    self.state = self.prev_state
                    self.say("Wrong PIN, leaderboard kept", now, 3)
                return
            backup = self.lb.reset()
            if backup is None:
                self.say("Backup failed, leaderboard kept", now, 4)
            else:
                self.hl = None
                self.say("Leaderboard cleared, backup saved" if backup else "Leaderboard cleared", now, 4)
            self.state = self.prev_state
        elif 32 < key < 127 and len(self.pin_buf) < 12:
            self.pin_buf += chr(key)
            self.pin_err = ""

    def name_key(self, key, now):
        self.name_t = now
        if key == 27:
            self.note, self.state = "Score not saved", "next"
            self.save_card(now)
        elif key in (8, 127):
            self.name_buf = self.name_buf[:-1]
        elif key in (13, 10):
            nm = " ".join(self.name_buf.split())
            if not nm:
                self.name_err = "Please type a name"
            elif not name_ok(nm):
                self.name_err = "Please pick a different name"
            else:
                self.lb.add(nm, self.fin)
                rank, entry = self.lb.entry_for(nm)
                self.hl = nm
                if entry["score"] > self.fin:
                    self.board_msg = f"Your best is {entry['score']}  (#{rank})"
                else:
                    self.board_msg = f"You're #{rank}!"
                self.sfx.play("medal" if rank == 1 else "milestone")
                self.state, self.board_next = "board", True
                self.save_card(now, nm)
        elif 32 <= key < 127 and chr(key) in NAME_CHARS and len(self.name_buf) < NAME_MAX:
            if not (key == 32 and not self.name_buf):
                self.name_buf += chr(key)
            self.name_err = ""

    # ---- drawing ----
    def draw(self, now):
        st, A = self.state, self.A
        if st == "menu":
            return self.draw_menu(now)
        if st == "board":
            foot = "SPACE: next player    M: menu" if self.board_next else "SPACE: back to menu"
            f = draw_board(A, self.lb.best(), self.hl, sub=self.board_msg or None, footer=foot,
                           bg=self.background(dimmed=True))
            if now < self.toast[1]:
                text(f, self.toast[0], (W // 2, 28), 0.6, 1, BRASS_L)
            return f
        if st == "name":
            return self.draw_name(now)
        if st == "share":
            return self.draw_share(now)
        if st == "confirm":
            f = self.background(dimmed=True)
            text(f, "Reset leaderboard?", (W // 2, 220), 1.0, 2)
            text(f, "Staff only: type the PIN, then ENTER", (W // 2, 285), 0.65, 1, BRASS_L)
            cv2.rectangle(f, (col_x(140), 315), (col_x(COL_W - 140), 365), BRASS, 2)
            text(f, "*" * len(self.pin_buf), (W // 2, 346), 1.0, 2)
            if self.pin_err:
                text(f, f"{self.pin_err}  ({PIN_TRIES - self.pin_tries} left)", (W // 2, 400), 0.65, 1, (90, 90, 240))
            text(f, "A backup of the current board is kept", (W // 2, 450), 0.55, 1)
            text(f, "ESC  cancel", (W // 2, 500), 0.65, 1)
            if now < self.toast[1]:
                text(f, self.toast[0], (W // 2, 28), 0.6, 1, BRASS_L)
            return f

        playing = st in ("play", "dying")
        f = render(A, self.pipes if playing or st == "over" else [], self.bird_x, self.bird_y,
                   self.tilt, self.score, self.camera_bg, playing)
        if playing:
            self.draw_popups(f)
        if st == "calib":
            dim(f)
            msg = "Look at the screen and stay still" if self.face is not None else "Move closer to the camera"
            text(f, "Get ready!", (W // 2, H // 2 - 60), 1.3, 2)
            text(f, msg, (W // 2, H // 2 - 5), 0.7, 1)
            cv2.rectangle(f, (90, H // 2 + 35), (W - 90, H // 2 + 55), CREAM, 2)
            fill = int((W - 184) * min(1.0, len(self.samples) / CALIB_FRAMES))
            cv2.rectangle(f, (92, H // 2 + 37), (92 + fill, H // 2 + 53), BRASS, -1)
        elif st == "calib_move":
            dim(f)
            text(f, "Move your head up and down", (W // 2, H // 2 - 60), 0.9, 2)
            text(f, "so we can size the course to you", (W // 2, H // 2 - 10), 0.65, 1)
            cv2.rectangle(f, (90, H // 2 + 35), (W - 90, H // 2 + 55), CREAM, 2)
            fill = int((W - 184) * min(1.0, len(self.move_samples) / CALIB_MOVE_FRAMES))
            cv2.rectangle(f, (92, H // 2 + 37), (92 + fill, H // 2 + 53), BRASS, -1)
        elif st == "count":
            n = 3 - int(self.timer // COUNT_STEP)
            text(f, str(max(n, 1)), (W // 2, H // 2 - 40), 4.5, 6, BRASS_L)
            text(f, "Fly with your nose!", (W // 2, H // 2 + 60), 0.8, 1)
        elif st == "dying":
            if self.timer < 14:                                # red flash + screen shake
                a = .45 * (1 - self.timer / 14)
                f = cv2.addWeighted(f, 1 - a, np.full_like(f, (40, 40, 220)), a, 0)
                dx, dy = random.randint(-7, 7), random.randint(-7, 7)
                f = cv2.warpAffine(f, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REFLECT)
        elif st == "over":
            self.draw_over(f)
        elif st == "next":
            dim(f)
            text(f, "Next player!", (W // 2, 230), 1.3, 2)
            if self.note:
                text(f, self.note, (W // 2, 285), 0.7, 1, BRASS_L)
            text(f, "Sit in front of the camera", (W // 2, 335), 0.75, 1)
            text(f, "SPACE  I'm ready", (W // 2, 395), 0.8, 1, BRASS_L)
            text(f, "M  menu", (W // 2, 435), 0.6, 1)
        elif st == "play" and not self.use_mouse and self.face is None:
            dim(f, .6)
            text(f, "PAUSED", (W // 2, H // 2 - 25), 1.2, 2)
            text(f, "Can't see your face", (W // 2, H // 2 + 25), 0.75, 1)
        if now < self.toast[1]:
            text(f, self.toast[0], (W // 2, 28), 0.6, 1, BRASS_L)
        return f

    def draw_popups(self, f):
        for p in self.popups:
            y = int(205 - p["age"] * 0.45)
            if p["tier"] is not None:
                draw_medal(f, W // 2, y - 38, 12, p["tier"])
            text(f, p["t"], (W // 2, y), 1.0, 2, p["col"])

    def draw_menu(self, now):
        A = self.A
        rows = self.lb.best()
        if rows and int((now - self.menu_t0) / 6) % 2 == 1:     # alternate with the leaderboard to attract people
            return draw_board(A, rows, title="LEADERBOARD", footer="Press 1 or 2 to play",
                              bg=self.background(dimmed=True))
        f = self.background(dimmed=True)
        draw_bird(f, A, 150 + 8 * math.sin(now * 2.5), 0.0, W // 2)
        text(f, "KHWOPPY BIRD", (W // 2, 255), 1.5, 3)
        text(f, "Fly with your nose!", (W // 2, 303), 0.8, 1, BRASS_L)
        for i, (k, label) in enumerate([("1", "Practice"), ("2", "Competitive"), ("L", "Leaderboard")]):
            text_l(f, k, col_x(130), 385 + i * 50, 0.9, 2, BRASS_L)
            text_l(f, label, col_x(185), 385 + i * 50, 0.9, 1)
        text(f, "F fullscreen    S sound    + / - sensitivity", (W // 2, H - 52), 0.5, 1)
        text(f, f"P photos {'on' if self.photos else 'off'}    Q  quit", (W // 2, H - 26), 0.5, 1)
        if now < self.toast[1]:
            text(f, self.toast[0], (W // 2, 28), 0.6, 1, BRASS_L)
        return f

    def draw_over(self, f):
        dim(f)
        sc = self.fin
        text(f, "Game over", (W // 2, 150), 1.3, 2)
        text(f, f"Score {sc}", (W // 2, 210), 1.2, 2)
        text(f, f"Best {self.best}", (W // 2, 250), 0.8, 1)
        m = medal_for(sc)
        if m is not None:
            draw_medal(f, W // 2, 335, 22, m)
            text(f, MEDALS[m][1] + " MEDAL", (W // 2, 392), 0.8, 1, MEDALS[m][2])
        nm = next_medal(sc)
        if nm:
            text(f, f"{nm[0] - sc} more for {nm[1]}", (W // 2, 335 if m is None else 425), 0.65, 1, BRASS_L)
        text(f, "SPACE  play again", (W // 2, 480), 0.7, 1)
        text(f, "C  re-center", (W // 2, 515), 0.7, 1)
        text(f, "M  menu", (W // 2, 550), 0.7, 1)

    def draw_share(self, now):
        f = self.background(dimmed=True)
        v = self.card_view
        qr = v["qr"]
        col_w = qr.shape[1] if qr is not None else 200
        gap, top, bottom = 24, 70, H - 130
        card_h = int(min(bottom - top, (W - col_w - gap - 40) * 16 / 9))
        card_w = card_h * 9 // 16
        x0 = (W - card_w - gap - col_w) // 2
        size = (card_w, card_h)
        if size not in v["previews"]:
            v["previews"][size] = cv2.resize(v["card"], size, interpolation=cv2.INTER_AREA)
        f[top:top + card_h, x0:x0 + card_w] = v["previews"][size]
        cv2.rectangle(f, (x0 - 2, top - 2), (x0 + card_w + 1, top + card_h + 1), BRASS, 2)

        qx = x0 + card_w + gap
        cx = qx + col_w // 2
        y = top + card_h // 2 - 150
        if qr is not None:
            f[y:y + qr.shape[0], qx:qx + qr.shape[1]] = qr
            y += qr.shape[0] + 28
            text(f, "Scan to save it", (cx, y), 0.6, 1, BRASS_L)
        else:
            text(f, "Saved on", (cx, y + 60), 0.65, 1)
            text(f, "this laptop", (cx, y + 90), 0.65, 1)
            y += 128
            text(f, "Ask us for it", (cx, y), 0.6, 1, BRASS_L)
        text(f, f"Photo #{v['no']:04d}", (cx, y + 40), 0.65, 2)
        if self.after_share == "over":
            text(f, f"Best {self.best}", (cx, y + 72), 0.55, 1)

        if now < self.toast[1]:
            text(f, self.toast[0], (W // 2, 38), 0.8, 2, BRASS_L)
        else:
            text(f, "Your photo is ready!", (W // 2, 38), 1.0, 2)
        if v["url"]:
            text(f, "Phone on the same Wi-Fi as this laptop? Scan the code.", (W // 2, H - 98), 0.5, 1)
            text(f, v["url"], (W // 2, H - 72), 0.45, 1, BRASS_L)
        cont = "SPACE  play again" if self.after_share == "over" else "SPACE  continue"
        text(f, f"{cont}    O  open here    M  menu", (W // 2, H - 34), 0.55, 1)
        return f

    def draw_name(self, now):
        f = self.background(dimmed=True)
        sc = self.fin
        text(f, "Game over", (W // 2, 90), 1.3, 2)
        text(f, f"Score {sc}", (W // 2, 148), 1.2, 2)
        m = medal_for(sc)
        if m is not None:
            draw_medal(f, W // 2, 235, 20, m)
        text(f, f"You'd be #{self.lb.rank_for_score(sc)}!", (W // 2, 305), 0.95, 2, BRASS_L)
        text(f, "Type your name", (W // 2, 360), 0.8, 1)
        cv2.rectangle(f, (col_x(60), 385), (col_x(COL_W - 60), 435), BRASS, 2)
        shown = self.name_buf + ("_" if int(now * 2) % 2 == 0 and len(self.name_buf) < NAME_MAX else "")
        text_l(f, shown, col_x(76), 410, 0.95, 2)
        text_r(f, f"{len(self.name_buf)}/{NAME_MAX}", col_x(COL_W - 70), 458, 0.45, 1)
        if self.name_err:
            text(f, self.name_err, (W // 2, 465), 0.65, 1, (90, 90, 240))
        text(f, "ENTER  save        ESC  skip", (W // 2, 530), 0.6, 1)
        return f


# ======================================================================================
#  face tracking (works with both the old and new MediaPipe APIs)
# ======================================================================================
def _face_model_path():
    """Path to the Face Landmarker model used by MediaPipe 1.x (tasks API)."""
    if os.path.isfile(FACE_MODEL) and os.path.getsize(FACE_MODEL) > 1_000_000:
        return FACE_MODEL
    os.makedirs(ASSETS, exist_ok=True)
    print("Downloading the MediaPipe face model (about 4 MB, first run only)...")
    part = FACE_MODEL + ".part"
    try:
        import urllib.request
        urllib.request.urlretrieve(FACE_MODEL_URL, part)
        os.replace(part, FACE_MODEL)
    finally:
        if os.path.isfile(part):
            os.remove(part)
    return FACE_MODEL


class FaceTracker:
    """Thin wrapper around MediaPipe's face landmarks.

    MediaPipe 0.10 and older expose mp.solutions.face_mesh.FaceMesh, while
    MediaPipe 1.x only ships the Tasks API (mp.tasks.vision.FaceLandmarker,
    which also needs a .task model). Supporting both keeps the game working
    on the original creator's machine and on newer laptops.
    """

    def __init__(self, mp):
        self.mp = mp
        self.last_ts = 0
        legacy = getattr(getattr(mp, "solutions", None), "face_mesh", None)
        self.legacy = legacy is not None and hasattr(legacy, "FaceMesh")
        if self.legacy:
            self.mesh = legacy.FaceMesh(max_num_faces=MAX_FACES, min_detection_confidence=0.5,
                                        min_tracking_confidence=0.5)
        else:
            vision = mp.tasks.vision
            options = vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=_face_model_path()),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=MAX_FACES,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.mesh = vision.FaceLandmarker.create_from_options(options)

    def landmarks(self, rgb):
        """Return every detected face's landmarks. Each item has .x and .y in 0..1."""
        if self.legacy:
            res = self.mesh.process(rgb)
            return [marks.landmark for marks in res.multi_face_landmarks or []]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = int(time.monotonic() * 1000)
        if ts <= self.last_ts:                          # the video mode needs strictly rising timestamps
            ts = self.last_ts + 1
        self.last_ts = ts
        res = self.mesh.detect_for_video(img, ts)
        return list(res.face_landmarks or [])

    def close(self):
        close = getattr(self.mesh, "close", None)
        if close is not None:
            close()


# ======================================================================================
#  main loop: camera in, frames out
# ======================================================================================
def screen_size():
    try:
        import pygame
    except ImportError:
        return W, H
    try:
        pygame.display.init()
        sizes = pygame.display.get_desktop_sizes()
        pygame.display.quit()
    except pygame.error:
        return W, H
    return max(sizes, key=lambda s: s[0] * s[1], default=(W, H))


def fit_to_screen(frame, screen, fill, view=None):
    fh, fw = frame.shape[:2]
    sw, sh = screen
    scale = max(1.0, min(sw / fw, sh / fh))
    gw, gh = round(fw * scale), round(fh * scale)
    sw, sh = (max(sw, gw), max(sh, gh)) if fill else (gw, gh)
    ox, oy = (sw - gw) // 2, (sh - gh) // 2
    if view is not None:
        view.scale, view.ox, view.oy = scale, ox, oy
    if (sw, sh) == (fw, fh):
        return frame
    canvas = np.empty((sh, sw, 3), np.uint8)
    if (sw, sh) != (gw, gh):
        blur = cv2.resize(frame, (max(1, fw // 24), max(1, fh // 24)), interpolation=cv2.INTER_AREA)
        canvas[:] = cv2.convertScaleAbs(cv2.resize(blur, (sw, sh), interpolation=cv2.INTER_LINEAR), alpha=0.5)
    canvas[oy:oy + gh, ox:ox + gw] = cv2.resize(frame, (gw, gh), interpolation=cv2.INTER_LINEAR)
    return canvas


def main():
    global W
    screen = screen_size()
    W = max(W, round(H * screen[0] / screen[1]))
    use_mouse = "--mouse" in sys.argv
    A = load_assets()
    lb, sfx = Leaderboard(DATA), Sfx()
    cap = tracker = None
    if not use_mouse:
        cap = cv2.VideoCapture(CAM_INDEX)
        if cap.isOpened():
            try:
                import mediapipe as mp
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                tracker = FaceTracker(mp)
            except Exception as exc:
                print(f"Face tracking is unavailable ({exc}). Falling back to mouse control.")
                cap.release()
                cap, use_mouse = None, True
        else:
            print("Could not open the camera, falling back to mouse control.")
            cap, use_mouse = None, True

    share = None
    if SHARE_QR:
        try:
            share = ShareServer(SHOTS_DIR, SHARE_PORT)
        except OSError as e:
            print("Photo sharing over Wi-Fi is off:", e)
    g = Game(A, lb, sfx, use_mouse, share)
    view = SimpleNamespace(scale=1.0, ox=0, oy=0)
    win_flags = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL
    cv2.namedWindow(WIN, win_flags)
    cv2.resizeWindow(WIN, W, H)

    def on_mouse(event, x, y, flags, param):
        g.mouse_x, g.mouse_y = (x - view.ox) / view.scale, (y - view.oy) / view.scale

    cv2.setMouseCallback(WIN, on_mouse)
    two_windows, shown_board, is_full = "--board" in sys.argv, None, False
    if two_windows:
        cv2.namedWindow(BOARD_WIN, win_flags)
        cv2.resizeWindow(BOARD_WIN, W, H)

    last = time.time()
    while True:
        now = time.time()
        dt = min(3.0, (now - last) * 60)
        last = now

        face = None
        if cap is not None and tracker is not None:
            ok, cam = cap.read()
            if ok:
                cam = cv2.flip(cam, 1)                                  # mirror, like a selfie
                g.camera_bg, to_game = camera_view(cam, g.cam_center)     # live video background
                ch, cw = cam.shape[:2]
                faces = []
                for lm in tracker.landmarks(cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)):
                    eye_l, eye_r = lm[EYE_OUTER_L], lm[EYE_OUTER_R]
                    fs = math.hypot((eye_l.x - eye_r.x) * cw, (eye_l.y - eye_r.y) * ch) / ch
                    faces.append((lm[NOSE_TIP].x, lm[NOSE_TIP].y, fs))
                picked = g.track(faces, now, cw / ch)
                if picked is not None:
                    face = (*picked, *to_game(picked[0], picked[1]))

        g.update(dt, now, face)
        cv2.imshow(WIN, fit_to_screen(g.draw(now), screen, is_full, view))
        if two_windows and shown_board != (lb.version, g.hl):
            cv2.imshow(BOARD_WIN, fit_to_screen(draw_board(A, lb.best(), g.hl, footer="Khwoppy Bird"), screen, False))
            shown_board = (lb.version, g.hl)

        key = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key != 255:
            g.handle_key(key, time.time())
        if g.quit:
            break
        if g.full != is_full:
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if g.full else cv2.WINDOW_NORMAL)
            is_full = g.full

    if tracker is not None:
        tracker.close()
    if share is not None:
        share.close()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()