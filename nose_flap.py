"""Khwoppy Bird: a Flappy Bird game steered by your nose (webcam + MediaPipe + OpenCV).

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
import string
import sys
import time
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
COL_W = W
CAM_DIM = 0.4
GAME_OVER_STATES = ("over", "name")
CS = 64                    # character size (longest side)
R = 20                     # character hit radius (bigger = harder)
BX = 120                   # character x position
ROUND_CROP = False         # True = crop the character image to a circle (good for face photos)
CAM_INDEX = 0              # try 1 if the wrong camera opens

# --- difficulty ---
SPEED0 = 2.8                       # pillar speed at the start
SPEED_RAMP_SCORE = 15              # up to this score speed rises a little with every point...
SPEED_AT_RAMP = 4.2                # ...reaching this speed
SPEED_ACCEL = 0.0012               # after that it keeps speeding up smoothly every frame (like Chrome's dino game)
SPEED_MAX = 7.0                    # top speed
GAP0, GAP_MIN = 200, 150           # up-down opening between pillars: start / smallest
RAMP_SCORE = 30                    # the opening shrinks until this score
SPACING0 = 240                     # side-to-side distance between pillars at the start
SPACE_PER_SPEED = 45               # extra pixels of spacing per +1 speed (keeps reaction time fair)
WARM_PILLARS, WARM_GAP_BONUS = 3, 40   # the first few pillars have a wider opening

# --- controls ---
SENS_ZOOM = np.linspace(1.0, 2.0, 10)
SENS_DEFAULT = 6
NOSE_SMOOTH = 0.5          # 0..1, lower = smoother but laggier nose tracking
FOLLOW = 0.3               # how quickly the character follows the nose
MAX_FACES = 4
LOCK_REACH = 1.5
LOST_GRACE_S = 0.4
RELOCK_S = 1.5
NOSE_TIP, EYE_OUTER_L, EYE_OUTER_R = 1, 33, 263
CALIB_FRAMES = 15          # frames of "hold still" needed to calibrate (about half a second)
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
PREV_W, PREV_H = 144, 108  # camera preview size

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
FACE_MODEL = os.path.join(ASSETS, "face_landmarker.task")   # MediaPipe Tasks face model (see assets/README.txt)
DATA = os.path.join(HERE, "leaderboard.json")
WIN, BOARD_WIN = "Khwoppy Bird", "Khwoppy Bird - Leaderboard"

# colours (BGR)
CREAM, INK = (227, 246, 253), (14, 20, 32)
WOOD_L, WOOD, WOOD_D = (62, 108, 158), (42, 76, 118), (24, 42, 70)
BRASS, BRASS_L, BRASS_D = (70, 150, 190), (110, 190, 225), (40, 90, 125)
TERRA, TERRA_L, TERRA_D = (55, 92, 196), (84, 128, 228), (34, 58, 130)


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


def grad(length, thickness, stops, vertical):
    """BGR gradient block. stops = [(pos 0..1, (b, g, r)), ...]"""
    t = np.linspace(0, 1, length)
    pos = [s[0] for s in stops]
    cols = np.array([s[1] for s in stops], np.float32)
    line = np.stack([np.interp(t, pos, cols[:, c]) for c in range(3)], axis=1)
    block = np.tile(line[:, None, :], (1, thickness, 1)) if vertical else np.tile(line[None, :, :], (thickness, 1, 1))
    return block.astype(np.uint8)


def put_block(tex, y, x, block):
    h, w = block.shape[:2]
    tex[y:y + h, x:x + w, :3] = block
    tex[y:y + h, x:x + w, 3] = 255


def _font_path(kind):
    """Bundled Poppins first (assets/fonts), then Segoe UI on Windows."""
    name = "Poppins-Bold.ttf" if kind == "bold" else "Poppins-Medium.ttf"
    for p in (os.path.join(ASSETS, "fonts", name),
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


def level(score):
    """The up-down opening between pillars shrinks as your score grows."""
    t = min(score, RAMP_SCORE) / RAMP_SCORE
    return {"gap": GAP0 - (GAP0 - GAP_MIN) * t}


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
def _diamond(t, cx, cy, r, color):
    pts = np.array([[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]], np.int32)
    cv2.fillPoly(t, [pts], color + (255,), cv2.LINE_AA)


def _niche(t, cx, y0, y1, w):
    """A small arched niche with a brass figure inside."""
    hw = w // 2
    top = y0 + hw
    cv2.rectangle(t, (cx - hw, top), (cx + hw, y1), (18, 26, 42, 255), -1)
    cv2.ellipse(t, (cx, top), (hw, hw), 0, 180, 360, (18, 26, 42, 255), -1, cv2.LINE_AA)
    cv2.line(t, (cx - hw, top), (cx - hw, y1), BRASS + (255,), 1)
    cv2.line(t, (cx + hw, top), (cx + hw, y1), BRASS + (255,), 1)
    cv2.ellipse(t, (cx, top), (hw, hw), 0, 180, 360, BRASS + (255,), 1, cv2.LINE_AA)
    cv2.line(t, (cx - hw, y1), (cx + hw, y1), BRASS + (255,), 1)
    cv2.circle(t, (cx, top + 1), max(2, w // 5), BRASS_L + (255,), -1, cv2.LINE_AA)           # head
    body = np.array([[cx, top + 4], [cx + w // 3, y1 - 2], [cx - w // 3, y1 - 2]], np.int32)   # body
    cv2.fillPoly(t, [body], BRASS + (255,), cv2.LINE_AA)


def make_pillar():
    """RGBA pillar, H tall. The carved capital (tiled roof, niches, lotus collar) is at the TOP, facing the gap.
    The column is drawn as seen from a corner: a lit front face and a darker side face."""
    t = np.zeros((H, PW, 4), np.uint8)
    rng = np.random.RandomState(7)
    XS = 46                                                   # corner line between front and side faces

    def block(y0, y1, xl, xr):                                # shaded wooden block
        put_block(t, y0, xl, grad(XS - xl, y1 - y0, [(0, WOOD), (.5, WOOD_L), (1, WOOD)], vertical=False))
        put_block(t, y0, XS, grad(xr - XS, y1 - y0, [(0, WOOD_D), (1, (14, 26, 46))], vertical=False))
        cv2.line(t, (XS, y0), (XS, y1 - 1), INK + (255,), 1)

    # --- shaft ---
    y_shaft = 114
    block(y_shaft, H, 14, 70)
    for _ in range(14):                                       # wood grain
        x = int(rng.randint(15, 69))
        if x != XS:
            t[y_shaft:H, x, :3] = (t[y_shaft:H, x, :3] * 0.8).astype(np.uint8)
    cv2.line(t, (14, y_shaft), (14, H - 1), INK + (255,), 1)
    cv2.line(t, (69, y_shaft), (69, H - 1), INK + (255,), 1)

    def beads(y, h):
        put_block(t, y, 12, grad(h, 60, [(0, BRASS_L), (.5, BRASS), (1, BRASS_D)], vertical=True))
        for cx in list(range(17, 46, 7)) + list(range(50, 69, 5)):
            cv2.circle(t, (cx, y + h // 2), max(2, h // 2 - 1), BRASS_L + (255,), -1, cv2.LINE_AA)
        cv2.line(t, (12, y), (71, y), INK + (255,), 1)
        cv2.line(t, (12, y + h - 1), (71, y + h - 1), INK + (255,), 1)

    def niches(y, h):
        for cx, w in ((22, 11), (37, 11), (60, 9)):
            _niche(t, cx, y + 3, y + h - 3, w)

    def petals(y, h):
        for cx in range(17, 70, 8):
            col = TERRA if cx < XS else TERRA_D
            cv2.ellipse(t, (cx, y + h // 2), (4, h // 2 - 1), 0, 0, 360, col + (255,), -1, cv2.LINE_AA)
            cv2.ellipse(t, (cx, y + h // 2), (4, h // 2 - 1), 0, 0, 360, BRASS_D + (255,), 1, cv2.LINE_AA)

    def lattice(y, h):
        t[y:y + h, 16:68, :3] = (t[y:y + h, 16:68, :3] * 0.55).astype(np.uint8)
        cv2.rectangle(t, (16, y), (67, y + h - 1), BRASS + (255,), 1)
        for row, cy in enumerate(range(y + 6, y + h - 3, 8)):
            for cx in range(21 + (4 if row % 2 else 0), 45, 8):
                _diamond(t, cx, cy, 3, BRASS)
            for cx in range(50 + (3 if row % 2 else 0), 66, 6):
                _diamond(t, cx, cy, 2, BRASS_D)

    painters = {"beads": beads, "niches": niches, "petals": petals, "lattice": lattice}
    seq = [("beads", 9), ("niches", 40), ("beads", 9), ("petals", 18), ("beads", 9), ("lattice", 34)]
    y, i = y_shaft, 0
    while y < H - 20:
        kind, h = seq[i % len(seq)]
        painters[kind](y, h)
        y += h
        i += 1

    # --- lotus collar (where the capital meets the shaft) ---
    put_block(t, 94, 4, grad(4, 76, [(0, BRASS_L), (1, BRASS_D)], vertical=True))
    for cx in range(8, 80, 8):
        col = TERRA if cx < XS else TERRA_D
        cv2.ellipse(t, (cx, 106), (4, 9), 0, 0, 360, col + (255,), -1, cv2.LINE_AA)
        cv2.ellipse(t, (cx, 106), (4, 9), 0, 0, 360, BRASS_D + (255,), 1, cv2.LINE_AA)

    # --- niche block ---
    block(38, 94, 8, 76)
    for cx, w in ((20, 11), (36, 11), (61, 9)):
        _niche(t, cx, 44, 88, w)
    cv2.rectangle(t, (8, 38), (75, 93), INK + (255,), 1)

    # --- frieze with little brass dentils ---
    block(24, 38, 8, 76)
    for x in range(12, 74, 6):
        t[28:31, x:x + 2, :3] = BRASS
    cv2.rectangle(t, (8, 24), (75, 37), INK + (255,), 1)

    # --- tiled roof (flat on top, so what you see is what you hit) ---
    roof = np.array([[PX0, 0], [PX1, 0], [PW - 1, 22], [0, 22]], np.int32)
    cv2.fillPoly(t, [roof], TERRA + (255,), cv2.LINE_AA)
    for ry in (4, 10, 16):                                    # rows of curved tiles
        xl = int(PX0 - PX0 * ry / 22) + 4
        xr = int(PX1 + (PW - 1 - PX1) * ry / 22) - 4
        for cx in range(xl, xr, 8):
            cv2.ellipse(t, (cx, ry), (4, 3), 0, 0, 180, TERRA_D + (255,), 1, cv2.LINE_AA)
    t[0:2, PX0:PX1, :3] = TERRA_L
    cv2.polylines(t, [roof], True, INK + (255,), 1, cv2.LINE_AA)
    put_block(t, 20, 0, grad(PW, 3, [(0, BRASS_D), (.5, BRASS_L), (1, BRASS_D)], vertical=False))
    t[23:25, 6:PW - 6, :3] = INK                              # shadow under the eave
    t[23:25, 6:PW - 6, 3] = 255
    return t


def make_plinth():
    """Sandstone base with a row of lotus petals, sits where a pillar meets the screen edge."""
    pw = PW + 16
    t = np.zeros((46, pw, 4), np.uint8)
    n = 7
    for i in range(n):
        c = (int(8 + i * (pw - 16) / (n - 1)), 28)
        cv2.ellipse(t, c, (7, 10), 0, 0, 360, (162, 177, 185, 255), -1, cv2.LINE_AA)
        cv2.ellipse(t, c, (7, 10), 0, 0, 360, (77, 87, 94, 255), 1, cv2.LINE_AA)
    t[30:46] = (122, 135, 143, 255)
    t[30:34] = (145, 159, 167, 255)
    t[42:46] = (93, 104, 111, 255)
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


def zoom_center(img, z):
    if z <= 1.0:
        return img
    h, w = img.shape[:2]
    cw, ch = round(w / z), round(h / z)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)


def cam_to_screen(nx, ny, cw, ch, z):
    s = max(W / cw, H / ch)
    x = nx * cw * s - (max(W, round(cw * s)) - W) / 2
    y = ny * ch * s - (max(H, round(ch * s)) - H) / 2
    return W / 2 + z * (x - W / 2), H / 2 + z * (y - H / 2)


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
    pillar, plinth = make_pillar(), make_plinth()
    bg = load_background()
    return {"bg": bg, "bg_dim": (bg * 0.3).astype(np.uint8), "tint": np.full((H, W, 3), (40, 110, 235), np.uint8),
            "sprite": load_character(),
            "pillar": pillar, "pillar_f": pillar[::-1].copy(),
            "plinth": plinth, "plinth_f": plinth[::-1].copy()}


# ======================================================================================
#  sound (no files needed: all effects are generated, needs `pip install pygame`)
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
        self.runs = []
        self.version += 1
        self.save()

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


def render(A, pipes, bird_y, tilt, score, show_score=True, bg=None, bird_x=BX):
    bg = A["bg"] if bg is None else bg
    t = min(score, 40) / 40                                   # background slowly turns to dusk as you score
    f = bg.copy() if t == 0 else cv2.addWeighted(bg, 1 - .3 * t, A["tint"], .3 * t, 0)
    for p in pipes:
        x = int(p["x"])
        top_h, bot_y = int(p["gap_y"] - p["gap"] / 2), int(p["gap_y"] + p["gap"] / 2)
        overlay(f, A["pillar"], x, bot_y)                     # lower pillar
        overlay(f, A["plinth"], x - 8, H - 46)
        overlay(f, A["pillar_f"], x, top_h - H)               # upper pillar (flipped)
        overlay(f, A["plinth_f"], x - 8, 0)
    draw_bird(f, A, bird_y, tilt, bird_x)
    if show_score:
        text(f, str(score), (W // 2, 80), 1.8, 3)
    return f


def col_x(x):
    return (W - COL_W) // 2 + x


def draw_board(A, rows, hl=None, title="LEADERBOARD", sub=None, footer=None, bg=None):
    f = (A["bg_dim"] if bg is None else bg).copy()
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


def draw_preview(f, preview):
    y0, x0 = H - PREV_H - 52, W - PREV_W - 8
    f[y0:y0 + PREV_H, x0:x0 + PREV_W] = preview
    cv2.rectangle(f, (x0 - 1, y0 - 1), (x0 + PREV_W, y0 + PREV_H), CREAM, 2)


# ======================================================================================
#  the game itself (all the state + rules)
# ======================================================================================
class Game:
    def __init__(self, A, lb, sfx, use_mouse):
        self.A, self.lb, self.sfx, self.use_mouse = A, lb, sfx, use_mouse
        self.state, self.mode = "menu", "practice"
        self.now = self.menu_t0 = time.time()
        self.samples, self.sizes = [], []
        self.center, self.ref_fs, self.ny_s, self.fs_s = 0.5, None, None, None
        self.face = None
        self.mouse_y = H / 2
        self.preview = self.cam_bg = self.nose_s = self.lock = None
        self.lock_t = 0.0
        self.best = self.fin = 0
        self.timer, self.last_n = 0.0, None
        self.toast = ("", 0)
        self.name_buf = self.name_err = self.note = self.board_msg = ""
        self.name_t, self.hl, self.board_next = 0, None, False
        self.full = self.quit = False
        self.reset_run()

    # ---- flow helpers ----
    def reset_run(self):
        self.bird_y, self.tilt, self.pipes, self.score, self.spawned = H / 2, 0.0, [], 0, 0
        self.bird_x = BX
        self.speed = SPEED0
        self.popups = []

    def begin_player(self):
        """Start a turn: calibrate on this player's face, then count down."""
        self.reset_run()
        self.lock = self.nose_s = None
        if self.use_mouse:
            self.start_count()
        else:
            self.samples, self.sizes, self.state = [], [], "calib"

    def start_count(self):
        self.reset_run()
        self.timer, self.last_n, self.state = 0.0, None, "count"

    def go_menu(self, now):
        self.state, self.menu_t0 = "menu", now
        self.lock = self.nose_s = None
        self.reset_run()

    def say(self, msg, now, secs=1.6):
        self.toast = (msg, now + secs)

    def popup(self, msg, tier=None, color=CREAM):
        self.popups.append({"t": msg, "age": 0.0, "life": 80.0, "tier": tier, "col": color})

    def new_pipe(self):
        lv = level(self.score)
        gap = lv["gap"] + (WARM_GAP_BONUS if self.spawned < WARM_PILLARS else 0)
        lo, hi = gap / 2 + 50, H - gap / 2 - 50
        prev = self.pipes[-1]["gap_y"] if self.pipes else H / 2
        jump = max(140, 260 - (self.speed - SPEED0) * 35)   # fast pillars can't jump as far up/down
        lo, hi = max(lo, prev - jump), min(hi, prev + jump)
        if lo > hi:
            lo = hi = (lo + hi) / 2
        self.spawned += 1
        return {"x": float(W), "gap_y": random.uniform(lo, hi), "gap": gap, "passed": False}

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
        else:
            self.note, self.state = "No score this time", "next"

    # ---- per-frame update ----
    def update(self, dt, now, face):
        """face = (nose_x, nose_y, face_size) from the camera, or None if no face was found."""
        self.now, self.face = now, face
        if face is not None:
            _, ny, fs, sx, sy = face
            self.ny_s = ny if self.ny_s is None else self.ny_s + (ny - self.ny_s) * NOSE_SMOOTH
            self.fs_s = fs if self.fs_s is None else self.fs_s + (fs - self.fs_s) * NOSE_SMOOTH
            if self.nose_s is None:
                self.nose_s = (sx, sy)
            else:
                self.nose_s = (self.nose_s[0] + (sx - self.nose_s[0]) * NOSE_SMOOTH,
                               self.nose_s[1] + (sy - self.nose_s[1]) * NOSE_SMOOTH)
        for p in self.popups:
            p["age"] += dt
        self.popups = [p for p in self.popups if p["age"] < p["life"]]
        st = self.state

        if st in ("calib", "count", "next") and face is not None and not self.use_mouse:
            self.place_on_nose()

        if st == "calib":
            if face is not None:
                _, ny, fs, _, _ = face
                if self.samples and abs(ny - sum(self.samples) / len(self.samples)) > 0.04:
                    self.samples, self.sizes = [], []          # they moved: start counting again
                self.samples.append(ny)
                self.sizes.append(fs)
            if len(self.samples) >= CALIB_FRAMES:
                self.center = sum(self.samples) / len(self.samples)
                self.ref_fs = sum(self.sizes) / len(self.sizes)
                self.ny_s, self.fs_s = self.center, self.ref_fs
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
            prev = self.bird_y
            if self.use_mouse:
                target = max(R, min(H - R, self.mouse_y))
                self.bird_y += (target - self.bird_y) * min(1.0, FOLLOW * dt)
            else:
                self.place_on_nose()
            self.tilt = max(-0.5, min(0.7, (self.bird_y - prev) * 0.08))
            if self.score < SPEED_RAMP_SCORE:                   # first 15 points: a little faster with every point
                self.speed = SPEED0 + (SPEED_AT_RAMP - SPEED0) * self.score / SPEED_RAMP_SCORE
            else:                                               # after that: keeps accelerating, like the dino game
                self.speed = min(SPEED_MAX, max(self.speed, SPEED_AT_RAMP) + SPEED_ACCEL * dt)
            if not self.pipes or self.pipes[-1]["x"] < W - spacing_for(self.speed):
                self.pipes.append(self.new_pipe())
            speed = self.speed * dt
            for p in self.pipes:
                p["x"] -= speed
                if not p["passed"] and p["x"] + PX1 < self.bird_x - R:
                    p["passed"] = True
                    self.scored()
                half = p["gap"] / 2
                hit_x = p["x"] + PX0 < self.bird_x + R * .85 and p["x"] + PX1 > self.bird_x - R * .85
                if hit_x and (self.bird_y - R * .85 < p["gap_y"] - half or self.bird_y + R * .85 > p["gap_y"] + half):
                    self.fin = self.score
                    self.best = max(self.best, self.score)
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

    def place_on_nose(self):
        if self.nose_s is not None:
            self.bird_x = max(R, min(W - R, self.nose_s[0]))
            self.bird_y = max(R, min(H - R, self.nose_s[1]))

    # ---- keyboard ----
    def handle_key(self, key, now):
        st = self.state
        if st == "name":
            self.name_key(key, now)
            return
        if st == "confirm":
            if key in (ord("y"), ord("Y")):
                self.lb.reset()
                self.hl = None
                self.say("Leaderboard cleared", now)
            self.state = self.prev_state
            return
        ch = chr(key) if 0 <= key < 256 else ""
        if ch in "fF":
            self.full = not self.full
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
        elif ch in "mM" and st in ("over", "board", "next", "calib", "count"):
            self.go_menu(now)
        elif st == "menu":
            if ch in "12":
                self.mode = "practice" if ch == "1" else "comp"
                self.sfx.play("click")
                self.begin_player()
            elif ch in "lL":
                self.state, self.board_next, self.hl, self.board_msg = "board", False, None, ""
        elif ch in "cC" and st in ("calib", "count", "play", "over"):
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

    def name_key(self, key, now):
        self.name_t = now
        if key == 27:
            self.note, self.state = "Score not saved", "next"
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
        elif 32 <= key < 127 and chr(key) in NAME_CHARS and len(self.name_buf) < NAME_MAX:
            if not (key == 32 and not self.name_buf):
                self.name_buf += chr(key)
            self.name_err = ""

    # ---- drawing ----
    def scene(self):
        if self.cam_bg is None or self.state in GAME_OVER_STATES:
            return self.A["bg"]
        return self.cam_bg

    def scene_dim(self):
        if self.cam_bg is None or self.state in GAME_OVER_STATES:
            return self.A["bg_dim"].copy()
        return cv2.convertScaleAbs(self.cam_bg, alpha=CAM_DIM)

    def draw(self, now):
        st, A = self.state, self.A
        if st == "menu":
            return self.draw_menu(now)
        if st == "board":
            foot = "SPACE: next player    M: menu" if self.board_next else "SPACE: back to menu"
            return draw_board(A, self.lb.best(), self.hl, sub=self.board_msg or None, footer=foot, bg=self.scene_dim())
        if st == "name":
            return self.draw_name(now)
        if st == "confirm":
            f = self.scene_dim()
            text(f, "Reset leaderboard?", (W // 2, 260), 1.0, 2)
            text(f, "Y  yes, delete all scores", (W // 2, 330), 0.7, 1, BRASS_L)
            text(f, "any other key  cancel", (W // 2, 370), 0.7, 1)
            return f

        playing = st in ("play", "dying")
        f = render(A, self.pipes if playing or st == "over" else [], self.bird_y, self.tilt, self.score, playing,
                   self.scene(), self.bird_x)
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
        if self.preview is not None and st == "over":
            draw_preview(f, self.preview)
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
            return draw_board(A, rows, title="LEADERBOARD", footer="Press 1 or 2 to play", bg=self.scene_dim())
        f = self.scene_dim()
        draw_bird(f, A, 150 + 8 * math.sin(now * 2.5), 0.0, W // 2)
        text(f, "KHWOPPY BIRD", (W // 2, 255), 1.5, 3)
        text(f, "Fly with your nose!", (W // 2, 303), 0.8, 1, BRASS_L)
        for i, (k, label) in enumerate([("1", "Practice"), ("2", "Competitive"), ("L", "Leaderboard")]):
            text_l(f, k, col_x(130), 385 + i * 50, 0.9, 2, BRASS_L)
            text_l(f, label, col_x(185), 385 + i * 50, 0.9, 1)
        text(f, "F fullscreen    S sound    + / - sensitivity", (W // 2, H - 52), 0.5, 1)
        text(f, "Q  quit", (W // 2, H - 26), 0.5, 1)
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

    def draw_name(self, now):
        f = self.A["bg_dim"].copy()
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
    cap = mesh = None
    if not use_mouse:
        cap = cv2.VideoCapture(CAM_INDEX)
        if cap.isOpened():
            import mediapipe as mp
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            try:
                mesh = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                    base_options=mp_tasks.BaseOptions(model_asset_path=FACE_MODEL),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=MAX_FACES,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                ))
            except Exception as e:
                print(f"Could not start face tracking ({e}).")
                print(f"Put the model at {FACE_MODEL}. Falling back to mouse control.")
                cap.release()
                cap, use_mouse = None, True
        else:
            print("Could not open the camera, falling back to mouse control.")
            cap, use_mouse = None, True

    g = Game(A, lb, sfx, use_mouse)
    view = SimpleNamespace(scale=1.0, ox=0, oy=0)
    win_flags = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL
    cv2.namedWindow(WIN, win_flags)
    cv2.resizeWindow(WIN, W, H)
    cv2.setMouseCallback(WIN, lambda e, x, y, fl, pa: setattr(g, "mouse_y", (y - view.oy) / view.scale))
    two_windows, shown_board, is_full = "--board" in sys.argv, None, False
    if two_windows:
        cv2.namedWindow(BOARD_WIN, win_flags)
        cv2.resizeWindow(BOARD_WIN, W, H)

    last = time.time()
    last_ts = 0
    while True:
        now = time.time()
        dt = min(3.0, (now - last) * 60)
        last = now

        face = None
        zoom = SENS_ZOOM[lb.sens - 1]
        if cap is not None:
            ok, cam = cap.read()
            if ok:
                cam = cv2.flip(cam, 1)                                  # mirror, like a selfie
                last_ts = max(last_ts + 1, int(time.monotonic() * 1000))   # VIDEO mode needs increasing timestamps
                res = mesh.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)), last_ts)
                ch, cw = cam.shape[:2]
                g.preview = cv2.resize(cam, (PREV_W, PREV_H))
                faces = []
                for marks in res.face_landmarks or []:
                    lm = marks
                    eye_l, eye_r = lm[EYE_OUTER_L], lm[EYE_OUTER_R]
                    fs = math.hypot((eye_l.x - eye_r.x) * cw, (eye_l.y - eye_r.y) * ch) / ch
                    faces.append((lm[NOSE_TIP].x, lm[NOSE_TIP].y, fs))
                picked = g.track(faces, now, cw / ch)
                if picked is not None:
                    face = (*picked, *cam_to_screen(picked[0], picked[1], cw, ch, zoom))
                g.cam_bg = zoom_center(cover_crop(cam), zoom)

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

    if mesh is not None:
        mesh.close()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()