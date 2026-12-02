"""Nose Flap: a Flappy Bird game steered by your nose (webcam + MediaPipe + OpenCV).

Assets (optional) go in ./assets : character.png  and  background.png
Keys: SPACE = play again, C = recalibrate, Q / ESC = quit.   Run with --mouse to test without a camera.
"""
import math
import os
import random
import sys
import time

import cv2
import numpy as np

# ---------------- settings ----------------
W, H = 480, 640            # game size in pixels
CS = 64                    # character size (longest side)
R = 20                     # character hit radius (bigger = harder)
BX = 120                   # character x position
GAP = 200                  # gap between pillars (smaller = harder)
RANGE = 0.12               # how far you move your nose (fraction of camera frame) to cover half the screen
ROUND_CROP = False         # True = crop the character image to a circle (good for face photos)
CAM_INDEX = 0              # try 1 if the wrong camera opens
PW, SX, SW = 76, 12, 52    # pillar texture width, shaft x, shaft width
PX0, PX1 = 10, 66          # pillar hit-box x range inside the texture
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
WIN = "Nose Flap"

GOLD, GOLD2, GOLDD = (65, 164, 217), (114, 207, 242), (28, 106, 154)   # BGR


# ---------------- small helpers ----------------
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


def text(img, s, center, scale=0.8, th=2, color=(227, 246, 253)):
    font = cv2.FONT_HERSHEY_DUPLEX
    (w, h), _ = cv2.getTextSize(s, font, scale, th)
    org = (center[0] - w // 2, center[1] + h // 2)
    cv2.putText(img, s, org, font, scale, (58, 43, 29), th + 4, cv2.LINE_AA)
    cv2.putText(img, s, org, font, scale, color, th, cv2.LINE_AA)


def panel(img, lines):
    img[:] = (img * 0.35).astype(np.uint8)
    y = H // 2 - 18 * len(lines)
    for i, line in enumerate(lines):
        text(img, line, (W // 2, y + i * 36), 1.1 if i == 0 else 0.7, 2 if i == 0 else 1)


# ---------------- Newari pillar (drawn once) ----------------
def _diamond(t, cx, cy, r):
    pts = np.array([[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]], np.int32)
    cv2.fillPoly(t, [pts], GOLD + (255,), cv2.LINE_AA)


def _mandala(t, cx, cy, r):
    for i in range(8):
        a = i * 45
        c = (int(cx + math.sin(math.radians(a)) * r * .55), int(cy - math.cos(math.radians(a)) * r * .55))
        axes = (max(1, int(r * .26)), int(r * .5))
        cv2.ellipse(t, c, axes, a, 0, 360, (8, 18, 42, 255), -1, cv2.LINE_AA)
        cv2.ellipse(t, c, axes, a, 0, 360, GOLD + (255,), 1, cv2.LINE_AA)
    cv2.circle(t, (cx, cy), max(1, int(r * .2)), GOLD + (255,), -1, cv2.LINE_AA)


def _strut(t, mirror):
    f = (lambda x: PW - x) if mirror else (lambda x: x)
    pts = np.array([[f(SX), 60], [f(SX), 44], [f(3), 16], [f(19), 16], [f(SX + 6), 34], [f(SX + 6), 60]], np.int32)
    cv2.fillPoly(t, [pts], (24, 52, 106, 255), cv2.LINE_AA)
    cv2.polylines(t, [pts], True, GOLD + (255,), 1, cv2.LINE_AA)
    cv2.circle(t, (f(13), 29), 4, GOLD + (255,), -1, cv2.LINE_AA)
    cv2.circle(t, (f(13), 29), 1, (6, 17, 42, 255), -1, cv2.LINE_AA)


def make_pillar():
    """RGBA pillar, H tall. Capital (carved beam + struts + lotus collar) is at the TOP, facing the gap."""
    t = np.zeros((H, PW, 4), np.uint8)
    wood = [(0, (10, 23, 53)), (.28, (34, 74, 138)), (.5, (47, 102, 176)), (.76, (23, 53, 110)), (1, (6, 17, 42))]
    put_block(t, 56, SX, grad(SW, H - 56, wood, vertical=False))
    for y in range(72, H, 92):                                    # carved sections down the shaft
        put_block(t, y, SX - 3, grad(10, SW + 6, [(0, GOLD2), (.5, GOLD), (1, GOLDD)], vertical=True))  # brass ring
        reg = t[y + 14:y + 80, SX + 5:SX + SW - 5, :3]
        reg[:] = (reg * 0.45).astype(np.uint8)                    # recessed panel
        cv2.rectangle(t, (SX + 5, y + 14), (SX + SW - 6, y + 79), GOLD + (255,), 1)
        _mandala(t, SX + SW // 2, y + 47, 17)
        _diamond(t, SX + SW // 2, y + 22, 4)
        _diamond(t, SX + SW // 2, y + 72, 4)
    beam = grad(PW, 16, [(0, (6, 17, 42)), (.5, (27, 61, 122)), (1, (6, 17, 42))], vertical=False)
    put_block(t, 0, 0, beam)
    for sl in (np.s_[0:3, :], np.s_[13:16, :], np.s_[:16, 0:6], np.s_[:16, PW - 6:]):
        t[sl][..., :3] = GOLD
    _strut(t, False)
    _strut(t, True)
    for i in range(4):                                            # lotus-petal collar
        c = (int(SX + SW * (i + .5) / 4), 60)
        cv2.ellipse(t, c, (SW // 8, 10), 0, 0, 360, GOLD + (255,), -1, cv2.LINE_AA)
        cv2.ellipse(t, c, (SW // 8, 10), 0, 0, 360, (10, 58, 90, 255), 1, cv2.LINE_AA)
    return t


def make_plinth():
    t = np.zeros((46, 92, 4), np.uint8)
    for i in range(6):
        c = (int(10 + i * 14.4), 28)
        cv2.ellipse(t, c, (7, 10), 0, 0, 360, (162, 177, 185, 255), -1, cv2.LINE_AA)
        cv2.ellipse(t, c, (7, 10), 0, 0, 360, (77, 87, 94, 255), 1, cv2.LINE_AA)
    t[30:46] = (122, 135, 143, 255)
    t[30:34] = (145, 159, 167, 255)
    t[42:46] = (93, 104, 111, 255)
    return t


# ---------------- assets ----------------
def find_asset(stem):
    for ext in ("png", "jpg", "jpeg", "webp", "bmp"):
        p = os.path.join(ASSETS, f"{stem}.{ext}")
        if os.path.isfile(p):
            return p
    return None


def default_background():
    sky = grad(H, W, [(0, (232, 211, 143)), (1, (193, 231, 246))], vertical=True)
    for x, peak, hw in [(60, 300, 170), (240, 250, 200), (420, 320, 160)]:
        cv2.fillPoly(sky, [np.array([[x - hw, 480], [x, peak], [x + hw, 480]], np.int32)], (217, 199, 184), cv2.LINE_AA)
        k = int((480 - peak) * .22)
        cv2.fillPoly(sky, [np.array([[x, peak], [x - int(hw * .22), peak + k], [x + int(hw * .22), peak + k]], np.int32)],
                     (255, 255, 255), cv2.LINE_AA)
    return sky


def load_background():
    p = find_asset("background")
    img = cv2.imread(p, cv2.IMREAD_COLOR) if p else None
    if img is None:
        print("No assets/background.* found, using the built-in background.")
        return default_background()
    h, w = img.shape[:2]
    s = max(W / w, H / h)
    img = cv2.resize(img, (max(W, round(w * s)), max(H, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    y0, x0 = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
    return img[y0:y0 + H, x0:x0 + W].copy()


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
        cv2.circle(img, (CS // 2, CS // 2), CS // 2 - 2, (227, 246, 253, 255), 2, cv2.LINE_AA)
    else:
        s = CS / max(w, h)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    y0, x0 = (S - h) // 2, (S - w) // 2
    sprite[y0:y0 + h, x0:x0 + w] = img
    return sprite


def load_assets():
    pillar, plinth = make_pillar(), make_plinth()
    return {"bg": load_background(), "sprite": load_character(),
            "pillar": pillar, "pillar_f": pillar[::-1].copy(),
            "plinth": plinth, "plinth_f": plinth[::-1].copy()}


# ---------------- drawing ----------------
def render(A, pipes, bird_y, tilt, score):
    f = A["bg"].copy()
    for p in pipes:
        x = int(p["x"])
        top_h, bot_y = int(p["gap_y"] - GAP / 2), int(p["gap_y"] + GAP / 2)
        overlay(f, A["pillar"], x, bot_y)                 # lower pillar
        overlay(f, A["plinth"], x - 8, H - 46)
        overlay(f, A["pillar_f"], x, top_h - H)           # upper pillar (flipped)
        overlay(f, A["plinth_f"], x - 8, 0)
    S = A["sprite"].shape[0]
    M = cv2.getRotationMatrix2D((S / 2, S / 2), -math.degrees(tilt * 0.6), 1.0)
    spr = cv2.warpAffine(A["sprite"], M, (S, S), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    overlay(f, spr, BX - S // 2, int(bird_y) - S // 2)
    text(f, str(score), (W // 2, 80), 1.8, 3)
    return f


# ---------------- main loop ----------------
def main():
    A = load_assets()
    use_mouse = "--mouse" in sys.argv
    cap = face = None
    if not use_mouse:
        cap = cv2.VideoCapture(CAM_INDEX)
        if cap.isOpened():
            import mediapipe as mp
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            face = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5,
                                                   min_tracking_confidence=0.5)
        else:
            print("Could not open the camera, falling back to mouse control.")
            cap, use_mouse = None, True

    mouse = {"y": H / 2}
    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, lambda e, x, y, fl, pa: mouse.update(y=y))

    state = "play" if use_mouse else "calib"
    samples, center, nx, ny = [], 0.5, None, None
    bird_y, tilt, pipes, score, best = H / 2, 0.0, [], 0, 0
    last, preview = time.time(), None

    def restart():
        nonlocal bird_y, tilt, pipes, score
        bird_y, tilt, pipes, score = H / 2, 0.0, [], 0

    while True:
        now = time.time()
        dt = min(3.0, (now - last) * 60)
        last = now

        if cap is not None:
            ok, cam = cap.read()
            if ok:
                cam = cv2.flip(cam, 1)                                  # mirror, like a selfie
                res = face.process(cv2.cvtColor(cam, cv2.COLOR_BGR2RGB))
                if res.multi_face_landmarks:
                    lm = res.multi_face_landmarks[0].landmark[1]        # landmark 1 = nose tip
                    nx, ny = lm.x, lm.y
                else:
                    nx = ny = None
                preview = cv2.resize(cam, (112, 84))
                if ny is not None:
                    cv2.circle(preview, (int(nx * 112), int(ny * 84)), 4, (61, 122, 255), -1)

        if state == "calib":
            if ny is not None:
                samples.append(ny)
            if len(samples) >= 45:
                center = sum(samples) / len(samples)
                restart()
                state = "play"
        elif state == "play":
            target = mouse["y"] if use_mouse else (H / 2 + (ny - center) / RANGE * (H / 2) if ny is not None else bird_y)
            target = max(R, min(H - R, target))
            prev = bird_y
            bird_y += (target - bird_y) * min(1.0, 0.3 * dt)
            tilt = max(-0.5, min(0.7, (bird_y - prev) * 0.08))
            if not pipes or pipes[-1]["x"] < W - 240:
                pipes.append({"x": float(W), "gap_y": random.uniform(140, H - 140), "passed": False})
            speed = (2.8 + min(score, 20) * 0.05) * dt
            for p in pipes:
                p["x"] -= speed
                if not p["passed"] and p["x"] + PX1 < BX - R:
                    p["passed"] = True
                    score += 1
                hit_x = p["x"] + PX0 < BX + R * .85 and p["x"] + PX1 > BX - R * .85
                if hit_x and (bird_y - R * .85 < p["gap_y"] - GAP / 2 or bird_y + R * .85 > p["gap_y"] + GAP / 2):
                    best, state = max(best, score), "over"
                    break
            pipes = [p for p in pipes if p["x"] > -PW]

        frame = render(A, pipes, bird_y, tilt, score)
        if preview is not None:
            frame[H - 140:H - 56, W - 120:W - 8] = preview
            cv2.rectangle(frame, (W - 120, H - 140), (W - 9, H - 57), (227, 246, 253), 2)
        if state == "calib":
            panel(frame, ["Hold still", "Look straight at the screen" if ny is not None else "Can't see your face"])
        elif state == "over":
            panel(frame, ["Game over", f"Score {score}    Best {best}", "SPACE: play again", "C: recalibrate", "Q: quit"])
        elif state == "play" and not use_mouse and ny is None:
            text(frame, "Can't see your face", (W // 2, H - 80), 0.7, 1)

        cv2.imshow(WIN, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" ") and state == "over":
            restart()
            state = "play"
        if key == ord("c") and cap is not None:
            samples, state = [], "calib"
            restart()

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
