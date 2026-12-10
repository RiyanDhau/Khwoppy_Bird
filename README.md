# Khwoppy Bird

A Flappy-style game you steer with your nose. The webcam fills the screen, the
mascot sits on your nose, and you guide it through Khwopa brick pillars by
moving your head. When you crash, the game saves a story-sized photo card of
the moment so players can share it.

## What you need

- A laptop or desktop with a webcam
- Python **3.12, 3.13 or 3.14**. Python 3.11 and older will not work.
- About 700 MB of free disk space for the libraries

| System | Works? |
|---|---|
| Windows 10/11 (Intel/AMD or ARM) | Yes |
| Linux, 64-bit Intel/AMD or ARM (Ubuntu 24.04+, Fedora, Arch, ...) | Yes |
| Mac with Apple Silicon (M1 or newer) on macOS 15 Sequoia or newer | Yes |
| Mac with Apple Silicon on macOS 14 or older | No: update macOS first |
| Intel Mac | No: MediaPipe 1.2.3 has no Intel Mac build |

## Install

Download the project first: either `git clone` it, or click **Code → Download
ZIP** on GitHub and unzip it. Then open a terminal **inside the project
folder** (the one with `nose_flap.py` in it) and follow the steps for your
system.

### Windows

1. Install Python 3.12 from <https://www.python.org/downloads/>. On the first
   installer screen, tick **"Add python.exe to PATH"**.
2. In the project folder, open PowerShell (Shift + right-click → *Open
   PowerShell window here*) and run:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install --upgrade pip
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

3. Start the game:

   ```powershell
   .venv\Scripts\python nose_flap.py
   ```

### macOS (Apple Silicon, macOS 15+)

1. Install Python 3.12 from <https://www.python.org/downloads/>, or with
   Homebrew: `brew install python@3.12`.
2. In Terminal, inside the project folder:

   ```bash
   python3.12 -m venv .venv
   .venv/bin/python -m pip install --upgrade pip
   .venv/bin/python -m pip install -r requirements.txt
   ```

3. Start the game:

   ```bash
   .venv/bin/python nose_flap.py
   ```

   The first time, macOS asks whether Terminal (or VS Code) may use the camera.
   Click **Allow**. If you clicked *Don't Allow*, see
   [Troubleshooting](#troubleshooting).

### Linux

1. Check your Python version with `python3 --version`. Ubuntu 24.04 and newer
   ship 3.12. On older systems, use the uv method below, which brings its own
   Python.
2. On Debian/Ubuntu, install the venv module and the libraries OpenCV needs:

   ```bash
   sudo apt install python3-venv libgl1 libglib2.0-0
   ```

3. Inside the project folder:

   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install --upgrade pip
   .venv/bin/python -m pip install -r requirements.txt
   .venv/bin/python nose_flap.py
   ```

### Any system: the quick way with uv

[uv](https://docs.astral.sh/uv/getting-started/installation/) downloads the
right Python for you, so this works even if your system Python is too old:

```bash
uv venv -p 3.12
uv pip install -r requirements.txt
```

Then start the game with `.venv/bin/python nose_flap.py`, or on Windows
`.venv\Scripts\python nose_flap.py`.

## Playing

Sit about an arm's length from the webcam, with your face well lit.

1. Press **1** (Practice) or **2** (Competitive).
2. **Hold still** for a moment while the game finds your face.
3. **Move your head up and down** when asked. This sizes the course to you.
4. After the 3-2-1, move your nose to fly the bird through the gaps.

In Competitive mode, players type their name after a run and it goes on the
leaderboard.

| Key | Where | What it does |
|---|---|---|
| `1` / `2` | Menu | Practice / Competitive |
| `L` | Menu | Leaderboard |
| `SPACE` | Game over | Play again / next player |
| `C` | In game | Re-centre (calibrate again) |
| `M` | Anywhere | Back to the menu |
| `F` | Anywhere | Fullscreen on/off |
| `S` | Anywhere | Sound on/off |
| `+` / `-` | Anywhere | Sensitivity |
| `P` | Anywhere | Share photos on/off |
| `Enter` / `Esc` | Name screen | Save name / skip |
| `O` | Share screen | Open the photo on this laptop |
| `Shift+R` | Menu or leaderboard | Reset the leaderboard (staff PIN) |
| `Q` / `Esc` | Menu | Quit |

Start-up options:

- `nose_flap.py --mouse` lets you play with the mouse instead of the camera,
  which is handy for testing.
- `nose_flap.py --board` opens a second leaderboard window that you can drag to
  a projector or second screen.

## Share photos

Every time a player crashes, the game makes a **1080 × 1920 story card** (the
size Instagram, Facebook and WhatsApp stories use). The card shows the camera
image at the moment of the crash with the pillar that got them, the time of
death, their score and medal, and their name in Competitive mode.

Right after the crash (in Competitive mode, after they type their name), the
game shows the card on screen next to a **QR code**:

1. The player connects their phone to **the same Wi-Fi as the laptop** and
   scans the code with the camera app.
2. Their phone opens a page with the photo and a **Save photo** button. On
   iPhone, they tap and hold the photo and choose *Save to Photos*.
3. They post it to their story.

On the share screen:

- `SPACE` plays again (Practice) or moves on to the leaderboard or the next
  player (Competitive).
- `O` opens the card on the laptop in the normal photo viewer. Use the viewer's
  Share button to AirDrop it (Mac), or send it by Nearby Share or WhatsApp
  (Windows).
- `M` goes back to the menu.

Details:

- **Backup copy:** every card is also saved in the `shots/` folder next to
  `nose_flap.py`, for example
  `shots/0042_2026-12-10_15-30-12_27pts_Anjali.jpg`. The share screen shows the
  number (`Photo #0042`), so you can find the file later if scanning didn't
  work.
- **Wi-Fi:** the QR code only works while the game is running, and only for
  phones on the same network. Many venue and college Wi-Fi networks block
  devices from reaching each other. If scans don't load, bring your own
  network: a staff phone's hotspot, a small travel router, or on Windows the
  laptop's own hotspot (*Settings → Network & internet → Mobile hotspot*).
  Connect the laptop and the players' phones to it. It doesn't need internet.
- **First run:** Windows asks whether Python may use the network. Tick
  **Private networks** and click *Allow*. macOS asks whether to accept
  incoming connections. Click *Allow*.
- **No Wi-Fi at all:** the share screen says *Saved on this laptop, ask us for
  it*. Use `O`, or send the file from `shots/`.
- **Turning photos off:** press `P`. Always ask before taking someone's photo,
  and turn it off for anyone who says no, including children whose parents say
  no.
- **Privacy:** nothing is uploaded to the internet. Each photo gets its own
  random link, and the page never lists other people's photos. Anyone on the
  same Wi-Fi who has a link can open that one photo while the game is running.
  `shots/` is never committed to git. Delete the folder after the event if you
  don't need it.

To change the hashtag, add your event name, turn photos off by default, or turn
the QR code off, edit these lines near the top of `nose_flap.py`:

```python
SHARE_PHOTOS = True
SHARE_TAG = "#KhwoppyBird"
SHARE_EVENT = ""
SHARE_QR = True
SHARE_PORT = 8765
```

For example, `SHARE_EVENT = "Khwopa Tech Fest 2026"` prints the event name next
to the hashtag on every card.

## Resetting the leaderboard

Press `Shift+R` on the menu or the leaderboard screen, type the staff PIN, and
press `Enter`. `Esc` cancels. After three wrong tries it gives up and keeps the
scores.

- **Set your own PIN before the event.** The default is `2468`. Change
  `STAFF_PIN` near the top of `nose_flap.py`, or set the `KHWOPPY_PIN`
  environment variable so the PIN isn't saved in the code:
  - Windows (PowerShell): `$env:KHWOPPY_PIN = "7391"; .venv\Scripts\python nose_flap.py`
  - macOS / Linux: `KHWOPPY_PIN=7391 .venv/bin/python nose_flap.py`
- **Nothing is lost.** Before clearing, the game saves the old board to
  `leaderboard_backups/leaderboard_<date>_<time>.json`. If it can't write that
  backup, it doesn't clear anything.
- **Undoing a reset:** close the game, copy the backup file over
  `leaderboard.json`, and start the game again.

## Customising

- **Mascot and background:** replace `assets/character.png` (a transparent PNG
  works best) and `assets/background.png`. The background only shows when
  there is no camera.
- **Difficulty, speeds and other settings:** these are near the top of
  `nose_flap.py`, under `SETTINGS`.

## Troubleshooting

**The wrong camera opens.** Set `CAM_INDEX = 1` near the top of `nose_flap.py`
(or 2, and so on).

**"Face tracking is unavailable… Falling back to mouse control."** MediaPipe
did not load. Make sure you are starting the game with the Python inside
`.venv`, as shown above. If that doesn't fix it, run the install step again and
look for errors.

**`pip` says "No matching distribution found for mediapipe==1.2.3" or for
`opencv-contrib-python`.** Your Python version or computer isn't supported.
Check the table at the top: you need Python 3.12–3.14, and on a Mac you need
Apple Silicon with macOS 15+.

**macOS: black screen or "Could not open the camera".** Open *System Settings →
Privacy & Security → Camera*, turn on Terminal (or VS Code), then quit and
reopen it.

**Linux: `ImportError: libGL.so.1`.** Run
`sudo apt install libgl1 libglib2.0-0` (on Fedora:
`sudo dnf install mesa-libGL glib2`).

**Linux: the window doesn't appear (Wayland).** Start the game with
`QT_QPA_PLATFORM=xcb .venv/bin/python nose_flap.py`.

**Linux: "Could not open the camera".** Add yourself to the video group with
`sudo usermod -aG video $USER`, then log out and back in. Also close any other
app that is using the camera.

**pygame errors after upgrading an old setup.** The game now uses `pygame-ce`.
Run `pip uninstall pygame`, then `pip install -r requirements.txt` again.

**Phones can't open the QR link.** Check that the phone is on the same Wi-Fi
as the laptop, and that you clicked *Allow* when the firewall asked. On
Windows, the network must be set to *Private*. If it still fails, the venue
Wi-Fi is probably blocking devices from reaching each other: use your own
hotspot or router (see [Share photos](#share-photos)).

**The game feels laggy.** Close other apps that use the camera (Zoom, Teams,
the browser), and plug the laptop into power.
