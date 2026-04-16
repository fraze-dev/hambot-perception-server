# HamBot Perception Server

Overhead perception server for the HamBot system. Runs on a PC connected
to a ceiling-mounted Intel RealSense D435 camera. Detects robots in the
field using ArUco markers and streams world state JSON to all connected
robot clients over TCP.

---

## How the System Works

HamBot operates as part of a two-component system:

```
┌─────────────────────────────────┐         ┌──────────────────────────┐
│         Overhead PC             │   TCP   │         HamBot           │
│                                 │ ──────► │                          │
│  RealSense D435 (ceiling mount) │  JSON   │  world_state_receiver.py │
│  Detects all robots in field    │  ~30Hz  │                          │
│  Streams world state to clients │         │  Your behavior code      │
└─────────────────────────────────┘         └──────────────────────────┘
```

**This repo** — runs on the lab overhead PC. Detects robots via ArUco markers
with an HSV color fallback, and broadcasts a world state JSON packet to every
connected robot simultaneously.

**HamBot Client** — runs on each robot's Raspberry Pi. See:
[hambot-client](https://github.com/fraze-dev/hambot-client)

---

## Requirements

- Windows 10/11 PC (Linux also supported)
- Python 3.11+
- Intel RealSense D435 camera
- Intel RealSense SDK 2.x — install before pip packages:
  https://github.com/IntelRealSense/librealsense/releases

---

## Installation

```bash
git clone https://github.com/fraze-dev/hambot-perception-server.git
cd hambot-perception-server

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

pip install -r requirements.txt
```

> **Note:** Use `opencv-contrib-python`, not `opencv-python`. The contrib
> package includes the ArUco module required for marker detection.

---

## Quick Start

```bash
# Two robots, no goal
python world_state_server_nano.py --marker-ids 1 7

# Three robots with goal position
python world_state_server_nano.py --marker-ids 1 7 42 --goal-x 110 --goal-y 0

# Custom camera height (default is 220 cm)
python world_state_server_nano.py --marker-ids 1 7 --camera-height 185

# Headless (no display window)
python world_state_server_nano.py --marker-ids 1 7 --no-display
```

Robots can connect and disconnect at any time — the server keeps running
and detecting without interruption.

---

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--marker-ids` | required | ArUco marker IDs to track (space-separated) |
| `--host` | `0.0.0.0` | IP to bind (all interfaces) |
| `--port` | `9999` | TCP port (must match client) |
| `--goal-x` | none | Goal X position in cm (optional) |
| `--goal-y` | none | Goal Y position in cm (optional) |
| `--camera-height` | `220.0` | Camera height above floor in cm |
| `--no-display` | off | Run headless, no OpenCV window |

`--goal-x` and `--goal-y` must be provided together or not at all.

---

## Repository Structure

```
hambot-perception-server/
├── world_state_server_nano.py   # TCP server — run this
├── world_state_nano.py          # Multi-robot world state estimator
├── aruco_detector.py            # ArUco marker detection
├── hsv_detector.py              # HSV color detection (robot fallback)
├── camera.py                    # RealSense camera wrapper
├── hsv_profiles.json            # Saved HSV tuning profiles
├── requirements.txt
└── README.md
```

---

## Robot Detection

Each robot is identified by a unique ArUco marker (DICT_4X4_50).
The server tracks all configured marker IDs every frame.

**Detection priority per robot (Option 3 fallback):**
1. ArUco detected → full position + fresh heading
2. ArUco lost briefly (< 10 frames) → HSV green blob fills position, heading held
3. ArUco lost too long → robot marked `lost`, no HSV identity guessing

This prevents blob-swap errors when two robots are close together and both
lose ArUco in the same frame. HSV is never used to assign robot identity —
only ArUco can do that.

---

## HSV Tuning

HSV profiles are saved in `hsv_profiles.json`. The `hambot_green` profile
is included and tuned for the HamBot robot body color under typical lab
lighting.

To retune for your lighting conditions, run the HSV detector standalone:

```bash
python hsv_detector.py
```

Press `2` to tune the robot green profile, `s` to save.

---

## Finding Your PC's IP Address

Robots need to know the overhead PC's IP to connect.

```
# Windows
ipconfig
# Look for IPv4 Address on your WiFi adapter

# Linux
ip addr
```

---

## License

MIT
