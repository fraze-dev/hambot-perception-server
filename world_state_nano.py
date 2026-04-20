"""
world_state_nano.py - Multi-Robot World State Estimator
Overhead Perception System
Author: Aaron Fraze
Date: April 15, 2026

Purpose:
    Multi-robot evolution of world_state.py.
    Tracks N robots simultaneously, each identified by a unique ArUco marker ID.
    No ball detection — robot detection only.

    Each frame:
        1. Runs ArUco detector  -- detects all markers in frame
        2. Runs HSV detector    -- green blob fallback positions (no identity)
        3. Per robot: applies ArUco -> HSV fallback logic (Option 3)
           HSV blobs are only used to fill position for a robot already
           identified by ArUco recently. HSV never assigns identity.
        4. Holds last-known heading per robot with per-robot age counter
        5. Packages everything into a clean FrameState ready for TCP broadcast

    Identity rule (Option 3):
        ArUco seen this frame       -> full position + fresh heading
        ArUco lost < MAX_HSV_AGE frames -> HSV nearest blob fills position,
                                           heading held from last ArUco
        ArUco lost >= MAX_HSV_AGE frames -> robot marked 'lost', no HSV guess

    This prevents blob-swap errors when two robots are close together and
    both lose ArUco in the same frame.

Usage:
    from camera import RealSenseCamera
    from world_state_nano import WorldStateNano

    cam   = RealSenseCamera(camera_height_cm=220.0)
    world = WorldStateNano(
        cam,
        marker_ids    = [1, 7, 42],
        goal_position = (110.0, 0.0),   # optional
    )

    while True:
        frame_data = cam.get_frame()
        state      = world.update(frame_data)
        print(state.to_dict())   # JSON-ready for TCP broadcast
"""

import time
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

from camera import RealSenseCamera
from aruco_detector import ArucoDetector
from hsv_detector import HsvDetector


# ── Tunable constants ─────────────────────────────────────────────────────────

# ArUco confidence below this -> attempt HSV fallback for position
ARUCO_CONF_THRESHOLD = 0.50

# HSV confidence below this -> don't use blob even as position fallback
HSV_CONF_THRESHOLD   = 0.30

# Max frames since last ArUco detection before HSV fallback is disabled.
# Beyond this age, robot is marked 'lost' — we won't guess identity from HSV.
MAX_HSV_AGE          = 1000

# Heading age above this (frames) -> warn robot heading is stale
HEADING_STALE_FRAMES = 10

# Max distance (cm) a HSV blob can be from last known robot position
# to be considered a match for that robot during fallback.
# Prevents assigning a far-away blob to the wrong robot.
HSV_MAX_MATCH_DIST_CM = 30.0


# ── Numpy type cleaner ────────────────────────────────────────────────────────

def _numpy_clean(obj):
    """Recursively convert numpy scalar types to native Python for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _numpy_clean(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_numpy_clean(v) for v in obj]
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# ── State dataclasses ─────────────────────────────────────────────────────────

@dataclass
class RobotState:
    """
    Position, heading, and detection metadata for one robot in one frame.

    Fields:
        detected        False if robot is completely lost this frame
        x, y            World position in cm (held from last known if lost)
        heading_deg     0=right, 90=up, increases CCW
        heading_current True if heading came from ArUco this frame
        heading_age     Frames since last fresh ArUco heading (0 = this frame)
        source          'aruco', 'hsv', or 'lost'
        confidence      0.0-1.0 detection confidence
    """
    detected:        bool  = False
    x:               float = 0.0
    y:               float = 0.0
    heading_deg:     float = 0.0
    heading_current: bool  = False
    heading_age:     int   = 0
    source:          str   = 'lost'
    confidence:      float = 0.0


@dataclass
class GoalState:
    """Goal position. Static — set once at WorldStateNano init."""
    x: float = 0.0
    y: float = 0.0


@dataclass
class FrameState:
    """
    Complete world state for one frame.
    Serializes to the JSON packet sent over TCP to all connected robots.

    robots is a dict keyed by ArUco marker ID (as string) for clean JSON:
        { "1": RobotState, "7": RobotState, ... }

    goal is None if no goal was configured at server startup.
    """
    timestamp: float                    = 0.0
    frame_id:  int                      = 0
    fps:       float                    = 0.0
    robots:    dict                     = field(default_factory=dict)
    goal:      Optional[GoalState]      = None

    def to_dict(self) -> dict:
        """
        Convert to a JSON-serializable dict.
        This is the exact payload broadcast over TCP each frame.
        """
        d = {
            'timestamp': self.timestamp,
            'frame_id':  self.frame_id,
            'fps':       self.fps,
            'robots':    {k: _numpy_clean(asdict(v))
                          for k, v in self.robots.items()},
        }
        if self.goal is not None:
            d['goal'] = _numpy_clean(asdict(self.goal))
        return d


# ── Per-robot tracking state ──────────────────────────────────────────────────

class _RobotTracker:
    """
    Internal state tracker for a single robot across frames.

    Maintains heading history and last-known position so we can apply
    the ArUco -> HSV fallback logic correctly per robot.
    """

    def __init__(self, marker_id: int):
        self.marker_id        = marker_id
        self.last_heading_deg: float = 0.0   # last heading from ArUco
        self.heading_age:      int   = 0     # frames since last ArUco heading
        self.last_x:           float = 0.0   # last known world position
        self.last_y:           float = 0.0


# ── WorldStateNano ────────────────────────────────────────────────────────────

class WorldStateNano:
    """
    Multi-robot world state estimator. No ball detection.

    Instantiate once at startup, call update() every frame.

    Args:
        camera:               Initialized RealSenseCamera instance.
        marker_ids:           List of ArUco marker IDs to track.
                              e.g. [1, 7, 42]
        goal_position:        Optional (x_cm, y_cm) of goal in world frame.
                              If None, 'goal' key is omitted from the packet.
        aruco_conf_threshold: ArUco confidence below which HSV fallback is tried.
        hsv_conf_threshold:   HSV confidence below which blob is rejected.
    """

    def __init__(
        self,
        camera:               RealSenseCamera,
        marker_ids:           list[int],
        goal_position:        Optional[tuple] = None,
        aruco_conf_threshold: float           = ARUCO_CONF_THRESHOLD,
        hsv_conf_threshold:   float           = HSV_CONF_THRESHOLD,
    ):
        self.cam                  = camera
        self.marker_ids           = marker_ids
        self.aruco_conf_threshold = aruco_conf_threshold
        self.hsv_conf_threshold   = hsv_conf_threshold

        # Goal — optional
        self.goal = GoalState(x=goal_position[0], y=goal_position[1]) \
                    if goal_position is not None else None

        # ── Detectors ─────────────────────────────────────────────────────────
        self.aruco = ArucoDetector(camera)
        self.hsv   = HsvDetector(camera)

        # ── Per-robot trackers ────────────────────────────────────────────────
        self._trackers: dict[int, _RobotTracker] = {
            mid: _RobotTracker(mid) for mid in marker_ids
        }

        # ── FPS tracking ──────────────────────────────────────────────────────
        self._frame_id:    int   = 0
        self._fps_history: deque = deque(maxlen=30)
        self._last_time:   float = time.time()

        # ── Last raw detector outputs (for draw_world_state overlays) ─────────
        self._last_aruco_detections: list = []
        self._last_hsv_detections:   dict = {}

        print(f"[WorldStateNano] Initialized")
        print(f"  Tracking marker IDs : {marker_ids}")
        print(f"  Goal position       : {goal_position if goal_position else 'not set'}")
        print(f"  ArUco threshold     : {aruco_conf_threshold}")
        print(f"  HSV threshold       : {hsv_conf_threshold}")
        print(f"  Max HSV fallback age: {MAX_HSV_AGE} frames")

    # ── Main update ───────────────────────────────────────────────────────────

    def update(self, frame_data: dict) -> FrameState:
        """
        Run all detectors on one frame and return complete world state.

        Args:
            frame_data: dict from RealSenseCamera.get_frame()

        Returns:
            FrameState with robots dict and optional goal.
            Call state.to_dict() to get the JSON-ready broadcast payload.
        """
        now = time.time()

        # ── FPS ───────────────────────────────────────────────────────────────
        dt = now - self._last_time
        self._last_time = now
        if dt > 0:
            self._fps_history.append(1.0 / dt)
        fps = float(np.mean(self._fps_history)) if self._fps_history else 0.0
        self._frame_id += 1

        # ── Run detectors ─────────────────────────────────────────────────────
        aruco_detections = self.aruco.detect(frame_data)
        hsv_detections   = self.hsv.detect(frame_data)

        # Cache for draw_world_state()
        self._last_aruco_detections = aruco_detections
        self._last_hsv_detections   = hsv_detections

        # ── Build per-robot states ────────────────────────────────────────────
        # Collect all HSV green blobs available as position fallback candidates
        hsv_blobs = self._extract_hsv_blobs(hsv_detections)

        robots = {}
        for mid in self.marker_ids:
            tracker     = self._trackers[mid]
            robot_state = self._build_robot_state(
                tracker, aruco_detections, hsv_blobs
            )
            robots[str(mid)] = robot_state

        return FrameState(
            timestamp = now,
            frame_id  = self._frame_id,
            fps       = round(fps, 1),
            robots    = robots,
            goal      = self.goal,
        )

    # ── Robot state builder ───────────────────────────────────────────────────

    def _build_robot_state(
        self,
        tracker:          _RobotTracker,
        aruco_detections: list,
        hsv_blobs:        list,
    ) -> RobotState:
        """
        Build RobotState for one robot applying Option 3 fallback logic.

        Priority:
            1. ArUco detection for this marker ID with conf >= threshold
               -> position + fresh heading, reset heading age
            2. ArUco not found but heading_age < MAX_HSV_AGE
               -> find nearest HSV blob within HSV_MAX_MATCH_DIST_CM
               -> use blob for position, hold last ArUco heading
            3. ArUco not found and heading_age >= MAX_HSV_AGE
               -> robot is truly lost, do not guess from HSV
        """

        # ── Try ArUco first ───────────────────────────────────────────────────
        aruco_hit = None
        for det in aruco_detections:
            if det['id'] == tracker.marker_id and \
               det['confidence'] >= self.aruco_conf_threshold:
                aruco_hit = det
                break

        if aruco_hit is not None:
            pos = aruco_hit['position_world']
            x   = float(pos[0]) if pos else tracker.last_x
            y   = float(pos[1]) if pos else tracker.last_y

            # Update tracker with fresh ArUco data
            tracker.last_heading_deg = aruco_hit['heading_deg']
            tracker.heading_age      = 0
            tracker.last_x           = x
            tracker.last_y           = y

            return RobotState(
                detected        = True,
                x               = round(x, 2),
                y               = round(y, 2),
                heading_deg     = round(tracker.last_heading_deg, 2),
                heading_current = True,
                heading_age     = 0,
                source          = 'aruco',
                confidence      = round(aruco_hit['confidence'], 3),
            )

        # ── ArUco failed — increment age ──────────────────────────────────────
        tracker.heading_age += 1

        # ── Option 3: only use HSV if ArUco was seen recently ─────────────────
        if hsv_blobs: #tracker.heading_age < MAX_HSV_AGE and hsv_blobs:
            blob = self._nearest_blob(tracker.last_x, tracker.last_y, hsv_blobs)

            if blob is not None and blob['confidence'] >= self.hsv_conf_threshold:
                pos = blob.get('position_world')
                x   = float(pos[0]) if pos else tracker.last_x
                y   = float(pos[1]) if pos else tracker.last_y

                tracker.last_x = x
                tracker.last_y = y

                return RobotState(
                    detected        = True,
                    x               = round(x, 2),
                    y               = round(y, 2),
                    heading_deg     = round(tracker.last_heading_deg, 2),
                    heading_current = False,
                    heading_age     = tracker.heading_age,
                    source          = 'hsv',
                    confidence      = round(blob['confidence'], 3),
                )

        # ── Both failed or ArUco too stale — robot lost ───────────────────────
        return RobotState(
            detected        = False,
            x               = round(tracker.last_x, 2),
            y               = round(tracker.last_y, 2),
            heading_deg     = round(tracker.last_heading_deg, 2),
            heading_current = False,
            heading_age     = tracker.heading_age,
            source          = 'lost',
            confidence      = 0.0,
        )

    # ── HSV helpers ───────────────────────────────────────────────────────────

    def _extract_hsv_blobs(self, hsv_detections: dict) -> list:
        """
        Pull all usable green blobs from the HSV detector output.
        Returns a list of blob dicts, each with position_world and confidence.
        """
        blobs = []
        robot_det = hsv_detections.get('robot')
        if robot_det is not None:
            blobs.append(robot_det)
        # If HsvDetector ever returns multiple robot blobs, extend here
        return blobs

    def _nearest_blob(
        self,
        ref_x:  float,
        ref_y:  float,
        blobs:  list,
    ) -> Optional[dict]:
        """
        Find the HSV blob closest to (ref_x, ref_y) within HSV_MAX_MATCH_DIST_CM.
        Returns the blob dict or None if no blob is within range.
        """
        best_blob = None
        best_dist = HSV_MAX_MATCH_DIST_CM  # only accept blobs within this range

        for blob in blobs:
            pos = blob.get('position_world')
            if pos is None:
                continue
            bx, by = float(pos[0]), float(pos[1])
            dist = np.sqrt((bx - ref_x) ** 2 + (by - ref_y) ** 2)
            if dist < best_dist:
                best_dist = dist
                best_blob = blob

        return best_blob

    # ── Visualisation ─────────────────────────────────────────────────────────

    def draw_world_state(self, image: np.ndarray, state: FrameState) -> np.ndarray:
        """
        Draw the full world state onto a camera image for the lab display.

        Overlays on image:
            - ArUco marker outline + corner dots + heading arrow per robot
            - HSV fallback blob circle (when active for any robot)

        HUD text (top-left):
            - One row per robot: position, heading, source, staleness
            - Goal position (if configured)
            - FPS and frame counter
            - Connected client count (set externally via state or server)

        Args:
            image: BGR image from frame_data['color_image']
            state: FrameState from update()

        Returns:
            Annotated BGR image.
        """
        import cv2
        vis = image.copy()

        # ── ArUco overlays — all detected markers ─────────────────────────────
        for det in self._last_aruco_detections:
            corners   = det['corners'].astype(int)
            cx, cy    = det['center_pixel']
            conf      = det['confidence']
            heading   = det['heading_deg']
            marker_id = det['id']

            # Only highlight markers we're configured to track
            is_tracked = marker_id in self.marker_ids

            if conf >= 0.7:
                color = (0, 220, 0) if is_tracked else (180, 180, 180)
            elif conf >= 0.4:
                color = (0, 200, 200) if is_tracked else (140, 140, 140)
            else:
                color = (0, 60, 220)

            cv2.polylines(vis, [corners], True, color, 2)
            for corner in corners:
                cv2.circle(vis, tuple(corner), 4, (0, 0, 255), -1)
            cv2.circle(vis, (cx, cy), 5, (255, 255, 255), -1)

            # Heading arrow
            arrow_len = 50
            angle_rad = np.radians(heading)
            ax = int(cx + arrow_len * np.cos(angle_rad))
            ay = int(cy - arrow_len * np.sin(angle_rad))
            cv2.arrowedLine(vis, (cx, cy), (ax, ay), (0, 255, 255), 2, tipLength=0.3)

            cv2.putText(vis, f"ID:{marker_id}  {heading:.0f}deg  conf={conf:.2f}",
                        (cx - 30, cy - 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

            if det['position_world']:
                wx, wy, _ = det['position_world']
                cv2.putText(vis, f"({wx:.0f}, {wy:.0f}) cm",
                            (cx - 40, cy + 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 0), 1)

        # ── HSV robot blob overlays ───────────────────────────────────────────
        for robot_id_str, robot_state in state.robots.items():
            if robot_state.source == 'hsv':
                hsv_robot = self._last_hsv_detections.get('robot')
                if hsv_robot is not None:
                    rx, ry  = hsv_robot['circle_center']
                    rradius = hsv_robot['radius']
                    cv2.circle(vis, (rx, ry), rradius, (0, 200, 255), 2)
                    cv2.putText(vis, f"HSV fallback ID:{robot_id_str}",
                                (rx - 50, ry - rradius - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 1)

        # ── HUD text ──────────────────────────────────────────────────────────
        def hud(text, row, color=(220, 220, 220)):
            cv2.putText(vis, text, (10, 25 + row * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)

        hud_row = 0
        for robot_id_str, r in state.robots.items():
            src_color = {
                'aruco': (0, 255, 100),
                'hsv':   (0, 200, 255),
                'lost':  (0, 60, 255),
            }.get(r.source, (200, 200, 200))

            if r.detected:
                hdg_label = 'live' if r.heading_current else f'held {r.heading_age}fr'
                hud(f"ID:{robot_id_str} [{r.source.upper()}]  "
                    f"({r.x:.1f}, {r.y:.1f}) cm  "
                    f"hdg={r.heading_deg:.1f}° {hdg_label}  "
                    f"conf={r.confidence:.2f}",
                    hud_row, src_color)
                if not r.heading_current and r.heading_age > HEADING_STALE_FRAMES:
                    hud_row += 1
                    hud(f"  ID:{robot_id_str} WARNING: HEADING STALE ({r.heading_age} frames)",
                        hud_row, (0, 60, 255))
            else:
                hud(f"ID:{robot_id_str} LOST  "
                    f"last=({r.x:.1f}, {r.y:.1f})  "
                    f"hdg age={r.heading_age}fr",
                    hud_row, (0, 60, 255))
            hud_row += 1

        if state.goal is not None:
            hud(f"GOAL  ({state.goal.x:.1f}, {state.goal.y:.1f}) cm",
                hud_row, (220, 220, 80))
            hud_row += 1

        hud(f"FPS: {state.fps:.1f}  frame: {state.frame_id}",
            hud_row, (150, 150, 150))

        return vis

    def print_state(self, state: FrameState):
        """Print a concise one-line state summary per robot to console."""
        parts = [f"[{state.frame_id:05d}] {state.fps:.1f}fps"]
        for robot_id_str, r in state.robots.items():
            if r.detected:
                hdg_label = 'live' if r.heading_current else f'held+{r.heading_age}'
                parts.append(
                    f"ID:{robot_id_str}=[{r.source}] "
                    f"({r.x:.1f},{r.y:.1f}) "
                    f"hdg={r.heading_deg:.1f}° {hdg_label} "
                    f"conf={r.confidence:.2f}"
                )
            else:
                parts.append(f"ID:{robot_id_str}=LOST (age={r.heading_age}fr)")
        print(" | ".join(parts))


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    import cv2
    import argparse

    p = argparse.ArgumentParser(description='WorldStateNano live demo')
    p.add_argument('--marker-ids', nargs='+', type=int, default=[1],
                   help='ArUco marker IDs to track (e.g. --marker-ids 1 7 42)')
    p.add_argument('--goal-x', type=float, default=None, help='Goal X cm')
    p.add_argument('--goal-y', type=float, default=None, help='Goal Y cm')
    args = p.parse_args()

    goal = (args.goal_x, args.goal_y) \
           if args.goal_x is not None and args.goal_y is not None else None

    print("=" * 60)
    print("world_state_nano.py — Live Demo")
    print("=" * 60)
    print(f"  Tracking IDs : {args.marker_ids}")
    print(f"  Goal         : {goal if goal else 'not set'}")
    print("  Press 'p' to print state  'q' to quit")
    print()

    cam   = RealSenseCamera(resolution='1280x720', camera_height_cm=220.0)
    world = WorldStateNano(
        cam,
        marker_ids    = args.marker_ids,
        goal_position = goal,
    )

    cv2.namedWindow('WorldStateNano', cv2.WINDOW_NORMAL)

    try:
        while True:
            frame_data = cam.get_frame()
            if frame_data is None:
                continue

            state = world.update(frame_data)
            vis   = world.draw_world_state(frame_data['color_image'], state)

            cv2.imshow('WorldStateNano', vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                world.print_state(state)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        cv2.destroyAllWindows()
        cam.shutdown()
