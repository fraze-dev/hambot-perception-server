"""
world_state_server_nano.py - Multi-Robot TCP Broadcast Server
Overhead Perception System
Author: Aaron Fraze
Date: April 15, 2026

Purpose:
    Multi-robot evolution of world_state_server.py.
    Runs on the overhead Windows PC connected to the RealSense camera.

    Each frame:
        1. Captures a frame from the RealSense camera
        2. Calls WorldStateNano.update() — detects all configured robots
        3. Serializes FrameState to JSON
        4. Broadcasts to ALL connected robot clients simultaneously

    Handles multiple simultaneous robot connections.
    If one robot disconnects, the others keep receiving without interruption.
    If all robots disconnect, the server keeps running and detecting —
    robots can reconnect at any time.

Network:
    Protocol      : TCP
    Default port  : 9999
    Message format: JSON + newline  e.g.  {"timestamp": ...}\n
    Rate          : ~30 packets/second per client

Threading model:
    Main thread   : camera capture + detection + display (latency-sensitive)
    Send thread   : one per connected client — isolated so a slow network
                    write to one robot never stalls detection or other clients
    Accept thread : background thread accepts new connections without
                    blocking the detection loop

    Latest state is stored in self._pending (protected by lock).
    Each send thread picks it up independently.
    If a client is slower than the camera, that client drops frames —
    other clients are unaffected.

Usage:
    python world_state_server_nano.py --marker-ids 1 7 42

    Optional arguments:
        --host          IP to bind (default 0.0.0.0 = all interfaces)
        --port          Port number (default 9999)
        --marker-ids    ArUco marker IDs to track (space-separated, required)
        --goal-x        Goal X position in cm (optional)
        --goal-y        Goal Y position in cm (optional)
        --camera-height Camera height above floor in cm (default 220.0)
        --no-display    Run headless, no OpenCV window

    Examples:
        # Two robots, no goal
        python world_state_server_nano.py --marker-ids 1 7

        # Three robots with goal
        python world_state_server_nano.py --marker-ids 1 7 42 --goal-x 110 --goal-y 0

        # Headless
        python world_state_server_nano.py --marker-ids 1 7 --no-display
"""

import argparse
import json
import socket
import threading
import time
from typing import Optional

import cv2

from camera import RealSenseCamera
from world_state_nano import WorldStateNano


# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULT_HOST = '0.0.0.0'
DEFAULT_PORT = 9999


# ── Per-client connection state ───────────────────────────────────────────────

class _ClientConnection:
    """
    Holds state for one connected robot client.

    Each client gets its own send thread and its own pending-state slot.
    This isolates slow clients from each other and from the detection loop.
    """

    def __init__(self, conn: socket.socket, addr: tuple):
        self.conn          = conn
        self.addr          = addr
        self.alive         = True
        self.frames_sent   = 0
        self.frames_dropped = 0

        # Latest pending state dict for this client — always the newest frame
        self._pending:      Optional[dict] = None
        self._pending_lock: threading.Lock = threading.Lock()

    def post(self, state_dict: dict):
        """
        Store latest state for this client's send thread to pick up.
        Drops the previous unsent frame if it hasn't been sent yet —
        robot always gets the latest, never a queue of stale data.
        """
        with self._pending_lock:
            if self._pending is not None:
                self.frames_dropped += 1
            self._pending = state_dict

    def take(self) -> Optional[dict]:
        """Take the pending state dict. Returns None if nothing is ready."""
        with self._pending_lock:
            state_dict    = self._pending
            self._pending = None
        return state_dict


# ── WorldStateServerNano ──────────────────────────────────────────────────────

class WorldStateServerNano:
    """
    TCP server that broadcasts world state JSON to all connected robot clients.

    Supports N simultaneous robot connections.
    Each robot runs its own WorldStateReceiver and connects independently.
    """

    def __init__(
        self,
        host:             str             = DEFAULT_HOST,
        port:             int             = DEFAULT_PORT,
        marker_ids:       list[int]       = None,
        goal_position:    Optional[tuple] = None,
        show_display:     bool            = True,
        camera_height_cm: float           = 220.0,
    ):
        self.host         = host
        self.port         = port
        self.show_display = show_display

        # ── Camera + world state ──────────────────────────────────────────────
        print("[Server] Initializing camera...")
        self.cam   = RealSenseCamera(resolution='1280x720', camera_height_cm=camera_height_cm)
        self.world = WorldStateNano(
            self.cam,
            marker_ids    = marker_ids or [],
            goal_position = goal_position,
        )

        # ── Connected clients — protected by lock ─────────────────────────────
        self._clients:      list[_ClientConnection] = []
        self._clients_lock: threading.Lock          = threading.Lock()

        # ── Server running flag ───────────────────────────────────────────────
        self._running = False

        # ── Stats ─────────────────────────────────────────────────────────────
        self._total_connections: int   = 0
        self._frames_captured:   int   = 0
        self._start_time:        float = 0.0

    # ── Main entry point ──────────────────────────────────────────────────────

    def run(self):
        """
        Start the server. Blocks until KeyboardInterrupt or 'q' in display.

        Flow:
            1. Open TCP server socket
            2. Start accept thread (waits for robot connections in background)
            3. Loop: capture frame -> detect -> display -> broadcast to all clients
        """
        self._running    = True
        self._start_time = time.time()

        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind((self.host, self.port))
        server_sock.listen(10)    # accept up to 10 queued connections
        server_sock.settimeout(1.0)

        print(f"\n[Server] Listening on {self.host}:{self.port}")
        print(f"[Server] Waiting for robots to connect...")
        print(f"[Server] Press Ctrl+C or 'q' in display window to stop\n")

        if self.show_display:
            cv2.namedWindow('World State Server Nano', cv2.WINDOW_NORMAL)

        # Accept thread — runs in background so detection loop is never blocked
        accept_thread = threading.Thread(
            target  = self._accept_loop,
            args    = (server_sock,),
            daemon  = True,
            name    = 'AcceptThread',
        )
        accept_thread.start()

        try:
            self._detection_loop()
        except KeyboardInterrupt:
            print("\n[Server] Shutting down...")
        finally:
            self._running = False

            # Close all client connections
            with self._clients_lock:
                for client in self._clients:
                    client.alive = False
                    try:
                        client.conn.close()
                    except OSError:
                        pass

            server_sock.close()

            if self.show_display:
                cv2.destroyAllWindows()

            self.cam.shutdown()
            self._print_stats()

    # ── Accept loop (background thread) ──────────────────────────────────────

    def _accept_loop(self, server_sock: socket.socket):
        """
        Wait for incoming robot connections and spin up a send thread for each.
        Runs in its own daemon thread so the detection loop is never blocked.
        """
        while self._running:
            try:
                conn, addr = server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            client = _ClientConnection(conn, addr)
            self._total_connections += 1

            with self._clients_lock:
                self._clients.append(client)

            print(f"[Server] Robot connected from {addr}  "
                  f"(total active: {self._client_count()})")

            # One send thread per client
            send_thread = threading.Thread(
                target  = self._send_loop,
                args    = (client,),
                daemon  = True,
                name    = f"SendThread-{addr}",
            )
            send_thread.start()

    # ── Detection loop (main thread) ──────────────────────────────────────────

    def _detection_loop(self):
        """
        Capture frames, run detectors, display, and broadcast to all clients.
        Runs on the main thread — never blocks on network I/O.
        """
        while self._running:
            frame_data = self.cam.get_frame()
            if frame_data is None:
                continue

            # Run all detectors
            state      = self.world.update(frame_data)
            state_dict = state.to_dict()
            self._frames_captured += 1

            # Broadcast to all connected clients
            self._broadcast(state_dict)

            # Display
            if self.show_display:
                vis = self.world.draw_world_state(
                    frame_data['color_image'], state
                )
                self._draw_connection_hud(vis, state)
                cv2.imshow('World State Server Nano', vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    # ── Broadcast ─────────────────────────────────────────────────────────────

    def _broadcast(self, state_dict: dict):
        """Post the latest state to every connected client's send thread."""
        with self._clients_lock:
            for client in self._clients:
                if client.alive:
                    client.post(state_dict)

    # ── Send loop (one per client, background thread) ─────────────────────────

    def _send_loop(self, client: _ClientConnection):
        """
        Pick up pending state dicts and send them to one robot client.
        Exits when the connection drops or server stops.
        Automatically removes the client from the active list on exit.
        """
        try:
            while self._running and client.alive:
                state_dict = client.take()

                if state_dict is None:
                    time.sleep(0.001)
                    continue

                try:
                    message = json.dumps(state_dict) + '\n'
                    client.conn.sendall(message.encode('utf-8'))
                    client.frames_sent += 1
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break

        finally:
            client.alive = False
            try:
                client.conn.close()
            except OSError:
                pass

            with self._clients_lock:
                self._clients[:] = [c for c in self._clients if c.alive]

            print(f"[Server] Robot disconnected from {client.addr}  "
                  f"sent={client.frames_sent}  dropped={client.frames_dropped}  "
                  f"(active: {self._client_count()})")

    # ── Display helpers ───────────────────────────────────────────────────────

    def _draw_connection_hud(self, vis, state):
        """Draw connection status bar at the bottom of the display frame."""
        h, w = vis.shape[:2]

        with self._clients_lock:
            n_clients = sum(1 for c in self._clients if c.alive)
            client_addrs = [str(c.addr[0]) for c in self._clients if c.alive]

        status = (
            f"CLIENTS: {n_clients}  "
            f"{', '.join(client_addrs) if client_addrs else 'none connected'}  "
            f"| frames: {self._frames_captured}"
        )

        cv2.rectangle(vis, (0, h - 28), (w, h), (40, 40, 40), -1)
        cv2.putText(
            vis, status,
            (10, h - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _client_count(self) -> int:
        with self._clients_lock:
            return sum(1 for c in self._clients if c.alive)

    def _print_stats(self):
        elapsed = time.time() - self._start_time
        print(f"\n[Server] Session stats:")
        print(f"  Runtime          : {elapsed:.1f}s")
        print(f"  Frames captured  : {self._frames_captured}")
        print(f"  Total connections: {self._total_connections}")
        if elapsed > 0 and self._frames_captured > 0:
            print(f"  Avg capture rate : {self._frames_captured / elapsed:.1f} fps")


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Multi-Robot Overhead World State Server',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python world_state_server_nano.py --marker-ids 1 7
  python world_state_server_nano.py --marker-ids 1 7 42 --goal-x 110 --goal-y 0
  python world_state_server_nano.py --marker-ids 1 --no-display
        """
    )
    p.add_argument('--host',        default=DEFAULT_HOST,
                   help='IP to bind (default 0.0.0.0)')
    p.add_argument('--port',        default=DEFAULT_PORT, type=int,
                   help=f'Port number (default {DEFAULT_PORT})')
    p.add_argument('--marker-ids',  nargs='+', type=int, required=True,
                   help='ArUco marker IDs to track (e.g. --marker-ids 1 7 42)')
    p.add_argument('--goal-x',        type=float, default=None,
                   help='Goal X position in cm (optional)')
    p.add_argument('--goal-y',        type=float, default=None,
                   help='Goal Y position in cm (optional)')
    p.add_argument('--camera-height', type=float, default=220.0,
                   help='Camera height above floor in cm (default 220.0)')
    p.add_argument('--no-display',    action='store_true',
                   help='Run headless, no OpenCV window')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    # Validate goal — require both or neither
    if (args.goal_x is None) != (args.goal_y is None):
        print("[Server] Error: --goal-x and --goal-y must be provided together.")
        raise SystemExit(1)

    goal = (args.goal_x, args.goal_y) if args.goal_x is not None else None

    print("=" * 60)
    print("World State Server Nano — Multi-Robot")
    print("=" * 60)
    print(f"  Host        : {args.host}")
    print(f"  Port        : {args.port}")
    print(f"  Marker IDs  : {args.marker_ids}")
    print(f"  Goal        : {f'({args.goal_x}, {args.goal_y}) cm' if goal else 'not set'}")
    print(f"  Cam height  : {args.camera_height} cm")
    print(f"  Display     : {'no' if args.no_display else 'yes'}")
    print("=" * 60)
    print()

    server = WorldStateServerNano(
        host             = args.host,
        port             = args.port,
        marker_ids       = args.marker_ids,
        goal_position    = goal,
        show_display     = not args.no_display,
        camera_height_cm = args.camera_height,
    )
    server.run()
