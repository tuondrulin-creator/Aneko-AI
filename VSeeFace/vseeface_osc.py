"""
VSeeFace OSC client — sends body bone animation + expression blendshapes
to VSeeFace via VMC Protocol.

Face tracking (OpenSeeFace) handles the head/face. This module drives:
  - Body bones: arms down, breathing, gentle sway (no T-pose!)
  - Blendshapes: blinking + emotion expressions from AI responses

Requires:  pip install python-osc
VSeeFace:  Settings → General → VMC receiver enabled, port 39540
"""

import math
import re
import time
import threading
import random

try:
    from pythonosc import udp_client as _udp
    _OSC_AVAILABLE = True
except ImportError:
    _OSC_AVAILABLE = False
    print("[VSeeFace] python-osc not installed — expression sync disabled. Run: pip install python-osc")

HOST = "127.0.0.1"
PORT = 39540  # VSeeFace default VMC receive port

# ── Emotion blendshapes ──────────────────────────────
EMOTION_MAP = {
    "happy":     {"Joy": 1.0},
    "sad":       {"Sorrow": 1.0},
    "angry":     {"Angry": 1.0},
    "surprised": {"Surprised": 1.0},
    "neutral":   {},
}
ALL_SHAPES = ["Joy", "Sorrow", "Angry", "Surprised", "Fun"]

EMOTION_RE = re.compile(r'\[(happy|sad|angry|surprised|neutral)\]', re.IGNORECASE)

_client = None


def _get_client():
    global _client
    if _client is None and _OSC_AVAILABLE:
        try:
            _client = _udp.SimpleUDPClient(HOST, PORT)
        except Exception as e:
            print(f"[VSeeFace] OSC client init failed: {e}")
    return _client


def extract_emotion(text: str) -> str | None:
    """Extract the first emotion tag from text, e.g. '[happy]' -> 'happy'."""
    m = EMOTION_RE.search(text)
    return m.group(1).lower() if m else None


# ── Quaternion helpers ────────────────────────────────

def _quat_axis(ax, ay, az, deg):
    """Quaternion (x,y,z,w) from axis-angle."""
    r = math.radians(deg) / 2.0
    s = math.sin(r)
    return (ax * s, ay * s, az * s, math.cos(r))


def _quat_mul(a, b):
    """Multiply two quaternions (x,y,z,w)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )

QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)

# ── Base pose: arms at sides ─────────────────────────
# Only body bones — head/neck are left to face tracking

_R_ARM_DOWN   = _quat_axis(0, 0, 1, -68)    # right upper arm down from T-pose
_L_ARM_DOWN   = _quat_axis(0, 0, 1, 68)     # left upper arm down
_R_ELBOW_BEND = _quat_axis(0, 1, 0, 20)     # slight elbow bend
_L_ELBOW_BEND = _quat_axis(0, -1, 0, 20)
_R_HAND_REST  = _quat_axis(0, 0, 1, -8)     # hands slightly relaxed
_L_HAND_REST  = _quat_axis(0, 0, 1, 8)

# Only these bones are sent via OSC — face tracking controls head/neck
BODY_BONES = {
    "Spine":         QUAT_IDENTITY,
    "Chest":         QUAT_IDENTITY,
    "UpperChest":    QUAT_IDENTITY,
    "LeftShoulder":  QUAT_IDENTITY,
    "RightShoulder": QUAT_IDENTITY,
    "LeftUpperArm":  _L_ARM_DOWN,
    "RightUpperArm": _R_ARM_DOWN,
    "LeftLowerArm":  _L_ELBOW_BEND,
    "RightLowerArm": _R_ELBOW_BEND,
    "LeftHand":      _L_HAND_REST,
    "RightHand":     _R_HAND_REST,
}


# ── Idle animation state ─────────────────────────────

_idle_thread = None
_idle_running = False
_current_emotion = {}
_emotion_lock = threading.Lock()
_emotion_expire = 0.0

IDLE_FPS = 10
BLINK_DURATION = 0.15
BREATH_PERIOD = 4.0
SWAY_PERIOD = 6.0


def _send_bone(c, name, quat):
    """Send a single bone rotation (position stays zero)."""
    c.send_message("/VMC/Ext/Bone/Pos", [
        name,
        0.0, 0.0, 0.0,
        float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    ])


def _idle_loop():
    """Idle animation loop — body bones + blendshapes. Head/neck left to face tracking."""
    global _idle_running

    c = _get_client()
    if c is None:
        print("[VSeeFace] Cannot start idle — OSC client unavailable")
        _idle_running = False
        return

    next_blink = time.time() + random.uniform(2.0, 5.0)
    blink_start = 0.0
    frame_dt = 1.0 / IDLE_FPS

    print(f"[VSeeFace] Idle animation started ({IDLE_FPS} FPS, body bones only)")

    while _idle_running:
        t = time.time()

        # ── Breathing: gentle X rotation on Spine + Chest ──
        breath = math.sin((t % BREATH_PERIOD) / BREATH_PERIOD * 2.0 * math.pi)
        breath_q = _quat_axis(1, 0, 0, breath * 1.2)
        chest_q  = _quat_axis(1, 0, 0, breath * 0.6)

        # ── Sway: gentle Z tilt on spine ──
        sway_phase = (t % SWAY_PERIOD) / SWAY_PERIOD * 2.0 * math.pi
        sway_q = _quat_axis(0, 0, 1, math.sin(sway_phase) * 0.8)

        # ── Arm micro-sway ──
        arm_sway = _quat_axis(0, 0, 1, math.sin(sway_phase + 0.5) * 0.6)

        # ── Build this frame's body pose ──
        pose = dict(BODY_BONES)
        pose["Spine"]    = _quat_mul(BODY_BONES["Spine"], _quat_mul(breath_q, sway_q))
        pose["Chest"]    = _quat_mul(BODY_BONES["Chest"], chest_q)
        pose["LeftUpperArm"]  = _quat_mul(BODY_BONES["LeftUpperArm"], arm_sway)
        pose["RightUpperArm"] = _quat_mul(BODY_BONES["RightUpperArm"], arm_sway)

        # ── Blinking ──
        blink_val = 0.0
        if t >= next_blink:
            if blink_start == 0.0:
                blink_start = t
            elapsed_blink = t - blink_start
            if elapsed_blink < BLINK_DURATION:
                half = BLINK_DURATION / 2.0
                blink_val = 1.0 - abs(elapsed_blink - half) / half
            else:
                blink_start = 0.0
                next_blink = t + random.uniform(2.0, 6.0)

        try:
            # ── Body bones (NOT head/neck — face tracking does those) ──
            for bone_name, q in pose.items():
                _send_bone(c, bone_name, q)

            # ── Blendshapes: blink + emotion ──
            c.send_message("/VMC/Ext/Blend/Val", ["Blink", float(blink_val)])

            with _emotion_lock:
                emo = dict(_current_emotion) if t < _emotion_expire else {}
            for shape in ALL_SHAPES:
                c.send_message("/VMC/Ext/Blend/Val", [shape, float(emo.get(shape, 0.0))])

            c.send_message("/VMC/Ext/Blend/Apply", [])

        except Exception as e:
            print(f"[VSeeFace] OSC frame error: {e}")

        # ── Frame timing ──
        sleep_time = frame_dt - (time.time() - t)
        if sleep_time > 0:
            time.sleep(sleep_time)

    print("[VSeeFace] Idle animation stopped")


def start_idle():
    """Start the idle animation loop in a background thread."""
    global _idle_thread, _idle_running
    if _idle_running:
        return
    if not _OSC_AVAILABLE:
        print("[VSeeFace] Cannot start idle — python-osc not installed")
        return
    _idle_running = True
    _idle_thread = threading.Thread(target=_idle_loop, daemon=True)
    _idle_thread.start()


def stop_idle():
    """Stop the idle animation loop."""
    global _idle_running, _idle_thread
    _idle_running = False
    if _idle_thread:
        _idle_thread.join(timeout=2.0)
        _idle_thread = None


def is_idle_running() -> bool:
    return _idle_running


# ── Emotion API (used by server.py) ──────────────────

def send_emotion(emotion: str):
    """Set emotion blendshapes. If idle is running, it picks them up automatically.
    Otherwise sends directly."""
    global _current_emotion, _emotion_expire

    target = EMOTION_MAP.get(emotion, {})

    with _emotion_lock:
        _current_emotion = target
        _emotion_expire = time.time() + 8.0

    # If idle is not running, send directly (legacy behavior)
    if not _idle_running:
        c = _get_client()
        if c is None:
            return
        try:
            for shape in ALL_SHAPES:
                c.send_message("/VMC/Ext/Blend/Val", [shape, float(target.get(shape, 0.0))])
            c.send_message("/VMC/Ext/Blend/Apply", [])
        except Exception as e:
            print(f"[VSeeFace] OSC send error: {e}")
            return

    print(f"[VSeeFace] Expression → {emotion}")
