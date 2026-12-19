"""Blocking previz: the 3D scene schema Film Auteur Studio's Blocking tab edits.

The Blocking tab and the studio both speak one scene format::

    {"env": {"interior": bool, "room": {"width", "back", "front", "height",
                                   "doorWidth", "doorHeight", "doorOffset",
                                   "color"},
             "backdrop": {"image": "360.jpg", "yaw": 0.0},
             "skyColor": "#rrggbb", "groundColor": "#rrggbb",
             "keyLightColor": "#rrggbb"},
     "objects": [{"name", "kind", "pos", "yaw", "pitch", "scale", "color",
                  "mesh": "hero_prop.glb",
                  "path": [{"time", "pos", "yaw", "pitch"}]}],
     "keyframes": [{"time", "pos", "yaw", "pitch", "fov"}]}

Times are normalised 0..1 over the shot, so a previz scene never carries a
duration of its own: the shot's own length decides the frame count. The studio
renders the depth pass from this scene for the Fun ControlNet's control video,
and frame 0 as the storyboard's blocking reference picture.

The rasterizer and the heuristic scene builder are a trimmed port of the
MiniMax H3 Previz node: same camera maths, primitives and lighting, without the
track overlays, canny/normal passes, guides or the LLM parser. It runs on numpy
alone so the studio does not need the previz node in the graph.
"""

import hashlib
import json
import math
import os
import re
import struct

import numpy as np

#: The film-aspect preview width every shot's previz renders at. The studio
#: resizes the depth pass to the shot's H3 size before the control VAE sees it.
PREVIZ_WIDTH = 1280
PREVIZ_FPS = 24.0
KINDS = ("character", "quadruped", "box", "cylinder", "tree", "dodeca",
         "cone", "mesh")
# One scene stops at this many objects. A large place set plus its cast fits
# well inside it, and the editor uses the same number (MAX_BLOCKING_OBJECTS in
# js/film_auteur_blocking.js), so what you edit is what renders.
MAX_SCENE_OBJECTS = 128

# The room shell every interior shot stands in: walls and a doorway, as boxes
# both renderers draw from the scene's ``env["room"]``. There is no ceiling
# and no fourth wall, so an overhead angle still sees the floor. A
# room is environment, never an object: it cannot fill the object limit, be
# picked in the editor or be hidden by a close lens. The numbers are the
# room's footprint, not a camera's: ``width`` spans X around 0, ``back`` and
# ``front`` are the Z planes, and ``height`` is the wall's top edge. The front
# stays open, because the lens looks in through it, so a wide shot is never
# walled off. The editor keeps the same table (DEFAULT_ROOM in
# js/film_auteur_blocking.js), so the stage and the depth pass agree.
DEFAULT_ROOM = {
    "width": 16.0, "back": -6.5, "front": 9.0, "height": 3.4,
    "doorWidth": 1.1, "doorHeight": 2.1, "doorOffset": 1.9,
    "color": "#38424f",
}
ROOM_LIMITS = {
    "width": (2.0, 40.0), "back": (-30.0, -1.0), "front": (1.0, 40.0),
    "height": (2.0, 12.0),
}
# A place's own words pick its room. The first match wins, so a specific place
# ("warehouse") beats a generic one ("room"), and the shot's heading, its
# location names and the place's plate all count as place words.
# A 360 capture may stand behind a locked-off shot: a flat picture on a
# sphere at the camera's first mark. The picture cannot follow a moving lens
# without swinging against the set, so the keys may travel this far and turn
# this much and no further. Both the depth pass's colour frame and the
# Blocking tab use these numbers (BACKDROP_MAX_TRAVEL and
# BACKDROP_MAX_TURN_DEG in js/film_auteur_blocking.js).
BACKDROP_MAX_TRAVEL_M = 0.5
BACKDROP_MAX_TURN_DEG = 5.0
BACKDROP_IMAGE_MAX = (2048, 1024)
ROOM_PRESETS = (
    (r"\b(warehouse|hangar|factory|mill|depot|gym|arena|church|cathedral"
     r"|chapel|station|terminal|theatre|theater|loft|barn|garage|gallery"
     r"|museum|ballroom|dance\s+hall)\b",
     (24.0, -10.0, 13.0, 7.5, "#4b4a45")),
    (r"\b(corridor|hallway|passage|tunnel|stairwell|staircase|alley|lift"
     r"|elevator|vestibule)\b",
     (4.4, -9.0, 10.0, 2.8, "#59606a")),
    (r"\b(kitchen|bathroom|bedroom|office|study|cell|closet|cabin|tent|diner"
     r"|shop|store|laundromat|classroom|lab|apartment|flat)\b",
     (8.0, -4.5, 7.0, 2.8, "#6b6257")),
)

# The studio's camera module owns the wording the shot list plans with, so the
# blocking builder reads the same size and angle from the camera phrase instead
# of keeping a second vocabulary here. The fallbacks keep this file usable when
# it is loaded on its own by tests or a standalone script.
try:
    from .film_auteur_camera import camera_angle as _camera_angle
    from .film_auteur_camera import camera_size as _camera_size
except ImportError:
    try:
        from film_auteur_camera import camera_angle as _camera_angle
        from film_auteur_camera import camera_size as _camera_size
    except ImportError:                 # pragma: no cover - package always has it
        _camera_angle = None
        _camera_size = None

#: The distance and lens that frame each rung of the shot-size ladder. The
#: subject stays the composition's centre; only the camera's distance and FOV
#: change, so the same blocking reads correctly from an extreme wide to an
#: extreme close-up.
_CAMERA_FRAMES = {
    "extreme wide": (14.0, 55.0),
    # Wide, medium, close and extreme close keep the original previz node's
    # distances and lenses; the extra rungs interpolate around them.
    "wide": (8.5, 52.0),
    "full": (6.4, 50.0),
    "medium wide": (5.0, 47.0),
    "medium": (4.0, 45.0),
    "medium close": (3.1, 42.0),
    "close": (2.5, 38.0),
    "extreme close": (1.6, 35.0),
}
_CAMERA_SIZE_FALLBACK = (
    ("extreme wide", r"extreme[\s-]+wide|\bE\.?W\.?S\.?\b|aerial\s+(?:shot|view)"),
    ("extreme close", r"extreme[\s-]+close(?:[\s-]*up)?|\bE\.?C\.?U\.?\b|macro\s+shot"),
    ("medium close", r"medium[\s-]+close(?:[\s-]*up)?|\bM\.?C\.?U\.?\b"),
    ("medium wide", r"medium[\s-]+wide(?:[\s-]+shot)?"),
    ("close", r"close(?:[\s-]*up)?|\bC\.?U\.?\b|tight\s+(?:shot|framing|on)\b"),
    ("full", r"full[\s-]+(?:body\s+)?shot|cowboy\s+shot"),
    ("wide", r"(?:wide|long|establishing)[\s-]+(?:angle\s+)?shot|\bwide\b"),
    ("medium", r"medium[\s-]+(?:shot|two[\s-]?shot)|\bmid[\s-]+shot\b|\bmedium\b"),
)
_FRAME_SIDE = re.compile(
    r"\b(?:frame|screen)[\s-]*(left|right)\b"
    r"|\b(left|right)[\s-]+(?:side\s+of\s+the\s+)?frame\b",
    re.IGNORECASE,
)


def _named_shot_camera_size(text):
    """The shot size a camera phrase names, or ``""`` when it names none.

    A named size is the shot list's framing, not a suggestion: a close-up
    crops the set by design. The fallback medium is the only framing that
    carries no shot-list word, so it is the only one the set-fit guard may
    widen.
    """
    low = str(text or "").lower()
    if _camera_size is not None:
        try:
            size, match = _camera_size(text)
            if match is not None:
                return size
        except Exception:
            pass
    if re.search(r"\bmacro\b", low):
        return "extreme close"
    if re.search(r"\bportrait\b", low):
        return "close"
    if re.search(r"\bwaist[\s-]+up\b", low):
        return "medium"
    if re.search(r"\bfull[\s-]+length\b", low):
        return "full"
    if re.search(r"\bvast\b", low):
        return "wide"
    for name, pattern in _CAMERA_SIZE_FALLBACK:
        if re.search(pattern, low):
            return name
    return ""


def _shot_camera_size(text):
    """Canonical shot size for a camera phrase, medium when it names none."""
    return _named_shot_camera_size(text) or "medium"


def _shot_camera_angle(text):
    """Canonical camera angle for a camera phrase, eye-level when it names none."""
    low = str(text or "").lower()
    if _camera_angle is not None:
        try:
            angle, match = _camera_angle(text)
            # A no-match eye-level still falls through, so wording the shared
            # table does not know (an over-Bob's-shoulder position) is read
            # here instead of silently becoming a neutral shot.
            if angle != "eye-level" or match is not None:
                return angle
        except Exception:
            pass
    if re.search(r"low[\s-]+angle|worm'?s[\s-]*eye|from\s+below|looking\s+up", low):
        return "low angle"
    if re.search(r"high[\s-]+angle|overhead|top[\s-]+down|from\s+above|looking\s+down", low):
        return "high angle"
    if re.search(
        r"over[\s-]+the[\s-]+shoulder|over\s+\w+(?:['\u2019]s)?\s+shoulder"
        r"|\bO\.?T\.?S\.?\b", low,
    ):
        return "over-the-shoulder"
    if re.search(r"dutch[\s-]+(?:angle|tilt)|canted", low):
        return "dutch angle"
    return "eye-level"


def _frame_side(text):
    """-1 for frame-left, 1 for frame-right, 0 when the text does not place one."""
    match = _FRAME_SIDE.search(str(text or ""))
    if not match:
        return 0
    side = (match.group(1) or match.group(2) or "").lower()
    return -1 if side == "left" else 1


# ---------------------------------------------------------------------------
# Scene schema.
# ---------------------------------------------------------------------------
def _clamp(value, low, high):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return low
    return max(low, min(high, number))


def _vec3(value, default):
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return [round(_clamp(value[index], -40.0, 40.0), 4) for index in range(3)]
    return list(default)


def _hex_color(value, default="#4ea8de"):
    text = str(value or "").strip()
    return text if re.match(r"^#[0-9a-fA-F]{6}$", text) else default


def _default_scale(kind):
    if kind == "mesh":
        # A hero mesh is fitted into this box and then scaled to the real size
        # the shot needs, so the default is a person-sized prop.
        return [1.5, 1.5, 1.5]
    if kind == "character":
        return [0.65, 1.75, 0.45]
    if kind == "quadruped":
        return [0.55, 0.85, 1.25]
    if kind == "tree":
        return [1.6, 3.6, 1.6]
    if kind == "cylinder":
        return [0.45, 3.4, 0.45]
    if kind == "dodeca":
        return [1.2, 0.9, 1.2]
    if kind == "cone":
        return [0.8, 0.4, 1.0]
    return [1.0, 1.0, 1.0]


def _normalize_path(value, base_pos, base_yaw, base_pitch, base_pose=""):
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    path = []
    pose = _pose_name(base_pose)
    for waypoint in value:
        if not isinstance(waypoint, dict) or "pos" not in waypoint:
            continue
        pose = _pose_name(waypoint.get("pose")) or pose
        entry = {
            "time": round(_clamp(waypoint.get("time", 0.0), 0.0, 1.0), 4),
            "pos": _vec3(waypoint.get("pos"), base_pos),
            "yaw": round(_clamp(waypoint.get("yaw", base_yaw), -math.pi * 2, math.pi * 2), 4),
            "pitch": round(_clamp(waypoint.get("pitch", base_pitch), -1.45, 1.45), 4),
        }
        # Keep the pose only when the scene carries one: an older setup that
        # predates pose tags normalises exactly as it did before, so its
        # stored fingerprints still match and it is not seen as hand-edited.
        if pose:
            entry["pose"] = pose
        path.append(entry)
    if len(path) < 2:
        return None
    path.sort(key=lambda item: item["time"])
    path[0]["time"] = 0.0
    path[-1]["time"] = 1.0
    return path


def normalize_scene(scene):
    """One Blocking scene, clamped to the schema the renderer understands."""
    scene = scene if isinstance(scene, dict) else {}
    env_in = scene.get("env") if isinstance(scene.get("env"), dict) else {}
    env = {
        "interior": bool(env_in.get("interior", False)),
        "skyColor": _hex_color(env_in.get("skyColor"), "#161b26"),
        "groundColor": _hex_color(env_in.get("groundColor"), "#1f2937"),
        "keyLightColor": _hex_color(env_in.get("keyLightColor"), "#ffffff"),
    }
    if env["interior"]:
        # Every interior shot stands in a room. A scene saved before rooms
        # existed gets the default one, so an actor never floats in a skybox.
        env["room"] = _room_env(env_in.get("room"))
    backdrop = _backdrop_env(env_in.get("backdrop"))
    if backdrop:
        env["backdrop"] = backdrop
    objects = []
    for index, item in enumerate(scene.get("objects") or []):
        if len(objects) >= MAX_SCENE_OBJECTS:
            # The cast and the shot's own props come first, so a runaway
            # scene loses only its tail, never a named piece.
            break
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "box").strip().lower()
        if kind not in KINDS:
            kind = "box"
        default_scale = _default_scale(kind)
        pos = _vec3(item.get("pos"), [0.0, 0.0, 0.0])
        pos[1] = max(0.0, pos[1])
        yaw = round(_clamp(item.get("yaw", 0.0), -math.pi * 2, math.pi * 2), 4)
        pitch = round(_clamp(item.get("pitch", 0.0), -1.45, 1.45), 4)
        scale = [
            round(_clamp(axis, 0.15, 40.0), 4)
            for axis in _vec3(item.get("scale"), default_scale)
        ]
        entry = {
            "name": str(item.get("name") or "Object_%d" % (index + 1))[:40],
            "kind": kind,
            "pos": pos,
            "yaw": yaw,
            "pitch": pitch,
            "scale": scale,
            "color": _hex_color(
                item.get("color"),
                "#38bdf8" if kind in ("character", "quadruped") else "#f4a261",
            ),
        }
        # The label is what the object is (Vehicle, Table, Cup). It survives
        # normalisation so both renderers can draw the real silhouette instead
        # of one box for every prop; an older scene without one derives it from
        # the generated name ("Vehicle_2" -> "Vehicle").
        label = str(item.get("label") or "").strip()[:40]
        if not label:
            derived = re.sub(r"_\d+$", "", entry["name"])
            label = derived if derived != entry["name"] else ""
        if label:
            entry["label"] = label
        # A hand-made hero prop, by the path of its .glb file. Only a "mesh"
        # object reads it; a file that cannot be read draws the plain box, so
        # the editor and the depth pass never disagree on a silhouette.
        mesh_path = str(item.get("mesh") or "").strip()[:512]
        if mesh_path:
            entry["mesh"] = mesh_path
        # The project prop this object stands for, when the shot names one.
        # Both renderers ignore it; the Blocking tab reads it back to show the
        # prop's picked stand-in and to change it from the object itself.
        prop_name = " ".join(str(item.get("prop") or "").split())[:60]
        if prop_name:
            entry["prop"] = prop_name
        if item.get("hidden"):
            # A set piece the shot does not name and that stands between the
            # lens and the subject stays out of this shot's frame.
            entry["hidden"] = True
        pose = _pose_name(item.get("pose"))
        if pose:
            entry["pose"] = pose
        path = _normalize_path(item.get("path"), pos, yaw, pitch, pose)
        if path:
            entry["pos"] = list(path[0]["pos"])
            entry["yaw"] = path[0]["yaw"]
            entry["pitch"] = path[0]["pitch"]
            if path[0].get("pose"):
                entry["pose"] = path[0]["pose"]
            entry["path"] = path
        # A place's whole set survives up to one high shared limit, so a busy
        # room does not lose part of itself in the editor and the render.
        objects.append(entry)
    # A shot that names no cast and no props is a camera-only setup. Do not
    # invent a stand-in here: the builder already stages only what the shot
    # calls for, and the editor draws an empty set around the camera.

    keyframes = []
    for item in scene.get("keyframes") or []:
        if not isinstance(item, dict):
            continue
        keyframes.append({
            "time": round(_clamp(item.get("time", 0.0), 0.0, 1.0), 4),
            "pos": _vec3(item.get("pos"), [0.0, 1.6, 5.5]),
            "yaw": round(_clamp(item.get("yaw", 0.0), -math.pi * 4, math.pi * 4), 4),
            "pitch": round(_clamp(item.get("pitch", -0.08), -1.45, 1.45), 4),
            "fov": round(_clamp(item.get("fov", 45.0), 18.0, 90.0), 1),
        })
    keyframes.sort(key=lambda item: item["time"])
    keyframes = keyframes[:8]
    if not keyframes:
        keyframes = [
            {"time": 0.0, "pos": [0.0, 1.6, 5.5], "yaw": 0.0, "pitch": -0.1, "fov": 45.0},
            {"time": 1.0, "pos": [0.0, 1.6, 4.0], "yaw": 0.0, "pitch": -0.1, "fov": 45.0},
        ]
    keyframes[0]["time"] = 0.0
    keyframes[-1]["time"] = 1.0
    if len(keyframes) == 1:
        copy = dict(keyframes[0])
        copy["time"] = 1.0
        keyframes.append(copy)
    return {"env": env, "objects": objects, "keyframes": keyframes}


def scene_signature(scene):
    """A stable key for one blocking scene, used in the render digests."""
    try:
        text = json.dumps(normalize_scene(scene), sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        text = ""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def scene_fingerprints(scene):
    """Stable keys for a generated scene, its content and its camera.

    The Blocking tab stores these beside the scene (never inside it:
    ``normalize_scene`` drops unknown fields). Comparing the current scene to
    them is how a one-time rebuild tells an untouched generated setup from
    one the director edited, without ever having to guess from the text.

    ``generated_content`` covers the environment and objects, so a camera-only
    edit can keep its keys while taking a newly generated staging.
    """
    scene = normalize_scene(scene)
    # The room shell is set dressing the place decides, not a stand-in the
    # director moves. A room that changes with its place must not look like a
    # prop edit, and a baseline stored before rooms existed must still match.
    if isinstance(scene.get("env"), dict):
        scene["env"].pop("room", None)

    def canonical(value):
        # The editor's JSON has 0 where Python normalisation has -0.0; the
        # two describe the same pose, so the fingerprint must not see an edit.
        if isinstance(value, float):
            return 0.0 if value == 0.0 else value
        if isinstance(value, list):
            return [canonical(item) for item in value]
        if isinstance(value, dict):
            return {key: canonical(item) for key, item in value.items()}
        return value

    def digest(value):
        text = json.dumps(
            canonical(value), sort_keys=True, separators=(",", ":"),
        )
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]

    return {
        "generated": digest(scene),
        "generated_content": digest({
            "env": scene["env"],
            "objects": scene["objects"],
        }),
        "generated_camera": digest(scene["keyframes"]),
    }


# ---------------------------------------------------------------------------
# Heuristic scene from a shot's own text (the attached UI's parser offline).
# ---------------------------------------------------------------------------
_CHARACTER_LEXICON = (
    (r"\b(woman|women|girl|girls|actress|actresses|lady|ladies|bride|brides"
     r"|dancer|dancers|queen|queens|mother|mothers|sister|sisters|waitress|waitresses"
     r"|grandmother|grandma|daughter|daughters|wife|wives)\b",
     "Woman", "#ec4899", 1.68, False),
    (r"\b(man|men|boy|boys|detective|detectives|soldier|soldiers|knight|knights"
     r"|astronaut|astronauts|hiker|hikers|worker|workers|person|people|persons"
     r"|runner|runners|father|fathers|brother|brothers|guy|guys|king|kings"
     r"|prince|princes|grandfather|grandpa|son|sons|husband|husbands)\b",
     "Character", "#38bdf8", 1.78, False),
    (r"\b(child|children|kid|kids)\b", "Child", "#fbbf24", 1.25, False),
    (r"\b(robot|robots|android|androids|mech|mechs|cyborg|cyborgs)\b",
     "Robot", "#a855f7", 1.95, False),
    (r"\b(dog|dogs|wolf|wolves|cat|cats|lamb|lambs|fox|foxes)\b",
     "Creature", "#f59e0b", 0.85, True),
    (r"\b(horse|horses)\b", "Horse", "#b45309", 1.6, True),
    (r"\b(creature|creatures|monster|monsters)\b", "Creature", "#f59e0b", 1.7, True),
    (r"\b(giant|giants|ogre|ogres|troll|trolls)\b", "Giant", "#94a3b8", 2.4, False),
)

_PROP_LEXICON = (
    (r"\b(cars?|vehicles?|trucks?|taxis?|sedans?|suvs?|vans?)\b",
     "Vehicle", "box", [1.9, 1.5, 4.4], "#ef4444"),
    (r"\b(bicycles?|bikes?|motorcycles?)\b", "Bike", "box", [0.6, 1.05, 1.8], "#f97316"),
    (r"\b(tables?|desks?)\b", "Table", "box", [1.6, 0.75, 0.9], "#b45309"),
    (r"\b(counters?)\b", "Counter", "box", [2.4, 0.95, 0.7], "#b45309"),
    (r"\b(bench|benches)\b", "Bench", "box", [1.7, 0.45, 0.55], "#b45309"),
    (r"\b(altars?)\b", "Altar", "box", [1.8, 0.95, 0.8], "#b45309"),
    (r"\b(chairs?)\b", "Chair", "box", [0.55, 0.9, 0.55], "#d97706"),
    (r"\b(stools?)\b", "Stool", "box", [0.45, 0.65, 0.45], "#d97706"),
    (r"\b(sofas?|couches?|couch)\b", "Sofa", "box", [2.0, 0.85, 0.9], "#d97706"),
    (r"\b(thrones?)\b", "Throne", "box", [1.0, 1.3, 0.8], "#d97706"),
    (r"\b(beds?)\b", "Bed", "box", [1.5, 0.6, 2.0], "#a78bfa"),
    (r"\b(trees?|pines?|oaks?|palms?|willows?|bush|bushes)\b", "Tree", "tree", [1.6, 3.6, 1.6], "#22c55e"),
    (r"\b(fungus|fungi|funguses|mushrooms?|toadstools?|lichen)\b",
     "Fungus", "dodeca", [1.3, 1.0, 1.3], "#f59e0b"),
    (r"\b(streetlamps?|lamps?|lanterns?|pillars?|columns?|lighthouses?|towers?)\b",
     "Pillar_Lamp", "cylinder", [0.45, 3.8, 0.45], "#fde047"),
    (r"\b(bottles?|vases?|perfumes?)\b", "Vessel", "cylinder", [0.3, 0.5, 0.3], "#06b6d4"),
    (r"\b(cups?|mugs?|glasses?)\b", "Cup", "cylinder", [0.12, 0.14, 0.12], "#06b6d4"),
    (r"\b(building|buildings|house|houses|cafe|cafes|shop|shops|cabin|cabins"
     r"|warehouse|warehouses)\b", "Structure", "box", [5.0, 4.0, 2.5], "#64748b"),
    (r"\b(walls?)\b", "Wall", "box", [4.5, 2.8, 0.4], "#64748b"),
    (r"\b(rocks?|boulders?|stones?|pedestals?|plinths?)\b",
     "Stone", "dodeca", [1.2, 0.9, 1.2], "#94a3b8"),
    (r"\b(airplanes?|planes?|drones?|birds?|umbrellas?)\b",
     "AerialProp", "cone", [0.8, 0.4, 1.0], "#f8fafc"),
    (r"\b(crates?|box|boxes|chests?)\b", "Crate", "box", [0.8, 0.8, 0.8], "#a16207"),
    (r"\b(bookshelf|bookshelves|bookcases?|shelves?|shelf)\b",
     "Shelf", "box", [1.2, 1.8, 0.35], "#92400e"),
    (r"\b(televisions?|tvs?|monitors?|screens?)\b",
     "Screen", "box", [1.2, 0.75, 0.1], "#334155"),
    (r"\b(laptops?|computers?|keyboards?)\b",
     "Laptop", "box", [0.35, 0.22, 0.25], "#475569"),
    (r"\b(books?|notebooks?|journals?)\b",
     "Book", "box", [0.22, 0.05, 0.30], "#b91c1c"),
    (r"\b(plates?|dishes?)\b", "Plate", "cylinder", [0.28, 0.03, 0.28], "#e2e8f0"),
    (r"\b(trash[\s-]?cans?|bins?|garbage[\s-]?cans?)\b",
     "Bin", "cylinder", [0.5, 0.9, 0.5], "#64748b"),
    (r"\b(suitcases?|bags?|backpacks?|luggage)\b",
     "Bag", "box", [0.45, 0.65, 0.3], "#7c3aed"),
)

def prop_stand_in_labels():
    """Every prop stand-in the Assets tab can pick, in lexicon order.

    The editor offers this list and the builder reads a chosen label back, so
    both sides name the same shapes.
    """
    labels = []
    for _pattern, label, _kind, _scale, _color in _PROP_LEXICON:
        if label not in labels:
            labels.append(label)
    return labels


def prop_stand_in_shape(label):
    """The shape one chosen stand-in label draws, or None for an unknown label."""
    label = str(label or "").strip()
    if not label:
        return None
    for _pattern, name, kind, scale, color in _PROP_LEXICON:
        if name == label:
            return {
                "label": name, "kind": kind, "scale": list(scale),
                "color": color,
            }
    return None


#: Stand-ins a hand carries or uses on action. They stay in the shot that
#: names them instead of spreading through the place's shared set, and a
#: model-invented prop name stays with its own shot too.
_PLACE_SET_PORTABLE = frozenset((
    "AerialProp", "Bag", "Bike", "Book", "Cup", "Laptop", "Plate", "Vessel",
))


def place_set_prop_label(label):
    """Whether one prop label can join its place's shared set dressing."""
    name = str(label or "").strip()
    if not name or name in _PLACE_SET_PORTABLE:
        return False
    return any(name == item[1] for item in _PROP_LEXICON)


#: How many of a noun a phrase asks for. A plural with no number is two, and
#: the cap keeps a crowd line from filling the stage with stand-ins.
_NUMBER_WORDS = {
    "one": 1, "a": 1, "an": 1, "single": 1, "another": 2, "two": 2,
    "pair": 2, "couple": 2, "both": 2, "three": 3, "several": 2,
    "few": 2, "some": 2, "many": 3, "four": 3, "five": 3,
}
_NUMBER_STOP_WORDS = {
    "and", "with", "beside", "near", "by", "from", "toward", "towards",
    "to", "into", "under", "over", "behind", "front", "of",
}
_PLURAL_NOUNS = {"men", "women", "people", "persons", "children"}
_PROP_BACKGROUND = {"Structure", "Wall"}
_PROP_SURFACE = {"Table", "Counter", "Bench", "Altar", "Desk"}
#: Props that stand on a surface. A television is not one: it stands on the
#: floor, and putting it on a table stacks it on the table's own mark.
_PROP_TABLETOP = {"Vessel", "Cup", "Laptop", "Book", "Plate"}


def _character_pronouns(label):
    """The third-person pronouns a stand-in's noun can be referred to by."""
    label = str(label or "")
    if label == "Woman":
        return {"feminine"}
    if label == "Character":
        return {"masculine"}
    if label == "Child":
        return {"feminine", "masculine"}
    if label in ("Robot", "Creature", "Horse"):
        return {"neuter"}
    if label == "Giant":
        return {"feminine", "masculine", "neuter"}
    return {"feminine", "masculine", "neuter"}


def _plural_noun(token):
    token = str(token or "").lower()
    if token in _PLURAL_NOUNS:
        return True
    # "actress"/"glass" end in s but are singular; their plurals end in "es".
    # So do "fungus" and "cactus": the s is the Latin ending, not a plural.
    if token.endswith("ss") or token.endswith("us"):
        return False
    return token.endswith("s")


_CAMERA_NUMBER_RE = re.compile(
    r"\b(?:one|two|three|four)[\s-](?:shot|up)\b", re.IGNORECASE,
)


def _noun_count(text, match):
    """How many of the matched noun this mention asks for (1..3)."""
    before = str(text or "")[max(0, match.start() - 40):match.start()].lower()
    # "A medium two-shot of JACK" names one camera setup, not two Jacks.
    before = _CAMERA_NUMBER_RE.sub(" ", before)
    words = re.findall(r"[a-z]+", before)
    count = 0
    for word in reversed(words):
        if word in _NUMBER_WORDS:
            count = _NUMBER_WORDS[word]
            break
        if word in _NUMBER_STOP_WORDS:
            break
    if not count:
        count = 2 if _plural_noun(match.group(0)) else (2 if "another" in words else 1)
    return max(1, min(3, count))


def _mention_total(text, matches):
    """The total count across every mention of one noun category (1..3)."""
    total = 0
    last_end = None
    for match in matches:
        count = _noun_count(text, match)
        if last_end is None:
            total = count
        else:
            gap = str(text or "")[last_end:match.start()].lower()
            # "a car and a truck" is two props even though neither noun is
            # plural; a later "the car" is the same car and must not add one.
            joined = (
                len(gap) <= 24
                and not re.search(r"[.!?]", gap)
                and re.search(r"\b(and|plus|with)\b|,", gap)
            )
            if count == 1 and joined:
                total += 1
            else:
                total = max(total, count)
        last_end = match.end()
    return max(1, min(3, total))


def _character_groups(text, cast=None):
    """Characters in the order the shot mentions them, with their counts.

    ``cast`` is the shot's resolved <Subject N> cast, as entries with a
    ``name`` and a ``kind``. A character entry is staged as an actor wherever
    the shot names it, even when the verb after the name is not one the lexicon
    knows ("JACK trips"). Any other entry is not an actor: a location the shot
    cites must never become a person.
    """
    text = _strip_continuity_notes(text)
    low = text.lower()
    cast = [entry for entry in (cast or []) if isinstance(entry, dict)]
    non_actors = {
        str(entry.get("name") or "").casefold()
        for entry in cast
        if str(entry.get("kind") or "") != "character"
    }
    found = []
    # A proper name the shot writes for its lead ("MIRA lifts the cup") stages
    # one stand-in even though the lexicon only knows the noun. Every mention
    # keeps its position so a later "MIRA turns" is still her clause.
    body_start = _scene_heading_span(text)
    for name in _named_character_names(text):
        if name.casefold() in non_actors:
            continue
        name_pattern = re.compile(
            r"\b%s\b" % re.escape(name), re.IGNORECASE,
        )
        matches = list(name_pattern.finditer(text, body_start))
        if not matches:
            continue
        for match in matches:
            found.append({
                "start": match.start(), "end": match.end(), "label": name,
                "color": "#4ea8de", "height": 1.74, "quadruped": False,
                "pattern": r"\b%s\b" % re.escape(name),
                "pronouns": {"feminine", "masculine", "neuter"},
                "match": match,
            })
    for pattern, label, color, height, quadruped in _CHARACTER_LEXICON:
        for match in re.finditer(pattern, low):
            if _mention_is_negated(low, match):
                continue
            found.append({
                "start": match.start(), "end": match.end(), "label": label,
                "color": color, "height": height, "quadruped": quadruped,
                "pattern": pattern, "pronouns": _character_pronouns(label),
                "match": match,
            })
    # A resolved character keeps its identity even when the shot puts a verb
    # the lexicon does not know after it. The merge below folds these mentions
    # into a group the proper-name reader already found.
    for entry in cast:
        if str(entry.get("kind") or "") != "character":
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        cast_pattern = re.compile(r"\b%s\b" % re.escape(name), re.IGNORECASE)
        for match in cast_pattern.finditer(text, body_start):
            found.append({
                "start": match.start(), "end": match.end(), "label": name,
                "color": "#4ea8de", "height": 1.74, "quadruped": False,
                "pattern": cast_pattern.pattern,
                "pronouns": {"feminine", "masculine", "neuter"},
                "match": match,
            })
    found.sort(key=lambda item: (item["start"], -(item["end"] - item["start"])))
    groups = []
    last_end = -1
    for item in found:
        if item["start"] < last_end:
            continue
        # Labels are compared folded: the builder reads the lower-cased text,
        # so a proper name's label ("MIRA") and its entry pattern must meet.
        existing = next(
            (group for group in groups
             if str(group["label"]).lower() == str(item["label"]).lower()),
            None,
        )
        if existing is None:
            group = dict(item)
            group["matches"] = [item["match"]]
            group["patterns"] = [item["pattern"]]
            groups.append(group)
        else:
            existing["matches"].append(item["match"])
            if item["pattern"] not in existing["patterns"]:
                existing["patterns"].append(item["pattern"])
        last_end = item["end"]
    for group in groups:
        matches = sorted(group.pop("matches"), key=lambda m: m.start())
        group["count"] = _mention_total(text, matches)
        # The mention positions let the action reader give each actor the
        # clause that is actually about them, instead of every actor playing
        # the first sentence's verb.
        group["positions"] = [match.start() for match in matches]
        group.pop("match", None)
    return groups


def _prop_match(phrase):
    """The first prop a phrase names, in reading order, or None."""
    low = str(phrase or "").lower()
    best = None
    for pattern, label, kind, scale, color in _PROP_LEXICON:
        match = re.search(pattern, low)
        if match is None:
            continue
        if best is None or match.start() < best["start"]:
            best = {
                "start": match.start(), "label": label, "kind": kind,
                "scale": list(scale), "color": color,
            }
    return best


def _prop_groups(text, cast=None):
    """Props in the order the shot mentions them, with their counts.

    A mass phrase such as "a carpet of mushrooms" stages a low ground patch
    instead of two isolated blobs; the count and cluster flag travel with the
    group. A stand-in picked in the Assets tab wins over both the name and the
    description. Otherwise a project prop whose written description says what
    it is wins over the noun in its name: an "Amber Fungus Shelf" described as
    a cluster of fungi stages as that growth, not as household furniture. The
    name's own guess gives way only where the name stands in the shot, and a
    name the shot says is absent stages nothing at all.
    """
    groups = []
    for pattern, label, kind, scale, color in _PROP_LEXICON:
        matches = [
            match for match in re.finditer(pattern, text)
            if not _mention_is_negated(text, match)
            and not _mention_is_collective(text, match)
        ]
        if not matches:
            continue
        cluster = any(_cluster_phrase_before(text, match.start()) for match in matches[:1])
        count = _mention_total(text, matches)
        if cluster:
            count = max(count, 7)
        groups.append({
            "start": matches[0].start(), "label": label, "kind": kind,
            "scale": list(scale), "color": color,
            "count": count, "cluster": cluster,
        })
    groups.sort(key=lambda item: item["start"])
    for entry in cast or []:
        if not isinstance(entry, dict) or str(entry.get("kind") or "") != "prop":
            continue
        name = " ".join(str(entry.get("name") or "").split())
        description = " ".join(str(entry.get("description") or "").split())
        if not name:
            continue
        mentions = list(re.finditer(
            r"(?<!\w)%s(?!\w)" % re.escape(name.lower()), text,
        ))
        if not mentions:
            continue
        absent = [
            mention for mention in mentions
            if _mention_is_negated(text, mention)
        ]
        if absent:
            # A shot that says the prop is absent names it to leave it out:
            # "no Amber Fungus Shelf" stages nothing, and the furniture word
            # inside the name goes with the name it belongs to.
            groups = [
                group for group in groups
                if not any(
                    mention.start() <= group["start"] < mention.end()
                    for mention in absent
                )
            ]
        present = [mention for mention in mentions if mention not in absent]
        if not present:
            continue
        mention = present[0]
        start, end = mention.start(), mention.end()
        # A stand-in picked in the Assets tab wins over both the description
        # and the name: the director chose what this prop looks like, and a
        # plan, a Reset or a Regenerate must draw that shape again.
        chosen = prop_stand_in_shape(entry.get("stand_in"))
        if chosen is not None:
            described = {**chosen, "start": start}
        elif description:
            described = _prop_match(description)
        else:
            described = None
        if described is None:
            # No shape overrides the name's own noun. The object still carries
            # the prop it stands for, so the Blocking tab can show and change
            # that prop's stand-in on the object itself.
            groups = [
                {**group, "prop": name} if start <= group["start"] < end else group
                for group in groups
            ]
            continue
        kept = []
        replaced = False
        for group in groups:
            if start <= group["start"] < end:
                if group["label"] == described["label"]:
                    kept.append({**group, "prop": name})
                    replaced = True
                continue
            kept.append(group)
        if not replaced:
            cluster = _cluster_phrase_before(text, start)
            kept.append({**described, "count": 7 if cluster else 1,
                         "cluster": cluster, "prop": name})
        groups = kept
    groups.sort(key=lambda item: item["start"])
    # "A shelf of amber fungus" and "Amber Fungus Shelf" name one growth:
    # keep the fungus and drop the furniture word it hangs from.
    growth = [group for group in groups if group["label"] == "Fungus"]
    if growth:
        groups = [
            group for group in groups
            if group["label"] != "Shelf"
            or not any(abs(group["start"] - other["start"]) <= 48
                       for other in growth)
        ]
    return groups


def _character_scale(height, quadruped):
    height = float(height)
    if quadruped:
        return [round(height * 0.65, 2), round(height, 2), round(height * 1.4, 2)]
    width = max(0.35, min(0.95, height * 0.37))
    return [round(width, 2), round(height, 2), round(width * 0.7, 2)]


def _object_radius(obj):
    scale = obj.get("scale") or [1.0, 1.0, 1.0]
    return max(0.2, math.hypot(float(scale[0] or 1.0), float(scale[2] or 1.0)) * 0.5)


def _prop_depth_reach(obj):
    """How far a prop extends toward the camera from its own mark."""
    scale = obj.get("scale") or [1.0, 1.0, 1.0]
    yaw = float(obj.get("yaw") or 0.0)
    return (abs(math.cos(yaw)) * float(scale[2]) * 0.5
            + abs(math.sin(yaw)) * float(scale[0]) * 0.5)


def _object_half_width(obj):
    """Half the object's horizontal footprint after its yaw."""
    scale = obj.get("scale") or [1.0, 1.0, 1.0]
    yaw = float(obj.get("yaw") or 0.0)
    return (abs(math.cos(yaw)) * float(scale[0]) * 0.5
            + abs(math.sin(yaw)) * float(scale[2]) * 0.5)


def _fit_camera_to_objects(objects, focus_x, base_z, distance, fov):
    """Widen the framing only when the staged set would spill out of frame.

    A medium shot of two broadside cars cannot physically hold both cars and
    the cast. The shot keeps its named framing whenever the set fits; when it
    does not, it uses the next wider ladder rung rather than cropping actors
    or props out of the previz.
    """
    frames = sorted(set(_CAMERA_FRAMES.values()), key=lambda pair: pair[0])
    candidates = [pair for pair in frames if pair[0] >= distance - 0.01] or [frames[-1]]
    for candidate_distance, candidate_fov in candidates:
        camera_z = float(base_z) + candidate_distance
        half_angle = math.tan(math.radians(candidate_fov) * 0.5) * (16.0 / 9.0)
        fits = True
        for obj in objects:
            for point in _path_points(obj, samples=3):
                depth = camera_z - float(point[2])
                if depth <= 0.25:
                    continue
                needed = abs(float(point[0]) - float(focus_x)) + _object_half_width(obj)
                if needed > depth * half_angle + 0.05:
                    fits = False
                    break
            if not fits:
                break
        if fits:
            return candidate_distance, candidate_fov
    return frames[-1]


def _path_points(obj, samples=5):
    path = obj.get("path")
    if not isinstance(path, list) or len(path) < 2:
        return [obj.get("pos") or [0.0, 0.0, 0.0]]
    points = []
    for index in range(samples):
        t = index / float(max(1, samples - 1))
        a = path[0].get("pos") or [0.0, 0.0, 0.0]
        b = path[-1].get("pos") or a
        points.append([a[0] + (b[0] - a[0]) * t,
                       a[1] + (b[1] - a[1]) * t,
                       a[2] + (b[2] - a[2]) * t])
    return points


def _spot_is_clear(x, z, radius, blockers, placed):
    for obj in blockers:
        for point in _path_points(obj):
            if math.hypot(x - point[0], z - point[2]) < radius + _object_radius(obj) + 0.28:
                return False
    for obj in placed:
        if math.hypot(x - obj["pos"][0], z - obj["pos"][2]) < radius + _object_radius(obj) + 0.22:
            return False
    return True


def _layout_tabletop(surface, items, primary):
    """Lay place settings across a table by their own widths."""
    if not items:
        return
    top = float(surface["scale"][1])
    usable = max(0.2, float(surface["scale"][0]) - 0.20)
    widths = [float(obj["scale"][0]) for obj in items]
    gap = 0.08
    # Leave the actor's face clear when the surface is between them and the
    # lens (a bar counter or a desk), instead of centring a bottle on their
    # nose.
    center_gap = (0.55 if float(surface["pos"][2]) > float(primary["pos"][2]) + 0.2
                  and float(surface["scale"][0]) >= 1.5 else 0.0)

    def total_width():
        return sum(widths) + gap * (len(items) - 1) + center_gap

    while total_width() > usable and center_gap > 0.0:
        center_gap = max(0.0, center_gap - 0.05)
    while total_width() > usable and gap > 0.02:
        gap -= 0.01
    cursor = total_width() / -2.0
    used_gap = center_gap <= 0.0
    for obj, item_width in zip(items, widths):
        if not used_gap and cursor + item_width > -center_gap / 2.0:
            cursor += center_gap
            used_gap = True
        offset = cursor + item_width / 2.0
        obj["pos"] = [
            round(float(surface["pos"][0]) + offset, 2),
            round(top, 2),
            round(float(surface["pos"][2]), 2),
        ]
        cursor += item_width + gap


def _find_prop_spot(prop, blockers, placed, primary, destination=None,
                    background_index=0, slot=0):
    """A clear ground mark for a prop, relative to the cast and other props."""
    label = prop["label"]
    radius = _object_radius(prop)
    if label in _PROP_BACKGROUND:
        # A set wall or building sits behind the cast, with a second backdrop
        # nudged further back so two large boxes do not occupy one another.
        z = -6.0 - background_index * 1.5
        x = float(primary.get("pos", [0.0, 0.0, 0.0])[0]) + (1.2 if background_index % 2 else -1.2)
        return [round(x, 2), 0.0, round(z, 2)]
    if label == "AerialProp":
        return [round(float(primary["pos"][0]), 2),
                round(max(2.4, float(primary["scale"][1]) + 0.9), 2),
                round(float(primary["pos"][2]) - 0.4, 2)]
    if destination and destination.get("label") == label:
        relation = destination.get("relation")
        if relation in ("at", "beside", "next to", "behind", "in front of", "on"):
            # A seated actor's desk is in front of them; a named chair sits
            # just behind them. Other named objects sit at the side or behind,
            # never on the actor's own mark.
            if relation == "at" and label in _PROP_SURFACE and re.search(
                r"\b(sits?|sitting|seated|sat)\b", str(destination.get("text") or ""),
            ):
                return [round(float(primary["pos"][0]), 2), 0.0,
                        round(float(primary["pos"][2]) + 0.95, 2)]
            if relation in ("at", "on") and label in ("Chair", "Stool", "Sofa", "Bed"):
                back = max(0.65, _prop_depth_reach(prop) + 0.40)
                return [round(float(primary["pos"][0]) + 0.30, 2), 0.0,
                        round(float(primary["pos"][2]) - back, 2)]
            if relation == "behind":
                # The actor is behind the named object, so the object is
                # between the actor and the camera (a counter, a table).
                return [round(float(primary["pos"][0]), 2), 0.0,
                        round(float(primary["pos"][2]) + 0.95, 2)]
            if relation == "in front of":
                # The actor is in front of it, so it sits behind the actor.
                return [round(float(primary["pos"][0]) + 0.8, 2), 0.0,
                        round(float(primary["pos"][2]) - 1.6, 2)]
            # A named object beside/at the actor still needs a clear mark;
            # three cars in one sentence must not all land on one spot.
            # Near side marks first, then a centre mark a little deeper. A far
            # 3.8 m mark is the last resort, so a bench does not end up at the
            # edge of a medium frame just because the near marks are taken.
            for z in (-0.5, -1.5, -2.5):
                for side in (1.8, -1.8, 2.8, -2.8, 0.0):
                    x = float(primary["pos"][0]) + side
                    if _spot_is_clear(x, z, radius, blockers, placed):
                        return [round(x, 2), 0.0, round(z, 2)]
            # Big props read better behind the cast than clipped at the edge
            # of a medium frame, so try deeper side marks before the far ones.
            if radius >= 1.0:
                for z in (-3.0, -4.0, -5.0):
                    for side in (2.6, -2.6, 0.0, 3.4, -3.4):
                        x = float(primary["pos"][0]) + side
                        if _spot_is_clear(x, z, radius, blockers, placed):
                            return [round(x, 2), 0.0, round(z, 2)]
            for z in (-0.5, -1.5, -2.5):
                for side in (3.8, -3.8):
                    x = float(primary["pos"][0]) + side
                    if _spot_is_clear(x, z, radius, blockers, placed):
                        return [round(x, 2), 0.0, round(z, 2)]
        if label == "Vehicle" and relation in ("toward", "towards", "to", "into"):
            # Parked broadside behind the actor's destination mark: the actor
            # can reach it without the car sitting on top of them.
            return [round(float(primary["pos"][0]), 2), 0.0, -3.7]
        depths = (-1.9, -2.7, -3.5)
        sides = (1.4, -1.4, 2.2, -2.2, 0.0)
        for z in depths:
            for side in sides:
                x = float(primary["pos"][0]) + side
                if _spot_is_clear(x, z, radius, blockers, placed):
                    return [round(x, 2), 0.0, round(z, 2)]
    if label in ("Chair", "Stool"):
        table = next((obj for obj in placed if obj["label"] in _PROP_SURFACE), None)
        if table is not None:
            tx, tz = table["pos"][0], table["pos"][2]
            for x, z in ((tx, tz + 0.9), (tx + 1.15, tz), (tx - 1.15, tz),
                         (tx, tz - 0.9)):
                if _spot_is_clear(x, z, radius, blockers, placed):
                    return [round(x, 2), 0.0, round(z, 2)]
    start = 4.0 if label in ("Tree", "Pillar_Lamp", "Vehicle") else 2.2
    bearings = (52, -52, 28, -28, 76, -76, 0, 104, -104)
    has_background = any(obj.get("label") in _PROP_BACKGROUND for obj in placed)
    for ring in range(5):
        distance = start + ring * 0.85
        for bearing in bearings:
            angle = math.radians(bearing)
            x = float(primary["pos"][0]) + math.sin(angle) * distance
            z = float(primary["pos"][2]) - math.cos(angle) * distance
            # Stay in front of a staged building or wall, never inside it.
            if has_background and z < -4.5:
                continue
            if _spot_is_clear(x, z, radius, blockers, placed):
                return [round(x, 2), 0.0, round(z, 2)]
    return [round(float(primary["pos"][0]) - start - slot * 1.2, 2), 0.0,
            round(-4.2 - slot * 0.6, 2)]


def _destination_in(text):
    """The prop a movement phrase names, with the relation that placed it."""
    relation_pattern = r"(toward|towards|to|into|at|beside|next\s+to|behind|in\s+front\s+of|on)"
    for match in re.finditer(relation_pattern + r"\s+(?:(?:the|a|an|his|her|their|its|some)\s+)?([a-z][a-z\- ]{0,32})", text):
        relation = re.sub(r"\s+", " ", match.group(1).lower())
        phrase = match.group(2).lower()
        for pattern, label, _kind, _scale, _color in _PROP_LEXICON:
            if re.search(pattern, phrase):
                return {"label": label, "relation": relation,
                        "text": str(text or "").lower()}
    return None


#: The action families a character's own clause can name. A stand-in cannot
#: articulate, so each family moves the body the way the beat reads: a walk
#: travels, a turn faces elsewhere, a sit lowers and leans, a jump leaves the
#: floor. Every character gets a path, even a quiet one (a weight shift).
_TRAVEL_VERBS = re.compile(
    r"\b(walks?|walking|runs?|running|steps?|stepping|strides?|striding"
    r"|moves?|moving|heads?|heading|approaches?|approaching|enters?|entering"
    r"|arrives?|arriving|cross(?:es|ing)?|travels?|traveling|travelling"
    r"|drives?|driving|rides?|riding|rushes?|rushing|paces?|pacing"
    r"|wanders?|wandering|marches?|marching|climbs?|climbing"
    r"|descends?|descending|ascends?|ascending|exits?|exiting"
    r"|leaves?|leaving|retreats?|retreating|backs? away|goes?|going"
    r"|comes?|coming|strolls?|strolling|dashes?|dashing|sprints?|sprinting"
    r"|flees?|fleeing|chases?|chasing|hurries?|hurrying"
    r"|crawls?|crawling|limps?|limping|skips?|skipping|storms?|storming"
    r"|wades?|wading|swims?|swimming|slides?|sliding"
    r"|tiptoes?|tiptoeing|leaps?|leaping|glides?|gliding|bounds?|bounding"
    r"|soars?|soaring|flies?|flying|floats?|floating|launch(?:es|ing)?)\b"
)
_LOOK_VERBS = re.compile(
    r"\b(looks?|looking|glances?|glancing|stares?|staring|watches?|watching"
    r"|gazes?|gazing|peers?|peering|eyes?|scans?|scanning|searches?|searching)\b"
)
_GESTURE_VERBS = re.compile(
    r"\b(waves?|waving|raises?|raising|lifts?|lifting|points?|pointing"
    r"|reaches?|reaching|gestures?|gesturing|holds? out|holding out"
    r"|offers?|offering|grabs?|grabbing|picks? up|picking up"
    r"|opens?|opening|closes?|closing|pushes?|pushing|pulls?|pulling"
    r"|knocks?|knocking|presses?|pressing|types?|typing|reads?|reading"
    r"|writes?|writing|drinks?|drinking|eats?|eating"
    r"|drops?|dropping|places?|placing|puts?|putting|sets? down|setting down"
    r"|takes?|taking|hands?|handing|throws?|throwing|tosses?|tossing"
    r"|catches?|catching|snatches?|snatching|shakes?|shaking|nods?|nodding"
    r"|taps?|tapping|touches?|touching|hugs?|hugging|pats?|patting"
    r"|wipes?|wiping|cleans?|cleaning|scrolls?|scrolling|dials?|dialing"
    r"|swings?|swinging|stirs?|stirring|pours?|pouring|serves?|serving"
    r"|cuts?|cutting|tears?|tearing|folds?|folding|unfolds?|unfolding"
    r"|wraps?|wrapping|unwraps?|unwrapping|laces?|unlaces?|zips?|unzips?"
    r"|buttons?|unbuttons?|buckles?|unbuckles?)\b"
)
_TURN_VERBS = re.compile(
    r"\b(turns?|turning|spins?|spinning|rotates?|rotating|swivels?|swiveling"
    r"|faces?|facing)\b"
)
_POSTURE_VERBS = re.compile(
    r"\b(sits?|sitting|seated|kneels?|kneeling|crouches?|crouching"
    r"|squats?|squatting|perches?|perching|lies?|lying"
    r"|bends?|bending|leans?|leaning|ducks?|ducking|hunches?|hunching"
    r"|sprawls?|sprawling)\b"
)
_JUMP_VERBS = re.compile(
    r"\b(jumps?|jumping|leaps?|leaping|hops?|hopping|vaults?|launch(?:es|ing)?)\b"
)
_FALL_VERBS = re.compile(
    r"\b(falls?|falling|collapses?|collapsing"
    r"|drops?\s+(?:\w+\s+){0,2}to|dropping\s+(?:\w+\s+){0,2}to|slumps?"
    r"|slumping|trips?|tripping|stumbles?|stumbling|slips?|slipping"
    r"|tumbles?|tumbling|topples?|toppling|collides?|colliding"
    r"|crashes? into|crashing into|wobbles?|wobbling)\b"
)
_DANCE_VERBS = re.compile(
    r"\b(dances?|dancing|sways?|swaying|rocks?|rocking|twirls?|twirling)\b"
)
_FIGHT_VERBS = re.compile(
    r"\b(punches?|punching|strikes?|striking|kicks?|kicking|lunges?|lunging"
    r"|charges? at|charging at|shoves?|shoving|attacks?|attacking)\b"
)

#: The body poses a Blocking path can carry. A key's pose switches the
#: stand-in's silhouette at that moment: a sit lowers it onto a seat, a crouch
#: or kneel folds the legs, and a lie turns the body down. Walk, run, dance,
#: jump and climb keep the standing body and read from their path motion.
POSE_NAMES = ("stand", "idle", "sit", "kneel", "crouch", "lie", "jump",
              "climb", "dance", "run", "walk")
_LIE_VERBS = re.compile(
    r"\b(lies?|lying|lays?|laying|laid)\b(?=[^.;]{0,24}"
    r"\b(?:down|flat|on|in|across|beside)\b)"
)
_KNEEL_VERBS = re.compile(r"\b(kneels?|kneeling|knelt)\b")
_CROUCH_VERBS = re.compile(
    r"\b(crouches?|crouching|squats?|squatting|ducks?|ducking"
    r"|hunches?|hunching)\b"
)
_CLIMB_VERBS = re.compile(r"\b(climbs?|climbing|clamber(?:s|ed|ing)?)\b")
_RUN_VERBS = re.compile(
    r"\b(runs?|running|rushes?|rushing|sprints?|sprinting|dashes?|dashing"
    r"|races?|racing|flees?|fleeing)\b"
)
_SETTLE_MOTION_RE = re.compile(
    r"\b(?:sits?|sat|sitting|kneels?|knelt|kneeling|crouches?|crouching"
    r"|lies?|lying|lays?|laying)\s+(?:down|back|forward)\b"
)
#: Verbs that stand a seated actor up. The last posture and the last stand in
#: one clause decide the pose at the cut: "stands, then sits" keeps the seat,
#: and "sits, then stands" ends upright.
_STAND_VERBS = re.compile(
    r"\b(stands?|standing|stood|rises?|rising|rose|straightens? up"
    r"|(?:gets?|getting|got) up"
    r"|(?:gets?|getting|got) to (?:his|her|their|its) feet)\b"
)
#: Verbs that switch the body pose on a beat. It is the union of the action
#: families, so a travel verb the lexicon knows ("tiptoes", "glides", "bounds")
#: walks instead of leaving the actor sliding in a standing pose. A beat
#: without one keeps the pose it holds, so a turn or a look never stands a
#: seated actor up. A fall is checked separately: "her hair falls" does not
#: switch the pose.
_BEAT_POSE_VERBS = re.compile(
    "|".join(pattern.pattern for pattern in (
        _POSTURE_VERBS, _TRAVEL_VERBS, _JUMP_VERBS, _DANCE_VERBS, _STAND_VERBS,
    ))
)


def _pose_name(value):
    """A valid pose name, or "" when the value is absent or unknown."""
    text = str(value or "").strip().lower()
    return text if text in POSE_NAMES else ""


#: Things that move in a shot without being the actor's body. "Her flame-red
#: hair falls past her waist" is a description, not a fall, and must not lay
#: the stand-in flat on that beat. A clause whose subject is one of these is
#: scenery, so its fall or lie verb is not the character's action.
_SCENERY_SUBJECTS = re.compile(
    r"\b(hair|mane|locks|curls|braid|braids|rain|snow|sleet|hail|light|sunlight"
    r"|moonlight|daylight|shadow|shadows|leaf|leaves|petal|petals|blossom|blossoms"
    r"|dust|ash|ashes|ember|embers|spark|sparks|spore|spores|water|tear|tears"
    r"|mist|fog|smoke|steam|silence|night|darkness|dusk|twilight|curtain|curtains"
    r"|cloth|fabric|silk|cape|cloak|robe|tunic|skirt|veil|moss|glitter|dew"
    r"|droplets?|strands?|beams?|glow|sun|moon|stars?|snowflakes?"
    r"|needle|compass|dial|wheel|wheels|gear|gears|door|gate|sign"
    r"|propeller|vane|coin|record|clock)\b"
)


def _subject_is_scenery(text, position):
    """Whether the noun just before a verb is a thing, not the character."""
    low = str(text or "")
    start = max(
        low.rfind(".", 0, position), low.rfind(";", 0, position),
        low.rfind(",", 0, position), low.rfind(":", 0, position),
    ) + 1
    words = re.findall(r"[a-z']+", low[start:position])
    return bool(words) and bool(_SCENERY_SUBJECTS.search(" ".join(words[-3:])))


def _falls_with_body(text):
    """Whether a fall verb in the window belongs to the actor's own body."""
    low = str(text or "").lower()
    return any(
        not _subject_is_scenery(low, match.start())
        for match in _FALL_VERBS.finditer(low)
    )


def _lies_with_body(text):
    """Whether a lie verb in the window belongs to the actor's own body."""
    low = str(text or "").lower()
    return any(
        not _subject_is_scenery(low, match.start())
        for match in _LIE_VERBS.finditer(low)
    )


def _turns_with_body(text):
    """Whether a turn verb in the window is the actor's, not a compass needle."""
    low = str(text or "").lower()
    return any(
        not _subject_is_scenery(low, match.start())
        for match in _TURN_VERBS.finditer(low)
    )


def _pose_from_action(window, quadruped=False):
    """The body pose an action clause asks for.

    A posture verb wins over the movement family: "sits and watches" is a
    seated body, not a standing one. A settle phrase ("sits down", "lies
    back") means the pose arrives during the shot instead of from its first
    frame; ``_action_path`` keeps the entry standing in that case.
    """
    low = str(window or "").lower()
    if _LIE_VERBS.search(low) and _lies_with_body(low):
        return "lie"
    if _KNEEL_VERBS.search(low):
        return "kneel"
    if _CROUCH_VERBS.search(low):
        return "crouch"
    if re.search(r"\b(sits?|sitting|seated|sat)\b", low):
        return "sit"
    if _CLIMB_VERBS.search(low):
        return "climb"
    if _JUMP_VERBS.search(low):
        return "jump"
    if _RUN_VERBS.search(low):
        return "run"
    if _DANCE_VERBS.search(low):
        return "dance"
    if _TRAVEL_VERBS.search(low):
        return "walk"
    return "stand"


def _ends_standing(window, pose):
    """Whether a seated action ends upright because a stand clause follows.

    The last posture and the last stand in the actor's own window decide it,
    so "stands, then sits" keeps the seat and "sits, then gets up" ends on
    the feet. A shot with no beat uses this to leave the seat at the cut.
    """
    if pose not in ("sit", "kneel", "crouch", "lie"):
        return False
    low = str(window or "").lower()
    stands = [match.end() for match in _STAND_VERBS.finditer(low)]
    if not stands:
        return False
    postures = [match.end() for match in _POSTURE_VERBS.finditer(low)]
    return not postures or max(stands) > max(postures)


def _pose_at(keys, norm_t, fallback="stand"):
    """The pose of the last key at or before ``norm_t``, without blending."""
    pose = _pose_name(fallback) or "stand"
    for key in sorted(
        (key for key in (keys or []) if isinstance(key, dict)),
        key=lambda item: float(item.get("time") or 0.0),
    ):
        if float(key.get("time") or 0.0) <= float(norm_t) + 1e-9:
            pose = _pose_name(key.get("pose")) or pose
    return pose


#: Sentence-opening subject pronouns resolved against the cast. Possessive
#: forms are deliberately absent: "Her car drives off" must not play as her
#: walking.
_ACTION_PRONOUNS = {
    "she": "feminine",
    "he": "masculine",
    "they": "plural",
    "it": "neuter",
}

#: Object and possessive pronouns a direction phrase can point with.
_TARGET_PRONOUNS = {
    "she": "feminine", "her": "feminine", "hers": "feminine",
    "he": "masculine", "him": "masculine", "his": "masculine",
    "it": "neuter", "its": "neuter",
    "they": "plural", "them": "plural", "their": "plural", "theirs": "plural",
}


def _sentence_ends(text):
    return [match.end() for match in re.finditer(
        r"[.!?;](?:\s|$)|(?:\r?\n)", str(text or ""),
    )]


def _sentence_bounds(text, position):
    """The sentence containing one character position."""
    text = str(text or "")
    position = max(0, min(len(text), int(position or 0)))
    ends = _sentence_ends(text[:position])
    start = ends[-1] if ends else 0
    match = re.search(r"[.!?;](?:\s|$)|(?:\r?\n)", text[position:])
    end = position + match.end() if match else len(text)
    return start, end


def _sentence_end(text, start, limit):
    tail = str(text or "")[start:start + limit]
    match = re.search(r"[.!?;](?:\s|$)|(?:\r?\n)", tail)
    return start + (match.end() if match else len(tail))


def _group_patterns(group):
    if not isinstance(group, dict):
        return []
    patterns = list(group.get("patterns") or [])
    if not patterns and group.get("pattern"):
        patterns = [group["pattern"]]
    return patterns


def _group_in_text(text, group):
    return any(re.search(pattern, str(text or ""), re.IGNORECASE)
               for pattern in _group_patterns(group))


def _first_character_group(text, groups):
    first = None
    for group in groups:
        for pattern in _group_patterns(group):
            match = re.search(pattern, str(text or ""), re.IGNORECASE)
            if match and (first is None or match.start() < first[0]):
                first = (match.start(), group)
    return first[1] if first else None


def _pronoun_group(text, at, family, group, groups):
    """Whether a sentence-opening pronoun at ``at`` resolves to this group."""
    if family == "plural":
        ends = _sentence_ends(str(text or "")[:at])
        if ends:
            previous_end = ends[-1]
            previous_start = ends[-2] if len(ends) > 1 else 0
            previous = str(text or "")[previous_start:previous_end]
            mentioned = [item for item in groups if _group_in_text(previous, item)]
            if len(mentioned) >= 2:
                return group in mentioned
            if len(mentioned) == 1:
                return group is mentioned[0]
        before = [
            (position, item) for item in groups
            for position in item.get("positions", []) if position < at
        ]
        if before:
            return max(before, key=lambda item: item[0])[1] is group
        after = [
            (position, item) for item in groups
            for position in item.get("positions", []) if position > at
        ]
        return bool(after) and min(after, key=lambda item: item[0])[1] is group

    candidates = [
        item for item in groups
        if family in item.get("pronouns", set())
    ]
    if group not in candidates:
        return False
    before = [
        (position, item) for item in candidates
        for position in item.get("positions", []) if position < at
    ]
    if before:
        return max(before, key=lambda item: item[0])[1] is group
    after = [
        (position, item) for item in candidates
        for position in item.get("positions", []) if position > at
    ]
    return bool(after) and min(after, key=lambda item: item[0])[1] is group


def _action_window(text, start, limit=300, group=None, groups=None):
    """The clauses that say what the character mentioned at ``start`` does.

    Reads from the character's own mention to the end of its sentence, then
    follows the shot for pronoun sentences that resolve to this actor and for
    sentences whose first named character is this actor. A pronoun for someone
    else is skipped, so "A woman stands beside a man. He walks away." moves the
    man only. Neutral sentences are bridges, never part of the action window.
    """
    text = str(text or "")
    start = max(0, min(len(text), int(start or 0)))
    _sentence_start, boundary = _sentence_bounds(text, start)
    window = text[start:min(boundary, start + limit)]
    if group is None or not groups:
        # No cast context (the proper-name fallback): keep the old immediate
        # pronoun sentence, but only for a subject pronoun.
        rest = text[boundary:boundary + limit]
        pronoun = re.match(r"\s*(she|he|they|it)\b", rest, re.IGNORECASE)
        if pronoun:
            stop = re.search(r"[.!?;](?:\s|$)|(?:\r?\n)", rest)
            window += rest[:stop.end()] if stop else rest
        return window.strip()

    cursor = boundary
    for _ in range(6):
        if cursor >= len(text) or cursor - start > limit * 2:
            break
        rest = text[cursor:]
        stripped = rest.lstrip()
        if not stripped:
            break
        sentence_start = cursor + (len(rest) - len(stripped))
        sentence_end = _sentence_end(text, sentence_start, limit)
        sentence = text[sentence_start:sentence_end]
        first = re.match(r"([A-Za-z]+)", sentence)
        word = first.group(1).lower() if first else ""
        if word in _ACTION_PRONOUNS:
            if _pronoun_group(
                text, sentence_start, _ACTION_PRONOUNS[word], group, groups,
            ):
                window += " " + sentence
        elif _first_character_group(sentence, groups) is group:
            window += " " + sentence
        cursor = sentence_end
    return window.strip()


def _look_yaw(text, base=0.0):
    """The yaw a look/turn phrase aims at, relative to where the body faces."""
    low = str(text or "").lower()
    if re.search(r"\bleft\b", low):
        return round(float(base) - 0.45, 3)
    if re.search(r"\bright\b", low):
        return round(float(base) + 0.45, 3)
    if re.search(r"\b(behind|back over)\b", low):
        return round(float(base) + math.pi, 3)
    return round(float(base) + 0.10, 3)


def _look_pitch(text, base=0.0):
    """The pitch a look phrase aims at (up/down), relative to the body."""
    low = str(text or "").lower()
    if re.search(r"\b(up|upward|sky|ceiling|stars?)\b", low):
        return round(float(base) + 0.25, 3)
    if re.search(r"\b(down|downward|floor|ground)\b", low):
        return round(float(base) - 0.25, 3)
    return round(float(base), 3)


def _facing_yaw(dx, dz):
    """Yaw that points a stand-in's local +Z (its face) along (dx, dz)."""
    return math.atan2(float(dx), float(dz))


def _action_path(window, start, start_side=0.0, end_side=0.0, quadruped=False,
                 base_yaw=0.0, base_pitch=0.0):
    """One character's action over the shot, read from its own sentence.

    Returns the path and the prop label the walk heads for (if any). The path
    always starts at time 0 and ends at time 1, so the editor's normaliser and
    the spline sampler see a complete move. A clause with no action still gets
    a small weight shift rather than a frozen cast member.

    ``base_yaw`` and ``base_pitch`` are the facing and lean the body already
    holds. A walk still heads where the line sends it, but a look, a turn, a
    posture or a silent clause adds to this facing instead of snapping back
    to zero. A beat pass reads one beat at a time, so a reset here spun a
    walking actor round to camera between every pair of beats.
    """
    low = str(window or "").lower()
    base_yaw = float(base_yaw or 0.0)
    base_pitch = float(base_pitch or 0.0)
    pos = [float(start[0]), float(start[1]), float(start[2])]
    if start_side:
        pos[0] = round(float(start_side) * 1.15, 2)
    action_pose = _pose_from_action(low, quadruped)
    ends_standing = _ends_standing(low, action_pose)
    # A pose that is already held ("JACK sits on the couch") starts on the
    # first frame; "sits down" arrives during the take, so the entry stands.
    settled = action_pose in ("sit", "kneel", "crouch", "lie") and not (
        _SETTLE_MOTION_RE.search(low)
    )
    start_pose = action_pose if settled else "stand"
    keys = [{"time": 0.0, "pos": [round(value, 3) for value in pos],
             "yaw": round(base_yaw, 3), "pitch": round(base_pitch, 3),
             "pose": start_pose}]
    destination = None
    move = _TRAVEL_VERBS.search(low)
    posture = _POSTURE_VERBS.search(low)
    turn = _TURN_VERBS.search(low) if _turns_with_body(low) else None
    look = _LOOK_VERBS.search(low)
    gesture = _GESTURE_VERBS.search(low)
    jump = _JUMP_VERBS.search(low)
    fall = _FALL_VERBS.search(low)
    dance = _DANCE_VERBS.search(low)
    fight = _FIGHT_VERBS.search(low)
    move_pose = ("run" if _RUN_VERBS.search(low)
                 else "climb" if _CLIMB_VERBS.search(low) else "walk")

    def add(time, position, yaw=None, pitch=None, pose_name=None):
        keys.append({
            "time": round(float(time), 3),
            "pos": [round(float(value), 3) for value in position],
            "yaw": round(base_yaw if yaw is None else float(yaw), 3),
            "pitch": round(base_pitch if pitch is None else float(pitch), 3),
            "pose": _pose_name(pose_name) or action_pose,
        })

    if jump:
        height = 0.30 if quadruped else 0.55
        # A leap or a launch also travels; a plain jump leaves and lands on
        # the same mark. The forward mark is what a tracking camera follows.
        forward = -0.9 if move else 0.0
        add(0.32, [pos[0], pos[1] + height, pos[2] + forward * 0.5], None,
            base_pitch - 0.08, pose_name="jump")
        add(0.58, [pos[0], pos[1], pos[2] + forward], None, None,
            pose_name="stand")
    elif fall and _falls_with_body(low):
        add(0.55, [pos[0], pos[1] + 0.16, pos[2]], None, base_pitch + 0.95,
            pose_name="stand")
        add(0.82, [pos[0], max(0.12, pos[1] + 0.09), pos[2]], None,
            base_pitch + 1.30, pose_name="lie")
    elif action_pose == "lie":
        # Lying is the standing body turned down around its feet. The small
        # lift keeps the back off the floor instead of sinking into it.
        add(0.62, [pos[0], max(0.12, pos[1]), pos[2]], None,
            base_pitch + 1.30, pose_name="lie")
    elif move:
        destination = _destination_in(low)
        toward_camera = bool(re.search(
            r"\b(?:toward|towards|to)\s+(?:the\s+)?(?:camera|viewer|lens|us)\b"
            r"|\bcomes? toward\b", low))
        away = bool(re.search(
            r"\b(?:back(?:s|ing)? away|retreats?|leaves?|exits?|goes? out"
            r"|moves? away|steps? back)\b", low))
        side = 0.0
        if re.search(r"\b(?:cross(?:es|ing)?|walks?|moves?|steps?|heads?)\b"
                     r"[^.;]{0,24}\bleft\b", low):
            side = -1.0
        elif re.search(r"\b(?:cross(?:es|ing)?|walks?|moves?|steps?|heads?)\b"
                       r"[^.;]{0,24}\bright\b", low):
            side = 1.0
        fast = bool(re.search(
            r"\b(runs?|running|rushes?|rushing|sprints?|sprinting|dashes?|dashing"
            r"|drives?|driving|rides?|riding|charges?|charging)\b", low))
        step = 3.4 if fast else 2.2
        if side:
            pos[0] = round(pos[0] + side * step, 2)
            walk_yaw = round(math.pi * 0.5 * side, 3)
        elif toward_camera:
            pos[2] = round(pos[2] + step * 0.9, 2)
            walk_yaw = 0.0
        else:
            pos[2] = round(pos[2] - step, 2)
            walk_yaw = math.pi
        if away:
            pos[2] = round(float(start[2]) - step * 0.8, 2)
            walk_yaw = math.pi
        if destination is not None:
            # The prop's exact mark waits until the props are staged; the walk
            # heads into the set now and the destination pass pulls the walk
            # keys onto the prop's near face.
            pos[2] = round(float(start[2]) - step, 2)
            walk_yaw = math.pi
        if move_pose == "climb":
            # A climb gains height the walk alone cannot show. The keys keep
            # the elevation to the cut; the editor can pull them back down.
            pos[1] = round(max(0.0, float(start[1]) + 0.45), 2)
        add(0.72, pos, walk_yaw, 0.0, pose_name=move_pose)
        if posture or look or gesture:
            end = list(pos)
            end_yaw = walk_yaw
            end_pitch = 0.0
            end_pose = move_pose
            if posture and not ends_standing:
                end[1] = max(0.0, pos[1] - (0.18 if quadruped else 0.10))
                end_pitch = 0.16
                end_pose = action_pose
            if look:
                end_yaw = _look_yaw(low, walk_yaw)
                end_pitch = _look_pitch(low, end_pitch)
            elif gesture and not posture:
                end_yaw = round(
                    walk_yaw + (0.22 if "right" in low else -0.22), 3)
                end_pitch = 0.08
            add(0.90, end, end_yaw, end_pitch, pose_name=end_pose)
    elif posture:
        drop = 0.18 if quadruped else 0.10
        add(0.62, [pos[0], max(0.0, pos[1] - drop), pos[2]], None,
            base_pitch + 0.16, pose_name=action_pose)
    elif turn:
        direction = -1.0 if re.search(r"\b(right|clockwise)\b", low) else 1.0
        add(0.65, pos, base_yaw + 0.85 * direction)
    elif look:
        add(0.60, pos, _look_yaw(low, base_yaw), _look_pitch(low, base_pitch))
    elif gesture:
        add(0.35, [pos[0], pos[1] + 0.03, pos[2]],
            base_yaw + (-0.18 if re.search(r"\bleft\b", low) else 0.18),
            base_pitch + 0.08)
        add(0.70, [pos[0], pos[1] + 0.02, pos[2]], base_yaw + 0.06,
            base_pitch + 0.04)
    elif dance:
        sway = 0.16 if quadruped else 0.28
        add(0.28, [pos[0] - sway, pos[1], pos[2]], base_yaw - 0.35,
            base_pitch, pose_name="dance")
        add(0.55, [pos[0] + sway, pos[1], pos[2]], base_yaw + 0.35,
            base_pitch, pose_name="dance")
        add(0.82, [pos[0] - sway * 0.5, pos[1], pos[2]], base_yaw - 0.18,
            base_pitch, pose_name="dance")
        add(1.0, keys[0]["pos"], base_yaw, base_pitch, pose_name="dance")
    elif fight:
        add(0.30, [pos[0], pos[1], pos[2] - 0.45], None, base_pitch + 0.10)
        add(0.55, [pos[0], pos[1], pos[2] + 0.15], None, base_pitch + 0.04)
    else:
        sway = 0.06 if quadruped else 0.10
        add(0.5, [pos[0] + sway, pos[1], pos[2]])
        add(1.0, keys[0]["pos"])

    if ends_standing and float(keys[-1].get("time") or 0.0) < 0.85:
        # "Sits on the couch, then stands up" must not hold the seat to the
        # cut. The body rises before the final hold, on the seat's own mark,
        # so the get-up does not slide back to the entry point.
        up = dict(keys[-1])
        up["time"] = 0.85
        up["pos"] = list(up["pos"])
        up["pos"][1] = float(keys[0]["pos"][1])
        up["yaw"] = float(keys[-1].get("yaw") or 0.0)
        up["pitch"] = base_pitch
        up["pose"] = "stand"
        # Tag it: the seat pass moves this key, but never a stand beat that
        # lands on its own mark.
        up["_getup"] = True
        keys.append(up)

    if keys[-1]["time"] < 0.999:
        final = dict(keys[-1])
        final["time"] = 1.0
        final["pos"] = list(final["pos"])
        keys.append(final)
    if end_side and end_side != start_side:
        start_x = float(keys[0]["pos"][0])
        end_x = round(float(end_side) * 1.15, 2)
        for key in keys:
            key["pos"][0] = round(start_x + (end_x - start_x) * float(key["time"]), 3)
        keys[-1]["yaw"] = round(_facing_yaw(end_x - start_x, 0.0), 3)
    return keys, destination


def _character_target_label(phrase):
    phrase = str(phrase or "")
    for pattern, label, _color, _height, _quadruped in _CHARACTER_LEXICON:
        if re.search(pattern, phrase, re.IGNORECASE):
            return label
    return ""


def _prop_target_label(phrase):
    phrase = str(phrase or "")
    for pattern, label, _kind, _scale, _color in _PROP_LEXICON:
        if re.search(pattern, phrase, re.IGNORECASE):
            return label
    return ""


#: Words that can stand where a name stands but never make a character. The
#: builder used to add a generic lead to every shot with no lexicon character,
#: which put a person in establishing shots of streets, skylines and empty
#: rooms. A shot now needs a proper name (or a lexicon character) to get one.
_LEAD_NON_NAMES = {
    # Articles, pronouns, conjunctions and the small verbs around a name.
    "A", "AN", "THE", "AND", "OR", "BUT", "IF", "THEN", "WHEN", "WHILE",
    "AS", "AT", "IN", "ON", "OF", "TO", "FOR", "WITH", "FROM", "BY",
    "HIS", "HER", "HERS", "THEIR", "THEIRS", "HE", "SHE", "THEY", "IT",
    "WE", "YOU", "I", "ME", "US", "THEM", "HIM", "MY", "YOUR", "OUR",
    "THIS", "THAT", "THESE", "THOSE", "THERE", "HERE", "WHO", "WHAT",
    "WHERE", "WHY", "HOW", "IS", "ARE", "WAS", "WERE", "BE", "BEEN",
    "BEING", "HAS", "HAVE", "HAD", "DO", "DOES", "DID", "NOT", "NO",
    "YES", "OK", "OKAY", "JUST", "STILL", "NOW", "AGAIN", "ONLY", "ALSO",
    "NEVER", "NOR", "WITHOUT",
    "SO", "YET", "THUS", "HOWEVER", "MEANWHILE", "PERHAPS", "MAYBE", "SOON",
    # Quantifiers and indefinite pronouns: "Both wait" is not a lead named
    # Both, and "Nobody waits" is a shot with nobody in it.
    "ALL", "ANY", "EACH", "EVERY", "EITHER", "NEITHER", "BOTH", "SOME",
    "MANY", "FEW", "SEVERAL", "MOST", "NONE", "OTHER", "OTHERS", "ANOTHER",
    "ONE", "TWO", "THREE", "FOUR", "FIVE", "SOMEONE", "SOMEBODY", "ANYONE",
    "ANYBODY", "NOBODY", "EVERYONE", "EVERYBODY", "SOMETHING", "NOTHING",
    "ANYTHING", "EVERYTHING", "WHOEVER", "WHATEVER", "WHENEVER", "WHEREVER",
    "WHICHEVER", "WHOMEVER",
    # Scene headings, transitions and camera language.
    "INT", "EXT", "EST", "IE", "CONTINUOUS", "CONTINUITY", "LATER", "MOMENTS", "SAME",
    "TIME", "DAY", "NIGHT", "MORNING", "EVENING", "DUSK", "DAWN",
    "AFTERNOON", "MIDNIGHT", "NOON", "SUNSET", "SUNRISE", "CUT", "FADE",
    "DISSOLVE", "SMASH", "MATCH", "TITLE", "CARD", "SUPER", "INSERT",
    "BACK", "FLASHBACK", "MONTAGE", "SERIES", "SCENE", "END", "BEGIN",
    "OPEN", "CLOSE", "WIDE", "CLOSEUP", "MEDIUM", "SHOT", "ANGLE", "POV",
    "VIEW", "LENS", "CAMERA", "CU", "ECU", "WS", "MS", "OTS", "MCU",
    "DOF", "FOV", "SFX", "VFX", "CG", "CGI", "HANDHELD", "TRACKING",
    "PUSH", "PULL", "ZOOM", "PAN", "TILT", "DOLLY", "CRANE", "ARC",
    # Scenery, weather and other non-human sentence subjects.
    "RAIN", "SNOW", "WIND", "FOG", "MIST", "SMOKE", "FIRE", "FLAME",
    "FLAMES", "LIGHT", "SUNLIGHT", "MOONLIGHT", "SUN", "MOON", "SKY",
    "CLOUD", "CLOUDS", "STAR", "STARS", "CITY", "TOWN", "STREET", "ROAD",
    "ALLEY", "ROOM", "HALL", "BUILDING", "HOUSE", "DOOR", "WINDOW",
    "WALL", "FLOOR", "GROUND", "WATER", "RIVER", "SEA", "OCEAN", "BEACH",
    "FOREST", "TREE", "TREES", "LEAF", "LEAVES", "DUST", "DIRT",
    "SILENCE", "DARKNESS", "SHADOW", "SHADOWS", "BLOOD", "STEAM", "ENGINE",
    "SIREN", "ALARM", "MUSIC", "RADIO", "PHONE", "TRAFFIC", "SKYLINE",
    "HORIZON", "WEATHER", "STORM", "THUNDER", "LIGHTNING",
    # Common organisations whose acronym is not a character.
    "FBI", "CIA", "NYPD", "LAPD", "NASA", "USA", "UK", "TV", "DVD", "VHS",
    "GPS", "LED", "ATM", "DNA", "ID", "AI", "VR", "AR", "SUV", "BMW",
}

_LEAD_PRESENCE_VERBS = re.compile(
    r"\b(waits?|waiting|stands?|standing|stays?|staying|remains?|remaining"
    r"|smiles?|smiling|frowns?|frowning|speaks?|speaking|says?|saying"
    r"|whispers?|whispering|shouts?|shouting|answers?|answering"
    r"|replies?|replying|holds?|holding|carries?|carrying|wears?|wearing"
    r"|breathes?|breathing|listens?|listening"
    r"|laughs?|laughing|grins?|grinning|cries|crying|sighs?|sighing"
    r"|trembles?|trembling|shivers?|shivering|gasps?|gasping"
    r"|blinks?|blinking|flinches?|flinching|scowls?|scowling)\b"
)

_SCENE_HEADING = re.compile(
    r"^\s*(?:\[[^\]]{1,60}\]\s*)?(?:INT\.?/EXT\.?|INT\.?|EXT\.?|EST\.?|I/E\.?)"
    r"\s+[^.\n]{0,140}?(?:\s*-\s*(?:DAY|NIGHT|MORNING|EVENING|DUSK|DAWN"
    r"|CONTINUOUS|LATER|MOMENTS LATER|SAME TIME|AFTERNOON|MIDNIGHT|NOON"
    r"|SUNSET|SUNRISE))?(?=\.\s|$)",
    re.IGNORECASE,
)


def _scene_heading_span(text):
    match = _SCENE_HEADING.match(str(text or ""))
    return match.end() if match else 0


def _is_character_verb(word):
    word = str(word or "").lower()
    if not word:
        return False
    return any(pattern.search(word) for pattern in (
        _TRAVEL_VERBS, _TURN_VERBS, _LOOK_VERBS, _POSTURE_VERBS,
        _GESTURE_VERBS, _JUMP_VERBS, _FALL_VERBS, _DANCE_VERBS,
        _FIGHT_VERBS, _LEAD_PRESENCE_VERBS,
    ))


#: Verb forms a joint clause can put after "MIRA and ILYA": "walk",
#: "waits", "turn toward each other".
_JOINT_VERB = re.compile(
    r"(?:wait|stand|walk|sit|turn|look|face|hold|watch|follow|stare|smile"
    r"|run|move|approach|enter|step|cross|reach|kneel|crouch|lean)s?\b"
)


#: Continuity notes are planner metadata appended to a shot line: they say
#: what must stay the same, not what the shot introduces, so they never stage
#: a subject or a prop.
_CONTINUITY_NOTE_RE = re.compile(
    r"\bContinuity(?:\s+holds)?\s*:\s*.*?(?:\.(?=\s|$)|$)",
    re.IGNORECASE | re.DOTALL,
)

#: A noun a sentence says is absent is not in the shot. The negator has to sit
#: close enough to govern the noun: "not a single car" and "nor person" count,
#: while "does not drive the car" keeps the car that is present.
_NEGATED_MENTION_BEFORE = re.compile(
    r"\b(?:not\s+(?:a|an|one|any|single)"
    r"|(?:is|are|was|were)n['’]t\s+(?:a|an|one|any|single)"
    r"|no|never|nor|neither|without)"
    r"\s+(?:(?:a|an|the)\s+)?(?:(?:single|one|any|other|more|further)\s+)?"
    r"(?:[A-Za-z0-9'-]+\s+){0,1}$",
    re.IGNORECASE,
)
_NEGATED_MENTION_AFTER = re.compile(
    r"^\s+(?:(?:is|are|was|were)\s+(?:absent|missing|nowhere)"
    r"|(?:is|are|was|were)(?:n['’]t|\s+not)\s+"
    r"(?:present|there|visible|in\s+sight|around))\b",
    re.IGNORECASE,
)


def _strip_continuity_notes(text):
    text = str(text or "")
    return re.sub(r"\s+", " ", _CONTINUITY_NOTE_RE.sub(" ", text)).strip()


_QUOTED_SPEECH_RE = re.compile(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d')


def _without_quoted_speech(text):
    """The text with quoted speech blanked, so a spoken name is not on screen.

    A line such as ``She says: "JACK! JACK you left the door open!"`` names
    JACK only in speech. He is talked about, not present, so he must not be
    staged as an actor or a prop. The quotes stay the same length, so a
    mention found outside them keeps its position in the original text.
    """
    return _QUOTED_SPEECH_RE.sub(
        lambda match: " " * len(match.group(0)), str(text or ""),
    )


def _mention_is_negated(text, match):
    source = str(text or "")
    before = source[max(0, match.start() - 90):match.start()]
    if _NEGATED_MENTION_BEFORE.search(before):
        return True
    after = source[match.end():match.end() + 90]
    return bool(_NEGATED_MENTION_AFTER.search(after))


_COLLECTIVE_MENTION_BEFORE = re.compile(
    r"\b(?:every|each|all|any)\s+$", re.IGNORECASE,
)


def _mention_is_collective(text, match):
    """Whether a prop word is set dressing rather than one staged object.

    "Thick moss drape every branch" describes the woodland, not a branch the
    shot stands on: staging one branch put a slab across the establishing
    frame. A single, named branch still stages, so the altitude shots keep the
    thing their actor stands on.
    """
    source = str(text or "")
    before = source[max(0, match.start() - 40):match.start()]
    return bool(_COLLECTIVE_MENTION_BEFORE.search(before))


#: One beat stamp: ``[MM:SS.mmm]`` or a ``[start-end]`` range. The stamp
#: carries a colon, so the beat sheet's ``[Shot 1]`` header is not a beat.
_BEAT_STAMP_RE = re.compile(
    r"\[\s*(?P<start>\d{1,3}:\d{2}(?::\d{2})?(?:[.,]\d+)?)"
    r"(?:\s*[-\u2013]\s*(?P<end>\d{1,3}:\d{2}(?::\d{2})?(?:[.,]\d+)?))?"
    r"\s*\]"
)


def _beat_seconds(value):
    """A ``MM:SS.mmm`` stamp as seconds."""
    total = 0.0
    for part in str(value).replace(",", ".").split(":"):
        total = total * 60.0 + float(part)
    return total


def _timed_beats(text, duration):
    """One shot's own beat line, each beat at its place in the shot.

    The writer emits ``[MM:SS.mmm] action`` lines (or a ``[start-end]``
    range). A beat at 3.0 s in a 6.0 s shot sits at 0.5 of the scene, so the
    builder can put the pose it describes at that moment. A line without a
    stamp, or a shot without a length, returns no beats and keeps the
    builder's whole-action path.
    """
    source = str(text or "").strip()
    try:
        limit = float(duration)
    except (TypeError, ValueError):
        return []
    if not source or not (limit > 0):
        return []
    markers = list(_BEAT_STAMP_RE.finditer(source))
    if not markers:
        return []
    beats = []
    for index, marker in enumerate(markers):
        stop = (markers[index + 1].start()
                if index + 1 < len(markers) else len(source))
        body = source[marker.end():stop].strip(" \t\r\n.;")
        if not body:
            continue
        try:
            start = _beat_seconds(marker.group("start"))
        except (TypeError, ValueError):
            continue
        beats.append({
            "time": round(max(0.0, min(1.0, start / limit)), 4),
            "text": body,
        })
    return beats


def _beat_names_actor(text, actor):
    """Whether a beat names this actor, outside its quoted speech."""
    source = _without_quoted_speech(text)
    names = {
        str(actor.get("label") or "").strip(),
        re.sub(r"_\d+$", "", str(actor.get("name") or "")).strip(),
    }
    for name in names:
        if name and re.search(
            r"(?<!\w)%s(?!\w)" % re.escape(name), source, re.IGNORECASE,
        ):
            return True
    return False


def _apply_beat_timing(objects, beats, duration, start_state="", end_state=""):
    """Place each actor's beat pose at that beat's own time in the shot.

    The beat line is the timing source: a beat at 3.0 s in a 6.0 s shot puts
    its pose at 0.5. Every actor plays the beats that name it, and the lead
    plays a beat that names nobody. A beat's action is read with the same
    action reader as the shot text, from the actor's mark at that moment, so
    poses chain instead of each one resetting to the entry mark. A shot with
    no timed beats keeps the builder's whole-action path.
    """
    entries = _timed_beats(beats, duration)
    if not entries:
        return False
    actors = [
        obj for obj in objects
        if isinstance(obj, dict)
        and str(obj.get("kind") or "") in ("character", "quadruped")
    ]
    if not actors:
        return False
    lead = actors[0]
    changed = False
    for actor in actors:
        owned = [
            beat for beat in entries if _beat_names_actor(beat["text"], actor)
        ]
        if actor is lead:
            owned = owned + [
                beat for beat in entries
                if not any(
                    _beat_names_actor(beat["text"], other) for other in actors
                )
            ]
        seen = set()
        owned = [
            beat for beat in sorted(owned, key=lambda item: item["time"])
            if not (beat["time"] in seen or seen.add(beat["time"]))
        ]
        if not owned:
            continue
        path = actor.get("path")
        first = path[0] if isinstance(path, list) and path else {}
        start = list(actor.get("pos") or first.get("pos") or [0.0, 0.0, 0.0])
        original_path = path if isinstance(path, list) else []
        # A beat at 0 that names travel describes the move the shot opens on,
        # not an arrival already finished on frame 0. Keep the shot's own
        # travel path and place the beat poses along it.
        opening_travel = bool(
            owned and float(owned[0]["time"]) <= 0.0
            and _TRAVEL_VERBS.search(
                _without_quoted_speech(owned[0]["text"]).lower()
            )
        )
        start_pose = _pose_name(first.get("pose") or actor.get("pose")) or "stand"
        keys = [{
            "time": 0.0, "pos": list(start),
            "yaw": float(actor.get("yaw") or 0.0),
            "pitch": float(actor.get("pitch") or 0.0),
            "pose": start_pose,
        }]
        mark = list(start)
        texts = []
        quadruped = str(actor.get("kind") or "") == "quadruped"
        destination = None
        for beat in owned:
            body = _without_quoted_speech(beat["text"]).strip()
            texts.append(beat["text"])
            mini, target = _action_path(
                body, mark, quadruped=quadruped,
                base_yaw=float(keys[-1].get("yaw") or 0.0),
                base_pitch=float(keys[-1].get("pitch") or 0.0),
            )
            pose = mini[-1]
            mark = list(pose["pos"])
            if target:
                destination = target.get("label") or destination
            # A beat that only turns or looks keeps the body it already had;
            # a beat that names a posture (or a dance, jump or walk) switches
            # the pose. Reading the pose from the mini path alone would make
            # every turn stand a seated actor back up.
            beat_pose = _pose_name(pose.get("pose")) or start_pose
            switches = bool(_BEAT_POSE_VERBS.search(body.lower())) or (
                pose.get("pose") == "lie" and _falls_with_body(body)
            )
            if not switches:
                beat_pose = keys[-1]["pose"]
            key_pos = (
                _object_mark_at({"path": original_path}, beat["time"])
                if opening_travel else list(mark)
            )
            # A look, a posture and a walk lean the body by a few degrees. A
            # chain of look beats must not add those up into a topple, so a
            # beat that does not lie the actor down keeps a modest pitch.
            key_pitch = float(pose.get("pitch") or 0.0)
            if beat_pose != "lie":
                key_pitch = max(-0.45, min(0.45, key_pitch))
            key = {
                "time": beat["time"], "pos": key_pos,
                "yaw": float(pose.get("yaw") or 0.0),
                "pitch": key_pitch,
                "pose": beat_pose,
            }
            if pose.get("_getup"):
                key["_getup"] = True
            if beat["time"] <= 0.0:
                keys[0] = key
                keys[0]["time"] = 0.0
                continue
            if keys[-1]["time"] == key["time"]:
                keys[-1] = key
            else:
                keys.append(key)
        if keys[-1]["time"] < 1.0:
            final = {**keys[-1], "time": 1.0}
            if opening_travel and original_path:
                final["pos"] = _object_mark_at({"path": original_path}, 1.0)
            keys.append(final)
        if actor is lead:
            # A frame-left to frame-right state still plays across the take.
            start_side = _frame_side(start_state)
            end_side = _frame_side(end_state)
            if end_side and end_side != start_side:
                start_x = float(keys[0]["pos"][0])
                end_x = round(float(end_side) * 1.15, 2)
                for key in keys:
                    key["pos"][0] = round(
                        start_x + (end_x - start_x) * float(key["time"]), 3,
                    )
                keys[-1]["yaw"] = round(
                    _facing_yaw(end_x - start_x, 0.0), 3,
                )
        actor["pos"] = list(keys[0]["pos"])
        actor["yaw"] = keys[0]["yaw"]
        actor["pitch"] = keys[0]["pitch"]
        actor["pose"] = keys[0]["pose"]
        actor["path"] = keys
        actor["_action"] = " ".join(texts)
        actor["_travels"] = bool(_TRAVEL_VERBS.search(actor["_action"].lower()))
        if destination:
            actor["_destination"] = destination
        changed = True
    return changed


def _named_character_names(text):
    """Every proper name a shot puts on screen, in shot order.

    The project writes screen characters in caps ("MIRA lifts the cup"), so
    an all-caps name outside the scene heading is a character when it is the
    subject of an action verb. One sentence can name a pair ("MIRA and ILYA
    walk"), so both names around and/with/beside/near are kept when they share
    that verb. A title-case name ("Maya walks") needs the same human verb,
    which keeps streets, the weather, the camera and props out of the cast.
    """
    text = _strip_continuity_notes(str(text or ""))
    body = text[_scene_heading_span(text):]
    names = []
    for match in re.finditer(r"[A-Za-z][A-Za-z'\u2019\-]{0,24}", body):
        token = match.group(0)
        if token.upper() in _LEAD_NON_NAMES:
            continue
        if _mention_is_negated(body, match):
            continue
        if _character_target_label(token) or _prop_target_label(token):
            continue
        folded = token.lower()
        if folded in {name.lower() for name in names}:
            continue
        before = body[max(0, match.start() - 16):match.start()]
        after = body[match.end():match.end() + 48]
        next_word = re.match(r"\s*([A-Za-z]+)", after)
        verb_after = bool(next_word and _is_character_verb(next_word.group(1)))
        if token.isupper() and len(token) >= 2:
            if re.search(r"\b(?:the|a|an)\s+$", before, re.IGNORECASE):
                continue
            if re.match(r"\s*['\u2019]s\b", after):
                continue
            if verb_after:
                names.append(token)
                continue
            # "MIRA and ILYA walk": the pair shares one verb at the end.
            if re.match(
                r"^\s*(?:and|with|beside|near|plus)\s+[A-Z][A-Za-z'’\-]{1,24}\s+"
                r"(?:wait|stand|walk|sit|turn|look|face|hold|watch|follow|stare"
                r"|smile|run|move|approach|enter|step|cross|reach|kneel|crouch|lean)s?\b",
                after,
            ):
                names.append(token)
                continue
            if (re.search(r"\b(?:and|with|beside|near|plus)\s+$", before, re.IGNORECASE)
                    and _JOINT_VERB.search(after)):
                names.append(token)
                continue
            # "A close-up of MIRA." names a character without an action.
            if (re.match(r"\s*[.!?,;:]", after)
                    and re.search(r"\bof\s+$", before, re.IGNORECASE)):
                names.append(token)
            continue
        if not (token[0].isupper() and token[1:].islower()):
            continue
        # A title-case name is trusted where a shot introduces a person: at a
        # sentence or beat start, or in an "as/while/when" camera phrase
        # ("a wide shot as Mira lifts the key"). Elsewhere "A red Ferrari" or
        # "A dog named Rex" would put an object or a pet's name in the cast;
        # screen characters are otherwise written in caps.
        anchored = not before.strip() or bool(re.search(
            r"(?:[.!?:\-\u2013\u2014]\s+|\b(?:as|while|when)\s+)$",
            before, re.IGNORECASE,
        ))
        if not anchored:
            continue
        if verb_after:
            names.append(token)
    return names


def _named_character_lead(text):
    """The shot's lead proper name, or "" when the shot names nobody."""
    names = _named_character_names(text)
    return names[0] if names else ""


def _action_target(window):
    """The person, camera or thing an action in ``window`` is aimed at.

    Only direction phrases count: "turns toward the man", "looks at her",
    "walks to the car", "faces the camera", "toward each other". A possessive
    left/right ("turns to her left") is a heading, not a person.
    """
    low = str(window or "").lower()
    if re.search(r"\b(each other|one another)\b", low):
        return {"kind": "each_other"}
    patterns = (
        r"\b(?:toward|towards|to|at|into)\s+"
        r"(?:(?:the|a|an|his|her|their|its)\s+)?([^.;,]{1,42})",
        r"\b(?:faces?|facing)\s+"
        r"(?:(?:the|a|an|his|her|their|its)\s+)?([^.;,]{1,42})",
        r"\bfollow(?:s|ed|ing)?\s+"
        r"(?:(?:the|a|an|his|her|their|its)\s+)?([^.;,]{1,42})",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, low):
            phrase = match.group(1).strip()
            if re.search(r"\b(?:her|his|their|my|your)\s+(?:left|right)\b", phrase):
                continue
            if re.match(r"^(?:the\s+)?(?:camera|viewer|lens|us)\b", phrase):
                return {"kind": "camera"}
            label = _character_target_label(phrase)
            if label:
                return {"kind": "character", "label": label, "phrase": phrase}
            label = _prop_target_label(phrase)
            if label:
                return {"kind": "prop", "label": label, "phrase": phrase}
            for word in re.findall(r"[a-z]+", phrase):
                family = _TARGET_PRONOUNS.get(word)
                if family:
                    return {"kind": "pronoun", "family": family,
                            "phrase": phrase, "at": match.start()}
    return None


def _set_action_yaw(actor, yaw, minimum=0.5):
    """Turn every late key of a path toward a heading without moving it."""
    for waypoint in actor.get("path") or []:
        if float(waypoint.get("time") or 0.0) >= minimum:
            waypoint["yaw"] = round(float(yaw), 3)


def _target_mark(obj, at=0.65):
    mark = obj.get("pos") or [0.0, 0.0, 0.0]
    if obj.get("path"):
        try:
            evaluated = _eval_object_transform(obj, at)[0]
            mark = [float(evaluated[0]), float(evaluated[1]), float(evaluated[2])]
        except Exception:
            pass
    return mark


def _walk_to_character(actor, target):
    """Send a walk's late keys to the target's near face, then turn in."""
    path = actor.get("path") or []
    if not path:
        return
    actor_mark = path[0].get("pos") or actor.get("pos") or [0.0, 0.0, 0.0]
    target_mark = _target_mark(target, 0.75)
    dx = float(actor_mark[0]) - float(target_mark[0])
    dz = float(actor_mark[2]) - float(target_mark[2])
    distance = math.hypot(dx, dz)
    reach = _object_radius(actor) + _object_radius(target) + 0.30
    if distance <= max(0.1, reach):
        end_x, end_z = float(actor_mark[0]), float(actor_mark[2])
    else:
        end_x = float(target_mark[0]) + dx / distance * reach
        end_z = float(target_mark[2]) + dz / distance * reach
    yaw = round(_facing_yaw(
        float(target_mark[0]) - end_x, float(target_mark[2]) - end_z,
    ), 3)
    for waypoint in path:
        if float(waypoint.get("time") or 0.0) >= 0.5:
            waypoint["pos"] = [
                round(end_x, 3), waypoint["pos"][1], round(end_z, 3),
            ]
            waypoint["yaw"] = yaw
    actor["pos_end"] = list(path[-1]["pos"])


def _apply_character_targets(objects):
    """Aim turns, looks and walks at the character or camera they name."""
    cast = list(objects)
    for actor in cast:
        window = actor.get("_action") or ""
        if not window:
            continue
        if (re.search(r"\b(?:turns?|turning|faces?|facing)\s+away\b",
                      window, re.IGNORECASE)
                or re.search(
                    r"\b(?:turns?|turning|faces?|facing)\s+back\b"
                    r"(?!\s+(?:toward|towards|to|at))",
                    window, re.IGNORECASE,
                )):
            _set_action_yaw(actor, math.pi)
            actor.pop("_destination", None)
            actor.pop("_face_prop", None)
            continue
        target = _action_target(window)
        if target is None:
            continue
        kind = target.get("kind")
        if kind == "camera":
            _set_action_yaw(actor, 0.0)
            actor.pop("_destination", None)
            actor.pop("_face_prop", None)
            continue
        if kind == "each_other":
            # Two women turning toward each other face one another, not a
            # nearer man in the same shot.
            same = [
                other for other in cast
                if other is not actor and other.get("label") == actor.get("label")
            ]
            candidates = same or [other for other in cast if other is not actor]
        elif kind == "character":
            candidates = [
                other for other in cast
                if other is not actor and other.get("label") == target.get("label")
            ]
        elif kind == "pronoun":
            family = target.get("family")
            candidates = [
                other for other in cast
                if other is not actor
                and family in _character_pronouns(other.get("label") or "")
            ]
        elif kind == "prop":
            # A prop is placed later; remember the heading/aim now. A walk
            # gets the destination pass, a look or turn only faces it.
            if actor.get("_travels"):
                actor["_destination"] = target.get("label")
            else:
                actor["_face_prop"] = target.get("label")
            continue
        else:
            continue
        if not candidates:
            continue
        actor_mark = actor.get("pos") or [0.0, 0.0, 0.0]
        target_obj = min(
            candidates,
            key=lambda other: math.hypot(
                float((other.get("pos") or [0.0, 0.0, 0.0])[0])
                - float(actor_mark[0]),
                float((other.get("pos") or [0.0, 0.0, 0.0])[2])
                - float(actor_mark[2]),
            ),
        )
        if actor.get("_travels"):
            _walk_to_character(actor, target_obj)
        else:
            mark = _target_mark(target_obj, 0.65)
            _set_action_yaw(actor, _facing_yaw(
                float(mark[0]) - float(actor_mark[0]),
                float(mark[2]) - float(actor_mark[2]),
            ))
        actor.pop("_destination", None)
        actor.pop("_face_prop", None)


def _prop_mentions(text):
    mentions = []
    for pattern, label, _kind, _scale, _color in _PROP_LEXICON:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if _mention_is_negated(text, match):
                continue
            mentions.append((match.start(), match.end(), label))
    mentions.sort(key=lambda item: item[0])
    return mentions


def _separate_prop_target(actor, text, groups):
    """A prop named outside the actor's own sentence gives the beat its mark.

    Only when the actor's own clause names no destination or direction: "A
    woman walks. A red car waits." walks her to the car, while "A woman walks
    left. A red car waits." keeps left. A prop in a sentence about another
    character is not borrowed, so a supporting actor's car stays theirs.
    """
    window = actor.get("_action") or ""
    if not (_TRAVEL_VERBS.search(window) or _TURN_VERBS.search(window)
            or _LOOK_VERBS.search(window)):
        return None
    if re.search(r"\b(left|right|away|back(?:wards)?)\b", window):
        return None
    if _action_target(window) is not None:
        return None
    mention = int(actor.get("_mention") or 0)
    own_start, own_end = _sentence_bounds(text, mention)
    group = actor.get("_group")
    best = None
    for start, end, label in _prop_mentions(text):
        if own_start <= start < own_end:
            continue
        if label in _PROP_TABLETOP:
            continue
        sentence_start, sentence_end = _sentence_bounds(text, start)
        sentence = text[sentence_start:sentence_end]
        first = _first_character_group(sentence, groups)
        if first is not None and first is not group:
            continue
        distance = min(abs(start - mention), abs(end - mention))
        if best is None or distance < best[0]:
            best = (distance, label)
    return best[1] if best else None


def _apply_prop_facing(objects):
    """Aim a turn or look at the prop a later sentence named."""
    for actor in objects:
        label = actor.pop("_face_prop", None)
        if not label:
            continue
        target = next((obj for obj in objects if obj.get("label") == label), None)
        if target is None:
            continue
        actor_mark = actor.get("pos") or [0.0, 0.0, 0.0]
        target_mark = target.get("pos") or [0.0, 0.0, 0.0]
        _set_action_yaw(actor, _facing_yaw(
            float(target_mark[0]) - float(actor_mark[0]),
            float(target_mark[2]) - float(actor_mark[2]),
        ))


_MOVES = (
    (r"\b(push(?:es|ing)? in|push-in|doll(?:y|ies|ying) in|moves? toward|approaches?)\b", "push"),
    (r"\b(pull(?:s|ing)? out|pull-out|doll(?:y|ies|ying) out|pulls? away|moves? backward)\b", "pull"),
    (r"\b(trucks?|tracks?|tracking) left\b", "truck_left"),
    (r"\b(trucks?|tracks?|tracking) right\b", "truck_right"),
    (r"\b(slides?|drifts?) left\b", "truck_left"),
    (r"\b(slides?|drifts?) right\b", "truck_right"),
    (r"\b(pedestals? up|cranes? up|rises?|rising)\b", "ped_up"),
    (r"\b(pedestals? down|cranes? down|descends?)\b", "ped_down"),
    (r"\b((?:whip\s+)?pan(?:s|ning)? left)\b", "pan_left"),
    (r"\b((?:whip\s+)?pan(?:s|ning)? right)\b", "pan_right"),
    (r"\b(tilt(?:s|ing)? up)\b", "tilt_up"),
    (r"\b(tilt(?:s|ing)? down|tilts? gently down)\b", "tilt_down"),
    (r"\b(zoom(?:s|ing)? in)\b", "zoom_in"),
    (r"\b(zoom(?:s|ing)? out)\b", "zoom_out"),
)


def _clause_camera_moves(clause):
    """The camera moves one clause names, in a fixed order."""
    moves = []
    for pattern, move in _MOVES:
        if move not in moves and re.search(pattern, clause):
            moves.append(move)
    if re.search(r"\b(arc|arcs|arcs? around|orbit|orbits|circl(?:e|es|ing))\b", clause):
        moves.append("arc")
    if re.search(
        r"\b(tracking shot|tracking camera|follows? (?:the|her|him|them|it|subject"
        r"|actor|action)|following (?:the|her|him|them|subject|actor)|camera follows?)\b",
        clause,
    ):
        moves.append("follow")
    return moves


def _camera_segments(focus, text):
    """The camera phrase split into beats, in the order the shot names them.

    Bracket tags are one beat each, as the attached previz node reads them.
    Without tags the camera phrase splits on commas and "then", so "push in,
    then truck right" becomes two keys instead of one blended end pose. A
    clause with no camera move joins the beat before it, so framing words do
    not create empty beats.
    """
    tags = [tag.lower() for tag in re.findall(r"\[([^\]]{1,48})\]", text)]
    beats = []
    for tag in tags:
        moves = _clause_camera_moves(tag)
        if moves:
            beats.append(moves)
    if beats:
        return beats
    source = str(focus or "").lower()
    for part in re.split(r"\s*(?:,|;|\bthen\b|\band then\b)\s*", source):
        moves = _clause_camera_moves(part)
        if not moves:
            continue
        if beats and set(moves) <= set(beats[-1]):
            continue
        beats.append(moves)
    if beats:
        return beats
    moves = _clause_camera_moves(source)
    return [moves] if moves else []


def _camera_beat_times(beats, duration, count):
    """The camera key times, placed on the shot's own story beats.

    The camera phrase gives the moves; the beat line gives the moments. A
    move ends on a beat the actor also plays, instead of on an equal slice of
    the shot. When there are more moves than beats, the extra moves fill the
    space after the last beat up to the end. No timed beats returns no marks,
    so the camera keeps its equal slices.
    """
    if count < 1:
        return []
    marks = sorted({
        beat["time"] for beat in _timed_beats(beats, duration)
        if 0.0 < beat["time"] < 1.0
    })
    if not marks:
        return []
    ends = marks[-count:] if len(marks) >= count else list(marks)
    if len(ends) < count:
        base = ends[-1]
        extra = count - len(ends)
        ends.extend(
            round(base + (1.0 - base) * step / float(extra), 4)
            for step in range(1, extra + 1)
        )
    return ends


_SEAT_WORD_LABELS = {
    "sofa": "Sofa", "couch": "Sofa", "chair": "Chair", "stool": "Stool",
    "bench": "Bench", "bed": "Bed", "throne": "Throne",
}
_SEAT_LABELS = tuple(sorted(set(_SEAT_WORD_LABELS.values())))
_SEAT_ACTION_RE = re.compile(
    r"\b(sofa|couch|chair|stool|bench|bed|throne)\b", re.IGNORECASE,
)


def _seat_front(seat, offset=0.0):
    """The mark on a seat's front edge, at one of its seating offsets."""
    yaw = float(seat.get("yaw") or 0.0)
    front = _prop_depth_reach(seat) * 0.55
    return (
        float(seat["pos"][0]) + math.sin(yaw) * front + offset,
        float(seat["pos"][2]) + math.cos(yaw) * front,
    )


def _seat_actor(actor, seat, offset=0.0):
    """Put an actor's seated keys on a seat's front edge.

    A stand key that follows a seated key is the get-up, so it stays on the
    seat line too. Returns whether any key moved.
    """
    path = actor.get("path")
    if not isinstance(path, list) or not path:
        return False
    x, z = _seat_front(seat, offset)
    moved = False
    for key in path:
        pose = _pose_name(key.get("pose"))
        if pose not in ("sit", "lie") and not key.get("_getup"):
            # A stand beat is its own mark. Only the get-up key that ends a
            # seated clause belongs on the seat line.
            continue
        key["pos"][0] = round(x, 3)
        key["pos"][2] = round(z, 3)
        if pose == "lie":
            key["pos"][1] = round(
                float(seat["pos"][1]) + float(seat["scale"][1]) * 0.55, 3,
            )
        moved = True
    if moved:
        actor["pos"] = list(path[0]["pos"])
        actor["yaw"] = float(path[0].get("yaw") or 0.0)
        actor["pitch"] = float(path[0].get("pitch") or 0.0)
    return moved


def _seat_actors(actors, placed, text=""):
    """Put a seated actor on the seat its own clause names.

    "JACK sits on the couch" used to leave Jack standing beside a sofa that
    was pushed behind him. The seat is already staged, so this pass moves the
    seated keys onto the seat's front edge and leaves a walk into the seat
    alone. The seated silhouette is drawn from the key's pose, so the body,
    not only the mark, reads as sitting.
    """
    seats = [
        obj for obj in placed
        if str(obj.get("label") or "") in _SEAT_LABELS
    ]
    if not seats:
        return
    claimed = {}
    for actor in actors:
        path = actor.get("path")
        if not isinstance(path, list) or not path:
            continue
        poses = {_pose_name(key.get("pose")) for key in path}
        if not poses & {"sit", "lie"}:
            continue
        action = str(actor.get("_action") or "")
        match = _SEAT_ACTION_RE.search(action)
        if not match:
            # "Sits on the floor" is not a seat: only the seat the clause
            # names moves the body. A chair elsewhere in the set is not it.
            continue
        label = _SEAT_WORD_LABELS.get(match.group(1).lower())
        seat = next(
            (obj for obj in seats if obj.get("label") == label), None,
        )
        if seat is None:
            continue
        # Two actors can share a sofa; a chair seats one. The offset keeps a
        # pair from occupying the same mark.
        count = claimed.get(id(seat), 0)
        claimed[id(seat)] = count + 1
        offset = 0.0
        if seat.get("label") in ("Sofa", "Bench", "Bed"):
            offset = (0.0, 0.55, -0.55)[count % 3]
        _seat_actor(actor, seat, offset)


def _screen_actor_names(text, actors):
    """The staged characters a shot's own words put on a screen.

    The relation can sit in the action ("CLOWN dances on the TV screen") or in
    a continuity note ("TV displaying CLOWN"). Only a character already
    staged from the action is returned, so a continuity note can anchor a
    body but can never add one.
    """
    low = _without_quoted_speech(str(text or ""))
    names = []
    for actor in actors:
        label = str(actor.get("label") or actor.get("name") or "").strip()
        if not label:
            continue
        name = re.escape(label)
        shown = re.search(
            r"\b(?:tv|television|monitor|screen)\b[^.;]{0,50}"
            r"\b(?:displays?|displaying|shows?|showing|plays?|playing"
            r"|broadcasts?|broadcasting)\b[^.;]{0,40}\b%s\b" % name,
            low, re.IGNORECASE,
        )
        on_screen = re.search(
            r"\b%s\b[^.;]{0,40}\b(?:on|inside|in|across|through|from)\s+"
            r"(?:the\s+|a\s+)?(?:tv|television|screen|monitor|display)\b" % name,
            low, re.IGNORECASE,
        )
        if shown or on_screen:
            names.append(label)
    return names


def _screen_anchor_body(actor, screen):
    """Move one actor's path onto the face of a screen, at glass scale."""
    path = actor.get("path")
    if not isinstance(path, list) or not path:
        return False
    width = float(screen["scale"][0])
    height = float(screen["scale"][1])
    figure = max(0.30, height * 0.62)
    yaw = float(screen.get("yaw") or 0.0)
    # The face of the set's glass: half its depth plus a small offset, so the
    # figure is in front of the screen instead of hidden inside its box.
    face = _prop_depth_reach(screen) + 0.04
    x = float(screen["pos"][0]) + math.sin(yaw) * face
    z = float(screen["pos"][2]) + math.cos(yaw) * face
    floor = float(screen["pos"][1]) + height * 0.20
    anchor_x = float(actor.get("pos", [0.0, 0.0, 0.0])[0])
    anchor_z = float(actor.get("pos", [0.0, 0.0, 0.0])[2])
    for key in path:
        key["pos"] = [
            round(x + (float(key["pos"][0]) - anchor_x) * 0.30, 3),
            round(floor + float(key["pos"][1]) * 0.30, 3),
            round(z + (float(key["pos"][2]) - anchor_z) * 0.30, 3),
        ]
        key["yaw"] = 0.0
        key["pitch"] = 0.0
    actor["scale"] = [
        round(max(0.15, width * 0.20), 3),
        round(figure, 3),
        round(max(0.15, width * 0.14), 3),
    ]
    actor["pos"] = list(path[0]["pos"])
    actor["yaw"] = 0.0
    actor["pitch"] = 0.0
    actor["pose"] = path[0].get("pose") or actor.get("pose") or "stand"
    actor.pop("_destination", None)
    actor.pop("_face_prop", None)
    return True


def _anchor_screen_actors(actors, placed, text=""):
    """Draw a screen character on the screen, not in the room.

    A media shot's body comes from the same text as the screen: "TV displaying
    CLOWN" puts the clown on the glass at television scale. Without this pass
    the actor stood on the floor beside the set, which reads as a person in
    the room instead of a picture on the screen.
    """
    screens = [
        obj for obj in placed
        if str(obj.get("label") or "") in ("Screen", "Laptop")
    ]
    if not screens:
        return
    names = _screen_actor_names(text, actors)
    if not names:
        return
    for actor in actors:
        label = str(actor.get("label") or actor.get("name") or "")
        if label in names:
            _screen_anchor_body(actor, screens[0])


def _object_mark_at(obj, norm_t):
    """An object's position at a normalized time, from its own path."""
    pos = list(obj.get("pos") or [0.0, 0.0, 0.0])
    path = obj.get("path")
    if not isinstance(path, list) or not path:
        return pos
    keys = [key for key in path if isinstance(key, dict) and "pos" in key]
    if not keys:
        return pos
    keys.sort(key=lambda key: float(key.get("time") or 0.0))
    if len(keys) == 1:
        return list(keys[0]["pos"])
    t = min(max(float(norm_t), 0.0), 1.0)
    for index in range(len(keys) - 1):
        start, end = keys[index], keys[index + 1]
        start_t = float(start.get("time") or 0.0)
        end_t = float(end.get("time") or 0.0)
        if start_t <= t <= end_t:
            span = end_t - start_t
            local = 0.0 if span <= 1e-6 else (t - start_t) / span
            return [
                float(start["pos"][axis])
                + (float(end["pos"][axis]) - float(start["pos"][axis])) * local
                for axis in range(3)
            ]
    return list(keys[-1]["pos"])


#: A place phrase after a character's name. When the phrase is not a media
#: noun, the shot's own words put the body somewhere in the room, so the
#: previous shot's screen cannot claim it.
_PLACE_PREP_RE = re.compile(
    r"\b(?:on|onto|in|inside|at|beside|besides|by|near|next\s+to"
    r"|in\s+front\s+of|behind|across|under|over)\s+"
    r"(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+|its\s+)?([a-z]+)"
)
#: Place nouns that mean the glass, not the floor. "CLOWN stands in the
#: doorway" is a room mark; "CLOWN dances on the screen" is not.
_MEDIA_PLACE_WORDS = {
    "tv", "television", "screen", "monitor", "display", "video", "film",
    "footage", "broadcast", "feed",
}


_HEADING_PREFIX_RE = re.compile(
    r"^(?:INT\.?|EXT\.?|EST\.?|I\s*/\s*E|INT\.?\s*/\s*EXT\.?)[.\s]*",
    re.IGNORECASE,
)


def _shot_location(heading):
    """The place a scene heading names, without INT/EXT or the time of day."""
    text = " ".join(str(heading or "").split())
    if not text:
        return ""
    text = _HEADING_PREFIX_RE.sub("", text)
    text = re.split(r"\s+[-\u2013\u2014]\s+", text, maxsplit=1)[0]
    return text.strip(" .").casefold()


def _same_location(heading, previous_heading):
    """Whether two shot headings name the same place.

    A missing heading cannot prove a cut, so the previous end state stays
    usable. A different place is a new set: the previous shot's screen or
    seat never follows an actor through it.
    """
    current = _shot_location(heading)
    previous = _shot_location(previous_heading)
    return not current or not previous or current == previous


def _previous_objects(previous):
    """The object list of a previous Blocking scene or record."""
    scene = previous
    if isinstance(previous, dict) and isinstance(previous.get("scene"), dict):
        scene = previous["scene"]
    objects = scene.get("objects") if isinstance(scene, dict) else None
    return objects if isinstance(objects, list) else []


def _previous_screen_state(previous):
    """The screen a scene ends on, and the characters drawn on it.

    ``previous`` is the previous shot's Blocking scene, or its record. The
    body check is the one ``_screen_anchor_body`` creates: the last mark sits
    on the glass and the figure is shorter than the screen itself.
    """
    objects = _previous_objects(previous)
    if not objects:
        return None, []
    screens = [
        obj for obj in objects
        if isinstance(obj, dict)
        and str(obj.get("label") or "") in ("Screen", "Laptop")
    ]
    if not screens:
        return None, []
    screen = screens[0]
    try:
        width = float(screen["scale"][0])
        height = float(screen["scale"][1])
        depth = float(screen["scale"][2])
        origin = [float(value) for value in screen["pos"][:3]]
    except (KeyError, TypeError, ValueError, IndexError):
        return None, []
    names = []
    for actor in objects:
        if not isinstance(actor, dict):
            continue
        if str(actor.get("kind") or "") not in ("character", "quadruped"):
            continue
        label = str(actor.get("label") or actor.get("name") or "").strip()
        if not label:
            continue
        try:
            body = float((actor.get("scale") or [1.0, 1.75, 1.0])[1])
        except (TypeError, ValueError, IndexError):
            continue
        if body >= height * 0.9:
            continue
        mark = _object_mark_at(actor, 1.0)
        if abs(float(mark[0]) - origin[0]) > width * 0.5 + 0.5:
            continue
        if abs(float(mark[2]) - origin[2]) > depth * 0.5 + 0.5:
            continue
        if float(mark[1]) > origin[1] + height:
            continue
        names.append(label)
    return screen, names


def _restaged_in_room(text, actor):
    """Whether the shot's own words put a character somewhere in the room.

    A place phrase that is not a screen ("in the doorway", "on the couch")
    is the shot's own staging, so the previous shot's screen does not keep the
    body. A media phrase ("on the screen") is not a room mark.
    """
    label = str(actor.get("label") or "").strip().lower()
    if not label:
        return False
    low = str(text or "").lower()
    for match in re.finditer(r"(?<!\w)%s(?!\w)" % re.escape(label), low):
        window = low[match.end():match.end() + 60]
        for place in _PLACE_PREP_RE.finditer(window):
            if place.group(1) not in _MEDIA_PLACE_WORDS:
                return True
    return False


#: End poses the next shot inherits when its own line does not restate them.
_CARRIED_POSES = ("sit", "kneel", "crouch", "lie", "walk", "run")


def _previous_actor_state(previous):
    """What each character's body and mark are at the end of a scene.

    Returns a map from label to the last pose, the last moving direction and
    the seat the body sits on. The next shot reads this when its own line has
    no pose or movement verb for that character.
    """
    objects = _previous_objects(previous)
    seats = [
        obj for obj in objects
        if isinstance(obj, dict)
        and str(obj.get("label") or "") in _SEAT_LABELS
    ]
    states = {}
    for actor in objects:
        if not isinstance(actor, dict):
            continue
        if str(actor.get("kind") or "") not in ("character", "quadruped"):
            continue
        label = str(actor.get("label") or actor.get("name") or "").strip()
        if not label:
            continue
        path = actor.get("path")
        keys = sorted(
            (key for key in (path if isinstance(path, list) else [])
             if isinstance(key, dict) and key.get("pos")),
            key=lambda key: float(key.get("time") or 0.0),
        )
        pose = _pose_name(
            (keys[-1].get("pose") if keys else "") or actor.get("pose")
        ) or "stand"
        mark = _object_mark_at(actor, 1.0)
        direction = None
        for index in range(len(keys) - 1, 0, -1):
            dx = float(keys[index]["pos"][0]) - float(keys[index - 1]["pos"][0])
            dz = float(keys[index]["pos"][2]) - float(keys[index - 1]["pos"][2])
            length = math.hypot(dx, dz)
            if length > 0.05:
                direction = (dx / length, dz / length)
                break
        seat = None
        if pose in ("sit", "lie"):
            for candidate in seats:
                x, z = _seat_front(candidate)
                if (abs(float(mark[0]) - x) <= 0.7
                        and abs(float(mark[2]) - z) <= 0.7):
                    seat = candidate
                    break
        states[label] = {
            "pose": pose,
            "seat": seat,
            "direction": direction or (0.0, -1.0),
            "pos": [round(float(value), 3) for value in mark[:3]],
        }
    return states


def _continuity_prop(prop):
    """A copy of a previous shot's prop, for a shot that does not restage it."""
    label = str(prop.get("label") or "Prop")
    entry = {
        key: prop.get(key) for key in
        ("kind", "pos", "yaw", "pitch", "scale", "color", "label")
        if key in prop
    }
    entry["name"] = label
    entry["kind"] = entry.get("kind") or "box"
    entry["pos"] = list(entry.get("pos") or [0.0, 0.0, 0.0])
    entry["scale"] = list(entry.get("scale") or [1.0, 1.0, 1.0])
    entry["yaw"] = float(entry.get("yaw") or 0.0)
    entry["pitch"] = float(entry.get("pitch") or 0.0)
    entry["color"] = entry.get("color") or "#4ea8de"
    entry["label"] = label
    return entry


def _add_continuity_prop(objects, prop):
    """Add a previous shot's prop under a name this scene does not use."""
    entry = _continuity_prop(prop)
    taken = {str(obj.get("name") or "") for obj in objects}
    label = str(entry.get("label") or "Prop")
    number = 1
    while "%s_%d" % (label, number) in taken:
        number += 1
    entry["name"] = "%s_%d" % (label, number)
    objects.append(entry)
    return entry


def _continuity_seat(actor, placed, previous_seat, action=None):
    """The seat a carried seated body lands on, adding the old one if needed."""
    action = str(
        action if action is not None else (actor.get("_action") or "")
    )
    match = _SEAT_ACTION_RE.search(action)
    staged = [
        obj for obj in placed
        if str(obj.get("label") or "") in _SEAT_LABELS
    ]
    if match:
        label = _SEAT_WORD_LABELS.get(match.group(1).lower())
        named = next((obj for obj in staged if obj.get("label") == label), None)
        if named is not None:
            return named
    if previous_seat is not None:
        same = next((
            obj for obj in staged
            if obj.get("label") == previous_seat.get("label")
        ), None)
        if same is not None:
            return same
        return _add_continuity_prop(placed, previous_seat)
    # A body the previous shot left on the floor keeps the floor, even when
    # another seat happens to be in this room.
    return None


def _carry_walk(actor, pose, direction):
    """Keep a walking body moving, and keep any turn or look it names.

    The carried walk faces the way it moves. A turn or look in the new line
    is read as an offset from the body's own opening facing, so the head
    direction changes instead of resetting to the old walk heading.
    """
    step = 3.4 if pose == "run" else 2.2
    path = actor.get("path")
    keys = sorted(
        (key for key in (path if isinstance(path, list) else [])
         if isinstance(key, dict) and key.get("pos")),
        key=lambda key: float(key.get("time") or 0.0),
    )
    start = list(
        actor.get("pos")
        or (keys[0].get("pos") if keys else [0.0, 0.0, 0.0])
    )
    start = [round(float(value), 3) for value in start]
    base_yaw = round(_facing_yaw(direction[0], direction[1]), 3)
    start_yaw = float(keys[0].get("yaw") or 0.0) if keys else 0.0
    start_pitch = float(keys[0].get("pitch") or 0.0) if keys else 0.0
    end = [
        round(float(start[0]) + float(direction[0]) * step, 3),
        float(start[1]),
        round(float(start[2]) + float(direction[1]) * step, 3),
    ]
    # One key per moment of the new line that changes the facing or the pitch.
    marks = {}
    for key in keys[1:]:
        time = min(1.0, max(0.0, float(key.get("time") or 0.0)))
        if time <= 0.0:
            continue
        yaw = float(key.get("yaw") or 0.0)
        pitch = float(key.get("pitch") or 0.0)
        if abs(yaw - start_yaw) < 0.1 and abs(pitch - start_pitch) < 0.1:
            # The default weight sway is not a turn or a look.
            continue
        marks[round(time, 4)] = (
            base_yaw + (yaw - start_yaw), pitch - start_pitch,
        )
    walk_keys = [{
        "time": 0.0, "pos": list(start), "yaw": base_yaw,
        "pitch": round(start_pitch, 3), "pose": pose,
    }]
    for time in sorted(marks):
        if time >= 1.0:
            continue
        yaw, pitch = marks[time]
        walk_keys.append({
            "time": round(time, 3),
            "pos": [
                round(float(start[axis]) + (float(end[axis]) - float(start[axis])) * time, 3)
                for axis in range(3)
            ],
            "yaw": round(yaw, 3), "pitch": round(pitch, 3), "pose": pose,
        })
    last = marks[max(marks)] if marks else (base_yaw, start_pitch)
    walk_keys.append({
        "time": 1.0, "pos": end, "yaw": round(last[0], 3),
        "pitch": round(last[1], 3), "pose": pose,
    })
    actor["path"] = walk_keys
    actor["pos"] = list(walk_keys[0]["pos"])
    actor["yaw"] = walk_keys[0]["yaw"]
    actor["pitch"] = walk_keys[0]["pitch"]
    actor["pose"] = pose
    actor["_travels"] = True


def _actor_action_window(text, actor, cast=None):
    """The shot clauses that say what one staged actor does.

    The offline builder stores this window on its actors. A text-model scene
    has no such field, so the same window is rebuilt from the shot text and
    the actor's label before the continuity check reads it.
    """
    low = _without_quoted_speech(_strip_continuity_notes(str(text or ""))).lower()
    label = str(actor.get("label") or actor.get("name") or "").strip().lower()
    if not label:
        return ""
    groups = _character_groups(low, cast=cast)
    for group in groups:
        if str(group.get("label") or "").strip().lower() != label:
            continue
        positions = group.get("positions") or []
        if positions:
            return _action_window(
                low, positions[0], group=group, groups=groups,
            )
    match = re.search(r"(?<!\w)%s(?!\w)" % re.escape(label), low)
    if match is None:
        return ""
    start, end = _sentence_bounds(low, match.start())
    return low[start:end]


#: Words that move a body down to the floor. A mention of the floor alone is
#: scenery ("mushrooms on the forest floor below"), not a landing.
_DESCENT_TO_FLOOR_RE = re.compile(
    r"\b(?:lands?|landed|landing|drops?|dropped|dropping|falls?|fell|falling"
    r"|descends?|descended|descending|climbs?\s+down|steps?\s+down"
    r"|jumps?\s+(?:down|off)|leaps?\s+(?:down|off)|gets?\s+down"
    r"|comes?\s+down|goes?\s+down|down\s+to\s+(?:the\s+)?(?:\w+\s+)?(?:floor|ground)"
    r"|to\s+the\s+(?:\w+\s+)?(?:floor|ground))\b",
    re.IGNORECASE,
)

_NUMBER_WORD_VALUES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90, "hundred": 100,
}

_HEIGHT_ABOVE_FLOOR_RE = re.compile(
    r"\b(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten"
    r"|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen"
    r"|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
    r"|hundred)\s*(feet|foot|ft|meters?|metres?|m)\s+"
    r"(?:above|over)\s+(?:the\s+)?(?:\w+\s+)?(?:floor|ground)\b",
    re.IGNORECASE,
)


def _height_above_floor(text):
    """The stated height above the floor in metres, or None."""
    match = _HEIGHT_ABOVE_FLOOR_RE.search(str(text or ""))
    if match is None:
        return None
    raw = match.group(1).lower()
    value = float(raw) if raw[0].isdigit() else float(_NUMBER_WORD_VALUES.get(raw, 0))
    unit = match.group(2).lower()
    return round(value * (0.3048 if unit in ("feet", "foot", "ft") else 1.0), 2)


def _actor_descends(actor, text="", cast=None):
    """Whether the shot's own action brings this actor down to the floor."""
    action = str(actor.get("_action") or "")
    if not action:
        action = _actor_action_window(text, actor, cast)
    return bool(_DESCENT_TO_FLOOR_RE.search(action or str(text or "")))


def _shift_actor_elevation(actor, delta):
    """Move one actor and every key of its path up or down by delta."""
    if abs(float(delta)) < 1e-6:
        return False
    pos = actor.get("pos")
    if not isinstance(pos, list) or len(pos) < 3:
        return False
    pos[1] = round(float(pos[1] or 0.0) + float(delta), 3)
    for key in actor.get("path") or []:
        if isinstance(key, dict) and isinstance(key.get("pos"), list) and len(key["pos"]) >= 3:
            key["pos"][1] = round(float(key["pos"][1] or 0.0) + float(delta), 3)
    return True


def _carry_actor_elevation(objects, text="", previous=None, heading="",
                            previous_heading="", cast=None, camera_keys=None):
    """Keep an actor at the height the last shot left them, unless they descend.

    A shot that only says "stops" or "looks down" does not drop a body from
    its branch. When the new shot does not state its own height and its own
    action does not land or descend, the actor keeps the previous shot's end
    elevation; a low camera key rises with them so the frame still holds the
    subject. A new place or a stated height wins.
    """
    if not _same_location(heading, previous_heading):
        return False
    if _height_above_floor(text) is not None:
        return False
    states = _previous_actor_state(previous)
    if not states:
        return False
    folded = {key.casefold(): value for key, value in states.items()}
    changed = False
    for actor in objects or []:
        if not isinstance(actor, dict):
            continue
        if str(actor.get("kind") or "") not in ("character", "quadruped"):
            continue
        label = str(actor.get("label") or actor.get("name") or "").strip()
        state = states.get(label) or folded.get(label.casefold())
        if not state:
            continue
        try:
            previous_y = float((state.get("pos") or [0.0, 0.0, 0.0])[1] or 0.0)
            current_y = float((actor.get("pos") or [0.0, 0.0, 0.0])[1] or 0.0)
        except (TypeError, ValueError, IndexError):
            continue
        if previous_y <= 0.5 or _actor_descends(actor, text, cast):
            continue
        delta = previous_y - current_y
        if abs(delta) <= 0.05:
            continue
        if not _shift_actor_elevation(actor, delta):
            continue
        if isinstance(camera_keys, list) and current_y < 0.5:
            for key in camera_keys:
                if (isinstance(key, dict) and isinstance(key.get("pos"), list)
                        and len(key["pos"]) >= 3):
                    key["pos"][1] = round(float(key["pos"][1] or 0.0) + delta, 3)
        changed = True
    return changed


def _actor_path_span(actor):
    """The start and end marks of an actor's path, or its single mark."""
    pos = actor.get("pos") if isinstance(actor.get("pos"), list) else [0.0, 0.0, 0.0]
    points = []
    for key in actor.get("path") or []:
        if isinstance(key, dict) and isinstance(key.get("pos"), list) and len(key["pos"]) >= 3:
            points.append([float(value or 0.0) for value in key["pos"][:3]])
    if not points:
        points = [[float(value or 0.0) for value in (list(pos) + [0.0, 0.0, 0.0])[:3]]]
    return points[0], points[-1]


def _support_under(objects, actor, feet, include_hidden=False):
    """The branch or platform whose top is at one actor's feet, if any."""
    try:
        pos = actor.get("pos") or [0.0, 0.0, 0.0]
        feet = float(feet)
    except (TypeError, ValueError, IndexError):
        return None
    for obj in objects or []:
        if obj is actor or not isinstance(obj, dict):
            continue
        if obj.get("hidden") and not include_hidden:
            continue
        if str(obj.get("kind") or "") in ("character", "quadruped"):
            continue
        label = str(obj.get("label") or obj.get("name") or "")
        if not re.search(r"\b(branch|bough|limb|perch|platform|ledge)\b", label, re.I):
            continue
        try:
            top = float(obj["pos"][1]) + float((obj.get("scale") or [1, 1, 1])[1])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if abs(top - feet) > 0.65:
            continue
        margin = max(_object_half_width(obj), _prop_depth_reach(obj)) + 0.9
        if (abs(float(pos[0]) - float(obj["pos"][0])) <= margin
                and abs(float(pos[2]) - float(obj["pos"][2])) <= margin):
            return obj
    return None


def _copy_scene_object(obj):
    """A deep copy of one scene object, safe to place in a new shot."""
    try:
        return json.loads(json.dumps(obj))
    except (TypeError, ValueError):
        return dict(obj)


def _carry_actor_support(objects, previous, text=""):
    """Keep the branch or platform the last shot stood the actor on.

    A shot that only says "stops" has no support word of its own. Copying the
    previous support keeps the actor on a bough instead of inventing a new
    platform, and ``_ensure_actor_supports`` then fits it to this path.
    """
    prev_objects = _previous_objects(previous)
    states = _previous_actor_state(previous)
    if not prev_objects or not states:
        return False
    folded = {key.casefold(): value for key, value in states.items()}
    changed = False
    for actor in objects or []:
        if not isinstance(actor, dict):
            continue
        if str(actor.get("kind") or "") not in ("character", "quadruped"):
            continue
        try:
            feet = float((actor.get("pos") or [0.0, 0.0, 0.0])[1] or 0.0)
        except (TypeError, ValueError, IndexError):
            continue
        if feet <= 1.0 or _support_under(objects, actor, feet) is not None:
            continue
        label = str(actor.get("label") or actor.get("name") or "").strip()
        state = states.get(label) or folded.get(label.casefold())
        if not state:
            continue
        try:
            prev_y = float((state.get("pos") or [0.0, 0.0, 0.0])[1] or 0.0)
        except (TypeError, ValueError, IndexError):
            continue
        if prev_y <= 1.0:
            continue
        prev_actor = next((
            obj for obj in prev_objects
            if isinstance(obj, dict)
            and str(obj.get("kind") or "") in ("character", "quadruped")
            and str(obj.get("label") or obj.get("name") or "").strip() == label
        ), None)
        support = _support_under(prev_objects, prev_actor, prev_y) if prev_actor else None
        if support is None:
            continue
        copied = _copy_scene_object(support)
        start, end = _actor_path_span(actor)
        dx = end[0] - start[0]
        dz = end[2] - start[2]
        span = math.hypot(dx, dz)
        try:
            height = max(0.2, float((copied.get("scale") or [1, 0.4, 1])[1]))
            old_x = max(0.2, float(copied["scale"][0]))
            old_z = max(0.2, float(copied["scale"][2]))
        except (KeyError, TypeError, ValueError, IndexError):
            height, old_x, old_z = 0.4, 1.4, 4.0
        copied["pos"] = [
            round((start[0] + end[0]) / 2.0, 2),
            round(max(0.0, feet - height), 2),
            round((start[2] + end[2]) / 2.0, 2),
        ]
        copied["scale"] = [
            round(old_x, 2), round(height, 2),
            round(max(old_z, span + 2.0), 2),
        ]
        copied["yaw"] = round(math.atan2(dx, dz), 4) if span > 0.1 else 0.0
        taken = {str(item.get("name") or "") for item in objects}
        base = str(copied.get("label") or "Support")
        number = 1
        while "%s_%d" % (base, number) in taken:
            number += 1
        copied["name"] = "%s_%d" % (base, number)
        objects.append(copied)
        changed = True
    return changed


def _carry_actor_props(objects, previous, text="", cast=None):
    """Keep a hand prop the last shot left in the actor's hand.

    A shot that says "stops and looks down" does not put the compass away.
    A prop near the previous actor and above the floor is copied to this
    actor's hand when this shot neither names nor stages it. A prop the shot
    names is left to its own staging, and a prop already at this actor's
    height is not duplicated.
    """
    prev_objects = _previous_objects(previous)
    states = _previous_actor_state(previous)
    if not prev_objects or not states:
        return False
    low = str(text or "").casefold()
    folded = {key.casefold(): value for key, value in states.items()}
    changed = False
    for actor in objects or []:
        if not isinstance(actor, dict):
            continue
        if str(actor.get("kind") or "") not in ("character", "quadruped"):
            continue
        label = str(actor.get("label") or actor.get("name") or "").strip()
        state = states.get(label) or folded.get(label.casefold())
        if not state:
            continue
        try:
            actor_y = float((actor.get("pos") or [0.0, 0.0, 0.0])[1] or 0.0)
            prev_pos = [float(value or 0.0) for value in (state.get("pos") or [0.0, 0.0, 0.0])[:3]]
        except (TypeError, ValueError, IndexError):
            continue
        for obj in prev_objects:
            if not isinstance(obj, dict) or obj.get("hidden"):
                continue
            if str(obj.get("kind") or "") in ("character", "quadruped"):
                continue
            label_obj = str(obj.get("label") or obj.get("name") or "")
            if re.search(r"\b(branch|bough|limb|perch|platform|ledge)\b", label_obj, re.I):
                continue
            try:
                obj_y = float((obj.get("pos") or [0.0, 0.0, 0.0])[1] or 0.0)
                obj_x = float(obj["pos"][0])
                obj_z = float(obj["pos"][2])
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            if obj_y <= 1.0:
                continue
            if math.hypot(obj_x - prev_pos[0], obj_z - prev_pos[2]) > 4.0:
                continue
            name = str(obj.get("prop") or label_obj).strip()
            if not name or name.casefold() in low:
                continue
            if any(
                _object_matches_prop_name(item, name)
                and abs(float((item.get("pos") or [0, 0, 0])[1] or 0.0) - actor_y) <= 2.0
                for item in objects if isinstance(item, dict)
            ):
                continue
            copied = _copy_scene_object(obj)
            copied["pos"] = [
                round(float((actor.get("pos") or [0, 0, 0])[0]) + 0.35, 2),
                round(actor_y + 1.0, 2),
                round(float((actor.get("pos") or [0, 0, 0])[2]) + 0.15, 2),
            ]
            taken = {str(item.get("name") or "") for item in objects}
            base = str(copied.get("label") or "Prop")
            number = 1
            while "%s_%d" % (base, number) in taken:
                number += 1
            copied["name"] = "%s_%d" % (base, number)
            objects.append(copied)
            changed = True
    return changed


def _prune_duplicate_objects(objects):
    """Remove exact copies of one set piece at one mark.

    A text model can repeat a tree or a branch in its reply. Two pieces with
    the same label at the same mark are one piece; two at different marks are
    two pieces and stay.
    """
    if not isinstance(objects, list):
        return False
    seen = set()
    removed = False
    for obj in list(objects):
        if not isinstance(obj, dict):
            continue
        if str(obj.get("kind") or "") in ("character", "quadruped"):
            continue
        label = str(obj.get("label") or obj.get("name") or "").strip().casefold()
        try:
            pos = tuple(round(float(value or 0.0), 1) for value in (obj.get("pos") or [0, 0, 0])[:3])
        except (TypeError, ValueError, IndexError):
            continue
        key = (label, pos)
        if key in seen:
            objects.remove(obj)
            removed = True
        else:
            seen.add(key)
    return removed


def _prop_is_collective(low, key):
    """Whether this one prop's own words ask for a group, not a copy."""
    if not key:
        return False
    for match in re.finditer(re.escape(key), low):
        window = low[max(0, match.start() - 70):match.end() + 50]
        if re.search(
            r"\b(?:two|three|four|five|six|seven|eight|nine|ten|several|many|pair|row|carpet|cluster|bunch)\b",
            window,
        ):
            return True
    return False


def _ensure_actor_supports(objects, text=""):
    """Give an elevated actor a branch or platform under the whole path.

    A branch from an earlier shot can be too short or turned across the new
    path, and a raised staging with no support leaves the body in mid-air.
    An existing support near the feet is aligned to the path and extended; a
    new one is added only when the shot has no support at all.
    """
    if not isinstance(objects, list):
        return False
    low = str(text or "").lower()
    branch_words = bool(re.search(r"\b(branch|bough|limb|perch|tree|platform|ledge)\b", low))
    support_label = "Branch" if branch_words or "branch" in low else "Platform"
    changed = False
    for actor in list(objects):
        if not isinstance(actor, dict):
            continue
        if str(actor.get("kind") or "") not in ("character", "quadruped"):
            continue
        try:
            feet = float((actor.get("pos") or [0.0, 0.0, 0.0])[1] or 0.0)
        except (TypeError, ValueError, IndexError):
            continue
        if feet <= 1.0:
            continue
        start, end = _actor_path_span(actor)
        dx = end[0] - start[0]
        dz = end[2] - start[2]
        span = math.hypot(dx, dz)
        mid_x = (start[0] + end[0]) / 2.0
        mid_z = (start[2] + end[2]) / 2.0
        supports = []
        for obj in objects:
            if obj is actor or not isinstance(obj, dict) or obj.get("hidden"):
                continue
            if str(obj.get("kind") or "") in ("character", "quadruped"):
                continue
            try:
                top = float(obj["pos"][1]) + float((obj.get("scale") or [1, 1, 1])[1])
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            if abs(top - feet) > 0.65:
                continue
            margin = max(_object_half_width(obj), _prop_depth_reach(obj)) + 0.9
            if (min(abs(start[0] - float(obj["pos"][0])), abs(mid_x - float(obj["pos"][0]))) <= margin
                    and min(abs(start[2] - float(obj["pos"][2])), abs(mid_z - float(obj["pos"][2]))) <= margin):
                supports.append(obj)
        if supports:
            support = supports[0]
            try:
                height = max(0.2, float((support.get("scale") or [1, 0.4, 1])[1]))
                old_x = max(0.2, float(support["scale"][0]))
                old_z = max(0.2, float(support["scale"][2]))
            except (KeyError, TypeError, ValueError, IndexError):
                height, old_x, old_z = 0.4, 1.4, 4.0
            if support_label == "Branch":
                # A bough is a thin walking surface: its top, not its centre,
                # is what the feet stand on.
                height = 0.2
            if span > 0.5:
                length = round(max(old_x, old_z, span + 2.0), 2)
                cross = round(max(0.4, min(1.4, min(old_x, old_z))), 2)
                support["scale"] = [cross, round(height, 2), length]
                support["yaw"] = round(math.atan2(dx, dz), 4)
                support["pos"] = [round(mid_x, 2), round(max(0.0, feet - height), 2), round(mid_z, 2)]
                changed = True
            else:
                target_y = round(max(0.0, feet - height), 2)
                if abs(float(support["pos"][1]) - target_y) > 0.02:
                    support["pos"][1] = target_y
                    changed = True
            continue
        height = 0.4
        length = round(max(4.0, span + 2.0), 2) if span > 0.5 else 4.0
        taken = {str(item.get("name") or "") for item in objects}
        number = 1
        while "%s_%d" % (support_label, number) in taken:
            number += 1
        objects.append({
            "name": "%s_%d" % (support_label, number),
            "kind": "box", "label": support_label,
            "pos": [round(mid_x, 2), round(max(0.0, feet - height), 2), round(mid_z, 2)],
            "yaw": round(math.atan2(dx, dz), 4) if span > 0.1 else 0.0,
            "pitch": 0.0, "scale": [1.4, height, length],
            "color": "#4b3a2a", "pose": "stand",
        })
        changed = True
    return changed


def _object_matches_prop_name(obj, name):
    """Whether an object already stands for one cast prop."""
    wanted = _blocking_prop_key(name)
    if not wanted or not isinstance(obj, dict):
        return False
    for key in (obj.get("prop"), obj.get("label"), obj.get("name")):
        value = _blocking_prop_key(key)
        if not value:
            continue
        if value == wanted:
            return True
        if len(value) >= 3 and len(wanted) >= 3 and (value in wanted or wanted in value):
            return True
    return False


def _blocking_prop_key(value):
    """A prop key with a trailing copy number and a leading article gone."""
    text = re.sub(r"_\d+$", "", str(value or "").strip().lower())
    text = " ".join(text.split())
    return re.sub(r"^(?:the|a|an)\s+", "", text)


def _cluster_phrase_before(text, start):
    """True when a mass noun names a carpet, patch or bed of one growth."""
    prefix = str(text or "")[max(0, int(start) - 48):int(start)].lower()
    return bool(re.search(
        r"\b(?:carpet|blanket|bed|patch|field|sea|cluster|ring|swath|tapestry|profusion)"
        r"\s+of\s+(?:[a-z-]+\s+){0,3}$", prefix,
    ))


def _cast_prop_groups(text, cast):
    """The prop groups this shot's own text stages, one per cast prop."""
    low = str(text or "").lower()
    out = []
    for entry in cast or []:
        if not isinstance(entry, dict) or str(entry.get("kind") or "") != "prop":
            continue
        name = " ".join(str(entry.get("name") or "").split())
        if not name:
            continue
        mentions = list(re.finditer(r"(?<!\w)%s(?!\w)" % re.escape(name.lower()), low))
        present = [
            match for match in mentions
            if not _mention_is_negated(low, match)
        ]
        if not present:
            continue
        found = None
        for group in _prop_groups(low, cast=cast):
            if _blocking_prop_key(group.get("prop")) == _blocking_prop_key(name):
                found = group
                break
        if found is None:
            # A project prop with no lexicon noun and no description still
            # needs a stand-in when the shot names it. A small neutral box is
            # the honest placeholder; the Assets tab can replace its shape.
            found = {
                "start": present[0].start(), "label": name, "kind": "box",
                "scale": [0.3, 0.3, 0.3], "color": "#94a3b8",
                "count": 1, "cluster": False, "prop": name,
            }
        out.append((name, found))
    return out


def _stage_prop_entry(objects, group, name, primary, count=1, cluster=False):
    """Add one cast prop (or a low cluster of it) the scene did not stage."""
    added = 0
    base_x = float((primary or {}).get("pos", [0.0, 0.0, 0.0])[0] or 0.0)
    base_z = float((primary or {}).get("pos", [0.0, 0.0, 0.0])[2] or 0.0)
    base_y = float((primary or {}).get("pos", [0.0, 0.0, 0.0])[1] or 0.0)
    label = str(group.get("label") or "Prop")
    scale = list(group.get("scale") or [0.8, 0.8, 0.8])
    if cluster:
        scale[1] = round(max(0.35, float(scale[1]) * 0.6), 3)
    taken = {str(obj.get("name") or "") for obj in objects}
    for index in range(max(1, int(count))):
        if len(objects) >= MAX_SCENE_OBJECTS:
            break
        if cluster:
            columns = 4
            spacing = 1.6
            column = index % columns
            row = index // columns
            pos = [
                round(base_x + (column - (columns - 1) / 2.0) * spacing, 2),
                0.0,
                round(base_z - 0.8 - row * spacing, 2),
            ]
        elif base_y > 1.0:
            pos = [round(base_x + 0.35, 2), round(base_y + 1.0, 2), round(base_z + 0.15, 2)]
        else:
            pos = [round(base_x + 0.8, 2), round(max(0.0, min(base_y, 0.6)), 2), round(base_z - 0.3, 2)]
        number = 1
        while "%s_%d" % (label, number) in taken:
            number += 1
        name_value = "%s_%d" % (label, number)
        taken.add(name_value)
        objects.append({
            "name": name_value, "kind": str(group.get("kind") or "box"),
            "pos": pos, "yaw": 0.0, "pitch": 0.0, "scale": list(scale),
            "color": str(group.get("color") or "#f59e0b"), "label": label,
            "prop": name,
        })
        added += 1
    return added


def _stage_missing_cast_props(objects, text="", cast=None):
    """Stage every cast prop the shot names when the scene left it out.

    A model scene can forget a prop, and a described growth with no lexicon
    noun ("Velvet-blue Mushrooms") gets no stand-in unless its cast prop is
    read. A mass phrase such as "a carpet of" becomes a spread of low
    stand-ins at ground level below the lead; a missing hand prop sits at the
    lead's hand. Existing objects are tagged with the prop name they stand for.
    """
    if not isinstance(objects, list) or not cast:
        return False
    low = str(text or "").lower()
    primary = next((
        obj for obj in objects
        if isinstance(obj, dict)
        and str(obj.get("kind") or "") in ("character", "quadruped")
    ), None)
    changed = False
    for name, group in _cast_prop_groups(low, cast):
        matches = [obj for obj in objects if _object_matches_prop_name(obj, name)]
        for obj in matches:
            if not obj.get("prop"):
                obj["prop"] = name
                changed = True
        cluster = bool(group.get("cluster") or _cluster_phrase_before(low, group.get("start", 0)))
        target = max(int(group.get("count") or 1), 7 if cluster else 1)
        if len(matches) >= target:
            continue
        # An existing match can sit on the actor's own mark; the missing
        # cluster fills the ground patch instead of adding one blob.
        added = _stage_prop_entry(
            objects, group, name, primary,
            count=target - len(matches), cluster=cluster,
        )
        changed = changed or bool(added)
    return changed


def _prune_duplicate_staged_props(objects, text=""):
    """Drop ground duplicates of a prop already staged at the actor's height.

    A place-set copy of a branch or a compass can land on the floor while the
    same prop is already in the elevated actor's hand or under their feet.
    Two ground crates stay two crates; a high and a low copy of one prop are
    one prop, and the copy at the action stays.
    """
    if not isinstance(objects, list):
        return False
    groups = {}
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        if str(obj.get("kind") or "") in ("character", "quadruped"):
            continue
        key = _blocking_prop_key(obj.get("prop") or obj.get("label") or obj.get("name"))
        if key:
            groups.setdefault(key, []).append(obj)
    removed = False
    low = str(text or "").lower()
    for key, items in groups.items():
        if len(items) < 2:
            continue
        try:
            ys = [float((item.get("pos") or [0, 0, 0])[1] or 0.0) for item in items]
        except (TypeError, ValueError, IndexError):
            continue
        high = [item for item, y in zip(items, ys) if y > 1.0]
        if not high:
            continue
        highest = max(float((item.get("pos") or [0, 0, 0])[1] or 0.0) for item in high)
        low_items = [
            item for item, y in zip(items, ys)
            if y < highest - 1.0
        ]
        if not low_items:
            continue
        # "Two branches" or "a carpet of mushrooms" asks for more than one.
        # The words must belong to this prop, not to another prop in the shot.
        if _prop_is_collective(low, key):
            continue
        for item in low_items:
            if item in objects:
                objects.remove(item)
                removed = True
    return removed


def _apply_end_state_continuity(actors, placed, text="", previous=None,
                                cast=None):
    """Keep a seated or walking body when the next line does not restate it.

    The shot's own text is the first source: a pose or movement verb in the
    character's own clause keeps the shot's staging, and a new place keeps its
    mark. Otherwise the character the previous shot left seated stays on the
    seat (the seat comes forward when this shot does not stage one), and one
    left walking keeps walking the way it was going.
    """
    states = _previous_actor_state(previous)
    if not states:
        return False
    _screen, screen_names = _previous_screen_state(previous)
    screen_names = set(screen_names)
    changed = False
    for actor in actors:
        label = str(actor.get("label") or actor.get("name") or "").strip()
        state = states.get(label)
        if state is None or state["pose"] not in _CARRIED_POSES:
            continue
        if label in screen_names:
            # The screen carry keeps a body on the glass.
            continue
        pose = state["pose"]
        action = str(actor.get("_action") or "")
        if not action:
            action = _actor_action_window(text, actor, cast)
        if _BEAT_POSE_VERBS.search(action.lower()):
            # The shot names a body or a move of its own.
            continue
        if _screen_actor_names(text, [actor]):
            continue
        seated = pose in ("sit", "kneel", "crouch", "lie")
        if _restaged_in_room(text, actor):
            # A new place is the shot's own staging. A seat word is not new:
            # "watches from the couch" still reads as seated on it.
            if not (seated and _SEAT_ACTION_RE.search(action)):
                continue
        path = actor.get("path")
        if not isinstance(path, list) or not path:
            continue
        if seated:
            for key in path:
                key["pose"] = pose
            actor["pose"] = pose
            seat = _continuity_seat(
                actor, placed, state.get("seat"), action,
            )
            if seat is not None:
                _seat_actor(actor, seat)
        else:
            _carry_walk(actor, pose, state["direction"])
        changed = True
    return changed


def _apply_screen_continuity(objects, text="", previous=None):
    """Keep a character on the screen the previous shot ended on.

    The shot's own text is the first source. A character the shot puts on the
    glass or in the room keeps that staging, and a character that walks keeps
    the room. Otherwise the character the previous shot left on a screen stays
    there, and the screen itself comes forward when this shot does not stage
    one. This is why "the clown continues to dance" stays on the TV without
    the line naming the TV again.
    """
    screen, names = _previous_screen_state(previous)
    if screen is None or not names:
        return False
    actors = {}
    for obj in objects or []:
        if not isinstance(obj, dict):
            continue
        if str(obj.get("kind") or "") not in ("character", "quadruped"):
            continue
        label = str(obj.get("label") or obj.get("name") or "").strip()
        if label and label not in actors:
            actors[label] = obj
    carry = [actors[name] for name in names if name in actors]
    if not carry:
        return False
    on_glass = set(_screen_actor_names(text, carry))
    carry = [
        actor for actor in carry
        if str(actor.get("label") or "").strip() not in on_glass
        and not actor.get("_travels")
        and not _restaged_in_room(text, actor)
    ]
    if not carry:
        return False
    staged = next((
        obj for obj in objects
        if str(obj.get("label") or "") in ("Screen", "Laptop")
    ), None)
    if staged is None:
        staged = _add_continuity_prop(objects, screen)
    for actor in carry:
        _screen_anchor_body(actor, staged)
    return True


#: A prop's own move words. A line that says the sofa moved gives the shot
#: its own mark, and the scene layout takes the new one.
_PROP_MOVE_RE = re.compile(
    r"\b(moves?|moved|moving|shifts?|shifted|slides?|slid|drags?|dragged"
    r"|pushes?|pushed|pulls?|pulled|places?|placed|puts?|put|sets?|set"
    r"|turns?|turned|swings?|swung|lifts?|lifted|carries|carried"
    r"|rearranges?|rearranged)\b",
    re.IGNORECASE,
)


def _layout_pos(value):
    """A position as three rounded numbers, or None when it is not one."""
    try:
        return [round(float(value[axis]), 3) for axis in range(3)]
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def _label_is_named(label, text):
    """Whether a shot's own words name a scene object's label."""
    low = str(text or "").lower()
    if not low:
        return False
    if str(label or "").strip().lower() in ("branch", "bough", "limb"):
        # A shot calls the same bough a branch, a bough or a limb.
        return re.search(r"\b(branch(?:es)?|boughs?|limbs?)\b", low) is not None
    pattern = _prop_text_pattern(str(label or ""))
    if pattern:
        return re.search(pattern, low) is not None
    return re.search(
        r"(?<!\w)%s(?!\w)" % re.escape(str(label or "").lower()), low,
    ) is not None


def scene_layout(scene, text=None):
    """The set marks a scene ends with, for the next shot in the same place.

    A prop keeps the mark it was staged on. A character keeps the mark it
    ends on, so the next shot in the room opens where this one left them
    instead of restaging the whole set from its first mark. With ``text``,
    only the props the shot's own words name are kept: a place's added set
    piece must not feed back into the layout that places props, or the next
    build moves them.
    """
    layout = {"props": {}, "actors": {}}
    counts = {}
    for obj in _previous_objects(scene):
        if not isinstance(obj, dict):
            continue
        label = str(obj.get("label") or obj.get("name") or "").strip()
        if not label:
            continue
        if str(obj.get("kind") or "") in ("character", "quadruped"):
            pos = _layout_pos(_object_mark_at(obj, 1.0))
            if pos is not None:
                layout["actors"][label] = {"pos": pos}
            continue
        if text is not None and not _label_is_named(label, text):
            continue
        # A cast prop with a project prop tag belongs to the shot's action,
        # not the place's fixed dressing; a portable item or a model-invented
        # prop name stays in its own shot. Only fixed lexicon set dressing
        # travels as the shared place set.
        if obj.get("prop") or not place_set_prop_label(label):
            continue
        pos = _layout_pos(obj.get("pos"))
        if pos is None:
            continue
        # A floating piece is that shot's set, not the place's ground set.
        # Carrying an elevated shot's branch put a slab in the air over every
        # later shot of the place that plays on the floor.
        if float(pos[1]) > 2.0:
            continue
        # Two crates are two entries: key them by place order, not by label,
        # so one prop never replaces the other in the place set.
        counts[label] = counts.get(label, 0) + 1
        key = label if counts[label] == 1 else "%s#%d" % (label, counts[label])
        entry = {"label": label, "pos": pos, "kind": str(obj.get("kind") or "box")}
        for field in ("yaw", "pitch"):
            try:
                entry[field] = round(float(obj.get(field) or 0.0), 3)
            except (TypeError, ValueError):
                entry[field] = 0.0
        scale = _layout_pos(obj.get("scale"))
        if scale is not None:
            entry["scale"] = scale
        if obj.get("color"):
            entry["color"] = str(obj.get("color"))
        layout["props"][key] = entry
    return layout


def merge_scene_layout(layout, update):
    """One place's remembered marks, with a new shot's marks on top."""
    merged = {"props": {}, "actors": {}}
    for source in (layout, update):
        if not isinstance(source, dict):
            continue
        for group in ("props", "actors"):
            entries = source.get(group)
            if not isinstance(entries, dict):
                continue
            for label, entry in entries.items():
                if isinstance(entry, dict) and isinstance(entry.get("pos"), list):
                    merged[group][str(label)] = dict(entry)
    return merged


def _layout_entry(layout, group, label):
    """One remembered mark, or None when the place has not staged it yet."""
    entries = layout.get(group) if isinstance(layout, dict) else None
    if not isinstance(entries, dict) or not label:
        return None
    entry = entries.get(str(label))
    if isinstance(entry, dict):
        return entry
    for key, item in entries.items():
        if (isinstance(item, dict)
                and str(item.get("label") or key) == str(label)):
            return item
    return None


def _layout_prop_entry(layout, label, index=0):
    """The index-th remembered mark for a prop label, in place order."""
    entries = layout.get("props") if isinstance(layout, dict) else None
    if not isinstance(entries, dict) or not label:
        return None
    found = []
    for key, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("label") or key) == str(label):
            found.append(entry)
    return found[index] if 0 <= index < len(found) else None


def _prop_text_pattern(label):
    """The words a prop's label is written with in shot text."""
    for pattern, name, _kind, _scale, _color in _PROP_LEXICON:
        if name == label:
            return pattern
    return ""


def _prop_restaged(text, label):
    """Whether a shot's own words move a prop to a new place.

    A prop keeps the mark the scene gave it only when the line leaves it
    alone. A move verb near the prop's own words means this shot restages it.
    """
    pattern = _prop_text_pattern(str(label or ""))
    low = str(text or "").lower()
    if not pattern or not low:
        return False
    for match in re.finditer(pattern, low):
        window = low[max(0, match.start() - 56):match.start() + 72]
        if _PROP_MOVE_RE.search(window):
            return True
    return False


def _mark_box(obj):
    """An object's floor footprint: centre and half extents."""
    pos = obj.get("pos") or [0.0, 0.0, 0.0]
    return (float(pos[0]), float(pos[2]),
            _object_half_width(obj), _prop_depth_reach(obj))


def _mark_is_seated(obj):
    """Whether a character's own keys show a body on a seat."""
    keys = obj.get("path")
    poses = {
        _pose_name(key.get("pose")) for key in (keys if isinstance(keys, list) else [])
        if isinstance(key, dict)
    }
    return bool(poses & {"sit", "lie"})


#: The words a shot uses to put one asset on another. A stack is the shot's
#: own staging, so the push-apart pass must leave that pair alone.
_ON_TOP_RE = re.compile(
    r"\b(on\s+top\s+of|atop|stack(?:ed|s)?\s+on|rest(?:s|ed|ing)?\s+on"
    r"|balanc(?:es|ed|ing)\s+on|perch(?:es|ed|ing)\s+on|onto|on)\b",
    re.IGNORECASE,
)


def _text_pattern_for_label(label):
    """The words a scene object's label is written with in shot text."""
    label = str(label or "").strip()
    if not label:
        return ""
    for pattern, name, _color, _height, _quadruped in _CHARACTER_LEXICON:
        if name == label:
            return pattern
    return _prop_text_pattern(label) or (r"(?<!\w)%s(?!\w)" % re.escape(label))


def _named_stack_pairs(objects, text=""):
    """The ordered (top, support) pairs a shot's own words stack.

    The nearest object named before an on-top phrase is the thing placed; the
    object right after it is the support. Only that pair keeps its overlap,
    and the top object is raised onto the support.
    """
    low = str(text or "").lower()
    if not low or not isinstance(objects, list):
        return []
    mentions = []
    for index, obj in enumerate(objects):
        if not isinstance(obj, dict):
            continue
        pattern = _text_pattern_for_label(obj.get("label") or obj.get("name"))
        if not pattern:
            continue
        for match in re.finditer(pattern, low, re.IGNORECASE):
            mentions.append((match.start(), match.end(), index))
    mentions.sort()
    pairs = []
    for match in _ON_TOP_RE.finditer(low):
        tail = low[match.end():match.end() + 56]
        skip = re.match(
            r"\s*(?:the\s+|a\s+|an\s+|his\s+|her\s+|their\s+|its\s+"
            r"|top\s+of\s+the\s+|top\s+of\s+a\s+)?", tail,
        )
        support_at = match.end() + skip.end()
        support = next(
            (index for start, _end, index in mentions
             if start <= support_at <= start + 3),
            None,
        )
        if support is None:
            continue
        clause = re.split(
            r"[.;!?\n]", low[max(0, match.start() - 80):match.start()],
        )[-1]
        clause_start = match.start() - len(clause)
        top = None
        for start, end, index in mentions:
            if index != support and end <= match.start() and start >= clause_start:
                top = index
        if top is not None and (top, support) not in pairs:
            pairs.append((top, support))
    return pairs


def _stacked_pairs(objects, text=""):
    """The unordered object pairs a shot's own words put one on the other."""
    return {frozenset(pair) for pair in _named_stack_pairs(objects, text)}


def _apply_named_stacks(objects, text=""):
    """Raise an object the shot names on top of another to the support's top.

    Every stand-in is built from the floor up, so the support's top face is
    its mark plus its own height. The top object's mark and its whole path go
    up by the same amount, and a body already at that height is left alone.
    Only a pair that shares one spot is raised; a shot that stages the two
    apart keeps them apart.
    """
    raised = False
    for top_index, support_index in _named_stack_pairs(objects, text):
        top = objects[top_index]
        support = objects[support_index]
        if not isinstance(top, dict) or not isinstance(support, dict):
            continue
        ax, az, aw, ad = _mark_box(top)
        bx, bz, bw, bd = _mark_box(support)
        if abs(ax - bx) >= aw + bw or abs(az - bz) >= ad + bd:
            continue
        try:
            floor = float(top["pos"][1])
            deck = float(support["pos"][1]) + float(support["scale"][1])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if deck <= floor + 1e-6:
            continue
        delta = round(deck - floor, 3)
        top["pos"][1] = round(deck, 3)
        keys = top.get("path")
        for key in (keys if isinstance(keys, list) else []):
            if not isinstance(key, dict) or not isinstance(key.get("pos"), list):
                continue
            try:
                key["pos"][1] = round(float(key["pos"][1]) + delta, 3)
            except (TypeError, ValueError, IndexError):
                continue
        raised = True
    return raised


def _mark_share_is_meant(a, b):
    """Whether two marks may overlap: a body on a seat or on a screen."""
    for body, other in ((a, b), (b, a)):
        if str(body.get("kind") or "") not in ("character", "quadruped"):
            continue
        label = str(other.get("label") or "")
        if label in _SEAT_LABELS and _mark_is_seated(body):
            return True
        try:
            body_height = float((body.get("scale") or [1.0, 1.75, 1.0])[1])
        except (TypeError, ValueError, IndexError):
            continue
        if label in ("Screen", "Laptop") and body_height < 0.9:
            return True
    return False


def _shift_mark(obj, dx, dz):
    """Move one mark and its path, so a moved prop keeps its own keys."""
    pos = obj.get("pos") or [0.0, 0.0, 0.0]
    pos[0] = round(float(pos[0]) + dx, 3)
    pos[2] = round(float(pos[2]) + dz, 3)
    keys = obj.get("path")
    for key in (keys if isinstance(keys, list) else []):
        if not isinstance(key, dict) or not isinstance(key.get("pos"), list):
            continue
        key["pos"][0] = round(float(key["pos"][0]) + dx, 3)
        key["pos"][2] = round(float(key["pos"][2]) + dz, 3)


def _separate_marks(objects, margin=0.20, passes=4, text=""):
    """Push overlapping floor marks apart, so a set does not stack by accident.

    Every shot stages its props from its own text, and a carried scene mark
    can land on a body or another prop. Two footprints that overlap are moved
    apart along the shallower axis. A prop moves before a body, a supporting
    body moves before the lead, and a seated body moves with its own seat.
    A pair the shot's own words put on top of one another keeps its overlap,
    and its top object is raised onto the support first.
    Returns whether anything moved or was raised.
    """
    raised = _apply_named_stacks(objects, text)
    ground = [
        obj for obj in (objects or [])
        if isinstance(obj, dict)
        and float((obj.get("pos") or [0.0, 0.0, 0.0])[1] or 0.0) < 0.05
    ]
    if len(ground) < 2:
        return raised
    actors = {
        id(obj) for obj in ground
        if str(obj.get("kind") or "") in ("character", "quadruped")
    }
    stacks = _stacked_pairs(ground, text)
    moved = False
    for _ in range(passes):
        settled = True
        for first in range(len(ground)):
            for second in range(first + 1, len(ground)):
                a, b = ground[first], ground[second]
                if (frozenset((first, second)) in stacks
                        or _mark_share_is_meant(a, b)):
                    continue
                ax, az, aw, ad = _mark_box(a)
                bx, bz, bw, bd = _mark_box(b)
                gap_x = aw + bw + margin - abs(ax - bx)
                gap_z = ad + bd + margin - abs(az - bz)
                if gap_x <= 0.0 or gap_z <= 0.0:
                    continue
                target, other = b, a
                if id(b) in actors and id(a) not in actors:
                    target, other = a, b
                tx, tz = _mark_box(target)[:2]
                ox, oz = _mark_box(other)[:2]
                if id(target) not in actors:
                    # A prop goes beside the other mark or behind it, never
                    # between the set and the lens. Take the smaller move, so
                    # a stack resolves into a room and not a shuffle.
                    span_x = aw + bw + margin + 0.01
                    span_z = ad + bd + margin + 0.01
                    options = [
                        (ox + span_x - tx, 0.0),
                        (ox - span_x - tx, 0.0),
                        (0.0, (oz - span_z) - tz),
                    ]
                    dx, dz = min(options, key=lambda step: abs(step[0]) + abs(step[1]))
                elif gap_x <= gap_z:
                    sign = 1.0 if tx > ox else -1.0
                    dx, dz = sign * (gap_x + 0.01), 0.0
                else:
                    sign = -1.0 if tz <= oz else 1.0
                    dx, dz = 0.0, sign * (gap_z + 0.01)
                _shift_mark(target, dx, dz)
                if str(target.get("label") or "") in _SEAT_LABELS:
                    # A seated body rides its seat instead of being left in
                    # the air where the seat used to be.
                    for rider in ground:
                        if rider is target or not _mark_is_seated(rider):
                            continue
                        rx, rz = _mark_box(rider)[:2]
                        if (abs(rx - tx) <= 0.9 and abs(rz - tz) <= 0.9):
                            _shift_mark(rider, dx, dz)
                moved = True
                settled = False
        if settled:
            break
    return raised or moved


def place_set_object(label, entry, taken=None):
    """One scene object for a place's prop, under a name this scene lacks."""
    pos = _layout_pos(entry.get("pos")) if isinstance(entry, dict) else None
    if pos is None:
        return None
    scale = entry.get("scale")
    if not (isinstance(scale, list) and len(scale) >= 3):
        scale = [1.0, 1.0, 1.0]
    taken = taken if isinstance(taken, set) else set()
    number = 1
    while "%s_%d" % (label, number) in taken:
        number += 1
    return {
        "name": "%s_%d" % (label, number),
        "kind": str(entry.get("kind") or "box"),
        "pos": list(pos),
        "yaw": float(entry.get("yaw") or 0.0),
        "pitch": float(entry.get("pitch") or 0.0),
        "scale": [round(float(value), 3) for value in scale[:3]],
        "color": str(entry.get("color") or "#4ea8de"),
        "label": str(label),
    }


def _view_offset(cam, yaw, point):
    """Depth and sideways offset of a point from the lens, in metres."""
    dx = float(point[0]) - float(cam[0])
    dz = float(point[2]) - float(cam[2])
    return (
        -dx * math.sin(yaw) - dz * math.cos(yaw),
        dx * math.cos(yaw) - dz * math.sin(yaw),
    )


def _covers_subject(piece, cam, yaw, actor, target):
    """True when the piece stands on the lens's line to the subject.

    A tree or wall can share the actor's own mark, not only stand in front of
    it. The piece is checked against the actor's whole body and against a
    depth window that reaches its own footprint behind the mark, so a trunk
    at the actor's feet is hidden while a tree well behind them stays.
    """
    try:
        px, py, pz = [
            float(value or 0.0) for value in (piece.get("pos") or [])[:3]
        ]
        tx, ty, tz = [float(value or 0.0) for value in (target or [])[:3]]
        height = float((piece.get("scale") or [1.0, 1.0, 1.0])[1] or 0.0)
        actor_height = float((actor.get("scale") or [1.0, 1.75, 1.0])[1] or 1.75)
        reach_z = _prop_depth_reach(piece)
    except (TypeError, ValueError):
        return False
    if py + height < 0.25:
        # A flat rug or curb is under the lens line, not across it.
        return False
    if max(_object_half_width(piece), reach_z) < 0.45 and height < 0.9:
        # A hand prop is too small to hide a body. Hiding it would take the
        # compass out of the actor's hand instead of clearing the lens.
        return False
    # The piece must span some of the body's own height. A curb below the
    # feet or a canopy above the head does not cover the face.
    if py + height < ty + 0.15 or py > ty + actor_height + 0.15:
        return False
    depth, lateral = _view_offset(cam, yaw, (px, py, pz))
    target_depth, target_lateral = _view_offset(cam, yaw, (tx, ty, tz))
    if depth <= 0.3 or depth > target_depth + max(0.6, reach_z) + 0.15:
        return False
    reach = _object_half_width(piece) + _object_half_width(actor) + 0.1
    return abs(lateral - target_lateral) <= reach


def _set_lens_clear(scene, added):
    """Mark added set pieces that would stand between the lens and a subject.

    A close-up camera sits near the actor, so a piece another shot staged can
    fill this shot's lens even though this shot's own words never named it.
    The piece keeps its place mark and the camera keys do not move: it is
    hidden in this one shot, so the place stays whole and the framing does
    not widen. A tabletop piece is hidden with its support, or a lone cup
    would hang in the air.
    """
    if not isinstance(scene, dict) or not isinstance(added, list) or not added:
        return False
    objects = scene.get("objects")
    keys = scene.get("keyframes")
    if not isinstance(objects, list) or not isinstance(keys, list):
        return False
    subjects = [
        obj for obj in objects
        if isinstance(obj, dict) and obj not in added
        and str(obj.get("kind") or "").lower() in ("character", "quadruped")
    ]
    if not subjects:
        return False
    poses = []
    for key in keys:
        if not isinstance(key, dict) or not isinstance(key.get("pos"), list):
            continue
        try:
            cam = [float(key["pos"][index]) for index in range(3)]
            yaw = float(key.get("yaw") or 0.0)
            time = float(key.get("time") or 0.0)
        except (IndexError, TypeError, ValueError):
            continue
        poses.append((time, cam, yaw))
    if not poses:
        return False
    blocking = set()
    for piece in added:
        if not isinstance(piece, dict) or not isinstance(piece.get("pos"), list):
            continue
        for time, cam, yaw in poses:
            hit = False
            for actor in subjects:
                target = _object_mark_at(actor, time)
                if _covers_subject(piece, cam, yaw, actor, target):
                    hit = True
                    break
            if hit:
                blocking.add(id(piece))
                break
    if not blocking:
        return False
    parents = {}
    for support in added:
        if not isinstance(support, dict) or not isinstance(support.get("pos"), list):
            continue
        base = float(support["pos"][1] or 0.0)
        if base >= 0.05:
            continue
        top = base + float((support.get("scale") or [1.0, 1.0, 1.0])[1] or 0.0)
        for child in added:
            if child is support or not isinstance(child, dict):
                continue
            pos = child.get("pos")
            if not isinstance(pos, list) or len(pos) < 3:
                continue
            try:
                cx, cy, cz = [float(value or 0.0) for value in pos[:3]]
            except (TypeError, ValueError):
                continue
            if abs(cy - top) > 0.25:
                continue
            if (abs(cx - float(support["pos"][0] or 0.0))
                    <= _object_half_width(support) + 0.15
                    and abs(cz - float(support["pos"][2] or 0.0))
                    <= _prop_depth_reach(support) + 0.15):
                parents[id(child)] = id(support)
    hidden = set(blocking)
    changed = True
    while changed:
        changed = False
        for piece in added:
            ident = id(piece)
            parent = parents.get(ident)
            if parent is not None and ident in hidden and parent not in hidden:
                hidden.add(parent)
                changed = True
            elif parent is not None and parent in hidden and ident not in hidden:
                hidden.add(ident)
                changed = True
    for piece in added:
        if id(piece) in hidden:
            piece["hidden"] = True
    return True


def _actor_support_ids(objects):
    """The support objects under any elevated actor, hidden or not."""
    ids = set()
    for actor in objects or []:
        if not isinstance(actor, dict):
            continue
        if str(actor.get("kind") or "") not in ("character", "quadruped"):
            continue
        try:
            feet = float((actor.get("pos") or [0.0, 0.0, 0.0])[1] or 0.0)
        except (TypeError, ValueError, IndexError):
            continue
        if feet <= 1.0:
            continue
        support = _support_under(objects, actor, feet, include_hidden=True)
        if support is not None:
            ids.add(id(support))
    return ids


def _unhide_actor_supports(objects):
    """Restore a branch or platform that an older hide pass removed."""
    if not isinstance(objects, list):
        return False
    supports = _actor_support_ids(objects)
    changed = False
    for obj in objects:
        if (isinstance(obj, dict) and obj.get("hidden")
                and id(obj) in supports):
            obj.pop("hidden", None)
            changed = True
    return changed


def _hide_actor_collisions(objects, text="", cast=None):
    """Hide a tall set piece that passes through an actor's body or path.

    A text model can invent a thick vertical branch or trunk on the actor's
    mark while the shot also has a proper walking support. The piece is not a
    support (its top is not at the feet), not a cast prop, and covers the
    actor's torso or head, so it is hidden instead of blocking the ControlNet
    guide. Low furniture and hand props are left alone.
    """
    if not isinstance(objects, list):
        return False
    actors = [
        obj for obj in objects
        if isinstance(obj, dict)
        and str(obj.get("kind") or "") in ("character", "quadruped")
    ]
    if not actors:
        return False
    cast_props = {
        _blocking_prop_key(entry.get("name"))
        for entry in (cast or [])
        if isinstance(entry, dict) and str(entry.get("kind") or "") == "prop"
    }
    changed = False
    for piece in objects:
        if (not isinstance(piece, dict) or piece.get("hidden")
                or piece in actors):
            continue
        if str(piece.get("kind") or "") in ("character", "quadruped"):
            continue
        label = str(piece.get("label") or piece.get("name") or "")
        if piece.get("prop") or _blocking_prop_key(label) in cast_props:
            continue
        try:
            px, py, pz = [float(value or 0.0) for value in piece["pos"][:3]]
            height = float((piece.get("scale") or [1.0, 1.0, 1.0])[1] or 0.0)
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if height < 1.0:
            continue
        half_width = _object_half_width(piece)
        depth = _prop_depth_reach(piece)
        if max(half_width, depth) < 0.45:
            continue
        top = py + height
        for actor in actors:
            try:
                actor_height = float(
                    (actor.get("scale") or [1.0, 1.75, 1.0])[1] or 1.75
                )
            except (TypeError, ValueError, IndexError):
                actor_height = 1.75
            actor_width = _object_half_width(actor)
            actor_depth = _prop_depth_reach(actor)
            for sample in (0.0, 0.25, 0.5, 0.75, 1.0):
                mark = _object_mark_at(actor, sample)
                if abs(px - float(mark[0])) > half_width + actor_width + 0.05:
                    continue
                if abs(pz - float(mark[2])) > depth + actor_depth + 0.05:
                    continue
                feet = float(mark[1])
                if py > feet + actor_height * 0.95:
                    continue
                if top < feet + actor_height * 0.55:
                    continue
                piece["hidden"] = True
                changed = True
                break
            if piece.get("hidden"):
                break
    return changed


def _hide_unmentioned_blockers(scene, text=""):
    """Hide generated set pieces that cover a subject and the shot never names.

    A text model can put a tree on the actor's mark even though the shot only
    names a branch. A piece the shot's own words name stays, because a table
    in front of a seated actor is the shot. An actor's own support is never
    hidden, even when a later path point passes above or below it. The camera
    keys are never moved.
    """
    if not isinstance(scene, dict):
        return False
    objects = scene.get("objects")
    if not isinstance(objects, list):
        return False
    supports = _actor_support_ids(objects)
    pieces = []
    for obj in objects:
        if not isinstance(obj, dict) or obj.get("hidden"):
            continue
        if str(obj.get("kind") or "") in ("character", "quadruped"):
            continue
        if id(obj) in supports:
            continue
        label = str(obj.get("label") or obj.get("name") or "")
        if label and _label_is_named(label, text):
            continue
        pieces.append(obj)
    if not pieces:
        return False
    return _set_lens_clear(scene, pieces)


def repair_generated_scene(scene, text="", cast=None, previous=None,
                           heading="", previous_heading=""):
    """Apply the staging rules to a scene a text model or the builder made.

    The pass is additive and deterministic: it carries an actor's elevation
    from the previous shot, gives that height a support, stages a cast prop
    the scene forgot (a carpet becomes a ground patch), removes a ground copy
    of a prop already at the actor's height, and hides an unnamed set piece
    that covers the subject. It never moves the camera keys except upward
    with an actor whose height it restores.
    """
    if not isinstance(scene, dict):
        return scene
    objects = scene.get("objects")
    if not isinstance(objects, list):
        return scene
    _prune_duplicate_objects(objects)
    _carry_actor_elevation(
        objects, text, previous, heading, previous_heading,
        cast=cast, camera_keys=scene.get("keyframes"),
    )
    if _same_location(heading, previous_heading):
        _carry_actor_support(objects, previous, text)
        _carry_actor_props(objects, previous, text, cast)
    _ensure_actor_supports(objects, text)
    _unhide_actor_supports(objects)
    _stage_missing_cast_props(objects, text, cast)
    _prune_duplicate_staged_props(objects, text)
    _separate_marks(objects, text=text)
    _hide_actor_collisions(objects, text, cast)
    _hide_unmentioned_blockers(scene, text)
    return scene


def repair_saved_blocking_scene(scene, text="", camera="", cast=None,
                                beats="", duration=0.0):
    """Repair a saved generated scene without rebuilding its staging.

    Older saved setups can keep a support the hide pass removed, a tall
    stand-in through the actor's path, or a low-angle camera dropped by the
    absolute eye height of an elevated actor. The objects and paths stay as
    they are; only those defects are repaired, the shot's timed beats are
    re-read, and the shot-list framing and named camera move are re-applied.
    """
    if not isinstance(scene, dict):
        return scene
    try:
        repaired = json.loads(json.dumps(scene))
    except (TypeError, ValueError):
        repaired = dict(scene)
    objects = repaired.get("objects")
    if isinstance(objects, list):
        _unhide_actor_supports(objects)
        _hide_actor_collisions(objects, text, cast)
        if beats and float(duration or 0.0) > 0.0:
            _apply_beat_timing(objects, beats, float(duration))
    return rebuild_blocking_camera(
        repaired, camera, text=text, beats=beats, duration=duration,
    )


def add_place_set(scene, layout, text=""):
    """Give one shot the whole set of its place.

    A shot stages only the props its own words name, so the room would change
    between shots of one place. Every prop the place staged is added at its
    place mark when this shot leaves it alone, and it is pushed clear of the
    shot's own objects. A piece the close lens would look through is hidden
    in this shot. The camera keys are not touched.
    """
    objects = scene.get("objects") if isinstance(scene, dict) else None
    props = layout.get("props") if isinstance(layout, dict) else None
    if not isinstance(objects, list) or not isinstance(props, dict):
        return False
    staged = {}
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        label = str(obj.get("label") or "")
        if label:
            staged[label] = staged.get(label, 0) + 1
    names = {
        str(obj.get("name") or "") for obj in objects if isinstance(obj, dict)
    }
    seen = {}
    added = []
    for key, entry in props.items():
        if len(objects) >= MAX_SCENE_OBJECTS:
            break
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("label") or key or "")
        if not label:
            continue
        # The scene's own props fill the first places; the rest of the
        # label's place entries come in, so two crates stay two crates.
        index = seen.get(label, 0)
        seen[label] = index + 1
        if index < staged.get(label, 0):
            continue
        if _prop_restaged(text, label):
            continue
        item = place_set_object(label, entry, names)
        if item is None:
            continue
        objects.append(item)
        added.append(item)
        names.add(item["name"])
    if not added:
        return False
    _separate_marks(objects, text=text)
    _set_lens_clear(scene, added)
    return True


def _look_angles(cam_pos, target):
    """The yaw and pitch that aim a camera at a point."""
    dx = float(target[0]) - float(cam_pos[0])
    dy = float(target[1]) - float(cam_pos[1])
    dz = float(target[2]) - float(cam_pos[2])
    return (math.atan2(-dx, -dz),
            math.atan2(dy, max(1e-4, math.hypot(dx, dz))))


def _subject_target(primary, norm_t):
    """The point a camera frames on the primary subject at a moment."""
    mark = _object_mark_at(primary, norm_t)
    scale = primary.get("scale") or [0.65, 1.75, 0.45]
    mark[1] = float(mark[1]) + float(scale[1]) * 0.68
    return mark


def _blocking_camera_source(camera, text=""):
    """The words that may describe the camera: the camera field first."""
    camera_text = str(camera or "").strip()
    if camera_text:
        return camera_text
    return str(text or "").strip()


def _blocking_camera_keys(objects, camera="", text="", beats="",
                          duration=0.0):
    """Camera keys built from the camera phrase and the finished staging.

    Size, angle and moves come from ``camera`` alone when that field is
    present. The full shot text is only a fallback for a hand-written prompt
    with no camera field. Staged marks, heights and paths are read as they
    are, so a branch fifty feet up keeps the actor at that height and a
    tracking or eye-level camera stays relative to the actor.
    """
    objects = [obj for obj in (objects or []) if isinstance(obj, dict)]
    source = _blocking_camera_source(camera, text)
    actors = [
        obj for obj in objects
        if str(obj.get("kind") or "").lower() in ("character", "quadruped")
    ]
    has_actors = bool(actors)
    anchor = {
        "name": "Scene", "kind": "box", "pos": [0.0, 0.0, 0.0],
        "yaw": 0.0, "pitch": 0.0, "scale": [1.0, 1.8, 1.0],
        "color": "#f4a261", "label": "",
    }
    primary = actors[0] if has_actors else (objects[0] if objects else anchor)

    def _pos(obj):
        try:
            pos = obj.get("pos") or [0.0, 0.0, 0.0]
            return [float(pos[0]), float(pos[1]), float(pos[2])]
        except (TypeError, ValueError, IndexError):
            return [0.0, 0.0, 0.0]

    scale = primary.get("scale") or [1.0, 1.8, 1.0]
    try:
        primary_height = max(0.5, float(scale[1] or 1.75))
    except (TypeError, ValueError, IndexError):
        primary_height = 1.75
    if has_actors:
        target_y = _pos(primary)[1] + primary_height * 0.68
        stage_x, stage_z = _pos(primary)[0], _pos(primary)[2]
    else:
        visible = [obj for obj in objects if not obj.get("hidden")] or [primary]
        target_y = min(3.0, max(1.0, _pos(primary)[1] + primary_height * 0.68))
        xs, zs = [], []
        for obj in visible:
            point = _pos(obj)
            xs.append(point[0])
            zs.append(point[2])
        stage_x = (min(xs) + max(xs)) / 2.0 if xs else _pos(primary)[0]
        stage_z = (min(zs) + max(zs)) / 2.0 if zs else _pos(primary)[2]

    def frame_target(time):
        if has_actors:
            return _subject_target(primary, time)
        return [stage_x, target_y, stage_z]

    if has_actors:
        focus_x = _pos(primary)[0]
        path = primary.get("path")
        if isinstance(path, list) and len(path) >= 2:
            try:
                focus_x = (float(path[0]["pos"][0])
                           + float(path[-1]["pos"][0])) / 2.0
            except (KeyError, TypeError, ValueError, IndexError):
                pass
        focus_z = _pos(primary)[2]
    else:
        focus_x = stage_x
        focus_z = stage_z
    base_z = _pos(primary)[2]

    distance, fov = _CAMERA_FRAMES.get(
        _shot_camera_size(source), (5.4, 45.0),
    )
    named_framing = bool(_named_shot_camera_size(source))
    angle = _shot_camera_angle(source)

    def camera_height(subject):
        eye = float(subject[1])
        low = angle == "low angle" or re.search(
            r"\b(ground level|worm'?s?[\s-]*eye|looking up)\b",
            source, re.IGNORECASE,
        )
        if low:
            if not has_actors:
                return max(0.45, eye - max(0.55, eye * 0.62))
            return max(0.45, eye - max(0.55, primary_height * 0.42))
        if angle == "high angle" or re.search(
            r"\b(aerial|drone|overhead|looking down)\b",
            source, re.IGNORECASE,
        ):
            return max(4.6, eye + 3.0)
        if angle == "over-the-shoulder":
            return eye + 0.08
        if angle == "dutch angle":
            return eye + 0.35
        return eye

    side = 0.0
    if angle == "over-the-shoulder":
        distance *= 0.82
        side = 1.25
    elif angle == "dutch angle":
        side = 0.85
    elif angle == "reverse angle":
        side = -1.2
    if re.search(r"\b(left of center|front[- ]left)\b", source, re.IGNORECASE):
        side = -1.8
    elif re.search(r"\b(right of center|front[- ]right)\b", source, re.IGNORECASE):
        side = 1.8
    if not named_framing:
        distance, fov = _fit_camera_to_objects(
            objects, focus_x, base_z, distance, fov,
        )

    start_subject = frame_target(0.0)
    base_height = camera_height(start_subject)
    camera_start = [focus_x + side, base_height, focus_z + distance]
    start_yaw, start_pitch = _look_angles(camera_start, start_subject)
    keyframes = [{
        "time": 0.0,
        "pos": [round(value, 3) for value in camera_start],
        "yaw": round(start_yaw, 3),
        "pitch": round(max(-1.45, min(1.45, start_pitch)), 3),
        "fov": fov,
    }]

    still = bool(re.search(
        r"\b(static|still|locked[\s-]*off|lock[\s-]*off|fixed[\s-]+(?:camera|frame)"
        r"|tripod|no\s+(?:camera\s+)?movement|without\s+(?:camera\s+)?movement)\b",
        source, re.IGNORECASE,
    ))
    segments = [] if still else _camera_segments(source, source)
    if not still and not segments:
        # A short push keeps a shot with no explicit move alive. Ten percent
        # read as a still in the editor; this stays visible without fighting
        # the storyboard frame.
        segments = [["bump"]]
    primary_start = _object_mark_at(primary, 0.0)
    count = len(segments)
    beat_ends = _camera_beat_times(beats, duration, count)
    height_offset = 0.0
    for index, moves in enumerate(segments):
        if beat_ends:
            start_time = 0.0 if index == 0 else beat_ends[index - 1]
            end_time = beat_ends[index]
        else:
            start_time = index / float(count)
            end_time = round((index + 1) / float(count), 4)
        current = keyframes[-1]
        pos = list(current["pos"])
        yaw = float(current["yaw"])
        pitch = float(current["pitch"])
        current_fov = float(current["fov"])
        aim = False
        if "arc" in moves:
            subject = _object_mark_at(primary, (start_time + end_time) / 2.0)
            radius = max(
                1.2, math.hypot(pos[0] - subject[0], pos[2] - subject[2]),
            )
            base_angle = math.atan2(pos[0] - subject[0], pos[2] - subject[2])
            for fraction, key_time in (
                (0.5, (start_time + end_time) / 2.0),
                (1.0, end_time),
            ):
                orbital = base_angle + 0.55 * fraction
                key_pos = [
                    subject[0] + math.sin(orbital) * radius,
                    pos[1],
                    subject[2] + math.cos(orbital) * radius,
                ]
                key_yaw, key_pitch = _look_angles(
                    key_pos, frame_target(key_time),
                )
                keyframes.append({
                    "time": round(key_time, 4),
                    "pos": [round(value, 3) for value in key_pos],
                    "yaw": round(key_yaw, 3),
                    "pitch": round(max(-1.45, min(1.45, key_pitch)), 3),
                    "fov": round(max(18.0, min(85.0, current_fov)), 1),
                })
            continue
        if "bump" in moves:
            pos[2] = max(0.35, pos[2] - max(0.55, distance * 0.18))
            aim = True
        for move in moves:
            if move == "push":
                pos[2] = max(0.35, pos[2] - max(0.45, distance * 0.48))
                aim = True
            elif move == "pull":
                pos[2] = pos[2] + distance * 0.65
                aim = True
            elif move == "truck_left":
                pos[0] = pos[0] - 2.6
                aim = True
            elif move == "truck_right":
                pos[0] = pos[0] + 2.6
                aim = True
            elif move == "ped_up":
                pos[1] = pos[1] + 1.8
                height_offset += 1.8
            elif move == "ped_down":
                pos[1] = max(0.3, pos[1] - 1.3)
                height_offset -= 1.3
            elif move == "pan_left":
                yaw += 0.45
            elif move == "pan_right":
                yaw -= 0.45
            elif move == "tilt_up":
                pitch += 0.26
            elif move == "tilt_down":
                pitch -= 0.26
            elif move == "zoom_in":
                current_fov = max(18.0, current_fov - 14.0)
            elif move == "zoom_out":
                current_fov = min(85.0, current_fov + 16.0)
        if "follow" in moves:
            mark = _object_mark_at(primary, end_time)
            pos[0] = mark[0] + (camera_start[0] - primary_start[0])
            pos[2] = mark[2] + (camera_start[2] - primary_start[2])
            aim = True
        if aim or "follow" in moves:
            target = frame_target(end_time)
            pos[1] = max(0.3, camera_height(target) + height_offset)
        if aim:
            yaw, pitch = _look_angles(pos, frame_target(end_time))
        keyframes.append({
            "time": end_time,
            "pos": [round(value, 3) for value in pos],
            "yaw": round(yaw, 3),
            "pitch": round(max(-1.45, min(1.45, pitch)), 3),
            "fov": round(max(18.0, min(85.0, current_fov)), 1),
        })
    if segments and keyframes[-1]["time"] < 1.0:
        hold = dict(keyframes[-1])
        hold["pos"] = list(hold["pos"])
        hold["time"] = 1.0
        keyframes.append(hold)
    if not segments:
        keyframes.append({
            "time": 1.0,
            "pos": list(keyframes[0]["pos"]),
            "yaw": keyframes[0]["yaw"],
            "pitch": keyframes[0]["pitch"],
            "fov": keyframes[0]["fov"],
        })
    if re.search(r"\btrack(?:s|ing)?\b", source, re.IGNORECASE) and len(keyframes) >= 2:
        first, last = keyframes[0], keyframes[-1]
        if (abs(float(last["pos"][0]) - float(first["pos"][0])) < 0.05
                and abs(float(last["pos"][2]) - float(first["pos"][2])) < 0.05):
            for key in keyframes[1:]:
                key["pos"][0] = round(float(key["pos"][0]) + 1.2, 3)
                key_yaw, key_pitch = _look_angles(
                    key["pos"], frame_target(float(key["time"])),
                )
                key["yaw"] = round(key_yaw, 3)
                key["pitch"] = round(max(-1.45, min(1.45, key_pitch)), 3)
    elif len(keyframes) == 2 and re.search(
        r"\b(handheld|hand-held|shaky|verite)\b", source, re.IGNORECASE,
    ):
        first, last = keyframes[0], keyframes[1]
        middle = {
            "time": 0.5,
            "pos": [round((first["pos"][axis] + last["pos"][axis]) / 2.0, 3)
                    for axis in range(3)],
            "yaw": round((first["yaw"] + last["yaw"]) / 2.0, 3),
            "pitch": round((first["pitch"] + last["pitch"]) / 2.0, 3),
            "fov": round((first["fov"] + last["fov"]) / 2.0, 1),
        }
        middle["pos"][0] += 0.09
        middle["pos"][1] += 0.05
        middle["yaw"] += 0.02
        keyframes.insert(1, middle)
    return keyframes


def rebuild_blocking_camera(scene, camera="", text="", beats="",
                            duration=0.0):
    """Replace a scene's camera keys from the camera field after staging.

    The objects, paths and heights are not changed. Only the camera keys are
    rebuilt, so description and action words cannot pull the lens to another
    size, angle or move.
    """
    if not isinstance(scene, dict):
        return scene
    objects = scene.get("objects")
    objects = [obj for obj in objects if isinstance(obj, dict)] \
        if isinstance(objects, list) else []
    scene["keyframes"] = _blocking_camera_keys(
        objects, camera=camera, text=text, beats=beats, duration=duration,
    )
    return scene


def environment_from_prompt(text, cast=None, heading="", plate=""):
    """The environment colours and room for one shot's words and place.

    Shared by the offline builder and the text-model builder, so a generated
    scene cannot return a bright yellow dusk sky or another colour the renderer
    never asks for. Ambient words such as night or sunset shape the palette;
    the place's heading and saved plate supply the interior flag and room.
    """
    text = str(text or "")
    cast = [entry for entry in (cast or []) if isinstance(entry, dict)]
    location_names = [
        str(entry.get("name") or "").strip()
        for entry in cast
        if str(entry.get("kind") or "") == "location"
        and str(entry.get("name") or "").strip()
    ]
    environment = " ".join(
        [text] + location_names + [_plate_words(plate)],
    ).lower()
    slug = re.search(r"\b(int|ext)\s*[./]", environment)
    is_interior = bool(re.search(
        r"\b(room|studio|interior|hallway|corridor|office|kitchen|laundromat|stairwell|indoor)\b",
        environment,
    ))
    if slug:
        is_interior = slug.group(1) == "int"
    is_night = bool(re.search(r"\b(night|dark|neon|midnight|moonlight|dim|shadow)\b", environment))
    is_golden = bool(re.search(r"\b(sunrise|sunset|golden[- ]hour|warm morning|warm evening)\b", environment))
    env = {
        "interior": is_interior,
        "skyColor": "#0b1020" if is_night else "#2c1d27" if is_golden else "#161b26",
        "groundColor": "#141a29" if is_night else "#262934" if is_interior else "#1f2937",
        "keyLightColor": "#ffb36b" if is_golden else "#60a5fa" if is_night else "#ffffff",
    }
    if is_interior:
        env["room"] = room_shell_for(
            " ".join([environment, str(heading or "")]), night=is_night,
        )
    return env


def enforce_shot_framing(scene, camera, beats="", duration=0.0):
    """Correct a staged scene's lens and mark to the shot list's framing.

    A text-model setup chooses its own lens and distance, so an "extreme wide"
    can arrive at 40 degrees on a 20 metre mark while the shot list frames it
    at 55 degrees and 14. The named size is the shot list's framing: its rung
    distance and FOV are written onto every key, and each key is re-aimed at
    the primary subject. The keys keep their own side of the subject and their
    own height changes, so the written move still plays. A named push, pull,
    zoom, arc, pan or static move is rebuilt to match the camera phrase. A
    phrase that names no size is left exactly as staged.
    """
    if not isinstance(scene, dict):
        return scene
    size = _named_shot_camera_size(camera)
    if not size:
        return scene
    keys = [key for key in (scene.get("keyframes") or [])
            if isinstance(key, dict)]
    if not keys:
        return scene
    objects = [obj for obj in (scene.get("objects") or [])
               if isinstance(obj, dict)]
    characters = [
        obj for obj in objects
        if str(obj.get("kind") or "") in ("character", "quadruped")
    ]
    primary = characters[0] if characters else (objects[0] if objects else None)
    if primary is None:
        return scene
    distance, fov = _CAMERA_FRAMES[size]
    angle = _shot_camera_angle(camera)
    if angle == "over-the-shoulder":
        distance *= 0.82

    # A characterless set has no actor to aim at: a colossal tree's 68% mark
    # would lift the lens thirty metres and pitch it almost straight up. Aim
    # at the middle of the staged set at a human eye-line height instead, so
    # the location itself stays in frame and the ControlNet depth guide keeps
    # the layout the director sees in the Blocking tab.
    environment_only = not characters
    if environment_only:
        visible = [obj for obj in objects if not obj.get("hidden")] or [primary]
        xs, zs, heights = [], [], []
        for obj in visible:
            try:
                pos = [float(value) for value in (obj.get("pos") or [0, 0, 0])[:3]]
                scale = obj.get("scale") or [1.0, 1.0, 1.0]
                heights.append(max(0.0, pos[1]) + max(0.15, float(scale[1])) * 0.68)
                xs.append(pos[0])
                zs.append(pos[2])
            except (TypeError, ValueError, IndexError):
                continue
        anchor_x = (min(xs) + max(xs)) / 2.0 if xs else float((primary.get("pos") or [0])[0])
        anchor_z = (min(zs) + max(zs)) / 2.0 if zs else float((primary.get("pos") or [0, 0, 0])[2])
        target_y = min(3.0, max(1.0, sum(heights) / len(heights))) if heights else 1.6

        def frame_target(time):
            point = _subject_target(primary, time)
            point[0] = anchor_x
            point[1] = target_y
            point[2] = anchor_z
            return point
    else:
        def frame_target(time):
            return _subject_target(primary, time)

    def camera_height(subject):
        eye = float(subject[1])
        if angle == "low angle":
            if environment_only:
                return max(0.45, eye - max(0.55, eye * 0.62))
            try:
                actor_height = max(
                    0.5, float((primary.get("scale") or [1.0, 1.75, 1.0])[1] or 1.75),
                )
            except (TypeError, ValueError, IndexError):
                actor_height = 1.75
            # A low lens sits below the actor's eye by a share of the actor's
            # own height, not a share of their absolute elevation. An actor on
            # a branch fifty feet up keeps the same low angle as one on the
            # ground instead of dropping the camera to the forest floor.
            return max(0.45, eye - max(0.55, actor_height * 0.42))
        if angle == "high angle":
            return max(4.6, eye + 3.0)
        if angle == "over-the-shoulder":
            return eye + 0.08
        if angle == "dutch angle":
            return eye + 0.35
        return eye

    # The named move survives the framing clamp: a push ends closer to the
    # subject and a pull ends farther, instead of every key sitting at the
    # opening rung distance. A static shot holds its opening frame.
    moves = [
        move for segment in _camera_segments(camera, camera)
        for move in segment
    ]
    push_pull = ""
    zoom = ""
    for move in moves:
        if move in ("push", "pull"):
            push_pull = move
        elif move in ("zoom_in", "zoom_out"):
            zoom = move
    still = bool(re.search(
        r"\b(static|still|locked[\s-]*off|lock[\s-]*off|fixed[\s-]+(?:camera|frame)"
        r"|tripod|no\s+(?:camera\s+)?movement|without\s+(?:camera\s+)?movement)\b",
        str(camera or ""), re.IGNORECASE,
    ))

    move_end = 1.0
    if beats and float(duration or 0.0) > 0.0:
        ends = _camera_beat_times(beats, float(duration), 1)
        if ends:
            move_end = round(max(0.05, min(1.0, float(ends[-1]))), 4)
    else:
        times = [float(key.get("time") or 0.0) for key in keys]
        if times:
            move_end = round(max(0.05, min(1.0, max(times))), 4)

    first = keys[0]
    first_pos = first.get("pos") or [0.0, 1.6, 5.5]
    try:
        first_y = float(first_pos[1])
    except (TypeError, ValueError, IndexError):
        first_y = 1.6
    for key in keys:
        pos = key.get("pos") or [0.0, 1.6, 5.5]
        try:
            time = float(key.get("time") or 0.0)
            px, py, pz = (float(pos[0]), float(pos[1]), float(pos[2]))
        except (TypeError, ValueError, IndexError):
            continue
        progress = max(0.0, min(1.0, time / move_end))
        subject = frame_target(time)
        dx = px - float(subject[0])
        dz = pz - float(subject[2])
        reach = math.hypot(dx, dz)
        if reach < 0.05:
            dx, dz, reach = 0.0, 1.0, 1.0
        key_distance = distance
        if push_pull == "push":
            key_distance = distance * (1.0 - 0.48 * progress)
        elif push_pull == "pull":
            key_distance = distance * (1.0 + 0.65 * progress)
        scale = key_distance / reach
        new_pos = [
            round(float(subject[0]) + dx * scale, 3),
            round(max(0.3, camera_height(subject) + (py - first_y)), 3),
            round(float(subject[2]) + dz * scale, 3),
        ]
        yaw, pitch = _look_angles(new_pos, subject)
        key_fov = fov
        if zoom == "zoom_in":
            key_fov = max(18.0, fov - 14.0 * progress)
        elif zoom == "zoom_out":
            key_fov = min(85.0, fov + 16.0 * progress)
        key["pos"] = new_pos
        key["yaw"] = round(yaw, 3)
        key["pitch"] = round(max(-1.45, min(1.45, pitch)), 3)
        key["fov"] = round(key_fov, 1)
    if still:
        held = keys[0]
        for key in keys[1:]:
            key["pos"] = list(held["pos"])
            key["yaw"] = held["yaw"]
            key["pitch"] = held["pitch"]
            key["fov"] = held["fov"]
    move_set = set(moves)
    if "arc" in move_set and move_set == {"arc"}:
        # A clean arc circles the subject in one direction and holds after
        # the move ends, instead of swinging back toward its start.
        base = keys[0]
        base_pos = list(base["pos"])
        base_y = float(base_pos[1])
        subject0 = frame_target(0.0)
        dx0 = float(base_pos[0]) - float(subject0[0])
        dz0 = float(base_pos[2]) - float(subject0[2])
        radius = max(0.5, math.hypot(dx0, dz0))
        base_az = math.atan2(dx0, dz0)
        end_subject = frame_target(move_end)
        end_angle = base_az + 0.55
        end_pos = [
            round(float(end_subject[0]) + math.sin(end_angle) * radius, 3),
            round(base_y, 3),
            round(float(end_subject[2]) + math.cos(end_angle) * radius, 3),
        ]
        end_yaw, end_pitch = _look_angles(end_pos, end_subject)
        for key in keys:
            time = float(key.get("time") or 0.0)
            if time >= move_end - 0.005:
                key["pos"] = list(end_pos)
                key["yaw"] = round(end_yaw, 3)
                key["pitch"] = round(max(-1.45, min(1.45, end_pitch)), 3)
                key["fov"] = round(fov, 1)
                continue
            progress = max(0.0, min(1.0, time / move_end))
            subject = frame_target(time)
            angle = base_az + 0.55 * progress
            new_pos = [
                round(float(subject[0]) + math.sin(angle) * radius, 3),
                round(base_y, 3),
                round(float(subject[2]) + math.cos(angle) * radius, 3),
            ]
            yaw, pitch = _look_angles(new_pos, subject)
            key["pos"] = new_pos
            key["yaw"] = round(yaw, 3)
            key["pitch"] = round(max(-1.45, min(1.45, pitch)), 3)
            key["fov"] = round(fov, 1)
    elif (("pan_left" in move_set or "pan_right" in move_set)
          and move_set <= {"pan_left", "pan_right"}):
        # A pan turns the lens from one fixed camera spot, not an orbit
        # around the actor. The move ends on its beat and holds to the cut.
        base = keys[0]
        base_pos = list(base["pos"])
        base_yaw = float(base["yaw"])
        base_pitch = float(base["pitch"])
        delta = 0.45 if "pan_left" in move_set else -0.45
        for key in keys:
            time = float(key.get("time") or 0.0)
            progress = (
                1.0 if time >= move_end - 0.005
                else max(0.0, min(1.0, time / move_end))
                if move_end > 1e-6 else 1.0
            )
            key["pos"] = list(base_pos)
            key["yaw"] = round(base_yaw + delta * progress, 3)
            key["pitch"] = round(base_pitch, 3)
            key["fov"] = round(fov, 1)
    return scene


def _scene_primary_actor(scene):
    """The first character or quadruped in a scene, or None."""
    for obj in (scene.get("objects") or []) if isinstance(scene, dict) else []:
        if isinstance(obj, dict) and str(obj.get("kind") or "") in (
                "character", "quadruped"):
            return obj
    return None


def _camera_azimuth(key, subject):
    """Horizontal angle of a camera around its subject, 0 on the +Z side."""
    try:
        dx = float(key["pos"][0]) - float(subject[0])
        dz = float(key["pos"][2]) - float(subject[2])
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if math.hypot(dx, dz) < 1e-4:
        return None
    return math.atan2(dx, dz)


def _wrap_angle(angle):
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def settle_blocking_cut_camera(scene, camera="", previous=None,
                               heading="", previous_heading=""):
    """Turn a generated shot's camera to a new side across a same-place cut.

    Two consecutive shots in one place often both open on the same front
    camera, so only the framing size changes and the cut reads as a jump cut.
    When the opening camera sits within 60 degrees of the previous shot's
    ending camera, the whole camera path turns a quarter circle around the
    primary actor, choosing the side farther from the previous camera. The
    actor staging, lens and named move stay as they are. A different place,
    a missing actor, or a camera already on a new side is left untouched, so
    the pass is idempotent and never moves a hand-edited scene (the caller
    runs it only on generated, untouched scenes).
    """
    if not isinstance(scene, dict) or not isinstance(previous, dict):
        return False
    if not _same_location(heading, previous_heading):
        return False
    keys = [key for key in (scene.get("keyframes") or [])
            if isinstance(key, dict)]
    previous_keys = [key for key in (previous.get("keyframes") or [])
                     if isinstance(key, dict)]
    if not keys or not previous_keys:
        return False
    actor = _scene_primary_actor(scene)
    previous_actor = _scene_primary_actor(previous)
    if actor is None or previous_actor is None:
        return False
    previous_azimuth = _camera_azimuth(
        previous_keys[-1], _subject_target(previous_actor, 1.0),
    )
    opening_azimuth = _camera_azimuth(
        keys[0], _subject_target(actor, 0.0),
    )
    if previous_azimuth is None or opening_azimuth is None:
        return False
    if abs(_wrap_angle(opening_azimuth - previous_azimuth)) >= math.radians(60.0):
        return False
    choices = (math.radians(90.0), -math.radians(90.0))
    turn = max(
        choices,
        key=lambda angle: abs(_wrap_angle(
            opening_azimuth + angle - previous_azimuth,
        )),
    )
    for key in keys:
        try:
            time = float(key.get("time") or 0.0)
            pos = key.get("pos") or []
            px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
            old_yaw = float(key.get("yaw") or 0.0)
            old_pitch = float(key.get("pitch") or 0.0)
        except (TypeError, ValueError, IndexError):
            continue
        subject = _subject_target(actor, time)
        dx = px - float(subject[0])
        dz = pz - float(subject[2])
        if math.hypot(dx, dz) < 1e-4:
            continue
        aim_yaw, aim_pitch = _look_angles([px, py, pz], subject)
        yaw_offset = _wrap_angle(old_yaw - aim_yaw)
        pitch_offset = old_pitch - aim_pitch
        cosine, sine = math.cos(turn), math.sin(turn)
        new_x = float(subject[0]) + dx * cosine + dz * sine
        new_z = float(subject[2]) - dx * sine + dz * cosine
        new_pos = [round(new_x, 3), round(py, 3), round(new_z, 3)]
        new_yaw, new_pitch = _look_angles(new_pos, subject)
        key["pos"] = new_pos
        key["yaw"] = round(_wrap_angle(new_yaw + yaw_offset), 3)
        key["pitch"] = round(max(-1.45, min(1.45, new_pitch + pitch_offset)), 3)
    return True


def scene_from_prompt(prompt, duration=6.0, camera="", start_state="",
                      end_state="", cast=None, beats="", previous=None,
                      heading="", previous_heading="", layout=None, plate=""):
    """Build a blocking scene from one shot's text, without an LLM.

    The attached previz UI's heuristic, kept deterministic: the shot type sets
    the distance, the angle sets the camera height, camera words and bracket
    tags set the move, and the cast/prop lexicons place simple stand-ins. The
    first subject is centred in front of the camera; everyone else is staged
    left and right of it.

    ``camera`` is the shot's own camera phrase. The planner writes one for
    every shot, so the framing is read from that phrase instead of from action
    words such as "looks up", which are not camera directions.     ``start_state``
    and ``end_state`` carry the first/last-frame arrangement: a frame-left to
    frame-right state moves the primary subject across the set. ``cast`` is
    the shot's resolved <Subject N> cast: a character is staged wherever its
    name appears, and a location only shapes the environment. ``beats`` is the
    shot's own timed beat line: each actor's pose and each camera move lands
    at its beat's time. ``previous`` is the previous shot's Blocking scene: a
    second source behind this shot's own words, so a character left on a
    screen stays on it, and a seated or walking body keeps its pose, when the
    new line only says he continues. ``heading`` and ``previous_heading`` name
    the two places: a location cut stops the carry, so the new set wins.
    ``layout`` is the scene's remembered set from the earlier shots in this
    place: a prop keeps its mark, and a character opens where the last shot
    left them, unless this shot's own words move it. ``plate`` is the place's
    saved location plate, or just its name: the plate names the set as the
    heading does, and the hour it was made at darkens the room.
    """
    text = str(prompt or "").strip()
    cast = [entry for entry in (cast or []) if isinstance(entry, dict)]
    resolved_cast = list(cast)
    location_names = [
        str(entry.get("name") or "").strip()
        for entry in cast
        if str(entry.get("kind") or "") == "location"
        and str(entry.get("name") or "").strip()
    ]
    non_actors = [
        str(entry.get("name") or "").strip()
        for entry in cast
        if str(entry.get("kind") or "") != "character"
        and str(entry.get("name") or "").strip()
    ]
    # Continuity is metadata, not a new beat: the shot's cast and props come
    # from the action text only. The look for the environment still reads the
    # whole line, because a continuity note may name the night or the room.
    # A name inside quoted speech is being talked about, not staged: blank the
    # quotes before the builder reads who is in the shot.
    staging_text = _without_quoted_speech(_strip_continuity_notes(text))
    low = staging_text.lower()
    # A location the shot cites is a place, not a beat: its name feeds the
    # environment words (interior, night, golden hour) and never the staging
    # text, so it cannot be read as a person or a prop.
    camera_text = str(camera or "").strip()
    env = environment_from_prompt(
        text, cast=resolved_cast, heading=heading, plate=plate,
    )

    groups = _character_groups(staging_text, cast=cast)
    total_cast = sum(group["count"] for group in groups)
    # Keep a larger cast inside a medium frame instead of lining it up so wide
    # that the outer actors sit outside the lens.
    spacing = 1.6 if total_cast <= 3 else max(0.9, 4.8 / total_cast)
    objects = []
    index = 0
    for group in groups:
        positions = group.get("positions") or [0]
        for occurrence in range(group["count"]):
            if index == 0:
                start = [0.0, 0.0, 0.0]
            else:
                # Supporting actors alternate left and right, staggered back,
                # so a two-shot reads as depth instead of one flat line.
                side = -1.0 if index % 2 else 1.0
                spread = side * spacing * math.ceil(index / 2)
                start = [spread, 0.0, -0.8 * index]
            # One scene, one mark: a character the last shot staged keeps the
            # place it was left in. A place phrase in this shot's own words
            # ("stands in the doorway") is new staging and wins.
            if occurrence == 0:
                remembered_actor = _layout_entry(layout, "actors", group["label"])
                if remembered_actor is not None and not _restaged_in_room(
                        staging_text, {"label": group["label"]}):
                    carried = _layout_pos(remembered_actor.get("pos"))
                    if carried is not None:
                        # A body left on a branch keeps its height when this
                        # shot only stops or looks down. A stated height or a
                        # landing in this shot's own words wins.
                        carried_y = 0.0
                        if (carried[1] > 0.5
                                and _height_above_floor(low) is None
                                and not _DESCENT_TO_FLOOR_RE.search(low)):
                            carried_y = carried[1]
                        start = [carried[0], carried_y, carried[2]]
            scale = _character_scale(group["height"], group["quadruped"])
            # Each actor reads the sentence around its own mention, so a
            # supporting character plays its written beat while the lead plays
            # theirs.
            mention = positions[min(occurrence, len(positions) - 1)]
            objects.append(_heuristic_subject(
                "%s_%d" % (group["label"], index + 1), group["quadruped"],
                start, group["height"], group["color"], low, index,
                start_state=start_state, end_state=end_state,
                width=scale[0], depth=scale[2],
                action=_action_window(low, mention, group=group, groups=groups),
                label=group["label"], mention=mention, group=group, groups=groups,
            ))
            index += 1
    lead = _named_character_lead(staging_text) if not objects else ""
    # A resolved location or prop is never the unnamed lead fallback: its name
    # can sit in front of a known verb without being a person.
    if lead and any(lead.casefold() == name.casefold() for name in non_actors):
        lead = ""
    if lead:
        # A shot with a proper-name lead ("MIRA lifts the cup") still gets a
        # stand-in. A shot with no named person gets none: establishing shots
        # of streets, skylines and empty sets must stay characterless.
        fallback = _action_path(low, [0.0, 0.0, 0.0])
        objects.append({
            "name": lead, "kind": "character",
            "pos": list(fallback[0][0]["pos"]), "yaw": fallback[0][0]["yaw"],
            "pitch": fallback[0][0]["pitch"], "scale": [0.65, 1.75, 0.45],
            "color": "#4ea8de", "label": "Character", "path": fallback[0],
            "_action": low, "_mention": 0, "_group": None, "_groups": [],
            "_travels": bool(_TRAVEL_VERBS.search(low)),
        })
        if fallback[1]:
            objects[0]["_destination"] = fallback[1].get("label")

    # The shot's own beat line times the actors: a pose described at 3.0 s in
    # a 6.0 s shot is keyed at 0.5, not at the end of one whole-action path. A
    # shot with no timed beat keeps the path read from the shot text.
    _apply_beat_timing(objects, beats, duration, start_state, end_state)

    # Aim a turn, look or walk at the person or camera the clause names. A
    # pronoun target is resolved against the whole cast ("him" finds the man,
    # "her" the woman); a named target finds that character's stand-in. A
    # prop named in a later sentence gives a walk its mark and a turn its
    # heading, but is never borrowed from another actor's sentence.
    _apply_character_targets(objects)
    for actor in objects:
        if actor.get("_destination") or actor.get("_face_prop"):
            continue
        fallback_prop = _separate_prop_target(actor, low, groups)
        if not fallback_prop:
            continue
        if actor.get("_travels"):
            actor["_destination"] = fallback_prop
        else:
            actor["_face_prop"] = fallback_prop

    # Stage every prop the shot names. Placement is relative: the cast's marks
    # and paths are obstacles, and each placed prop becomes an obstacle for the
    # next one. A destination named after toward/to/into goes in the actor's
    # path; a seated actor's table sits in front of them; tabletop props sit on
    # the table instead of the floor. A prop-only or empty shot still needs a
    # staging mark for the camera, without that mark becoming a scene object.
    staging_anchor = {
        "name": "Scene", "kind": "box", "pos": [0.0, 0.0, 0.0],
        "yaw": 0.0, "pitch": 0.0, "scale": [1.0, 1.8, 1.0],
        "color": "#f4a261", "label": "",
    }
    primary = objects[0] if objects else staging_anchor
    destination = _destination_in(low)
    cast = list(objects)
    placed = []
    background_index = 0
    prop_index = 0
    prop_groups = _prop_groups(low, cast=resolved_cast)
    prop_groups = ([group for group in prop_groups if group["label"] in _PROP_BACKGROUND]
                   + [group for group in prop_groups if group["label"] not in _PROP_BACKGROUND])
    carried_count = {}
    for group in prop_groups:
        for occurrence_index in range(group["count"]):
            entry = {
                "name": "%s_%d" % (group["label"], prop_index + 1),
                "kind": group["kind"], "pos": [0.0, 0.0, 0.0],
                "yaw": 0.0, "pitch": 0.0, "scale": list(group["scale"]),
                "color": group["color"], "label": group["label"],
                "_start": group["start"],
            }
            if group.get("prop"):
                # The project prop this stand-in belongs to, so the Blocking
                # tab can show and change that prop's own pick on the object.
                entry["prop"] = group["prop"]
            # One scene, one set: a prop the earlier shots staged keeps its
            # mark, unless this shot's own words move it to a new place.
            seen = carried_count.get(group["label"], 0)
            carried_count[group["label"]] = seen + 1
            remembered_prop = None
            if not _prop_restaged(low, group["label"]):
                remembered_prop = _layout_prop_entry(
                    layout, group["label"], seen)
            if remembered_prop is not None:
                entry["pos"] = _layout_pos(remembered_prop.get("pos")) or [0.0, 0.0, 0.0]
                scale = remembered_prop.get("scale")
                if isinstance(scale, list) and len(scale) >= 3:
                    entry["scale"] = [round(float(value), 3) for value in scale[:3]]
                entry["yaw"] = float(remembered_prop.get("yaw") or 0.0)
                entry["_carried"] = True
            else:
                entry["pos"] = _find_prop_spot(
                    entry, cast, placed, primary, destination=destination,
                    background_index=background_index, slot=prop_index,
                )
                if group.get("cluster"):
                    # A carpet or patch is a ground spread below the lead, not
                    # a row of blobs on one mark.
                    columns = 4
                    spacing = 1.6
                    column = occurrence_index % columns
                    row = occurrence_index // columns
                    entry["pos"] = [
                        round(float(primary["pos"][0])
                              + (column - (columns - 1) / 2.0) * spacing, 2),
                        0.0,
                        round(float(primary["pos"][2]) - 0.8 - row * spacing, 2),
                    ]
            if group["label"] in _PROP_BACKGROUND:
                background_index += 1
            if group["label"] == "Vehicle" and not entry.get("_carried"):
                # A car parked broadside reads as a car; nose-on it is a box.
                entry["yaw"] = round(math.pi * 0.5, 4)
            placed.append(entry)
            prop_index += 1
        if (group["label"] == "Vehicle" and group["count"] > 1
                and not any(obj.get("_carried") for obj in placed
                            if obj.get("label") == "Vehicle")):
            # Several cars read as a parking row behind the actors instead of
            # a scattered group that forces an extreme wide to keep in frame.
            vehicles = [obj for obj in placed if obj["label"] == "Vehicle"]
            others = [obj for obj in placed if obj["label"] != "Vehicle"]
            spacing = 5.0
            for row_z in (-4.0, -5.2, -6.4):
                row = []
                for number, obj in enumerate(vehicles):
                    x = (float(primary["pos"][0])
                         + (number - (len(vehicles) - 1) / 2.0) * spacing)
                    row.append((obj, x, row_z))
                if all(_spot_is_clear(x, z, _object_radius(obj), cast, others)
                       for obj, x, z in row):
                    for obj, x, z in row:
                        obj["pos"] = [round(x, 2), 0.0, round(z, 2)]
                    break

    surfaces = [obj for obj in placed if obj["label"] in _PROP_SURFACE]
    tabletop = [obj for obj in placed
                if obj["label"] in _PROP_TABLETOP and not obj.get("_carried")]
    if surfaces and tabletop:
        # Give each place setting to the surface it is mentioned with, not all
        # of them to the first table in the shot.
        for surface in surfaces:
            surface["_tabletop"] = []
        for obj in tabletop:
            before = [surface for surface in surfaces
                      if surface["_start"] <= obj["_start"]]
            (before[-1] if before else surfaces[0])["_tabletop"].append(obj)
        for surface in surfaces:
            _layout_tabletop(surface, surface.pop("_tabletop"), primary)

    chairs = [obj for obj in placed if obj["label"] in ("Chair", "Stool")]
    tables = [obj for obj in placed if obj["label"] in _PROP_SURFACE]
    if chairs and tables:
        for number, chair in enumerate(chairs):
            # Seat a chair at the table it follows in the shot text.
            before = [table for table in tables
                      if table["_start"] <= chair["_start"]]
            table = before[-1] if before else tables[0]
            others = [obj for obj in placed if obj is not table and obj not in chairs]
            candidates = (
                (table["pos"][0], table["pos"][2] + 0.95),
                (table["pos"][0] + 1.20, table["pos"][2]),
                (table["pos"][0] - 1.20, table["pos"][2]),
                (table["pos"][0], table["pos"][2] - 0.95),
            )
            x, z = candidates[number % len(candidates)]
            if _spot_is_clear(x, z, _object_radius(chair), cast, others):
                chair["pos"] = [round(x, 2), 0.0, round(z, 2)]

    # The body follows the words: a seated actor goes onto the seat its own
    # clause names, and a character the shot puts on a screen is drawn on the
    # screen. Both run before the cast is joined to the set, so the camera
    # frames the arrangement the shot actually describes.
    _seat_actors(cast, placed, text)
    # The previous end state only carries inside the same place. A location
    # cut gives this shot its own set, so no old screen or seat follows.
    same_place = _same_location(heading, previous_heading)
    if same_place:
        _apply_end_state_continuity(
            cast, placed, staging_text, previous, cast=cast,
        )
    _anchor_screen_actors(cast, placed, text)
    # A named colossal or elder tree is the set's scale, not a garden sapling.
    # A hundred feet is about thirty metres: at twelve the tree read as a
    # garden pine in the previz and the render ignored the scale word. A moss
    # curtain hangs from a low branch instead of floating above the lens.
    if re.search(r"\b(colossal|giant|huge|massive|elder)\b", low):
        for obj in placed:
            if obj.get("label") == "Tree":
                # Height is thirty metres; width stays a trunk's, or the
                # camera at the wide mark stands inside the canopy.
                obj["scale"] = [6.0, 30.0, 6.0]
            elif obj.get("label") == "Moon-Moss Curtain":
                obj["pos"][1] = 6.0
    for obj in placed:
        obj.pop("_start", None)
        obj.pop("_carried", None)
    objects = cast + placed
    # The previous shot's end state is a second source, behind this shot's own
    # text, and only inside the same place. See ``_apply_screen_continuity``.
    if same_place:
        _apply_screen_continuity(objects, staging_text, previous)
        _prune_duplicate_objects(objects)
        _carry_actor_elevation(
            objects, staging_text, previous, heading, previous_heading,
            cast=cast,
        )
        _carry_actor_support(objects, previous, staging_text)
        _carry_actor_props(objects, previous, staging_text, cast)
    # A carried mark can land on a body or another prop. Push the set apart
    # before the camera frames it, so a room reads as a room and not a pile.
    # A stack the shot's own words name is kept.
    _separate_marks(objects, text=staging_text)

    # A shot that states a height above the floor is not on the ground. Raise
    # the lead and stage the branch the words name, so the previz and the
    # ControlNet keep the shot's altitude instead of flattening it.
    height = _height_above_floor(low)
    if height is not None and objects:
        lead_actor = objects[0]
        lead_actor["pos"][1] = round(float(lead_actor["pos"][1]) + height, 3)
        for key in lead_actor.get("path") or []:
            if isinstance(key, dict) and isinstance(key.get("pos"), list):
                key["pos"][1] = round(float(key["pos"][1]) + height, 3)
        path = lead_actor.get("path") or []
        start = path[0]["pos"] if path else lead_actor["pos"]
        end = path[-1]["pos"] if path else lead_actor["pos"]
        dx = abs(float(end[0]) - float(start[0]))
        dz = abs(float(end[2]) - float(start[2]))
        if dz >= dx:
            branch_scale = [1.4, 0.4, round(max(4.0, dz + 2.0), 2)]
        else:
            branch_scale = [round(max(4.0, dx + 2.0), 2), 0.4, 1.4]
        objects.append({
            "name": "Branch_1", "kind": "box", "label": "Branch",
            "pos": [
                round((float(start[0]) + float(end[0])) / 2.0, 2),
                round(height - 0.2, 2),
                round((float(start[2]) + float(end[2])) / 2.0, 2),
            ],
            "yaw": 0.0, "pitch": 0.0, "scale": branch_scale,
            "color": "#365314", "pose": "stand",
        })

    primary = objects[0] if objects else staging_anchor
    # The camera phrase, not the action line, names the framing. The full text
    # is still the fallback for a hand-written prompt that has no camera field.
    # The opening distance is also used to keep a desk out of a close lens.
    focus = camera_text or text
    distance = _CAMERA_FRAMES.get(
        _shot_camera_size(focus), (5.4, 45.0),
    )[0]
    # A destination prop is a mark, not scenery: an actor whose own clause
    # names it walks to its near face; a look or turn at it only faces it.
    # This keeps "walks toward the red car" approaching the car, and keeps
    # "looks at the car" from walking there.
    for actor in objects:
        label = actor.pop("_destination", None)
        if not label:
            continue
        target = next((obj for obj in placed if obj.get("label") == label), None)
        if target is None or label == "AerialProp":
            continue
        path = actor.get("path")
        if not isinstance(path, list) or len(path) < 2:
            continue
        actor_radius = max(float(actor["scale"][0]),
                           float(actor["scale"][2])) * 0.5
        reach = _prop_depth_reach(target) + actor_radius + 0.40
        end_x = float(target["pos"][0])
        face_yaw = round(_facing_yaw(
            end_x - float(path[0]["pos"][0]),
            float(target["pos"][2]) - float(path[0]["pos"][2]),
        ), 3)
        if actor.get("_travels"):
            end_z = float(target["pos"][2]) + reach
            end_z = min(end_z, float(actor["pos"][2]) + distance - 1.2)
            # Face the prop's centre from the arrival mark, not the direction
            # of travel: a destination off to one side still ends face-on.
            walk_yaw = round(_facing_yaw(
                float(target["pos"][0]) - end_x,
                float(target["pos"][2]) - end_z,
            ), 3)
            for waypoint in path:
                if float(waypoint.get("time") or 0.0) >= 0.5:
                    waypoint["pos"] = [
                        round(end_x, 3), waypoint["pos"][1], round(end_z, 3),
                    ]
                    waypoint["yaw"] = walk_yaw
            actor["pos_end"] = list(path[-1]["pos"])
        else:
            for waypoint in path:
                if float(waypoint.get("time") or 0.0) >= 0.5:
                    waypoint["yaw"] = face_yaw

    _apply_prop_facing(objects)
    for actor in objects:
        for key in ("_action", "_mention", "_group", "_groups", "_travels"):
            actor.pop(key, None)
        path = actor.get("path")
        if isinstance(path, list):
            for waypoint in path:
                if isinstance(waypoint, dict):
                    waypoint.pop("_getup", None)

    # Keep a named desk or table out of the lens on a very close shot. The
    # lens comes from the camera field, so this uses that opening distance.
    for obj in placed:
        if obj["label"] in _PROP_BACKGROUND or obj["label"] == "AerialProp":
            continue
        reach = _prop_depth_reach(obj)
        if (float(obj["pos"][1]) < 1.2
                and float(obj["pos"][2]) + reach > primary["pos"][2] + distance - 0.9):
            obj["pos"][2] = round(primary["pos"][2] + distance - 0.9 - reach, 2)

    _prune_duplicate_objects(objects)
    _ensure_actor_supports(objects, staging_text)
    _stage_missing_cast_props(objects, staging_text, resolved_cast)
    _prune_duplicate_staged_props(objects, staging_text)
    # The staging is final now. Build the camera keys from the camera field
    # only, so description and action words cannot change the framing.
    keyframes = _blocking_camera_keys(
        objects, camera=camera_text, text=text, beats=beats, duration=duration,
    )
    scene = normalize_scene({"env": env, "objects": objects, "keyframes": keyframes})
    _hide_unmentioned_blockers(scene, staging_text)
    return scene


LLM_BLOCKING_SYSTEM_PROMPT = """You are a 3D blocking compiler for a film previz stage.
Turn one shot into a single valid JSON object. No markdown, no commentary.

COORDINATE SYSTEM (Three.js right-handed, metres):
- Ground is Y = 0. +Y is up. The camera sits at positive Z and looks toward -Z.
- X is stage right. Background objects sit at negative Z.

SCHEMA:
{"env": {"interior": false, "skyColor": "#161b26", "groundColor": "#1f2937", "keyLightColor": "#ffffff"},
 "objects": [{"name": "JACK", "label": "JACK", "kind": "character", "color": "#4ea8de",
              "pos": [0, 0, 0], "yaw": 0, "pitch": 0, "pose": "stand",
              "scale": [0.65, 1.75, 0.45],
              "path": [{"time": 0, "pos": [-1, 0, 0], "yaw": 0, "pitch": 0, "pose": "walk"},
                       {"time": 1, "pos": [1, 0, 0], "yaw": 0, "pitch": 0, "pose": "walk"}]}],
 "keyframes": [{"time": 0, "pos": [0, 1.6, 6], "yaw": 0, "pitch": -0.05, "fov": 45},
               {"time": 1, "pos": [0, 1.6, 4], "yaw": 0, "pitch": -0.05, "fov": 45}]}

RULES:
1. "kind" is one of: character, quadruped, box, cylinder, tree, dodeca, cone.
2. Stage only the shot's own characters, props and places. A place shapes env;
   it is never a person. A prop is never a person.
3. A grounded object has pos Y 0. A tabletop item sits at the surface height.
4. Give 2 to 8 camera keyframes. They are rebuilt from the Camera phrase
   after staging, so follow that phrase in order: one beat per move, with a
   middle key for an arc. Aim each key at the subject.
5. A walking character gets a 2 to 5 point path; a static object has no path.
6. Scale is metres [width, height, depth]. Keep people near [0.65, 1.75, 0.45].
7. A timed beat is a place in the shot: put the pose it describes at that
   stamp's time (3 s of a 6 s shot is time 0.5). A beat that names nobody is
   the lead's action. A shot with no timed beat uses the shot text alone.
8. Give each character key a pose: stand, idle, sit, kneel, crouch, lie, jump,
   climb, dance, walk or run. A seated or lying key stays low. A character
   the shot shows on a screen is small and sits on the screen, not on the
   room floor.
"""


def blocking_llm_prompt(text, cast=None, camera="", duration=6.0, beats=""):
    """The one prompt the Models tab's text model answers for Blocking.

    The writer's Local: encoder and its Ollama path both take a single string,
    so the schema and the shot are joined here. ``cast`` only names the shot's
    resolved <Subject N> people; the normalizer still enforces that a place or
    a prop is never staged as a person. ``beats`` is the shot's own timed beat
    line, so the model places each action at its time in the shot.
    """
    names = [
        str(entry.get("name") or "").strip()
        for entry in (cast or [])
        if isinstance(entry, dict)
        and str(entry.get("kind") or "") == "character"
        and str(entry.get("name") or "").strip()
    ]
    user = ["Shot duration: %.1f seconds." % float(duration or 6.0)]
    if str(camera or "").strip():
        user.append("Camera phrase: %s" % str(camera).strip())
    if str(beats or "").strip():
        user.append(
            "Timed beats (put each action at its stamp's time in the shot):\n%s"
            % str(beats).strip()
        )
    if names:
        user.append("Resolved characters: %s" % ", ".join(sorted(set(names))))
    user.append("Shot:\n%s" % str(text or "").strip())
    return LLM_BLOCKING_SYSTEM_PROMPT + "\n\n" + "\n".join(user)


def _extract_llm_object(text):
    """The JSON object in a model reply, without fences or think block."""
    cleaned = re.sub(
        r"<think.*?</think\s*>", "", str(text or ""), flags=re.DOTALL,
    ).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start:end + 1]
    return json.loads(cleaned)


def scene_from_llm(reply, cast=None):
    """An LLM reply turned into a Blocking scene, clamped by the normalizer.

    The reply must carry a camera key, or the call raises so the caller can
    fall back to the offline builder. ``cast`` is the shot's resolved cast:
    a name it marks as a place or prop is never staged as a person.
    """
    raw = _extract_llm_object(reply)
    keyframes = raw.get("keyframes") if isinstance(raw, dict) else None
    if not isinstance(keyframes, list) or not any(
            isinstance(key, dict) for key in keyframes):
        raise ValueError("the Blocking LLM reply has no camera keys")
    scene = normalize_scene(raw)
    # A resolved place or prop is never a person, whatever the model wrote.
    non_people = {
        str(entry.get("name") or "").casefold()
        for entry in (cast or [])
        if isinstance(entry, dict)
        and str(entry.get("kind") or "") in ("prop", "location")
        and str(entry.get("name") or "").strip()
    }
    if non_people:
        scene["objects"] = [
            obj for obj in scene["objects"]
            if not (obj.get("kind") in ("character", "quadruped")
                    and str(obj.get("label") or obj.get("name") or "").casefold()
                    in non_people)
        ]
    return scene


def _heuristic_subject(name, quadruped, start, height, color, low, index,
                       start_state="", end_state="", width=None, depth=None,
                       action=None, label=None, mention=None, group=None,
                       groups=None):
    """One character stand-in, with the action its own clause describes.

    ``action`` is the sentence around this character's mention, so a lead and
    a supporting actor each play their own beat instead of every body sharing
    the first verb. Frame-left/frame-right states still only move the lead.
    """
    start = list(start)
    start_side = _frame_side(start_state) if index == 0 else 0
    end_side = _frame_side(end_state) if index == 0 else 0
    scale = _character_scale(height, quadruped)
    if width is not None:
        scale[0] = round(float(width), 2)
    if depth is not None:
        scale[2] = round(float(depth), 2)
    window = action if action is not None else (low if index == 0 else "")
    path, destination = _action_path(
        window, start, start_side, end_side, quadruped,
    )
    entry = {
        "name": name,
        "kind": "quadruped" if quadruped else "character",
        "pos": list(path[0]["pos"]),
        "yaw": path[0]["yaw"],
        "pitch": path[0]["pitch"],
        "pose": path[0].get("pose") or "stand",
        "scale": scale,
        "color": color,
        "label": label or name.split("_")[0],
        "path": path,
        "_action": window,
        "_mention": int(mention or 0),
        "_group": group,
        "_groups": list(groups or []),
        "_travels": bool(_TRAVEL_VERBS.search(window)),
    }
    if destination:
        entry["_destination"] = destination.get("label")
    return entry


# ---------------------------------------------------------------------------
# Interpolation (the previz node's spline maths).
# ---------------------------------------------------------------------------
def _catmull_rom(p0, p1, p2, p3, t):
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def _eval_spline_vec3(keys, norm_t, field):
    if not keys:
        return np.array([0.0, 1.6, 6.0], dtype=np.float64)
    keys = sorted(keys, key=lambda key: key["time"])
    if len(keys) == 1 or norm_t <= keys[0]["time"]:
        return np.array(keys[0][field], dtype=np.float64)
    if norm_t >= keys[-1]["time"]:
        return np.array(keys[-1][field], dtype=np.float64)
    idx = 0
    for index in range(len(keys) - 1):
        if keys[index]["time"] <= norm_t <= keys[index + 1]["time"]:
            idx = index
            break
    t0, t1 = keys[idx]["time"], keys[idx + 1]["time"]
    local_t = (norm_t - t0) / max(1e-6, (t1 - t0))
    p0 = np.array(keys[max(0, idx - 1)][field], dtype=np.float64)
    p1 = np.array(keys[idx][field], dtype=np.float64)
    p2 = np.array(keys[idx + 1][field], dtype=np.float64)
    p3 = np.array(keys[min(len(keys) - 1, idx + 2)][field], dtype=np.float64)
    return _catmull_rom(p0, p1, p2, p3, local_t)


def _eval_scalar(keys, norm_t, field, default=50.0, is_angle=False):
    if not keys:
        return default
    keys = sorted(keys, key=lambda key: key["time"])
    if len(keys) == 1 or norm_t <= keys[0]["time"]:
        return float(keys[0].get(field, default))
    if norm_t >= keys[-1]["time"]:
        return float(keys[-1].get(field, default))
    for index in range(len(keys) - 1):
        if keys[index]["time"] <= norm_t <= keys[index + 1]["time"]:
            t0, t1 = keys[index]["time"], keys[index + 1]["time"]
            local_t = (norm_t - t0) / max(1e-6, (t1 - t0))
            v0 = float(keys[index].get(field, default))
            v1 = float(keys[index + 1].get(field, default))
            if is_angle:
                diff = ((v1 - v0 + math.pi) % (2 * math.pi)) - math.pi
                return v0 + diff * local_t
            return v0 + (v1 - v0) * local_t
    return default


def _eval_object_transform(obj, norm_t):
    base_yaw = float(obj.get("yaw", 0.0))
    base_pitch = float(obj.get("pitch", 0.0))
    path = obj.get("path")
    if isinstance(path, list) and len(path) >= 1:
        pos = _eval_spline_vec3(path, norm_t, "pos")
        yaw = _eval_scalar(path, norm_t, "yaw", base_yaw, is_angle=True)
        pitch = _eval_scalar(path, norm_t, "pitch", base_pitch)
        return pos, yaw, pitch
    pos = np.array(obj.get("pos", [0.0, 0.0, 0.0]), dtype=np.float64)
    if "pos_end" in obj:
        end = np.array(obj["pos_end"], dtype=np.float64)
        pos = pos + (end - pos) * norm_t
    return pos, base_yaw, base_pitch


def camera_at(scene, norm_t):
    """The camera pose one scene has at a normalised time."""
    keys = scene.get("keyframes", [])
    return {
        "pos": _eval_spline_vec3(keys, norm_t, "pos"),
        "yaw": _eval_scalar(keys, norm_t, "yaw", 0.0, is_angle=True),
        "pitch": _eval_scalar(keys, norm_t, "pitch", -0.08),
        "fov": _eval_scalar(keys, norm_t, "fov", 45.0),
    }


# ---------------------------------------------------------------------------
# Geometry.
# ---------------------------------------------------------------------------
def _hex_to_rgb01(value):
    text = (value or "#4ea8de").lstrip("#")
    if len(text) == 6:
        return np.array(
            [int(text[index:index + 2], 16) / 255.0 for index in (0, 2, 4)],
            dtype=np.float32,
        )
    return np.array([0.3, 0.65, 0.87], dtype=np.float32)


def _local_point_to_world(local, pivot, yaw, pitch):
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rotation = np.array([
        [cy, sy * sp, sy * cp],
        [0.0, cp, -sp],
        [-sy, cy * sp, cy * cp],
    ], dtype=np.float64)
    return (rotation @ local) + pivot


def _transform_local_tris(local_tris, pos, yaw, pitch, seg_id=None):
    pivot = np.asarray(pos, dtype=np.float64)
    out = []
    for tri in local_tris:
        points = [_local_point_to_world(np.asarray(point, dtype=np.float64), pivot, yaw, pitch)
                  for point in tri[:3]]
        out.append((points[0], points[1], points[2], tri[3],
                    tri[4] if seg_id is None else seg_id))
    return out


def _make_box_tris(center, size, color, seg_id=0):
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    verts = np.array([
        [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
        [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
    ], dtype=np.float64)
    quads = ((0, 1, 2, 3), (5, 4, 7, 6), (1, 5, 6, 2),
             (4, 0, 3, 7), (3, 2, 6, 7), (4, 5, 1, 0))
    tris = []
    for a, b, c, d in quads:
        tris.append((verts[a], verts[b], verts[c], color, seg_id))
        tris.append((verts[a], verts[c], verts[d], color, seg_id))
    return tris


def _make_cylinder_tris(base, radius_top, radius_bot, height, segments, color, seg_id=0):
    bx, by, bz = base
    y0, y1 = by, by + height
    tris = []
    for index in range(segments):
        a0 = 2.0 * math.pi * index / segments
        a1 = 2.0 * math.pi * (index + 1) / segments
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        p00 = np.array([bx + radius_bot * s0, y0, bz + radius_bot * c0])
        p10 = np.array([bx + radius_bot * s1, y0, bz + radius_bot * c1])
        p11 = np.array([bx + radius_top * s1, y1, bz + radius_top * c1])
        p01 = np.array([bx + radius_top * s0, y1, bz + radius_top * c0])
        tris.append((p00, p10, p11, color, seg_id))
        if radius_top > 1e-4:
            tris.append((p00, p11, p01, color, seg_id))
            tris.append((np.array([bx, y1, bz]), p01, p11, color, seg_id))
        tris.append((np.array([bx, y0, bz]), p10, p00, color, seg_id))
    return tris


def _make_sphere_tris(center, radius, rings, sectors, color, seg_id=0):
    cx, cy, cz = center
    tris = []
    for ring in range(rings):
        phi0 = math.pi * (ring / rings - 0.5)
        phi1 = math.pi * ((ring + 1) / rings - 0.5)
        y0, r0 = math.sin(phi0) * radius, math.cos(phi0) * radius
        y1, r1 = math.sin(phi1) * radius, math.cos(phi1) * radius
        for sector in range(sectors):
            th0 = 2.0 * math.pi * sector / sectors
            th1 = 2.0 * math.pi * (sector + 1) / sectors
            p00 = np.array([cx + r0 * math.sin(th0), cy + y0, cz + r0 * math.cos(th0)])
            p10 = np.array([cx + r0 * math.sin(th1), cy + y0, cz + r0 * math.cos(th1)])
            p11 = np.array([cx + r1 * math.sin(th1), cy + y1, cz + r1 * math.cos(th1)])
            p01 = np.array([cx + r1 * math.sin(th0), cy + y1, cz + r1 * math.cos(th0)])
            if ring > 0:
                tris.append((p00, p10, p11, color, seg_id))
            if ring < rings - 1:
                tris.append((p00, p11, p01, color, seg_id))
    return tris


def _shade(color, factor):
    """A darker or lighter copy of a stand-in's colour, for its details."""
    return np.clip(np.asarray(color, dtype=np.float32) * float(factor), 0.0, 1.0)


# A hero mesh is a hand-made .glb file: the pack reads it without a glTF
# package, so the depth pass needs nothing that ComfyUI does not already have.
# Only the plain binary form is read. A Draco or meshopt file needs a decoder
# this file cannot ship, so it draws the plain box like a missing file.
_GLB_COMPONENTS = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I",
                   5126: "f"}
_GLB_TYPES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_GLB_UNSUPPORTED = ("KHR_draco_mesh_compression", "EXT_meshopt_compression")
#: The depth pass thins a heavy mesh to this many triangles. A hero prop of
#: 100k triangles would cost minutes per shot in a numpy rasterizer, and the
#: guide only needs the silhouette.
MESH_MAX_TRIANGLES = 6000
_GLB_CACHE = {}


def _glb_chunks(raw):
    """The glTF document and the binary buffer of one .glb file."""
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError("not a .glb file")
    version, length = struct.unpack("<II", raw[4:12])
    if version != 2:
        raise ValueError("only glTF version 2 is supported")
    offset = 12
    end = min(len(raw), 12 + int(length))
    document, binary = None, b""
    while offset + 8 <= end:
        chunk_length, chunk_type = struct.unpack("<I4s", raw[offset:offset + 8])
        start = offset + 8
        stop = min(end, start + int(chunk_length))
        if chunk_type == b"JSON":
            document = json.loads(raw[start:stop].decode("utf-8"))
        elif chunk_type == b"BIN\x00":
            binary = raw[start:stop]
        offset = start + int(chunk_length)
        offset += (4 - offset % 4) % 4
    if not isinstance(document, dict):
        raise ValueError("the .glb holds no glTF document")
    return document, binary


def _glb_accessor(document, binary, index):
    """One accessor's values, as rows of numbers."""
    accessors = document.get("accessors") or []
    views = document.get("bufferViews") or []
    accessor = accessors[int(index)]
    view = views[int(accessor.get("bufferView") or 0)]
    code = _GLB_COMPONENTS[int(accessor.get("componentType") or 5126)]
    width = _GLB_TYPES[str(accessor.get("type") or "SCALAR")]
    size = struct.calcsize(code)
    count = int(accessor.get("count") or 0)
    stride = int(view.get("byteStride") or 0) or size * width
    base = int(view.get("byteOffset") or 0) + int(accessor.get("byteOffset") or 0)
    if count <= 0 or base < 0 or base + stride * (count - 1) + size * width > len(binary):
        raise ValueError("the .glb buffer is shorter than its accessor")
    if stride == size * width:
        flat = np.frombuffer(
            binary, dtype=np.dtype(code), count=count * width, offset=base,
        )
        return flat.astype(np.float64).reshape(count, width)
    values = np.empty((count, width), dtype=np.float64)
    for row in range(count):
        values[row] = struct.unpack_from(
            "<%d%s" % (width, code), binary, base + row * stride,
        )
    return values


def _glb_node_matrix(node):
    """One node's local transform, ready for ``matrix @ point``."""
    matrix = node.get("matrix")
    if isinstance(matrix, (list, tuple)) and len(matrix) == 16:
        # glTF stores a matrix in column-major order.
        return np.array(matrix, dtype=np.float64).reshape(4, 4).T
    translate = np.array(node.get("translation") or [0.0, 0.0, 0.0], dtype=np.float64)
    scale = np.array(node.get("scale") or [1.0, 1.0, 1.0], dtype=np.float64)
    quat = np.array(node.get("rotation") or [0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    length = float(np.linalg.norm(quat)) or 1.0
    x, y, z, w = quat / length
    rotation = np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64) * scale[None, :]
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translate
    return transform


def _glb_world_triangles(document, binary):
    """Every triangle of a glTF document, in the file's own world space."""
    meshes = document.get("meshes") or []
    nodes = document.get("nodes") or []
    scenes = document.get("scenes") or []
    roots = [int(index) for index in (
        (scenes[0].get("nodes") if scenes else None) or []
    )]
    if not roots:
        children = {
            int(child) for node in nodes for child in (node.get("children") or [])
        }
        roots = [index for index in range(len(nodes)) if index not in children]
    chunks = []
    stack = [(index, np.eye(4, dtype=np.float64)) for index in reversed(roots)]
    while stack:
        index, parent = stack.pop()
        if not 0 <= index < len(nodes):
            continue
        node = nodes[index]
        transform = parent @ _glb_node_matrix(node)
        mesh_index = node.get("mesh")
        if mesh_index is not None and 0 <= int(mesh_index) < len(meshes):
            for primitive in meshes[int(mesh_index)].get("primitives") or []:
                if int(primitive.get("mode", 4)) != 4:
                    continue
                attributes = primitive.get("attributes") or {}
                if "POSITION" not in attributes:
                    continue
                points = _glb_accessor(document, binary, attributes["POSITION"])
                if points.shape[1] < 3:
                    continue
                if primitive.get("indices") is not None:
                    flat = _glb_accessor(document, binary, primitive["indices"])
                    faces = flat.reshape(-1).astype(np.int64)
                    faces = faces[:len(faces) // 3 * 3].reshape(-1, 3)
                else:
                    faces = np.arange(len(points), dtype=np.int64).reshape(-1, 3)
                if not len(faces):
                    continue
                world = points[:, :3] @ transform[:3, :3].T + transform[:3, 3]
                chunks.append((world, faces))
        stack.extend(
            (int(child), transform) for child in reversed(node.get("children") or [])
        )
    if not chunks:
        raise ValueError("the .glb holds no triangles")
    return chunks


def _fit_mesh(chunks):
    """Fit a mesh into the blocking unit box: x/z centred, y from the floor."""
    vertices = np.concatenate([chunk[0] for chunk in chunks], axis=0)
    faces = []
    base = 0
    for world, local in chunks:
        faces.append(local + base)
        base += len(world)
    faces = np.concatenate(faces, axis=0)
    low = np.min(vertices, axis=0)
    high = np.max(vertices, axis=0)
    span = float(np.max(np.maximum(high - low, 1e-6)))
    fitted = (vertices - (low + high) * 0.5) / span
    fitted[:, 1] -= float(np.min(fitted[:, 1]))
    return fitted, faces


def mesh_triangles(path):
    """The cached triangles of one .glb, or ``None`` when it cannot be read.

    A hero prop is optional: a missing, unreadable or compressed file draws
    the object's plain box. The editor falls back the same way, so the stage
    and the depth guide never show two shapes for one object.
    """
    text = str(path or "").strip()
    if not text:
        return None
    if not os.path.isabs(text):
        text = os.path.join(os.path.dirname(os.path.abspath(__file__)), text)
    text = os.path.abspath(text)
    if not text.lower().endswith(".glb"):
        return None
    try:
        stat = os.stat(text)
    except OSError:
        return None
    key = (text, int(stat.st_mtime_ns), int(stat.st_size))
    cached = _GLB_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        with open(text, "rb") as handle:
            raw = handle.read()
        document, binary = _glb_chunks(raw)
        if any(
            name in (document.get("extensionsRequired") or [])
            for name in _GLB_UNSUPPORTED
        ):
            return None
        vertices, faces = _fit_mesh(_glb_world_triangles(document, binary))
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error):
        return None
    if len(faces) > MESH_MAX_TRIANGLES:
        # Even thinning keeps a triangle of every step of the file, so a prop
        # keeps its outline instead of losing one end of itself.
        step = len(faces) // MESH_MAX_TRIANGLES + 1
        faces = faces[::step]
    if len(_GLB_CACHE) > 16:
        _GLB_CACHE.clear()
    _GLB_CACHE[key] = (vertices, faces)
    return vertices, faces


def _mesh_local_tris(path, sx, sy, sz, color, seg_id):
    """One hero mesh's triangles at the object's real size."""
    mesh = mesh_triangles(path)
    if mesh is None:
        return []
    vertices, faces = mesh
    points = vertices * np.array([sx, sy, sz], dtype=np.float64)
    return [
        (points[face[0]], points[face[1]], points[face[2]], color, seg_id)
        for face in faces
    ]


# ---------------------------------------------------------------------------
# Articulated Blocking rigs
# ---------------------------------------------------------------------------
# Characters and quadrupeds are jointed stand-ins. A pose key selects a clip:
# idle, walk, sit, stand, lie and the older Blocking poses. Changes between
# keys cross-fade joint angles over the last share of the shot before the key.
# The same numbers drive the Three.js preview in js/film_auteur_blocking.js.
RIG_BLEND_WINDOW = 0.12
RIG_MOVE_START = 0.10
RIG_MOVE_FULL = 0.45
RIG_LOCO_CLIPS = ("walk", "run", "climb")

RIG_CHARACTER_THIGH = 0.26
RIG_CHARACTER_SHIN = 0.22
RIG_CHARACTER_TORSO = 0.28
RIG_CHARACTER_NECK = 0.165
RIG_CHARACTER_UP_ARM = 0.16
RIG_CHARACTER_FORE_ARM = 0.16
RIG_QUAD_UPPER = 0.20
RIG_QUAD_LOWER = 0.20
RIG_QUAD_NECK = 0.24
RIG_QUAD_BODY_HALF = 0.27

_RIG_CHARACTER_DEFAULT = {
    "bodyX": 0.0, "hipY": 0.48, "torso": 0.0, "head": 0.0,
    "hipL": 0.0, "hipR": 0.0, "kneeL": 0.0, "kneeR": 0.0,
    "armL": 0.0, "armR": 0.0, "elbowL": 0.08, "elbowR": 0.08,
    "rootTilt": 0.0,
}
_RIG_QUADRUPED_DEFAULT = {
    "bodyX": 0.0, "bodyY": 0.56, "bodyTilt": 0.0, "neck": 0.70,
    "tail": 0.35, "frontHipL": 0.0, "frontHipR": 0.0,
    "hindHipL": 0.0, "hindHipR": 0.0, "frontKneeL": 0.04,
    "frontKneeR": 0.04, "hindKneeL": 0.04, "hindKneeR": 0.04,
    "rootTilt": 0.0,
}


def _rig_smoothstep(value):
    u = max(0.0, min(1.0, float(value or 0.0)))
    return u * u * (3.0 - 2.0 * u)


def _rig_blend_states(first, second, amount):
    """Linear blend of two joint-state dicts; the caller eases the amount."""
    u = max(0.0, min(1.0, float(amount or 0.0)))
    out = {}
    for key, left in first.items():
        right = float(second.get(key, left))
        out[key] = float(left) + (right - float(left)) * u
    return out


def _rig_character_drop(hip, knee):
    return (RIG_CHARACTER_THIGH * math.cos(hip)
            + RIG_CHARACTER_SHIN * math.cos(hip - knee))


def _rig_quad_drop(hip, knee):
    return RIG_QUAD_UPPER * math.cos(hip) + RIG_QUAD_LOWER * math.cos(hip - knee)


def _rig_quad_body_y(state):
    """Place the quadruped body so the lowest foot rests on the floor."""
    tilt = float(state.get("bodyTilt") or 0.0)
    rise = math.sin(tilt) * 0.20
    drops = (
        _rig_quad_drop(state["frontHipL"], state["frontKneeL"]) + 0.16 - rise,
        _rig_quad_drop(state["frontHipR"], state["frontKneeR"]) + 0.16 - rise,
        _rig_quad_drop(state["hindHipL"], state["hindKneeL"]) + 0.16 + rise,
        _rig_quad_drop(state["hindHipR"], state["hindKneeR"]) + 0.16 + rise,
    )
    return max(drops)


def _character_rig_clip(clip, t, phase, index, external_pitch):
    clip = _pose_name(clip) or "stand"
    state = dict(_RIG_CHARACTER_DEFAULT)
    breath = math.sin(2.0 * math.pi * 2.0 * t + float(index) * 0.9)
    sway = math.sin(2.0 * math.pi * 1.5 * t + float(index) * 0.7)
    if clip == "stand":
        state.update({
            "torso": 0.008 * breath, "head": -0.006 * breath,
            "armL": 0.025 * breath, "armR": 0.025 * breath,
            "elbowL": 0.07, "elbowR": 0.07,
            "bodyX": 0.003 * sway,
        })
    elif clip == "idle":
        state.update({
            "torso": 0.02 + 0.025 * breath, "head": -0.02 * breath,
            "armL": 0.08 + 0.055 * breath, "armR": 0.06 - 0.045 * breath,
            "elbowL": 0.22 + 0.04 * sway, "elbowR": 0.22 - 0.04 * sway,
            "bodyX": 0.014 * sway,
        })
    elif clip == "sit":
        state.update({
            "hipY": 0.24, "torso": 0.06 + 0.01 * breath,
            "head": -0.04 - 0.01 * breath,
            "hipL": 1.50, "hipR": 1.50, "kneeL": 1.50, "kneeR": 1.50,
            "armL": 0.15 + 0.02 * breath, "armR": 0.15 - 0.02 * breath,
            "elbowL": 0.35, "elbowR": 0.35,
        })
    elif clip == "crouch":
        state.update({
            "hipY": 0.243, "torso": 0.28, "head": -0.04,
            "hipL": 1.20, "hipR": 1.20, "kneeL": 2.05, "kneeR": 2.05,
            "armL": 0.35, "armR": 0.35, "elbowL": 0.65, "elbowR": 0.65,
        })
    elif clip == "kneel":
        state.update({
            "hipY": 0.15, "torso": 0.12, "head": 0.0,
            "hipL": 1.55, "hipR": 1.55, "kneeL": 2.45, "kneeR": 2.45,
            "armL": 0.30, "armR": 0.30, "elbowL": 0.50, "elbowR": 0.50,
        })
    elif clip == "lie":
        state.update({
            "torso": 0.0, "head": -0.03 + 0.01 * breath,
            "hipL": 0.04, "hipR": -0.03, "kneeL": 0.16, "kneeR": 0.10,
            "armL": 0.08, "armR": 0.05, "elbowL": 0.18, "elbowR": 0.14,
            "rootTilt": 1.25 - float(external_pitch or 0.0),
        })
    elif clip in RIG_LOCO_CLIPS:
        if clip == "climb":
            state.update({
                "torso": 0.12, "head": -0.06,
                "hipL": 0.80 + 0.30 * math.sin(phase),
                "hipR": 0.80 - 0.30 * math.sin(phase),
                "kneeL": 0.90 + 0.35 * max(0.0, math.cos(phase)),
                "kneeR": 0.90 + 0.35 * max(0.0, -math.cos(phase)),
                "armL": 1.25 + 0.12 * math.sin(phase),
                "armR": 1.25 - 0.12 * math.sin(phase),
                "elbowL": 0.55, "elbowR": 0.55,
            })
        else:
            run = clip == "run"
            swing = 0.70 if run else 0.45
            knee_base = 0.20 if run else 0.10
            knee_swing = 0.75 if run else 0.55
            arm_swing = 0.65 if run else 0.38
            state.update({
                "torso": 0.18 if run else 0.08,
                "head": -0.10 if run else -0.04,
                "hipL": swing * math.sin(phase),
                "hipR": -swing * math.sin(phase),
                "kneeL": knee_base + knee_swing * max(0.0, math.cos(phase)),
                "kneeR": knee_base + knee_swing * max(0.0, -math.cos(phase)),
                "armL": -arm_swing * math.sin(phase),
                "armR": arm_swing * math.sin(phase),
                "elbowL": 0.55 if run else 0.20,
                "elbowR": 0.55 if run else 0.20,
            })
        state["hipY"] = max(
            _rig_character_drop(state["hipL"], state["kneeL"]),
            _rig_character_drop(state["hipR"], state["kneeR"]),
        )
    elif clip == "jump":
        state.update({
            "hipY": 0.48, "torso": 0.08, "head": -0.04,
            "hipL": 0.55, "hipR": 0.55, "kneeL": 1.10, "kneeR": 1.10,
            "armL": 1.25, "armR": 1.25, "elbowL": 0.40, "elbowR": 0.40,
        })
    elif clip == "dance":
        beat = 2.0 * math.pi * 4.0 * t + float(index) * 0.7
        state.update({
            "torso": 0.06 * math.sin(beat),
            "head": 0.05 * math.sin(beat + 0.4),
            "hipL": 0.18 + 0.14 * math.sin(beat),
            "hipR": 0.18 - 0.14 * math.sin(beat),
            "kneeL": 0.35 + 0.12 * max(0.0, math.sin(beat)),
            "kneeR": 0.35 + 0.12 * max(0.0, -math.sin(beat)),
            "armL": 1.20 + 0.45 * math.sin(beat),
            "armR": 1.20 - 0.45 * math.sin(beat),
            "elbowL": 0.75, "elbowR": 0.75,
            "bodyX": 0.025 * math.sin(beat),
        })
        state["hipY"] = max(
            _rig_character_drop(state["hipL"], state["kneeL"]),
            _rig_character_drop(state["hipR"], state["kneeR"]),
        )
    return state


def _quadruped_rig_clip(clip, t, phase, index, external_pitch):
    clip = _pose_name(clip) or "stand"
    state = dict(_RIG_QUADRUPED_DEFAULT)
    breath = math.sin(2.0 * math.pi * 2.0 * t + float(index) * 0.9)
    wag = math.sin(2.0 * math.pi * 1.8 * t + float(index) * 1.1)
    if clip == "stand":
        state.update({
            "neck": 0.70 + 0.02 * breath, "tail": 0.35 + 0.10 * wag,
            "bodyTilt": 0.008 * breath, "bodyX": 0.003 * wag,
        })
        state["bodyY"] = _rig_quad_body_y(state)
    elif clip == "idle":
        state.update({
            "neck": 0.58 + 0.03 * breath, "tail": 0.25 + 0.28 * wag,
            "bodyTilt": 0.01 * breath, "bodyX": 0.010 * wag,
        })
        state["bodyY"] = _rig_quad_body_y(state)
    elif clip == "sit":
        state.update({
            "bodyY": 0.45, "bodyTilt": 0.62,
            "neck": 0.38 + 0.02 * breath, "tail": 0.12 + 0.10 * wag,
            "frontHipL": 0.06, "frontHipR": 0.06,
            "frontKneeL": 0.10, "frontKneeR": 0.10,
            "hindHipL": 1.22, "hindHipR": 1.22,
            "hindKneeL": 2.30, "hindKneeR": 2.30,
        })
    elif clip == "crouch":
        state.update({
            "bodyTilt": 0.15, "neck": 0.45 + 0.02 * breath,
            "frontHipL": 0.35, "frontHipR": 0.35,
            "frontKneeL": 0.85, "frontKneeR": 0.85,
            "hindHipL": 0.45, "hindHipR": 0.45,
            "hindKneeL": 1.00, "hindKneeR": 1.00,
        })
        state["bodyY"] = _rig_quad_body_y(state)
    elif clip == "kneel":
        state.update({
            "bodyTilt": 0.10, "neck": 0.40 + 0.02 * breath,
            "frontHipL": 0.45, "frontHipR": 0.45,
            "frontKneeL": 1.05, "frontKneeR": 1.05,
            "hindHipL": 0.75, "hindHipR": 0.75,
            "hindKneeL": 1.50, "hindKneeR": 1.50,
        })
        state["bodyY"] = _rig_quad_body_y(state)
    elif clip == "lie":
        state.update({
            "bodyY": 0.23, "bodyTilt": -0.02,
            "neck": -0.05 + 0.01 * breath, "tail": -0.12 + 0.05 * wag,
            "frontHipL": 1.50, "frontHipR": 1.50,
            "frontKneeL": 2.85, "frontKneeR": 2.85,
            "hindHipL": 1.50, "hindHipR": 1.50,
            "hindKneeL": 2.85, "hindKneeR": 2.85,
            "rootTilt": -float(external_pitch or 0.0),
        })
    elif clip in RIG_LOCO_CLIPS:
        if clip == "climb":
            swing, knee_base, knee_swing = 0.28, 0.35, 0.55
            state["bodyTilt"] = 0.15
            state["neck"] = 0.85 + 0.03 * math.sin(phase * 2.0)
        else:
            run = clip == "run"
            swing = 0.66 if run else 0.42
            knee_base = 0.14 if run else 0.06
            knee_swing = 0.78 if run else 0.55
            state["bodyTilt"] = 0.02 * math.sin(phase * 2.0)
            state["neck"] = 0.68 + 0.03 * math.sin(phase * 2.0)
        state["tail"] = 0.35 + 0.16 * math.sin(phase)
        p = phase
        q = phase + math.pi
        state.update({
            "frontHipL": swing * math.sin(p),
            "hindHipR": swing * math.sin(p),
            "frontHipR": swing * math.sin(q),
            "hindHipL": swing * math.sin(q),
            "frontKneeL": knee_base + knee_swing * max(0.0, math.cos(p)),
            "hindKneeR": knee_base + knee_swing * max(0.0, math.cos(p)),
            "frontKneeR": knee_base + knee_swing * max(0.0, math.cos(q)),
            "hindKneeL": knee_base + knee_swing * max(0.0, math.cos(q)),
        })
        state["bodyY"] = _rig_quad_body_y(state)
    elif clip == "jump":
        state.update({
            "bodyY": 0.60, "bodyTilt": 0.10,
            "neck": 0.55, "tail": 0.20,
            "frontHipL": 0.55, "frontHipR": 0.55,
            "hindHipL": 0.55, "hindHipR": 0.55,
            "frontKneeL": 1.05, "frontKneeR": 1.05,
            "hindKneeL": 1.05, "hindKneeR": 1.05,
        })
    elif clip == "dance":
        beat = 2.0 * math.pi * 4.0 * t + float(index) * 0.7
        state.update({
            "bodyX": 0.02 * math.sin(beat),
            "bodyTilt": 0.05 * math.sin(beat),
            "neck": 0.55 + 0.10 * math.sin(beat + 0.5),
            "tail": 0.35 + 0.25 * math.sin(beat),
            "frontHipL": 0.18 + 0.12 * math.sin(beat),
            "frontHipR": 0.18 - 0.12 * math.sin(beat),
            "hindHipL": 0.18 - 0.12 * math.sin(beat),
            "hindHipR": 0.18 + 0.12 * math.sin(beat),
            "frontKneeL": 0.35, "frontKneeR": 0.35,
            "hindKneeL": 0.35, "hindKneeR": 0.35,
        })
        state["bodyY"] = _rig_quad_body_y(state)
    return state


def _rig_clip_info(obj, norm_t):
    """The clip at ``norm_t`` and the eased blend into the next key's clip."""
    path = obj.get("path") if isinstance(obj.get("path"), list) else []
    keys = sorted(
        (key for key in path
         if isinstance(key, dict) and isinstance(key.get("pos"), list)),
        key=lambda key: float(key.get("time") or 0.0),
    )
    fallback = _pose_name(obj.get("pose")) or "stand"
    if len(keys) < 2:
        clip = _pose_name(keys[0].get("pose")) if keys else ""
        clip = clip or fallback
        return {"clip": clip, "previous_clip": clip, "blend": 1.0}
    current = 0
    for position, key in enumerate(keys):
        if float(key.get("time") or 0.0) <= norm_t + 1e-9:
            current = position
        else:
            break
    clip = _pose_name(keys[current].get("pose")) or fallback
    previous_clip = clip
    blend = 1.0
    if current + 1 < len(keys):
        next_key = keys[current + 1]
        t_end = float(next_key.get("time") or 1.0)
        t_start = float(keys[current].get("time") or 0.0)
        window = min(RIG_BLEND_WINDOW, max(1e-6, t_end - t_start))
        window_start = t_end - window
        if norm_t > window_start + 1e-9:
            u = max(0.0, min(1.0, (norm_t - window_start) / window))
            blend = _rig_smoothstep(u)
            previous_clip = clip
            clip = _pose_name(next_key.get("pose")) or clip
    return {"clip": clip, "previous_clip": previous_clip, "blend": blend}


def _rig_path_distance(keys, norm_t):
    if len(keys) < 2 or norm_t <= 0.0:
        return 0.0
    steps = 12
    distance = 0.0
    previous = _eval_spline_vec3(keys, 0.0, "pos")
    for step in range(1, steps + 1):
        at = norm_t * step / float(steps)
        point = _eval_spline_vec3(keys, at, "pos")
        distance += float(np.linalg.norm(point - previous))
        previous = point
    return distance


def _rig_phase_and_mix(obj, norm_t, index, kind):
    path = obj.get("path") if isinstance(obj.get("path"), list) else []
    keys = sorted(
        (key for key in path
         if isinstance(key, dict) and isinstance(key.get("pos"), list)),
        key=lambda key: float(key.get("time") or 0.0),
    )
    if len(keys) < 2:
        return 0.0, 1.0, False
    scale = obj.get("scale") or _default_scale(kind)
    stride = (max(0.45, float(scale[1] or 1.0) * 0.85)
              if kind == "character"
              else max(0.40, float(scale[2] or 1.0) * 0.65))
    phase = 2.0 * math.pi * _rig_path_distance(keys, norm_t) / stride
    delta = 0.02
    low = max(0.0, norm_t - delta)
    high = min(1.0, norm_t + delta)
    if high > low + 1e-9:
        before = _eval_spline_vec3(keys, low, "pos")
        after = _eval_spline_vec3(keys, high, "pos")
        speed = float(np.linalg.norm(after - before)) / (high - low)
    else:
        speed = 0.0
    mix = _rig_smoothstep(
        (speed - RIG_MOVE_START) / (RIG_MOVE_FULL - RIG_MOVE_START),
    )
    return phase, mix, True


def _rig_clip_state(kind, clip, t, phase, mix, index, external_pitch, has_path):
    if kind == "character":
        if clip in RIG_LOCO_CLIPS:
            gait = _character_rig_clip(clip, t, phase, index, external_pitch)
            amount = mix if has_path else 1.0
            if amount >= 1.0 - 1e-9:
                return gait
            idle = _character_rig_clip("idle", t, phase, index, external_pitch)
            return _rig_blend_states(idle, gait, amount)
        return _character_rig_clip(clip, t, phase, index, external_pitch)
    if clip in RIG_LOCO_CLIPS:
        gait = _quadruped_rig_clip(clip, t, phase, index, external_pitch)
        amount = mix if has_path else 1.0
        if amount >= 1.0 - 1e-9:
            return gait
        idle = _quadruped_rig_clip("idle", t, phase, index, external_pitch)
        return _rig_blend_states(idle, gait, amount)
    return _quadruped_rig_clip(clip, t, phase, index, external_pitch)


def _rig_ground_state(kind, state):
    """Lift a blended pose enough that its feet stay on the floor."""
    root_tilt = float(state.get("rootTilt") or 0.0)
    if abs(root_tilt) > 0.35:
        return state
    out = dict(state)
    if kind == "character":
        hip_y = float(out.get("hipY") or 0.0)
        low = None
        for label in ("L", "R"):
            hip = float(out.get("hip" + label) or 0.0)
            bend = float(out.get("knee" + label) or 0.0)
            ankle_y = (hip_y - RIG_CHARACTER_THIGH * math.cos(hip)
                       - RIG_CHARACTER_SHIN * math.cos(hip - bend))
            ankle_z = (RIG_CHARACTER_THIGH * math.sin(hip)
                       + RIG_CHARACTER_SHIN * math.sin(hip - bend))
            y = math.cos(root_tilt) * ankle_y - math.sin(root_tilt) * ankle_z
            low = y if low is None else min(low, y)
        if low is not None and low < 0.0:
            out["hipY"] = hip_y + (-low) / max(0.25, math.cos(root_tilt))
        return out
    body_y = float(out.get("bodyY") or 0.0)
    rise = math.sin(float(out.get("bodyTilt") or 0.0)) * 0.20
    low = None
    for prefix, socket_offset in (
            ("front", rise - 0.16), ("hind", -rise - 0.16)):
        for suffix in ("L", "R"):
            hip = float(out.get(prefix + "Hip" + suffix) or 0.0)
            bend = float(out.get(prefix + "Knee" + suffix) or 0.0)
            ankle_y = body_y + socket_offset - _rig_quad_drop(hip, bend)
            low = ankle_y if low is None else min(low, ankle_y)
    if low is not None and low < 0.0:
        out["bodyY"] = body_y - low
    return out


def _object_rig_state(obj, norm_t, index=0):
    """The full joint state of one Blocking character or quadruped at a time."""
    kind = str(obj.get("kind") or "").lower()
    if kind not in ("character", "quadruped"):
        return None
    _pos, _yaw, pitch = _eval_object_transform(obj, norm_t)
    external_pitch = float(pitch or 0.0)
    info = _rig_clip_info(obj, norm_t)
    phase, mix, has_path = _rig_phase_and_mix(obj, norm_t, index, kind)
    if (info["blend"] < 1.0 - 1e-9
            and info["previous_clip"] != info["clip"]):
        first = _rig_clip_state(
            kind, info["previous_clip"], norm_t, phase, mix, index,
            external_pitch, has_path,
        )
        second = _rig_clip_state(
            kind, info["clip"], norm_t, phase, mix, index,
            external_pitch, has_path,
        )
        return _rig_ground_state(
            kind, _rig_blend_states(first, second, info["blend"]),
        )
    return _rig_ground_state(kind, _rig_clip_state(
        kind, info["clip"], norm_t, phase, mix, index,
        external_pitch, has_path,
    ))


def _static_rig_state(kind, pose, external_pitch=0.0):
    clip = _pose_name(pose) or "stand"
    return _rig_clip_state(
        kind, clip, 0.0, 0.0, 1.0, 0, float(external_pitch), False,
    )


def _rig_rotate_x(point, angle):
    c, s = math.cos(angle), math.sin(angle)
    return [
        float(point[0]),
        c * float(point[1]) - s * float(point[2]),
        s * float(point[1]) + c * float(point[2]),
    ]


def _rig_down(point, angle, length):
    return [
        float(point[0]),
        float(point[1]) - math.cos(angle) * length,
        float(point[2]) + math.sin(angle) * length,
    ]


def _rig_part_transforms(kind, state):
    """Normalized part boxes for one posed rig, matching the Three.js editor."""
    parts = []

    def add_box(name, pos, rot, size, color):
        parts.append({
            "name": name, "shape": "box", "pos": [float(v) for v in pos],
            "rot": float(rot or 0.0), "size": [float(v) for v in size],
            "color": color,
        })

    def add_segment(name, start, end, width, depth, color):
        dx = float(end[1]) - float(start[1])
        dz = float(end[2]) - float(start[2])
        length = max(1e-4, math.hypot(dx, dz))
        mid = [
            (float(start[0]) + float(end[0])) * 0.5,
            (float(start[1]) + float(end[1])) * 0.5,
            (float(start[2]) + float(end[2])) * 0.5,
        ]
        add_box(name, mid, math.atan2(dz, dx), [width, length, depth], color)

    def add_sphere(name, pos, color):
        parts.append({
            "name": name, "shape": "sphere",
            "pos": [float(v) for v in pos], "color": color,
        })

    if kind == "quadruped":
        body_x = float(state.get("bodyX") or 0.0)
        body_y = float(state.get("bodyY") or 0.56)
        tilt = float(state.get("bodyTilt") or 0.0)
        sin_t, cos_t = math.sin(tilt), math.cos(tilt)
        front = [body_x, body_y + sin_t * RIG_QUAD_BODY_HALF,
                 cos_t * RIG_QUAD_BODY_HALF]
        rear = [body_x, body_y - sin_t * RIG_QUAD_BODY_HALF,
                -cos_t * RIG_QUAD_BODY_HALF]
        add_segment("body", rear, front, 0.76, 0.30, "main")
        neck_angle = float(state.get("neck") or 0.0)
        neck_base = [body_x, front[1] + 0.055, front[2] - 0.01]
        neck_dir = [0.0, math.sin(neck_angle), math.cos(neck_angle)]
        head_center = [
            neck_base[0], neck_base[1] + neck_dir[1] * RIG_QUAD_NECK,
            neck_base[2] + neck_dir[2] * RIG_QUAD_NECK,
        ]
        neck_top = [
            neck_base[0], neck_base[1] + neck_dir[1] * (RIG_QUAD_NECK - 0.10),
            neck_base[2] + neck_dir[2] * (RIG_QUAD_NECK - 0.10),
        ]
        add_segment("neck", neck_base, neck_top, 0.20, 0.20, "light")
        head_rot = -neck_angle
        head_pos = [
            head_center[0], head_center[1] + neck_dir[1] * 0.06,
            head_center[2] + neck_dir[2] * 0.06,
        ]
        add_box("head", head_pos, head_rot, [0.30, 0.21, 0.22], "light")
        snout_pos = [
            head_pos[0], head_pos[1] + neck_dir[1] * 0.14 - 0.02,
            head_pos[2] + neck_dir[2] * 0.14,
        ]
        add_box("snout", snout_pos, head_rot, [0.22, 0.13, 0.14], "main")
        tail_angle = float(state.get("tail") or 0.0)
        tail_base = [body_x, rear[1] + 0.06, rear[2] - 0.01]
        tail_end = [
            tail_base[0], tail_base[1] + math.sin(tail_angle) * 0.20,
            tail_base[2] - math.cos(tail_angle) * 0.20,
        ]
        add_segment("tail", tail_base, tail_end, 0.07, 0.07, "dark")
        front_socket_y = body_y + sin_t * 0.20 - 0.16
        hind_socket_y = body_y - sin_t * 0.20 - 0.16
        for side, label in ((-1.0, "L"), (1.0, "R")):
            front_x = body_x + side * 0.27
            hip = float(state.get("frontHip" + label) or 0.0)
            knee_bend = float(state.get("frontKnee" + label) or 0.0)
            socket = [front_x, front_socket_y, cos_t * 0.20]
            knee = _rig_down(socket, hip, RIG_QUAD_UPPER)
            ankle = _rig_down(knee, hip - knee_bend, RIG_QUAD_LOWER)
            add_segment("frontUpper" + label, socket, knee, 0.15, 0.17, "dark")
            add_segment("frontLower" + label, knee, ankle, 0.12, 0.14, "dark")
            add_box(
                "frontFoot" + label,
                [ankle[0], ankle[1] + 0.025, ankle[2] + 0.035], 0.0,
                [0.14, 0.05, 0.17], "dark",
            )
            hind_x = body_x + side * 0.24
            hip = float(state.get("hindHip" + label) or 0.0)
            knee_bend = float(state.get("hindKnee" + label) or 0.0)
            socket = [hind_x, hind_socket_y, -cos_t * 0.20]
            knee = _rig_down(socket, hip, RIG_QUAD_UPPER)
            ankle = _rig_down(knee, hip - knee_bend, RIG_QUAD_LOWER)
            add_segment("hindUpper" + label, socket, knee, 0.16, 0.18, "dark")
            add_segment("hindLower" + label, knee, ankle, 0.12, 0.15, "dark")
            add_box(
                "hindFoot" + label,
                [ankle[0], ankle[1] + 0.025, ankle[2] + 0.035], 0.0,
                [0.14, 0.05, 0.17], "dark",
            )
    else:
        body_x = float(state.get("bodyX") or 0.0)
        hip_y = float(state.get("hipY") or 0.48)
        torso = float(state.get("torso") or 0.0)
        head_angle = float(state.get("head") or 0.0)
        pelvis = [body_x, hip_y, 0.0]
        chest = [
            body_x,
            hip_y + RIG_CHARACTER_TORSO * math.cos(torso),
            RIG_CHARACTER_TORSO * math.sin(torso),
        ]
        total_head = torso + head_angle
        head_center = [
            body_x,
            chest[1] + RIG_CHARACTER_NECK * math.cos(total_head),
            chest[2] + RIG_CHARACTER_NECK * math.sin(total_head),
        ]
        add_segment("torso", pelvis, chest, 0.46, 0.38, "main")
        add_segment("neck", chest, head_center, 0.14, 0.14, "accent")
        add_sphere("head", head_center, "main")
        front = [0.0, -math.sin(total_head), math.cos(total_head)]
        visor_pos = [
            head_center[0], head_center[1] + front[1] * 0.22 + 0.005,
            head_center[2] + front[2] * 0.22,
        ]
        add_box("visor", visor_pos, total_head, [0.15, 0.045, 0.10], "lamp")
        for side, label in ((-1.0, "L"), (1.0, "R")):
            shoulder = [
                body_x + side * 0.35,
                chest[1] - 0.02 * math.cos(torso),
                chest[2] - 0.02 * math.sin(torso),
            ]
            arm_angle = float(state.get("arm" + label) or 0.0)
            elbow_bend = float(state.get("elbow" + label) or 0.0)
            elbow = _rig_down(shoulder, arm_angle, RIG_CHARACTER_UP_ARM)
            hand = _rig_down(elbow, arm_angle + elbow_bend, RIG_CHARACTER_FORE_ARM)
            add_segment("arm" + label + "_upper", shoulder, elbow,
                        0.12, 0.18, "accent")
            add_segment("arm" + label + "_fore", elbow, hand,
                        0.11, 0.16, "accent")
            hip = [body_x + side * 0.15, hip_y, 0.0]
            hip_angle = float(state.get("hip" + label) or 0.0)
            knee_bend = float(state.get("knee" + label) or 0.0)
            knee = _rig_down(hip, hip_angle, RIG_CHARACTER_THIGH)
            ankle = _rig_down(knee, hip_angle - knee_bend, RIG_CHARACTER_SHIN)
            add_segment("thigh" + label, hip, knee, 0.18, 0.23, "accent")
            add_segment("shin" + label, knee, ankle, 0.16, 0.20, "dark")
            add_box(
                "foot" + label,
                [ankle[0], ankle[1] + 0.035, ankle[2] + 0.055], 0.0,
                [0.17, 0.07, 0.23], "dark",
            )
    root_tilt = float(state.get("rootTilt") or 0.0)
    if abs(root_tilt) > 1e-12:
        for part in parts:
            part["pos"] = _rig_rotate_x(part["pos"], root_tilt)
            if part["shape"] == "box":
                part["rot"] = float(part.get("rot") or 0.0) + root_tilt
    return parts


def _rig_box_part_tris(part, sx, sy, sz, color, seg_id):
    pos = part["pos"]
    size = part["size"]
    rot = float(part.get("rot") or 0.0)
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    c, s = math.cos(rot), math.sin(rot)
    corners = (
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
    )
    verts = []
    for lx, ly, lz in corners:
        verts.append(np.array([
            (pos[0] + lx) * sx,
            (pos[1] + c * ly - s * lz) * sy,
            (pos[2] + s * ly + c * lz) * sz,
        ], dtype=np.float64))
    quads = ((0, 1, 2, 3), (5, 4, 7, 6), (1, 5, 6, 2),
             (4, 0, 3, 7), (3, 2, 6, 7), (4, 5, 1, 0))
    tris = []
    for a, b, d, e in quads:
        tris.append((verts[a], verts[b], verts[d], color, seg_id))
        tris.append((verts[a], verts[d], verts[e], color, seg_id))
    return tris


def _rig_object_tris(kind, sx, sy, sz, color, seg_id, state):
    base = np.asarray(color, dtype=np.float32)
    roles = {
        "main": base,
        "dark": _shade(base, 0.72),
        "light": _shade(base, 1.12),
        "accent": _shade(base, 0.86),
        "lamp": np.array([0.98, 0.94, 0.54], dtype=np.float32),
    }
    tris = []
    for part in _rig_part_transforms(kind, state):
        part_color = roles.get(part.get("color"), base)
        if part.get("shape") == "sphere":
            center = [
                part["pos"][0] * sx, part["pos"][1] * sy, part["pos"][2] * sz,
            ]
            tris.extend(_make_sphere_tris(
                center, max(0.01, 0.075 * sy), 5, 10, part_color, seg_id,
            ))
        else:
            tris.extend(_rig_box_part_tris(
                part, sx, sy, sz, part_color, seg_id,
            ))
    return tris


def _object_triangles(kind, label, sx, sy, sz, color, seg_id, pose="stand",
                      mesh=""):
    """One object's local triangles: a unit stand-in detailed by its label.

    Every part stays inside the object's own box (width/depth centred on the
    mark, height from the floor), so ``scale`` keeps meaning the object's real
    size. The editor's Three.js mesh builds the same parts, so the stage the
    director edits and the ControlNet depth pass agree on the silhouette.
    Characters and quadrupeds come from the articulated rig; ``pose`` is the
    neutral clip they are drawn in when no path time is given.
    """
    if kind in ("character", "quadruped"):
        return _rig_object_tris(
            kind, sx, sy, sz, color, seg_id, _static_rig_state(kind, pose),
        )
    origin = [0.0, 0.0, 0.0]
    pose = _pose_name(pose) or "stand"
    # A hero mesh is never drawn from its label: the file is the silhouette.
    label = "" if kind == "mesh" else label
    dark = _shade(color, 0.72)
    light = _shade(color, 1.12)
    local = []

    def box(center, size, shade=None):
        local.extend(_make_box_tris(
            [float(value) for value in center],
            [float(value) for value in size],
            color if shade is None else shade, seg_id,
        ))

    def cylinder(base, radius_top, radius_bot, height, segments=12, shade=None):
        local.extend(_make_cylinder_tris(
            [float(value) for value in base], float(radius_top),
            float(radius_bot), float(height), segments,
            color if shade is None else shade, seg_id,
        ))

    def sphere(center, radius, rings=5, sectors=10, shade=None):
        local.extend(_make_sphere_tris(
            [float(value) for value in center], float(radius), rings, sectors,
            color if shade is None else shade, seg_id,
        ))

    if kind == "tree":
        # A tree keeps bark and leaf colours whatever colour the scene gave
        # its object row: a grey or neon stand-in would draw grey poles and a
        # yellow canopy instead of a tree in the Blocking and depth guides.
        bark = np.array([0.42, 0.24, 0.10], dtype=np.float32)
        canopy = np.array([0.22, 0.48, 0.24], dtype=np.float32)
        cylinder(origin, sx * 0.10, sx * 0.14, sy * 0.34, 8, bark)
        cylinder([0.0, sy * 0.22, 0.0], 0.0, sx * 0.50, sy * 0.52, 10, canopy)
        cylinder([0.0, sy * 0.48, 0.0], 0.0, sx * 0.34, sy * 0.50, 10, _shade(canopy, 1.16))
    elif label == "Vehicle":
        # A body, a taller cabin and four wheels: a 1.5 m car reads as a car,
        # not a long low slab.
        box([0.0, sy * 0.38, 0.0], [sx, sy * 0.40, sz])
        box([0.0, sy * 0.73, -sz * 0.06], [sx * 0.76, sy * 0.34, sz * 0.58], light)
        for dx in (-0.42, 0.42):
            for dz in (-0.30, 0.30):
                box([dx * sx, sy * 0.17, dz * sz],
                    [sx * 0.10, sy * 0.32, sz * 0.18],
                    np.array([0.12, 0.13, 0.15], dtype=np.float32))
        for side in (-1.0, 1.0):
            box([side * sx * 0.30, sy * 0.36, sz * 0.50],
                [sx * 0.16, sy * 0.10, sz * 0.04],
                np.array([0.98, 0.95, 0.70], dtype=np.float32))
    elif label in ("Table", "Desk"):
        box([0.0, sy * 0.95, 0.0], [sx, sy * 0.10, sz])
        for dx in (-0.40, 0.40):
            for dz in (-0.38, 0.38):
                box([dx * sx, sy * 0.45, dz * sz],
                    [sx * 0.08, sy * 0.90, sz * 0.08], dark)
    elif label in ("Chair", "Stool"):
        seat = sy * 0.46 if label == "Chair" else sy * 0.88
        for dx in (-0.38, 0.38):
            for dz in (-0.38, 0.38):
                box([dx * sx, seat * 0.5, dz * sz],
                    [sx * 0.09, seat, sz * 0.09], dark)
        box([0.0, seat, 0.0], [sx, sy * 0.10, sz])
        if label == "Chair":
            box([0.0, (seat + sy) * 0.5, -sz * 0.42],
                [sx, sy - seat, sz * 0.12], light)
    elif label == "Counter":
        box([0.0, sy * 0.46, 0.0], [sx, sy * 0.92, sz])
        box([0.0, sy * 0.95, 0.0], [sx * 1.04, sy * 0.10, sz * 1.06], light)
    elif label == "Bench":
        seat = sy * 0.50
        box([0.0, seat, 0.0], [sx, sy * 0.12, sz])
        for dx in (-0.40, 0.40):
            box([dx * sx, seat * 0.5, 0.0], [sx * 0.08, seat, sz * 0.12], dark)
        box([0.0, (seat + sy) * 0.5, -sz * 0.42],
            [sx, sy - seat, sz * 0.10], light)
    elif label == "Sofa":
        box([0.0, sy * 0.20, 0.0], [sx, sy * 0.40, sz])
        box([0.0, sy * 0.42, sz * 0.12], [sx * 0.82, sy * 0.16, sz * 0.70], light)
        box([0.0, sy * 0.68, -sz * 0.40], [sx, sy * 0.64, sz * 0.18], light)
        for side in (-1.0, 1.0):
            box([side * sx * 0.44, sy * 0.50, 0.0],
                [sx * 0.12, sy * 0.46, sz * 0.90], dark)
    elif label == "Bed":
        box([0.0, sy * 0.14, 0.0], [sx, sy * 0.28, sz])
        box([0.0, sy * 0.42, sz * 0.04], [sx * 0.94, sy * 0.28, sz * 0.88], light)
        box([0.0, sy * 0.52, -sz * 0.32], [sx * 0.60, sy * 0.12, sz * 0.22])
        box([0.0, sy * 0.55, -sz * 0.48], [sx, sy * 0.90, sz * 0.08], dark)
    elif label == "Laptop":
        box([0.0, sy * 0.06, sz * 0.10], [sx, sy * 0.12, sz * 0.75])
        box([0.0, sy * 0.58, -sz * 0.34], [sx, sy * 0.84, sz * 0.10], light)
        box([0.0, sy * 0.58, -sz * 0.33], [sx * 0.86, sy * 0.70, sz * 0.03],
            np.array([0.10, 0.16, 0.24], dtype=np.float32))
    elif label == "Book":
        box([0.0, sy * 0.25, 0.0], [sx, sy * 0.50, sz], dark)
        box([0.0, sy * 0.55, 0.0], [sx * 0.94, sy * 0.50, sz * 0.94],
            np.array([0.94, 0.92, 0.84], dtype=np.float32))
        box([0.0, sy * 0.85, 0.0], [sx, sy * 0.30, sz], light)
    elif label == "Cup":
        cylinder(origin, sx * 0.46, sx * 0.40, sy * 0.86, 12)
        cylinder([0.0, sy * 0.86, 0.0], sx * 0.52, sx * 0.50, sy * 0.14, 12, light)
    elif label == "Vessel":
        cylinder(origin, sx * 0.44, sx * 0.50, sy * 0.60, 12)
        cylinder([0.0, sy * 0.60, 0.0], sx * 0.22, sx * 0.44, sy * 0.20, 12, light)
        cylinder([0.0, sy * 0.80, 0.0], sx * 0.20, sx * 0.20, sy * 0.14, 10)
        cylinder([0.0, sy * 0.94, 0.0], sx * 0.24, sx * 0.24, sy * 0.06, 10, dark)
    elif label == "Plate":
        cylinder(origin, sx * 0.50, sx * 0.42, sy * 0.55, 14)
        cylinder([0.0, sy * 0.55, 0.0], sx * 0.34, sx * 0.34, sy * 0.35, 14, light)
    elif label == "Screen":
        box([0.0, sy * 0.62, 0.0], [sx, sy * 0.76, sz], dark)
        box([0.0, sy * 0.62, sz * 0.55], [sx * 0.88, sy * 0.64, sz * 0.10],
            np.array([0.12, 0.16, 0.22], dtype=np.float32))
        box([0.0, sy * 0.18, 0.0], [sx * 0.18, sy * 0.36, sz * 0.18], dark)
        box([0.0, sy * 0.04, 0.0], [sx * 0.55, sy * 0.08, sz * 0.70], dark)
    elif label == "Fungus":
        # A cluster of rounded caps on short stems, matching the editor: a
        # fungus shelf reads as growth, not as the furniture its name also
        # mentions.
        for x, z, top, radius in (
                (-0.30, 0.16, 0.34, 0.30), (0.26, -0.08, 0.48, 0.24),
                (0.02, 0.28, 0.62, 0.19)):
            cylinder([x * sx, 0.0, z * sz],
                     radius * sx * 0.16, radius * sx * 0.12,
                     sy * top, 8, dark)
            sphere([x * sx, sy * top, z * sz], radius * sx, 6, 10, color)
    elif label == "Shelf":
        for side in (-1.0, 1.0):
            box([side * sx * 0.46, sy * 0.50, 0.0], [sx * 0.08, sy, sz], dark)
        for level in (0.08, 0.40, 0.72, 0.96):
            box([0.0, sy * level, 0.0], [sx, sy * 0.06, sz])
    elif label == "Crate":
        box([0.0, sy * 0.50, 0.0], [sx, sy, sz])
        for level in (0.10, 0.90):
            box([0.0, sy * level, 0.0], [sx * 1.02, sy * 0.08, sz * 1.02], dark)
        box([0.0, sy * 0.50, 0.0], [sx * 0.34, sy * 0.08, sz * 1.02], dark)
    elif label == "Bin":
        cylinder(origin, sx * 0.46, sx * 0.40, sy * 0.90, 12)
        cylinder([0.0, sy * 0.90, 0.0], sx * 0.50, sx * 0.48, sy * 0.10, 12, light)
    elif label == "Bag":
        box([0.0, sy * 0.38, 0.0], [sx, sy * 0.76, sz])
        box([0.0, sy * 0.86, 0.0], [sx * 0.12, sy * 0.28, sz * 0.12], dark)
        box([0.0, sy * 0.96, 0.0], [sx * 0.34, sy * 0.08, sz * 0.12], dark)
    elif label == "Pillar_Lamp":
        cylinder(origin, sx * 0.12, sx * 0.16, sy * 0.86, 10, dark)
        sphere([0.0, sy * 0.90, 0.0], sy * 0.10, 5, 10, light)
    elif label == "Bike":
        for dz in (-0.36, 0.36):
            box([0.0, sy * 0.31, dz * sz], [sx * 0.16, sy * 0.62, sz * 0.10], dark)
        box([0.0, sy * 0.60, 0.0], [sx * 0.18, sy * 0.40, sz * 0.70])
        box([0.0, sy * 0.88, -sz * 0.12], [sx * 0.30, sy * 0.12, sz * 0.30], light)
    elif kind == "cylinder":
        cylinder(origin, sx * 0.5, sx * 0.5, sy, 12)
    elif kind == "dodeca":
        # An ellipsoid exactly sx by sy by sz, resting on the floor. The old
        # sphere used one radius for every axis, so a wide boulder grew taller
        # than its scale and sank into the ground.
        raw = _make_sphere_tris([0.0, 0.5, 0.0], 0.5, 4, 6, color, seg_id)
        for p0, p1, p2, tri_color, tri_seg in raw:
            local.append((
                np.array([p0[0] * sx, p0[1] * sy, p0[2] * sz]),
                np.array([p1[0] * sx, p1[1] * sy, p1[2] * sz]),
                np.array([p2[0] * sx, p2[1] * sy, p2[2] * sz]),
                tri_color, tri_seg,
            ))
    elif kind == "mesh":
        # A hand-made hero prop. The mesh is fitted into the object's own box,
        # so ``scale`` still means the prop's real size, and a file that
        # cannot be read falls back to the same plain box the editor draws.
        mesh_tris = _mesh_local_tris(mesh, sx, sy, sz, color, seg_id)
        if mesh_tris:
            local.extend(mesh_tris)
        else:
            box([0.0, sy * 0.5, 0.0], [sx, sy, sz])
    elif kind == "cone":
        # A standing cone, base on the floor, matching the editor's
        # ConeGeometry instead of lying along z through the ground.
        cylinder(origin, 0.0, sx * 0.5, sy, 10)
    else:
        box([0.0, sy * 0.5, 0.0], [sx, sy, sz])
    return local


def _plate_words(plate):
    """The words one place plate adds: its name and the hour it was made at."""
    if isinstance(plate, dict):
        return " ".join([
            str(plate.get("name") or ""), str(plate.get("time_of_day") or ""),
        ])
    return str(plate or "")


def _room_door(width, height):
    """A room's doorway: wide enough to read, and below the wall top."""
    door_width = round(min(1.1, max(0.7, width * 0.35)), 3)
    door_height = round(min(2.1, max(1.7, height - 0.3)), 3)
    if width < 5.0:
        # A narrow room has one way through: the lens looks straight at it.
        offset = 0.0
    else:
        offset = round(max(0.0, min(
            1.9, width * 0.12, width * 0.5 - door_width * 0.5 - 0.3,
        )), 3)
    return door_width, door_height, offset


def _room_color(value, factor=1.0):
    """One wall colour, darkened for a night place."""
    text = _hex_color(value, DEFAULT_ROOM["color"])
    channels = [int(text[index:index + 2], 16) for index in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(
        max(0, min(255, int(round(channel * float(factor)))))
        for channel in channels
    )


def room_shell_for(place, night=False):
    """The room shell one place's own words ask for.

    The shot's heading, its location names and the place's plate are all words
    about the set, so a "WAREHOUSE" heading and a plate called "WAREHOUSE"
    make the same room. A place with no room word keeps the default room,
    never no room: an interior shot must not fall back to a skybox.
    """
    low = " ".join(str(place or "").lower().split())
    room = dict(DEFAULT_ROOM)
    for pattern, (width, back, front, height, color) in ROOM_PRESETS:
        if re.search(pattern, low):
            room.update({
                "width": width, "back": back, "front": front,
                "height": height, "color": color,
            })
            room["doorWidth"], room["doorHeight"], room["doorOffset"] = (
                _room_door(width, height))
            break
    if night:
        room["color"] = _room_color(room["color"], 0.78)
    return room


def _room_env(value):
    """One room shell, clamped to the numbers both renderers can draw."""
    source = value if isinstance(value, dict) else {}
    room = dict(DEFAULT_ROOM)
    for key, (low, high) in ROOM_LIMITS.items():
        room[key] = round(_clamp(source.get(key, room[key]), low, high), 3)
    room["color"] = _hex_color(source.get("color"), DEFAULT_ROOM["color"])
    width, height = room["width"], room["height"]
    # The door follows the room's own size, so a hand-set width cannot leave a
    # doorway wider than its wall, or taller than the wall it is cut into.
    door_width, door_height, door_offset = _room_door(width, height)
    room["doorWidth"] = round(_clamp(
        source.get("doorWidth", door_width), 0.6, width * 0.5), 3)
    room["doorHeight"] = round(_clamp(
        source.get("doorHeight", door_height), 1.4, height - 0.2), 3)
    reach = width * 0.5 - room["doorWidth"] * 0.5 - 0.2
    room["doorOffset"] = round(_clamp(
        source.get("doorOffset", door_offset), -reach, reach), 3)
    return room


def room_panels(room):
    """One room's shell as boxes: ``(name, centre, size)``, open at the front.

    The back wall is three boxes around the doorway (a left panel, a right
    panel and the lintel above the door), so the opening is a real hole and
    the ControlNet's depth pass shows the gap. There is no ceiling and no
    fourth wall: an overhead angle must still see the floor, so the room is
    a film set with its roof struck. The editor builds these same boxes,
    which keeps the stage and the depth guide on one room.
    """
    shell = _room_env(room)
    half = shell["width"] * 0.5
    back, front = shell["back"], shell["front"]
    height = shell["height"]
    depth = max(0.2, front - back)
    thickness = 0.12
    mid_z = back + depth * 0.5
    wall_z = back - thickness * 0.5
    door_left = shell["doorOffset"] - shell["doorWidth"] * 0.5
    door_right = shell["doorOffset"] + shell["doorWidth"] * 0.5
    panels = []
    for name, x0, x1 in (("back_left", -half, door_left),
                         ("back_right", door_right, half)):
        if x1 - x0 <= 1e-3:
            continue
        panels.append((
            name,
            ((x0 + x1) * 0.5, height * 0.5, wall_z),
            (x1 - x0, height, thickness),
        ))
    if height - shell["doorHeight"] > 1e-3:
        panels.append((
            "back_lintel",
            (shell["doorOffset"], (shell["doorHeight"] + height) * 0.5, wall_z),
            (shell["doorWidth"], height - shell["doorHeight"], thickness),
        ))
    for name, x in (("left_wall", -half - thickness * 0.5),
                    ("right_wall", half + thickness * 0.5)):
        panels.append((name, (x, height * 0.5, mid_z), (thickness, height, depth)))
    return panels


def room_warnings(scene):
    """One warning for camera keys that sit outside the shot's room shell.

    A camera past a side wall or behind the back wall looks at the wall instead
    of the set, so the ControlNet's depth pass is a flat wall with the actors
    behind it. A camera above the wall top or below the floor is outside the
    set the same way. A camera in front of the open fourth wall is not
    reported: that wall is struck on purpose, so a wide shot looks in.

    The text only warns. It never moves a key, hides a wall or stops a render:
    every one of these framings can be the shot the director wants. A place
    with no room, or an exterior, has nothing to be outside of.
    """
    if not isinstance(scene, dict):
        return []
    env = scene.get("env") if isinstance(scene.get("env"), dict) else {}
    if not env.get("interior"):
        return []
    room = _room_env(env.get("room"))
    half = room["width"] * 0.5
    back, front = room["back"], room["front"]
    height = room["height"]
    # The walls are 0.12 m thick and their inner faces are the room's planes,
    # so a lens within a few centimetres of a plane still stands in the room.
    slack = 0.05
    total = 0
    outside = []
    for key in scene.get("keyframes") or []:
        if not isinstance(key, dict):
            continue
        pos = key.get("pos")
        if not isinstance(pos, (list, tuple)) or len(pos) < 3:
            continue
        try:
            x, y, z = (float(pos[index]) for index in range(3))
        except (TypeError, ValueError):
            continue
        total += 1
        moment = float(key.get("time") or 0.0)
        if x < -half - slack:
            outside.append((moment, "%.1f m past the left wall" % (-half - x)))
        elif x > half + slack:
            outside.append((moment, "%.1f m past the right wall" % (x - half)))
        elif z < back - slack:
            outside.append((moment, "%.1f m behind the back wall" % (back - z)))
        elif z > front + slack:
            # The fourth wall is open: a camera there looks into the room.
            continue
        elif y > height + slack:
            outside.append((moment, "%.1f m above the wall top" % (y - height)))
        elif y < -slack:
            outside.append((moment, "%.1f m below the floor" % (-y)))
    if not outside:
        return []
    size = "%.1f x %.1f x %.1f m room" % (
        room["width"], max(0.0, front - back), height,
    )
    moment, reason = outside[0]
    if len(outside) == 1:
        where = "its camera key at %.2f is %s of its %s" % (moment, reason, size)
    else:
        where = "%d of its %d camera keys sit outside its %s (%s at %.2f)" % (
            len(outside), total, size, reason, moment,
        )
    return ["%s; the room will not frame the shot as it stands" % where]


def _backdrop_env(value):
    """One optional 360 backdrop: the equirectangular file and its turn.

    The image is a still, so the scene stores only its path and the turn the
    director gave it. A location environment pack adds the matching depth
    panorama and its projection; an older manual capture keeps exactly the
    two fields it always had. Both renderers read the files themselves; an
    unreadable file leaves the sky colour in place and never stops a render.
    """
    source = value if isinstance(value, dict) else {}
    image = str(source.get("image") or "").strip()[:1024]
    if not image:
        return None
    yaw = _clamp(source.get("yaw", 0.0), -math.pi * 2.0, math.pi * 2.0)
    backdrop = {"image": image, "yaw": round(yaw, 3)}
    depth = str(source.get("depth") or "").strip()[:1024]
    if depth:
        backdrop["depth"] = depth
    clear = str(source.get("clear_image") or "").strip()[:1024]
    if clear:
        backdrop["clear_image"] = clear
    if str(source.get("projection") or "").strip().lower() == "equirect":
        backdrop["projection"] = "equirect"
    level = _clamp(source.get("level", 0.0), -math.pi * 0.5, math.pi * 0.5)
    if "level" in source and abs(level) > 1e-9:
        backdrop["level"] = round(level, 3)
    return backdrop


def camera_travel(scene):
    """How far one shot's lens travels and turns from its first camera key.

    Travel is the longest distance between the first key and any other key;
    turn is the largest angle between the first key's aim and any other key's
    aim. A shot whose lens stays inside the 360 backdrop's limit is locked
    off: the picture can stand behind it without sliding against the set.
    """
    scene = normalize_scene(scene)
    keys = scene.get("keyframes") or []
    if len(keys) < 2:
        return {"travel": 0.0, "turn": 0.0, "locked_off": True}

    def forward(key):
        yaw = float(key.get("yaw") or 0.0)
        pitch = float(key.get("pitch") or 0.0)
        return np.array([
            -math.sin(yaw) * math.cos(pitch),
            math.sin(pitch),
            -math.cos(yaw) * math.cos(pitch),
        ], dtype=np.float64)

    first = keys[0]
    base = np.array(first.get("pos") or [0.0, 0.0, 0.0], dtype=np.float64)
    aim = forward(first)
    travel = 0.0
    turn = 0.0
    for key in keys[1:]:
        pos = np.array(key.get("pos") or [0.0, 0.0, 0.0], dtype=np.float64)
        travel = max(travel, float(np.linalg.norm(pos - base)))
        other = forward(key)
        angle = math.degrees(math.acos(float(np.clip(np.dot(aim, other), -1.0, 1.0))))
        turn = max(turn, angle)
    return {
        "travel": round(travel, 3),
        "turn": round(turn, 2),
        "locked_off": bool(
            travel <= BACKDROP_MAX_TRAVEL_M and turn <= BACKDROP_MAX_TURN_DEG
        ),
    }


def backdrop_warnings(scene):
    """One warning when a 360 backdrop cannot stand behind this shot's lens.

    A 360 capture is a still picture, so it is drawn only for a locked-off
    shot: every camera key must stay within 0.5 m of the first and point
    within 5 degrees of its first aim. A wider move would swing the picture
    against the set. The text only warns: the backdrop stays in the scene and
    the render runs without it, because the move can be the shot the director
    wants. The tab shows the same limit beside its control.
    """
    if not isinstance(scene, dict):
        return []
    env = scene.get("env") if isinstance(scene.get("env"), dict) else {}
    backdrop = env.get("backdrop") if isinstance(env.get("backdrop"), dict) else {}
    if not str(backdrop.get("image") or "").strip():
        return []
    info = camera_travel(scene)
    if info["locked_off"]:
        return []
    return [
        "its 360 backdrop is not drawn: a locked-off shot may travel "
        "%.1f m and turn %.1f degrees, and this camera travels %.2f m and "
        "turns %.1f degrees" % (
            BACKDROP_MAX_TRAVEL_M, BACKDROP_MAX_TURN_DEG,
            info["travel"], info["turn"],
        )
    ]


_BACKDROP_CACHE = {}
_BACKDROP_DEPTH_CACHE = {}


def _backdrop_image(path):
    """One equirectangular capture as a float RGB array, or None.

    Pillow reads the file once per change: the cache is keyed by the path,
    size and modification time, so a replaced capture is read again. A
    missing file, an unreadable image or a build without Pillow leaves the
    sky colour in place instead of stopping the render.
    """
    text = str(path or "").strip()
    if not text:
        return None
    try:
        info = os.stat(text)
    except OSError:
        return None
    key = (text, info.st_mtime_ns, info.st_size)
    if key in _BACKDROP_CACHE:
        return _BACKDROP_CACHE[key]
    try:
        from PIL import Image
        with Image.open(text) as handle:
            picture = handle.convert("RGB")
            picture.thumbnail(BACKDROP_IMAGE_MAX)
            array = np.asarray(picture, dtype=np.float32) / 255.0
    except Exception as error:
        print("[Previz] 360 backdrop could not be read (%s): %s" % (text, error))
        return None
    if len(_BACKDROP_CACHE) >= 4:
        _BACKDROP_CACHE.pop(next(iter(_BACKDROP_CACHE)))
    _BACKDROP_CACHE[key] = array
    return array


def _equirect_sample(image, yaw, pitch, fov, width, height, turn=0.0, level=0.0):
    """Sample one equirectangular picture through a perspective camera.

    The mapping is the one the Blocking tab draws on its sphere: the camera's
    pitch and yaw give a world ray, the backdrop's own turn and level undo the
    sphere rotation, and the ray becomes longitude/latitude. A 2:1 panorama
    therefore yields the same view in the editor, the depth pass and the H3
    reference crop.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 2:
        image = image[..., None]
    image_h, image_w = image.shape[:2]
    if not image_w or not image_h:
        return None
    focal = (height * 0.5) / math.tan(
        math.radians(max(10.0, min(120.0, float(fov)))) * 0.5)
    xs = (np.arange(width, dtype=np.float64) + 0.5 - width * 0.5) / focal
    ys = (height * 0.5 - (np.arange(height, dtype=np.float64) + 0.5)) / focal
    gx, gy = np.meshgrid(xs, ys)
    cp, sp = math.cos(float(pitch)), math.sin(float(pitch))
    y1 = gy * cp + sp
    z1 = gy * sp - cp
    wx = gx * math.cos(float(yaw)) + z1 * math.sin(float(yaw))
    wz = -gx * math.sin(float(yaw)) + z1 * math.cos(float(yaw))
    wy = y1
    dx = wx * math.cos(float(turn)) - wz * math.sin(float(turn))
    dz = wx * math.sin(float(turn)) + wz * math.cos(float(turn))
    dy = wy
    if abs(float(level)) > 1e-9:
        cl, sl = math.cos(float(level)), math.sin(float(level))
        dy, dz = dy * cl + dz * sl, -dy * sl + dz * cl
    length = np.sqrt(gx * gx + gy * gy + 1.0)
    # Standard equirectangular layout: the image centre faces the camera's
    # forward (-Z) at yaw 0 and the right half is the camera's right (+X).
    # The old mapping put the centre at u=0.75 and reversed U, so a reverse
    # 180-degree cut landed on a mirrored side instead of the back seam.
    u = (0.5 + np.arctan2(dx, -dz) / (2.0 * math.pi)) % 1.0
    v = np.arccos(np.clip(dy / length, -1.0, 1.0)) / math.pi
    columns = np.clip((u * image_w).astype(np.int32), 0, image_w - 1)
    rows = np.clip((v * image_h).astype(np.int32), 0, image_h - 1)
    return image[rows, columns].astype(np.float32)


def equirect_perspective_view(image, yaw=0.0, pitch=0.0, fov=70.0,
                              width=1024, height=576, turn=0.0, level=0.0):
    """One perspective view cut from an equirectangular picture."""
    return _equirect_sample(
        image, yaw, pitch, fov, int(width), int(height), turn, level,
    )


def _backdrop_rgb(scene, pose, width, height):
    """The 360 capture as a frame's background, or None when it is not drawn.

    The picture sits on a sphere at the camera's first mark, so the tab draws
    it the way this samples it: the same equirectangular mapping, the same
    turn and the same locked-off rule. The depth buffer keeps the sky's zero,
    because a backdrop is a picture and not a surface: the control video's
    depth is about the set, and the capture must not flatten it.
    """
    env = scene.get("env") if isinstance(scene.get("env"), dict) else {}
    backdrop = env.get("backdrop") if isinstance(env.get("backdrop"), dict) else {}
    path = str(backdrop.get("image") or "").strip()
    # A legacy capture is one flat view and only makes sense on a locked-off
    # camera. An equirectangular environment pack is a whole sphere, so it
    # follows a moving lens and stays behind the cast.
    pack = (str(backdrop.get("projection") or "").lower() == "equirect"
            or bool(str(backdrop.get("depth") or "").strip()))
    if not path or (not pack and not camera_travel(scene)["locked_off"]):
        return None
    # The 360 panorama is the blocking backdrop. If its file cannot be read,
    # fall back to the location's clear main still so the set keeps a picture.
    clear = str(backdrop.get("clear_image") or "").strip()
    image = _backdrop_image(path)
    if image is None and clear:
        image = _backdrop_image(clear)
    if image is None:
        return None
    return _equirect_sample(
        image, float(pose.get("yaw") or 0.0), float(pose.get("pitch") or 0.0),
        float(pose.get("fov") or 45.0), width, height,
        float(backdrop.get("yaw") or 0.0), float(backdrop.get("level") or 0.0),
    )


def _backdrop_depth_image(path):
    """One equirectangular depth map as a float grayscale array, or None."""
    text = str(path or "").strip()
    if not text:
        return None
    try:
        info = os.stat(text)
    except OSError:
        return None
    key = (text, info.st_mtime_ns, info.st_size)
    if key in _BACKDROP_DEPTH_CACHE:
        return _BACKDROP_DEPTH_CACHE[key]
    try:
        from PIL import Image
        with Image.open(text) as handle:
            picture = handle.convert("L")
            picture.thumbnail(BACKDROP_IMAGE_MAX)
            array = np.asarray(picture, dtype=np.float32) / 255.0
    except Exception as error:
        print("[Previz] 360 depth map could not be read (%s): %s" % (text, error))
        return None
    if len(_BACKDROP_DEPTH_CACHE) >= 4:
        _BACKDROP_DEPTH_CACHE.pop(next(iter(_BACKDROP_DEPTH_CACHE)))
    _BACKDROP_DEPTH_CACHE[key] = array
    return array


def _backdrop_depth(scene, pose, width, height):
    """The environment pack's depth panorama for this lens, or None.

    The map is sampled with the same equirectangular mapping as the colour
    picture and only fills pixels no set geometry covers, so it sits behind
    the cast in the ControlNet guide instead of flattening the set.
    """
    env = scene.get("env") if isinstance(scene.get("env"), dict) else {}
    backdrop = env.get("backdrop") if isinstance(env.get("backdrop"), dict) else {}
    path = str(backdrop.get("depth") or "").strip()
    if not path:
        return None
    if (str(backdrop.get("projection") or "").lower() != "equirect"
            and not camera_travel(scene)["locked_off"]):
        return None
    image = _backdrop_depth_image(path)
    if image is None:
        return None
    sample = _equirect_sample(
        image, float(pose.get("yaw") or 0.0), float(pose.get("pitch") or 0.0),
        float(pose.get("fov") or 45.0), width, height,
        float(backdrop.get("yaw") or 0.0), float(backdrop.get("level") or 0.0),
    )
    return None if sample is None else sample[..., 0]


def _room_shell_tris(room):
    """The room's walls and doorway as triangles for the depth pass."""
    shell = _room_env(room)
    color = _hex_to_rgb01(shell["color"])
    tris = []
    for _, center, size in room_panels(shell):
        tris += _make_box_tris(list(center), list(size), color, 2)
    return tris


def _build_scene_triangles(scene, norm_t, pose_translation_scale=1.0,
                           track_targets="all_foreground",
                           track_points_per_actor="head_torso"):
    tris = []
    env = scene.get("env", {})
    ground = _hex_to_rgb01(env.get("groundColor", "#1f2937"))
    step = 4.0
    for gx in np.arange(-16.0, 16.0, step):
        for gz in np.arange(-16.0, 16.0, step):
            p0 = np.array([gx, 0.0, gz + step])
            p1 = np.array([gx + step, 0.0, gz + step])
            p2 = np.array([gx + step, 0.0, gz])
            p3 = np.array([gx, 0.0, gz])
            tris.append((p0, p1, p2, ground, 1))
            tris.append((p0, p2, p3, ground, 1))
    if env.get("interior", False):
        # The walls and the doorway come from the shot's place, so a warehouse
        # is not a kitchen and the lens keeps a set around the actor.
        tris += _room_shell_tris(env.get("room"))

    objects = scene.get("objects", [])
    # Track targets follow the actors, never the set or the props. "primary"
    # scales only the first actor's motion; "all_foreground" scales every
    # actor, so a walk keeps its relation to the rest of the cast.
    actor_indexes = [
        index for index, obj in enumerate(objects)
        if str(obj.get("kind") or "").lower() in ("character", "quadruped")
    ]
    tracked = set(actor_indexes)
    if track_targets == "primary" and actor_indexes:
        tracked = {actor_indexes[0]}
    scale = max(
        0.0, min(4.0, float(
            pose_translation_scale if pose_translation_scale is not None else 1.0
        )),
    )
    for index, obj in enumerate(objects):
        # A set piece this shot hides is not in the lens: it casts no depth,
        # so the guide shows the actor and not the piece in front of them.
        if obj.get("hidden"):
            continue
        seg_id = 3 + index
        pos, yaw, pitch = _eval_object_transform(obj, norm_t)
        if index in tracked and scale != 1.0:
            path = obj.get("path") if isinstance(obj.get("path"), list) else []
            anchor = np.array(
                path[0].get("pos") if path else obj.get("pos") or [0.0, 0.0, 0.0],
                dtype=np.float64,
            )
            moved = anchor + (pos - anchor) * scale
            # head_torso tracks the body through the set; full_body also
            # scales vertical motion, so crouches and jumps follow the path.
            if track_points_per_actor == "head_torso":
                moved[1] = pos[1]
            pos = moved
        sx, sy, sz = obj.get("scale", [1.0, 1.0, 1.0])
        color = _hex_to_rgb01(obj.get("color", "#4ea8de"))
        label = obj.get("label") or re.sub(r"_\d+$", "", str(obj.get("name") or ""))
        kind = str(obj.get("kind") or "box").lower()
        if kind in ("character", "quadruped"):
            state = _object_rig_state(obj, norm_t, index)
            local = _rig_object_tris(
                kind, float(sx), float(sy), float(sz), color, seg_id, state,
            )
        else:
            pose = _pose_at(
                obj.get("path") if isinstance(obj.get("path"), list) else [],
                norm_t, obj.get("pose") or "stand",
            )
            local = _object_triangles(
                obj.get("kind", "box"), label,
                float(sx), float(sy), float(sz), color, seg_id, pose,
                mesh=obj.get("mesh") or "",
            )
        tris += _transform_local_tris(local, pos, yaw, pitch, seg_id=seg_id)
    return tris


def _world_to_cam(points, cam_pos, yaw, pitch):
    rel = points - cam_pos
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    x1 = rel[:, 0] * cy + rel[:, 2] * sy
    y1 = rel[:, 1]
    z1 = -rel[:, 0] * sy + rel[:, 2] * cy
    cp, sp = math.cos(-pitch), math.sin(-pitch)
    return np.stack([x1, y1 * cp - z1 * sp, y1 * sp + z1 * cp], axis=-1)


def _clip_near_plane(tri_cam, near_z=0.15):
    verts = [tri_cam[0], tri_cam[1], tri_cam[2]]
    inside = [vertex[2] <= -near_z for vertex in verts]
    count = sum(inside)
    if count == 0:
        return []
    if count == 3:
        return [tri_cam]

    def intersect(a, b):
        t = (-near_z - a[2]) / (b[2] - a[2])
        return a + t * (b - a)

    poly = []
    for index in range(3):
        cur, cur_in = verts[index], inside[index]
        prev, prev_in = verts[index - 1], inside[index - 1]
        if cur_in:
            if not prev_in:
                poly.append(intersect(prev, cur))
            poly.append(cur)
        elif prev_in:
            poly.append(intersect(prev, cur))
    if len(poly) == 3:
        return [np.array(poly, dtype=np.float64)]
    if len(poly) == 4:
        return [
            np.array([poly[0], poly[1], poly[2]], dtype=np.float64),
            np.array([poly[0], poly[2], poly[3]], dtype=np.float64),
        ]
    return []


def _render_frame(scene, norm_t, width, height, depth_near=0.5, depth_far=20.0,
                  pose_translation_scale=1.0, track_targets="all_foreground",
                  track_points_per_actor="head_torso",
                  include_background_lock_tracks=True, include_backdrop=True,
                  include_backdrop_depth=False):
    """One frame: lit RGB, normalised depth, raw z-buffer and segment ids."""
    pose = camera_at(scene, norm_t)
    # Background lock tracks keep the camera's authored move. Without them the
    # camera translation follows pose_translation_scale with the actors.
    if not include_background_lock_tracks:
        scale = max(
            0.0, min(4.0, float(
                pose_translation_scale
                if pose_translation_scale is not None else 1.0
            )),
        )
        if scale != 1.0:
            keys = scene.get("keyframes") or []
            anchor = np.array(
                keys[0].get("pos") if keys else [0.0, 1.6, 6.0],
                dtype=np.float64,
            )
            pose["pos"] = anchor + (pose["pos"] - anchor) * scale
    cam_pos, yaw, pitch, fov = pose["pos"], pose["yaw"], pose["pitch"], pose["fov"]
    focal = (height * 0.5) / math.tan(math.radians(max(10.0, min(120.0, fov))) * 0.5)
    half_w, half_h = width * 0.5, height * 0.5

    sky = _hex_to_rgb01(scene.get("env", {}).get("skyColor", "#161b26"))
    rgb = np.broadcast_to(sky, (height, width, 3)).copy()
    # A 360 capture stands behind a locked-off lens. The depth pass leaves it
    # out: it is a picture, not a surface, and the control video reads depth.
    if include_backdrop:
        background = _backdrop_rgb(scene, pose, width, height)
        if background is not None:
            rgb = background
    z_buf = np.full((height, width), np.inf, dtype=np.float32)
    seg_buf = np.zeros((height, width), dtype=np.int32)

    light = np.array([[0.48, 0.78, 0.40]], dtype=np.float64)
    light /= np.linalg.norm(light)
    cam_light = _world_to_cam(light + cam_pos, cam_pos, yaw, pitch)[0]
    cam_light /= max(1e-6, np.linalg.norm(cam_light))

    triangles = _build_scene_triangles(
        scene, norm_t,
        pose_translation_scale=pose_translation_scale,
        track_targets=track_targets,
        track_points_per_actor=track_points_per_actor,
    )
    if triangles:
        world = np.array(
            [[tri[0], tri[1], tri[2]] for tri in triangles], dtype=np.float64,
        ).reshape(-1, 3)
        cam_points = _world_to_cam(world, cam_pos, yaw, pitch).reshape(-1, 3, 3)
        for index, (_, _, _, base_color, seg_id) in enumerate(triangles):
            tri_cam = cam_points[index]
            normal = np.cross(tri_cam[1] - tri_cam[0], tri_cam[2] - tri_cam[0])
            length = np.linalg.norm(normal)
            if length < 1e-8:
                continue
            normal /= length
            if np.dot(normal, tri_cam[0]) > 0.0:
                normal = -normal
            diffuse = max(0.0, float(np.dot(normal, cam_light)))
            lit = np.clip(base_color * (0.38 + 0.68 * diffuse), 0.0, 1.0).astype(np.float32)
            for clipped in _clip_near_plane(tri_cam):
                depths = -clipped[:, 2]
                inv_z = 1.0 / depths
                sx = half_w + (clipped[:, 0] * focal) * inv_z
                sy = half_h - (clipped[:, 1] * focal) * inv_z
                min_x = max(0, int(math.floor(min(sx))))
                max_x = min(width - 1, int(math.ceil(max(sx))))
                min_y = max(0, int(math.floor(min(sy))))
                max_y = min(height - 1, int(math.ceil(max(sy))))
                if min_x > max_x or min_y > max_y:
                    continue
                denom = ((sy[1] - sy[2]) * (sx[0] - sx[2])
                         + (sx[2] - sx[1]) * (sy[0] - sy[2]))
                if abs(denom) < 1e-6:
                    continue
                inv_denom = 1.0 / denom
                xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
                ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
                gx, gy = np.meshgrid(xs, ys)
                w0 = ((sy[1] - sy[2]) * (gx - sx[2])
                      + (sx[2] - sx[1]) * (gy - sy[2])) * inv_denom
                w1 = ((sy[2] - sy[0]) * (gx - sx[2])
                      + (sx[0] - sx[2]) * (gy - sy[2])) * inv_denom
                w2 = 1.0 - w0 - w1
                inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
                if not np.any(inside):
                    continue
                pix_z = 1.0 / np.maximum(
                    1e-6, w0 * inv_z[0] + w1 * inv_z[1] + w2 * inv_z[2],
                )
                view = (slice(min_y, max_y + 1), slice(min_x, max_x + 1))
                visible = inside & (pix_z < z_buf[view])
                if not np.any(visible):
                    continue
                z_buf[view][visible] = pix_z[visible]
                rgb[view][visible] = lit
                seg_buf[view][visible] = seg_id

    sky_mask = np.isinf(z_buf)
    span = max(0.1, float(depth_far) - float(depth_near))
    depth = 1.0 - np.clip((z_buf - float(depth_near)) / span, 0.0, 1.0)
    depth[sky_mask] = 0.0
    if include_backdrop_depth:
        # The environment pack's depth fills only the pixels the set leaves
        # empty. It is a far background, never a surface in front of an actor.
        background_depth = _backdrop_depth(scene, pose, width, height)
        if background_depth is not None:
            depth = depth.copy()
            depth[sky_mask] = np.clip(background_depth[sky_mask], 0.0, 1.0)
    return rgb.astype(np.float32), depth.astype(np.float32), z_buf, seg_buf


# ---------------------------------------------------------------------------
# Public renders.
# ---------------------------------------------------------------------------
def film_size(aspect_ratio, width=PREVIZ_WIDTH):
    """A film-aspect previz size at the requested width."""
    text = str(aspect_ratio or "").strip()
    match = re.match(r"^(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", text)
    if match:
        aspect = float(match.group(1)) / max(1e-6, float(match.group(2)))
    elif text.lower().startswith("21:9"):
        aspect = 21.0 / 9.0
    else:
        aspect = 16.0 / 9.0
    width = max(256, int(width))
    height = max(256, int(round(width / max(1e-6, aspect))))
    return width, height


def render_depth_frames(scene, width, height, frame_count,
                        depth_near=0.5, depth_far=20.0,
                        include_backdrop_depth=True):
    """The depth pass for one shot, as [N, H, W, 3] float32 in 0..1."""
    scene = normalize_scene(scene)
    count = max(2, int(frame_count))
    frames = np.empty((count, int(height), int(width), 3), dtype=np.float32)
    for index in range(count):
        _rgb, depth, _z, _seg = _render_frame(
            scene, index / float(count - 1), int(width), int(height),
            depth_near=depth_near, depth_far=depth_far,
            include_backdrop=False,
            include_backdrop_depth=include_backdrop_depth,
        )
        frames[index] = np.stack([depth, depth, depth], axis=-1)
    return frames


def render_previz_frames(scene, width, height, frame_count):
    """The lit colour frames of one shot's blocking, as [N, H, W, 3] float32.

    The scene is normalized once, so a long debug video does not re-read the
    set for every frame. Frame 0 and the last frame are the same pictures
    ``render_previz_frame`` gives at time 0 and 1.
    """
    scene = normalize_scene(scene)
    count = max(2, int(frame_count))
    width = max(1, int(width))
    height = max(1, int(height))
    frames = np.empty((count, height, width, 3), dtype=np.float32)
    for index in range(count):
        rgb, _depth, _z, _seg = _render_frame(
            scene, index / float(count - 1), width, height,
        )
        frames[index] = rgb
    return frames


def render_previz_frame(scene, width, height, time=0.0):
    """One lit colour still of the scene; frame 0 is the storyboard reference.

    ``time`` runs from 0 at the first frame to 1 at the last, so a caller can
    ask for the blocking picture at the end of a shot whose camera moves. The
    value is clamped, and an unreadable one keeps frame 0.
    """
    try:
        at = min(1.0, max(0.0, float(time)))
    except (TypeError, ValueError):
        at = 0.0
    rgb, _depth, _z, _seg = _render_frame(normalize_scene(scene), at, int(width), int(height))
    return rgb


def _grow_mask(mask, pixels):
    """Dilate one boolean mask by whole pixels, capped for render speed."""
    out = np.asarray(mask, dtype=bool)
    steps = max(0, min(24, int(pixels or 0)))
    for _ in range(steps):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            padded[1:-1, 1:-1] | padded[:-2, 1:-1] | padded[2:, 1:-1]
            | padded[1:-1, :-2] | padded[1:-1, 2:]
        )
    return out


def _edge_map(rgb, low_threshold, high_threshold):
    """A cheap Canny-style gradient map in 0..1 for the control pass.

    Normals are not rescaled by a 95th percentile: the thresholds are the
    values the ControlNet tab exposes, so the same numbers mean the same
    thing from shot to shot and from one render size to another.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    magnitude = np.hypot(gx, gy)
    low = max(0.0, min(1.0, float(low_threshold)))
    high = max(low + 1e-4, min(1.0, float(high_threshold)))
    return np.clip((magnitude - low) / (high - low), 0.0, 1.0)


def _draw_composition_guides(frame):
    """Rule-of-thirds guides on frame 0 of the control pass."""
    height, width = frame.shape[:2]
    colour = 0.65
    for x in (width // 3, (2 * width) // 3):
        frame[:, max(0, x - 1):min(width, x + 1), :] = colour
    for y in (height // 3, (2 * height) // 3):
        frame[max(0, y - 1):min(height, y + 1), :, :] = colour


#: The range a scene with nothing in front of the camera falls back to. It is
#: only reached by an empty set, because a built scene always has geometry.
_AUTO_DEPTH_FALLBACK = (0.5, 20.0)


def _auto_depth_range(scene, depth_near=0.0, depth_far=0.0,
                      pose_translation_scale=1.0,
                      track_targets="all_foreground",
                      track_points_per_actor="head_torso",
                      include_background_lock_tracks=True):
    """The depth range the scene itself spans, for a tab value of 0.

    A fixed range is a guess about the set: 0.5-20 puts everything past 20
    units on one flat white plane, and a close shot loses its foreground to
    the same clip. So 0 means "read the shot": the camera path and the
    geometry give the nearest and farthest point the pass can see, and the
    range takes that span with a margin. A positive tab value still wins, so
    an override is used exactly as written.
    """
    near = max(0.0, float(depth_near or 0.0))
    far = max(0.0, float(depth_far or 0.0))
    if near > 0.0 and far > 0.0:
        return near, max(far, near + 0.1)
    # Measure what the camera actually sees, not the whole set. Every triangle
    # behind the camera or outside the frame used to stretch the range: a
    # high-angle shot of one branch got far = 33 and a depth pass that moved
    # only 0.12 of the ramp. Tiny sample frames hold the real on-screen depths.
    samples = []
    for norm_t in (0.0, 0.5, 1.0):
        try:
            _rgb, _depth, raw_z, _segments = _render_frame(
                scene, norm_t, 160, 68,
                pose_translation_scale=pose_translation_scale,
                track_targets=track_targets,
                track_points_per_actor=track_points_per_actor,
                include_background_lock_tracks=include_background_lock_tracks,
                include_backdrop=False,
            )
        except Exception:
            continue
        on_screen = raw_z[np.isfinite(raw_z)]
        if on_screen.size:
            samples.append(on_screen)
    depths = []
    if samples:
        depths = [float(np.min(np.concatenate(samples))),
                  float(np.max(np.concatenate(samples)))]
    else:
        for norm_t in (0.0, 0.5, 1.0):
            pose = camera_at(scene, norm_t)
            cam_pos = np.array(pose["pos"], dtype=np.float64)
            yaw = float(pose["yaw"])
            pitch = float(pose["pitch"])
            # The pass scales a camera translation when the background lock
            # tracks are off; the range has to measure the camera the pass
            # actually uses.
            if not include_background_lock_tracks:
                scale = max(0.0, min(4.0, float(pose_translation_scale or 1.0)))
                if scale != 1.0:
                    keys = scene.get("keyframes") or []
                    anchor = np.array(
                        keys[0].get("pos") if keys else [0.0, 1.6, 6.0],
                        dtype=np.float64,
                    )
                    cam_pos = anchor + (cam_pos - anchor) * scale
            try:
                triangles = _build_scene_triangles(
                    scene, norm_t,
                    pose_translation_scale=pose_translation_scale,
                    track_targets=track_targets,
                    track_points_per_actor=track_points_per_actor,
                )
            except Exception:
                continue
            for triangle in triangles:
                points = _world_to_cam(
                    np.array([triangle[0], triangle[1], triangle[2]],
                             dtype=np.float64),
                    cam_pos, yaw, pitch,
                )
                for point in points:
                    # A point behind the camera has no depth on screen.
                    if float(point[2]) < 0.0:
                        depths.append(-float(point[2]))
    if not depths:
        return (near or _AUTO_DEPTH_FALLBACK[0],
                far or _AUTO_DEPTH_FALLBACK[1])
    low = min(depths)
    high = max(depths)
    if near <= 0.0:
        near = max(0.05, round(low * 0.9, 3))
    # The far plane keeps just enough margin to hold the deepest point on the
    # depth ramp instead of clipping the back wall to white.
    if far <= 0.0:
        far = max(near + 0.1, round(max(high * 1.1, low + 1.0), 3))
    return near, far


def depth_tensor(scene, width, height, frame_count, out_width=None, out_height=None,
                 depth_near=0.0, depth_far=0.0, pose_translation_scale=1.0,
                 track_targets="all_foreground",
                 track_points_per_actor="head_torso",
                 include_background_lock_tracks=True,
                 include_frame0_composition_guides=False,
                 mask_target="primary", mask_grow_px=0,
                 canny_low_threshold=0.18, canny_high_threshold=0.38,
                 include_canny_edges=False):
    """The control video as a torch IMAGE batch, resized to the H3 size.

    Frames render at the Blocking tab's own film-aspect size and are resized
    one at a time, so a 124-frame shot never holds a second full-size copy of
    the pass in memory. The depth range, actor tracking and mask all come from
    the ControlNet tab and are applied per frame. Canny edge detail is opt-in:
    with include_canny_edges off the pass stays a pure depth pass, whatever the
    two thresholds say.
    """
    import torch
    import torch.nn.functional as functional

    scene = normalize_scene(scene)
    depth_near, depth_far = _auto_depth_range(
        scene, depth_near, depth_far,
        pose_translation_scale=pose_translation_scale,
        track_targets=track_targets,
        track_points_per_actor=track_points_per_actor,
        include_background_lock_tracks=include_background_lock_tracks,
    )
    count = max(2, int(frame_count))
    out_width = max(64, int(out_width or width))
    out_height = max(64, int(out_height or height))
    tensor = torch.empty((count, out_height, out_width, 3), dtype=torch.float32)
    resize = (int(width) != out_width) or (int(height) != out_height)
    objects = scene.get("objects") or []
    actor_indexes = [
        index for index, obj in enumerate(objects)
        if str(obj.get("kind") or "").lower() in ("character", "quadruped")
    ]
    if mask_target == "primary" and actor_indexes:
        mask_segments = {3 + actor_indexes[0]}
    elif actor_indexes:
        mask_segments = {3 + index for index in actor_indexes}
    else:
        mask_segments = {3 + index for index in range(len(objects))}
    apply_edges = (
        bool(include_canny_edges)
        and 0.0 <= float(canny_low_threshold) < float(canny_high_threshold) <= 1.0
        and bool(mask_segments)
    )
    for index in range(count):
        rgb, depth, _z, seg = _render_frame(
            scene, index / float(count - 1), int(width), int(height),
            depth_near=depth_near, depth_far=depth_far,
            pose_translation_scale=pose_translation_scale,
            track_targets=track_targets,
            track_points_per_actor=track_points_per_actor,
            include_background_lock_tracks=include_background_lock_tracks,
            # The control guide reads the set's depth and edges. A 360 capture
            # is a background picture, so it must not add sky edges here; its
            # matching depth panorama fills only the empty background pixels.
            include_backdrop=False,
            include_backdrop_depth=True,
        )
        guide = depth
        if apply_edges:
            mask = np.isin(seg, list(mask_segments))
            mask = _grow_mask(mask, mask_grow_px)
            edges = _edge_map(rgb, canny_low_threshold, canny_high_threshold)
            guide = np.clip(depth + edges * mask * 0.35, 0.0, 1.0)
        if index == 0 and include_frame0_composition_guides:
            guide = np.repeat(guide[..., None], 3, axis=-1).copy()
            _draw_composition_guides(guide)
            guide = guide[..., 0]
        frame = torch.from_numpy(np.stack([guide, guide, guide], axis=-1))
        if resize:
            frame = functional.interpolate(
                frame.permute(2, 0, 1).unsqueeze(0),
                size=(out_height, out_width), mode="bilinear",
                align_corners=False, antialias=True,
            )[0].permute(1, 2, 0)
        tensor[index] = frame
    return tensor
