"""triXope Film Auteur Studio — shot planning and project state.

Pure helpers with no ComfyUI imports, so the node shell can plan placeholders and
tests can exercise the rules without a GPU. The node routes the real sampler
through the same shot list; the ids and the shape of a shot are the contract
between the backend and the timeline UI.

A shot is::

    {"id": "shot_001", "index": 1, "section": 1, "label": "Shot 1",
     "prompt": "...", "camera": "...", "action": "...", "duration": 5.0,
     "status": "placeholder"}

``camera`` and ``action`` are the shot's own line already taken apart: the camera phrase the H3
shot-list formatter put first, and the action it frames. The editor renders the action, so a row
starts with the shot rather than with a camera direction, and it never has to recognise camera
words. A hand-written prompt that does not have the formatter's shape keeps an empty camera.

The UI adds layout (``start``/``end``) and per-shot render fields when a shot is
written out; ``merge_project`` keeps those fields when the plan still contains
the same shot id.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

try:
    from . import film_auteur_camera as _film_auteur_camera
except ImportError:                 # loaded outside the package (tests, standalone tools)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import film_auteur_camera as _film_auteur_camera

_CAMERA_ANGLE_ALTERNATES = _film_auteur_camera.CAMERA_ANGLE_ALTERNATES
_CAMERA_SIZES = getattr(
    _film_auteur_camera, "CAMERA_SIZES",
    ("extreme wide", "wide", "full", "medium wide", "medium",
     "medium close", "close", "extreme close"),
)
_CAMERA_SIZE_TEXT = getattr(_film_auteur_camera, "CAMERA_SIZE_TEXT", {})
_camera_angle = _film_auteur_camera.camera_angle
_camera_size = getattr(
    _film_auteur_camera, "camera_size", lambda camera: ("medium", None),
)
_camera_step = getattr(
    _film_auteur_camera, "camera_step", lambda size, direction: (size, direction),
)
_reframe_camera = getattr(_film_auteur_camera, "reframe_camera", None)
_reframe_camera_angle = _film_auteur_camera.reframe_camera_angle
# A pack updated one file at a time can leave an older film_auteur_camera.py beside this
# module. Reading the fallback this way keeps every node importable; copying the current
# camera module in restores the shared constant.
_FALLBACK_CAMERA = getattr(_film_auteur_camera, "FALLBACK_CAMERA", "a wide shot")

def _reframe_shot_camera(camera, size_match, angle_match, size, angle):
    """Rewrite a shot camera's size and/or angle; the distance is optional."""
    if _reframe_camera is not None:
        return _reframe_camera(
            camera, size_match, angle_match, size, angle, _CAMERA_SIZE_TEXT,
        )
    if angle is not None:
        try:
            return _reframe_camera_angle(camera, angle_match, angle)
        except TypeError:       # an older camera module's two-argument helper
            return _reframe_camera_angle(camera, angle)
    return camera

FPS_VALUES = [8, 12, 16, 24, 25, 30, 48, 50, 60]


def _timeline_number(value, fallback=0.0):
    """A finite timeline number, or ``fallback`` for anything unreadable.

    Timeline state travels through the workflow, the editor's JSON and the
    project file, so a saved clip can carry a null, a numeric string or a value
    an earlier layout wrote. Repairing one bad number here keeps it from
    failing a whole run: the plan's own length takes its place.
    """
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    if number != number or number in (float("inf"), float("-inf")):
        return fallback
    return number


def _timeline_int(value, fallback=0):
    """``value`` as an int, or ``fallback`` when it is not a finite number."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return fallback


def _project_transitions(project):
    """The project's effect transitions, de-duplicated by clip pair."""
    raw = project.get("transitions") if isinstance(project, dict) else None
    seen = set()
    kept = []
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, dict):
            continue
        left = str(entry.get("from") or "").strip()
        right = str(entry.get("to") or "").strip()
        text = str(entry.get("mode") or entry.get("type") or "").strip().lower()
        text = " ".join(text.replace("-", " ").replace("_", " ").split())
        if text in ("crossfade", "cross fade"):
            mode = "cross dissolve"
        elif text in ("dip to colour", "dip colour"):
            mode = "dip to color"
        elif text in ("morphcut", "morph"):
            mode = "morph cut"
        elif text in ("cross dissolve", "dip to color", "morph cut"):
            mode = text
        else:
            continue
        if not left or not right or left == right:
            continue
        pair = (left, right)
        if pair in seen:
            continue
        seen.add(pair)
        kept.append({"from": left, "to": right, "mode": mode})
    return kept


def _timeline_items(value):
    """A list or tuple as a list; any other saved value is an empty list."""
    return list(value) if isinstance(value, (list, tuple)) else []


_SHOT_HEADER = re.compile(r"\[\s*shot\s+(\d+)\s*\]", re.IGNORECASE)
_SOUNDSCAPE_SHOT_LINE = re.compile(
    r"^\s*Shot\s+(\d+)\s*[:\-\u2013\u2014]\s*(.*?)\s*$",
    re.IGNORECASE,
)
_PIPE_SPLIT = re.compile(r"\s*\|\s*")
# Where one shot's line ends: the next shot, or the H3 sections that follow the shot lines.
_SECTION_HEADER = re.compile(
    r"(?im)^[ \t]*(?P<name>subject_definitions|summary|retention_analysis|detailed_description|"
    r"integrated_multimodal_description|overall_soundscape|non_diegetic_music)[ \t]*:[ \t]*"
)
# The shot-list formatter writes one shot line as a camera phrase and an action. One rule decides
# whether the words before "as" are a camera phrase: the clause has to be about a camera.
_CAMERA_WORD = re.compile(
    r"\b(?:shot|angle|close[- ]?up|camera|lens|framing|frame|push|pull|zoom|pan|tilt|track|truck"
    r"|dolly|crane|handheld|hand-held|overhead|pov|view|perspective|arc|whip|static|wide|medium"
    r"|establishing|over-the-shoulder)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*")
# A finite verb is what turns a clause into action: "walks", "gets", "parked".
_VERB_LIKE = re.compile(r"[a-z]{3,}(?:s|ed)", re.IGNORECASE)
# The formatter gives such a clause an article ("an over Bob's shoulder"), so one is skipped.
_ARTICLE = frozenset({"a", "an", "the"})
# A clause that opens with a preposition and has no verb places the camera instead.
_PREPOSITION = frozenset(
    "over under behind above below through across inside outside beside between beyond from in on at"
    " by near around along past against".split()
)
_AS_CLAUSE = re.compile(r"^(?P<camera>[^.]{1,120}?)\s+as\s+(?P<action>.+)$", re.IGNORECASE)
_SENTENCE = re.compile(r"^(?P<camera>[^.]{1,160}\.)\s*(?P<action>.+)$")
# A scene heading is "INT./EXT. <location>" with an optional time of day, the way the shot-list
# formatter opens each shot line. It names where the shot plays, never a camera.
_SCENE_SLUG = re.compile(
    r"^(?:INT\.|EXT\.|INT\.\/EXT\.|EXT\.\/INT\.|EXT\/INT\.|I\/E\.|EST\.)", re.IGNORECASE,
)
_SCENE_TIME_OF_DAY = re.compile(
    r"^[ \t][^\n]{1,80}?[-\u2013\u2014]\s*"
    r"(?:DAY|NIGHT|DAWN|DUSK|CONTINUOUS|LATER|MORNING|AFTERNOON|EVENING|MIDNIGHT|MAGIC HOUR)\b",
    re.IGNORECASE,
)
_BARE_HEADING = re.compile(r"^[ \t]+[^\n]{1,80}?(?=\.(?:\s|$)|$)")


def split_scene_heading(text):
    """(heading, rest) when a shot line opens with an INT./EXT. scene heading.

    A heading ends at its time of day, or at the end of its own sentence when it has none
    ("INT. VAN"), exactly as js/film_auteur_studio.js findSceneHeading reads it.
    """
    value = str(text or "")
    slug = _SCENE_SLUG.match(value)
    if slug is None:
        return "", value
    rest = value[slug.end():]
    end = _SCENE_TIME_OF_DAY.match(rest) or _BARE_HEADING.match(rest)
    if end is None:
        return "", value
    heading = value[:slug.end()] + end.group()
    return heading, value[len(heading):]


def _clause_heads_camera(clause):
    """The one camera rule: a clause is a camera phrase when it is about a camera.

    Its head noun is a camera word - the first one no finite verb comes before. So "a view of the
    parked cars" is about the view, while "The crowd gets a view" is about the crowd and
    "A car parked outside" never names a camera at all. A clause opening with a preposition and
    carrying no verb of its own places the camera instead ("over Bob's shoulder", "from the
    doorway").
    """
    tokens = [match.group().lower() for match in _WORD.finditer(clause)]
    for position, token in enumerate(tokens):
        if _CAMERA_WORD.search(token) is None:
            continue
        if not any(_VERB_LIKE.fullmatch(before) for before in tokens[:position]):
            return True
    opening = tokens[1:] if tokens and tokens[0] in _ARTICLE else tokens
    return (
        bool(opening)
        and opening[0] in _PREPOSITION
        and not any(_VERB_LIKE.fullmatch(token) for token in tokens)
    )


# Fields the timeline owns for a shot. Re-planning keeps them so a re-queue does
# not forget which shots are already rendered, how they are graded, or the text
# the user rewrote for them.
_KEPT_SHOT_FIELDS = ("status", "segment", "segment_url", "thumb", "thumb_image", "frame", "keyframe", "hash", "upscaled", "dlss5", "face_detailed", "latent_file", "audio_file", "audio_url", "audio_samples", "audio_sample_rate", "audio_attempt", "seed", "source_duration", "base_duration", "duration", "trim_in", "trim_out", "extend_head", "extend_tail", "error", "start", "video_track", "audio_track", "description", "start_state", "end_state", "heading", "blocking", "opacity", "color_fx", "effects",
                    "volume", "preview_prompt", "scene_prompt", "scene_beats",
                    "audio_unlinked", "audio_start", "audio_end", "audio_duration",
                    "audio_trim_in", "audio_trim_out", "audio_extend_head", "audio_extend_tail",
                    "video_deleted", "audio_deleted")

#: Fields that describe media, not the plan. One row per shot and one row per
#: scene render different things, so switching the plan's shape drops the old
#: clip instead of marking the new unit rendered with it.
_SCENE_SHAPE_CLIP_FIELDS = (
    "status", "segment", "segment_url", "thumb", "thumb_image", "frame",
    "keyframe", "hash", "upscaled", "dlss5", "face_detailed", "latent_file",
    "audio_file", "audio_url",
    "audio_samples", "audio_sample_rate", "audio_attempt", "source_duration",
    "base_duration", "trim_in", "trim_out", "extend_head", "extend_tail",
    "error", "conditioning_prompt", "preview_prompt", "start", "end",
    "scene_prompt", "scene_beats",
)


def _plan_row_shape(shot):
    """What one planned row describes: a shot, a legacy scene lead, or a scene.

    A legacy scene render still has one row per shot, but its lead spans the
    scene and its later rows are covered by it, so turning scene mode off has
    to treat those rows as a different unit from plain shots.
    """
    if not isinstance(shot, dict):
        return "shot"
    if shot.get("scene_shots"):
        return "scene"
    try:
        lead = float(shot.get("scene_lead_duration") or 0.0)
    except (TypeError, ValueError):
        lead = 0.0
    if lead > 0.0 or shot.get("covered_by"):
        return "legacy-scene"
    return "shot"


def _legacy_scene_media(old, previous, scene):
    """The clip a legacy scene render can keep when its scene is collapsed.

    Before planning-time collapse, scene mode rendered one clip on the scene's
    first row and left the rows it covered as placeholders; the lead's own
    planned length lived in ``scene_lead_duration``. If the new scene row has
    exactly those members and the same length, that clip is this scene's clip
    and belongs on the row; otherwise the media describes a unit the plan no
    longer has.
    """
    if not isinstance(old, dict) or not isinstance(scene, dict):
        return None
    try:
        lead_duration = float(old.get("scene_lead_duration") or 0.0)
    except (TypeError, ValueError):
        lead_duration = 0.0
    if lead_duration <= 0.0:
        return None
    if old.get("status") != "rendered" and not old.get("segment"):
        return None
    members = scene.get("scene_shots")
    if not isinstance(members, list) or not members:
        return None
    member_ids = [
        member.get("id") for member in members if isinstance(member, dict)
    ]
    if len(member_ids) != len(members):
        return None
    covered = [
        shot for shot in previous.values()
        if (isinstance(shot, dict) and shot.get("covered_by") == old.get("id")
            and not shot.get("segment"))
    ]
    covered.sort(key=lambda shot: _timeline_number(shot.get("start"), 0.0))
    previous_ids = [old.get("id")] + [shot.get("id") for shot in covered]
    if previous_ids != member_ids:
        return None
    # Each member's own planned length decides where the clip's cuts are; a
    # scene with the same total but different cuts is a different take.
    previous_durations = [
        _timeline_number(old.get("scene_lead_duration"), 0.0),
    ] + [_timeline_number(shot.get("duration"), 0.0) for shot in covered]
    plan_durations = [
        _timeline_number(member.get("duration"), 0.0) for member in members
    ]
    if len(previous_durations) != len(plan_durations):
        return None
    if any(abs(left - right) > 0.001
           for left, right in zip(previous_durations, plan_durations)):
        return None
    if abs(_timeline_number(old.get("duration"), 0.0)
           - _timeline_number(scene.get("duration"), 0.0)) > 0.001:
        return None
    return {
        field: old[field]
        for field in _SCENE_SHAPE_CLIP_FIELDS if field in old
    }

#: The grade controls one clip or adjustment layer carries. Every one of them is
#: zero at its neutral setting, so an untouched clip is passed through.
COLOR_FX_KEYS = ("exposure", "contrast", "saturation", "temperature", "tint")
_COLOR_FX_LIMITS = {
    "exposure": (-2.0, 2.0),
    "contrast": (-1.0, 1.0),
    "saturation": (-1.0, 1.0),
    "temperature": (-1.0, 1.0),
    "tint": (-1.0, 1.0),
}
DEFAULT_LEAVE_COLOR_HEX = "#ff0000"


def _fx_value(value, low, high):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if number != number:
        return 0.0
    return round(max(low, min(high, number)), 3)


def _fx_flag(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def _fx_color_hex(value):
    text = str(value or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", text):
        return text.lower()
    if re.fullmatch(r"[0-9a-fA-F]{6}", text):
        return "#" + text.lower()
    return DEFAULT_LEAVE_COLOR_HEX


def normalize_color_fx(value):
    """One clip's grade, every control inside its range and neutral by default."""
    value = value if isinstance(value, dict) else {}
    grade = {
        key: _fx_value(value.get(key), *_COLOR_FX_LIMITS[key])
        for key in COLOR_FX_KEYS
    }
    grade["leave_color"] = _fx_flag(value.get("leave_color"))
    grade["leave_color_hex"] = _fx_color_hex(value.get("leave_color_hex"))
    return grade


def has_color_fx(value):
    grade = normalize_color_fx(value)
    return any(abs(grade[key]) > 1e-6 for key in COLOR_FX_KEYS)


#: Optical effects a clip carries on top of its grade: black-and-white film
#: grain, film scratches, CRT scan lines, gate weave, colour fringing, a blurred
#: border and a vignette. Each is off at zero, so an untouched clip is passed
#: through unchanged. ``scan_lines`` is a count of scratches, not a fraction;
#: ``crt_scan_lines`` is an amount.
SHOT_EFFECT_KEYS = (
    "grain", "scan_lines", "crt_scan_lines", "gate_weave", "aberration",
    "edge_blur", "vignette",
)
_SHOT_EFFECT_LIMITS = {
    "grain": (0.0, 1.0),
    "scan_lines": (0.0, 24.0),
    "crt_scan_lines": (0.0, 1.0),
    "gate_weave": (0.0, 1.0),
    "aberration": (0.0, 1.0),
    "edge_blur": (0.0, 1.0),
    "vignette": (0.0, 1.0),
}


def normalize_shot_effects(value):
    """One clip's optical effects, every control inside its range and off."""
    value = value if isinstance(value, dict) else {}
    effects = {
        key: _fx_value(value.get(key), *_SHOT_EFFECT_LIMITS[key])
        for key in SHOT_EFFECT_KEYS
    }
    effects["scan_lines"] = float(int(round(effects["scan_lines"])))
    return effects


def has_shot_effects(value):
    return any(abs(amount) > 1e-6 for amount in normalize_shot_effects(value).values())


def shot_opacity(shot):
    """A clip's opacity, 1.0 when it was never set."""
    try:
        number = float((shot or {}).get("opacity"))
    except (TypeError, ValueError):
        return 1.0
    return round(max(0.0, min(1.0, number)), 3)


def shot_volume(shot):
    """A clip's audio gain, 1.0 (0 dB) when it was never set."""
    try:
        number = float((shot or {}).get("volume"))
    except (TypeError, ValueError):
        return 1.0
    return round(max(0.0, min(2.0, number)), 3)


def shot_description(shot):
    """The prose a shot is rendered from: the user's own text wins over the plan."""
    shot = shot if isinstance(shot, dict) else {}
    return str(shot.get("description") or "").strip() or str(shot.get("action") or "").strip()


def normalize_adjustment(entry):
    """One adjustment-layer span, clamped to a real range."""
    entry = entry if isinstance(entry, dict) else {}
    try:
        start = max(0.0, float(entry.get("start") or 0.0))
    except (TypeError, ValueError):
        start = 0.0
    try:
        end = float(entry.get("end"))
    except (TypeError, ValueError):
        end = start + 1.0
    try:
        strength = float(entry.get("strength"))
    except (TypeError, ValueError):
        strength = 1.0
    return {
        "id": str(entry.get("id") or "").strip(),
        "start": round(start, 3),
        "end": round(max(start + 0.1, end), 3),
        "strength": round(max(0.0, min(1.0, strength)), 3),
        "color_fx": normalize_color_fx(entry.get("color_fx")),
        "effects": normalize_shot_effects(entry.get("effects")),
    }


def adjustment_at(project, seconds):
    """(grade, strength, effects) of the adjustment layer here, or None.

    The layer sits above every video track, so its grade and effects apply
    to whatever the tracks below composited to, never to one clip of them.
    """
    moment = _timeline_number(seconds, None)
    if moment is None:
        return None
    if not isinstance(project, dict) or project.get("adjustment_layer_hidden"):
        return None
    entries = project.get("adjustments")
    best = None
    for entry in _timeline_items(entries):
        if not isinstance(entry, dict):
            continue
        span = normalize_adjustment(entry)
        if moment + 0.0005 < span["start"] or moment >= span["end"] - 0.0005:
            continue
        if span["strength"] <= 0.001 or not (
            has_color_fx(span["color_fx"]) or has_shot_effects(span["effects"])
        ):
            continue
        best = (span["color_fx"], span["strength"], span["effects"])
    return best


def split_sections(text):
    """Split a prompt box on bare pipes; one section means the text is not split."""
    raw = str(text or "")
    if "|" not in raw:
        return [raw]
    sections = [section.strip() for section in _PIPE_SPLIT.split(raw)]
    sections = [section for section in sections if section]
    return sections or [raw]


def shot_length_values(value):
    """Flatten the screenwriter's list-valued integer seconds array."""
    while isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = value[0]
    if value is None or value == [] or value == [None]:
        return None
    if not isinstance(value, (list, tuple)):
        value = [value]
    try:
        lengths = [int(item) for item in value]
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("shot_lengths must be the screenwriter's integer seconds list") from error
    if not lengths or any(seconds <= 0 for seconds in lengths):
        raise ValueError("shot_lengths must contain one positive duration in seconds per shot")
    return lengths


def shot_lines(section):
    """(number, text) for every ``[Shot N]`` line in one prompt section.

    A line stops at the next shot header or at the H3 section header that follows the shots, so
    the soundscape and score trailing the list are never part of a shot.
    """
    text = str(section or "")
    headers = list(_SHOT_HEADER.finditer(text))
    lines = []
    for position, header in enumerate(headers):
        end = headers[position + 1].start() if position + 1 < len(headers) else len(text)
        body = text[header.end():end]
        stop = _SECTION_HEADER.search(body)
        if stop is not None:
            body = body[:stop.start()]
        lines.append((int(header.group(1)), " ".join(body.split())))
    return lines


def _tagged_soundscapes(text):
    """Map shot number -> soundscape for a prompt's per-shot soundscape lines."""
    source = str(text or "")
    headers = list(_SECTION_HEADER.finditer(source))
    for index, header in enumerate(headers):
        if header.group("name").casefold() != "overall_soundscape":
            continue
        end = headers[index + 1].start() if index + 1 < len(headers) else len(source)
        found = {}
        for line in source[header.end():end].splitlines():
            match = _SOUNDSCAPE_SHOT_LINE.match(line)
            if match:
                found[int(match.group(1))] = match.group(2).strip()
        return found
    return {}


def _merge_tagged_soundscape(text, numbers):
    """Merge selected per-shot soundscape lines into one scene soundscape line."""
    source = str(text or "")
    headers = list(_SECTION_HEADER.finditer(source))
    for index, header in enumerate(headers):
        if header.group("name").casefold() != "overall_soundscape":
            continue
        end = headers[index + 1].start() if index + 1 < len(headers) else len(source)
        entries = []
        for line in source[header.end():end].splitlines():
            match = _SOUNDSCAPE_SHOT_LINE.match(line)
            if match:
                entries.append((int(match.group(1)), match.group(2).strip()))
        if not entries:
            return source
        wanted = set()
        for number in numbers or ():
            try:
                wanted.add(int(number))
            except (TypeError, ValueError):
                continue
        chosen = [body for number, body in entries if number in wanted]
        if not chosen:
            chosen = [body for _number, body in entries]
        merged = []
        had_room_tone = False
        for body in chosen:
            body = str(body or "").strip()
            body = re.sub(r"^Diegetic sounds only:\s*", "", body,
                          flags=re.IGNORECASE)
            if re.search(r",?\s*quiet\s+room\s+tone\b\.?\s*$", body,
                         flags=re.IGNORECASE):
                had_room_tone = True
                body = re.sub(r",?\s*quiet\s+room\s+tone\b\.?\s*$", "", body,
                              flags=re.IGNORECASE).strip(" .,;:")
            if body:
                merged.append(body)
        if had_room_tone:
            merged.append("quiet room tone")
        text_body = "Diegetic sounds only: " + "; ".join(merged) + "." if merged else (
            "Diegetic sounds only: quiet room tone."
        )
        section = "overall_soundscape:\n" + text_body
        suffix = source[end:]
        if suffix:
            section += "\n"
        return source[:header.start()] + section + suffix
    return source


def split_shot_camera(text):
    """Separate one shot line's camera phrase from the action it frames.

    One rule decides the camera phrase (``_clause_heads_camera``): the clause before "as", or the
    camera sentence before the action ("The camera pushes in. She closes the door."). When no clause
    is about a camera, the whole line comes back as the action, which is what a hand-written prompt
    gets. js/film_auteur_studio.js splitShotCamera applies the same rule; the two are kept in step
    by tests/test_film_auteur_studio_camera_parity.py.
    """
    value = " ".join(str(text or "").split())
    if not value:
        return "", ""
    heading, line = split_scene_heading(value)
    if heading:
        line = line.lstrip(" ,;:.\u2013\u2014").strip()
    else:
        line = value
    camera = action = ""
    clause = _AS_CLAUSE.match(line)
    if clause is not None and _clause_heads_camera(clause.group("camera")):
        camera, action = clause.group("camera"), clause.group("action")
    else:
        sentence = _SENTENCE.match(line)
        if sentence is not None and _clause_heads_camera(sentence.group("camera")):
            camera, action = sentence.group("camera"), sentence.group("action")
    # Only the punctuation joining the camera phrase to the action comes off; the action's own full
    # stop stays.
    camera = " ".join(camera.split())
    action = " ".join(action.split()).lstrip(" ,;:.\u2013\u2014").strip()
    if not camera or not action:
        camera, action = "", line
    if heading:
        # The heading stays on the action: it is the row's setup line, not a camera phrase.
        action = f"{heading}. {action}" if action else f"{heading}."
    return camera, action

#: The hour a scene heading ends with. CONTINUOUS and a bare LATER are
#: scene-order words, not a locked hour, so they are not read as one here.
_SCENE_HOUR_SUFFIX = re.compile(
    r"[-\u2013\u2014]\s*(DAY|NIGHT|DAWN|DUSK|MORNING|AFTERNOON|EVENING|"
    r"MIDNIGHT|MAGIC HOUR)\s*$",
    re.IGNORECASE,
)
_TIME_WORD = r"(?:MORNING|AFTERNOON|EVENING|NIGHT|DAY|DAWN|DUSK)"
_TIME_JUMP_PHRASE = (
    r"(?:(?:THE\s+)?(?:NEXT|FOLLOWING)\s+%s"
    r"|(?:A\s+)?(?:MOMENTS?\s+)?LATER(?:\s+THAT\s+(?:SAME\s+)?%s)?)"
    % (_TIME_WORD, _TIME_WORD)
)
#: A deliberate clock jump is part of the time, never the place.
_SCENE_TIME_JUMP_SUFFIX = re.compile(
    r"[-\u2013\u2014]\s*(?P<jump>%s)\s*$" % _TIME_JUMP_PHRASE,
    re.IGNORECASE,
)
#: The time (or jump) a heading ends with. A place is the heading without it.
_SCENE_TIME_SUFFIX = re.compile(
    r"\s*[-\u2013\u2014]\s*(?:%s|CONTINUOUS|LATER|MORNING|AFTERNOON|EVENING|"
    r"NIGHT|DAY|DAWN|DUSK|MIDNIGHT|MAGIC HOUR)\s*$"
    % _TIME_JUMP_PHRASE,
    re.IGNORECASE,
)


def _scene_heading(shot):
    """The scene heading a shot opens with, from its own field or its line."""
    if not isinstance(shot, dict):
        return ""
    for field in ("heading", "action", "description", "prompt"):
        heading, _rest = split_scene_heading(str(shot.get(field) or ""))
        if heading:
            return heading
    return ""


def _scene_hour(shot):
    """The hour a shot's heading names, or "" for no named hour."""
    heading = _scene_heading(shot)
    found = _SCENE_HOUR_SUFFIX.search(heading)
    if found is not None:
        return found.group(1).upper()
    jumped = _SCENE_TIME_JUMP_SUFFIX.search(heading)
    if jumped is not None:
        words = jumped.group("jump").upper().split()
        for word in ("MORNING", "AFTERNOON", "EVENING", "NIGHT", "DAY",
                     "DAWN", "DUSK"):
            if word in words:
                return word
    return ""


def _scene_time_jump(shot):
    """True when the shot's heading deliberately moves the clock."""
    return _SCENE_TIME_JUMP_SUFFIX.search(_scene_heading(shot)) is not None


def _scene_place(shot):
    """A shot's set, with its time or jump suffix removed and case folded."""
    place = _scene_heading(shot)
    while place:
        stripped = _SCENE_TIME_SUFFIX.sub("", place).strip()
        if stripped == place:
            break
        place = stripped
    return " ".join(place.upper().split())


def scene_groups(shots):
    """Consecutive shots grouped into the scenes they play in.

    A screenwriter's scene is one place at one time, so a new group starts
    when a shot opens another prompt section, names another place, or jumps
    the clock. A shot with no heading stays in the run it sits in: its place
    is unknown rather than elsewhere, and splitting there would make one
    scene into two render units for no reason.

    The grouping is only for the scene-level render unit. Every shot keeps
    its own line, camera and duration; the scene pass turns their boundaries
    into cuts inside one H3 run.
    """
    groups = []
    current = []
    place = ""
    section = None
    for shot in shots or ():
        if not isinstance(shot, dict):
            continue
        own_section = shot.get("section")
        own_place = _scene_place(shot)
        starts = False
        if current:
            if own_section != section:
                starts = True
            elif own_place and place and own_place != place:
                starts = True
            elif _scene_time_jump(shot):
                starts = True
        if starts:
            groups.append(current)
            current = []
        current.append(shot)
        section = own_section
        if own_place:
            place = own_place
    if current:
        groups.append(current)
    return groups


def collapse_scene_plan(shots, story_beats=""):
    """One planned scene row per scene, before anything is rendered.

    Scene mode renders a scene as one shot, so the plan is one row per scene
    too: the row spans the scene, carries every member in ``scene_shots`` and
    their cut offsets in ``scene_cuts``, and is labelled Scene N. The first
    member supplies the row's id, index, section and opening text, so the clip
    still sits on the row the writer's first line named. A one-shot scene is
    already one row and stays one. Rows that are not dicts are dropped, as the
    timeline cannot draw them.
    """
    rows = [shot for shot in _timeline_items(shots) if isinstance(shot, dict)]
    collapsed = []
    number = 0
    for group in scene_groups(rows):
        number += 1
        row = dict(group[0])
        row["scene_index"] = number
        row["label"] = "Scene %d" % number
        if len(group) > 1:
            durations = [
                round(max(0.5, _timeline_number(member.get("duration"), 5.0)), 3)
                for member in group
            ]
            row["duration"] = round(sum(durations), 3)
            # The section's text already lives on the scene row; copying it
            # into every member would repeat a section once per shot.
            members = []
            for member in group:
                copy = dict(member)
                copy.pop("prompt", None)
                members.append(copy)
            for member, seconds in zip(members, durations):
                member["duration"] = seconds
            row["scene_shots"] = members
            # The writer writes one complete prompt per scene now: its shot
            # lines and beats are merged here, once, instead of being carried
            # as per-shot lines for the render to assemble again. A plan row
            # with no text of its own stays without a prompt.
            merged_prompt = scene_prompt(row.get("prompt") or "", members)
            if merged_prompt and str(row.get("prompt") or "").strip():
                row["prompt"] = merged_prompt
                row["scene_prompt"] = True
            cuts = []
            cut = 0.0
            for seconds in durations[:-1]:
                cut = round(cut + seconds, 3)
                cuts.append(cut)
            row["scene_cuts"] = cuts
            row["lengthsExplicit"] = all(
                bool(member.get("lengthsExplicit")) for member in group
            )
            if str(story_beats or "").strip():
                # The writer's per-shot beats become the scene block once,
                # here, so the render does not have to rebase them again.
                row["scene_beats"] = beats_for_scene(
                    story_beats,
                    [member.get("index") for member in group],
                    durations,
                )
        collapsed.append(row)
    return collapsed


# ------------------------------------------------ explicit camera positions across a cut
# The angle pass tracks the angle and the distance, not where the camera
# physically stands. A phrase such as "from the doorway" is therefore left
# alone when the second shot changes only its angle, and two shots can still
# cut from the same spot. This pass reads the explicit set position and moves
# only the second shot's position when its neighbour stood there already.
_CAMERA_ANGLE_PATTERNS = getattr(
    _film_auteur_camera, "CAMERA_ANGLE_PATTERNS", (),
)
_CAMERA_POSITION_RE = re.compile(
    r"\b(?P<prep>"
    r"in\s+front\s+of|next\s+to|across\s+from|"
    r"from\s+behind|from\s+inside|from\s+outside|"
    r"beside|behind|near|along|outside|inside|through|"
    r"over|under|against|across|by|in|on|at|from"
    r")\s+(?P<object>[A-Za-z0-9'’\-]+(?:\s+[A-Za-z0-9'’\-]+){0,7})",
    re.IGNORECASE,
)
# A phrase after these words is camera language, not a place in the set.
_CAMERA_POSITION_NONPLACE = re.compile(
    r"\b(?:angle|shot|camera|frame|framing|view|level|height)\b",
    re.IGNORECASE,
)
# A side phrase names the side of the action line the camera already stands on.
# Moving along that same side keeps screen direction; swapping its side word
# would mirror it.
_CAMERA_POSITION_SIDE = re.compile(
    r"\b(?:opposite|far|other|near)\s+side\b",
    re.IGNORECASE,
)


def _camera_position(camera):
    """The explicit set position named by a camera phrase, or ``None``."""
    text = " ".join(str(camera or "").split())
    for match in _CAMERA_POSITION_RE.finditer(text):
        prep = " ".join(match.group("prep").split()).casefold()
        object_text = match.group("object").strip()
        if not object_text:
            continue
        phrase = match.group(0)
        if any(
            re.search(pattern, phrase, re.IGNORECASE)
            for _name, pattern in _CAMERA_ANGLE_PATTERNS
        ):
            continue
        if _CAMERA_POSITION_NONPLACE.search(object_text):
            continue
        key = " ".join(
            ("%s %s" % (prep, object_text)).casefold().replace("’", "'").split()
        )
        return {
            "prep": prep,
            "object": object_text,
            "text": phrase,
            "key": key,
            "start": match.start(),
            "end": match.end(),
        }
    return None


def _alternate_camera_position(position):
    """A different position that keeps the same side of the action line.

    A cut must move the camera, but crossing behind/in front, changing
    shoulders or naming the opposite side mirrors screen direction. The
    alternate therefore keeps the writer's anchor and only moves along its
    axis: a side phrase moves farther along that side, and every other phrase
    steps farther back from the same anchor.
    """
    object_text = position["object"]
    if position["prep"] == "from" and _CAMERA_POSITION_SIDE.search(object_text):
        return "from farther along %s" % object_text
    return "from farther back %s" % position["text"]


def _replace_camera_position(camera, position, replacement):
    """Replace only the position phrase, keeping the rest of the camera."""
    if position["text"][:1].isupper():
        replacement = replacement[:1].upper() + replacement[1:]
    text = (
        camera[:position["start"]] + replacement + camera[position["end"]:]
    )
    return " ".join(text.split())


#: Set-relative positions for a shot whose line names no explicit one. They
#: never claim a feature the prompt did not establish, and every phrase starts
#: with a preposition _camera_position reads. None says "opposite side": the
#: camera-angle table reads that wording as a reverse angle, not a position.
_GENERIC_CAMERA_POSITIONS = (
    "from the other side of the action",
    "from the far side of the set",
    "from the near side of the set",
    "from beyond the action",
    "from the other end of the set",
    "from a corner of the set",
    "from the far side of the action",
    "from the near side of the action",
    "from the other end of the action",
    "from the near end of the set",
)
_CAMERA_POSITION_PLACEHOLDERS = frozenset({
    "n/a", "na", "none", "null", "unknown", "-", "empty",
})


def _clean_camera_position(value):
    """One position phrase with its surrounding punctuation removed."""
    return " ".join(str(value or "").split()).strip(" .,;:")


def _append_camera_position(camera, position):
    """Append one set position to a camera phrase, unless it is already there."""
    camera = " ".join(str(camera or "").split()).strip(" .,;:")
    position = _clean_camera_position(position)
    if not camera or not position:
        return camera
    if position.casefold() in camera.casefold():
        return camera
    return "%s, %s" % (camera.rstrip(" .,;:"), position.lstrip(" ,;"))


def _next_generic_camera_position(used):
    """The next set-relative fallback not used in this place run."""
    for phrase in _GENERIC_CAMERA_POSITIONS:
        position = _camera_position(phrase)
        if position is not None and position["key"] not in used:
            return phrase, position["key"]
    # A very long run can outlast the wording. Repeat the first phrase rather
    # than invent a feature; every shot still states a physical vantage.
    phrase = _GENERIC_CAMERA_POSITIONS[0]
    position = _camera_position(phrase)
    return phrase, position["key"] if position is not None else ""


def _settle_shot_camera_position(shot, used):
    """Give one non-empty planned camera a named or set-relative position.

    An explicit position in the camera phrase (a legacy shot line) or in the
    shot's own ``camera_position`` field wins. A camera with neither gets the
    next generic set-relative phrase for its place run. The field is kept in
    step with the camera text so the Shot List and the render prompt cannot
    describe two different vantages.
    """
    camera = " ".join(str(shot.get("camera") or "").split()).strip(" .,;:")
    shot["camera"] = camera
    if not camera:
        shot["camera_position"] = ""
        return
    position = _camera_position(camera)
    field = _clean_camera_position(shot.get("camera_position"))
    if position is None and field and field.casefold() not in _CAMERA_POSITION_PLACEHOLDERS:
        if _camera_position(field) is not None:
            camera = _append_camera_position(camera, field)
            shot["camera"] = camera
            position = _camera_position(camera)
    if position is not None:
        shot["camera_position"] = position["text"]
        used.add(position["key"])
        return
    fallback, key = _next_generic_camera_position(used)
    shot["camera"] = _append_camera_position(camera, fallback)
    shot["camera_position"] = fallback
    if key:
        used.add(key)


# ---------------------------------------------------- camera angles across a cut
# The angle language lives in film_auteur_camera, the one table the plan, the
# writer and the editor all read, so a phrase can never mean one angle in the
# plan and another in the shot list. This pass is the Studio's own rule: two
# neighbouring shots in one scene that share an angle share a camera position,
# and the second frame lands where the first one stood, so the cut reads as a
# jump cut however far the framing was pushed in or pulled back. The repeat
# moves to another angle on the same side of the action line, so the camera
# stands somewhere else and screen direction never mirrors.
def vary_shot_camera_angles(shots):
    """Keep neighbouring shots in one lighting run from sharing a camera angle.

    A cut that keeps the camera's angle keeps the camera's position: the second
    frame lands where the first one stood, so the cut reads as a jump cut,
    however far the framing was pushed in or pulled back. The run is the place
    and the locked time of day, not the prompt section: a scene split across
    ``|`` sections whose first shots stay in the same place at the same locked
    hour is one continuous run, so its sections do not each open on the same
    wide setup. A new place, a named hour that differs, and a deliberate clock
    jump each start a new run. Within a section the rule is unchanged.

    A shot that repeats a camera position the run has already used moves to
    an angle the run has not, keeping the distance the writer gave it. Once
    every angle is used, the next rung on the size ladder gives the run a
    framing it has not used, so a long run of one written camera keeps
    finding a new shot instead of cycling back to the first one, and screen
    direction never mirrors. Two neighbouring shots that name the same
    explicit set position, such as ``from the doorway``, cannot keep it even
    when their angles differ: the second position moves farther back along
    the same anchor, never across the action line, so screen direction stays
    put. The rewrite happens in place, before the timeline, the
    storyboards and the shot prompts read the shot, so all three describe the
    same camera. A shot whose camera names no explicit position receives a
    generic set-relative one, rotated within the same place run. Returns the
    same shot list.
    """
    run_started = False
    previous_section = object()
    place = ""
    locked = ""
    used_at = {}
    used_angles = set()
    used_positions = set()
    direction = 1
    for position, shot in enumerate(shots or []):
        if not isinstance(shot, dict):
            continue
        section = shot.get("section")
        boundary = run_started and section != previous_section
        shot_place = _scene_place(shot)
        own_hour = _scene_hour(shot)
        jumped = _scene_time_jump(shot)
        # The hour this shot plays at if it continues the current place run.
        # A named hour at the head of a new section is the writer's new scene,
        # so it is not inherited from the previous section's lock.
        if shot_place:
            if jumped or (boundary and own_hour):
                shot_locked = own_hour
            elif shot_place == place:
                shot_locked = locked or own_hour
            else:
                shot_locked = own_hour
        else:
            shot_locked = own_hour if jumped else (locked or own_hour)
        new_run = not run_started
        if boundary and not new_run:
            if (not shot_place or not place or shot_place != place
                    or jumped or shot_locked != locked):
                new_run = True
        # A heading change starts a new place run even when both scenes stay
        # in one prompt section. The angle pass keeps its own section rule;
        # only the generic position rotation restarts here.
        place_changed = bool(shot_place) and run_started and shot_place != place
        if new_run:
            used_at = {}
            used_angles = set()
            used_positions = set()
            direction = 1
            # An unknown place starts a blank run: it cannot claim the set
            # around it, so the next known place still starts its own run.
            place = shot_place
            locked = own_hour
            run_started = True
        elif shot_place:
            if shot_place != place or jumped:
                place, locked = shot_place, own_hour
            elif not locked:
                locked = own_hour
        elif jumped:
            locked = own_hour
        if place_changed and not new_run:
            used_positions = set()
        previous_section = section
        camera = " ".join(str(shot.get("camera") or "").split())
        if not camera:
            # A shot that writes no camera has no framing to repeat.
            shot["camera_position"] = ""
            continue
        size, size_match = _camera_size(camera)
        angle, angle_match = _camera_angle(camera)
        if angle in used_angles:
            # The run has stood here already. A cut that only changes the
            # size still keeps the camera's position, so an unused angle
            # moves the shot even at a new distance. Only once every angle
            # is used does a free framing at a used position keep the
            # writer's camera, and a used framing step the distance.
            order = [angle] + list(
                _CAMERA_ANGLE_ALTERNATES.get(angle) or ("eye-level",)
            )
            unused = [
                choice for choice in order if choice not in used_angles
            ]
            if unused:
                best = unused[0]
                shot["camera"] = _reframe_shot_camera(
                    camera, size_match, angle_match, None, best,
                )
                angle = best
            elif (size, angle) in used_at:
                stepped, next_direction = _camera_step(size, direction)
                best = angle
                for _ in range(len(_CAMERA_SIZES)):
                    free = [
                        choice for choice in order
                        if (stepped, choice) not in used_at
                    ]
                    if free:
                        best = free[0]
                        break
                    stepped, next_direction = _camera_step(
                        stepped, next_direction,
                    )
                shot["camera"] = _reframe_shot_camera(
                    camera, size_match, angle_match, stepped, best,
                )
                size, angle = stepped, best
                direction = next_direction
        used_angles.add(angle)
        used_at[(size, angle)] = position
        _settle_shot_camera_position(shot, used_positions)
    # A cut always changes the camera angle, even where one place run ends
    # and the next begins: the passes above protect a run's own angles, so
    # only the boundary cut can leave two neighbours on one camera position.
    # A step in distance alone is not a new position, so the check is on the
    # angle rather than on the full (size, angle) framing.
    previous_angle = None
    for shot in shots or []:
        if not isinstance(shot, dict):
            previous_angle = None
            continue
        camera = " ".join(str(shot.get("camera") or "").split())
        if not camera:
            previous_angle = None
            continue
        _size, size_match = _camera_size(camera)
        angle, angle_match = _camera_angle(camera)
        if previous_angle is not None and angle == previous_angle:
            order = [angle] + list(
                _CAMERA_ANGLE_ALTERNATES.get(angle) or ("eye-level",)
            )
            best = next((choice for choice in order if choice != angle), angle)
            shot["camera"] = _reframe_shot_camera(
                camera, size_match, angle_match, None, best,
            )
            angle = best
        previous_angle = angle
    # The angle passes can leave the same explicit set position in place when
    # the writer named one and the next shot changed only its angle. Compare
    # the neighbouring camera phrases and move only the second position, so a
    # hard cut cannot read as a camera that stayed by the same door.
    previous_position = None
    for shot in shots or []:
        if not isinstance(shot, dict):
            previous_position = None
            continue
        camera = " ".join(str(shot.get("camera") or "").split())
        if not camera:
            previous_position = None
            continue
        position = _camera_position(camera)
        if (
            previous_position is not None
            and position is not None
            and position["key"] == previous_position
        ):
            shot["camera"] = _replace_camera_position(
                camera, position, _alternate_camera_position(position),
            )
            position = _camera_position(shot["camera"])
        previous_position = position["key"] if position is not None else None
    # A reframe above may have changed a repeated position. Keep the separate
    # field describing exactly what the camera now says.
    for shot in shots or []:
        if not isinstance(shot, dict):
            continue
        camera = " ".join(str(shot.get("camera") or "").split()).strip(" .,;:")
        if not camera:
            shot["camera_position"] = ""
            continue
        position = _camera_position(camera)
        if position is not None:
            shot["camera_position"] = position["text"]
    return shots


#: The shot line states both arrangements in one sentence, so a plan read back
#: from the prompt recovers them as fields the Shot List can edit.
_SPATIAL_LINE = re.compile(
    r"Spatial continuity:\s*at the first frame\s+(?P<start>.+?)"
    r"(?:;\s*by the last frame\s+(?P<end>.+?))?\.?\s*$",
    re.IGNORECASE,
)


def split_spatial_states(action):
    """(start_state, end_state, action) for a shot line that carries both."""
    text = str(action or "")
    match = _SPATIAL_LINE.search(text)
    if match is None:
        return "", "", text
    keep = text[:match.start()].strip()
    return (
        " ".join((match.group("start") or "").split()).strip(" .;,"),
        " ".join((match.group("end") or "").split()).strip(" .;,"),
        keep,
    )


#: A second place inside one shot line: a new heading after a full stop or a
#: cut cue's colon. The match is the space between them, so the heading itself
#: stays at the start of its part. A heading at the very start is the shot's
#: own and does not split.
_INLINE_SCENE_SLUG = re.compile(
    r"(?<=[.:])\s+(?=(?:INT\.|EXT\.|INT\.\/EXT\.|EXT\.\/INT\.|EXT\/INT\.|"
    r"I\/E\.|EST\.))",
    re.IGNORECASE,
)
#: A cut cue belongs to neither shot: it is the join, and the two headings
#: either side of it say where each shot plays.
_CUT_CUE_TAIL = re.compile(
    r"\s*(?:CUT TO|SMASH CUT TO|MATCH CUT TO|DISSOLVE TO|FADE TO)\s*:?\s*$",
    re.IGNORECASE,
)


def split_shot_places(line):
    """A shot line split where it names another place.

    One shot plays in one set: its blocking, its camera path and its location
    plate all belong to that place. A line that reads "EXT. FOREST - DAY. She
    runs. CUT TO: INT. HOUSE - DAY. She stops." used to render one shot in the
    first set for its whole length, because the later heading never reached
    the planner. Each part keeps the heading that owns it, so each becomes its
    own shot with its own set and blocking.
    """
    text = " ".join(str(line or "").split())
    if not text:
        return [""]
    parts = []
    start = 0
    for match in _INLINE_SCENE_SLUG.finditer(text):
        if match.start() <= 0:
            continue
        parts.append(
            _CUT_CUE_TAIL.sub("", text[start:match.start()]).strip(" ,;"),
        )
        start = match.start()
    parts.append(text[start:].strip(" ,;"))
    kept = [part for part in parts if part]
    return kept or [text]


def plan_shots(prompt, shot_lengths=None, length_seconds=5.0, story_beats=None,
               total_seconds=None, warnings=None):
    """Placeholders for every shot the prompt describes.

    The rules mirror the H3FilmEngine planner for the common cases: a prompt split
    with ``|`` is one independent section per prompt, ``[Shot N]`` headers split a
    section into shots, and a connected shot_lengths array supplies the durations.
    A connected story-beats sheet can also supply the shot count when the prompt
    has no headers. ``total_seconds`` is the screenwriter's story_length: when it
    is connected without shot_lengths, the total runtime is split evenly across
    the planned shots. Story-beat parsing stays in the sampler; placeholders only
    need shot count and length, so a missing or partial beat sheet still produces
    a usable timeline.

    ``warnings`` is an optional list. A section that asks for more shots than
    it has ``[Shot N]`` lines is planned with only the rows that have their
    own line, and the mismatch is appended there instead of every extra row
    rendering the whole section again.
    """
    sections = split_sections(prompt)
    lengths = shot_length_values(shot_lengths)
    # The length widget is a number, but a saved workflow or a headless call
    # can carry an empty or unreadable value; the plan still needs a length.
    default_seconds = max(0.5, _timeline_number(length_seconds or 5.0, 5.0))
    beats_text = str(story_beats or "")
    beat_headers = sorted({int(number) for number in _SHOT_HEADER.findall(beats_text)})
    beat_count = max(beat_headers) if beat_headers else 0
    total = None
    if total_seconds not in (None, ""):
        try:
            total = float(total_seconds)
        except (TypeError, ValueError):
            total = None
        if total is not None and total <= 0:
            total = None
    planned_sections = []
    total_count = 0
    for section_number, section in enumerate(sections, 1):
        headers = sorted({int(number) for number in _SHOT_HEADER.findall(section)})
        # The headers are the shots, whatever numbers they carry: a section
        # split out of a longer film keeps the film's numbering, and reading
        # the gaps as shots would plan empty rows that render the whole
        # section once more, camera line and all.
        texts = dict(shot_lines(section))
        line_count = len(texts)
        count = len(headers)
        reasons = []
        if not headers:
            count = 1
            if len(sections) == 1:
                if beat_count > count:
                    count = beat_count
                    reasons.append("story beats")
                if lengths and len(lengths) > count:
                    count = len(lengths)
                    reasons.append("shot lengths")
        if count > 1 and count > line_count:
            # A row with no line of its own would render the whole section
            # again. Keep only the rows that have their own line and report
            # the mismatch; never plan a duplicate of the section.
            requested = count
            count = max(1, line_count)
            if warnings is not None:
                source = " and ".join(reasons) or "the shot list"
                if line_count:
                    lines = "%d [Shot N] line%s" % (
                        line_count, "" if line_count == 1 else "s",
                    )
                else:
                    lines = "no [Shot N] lines"
                warnings.append(
                    "section %d asks for %d shots from %s but has %s; "
                    "planning %d so no row repeats the whole section"
                    % (section_number, requested, source, lines, count)
                )
        planned_sections.append((section, count))
        total_count += count
    per_shot_total = (total / total_count) if total is not None and total_count else None
    shots = []
    index = 0
    length_index = 0
    for section_index, (section, count) in enumerate(planned_sections):
        soundscapes = _tagged_soundscapes(section)
        if lengths:
            # The array describes the whole film in shot order, including a
            # prompt split into pipe sections. Consume it across the sections
            # instead of giving every section the first length again. Missing
            # entries take the per-shot default rather than collapsing every
            # clip to one length.
            durations = [
                float(seconds)
                for seconds in lengths[length_index:length_index + count]
            ]
            durations += [default_seconds] * (count - len(durations))
            length_index += count
        elif per_shot_total is not None:
            durations = [per_shot_total] * count
        else:
            durations = [default_seconds] * count
        texts = dict(shot_lines(section))
        numbers = sorted(texts)
        for local in range(count):
            number = numbers[local] if local < len(numbers) else local + 1
            line = texts.get(number, "")
            # A line that moves to another place is that many shots: one pass
            # plays one set, so the second heading starts a new shot instead of
            # being folded into the first shot's action text.
            places = split_shot_places(line)
            seconds = max(0.5, durations[local])
            share = round(seconds / len(places), 3)
            for part_index, part in enumerate(places):
                index += 1
                camera, action = split_shot_camera(part)
                if part and not camera:
                    # A line that names no camera still renders with one: the
                    # plan's neutral fallback, so a cut between two camera-less
                    # lines is not a cut between two identical framings. The
                    # variation pass moves the second shot off it.
                    camera = _FALLBACK_CAMERA
                # The heading names the place the shot plays in. It is kept on
                # the shot itself so shot-to-shot decisions never have to read
                # it back out of prose: continuity compares two shots' places,
                # not their wording.
                heading, _rest = split_scene_heading(part)
                heading = " ".join(heading.split())
                start_state, end_state, action = split_spatial_states(action)
                # A split line keeps the whole slot's length: every part but
                # the last takes an equal share, and the last takes the rest.
                part_seconds = (
                    share if part_index < len(places) - 1
                    else round(seconds - share * (len(places) - 1), 3)
                )
                shot = {
                    "id": "shot_%03d" % index,
                    "index": index,
                    "section": section_index + 1,
                    "label": "Shot %d" % index,
                    "prompt": section.strip(),
                    "camera": camera,
                    "camera_position": "",
                    "action": action,
                    "start_state": start_state,
                    "end_state": end_state,
                    "duration": round(max(0.5, part_seconds), 3),
                    "status": "placeholder",
                }
                if number in soundscapes:
                    shot["soundscape"] = soundscapes[number]
                if heading:
                    shot["heading"] = heading
                shots.append(shot)
    return shots


def beats_for_shot(story_beats, shot_index, shot_count):
    """Return one screenwriter story-beat line as a single-shot beat script.

    The screenwriter emits one ``[Shot N] [00:00.000] ...`` line per shot. A shot
    pass is sampled on its own, so its beats have to use shot-local timestamps and
    a single-shot header. Rewriting the header to ``[Shot 1]`` lets H3FilmEngine
    parse this shot's local beat sheet without colliding with the other shots.
    """
    text = str(story_beats or "").strip()
    if not text:
        return ""
    try:
        index = int(shot_index)
        count = int(shot_count)
    except (TypeError, ValueError, OverflowError):
        return ""
    if index < 1 or count < 1:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # A sheet edited in the Shot List keeps one numbered block per shot. Read the
    # shot's own header first, so removing one shot's beats never shifts every
    # later shot onto its neighbour's line; a sheet without headers still falls
    # back to the writer's one-line-per-shot order.
    numbered = {}
    current = None
    for line in lines:
        header = re.match(r"^\[\s*shot\s+(\d+)\s*\]", line, flags=re.IGNORECASE)
        if header:
            number = int(header.group(1))
            if number in numbered:
                # A repeated header is a duplicate block: the first one wins,
                # so a copy pasted into the sheet never speaks its beats twice.
                current = None
                continue
            current = number
            numbered[current] = [line]
        elif current is not None:
            # A block runs from its own header to the next one: the timed
            # beat lines under it belong to this shot.
            numbered[current].append(line)
    block = numbered.get(index)
    if block:
        line = " ".join(block)
    elif count == 1:
        line = " ".join(lines)
    elif len(lines) == count:
        line = lines[index - 1]
    else:
        return ""
    body = re.sub(r"^\s*\[\s*shot\s+\d+\s*\]\s*", "", line, flags=re.IGNORECASE).strip()
    return "[Shot 1] " + body if body else ""


_BEAT_RANGE = re.compile(
    r"\[\s*(?P<start>\d{1,3}:\d{2}(?::\d{2})?(?:[.,]\d+)?)"
    r"(?:\s*[-\u2013]\s*(?P<end>\d{1,3}:\d{2}(?::\d{2})?(?:[.,]\d+)?))?\s*\]"
)


def _beat_seconds(value):
    total = 0.0
    for part in str(value).replace(",", ".").split(":"):
        total = total * 60.0 + float(part)
    return total


def _beat_stamp(seconds):
    seconds = max(0.0, float(seconds))
    minutes = int(seconds // 60)
    return "%02d:%06.3f" % (minutes, seconds - minutes * 60)


def trim_beats_to_duration(story_beats, seconds):
    """Keep only the story beats that fall inside a shot's own duration.

    A saved clip can be shorter than the beat sheet it was planned from (a
    trimmed clip, or a length the writer never saw). The sampler rejects a beat
    that starts at or beyond its shot's length, so the beats that fit are kept,
    the one straddling the end is clipped, and later beats are dropped.
    """
    text = str(story_beats or "").strip()
    if not text:
        return ""
    try:
        limit = float(seconds)
    except (TypeError, ValueError):
        return text
    if not (limit > 0):
        return text
    markers = list(_BEAT_RANGE.finditer(text))
    if not markers:
        return text
    prefix = text[:markers[0].start()]
    lines = []
    for position, marker in enumerate(markers):
        stop = markers[position + 1].start() if position + 1 < len(markers) else len(text)
        body = text[marker.end():stop].strip(" \t\r\n.;")
        start = _beat_seconds(marker.group("start"))
        if start >= limit:
            continue
        end = _beat_seconds(marker.group("end")) if marker.group("end") else None
        if end is not None:
            end = min(end, limit)
            if end <= start:
                end = None
        stamp = ("[%s-%s]" % (_beat_stamp(start), _beat_stamp(end))
                 if end is not None else "[%s]" % _beat_stamp(start))
        lines.append(("%s %s" % (stamp, body)) if body else stamp)
    if not lines:
        return ""
    return prefix + "\n".join(lines)


def beats_for_scene(story_beats, shot_numbers, shot_durations):
    """One beat block spanning a scene, rebased onto the scene's own clock.

    A scene pass is one H3 run, so the scene's shots stop being separate beat
    scripts: every shot's beats move onto the scene's own clock in shot order.
    The cut is structural -- the window plan opens a fresh window on every
    shot boundary -- so the block carries no cut cue. A cue on the first beat
    would tell H3 to cut again at that window's first frame.

    The per-shot blocks are read with the same rules as ``beats_for_shot``: a
    numbered header owns everything up to the next header, and a sheet with no
    headers falls back to the writer's one-line-per-shot order.
    """
    text = str(story_beats or "").strip()
    if not text:
        return ""
    numbers = list(shot_numbers or ())
    durations = list(shot_durations or ())
    if not numbers or len(numbers) != len(durations):
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    numbered = {}
    current = None
    for line in lines:
        header = re.match(r"^\[\s*shot\s+(\d+)\s*\]", line, flags=re.IGNORECASE)
        if header:
            number = int(header.group(1))
            if number in numbered:
                current = None
                continue
            current = number
            numbered[number] = [line]
        elif current is not None:
            numbered[current].append(line)
    entries = []
    offset = 0.0
    try:
        numeric = [int(number) for number in numbers]
    except (TypeError, ValueError):
        return ""
    blocks = [numbered.get(number) for number in numeric]
    if (any(block is None for block in blocks)
            or len(set(numeric)) != len(numeric)):
        # A writer sheet can number each scene from 1 again, or a saved scene
        # can expose the same index on every member. Reusing one block would
        # repeat its first beats through the whole scene, so walk the sheet's
        # own blocks in order when it has exactly one block per shot.
        ordered = [numbered[number] for number in sorted(numbered)]
        if len(ordered) != len(numeric):
            return ""
        blocks = ordered
    for position, block in enumerate(blocks):
        try:
            duration = max(0.0, float(durations[position]))
        except (TypeError, ValueError, IndexError):
            return ""
        body = re.sub(
            r"^\s*\[\s*shot\s+\d+\s*\]\s*", "", " ".join(block),
            count=1, flags=re.IGNORECASE,
        ).strip()
        if duration > 0:
            body = trim_beats_to_duration(body, duration)
        markers = list(_BEAT_RANGE.finditer(body))
        if not markers:
            return ""
        for index, marker in enumerate(markers):
            stop = (markers[index + 1].start()
                    if index + 1 < len(markers) else len(body))
            beat = body[marker.end():stop].strip(" \t\r\n.;")
            if not beat:
                continue
            start = offset + _beat_seconds(marker.group("start"))
            end = (_beat_seconds(marker.group("end"))
                   if marker.group("end") else None)
            stamp = _beat_stamp(start)
            if end is not None:
                stamp = "%s-%s" % (stamp, _beat_stamp(offset + end))
            entries.append("[%s] %s" % (stamp, beat))
        offset += duration
    return "[Shot 1] " + " ".join(entries) if entries else ""


def scene_prompt(prompt, scene_shots, missing=None, single=False):
    """One scene description merged from a section prompt's shot lines.

    Scene mode renders a scene as one shot, so the pass is fed one complete
    scene prompt: every member's action joins the section's integrated
    description in scene order, the shared sections stay stated once, and the
    scene heading appears once instead of on every shot line. The combined
    beat block (``beats_for_scene``) still carries every beat and the cut
    timestamps.

    A member with no line in the section is collected in ``missing`` and the
    lines that do exist are still merged; with nothing to merge the prompt is
    returned unchanged. A single-shot scene already is one scene prompt.
    """
    text = str(prompt or "")
    numbers = []
    for shot in scene_shots or ():
        try:
            numbers.append(int(shot.get("index")))
        except (TypeError, ValueError):
            return text
    numbers = list(dict.fromkeys(numbers))
    if len(numbers) <= 1 and not single:
        return text
    integrated = next(
        (match for match in _SECTION_HEADER.finditer(text)
         if match.group("name").casefold() == "integrated_multimodal_description"),
        None,
    )
    if integrated is None:
        return text
    section_end = next(
        (match.start() for match in _SECTION_HEADER.finditer(text)
         if match.start() > integrated.start()),
        len(text),
    )
    headers = list(_SHOT_HEADER.finditer(text, integrated.end(), section_end))
    if not headers:
        return text
    # The section's own head, before the first shot line, is the scene's shared
    # description: the writer puts the film's style preset there. It belongs to
    # the merged scene prompt, not only to the shot lines that follow it.
    head = " ".join(text[integrated.end():headers[0].start()].split())
    blocks = {}
    for index, header in enumerate(headers):
        stop = (headers[index + 1].start()
                if index + 1 < len(headers) else section_end)
        blocks.setdefault(int(header.group(1)), text[header.start():stop].strip())
    heading = ""
    for shot in scene_shots or ():
        heading = _scene_heading(shot)
        if heading:
            break
    actions = []
    for number in numbers:
        block = blocks.get(number)
        if not block:
            if missing is not None:
                missing.append(number)
            continue
        body = _SHOT_HEADER.sub("", block, count=1).strip()
        line_heading, rest = split_scene_heading(body)
        if line_heading and (not heading or line_heading.casefold() == heading.casefold()):
            if not heading:
                heading = line_heading
            # The shot-list formatter ends the heading with a period
            # ("INT. HALL - NIGHT. wide shot as ..."); that one period is the
            # separator, not part of the action.
            body = rest.strip()
            if body.startswith("."):
                body = body[1:].lstrip()
        member = next(
            (shot for shot in scene_shots or ()
             if int(shot.get("index") or 0) == number),
            {},
        )
        camera = str(member.get("camera") or "").strip()
        if camera:
            # The plan settles every shot's camera so neighbouring shots do
            # not land on one framing. The scene prompt uses the settled
            # camera, not the writer's pre-plan phrase in the line.
            match = _AS_CLAUSE.match(body)
            if match is not None:
                body = "%s as %s" % (camera, match.group("action"))
        if body:
            actions.append(body)
    if not actions:
        return text
    merged = " ".join(
        part for part in (head, heading, " ".join(actions)) if part
    ).strip()
    tail = text[section_end:].lstrip()
    scene_text = (text[:integrated.end()].rstrip() + "\n" + merged
                  + (("\n" + tail) if tail else "")).strip()
    return _merge_tagged_soundscape(scene_text, numbers)


def beats_for_window(story_beats, window_start, window_end):
    """Rebase the beats overlapping a time window into a shot-local block.

    A tail extension only renders the seconds a slot gained, but the shot's
    beat sheet is timed from the slot's start. Keep every beat that reaches
    into the new window, clip it at the window's edges, and move the window
    to zero so H3 accepts the beats for the short extension pass. H3 requires
    its first beat to begin at zero, so a window that opens between beats
    starts the first one at the window's beginning.
    """
    text = str(story_beats or "").strip()
    if not text:
        return ""
    try:
        start_limit = max(0.0, float(window_start))
        end_limit = float(window_end)
    except (TypeError, ValueError):
        return ""
    if end_limit - start_limit <= 0.001:
        return ""
    markers = list(_BEAT_RANGE.finditer(text))
    if not markers:
        return ""
    entries = []
    for position, marker in enumerate(markers):
        stop = markers[position + 1].start() if position + 1 < len(markers) else len(text)
        body = text[marker.end():stop].strip(" \t\r\n.;")
        if not body:
            continue
        start = _beat_seconds(marker.group("start"))
        if marker.group("end"):
            end = _beat_seconds(marker.group("end"))
        elif position + 1 < len(markers):
            end = _beat_seconds(markers[position + 1].group("start"))
        else:
            end = end_limit
        if end <= start_limit or start >= end_limit:
            continue
        clipped_start = max(start, start_limit) - start_limit
        clipped_end = min(end, end_limit) - start_limit
        if clipped_end <= clipped_start:
            continue
        entries.append([clipped_start, clipped_end, body])
    if not entries:
        return ""
    if entries[0][0] > 0.0:
        entries[0][0] = 0.0
    lines = []
    for position, (start, end, body) in enumerate(entries):
        next_start = entries[position + 1][0] if position + 1 < len(entries) else None
        if next_start is not None:
            end = min(end, next_start)
        if end <= start:
            end = None
        stamp = ("[%s-%s]" % (_beat_stamp(start), _beat_stamp(end))
                 if end is not None else "[%s]" % _beat_stamp(start))
        lines.append("%s %s" % (stamp, body))
    return "[Shot 1] " + " ".join(lines) if lines else ""


def decode_project(text):
    """Parse the timeline's project_json, tolerating an empty or stale payload."""
    if not text:
        return {}
    try:
        value = json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def merge_project(state, shots, fps, name=""):
    """Lay the planned shots out on the timeline, keeping the editor's state.

    The shot id is positional (shot_001, shot_002, ...), so editing a prompt that
    keeps the same shot count keeps each shot's rendered status. Playhead, zoom,
    selection and the project name come from the editor, which owns them.
    """
    state = state if isinstance(state, dict) else {}
    saved_shots = _timeline_items(state.get("shots"))
    previous = {}
    for shot in saved_shots:
        if isinstance(shot, dict) and shot.get("id"):
            previous[shot["id"]] = shot
    # A plan can be empty while the project is not: a prompt socket with no saved
    # run yet, or a stale widget. An empty plan never deletes the timeline.
    # Only a shot with an id can be merged or named in the timeline order; a
    # stray entry in a saved plan is dropped instead of failing the layout.
    shots = [
        shot for shot in _timeline_items(shots)
        if isinstance(shot, dict) and shot.get("id")
    ]
    if not shots:
        shots = [shot for shot in saved_shots
                 if isinstance(shot, dict) and shot.get("id")]
    # A clip deleted in the editor stays deleted when the server re-plans or
    # merges the project. The editor sends no tombstones when Re-plan rebuilds
    # the timeline, which is the one path that brings the shot back as its
    # planned placeholder.
    deleted = {
        str(shot_id).strip() for shot_id in _timeline_items(state.get("deleted_shots"))
        if str(shot_id).strip()
    }
    if deleted:
        shots = [shot for shot in shots if shot.get("id") not in deleted]
        # A scene that contains a deleted shot cannot be shown without
        # reviving it. The tombstone stands; only Re-plan clears it.
        shots = [
            shot for shot in shots
            if not (
                shot.get("scene_shots")
                and any(
                    str(member.get("id")) in deleted
                    for member in shot.get("scene_shots", [])
                    if isinstance(member, dict)
                )
            )
        ]
    ordered = []
    by_id = {
        shot.get("id"): shot for shot in shots if isinstance(shot, dict)
    }
    for shot_id in _timeline_items(state.get("order")):
        shot = by_id.get(shot_id)
        if shot is not None and shot not in ordered:
            ordered.append(shot)
    for shot in shots:
        if isinstance(shot, dict) and shot not in ordered:
            ordered.append(shot)
    # An id names one clip on the timeline. A hand-edited or half-merged
    # project can list the same id twice with different fields; keeping the
    # first leaves one clip in the slot instead of rendering it twice.
    unique = []
    seen_ids = set()
    for shot in ordered:
        if shot.get("id") in seen_ids:
            continue
        seen_ids.add(shot.get("id"))
        unique.append(shot)
    shots = unique
    video_tracks = max(1, min(_timeline_int(state.get("video_tracks"), 1), 8))
    audio_tracks = max(1, min(_timeline_int(state.get("audio_tracks"), 1), 8))
    merged = []
    for shot in shots:
        entry = dict(shot)
        old = previous.get(shot.get("id")) or {}
        # A plan that changes from one row per shot to one row per scene (or
        # back) changes what a row renders. The old media belongs to the old
        # unit, and its length is not this row's length, so neither carries
        # over.
        shape_changed = _plan_row_shape(shot) != _plan_row_shape(old)
        for field in _KEPT_SHOT_FIELDS:
            if shape_changed and (
                field == "duration"
                or field in _SCENE_SHAPE_CLIP_FIELDS
                or field in ("covered_by", "scene_lead_duration")
            ):
                continue
            if field in old:
                entry[field] = old[field]
        if shape_changed:
            # The plan's own fields fill entry, including a published legacy
            # lead's scene bookkeeping. A legacy scene render whose members are
            # exactly this scene's keeps its clip; otherwise the plan's own
            # unrendered values stand.
            carried = (
                _legacy_scene_media(old, previous, shot)
                if _plan_row_shape(shot) == "scene" else None
            )
            if carried:
                entry.update(carried)
        entry["video_track"] = max(
            0, min(_timeline_int(entry.get("video_track"), 0), video_tracks - 1),
        )
        entry["audio_track"] = max(
            0, min(_timeline_int(entry.get("audio_track"), 0), audio_tracks - 1),
        )
        # The timeline owns both layout numbers, so a clip saved with a null,
        # a string or a zero length is repaired here once. An unreadable start
        # becomes zero, and an unreadable or non-positive duration falls back
        # to the planned length, because a clip must occupy time before
        # anything can be laid out around it.
        planned = _timeline_number(shot.get("duration"), 0.0)
        duration = _timeline_number(entry.get("duration"), planned)
        entry["duration"] = round(
            max(0.5, duration if duration > 0 else planned), 3,
        )
        entry["start"] = round(
            max(0.0, _timeline_number(entry.get("start"), 0.0)), 3,
        )
        # An unlinked audio clip keeps its own start and length so moving or
        # stretching the video never drags its sound along. Linked clips have
        # no audio timing fields and follow the video as before.
        if entry.get("audio_unlinked"):
            audio_start = max(0.0, _timeline_number(entry.get("audio_start"), entry["start"]))
            audio_duration = _timeline_number(entry.get("audio_duration"), 0.0)
            audio_end = _timeline_number(entry.get("audio_end"), 0.0)
            if audio_duration <= 0 and audio_end > audio_start:
                audio_duration = audio_end - audio_start
            if audio_duration <= 0:
                audio_duration = entry["duration"]
            audio_duration = max(0.01, audio_duration)
            entry["audio_unlinked"] = True
            entry["audio_start"] = round(audio_start, 3)
            entry["audio_duration"] = round(audio_duration, 3)
            entry["audio_end"] = round(audio_start + audio_duration, 3)
            for field in ("trim_in", "trim_out", "extend_head", "extend_tail"):
                key = "audio_" + field
                if key in entry and entry.get(key) is not None:
                    entry[key] = round(max(0.0, _timeline_number(entry[key], 0.0)), 3)
        else:
            entry.pop("audio_unlinked", None)
            for key in ("audio_start", "audio_end", "audio_duration", "audio_trim_in",
                        "audio_trim_out", "audio_extend_head", "audio_extend_tail"):
                entry.pop(key, None)
        for key in ("video_deleted", "audio_deleted"):
            if entry.get(key):
                entry[key] = True
            else:
                entry.pop(key, None)
        # A trimmed clip keeps the full-source latent it was saved with:
        # the Timeline's Upscale slices it to the clip's trim window, so a
        # merged project does not lose the latent the clip still uses.
        # The editor's merge flag, not project data.
        entry.pop("lengthsExplicit", None)
        merged.append(entry)
    # Each video track lays out on its own, so V2 can overlap V1. Within a
    # track a clip keeps its place and touching clips never overlap.
    by_track = {}
    for entry in merged:
        if entry.get("video_deleted"):
            entry["end"] = round(entry["start"] + entry["duration"], 3)
            continue
        by_track.setdefault(entry["video_track"], []).append(entry)
    total = 0.0
    for track in by_track.values():
        track.sort(key=lambda item: item["start"])
        cursor = 0.0
        for entry in track:
            start = max(cursor, entry["start"])
            entry["start"] = round(start, 3)
            cursor = start + entry["duration"]
            entry["end"] = round(cursor, 3)
            total = max(total, cursor)
    for entry in merged:
        if entry.get("audio_deleted"):
            if entry.get("video_deleted"):
                continue
            total = max(total, entry["end"])
        elif entry.get("audio_unlinked"):
            total = max(total, entry["audio_end"])
        elif entry.get("video_deleted"):
            total = max(total, entry["end"])
    total = round(total, 3)
    playhead = state.get("playhead")
    try:
        playhead = max(0.0, min(float(playhead or 0.0), total))
    except (TypeError, ValueError):
        playhead = 0.0
    zoom = state.get("zoom")
    try:
        zoom = max(2.0, min(float(zoom or 48.0), 400.0))
    except (TypeError, ValueError):
        zoom = 48.0
    adjustments = []
    if isinstance(state.get("adjustments"), list):
        for entry in state["adjustments"]:
            if not isinstance(entry, dict) or not str(entry.get("id") or "").strip():
                continue
            adjustments.append(normalize_adjustment(entry))
    adjustment_ids = {entry["id"] for entry in adjustments}
    selected = state.get("selected")
    if not isinstance(selected, str) or selected not in (
            {shot["id"] for shot in merged} | adjustment_ids):
        selected = None
    assets = state.get("assets")
    if not isinstance(assets, dict):
        assets = {}
    project_path = state.get("project_path")
    project_path = str(project_path).strip() if project_path else ""
    project = {
        "version": 1,
        "name": str(state.get("name") or name or "Untitled film"),
        "project_path": project_path,
        # The text the timeline was planned from. A reload restores the project
        # but not the prompt socket, and an empty prompt plans no shots and
        # makes every saved clip look out of date.
        "prompt": str(state.get("prompt") or ""),
        "story_beats": str(state.get("story_beats") or ""),
        # The settings group's collapsed state is view state, but it belongs to
        # the project: a reload has to come back the way the node was left.
        "settings_open": bool(state.get("settings_open", True)),
        # View state too: the editor's view, its settings tab and the cards it
        # had folded, so a merge never drops where the editor was left.
        "view": str(state.get("view") or "write"),
        "tab": str(state.get("tab") or "models"),
        "settings_return": str(state.get("settings_return") or "write"),
        "card_open": dict(state.get("card_open"))
        if isinstance(state.get("card_open"), dict) else {},
        "fps": _timeline_int(fps, 24),
        "video_tracks": video_tracks,
        "audio_tracks": audio_tracks,
        # The adjustment layer sits above every video track and grades whatever
        # composited below it; its spans are timeline data, like the clips.
        "adjustments": adjustments,
        "shots": merged,
        "order": [shot["id"] for shot in merged],
        "assets": assets,
        "duration": total,
        "playhead": round(playhead, 3),
        "zoom": round(zoom, 2),
        "selected": selected,
        "updated": round(time.time(), 3),
    }
    if deleted:
        project["deleted_shots"] = sorted(deleted)
    # Lane eye and speaker switches are editor state, like transitions: keep
    # the sparse indices that fall inside the current track count.
    for key, limit in (("hidden_video_tracks", video_tracks),
                       ("muted_audio_tracks", audio_tracks)):
        raw = state.get(key)
        if not isinstance(raw, (list, tuple)):
            continue
        kept = set()
        for value in raw:
            if isinstance(value, bool):
                continue
            try:
                index = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if 0 <= index < limit:
                kept.add(index)
        if kept:
            project[key] = sorted(kept)
    # The adjustment lane's eye switch belongs to the editor, like the track
    # switches above: a merge must keep it hidden when the editor hid it.
    if state.get("adjustment_layer_hidden"):
        project["adjustment_layer_hidden"] = True
    # A writer record is project state, not a plan input: a merge from the
    # editor must not drop the shot list whose scope decides the next plan.
    if isinstance(state.get("write"), dict):
        project["write"] = dict(state["write"])
    # The colour a dip-to-color transition fades through belongs to the film
    # too: a merge from the editor must not drop the colour the picker saved,
    # or every dip would fall back to black after one queue.
    dip_color = str(state.get("dip_color") or "").strip()
    if (len(dip_color) == 7 and dip_color.startswith("#")
            and all(char in "0123456789abcdefABCDEF" for char in dip_color[1:])):
        project["dip_color"] = dip_color
    # The Blocking stand-in chosen for each prop belongs to the film: a merge
    # from the editor keeps the Assets tab's picks, so a Reset or a Regenerate
    # draws the shape the director chose instead of guessing it again.
    stand_ins = state.get("prop_stand_ins")
    if isinstance(stand_ins, dict):
        picked = {
            str(name).strip(): str(label).strip()
            for name, label in stand_ins.items()
            if str(name).strip() and str(label).strip()
        }
        if picked:
            project["prop_stand_ins"] = picked
    # Effect transitions are attached to a pair of clips, not to the H3
    # transition mode. They are timeline edits, so a merge must carry them
    # exactly like clips, adjustments and the dip colour.
    transitions = state.get("transitions")
    if isinstance(transitions, list):
        kept = _project_transitions({"transitions": transitions})
        if kept:
            project["transitions"] = kept
    return project


#: One H3 pass trains on 124-362 frames. Longer shots still render in
#: overlapping windows, but the plan states plainly that no single pass holds
#: the whole shot so a director can split it first when that is the intent.
H3_ONE_PASS_MAX_FRAMES = 362
H3_ONE_PASS_MAX_SECONDS = H3_ONE_PASS_MAX_FRAMES / 24.0


def long_shot_warnings(shots):
    """Warn about planned shots too long for one H3 pass; never refuse them."""
    long_shots = []
    for position, shot in enumerate(shots or (), 1):
        if not isinstance(shot, dict):
            continue
        try:
            seconds = float(shot.get("duration") or 0.0)
        except (TypeError, ValueError):
            continue
        if seconds <= 0.0:
            continue
        raw = max(5, int(round(seconds * 24.0)))
        frames = raw + (5 - raw % 17) % 17
        if frames > H3_ONE_PASS_MAX_FRAMES:
            long_shots.append((str(shot.get("id") or position), seconds))
    if not long_shots:
        return []
    names = ", ".join("%s (%g s)" % item for item in long_shots[:8])
    if len(long_shots) > 8:
        names += ", ..."
    return [
        "%d shot(s) are longer than one H3 pass (max %d frames, %.1f s): %s; "
        "split them so each shot fits one pass"
        % (len(long_shots), H3_ONE_PASS_MAX_FRAMES,
           H3_ONE_PASS_MAX_SECONDS, names)
    ]


def project_summary(project):
    """One log line describing a plan, used by the node's console output."""
    project = project if isinstance(project, dict) else {}
    shots = project.get("shots")
    count = len(shots) if isinstance(shots, (list, tuple)) else 0
    return "%d shot(s), %.2fs at %d fps" % (
        count,
        _timeline_number(project.get("duration"), 0.0),
        _timeline_int(project.get("fps"), 24),
    )


__all__ = [
    "FPS_VALUES",
    "H3_ONE_PASS_MAX_FRAMES",
    "H3_ONE_PASS_MAX_SECONDS",
    "long_shot_warnings",
    "decode_project",
    "merge_project",
    "plan_shots",
    "project_summary",
    "shot_length_values",
    "split_sections",
]
