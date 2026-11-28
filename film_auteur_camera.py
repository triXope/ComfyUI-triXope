"""Camera angles across a cut: one table for the plan, the writer and the client.

A cut that keeps the camera's angle keeps the camera's position. Every shot is
generated from the same style block and the same subject definitions, so the
second frame lands where the first one stood and the cut reads as a jump cut,
however far the framing was pushed in or pulled back. This module owns the
wording of a camera angle, the question of which angle and shot size a phrase
names, and the rewrite that moves a camera onto another angle: the plan's
camera pass and the writer's framing backstop both read it, so the two cannot
drift apart.

It is pure Python with no ComfyUI imports, so film_auteur_studio_plan loads it
on its own. js/film_auteur_studio.js mirrors the table for the editor;
tests/test_film_auteur_studio_camera_parity.py checks that mirror and the
camera pass against this module, which is the source of truth.
"""

from __future__ import annotations

import re

#: The camera angles a shot line can name, most specific first. A "low wide
#: angle" is a low camera and a wide frame, so the size words are allowed
#: between the angle word and "angle"/"shot": without that the phrase read as
#: eye-level, and a reframe appended "from a low angle" to words that already
#: said it.
CAMERA_ANGLE_PATTERNS = (
    ("reverse angle",
     r"reverse[\s-]+angle|from\s+the\s+opposite\s+side|the\s+opposite\s+angle"),
    ("low angle",
     r"low[\s-]+angle|worm'?s[\s-]*eye|from\s+below|looking\s+up\b"
     r"|low(?=[\s-]+(?:extreme[\s-]+wide|wide|full|medium(?:\s+wide)?|close)[\s-]+(?:angle|shot)\b)"),
    ("high angle",
     r"high[\s-]+angle|top[\s-]+down|overhead|from\s+above|looking\s+down\b"
     r"|high(?=[\s-]+(?:extreme[\s-]+wide|wide|full|medium(?:\s+wide)?|close)[\s-]+(?:angle|shot)\b)"),
    ("over-the-shoulder", r"over[\s-]+the[\s-]+shoulder|\bO\.?T\.?S\.?\b"),
    ("dutch angle", r"dutch[\s-]+(?:angle|tilt)|canted\s+(?:framing|angle|horizon)"),
    ("eye-level", r"eye[\s-]*level|at\s+eye\s+height|straight[\s-]+on|dead[\s-]+on"),
)
#: Inline wording replaces an existing phrase; the tail wording is appended to a
#: camera phrase that never named an angle, so both read as normal camera
#: language.
CAMERA_ANGLE_TEXT = {
    "eye-level": "eye-level", "low angle": "low-angle", "high angle": "high-angle",
    "over-the-shoulder": "over-the-shoulder", "dutch angle": "Dutch-angle",
    "reverse angle": "reverse angle",
}
CAMERA_ANGLE_TAIL = {
    "eye-level": "at eye level", "low angle": "from a low angle",
    "high angle": "from a high angle", "over-the-shoulder": "over-the-shoulder",
    "dutch angle": "at a Dutch angle", "reverse angle": "from a reverse angle",
}
#: Neutral reframes only: they change the angle without crossing to the other
#: side of the action line, so screen direction never mirrors across the cut.
CAMERA_ANGLE_ALTERNATES = {
    "eye-level": ("low angle", "high angle", "over-the-shoulder"),
    "low angle": ("eye-level", "high angle", "over-the-shoulder"),
    "high angle": ("eye-level", "low angle", "over-the-shoulder"),
    "over-the-shoulder": ("low angle", "eye-level", "high angle"),
    "dutch angle": ("eye-level", "low angle", "high angle"),
    "reverse angle": ("eye-level", "low angle", "high angle"),
}
#: The shot sizes a camera phrase can name, widest first. The plan steps
#: down this ladder when a run has used every angle at one distance, so a
#: long run of one written camera still gets a new setup instead of
#: repeating the same shot.
CAMERA_SIZES = ("extreme wide", "wide", "full", "medium wide", "medium",
                "medium close", "close", "extreme close")
CAMERA_SIZE_PATTERNS = (
    ("extreme wide", r"extreme[\s-]+wide(?:[\s-]+shot)?|\bE\.?W\.?S\.?\b|aerial\s+(?:shot|view)"),
    ("extreme close", r"extreme[\s-]+close(?:[\s-]*up)?|\bE\.?C\.?U\.?\b|macro\s+shot"),
    ("medium close", r"medium[\s-]+close(?:[\s-]*up)?|\bM\.?C\.?U\.?\b"),
    ("medium wide", r"medium[\s-]+wide(?:[\s-]+shot)?"),
    ("close", r"close(?:[\s-]*up)?|\bC\.?U\.?\b|tight\s+(?:shot|framing|on)\b|insert\s+shot|detail\s+shot"),
    ("full", r"full[\s-]+(?:body\s+)?shot|cowboy\s+shot"),
    ("wide", r"(?:wide|long|establishing)[\s-]+(?:angle\s+)?shot|\bwide\b"),
    ("medium", r"medium[\s-]+(?:shot|two[\s-]?shot)|\bmid[\s-]+shot\b|\bmedium\b"),
)
CAMERA_SIZE_TEXT = {
    "extreme wide": "extreme wide shot", "wide": "wide shot", "full": "full shot",
    "medium wide": "medium wide shot", "medium": "medium shot",
    "medium close": "medium close-up", "close": "close-up", "extreme close": "extreme close-up",
}
#: The camera a shot line that names none is planned with. A neutral eye-level
#: wide is the least presumptuous framing, and the variation pass moves the
#: next shot off it, so two camera-less lines never share a setup.
FALLBACK_CAMERA = "a wide shot"


def camera_angle(camera):
    """(canonical camera angle, match) for a camera phrase; eye-level when none is named."""
    for name, pattern in CAMERA_ANGLE_PATTERNS:
        found = re.search(pattern, str(camera or ""), re.IGNORECASE)
        if found:
            return name, found
    return "eye-level", None


def camera_size(camera):
    """(canonical shot size, match) for a camera phrase; medium when it names no size."""
    for name, pattern in CAMERA_SIZE_PATTERNS:
        found = re.search(pattern, str(camera or ""), re.IGNORECASE)
        if found:
            return name, found
    return "medium", None


def camera_step(size, direction):
    """Next rung on the size ladder, reversing direction at either end."""
    index = CAMERA_SIZES.index(size) + direction
    if 0 <= index < len(CAMERA_SIZES):
        return CAMERA_SIZES[index], direction
    return CAMERA_SIZES[CAMERA_SIZES.index(size) - direction], -direction


def match_case(replacement, original):
    """Capitalise a replacement the way the words it replaces were written."""
    return replacement[:1].upper() + replacement[1:] if original[:1].isupper() else replacement


def reframe_camera(camera, size_match, angle_match, new_size, new_angle, size_text):
    """Rewrite only the size and/or angle wording; motion, amplitude and speed stay intact.

    ``size_match`` and ``angle_match`` are where the size and the angle were
    read in ``camera``; ``size_text`` is the caller's own wording for the shot
    sizes, because the size ladder belongs to the shot list and not to the
    camera angles.
    """
    text = str(camera or "").strip()
    edits, tails = [], []
    if new_size:
        if size_match is not None:
            edits.append((size_match.span(), match_case(size_text[new_size], size_match.group())))
        else:
            tails.append(size_text[new_size])
    if new_angle:
        if angle_match is not None:
            start, end = angle_match.span()
            # "at eye level" is one prepositional phrase: swapping only the
            # words "eye level" would leave "at reverse angle" behind, so the
            # preposition goes with the angle and the full phrase comes back.
            lead = re.search(r"\b(?:at|from)\s+$", text[:start], re.IGNORECASE)
            if lead is not None:
                start, source = lead.start(), lead.group()
                replacement = CAMERA_ANGLE_TAIL[new_angle]
            elif re.match(r"(?:at|from)\s+", angle_match.group(), re.IGNORECASE):
                source = angle_match.group()
                replacement = CAMERA_ANGLE_TAIL[new_angle]
            else:
                source = angle_match.group()
                replacement = CAMERA_ANGLE_TEXT[new_angle]
            edits.append(((start, end), match_case(replacement, source)))
        else:
            tails.append(CAMERA_ANGLE_TAIL[new_angle])
    if not edits and not tails:
        return camera
    for (start, end), replacement in sorted(edits, key=lambda edit: edit[0][0], reverse=True):
        text = text[:start] + replacement + text[end:]
    body = text.rstrip(" .,;:")
    if not body:
        return camera
    if tails:
        body = f"{body}, {', '.join(tails)}"
    return body + "."


def reframe_camera_angle(camera, match, angle):
    """Move the camera to another angle, keeping its distance and its motion."""
    return reframe_camera(camera, None, match, None, angle, {})


def camera_angle_table():
    """This module's table as plain data, for the JS parity test."""
    return {
        "patterns": [
            {"name": name, "source": pattern}
            for name, pattern in CAMERA_ANGLE_PATTERNS
        ],
        "text": dict(CAMERA_ANGLE_TEXT),
        "tail": dict(CAMERA_ANGLE_TAIL),
        "fallback": FALLBACK_CAMERA,
        "alternates": {
            name: list(values) for name, values in CAMERA_ANGLE_ALTERNATES.items()
        },
        "sizes": list(CAMERA_SIZES),
        "size_patterns": [
            {"name": name, "source": pattern}
            for name, pattern in CAMERA_SIZE_PATTERNS
        ],
        "size_text": dict(CAMERA_SIZE_TEXT),
    }
