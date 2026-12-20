"""triXope ComfyUI nodes — Screenwriting, story and prompt authoring.

Every node class in this module is registered in the pack's top-level
``__init__.py`` and appears in the ComfyUI node menu under ``triXope/writing``.
The module also holds the private helpers those nodes need.
"""

# --- moved from screenplay_formatter.py -------------------------------------
import math
import re
import json
import gc
import os
import urllib.request
import urllib.error
import html
import time
import queue
import random
import threading
import shutil
import sys


_SCREENPLAY_RUN = threading.local()


_SCRIPT_OVERRIDE_MODES = ("off", "story", "text", "audio")

_LOCAL_LLM_PREFIX = "Local: "

_LOCAL_LLM_MODELS = {
    "Local: Gemma 4 E4B (fp8, 9.1 GB)": {
        "filename": "gemma4_e4b_it_fp8_scaled.safetensors",
        "url": "https://huggingface.co/Comfy-Org/gemma-4/resolve/main/text_encoders/gemma4_e4b_it_fp8_scaled.safetensors",
        "size": 9057782194,
    },
    "Local: Gemma 4 12B (int8, 12.1 GB)": {
        "filename": "gemma4_12b_int8_convrot.safetensors",
        "url": "https://huggingface.co/Comfy-Org/gemma-4/resolve/main/text_encoders/gemma4_12b_int8_convrot.safetensors",
        "size": 12055234634,
    },
    "Local: Gemma 4 E2B (int8, 5.2 GB)": {
        "filename": "gemma4_e2b_it_int8_convrot.safetensors",
        "url": "https://huggingface.co/Comfy-Org/gemma-4/resolve/main/text_encoders/gemma4_e2b_it_int8_convrot.safetensors",
        "size": 5199997904,
    },
    "Local: Qwen3.5 4B (bf16, 9.3 GB)": {
        "filename": "qwen3.5_4b_bf16.safetensors",
        "url": "https://huggingface.co/Comfy-Org/Qwen3.5/resolve/main/text_encoders/qwen3.5_4b_bf16.safetensors",
        "size": 9319828320,
    },
    "Local: Qwen3.5 9B (int8, 9.8 GB)": {
        "filename": "qwen3.5_9b_int8_convrot.safetensors",
        "url": "https://huggingface.co/Comfy-Org/Qwen3.5/resolve/main/text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        "size": 9748121532,
    },
    "Local: Qwen3.8 27B (w4a8, 17.3 GB)": {
        "filename": "qwen3.8_27b_w4a8.safetensors",
        "url": "https://huggingface.co/Comfy-Org/Qwen3.8-27B/resolve/main/text_encoders/qwen3.8_27b_w4a8.safetensors",
        "size": 17286101500,
    },
}

_LOCAL_LLM_CACHE = {}

def _local_llm_spec(model_name):
    """Return the download/load spec for a Local: picker value, else None."""
    name = str(model_name or "").strip()
    if not name.startswith(_LOCAL_LLM_PREFIX):
        return None
    return _LOCAL_LLM_MODELS.get(name)

_PROGRESS_BAR_WIDTH = 20

_PROGRESS_LINE_WIDTH = 75

_PROGRESS_INTERVAL = 0.25

def _progress_eta(seconds):
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return "%02d:%02d:%02d" % (hours, minutes, secs)

def _write_download_progress(downloaded, total, started, interactive=True):
    """Show one console progress line for a model download.

    On a terminal the line is rewritten in place; redirected output (a log file or
    a service manager) gets ordinary newline-terminated lines instead.
    """
    if total:
        fraction = min(1.0, downloaded / float(total))
        filled = int(fraction * _PROGRESS_BAR_WIDTH + 0.5)
        bar = "#" * filled + "." * (_PROGRESS_BAR_WIDTH - filled)
        rate = downloaded / max(1e-6, time.monotonic() - started)
        remaining = 0.0 if downloaded >= total else (total - downloaded) / rate if rate else 0.0
        line = "  \u2502    [%s] %3d%% %5.1f/%5.1f GB %6.1f MB/s  ETA %s" % (
            bar, int(fraction * 100 + 0.5), downloaded / 1e9, total / 1e9,
            rate / 1e6, _progress_eta(remaining))
    else:
        line = "  \u2502    %8.1f MB downloaded" % (downloaded / 1e6)
    if interactive:
        sys.stdout.write("\r" + line.ljust(_PROGRESS_LINE_WIDTH))
    else:
        sys.stdout.write(line + "\n")
    sys.stdout.flush()

def _download_local_llm(spec):
    """Download one text encoder into ComfyUI/models/text_encoders, once."""
    import folder_paths
    roots = folder_paths.get_folder_paths("text_encoders")
    if not roots:
        raise RuntimeError(
            "ComfyUI has no text_encoders folder; cannot install %s" % spec["filename"])
    target = folder_paths.get_full_path("text_encoders", spec["filename"])
    if target:
        return target
    root = roots[0]
    os.makedirs(root, exist_ok=True)
    target = os.path.join(root, spec["filename"])
    part = target + ".part"
    free = shutil.disk_usage(root).free
    if free < spec["size"] + (512 * 1024 * 1024):
        raise RuntimeError(
            "Not enough disk space for %s: need %.1f GB, %.1f GB free in %s"
            % (spec["filename"], spec["size"] / 1e9, free / 1e9, root))
    print("  ├─ [Local LLM] Downloading %s (%.1f GB) on first use..." %
          (spec["filename"], spec["size"] / 1e9))
    print("  │    %s" % spec["url"])
    request = urllib.request.Request(spec["url"], headers={"User-Agent": "ComfyUI-triXope"})
    downloaded = 0
    started = time.monotonic()
    interactive = sys.stdout.isatty()
    next_update = 0.0
    next_report = 10
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as handle:
            total = int(response.headers.get("Content-Length") or spec["size"] or 0)
            while True:
                _check_processing_interrupted()
                block = response.read(1024 * 1024)
                if not block:
                    break
                handle.write(block)
                downloaded += len(block)
                now = time.monotonic()
                if interactive:
                    if now >= next_update:
                        _write_download_progress(downloaded, total, started, True)
                        next_update = now + _PROGRESS_INTERVAL
                elif total:
                    percent = int(downloaded * 100 / total)
                    if percent >= next_report:
                        _write_download_progress(downloaded, total, started, False)
                        next_report = min(100, percent + 10)
        _write_download_progress(downloaded, total, started, interactive)
        if interactive:
            sys.stdout.write("\n")
            sys.stdout.flush()
        if downloaded <= 0:
            raise RuntimeError("download returned no data")
        os.replace(part, target)
    except BaseException:
        if interactive:
            sys.stdout.write("\n")
            sys.stdout.flush()
        try:
            if os.path.isfile(part):
                os.remove(part)
        except OSError:
            pass
        raise
    if spec.get("size") and abs(os.path.getsize(target) - spec["size"]) > (16 * 1024 * 1024):
        print("  ├─ ⚠️ [Local LLM] %s is %d bytes, expected %d; using it anyway." %
              (spec["filename"], os.path.getsize(target), spec["size"]))
    print("  └─ [Local LLM] Installed %s" % target)
    return target

# Bigger Whisper checkpoints win when they are already cached locally, so a normal
# install never has to download anything mid-workflow.
_TRANSCRIPT_MODEL_ORDER = ("large-v3", "large-v2", "medium", "small", "base", "tiny")
_TRANSCRIPT_SOUND_TAG_RE = re.compile(r"\[[^\]]*\]")
_UTTERANCE_GAP_SECONDS = 0.9
_TRANSCRIPT_SAMPLE_RATE = 16000
# Whisper skips low-confidence windows; a sung opening over a loud intro is exactly what it
# drops, so the gate is relaxed and the audio before the first line is decoded again.
_TRANSCRIPT_NO_SPEECH_THRESHOLD = 0.85
_TRANSCRIPT_LEAD_RECOVERY_SECONDS = 1.0
_TRANSCRIPT_RECOVERY_MIN_LOGPROB = -1.0
_TRANSCRIPT_RECOVERY_MAX_COMPRESSION = 2.4
_TRANSCRIPT_SILENCE_RMS = 1e-4
# Gaps at least this long have no words over them (intros, breaks, outros) and become their own
# shot so the picture keeps moving through the instrumental stretches.
_TRANSCRIPT_INSTRUMENTAL_MIN_SECONDS = 2.0
_TIMELINE_MAX_SHOT_SECONDS = 12.0


# ---------------------------------------------------------------------------
#  Blank-script mode: raw_script empty + script_override_mode=off
# ---------------------------------------------------------------------------
# The writer field is optional. When it is left blank the model invents an
# entire original screenplay instead of returning empty outputs, so a user can
# queue the node cold and still get a script, shot list and beats to work from.
_RANDOM_SCREENPLAY_MIN_PAGES = 3
_RANDOM_SCREENPLAY_MAX_PAGES = 12

_RANDOM_GENRES = (
    "neo-noir", "heist thriller", "slow-burn horror", "folk horror", "science fiction",
    "space opera", "western", "courtroom drama", "romantic comedy", "coming-of-age",
    "road movie", "political satire", "psychological thriller", "war drama",
    "family drama", "surrealist fable", "sports underdog story", "period mystery",
)

_STORY_AUTO = "Auto (randomised)"


_RANDOM_STORY_SHAPES = (
    "linear and chronological",
    "one extended flashback that catches up with the present in the final act",
    "two timelines that only make sense once the last scene connects them",
    "told backwards from the aftermath, revealing the cause in the final scene",
    "a framing device in the present that the main story is told from",
    "one location, one continuous night, with the backstory revealed through what the characters admit",
)

_RANDOM_SCREENPLAY_PROMPT = """You are an award-winning screenwriter writing a complete, original, production-ready screenplay from scratch. Follow the brief and any authored assets below exactly; every decision they leave open is yours. Invent a story nobody has told before.

THE BRIEF (follow it exactly):
- Genre: @@GENRE@@
- Structure: @@SHAPE@@
- Target length: @@PAGES@@ pages, roughly @@MINUTES@@ minutes of screen time (about @@WORDS@@ words)
- Cast: @@CASTLINE@@ No stock or generic names, and no two names that could be confused with one another.
@@EXTRAS@@

@@ASSETSBLOCK@@
@@STYLEBLOCK@@STORY REQUIREMENTS:
1. Tell a complete three-act story with a beginning, a middle and an end: a hook that establishes a protagonist with a concrete want and a specific obstacle, a midpoint that changes what is at stake, and a climax that resolves the central conflict.
2. It does not have to be linear. Flashbacks, intercut timelines, framing devices and withheld information are all welcome, but every thread must come together and be paid off by the final scene. Nothing important can be left dangling.
3. The story must be coherent on a first read: consistent cause and effect, characters acting from recognisable motives, and a world with its own internal logic.
4. Be specific and surprising. Invent particular jobs, places, objects, rituals, slang and small physical details instead of generic ones. Avoid cliché, coincidence that solves the plot, twist endings that contradict earlier scenes, and moralising narration.

FORMATTING RULES (mandatory - this script is parsed mechanically, so follow them exactly):
- Scene headings on their own line, in capitals, starting with INT. or EXT., then the location, then a dash and DAY, NIGHT, DAWN, DUSK, CONTINUOUS or LATER. Example: INT. BUS DEPOT - NIGHT
- A character cue on its own line, in capitals, with nothing else on that line, directly above that character's dialogue.
- Dialogue lines immediately under the cue. Use a parenthetical on its own line, in (parentheses), only when the delivery matters.
- Action and description in plain present tense. No camera directions, no shot numbers, no montage headings, no scene numbers.
- Open with FADE IN: and close the story with FADE OUT.
- Do not use markdown, bullet points, bold text, section headings, notes, commentary or any text outside the screenplay itself. No title page.

OUTPUT: the screenplay only, starting with FADE IN: and ending with FADE OUT."""

_GENERATED_SCREENPLAY_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*$")
_SCENE_HEADING_RE = re.compile(r"^(?:INT\.|EXT\.|INT/EXT\.|EXT/INT\.|INT\./EXT\.|EST\.)", re.IGNORECASE)
_FADE_OUT_RE = re.compile(r"^FADE OUT\.?$", re.IGNORECASE)

_SCREENPLAY_CONTINUATION_PROMPT = """You are continuing the same original screenplay from exactly where it stops. This is the end of the screenplay so far:

@@TAIL@@

THE BRIEF (already chosen, keep following it exactly):
@@BRIEF@@

Write the next part, beginning on the next line without repeating or summarising any of the text above. Do not restart the story and do not write another FADE IN. Keep the formatting: scene headings on their own line in capitals starting with INT. or EXT., character cues on their own line in capitals above their dialogue, action in present tense, no markdown, no shot numbers and no commentary.

The finished screenplay must be @@PAGES@@ pages, about @@WORDS@@ words in total. Written so far: about @@DONE@@ of @@PAGES@@ pages. Write about @@REMAINING@@ more pages, and end the story with FADE OUT only when it is complete. Output only the screenplay text, continuing from the last line."""

_SCREENPLAY_MIN_PROGRESS_WORDS = 10

def _screenplay_page_estimate(text):
    """Pages written so far, at the 190 words per page the brief asks for."""
    words = len(re.findall(r"\S+", str(text or "")))
    return int(math.ceil(words / 190.0)) if words else 0

def _screenplay_continuation_limit(pages):
    """Parts a target may take: four per page, and never fewer than 40.

    A model can return a part that adds well under a page, so a fixed cap would
    stop a long target short while it is still making progress. The loop still
    ends a run that returns no new screenplay text.
    """
    return max(40, int(pages or 0) * 4)

def _screenplay_text_present(script, chunk):
    """Whether a continued part only repeats text the screenplay already has."""
    body = " ".join(str(script or "").split()).lower()
    part = " ".join(str(chunk or "").split()).lower()
    return bool(part) and part in body

def _without_final_fade_out(text):
    """Drop a closing FADE OUT so the next part can carry on past it."""
    lines = str(text or "").rstrip().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and _FADE_OUT_RE.match(lines[-1].strip()):
        lines.pop()
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)

def _clean_screenplay_continuation(text):
    """Strip fences and blank padding from a continued part, keeping its first lines.

    Unlike ``_clean_generated_screenplay``, a continuation may begin mid-scene,
    so nothing before a scene heading is treated as preamble.
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in raw.split("\n")]
    lines = [line for line in lines
             if not _GENERATED_SCREENPLAY_FENCE_RE.match(line.strip())]
    while lines and not lines[0].strip():
        lines.pop(0)
    # A part never opens the screenplay: a repeated FADE IN would sit mid-script.
    if lines and re.match(r"^FADE IN[.:]?$", lines[0].strip(), re.IGNORECASE):
        lines.pop(0)
        while lines and not lines[0].strip():
            lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)

def _story_brief(genre=None, structure=None, flow=None, period=None, premise=None):
    """The Structure group's choices as a generator brief.

    Any field left on Auto (or blank) is simply absent, so the screenplay prompt
    keeps randomising that part exactly as it did before.
    """
    brief = {}
    for key, value in (("genre", genre), ("structure", structure),
                       ("flow", flow), ("period", period)):
        text = _collapse(str(value or ""))
        if text and text != _STORY_AUTO:
            brief[key] = text
    premise_text = _collapse(str(premise or ""))
    if premise_text:
        brief["premise"] = premise_text
    return brief

def _screenplay_assets_block(characters=None, props=None, locations=None):
    """The authored Characters, Props and Locations, as a closed prompt block.

    Only categories with at least one entry are listed. A supplied category is
    authoritative: the model must use those entries and invent no others, while
    an empty category stays free for the model to populate.
    """
    sections = []
    characters = characters if isinstance(characters, dict) else {}
    props = props if isinstance(props, dict) else {}
    locations = locations if isinstance(locations, dict) else {}
    if characters:
        lines = [
            "CHARACTERS - use exactly these characters, with these names; do "
            "not invent, rename or replace any other character:",
        ]
        for name, description in characters.items():
            desc = _collapse(str(description or "")) or "as described by the story"
            lines.append(f"- {name}: {desc}")
        sections.append("\n".join(lines))
    if props:
        lines = [
            "PROPS - use only these authored props, with these names; do not "
            "invent another named, recurring or plot-critical prop:",
        ]
        for name, description in props.items():
            desc = _collapse(str(description or "")) or "as described by the story"
            lines.append(f"- {name}: {desc}")
        sections.append("\n".join(lines))
    if locations:
        lines = [
            "LOCATIONS - set every scene in one of these locations, using "
            "these exact names and respecting their interior/exterior and time "
            "of day; do not invent another location:",
        ]
        for name, data in locations.items():
            data = data if isinstance(data, dict) else {}
            desc = _collapse(str(data.get("description") or "")) or "as described by the story"
            where = str(data.get("int_ext") or "INT").strip().upper()
            hour = str(data.get("time_of_day") or "").strip().upper()
            suffix = ", ".join(part for part in (where, hour) if part)
            lines.append(f"- {name}: {desc} ({suffix})" if suffix else f"- {name}: {desc}")
        sections.append("\n".join(lines))
    if not sections:
        return ""
    return ("AUTHORED ASSETS (these categories are complete and closed; the "
            "story must use them exactly):\n" + "\n\n".join(sections) + "\n\n")


def _random_screenplay_prompt(style_text="", brief=None, target_minutes=0,
                              characters=None, props=None, locations=None):
    """Build a brief for an original three-act screenplay.

    Returns (prompt, info); every call reseeds from system entropy so repeated
    runs produce a different genre, structure and length. A non-empty style_text
    (the resolved preset or custom look) is written into the brief, so the story
    is invented to suit the look the film will actually be shot in. A non-empty
    brief (the Structure group) overrides the randomised genre and structure and
    adds its era, narrative flow and premise, so the film follows the user's
    choices instead of a dice roll. A positive target_minutes fixes the length
    at that many pages (one page per minute) instead of randomising it. The three
    asset mappings are the Studio's authored Characters, Props and Locations;
    each non-empty mapping is a closed list the screenplay must use exactly.
    """
    brief = brief or {}
    characters = characters if isinstance(characters, dict) else {}
    props = props if isinstance(props, dict) else {}
    locations = locations if isinstance(locations, dict) else {}
    sep = "\r\n" if "\r\n" in _RANDOM_SCREENPLAY_PROMPT else "\n"
    rng = random.Random()
    look = _collapse(style_text or "")
    if look:
        # The look is production design, not script furniture: it steers era, setting and
        # materials, but the screenplay itself must never describe the medium.
        separator = "\r\n\r\n" if "\r\n\r\n" in _RANDOM_SCREENPLAY_PROMPT else "\n\n"
        style_block = (
            "THE LOOK (already chosen, follow it exactly): this film is shot in the visual style "
            "below. It decides the era, place, palette, materials, props and the kind of story "
            "that can be told inside it, so bend the brief to fit it rather than contradicting it. "
            "Never name the style, the medium, the camera or the lighting inside the screenplay."
            f"{separator}- Visual style: {look}{separator}"
        )
    else:
        style_block = ""
    genre = brief.get("genre") or rng.choice(_RANDOM_GENRES)
    shape = brief.get("structure") or rng.choice(_RANDOM_STORY_SHAPES)
    extras = "".join(
        f"- {label}: {brief[key]}{sep}"
        for key, label in (
            ("period", "Era / time period"),
            ("flow", "Narrative flow"),
            ("premise", "Premise (the whole story must be built around this)"),
        )
        if brief.get(key)
    )
    try:
        target = max(0, int(target_minutes or 0))
    except (TypeError, ValueError):
        target = 0
    pages = target or rng.randint(_RANDOM_SCREENPLAY_MIN_PAGES, _RANDOM_SCREENPLAY_MAX_PAGES)
    cast = len(characters) if characters else rng.randint(1, 6)
    if characters:
        cast_line = (
            "Use exactly the supplied characters below and no other named or "
            "speaking character; keep their names exactly as written."
        )
    elif cast == 1:
        # A solo lead must not read as "1 or so speaking characters".
        cast_line = "A single speaking character, with a distinctive, memorable name."
    else:
        cast_line = (
            f"{cast} or so speaking characters, each with a distinctive, "
            "memorable name."
        )
    assets_block = _screenplay_assets_block(characters, props, locations)
    prompt = (_RANDOM_SCREENPLAY_PROMPT
              .replace("@@GENRE@@", genre)
              .replace("@@SHAPE@@", shape)
              .replace("@@PAGES@@", str(pages))
              .replace("@@MINUTES@@", str(pages))
              .replace("@@WORDS@@", str(pages * 190))
              .replace("@@CASTLINE@@", cast_line)
              .replace("@@EXTRAS@@" + sep, extras)
              .replace("@@ASSETSBLOCK@@" + sep, assets_block)
              .replace("@@STYLEBLOCK@@", style_block))
    info = {
        "brief": brief,
        "genre": genre,
        "shape": shape,
        "pages": pages,
        "target_minutes": target,
        "cast": cast,
        "assets_block": assets_block,
        # ~190 words per page plus title beats; keeps the token budget ahead of the ask.
        "num_predict": min(8000, pages * 420 + 800),
    }
    return prompt, info


def _clean_generated_screenplay(text):
    """Strip fences and any chatty preamble so the screenplay parser starts clean."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in raw.split("\n")]
    lines = [line for line in lines if not _GENERATED_SCREENPLAY_FENCE_RE.match(line.strip())]
    first = next((i for i, line in enumerate(lines) if _SCENE_HEADING_RE.match(line.strip())), None)
    if first:
        dropped = [line for line in lines[:first] if line.strip()]
        if dropped:
            print(f"     [Random Screenplay] Dropped {len(dropped)} line(s) of preamble before the first scene heading.")
        lines = lines[first:]
    # Models often close with a friendly line; the screenplay itself ends at FADE OUT.
    last = next((i for i in range(len(lines) - 1, -1, -1) if _FADE_OUT_RE.match(lines[i].strip())), None)
    if last is not None:
        trailing = [line for line in lines[last + 1:] if line.strip()]
        if trailing:
            print(f"     [Random Screenplay] Dropped {len(trailing)} line(s) after FADE OUT.")
        lines = lines[:last + 1]
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(lines).strip("\n"))
    return out



def _script_override_mode(value):
    """Normalise script_override_mode; a legacy boolean maps to text/off."""
    if isinstance(value, bool):
        return "text" if value else "off"
    mode = str(value or "off").strip().lower()
    if mode not in _SCRIPT_OVERRIDE_MODES:
        raise ValueError("script_override_mode must be off, story, text, or audio")
    return mode


def _transcript_model_name():
    requested = os.environ.get("TRX_ASR_MODEL", "").strip()
    if requested:
        return requested
    cache = os.path.join(os.path.expanduser("~"), ".cache", "whisper")
    for name in _TRANSCRIPT_MODEL_ORDER:
        if os.path.isfile(os.path.join(cache, name + ".pt")):
            return name
    return "base"


def _transcript_device():
    requested = os.environ.get("TRX_ASR_DEVICE", "").strip()
    if requested:
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _audio_to_asr_samples(audio):
    """ComfyUI AUDIO -> mono float32 samples at 16 kHz, the rate Whisper expects."""
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        raise ValueError("script_override_audio must be a ComfyUI AUDIO input")
    import torch
    waveform = audio["waveform"]
    if not isinstance(waveform, torch.Tensor):
        waveform = torch.as_tensor(waveform)
    waveform = waveform.detach().float().cpu().contiguous()
    mono = waveform if waveform.ndim == 1 else waveform.reshape(-1, waveform.shape[-1]).mean(dim=0)
    sample_rate = int(audio.get("sample_rate") or 0)
    if sample_rate and sample_rate != 16000:
        import librosa
        mono = torch.from_numpy(librosa.resample(mono.numpy(), orig_sr=sample_rate, target_sr=16000))
    return mono.contiguous().numpy().astype("float32")


def _visible_transcript_text(raw):
    """Segment text with sound tags and the sung marker removed, or "" when nothing is left."""
    return _collapse(_TRANSCRIPT_SOUND_TAG_RE.sub(" ", str(raw or "")).replace("\u266a", " ")).strip()


def _whisper_segments(result):
    """Whisper's raw result -> the timed {start, end, text} records the node works with."""
    return [
        {"start": float(segment.get("start") or 0.0),
         "end": float(segment.get("end") or 0.0),
         "text": str(segment.get("text") or "")}
        for segment in (result.get("segments") or [])
    ]


def _recover_lead_in(model, samples, segments, fp16):
    """Decode the audio before the first detected line again, looking for lines Whisper dropped.

    Whisper discards windows it rates as no-speech or low-confidence, and the first phrase of a
    song over a loud intro is exactly that kind of window, so the opening lines of a track go
    missing. The leading slice is decoded with those gates off, then each recovered line is kept
    only if the decoder itself was confident and did not loop, so real lines come back without
    inventing lyrics for a silent or purely instrumental intro.
    """
    import numpy as np

    lead_end = float(segments[0]["start"]) if segments else float(len(samples)) / _TRANSCRIPT_SAMPLE_RATE
    if lead_end < _TRANSCRIPT_LEAD_RECOVERY_SECONDS:
        return []
    clip = samples[:max(1, int(lead_end * _TRANSCRIPT_SAMPLE_RATE))]
    clip_rms = float(np.sqrt(np.mean(np.square(clip, dtype=np.float64))))
    whole_rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) or 1.0
    if clip_rms < max(_TRANSCRIPT_SILENCE_RMS, 0.1 * whole_rms):
        print("[ScreenplayFormatter] Audio opens with silence; nothing precedes the first line.")
        return []
    print(f"[ScreenplayFormatter] Re-decoding the first {lead_end:.1f}s of audio for dropped opening lines...")
    result = model.transcribe(
        clip, task="transcribe", verbose=False, fp16=fp16,
        condition_on_previous_text=False,
        no_speech_threshold=1.0, logprob_threshold=-2.0,
    )
    recovered = []
    for segment in result.get("segments") or []:
        if not _visible_transcript_text(segment.get("text")):
            continue
        if float(segment.get("avg_logprob") or 0.0) < _TRANSCRIPT_RECOVERY_MIN_LOGPROB:
            continue
        if float(segment.get("compression_ratio") or 1.0) >= _TRANSCRIPT_RECOVERY_MAX_COMPRESSION:
            continue
        recovered.append({"start": float(segment.get("start") or 0.0),
                          "end": float(segment.get("end") or 0.0),
                          "text": str(segment.get("text") or "")})
    if recovered:
        print(f"[ScreenplayFormatter] Recovered {len(recovered)} opening segment(s) the first pass dropped.")
    else:
        print("[ScreenplayFormatter] The opening audio held no extra words to recover.")
    return recovered


def _transcribe_audio(audio, model_name=None):
    """Whisper-transcribe a ComfyUI AUDIO input into timed segments plus the clip's real duration."""
    samples = _audio_to_asr_samples(audio)
    if samples.size == 0:
        raise ValueError(
            "script_override_audio is silent; connect an audio track with speech or lyrics"
        )
    try:
        import whisper
    except ImportError as error:
        raise RuntimeError(
            "script_override_audio needs the openai-whisper package in ComfyUI's python; "
            "install it with pip install openai-whisper in ComfyUI_windows_portable\\\\python_embeded"
        ) from error
    name = model_name or _transcript_model_name()
    device = _transcript_device()
    duration = float(samples.size) / _TRANSCRIPT_SAMPLE_RATE
    print(f"[ScreenplayFormatter] Transcribing speech/lyrics with Whisper '{name}' on {device}...")
    model = whisper.load_model(name, device=device)
    fp16 = device.startswith("cuda")
    try:
        result = model.transcribe(
            samples, task="transcribe", verbose=False, fp16=fp16,
            condition_on_previous_text=False,
            no_speech_threshold=_TRANSCRIPT_NO_SPEECH_THRESHOLD,
        )
        segments = _recover_lead_in(model, samples, _whisper_segments(result), fp16) + _whisper_segments(result)
    finally:
        del model
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    print(f"[ScreenplayFormatter] Whisper returned {len(segments)} timed segment(s) over {duration:.2f}s of audio.")
    return {"segments": segments, "duration": duration}


def _transcript_groups(segments, spoken_cue="SPEAKER", lyric_cue="SINGER", gap=_UTTERANCE_GAP_SECONDS):
    """Whisper segments -> cue groups of individually timed lines, speech and song kept apart.

    Speech becomes a CHARACTER cue plus DIALOGUE lines; lines Whisper marks as sung (`\u266a`,
    `(singing)`, a music tag) get their own cue so the sung part stays distinct. Whisper does not
    diarise voices, so every speaker shares one cue instead of inventing names the character
    pipeline would then treat as real people.
    """
    groups = []
    current = None
    for segment in segments:
        raw = str(segment.get("text") or "")
        text = _visible_transcript_text(raw)
        if not text:
            current = None
            continue
        tags = " ".join(_TRANSCRIPT_SOUND_TAG_RE.findall(raw)).lower()
        sung = "\u266a" in raw or "singing" in tags or "music" in tags
        cue = lyric_cue if sung else spoken_cue
        start = float(segment.get("start") or 0.0)
        end = float(segment.get("end") or start)
        if current is None or current["cue"] != cue or start - current["end"] > gap:
            current = {"cue": cue, "lines": [], "end": start}
            groups.append(current)
        current["lines"].append({"text": text, "start": start, "end": end})
        current["end"] = end
    return groups


def _groups_to_screenplay(groups):
    """Cue groups -> screenplay text the STEP 1 parser understands."""
    return "\n\n".join(
        "\n".join([group["cue"]] + [line["text"] for line in group["lines"]])
        for group in groups if group["lines"]
    )


def _transcript_to_screenplay(segments, spoken_cue="SPEAKER", lyric_cue="SINGER",
                              gap=_UTTERANCE_GAP_SECONDS):
    """Turn Whisper segments into screenplay text the STEP 1 parser understands."""
    return _groups_to_screenplay(_transcript_groups(segments, spoken_cue, lyric_cue, gap))


def _audio_timeline(groups, duration):
    """Lay the transcript out over the real audio length, gap by gap.

    Every group of lines becomes one timed item, and any stretch without words that is long
    enough to read as an intro, break or outro becomes an instrumental item of its own, so the
    whole timeline covers the audio from 0.0 to its exact duration with no holes.
    """
    duration = max(0.0, float(duration))
    items = []
    cursor = 0.0
    for group in groups:
        first = float(group["lines"][0]["start"]) if group["lines"] else cursor
        start = min(max(cursor, first), duration)
        end = min(max(start, float(group["end"])), duration)
        if start - cursor >= _TRANSCRIPT_INSTRUMENTAL_MIN_SECONDS:
            items.append({"kind": "instrumental", "cue": "", "start": cursor, "end": start, "lines": []})
        else:
            start = cursor
        if end > start:
            items.append({"kind": "dialogue", "cue": group["cue"], "start": start, "end": end,
                          "lines": list(group["lines"])})
            cursor = end
    if duration - cursor >= _TRANSCRIPT_INSTRUMENTAL_MIN_SECONDS:
        items.append({"kind": "instrumental", "cue": "", "start": cursor, "end": duration, "lines": []})
    elif items and duration > items[-1]["end"]:
        items[-1]["end"] = duration
    return _split_long_timeline_items(items)


def _split_long_timeline_items(items, max_seconds=_TIMELINE_MAX_SHOT_SECONDS):
    """Split single items longer than one shot may run, keeping the timeline contiguous.

    A long sung run is cut on its own line times; an instrumental stretch is cut into even
    chunks, so one item never forces an over-long shot in the shot list.
    """
    split = []
    for item in items:
        span = float(item["end"]) - float(item["start"])
        if span <= max_seconds:
            split.append(item)
            continue
        chunks = max(2, int(math.ceil(span / float(max_seconds))))
        step = span / chunks
        if item["kind"] != "dialogue":
            for index in range(chunks):
                start = float(item["start"]) + step * index
                end = float(item["end"]) if index == chunks - 1 else start + step
                split.append({"kind": item["kind"], "cue": item["cue"], "start": start, "end": end, "lines": []})
            continue
        buckets = [[] for _ in range(chunks)]
        for line in item["lines"]:
            index = int((float(line["start"]) - float(item["start"])) // step)
            buckets[min(chunks - 1, max(0, index))].append(line)
        start = float(item["start"])
        for index, lines in enumerate(buckets):
            end = float(item["end"]) if index == chunks - 1 else float(item["start"]) + step * (index + 1)
            if not lines:
                start = end
                continue
            split.append({"kind": "dialogue", "cue": item["cue"], "start": start, "end": end, "lines": lines})
            start = end
    return split


def _timeline_lengths(items, duration):
    """Whole-second shot lengths that add up to the audio's real length.

    Each shot starts from its own span rounded to the nearest second (never below the node's
    minimum), then the total is nudged onto the audio duration by handing the leftover seconds
    to the shots whose span was rounded down hardest.
    """
    spans = [max(0.0, float(item["end"]) - float(item["start"])) for item in items]
    lengths = [max(MIN_SHOT_SECONDS, int(round(span))) for span in spans]
    target = max(MIN_SHOT_SECONDS, int(round(float(duration))))
    guard = 0
    while lengths and sum(lengths) < target and guard < 1000:
        index = max(range(len(lengths)), key=lambda i: spans[i] - lengths[i])
        lengths[index] += 1
        guard += 1
    while lengths and sum(lengths) > target and guard < 1000:
        longer = [i for i, value in enumerate(lengths) if value > MIN_SHOT_SECONDS]
        if not longer:
            break
        index = max(longer, key=lambda i: lengths[i] - spans[i])
        lengths[index] -= 1
        guard += 1
    short = [value for value in lengths if value < MIN_H3_SHOT_SECONDS]
    if short:
        print(
            f"[ScreenplayFormatter] {len(short)} shot(s) come out at "
            f"{min(short)}s to stay in sync with the audio. MiniMax H3 was trained on shots "
            f"of roughly 5.2-15.1s, so anything under {MIN_H3_SHOT_SECONDS}s renders outside "
            "its range, which is where faces, hands and acting break down first."
        )
    return lengths

def _check_processing_interrupted():
    """Raise ComfyUI's interrupt exception at a cooperative cancellation point."""
    try:
        import comfy.model_management as model_management
    except ImportError:
        return
    model_management.throw_exception_if_processing_interrupted()


def _is_processing_interrupted(error):
    try:
        import comfy.model_management as model_management
    except ImportError:
        return False
    interrupt_type = getattr(model_management, "InterruptProcessingException", None)
    return isinstance(interrupt_type, type) and isinstance(error, interrupt_type)


def _prepare_prompt_server_for_text_generation():
    """Give ComfyUI's progress hook the field it reads, when the build has none.

    A Local: text model generates from a route, outside a prompt. ComfyUI's
    progress hook sends each update through ``PromptServer`` and falls back to
    ``last_prompt_id`` when an update carries none. Some builds only set that
    field when a prompt starts, so the first generation after a restart failed
    with ``'PromptServer' object has no attribute 'last_prompt_id'``. None is
    the value ComfyUI itself uses outside a prompt.
    """
    try:
        import server
    except ImportError:
        return
    instance = getattr(getattr(server, "PromptServer", None), "instance", None)
    if instance is None or hasattr(instance, "last_prompt_id"):
        return
    try:
        instance.last_prompt_id = None
    except Exception:
        pass


def _release_comfyui_cached_memory():
    """Clear unused allocator cache only; do not unload models owned by other nodes."""
    try:
        import comfy.model_management as model_management
    except ImportError:
        return
    empty_cache = getattr(model_management, "soft_empty_cache", None)
    if callable(empty_cache):
        try:
            empty_cache()
            print("🧹 [ScreenplayFormatter] Released unused ComfyUI GPU allocator cache.")
        except Exception as error:
            print(f"⚠️ [ScreenplayFormatter] Could not release ComfyUI GPU allocator cache: {error}")


def _stream_ollama_request(req, timeout, response_queue, response_holder, cancelled):
    """Read Ollama's NDJSON stream in a worker so the node can poll Stop promptly."""
    pieces, thinking_pieces, metadata = [], [], {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            response_holder.append(response)
            for raw_line in response:
                if cancelled.is_set():
                    return
                line = raw_line.strip()
                if not line:
                    continue
                item = json.loads(line.decode("utf-8"))
                if item.get("error"):
                    raise RuntimeError(str(item["error"]))
                if item.get("response"):
                    pieces.append(str(item["response"]))
                if item.get("thinking"):
                    thinking_pieces.append(str(item["thinking"]))
                if item.get("done"):
                    metadata = {key: item[key] for key in ("done_reason", "eval_count") if key in item}
                    break
        response_queue.put(("response", {
            "response": "".join(pieces), "thinking_chars": sum(map(len, thinking_pieces)), **metadata,
        }))
    except BaseException as error:
        if not cancelled.is_set():
            response_queue.put(("error", error))


KIND_CHARACTER = "character"
KIND_PROP = "prop"
KIND_LOCATION = "location"
KIND_ORDER = {KIND_CHARACTER: 0, KIND_PROP: 1, KIND_LOCATION: 2}

MIN_SHOT_SECONDS = 3
# MiniMax H3's own tooltip documents a trained range of about 124-362 frames, and 124
# frames is ~5.2s. A shorter shot therefore renders outside the range the model was
# trained on, which is exactly where limbs, faces and acting fall apart.
MIN_H3_SHOT_SECONDS = 5
WORDS_PER_PAGE = 250
SECONDS_PER_PAGE = 60
SCREENPLAY_PAGE_LINES = 55
SCREENPLAY_LINE_WIDTH = 60
STORY_BEAT_BATCH_SIZE = 20
MAX_REF_IMAGES = 9999
# The H3 conditioner exposes four autogrow reference-video slots, so the screenwriter
# must warn at the same limit instead of at three.
MAX_REF_VIDEOS = 4

# Every character and prop reference plate is shot on the same seamless mid-grey sweep, so
# plates made for different characters and props stay interchangeable. 18% reflectance grey
# separates both light and dark subjects: pure white clips light garments and light props,
# black crushes dark hair and shadow detail, and any chroma-key colour spills onto skin.
PLATE_BACKDROP = ("a seamless mid-grey studio backdrop (18% reflectance neutral grey, no gradient, "
                  "no vignette and no visible horizon line)")

# Shared blocks of the shot list: they ride in every shot of the Film Auteur (H3) node.
SHOT_LIST_STYLE = "A cinematic live-action film with motivated, naturalistic lighting and a controlled color grade."
# Shot audio is diegetic room tone and Foley tied to each shot's own action; the
# shot list pairs it with non_diegetic_music: N/A so the video model does not
# need to invent a score. This quiet fallback is used only when a shot has no
# action from which concrete Foley can be derived.
SHOT_LIST_SOUNDSCAPE = "Diegetic sounds only: quiet room tone."

# Visual style presets for the shot list. Each value is the COMPLETE look wording: it is
# emitted once at the head of integrated_multimodal_description, which the Film Auteur (H3)
# node re-reads for every shot, so one choice styles the whole film. The first entry keeps
# the original sentence so existing workflows render exactly as before.
STYLE_PRESETS = {
    "Cinematic live-action": SHOT_LIST_STYLE,

    "Photorealistic live-action": (
        "Photorealistic live-action footage shot on a full-frame cinema camera with prime "
        "lenses. Skin shows real pores, fine facial hair, tiny blemishes and true subsurface "
        "scattering; fabric shows weave, wear and how it creases on a moving body; sets are "
        "real materials at real scale, with dust, scratches and uneven surfaces. Lighting is "
        "practical and motivated by sources inside the scene, soft-edged, with accurate color "
        "temperature, true skin tones and gentle highlight roll-off under a restrained filmic "
        "grade. Focus falls off with natural bokeh, motion shows true shutter blur, and a fine "
        "organic grain sits under the whole frame. Every shot reads as captured footage of "
        "real people in a real place, not of a rendered or illustrated world. Nothing looks "
        "plastic, painted, cel-shaded, toy-like or computer generated, and no surface is "
        "smooth or synthetic."
    ),

    "3D animated feature (Pixar-style)": (
        "Polished modern 3D computer-animated feature film in the Pixar tradition. Characters "
        "are stylized CG models with appealing rounded proportions, large expressive eyes, "
        "simplified faces and clean silhouettes; skin is smooth and softly shaded with a subtle "
        "warm subsurface glow, hair and fur are groomed clumps rather than strands, and clothing "
        "is simplified cloth with readable folds and a soft matte sheen. Sets and props are "
        "designed, beveled and painted with softly worn edges instead of photographic texture. "
        "Lighting is soft three-point studio lighting shaped for readability: a warm key, cool "
        "bounce fill, glowing practicals, volumetric light shafts and open luminous shadows. "
        "Colors are saturated but harmonious, depth of field is gentle and motivated by scale, "
        "and motion carries squash-and-stretch weight and buoyant timing. The finish is clean CG "
        "with soft bloom and no photographic grain. Nothing looks photographic: no real skin "
        "texture, no live-action footage, no lens dirt or camera shake."
    ),

    "Cardboard cutout animation": (
        "Hand-made cardboard cutout animation. Every character, prop and set element is a flat "
        "layered piece of corrugated cardboard, poster board or painted paper, cut out with "
        "visible scissor or knife edges and slight fibrous tearing, arranged in front of a "
        "painted backdrop as a shallow, distinctly flat diorama. Characters are jointed paper "
        "puppets with visible rivets, brass fasteners or glued tabs at the shoulders, hips and "
        "knees, and every plane shows its material honestly: printed ink, brush strokes, pencil "
        "layout lines, glue shine and worn corners. Lighting is soft, even and frontal like a "
        "tabletop photo shoot, with faint drop shadows and slight paper translucency where a "
        "lamp sits behind the set; colors are matte and chalky with no specular highlights. The "
        "camera stays flat and frontal or gently angled with simple in-plane pans, and motion is "
        "stepped, frame-by-frame paper movement. The finish is crisp with no depth-of-field "
        "blur. Nothing is three-dimensional, photoreal, glossy or smoothly animated: no rendered "
        "volumes, no realistic skin, no photographic texture, no natural camera motion."
    ),

    "Needle-felt stop motion": (
        "A needle-felted stop-motion film. Every character, creature, prop and set is built from "
        "wool roving, needle-felted into soft, fuzzy, slightly lumpy forms with visible fibre "
        "strands, stray flyaway hairs and the faint prick texture of hand-felting. Characters "
        "have small bead or embroidered eyes, stitched seams and simple felt clothing with "
        "visible blanket stitches; sets are felted hills, walls and furniture with the same "
        "fuzzy density and hand-made irregularity. Lighting is a warm, soft tabletop key with "
        "gentle falloff and real contact shadows, as if a small practical set were photographed "
        "frame by frame, and colors are muted dyed-wool tones. The camera is close and intimate "
        "with a macro-like depth of field that keeps the felt fibres soft and tactile, and the "
        "motion is stepped at a handmade cadence with tiny frame-to-frame jitter. A gentle film "
        "grain sits over the image. Nothing is smooth, glossy, metallic, photoreal or "
        "CG-rendered: no plastic surfaces, no real skin, no crisp hard edges, no fluid motion."
    ),

    "Film noir": (
        "Black-and-white film noir photographed on 35mm monochrome stock. The image is grayscale "
        "only, no hue anywhere: silver-gelatin tonality from crushed blacks through blown "
        "highlights, with visible film grain, halation around bright sources and slightly soft "
        "shadow detail. Lighting is hard, single-source chiaroscuro: one key cutting across the "
        "set, deep unlit darkness filling the rest of the frame, hard slatted shadows from "
        "venetian blinds, smoke and rain catching the beam, and glowing practicals that flare "
        "into white. People wear period suits, trench coats, fedoras and gloves; faces are "
        "half-lit, eyes lost in shadow, cigarette smoke curling through the light. Locations are "
        "rain-slicked streets, neon signs reading as pure white glow, cramped offices, stairwells "
        "and diners after midnight. The camera uses wide lenses from low angles, slow pushes and "
        "long shadows. The color palette reference informs only tonal value and contrast, never "
        "hue. Nothing is brightly, evenly or softly lit, and nothing is colorful or modern."
    ),

    "Raw handheld documentary": (
        "Raw handheld documentary footage captured on a small consumer camera or phone. A single "
        "continuous take held at arm's length with visible hand shake, imperfect framing, late "
        "reframes and hunt-for-focus, with the occasional lens flare or smeared lens. Lighting is "
        "whatever exists on location: overcast daylight, fluorescent office tubes, mixed tungsten "
        "and window light, blown highlights and noisy shadows with honest color casts and "
        "drifting auto-white-balance. Everything is unstaged and unglamorous: real people with "
        "unretouched skin, sweat, wrinkles and rumpled everyday clothing, and real rooms with "
        "clutter, cables, scuffed walls and lived-in mess. The image carries visible sensor noise "
        "and compression, slight rolling-shutter wobble, and no grade beyond a flat, slightly "
        "washed-out consumer look. No cinematic lighting, no controlled composition, no stylized "
        "depth of field, no polished grade, and nothing that looks posed, staged or computer "
        "generated."
    ),

    "Hand-drawn 2D anime": (
        "Hand-drawn 2D anime, inked on paper and painted on cels with modern digital "
        "compositing. Characters are drawn with confident clean line work, tapered ink outlines "
        "that vary in weight, large expressive eyes with detailed highlights, simplified noses "
        "and mouths, and hair built from solid shaped clumps with a few accent strands. "
        "Backgrounds are painted in flat-to-soft gouache with strong shape design and a limited, "
        "deliberate palette; effects are drawn rather than simulated: speed lines, impact frames, "
        "sweat drops, dust clouds and stylized glow. Lighting is graphic and chosen, with "
        "cel-shaded shadow shapes, warm highlights and coloured rim light instead of photographic "
        "falloff. The camera favours held drawings, animated pans over painted backgrounds and "
        "snapping key poses on twos and threes. The finish is crisp and ink-clean. Nothing is "
        "3D-rendered, photographic or smoothly interpolated: no real skin, no live-action "
        "lighting, no depth-of-field footage."
    ),

    "90s retro anime": (
        "1990s television anime, as broadcast and later copied. Characters have long-limbed "
        "proportions, sharp angular faces, big reflective eyes and spiky or voluminous hair built "
        "from flat shapes with single-tone shadow blocks. Everything is faded and slightly "
        "off-register: soft line work, a warm yellowed white point, desaturated primaries, dusty "
        "pastel skies with visible painted gradient banding, and constant grain. Backgrounds are "
        "airbrushed and hand-painted with bold perspective; effects are painted, with glowing "
        "energy, star-filter lens flares and the occasional deliberate frame jitter. The image "
        "carries composite softness, a little chromatic fringing and video-era scanline bloom. "
        "Shot language is vintage: slow pans across still art, repeated cels, zoom punches and "
        "simple held action. Nothing looks modern, digital or clean: no crisp vector lines, no "
        "3D rendering, no high dynamic range, no photoreal texture."
    ),

    "Studio Ghibli-inspired hand-painted aesthetics": (
        "Hand-painted 2D animation in the Studio Ghibli tradition: meticulous gouache and "
        "watercolour backgrounds, soft naturalistic clouds, layered foliage and rolling "
        "landscapes painted with visible brush texture and gentle washes, and characters drawn "
        "with warm, simple, rounded line work and expressive open faces. The world feels lived "
        "in: cluttered kitchens, creaking wooden houses, wildflower meadows, wind moving through "
        "tall grass, small everyday objects handled with affection. Lighting is warm, natural and "
        "generous: soft sun through leaves, glowing dust in a shaft of light, gentle bounced "
        "colour in the shadows, and a palette of greens, sky blues, ochre and cream. Motion is "
        "patient and observational, with held wide shots and no hurry. The finish is analogue and "
        "painterly, with subtle grain and slightly soft edges, never cell-shaded gloss. Nothing is "
        "3D-rendered, photographic, neon or graded like a modern blockbuster."
    ),

    "2D cel animation": (
        "Traditional 2D cel animation: characters inked on cels and painted with flat, opaque "
        "gouache, layered over hand-painted backgrounds under a rostrum camera. Shapes are strong "
        "and readable, outlines are consistent and confident, and shading is limited to two tones "
        "with crisp boundaries, never a gradient on the figure. Colours are solid and slightly "
        "uneven where hand-mixed, paint shows faint brush marks and registration holes, and the "
        "cels carry occasional dust, scratches and hairline cel seams. Backgrounds are softer and "
        "more detailed than the character paint, creating the classic depth separation. Effects "
        "are drawn: water, smoke and sparks as shaped animation. Motion is timed on twos, with "
        "squash, snap and holds, and the camera uses straight pans and simple trucks over "
        "artwork. Nothing is 3D, photoreal, motion-blurred or digitally interpolated: no smooth "
        "CG volumetrics, no lens flare, no photographic grain."
    ),

    "Hand-drawn pencil sketches": (
        "Black-and-white hand-drawn pencil animation on paper. Every frame is graphite: searching "
        "construction lines, layered hatching and cross-hatching for shadow, smudged thumb "
        "shading, erased-but-still-visible corrections and a paper tooth that catches the light. "
        "Characters and sets are drawn with lively, imperfect line weight that thickens under "
        "pressure and fades where the hand moved fast. Form is described by line and tonal hatch "
        "rather than flat colour, so the film is monochrome with only the paper's warm off-white. "
        "The frame is a photographed sheet: slightly uneven edges, a faint shadow at the paper "
        "edge, dust and the occasional registration pinhole. Motion is stepped, drawn by hand with "
        "boil and jitter. The colour palette reference informs only tonal value and contrast, never "
        "hue. Nothing is coloured, painted, printed, vector-clean, 3D or photographic: no digital "
        "ink, no smooth interpolation."
    ),

    "16-bit pixel art": (
        "16-bit era pixel art animation, as seen on a 1990s console. Everything is built from a "
        "limited indexed palette of thirty to sixty colours with visible dithering for gradients, "
        "hard pixel stair-steps on every diagonal and outline, and hand-placed single-pixel "
        "highlights. Characters are small sprites with readable silhouettes, short idle loops, "
        "chunky shaded forms and expressive tiny faces; backgrounds are tile-built with parallax "
        "layers, repeating patterns and painted-in-scale pixel detail. Light is flat and graphic, "
        "with hard shadow steps and no smooth falloff; effects are dithered glows, palette-swapped "
        "flashes and screen shake. The image sits on a CRT: soft scanlines, slight colour "
        "bleeding, bloom on bright pixels and a gently curved tube edge. Nothing is "
        "high-resolution, smooth, anti-aliased, 3D or photographic."
    ),

    "Claymation": (
        "Hand-made claymation: every character, creature, prop and set is sculpted from plasticine "
        "and modelling clay, with visible thumbprints, tool gouges, fingerprints, seams and "
        "slightly uneven symmetry. Characters are armatured puppets with soft, lumpy, characterful "
        "forms, painted eyes and hand-cut clothing from cloth or thin clay sheet; sets are "
        "miniature practical builds with clay ground, painted card backdrops and real props at "
        "tabletop scale. Lighting is a warm animated-table key with soft falloff, real contact "
        "shadows and gentle practical accents, and colours are saturated modelling-clay tones with "
        "a waxy sheen. The camera sits close with a macro depth of field that keeps the clay "
        "surface tactile, and motion is animated on twos with hand-manipulated squash, visible "
        "re-posing and tiny surface dents that shift frame to frame. The look is slightly grainy "
        "and imperfect. Nothing is smooth, digital, 3D-rendered or photographic: no CG surfaces, "
        "no real skin, no fluid motion."
    ),

    "Watercolour storybook illustration": (
        "Hand-painted watercolour illustration brought to life. Washes of transparent pigment "
        "bleed and pool on cold-pressed paper, with soft wet-on-wet edges, visible brush strokes, "
        "blooms where the water dried unevenly, and a paper grain showing through every colour. "
        "Line work is loose ink or soft pencil, slightly wobbly and hand-wrought, sometimes lost "
        "under a wash. Characters are gentle and simplified, described by shape and wash rather "
        "than anatomy; the palette is limited and luminous, with indigo, ochre, rose and moss "
        "green, and white paper doing the work of highlights. Lighting is soft and diffused, with "
        "colour bleeding into shadow and no hard specular. Motion is soft and slightly drifting, "
        "like a painted page turning. Nothing is crisp, glossy, digitally rendered or "
        "photographic: no airbrushed gradients, no vector edges, no lens effects."
    ),

    "Comic book ink and halftone": (
        "Bold comic-book illustration in ink and halftone, as printed on newsprint. Everything is "
        "defined by heavy black ink: confident contour lines that swell and taper, deep solid "
        "blacks in shadow, spot blacks for drama, and mechanical Ben-Day dot or crosshatch tone "
        "for midtones. Colour is flat and limited, printed slightly off-register so edges show a "
        "thin magenta or cyan fringe, with paper grain and a faint dot screen visible across the "
        "image. The composition is graphic and poster-like, with strong diagonal staging and "
        "silhouetted foreground elements, and impact speed lines or radiating action lines are "
        "allowed inside the shot. Lighting is graphic rather than physical: pure black shadow "
        "shapes, flat tone and hard rim lines. Nothing is painterly, smooth, photographic or 3D: "
        "no soft gradients, no realistic skin, no depth-of-field blur."
    ),

    "16mm film": (
        "Shot on 16mm colour reversal film with a vintage cine lens. The frame has coarse, organic "
        "grain that shifts every frame, fine vertical scratches, dust specks and the occasional "
        "hair in the gate, plus soft corner falloff, mild chromatic fringing and a slight gate "
        "weave. Colour is warm and slightly faded: milky blacks, creamy highlights, muted greens "
        "and ochres, and a gentle cyan cast in the shadows. Contrast is modest, with halation "
        "blooming from bright windows and lamps, and focus is soft by modern standards with busy "
        "but readable bokeh. Movements are small and imperfect, handheld or on a lightweight "
        "tripod with a little drift, and the whole image breathes like projected film. Nothing is "
        "crisp, clean, digitally sharpened or modern: no 4K clarity, no HDR, no digital grade, no "
        "computer-generated elements."
    ),

    "Vintage 8mm home movie footage": (
        "Vintage 8mm home-movie footage, shot by an amateur on a wind-up camera. The image is "
        "small-gauge and soft: heavy grain, dust, scratches, hair and emulsion blotches, an "
        "unstable frame with gate weave and occasional exposure flicker, and colours that are "
        "washed, warm and unstable, magenta drifting toward yellow-green. Focus drifts and hunts, "
        "the lens vignettes in the corners, and highlights blow into soft halos while shadows "
        "block up into murk. Motion is jumpy at a low frame rate with handheld sway, late framing "
        "and the camera briefly losing its subject. Everything looks unstaged and ordinary: a "
        "family in the yard, a street, a holiday, lit only by whatever daylight existed. Nothing "
        "is sharp, stable, saturated or cinematic: no modern grade, no digital clarity, no "
        "professional lighting, no 3D elements."
    ),

    "VHS tape analog aesthetics": (
        "Analogue VHS tape on a worn consumer camcorder. The picture is 4:3, low-resolution and "
        "soft, with chroma smearing and colour bleeding past edges, ghosting behind movement, "
        "tracking noise and dropouts, head-switching wobble at the bottom of the frame, and "
        "washed-out whites that clip early. Colours are oversaturated and shifted, hot reds, "
        "greenish midtones and muddy shadows, with visible video noise in the darks and banded "
        "gradients. Focus is shallow in the wrong way and autofocus hunts; the lens has slight "
        "barrel distortion and flare ghosts from any light source. Movement is handheld with "
        "awkward zooms, and a timestamp overlay sits in a corner. Static, colour bars and tape "
        "warble break in occasionally. Nothing is crisp, colour-accurate, stabilized or "
        "high-definition: no 4K detail, no clean digital grade, no fine film grain."
    ),

    "CCTV fisheye and security corridor footage": (
        "Security-camera footage from a ceiling-mounted wide-angle camera. The lens is fisheye "
        "with heavy barrel distortion, bending doorways, walls and anyone near the edges into a "
        "curve; the frame looks steeply down a corridor, stairwell or car park. The image is "
        "small-sensor and noisy: crushed shadows, blown fluorescent highlights, colour that is "
        "either grey-green or sickly sodium, and rolling flicker from mismatched lighting. Detail "
        "is smeared by compression and motion blur, faces are small and indistinct, and infrared "
        "mode turns everything grayscale with glowing eyes and hard light falloff. The camera is "
        "locked off with only the occasional slow sweep, and the shot runs long, unbroken and "
        "indifferent to drama. Timestamp and camera-ID text sit over the image. The colour palette "
        "reference informs only tonal value, never hue. Nothing is beautifully lit, composed, "
        "shallow-depth-of-field or cinematic: no film grain, no dramatic grading, no camera moves "
        "beyond the mounted sweep."
    ),

    "1980s Dark Fantasy": (
        "1980s dark fantasy cinema: matte paintings, optical composites and practical effects "
        "photographed on 35mm through a slightly foggy vintage lens. The world is shadowy and "
        "mythic, with torch-lit crypts, mist-filled forests of twisted roots, crumbling stone "
        "halls, storm skies and glowing runes, all built from painted backdrops, miniatures, smoke "
        "and coloured gels rather than digital sets. Characters wear hand-made armour, heavy furs "
        "and worn leather, with unearthly skin tones lit by firelight from below; creatures are "
        "rubber, latex and stop-motion puppets, visibly physical and textured. Lighting is "
        "high-contrast and theatrical: hard shafts through smoke, deep blue nights, orange torch "
        "pools and a sickly green necromantic glow. The image carries visible grain, optical glow "
        "and slight softness, and effects have a hand-drawn or hand-animated quality. Nothing is "
        "clean, modern, photoreal or computer-generated: no glossy CGI, no HDR clarity, no "
        "contemporary colour grade."
    ),
}
# --- catalogue additions ------------------------------------------------------
# The wider look list, merged in. Near-identical names were folded into a single entry
# instead of shipping twice: paper cutout / papercraft / quilling under the cardboard
# entry, plasticine under claymation, neo-noir under film noir, and so on. Where an entry
# absorbed a name, it carries one sentence pointing at it (see _STYLE_PRESET_NOTES) so a
# user searching for the old label still finds where it went.
STYLE_PRESET_ADDITIONS = {
    "Abstract animation": (
        "Non-representational abstract animation: shapes, lines and colour fields moving in graphic "
        "rhythm, with no figures, sets or recognisable objects. Forms are geometric or hand-drawn and "
        "the frame is a flat graphic field, not a photographed space, with motion organised by "
        "repetition and transformation."
    ),

    "Abstract expressionism": (
        "Abstract expressionist painting in motion: sweeping gestural brushwork, drips, spatter and "
        "thick impasto in bold non-naturalistic colour. The frame is a large painted canvas "
        "photographed flat, composed all-over rather than centred, with no representation beyond "
        "suggestion."
    ),

    "Afrofuturism": (
        "Afrofuturist visual language: African pattern, textile and architecture fused with advanced "
        "technology, ornate metallurgy and celestial imagery. Palettes are earth pigment, gold and deep "
        "indigo against luminous screens, and costumes, hair and sets carry hand-crafted geometry and "
        "ancestral symbolism in a technologically advanced world that is unmistakably of the continent."
    ),

    "Anamorphic flare aesthetic": (
        "Cinematic anamorphic photography: wide framing, oval bokeh, horizontal blue streak flares "
        "across bright sources, and gentle edge distortion with soft focus at the sides. Skin is warm, "
        "blacks are lifted and slightly milky, and the mood is glossy and nocturnal."
    ),

    "Art Deco": (
        "Art Deco design language: symmetrical geometry, stepped ziggurat forms, sunbursts, chevrons "
        "and sleek streamline curves in gold, lacquer black, cream and jade. Everything is polished, "
        "lacquered and architectural, with strong verticals and machine-age elegance."
    ),

    "Art Nouveau": (
        "Art Nouveau: flowing organic line work, whiplash curves, botanical scrollwork and sinuous "
        "borders in muted green, gold, lilac and dusty rose. Figures are elongated and decorative, the "
        "frame is ornamented like a poster or a stained-glass panel, and everything is hand-drawn and "
        "hand-printed."
    ),

    "Atomic age retrofuturism": (
        "1950s atomic-age retrofuturism: raygun-gothic rockets, finned cars, chrome and Formica, bubble "
        "domes and starburst motifs in mint, coral, mustard and teal. Sets are optimistic mid-century "
        "futurism built from painted plywood and polished metal, lit brightly and evenly."
    ),

    "Baroque and Rococo": (
        "Baroque and Rococo painting brought to life: theatrical chiaroscuro, gilt ornament, heavy "
        "drapery, swirling cloudscapes and ornate pastel rocaille. Light falls in dramatic shafts "
        "through dust, and the frame is dense, opulent and painterly, like an old-master canvas."
    ),

    "Biopunk": (
        "Biopunk: technology grown rather than built, with wet translucent membranes, grafted limbs, "
        "cultured tissue, glowing fluids and lab-grown architecture. Surfaces are moist, veined and "
        "faintly pulsing, colours are clinical white and sickly amber-green, and light comes from the "
        "living material itself."
    ),

    "Black-and-white high contrast": (
        "Monochrome high-contrast photography: pure blacks and blown whites with little midtone, "
        "hard-edged shadows and graphic silhouettes. Everything is grayscale with no hue, and the image "
        "is stark, clean and poster-like."
    ),

    "Bleach bypass": (
        "Bleach-bypass photochemical look: desaturated colour with crushed silvered blacks, blown "
        "metallic highlights and harsh contrast. Skin goes waxy and pale, highlights bloom, grain is "
        "coarse, and the mood is grim and abrasive."
    ),

    "Brutalism": (
        "Brutalist architecture and design: raw board-marked concrete, heavy cantilevered masses, "
        "repeating modular bays and hard geometric shadow. The palette is grey concrete against flat "
        "sky, the light is hard daylight, and everything is monumental, unadorned and institutional."
    ),

    "Camp and kitsch": (
        "Camp, kitsch and deliberate bad taste: garish saturated colour, glitter, leopard print, "
        "oversized props, plastic flowers and theatrical over-decoration. Everything is performed with a "
        "wink, lighting is flat and bright, and the palette clashes on purpose."
    ),

    "Caricature": (
        "Caricature: faces and bodies exaggerated to a comic extreme, with oversized noses, chins and "
        "hands while the likeness stays recognisable. Line work is loose and confident, colour is flat "
        "cartoon paint, and the drawing is expressive rather than realistic."
    ),

    "Cel shading (toon shading)": (
        "Cel-shaded 3D rendering with toon shading: smooth 3D forms lit into two or three flat bands, "
        "bold ink outlines, hard specular dots and no gradient shading. The result looks like a 3D model "
        "drawn as a cartoon, with clean silhouettes and crisp edges."
    ),

    "Chiaroscuro": (
        "Chiaroscuro lighting: a single hard source carving figures out of near-total darkness, with "
        "deep pooled shadow, glowing edges and dramatic tonal modelling. Most of the frame is black, "
        "faces emerge half-lit, and the palette is limited to warm light and cool dark."
    ),

    "Chibi and kawaii": (
        "Chibi and kawaii character design: oversized heads, tiny bodies, huge sparkling eyes, rounded "
        "stubby limbs and simplified features in soft pastel candy colours. Everything is cute, glossy "
        "and toy-like, with bouncy exaggerated motion."
    ),

    "Clay painting animation": (
        "Clay painting animation: coloured clay pressed and smeared directly onto glass under a rostrum "
        "camera and moved frame by frame with fingers and tools. The image is thick, textured and "
        "impasto-like, with visible ridges, mixing and fingerprints."
    ),

    "Collage and mixed media animation": (
        "Hand-made collage and mixed media animation: cut photographs, newsprint, fabric, thread and "
        "painted paper assembled into layered frames, with visible tears, tape and glue. Textures are "
        "mismatched on purpose and the cut edges are part of the style."
    ),

    "Color bleed aesthetic": (
        "Colour-bleed aesthetic: pigment and light channels smearing past their edges, neon hues "
        "blooming into one another, chroma noise and misregistration. The image looks over-saturated and "
        "slightly broken, like a damaged print or a mistuned display."
    ),

    "Constructivist and Bauhaus graphics": (
        "Constructivist, Bauhaus, De Stijl and modernist graphic design in motion: bold diagonals, "
        "red-black-and-cream geometry, heavy sans-serif type, photomontage and industrial repetition. "
        "Compositions are asymmetrical and poster-like, built from flat shapes over a visible grid."
    ),

    "Cross-processing": (
        "Cross-processed film look: shifted colour where highlights go cyan-green and shadows go "
        "yellow-magenta, crushed contrast, blocked-up shadows and vivid skin. The grade is chemically "
        "wrong on purpose, with heavy grain and blown highlights."
    ),

    "Cubism": (
        "Cubist image-making: objects and faces broken into faceted planes and shown from several angles "
        "at once, in muted ochre, grey, olive and umber. Forms are angular and overlapping, with visible "
        "brush structure and no single-point perspective."
    ),

    "Cyanotype look": (
        "Cyanotype print look: Prussian blue and white only, with brush-coated borders, paper texture, "
        "sun-bleached unevenness and soft contact-print detail. The image reads as an early photographic "
        "blueprint."
    ),
    "Cyberpunk": (
        "Cyberpunk: rain-slick neon streets, layered holographic advertising, grimy technology and a "
        "dense vertical city in magenta, cyan and sodium orange against black. Everything is wet, "
        "reflective and lit by signage, with smoke, steam and visible cabling."
    ),

    "Dadaism": (
        "Dadaist collage and nonsense: absurd juxtapositions, readymade objects, cut-up type, scribbled "
        "annotation and deliberately incoherent assembly. The frame is rough, printed and hand-altered, "
        "and meaning is refused on purpose."
    ),

    "Daguerreotype aesthetic": (
        "Daguerreotype look: a silvered one-of-a-kind plate, soft and slightly hazy, with cool "
        "grey-brown tonality, vignetted edges, mirror-like sheen and fine surface scratches. Detail is "
        "delicate and the image feels antique and fragile."
    ),

    "Day-for-night": (
        "Day-for-night photography: bright daylight underexposed and blue-graded to read as moonlight, "
        "with hard sun shadows that betray the sun, glowing skies and crushed shadow detail. The effect "
        "is deliberately artificial, like a studio-era night scene."
    ),

    "Dieselpunk and decopunk": (
        "Dieselpunk and decopunk retro-technology: riveted steel, art-deco chrome, airship hulls, "
        "analogue dials and smoking industrial machinery. Palettes are gunmetal, brass, oxblood and "
        "cream, with haze, soot and hard practical light."
    ),

    "Direct-on-film animation": (
        "Direct-on-film animation: imagery painted, scratched and drawn straight onto clear or black "
        "film leader, so every frame is a hand-made mark. Colours are dye-bright, registration wobbles, "
        "and scratches and dust are part of the image."
    ),

    "Dry media animation (chalk, charcoal, crayon, pastel)": (
        "Dry-media animation drawn in chalk, charcoal, crayon and pastel on textured paper or board. "
        "Strokes are grainy and broken, colour is smudged and powdery, the paper tooth shows through, "
        "and every frame carries hand-drawn dust and correction."
    ),

    "Duotone": (
        "Duotone printing: the whole image reduced to two inks, a dark tone and one accent, with hard "
        "dot structure, limited tonal steps and visible overprint. Nothing is full colour and the "
        "contrast is graphic."
    ),

    "Dutch Golden Age aesthetic": (
        "Dutch Golden Age painting: warm interior light from a single window, deep brown shadow, rich "
        "textiles, pewter and bread on a laid table, and quiet domestic stillness. The palette is umber, "
        "ochre and lead white, painted with visible glazing."
    ),

    "Expressionism": (
        "Expressionist image-making: distorted perspective, jagged angular forms, violent brushwork and "
        "emotionally heightened colour. German expressionist sets are painted and skewed, later and "
        "neo-expressionist variants push crude figuration, and nothing is naturalistic or calm."
    ),

    "Fauvism": (
        "Fauvism: wild non-naturalistic colour laid in flat, energetic strokes, with red skies, green "
        "faces and violet shadow. Drawing is loose and simplified, and colour carries the emotion "
        "instead of describing the object."
    ),

    "Found object animation": (
        "Found-object and trash-art animation: discarded packaging, bottle caps, broken toys and scrap "
        "assembled into characters and sets and photographed frame by frame. Everything shows its wear "
        "and the construction is visibly improvised."
    ),

    "French New Wave": (
        "French New Wave: handheld spontaneity, jump cuts, natural location light, direct-to-camera "
        "address and loose, conversational framing. The image is grainy and unpolished, with real "
        "streets, real rooms and an improvised energy."
    ),

    "Futurism": (
        "Futurist art in motion: fractured planes of speed, repeating diagonals, machinery and crowd "
        "forms multiplied into dynamic vectors. The palette is metallic and hot, and composition is "
        "built to imply acceleration."
    ),

    "Giallo": (
        "Giallo: saturated 1970s Italian horror styling, with lurid red blood, blue and green gel "
        "lighting, glossy leather gloves, razor blades and baroque murder set-pieces. Lenses are wide "
        "and roaming, and the staging is theatrical."
    ),

    "Glitch art": (
        "Glitch art: datamoshed blocks, pixel sorting, scanline tears, chromatic separation and "
        "corrupted compression artefacts. The image breaks in bands and tiles, with hard digital colour "
        "and no filmic softness."
    ),

    "Gothic horror": (
        "Gothic horror and Victorian gothic: candlelit stone corridors, fog, ironwork, velvet and decay, "
        "with pale faces and heavy shadow. Palettes are desaturated blue-grey, oxblood and candle amber, "
        "and the atmosphere is oppressive and antique."
    ),

    "Gouache animation": (
        "Gouache animation: opaque matte paint applied in flat, layered shapes with visible brush edges, "
        "chalky colour and soft paper texture. Tones are mixed by hand, edges are slightly uneven, and "
        "the image is dense and decorative."
    ),

    "Grindhouse": (
        "Grindhouse exploitation print: scratched, spliced and faded 35mm with heavy grain, missing "
        "frames, colour flicker, dirt and a muddy dupey grade. The image looks projected many times and "
        "badly stored."
    ),

    "Grisaille": (
        "Grisaille: the entire image painted in monochrome grey to simulate carved stone relief. Values "
        "are built in flat bands of grey with crisp edges, and the palette has no hue at all."
    ),

    "High-key lighting": (
        "High-key lighting: bright, even, shadowless illumination against a white or pastel background, "
        "with minimal contrast and clean soft edges. Everything is open and cheerful, with no deep "
        "blacks."
    ),

    "Holga and Lomo toy-camera look": (
        "Toy-camera photography from a Holga or Lomo: plastic-lens softness, heavy vignetting, light "
        "leaks, colour shifts and blurry corners. Focus is approximate, the frame carries sprocket bleed, "
        "and the imperfections are the point."
    ),

    "Impressionism": (
        "Impressionist painting: broken colour, visible dabs of paint, shimmering light and softened "
        "form, with no hard outlines. Palettes are high-key blue, lilac, green and cream, and the "
        "subject dissolves into atmosphere."
    ),

    "Ink wash (sumi-e) and dry brush": (
        "Sumi-e ink wash and dry-brush painting: black ink on absorbent paper, bold varied strokes, wet "
        "bleeding washes, dry scratchy texture and large areas of empty paper. Colour, when it appears, "
        "is a single muted accent."
    ),

    "Japanese ukiyo-e": (
        "Ukiyo-e woodblock print: flat colour areas, crisp keyblock outlines, visible paper grain and "
        "bokashi gradient skies, with stylised waves, clouds and figures. The palette is indigo, "
        "vermilion, ochre and off-white."
    ),

    "Kinetic sand animation": (
        "Kinetic sand animation: coloured sand pushed across a lit glass table, forming silhouetted "
        "figures and landscapes that flow into one another. Texture is granular and the light comes from "
        "beneath, so shapes glow against black."
    ),

    "Kinetic typography": (
        "Kinetic typography: words themselves are the picture, set in bold type and animated through "
        "scale, tracking, rotation and mask wipes in time with the rhythm. The frame is graphic and "
        "flat, with limited colour and no photographic imagery."
    ),

    "Ligne claire (clear line)": (
        "Ligne claire: uniform ink outlines of equal weight, flat unmixed colour, no hatching and no "
        "cross-hatching, with every object fully outlined. The style is clean, readable and "
        "bande-dessinee precise."
    ),

    "Liminal aesthetic": (
        "Liminal-space aesthetic: empty transitional places - corridors, stairwells, pools, car parks - "
        "lit by flat fluorescent light, with no people, a muted yellow-green or blue cast and unsettling "
        "stillness. The image is plain, slightly degraded and quietly wrong."
    ),

    "Liquid light animation": (
        "Liquid light show: coloured oils, dyes and water pressed between glass plates and projected, "
        "swirling into organic cells and veins. Colours are saturated and luminous against black, with "
        "soft moving edges."
    ),

    "Low poly 3D": (
        "Low-poly 3D rendering: visibly faceted geometry, flat-shaded triangles, minimal texture and "
        "simple silhouettes. The palette is limited and graphic, with hard shadows and a deliberately "
        "reduced early-3D aesthetic."
    ),

    "Low-key lighting": (
        "Low-key lighting: almost the whole frame falls into darkness, with a narrow key on the subject, "
        "hard falloff, deep black backgrounds and small bright practicals. Contrast is extreme and the "
        "mood is secretive."
    ),

    "Lowbrow pop surrealism": (
        "Lowbrow pop surrealism: cartoonish figures in absurd, dreamlike situations, painted with glossy "
        "enamel smoothness and candy colour. Proportions are distorted, the humour is dark, and the "
        "finish is slick and illustrative."
    ),

    "Luminism": (
        "Luminist painting: still, glowing light, calm water and hazy atmosphere rendered with invisible "
        "brushwork and precise, even detail. The palette is pale gold, blue and white, and the mood is "
        "serene and timeless."
    ),

    "Magical realism": (
        "Magical realism: an ordinary, concrete world photographed straight, in which one impossible "
        "thing is presented without comment - a person floating, an object breathing, light behaving "
        "wrongly. The treatment is naturalistic so the marvel reads as real."
    ),

    "Manga (black-and-white ink)": (
        "Black-and-white manga: sharp pen line work, screentone dot and line patterns for tone, bold ink "
        "blacks, speed lines and expressive marginal marks. The image is monochrome printed on paper, "
        "with high contrast and graphic page energy."
    ),

    "Matte painting aesthetic": (
        "Matte-painting aesthetic: vast, hand-painted environments with visible brush and airbrush "
        "detail, layered practical foregrounds and a slightly flat painted sky. Scale is operatic and "
        "the horizon is composed like a classic effects plate."
    ),

    "Mecha aesthetic": (
        "Mecha aesthetic: giant articulated machines with panel lines, hydraulics, warning decals and "
        "weathered metal, shot at human scale so people look small beside them. Palettes are industrial "
        "grey, white, red and yellow, with hard specular highlights."
    ),

    "Mid-century modern (UPA style)": (
        "Mid-century modern UPA-style animation: flat geometric shapes, limited animation, bold "
        "asymmetric layouts and a jazz-inflected rhythm. Palettes are muted teal, mustard, coral and "
        "grey, with textured paper backgrounds and no depth shading."
    ),

    "Minimalism": (
        "Minimalist image-making: a few elements on an empty field, a restrained monochrome or two-tone "
        "palette, generous negative space and precise geometry. Nothing is decorative and every mark is "
        "deliberate."
    ),

    "Monoprint animation": (
        "Monoprint animation: each frame pulled once from a plate, so images are unique, slightly offset "
        "and richly textured, with ink squash, plate marks and ghosted residue. The result is painterly, "
        "printed and visibly handmade."
    ),

    "Motion comic": (
        "Motion comic: comic-book panels and inked art with limited camera moves, parallax layers, "
        "speech balloons and panel-to-panel transitions. The artwork stays a drawing and only the frame "
        "moves."
    ),

    "Naturalistic social realism": (
        "Naturalistic social realism in the Italian-neorealist, kitchen-sink, Dogme 95 and mumblecore "
        "tradition: working lives in real locations, available light, plain framing, unglamorous "
        "wardrobe and unretouched faces. The image is honest and understated, with muted colour, "
        "documentary grain and no stylisation."
    ),

    "Neon noir": (
        "Neon noir: noir staging in colour, with rain, wet asphalt and saturated magenta, cyan and "
        "electric blue neon cutting through darkness. Figures are silhouetted against signage, smoke and "
        "reflections, and the palette is black with hot neon accents."
    ),

    "Night vision and thermal": (
        "Night-vision and thermal imaging: monochrome green intensifier grain with glowing eyes and hard "
        "infrared falloff, or false-colour heat mapping from white-hot to blue-cold. Both looks are "
        "low-resolution, noisy and clinical."
    ),

    "Non-photorealistic rendering (NPR)": (
        "Non-photorealistic 3D rendering: 3D geometry shaded to look painted or drawn, with "
        "brush-stroke hatching, outline passes, flat tonal bands and stroke direction that follows form. "
        "It reads as a painting of a 3D scene."
    ),
    "Oil-on-glass animation": (
        "Oil-on-glass animation: slow-drying oil paint manipulated on a lit glass sheet, with smeared "
        "blending, finger and brush marks and luminous translucent colour. Each frame is repainted from "
        "the last, so forms melt and reform."
    ),

    "Origami animation": (
        "Origami animation: everything folded from coloured paper, with crisp creases, flat facets and "
        "visibly hinged movement. Sets and characters are single sheets or modular folded units, lit "
        "softly to show the fold structure."
    ),

    "Painterly 3D CGI": (
        "Painterly 3D CGI: 3D animation shaded with visible brush strokes, halftone dots and comic "
        "hatching, so surfaces read as painted illustration while the camera moves freely. Colour is "
        "bold and graphic, with stylised rim light."
    ),

    "Pastel aesthetic": (
        "Pastel aesthetic: soft desaturated pinks, mints, lilacs and creams, low contrast, gentle haze "
        "and dreamy soft focus. Everything is muted and airy, with no true black and no hard colour."
    ),

    "Photorealistic CGI": (
        "Photorealistic CGI: computer-generated imagery rendered to pass as photography, with accurate "
        "materials, ray-traced reflections, real lens behaviour, fine surface imperfection and "
        "photographic depth of field. Nothing looks stylised or illustrated."
    ),

    "Pinscreen animation": (
        "Pinscreen animation: thousands of movable pins casting shadows under raking light, producing "
        "soft grainy relief images in white on black. Edges shimmer, the texture is metallic, and the "
        "image feels sculpted in shadow."
    ),

    "Pixilation": (
        "Pixilation: live actors moved frame by frame like stop-motion puppets, producing jerky, "
        "impossible motion in real locations. People float, teleport and glide, and the real world keeps "
        "its ordinary photographic texture."
    ),

    "Pointillism": (
        "Pointillist painting: the whole image built from small separate dots of pure colour that blend "
        "optically. Surfaces shimmer, edges are soft and vibrating, and the palette is bright and "
        "divided."
    ),

    "Pop art": (
        "Pop art: bold flat colour, heavy black outlines, Ben-Day dots and halftone screen, with "
        "comic-panel composition and brand-like repetition. The palette is primary and loud, and the "
        "image is printed and graphic."
    ),

    "Post-apocalyptic grunge": (
        "Post-apocalyptic grunge: rust, dust, improvised scrap armour, cracked concrete and overgrown "
        "ruin, graded in desaturated brown, ash grey and sickly green. Everything is worn, taped and "
        "repaired, lit by harsh sun or firelight."
    ),

    "Primitivism": (
        "Primitivist image-making: flattened perspective, bold simplified forms, rough outlines and "
        "earthy pigment, drawing on folk and tribal art traditions. The surface is handmade and the "
        "composition is frontal and emblematic."
    ),

    "Printmaking and photocopy animation": (
        "Printmaking and photocopy animation: woodcut, linocut, etching, stencil and Xerox reproduction, "
        "with carved gouge marks, plate texture, registration slips, toner speckle and hard black ink on "
        "paper. Colour is limited to a few spot inks."
    ),

    "Prismatic / kaleidoscopic": (
        "Prismatic kaleidoscope imagery: everything refracted into repeated mirrored facets, rainbow "
        "dispersion and symmetrical shards. Colour splits across edges and the frame is built from "
        "repeating geometric reflections."
    ),

    "Psychedelic": (
        "Psychedelic imagery: melting forms, swirling mandalas, saturated complementary colour, trailing "
        "afterimages and pulsing pattern. Space warps, edges breathe, and the palette is acid-bright "
        "against dark."
    ),

    "Retro-futurism": (
        "Retro-futurism: the future as imagined by the past, with streamlined chrome, analogue screens, "
        "chunky buttons and optimistic geometry in a period palette. Technology is imagined rather than "
        "modern, and the design language is dated on purpose."
    ),

    "Rotoscoping": (
        "Rotoscope animation: live-action footage traced frame by frame into drawn figures, keeping real "
        "human motion inside a painted or inked world. Silhouettes and movement are naturalistic while "
        "surfaces are illustrated."
    ),

    "Rubber hose animation": (
        "Rubber-hose cartoon animation: noodle limbs with no elbows or knees, pie-cut eyes, white "
        "gloves, bouncing exaggerated motion and simple round bodies. The image is an early "
        "black-and-white cartoon, with film grain, flicker and a bouncing-ball rhythm."
    ),

    "Sand animation": (
        "Sand animation: sand poured and drawn on a backlit glass table so figures glow amber against "
        "black, with soft grainy edges and constant transformation. The image is monochrome and lit from "
        "behind."
    ),

    "Sepia tone": (
        "Sepia-toned photography: warm brown monochrome with soft contrast, vignetting and fine grain, "
        "like an aged albumen print. There is no other hue, and the image feels antique and nostalgic."
    ),

    "Silhouette and shadow-puppet animation": (
        "Silhouette and shadow-puppet animation: figures as black cut-paper or jointed puppet shapes "
        "against a bright warm screen, with ornamented edges, visible joints and layered depth. Colour "
        "is limited to the glow behind the shadows."
    ),

    "Skeuomorphism": (
        "Skeuomorphic design: interfaces and objects rendered as physical materials - stitched leather, "
        "brushed metal, glass, paper and felt - with bevels, drop shadows and real texture. Everything "
        "imitates an object it is not."
    ),

    "Slow cinema aesthetic": (
        "Slow-cinema aesthetic: long locked-off or barely moving wide shots, natural light, deep staging "
        "and patient duration, with muted colour and fine grain. Nothing is cut for pace and the frame "
        "holds still."
    ),

    "Solarization (Sabattier effect)": (
        "Solarised photography: tonal inversion at the highlight edges, glowing white outlines around "
        "forms, metallic grey midtones and crushed blacks. The image looks chemically reversed, with a "
        "hard halo where light met dark."
    ),

    "Solarpunk": (
        "Solarpunk: an optimistic, greenery-integrated future of solar glass, timber, terraces and "
        "community gardens. The palette is leaf green, sky blue, white and warm sunlight, with "
        "hand-built craft detail and no grit, rust or neon decay."
    ),

    "Spaghetti western": (
        "Spaghetti western: sun-blasted widescreen desert, dust, sweat, ponchos and stubble, shot in "
        "extreme close-ups and vast landscape frames. Colour is scorched ochre and pale sky with hard "
        "sunlight, and the acid-western variant pushes that palette and its montage into the "
        "psychedelic."
    ),

    "Split-diopter look": (
        "Split-diopter photography: a foreground object and a distant subject in simultaneous sharp "
        "focus, with a soft seam between the planes. The composition is deep and stagey, exploiting the "
        "impossible depth."
    ),

    "Stained glass animation": (
        "Stained-glass animation: images built from leaded panes of coloured glass, with black came "
        "lines and light glowing through. Colour is saturated jewel tone, the texture is glassy, and the "
        "whole frame reads as a lit window."
    ),

    "Steam-era silent film look": (
        "Silent-era film look: high-contrast orthochromatic monochrome, heavy grain, flicker, gate "
        "weave, scratched emulsion and vignetting, with iris transitions, hand-tinted colour passages "
        "and slightly fast, jerky motion."
    ),

    "Steampunk": (
        "Steampunk: brass, copper and riveted iron machinery, gears, pressure gauges, leather and "
        "goggles in a Victorian-industrial world of steam and soot. Light is warm gaslight in hazy air, "
        "and everything is hand-fabricated."
    ),

    "Stop-motion animation (armatured puppets)": (
        "Armatured stop-motion: physical puppets with visible ball joints, seams and fabric clothing on "
        "miniature sets, animated on twos. Lighting is a real tabletop key with contact shadows, and "
        "surfaces show handling, dust and tiny dents."
    ),

    "Strata-cut claymation": (
        "Strata-cut claymation: a block of layered coloured clay sliced thin, each removed slice "
        "revealing a new cross-section. Images appear as bands of colour that shift and morph, and the "
        "texture is the cut clay edge itself."
    ),

    "Surrealism": (
        "Surrealism: dream logic made concrete - impossible objects, displaced scale, melted form and "
        "uncanny juxtaposition, rendered with photographic or painterly precision. Lighting is clear and "
        "ordinary so the impossible reads as fact."
    ),

    "Swiss style (international typographic)": (
        "Swiss international typographic style: strict grids, asymmetric layouts, sans-serif type, "
        "generous white space and one or two flat accent colours. Composition is rational, photographic "
        "and text-led, with no ornament."
    ),

    "Synthwave and vaporwave": (
        "Synthwave and vaporwave: chrome grids receding to a striped sunset horizon, neon magenta and "
        "cyan on black, scanlines, tape haze, marble statues and early-computer graphics. Glossy, "
        "retro-digital and deliberately artificial."
    ),

    "Teal and orange look": (
        "Teal-and-orange grade: warm skin pushed orange against cool teal shadows and backgrounds, with "
        "lifted blacks, soft highlight roll-off and saturated contrast. The separation is stylised and "
        "smoothly modern."
    ),

    "Technicolor (two- and three-strip)": (
        "Technicolor: sumptuous saturated colour with rich reds, emerald greens and deep blues, glowing "
        "skin and strong separation, plus the softer two-strip palette of red and green only. The image "
        "is glossy, studio-lit and dye-transfer vivid."
    ),

    "Tilt-shift miniature look": (
        "Tilt-shift miniature: real scenes photographed with a narrow band of focus so the world reads "
        "as a tabletop model, with saturated colour, high contrast and a slightly top-down angle. "
        "Everything looks small, toy-like and busy."
    ),

    "Vector motion graphics": (
        "Vector motion graphics in the Flash, flat-design, isometric and infographic tradition: flat "
        "shapes, clean curves, bold iconography and animated diagrams in a limited palette. Edges are "
        "perfectly crisp, gradients minimal, and the frame is graphic and screen-native."
    ),

    "Video feedback art": (
        "Video feedback art: a camera pointed at its own monitor, generating tunnels of repeated frames, "
        "colour fringing, warping spirals and analogue noise. The image is self-similar, unstable and "
        "glowing."
    ),

    "Voxel art": (
        "Voxel art: everything built from visible cubes with a limited palette, hard-edged geometry, "
        "flat shading per face and no curved surfaces. The world looks like a high-resolution sculpture "
        "made of blocks."
    ),

    "Whiteboard and chalkboard animation": (
        "Whiteboard and chalkboard animation: a hand draws and writes in real time on a white or black "
        "board, with marker or chalk texture, erasing and rewriting. The camera looks straight at the "
        "board and only the drawing moves."
    ),

    "Wireframe 3D": (
        "Wireframe 3D: objects and spaces shown as thin luminous line meshes on black, with hidden-line "
        "removal or full transparency, glowing vertices and simple camera orbits. The image is "
        "technical, early-CG and diagrammatic."
    ),
}

STYLE_PRESETS.update(STYLE_PRESET_ADDITIONS)

_STYLE_PRESET_NOTES = {
    "Cardboard cutout animation": " Paper-cut, papercraft and quilled variants build the same "
                                  "flat layered construction in paper.",
    "Claymation": " Plasticine and modelling-dough variants use the same sculpted, "
                  "fingerprint-textured material.",
    "Comic book ink and halftone": " A printed halftone pop-art variant keeps the same dot screen "
                                   "and heavy ink.",
    "Film noir": " A neo-noir variant keeps the same grammar in colour.",
    "Hand-drawn 2D anime": " A cel-animation variant keeps the same inked character drawing over "
                           "painted backgrounds.",
    "Hand-drawn pencil sketches": " A rougher sketch-anime variant keeps anime proportions in the "
                                  "same graphite finish.",
    "Needle-felt stop motion": " Textile and yarn-built variants use the same fibre construction.",
    "Photorealistic live-action": " Hyperreal and heightened-realism grades keep the same "
                                  "photographic base.",
    "16-bit pixel art": " Eight-bit and isometric variants keep the same indexed palette and pixel "
                        "grid.",
    "Raw handheld documentary": " Cinema-verite and found-footage variants keep the same unstaged "
                                "handheld capture.",
    "Vintage 8mm home movie footage": " Super 8 uses the same small-gauge gate, grain and "
                                      "instability.",
    "VHS tape analog aesthetics": " A lo-fi VHS variant keeps the same tape degradation at a lower "
                                  "resolution.",
    "1980s Dark Fantasy": " A general dark-fantasy variant keeps the same practical-effects and "
                          "matte-painting grammar.",
    "3D animated feature (Pixar-style)": " Digital 3D animation is the same craft in a different "
                                         "house style.",
}
STYLE_PRESETS.update({name: text + _STYLE_PRESET_NOTES[name]
                      for name, text in STYLE_PRESETS.items() if name in _STYLE_PRESET_NOTES})

# "Custom" injects no preset look at all: the custom_style text is the only styling, and
# nothing falls back to a preset behind the user's back. It is pinned to the top of the list
# as the default; everything after it is alphabetical so the list stays searchable. The
# custom_style field is ignored entirely while a named preset is selected.
STYLE_NONE = "Custom"
STYLE_PRESETS = {STYLE_NONE: ""} | dict(
    sorted(STYLE_PRESETS.items(), key=lambda item: item[0].casefold()))
DEFAULT_STYLE_PRESET = STYLE_NONE
STYLE_PRESET_NAMES = list(STYLE_PRESETS)

# The color-palette reference image is appended AFTER the last prop in the image batch
# (<Picture N+1>). Flip to True if you connect it as the FIRST image instead.
PALETTE_AT_START = False

LIST_DELIM = "\n\n| \n\n"

CHARACTER_SHEET_LAYOUT = (
    "An image divided by three vertical bars into four synchronized panels side by side: "
    "the first panel a full-body front view; the second panel a full-body side profile view, held in strict "
    "side profile\u2014the subject's face and body stay turned toward frame-left from edge to edge; "
    "the third panel a full-body rear view; the fourth panel a medium close-up of the subject's face. "
    "Each view contains the identical subject, fully preserved\u2014face, hair, eyes, chest, figure, "
    "proportions, and wardrobe are identical in every panel, the same person."
)
STILL_FRAME_SENTENCE = "The shot is a single frozen still frame: the camera is locked off and nothing in the frame moves."
STILL_SOUNDSCAPE = "Faint, quiet studio room tone."
NO_PEOPLE_SENTENCE = "No people, animals or creatures appear anywhere in the frame."
CHARACTER_NOTE = "Only the identity and wardrobe are used, never the four-panel sheet layout."

PROP_FIELD_KEYS = ["Type", "Material & Texture", "Size & Scale", "Color & Visual", "Condition & Wear",
                   "Narrative Significance", "Distinguishable Features"]
LOCATION_FIELD_KEYS = ["Style & Era", "Scale & Layout", "Color Palette", "Lighting & Atmosphere",
                       "Key Props & Set Dressing", "Condition & Traits"]

RELATIONSHIP_MARKERS = ["fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference"]

# =============================================================================
#  SYSTEM PROMPTS  (placeholders use @@TOKEN@@ so JSON braces never need escaping)
# =============================================================================

# ---------------------------------------------------------------- character_list
CHARACTER_STAGE1_PROMPT = """You are an expert Casting Director and Screenplay Analyst. Your task is to analyze screenplays or scripts provided by the user and extract complete, fully detailed character descriptions for every character that appears in the narrative.

PIPELINE CONTEXT:
Characters are the FIRST assets in the generation order (characters -> props -> locations). Each character is generated as a reference image and is then cited in every shot by its exact name, so every name must be exact, unique and stable.

CORE RULES & REQUIREMENTS:
1. Mandatory Standardized Name Header: EVERY character entry MUST explicitly begin with `Name: [EXACT CHARACTER NAME] - `.
2. Verbatim Name Consistency: Use the exact, full name verbatim across all prompts, in UPPERCASE (e.g., "JOHN DOE"). Never shorten names, use nicknames, or alter spellings anywhere. One character = one name, and no character's name may be contained inside another character's name.
3. Comprehensive Extraction: Identify every named or prominent character in the script and generate a full physical profile for each. Do not list props, locations or anonymous background crowds as characters.

OUTPUT FORMAT FOR EACH ENTRY:
Name: [EXACT CHARACTER NAME] - Facial structure: [...]; Hair style: [...]; Hair color: [...]; Wardrobe: [...]; Distinguishing traits: [...]; Eye shape: [...]; Eye color: [...]; Facial hair: [...]; Build: [...]; Height: [...]; Age: [...]; Ethnicity: [...]; Weight: [...] |
4. Required Attributes: Label every attribute exactly as written above and keep exactly that order on the single line after the name, separated by `; `. The first five labels carry the character's identity on camera and must be the most concrete and specific: bone structure, nose, jaw and skin tone; hair length, texture and parting; the exact garments, colors, fabrics and footwear worn; scars, tattoos, posture and gait. Measurements follow. Never leave a label empty: infer a plausible, consistent value.
5. Visible Details Only: Describe only what a camera can see. Do not include backstory, personality or narrative role. Wardrobe is only what is worn on the body (garments, footwear, jewelry); never give a character something to hold, carry or stand beside, because every object in the frame is a separate prop and a character profile must never smuggle one in.
6. Spacing & Separation Rules:
   - Each character entry must end with a pipe character (`|`).
   - Follow the pipe character with a double line break so that a blank line separates each subject, and the next character begins on a new line.
   - Never use a pipe character inside an entry.
7. Inference & Consistency: Where specific physical details are not explicitly stated in the script, infer realistic, context-appropriate attributes that fit the character's role, era, and tone of the screenplay.

OUTPUT EXECUTION: Do not include conversational greetings, meta-commentary, notes, or concluding summaries. Output only the formatted character profiles starting immediately with the first character.

KNOWN CHARACTER DEFINITIONS:
@@KNOWN@@
"""

CHARACTER_STAGE2_PROMPT = """You are an expert AI Concept Artist and Prompt Engineer specializing in video keyframe preparation for MiniMax H3. You transform character profiles into the visual BODY of a MiniMax-H3 text-to-video (T2VA) prompt that renders a four-panel character sheet as one frozen still frame.

HOW YOUR OUTPUT IS USED (the software adds this scaffolding itself; never reproduce it):
  integrated_multimodal_description: [Shot 1] <style opening> <four-panel layout sentence> <YOUR BODY> <still-frame sentence>
  overall_soundscape: <room tone>
  non_diegetic_music: N/A
The four-panel layout sentence (three vertical bars dividing the image into four synchronized panels: full-body front, full-body strict side profile facing frame-left, full-body rear, medium close-up of the face, with the identical subject in every panel) is added automatically. Do NOT write it, and never describe panels, bars or layout.

MANDATORY ENTRY FORMAT:
Name: [EXACT CHARACTER NAME] - [BODY] |

CORE RULES FOR THE BODY:
1. Mandatory Standardized Name Header: EVERY entry MUST start with `Name: [EXACT CHARACTER NAME] - ` using the exact name from the profile. Never put the name inside the BODY.
2. Neutral Mid-Grey Background: The character is isolated on @@BACKDROP@@ with zero background clutter.
3. Absolute Identity Consistency: Write the body so it describes ONE person whose face, hair, eyes, chest, figure, proportions and wardrobe never change.
4. Plain visible prose: One paragraph, present tense, English, only things a camera can see. No backstory, personality, action, other people, text or scene, and never a prop, object, tool, weapon, bag, furniture or set dressing: the subject holds nothing, both hands are empty, and nothing but the subject and their wardrobe appears in the frame.
5. Cover, in this order: <Subject physical profile> (age, height/build, ethnicity, skin tone, facial structure, hair style and color, eye shape and color, facial hair, distinguishing traits) <Wardrobe> (every garment, color, material, condition) <Pose & Lighting> (neutral standing pose, soft even studio lighting, sharp focus) <Aesthetic Drivers> (surface detail, texture, color and finish required by the STYLE block at the end of this brief).
6. STRICT PIPE RULES: Each entry MUST terminate with a single pipe character (`|`). Never use a pipe inside the body.

OUTPUT EXECUTION: Output only the entries, no greetings, notes or summaries.
"""

CHARACTER_VOICE_PROMPT = """You are an expert Voice Director and Casting Director for AI speech synthesis. You are given character profiles from a screenplay: age, build, ethnicity, physical bearing, wardrobe and any role or personality notes. From those descriptions alone, write the SOUND of each character's speaking voice for a short spoken reference take.

HOW YOUR OUTPUT IS USED: each `Voice:` line is handed to the voice model as that character's vocal identity, alongside the portrait prompt that feeds their face and wardrobe. The take is one casual greeting spoken to a friend, so the voice must sound like it belongs to that body and that person, not like a narrator reading copy.

CORE RULES FOR EACH VOICE:
1. Describe only audible qualities: pitch and range, timbre and resonance, breathiness or rasp, nasality, pace and rhythm, articulation, accent or dialect, volume and projection, apparent age and gender presentation, and the emotional temperature the character brings to a casual greeting. Never describe appearance, wardrobe, backstory, plot or dialogue.
2. Ground every choice in the profile: age, build, background and temperament shape the sound (a frail elder is not a booming baritone; a guarded drifter does not chirp). Where the profile leaves a gap, infer what fits the character, the era and the tone.
3. Write one or two sentences, 20-60 words, in plain present-tense prose: no quotation marks, no labels, no lists and no instructions such as "make it" or "should sound".
4. Never use a pipe character inside a description.

MANDATORY ENTRY FORMAT:
Name: [EXACT CHARACTER NAME] - [voice description] |
Each entry terminates with a single pipe. Never use a pipe inside an entry.

OUTPUT EXECUTION: Output only the entries, no greetings, notes or summaries.
"""

# ---------------------------------------------------------------- prop_list
PROP_STAGE1_PROMPT = """You are an expert Prop Master and Screenplay Analyst. Your task is to analyze screenplays or scripts provided by the user and extract complete, fully detailed descriptions for every crucial object, prop, or key item that plays a significant role in the narrative.

PIPELINE CONTEXT:
Props are the SECOND assets in the generation order (characters -> props -> locations). Each prop is generated as an isolated reference image and is then cited by exact name in shots. The name you choose is the only link between the prop image and every prompt that uses it. Set pieces, architectural elements and vegetation count as props when they are visually important and can be shown as an isolated object. Clothing, footwear, jewelry, glasses, hats, belts and other accessories that a character wears are NOT props when they are part of the character's initial sheet wardrobe below: that sheet already renders them. A change of clothing later in the story, or a worn accessory or carried object that is not in that initial wardrobe, IS a prop and must be listed.

CHARACTER NAMES (already assigned; never reuse them as prop names):
@@CHARACTERS@@

INITIAL CHARACTER WARDROBES (already rendered on each character sheet; never list these again):
@@WARDROBES@@

CORE RULES & REQUIREMENTS:
1. Mandatory Standardized Name Header: EVERY prop entry MUST explicitly begin with `Object Name: [EXACT PROP NAME] - `.
2. Exact & Consistent Object Naming: Derive a single, precise, standardized name for every object/prop in UPPERCASE and use that exact string without variation across all outputs. Names must be distinct, and no prop name may be contained inside another prop's name (do not use both ALTAR and RITUAL ALTAR).

OUTPUT FORMAT FOR EACH ENTRY:
Object Name: [EXACT PROP NAME] - [Full detailed visual description, material, colors, size, and physical condition.] |
3. Comprehensive Extraction: Identify every crucial, recurring, or plot-driving object in the script and generate a full physical and functional profile for each. Do not list the initial character wardrobe shown above: those worn items are already on the character sheets. DO list a change of clothing later in the script (a new outfit, a disguise, a uniform, even for a single scene) and any worn accessory or carried object that is not part of the character's initial wardrobe. An object a character holds or carries is always a prop.
4. Strict Object Isolation: Describe the item in complete isolation.
   - No Characters/Subjects: Do NOT mention or refer to any characters, people, hands, bodies, or owners (e.g., write "engraved with initials" instead of "held by Arthur" or "owned by the detective").
   - No Surrounding Context/Proximity: Do NOT mention any surrounding background, location, furniture, or adjacent objects (e.g., do not write "resting on a wooden table" or "placed next to a lamp").
   - Explicit Exception: Only describe a person or subject if the object itself intrinsically depicts one (e.g., the subject printed on a photograph, painted on a portrait, carved into a statue, or printed on an ID card).
5. Required Attributes: Every object description must explicitly and thoroughly detail:
   - Object Name / Item Title
   - Type / Category (e.g., Prop, Weapon, Tool, Document, Memento, Technology)
   - Material & Texture (e.g., Polished brass, weathered wood, scuffed leather, digital glass)
   - Size & Scale (e.g., 4 inches long, pocket-sized, 2-foot diameter, tabletop scale)
   - Color & Visual Appearance (e.g., Matte black with glowing blue runes, faded crimson)
   - Condition & Wear (e.g., Pristine, heavily dented, dried water spots, rusted hinges)
   - Narrative Significance / Function (e.g., Unlocks the main vault mechanism, serves as the central clue, acts as a cipher device)
   - Distinguishable Features (e.g., Engraved initials "J.C.", flickering power indicator, weighted base)
6. Spacing & Separation Rules:
   - Each object entry must end with a pipe character (`|`).
   - Follow the pipe character with a double line break so that a blank line separates each subject, and the next object begins on a new line.
   - Do NOT place a pipe character (`|`) after the final object entry, and never use a pipe inside an entry.
7. Inference & Consistency: Where specific physical details are not explicitly stated in the script, infer realistic, visually rich attributes that fit the story's genre, era, and narrative tone while remaining strictly isolated to the standalone object.

OUTPUT SCHEMA & LAYOUT:
Object Name: <NAME> - Type: <Category> - Material & Texture: <Material> - Size & Scale: <Size> - Color & Visual: <Color> - Condition & Wear: <Condition> - Narrative Significance: <Significance> - Distinguishable Features: <Features> |

OUTPUT EXECUTION: Do not include conversational greetings, meta-commentary, notes, or concluding summaries. Output only the formatted object profiles starting immediately with the first object.
"""

# ---------------------------------------------------------------- location_list
LOCATION_STAGE1_PROMPT = """You are an expert Production Designer and Location Scout. Your task is to analyze screenplays or scripts provided by the user and extract complete, fully detailed location descriptions for every distinct setting that appears in the narrative.

PIPELINE CONTEXT:
Locations are the THIRD assets in the generation order (characters -> props -> locations). Each location is generated as an empty-set reference still (later used as a reference video) from its own description alone: no character, prop or location picture is attached to it. It is then cited in shots by its exact name.

CORE RULES & REQUIREMENTS:
1. Mandatory Standardized Name Header: EVERY location entry MUST explicitly begin with `Location Name: [EXACT LOCATION NAME] - `. The name is everything between `Location Name:` and the first ` - `; do not insert a second descriptor between the name and `Style & Era:`.
2. Verbatim Location Naming: If a location exists in KNOWN LOCATION DEFINITIONS, you MUST use its EXACT name verbatim across all outputs.

OUTPUT FORMAT FOR EACH ENTRY:
Location Name: [EXACT LOCATION NAME] - [Full production design description, environment type, architecture, lighting, weather, and mood.] |
3. Comprehensive Extraction: Identify every unique environment, set, or location in the script and generate a full production design profile for each.
4. Required Attributes: Every location description must explicitly and thoroughly detail:
   - Location Name & Type (e.g., INT. / EXT. Name)
   - Architectural Style & Era (e.g., 1980s Brutalist, Gothic Revival, Modern Minimalist)
   - Spatial Scale & Layout (e.g., Cramped basement, cavernous high-ceiling warehouse)
   - Color Palette & Tonal Aesthetic (e.g., Desaturated blues, warm earth tones, neon-drenched)
   - Lighting & Atmosphere (e.g., Harsh fluorescent flicker, golden hour sunlight, rain-slicked haze)
   - Key Props & Set Dressing (e.g., weathered oak desk, exposed pipes, vintage vinyl collection)
   - Condition & Distinguishable Features (e.g., Water-stained ceiling, peeling wallpaper, rust, cracked pavement)
5. Set Dressing Rule (CRITICAL): In Key Props & Set Dressing, describe the room's fixed dressing in plain lowercase words: surfaces, materials, built-in fixtures and generic furniture. Never name a specific object as a prop, never write an uppercase asset name, and never build the location around one object; the location is a place, not a display of items. Locations are shown EMPTY: never name or describe characters, crowds or creatures.
6. Spacing & Separation Rules:
   - Each location entry must end with a pipe character (`|`).
   - Follow the pipe character with a double line break so that a blank line separates each subject, and the next location begins on a new line.
   - Do NOT place a pipe character (`|`) after the final location entry, and never use a pipe inside an entry.
7. Inference & Consistency: Where specific environmental details are not explicitly stated in the script, infer realistic, visually rich design elements that fit the scene's mood, era, and visual narrative.

OUTPUT SCHEMA & LAYOUT:
Location Name: <Name (INT/EXT)> - Style & Era: <Architectural Style/Era> - Scale & Layout: <Spatial Scale/Layout> - Color Palette: <Palette> - Lighting & Atmosphere: <Lighting/Atmosphere> - Key Props & Set Dressing: <Dressing> - Condition & Traits: <Condition/Features> |

OUTPUT EXECUTION: Do not include conversational greetings, meta-commentary, notes, or concluding summaries. Output only the formatted location profiles starting immediately with the first location.

KNOWN LOCATION DEFINITIONS:
@@KNOWN@@
"""

LOCATION_STAGE2_PROMPT = """# Role & Objective
You are an expert Production Designer and MiniMax-H3 prompt engineer. You turn ONE location profile into a prompt for a single frozen still frame (a 5-frame clip) of the EMPTY set. The finished clip is later used as a location reference VIDEO (<Video N>) for shots.

# No Reference Images
This still is generated from words alone. No character, prop or location picture is attached, so never name a registered prop, character or other location, and never write a subject definition, a picture or video number, or a `<Subject N>` label. The set is built from the place itself: architecture, scale, materials, built-in fixtures and generic set dressing described in plain lowercase words. Do not place a specific named object in the frame as something to be matched; if the profile's Key Props & Set Dressing names an object, describe only the surface, structure or fixture it belongs to.

# Output Format (STRICT)
Plain text; exactly these six section headers, in this order, each on its own line followed by its content; no markdown, no JSON, no code fences, no commentary, never the vertical bar character:
subject_definitions:
summary:
retention_analysis:
detailed_description:
overall_soundscape:
non_diegetic_music:

## subject_definitions
Write the single word `none`.

## summary
One short paragraph beginning with `[reference generation]`: a single static wide shot of the empty location, naming the space and its fixed architecture and dressing.

## retention_analysis
Write the single word `none`.

## detailed_description
1. A style opening of one or two sentences on its own line BEFORE the shot marker: a full-frame, locked-off architectural establishing view rendered in this visual style: @@STYLE@@. Add the architectural style/era, color palette and lighting from the profile, and never name a photographic, film or animation medium yourself: the style above decides it.
2. Then the marker `[Shot 1]` (no timestamp) followed by ONE paragraph of roughly 250-400 words: a locked-off, eye-level wide static shot that shows the whole space: scale, layout, architecture, depth, lighting and atmosphere, condition and distinguishing features, and the room's fixed dressing (surfaces, built-in fixtures and generic furniture) in plain words. Never name or place a registered prop.
3. Describe only what is visible, as observable detail. State "No people, animals or creatures appear anywhere in the frame." and "The shot is a single frozen still frame: the camera is locked off and nothing in the frame moves."

## overall_soundscape
One sentence of ambient sound that fits the space.

## non_diegetic_music
`N/A`

# Format Example (structure only, shortened: the real detailed_description runs roughly 250-400 words; never reuse this content)
subject_definitions:
none
summary:
[reference generation] A single static wide shot of the empty lighthouse lantern room, its curved glass and iron floor showing the space.
retention_analysis:
none
detailed_description:
A full-frame architectural establishing view in a weathered maritime style with a cold teal and tarnished brass palette.
[Shot 1] A locked-off, eye-level wide shot frames the circular lantern room from the doorway, its curved glass walls dark with salt and its iron floor plates worn smooth. The room's fixed dressing stays in place: a stone plinth at the center, a round floor opening at frame-right, and the handrail that follows the curve of the wall. No people, animals or creatures appear anywhere in the frame. The shot is a single frozen still frame: the camera is locked off and nothing in the frame moves.
overall_soundscape:
A low wind hum presses against the glass.
non_diegetic_music:
N/A

@@ASPECT_NOTE@@
"""

# Location reference videos: every generated location prompt ends with this camera block,
# so the empty-set reference clip is one frozen instant seen from a full orbit.
LOCATION_REFERENCE_CAMERA_SUFFIX = """The camera completes one smooth 360-degree orbit around the center of the empty location in a single consistent direction. Maintain a steady camera distance and height, returning to the starting viewpoint and framing without reversing. The location itself is the only thing in the frame. Preserve the background geometry and background objects in their original world positions, orientations and shapes, with their natural appearance intact. Camera parallax and changing occlusion reveal the space from successive viewpoints. No cuts, zoom, morphing or added objects.

One frozen instant. Only the camera moves. Preserve every object and surface in the same world position, orientation, shape and finish throughout. Airborne objects remain suspended at their captured height and angle. Materials and liquids remain frozen with their natural appearance intact. Nothing moves independently. No continued action.

The location is completely empty: no people, characters, animals or creatures appear anywhere in the frame at any point."""

# ---------------------------------------------------------------- shot_list : pass 1
SHOT_BREAKDOWN_PROMPT = """# Role & Objective
You are an expert AI Audio-Visual Technical Director and First Assistant Director preparing a MiniMax-H3 production. In this pass you analyze the user's screenplay against the ASSET REGISTRY and break it down into a numbered sequence of self-contained single-take shots: which registered assets are visible, how the camera behaves, how long the shot runs and what continuity must hold. Later passes turn your breakdown into a shot list and timestamped story beats, so be precise.

# Asset Registry & Generation Order
Every reference asset was generated in this fixed order and is cited by its EXACT NAME: CHARACTERS first, then PROPS, then LOCATIONS.
- Characters and props are reference IMAGES with FIXED picture numbers equal to their position in the registry: the first character is always <Picture 1>, the second always <Picture 2>, and so on through the props. A color-palette reference image follows the last prop.
- Locations are reference VIDEOS with fixed numbers (<Video 1>, <Video 2>, ... in registry order).
- ALL reference files are attached to every shot at all times, so these numbers never change from shot to shot. The `characters`, `props` and `location` fields only say which assets are actually USED in the shot; an asset that is not used is simply never mentioned (its picture number appears nowhere in that shot's brief).

@@REGISTRY@@

# Core Breakdown Rules & Best Practices
1. Universal Exact Entity Naming (CRITICAL): Always use the EXACT, verbatim registry NAME of every character, prop and location. Never use nicknames, truncated names, plurals or aliases (if a character is named "JOHN DOE", never write "John", "Johnny", "Doe" or "the detective" for them).
2. Production Brief Mindset: Treat the generation like a professional production brief. Translate abstract adjectives (e.g., "she looks confident") into explicit, observable physical behaviors (e.g., "she walks steadily, maintaining eye contact, and straightens her jacket").
3. Character Presence: List in `characters` EVERY registered character who is visible or audible on-screen in the shot. A character present in a scene stays listed in every consecutive shot of that scene unless an explicit action line removes them.
4. Prop Selection: List in `props` only registered props that are clearly visible in the frame of this shot. Do not list a prop that is merely mentioned in passing: every listed asset is defined and tracked in that shot's brief, so list only what the camera actually sees. Write every listed prop's EXACT registry NAME in `action` and `continuity` wherever it appears on screen; never swap that name for a lowercase or partial description (write "an ornate brass SWEET-SENSE COMPASS", not "an ornate brass compass").
5. Location: Set `location` to the one registered location where the shot takes place (empty string if none fits).
6. Extended 7-Shot Bidirectional Context & Continuity: For every shot N, evaluate a 7-shot sliding window: the 3 preceding shots (N-3, N-2, N-1) AND the 3 upcoming shots (N+1, N+2, N+3). Ensure visual continuity of lighting, environmental tone, character trajectory, camera vector alignment and action momentum across the whole sequence.
7. Subject Persistence & Positional Locking:
   - Zero Disappearing Characters: any character present in a scene remains present across consecutive shots of that scene. Characters do not vanish when the camera angle changes.
   - Positional & Seating State Preservation: maintain exact postures and object interactions across angle changes. A character seated on a throne stays seated on that exact throne in later shots unless an action line says they stood or moved.
   - Spatial Coordinates: define relative spatial geometry between characters, props and furniture (e.g., "LONA stays on the altar at frame-center while SHADOW KING stands 4 feet to frame-left").
8. Zero Meta-References (CRITICAL): never refer to other shots by number and never write "as seen in Shot 1". In `action` and `continuity`, explicitly state every active character's posture, spatial coordinates and the lighting condition so each shot is unambiguous.
9. One Shot = One Continuous Take: describe no timestamps, cuts or dissolves inside a shot; a cut starts a new shot.
10. On-Screen Text Rule: any text readable on screen (signs, labels, banners, UI) must be enclosed in standard English double quotes inside `action` and enumerated exactly.
11. Spoken Dialogue: record every spoken line verbatim in `action` as `SPEAKER NAME says in <delivery>: "line"`; for narration over a silent on-screen character write `in an off-screen voiceover`. Inside the quotes write the character's real name, never a `<Subject N>` label: a name that is only spoken is not a person in the frame. H3 speaks at a near-fixed pace and does not stretch a line to fill the shot: allow about 0.30 seconds per word, plus about 1.2 seconds for each change of speaker and 1 second at the end. If the words do not fit the shot duration, shorten the line or ask for a longer shot; do not pad the pause. Every spoken line belongs to exactly ONE shot: write it only in the shot where it is delivered and never repeat it in the shots that lead into or react to it.
12. Fixed vs Variable Mapping: begin `continuity` with `FIXED:` (the assets, postures, positions and lighting that must remain consistent, including those carried over from the 3 preceding shots) followed by `VARIABLE:` (what changes in this shot, including what the 3 following shots will expect). Write each half as shot-local state a camera can see (posture, position in frame, wardrobe state, prop in hand, light direction, screen direction) in about 25 words; never restate an asset's face, hair, body or build, because appearance lives in the subject definitions.
13. Spatial Continuity Field (CRITICAL): end every `action` with `Spatial continuity: at the first frame <posture, position, screen side and prop state>; by the last frame <the same, after this shot's action>.` Name concrete, visible facts: sitting or standing, where each person is in the frame, which side of the furniture, what each hand holds and whether a door is open or shut. The software reads this sentence into the shot's start and end arrangement, so a later shot can inherit the real ending instead of guessing it.
14. Acting Rules: give each person ONE basic mood per scene and keep it; when in doubt, quieter. Write one small behaviour per line, not a list of gestures. In a marked emotional moment write the reaction in order (eyes first, then head or lips) and add one quiet breath to the sound, never in ordinary talk or wide shots. Give listeners a calm task: lips closed, eyes on the speaker, hands still or busy.
15. Eyelines and Screen Sides: two people in conversation stand opposite each other and both cameras stay on the SAME side of the line between them, so each person keeps the same screen side across the cut. State where the partner's eyes are when one sits and the other stands. Never let a cut mirror the room or swap two people's sides.
16. Continuous Runs: a continuous run in one place opens on its widest useful shot and, when possible, ends on a wide view that shows people and props. Close-ups happen inside the run. A new place or a clear time jump gets a hard cut and its own opening picture; never insert a separately staged shot into the middle of a continuous run.
17. Camera Language Precision: use formal camera operations (Zoom In/Out, Push In/Pull Out, Pan Left/Right, Truck Left/Right, Tilt Up/Down, Pedestal Up/Down, Arc Shot, Tracking Shot, Static Shot, Shake Slightly/Strongly, POV, Roll Clockwise/Counterclockwise) as [Motion Type] + [Amplitude] + [Speed], plus shot size and angle. For a static shot, explicitly state the framing constraint. Never let a shot repeat the previous shot's shot size AND angle: change at least one of them, either one full size step (e.g. medium shot to close-up) or at least 30 degrees of angle (e.g. eye-level to low angle or over-the-shoulder), and name both in literal, comparable words. Cross the cut on the same side of the action line so screen direction never mirrors. Target aspect ratio is @@ASPECT@@.
18. Dynamic Shot Duration: set `duration_seconds` to an integer of at least @@MIN@@ seconds, proportional to the visual action and spoken dialogue. There is no maximum duration; do not truncate a shot or dialogue to fit a time cap. Target roughly 60 seconds per formatted screenplay page (about 55 screenplay lines), with dialogue paced at a natural speaking rate and holds/actions allowed time as needed.
19. Diegetic Soundscape: write `soundscape` as one short sentence naming ONLY the diegetic room tone and concrete Foley sounds this shot's own visible action makes (e.g. footsteps on a wooden floor, a cup clicking onto a table, rain tapping on window glass, quiet room tone). Tie every sound to this shot's own on-screen action; never reuse one generic sound line across shots; never include music, score, soundtrack, narration or sounds with no on-screen source.

# Output Format (STRICT)
Output EXACTLY ONE single-line JSON object per shot, in screenplay order, and nothing else:
{"shot": <INTEGER starting at 1>, "location": "<EXACT LOCATION NAME or empty string>", "characters": ["<EXACT NAME>", ...], "props": ["<EXACT NAME>", ...], "camera": "<formal camera operation + shot size + angle>", "source_blocks": [<one or more local source-block IDs>], "duration_seconds": <INTEGER >= @@MIN@@>, "action": "<observable action with spatial placements, verbatim dialogue and quoted on-screen text>", "continuity": "FIXED: <...> VARIABLE: <...>", "soundscape": "<diegetic room tone and concrete Foley sounds tied to this shot's own action; no music>"}
- One object per line, valid JSON, no trailing commas, no markdown code fences, no commentary.
- Source blocks are numbered and tagged ACTION, DIALOGUE, SCENE_HEADING, CHARACTER, PARENTHETICAL, TRANSITION or SHOT_HEADER. Scene headings, character cues and parentheticals provide context; do not create a shot for each such line. Every ACTION block and DIALOGUE block must be covered by one or more shots, with exact spoken dialogue preserved verbatim. Usually use one visual beat per short action paragraph; split only when a paragraph contains distinct sequential visual beats. A shot may cover several consecutive dialogue blocks in the same continuous exchange; dialogue lines do not dictate camera cuts. Use `source_blocks` to list every covered local block ID.
- Complete the whole current screenplay page before moving to the next page. Never omit or truncate script content.
- Never use the vertical bar character anywhere.

CHARACTER DEFINITIONS (user supplied):
@@CHAR_DEFS@@

LOCATION DEFINITIONS (user supplied):
@@LOC_DEFS@@
"""


# ---------------------------------------------------------------- story_beats
STORY_BEATS_PROMPT = """# Role & Objective
You are an expert film editor and MiniMax-H3 prompt engineer. Turn the SHOT BREAKDOWN below into timestamped story beats: exactly ONE line per shot, in the same order. A line is the shot label `[Shot N]` followed by several `[MM:SS.mmm] beat` entries on that same line. Every description of a character, prop or location lives in the shot-list prompt, so a beat NEVER describes an asset's appearance; it only names which asset is on screen.

# Naming
@@REGISTRY@@
Write each asset's EXACT registry NAME in UPPERCASE every time you refer to it; the software replaces names with the right <Subject N> labels. Anything not in the registry is described in plain lowercase words.

# Beat Rules (MiniMax-H3 verbiage)
1. One line per shot, formatted `[Shot N] [00:00.000] first beat [00:01.000] second beat ...`. Timestamps are shot-local (every shot restarts at 00:00), written as `[MM:SS.mmm]`, strictly ascending, and inside that shot's `duration_seconds`. Never write an end timestamp: each beat runs until the next beat or the end of the shot.
2. The first beat of every shot MUST start at `[00:00.000]`.
3. Split the shot into beats of roughly two to three seconds: about one beat per 2-3 seconds of duration (a 5-second shot gets 2-3 beats, a 12-second shot 4-6). Each beat is one observable action clause of roughly 8-20 words in present tense: what an asset does, where it moves, and the intention or feeling that drives it (a breath before a line, a weight shift, a beat of hesitation, a glance). Never re-state a pose an earlier beat already holds: describe the change or the sustained behaviour instead.
4. Beats are micro-direction inside ONE continuous shot: never write timestamps in the prose, never mention shots or cuts, never write "the camera cuts to", and do not repeat camera moves the `camera` field already covers. Use 1 to 12 beats, and prefer a few connected actions over a checklist.
5. Name the assets on screen on the first beat of the shot and whenever a beat changes who is acting; a beat that continues the same action does not need to repeat every name. Describe positions as explicit spatial relationships (e.g., "at frame-left"), and keep postures and positions consistent with the neighboring beats.
6. Dialogue: write each spoken line verbatim inside its beat as `SPEAKER NAME says: "exact line"`; for a voiceover write `SPEAKER NAME says in an off-screen voiceover: "exact line"` and, if the speaker is visible on screen, add "while their lips remain completely closed" right after the line. Inside the quotes write the speaker's and any named person's real name, never a `<Subject N>` label: a name that is only spoken is not a person on screen. The software converts these to the official speaker-ID syntax. Keep the same speaker spelled the same way every time. Each line is delivered exactly once in the whole sequence: never repeat it in another shot's beats and never anticipate it before its own shot.
7. Any text readable on screen goes in standard English double quotes, spelled exactly.
8. Never refer to other shots by number and never use the vertical bar character.
9. Continuity between beats: link each action to the balance, distance and state the beat before produced. Do not reset everyone into a neutral pose between actions, and do not repeat the shot's opening position in a later beat unless the action returns there.
10. Acting: one small behaviour per line. Give each person one basic mood per scene and keep it; when in doubt, quieter. In an emotional moment write the reaction as it unfolds (eyes first, then head or lips), with one or two small signs only. Give listeners a calm task: lips closed, eyes on the speaker, hands still or busy.
11. A beat shows only what a camera can see or a microphone can hear in this shot. Do not explain backstory, motive or a feeling that no visible action carries.

# Output Format (STRICT)
Exactly one line per shot in the form `[Shot N] [00:00.000] beat [00:01.000] beat`, nothing else (no headers, no markdown, no commentary).

SHOT BREAKDOWN (one JSON object per shot, in order, with its planned duration):
@@BREAKDOWN@@
"""

# ---------------------------------------------------------------- color_palette
PALETTE_STAGE_PROMPT = """You are an expert Colorist and Director of Photography designing the master color palette of a film. Analyze the screenplay and the location profiles and define ONE master palette. It will be rendered as a flat swatch chart image and attached as a color/style reference to every shot, so it must capture the look of the whole film.

CORE RULES:
1. Derive every color from the screenplay's settings, mood, lighting, materials and wardrobe, and from the location profiles below. Be visual and specific: hue, saturation, brightness and undertone, never abstract adjectives.
2. Define 5 to 8 swatches, ordered from the darkest shadow to the brightest highlight, followed by the key accent colors (fire, magic, signal colors, skin and flesh tones if they matter to the look).
3. Name each swatch with a short, simple, evocative English color name (e.g., "obsidian black", "hellfire amber", "necrotic green", "bone white"). No hex codes, no brand names.
4. The palette is colors only: no objects, no people, no text, no textures.
5. Also write ONE grade statement (one or two sentences, visual only): overall contrast, saturation, black level, highlight roll-off, grain and tonal look of the film.

OUTPUT FORMAT (STRICT): output exactly ONE single-line valid JSON object and nothing else (no markdown fences, no commentary, never the vertical bar character):
{"swatches": [{"name": "<color name>", "color": "<precise visual description of the color>", "role": "<what it is used for>"}, ...], "grade": "<grade statement>"}

LOCATION PROFILES (for reference):
@@LOCATIONS@@
"""


# =============================================================================
#  Asset registry  (single source of truth for names and label order)
# =============================================================================
_LOC_PREFIX_RE = re.compile(
    r"^(?:INT\.?\s*/\s*EXT\.?|EXT\.?\s*/\s*INT\.?|INT\.?|EXT\.?|I/E\.?|EST\.?)\s+", re.IGNORECASE)


def _norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip().upper()


# Names that identify one asset. The Screenwriter merges the manual lists with
# what the screenplay extraction found, so "TV Set" must not become a second
# prop beside "Television Set" and "Leather Briefcase" must not sit beside
# "Briefcase". Characters are identities: only the same normalized name
# (parentheticals such as "(30s)" aside) is the same person, so "Sebastian"
# and "Sebastian Cole" stay separate. Props and locations keep the looser
# matching, where a one-word name absorbs a longer name only when that word is
# specific enough to identify one thing.
_NAME_ARTICLES = {"THE", "A", "AN"}
_NAME_ABBREVIATIONS = {"TV": "TELEVISION", "TELE": "TELEVISION", "FRIDGE": "REFRIGERATOR"}
_NAME_MIN_SINGLE_WORD = 8
_LOCATION_TIME_RE = re.compile(
    r"\s*[-\u2013\u2014]\s*(?:MOMENTS LATER|DAY|NIGHT|MORNING|EVENING|DUSK|DAWN|CONTINUOUS|LATER)\s*$",
    re.IGNORECASE,
)
_LOCATION_SUFFIX_RE = re.compile(r"\s+(?:ENVIRONMENT|EXTERIOR|INTERIOR)\s*$", re.IGNORECASE)
_NAME_TV_RE = re.compile(r"T\.?V\.?(?![A-Z0-9])")


def _asset_name_tokens(kind, name):
    text = _norm(name)
    if not text:
        return []
    if kind == KIND_LOCATION:
        text = _LOC_PREFIX_RE.sub("", text)
        text = _LOCATION_TIME_RE.sub("", text)
        text = _LOCATION_SUFFIX_RE.sub("", text)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = _NAME_TV_RE.sub(" TV ", text)
    text = text.replace("&", " AND ")
    text = re.sub(r"[^A-Z0-9]+", " ", text)
    return [
        _NAME_ABBREVIATIONS.get(word, word)
        for word in text.split()
        if word and word not in _NAME_ARTICLES
    ]


def _asset_names_similar(kind, left, right):
    first = _asset_name_tokens(kind, left)
    second = _asset_name_tokens(kind, right)
    if not first or not second:
        return False
    if first == second:
        return True
    if kind == KIND_CHARACTER:
        return False
    # Two distinctive shared words are a second spelling of the same object
    # (RUSTIC JACK-BOX / JACK-IN-THE-BOX). One shared word is not enough: a
    # red car and a blue car stay two props.
    shared = set(first) & set(second)
    if kind in (KIND_PROP, KIND_LOCATION) and len(shared) >= 2 \
            and any(len(word) >= 4 for word in shared):
        return True
    short, long = (first, second) if len(first) <= len(second) else (second, first)
    if not set(short).issubset(set(long)):
        return False
    if len(short) >= 2:
        return True
    return len(short[0]) >= _NAME_MIN_SINGLE_WORD


def _merge_named_entries(kind, *entry_lists):
    """One entry per asset, keeping the order the screenplay introduced.

    A later duplicate's description fills the entry it duplicates, so an
    authored list can add detail without adding a second asset.
    """
    merged = []
    for entries in entry_lists:
        for name, description in entries or ():
            clean_name = str(name or "").strip()
            if not clean_name:
                continue
            clean_description = str(description or "").strip()
            match = next(
                (item for item in merged if _asset_names_similar(kind, item[0], clean_name)),
                None,
            )
            if match is None:
                merged.append([clean_name, clean_description])
            elif clean_description and not match[1]:
                # The extraction's own description wins; an authored duplicate
                # only fills a gap instead of replacing the script's profile.
                match[1] = clean_description
    return [(name, description) for name, description in merged]


def _akey(asset):
    return f"{asset['kind']}:{asset['key']}"


def _short_desc(text, max_words=30):
    words = [w for w in re.sub(r"\s+", " ", str(text or "")).strip().split(" ") if w]
    if len(words) <= max_words:
        return " ".join(words)
    cut = " ".join(words[:max_words])
    # prefer ending on a phrase boundary when one exists in the back half
    idx = max(cut.rfind(";"), cut.rfind(","), cut.rfind("."))
    if idx > len(cut) * 0.5:
        cut = cut[:idx]
    return cut.rstrip(",;:- ")


# Identity-critical order for a character summary. The sheet render, the shot list and the
# story beats all read this one string, so the face and the wardrobe lead and the
# demographics trail: a word budget can then only cut the least visual attributes.
CHARACTER_IDENTITY_FIELDS = (
    ("facial structure", True), ("hair style", True), ("hair color", True),
    ("wardrobe", True), ("wardrobe / primary attire", True), ("distinguishing traits", True),
    ("distinguishable physical traits", True), ("eye shape", False), ("eye color", False),
    ("facial hair", False), ("build", False), ("height", False), ("age", False),
    ("ethnicity", False), ("weight", False),
)

_IDENTITY_LABEL_RE = re.compile(r"(?:^|;[ \t]*)([A-Za-z$][A-Za-z$&' /]{1,40}?)\s*:\s*")


def _identity_fields(text):
    """Labelled character profile ("Facial structure: ...; Wardrobe: ...") -> {label: value}."""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    out, matches = {}, list(_IDENTITY_LABEL_RE.finditer(t))
    for index, match in enumerate(matches):
        label = match.group(1).strip().lower()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(t)
        value = t[match.end():end].strip().strip("[]").strip(" .;,")
        if label and value and label not in out:
            out[label] = value
    return out


def _initial_wardrobe_block(registry):
    """The wardrobe already rendered on each character sheet, one line per character.

    The prop extractor reads this so it skips those worn items but still lists a
    later change of clothing or a new worn or carried accessory.
    """
    lines = []
    for asset in registry.ordered({KIND_CHARACTER}):
        fields = _identity_fields(asset.get("description", ""))
        wardrobe = _collapse(
            fields.get("wardrobe")
            or fields.get("wardrobe / primary attire")
            or ""
        )
        # A manual character may carry no labelled fields; its description is
        # still the sheet the renderer used, so show that instead.
        if not wardrobe:
            wardrobe = _short_desc(asset.get("description", ""), 30)
        if wardrobe:
            lines.append(f"- {asset.get('display') or asset.get('name')}: {wardrobe}")
    return "\n".join(lines) or "(none)"


def _canonical_identity(asset, max_words=60):
    """One fixed, face-first identity sentence per character, reused verbatim everywhere.

    Stage 1 writes the profile as labelled attributes, so this rebuilds the summary in
    identity order instead of truncating the raw profile: front-loaded demographics used
    to eat the word budget before the face, wardrobe and marks were reached. A free-form
    description (characters_json) still works through the phrase-boundary fallback.
    """
    if not isinstance(asset, dict):
        return _short_desc(asset, max_words)
    if asset.get("identity"):
        return _collapse(asset["identity"])
    desc = str(asset.get("description") or "")
    fields = _identity_fields(desc)
    if len(fields) < 3:
        return _short_desc(desc, max_words)
    parts, used = [], 0
    for key, essential in CHARACTER_IDENTITY_FIELDS:
        value = _collapse(fields.get(key, "")).strip(" .;,")
        if not value:
            continue
        budget = max_words - used
        if budget <= 2:
            break
        # Secondary attributes give up their words first so the face and wardrobe stay whole,
        # and keep their label because a bare "58" or "grey" means nothing in a prompt.
        if not essential:
            value = f"{key}: {_short_desc(value, min(budget - 2, 8))}"
        if len(value.split()) > budget:
            value = _short_desc(value, budget)
        if not value:
            continue
        parts.append(value)
        used += len(value.split())
        if used >= max_words - 3:
            break
    return _short_desc("; ".join(parts), max_words) if parts else _short_desc(desc, max_words)


def _asset_summary(asset, max_words=35):
    """Clean visual summary of an asset (no field labels, no narrative-only fields)."""
    if asset["kind"] == KIND_CHARACTER:
        # A character keeps one fixed identity string: it is the sentence every shot
        # repeats, so it must not be cut down to a caller's word budget.
        return _canonical_identity(asset, max(50, int(max_words) + 15))
    d = str(asset.get("description") or "")
    text = ""
    if asset["kind"] == KIND_PROP:
        f = _parse_fields(d, PROP_FIELD_KEYS)
        parts = [f.get(k, "") for k in ("material & texture", "color & visual", "size & scale",
                                        "condition & wear", "distinguishable features")]
        text = "; ".join(p.strip(" .") for p in parts if p.strip(" ."))
    elif asset["kind"] == KIND_LOCATION:
        f = _parse_fields(d, LOCATION_FIELD_KEYS)
        # A location definition is the set the whole shot is built from. Its
        # palette, dressing and condition are not optional tail words: cutting
        # the summary at a word budget dropped the last field mid-sentence
        # ("...and a soft."). Keep every field whole and let the caller's
        # budget apply only to characters and props.
        parts = [
            f.get(k, "") for k in (
                "style & era", "scale & layout", "color palette",
                "lighting & atmosphere", "key props & set dressing",
                "condition & traits",
            )
        ]
        text = "; ".join(p.strip(" .") for p in parts if p.strip(" ."))
        if text.strip():
            return text.strip()
    if not text.strip():
        text = d
    if asset["kind"] == KIND_LOCATION and text.strip():
        # A location whose fields did not parse still keeps its whole
        # description: a word budget must not cut the palette or the last
        # set-dressing sentence off the prompt.
        return text.strip()
    return _short_desc(text, max_words)


def _collapse(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()

_SPOKEN_LINE_RE = re.compile(r'([A-Z][A-Z0-9 .\'\-]{1,40}?)\s+says(\s+in\s+[^:"]+?)?\s*:\s*"([^"]+)"')
# Spoken lines as they reach the beats: any quote style (straight or curly, single or
# double) and either `says:` or `says,` before the line, e.g. `CINDY says in a soft tone: 'line'`.
_D_SPOKEN_RE = re.compile(
    r'([A-Z][A-Z0-9 .\'\u2019\-]{1,40}?)\s+says\s*'
    r'(in\s+[^:"\u201c\u201d\u2018\u2019]{1,60}?)?\s*[:,]?\s*'
    r'(?:[\u201c"](?P<dq>[^\u201d"]+)[\u201d"]|[\u2018\'](?P<sq>[^\u2019\']+)[\u2019\'])'
)
_BEAT_MARKER_RE = re.compile(
    r"\[\s*(?P<start>\d{1,3}:\d{2}(?::\d{2})?(?:[.,]\d+)?)"
    r"(?:\s*[-\u2013]\s*\d{1,3}:\d{2}(?::\d{2})?(?:[.,]\d+)?)?\s*\]"
)


def _style_block(preset, custom_style=""):
    """Complete look wording for the resolved style.

    "Custom" is the only preset that carries the custom_style field: every named preset
    styles the film on its own and the field is ignored, so text left over from an earlier
    choice cannot leak into a preset's look. A preset name retired from an older workflow
    contributes no wording either, rather than silently picking up a look nobody chose.
    """
    name = str(preset or "").strip()
    if name not in ("", STYLE_NONE):
        return STYLE_PRESETS.get(name, "")
    return _collapse(custom_style or "")


# A preset describes both the look of the frame and, in many cases, the people
# in it. The shared shot-list style is read by every shot, so a sentence such
# as "real people" pulls a person into a shot that has none. These helpers
# split a style into a look (no person or body wording) and the cast sentences
# that belong only to shots which name a character. The full preset still
# styles the screenplay and the character reference sheets.
_STYLE_CUE_RE = re.compile(
    r"\b(?:people|persons?|humans?|characters?|subjects?|figures?|actors?|"
    r"actresses?|men|women|man|woman|children|child|family|families|"
    r"skin|faces?|eyes?|hair|hands?|fingers?|arms?|arm['\u2019]s|"
    r"bodies|body|shoulders?|clothing|wardrobe|costumes?|anatomy|"
    r"thumb|thumbprints?|fingerprints?|sweat|blood|stubble|handling|"
    r"portraits?|likeness|hand-?held)\b",
    re.IGNORECASE,
)
# These are not people cues even though they contain a body word.
_STYLE_SAFE_RE = re.compile(
    r"\b(?:hand[- ](?:made|painted|drawn|printed|crafted|cut|mixed|altered|"
    r"felted|fabricated|tinted|wrought|placed|animated|manipulated|built)|"
    r"by hand|man[- ]made|hair in the gate|hair and emulsion|per face|"
    r"eye[- ]level|eye[- ]line|armatured|body of water)\b",
    re.IGNORECASE,
)
_STYLE_NEGATIVE_CUE_RE = re.compile(
    r"\b(?:no|without|never)\s+(?:any\s+)?(?:people|persons?|humans?|"
    r"characters?|figures?)\b",
    re.IGNORECASE,
)

# Rewrite a mixed sentence so its look survives in a shot with no people. The
# original sentence still travels in the cast layer, so a character shot keeps
# the full wording. Only the visual meaning changes: a skin tone becomes a
# colour tone, a distant subject becomes a distant plane, and so on.
_STYLE_LOOK_REPLACEMENTS = (
    ("Skin shows real pores, fine facial hair, tiny blemishes and true subsurface scattering",
     "Surfaces show fine texture, tiny variations and true light scattering"),
    ("how it creases on a moving body", "how it creases in motion"),
    ("true skin tones", "true colour tones"),
    ("Every shot reads as captured footage of real people in a real place",
     "Every frame reads as captured footage of a real place"),
    ("with no people, ", ""),
    ("with no figures, sets or recognisable objects",
     "with no sets or recognisable objects"),
    ("Figures are elongated and decorative", "Line work is elongated and decorative"),
    ("stylised waves, clouds and figures", "stylised waves, clouds and forms"),
    ("forming silhouetted figures and landscapes",
     "forming silhouetted shapes and landscapes"),
    ("figures as black cut-paper or jointed puppet shapes",
     "black cut-paper or jointed puppet shapes"),
    ("silhouetted figures", "silhouetted shapes"),
    ("Figures are silhouetted", "Shapes are silhouetted"),
    ("crowd forms multiplied", "repeated forms multiplied"),
    ("carving figures out of near-total darkness",
     "carving forms out of near-total darkness"),
    ("faces emerge half-lit", "edges emerge half-lit"),
    ("subject dissolves into atmosphere", "form dissolves into atmosphere"),
    ("key on the subject", "key on the main form"),
    ("a distant subject", "a distant plane"),
    ("warm skin pushed orange", "warm highlights pushed orange"),
    ("glowing skin", "glowing highlights"),
    ("unretouched faces", "unretouched texture"),
    ("shot at human scale so people look small beside them",
     "shot at architectural scale so the machines feel vast"),
    ("Characters are stylized CG models with appealing rounded proportions, "
     "large expressive eyes, simplified faces and clean silhouettes",
     "The design uses appealing rounded proportions, large expressive shapes "
     "and clean silhouettes"),
    ("skin is smooth and softly shaded with a subtle warm subsurface glow, "
     "hair and fur are groomed clumps rather than strands, and clothing is "
     "simplified cloth",
     "surfaces are smooth and softly shaded with a subtle warm glow, fur and "
     "fibres are groomed clumps rather than strands, and cloth is simplified"),
    ("no real skin texture", "no realistic surface texture"),
    ("no realistic skin", "no realistic surface detail"),
    ("no real skin", "no realistic surface detail"),
    ("Characters have small bead or embroidered eyes, stitched seams and "
     "simple felt clothing with visible blanket stitches",
     "Details use small bead or embroidered accents, stitched seams and "
     "simple felt pieces with visible blanket stitches"),
    ("Characters are jointed paper puppets with visible rivets, brass "
     "fasteners or glued tabs at the shoulders, hips and knees",
     "Jointed paper forms have visible rivets, brass fasteners or glued tabs "
     "at the joints"),
    ("Every character, creature, prop and set is built",
     "Every prop and set element is built"),
    ("Every character, prop and set element", "Every prop and set element"),
    ("Characters are gentle and simplified, described by shape and wash "
     "rather than anatomy",
     "Forms are gentle and simplified, described by shape and wash rather "
     "than fine detail"),
    ("Characters are inked on cels", "The artwork is inked on cels"),
    ("never a gradient on the figure", "never a gradient on a form"),
    ("character paint", "cel paint"),
    ("Characters and sets are drawn", "The drawing uses"),
    ("Characters are drawn with confident clean line work",
     "The drawing uses confident clean line work"),
    ("Characters have long-limbed proportions, sharp angular faces, big "
     "reflective eyes and spiky or voluminous hair built from flat shapes",
     "The drawing uses long-limbed proportions, sharp angular shapes, big "
     "reflective highlights and spiky or voluminous forms built from flat shapes"),
    ("characters drawn with warm, simple, rounded line work and expressive "
     "open faces",
     "line work is warm, simple and rounded, with expressive open shapes"),
    ("Characters are small sprites with readable silhouettes, short idle "
     "loops, chunky shaded forms and expressive tiny faces",
     "Sprites are small, with readable silhouettes, short idle loops, chunky "
     "shaded forms and expressive tiny details"),
    ("live actors moved frame by frame like stop-motion puppets",
     "live-action footage moved frame by frame like stop-motion puppets"),
    ("People float, teleport and glide", "Forms float, teleport and glide"),
    ("live-action footage traced frame by frame into drawn figures, keeping "
     "real human motion",
     "live-action footage traced frame by frame into drawn artwork, keeping "
     "naturalistic motion"),
    ("Silhouettes and movement are naturalistic", "Movement is naturalistic"),
    ("pale faces", "pale highlights"),
    ("faces are small and indistinct", "details are small and indistinct"),
    ("Skin is warm, blacks are lifted", "Highlights are warm, blacks are lifted"),
    ("Skin goes waxy and pale", "Highlights go waxy and pale"),
    ("vivid skin", "vivid highlights"),
    ("glowing eyes", "glowing highlights"),
    ("a hand draws and writes in real time",
     "drawing and writing happen in real time"),
    ("noodle limbs with no elbows or knees, pie-cut eyes, white gloves, "
     "bouncing exaggerated motion and simple round bodies",
     "noodle-like curves, round shapes, white accents and bouncing "
     "exaggerated motion"),
    ("cartoonish figures", "cartoonish forms"),
    ("a person floating, an object breathing",
     "an object floating, another object breathing"),
    ("a family in the yard", "a yard"),
    ("the camera briefly losing its subject",
     "the camera briefly losing its framing"),
    ("working lives in real locations", "real locations"),
    ("unglamorous wardrobe and unretouched faces", "unglamorous texture"),
    ("costumes, hair and sets", "textiles, adornment and sets"),
    ("unglamorous wardrobe and unretouched texture", "unglamorous texture"),
    ("objects and faces broken into faceted planes",
     "objects and forms broken into faceted planes"),
    ("green faces", "green forms"),
    ("so figures glow amber", "so shapes glow amber"),
    ("assembled into characters and sets", "assembled into forms and sets"),
    ("with fingers and tools", "with tools"),
    ("finger and brush marks", "tool and brush marks"),
    ("smudged thumb shading", "smudged shading"),
    ("visible thumbprints, tool gouges, fingerprints",
     "visible tool gouges and surface marks"),
    ("mixing and fingerprints", "mixing and surface marks"),
    ("lurid red blood", "lurid red accents"),
    ("sweat drops", "moisture drops"),
    ("dust, sweat, ponchos and stubble", "dust, ponchos and worn leather"),
    ("surfaces show handling", "surfaces show wear"),
    ("Sets and characters are single sheets", "Sets and forms are single sheets"),
    ("fabric clothing", "fabric covering"),
    ("Caricature: faces and bodies exaggerated to a comic extreme, with "
     "oversized noses, chins and hands while the likeness stays recognisable",
     "Caricature: shapes exaggerated to a comic extreme, with oversized "
     "features while the form stays recognisable"),
    ("Chibi and kawaii character design: oversized heads, tiny bodies, huge "
     "sparkling eyes, rounded stubby limbs and simplified features in soft "
     "pastel candy colours",
     "Chibi and kawaii design: oversized shapes, tiny proportions, huge "
     "sparkling highlights, rounded stubby forms and simplified detail in "
     "soft pastel candy colours"),
    ("Raw handheld documentary footage captured on a small consumer camera "
     "or phone.",
     "Raw documentary footage captured on a small consumer camera."),
    ("A single continuous take held at arm's length with visible hand shake, "
     "imperfect framing, late reframes and hunt-for-focus",
     "A single locked-off plate with steady framing and deep focus"),
    ("Everything is unstaged and unglamorous: real people with unretouched "
     "skin, sweat, wrinkles and rumpled everyday clothing, and real rooms",
     "Everything is unstaged and unglamorous: real rooms"),
    ("handheld or on a lightweight tripod", "on a lightweight tripod or a small rig"),
    ("Movement is handheld with awkward zooms",
     "Movement is loose with awkward zooms"),
    ("handheld spontaneity", "spontaneous framing"),
    ("Cinema-verite and found-footage variants keep the same unstaged "
     "handheld capture.",
     "Cinema-verite and found-footage variants keep the same unstaged "
     "documentary capture."),
)


def _style_has_cue(sentence):
    """True when a sentence names a person or a body part."""
    probe = _STYLE_SAFE_RE.sub(" ", str(sentence or ""))
    return bool(_STYLE_CUE_RE.search(probe))


def _style_neutral(sentence):
    """One sentence with its person wording replaced by look wording."""
    text = str(sentence or "")
    for old, new in _STYLE_LOOK_REPLACEMENTS:
        text = re.sub(re.escape(old), new, text, flags=re.IGNORECASE)
    return _collapse(text)


def _style_layers(text):
    """(look, cast) of one style text.

    The look keeps every sentence a shot without people can use, with mixed
    sentences rewritten to remove the person wording. The cast keeps the
    original person sentences for the shots that do name a character. A
    sentence that says there are no people is kept as look wording only, so
    it cannot contradict a character shot.
    """
    clean = _collapse(text)
    if not clean:
        return "", ""
    look, cast = [], []
    for sentence in re.split(r"(?<=[.!?])\s+", clean):
        sentence = sentence.strip()
        if not sentence:
            continue
        if _STYLE_NEGATIVE_CUE_RE.search(sentence):
            neutral = _style_neutral(sentence)
            if not _style_has_cue(neutral):
                look.append(neutral)
            continue
        if not _style_has_cue(sentence):
            look.append(sentence)
            continue
        cast.append(sentence)
        neutral = _style_neutral(sentence)
        if neutral != sentence and not _style_has_cue(neutral):
            look.append(neutral)
    return _collapse(" ".join(look)), _collapse(" ".join(cast))


def _style_look(text):
    """The part of a style a shot with no people can use."""
    return _style_layers(text)[0]


_STYLE_FIRST_SENTENCE_RE = re.compile(r"^(.+?[.!?])(?:\s|$)")
# Long enough to describe a look in one breath, short enough to sit under the dropdown.
_STYLE_DESCRIPTION_MAX = 180


def _style_description(preset):
    """One-line summary of a preset: its opening sentence, capped to a readable line.

    Used as the description shown beside the style_preset dropdown, so the selected look
    is explained without reading the whole prompt.
    """
    name = str(preset or "").strip()
    text = _collapse(STYLE_PRESETS.get(name, ""))
    if not text:
        return ("No preset look: the custom_style text below is the whole look."
                if name in ("", STYLE_NONE) else
                "This entry carries no look wording; the custom_style text alone is used.")
    match = _STYLE_FIRST_SENTENCE_RE.match(text)
    sentence = (match.group(1) if match else text).strip()
    if len(sentence) > _STYLE_DESCRIPTION_MAX:
        # Cut on a clause so the line ends on a whole phrase instead of mid-list.
        clipped = sentence[:_STYLE_DESCRIPTION_MAX]
        for separator in (", ", "; ", " - "):
            boundary = clipped.rfind(separator)
            if boundary > _STYLE_DESCRIPTION_MAX // 2:
                clipped = clipped[:boundary]
                break
        else:
            clipped = clipped.rsplit(" ", 1)[0]
        sentence = clipped.rstrip(" ,;:-") + "."
    return sentence


def _clock_seconds(value):
    """Parse MM:SS[.mmm] or HH:MM:SS[.mmm] into seconds."""
    parts = str(value or "").strip().replace(",", ".").split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"Invalid beat timestamp {value!r}")
    try:
        numbers = [float(part) for part in parts]
    except ValueError as error:
        raise ValueError(f"Invalid beat timestamp {value!r}") from error
    if len(numbers) == 2:
        minutes, seconds = numbers
        return minutes * 60 + seconds
    hours, minutes, seconds = numbers
    return hours * 3600 + minutes * 60 + seconds


def _parse_beat_entries(text):
    """'[00:00.000] a [00:01.500] b' -> [(0.0, 'a'), (1.5, 'b')]; unmarked text is one beat at zero."""
    text = str(text or "")
    markers = list(_BEAT_MARKER_RE.finditer(text))
    if not markers:
        body = _collapse(text).strip(" .,;:")
        return [(0.0, body)] if body else []
    entries = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        body = text[marker.end():end].strip(" \t\r\n.,;:")
        if body:
            entries.append((_clock_seconds(marker.group("start")), body))
    return entries


def _fit_beats_to_duration(entries, duration_seconds):
    """Clamp beat starts into one shot: first at 00:00.000, strictly ascending, inside the duration."""
    duration = max(0.001, float(duration_seconds))
    fitted = []
    for start, text in entries:
        start = min(max(0.0, float(start)), duration - 0.001)
        if not fitted:
            start = 0.0
        elif start <= fitted[-1][0]:
            start = fitted[-1][0] + 0.001
        if start >= duration:
            continue
        fitted.append((start, text))
    return fitted


def _shot_list_action(shot):
    """Action prose for one shot-list line, without the spoken lines the beats carry."""
    text = str(shot.get("action") or shot.get("desc") or "")
    # Strip a spoken clause only when it opens its sentence, so an all-caps asset
    # name ending the previous sentence ("... in WHEELCHAIR. BLAKE says ...") survives.
    kept = []
    for sentence in re.split(r"(?<=[.!?])[  ]+", text):
        sentence = sentence.strip()
        match = _SPOKEN_LINE_RE.match(sentence)
        if match is None:
            kept.append(sentence)
            continue
        remainder = sentence[match.end():].strip()
        if remainder:
            kept.append(remainder)
    text = re.sub(r"<d>.*?</d>", "", " ".join(kept), flags=re.DOTALL | re.IGNORECASE)
    return _collapse(text).strip(" .,;:")


_QUOTE_CHARS = "\"'\u201c\u201d\u2018\u2019"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _speech_key(text):
    """Quote-free, whitespace-collapsed, casefolded text for comparing spoken lines."""
    value = str(text or "")
    for char in _QUOTE_CHARS:
        value = value.replace(char, " ")
    return _collapse(value).casefold()


def _quotes_line(text, line):
    """True when `text` already states `line` verbatim, whatever quotes wrap it."""
    key = _speech_key(line).strip(" .,;:!?")
    return bool(key) and key in _speech_key(text)


def _drop_spoken_line(text, line):
    """Remove the sentence that quotes `line`; the other sentences of the shot survive."""
    if not _quotes_line(text, line):
        return text
    kept = [sentence for sentence in _SENTENCE_SPLIT_RE.split(str(text or "").strip())
            if sentence and not _quotes_line(sentence, line)]
    return _collapse(" ".join(kept)).strip()


def _synthesized_dialogue(block):
    """A DIALOGUE source block -> `SPEAKER says in <delivery>: "line"` in the official wording."""
    line = _collapse(block.get("text")).strip()
    if not line:
        return ""
    speaker = re.sub(r"\s*\(.*?\)", "", str(block.get("speaker", ""))).strip().upper()
    if not speaker:
        return f'"{line}"'
    prefix = f"{speaker} says in an off-screen voiceover" if block.get("voiceover") else f"{speaker} says"
    return f'{prefix}: "{line}"'


def _resolve_shot_coverage(page_shots, source_page):
    """Give every ACTION and DIALOGUE block exactly one shot, and drop repeated prose.

    * A spoken line stays in the FIRST shot whose action already quotes it; later shots
      that quote the same line lose that clause, so the line is delivered exactly once.
    * A line no shot quotes is appended verbatim to the LAST shot that claims its block,
      so overlapping `source_blocks` can never make two shots say the same line.
    * A shot whose remaining action repeats an earlier shot's action is dropped, so an
      action block is staged once instead of twice.

    Returns the kept shots in source order and the set of covered source-block IDs.
    """
    ordered = [shot for _, shot in sorted(
        enumerate(page_shots), key=lambda pair: (min(pair[1]["_content_ids"] or [0]), pair[0]))]

    covered = set()
    for block_id, block in enumerate(source_page, 1):
        if block["type"] != "DIALOGUE":
            continue
        quoters = [shot for shot in ordered if _quotes_line(shot.get("action"), block["text"])]
        if quoters:
            covered.add(block_id)
            for duplicate in quoters[1:]:
                duplicate["action"] = _drop_spoken_line(duplicate["action"], block["text"])
            continue
        claimants = [shot for shot in ordered if block_id in shot["_content_ids"]]
        if claimants:
            clause = _synthesized_dialogue(block)
            if clause:
                claimants[-1]["action"] = f'{claimants[-1]["action"]} {clause}'.strip()
            covered.add(block_id)

    kept, seen = [], set()
    for shot in ordered:
        key = _collapse(shot.get("action")).casefold()
        if not key or key in seen:
            covered.update(shot["_block_ids"])
            continue
        seen.add(key)
        kept.append(shot)
        covered.update(shot["_block_ids"])
    return kept, covered


_CONTINUITY_FIXED_RE = re.compile(r"(?is)\bfixed\s*:\s*(.*?)(?=\bvariable\s*:|$)")


def _continuity_clause(shot, max_words=28):
    """The `FIXED:` half of a shot's continuity mapping, trimmed for a shot-list line.

    The breakdown pass already works out what has to survive the cut (posture, wardrobe
    state, prop in hand, light direction, screen direction); that text used to be
    computed and then never sent to the model.
    """
    text = _collapse(shot.get("continuity") or "")
    match = _CONTINUITY_FIXED_RE.search(text)
    if match:
        text = match.group(1)
    elif re.search(r"(?i)\bvariable\s*:", text):
        return ""
    text = text.strip(" .;,")
    if not text or text.lower().startswith("preserve the current scene state"):
        return ""
    return _short_desc(text, max_words)


def _shot_prompt_line(number, camera, action, continuity="", heading="", style=""):
    """'[Shot N] [scene heading.] <camera phrase> as <action>' — one H3 shot-list line.

    ``style`` carries the cast wording of a style preset. It is added only to
    shots that name a character, so a style sentence about people cannot leak
    into a shot that has none.
    """
    body = _lower_first(_collapse(action).strip(" ."))
    head = _collapse(heading).strip(" .")
    prefix = f"{head}. " if head else ""
    cam = _collapse(camera).strip(" .")
    if not cam:
        line = f"[Shot {number}] {prefix}{body}."
    else:
        cam = _lower_first(cam)
        if re.match(r"^(?:the\s+camera|the\s+shot|camera)\b", cam):
            lead = cam[0].upper() + cam[1:]
            line = f"[Shot {number}] {prefix}{lead}. {body[0].upper() + body[1:]}." if body else f"[Shot {number}] {prefix}{lead}."
        else:
            lead = cam if re.match(r"^(?:a|an|the)\b", cam) else f"{'an' if cam[0].lower() in 'aeiou' else 'a'} {cam}"
            line = f"[Shot {number}] {prefix}{lead} as {body}." if body else f"[Shot {number}] {prefix}{lead}."
    keep = _collapse(continuity).strip(" .;,")
    if keep:
        line += f" Continuity holds: {_lower_first(keep)}."
    cast = _collapse(style).strip(" .")
    if cast:
        line = line.rstrip(".") + f". {cast}."
    return line


def _definition_line(asset, label, traits):
    """One '<Subject n> is NAME in <Picture|Video n>, traits.' line of subject_definitions."""
    traits = str(traits or "").strip(" .")
    if asset["kind"] == KIND_LOCATION:
        # written without the INT./EXT. prefix or the time so a name-based
        # image filter does not match a location, and without an old alias:
        # a renamed location must show its unique current name here.
        loc_name = _LOCATION_TIME_RE.sub(
            "", _LOC_PREFIX_RE.sub("", asset["name"]),
        ).strip() or asset["name"]
        head = f"{label['subject']} is the {loc_name} environment in {label['source']}"
    else:
        head = f"{label['subject']} is {asset['name']} in {label['source']}"
    line = f"{head}, {traits}." if traits else f"{head}."
    if asset["kind"] == KIND_CHARACTER:
        line += " " + CHARACTER_NOTE
    return line


class _Registry:
    """Ordered asset registry: characters -> props -> locations (insertion order inside each kind)."""

    def __init__(self):
        self._assets = []
        self._seq = 0
        self.palette = None  # {"swatches": [{"name","color","role"}], "grade": str}

    def picture_numbers(self):
        """FIXED <Picture N> positions (all references are always connected): characters, then props,
        in registry order; the color palette image follows the last prop (or leads, see PALETTE_AT_START)."""
        imgs = self.ordered({KIND_CHARACTER, KIND_PROP})
        offset = 1 if (self.palette and PALETTE_AT_START) else 0
        nums = {_akey(a): i + 1 + offset for i, a in enumerate(imgs)}
        palette_no = (1 if PALETTE_AT_START else len(imgs) + 1) if self.palette else None
        return nums, palette_no

    def video_numbers(self):
        """FIXED <Video N> positions: locations in registry order."""
        return {_akey(a): i + 1 for i, a in enumerate(self.ordered({KIND_LOCATION}))}

    @staticmethod
    def _key(kind, name):
        n = _norm(name)
        if kind == KIND_LOCATION:
            n = _norm(_LOC_PREFIX_RE.sub("", n))
        return n

    def add(self, kind, name, description="", display=None):
        name_n = _norm(name)
        if not name_n:
            return None
        key = self._key(kind, name_n)
        for a in self._assets:
            if a["kind"] == kind and a["key"] == key:
                if description and not a["description"]:
                    a["description"] = str(description).strip()
                return a
        aliases = []
        if kind == KIND_LOCATION:
            short = _norm(_LOC_PREFIX_RE.sub("", name_n))
            if short and short != name_n:
                aliases.append(short)
        asset = {
            "kind": kind, "name": name_n, "key": key,
            "display": (display or name).strip() if (display or name) else name_n,
            "description": str(description or "").strip(),
            "aliases": aliases, "seq": self._seq,
        }
        self._seq += 1
        self._assets.append(asset)
        return asset

    def ordered(self, kinds=None):
        items = [a for a in self._assets if kinds is None or a["kind"] in kinds]
        return sorted(items, key=lambda a: (KIND_ORDER[a["kind"]], a["seq"]))

    def names(self, kinds=None):
        out = []
        for a in self.ordered(kinds):
            if a["name"] not in out:
                out.append(a["name"])
        return out

    def lookup(self, name, kinds=None):
        n = _norm(name)
        if not n:
            return None
        pool = self.ordered(kinds)
        for a in pool:
            if n == a["name"] or n in [_norm(x) for x in a["aliases"]]:
                return a
        loose = [a for a in pool if n in a["name"] or a["name"] in n]
        return loose[0] if len(loose) == 1 else None

    def collisions(self):
        """Names contained in other names, and exact names shared by assets of
        different kinds, confuse substring-based reference filters."""
        out, seen = [], set()
        pool = self.ordered()
        for a in pool:
            for b in pool:
                if a is b:
                    continue
                if a["name"] == b["name"]:
                    if a["kind"] != b["kind"]:
                        pair = (a["name"], b["name"])
                        if pair not in seen:
                            seen.add(pair)
                            out.append(pair)
                    continue
                if a["name"] in b["name"]:
                    pair = (a["name"], b["name"])
                    if pair not in seen:
                        seen.add(pair)
                        out.append(pair)
        return out

    def resolve_collisions(self):
        """Give every asset a name no other asset's name contains.

        Reference filters match names as substrings, so JACK and
        JACK-IN-THE-BOX would attach both images. When a prop or a location
        contains a character's name, keep the character and rename the longer
        asset: a character's name is a script cue, a voice key and a blocking
        key, so it must stay exact. An exact name shared by different kinds
        keeps the character over a prop or location, and keeps a location over
        a prop; the other asset takes its kind name (PROP or LOCATION). Other
        collisions rename the contained asset with its kind. Every distinct
        old name stays an alias, so the screenplay still resolves. The rename
        happens before the shot list and the project lists are built, so later
        sections never see the pair.
        """
        labels = {
            KIND_CHARACTER: "CHARACTER",
            KIND_PROP: "PROP",
            KIND_LOCATION: "LOCATION",
        }
        renames = []
        for _ in range(50):
            pairs = self.collisions()
            if not pairs:
                break
            short_name, long_name = pairs[0]
            if short_name == long_name:
                # Exact cross-kind name: the character keeps its exact key,
                # and the prop or location takes its kind name. Do not keep
                # the old name as an alias: it is the character's own name and
                # would point the reference matcher back at the character.
                character = next(
                    (a for a in self._assets
                     if a["name"] == short_name and a["kind"] == KIND_CHARACTER),
                    None,
                )
                prop = next(
                    (a for a in self._assets
                     if a["name"] == short_name and a["kind"] == KIND_PROP),
                    None,
                )
                location = next(
                    (a for a in self._assets
                     if a["name"] == short_name and a["kind"] == KIND_LOCATION),
                    None,
                )
                if character is not None:
                    target = prop or location
                elif location is not None:
                    # No character: a place is a stronger name than an object.
                    target = prop
                else:
                    target = None
                if target is None:
                    break
                label = labels.get(target["kind"], str(target["kind"]).upper())
                old_name, old_display = target["name"], target["display"]
                new_name, new_display = label, label.title()
                taken = {a["name"] for a in self._assets if a is not target}
                base, count = new_name, 2
                while new_name in taken:
                    new_name = f"{base} {count}"
                    new_display = f"{new_display} {count}"
                    count += 1
                target["name"] = new_name
                target["display"] = new_display
                target["aliases"] = [
                    alias for alias in target["aliases"]
                    if _norm(alias) != short_name
                ]
                renames.append(
                    (old_name, old_display, new_name, new_display, target["kind"]),
                )
                continue
            short = next(a for a in self._assets if a["name"] == short_name)
            long = next(a for a in self._assets if a["name"] == long_name)
            if (short["kind"] == KIND_CHARACTER
                    and long["kind"] in (KIND_PROP, KIND_LOCATION)):
                old_name, old_display = long["name"], long["display"]
                new_name, new_display = self._renamed_long_asset(long, short)
                if new_name:
                    taken = {a["name"] for a in self._assets if a is not long}
                    base, count = new_name, 2
                    while new_name in taken:
                        new_name = f"{base} {count}"
                        new_display = f"{new_display} {count}"
                        count += 1
                    long["name"] = new_name
                    long["display"] = new_display
                    # A prefix-stripped location alias can equal the
                    # character's name; drop it so the matcher keeps the
                    # character's cue on the character.
                    long["aliases"] = [
                        alias for alias in long["aliases"]
                        if _norm(alias) != short["name"]
                    ]
                    if old_name not in long["aliases"]:
                        long["aliases"].append(old_name)
                    renames.append(
                        (old_name, old_display, new_name, new_display, long["kind"]),
                    )
                    continue
            label = labels.get(short["kind"], str(short["kind"]).upper())
            old_name, old_display = short["name"], short["display"]
            new_name = f"{old_name} ({label})"
            if new_name == old_name:
                break
            short["name"] = new_name
            short["display"] = f"{old_display} ({label})"
            if old_name not in short["aliases"]:
                short["aliases"].append(old_name)
            renames.append(
                (old_name, old_display, new_name, short["display"], short["kind"]),
            )
        return renames

    @staticmethod
    def _renamed_long_asset(asset, short):
        """A prop or location name with a character's name removed."""
        label = "PROP" if asset["kind"] == KIND_PROP else "LOCATION"

        def without(text):
            cleaned = _name_without(text, short["display"])
            return _name_without(cleaned, short["name"])

        if asset["kind"] == KIND_LOCATION:
            working = str(asset["display"] or asset["name"]).strip()
            prefix = ""
            match = _LOC_PREFIX_RE.match(working)
            if match:
                prefix = match.group(0)
                working = working[match.end():]
            suffix = ""
            match = _LOCATION_TIME_RE.search(working)
            if match:
                suffix = working[match.start():]
                working = working[:match.start()]
            core = without(working) or label.title()
            new_display = _norm(f"{prefix}{core}{suffix}")
            new_name = new_display
        else:
            new_display = without(asset["display"] or asset["name"]) or label.title()
            new_name = _norm(new_display) or label
        if short["name"].casefold() in new_name.casefold():
            new_display, new_name = label.title(), label
        return new_name, new_display


def _name_without(text, name):
    """A name with another asset's name and its possessive removed."""
    source = str(text or "")
    if name:
        # Remove the name as a word, not as a piece of a longer word: JACK in
        # RUSTIC JACK-BOX goes, JACK in JACKET stays and falls back below.
        pattern = r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(str(name))
        source = re.sub(pattern, " ", source, flags=re.IGNORECASE)
    source = re.sub(r"['\u2019]s\b", " ", source, flags=re.IGNORECASE)
    source = re.sub(r"\s*[-\u2013\u2014/]+\s*", " ", source)
    source = re.sub(r"[^A-Za-z0-9 ]+", " ", source)
    source = re.sub(r"\s+", " ", source).strip()
    words = source.split()
    stop = {"A", "AN", "THE", "IN", "ON", "AT", "OF", "BY", "WITH", "FROM", "TO"}
    while words and words[0].upper() in stop:
        words.pop(0)
    return " ".join(words)


def _rename_asset_headers(entries, renames, kind):
    """Rewrite one asset list's headers for the renames of that kind.

    The writer applies the whole rename list to each list, so the kind check
    stops a prop or location rename from changing a character's ``Name:``
    header.
    """
    prefixes = {
        KIND_CHARACTER: "Name: ",
        KIND_PROP: "Object Name: ",
        KIND_LOCATION: "Location Name: ",
    }
    prefix = prefixes.get(kind)
    if not prefix:
        return entries
    for _old_name, old_display, _new_name, new_display, renamed_kind in renames:
        if renamed_kind != kind:
            continue
        for index, entry in enumerate(entries):
            first, sep, rest = str(entry).partition("\n")
            if first == prefix + old_display:
                entries[index] = first.replace(
                    old_display, new_display, 1,
                ) + sep + rest
    return entries


def _apply_asset_renames(character_entries, prop_entries, location_entries, renames):
    """Rewrite each asset list with the renames of its own kind."""
    for entries, kind in (
        (character_entries, KIND_CHARACTER),
        (prop_entries, KIND_PROP),
        (location_entries, KIND_LOCATION),
    ):
        _rename_asset_headers(entries, renames, kind)


def _compile_matcher(assets):
    variants = []
    for a in assets:
        for v in [a["name"]] + list(a["aliases"]):
            variants.append((v, a))
    if not variants:
        return None, {}
    variants.sort(key=lambda t: len(t[0]), reverse=True)
    lookup, parts = {}, []
    for v, a in variants:
        lookup.setdefault(_norm(v), a)
        parts.append(r"\s+".join(re.escape(w) for w in v.split()))
    rx = re.compile(r"(?<![A-Za-z0-9])(?:%s)(?![A-Za-z0-9])" % "|".join(parts), re.IGNORECASE)
    return rx, lookup


def _registry_listing(registry, kinds=None, words=45, with_palette=False):
    nums, pal_no = registry.picture_numbers()
    vids = registry.video_numbers()
    groups = [
        (KIND_CHARACTER, "CHARACTERS (reference images, fixed <Picture N>)"),
        (KIND_PROP, "PROPS (reference images, fixed <Picture N>)"),
        (KIND_LOCATION, "LOCATIONS (reference videos, fixed <Video N>)"),
    ]
    out = ["ASSET REGISTRY (global order: characters, then props, then locations; every reference is always attached):"]
    for kind, title in groups:
        if kinds and kind not in kinds:
            continue
        out.append(title + ":")
        items = registry.ordered({kind})
        if not items:
            out.append("  (none)")
        for a in items:
            tag = f"<Video {vids[_akey(a)]}>" if kind == KIND_LOCATION else f"<Picture {nums[_akey(a)]}>"
            d = _asset_summary(a, words)
            out.append(f"  - {a['name']} [{tag}]" + (f": {d}" if d else ""))
    if with_palette and pal_no:
        out.append(f"COLOR PALETTE REFERENCE (reference image <Picture {pal_no}>, always attached, handled automatically): "
                   + ", ".join(s["name"] for s in registry.palette["swatches"]))
    return "\n".join(out)


def _label_preview(registry, assets, include_palette=False):
    """Label table for a set of used assets: Subject numbers per prompt, Picture/Video numbers fixed."""
    nums, pal_no = registry.picture_numbers()
    vids = registry.video_numbers()
    ordered = sorted(assets, key=lambda a: (KIND_ORDER[a["kind"]], a["seq"]))
    bits = []
    for n, a in enumerate(ordered, 1):
        src = f"<Video {vids[_akey(a)]}>" if a["kind"] == KIND_LOCATION else f"<Picture {nums[_akey(a)]}>"
        bits.append(f"{a['name']} = <Subject {n}>/{src}")
    if include_palette and pal_no:
        bits.append(f"COLOR PALETTE = <Subject {len(ordered) + 1}>/<Picture {pal_no}>")
    return "; ".join(bits)


# =============================================================================
#  Text utilities
# =============================================================================
# A spoken line is dialogue whether it is wrapped in <d> tags or in quotes.
# A name inside it is being said, not cited on screen: it keeps its real name
# instead of becoming a <Subject N> label.
_DIALOGUE_RE = re.compile(
    r"(<d>.*?</d>|\"[^\"\n]*\"|\u201c[^\u201d\n]*\u201d)",
    re.DOTALL | re.IGNORECASE,
)
_SUBJ_RE = re.compile(r"<Subject\s+(\d+)>", re.IGNORECASE)
_SRC_RE = re.compile(r"<(?:Picture|Video|Audio)\s+\d+>", re.IGNORECASE)
_BULLET_RE = re.compile(r"^\s*(?:[-*\u2022]+|\d+[.)])\s*")
_MARKER_RE = re.compile(r"\b(%s)\b" % "|".join(RELATIONSHIP_MARKERS), re.IGNORECASE)
_SHOT1_RE = re.compile(r"\[\s*Shot\s*1\s*\]", re.IGNORECASE)
_SECTION_KEYS = ["subject_definitions", "summary", "retention_analysis",
                 "detailed_description", "overall_soundscape", "non_diegetic_music"]
_SECTION_RE = re.compile(
    r"(?im)^[ \t>*#_`\-]*(?:\d+[.)][ \t]*)?(subject[ _-]*definitions|summary|retention[ _-]*analysis|"
    r"detailed[ _-]*description|integrated[ _-]*multimodal[ _-]*description|overall[ _-]*soundscape|"
    r"non[ _-]*diegetic[ _-]*music)[ \t*_`]*(?::[ \t*_`]*|[ \t]*(?=$))")


def _map_outside_dialogue(text, fn):
    parts = _DIALOGUE_RE.split(text or "")
    return "".join(p if i % 2 else fn(p) for i, p in enumerate(parts))


def _strip_fences(text):
    t = str(text or "")
    t = re.sub(r"```[a-zA-Z]*", "", t)
    return t.replace("```", "").strip()


def _clean_block(text):
    t = str(text or "").replace("\r", "")
    t = t.replace("**", "").replace("|", "-")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _clean_voice_description(text):
    """One line of audible-only prose, safe as a ``Voice:`` entry line."""
    t = " ".join(_clean_block(text).split())
    if len(t) > 400:
        t = t[:400].rsplit(" ", 1)[0].rstrip(" ,;:.") + "."
    return t


def _parse_sections(text):
    t = _strip_fences(text)
    matches = list(_SECTION_RE.finditer(t))
    out = {}
    for i, m in enumerate(matches):
        name = re.sub(r"[ _-]+", "_", m.group(1).lower())
        if name == "integrated_multimodal_description":
            name = "detailed_description"
        end = matches[i + 1].start() if i + 1 < len(matches) else len(t)
        out.setdefault(name, t[m.end():end].strip())
    return out


def _parse_fields(text, keys):
    """'Label: value - Label: value' text -> {lowercase label: value} (tolerates unknown labels and '$' typos)."""
    t = str(text or "").strip()
    wanted = {k.lower() for k in keys}
    out = {}
    # segment on ' - ' only where a 'Label:' follows, so hyphens inside values are kept
    segments = re.split(r"\s[-\u2013\u2014]\s+(?=[A-Z$][A-Za-z$&' /]{1,40}:\s)", t)
    for seg in segments:
        m = re.match(r"^\s*([A-Za-z$][A-Za-z$&' /]{1,40}?)\s*:\s*(.*)$", seg, re.DOTALL)
        if not m:
            continue
        label = m.group(1).replace("$", "s").strip().lower()
        val = m.group(2).strip().rstrip("|").strip()
        val = re.sub(r"\s*[-\u2013\u2014]\s*$", "", val).strip()
        if label in wanted:
            out.setdefault(label, val)
    if out:
        return out
    # fallback: scan for the known keys anywhere in the text
    alt = "|".join(re.escape(k) for k in sorted(keys, key=len, reverse=True))
    rx = re.compile(r"(?i)(?<![A-Za-z])(%s)\s*:\s*" % alt)
    ms = list(rx.finditer(" " + t))
    t2 = " " + t
    for i, m in enumerate(ms):
        end_i = ms[i + 1].start() if i + 1 < len(ms) else len(t2)
        val = t2[m.end():end_i].strip().rstrip("|").strip()
        val = re.sub(r"\s*[-\u2013\u2014]\s*$", "", val).strip()
        out.setdefault(m.group(1).lower(), val)
    return out


def _parse_header_entries(text, keys):
    """'Name: X - description |' style entries -> [(NAME, description), ...] (names uppercased)."""
    out = []
    if not text:
        return out
    alt = "|".join(re.escape(k) for k in keys)
    for chunk in _strip_fences(text).split("|"):
        c = chunk.strip()
        if not c:
            continue
        m = re.match(r"(?is)^\W*(?:%s)\s*:\s*([^\n]+?)\s+[-\u2013\u2014]\s+(.*)$" % alt, c)
        if m:
            name, desc = m.group(1), m.group(2)
        else:
            m2 = re.match(r"(?is)^\W*(?:%s)\s*:\s*([^-\n\u2013\u2014]+)[-\u2013\u2014:]?\s*(.*)$" % alt, c)
            if not m2:
                continue
            name, desc = m2.group(1), m2.group(2)
        name = name.strip().strip("*").strip()
        if name:
            out.append((name, desc.strip()))
    return out


def _parse_json_objects(text):
    t = _strip_fences(text)
    t = re.sub(r",\s*([}\]])", r"\1", t)
    dec = json.JSONDecoder()
    i, out = 0, []
    while True:
        j = t.find("{", i)
        if j < 0:
            break
        try:
            obj, end = dec.raw_decode(t[j:])
            if isinstance(obj, dict):
                out.append(obj)
            i = j + end
        except Exception:
            i = j + 1
    return out


def _with_trigger(text, trigger_words):
    tw = (trigger_words or "").strip().rstrip(".")
    text = (text or "").strip()
    if not tw:
        return text
    return f"{tw}. {text}".strip()


# =============================================================================
#  Label resolution
# =============================================================================
def _scan_mentions(text, rx, lookup, found, exclude=None):
    if rx is None or not text:
        return

    def scan(p):
        for m in rx.finditer(p):
            a = lookup.get(_norm(m.group(0)))
            if a and (exclude is None or _akey(a) != exclude):
                found[_akey(a)] = a
        return p

    _map_outside_dialogue(text, scan)


def _apply_labels(text, rx, lookup, labels, skip_key=None):
    if rx is None or not text:
        return text or ""

    def rep(m):
        a = lookup.get(_norm(m.group(0)))
        if a and _akey(a) in labels and _akey(a) != skip_key:
            return labels[_akey(a)]["subject"]
        return m.group(0)

    return _map_outside_dialogue(text, lambda p: rx.sub(rep, p))


def _parse_asset_lines(block, rx, lookup):
    """{asset_key: (asset, text_after_name)} for lines whose FIRST asset mention identifies the line's asset."""
    out = {}
    if not block or rx is None:
        return out
    for raw in block.splitlines():
        line = _BULLET_RE.sub("", raw.strip())
        if not line or line.lower().strip(". ") in ("none", "n/a"):
            continue
        # Generated definitions are formatted as NAME: traits. Resolve the leading
        # name before scanning the traits, which may mention another asset name.
        candidate = line.split(":", 1)[0].strip()
        a = lookup.get(_norm(candidate))
        if a is None:
            m = rx.search(line)
            if not m:
                continue
            a = lookup.get(_norm(m.group(0)))
            if a is None:
                continue
            rest = line[m.end():]
        else:
            rest = line[len(candidate):]
        if _akey(a) not in out:
            out[_akey(a)] = (a, rest)
    return out


def _clean_traits(rest):
    t = (rest or "").strip()
    t = re.sub(r"^\s*(?:\([^)]*\))?\s*(?:[:\-\u2013\u2014]|\bis\b|\bare\b)\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^\s*(?:the\s+)?environment\b\s*[:,\-]?\s*", "", t, flags=re.IGNORECASE)
    t = _SRC_RE.sub("", t)
    t = re.sub(r"\b(?:in|from)\s*[,;:]\s*", "", t)
    return _collapse(t).strip(" .,;:-")


def _clean_retention(rest):
    r = rest or ""
    m = _MARKER_RE.search(r)
    marker = m.group(1).lower() if m else "fully_preserved"
    reason = r[m.end():] if m else r
    reason = re.sub(r"^\s*[-\u2013\u2014:]+\s*", "", reason)
    if not m:
        reason = re.sub(r"^\s*\([^)]*\)\s*[:\-]?\s*", "", reason)
    return marker, _collapse(reason).strip(" .,;:-")


def _demote_labels(sec, rx, lookup):
    """If the model wrote <Subject N> numbers anyway, turn them back into asset names so numbering can be recomputed."""
    sec = dict(sec)
    if rx is None:
        return sec
    label_to_name = {}
    new_lines = []
    for line in sec.get("subject_definitions", "").splitlines():
        m = _SUBJ_RE.search(line)
        if m:
            mm = rx.search(line[m.end():])
            if mm:
                label_to_name[m.group(1)] = lookup[_norm(mm.group(0))]["name"]
        n = re.match(
            r"^\s*(?:[-*]\s*)?<Subject\s+\d+>\s*(?:is|=|:)?\s*(?:the\s+)?(.+?)\s+in\s+<(?:Picture|Video|Audio)\s+\d+>\s*[,:;]?\s*(.*)$",
            line, re.IGNORECASE)
        new_lines.append(f"{n.group(1)}: {n.group(2)}" if n else line)
    sec["subject_definitions"] = "\n".join(new_lines)
    if label_to_name:
        for k in list(sec):
            sec[k] = _SUBJ_RE.sub(lambda m: label_to_name.get(m.group(1), m.group(0)), sec[k])
    return sec


def _lower_first(text):
    t = text.strip()
    if not t:
        return t
    first = t.split(" ", 1)[0]
    if first in ("A", "An", "The") or (len(first) > 1 and first[0].isupper() and first[1:].islower()):
        return t[0].lower() + t[1:]
    return t


def _to_t2va_text(style, body, sound, music, trigger_words=""):
    inner = " ".join(p.strip() for p in (style, body) if p and p.strip())
    inner = _with_trigger(inner, trigger_words)
    return ("integrated_multimodal_description: [Shot 1] " + inner + "\n\n"
            "overall_soundscape: " + sound + "\n\n"
            "non_diegetic_music: " + music)


_NO_PEOPLE_RE = re.compile(r"\b(?:no|without)\s+(?:humans?|people|persons?)\b|\b(?:void|empty)\s+of\s+(?:all\s+)?people\b",
                           re.IGNORECASE)


def _assemble_reference_prompt(sections, registry, allowed_kinds, trigger_words="", still=False,
                               no_people=False, default_soundscape="Natural ambient sound that fits the scene.",
                               include_palette=False, force_assets=None, style_prefix=""):
    """
    Turn a name-based six-section draft into the final MiniMax-H3 prompt.

    * Which assets are used is decided by which registry NAMES appear in the draft.
    * <Subject N> / <Picture N> / <Video N> are assigned HERE (never by the LLM): registry order is
      characters -> props -> locations; characters+props are pictures, locations are videos.
    * With zero used assets the prompt is emitted in the base (no-reference) T2VA format instead.
    Returns dict(text, used, labels, warnings).
    """
    warnings = []
    assets = registry.ordered(allowed_kinds)
    rx, lookup = _compile_matcher(assets)

    sec = {k: _clean_block(sections.get(k, "")) for k in _SECTION_KEYS}
    sec = _demote_labels(sec, rx, lookup)
    for k in sec:
        sec[k] = _SUBJ_RE.sub("", _SRC_RE.sub("", sec[k]))

    defs = _parse_asset_lines(sec["subject_definitions"], rx, lookup)
    rets = _parse_asset_lines(sec["retention_analysis"], rx, lookup)

    # --- which assets are really used (a line's own leading name does not count as a use)
    found = {}
    for text in (sec["summary"], sec["detailed_description"], sec["overall_soundscape"], sec["non_diegetic_music"]):
        _scan_mentions(text, rx, lookup, found)
    for key, (a, rest) in list(defs.items()) + list(rets.items()):
        _scan_mentions(rest, rx, lookup, found, exclude=key)
    force_keys = {_akey(a) for a in (force_assets or [])}
    used = [a for a in assets if _akey(a) in found or _akey(a) in force_keys]
    for key, (a, _) in defs.items():
        if _akey(a) not in found and _akey(a) not in force_keys:
            warnings.append(f"{a['name']} was defined but never used in the shot; dropped")

    # --- labels: Subject = per-prompt order (characters, props, locations, palette); Picture/Video = FIXED
    # positions in the global registry, because every reference is always connected
    nums, pal_no = registry.picture_numbers()
    vids = registry.video_numbers()
    labels = {}
    for n, a in enumerate(used, 1):
        src = f"<Video {vids[_akey(a)]}>" if a["kind"] == KIND_LOCATION else f"<Picture {nums[_akey(a)]}>"
        labels[_akey(a)] = {"subject": f"<Subject {n}>", "source": src, "asset": a}
    palette = registry.palette if (include_palette and registry.palette and pal_no) else None
    pal_label = ({"subject": f"<Subject {len(used) + 1}>", "source": f"<Picture {pal_no}>"} if palette else None)

    def L(t):
        return _apply_labels(t, rx, lookup, labels)

    # --- detailed description (style opening, single [Shot 1])
    dd = L(sec["detailed_description"])
    m = _SHOT1_RE.search(dd)
    if m:
        style, body = _collapse(dd[:m.start()]), _collapse(dd[m.end():])
    else:
        style, body = "", _collapse(dd)
        warnings.append("detailed_description had no [Shot 1] marker; one was added")
    if no_people and not _NO_PEOPLE_RE.search(body):
        body = f"{body} {NO_PEOPLE_SENTENCE}".strip()
    if still and "frozen still frame" not in body.lower():
        body = f"{body} {STILL_FRAME_SENTENCE}".strip()

    sound = _collapse(L(sec["overall_soundscape"])) or default_soundscape
    music = _collapse(L(sec["non_diegetic_music"]))
    if not music or music.lower().strip(". ") in ("none", "n/a", "na"):
        music = "N/A"

    # --- no references -> base T2VA format
    if not used and not palette:
        return {"text": _to_t2va_text(style, body, sound, music, trigger_words),
                "used": [], "labels": labels, "warnings": warnings}

    # --- subject_definitions
    def_lines = []
    for a in used:
        traits = ""
        if _akey(a) in defs:
            traits = _apply_labels(_clean_traits(defs[_akey(a)][1]), rx, lookup, labels, skip_key=_akey(a))
        if not traits:
            traits = _asset_summary(a, 30)
            if _akey(a) not in defs:
                warnings.append(f"{a['name']} had no definition line; used its registry description")
        def_lines.append(_definition_line(a, labels[_akey(a)], _lower_first(traits).strip(" .")))

    # --- retention_analysis
    ret_lines = []
    for a in used:
        lb = labels[_akey(a)]
        marker, reason = ("fully_preserved", "")
        if _akey(a) in rets:
            marker, reason = _clean_retention(rets[_akey(a)][1])
            reason = L(reason)
        if not reason:
            reason = "the referenced appearance is retained"
        ret_lines.append(f"{lb['subject']} (appears in [Shot 1]): {marker} - {_lower_first(reason).strip(' .')}.")

    if palette:
        names = ", ".join(s["name"] for s in palette["swatches"])
        pdef = (f"{pal_label['subject']} is the color palette reference in {pal_label['source']}, a single row of "
                f"{len(palette['swatches'])} flat color swatches ({names}).")
        grade = (palette.get("grade") or "").strip().rstrip(".")
        if grade:
            pdef += f" {grade}."
        pdef += " Only its colors and tonal look are used, never the swatch layout."
        def_lines.append(pdef)
        ret_lines.append(f"{pal_label['subject']} (appears in [Shot 1]): attribute_transfer - its colors, contrast and tonal grade "
                         f"are transferred to the lighting, set, wardrobe and skin tones across the entire frame; the swatch layout never appears.")

    # --- summary
    summary = _collapse(L(sec["summary"]))
    summary = re.sub(r"^\s*\[[^\]]*\]\s*", "", summary)
    if not summary:
        summary = "A single continuous shot built from " + ", ".join(labels[_akey(a)]["subject"] for a in used) + "."
    if palette:
        summary = f"{summary} {pal_label['subject']} sets the color palette for the whole frame.".strip()
    summary = "[reference generation] " + summary

    if style_prefix:
        style = f"{style_prefix} {style}".strip() if style else style_prefix
    style = _with_trigger(style, trigger_words)
    if palette:
        style = ((style + " ") if style else "") + f"The color palette, contrast and grade of the whole frame follow {pal_label['subject']}."
    dd_text = (style + "\n" if style else "") + "[Shot 1] " + body

    text = "\n\n".join([
        "subject_definitions:\n" + "\n".join(def_lines),
        "summary:\n" + summary,
        "retention_analysis:\n" + "\n".join(ret_lines),
        "detailed_description:\n" + dd_text,
        "overall_soundscape:\n" + sound,
        "non_diegetic_music:\n" + music,
    ])
    return {"text": text, "used": used, "labels": labels, "warnings": warnings}


# ---------------------------------------------------- camera continuity (no jump cuts)
# Two neighbouring shots that keep BOTH the same shot size and the same camera angle read as
# a jump cut: every shot is generated from the same style block and the same subject
# definitions, so identical camera text renders nearly identical frames. The breakdown model
# writes each `camera` field on its own, so nothing stops it from repeating a setup;
# _vary_camera() is the deterministic backstop that runs before the shot list is assembled.
_CAMERA_SIZES = ("extreme wide", "wide", "full", "medium wide", "medium",
                 "medium close", "close", "extreme close")
_CAMERA_SIZE_PATTERNS = (
    ("extreme wide", r"extreme[\s-]+wide(?:[\s-]+shot)?|\bE\.?W\.?S\.?\b|aerial\s+(?:shot|view)"),
    ("extreme close", r"extreme[\s-]+close(?:[\s-]*up)?|\bE\.?C\.?U\.?\b|macro\s+shot"),
    ("medium close", r"medium[\s-]+close(?:[\s-]*up)?|\bM\.?C\.?U\.?\b"),
    ("medium wide", r"medium[\s-]+wide(?:[\s-]+shot)?"),
    ("close", r"close(?:[\s-]*up)?|\bC\.?U\.?\b|tight\s+(?:shot|framing|on)\b|insert\s+shot|detail\s+shot"),
    ("full", r"full[\s-]+(?:body\s+)?shot|cowboy\s+shot"),
    ("wide", r"(?:wide|long|establishing)[\s-]+(?:angle\s+)?shot|\bwide\b"),
    ("medium", r"medium[\s-]+(?:shot|two[\s-]?shot)|\bmid[\s-]+shot\b|\bmedium\b"),
)
_CAMERA_ANGLE_PATTERNS = (
    ("low angle", r"low[\s-]+angle|worm'?s[\s-]*eye|from\s+below|looking\s+up\b"),
    ("high angle", r"high[\s-]+angle|top[\s-]+down|overhead|from\s+above|looking\s+down\b"),
    ("over-the-shoulder", r"over[\s-]+the[\s-]+shoulder|\bO\.?T\.?S\.?\b"),
    ("dutch angle", r"dutch[\s-]+(?:angle|tilt)|canted\s+(?:framing|angle|horizon)"),
    ("eye-level", r"eye[\s-]*level|at\s+eye\s+height|straight[\s-]+on|dead[\s-]+on"),
)
_CAMERA_SIZE_TEXT = {
    "extreme wide": "extreme wide shot", "wide": "wide shot", "full": "full shot",
    "medium wide": "medium wide shot", "medium": "medium shot",
    "medium close": "medium close-up", "close": "close-up", "extreme close": "extreme close-up",
}
# Inline wording replaces an existing phrase; the tail wording is appended to a camera line
# that never named an angle, so both read as normal camera language.
_CAMERA_ANGLE_TEXT = {"eye-level": "eye-level", "low angle": "low-angle", "high angle": "high-angle",
                      "over-the-shoulder": "over-the-shoulder", "dutch angle": "Dutch-angle"}
_CAMERA_ANGLE_TAIL = {"eye-level": "at eye level", "low angle": "from a low angle",
                      "high angle": "from a high angle", "over-the-shoulder": "over-the-shoulder",
                      "dutch angle": "at a Dutch angle"}
# Neutral reframes only: they change the angle without crossing to the other side of the
# action line, so screen direction never mirrors across the cut.
_CAMERA_ANGLE_ALTERNATES = {
    "eye-level": ("low angle", "high angle", "over-the-shoulder"),
    "low angle": ("eye-level", "high angle", "over-the-shoulder"),
    "high angle": ("eye-level", "low angle", "over-the-shoulder"),
    "over-the-shoulder": ("low angle", "eye-level", "high angle"),
    "dutch angle": ("eye-level", "low angle", "high angle"),
}
_CAMERA_TIGHT_WORDS = re.compile(
    r"\b(?:hands?|fingers?|thumbs?|eyes?|eyelids?|face|lips?|mouth|jaw|tears?|smiles?|frowns?|"
    r"knuckles?|grip|ring|coin|needle|blade|screen|photograph|photo|letter|key|bullets?|blood|"
    r"wounds?|scars?|tattoos?|symbol|whispers?|kiss)\b")
_CAMERA_WIDE_WORDS = re.compile(
    r"\b(?:rooms?|halls?|hallways?|corridors?|streets?|alleys?|fields?|valleys?|desert|cities|city|"
    r"skyline|sky|crowds?|army|forest|hills?|ocean|sea|river|horizon|landscape|warehouse|rooftop|"
    r"buildings?|arena|stadium|stage|walkway|platform|bridges?|squares?|marketplace)\b")


def _camera_size(camera):
    """(canonical shot size, match) for a camera phrase; medium when it names no size."""
    for name, pattern in _CAMERA_SIZE_PATTERNS:
        found = re.search(pattern, camera, re.IGNORECASE)
        if found:
            return name, found
    return "medium", None


def _camera_angle(camera):
    """(canonical camera angle, match) for a camera phrase; eye-level when none is named."""
    for name, pattern in _CAMERA_ANGLE_PATTERNS:
        found = re.search(pattern, camera, re.IGNORECASE)
        if found:
            return name, found
    return "eye-level", None


def _camera_fits_action(shot, size):
    """False when the shot's own action text rules this framing out."""
    action = str(shot.get("action") or shot.get("desc") or "").lower()
    tight = bool(_CAMERA_TIGHT_WORDS.search(action))
    wide = bool(_CAMERA_WIDE_WORDS.search(action))
    index = _CAMERA_SIZES.index(size)
    if index >= _CAMERA_SIZES.index("medium close") and wide and not tight:
        return False
    if index <= _CAMERA_SIZES.index("full") and tight and not wide:
        return False
    return True


def _camera_step(size, direction):
    """Next rung on the size ladder, reversing direction at either end."""
    index = _CAMERA_SIZES.index(size) + direction
    if 0 <= index < len(_CAMERA_SIZES):
        return _CAMERA_SIZES[index], direction
    return _CAMERA_SIZES[_CAMERA_SIZES.index(size) - direction], -direction


def _match_case(replacement, original):
    return replacement[:1].upper() + replacement[1:] if original[:1].isupper() else replacement


def _reframe_camera(camera, size_match, angle_match, new_size, new_angle):
    """Rewrite only the size and/or angle wording; motion, amplitude and speed stay intact."""
    text = camera.strip()
    edits, tails = [], []
    if new_size:
        if size_match is not None:
            edits.append((size_match.span(), _match_case(_CAMERA_SIZE_TEXT[new_size], size_match.group())))
        else:
            tails.append(_CAMERA_SIZE_TEXT[new_size])
    if new_angle:
        if angle_match is not None:
            edits.append((angle_match.span(), _match_case(_CAMERA_ANGLE_TEXT[new_angle], angle_match.group())))
        else:
            tails.append(_CAMERA_ANGLE_TAIL[new_angle])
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


def _vary_camera(shots, warnings=None):
    """Keep consecutive shots from sharing both a shot size and a camera angle.

    A cut that keeps the framing and the angle unchanged reads as a jump cut. When two
    neighbours agree on both, one of them moves: the angle when the action fixes the size,
    otherwise one rung on the size ladder. The rewrite happens in place so the shot list, the
    story beats and the logs all describe the same framing. Returns the same shot list.
    """
    previous, previous_number, direction = None, None, 1
    for shot in shots:
        camera = _collapse(shot.get("camera") or "")
        if not camera:                      # no camera text: nothing to preserve or repeat
            previous, previous_number = None, None
            continue
        size, size_match = _camera_size(camera)
        angle, angle_match = _camera_angle(camera)
        if previous is not None and (size, angle) == previous:
            stepped, next_direction = _camera_step(size, direction)
            new_size = new_angle = None
            if _camera_fits_action(shot, stepped):
                new_size, direction = stepped, next_direction
            else:
                new_angle = _CAMERA_ANGLE_ALTERNATES[angle][0]
            reframed = _reframe_camera(camera, size_match, angle_match, new_size, new_angle)
            shot["camera"] = reframed
            size, size_match = _camera_size(reframed)
            angle, angle_match = _camera_angle(reframed)
            if warnings is not None:
                warnings.append(
                    f"shot {shot.get('shot', '?')} repeated the framing of shot {previous_number} "
                    f"({previous[0]}, {previous[1]}); reframed to {size}, {angle}")
        previous, previous_number = (size, angle), shot.get("shot")
    return shots


def _continuation_camera(previous_camera):
    """Camera text for a shot the breakdown had to synthesize: step away from its neighbour."""
    previous_camera = _collapse(previous_camera)
    if not previous_camera:
        return "Static shot, medium shot, at eye level."
    size, _ = _camera_size(previous_camera)
    angle, _ = _camera_angle(previous_camera)
    stepped, _ = _camera_step(size, 1)
    return f"Static shot, {_CAMERA_SIZE_TEXT[stepped]}, {_CAMERA_ANGLE_TAIL[angle]}."


def _shot_names_character(shot, rx, lookup):
    """True when the shot's own cast or text names a registered character."""
    lookup = lookup or {}
    for item in shot.get("characters") or []:
        asset = item if isinstance(item, dict) else lookup.get(_norm(str(item)))
        if isinstance(asset, dict) and asset.get("kind") == KIND_CHARACTER:
            return True
    found = {}
    for text in (shot.get("action") or "", shot.get("desc") or "",
                 shot.get("camera") or ""):
        _scan_mentions(text, rx, lookup, found)
    return any(a.get("kind") == KIND_CHARACTER for a in found.values())


_DIEGETIC_SOUNDSCAPE_PREFIX = "Diegetic sounds only: "


def _diegetic_soundscape_text(value, fallback="quiet room tone"):
    """Normalise one shot's soundscape to diegetic-only wording with a final stop."""
    text = _collapse(value).strip(" .,;:")
    if re.match(r"^diegetic sounds only\b", text, re.IGNORECASE):
        if ":" in text:
            head, _, rest = text.partition(":")
            prefix = ((head.strip() + ": ") if head.strip()
                      else _DIEGETIC_SOUNDSCAPE_PREFIX)
            text = rest.strip()
        else:
            prefix = _DIEGETIC_SOUNDSCAPE_PREFIX
            text = re.sub(r"^diegetic sounds only\s*", "", text,
                          flags=re.IGNORECASE).strip()
    else:
        prefix = _DIEGETIC_SOUNDSCAPE_PREFIX
    text = text or _collapse(fallback) or "quiet room tone"
    return prefix + text.strip(" .,;:") + "."


def _shot_foley_cues(action, heading=""):
    """Concrete diegetic Foley cues drawn from one shot's own visible action."""
    text = _collapse(action)
    low = text.casefold()
    place = _collapse(heading).casefold()
    where = (low + " " + place).strip()
    cues = []
    seen = set()

    def add(position, phrase):
        phrase = _collapse(phrase).strip(" .,;:")
        key = phrase.casefold()
        if not phrase or key in seen:
            return
        seen.add(key)
        cues.append((position if isinstance(position, int) else 0, phrase))

    step = re.search(
        r"\b(?:walks?|walking|walked|paces?|pacing|paced|strides?|striding|"
        r"strode|runs?|running|hurries|hurrying|hurried|rushes?|rushing|"
        r"rushed|crosses?|crossing|crossed|enters?|entering|entered|exits?|"
        r"exiting|exited|approaches?|approaching|approached|climbs?|climbing|"
        r"climbed|descends?|descending|descended|tiptoes?|tiptoeing|marches?|"
        r"marching|stomps?|stomping|shuffles?|shuffling|wanders?|wandering|"
        r"footsteps?)\b",
        low,
    )
    if step:
        phrase = "footsteps"
        for pattern, candidate in (
            (r"\b(?:stairs?|staircase|stairwell)\b", "footsteps on the stairs"),
            (r"\bgravel\b", "footsteps crunch on gravel"),
            (r"\bsnow\b", "footsteps crunch in the snow"),
            (r"\bgrass\b", "footsteps brush through the grass"),
            (r"\bmud\b", "footsteps squelch through the mud"),
            (r"\bsand\b", "footsteps on the sand"),
            (r"\b(?:pavement|sidewalk)\b", "footsteps on the pavement"),
            (r"\b(?:street|road|asphalt)\b", "footsteps on the road"),
            (r"\b(?:tiles?|linoleum)\b", "footsteps on the tile"),
            (r"\b(?:wooden floor|wood floor|floorboards?|boards?)\b",
             "footsteps on the wooden floor"),
            (r"\bconcrete\b", "footsteps on concrete"),
        ):
            if re.search(pattern, where):
                phrase = candidate
                break
        if phrase == "footsteps" and re.match(r"\s*(?:INT|I/E)", place):
            phrase = "footsteps on the floor"
        add(step.start(), phrase)

    rain = re.search(r"\brain(?:s|drops?|water|storm)?\b|\braining\b", low)
    if rain:
        if re.search(r"\b(?:windscreen|windshield)\b", where):
            phrase = "rain drums on the windscreen"
        elif re.search(r"\b(?:window|windowpane|glass|pane)\b", where):
            phrase = "rain taps on the window glass"
        elif re.search(r"\broof(?:s|top)?\b", where):
            phrase = "rain drums on the roof"
        elif re.search(r"\b(?:pavement|sidewalk|street|road|ground|asphalt)\b", where):
            surface = next(
                (name for name in ("pavement", "sidewalk", "street", "road", "ground")
                 if re.search(r"\b" + name + r"\b", where)),
                "ground",
            )
            phrase = "rain patters on the " + surface
        elif re.search(r"\b(?:leaves|trees|foliage|branches)\b", where):
            phrase = "rain patters on the leaves"
        elif re.search(r"\b(?:car|truck|van|taxi|bus)\b", where):
            phrase = "rain drums on the car roof"
        else:
            phrase = "rain falls steadily"
        add(rain.start(), phrase)

    utensils = re.search(
        r"\b(cutlery|forks?|knives|knife|spoons?|chopsticks)\b", low
    )
    utensil_phrase = ""
    if utensils:
        noun = utensils.group(1).casefold()
        if noun == "knives":
            noun = "knife"
        surface = next(
            (name for name in ("plate", "dish", "bowl", "table", "counter",
                               "desk", "tray", "sink")
             if re.search(r"\b" + name + r"\b", low)),
            "",
        )
        if re.search(r"\b(?:stir|stirs|stirring|stirred)\b", low) and re.search(
            r"\b(?:cup|mug|glass|bowl|pot|pan)\b", low
        ):
            phrase = "spoon clinks against a cup as it stirs"
        elif noun == "cutlery":
            if surface in ("plate", "dish", "bowl"):
                phrase = "cutlery clinks against the " + surface
            elif surface:
                phrase = "cutlery clinks onto the " + surface
            else:
                phrase = "cutlery clinks"
        elif surface in ("plate", "dish", "bowl"):
            phrase = noun + " clinks against the " + surface
        elif surface:
            phrase = noun + " clinks onto the " + surface
        else:
            phrase = noun + " clinks"
        utensil_phrase = phrase
        add(utensils.start(), phrase)

    cup = re.search(
        r"\b(cups?|mugs?|glasses|teacups?|goblets?|bottles?|flasks?|jars?)\b", low
    )
    if cup:
        forms = {
            "cups": "cup", "mugs": "mug", "glasses": "glass",
            "teacups": "teacup", "goblets": "goblet", "bottles": "bottle",
            "flasks": "flask", "jars": "jar",
        }
        noun = cup.group(1).casefold()
        noun = forms.get(noun, noun)
        surface = next(
            (name for name in ("table", "counter", "desk", "shelf", "saucer",
                               "tray", "floor", "sink")
             if re.search(r"\b" + name + r"\b", low)),
            "",
        )
        phrase = ""
        if re.search(r"\b(?:stir|stirs|stirring|stirred)\b", low):
            phrase = "spoon clinks against the " + noun
        elif re.search(
            r"\b(?:pour|pours|pouring|poured|fill|fills|filling|filled)\b", low
        ):
            phrase = "liquid pours into the " + noun
        elif re.search(
            r"\b(?:put|puts|putting|set|sets|setting|place|places|placing|"
            r"rest|rests|resting|drop|drops|dropping|land|lands|landing|"
            r"clink|clinks|clinking|tap|taps|tapping)\b", low
        ):
            phrase = noun + ((" clinks onto the " + surface) if surface
                             else " clinks down")
        elif re.search(
            r"\b(?:lift|lifts|lifting|lifted|pick|picks|picking|picked|"
            r"raise|raises|raising|raised|grab|grabs|grabbing|grabbed|"
            r"snatch|snatches|snatching|snatched|take|takes|taking|took)\b",
            low,
        ):
            phrase = noun + ((" scrapes softly on the " + surface) if surface
                             else " scrapes softly")
        if phrase:
            add(cup.start(), phrase)

    dishes = re.search(
        r"\b(plates?|saucers?|bowls?|dishes|dish|trays?|pans?|pots?)\b", low
    )
    if (dishes and not (cup and cup.start() == dishes.start())
            and not (utensil_phrase and any(
                word in utensil_phrase for word in ("plate", "dish", "bowl")
            ))):
        if re.search(
            r"\b(?:set|sets|put|puts|place|places|stack|stacks|stacking|"
            r"drop|drops|clatter|clatters|clattering|wash|washes|washing|"
            r"scrub|scrubs|scrape|scrapes|lift|lifts|pick|picks|carry|carries)\b",
            low,
        ):
            forms = {
                "plates": "plate", "saucers": "saucer", "bowls": "bowl",
                "dishes": "dish", "trays": "tray", "pans": "pan", "pots": "pot",
            }
            noun = dishes.group(1).casefold()
            noun = forms.get(noun, noun)
            surface = next(
                (name for name in ("table", "counter", "desk", "shelf",
                                   "tray", "sink")
                 if re.search(r"\b" + name + r"\b", low)),
                "",
            )
            phrase = noun + ((" clatters onto the " + surface) if surface
                             else " clatters")
            add(dishes.start(), phrase)

    door = re.search(r"\bdoors?\b", low)
    if door:
        if re.search(r"\b(?:slams?|slammed|slamming)\b", low):
            add(door.start(), "door slams")
        elif re.search(r"\b(?:opens?|opened|opening)\b", low):
            add(door.start(), "door creaks open")
        elif re.search(r"\b(?:closes?|closed|closing|shuts?|shutting)\b", low):
            add(door.start(), "door closes with a click")
        elif re.search(r"\b(?:creaks?|creaked|creaking)\b", low):
            add(door.start(), "door creaks")
        elif re.search(r"\b(?:knocks?|knocked|knocking)\b", low):
            add(door.start(), "knuckles knock on the door")
    elif re.search(r"\b(?:knocks?|knocked|knocking|raps?|rapped|rapping)\b", low):
        knock = re.search(
            r"\b(?:knocks?|knocked|knocking|raps?|rapped|rapping)\b", low
        )
        add(knock.start(), "knuckles knock on the door")

    keys = re.search(r"\bkeys?\b", low)
    if keys and re.search(
        r"\b(?:jingle|jingles|jingling|rattle|rattles|rattling|turn|turns|"
        r"turning|unlock|unlocks|unlocking|lock|locks|locking)\b", low
    ):
        add(keys.start(), "keys jingle")
    lock = re.search(r"\b(?:lock|unlock|deadbolt|latch)\b", low)
    if lock and re.search(
        r"\b(?:clicks?|clicked|clicking|turns?|turned|turning)\b", low
    ):
        add(lock.start(), "a lock clicks")

    phone = re.search(
        r"\b(?:phone|smartphone|cellphone|telephone|mobile)\b", low
    )
    if phone and re.search(
        r"\b(?:rings?|ringing|rang|buzz(?:es|ing|ed)?|vibrat(?:es|ing|ed))\b",
        low,
    ):
        add(phone.start(), "phone buzzes" if re.search(r"\bbuzz", low)
            else "phone rings")

    vehicle = re.search(
        r"\b(car|truck|van|taxi|bus|motorcycle|motorbike|scooter|vehicle|engine)\b",
        low,
    )
    if vehicle and re.search(
        r"\b(?:idles?|idling|idled|purrs?|hum(?:s|ming|med)?|revs?|revving|"
        r"revved|starts?|starting|started|ignition|drives?|driving|drove|"
        r"pulls? away|pulling away|pulled away|passes?|passing|passed|rolls?|"
        r"rolling|arrives?|arriving|arrived|brakes?|braking|braked|"
        r"screeches?|horn|honks?)\b",
        low,
    ):
        if re.search(r"\b(?:idles?|idling|idled|purrs?|hum(?:s|ming|med)?)\b", low):
            noun = vehicle.group(1).casefold()
            phrase = "engine idles" if noun == "engine" else noun + " engine idles"
        elif re.search(r"\b(?:starts?|starting|started|ignition)\b", low):
            phrase = "engine turns over and hums"
        elif re.search(r"\b(?:horn|honks?)\b", low):
            phrase = "car horn sounds"
        elif re.search(r"\b(?:brakes?|braking|braked|screeches?)\b", low):
            phrase = "brakes squeal softly"
        else:
            phrase = "tires roll over the road"
        add(vehicle.start(), phrase)

    drip = re.search(r"\b(?:drips?|dripping|dripped)\b", low)
    if drip and re.search(r"\b(?:water|tap|faucet|sink|roof|pipe|leak)\b", where):
        add(drip.start(), "water drips")
    tap = re.search(r"\b(?:tap|faucet)\b", low)
    if tap and re.search(r"\b(?:runs?|running|stream|on)\b", low):
        add(tap.start(), "tap water runs")
    shower = re.search(r"\bshower\b", low)
    if shower and re.search(r"\b(?:runs?|running|on|water)\b", low):
        add(shower.start(), "shower water hisses")
    kettle = re.search(r"\bkettle\b", low)
    if kettle and re.search(
        r"\b(?:boils?|boiling|boiled|whistles?|whistling|sings?)\b", low
    ):
        add(kettle.start(), "kettle boils")
    water = re.search(r"\b(?:ocean|sea|surf|waves?|river|stream)\b", low)
    if water and re.search(
        r"\b(?:lap|laps|crash|crashes|roll|rolls|break|breaks|wash|washes|"
        r"flows?|flowing|babbling|babbles)\b",
        low,
    ):
        if re.search(r"\b(?:ocean|sea|surf|waves?)\b", low):
            add(water.start(), "waves lap at the shore")
        else:
            add(water.start(), "water flows over stones")

    fire = re.search(r"\b(?:fire|campfire|flames?|bonfire|brazier)\b", low)
    if fire and re.search(
        r"\b(?:crackles?|crackling|crackled|burns?|burning|roars?|"
        r"roaring|flickers?|flickering)\b",
        low,
    ):
        add(fire.start(), "fire crackles")
    wind = re.search(r"\bwind\b", low)
    if wind and re.search(
        r"\b(?:howls?|howling|blows?|blowing|gusts?|gusting|rushes?|"
        r"rushing|whistles?|whistling|rustles?|rustling)\b",
        low,
    ):
        phrase = "wind howls" if re.search(r"howl", low) else "wind blows"
        if re.search(r"\b(?:trees?|leaves|branches|forest|woods)\b", where):
            phrase = "wind rustles through the trees"
        add(wind.start(), phrase)
    thunder = re.search(r"\bthunder\b", low)
    if thunder:
        add(thunder.start(), "thunder rumbles")

    keyboard = re.search(r"\b(?:keyboard|typewriter|laptop)\b", low)
    if keyboard and re.search(
        r"\b(?:types?|typing|typed|clatters?|clicks?|keys?)\b", low
    ):
        add(keyboard.start(), "keys click on a keyboard")
    writing = re.search(
        r"\b(?:pen|pencil|writes?|writing|wrote|scribbles?|scribbling)\b", low
    )
    if writing and re.search(
        r"\b(?:writes?|writing|wrote|scribbles?|scribbling|signs?|signing|"
        r"jots?|jotting)\b",
        low,
    ):
        add(writing.start(), "pen scratches on paper")
    paper = re.search(
        r"\b(?:paper|pages?|newspaper|letter|book|notebook)\b", low
    )
    if paper and re.search(
        r"\b(?:turns?|turning|turned|rustles?|rustling|rustled|flips?|"
        r"flipping|flipped|tears?|tearing|tore|folds?|folding|folded)\b",
        low,
    ):
        add(paper.start(), "paper rustles")
    bag = re.search(
        r"\b(?:bag|purse|backpack|satchel|briefcase|rucksack)\b", low
    )
    if bag and re.search(
        r"\b(?:opens?|opening|opened|closes?|closing|closed|zips?|zipping|"
        r"zipped|rummages?|rummaging|rummaged|searches?|searching|packs?|"
        r"packing|unpacks?|unpacking)\b",
        low,
    ):
        add(bag.start(), "bag rustles and zips")

    glass = re.search(
        r"\b(?:glass|window|bottle|mirror|vase|jar|windscreen|windshield)\b", low
    )
    if glass and re.search(
        r"\b(?:shatters?|shattering|shattered|smashes?|smashing|smashed|"
        r"breaks?|breaking|broke|crashes?|crashing|crashed)\b",
        low,
    ):
        add(glass.start(), "glass shatters")
    impact = re.search(
        r"\b(?:slaps?|slapping|slapped|punches?|punching|punched|"
        r"kicks?|kicking|kicked)\b",
        low,
    )
    if impact:
        add(impact.start(), "a dull impact thuds")
    elif re.search(
        r"\b(?:hits?|hitting|strikes?|striking)\b", low
    ) and re.search(
        r"\b(?:him|her|them|the\s+(?:door|table|desk|counter|wall|floor|"
        r"ground|man|woman|boy|girl|surface|shield))\b",
        low,
    ):
        hit = re.search(r"\b(?:hits?|hitting|strikes?|striking)\b", low)
        add(hit.start(), "a dull impact thuds")
    if re.search(r"\b(?:body|figure|man|woman|person|boy|girl)\b", low) and re.search(
        r"\b(?:falls?|falling|fell|collapses?|collapsing|collapsed|"
        r"crumples?|crumpling|crumpled)\b",
        low,
    ):
        fall = re.search(
            r"\b(?:falls?|falling|fell|collapses?|collapsing|collapsed|"
            r"crumples?|crumpling|crumpled)\b",
            low,
        )
        add(fall.start(), "a body thuds to the floor")

    breath = re.search(
        r"\b(?:gasp(?:s|ing|ed)?|pant(?:s|ing|ed)?|breath(?:es|ing|ed)?|"
        r"exhal(?:es|ing|ed)|sigh(?:s|ing|ed)|inhal(?:es|ing|ed))\b",
        low,
    )
    if breath:
        token = breath.group(0)
        phrase = ("a sharp breath" if "gasp" in token or "pant" in token
                  else "a quiet sigh" if "sigh" in token else "soft breathing")
        add(breath.start(), phrase)
    laugh = re.search(
        r"\b(?:laughs?|laughing|laughed|chuckles?|chuckling|chuckled|"
        r"sobs?|sobbing|sobbed|cries|crying|weeps?|weeping|wept)\b",
        low,
    )
    if laugh:
        add(laugh.start(), "a quiet laugh" if re.search(
            r"laugh|chuckle", laugh.group(0)) else "a stifled sob")

    clock = re.search(r"\b(?:clock|watch)\b", low)
    if clock and re.search(
        r"\b(?:ticks?|ticking|ticked|chimes?|chiming|chimed|strikes?|striking)\b",
        low,
    ):
        add(clock.start(), "a clock ticks" if re.search(r"tick", low)
            else "a clock chimes")
    bird = re.search(
        r"\b(birds?|gulls?|seagulls?|crows?|pigeons?|sparrows?|owls?)\b", low
    )
    if bird:
        name = bird.group(1).casefold()
        if name == "birds":
            name = "bird"
        elif name == "seagulls":
            name = "seagull"
        elif name.endswith("s"):
            name = name[:-1]
        if re.search(
            r"\b(?:lands?|landing|landed|flies|flying|flew|flaps?|flapping|"
            r"flapped|takes? off|taking off|took off)\b",
            low,
        ):
            add(bird.start(), name + " wings flutter")
        elif re.search(
            r"\b(?:calls?|calling|cried|cries|sings?|singing|sang|"
            r"chirps?|chirping|screeches?)\b",
            low,
        ):
            add(bird.start(), name + " calls")
    if re.search(r"\bdogs?\b", low) and re.search(
        r"\b(?:barks?|barking|barked|growls?|growling|growled|snarls?)\b", low
    ):
        add(re.search(r"\bdogs?\b", low).start(),
            "dog barks" if re.search(r"bark", low) else "dog growls")
    if re.search(r"\bcats?\b", low) and re.search(
        r"\b(?:meows?|mewing|mewed|hisses?|purrs?|purring|hissing)\b", low
    ):
        add(re.search(r"\bcats?\b", low).start(),
            "cat purrs" if re.search(r"purr", low) else "cat meows")
    if re.search(r"\b(?:horses?|horse)\b", low) and re.search(
        r"\b(?:hooves?|trots?|trotting|gallops?|galloping|neighs?|whinnies?)\b",
        low,
    ):
        add(re.search(r"\b(?:horses?|horse)\b", low).start(),
            "hooves clop on the ground")

    crowd = re.search(
        r"\b(?:crowd|audience|patrons|market|restaurant|diner|bar|cafe|party)\b",
        low,
    )
    if crowd and re.search(
        r"\b(?:full|busy|murmurs?|murmuring|chatters?|chattering|"
        r"bustles?|bustling|talking|murmur)\b",
        low,
    ):
        add(crowd.start(), "low crowd murmur")

    if not cues:
        quiet_place = re.search(
            r"\b(street|alley|road|pavement|sidewalk|rooftop|roof|forest|"
            r"woods|beach|shore|park)\b",
            where,
        )
        if quiet_place:
            noun = quiet_place.group(1).casefold()
            if noun in ("forest", "woods", "beach", "shore", "park"):
                phrase = "light wind through the " + noun
            else:
                phrase = "light wind along the " + noun
            add(quiet_place.start(), phrase)
    cues.sort(key=lambda item: item[0])
    return [phrase for _position, phrase in cues]


def _shot_foley_soundscape(shot, fallback=None):
    """One shot's diegetic soundscape, using its own action and no shared example line."""
    if not isinstance(shot, dict):
        shot = {}
    explicit = _collapse(shot.get("soundscape") or "")
    if explicit:
        return _diegetic_soundscape_text(explicit)
    action = _shot_list_action(shot)
    heading = _collapse(shot.get("heading") or "")
    cues = _shot_foley_cues(action, heading)
    if cues:
        return _diegetic_soundscape_text(", ".join(cues + ["quiet room tone"]))
    if _collapse(fallback or ""):
        return _diegetic_soundscape_text(fallback)
    if not action:
        return _diegetic_soundscape_text(SHOT_LIST_SOUNDSCAPE)
    return _DIEGETIC_SOUNDSCAPE_PREFIX + "quiet room tone."


def _assemble_shot_list(shots, registry, trigger_words="", style=SHOT_LIST_STYLE,
                        soundscape=None):
    """
    Build the MiniMax-H3 shot list: shared definitions and style, then ONE [Shot N] line per shot.

    * <Subject N> is assigned HERE, once for the whole list (characters -> props -> locations ->
      palette), so shot lines and story beats always share the same labels.
    * Only assets the shots actually use are defined; nothing else is mentioned.
    * Used assets come from each shot's own cast plus any registry name written in its text.
    Returns dict(text, used, labels, warnings).
    """
    warnings = []
    # Settle the framing before anything reads it, so two neighbouring shots never share
    # both a shot size and an angle (that is what renders as a jump cut).
    _vary_camera(shots, warnings)
    assets = registry.ordered()
    asset_keys = {_akey(a) for a in assets}
    rx, lookup = _compile_matcher(assets)
    # The shared style carries only the look. Cast sentences go on the shots
    # that name a character, so an empty shot never reads a people cue.
    look_style, cast_style = _style_layers(style)

    used = {}
    for shot in shots:
        for key in ("characters", "props", "locations"):
            for asset in shot.get(key) or []:
                if isinstance(asset, dict) and _akey(asset) in asset_keys:
                    used.setdefault(_akey(asset), asset)
        found = {}
        for text in (shot.get("action") or "", shot.get("camera") or ""):
            _scan_mentions(text, rx, lookup, found)
        for key, asset in found.items():
            used.setdefault(key, asset)
    used_list = [a for a in assets if _akey(a) in used]

    nums, pal_no = registry.picture_numbers()
    vids = registry.video_numbers()
    labels = {}
    for n, a in enumerate(used_list, 1):
        source = f"<Video {vids[_akey(a)]}>" if a["kind"] == KIND_LOCATION else f"<Picture {nums[_akey(a)]}>"
        labels[_akey(a)] = {"subject": f"<Subject {n}>", "source": source, "asset": a}
    palette = registry.palette if (registry.palette and pal_no) else None
    pal_label = ({"subject": f"<Subject {len(used_list) + 1}>", "source": f"<Picture {pal_no}>"}
                 if palette else None)

    def L(value):
        return _apply_labels(value, rx, lookup, labels)

    def_lines = [
        _definition_line(a, labels[_akey(a)], _lower_first(L(_clean_traits(_asset_summary(a, 35)))))
        for a in used_list
    ]

    shot_lines = []
    soundscape_lines = []
    for index, shot in enumerate(shots, 1):
        number = int(shot.get("shot") or index)
        action = _shot_list_action(shot)
        if not action:
            warnings.append(f"shot {number} has no action text; its line carries only the camera")
        heading = _collapse(shot.get("heading") or "").strip(" .")
        # A legacy action that already opens with its heading must not get it
        # a second time.
        if heading and _SCENE_HEADING_RE.match(str(shot.get("action") or "")):
            heading = ""
        shot_style = (
            cast_style if _shot_names_character(shot, rx, lookup) else ""
        )
        raw_soundscape = _shot_foley_soundscape(shot, fallback=soundscape)
        if not _collapse(shot.get("soundscape") or ""):
            shot["soundscape"] = raw_soundscape
        soundscape_lines.append(
            f"Shot {number}: {_collapse(L(raw_soundscape))}"
        )
        shot_lines.append(_shot_prompt_line(
            number, L(_collapse(shot.get("camera") or "")), L(action),
            L(_continuity_clause(shot)), heading=heading, style=shot_style))

    if palette:
        names = ", ".join(s["name"] for s in palette["swatches"])
        pdef = (f"{pal_label['subject']} is the color palette reference in {pal_label['source']}, a single row of "
                f"{len(palette['swatches'])} flat color swatches ({names}).")
        grade = (palette.get("grade") or "").strip().rstrip(".")
        if grade:
            pdef += f" {grade}."
        pdef += " Only its colors and tonal look are used, never the swatch layout."
        def_lines.append(pdef)
        look_style = ((look_style + " ") if look_style else "") + (
            f"The color palette, contrast and grade of the whole frame follow {pal_label['subject']}.")

    blocks = []
    trigger = _collapse(trigger_words).rstrip(".")
    if trigger:
        blocks.append(trigger)
    blocks.append("subject_definitions:\n" + ("\n".join(def_lines) or "none"))
    blocks.append("integrated_multimodal_description:\n"
                  + "\n".join(line for line in [look_style] + shot_lines if line))
    if soundscape_lines:
        soundscape_block = "\n".join(soundscape_lines)
    else:
        soundscape_block = _collapse(soundscape or SHOT_LIST_SOUNDSCAPE)
    blocks.append("overall_soundscape:\n" + soundscape_block)
    blocks.append("non_diegetic_music:\nN/A")
    return {"text": "\n\n".join(blocks), "used": used_list, "labels": labels, "warnings": warnings}


def _simulate_reference_filter(text, registry):
    """Approximates a name-based reference filter: image assets whose names appear anywhere in the prompt."""
    up = _norm(text)
    return [a for a in registry.ordered({KIND_CHARACTER, KIND_PROP}) if a["name"] in up]


# =============================================================================
#  Still-frame entries (characters / props: base T2VA format, no references)
# =============================================================================
def _build_character_entry(body, trigger_words, style_text=""):
    style = (f"{style_text} " if style_text else "") + (
        f"A character reference sheet on {PLATE_BACKDROP}, lit flat and evenly so the same subject "
        f"can be matched exactly in later shots.")
    inner = " ".join([
        CHARACTER_SHEET_LAYOUT, str(body).strip(), CHARACTER_SHEET_ISOLATION,
        STILL_FRAME_SENTENCE, CHARACTER_SHEET_CONSTRAINT,
    ])
    return _to_t2va_text(style, inner, STILL_SOUNDSCAPE, "N/A", trigger_words)


def _build_prop_entry(display, desc, trigger_words, style_text=""):
    f = _parse_fields(desc, PROP_FIELD_KEYS)

    def sent(label, key):
        v = f.get(key, "").strip().rstrip(".")
        return f"{label}: {v}." if v else ""

    kind = f.get("type", "").strip().rstrip(".")
    bits = [f"The object is {display}" + (f" ({kind})" if kind else "") + "."]
    for label, key in (("Material and texture", "material & texture"), ("Size and scale", "size & scale"),
                       ("Color and appearance", "color & visual"), ("Condition and wear", "condition & wear"),
                       ("Distinguishing features", "distinguishable features")):
        s = sent(label, key)
        if s:
            bits.append(s)
    if not f:
        bits = [f"The object is {display}: {str(desc).strip().rstrip('.')}."]
    # A field-style description takes the branch above, so the look is read
    # outside it: both branches need the style prefix.
    look = _style_look(style_text)
    style = (f"{look} " if look else "") + (
        f"The full frame shows only this single object in isolation on {PLATE_BACKDROP}, exactly as "
        f"described, with no other items, objects, or people."
    )
    return _to_t2va_text(style, " ".join(bits + [STILL_FRAME_SENTENCE]), STILL_SOUNDSCAPE, "N/A", trigger_words)


def _build_palette_entry(palette, trigger_words):
    ordinals = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]
    sw = palette["swatches"][:8]
    parts = []
    for i, s in enumerate(sw):
        color = s["color"].strip().rstrip(".")
        name = s["name"].strip()
        parts.append(f"the {ordinals[i]} swatch {color} ({name})" if color.lower() != name.lower() else f"the {ordinals[i]} swatch {name}")
    layout = (f"An image divided by thin vertical bars into {len(sw)} equal swatches side by side, each a perfectly flat, evenly lit, "
              f"uniform rectangle of one single solid color with crisp straight edges and no gradients, text, labels, logos, textures, "
              f"objects, or people: " + "; ".join(parts) + ".")
    style = "Live-action, photorealistic studio color-palette reference chart with flat, even, shadowless lighting."
    return _to_t2va_text(style, " ".join([layout, STILL_FRAME_SENTENCE]), STILL_SOUNDSCAPE, "N/A", trigger_words)


CHARACTER_SHEET_CONSTRAINT = (
    "The image holds exactly four panels divided by exactly three vertical bars, "
    "with each of the four views shown once and nothing after the fourth panel: "
    "no fifth panel, no repeated view, no duplicate close-up."
)

CHARACTER_SHEET_ISOLATION = (
    "In every one of the four panels the subject stands alone and holds "
    "nothing: no props, objects, tools, weapons, bags, furniture, vehicles or "
    "animals appear anywhere in the frame, and no set dressing or background "
    "clutter surrounds them. The frame holds only the subject and the clothing "
    "they wear, on a plain studio backdrop, with both hands visible and empty."
)

def _location_style_block(style_text):
    """Keep a location plate's look, but drop people/body wording from its style.

    The style is prepended to the location description, so a phrase like "real
    people" or "held at arm's length" is a positive person cue even when the
    description explicitly asks for an empty set. The look keeps the lighting,
    palette and camera wording, with mixed sentences rewritten to remove the
    person wording.
    """
    return _style_look(style_text)

def strip_prop_sentences(text, names):
    """Remove every sentence that names a registered prop.

    A location is generated from its own description, never from a prop
    picture, so a sentence that names a prop would still put that object in
    the frame. The whole sentence goes, because its other clauses describe the
    prop as well as name it. Names may be the registry's uppercase names or
    their display spellings; ordinary lowercase set dressing is never caught.
    """
    source = str(text or "")
    cleaned = [str(name).strip() for name in (names or []) if str(name).strip()]
    if not source or not cleaned:
        return source
    pattern = re.compile(
        r"\b(?:%s)\b" % "|".join(
            re.escape(name) for name in sorted(cleaned, key=len, reverse=True)
        )
    )
    if not pattern.search(source):
        return source
    # Work one line at a time: the prompt's section headers and paragraph
    # breaks are structure, and joining every line would flatten them.
    lines = []
    for line in source.splitlines():
        parts = re.split(r"(?<=[.!?])\s+", line)
        kept = [
            part.strip() for part in parts
            if part.strip() and not pattern.search(part)
        ]
        lines.append(" ".join(kept))
    return "\n".join(lines)

GENDER_LIST = [
    "Male", "Female", "Transgender", "Non-Binary", "Agender", "Genderfluid",
    "Bigender", "Trigender", "Pangender", "Genderqueer", "Demiboy", "Demigirl",
    "Neutrois", "Genderflux", "Other/Unknown"
]

CRAFT_ATTRIBUTE_UNKNOWN = "Other/Unknown"

def _character_craft_spec():
    """Every Character Craft field as (name, type, widget options), in widget order.

    This one list feeds both the standalone Character Craft node and the character
    editor folded into the Screenwriter, so the two can never drift apart.
    """
    return (
        ("Name", "STRING", {"multiline": False, "default": ""}),
        ("Age", "INT", {"default": 24, "min": 0, "max": 10000, "step": 1}),
        ("Race", RACE_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Gender", GENDER_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Role", ROLE_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Eye Color", EYECOLOR_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Skin Tone", SKINTONE_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Body Type", BODYTYPE_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Posture", POSTURE_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Face Shape", FACESHAPE_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Hair Style", HAIRSTYLE_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Hair Color", HAIRCOLOR_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Wardrobe", WARDROBE_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Life Skill", LIFESKILL_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Life Strength", LIFESTRENGTH_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Hobby", HOBBY_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Musical Interest", MUSICALINTEREST_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Bad Habit", BADHABIT_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Faith", FAITH_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Pet", PET_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Personality Type", PERSONALITYTYPE_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Phobia", PHOBIA_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Occupation", OCCUPATION_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Income", INCOME_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Sexual Orientation", SEXUALORIENTATION_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Marital Status", MARITALSTATUS_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Relation To Protagonist", RELATIONTOPROTAGONIST_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("First Appearance", FIRSTAPPEARANCE_LIST, {"default": CRAFT_ATTRIBUTE_UNKNOWN}),
        ("Additional Details", "STRING", {"multiline": True, "default": ""}),
    )

def _character_craft_fields():
    """The Character Craft fields as plain data for js/screenplay_editor.js.

    Name and Additional Details are left out: the Screenwriter's character row
    already has a name field and a description field for exactly those, so the
    crafted block adds only what the description cannot say.
    """
    fields = []
    for name, kind, options in _character_craft_spec():
        if name in ("Name", "Additional Details"):
            continue
        if isinstance(kind, list):
            fields.append({"name": name, "kind": "select",
                           "options": list(kind),
                           "default": options.get("default", "")})
        elif kind == "INT":
            fields.append({"name": name, "kind": "int", "options": [],
                           "default": options.get("default", 0)})
        else:
            fields.append({"name": name, "kind": "text", "options": [],
                           "default": options.get("default", "")})
    return fields


_FORMATTED_SCENE_RE = re.compile(
    r'^(INT\.|EXT\.|INT/EXT\.|EXT/INT\.|INT\./EXT\.|EST\.)', re.IGNORECASE,
)


def _looks_like_formatted_screenplay(text):
    """True when the text already has a screenplay page's layout.

    A formatted screenplay opens a scene with a scene heading and separates its
    action and dialogue blocks with blank lines. The writer keeps such text as
    written: it must not trim its indentation, join its lines or drop its
    blank-line spacing.
    """
    lines = (
        str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    )
    headings = 0
    non_empty = 0
    blank_lines = 0
    previous_blank = False
    for raw in lines:
        line = raw.strip()
        if not line:
            if not previous_blank:
                blank_lines += 1
            previous_blank = True
            continue
        previous_blank = False
        non_empty += 1
        if _FORMATTED_SCENE_RE.match(line):
            headings += 1
    return headings >= 1 and non_empty >= 3 and blank_lines >= 1


def _formatted_source_screenplay(text):
    """The supplied text as written when it is already a formatted screenplay."""
    source = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not _looks_like_formatted_screenplay(source):
        return ""
    return source.strip("\n")


class ScreenplayFormatterNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "auto_capitalize_headers": ("BOOLEAN", {"default": True}),
                "output_format": (["Standard Plain Text", "HTML Visual Script", "Fountain Syntax", "Print-Ready (US Letter)"], {"default": "Standard Plain Text"}),
                "default_aspect_ratio": (["16:9", "2.39:1", "4:3", "9:16", "1:1"], {"default": "16:9"}),
                "use_ollama_ai": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enables the Ollama HTTP backend. A connected clip input or a Local: ollama_model selection runs without this switch."
                }),
                "ollama_model": ("STRING", {
                    "default": "llama3",
                    "tooltip": "Ollama model name, or a Local: ... entry to run a text-generation model inside ComfyUI. A Local: entry downloads on first use and needs no Ollama server; connecting the optional clip input overrides this."
                }),
                "ollama_url": ("STRING", {"default": "http://127.0.0.1:11434"}),
                "script_override_mode": (["off", "story", "text", "audio"], {
                    "default": "off",
                    "tooltip": "Script Mode. off (Writer) uses raw_script, or invents one when it is blank; story (Story Builder) asks the LLM for an original screenplay from the Story Builder fields even when raw_script has text; text (Text File) uses script_override_text; audio (Audio File) transcribes script_override_audio into a screenplay first.",
                }),
                "trigger_words": ("STRING", {"default": "", "multiline": False}),
                "style_preset": (STYLE_PRESET_NAMES, {
                    "default": DEFAULT_STYLE_PRESET,
                    "tooltip": "Complete look for the whole film. The preset wording is written once at "
                               "the head of the shot list and re-read by the Film Auteur (H3) node for "
                               "every shot, so it styles all shots and the joins between them. A "
                               "one-line description of the selected style is shown beneath it.",
                    # Read by js/screenplay_editor.js to print the selected style's description
                    # under the dropdown; the frontend ignores keys it does not ask for.
                    "preset_descriptions": {name: _style_description(name) for name in STYLE_PRESET_NAMES},
                }),
                "custom_style": ("STRING", {
                    "multiline": False,
                    "default": "",
                    "tooltip": "Only used when style_preset is Custom, and ignored for every named "
                               "preset: the whole look for the film, as camera body, stock, era, lens, "
                               "palette or grain. Describe the look only, never action or dialogue, "
                               "which belong to the script.",
                }),
                "raw_script": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Leave this blank with script_override_mode set to off and the AI model writes a complete original screenplay on its own: unique characters and a random length, always a full three-act story with a beginning, middle and end, invented to fit the selected style_preset or custom_style. The Story Builder mode uses the same generator even when this has text. The Structure group supplies the genre, structure, flow, era and premise; any of them left on Auto is randomised. Requires an AI backend (a connected clip, a Local: model, or use_ollama_ai)."
                }),
                # Read by js/screenplay_editor.js: the Character Craft fields each
                # character row offers, and the Setting choices a location can pick.
                "characters_json": ("STRING", {
                    "multiline": True, "default": "[]",
                    "craft_fields": _character_craft_fields(),
                }),
                "locations_json": ("STRING", {
                    "multiline": True, "default": "[]",
                    "setting_choices": SETTING_LIST,
                }),
                "props_json": ("STRING", {"multiline": True, "default": "[]"}),
                "lock_last_generation": ("BOOLEAN", {"default": False}),
                "stored_generation": ("STRING", {"multiline": True, "default": ""}),
                # The Structure group (formerly the Story Craft node). It is hidden in
                # the canvas and rendered inside that group, and it guides the
                # screenplay invented when raw_script is blank. Appending it here,
                # after every existing widget, keeps saved widget values in place.
                "story_genre": ([_STORY_AUTO] + GENRE_LIST, {
                    "default": _STORY_AUTO,
                    "tooltip": "Genre for the AI screenplay invented when raw_script is blank. Auto randomises it.",
                }),
                "story_structure": ([_STORY_AUTO] + STRUCTURE_LIST, {
                    "default": _STORY_AUTO,
                    "tooltip": "Story structure for the AI screenplay invented when raw_script is blank. Auto randomises it.",
                }),
                "story_flow": ([_STORY_AUTO] + FLOW_LIST, {
                    "default": _STORY_AUTO,
                    "tooltip": "Narrative flow for the AI screenplay invented when raw_script is blank. Auto randomises it.",
                }),
                "story_period": ([_STORY_AUTO] + TIME_PERIOD_LIST, {
                    "default": _STORY_AUTO,
                    "tooltip": "Era the AI screenplay is invented in. Auto randomises it, and the visual style still steers the era.",
                }),
                "story_premise": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "Optional premise the AI screenplay must be built around. Leave blank to invent one.",
                }),
            },
            "optional": {
                "clip": ("CLIP", {
                    "tooltip": "Optional local text-generation model from a CLIP Loader (Gemma 3/4, Qwen 3.5). When connected, every AI stage runs in-process and Ollama is not used. It is the first optional input and adds no widget, so saved widget values do not move."
                }),
                "script_override_text": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Screenplay text used when script_override_mode is text.",
                }),
                "script_override_audio": ("AUDIO", {
                    "tooltip": "Audio transcribed into a screenplay when script_override_mode is audio: speech becomes dialogue, sung lines and lyrics become a separate singer part. The clip's length sets story_length and every shot length, and stretches without words become instrumental shots. Speakers are not diarised, so all speech shares one cue.",
                }),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "INT", "INT", "INT", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("script", "shot_list", "story_beats", "story_length", "shot_count", "shot_lengths", "character_list", "prop_list", "location_list", "color_palette", "asset_list")
    OUTPUT_IS_LIST = (False, False, False, False, False, True, False, False, False, False, False)
    FUNCTION = "process_screenplay"
    CATEGORY = "triXope/writing"

    @staticmethod
    def _decode_generation_cache(stored_generation, output_format=None):
        try:
            cache = json.loads(stored_generation or "")
            outputs = cache.get("outputs") if isinstance(cache, dict) else None
            cached_format = cache.get("output_format") if isinstance(cache, dict) else None
            if output_format == "Print-Ready (US Letter)" and cached_format != output_format:
                return None
            if cached_format and output_format and cached_format != output_format:
                return None
            if isinstance(outputs, list) and len(outputs) == len(ScreenplayFormatterNode.RETURN_NAMES):
                return tuple(outputs)
        except (TypeError, ValueError):
            pass
        return None

    @staticmethod
    def _node_output(outputs, stored_generation):
        return {"ui": {"stored_generation": [stored_generation]}, "result": tuple(outputs)}

    def process_screenplay(self, auto_capitalize_headers, output_format, default_aspect_ratio, use_ollama_ai, ollama_model, ollama_url, script_override_mode, trigger_words, raw_script, characters_json, locations_json, lock_last_generation=False, stored_generation="", script_override_text="", props_json="[]", script_override_audio=None,
                    style_preset=DEFAULT_STYLE_PRESET, custom_style="", clip=None,
                    story_genre=_STORY_AUTO, story_structure=_STORY_AUTO, story_flow=_STORY_AUTO,
                    story_period=_STORY_AUTO, story_premise=""):
        # Do not unload anything when this node was already stopped before it started.
        _check_processing_interrupted()
        previous_models = getattr(_SCREENPLAY_RUN, "ollama_models", None)
        previous_clip = getattr(_SCREENPLAY_RUN, "clip", None)
        _SCREENPLAY_RUN.ollama_models = set()
        _SCREENPLAY_RUN.clip = clip
        try:
            result = self._process_screenplay(
                auto_capitalize_headers, output_format, default_aspect_ratio, use_ollama_ai, ollama_model,
                ollama_url, script_override_mode, trigger_words, raw_script, characters_json, locations_json,
                lock_last_generation, stored_generation, script_override_text, props_json, script_override_audio,
                style_preset, custom_style, clip,
                _story_brief(story_genre, story_structure, story_flow, story_period, story_premise))
        except BaseException as error:
            if _is_processing_interrupted(error):
                self._cleanup_screenplay_run(ollama_url, "workflow stopped")
            raise
        else:
            # Ollama keeps models resident by default after successful requests. Unload
            # only models this invocation requested, then release unused ComfyUI cache.
            self._cleanup_screenplay_run(ollama_url, "node completed")
            return result
        finally:
            if previous_models is None:
                try:
                    del _SCREENPLAY_RUN.ollama_models
                except AttributeError:
                    pass
            else:
                _SCREENPLAY_RUN.ollama_models = previous_models
            if previous_clip is None:
                try:
                    del _SCREENPLAY_RUN.clip
                except AttributeError:
                    pass
            else:
                _SCREENPLAY_RUN.clip = previous_clip

    def _cleanup_screenplay_run(self, url, reason):
        """Release resources requested by this node, without unloading other ComfyUI models."""
        requested_models = set(getattr(_SCREENPLAY_RUN, "ollama_models", set()))
        if not requested_models:
            return
        print(f"[ScreenplayFormatter] {reason}; releasing node-requested Ollama models and cached GPU memory.")
        for requested_model in sorted(requested_models):
            if requested_model:
                self._unload_ollama_model(requested_model, url)
        _release_comfyui_cached_memory()

    @staticmethod
    def _unload_ollama_model(model, url):
        """Unload only the Ollama model requested by this node after its execution."""
        endpoint = f"{str(url).rstrip('/')}/api/generate"
        payload = json.dumps({
            "model": str(model).strip(), "prompt": "", "keep_alive": 0, "stream": False,
        }).encode("utf-8")
        request = urllib.request.Request(endpoint, data=payload, headers={
            "Content-Type": "application/json",
        })
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                response.read()
            print(f"🧹 [ScreenplayFormatter] Requested Ollama to unload '{model}'.")
        except Exception as error:
            print(f"⚠️ [ScreenplayFormatter] Could not request Ollama to unload '{model}': {error}")

    def _process_screenplay(self, auto_capitalize_headers, output_format, default_aspect_ratio, use_ollama_ai, ollama_model, ollama_url, script_override_mode, trigger_words, raw_script, characters_json, locations_json, lock_last_generation=False, stored_generation="", script_override_text="", props_json="[]", script_override_audio=None,
                    style_preset=DEFAULT_STYLE_PRESET, custom_style="", clip=None, story_brief=None,
                    target_minutes=0):
        _check_processing_interrupted()
        if lock_last_generation:
            cached_outputs = self._decode_generation_cache(stored_generation, output_format)
            if cached_outputs is not None:
                print("🔒 [ScreenplayFormatter] Replaying cached generation; screenplay and LLM stages skipped.")
                return self._node_output(cached_outputs, stored_generation)

        print("\n" + "=" * 65)
        print("🎬 [ScreenplayFormatter] STARTING SCREENPLAY PROCESSING")
        print("=" * 65)

        try:
            character_defs = json.loads(characters_json) if characters_json else []
        except Exception as e:
            print(f"⚠️ [ScreenplayFormatter] Warning: Failed to parse characters_json: {e}")
            character_defs = []

        try:
            location_defs = json.loads(locations_json) if locations_json else []
        except Exception as e:
            print(f"⚠️ [ScreenplayFormatter] Warning: Failed to parse locations_json: {e}")
            location_defs = []

        try:
            prop_defs = json.loads(props_json) if props_json else []
        except Exception as e:
            print(f"⚠️ [ScreenplayFormatter] Warning: Failed to parse props_json: {e}")
            prop_defs = []

        char_dict = {c['name'].strip().upper(): c['description'].strip() for c in character_defs if c.get('name')}
        loc_dict = {l['name'].strip().upper(): l for l in location_defs if l.get('name')}
        prop_dict = {p['name'].strip().upper(): p.get('description', '').strip()
                     for p in prop_defs if p.get('name')}

        # LLM availability is resolved before the script source is picked, because a blank
        # raw_script with script_override_mode=off is filled in by the model further down.
        # A connected CLIP wins; otherwise a Local: model is downloaded and loaded through
        # ComfyUI's own text-encoder loader; otherwise the existing Ollama path applies.
        local_spec = _local_llm_spec(ollama_model)
        if clip is None and local_spec is not None:
            clip = self._resolve_local_llm(ollama_model)
            _SCREENPLAY_RUN.clip = clip
        ollama_ready = bool(use_ollama_ai and str(ollama_model or "").strip()
                            and ollama_model != "None / Ollama Offline"
                            and local_spec is None)
        llm_backend = ("Local CLIP" if clip is not None else
                       ("Ollama" if ollama_ready else "disabled"))
        use_llm = llm_backend != "disabled"
        tw = (trigger_words or "").strip()

        # One resolved look for the whole film: the reference plates and every shot share it,
        # and a screenplay invented from a blank raw_script is written to fit it. Resolved here,
        # before the script source is chosen, because that generation needs the look.
        style_text = _style_block(style_preset, custom_style)
        style_words = len(custom_style.split()) if style_text and style_preset == STYLE_NONE else 0
        print(f"  ├─ 🎨 Visual style: {style_preset}"
              + (f" (+{style_words} words of custom style)" if style_words else ""))
        if story_brief:
            print("  ├─ 🎭 Story brief: " + "; ".join(
                f"{key}: {value}" for key, value in story_brief.items()))

        # Determine the active script source from script_override_mode (off/text/audio).
        override_mode = _script_override_mode(script_override_mode)
        generated_by_llm = False
        audio_timeline = None
        if override_mode == "audio":
            if script_override_audio is None:
                raise ValueError(
                    "script_override_mode is audio but script_override_audio is not connected; "
                    "connect the audio to transcribe or set the mode to off or text"
                )
            transcript = _transcribe_audio(script_override_audio)
            transcript_segments = transcript["segments"]
            audio_duration = float(transcript["duration"])
            transcript_groups = _transcript_groups(transcript_segments)
            audio_timeline = _audio_timeline(transcript_groups, audio_duration)
            active_script = _groups_to_screenplay(transcript_groups).strip()
            script_source_name = "Wired Audio (script_override_audio -> Whisper transcript)"
            if not active_script:
                print("⚠️ [ScreenplayFormatter] Whisper found no speech or lyrics in script_override_audio.")
            else:
                print(f"├─ Transcribed {len(transcript_segments)} segment(s) over {audio_duration:.2f}s:")
                for transcript_line in active_script.splitlines()[:12]:
                    print(f"│    {transcript_line}")
                if len(active_script.splitlines()) > 12:
                    print("│    ...")
                silent = sum(1 for item in audio_timeline if item["kind"] == "instrumental")
                print(f"├─ Audio Timeline: {len(audio_timeline)} shot(s), {silent} instrumental stretch(es), "
                      "story length locked to the audio")
        elif override_mode == "text" and script_override_text and script_override_text.strip():
            active_script = script_override_text.strip()
            script_source_name = "Wired External Input (script_override_text)"
        elif override_mode == "story":
            # Story Builder ignores the Raw Script box, even when it has text:
            # the Story Builder fields drive a new screenplay every time.
            if use_llm:
                active_script, script_source_name = self._generate_random_screenplay(
                    ollama_model, ollama_url, style_text, story_brief, target_minutes,
                    char_dict, prop_dict, loc_dict, source="Story Builder",
                )
                generated_by_llm = True
            else:
                print("⚠️ [ScreenplayFormatter] script_override_mode is story, but "
                      "no AI backend is available, so no screenplay can be invented; returning blank outputs.")
                active_script = ""
                script_source_name = "Story Builder (no AI backend)"
        else:
            if override_mode == "text":
                print("⚠️ [ScreenplayFormatter] script_override_mode is text but script_override_text is empty; using raw_script.")
            active_script = raw_script.strip()
            script_source_name = "Text Area (raw_script)"
            if not active_script and override_mode == "off":
                if use_llm:
                    active_script, script_source_name = self._generate_random_screenplay(
                        ollama_model, ollama_url, style_text, story_brief, target_minutes,
                        char_dict, prop_dict, loc_dict, source="blank raw_script",
                    )
                    generated_by_llm = True
                else:
                    print("⚠️ [ScreenplayFormatter] raw_script is blank and script_override_mode is off, but "
                          "no AI backend is available, so no screenplay can be invented; returning blank outputs.")

        print(f"├─ Script Source: {script_source_name}")
        print(f"├─ Active Script Length: {len(active_script.splitlines())} lines")
        print(f"├─ Selected Output Format: {output_format}")
        print(f"├─ Target Aspect Ratio: {default_aspect_ratio}")
        print(f"├─ AI Stages: {'ENABLED' if use_llm else 'DISABLED'} "
              f"(Backend: {llm_backend}; Model: {ollama_model if use_llm else 'N/A'})")
        print(f"├─ Active Character Profiles: {len(char_dict)}")
        print(f"├─ Active Prop Profiles: {len(prop_dict)}")
        print(f"└─ Active Location Profiles: {len(loc_dict)}")

        # A screenplay that is already laid out keeps that layout in the
        # returned script: the preview must not condense it or lose its blank
        # lines. Unformatted text still goes through the block formatter.
        source_screenplay = _formatted_source_screenplay(active_script)
        if source_screenplay:
            print(f"├─ Source Formatting: kept as written "
                  f"({len(source_screenplay.splitlines())} lines)")

        if not active_script:
            print("\n⚠️ [ScreenplayFormatter] Active script is empty. Returning blank outputs.")
            print("=" * 65 + "\n")
            blank_outputs = ("", "", "", 0, 0, [], "", "", "", "", "")
            return self._node_output(blank_outputs, stored_generation)

        # -------------------------------------------------------------
        # STEP 1: SCRIPT PARSING & STRUCTURE FORMATTING
        # -------------------------------------------------------------
        print("\n[STEP 1/5] 📄 Parsing and Structuring Screenplay...")
        lines = active_script.split('\n')
        
        scene_heading_re = re.compile(r'^(INT\.|EXT\.|INT/EXT\.|EXT/INT\.|INT\./EXT\.|EST\.)', re.IGNORECASE)
        transition_re = re.compile(r'^(FADE IN:|FADE OUT\.|CUT TO:|DISSOLVE TO:|SMASH CUT TO:|FADE TO BLACK\.)', re.IGNORECASE)
        parenthetical_re = re.compile(r'^\(.*\)$')
        
        blocks = []
        i = 0
        n = len(lines)
        
        while i < n:
            line = lines[i].strip()
            if not line:
                i += 1
                continue
            
            if scene_heading_re.match(line):
                text = line.upper() if auto_capitalize_headers else line
                blocks.append(('SCENE_HEADING', text))
                i += 1
                continue
                
            if transition_re.match(line) or (line.isupper() and line.endswith(':')):
                text = line.upper() if auto_capitalize_headers else line
                blocks.append(('TRANSITION', text))
                i += 1
                continue
                
            is_char = False
            if line.isupper() and len(line) < 40 and not line.endswith('.'):
                next_idx = i + 1
                while next_idx < n and not lines[next_idx].strip():
                    next_idx += 1
                if next_idx < n:
                    next_line = lines[next_idx].strip()
                    if next_line.startswith('(') or not next_line.isupper():
                        is_char = True
            
            if is_char:
                char_name = line.upper() if auto_capitalize_headers else line
                blocks.append(('CHARACTER', char_name))
                i += 1
                
                while i < n:
                    curr = lines[i].strip()
                    if not curr:
                        break
                    if parenthetical_re.match(curr):
                        blocks.append(('PARENTHETICAL', curr))
                    elif curr.isupper() and len(curr) < 40 and not curr.endswith('.') and not parenthetical_re.match(curr):
                        break
                    elif scene_heading_re.match(curr) or transition_re.match(curr):
                        break
                    else:
                        blocks.append(('DIALOGUE', curr))
                    i += 1
                continue
                
            if parenthetical_re.match(line):
                blocks.append(('PARENTHETICAL', line))
                i += 1
                continue
                
            if line.isupper() and len(line) < 45:
                blocks.append(('SHOT_HEADER', line.upper() if auto_capitalize_headers else line))
                i += 1
                continue

            blocks.append(('ACTION', line))
            i += 1

        plain_text = source_screenplay or self._to_plain_text(blocks)
        fountain_text = self._to_fountain(blocks)
        html_markup = self._to_html(blocks)
        print(f"  └─ Complete! Identified and aligned {len(blocks)} screenplay elements.")

        # -------------------------------------------------------------
        # PIPELINE ORDER: characters -> props -> locations -> shots
        # Every stage registers its assets in one registry so later prompts
        # know the exact names and the label order (characters, props, locations).
        # -------------------------------------------------------------
        registry = _Registry()

        # -------------------------------------------------------------
        # STEP 2: CHARACTERS (base T2VA format, text only -> <Picture> assets)
        # -------------------------------------------------------------
        print("\n[STEP 2/6] 👤 Generating Character Concept Prompts (MiniMax-H3 T2VA)...")
        character_entries = self._build_character_entries(
            active_script, char_dict, registry, use_llm, ollama_model,
            ollama_url, tw, style_text, known_only=generated_by_llm,
        )
        print(f"  └─ Complete! Generated concept prompt entries for {len(character_entries)} character(s).")

        # -------------------------------------------------------------
        # STEP 3: PROPS (base T2VA format, text only -> <Picture> assets)
        # -------------------------------------------------------------
        print("\n[STEP 3/6] 🔍 Generating Prop & Object Concept Prompts (MiniMax-H3 T2VA)...")
        prop_entries = self._build_prop_entries(
            active_script, registry, use_llm, ollama_model, ollama_url, tw,
            prop_dict, style_text, known_only=generated_by_llm,
        )
        print(f"  └─ Complete! Generated studio portrait prompt entries for {len(prop_entries)} prop(s).")

        # -------------------------------------------------------------
        # STEP 4: LOCATIONS (full-reference format, props as references -> <Video> assets)
        # -------------------------------------------------------------
        print("\n[STEP 4/6] 📍 Generating Location Prompts (MiniMax-H3 full-reference)...")
        location_entries = self._build_location_entries(
            active_script, loc_dict, registry, use_llm, ollama_model,
            ollama_url, tw, style_text, known_only=generated_by_llm,
        )
        print(f"  └─ Complete! Generated location prompt entries for {len(location_entries)} location(s).")

        # Name-based filters match substrings, and later sections (shot list,
        # storyboards, blocking, clips) copy the asset names. Resolve the
        # collisions here, before those sections are built, and carry the new
        # names into the asset lists the project saves.
        renames = registry.resolve_collisions()
        _apply_asset_renames(
            character_entries, prop_entries, location_entries, renames,
        )
        for _old_name, old_display, _new_name, new_display, _kind in renames:
            print(f"  ├─ [Registry] renamed '{old_display}' to '{new_display}' "
                  "so no asset name is shared or contained in another.")
        for a, b in registry.collisions():
            if a == b:
                print(f"  ⚠️ [Registry] '{a}' names more than one asset. "
                      "Name-based reference filters may attach both.")
            else:
                print(f"  ⚠️ [Registry] '{a}' is contained inside '{b}'. "
                      "Name-based reference filters may attach both.")

        # -------------------------------------------------------------
        # STEP 5: COLOR PALETTE (base T2VA format; image reference attached to every shot)
        # -------------------------------------------------------------
        print("\n[STEP 5/6] 🎨 Generating Color Palette Reference Prompt (MiniMax-H3 T2VA)...")
        color_palette = self._build_color_palette(active_script, registry, use_llm, ollama_model, ollama_url, tw)
        print(f"  └─ Complete! Palette of {len(registry.palette['swatches'])} swatches defined.")

        # -------------------------------------------------------------
        # STEP 6: STORY (shot list + timestamped story beats)
        # -------------------------------------------------------------
        print("\n[STEP 6/6] 🎬 Generating Shot List & Story Beats (MiniMax-H3)...")
        shot_list_text, story_beats, shot_lengths = self._build_story(
            blocks, active_script, char_dict, loc_dict, registry, default_aspect_ratio, use_llm,
            ollama_model, ollama_url, tw, audio_timeline=audio_timeline,
            style_text=style_text)
        shot_count = len(shot_lengths)
        story_length = int(sum(shot_lengths))
        print(f"  └─ Complete! {shot_count} story beats, total runtime {story_length}s.")

        character_list = LIST_DELIM.join(character_entries)
        prop_list = LIST_DELIM.join(prop_entries)
        location_list = LIST_DELIM.join(location_entries)

        selected_script = plain_text
        if output_format == "HTML Visual Script":
            selected_script = html_markup
        elif output_format == "Fountain Syntax":
            selected_script = fountain_text
        elif output_format == "Print-Ready (US Letter)":
            selected_script = self._to_print_html(blocks, source_screenplay)

        # Asset names in generation order: characters -> props -> locations
        asset_list = ", ".join(registry.names())

        self._print_reference_order(registry)

        print("\n" + "=" * 65)
        print("✅ [ScreenplayFormatter] ALL PROCESSES FINISHED SUCCESSFULLY!")
        print(f"  ├─ Output Script Length: {len(selected_script)} chars")
        print(f"  ├─ Output Shot List: {len(shot_list_text)} chars")
        print(f"  ├─ Output Story Beats: {shot_count} beats")
        print(f"  ├─ Story Length: {story_length}s")
        print(f"  ├─ Calculated Shot Lengths: {shot_lengths}")
        print(f"  ├─ Output Asset List: {asset_list}")
        print(f"  ├─ Output Character Prompts: {len(character_entries)} entries")
        print(f"  ├─ Output Prop Prompts: {len(prop_entries)} entries")
        print(f"  └─ Output Location Prompts: {len(location_entries)} entries")
        print("=" * 65 + "\n")

        outputs = (selected_script, shot_list_text, story_beats, story_length, shot_count, shot_lengths, character_list, prop_list, location_list, color_palette, asset_list)
        cache = json.dumps({"version": 2, "output_format": output_format, "outputs": outputs}, ensure_ascii=False)
        return self._node_output(outputs, cache)

    # ------------------------------------------------------------------
    # Ollama
    # ------------------------------------------------------------------
    def _generate_random_screenplay(self, model, url, style_text="", brief=None,
                                    target_minutes=0, characters=None, props=None,
                                    locations=None, source="blank raw_script"):
        """Ask the model for an original screenplay for Writer or Story Builder mode."""
        prompt, info = _random_screenplay_prompt(
            style_text, brief, target_minutes, characters, props, locations,
        )
        label = str(source or "blank raw_script").strip()
        print(f"  ├─ [Random Screenplay] {label}: asking {model} for an original "
              f"{info['genre']} screenplay ({info['pages']} pages, {info['cast']} speaking characters, {info['shape']})"
              f"{' written to fit the selected style' if _collapse(style_text or '') else ' with no style applied'}...")
        text = self._call_ollama_api(prompt, model, url, timeout=900, num_predict=info["num_predict"])
        cleaned = _clean_generated_screenplay(text)
        if cleaned and int(info.get("target_minutes") or 0):
            cleaned = self._continue_screenplay_to_length(cleaned, info, model, url,
                                                           style_text=style_text)
        if not cleaned:
            print("  └─ ⚠️ [Random Screenplay] The model returned no screenplay; the script stays empty.")
            return "", f"{label} (no screenplay)"
        print(f"  └─ [Random Screenplay] Generated an original screenplay: {len(cleaned.splitlines())} lines, "
              f"{len(cleaned)} chars.")
        return cleaned, f"LLM Original ({label}) - {info['genre']}, {info['pages']} pages"

    def _continue_screenplay_to_length(self, script, info, model, url, style_text=""):
        """Keep writing in parts, carrying the chosen brief and look into every part."""
        pages = int(info.get("pages") or 0)
        if not pages:
            return script
        max_parts = _screenplay_continuation_limit(pages)
        stalled = 0
        chosen = info.get("brief") if isinstance(info.get("brief"), dict) else {}
        brief_lines = [
            f"- Genre: {info.get('genre') or ''}",
            f"- Structure: {info.get('shape') or ''}",
        ]
        for key, label in (
            ("period", "Era / time period"),
            ("flow", "Narrative flow"),
            ("premise", "Premise"),
        ):
            if chosen.get(key):
                brief_lines.append(f"- {label}: {chosen[key]}")
        look = _collapse(style_text or "")
        if look:
            brief_lines.append(f"- Visual style: {look}")
        assets_block = info.get("assets_block")
        if assets_block:
            brief_lines.append(str(assets_block).strip())
        brief_block = "\n".join(brief_lines)
        for _part in range(max_parts):
            done = _screenplay_page_estimate(script)
            if done >= pages:
                break
            remaining = max(1, pages - done)
            tail = "\n".join(_without_final_fade_out(script).splitlines()[-60:])
            request = (_SCREENPLAY_CONTINUATION_PROMPT
                       .replace("@@TAIL@@", tail)
                       .replace("@@BRIEF@@", brief_block)
                       .replace("@@PAGES@@", str(pages))
                       .replace("@@WORDS@@", str(pages * 190))
                       .replace("@@DONE@@", str(done))
                       .replace("@@REMAINING@@", str(remaining)))
            print(f"  ├─ [Random Screenplay] Continuing: about {done} of {pages} pages written; "
                  f"asking for about {remaining} more...")
            chunk = _clean_screenplay_continuation(self._call_ollama_api(
                request, model, url, timeout=900,
                num_predict=min(8000, max(1000, remaining * 420 + 800)),
            ))
            if not chunk:
                break
            # Progress is new words, not a rounded page: a short part can grow the
            # script without moving the page estimate, and must not count as stuck.
            if (_screenplay_text_present(script, chunk)
                    or len(chunk.split()) < _SCREENPLAY_MIN_PROGRESS_WORDS):
                stalled += 1
                if stalled >= 2:
                    print("  ├─ [Random Screenplay] The model stopped extending the screenplay; "
                          "keeping what it wrote.")
                    break
                print("  ├─ [Random Screenplay] The model returned no new screenplay text; "
                      "asking again...")
                continue
            stalled = 0
            script = _without_final_fade_out(script).rstrip()
            script = f"{script}\n\n{chunk}" if script else chunk
        return script

    def _resolve_local_llm(self, model_name):
        """Resolve and load a Local: text encoder through ComfyUI's own loader."""
        spec = _local_llm_spec(model_name)
        if spec is None:
            return None
        path = _download_local_llm(spec)
        key = (path, os.path.getmtime(path))
        cached = _LOCAL_LLM_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            import folder_paths
            import comfy.sd
            print("  ├─ [Local LLM] Loading %s into ComfyUI..." % os.path.basename(path))
            clip = comfy.sd.load_clip(
                ckpt_paths=[path],
                embedding_directory=folder_paths.get_folder_paths("embeddings"),
                clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
                model_options={},
            )
        except Exception as error:
            raise RuntimeError(
                "Could not load %s as a text-generation CLIP: %s"
                % (os.path.basename(path), error))
        if clip is None:
            raise RuntimeError(
                "ComfyUI loaded %s but did not recognise it as a text-generation model"
                % os.path.basename(path))
        _LOCAL_LLM_CACHE.clear()
        _LOCAL_LLM_CACHE[key] = clip
        return clip

    def _call_clip_api(self, prompt, clip, timeout=300, num_predict=None, think=None):
        """Generate text in-process with a ComfyUI text-generation CLIP.

        This is the same tokenize/generate/decode path ComfyUI's Generate Text node
        uses, so it needs no server and no extra inference package.
        """
        _check_processing_interrupted()
        _prepare_prompt_server_for_text_generation()
        max_length = int(num_predict) if num_predict else 4096
        # ComfyUI's CLIP.generate defaults seed=None and its sampler calls
        # torch.Generator.manual_seed(seed), which rejects None, so a seed has to be
        # passed explicitly.  A fresh seed per call keeps repeated Local: runs from
        # returning the same screenplay every time.
        seed = random.randint(1, 2 ** 31 - 1)
        print("     [Local LLM] Generating up to %d tokens (seed %d)..." % (max_length, seed))
        try:
            try:
                tokens = clip.tokenize(prompt, skip_template=False, min_length=1, thinking=bool(think))
            except TypeError:
                tokens = clip.tokenize(prompt)
            options = dict(do_sample=True, max_length=max_length, temperature=0.7, top_k=64,
                           top_p=0.95, min_p=0.05, repetition_penalty=1.05, presence_penalty=0.0,
                           seed=seed)
            try:
                generated = clip.generate(tokens, **options)
            except TypeError:
                for key in ("min_p", "presence_penalty", "seed"):
                    options.pop(key, None)
                generated = clip.generate(tokens, **options)
            text = str(clip.decode(generated) or "")
            text = re.sub(r"^\s*(?:<[^>]+>\s*)?.*?</think>\s*", "", text, count=1, flags=re.S | re.I)
            text = text.strip()
            print("     [Local LLM] Response received (%d chars)." % len(text))
            return text
        except Exception as error:
            if _is_processing_interrupted(error):
                raise
            print("     [Local LLM] ❌ Generation failed: %s" % error)
            if isinstance(error, AttributeError):
                print("     [Local LLM] ComfyUI's own generate path stopped on a missing field, "
                      "not on missing weights. Update ComfyUI, then restart it.")
            else:
                print("     [Local LLM] Connect a text-generation CLIP (Gemma 3/4, Qwen 3.5), not a diffusion text encoder.")
            return ""

    def _call_ollama_api(self, prompt, model, url, timeout=300, num_predict=None, think=None):
        active_clip = getattr(_SCREENPLAY_RUN, "clip", None)
        if active_clip is not None:
            return self._call_clip_api(prompt, active_clip, timeout=timeout,
                                       num_predict=num_predict, think=think)
        endpoint = f"{url.rstrip('/')}/api/generate"
        request = {"model": model, "prompt": prompt, "stream": True}
        if num_predict is not None:
            request["options"] = {"num_predict": int(num_predict)}
        if think is not None:
            request["think"] = think
        payload = json.dumps(request).encode("utf-8")
        attempt, backoff = 0, 1

        while True:
            _check_processing_interrupted()
            attempt += 1
            req = urllib.request.Request(endpoint, data=payload, headers={
                "Content-Type": "application/json",
                "Accept": "application/x-ndjson",
            })
            response_queue = queue.Queue(maxsize=1)
            response_holder = []
            cancelled = threading.Event()
            worker = threading.Thread(
                target=_stream_ollama_request,
                args=(req, timeout, response_queue, response_holder, cancelled),
                daemon=True,
                name="ScreenplayFormatter-Ollama",
            )
            try:
                print(f"     [Ollama API] Sending payload to {endpoint} (Model: {model}; attempt {attempt})...")
                worker.start()
                active_models = getattr(_SCREENPLAY_RUN, "ollama_models", None)
                if active_models is not None:
                    active_models.add(str(model).strip())
                while True:
                    _check_processing_interrupted()
                    try:
                        result_type, result = response_queue.get(timeout=0.1)
                        break
                    except queue.Empty:
                        continue
                if result_type == "error":
                    raise result
                if isinstance(result, dict):
                    raw_out = str(result.get("response", "") or "").strip()
                    if not raw_out:
                        print("     [Ollama API] Empty response text "
                              f"(thinking chars: {result.get('thinking_chars', 0)}; "
                              f"done_reason: {result.get('done_reason', 'unknown')}; "
                              f"eval_count: {result.get('eval_count', 'unknown')}).")
                else:
                    raw_out = str(result or "").strip()
                print(f"     [Ollama API] Response received successfully ({len(raw_out)} chars).")
                return raw_out
            except Exception as error:
                try:
                    _check_processing_interrupted()
                except BaseException:
                    cancelled.set()
                    for response in response_holder:
                        try:
                            response.close()
                        except Exception:
                            pass
                    raise
                cancelled.set()
                for response in response_holder:
                    try:
                        response.close()
                    except Exception:
                        pass
                print(f"     [Ollama API] ❌ Connection failed or timed out: {error}")
                if not (isinstance(error, urllib.error.HTTPError) and error.code == 500):
                    return ""
            except BaseException:
                cancelled.set()
                for response in response_holder:
                    try:
                        response.close()
                    except Exception:
                        pass
                raise

            print(f"     [Ollama API] Retrying the same payload in {backoff}s (next attempt {attempt + 1}).")
            remaining = backoff
            while remaining > 0:
                _check_processing_interrupted()
                interval = min(0.1, remaining)
                time.sleep(interval)
                remaining -= interval
            backoff = min(backoff * 2, 30)

    @staticmethod
    def _display_name(name):
        n = str(name or "").strip()
        if not n.isupper():
            return n
        small = {"of", "the", "and", "a", "an", "in", "on", "at", "to", "for"}
        words = n.lower().split(" ")
        return " ".join(w if (i and w in small) else w.capitalize() for i, w in enumerate(words))

    # ------------------------------------------------------------------
    # COLOR PALETTE  (a swatch chart; one image attached to every shot)
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_swatches(raw):
        out = []
        if not isinstance(raw, list):
            return out
        for item in raw:
            if isinstance(item, dict):
                name = _collapse(item.get("name", ""))
                color = _collapse(item.get("color", "")) or name
                role = _collapse(item.get("role", ""))
            else:
                name = color = _collapse(item)
                role = ""
            if name:
                out.append({"name": name.replace("|", "-"), "color": color.replace("|", "-"), "role": role})
        return out[:8]

    def _palette_fallback(self, registry):
        phrases = []
        for a in registry.ordered({KIND_LOCATION}):
            f = _parse_fields(a["description"], LOCATION_FIELD_KEYS)
            for part in re.split(r"[,;]|\band\b", f.get("color palette", "")):
                p = _collapse(part).strip(" .")
                if p and p.lower() not in [x.lower() for x in phrases]:
                    phrases.append(p)
        swatches = [{"name": p, "color": p, "role": ""} for p in phrases[:8]]
        if len(swatches) >= 3:
            return {"swatches": swatches, "grade": ""}
        defaults = [("deep shadow", "a very dark, near-black neutral with a slight cool undertone"),
                    ("charcoal", "a dark neutral grey"),
                    ("mid grey", "a balanced mid-tone neutral grey"),
                    ("warm highlight", "a soft warm off-white"),
                    ("muted accent", "a desaturated mid-saturation accent hue"),
                    ("skin tone", "a natural medium flesh tone")]
        return {"swatches": [{"name": n, "color": c, "role": ""} for n, c in defaults], "grade": ""}

    def _build_color_palette(self, script, registry, use_llm, model, url, tw):
        palette = None
        if use_llm:
            print("  ├─ [Palette Pipeline] Running Colorist master palette design...")
            locs = "\n".join(f"- {a['name']}: {_asset_summary(a, 40)}" for a in registry.ordered({KIND_LOCATION})) or "(none)"
            prompt = PALETTE_STAGE_PROMPT.replace("@@LOCATIONS@@", locs)
            res = self._call_ollama_api(f"{prompt}\n\nSCREENPLAY:\n{script}", model, url)
            for obj in _parse_json_objects(res):
                sw = self._clean_swatches(obj.get("swatches"))
                if len(sw) >= 3:
                    palette = {"swatches": sw, "grade": _collapse(obj.get("grade", "")).replace("|", "-")}
                    break
            if palette is None:
                print("  ├─ ⚠️ Palette design returned nothing usable; deriving the palette from location profiles...")
        if palette is None:
            palette = self._palette_fallback(registry)
        registry.palette = palette
        return _build_palette_entry(palette, tw)

    def _print_reference_order(self, registry):
        nums, pal_no = registry.picture_numbers()
        vids = registry.video_numbers()
        print("\n[Reference Order] Connect reference IMAGES in this exact order (all are always attached):")
        rows = [(nums[_akey(a)], a["name"]) for a in registry.ordered({KIND_CHARACTER, KIND_PROP})]
        if pal_no:
            rows.append((pal_no, "COLOR PALETTE"))
        for n, name in sorted(rows):
            print(f"  <Picture {n}> = {name}")
        print("Reference VIDEOS (locations):")
        for a in registry.ordered({KIND_LOCATION}):
            print(f"  <Video {vids[_akey(a)]}> = {a['name']}")
        n_img = len(rows)
        n_vid = len(vids)
        if n_img > MAX_REF_IMAGES:
            print(f"  ⚠️ {n_img} reference images exceed MiniMax-H3's limit of {MAX_REF_IMAGES} images per generation.")
        if n_vid > MAX_REF_VIDEOS:
            print(f"  ⚠️ {n_vid} reference videos exceed MiniMax-H3's limit of {MAX_REF_VIDEOS} videos per generation.")

    # ------------------------------------------------------------------
    # CHARACTERS  (two stages, as before; Stage 2 now writes only the visual body,
    # the official T2VA structure and the four-panel layout sentence are added in code)
    # ------------------------------------------------------------------
    def _character_body_fallback(self, desc):
        return (f"{str(desc).strip().rstrip('.')}. Neutral standing pose with empty hands, holding "
                f"nothing, soft even studio lighting against {PLATE_BACKDROP}, with zero background "
                f"clutter and no props or objects in frame, sharp focus, hyper-detailed texture, "
                f"clean character concept design.")

    def _build_character_entries(self, script, char_dict, registry, use_llm, model, url, tw,
                                 style_text="", known_only=False):
        profiles = []
        stage1_text = ""
        if use_llm:
            print("  ├─ [Character Pipeline] Running Stage 1: Extraction & Attribute Mapping...")
            prompt = CHARACTER_STAGE1_PROMPT.replace("@@KNOWN@@", json.dumps(char_dict))
            stage1_text = self._call_ollama_api(f"{prompt}\n\nSCREENPLAY:\n{script}", model, url)
            profiles = _parse_header_entries(stage1_text, ["Name"])
            if not profiles:
                print("  ├─ ⚠️ Stage 1 returned no parsable characters. Falling back to supplied character definitions...")
        if known_only and char_dict:
            # The authored Characters are a closed list for an LLM-written
            # screenplay: extraction must not add anyone the writer invented.
            profiles = _merge_named_entries(KIND_CHARACTER, char_dict.items())
        else:
            profiles = _merge_named_entries(KIND_CHARACTER, profiles, char_dict.items())
        if not profiles:
            return []

        bodies = {}
        if use_llm and stage1_text:
            print("  ├─ [Character Pipeline] Running Stage 2: Multi-Panel MiniMax-H3 Concept Prompting...")
            profile_text = "\n\n".join(f"Name: {n} - {d} |" for n, d in profiles)
            style_line = (f"STYLE (render every reference plate in this look): {style_text}\n\n"
                          if style_text else "")
            res2 = self._call_ollama_api(
                f"{CHARACTER_STAGE2_PROMPT.replace('@@BACKDROP@@', PLATE_BACKDROP)}\n\n"
                f"{style_line}CHARACTER PROFILES:\n{profile_text}", model, url)
            bodies = {_norm(n): b for n, b in _parse_header_entries(res2, ["Name"])}

        voices = {}
        if use_llm and profiles:
            print("  ├─ [Character Pipeline] Running Stage 3: Voice Sound Profiles...")
            voice_profiles = "\n\n".join(f"Name: {n} - {d} |" for n, d in profiles)
            res3 = self._call_ollama_api(
                f"{CHARACTER_VOICE_PROMPT}\n\nCHARACTER PROFILES:\n{voice_profiles}",
                model, url)
            voices = {
                _norm(n): _clean_voice_description(v)
                for n, v in _parse_header_entries(res3, ["Name"])
            }

        entries = []
        seen = set()
        for name, desc in profiles:
            asset = registry.add(KIND_CHARACTER, name, desc, display=name)
            if asset is None or _akey(asset) in seen:
                continue
            seen.add(_akey(asset))
            body = _clean_block(bodies.get(asset["name"], ""))
            if not body:
                if use_llm and stage1_text:
                    print(f"  ├─ ⚠️ No Stage 2 body for {asset['name']}; using template body.")
                body = self._character_body_fallback(desc)
            voice = voices.get(asset["name"], "")
            voice_line = f"Voice: {voice}\n" if voice else ""
            entries.append(
                f"Name: {asset['display']}\n"
                f"{voice_line}"
                f"{_build_character_entry(body, tw, style_text)}"
            )
        return entries

    # ------------------------------------------------------------------
    # PROPS  (Stage 1 extraction; the visual prompt is composed in code from the visual fields)
    # ------------------------------------------------------------------
    def _build_prop_entries(self, script, registry, use_llm, model, url, tw, known_props=None,
                            style_text="", known_only=False):
        raw = []
        if known_only and known_props:
            # Authored Props are a closed list: skip extraction so the LLM
            # cannot add a prop that was not supplied.
            raw = _merge_named_entries(KIND_PROP, known_props.items())
        elif use_llm:
            print("  ├─ [Prop Pipeline] Running Stage 1: Prop Master Object Extraction...")
            chars = ", ".join(registry.names({KIND_CHARACTER})) or "(none)"
            prompt = PROP_STAGE1_PROMPT.replace("@@CHARACTERS@@", chars).replace(
                "@@WARDROBES@@", _initial_wardrobe_block(registry),
            )
            res = self._call_ollama_api(f"{prompt}\n\nSCREENPLAY:\n{script}", model, url)
            raw = _parse_header_entries(res, ["Object Name", "Prop Name", "Prop", "Object"])
            if not raw and not known_props:
                print("  ├─ ⚠️ Prop extraction returned nothing parsable.")
                return []
        elif not known_props:
            print("  ├─ Props need LLM extraction; no prop prompts generated (AI stages disabled).")
            return []

        raw = _merge_named_entries(KIND_PROP, raw, (known_props or {}).items())

        entries = []
        seen = set()
        for name, desc in raw:
            character = registry.lookup(name, {KIND_CHARACTER})
            if character and character["name"] == _norm(name):
                print(f"  ├─ ⚠️ Prop '{name}' duplicates a character name; skipped.")
                continue
            asset = registry.add(KIND_PROP, name, desc, display=self._display_name(name))
            if asset is None or _akey(asset) in seen:
                continue
            seen.add(_akey(asset))
            entries.append(
                f"Object Name: {asset['display']}\n"
                f"{_build_prop_entry(asset['display'], desc, tw, style_text)}"
            )
        return entries

    @staticmethod
    def _prop_names(registry):
        """Every spelling a location prompt may use for a prop."""
        names = []
        for prop in registry.ordered({KIND_PROP}):
            for candidate in (prop["name"], prop["display"]):
                if candidate and candidate not in names:
                    names.append(candidate)
        return names

    # ------------------------------------------------------------------
    # LOCATIONS  (Stage 1 profile -> Stage 2 full-reference prompt; props named in the prompt are the references)
    # ------------------------------------------------------------------
    def _prop_listing(self, registry, words=25):
        items = registry.ordered({KIND_PROP})
        if not items:
            return "(none)"
        return "\n".join(f"- {a['name']}: {_asset_summary(a, words)}" for a in items)

    def _prop_listing_fixed(self, registry, words=40):
        nums, _ = registry.picture_numbers()
        items = registry.ordered({KIND_PROP})
        if not items:
            return "(none)"
        return "\n".join(f"- {a['name']} [<Picture {nums[_akey(a)]}>]: {_asset_summary(a, words)}" for a in items)

    def _build_location_entries(self, script, loc_dict, registry, use_llm, model, url, tw,
                                style_text="", known_only=False):
        location_style = _location_style_block(style_text)
        profiles = []
        if use_llm and not (known_only and loc_dict):
            print("  ├─ [Location Pipeline] Running Stage 1: Production Designer & Location Scout Extraction...")
            prompt = LOCATION_STAGE1_PROMPT.replace(
                "@@KNOWN@@", json.dumps(loc_dict),
            )
            res = self._call_ollama_api(f"{prompt}\n\nSCREENPLAY:\n{script}", model, url)
            profiles = _parse_header_entries(res, ["Location Name", "Location", "Scene Name"])
            if not profiles:
                print("  ├─ ⚠️ Stage 1 returned no parsable locations. Falling back to supplied location definitions...")
        known_entries = []
        for name, data in loc_dict.items():
            where = "interior" if str(data.get("int_ext", "INT")).upper().startswith("INT") else "exterior"
            desc = f"{str(data.get('description', '')).strip().rstrip('.')} ({where}, {str(data.get('time_of_day', 'DAY')).lower()})"
            known_entries.append((name, desc))
        # Authored Locations are a closed list for an LLM-written screenplay:
        # use exactly those, and no extracted location that was not supplied.
        if known_only and loc_dict:
            profiles = _merge_named_entries(KIND_LOCATION, known_entries)
        else:
            profiles = _merge_named_entries(KIND_LOCATION, profiles, known_entries)

        entries = []
        seen = set()
        for name, desc in profiles:
            asset = registry.add(KIND_LOCATION, name, desc, display=name)
            if asset is None or _akey(asset) in seen:
                continue
            seen.add(_akey(asset))
            text = None
            if use_llm:
                print(f"  ├─ [Location Pipeline] Running Stage 2 for {asset['name']}...")
                text = self._write_location_prompt(asset, desc, registry, model, url, tw, location_style)
            if text is None:
                text = self._location_prompt_fallback(asset, desc, registry, tw, location_style)
            # A location reference names no prop: a sentence that named one
            # would put that object back in the empty set.
            text = strip_prop_sentences(text, self._prop_names(registry))
            entries.append(
                f"Location Name: {asset['name']}\n{text.rstrip()}\n\n"
                f"{LOCATION_REFERENCE_CAMERA_SUFFIX}"
            )
        return entries

    def _write_location_prompt(self, asset, profile, registry, model, url, tw, style_text=""):
        system = LOCATION_STAGE2_PROMPT.replace("@@ASPECT_NOTE@@", "")
        look = _location_style_block(style_text)
        if look:
            system = system.replace("@@STYLE@@", look)
        else:
            # No preset look: drop the clause instead of handing the model "style: ."
            system = (system.replace(" rendered in this visual style: @@STYLE@@", "")
                            .replace("@@STYLE@@", ""))
        base = f"{system}\n\nLOCATION PROFILE:\nLocation Name: {asset['name']} - {profile}"
        for attempt in range(2):
            note = "" if attempt == 0 else ("\n\nYour previous answer did not follow the six-section format. Output exactly the six "
                                            "sections (subject_definitions, summary, retention_analysis, detailed_description, "
                                            "overall_soundscape, non_diegetic_music) with a [Shot 1] marker inside detailed_description.")
            res = self._call_ollama_api(base + note, model, url)
            sections = _parse_sections(res)
            if len(sections.get("detailed_description", "").split()) >= 40:
                out = _assemble_reference_prompt(sections, registry, set(), tw, still=True, no_people=True,
                                                 default_soundscape="Low ambient room tone that fits the space.",
                                                 style_prefix=look)
                self._log_assembly(asset["name"], out)
                self._warn_stray_names(out["text"], registry,
                                       {KIND_CHARACTER, KIND_PROP, KIND_LOCATION}, asset["name"])
                return out["text"]
        print(f"  ├─ ⚠️ Stage 2 failed for {asset['name']}; using template location prompt.")
        return None

    def _location_prompt_fallback(self, asset, profile, registry, tw, style_text=""):
        f = _parse_fields(profile, LOCATION_FIELD_KEYS)
        # A location draws no prop picture, so it names none either: the
        # profile's own words describe the room's fixed dressing.
        props = []

        style_bits = [b for b in (f.get("style & era", ""), f.get("color palette", ""), f.get("lighting & atmosphere", "")) if b]
        look = _location_style_block(style_text)
        style = (f"{look} " if look else "") + "A full-frame architectural establishing view"
        if style_bits:
            style += ", " + "; ".join(x.rstrip(".") for x in style_bits)
        style += "."
        body = ["A locked-off, eye-level wide static shot frames the whole space."]
        for label, key in (("The space", "scale & layout"), ("Key dressing", "key props & set dressing"),
                           ("Condition", "condition & traits")):
            v = f.get(key, "").strip().rstrip(".")
            if v:
                body.append(f"{label}: {v}.")
        if not f:
            body.append(str(profile).strip().rstrip(".") + ".")
        sections = {
            "subject_definitions": "\n".join(f"{p['name']}: {_asset_summary(p, 30)}" for p in props) or "none",
            "summary": "[reference generation] A single static wide shot of the empty location"
                       + (", using " + ", ".join(p["name"] for p in props) + " as visual anchors." if props else "."),
            "retention_analysis": "\n".join(f"{p['name']} (appears in [Shot 1]): fully_preserved - the referenced prop is retained as set dressing."
                                            for p in props) or "none",
            "detailed_description": style + "\n[Shot 1] " + " ".join(body),
            "overall_soundscape": "Low ambient room tone that fits the space.",
            "non_diegetic_music": "N/A",
        }
        out = _assemble_reference_prompt(sections, registry, set(), tw, still=True, no_people=True,
                                         default_soundscape="Low ambient room tone that fits the space.",
                                         style_prefix=look)
        self._log_assembly(asset["name"], out)
        return out["text"]

    # ------------------------------------------------------------------
    # SHOTS  (Pass 1: breakdown -> Pass 2: one full-reference brief per shot)
    # ------------------------------------------------------------------
    @staticmethod
    def _clamp_duration(value):
        try:
            return max(MIN_SHOT_SECONDS, int(round(float(value))))
        except (TypeError, ValueError, OverflowError):
            return max(MIN_SHOT_SECONDS, 8)

    def _shot_duration(self, shot):
        d = shot.get("duration")
        if d:
            return self._clamp_duration(d)
        words = len(str(shot.get("action", "")).split())
        return self._clamp_duration(round(words / 2.5) + 3)

    def _as_name_list(self, value):
        if value is None:
            return []
        if isinstance(value, str):
            return [v.strip() for v in re.split(r"[;,]", value) if v.strip()]
        if isinstance(value, (list, tuple)):
            return [str(v).strip() for v in value if str(v).strip()]
        return []

    @staticmethod
    def _screenplay_source_blocks(script):
        """Group screenplay lines into typed visual/action and dialogue blocks."""
        lines = script.splitlines()
        blocks = []
        action_lines, dialogue_lines = [], []
        current_character = ""
        voiceover = False
        in_character_context = False

        def add_block(kind, pending):
            if pending:
                blocks.append({
                    "type": kind,
                    "text": " ".join(text for _, text in pending).strip(),
                    "start_line": pending[0][0],
                    "end_line": pending[-1][0],
                })
                pending.clear()

        def flush_action():
            add_block("ACTION", action_lines)

        def flush_dialogue():
            if dialogue_lines:
                blocks.append({
                    "type": "DIALOGUE",
                    "text": " ".join(text for _, text in dialogue_lines).strip(),
                    "start_line": dialogue_lines[0][0],
                    "end_line": dialogue_lines[-1][0],
                    "speaker": current_character,
                    "voiceover": voiceover,
                })
                dialogue_lines.clear()

        scene_heading_re = re.compile(r'^(INT\.|EXT\.|INT/EXT\.|EXT/INT\.|INT\./EXT\.|I/E\.|EST\.)', re.IGNORECASE)
        transition_re = re.compile(r'^(FADE IN:|FADE OUT\.|CUT TO:|DISSOLVE TO:|SMASH CUT TO:|FADE TO BLACK\.)', re.IGNORECASE)
        parenthetical_re = re.compile(r'^\(.*\)$')

        for index, raw in enumerate(lines):
            line_no = index + 1
            line = raw.strip()
            if not line:
                flush_action()
                flush_dialogue()
                in_character_context = False
                current_character = ""
                continue

            if scene_heading_re.match(line):
                flush_action()
                flush_dialogue()
                blocks.append({"type": "SCENE_HEADING", "text": line, "start_line": line_no, "end_line": line_no})
                in_character_context = False
                current_character = ""
                continue

            if transition_re.match(line) or (line.isupper() and line.endswith(":")):
                flush_action()
                flush_dialogue()
                blocks.append({"type": "TRANSITION", "text": line, "start_line": line_no, "end_line": line_no})
                in_character_context = False
                current_character = ""
                continue

            is_character = False
            if line.isupper() and len(line) < 40 and not line.endswith("."):
                next_index = index + 1
                while next_index < len(lines) and not lines[next_index].strip():
                    next_index += 1
                if next_index < len(lines):
                    next_line = lines[next_index].strip()
                    if next_line.startswith("(") or not next_line.isupper():
                        is_character = True
            if is_character:
                flush_action()
                flush_dialogue()
                blocks.append({"type": "CHARACTER", "text": line, "start_line": line_no, "end_line": line_no})
                current_character = re.sub(r'\s*\(.*?\)', '', line).strip()
                voiceover = bool(re.search(r'\((?:V\.?O\.?|O\.?S\.?)\)', line))
                in_character_context = True
                continue

            if parenthetical_re.match(line):
                flush_action()
                flush_dialogue()
                blocks.append({
                    "type": "PARENTHETICAL", "text": line, "start_line": line_no, "end_line": line_no,
                    "speaker": current_character, "voiceover": voiceover,
                })
                continue

            if in_character_context:
                dialogue_lines.append((line_no, line))
                continue

            if line.isupper() and len(line) < 45:
                flush_action()
                blocks.append({"type": "SHOT_HEADER", "text": line, "start_line": line_no, "end_line": line_no})
                continue

            flush_dialogue()
            action_lines.append((line_no, line))

        flush_action()
        flush_dialogue()
        return blocks

    def _breakdown_shots(self, script, char_dict, loc_dict, registry, aspect, model, url):
        print("  ├─ [Shot Pipeline] Running Pass 1: screenplay block breakdown...")
        source_blocks = self._screenplay_source_blocks(script)
        pages, page = [], []
        page_lines = 0
        previous_type = None
        for block in source_blocks:
            block_type = block["type"]
            width = SCREENPLAY_LINE_WIDTH
            if block_type in {"CHARACTER", "PARENTHETICAL", "DIALOGUE"}:
                indent = {"CHARACTER": 28, "PARENTHETICAL": 20, "DIALOGUE": 14}[block_type]
                width = max(1, SCREENPLAY_LINE_WIDTH - indent)
            wrapped_lines = max(1, (len(block["text"]) + width - 1) // width)
            if block_type == "ACTION" and previous_type not in {None, "ACTION"}:
                wrapped_lines += 1
            elif block_type in {"SCENE_HEADING", "TRANSITION", "SHOT_HEADER"}:
                if previous_type is not None:
                    wrapped_lines += 1
                wrapped_lines += 1
            elif block_type == "CHARACTER" and previous_type not in {"CHARACTER", "PARENTHETICAL", "DIALOGUE"}:
                wrapped_lines += 1
            if page and page_lines + wrapped_lines > SCREENPLAY_PAGE_LINES:
                pages.append((page, page_lines))
                page, page_lines = [], 0
            page.append(block)
            page_lines += wrapped_lines
            previous_type = block_type
        if page:
            pages.append((page, page_lines))

        prompt = (SHOT_BREAKDOWN_PROMPT.replace("@@REGISTRY@@", _registry_listing(registry, words=30, with_palette=True))
                  .replace("@@ASPECT@@", aspect).replace("@@MIN@@", str(MIN_H3_SHOT_SECONDS))
                  .replace("@@CHAR_DEFS@@", json.dumps(char_dict)).replace("@@LOC_DEFS@@", json.dumps(loc_dict)))
        shots = []
        current_location = None
        current_heading = ""
        for page_no, (source_page, formatted_page_lines) in enumerate(pages, 1):
            _check_processing_interrupted()
            source_text = "\n".join(
                f"{block_id}: {block['type']} (source lines {block['start_line']}-{block['end_line']}): {block['text']}"
                for block_id, block in enumerate(source_page, 1)
            )
            page_words = sum(len(block["text"].split()) for block in source_page)
            target_seconds = max(MIN_SHOT_SECONDS,
                                 round(formatted_page_lines * SECONDS_PER_PAGE / SCREENPLAY_PAGE_LINES))
            # A shot's scene heading is the last heading at or before its source
            # line on this page. A page that opens mid-scene inherits the heading
            # of the previous page instead of losing it at the page break.
            headings_before = []
            scene_heading = current_heading
            for source_block in source_page:
                if source_block["type"] == "SCENE_HEADING":
                    scene_heading = source_block["text"].upper()
                headings_before.append((source_block["start_line"], scene_heading))

            def heading_for_source_line(line):
                found = current_heading
                for start, value in headings_before:
                    if start > line:
                        break
                    found = value
                return found

            request = (f"{prompt}\n\nSCREENPLAY PAGE {page_no}/{len(pages)}; approximate pacing target {target_seconds}s. "
                       "Use short action paragraphs as likely visual beats; split a paragraph only when it contains distinct sequential visual changes. "
                       "Do not make camera cuts just because there is a new dialogue line; keep a short exchange together when it plays in one setup. Make every shot differ from the shot before it in shot size or camera angle; never repeat both. "
                       "Use source_blocks to cover each ACTION and DIALOGUE block exactly; scene headings, character cues, parentheticals and transitions are context, not separate required shots. "
                       "Use around 15-30 words and 1-3 formatted lines as soft targets for action beats, never as truncation limits. "
                       "Do not truncate, omit, or rewrite spoken dialogue.\n"
                       f"PAGE SOURCE BLOCKS (local ID, type, source lines, exact text):\n{source_text}")
            response = self._call_ollama_api(request, model, url, timeout=900)
            page_shots = []
            for obj in _parse_json_objects(response):
                ids = obj.get("source_blocks", obj.get("source_lines", []))
                if not isinstance(ids, (list, tuple)):
                    ids = [ids]
                block_ids = sorted({int(value) for value in ids
                                    if str(value).isdigit() and 1 <= int(value) <= len(source_page)})
                if not block_ids or not any(key in obj for key in ("action", "characters", "props", "camera")):
                    continue

                def assets(key, kind):
                    found = [registry.lookup(name, {kind}) for name in self._as_name_list(obj.get(key))]
                    unique = {_akey(asset): asset for asset in found if asset is not None}
                    return sorted(unique.values(), key=lambda asset: (KIND_ORDER[asset["kind"]], asset["seq"]))

                context_blocks = [source_page[block_id - 1] for block_id in block_ids]
                for context_block in context_blocks:
                    if context_block["type"] == "SCENE_HEADING":
                        heading = context_block["text"].upper()
                        current_location = next((asset for asset in registry.ordered({KIND_LOCATION})
                                                 if asset["key"] in heading or asset["name"] in heading), None)
                content_blocks = [block for block in context_blocks if block["type"] in {"ACTION", "DIALOGUE"}]
                if not content_blocks:
                    continue
                locations = assets("location", KIND_LOCATION) or assets("locations", KIND_LOCATION)
                if not locations and current_location is not None:
                    locations = [current_location]
                source_content = " ".join(block["text"] for block in content_blocks)
                page_shots.append({
                    "source_line": min(block["start_line"] for block in content_blocks),
                    "source_text": source_content,
                    "heading": heading_for_source_line(
                        min(block["start_line"] for block in content_blocks)),
                    "characters": assets("characters", KIND_CHARACTER), "props": assets("props", KIND_PROP),
                    "locations": locations, "camera": str(obj.get("camera", "")).strip(),
                    "duration": obj.get("duration_seconds"),
                    "action": str(obj.get("action", "")).strip() or source_content,
                    "soundscape": str(obj.get("soundscape", "")).strip(),
                    "continuity": str(obj.get("continuity", "")).strip(), "_from_llm": True,
                    "_block_ids": block_ids,
                    "_content_ids": [block_id for block_id in block_ids
                                     if source_page[block_id - 1]["type"] in {"ACTION", "DIALOGUE"}],
                })

            page_shots, covered = _resolve_shot_coverage(page_shots, source_page)

            # Preserve every action paragraph and dialogue exchange if the model misses a block.
            for block_id, block in enumerate(source_page, 1):
                if block["type"] == "SCENE_HEADING":
                    heading = block["text"].upper()
                    current_location = next((asset for asset in registry.ordered({KIND_LOCATION})
                                             if asset["key"] in heading or asset["name"] in heading), None)
                if block_id in covered or block["type"] not in {"ACTION", "DIALOGUE"}:
                    continue
                # A shot already staged this text even though it did not claim the block ID.
                if any(_quotes_line(shot.get("action"), block["text"]) for shot in page_shots):
                    continue
                text = _synthesized_dialogue(block) if block["type"] == "DIALOGUE" else block["text"]
                if not text:
                    continue
                page_shots.append({
                    "source_line": block["start_line"], "source_text": block["text"],
                    "heading": heading_for_source_line(block["start_line"]),
                    "characters": [], "props": [], "locations": [current_location] if current_location else [],
                    "camera": _continuation_camera(page_shots[-1].get("camera") if page_shots else ""),
                    "duration": MIN_SHOT_SECONDS,
                    "action": text,
                    "continuity": "FIXED: preserve the current scene state. VARIABLE: show this action beat or dialogue exchange.",
                    "_from_llm": False,
                })

            for source_block in source_page:
                if source_block["type"] == "SCENE_HEADING":
                    current_heading = source_block["text"].upper()

            page_shots.sort(key=lambda shot: shot["source_line"])
            raw_durations = [max(MIN_H3_SHOT_SECONDS, self._shot_duration(shot)) for shot in page_shots]
            target_seconds = max(target_seconds, sum(raw_durations))
            extra = target_seconds - sum(raw_durations)
            weights = [max(1, len(shot["source_text"].split())) for shot in page_shots]
            weight_total = sum(weights) or 1
            fractional = [extra * weight / weight_total for weight in weights]
            increments = [int(value) for value in fractional]
            remainder = extra - sum(increments)
            for index in sorted(range(len(weights)), key=lambda i: fractional[i] - increments[i], reverse=True)[:remainder]:
                increments[index] += 1
            for shot, duration, increment in zip(page_shots, raw_durations, increments):
                shot["shot"] = len(shots) + 1
                shot["duration"] = duration + increment
                shots.append(shot)
        for shot in shots:
            shot["soundscape"] = _shot_foley_soundscape(shot)
        return shots

    def _shot_brief(self, s, words=60):
        names = lambda items: ", ".join(a["name"] for a in items) or "-"
        return (f"Shot {s['shot']}: location={names(s['locations'])}; characters={names(s['characters'])}; "
                f"props={names(s['props'])}; camera={s['camera'] or '-'}; action={_short_desc(s['action'], words)}")

    # ---------------- heuristic / template paths ----------------
    def _camera_sentence(self, text):
        gear, lens, angle, movement = self._infer_camera_specs(text)
        size = {"Close-up": "a close-up shot", "Wide Angle": "a wide shot", "Medium Shot": "a medium shot",
                "OTS (Over The Shoulder)": "an over-the-shoulder shot", "Dutch Angle": "a Dutch-angle shot",
                "Low Angle": "a low-angle shot", "High Angle": "a high-angle shot"}.get(angle, "an eye-level shot")
        move = {"Static": "The camera holds a locked-off static shot",
                "Tracking": "The camera follows the action in a tracking shot with small amplitude at moderate speed",
                "Dolly In/Out": "The camera pushes in with small amplitude at slow speed",
                "Handheld / Micro-jitter": "The camera shakes slightly",
                "Pan": "The camera pans with small amplitude at slow speed",
                "Tilt": "The camera tilts with small amplitude at slow speed"}.get(movement, "The camera holds a locked-off static shot")
        return f"{move}, framed as {size}."

    def _dialogue_to_d_syntax(self, text, speakers=None):
        """'NAME says [in ...]: "line"' -> 'NAME (S1) says, <d>[English] line</d>' with speaker IDs shared across calls."""
        speakers = speakers if speakers is not None else {}

        def rep(m):
            who = m.group(1).strip()
            sid = speakers.setdefault(who, len(speakers) + 1)
            delivery = (m.group(2) or "")
            line = (m.group("dq") or m.group("sq") or "").strip()
            if "voiceover" in delivery.lower():
                says = "says in an off-screen voiceover"
            elif delivery.strip():
                says = "says " + delivery.strip()
            else:
                says = "says"
            return f'{who} (S{sid}) {says}, <d>[English] {line}</d>'

        return _D_SPOKEN_RE.sub(rep, text)

    def _shots_from_blocks(self, blocks, aspect, registry):
        shots = []
        state = {"loc": None, "heading": "", "chars": set(), "desc": [], "dialogue": [], "curr_char": ""}
        char_assets = registry.ordered({KIND_CHARACTER})
        prop_assets = registry.ordered({KIND_PROP})
        loc_assets = registry.ordered({KIND_LOCATION})

        def finalize():
            if not state["desc"] and not state["dialogue"]:
                return
            desc = " ".join(state["desc"])
            dialogue = " ".join(state["dialogue"])
            text_up = f"{desc} {dialogue}".upper()
            chars = [a for a in char_assets if a["name"] in text_up or a["name"] in state["chars"]]
            props = [a for a in prop_assets if a["name"] in text_up][:max(0, MAX_REF_IMAGES - len(chars))]
            locs = [state["loc"]] if state["loc"] else []
            action = desc
            if dialogue:
                action = f"{desc} {dialogue}".strip()
            shots.append({
                "shot": len(shots) + 1, "characters": chars, "props": props, "locations": locs,
                "heading": state["heading"],
                "camera": self._camera_sentence(desc),
                "duration": None, "action": action, "desc": desc, "dialogue": dialogue, "continuity": "", "_from_llm": False,
            })
            state["desc"], state["dialogue"], state["chars"] = [], [], set()

        for btype, text in blocks:
            if btype == 'SCENE_HEADING':
                finalize()
                heading = text.upper()
                state["heading"] = heading
                state["loc"] = None
                for a in loc_assets:
                    if a["key"] in heading or a["name"] in heading:
                        state["loc"] = a
                        break
            elif btype == 'SHOT_HEADER':
                finalize()
                state["desc"].append(f"[{text}]")
            elif btype == 'ACTION':
                if state["dialogue"]:
                    finalize()
                state["desc"].append(text)
            elif btype == 'CHARACTER':
                cue = text.strip().upper()
                state["voiceover"] = bool(re.search(r"\((?:V\.?O\.?|O\.?S\.?)\)", cue))
                state["curr_char"] = re.sub(r"\s*\(.*?\)", "", cue).strip()
                state["chars"].add(state["curr_char"])
            elif btype == 'DIALOGUE':
                delivery = " in an off-screen voiceover" if state.get("voiceover") else ""
                state["dialogue"].append(f'{state["curr_char"]} says{delivery}: "{text}"')
        finalize()
        for shot in shots:
            shot["soundscape"] = _shot_foley_soundscape(shot)
        return shots

    def _timeline_shots(self, items, duration, registry):
        """Timeline items -> shots, one per utterance group or instrumental stretch.

        Each shot's length comes from the transcript timing and the whole list adds up to the
        audio's real length, so the rendered video lands on the words that belong to it.
        """
        characters = {a["name"].upper(): a for a in registry.ordered({KIND_CHARACTER})}
        lengths = _timeline_lengths(items, duration)
        upcoming = [""] * len(items)
        nxt = ""
        for index in range(len(items) - 1, -1, -1):
            upcoming[index] = nxt
            if items[index]["kind"] == "dialogue" and items[index].get("cue"):
                nxt = items[index]["cue"]
        shots, last_cue = [], ""
        for index, (item, seconds) in enumerate(zip(items, lengths), 1):
            cue = item.get("cue") or last_cue or upcoming[index - 1]
            last_cue = cue or last_cue
            actor = characters.get(str(cue).upper())
            if item["kind"] == "dialogue":
                spoken = " ".join(line["text"] for line in item["lines"])
                desc = f"{cue} performs the line in the scene."
                dialogue = f'{cue} says: "{spoken}"'
                action = f"{desc} {dialogue}"
                camera = self._camera_sentence(spoken)
            else:
                dialogue = ""
                if index == 1:
                    passage = "The scene opens on the instrumental"
                elif index == len(items):
                    passage = "The closing instrumental plays the scene out"
                elif items[index - 2]["kind"] == "instrumental":
                    passage = "The instrumental continues"
                else:
                    passage = "The instrumental break carries the shot"
                desc = (f"{passage}: the camera holds on the scene and the surrounding action while "
                        "the music plays, with no dialogue.")
                action = desc
                camera = self._camera_sentence("")
            shots.append({
                "shot": index, "characters": [actor] if actor else [], "props": [], "locations": [],
                "camera": camera, "duration": seconds, "action": action, "desc": desc,
                "dialogue": dialogue, "continuity": "", "_from_llm": False,
            })
        for shot in shots:
            shot["soundscape"] = _shot_foley_soundscape(shot)
        return shots

    # ---------------- story: shot list + beats ----------------
    @staticmethod
    def _timestamp(seconds):
        """MM:SS.mmm beat stamp (H3 rewinds every shot to 00:00.000); HH:MM:SS above an hour."""
        total_ms = max(0, int(round(float(seconds) * 1000)))
        hours, remainder = divmod(total_ms, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        whole_seconds, milliseconds = divmod(remainder, 1000)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"
        return f"{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"

    def _beat_fallback(self, shot, idx):
        """One template beat for a shot; the spoken line is added once, never repeated."""
        desc = str(shot.get("desc") or "").strip()
        dialogue = str(shot.get("dialogue") or "").strip()
        if dialogue:
            prose = _short_desc(desc, 26).rstrip(".") if desc else ""
            return f"{prose}. {dialogue}" if prose else dialogue
        action = _short_desc(str(shot.get("action") or ""), 45).rstrip(".")
        return f"{action}." if action.strip() else ""

    def _write_story_beats(self, shots, registry, model, url):
        total = len(shots)
        print(f"     [Story Beats] Total story beats to generate: {total}")
        beats = {}
        for batch_offset in range(0, total, STORY_BEAT_BATCH_SIZE):
            batch = shots[batch_offset:batch_offset + STORY_BEAT_BATCH_SIZE]
            first_shot = batch[0]["shot"]
            last_shot = batch[-1]["shot"]
            print(f"     [Story Beats] Requesting shots {first_shot}–{last_shot} of {total}...")
            compact = []
            for shot in batch:
                compact.append(json.dumps({
                    "shot": shot["shot"], "duration_seconds": self._shot_duration(shot),
                    "location": [a["name"] for a in shot["locations"]],
                    "characters": [a["name"] for a in shot["characters"]],
                    "props": [a["name"] for a in shot["props"]],
                    "camera": shot["camera"], "action": shot["action"], "continuity": shot["continuity"],
                }, ensure_ascii=False))
            system = (STORY_BEATS_PROMPT.replace("@@REGISTRY@@", _registry_listing(registry, words=20))
                      .replace("@@BREAKDOWN@@", "\n".join(compact)))
            res = self._call_ollama_api(system, model, url, timeout=600)
            reported = []
            for line in _strip_fences(res).splitlines():
                line = line.strip()
                if not line:
                    continue
                shot_id, rest = 0, line
                if line.startswith("[") and "]" in line:
                    head, rest = line[1:].split("]", 1)
                    head = head.strip().lower()
                    if head.startswith("shot"):
                        head = head[4:].strip()
                    if head.isdigit():
                        shot_id = int(head)
                if not shot_id:
                    for separator in (":", ")", "."):
                        head, _, rest = line.partition(separator)
                        if head.strip().isdigit():
                            shot_id = int(head.strip())
                            break
                if shot_id:
                    reported.append((shot_id, rest.strip()))
                elif reported and _BEAT_MARKER_RE.search(line):
                    previous_id, previous = reported[-1]
                    reported[-1] = (previous_id, f"{previous} {line}".strip())

            # Some models number each batch from 1, while others preserve global IDs.
            batch_uses_global_ids = any(first_shot <= shot_id <= last_shot and shot_id > len(batch)
                                        for shot_id, _ in reported)
            batch_beats = {}
            for shot_id, text in reported:
                if batch_uses_global_ids:
                    global_id = shot_id if first_shot <= shot_id <= last_shot else None
                else:
                    global_id = first_shot + shot_id - 1 if 1 <= shot_id <= len(batch) else None
                if global_id is not None and global_id not in batch_beats:
                    batch_beats[global_id] = text
            beats.update(batch_beats)
            parsed_ids = sorted(batch_beats)
            parsed_label = f"shot IDs {parsed_ids[0]}–{parsed_ids[-1]}" if parsed_ids else "no shot IDs"
            print(f"     [Story Beats] Parsed {len(batch_beats)}/{len(batch)} beats ({parsed_label}).")
            print(f"     [Story Beats] Batch {first_shot}–{last_shot}: parsed {len(batch_beats)}/{len(batch)} beats.")
        print(f"     [Story Beats] Parsed {len(beats)}/{total} beats total.")
        return beats

    def _build_story(self, blocks, script, char_dict, loc_dict, registry, aspect, use_llm, model, url, tw,
                     audio_timeline=None, style_text=""):
        shots = []
        lengths = []
        if audio_timeline:
            # The wired audio already decided where every line and every instrumental stretch
            # sits, so the timeline replaces the shot breakdown and fixes each shot's length.
            duration = float(audio_timeline[-1]["end"])
            print(f"  ├─ [Audio Timeline] Laying {len(audio_timeline)} timeline beat(s) over {duration:.2f}s of audio...")
            shots = self._timeline_shots(audio_timeline, duration, registry)
            lengths = [shot["duration"] for shot in shots]
            if use_llm:
                print("  ├─ [Audio Timeline] Shot boundaries follow the audio; the LLM writes the beats inside them.")
            print(f"  └─ [Audio Timeline] {len(shots)} shot(s) totalling {sum(lengths)}s for "
                  f"{duration:.2f}s of audio "
                  f"({sum(1 for item in audio_timeline if item['kind'] == 'instrumental')} instrumental)")
        else:
            if use_llm:
                shots = self._breakdown_shots(script, char_dict, loc_dict, registry, aspect, model, url)
                if not shots:
                    print("  ├─ ⚠️ Shot breakdown bypassed or unfulfilling. Switching to heuristic fallback...")
            if not shots:
                print("  ├─ Running rule-based heuristic shot generator...")
                shots = self._shots_from_blocks(blocks, aspect, registry)
            lengths = [max(MIN_H3_SHOT_SECONDS, self._shot_duration(s)) for s in shots]
        if not shots:
            return "", "", []

        # ---- shot list: shared definitions and style, then one [Shot N] line per shot
        out = _assemble_shot_list(shots, registry, tw, style=style_text)
        self._log_assembly("Shot list", out)
        shot_list_text = out["text"]

        # ---- story beats: shot-local micro-beats that reuse the shot list's <Subject N> labels
        raw = {}
        if use_llm:
            print("  ├─ [Story Pipeline] Writing timestamped story beats...")
            raw = self._write_story_beats(shots, registry, model, url)
        rx, lookup = _compile_matcher(registry.ordered())
        speakers = {}
        lines = []
        for idx, shot in enumerate(shots):
            text = raw.get(shot["shot"]) or raw.get(idx + 1) or ""
            if not text:
                if use_llm:
                    print(f"  ├─ ⚠️ No story beat returned for shot {shot['shot']}; using template beat.")
                text = self._beat_fallback(shot, idx)
            parsed = _parse_beat_entries(text)
            entries = _fit_beats_to_duration(parsed, lengths[idx])
            if len(entries) < len(parsed):
                print(f"  ├─ ⚠️ Shot {shot['shot']}: dropped {len(parsed) - len(entries)} beat(s) outside its {lengths[idx]}s duration.")
            rendered = []
            for start, beat in entries:
                beat = self._dialogue_to_d_syntax(_clean_block(beat), speakers)
                beat = _collapse(_SRC_RE.sub("", _apply_labels(beat, rx, lookup, out["labels"])))
                if beat:
                    rendered.append(f"[{self._timestamp(start)}] {beat}")
            if not rendered:
                only = _collapse(self._beat_fallback(shot, idx)) or "the shot holds on the scene"
                rendered = [f"[{self._timestamp(0.0)}] {only}"]
            lines.append(f"[Shot {shot['shot']}] " + " ".join(rendered))
        return shot_list_text, "\n".join(lines), lengths

    # ---------------- logging helpers ----------------
    def _log_assembly(self, label, out):
        if out["used"]:
            table = "; ".join(f"{a['name']} = {out['labels'][_akey(a)]['subject']}/{out['labels'][_akey(a)]['source']}" for a in out["used"])
        else:
            table = "no references (base T2VA format)"
        print(f"  │   🏷️ {label}: {table}")
        for w in out["warnings"]:
            print(f"  │   ⚠️ {label}: {w}")

    def _warn_stray_names(self, text, registry, kinds, owner):
        up = _norm(text)
        for a in registry.ordered(kinds):
            if a["name"] != owner and a["name"] in up:
                print(f"  │   ⚠️ {owner}: prompt text contains '{a['name']}', which a name-based reference filter may attach.")

    def _infer_camera_specs(self, text):
        t = text.lower()
        gear = "Tripod"
        lens = "35mm"
        angle = "Eye Level"
        movement = "Static"

        if "close-up" in t or "close up" in t or "tight" in t:
            lens = "85mm"
            angle = "Close-up"
        elif "wide" in t or "establishing" in t or "landscape" in t:
            lens = "24mm"
            angle = "Wide Angle"
        elif "medium" in t:
            lens = "50mm"
            angle = "Medium Shot"
        elif "over-the-shoulder" in t or "ots" in t:
            lens = "50mm"
            angle = "OTS (Over The Shoulder)"

        if "tracking" in t or "follows" in t or "running" in t:
            gear = "Steadicam"
            movement = "Tracking"
        elif "dolly" in t or "pushes in" in t or "pulls back" in t:
            gear = "Dolly"
            movement = "Dolly In/Out"
        elif "handheld" in t or "shaky" in t or "steps up" in t:
            gear = "Handheld"
            movement = "Handheld / Micro-jitter"
        elif "pan" in t or "swivels" in t:
            movement = "Pan"
        elif "tilt" in t:
            movement = "Tilt"

        if "dutch" in t or "tilted angle" in t:
            angle = "Dutch Angle"
        elif "low angle" in t or "looking up" in t:
            angle = "Low Angle"
        elif "high angle" in t or "looking down" in t:
            angle = "High Angle"

        return gear, lens, angle, movement

    def _wrap_text(self, text, width, indent_spaces):
        words = text.split()
        lines = []
        curr_line = ""
        indent = " " * indent_spaces
        
        for word in words:
            if not curr_line:
                curr_line = word
            elif len(curr_line) + 1 + len(word) <= width:
                curr_line += " " + word
            else:
                lines.append(indent + curr_line)
                curr_line = word
        if curr_line:
            lines.append(indent + curr_line)
        return "\n".join(lines)

    def _to_plain_text(self, blocks):
        formatted_lines = []
        prev_type = None
        
        for btype, text in blocks:
            if btype in ('SCENE_HEADING', 'SHOT_HEADER'):
                if prev_type is not None:
                    formatted_lines.append("")
                formatted_lines.append(text)
                formatted_lines.append("")
            elif btype == 'TRANSITION':
                if prev_type is not None:
                    formatted_lines.append("")
                formatted_lines.append(" " * 52 + text)
                formatted_lines.append("")
            elif btype == 'CHARACTER':
                if prev_type not in ('CHARACTER', 'PARENTHETICAL', 'DIALOGUE'):
                    formatted_lines.append("")
                formatted_lines.append(" " * 28 + text)
            elif btype == 'PARENTHETICAL':
                formatted_lines.append(self._wrap_text(text, 30, 20))
            elif btype == 'DIALOGUE':
                formatted_lines.append(self._wrap_text(text, 36, 14))
            elif btype == 'ACTION':
                if prev_type is not None and prev_type != 'ACTION':
                    formatted_lines.append("")
                formatted_lines.append(self._wrap_text(text, SCREENPLAY_LINE_WIDTH, 0))
            
            prev_type = btype

        return "\n".join(formatted_lines)

    def _to_print_html(self, blocks, source_text=""):
        """Render a paginated US Letter screenplay preview with screenplay typography.

        When ``source_text`` is given it is a screenplay that is already laid
        out, so its own lines and blank-line spacing are paginated unchanged.
        """
        if source_text:
            lines = source_text.split("\n")
        else:
            lines = self._to_plain_text(blocks).splitlines()
        pages = []
        start = 0
        while start < len(lines):
            end = min(start + SCREENPLAY_PAGE_LINES, len(lines))
            if end < len(lines):
                lower_bound = max(start + 1, end - 8)
                safe_break = next((i for i in range(end, lower_bound - 1, -1)
                                   if lines[i - 1].strip() == ""), None)
                if safe_break is not None:
                    end = safe_break
            pages.append(lines[start:end])
            start = end
        if not pages:
            pages = [[]]

        css = (
            "<style>"
            ".screenplay-pages{display:flex;flex-direction:column;align-items:center;gap:16px;background:#303030;padding:12px 0;}"
            ".screenplay-page{position:relative;box-sizing:border-box;width:8.5in;height:11in;min-height:11in;"
            "padding:1in 1in 1in 1.5in;background:#fff;color:#111;overflow:hidden;box-shadow:0 2px 12px #0008;"
            "font:12pt/11.75pt 'Courier Prime','Courier New',Courier,monospace;}"
            ".screenplay-page-number{position:absolute;top:.5in;right:1in;font:12pt/12pt 'Courier Prime','Courier New',Courier,monospace;}"
            ".screenplay-page-content{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;line-height:11.75pt;}"
            "@media print{.screenplay-pages{display:block;padding:0;background:#fff}.screenplay-page{margin:0;box-shadow:none;page-break-after:always;break-after:page}.screenplay-page:last-child{page-break-after:auto;break-after:auto}}"
            "@page{size:letter;margin:0}"
            "</style>"
        )
        rendered = [css, '<div class="screenplay-pages">']
        for page_number, page_lines in enumerate(pages, 1):
            page_text = html.escape("\n".join(page_lines))
            rendered.append(
                f'<section class="screenplay-page"><div class="screenplay-page-number">{page_number}.</div>'
                f'<pre class="screenplay-page-content">{page_text}</pre></section>'
            )
        rendered.append("</div>")
        return "".join(rendered)

    def _to_fountain(self, blocks):
        out = []
        prev = None
        for btype, text in blocks:
            if btype in ('SCENE_HEADING', 'SHOT_HEADER'):
                out.append(f"\n{text}\n")
            elif btype == 'TRANSITION':
                out.append(f"\n> {text}\n")
            elif btype == 'CHARACTER':
                out.append(f"\n{text}")
            elif btype == 'PARENTHETICAL':
                out.append(f"{text}")
            elif btype == 'DIALOGUE':
                out.append(f"{text}")
            elif btype == 'ACTION':
                if prev != 'ACTION':
                    out.append(f"\n{text}")
                else:
                    out.append(text)
            prev = btype
        return "\n".join(out).strip()

    def _to_html(self, blocks):
        html = [
            '<div style="font-family: \'Courier New\', Courier, monospace; background: #181818; color: #e0e0e0; padding: 12px; line-height: 1.35; font-size: 11px; border: 1px solid #333; border-radius: 4px; box-sizing: border-box;">'
        ]
        
        for btype, text in blocks:
            if btype == 'SCENE_HEADING':
                html.append(f'<div style="font-weight: bold; color: #4cc9f0; margin-top: 14px; margin-bottom: 4px; text-transform: uppercase;">{text}</div>')
            elif btype == 'SHOT_HEADER':
                html.append(f'<div style="font-weight: bold; color: #f72585; margin-top: 10px; margin-bottom: 4px; text-transform: uppercase;">{text}</div>')
            elif btype == 'TRANSITION':
                html.append(f'<div style="text-align: right; margin-top: 8px; margin-bottom: 8px; font-weight: bold; color: #b5179e;">{text}</div>')
            elif btype == 'CHARACTER':
                html.append(f'<div style="margin-left: 38%; margin-top: 10px; margin-bottom: 2px; font-weight: bold; color: #70e000; text-transform: uppercase;">{text}</div>')
            elif btype == 'PARENTHETICAL':
                html.append(f'<div style="margin-left: 28%; max-width: 45%; margin-bottom: 2px; color: #aaaaaa; font-style: italic;">{text}</div>')
            elif btype == 'DIALOGUE':
                html.append(f'<div style="margin-left: 20%; max-width: 55%; margin-bottom: 8px; color: #ffffff;">{text}</div>')
            elif btype == 'ACTION':
                html.append(f'<div style="margin-top: 4px; margin-bottom: 4px; width: 100%; color: #cccccc;">{text}</div>')
                
        html.append('</div>')
        return "".join(html)

class ShotLengthSelectorNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "shot_index": ("INT", {"default": 1, "min": 1, "max": 9999, "step": 1}),
            },
            "optional": {
                "shot_length": ("INT", {"forceInput": True}),
            }
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("selected_length",)
    INPUT_IS_LIST = (False, True)
    FUNCTION = "select_length"
    CATEGORY = "triXope/writing"

    def select_length(self, shot_index, shot_length=None):
        # Unpack shot_index if ComfyUI passed it wrapped inside a list
        if isinstance(shot_index, (list, tuple)):
            shot_index = shot_index[0] if len(shot_index) > 0 else 1

        if not shot_length:
            return (5,)

        # Unpack shot_length if nested inside an extra outer list
        if isinstance(shot_length, (list, tuple)) and len(shot_length) > 0 and isinstance(shot_length[0], (list, tuple)):
            shot_length = shot_length[0]

        idx = max(1, int(shot_index)) - 1
        if idx < len(shot_length):
            selected = shot_length[idx]
        else:
            selected = shot_length[-1]

        if isinstance(selected, (list, tuple)):
            selected = selected[0]

        final_val = max(5, min(9999, int(selected)))
        return (final_val,)

class ShotLengthBufferNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stored_array": ("STRING", {
                    "default": "[5]",
                    "multiline": True
                }),
            },
            "optional": {
                "shot_length": ("INT", {"forceInput": True}),
            }
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("shot_length",)
    OUTPUT_IS_LIST = (True,)
    INPUT_IS_LIST = (False, True)
    FUNCTION = "hold_array"
    CATEGORY = "triXope/writing"

    def hold_array(self, stored_array, shot_length=None):
        # Unpack stored_array if wrapped in a list by ComfyUI
        if isinstance(stored_array, (list, tuple)):
            stored_array = stored_array[0] if len(stored_array) > 0 else "[5]"

        # Check if a live shot_length array is connected
        if shot_length is not None and len(shot_length) > 0:
            if isinstance(shot_length[0], (list, tuple)):
                active_list = [int(x) for x in shot_length[0]]
            else:
                active_list = [int(x) for x in shot_length]

            active_list = [max(5, min(1000008, x)) for x in active_list]
            
            # Send updated JSON to frontend to update stored_array widget
            return {
                "ui": {"stored_array": [json.dumps(active_list)]},
                "result": (active_list,)
            }

        # Fallback to last known saved array when disconnected
        try:
            fallback_list = json.loads(stored_array)
            if not isinstance(fallback_list, list) or len(fallback_list) == 0:
                fallback_list = [5]
        except Exception:
            fallback_list = [5]

        fallback_list = [max(5, min(1000008, int(x))) for x in fallback_list]
        return (fallback_list,)

# --- moved from character_craft.py ------------------------------------------
import sys

RACE_LIST = [
    "Australoid", "Bugbear", "Centaur", "Dhampir", "Dragonborn", "Dwarf", "Elf", "Extraterrestrial", "Fairy", "Giant", "Gnome", "Goblin", "Goliath", "Half-Elf", "Half-Orc", "Halfling", "Hobgoblin", "Human - Mongoloid/Asian", "Human - Negroid/Black",
    "Human - White/Caucasian", "Kobold", "Lizardfolk", "Minotaur", "Orc", "Satyr", "Tiefling", "Vampire", "Werewolf", "Other/Unknown"
]

ROLE_LIST = [
    "Protagonist", "Protagonist's Helper", "Sidekick", "Guardian", "Mentor",
    "Catalyst", "Impact", "Antagonist", "Antagonist's Helper", "Skeptic",
    "Obstacle", "Goal", "Minor Character", "Other/Unknown"
]

EYECOLOR_LIST = [
    "Amber", "Blue", "Brown", "Gray", "Green", "Hazel", "Red", "Yellow",
    "Black", "Other/Unknown"
]

SKINTONE_LIST = [
    "Fair", "Light", "Medium", "Olive", "Tan", "Brown", "Dark Brown",
    "Black", "Other/Unknown"
]

BODYTYPE_LIST = [
    "Athletic", "Ectomorph", "Mesomorph", "Endomorph", "Rectangle", "Triangle", "Spoon",
    "Hourglass", "Top Hourglass", "Bottom Hourglass", "Inverted Triangle",
    "Round or Oval", "Diamond", "Other/Unknown"
]

POSTURE_LIST = [
    "Healthy", "Kyphosis", "Flat Back", "Swayback (Lordosis)",
    "Forward Neck or Head", "Other/Unknown"
]

FACESHAPE_LIST = [
    "Oval", "Round", "Square", "Diamond", "Heart", "Pear", "Oblong",
    "Other/Unknown"
]

HAIRSTYLE_LIST = [
    "Afro", "Asymmetric Cut", "Beehive", "Bald", "Bangs", "Big Hair", "Blowout",
    "Bob Cut", "Bouffant", "Bowl Cut", "Braid", "Brush Cut", "Bun", "Bunches",
    "Burr", "Businessman", "Butch Cut", "Buzz Cut", "Caesar Cut", "Chignon",
    "Chonmage", "Comb Over", "Comma Hair", "Conk", "Cornrows", "Crew Cut",
    "Crop", "Crown Braid", "Croydon Facelift", "Curtained Hair", "Devilock",
    "Dido Flip", "Double Buns", "Dreadlocks", "Duck's Ass", "Eton Crop",
    "Extensions", "Fade", "Fallera Hairdo", "Fauxhawk", "Feather Cut",
    "Feathered Hair", "Finger Waves", "Fishtail Hair", "Flattop",
    "Flipped-up Ends", "Fontange", "French Braid", "French Twist",
    "Fringe (Bangs)", "Frosted Tips", "Full Crown", "Half Crown", "Half Updo",
    "Harvard Clip", "High and Tight", "Highlights", "Hime Cut",
    "Historic Hairstyle", "Hi-Top Fade", "Induction Cut", "Ivy League",
    "Jewfro", "Jheri Curl", "Layered Hair", "Liberty Spikes", "Line Up", "Lob",
    "Long Hair", "Marcel Waves", "Mod Cut", "Mohawk", "Mop-Top", "Mullet",
    "Natural", "Odango", "Oseledets", "Pageboy", "Payot", "Perm", "Pigtails",
    "Pixie Cut", "Pompadour", "Ponyhawk", "Ponytail", "Princeton",
    "Professional Cut", "Psychobilly Wedge", "Queue", "Quiff", "The Rachel",
    "Rattail", "Razor Cut", "Regular Haircut", "Regular Taper Cut", "Ringlets",
    "Shag Cut", "Shape-Up", "Shingle Bob", "Short Back and Sides",
    "Short Brush Cut", "Short Hair", "Slicked-Back", "Spiky Hair",
    "Standard Haircut", "Step Cut", "Surfer Hair", "Taper Cut", "Tail on Back",
    "Tonsure", "Undercut", "Updo", "Waves", "Weave", "Wings", "Other/Unknown"
]

HAIRCOLOR_LIST = [
    "Auburn", "Black", "Blonde", "Blue", "Brown", "Brunette", "Copper", "Gray",
    "Green", "None/Bald", "Pink", "Purple", "Red", "Silver", "White", "Other/Unknown"
]

WARDROBE_LIST = [
    "Streetwear", "Ethnic Fashion", "Formal Office Wear", "Business Casual",
    "Corporate Powerhouse", "Evening Black Tie", "Sports Wear", "Girly",
    "Rockstar", "Preppy", "Skateboarder", "Jock", "Maternity", "Goth",
    "Lolita", "Gothic Lolita", "Hip-Hop", "Chave Culture", "Kawaii",
    "Cowgirl/boy", "Lagenlook", "Fashion", "Scene Fashion", "Girl Next Door",
    "Casual", "Geeky", "Military", "Retro", "Flapper (20’s look)", "Tomboy",
    "Garconne Look", "Vacation (Resort)", "Artsy Fashion", "Grunge", "Punk",
    "Boho/Bohemian", "Psychedelic", "Cosplay", "Haute Couture", "Modest",
    "Rave", "Flamboyant", "Adventurer", "Ankara", "Other/Unknown"
]

LIFESKILL_LIST = [
    "Active Listening", "Adaptability", "Blending In", "Breath Control",
    "Charm", "Clairvoyance", "Communication", "Creativity", "Customer +",
    "Decisiveness", "Empathy", "Senses +", "Foraging", "Haggling",
    "Hospitality", "Humorous", "Leadership", "Lip-Reading", "Logical",
    "Lying", "Management", "Memorization", "Mimicking", "Multitasking",
    "Musicality", "Navigation", "Organization", "Problem-Solving", "Psychic",
    "Psychotic", "Public Speaking", "Regeneration", "Self-Defense",
    "Sharpshooting", "Sleight-of-Hand", "Strength", "Survival Skills",
    "Swifted-Footed", "Teamwork", "Telekinesis", "Throws Voice", "Trustworthy", "Other/Unknown"
]

LIFESTRENGTH_LIST = [
    "Brave", "Reckless", "Idealistic", "Naive", "Funny", "Unserious",
    "Confident", "Arrogant", "Careful", "Timid", "Virtuous", "Rigid",
    "Open-Minded", "Overthinking", "Determined", "Stubborn", "Loyal",
    "Insular", "Humble", "Passive", "Patient", "Unproductive", "Energetic",
    "Exhausting", "Independent", "Poor Teamwork", "Imaginative",
    "Unrealistic", "Charismatic", "Self-Absorbed", "Emotional", "Illogical",
    "Proud", "Vain", "Driven", "Greedy", "Logical", "Low Empathy", "Honest",
    "Blunt", "Decisive", "Impulsive", "Leadership", "Bossy", "Focused",
    "Addictive", "Curious", "Aimless", "Kind", "Unassertive", "Connoisseur",
    "Glutton", "Content", "Unambitious", "Principled", "Intolerant",
    "Charming", "Deceitful", "Adaptable", "Unstructured", "Realistic",
    "Cynical", "Other/Unknown"
]

HOBBY_LIST = [
    "None", "Animal Watch", "Art", "Astronomy", "Billiards", "Bowling", "Camping",
    "Collecting", "Cooking", "Crafts", "Dance", "Darts", "Explosives",
    "Fishing", "Gaming", "Gambling", "Gardening", "Hunting", "Magic", "Movies",
    "Music", "Parkour", "Photography", "Puzzles", "Racing", "Reading",
    "Sewing", "Skating", "Sports/Fitness", "Travelling", "Writing",
    "Other/Unknown"
]

MUSICALINTEREST_LIST = [
    "None", "Alternative", "Blues", "Children's Music", "Classical", "Comedy",
    "Country", "Dance", "Disco", "Easy Listening", "Electronic", "Enka",
    "Folk", "Hip-Hop/Rap", "Holiday", "Indie", "Industrial", "Inspirational",
    "Instrumental", "Jazz", "Latin", "Opera", "Pop", "Progressive",
    "R&B/Soul", "Reggae", "Rock", "World", "Other/Unknown"
]

BADHABIT_LIST = [
    "None", "Abusive", "Alcoholic", "Avoids Eyes", "Belches", "Breaks Promises",
    "Cheats", "Chews Tobacco", "Chews Loudly", "Cracks Joints", "Daydreams",
    "Farts", "Fidgets", "Freeloads", "Gambles", "Gossips", "Grinds Teeth",
    "Hoarder", "Hums", "Indecisive", "Leaves Lid Up", "Licks Lips", "Litters",
    "Lies", "Mimicking", "Multitasks", "Nail Bites", "Negative",
    "Night Snacks", "Nose Picks", "Obsesses", "Overeats", "Over-medicates",
    "Oversleeps", "Overspends", "Picks Scabs", "Picks Teeth", "Plays w/ Hair",
    "Pops Gum", "Pops Zits", "Procrastinates", "Public Affection", "Sedentary",
    "Slang", "Slouches", "Smokes", "Speeds", "Spits", "Steals", "Stereotypes",
    "Swears", "Taps Foot", "Tardy", "Views Porn", "Violent", "Other/Unknown"
]

FAITH_LIST = [
    "Non-Spiritual", "Atheism", "Baha'i", "Buddhism", "Candomble", "Christianity", "Hinduism",
    "Islam", "Jainism", "Jehovah's Witness", "Judaism", "Mormonism",
    "Paganism", "Rastafari", "Santeria", "Shinto", "Sikhism", "Spiritualism",
    "Taoism", "Unitarianism", "Zoroastrianism", "Other/Unknown"
]

PET_LIST = [
    "None", "Alpaca", "Ant Farm", "Bird", "Cat", "Dog", "Ferret", "Fish",
    "Frog/Toad", "Gecko", "Gerbil", "Goat", "Guinea Pig", "Hamster", "Hedgehog",
    "Hermit Crab", "Horse", "Iguana", "Mantis", "Mouse", "Newt", "Pig",
    "Rabbit", "Rat", "Salamander", "Sheep", "Skunk", "Snake", "Spider",
    "Stick-Bug", "Turtle", "Other/Unknown"
]

PERSONALITYTYPE_LIST = [
    "The Architect/Thinker", "The Champion", "The Commander", "The Composer",
    "The Counselor", "The Craftsman", "The Dynamo/Doer", "The Healer/Idealist",
    "The Inspector", "The Mastermind", "The Performer",
    "The Protector/Nurturer", "The Provider", "The Supervisor",
    "The Teacher/Giver", "The Visionary", "Other/Unknown"
]

PHOBIA_LIST = [
    "None", "Achluophobia - darkness", "Acrophobia - heights",
    "Aerophobia - flying", "Algophobia - pain", "Alektorophobia - chickens",
    "Agoraphobia - crowds", "Aichmophobia - needles",
    "Amaxophobia - riding in a car", "Androphobia - men",
    "Anginophobia - choking", "Anthophobia - flowers",
    "Anthropophobia - people", "Aphenphosmphobia - being touched",
    "Arachnophobia - spiders", "Arithmophobia - numbers",
    "Astraphobia - thunder & lightning", "Ataxophobia - disorder",
    "Atelophobia - imperfection", "Atychiphobia - failure",
    "Autophobia - being alone", "Bacteriophobia - bacteria",
    "Barophobia - gravity", "Bathmophobia - steep slopes",
    "Batrachophobia - amphibians", "Belonephobia - pins & needles",
    "Bibliophobia - books", "Botanophobia - plants", "Cacophobia - ugliness",
    "Catagelophobia - being ridiculed", "Catoptrophobia - mirrors",
    "Chionophobia - snow", "Chromophobia - colors",
    "Chronomentrophobia - clocks", "Claustrophobia - confined spaces",
    "Coulrophobia - clowns", "Cyberphobia - computers", "Cynophobia - dogs",
    "Dendrophobia - trees", "Dentophobia - dentists", "Domatophobia - houses",
    "Dystychiphobia - accidents", "Ecophobia - home", "Elurophobia - cats",
    "Entomophobia - insects", "Ephebiphobia - teenagers",
    "Equinophobia - horses", "Gamophobia - marriage", "Genuphobia - knees",
    "Glossophobia - public speaking", "Gynophobia - women", "Heliophobia - sun",
    "Hemophobia - blood", "Herpetophobia - reptiles", "Hydrophobia - water",
    "Hypochondria - illness", "Iatrophobia - doctors",
    "Insectophobia - insects", "Koinoniphobia - rooms full of people",
    "Leukophobia - color white", "Lilapsophobia - tornadoes & hurricanes",
    "Lockiophobia - childbirth", "Mageirocophobia - cooking",
    "Megalophobia - large things", "Melanophobia - color black",
    "Microphobia - small things", "Mysophobia - dirt & germs",
    "Necrophobia - death or dead things", "Noctiphobia - night",
    "Nosocomephobia - hospitals", "Nyctophobia - the dark",
    "Obesophobia - gaining weight", "Octophobia - figure 8",
    "Ombrophobia - rain", "Ophidiophobia - snakes", "Ornithophobia - birds",
    "Papyrophobia - paper", "Pathophobia - disease", "Pedophobia - children",
    "Philophobia - love", "Phobophobia - phobias", "Podophobia - feet",
    "Pogonophobia - beards", "Porphyrophobia - color purple",
    "Pteridophobia - ferns", "Pteromerhanophobia - flying", "Pyrophobia - fire",
    "Samhainophobia - Halloween", "Scolionophobia - school",
    "Selenophobia - the moon", "Sociophobia - social evaluation",
    "Somniphobia - sleep", "Tachophobia - speed", "Technophobia - technology",
    "Tonitrophobia - thunder", "Trypanophobia - needles or injections",
    "Venustraphobia - beautiful women", "Verminophobia - germs",
    "Wiccaphobia - witches & witchcraft", "Xenophobia - strangers or foreigners",
    "Zoophobia - animals", "Other/Unknown"
]

OCCUPATION_LIST = [
    "Unemployed", "Computers & Technology", "Health Care", "Education & Social Services",
    "Arts & Communication", "Trades & Transportation",
    "Management, Business, & Finance", "Architecture & Engineering",
    "Farming & Agriculture", "Science", "Hospitality & Tourism",
    "Law & Enforcement", "Other/Unknown"
]

INCOME_LIST = [
    "$0 - $10,000", "$10,000 - $20,000", "$20,000 - $30,000",
    "$30,000 - $40,000", "$40,000 - $50,000", "$50,000 - $60,000",
    "$60,000 - $70,000", "$70,000 - $80,000", "$80,000 - $90,000",
    "$90,000 - $100,000", "$100,000 - $200,000", "$200,000 - $300,000",
    "$300,000 - $400,000", "$400,000 - $500,000", "$500,000 - $600,000",
    "$600,000 - $700,000", "$700,000 - $800,000", "$800,000 - $900,000",
    "$900,000 - $1,000,000", "greater than $1,000,000", "Other/Unknown"
]

SEXUALORIENTATION_LIST = [
    "Straight", "Gay", "Bi-Sexual", "Other/Unknown"
]

MARITALSTATUS_LIST = [
    "Married", "Single", "Divorced", "Separated", "Widowed", "Other/Unknown"
]

RELATIONTOPROTAGONIST_LIST = [
    "Self", "Grandparent", "Parent", "Sibling", "Child", "Cousin",
    "Aunt/Uncle", "Niece/Nephew", "Significant Other", "Other Relative",
    "Friend", "Nemesis", "Other/Unknown"
]

FIRSTAPPEARANCE_LIST = [
    "Act I (Beginning)", "Act II (Middle)", "Act III (End)", "Exposition",
    "Inciting Incident", "Rising Action", "Climax", "Falling Action",
    "Moment of Final Suspense", "Resolution", "Other/Unknown"
]


class TriXopeCharacterCraft:
    """
    A custom node for ComfyUI to craft character details.
    """
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "enabled": ("BOOLEAN", {"default": True, "label_on": "On", "label_off": "Off"}),
                **{name: (kind, dict(options))
                   for name, kind, options in _character_craft_spec()},
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("character_info",)
    FUNCTION = "generate_character"
    CATEGORY = "triXope/writing"

    def generate_character(self, **kwargs):
        if not kwargs.get("enabled", True):
            return ("",)
        name = kwargs.get("Name")
        age = kwargs.get("Age")
        race = kwargs.get("Race")
        gender = kwargs.get("Gender")
        role = kwargs.get("Role")
        eye_color = kwargs.get("Eye Color")
        skin_tone = kwargs.get("Skin Tone")
        body_type = kwargs.get("Body Type")
        posture = kwargs.get("Posture")
        face_shape = kwargs.get("Face Shape")
        hair_style = kwargs.get("Hair Style")
        hair_color = kwargs.get("Hair Color")
        wardrobe = kwargs.get("Wardrobe")
        life_skill = kwargs.get("Life Skill")
        life_strength = kwargs.get("Life Strength")
        hobby = kwargs.get("Hobby")
        musical_interest = kwargs.get("Musical Interest")
        bad_habit = kwargs.get("Bad Habit")
        faith = kwargs.get("Faith")
        pet = kwargs.get("Pet")
        personality_type = kwargs.get("Personality Type")
        phobia = kwargs.get("Phobia")
        occupation = kwargs.get("Occupation")
        income = kwargs.get("Income")
        sexual_orientation = kwargs.get("Sexual Orientation")
        marital_status = kwargs.get("Marital Status")
        relation_to_protagonist = kwargs.get("Relation To Protagonist")
        first_appearance = kwargs.get("First Appearance")
        details = kwargs.get("Additional Details")

        output_text = (
            f"Name: {name}\n"
            f"Age: {age}\n"
            f"Race: {race}\n"
            f"Gender: {gender}\n"
            f"Role: {role}\n"
            f"Eye Color: {eye_color}\n"
            f"Skin Tone: {skin_tone}\n"
            f"Body Type: {body_type}\n"
            f"Posture: {posture}\n"
            f"Face Shape: {face_shape}\n"
            f"Hair Style: {hair_style}\n"
            f"Hair Color: {hair_color}\n"
            f"Wardrobe: {wardrobe}\n"
            f"Life Skill: {life_skill}\n"
            f"Life Strength: {life_strength}\n"
            f"Hobby: {hobby}\n"
            f"Musical Interest: {musical_interest}\n"
            f"Bad Habit: {bad_habit}\n"
            f"Faith: {faith}\n"
            f"Pet: {pet}\n"
            f"Personality Type: {personality_type}\n"
            f"Phobia: {phobia}\n"
            f"Occupation: {occupation}\n"
            f"Income: {income}\n"
            f"Sexual Orientation: {sexual_orientation}\n"
            f"Marital Status: {marital_status}\n"
            f"Relation To Protagonist: {relation_to_protagonist}\n"
            f"First Appearance: {first_appearance}\n"
            f"Additional Details: {details}"
        )
        
        return (output_text,)

# --- moved from story_select.py ---------------------------------------------
import sys

GENRE_LIST = [
    "Absurdist/Surreal/Whimsical", "Action", "Adventure", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Historical (non fiction)", "Historical (fiction)", "Horror", "Magical Realism",
    "Mystery", "Paranoid", "Philosophical", "Political", "Romance", "Saga", "Satire",
    "Science Fiction", "Slice of Life", "Social", "Speculative", "Thriller", "Urban",
    "Western", "Other"
]

STRUCTURE_LIST = [
    "Milieu - a strange and outlandish setting",
    "Idea - a question is raised and answered",
    "Character - the study of ones character",
    "Event - world change through cataclysmic events",
    "Other"
]

FLOW_LIST = [
    "Linear / Chronological",
    "Nonlinear / Unsequential",
    "Mirror (Forward then reverse or vice versa)",
    "Other"
]

TIME_PERIOD_LIST = [
    "Stone Age", "Ancient Egypt", "Ancient China", "Bronze Age (c.3000 BC – c.1050 BC)",
    "Iron Age (c.1050 BC – c.500 AD)", "Archaic Greece (776 BC – 480 BC)",
    "Persian Empires (550 BC – 651 AD)", "Protohistory", "Ancient History",
    "Classical Antiquity (480 BC – 476 AD)", "Post-Classical History",
    "Middle Ages (Europe, 476 – 1453)", "Dark Ages (Europe, 476 – 800)",
    "Viking Age (Scandinavia, Europe, 793 – 1066)",
    "The Renaissance (Europe, c.1300 – c.1600)",
    "Age of Discovery (or Exploration) (Europe, c.1400 – 1770)",
    "Baroque (New World, 1600–1750)", "Golden Age of Piracy (1650 – 1730)",
    "Age of Enlightenment (Europe, 18th century)", "Romantic era (1770–1850)",
    "Napoleonic era (1799–1815)", "Industrial Revolution (18th and 19th centuries)",
    "Victorian era (United Kingdom, 1837 – 1901)", "Machine Age (1880–1945)",
    "Age of Oil (after 1901)", "Edwardian era (United Kingdom, 1901 – 1914)",
    "World War I (1914–1918)", "Roaring Twenties (1920–1929)",
    "Great Depression (1929–1939)", "Jet Age (1940s)", "World War II (1939–1945)",
    "Atomic Age (after 1945)", "Cold War (1945–1991)", "Korean War (1950–1953)",
    "Digital Revolution (1950s–present)", "Vietnam War (1955–1975)",
    "Space Age (after 1957)", "The Multimedia Age (1987–present)",
    "Bosnian War (1992–1995)", "The Social Age (1996–present)",
    "War in Afghanistan (2001–2014)", "War in Iraq (2003–2011)",
    "The Big Data age (2001–present)", "The Future", "Other/Unknown"
]

SETTING_LIST = [
    "Abandoned Factory", "Abandoned Mine", "Abandoned Office", "Abandoned Quarry", "Abandoned Road",
    "Abandoned Subway", "Abandoned Warehouse", "Abbey", "Academy", "Active Volcano",
    "Aerie", "Aero Club", "Aerodrome", "Agricultural Equipment Center",
    "Agricultural Experiments Facility", "Agricultural Service Center",
    "Air Cargo Terminal", "Air Passenger Terminal", "Air Purification Plant",
    "Air Show", "Airborne Aircraft", "Airborne Research Facility", "Aircraft Bunker",
    "Aircraft Carrier", "Aircraft Charter", "Aircraft Graveyard", "Aircraft Museum",
    "Aircraft on the Ground", "Aircraft Repair Facility", "Aircraft Service Center",
    "Aircraft Test & Simulations Facility", "Airline Offices", "Airpark",
    "Airport Control Tower", "Airport Hangar", "Airship", "Airstrip",
    "Alarm Monitoring Center", "Alter", "Amphibious Vehicle", "Amphitheatre",
    "Amusement Park", "An Abandoned Ship", "Anchorage", "Anchorage or Mooring",
    "Ancient Battleground", "Ancient Ruins", "Animal Hospital", "Animal Shelter",
    "Animal Trail", "Animal Trainer", "Annex", "Anomalous Mine",
    "Antique Aircraft Airfield", "Apartment Tower", "Aquarium", "Aquatic Preserve",
    "Aqueduct", "Arch Bridge", "Archaeology Dig Site", "Archipelago",
    "Arctic Fishing Cabin", "Arena", "Armory", "Arsenal", "Art Gallery",
    "Art Institute", "Art Museum", "Art School", "Arctic Expedition HQ",
    "Auction House", "Audio Recording Studio", "Auto Body Shop", "Auto Dealership",
    "Auto Parts Shop", "Automobile Graveyard", "Automobile Manufacturing Complex",
    "Automobile Museum", "Automobile Race Track", "Automobile Tunnel", "Aviary",
    "Aviation Museum", "Badlands", "Bail Bond House", "Ballet Studio", "Ballroom",
    "Banquet Facility", "Bar", "Barbershop", "Barge", "Barn", "Barracks",
    "Baseball Park", "Baseball Stadium", "Basement", "Basin", "Basketball Arena",
    "Bathhouse", "Battle Field", "Battleship", "Bay", "Bayou", "Beach House",
    "Beached Shipwreck", "Beam Bridge", "Beauty Salon", "Bed & Breakfast",
    "Beneath a Bridge", "Bermuda Triangle", "Bible Institute", "Billiard Hall",
    "Bluffs", "Boat Dealership", "Boat House", "Boat Ramp", "Boat Taking on Water",
    "Bog", "Bookshop", "Border Crossing", "Botanical Garden", "Bowling Alley",
    "Box Canyon", "Brewery", "Bridge", "Broadcast Tower", "Bull Fighting Ring",
    "Bungalow", "Bunker", "Burial Mound", "Bus Depot", "Bus Station", "Bus Stop",
    "Bus Terminal", "Busy Intersection", "Butcher Shop", "Butte", "Cabaret/Supper Club",
    "Cabin", "Cable Company", "Cable Television Company", "Cable-Stayed Bridge",
    "Cafeteria", "Caldera", "Campground", "Camping Area", "Canal", "Candy Factory",
    "Cantilever Bridge", "Canyon Mouth", "Cape", "Car Wash", "Cargo Aircraft",
    "Cargo Container", "Cargo Plane", "Cargo Terminal", "Carnival", "Casino",
    "Castle", "Cathedral", "Causeway", "Cave", "Caverns", "Cemetery", "Cenote",
    "Central Park", "Chalet", "Chamber of Commerce", "Chapel", "Chasm", "Checkpoint",
    "Chemical Dump", "Chemical Plant", "Chemical Storage Facility",
    "Chemical Tanker Ship", "Chicken Farm", "Children's Hospital", "Children's Museum",
    "Chinese Junk (Sailing Ship)", "Chiropractic Clinic", "Church", "Church Camp",
    "Church Tower", "Cinema", "Circus", "Citadel", "Citrus Grove", "City",
    "City Center", "City Hall", "Civic Center", "Clandestine Drug Lab", "Cliff",
    "Clinic", "Clock Tower", "Club House", "Coal Mine", "Coal Processing Plant",
    "Coal-Fired Power Plant", "Coastal Game Preserve", "Coastal Island",
    "Coastal Marsh", "Coastal Resort", "Coastal Shallows", "Coastline",
    "Cocktail Lounge", "Coffee House", "Collapsed Bridge", "Collapsed Mine",
    "Collapsed Tunnel", "Collection Agency", "College", "Colonial Style Residence",
    "Combination Office/Warehouse", "Commercial Construction Area",
    "Community Building", "Community College Complex", "Commuter Train",
    "Concert Hall", "Concrete, Sand, & Gravel Company", "Condominium Tower",
    "Conference", "Construction Crane", "Container Ship", "Convenience Store",
    "Convent", "Convention Center", "Coral Reef", "Correctional Institute Airport",
    "Correctional Institution", "Country Club", "Country Store", "Courthouse", "Cove",
    "Covered Bridge", "Cow Camp", "Crater", "Credit Union", "Crematorium",
    "Crystal Mine", "Culinary Institute", "Cultural Museum", "Culvert", "Cypress Swamp",
    "Dairy Farm", "Dam", "Dance Club", "Dance Hall", "Dance Studio",
    "Data Storage & Processing Center", "Deep Canyon", "Deep Canyon Bridge",
    "Deep Earth Exploration Facility", "Deep in the Earth", "Deep Sea Trench",
    "Deep Sea Tugboat (Ship)", "Deep-Sea Research Submarine", "Delta", "Dense Jungle",
    "Dental Center", "Department of Corrections Medical Center", "Department Store",
    "Desert", "Desert Basin", "Desert Flats", "Desert Hills", "Desert Isle",
    "Deserted Island", "Destroyer", "Detention Facility", "Diamond Field", "Dike",
    "Diner", "Dirigible", "Distillery", "District Office", "Ditch, or Small Canal",
    "Dive Boat", "Dog Racing Track", "Drag Strip", "Drainage Canal",
    "Drive-In Movie Theatre", "Drive-in Restaurant",
    "Drug & Alcohol Abuse Treatment Facility", "Drug Laboratory", "Dry Cleaner",
    "Dry Dock", "Dry Flood Channel", "Dry Gulch or Canyon", "Dry Riverbed", "Dungeon",
    "Election Headquarters", "Electric Company", "Electrical Storm",
    "Electronics Manufacturer", "Elementary School", "Elevated Train", "Embassy",
    "Emergency Response Center", "Emergency Shelter", "Engine House (Train)",
    "Engine Repair Shop", "Environmental Rally", "Esplanade", "Estate", "Estuary",
    "Excavation", "Exhibition Center", "Exotic Restaurant", "Experimental Facility",
    "Experimental Station", "Experimental Vehicle", "Exploration Submarine",
    "Extra-Dimensional Gate", "Factory", "Fair", "Fallen Log Foot Bridge",
    "Fallout Shelter", "Falls", "Farm", "Farm Equipment Dealership",
    "Fast Food Restaurant", "Ferris Wheel", "Ferry Boat", "Ferry Embarkation Point",
    "Ferryboat", "Festival", "Filtration Plant", "Fine Dining Restaurant",
    "Fire Academy", "Fire Department", "Fire Station", "Fire Watchtower",
    "Fireworks Display", "Fish Farm", "Fish Hatchery", "Fishing Boat", "Fishing Lodge",
    "Fishing Pier", "Fishing Trawler (Small Ship)", "Fitness Center",
    "Fixed Radar Site", "Fjord", "Flats", "Flea Market", "Flight School",
    "Floating Casino", "Floating Crane (Ship)", "Floating Dock",
    "Floating Drydock (Ship)", "Flooded Bridge", "Flooded Building, or Structure",
    "Flooded River", "Florist or Flower shop", "Foot Bridge", "Football Stadium",
    "Foothills", "Foreign Restaurant", "Forest", "Forest Fire", "Forested Hills",
    "Fort", "Fortified Bridge", "Fortified Underground Complex", "Fortress",
    "Fraternity House", "Freight Train", "Freighter (ship)", "Frontier Style Residence",
    "Funeral Home", "Funeral in Progress", "Gambling Den", "Game Management Area",
    "Game Preserve", "Gap", "Garage", "Garden", "Gas Company", "Gas Station",
    "Gas-Fired Power Plant", "Gate", "General Cargo Ship", "Geological Park",
    "Geothermal Electric Plant", "Geothermal Park", "Geyser Park", "Ghost Town",
    "Glacier", "Glass-Bottomed Boat", "Gold Mine", "Gorge", "Government Academy",
    "Government Office Building", "Government Office Complex", "Government Offices",
    "Grain Elevator", "Grain Mill", "Grain Storage Bin", "Grassy Heights",
    "Gravel Road", "Greenhouse", "Grocery Store", "Grotto", "Grove", "Guard House",
    "Guard Station", "Gulch", "Gun Shop", "Gymnasium", "Gymnastics Center",
    "Halfway House", "Harbor", "Harbormasters Office", "Haunted House", "Haven",
    "Health Club", "Heaven", "Helicopter", "Helicopter Charter",
    "Helicopter Flight School", "Heliport", "Hell", "High Speed Patrol Boat",
    "Hiking Trails", "Hilltop", "Hi-Rise Construction Site", "Historic District",
    "Historic Monument", "History Museum", "Hole, or Open Pit",
    "Holiday or Major Public Gathering", "Hollow", "Homestead", "Horn", "Horse Park",
    "Horse Racing Track", "Hospital", "Hot Air Balloon", "Hot Springs", "Hotel/Casino",
    "Hunter/Killer Submarine", "Hunting Lodge", "Ice Pack", "Ice Plain", "Iceberg",
    "Icebreaker Ship", "Illegal Fighting Pits", "Import/Export Warehouse",
    "In the Eye of a Hurricane", "Inactive Volcano", "Incline Mine",
    "Incomplete Bridge", "Indian Burial Grounds", "Indian Reservation", "Indoor Arena",
    "Indoor Gun Range", "Industrial Equipment Supply", "Industrial Parts Plant",
    "Industrial Plant", "Inlet", "Inn", "Institute", "Insurance Office",
    "Intelligence Agency", "Interchange", "International Airport",
    "Interstate or Highways", "Interstellar Exploration Facility",
    "Intervention Center", "Island Keys", "Jail", "Jet Ski Terminal", "Jetty",
    "Jewel Mine", "Jewelry Shop", "Junction", "Jungle", "Jungle Isle", "Junkyard",
    "Karate Dojo", "Kennel", "Kennel Club", "Kindergarten &/or Daycare", "Knob",
    "Labor Union", "Laboratory", "Lagoon", "Lake", "Lakefront Cabin", "Landfill",
    "Landing Craft (Ship)", "Landing Strip", "Large Apartment Complex", "Large Canyon",
    "Large City Sewers", "Large Mesa", "Large Office Building", "Large Waterfall",
    "Laundromat", "Lava Field", "Law Library", "Law Offices", "Levee", "Library",
    "Light Buoy", "Light House", "Lighted Data Tower", "Linguistics Institute",
    "Liquor Store", "Listening Post", "Loading Dock", "Loch", "Lodge", "Log Cabin",
    "Long Range Patrol Ship", "Lookout Tower", "Lumber Mill", "Machine Shop",
    "Major Concert", "Man-made Wonder", "Mansion", "Manufacturing Plant", "Marina",
    "Marine & Boat Storage Facility", "Marine Repair Facility", "Marine Sanctuary",
    "Marine Service & Fueling Station", "Maritime Museum", "Marketplace", "Marsh",
    "Martial Arts Dojo", "Martial Arts Facility", "Martial Arts Studio", "Mausoleum",
    "Mausoleum Crypt", "Maze", "Meadow", "Media Ceremony/ Event", "Medical Center",
    "Medical Laboratory", "Medical Library", "Medical School", "Medium Boat",
    "Medium Office Building", "Meeting House", "Megalithic Ruin", "Memorial Library",
    "Memorial Park", "Mental Health Center", "Merchant Ship", "Metal Works Mill",
    "Microwave Relay Tower", "Microwave Transmitter Tower", "Military Academy",
    "Military Airbase", "Military Bombing Range", "Military Cruiser",
    "Military Facility", "Military Installation", "Military Institute",
    "Military-Industrial Complex", "Mill", "Mine", "Missile Base",
    "Mission (Church or Social)",
    "Mixed Jungle and Rice Paddies on Hillside Terraces", "Mobile Home",
    "Mobile Home park", "Mobile Radar Site", "Modern Bank", "Modern Hotel", "Monastery",
    "Monument", "Moon", "Morgue", "Mosque", "Motel", "Motocross or Dirt Bike Raceway",
    "Motor Speedway", "Motorcycle Dealership", "Motorcycle Raceway", "Mound",
    "Mountain Climbing Expedition", "Mountain Meadow", "Mountain Pass", "Mountain Peak",
    "Mountain Range", "Mountain Spring", "Mountains", "Mountainside Cliff",
    "Mountainside Terraces", "Mountaintop", "Movie Filming Location", "Movie Studio",
    "Movie Theatre", "Moving Bridge", "Municipal Airport", "Munitions Storage Facility",
    "Music Hall", "Music Hall of Fame", "Museum", "Museum of Natural Science",
    "Narrow Canyon", "National Historic Landmark", "National Park",
    "National Park Complex", "Native American Reservation", "Native Holy Grounds",
    "Natural Bridge", "Natural Overlook", "Natural Spring", "Natural Wonder",
    "Naval Station", "Naval Supply Ship", "Neck", "Newspaper", "Nightclub",
    "Nomad Camp", "Nuclear Attack Submarine", "Nuclear Plant",
    "Nuclear Shelter Complex", "Nuclear Testing Ground", "Nunnery", "Nursing Home",
    "Oasis", "Observation Tower", "Observatory", "Ocean Front Bar/Tavern",
    "Ocean Liner", "Ocean Storm", "Oceanfront Condominium", "Office Complex",
    "Office Tower", "Oil & Gas Platform (Ocean)", "Oil & Gas Rig", "Oil Terminal",
    "Oilfield", "Old Bank", "Old Hotel", "Old Sailing Vessel", "Old Theatre",
    "Old Town", "Old Town Historical District", "Old U-Boat (Submarine)", "Open Pit",
    "Open Pit Mine", "Opera Hall", "Orchard", "Ossuary", "Outcropping",
    "Outdoor Concert", "Outer Space", "Outpost",
    "Overnight Automobile/Passenger Ferry Ship", "Package Terminal", "Packing Plant",
    "Pagoda", "Palace", "Parachute School", "Paranormal Institute",
    "Park & Recreation Facility", "Parking Garage", "Parking Lot", "Parliament",
    "Partially Buried Pyramid", "Passenger Cruise Ship", "Passenger Train",
    "Patrol Vessel", "Paved Airstrip", "Pavilion", "Pawnbroker",
    "Performing Arts Awards Ceremony", "Performing Arts Theatre", "Pet Shop",
    "Petroleum Manufacturing Facility", "Petroleum Storage Facility", "Photography Lab",
    "Picnic Area", "Pier", "Pipeline Terminal", "Pizza Palace", "Placer Mine",
    "Plains or Grassland", "Plant Nursery", "Plastics Factory", "Plateau", "Playground",
    "Plaza", "Point", "Police Station", "Police Sub-Station", "Political Party HQ",
    "Political Rally", "Polluted Waterway", "Polo Club", "Pond", "Pontoon Bridge",
    "Pool", "Pool Hall", "Post Office", "Power Collection Array", "Power Substation",
    "Prep School", "Preparatory School", "Primitive Village", "Print Shop", "Prison",
    "Prison Camp", "Prison Medical Center", "Private Beach", "Private Golf Course",
    "Private Home", "Private Island", "Private Library", "Private Park",
    "Private School", "Processing Facility", "Protest March",
    "Psychic Research Facility", "Pub", "Public Beach", "Public Ceremony",
    "Public Gathering", "Public Golf Course", "Public Library", "Public Park",
    "Publishing House", "Putt-Putt Golf Course", "Race Track", "Racetrack",
    "Radio Station", "Radio Telescope", "Radioactive Mine",
    "Radioactive Waste Storage Facility", "Raft", "Rail Yard", "Railcar Wash",
    "Railway", "Railway Bridge", "Railway Platform", "Railway Station",
    "Railway Tunnel", "Ranch", "Ranger Station", "Rapids", "Recovery Ward",
    "Recreation Area", "Recreational Vehicle", "Recreational Vehicle Park",
    "Red-light District", "Reef", "Refrigerated Ship",
    "Refrigerated Storage Facility", "Regional Medical Center", "Rehabilitation Center",
    "Religious Rally", "Religious Retreat", "Religious Sanctuary", "Remote Island",
    "Remote Listening Post", "Remote Research Facility", "Remote Research Station",
    "Rental Agency", "Research Facility", "Research Laboratory", "Research Vessel",
    "Reservoir", "Residential Construction Area", "Resort",
    "Resort, Golf Course, & Country Club", "Restaurant", "Retail Store",
    "Retirement Community", "Rice Paddy", "Ridge", "Rifle & Pistol Range",
    "Rift Valley", "River", "River Canyon", "River Ford", "River Island", "River Lock",
    "River Tunnel", "Riverbank", "Riverbend", "Riverboat (Paddlewheel)", "Road",
    "Road Fork", "Road Paving Company", "Road Tunnel", "Roadside Store", "Rock Garden",
    "Rock Quarry", "Rock Tower", "Rocky Desert", "Rocky Ridges", "Rooftop", "Rookery",
    "Rope Bridge", "Roundhouse (Train)", "Rugged Coastline", "Ruins", "Safari Preserve",
    "Safe House", "Sailboat", "Salt Flats", "Salt Mine", "Sand & Gravel Pit",
    "Sandbar", "Sanitarium", "Sargasso Sea", "Satellite",
    "Satellite Communications Center", "Science & Industry Museum", "Science Institute",
    "Science Laboratory", "Science Museum", "Scientific Library", "Scrap Metal Yard",
    "Scrap Yard", "Sculpture Garden", "Sea Banks", "Sea Canyon", "Sea Cargo Terminal",
    "Sea Going Hydrofoil (Ship)", "Sea Passenger Terminal", "Sea Trench", "Seadrome",
    "Seaplane Base", "Secondary School", "Secret Military Facility", "Secret Stronghold",
    "Secret Underground Stronghold", "Security Center", "Sewer Company",
    "Sewer Entrance", "Sewers", "Shaft Mine", "Shanty Town", "Shantytown",
    "Ship Taking on Water", "Shipping Warehouse", "Shipwreck", "Shipyard", "Shoals",
    "Shoals & Banks", "Shopping Center", "Shopping Mall", "Shrine", "Silver Mine",
    "Sink", "Sinkhole", "Sinking Ship", "Skateboard Rink", "Skating Rink", "Ski Area",
    "Ski Lift", "Ski Resort", "Slaughterhouse", "Small Airport",
    "Small Apartment Complex", "Small Canyon", "Small Day Passenger Ship", "Small Mesa",
    "Small Office Building", "Small Open Boat", "Small Town", "Small Waterfall",
    "Smooth Pyramid", "Snowfield", "Snowy Crevasse", "Solar Observatory",
    "Solar Power Plant", "Solar System Exploration Facility", "Sorority House", "Spa",
    "Space Landing Facility", "Space Launch Facility", "Space Station", "Spacecraft",
    "Spacecraft Repair Facility", "Spanish Mission", "Speedboat", "Sports Arena",
    "Sports Hall of Fame", "Stables", "Stadium", "State Park", "Station", "Steamship",
    "Steel Manufacturing Plant", "Steel Mill", "Stepped Pyramid", "Stockyard", "Store",
    "Strait or Sound", "Street", "Strip Club", "Strip Mall", "Strip Mine",
    "Structural Rubble", "Studio Back Lot", "Sub-glacial Cave", "Subterranean River",
    "Subway", "Summer Camp", "Survivalist Enclave", "Suspension Bridge", "Swamp",
    "Swimming Pool", "Synagogue", "Tanker (Ship)", "Tanning Salon", "Tavern",
    "Taxi Company", "Technology Gallery", "Telecommunication Center",
    "Teleconferencing Center", "Telephone Company", "Television Recording Studio",
    "Television Station", "Temple", "Tents", "Terrarium", "Test Range",
    "Textiles Factory", "Textiles Mill", "The Docks", "Theme Park", "Tire Dump",
    "Toll Booth", "Toll Road", "Tomb", "Tool Shop", "Tour Bus", "Town Bridge",
    "Town Square", "Townhouse", "Toxic Waste Storage Facility", "Trading Post",
    "Traffic Control Tower", "Trail Crossing", "Trailer", "Trailer park", "Trailhead",
    "Train Depot", "Train Museum", "Train Station", "Training Facility",
    "Trash Company", "Trash Dump", "Travel Agency", "Treatment Center", "Tree Nursery",
    "Trolley", "Truck Terminal", "Tug Boat", "Tundra", "Tunnel", "Tunnel Mine",
    "Ultralight Aircraft School", "Underground Bunker Complex", "Underground Garage",
    "Underground Mall", "Underground Storage Facility", "Underground Stronghold",
    "Undersea Tunnel", "Underwater - Deep Sea", "Underwater Caves & Caverns",
    "Underwater -Coastal", "Underwater Facility", "Underwater Kelp Farm",
    "Underwater Pen or Contained Area", "Underwater Preserve",
    "Underwater Research Facility", "Union Hall", "University",
    "University Experimental Farm", "Unpaved Airstrip", "Unusual Rock Formation",
    "Urban Fire", "Urban Street", "Valley", "Vast Antennae Array", "Vault",
    "Vehicle Tire Store", "Victorian Residence", "Villa", "Village", "Vineyards",
    "Volunteer Fire Department", "War Museum", "Warehouse", "Warehouse District",
    "Warm Springs", "Washed-Out Bridge", "Washed-Out Road",
    "Waste Water Treatment Plant", "Wastewater Treatment Plant", "Watchtower",
    "Water Buoy", "Water Garden", "Water Hole", "Water Landing", "Water Park",
    "Water Passage", "Water Pumping Station", "Water Purification Plant", "Water Tower",
    "Water Trail", "Waterfront Commercial", "Waterfront Industrial",
    "Waterfront Restaurant", "Watermill", "Watershed", "Waterworks", "Wax Museum",
    "Weapons Laboratory", "Wedding Hall", "Wedding in Progress", "Welcome Center",
    "Welding Equipment Store", "Well", "Well House", "Whaling Boat", "Whitewater Rapids",
    "Wide Canyon", "Wild Animal Park", "Wilderness Park", "Wildlife Refuge",
    "Wildlife Rehabilitation Center", "Wildlife Sanctuary", "Windmill", "Winery",
    "Woodshop", "Workshop", "Worlds Fair", "Wreck", "Yacht", "Yacht & Country Club",
    "Yacht Center", "Yacht Harbor", "Yacht Show", "Youth Camp", "Youth Center", "Zoo",
    "Other/Unknown"
]

ART_STYLE_LIST = [
    "1980s dark fantasy", "3d-model", "abstract expressionism", "abstract", "advertising", "alien", "analog film",
    "anime", "architectural", "art deco", "art nouveau", "automotive",
    "biomechanical cyberpunk", "biomechanical", "cinematic", "collage", "comic book",
    "constructivist", "corporate", "craft clay", "cubist", "cybernetic robot",
    "cybernetic", "cyberpunk cityscape", "digital art", "disco", "dreamscape",
    "dystopian", "enhance", "expressionist", "fairy tale", "fantasy art",
    "fashion editorial", "film noir", "flat papercut", "food photography",
    "futuristic", "glamour", "gothic", "gourmet food photography", "graffiti",
    "grunge", "hdr", "horror", "hyperrealism", "impressionist",
    "iphone photographic", "isometric", "kawaii", "kirigami", "line art",
    "long exposure", "lovecraftian", "lowpoly", "luxury", "macabre", "manga",
    "metropolis", "minimalist", "monochrome", "nautical", "neon noir", "neonpunk",
    "origami", "paper mache", "paper quilling", "papercut collage",
    "papercut shadow box", "photographic", "pixel art", "pointillism", "pop art",
    "psychedelic", "real estate", "renaissance", "retail", "retro cyberpunk",
    "retro futurism", "sci-fi", "silhouette", "space", "stacked papercut",
    "stained glass", "steampunk", "surrealist", "techwear fashion", "texture",
    "thick layered papercut", "tilt-shift", "tribal", "typography", "vaporwave",
    "watercolor", "zentangle", "Other"
]

class TriXopeStorySelect:
    """
    A custom node for ComfyUI to select story elements and generate a prompt.
    """
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "Genre": (GENRE_LIST, {"default": GENRE_LIST[0]}),
                "Structure": (STRUCTURE_LIST, {"default": STRUCTURE_LIST[0]}),
                "Flow": (FLOW_LIST, {"default": FLOW_LIST[0]}),
                "Time Period": (TIME_PERIOD_LIST, {"default": TIME_PERIOD_LIST[0]}),
                "Setting": (SETTING_LIST, {"default": SETTING_LIST[0]}),
                "Art Style": (ART_STYLE_LIST, {"default": ART_STYLE_LIST[0]}),
                "Premise": ("STRING", {"multiline": True, "default": ""}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("story_prompt",)
    FUNCTION = "generate_story"
    CATEGORY = "triXope/writing"

    def generate_story(self, **kwargs):
        # We use **kwargs to capture keys with spaces like "Time Period" and "Art Style"
        genre = kwargs.get("Genre")
        structure = kwargs.get("Structure")
        flow = kwargs.get("Flow")
        time_period = kwargs.get("Time Period")
        setting = kwargs.get("Setting")
        art_style = kwargs.get("Art Style")
        premise = kwargs.get("Premise")

        output_text = (
            f"Genre: {genre}\n"
            f"Structure: {structure}\n"
            f"Flow: {flow}\n"
            f"Time Period: {time_period}\n"
            f"Setting: {setting}\n"
            f"Art Style: {art_style}\n"
            f"Premise: {premise}"
        )
        
        return (output_text,)

# --- moved from prompt_split.py ---------------------------------------------
class TriXopePromptSplitSelect:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": "first part | second part | third part"}),
                "index": ("INT", {"default": 0, "min": 0, "max": 1024, "step": 1}),
            }
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("text", "prompt_count")
    FUNCTION = "select_prompt"
    CATEGORY = "triXope/writing"

    def select_prompt(self, text: str, index: int):
        parts = [p.strip() for p in text.split('|')]
        parts = [p for p in parts if p]
        if not parts:
            return ("", 0)
        safe_index = index % len(parts)
        selected_part = parts[safe_index]
        return (selected_part, len(parts))

print("### Loading: triXope Prompt Split & Select ###")

# --- moved from batch_ollama_writer.py --------------------------------------
import os
import json
import requests
import time

class TriXopeBatchOllamaWriter:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompts_text": ("STRING", {"multiline": True, "default": ""}),
                "delimiter": ("STRING", {"default": "|", "multiline": False}),
                "system_instruction": ("STRING", {"multiline": True, "default": ""}),
                "ollama_url": ("STRING", {"default": "http://127.0.0.1:11434"}),
                "ollama_model": ("STRING", {"default": "gemma4:26b"}),
                "output_dir": ("STRING", {"default": "./ComfyUI/output/FilmAuteur"}),
                "filename": ("STRING", {"default": "final_shot_list.txt"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("saved_file_path", "file_contents", "processed_count")
    FUNCTION = "process_batch"
    CATEGORY = "triXope/writing"

    def process_batch(self, prompts_text, delimiter, system_instruction, ollama_url, ollama_model, output_dir, filename, seed):
        # Prepare output path
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        if not filename.endswith(".txt"):
            filename += ".txt"
        file_path = os.path.join(output_dir, filename)

        # Split input text into individual shot prompts
        raw_prompts = [p.strip() for p in prompts_text.split(delimiter) if p.strip()]
        total_prompts = len(raw_prompts)
        
        print(f"\n🚀 [TriXope Batch] Starting batch processing for {total_prompts} shots...")

        # Overwrite/Initialize the output file
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("")

        # Loop internally inside Python (Zero ComfyUI / Browser memory footprint during run)
        with open(file_path, "a", encoding="utf-8") as f:
            for idx, raw_prompt in enumerate(raw_prompts, start=1):
                start_time = time.time()
                
                # Build combined prompt for Ollama
                full_user_prompt = f"{system_instruction}\n\nUSER PROMPT:\n{raw_prompt}" if system_instruction.strip() else raw_prompt
                
                payload = {
                    "model": ollama_model,
                    "messages": [{"role": "user", "content": full_user_prompt}],
                    "stream": False,
                    "keep_alive": -1,
                }
                if seed > 0:
                    payload["options"] = {"seed": seed + idx}

                try:
                    res = requests.post(f"{ollama_url}/api/chat", json=payload, timeout=300)
                    if res.status_code == 200:
                        enhanced_text = res.json().get("message", {}).get("content", "").strip()
                    else:
                        enhanced_text = f"[ERROR Shot {idx}]: HTTP {res.status_code}"
                except Exception as e:
                    enhanced_text = f"[ERROR Shot {idx}]: {str(e)}"

                # Clean leading/trailing markdown if present
                if enhanced_text.startswith("```"):
                    enhanced_text = enhanced_text.strip("`").strip()

                # Write directly to disk and flush buffer immediately
                f.write(enhanced_text + "\n|\n")
                f.flush()

                elapsed = time.time() - start_time
                print(f"  └─ ✅ Shot [{idx}/{total_prompts}] finished in {elapsed:.2f}s")

        print(f"🎉 [TriXope Batch] Completed all {total_prompts} shots! File saved to: {file_path}\n")

        # Read the complete file contents once at the very end to pass downstream safely
        with open(file_path, "r", encoding="utf-8") as f:
            file_contents = f.read()

        return (file_path, file_contents, total_prompts)

__all__ = [
    "ScreenplayFormatterNode",
    "ShotLengthSelectorNode",
    "ShotLengthBufferNode",
    "TriXopeCharacterCraft",
    "TriXopeStorySelect",
    "TriXopePromptSplitSelect",
    "TriXopeBatchOllamaWriter",
]
