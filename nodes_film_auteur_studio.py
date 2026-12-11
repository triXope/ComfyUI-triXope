"""triXope ComfyUI nodes — Film Auteur Studio.

One node renders a film shot by shot: the H3 sampler produces each shot's
latent, the upscale stage resizes/tile-diffuses it, the shot is decoded and
written as its own clip, and the studio opened from the node's Launch Studio
button shows the shots.

The node is video-only. Characters, props and locations are generated
internally from the H3 Screenwriter's list outputs. When image_model and
image_vae are both connected, every internal still (character/prop reference,
transient location still and storyboard keyframe) is rendered by the MiniMax H3
Image model with the image graph's settings: 21:9 Resolution Fix at 48 MP, a
6-step simple schedule, SamplerLCM noise at 1.10 -> 0.90 with no clip, a fresh
random seed per still, then Resize And Pad to 7392x3168 on white and a 1x
(DLAA) DLSS5 pass. Without
both, character/prop references use image_model (falling back to model), are
upscaled to 4928x2112, then through DLSS5 1.5x to 7392x3168 and the face
detailer; Color FX runs only when it is enabled.
Locations are generated as transient stills using only the character/prop
references cited by their description, then as ten-second videos using that still
as the first and last frame with no reference injection; only the location
reference video, filtered to every third frame, is written to disk.
Storyboard keyframes are rendered by the same still path, then cut into panels
polished upscale -> DLSS5 -> face detail with no Color FX. The References and
Storyboards buttons force a fresh set, while a normal queue generates missing
sets required by the selected mode and otherwise reuses the saved assets. Each character image carries an audio reference choice, either a
local input audio file or an H3-generated, hash-locked voice. The final shot
pass attaches those references, the filtered location clips, the shot's
keyframe and character voices (or the overriding drive audio), then applies the
upscale, face and DLSS5 stages (Color FX only when enabled) before writing the
segment.
"""

from __future__ import annotations

import contextvars
import functools
import hashlib
import inspect
import io as _io_streams
import json
import math
import mimetypes
import os
import re
import secrets
import threading
import time
import urllib.request
import uuid
from urllib.parse import quote, unquote

from comfy_api.latest import io

def _video_override_input():
    """The location-video override socket, only on builds with VIDEO inputs.

    Falling back to IMAGE would let an image batch connect to a socket that is
    decoded as a video, so a build without a VIDEO input type gets no socket at
    all and a clear message instead of a wire that cannot work.
    """
    video_input = getattr(getattr(io, "Video", None), "Input", None)
    if video_input is None:
        print(
            "[FilmAuteurStudio] this ComfyUI build has no VIDEO input type, so "
            "ref_video_batch_override is not offered; an IMAGE batch is never "
            "accepted in its place. Update ComfyUI to connect location videos."
        )
        return []
    return [video_input(
        "ref_video_batch_override", optional=True,
        tooltip=(
            "Location reference videos used instead of generating them, one "
            "per location in list order."
        ),
    )]

from .core import dlss_size_label, latent_step_range_for_frames
from .film_auteur_studio_plan import (
    FPS_VALUES,
    adjustment_at,
    beats_for_shot,
    decode_project,
    merge_project,
    normalize_color_fx,
    normalize_shot_effects,
    plan_shots,
    project_summary,
    shot_opacity,
    shot_volume,
    split_scene_heading,
    split_sections,
    split_shot_camera,
    trim_beats_to_duration,
)

#: Last project published per node id. The editor keeps its own copy in
#: ``project_json``; this is the project the per-shot renderer reads and updates.
_PROJECTS: dict[str, dict] = {}

#: The live project of the job that holds ``_JOB_LOCK``. It still has the shot
#: status the job just wrote when a publish is skipped or fails.
_ACTIVE_PROJECTS: dict[str, dict] = {}

#: Whether the job that holds ``_JOB_LOCK`` actually reached its render pass.
#: A run with no connected model returns before this flag is set, so it stays
#: silent instead of announcing a render that never happened.
_ACTIVE_RENDERS: dict[str, bool] = {}

#: Absolute project folders the editor is allowed to read previews from. The
#: browser registers the selected folder on load and whenever it changes.
_PROJECT_ROOTS: set[str] = set()

#: Media directories created inside a selected project folder. Generated files
#: are grouped by media kind instead of being mixed with ComfyUI's output tree.
_PROJECT_SUBDIRS = {
    "character_list": "images/characters",
    "prop_list": "images/props",
    "storyboards": "images/storyboards",
    "location_list": "videos/locations",
    "segments": "videos/shots",
    "character_audio": "audio/voices",
    "latents": "latents",
    "exports": "exports",
}

ASPECT_RATIOS = [
    "1:1 (Square)",
    "2:3 (Portrait Photo)",
    "3:2 (Photo)",
    "3:4 (Portrait Standard)",
    "4:3 (Standard)",
    "9:16 (Portrait Widescreen)",
    "16:9 (Widescreen)",
    "21:9 (Ultrawide)",
]
MODES = ["auto", "text", "reference", "keyframes", "all"]
REF_IMAGE_SIZES = ["match", "max", "mixed"]
REF_ALPHAS = ["off", "white", "black", "gray", "transparent"]
FACE_DETECT_STRIDE_LABELS = ["auto (fit long clips)", "every frame (accurate)",
                             "every 2nd frame (fast)", "every 3rd frame (faster)"]
NR_PRESETS = ("Default",)
NR_STYLES = ("Default",)
DLSS_MODEL_PRESETS = ("M",)
MOTION_MODES = ("auto",)

#: Reference inputs the editor draws as cards, in panel order. The backend
#: publishes one entry per slot on every queue so the panel is stable.
#: Fixed location-reference shape: a transient generated still, then 10 seconds
#: of H3 video using that still as its first and last frame; only the video
#: filtered to every third frame is stored as the shot reference. Both passes run at the
#: render's own aspect_ratio and megapixels, so a location reference matches the
#: shots it feeds.
LOCATION_REFERENCE_SECONDS = 10
LOCATION_REFERENCE_SELECT_EVERY_NTH = 3
LOCATION_REFERENCE_SKIP_FIRST_IMAGES = 0
LOCATION_PIPELINE = "transient-still-filtered-video"
REFERENCE_IMAGE_ASPECT = "21:9 (Ultrawide)"
VOICE_REFERENCE_ASPECT = "1:1 (Square)"
REFERENCE_IMAGE_MEGAPIXELS = 1.4
# 1792x768 generation -> 4928x2112 upscale -> 1.5x DLSS5 = 7392x3168.
REFERENCE_UPSCALE_MEGAPIXELS = 10.41
# The fixed polish chain always runs DLSS5 at 1.5x of the upscaled still. The size
# labels belong to the DLSS runtime, so this is the factor and the label is looked up
# from it where the pass is built.
REFERENCE_DLSS_SCALE = 1.5
REFERENCE_TOKEN_SHORT_EDGE = 1024
REFERENCE_TOKEN_MAX_REFS = 4
# A cited reference is VAE-encoded at a 2048px short edge (REF_IMAGE_SHORT_EDGE
# in comfy_extras.nodes_minimax_h3), so a shared reference canvas only has to
# reach that. Only a set past the token cap is built at the cheaper guard size,
# because H3 downscales that set to the guard before it is encoded.
REFERENCE_CANVAS_SHORT_EDGE = 2048

#: Job alerts use one ntfy topic. The topic name is the only address, so it
#: acts as the secret: a long random value is safer than a guessable word.
NTFY_SERVER = "https://ntfy.sh"
NTFY_TIMEOUT_SECONDS = 2.0
NTFY_TOPIC_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# MiniMax H3 Image still path. It runs only when image_model AND image_vae are
# both connected; otherwise stills keep using the H3 video image pass above.
# These are the attached image graph's settings, fixed so a connected image
# model cannot inherit the shot sampler: Resolution Fix at 48 MP, a 6-step
# simple schedule, the SamplerLCM noise schedule and a fresh random seed per
# rendered still, then Resize And Pad to the same aspect at the polish chain's
# pixel budget on white and one 1x (DLAA / native) DLSS5 pass.
# ``H3_IMAGE_ASPECT`` is only the default: storyboards and locations render at
# the render's own aspect ratio.
H3_IMAGE_ASPECT = "21:9 (Ultrawide)"
H3_IMAGE_MEGAPIXELS = 48.0
H3_IMAGE_STEPS = 6
H3_IMAGE_SCHEDULER = "simple"
H3_IMAGE_DENOISE = 1.0
H3_IMAGE_SEED = 77
H3_IMAGE_SAMPLER = "LCM"
#: The sampler of one instruction edit. The shipped H3 image-edit template
#: samples with euler on the same 6-step simple schedule, and an edit must
#: follow its caption instead of averaging the card, so it asks for that one.
H3_IMAGE_EDIT_SAMPLER = "euler"
H3_IMAGE_S_NOISE = 1.10
H3_IMAGE_S_NOISE_END = 0.90
H3_IMAGE_NOISE_CLIP_STD = 0.00
H3_IMAGE_FINAL_WIDTH = 7392
H3_IMAGE_FINAL_HEIGHT = 3168
#: The pad target keeps the 7392x3168 pixel budget at whatever aspect the pass
#: renders, so a 16:9 keyframe is padded to 16:9 rather than to 21:9.
H3_IMAGE_FINAL_MEGAPIXELS = (
    H3_IMAGE_FINAL_WIDTH * H3_IMAGE_FINAL_HEIGHT / (1024.0 * 1024.0)
)
H3_IMAGE_PADDING_COLOR = "white"
H3_IMAGE_INTERPOLATION = "area"
H3_IMAGE_UPSCALING_MODE = "1x (DLAA / native)"
try:  # the DLSS 5 size presets live with the optional DLSS package
    from .dlss5.settings import UPSCALING_LABELS as DLSS_UPSCALING_LABELS
    DLSS5_AVAILABLE = True
except ImportError:  # DLSS 5 is optional; the node schema still needs a valid size list
    DLSS_UPSCALING_LABELS = (H3_IMAGE_UPSCALING_MODE,)
    #: Without the package the still path keeps its Resize And Pad frame and
    #: skips the image graph's closing 1x (DLAA) pass.
    DLSS5_AVAILABLE = False
#: Seed step per individual regeneration of a still in the fallback image pass.
_STILL_REGENERATE_STEP = 1000003
#: DLSS5 group from the image graph; the runtime dir stays automatic.
H3_IMAGE_DLSS_SETTINGS = {
    "nr_preset": "Default",
    "nr_style": "Default",
    "nr_intensity": 2.0,
    "local_tone_strength": 2.0,
    "local_structure_strength": 2.0,
    "skin_structure_strength": 2.0,
    "automatic_mask": True,
    "dlss_model_preset": "M",
    "motion": "auto",
    "scene_change_threshold": 0.24,
    "warmup_frames": 0,
    "runtime_dir": "",
    "verify_neural_rendering": True,
}
#: The shape of a still's reuse key. Version 1 keyed every still on every polish
#: control; version 2 keys it on the prompt and the fixed pipeline alone. A still
#: saved under an older version is matched through that version's own signature,
#: so updating the plugin reuses the pictures already in the folder instead of
#: rendering them all again.
H3_IMAGE_KEY_VERSION = 2
H3_IMAGE_STILL_SIGNATURE = "h3-image-still|key=%d" % H3_IMAGE_KEY_VERSION
H3_IMAGE_PIPELINE_SIGNATURE = "|".join((
    "h3-image-v2", H3_IMAGE_ASPECT, str(H3_IMAGE_MEGAPIXELS),
    str(H3_IMAGE_STEPS), H3_IMAGE_SCHEDULER, H3_IMAGE_SAMPLER,
    str(H3_IMAGE_S_NOISE), str(H3_IMAGE_S_NOISE_END),
    str(H3_IMAGE_NOISE_CLIP_STD), str(H3_IMAGE_FINAL_WIDTH),
    str(H3_IMAGE_FINAL_HEIGHT), H3_IMAGE_PADDING_COLOR,
    H3_IMAGE_INTERPOLATION, H3_IMAGE_UPSCALING_MODE,
))

#: A character reference is one still divided into four panels side by side
#: (front, side, back, face close-up) with three vertical separators between
#: them. The prompt asks for that layout; this is the count the sheet is
#: measured against, because the image model does not always stop at four.
CHARACTER_SHEET_PANELS = 4
#: Renders one character still again, with a fresh seed, when the sheet comes
#: back with the wrong panel count, so a malformed turnaround is not cached.
CHARACTER_SHEET_ATTEMPTS = 3

#: A storyboard is generated as one full-resolution 10752x4608 frame, so the
#: generation pass asks for the whole sheet's pixel budget instead of a cell's.
STORYBOARD_IMAGE_MEGAPIXELS = 10752 * 4608 / 1000000.0
#: The generated frame is reduced to exactly 7392x3168, then polished there:
#: DLSS5 runs at 1x (DLAA) and the face detailer takes that frame as it is, so
#: the storyboard chain has no upscale stage at all.
STORYBOARD_DLSS_SCALE = 1.0
STORYBOARD_FINAL_MEGAPIXELS = 7392 * 3168 / 1000000.0

#: A character can use a local input audio file or ask H3 to generate and lock a
#: short voice reference. The generated file is reused while the character prompt
#: and voice seed stay the same.
CHARACTER_AUDIO_AI = "ai"
VOICE_ASSET_FIELDS = ("voice_file", "voice_url", "voice_hash", "voice_asset")
#: The pass itself runs at a trained H3 length. H3 samples AV clips on a 17k+5
#: frame grid trained around 124-362 frames (about 5-15 s); a 2-second request is
#: 56 frames, far below that range, and comes back without usable audio. Six
#: seconds (144 frames, snapped to 141) leaves room for the whole sample line and
#: its lead-in, and the spoken span is trimmed out of the clip for the reference.
VOICE_PASS_SECONDS = 6.0
#: Longest reference kept after generation. H3 does not speak at a fixed pace, so
#: any cap below the pass itself can cut the sentence mid-word; the pass length is
#: the only honest limit, and `_normalize_voice` reports when speech runs into it.
VOICE_REFERENCE_SECONDS = VOICE_PASS_SECONDS
#: A take still speaking when its pass ends is re-rendered once at this length.
#: H3's trained range tops out at 362 frames (about 15 s), so 12 s (288 frames)
#: stays inside it while giving the slowest delivery twice the room.
VOICE_EXTENDED_PASS_SECONDS = 12.0
#: Peak a clip must reach before it counts as speech. -40 dBFS sits above the
#: noise floor of a failed pass, so faint hiss is reported as a failure instead
#: of being normalized into a loud reference.
VOICE_AUDIBILITY_FLOOR = 0.01
#: Panels and bins show a thumbnail whose shortest side is this many pixels
#: instead of the full-resolution still, which is what made navigating a large
#: project slow. The longer side follows the source's aspect ratio.
THUMBNAIL_SIZE = 64
#: A locked voice is a reference, not a mix: it is scaled to this peak so the
#: player is audible at its default volume.
VOICE_PEAK = 0.95
VOICE_REFERENCE_MEGAPIXELS = 0.5
AUDIO_FILE_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus")
#: A screenplay text file loaded beside Script Mode; the picker accepts
#: these and the server checks them again before copying.
TEXT_SOURCE_EXTENSIONS = (".txt", ".md", ".markdown", ".fountain", ".text")
#: A voice reference loaded from disk is copied into ComfyUI's input folder so
#: every local voice is read the same way. The copy is bounded so a wrong pick
#: cannot fill the disk with a feature-length file.
VOICE_REFERENCE_MAX_BYTES = 64 * 1024 * 1024
#: Source files are project inputs, not generated media: text is small, and an
#: audio source gets the same bound as a voice reference.
TEXT_SOURCE_MAX_BYTES = 8 * 1024 * 1024

REFERENCE_SLOTS = [
    ("character_list", "Characters", "list", "references"),
    ("prop_list", "Props", "list", "references"),
    ("location_list", "Locations", "list", "references"),
    ("reference_face", "Reference face", "image", "references"),
    ("face_mask", "Face mask", "mask", "references"),
    ("keyframes", "Storyboard keyframes", "image", "storyboards"),
]


def _sampler_names():
    try:
        import comfy.samplers
        names = list(comfy.samplers.SAMPLER_NAMES)
        return names or ["euler"]
    except Exception:
        return ["euler"]


def _scheduler_names():
    try:
        import comfy.samplers
        names = list(comfy.samplers.SCHEDULER_NAMES)
        return names or ["beta"]
    except Exception:
        return ["beta"]


def _latent_upscale_models():
    models = ["None"]
    try:
        from .h3_latent_upscale import latent_upscale_model_names
        models += [name for name in latent_upscale_model_names() if name not in models]
    except Exception:
        pass
    return models


UPSCALE_MODES = ("Off", "Latent", "Pixel", "Both")


def _pixel_upscale_models():
    """Pixel upscale checkpoints from models/upscale_models, None first."""
    names = ["None"]
    try:
        import folder_paths
        for name in sorted(folder_paths.get_filename_list("upscale_models")):
            if name not in names:
                names.append(name)
    except Exception:
        pass
    return names


def _lut_names():
    names = ["None"]
    try:
        import folder_paths
        for name in folder_paths.get_filename_list("luts"):
            if name.lower().endswith(".cube") and name not in names:
                names.append(name)
    except Exception:
        pass
    return names


def _yolo_models():
    models = ["None"]
    try:
        import folder_paths
        root = os.path.join(folder_paths.models_dir, "ultralytics", "bbox")
        if os.path.isdir(root):
            for directory, _dirs, files in os.walk(root):
                for name in files:
                    if name.lower().endswith(".pt"):
                        relative = os.path.relpath(os.path.join(directory, name), root)
                        models.append(relative.replace("\\", "/"))
            models[1:] = sorted(models[1:], key=str.lower)
    except Exception:
        pass
    return models


def _single(value):
    """Unwrap the one-element list a list-input schema gives every input.

    Only the screenwriter's list-valued outputs are lists in their own right;
    everything else arrives wrapped because the node takes its inputs as lists.
    """
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    return value


def _unwrapped_inputs(func):
    """Hand every input of a list-input node over unwrapped.

    List-input mode wraps each value ComfyUI supplies in a one-element list, and
    an unconnected optional input arrives as ``(None,)``; a genuine list, such as
    the screenwriter's shot lengths, comes through whole and is left alone.
    Unwrapping the call itself covers every input -- models, clips, VAEs, images,
    masks and audio included -- so a wrapped value can never reach the planner or
    a settings lookup, where it would read as a non-empty list.
    """
    @functools.wraps(func)
    def unwrap(cls, **inputs):
        return func(cls, **{name: _single(value) for name, value in inputs.items()})
    return unwrap


def _unet_names():
    """UNet / DiT files the Models tab can load (safetensors and GGUF)."""
    try:
        from .gguf_support import get_combined_unet_list
        names = [str(name) for name in get_combined_unet_list() if str(name)]
    except Exception:
        names = []
    return names


def _unet_choices():
    """The video-model picker always has at least the none placeholder."""
    return _unet_names() or ["none"]


def _clip_names():
    try:
        from .gguf_support import get_combined_clip_list
        names = [str(name) for name in get_combined_clip_list() if str(name)]
    except Exception:
        names = []
    return names


def _vae_names():
    try:
        import folder_paths
        return sorted(str(name) for name in folder_paths.get_filename_list("vae"))
    except Exception:
        return []


def _lora_names():
    try:
        import folder_paths
        return ["none"] + sorted(str(name) for name in folder_paths.get_filename_list("loras"))
    except Exception:
        return ["none"]


def _device_names():
    """Every device the loader can place a model on, for the Models tab."""
    try:
        from .device_manager import get_available_devices
        names = [str(name) for name in get_available_devices()]
    except Exception:
        names = []
    return names or ["cpu"]


def _default_device_name(secondary=False):
    """device_manager's compute device, or the second CUDA GPU for the pair."""
    try:
        from .device_manager import preferred_device
        if secondary and "cuda:1" in _device_names():
            return "cuda:1"
        return preferred_device()
    except Exception:
        return "cpu"


#: The two local text encoders the Write tab can run inside ComfyUI. Ollama
#: models are appended after them, so a saved "Local: ..." choice keeps
#: working exactly as before.
_TEXT_CLIP_LOCAL_MODELS = [
    "Local: Qwen3.8 27B (w4a8, 17.3 GB)",
    "Local: Gemma 4 12B (int8, 12.1 GB)",
]
_TEXT_CLIP_NAMES_CACHE = None


def _ollama_url():
    """The Ollama server the text picker and the writer talk to."""
    raw = str(os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw
    return raw.rstrip("/") or "http://127.0.0.1:11434"


def _ollama_text_models(url="", timeout=0.6):
    """Every model installed on the local Ollama server, or none when it is off.

    Detection is deliberately best effort: a machine without Ollama must load
    the node exactly as it did before, and a server that is starting up must
    never hold the workflow. The picker is refreshed by the route below when
    it is opened after Ollama comes up.
    """
    try:
        import urllib.request

        address = "%s/api/tags" % str(url or _ollama_url()).rstrip("/")
        request = urllib.request.Request(
            address, headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=float(timeout)) as response:
            payload = json.loads(response.read().decode("utf-8") or "{}")
    except Exception:
        return []
    rows = payload.get("models") if isinstance(payload, dict) else None
    names = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or row.get("model") or "").strip()
        if name:
            names.append(name)
    return sorted(set(names))


def _text_clip_names(refresh=False):
    """The local text encoders plus every installed Ollama model.

    The list is built once per process so the node definition does not wait on
    Ollama every time a workflow is loaded. The Models tab asks the route for
    a fresh list, which is what makes a model installed later appear without
    restarting ComfyUI.
    """
    global _TEXT_CLIP_NAMES_CACHE
    if refresh or _TEXT_CLIP_NAMES_CACHE is None:
        _TEXT_CLIP_NAMES_CACHE = list(_TEXT_CLIP_LOCAL_MODELS) + [
            "Ollama: %s" % name for name in _ollama_text_models()
        ]
    return list(_TEXT_CLIP_NAMES_CACHE)


def _writer_lists():
    """Story and style presets the Screenwriter exposes to this editor."""
    try:
        from .nodes_writing import (
            GENRE_LIST, STRUCTURE_LIST, FLOW_LIST, TIME_PERIOD_LIST,
            SETTING_LIST, _STORY_AUTO,
        )
        return {
            "auto": _STORY_AUTO,
            "genre": list(GENRE_LIST),
            "structure": list(STRUCTURE_LIST),
            "flow": list(FLOW_LIST),
            "period": list(TIME_PERIOD_LIST),
            "settings": list(SETTING_LIST),
        }
    except Exception:
        auto = "Auto (randomised)"
        return {"auto": auto, "genre": [], "structure": [], "flow": [],
                "period": [], "settings": []}


def _story_options(kind):
    values = _writer_lists()
    return [values["auto"]] + list(values.get(kind) or [])


def _style_names():
    try:
        from .nodes_writing import STYLE_PRESET_NAMES
        return list(STYLE_PRESET_NAMES)
    except Exception:
        return ["Custom"]


def _style_default():
    try:
        from .nodes_writing import DEFAULT_STYLE_PRESET
        return DEFAULT_STYLE_PRESET
    except Exception:
        return "Custom"


def _craft_fields_json():
    try:
        from .nodes_writing import _character_craft_fields
        return json.dumps(_character_craft_fields())
    except Exception:
        return "[]"


def _setting_choices_json():
    return json.dumps(_writer_lists().get("settings") or [])


def _ui_action(raw):
    """Split ``ui_action`` into its action word and its target.

    The editor queues one action per run. ``shot:<id>``, ``regenerate:<id>``,
    ``upscale:<id>``, ``dlss:<id>``, ``face:<id>``, ``asset:<key>:<name>``,
    ``asset_edit:<json>``, ``voice:<name>`` and ``reset:<scope>`` carry a
    target; the aliases (``render_shot``, ``regenerate_asset``,
    ``regenerate_voice``) take the same target in the same place. Reading the
    word once here is what keeps an aliased action with a target from being
    read as an action of its own, which no branch handles and which used to
    fall through to a whole-film render.
    """
    text = str(raw or "").strip()
    word, _separator, target = text.partition(":")
    return word.strip().lower(), unquote(target).strip()


def _coerce_shot_lengths(value):
    """Accept the writer's list, a single number, a text list, or nothing."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return [int(value)]
    if isinstance(value, str):
        # A saved project can carry the writer's array as text ("5, 4"): read
        # the numbers it names instead of taking its characters one by one,
        # which would plan a 12-second shot as two shots of 1 and 2 seconds.
        value = [part for part in re.split(r"[,;\s]+", value.strip()) if part]
    lengths = []
    for item in list(value):
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if number > 0:
            lengths.append(int(number) if number.is_integer() else number)
    return lengths or None


class FilmAuteurStudio(io.ComfyNode):
    # The node runs even with nothing connected downstream: it owns the film and
    # the editor in its body. Re-queueing must always re-plan (the per-shot cache
    # decides what actually renders).
    OUTPUT_NODE = True

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="triXope FilmAuteurStudio",
            display_name="Δ Film Auteur Studio",
            category="triXope/film",
            description=(
                "One node for a whole H3 film. The Models tab loads the video and image "
                "models, the H3 CLIP, the three VAEs and the LoRA stacks; the Write tab "
                "runs the screenwriter and stores its shot list, beats, lengths and "
                "reference lists; the Generate tab holds the timeline editor. References "
                "and storyboards are generated on demand, and each dirty shot is "
                "rendered, upscaled and written as its own clip."
            ),
            # List-input mode calls this node once with every input wrapped in a
            # one-element list; _unwrapped_inputs takes the wrapper off, so one
            # queue plans and renders the whole film once.
            is_input_list=True,
            inputs=[
                # ---- overrides ---------------------------------------------------
                # Everything else this node needs is written, loaded and generated
                # internally from the Models and Write tabs. These five are the
                # only values a workflow can still supply from outside.
                io.String.Input(
                    "script_override", default="", optional=True, force_input=True,
                    tooltip=(
                        "Screenplay text socket, read when the Write tab's Script "
                        "Override is text: it is formatted exactly like the H3 "
                        "Screenwriter's own override text."
                    ),
                ),
                io.Audio.Input(
                    "audio_override", optional=True,
                    tooltip=(
                        "Audio socket for both audio jobs. With Script Mode set to "
                        "audio it is transcribed into a screenplay; with the Assets tab's "
                        "Audio drive on it replaces every shot's generated voices "
                        "and audio and drives the performance."
                    ),
                ),
                io.Image.Input(
                    "ref_image_batch_override", optional=True,
                    tooltip=(
                        "Reference images used instead of generating them. The "
                        "batch fills characters first, then props, in list order; "
                        "an overridden entry is never rendered."
                    ),
                ),
                *_video_override_input(),
                io.Image.Input(
                    "keyframe_batch_override", optional=True,
                    tooltip=(
                        "Storyboard keyframes used instead of generating them, one "
                        "per shot in timeline order."
                    ),
                ),

                # The Script tab's manual prompt editor. The writer fills these
                # through the project; they stay editable so a manual screenplay
                # can be planned without running the Write tab.
                io.String.Input(
                    "prompt_text", default="", multiline=True, socketless=True,
                    display_name="prompt",
                    tooltip=(
                        "The film's prompt. Split with | to run independent sections; "
                        "[Shot N] headers split a section into separately rendered shots. "
                        "Used when the Write tab has not written a script yet."
                    ),
                ),
                io.String.Input(
                    "story_beats_text", default="", multiline=True, socketless=True,
                    display_name="story_beats",
                    tooltip=(
                        "Optional [Shot N] story beats. Their headers size the plan and "
                        "the beats are passed into that shot's H3 render."
                    ),
                ),
                # ---- render -----------------------------------------------------
                io.Combo.Input("aspect_ratio", options=ASPECT_RATIOS, default="21:9 (Ultrawide)"),
                io.Float.Input("megapixels", default=0.55, min=0.05, max=8.0, step=0.05,
                               tooltip="Base render size before the latent upscale."),
                io.Int.Input("length_seconds", default=5, min=1, max=3600, step=1,
                             tooltip="Default shot length when shot_lengths is empty and length_in_seconds is not connected."),
                io.Combo.Input("mode", options=MODES, default="reference",
                               tooltip=(
                                   "Conditioning mode for every shot; reference is the default. auto follows what the "
                                   "project has generated: text with no references or "
                                   "storyboards yet, reference with references only, keyframes "
                                   "with storyboards only, and all with both. text attaches "
                                   "nothing, reference only the references a shot cites, "
                                   "keyframes only its storyboard, and all both. A normal queue "
                                   "generates missing references for reference and all mode, "
                                   "and missing storyboards for keyframes and all mode, before "
                                   "rendering."
                               )),
                io.Combo.Input("ref_image_size", options=REF_IMAGE_SIZES, default="mixed"),
                io.Combo.Input("ref_alpha", options=REF_ALPHAS, default="off"),
                io.Float.Input(
                    "h3_image_reference_weight", default=0.0, min=0.0, max=1.0,
                    step=0.05,
                    tooltip=(
                        "How strongly attached pictures bind an image still, when "
                        "the installed MiniMax H3 Image Conditioning node exposes a "
                        "reference weight. 0 leaves that node's own default."
                    ),
                ),
                io.Boolean.Input("audio_drive", default=False,
                                 tooltip=(
                                     "Legacy Audio Drive switch kept for old workflows; the "
                                     "Audio Drive dropdown is the control now."
                                 )),
                io.Combo.Input("fps", options=[str(value) for value in FPS_VALUES], default="24",
                               tooltip="Timeline frame rate and the rate each shot's audio is mixed at."),
                # ---- sampling ---------------------------------------------------
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff,
                             control_after_generate=True,
                             tooltip="Base seed. Shot N samples with seed + N - 1."),
                io.Int.Input("steps", default=20, min=1, max=1000),
                io.Combo.Input("sampler_name", options=_sampler_names(), default="euler"),
                io.Combo.Input("scheduler", options=_scheduler_names(), default="simple"),
                io.Float.Input("denoise", default=1.0, min=0.01, max=1.0, step=0.01),
                io.Boolean.Input("cross_shot_context", default=True,
                                 tooltip="Carry the previous shot's live sampled video and "
                                         "audio tail as a reference, including across place and "
                                         "hour changes. A resumed run falls back to the saved "
                                         "clip's visible tail. The tail is a reference, never a "
                                         "continuation, and a hard cut starts an independent "
                                         "new shot."),
                io.Int.Input("cross_shot_context_frames", default=192, min=22, max=192, step=17),
                io.Boolean.Input("voice_continuity", default=True,
                                 tooltip="Carry the previous shot's audio when cross-shot context is on."),
                io.Boolean.Input("sliding_windows", default=True,
                                 tooltip="Sample shots in sequential AV windows and carry overlap as context."),
                io.Combo.Input("window_frames_mode", options=["automatic", "manual"], default="automatic"),
                io.Int.Input("window_frames", default=124, min=22, max=362, step=17),
                io.Int.Input("overlap_frames", default=39, min=22, max=192, step=17),
                io.Combo.Input(
                    "transition_mode",
                    options=["auto", "continue", "cut", "prompt"],
                    default="auto",
                    tooltip=(
                        "How H3 joins the sampled windows inside a shot. auto follows "
                        "the screenplay's transition cues; continue keeps the join "
                        "seamless; cut forces a hard cut; prompt uses Transition prompt "
                        "to choose a crossfade or hard cut. Effect transitions between "
                        "finished clips are added by right-clicking a cut on the timeline."
                    ),
                ),
                io.String.Input("transition_prompt", default="", multiline=True,
                                tooltip=(
                                    "Read when Transition mode is prompt. Name the join, "
                                    "for example 'crossfade' or 'hard cut'."
                                )),
                io.Boolean.Input("enforce_cuts", default=True),
                # ---- upscale ----------------------------------------------------
                io.Combo.Input("upscale_mode", options=UPSCALE_MODES, default="Latent",
                               tooltip=(
                                   "Which upscale passes each shot runs before the face, DLSS "
                                   "and Color FX stages. Off decodes at the base render size. "
                                   "Latent runs the H3 latent resizer and its tile diffusion. "
                                   "Pixel runs the pixel resize and tile diffusion, with the "
                                   "Pixel Upscale Model when one is chosen. Both runs the latent "
                                   "pass first, then a second pixel pass."
                               )),
                io.Combo.Input("latent_upscale_model", options=_latent_upscale_models(), default="None",
                               tooltip=(
                                   "H3 latent upscale checkpoint from models/latent_upscale_models, "
                                   "used by Latent and Both. None leaves the latent pass off: "
                                   "Latent mode then decodes at the base render size and Both "
                                   "runs the pixel pass only."
                               )),
                io.Combo.Input("pixel_upscale_model", options=_pixel_upscale_models(), default="None",
                               tooltip=(
                                   "Upscale model from models/upscale_models, used by Pixel and "
                                   "Both. None keeps the pixel pass's own bicubic resize and "
                                   "tile diffusion."
                               )),
                io.Float.Input("scale_to_megapixels", default=1.4, min=0.1, max=16.0, step=0.1,
                               tooltip="Target size of each shot after the upscale pass. Ignored in Off mode and when a Latent pass has no latent_upscale_model."),
                io.Boolean.Input("latent_segment_upscale", default=True,
                                 tooltip="Resize and decode a long shot's latent one overlapping window at a time. Each window keeps only the frames it owns; audio, trims and duration stay the same. Turn off to resize the whole latent in one pass."),
                io.Int.Input("tile_width", default=8192, min=128, max=8192, step=16,
                             tooltip="Tile width for the diffusion pass that refines each decoded shot."),
                io.Int.Input("tile_height", default=8192, min=128, max=8192, step=16,
                             tooltip="Tile height for the diffusion pass that refines each decoded shot."),
                io.Int.Input("tile_padding", default=32, min=0, max=256, step=16,
                             tooltip="Overlap between tiles in the refinement pass."),
                io.Int.Input("upscale_seed", default=45, min=0, max=0xffffffffffffffff,
                             tooltip="Seed for the upscale's tile-diffusion pass."),
                io.Combo.Input("upscale_control_after_generate",
                               options=["fixed", "increment", "decrement", "randomize"], default="fixed"),
                io.Int.Input("upscale_steps", default=4, min=1, max=10000,
                             tooltip="Steps per tile in the upscale diffusion pass."),
                io.Combo.Input("upscale_sampler_name", options=_sampler_names(), default="euler"),
                io.Combo.Input("upscale_scheduler", options=_scheduler_names(), default="simple"),
                io.Float.Input("upscale_denoise", default=0.25, min=0.0, max=1.0, step=0.01,
                               tooltip="Diffusion strength for the decoded latent's tile pass."),
                io.Float.Input("diffusion_mix", default=1.0, min=0.0, max=1.0, step=0.05,
                               tooltip="Opacity of the tile diffusion result over the clean upscale."),
                io.Float.Input("edge_protect", default=0.85, min=0.0, max=1.0, step=0.05,
                               tooltip="Restore the clean source along strong silhouette edges."),
                io.Float.Input("detail_retention", default=0.6, min=0.0, max=1.0, step=0.05,
                               tooltip="Restore fine detail wherever diffusion made a region smoother."),
                io.Float.Input("latent_noise_offset", default=0.0, min=0.0, max=0.2, step=0.005,
                               tooltip="Extra noise added to tile latents. Keep at 0 unless wanted."),
                io.Boolean.Input("redraw_only", default=True,
                                 tooltip="Show only the model's redraw: bypasses the source-blend corrections."),
                io.Boolean.Input("align_to_source", default=False,
                                 tooltip="Register each redrawn tile onto the source geometry to stop double edges."),
                io.Boolean.Input("locks_follow_denoise", default=True,
                                 tooltip="Fade the source-keeping corrections out as denoise rises."),
                # ---- face detailer ---------------------------------------------
                io.Boolean.Input("enable_face_detailer", default=False),
                io.Boolean.Input("same_face", default=False),
                io.Float.Input("face_denoise", default=0.25, min=0.05, max=0.60, step=0.01),
                io.Float.Input("face_padding", default=0.25, min=0.0, max=1.0, step=0.05),
                io.Int.Input("face_size", default=1024, min=512, max=2048, step=64),
                io.Combo.Input("face_detector", options=["auto", "yolo", "haar", "sam3"], default="sam3"),
                io.Combo.Input("face_detector_model", options=_yolo_models(), default="None"),
                io.Float.Input("face_confidence", default=0.35, min=0.05, max=0.95, step=0.05),
                io.String.Input("manual_face_boxes", default="", multiline=True),
                io.String.Input("sam3_prompt", default="face"),
                io.Float.Input("reference_strength", default=1.0, min=0.0, max=1.0, step=0.05),
                io.Boolean.Input("reference_pose_match", default=True),
                io.Boolean.Input("reference_flow_align", default=True),
                io.Float.Input("face_structure_lock", default=0.8, min=0.0, max=1.0, step=0.05),
                io.Float.Input("face_chroma_lock", default=0.9, min=0.0, max=1.0, step=0.05),
                io.Boolean.Input("face_seamless_blend", default=True),
                io.Float.Input("frontal_only_threshold", default=0.75, min=0.0, max=1.0, step=0.05,
                               tooltip=(
                                   "Shot-level face angle threshold. Character reference "
                                   "images always lock this to 0.75 regardless of the value "
                                   "here."
                               )),
                io.Combo.Input("face_detect_stride", options=FACE_DETECT_STRIDE_LABELS,
                               default=FACE_DETECT_STRIDE_LABELS[0]),
                # ---- DLSS5 ------------------------------------------------------
                io.Boolean.Input("enable_dlss5", default=True),
                io.Combo.Input("upscaling_mode", options=list(DLSS_UPSCALING_LABELS),
                               default=DLSS_UPSCALING_LABELS[0],
                               tooltip=("DLSS 5 size selection for this pass. 1x (DLAA / native) "
                                        "reconstructs at the pass input size; the higher modes "
                                        "render at that multiple of it.")),
                io.Combo.Input("nr_preset", options=list(NR_PRESETS), default="Default"),
                io.Combo.Input("nr_style", options=list(NR_STYLES), default="Default"),
                io.Float.Input("nr_intensity", default=2.0, min=0.0, max=2.0, step=0.01),
                io.Float.Input("local_tone_strength", default=2.0, min=0.0, max=2.0, step=0.01),
                io.Float.Input("local_structure_strength", default=2.0, min=0.0, max=2.0, step=0.01),
                io.Float.Input("skin_structure_strength", default=2.0, min=-1.0, max=2.0, step=0.01),
                io.Boolean.Input("automatic_mask", default=True),
                io.Combo.Input("dlss_model_preset", options=list(DLSS_MODEL_PRESETS), default="M"),
                io.Combo.Input("motion", options=list(MOTION_MODES), default="auto"),
                io.Float.Input("scene_change_threshold", default=0.24, min=0.01, max=1.0, step=0.01),
                io.Int.Input("warmup_frames", default=0, min=0, max=16),
                io.String.Input("runtime_dir", default=""),
                io.Boolean.Input("verify_neural_rendering", default=True),
                # ---- Color FX ---------------------------------------------------
                io.Boolean.Input("enable_colorfx", default=False),
                io.Boolean.Input("enable_color_correction", default=True),
                io.Boolean.Input("enable_lut_processing", default=True),
                io.Boolean.Input("enable_enhancements", default=True),
                io.Boolean.Input("enable_blur_effects", default=True),
                io.Boolean.Input("enable_stylistic_effects", default=True),
                io.Float.Input("tone_lock", default=1.0, min=0.0, max=1.0, step=0.05),
                io.Float.Input("chroma_lock", default=1.0, min=0.0, max=1.0, step=0.05),
                io.Float.Input("hdr_intensity", default=2.5, min=0.0, max=3.0, step=0.01),
                io.Float.Input("shadow_intensity", default=0.10, min=0.00, max=2.00, step=0.01),
                io.Float.Input("highlight_intensity", default=0.20, min=0.00, max=2.00, step=0.01),
                io.Float.Input("gamma", default=1.00, min=0.10, max=5.00, step=0.01),
                io.Float.Input("brightness", default=0.90, min=0.00, max=3.00, step=0.01),
                io.Float.Input("contrast", default=1.00, min=0.00, max=3.00, step=0.01),
                io.Float.Input("saturation", default=0.90, min=0.00, max=3.00, step=0.01),
                io.Float.Input("enhance_color", default=1.00, min=0.00, max=3.00, step=0.01),
                io.Combo.Input("lut_name", options=_lut_names(), default="None"),
                io.Float.Input("lut_strength", default=0.5, min=0.0, max=1.0, step=0.01),
                io.Boolean.Input("lut_log_process", default=True),
                io.Float.Input("sharpness", default=3.0, min=-2.0, max=5.0, step=0.1),
                io.Float.Input("edge_enhance_strength", default=0.10, min=0.00, max=1.00, step=0.01),
                io.Float.Input("detail_enhance_strength", default=0.20, min=0.00, max=1.00, step=0.01),
                io.Int.Input("blur_radius", default=0, min=0, max=64, step=1),
                io.Float.Input("gaussian_blur_radius", default=0.5, min=0.0, max=64.0, step=0.1),
                io.Float.Input("radial_blur_strength", default=32.0, min=0.0, max=100.0, step=1.0),
                io.Float.Input("radial_blur_center_x", default=0.50, min=0.00, max=1.00, step=0.01),
                io.Float.Input("radial_blur_center_y", default=0.50, min=0.00, max=1.00, step=0.01),
                io.Float.Input("radial_blur_focus_spread", default=3.0, min=0.1, max=8.0, step=0.1),
                io.Int.Input("radial_blur_steps", default=10, min=1, max=32, step=1),
                io.Float.Input("chromatic_aberration_r_x", default=2.0, min=-50.0, max=50.0, step=0.5),
                io.Float.Input("chromatic_aberration_r_y", default=0.0, min=-50.0, max=50.0, step=0.5),
                io.Float.Input("chromatic_aberration_b_x", default=-2.0, min=-50.0, max=50.0, step=0.5),
                io.Float.Input("chromatic_aberration_b_y", default=0.0, min=-50.0, max=50.0, step=0.5),
                io.Float.Input("chromatic_blur_amount", default=1.0, min=0.0, max=10.0, step=0.1),
                io.Float.Input("simple_film_grain_intensity", default=0.02, min=0.00, max=1.00, step=0.01),
                io.Boolean.Input("simple_film_grain_monochrome", default=True),
                io.Float.Input("scanline_intensity", default=0.0, min=0.0, max=1.0, step=1.0),
                io.Float.Input("vignette_intensity", default=0.40, min=0.00, max=1.00, step=0.01),
                io.Float.Input("vignette_center_x", default=0.50, min=0.00, max=1.00, step=0.01),
                io.Float.Input("vignette_center_y", default=0.50, min=0.00, max=1.00, step=0.01),
                io.Float.Input("soft_light_opacity", default=0.30, min=0.00, max=1.00, step=0.01),
                io.Float.Input("soft_light_blur_radius", default=10.0, min=0.0, max=50.0, step=0.1),
                # ---- models -----------------------------------------------------
                # The node loads its own models: the Universal Loader is no longer
                # part of this workflow. file lists come from ComfyUI's folders.
                io.Combo.Input("video_model", options=_unet_choices(), default=_unet_choices()[0],
                               tooltip="MiniMax H3 video model (the sampling model every shot uses)."),
                io.Combo.Input("image_model_file", options=["none"] + _unet_names(), default="none",
                               tooltip="Optional separate UNet for generated stills; none reuses the video model."),
                io.Combo.Input("h3_clip", options=["none"] + _clip_names(), default=(["none"] + _clip_names())[1] if len(_clip_names()) else "none",
                               tooltip="H3 text encoder. One encoder, as the node's sampling needs."),
                io.Combo.Input("text_clip", options=_text_clip_names(), default=_text_clip_names()[0],
                               tooltip=(
                                   "Text model the Write tab uses. The two Local: encoders run "
                                   "inside ComfyUI; every Ollama: entry is a model installed "
                                   "on the Ollama server and is detected automatically. The "
                                   "Models tab refreshes the list as it opens."
                               )),
                io.Combo.Input("video_vae_file", options=["none"] + _vae_names(), default=(["none"] + _vae_names())[1] if len(_vae_names()) else "none",
                               tooltip="Video VAE used to encode references and decode shots."),
                io.Combo.Input("image_vae_file", options=["none"] + _vae_names(), default="none",
                               tooltip="Optional image VAE for generated stills; none reuses the video VAE."),
                io.Combo.Input("audio_vae_file", options=["none"] + _vae_names(), default="none",
                               tooltip="Audio VAE required for shot audio and generated voices."),
                io.Combo.Input("weight_dtype", options=["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2", "float16", "bfloat16", "float32"], default="default"),
                io.Combo.Input("distribution_mode", options=[
                    "Auto: UNet GPU0 / Encoders GPU1",
                    "Auto: Balanced Free VRAM",
                    "Manual Override",
                ], default="Auto: UNet GPU0 / Encoders GPU1"),
                io.Combo.Input("manual_unet_device", options=_device_names(),
                               default=_default_device_name()),
                io.Combo.Input("manual_clip_device", options=_device_names(),
                               default=_default_device_name(secondary=True)),
                io.Combo.Input("manual_vae_device", options=_device_names(),
                               default=_default_device_name(secondary=True)),
                io.Combo.Input("model_attention_backend", options=["ComfyUI default", "pytorch attention", "comfy kitchen attention"], default="ComfyUI default"),
                io.Combo.Input("turbo_lora", options=_lora_names(), default="none",
                               tooltip=(
                                   "Speed/turbo LoRA applied before every other video LoRA. "
                                   "It is also the only LoRA (plus the 360 LoRA) a location "
                                   "reference video receives."
                               )),
                io.Float.Input("turbo_lora_strength", default=1.0, min=-10.0, max=10.0, step=0.01),
                io.String.Input("video_loras_json", default="[]", multiline=True, socketless=True,
                                extra_dict={"hidden": True},
                                tooltip="Look LoRAs applied to shots and the upscale pass, in order."),
                io.Combo.Input("upscale_lora", options=_lora_names(), default="none",
                               tooltip="LoRA applied only to the latent-upscale pass, after the video LoRAs."),
                io.Float.Input("upscale_lora_strength", default=1.0, min=-10.0, max=10.0, step=0.01),
                io.Combo.Input("location_lora", options=_lora_names(), default="none",
                               tooltip="360 location LoRA: only location reference videos use it."),
                io.Float.Input("location_lora_strength", default=1.0, min=-10.0, max=10.0, step=0.01),
                io.String.Input("image_loras_json", default="[]", multiline=True, socketless=True,
                                extra_dict={"hidden": True},
                                tooltip="LoRAs applied to the image model for generated stills."),
                # ---- write ------------------------------------------------------
                io.Combo.Input("script_override_mode", options=["off", "story", "text", "audio"], default="off",
                               tooltip=(
                                   "Script Mode. Writer uses the Screenwriter tab's Raw Script (or invents "
                                   "one when it is blank); Story Builder asks the LLM for an original "
                                   "screenplay from the Story Builder fields, even when Raw Script has "
                                   "text; Text File formats the screenplay text typed here or fed through "
                                   "the script_override socket; Audio File transcribes the audio_override "
                                   "socket into a screenplay, exactly like the H3 Screenwriter."
                               )),
                io.String.Input("script_override_text", default="", multiline=True, socketless=True,
                                tooltip="Screenplay text used when script_override_mode is text. The script_override input carries the same text and wins when it is connected."),
                io.Boolean.Input("write_auto_capitalize", default=True),
                io.Combo.Input("write_output_format", options=["Standard Plain Text", "HTML Visual Script", "Fountain Syntax", "Print-Ready (US Letter)"], default="Standard Plain Text"),
                io.String.Input("write_trigger_words", default=""),
                io.Combo.Input("write_style_preset", options=_style_names(), default=_style_default()),
                io.String.Input("write_custom_style", default=""),
                io.String.Input("write_raw_script", default="", multiline=True, socketless=True,
                                tooltip="The screenplay itself. Leave blank with source off and the writer invents "
                                        "one; Target Duration sets its length."),
                io.Boolean.Input("write_lock_generation", default=False,
                                 tooltip="Retired: Write/Process Screenplay always writes fresh and "
                                         "locks the screenplay, shot list, beats, story length and shot "
                                         "lengths it produced."),
                io.String.Input("write_stored_generation", default="", multiline=True, socketless=True,
                                extra_dict={"hidden": True},
                                tooltip="Retired slot: the generation cache lives in the project's write record."),
                io.Combo.Input("write_story_genre", options=_story_options("genre"),
                               default=_story_options("genre")[0]),
                io.Combo.Input("write_story_structure", options=_story_options("structure"),
                               default=_story_options("structure")[0]),
                io.Combo.Input("write_story_flow", options=_story_options("flow"),
                               default=_story_options("flow")[0]),
                io.Combo.Input("write_story_period", options=_story_options("period"),
                               default=_story_options("period")[0]),
                io.String.Input("write_story_premise", default="", multiline=True),
                io.String.Input("write_characters_json", default="[]", multiline=True, socketless=True,
                                extra_dict={"hidden": True}),
                io.String.Input("write_props_json", default="[]", multiline=True, socketless=True,
                                extra_dict={"hidden": True}),
                io.String.Input("write_locations_json", default="[]", multiline=True, socketless=True,
                                extra_dict={"hidden": True}),
                io.String.Input("write_craft_fields", default=_craft_fields_json(), socketless=True,
                                extra_dict={"hidden": True}),
                io.String.Input("write_setting_choices", default=_setting_choices_json(), socketless=True,
                                extra_dict={"hidden": True}),
                # ---- output / editor state -------------------------------------
                io.Int.Input("segment_crf", default=16, min=0, max=51, step=1,
                             tooltip="H.264 quality of each shot clip."),
                # ---- safety -----------------------------------------------------
                io.Boolean.Input(
                    "shot_guard", default=False,
                    tooltip=(
                        "Preflight memory guard. Refuses to sample a shot whose H3 "
                        "frame count exceeds max_shot_frames or the free-VRAM output "
                        "budget for the current render/upscale size. Turn off only "
                        "when you have deliberately sized the shot for your card."
                    ),
                ),
                io.Int.Input(
                    "max_shot_frames", default=362, min=22, max=4096, step=17,
                    tooltip=(
                        "Hard per-shot frame ceiling for the memory guard. 362 is "
                        "one maximum H3 window (about 15 seconds at 24 fps). The "
                        "guard also lowers this automatically from current free "
                        "VRAM and the output/upscale size."
                    ),
                ),
                io.Boolean.Input(
                    "identity_guard", default=True,
                    tooltip=(
                        "Preflight identity-continuity guard. Stops a multi-shot "
                        "render when characters have no generated character references, "
                        "and warns when a film with references has the face detailer "
                        "off, which leaves identity prompt-only."
                    ),
                ),
                # Retired: Film Auteur Studio applies no colour-continuity guard.
                # The input stays so existing workflows keep their widget order;
                # the editor hides it and no render path reads it.
                io.Boolean.Input(
                    "color_guard", default=True,
                    tooltip=(
                        "Retired: Film Auteur Studio applies no colour-continuity "
                        "guard. Kept only so existing workflows keep their saved "
                        "widget order."
                    ),
                ),
                io.Boolean.Input(
                    "flush_models", default=True,
                    tooltip=(
                        "After each finished shot, unload ComfyUI's models through "
                        "/api/free. Slow, but frees the most VRAM on small cards."
                    ),
                ),
                io.Boolean.Input(
                    "flush_cache", default=True,
                    tooltip=(
                        "After each finished shot, ask ComfyUI to free its cached "
                        "memory through /api/free (free_memory)."
                    ),
                ),
                io.Boolean.Input(
                    "flush_vram", default=True,
                    tooltip=(
                        "After each finished shot, run Python GC and empty the CUDA "
                        "allocator cache. This does not unload model weights."
                    ),
                ),
                io.String.Input("project_json", default="", socketless=True, extra_dict={"hidden": True}),
                io.String.Input("ui_action", default="inspect", socketless=True, extra_dict={"hidden": True}),
                # Appended last so no saved workflow's widget values shift. It is
                # drawn in the Story Builder card by js/film_auteur_studio.js.
                io.Int.Input("write_story_duration", default=1, min=1, max=600, step=1,
                             tooltip=("Target Duration (minutes) for the screenplay invented from a blank "
                                      "Raw Script or by Story Builder: 1 writes about a one-page script, "
                                      "120 about a 120-page one, at one page per minute.")),
                # Appended after the existing slots so old workflows keep every
                # positional widget value. The editor draws the dropdown and the
                # folder buttons; the paths stay hidden but travel in the workflow
                # and in h3_project.json.
                io.Combo.Input(
                    "audio_drive_mode",
                    options=["Off", "Same as script", "Load from file"],
                    default="Off",
                    tooltip=(
                        "Off renders each shot's own voices and audio. Same as script "
                        "uses the audio loaded for Script Mode (the audio_override "
                        "socket or the file chosen beside it) and falls back to off when "
                        "none is loaded. Load from file copies an audio file into the "
                        "project folder and drives the whole film with it, replacing "
                        "every per-character voice reference."
                    ),
                ),
                io.String.Input("audio_drive_file", default="", socketless=True,
                                extra_dict={"hidden": True},
                                tooltip="Audio file copied into the project folder for the Audio Drive dropdown."),
                io.String.Input("script_text_file", default="", socketless=True,
                                extra_dict={"hidden": True},
                                tooltip="Screenplay text file copied into the project folder beside Script Mode."),
                io.String.Input("script_audio_file", default="", socketless=True,
                                extra_dict={"hidden": True},
                                tooltip="Audio file copied into the project folder for Script Mode transcription."),
                # Appended last like every later input, so no saved workflow's
                # widget values shift. The Models tab draws it directly below
                # Audio VAE File, which is where the control patch belongs.
                io.Combo.Input(
                    "controlnet_file", options=["none"] + _model_patch_names(),
                    default="none",
                    tooltip=(
                        "MiniMax H3 Fun ControlNet patch from ComfyUI/models/model_patches. "
                        "When set, every shot's Blocking previz depth pass is applied as "
                        "its control_video through Apply MiniMax H3 Fun ControlNet."
                    ),
                ),
                # Appended after every earlier slot so saved workflows keep their
                # widget order. The ControlNet tab draws these rows between
                # Sampling and Upscale; they shape the Blocking control pass and
                # the Apply node's own strength and sampling window.
                io.Float.Input(
                    "pose_translation_scale", default=1.0, min=0.0, max=4.0,
                    step=0.01,
                    tooltip=(
                        "Scales how far tracked actors travel along their Blocking "
                        "action paths in the control pass. 1 keeps the staged motion; "
                        "0 holds every tracked actor at its first mark."
                    ),
                ),
                io.Combo.Input(
                    "track_targets", options=["all_foreground", "primary"],
                    default="all_foreground",
                    tooltip=(
                        "Which actors pose_translation_scale follows: every actor in "
                        "the shot, or only the shot's primary actor."
                    ),
                ),
                io.Combo.Input(
                    "track_points_per_actor", options=["head_torso", "full_body"],
                    default="head_torso",
                    tooltip=(
                        "head_torso scales the actor's movement through the set; "
                        "full_body also scales vertical motion, so crouches and jumps "
                        "follow the path."
                    ),
                ),
                io.Boolean.Input(
                    "include_background_lock_tracks", default=True,
                    tooltip=(
                        "On keeps the camera's authored Blocking move, so the set stays "
                        "locked while tracked actors scale. Off lets pose_translation_scale "
                        "move the camera with them."
                    ),
                ),
                io.Boolean.Input(
                    "include_frame0_composition_guides", default=False,
                    tooltip=(
                        "Draw rule-of-thirds guide lines on frame 0 of the Blocking "
                        "control pass. The storyboard plate never includes them."
                    ),
                ),
                io.Combo.Input(
                    "mask_target", options=["primary", "all_foreground"],
                    default="primary",
                    tooltip=(
                        "Which actors receive the Canny edge detail: only the primary "
                        "actor, or every actor in the shot."
                    ),
                ),
                io.Int.Input(
                    "mask_grow_px", default=0, min=0, max=24, step=1,
                    tooltip=(
                        "Grow the mask_target region by up to 24 pixels before the "
                        "Canny edge detail is added to the control pass."
                    ),
                ),
                io.Float.Input(
                    "depth_near", default=0.5, min=0.05, max=100.0, step=0.05,
                    tooltip=(
                        "Near plane of the Blocking depth pass. Raise it when the "
                        "control video clips the foreground to white."
                    ),
                ),
                io.Float.Input(
                    "depth_far", default=20.0, min=0.1, max=500.0, step=0.5,
                    tooltip=(
                        "Far plane of the Blocking depth pass. Raise it for wide "
                        "exteriors, lower it to keep distant actors readable."
                    ),
                ),
                io.Float.Input(
                    "canny_low_threshold", default=0.18, min=0.0, max=1.0,
                    step=0.01,
                    tooltip=(
                        "Lower Canny threshold for the edge detail Include Canny "
                        "edges adds to the Blocking control pass inside mask_target."
                    ),
                ),
                io.Float.Input(
                    "canny_high_threshold", default=0.38, min=0.0, max=1.0,
                    step=0.01,
                    tooltip=(
                        "Upper Canny threshold. It must stay above the lower "
                        "threshold, and only shapes the edge detail when Include "
                        "Canny edges is on."
                    ),
                ),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=10.0, step=0.01,
                    tooltip=(
                        "Apply MiniMax H3 Fun ControlNet strength for the Blocking "
                        "control pass. 0 turns the patch off for every shot."
                    ),
                ),
                io.Float.Input(
                    "start_percent", default=0.0, min=0.0, max=1.0, step=0.001,
                    tooltip="First fraction of the sampling schedule where the Blocking control applies.",
                ),
                io.Float.Input(
                    "end_percent", default=1.0, min=0.0, max=1.0, step=0.001,
                    tooltip="Last fraction of the sampling schedule where the Blocking control applies.",
                ),
                # Appended after the apply window so every earlier widget keeps
                # its saved positional value. The ControlNet tab draws it above
                # the two thresholds, where it belongs.
                io.Boolean.Input(
                    "include_canny_edges", default=False,
                    tooltip=(
                        "Blend Canny edge detail into the Blocking control pass "
                        "inside mask_target. Off keeps the control video a pure "
                        "depth pass, whatever the thresholds say."
                    ),
                ),
                # Appended last so every earlier widget keeps its saved
                # positional value. Off is the offline builder; the LLM parse
                # is opt-in and falls back to it on any error.
                io.Combo.Input(
                    "blocking_llm", options=["off", "on"], default="off",
                    tooltip=(
                        "Optional parse for the Blocking tab. A Queue all that builds "
                        "a missing setup and the tab's Generate Camera Setups button run "
                        "the Models "
                        "tab's own text model (a Local: encoder or an Ollama: "
                        "model) when this is on. Off uses the offline builder; any "
                        "error falls back to it, and a shot's own Reset stays "
                        "offline."
                    ),
                ),
                # Appended last like every later input, so no saved workflow's
                # widget values shift. The ControlNet tab draws it first, above
                # the rows it switches off.
                io.Boolean.Input(
                    "enable_controlnet", default=True,
                    tooltip=(
                        "On applies every shot's Blocking depth pass through the "
                        "Fun ControlNet patch. Off skips the pass and the patch "
                        "for every shot, even when a patch is chosen; the "
                        "ControlNet tab's other values are kept."
                    ),
                ),
                # Appended last so every earlier widget keeps its saved
                # positional value. The Output tab draws it below Segment CRF.
                # A blank topic turns job alerts off.
                io.String.Input(
                    "ntfy_topic", default="", socketless=True,
                    tooltip=(
                        "Optional ntfy topic for a phone alert when a job "
                        "finishes. Leave it blank to turn alerts off. Use a long "
                        "random topic: anyone who knows it can read the alerts."
                    ),
                ),
                # Appended last so no saved workflow's widget values shift.
                # The Advanced tab draws them as checkboxes for the view bar's
                # system monitors; nothing in the render reads them.
                io.Boolean.Input(
                    "monitor_cpu", default=True,
                    tooltip="Show the CPU monitor in the view bar.",
                ),
                io.Boolean.Input(
                    "monitor_disk", default=True,
                    tooltip="Show the project drive's used space in the view bar.",
                ),
                io.Boolean.Input(
                    "monitor_ram", default=True,
                    tooltip="Show the system RAM monitor in the view bar.",
                ),
                io.Boolean.Input(
                    "monitor_vram", default=True,
                    tooltip="Show the GPU VRAM monitor in the view bar.",
                ),
                # Appended last for the same reason. Enable Face Detailer still
                # controls the pass; smart mode only narrows it to shots that
                # name a registered character.
                io.Boolean.Input(
                    "face_detailer_smart", default=False,
                    tooltip=(
                        "When Enable Face Detailer is on, run the face detailer only "
                        "on shots whose prompt names a registered character. Shots "
                        "with no character skip the pass. With no registered "
                        "characters every shot runs it, as before."
                    ),
                ),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo, io.Hidden.unique_id],
            outputs=[
                io.String.Output(display_name="segments"),
                io.Audio.Output(display_name="audio"),
            ],
            is_output_node=True,
            not_idempotent=True,
        )

    @classmethod
    @_unwrapped_inputs
    def execute(
        cls,
        script_override: str = "",
        audio_override=None,
        ref_image_batch_override=None,
        ref_video_batch_override=None,
        keyframe_batch_override=None,
        fps: str = "24",
        project_json: str = "",
        ui_action: str = "inspect",
        audio_drive: bool = False,
        length_seconds: int = 5,
        **kwargs,
    ) -> io.NodeOutput:
        """Run one studio job after the job before it finishes.

        ComfyUI queues its own prompts one at a time, but the Blocking tab's
        Regenerate asks the server directly, so it can start while a queued
        generation is still running. ``_JOB_LOCK`` holds the two apart: a
        generation that starts during a rebuild waits for it, and a rebuild that
        starts during a generation waits too. Only one job uses the models at a
        time, which is what keeps the server alive.
        """
        node_id = str(getattr(getattr(cls, "hidden", None), "unique_id", "") or "")
        action, action_target = _ui_action(ui_action)
        label = _job_alert_label(action)
        with _JOB_LOCK:
            # A failure before this run plans its film must not name the
            # previous run's project.
            _ACTIVE_PROJECTS.pop(node_id, None)
            _ACTIVE_RENDERS.pop(node_id, None)
            try:
                result = cls._execute_job(
                    script_override=script_override,
                    audio_override=audio_override,
                    ref_image_batch_override=ref_image_batch_override,
                    ref_video_batch_override=ref_video_batch_override,
                    keyframe_batch_override=keyframe_batch_override,
                    fps=fps,
                    project_json=project_json,
                    ui_action=ui_action,
                    audio_drive=audio_drive,
                    length_seconds=length_seconds,
                    **kwargs,
                )
            except Exception as error:
                # Every real failure reaches the phone, whichever early-return
                # branch it came from. A user stop stays silent.
                if label and not _interrupted() and not _is_interrupt(error):
                    _queue_ntfy_alert(
                        _job_alert_project(node_id, project_json),
                        kwargs,
                        _job_alert_target(action, action_target),
                        str(error),
                        action=action,
                    )
                raise
            if label and not _interrupted():
                project = _job_alert_project(node_id, project_json)
                if (action in ("inspect", "render", "export", "join", "shot",
                               "render_shot", "regenerate", "upscale", "dlss", "face")
                        and not (project.get("shots") or [])):
                    return result
                if action in ("inspect", "render") and not _ACTIVE_RENDERS.get(node_id):
                    # No model was connected, so the branch skipped the pass.
                    return result
                failure = (
                    _render_failure(
                        project,
                        action_target
                        if action in ("shot", "render_shot", "regenerate",
                                      "upscale", "dlss", "face") else "",
                    )
                    if action in _SHOT_RENDER_ACTIONS else None
                )
                if not failure and action in ("voice", "regenerate_voice"):
                    voice_error = _voice_alert_error(project, action_target)
                    if voice_error:
                        failure = (action_target, voice_error)
                if failure:
                    _queue_ntfy_alert(
                        project, kwargs, failure[0], failure[1], action=action,
                    )
                else:
                    _queue_ntfy_alert(
                        project, kwargs,
                        _job_alert_target(action, action_target),
                        action=action,
                    )
            return result

    @classmethod
    @_unwrapped_inputs
    def _execute_job(
        cls,
        script_override: str = "",
        audio_override=None,
        ref_image_batch_override=None,
        ref_video_batch_override=None,
        keyframe_batch_override=None,
        fps: str = "24",
        project_json: str = "",
        ui_action: str = "inspect",
        audio_drive: bool = False,
        length_seconds: int = 5,
        **kwargs,
    ) -> io.NodeOutput:
        """Plan the film, run the requested generation action, then render dirty shots.

        The References and Storyboards buttons queue the node with ``ui_action``
        set to ``references`` or ``storyboards``. Those actions flush and rebuild
        only their own assets and return without rendering shots. A normal queue
        (``inspect``) reuses the saved assets and renders every dirty shot with the
        polished character/prop references, filtered location videos, storyboard
        keyframe and per-character voice references. A ``voice:<name>`` action
        regenerates only that character's AI voice and leaves its image alone.
        """
        node_id = str(getattr(getattr(cls, "hidden", None), "unique_id", "") or "")
        # The prompt object identifies this execution, which is what makes a
        # stop cover every call this prompt makes to the node.
        _begin_run(node_id, getattr(getattr(cls, "hidden", None), "prompt", None))
        if _interrupted():
            print(
                "[FilmAuteurStudio] run cancelled; this prompt's remaining "
                "passes are skipped"
            )
            return io.NodeOutput(json.dumps([]), None)
        # Every model, the script and the reference lists are internal now: the
        # Models and Write tabs supply them, and the only outside values are the
        # five overrides. The Script tab stays as the manual prompt editor.
        prompt_text = str(kwargs.get("prompt_text") or "")
        story_beats_text = str(kwargs.get("story_beats_text") or "")
        raw_action = str(ui_action or "inspect").strip()
        action, action_target = _ui_action(raw_action)
        # One project-file read per run, shared by the write-record and asset
        # repairs: whichever needs the file parses it, and neither reads twice.
        payloads = {}
        state = _restore_written_record(
            decode_project(project_json), payloads=payloads,
        )
        stored_write = state.get("write") if isinstance(state.get("write"), dict) else {}
        stored_lists = stored_write.get("lists") if isinstance(stored_write.get("lists"), dict) else {}
        needs_media = action not in (
            "export", "join", "write", "write_script", "reset", "preview",
            "split", "find_cuts",
            # A revert only changes saved asset fields; it samples nothing.
            "asset_revert", "revert_asset",
        )
        # Only a run that can render a clip loads the control patch: reference
        # and storyboard passes use the image model alone.
        models = _resolve_studio_models(
            kwargs,
            with_controlnet=(
                action not in ("references", "storyboards")
                and not str(action).startswith("voice:")
                and _controlnet_settings(kwargs)["enable_controlnet"]
            ),
        ) if needs_media else {}
        model = models.get("model")
        image_model = models.get("image_model")
        upscale_model = models.get("upscale_model")
        location_model = models.get("location_model")
        clip = models.get("clip")
        video_vae = models.get("video_vae")
        image_vae = models.get("image_vae")
        audio_vae = models.get("audio_vae")
        controlnet_patch = models.get("controlnet_patch")
        write_result = None
        # A write whose model returned nothing leaves the project as it was.
        write_kept_previous = False
        # The Audio Drive dropdown resolves before any pass runs. Same as
        # script reads the audio the Script Mode would transcribe; Load
        # from file reads the copy the folder button stored. Passing no audio
        # means the drive is off, never an enabled drive with a missing track.
        project_root = str(state.get("project_path") or "")
        script_mode = str(kwargs.get("script_override_mode") or "off").strip().lower()
        script_audio_path = _source_file_path(
            project_root, kwargs.get("script_audio_file"),
        )
        drive_audio = _resolve_drive_audio(
            kwargs.get("audio_drive_mode"),
            legacy=bool(audio_drive),
            script_mode=script_mode,
            script_audio_path=script_audio_path,
            override_audio=audio_override,
            drive_file=kwargs.get("audio_drive_file"),
            project_path=project_root,
        )
        audio_drive = drive_audio is not None
        # The writer runs when asked, and automatically for a project that has no
        # script yet (a newly created project) unless the Script tab already has
        # a prompt to plan from.
        wants_write = action in ("write", "write_script") or (
            action in ("inspect", "render", "shot", "regenerate", "references", "storyboards")
            and not state.get("shots")
            and not str(state.get("prompt") or "").strip()
            and not prompt_text.strip()
        )
        if wants_write:
            write_settings = dict(kwargs)
            # The cache has one home: the project's own write record, filled with
            # the locked result of every completed write. The retired widget is
            # never read, only kept so the widget list stays stable.
            write_result = _run_write_stage(
                write_settings,
                script_override=str(script_override or ""),
                audio_override=audio_override,
                script_text_file=str(kwargs.get("script_text_file") or ""),
                script_audio_file=str(kwargs.get("script_audio_file") or ""),
                project_path=project_root,
            )
            if not _write_record_plans_a_film(write_result):
                # A text model that answered nothing leaves every writer output
                # blank. Planning from that record is what turned a film into a
                # single default shot with no reference lists to build from, so
                # the project keeps the screenplay it already had and the run
                # says why instead of publishing an empty film.
                write_result = None
                write_kept_previous = True
                if not (_has_written_record(state) or state.get("shots")):
                    raise RuntimeError(
                        "[FilmAuteurStudio] the writer returned no shot list, cast, "
                        "props or locations, so there is no film to plan; check the "
                        "text model in the Models tab and the writing log above"
                    )
                print(
                    "[FilmAuteurStudio] the writer returned no shot list; keeping "
                    "this project's screenplay and reference lists unchanged"
                )
        render_prompt = ""
        render_beats = ""
        if write_result is not None:
            # The locked write record is the screenplay the project owns: its
            # shot list and beat sheet are the film's script.
            prompt_value = str(write_result["shot_list"])
            beats_value = str(write_result["story_beats"])
            render_prompt = str(write_result["shot_list"])
            render_beats = str(write_result["story_beats"])
            shot_lengths = write_result["shot_lengths"]
            total_seconds = int(write_result["story_length"] or 0) or None
        else:
            # The hidden script widgets are a legacy fallback, not the
            # film's script any more: a workflow saved before a rewrite
            # still carries the replaced screenplay there, and reading it
            # first would plan that film again on the next render. The
            # locked write record is the screenplay the project owns.
            stored_screenplay = str(stored_write.get("shot_list") or "").strip()
            prompt_value = stored_screenplay or prompt_text
            beats_value = (
                str(stored_write.get("story_beats") or "").strip()
                or story_beats_text
            )
            render_prompt = stored_screenplay
            render_beats = str(stored_write.get("story_beats") or "").strip()
            shot_lengths = stored_write.get("shot_lengths")
            total_seconds = int(stored_write.get("story_length") or 0) or None
            if not str(prompt_value or "").strip():
                prompt_value = str(state.get("prompt") or "")
            if not str(beats_value or "").strip():
                beats_value = str(state.get("story_beats") or "")
            if not shot_lengths and isinstance(state.get("shots"), list):
                # A reloaded manual project has no writer list; its own clips
                # already carry the durations the timeline was built with.
                saved = [
                    float(shot.get("duration") or 0)
                    for shot in state["shots"] if isinstance(shot, dict)
                ]
                shot_lengths = [value for value in saved if value > 0] or None
        shot_lengths = _coerce_shot_lengths(shot_lengths)
        # A reload restores the project but not the prompt socket. Planning from
        # the stored text is what lets the run resume at the first clip that is
        # not finished instead of rebuilding every asset and shot.
        if not str(prompt_value or "").strip():
            prompt_value = str(state.get("prompt") or "")
        if not str(prompt_value or "").strip():
            # Projects saved before the prompt was stored still carry each
            # shot's section text, which plans the same shot lines again.
            prompt_value = _prompt_from_saved_shots(state.get("shots"))
        if not str(beats_value or "").strip():
            beats_value = str(state.get("story_beats") or "")
        render_prompt = render_prompt or prompt_value
        render_beats = render_beats or beats_value
        # A project the editor just created is empty on purpose. Its first plan
        # belongs to its own film: planning it from whatever the prompt socket
        # still carries would fill the new timeline with the previous film's
        # placeholders. Re-plan (or writing the prompt) plans the timeline and
        # clears this flag.
        fresh = bool(state.get("fresh")) and not state.get("shots")
        if write_result is not None:
            # A project the writer just filled is not empty any more: the new
            # screenplay plans its timeline on this same run.
            shots = _plan_shots(prompt_value, shot_lengths, length_seconds,
                                story_beats=beats_value, total_seconds=total_seconds)
            fresh = False
        elif fresh:
            shots = []
        else:
            shots = _plan_shots(prompt_value, shot_lengths, length_seconds,
                                story_beats=beats_value, total_seconds=total_seconds)
        # A successful write replaces the film, not only its text: the
        # previous screenplay's shots, renders, edits and generated assets
        # belong to the screenplay that produced them, so the new plan starts
        # without them. The project folder, name, tracks, grading spans and
        # view state stay.
        plan_state = (
            _state_for_new_screenplay(state)
            if write_result is not None else state
        )
        project = merge_project(
            plan_state, shots, int(fps), state.get("name") or "",
        )
        # The alert reads this object after the branch returns, so a per-shot
        # error is reported even when the last publish is skipped.
        _ACTIVE_PROJECTS[str(node_id)] = project
        # The writer's label map for this film, kept for the blocking build
        # below once the project's asset lists are assembled.
        stored_labels = (
            _normalise_subject_labels(write_result.get("subject_labels"))
            if write_result is not None
            else _project_subject_labels(state)
        )
        if fresh:
            project["fresh"] = True
        project["project_path"] = _clean_project_path(project.get("project_path"))
        if write_result is not None:
            # The written screenplay is the project's own now: the next queue
            # plans from it again instead of asking the text model to write.
            project["write"] = dict(write_result)
            # This publish tells the editor the film was replaced, not
            # re-planned from the same screenplay: it adopts this timeline
            # wholesale and drops the previous film's reference cards and
            # export link. A later merge drops the marker again.
            project["script_regenerated"] = round(time.time(), 3)
            stored_lists = write_result.get("lists") or {}
        elif isinstance(state.get("write"), dict):
            # merge_project rebuilds a fixed key set; the screenplay, its lists
            # and its shot lengths still belong to the project.
            project["write"] = state["write"]
        _register_project_root(project["project_path"])
        # Keep the plan's source text in the project the workflow and the project
        # file save, so the next session can plan the same shots again.
        if write_result is not None:
            project["prompt"] = render_prompt
            project["story_beats"] = render_beats
        elif fresh:
            # A new project has no script of its own yet.
            project["prompt"] = ""
            project["story_beats"] = ""
        else:
            if str(render_prompt or "").strip():
                project["prompt"] = render_prompt
            if str(render_beats or "").strip():
                project["story_beats"] = render_beats
        if write_result is not None:
            # The folder's own file must name the new film before the previous
            # screenplay's media is deleted: the editor's save can arrive late
            # or fail, and a file still naming the retired clips would point at
            # media that no longer exists.
            if _save_regenerated_project(project, payloads=payloads):
                # The old screenplay's files are retired with its timeline, so a
                # later run or the Project Manager cannot pick one back up. This
                # runs only after the writer produced a usable film and the file
                # that replaces it is on disk.
                _retire_previous_screenplay(node_id, project)
        assets = project.get("assets")
        if not isinstance(assets, dict):
            assets = {}
        values = _fill_missing_lists({
            # The renderer plans and reads the locked per-shot write record;
            # its shot list is the film's complete screenplay.
            "prompt": prompt_value,
            "story_beats": beats_value,
            "character_list": stored_lists.get("character_list"),
            "prop_list": stored_lists.get("prop_list"),
            "location_list": stored_lists.get("location_list"),
            # The manual face wires are gone; the face detailer anchors on the
            # generated character references instead.
            "reference_face": None,
            "face_mask": None,
            "audio_drive": bool(audio_drive),
            "drive_audio": drive_audio,
        }, _recorded_reference_lists(project))
        # Supplied batches become project assets before anything is generated,
        # so the missing-asset checks already see them and those entries are
        # never rendered.
        values["_override_assets"] = (
            _stage_override_assets(
                node_id, project, values, assets,
                ref_image_batch_override=ref_image_batch_override,
                ref_video_batch_override=ref_video_batch_override,
                keyframe_batch_override=keyframe_batch_override,
            )
            if action not in ("write", "write_script", "export", "join") else {}
        )
        if node_id:
            # A reset starts from the editor's emptied lists. Adopting the
            # assets an earlier run published, or the ones the project file
            # still names, would hand every file the wipe is about to remove
            # back to the editor, whose asset merge is additive: the thumbnails
            # would return and the first click would look like it did nothing.
            # Nothing is published here either; the reset publishes its own
            # emptied set below, once the files are gone.
            resetting = action == "reset"
            # A write just replaced the film: nothing from an earlier project
            # snapshot or project file may put the previous screenplay's
            # references, storyboards or finished clips back into it.
            if not resetting and write_result is None:
                _migrate_asset_names(assets, values)
                # A prompt carries the project as it was when it was queued, so a
                # run that starts after another one finished would otherwise drop
                # that run's assets from the bins and rebuild every file from the
                # first entry.
                _adopt_published_assets(node_id, project, values, assets)
                # The project file outlives the published map: a prompt queued from
                # an older workflow copy resumes from it instead of the first entry.
                _restore_saved_assets(state, project, values, assets, payloads=payloads)
            # A voice that is no longer selected goes with the reference.
            _discard_unused_voices(assets)
            _discard_unused_latents(
                assets, project.get("shots") or [],
                project_path=project.get("project_path") or "",
                node_id=node_id, project=project,
            )
            if not resetting:
                # A run that renders shots builds the same prompts itself a
                # moment later, and a run that generates references or
                # storyboards records them once after generating, when the new
                # labels are known. Only the other actions record them here.
                if (action not in _SHOT_RENDER_ACTIONS
                        and action not in _ASSET_GENERATION_ACTIONS
                        and action not in _TIMELINE_EDIT_ACTIONS):
                    _record_shot_prompt_previews(
                        project=project, values=values, assets=assets,
                        settings=kwargs,
                    )
                _publish_project(node_id, project)
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                )
        if action in ("write", "write_script"):
            if write_kept_previous:
                print(
                    "[FilmAuteurStudio] nothing was written; the project keeps the "
                    "screenplay and reference lists it already had"
                )
                return io.NodeOutput(json.dumps([]), None)
            print(
                "[FilmAuteurStudio] screenplay written: %d shot(s), %d character(s), "
                "%d prop(s), %d location(s); generation skipped"
                % (
                    len(project.get("shots") or []),
                    len(_list_entries(values.get("character_list"))),
                    len(_list_entries(values.get("prop_list"))),
                    len(_list_entries(values.get("location_list"))),
                )
            )
            return io.NodeOutput(json.dumps([]), None)
        if action == "preview":
            # The Shot List asks for the planned prompts of a project that was
            # already planned (or whose shot text an edit just changed). This
            # run records them before this point, so the action only publishes
            # and returns: it attaches no model and samples nothing.
            print("[FilmAuteurStudio] planned shot prompts: %d shot(s)"
                  % len(project.get("shots") or []))
            return io.NodeOutput(json.dumps([]), None)
        latent_upscale_setting = kwargs.get("latent_upscale_model", "None")
        upscale_off = latent_upscale_setting in (None, "", "None")
        print(
            "[FilmAuteurStudio] plan: %s; %d section(s); latent upscale=%s"
            % (
                project_summary(project),
                len({shot["section"] for shot in project["shots"]}),
                "off (decode at base size)" if upscale_off
                else "%s -> %.2f MP" % (latent_upscale_setting, float(kwargs.get("scale_to_megapixels") or 1.4)),
            )
        )
        voice_target = ""
        shot_target = ""
        asset_target = ""
        reset_scope = ""
        if action in ("voice", "regenerate_voice"):
            voice_target = action_target
        elif action in ("shot", "render_shot"):
            shot_target = action_target
        elif action == "regenerate":
            shot_target = action_target
        elif action in ("upscale", "dlss", "face"):
            shot_target = action_target
        elif action in ("asset", "regenerate_asset"):
            asset_target = action_target
        elif action == "reset":
            reset_scope = action_target.lower()
        generate_references = action in ("references", "generate_references")
        generate_storyboards = action in ("storyboards", "generate_storyboards")
        # Nothing to render yet. Asset actions still run below, so a new project
        # can generate references and storyboards before its first plan.
        if fresh and action in (
            "inspect", "render", "export", "shot", "render_shot", "regenerate",
            "upscale", "dlss", "face",
        ):
            print("[FilmAuteurStudio] %s has no shots yet; press Re-plan (or write "
                  "the film's prompt) to plan it" % (project.get("name") or "this project"))
            return io.NodeOutput(json.dumps([]), None)
        if (node_id
                and action in ("inspect", "render", "shot", "render_shot", "regenerate")
                and all(value is not None for value in (model, clip, video_vae, audio_vae))
                and not (generate_references or generate_storyboards)):
            if not _ensure_mode_assets(
                node_id=node_id, project=project, values=values, assets=assets,
                mode=str(kwargs.get("mode") or "reference"),
                model=model,
                image_model=image_model,
                location_model=location_model if location_model is not None else model,
                clip=clip, vae=video_vae, image_vae=image_vae,
                audio_vae=audio_vae,
                seed=int(kwargs.get("seed", 0) or 0),
                steps=int(kwargs.get("steps", 20) or 20),
                sampler_name=str(kwargs.get("sampler_name") or "euler"),
                scheduler=str(kwargs.get("scheduler") or "simple"),
                aspect_ratio=str(kwargs.get("aspect_ratio") or "21:9 (Ultrawide)"),
                megapixels=float(kwargs.get("megapixels", 0.55) or 0.55),
                settings=kwargs,
            ):
                # Publish the assets the stopped run finished even if the
                # in-generation publish was lost, so the bins and project file
                # keep every file still on disk.
                project["assets"] = assets
                _publish_project(node_id, project)
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                )
                print("[FilmAuteurStudio] asset generation cancelled before rendering")
                return io.NodeOutput(json.dumps([]), None)
        if node_id and (generate_references or generate_storyboards):
            notice = _nothing_to_generate_notice(
                "references" if generate_references else "storyboards",
                project, values,
            )
            if notice:
                # Nothing to render: say so and hand the editor the one button
                # that writes the missing lists and shot list.
                print("[FilmAuteurStudio] %s" % notice["message"])
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                    notice=notice,
                )
                return io.NodeOutput(json.dumps([]), None)
            assets_complete = False
            try:
                assets_complete = _generate_assets(
                    node_id=node_id,
                    project=project,
                    values=values,
                    assets=assets,
                    model=model,
                    image_model=image_model,
                    location_model=location_model if location_model is not None else model,
                    clip=clip,
                    vae=video_vae,
                    image_vae=image_vae,
                    audio_vae=audio_vae,
                    generate_references=generate_references,
                    generate_storyboards=generate_storyboards,
                    # The buttons fill in what is missing: assets whose prompt,
                    # settings and seed still match are reused, so a run stopped
                    # part-way resumes at the first entry it never finished.
                    force_references=False,
                    force_storyboards=False,
                    seed=int(kwargs.get("seed", 0) or 0),
                    steps=int(kwargs.get("steps", 20) or 20),
                    sampler_name=str(kwargs.get("sampler_name") or "euler"),
                    scheduler=str(kwargs.get("scheduler") or "simple"),
                    aspect_ratio=str(kwargs.get("aspect_ratio") or "21:9 (Ultrawide)"),
                    megapixels=float(kwargs.get("megapixels", 0.55) or 0.55),
                    settings=kwargs,
                )
            finally:
                project["assets"] = assets
                # Fresh references or storyboards change which labels the shot
                # prompts carry, so the planned text is rebuilt here too.
                _record_shot_prompt_previews(
                    project=project, values=values, assets=assets,
                    settings=kwargs,
                )
                _publish_project(node_id, project)
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                )
            if not assets_complete:
                print("[FilmAuteurStudio] %s generation cancelled; finished assets kept" % action)
                return io.NodeOutput(json.dumps([]), None)
            print("[FilmAuteurStudio] %s generation finished; shot render skipped" % action)
            return io.NodeOutput(json.dumps([]), None)
        if node_id and action == "reset":
            # The editor's Reset button: wipe one asset set and every file
            # behind it, so the next Generate run renders a fresh batch
            # instead of reusing whatever earlier runs left in storage.
            try:
                removed = _reset_generated_assets(
                    node_id=node_id, project=project, assets=assets,
                    scope=reset_scope or "references",
                )
            finally:
                project["assets"] = assets
                # A wiped set no longer cites its labels, so the planned prompt
                # is rebuilt from what is left.
                _record_shot_prompt_previews(
                    project=project, values=values, assets=assets,
                    settings=kwargs,
                )
                _publish_project(node_id, project)
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                )
            print(
                "[FilmAuteurStudio] reset %s: %d file(s) removed"
                % (reset_scope or "references", removed)
            )
            return io.NodeOutput(json.dumps([]), None)
        if node_id and action in ("asset_edit", "edit_asset"):
            # The pencil on a character or prop card: redraw that one picture
            # from itself and the instruction, then publish the same card.
            try:
                _edit_asset(
                    node_id=node_id, project=project, values=values, assets=assets,
                    target=action_target, model=model,
                    image_model=image_model,
                    clip=clip, vae=video_vae, image_vae=image_vae,
                    settings=kwargs,
                )
            finally:
                project["assets"] = assets
                _publish_project(node_id, project)
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                )
            print("[FilmAuteurStudio] asset edit finished; shot render skipped")
            return io.NodeOutput(json.dumps([]), None)
        if node_id and action in ("asset_revert", "revert_asset"):
            # The Revert control: put the card back on the picture the edit
            # saved beside its own, so a bad edit never destroys the original.
            try:
                _revert_asset(
                    project=project, values=values, assets=assets,
                    target=action_target,
                )
            finally:
                project["assets"] = assets
                _publish_project(node_id, project)
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                )
            print("[FilmAuteurStudio] asset undo finished; shot render skipped")
            return io.NodeOutput(json.dumps([]), None)
        if node_id and action in ("asset", "regenerate_asset"):
            try:
                _regenerate_asset(
                    node_id=node_id, project=project, values=values, assets=assets,
                    target=asset_target, model=model,
                    image_model=image_model,
                    location_model=location_model if location_model is not None else model,
                    clip=clip, vae=video_vae, image_vae=image_vae,
                    audio_vae=audio_vae,
                    seed=int(kwargs.get("seed", 0) or 0),
                    steps=int(kwargs.get("steps", 20) or 20),
                    sampler_name=str(kwargs.get("sampler_name") or "euler"),
                    scheduler=str(kwargs.get("scheduler") or "simple"),
                    aspect_ratio=str(kwargs.get("aspect_ratio") or "21:9 (Ultrawide)"),
                    megapixels=float(kwargs.get("megapixels", 0.55) or 0.55),
                    settings=kwargs,
                )
            finally:
                project["assets"] = assets
                _publish_project(node_id, project)
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                )
            print("[FilmAuteurStudio] asset regeneration finished; shot render skipped")
            return io.NodeOutput(json.dumps([]), None)
        if node_id and action in ("voice", "regenerate_voice"):
            try:
                _regenerate_character_voice(
                    node_id=node_id, project=project, values=values, assets=assets,
                    target=voice_target, model=model, clip=clip, vae=video_vae,
                    audio_vae=audio_vae,
                    seed=int(kwargs.get("seed", 0) or 0),
                    steps=int(kwargs.get("steps", 20) or 20),
                    sampler_name=str(kwargs.get("sampler_name") or "euler"),
                    scheduler=str(kwargs.get("scheduler") or "simple"),
                )
            finally:
                project["assets"] = assets
                _publish_project(node_id, project)
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                )
            print("[FilmAuteurStudio] voice generation finished; shot render skipped")
            return io.NodeOutput(json.dumps([]), None)
        if node_id and action in _TIMELINE_EDIT_ACTIONS:
            timeline_target = str(action_target or "").strip()
            at_seconds = 0.0
            if action == "split":
                timeline_target, _separator, at_text = timeline_target.rpartition(":")
                try:
                    at_seconds = float(at_text)
                except (TypeError, ValueError):
                    raise RuntimeError(
                        "the scissors needs the playhead's seconds on the shot"
                    )
            try:
                if action == "split":
                    left, right = _split_shot_in_project(
                        project, timeline_target, at_seconds,
                    )
                    print(
                        "[FilmAuteurStudio] shot %s cut into %s and %s at %.3f s"
                        % (timeline_target, left.get("id"), right.get("id"), at_seconds)
                    )
                elif timeline_target.lower() in ("", "all", "*"):
                    results, failures = _find_all_shot_cuts(project, fps)
                    total = sum(len(times) for _shot_id, times in results)
                    print(
                        "[FilmAuteurStudio] scanned %d rendered clip(s) across "
                        "the timeline: %d hard cut(s)"
                        % (len(results), total)
                    )
                    for failed_id, message in failures:
                        print(
                            "[FilmAuteurStudio] could not scan %s for hard cuts: %s"
                            % (failed_id, message)
                        )
                    notice = (
                        "Find cuts scanned %d clip(s) and found %d cut(s)."
                        % (len(results), total)
                    )
                    if failures:
                        names = ", ".join(
                            failed_id for failed_id, _message in failures[:3]
                        )
                        if len(failures) > 3:
                            names += ", ..."
                        notice += (
                            " %d clip(s) could not be scanned: %s"
                            % (len(failures), names)
                        )
                    project["find_cuts_notice"] = notice
                else:
                    cuts = _find_shot_cuts(project, timeline_target, fps)
                    print(
                        "[FilmAuteurStudio] shot %s cut at %d hard cut(s): %s"
                        % (timeline_target, len(cuts),
                           ", ".join("%.2f s" % value for value in cuts) or "none")
                    )
            finally:
                _publish_project(node_id, project)
            return io.NodeOutput(json.dumps([]), None)
        if node_id and action in ("upscale", "dlss", "face"):
            render_settings = dict(kwargs)
            render_settings["fps"] = fps
            try:
                _postprocess_shot(
                    node_id=node_id, project=project, shot_id=shot_target,
                    settings=render_settings, kind=action,
                    model=model, vae=video_vae, clip=clip,
                    reference_face=values.get("reference_face"),
                    face_mask=values.get("face_mask"),
                )
            finally:
                project["assets"] = assets
                _publish_project(node_id, project)
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                )
            print("[FilmAuteurStudio] %s finished: %s" % (action, shot_target))
            return io.NodeOutput(
                json.dumps([]), _project_audio(project.get("shots") or [], fps),
            )
        if node_id and action in ("shot", "render_shot", "regenerate"):
            render_settings = dict(kwargs)
            render_settings["fps"] = fps
            render_settings["audio_drive"] = bool(audio_drive)
            render_settings["drive_audio"] = drive_audio
            try:
                _render_single_shot(
                    node_id=node_id, project=project, values=values, assets=assets,
                    shot_id=shot_target,
                    model=model, upscale_model=upscale_model, clip=clip, vae=video_vae,
                    audio_vae=audio_vae, settings=render_settings,
                    force_full=action == "regenerate",
                    controlnet_patch=controlnet_patch,
                )
            finally:
                project["assets"] = assets
                _publish_project(node_id, project)
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                )
            print("[FilmAuteurStudio] single-shot render finished: %s" % shot_target)
            return io.NodeOutput(
                json.dumps([]), _project_audio(project.get("shots") or [], fps),
            )
        if node_id and action in ("export", "join"):
            export_settings = dict(kwargs)
            export_settings["fps"] = fps
            try:
                export_asset = _export_project(
                    node_id=node_id, project=project, assets=assets,
                    settings=export_settings,
                )
            finally:
                project["assets"] = assets
                _publish_project(node_id, project)
                _publish_references(
                    node_id, values, assets=assets,
                    keyframes=assets.get("storyboards") or [],
                    project_root=project.get("project_path") or "",
                    prompt_links=True,
                )
            _publish_export(node_id, export_asset)
            print("[FilmAuteurStudio] export finished: %s" % export_asset["file"])
            return io.NodeOutput(
                json.dumps([]), _project_audio(project.get("shots") or [], fps),
            )
        if action not in ("inspect", "render"):
            # Everything else this node can do has its own branch above.
            # Falling through here would spend a whole-film render on a command
            # this version does not know, so name the action that arrived.
            raise ValueError(
                "[FilmAuteurStudio] unknown action: %r" % raw_action
            )
        # Queue all is the only render run that stages a shot. With Enable
        # ControlNet on it fills the shots that have no setup yet, so every
        # shot has a scene for its ControlNet pass; a shot that already has a
        # setup keeps it. A write never plans blocking: the Blocking tab and
        # this queue build it.
        blocking_targets = _queue_blocking_targets(
            action, kwargs, project.get("shots") or [], stored_labels,
        )
        if blocking_targets:
            # The props the writer kept carry their picked stand-in into the
            # new plan, so a queue never re-guesses a shape the director
            # already chose in the Assets tab.
            values["prop_stand_ins"] = (
                dict(project.get("prop_stand_ins"))
                if isinstance(project.get("prop_stand_ins"), dict) else {}
            )
            _ensure_shot_blocking(
                blocking_targets, values, stored_labels,
                _blocking_llm_settings(kwargs),
                story_beats=values.get("story_beats"),
                # Cancel ends this build between shots instead of finishing
                # every missing setup before the queue stops.
                cancelled=_interrupted,
            )
        segments = ""
        if node_id and all(value is not None for value in (model, clip, video_vae, audio_vae)):
            render_settings = dict(kwargs)
            render_settings["fps"] = fps
            render_settings["audio_drive"] = bool(audio_drive)
            render_settings["drive_audio"] = drive_audio
            _ACTIVE_RENDERS[node_id] = True
            segments = _render_shots(
                node_id=node_id, project=project, values=values, assets=assets,
                model=model, upscale_model=upscale_model,
                clip=clip, vae=video_vae, audio_vae=audio_vae, settings=render_settings,
                controlnet_patch=controlnet_patch,
            )
        else:
            print("[FilmAuteurStudio] shot render skipped: connect model, clip, video_vae and audio_vae")
        return io.NodeOutput(
            segments, _project_audio(project.get("shots") or [], fps),
        )



def _ntfy_endpoint(topic):
    """The ntfy URL for one topic, or "" when the topic is off or unsafe.

    The topic is a URL path segment, not a server address: accepting a full URL
    would let a shared project point the node at any host. Keep it to the
    characters ntfy accepts and the send always goes to NTFY_SERVER.
    """
    text = str(topic or "").strip()
    if not NTFY_TOPIC_PATTERN.fullmatch(text):
        return ""
    return "%s/%s" % (NTFY_SERVER, text)


def _project_alert_name(project):
    """The film name a phone alert shows."""
    project = project if isinstance(project, dict) else {}
    name = str(project.get("name") or "").strip()
    if not name:
        path = str(project.get("project_path") or "").strip()
        name = os.path.basename(path.rstrip("/\\")) if path else ""
    return name or "Untitled film"


def _render_alert_message(project, shot_id=""):
    """The short body a finished render sends to the phone."""
    name = _project_alert_name(project)
    target = str(shot_id or "").strip()
    if target:
        return "%s: %s ready." % (name, target)
    shots = project.get("shots") if isinstance(project, dict) else None
    count = len(shots) if isinstance(shots, list) else 0
    return "%s: %d shot%s ready." % (name, count, "" if count == 1 else "s")


def _render_failure(project, shot_id=""):
    """The first failed shot and its error, or None when the run has no failure."""
    shots = project.get("shots") if isinstance(project, dict) else None
    failures = []
    for shot in shots if isinstance(shots, list) else []:
        if not isinstance(shot, dict) or shot.get("status") != "error":
            continue
        if shot_id and str(shot.get("id") or "") != str(shot_id):
            continue
        failures.append((
            str(shot.get("id") or "?"),
            str(shot.get("error") or "unknown error"),
        ))
    if not failures:
        return None
    first_id, first_error = failures[0]
    if len(failures) > 1:
        first_error = "%s (%d shots failed)" % (first_error, len(failures))
    return first_id, first_error


def _render_failure_message(project, error, shot_id=""):
    """The short body a failed render sends to the phone."""
    name = _project_alert_name(project)
    detail = " ".join(str(error or "unknown error").split())
    if len(detail) > 300:
        detail = detail[:297] + "..."
    target = str(shot_id or "").strip()
    if target:
        label = target if target.lower().startswith("shot") else "shot %s" % target
        return "%s: %s failed. %s" % (name, label, detail)
    return "%s: render failed. %s" % (name, detail)


#: The short name each finished studio job shows in a phone alert. An action
#: missing here is deliberately silent (reset, preview and timeline edits).
_JOB_ALERT_LABELS = {
    "inspect": "Render",
    "render": "Render",
    "shot": "Shot render",
    "render_shot": "Shot render",
    "regenerate": "Shot re-render",
    "upscale": "Upscale",
    "dlss": "DLSS",
    "face": "Face Detailer",
    "export": "Export",
    "join": "Export",
    "references": "References",
    "generate_references": "References",
    "storyboards": "Storyboards",
    "generate_storyboards": "Storyboards",
    "asset": "Asset render",
    "regenerate_asset": "Asset render",
    "asset_edit": "Asset edit",
    "edit_asset": "Asset edit",
    "asset_revert": "Asset revert",
    "revert_asset": "Asset revert",
    "voice": "Voice",
    "regenerate_voice": "Voice",
    "write": "Screenplay",
    "write_script": "Screenplay",
    "blocking": "Blocking",
}


def _job_alert_label(action):
    """The short job name a phone alert shows, or "" when the job is silent."""
    return _JOB_ALERT_LABELS.get(str(action or "").strip().lower(), "")


def _job_alert_target(action, target):
    """The asset or shot name to add to an alert, when the action carries one."""
    action = str(action or "").strip().lower()
    target = str(target or "").strip()
    if action in ("asset_edit", "edit_asset", "asset_revert", "revert_asset"):
        try:
            payload = json.loads(target)
        except (TypeError, ValueError):
            return ""
        if isinstance(payload, dict):
            return str(payload.get("name") or "").strip()
        return ""
    if action in ("asset", "regenerate_asset"):
        _key, _separator, name = target.partition(":")
        return name.strip()
    if action in ("shot", "render_shot", "regenerate", "upscale", "dlss", "face",
                  "voice", "regenerate_voice"):
        return target
    return ""


def _job_alert_project(node_id, project_json):
    """The project to name in an alert, after a run or when it fails."""
    for source in (_ACTIVE_PROJECTS, _PROJECTS):
        project = source.get(str(node_id or ""))
        if isinstance(project, dict):
            return project
    try:
        project = decode_project(project_json)
    except Exception:
        project = {}
    return project if isinstance(project, dict) else {}


def _voice_alert_error(project, target):
    """A voice job can record its failure on the asset instead of raising."""
    assets = project.get("assets") if isinstance(project, dict) else None
    characters = assets.get("character_list") if isinstance(assets, dict) else None
    for asset in characters if isinstance(characters, list) else []:
        if not isinstance(asset, dict):
            continue
        if str(asset.get("name") or "") != str(target or ""):
            continue
        return str(asset.get("voice_error") or "").strip()
    return ""


def _job_success_message(project, label, target=""):
    name = _project_alert_name(project)
    target = str(target or "").strip()
    if target:
        return "%s: %s finished for %s." % (name, label, target)
    return "%s: %s finished." % (name, label)


def _job_failure_message(project, label, error, target=""):
    name = _project_alert_name(project)
    detail = " ".join(str(error or "unknown error").split())
    if len(detail) > 300:
        detail = detail[:297] + "..."
    target = str(target or "").strip()
    if target:
        return "%s: %s failed for %s. %s" % (name, label, target, detail)
    return "%s: %s failed. %s" % (name, label, detail)


def _send_ntfy_alert(topic, message, title="Render finished"):
    """Post one alert with a short timeout. A failure never reaches the render."""
    endpoint = _ntfy_endpoint(topic)
    if not endpoint:
        return False
    try:
        request = urllib.request.Request(
            endpoint,
            data=str(message or "").encode("utf-8"),
            headers={
                "Title": str(title or "Render finished"),
                "Content-Type": "text/plain; charset=utf-8",
            },
            method="POST",
        )
        with urllib.request.urlopen(
                request, timeout=NTFY_TIMEOUT_SECONDS) as response:
            response.read(1)
        return True
    except Exception as error:
        # Keep the topic out of the log: it is the secret that gets messages in.
        print("[FilmAuteurStudio] ntfy alert failed: %s" % type(error).__name__)
        return False


def _queue_ntfy_alert(project, settings, shot_id="", error="", action="render"):
    """Send one alert on a daemon thread, so a slow network never holds the queue."""
    settings = settings if isinstance(settings, dict) else {}
    topic = str(settings.get("ntfy_topic") or "").strip()
    if not topic:
        return False
    if not _ntfy_endpoint(topic):
        print(
            "[FilmAuteurStudio] ntfy topic must use only letters, numbers, "
            "underscores and hyphens; job alert skipped"
        )
        return False
    label = _job_alert_label(action) or "Render"
    if error:
        title = "%s failed" % label
        if action in _SHOT_RENDER_ACTIONS:
            message = _render_failure_message(project, error, shot_id)
        else:
            message = _job_failure_message(project, label, error, shot_id)
    else:
        title = "%s finished" % label
        if action in ("inspect", "render"):
            message = _render_alert_message(project, shot_id)
        else:
            message = _job_success_message(project, label, shot_id)
    try:
        thread = threading.Thread(
            target=_send_ntfy_alert,
            args=(topic, message, title),
            daemon=True,
            name="film-auteur-ntfy",
        )
        thread.start()
    except Exception as failure:
        print("[FilmAuteurStudio] ntfy alert could not start: %s" % type(failure).__name__)
        return False
    print("[FilmAuteurStudio] ntfy alert queued")
    return True


def _publish_project(node_id, project):
    _PROJECTS[node_id] = project
    _register_project_root(project.get("project_path"))
    _attach_shot_thumbnails(project.get("shots"))
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(
            "film_auteur_studio.project",
            {"node_id": node_id, "project": project},
        )
    except Exception as error:  # never fail a queue because the UI is not listening
        print("[FilmAuteurStudio] could not publish the project: %s" % error)


def _adopt_published_assets(node_id, project, values, assets):
    """Keep the assets this node already published when a prompt starts with an older snapshot.

    A prompt carries the project as it was when it was queued. A run that starts
    after another one finished (a duplicate queued run, or a prompt queued
    before the assets existed) would otherwise drop those assets from the bins
    and rebuild every file from the first entry, even though every file is still
    on disk. Only assets whose files are still in storage are adopted, and only
    for an identity the current inputs still ask for; a changed prompt keeps its
    different hash, so it is regenerated as usual.
    """
    previous = _PROJECTS.get(node_id)
    if not isinstance(previous, dict) or previous is project:
        return
    # Another workflow can reuse this node id. Assets only belong to this
    # project when both snapshots point at the same project folder.
    if (_clean_project_path(previous.get("project_path"))
            != _clean_project_path(project.get("project_path"))):
        return
    _adopt_asset_lists(previous, project, values, assets)


def _adopt_asset_lists(previous, project, values, assets):
    """Fill the asset lists with the finished files an older snapshot still names."""
    previous_assets = previous.get("assets") if isinstance(previous, dict) else None
    if not isinstance(previous_assets, dict):
        return
    shots = [
        shot for shot in (project.get("shots") or [])
        if isinstance(shot, dict)
    ]
    wanted = {
        key: [entry["name"] for entry in _list_entries(values.get(key))]
        for key in ("character_list", "prop_list")
    }
    wanted["location_list"] = [
        _entry_asset_identity("location_list", entry)
        for entry in _location_plate_entries(
            _list_entries(values.get("location_list")), shots,
            _storyboard_scene_times(shots),
        )
    ]
    wanted["storyboards"] = [
        str(shot.get("id") or "")
        for shot in shots
    ]
    for key, identities in wanted.items():
        earlier = previous_assets.get(key)
        if not isinstance(earlier, list):
            continue
        existing = assets.get(key)
        current = list(existing) if isinstance(existing, list) else []
        have = {
            _asset_identity(key, asset)
            for asset in current
            if isinstance(asset, dict)
        }
        order = {identity: index for index, identity in enumerate(identities)}
        adopted = []
        for asset in earlier:
            if not isinstance(asset, dict):
                continue
            identity = _asset_identity(key, asset)
            if not identity or identity in have or identity not in order:
                continue
            if not _asset_exists(asset):
                continue
            adopted.append(asset)
            have.add(identity)
        if not adopted:
            continue
        current.extend(adopted)

        def position(asset):
            return order.get(_asset_identity(key, asset), len(order))

        current.sort(key=position)
        assets[key] = current
    project["assets"] = assets


#: The fields that say a clip is finished, and nothing that defines what the
#: clip is. The renderer's digest reads the shot's text and its planned length,
#: and the pass seed comes from the plan, so adopting ``base_duration``,
#: ``source_duration``, the trims or ``seed`` would hand the digest the old
#: values back and keep a clip the plan no longer asks for. Those stay with the
#: planned shot; only the finished file's own record is restored.
_SAVED_SHOT_STATE_FIELDS = (
    "status", "segment", "segment_url", "thumb", "thumb_image", "frame", "hash",
    "audio_file", "audio_url", "audio_samples", "audio_sample_rate", "audio_attempt",
)


def _adopt_saved_shot_state(saved, project):
    """Restore the render state of shots the older workflow copy lists empty."""
    saved_shots = {
        str(shot.get("id")): shot
        for shot in (saved.get("shots") or [])
        if isinstance(shot, dict) and shot.get("id")
    }
    if not saved_shots:
        return
    for shot in project.get("shots") or []:
        if not isinstance(shot, dict):
            continue
        earlier = saved_shots.get(str(shot.get("id") or ""))
        if not earlier or earlier.get("status") != "rendered":
            continue
        if not _asset_exists({"file": earlier.get("segment")}):
            continue
        if shot.get("status") == "rendered":
            continue
        for field in _SAVED_SHOT_STATE_FIELDS:
            if field in earlier:
                shot[field] = earlier[field]


def _different_written_films(left, right):
    """True when two project states carry different locked screenplays.

    A project file belongs to the film it was saved with. A workflow that
    has just written a new screenplay is a different film even when it
    points at the same folder, so the old file's references, storyboards
    and finished clips must not be grafted onto it before the new file is
    saved. A project without a locked record cannot be compared this way,
    so the existing repair behavior stays for those files.
    """
    if not (_has_written_record(left) and _has_written_record(right)):
        return False

    def differs(record, other, key):
        # A field missing from one record is what the file repairs, not
        # evidence of another film: an older copy may simply not carry the
        # list or the shot list the durable file still holds.
        if key not in record or key not in other:
            return False
        return (
            json.dumps(record.get(key), sort_keys=True, default=str)
            != json.dumps(other.get(key), sort_keys=True, default=str)
        )

    write = left.get("write")
    saved_write = right.get("write")
    for key in (
        "script", "shot_list", "story_beats", "story_length",
        "shot_count", "shot_lengths", "stored_generation",
    ):
        if differs(write, saved_write, key):
            return True
    write_lists = write.get("lists")
    saved_lists = saved_write.get("lists")
    if isinstance(write_lists, dict) and isinstance(saved_lists, dict):
        for key in (
            "character_list", "prop_list", "location_list",
            "color_palette", "asset_list",
        ):
            if differs(write_lists, saved_lists, key):
                return True
    return False


def _restore_saved_assets(state, project, values, assets, payloads=None):
    """Pick the finished references, storyboards and clips back up from the project file.

    The workflow holds a copy of the project, and the published project map only
    lives as long as ComfyUI does. A prompt queued from a workflow saved before
    a run, or after a restart, therefore carries a copy without the assets the
    project folder already finished. The project file is the durable record, so
    the missing entries are adopted from it the same way a publish is: by the
    identity the current inputs ask for, and only while the file still exists.
    """
    if not isinstance(state, dict) or not isinstance(project, dict):
        return
    if not _needs_saved_assets(project, values, assets):
        return
    path = _clean_project_path(
        state.get("project_path") or project.get("project_path")
    )
    if not path:
        return
    payload = _saved_project_payload(
        path, payloads if isinstance(payloads, dict) else {},
    )
    if not isinstance(payload, dict):
        return
    saved = payload.get("project")
    if not isinstance(saved, dict):
        return
    # The file belongs to the film it was saved with. A workflow that has
    # just written a new screenplay points at the same folder but is a
    # different film, so the old file's assets and finished shots must not
    # be grafted onto it before the new file is saved.
    if _different_written_films(project, saved):
        return
    _adopt_asset_lists(saved, project, values, assets)
    _adopt_saved_shot_state(saved, project)


def _publish_export(node_id, asset):
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(
            "film_auteur_studio.export",
            {"node_id": node_id, "asset": asset},
        )
    except Exception as error:
        print("[FilmAuteurStudio] could not publish the export: %s" % error)


def _publish_blocking_job(state, node_id=""):
    """Name the blocking rebuild's place in the job order for the corner pill.

    ``waiting`` means a prompt holds the job lock and the rebuild is next;
    ``running`` means the rebuild holds the lock and a queued prompt waits
    behind it; ``idle`` means no rebuild is in the job.
    """
    try:
        from server import PromptServer
    except Exception:
        return
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return
    try:
        instance.send_sync(
            "film_auteur_studio.blocking_job",
            {"node_id": str(node_id or ""), "state": str(state or "idle")},
        )
    except Exception as error:
        print("[FilmAuteurStudio] could not publish the blocking job: %s" % error)


def _publish_asset_progress(node_id, asset):
    """Name the one asset a generation run is building right now.

    The corner ring follows the whole prompt, but the reference cards need to
    know which of them is being drawn so they can show their own bar. ``asset``
    is ``None`` when the run stops building, which clears that bar.
    """
    try:
        from server import PromptServer
    except Exception:
        # Unit tests and headless imports have no ComfyUI server to update.
        return
    try:
        PromptServer.instance.send_sync(
            "film_auteur_studio.asset_progress",
            {"node_id": node_id, "asset": asset},
        )
    except Exception as error:
        print("[FilmAuteurStudio] could not publish asset progress: %s" % error)


#: One studio job at a time. ComfyUI runs its prompts one at a time, but the
#: Blocking tab's Generate Camera Setups asks the server directly, so it can start while a
#: queued generation is running. Both drive the same models, and a model asked
#: for two jobs at once can crash the server. Every job takes this lock, so a
#: job that starts during another one waits for it to finish.
_JOB_LOCK = threading.Lock()

#: The Blocking tab's Generate Camera Setups is one job outside ComfyUI's prompt queue, so
#: ComfyUI's own stop cannot reach it between shots. The tab's Cancel button
#: sets this flag and the rebuild checks it before each shot.
_BLOCKING_CANCEL = threading.Event()

#: Records for stopping this node's runs. ComfyUI's interrupt is one flag that is
#: cleared at the start of every prompt and only reaches the call it landed in,
#: so the node keeps the stop itself.
_CANCEL_LOCK = threading.Lock()
#: A stop only describes the prompt it was clicked on; a later run is a new
#: request, so a stale record is forgotten instead of blocking runs forever.
_CANCEL_TTL = 300.0
#: The run currently executing. ComfyUI runs one prompt at a time, so the last
#: run to start is the one whose stop checks apply.
_ACTIVE_RUN = {"node_id": "", "prompt_key": 0, "prompt": None}
#: Prompt executions this node was stopped in. An interrupt only covers the call
#: it landed in, so the stop is kept for the prompt itself: anything else the
#: prompt still runs for this node returns without generating anything.
_STOPPED_PROMPTS: dict[int, tuple[float, object]] = {}


def _begin_run(node_id, prompt=None):
    """Name the run that is starting, so a stop can be aimed at it."""
    _ACTIVE_RUN["node_id"] = str(node_id or "")
    _ACTIVE_RUN["prompt_key"] = id(prompt) if prompt is not None else 0
    # Holding the prompt keeps its id from being reused by the next one while
    # a record still names it.
    _ACTIVE_RUN["prompt"] = prompt


def _stop_current_prompt():
    """Stop every remaining call this prompt makes to this node."""
    key = _ACTIVE_RUN.get("prompt_key") or 0
    prompt = _ACTIVE_RUN.get("prompt")
    if not key or prompt is None:
        return
    stamp = time.monotonic()
    with _CANCEL_LOCK:
        _STOPPED_PROMPTS[key] = (stamp, prompt)
        for stale, (placed, _kept) in list(_STOPPED_PROMPTS.items()):
            if stamp - placed > _CANCEL_TTL:
                del _STOPPED_PROMPTS[stale]


def _prompt_stopped():
    """True when the prompt being executed was cancelled."""
    key = _ACTIVE_RUN.get("prompt_key") or 0
    if not key:
        return False
    stamp = time.monotonic()
    with _CANCEL_LOCK:
        entry = _STOPPED_PROMPTS.get(key)
    return entry is not None and stamp - entry[0] <= _CANCEL_TTL


def _comfy_interrupted():
    try:
        import comfy.model_management
        return bool(comfy.model_management.processing_interrupted())
    except Exception:
        return False


def _interrupted():
    """True when this run must stop.

    ComfyUI's interrupt ends the call it lands in. The prompt record carries the
    stop to the rest of the prompt, including the extra calls ComfyUI makes for
    every element of a list input.
    """
    if _prompt_stopped():
        return True
    if _comfy_interrupted():
        # Whoever consumed the flag (a sampler raising, usually) has already
        # stopped this call; the rest of the prompt needs the record.
        _stop_current_prompt()
        return True
    return False


def _is_interrupt(error):
    """True when an exception is ComfyUI's cooperative cancel, not a render failure."""
    try:
        import comfy.model_management
        interrupt_type = getattr(comfy.model_management, "InterruptProcessingException", None)
        return isinstance(interrupt_type, type) and isinstance(error, interrupt_type)
    except Exception:
        return False


def _hash_text(text):
    return hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()[:20]


def _safe_component(text, fallback="asset"):
    cleaned = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in str(text or "")
    )
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned[:60] or fallback


def _clean_project_path(project_path):
    """Normalize a user-selected folder without requiring it to exist yet."""
    raw = str(project_path or "").strip().strip('"\'')
    if not raw:
        return ""
    return os.path.abspath(os.path.expanduser(raw))


def _project_root(project_path=""):
    """Return the selected project folder, creating it when one is set."""
    root = _clean_project_path(project_path)
    if not root:
        return ""
    try:
        os.makedirs(root, exist_ok=True)
    except OSError as error:
        raise RuntimeError("cannot create project_path %s: %s" % (root, error)) from error
    if not os.path.isdir(root):
        raise RuntimeError("project_path is not a folder: %s" % root)
    return root


def _register_project_root(project_path):
    root = _clean_project_path(project_path)
    if root:
        _PROJECT_ROOTS.add(os.path.normcase(os.path.realpath(root)))


def _output_paths(node_id, category, project_path="", create=True):
    """Resolve one media category under the selected folder or ComfyUI output.

    The second return value is the legacy ComfyUI subfolder. It is empty for a
    selected project folder, whose files are addressed by absolute path.
    """
    root = _project_root(project_path)
    if root:
        relative = _PROJECT_SUBDIRS.get(category)
        if not relative:
            relative = "images/%s" % _safe_component(category, "assets")
        directory = os.path.join(root, *relative.split("/"))
        if create:
            os.makedirs(directory, exist_ok=True)
        return directory, ""
    import folder_paths
    subfolder = "film_auteur_studio/%s/%s" % (
        _safe_component(node_id, "node"), _safe_component(category, "assets"),
    )
    directory = os.path.join(folder_paths.get_output_directory(), *subfolder.split("/"))
    if create:
        os.makedirs(directory, exist_ok=True)
    return directory, subfolder


def _asset_url(filename, subfolder):
    """ComfyUI's legacy /view URL, used for the default output tree."""
    return "/view?filename=%s&subfolder=%s&type=output" % (
        quote(str(filename)), quote(str(subfolder), safe="/"),
    )


def _project_asset_url(path):
    """Serve a selected-folder asset through the local, root-checked route."""
    return "/film_auteur_studio/file?path=%s" % quote(os.path.abspath(path), safe="")


def _asset_version(path):
    """A file's mtime and size, as a short token for its URL.

    Regeneration overwrites an asset under its old filename, so an unchanged
    URL lets the browser keep the picture it already decoded and the card,
    the bin and the lightbox show the previous image. The token changes with
    every rewrite, so the new picture is fetched instead.
    """
    try:
        info = os.stat(path)
    except OSError:
        return ""
    return "%d-%d" % (info.st_mtime_ns, info.st_size)


def _versioned_asset_url(url, path):
    """Put the file version in an asset URL, so a rewrite cannot be cached."""
    version = _asset_version(path)
    if not url or not version:
        return url
    return "%s%srev=%s" % (url, "&" if "?" in url else "?", version)


def _asset_record(directory, filename, subfolder):
    """Build the file/url pair for either storage mode."""
    path = os.path.join(directory, filename)
    if subfolder:
        return {
            "file": "%s/%s" % (subfolder, filename),
            "url": _versioned_asset_url(_asset_url(filename, subfolder), path),
        }
    return {
        "file": path,
        "url": _versioned_asset_url(_project_asset_url(path), path),
    }


def _latent_asset_url(asset_file, path):
    """The served URL for a saved latent, legacy or project-addressed."""
    raw = str(asset_file or "").replace("\\", "/").strip("/")
    if raw and not os.path.isabs(raw):
        directory, filename = os.path.split(raw)
        return _versioned_asset_url(_asset_url(filename, directory), path)
    return _versioned_asset_url(_project_asset_url(path), path)


def _asset_path(asset):
    raw = str(asset.get("file") or "").strip()
    if not raw:
        return ""
    if os.path.isabs(raw):
        return os.path.normpath(raw)
    relative = raw.replace("\\", "/").strip("/")
    try:
        import folder_paths
        return os.path.join(folder_paths.get_output_directory(), *relative.split("/"))
    except Exception:
        return ""


def _remove_created_files(paths):
    """Delete only files that this generation run newly created."""
    for path in sorted(paths, reverse=True):
        try:
            if os.path.isfile(path):
                os.remove(path)
        except OSError as error:
            print("[FilmAuteurStudio] could not remove unfinished output %s: %s" % (path, error))


class _AssetFileTracker:
    """Track files written by one generation and back up overwritten files.

    Reused cache assets never reach a save helper, so they are neither backed up
    nor deleted. Files that already exist before a save are snapshotted so an
    aborted generation can restore their previous contents as well as their
    asset metadata.
    """

    def __init__(self):
        self.created = set()
        self._backup_dir = ""
        self._backups = {}

    def prepare(self, paths):
        """Snapshot any path that is about to be overwritten."""
        import shutil
        import tempfile

        for path in paths:
            path = os.path.abspath(path)
            if path in self.created or not os.path.isfile(path) or path in self._backups:
                continue
            if not self._backup_dir:
                self._backup_dir = tempfile.mkdtemp(prefix="film_auteur_studio_assets_")
            backup_path = os.path.join(
                self._backup_dir,
                "%04d_%s" % (len(self._backups), os.path.basename(path)),
            )
            shutil.copy2(path, backup_path)
            self._backups[path] = backup_path

    def add(self, path):
        self.created.add(os.path.abspath(path))

    def absorb(self, other):
        """Copy another tracker's created and backup files into this tracker."""
        if other is self:
            return
        import shutil
        import tempfile

        if other._backups:
            if not self._backup_dir:
                self._backup_dir = tempfile.mkdtemp(prefix="film_auteur_studio_assets_")
            for path, backup_path in list(other._backups.items()):
                if path in self._backups:
                    continue
                target = os.path.join(
                    self._backup_dir,
                    "%04d_%s" % (len(self._backups), os.path.basename(path)),
                )
                shutil.copy2(backup_path, target)
                self._backups[path] = target
        self.created.update(other.created)

    def _discard_backups(self):
        if not self._backup_dir:
            return
        import shutil

        shutil.rmtree(self._backup_dir, ignore_errors=True)
        self._backup_dir = ""
        self._backups.clear()

    def rollback(self):
        _remove_created_files(self.created)
        import shutil

        for path, backup_path in list(self._backups.items()):
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                shutil.copy2(backup_path, path)
            except OSError as error:
                print("[FilmAuteurStudio] could not restore previous output %s: %s" % (path, error))
        self._discard_backups()

    def discard(self):
        self._discard_backups()


def _asset_exists(asset):
    path = _asset_path(asset)
    if not path or not os.path.isfile(path):
        return False
    reference = asset.get("reference_file")
    if reference:
        reference_path = _asset_path({"file": reference})
        if not reference_path or not os.path.isfile(reference_path):
            return False
    still = asset.get("image_file")
    if still:
        still_path = _asset_path({"file": still})
        if not still_path or not os.path.isfile(still_path):
            return False
    return True


def _asset_in_project(asset, project_path):
    """True only when an existing asset belongs to the selected project folder."""
    if not _asset_exists(asset):
        return False
    root = _clean_project_path(project_path)
    if not root:
        return True
    path = _asset_path(asset)
    try:
        path = os.path.normcase(os.path.realpath(path))
        root = os.path.normcase(os.path.realpath(root))
        return os.path.commonpath([path, root]) == root
    except (OSError, ValueError):
        return False


def _load_asset_tensor(asset):
    import numpy as np
    import torch
    from PIL import Image
    path = _asset_path(asset)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("generated reference is missing: %s" % path)
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _keyframes_from_still(image):
    """Use the location still as both the first and last video guide."""
    import torch
    still = image[:1]
    if hasattr(still, "detach"):
        still = still.detach().float().cpu()
    return torch.cat([still, still], dim=0)


def _first_image_array(tensor):
    import numpy as np
    if hasattr(tensor, "detach"):
        array = tensor.detach().float().cpu().numpy()
    else:
        array = np.asarray(tensor, dtype=np.float32)
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = array.transpose(1, 2, 0)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.ndim != 3 or array.shape[-1] < 3:
        raise ValueError("an H3 image must be HxWxC; received %s" % (tuple(array.shape),))
    return np.clip(array[..., :3], 0.0, 1.0)


def _face_boxes(image, profiles=False):
    """Every detected face as (x, y, w, h) in image pixels.

    A 7392px still is far too slow to scan, and a face is still tens of
    pixels wide at 640, which is all the crop needs. A profile is only
    searched when the frontal detector sees nothing, so a head turning to
    the side still keeps its own region.
    """
    try:
        import cv2
        import numpy as np
    except Exception:
        return []
    from PIL import Image
    try:
        width, height = image.size
        scale = min(1.0, 640.0 / float(max(1, max(width, height))))
        small = image.convert("RGB")
        if scale < 1.0:
            small = small.resize(
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                Image.BILINEAR,
            )
        grey = np.asarray(small.convert("L"))
        cascade = cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        )
        if cascade.empty():
            return []
        candidates = [
            tuple(int(value) for value in face)
            for face in cascade.detectMultiScale(
                grey, scaleFactor=1.2, minNeighbors=5, minSize=(24, 24),
            )
        ]
        if not candidates and profiles:
            profile = cv2.CascadeClassifier(
                os.path.join(cv2.data.haarcascades, "haarcascade_profileface.xml")
            )
            if not profile.empty():
                for flip in (False, True):
                    source = cv2.flip(grey, 1) if flip else grey
                    seen = profile.detectMultiScale(
                        source, scaleFactor=1.2, minNeighbors=5,
                        minSize=(24, 24),
                    )
                    for face in seen:
                        x, y, w, h = (int(value) for value in face)
                        if flip:
                            x = grey.shape[1] - x - w
                        candidates.append((x, y, w, h))
        return [
            (x / scale, y / scale, w / scale, h / scale)
            for x, y, w, h in candidates
        ]
    except Exception:
        return []


def _thumbnail_record(directory, filename, subfolder, image):
    """Save a small JPEG beside an image without cropping it.

    The shortest side is THUMBNAIL_SIZE and the longer side follows the
    source's aspect ratio, so a card shows the same frame as the asset
    instead of a square centre or face crop.
    """
    from PIL import Image

    thumb_name = "%s_thumb.jpg" % os.path.splitext(filename)[0]
    path = os.path.join(directory, thumb_name)
    thumb = image.copy() if image.mode == "RGB" else image.convert("RGB")
    width, height = thumb.size
    shortest = max(1, min(width, height))
    if shortest != THUMBNAIL_SIZE:
        scale = THUMBNAIL_SIZE / float(shortest)
        thumb = thumb.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.LANCZOS,
        )
    thumb.save(path, "JPEG", quality=82)
    record = _asset_record(directory, thumb_name, subfolder)
    return {"thumb": record["url"], "thumb_file": record["file"]}, path


def _thumbnail_needs_resize(path):
    """True when a saved thumbnail predates shortest-side sizing."""
    try:
        from PIL import Image

        with Image.open(path) as thumb:
            return min(thumb.size) != THUMBNAIL_SIZE
    except Exception:
        return True


def _reversion_thumbnail(asset):
    """Rebuild an asset's thumbnail URL from the file on disk."""
    thumb_file = str(asset.get("thumb_file") or "")
    thumb_path = _asset_path({"file": thumb_file}) if thumb_file else ""
    if not thumb_path or not os.path.isfile(thumb_path):
        return False
    subfolder = (
        "" if os.path.isabs(thumb_file)
        else thumb_file.replace("\\", "/").rpartition("/")[0]
    )
    asset["thumb"] = _asset_record(
        os.path.dirname(thumb_path), os.path.basename(thumb_path), subfolder,
    )["url"]
    return True


#: Files a thumbnail can be cut from. A video asset is never opened as a still:
#: its poster is the image beside it.
IMAGE_FILE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def _attach_missing_thumbnails(assets):
    """Write or upgrade proportional thumbnails and re-version saved ones.

    A regenerated asset rewrites its thumbnail under the same name; publishing
    it again must hand the editor a URL that the browser has not cached. A
    thumbnail made by the old longest-side sizing is rebuilt from its source
    here, so existing projects pick up the new size on their next publish.
    """
    if not isinstance(assets, dict):
        return
    for key in ("character_list", "prop_list", "location_list", "storyboards"):
        generated = assets.get(key)
        if not isinstance(generated, list):
            continue
        for asset in generated:
            if not isinstance(asset, dict):
                continue
            thumb_file = str(asset.get("thumb_file") or "")
            thumb_path = _asset_path({"file": thumb_file}) if thumb_file else ""
            if (thumb_path and os.path.isfile(thumb_path)
                    and not _thumbnail_needs_resize(thumb_path)):
                # Regeneration rewrites the thumbnail under its old name. Rebuild
                # its versioned URL on every publish, so a card that still holds
                # the URL from before the rewrite cannot serve the old picture.
                _reversion_thumbnail(asset)
                continue
            source = str(asset.get("file") or "")
            if asset.get("kind") == "video" or asset.get("video_url") or asset.get("poster"):
                # A segment/location clip is thumbnailed from its poster. Without
                # one there is no still to shrink, and that is not an error.
                source = str(asset.get("poster") or "")
            if not source:
                _reversion_thumbnail(asset)
                continue
            if os.path.splitext(source)[1].lower() not in IMAGE_FILE_EXTENSIONS:
                _reversion_thumbnail(asset)
                continue
            path = _asset_path({"file": source})
            if not path or not os.path.isfile(path):
                _reversion_thumbnail(asset)
                continue
            try:
                from PIL import Image

                subfolder = "" if os.path.isabs(source) else source.replace("\\", "/").rpartition("/")[0]
                with Image.open(path) as still:
                    fields, _thumb_path = _thumbnail_record(
                        os.path.dirname(path), os.path.basename(path), subfolder,
                        still.convert("RGB"),
                    )
            except Exception as error:
                print("[FilmAuteurStudio] could not thumbnail %s: %s" % (source, error))
                _reversion_thumbnail(asset)
                continue
            asset.update(fields)


def _attach_shot_thumbnails(shots):
    """Give every rendered shot its shortest-side-64px poster thumbnail.

    The poster is rewritten when the shot renders again, so the URL is rebuilt
    from the thumbnail file on every publish rather than trusting a recorded
    URL that may predate the rewrite. A thumbnail from the old longest-side
    sizing is rebuilt from the poster once.
    """
    for shot in shots if isinstance(shots, list) else []:
        if not isinstance(shot, dict):
            continue
        segment = str(shot.get("segment") or "")
        path = _asset_path({"file": segment})
        if not path:
            continue
        stem = os.path.splitext(path)[0]
        poster = stem + "_poster.jpg"
        thumb = stem + "_poster_thumb.jpg"
        raw = segment.replace("\\", "/")
        subfolder = "" if os.path.isabs(segment) else raw.rpartition("/")[0]
        try:
            if os.path.isfile(thumb) and not _thumbnail_needs_resize(thumb):
                pass
            elif os.path.isfile(poster):
                from PIL import Image

                with Image.open(poster) as still:
                    # Older projects, and thumbnails from the old sizing, are
                    # rebuilt here from the poster.
                    _thumbnail_record(
                        os.path.dirname(poster), os.path.basename(poster), subfolder,
                        still.convert("RGB"),
                    )
            else:
                continue
            shot["thumb_image"] = _asset_record(
                os.path.dirname(poster), os.path.basename(thumb), subfolder,
            )["url"]
        except Exception as error:
            print("[FilmAuteurStudio] could not thumbnail the poster of %s: %s"
                  % (shot.get("id"), error))


def _save_image_asset(node_id, images, category, index, name, created_files=None,
                      project_path="", filename=""):
    from PIL import Image
    array = _first_image_array(images)
    directory, subfolder = _output_paths(node_id, category, project_path)
    # An edit keeps the card's own file name, so its picture is replaced in
    # place and its thumbnail is rebuilt beside it.
    filename = str(filename or "").strip() or (
        "%02d_%s.png" % (int(index), _safe_component(name, "asset"))
    )
    path = os.path.join(directory, filename)
    thumb_path = os.path.join(directory, "%s_thumb.jpg" % os.path.splitext(filename)[0])
    if created_files is not None:
        prepare = getattr(created_files, "prepare", None)
        if prepare is not None:
            prepare([path, thumb_path])
    existed = os.path.exists(path)
    thumb_existed = os.path.exists(thumb_path)
    thumb_fields = {"thumb": "", "thumb_file": ""}
    try:
        still = Image.fromarray((array * 255.0).round().astype("uint8"), "RGB")
        still.save(path, "PNG")
        try:
            thumb_fields, _thumb_path = _thumbnail_record(
                directory, filename, subfolder, still,
            )
        except Exception as error:
            # A thumbnail is only a panel convenience; the still still saves.
            print("[FilmAuteurStudio] could not write a thumbnail for %s: %s" % (filename, error))
    finally:
        if created_files is not None:
            for target, already in ((path, existed), (thumb_path, thumb_existed)):
                if not already and os.path.exists(target):
                    created_files.add(os.path.abspath(target))
    record = _asset_record(directory, filename, subfolder)
    asset = {
        "name": str(name),
        "url": record["url"],
        "file": record["file"],
        "width": int(array.shape[1]),
        "height": int(array.shape[0]),
    }
    asset.update(thumb_fields)
    return asset


def _audio_file_options():
    """Local audio files the References panel can use as character voice refs."""
    options = []
    try:
        import folder_paths
        root = os.path.abspath(folder_paths.get_input_directory())
        for directory, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
            for filename in sorted(filenames):
                if os.path.splitext(filename)[1].lower() not in AUDIO_FILE_EXTENSIONS:
                    continue
                relative = os.path.relpath(os.path.join(directory, filename), root)
                options.append(relative.replace(os.sep, "/"))
                if len(options) >= 500:
                    return options
    except Exception as error:
        print("[FilmAuteurStudio] could not list local audio files: %s" % error)
    return options


def _input_audio_path(name):
    """Resolve a References-panel audio choice inside ComfyUI's input folder."""
    relative = str(name or "").replace("\\", "/").strip("/")
    if not relative:
        return ""
    try:
        import folder_paths
        root = os.path.abspath(folder_paths.get_input_directory())
        path = os.path.abspath(os.path.join(root, *relative.split("/")))
        if path != root and not path.startswith(root + os.sep):
            return ""
        return path if os.path.isfile(path) else ""
    except Exception:
        return ""


def _source_file_path(project_path, value):
    """Resolve a Script Mode or Audio Drive file inside the project.

    The folder button stores an absolute path, but a project moved as a folder
    keeps ``sources/<name>`` readable when the recorded path is relative. A
    relative path is only accepted below the selected project root.
    """
    raw = str(value or "").strip().strip('"\'')
    if not raw:
        return ""
    if os.path.isabs(raw):
        return os.path.normpath(raw)
    root = _clean_project_path(project_path)
    if not root:
        return ""
    relative = raw.replace("\\", "/").strip("/")
    path = os.path.abspath(os.path.join(root, *relative.split("/")))
    if path == root or not path.startswith(root + os.sep):
        return ""
    return path


def _read_text_source(path):
    """Read a text screenplay copied beside Script Mode."""
    path = str(path or "").strip()
    if not path or not os.path.isfile(path):
        raise ValueError("the Script Mode text file is missing: %s" % path)
    extension = os.path.splitext(path)[1].lower()
    if extension and extension not in TEXT_SOURCE_EXTENSIONS:
        raise ValueError(
            "choose a .txt, .md or .fountain screenplay file, not %s" % extension
        )
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
            return handle.read()
    except OSError as error:
        raise ValueError("cannot read the Script Mode text file: %s" % error) from error


def _save_source_upload(project_path, kind, raw, filename, slot="script"):
    """Copy a screenplay or audio source into the project folder.

    The copy keeps the picked file's name (cleaned for disk), so choosing the
    same file again overwrites the project's copy while the original on disk
    stays untouched. Script sources and the Audio Drive file get separate
    folders, so two different audio files that share a name cannot overwrite
    each other. Text is returned with the copy so the editor can fill Script
    Override without opening the file a second time.
    """
    data = bytes(raw or b"")
    if not data:
        raise ValueError("choose a file")
    kind = str(kind or "").strip().lower()
    if kind not in ("text", "audio"):
        raise ValueError("choose a text or audio source")
    slot = str(slot or "script").strip().lower()
    if slot not in ("script", "audio_drive"):
        slot = "script"
    basename = os.path.basename(str(filename or "").replace("\\", "/")).strip()
    stem, extension = os.path.splitext(basename)
    extension = extension.lower()
    if kind == "text":
        if extension not in TEXT_SOURCE_EXTENSIONS:
            raise ValueError("choose a .txt, .md or .fountain screenplay file")
        if len(data) > TEXT_SOURCE_MAX_BYTES:
            raise ValueError("that screenplay file is too large to load")
    else:
        if extension not in AUDIO_FILE_EXTENSIONS:
            raise ValueError("choose a WAV, MP3, FLAC, OGG, M4A, AAC or OPUS file")
        if len(data) > VOICE_REFERENCE_MAX_BYTES:
            raise ValueError("that audio file is too large to load")
    root = _project_root(project_path)
    if not root:
        raise ValueError("save this project to a folder before loading a source file")
    directory = os.path.join(root, "sources", slot)
    try:
        os.makedirs(directory, exist_ok=True)
        target = os.path.join(
            directory, "%s%s" % (_safe_component(stem, "source"), extension),
        )
        with open(target, "wb") as handle:
            handle.write(data)
    except OSError as error:
        raise ValueError("cannot store the source file: %s" % error) from error
    payload = {
        "file": target,
        # The project records the path below its own folder, so moving or
        # reopening the project keeps its source files readable.
        "relative": os.path.relpath(target, root).replace(os.sep, "/"),
        "name": os.path.basename(target),
        "kind": kind,
        "size": len(data),
    }
    if kind == "text":
        payload["text"] = data.decode("utf-8-sig", errors="replace")
    return payload


def _audio_drive_mode(value, legacy=False):
    """Normalise the Audio Drive dropdown, including old boolean workflows."""
    text = str(value or "").strip().lower()
    if not text:
        return "same_as_script" if legacy else "off"
    if text in ("off", "none", "no"):
        # A workflow saved before the dropdown has only the boolean. True meant
        # the audio_override socket, which is what Same as script reads now.
        return "same_as_script" if legacy else "off"
    if "same" in text or text == "script":
        return "same_as_script"
    if "file" in text or "load" in text:
        return "file"
    return "same_as_script" if legacy else "off"


def _resolve_drive_audio(mode, *, legacy=False, script_mode="", script_audio_path="",
                         override_audio=None, drive_file="", project_path=""):
    """The AUDIO dict the Audio Drive dropdown asks for, or None.

    Same as script uses the audio the Script Mode would transcribe: the
    connected socket first, then the file chosen beside the dropdown. It never
    turns a text or off script into audio; none loaded means no drive.
    """
    mode = _audio_drive_mode(mode, legacy=legacy)
    if mode == "same_as_script":
        if str(script_mode or "").strip().lower() != "audio":
            return None
        if override_audio is not None:
            return override_audio
        path = _source_file_path(project_path, script_audio_path)
        if not path:
            return None
        try:
            return _load_audio_file(path)
        except Exception as error:
            print(
                "[FilmAuteurStudio] Audio Drive cannot read the script audio "
                "file %s: %s" % (path, error)
            )
            return None
    if mode == "file":
        path = _source_file_path(project_path, drive_file)
        if not path:
            return None
        try:
            return _load_audio_file(path)
        except Exception as error:
            print(
                "[FilmAuteurStudio] Audio Drive cannot read %s: %s" % (path, error)
            )
            return None
    return None


def _voice_reference_upload_root(project_path="", node_id=""):
    """The input-folder directory that holds one project's loaded voice refs."""
    import folder_paths
    root = os.path.abspath(folder_paths.get_input_directory())
    project = _clean_project_path(project_path)
    identity = project or ("node:%s" % str(node_id or "0"))
    label = os.path.basename(project.rstrip(os.sep)) if project else "node"
    tag = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:8]
    return root, os.path.join(
        root, "film_auteur_studio", "voice_refs",
        "%s_%s" % (_safe_component(label, "project"), tag),
    )


def _save_voice_reference_upload(project_path, node_id, raw, name, filename):
    """Copy a voice file picked from disk into ComfyUI's input folder.

    The selector stores a path relative to the input folder, so the copy is
    read back by ``_input_audio_path`` and listed by ``_audio_file_options``
    like every other local voice reference. Each character gets its own folder,
    so two projects, or two characters whose names clean up the same way, never
    overwrite one another's take.
    """
    data = bytes(raw or b"")
    if not data:
        raise ValueError("choose an audio file")
    if len(data) > VOICE_REFERENCE_MAX_BYTES:
        raise ValueError("that audio file is too large to load")
    extension = os.path.splitext(str(filename or ""))[1].lower()
    if extension not in AUDIO_FILE_EXTENSIONS:
        raise ValueError("choose a WAV, MP3, FLAC, OGG, M4A, AAC or OPUS file")
    character = str(name or "").strip()
    if not character:
        raise ValueError("the character name is missing")
    root, project_folder = _voice_reference_upload_root(project_path, node_id)
    stem = _safe_component(character, "voice")
    folder = os.path.join(
        project_folder,
        "%s_%s" % (stem, hashlib.sha1(character.encode("utf-8")).hexdigest()[:8]),
    )
    try:
        os.makedirs(folder, exist_ok=True)
        # One file per character: replacing a take with another format must not
        # leave the old file behind in the selector's list.
        for existing in os.listdir(folder):
            old_stem, old_extension = os.path.splitext(existing)
            if (old_stem == stem and old_extension.lower() in AUDIO_FILE_EXTENSIONS
                    and old_extension.lower() != extension):
                stale = os.path.join(folder, existing)
                if os.path.isfile(stale):
                    os.remove(stale)
        path = os.path.join(folder, stem + extension)
        with open(path, "wb") as handle:
            handle.write(data)
    except OSError as error:
        raise ValueError("cannot store the voice file: %s" % error) from error
    relative = os.path.relpath(path, root).replace(os.sep, "/")
    return {"audio_ref": relative, "audio_options": _audio_file_options()}


def _load_audio_file(path):
    """Read a local/audio asset into ComfyUI's AUDIO dict shape."""
    import torch
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("audio file is missing: %s" % path)
    try:
        import torchaudio
        waveform, sample_rate = torchaudio.load(path)
        waveform = waveform.detach().float().cpu()
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(0)
        return {
            "waveform": waveform,
            "sample_rate": int(sample_rate),
        }
    except Exception:
        pass
    import av
    import numpy as np
    with av.open(path) as container:
        stream = container.streams.audio[0]
        sample_rate = int(stream.rate or 44100)
        chunks = []
        for frame in container.decode(stream):
            channels = max(1, len(getattr(frame.layout, "channels", ()) or ()))
            array = frame.to_ndarray()
            if array.dtype.kind in "iu":
                if array.dtype.kind == "u":
                    midpoint = (np.iinfo(array.dtype).max + 1) / 2.0
                    array = (array.astype(np.float32) - midpoint) / midpoint
                else:
                    array = array.astype(np.float32) / float(np.iinfo(array.dtype).max)
            else:
                array = array.astype(np.float32)
            if array.ndim == 1:
                array = array[None, :]
            elif array.ndim == 2 and channels > 1:
                if array.shape[0] == 1:
                    # Packed PyAV frames arrive as one interleaved row.
                    array = array.reshape(-1, channels).T
                elif array.shape[1] == channels and array.shape[0] != channels:
                    array = array.T
            chunks.append(array)
    if not chunks:
        raise RuntimeError("audio decoded to no samples: %s" % path)
    waveform = torch.from_numpy(np.concatenate(chunks, axis=1).astype(np.float32))
    return {"waveform": waveform.unsqueeze(0), "sample_rate": sample_rate}


def _save_audio_asset(node_id, audio, category, index, name, created_files=None,
                      project_path=""):
    """Write an AI voice reference as 16-bit PCM WAV and return its asset dict."""
    import numpy as np
    import wave

    waveform = audio.get("waveform") if isinstance(audio, dict) else None
    if waveform is None:
        raise ValueError("AI voice returned no waveform")
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().float().cpu().numpy()
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 3:
        waveform = waveform[0]
    if waveform.ndim == 1:
        waveform = waveform[None, :]
    if waveform.ndim != 2:
        raise ValueError("AI voice waveform must be CxS; received %s" % (tuple(waveform.shape),))
    sample_rate = int(audio.get("sample_rate") or 44100)
    directory, subfolder = _output_paths(node_id, category, project_path)
    filename = "%02d_%s.wav" % (int(index), _safe_component(name, "voice"))
    path = os.path.join(directory, filename)
    if created_files is not None:
        prepare = getattr(created_files, "prepare", None)
        if prepare is not None:
            prepare([path])
    existed = os.path.exists(path)
    try:
        pcm = np.clip(waveform.T, -1.0, 1.0)
        pcm = (pcm * 32767.0).round().astype("<i2")
        with wave.open(path, "wb") as handle:
            handle.setnchannels(int(waveform.shape[0]))
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(pcm.tobytes())
    finally:
        if created_files is not None and not existed and os.path.exists(path):
            created_files.add(os.path.abspath(path))
    record = _asset_record(directory, filename, subfolder)
    return {
        "name": str(name),
        "kind": "audio",
        "url": record["url"],
        "file": record["file"],
        "sample_rate": sample_rate,
        "samples": int(waveform.shape[-1]),
    }


def _voice_waveform(audio):
    """Return a voice clip's samples as a float32 numpy array."""
    import numpy as np

    waveform = audio.get("waveform") if isinstance(audio, dict) else None
    if waveform is None:
        raise ValueError("the AI voice pass returned no waveform")
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().float().cpu().numpy()
    return np.asarray(waveform, dtype=np.float32)


def _audible_span(values, sample_rate, limit_seconds):
    """First/last sample that carries sound, capped to ``limit_seconds``.

    Measured as local variation in 20 ms frames, not as raw level: a constant
    level is not sound, whether it is digital silence or the DC offset an H3 pass
    can leave, and a level test would call the whole clip audible as soon as one
    of those is present.
    """
    import numpy as np

    mono = np.abs(values)
    while mono.ndim > 1:
        mono = mono.max(axis=0)
    mono = np.asarray(mono, dtype=np.float32)
    limit_samples = max(1, int(limit_seconds * sample_rate))
    if not mono.size:
        return 0, 0
    window = max(2, int(0.02 * sample_rate))
    frames = mono.size // window
    if frames < 2:
        return 0, min(mono.size, limit_samples)
    block = mono[:frames * window].reshape(frames, window)
    levels = np.abs(block - block.mean(axis=1, keepdims=True)).max(axis=1)
    loudest = float(levels.max())
    if loudest <= 0:
        return 0, min(mono.size, limit_samples)
    audible = np.nonzero(levels >= max(1e-4, loudest * 0.03))[0]
    edge = max(1, int(0.05 * sample_rate))
    start = max(0, int(audible[0]) * window - edge)
    end = min(
        int(audible[-1] + 1) * window + edge,
        start + limit_samples,
        mono.size,
    )
    return start, max(start + 1, end)


def _normalize_voice(audio, limit_seconds=None):
    """Cut a generated voice down to its spoken span and make it audible.

    The pass samples a trained H3 clip length, so the speech sits somewhere
    inside a longer file; the reference keeps that span (up to the pass that
    produced it) instead of the leading silence.

    A clip that never rises above VOICE_AUDIBILITY_FLOOR is a failed pass and is
    left un-scaled: normalizing a near-silent pass would amplify its noise floor
    into a loud, hissy reference, so it is reported instead. Anything above the
    floor is peak-normalized, because a reference has to be audible at the
    player's default volume.
    """
    import numpy as np

    values = _voice_waveform(audio)
    sample_rate = int(audio.get("sample_rate") or 44100)
    passed = int(values.shape[-1])
    limit = float(limit_seconds or VOICE_REFERENCE_SECONDS)
    # The span is measured before the offset is removed: the cut has to describe
    # the pass as it was decoded.
    start, end = _audible_span(values, sample_rate, limit)
    offset = 0.0
    if values.ndim > 1 and values.shape[-1]:
        # Only the moving part of a clip is audible. H3's audio VAE can leave a
        # large offset on the pass, and that offset hides the speech from both
        # the audibility check and the player, so it is measured and removed.
        offset = float(np.mean(values))
        values = values - values.mean(axis=-1, keepdims=True)
    loudest = float(np.abs(values).max()) if values.size else 0.0
    if not np.isfinite(loudest) or loudest < VOICE_AUDIBILITY_FLOOR:
        decibels = "-inf" if loudest <= 0 else "%.1f" % (20.0 * float(np.log10(loudest)))
        latent_max = float(audio.get("latent_abs_max") or 0.0)
        initial_max = audio.get("latent_initial_abs_max")
        if initial_max is not None:
            if latent_max < 1e-6:
                cause = ("; the pass's audio latent went %.3f -> %.3f, so its audio "
                         "stream was never denoised" % (float(initial_max), latent_max))
            else:
                cause = ("; the pass's audio latent is sampled (%.3f -> %.3f) but its "
                         "VAE decoded to a flat band" % (float(initial_max), latent_max))
        elif "latent_abs_max" not in audio:
            cause = ""
        elif latent_max < 1e-6:
            cause = ("; the pass left its audio latent at all zeros, so the audio "
                     "stream was not sampled")
        else:
            cause = ("; the audio latent held signal (max %.3f) but its VAE decoded "
                     "to a flat band" % latent_max)
        raise ValueError(
            "the AI voice pass returned no audible speech (%s dBFS peak%s); "
            "generate it again" % (decibels, cause)
        )
    values = values[..., start:end]
    # A take whose speech is still moving at the last sample was cut by the pass
    # itself, so the reference would ship a half sentence. The test is movement,
    # not level: a quiet constant tail must not read as speech.
    tail = max(1, int(0.1 * sample_rate))
    tail_values = values[..., -tail:]
    tail_swing = (
        float(np.abs(tail_values - tail_values.mean(axis=-1, keepdims=True)).max())
        if tail_values.size else 0.0
    )
    clipped = bool(end >= passed and tail_swing > 0.25 * loudest)
    values = (values / loudest * VOICE_PEAK).astype(np.float32)
    info = {
        "peak": loudest,
        "offset": round(offset, 4),
        "latent_abs_max": float(audio.get("latent_abs_max") or 0.0),
        "decoded_std": float(audio.get("decoded_std") or 0.0),
        "pass_seconds": round(passed / float(max(1, sample_rate)), 3),
        "reference_seconds": round(float(values.shape[-1]) / float(max(1, sample_rate)), 3),
        "clipped": clipped,
    }
    return {"waveform": values, "sample_rate": sample_rate}, info


def _voice_file_path(value):
    """Resolve a voice file, but only one this node could have written."""
    path = _asset_path({"file": value})
    if not path or not os.path.isfile(path):
        return ""
    if _allowed_project_file(path):
        return path
    try:
        import folder_paths
        output = os.path.realpath(folder_paths.get_output_directory())
        relative = os.path.relpath(os.path.realpath(path), output).replace("\\", "/")
    except Exception:
        return ""
    if relative.startswith("..") or "film_auteur_studio" not in relative.split("/"):
        return ""
    return path


def _discard_character_voice(asset, *sources):
    """Delete a character's locked voice and forget every trace of it."""
    for source in sources:
        if not isinstance(source, dict):
            continue
        path = _voice_file_path(source.get("voice_file"))
        if not path:
            continue
        try:
            os.remove(path)
            print("[FilmAuteurStudio] character voice removed: %s" % os.path.basename(path))
        except OSError as error:
            print("[FilmAuteurStudio] could not remove voice %s: %s" % (path, error))
    for field in VOICE_ASSET_FIELDS:
        asset.pop(field, None)
    asset.pop("voice_attempt", None)
    asset.pop("voice_error", None)


def _latent_file_in_project(path, project_path="", node_id=""):
    """True only when a latent file belongs to this project's media tree."""
    if not path:
        return False
    try:
        path = os.path.normcase(os.path.realpath(path))
        root = _clean_project_path(project_path)
        if root:
            base = os.path.normcase(os.path.realpath(root))
        else:
            import folder_paths
            base = os.path.normcase(os.path.realpath(os.path.join(
                folder_paths.get_output_directory(), "film_auteur_studio",
                _safe_component(node_id, "node"),
            )))
        # Another project can live inside this one's folder. A file under the
        # child belongs to the child alone, so the deepest registered folder
        # that holds it must be this project's own folder.
        matching = [
            candidate for candidate in _PROJECT_ROOTS | {base}
            if os.path.commonpath([path, candidate]) == candidate
        ]
        if not matching:
            return False
        return max(matching, key=len) == base
    except (OSError, ValueError):
        return False


def _latent_file_used(file, assets, shots, exclude=""):
    """True when another shot or backup in this project names a latent file."""
    file = str(file or "")
    if not file:
        return False
    for shot in shots or []:
        if not isinstance(shot, dict):
            continue
        if (str(shot.get("id") or "") != str(exclude or "")
                and file in (str(shot.get("latent_file") or ""),
                             str(shot.get("conditioning_file") or ""))):
            return True
    entries = assets.get("latents") if isinstance(assets, dict) else None
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        if (str(entry.get("shot_id") or entry.get("name") or "") != str(exclude or "")
                and str(entry.get("file") or "") == file):
            return True
    return False


def _latent_file_open_elsewhere(file, project, node_id=""):
    """True when another open workflow still names the same latent file."""
    file = str(file or "")
    if not file:
        return False
    current = str(node_id or "")
    for key, other in list(_PROJECTS.items()):
        if str(key or "") == current:
            # The current workflow's previous publish still names the file it
            # just baked; its own cleanup owns that snapshot.
            continue
        if not isinstance(other, dict) or other is project:
            continue
        for shot in other.get("shots") or []:
            if (isinstance(shot, dict)
                    and file in (str(shot.get("latent_file") or ""),
                                 str(shot.get("conditioning_file") or ""))):
                return True
        assets = other.get("assets")
        entries = assets.get("latents") if isinstance(assets, dict) else None
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, dict) and str(entry.get("file") or "") == file:
                return True
    return False


def _delete_latent_file(file, assets, shots, project_path="", node_id="",
                        project=None, exclude=""):
    """Delete a backup no shot names, if it belongs to this project."""
    file = str(file or "")
    if not file or _latent_file_used(file, assets, shots, exclude):
        return
    if (project is not None
            and _latent_file_open_elsewhere(file, project, node_id)):
        return
    path = _asset_path({"file": file})
    if not path or not _latent_file_in_project(path, project_path, node_id):
        return
    try:
        os.remove(path)
        print(
            "[FilmAuteurStudio] removed the unused latent backup %s"
            % os.path.basename(path)
        )
    except OSError as error:
        print(
            "[FilmAuteurStudio] could not remove the unused latent %s: %s"
            % (path, error)
        )


def _register_shot_latent(assets, shot, asset):
    """Record a shot's saved latent backup in the project's assets.

    The shot's previous record is kept until its new clip has actually been
    saved and the shot names the new latent. Only then does the next cleanup
    delete the old backup, so a failed video save cannot lose both files.
    """
    if not isinstance(assets, dict) or not isinstance(asset, dict):
        return
    shot_id = str((shot or {}).get("id") or "")
    if not shot_id:
        return
    entries = assets.get("latents")
    entries = list(entries) if isinstance(entries, list) else []
    new_file = str(asset.get("file") or "")
    record = dict(asset)
    record["name"] = shot_id
    record["kind"] = "latent"
    record["shot_id"] = shot_id
    # The absolute path is only the save's own working value; the project
    # stores the asset's file and URL like every other generated asset.
    record.pop("path", None)
    kept = []
    replaced = False
    for entry in entries:
        same_shot = (
            isinstance(entry, dict)
            and str(entry.get("shot_id") or entry.get("name") or "") == shot_id
        )
        if same_shot and str(entry.get("file") or "") == new_file:
            if not replaced:
                kept.append(record)
                replaced = True
            continue
        kept.append(entry)
    if not replaced:
        kept.append(record)
    assets["latents"] = kept


def _discard_unused_latents(assets, shots, project_path="", node_id="",
                           project=None):
    """Track every saved latent backup a shot names, and drop the rest.

    A project file written before backups were tracked, or a shot cut from an
    older render, can name a file with no project asset for it. The file is
    registered here so a publish, reset or project delete carries it. A
    finishing pass bakes a clip's trim window and drops its full-source
    latent, and a reprocessed clip drops a latent it cannot use; either way
    the file would stay on disk with nothing in the project naming it. A file
    another shot still shares (a cut keeps the same latent on both halves)
    is kept. Files outside this project, or still named by another open
    workflow, are neither adopted nor deleted.
    """
    entries = assets.get("latents") if isinstance(assets, dict) else None
    if not isinstance(entries, list):
        entries = []
    live = [shot for shot in shots or [] if isinstance(shot, dict)]
    kept = []
    removed = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        shot_id = str(entry.get("shot_id") or entry.get("name") or "")
        file = str(entry.get("file") or "")
        shot = next(
            (item for item in live if str(item.get("id") or "") == shot_id),
            None,
        )
        target = _asset_path({"file": file}) if file else ""
        if (shot is not None
                and file in (str(shot.get("latent_file") or ""),
                             str(shot.get("conditioning_file") or ""))
                and target and os.path.isfile(target)
                and _latent_file_in_project(target, project_path, node_id)):
            kept.append(entry)
        else:
            removed.append(file)
    tracked = {str(entry.get("file") or "") for entry in kept}
    for shot in live:
        shot_id = str(shot.get("id") or "")
        file = str(shot.get("latent_file") or shot.get("conditioning_file") or "")
        if not shot_id or not file or file in tracked:
            continue
        target = _asset_path({"file": file})
        if not target or not os.path.isfile(target):
            continue
        if not _latent_file_in_project(target, project_path, node_id):
            continue
        kept.append({
            "name": shot_id,
            "kind": "latent",
            "shot_id": shot_id,
            "file": file,
            "url": _latent_asset_url(file, target),
            "bytes": os.path.getsize(target),
        })
        tracked.add(file)
    if kept:
        assets["latents"] = kept
    else:
        assets.pop("latents", None)
    for file in removed:
        _delete_latent_file(
            file, assets, live, project_path, node_id, project,
        )


def _discard_unused_voices(assets):
    """Drop voices whose character no longer uses the AI reference."""
    characters = assets.get("character_list") if isinstance(assets, dict) else None
    if not isinstance(characters, list):
        return
    for asset in characters:
        if not isinstance(asset, dict):
            continue
        if str(asset.get("audio_ref") or "none") != "none":
            continue
        if any(field in asset for field in VOICE_ASSET_FIELDS) or asset.get("voice_attempt"):
            _discard_character_voice(asset, asset)


def _wav_has_signal(path):
    """True when a saved shot WAV carries sound rather than a flat band.

    A decode with a large DC offset used to be written as one constant band: the
    file exists, but it is not audio. Reading the band here keeps an old silent
    clip from counting as finished, so its next render records real sound, and a
    pass that really came back flat still spends only its one retry.
    """
    import numpy as np
    import wave as wav_file

    try:
        with wav_file.open(path, "rb") as handle:
            if handle.getsampwidth() != 2 or handle.getnchannels() < 1:
                return True
            samples = np.frombuffer(
                handle.readframes(handle.getnframes()), dtype="<i2",
            ).astype(np.float32) / 32768.0
    except Exception:
        # A file this node cannot read is left alone: the missing-file check
        # below already covers the case that costs the shot its sound.
        return True
    return bool(samples.size) and float(samples.std()) > 1e-4


def _shot_audio_present(shot):
    """True when a rendered clip still has audible audio on disk.

    The timeline and the export read the shot's saved WAV, so a shot whose file
    is missing -- or whose file is a flat band left by a silent decode -- is as
    silent as one that never saved it.
    """
    path = _asset_path({"file": (shot or {}).get("audio_file")})
    return bool(path) and os.path.isfile(path) and _wav_has_signal(path)


#: Version of the shot audio decode recorded with a spent attempt. The shot pass
#: used to hand its video latent to the audio decode, so every shot marked its
#: one attempt spent without ever saving sound; version 2 lets those clips try
#: once more with the corrected decode while a genuinely flat pass still costs
#: only that one retry.
SHOT_AUDIO_ATTEMPT_VERSION = 2


def _shot_audio_attempt_key(digest):
    """The marker a shot stores once its one audio attempt is spent."""
    return "audio-v%d|%s" % (SHOT_AUDIO_ATTEMPT_VERSION, digest)


def _shot_audio_arrays(shots):
    """Load the saved audio of rendered shots in timeline order.

    Missing audio files are skipped: a video-only shot still exports, and the
    audio lane simply stays empty until there is something to draw.
    """
    import numpy as np

    chunks = []
    sample_rate = 0
    for shot in shots:
        if not isinstance(shot, dict):
            chunks.append(None)
            continue
        path = _asset_path({"file": shot.get("audio_file")})
        if not path or not os.path.isfile(path):
            chunks.append(None)
            continue
        try:
            audio = _load_audio_file(path)
        except Exception as error:
            print("[FilmAuteurStudio] cannot load shot audio %s: %s" % (path, error))
            chunks.append(None)
            continue
        waveform = audio.get("waveform") if isinstance(audio, dict) else None
        if waveform is None:
            chunks.append(None)
            continue
        if hasattr(waveform, "detach"):
            waveform = waveform.detach().float().cpu().numpy()
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim == 3:
            waveform = waveform[0]
        if waveform.ndim == 1:
            waveform = waveform[None, :]
        if waveform.ndim != 2 or waveform.shape[1] < 1:
            chunks.append(None)
            continue
        rate = int(audio.get("sample_rate") or 44100)
        if not sample_rate:
            sample_rate = rate
        elif rate != sample_rate:
            length = max(1, round(waveform.shape[1] * sample_rate / rate))
            positions = np.linspace(0, waveform.shape[1] - 1, length)
            waveform = np.stack([
                np.interp(positions, np.arange(waveform.shape[1]), channel)
                for channel in waveform
            ], axis=0)
        # A clip plays the part of its audio its trims leave, not the whole
        # recorded take, using the same clamped plan the renderer uses so the
        # export cannot show a different window than the render used. Material
        # it still owes has no audio yet, so the kept window is stretched to the
        # slot until the extension is generated.
        plan = _shot_edge_plan(shot)
        try:
            target_duration = float(shot.get("duration") or 0)
        except (TypeError, ValueError):
            target_duration = 0.0
        if plan["media"] > 0 and target_duration > 0:
            window = _shot_audio_window(
                {"waveform": waveform, "sample_rate": sample_rate},
                plan, target_duration,
            )
            waveform = window["waveform"]
            sample_rate = int(window.get("sample_rate") or sample_rate)
        gain = shot_volume(shot)
        if abs(gain - 1.0) > 1e-6:
            waveform = (waveform * gain).astype(np.float32, copy=False)
        chunks.append(waveform)
    return chunks, sample_rate


def _shot_gaps(shots):
    """Seconds of empty timeline before each shot, in play order.

    A gap is a clip's start less the point the clip before it ends. Overlaps
    clamp to zero, so a timeline without empty space reads as all zeroes and
    joins exactly as it did before gaps existed.
    """
    gaps = []
    cursor = 0.0
    for shot in shots or []:
        try:
            start = max(0.0, float(shot.get("start") or 0.0))
        except (TypeError, ValueError):
            start = cursor
        gaps.append(round(max(0.0, start - cursor), 3))
        try:
            duration = float(shot.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        cursor = max(cursor, start) + duration
    return gaps


def _export_join_steps(shots, fps):
    """How much black each shot needs before it on the joined timeline.

    The joins themselves are effect transitions now, stored per cut, so this
    only lays the existing gaps into frames. A touching pair has zero here.
    """
    shots = list(shots or [])
    gaps = _shot_gaps(shots)
    rate = max(1, int(fps or 24))
    return [
        {"gap_frames": max(0, int(round(gaps[index] * rate)))}
        for index in range(len(shots))
    ]


def _concat_shot_audio(shots, overlap_frames=0, fps=24, overlaps=None):
    """Return (channels x samples waveform, sample rate) for all rendered shots.

    A positive overlap crossfades the audio at that cut by the same duration as
    the video transition instead of hard-splicing it. ``overlaps`` holds one
    frame count per cut when the timeline has mixed per-cut transitions; the
    scalar ``overlap_frames`` remains the default for callers without a map.
    Empty space between clips becomes silence of the same length, and a cut
    across empty space is not crossfaded: there is nothing to blend with.
    """
    import numpy as np

    shots = list(shots or [])
    chunks, sample_rate = _shot_audio_arrays(shots)
    if not chunks or not sample_rate or all(chunk is None for chunk in chunks):
        return None, 0
    gaps = _shot_gaps(shots)
    channels = max(int(chunk.shape[0]) for chunk in chunks if chunk is not None)
    normalized = []
    for shot, chunk in zip(shots, chunks):
        if chunk is None:
            # Keep a missing shot's silence in place so later audio does not slide
            # forward under the wrong part of the timeline. A saved length that
            # is unreadable or negative occupies no time instead of failing.
            try:
                seconds = float(shot.get("duration") or 0.0)
            except (TypeError, ValueError):
                seconds = 0.0
            samples = max(0, round(max(0.0, seconds) * sample_rate))
            chunk = np.zeros((channels, samples), dtype=np.float32)
        elif chunk.shape[0] < channels:
            padding = np.repeat(chunk[-1:], channels - chunk.shape[0], axis=0)
            chunk = np.concatenate((chunk, padding), axis=0)
        normalized.append(chunk[:channels])
    output = normalized[0]
    leading_samples = max(0, int(round(gaps[0] * sample_rate)))
    if leading_samples:
        # Empty space before the first clip is silence, like any other gap.
        output = np.concatenate((
            np.zeros((channels, leading_samples), dtype=np.float32), output,
        ), axis=1)
    for index, chunk in enumerate(normalized[1:], 1):
        gap_samples = max(0, int(round(gaps[index] * sample_rate)))
        if gap_samples > 0:
            silence = np.zeros((channels, gap_samples), dtype=np.float32)
            output = np.concatenate((output, silence, chunk), axis=1)
            continue
        cut_frames = overlap_frames
        if overlaps is not None:
            cut_frames = overlaps[index - 1] if index - 1 < len(overlaps) else 0
        overlap_samples = max(0, round(
            float(cut_frames) / max(1.0, float(fps)) * sample_rate
        ))
        count = min(overlap_samples, output.shape[1], chunk.shape[1])
        if count > 0:
            fade = np.linspace(0.0, 1.0, count, dtype=np.float32)
            mixed = output[:, -count:] * (1.0 - fade) + chunk[:, :count] * fade
            output = np.concatenate((output[:, :-count], mixed, chunk[:, count:]), axis=1)
        else:
            output = np.concatenate((output, chunk), axis=1)
    return output, sample_rate


def _project_audio(shots, fps=24):
    """The film's timeline audio as a ComfyUI AUDIO value, or None when it has none.

    The node's ``audio`` output carries the mix the export muxes: every
    rendered shot's saved WAV, placed at its start, trimmed and gained exactly
    as the export reads it. The socket used to be handed None on every run, so
    the film had no audio outside the browser.
    """
    waveform, sample_rate = _concat_shot_audio(shots, fps=fps)
    if waveform is None or not sample_rate:
        return None
    import numpy as np
    import torch

    return {
        "waveform": torch.from_numpy(
            np.ascontiguousarray(waveform, dtype=np.float32)
        ).unsqueeze(0),
        "sample_rate": int(sample_rate),
    }


def _refresh_audio_waveform(assets, shots, buckets=480, overlap_frames=0, fps=24,
                            prepared=None):
    """Store a compact waveform for the timeline's audio lane.

    ``prepared`` lets a caller that already joined the audio hand its
    ``(waveform, sample_rate)`` over instead of decoding the shots twice.
    """
    import numpy as np

    if prepared is None:
        waveform, sample_rate = _concat_shot_audio(
            shots, overlap_frames=overlap_frames, fps=fps,
        )
    else:
        waveform, sample_rate = prepared
    if waveform is None:
        assets.pop("audio_waveform", None)
        return None
    mono = np.mean(np.abs(waveform), axis=0)
    buckets = min(int(buckets), max(1, int(mono.size)))
    edges = np.linspace(0, mono.size, buckets + 1, dtype=int)
    peaks = []
    for index in range(buckets):
        start, end = int(edges[index]), int(edges[index + 1])
        peaks.append(round(float(mono[start:end].max()) if end > start else 0.0, 4))
    info = {
        "peaks": peaks,
        "duration": round(float(mono.size) / sample_rate, 3),
        "sample_rate": int(sample_rate),
        "buckets": len(peaks),
    }
    assets["audio_waveform"] = info
    return info


def _audio_level(waveform):
    """Peak level of a decoded waveform with its DC offset removed."""
    import torch

    values = waveform.detach().float()
    dims = tuple(range(1, values.dim()))
    if not dims:
        return 0.0
    values = values - values.mean(dim=dims, keepdim=True)
    return float(values.abs().max())


#: Peak level at or below which a clip carries no audible signal (-60 dBFS).
#: A silent voice reference teaches H3 to render silence, and a decode at
#: this level needs the VAE self-test to tell a broken decode from a silent
#: model.
AUDIO_SILENT_PEAK = 10.0 ** (-60.0 / 20.0)


def _audio_dbfs_label(level):
    """A peak level as dBFS for a log line."""
    import math

    if level is None or level <= 0.0:
        return "-inf"
    return "%.1f" % (20.0 * math.log10(level))


def _audio_vae_self_test(audio_vae, sample_rate=32000):
    """Encode and decode a short tone, to tell a broken VAE from a silent model.

    A sampled audio latent with a healthy level that decodes to near-silence
    is either the model's silence latent or a VAE that cannot decode at all.
    Running one tone through the same encode/decode pair answers that: a tone
    that comes back audible means the VAE is fine and the sampled latent is
    silence. The result is cached on the VAE, so a render pays for it once.
    """
    import math

    import torch

    cached = getattr(audio_vae, "_film_auteur_audio_self_test", None)
    if cached is not None:
        return cached
    result = {"ok": False, "dbfs": None, "latent_std": None, "note": ""}
    try:
        rate = int(sample_rate or 32000)
        samples = max(1, rate)
        time = torch.arange(samples, dtype=torch.float32) / float(rate)
        tone = (torch.sin(2.0 * math.pi * 440.0 * time) * 0.5).view(1, 1, -1)
        tone = tone.expand(1, 2, samples).contiguous()
        latent = audio_vae.encode(tone.movedim(1, -1))
        if isinstance(latent, dict):
            latent = latent.get("samples")
        result["latent_std"] = round(float(latent.std()), 6)
        waveform, note = _decode_audio_waveform(audio_vae, latent)
        result["note"] = note
        if waveform is not None:
            level = _audio_level(waveform)
            result["dbfs"] = (
                20.0 * math.log10(level) if level > 0.0 else float("-inf")
            )
            result["ok"] = level > AUDIO_SILENT_PEAK
    except Exception as error:
        result["note"] = "self-test failed: %s" % error
    try:
        audio_vae._film_auteur_audio_self_test = result
    except Exception:
        pass
    return result


def _report_audio_vae_self_test(audio_vae, sample_rate=32000):
    """Log whether the audio VAE itself can produce sound from a known tone."""
    result = _audio_vae_self_test(audio_vae, sample_rate)
    if getattr(audio_vae, "_film_auteur_audio_self_test_reported", False):
        return result
    dbfs = result.get("dbfs")
    level = "-inf" if dbfs is None or dbfs <= -120.0 else "%.1f" % dbfs
    latent_std = result.get("latent_std")
    print(
        "[FilmAuteurStudio] audio VAE self-test: 1.00s 440 Hz tone -> %s dBFS%s"
        % (level, "" if latent_std is None else " (latent std %s)" % latent_std)
    )
    if result.get("ok"):
        print(
            "[FilmAuteurStudio] audio VAE self-test: the VAE decodes a tone "
            "correctly, so the sampled latent is the model's silence latent"
        )
    elif dbfs is not None:
        print(
            "[FilmAuteurStudio] audio VAE self-test: the VAE's own decode of a "
            "tone is silent too, so the audio VAE is at fault"
        )
    else:
        print(
            "[FilmAuteurStudio] audio VAE self-test: %s"
            % (result.get("note") or "failed")
        )
    try:
        audio_vae._film_auteur_audio_self_test_reported = True
    except Exception:
        pass
    return result


def _frame_axis_correlation(values, axis):
    """Correlation between neighbouring frames along one axis of a latent."""
    import torch

    values = values.detach().float()
    if values.dim() < 2 or axis >= values.dim() or axis < -values.dim():
        return None
    if values.shape[axis] < 3:
        return None
    head = values.narrow(axis, 0, values.shape[axis] - 1).reshape(-1)
    tail = values.narrow(axis, 1, values.shape[axis] - 1).reshape(-1)
    head = head - head.mean()
    tail = tail - tail.mean()
    spread = float(torch.linalg.vector_norm(head) * torch.linalg.vector_norm(tail))
    if spread <= 0:
        return None
    return round(float(torch.dot(head, tail)) / spread, 4)


def _audio_latent_time_correlation(audio):
    """How strongly neighbouring audio frames agree along the frame axis.

    H3's audio stream is [B, 32, 2, T] with the frame axis last, so that is the
    only axis measured: a denoised speech latent changes smoothly from frame to
    frame, while one that was set to a constant or left at noise does not.
    """
    return _frame_axis_correlation(audio, audio.dim() - 1 if audio.dim() >= 3 else -1)


def _decode_audio_waveform(audio_vae, latent):
    """One decode attempt: (B, C, samples) waveform or None, plus a note."""
    import math

    import torch

    try:
        waveform = audio_vae.decode(latent)
    except Exception as error:
        return None, "decode failed: %s" % error
    if isinstance(waveform, dict):
        waveform = waveform.get("waveform")
    if not torch.is_tensor(waveform):
        return None, "no waveform"
    waveform = waveform.detach().float().cpu().movedim(-1, 1)
    if waveform.dim() == 2:
        waveform = waveform.unsqueeze(0)
    if waveform.dim() != 3:
        return None, "waveform shape %s" % (tuple(waveform.shape),)
    # H3's audio VAE decodes to an arbitrary scale, and ComfyUI's own
    # VAEDecodeAudio divides it by 5x the clip's standard deviation (never
    # below 1). Without that step the raw decode sits far outside +/-1, so the
    # WAV writer clamps every sample and the clip becomes a flat band of DC.
    # The raw offset, offset-free signal and deviation are measured before that
    # scaling and reported, so a quiet decode can be read without guessing.
    offset_peak = float(waveform.mean(dim=[1, 2], keepdim=True).abs().max())
    signal_peak = float((waveform - waveform.mean(dim=[1, 2], keepdim=True)).abs().max())
    signal_std = float(torch.std(waveform, dim=[1, 2], keepdim=True).max())
    # H3's audio VAE can leave a large offset on the decoded clip. The WAV
    # writer clamps every sample, so an offset that survives the scaling below
    # flattens the whole clip into one constant band: the shot's audio file is
    # written, but it carries no sound. The offset is measured above, then
    # removed here, exactly as the locked character voices remove it before
    # they are saved.
    waveform = waveform - waveform.mean(dim=[1, 2], keepdim=True)
    scale = torch.std(waveform, dim=[1, 2], keepdim=True) * 5.0
    scale = torch.nan_to_num(scale, nan=1.0, posinf=1.0, neginf=1.0)
    scale[scale < 1.0] = 1.0
    waveform = waveform / scale
    level = _audio_level(waveform)
    return waveform, "%s dBFS (offset %+.3f, signal %.4f, std %.4f)" % (
        "-inf" if level <= 0 else "%.1f" % (20.0 * math.log10(level)),
        offset_peak, signal_peak, signal_std,
    )


def _decode_audio_latent(audio_vae, sampled, label=""):
    """Decode the audio stream of one sampled H3 AV latent into an AUDIO dict.

    Every caller logs the same measurement, so a silent voice take can be
    compared with a normal shot pass that went through this same decode.
    """
    import torch
    samples = sampled.get("samples") if isinstance(sampled, dict) else sampled
    if samples is None:
        return None
    shape = tuple(getattr(samples, "shape", ()) or ())
    if getattr(samples, "is_nested", False):
        try:
            streams = samples.unbind()
        except Exception:
            return None
        if not streams:
            return None
        # H3's AV latent normally stores video first and audio last. The audio
        # stream is [B, 32, 2, T] with its frame axis last: this pack's own
        # guide helpers read audio time as shape[-1]. It is picked by that
        # shape rather than by position, because handing the video stream to
        # the audio VAE decoded to a flat band with no sound in it.
        audio = next(
            (
                stream.detach() for stream in reversed(streams)
                if stream.dim() == 4 and int(stream.shape[1]) == 32
            ),
            streams[-1].detach(),
        )
    elif len(shape) == 4 and int(shape[1]) == 32 and callable(
        getattr(samples, "detach", None)
    ):
        # A bare H3 audio latent, [B, 32, 2, T], handed over without the AV
        # wrapper.
        audio = samples.detach()
    else:
        # A plain video latent used to reach this point: it was unbound along
        # its batch axis, its last slice was handed to the audio VAE, and the
        # decode returned nothing without saying why. A shot then saved no
        # audio and the log stayed silent about it. Name the missing stream.
        print(
            "[FilmAuteurStudio] audio decode %s: the sampled latent carries no "
            "audio stream (%s)"
            % (label or "pass",
               "x".join(str(int(value)) for value in shape) or "unknown shape")
        )
        return None
    if audio.dim() not in (2, 3, 4):
        return None
    # The sampled audio latent's own level tells a silent pass from a decode
    # problem: all zeros means the pass never sampled its audio stream.
    latent_stats = {
        "latent_abs_max": round(float(audio.abs().max()), 6),
        "latent_std": round(float(audio.std()), 6),
        "latent_shape": "x".join(str(int(value)) for value in audio.shape),
    }
    correlation = _audio_latent_time_correlation(audio)
    if correlation is not None:
        latent_stats["latent_time_corr"] = correlation
    sample_rate = (
        getattr(audio_vae, "audio_sample_rate_output", None)
        or getattr(audio_vae, "audio_sample_rate", None)
        or getattr(audio_vae, "output_sample_rate", None)
        or getattr(audio_vae, "sample_rate", None)
    )
    if not sample_rate:
        first_stage = getattr(audio_vae, "first_stage_model", None)
        sample_rate = (
            getattr(first_stage, "output_sample_rate", None)
            or getattr(first_stage, "sample_rate", None)
            or 44100
        )
    sample_rate = int(sample_rate)
    waveform, note = _decode_audio_waveform(audio_vae, audio)
    if waveform is None:
        print("[FilmAuteurStudio] audio decode %s: no audio (%s)"
              % (label or "pass", note))
        return None
    # One line per decode, for both shot and voice passes, so the two can be
    # read against each other without guessing which path is silent.
    print(
        "[FilmAuteurStudio] audio decode %s: %s, %.2fs at %d Hz "
        "(latent %s, abs max %s, std %s, time corr %s)"
        % (label or "pass", note, waveform.shape[-1] / float(sample_rate), sample_rate,
           latent_stats["latent_shape"], latent_stats["latent_abs_max"],
           latent_stats["latent_std"], latent_stats.get("latent_time_corr"))
    )
    # A silent decode with a healthy latent is either a broken VAE or the
    # model's silence latent. The tone round-trip says which, once per VAE.
    if _audio_level(waveform) <= AUDIO_SILENT_PEAK:
        _report_audio_vae_self_test(audio_vae, sample_rate)
    return {
        "waveform": waveform,
        "sample_rate": sample_rate,
        "decoded_std": round(float(waveform.std()), 6),
        **latent_stats,
    }


def _audio_input_signature(audio):
    if not isinstance(audio, dict):
        return "none"
    waveform = audio.get("waveform")
    if waveform is None:
        return "empty"
    try:
        shape = tuple(int(value) for value in waveform.shape)
        sample = waveform.detach().float().cpu().reshape(-1)[:128].numpy()
    except Exception:
        return "bad-audio"
    return _hash_text("%s|%s|%s" % (
        shape, audio.get("sample_rate"), sample.tobytes().hex(),
    ))


def _character_audio_signature(assets):
    parts = []
    for asset in assets.get("character_list", []):
        if not isinstance(asset, dict):
            continue
        choice = str(asset.get("audio_ref") or "none")
        if choice == CHARACTER_AUDIO_AI:
            parts.append("%s|ai|%s|%s" % (
                asset.get("name"), asset.get("voice_hash"), asset.get("voice_file"),
            ))
        elif choice != "none":
            path = _input_audio_path(choice)
            stat = os.stat(path) if path else None
            parts.append("%s|%s|%s|%s" % (
                asset.get("name"), choice,
                int(stat.st_size) if stat else 0,
                int(stat.st_mtime) if stat else 0,
            ))
    return _hash_text("|".join(parts))


def _load_character_audio_refs(assets, text=""):
    """Per-character voice references for H3, in character order.

    FilmAuteurH3 is handed only the voices the shot cites, so a character
    whose name is not in this shot's prompt or beats keeps its voice out of
    the pass: every voice on every shot inflates the packed audio rows and
    mixes timbres the shot never uses.
    """
    text = str(text or "").casefold()
    refs = {}
    for index, asset in enumerate(assets.get("character_list", []), 1):
        if not isinstance(asset, dict):
            continue
        choice = str(asset.get("audio_ref") or "none")
        if text:
            name = str(asset.get("name") or "").casefold()
            cited = any(
                marker in text
                for marker in (
                    "<character %d>" % index,
                    "<character %d " % index,
                    "<subject %d>" % index,
                )
            )
            if name and name not in text and not cited:
                continue
        if choice == "none":
            continue
        try:
            if choice == CHARACTER_AUDIO_AI:
                path = _asset_path({"file": asset.get("voice_file")})
            else:
                path = _input_audio_path(choice)
            audio = _load_audio_file(path)
            level = _audio_level(audio.get("waveform"))
            if level <= AUDIO_SILENT_PEAK:
                # A silent reference teaches H3 to render silence: a voice
                # that produced no sound is worse than no voice reference.
                print(
                    "[FilmAuteurStudio] character voice for %s is silent "
                    "(%s dBFS); not used as an H3 audio reference"
                    % (asset.get("name"), _audio_dbfs_label(level))
                )
                continue
            refs["ref_audio_%d" % index] = audio
        except Exception as error:
            print("[FilmAuteurStudio] cannot load voice for %s: %s" % (asset.get("name"), error))
    return refs or None


def _save_video_asset(node_id, frames, category, index, name, reference_batch=None,
                      fps=24, crf=18, created_files=None, project_path="",
                      audio=None, write_poster=True):
    import numpy as np
    try:
        import av
    except Exception as error:
        raise RuntimeError("writing a location reference video needs PyAV (av)") from error
    from PIL import Image

    def batch_array(value, label):
        if hasattr(value, "detach"):
            value = value.detach().float().cpu().numpy()
        value = np.asarray(value, dtype=np.float32)
        if value.ndim != 4 or value.shape[0] < 1:
            raise ValueError("%s must be NxHxWxC; received %s" % (label, tuple(value.shape)))
        return np.clip(value, 0.0, 1.0)

    def prepare_audio(container, clip_audio, seconds):
        """Add the AAC track for a clip's own audio and return what to mux."""
        import numpy as np

        waveform = (clip_audio.get("waveform") if isinstance(clip_audio, dict)
                    else getattr(clip_audio, "waveform", None))
        if waveform is None:
            return None, None
        if hasattr(waveform, "detach"):
            waveform = waveform.detach().float().cpu().numpy()
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim == 3:
            waveform = waveform[0]
        if waveform.ndim == 1:
            waveform = waveform[None, :]
        if waveform.ndim != 2 or waveform.shape[-1] < 1:
            return None, None
        rate = int((clip_audio.get("sample_rate") if isinstance(clip_audio, dict) else 0)
                   or 32000)
        # Match the picture: a shorter decode is padded, a longer one is cut
        # at the last frame, so the MP4 has one duration for both streams.
        needed = max(1, int(round(float(seconds) * rate)))
        if waveform.shape[-1] > needed:
            waveform = waveform[:, :needed]
        elif waveform.shape[-1] < needed:
            waveform = np.pad(waveform, ((0, 0), (0, needed - waveform.shape[-1])))
        channels = min(2, int(waveform.shape[0]))
        layout = "mono" if channels == 1 else "stereo"
        stream = container.add_stream("aac", rate=rate, layout=layout)
        return stream, (waveform[:channels], rate, layout)

    def write_audio(container, stream, payload):
        import numpy as np
        from fractions import Fraction

        waveform, rate, layout = payload
        pcm = np.clip(waveform.T, -1.0, 1.0)
        pcm = (pcm * 32767.0).round().astype(np.int16)
        for offset in range(0, pcm.shape[0], 1024):
            chunk = pcm[offset:offset + 1024].reshape(1, -1)
            audio_frame = av.AudioFrame.from_ndarray(
                chunk, format="s16", layout=layout,
            )
            audio_frame.sample_rate = rate
            audio_frame.time_base = Fraction(1, rate)
            audio_frame.pts = offset
            for packet in stream.encode(audio_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    def write_clip(batch, path, width, height, clip_audio=None):
        container = av.open(path, "w", format="mp4")
        try:
            stream = container.add_stream(
                "libx264", rate=max(1, int(fps)),
                options={"crf": str(max(0, min(51, int(crf)))), "preset": "veryfast"},
            )
            stream.width = width
            stream.height = height
            # 4:2:0 needs both sides even. An odd frame size makes x264 refuse to open, and
            # PyAV reports that as "Generic error in an external library" with no mention of
            # size, so pick the 4:4:4 profile that holds it instead.
            stream.pix_fmt = "yuv420p" if width % 2 == 0 and height % 2 == 0 else "yuv444p"
            audio_stream = audio_payload = None
            if clip_audio is not None:
                audio_stream, audio_payload = prepare_audio(
                    container, clip_audio, batch.shape[0] / float(fps),
                )
            for frame in batch:
                av_frame = av.VideoFrame.from_ndarray(
                    (frame * 255.0).round().astype("uint8"), format="rgb24",
                )
                for packet in stream.encode(av_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
            if audio_stream is not None:
                write_audio(container, audio_stream, audio_payload)
        finally:
            container.close()

    frames = batch_array(frames, "a location reference video")
    directory, subfolder = _output_paths(node_id, category, project_path)
    stem = "%02d_%s" % (int(index), _safe_component(name, "location"))
    filename = "%s.mp4" % stem
    poster_name = "%s_poster.jpg" % stem
    poster_thumb_name = "%s_poster_thumb.jpg" % stem
    ref_filename = "%s_ref.mp4" % stem
    video_path = os.path.join(directory, filename)
    poster_path = os.path.join(directory, poster_name) if write_poster else ""
    poster_thumb_path = os.path.join(directory, poster_thumb_name) if write_poster else ""
    reference_path = os.path.join(directory, ref_filename) if reference_batch is not None else ""
    paths = [video_path] + ([poster_path, poster_thumb_path] if poster_path else []) + (
        [reference_path] if reference_path else []
    )
    if created_files is not None:
        prepare = getattr(created_files, "prepare", None)
        if prepare is not None:
            prepare(paths)
    existed = {path: os.path.exists(path) for path in paths}
    height, width = int(frames.shape[1]), int(frames.shape[2])
    try:
        write_clip(frames, video_path, width, height, clip_audio=audio)
        video_record = _asset_record(directory, filename, subfolder)
        poster_record = None
        thumb_fields = {"thumb": "", "thumb_file": ""}
        if write_poster:
            poster = Image.fromarray((frames[0] * 255.0).round().astype("uint8"), "RGB")
            poster.save(poster_path, "JPEG", quality=90)
            poster_record = _asset_record(directory, poster_name, subfolder)
            try:
                thumb_fields, _thumb_path = _thumbnail_record(
                    directory, poster_name, subfolder, poster,
                )
            except Exception as error:
                # A thumbnail is only a list convenience; the poster still saves.
                print("[FilmAuteurStudio] could not thumbnail %s: %s" % (poster_name, error))
        asset = {
            "name": str(name),
            "kind": "video",
            "url": poster_record["url"] if poster_record else video_record["url"],
            "video_url": video_record["url"],
            "file": video_record["file"],
            "frames": int(frames.shape[0]),
            "width": width,
            "height": height,
        }
        if poster_record:
            asset["poster"] = poster_record["file"]
            asset.update(thumb_fields)
        if reference_batch is not None:
            reference = batch_array(reference_batch, "a filtered location reference")
            write_clip(reference, reference_path, width, height)
            reference_record = _asset_record(directory, ref_filename, subfolder)
            asset["reference_file"] = reference_record["file"]
            asset["reference_video_url"] = reference_record["url"]
            asset["reference_frames"] = int(reference.shape[0])
        return asset
    finally:
        if created_files is not None:
            for path, was_present in existed.items():
                if not was_present and os.path.exists(path):
                    created_files.add(os.path.abspath(path))


def _conditioning_on_cpu(value):
    """A base render's conditioning payload with every tensor on the CPU."""
    if hasattr(value, "detach") and hasattr(value, "to"):
        try:
            return value.detach().to("cpu")
        except Exception:
            return value
    if isinstance(value, dict):
        return {key: _conditioning_on_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_conditioning_on_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_conditioning_on_cpu(item) for item in value)
    return value


def _conditioning_device(model=None, vae=None):
    """The sampling device for a finishing pass.

    A model patcher exposes its sampler device as ``load_device``; a VAE may
    expose ``device`` directly or through its first-stage module. Prefer the
    model, because H3 conditioning latents are consumed by the model sampler,
    and fall back to the VAE for paths that sample without a model.
    """
    # A model wrapper's generic ``device`` is not necessarily the sampler's
    # device. Only ``load_device`` is that contract; an inner model may carry
    # it too. VAE wrappers expose their own device, with ``load_device`` as
    # the alternative spelling.
    for owner in (model, getattr(model, "model", None)):
        if owner is None:
            continue
        try:
            device = getattr(owner, "load_device", None)
        except Exception:
            device = None
        if device is not None:
            return device
    for owner in (vae, getattr(vae, "first_stage_model", None)):
        if owner is None:
            continue
        for attribute in ("device", "load_device"):
            try:
                device = getattr(owner, attribute, None)
            except Exception:
                device = None
            if device is not None:
                return device
    # Some wrappers hide both attributes. Falling back to ComfyUI's current
    # torch device is safer than leaving a loaded payload on the CPU.
    try:
        from comfy import model_management
        device = model_management.get_torch_device()
        if device is not None:
            return device
    except Exception:
        pass
    try:
        import torch
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    except Exception:
        return None


def _conditioning_to_device(value, device):
    """Move every tensor in a conditioning payload to the finishing device.

    The saved payload is deliberately stored on the CPU; this is the matching
    in-memory move when a shot's conditioning is read back for sampling. It
    never writes the device back to the shot or its latent file.
    """
    if device is None:
        return value
    if isinstance(value, dict):
        return {key: _conditioning_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_conditioning_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_conditioning_to_device(item, device) for item in value)
    to_device = getattr(value, "to", None)
    if callable(to_device):
        try:
            return to_device(device)
        except Exception:
            try:
                return to_device(device=device)
            except Exception as error:
                raise RuntimeError(
                    "cannot move finishing conditioning tensor %s to %s"
                    % (type(value).__name__, device)
                ) from error
    return value


def _save_shot_latent(node_id, latent, category, index, name, project_path="",
                       created_files=None, span=None, conditioning=None):
    """Save a shot's base H3 video latent beside its rendered clip.

    The Timeline's Upscale button would otherwise have to sample H3 again to
    reach a latent, because the clip on disk is already decoded pixels. The
    latent is the sampler's own [B,C,T,H,W] video tensor, stored fp16 on the
    CPU so it costs a fraction of the pixels; the finishing pass can then
    resize it with the learned H3 latent upscaler and decode the result once.
    A missing latent only means the pass falls back to the pixel upscale.

    ``span`` is the whole material the latent covers. A render samples the
    whole slot even when the shot's trim marks show only a window of it, so
    that latent is the source the Finishing pass slices. A span that is
    itself trimmed is refused: only whole-source latents are kept, and a cut
    shares the latent saved by the render it was cut from.

    ``conditioning`` is the base render's H3 conditioning with its reference
    and keyframe payload. It is stored next to the latent, when there is one,
    so a finishing pass at a configured denoise sees the same identities as
    the base render instead of rebuilding text-only conditioning.
    """
    recorded = _saved_latent_span({"span": span}) if span is not None else None
    if recorded is not None and not _shot_latent_is_whole(recorded):
        raise ValueError(
            "a shot latent must cover the whole rendered source; this shot "
            "shows only its trimmed window"
        )
    import torch

    samples = latent.get("samples") if isinstance(latent, dict) else latent
    if samples is None:
        raise ValueError("no H3 latent was produced for this shot")
    if getattr(samples, "is_nested", False):
        samples = samples.unbind()[0]          # video stream of an AV latent
    elif isinstance(samples, (list, tuple)):
        samples = samples[0]
    if not hasattr(samples, "detach"):
        raise ValueError("the H3 latent is not a tensor")
    samples = samples.detach()
    if samples.dim() == 4:                     # [B,C,H,W] still latent -> one frame
        samples = samples.unsqueeze(2)
    if samples.dim() != 5 or int(samples.shape[0]) < 1:
        raise ValueError(
            "a shot latent must be BxCxTxHxW; received %s"
            % (tuple(samples.shape),)
        )
    directory, subfolder = _output_paths(node_id, category, project_path)
    stem = "%02d_%s" % (int(index), _safe_component(name, "shot"))
    filename = "%s.latent.pt" % stem
    path = os.path.join(directory, filename)
    if created_files is not None:
        prepare = getattr(created_files, "prepare", None)
        if prepare is not None:
            prepare([path])
    stored = samples.to(device="cpu", dtype=torch.float16).contiguous()
    payload = {"version": SHOT_LATENT_VERSION, "samples": stored}
    if recorded is not None:
        payload["span"] = recorded
    saved_conditioning = (
        _conditioning_on_cpu(conditioning)
        if conditioning is not None else None
    )
    if saved_conditioning is not None:
        payload["conditioning"] = saved_conditioning
    torch.save(payload, path)
    record = _asset_record(directory, filename, subfolder)
    return {
        "name": str(name),
        "kind": "latent",
        "file": record["file"],
        "path": path,
        "url": record["url"],
        "bytes": os.path.getsize(path),
    }


def _h3_render_fps():
    """H3's own frame rate; the project fps only encodes its segments."""
    from .core import FPS

    return float(FPS)


def _video_frames_for_latents(latent_frames):
    """Pixel frames H3's latent time axis represents."""
    from .core import video_frames_for_latents

    return video_frames_for_latents(int(latent_frames))


def _shot_latent_geometry(shot, total, fps=None):
    """The pixel frames a clip shows and the latent steps that hold them.

    Trim marks are seconds of the saved source; H3's own frame rate names
    the first and last pixel frame still on screen (the project fps only
    encodes the finished segment). H3's latent time axis packs frames
    unevenly, so the steps are found with the same grid H3 decodes with,
    not by scaling the latent's frame count by the trim fraction.
    """
    plan = _shot_edge_plan(shot)
    media = plan["media"]
    if media <= 0 or total < 2:
        return None
    rate = _h3_render_fps()
    first = max(0, int(round(plan["trim_in"] * rate)))
    last = min(
        _video_frames_for_latents(total),
        max(first + 1, int(round((media - plan["trim_out"]) * rate))),
    )
    step_from, step_to = latent_step_range_for_frames(total, first, last)
    if step_to <= step_from:
        return None
    return {
        "first": first,
        "last": last,
        "step_from": step_from,
        "step_to": step_to,
        "base": _video_frames_for_latents(step_from),
    }


def _load_shot_latent_window(shot, fps=None):
    """The base H3 latent saved with a shot, cut to the window it shows.

    Returns the latent slice with the pixel frames it holds (``first`` and
    ``last``) and the frame the slice opens on (``base``), so the finishing
    pass can drop the whole latent steps that reach past the trim marks.
    A saved latent for another source, one whose window is empty, or one
    that cannot be read is not used, so the pass reprocesses the saved
    frames instead. The base render's conditioning payload rides along with
    the latent, so the Finishing pass can keep its reference and keyframe
    identity when it runs at a configured denoise.
    """
    span = _shot_latent_span(shot)
    path = _asset_path({"file": (shot or {}).get("latent_file")})
    if not path or not os.path.isfile(path):
        return None
    try:
        import torch
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        print("[FilmAuteurStudio] cannot read the saved latent %s: %s" % (path, error))
        return None
    recorded = _saved_latent_span(payload)
    if recorded is not None and (
            not _shot_latent_is_whole(recorded)
            or abs(_finite_seconds(recorded.get("media"))
                   - _finite_seconds(span.get("media"))) > 0.0005):
        print(
            "[FilmAuteurStudio] ignored the saved latent %s: it covers %.2fs "
            "of media, while shot %s has %.2fs; its frames are reprocessed"
            % (path, _finite_seconds(recorded.get("media")),
               (shot or {}).get("id"), _finite_seconds(span.get("media")))
        )
        return None
    samples = payload.get("samples") if isinstance(payload, dict) else payload
    if not hasattr(samples, "dim") or samples.dim() != 5:
        print("[FilmAuteurStudio] ignored a saved latent that is not BxCxTxHxW: %s" % path)
        return None
    saved_conditioning = payload.get("conditioning") if isinstance(payload, dict) else None
    if _shot_latent_is_whole(span):
        return {
            "samples": samples, "conditioning": saved_conditioning,
            "first": None, "last": None, "base": None,
        }
    geometry = _shot_latent_geometry(shot, int(samples.shape[2]))
    if geometry is None:
        print(
            "[FilmAuteurStudio] ignored the saved latent %s: its window for "
            "shot %s is empty; its frames are reprocessed"
            % (path, (shot or {}).get("id"))
        )
        return None
    return {
        "samples": samples[:, :, geometry["step_from"]:geometry["step_to"]],
        "conditioning": saved_conditioning,
        "first": geometry["first"],
        "last": geometry["last"],
        "base": geometry["base"],
    }


def _load_shot_latent(shot, fps=None):
    """The base latent's samples, cut to the window the shot shows."""
    window = _load_shot_latent_window(shot)
    return window["samples"] if window is not None else None


def _load_shot_conditioning(shot):
    """The base render's saved conditioning, independent of its latent.

    A pixel fallback, or a clip whose saved latent no longer fits its window,
    still has the base render's reference and keyframe identity. The payload
    is stored with the latent file the shot names, so it is read here without
    validating or slicing the latent itself.
    """
    file = str(
        (shot or {}).get("conditioning_file")
        or (shot or {}).get("latent_file")
        or ""
    )
    path = _asset_path({"file": file})
    if not file or not path or not os.path.isfile(path):
        return None
    try:
        import torch
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        print("[FilmAuteurStudio] cannot read the saved conditioning %s: %s" % (path, error))
        return None
    if not isinstance(payload, dict):
        return None
    return payload.get("conditioning")


def _decode_video_latent(vae, latent):
    from .nodes_film import safe_vae_decode
    pixels = safe_vae_decode(vae, latent)
    if isinstance(pixels, dict):
        pixels = pixels.get("samples", pixels)
    if hasattr(pixels, "detach"):
        pixels = pixels.detach().float().cpu()
    if pixels.ndim == 5:
        if pixels.shape[1] in (1, 3, 4) and pixels.shape[-1] not in (1, 3, 4):
            pixels = pixels.permute(0, 2, 3, 4, 1)
        pixels = pixels.reshape(-1, pixels.shape[-3], pixels.shape[-2], pixels.shape[-1])
    elif pixels.ndim == 4 and pixels.shape[1] in (1, 3, 4) and pixels.shape[-1] not in (1, 3, 4):
        pixels = pixels.permute(0, 2, 3, 1)
    if pixels.ndim != 4 or pixels.shape[-1] < 3:
        raise ValueError(
            "an H3 video decode must return an image sequence; received %s"
            % (tuple(pixels.shape),)
        )
    return pixels[..., :3].clamp(0.0, 1.0).cpu()


def _filter_location_frames(frames):
    """Image Batch Selector semantics, fixed by the node: skip 0, keep every 3rd."""
    return frames[
        LOCATION_REFERENCE_SKIP_FIRST_IMAGES::LOCATION_REFERENCE_SELECT_EVERY_NTH
    ]


def _safe_reference_alpha(alpha):
    """Generated refs are RGB; H3's off mode tokenizes their full-size originals."""
    return "white" if str(alpha or "off").strip().lower() == "off" else str(alpha)


def _reference_token_short_edge(refs):
    """Keep many refs from exhausting the vision-token causal mask."""
    try:
        count = int(refs.shape[0])
    except (AttributeError, TypeError, ValueError):
        return 0
    return REFERENCE_TOKEN_SHORT_EDGE if count > REFERENCE_TOKEN_MAX_REFS else 0


def _downscale_reference_batch(refs, short_edge):
    """Fit a reference batch's short edge to the vision-token budget.

    Downscale only: a batch already at or below the edge is returned as it is.
    The fitted size snaps to H3's 32-pixel grid so the patch grid stays whole.
    """
    try:
        height, width = int(refs.shape[1]), int(refs.shape[2])
    except (AttributeError, IndexError, TypeError, ValueError):
        return refs
    edge = min(height, width)
    if int(short_edge or 0) <= 0 or edge <= int(short_edge):
        return refs
    import torch.nn.functional as F

    scale = int(short_edge) / float(edge)
    target_h = max(32, int(round(height * scale / 32.0)) * 32)
    target_w = max(32, int(round(width * scale / 32.0)) * 32)
    if (target_h, target_w) == (height, width):
        return refs
    return F.interpolate(
        refs.movedim(-1, 1), size=(target_h, target_w), mode="area",
    ).movedim(1, -1).contiguous()


def _run_image_pass(*, model, clip, vae, audio_vae, prompt, mode, refs,
                    seed, steps, sampler_name, scheduler, aspect_ratio, megapixels,
                    ref_image_size="mixed", ref_alpha="white"):
    from .nodes_film import H3FilmEngine
    ref_alpha = _safe_reference_alpha(ref_alpha)
    ref_token_short_edge = _reference_token_short_edge(refs)
    result = H3FilmEngine.execute(
        model=model, clip=clip, vae=vae, audio_vae=audio_vae,
        prompt=prompt,
        aspect_ratio=aspect_ratio,
        megapixels=megapixels,
        ref_image_size=ref_image_size,
        ref_alpha=ref_alpha,
        ref_token_short_edge=ref_token_short_edge,
        length_seconds=1,
        seed=int(seed),
        steps=int(steps),
        sampler_name=sampler_name,
        scheduler=scheduler,
        denoise=1.0,
        window_frames=124,
        overlap_frames=39,
        sliding_windows=False,
        output_mode="image",
        mode=mode,
        keyframes=None,
        ref_image_batch=refs,
        ref_videos=None,
        ref_video_audios=None,
        ref_audios=None,
        story_beats="",
        shot_lengths=None,
    )
    images = result.args[3]
    if images is None or int(images.shape[0]) < 1:
        raise RuntimeError("[FilmAuteurStudio] the H3 image pass returned no image")
    positives = result.args[0]
    if not positives:
        raise RuntimeError("[FilmAuteurStudio] the H3 image pass returned no conditioning")
    return images, positives[0]


def _resolution_fix_size(aspect_ratio, megapixels, multiple=32):
    """Resolution Fix: aspect ratio + megapixel budget -> (width, height).

    Uses ComfyUI's convention (1 MP = 1024x1024) and snaps both axes to the
    H3 canvas grid, exactly like the image graph's Resolution Fix node.
    """
    import math

    match = re.match(r"\s*(\d+)\s*:\s*(\d+)", str(aspect_ratio or ""))
    if not match:
        raise ValueError("Resolution Fix needs an aspect ratio like 21:9")
    ratio_w, ratio_h = int(match.group(1)), int(match.group(2))
    total_pixels = float(megapixels) * 1024 * 1024
    scale = math.sqrt(total_pixels / (ratio_w * ratio_h))
    width = max(multiple, int(round(ratio_w * scale / multiple)) * multiple)
    height = max(multiple, int(round(ratio_h * scale / multiple)) * multiple)
    return width, height


def _resize_and_pad_image(images, width, height, padding_color="white",
                          interpolation="area"):
    """Fit an H3 IMAGE batch inside width x height, then pad the leftover.

    Resize And Pad Image semantics: the aspect ratio is kept, the fitted image
    is centred and the rest is filled with the padding colour.
    """
    import torch.nn.functional as F

    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError("Resize And Pad Image needs a positive target size")
    if images.ndim != 4:
        raise ValueError("Resize And Pad Image needs an IMAGE batch")
    source_h, source_w = int(images.shape[1]), int(images.shape[2])
    scale = min(width / float(source_w), height / float(source_h))
    fit_w = max(1, min(width, int(round(source_w * scale))))
    fit_h = max(1, min(height, int(round(source_h * scale))))
    pixels = images[..., :3]
    mode = str(interpolation or "area").strip().lower()
    if mode not in ("area", "bilinear", "bicubic", "nearest", "nearest-exact"):
        mode = "area"
    if (fit_w, fit_h) != (source_w, source_h):
        pixels = F.interpolate(
            pixels.movedim(-1, 1), size=(fit_h, fit_w), mode=mode,
        ).movedim(1, -1)
    pad_top = (height - fit_h) // 2
    pad_bottom = height - fit_h - pad_top
    pad_left = (width - fit_w) // 2
    pad_right = width - fit_w - pad_left
    if any((pad_top, pad_bottom, pad_left, pad_right)):
        fill = {"white": 1.0, "black": 0.0, "gray": 0.5, "grey": 0.5}.get(
            str(padding_color or "white").strip().lower(), 1.0,
        )
        pixels = F.pad(
            pixels.movedim(-1, 1),
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="constant", value=fill,
        ).movedim(1, -1)
    return pixels.clamp(0.0, 1.0)


def _h3_image_dlss_settings(settings=None):
    """The image graph's DLSS5 group, with its fixed values taking precedence."""
    merged = dict(settings if isinstance(settings, dict) else {})
    merged.update(H3_IMAGE_DLSS_SETTINGS)
    merged["upscaling_mode"] = DLSS_UPSCALING_LABELS[0]
    return merged


def _dlss_node_settings(settings=None):
    """The DLSS5 tab's group, with its own values taking precedence.

    The image graph has a fixed DLSS group of its own (1x only, its own preset),
    but the shot panel's DLSS5 button must run the tab as it is configured.
    Values missing from an older workflow fall back to that tab's defaults.
    """
    merged = dict(H3_IMAGE_DLSS_SETTINGS)
    merged["upscaling_mode"] = DLSS_UPSCALING_LABELS[0]
    for key, value in (settings if isinstance(settings, dict) else {}).items():
        if value is not None:
            merged[key] = value
    return merged


#: One note per session, so a machine that cannot run DLSS 5 (macOS, Linux or
#: any build without the NVIDIA D3D12 runtime) explains the missing pass once
#: instead of repeating it for every reference, storyboard and shot.
_DLSS5_HINT_SHOWN = False


def _dlss5_unavailable(runtime_dir=""):
    """Why the DLSS5 pass cannot run here, or "" when it can.

    The image graph always ends in a 1x (DLAA) pass and the shot polish renders
    through a DLSS5 size selection, but both drive NVIDIA's D3D12 runtime
    through the optional ``dlss5`` package. Either the package or the runtime
    can be absent, and every frame is still usable without the pass.
    ``runtime_dir`` is the folder the pass itself would use: the image graph
    always asks for the default runtime, the shot polish honours the Models
    tab's custom one.
    """
    if not DLSS5_AVAILABLE:
        return (
            "the optional dlss5 package is not installed beside this node pack"
        )
    try:
        from .dlss5 import find_runtime

        find_runtime(str(runtime_dir or "").strip() or None)
    except Exception as error:  # the runtime itself is a separate download
        return str(error) or "the DLSS 5 runtime was not found"
    return ""


def _shot_polish_applied(settings):
    """Which finishing passes a fresh shot render actually applied.

    The Timeline's Upscale and DLSS5 buttons are offered by these flags, so a
    pass that was switched off or could not run here must not mark itself as
    already applied. Upscale Mode falls back exactly as ``_upscale_images``
    does when its model is missing.
    """
    settings = settings if isinstance(settings, dict) else {}
    mode = str(settings.get("upscale_mode") or "Latent").strip().lower()
    if mode not in ("off", "latent", "pixel", "both"):
        mode = "latent"
    latent_model = str(settings.get("latent_upscale_model") or "None")
    has_latent_model = latent_model.strip().casefold() not in ("", "none")
    if mode in ("latent", "both") and not has_latent_model:
        mode = "pixel" if mode == "both" else "off"
    upscaled = mode in ("pixel", "latent", "both")
    dlss5 = bool(settings.get("enable_dlss5")) and not _dlss5_unavailable(
        settings.get("runtime_dir"),
    )
    return upscaled, dlss5


def _note_dlss5_unavailable(reason):
    """Say once per session why DLSS5 is skipped, shared by every render path."""
    global _DLSS5_HINT_SHOWN
    if _DLSS5_HINT_SHOWN:
        return
    _DLSS5_HINT_SHOWN = True
    print(
        "[FilmAuteurStudio] DLSS5 is unavailable (%s); stills and shot polish "
        "keep their pre-DLSS frames without the neural-rendering pass. This "
        "note prints once per session." % reason
    )


def _dlss5_enhance_still(images, settings=None):
    """The image graph's closing 1x DLAA pass, skipped when DLSS 5 is missing.

    Every reference, storyboard keyframe and location still comes through here,
    so a missing package or runtime must not fail the render: the frame is
    returned as Resize And Pad left it and the reason is printed once.
    """
    reason = _dlss5_unavailable(
        _h3_image_dlss_settings(settings).get("runtime_dir")
    )
    if reason:
        _note_dlss5_unavailable(reason)
        return images
    return _dlss5_enhance_images(images, settings)


def _dlss5_enhance_images(images, settings=None, use_node_settings=False):
    """DLSS5 Enhance Images on its own: no H3 upscale, diffusion or face pass.

    The H3 image graph goes straight from Resize And Pad Image to a 1x DLAA
    pass, so this mirrors only that node's session loop. The shot panel's
    DLSS5 button passes ``use_node_settings``: it runs the DLSS5 tab exactly
    as configured, bypassing the enable_dlss5 switch in its caller.
    """
    import torch

    from .dlss5 import DlssOptions, DlssSession, find_runtime
    from .dlss5.imaging import fit_frame, rgba_to_tensor, tensor_to_rgba
    from .dlss5.motion import TemporalGuide
    from .dlss_nodes.common import confirm_feature_18
    from .nodes_film import dlss_upscaling_mode

    values = (_dlss_node_settings(settings) if use_node_settings
              else _h3_image_dlss_settings(settings))
    upscaling_mode = dlss_upscaling_mode(
        str(values.get("upscaling_mode") or H3_IMAGE_UPSCALING_MODE)
        if use_node_settings else 1.0
    )
    layout = find_runtime(str(values.get("runtime_dir") or "").strip() or None)
    count, height, width, channels = images.shape
    keep_alpha = channels == 4
    options = DlssOptions.create(
        upscaling_mode=upscaling_mode,
        nr_preset=str(values["nr_preset"]),
        nr_style=str(values["nr_style"]),
        nr_intensity=float(values["nr_intensity"]),
        local_tone_strength=float(values["local_tone_strength"]),
        local_structure_strength=float(values["local_structure_strength"]),
        skin_structure_strength=float(values["skin_structure_strength"]),
        automatic_mask=bool(values["automatic_mask"]),
        dlss_model_preset=str(values["dlss_model_preset"]),
        motion_mode=str(values["motion"]),
        scene_change_threshold=float(values["scene_change_threshold"]),
        warmup_frames=int(values["warmup_frames"]),
    )
    with DlssSession(
        layout, options,
        input_width=width, input_height=height, frame_count=count,
    ) as session:
        guide = TemporalGuide(
            session.render_width,
            session.render_height,
            flow_width=options.flow_width,
            scene_change_threshold=options.scene_change_threshold,
            enabled=options.wants_motion(count),
        )
        result = torch.empty(
            (count, session.output_height, session.output_width,
             4 if keep_alpha else 3),
            dtype=torch.float32,
            device=images.device,
        )
        for index in range(count):
            rgba = fit_frame(
                tensor_to_rgba(images[index]),
                session.render_width,
                session.render_height,
            )
            motion_data = guide.process(rgba)
            enhanced, _pts = session.submit(
                index=index,
                rgba=rgba,
                motion=motion_data.motion,
                reset=motion_data.reset,
                pts=index,
            )
            result[index] = rgba_to_tensor(
                enhanced, keep_alpha=keep_alpha,
            ).to(images.device)
    confirm_feature_18(session, bool(values["verify_neural_rendering"]))
    print(
        "[FilmAuteurStudio] H3 image DLSS5: %d frame(s) at %dx%d (%s)"
        % (result.shape[0], int(result.shape[2]), int(result.shape[1]),
           upscaling_mode)
    )
    return result


def _random_h3_image_seed():
    """A fresh 64-bit seed for one H3 Image still (the graph randomizes)."""
    return secrets.randbits(64)


def _h3_image_still_digest(base, seed):
    """The cache key of one H3 Image still: its settings base plus its seed."""
    return _hash_text("%s|seed=%d" % (base, int(seed)))


def _saved_seed(asset, key):
    """A seed saved with an asset, or None when it has none."""
    if not isinstance(asset, dict):
        return None
    try:
        seed = int(asset.get(key))
    except (TypeError, ValueError):
        return None
    return seed if seed >= 0 else None




def _reference_pass_seed(*, cached, key, regenerate, derived):
    """The seed of one cached reference pass.

    An ordinary run reuses the seed saved with the asset, so the pass keeps its
    digest and its file; an asset saved before the seed was recorded falls back
    to the seed derived from the node seed and the attempt counter. An explicit
    regenerate always draws a new random seed, so the ↻ button can never
    reproduce the image already on screen, whatever the workflow seed or the
    attempt counter says. The caller saves the returned seed with the asset.
    """
    saved = _saved_seed(cached, key)
    if not regenerate:
        return derived if saved is None else saved
    seed = secrets.randbits(63)
    if seed == saved:
        seed = (seed + 1) % (1 << 63)
    return seed


_SHEET_PROFILE_COLUMNS = 256
_SHEET_PROFILE_ROWS = 96


def _sheet_profile(plane, rows, columns):
    """Block-average a height x width plane down to about rows x columns."""
    import numpy as np
    height, width = plane.shape
    block_h = max(1, int(height) // max(1, min(int(rows), int(height))))
    block_w = max(1, int(width) // max(1, min(int(columns), int(width))))
    rows = int(height) // block_h
    columns = int(width) // block_w
    cropped = plane[:rows * block_h, :columns * block_w]
    return cropped.reshape(rows, block_h, columns, block_w).mean(axis=(1, 3))


def _column_runs(active, merge_gap):
    """Index the runs of True in a mask, merging gaps no wider than merge_gap."""
    runs = []
    start = None
    for index, flag in enumerate(active):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append([start, index - 1])
            start = None
    if start is not None:
        runs.append([start, len(active) - 1])
    merged = []
    for first, last in runs:
        if merged and first - merged[-1][1] - 1 <= merge_gap:
            merged[-1][1] = last
        else:
            merged.append([first, last])
    return merged


def _sheet_panel_grid(centres, columns, panels, tolerance):
    """How many lines sit on an even ``panels`` grid, and whether it is whole.

    A sheet of ``panels`` panels has a divider at every ``columns * index /
    panels``; a layout missing one of them is not that layout, however many
    lines it does have. The returned count is how many candidate lines lie on
    the grid, so the layout that explains the most of what was drawn wins.
    """
    if panels < 2:
        return 0, False
    limit = tolerance * float(columns)
    explained = 0
    covered = [False] * (panels - 1)
    for centre in centres:
        nearest = min(
            range(1, panels),
            key=lambda index: abs(centre - columns * index / float(panels)),
        )
        if abs(centre - columns * nearest / float(panels)) <= limit:
            explained += 1
            covered[nearest - 1] = True
    return explained, all(covered)


#: How wide a window of columns finds the backdrop a bar sits on, as a fraction
#: of the frame width. Wider than a few bars together, narrower than a panel.
_SHEET_BAR_WINDOW = 0.13
#: A bar is a thin line: anything wider than this fraction of the width is part
#: of a view, not a divider. A separator may be drawn as two or three lines
#: close together, which read as one band; an off-grid band is still rejected
#: when the panel count is measured.
_SHEET_BAR_WIDTH_MAX = 0.04
#: How far a bar has to stand above the other columns, as a fraction of the
#: strongest line in the frame, to count as a divider.
_SHEET_BAR_CONTRAST = 0.35
#: The strongest line must stand at least this far from the backdrop before the
#: frame is measured at all; below it the frame is flat, or only grain.
_SHEET_BAR_MIN_CONTRAST = 0.06
#: Real dividers cut the sheet into equal panels, so a line off that even
#: grid is decoration: a separator drawn as two or three lines, a panel
#: frame, or the edge of a figure that reaches both the top and bottom of
#: the sheet. A line may sit this far from its grid position, as a fraction
#: of the frame width.
_SHEET_DIVIDER_TOLERANCE = 0.04
#: The most panels a turnaround can hold; past it the still is not a sheet.
_SHEET_PANELS_MAX = 8


def _local_median(values, window):
    """The median of a window around every entry, with the ends clamped."""
    import numpy as np
    half = max(1, int(window) // 2)
    count = int(values.shape[0])
    out = np.empty(count, dtype=np.float32)
    for index in range(count):
        low = max(0, index - half)
        high = min(count, index + half + 1)
        out[index] = np.median(values[low:high])
    return out


def _sheet_bar_runs(profile):
    """The vertical bars that divide the sheet, as runs of columns.

    A bar is the one element the layout draws the same way in every sheet: it
    reaches the top and bottom edges with a colour of its own, while a body
    stands on the backdrop and leaves the backdrop showing at the edges. The top
    and bottom rows are each compared with the median of the columns around
    them, so a gradient or a vignette across the backdrop, a shadowed bar and a
    dark garment all read the same.
    """
    import numpy as np
    columns = int(profile.shape[1])
    if columns < 32 or profile.shape[0] < 2:
        return []
    top = profile[0]
    bottom = profile[-1]
    window = max(3, int(round(columns * _SHEET_BAR_WINDOW)) | 1)
    top_backdrop = _local_median(top, window)
    bottom_backdrop = _local_median(bottom, window)
    # A line that reaches both edges with a colour of its own. A body stands on
    # the backdrop, so at least one edge shows the backdrop behind it.
    line = np.minimum(
        np.abs(top - top_backdrop), np.abs(bottom - bottom_backdrop),
    )
    strength = float(np.percentile(line, 99.5))
    wobble = float(np.median(line))
    if strength <= max(_SHEET_BAR_MIN_CONTRAST, 6.0 * wobble):
        return []            # a flat or noise-only frame: no line to measure
    bars = line >= _SHEET_BAR_CONTRAST * strength
    widest = max(2, int(round(columns * _SHEET_BAR_WIDTH_MAX)))
    # Anti-aliasing can leave a bar two or three columns wide with a hole at its
    # middle; a gap of one column is the same bar.
    return [
        run for run in _column_runs(bars, 1)
        if run[1] - run[0] + 1 <= widest
    ]


def _sheet_panel_count(images):
    """How many panels a generated character sheet actually contains.

    The sheet is divided by full-height vertical bars, but the count is not the
    bars plus one: a separator is often drawn as two or three lines, a panel
    can carry a frame, and the edge of a figure that reaches the top and the
    bottom of the sheet reads as a line too. Those extra lines once made a
    correct four-panel sheet count as six or ten, which rendered it again for
    nothing. Real dividers cut the sheet into equal panels, so only a whole,
    evenly spaced set of them is a layout, and decoration off that grid is
    ignored. Bars are also the part of the layout the model draws the same way
    every time: bodies are shaded however the render likes, and a body used to
    be measured by how much its columns varied from top to bottom, which read a
    flat garment as an empty column (one panel counted twice) and a shaded bar
    as a body (two panels counted once). Bars do not care how a figure is lit.

    Returns the count, or None when no whole even layout accounts for at least
    half the lines drawn, so an unmeasurable still is kept instead of being
    rendered again.
    """
    import numpy as np
    # A real still is 7392x3168; a strided view is all this needs, so the
    # profile never materializes a full float copy of the frame.
    probe = images
    shape = getattr(images, "shape", None)
    if shape is not None and len(shape) == 4 and shape[-1] in (1, 3, 4):
        step_h = max(1, int(shape[1]) // (_SHEET_PROFILE_ROWS * 4))
        step_w = max(1, int(shape[2]) // (_SHEET_PROFILE_COLUMNS * 4))
        if step_h > 1 or step_w > 1:
            try:
                probe = images[:1, ::step_h, ::step_w]
            except Exception:
                probe = images
    try:
        array = _first_image_array(probe)
    except Exception:
        return None
    height, width = int(array.shape[0]), int(array.shape[1])
    if width < 64 or height < 16:
        return None
    grey = np.asarray(array.mean(axis=2), dtype=np.float32)
    profile = _sheet_profile(grey, _SHEET_PROFILE_ROWS, _SHEET_PROFILE_COLUMNS)
    if not np.all(np.isfinite(profile)):
        return None
    bars = _sheet_bar_runs(profile)
    if not bars:
        return None
    columns = int(profile.shape[1])
    centres = [(first + last) / 2.0 for first, last in bars]
    best = None
    for panels in range(2, _SHEET_PANELS_MAX + 1):
        explained, whole = _sheet_panel_grid(
            centres, columns, panels, _SHEET_DIVIDER_TOLERANCE,
        )
        # A whole layout that explains the most lines wins. A sheet whose
        # dividers do not divide evenly has no whole layout at all, so it is
        # left alone: rendering it again could not make its panels even.
        if whole and (best is None or explained > best[0]):
            best = (explained, panels)
    # A layout that leaves most of the drawn lines unexplained is not this
    # sheet's layout, however well the few it does explain line up: without
    # this, any single line near the middle read as a two-panel sheet.
    if best is None or best[0] * 2 < len(centres):
        return None
    return best[1]


def _h3_image_digest(*, cached, force, prompt, settings_signature, project_path,
                     extra="", legacy_signatures=()):
    """Cache key for one H3 Image still, plus the seed that produced it.

    A still that is actually rendered always gets a fresh random seed (the
    image graph's RandomNoise is set to randomize). The seed is recorded with
    the asset and folded into the key, so an unchanged still is reused with the
    exact seed it was generated from while a changed or forced still draws a
    new one.

    ``legacy_signatures`` are the signatures earlier key versions used. A saved
    still that reproduces one of them is reused under its saved base, seed and
    digest: nothing is rendered again and nothing is re-keyed, so only a newly
    rendered still carries the current key.
    """
    def base_for(signature):
        return _hash_text("|".join((
            str(prompt), H3_IMAGE_PIPELINE_SIGNATURE, str(signature),
            _hash_text(project_path), str(extra),
        )))

    base = base_for(settings_signature)
    bases = [base] + [base_for(signature) for signature in legacy_signatures]
    seed = None
    if not force and isinstance(cached, dict):
        saved_base = cached.get("h3_image_base")
        if saved_base in bases and _asset_exists(cached):
            try:
                seed = int(cached.get("h3_image_seed"))
            except (TypeError, ValueError):
                seed = None
            if seed is not None and seed >= 0:
                base = saved_base
    if seed is None or seed < 0:
        seed = _random_h3_image_seed()
    return _h3_image_still_digest(base, seed), seed, base


#: Input names an installed MiniMax H3 Image Conditioning node may use for a
#: per-reference weight or denoise. The node's own schema decides which, if
#: any, is passed; a build without one keeps its default behaviour.
_H3_IMAGE_REFERENCE_WEIGHT_INPUTS = (
    "reference_weight", "ref_weight", "reference_strength",
    "image_reference_weight", "ref_image_weight", "reference_denoise",
)
_H3_IMAGE_REFERENCE_WEIGHT_WARNED = False


def _h3_image_reference_weight_input(node):
    """The installed conditioning node's reference-weight input name, or ""."""
    declared = {}
    try:
        declared = node.INPUT_TYPES() or {}
    except Exception:
        declared = {}
    for group in ("required", "optional"):
        values = declared.get(group) if isinstance(declared, dict) else None
        if isinstance(values, dict):
            for name in values:
                if name in _H3_IMAGE_REFERENCE_WEIGHT_INPUTS:
                    return name
    try:
        parameters = inspect.signature(node.execute).parameters
    except (TypeError, ValueError):
        return ""
    for name in parameters:
        if name in _H3_IMAGE_REFERENCE_WEIGHT_INPUTS:
            return name
    return ""


def _warn_h3_image_reference_weight():
    global _H3_IMAGE_REFERENCE_WEIGHT_WARNED
    if _H3_IMAGE_REFERENCE_WEIGHT_WARNED:
        return
    _H3_IMAGE_REFERENCE_WEIGHT_WARNED = True
    print(
        "[FilmAuteurStudio] the installed MiniMax H3 Image Conditioning node "
        "has no reference weight, so h3_image_reference_weight is ignored"
    )


def _h3_image_reference_weight(settings):
    """The configured reference weight, or None to leave the node's own default."""
    try:
        value = float((settings or {}).get("h3_image_reference_weight"))
    except (TypeError, ValueError):
        return None
    return value if value > 0.0 else None


def _run_h3_image_pass(*, model, clip, vae, prompt, refs=None, seed=H3_IMAGE_SEED,
                       settings=None, aspect_ratio=H3_IMAGE_ASPECT,
                       reference_weight=None, size=None, dlss=True,
                       sampler_name=""):
    """Render one still with MiniMax H3 Image, following the image graph.

    Resolution Fix -> MiniMax H3 Image Conditioning -> BasicScheduler (simple,
    6 steps) -> SamplerCustomAdvanced (BasicGuider + RandomNoise + SamplerLCM)
    -> image VAE decode -> Resize And Pad Image -> DLSS5 Enhance Images at 1x
    (DLAA / native). A caller can name the sampler instead: the shipped H3
    image-edit template samples with euler on the same schedule, so an edit
    asks for that sampler and leaves the still pass on its LCM one. The H3 upscaler, tile diffusion and face detailer are not
    part of this path. The reference pictures, when given, are the conditioning
    node's <Picture n> slots in order. ``reference_weight`` is passed to that
    node only when the installed build declares such an input, and is otherwise
    ignored, so the node's own default stays in charge. The closing DLSS5 pass
    is skipped when the optional package or its runtime is missing, and is
    skipped outright when ``dlss`` is false: a storyboard panel gets its own
    passes after the sheet is composed, so the still leaves here as it is.
    """
    from comfy_extras.nodes_advanced_samplers import SamplerLCM
    from comfy_extras.nodes_custom_sampler import (
        BasicGuider,
        BasicScheduler,
        RandomNoise,
        SamplerCustomAdvanced,
    )
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning

    if size is None:
        width, height = _resolution_fix_size(aspect_ratio, H3_IMAGE_MEGAPIXELS)
        # Resize And Pad keeps the pixel budget of the fixed 21:9 target, so a
        # project in another aspect gets that aspect instead of white bars.
        final_width, final_height = _resolution_fix_size(
            aspect_ratio, H3_IMAGE_FINAL_MEGAPIXELS,
        )
    else:
        # A storyboard panel is cut at fixed pixel boundaries, so its size
        # is exact instead of a megapixel budget.
        width, height = int(size[0]), int(size[1])
        final_width, final_height = width, height
    pictures = None
    if refs is not None and int(getattr(refs, "shape", (0,))[0]) > 0:
        # A reel with many references can exhaust the vision-token mask; the
        # same token guard the video image pass uses applies here.
        refs = _downscale_reference_batch(refs, _reference_token_short_edge(refs))
        pictures = {
            "image_%d" % (index + 1): refs[index:index + 1]
            for index in range(int(refs.shape[0]))
        }
    kwargs = {
        "clip": clip, "prompt": prompt, "width": width, "height": height,
        "vae": vae, "images": pictures,
    }
    if pictures is not None and reference_weight is not None:
        weight_input = _h3_image_reference_weight_input(
            MiniMaxH3ImageConditioning,
        )
        if weight_input:
            kwargs[weight_input] = float(reference_weight)
        else:
            _warn_h3_image_reference_weight()
    positive, latent = MiniMaxH3ImageConditioning.execute(**kwargs).args
    guider = BasicGuider.execute(model, positive).args[0]
    sigmas = BasicScheduler.execute(
        model, H3_IMAGE_SCHEDULER, H3_IMAGE_STEPS, H3_IMAGE_DENOISE,
    ).args[0]
    noise = RandomNoise.execute(int(seed) % (1 << 64)).args[0]
    if sampler_name:
        from comfy.samplers import sampler_object

        sampler = sampler_object(str(sampler_name))
    else:
        sampler = SamplerLCM.execute(
            H3_IMAGE_S_NOISE, H3_IMAGE_S_NOISE_END, H3_IMAGE_NOISE_CLIP_STD,
        ).args[0]
    sampled = SamplerCustomAdvanced.execute(
        noise, guider, sampler, sigmas, latent,
    ).args[0]
    pixels = _decode_video_latent(vae, sampled["samples"])
    images = _resize_and_pad_image(
        pixels, final_width, final_height,
        H3_IMAGE_PADDING_COLOR, H3_IMAGE_INTERPOLATION,
    )
    print(
        "[FilmAuteurStudio] H3 image: %s %dx%d -> %dx%d "
        "(%d step %s %s, seed %d)"
        % (aspect_ratio, width, height, final_width, final_height,
           H3_IMAGE_STEPS, H3_IMAGE_SCHEDULER,
           str(sampler_name or H3_IMAGE_SAMPLER), int(seed))
    )
    if not dlss:
        # A panel gets its own 1.5x pass afterwards, so the still leaves
        # here exactly as Resize And Pad left it.
        return images
    return _dlss5_enhance_still(images, settings)


def _run_video_pass(*, model, clip, vae, audio_vae, prompt, mode, refs,
                    seed, steps, sampler_name, scheduler, aspect_ratio, megapixels,
                    ref_image_size="mixed", ref_alpha="white", keyframes=None):
    from .nodes_film import H3FilmEngine
    # A keyframe-only pass has no reference images attached. Strip the
    # reference-only prompt sections so H3 does not chase <Picture N> labels
    # that were deliberately not injected into this video pass.
    if keyframes is not None and refs is None:
        try:
            from .nodes_film import _text_only_prompt
        except ImportError:
            _text_only_prompt = None
        if _text_only_prompt is not None:
            try:
                prompt = _text_only_prompt(prompt)
            except Exception:
                pass
    ref_alpha = _safe_reference_alpha(ref_alpha)
    ref_token_short_edge = _reference_token_short_edge(refs)
    result = H3FilmEngine.execute(
        model=model, clip=clip, vae=vae, audio_vae=audio_vae,
        prompt=prompt,
        aspect_ratio=aspect_ratio,
        megapixels=megapixels,
        length_seconds=LOCATION_REFERENCE_SECONDS,
        seed=int(seed),
        steps=int(steps),
        sampler_name=sampler_name,
        scheduler=scheduler,
        denoise=1.0,
        window_frames=124,
        overlap_frames=39,
        window_frames_mode="automatic",
        sliding_windows=True,
        output_mode="video",
        mode=mode,
        keyframes=keyframes,
        ref_image_size=ref_image_size,
        ref_alpha=ref_alpha,
        ref_token_short_edge=ref_token_short_edge,
        ref_image_batch=refs,
        ref_videos=None,
        ref_video_audios=None,
        ref_audios=None,
        story_beats="",
        shot_lengths=None,
        cross_shot_context=False,
        enforce_cuts=False,
        audio_drive=False,
    )
    sampled = result.args[1]
    if not sampled:
        raise RuntimeError("[FilmAuteurStudio] the H3 video pass returned no latent")
    latent = sampled[0]["samples"].tensors[0]
    return _decode_video_latent(vae, latent)


def _require_generation_inputs(model, clip, vae, audio_vae):
    missing = [
        name for name, value in (
            ("image_model", model), ("clip", clip),
            ("video_vae", vae), ("audio_vae", audio_vae),
        ) if value is None
    ]
    if missing:
        raise ValueError(
            "reference/storyboard generation needs " + ", ".join(missing)
            + " connected to the node"
        )


def _reference_hash(assets, keys=("character_list", "prop_list")):
    parts = []
    for key in keys:
        for asset in assets.get(key, []):
            if isinstance(asset, dict) and _asset_exists(asset):
                # A card edited in place keeps its generation key, so the edit
                # is its own token: a dependent shot or storyboard rebuilds,
                # while a later reference pass still reuses the edited file.
                revision = str(asset.get("edit_revision") or "")
                parts.append("%s:%s%s" % (
                    asset.get("name"), asset.get("hash"),
                    (":%s" % revision) if revision else "",
                ))
    return _hash_text("|".join(parts))


def _pass_signature(seed, steps, sampler_name, scheduler, aspect_ratio, megapixels):
    """Everything that changes the pixels of one cached H3 pass."""
    return "%s|%s|%s|%s|%s|%s" % (
        int(seed), int(steps), sampler_name, scheduler, aspect_ratio, megapixels,
    )


#: Seeds and their control mode move on their own: ComfyUI's control widget
#: rewrites the seed after every queue. A different seed changes what a fresh
#: pass would draw, but never what an already saved file is, so these stay out
#: of every reuse key and a stopped run still resumes.
_VOLATILE_POLISH_KEYS = ("upscale_seed", "upscale_control_after_generate")

_POLISH_SETTING_KEYS = (
    "upscale_seed", "upscale_control_after_generate", "upscale_steps",
    "upscale_sampler_name", "upscale_scheduler", "upscale_denoise",
    "tile_width", "tile_height", "tile_padding", "diffusion_mix",
    "edge_protect", "detail_retention", "latent_noise_offset", "redraw_only",
    "align_to_source", "locks_follow_denoise", "same_face", "face_denoise",
    "face_padding", "face_size", "face_detector", "face_detector_model",
    "face_confidence", "manual_face_boxes", "sam3_prompt", "reference_strength",
    "reference_pose_match", "reference_flow_align", "face_structure_lock",
    "face_chroma_lock", "face_seamless_blend", "frontal_only_threshold",
    "face_detect_stride", "nr_preset", "nr_style", "nr_intensity",
    "local_tone_strength", "local_structure_strength", "skin_structure_strength",
    "automatic_mask", "dlss_model_preset", "motion", "scene_change_threshold",
    "warmup_frames", "runtime_dir", "verify_neural_rendering",
)

_COLOR_SETTING_KEYS = (
    "enable_color_correction", "enable_lut_processing", "enable_enhancements",
    "enable_blur_effects", "enable_stylistic_effects", "tone_lock", "chroma_lock",
    "hdr_intensity", "shadow_intensity", "highlight_intensity", "gamma",
    "brightness", "contrast", "saturation", "enhance_color", "lut_name",
    "lut_strength", "lut_log_process", "sharpness", "edge_enhance_strength",
    "detail_enhance_strength", "blur_radius", "gaussian_blur_radius",
    "radial_blur_strength", "radial_blur_center_x", "radial_blur_center_y",
    "radial_blur_focus_spread", "radial_blur_steps", "chromatic_aberration_r_x",
    "chromatic_aberration_r_y", "chromatic_aberration_b_x",
    "chromatic_aberration_b_y", "chromatic_blur_amount",
    "simple_film_grain_intensity", "simple_film_grain_monochrome",
    "scanline_intensity", "vignette_intensity", "vignette_center_x",
    "vignette_center_y", "soft_light_opacity", "soft_light_blur_radius",
)

# Reference stills get a fixed grade: every Color FX group except Blur Effects
# and Stylistic Effects, with the node's default values. The two excluded
# groups stay off, so changing the shot grade cannot make the next reference
# silently different. Storyboard panels take no Color FX pass: their grade is
# the sheet's own.
_GENERATED_IMAGE_COLOR_SETTINGS = {
    "enable_color_correction": True,
    "enable_lut_processing": True,
    "enable_enhancements": True,
    "enable_blur_effects": False,
    "enable_stylistic_effects": False,
    "tone_lock": 1.0,
    "chroma_lock": 1.0,
    "hdr_intensity": 2.5,
    "shadow_intensity": 0.10,
    "highlight_intensity": 0.20,
    "gamma": 1.00,
    "brightness": 0.90,
    "contrast": 1.00,
    "saturation": 0.90,
    "enhance_color": 1.00,
    "lut_name": "None",
    "lut_strength": 0.5,
    "lut_log_process": True,
    "sharpness": 3.0,
    "edge_enhance_strength": 0.10,
    "detail_enhance_strength": 0.20,
    "blur_radius": 0,
    "gaussian_blur_radius": 0.5,
    "radial_blur_strength": 32.0,
    "radial_blur_center_x": 0.50,
    "radial_blur_center_y": 0.50,
    "radial_blur_focus_spread": 3.0,
    "radial_blur_steps": 10,
    "chromatic_aberration_r_x": 2.0,
    "chromatic_aberration_r_y": 0.0,
    "chromatic_aberration_b_x": -2.0,
    "chromatic_aberration_b_y": 0.0,
    "chromatic_blur_amount": 1.0,
    "simple_film_grain_intensity": 0.02,
    "simple_film_grain_monochrome": True,
    "scanline_intensity": 0.0,
    "vignette_intensity": 0.40,
    "vignette_center_x": 0.50,
    "vignette_center_y": 0.50,
    "soft_light_opacity": 0.30,
    "soft_light_blur_radius": 10.0,
}
_GENERATED_IMAGE_COLOR_SIGNATURE = "generated-colorfx-v1"


def _generated_image_settings(settings):
    """Settings for reference/storyboard polish; references take the fixed grade."""
    merged = dict(settings if isinstance(settings, dict) else {})
    merged.update(_GENERATED_IMAGE_COLOR_SETTINGS)
    return merged


def _polish_signature(settings, volatile=False):
    """The reference-image upscale/DLSS/face settings, for cache invalidation.

    The volatile seed keys are left out: a seed that moved on its own must not
    throw away a file the earlier run already finished. ``volatile`` rebuilds
    the signature stills were keyed with before the key version marker, which
    did include them, so those saved stills can still be matched.
    """
    settings = settings if isinstance(settings, dict) else {}
    values = [
        ("upscale_megapixels", REFERENCE_UPSCALE_MEGAPIXELS),
        ("dlss_scale", REFERENCE_DLSS_SCALE),
        ("generated_image_color", _GENERATED_IMAGE_COLOR_SIGNATURE),
    ]
    values.extend(
        (key, settings.get(key))
        for key in _POLISH_SETTING_KEYS
        if volatile or key not in _VOLATILE_POLISH_KEYS
    )
    return "|".join("%s=%s" % (key, value) for key, value in values)


def _dlss_mode_for_scale(scale):
    """The DLSS 5 size selection closest to a fixed upscale factor (the polish chain's 1.5x)."""
    return dlss_size_label(
        scale, list(DLSS_UPSCALING_LABELS) or [H3_IMAGE_UPSCALING_MODE],
    )


def _upscale_images(images, positive, model, vae, settings, *,
                    scale_megapixels, dlss_mode, latent=None, denoise=None,
                    enable_dlss5=True, enable_face_detailer=True,
                    enable_colorfx=False, reference_face=None, face_mask=None,
                    upscale_model=None, label="image", upscale_mode=None,
                    apply_upscale_mode=False):
    """Run an image batch through the H3 Upscale, face, DLSS and Color FX stages.

    The shot renderer and the still generators share this so the settings have
    one implementation. References use the fixed still grade, storyboard
    panels take no Color FX pass, and shots use the node's Color FX switches.
    """
    from .nodes_film import H3UpscaleEngine
    settings = settings if isinstance(settings, dict) else {}
    if enable_dlss5:
        # The chain normally renders through a DLSS5 size selection. Without
        # the package or its runtime the upscaled frame is kept as it is,
        # instead of failing the shot, and the reason is said once.
        reason = _dlss5_unavailable(settings.get("runtime_dir"))
        if reason:
            _note_dlss5_unavailable(reason)
            enable_dlss5 = False
    color_values = {key: settings[key] for key in _COLOR_SETTING_KEYS if key in settings}
    latent_model = str(settings.get("latent_upscale_model") or "None")
    pixel_model = str(settings.get("pixel_upscale_model") or "None")
    has_latent_model = latent_model.strip().casefold() not in ("", "none")
    if apply_upscale_mode:
        # The shot renderer follows the node's Upscale Mode widget.
        mode = str(settings.get("upscale_mode") or "Latent").strip().lower()
        if mode not in ("off", "latent", "pixel", "both"):
            mode = "latent"
    else:
        # References and storyboards keep the chain they were built with: the
        # latent resizer when one is set, the pixel pass otherwise. The shot
        # upscale widget never redirects them.
        mode = str(upscale_mode or "").strip().lower()
        if mode not in ("off", "latent", "pixel", "both"):
            # A reference or storyboard stills chain has no latent to resize,
            # so it keeps the pixel pass it always ran unless a latent is
            # handed over with a model to resize it.
            mode = "latent" if (latent is not None and has_latent_model) else "pixel"
    use_latent = latent is not None and has_latent_model and mode in ("latent", "both")
    if mode in ("latent", "both") and not use_latent:
        print(
            "[FilmAuteurStudio] %s upscale: %s needs a latent upscale model; %s"
            % (label, mode,
               "running the pixel pass only" if mode == "both" else "skipping the upscale")
        )
        mode = "pixel" if mode == "both" else "off"
    # The pixel upscale model is a shot setting; the reference and storyboard
    # chains keep their own fixed pass.
    pixel_model = pixel_model if apply_upscale_mode else "None"
    # The dedicated upscale diffusion model is used only by the latent pass;
    # every pixel pass samples the primary model.
    upscale_pass_model = (
        upscale_model if mode in ("latent", "both") and upscale_model is not None
        else model
    )

    def run(engine_mode, engine_image, engine_latent=None, pixel_pass_model="None",
            dlss=None, face=None, color=None):
        result = H3UpscaleEngine().upscale(
            model=upscale_pass_model if engine_mode == "latent" else model,
            positive=positive,
            vae=vae,
            image=engine_image,
            latent=engine_latent,
            h3_upscale_mode=engine_mode,
            upscale_model=pixel_pass_model,
            latent_upscale_model=latent_model if engine_mode == "latent" else "None",
            latent_segment_upscale=bool(settings.get("latent_segment_upscale", True)),
            scale_to_megapixels=float(scale_megapixels),
            tile_width=int(settings.get("tile_width", 8192) or 8192),
            tile_height=int(settings.get("tile_height", 8192) or 8192),
            tile_padding=int(settings.get("tile_padding", 32) or 0),
            seam_fix_width=64,
            seam_fix_denoise=1.0,
            seam_fix_padding=16,
            seed=int(settings.get("upscale_seed", 45) or 0),
            steps=int(settings.get("upscale_steps", 4) or 4),
            sampler_name=str(settings.get("upscale_sampler_name") or "euler"),
            scheduler=str(settings.get("upscale_scheduler") or "simple"),
            denoise=float(settings.get("upscale_denoise", 0.25) or 0.0) if denoise is None else float(denoise),
            diffusion_mix=float(settings.get("diffusion_mix", 1.0) or 0.0),
            edge_protect=float(settings.get("edge_protect", 0.85) or 0.0),
            detail_retention=float(settings.get("detail_retention", 0.6) or 0.0),
            latent_noise_offset=float(settings.get("latent_noise_offset", 0.0) or 0.0),
            redraw_only=bool(settings.get("redraw_only", True)),
            align_to_source=bool(settings.get("align_to_source", False)),
            locks_follow_denoise=bool(settings.get("locks_follow_denoise", True)),
            enable_refiner=False,
            enable_dlss5=bool(enable_dlss5 if dlss is None else dlss),
            upscaling_mode=str(dlss_mode or DLSS_UPSCALING_LABELS[0]),
            nr_preset=str(settings.get("nr_preset") or "Default"),
            nr_style=str(settings.get("nr_style") or "Default"),
            nr_intensity=float(settings.get("nr_intensity", 2.0) or 0.0),
            local_tone_strength=float(settings.get("local_tone_strength", 2.0) or 0.0),
            local_structure_strength=float(settings.get("local_structure_strength", 2.0) or 0.0),
            skin_structure_strength=float(settings.get("skin_structure_strength", 2.0) or 0.0),
            automatic_mask=bool(settings.get("automatic_mask", True)),
            dlss_model_preset=str(settings.get("dlss_model_preset") or "M"),
            motion=str(settings.get("motion") or "auto"),
            scene_change_threshold=float(settings.get("scene_change_threshold", 0.24) or 0.0),
            warmup_frames=int(settings.get("warmup_frames", 0) or 0),
            runtime_dir=str(settings.get("runtime_dir") or ""),
            verify_neural_rendering=bool(settings.get("verify_neural_rendering", True)),
            enable_face_detailer=bool(enable_face_detailer if face is None else face),
            same_face=bool(settings.get("same_face", False)),
            face_denoise=float(settings.get("face_denoise", 0.25) or 0.0),
            face_padding=float(settings.get("face_padding", 0.25) or 0.0),
            face_size=int(settings.get("face_size", 1024) or 512),
            face_detector=str(settings.get("face_detector") or "sam3"),
            face_detector_model=str(settings.get("face_detector_model") or "None"),
            face_confidence=float(settings.get("face_confidence", 0.35) or 0.0),
            manual_face_boxes=str(settings.get("manual_face_boxes") or ""),
            sam3_prompt=str(settings.get("sam3_prompt") or "face"),
            reference_strength=float(settings.get("reference_strength", 1.0) or 0.0),
            reference_pose_match=bool(settings.get("reference_pose_match", True)),
            reference_flow_align=bool(settings.get("reference_flow_align", True)),
            face_structure_lock=float(settings.get("face_structure_lock", 0.8) or 0.0),
            face_chroma_lock=float(settings.get("face_chroma_lock", 0.9) or 0.0),
            face_seamless_blend=bool(settings.get("face_seamless_blend", True)),
            frontal_only_threshold=float(settings.get("frontal_only_threshold", 0.75) or 0.0),
            face_detect_stride=str(settings.get("face_detect_stride") or "auto"),
            reference_face=reference_face,
            face_mask=face_mask,
            enable_colorfx=bool(enable_colorfx if color is None else color),
            **color_values
        )
        polished = result[0] if isinstance(result, (tuple, list)) else result
        if polished is None or int(polished.shape[0]) < 1:
            raise RuntimeError("[FilmAuteurStudio] %s polish returned no image" % label)
        return polished

    if mode == "both":
        # Both: the learned latent resize first, then a second pass with the
        # pixel upscale, and only then the face, DLSS and Color FX stages.
        latent_frames = run(
            "latent", images, engine_latent=latent,
            dlss=False, face=False, color=False,
        )
        pixel_frames = run(
            "pixel", latent_frames, pixel_pass_model=pixel_model,
            dlss=False, face=False, color=False,
        )
        polished = run("off", pixel_frames)
    elif mode == "latent":
        polished = run("latent", images, engine_latent=latent)
    elif mode == "pixel":
        polished = run("pixel", images, pixel_pass_model=pixel_model)
    else:
        polished = run("off", images)
    print(
        "[FilmAuteurStudio] %s polish: %d image(s) at %dx%d"
        % (label, int(polished.shape[0]), int(polished.shape[2]), int(polished.shape[1]))
    )
    return polished


def _polish_reference_image(images, positive, model, vae, settings):
    """Upscale 1792x768 to 4928x2112, face-detail, then DLSS5 1.5x to 7392x3168."""
    polish_settings = _generated_image_settings(settings)
    return _upscale_images(
        images, positive, model, vae, polish_settings,
        scale_megapixels=REFERENCE_UPSCALE_MEGAPIXELS,
        dlss_mode=_dlss_mode_for_scale(REFERENCE_DLSS_SCALE),
        enable_dlss5=True,
        enable_face_detailer=True,
        enable_colorfx=bool(settings.get("enable_colorfx", False)),
        label="reference",
    )


def _polish_storyboard_image(images, positive, model, vae, settings,
                             reference_face=None, clip=None, prompt="",
                             shot_id=""):
    """A storyboard's polish: DLSS5 at 1x, then the face detailer.

    The storyboard is already generated at its full 10752x4608 size, so there
    is no upscale stage: the frame is reduced to exactly 7392x3168, DLSS5 runs
    at 1x (DLAA) on it, and the face detailer takes that DLSS frame as it is.
    The shared polish (shots and references) runs the face detailer before
    DLSS5, so the storyboard chain is two calls over the same settings. No
    Color FX pass runs: a storyboard's grade is the film's own.

    DLSS's tile diffusion samples the image model, so it needs conditioning,
    which the storyboard's own prompt builds: a storyboard is its own render,
    not a crop of another frame. The result is fitted to the 7392x3168 frame
    the passes started from, so DLSS and the face detailer cannot change its
    size. ``shot_id`` names the shot in the pass log.
    """
    images = _storyboard_final_frame(images)
    if positive is None:
        positive = _storyboard_panel_conditioning(clip, vae, prompt)
    polish_settings = _generated_image_settings(settings)
    dlss_mode = _dlss_mode_for_scale(STORYBOARD_DLSS_SCALE)
    dlssed = _upscale_images(
        images, positive, model, vae, polish_settings,
        scale_megapixels=STORYBOARD_FINAL_MEGAPIXELS,
        dlss_mode=dlss_mode,
        enable_dlss5=True,
        enable_face_detailer=False,
        enable_colorfx=False,
        upscale_mode="off",
        label="storyboard dlss",
    )
    polished = _upscale_images(
        dlssed, positive, model, vae, polish_settings,
        scale_megapixels=STORYBOARD_FINAL_MEGAPIXELS,
        dlss_mode=dlss_mode,
        enable_dlss5=False,
        enable_face_detailer=True,
        enable_colorfx=False,
        reference_face=reference_face,
        upscale_mode="off",
        label="storyboard face",
    )
    # DLSS5's size selection is a label, not a guarantee: its 1x entry can
    # resolve to another size, so the polished frame is fitted to exactly the
    # keyframe size before it is graded, saved or handed on as a reference.
    return _storyboard_final_frame(polished)


def _storyboard_panel_conditioning(clip, vae, prompt):
    """Text conditioning for a panel's pixel upscale.

    The panel is upscaled by the H3 upscale pass, whose tile diffusion samples
    the image model and so needs the same conditioning shape the image pass
    builds. A panel is its own render, so its own prompt is the text that
    describes what the frame contains.

    The node is called exactly the way the image pass calls it, ``images=None``
    included, so the two cannot drift apart into a signature mismatch. A panel
    upscale cannot sample without a conditioning, so a missing clip fails here
    with a message that names the problem instead of sampling with None.
    """
    if clip is None:
        raise RuntimeError(
            "[FilmAuteurStudio] a storyboard's DLSS pass needs a CONDITIONING, "
            "and none was supplied: the clip input is not connected, so the "
            "conditioning the image model samples with cannot be built. Connect "
            "the clip used for the still renders and run the storyboards again."
        )
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning

    from .nodes_film import aspect_megapixel_size

    # The conditioning is asked for at the size the storyboard is polished to:
    # 21:9 at 23.4 MP is exactly 7392x3168.
    width, height = aspect_megapixel_size(
        STORYBOARD_SHEET_ASPECT, STORYBOARD_FINAL_MEGAPIXELS,
    )
    positive, _latent = MiniMaxH3ImageConditioning.execute(
        clip=clip, prompt=str(prompt or ""), width=width, height=height,
        vae=vae, images=None,
    ).args
    if not positive:
        raise RuntimeError(
            "[FilmAuteurStudio] the H3 image conditioning node returned no "
            "conditioning for a storyboard panel, so its upscale cannot sample. "
            "The clip cannot encode this model's prompt."
        )
    return positive


def _storyboard_polish_signature(settings, aspect_ratio, volatile=False):
    """The storyboard size/DLSS/face/color settings, for cache invalidation."""
    return "|".join((
        "aspect_ratio=%s" % aspect_ratio,
        "render=%dx%d" % (STORYBOARD_PANEL_WIDTH, STORYBOARD_PANEL_HEIGHT),
        "final=%dx%d" % (STORYBOARD_FINAL_WIDTH, STORYBOARD_FINAL_HEIGHT),
        "dlss_scale=%s" % STORYBOARD_DLSS_SCALE,
        # A storyboard is generated full size, reduced, then DLSS -> face,
        # which is not the shared chain's order, so the chain is part of its key.
        "storyboard_chain=reduce-dlss-face",
        _polish_signature(settings, volatile=volatile),
    ))


#: Storyboards are generated one at a time as full frames. Shots are read in
#: batches only for the seed layout and the continuity chain, and nothing is
#: composed: every storyboard is its own saved image.
STORYBOARD_BATCH_SIZE = 36
#: A storyboard is generated at exactly this size: the full resolution of the
#: whole old 6x6 sheet, so one storyboard carries as much architecture as a
#: sheet's cells did.
STORYBOARD_PANEL_WIDTH = 10752
STORYBOARD_PANEL_HEIGHT = 4608
#: ...and is then reduced to exactly this size before DLSS5 at 1x and the face
#: detailer, which is the size every storyboard keyframe is saved at.
STORYBOARD_FINAL_WIDTH = 7392
STORYBOARD_FINAL_HEIGHT = 3168
STORYBOARD_SHEET_ASPECT = "21:9 (Ultrawide)"
#: Panel re-renders allowed when a panel shows more faces than the people its
#: own line names. One more draw recovers a cloned or extra person; further
#: rounds only spent GPU time, because the prompt never changed between them.
#: The last render is kept, so the guard can never stop a film from being
#: storyboarded.
STORYBOARD_FACE_ATTEMPTS = 1
#: Version 6 renders every storyboard on its own at full resolution, reduces
#: it to 7392x3168, polishes it there, draws it at its own camera beat and
#: grades it with whole-frame statistics instead of a spatial match.
STORYBOARD_SHEET_KEY_VERSION = 6

STORYBOARD_PANEL_INTRO = (
    "A single cinematic storyboard frame: one complete, full-frame 21:9 "
    "widescreen picture. No border, no frame within the frame, no "
    "letterboxing, no split screen, no grid and no second image inside it: "
    "this picture is one shot and nothing else."
)
#: A storyboard is told who is in it, by name and by count. Every storyboard used to
#: carry the whole character list as a style anchor, so the model drew the
#: rest of the cast into shots that named none of it, and the face guard then
#: rejected a cast no shot had asked for.
STORYBOARD_PANEL_CAST_HEADER = "CAST IN THIS SHOT:"
STORYBOARD_PANEL_CAST_RULE = (
    "This frame shows exactly these people, once each, and nobody else: no "
    "extra character, no background figures, no crowd. Each named person is "
    "one figure, in one place, in one pose: never the same person walking and "
    "again crouching, never two of them at two distances, never a second "
    "version further back or further along the street, and never twins, "
    "doubles, clones, reflections, portraits, posters, statues or background "
    "copies of a named character."
)
#: Appended to a storyboard's prompt when the face guard caught a clone: the
#: retry is told what the detector counted, so it is not asked to draw the
#: same count again from the same words and the same seed family.
STORYBOARD_PANEL_RETRY_RULE = (
    "CORRECTION FOR THIS RENDER: the previous attempt at this frame showed %d "
    "faces for the %d named person(s). Draw each named person exactly once, "
    "as one figure in one place, and nobody else in the frame."
)
STORYBOARD_PANEL_ANONYMOUS_CAST = (
    "No recurring character is in this shot: draw only the people its own "
    "description names, and never a named character from the rest of the film."
)
#: A character entry is written for a four-panel sheet on a studio
#: backdrop and a place entry for an empty, locked-off still. Their
#: identity and material words belong in a storyboard; the picture they
#: were written to render does not, so the prompt says so outright.
STORYBOARD_PANEL_FRAME_RULE = (
    "These cast and setting descriptions say who is in the frame and "
    "what the place is made of; they are never this picture's pose, "
    "background, lighting or camera. Draw the named people inside the "
    "named place, in this storyboard's own camera and light, acting the "
    "shot: never a character reference sheet, a turnaround or a row of "
    "figures, never one figure centred on a plain studio backdrop, and "
    "never an empty or locked-off set."
)
STORYBOARD_PANEL_SETTING_HEADER = "SETTING IN THIS SHOT:"
STORYBOARD_PANEL_ANONYMOUS_SETTING = (
    "No recurring location is named by this shot: draw the place its own "
    "description names, with the film's consistent architecture and weather."
)
STORYBOARD_SHEET_REFERENCE_INTRO = (
    "ATTACHED REFERENCE PICTURES (identity and place only, never the layout):"
)
STORYBOARD_SHEET_REFERENCE_GUARD = (
    "Follow the attached pictures exactly for identity, wardrobe, prop and "
    "place, with no redesign. They are references, never shots: never copy a "
    "picture's own framing, borders, lettering, plain studio backdrop or "
    "panel layout into the frame, and never draw a character reference "
    "sheet, a turnaround, several views of one person or a row of figures. "
    "A setting picture is this film's only version of that place: keep its "
    "architecture, windows, doors, driveway, planting and materials "
    "unchanged, and change only the camera and the people. A place picture "
    "taken from an earlier storyboard has its people cropped away: use its "
    "set and its light, never a figure from it, and never its framing -- the "
    "camera has moved since that storyboard, so its sky, ground and planting "
    "may not land in the same part of this frame they occupied there. A "
    "place picture is a sample of materials and light, never a camera "
    "position: its axis, its horizon, its distance and the size and screen "
    "position of its roofline, doors, driveway and planting belong to the "
    "storyboard it came from. Draw "
    "each subject once, only when this shot's description names it, even when "
    "its picture shows it from several angles."
)
#: The camera setups a batch walks through, one per storyboard. Two
#: storyboards in one place must not look like the same setup twice: the place
#: plate keeps the architecture, and these keep the camera moving, so a
#: location is covered from different distances and different sides.
#: Each beat is a setup, the three moves it makes off the storyboard before it
#: (a change of side, of camera height and of distance), and the same three
#: dimensions stated outright for the first storyboard in a place, which has no
#: frame before it: "lower the camera" is a move, "put the camera low" is a
#: camera, and the first storyboard gets the camera. The setup is only the
#: frame's camera when the shot line writes none of its own; a line that writes
#: a distance ("Wide shot") keeps that distance and has the beat move the
#: height and the side, and a line that writes an angle ("Low angle") keeps
#: that angle and has it move the distance and the side. A beat never
#: contradicts the camera the script asked for, and every other dimension still
#: moves, so nine lines that all read "Wide shot" are nine different cameras.
STORYBOARD_CAMERA_BEATS = (
    (
        "an extreme wide establishing shot from far off, the whole set small "
        "across the frame with a lot of sky above it and the action a figure "
        "in the middle distance",
        "stand off to the left end of the set rather than head-on to it",
        "lower the camera and keep it level, a long way off, with a lot of "
        "sky above the set",
        "stand much further back, so the whole set is small in the frame",
        (
            "stand at the left end of the set, off its centre line and not "
            "head-on to it",
            "put the camera low and level, a long way off, with a lot of sky "
            "above the set",
            "work from a long way back, so the whole set is small in the frame",
        ),
    ),
    (
        "a medium shot from a high three-quarter angle at one end of the "
        "space, looking down the set so its roofs stack up and the ground is "
        "visible beyond the action",
        "work from the right end of the space, on the other side of the "
        "action",
        "raise the camera high and come at the set from three-quarters, so "
        "the roofs stack up and the ground shows beyond the action",
        "come much closer, so the action fills the middle of the frame",
        (
            "stand at the right end of the space, off the action's centre line",
            "put the camera high, looking down the set from three-quarters, "
            "so the roofs stack up and the ground shows beyond the action",
            "work from close in, so the action fills the middle of the frame",
        ),
    ),
    (
        "a low wide-angle shot from close to the ground across the action, "
        "tilted up so the set rises and leans over it",
        "work from the opposite side of the action",
        "put the camera low to the ground and tilt it up, so the set rises "
        "and leans over the action",
        "move right in close to the action",
        (
            "stand across the action from the set's frontage, the action "
            "between the camera and the set",
            "place the camera low to the ground and tilt it up, so the set "
            "rises and leans over the action",
            "work from close to the action",
        ),
    ),
    (
        "a long-lens medium close shot from far back along the set's back "
        "edge, the background compressed flat behind the action and the set "
        "stacked up in layers",
        "work from the far side of the space, along the far edge of the set",
        "keep the camera level and square on, with a long lens, so the "
        "background compresses flat behind the action",
        "stay far back and use a longer lens",
        (
            "work from the set's back edge, so the set runs away from the "
            "camera",
            "set the camera level and square on, with a long lens, so the "
            "background compresses flat behind the action",
            "work from far back with a long lens",
        ),
    ),
    (
        "a steep overhead shot looking almost straight down on the action, "
        "the ground filling the frame and the set cut off at its roofline",
        "work from the far side of the action, above the set",
        "put the camera high above the action, looking almost straight down "
        "on it",
        "go much higher and closer over the action",
        (
            "work from above the set's back edge, over the action",
            "place the camera high above the action, looking almost straight "
            "down on it",
            "work from high and close over the action",
        ),
    ),
    (
        "an off-centre wide frame from a diagonal, the action pushed to one "
        "edge of the picture and the set running away in strong perspective",
        "put the action at one edge of the frame, the set running away to "
        "the other",
        "set the camera at waist height on a diagonal, so the action sits "
        "off-centre and the set runs away in perspective",
        "step back for a wider view of the set",
        (
            "place the action at one edge of the frame, with the set running "
            "away to the other",
            "set the camera at waist height on a diagonal, so the action sits "
            "off-centre and the set runs away in perspective",
            "work from a wide distance that takes in the whole set",
        ),
    ),
    (
        "a three-quarter shot from beyond the action, looking back past it at "
        "the set",
        "cross to the far side and look back past the action",
        "set the camera beyond the action at shoulder height, looking back "
        "past it at the set",
        "come closer to the action from the far side",
        (
            "stand beyond the action, across it from the set, and look back "
            "past it",
            "set the camera beyond the action at shoulder height, looking "
            "back past it at the set",
            "work close to the action from beyond it",
        ),
    ),
    (
        "a very tight close shot on the action and the surface immediately "
        "around it, the set lost behind the subject",
        "reframe sideways so the action sits off-centre in the picture",
        "put the camera at the height of the action itself, so the set is "
        "lost behind it",
        "come right in until the set is lost behind the subject",
        (
            "frame the action off-centre, with open space beside it in the "
            "picture",
            "set the camera at the height of the action itself, so the set is "
            "lost behind it",
            "work in tight until the set is lost behind the subject",
        ),
    ),
    (
        "a level profile shot from the side, the camera parallel to the "
        "set, the action crossing the frame and the set flat behind it",
        "stand side-on to the set, parallel to it",
        "set the camera level and side-on to the set, parallel to it, at "
        "the height of the action",
        "pull back to a medium distance along the set",
        (
            "stand side-on to the set, on a line parallel to it",
            "set the camera level and side-on to the set, at the height of "
            "the action",
            "work from a medium distance along the set",
        ),
    ),
)

STORYBOARD_PANEL_STATE_HEADER = "WHERE EVERYTHING STANDS AT THIS SHOT'S FIRST FRAME:"
STORYBOARD_PANEL_STATE_RULE = (
    "Stage this frame on exactly that arrangement: every person, prop and piece "
    "of the set stands where these lines put them, in relation to each other, "
    "and nothing in the picture contradicts them. This is the shot's first "
    "frame, never its last."
)
STORYBOARD_PANEL_STATE_PREVIOUS = (
    "- The shot before this one ended with: %s. This frame opens on exactly "
    "that arrangement."
)
STORYBOARD_PANEL_STATE_START = "- At this shot's first frame: %s"
#: The template for a shot that carries on in the place the shot before it
#: ended in: the arrangement is inherited whole, and only the camera is new.
#: This is what makes the previous last frame a placement reference and
#: never a framing one.
STORYBOARD_PANEL_STATE_INHERITED = (
    "- At this shot's first frame, carrying the shot before this one's last "
    "frame: %s. Every person, prop and piece of the set is exactly where "
    "that shot left them; the camera is the only thing that has moved."
)
STORYBOARD_PANEL_STATE_JUMP_CARRIED = (
    "- At this shot's first frame, carrying the shot before the jump's last "
    "frame: %s. Every person, prop and piece of the set is where that shot "
    "left them unless this shot changes it; the camera and the hour are this "
    "scene's own."
)

#: The template the storyboards use when a place is reframed across a cut: the
#: set, the cast, the wardrobe and the light are held exactly, and only the
#: camera position, angle and focus may change. It is the same instruction a
#: reference-driven reframe prompt gives, split into slots the storyboard can
#: fill from its own shot, place and cast.
STORYBOARD_PANEL_REFRAME_HEADER = (
    "REFRAME ACROSS THE CUT (keep the exact place, cast and light; change only "
    "the camera):"
)
STORYBOARD_PANEL_REFRAME_KEEP = (
    "- Keep the exact architecture, materials, dressing, time of day, lighting "
    "and grade of the storyboard before this one, and every cast member's face, "
    "build, wardrobe, prop and object in hand exactly as that frame shows them."
)
STORYBOARD_PANEL_REFRAME_CHANGE = (
    "- Change only the camera position, the camera angle and the focus: %s."
)
STORYBOARD_PANEL_REFRAME_POSITION = (
    "- Name the new camera's place in the set's own terms -- beside a named "
    "pillar, at a doorway, along a wall, past a corner -- say which feature "
    "fills the near foreground and which way the set recedes behind it, and "
    "put each subject where that vantage sees them: near or far, left or right, "
    "profile or three-quarter. The position is a vantage on this place, never "
    "a distance measured from the old frame."
)
STORYBOARD_PANEL_REFRAME_FOCUS = (
    "- Let the nearest plane of the new setup fall into soft shallow focus "
    "while the subject stays crisp, and keep the palette, the grade and the "
    "wide aspect exactly as the storyboard before it has them."
)
STORYBOARD_PANEL_REFRAME_NEGATIVE = (
    "- Do not repeat the previous storyboard's camera position, height, side or "
    "angle, and do not copy its composition."
)

STORYBOARD_PANEL_CAMERA_HEADER = (
    "CAMERA IN THIS STORYBOARD (a new setup, not the camera of any picture "
    "attached):"
)
STORYBOARD_PANEL_CAMERA_SCRIPT_HEADER = (
    "CAMERA IN THIS STORYBOARD (the shot's own camera wins, and it is not the "
    "camera of any picture attached):"
)
STORYBOARD_PANEL_CAMERA_SCRIPT_RULE = (
    "Change everything the script leaves free. A written distance fixes the "
    "distance and nothing else: the height, the axis and the side still move. "
    "A written angle fixes the angle and nothing else: the distance, the axis "
    "and the side still move. The side of the space always moves. Never the "
    "same setup twice, and never the framing of an attached place picture."
)

STORYBOARD_PANEL_CAMERA_RULE = (
    "Change the camera from the storyboard before this one: a different "
    "distance and a different angle, and never the framing of an attached "
    "place picture. Push in, pull back, reframe, raise or lower the camera, or "
    "move round to another side of the space, and stage the action for that "
    "new setup."
)
#: Both camera forms end on the same prohibition: the place plate is the
#: storyboard before this one, and a picture is copied more readily than a
#: sentence is obeyed, so the frame is told by name what it must not repeat.
STORYBOARD_PANEL_CAMERA_SHIFT_RULE = (
    "This frame is not the storyboard before it: not its distance, not its "
    "camera height, not its side of the space and not its axis. A different "
    "camera is a different picture, not the last one regraded."
)
#: The camera is stated at the top of the prompt and again as its last line,
#: so the style, cast and reference sections in between cannot bury it.
STORYBOARD_PANEL_CAMERA_LOCK = (
    "THE CAMERA IN THIS FRAME, said once more: %s. If the picture is "
    "starting to look like the storyboard before it, the camera has not "
    "moved far enough."
)
#: The first storyboard in a place has no storyboard there before it: there
#: is no frame to move off and no predecessor to forbid by name, so its
#: camera is stated outright. Only from the second storyboard in a place does
#: the relative wording apply.
STORYBOARD_PANEL_CAMERA_FIRST_RULE = (
    "Set this camera outright and stage the action for it: its distance, its "
    "height and the side of the space it is on are this storyboard's own. "
    "This is the first storyboard in this place, so there is no earlier frame "
    "here to match or to move off."
)
STORYBOARD_PANEL_CAMERA_SCRIPT_FIRST_RULE = (
    "Draw exactly what the script names, and choose plainly what it leaves "
    "free: a written distance leaves the height and the side, a written angle "
    "leaves the distance and the side. This is the first storyboard in this "
    "place, so state that camera outright, with no earlier frame here to "
    "match or to move off."
)
STORYBOARD_PANEL_CAMERA_FIRST_SHIFT_RULE = (
    "Nothing in this frame's camera is inherited: not its distance, not its "
    "camera height, not its side of the space and not its axis. This is the "
    "first storyboard in this place, so that camera is set here, not carried "
    "in from another picture."
)
STORYBOARD_PANEL_CAMERA_FIRST_LOCK = (
    "THE CAMERA IN THIS FRAME, said once more: %s. Hold it for the whole "
    "frame: this is the first storyboard in this place, so this is the camera "
    "the place is established from."
)
#: A deliberate time jump with its own written opening is a new scene in a
#: place the film has already storyboarded. There is an earlier frame there,
#: but it belongs to another hour and the jump supplies a new arrangement, so
#: the panel sets its camera and staging outright instead of being told to
#: hold the earlier frame and change only its camera. A jump with no opening
#: uses the carry wording below instead.
STORYBOARD_PANEL_CAMERA_JUMP_RULE = (
    "Set this camera and stage the action for it: the clock has jumped to a "
    "new scene in this place, so its distance, height, side and the "
    "arrangement of the set and cast are this storyboard's own. Do not carry "
    "the earlier scene's staging or camera into this frame, and do not reframe "
    "the storyboard before the jump."
)
STORYBOARD_PANEL_CAMERA_SCRIPT_JUMP_RULE = (
    "Draw exactly what the script names, and choose plainly what it leaves "
    "free: a written distance leaves the height and the side, a written angle "
    "leaves the distance and the side. This storyboard opens a new scene after "
    "a time jump, so state that camera and this scene's own arrangement "
    "outright; nothing here is inherited from the scene before the jump."
)
STORYBOARD_PANEL_CAMERA_JUMP_SHIFT_RULE = (
    "This frame is not a continuation of the storyboard before the jump: its "
    "camera, its distance, its height, its side, its axis and the arrangement "
    "of its cast and set belong to this new scene. A time jump is a new "
    "picture, not the earlier one regraded."
)
STORYBOARD_PANEL_CAMERA_JUMP_LOCK = (
    "THE CAMERA IN THIS FRAME, said once more: %s. Hold it for this new scene: "
    "the clock has jumped, so this frame's camera and staging are its own, not "
    "the storyboard before the jump."
)
STORYBOARD_PANEL_CAMERA_JUMP_MOVE = (
    "- The rest of the camera, set for this new scene: %s."
)
STORYBOARD_PANEL_CAMERA_JUMP_SUBJECT = (
    "%s, with the rest of the camera set for this new scene: %s"
)
#: A jump with no written opening carries the same-place arrangement, but the
#: hour is still its own: the camera moves and the light changes without the
#: blocking being reset.
STORYBOARD_PANEL_CAMERA_JUMP_CARRY_KEEP = (
    "- Keep the arrangement the shot before the jump ended with: every person, "
    "prop and piece of the set stays where that shot left them unless this "
    "shot changes it. This scene's hour is its own: light and shadow are not "
    "held from the earlier hour."
)
STORYBOARD_PANEL_CAMERA_JUMP_CARRY_RULE = (
    "Change the camera from the storyboard before the jump: a different "
    "distance and a different angle, and never the framing of an attached "
    "place picture. The blocking carries; the camera and the light are this "
    "scene's own."
)
STORYBOARD_PANEL_CAMERA_SCRIPT_JUMP_CARRY_RULE = (
    "Draw exactly what the script names, and let everything it leaves free "
    "change: the blocking carries from the scene before the jump; the camera "
    "and the light are this scene's own."
)
STORYBOARD_PANEL_CAMERA_JUMP_CARRY_SHIFT_RULE = (
    "This frame continues the arrangement before the jump, not its camera or "
    "its light: the people and set stay where they were, while the camera and "
    "the hour are new."
)
STORYBOARD_PANEL_CAMERA_JUMP_CARRY_LOCK = (
    "THE CAMERA IN THIS FRAME, said once more: %s. Hold it for this scene after "
    "the jump; the blocking carries, the camera and the light do not."
)
STORYBOARD_PANEL_CAMERA_JUMP_CARRY_MOVE = (
    "- The rest of the camera, set for this scene after the jump: %s."
)
STORYBOARD_PANEL_CAMERA_JUMP_CARRY_SUBJECT = (
    "%s, with the rest of the camera set for this scene after the jump: %s"
)
#: What the beat adds beside a written camera when there is no predecessor.
STORYBOARD_PANEL_CAMERA_FIRST_MOVE = "- The rest of the camera, set outright: %s."
STORYBOARD_PANEL_CAMERA_FIRST_SUBJECT = (
    "%s, with the rest of the camera set outright: %s"
)
#: The name a place plate carries in a storyboard prompt.
STORYBOARD_PLACE_PLATE_NAME = (
    "the place from an earlier storyboard in this location, with its people "
    "cropped away"
)
STORYBOARD_SHEET_SECTION_STOPS = (
    "subject_definitions", "retention_analysis", "overall_soundscape",
    "non_diegetic_music", "shot_definitions",
)
_STORYBOARD_SHEET_SHOT_RE = re.compile(r"\[\s*shot\s+\d+\s*\]\s*", re.IGNORECASE)


def _storyboard_shot_prompts(shots, sections, values):
    """Each shot with the section prompt its own shot line is read from."""
    counts = {}
    prompts = []
    scene_times = _storyboard_scene_times(shots)
    for shot in shots or []:
        section_no = int(shot.get("section") or 1)
        counts[section_no] = counts.get(section_no, 0) + 1
        section_text = (
            sections[section_no - 1]
            if 0 < section_no <= len(sections)
            else str(values.get("prompt") or "")
        )
        line = _shot_prompt(section_text, counts[section_no])
        line = _varied_shot_prompt(line, shot)
        edited = _edited_shot_line(shot, counts[section_no])
        if edited:
            line = _replace_shot_line(line, edited)
        locked = scene_times.get(shot.get("id"), "")
        if locked:
            line = _lock_shot_heading_time(line, locked)
        elif _shot_time_jump(shot):
            # A bare "LATER" names no hour yet; the panel still should not
            # read it as one. The next shot in the run names the new hour.
            line = _strip_shot_heading_time(line)
        prompts.append((shot, line))
    return prompts


_SPATIAL_SENTENCE_RE = re.compile(
    r"(?is)\s*Spatial continuity:\s*at the first frame.*$"
)


def _storyboard_panel_text(shot, prompt):
    """One panel's description: the shot's camera, then the action it frames.

    The spatial sentence a shot line carries is left out here: the panel's own
    start/end block states the arrangement once, in its own section.
    """
    cleaned = _clean_prompt_references(prompt, []) if prompt else ""
    camera = action = ""
    for line in str(cleaned).splitlines():
        marker = _STORYBOARD_SHEET_SHOT_RE.search(line)
        if marker is None:
            continue
        camera, action = split_shot_camera(line[marker.end():])
        camera = " ".join(str(camera or "").split())
        action = _SPATIAL_SENTENCE_RE.sub("", str(action or ""))
        action = " ".join(action.split())
        break
    if not camera:
        camera = " ".join(_storyboard_camera_phrase(shot, "").split())
    if not action:
        action = " ".join(str((shot or {}).get("action") or "").split())
    parts = [
        part for part in (camera.strip(" .,;:"), action.strip(" .,;:")) if part
    ]
    text = ". ".join(parts)
    if text and text[-1] not in ".!?":
        text += "."
    return text or "the action this shot describes"


def _storyboard_sheet_excerpt(text, limit=420):
    """One anchor's text, collapsed to a single line of at most ``limit``."""
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:")
    return cut + "..."


def _storyboard_sheet_style(prompt):
    """The film's style opening: the paragraph before its first shot line."""
    body = str(prompt or "").split("integrated_multimodal_description:", 1)[-1]
    lines = []
    for line in body.splitlines():
        text = line.strip()
        if not text:
            continue
        low = text.casefold()
        if any(low.startswith(stop) for stop in STORYBOARD_SHEET_SECTION_STOPS):
            break
        if _STORYBOARD_SHEET_SHOT_RE.search(text):
            break
        lines.append(text)
    return _storyboard_sheet_excerpt(" ".join(lines))


def _storyboard_sheet_anchors(values, aspect_ratio):
    """The five continuity anchors every panel of a sheet shares."""
    values = values or {}
    return {
        "style": _storyboard_sheet_style(values.get("prompt")) or (
            "the film's own visual style, exactly as the shot descriptions "
            "establish it"
        ),
        "palette": _storyboard_sheet_excerpt(values.get("color_palette")) or (
            "one consistent grade and lighting mood, the same in every shot"
        ),
        "camera": (
            "One consistent film grade and a coherent depth of field across "
            "every panel, each framed for %s widescreen."
            % (aspect_ratio or STORYBOARD_SHEET_ASPECT)
        ),
    }


def _storyboard_sheet_reference_line(pictures, plate=False):
    """One line naming every attached picture's subject, in slot order."""
    parts = []
    index = 0
    if plate:
        index += 1
        parts.append(
            "<Picture %d> is %s" % (index, STORYBOARD_PLACE_PLATE_NAME)
        )
    for asset in pictures or ():
        index += 1
        name = " ".join(str(asset.get("name") or "").split()) or "reference"
        if asset.get("storyboard_role") == "setting":
            parts.append("<Picture %d> is the setting, %s" % (index, name))
        else:
            parts.append("<Picture %d> is %s" % (index, name))
    return "; ".join(parts) + "."


def _storyboard_panel_settings(texts, values, shots=None):
    """Each storyboard's own places, carrying the last named place forward.

    With ``shots`` supplied, a panel's place is read from that shot's place
    key -- its recorded location or scene heading -- rather than from names
    anywhere in the rendered panel text, so a street shot that mentions a
    house in passing cannot attach the house plate. A shot whose place key is
    empty is still in the place the storyboard before it was in: the last place
    named continues until another one is named. Without ``shots`` the older
    text-only citation is kept for callers that already hold a panel line.
    """
    settings = []
    carried = []
    for index, text in enumerate(texts or ()):
        cited = []
        if shots is not None:
            shot = shots[index] if index < len(shots) else None
            key = _shot_place_key(shot) if isinstance(shot, dict) else ""
            if key:
                cited = _storyboard_panel_locations(key, values)
        else:
            cited = _storyboard_panel_locations(text, values)
        if cited:
            carried = cited
        settings.append(cited or carried)
    return settings


def _storyboard_setting_stills(assets, staged=None):
    """Each location's own still, by name, for the storyboards set in it.

    A location's saved file is its orbit video; the picture a storyboard needs
    is the still that video started from, so that is what is attached. A
    still generated in this run is not committed yet, so the staged lists are
    read too, and the later list's still wins.
    """
    grouped = {}
    for source in (assets, staged or {}):
        for asset in (source or {}).get("location_list") or ():
            if not isinstance(asset, dict):
                continue
            name = " ".join(str(asset.get("name") or "").split())
            file = asset.get("image_file")
            if not name or not file:
                continue
            still = {
                "name": name,
                "file": file,
                "image_file": file,
                "url": asset.get("image_url") or "",
                "hash": asset.get("hash") or file,
                "aliases": asset.get("aliases"),
                "time_of_day": _reference_time_of_day(asset),
                "storyboard_role": "setting",
            }
            grouped.setdefault(_normalise_reference_name(name), []).append(still)
    stills = {}
    for name, variants in grouped.items():
        # The last still stays the default for a caller with no scene hour;
        # the variants let a panel pick the plate made at its own hour.
        primary = dict(variants[-1])
        primary["variants"] = variants
        stills[name] = primary
    return stills


def _storyboard_still_for_time(still, time_of_day):
    """The variant of a place still made at this hour, or None.

    A night scene must not attach the daylight plate: when every variant names
    a different hour, there is no picture to attach and the prompt carries the
    setting text alone. A variant with no recorded hour may still be used, so
    projects saved before the hour was recorded keep their stills.
    """
    if not isinstance(still, dict):
        return None
    wanted = _normalise_time_of_day(time_of_day)
    if not wanted:
        return still
    variants = [v for v in (still.get("variants") or ()) if isinstance(v, dict)]
    if not variants:
        variants = [still]
    exact = [v for v in variants
             if _normalise_time_of_day(v.get("time_of_day")) == wanted]
    if exact:
        return exact[-1]
    unknown = [v for v in variants
               if not _normalise_time_of_day(v.get("time_of_day"))]
    return unknown[-1] if unknown else None


def _storyboard_panel_pictures(panel_texts, references, settings=(), stills=None,
                               times=None):
    """Each storyboard's own pictures, in slot order: its place, then its cast.

    A storyboard attaches the still of the place it is in and only the cast and
    prop pictures its own line names, so a shot of one character never carries
    the rest of the cast into its render and every shot in a location shows the
    same set. ``times`` is the locked hour per panel: a place is attached only
    when its plate was made at that hour.
    """
    stills = stills or {}
    pictures = []
    for index, text in enumerate(panel_texts or ()):
        time_of_day = (times[index] if times and index < len(times) else "")
        places = []
        for name, _body in (settings[index] if index < len(settings) else ()):
            still = _storyboard_still_for_time(
                stills.get(_normalise_reference_name(name)), time_of_day,
            )
            if still is not None and still not in places:
                places.append(still)
        pictures.append(places + [
            asset for asset in references or ()
            if _storyboard_sheet_cites_pictures(text, asset)
        ])
    return pictures


#: A list entry is written to render its own reference picture: a character as
#: a four-panel sheet on a studio backdrop, a place as an empty, locked-off
#: still. A storyboard quotes those entries for who is in the frame and what
#: the place is made of, and when the reference's own picture words came with
#: them the storyboard was asked to draw that picture instead of the shot:
#: every storyboard came back as a character turnaround on a bare mid-grey
#: backdrop, dead-on at eye level, with no set in the frame. These are the
#: sentences a storyboard never inherits.
_STORYBOARD_REFERENCE_ONLY_RE = re.compile(
    r"character reference sheet|four[-\s]panel|four panels|vertical bars|"
    r"synchroni[sz]ed panels|panel layout|each view contains|"
    r"identical in every panel|the identical subject|"
    r"full[-\s]body (?:front|side|rear)|"
    r"side profile|frontal view|rear view|"
    r"close[-\s]up of the (?:subject's )?face|"
    r"studio backdrop|mid[-\s]grey|neutral gr[ae]y|seamless [^.]*backdrop|"
    r"neutral standing pose|standing pose|soft even (?:studio )?lighting|"
    r"lit flat and evenly|both hands (?:are )?(?:visible and )?empty|"
    r"the subject stands alone|zero background clutter|"
    r"no people, animals|nothing but the subject and (?:their|the) wardrobe|"
    r"frozen still frame|camera (?:is )?locked off|"
    r"nothing in the frame moves|empty set|"
    r"clean character concept design|hyper[-\s]detailed texture",
    re.IGNORECASE,
)
#: A sentence that is only the reference's own camera, which a storyboard
#: replaces with its own.
_STORYBOARD_REFERENCE_CAMERA_RE = re.compile(
    r"^(?:the\s+)?(?:camera|shot)\b", re.IGNORECASE,
)
#: The camera lead of an otherwise descriptive sentence: "A locked-off,
#: eye-level wide shot frames ..." describes the set through that reference's
#: lens, and the storyboard's own camera frames it instead.
_STORYBOARD_REFERENCE_CAMERA_LEAD_RE = re.compile(
    r"^(?:an?|the)\s+(?:[\w'-]+,?\s+){0,6}?\b(?:shot|view)\b\s+"
    r"(?:frames?|captures?|shows?|looks? at|holds? on)\s+",
    re.IGNORECASE,
)


def _storyboard_sentence_case(text):
    """Capitalise a trimmed sentence, keeping a leading article lower.

    Stripping "A locked-off, eye-level wide shot frames" leaves "a
    rain-soaked alley ...", which is a clause after the place name, not a
    new sentence, so its article stays lower case.
    """
    word = str(text or "").split(" ", 1)[0]
    if word in ("a", "an", "the", "its", "their"):
        return text[:1].lower() + text[1:]
    return text[:1].upper() + text[1:]


def _storyboard_reference_prose(text, limit=320):
    """Identity, wardrobe and materials of a list entry, never its own render.

    A ``character_list`` entry is a prompt for a four-panel character sheet on
    a studio backdrop, and a ``location_list`` entry for an empty, locked-off
    still of a set. Quoted whole into a storyboard they asked for exactly that
    picture, so the film's storyboards came back as character turnarounds on a
    bare backdrop. Only the sentences that say who a person is, what they wear
    and what a place is made of are kept: the panel layout, the studio
    backdrop and pose, the empty-set and still-frame sentences and the
    reference's own camera are dropped, and with them the film's style prefix,
    which the storyboard already carries as its own style and camera anchors.
    """
    text = str(text or "")
    marker = re.search(r"\[\s*shot\s+\d+\s*\]", text, re.IGNORECASE)
    if marker:
        text = text[marker.end():]
    text = re.split(
        r"\b(?:subject_definitions|retention_analysis|overall_soundscape|"
        r"non_diegetic_music|shot_definitions)\s*:",
        text, flags=re.IGNORECASE,
    )[0]
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
        sentence = sentence.strip(" |")
        if not sentence:
            continue
        if _STORYBOARD_REFERENCE_ONLY_RE.search(sentence):
            continue
        if _STORYBOARD_REFERENCE_CAMERA_RE.match(sentence):
            continue
        lead = _STORYBOARD_REFERENCE_CAMERA_LEAD_RE.match(sentence)
        if lead:
            sentence = sentence[lead.end():].strip()
            if not sentence:
                continue
            sentence = _storyboard_sentence_case(sentence)
        kept.append(sentence)
    prose = _storyboard_sheet_excerpt(" ".join(kept), limit)
    if prose.endswith(".") and not prose.endswith("..."):
        prose = prose[:-1]
    return prose


def _storyboard_panel_citations(text, values, key):
    """The entries of one registered list that a panel line names.

    Only the entries the line itself cites are returned, so a shot of one
    person in one place is written as that, not as the whole film's cast and
    every location it has.
    """
    cited = []
    normalised = _normalise_reference_name(text)
    for entry in _list_entries((values or {}).get(key)):
        names = [entry.get("name")]
        aliases = entry.get("aliases")
        if isinstance(aliases, (list, tuple)):
            names.extend(aliases)
        name = next(
            (
                " ".join(str(candidate or "").split())
                for candidate in names
                if _storyboard_sheet_cites(normalised, candidate)
            ),
            "",
        )
        if not name:
            continue
        # A list entry's prompt keeps its leading marker; a prompt line is
        # written with the definition only.
        body = _storyboard_reference_prose(
            entry.get("prompt") or entry.get("legacy_name") or "",
        )
        cited.append((name, body.lstrip("|").strip()))
    return cited


def _storyboard_citation_names(cited):
    """A panel's own cited entries, as name-and-definition phrases."""
    parts = []
    for name, body in cited:
        if not body or body.casefold().startswith(name.casefold()):
            parts.append(body or name)
        else:
            parts.append("%s, %s" % (name, body))
    return "; ".join(parts)


def _storyboard_panel_cast(text, values):
    """The registered characters one panel line names, with their definitions.

    The number returned is the same number the face guard holds the render to.
    """
    return _storyboard_panel_citations(text, values, "character_list")


def _shot_contains_characters(text, values):
    """True when a shot's own text names a registered character.

    With no registered cast there is nothing to compare against, so every shot
    counts as one with a character and smart mode keeps the detailer on.
    """
    if not _list_entries((values or {}).get("character_list")):
        return True
    return bool(_storyboard_panel_cast(text, values))


def _shot_face_detailer(settings, shot_prompt, values, shot=None):
    """Whether one shot runs the face detailer.

    Enable Face Detailer alone decides the normal mode. With smart mode on, a
    shot that names no registered character skips the pass; a film with no
    registered cast keeps it, because every shot may still show a face.
    """
    settings = settings if isinstance(settings, dict) else {}
    if not bool(settings.get("enable_face_detailer", False)):
        return False
    if not bool(settings.get("face_detailer_smart", False)):
        return True
    text = shot_prompt or str((shot or {}).get("prompt") or "")
    return _shot_contains_characters(text, values)


def _storyboard_panel_locations(text, values):
    """The registered locations one panel line names, with their definitions."""
    return _storyboard_panel_citations(text, values, "location_list")


def _storyboard_cast_line(cast):
    """One panel's cast, as the exact count and names its prompt states."""
    if not cast:
        return STORYBOARD_PANEL_ANONYMOUS_CAST
    return "Exactly %d person%s in this frame: %s." % (
        len(cast), "" if len(cast) == 1 else "s",
        _storyboard_citation_names(cast),
    )


def _storyboard_setting_line(locations):
    """One panel's setting: only the places its own line names."""
    if not locations:
        return STORYBOARD_PANEL_ANONYMOUS_SETTING
    return _storyboard_citation_names(locations) + "."


def _storyboard_panel_camera(cell):
    """The camera setup one storyboard is drawn at.

    The beats are walked one storyboard at a time, so two neighbours in a
    location never share a distance or an angle, and the choice is a pure
    function of the storyboard's place in the batch: no random state, and the
    same storyboard is drawn at the same setup on every run. A shot line that
    writes its own camera keeps it; this setup is then replaced by the beat's
    move, which still moves the height, the distance and the side, or by the
    beat's absolute phrasing when the storyboard is the first in its place.
    """
    beats = STORYBOARD_CAMERA_BEATS
    if not beats:
        return ""
    return beats[int(cell) % len(beats)][0]


#: The camera words a shot line can fix. A written distance ("Wide shot") is a
#: distance the beat must keep; a written angle ("Low angle") is an angle it
#: must keep, and only the other dimension is then free to move.
_STORYBOARD_CAMERA_DISTANCE_WORDS = (
    "wide", "establishing", "medium", "mid", "close", "tight", "detail",
    "insert", "macro", "two-shot", "two shot", "full shot", "long shot",
    "cowboy",
)
_STORYBOARD_CAMERA_ANGLE_WORDS = (
    "angle", "overhead", "top-down", "top down", "aerial", "bird's-eye",
    "worm's-eye", "dutch", "low", "high", "level", "eye-level", "eye level",
    "ground", "profile", "side-on", "side on", "reverse", "frontal",
    "straight-on", "three-quarter", "three quarter", "tilt",
)


def _storyboard_script_camera_kind(camera):
    """What a written camera fixes: (distance, angle), as booleans.

    "Wide shot" fixes a distance, "Low angle" an angle, "Low wide angle" both.
    The beat may then move only what the line leaves free.
    """
    text = " ".join(str(camera or "").lower().split())
    if not text:
        return False, False

    def fixes(words):
        return any(
            re.search(r"\b%s\b" % re.escape(word), text) for word in words
        )

    return (
        fixes(_STORYBOARD_CAMERA_DISTANCE_WORDS),
        fixes(_STORYBOARD_CAMERA_ANGLE_WORDS),
    )


def _storyboard_state_lines(start_state, previous_end_state="", inherited=False,
                            jump=False):
    """The arrangement one storyboard is staged on: where its frame opens.

    A storyboard is a single frame -- this shot's first -- so the shot's own
    last-frame field is never drawn into the picture. That text is the placement
    reference the next shot's storyboard inherits (see
    `_storyboard_continuity_states`), while the shot render still states both
    ends so H3 animates from one to the other. ``inherited`` marks an
    arrangement that is the previous shot's own last frame: it is stated as
    this frame's placement, with the camera as the only thing that moved, so
    the blocking carries across the cut and the old framing does not.
    """
    def clean(value):
        return " ".join(str(value or "").split()).strip(" .;,")

    start, previous = clean(start_state), clean(previous_end_state)
    if not (start or previous):
        return []
    lines = [STORYBOARD_PANEL_STATE_HEADER]
    if inherited and start:
        lines.append(
            (STORYBOARD_PANEL_STATE_JUMP_CARRIED if jump
             else STORYBOARD_PANEL_STATE_INHERITED) % start
        )
    else:
        if previous:
            lines.append(STORYBOARD_PANEL_STATE_PREVIOUS % previous)
        if start:
            lines.append(STORYBOARD_PANEL_STATE_START % start)
    lines.append(STORYBOARD_PANEL_STATE_RULE)
    return lines


def _storyboard_reframe_lines(change):
    """The keep-the-set / move-only-the-camera block for a later frame in a place."""
    lines = [STORYBOARD_PANEL_REFRAME_HEADER, STORYBOARD_PANEL_REFRAME_KEEP]
    change = " ".join(str(change or "").split()).strip(" .;,")
    if change:
        lines.append(STORYBOARD_PANEL_REFRAME_CHANGE % change)
    lines.extend([
        STORYBOARD_PANEL_REFRAME_POSITION,
        STORYBOARD_PANEL_REFRAME_FOCUS,
        STORYBOARD_PANEL_REFRAME_NEGATIVE,
    ])
    return lines


#: The scene heading a shot line opens with, read back for a shot that
#: carries no place field of its own.
_PLACE_HEADING_RE = re.compile(
    r"^\s*((?:INT\.|EXT\.|INT\./EXT\.|EXT\./INT\.|I/E\.|EST\.)[^.]{0,80}?"
    r"(?:DAY|NIGHT|DAWN|DUSK|CONTINUOUS|LATER|MORNING|AFTERNOON|EVENING|"
    r"MIDNIGHT|MAGIC HOUR))",
    re.IGNORECASE,
)


#: The time of day a scene heading ends with. The place a shot plays in is the
#: heading without it: "EXT. HOUSE - NIGHT" and "EXT. HOUSE - DAY" are one set,
#: and a time change between them is not a cut to another place.
_SCENE_TIME_SUFFIX_RE = re.compile(
    r"\s*[-\u2013\u2014]\s*(?:DAY|NIGHT|DAWN|DUSK|CONTINUOUS|LATER|MORNING|"
    r"AFTERNOON|EVENING|MIDNIGHT|MAGIC HOUR)\s*$",
    re.IGNORECASE,
)
#: Only a real hour can be locked across a run: "LATER" and "CONTINUOUS"
#: say when a scene follows, not what light it plays in.
_SCENE_TIME_OF_DAY_RE = re.compile(
    r"[-\u2013\u2014]\s*(DAY|NIGHT|DAWN|DUSK|MORNING|AFTERNOON|EVENING|"
    r"MIDNIGHT|MAGIC HOUR)\s*$",
    re.IGNORECASE,
)
#: An explicit time jump in a heading ("- LATER", "- NEXT MORNING", ...).
#: Unlike a bare hour change in one place, this is the writer saying the clock
#: moved, so it starts a new time run instead of being locked to the hour
#: before it.
_TIME_WORD = r"(?:MORNING|AFTERNOON|EVENING|NIGHT|DAY|DAWN|DUSK)"
_TIME_JUMP_PHRASE = (
    r"(?:(?:THE\s+)?(?:NEXT|FOLLOWING)\s+%s"
    r"|(?:A\s+)?(?:MOMENTS?\s+)?LATER(?:\s+THAT\s+(?:SAME\s+)?%s)?)"
    % (_TIME_WORD, _TIME_WORD)
)
_SCENE_TIME_JUMP_RE = re.compile(
    r"\s*[-\u2013\u2014]\s*(?P<jump>%s)\s*$" % _TIME_JUMP_PHRASE,
    re.IGNORECASE,
)
#: The same jump as a bare slug at the start of a shot line ("LATER. ...").
_LEADING_TIME_JUMP_RE = re.compile(
    r"^\s*(?P<jump>%s)\s*(?=[.:]|$)" % _TIME_JUMP_PHRASE,
    re.IGNORECASE,
)


def _place_without_time(value):
    """A heading's place, with its time-of-day or jump suffix removed.

    A deliberate jump ("- LATER", "- NEXT MORNING") is part of the time, not
    the place, so the shots either side of it still compare as the same set.
    """
    text = " ".join(str(value or "").split())
    while text:
        stripped = _SCENE_TIME_SUFFIX_RE.sub(
            "", _SCENE_TIME_JUMP_RE.sub("", text)
        ).strip()
        if stripped == text:
            break
        text = stripped
    return text


def _shot_place_key(shot):
    """The place a shot plays in, as text two shots can be compared on.

    The breakdown records a location and the planner keeps the scene heading
    each shot line opened with; either one names the place. The heading's time
    of day is not part of the place: the same set at night and at day is the
    same place, so continuity applies across an hour that changes between cuts.
    A shot with no place at all is "unknown", never "elsewhere": continuity only
    acts on two known places.
    """
    if not isinstance(shot, dict):
        return ""
    for field in ("location", "heading"):
        value = " ".join(str(shot.get(field) or "").split()).upper()
        if value:
            return _place_without_time(value).upper()
    for field in ("action", "description", "prompt"):
        found = _PLACE_HEADING_RE.match(str(shot.get(field) or ""))
        if found:
            return _place_without_time(found.group(1)).upper()
    return ""


def _jump_time_of_day(found):
    """The hour a "NEXT MORNING"-style jump names, or "" for a bare "LATER"."""
    words = str(found.group("jump") or "").upper().split()
    for word in ("MORNING", "AFTERNOON", "EVENING", "NIGHT", "DAY", "DAWN", "DUSK"):
        if word in words:
            return word
    return ""


def _shot_time_of_day(shot):
    """The time of day a shot's scene heading names, or ""."""
    if not isinstance(shot, dict):
        return ""
    for field in ("heading", "action", "description"):
        value = str(shot.get(field) or "")
        heading, _rest = split_scene_heading(value)
        if heading:
            jumped = _SCENE_TIME_JUMP_RE.search(heading)
            if jumped is not None:
                implied = _jump_time_of_day(jumped)
                if implied:
                    return implied
            found = _SCENE_TIME_OF_DAY_RE.search(heading)
            if found is not None:
                return found.group(1).upper()
            continue
        leading = _LEADING_TIME_JUMP_RE.match(value)
        if leading is not None:
            implied = _jump_time_of_day(leading)
            if implied:
                return implied
    return ""


def _shot_time_jump(shot):
    """True when a shot explicitly moves the clock to a later scene."""
    if not isinstance(shot, dict):
        return False
    for field in ("heading", "action", "description"):
        value = str(shot.get(field) or "")
        heading, _rest = split_scene_heading(value)
        if heading:
            if _SCENE_TIME_JUMP_RE.search(heading) is not None:
                return True
        elif _LEADING_TIME_JUMP_RE.match(value) is not None:
            return True
    return False


#: The hours a saved location plate can say it was made at, normalised so a
#: daylight plate and a day heading compare as the same hour.
_TIME_OF_DAY_ALIASES = {
    "DAY": "DAY", "DAYLIGHT": "DAY", "SUNLIGHT": "DAY",
    "NIGHT": "NIGHT", "NIGHTTIME": "NIGHT", "MOONLIGHT": "NIGHT",
    "DAWN": "DAWN", "DUSK": "DUSK", "MORNING": "MORNING",
    "AFTERNOON": "AFTERNOON", "EVENING": "EVENING",
    "MIDNIGHT": "MIDNIGHT", "MAGIC HOUR": "MAGIC HOUR",
}
_REFERENCE_TIME_WORD_RE = re.compile(
    r"\b(DAYLIGHT|SUNLIGHT|NIGHTTIME|MOONLIGHT|NIGHT|DAY|DAWN|DUSK|MORNING|"
    r"AFTERNOON|EVENING|MIDNIGHT|MAGIC HOUR)\b",
    re.IGNORECASE,
)


def _normalise_time_of_day(value):
    """One canonical hour for a heading, a saved plate or its words."""
    text = " ".join(str(value or "").split()).upper()
    return _TIME_OF_DAY_ALIASES.get(text, "")


def _reference_time_of_day(value):
    """The hour a saved location reference was made at, when it says one."""
    if isinstance(value, dict):
        for field in ("time_of_day", "scene_time", "time"):
            hour = _normalise_time_of_day(value.get(field))
            if hour:
                return hour
        text = str(value.get("prompt") or value.get("name") or "")
    else:
        text = str(value or "")
    heading, _rest = split_scene_heading(text)
    if heading:
        hour = _shot_time_of_day({"heading": heading})
        if hour:
            return hour
    hours = {
        _TIME_OF_DAY_ALIASES.get(match.group(1).upper(), "")
        for match in _REFERENCE_TIME_WORD_RE.finditer(text)
    }
    hours.discard("")
    return next(iter(hours)) if len(hours) == 1 else ""


def _location_time_matches(asset_time, wanted):
    """True when a plate may light a shot at ``wanted``; unknown plates pass."""
    wanted = _normalise_time_of_day(wanted)
    if not wanted:
        return True
    asset_time = _normalise_time_of_day(asset_time)
    return not asset_time or asset_time == wanted


def _locked_location_times(shots, scene_times, name, unique=True):
    """Every locked hour the shots set in one place play at, in shot order.

    Only the shot's place key counts: its recorded location or the scene
    heading its line opens with. A place named in passing in the action or the
    prompt does not put the shot there, so it must not add an hour -- or an
    extra plate -- to the place's run.
    """
    key = _normalise_reference_name(name)
    if not key:
        return []
    hours = []
    for shot in shots or ():
        if not isinstance(shot, dict):
            continue
        place = _normalise_reference_name(_shot_place_key(shot))
        if not place or key not in place:
            continue
        hour = ((scene_times or {}).get(shot.get("id"))
                or _shot_time_of_day(shot))
        if hour:
            hours.append(hour)
    if unique:
        return list(dict.fromkeys(hours))
    return hours


def _locked_location_time(shots, scene_times, name):
    """The locked hour the shots in one place agree on, for its plate."""
    hours = _locked_location_times(shots, scene_times, name, unique=False)
    if not hours:
        return ""
    # The first time is the tie-breaker; this is the fallback for a caller
    # that needs one hour, while generation makes a plate for every hour.
    return max(dict.fromkeys(hours), key=hours.count)


def _location_plate_entries(entries, shots, scene_times):
    """One location entry per locked hour, so no run is left without a plate.

    A place used at night and again at day is two plates of the same set, not
    one plate at its majority hour. The entries keep the place's own name so
    the storyboard and shot reference selectors can still match the place and
    pick the variant made at the shot's hour.
    """
    plates = []
    for entry in entries or ():
        if not isinstance(entry, dict):
            continue
        if _normalise_time_of_day(entry.get("time_of_day")):
            plates.append(entry)
            continue
        hours = _locked_location_times(shots, scene_times, entry.get("name"))
        if not hours:
            plates.append(entry)
            continue
        for hour in hours:
            plate = dict(entry)
            plate["time_of_day"] = hour
            plates.append(plate)
    return plates


def _location_hour_label(entry):
    """The hour suffix for a location log line, or ""."""
    hour = _normalise_time_of_day(entry.get("time_of_day"))
    return (" at %s" % hour) if hour else ""


def _with_location_time(asset, time_of_day):
    """Record the hour a saved location plate was made at."""
    hour = _normalise_time_of_day(time_of_day)
    if not isinstance(asset, dict) or not hour or asset.get("time_of_day"):
        return asset
    asset = dict(asset)
    asset["time_of_day"] = hour
    return asset


def _location_time_prompt(prompt, time_of_day):
    """Put the scene's locked hour into a location reference's own prompt."""
    hour = _normalise_time_of_day(time_of_day)
    if not hour:
        return prompt
    if hour == "NIGHT":
        clause = (
            "Time of day: NIGHT. The set is lit at night: no daylight is "
            "present, the windows are dark unless lit from inside, and every "
            "light and shadow belongs to the night."
        )
    elif hour == "DAY":
        clause = (
            "Time of day: DAY. The set is lit by daylight, with the sun's "
            "direction and shadows reading as day."
        )
    else:
        clause = (
            "Time of day: %s. Every light, window and shadow in the set reads "
            "as %s, never another hour." % (hour, hour)
        )
    text = str(prompt or "")
    marker = ""
    try:
        from .nodes_writing import LOCATION_REFERENCE_CAMERA_SUFFIX
        marker = str(LOCATION_REFERENCE_CAMERA_SUFFIX or "").strip()
    except ImportError:
        marker = ""
    if marker and marker in text:
        return text.replace(marker, clause + "\n\n" + marker, 1)
    return text.rstrip() + "\n\n" + clause


def _storyboard_scene_times(shots):
    """The time of day each shot plays in, locked across a continuous place.

    A shot that continues the place the one before it was in keeps that run's
    first time of day, whatever its own heading says: otherwise a heading whose
    hour changes between two cuts renders the same scene at night and then at
    day. A change of place starts a new run; a shot with no known place is not
    elsewhere, so it joins the run around it instead of resetting it. A heading
    that says the clock jumps ("- LATER", "- NEXT MORNING") starts a new run at
    the hour it names instead of keeping the earlier one.

    A new prompt section ("|") is a clear scene boundary too: its first named
    hour starts a fresh run, so a deliberate night-to-day cut can open a scene
    even at the same set. An hour flip inside one section is still an accident
    between continuous shots and stays locked.

    A place's hour is also remembered across the whole film, so returning to a
    set later keeps the hour the film already established there when the
    returning heading names none. A heading that names an hour is the writer
    changing the light on purpose, and starts the return at that hour.
    """
    times = {}
    place = ""
    locked = ""
    remembered = {}
    previous_section = None
    fresh_section = False
    for shot in shots or ():
        if not isinstance(shot, dict):
            continue
        section = shot.get("section")
        try:
            section = int(section)
        except (TypeError, ValueError):
            section = None
        if (previous_section is not None and section is not None
                and section != previous_section):
            fresh_section = True
        key = _shot_place_key(shot)
        own = _shot_time_of_day(shot)
        jumped = _shot_time_jump(shot)
        # A named hour at the head of a new section is a clear new scene; a
        # flip within one section is not.
        reset = jumped or (fresh_section and bool(own))
        if not key:
            # An unknown place is not elsewhere: a close-up with no heading
            # neither starts nor ends a run, so the place around it keeps its
            # hour and the shot itself joins that hour. A jump named by the
            # shot itself ("LATER. ...") still starts a new run.
            if reset:
                # The shot moves the clock without naming a set; the place
                # around it is still the run that follows.
                locked = own
                if own:
                    fresh_section = False
            times[shot.get("id")] = locked or own
        else:
            if key != place or reset:
                place = key
                # A return to a set whose hour is already known keeps it when
                # this heading names none; a jump with no hour still clears
                # the run, exactly as a jump inside one continuous scene does.
                remembered_hour = remembered.get(key, "") if not jumped else ""
                locked = own or remembered_hour
                if own:
                    fresh_section = False
            elif not locked:
                locked = own or remembered.get(key, "")
            if locked:
                remembered[key] = locked
            times[shot.get("id")] = locked or own
        previous_section = section
    return times


def _storyboard_scene_breaks(shots, scene_times=None):
    """Shots that open a new prompt section at a different hour.

    A new "|" section is a scene boundary, but it is a full break only when its
    first named hour differs from the hour the previous section was playing in:
    a new section that stays at the same hour is still a continuous scene. The
    break belongs to the shot that supplies the section's first named hour, so
    a headingless opener does not hide it.
    """
    shots = [shot for shot in shots or () if isinstance(shot, dict)]
    if scene_times is None:
        scene_times = _storyboard_scene_times(shots)
    breaks = set()
    previous_section = None
    previous_hour = ""
    fresh_section = False
    for shot in shots:
        section = shot.get("section")
        try:
            section = int(section)
        except (TypeError, ValueError):
            section = None
        if (previous_section is not None and section is not None
                and section != previous_section):
            fresh_section = True
        own = _shot_time_of_day(shot)
        hour = (scene_times or {}).get(shot.get("id"), "") or own
        if fresh_section and own:
            if previous_hour and own != previous_hour:
                breaks.add(shot.get("id"))
            fresh_section = False
        if hour:
            previous_hour = hour
        previous_section = section
    return breaks


def _storyboard_hour_changes(shots, scene_times=None):
    """Shots whose locked hour differs from the shot immediately before them."""
    shots = [shot for shot in shots or () if isinstance(shot, dict)]
    if scene_times is None:
        scene_times = _storyboard_scene_times(shots)
    changes = set()
    previous_hour = ""
    for shot in shots:
        hour = ((scene_times or {}).get(shot.get("id"))
                or _shot_time_of_day(shot))
        if hour and previous_hour and hour != previous_hour:
            changes.add(shot.get("id"))
        if hour:
            previous_hour = hour
    return changes


def _storyboard_continuity_states(shots, scene_breaks=None):
    """Where each shot starts and ends, plus the arrangement it inherits.

    A shot that continues in the place the previous shot ended in opens on that
    shot's last-frame arrangement, whether or not it wrote an opening of its
    own: the previous last frame is binding placement, and only the camera may
    differ. A shot that cuts to another place keeps its own opening. A shot
    whose place cannot be read is not elsewhere: a headingless close-up joins
    the run it sits in, inherits the arrangement, and leaves the last known
    place in place for the shot after it. A deliberate time jump only resets
    the time run: it keeps the same-place arrangement unless it writes an
    opening of its own. A new "|" section whose first named hour differs is a
    full scene break, so it always keeps its own opening.
    """
    from .nodes_writing import _camera_angle

    def angle_of(shot):
        camera = " ".join(str((shot or {}).get("camera") or "").split())
        return _camera_angle(camera)[0] if camera else None

    states = {}
    previous_end = ""
    previous_place = ""
    previous_angle = None
    shots = [shot for shot in shots or () if isinstance(shot, dict)]
    if scene_breaks is None:
        scene_breaks = _storyboard_scene_breaks(shots)
    scene_breaks = set(scene_breaks or ())
    for shot in shots:
        if not isinstance(shot, dict):
            continue
        start = " ".join(str(shot.get("start_state") or "").split())
        end = " ".join(str(shot.get("end_state") or "").split())
        place = _shot_place_key(shot)
        jumped = _shot_time_jump(shot)
        angle = angle_of(shot)
        # An unknown place is not elsewhere: it belongs to the place run it
        # sits in, so it inherits that run's arrangement and does not replace
        # the last known place for the shot that follows it.
        continued_place = place or previous_place
        broke = shot.get("id") in scene_breaks
        # A jump only moves the clock: its arrangement continues unless the
        # shot writes its own opening. A full section break always resets.
        jump_keeps_opening = not jumped or not start
        inherited = bool(
            previous_end and continued_place and previous_place
            and continued_place == previous_place
            and jump_keeps_opening and not broke
        )
        opening = previous_end if inherited else start
        # The reverted writer no longer names frame directions: an inherited
        # last frame keeps the wording it was written with.
        states[shot.get("id")] = {
            # The inherited arrangement replaces the shot's own opening text:
            # two descriptions of the same frame only invite the model to pick
            # the wrong one.
            "start_state": opening,
            "end_state": end,
            "inherited": inherited,
            "previous_end_state": (
                previous_end
                if (previous_end and not inherited and not start
                    and not jumped and not broke)
                else ""
            ),
        }
        if end:
            previous_end = end
        previous_place = place or previous_place
        previous_angle = angle
    return states


_SHOT_LINE_MARKER_RE = re.compile(r"\[\s*shot\s+\d+\s*\]", re.IGNORECASE)


def _replace_shot_line(text, line):
    """Swap the first ``[Shot N]`` line of a prompt for a rebuilt one.

    A prompt with no shot line at all gets the rebuilt line appended, so an
    edited description is never silently dropped.
    """
    text = str(text or "")
    marker = _SHOT_LINE_MARKER_RE.search(text)
    if marker is None:
        return (text.rstrip() + "\n" + str(line)) if text.strip() else str(line)
    end = text.find("\n", marker.end())
    end = len(text) if end < 0 else end
    return text[:marker.start()] + str(line) + text[end:]


def _varied_shot_prompt(prompt, shot, shot_number=None):
    """Write the plan's own camera into this shot's line, when it moved.

    The line in the screenplay still carries the camera the writer gave the
    shot; the plan's camera is that same phrase unless the cut settled it
    somewhere else. Leaving the old phrase in place would feed H3 the camera
    the shot no longer renders from, so only the camera phrase is replaced:
    the heading, the action, the continuity clause and the spatial sentence
    stay exactly as the prompt has them.
    """
    planned = " ".join(str((shot or {}).get("camera") or "").split())
    if not planned.strip(" .,;:"):
        return prompt
    lines = str(prompt or "").split("\n")
    for index, line in enumerate(lines):
        marker = _STORYBOARD_SHOT_MARKER_RE.match(line)
        if marker is None:
            continue
        if shot_number is not None:
            # In a scene prompt several shot lines share one text; only the
            # line this shot owns may take its planned camera.
            numbered = re.match(r"\s*\[\s*shot\s+(\d+)", line, re.IGNORECASE)
            if numbered is None or int(numbered.group(1)) != int(shot_number):
                continue
        rest = line[marker.end():]
        current, _action = split_shot_camera(rest)
        if not current:
            # The line names no camera, so the plan's fallback is inserted
            # instead of swapped: left out, the line would reach H3 with no
            # framing at all and two such cuts could match. The heading and
            # the action keep their own wording around it.
            heading, _line = split_scene_heading(" ".join(rest.split()))
            opening = 0
            if heading:
                found = re.search(
                    r"\s+".join(re.escape(word) for word in heading.split()),
                    rest, re.IGNORECASE,
                )
                if found is None:
                    return prompt
                opening = found.end()
            tail = rest[opening:].lstrip(" .,;:\u2013\u2014").strip()
            if not tail:
                return prompt
            if re.match(r"(?i)^as\s+", tail):
                tail = tail[3:].lstrip()
            prefix = rest[:opening].rstrip(" .,;:\u2013\u2014")
            body = planned.rstrip(" .,;:")
            head = line[:marker.end()]
            if prefix:
                lines[index] = "%s%s. %s as %s" % (head, prefix, body, tail)
            else:
                lines[index] = "%s %s as %s" % (head.rstrip(), body, tail)
            return "\n".join(lines)
        if (" ".join(current.split()).strip(" .,;:").casefold()
                == planned.strip(" .,;:").casefold()):
            return prompt
        # The heading opens the line and may itself carry a camera word
        # ("EXT. WIDE STREET - NIGHT"), so the camera is looked for after it.
        start = 0
        heading, _line = split_scene_heading(" ".join(rest.split()))
        if heading:
            found = re.search(
                r"\s+".join(re.escape(word) for word in heading.split()),
                rest, re.IGNORECASE,
            )
            if found is not None:
                start = found.end()
        found = re.search(
            r"\s+".join(re.escape(word) for word in current.split()),
            rest[start:], re.IGNORECASE,
        )
        if found is None:
            return prompt
        opening, closing = start + found.start(), start + found.end()
        # Only the punctuation that joined the camera to the action comes
        # off; a camera sentence keeps the full stop the action follows.
        replacement = planned.rstrip(" .,;:")
        if rest[:closing].endswith("."):
            replacement += "."
        lines[index] = (line[:marker.end()] + rest[:opening]
                        + replacement + rest[closing:])
        return "\n".join(lines)
    return prompt






def _edited_shot_line(shot, local_number):
    """One shot line rebuilt from the shot's own stored fields and its edit.

    Returns "" when the shot's description was never edited, so the planned line
    is left exactly as the writer wrote it.
    """
    if not isinstance(shot, dict) or not str(shot.get("description") or "").strip():
        return ""
    from .nodes_writing import (
        _continuity_clause,
        _lower_first,
        _shot_prompt_line,
    )

    description = str(shot.get("description") or "").strip()
    # The Shot List's description line opens with the shot type, so a rewritten
    # description can carry its own camera phrase. Only one without a camera
    # takes the shot's planned camera and separate set position, or the shot
    # would be named twice.
    has_camera = bool(split_shot_camera(description)[0])
    camera = "" if has_camera else str(shot.get("camera") or "")
    # Keep the scene heading the shot already plays in. A description that
    # opens with its own heading is left as written, exactly as the shot-list
    # formatter would leave it.
    heading = "" if split_scene_heading(description)[0] else str(shot.get("heading") or "").strip()
    line = _shot_prompt_line(
        local_number,
        camera,
        description,
        _continuity_clause(shot),
        heading=heading,
    )
    # The formatter lowercases a sentence's first letter for H3's phrasing;
    # this text is the user's own, so put its own capital back.
    lowered = _lower_first(description)
    if lowered != description and lowered in line:
        line = line.replace(lowered, description, 1)
    return line


def _storyboard_camera_block(script_camera, camera, previous=True, jump=False):
    """The camera section of one storyboard, and the line that closes it.

    A written camera is the shot's own angle or move, and the beat then only
    changes what the line leaves free; with no written camera the beat's setup
    is the frame's camera. ``previous`` is False for the first storyboard in a
    place: there is no storyboard there before it, so its camera is set
    outright -- the beat's absolute phrasing, never its move -- instead of
    being described as a move off a frame that was never drawn. From the second
    storyboard in a place onward every form ends on the same prohibition,
    because the storyboard before it is attached as a place plate and a
    picture carries a camera more readily than a sentence does. ``jump`` is a
    deliberate time jump: one that inherits the same-place arrangement carries
    that arrangement while changing the camera and the light; one with its own
    opening sets its stage outright. Neither is told to hold the earlier hour's
    light or to change only the camera.
    """
    script = " ".join(str(script_camera or "").split())
    setup = " ".join(str(camera or "").split())
    if jump and previous:
        rule = STORYBOARD_PANEL_CAMERA_JUMP_CARRY_RULE
        script_rule = STORYBOARD_PANEL_CAMERA_SCRIPT_JUMP_CARRY_RULE
        shift_rule = STORYBOARD_PANEL_CAMERA_JUMP_CARRY_SHIFT_RULE
        lock = STORYBOARD_PANEL_CAMERA_JUMP_CARRY_LOCK
    elif jump:
        rule = STORYBOARD_PANEL_CAMERA_JUMP_RULE
        script_rule = STORYBOARD_PANEL_CAMERA_SCRIPT_JUMP_RULE
        shift_rule = STORYBOARD_PANEL_CAMERA_JUMP_SHIFT_RULE
        lock = STORYBOARD_PANEL_CAMERA_JUMP_LOCK
    else:
        rule = (
            STORYBOARD_PANEL_CAMERA_RULE if previous
            else STORYBOARD_PANEL_CAMERA_FIRST_RULE
        )
        script_rule = (
            STORYBOARD_PANEL_CAMERA_SCRIPT_RULE if previous
            else STORYBOARD_PANEL_CAMERA_SCRIPT_FIRST_RULE
        )
        shift_rule = (
            STORYBOARD_PANEL_CAMERA_SHIFT_RULE if previous
            else STORYBOARD_PANEL_CAMERA_FIRST_SHIFT_RULE
        )
        lock = (
            STORYBOARD_PANEL_CAMERA_LOCK if previous
            else STORYBOARD_PANEL_CAMERA_FIRST_LOCK
        )
    if script:
        change = _storyboard_camera_change(camera, script, previous)
        lines = [
            STORYBOARD_PANEL_CAMERA_SCRIPT_HEADER,
            "- Script camera: %s. Draw exactly what it names -- that "
            "distance, that angle and that move -- and let everything it "
            "does not name change." % script,
        ]
        if jump and previous:
            lines.append(STORYBOARD_PANEL_CAMERA_JUMP_CARRY_KEEP)
        subject = script
        if change:
            if jump and previous:
                lines.append(STORYBOARD_PANEL_CAMERA_JUMP_CARRY_MOVE % change)
                subject = STORYBOARD_PANEL_CAMERA_JUMP_CARRY_SUBJECT % (
                    script, change,
                )
            elif jump:
                lines.append(STORYBOARD_PANEL_CAMERA_JUMP_MOVE % change)
                subject = STORYBOARD_PANEL_CAMERA_JUMP_SUBJECT % (
                    script, change,
                )
            elif previous:
                lines.append(
                    "- Moved off the previous storyboard: %s." % change
                )
                subject = "%s, and moved off the previous storyboard: %s" % (
                    script, change,
                )
            else:
                lines.append(STORYBOARD_PANEL_CAMERA_FIRST_MOVE % change)
                subject = STORYBOARD_PANEL_CAMERA_FIRST_SUBJECT % (
                    script, change,
                )
        lines.extend(["- %s" % script_rule, "- %s" % shift_rule])
        if previous and not jump:
            lines.extend(_storyboard_reframe_lines(change or script or setup))
        return lines, lock % subject
    if not setup:
        return [], ""
    lines = [
        STORYBOARD_PANEL_CAMERA_HEADER,
        "- Setup: %s." % setup,
    ]
    if jump and previous:
        lines.append(STORYBOARD_PANEL_CAMERA_JUMP_CARRY_KEEP)
    lines.extend(["- %s" % rule, "- %s" % shift_rule])
    if previous and not jump:
        lines.extend(_storyboard_reframe_lines(
            _storyboard_camera_change(camera, "", True) or setup
        ))
    return lines, lock % setup


def _storyboard_camera_change(camera, script_camera="", previous=True):
    """How the beat behind a setup states the camera a shot leaves free.

    A written camera keeps what it names and nothing else. A written distance
    is not pushed in or pulled back, so the height and the side are free; a
    written angle keeps its angle, so the distance and the side are free; a
    line that writes neither gets all three. A line that writes both still
    leaves the side of the space free, so something always moves: nine shots
    that all read "Wide shot" are nine cameras, not one camera nine times.
    ``previous`` is False for the first storyboard in a place, which has no
    frame before it: the free dimensions are then stated as the camera that is
    set, never as a move off a storyboard that was never drawn.
    """
    target = " ".join(str(camera or "").split())
    for setup, side, height, distance, first in STORYBOARD_CAMERA_BEATS:
        if setup != target:
            continue
        names_distance, names_angle = _storyboard_script_camera_kind(
            script_camera,
        )
        if previous:
            parts = []
            if not names_distance:
                parts.append(distance)
            if not names_angle:
                parts.append(height)
            parts.append(side)
            return "; ".join(parts)
        first_side, first_height, first_distance = first
        parts = []
        if not names_distance:
            parts.append(first_distance)
        if not names_angle:
            parts.append(first_height)
        parts.append(first_side)
        return "; ".join(parts)
    return ""


def _storyboard_script_camera(text):
    """The camera a shot line writes for itself, or "" when it names none.

    A written camera is the script's own instruction -- "Low angle." is not a
    suggestion -- so the storyboard keeps it and the beat only moves the
    distance and the side. Only a clause that heads a camera counts, the same
    rule the shot pipeline and the client's shot splitter use.
    """
    camera, _action = split_shot_camera(str(text or ""))
    return " ".join(str(camera or "").split()).strip(" .,;:")


def _storyboard_panel_prompt(text, anchors, pictures=(), cast=(),
                           locations=(), plate=False, camera="",
                           previous=True, start_state="",
                           previous_end_state="", inherited=False,
                           time_of_day="", jump=False, blocking=False):
    """One panel's prompt: a single frame, its own shot, cast and pictures.

    A storyboard is never described as a cell of a grid: it is one full-frame
    picture, and the prompt names only what that picture contains. ``cast``
    and ``locations`` are that panel's own cited characters and places, so
    neither the rest of the film's cast nor its other locations are named in a
    shot that does not have them. ``pictures`` are attached in slot order;
    ``camera`` is this storyboard's beat. A shot line that writes its own angle
    or move keeps it and the beat moves whatever the line leaves free;
    otherwise the beat's setup is the frame's camera. ``previous`` is False for
    the first storyboard in a place, which has nothing there before it: that
    one gets its camera set outright, and from the second storyboard in the
    place onward the prompt forces a different distance and angle from the
    storyboard before it, so a place plate carries the architecture and never
    the framing. The panel's own grade is applied whole after the render;
    no grade is inherited from the panel before it.
    """
    pictures = [asset for asset in (pictures or ()) if isinstance(asset, dict)]
    cast = list(cast or ())
    locations = list(locations or ())
    shot = " ".join(str(text or "").split())
    camera_lines, camera_lock = _storyboard_camera_block(
        _storyboard_script_camera(shot), camera, previous, jump=jump,
    )
    lines = [STORYBOARD_PANEL_INTRO, ""]
    if camera_lines:
        lines.extend(camera_lines + [""])
    hour = _normalise_time_of_day(time_of_day)
    setting_lines = [
        STORYBOARD_PANEL_SETTING_HEADER,
        _storyboard_setting_line(locations),
    ]
    if hour:
        setting_lines.append(
            "- Scene time: %s. Every light, window and shadow in this frame "
            "reads as %s; any setting reference supplies architecture and "
            "materials only, never its own hour." % (hour, hour)
        )
    lines.extend([
        "GLOBAL CONTINUITY & STYLE ANCHORS:",
        "- Visual Style: %s" % anchors["style"],
        "- Lighting & Color Palette: %s" % anchors["palette"],
        "- Camera Aesthetic: %s" % anchors["camera"],
        "",
    ] + setting_lines + [
        "",
        STORYBOARD_PANEL_CAST_HEADER,
        _storyboard_cast_line(cast),
    ])
    if cast:
        lines.append(STORYBOARD_PANEL_CAST_RULE)
    if cast or locations:
        lines.append(STORYBOARD_PANEL_FRAME_RULE)
    if pictures or plate:
        lines.extend([
            "",
            STORYBOARD_SHEET_REFERENCE_INTRO,
            "- %s" % _storyboard_sheet_reference_line(pictures, plate=plate),
            "- %s" % STORYBOARD_SHEET_REFERENCE_GUARD,
        ])
    lines.extend(["", "THE SHOT:", shot or "the action this shot describes"])
    state_lines = _storyboard_state_lines(
        start_state, previous_end_state, inherited=inherited, jump=jump,
    )
    if state_lines:
        lines.extend([""] + state_lines)
    if camera_lock:
        lines.extend(["", camera_lock])
    if blocking:
        lines.extend([
            "",
            "BLOCKING REFERENCE:",
            "- The last attached picture is %s: it fixes where every body, "
            "prop and the camera stand in this shot's first frame." % _BLOCKING_PICTURE_NAME,
            "- Keep its staging, its screen direction and its framing. Draw "
            "the real set, wardrobe and light in place of its placeholder "
            "shapes and flat colours, and never copy its primitive geometry.",
        ])
    return "\n".join(lines)


def _storyboard_sheet_cites_pictures(text, asset):
    """True when a panel line names this picture's subject or an alias."""
    if not isinstance(asset, dict):
        return False
    names = [asset.get("name")]
    aliases = asset.get("aliases")
    if isinstance(aliases, (list, tuple)):
        names.extend(aliases)
    normalised = _normalise_reference_name(text)
    return any(_storyboard_sheet_cites(normalised, name) for name in names)


def _storyboard_sheet_cites(text, name):
    """True when a panel line names a reference, singular or plural."""
    target = _normalise_reference_name(name)
    if len(target) < 2:
        return False
    return re.search(r"\b%s(?:e?s)?\b" % re.escape(target), text) is not None


def _storyboard_sheet_reference_assets(assets, panel_texts):
    """The character and prop stills this sheet's own lines cite.

    The stills of the places those lines are in are attached separately, from
    each location's own saved picture.

    The stills keep the generated list order, so a reference holds the same
    picture slot on every sheet that attaches it instead of moving with the
    batch that happens to cite it.
    """
    text = " ".join(
        " ".join(str(part or "").split()) for part in panel_texts or ()
    )
    selected = []
    for key in ("character_list", "prop_list"):
        for asset in assets.get(key) or []:
            if not isinstance(asset, dict) or not _asset_exists(asset):
                continue
            if _storyboard_sheet_cites_pictures(text, asset):
                selected.append(asset)
    return selected


def _storyboard_sheet_reference_key(pictures, chain=None):
    """What a sheet attaches, for its cache key."""
    parts = [
        "%s:%s%s" % (
            asset.get("name"), asset.get("hash") or asset.get("file"),
            (":%s" % asset.get("edit_revision"))
            if asset.get("edit_revision") else "",
        )
        for asset in pictures or ()
    ]
    if isinstance(chain, dict):
        parts.append("chain:%s:%s" % (
            chain.get("shot_id") or chain.get("name"),
            chain.get("hash") or chain.get("file"),
        ))
    return _hash_text("|".join(parts))


def _storyboard_sheet_digest(prompt, aspect_ratio, attempt, project_path,
                             reference_key=""):
    """One sheet's key: its panel prompts, its size, its pictures, its round."""
    return _hash_text("|".join((
        "storyboard-batch-v%d" % STORYBOARD_SHEET_KEY_VERSION,
        str(prompt),
        "aspect=%s" % (aspect_ratio or STORYBOARD_SHEET_ASPECT),
        "%dx%d" % (STORYBOARD_PANEL_WIDTH, STORYBOARD_PANEL_HEIGHT),
        "refs=%s" % (reference_key or ""),
        "attempt=%d" % int(attempt),
        _hash_text(project_path),
    )))


def _storyboard_sheet_seed(sheet_hash):
    """A sheet's seed, derived from its key so a rerun draws the same sheet."""
    return int(_hash_text("seed|%s" % sheet_hash)[:16], 16) % (1 << 63)


def _storyboard_panel_digest(sheet_hash, shot_id, cell, settings, aspect_ratio,
                             project_path, plate_hash="", blocking_hash=""):
    """One storyboard's key: its batch, its shot, its plate and its polish."""
    return _hash_text("|".join((
        "storyboard-v%d" % STORYBOARD_SHEET_KEY_VERSION,
        str(sheet_hash),
        str(shot_id),
        "storyboard=%02d" % (int(cell) + 1),
        _storyboard_polish_signature(settings, aspect_ratio),
        "plate=%s" % (plate_hash or ""),
        "blocking=%s" % (blocking_hash or ""),
        _hash_text(project_path),
    )))


def _storyboard_sheet_batch(batch, panel_texts, values, old, settings,
                            aspect_ratio, project_path, force=False,
                            regenerate_target="", references=(), chain=None,
                            location_stills=None, covered=(), states=None,
                            scene_times=None, scene_breaks=None):
    """One batch of up to 36 shots: each storyboard's prompt, pictures and key.

    ``covered`` is the set of place keys the run has already storyboarded: a
    batch is split by shot count, not by place, so the batch that opens in a
    place an earlier batch covered is not the first storyboard there, even
    when no place plate could be cut for it.
    """
    attempt = 0
    for shot in batch:
        cached = old.get(shot.get("id"))
        if isinstance(cached, dict):
            attempt = max(attempt, int(
                cached.get("storyboard_attempt")
                or cached.get("sheet_attempt") or 0
            ))
    if force or (
        regenerate_target
        and regenerate_target in {shot.get("id") for shot in batch}
    ):
        attempt += 1
    references = [
        asset for asset in (references or ()) if isinstance(asset, dict)
    ]
    anchors = _storyboard_sheet_anchors(values, aspect_ratio)
    texts = [str(text or "").strip() for text in panel_texts or ()]
    if scene_times is None:
        scene_times = _storyboard_scene_times(batch)
    if scene_breaks is None:
        scene_breaks = _storyboard_scene_breaks(batch, scene_times)
    scene_breaks = set(scene_breaks or ())
    times = [
        (scene_times or {}).get(shot.get("id"), "") for shot in batch
    ]
    places = _storyboard_panel_settings(texts, values, batch)
    pictures = _storyboard_panel_pictures(
        texts, references, places, location_stills, times=times,
    )
    casts = [_storyboard_panel_cast(text, values) for text in texts]
    # A storyboard has a predecessor when the run has already storyboarded its
    # place, whether that was earlier in this batch or in a batch before it:
    # only the first storyboard a place ever gets has no frame to move off, so
    # only that one sets the camera outright.
    prequels = []
    seen_places = set(covered or ())
    states = states if isinstance(states, dict) else {}
    # A clock jump and a new section that opens at another hour both leave the
    # normal previous-panel camera wording. A jump that carries its blocking
    # still has a predecessor; one with its own opening, and a section break,
    # do not.
    jumps = [
        bool(index < len(batch) and (
            _shot_time_jump(batch[index])
            or batch[index].get("id") in scene_breaks
        ))
        for index in range(len(places))
    ]
    for index, panel_places in enumerate(places):
        key = _storyboard_place_key(panel_places)
        if jumps[index]:
            # A jump that inherits the same-place arrangement keeps the
            # predecessor to carry it; one that writes its own opening, and a
            # section break, set their own stage. The place is still covered
            # for the shots that carry on after it either way.
            state = states.get(batch[index].get("id")) or {}
            prequels.append(bool(state.get("inherited")))
            if key:
                seen_places.add(key)
            continue
        if not key:
            # A line that names no place is in the place the last one named,
            # so once the run has covered any place this frame follows one.
            prequels.append(index > 0 or bool(seen_places))
            continue
        prequels.append(key in seen_places)
        seen_places.add(key)
    prompts = []
    for index, text in enumerate(texts):
        state = states.get(batch[index].get("id")) or {}
        prompts.append(_storyboard_panel_prompt(
            text, anchors, pictures[index], casts[index], places[index],
            camera=_storyboard_panel_camera(index),
            previous=prequels[index],
            start_state=state.get("start_state", ""),
            previous_end_state=state.get("previous_end_state", ""),
            inherited=bool(state.get("inherited")),
            time_of_day=times[index],
            jump=jumps[index],
        ))
    # Every picture the sheet attaches is part of its key, the stills of its
    # places included: regenerating a location re-renders its storyboards.
    attached = []
    for group in pictures:
        for asset in group:
            if asset not in attached:
                attached.append(asset)
    digest = _storyboard_sheet_digest(
        "\n\n".join(prompts), aspect_ratio, attempt, project_path,
        _storyboard_sheet_reference_key(attached, chain),
    )
    return {
        "prompts": prompts,
        "anchors": anchors,
        "places": places,
        "pictures": pictures,
        "panels": [
            {
                "text": text,
                "cast": casts[index],
                "places": places[index],
                "pictures": pictures[index],
                "previous": prequels[index],
                "prompt": prompts[index],
                "start_state": (states.get(batch[index].get("id")) or {}).get(
                    "start_state", "",
                ),
                "end_state": (states.get(batch[index].get("id")) or {}).get(
                    "end_state", "",
                ),
                "inherited": bool(
                    (states.get(batch[index].get("id")) or {}).get("inherited")
                ),
                "previous_end_state": (
                    states.get(batch[index].get("id")) or {}
                ).get("previous_end_state", ""),
            }
            for index, text in enumerate(texts)
        ],
        "hash": digest,
        "attempt": attempt,
    }


def _render_storyboard_panel(*, prompt, seed, image_model, clip, image_vae,
                             audio_vae, steps, sampler_name, scheduler,
                             settings, use_h3_image, refs=None):
    """One shot as one storyboard, at exactly 10752x4608."""
    if use_h3_image:
        return _run_h3_image_pass(
            model=image_model, clip=clip, vae=image_vae, prompt=prompt,
            refs=refs, seed=seed, settings=settings,
            aspect_ratio=STORYBOARD_SHEET_ASPECT,
            size=(STORYBOARD_PANEL_WIDTH, STORYBOARD_PANEL_HEIGHT),
            dlss=False,
        )
    images, _positive = _run_image_pass(
        model=image_model, clip=clip, vae=image_vae, audio_vae=audio_vae,
        prompt=prompt, mode="reference" if refs is not None else "text",
        refs=refs, seed=seed, steps=steps,
        sampler_name=sampler_name, scheduler=scheduler,
        aspect_ratio=STORYBOARD_SHEET_ASPECT,
        megapixels=STORYBOARD_IMAGE_MEGAPIXELS,
    )
    return _resize_and_pad_image(
        images, STORYBOARD_PANEL_WIDTH, STORYBOARD_PANEL_HEIGHT,
        "black", H3_IMAGE_INTERPOLATION,
    )


class _StoryboardReferenceCache:
    """The pictures a batch's storyboards cite, decoded once for the batch.

    Every storyboard asks for its own subset, so the batch differs per
    storyboard; the stills behind it do not, and decoding the same file 36
    times would cost more than the renders. The cache keeps the batch's own
    picture dicts, so a storyboard asks for one by identity.
    """

    def __init__(self, pictures):
        self._assets = []
        seen = set()
        for picture in pictures or ():
            if not isinstance(picture, dict):
                continue
            key = (
                picture.get("name"),
                picture.get("file") or picture.get("hash"),
            )
            if key in seen:
                continue
            seen.add(key)
            self._assets.append(picture)
        self._batch = None
        self._loaded = False

    def _load(self):
        """Decode the batch's pictures once, on the first storyboard to ask."""
        if self._loaded:
            return self._batch
        self._loaded = True
        if not self._assets:
            return None
        import torch

        tensors = []
        for asset in self._assets:
            tensor = _load_asset_tensor(asset)
            tensors.append(
                _downscale_reference_batch(tensor, REFERENCE_CANVAS_SHORT_EDGE)
            )
        self._batch = torch.cat(_unify_reference_batch(tensors), dim=0)
        return self._batch

    def batch_for(self, pictures):
        """The IMAGE batch for one storyboard's own pictures, or None."""
        batch = self._load()
        if batch is None:
            return None
        positions = []
        for picture in pictures or ():
            for index, asset in enumerate(self._assets):
                if asset is picture:
                    positions.append(index)
                    break
        if not positions:
            return None
        if positions == list(range(len(self._assets))):
            return batch
        import torch
        return torch.cat(
            [batch[index:index + 1] for index in positions], dim=0,
        )




#: A frame is sampled on this coarse grid for its grade: only whole-frame
#: statistics survive it, never a sky, a lawn or a wall at its own position.






def _storyboard_panel_refs(cache, pictures, plate=None):
    """One storyboard's picture batch: its place plate, then its own pictures."""
    parts = []
    if plate is not None:
        parts.append(plate)
    static = cache.batch_for(pictures or ())
    if static is not None:
        parts.extend(
            static[index:index + 1] for index in range(int(static.shape[0]))
        )
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    import torch

    return torch.cat(_unify_reference_batch(parts), dim=0)


def _render_storyboard(*, prompt, text, label, seed, pictures, plate, cache,
                       values, image_model, clip, image_vae, audio_vae, steps,
                       sampler_name, scheduler, settings, use_h3_image,
                       blocking=None):
    """One storyboard: its own full frame, guarded against a cast it lacks.

    The frame is generated at 10752x4608 with its place plate and the pictures
    its own line cites attached, and a render that shows more faces than the
    people the line names is drawn again with the next seed, up to
    STORYBOARD_FACE_ATTEMPTS times. Its last render is kept, so the guard can
    never stop a film from being storyboarded.
    """
    refs = _storyboard_panel_refs(cache, pictures, plate)
    if blocking is not None:
        # The blocking frame is appended last, exactly where its picture sits
        # in the panel's prompt, so every earlier <Picture n> keeps its slot.
        import torch
        refs = blocking if refs is None else torch.cat(
            _unify_reference_batch([refs, blocking]), dim=0,
        )
    checked = bool(_storyboard_character_names(values or {}))
    tile = None
    attempt_prompt = prompt
    for round_index in range(STORYBOARD_FACE_ATTEMPTS + 1):
        tile = _render_storyboard_panel(
            prompt=attempt_prompt, seed=(int(seed) + round_index) % (1 << 63),
            image_model=image_model, clip=clip, image_vae=image_vae,
            audio_vae=audio_vae, steps=steps, sampler_name=sampler_name,
            scheduler=scheduler, settings=settings,
            use_h3_image=use_h3_image, refs=refs,
        )
        if not checked:
            break
        problem = _storyboard_duplicate_panel(
            [tile], [text], values or {}, settings,
        )
        if problem is STORYBOARD_GUARD_SKIPPED:
            checked = False
            break
        if problem is None:
            break
        print(
            "[FilmAuteurStudio] storyboard face guard: %s shows %d face(s) "
            "for %d named person(s)%s"
            % (
                label, problem["faces"], problem["people"],
                "; re-rendering" if round_index < STORYBOARD_FACE_ATTEMPTS
                else "; keeping this storyboard",
            )
        )
        if round_index < STORYBOARD_FACE_ATTEMPTS:
            tile = None
            attempt_prompt = "%s\n\n%s" % (
                prompt,
                STORYBOARD_PANEL_RETRY_RULE % (problem["faces"], problem["people"]),
            )
            _release_generation_memory()
    return tile


def _storyboard_place_key(places):
    """The name a storyboard's places are tracked under, or ""."""
    return "|".join(name for name, _body in places or ())


def _storyboard_panel_face_boxes(image, settings):
    """The face boxes one storyboard shows, from the face detailer's detector."""
    from .nodes_film import detect_faces

    settings = settings if isinstance(settings, dict) else {}
    faces, _source = detect_faces(
        image,
        detector=str(settings.get("face_detector") or "auto"),
        model_path=str(settings.get("face_detector_model") or ""),
        confidence=float(settings.get("face_confidence", 0.35) or 0.35),
        sam3_prompt=str(settings.get("sam3_prompt") or "head"),
        sam3_keep_loaded=True,
    )
    return list(faces or ())


def _storyboard_place_crop(image, boxes):
    """One frame cut to its widest people-free column band, or None.

    Each face box is widened into the body it belongs to, and the frame is cut
    to the widest band no body crosses, so the plate carries architecture and
    never a face, a body or a costume. A band narrower than a quarter of the
    frame is not a usable view of the set, so then there is no plate at all.
    """
    shape = tuple(int(value) for value in (getattr(image, "shape", ()) or ()))
    if len(shape) != 4:
        return None
    width = shape[2]
    spans = []
    for box in boxes or ():
        try:
            x = float(box[0])
            w = float(box[2])
        except (TypeError, ValueError, IndexError):
            continue
        spans.append((max(0.0, x - w * 1.1), min(float(width), x + w * 2.2)))
    if not spans:
        return image
    spans.sort()
    bands = []
    cursor = 0.0
    for left, right in spans:
        if left > cursor:
            bands.append((cursor, left))
        cursor = max(cursor, right)
    if cursor < width:
        bands.append((cursor, float(width)))
    if not bands:
        return None
    left, right = max(bands, key=lambda band: band[1] - band[0])
    if right - left < width * 0.25:
        return None
    x0 = int(round(left))
    x1 = int(round(right))
    if x1 - x0 < 64:
        return None
    return image[:, :, x0:x1, :]


def _storyboard_place_plate(image, places, cast, settings):
    """One storyboard's frame as a place plate, with its people cropped away.

    The plate is trusted only when the detector finds at least as many faces as
    the storyboard's own cast names: a frame with a person it missed could
    carry that person into the next storyboard, so no plate is produced. A
    frame that names nobody and shows no face is the set itself.
    """
    try:
        boxes = _storyboard_panel_face_boxes(image, settings)
    except Exception as error:
        print("[FilmAuteurStudio] storyboard place plate skipped: %s" % error)
        return None
    if not boxes:
        return None if cast else image
    if cast and len(boxes) < len(cast):
        print(
            "[FilmAuteurStudio] storyboard place plate skipped: %d face(s) "
            "for %d named person(s)" % (len(boxes), len(cast))
        )
        return None
    return _storyboard_place_crop(image, boxes)


def _storyboard_final_frame(image):
    """A storyboard's full frame, reduced to exactly 7392x3168."""
    shape = tuple(int(value) for value in (getattr(image, "shape", ()) or ()))
    if len(shape) != 4:
        return image
    if shape[1:3] == (STORYBOARD_FINAL_HEIGHT, STORYBOARD_FINAL_WIDTH):
        return image
    import torch
    frames = image.permute(0, 3, 1, 2)
    frames = torch.nn.functional.interpolate(
        frames, size=(STORYBOARD_FINAL_HEIGHT, STORYBOARD_FINAL_WIDTH),
        mode="bilinear", align_corners=False, antialias=True,
    )
    return frames.permute(0, 2, 3, 1).clamp(0.0, 1.0)


def _storyboard_character_names(values):
    """Each character of the cast, as the names a panel line can cite."""
    entries = []
    for entry in _list_entries((values or {}).get("character_list")):
        names = [entry.get("name")]
        aliases = entry.get("aliases")
        if isinstance(aliases, (list, tuple)):
            names.extend(aliases)
        cleaned = []
        for name in names:
            text = " ".join(str(name or "").split())
            if (len(_normalise_reference_name(text)) >= 2
                    and text not in cleaned):
                cleaned.append(text)
        if cleaned:
            entries.append(tuple(cleaned))
    return entries


def _storyboard_panel_people(text, characters):
    """How many registered characters one panel line names."""
    text = _normalise_reference_name(text)
    return sum(
        1 for names in characters
        if any(_storyboard_sheet_cites(text, name) for name in names)
    )


def _storyboard_panel_faces(image, settings):
    """The faces one storyboard shows, from the face detailer's detector."""
    return len(_storyboard_panel_face_boxes(image, settings) or ())


#: Returned by _storyboard_duplicate_panel when the detector cannot run.
STORYBOARD_GUARD_SKIPPED = object()


def _storyboard_duplicate_panel(cells, panel_texts, values, settings):
    """The first panel that shows more faces than the people it names.

    Each panel is compared with the registered characters its own line cites,
    so a render that cloned or added a person is caught before it reaches a
    shot. A detector that cannot run -- missing package, model or runtime --
    returns STORYBOARD_GUARD_SKIPPED with one message, so the caller can tell
    "no problem" from "never checked" and does not re-render for a guard that
    is not working.
    """
    characters = _storyboard_character_names(values)
    if not characters:
        return None
    for index, text in enumerate(panel_texts):
        if index >= len(cells):
            break
        people = _storyboard_panel_people(text, characters)
        # A shot that names no registered character is not held to a count:
        # its prompt names no cast, so how many people it shows is whatever
        # its own line describes, and there is nothing to over-count.
        if people < 1:
            continue
        try:
            faces = _storyboard_panel_faces(cells[index], settings)
        except Exception as error:
            print(
                "[FilmAuteurStudio] storyboard face guard skipped: %s"
                % error
            )
            return STORYBOARD_GUARD_SKIPPED
        if faces > people:
            return {
                "panel": index + 1,
                "text": text,
                "faces": faces,
                "people": people,
            }
    return None


def _plan_shots(prompt, shot_lengths=None, length_seconds=5.0,
                story_beats="", total_seconds=None, warnings=None):
    """Plan the timeline's shots, then settle their cameras for the cut.

    The writer gives each shot its own camera, so two neighbours in one scene
    can land on one camera position and render as a jump cut. The backstop
    runs here, before the timeline, the storyboards and the shot prompts read
    the plan, so the editor shows the camera each shot really renders from.
    A section that asks for more shots than it has shot lines is capped and
    reported here instead of rendering the same section on every extra row.
    """
    messages = warnings if warnings is not None else []
    shots = plan_shots(
        prompt, shot_lengths, length_seconds,
        story_beats=story_beats, total_seconds=total_seconds,
        warnings=messages,
    )
    for message in messages:
        print("[FilmAuteurStudio] plan: %s" % message)
    # FilmAuteurH3 feeds the writer's camera line as written. The camera
    # variation pass invented set positions the writer never wrote.
    return shots


def _shot_prompt(text, local_index):
    """One section's prompt carrying only the line at this shot's position.

    The writer numbers every shot in the film, so a section after the first
    opens on a header like [Shot 12] while it is that section's first (local)
    shot. Selecting by the local count would take an earlier shot's line
    whenever that count matches a global number, and with no match it invented
    a [Shot N] header the section does not contain, dropping the action
    entirely. The section's own line order is what picks the shot; the selected
    line's header number is then handed to the Film Auteur splitter, which
    selects by number. A repeated header number falls back to the local slice,
    because the splitter can only find its first occurrence.
    """
    text = str(text or "")
    try:
        index = int(local_index)
    except (TypeError, ValueError):
        return text
    if index < 1:
        return text
    headers = list(_STORYBOARD_SHEET_SHOT_RE.finditer(text))
    if not headers:
        return text
    numbers = [
        int("".join(char for char in header.group() if char.isdigit()))
        for header in headers
    ]
    selected = index - 1 if index <= len(headers) else None
    if selected is None:
        selected = next(
            (position for position, number in enumerate(numbers)
             if number == index),
            None,
        )
    if selected is None:
        return text
    target = numbers[selected]
    if numbers.count(target) == 1:
        try:
            from .nodes_film import _prompt_for_shot
            prompt = _prompt_for_shot(text, target, _CURRENT_SHOT_BEATS.get())
        except Exception:
            prompt = text
        if prompt != text:
            return prompt
    if len(headers) <= 1:
        return text
    # Film Auteur's splitter needs the integrated_multimodal_description block.
    # A repeated header number finds only its first occurrence in the whole
    # section, so this shot's own line is isolated with the section preamble
    # and the beat block is applied to it: the writer's definitions are never
    # dropped just because two shots share a number.
    end = headers[selected + 1].start() if selected + 1 < len(headers) else len(text)
    preamble = text[:headers[0].start()].strip()
    shot = text[headers[selected].start():end].strip()
    local_text = (chr(10) * 2).join(part for part in (preamble, shot) if part)
    try:
        from .nodes_film import _prompt_for_shot
        local_prompt = _prompt_for_shot(
            local_text, target, _CURRENT_SHOT_BEATS.get(),
        )
    except Exception:
        local_prompt = local_text
    return local_prompt












#: A spoken line in a shot's beat sheet, as the screenwriter records it:
#: ``NAME says in <delivery>: "line"``. H3 renders its audio channel from the
#: prompt's soundscape, and the shot list keeps only ambience there, so a shot
#: that talks has to name its words in the soundscape or the pass comes back as
#: room tone -- the same failure the locked character voices had.
_SHOT_SPOKEN_LINE_RE = re.compile(
    r"(?P<speaker>(?:<Subject\s+\d+>|[A-Z][A-Z0-9 .'\u2019\-]{0,40}?))"
    r"(?:\s+[a-z][\w'\u2019\-]*){0,6}?\s+says"
    r"(?:\s+in\s+(?P<delivery>[^:\n\"\u201c\u201d]{1,60}?))?\s*:\s*"
    r"[\"\u201c](?P<line>[^\"\u201d]+)[\"\u201d]"
)
#: A spoken line in a shot's text: a name, a speech verb, an optional delivery
#: ("in a low voice") and the quoted words.
_SHOT_SPEECH_RE = re.compile(
    r"\b(?P<verb>says|said|speaks|whispers|shouts|mutters|asks|replies|answers|yells|adds)\b"
    r"(?:\s+(?:in|with)\s+(?P<delivery>(?:an?\s+)?[^:\"\n]{0,60}?))?"
    r"\s*:\s*\"(?P<line>[^\"]+)\"",
    re.IGNORECASE,
)
_SHOT_SPEAKER_RE = re.compile(r"\b([A-Z][A-Za-z'.\-]+(?:\s+[A-Z][A-Za-z'.\-]+)?)\b")
_SHOT_SPEAKER_STOPWORDS = frozenset((
    "the", "a", "an", "and", "but", "he", "she", "they", "it", "we", "i",
    "his", "her", "their", "then", "when", "while", "as", "at", "in", "on",
    "shot", "wide", "medium", "close", "cut", "n/a",
    # Scene-heading words: a slug's place and time are never a speaker.
    "int", "ext", "int./ext", "ext./int", "i/e", "day", "night", "dawn",
    "dusk", "morning", "evening", "afternoon", "sunset", "sunrise",
    "midday", "continuous", "later", "moments later", "magic hour",
    "nightfall", "daybreak",
))
#: A scene heading inside a shot's prose: INT./EXT. PLACE - TIME. Its place
#: and time are not names, so the heading is removed before a speaker is read.
_SHOT_SLUG_RE = re.compile(
    r"\b(?:INT\.?\s*/\s*EXT\.?|EXT\.?\s*/\s*INT\.?|INT\.?|EXT\.?|I/E\.?)"
    r"\s+[^.\n]{1,80}?\s*[-\u2013\u2014]\s*"
    r"(?:MOMENTS LATER|MAGIC HOUR|CONTINUOUS|AFTERNOON|NIGHTFALL|DAYBREAK|"
    r"MIDDAY|MORNING|EVENING|SUNSET|SUNRISE|LATER|NIGHT|DAWN|DUSK|DAY)\b\.?",
    re.IGNORECASE,
)
#: A line can name its speaker by pronoun ("He says") when it names no name.
_SHOT_PRONOUN_RE = re.compile(r"\b(he|she|they)\b", re.IGNORECASE)
#: The same line as written in a soundscape, so a copy is not named twice.
_SHOT_SPOKEN_LINE_RE = re.compile(
    r"\b[A-Z][A-Za-z'.\-]*(?:\s+[A-Z][A-Za-z'.\-]*)?[^:\"\n]{0,80}?"
    r"\b(?:says|said|speaks|whispers|shouts|mutters|asks|replies|answers|yells|adds)\b"
    r"(?:\s+(?:in|with)\s+(?:an?\s+)?[^:\"\n]{0,60}?)?\s*:\s*\"[^\"]+\"\.?",
    re.IGNORECASE,
)


def _same_utterance(left_speaker, left_line, right_speaker, right_line):
    """Whether two quotes are the same words from the same (or unknown) voice."""
    def words(value):
        return " ".join(str(value or "").split()).casefold().strip(" .!?\u2026")

    if words(left_line) != words(right_line):
        return False
    left = " ".join(str(left_speaker or "").split()).casefold()
    right = " ".join(str(right_speaker or "").split()).casefold()
    return not left or not right or left == right


def _shot_speech_entries(source):
    """(start, end, speaker, delivery, line) for every spoken clause in a text."""
    text = str(source or "")
    entries = []
    for match in _SHOT_SPEECH_RE.finditer(text):
        window = _SHOT_SLUG_RE.sub(
            " ", text[max(0, match.start() - 90):match.start()]
        )
        names = [
            name.strip() for name in _SHOT_SPEAKER_RE.findall(window)
            if name.strip()
            and name.strip().casefold() not in _SHOT_SPEAKER_STOPWORDS
        ]
        speaker = names[-1] if names else ""
        if not speaker:
            pronouns = _SHOT_PRONOUN_RE.findall(window)
            if pronouns:
                speaker = pronouns[-1].title()
        delivery = " ".join((match.group("delivery") or "").split())
        line = " ".join(match.group("line").split())
        entries.append((match.start(), match.end(), speaker, delivery, line))
    return entries


def _shot_spoken_lines(prompt, beats=""):
    """The (speaker, delivery, line) triples a shot's text speaks.

    The beat sheet and the shot's action prose often quote the same line -- the
    beats with its delivery, the action without -- so a copy from one source is
    married to the other instead of being spoken a second time. Repeats inside
    one source are kept: those are the shot's own words.
    """
    spoken = []
    for source in (str(beats or ""), str(prompt or "")):
        first_in_source = len(spoken)
        for _start, _end, speaker, delivery, line in _shot_speech_entries(source):
            entry = (speaker, delivery, line)
            copy = next(
                (index for index, (kept_speaker, _delivery, kept_line)
                 in enumerate(spoken[:first_in_source])
                 if _same_utterance(kept_speaker, kept_line, speaker, line)),
                None,
            )
            if copy is None:
                spoken.append(entry)
                continue
            # The beat sheet usually carries the delivery the action line omits.
            kept_speaker, kept_delivery, kept_line = spoken[copy]
            spoken[copy] = (kept_speaker or speaker, kept_delivery or delivery, kept_line)
    return spoken


def _speech_line_key(line):
    """The words of one spoken line, quote-free, for comparing deliveries."""
    return " ".join(str(line or "").split()).casefold().strip(" .!?")



def _spoken_before_shot(story_beats, shots, shot_id, prompt=""):
    """The lines the shots before ``shot_id`` already deliver.

    A single-shot pass starts its ledger from the film's own earlier shots, not
    from an empty one: re-rendering a later shot must not let it speak a line
    the film has already delivered. A line can live only in the shot prompt's
    action prose, so the earlier shot's prompt is read as well as its beats.
    """
    heard = []
    shots = list(shots or ())
    sections = split_sections(str(prompt or "")) if prompt else []
    counts = {}
    target_index = len(shots)
    for position, candidate in enumerate(shots):
        if isinstance(candidate, dict) and candidate.get("id") == shot_id:
            target_index = position
            break
    for shot in shots[:target_index]:
        if not isinstance(shot, dict) or shot.get("covered_by"):
            continue
        section_no = int(shot.get("section") or 1)
        counts[section_no] = counts.get(section_no, 0) + 1
        section_text = (
            sections[section_no - 1]
            if 0 < section_no <= len(sections) else ""
        )
        beats = trim_beats_to_duration(
            beats_for_shot(story_beats, shot.get("index"), len(shots)),
            float(shot.get("duration") or 5.0),
        )
        shot_prompt = (
            _shot_prompt(section_text, counts[section_no])
            if section_text else ""
        )
        for _speaker, _delivery, line in _shot_spoken_lines(shot_prompt, beats):
            key = _speech_line_key(line)
            if key:
                heard.append(key)
    return heard


def _screenplay_repeated_lines(screenplay):
    """Occurrence counts for spoken lines the locked screenplay repeats.

    The rendered shot prompt comes from the shot list, and that list strips
    dialogue into the beat sheet, so the prompt cannot prove a later repeat
    was written on purpose. The writer's screenplay can: a line that appears
    more than once there is a repeat the film is meant to speak, and its count
    caps how many times the film may deliver it. The screenwriter's own block
    parser reads character cues, parentheticals and multi-line speeches exactly
    as the shot breakdown reads them.
    """
    text = str(screenplay or "").strip()
    if not text:
        return {}
    try:
        from .nodes_writing import ScreenplayFormatterNode
        blocks = ScreenplayFormatterNode._screenplay_source_blocks(text)
    except Exception as error:
        print("[FilmAuteurStudio] cannot read screenplay repeats: %s" % error)
        return {}
    counts = {}
    for block in blocks:
        if not isinstance(block, dict) or block.get("type") != "DIALOGUE":
            continue
        key = _speech_line_key(block.get("text"))
        if key:
            counts[key] = counts.get(key, 0) + 1
    return {key: count for key, count in counts.items() if count > 1}



def _shot_soundscape_line(prompt, limit=240):
    """The soundscape H3 is given, on one line, so a silent pass can be read."""
    text = str(prompt or "")
    marker = "overall_soundscape:"
    if marker not in text:
        return "(none)"
    section = text.split(marker, 1)[1].split("non_diegetic_music:", 1)[0]
    section = " ".join(section.split())
    return section[:limit] + ("..." if len(section) > limit else "")


def _load_video_frames(asset, width=None, height=None, *, last=None, end_seconds=None,
                       start_seconds=None, first=None, index=None, sample=True):
    """Decode a clip to an H3 IMAGE batch at 24 fps.

    ``last`` keeps only the final frames, ending at ``end_seconds`` when given.
    Only that end is decoded, so a rendered shot's tail costs a few frames
    rather than the whole clip.  ``start_seconds`` skips to a window before
    ``first`` is counted, so the frames after a trimmed head join can be read
    without decoding the hidden opening. ``first`` stops at the opening frames,
    which turns a location clip into one establishing picture. ``index`` keeps
    one frame of the clip, so a keyframe can take its own viewpoint from a
    location's orbit. ``sample`` applies the location reference's every-third
    frame filter; pass False for a clip that is being spliced, where every
    original frame has to survive.
    """
    import numpy as np
    import torch
    try:
        import av
    except Exception as error:
        raise RuntimeError("reading a clip needs PyAV (av)") from error
    name = asset.get("reference_file") or asset.get("file")
    path = _asset_path({"file": name})
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("clip is missing: %s" % path)
    tail = max(1, int(last)) if last else 0
    head = max(1, int(first)) if first else 0
    index = max(0, int(index)) if index is not None else None
    end = float(end_seconds) if end_seconds and float(end_seconds) > 0 else None
    start = float(start_seconds) if start_seconds and float(start_seconds) > 0 else None
    frames = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate or 24.0)
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration and stream.time_base else None
        )
        boundary = duration
        if end is not None:
            boundary = end if duration is None else min(duration, end)
        if start is not None and stream.time_base:
            # Seek to the keyframe at or before the window; frames before the
            # join are skipped below, so the first kept frame is the true one.
            try:
                container.seek(int(start / float(stream.time_base)),
                               stream=stream, backward=True)
            except Exception:
                pass
        if tail and boundary and stream.time_base:
            # Seek near the end, one spare second back, so a long clip is not
            # decoded in full to keep its last few frames.
            seek_to = boundary - (tail + int(round(rate))) / rate
            if seek_to > 0.0:
                try:
                    container.seek(int(seek_to / float(stream.time_base)),
                                   stream=stream, backward=True)
                except Exception:
                    pass
        for frame in container.decode(stream):
            frame_time = float(frame.time or 0.0)
            if start is not None and frame_time < start - 0.5 / rate:
                continue
            if end is not None and frame_time > end + 1e-6:
                break
            if width and height:
                frame = frame.reformat(width=int(width), height=int(height))
            elif tail and max(frame.width, frame.height) > 1280:
                scale = 1280.0 / float(max(frame.width, frame.height))
                frame = frame.reformat(
                    width=max(2, int(frame.width * scale) // 2 * 2),
                    height=max(2, int(frame.height * scale) // 2 * 2),
                )
            array = frame.to_ndarray(format="rgb24")
            frames.append(torch.from_numpy(np.ascontiguousarray(array)).float() / 255.0)
            if head and len(frames) >= head:
                break
            if index is not None and len(frames) > index:
                break
            if tail and len(frames) > tail * 3:
                frames = frames[-tail:]
    if not frames:
        raise RuntimeError("clip decoded to no frames: %s" % path)
    if index is not None:
        return torch.stack([frames[min(index, len(frames) - 1)]], dim=0)
    if head:
        batch = torch.stack(frames[:head], dim=0)
    else:
        batch = torch.stack(frames[-tail:] if tail else frames, dim=0)
        if not tail and sample and not asset.get("reference_file"):
            batch = _filter_location_frames(batch)
    return batch
def _shot_has_keyframe(assets, shot):
    """Whether a shot has a storyboard on disk, without decoding it.

    The planned-prompt pass only needs the answer ``_load_shot_keyframe``
    gives -- a prompt without a keyframe is written as text -- never its
    pixels, and decoding a 7392x3168 still just to build a prompt would cost
    more than the prompt itself.
    """
    for asset in assets.get("storyboards", []):
        if not isinstance(asset, dict) or asset.get("shot_id") != shot.get("id"):
            continue
        if _asset_exists(asset):
            return True
    stored = shot.get("keyframe")
    return bool(stored) and _asset_exists({"file": stored})


def _load_shot_keyframe(assets, shot):
    """The generated storyboard keyframe for one shot, plus its cache hash."""
    for asset in assets.get("storyboards", []):
        if not isinstance(asset, dict) or asset.get("shot_id") != shot.get("id"):
            continue
        if not _asset_exists(asset):
            continue
        return _load_asset_tensor(asset), str(asset.get("hash") or asset.get("file") or "")
    stored = shot.get("keyframe")
    if stored:
        asset = {"file": stored}
        if _asset_exists(asset):
            return _load_asset_tensor(asset), _hash_text(stored)
    return None, "none"


def _h3_transition_mode(mode):
    """The transition word H3 itself understands for a picker value.

    Effect transitions between finished clips are timeline data, not H3 shot
    conditioning: their old values fall back to auto when a saved workflow
    still carries one here. The four current values pass through unchanged.
    The render digest uses this value too, so editing a timeline transition
    does not render every shot again.
    """
    text = str(mode or "auto").strip().lower()
    if text in ("cross-dissolve", "cross dissolve", "crossfade"):
        return "crossfade"
    if text in ("dip to color", "dip-to-color", "dip to colour",
                "morph cut", "morph-cut"):
        return "auto"
    if text in ("continue", "cut", "prompt"):
        return text
    return "auto"


_RENDER_SETTING_KEYS = (
    "steps", "sampler_name", "scheduler", "denoise", "window_frames_mode",
    "window_frames", "overlap_frames", "sliding_windows", "cross_shot_context",
    "cross_shot_context_frames", "voice_continuity", "transition_mode",
    "transition_prompt", "enforce_cuts", "ref_image_size", "ref_alpha",
    "aspect_ratio", "megapixels", "fps", "scale_to_megapixels",
    "upscale_mode", "latent_upscale_model", "latent_segment_upscale",
    "pixel_upscale_model",
    "upscaling_mode", "enable_dlss5", "enable_face_detailer",
    "enable_colorfx", "segment_crf", "audio_drive",
    # ControlNet tab: changing any of these changes the Blocking control pass
    # or its apply window, so the shot has to be rebuilt. The Models tab's
    # controlnet_file belongs here too: another patch conditions the same pass
    # differently, so the clip it produced is not the clip this patch makes.
    "pose_translation_scale", "track_targets", "track_points_per_actor",
    "include_background_lock_tracks", "include_frame0_composition_guides",
    "include_canny_edges", "mask_target", "mask_grow_px", "depth_near",
    "depth_far",
    "canny_low_threshold", "canny_high_threshold", "strength",
    "start_percent", "end_percent", "controlnet_file",
    "enable_controlnet",
) + _POLISH_SETTING_KEYS + _COLOR_SETTING_KEYS


def _render_signature(settings, fps, aspect_ratio, megapixels, seed, duration):
    values = [
        ("fps", fps), ("aspect_ratio", aspect_ratio), ("megapixels", megapixels),
        ("seed", seed), ("duration", duration),
    ]
    for key in _RENDER_SETTING_KEYS:
        value = settings.get(key)
        # The picker's new spellings are the same H3 pass: a dissolve stays
        # crossfade, and a timeline-only dip or morph leaves H3 on auto.
        if key == "transition_mode":
            value = _h3_transition_mode(value)
        values.append((key, value))
    return "|".join("%s=%s" % (key, value) for key, value in values)


def _shot_render_digest(shot, *, shot_prompt, shot_beats, ref_hash, location_hash,
                        key_hash, audio_signature, settings, fps, aspect_ratio,
                        megapixels, seed, project_path, duration_override=None,
                        blocking_hash=""):
    """What the base H3 pass was made from.

    The base pass's own length is used, not the edited timeline length, so
    trimming or extending a clip never invalidates the material it already has.
    ``duration_override`` describes a pass that replaces the clip with the whole
    slot (a placeholder), whose saved base length is that slot, not an old clip's.
    """
    if duration_override is not None:
        try:
            base_duration = float(duration_override or 0.0)
        except (TypeError, ValueError):
            base_duration = 0.0
    else:
        try:
            base_duration = float(
                shot.get("base_duration") or shot.get("source_duration")
                or shot.get("duration") or 0.0
            )
        except (TypeError, ValueError):
            base_duration = 0.0
    return _hash_text("%s|%s|%s|%s|%s|%s|%s|%s|%s" % (
        shot_prompt, shot_beats, ref_hash, location_hash, key_hash, audio_signature,
        _render_signature(settings, fps, aspect_ratio, megapixels, seed, base_duration),
        _hash_text(project_path), blocking_hash or "",
    ))


def _is_missing_cross_shot_channel(error):
    """True when the installed H3 does not accept an external context channel."""
    message = str(error)
    return ("external_cross_shot_video_reference" in message
            or "external_cross_shot_video_audio" in message)


_OUTDATED_NODES_FILM_WARNED = False


def _warn_outdated_nodes_film():
    global _OUTDATED_NODES_FILM_WARNED
    if _OUTDATED_NODES_FILM_WARNED:
        return
    _OUTDATED_NODES_FILM_WARNED = True
    print(
        "[FilmAuteurStudio] the installed nodes_film.py has no cross-shot video "
        "or audio channel; copy the nodes_film.py that ships with this pack to "
        "re-enable it. Rendering the shots without cross-shot context until then."
    )


def _run_shot_pass(*, model, clip, vae, audio_vae, prompt, mode, refs, ref_videos,
                   ref_audios, keyframe, seed, steps, sampler_name, scheduler, denoise,
                   aspect_ratio, megapixels, length_seconds, window_frames,
                   overlap_frames, window_frames_mode, sliding_windows,
                   ref_image_size, ref_alpha, transition_mode, transition_prompt,
                   enforce_cuts, cross_shot_context_frames, voice_continuity,
                   audio_drive=False, drive_audio=None, story_beats="",
                   cross_shot_video_reference=None, cross_shot_video_audio=None):
    """One H3 video pass for one planned shot."""
    from .nodes_film import H3FilmEngine
    transition_mode = _h3_transition_mode(transition_mode)
    ref_alpha = _safe_reference_alpha(ref_alpha)
    ref_token_short_edge = _reference_token_short_edge(refs)
    arguments = dict(
        model=model, clip=clip, vae=vae, audio_vae=audio_vae,
        prompt=prompt,
        aspect_ratio=aspect_ratio,
        megapixels=megapixels,
        length_seconds=float(length_seconds),
        seed=int(seed),
        steps=int(steps),
        sampler_name=sampler_name,
        scheduler=scheduler,
        denoise=float(denoise),
        window_frames=int(window_frames),
        overlap_frames=int(overlap_frames),
        window_frames_mode=window_frames_mode,
        sliding_windows=bool(sliding_windows),
        output_mode="video",
        mode=mode,
        keyframes=keyframe,
        ref_image_size=ref_image_size,
        ref_alpha=ref_alpha,
        ref_token_short_edge=ref_token_short_edge,
        ref_image_batch=refs,
        ref_videos=ref_videos,
        ref_video_audios=None,
        ref_audios=ref_audios,
        story_beats=story_beats,
        shot_lengths=None,
        transition_prompt=transition_prompt,
        transition_mode=transition_mode,
        enforce_cuts=bool(enforce_cuts),
        cross_shot_context=False,
        cross_shot_context_frames=int(cross_shot_context_frames),
        voice_continuity=bool(voice_continuity),
        audio_drive=bool(audio_drive),
        drive_audio=drive_audio,
    )
    # A tail is handed in already decoded, so the channel is only requested when
    # there is one: a shot with nothing before it never depends on it.
    if cross_shot_video_reference is not None or cross_shot_video_audio is not None:
        arguments["external_cross_shot_video_reference"] = cross_shot_video_reference
        arguments["external_cross_shot_video_audio"] = cross_shot_video_audio
    try:
        result = H3FilmEngine.execute(**arguments)
    except TypeError as error:
        if not _is_missing_cross_shot_channel(error):
            raise
        # An older nodes_film.py beside a newer studio file: render the shots
        # without the external video tail rather than failing every one of them.
        _warn_outdated_nodes_film()
        arguments.pop("external_cross_shot_video_reference", None)
        arguments.pop("external_cross_shot_video_audio", None)
        result = H3FilmEngine.execute(**arguments)
    positives = result.args[0]
    sampled = result.args[1]
    if not positives or not sampled:
        raise RuntimeError("[FilmAuteurStudio] the shot pass returned no H3 output")
    frames = _decode_video_latent(vae, sampled[0]["samples"].tensors[0])
    # The fourth value is the whole sampled AV latent, not its video stream:
    # the shot's audio is the second stream inside it, and handing the video
    # latent to the audio decode is what left every shot without sound.
    return frames, positives[0], sampled[0]["samples"].tensors[0], sampled[0]


class ShotGuardError(RuntimeError):
    """Raised before an unsafe shot reaches H3 sampling."""


class ContinuityGuardError(RuntimeError):
    """Raised when a multi-shot render has no continuity protection armed."""


def _guard_shot_memory(shot, settings):
    """Catch a shot that cannot fit the current output budget before sampling.

    The H3 sliding sampler still allocates the full-shot latent and decode, so a
    shot longer than one safe window can exhaust memory even though sampling is
    windowed. The hard cap is max_shot_frames; when CUDA is available the same
    conservative per-pixel estimate used by the H3 upscaler is also consulted.
    """
    if not bool(settings.get("shot_guard", False)):
        return
    import math

    fps = 24.0  # H3FilmEngine converts length_seconds at its fixed 24 fps.
    duration = max(0.0, float(shot.get("duration") or 0.0))
    frames = max(5, int(math.ceil(duration * fps)))
    cap = max(22, int(settings.get("max_shot_frames", 362) or 362))
    budget = cap
    try:
        import torch
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_available():
            from .nodes_film import (
                aspect_megapixel_size,
                auto_pixel_batch_frames,
                dlss_upscaling_scale,
            )
            aspect_ratio = str(settings.get("aspect_ratio") or "21:9 (Ultrawide)")
            target_mp = max(0.05, float(settings.get("megapixels", 0.55) or 0.55))
            latent_model = str(settings.get("latent_upscale_model") or "None")
            if latent_model not in ("", "None"):
                target_mp = max(
                    target_mp,
                    float(settings.get("scale_to_megapixels", 1.4) or 1.4),
                )
            if (bool(settings.get("enable_dlss5", True))
                    and not _dlss5_unavailable(settings.get("runtime_dir"))):
                # DLSS renders at a multiple of the upscaled size, so the guard has to
                # measure that pass's output rather than the size it is handed. A
                # machine without the runtime renders at the upscaled size instead.
                target_mp *= dlss_upscaling_scale(
                    str(settings.get("upscaling_mode") or "")
                ) ** 2
            width, height = aspect_megapixel_size(aspect_ratio, target_mp)
            # Measure this shot's own frame count. Using max(frames, cap) made
            # every shot look like a full-cap shot, so short shots were guarded
            # as if they were the whole film's largest render.
            measured = int(auto_pixel_batch_frames(
                frames, int(height), int(width),
            ) or 0)
            if measured > 0:
                budget = min(cap, measured)
    except Exception as error:
        print(
            "[FilmAuteurStudio] memory guard: could not measure the current output "
            "budget (%s); using the %d-frame configured cap" % (error, cap)
        )
    label = str(shot.get("label") or shot.get("id") or "shot")
    if budget < cap:
        print(
            "[FilmAuteurStudio] memory guard: %s is %d H3 frame(s) at the current "
            "output size; per-shot safe budget is %d frame(s)."
            % (label, frames, budget)
        )
    if frames > budget:
        raise ShotGuardError(
            "[FilmAuteurStudio] memory guard blocked %s: %.2fs is %d H3 frames, above "
            "the safe %d-frame budget at the current resolution/upscale settings. "
            "Split it into shorter shots, lower max_shot_frames, or reduce "
            "megapixels/scale_to_megapixels/DLSS target. Set shot_guard off only "
            "if you have deliberately sized this shot for your card."
            % (label, duration, frames, budget)
        )


def _flush_runtime(settings, label=""):
    """Apply the Advanced tab's model/cache/VRAM flush toggles.

    The toggles are intentionally independent:
    - flush_models unloads ComfyUI's models through /api/free;
    - flush_cache asks /api/free to free cached memory;
    - flush_vram runs Python GC and empties the CUDA allocator cache.
    """
    settings = settings if isinstance(settings, dict) else {}
    flush_models = bool(settings.get("flush_models", True))
    flush_cache = bool(settings.get("flush_cache", True))
    flush_vram = bool(settings.get("flush_vram", True))
    if not (flush_models or flush_cache or flush_vram):
        return
    tag = (" %s" % label) if label else ""
    if flush_vram:
        try:
            import gc
            gc.collect()
            import torch
            if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            import comfy.model_management as model_management
            model_management.soft_empty_cache()
            print("[FilmAuteurStudio] runtime flush%s: CUDA allocator cache emptied" % tag)
        except Exception as error:
            print("[FilmAuteurStudio] runtime flush%s: VRAM cleanup failed: %s" % (tag, error))
    if flush_models or flush_cache:
        try:
            from server import PromptServer
            import requests
            address = "%s:%s" % (PromptServer.instance.address, PromptServer.instance.port)
            address = address.replace("0.0.0.0", "127.0.0.1")
            response = requests.post(
                "http://%s/api/free" % address,
                headers={"Content-Type": "application/json"},
                json={"unload_models": flush_models, "free_memory": flush_cache},
                timeout=10,
            )
            response.raise_for_status()
            print(
                "[FilmAuteurStudio] runtime flush%s: models=%s cache=%s"
                % (tag, "unloaded" if flush_models else "kept",
                   "freed" if flush_cache else "kept")
            )
        except Exception as error:
            print("[FilmAuteurStudio] runtime flush%s: /api/free failed: %s" % (tag, error))


def _release_generation_memory():
    """Drop finished image/video tensors and their CUDA allocator blocks.

    Model weights stay loaded so the next asset does not reload the whole H3
    stack; only the generated batch, decode buffers and cached allocator blocks
    are released. Call this after every asset has been written to disk.
    """
    try:
        import gc
        gc.collect()
    except Exception:
        pass
    try:
        import torch
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
            ipc_collect = getattr(cuda, "ipc_collect", None)
            if ipc_collect is not None:
                ipc_collect()
    except Exception:
        pass
    try:
        import comfy.model_management as model_management
        model_management.soft_empty_cache()
    except Exception:
        pass


_PICTURE_REFERENCE_RE = re.compile(r"<Picture\s+(\d+)>", re.IGNORECASE)
_VIDEO_REFERENCE_RE = re.compile(r"<Video\s+(\d+)>", re.IGNORECASE)
_PROMPT_SUBJECT_DEFINITION_RE = re.compile(
    r"<Subject\s+\d+>\s+is\s+(?P<name>.+?)\s+in\s+<(?P<kind>Picture|Video)\s+(?P<number>\d+)>",
    re.IGNORECASE,
)


def _normalise_reference_name(value):
    """Case/punctuation-insensitive name used to match a definition to an asset."""
    text = str(value or "").casefold()
    text = re.sub(r"^the\s+", "", text)
    text = re.sub(r"\s+environment$", "", text)
    text = re.sub(r"^(?:int|ext)\.?\s*", "", text)
    text = "".join(character if character.isalnum() else " " for character in text)
    return " ".join(text.split())


def _prompt_subject_definitions(prompt):
    """Definitions as subject number, source number, source kind and name."""
    definitions = []
    for match in _PROMPT_SUBJECT_DEFINITION_RE.finditer(str(prompt or "")):
        subject = re.search(r"<Subject\s+(\d+)>", match.group(0), re.IGNORECASE)
        definitions.append({
            "subject": int(subject.group(1)),
            "kind": match.group("kind").casefold(),
            "number": int(match.group("number")),
            "name": match.group("name").strip(),
        })
    return definitions


_PROMPT_SECTION_HEADER_RE = re.compile(
    r"^\s*(subject_definitions|summary|retention_analysis|detailed_description|"
    r"overall_soundscape|non_diegetic_music|integrated_multimodal_description)\s*:",
    re.IGNORECASE,
)


def _prompt_reference_body(prompt):
    """Prompt text outside the reference-only definitions/retention sections."""
    kept = []
    keep = True
    for line in str(prompt or "").splitlines():
        header = _PROMPT_SECTION_HEADER_RE.match(line)
        if header:
            keep = header.group(1).casefold() not in {
                "subject_definitions", "retention_analysis",
            }
        if keep:
            kept.append(line)
    return "\n".join(kept)


def _prompt_body_citations(prompt):
    """Subject numbers and source citations actually used outside definitions."""
    subjects = set()
    sources = set()
    for line in _prompt_reference_body(prompt).splitlines():
        if _PROMPT_SUBJECT_DEFINITION_RE.match(line.strip()):
            continue
        subjects.update(int(number) for number in re.findall(r"<Subject\s+(\d+)>", line, re.IGNORECASE))
        sources.update(
            (match.group(1).casefold(), int(match.group(2)))
            for match in re.finditer(r"<(Picture|Video)\s+(\d+)>", line, re.IGNORECASE)
        )
    return subjects, sources


def _reference_candidates(assets, keys):
    for key in keys:
        for asset in assets.get(key, []):
            if isinstance(asset, dict):
                yield asset


def _resolve_prompt_subject(assets, keys, name):
    """Find the generated asset whose registry name/alias the definition names."""
    target = _normalise_reference_name(name)
    if not target:
        return None
    for asset in _reference_candidates(assets, keys):
        names = [asset.get("name")]
        aliases = asset.get("aliases")
        if isinstance(aliases, (list, tuple)):
            names.extend(aliases)
        if any(_normalise_reference_name(candidate) == target for candidate in names):
            return asset
    return None


def _prompt_section_name(line):
    match = _PROMPT_SECTION_HEADER_RE.match(line)
    return match.group(1).casefold() if match else None


def _is_palette_definition(definition):
    """Whether a definition is the film's actual color-palette picture.

    The generated swatch chart is the only definition with this fixed name.
    A prop or location that merely contains "palette" in its name (a painter's
    palette, a palette warehouse) is an ordinary reference and must be cited
    like any other source.
    """
    definition = definition if isinstance(definition, dict) else {}
    return (
        definition.get("kind") == "picture"
        and _normalise_reference_name(definition.get("name"))
        == "color palette reference"
    )


def _is_palette_asset(asset):
    """Whether an asset is the generated color-swatch chart itself."""
    return (_normalise_reference_name((asset or {}).get("name"))
            == "color palette reference")


def _extension_reference_assets(assets):
    """The selected stills a continuation may attach.

    The color chart is a grade reference, not a scene picture. With the action
    line removed from the continuation prompt H3 has little else anchoring the
    frame and can paint the chart's swatch row into the new seconds; the pinned
    edge already carries the grade, so the chart is left out. Identity, prop and
    location stills stay attached.
    """
    return [
        asset for asset in assets or []
        if isinstance(asset, dict) and not _is_palette_asset(asset)
    ]


def _definition_named_in_body(definition, body):
    """Whether the shot prose names this definition's subject."""
    name = _normalise_reference_name((definition or {}).get("name"))
    return bool(name) and (" " + name + " ") in body


def _clean_prompt_references(prompt, selected_definitions):
    """Remove definitions and retention lines for references that were not loaded."""
    selected_subjects = {
        definition["subject"] for definition in selected_definitions
        if isinstance(definition, dict)
    }
    all_definitions = _prompt_subject_definitions(prompt)
    unselected_names = {
        definition["subject"]: definition["name"]
        for definition in all_definitions
        if definition["subject"] not in selected_subjects
    }

    def neutralise_body(text):
        def replace(match):
            number = int(match.group(1))
            return unselected_names.get(number, match.group(0))
        text = re.sub(r"<Subject\s+(\d+)>", replace, text, flags=re.IGNORECASE)
        # A source label removed by the plan leaves a gap behind it.
        text = re.sub(r"[ \t]{2,}", " ", text)
        return re.sub(r"[ \t]+([,.;:])", r"\1", text)

    lines = str(prompt or "").splitlines()
    out = []
    section = None
    header = ""
    block = []

    def flush():
        nonlocal header, block
        if section == "subject_definitions":
            kept = []
            for line in block:
                match = _PROMPT_SUBJECT_DEFINITION_RE.match(line.strip())
                if match:
                    subject = re.search(r"<Subject\s+(\d+)>", match.group(0), re.IGNORECASE)
                    if subject and int(subject.group(1)) not in selected_subjects:
                        continue
                kept.append(line)
            if any(line.strip() for line in kept):
                out.append(header)
                out.extend(kept)
        elif section == "retention_analysis":
            kept = []
            for line in block:
                subjects = {
                    int(number) for number in re.findall(
                        r"<Subject\s+(\d+)>", line, re.IGNORECASE,
                    )
                }
                if subjects and not subjects.issubset(selected_subjects):
                    continue
                kept.append(line)
            if any(line.strip() for line in kept):
                out.append(header)
                out.extend(kept)
        else:
            if header:
                out.append(neutralise_body(header))
            out.extend(neutralise_body(line) for line in block)
        header = ""
        block = []

    for line in lines:
        name = _prompt_section_name(line)
        if name:
            flush()
            section = name
            header = line
        else:
            block.append(line)
    flush()
    return "\n".join(out).strip()


def _select_prompt_reference_plan(assets, prompt, keys, source, allow=None):
    """Return selected assets, rewritten prompt, and the selected definitions.

    ``allow`` is a set of subject numbers a definition has to be in to be
    attached, or ``None`` to leave the selection unrestricted. A keyframe uses
    it to keep a multi-location scene to the one set it shows.

    A shot with body labels selects only the definitions those labels cite. A
    shot without labels matches its prose against the definition names instead
    of attaching the whole film's definitions; the palette always stays because
    the shared style block grades every shot with it.
    """
    source = str(source or "").casefold()
    if source == "picture":
        pattern = _PICTURE_REFERENCE_RE
        label = "Picture"
    elif source == "video":
        pattern = _VIDEO_REFERENCE_RE
        label = "Video"
    else:
        raise ValueError("reference source must be picture or video")
    text = str(prompt or "")
    definitions = {
        (definition["kind"], definition["number"]): definition
        for definition in _prompt_subject_definitions(text)
    }
    used_subjects, body_sources = _prompt_body_citations(text)
    has_body_citations = bool(used_subjects or body_sources)
    source_definitions = [
        definition for definition in definitions.values()
        if definition["kind"] == source
    ]
    # A one-shot prompt names its place in the scene heading. That heading is
    # authoritative even if the body cites another location in passing, so a
    # street shot cannot attach the foyer and family room just because they
    # appear in the film-wide definitions or in a cited sentence.
    place_key = ""
    if source == "video":
        body_text = _prompt_reference_body(text)
        if len(_STORYBOARD_SHEET_SHOT_RE.findall(body_text)) == 1:
            slug = _SHOT_SLUG_RE.search(body_text)
            if slug:
                place_key = _normalise_reference_name(slug.group(0))
    if has_body_citations:
        candidates = [
            definition for definition in source_definitions
            if definition["subject"] in used_subjects
            or (source, definition["number"]) in body_sources
        ]
    else:
        # The definition block is written for the whole film, so a shot line
        # with no labels used to look like a citation of every definition in
        # it. Match the shot's own prose against the definition names instead:
        # a neighborhood shot must not load the foyer and family room made for
        # another scene. The palette is the exception, because the shared style
        # block grades every shot with it.
        body = " " + _normalise_reference_name(_prompt_reference_body(text)) + " "
        candidates = [
            definition for definition in source_definitions
            if _definition_named_in_body(definition, body)
        ]
        palettes = [
            definition for definition in source_definitions
            if _is_palette_definition(definition)
        ]
        candidates += [
            definition for definition in palettes if definition not in candidates
        ]
        if not candidates and len(source_definitions) == 1:
            candidates = source_definitions
    if place_key:
        place_candidates = [
            definition for definition in source_definitions
            if _definition_named_in_body(definition, " " + place_key + " ")
        ]
        if place_candidates:
            candidates = place_candidates
    if allow is not None:
        candidates = [
            definition for definition in candidates
            if definition["subject"] in allow
        ]
    selected = []
    selected_definitions = []
    remap = {}
    for definition in candidates:
        number = definition["number"]
        asset = _resolve_prompt_subject(assets, keys, definition["name"])
        if asset is None:
            continue
        selected_definitions.append(definition)
        for index, existing in enumerate(selected, 1):
            if existing is asset:
                remap[number] = index
                break
        else:
            selected.append(asset)
            remap[number] = len(selected)
    # A label this plan does not attach must not survive in the prompt: rewrite
    # it to the name it defined, or drop it when it had no definition. This runs
    # before renumbering, while the labels still carry their original numbers,
    # so an unattached label can never collide with a selected one's new number.
    names = {
        (definition["kind"], definition["number"]): definition["name"]
        for definition in definitions.values()
    }
    attached = set(remap)

    def clean_source(match):
        number = int(match.group(1))
        if number in attached:
            return match.group(0)
        return names.get((source, number), "")

    # Definition and retention blocks keep their labels verbatim: the cleanup
    # that follows parses those lines to drop the unattached definitions. Only
    # labels left in the prose are rewritten.
    lines = []
    in_definitions = False
    for line in text.splitlines():
        header = _PROMPT_SECTION_HEADER_RE.match(line)
        if header:
            in_definitions = header.group(1).casefold() in {
                "subject_definitions", "retention_analysis",
            }
        lines.append(line if in_definitions else pattern.sub(clean_source, line))
    text = "\n".join(lines)
    if remap:
        def renumber(match):
            number = int(match.group(1))
            return "<%s %d>" % (label, remap.get(number, number))
        text = pattern.sub(renumber, text)
    return selected, text, selected_definitions




_LOCATION_EMPTY_GUARD = (
    "The location is completely empty: no people, characters, animals or "
    "creatures appear anywhere in the frame at any point."
)

# Older location prompts end with an orbit block that asks for a "main
# subject" and to preserve "every person".  H3 follows that over the earlier
# no-people sentence and invents a figure, so rewrite the wording before the
# still and video passes (this also changes the cache key and refreshes old
# location clips).
_LEGACY_LOCATION_PERSON_PHRASES = (
    (
        "orbit around the main subject",
        "orbit around the center of the empty location",
    ),
    (
        "Preserve every person and object in the same world position, "
        "orientation, shape and pose throughout.",
        "Preserve every object and surface in the same world position, "
        "orientation, shape and finish throughout.",
    ),
    (
        "Faces, hands, clothing and liquids remain frozen with their "
        "natural appearance intact.",
        "Materials and liquids remain frozen with their natural appearance "
        "intact.",
    ),
    (
        "Raw handheld documentary footage captured on a small consumer camera or phone.",
        "Raw documentary footage captured on a small consumer camera.",
    ),
    (
        "A single continuous take held at arm's length with visible hand shake, "
        "imperfect framing, late reframes and hunt-for-focus",
        "A single locked-off plate with steady framing and deep focus",
    ),
    (
        "Everything is unstaged and unglamorous: real people with unretouched skin, "
        "sweat, wrinkles and rumpled everyday clothing, and real rooms",
        "Everything is unstaged and unglamorous: real rooms",
    ),
    (
        "Every shot reads as captured footage of real people in a real place",
        "Every frame reads as captured footage of a real place",
    ),
    (
        "Cinema-verite and found-footage variants keep the same unstaged handheld capture.",
        "Cinema-verite and found-footage variants keep the same unstaged documentary capture.",
    ),
)


def _empty_location_prompt(prompt):
    """Keep a location reference clip empty, including older saved prompts.

    The final sentence is deliberate: H3 attends most strongly to the end of
    the prompt, so the empty-set instruction must come after the camera block
    rather than only in the middle of the description.
    """
    text = str(prompt or "")
    for old, new in _LEGACY_LOCATION_PERSON_PHRASES:
        text = text.replace(old, new)
    # Catch the same cues in custom saved prompts whose wording differs from
    # the built-in style preset.
    text = re.sub(r"\breal\s+people\b", "real locations", text, flags=re.IGNORECASE)
    text = re.sub(r"\bheld\s+at\s+arm'?s\s+length\b", "locked off", text, flags=re.IGNORECASE)
    text = re.sub(r"\bvisible\s+hand\s+shake\b", "a steady frame", text, flags=re.IGNORECASE)
    text = re.sub(r"\bhand-?held\b", "locked-off", text, flags=re.IGNORECASE)
    if _LOCATION_EMPTY_GUARD not in text:
        text = "%s\n\n%s" % (text.rstrip(), _LOCATION_EMPTY_GUARD)
    return text


#: An orbit paragraph in an older saved location prompt: it asks the camera to
#: go around the set (the still paragraph to drop) or names the frozen instant
#: that follows it. Older prompts word that move as a rotation, a revolution or
#: a full circle rather than an orbit, so every wording is caught here; any of
#: them in an image prompt makes the still look like a 360 panorama.
_LOCATION_ORBIT_PARAGRAPH_RE = re.compile(
    r"\b(?:camera|viewpoint|view)\b[^.]*"
    r"\b(?:orbit|revolv|rotat|circl|sweep)\w*"
    r"|\bonly the camera moves\b"
    r"|\breturning to the starting viewpoint\b"
    r"|\b360(?:-|\s)?(?:degree|deg|°)",
    re.IGNORECASE,
)


def _character_isolation_sentence():
    """The clause a character still closes with, from the writer's one copy.

    It lives with the character sheet text the writer produces, so the studio
    reads that definition instead of holding a second one and the two cannot
    drift apart.
    """
    try:
        from .nodes_writing import CHARACTER_SHEET_ISOLATION
    except ImportError:
        return ""
    return CHARACTER_SHEET_ISOLATION


def _character_reference_prompt(prompt):
    """A character still prompt that keeps props out of the frame.

    The clause closes the integrated description, before the soundscape
    sections, because a held object is written as part of the body and a
    trailing instruction carries more weight than one buried mid-paragraph. A
    prompt that already carries the clause has that copy moved to the closing
    position instead of being said twice, so a list entry the writer closed
    with it still ends on the instruction that decides the frame.
    """
    text = str(prompt or "").strip()
    clause = _character_isolation_sentence()
    if not text or not clause:
        return text
    if clause in text:
        text = text.replace(clause, " ")
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"[ \t]+([,.;:])", r"\1", text)
        text = text.strip()
    marker = "\n\noverall_soundscape:"
    if marker in text:
        head, tail = text.split(marker, 1)
        return head.rstrip() + " " + clause + marker + tail
    return text + " " + clause


def _location_still_prompt(prompt):
    """The set description alone, without the video's camera-orbit block.

    A generated location prompt ends with ``LOCATION_REFERENCE_CAMERA_SUFFIX``,
    which asks the video pass to orbit the set. The still rendered before that
    video is one frozen view, so the orbit block belongs to the video prompt
    only. Older saved prompts worded the block differently, so when the exact
    suffix is absent its orbit paragraphs are dropped instead; a hand-written
    prompt with neither is unchanged.
    """
    text = str(prompt or "")
    marker = ""
    try:
        from .nodes_writing import LOCATION_REFERENCE_CAMERA_SUFFIX
        marker = str(LOCATION_REFERENCE_CAMERA_SUFFIX or "").strip()
    except ImportError:
        marker = ""
    if marker:
        index = text.find(marker)
        if index > 0:
            return text[:index].rstrip()
    paragraphs = re.split(r"\n\s*\n", text)
    kept = [
        paragraph for paragraph in paragraphs
        if not _LOCATION_ORBIT_PARAGRAPH_RE.search(paragraph)
    ]
    if len(kept) == len(paragraphs):
        return text
    return "\n\n".join(kept).strip()


def _strip_other_references(prompt, prop_names=()):
    """The location's own description, with every other asset removed.

    A location no longer draws another asset, but its prose is the only thing
    that still describes the place. What goes is the machinery that exists only
    to bind pictures: the definition and retention blocks, the labels, the
    "visual anchors" clause and the ``[reference generation]`` marker. A
    citation inside the description becomes the name it defined, so
    "<Subject 1> as the central lamp" reads "BRASS LENS as the central lamp":
    deleting the words instead leaves fragments like "beside.". A sentence
    that then names a registered prop is dropped whole, because its clauses
    describe that object and would put it in the frame; the room's remaining
    sentences stay. A line whose citation has no definition is dropped, and a
    section left with nothing in it goes with its header. Blank lines and
    section headers stay as paragraph breaks: the still pass drops the orbit
    block paragraph by paragraph, so joining every line would make one
    paragraph of the whole prompt and lose the description with it.
    """
    strip_props = None
    if prop_names:
        try:
            from .nodes_writing import strip_prop_sentences
        except ImportError:
            strip_props = None
        else:
            strip_props = strip_prop_sentences
    text = str(prompt or "")
    definitions = _prompt_subject_definitions(text)
    subjects = {
        definition["subject"]: definition["name"]
        for definition in definitions
    }
    sources = {
        (definition["kind"], definition["number"]): definition["name"]
        for definition in definitions
    }

    def clean(line):
        """This line with its citations named, or None when it cannot be repaired."""
        broken = []

        def subject_name(match):
            name = subjects.get(int(match.group(1)))
            if name is None:
                broken.append(match.group(0))
                return ""
            return name

        def source_name(match):
            name = sources.get((match.group(1).casefold(), int(match.group(2))))
            if name is None:
                broken.append(match.group(0))
                return ""
            return name

        line = re.sub(
            r"<\s*Subject\s+(\d+)\s*>", subject_name, line, flags=re.IGNORECASE,
        )
        line = re.sub(
            r"<\s*(Picture|Video)\s+(\d+)\s*>", source_name, line,
            flags=re.IGNORECASE,
        )
        if broken:
            return None
        # The anchor clause says which pictures to use, not what the place is.
        line = re.sub(
            r",?\s*using\b[^.]*?\bas\s+visual\s+anchors?\b", "", line,
            flags=re.IGNORECASE,
        )
        line = re.sub(
            r"^\s*\[reference generation\]\s*", "", line, flags=re.IGNORECASE,
        )
        if strip_props is not None:
            line = strip_props(line, prop_names)
        line = re.sub(r"[ \t]{2,}", " ", line)
        line = re.sub(r"[ \t]+([,.;:])", r"\1", line)
        line = re.sub(r"[,;:]\s*([.;:])", r"\1", line)
        line = re.sub(r"\.\s*\.", ".", line)
        return line.strip()

    dropped_sections = {"subject_definitions", "retention_analysis"}
    preamble = []
    sections = []
    section = ""
    header = ""
    body = []

    def flush():
        nonlocal header, body
        if section not in dropped_sections:
            kept = []
            blank = False
            for line in body:
                cleaned = clean(line)
                if cleaned is None or not re.search(r"[A-Za-z0-9]", cleaned):
                    # A blank line is a paragraph break: it survives only
                    # between two kept lines, so no run of blanks or trailing
                    # blank is left behind.
                    blank = blank or not str(line).strip()
                    continue
                if kept and blank:
                    kept.append("")
                blank = False
                kept.append(cleaned)
            if header:
                if kept:
                    sections.append((header, kept))
            else:
                preamble.extend(kept)
        header, body = "", []

    for line in text.splitlines():
        header_match = _PROMPT_SECTION_HEADER_RE.match(line)
        if header_match:
            flush()
            section = header_match.group(1).casefold()
            header = header_match.group(1) + ":"
            remainder = line[header_match.end():].strip()
            if remainder:
                body.append(remainder)
            continue
        body.append(line)
    flush()

    output = [line for line in preamble if re.search(r"[A-Za-z0-9]", line)]
    for header, lines in sections:
        if output:
            output.append("")
        output.append(header)
        output.extend(lines)
    return "\n".join(output).strip()


def _registered_prop_names(assets):
    """The prop names a saved location prompt could still be citing."""
    names = []
    if not isinstance(assets, dict):
        return names
    for asset in assets.get("prop_list") or []:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "").strip()
        # The writer's location prompt cites the registry name in uppercase,
        # while the list entry carries the display name.
        for candidate in (name, name.upper()):
            if candidate and candidate not in names:
                names.append(candidate)
    return names


def _select_location_references(assets, prompt):
    """A location is generated from its own words alone.

    No character or prop picture is attached to the location still or its orbit
    video, and the prompt sent for both carries no reference machinery and
    names no registered prop: the definition and retention blocks, the labels,
    the anchor clause and every sentence that named a prop are gone, while the
    rest of the scene's own sentences stay whole.
    """
    return [], _strip_other_references(prompt, _registered_prop_names(assets))


# The shot line opens with its scene heading, whose time of day belongs to the scene and would
# fight a shot that opens at another hour. Only the heading's place reaches a keyframe or a shot
# render; the shot's own prose stays the one source of its light.
#: The same hour a locked heading keeps; one pattern decides both.
_STORYBOARD_HEADING_TIME_RE = _SCENE_TIME_SUFFIX_RE
_STORYBOARD_SHOT_MARKER_RE = re.compile(r"^\s*\[\s*shot\s+\d+\s*\]\s*", re.IGNORECASE)


def _strip_shot_heading_time(prompt):
    """Reduce each shot's scene heading to its place, dropping its time of day."""
    lines = []
    for line in str(prompt or "").splitlines():
        marker = _STORYBOARD_SHOT_MARKER_RE.match(line)
        start = marker.end() if marker else 0
        heading, rest = split_scene_heading(line[start:])
        cut = (_STORYBOARD_HEADING_TIME_RE.search(heading)
               or _SCENE_TIME_JUMP_RE.search(heading))
        if cut is None:
            lines.append(line)
            continue
        place = heading[:cut.start()].rstrip(" ,;.")
        rest = rest.lstrip()
        if not rest:
            line = "%s%s." % (line[:start], place)
        elif rest[0] in ".,;:":
            line = "%s%s%s" % (line[:start], place, rest)
        else:
            line = "%s%s. %s" % (line[:start], place, rest)
        lines.append(line)
    return "\n".join(lines)


def _lock_shot_heading_time(prompt, time_of_day):
    """Rewrite each shot line's scene-heading time to the scene's locked time."""
    wanted = " ".join(str(time_of_day or "").split()).upper()
    if not wanted:
        return prompt
    lines = []
    for line in str(prompt or "").splitlines():
        marker = _STORYBOARD_SHOT_MARKER_RE.match(line)
        start = marker.end() if marker else 0
        heading, rest = split_scene_heading(line[start:])
        if not heading:
            lines.append(line)
            continue
        place = _place_without_time(heading).rstrip(" ,;.") or heading.rstrip(" .")
        new_heading = "%s - %s" % (place, wanted)
        rest = rest.lstrip()
        if not rest:
            lines.append("%s%s." % (line[:start], new_heading))
        elif rest[0] in ".,;:":
            lines.append("%s%s%s" % (line[:start], new_heading, rest))
        else:
            lines.append("%s%s. %s" % (line[:start], new_heading, rest))
    return "\n".join(lines)


def _storyboard_shot_camera(prompt):
    """The camera phrase of the shot line in a keyframe prompt, or ""."""
    for line in str(prompt or "").splitlines():
        marker = _STORYBOARD_SHOT_MARKER_RE.match(line)
        if marker is None:
            continue
        camera, _action = split_shot_camera(line[marker.end():])
        camera = " ".join(str(camera or "").split()).strip(" .,;:")
        if camera:
            return camera
    return ""


def _storyboard_camera_phrase(shot, prompt=""):
    """The camera phrase this shot frames with: the plan's own, else its shot line."""
    camera = " ".join(str((shot or {}).get("camera") or "").split())
    return camera or _storyboard_shot_camera(prompt)


def _select_shot_references(assets, prompt, time_of_day=""):
    """Pick cited character/prop images and cited location videos for one shot.

    A location video is attached only when it was made at the shot's locked
    hour: a night run must not load a daylight plate and relight the scene.
    A location with no recorded hour still passes, so projects saved before
    the hour was recorded keep their references.
    """
    wanted = _normalise_time_of_day(time_of_day)
    if wanted and isinstance(assets, dict):
        locations = assets.get("location_list")
        if isinstance(locations, (list, tuple)):
            filtered = dict(assets)
            filtered["location_list"] = [
                asset for asset in locations
                if not isinstance(asset, dict)
                or _location_time_matches(
                    _reference_time_of_day(asset), wanted,
                )
            ]
            assets = filtered
    image_refs, text, image_definitions = _select_prompt_reference_plan(
        assets, prompt, ("character_list", "prop_list"), "picture",
    )
    video_refs, text, video_definitions = _select_prompt_reference_plan(
        assets, text, ("location_list",), "video",
    )
    text = _clean_prompt_references(text, image_definitions + video_definitions)
    return image_refs, video_refs, text


def _shot_reference_lines(prompt, image_refs, video_refs):
    """One console line per attached reference, in attachment order.

    Each line names the label the prompt now uses, the subject it came from
    and the asset that was loaded. The rewritten prompt numbers every kept
    label to its slot, so a picture label is the position in ``image_refs``.
    A label outside the batch is skipped instead of printed with a wrong asset.
    """
    lines = []
    for kind, refs, label in (
        ("picture", image_refs, "Picture"),
        ("video", video_refs, "Video"),
    ):
        refs = [asset for asset in refs or [] if isinstance(asset, dict)]
        found = {}
        for definition in _prompt_subject_definitions(prompt):
            if definition["kind"] != kind:
                continue
            number = definition["number"]
            if 1 <= number <= len(refs):
                found.setdefault(number, definition)
        for number in sorted(found):
            definition = found[number]
            name = " ".join(str(refs[number - 1].get("name") or "").split())
            lines.append(
                "%s %d: <Subject %d> %s"
                % (label, number, definition["subject"], name or "?")
            )
    return lines


def _unify_reference_batch(tensors):
    """Make a mixed-size reference set into one IMAGE batch.

    H3 sizes every reference itself, so a batch only has to share one frame
    size. The canvas takes the aspect of the largest reference, because that is
    the one with the most detail, and every reference is fitted inside it
    without cropping, so nothing is squashed. Its short edge reaches H3's 2048px
    reference target rather than the 1024px token guard, so a full-size keyframe
    or character sheet keeps the detail H3 would take from it. Only a set past
    the reference cap is built at the guard size, which H3 applies to it anyway.
    """
    sizes = [(int(tensor.shape[1]), int(tensor.shape[2])) for tensor in tensors]
    if len(set(sizes)) < 2:
        return tensors
    anchor_h, anchor_w = max(sizes, key=lambda size: size[0] * size[1])
    budget = (
        REFERENCE_TOKEN_SHORT_EDGE
        if len(sizes) > REFERENCE_TOKEN_MAX_REFS
        else REFERENCE_CANVAS_SHORT_EDGE
    )
    # Never upscale past the largest reference's own short edge: a canvas bigger
    # than its detail would only invent pixels.
    short = min(budget, max(min(height, width) for height, width in sizes))
    scale = short / float(max(1, min(anchor_h, anchor_w)))
    height = max(1, int(round(anchor_h * scale)))
    width = max(1, int(round(anchor_w * scale)))
    return [
        tensor if (int(tensor.shape[1]), int(tensor.shape[2])) == (height, width)
        else _resize_and_pad_image(tensor, width, height, "black", "bilinear")
        for tensor in tensors
    ]


def _load_selected_reference_batch(assets):
    """Load a selected subset of generated references for one still pass."""
    import torch
    tensors = []
    for asset in assets:
        if not isinstance(asset, dict) or not _asset_exists(asset):
            continue
        try:
            tensors.append(_load_asset_tensor(asset))
        except Exception as error:
            print("[FilmAuteurStudio] cannot load selected location reference: %s" % error)
    if not tensors:
        return None
    return torch.cat(_unify_reference_batch(tensors), dim=0)


def _load_location_reference_batch(assets, base_w, base_h):
    """Load the selected saved location clips as a fresh attachment batch."""
    refs = {}
    for index, asset in enumerate(assets or [], 1):
        if not isinstance(asset, dict):
            continue
        if asset.get("kind") == "image" and not asset.get("reference_video_url"):
            # A place the user filled with a stored still has no clip to decode:
            # its picture is the whole reference.
            try:
                still = _load_asset_tensor(asset)
            except Exception as error:
                print(
                    "[FilmAuteurStudio] cannot load location still %s: %s"
                    % (asset.get("name"), error)
                )
                continue
            refs["ref_video_%d" % index] = still
            continue
        try:
            frames = _load_video_frames(asset, base_w, base_h)
        except Exception as error:
            print("[FilmAuteurStudio] cannot load location reference %s: %s" % (asset.get("name"), error))
            continue
        refs["ref_video_%d" % index] = frames
    return refs or None


def _reference_assets_missing(values, assets, project_path=""):
    """True when a connected reference list has entries but no usable image."""
    assets = assets if isinstance(assets, dict) else {}
    for key in ("character_list", "prop_list", "location_list"):
        entries = _list_entries(values.get(key))
        if not entries:
            continue
        ready = {
            asset.get("name") for asset in assets.get(key, [])
            if isinstance(asset, dict) and _asset_in_project(asset, project_path)
            and (key != "location_list" or asset.get("pipeline") == LOCATION_PIPELINE)
        }
        if any(entry.get("name") not in ready for entry in entries):
            return True
    return False


def _storyboards_missing(project, assets, project_path=""):
    """True when any planned shot has no usable storyboard asset."""
    shots = [shot for shot in (project.get("shots") or []) if isinstance(shot, dict)]
    if not shots:
        return False
    assets = assets if isinstance(assets, dict) else {}
    ready = {
        asset.get("shot_id") for asset in assets.get("storyboards", [])
        if isinstance(asset, dict) and _asset_in_project(asset, project_path)
    }
    return any(shot.get("id") not in ready for shot in shots)


def _prompt_from_saved_shots(shots):
    """Rebuild a prompt from a project saved before it kept its own text."""
    sections = []
    for shot in shots or []:
        if not isinstance(shot, dict):
            continue
        text = str(shot.get("prompt") or "").strip()
        if text and (not sections or sections[-1] != text):
            sections.append(text)
    return " | ".join(sections)


def _generated_references(assets, project_path=""):
    """True when this project already has a generated reference image on disk."""
    assets = assets if isinstance(assets, dict) else {}
    for key in ("character_list", "prop_list", "location_list"):
        for asset in assets.get(key, []) or []:
            if not isinstance(asset, dict) or not _asset_in_project(asset, project_path):
                continue
            if key == "location_list" and asset.get("pipeline") != LOCATION_PIPELINE:
                continue
            return True
    return False


def _generated_storyboards(assets, project_path=""):
    """True when this project already has a generated storyboard keyframe."""
    assets = assets if isinstance(assets, dict) else {}
    for asset in assets.get("storyboards", []) or []:
        if isinstance(asset, dict) and _asset_in_project(asset, project_path):
            return True
    return False


def _auto_mode(assets, project_path=""):
    """The mode auto settles on, read from what the project already generated.

    Nothing generated is a text render, references alone are reference mode,
    storyboards alone are keyframes, and both together are all. Auto never asks
    for an asset the user has not generated, so a fresh project starts in text
    instead of quietly building references first.
    """
    have_references = _generated_references(assets, project_path)
    have_storyboards = _generated_storyboards(assets, project_path)
    if have_references and have_storyboards:
        return "all"
    if have_storyboards:
        return "keyframes"
    if have_references:
        return "reference"
    return "text"


def _ensure_mode_assets(*, node_id, project, values, assets, mode, model,
                        image_model=None, location_model=None, clip, vae, audio_vae,
                        image_vae=None, seed, steps, sampler_name, scheduler,
                        aspect_ratio, megapixels, settings):
    """Fill the asset sets required by the Render tab's mode before a render."""
    project_path = project.get("project_path") or ""
    requested = str(mode or "auto").strip().lower()
    if requested == "auto":
        # auto follows the assets this project has already generated, so a fresh
        # project renders in text mode instead of building references first.
        mode = _auto_mode(assets, project_path)
        print("[FilmAuteurStudio] mode=auto: resolved %s from the generated assets" % mode)
    else:
        mode = requested
    want_references = mode in ("reference", "all")
    want_storyboards = mode in ("keyframes", "all")
    if not (want_references or want_storyboards):
        print("[FilmAuteurStudio] mode=text: nothing to generate before rendering")
        return True
    need_references = want_references and _reference_assets_missing(
        values, assets, project_path,
    )
    need_storyboards = want_storyboards and _storyboards_missing(
        project, assets, project_path,
    )
    if not (need_references or need_storyboards):
        return True
    print(
        "[FilmAuteurStudio] mode=%s: generating missing %s before rendering"
        % (mode, "references and storyboards" if need_references and need_storyboards
           else "references" if need_references else "storyboards")
    )
    return _generate_assets(
        node_id=node_id, project=project, values=values, assets=assets,
        model=model, image_model=image_model,
        location_model=location_model if location_model is not None else model,
        clip=clip, vae=vae, audio_vae=audio_vae, image_vae=image_vae,
        generate_references=need_references,
        generate_storyboards=need_storyboards,
        force_references=False, force_storyboards=False,
        seed=seed, steps=steps, sampler_name=sampler_name, scheduler=scheduler,
        aspect_ratio=aspect_ratio, megapixels=megapixels, settings=settings,
    )


def _guard_continuity(project, values, assets, settings, uses_references=True):
    """Warn before rendering when the existing continuity controls are unarmed."""
    shots = [shot for shot in (project.get("shots") or []) if isinstance(shot, dict)]
    if len(shots) < 2:
        return
    if bool(settings.get("identity_guard", True)) and not uses_references:
        # A text render attaches no references, so prompt-only identity is the
        # mode the user chose, not a guard failure.
        print("[FilmAuteurStudio] identity guard: this render attaches no references; "
              "cross-shot identity is prompt-only")
    elif bool(settings.get("identity_guard", True)):
        character_text = str(values.get("character_list") or "").strip()
        generated = [
            asset for asset in (assets.get("character_list") or [])
            if isinstance(asset, dict)
        ]
        if character_text and not generated:
            raise ContinuityGuardError(
                "[FilmAuteurStudio] identity guard: character_list is connected but no "
                "generated character references are available; identity would be "
                "only prompt-driven. Generate references first, or set identity_guard "
                "off for an intentional text-only render."
            )
        elif generated and values.get("reference_face") is None and not bool(
                settings.get("enable_face_detailer", False)):
            print(
                "[FilmAuteurStudio] identity guard: %d character reference(s) exist, but "
                "the face detailer is off; enable it for closer cross-shot identity."
                % len(generated)
            )
    # FilmAuteurH3 has no color guard: each shot keeps the grade the model
    # gave it, and Color FX is off by default.


# ---------------------------------------------------------------------------
# Trimming and re-rendering a clip.
#
# Clips sit end to end, so an edge edit only changes the length of the clip that
# owns that edge; every other clip keeps its own duration and the ones after it
# move with the edge. Trimming keeps the marks as a timeline edit and is applied
# when the segment is played back. An extension generates only the seconds the
# edge gained, pinning the clip's own visible edge frame in a short H3 pass and
# splicing the new material around the media it already has, so the take's
# motion continues instead of its opening action being played again.

# One frame at 24 fps. The generated run opens on the clip's own edge
# frame, so the join keeps that original frame and skips the duplicate.
# A longer crossfade visibly double-exposed the two takes.
CROSS_SHOT_MIN_FRAMES = 22
# A clip always keeps at least this much of its media on screen.
_MIN_SHOT_SECONDS = 0.5


def _edge_seconds(shot, name):
    """One trim or extension tally in seconds, tolerant of stale project files."""
    try:
        value = float(shot.get(name) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    # A project file can carry Infinity or NaN (JSON reads both), and neither
    # names seconds of trim or material to generate.
    if value != value or value in (float("inf"), float("-inf")):
        return 0.0
    return max(0.0, round(value, 3))


def _shot_media_duration(shot):
    """How long the segment file itself is, before trims and pending material."""
    try:
        value = float(shot.get("source_duration") or shot.get("duration") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    # A non-finite length has no frame on disk to decode or splice against.
    if value != value or value in (float("inf"), float("-inf")):
        return 0.0
    return max(0.0, value)


def _finite_seconds(value):
    """One non-negative finite number of seconds, or zero for anything else.

    A project file can carry a null, a numeric string, NaN or Infinity; none of
    them is a span of rendered material, so they all read as zero.
    """
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if seconds != seconds or seconds in (float("inf"), float("-inf")):
        return 0.0
    return max(0.0, round(seconds, 3))


def _shot_edge_plan(shot, media=None):
    """The clip's media length and its trim marks.

    A clip always keeps ``_MIN_SHOT_SECONDS`` of its media, so its trims can
    never claim more than that leaves, however the project file was edited. The
    tail gives way first, which keeps the clip's in-point where it was.
    ``media`` names the length a pass is about to give the clip, so the plan
    describes the material that pass saves rather than the one it replaces.
    """
    media = (_shot_media_duration(shot) if media is None
             else _finite_seconds(media))
    trim_in = _edge_seconds(shot, "trim_in")
    trim_out = _edge_seconds(shot, "trim_out")
    if media > 0:
        limit = max(0.0, round(media - _MIN_SHOT_SECONDS, 3))
        trim_out = round(min(trim_out, limit), 3)
        trim_in = round(min(trim_in, max(0.0, limit - trim_out)), 3)
    else:
        trim_in = trim_out = 0.0
    return {"media": media, "trim_in": trim_in, "trim_out": trim_out}


#: The version of the shot latent file this pack writes. Version 2 records the
#: exact material the latent covers; a version 1 file predates that record.
SHOT_LATENT_VERSION = 2


def _shot_latent_span(shot, media=None):
    """The rendered material a shot's saved base latent covers.

    The span is clamped exactly like the clip's slot, and ``media`` names the
    length a pass is about to give the clip, so a render records the material
    it is saving rather than the clip it replaces. A missing shot has no
    rendered material, so its span is the empty one.
    """
    plan = _shot_edge_plan(shot if isinstance(shot, dict) else {}, media=media)
    return {
        "media": round(float(plan["media"]), 3),
        "trim_in": round(float(plan["trim_in"]), 3),
        "trim_out": round(float(plan["trim_out"]), 3),
    }


def _shot_latent_is_whole(span):
    """True when a shot shows all of the rendered material it has.

    Only then is the full-source base latent exactly the material the clip
    shows. A clip trimmed at either edge, or cut in two, shows a window of its
    source, and the whole-source latent is not that shot's own.
    """
    if not isinstance(span, dict):
        return False
    return (_finite_seconds(span.get("trim_in")) <= 0.0
            and _finite_seconds(span.get("trim_out")) <= 0.0)


def _saved_latent_span(payload):
    """The material recorded inside a saved latent file, or None.

    A version 1 latent was written before the record existed. It is the whole
    rendered source of the render that wrote it with no span to check, so it
    only stands for a clip that is not trimmed.
    """
    if not isinstance(payload, dict):
        return None
    span = payload.get("span")
    if not isinstance(span, dict):
        return None
    return {
        "media": _finite_seconds(span.get("media")),
        "trim_in": _finite_seconds(span.get("trim_in")),
        "trim_out": _finite_seconds(span.get("trim_out")),
    }


def _shot_index(shot):
    """The clip's shot number, or None when it carries no usable number.

    The project writes an integer, but a hand-edited or older file can hold
    " 3 " or "2.5", so the number is read as a finite float first and the
    fraction dropped the way the timeline displays it.
    """
    if not isinstance(shot, dict):
        return None
    try:
        number = float(shot.get("index"))
    except (TypeError, ValueError):
        return None
    if number != number or abs(number) == float("inf"):
        return None
    return int(number)


def _split_shot_in_project(project, shot_id, at_seconds):
    """Cut one clip in two at a point on its timeline slot.

    Both halves keep the same rendered segment and only their trim marks change,
    so a rendered clip is never rendered again; an unrendered plan is cut on its
    durations alone. The left half keeps the id and the first index, and the
    right half gets a fresh id, so the Timeline and the project file can always
    tell the two apart.
    """
    shots = project.get("shots") or []
    index, shot = next(
        ((position, item) for position, item in enumerate(shots)
         if isinstance(item, dict) and item.get("id") == str(shot_id)),
        (None, None),
    )
    if shot is None:
        raise RuntimeError("there is no shot named %s" % (shot_id or "(empty)"))
    try:
        duration = float(shot.get("duration") or 0.0)
        start = float(shot.get("start") or 0.0)
    except (TypeError, ValueError):
        raise RuntimeError("shot %s has no usable duration" % shot_id)
    at = max(0.0, min(float(at_seconds or 0.0), duration))
    if not (_MIN_SHOT_SECONDS <= at <= max(_MIN_SHOT_SECONDS, duration - _MIN_SHOT_SECONDS)):
        raise RuntimeError(
            "shot %s can only be cut at least %g s from either end"
            % (shot_id, _MIN_SHOT_SECONDS)
        )
    plan = _shot_edge_plan(shot)
    left = dict(shot)
    right = dict(shot)
    # The split keeps the film's place on its timeline: both halves occupy the
    # slot the clip already had instead of all later clips moving.
    left["duration"] = round(at, 3)
    left["start"] = round(start, 3)
    left["end"] = round(start + at, 3)
    right["duration"] = round(duration - at, 3)
    right["start"] = round(start + at, 3)
    right["end"] = round(start + duration, 3)
    right["id"] = "%s_split_%s" % (
        str(shot_id), uuid.uuid4().hex[:6],
    )
    # Both halves are on the timeline, so the right one takes the shot number
    # after the left half. The clips cut from the same source after it move
    # down one number instead of leaving a gap, so repeated cuts read Shot 1,
    # Shot 1 (2), Shot 1 (3) in broadcast order, not just as unique names.
    base_label = str(shot.get("label") or "Shot").strip() or "Shot"
    family = re.compile(r"^%s \((\d+)\)$" % re.escape(base_label))
    # A clip before the cut keeps its label, so a renumbered clip never lands
    # on one of them: the right half and the clips after it fill the next
    # numbers in the order they broadcast.
    used_labels = {
        str(item.get("label") or "") for item in shots[:index + 1]
        if isinstance(item, dict)
    }
    number = 2
    while "%s (%d)" % (base_label, number) in used_labels:
        number += 1
    right["label"] = "%s (%d)" % (base_label, number)
    left_index = _shot_index(shot)
    right["index"] = left_index + 1 if left_index is not None else index + 2
    if plan["media"] > 0:
        visible = max(0.0, plan["media"] - plan["trim_in"] - plan["trim_out"])
        if visible > 0:
            # A slot can be longer than its media (pending extension), so the
            # cut maps proportionally onto the frames the clip actually shows.
            source_at = min(
                visible,
                max(0.0, at / max(duration, 1e-6) * visible),
            )
            cut_at = round(plan["trim_in"] + source_at, 3)
            left["trim_out"] = round(max(0.0, plan["media"] - cut_at), 3)
            right["trim_in"] = cut_at
    # A generated head belongs to the left half and a generated tail to the
    # right one: neither half may claim material beyond the cut.
    left.pop("extend_tail", None)
    right.pop("extend_head", None)
    # Both halves keep the same whole-source base latent: each one shows a
    # window of that source, and the finishing pass slices the latent to
    # that window before it upscales the frames.
    shots[index:index + 1] = [left, right]
    # A clip after the new right half moves down one number, and a clip cut
    # from the same source moves down one label number with it, so however
    # many times a half is cut the whole family keeps the broadcast order.
    previous_index = right["index"]
    for item in shots[index + 2:]:
        if not isinstance(item, dict):
            continue
        item_index = _shot_index(item)
        if item_index is None or item_index <= previous_index:
            item_index = previous_index + 1
        item["index"] = item_index
        previous_index = item_index
        if not family.match(str(item.get("label") or "")):
            continue
        old_label = str(item.get("label") or "")
        number += 1
        while "%s (%d)" % (base_label, number) in used_labels:
            number += 1
        item["label"] = "%s (%d)" % (base_label, number)
        used_labels.add(item["label"])
        # A clip cut from this one carries its label forward, so renaming
        # the parent renames its children with it and a nested number never
        # stays behind the number its parent just took.
        prefix = old_label + " ("
        for child in shots[index + 2:]:
            if child is item or not isinstance(child, dict):
                continue
            child_label = str(child.get("label") or "")
            if child_label.startswith(prefix):
                child["label"] = item["label"] + child_label[len(old_label):]
    project["shots"] = shots
    order = project.get("order")
    if isinstance(order, list):
        for position, value in enumerate(order):
            if value == str(shot_id):
                order.insert(position + 1, right["id"])
                break
    return left, right


def _find_shot_cuts(project, shot_id, fps=24):
    """Cut a rendered clip at every hard cut the picture itself shows.

    The clip's visible frames are scanned here, server-side, and each hard cut
    becomes a split on the timeline, so a shot that holds several takes of the
    same setup can be sliced into them without finding the frames by hand.
    """
    shots = project.get("shots") or []
    shot = next(
        (item for item in shots
         if isinstance(item, dict) and item.get("id") == str(shot_id)),
        None,
    )
    if shot is None:
        raise RuntimeError("there is no shot named %s" % (shot_id or "(empty)"))
    path = _asset_path({"file": shot.get("segment")})
    if not path:
        raise RuntimeError("shot %s has no rendered clip to scan" % shot_id)
    frames = _load_video_frames({"file": shot.get("segment")}, sample=False)
    if frames is None or int(frames.shape[0]) < 2:
        raise RuntimeError("shot %s decoded to no frames to scan" % shot_id)
    try:
        from .nodes_film import detect_scene_cuts
        cuts = detect_scene_cuts(frames)
    except Exception as error:
        raise RuntimeError(
            "shot %s could not be scanned for hard cuts: %s" % (shot_id, error)
        )
    plan = _shot_edge_plan(shot)
    visible = max(0.0, plan["media"] - plan["trim_in"] - plan["trim_out"])
    try:
        duration = float(shot.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    rate = max(1, int(fps or 24))
    times = []
    for cut in cuts or []:
        try:
            seconds = float(cut) / float(rate)
        except (TypeError, ValueError):
            continue
        if visible > 0 and duration > 0:
            seconds = (seconds - plan["trim_in"]) / visible * duration
        else:
            seconds = seconds - plan["trim_in"]
        if _MIN_SHOT_SECONDS <= seconds <= max(
                _MIN_SHOT_SECONDS, duration - _MIN_SHOT_SECONDS):
            times.append(round(seconds, 3))
    times = sorted(set(times))
    # Cut from the last hard cut backwards: every cut then stays a point on the
    # left half that is left after the previous split.
    for at in reversed(times):
        _split_shot_in_project(project, shot_id, at)
    return times


def _find_all_shot_cuts(project, fps=24):
    """Scan every rendered clip once, without following the splits it makes.

    The ids are snapshotted before the first cut: a hard cut creates a new right
    half, but that half is part of the clip already scanned, not a second source
    to scan again. A clip that cannot be decoded is reported and skipped so one
    bad file does not prevent cuts in every other clip.
    """
    targets = [
        str(shot.get("id")) for shot in (project.get("shots") or [])
        if isinstance(shot, dict) and shot.get("segment")
        and not shot.get("covered_by")
    ]
    results = []
    failures = []
    for shot_id in targets:
        current = next(
            (item for item in (project.get("shots") or [])
             if isinstance(item, dict) and str(item.get("id")) == shot_id),
            None,
        )
        if current is None or not current.get("segment"):
            continue
        try:
            results.append((shot_id, _find_shot_cuts(project, shot_id, fps)))
        except Exception as error:
            failures.append((shot_id, str(error)))
    return results, failures
















#: How many stills a camera cut keeps from the clip before it, and how much of
#: that clip they are read from. A cut needs the look at the cut, so only the
#: last seconds of the tail are decoded -- the whole tail is a video reference's
#: span, and three pictures do not need it.
def _cross_shot_source(shots, position):
    """The nearest earlier shot with a clip on disk, walking back over gaps.

    Empty space and shots without a rendered segment hold no tail, so the search
    keeps going instead of stopping at them. The tail therefore comes from the
    last footage the film actually has before this shot.
    """
    for earlier in reversed(shots[:max(0, int(position))]):
        if not isinstance(earlier, dict):
            continue
        if not earlier.get("segment") or not _asset_exists({"file": earlier.get("segment")}):
            continue
        return earlier
    return None


def _cross_shot_end(shot):
    """Where a clip's visible tail ends: its media less the tail trim."""
    plan = _shot_edge_plan(shot)
    if plan["media"] <= 0:
        return None
    return max(0.0, plan["media"] - plan["trim_out"])


#: The extra time an extension pass asks H3 for. The pass opens (or closes) on
#: the clip's own edge frame, which the splice drops as a duplicate of a frame
#: the clip already has; this margin leaves the requested new frames after it.
_EXTENSION_OVERLAP_SECONDS = 0.5


def _shot_pending_edges(shot):
    """The seconds a clip's head and tail still owe, tolerant of old files."""
    return (_edge_seconds(shot, "extend_head"),
            _edge_seconds(shot, "extend_tail"))


def _extension_label(head, tail):
    """The pending spans in a log line: '1.00s head and 0.50s tail'."""
    parts = []
    if head > 0.0005:
        parts.append("%.2fs head" % head)
    if tail > 0.0005:
        parts.append("%.2fs tail" % tail)
    return " and ".join(parts) or "nothing"


def _extension_seed(seed, direction):
    """A stable seed for one continuation pass, apart from the base take."""
    try:
        value = int(seed)
    except (TypeError, ValueError, OverflowError):
        value = 0
    return (value + (202 if direction == "head" else 101)) % (1 << 64)


_EXTENSION_SHOT_HEADER_RE = re.compile(
    r"^\s*\[\s*shot\s+\d+\s*\]", re.IGNORECASE,
)
_EXTENSION_SHOT_INLINE_RE = re.compile(r"\[\s*shot\s+\d+\s*\]", re.IGNORECASE)
#: Shot-specific sections a continuation replaces: they can carry the shot's
#: action, dialogue or cue from its opening, which is exactly what must not be
#: restaged. Definitions, retention and style are kept.
_EXTENSION_DROPPED_SECTIONS = frozenset((
    "summary", "detailed_description", "overall_soundscape",
    "non_diegetic_music",
))


def _extension_guidance(prompt):
    """The shot prompt's identity/style guidance, without its action or sound.

    A continuation must not be handed the shot's full action line: H3 follows
    that line and restages the opening instead of carrying the pinned edge
    forward. Shared subject definitions, retention analysis and the style block
    stay; the selected ``[Shot N]`` block and any summary, detailed description,
    soundscape or music section are dropped. A bare action prompt has no shared
    guidance to keep, so it is dropped whole.

    Returns ``(text, had_soundscape, had_music)``; the flags let the caller
    replace a dropped soundscape with a continuation instruction instead of
    leaving the audio section silent.
    """
    text = str(prompt or "").replace(HARD_CUT_NOTE, "").strip()
    if not text:
        return "", False, False
    palette_subjects = {
        definition["subject"]
        for definition in _prompt_subject_definitions(text)
        if _is_palette_definition(definition)
    }
    section = ""
    lines = text.splitlines()
    has_structure = any(
        _PROMPT_SECTION_HEADER_RE.match(line)
        or _EXTENSION_SHOT_INLINE_RE.search(line)
        for line in lines
    )
    if not has_structure:
        return "", False, False
    kept = []
    in_shot = False
    dropping = False
    had_soundscape = False
    had_music = False
    for line in lines:
        header = _PROMPT_SECTION_HEADER_RE.match(line)
        if header:
            name = header.group(1).casefold()
            section = name
            in_shot = False
            dropping = name in _EXTENSION_DROPPED_SECTIONS
            had_soundscape = had_soundscape or name == "overall_soundscape"
            had_music = had_music or name == "non_diegetic_music"
            if dropping:
                continue
            inline = _EXTENSION_SHOT_INLINE_RE.search(line, header.end())
            if inline:
                prefix = line[:inline.start()].rstrip()
                if prefix.strip():
                    kept.append(prefix)
                in_shot = True
            else:
                kept.append(line)
            continue
        inline = _EXTENSION_SHOT_INLINE_RE.search(line)
        if inline:
            prefix = line[:inline.start()].rstrip()
            if prefix.strip() and not in_shot and not dropping:
                kept.append(prefix)
            in_shot = True
            dropping = False
            continue
        if in_shot or dropping:
            continue
        # The palette chart is not identity or style guidance: its definition
        # describes a swatch row, which a sparse continuation prompt can render
        # literally. Drop its definition, its retention line and any style
        # sentence that points at the chart itself.
        if re.search(r"\bcolou?r palette reference\b", line, re.IGNORECASE):
            continue
        if section == "retention_analysis":
            subject = re.match(r"\s*-\s*<Subject\s+(\d+)>", line, re.IGNORECASE)
            if (subject and int(subject.group(1)) in palette_subjects) or (
                    "swatch layout" in line.casefold()):
                continue
        kept.append(line)
    shared = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return shared, had_soundscape, had_music


def _extension_instruction(prompt, direction, seconds):
    """Identity and style only, plus a description of carrying the pinned edge.

    The original action line is deliberately absent: feeding it back makes H3
    replay the shot from its opening instead of continuing the footage already
    on screen. The pass is told only what the edge is and that the motion
    already in progress should keep developing from it.
    """
    seconds = max(0.0, float(seconds or 0.0))
    shared, had_soundscape, had_music = _extension_guidance(prompt)
    parts = [shared] if shared else []
    if direction == "head":
        parts.append(
            "Continuation pass only: this is not a new shot and must not "
            "render anything that follows the pinned edge. The supplied last "
            "frame is this take's exact first visible frame. Render only the "
            "%.2fs immediately before that pinned edge: move continuously "
            "toward its exact pose, position, gaze, framing, lens, lighting "
            "and grade. Match that edge's color, exposure, contrast and grade "
            "exactly; do not relight or regrade the scene. Do not restart, "
            "repeat an earlier beat, jump past the pinned edge into the take, "
            "cut, or change the cast, wardrobe, set, camera or light." % seconds
        )
        soundscape = (
            "overall_soundscape:\nKeep the ambience, room tone and music that "
            "lead into the pinned edge; carry any voice already speaking "
            "toward its first visible frame without restarting the dialogue."
        )
        music = (
            "non_diegetic_music:\nKeep the music bed that leads into the "
            "pinned edge; do not restart the cue."
        )
    else:
        parts.append(
            "Continuation pass only: this is not a new shot and must not "
            "restage anything that came before the pinned edge. The supplied "
            "first frame is this take's exact last visible frame. Carry only "
            "that pinned edge forward for the next %.2fs: start from its exact "
            "pose, position, gaze, framing, lens, lighting and grade, and let the "
            "motion already in progress keep developing at the same speed and "
            "direction. Match that edge's color, exposure, contrast and grade "
            "exactly; do not relight or regrade the scene. Do not restart, "
            "repeat an earlier beat, replay anything before the pinned edge, "
            "cut, or change the cast, wardrobe, set, camera or light." % seconds
        )
        soundscape = (
            "overall_soundscape:\nContinue the ambience, room tone and music "
            "already in progress at the pinned edge; carry any voice that is "
            "already speaking into the continuation without restarting the "
            "dialogue."
        )
        music = (
            "non_diegetic_music:\nContinue the music bed already playing; do "
            "not restart the cue."
        )
    if had_soundscape:
        parts.append(soundscape)
    if had_music:
        parts.append(music)
    return "\n\n".join(parts)


def _extension_take_frames(frames, wanted, direction, keep_pin=False):
    """The frames of one pass, with or without its pinned edge frame.

    A tail pass opens on the clip's own last frame and a head pass closes on
    its first, so that frame duplicates one the clip already has. Dropping it
    keeps the join from freezing for one frame. ``keep_pin`` keeps it instead:
    the splice then drops the original edge frame and uses the generated pin as
    the seam, so the generated motion runs continuously from its own first
    frame rather than jumping from the original to its second. Padding repeats
    the nearest generated frame only when H3 returned fewer than the edge
    gained.
    """
    import torch

    wanted = max(0, int(wanted))
    target = wanted + 1 if keep_pin else wanted
    count = int(frames.shape[0]) if hasattr(frames, "shape") else 0
    if target < 1 or count < 2:
        return frames[:0]
    if direction == "tail":
        take = (frames[:target] if keep_pin
                else frames[:wanted + 1][1:])
    else:
        take = (frames[max(0, count - target):count] if keep_pin
                else frames[max(0, count - wanted - 1):count - 1])
    have = int(take.shape[0])
    if have < target:
        if direction == "head":
            pad = take[:1] if have else frames[:1]
        else:
            pad = take[-1:] if have else frames[-1:]
        while int(take.shape[0]) < target:
            take = (torch.cat([pad, take], dim=0) if direction == "head"
                    else torch.cat([take, pad], dim=0))
    return take


def _match_extension_color(frames, target, strength=1.0):
    """Move generated frames onto the color profile of the clip's edge.

    A per-channel mean and standard-deviation transfer locks the extension's
    exposure, contrast and color cast to the frames it joins. Only the new
    frames are changed. A single target frame supplies a mean but no reliable
    contrast, so its contrast is not imposed; otherwise the generated take's
    own variation is stretched onto the edge's profile.
    """
    import numpy as np

    source_is_torch = hasattr(frames, "detach")
    source = (frames.detach().float().cpu().numpy() if source_is_torch
              else np.asarray(frames, dtype=np.float32))
    reference = (target.detach().float().cpu().numpy()
                 if hasattr(target, "detach")
                 else np.asarray(target, dtype=np.float32))
    if (source.ndim != 4 or reference.ndim != 4
            or source.shape[0] < 1 or reference.shape[0] < 1):
        return frames
    source_mean = source.mean(axis=(0, 1, 2), keepdims=True)
    source_std = np.maximum(source.std(axis=(0, 1, 2), keepdims=True), 1e-4)
    target_mean = reference.mean(axis=(0, 1, 2), keepdims=True)
    target_std = reference.std(axis=(0, 1, 2), keepdims=True)
    if reference.shape[0] < 2 or float(target_std.max()) < 1e-3:
        target_std = source_std
    if float(source_std.max()) < 1e-3:
        # A static take has no contrast to stretch; shift its mean only.
        matched = source - source_mean + target_mean
    else:
        matched = (source - source_mean) / source_std * target_std + target_mean
    strength = max(0.0, min(1.0, float(strength)))
    if strength < 1.0:
        matched = source + (matched - source) * strength
    matched = np.clip(matched, 0.0, 1.0).astype(np.float32)
    if source_is_torch:
        import torch
        return torch.from_numpy(matched).to(
            device=frames.device, dtype=frames.dtype,
        )
    return matched


def _fit_extension_frames(frames, wanted):
    """Trim or hold the last frame so a clip's visible media fills its slot."""
    import torch

    wanted = max(0, int(wanted))
    if wanted < 1:
        return frames[:0]
    count = int(frames.shape[0])
    if count == wanted:
        return frames
    if count > wanted:
        return frames[:wanted]
    if count < 1:
        raise RuntimeError("the clip has no visible frames to continue")
    take = frames
    while int(take.shape[0]) < wanted:
        take = torch.cat([take, take[-1:]], dim=0)
    return take


def _old_visible_frames(shot, width, height, fps, plan):
    """A clip's rendered media without the frames its trims hide."""
    frames = _load_video_frames(
        {"file": shot.get("segment")}, width, height, sample=False,
    )
    count = int(frames.shape[0])
    fps = max(1, int(fps))
    head = min(count, max(0, int(round(plan["trim_in"] * fps))))
    tail = min(count - head, max(0, int(round(plan["trim_out"] * fps))))
    return frames[head:count - tail if tail else count]


#: How much of the original edge frame is mixed into the generated pin at
#: the join. The pin is generated from that frame, so this only takes the last
#: of the color/pose reconstruction edge off the cut without ghosting.
_EXTENSION_SEAM_BLEND = 0.30


def _splice_extension_frames(shot, plan, head, tail, head_frames, tail_frames, fps):
    """The clip's visible media with the generated head and tail around it.

    Each new take is color-matched to the clip's edge it joins. When there is
    room, the generated pinned frame is kept as the seam and the original edge
    frame it reconstructs is dropped, so the generated motion runs
    continuously from its own first frame. A short blend of the original edge
    into that pin removes the last of the reconstruction jump. A very short
    clip falls back to keeping every original frame and dropping the pins.
    """
    import torch

    sample = head_frames if head_frames is not None else tail_frames
    if sample is None:
        raise RuntimeError("no extension frames were generated")
    height, width = int(sample.shape[1]), int(sample.shape[2])
    old = _old_visible_frames(shot, width, height, fps, plan)
    target = max(1, int(round(float(shot.get("duration") or 0.0) * fps)))
    drop_count = int(
        head > 0.0005 and head_frames is not None
    ) + int(tail > 0.0005 and tail_frames is not None)
    keep_pin = int(old.shape[0]) > drop_count
    head_take = (_extension_take_frames(
        head_frames, round(head * fps), "head", keep_pin=keep_pin,
    ) if head > 0.0005 and head_frames is not None else None)
    tail_take = (_extension_take_frames(
        tail_frames, round(tail * fps), "tail", keep_pin=keep_pin,
    ) if tail > 0.0005 and tail_frames is not None else None)
    head_count = int(head_take.shape[0]) if head_take is not None else 0
    tail_count = int(tail_take.shape[0]) if tail_take is not None else 0
    if head > 0.0005 and head_count < 1:
        raise RuntimeError("the head extension pass returned no new frames")
    if tail > 0.0005 and tail_count < 1:
        raise RuntimeError("the tail extension pass returned no new frames")
    # Read the old edge before it is replaced: these frames are the color
    # target and the original side of the seam blend.
    head_target = old[:min(12, int(old.shape[0]))]
    tail_target = old[-min(12, int(old.shape[0])):]
    head_edge = old[:1]
    tail_edge = old[-1:]
    if keep_pin:
        if head_take is not None:
            old = old[1:]
        if tail_take is not None:
            old = old[:-1]
    old = _fit_extension_frames(old, max(1, target - head_count - tail_count))
    if head_take is not None:
        head_take = _match_extension_color(head_take, head_target)
    if tail_take is not None:
        tail_take = _match_extension_color(tail_take, tail_target)
    if keep_pin and head_take is not None:
        head_take[-1] = (head_take[-1] * (1.0 - _EXTENSION_SEAM_BLEND)
                         + head_edge[0] * _EXTENSION_SEAM_BLEND)
    if keep_pin and tail_take is not None:
        tail_take[0] = (tail_take[0] * (1.0 - _EXTENSION_SEAM_BLEND)
                        + tail_edge[0] * _EXTENSION_SEAM_BLEND)
    parts = [part for part in (head_take, old, tail_take) if part is not None]
    return torch.cat(parts, dim=0)


def _audio_arrays(audio):
    """An AUDIO dict as a CxS float array and its rate, or (None, 0)."""
    import numpy as np

    waveform = audio.get("waveform") if isinstance(audio, dict) else None
    if waveform is None:
        return None, 0
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().float().cpu().numpy()
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 3:
        waveform = waveform[0]
    if waveform.ndim == 1:
        waveform = waveform[None, :]
    try:
        rate = int(audio.get("sample_rate") or 0)
    except (TypeError, ValueError):
        rate = 0
    if waveform.ndim != 2 or rate <= 0:
        return None, 0
    return waveform, rate


def _resample_audio_array(waveform, rate, target_rate):
    """Resample one CxS array onto another sample rate."""
    import numpy as np

    if rate == target_rate or waveform.shape[1] < 1:
        return waveform
    length = max(1, int(round(waveform.shape[1] * target_rate / float(rate))))
    positions = np.linspace(0, waveform.shape[1] - 1, length)
    return np.stack([
        np.interp(positions, np.arange(waveform.shape[1]), channel)
        for channel in waveform
    ], axis=0).astype(np.float32)


def _extension_audio(old_audio, head_audio, tail_audio, plan,
                     head, tail, duration):
    """The clip's visible sound with the extension passes around it.

    Pieces are placed at their timeline offsets in one silent master, so a
    missing old take or a silent continuation leaves that span as silence
    instead of shifting the rest of the clip's sound.
    """
    import numpy as np

    old_wave, old_rate = _audio_arrays(old_audio)
    visible = max(0.0, plan["media"] - plan["trim_in"] - plan["trim_out"])
    pieces = []
    if old_wave is not None and old_rate > 0:
        start = max(0, int(round(plan["trim_in"] * old_rate)))
        count = max(0, int(round(visible * old_rate)))
        wave = old_wave[:, start:start + count]
        if wave.shape[1] < count:
            wave = np.pad(wave, ((0, 0), (0, count - wave.shape[1])))
        if count > 0:
            pieces.append((wave, old_rate, count / float(old_rate), head, False))
    # A head pass closes on the clip's first visible frame, so its new frames
    # are the end of the generated take and its sound must come from the end
    # too. A tail pass opens on the clip's last visible frame, so its sound is
    # the start of the generated take.
    for audio, seconds, at, take_last in ((head_audio, head, 0.0, True),
                                          (tail_audio, tail, head + visible, False)):
        wave, rate = _audio_arrays(audio)
        if wave is None or rate <= 0 or seconds <= 0.0005:
            continue
        pieces.append((wave, rate, seconds, at, take_last))
    if not pieces:
        return None
    rate = max(piece[1] for piece in pieces)
    total = max(1, int(round(float(duration) * rate)))
    channels = max(1, max(piece[0].shape[0] for piece in pieces))
    master = np.zeros((channels, total), dtype=np.float32)
    for wave, source_rate, seconds, at, take_last in pieces:
        wave = _resample_audio_array(wave, source_rate, rate)
        count = max(0, int(round(seconds * rate)))
        if count < 1:
            continue
        if wave.shape[1] > count:
            wave = wave[:, -count:] if take_last else wave[:, :count]
        elif wave.shape[1] < count:
            pad = count - wave.shape[1]
            wave = np.pad(
                wave,
                ((0, 0), (pad, 0) if take_last else (0, pad)),
            )
        if wave.shape[0] < channels:
            wave = np.concatenate(
                [wave, np.repeat(wave[-1:], channels - wave.shape[0], axis=0)],
                axis=0,
            )
        start = max(0, int(round(at * rate)))
        end = min(total, start + count)
        if end > start:
            master[:, start:end] += wave[:channels, :end - start]
    return {"waveform": np.clip(master, -1.0, 1.0), "sample_rate": rate}



def _load_segment_tail_audio(asset, seconds, end_seconds=None):
    """The last ``seconds`` of a clip's visible audio, as a ComfyUI AUDIO.

    A trimmed clip ends before its file does, so the fallback tail is read up
    to the visible end: the last seconds of the file would include frames the
    cut hides.
    """
    path = _asset_path({"file": (asset or {}).get("file")})
    if not path or not os.path.isfile(path):
        return None
    audio = _load_audio_file(path)
    waveform = (audio or {}).get("waveform")
    sample_rate = int((audio or {}).get("sample_rate") or 0)
    if waveform is None or sample_rate <= 0:
        return None
    count = int(round(max(0.0, float(seconds)) * sample_rate))
    if count <= 0:
        return None
    duration = waveform.shape[-1] / float(sample_rate)
    end = duration
    if end_seconds is not None:
        end = min(duration, max(0.0, float(end_seconds)))
    end_sample = int(round(end * sample_rate))
    start = max(0, end_sample - count)
    waveform = waveform[..., start:end_sample]
    return {"waveform": waveform, "sample_rate": sample_rate}








def _render_single_shot(*, node_id, project, values, assets, shot_id, model,
                        upscale_model=None, clip, vae, audio_vae, settings,
                        force_full=False, controlnet_patch=None):
    """Render one shot on its own, either extending it or replacing it.

    ``force_full`` is the Timeline's Regenerate button: it rebuilds the whole
    clip from its current seed and prompt. A plain single-shot action applies
    the clip's pending edge extension when its media is still current, and
    otherwise replaces the whole slot.
    """
    shot_id = str(shot_id or "").strip()
    shots = project.get("shots") or []
    target = next((shot for shot in shots if shot.get("id") == shot_id), None)
    if target is None:
        raise RuntimeError("there is no shot named %s" % (shot_id or "(empty)"))
    plan = _shot_edge_plan(target)
    head, tail = _shot_pending_edges(target)
    can_extend = (
        not force_full
        and (head > 0.0005 or tail > 0.0005)
        and target.get("status") in ("rendered", "error")
        and plan["media"] > 0
        and _asset_exists({"file": target.get("segment")})
    )
    if force_full:
        target.pop("base_duration", None)
        target.pop("source_duration", None)
    if not can_extend:
        # Nothing to continue: this is a whole-slot render, so its old clip is
        # about to be replaced rather than appended to.
        target["status"] = "placeholder"
        target["hash"] = None
    target["error"] = None
    _render_shots(
        node_id=node_id, project=project, values=values, assets=assets,
        model=model, upscale_model=upscale_model, clip=clip, vae=vae,
        audio_vae=audio_vae, settings=settings, only_shot=shot_id,
        controlnet_patch=controlnet_patch,
    )


def _apply_shot_extension(
        *, node_id, project, shot, shots, position, shot_prompt, settings, fps,
        model, upscale_model, clip, vae, audio_vae, refs, ref_videos, ref_audios,
        head, tail, seed, full_digest, project_path, base_w, base_h,
        context_frames, controlnet_patch=None, reference_face=None, face_mask=None,
        face_detailer=False):
    """Generate the seconds a clip's edge gained and splice them onto its media.

    The clip's own visible edge is pinned as the first frame of a tail pass (or
    the last frame of a head pass), so H3 continues that take's motion instead
    of replaying the shot from its opening. The tail pass also carries the
    clip's last frames as a reference, and a head pass bridges from the end of
    the clip before this one into this clip's first frame. Each pass renders
    only the seconds the edge gained; the pinned duplicate frame is dropped and
    the new frames are spliced around the clip's visible media.
    """
    import shutil
    import torch

    plan = _shot_edge_plan(shot)
    visible_end = max(0.0, plan["media"] - plan["trim_out"])
    new_frames = {}
    new_audio = {}
    last_prompt = _extension_instruction(
        shot_prompt, "tail" if tail > 0.0005 else "head",
        tail if tail > 0.0005 else head,
    )
    for direction, seconds in (("head", head), ("tail", tail)):
        if seconds <= 0.0005:
            continue
        if direction == "head":
            previous = _cross_shot_source(shots, position)
            if previous is None:
                raise RuntimeError(
                    "[FilmAuteurStudio] shot %s cannot extend its head: there is "
                    "no rendered clip before it to continue from"
                    % shot.get("id")
                )
            _previous_head, previous_tail = _shot_pending_edges(previous)
            if previous_tail > 0.0005:
                raise RuntimeError(
                    "[FilmAuteurStudio] shot %s cannot extend its head: the clip "
                    "before it still has a pending tail extension; extend that "
                    "clip first" % shot.get("id")
                )
            previous_end = _cross_shot_end(previous)
            if previous_end is None:
                raise RuntimeError(
                    "[FilmAuteurStudio] shot %s cannot extend its head: the clip "
                    "before it has no visible tail" % shot.get("id")
                )
            first = _load_video_frames(
                {"file": previous.get("segment")}, base_w, base_h,
                last=1, end_seconds=previous_end, sample=False,
            )
            current = _load_video_frames(
                {"file": shot.get("segment")}, base_w, base_h,
                first=1, start_seconds=plan["trim_in"], sample=False,
            )
            keyframe = torch.cat([first[-1:], current[:1]], dim=0)
            reference = None
            reference_audio = None
        else:
            keyframe = _load_video_frames(
                {"file": shot.get("segment")}, base_w, base_h,
                last=1, end_seconds=visible_end, sample=False,
            )[-1:]
            reference = None
            if int(context_frames) >= 5:
                try:
                    reference = _load_video_frames(
                        {"file": shot.get("segment")}, base_w, base_h,
                        last=int(context_frames), end_seconds=visible_end,
                        sample=False,
                    )
                    if int(reference.shape[0]) < 5:
                        reference = None
                except Exception as error:
                    print(
                        "[FilmAuteurStudio] shot %s extension has no motion "
                        "reference: %s" % (shot.get("id"), error)
                    )
            reference_audio = None
            if (audio_vae is not None
                    and bool(settings.get("voice_continuity", True))):
                try:
                    tail_audio = _load_segment_tail_audio(
                        {"file": shot.get("audio_file") or shot.get("segment")},
                        int(context_frames) / float(_h3_render_fps()),
                        end_seconds=visible_end,
                    )
                    reference_audio = _encode_tail_audio(audio_vae, tail_audio)
                except Exception as error:
                    print(
                        "[FilmAuteurStudio] shot %s extension has no voice "
                        "continuation: %s" % (shot.get("id"), error)
                    )
        mode = "all" if any(
            item is not None for item in (refs, ref_videos, ref_audios)
        ) else "keyframes"
        if bool(settings.get("audio_drive")):
            print(
                "[FilmAuteurStudio] shot %s %s extension renders its own sound; "
                "audio_drive is not applied to the continuation"
                % (shot.get("id"), direction)
            )
        print(
            "[FilmAuteurStudio] shot %s: %s extension of %.2fs continues the "
            "take's own edge" % (shot.get("id"), direction, seconds)
        )
        _guard_shot_memory({**shot, "duration": seconds}, settings)
        last_prompt = _extension_instruction(shot_prompt, direction, seconds)
        # This pass conditions on its own shorter length, so its control video
        # is built on that same H3 frame count instead of the whole shot's.
        pass_model = model
        if controlnet_patch is not None:
            control_video = _shot_control_frames(
                shot, settings, base_w, base_h,
                seconds=seconds + _EXTENSION_OVERLAP_SECONDS,
            )
            if control_video is not None:
                pass_model = _apply_shot_controlnet(
                    model, controlnet_patch, vae, control_video, settings,
                )
                print(
                    "[FilmAuteurStudio] shot %s %s extension: %d-frame "
                    "blocking control video"
                    % (shot.get("id"), direction, int(control_video.shape[0]))
                )
        shot_result = _run_shot_pass(
            model=pass_model, clip=clip, vae=vae, audio_vae=audio_vae,
            prompt=last_prompt,
            mode=mode, refs=refs, ref_videos=ref_videos,
            ref_audios=ref_audios, keyframe=keyframe,
            seed=_extension_seed(seed, direction),
            steps=int(settings.get("steps", 20) or 20),
            sampler_name=str(settings.get("sampler_name") or "euler"),
            scheduler=str(settings.get("scheduler") or "simple"),
            denoise=float(settings.get("denoise", 1.0) or 1.0),
            aspect_ratio=str(settings.get("aspect_ratio") or "21:9 (Ultrawide)"),
            megapixels=float(settings.get("megapixels", 0.55) or 0.55),
            length_seconds=seconds + _EXTENSION_OVERLAP_SECONDS,
            window_frames=int(settings.get("window_frames", 124) or 124),
            overlap_frames=int(settings.get("overlap_frames", 39) or 39),
            window_frames_mode=str(
                settings.get("window_frames_mode") or "automatic"
            ),
            sliding_windows=bool(settings.get("sliding_windows", True)),
            ref_image_size=str(settings.get("ref_image_size") or "mixed"),
            ref_alpha=_safe_reference_alpha(settings.get("ref_alpha")),
            transition_mode="auto", transition_prompt="",
            enforce_cuts=False,
            cross_shot_context_frames=int(context_frames),
            voice_continuity=bool(settings.get("voice_continuity", True)),
            cross_shot_video_reference=reference,
            cross_shot_video_audio=reference_audio,
            audio_drive=False,
            drive_audio=None,
            story_beats="",
        )
        if len(shot_result) == 4:
            frames, positive, latent, sampled = shot_result
        else:
            frames, positive, latent = shot_result
            sampled = None
        if sampled is not None and audio_vae is not None:
            try:
                new_audio[direction] = _decode_audio_latent(
                    audio_vae, sampled,
                    label="shot %s %s extension" % (shot.get("id"), direction),
                )
            except Exception as error:
                print(
                    "[FilmAuteurStudio] shot %s %s extension audio decode "
                    "failed: %s" % (shot.get("id"), direction, error)
                )
        frames = _upscale_images(
            frames, positive, model, vae, settings, latent=latent,
            upscale_model=upscale_model,
            scale_megapixels=float(
                settings.get("scale_to_megapixels", 1.4) or 1.4
            ),
            dlss_mode=str(
                settings.get("upscaling_mode") or DLSS_UPSCALING_LABELS[0]
            ),
            enable_dlss5=bool(settings.get("enable_dlss5", True)),
            enable_face_detailer=face_detailer,
            enable_colorfx=bool(settings.get("enable_colorfx", False)),
            reference_face=reference_face,
            face_mask=face_mask,
            label="shot %s %s extension" % (shot.get("id"), direction),
            apply_upscale_mode=True,
        )
        frames = _retime_h3_frames(frames, _h3_render_fps(), fps)
        new_frames[direction] = frames
        keyframe = reference = None
    combined = _splice_extension_frames(
        shot, plan, head, tail, new_frames.get("head"), new_frames.get("tail"), fps,
    )
    old_audio = None
    for name in (shot.get("audio_file"), shot.get("segment")):
        path = _asset_path({"file": name}) if name else ""
        if not path or not os.path.isfile(path):
            continue
        try:
            old_audio = _load_audio_file(path)
            break
        except Exception as error:
            print(
                "[FilmAuteurStudio] shot %s extension cannot read its old "
                "sound from %s: %s" % (shot.get("id"), name, error)
            )
    combined_audio = _extension_audio(
        old_audio, new_audio.get("head"), new_audio.get("tail"),
        plan, head, tail, float(shot.get("duration") or 0.0),
    )
    index = int(shot.get("index") or 1)
    crf = int(settings.get("segment_crf", 16) or 16)
    segment_path = _asset_path({"file": shot.get("segment")}) or ""
    audio_path = _asset_path({"file": shot.get("audio_file")}) or ""
    backups = []
    for path in (segment_path, audio_path):
        if path and os.path.isfile(path):
            backup = path + ".extend-backup"
            shutil.copy2(path, backup)
            backups.append((path, backup))
    try:
        asset = _save_video_asset(
            node_id, combined, "segments", index, shot.get("id") or "shot",
            fps=fps, crf=crf, project_path=project_path, audio=combined_audio,
        )
        audio_asset = None
        if combined_audio is not None:
            audio_asset = _save_audio_asset(
                node_id, combined_audio, "segments", index,
                "%s_audio" % (shot.get("id") or "shot"),
                project_path=project_path,
            )
    except Exception:
        for path, backup in backups:
            try:
                os.replace(backup, path)
            except OSError:
                pass
        raise
    for _path, backup in backups:
        try:
            os.remove(backup)
        except OSError:
            pass
    # The spliced media is cut to the slot's frame count, so its metadata
    # length stays the slot's duration. That keeps a second extension's base
    # digest equal to the hash this pass stores for the clip.
    saved_seconds = round(float(shot.get("duration") or 0.0), 3)
    shot.update({
        "status": "rendered",
        "segment": asset["file"],
        "segment_url": asset["video_url"],
        "thumb": asset["url"],
        "thumb_image": asset.get("thumb") or "",
        "frame": asset["url"],
        "hash": full_digest,
        "error": None,
        "conditioning_prompt": last_prompt,
        "source_duration": saved_seconds,
        "base_duration": saved_seconds,
        "trim_in": 0.0,
        "trim_out": 0.0,
    })
    shot.pop("extend_head", None)
    shot.pop("extend_tail", None)
    # The saved base latent covers the media this pass replaced, so it cannot
    # stand for the longer clip; Finishing reprocesses the new frames instead.
    shot.pop("latent_file", None)
    shot.pop("conditioning_file", None)
    shot["upscaled"], shot["dlss5"] = _shot_polish_applied(settings)
    if audio_asset is not None:
        shot.update({
            "audio_file": audio_asset["file"],
            "audio_url": audio_asset["url"],
            "audio_samples": audio_asset["samples"],
            "audio_sample_rate": audio_asset["sample_rate"],
        })
        shot.pop("audio_attempt", None)
    elif combined_audio is None:
        for field in ("audio_file", "audio_url", "audio_samples",
                      "audio_sample_rate"):
            shot.pop(field, None)
    print(
        "[FilmAuteurStudio] shot %s extension finished -> %s (%d frames)"
        % (shot.get("id"), asset["file"], int(combined.shape[0]))
    )
    return {
        "shot_id": shot.get("id"), "file": asset["file"],
        "url": asset["video_url"],
        "duration": float(shot.get("duration") or 0.0),
    }


def _shot_audio_window(audio, plan, duration):
    """A clip's saved sound cut to the same window its picture shows.

    A split clip shares the full source's WAV; a trimmed clip plays only the
    part its trim marks leave. The window is cut here before the finishing
    pass saves its own copy, so baking the picture's window into the clip
    bakes the matching sound with it.
    """
    import numpy as np

    waveform = audio.get("waveform") if isinstance(audio, dict) else None
    if waveform is None:
        return audio
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().float().cpu().numpy()
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 3:
        waveform = waveform[0]
    if waveform.ndim == 1:
        waveform = waveform[None, :]
    if waveform.ndim != 2:
        return audio
    rate = int(audio.get("sample_rate") or 44100)
    start = min(
        int(waveform.shape[1]),
        max(0, int(round(_finite_seconds(plan.get("trim_in")) * rate))),
    )
    keep = max(1, int(round(
        max(0.0, _finite_seconds(plan.get("media"))
             - _finite_seconds(plan.get("trim_in"))
             - _finite_seconds(plan.get("trim_out")))
        * rate
    )))
    if start or keep < waveform.shape[1]:
        waveform = waveform[:, start:start + keep]
    target = max(1, int(round(float(duration or 0.0) * rate)))
    if target != waveform.shape[1] and waveform.shape[1] > 0:
        positions = np.linspace(0, waveform.shape[1] - 1, target)
        waveform = np.stack([
            np.interp(positions, np.arange(waveform.shape[1]), channel)
            for channel in waveform
        ], axis=0)
    sliced = dict(audio)
    sliced["waveform"] = waveform
    sliced["sample_rate"] = rate
    return sliced


def _bake_shot_audio(node_id, project, target, shot_id, audio, plan,
                     latent_info, visible, created_files=None):
    """Cut and save a clip's sound to the picture window it bakes."""
    window_seconds = visible
    if isinstance(latent_info, dict) and latent_info.get("first") is not None:
        window_seconds = max(
            0.0, float(latent_info["last"] - latent_info["first"]),
        ) / _h3_render_fps()
    window_audio = _shot_audio_window(audio, plan, window_seconds)
    window_audio_asset = _save_audio_asset(
        node_id, window_audio, "segments",
        int(target.get("index") or 1),
        "%s_window_audio" % shot_id,
        project_path=project.get("project_path") or "",
        created_files=created_files,
    )
    return window_audio, window_audio_asset


def _bake_shot_window(node_id, project, target, shot_id, audio, plan,
                      latent_info, visible, created_files=None):
    """The bake's sound and audio asset, or None to fall back.

    This is the one owner of the decision that a trimmed clip cannot bake:
    no usable latent, or sound that cannot be cut and saved. The caller then
    reprocesses the whole source.
    """
    if latent_info is None:
        return None
    if audio is None:
        # A silent clip has no sound window to cut.
        return None, None
    try:
        window_audio, window_audio_asset = _bake_shot_audio(
            node_id, project, target, shot_id, audio, plan,
            latent_info, visible, created_files=created_files,
        )
    except Exception as error:
        # A failed WAV write can leave a partial file, or overwrite the old
        # window's sound. Restore it before the pass falls back to pixels.
        if created_files is not None:
            created_files.rollback()
        print(
            "[FilmAuteurStudio] shot %s cannot bake its trim "
            "window; its frames are reprocessed from the "
            "whole source: %s" % (shot_id, error)
        )
        return None
    return window_audio, window_audio_asset


def _retime_h3_frames(frames, source_fps, target_fps):
    """Resample H3-time frames onto the project's output frame rate."""
    source = max(1, int(round(float(source_fps or 0))))
    target = max(1, int(round(float(target_fps or 0))))
    count = int(frames.shape[0])
    if source == target or count < 1:
        return frames
    wanted = max(1, int(round(count * target / float(source))))
    if wanted == count:
        return frames
    if wanted == 1:
        indexes = [0]
    else:
        indexes = [
            min(count - 1, int(round(position * (count - 1) / (wanted - 1.0))))
            for position in range(wanted)
        ]
    return frames[indexes]


def _crop_baked_shot_frames(frames, latent_info, shot_id):
    """Drop the frames a latent decode holds outside the baked window."""
    first = latent_info.get("first")
    last = latent_info.get("last")
    base = latent_info.get("base")
    if first is None or last is None or base is None:
        return frames
    low = max(0, int(first) - int(base))
    high = min(int(frames.shape[0]), int(last) - int(base))
    if high <= low:
        raise RuntimeError(
            "the upscaled window for shot %s held no visible frames"
            % shot_id
        )
    return frames[low:high]


def _load_shot_sound(target, shot_id):
    """The sound a finishing pass must carry, and where it came from.

    The project WAV is preferred; a clip without one, or with a WAV that no
    longer reads, falls back to the sound embedded in its segment. Recorded
    sound that neither copy can provide is an error: a pass must never save
    the clip silent over a soundtrack it was meant to keep. The returned
    source ("wav", "segment" or None) tells the caller whether the project
    needs a fresh WAV when the pass finishes.
    """
    expected = bool((target or {}).get("audio_file"))
    paths = []
    seen = set()
    for key in ("audio_file", "segment"):
        path = _asset_path({"file": (target or {}).get(key)})
        if path and os.path.isfile(path) and path not in seen:
            seen.add(path)
            paths.append((key, path))
    for key, path in paths:
        try:
            audio = _load_audio_file(path)
        except Exception as error:
            print(
                "[FilmAuteurStudio] shot %s could not read its sound "
                "from %s: %s" % (shot_id, path, error)
            )
            continue
        if audio is not None:
            return audio, key
    if expected:
        raise RuntimeError(
            "shot %s has saved sound that cannot be read; "
            "the finishing pass kept the clip unchanged" % shot_id
        )
    return None, None


def _shot_finish_conditioning(clip, target, conditioning=None, device=None):
    """Conditioning for a finishing pass, from the base render when it is saved.

    The base render's conditioning already carries its reference images,
    keyframes and identity payload, so the Finishing pass uses that exact
    object when it was saved with the shot's base latent. Its tensors were
    stored on the CPU by design; ``device`` puts the in-memory copy on the
    sampler's model or VAE device before use. Older shots have no saved
    payload: the exact text the base render recorded is enough for the
    upscale's tile diffusion. A missing or empty prompt returns None, because
    an empty conditioning cannot drive the denoise the Upscale tab asks for.
    """
    if isinstance(conditioning, (list, tuple)) and conditioning:
        result = conditioning
    else:
        stored = (
            (target or {}).get("conditioning_payload")
            or (target or {}).get("conditioning")
        )
        if isinstance(stored, (list, tuple)) and stored:
            result = stored
        elif clip is None:
            return None
        else:
            prompt = str(
                (target or {}).get("conditioning_prompt")
                or (target or {}).get("preview_prompt")
                or (target or {}).get("prompt")
                or ""
            )
            if not prompt.strip():
                return None
            try:
                result = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
            except Exception as error:
                print(
                    "[FilmAuteurStudio] shot %s could not build its finishing "
                    "conditioning: %s" % ((target or {}).get("id"), error)
                )
                return None
    if not result:
        return None
    return _conditioning_to_device(result, device)


def _postprocess_shot(*, node_id, project, shot_id, settings, kind,
                      model=None, vae=None, clip=None,
                      reference_face=None, face_mask=None):
    """Run one finishing pass over a clip that is already rendered.

    Upscale ignores the Upscale Mode widget: with a latent upscale model and a
    saved base H3 latent it always runs the latent pass, and otherwise it falls
    back to the pixel pass. Every other Upscale-tab value is used exactly as
    configured, including its denoise, target size, tiling and seed. A trimmed
    or cut shot uses only the part of the latent its trim window shows, and the
    pass saves that window as the clip's whole segment: the trim marks are
    baked in, its sound is cut to the same window, and the full-source latent
    reference is dropped because it covers material the clip no longer shows.
    DLSS5 runs the DLSS5 tab as configured, bypassing its enable switch, and
    neither pass touches the clip's duration or timeline place. The shot carries
    the pass's flag so the Timeline can stop offering that button.
    """
    settings = settings if isinstance(settings, dict) else {}
    shot_id = str(shot_id or "").strip()
    target = next(
        (shot for shot in (project.get("shots") or [])
         if isinstance(shot, dict) and shot.get("id") == shot_id),
        None,
    )
    if target is None:
        raise RuntimeError("there is no shot named %s" % (shot_id or "(empty)"))
    if not target.get("segment") or not _asset_exists({"file": target.get("segment")}):
        raise RuntimeError("shot %s has no rendered clip to finish" % shot_id)
    # Only a confirmed applied pass is a no-op. A legacy clip has no flag at
    # all, and a malformed value is not confirmation, so both still run.
    if kind == "upscale" and target.get("upscaled") is True:
        return
    if kind == "dlss" and target.get("dlss5") is True:
        return
    if kind == "face" and target.get("face_detailed") is True:
        return
    if kind not in ("upscale", "dlss", "face"):
        raise ValueError("unknown finishing pass %r" % (kind,))

    frames = _load_video_frames({"file": target.get("segment")}, sample=False)
    if frames is None or int(frames.shape[0]) < 1:
        raise RuntimeError("shot %s decoded to no frames" % shot_id)

    plan = _shot_edge_plan(target)
    visible = max(0.0, plan["media"] - plan["trim_in"] - plan["trim_out"])
    windowed = bool(
        visible > 0.0
        and (_finite_seconds(plan["trim_in"]) > 0.0
             or _finite_seconds(plan["trim_out"]) > 0.0)
    )
    baked_window = False
    window_audio = None
    window_audio_asset = None
    recovered_audio_asset = None
    fps = int(settings.get("fps") or project.get("fps") or 24)
    configured_scale = float(settings.get("scale_to_megapixels", 1.4) or 1.4)
    configured_denoise = float(settings.get("upscale_denoise", 0.25) or 0.0)
    positive = None
    files = _AssetFileTracker()

    try:
        # Keep the clip's own sound: the WAV is the project's copy, and the
        # MP4 is what the monitor and the export hear.
        audio, audio_source = _load_shot_sound(target, shot_id)
        if kind == "dlss":
            reason = _dlss5_unavailable(settings.get("runtime_dir"))
            if reason:
                raise RuntimeError("DLSS5 is unavailable: %s" % reason)
            frames = _dlss5_enhance_images(
                frames, settings, use_node_settings=True,
            )
            applied = {"dlss5": True}
        elif kind == "face":
            # The Face tab supplies every setting; the pass does not resize
            # the frames, so the clip keeps the size it already has.
            if model is None or vae is None:
                raise RuntimeError(
                    "the face detailer needs the video model and VAE from the "
                    "Models tab"
                )
            saved_conditioning = None
            if target.get("conditioning_file") or target.get("latent_file"):
                saved_conditioning = _load_shot_conditioning(target)
            positive = _shot_finish_conditioning(
                clip, target, saved_conditioning,
                device=_conditioning_device(model, vae),
            )
            if not positive:
                raise RuntimeError(
                    "shot %s cannot run the face detailer without usable H3 "
                    "conditioning from its saved prompt; select an H3 CLIP "
                    "model under Models and build that prompt" % shot_id
                )
            frames = _upscale_images(
                frames, positive, model, vae, settings,
                scale_megapixels=configured_scale,
                dlss_mode=DLSS_UPSCALING_LABELS[0],
                enable_dlss5=False,
                enable_face_detailer=True,
                enable_colorfx=False,
                reference_face=reference_face,
                face_mask=face_mask,
                upscale_mode="off",
                label="shot %s face detailer" % shot_id,
            )
            applied = {"face_detailed": True}
        else:
            latent_model = str(
                settings.get("latent_upscale_model") or "None"
            ).strip()
            latent_wanted = (
                vae is not None and model is not None
                and latent_model.casefold() not in ("", "none")
            )
            latent_info = (
                _load_shot_latent_window(target) if latent_wanted else None
            )
            latent = latent_info["samples"] if latent_info is not None else None
            # The base render's own conditioning carries its reference and
            # keyframe payload; use it as saved, and rebuild text only for
            # an older shot that has nothing stored with its latent.
            saved_conditioning = (
                latent_info.get("conditioning")
                if isinstance(latent_info, dict) else None
            )
            if (saved_conditioning is None
                    and (target.get("conditioning_file")
                         or target.get("latent_file"))):
                # The base payload does not depend on the latent being
                # usable: a pixel fallback keeps the same identity too.
                saved_conditioning = _load_shot_conditioning(target)
            positive = _shot_finish_conditioning(
                clip, target, saved_conditioning,
                device=_conditioning_device(model, vae),
            )
            if configured_denoise > 0.0 and not positive:
                raise RuntimeError(
                    "shot %s cannot upscale at denoise %.2f without usable "
                    "H3 conditioning from its saved prompt; select an H3 CLIP "
                    "model (h3_clip) under Models and build that prompt, or "
                    "set upscale_denoise to 0"
                    % (shot_id, configured_denoise)
                )
            if latent is None and latent_wanted and target.get("latent_file"):
                # The saved latent cannot be used for this clip: it covers
                # another source, its window is empty, or its file is gone.
                # Drop the reference so the Finishing button stops offering
                # a latent this project can never use.
                if saved_conditioning is not None:
                    target["conditioning_file"] = target["latent_file"]
                target.pop("latent_file", None)
                print(
                    "[FilmAuteurStudio] shot %s has no usable base latent; "
                    "its frames are reprocessed%s"
                    % (shot_id, (
                        " with the base conditioning kept"
                        if saved_conditioning is not None else ""
                    ))
                )
            if windowed:
                # The picture window and its sound have to be baked together:
                # a clip that saved the window picture with the full-source
                # sound would play the wrong take. The helper owns every
                # fallback - no usable latent, unreadable sound, or a failed
                # slice - and the pass then reprocesses the whole source.
                bake = _bake_shot_window(
                    node_id, project, target, shot_id, audio, plan,
                    latent_info if latent is not None else None, visible,
                    created_files=files,
                )
                if bake is None:
                    latent = None
                else:
                    window_audio, window_audio_asset = bake
                    baked_window = True
            # Ignore the Upscale Mode widget: a saved latent and latent
            # model make this a latent pass, otherwise it falls back to the
            # pixel pass. Every other Upscale-tab value stays as configured,
            # including denoise, target size and tiling.
            upscale_settings = dict(settings)
            upscale_settings["upscale_mode"] = (
                "Latent" if latent is not None else "Pixel"
            )
            upscale_options = {
                "scale_megapixels": configured_scale,
                "dlss_mode": DLSS_UPSCALING_LABELS[0],
                "denoise": configured_denoise,
                "enable_dlss5": False,
                "enable_face_detailer": False,
                "enable_colorfx": False,
                "label": (
                    "shot %s latent upscale" % shot_id
                    if latent is not None else "shot %s upscale" % shot_id
                ),
                "apply_upscale_mode": True,
            }
            if latent is not None:
                upscale_options["latent"] = latent
            frames = _upscale_images(
                frames, positive, model, vae, upscale_settings,
                **upscale_options
            )
            # The upscale rebuilds the frames without the face pass, so the
            # Timeline offers the face detailer again afterwards.
            applied = {"upscaled": True, "face_detailed": False}
        if baked_window:
            # The latent was cut on H3 step edges, so the decode also holds
            # the frames just outside the trim window. Drop them, then retime
            # the H3 frames onto the project's rate, so the saved clip's
            # duration matches the window its sound and source carry.
            frames = _crop_baked_shot_frames(frames, latent_info, shot_id)
            frames = _retime_h3_frames(frames, _h3_render_fps(), fps)
        asset = _save_video_asset(
            node_id, frames, "segments", int(target.get("index") or 1), shot_id,
            fps=fps,
            crf=int(settings.get("segment_crf", 16) or 16),
            project_path=project.get("project_path") or "",
            audio=window_audio if baked_window else audio,
            created_files=files,
        )
        if not baked_window and audio is not None and audio_source == "segment":
            # The project WAV was missing or unreadable, so the pass took the
            # sound from the segment. Write the project's own copy back out;
            # the export and waveform read it instead of the MP4.
            recovered_audio_asset = _save_audio_asset(
                node_id, audio, "segments", int(target.get("index") or 1),
                "%s_audio" % shot_id,
                project_path=project.get("project_path") or "",
                created_files=files,
            )
    except Exception as error:
        # The bake may already have written its window WAV, and the save may
        # have replaced the old segment and poster. Put the previous files
        # back so a failed pass leaves the clip exactly as it was.
        files.rollback()
        target["error"] = str(error)
        raise
    else:
        files.discard()

    target.update({
        "status": "rendered",
        "segment": asset["file"],
        "segment_url": asset["video_url"],
        "thumb": asset["url"],
        "thumb_image": asset.get("thumb") or "",
        "frame": asset["url"],
        "error": None,
    })
    target.update(applied)
    if recovered_audio_asset is not None:
        target.update({
            "audio_file": recovered_audio_asset["file"],
            "audio_url": recovered_audio_asset["url"],
            "audio_samples": recovered_audio_asset["samples"],
            "audio_sample_rate": recovered_audio_asset["sample_rate"],
        })
    if baked_window:
        # The pass saved only the frames the clip shows, so the clip now
        # shows all of that segment: the trim marks are baked in instead of
        # being applied a second time, and the source is as long as the
        # window that was upscaled.
        target["trim_in"] = 0.0
        target["trim_out"] = 0.0
        saved_seconds = round(
            max(0.0, float(frames.shape[0])) / max(1, int(fps)), 3,
        )
        target["source_duration"] = saved_seconds
        target["base_duration"] = saved_seconds
        # The full-source latent covers material this shorter source no
        # longer has, so the clip stops offering it; the file itself stays
        # for any other clip that still shares it, or for the base render's
        # conditioning payload the finishing pass still needs.
        if saved_conditioning is not None and target.get("latent_file"):
            target["conditioning_file"] = target["latent_file"]
        target.pop("latent_file", None)
        if window_audio_asset is not None:
            target.update({
                "audio_file": window_audio_asset["file"],
                "audio_url": window_audio_asset["url"],
                "audio_samples": window_audio_asset["samples"],
                "audio_sample_rate": window_audio_asset["sample_rate"],
            })
        assets = project.get("assets")
        if isinstance(assets, dict):
            _refresh_audio_waveform(
                assets, project.get("shots") or [], fps=fps,
            )
    assets = project.get("assets")
    if isinstance(assets, dict):
        _discard_unused_latents(
            assets, project.get("shots") or [],
            project_path=project.get("project_path") or "",
            node_id=node_id, project=project,
        )
    print(
        "[FilmAuteurStudio] shot %s %s finished at %dx%d"
        % (shot_id, kind, int(frames.shape[2]), int(frames.shape[1]))
    )
#: Appended to a shot whose cut the plan moves the camera on. The previous
#: clip is still attached, but as a few of its frames rather than its moving
#: tail: they keep the look across the cut without handing H3 a take of the
#: setup this shot is leaving.




#: The UI actions that own a shot's media themselves: a render inside
#: ``_render_shots`` or a finishing pass over an existing clip. The shared
#: planned-prompt pass must not run for them as well.
_SHOT_RENDER_ACTIONS = (
    "inspect", "render", "shot", "render_shot", "regenerate", "upscale",
    "dlss", "face",
)

#: The UI actions that edit the timeline itself. They publish the edited
#: project and return without rendering, and the planned prompt is not rebuilt:
#: a cut only changes where the same shot's frames sit on the timeline.
_TIMELINE_EDIT_ACTIONS = ("split", "find_cuts")

#: The UI actions that generate references or storyboards. Their run records
#: the planned prompts in its own finally block, after the new assets exist, so
#: the shared pass must not build the same text before it starts.
_ASSET_GENERATION_ACTIONS = (
    "references", "generate_references", "storyboards", "generate_storyboards",
    "asset_edit", "asset_revert",
)




_CURRENT_SHOT_BEATS = contextvars.ContextVar(
    "film_auteur_shot_beats", default="",
)
HARD_CUT_NOTE = (
    "\nThis shot begins after a hard cut: it is an independent new shot with its "
    "own framing, not a continuation of the previous shot's action. Any prior "
    "footage supplied as a reference is used only for the same casting, wardrobe, "
    "location and light, never to continue that action."
)


def _slice_drive_audio(audio, start_seconds):
    """The drive track from one shot's timeline start, as a ComfyUI AUDIO.

    FilmAuteurH3 slices the track by the accumulated shot start. A per-shot
    call would start every shot at 0 s and perform the film's first seconds
    again.
    """
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return audio
    try:
        start = max(0.0, float(start_seconds))
        rate = int(audio.get("sample_rate") or 0)
    except (TypeError, ValueError):
        return audio
    if rate <= 0 or start <= 0:
        return audio
    waveform = audio["waveform"]
    offset = int(round(start * rate))
    total = int(waveform.shape[-1])
    if offset >= total:
        raise ValueError(
            "drive_audio is shorter than the screenplay timeline: this shot "
            "starts at %.2fs but the track ends at %.2fs"
            % (start, total / float(rate))
        )
    sliced = dict(audio)
    sliced["waveform"] = waveform[..., offset:]
    return sliced


def _encode_tail_audio(audio_vae, audio):
    """Encode a saved clip's tail AUDIO into an H3 audio latent."""
    if audio_vae is None or not isinstance(audio, dict):
        return None
    waveform = audio.get("waveform")
    if waveform is None:
        return None
    try:
        latent = audio_vae.encode(waveform.movedim(1, -1))
    except Exception as error:
        print("[FilmAuteurStudio] tail audio encode failed: %s" % error)
        return None
    if isinstance(latent, dict):
        latent = latent.get("samples")
    return latent


def _render_shots(*, node_id, project, values, assets, model, upscale_model=None,
                  clip, vae, audio_vae, settings, only_shot=None,
                  preview=False, ignore_stop=False, controlnet_patch=None):
    """Render every dirty shot with the polished references and storyboard keyframes.

    When ``only_shot`` is set, other clips are left untouched (and rendered ones
    are included in the segment list) so the single-shot action never regenerates
    the rest of the film.

    When ``preview`` is set, the exact prompt every shot would be fed is built
    and kept as ``preview_prompt`` on the shot, and no pass runs. The Shot List
    can then show the full conditioning text before the first render.

    A rendered shot with a pending edge extension and unchanged material runs a
    short continuation pass for just the gained seconds and splices it onto the
    clip instead of replacing the whole slot.

    ``ignore_stop`` belongs to the prompt route: it runs outside any ComfyUI
    prompt, so a stop left behind by a cancelled render must not silence the
    planned text. A queued preview run keeps the default and still stops.
    """
    import torch

    settings = settings if isinstance(settings, dict) else {}
    if not ignore_stop and _interrupted():
        print("[FilmAuteurStudio] shot render interrupted before continuity checks")
        return "[]"
    # The mode widget is the conditioning contract for every shot: each mode
    # names exactly the sources a shot may attach, so a section that keeps its
    # whole cast definition block (a single [Shot N]) can no longer flip one
    # shot to a mode the widget never asked for. What stays automatic is which
    # of those sources a shot gets: only the references its own prompt cites,
    # only its own storyboard, and text when it cites nothing at all. Auto is
    # resolved once for the film from the assets the project has generated, so
    # it is text with nothing generated, reference with references, keyframes
    # with storyboards, and all with both.
    requested_mode = str(settings.get("mode") or "all").strip().lower()
    if requested_mode == "auto":
        resolved_mode = _auto_mode(assets, project.get("project_path") or "")
        print("[FilmAuteurStudio] mode=auto: resolved %s from the generated assets"
              % resolved_mode)
    else:
        resolved_mode = requested_mode
    use_references = resolved_mode in ("reference", "all")
    use_keyframes = resolved_mode in ("keyframes", "all")
    if not (use_references or use_keyframes):
        print("[FilmAuteurStudio] mode=text: shots render without references or storyboards")
    if not preview:
        _guard_continuity(
            project, values, assets, settings, uses_references=use_references,
        )
    # The dedicated upscale model is optional; the primary model remains the
    # fallback for every pass that is not the shot's latent upscale.
    upscale_model = model if upscale_model is None else upscale_model
    shots = project.get("shots") or []
    if not shots:
        return "[]"
    # A render reads the scenes the Blocking tab and the queue saved. It never
    # restages a shot: the Blocking tab's Generate Camera Setups button builds every setup,
    # and Queue all with Enable ControlNet on builds only the shots that have
    # none, before this pass starts. Re-plan and every other run render the
    # setups this film already has. A shot with no scene renders without the
    # ControlNet pass.
    # The shot list strips dialogue into the beats, so a rendered shot prompt
    # cannot show that a later repeat was written on purpose. Read the locked
    # screenplay instead and let the speech guard know which lines it repeats.
    write_record = project.get("write") if isinstance(project, dict) else None
    screenplay = (str(write_record.get("script") or "")
                  if isinstance(write_record, dict) else "")
    screenplay_repeats = _screenplay_repeated_lines(screenplay)
    # Time of day is a property of a continuous place, not of each shot: the
    # first shot there sets it and every later cut keeps it. The arrangement
    # each shot inherits is worked out over the whole film for the same reason.
    scene_times = _storyboard_scene_times(shots)
    scene_breaks = _storyboard_scene_breaks(shots, scene_times)
    hour_changes = _storyboard_hour_changes(shots, scene_times)
    continuity_states = _storyboard_continuity_states(shots, scene_breaks)
    fps = int(settings.get("fps") or 24)
    aspect_ratio = str(settings.get("aspect_ratio") or "21:9 (Ultrawide)")
    megapixels = float(settings.get("megapixels", 0.55) or 0.55)
    base_seed = int(settings.get("seed", 0) or 0)
    project_path = project.get("project_path") or ""

    try:
        from .nodes_film import aspect_megapixel_size
        base_w, base_h = aspect_megapixel_size(aspect_ratio, megapixels)
    except Exception:
        base_w, base_h = None, None
    audio_drive = bool(settings.get("audio_drive"))
    if audio_drive:
        audio_signature = "drive:" + _audio_input_signature(values.get("drive_audio"))
        print("[FilmAuteurStudio] audio_drive is on: character voice references are overridden")
    else:
        audio_signature = _character_audio_signature(assets)

    # Cross-shot context: each shot sees the tail of the last clip before it.
    # FilmAuteurH3 takes the previous shot's live sampled AV latent; this loop
    # keeps the one it last rendered so the tail never comes back from the
    # finished, upscaled and graded mp4.
    live_av_latent = None
    live_av_shot = ""
    context_on = bool(settings.get("cross_shot_context", True))
    context_frames = max(
        CROSS_SHOT_MIN_FRAMES,
        int(settings.get("cross_shot_context_frames", 192) or 192),
    )

    ref_hash = _reference_hash(assets)
    location_hash = _hash_text("|".join(
        "%s:%s" % (asset.get("name"), asset.get("hash"))
        for asset in assets.get("location_list", [])
        if isinstance(asset, dict) and _asset_exists(asset)
    ))
    sections = split_sections(values.get("prompt") or "")
    counts = {}
    segments = []
    # A full run carries every delivered line through the film; a single-shot
    # pass seeds the lines its own earlier shots already deliver.
    spoken_heard = (
        _spoken_before_shot(
            values.get("story_beats"), shots, only_shot,
            values.get("prompt") or "",
        )
        if only_shot else []
    )
    for shot_position, shot in enumerate(shots):
        if not ignore_stop and _interrupted():
            print("[FilmAuteurStudio] shot render interrupted; keeping finished clips")
            break
        section_no = int(shot.get("section") or 1)
        local_number = counts.get(section_no, 0) + 1
        counts[section_no] = local_number
        if only_shot and shot.get("id") != only_shot:
            if (shot.get("status") == "rendered"
                    and _asset_exists({"file": shot.get("segment")})):
                segments.append({
                    "shot_id": shot.get("id"), "file": shot.get("segment"),
                    "url": shot.get("segment_url") or shot.get("thumb"),
                    "duration": shot.get("duration"),
                })
            continue
        section_text = (
            sections[section_no - 1]
            if 0 < section_no <= len(sections) else str(values.get("prompt") or "")
        )
        # FilmAuteurH3 plans the shot's own beat block before it filters the
        # prompt, so definitions cited only by these beats survive.
        shot_beats = beats_for_shot(
            values.get("story_beats"), shot.get("index"), len(shots),
        )
        # The heading names the shot's place and the scene's time of day. The
        # time is locked to the first shot in a continuous place, so a heading
        # whose hour flips between cuts cannot relight the same set.
        beats_token = _CURRENT_SHOT_BEATS.set(str(shot_beats or ""))
        try:
            shot_prompt = _shot_prompt(section_text, local_number)
        finally:
            _CURRENT_SHOT_BEATS.reset(beats_token)
        # FilmAuteurH3 feeds the writer's heading exactly as written. A user
        # edit in the Shot List still replaces this shot's own line; the film's
        # definitions stay around it.
        edited_line = _edited_shot_line(shot, local_number)
        if edited_line:
            shot_prompt = _replace_shot_line(shot_prompt, edited_line)
        if use_references:
            # Attach only the sources this shot cites, and feed the prompt the
            # selection rewrote. The plan renumbers every kept <Picture N> and
            # <Video N> to its new slot, so a shot that cites <Picture 4> and
            # <Picture 8> attaches those two pictures as <Picture 1> and
            # <Picture 2>. A source the shot does not cite leaves both the
            # batch and the definitions, so no label points past the batch.
            shot_time = (
                scene_times.get(shot.get("id")) or _shot_time_of_day(shot)
            )
            image_refs, video_refs, selected_prompt = _select_shot_references(
                assets, shot_prompt, shot_time,
            )
            if selected_prompt:
                shot_prompt = selected_prompt
        else:
            image_refs, video_refs = [], []
        # Smart mode narrows the face detailer to shots that name a character.
        face_detailer = _shot_face_detailer(settings, shot_prompt, values, shot)
        try:
            shot_seconds = float(shot.get("duration") or 5.0)
        except (TypeError, ValueError):
            shot_seconds = 5.0
        keyframe, key_hash = None, "none"
        if use_keyframes and preview:
            # A planned prompt only needs to know whether a storyboard exists,
            # not its pixels.
            keyframe = _shot_has_keyframe(assets, shot) or None
        elif use_keyframes:
            try:
                keyframe, key_hash = _load_shot_keyframe(assets, shot)
            except Exception as error:
                print("[FilmAuteurStudio] cannot load storyboard %s: %s" % (shot.get("id"), error))
                keyframe, key_hash = None, "none"
            if keyframe is None:
                print("[FilmAuteurStudio] shot %s: mode=%s but it has no storyboard; "
                      "the shot renders without one"
                      % (shot.get("id"), resolved_mode))
        # H3 renders its audio channel from the prompt's soundscape, and the shot
        # list keeps only ambience there: the words are spoken in the beat sheet,
        # never in the action prose. A shot that talks has to name its words in
        # the soundscape or the pass comes back as room tone, which is the same
        # failure the locked character voices had. A silent shot names the
        # sounds its own action makes, because "ambient sound" alone rendered as
        # a faint bed, and H3 reads a soundscape of N/A as complete silence;
        # a soundscape that already names real sound is kept as it is. Either
        # way the digest is built from this prompt, so a changed
        # soundscape re-renders the clip.
        # The tail this shot carries, and the cut it may sit on, is settled
        # before the prompt is finalized because the framing note below
        # depends on it.
        # FilmAuteurH3 carries the tail for every shot after the first in
        # its section, including across place and hour changes: the tail is a
        # reference, never a continuation, which the hard-cut note says.
        context_source = (
            _cross_shot_source(shots, shot_position)
            if (context_on and local_number > 1) else None
        )
        # The writer's prompt keeps its own overall_soundscape. FilmAuteurH3
        # hands the beat sheet to the sampler separately, so quoting it here
        # spoke every line twice.
        if bool(settings.get("enforce_cuts", True)) and local_number > 1:
            shot_prompt += HARD_CUT_NOTE
        if preview:
            # The exact text this shot would be fed, kept without a pass so More
            # in the Shot List can show it before the first render.
            shot["preview_prompt"] = shot_prompt
            continue
        reference_lines = _shot_reference_lines(
            shot_prompt, image_refs, video_refs,
        )
        if reference_lines:
            print("[FilmAuteurStudio] shot %s references:" % shot.get("id"))
            for reference_line in reference_lines:
                print("[FilmAuteurStudio]   %s" % reference_line)
        print(
            "[FilmAuteurStudio] shot %s H3 soundscape: %s"
            % (shot.get("id"), _shot_soundscape_line(shot_prompt))
        )
        # FilmAuteurH3 samples every shot with its own seed: base plus the
        # shot's global index minus one.
        try:
            shot_index = int(shot.get("index") or 1)
        except (TypeError, ValueError, OverflowError):
            shot_index = 1
        try:
            custom_seed = shot.get("seed")
            shot_seed = (int(custom_seed) if custom_seed is not None
                         else base_seed + shot_index - 1) % (1 << 64)
        except (TypeError, ValueError):
            shot_seed = (base_seed + shot_index - 1) % (1 << 64)
        # The digest describes the material a whole-slot pass would generate:
        # the prompt (with the hard-cut note), the beats and the settings. A
        # pending extension compares the clip's own base digest with the media
        # it still has before deciding whether it can continue that footage.
        digest_prompt = shot_prompt
        full_digest = _shot_render_digest(
            shot, shot_prompt=digest_prompt, shot_beats=shot_beats,
            ref_hash=ref_hash, location_hash=location_hash, key_hash=key_hash,
            audio_signature=audio_signature, settings=settings, fps=fps,
            aspect_ratio=aspect_ratio, megapixels=megapixels, seed=shot_seed,
            project_path=project_path, duration_override=shot_seconds,
            blocking_hash=_shot_blocking_hash(shot),
        )
        digest = full_digest
        edge_plan = _shot_edge_plan(shot)
        extension_head, extension_tail = _shot_pending_edges(shot)
        # An older full-slot render left the edge tallies behind even though
        # its media already covers the slot with no trims hiding any of it.
        # Those seconds are not owed; clear them so the clip is not extended
        # past a length it already fills.
        if (extension_head > 0.0005 or extension_tail > 0.0005) and (
                edge_plan["trim_in"] <= 0.0 and edge_plan["trim_out"] <= 0.0
                and edge_plan["media"] >= shot_seconds - 0.0005):
            shot.pop("extend_head", None)
            shot.pop("extend_tail", None)
            extension_head = extension_tail = 0.0
        extension_ready = (
            (extension_head > 0.0005 or extension_tail > 0.0005)
            and shot.get("status") in ("rendered", "error")
            and edge_plan["media"] > 0
            and bool(shot.get("segment"))
            and _asset_exists({"file": shot.get("segment")})
        )
        if extension_ready:
            # The clip can only be continued from material this same prompt and
            # these same settings produced. The base digest is the one the
            # render stored when the media was made; a changed shot falls back
            # to a whole-slot render instead of appending to old footage.
            base_digest = _shot_render_digest(
                shot, shot_prompt=digest_prompt, shot_beats=shot_beats,
                ref_hash=ref_hash, location_hash=location_hash,
                key_hash=key_hash, audio_signature=audio_signature,
                settings=settings, fps=fps, aspect_ratio=aspect_ratio,
                megapixels=megapixels, seed=shot_seed,
                project_path=project_path,
                duration_override=edge_plan["media"],
                blocking_hash=_shot_blocking_hash(shot),
            )
            if shot.get("hash") != base_digest:
                extension_ready = False
                print(
                    "[FilmAuteurStudio] shot %s changed since its clip was "
                    "rendered; rendering the whole slot instead of extending"
                    % shot.get("id")
                )
        clip_is_current = (
            not extension_ready
            and shot.get("status") == "rendered"
            and shot.get("hash") == digest
            and _asset_exists({"file": shot.get("segment")})
        )
        if clip_is_current:
            # The prompt is rebuilt for every shot on every run. A current
            # clip keeps the material it has and records the exact text it
            # would be fed, so More has the real prompt without a re-render.
            shot["conditioning_prompt"] = digest_prompt
            _refresh_audio_waveform(assets, shots)
            segments.append({
                "shot_id": shot.get("id"), "file": shot.get("segment"),
                "url": shot.get("segment_url") or shot.get("thumb"),
                "duration": shot.get("duration"),
            })
            keyframe = None
            _release_generation_memory()
            continue
        # A clip already exists and it is about to be rendered again from
        # scratch: say so plainly, because the material on disk is replaced.
        if (not extension_ready and shot.get("segment")
                and _asset_exists({"file": shot.get("segment")})):
            print(
                "[FilmAuteurStudio] shot %s: full replace: the whole clip is "
                "rendered again" % shot.get("id")
            )
        # Load pixels from disk only for this shot; nothing generated is kept
        # between shots. The batch is released in the finally block below.
        # A continuation never attaches the palette chart: it is a grade
        # reference, and H3 can paint its swatches into the new seconds.
        if extension_ready:
            image_refs = _extension_reference_assets(image_refs)
        refs = _load_selected_reference_batch(image_refs)
        ref_videos = _load_location_reference_batch(video_refs, base_w, base_h)
        ref_audios = None
        if not (audio_drive or not use_references):
            voice_text = shot_prompt + "\n" + str(shot_beats or "")
            try:
                ref_audios = _load_character_audio_refs(assets, voice_text)
            except TypeError:
                # A test host or an older copy of the loader takes only the
                # asset list; every voice is loaded then.
                print("[FilmAuteurStudio] voice loader takes no shot text; "
                      "every character voice is attached")
                ref_audios = _load_character_audio_refs(assets)
        if ref_audios:
            print("[FilmAuteurStudio] character voice references: %d" % len(ref_audios))
        try:
            from .nodes_film import (
                _tail_audio_context,
                _tail_video_reference_frames,
            )
        except Exception:
            # A host without the film node (the Studio also runs as a
            # standalone test module) has no live tail helper; a resumed or
            # single-shot run falls back to the saved clip's tail below.
            _tail_audio_context = None
            _tail_video_reference_frames = None
        tail_frames = tail_audio = None
        if context_source is not None:
            try:
                live = (
                    _tail_video_reference_frames is not None
                    and live_av_latent is not None
                    and live_av_shot == context_source.get("id")
                )
                if live:
                    # The working node decodes the previous shot's live sampled
                    # latent, before upscaling and Color FX.
                    try:
                        tail_frames = _tail_video_reference_frames(
                            live_av_latent, context_frames, vae,
                        )
                    except Exception as error:
                        # The live latent may be video-only (a text pass) or
                        # already spent; the saved clip's visible tail is the
                        # resume fallback.
                        print(
                            "[FilmAuteurStudio] shot %s live tail unavailable "
                            "(%s); using the saved clip"
                            % (shot.get("id"), error)
                        )
                        live = False
                if not live:
                    # A resumed or single-shot run has no live latent: the
                    # saved clip's visible tail is the only source.
                    tail_frames = _load_video_frames(
                        {"file": context_source.get("segment")}, base_w, base_h,
                        last=context_frames,
                        end_seconds=_cross_shot_end(context_source),
                    )
                if int(tail_frames.shape[0]) < 5:
                    tail_frames = None
                if tail_frames is not None:
                    print(
                        "[FilmAuteurStudio] shot %s carries shot %s's %d-frame tail"
                        % (shot.get("id"), context_source.get("id"),
                           int(tail_frames.shape[0]))
                    )
            except Exception as error:
                print("[FilmAuteurStudio] cross-shot context skipped for shot %s: %s"
                      % (shot.get("id"), error))
                tail_frames = tail_audio = None
            if tail_frames is not None and bool(settings.get("voice_continuity", True)):
                try:
                    if live:
                        try:
                            tail_audio = _tail_audio_context(
                                live_av_latent, context_frames,
                            )
                        except Exception as error:
                            print(
                                "[FilmAuteurStudio] shot %s live voice tail "
                                "unavailable (%s); using the saved clip"
                                % (shot.get("id"), error)
                            )
                    if not live or tail_audio is None:
                        audio = _load_segment_tail_audio(
                            {"file": context_source.get("segment")},
                            context_frames / 24.0,
                            end_seconds=_cross_shot_end(context_source),
                        )
                        tail_audio = _encode_tail_audio(audio_vae, audio)
                    if tail_audio is not None:
                        print(
                            "[FilmAuteurStudio] shot %s carries shot %s's voice tail"
                            % (shot.get("id"), context_source.get("id"))
                        )
                except Exception as error:
                    print("[FilmAuteurStudio] cross-shot voice skipped for shot %s: %s"
                          % (shot.get("id"), error))
                    tail_audio = None
        has_refs = refs is not None
        has_videos = ref_videos is not None
        has_audio_refs = ref_audios is not None
        has_keyframe = keyframe is not None
        if has_keyframe and (has_refs or has_videos or has_audio_refs):
            mode = "all"
        elif has_keyframe:
            mode = "keyframes"
        elif has_refs or has_videos or has_audio_refs:
            mode = "reference"
        else:
            mode = "text"
        print("[FilmAuteurStudio] shot %s: mode=%s" % (shot.get("id"), mode))
        # The Blocking previz's depth pass is this shot's ControlNet control
        # video. It is built only when a patch is chosen, and every shot gets
        # its own pass, so editing one shot's blocking never moves another's.
        shot_model = model
        if controlnet_patch is not None and not extension_ready:
            # The whole-shot pass uses shot_seconds, so the control video does
            # too. An extension pass gets its own shorter control video below.
            control_video = _shot_control_frames(
                shot, settings, base_w, base_h, seconds=shot_seconds,
            )
            if control_video is not None:
                shot_model = _apply_shot_controlnet(
                    model, controlnet_patch, vae, control_video, settings,
                )
                print(
                    "[FilmAuteurStudio] shot %s: %d-frame blocking control video"
                    % (shot.get("id"), int(control_video.shape[0]))
                )
            else:
                print(
                    "[FilmAuteurStudio] shot %s: no blocking scene; rendering without ControlNet"
                    % (shot.get("id"))
                )
        if extension_ready:
            print(
                "[FilmAuteurStudio] shot %s: extending %s from the clip's own "
                "edge" % (shot.get("id"),
                          _extension_label(extension_head, extension_tail))
            )
            shot["status"] = "rendering"
            shot["error"] = None
            shot["conditioning_prompt"] = _extension_instruction(
                shot_prompt, "tail" if extension_tail > 0.0005 else "head",
                extension_tail if extension_tail > 0.0005 else extension_head,
            )
            _publish_project(node_id, project)
            try:
                entry = _apply_shot_extension(
                    node_id=node_id, project=project, shot=shot, shots=shots,
                    position=shot_position, shot_prompt=shot_prompt,
                    settings=settings, fps=fps, model=model,
                    upscale_model=upscale_model, clip=clip, vae=vae,
                    audio_vae=audio_vae, refs=refs, ref_videos=ref_videos,
                    ref_audios=ref_audios, head=extension_head,
                    tail=extension_tail, seed=shot_seed,
                    full_digest=full_digest, project_path=project_path,
                    base_w=base_w, base_h=base_h,
                    context_frames=context_frames,
                    controlnet_patch=controlnet_patch,
                    reference_face=values.get("reference_face"),
                    face_mask=values.get("face_mask"),
                    face_detailer=face_detailer,
                )
                if face_detailer:
                    shot["face_detailed"] = True
            except Exception as error:
                if _interrupted() or _is_interrupt(error):
                    _stop_current_prompt()
                    shot["status"] = "rendered"
                    shot["error"] = None
                    print(
                        "[FilmAuteurStudio] shot %s extension cancelled; its "
                        "clip is kept" % shot.get("id")
                    )
                    project["assets"] = assets
                    _publish_project(node_id, project)
                    break
                shot["status"] = "error"
                shot["error"] = str(error)
                print(
                    "[FilmAuteurStudio] shot %s extension failed: %s"
                    % (shot.get("id"), error)
                )
            else:
                segments.append(entry)
                _refresh_audio_waveform(assets, shots)
            finally:
                refs = ref_videos = ref_audios = None
                _release_generation_memory()
            project["assets"] = assets
            _publish_project(node_id, project)
            _flush_runtime(settings, "shot %s extension" % shot.get("id"))
            continue
        shot["status"] = "rendering"
        shot["error"] = None
        for field in ("audio_file", "audio_url", "audio_samples", "audio_sample_rate"):
            shot.pop(field, None)
        # The exact text this pass is fed through conditioning, kept on the shot
        # so the Shot List can show it instead of an approximation.
        shot["conditioning_prompt"] = shot_prompt
        _publish_project(node_id, project)
        frames = positive = latent = sampled = shot_audio = None
        try:
            _guard_shot_memory(shot, settings)
            shot_result = _run_shot_pass(
                model=shot_model, clip=clip, vae=vae, audio_vae=audio_vae,
                prompt=shot_prompt, mode=mode, refs=refs, ref_videos=ref_videos,
                ref_audios=ref_audios, keyframe=keyframe, seed=shot_seed,
                steps=int(settings.get("steps", 20) or 20),
                sampler_name=str(settings.get("sampler_name") or "euler"),
                scheduler=str(settings.get("scheduler") or "simple"),
                denoise=float(settings.get("denoise", 1.0) or 1.0),
                aspect_ratio=aspect_ratio, megapixels=megapixels,
                length_seconds=shot_seconds,
                window_frames=int(settings.get("window_frames", 124) or 124),
                overlap_frames=int(settings.get("overlap_frames", 39) or 39),
                window_frames_mode=str(
                    settings.get("window_frames_mode") or "automatic"
                ),
                sliding_windows=bool(settings.get("sliding_windows", True)),
                ref_image_size=str(settings.get("ref_image_size") or "mixed"),
                ref_alpha=_safe_reference_alpha(settings.get("ref_alpha")),
                transition_mode=str(settings.get("transition_mode") or "auto"),
                transition_prompt=str(settings.get("transition_prompt") or ""),
                enforce_cuts=bool(settings.get("enforce_cuts", True)),
                cross_shot_context_frames=int(settings.get("cross_shot_context_frames", 192) or 192),
                voice_continuity=bool(settings.get("voice_continuity", True)),
                cross_shot_video_reference=tail_frames,
                cross_shot_video_audio=tail_audio,
                audio_drive=audio_drive,
                drive_audio=(
                    _slice_drive_audio(
                        values.get("drive_audio"),
                        float(shot.get("start") or 0.0),
                    )
                    if audio_drive else None
                ),
                story_beats=shot_beats,
            )
            if len(shot_result) == 4:
                frames, positive, latent, sampled = shot_result
            else:
                frames, positive, latent = shot_result
                sampled = None
            if sampled is not None and isinstance(sampled, dict):
                live_av_latent = sampled.get("samples")
                live_av_shot = shot.get("id")
            # Keep the sampler's own video latent for the shot: the
            # Timeline's Upscale button can then resize it with a latent
            # upscale model and decode once, instead of sampling H3 again for
            # a latent or reprocessing the already decoded pixels. The latent
            # is small and fixed by the shot, so a model chosen after the
            # render still has a backup to reach. The take covers the whole
            # slot it sampled, even when the clip's trim marks show only a
            # window of it, so the Finishing pass can slice the same latent
            # to that window. A cut shares the latent of the render it came
            # from.
            latent_asset = None
            if latent is not None:
                try:
                    latent_asset = _save_shot_latent(
                        node_id, latent, "latents", int(shot.get("index") or 1),
                        shot.get("id") or "shot", project_path=project_path,
                        span={
                            "media": round(float(shot_seconds), 3),
                            "trim_in": 0.0,
                            "trim_out": 0.0,
                        },
                        conditioning=positive,
                    )
                    _register_shot_latent(assets, shot, latent_asset)
                    print(
                        "[FilmAuteurStudio] shot %s base latent saved -> %s"
                        % (shot.get("id"), latent_asset["file"])
                    )
                except Exception as error:
                    print(
                        "[FilmAuteurStudio] shot %s base latent not saved; the "
                        "Timeline's Upscale will reprocess the saved frames: %s"
                        % (shot.get("id"), error)
                    )
            shot_audio = None
            if audio_vae is not None and sampled is not None:
                try:
                    shot_audio = _decode_audio_latent(
                        audio_vae, sampled, label="shot %s" % shot.get("id"),
                    )
                except Exception as error:
                    print("[FilmAuteurStudio] shot %s audio decode failed: %s" % (shot.get("id"), error))
            frames = _upscale_images(
                frames, positive, model, vae, settings, latent=latent,
                upscale_model=upscale_model,
                scale_megapixels=float(settings.get("scale_to_megapixels", 1.4) or 1.4),
                dlss_mode=str(settings.get("upscaling_mode")
                              or DLSS_UPSCALING_LABELS[0]),
                enable_dlss5=bool(settings.get("enable_dlss5", True)),
                enable_face_detailer=face_detailer,
                enable_colorfx=bool(settings.get("enable_colorfx", False)),
                reference_face=values.get("reference_face"),
                face_mask=values.get("face_mask"),
                label="shot %s" % shot.get("id"),
                apply_upscale_mode=True,
            )
            frames = _retime_h3_frames(frames, _h3_render_fps(), fps)
            asset = _save_video_asset(
                node_id, frames, "segments", int(shot.get("index") or 1), shot.get("id"),
                fps=fps, crf=int(settings.get("segment_crf", 16) or 16),
                project_path=project_path, audio=shot_audio,
            )
            shot["status"] = "rendered"
            shot["segment"] = asset["file"]
            shot["segment_url"] = asset["video_url"]
            shot["thumb"] = asset["url"]
            shot["thumb_image"] = asset.get("thumb") or ""
            shot["frame"] = asset["url"]
            shot["hash"] = full_digest
            shot["error"] = None
            if latent_asset is not None:
                shot["latent_file"] = latent_asset["file"]
                if positive is not None:
                    # The payload lives with the base latent: name the file
                    # for finishing even after the latent itself is dropped.
                    shot["conditioning_file"] = latent_asset["file"]
            else:
                shot.pop("latent_file", None)
                shot.pop("conditioning_file", None)
            shot["upscaled"], shot["dlss5"] = _shot_polish_applied(settings)
            shot["face_detailed"] = bool(face_detailer)
            # This is the duration the segment was rendered for. The trims
            # describe edits on top of it.
            shot["source_duration"] = round(float(shot_seconds), 3)
            shot["base_duration"] = shot["source_duration"]
            # The pass rendered the whole slot, so it has no hidden trims and
            # nothing left to extend. An older edge tally would otherwise keep
            # hatching a clip that already covers its slot.
            shot["trim_in"] = 0.0
            shot["trim_out"] = 0.0
            shot.pop("extend_head", None)
            shot.pop("extend_tail", None)
            if shot_audio is not None:
                try:
                    audio_asset = _save_audio_asset(
                        node_id, shot_audio, "segments", int(shot.get("index") or 1),
                        "%s_audio" % shot.get("id"),
                        project_path=project_path,
                    )
                    shot["audio_file"] = audio_asset["file"]
                    shot["audio_url"] = audio_asset["url"]
                    shot["audio_samples"] = audio_asset["samples"]
                    shot["audio_sample_rate"] = audio_asset["sample_rate"]
                except Exception as error:
                    print("[FilmAuteurStudio] shot %s audio save failed: %s" % (shot.get("id"), error))
            if _shot_audio_present(shot):
                # The pass recorded its sound, so this clip gets a fresh attempt
                # if it ever loses that audio.
                shot.pop("audio_attempt", None)
            else:
                # This clip has now had its one attempt: remember the hash it was
                # tried on so the next run does not spend another full pass.
                shot["audio_attempt"] = _shot_audio_attempt_key(full_digest)
            _refresh_audio_waveform(assets, shots)
            segments.append({
                "shot_id": shot.get("id"), "file": asset["file"],
                "url": asset["video_url"], "duration": shot_seconds,
            })
            print("[FilmAuteurStudio] shot %s rendered -> %s" % (shot.get("id"), asset["file"]))
        except Exception as error:
            if _interrupted() or _is_interrupt(error):
                _stop_current_prompt()
                shot["status"] = "placeholder"
                shot["error"] = None
                print("[FilmAuteurStudio] shot %s cancelled; resume will render it" % shot.get("id"))
                project["assets"] = assets
                _publish_project(node_id, project)
                break
            shot["status"] = "error"
            shot["error"] = str(error)
            print("[FilmAuteurStudio] shot %s failed: %s" % (shot.get("id"), error))
        finally:
            frames = positive = latent = sampled = shot_audio = None
            refs = ref_videos = ref_audios = keyframe = None
            tail_frames = tail_audio = None
            _release_generation_memory()
        project["assets"] = assets
        _publish_project(node_id, project)
        _flush_runtime(settings, "shot %s" % shot.get("id"))
    if preview:
        return ""
    _discard_unused_latents(
        assets, shots, project_path=project_path, node_id=node_id,
        project=project,
    )
    _refresh_audio_waveform(assets, shots)
    assets["segments"] = segments
    project["assets"] = assets
    _publish_project(node_id, project)
    return json.dumps(segments)


def _record_shot_prompt_previews(*, project, values, assets, settings,
                                 ignore_stop=False):
    """Record the prompt each shot would be fed, without rendering anything.

    The Shot List's More panel shows H3's real conditioning text rather than an
    approximation, and that text used to require a render because the render
    pass was the only place it was built. Every node run records them: the runs
    that build no assets call this before they start, and the reference and
    storyboard runs call it once after generating, when the labels their
    prompts cite are known. The Shot List's Build prompts button calls it
    through the prompt route. A render run builds it once, in its own pass.
    """
    if not (project.get("shots") or []):
        return None
    try:
        _render_shots(
            node_id="", project=project, values=values, assets=assets,
            model=None, clip=None, vae=None, audio_vae=None,
            settings=settings, preview=True, ignore_stop=ignore_stop,
        )
    except Exception as error:
        print("[FilmAuteurStudio] could not record the planned shot prompts: %s"
              % error)
        return str(error)
    return None


def _shots_need_planned_prompts(project):
    """True when a shot has neither a planned nor a last-render prompt."""
    shots = project.get("shots") if isinstance(project, dict) else None
    for shot in shots if isinstance(shots, list) else []:
        if not isinstance(shot, dict):
            continue
        if (not str(shot.get("preview_prompt") or "").strip()
                and not str(shot.get("conditioning_prompt") or "").strip()):
            return True
    return False


def _save_project_with_prompts(body):
    """Write a project file, recording any missing planned prompts first.

    The editor saves on every edit and when it adopts a loaded project, so this
    is where an already-planned project gets its prompt text without the Build
    prompts button. Only a project with a shot that has neither a planned nor a
    last-render prompt builds them, and the text is in the record the file is
    written from. The reply carries the new text so the open editor shows it.
    """
    project = body.get("project") if isinstance(body, dict) else None
    if not isinstance(project, dict):
        raise ValueError("project is required")
    settings = body.get("settings") if isinstance(body, dict) else None
    planned = []
    if _shots_need_planned_prompts(project):
        try:
            planned = _planned_prompt_payload({
                "project": project, "settings": settings,
            })["shots"]
        except Exception as error:
            # A prompt that cannot be built must never cost the user the save.
            print("[FilmAuteurStudio] could not record the planned prompts "
                  "while saving: %s" % error)
    payload = _write_project_file(
        body.get("path"), project, settings, body.get("name"),
    )
    return {
        "path": payload["project"]["project_path"],
        "name": payload["name"],
        "file": _project_file_path(payload["project"]["project_path"]),
        "updated": payload["updated"],
        "shots": planned,
    }


def _planned_prompt_payload(body):
    """Record and return the planned prompts of a project sent by the editor.

    The Shot List's Build prompts button posts the project it is showing, so the
    exact text is built here without a queue run: no model has to be chosen and
    nothing is sampled. Only the ids and the new text travel back; the caller
    keeps the project.
    """
    project = body.get("project") if isinstance(body, dict) else None
    if not isinstance(project, dict):
        raise ValueError("project is required")
    settings = body.get("settings") if isinstance(body, dict) else None
    settings = settings if isinstance(settings, dict) else {}
    assets = project.get("assets")
    assets = assets if isinstance(assets, dict) else {}
    error = _record_shot_prompt_previews(
        project=project,
        values={
            "prompt": str(project.get("prompt") or ""),
            "story_beats": str(project.get("story_beats") or ""),
        },
        assets=assets,
        settings=settings,
        # The route is outside any prompt: a stop aimed at the render that was
        # just cancelled must not keep this project's prompts empty.
        ignore_stop=True,
    )
    if error:
        raise RuntimeError(error)
    return {
        "shots": [
            {
                "id": shot.get("id"),
                "preview_prompt": str(shot.get("preview_prompt") or ""),
            }
            for shot in project.get("shots") or []
            if isinstance(shot, dict)
        ],
    }


def _trimmed_segment_frames(frames, shot, fps):
    """Yield the part of a clip its slot shows, cut at its trim marks.

    The kept window is streamed a frame at a time, never collected: a
    full-resolution clip is far too large to hold in memory. Material the clip
    still owes has not been generated yet, so its window is shorter than the
    slot; that window is sampled across the slot, holding the last frame if the
    file ends before the window does.
    """
    plan = _shot_edge_plan(shot)
    try:
        target_duration = float(shot.get("duration") or 0)
    except (TypeError, ValueError):
        yield from frames
        return
    if plan["media"] <= 0 or target_duration <= 0:
        yield from frames
        return
    start_frame = max(0, int(round(
        min(plan["media"], plan["trim_in"]) * fps
    )))
    window_count = max(1, int(round(
        (plan["media"] - plan["trim_in"] - plan["trim_out"]) * fps
    )))
    target_count = max(1, int(round(target_duration * fps)))
    if window_count == target_count:
        # The clip is whole: pass its window straight through and stop at the
        # trim mark without decoding a frame past it.
        for index, frame in enumerate(frames):
            if index < start_frame:
                continue
            yield frame
            if index - start_frame + 1 >= target_count:
                return
        return
    # Sample the short window across the slot, one frame held at a time.
    source_index = -1
    current = None
    for source_index, frame in enumerate(frames):
        if source_index >= start_frame:
            current = frame
            break
    if current is None:
        return
    for target_index in range(target_count):
        desired = (
            start_frame + round(target_index * (window_count - 1) / (target_count - 1))
            if target_count > 1 else start_frame
        )
        while source_index < desired:
            try:
                current = next(frames)
            except StopIteration:
                break
            source_index += 1
        yield current


def _project_track_counts(project):
    """Return (video_tracks, audio_tracks) clamped to the editor's 1..8 lanes."""
    def count(value):
        try:
            return max(1, min(int(value or 1), 8))
        except (TypeError, ValueError, OverflowError):
            return 1
    return count(project.get("video_tracks")), count(project.get("audio_tracks"))


def _shot_track(shot, key, count):
    try:
        return max(0, min(int(shot.get(key) or 0), count - 1))
    except (TypeError, ValueError, OverflowError):
        return 0


def _multitrack_export(project):
    video_tracks, audio_tracks = _project_track_counts(project)
    if video_tracks > 1 or audio_tracks > 1:
        return True
    shots = project.get("shots") or []
    return any(_shot_track(shot, "video_track", video_tracks) for shot in shots) \
        or any(_shot_track(shot, "audio_track", audio_tracks) for shot in shots)


MULTITRACK_TRANSITION_WARNING = (
    "Effect transitions apply to single-track exports only; extra video and "
    "audio tracks hard-cut."
)

TRANSITION_SECONDS = 0.5
_TRANSITION_MODES = ("cross dissolve", "dip to color", "morph cut")
_MORPH_FALLBACK_WARNED = False
_MORPH_FLOW_UNSET = object()


def _morph_flows(first, second):
    """Dense forward/backward flow for a morph, or None without OpenCV.

    The two fields are computed on a small grayscale copy so a 4K pair stays
    affordable, then their displacements are scaled back to the full frame.
    ``flow_ab`` maps the outgoing pixel to the incoming frame; ``flow_ba``
    maps the incoming pixel back to the outgoing one. The clamp keeps a
    pathological background flow from throwing the picture out of frame.
    """
    try:
        import cv2
        import numpy as np
    except Exception:
        return None
    height, width = second.shape[:2]
    if height < 2 or width < 2:
        return None
    scale = min(1.0, 960.0 / max(height, width))
    small_width = max(2, int(round(width * scale)))
    small_height = max(2, int(round(height * scale)))

    def gray(array):
        image = np.clip(array, 0, 255).astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if (small_height, small_width) != (height, width):
            image = cv2.resize(
                image, (small_width, small_height),
                interpolation=cv2.INTER_AREA,
            )
        return cv2.GaussianBlur(image, (0, 0), 0.8)

    try:
        gray_a, gray_b = gray(first), gray(second)
        optical = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow_ab = optical.calc(gray_a, gray_b, None)
        flow_ba = optical.calc(gray_b, gray_a, None)
    except Exception:
        try:
            gray_a, gray_b = gray(first), gray(second)
            flow_ab = cv2.calcOpticalFlowFarneback(
                gray_a, gray_b, None, 0.5, 4, 25, 3, 7, 1.5, 0,
            )
            flow_ba = cv2.calcOpticalFlowFarneback(
                gray_b, gray_a, None, 0.5, 4, 25, 3, 7, 1.5, 0,
            )
        except Exception:
            return None
    if scale < 1.0:
        flow_ab = cv2.resize(flow_ab, (width, height)) / scale
        flow_ba = cv2.resize(flow_ba, (width, height)) / scale
    limit = 0.35 * max(height, width)
    for flow in (flow_ab, flow_ba):
        magnitude = np.sqrt((flow ** 2).sum(-1, keepdims=True))
        flow *= np.minimum(1.0, limit / np.maximum(magnitude, 1e-6))
        flow[:] = cv2.GaussianBlur(
            flow, (0, 0), max(1.5, max(height, width) * 0.004),
        )
    return flow_ab, flow_ba


def _morph_warp(image, flow, amount):
    """Move ``image`` by ``amount`` of its flow field."""
    import cv2
    import numpy as np
    height, width = image.shape[:2]
    xs, ys = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    map_x = xs + amount * flow[..., 0]
    map_y = ys + amount * flow[..., 1]
    return cv2.remap(
        image.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


#: A tracked head is padded around its detected face, so the local layer
#: also carries the jaw, hair and neck that move with the face.
MORPH_FACE_PADDING = 0.45
#: The largest outgoing face can drift a little between the handles. A
#: candidate farther than this, or more than this much bigger or smaller,
#: is not the same head; the whole-frame morph is safer than a face layer
#: cut around the wrong person.
MORPH_FACE_MATCH_POSITION = 0.3
MORPH_FACE_MATCH_SIZE = 1.8


def _morph_face_match(face, candidate, first_size, second_size):
    """The normalized mismatch of one outgoing/incoming face pair, or None.

    Position is the distance between the two face centres as a fraction of
    their own frame. Size compares each face's width and height with its
    own frame, so two handles at different resolutions still pair.
    """
    width, height = first_size
    second_width, second_height = second_size
    fx, fy, fw, fh = (float(value) for value in face)
    sx, sy, sw, sh = (float(value) for value in candidate)
    if (width < 1 or height < 1 or second_width < 1 or second_height < 1
            or fw < 1 or fh < 1 or sw < 1 or sh < 1):
        return None
    dx = (fx + fw / 2) / width - (sx + sw / 2) / second_width
    dy = (fy + fh / 2) / height - (sy + sh / 2) / second_height
    if abs(dx) > MORPH_FACE_MATCH_POSITION:
        return None
    if abs(dy) > MORPH_FACE_MATCH_POSITION:
        return None
    width_ratio = (fw / width) / (sw / second_width)
    height_ratio = (fh / height) / (sh / second_height)
    if not (1.0 / MORPH_FACE_MATCH_SIZE <= width_ratio <= MORPH_FACE_MATCH_SIZE):
        return None
    if not (1.0 / MORPH_FACE_MATCH_SIZE <= height_ratio <= MORPH_FACE_MATCH_SIZE):
        return None
    return (
        abs(dx) + abs(dy)
        + 0.5 * abs(math.log(width_ratio))
        + 0.5 * abs(math.log(height_ratio))
    )


def _morph_faces(first, second):
    """The two talking-head boxes a morph aligns separately, or None.

    Every outgoing face is compared with every incoming face by
    normalized position and size, and the best confident pair joins the
    layer; the largest outgoing face only breaks an equal-cost tie. A
    frame without a face, a head that jumped or changed scale too far,
    or no confident pair at all keeps the whole-frame flow, so ordinary
    scenery and hands are never cut into a face layer by mistake. The
    detected face is expanded to the head, because the detector returns
    only the face rectangle.
    """
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        return None
    images = []
    sizes = []
    for array in (first, second):
        height, width = array.shape[:2]
        if height < 16 or width < 16:
            return None
        sizes.append((width, height))
        images.append(Image.fromarray(
            np.clip(array, 0, 255).astype(np.uint8)
        ).convert("RGB"))
    outgoing = _face_boxes(images[0], profiles=True)
    incoming = _face_boxes(images[1], profiles=True)
    if not outgoing or not incoming:
        return None
    best = None
    best_key = None
    for face in outgoing:
        for candidate in incoming:
            cost = _morph_face_match(face, candidate, sizes[0], sizes[1])
            if cost is None:
                continue
            # A smaller outgoing face can be the only confident match, so
            # cost chooses the pair and area is only the tie-break.
            key = (round(cost, 6), -(face[2] * face[3]))
            if best_key is None or key < best_key:
                best_key = key
                best = (face, candidate)
    if best is None:
        return None
    boxes = []
    for array, box in zip((first, second), best):
        height, width = array.shape[:2]
        x, y, w, h = box
        pad = MORPH_FACE_PADDING * max(w, h)
        x0 = max(0, int(round(x - pad)))
        y0 = max(0, int(round(y - pad)))
        x1 = min(width, int(round(x + w + pad)))
        y1 = min(height, int(round(y + h + pad)))
        if x1 - x0 < 12 or y1 - y0 < 12:
            return None
        boxes.append((x0, y0, x1 - x0, y1 - y0))
    return boxes[0], boxes[1]


def _morph_face_backgrounds(first, second, faces):
    """The two handles with their tracked heads cloned out, or None.

    The tracked head is painted back with its own local flow, so the background
    plate must not still hold either original head: that duplicate is what makes
    a morph cut look like an overlaid face. Only each expanded head box is
    inpainted, so the rest of the shot is untouched.
    """
    if not faces:
        return None
    try:
        import cv2
        import numpy as np
    except Exception:
        return None
    backgrounds = []
    for array, box in zip((first, second), faces):
        plate = np.clip(array, 0, 255).astype(np.uint8).copy()
        height, width = plate.shape[:2]
        x, y, w, h = (int(value) for value in box)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[y0:y1, x0:x1] = 255
        try:
            plate = cv2.inpaint(plate, mask, 4, cv2.INPAINT_TELEA)
        except Exception:
            return None
        backgrounds.append(plate)
    return backgrounds[0], backgrounds[1]


def _morph_face_regions(first, second, faces):
    """The two head crops and their boxes, or None when they cannot flow.

    The outgoing crop sets the shared size because it is the head already on
    screen at the cut; resampling it to the incoming crop would soften that
    picture. The incoming crop is sampled to the outgoing size instead,
    including when the frame edge has clipped the incoming head.
    """
    if not faces:
        return None
    try:
        import cv2
        import numpy as np
    except Exception:
        return None
    regions = []
    for array, box in zip((first, second), faces):
        x, y, w, h = (int(value) for value in box)
        height, width = array.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h)
        if x1 - x0 < 12 or y1 - y0 < 12:
            return None
        crop = np.ascontiguousarray(array[y0:y1, x0:x1])
        regions.append((crop, (x0, y0, x1 - x0, y1 - y0)))
    first_crop, second_crop = regions[0][0], regions[1][0]
    # The outgoing crop is the picture already on screen at the cut. Keeping
    # its pixels as the shared size leaves that head untouched, and the
    # incoming crop is the one sampled to it. That includes a head the frame
    # edge clipped: it is still normalized to the destination size instead
    # of shrinking the outgoing head to the clipped edge.
    size = (first_crop.shape[1], first_crop.shape[0])
    if (second_crop.shape[1], second_crop.shape[0]) != size:
        downscaling = (
            second_crop.shape[1] > size[0]
            and second_crop.shape[0] > size[1]
        )
        interpolation = (
            cv2.INTER_AREA if downscaling else cv2.INTER_LINEAR
        )
        try:
            second_crop = cv2.resize(
                second_crop, size, interpolation=interpolation,
            )
        except Exception:
            return None
        regions[1] = (second_crop, regions[1][1])
    return regions


def _morph_face_flows(regions):
    """The local flow inside a tracked head, or None."""
    if not regions:
        return None
    flows = _morph_flows(regions[0][0], regions[1][0])
    if not flows:
        return None
    return flows


def _morph_face_mask(width, height):
    """A feathered oval that blends the tracked head into the frame."""
    import cv2
    import numpy as np

    mask = np.zeros((height, width), dtype=np.float32)
    cv2.ellipse(
        mask, (width // 2, height // 2),
        (max(1, width // 2), max(1, height // 2)),
        0, 0, 360, 1.0, -1,
    )
    feather = max(1.5, min(width, height) * 0.08)
    mask = cv2.GaussianBlur(mask, (0, 0), feather)
    return np.clip(mask[..., None], 0.0, 1.0)


def _morph_face_layer(first, alpha, regions, flows, on_fallback=None):
    """The tracked head at ``alpha``, placed between its two boxes, or None.

    The head is morphed inside its own crops with the local flow, then placed
    at the eased midpoint of the two head boxes and feathered. The crops
    already share the outgoing crop's size, so the patch is not resized again
    here. The background keeps the whole-frame flow; this layer carries the
    talking head, so a face that moves differently from its shot is not
    ghosted across it.
    """
    if not regions or not flows:
        return None
    import numpy as np

    eased = alpha * alpha * (3.0 - 2.0 * alpha)
    patch = _morph_transition_pair(
        regions[0][0], regions[1][0], alpha, flows=flows,
        on_fallback=on_fallback,
    )
    if patch is None:
        return None
    first_box, second_box = regions[0][1], regions[1][1]
    height, width = patch.shape[:2]
    center_x = (
        first_box[0] + first_box[2] / 2.0
    ) * (1.0 - eased) + (
        second_box[0] + second_box[2] / 2.0
    ) * eased
    center_y = (
        first_box[1] + first_box[3] / 2.0
    ) * (1.0 - eased) + (
        second_box[1] + second_box[3] / 2.0
    ) * eased
    frame_height, frame_width = first.shape[:2]
    x0 = max(0, min(frame_width - 1, int(round(center_x - width / 2.0))))
    y0 = max(0, min(frame_height - 1, int(round(center_y - height / 2.0))))
    # The patch already carries the outgoing crop's size; only clip it at the
    # frame edge, so it is never resized after the local flow was built.
    visible_width = max(1, min(width, frame_width - x0))
    visible_height = max(1, min(height, frame_height - y0))
    if visible_width != width or visible_height != height:
        patch = np.ascontiguousarray(patch[:visible_height, :visible_width])
    return x0, y0, patch, _morph_face_mask(visible_width, visible_height)


def _morph_transition_pair(first, second, alpha, flows=_MORPH_FLOW_UNSET,
                           warp=None, on_fallback=None, face_regions=None,
                           face_flows=None):
    """One frame of a cross-morph: both sides move part way, then blend.

    Unlike a cross dissolve, neither side is first warped all the way onto the
    other and then faded. The caller supplies the two frozen handles of the
    transition: the first held tail frame and the last incoming head frame.
    Every transition frame moves both handles part way and blends them, so a
    moving face moves between its two positions instead of doubling.
    When both handles carry a tracked head, its own local flow is painted in
    a feathered layer over this background, so the talking head is aligned
    separately from the rest of the shot.
    """
    import numpy as np
    global _MORPH_FALLBACK_WARNED

    first = np.asarray(first, dtype=np.float32)
    second = np.asarray(second, dtype=np.float32)
    alpha = min(1.0, max(0.0, float(alpha)))
    eased = alpha * alpha * (3.0 - 2.0 * alpha)
    plain = (
        first * (1.0 - eased) + second * eased
    ).round().clip(0, 255).astype(np.uint8)
    if eased <= 0.0:
        return first.clip(0, 255).astype(np.uint8)
    if eased >= 1.0:
        return second.clip(0, 255).astype(np.uint8)
    if flows is _MORPH_FLOW_UNSET:
        flows = _morph_flows(first, second)
    if not flows:
        if on_fallback:
            on_fallback()
        if not _MORPH_FALLBACK_WARNED:
            _MORPH_FALLBACK_WARNED = True
            print(
                "[FilmAuteurStudio] morph cut needs OpenCV for optical flow; "
                "it falls back to an eased cross-dissolve. Install "
                "opencv-python to enable the cross-morph."
            )
        return plain
    if warp is None:
        warp = _morph_warp
    flow_ab, flow_ba = flows
    try:
        outgoing = warp(first, flow_ba, eased)
        incoming = warp(second, flow_ab, 1.0 - eased)
    except Exception as error:
        if on_fallback:
            on_fallback()
        if not _MORPH_FALLBACK_WARNED:
            _MORPH_FALLBACK_WARNED = True
            print(
                "[FilmAuteurStudio] morph cut falls back to an eased "
                "cross-dissolve whenever its optical flow fails: %s" % (error,)
            )
        return plain
    warped = outgoing * (1.0 - eased) + incoming * eased
    frame = warped.round().clip(0, 255).astype(np.uint8)
    if face_regions and face_flows:
        layer = _morph_face_layer(
            first, alpha, face_regions, face_flows,
            on_fallback=on_fallback,
        )
        if layer:
            x, y, patch, mask = layer
            height, width = patch.shape[:2]
            area = frame[y:y + height, x:x + width].astype(np.float32)
            blended = area * (1.0 - mask) + patch.astype(np.float32) * mask
            frame[y:y + height, x:x + width] = np.clip(
                blended, 0, 255,
            ).astype(np.uint8)
    return frame


def _morph_transition_frames(first, second, count, flows=_MORPH_FLOW_UNSET):
    """Every frame of a cross-morph between two frozen handles.

    The export and the monitor preview share this schedule, so the preview
    shows the same two handles and the same optical-flow result as the film:
    ``count`` frames, each at ``alpha = (position + 1) / count``, and the
    last one lands exactly on the incoming handle. One flow analysis serves
    the whole transition. ``flows=None`` is the caller's fallback: every
    frame is then the eased cross-dissolve, which the monitor labels as an
    approximation instead of showing it as the morph.
    """
    total = max(1, int(count or 1))
    import numpy as np
    # The background must not keep either original head: the face layer is
    # painted back on its own, so the two plates are cloned out first and
    # the whole-frame flow runs on them.
    regions = None
    face_flows = None
    faces = _morph_faces(first, second)
    backgrounds = _morph_face_backgrounds(first, second, faces) if faces else None
    if backgrounds:
        regions = _morph_face_regions(first, second, faces)
        face_flows = _morph_face_flows(regions) if regions else None
        if not face_flows:
            backgrounds = None
    base_first, base_second = backgrounds if backgrounds else (first, second)
    if flows is _MORPH_FLOW_UNSET:
        flows = _morph_flows(base_first, base_second)
    frames = []
    for position in range(total):
        alpha = (position + 1) / total
        if backgrounds and position == total - 1:
            # The last frame is the real incoming handle, not its inpainted
            # background plate: the face layer must not leave a hole there.
            frames.append(np.clip(second, 0, 255).astype(np.uint8))
            continue
        frames.append(_morph_transition_pair(
            base_first, base_second, alpha, flows=flows,
            face_regions=regions, face_flows=face_flows,
        ))
    return frames


# The monitor is about 200 px tall and the flow already runs at 960 px, so the
# preview is downsized to the same cap: the motion is the same and a frame is
# small enough to return over the local API. A clip's handle can sit anywhere
# in a long file, so the preview seeks instead of decoding it all. The frame
# count itself is the export's uncapped overlap, so a very high frame rate
# still gets the same frame schedule in the monitor and the film.
MORPH_PREVIEW_MAX_WIDTH = 960
MORPH_PREVIEW_JPEG_QUALITY = 86
MORPH_PREVIEW_MAX_SECONDS = 3600.0


def _morph_preview_media_path(path):
    """The file a preview may read, or an empty string.

    Rendered clips are absolute files in a selected project folder, or
    relative files in ComfyUI's output tree for a project that kept the
    default location. Only those served places are read, so a preview
    request can never turn into a reader for any other local file.
    """
    raw = str(path or "").strip()
    if not raw:
        return ""
    bases = []
    try:
        import folder_paths
        bases.append(os.path.realpath(folder_paths.get_output_directory()))
    except Exception:
        pass
    if os.path.isabs(raw):
        real = os.path.realpath(os.path.abspath(raw))
    else:
        if not bases:
            return ""
        relative = raw.replace("\\", "/").strip("/")
        if not relative:
            return ""
        real = os.path.realpath(os.path.join(bases[0], *relative.split("/")))
    if not os.path.isfile(real):
        return ""
    bases.extend(list(_PROJECT_ROOTS))
    for base in bases:
        try:
            if os.path.commonpath(
                [os.path.normcase(real), os.path.normcase(base)],
            ) == os.path.normcase(base):
                return real
        except (OSError, ValueError):
            continue
    return ""


def _morph_preview_seconds(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(seconds):
        return 0.0
    return min(MORPH_PREVIEW_MAX_SECONDS, max(0.0, seconds))


def _morph_preview_opacity(value):
    try:
        opacity = float(1.0 if value is None else value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(opacity):
        return 1.0
    return min(1.0, max(0.0, opacity))


def _morph_preview_seek(container, stream, seconds):
    """The clip frame at or just before ``seconds``, without decoding it all."""
    try:
        time_base = float(stream.time_base or 0) or (1.0 / 24.0)
    except (TypeError, ValueError, ZeroDivisionError):
        time_base = 1.0 / 24.0
    target = max(0.0, float(seconds))
    try:
        container.seek(
            int(target / time_base), stream=stream,
            backward=True, any_frame=False,
        )
    except Exception:
        # A container that cannot seek still decodes from its first frame.
        pass
    current = None
    after = None
    tolerance = min(0.002, time_base * 0.25)
    for frame in container.decode(stream):
        at = frame.time
        if at is None and frame.pts is not None:
            try:
                at = float(frame.pts * time_base)
            except (TypeError, ValueError):
                at = None
        if at is None:
            continue
        if float(at) <= target + tolerance:
            current = frame
            continue
        after = frame
        break
    frame = current if current is not None else after
    if frame is None:
        raise ValueError("the clip has no video frame at %.3fs" % target)
    return frame


def _morph_preview_handle(spec):
    """Decode one frozen handle with its clip's grade and opacity.

    The browser freezes the frame at ``source_time`` and sends that time in
    the clip's own media, so a trimmed or extended clip still hands over the
    picture the export holds. Color FX and opacity are applied here because
    the browser capture is ungraded: the export grades each clip before it
    morphs the pair.
    """
    import av
    import numpy as np

    if not isinstance(spec, dict):
        raise ValueError("both handles need a rendered clip")
    path = _morph_preview_media_path(spec.get("file"))
    if not path:
        raise ValueError(
            "both handles need a rendered clip inside the project or output folder"
        )
    seconds = _morph_preview_seconds(spec.get("source_time"))
    try:
        with av.open(path) as container:
            if not container.streams.video:
                raise ValueError("the clip has no video stream")
            stream = container.streams.video[0]
            frame = _morph_preview_seek(container, stream, seconds)
            frame = frame.reformat(format="rgb24")
            array = np.ascontiguousarray(frame.to_ndarray(format="rgb24"))
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(
            "cannot read the held frame at %.3fs: %s" % (seconds, error)
        ) from error
    array = _color_fx_frame(array, spec.get("color_fx"))
    array = _shot_effects_frame(array, spec.get("effects"), 0)
    opacity = _morph_preview_opacity(spec.get("opacity"))
    if opacity < 0.999:
        array = _blend_frame(np.zeros_like(array), array, opacity)
    return array


def _morph_preview_frame(array):
    """Downsize one finished morph frame for the monitor's small canvas.

    The frame itself is warped at the export's resolution; only the finished
    JPEG is shrunk, with the same area filter the export's own flow uses.
    """
    import numpy as np

    height, width = array.shape[:2]
    scale = min(1.0, MORPH_PREVIEW_MAX_WIDTH / max(1, max(width, height)))
    if scale >= 1.0:
        return np.ascontiguousarray(array, dtype=np.uint8)
    size = (
        max(2, int(round(width * scale))),
        max(2, int(round(height * scale))),
    )
    try:
        import cv2

        return np.ascontiguousarray(
            cv2.resize(array, size, interpolation=cv2.INTER_AREA)
        )
    except Exception:
        from PIL import Image

        return np.asarray(
            Image.fromarray(np.ascontiguousarray(array)).convert("RGB")
            .resize(size, Image.BOX),
            dtype=np.uint8,
        )


def _morph_preview_frame_url(array):
    import base64
    import io
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(array).save(
        buffer, "JPEG", quality=MORPH_PREVIEW_JPEG_QUALITY,
    )
    return "data:image/jpeg;base64,%s" % base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


def _morph_preview_payload(body):
    """The monitor's morph frames for one cut, exactly as the export builds them.

    The same two held frames, the same overlap frame count and the same
    ``_morph_transition_pair`` pass, so the monitor auditions the film's
    transition rather than a look-alike. The flow is computed on the
    export's full-resolution graded handles and only the finished frames are
    shrunk, so it is the export's optical-flow result above 960 px too.
    When OpenCV cannot flow the handles, or any frame falls back, the reply
    carries the eased cross-dissolve and says it is an approximation, so
    the monitor can label it instead of silently standing in for the morph.
    """
    if not isinstance(body, dict):
        raise ValueError("morph preview request must be an object")
    try:
        count = int(body.get("frames") or 12)
    except (TypeError, ValueError, OverflowError):
        count = 12
    count = max(1, count)
    first = _morph_preview_handle(body.get("left"))
    second = _morph_preview_handle(body.get("right"))
    regions = None
    face_flows = None
    faces = _morph_faces(first, second)
    backgrounds = _morph_face_backgrounds(first, second, faces) if faces else None
    if backgrounds:
        regions = _morph_face_regions(first, second, faces)
        face_flows = _morph_face_flows(regions) if regions else None
        if not face_flows:
            backgrounds = None
    base_first, base_second = backgrounds if backgrounds else (first, second)
    flows = _morph_flows(base_first, base_second)
    approximation = not flows
    if flows:
        try:
            # A flow field that cannot be remapped would fall back frame by
            # frame; check the warp once so the reply can say so up front.
            _morph_warp(base_first, flows[1], 0.5)
            _morph_warp(base_second, flows[0], 0.5)
        except Exception:
            flows = None
            approximation = True

    def fell_back():
        nonlocal approximation
        approximation = True

    frames = []
    for position in range(count):
        alpha = (position + 1) / count
        if backgrounds and position == count - 1:
            # The last monitor frame is the real incoming handle too.
            frames.append(_morph_preview_frame(second))
            continue
        frame = _morph_transition_pair(
            base_first, base_second, alpha, flows=flows,
            on_fallback=fell_back,
            face_regions=regions, face_flows=face_flows,
        )
        frames.append(_morph_preview_frame(frame))
    return {
        "frames": [_morph_preview_frame_url(frame) for frame in frames],
        "approximation": approximation,
        "reason": "optical flow is unavailable" if approximation else "",
    }


def _transition_mode(value):
    """Canonical effect-transition name, or an empty string.

    The old global transition widget accepted crossfade and cross-dissolve for
    the same blend. Those spellings stay readable for saved projects, while new
    projects only write the canonical names above.
    """
    text = str(value or "").strip().lower()
    text = text.replace("-", " ").replace("_", " ").replace("  ", " ")
    if text in ("crossfade", "cross dissolve", "cross fade"):
        return "cross dissolve"
    if text in ("dip to color", "dip to colour", "dip color", "dip colour"):
        return "dip to color"
    if text in ("morph cut", "morphcut", "morph"):
        return "morph cut"
    return ""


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
        mode = _transition_mode(entry.get("mode") or entry.get("type"))
        if not left or not right or not mode or left == right:
            continue
        pair = (left, right)
        if pair in seen:
            continue
        seen.add(pair)
        kept.append({"from": left, "to": right, "mode": mode})
    return kept


def _timeline_transition_modes(project, shots=None):
    """Effect mode per adjacent cut, or None for a hard cut/gap.

    The list index is the left clip's position, so index 0 describes the cut
    between shots 0 and 1. A transition is active only while its two clips are
    adjacent and touching on the timeline; a gap or a moved clip leaves it
    inactive instead of stretching the project onto a stale pair.
    """
    shots = list(shots if shots is not None else (project or {}).get("shots") or [])
    if len(shots) < 2:
        return []
    by_pair = {
        (entry["from"], entry["to"]): entry["mode"]
        for entry in _project_transitions(project)
    }
    gaps = _shot_gaps(shots)
    modes = []
    for index in range(len(shots) - 1):
        left = shots[index]
        right = shots[index + 1]
        # ``gaps`` is indexed by the right-hand clip; a positive value means
        # there is no shared boundary to blend across.
        if gaps[index + 1] > 0.0005:
            modes.append(None)
            continue
        modes.append(by_pair.get((str(left.get("id")), str(right.get("id")))))
    return modes


def _dip_color(project):
    """The RGB colour a dip-to-color fades through, black by default.

    The project carries one colour for the timeline, saved as a hex string by
    the clip panel, so every dip in the film fades through the same colour.
    """
    text = str((project or {}).get("dip_color") or "").strip().lstrip("#")
    if len(text) == 3 and all(ch in "0123456789abcdefABCDEF" for ch in text):
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in text):
        return (0, 0, 0)
    return tuple(int(text[index:index + 2], 16) for index in (0, 2, 4))


def _used_multitrack_export(project):
    """True only when the rendered shots actually use more than one lane.

    An empty declared V2/A2 is not a composite: both clips still live on one
    track, so a per-cut effect transition can be applied by the single-track
    export instead of being dropped by the multi-track path.
    """
    video_tracks, audio_tracks = _project_track_counts(project)
    shots = [
        shot for shot in (project.get("shots") or [])
        if isinstance(shot, dict)
    ]
    video = {_shot_track(shot, "video_track", video_tracks) for shot in shots}
    audio = {_shot_track(shot, "audio_track", audio_tracks) for shot in shots}
    return len(video) > 1 or len(audio) > 1


def _multitrack_transition_warning(project, settings=None):
    return (
        _used_multitrack_export(project)
        and any(_timeline_transition_modes(project))
    )


#: The luma weights a saturation wheel uses, the same ones CSS `saturate()`
#: applies, so the preview and the export agree on what "desaturated" means.
_COLOR_FX_LUMA = None


def _color_fx_frame(array, fx):
    """One clip's Color FX applied to an RGB uint8 frame.

    Exposure is in stops, contrast and saturation are -1..1 around neutral, and
    temperature and tint shift the red/blue and green channels the way a colour
    balance wheel does. Every control at zero returns the frame untouched.
    """
    import numpy as np

    values = normalize_color_fx(fx)
    if not any(abs(amount) > 1e-6 for amount in values.values()):
        return array
    global _COLOR_FX_LUMA
    if _COLOR_FX_LUMA is None:
        _COLOR_FX_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    work = np.asarray(array, dtype=np.float32) / 255.0
    exposure = values["exposure"]
    if abs(exposure) > 1e-6:
        work = work * np.float32(2.0 ** exposure)
    contrast = values["contrast"]
    if abs(contrast) > 1e-6:
        work = (work - 0.5) * np.float32(1.0 + contrast) + 0.5
    saturation = values["saturation"]
    if abs(saturation) > 1e-6:
        luma = (work * _COLOR_FX_LUMA).sum(axis=-1, keepdims=True)
        work = luma + (work - luma) * np.float32(1.0 + saturation)
    temperature = values["temperature"]
    tint = values["tint"]
    if abs(temperature) > 1e-6 or abs(tint) > 1e-6:
        gains = np.array([
            1.0 + 0.22 * temperature + 0.10 * tint,
            1.0 - 0.20 * tint,
            1.0 - 0.22 * temperature + 0.10 * tint,
        ], dtype=np.float32)
        work = work * gains
    return (np.clip(work, 0.0, 1.0) * 255.0).round().astype(np.uint8)


#: Cached rounded falloff masks and pixel grids, so one export does not rebuild
#: the same ramp for every frame of a clip.
_SHOT_EFFECT_RAMP_CACHE: dict = {}
_SHOT_EFFECT_GRID_CACHE: dict = {}


def _rounded_edge_ramp(height, width, start):
    """A falloff that is 0 in the middle of the frame and 1 at its edge.

    ``start`` is how far in from the border the falloff begins: 0 leaves the
    picture flat until right at the edge, 1 begins at the centre. The iso-lines
    are ellipses, so the corners round off instead of meeting in a square.
    """
    import numpy as np

    height = max(1, int(height))
    width = max(1, int(width))
    key = (height, width, round(float(start), 3))
    cached = _SHOT_EFFECT_RAMP_CACHE.get(key)
    if cached is not None:
        return cached
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    radius = np.sqrt(xs * xs + ys * ys)
    corner = float(np.sqrt(2.0))
    begin = corner * (1.0 - float(start))
    span = max(1e-3, corner - begin)
    ramp = np.clip((radius - begin) / span, 0.0, 1.0)
    if len(_SHOT_EFFECT_RAMP_CACHE) > 16:
        _SHOT_EFFECT_RAMP_CACHE.clear()
    _SHOT_EFFECT_RAMP_CACHE[key] = ramp
    return ramp


def _effect_rng(frame_index, salt):
    """A reproducible noise source for one frame of one effect."""
    import numpy as np

    seed = ((max(0, int(frame_index)) * 2654435761) ^ int(salt)) & 0xFFFFFFFF
    return np.random.default_rng(seed)


def _effect_grain(array, amount, frame_index):
    """Black-and-white grain: one monochrome noise field over every channel."""
    import numpy as np

    noise = _effect_rng(frame_index, 0x9E37).standard_normal(array.shape[:2])
    return np.asarray(array, dtype=np.float32) + (
        noise.astype(np.float32)[:, :, None] * np.float32(amount * 46.0)
    )


#: Scan-line lanes travel across the frame. Every line runs on its own period
#: and direction, so the comb streams left and right and its lines enter and
#: leave the edges instead of holding still like one repeating gradient.
_SCAN_LINE_PERIOD = 1.7
_SCAN_LINE_PERIOD_SPAN = 0.6
_SCAN_LINE_PERIOD_STEPS = 7
_SCAN_LINE_GOLDEN = 0.6180339887498949


def _scan_line_lanes(count):
    """One lane per scan line: alternating direction, speed and start point."""
    lanes = []
    for index in range(max(0, int(round(float(count))))):
        period = _SCAN_LINE_PERIOD + (
            _SCAN_LINE_PERIOD_SPAN * ((index * 5) % _SCAN_LINE_PERIOD_STEPS)
            / (_SCAN_LINE_PERIOD_STEPS - 1)
        )
        lanes.append((
            period,
            index % 2 == 1,
            ((index + 0.5) * _SCAN_LINE_GOLDEN) % 1.0,
        ))
    return lanes


def _scan_line_columns(width, count, frame_index, fps=24):
    """Where each lane's line sits this frame, or None once it leaves the frame.

    A lane sweeps from just outside one edge to just outside the other, so a
    line is briefly off the picture, then comes back on the opposite side.
    """
    width = max(0, int(width))
    seconds = max(0, int(frame_index)) / max(1.0, float(fps))
    columns = []
    for period, reverse, start in _scan_line_lanes(count):
        travel = seconds / period
        fraction = (start - travel if reverse else start + travel) % 1.0
        position = -0.02 + 1.04 * fraction
        column = int(round(position * max(0, width - 1)))
        columns.append(column if 0 <= column < width else None)
    return columns


def _effect_scan_lines(array, count, frame_index, fps=24):
    """Thin vertical scan lines streaming left and right across the frame."""
    import numpy as np

    width = array.shape[1]
    lines = int(round(float(count)))
    if lines <= 0 or width <= 0:
        return array
    lines = min(lines, width)
    positions = sorted({
        column
        for column in _scan_line_columns(width, lines, frame_index, fps)
        if column is not None
    })
    if not positions:
        return array
    work = np.asarray(array, dtype=np.float32).copy()
    work[:, positions, :] = work[:, positions, :] * np.float32(0.55) + np.float32(26.0)
    return work


def _effect_gate_weave(array, amount, frame_index, fps=24):
    """The frame shunting side to side, as far and as fast as the slider says.

    The slider sets both the travel and the wobble rate: a little is a slow
    drift, a lot is the rapid jitter of a worn projector gate. A random shove
    on top keeps the motion from reading as a clean loop.
    """
    import math

    import numpy as np

    height, width = array.shape[:2]
    amplitude = max(1.0, width * 0.012) * float(amount)
    seconds = max(0, int(frame_index)) / max(1.0, float(fps))
    rate = 1.0 + 7.0 * float(amount)
    rng = _effect_rng(frame_index, 0x2C1D)
    wave = math.sin(2.0 * math.pi * rate * seconds)
    shove = 0.6 * wave + 0.4 * float(rng.uniform(-1.0, 1.0))
    dx = int(round(amplitude * shove))
    dy = int(round(amplitude * 0.3 * (
        0.5 * math.cos(2.0 * math.pi * rate * seconds)
        + 0.5 * float(rng.uniform(-1.0, 1.0))
    )))
    if dx == 0 and dy == 0:
        return array
    shifted = np.zeros_like(array)
    src_x0, src_x1 = max(0, -dx), min(width, width - dx)
    dst_x0, dst_x1 = max(0, dx), min(width, width + dx)
    src_y0, src_y1 = max(0, -dy), min(height, height - dy)
    dst_y0, dst_y1 = max(0, dy), min(height, height + dy)
    if src_x1 > src_x0 and src_y1 > src_y0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = array[src_y0:src_y1, src_x0:src_x1]
    return shifted


def _effect_aberration(array, amount):
    """Colour fringing: red pulled outward from centre, blue pulled inward."""
    import numpy as np

    height, width = array.shape[:2]
    grid = _SHOT_EFFECT_GRID_CACHE.get((height, width))
    if grid is None:
        ys, xs = np.mgrid[0:height, 0:width]
        grid = (xs.astype(np.float32), ys.astype(np.float32))
        if len(_SHOT_EFFECT_GRID_CACHE) > 8:
            _SHOT_EFFECT_GRID_CACHE.clear()
        _SHOT_EFFECT_GRID_CACHE[(height, width)] = grid
    xs, ys = grid
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    out = np.array(array, copy=True)
    spread = 0.02 * float(amount)
    for channel, scale in ((0, 1.0 + spread), (2, 1.0 - spread)):
        sx = np.clip(np.rint(cx + (xs - cx) / scale), 0, width - 1).astype(np.int32)
        sy = np.clip(np.rint(cy + (ys - cy) / scale), 0, height - 1).astype(np.int32)
        out[:, :, channel] = array[sy, sx, channel]
    return out


def _effect_edge_blur(array, amount):
    """A blur that tapers from the rounded border in to where the slider starts."""
    import numpy as np
    from PIL import Image, ImageFilter

    height, width = array.shape[:2]
    ramp = _rounded_edge_ramp(height, width, amount)[:, :, None]
    radius = max(1.0, (2.0 + 12.0 * float(amount)) * min(height, width) / 720.0)
    blurred = np.asarray(
        Image.fromarray(
            np.ascontiguousarray(array).astype(np.uint8, copy=False)
        ).filter(ImageFilter.GaussianBlur(radius=radius)),
        dtype=np.uint8,
    )
    return (
        np.asarray(array, dtype=np.float32) * (1.0 - ramp)
        + blurred.astype(np.float32) * ramp
    )


def _effect_vignette(array, amount):
    """The same rounded falloff, fading the frame into black instead of blur."""
    import numpy as np

    height, width = array.shape[:2]
    ramp = _rounded_edge_ramp(height, width, amount)[:, :, None]
    shade = 1.0 - ramp * np.float32(0.25 + 0.73 * float(amount))
    return np.asarray(array, dtype=np.float32) * shade


def _shot_effects_frame(array, effects, frame_index=0, fps=24):
    """One clip's optical effects on top of its grade.

    Grain, scan lines, gate weave, colour fringing, edge blur and vignette are
    baked into the clip's frames here, in the same order the monitor previews
    them. Every control at zero returns the frame untouched.
    """
    import numpy as np

    values = normalize_shot_effects(effects)
    if not any(abs(value) > 1e-6 for value in values.values()):
        return array
    index = max(0, int(frame_index))
    work = np.asarray(array)
    if values["gate_weave"] > 1e-6:
        work = _effect_gate_weave(work, values["gate_weave"], index, fps)
    if values["aberration"] > 1e-6:
        work = _effect_aberration(work, values["aberration"])
    if values["edge_blur"] > 1e-6:
        work = _effect_edge_blur(work, values["edge_blur"])
    if values["vignette"] > 1e-6:
        work = _effect_vignette(work, values["vignette"])
    if values["grain"] > 1e-6:
        work = _effect_grain(work, values["grain"], index)
    if values["scan_lines"] > 0.5:
        work = _effect_scan_lines(work, values["scan_lines"], index, fps)
    return np.clip(np.asarray(work, dtype=np.float32), 0.0, 255.0).round().astype(np.uint8)


def _blend_frame(base, top, opacity):
    """One clip composited over another at its opacity."""
    import numpy as np

    if opacity >= 0.999:
        return top
    if opacity <= 0.001:
        return base
    alpha = np.float32(opacity)
    return (
        np.asarray(base, dtype=np.float32) * (1.0 - alpha)
        + np.asarray(top, dtype=np.float32) * alpha
    ).round().clip(0, 255).astype(np.uint8)


def _composite_clip(canvas, array, shot, frame_index=0, fps=24):
    """One clip graded on its own, then laid over the tracks below it.

    ``canvas`` is what the lower tracks composited to, or None when there is
    nothing under this clip yet. Each clip carries its own Color FX, optical
    effects and opacity, so grading happens before the blend and the lower
    frames are never touched by this clip's controls.
    """
    graded = _color_fx_frame(array, (shot or {}).get("color_fx"))
    graded = _shot_effects_frame(
        graded, (shot or {}).get("effects"), frame_index, fps,
    )
    if canvas is None:
        return graded
    return _blend_frame(canvas, graded, shot_opacity(shot))


def _adjustment_frame(array, adjustment, frame_index=0, fps=24):
    """The adjustment layer's grade and effects, dialled in by its strength.

    The layer sits above every video track, so both passes run on the frame the
    tracks below composited to. Its strength blends that whole result back
    toward the untouched composite, dialling the effects with the grade.
    """
    grade, strength, effects = adjustment
    graded = _color_fx_frame(array, grade)
    graded = _shot_effects_frame(graded, effects, frame_index, fps)
    if strength >= 0.999:
        return graded
    return _blend_frame(array, graded, strength)


def _track_picture_stream(track_shots, total_frames, fps, width, height):
    """Yield (frame, active, shot) once per output frame for one video track.

    Rendered clips are decoded in timeline order; gaps and clips that are not
    rendered yield black and are inactive, so a lower track stays visible under
    them. The topmost active track wins when the frames are composited.
    """
    import av
    import numpy as np

    rendered = [
        shot for shot in sorted(track_shots, key=lambda item: float(item.get("start") or 0.0))
        if shot.get("status") == "rendered" and _asset_exists({"file": shot.get("segment")})
    ]
    blank = np.zeros((height, width, 3), dtype=np.uint8)

    def source_frames(path):
        with av.open(path) as source:
            for frame in source.decode(video=0):
                if frame.width != width or frame.height != height:
                    frame = frame.reformat(width=width, height=height, format="rgb24")
                yield np.ascontiguousarray(frame.to_ndarray(format="rgb24"))

    index = 0
    current = None
    frames = None
    for frame_index in range(total_frames):
        time = frame_index / max(1.0, float(fps))
        while index < len(rendered) and time >= float(rendered[index].get("end") or 0.0) - 0.0005:
            index += 1
            current = None
            frames = None
        shot = None
        if index < len(rendered):
            candidate = rendered[index]
            if time >= float(candidate.get("start") or 0.0) - 0.0005:
                shot = candidate
        if shot is None:
            yield blank.copy(), False, None
            continue
        if shot is not current:
            path = _asset_path({"file": shot.get("segment")})
            current = shot
            frames = _trimmed_segment_frames(source_frames(path), shot, fps) if path else None
        try:
            frame = next(frames) if frames is not None else blank.copy()
        except StopIteration:
            frame = blank.copy()
        yield frame, True, shot


def _mixed_track_audio(project, shots, audio_tracks, total_seconds):
    """Mix every shot on its assigned audio track at its absolute timeline start."""
    import numpy as np

    per_track = []
    rate = 0
    for track_index in range(audio_tracks):
        track_shots = [
            shot for shot in shots
            if _shot_track(shot, "audio_track", audio_tracks) == track_index
        ]
        chunks, sample_rate = _shot_audio_arrays(track_shots)
        if sample_rate:
            rate = max(rate, int(sample_rate))
        per_track.append((track_shots, chunks, int(sample_rate or 0)))
    if not rate:
        return None, 0
    total_samples = max(1, int(round(float(total_seconds) * rate)))
    channels = 1
    for _, chunks, _sample_rate in per_track:
        for chunk in chunks:
            if chunk is not None:
                channels = max(channels, int(chunk.shape[0]))
    master = np.zeros((channels, total_samples), dtype=np.float32)
    for track_shots, chunks, sample_rate in per_track:
        if not sample_rate:
            continue
        for shot, chunk in zip(track_shots, chunks):
            if chunk is None or chunk.shape[1] < 1:
                continue
            if sample_rate != rate:
                length = max(1, int(round(chunk.shape[1] * rate / sample_rate)))
                positions = np.linspace(0, chunk.shape[1] - 1, length)
                chunk = np.stack([
                    np.interp(positions, np.arange(chunk.shape[1]), channel)
                    for channel in chunk
                ], axis=0)
            if chunk.shape[0] < channels:
                chunk = np.concatenate(
                    (chunk, np.repeat(chunk[-1:], channels - chunk.shape[0], axis=0)), axis=0,
                )
            start = max(0, int(round(float(shot.get("start") or 0.0) * rate)))
            end = min(total_samples, start + chunk.shape[1])
            if end > start:
                master[:, start:end] += chunk[:channels, :end - start]
    return np.clip(master, -1.0, 1.0), rate


def _export_multitrack(node_id, project, assets, settings, shots):
    """Composite video tracks and mix audio tracks into one MP4."""
    import av
    import numpy as np
    from fractions import Fraction
    from PIL import Image

    video_tracks, audio_tracks = _project_track_counts(project)
    transition_warning = _multitrack_transition_warning(project, settings)
    if transition_warning:
        print("[FilmAuteurStudio] multi-track export hard-cuts; timeline transitions apply to single-track exports only")
    first_path = _asset_path({"file": shots[0].get("segment")})
    with av.open(first_path) as probe:
        source_stream = probe.streams.video[0]
        width, height = int(source_stream.width or 0), int(source_stream.height or 0)
    if width < 1 or height < 1:
        raise RuntimeError("the first rendered shot has no decodable video frame size")
    width, height = width + (width % 2), height + (height % 2)
    fps = int(settings.get("fps") or project.get("fps") or 24)
    total_seconds = max(
        [float(shot.get("end") or 0.0) for shot in shots] or [0.0]
    )
    total_frames = max(1, int(round(total_seconds * fps)))
    directory, subfolder = _output_paths(node_id, "exports", project.get("project_path") or "")
    filename = "final_%s.mp4" % int(time.time() * 1000)
    output_path = os.path.join(directory, filename)
    audio_waveform, audio_rate = _mixed_track_audio(
        project, shots, audio_tracks, total_seconds,
    )
    _refresh_audio_waveform(assets, shots, prepared=(audio_waveform, audio_rate))
    container = av.open(output_path, mode="w")
    frame_count = 0
    audio_stream = None
    try:
        video_stream = container.add_stream("libx264", rate=Fraction(fps, 1))
        video_stream.width = width
        video_stream.height = height
        video_stream.pix_fmt = "yuv420p"
        video_stream.options = {"preset": "veryfast", "crf": "18"}
        if audio_waveform is not None and audio_rate:
            channels = min(2, int(audio_waveform.shape[0]))
            layout = "mono" if channels == 1 else "stereo"
            audio_stream = container.add_stream("aac", rate=audio_rate, layout=layout)

        def emit_frame(array):
            nonlocal frame_count
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(array), format="rgb24")
            frame.pts = frame_count
            frame_count += 1
            for packet in video_stream.encode(frame):
                container.mux(packet)

        streams = []
        for track_index in range(video_tracks):
            track_shots = [
                shot for shot in shots
                if _shot_track(shot, "video_track", video_tracks) == track_index
            ]
            streams.append(_track_picture_stream(track_shots, total_frames, fps, width, height))
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        for _frame_index in range(total_frames):
            canvas = None
            for stream in streams:
                array, active, shot = next(stream)
                if not active or shot is None:
                    continue
                # Each clip is graded on its own, then laid over everything
                # below it at its own opacity. The adjustment layer is not in
                # these streams: it grades the composite, above every track.
                canvas = _composite_clip(canvas, array, shot, _frame_index, fps)
            adjustment = adjustment_at(
                project, _frame_index / max(1.0, float(fps)),
            )
            if adjustment is not None and canvas is not None:
                canvas = _adjustment_frame(canvas, adjustment, _frame_index, fps)
            emit_frame(canvas if canvas is not None else blank)
        for packet in video_stream.encode():
            container.mux(packet)
        if frame_count < 1:
            raise RuntimeError("the rendered shots contain no video frames")
        if audio_stream is not None:
            channels = min(2, int(audio_waveform.shape[0]))
            layout = "mono" if channels == 1 else "stereo"
            pcm = np.clip(audio_waveform[:channels].T, -1.0, 1.0)
            pcm = (pcm * 32767.0).round().astype(np.int16)
            for offset in range(0, pcm.shape[0], 1024):
                chunk = pcm[offset:offset + 1024].reshape(1, -1)
                audio_frame = av.AudioFrame.from_ndarray(chunk, format="s16", layout=layout)
                audio_frame.sample_rate = audio_rate
                audio_frame.time_base = Fraction(1, audio_rate)
                audio_frame.pts = offset
                for packet in audio_stream.encode(audio_frame):
                    container.mux(packet)
            for packet in audio_stream.encode():
                container.mux(packet)
    except Exception:
        container.close()
        try:
            os.remove(output_path)
        except OSError:
            pass
        raise
    else:
        container.close()
    poster_name = "final_%s.jpg" % int(time.time() * 1000)
    try:
        poster_source = _asset_path({"file": shots[0].get("thumb")})
        if poster_source and os.path.isfile(poster_source):
            with Image.open(poster_source) as image:
                image.convert("RGB").save(os.path.join(directory, poster_name), "JPEG", quality=90)
        else:
            poster_name = ""
    except Exception:
        poster_name = ""
    video_record = _asset_record(directory, filename, subfolder)
    poster_record = _asset_record(directory, poster_name, subfolder) if poster_name else None
    asset = {
        "name": "Final film",
        "kind": "video",
        "url": poster_record["url"] if poster_record else video_record["url"],
        "video_url": video_record["url"],
        "file": video_record["file"],
        "frames": frame_count,
        "width": width,
        "height": height,
        "audio": audio_stream is not None,
    }
    if transition_warning:
        asset["warning"] = MULTITRACK_TRANSITION_WARNING
    assets["export"] = asset
    return asset


def _export_project(node_id, project, assets, settings):
    """Join every rendered shot, with its saved audio, into one MP4."""
    import av
    import numpy as np
    from fractions import Fraction
    from PIL import Image

    all_shots = project.get("shots") or []
    if not all_shots:
        raise RuntimeError("there are no shots to export")
    # A partial film is still exportable: one finished shot is enough. Shots
    # that have not rendered yet are left out instead of blocking the export.
    shots = [
        shot for shot in all_shots
        if shot.get("status") == "rendered"
        and _asset_exists({"file": shot.get("segment")})
    ]
    if not shots:
        raise RuntimeError("render at least one shot before exporting")
    if _multitrack_export(project) and _used_multitrack_export(project):
        return _export_multitrack(node_id, project, assets, settings, shots)
    first_path = _asset_path({"file": shots[0].get("segment")})
    with av.open(first_path) as probe:
        source_stream = probe.streams.video[0]
        width, height = int(source_stream.width or 0), int(source_stream.height or 0)
    if width < 1 or height < 1:
        raise RuntimeError("the first shot has no decodable video frame size")
    width, height = width + (width % 2), height + (height % 2)
    fps = int(settings.get("fps") or project.get("fps") or 24)
    directory, subfolder = _output_paths(node_id, "exports", project.get("project_path") or "")
    filename = "final_%s.mp4" % int(time.time() * 1000)
    output_path = os.path.join(directory, filename)
    container = av.open(output_path, mode="w")
    frame_count = 0
    adjustments = project.get("adjustments") or []
    # Effect transitions are per cut and live on the project. The H3
    # transition_mode is a separate shot-render setting and never changes the
    # export join. A dissolve or morph cut consumes one export overlap; a
    # dip-to-color stays inside each clip's own frames (the outgoing tail fades
    # to the dip colour and the incoming head fades back in), so the timeline
    # keeps its exact length.
    transition_modes = _timeline_transition_modes(project, shots)
    overlap_frames = max(1, round(fps * TRANSITION_SECONDS))
    overlaps = [
        overlap_frames
        if mode in ("cross dissolve", "morph cut")
        else 0
        for mode in transition_modes
    ]
    audio_waveform, audio_rate = _concat_shot_audio(
        shots, fps=fps, overlaps=overlaps,
    )
    # The lane follows the timeline, so its waveform keeps the empty space and
    # leaves out the export's dissolves; only the muxed audio is crossfaded.
    lane_audio = _concat_shot_audio(shots, fps=fps)
    _refresh_audio_waveform(assets, shots, prepared=lane_audio)
    audio_stream = None
    try:
        video_stream = container.add_stream("libx264", rate=Fraction(fps, 1))
        video_stream.width = width
        video_stream.height = height
        video_stream.pix_fmt = "yuv420p"
        video_stream.options = {"preset": "veryfast", "crf": "18"}
        if audio_waveform is not None and audio_rate:
            channels = min(2, int(audio_waveform.shape[0]))
            layout = "mono" if channels == 1 else "stereo"
            audio_stream = container.add_stream("aac", rate=audio_rate, layout=layout)

        def emit_frame(array):
            nonlocal frame_count
            # The adjustment layer sits above every video track, so it grades
            # whatever the joined timeline has composited to at this moment.
            if adjustments:
                adjustment = adjustment_at(
                    project, frame_count / max(1.0, float(fps)),
                )
                if adjustment is not None:
                    array = _adjustment_frame(array, adjustment, frame_count, fps)
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(array), format="rgb24")
            frame.pts = frame_count
            frame_count += 1
            for packet in video_stream.encode(frame):
                container.mux(packet)

        def source_frames(path):
            with av.open(path) as source:
                for frame in source.decode(video=0):
                    if frame.width != width or frame.height != height:
                        frame = frame.reformat(width=width, height=height, format="rgb24")
                    yield np.ascontiguousarray(frame.to_ndarray(format="rgb24"))

        def segment_frames(path, shot):
            opacity = shot_opacity(shot)
            for index, array in enumerate(_trimmed_segment_frames(source_frames(path), shot, fps)):
                array = _color_fx_frame(array, shot.get("color_fx"))
                array = _shot_effects_frame(array, shot.get("effects"), index, fps)
                if opacity < 0.999:
                    # A single-track export has nothing below the clip, so its
                    # opacity fades it toward the same black the gaps use.
                    array = _blend_frame(np.zeros_like(array), array, opacity)
                yield array

        def blend_frames(first, second, alpha):
            return (
                first.astype(np.float32) * (1.0 - alpha)
                + second.astype(np.float32) * alpha
            ).round().clip(0, 255).astype(np.uint8)

        # Gaps only: the effect transitions are per cut now.
        join_steps = _export_join_steps(shots, fps)
        blank = None
        dip_rgb = _dip_color(project)
        dip_color = np.empty((height, width, 3), dtype=np.uint8)
        dip_color[...] = dip_rgb

        def blank_frame():
            # Empty space on the timeline is black of exactly the same length.
            nonlocal blank
            if blank is None:
                blank = np.zeros((height, width, 3), dtype=np.uint8)
            return blank.copy()

        # Mixed transitions share one pass: each shot knows how it joins the
        # previous clip and how it hands frames to the next. A dissolve or
        # morph holds its tail back for an overlap; a dip fades its tail and
        # reads the next head, so the timeline length does not move.
        pending = []
        for index, shot in enumerate(shots):
            path = _asset_path({"file": shot.get("segment")})
            frames = segment_frames(path, shot)
            step = join_steps[index]
            mode_in = (
                transition_modes[index - 1]
                if index > 0 and step["gap_frames"] <= 0 else None
            )
            mode_out = (
                transition_modes[index]
                if index + 1 < len(shots)
                and join_steps[index + 1]["gap_frames"] <= 0 else None
            )
            if mode_in == "morph cut" and pending:
                # The two clips are frozen at the edges of the transition:
                # the first held tail frame on the left and the last incoming
                # head frame on the right. Every morph frame is between those
                # two pictures, not a dissolve of two frames half a second
                # apart, and one flow analysis serves the whole transition.
                head = []
                for _ in range(overlap_frames):
                    try:
                        head.append(next(frames))
                    except StopIteration:
                        break
                anchor = pending[0]
                pending = []
                if not head:
                    emit_frame(anchor)
                else:
                    # The monitor preview asks for this same series, so the
                    # frozen handles and every morph frame are shared.
                    for array in _morph_transition_frames(
                        anchor, head[-1], len(head),
                    ):
                        emit_frame(array)
            elif mode_in == "cross dissolve" and pending:
                head = []
                for _ in range(overlap_frames):
                    try:
                        head.append(next(frames))
                    except StopIteration:
                        break
                count = min(len(pending), len(head))
                for position in range(count):
                    alpha = (position + 1) / (count + 1)
                    emit_frame(blend_frames(
                        pending[position], head[position], alpha,
                    ))
                for array in pending[count:]:
                    emit_frame(array)
                for array in head[count:]:
                    emit_frame(array)
                pending = []
            else:
                # A held tail only crosses into a touching dissolve/morph.
                # Everything else is emitted as it is, then the empty space
                # before this clip is filled with black frames of its length.
                for array in pending:
                    emit_frame(array)
                pending = []
                for _ in range(step["gap_frames"]):
                    emit_frame(blank_frame())
                if mode_in == "dip to color":
                    head = []
                    for _ in range(overlap_frames):
                        try:
                            head.append(next(frames))
                        except StopIteration:
                            break
                    for position, array in enumerate(head):
                        alpha = position / max(1, len(head) - 1)
                        emit_frame(blend_frames(dip_color, array, alpha))
            if mode_out in ("cross dissolve", "morph cut"):
                # Both effects hold their outgoing tail for the overlap; the
                # next clip consumes its own head, so the film shortens by
                # exactly one transition. A morph uses the held edges rather
                # than blending corresponding tail/head frames.
                tail = []
                for array in frames:
                    tail.append(array)
                    if len(tail) > overlap_frames:
                        emit_frame(tail.pop(0))
                pending = tail
            elif mode_out == "dip to color":
                tail = []
                for array in frames:
                    tail.append(array)
                    if len(tail) > overlap_frames:
                        emit_frame(tail.pop(0))
                for position, array in enumerate(tail):
                    alpha = (position + 1) / max(1, len(tail))
                    emit_frame(blend_frames(array, dip_color, alpha))
                pending = []
            else:
                for array in frames:
                    emit_frame(array)
                pending = []
        for array in pending:
            emit_frame(array)
        for packet in video_stream.encode():
            container.mux(packet)
        if frame_count < 1:
            raise RuntimeError("the rendered shots contain no video frames")
        if audio_stream is not None:
            channels = min(2, int(audio_waveform.shape[0]))
            layout = "mono" if channels == 1 else "stereo"
            pcm = np.clip(audio_waveform[:channels].T, -1.0, 1.0)
            pcm = (pcm * 32767.0).round().astype(np.int16)
            for offset in range(0, pcm.shape[0], 1024):
                chunk = pcm[offset:offset + 1024].reshape(1, -1)
                audio_frame = av.AudioFrame.from_ndarray(chunk, format="s16", layout=layout)
                audio_frame.sample_rate = audio_rate
                audio_frame.time_base = Fraction(1, audio_rate)
                audio_frame.pts = offset
                for packet in audio_stream.encode(audio_frame):
                    container.mux(packet)
            for packet in audio_stream.encode():
                container.mux(packet)
    except Exception:
        container.close()
        try:
            os.remove(output_path)
        except OSError:
            pass
        raise
    else:
        container.close()
    poster_name = "final_%s.jpg" % int(time.time() * 1000)
    try:
        poster_source = _asset_path({"file": shots[0].get("thumb")})
        if poster_source and os.path.isfile(poster_source):
            with Image.open(poster_source) as image:
                image.convert("RGB").save(os.path.join(directory, poster_name), "JPEG", quality=90)
        else:
            poster_name = ""
    except Exception:
        poster_name = ""
    video_record = _asset_record(directory, filename, subfolder)
    poster_record = _asset_record(directory, poster_name, subfolder) if poster_name else None
    asset = {
        "name": "Final film",
        "kind": "video",
        "url": poster_record["url"] if poster_record else video_record["url"],
        "video_url": video_record["url"],
        "file": video_record["file"],
        "frames": frame_count,
        "width": width,
        "height": height,
        "audio": audio_stream is not None,
    }
    assets["export"] = asset
    return asset


#: What the locked take says. H3 renders speech from quoted dialogue inside its
#: soundscape, so the take needs one, and it has to finish well inside
#: VOICE_PASS_SECONDS: H3's delivery pace is not ours to set, and anything that
#: overruns is cut by the pass. A short, conversational line is both safer and a
#: better voice sample than a long recitation.
VOICE_SAMPLE_LINE = "Hey, good to finally meet you."
#: Bumped when the take's prompt shape changes, so an older take is not reused.
VOICE_PROMPT_VERSION = 5


def _voice_prompt(entry):
    """One spoken H3 take of a character: a portrait that says one line.

    A character's own prompt is a still portrait with ``overall_soundscape:
    quiet room tone``; H3 renders the soundscape it is given, so reusing that
    prompt asks for room tone and the audio stream comes back flat. The take is
    restated as quoted dialogue with the voice itself as the soundscape.

    The Screenwriter writes a ``Voice:`` line per character that describes the
    sound of that voice from the character's description. It is added to the
    soundscape, after the portrait's visible description and before the sample
    line, so the take is cast and not just spoken.
    """
    name = str(entry.get("name") or "the character").strip() or "the character"
    body = _prompt_reference_body(entry.get("prompt") or "")
    lines = []
    skip = False
    for line in body.splitlines():
        header = _PROMPT_SECTION_HEADER_RE.match(line)
        if header is not None:
            section = header.group(1).casefold()
            skip = section in {"overall_soundscape", "non_diegetic_music"}
            remainder = line[header.end():].strip()
            if not skip and remainder:
                lines.append(remainder)
            continue
        if not skip:
            lines.append(line)
    description = "\n".join(lines).strip()
    voice = " ".join(str(entry.get("voice") or "").split()).strip().rstrip(".")
    voice = voice.replace("\"", "")
    spoken = (
        "Medium close-up of %s facing the camera, talking to a friend just off "
        "lens in a relaxed, natural way, lips moving with the words: \"%s\""
        % (name, VOICE_SAMPLE_LINE)
    )
    # The soundscape is the audio channel: it has to contain the words that are
    # heard. A take whose soundscape only describes a voice, or mentions room
    # tone, is asked for a quiet room and the audio stream comes back silent --
    # a latent that never changes from frame to frame, which decodes to a flat
    # band no matter how it is scaled.
    if voice:
        delivery = (
            "%s speaks in their own voice, close and clearly audible: %s. "
            "The delivery is warm and conversational at an easy pace, with the "
            "natural intonation, breaths and small hesitations of real speech: "
            "\"%s\"" % (name, voice, VOICE_SAMPLE_LINE)
        )
    else:
        delivery = (
            "%s speaks in their own voice, close and clearly audible, in a warm, "
            "conversational delivery at an easy pace, with the natural "
            "intonation, breaths and small hesitations of real speech: \"%s\""
            % (name, VOICE_SAMPLE_LINE)
        )
    return "\n\n".join((
        "integrated_multimodal_description: [Shot 1] "
        + ("%s\n%s" % (description, spoken) if description else spoken),
        "overall_soundscape: " + delivery,
        "non_diegetic_music: N/A",
    ))


def _voice_signature(entry, seed, steps, sampler_name, scheduler, attempt=0):
    # VOICE_PEAK is in the hash so a voice written before the clip was
    # normalized is regenerated instead of reused at its old level.
    return _hash_text("voice|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s" % (
        entry.get("name"), entry.get("prompt"), entry.get("voice"),
        int(seed), int(steps),
        sampler_name, scheduler, VOICE_REFERENCE_SECONDS, VOICE_PASS_SECONDS,
        VOICE_PEAK, VOICE_AUDIBILITY_FLOOR, VOICE_PROMPT_VERSION, int(attempt),
    ))


def _voice_latent_audit(sampled, initial=None):
    """Statistics and CPU copies of one voice pass's sampled AV latent.

    ``initial_audio_abs_max`` is the latent the pass started from: H3's empty AV
    latent is all zeros, so if the sampled audio stream is still zeros the
    sampler never denoised it.
    """
    samples = sampled.get("samples") if isinstance(sampled, dict) else sampled
    if samples is None or not hasattr(samples, "unbind"):
        return {}
    try:
        streams = samples.unbind()
    except Exception:
        return {}
    if len(streams) < 2:
        return {}
    video, audio = streams[0], streams[-1]
    audit = {
        "video": video.detach().to("cpu"),
        "audio": audio.detach().to("cpu"),
        "audio_abs_max": round(float(audio.abs().max()), 6),
        "audio_std": round(float(audio.std()), 6),
        "audio_shape": "x".join(str(int(value)) for value in audio.shape),
        "audio_time_corr": _audio_latent_time_correlation(audio),
        # The video stream is [B, 24, T, H, W]: if it moves while the audio is
        # a constant, the pass rendered video and chose silence; if both are
        # constant, nothing in the pass was denoised.
        "video_time_corr": _frame_axis_correlation(video, 2),
    }
    initial_samples = initial.get("samples") if isinstance(initial, dict) else initial
    if initial_samples is not None and hasattr(initial_samples, "unbind"):
        try:
            initial_audio = initial_samples.unbind()[-1]
            audit["initial_audio_abs_max"] = round(float(initial_audio.abs().max()), 6)
        except Exception:
            pass
    return audit


def _dump_voice_latent(node_id, audit, index, name, project_path=""):
    """Save one failed voice pass's AV latent so its audio stream can be checked."""
    if not isinstance(audit, dict) or "audio" not in audit:
        return ""
    try:
        import torch

        directory, _subfolder = _output_paths(node_id, "voice_debug", project_path)
        path = os.path.join(
            directory, "%02d_%s_latent.pt" % (int(index), _safe_component(name, "voice")),
        )
        torch.save(
            {
                "video": audit.get("video"),
                "audio": audit.get("audio"),
                "audio_abs_max": audit.get("audio_abs_max"),
                "audio_std": audit.get("audio_std"),
                "audio_shape": audit.get("audio_shape"),
                "audio_time_corr": audit.get("audio_time_corr"),
                "video_time_corr": audit.get("video_time_corr"),
                "initial_audio_abs_max": audit.get("initial_audio_abs_max"),
            },
            path,
        )
    except Exception as error:
        print("[FilmAuteurStudio] could not dump the voice latent: %s" % error)
        return ""
    print(
        "[FilmAuteurStudio] voice latent dump: %s (audio latent %s %s -> %s max, "
        "std %s, audio corr %s, video corr %s)"
        % (path, audit.get("audio_shape"), audit.get("initial_audio_abs_max"),
           audit.get("audio_abs_max"), audit.get("audio_std"),
           audit.get("audio_time_corr"), audit.get("video_time_corr"))
    )
    return path


def _run_voice_pass(*, model, clip, vae, audio_vae, prompt, seed, steps,
                    sampler_name, scheduler, refs=None,
                    ref_image_size="mixed", ref_alpha="white", label="",
                    pass_seconds=None):
    """One H3 AV pass used only to extract a locked character voice.

    The pass must run at a trained clip length, not at the 2 seconds the
    reference keeps: at 56 frames H3 sits far outside its 124-362 frame range
    and the audio stream carries no speech to lock.

    ``pass_seconds`` is the clip length to sample; a take that runs out of time
    before the end of the line is re-rendered at a longer one.
    """
    from .nodes_film import H3FilmEngine
    pass_seconds = float(pass_seconds or VOICE_PASS_SECONDS)
    ref_alpha = _safe_reference_alpha(ref_alpha)
    ref_token_short_edge = _reference_token_short_edge(refs)
    ref_count = 0
    try:
        ref_count = int(refs.shape[0])
    except Exception:
        ref_count = 1 if refs is not None else 0
    # Printed in the same shape as H3FilmEngine's per-shot line so the voice
    # take can be compared with a shot pass that produced audible audio.
    try:
        from .nodes_film import _automatic_window_frames
    except ImportError:
        # A test stub of nodes_film may expose only the node itself.
        _automatic_window_frames = None
    active_window = (
        _automatic_window_frames(pass_seconds, 22)
        if _automatic_window_frames is not None else 39
    )
    print(
        "[FilmAuteurStudio] voice pass %s: %.2fs, window_frames=%d overlap=%d "
        "(automatic, sliding off), mode=%s, refs=%d image(s), audio refs=0, beats=none"
        % (label or "voice", pass_seconds, int(active_window), 22,
           "reference" if refs is not None else "text", ref_count)
    )
    result = H3FilmEngine.execute(
        model=model, clip=clip, vae=vae, audio_vae=audio_vae,
        prompt=prompt,
        aspect_ratio=VOICE_REFERENCE_ASPECT,
        megapixels=VOICE_REFERENCE_MEGAPIXELS,
        length_seconds=pass_seconds,
        seed=int(seed), steps=int(steps),
        sampler_name=sampler_name, scheduler=scheduler,
        denoise=1.0,
        window_frames=39, overlap_frames=22,
        window_frames_mode="automatic", sliding_windows=False,
        output_mode="video",
        mode="reference" if refs is not None else "text",
        keyframes=None,
        ref_image_size=ref_image_size,
        ref_alpha=ref_alpha,
        ref_token_short_edge=ref_token_short_edge,
        ref_image_batch=refs,
        ref_videos=None, ref_video_audios=None, ref_audios=None,
        story_beats="", shot_lengths=None,
        transition_prompt="", transition_mode="auto",
        enforce_cuts=False, cross_shot_context=False,
        cross_shot_context_frames=22, voice_continuity=False,
        audio_drive=False, drive_audio=None,
    )
    sampled = result.args[1]
    if not sampled:
        raise RuntimeError("the AI voice pass returned no H3 AV latent")
    initial = result.args[2][0] if len(result.args) > 2 and result.args[2] else None
    audit = _voice_latent_audit(sampled[0], initial)
    audio = _decode_audio_latent(audio_vae, sampled[0], label=label or "voice")
    if audio is None:
        raise RuntimeError("the AI voice pass returned no decodable audio")
    if "initial_audio_abs_max" in audit:
        audio["latent_initial_abs_max"] = audit["initial_audio_abs_max"]
    return audio, audit


def _copy_voice_fields(asset, old):
    for field in VOICE_ASSET_FIELDS:
        if field in old:
            asset[field] = old[field]
        else:
            asset.pop(field, None)


def _ensure_character_voice(*, node_id, asset, old, entry, index, seed, steps,
                           sampler_name, scheduler, model, clip, vae, audio_vae, refs,
                           refs_asset=None, force=False, attempt=None,
                           created_files=None, project_path=""):
    """Keep a selected voice reference, generating and locking it with H3 if needed."""
    old = old if isinstance(old, dict) else {}
    choice = str(old.get("audio_ref") or "none")
    asset["audio_ref"] = choice
    if choice != CHARACTER_AUDIO_AI:
        if choice == "none":
            # No reference means no locked clip: the player and the WAV go too.
            _discard_character_voice(asset, old, asset)
        return
    attempt = int(old.get("voice_attempt", 0) or 0) if attempt is None else int(attempt)
    voice_seed = seed + 5000 + index + attempt * 104729
    voice_hash = "%s_%s" % (
        _voice_signature(entry, voice_seed, steps, sampler_name, scheduler, attempt),
        _hash_text(project_path),
    )
    old_file = str(old.get("voice_file") or "")
    if not force and old.get("voice_hash") == voice_hash and old_file and _asset_exists({"file": old_file}):
        _copy_voice_fields(asset, old)
        if "voice_attempt" in old:
            asset["voice_attempt"] = old["voice_attempt"]
        print("[FilmAuteurStudio] character voice: reuse %s" % entry["name"])
        return
    asset["voice_attempt"] = attempt
    prompt = _voice_prompt(entry)
    # Keep this WAV attempt local: a failed voice must not leave a partial file,
    # overwrite the previous voice, or consume the whole-run cleanup tracker.
    voice_files = _AssetFileTracker()
    # A standalone voice run, and the voice half of a full reference run, both
    # belong to this character's card, so name it for the editor's bar.
    _publish_asset_progress(node_id, {
        "key": "character_list",
        "name": entry["name"],
        "index": index,
        "total": 0,
    })
    try:
        print("[FilmAuteurStudio] character voice: generate %s" % entry["name"])
        if refs is None and refs_asset is not None:
            # A reused reference still owns this voice: load its picture only
            # now, so a take that is already current never decodes a sheet.
            refs = _load_asset_tensor(refs_asset)
        takes = []
        for pass_seconds in (VOICE_PASS_SECONDS, VOICE_EXTENDED_PASS_SECONDS):
            audio, audit = _run_voice_pass(
                model=model, clip=clip, vae=vae, audio_vae=audio_vae,
                prompt=prompt, seed=voice_seed, steps=steps,
                sampler_name=sampler_name, scheduler=scheduler, refs=refs,
                label="voice %s" % entry["name"],
                pass_seconds=pass_seconds,
            )
            try:
                audio, voice_info = _normalize_voice(
                    audio, limit_seconds=pass_seconds,
                )
            except Exception:
                # A silent take is a sampler/decode question, so keep its AV latent.
                _dump_voice_latent(node_id, audit, index, entry["name"], project_path)
                raise
            takes.append((float(pass_seconds), audio, voice_info))
            if not voice_info.get("clipped"):
                break
            if pass_seconds < VOICE_EXTENDED_PASS_SECONDS:
                print(
                    "[FilmAuteurStudio] character voice %s: the take is still speaking "
                    "at the end of its %.2fs pass; re-rendering once at %.2fs"
                    % (entry["name"], float(pass_seconds),
                       float(VOICE_EXTENDED_PASS_SECONDS))
                )
        # Keep the take that finishes before the end of its clip. If even the
        # longest pass runs out mid-sentence, the longest take holds the most of
        # it and the line itself is the thing to shorten.
        pass_seconds, audio, voice_info = next(
            (take for take in takes if not take[2].get("clipped")), takes[-1],
        )
        if voice_info.get("clipped"):
            print(
                "[FilmAuteurStudio] character voice %s: still speaking at the end of "
                "a %.2fs pass (H3's trained maximum), so this reference may end "
                "mid-sentence; shorten VOICE_SAMPLE_LINE to fix it"
                % (entry["name"], float(pass_seconds))
            )
        print(
            "[FilmAuteurStudio] character voice %s: pass %.2fs (peak %.3f, offset %.3f, "
            "latent %.3f) -> reference %.2fs at %d Hz, peak %.2f"
            % (
                entry["name"], voice_info["pass_seconds"], voice_info["peak"],
                voice_info["offset"], voice_info["latent_abs_max"],
                voice_info["reference_seconds"], audio["sample_rate"], VOICE_PEAK,
            )
        )
        voice_asset = _save_audio_asset(
            node_id, audio, "character_audio", index, entry["name"],
            created_files=voice_files, project_path=project_path,
        )
        if created_files is not None:
            created_files.absorb(voice_files)
        asset["voice_file"] = voice_asset["file"]
        asset["voice_url"] = voice_asset["url"]
        asset["voice_hash"] = voice_hash
        asset["voice_asset"] = voice_asset
        asset.pop("voice_error", None)
        voice_files.discard()
    except Exception as error:
        voice_files.rollback()
        _copy_voice_fields(asset, old)
        asset["voice_error"] = str(error)
        print("[FilmAuteurStudio] character voice %s failed: %s" % (entry["name"], error))
    except BaseException:
        voice_files.rollback()
        raise
    finally:
        _publish_asset_progress(node_id, None)


def _regenerate_character_voice(*, node_id, project, values, assets, target,
                                model, clip, vae, audio_vae, seed, steps,
                                sampler_name, scheduler):
    """Regenerate one character's AI voice without touching its reference image."""
    target = str(target or "").strip()
    if not target:
        raise ValueError("choose a character before regenerating its voice")
    entries = _list_entries(values.get("character_list"))
    entry = next(
        (item for item in entries
         if item["name"] == target or target in _entry_legacy_names(item)),
        None,
    )
    if entry is None:
        raise ValueError("character not found in character_list: %s" % target)
    characters = assets.get("character_list")
    if not isinstance(characters, list):
        raise ValueError("no generated character references to regenerate a voice from")
    names = [target, entry["name"], *_entry_legacy_names(entry)]
    index = next(
        (position for position, asset in enumerate(characters, 1)
         if isinstance(asset, dict) and asset.get("name") in names),
        None,
    )
    if index is None:
        raise ValueError("reference image is missing for character: %s" % target)
    asset = characters[index - 1]
    asset["name"] = entry["name"]
    if str(asset.get("audio_ref") or "none") != CHARACTER_AUDIO_AI:
        raise ValueError("select the AI voice for %s before regenerating it" % target)
    refs = _load_asset_tensor(asset)
    old_attempt = int(asset.get("voice_attempt", 0) or 0)
    asset.pop("voice_error", None)
    try:
        _ensure_character_voice(
            node_id=node_id, asset=asset, old=asset, entry=entry, index=index,
            seed=seed, steps=steps, sampler_name=sampler_name, scheduler=scheduler,
            model=model, clip=clip, vae=vae, audio_vae=audio_vae, refs=refs,
            force=True, attempt=old_attempt + 1,
            project_path=project.get("project_path") or "",
        )
    finally:
        refs = None
        _release_generation_memory()
    project["assets"] = assets
    _publish_project(node_id, project)
    _publish_references(
        node_id, values, assets=assets,
        project_root=project.get("project_path") or "",
        prompt_links=True,
    )
    if asset.get("voice_error"):
        print("[FilmAuteurStudio] character voice %s was not regenerated: %s"
              % (target, asset["voice_error"]))
    else:
        print("[FilmAuteurStudio] character voice regenerated: %s" % target)
    return asset


#: How far one instruction edit may move a generated still. The edit always
#: runs at full strength, because a lower value does not change the picture.
#: So there is no control for it and no per-card value to keep.
ASSET_EDIT_STRENGTH = 1.0
ASSET_EDIT_MAX_INSTRUCTION = 300


def _asset_edit_request(target):
    """The pencil's action target as a clean request, or a message to the user.

    The card sends one JSON object in ``ui_action`` because the instruction is
    free text: a colon-separated string would split on the user's own colons.
    """
    text = str(target or "").strip()
    if not text:
        raise ValueError("type an instruction for the edit")
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        raise ValueError("the asset edit request is not valid JSON")
    if not isinstance(data, dict):
        raise ValueError("the asset edit request is not valid JSON")
    key = str(data.get("key") or "").strip()
    if key not in ("character_list", "prop_list"):
        raise ValueError("choose a character or prop image to edit")
    name = " ".join(str(data.get("name") or "").split())
    if not name:
        raise ValueError("choose an asset to edit")
    instruction = " ".join(str(data.get("instruction") or "").split())
    if not instruction:
        raise ValueError("type an instruction for the edit")
    if len(instruction) > ASSET_EDIT_MAX_INSTRUCTION:
        raise ValueError(
            "keep the edit instruction under %d characters"
            % ASSET_EDIT_MAX_INSTRUCTION
        )
    # A strength field from an older client is ignored: the edit is always
    # full, because a lower strength does not change the picture.
    return {"key": key, "name": name, "instruction": instruction}


#: The words an edit keeps, per card kind. H3 Image reads a reference-aware
#: description of the finished picture, not a bare command: its docs say to
#: name each thing with <Subject N>, state what stays, then describe only the
#: change. A bare "Edit <Picture 1>: ..." leaves the card loosely cited and
#: the full render drifts away from the instruction.
ASSET_EDIT_CHARACTER_KEEPS = (
    "identity, face, hair, skin tone, body shape, costume and colours"
)
ASSET_EDIT_PROP_KEEPS = (
    "shape, proportions, material, colours, wear and markings"
)


def _asset_edit_layout_phrase(character):
    """The card layout an edit keeps: a character card is a four-panel sheet."""
    if not character:
        return ""
    return (
        "The picture is a four-panel character reference sheet divided by "
        "three vertical bars. Keep the four panels, their left-to-right "
        "order, the plain backdrop and the full-body framing, and show the "
        "change in every panel where it is visible."
    )


def _asset_edit_description(entry, limit=320):
    """The visible facts a card's own list entry states about its subject.

    The reference-only sentences describe the sheet, the backdrop and the
    camera, not the subject, so they are dropped; the edit prompt adds its own
    layout clause instead. The rest is kept short, because it only has to
    single the subject out next to <Picture 1>.
    """
    text = str((entry or {}).get("prompt") or "")
    text = text.split("overall_soundscape:")[0]
    text = text.split("non_diegetic_music:")[0]
    text = re.sub(r"^\s*[A-Za-z_]+:\s*", "", text)
    # The writer's shot marker and its one-word coverage are framing, not a
    # fact about the subject.
    text = re.sub(r"\[\s*Shot\s+\d+\s*\]", " ", text)
    text = " ".join(text.split())
    if not text:
        return ""
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if len(sentence.split()) < 3:
            continue
        if _STORYBOARD_REFERENCE_ONLY_RE.search(sentence):
            continue
        kept.append(sentence)
        if len(" ".join(kept)) >= limit:
            break
    summary = " ".join(kept).strip()
    if len(summary) > limit:
        summary = summary[:limit].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
    return summary


def _asset_edit_prompt(instruction, description="", character=False):
    """The prompt of one instruction edit, in the shape H3 Image reads best.

    The edit template's prompt expander writes a reference-aware description
    of the finished target: each subject defined from its <Picture N>, the
    target stated, then what is preserved and what changes. This build has no
    expander model, so the same shape is written here by hand; the docs say a
    short instruction alone is enough only while the expander is on.
    """
    text = " ".join(str(instruction or "").split()).rstrip(".!? ")
    detail = " ".join(str(description or "").split()).rstrip(" .")
    kind = "character" if character else "prop"
    definition = "The %s in <Picture 1> is <Subject 1>" % kind
    if detail:
        definition = "%s: %s" % (definition, detail)
    keeps = ASSET_EDIT_CHARACTER_KEEPS if character else ASSET_EDIT_PROP_KEEPS
    parts = [
        definition + ".",
        "The target image is the same picture as <Picture 1>, with one "
        "change: %s." % text,
        "<Subject 1> is partially preserved; its %s stay as they are, while "
        "the change above is made." % keeps,
    ]
    layout = _asset_edit_layout_phrase(character)
    if layout:
        parts.append(layout)
    # The installed MiniMax H3 Image node has no reference weight, and a
    # weaker wording does not change the picture, so the caption always asks
    # for a full change.
    parts.append(
        "Make the change strong and clearly visible. <Subject 1> may "
        "change pose, expression, lighting and background to show it, "
        "and keeps the same identity."
    )
    return " ".join(parts)


def _asset_card_for_edit(values, assets, key, name):
    """The saved card a name points at, its 1-based index and its list entry."""
    entries = _list_entries(values.get(key))
    matches = [
        entry for entry in entries
        if entry["name"] == name or name in _entry_legacy_names(entry)
    ]
    if not matches:
        raise ValueError("%s not found in %s" % (name, key))
    identity = _entry_asset_identity(key, matches[0])
    asset = next(
        (
            item for item in (assets.get(key) or [])
            if isinstance(item, dict) and _asset_identity(key, item) == identity
        ),
        None,
    )
    if asset is None or not _asset_exists(asset):
        raise ValueError("%s has no generated image to edit" % name)
    return asset, entries.index(matches[0]) + 1, matches[0]


def _asset_revert_request(target):
    """The Revert control's target: the same JSON object without an instruction."""
    text = str(target or "").strip()
    if not text:
        raise ValueError("choose an asset to revert")
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        raise ValueError("the asset revert request is not valid JSON")
    if not isinstance(data, dict):
        raise ValueError("the asset revert request is not valid JSON")
    key = str(data.get("key") or "").strip()
    if key not in ("character_list", "prop_list"):
        raise ValueError("choose a character or prop image to revert")
    name = " ".join(str(data.get("name") or "").split())
    if not name:
        raise ValueError("choose an asset to revert")
    return {"key": key, "name": name}


def _next_edit_filename(directory, index, name, serial):
    """A fresh file name for one edit: the card's current picture is untouched."""
    stem = "%02d_%s" % (int(index), _safe_component(name, "asset"))
    serial = max(1, int(serial or 1))
    while True:
        filename = "%s~edit%d.png" % (stem, serial)
        if not os.path.exists(os.path.join(directory, filename)):
            return filename
        serial += 1


def _previous_picture_label(asset, history):
    """What the picture a new edit pushes is, in words the card can show.

    The first edit pushes the original picture. A later edit pushes the result
    of the edit before it, so the instruction that made it is the name the
    Revert confirmation uses.
    """
    if not history:
        return "original picture"
    instruction = " ".join(str(asset.get("edit_instruction") or "").split())
    if instruction:
        return "picture from “%s”" % instruction
    return "previous edited picture"


#: How many previous pictures one card keeps. The first is always the
#: original; the latest edits follow it, so Revert can walk back.
EDIT_HISTORY_LIMIT = 12
#: Files an edit writes: `<stem>~edit<N>.png` and its thumbnail. Only these
#: names are removed by the cleanup, never an original or a loaded picture.
#: `~` never appears in a generated name (``_safe_component`` allows only
#: letters, digits, ``-`` and ``_``), so a card called "edit1" cannot be
#: mistaken for an edit file by the cleanup.
_EDIT_FILE_RE = re.compile(r"^.+~edit\d+(?:_thumb)?\.(?:png|jpg)$", re.IGNORECASE)


def _trim_edit_history(history):
    """The history a card keeps, and the old entries a trim drops."""
    entries = [entry for entry in (history or []) if isinstance(entry, dict)]
    if len(entries) <= EDIT_HISTORY_LIMIT:
        return entries, []
    keep_recent = EDIT_HISTORY_LIMIT - 1
    return (
        entries[:1] + entries[-keep_recent:],
        entries[1:-keep_recent],
    )


def _edit_picture_paths(entry):
    """The absolute picture and thumbnail paths one history record names."""
    if not isinstance(entry, dict):
        return []
    paths = []
    for field in ("file", "thumb_file"):
        path = _asset_path({"file": entry.get(field) or ""})
        if path:
            paths.append(os.path.abspath(path))
    return paths


def _delete_edit_pictures(entries, keep=()):
    """Delete edit pictures that no card field or remaining history names."""
    kept = {os.path.abspath(path) for path in keep if path}
    seen = set()
    removed = 0
    for entry in entries or ():
        for path in _edit_picture_paths(entry):
            if path in kept or path in seen:
                continue
            seen.add(path)
            if not _EDIT_FILE_RE.match(os.path.basename(path)):
                continue
            try:
                if os.path.isfile(path):
                    os.remove(path)
                    removed += 1
            except OSError as error:
                print(
                    "[FilmAuteurStudio] could not remove trimmed edit "
                    "picture %s: %s" % (path, error)
                )
    return removed


def _remove_edit_pictures(directory):
    """Delete every edit picture in one folder; Reset uses this on its set.

    Reset takes the whole set, so a folder scan is what catches every file a
    revert or an older build could leave behind. The edit name is the marker,
    and a non-edit file is never touched.
    """
    removed = 0
    try:
        names = os.listdir(directory)
    except OSError:
        return 0
    for name in names:
        if not _EDIT_FILE_RE.match(name):
            continue
        path = os.path.join(directory, name)
        try:
            if os.path.isfile(path):
                os.remove(path)
                removed += 1
        except OSError as error:
            print(
                "[FilmAuteurStudio] could not remove edit picture %s: %s"
                % (path, error)
            )
    return removed


def _restore_previous_edit(asset):
    """Point a card at its previous picture; False when none is left.

    An edit writes a new file and pushes the old record, so restoring is a
    change of fields, not a copy: the old picture was never overwritten.
    """
    if not isinstance(asset, dict):
        return False
    history = [
        entry for entry in (asset.get("edit_history") or [])
        if isinstance(entry, dict)
    ]
    previous = None
    while history:
        candidate = history.pop()
        if _asset_exists(candidate):
            previous = candidate
            break
    if previous is None:
        asset.pop("edit_history", None)
        return False
    for field in ("url", "file", "width", "height", "thumb", "thumb_file"):
        if field in previous:
            asset[field] = previous[field]
    # Older projects stored a per-edit strength; the edit is now always full.
    asset.pop("edit_strength", None)
    instruction = " ".join(str(previous.get("instruction") or "").split())
    if instruction:
        asset["edit_instruction"] = instruction
    else:
        asset.pop("edit_instruction", None)
    # A revert changes the picture too, so dependent storyboards and shots
    # must rebuild from the restored one.
    asset["edit_revision"] = int(asset.get("edit_revision") or 0) + 1
    if history:
        asset["edit_history"] = history
    else:
        for field in ("edit_history", "edit_instruction", "edit_count"):
            asset.pop(field, None)
    return True


def _edit_asset(*, node_id, project, values, assets, target, model,
                image_model=None, clip, vae=None, image_vae=None, settings=None):
    """Redraw one generated character or prop still from itself and a sentence.

    The card's own picture is <Picture 1> in the same H3 Image pass that draws
    a still, so the model starts from the card and changes what the instruction
    names. The edit always runs at full strength, because a lower value does
    not change the picture; there is no pixel blend and no upscale pass. The edit
    renders at the card's own size, so it comes back the same shape with no
    pad, and samples with the edit template's euler sampler. The saved file
    becomes the card's picture and the old file is kept for Revert, while the
    card's cache key, seed and prompt fields stay as they were, so a later
    Generate pass keeps the edit instead of rebuilding the asset from its list
    entry.
    """
    request = _asset_edit_request(target)
    key, name = request["key"], request["name"]
    asset, index, entry = _asset_card_for_edit(values, assets, key, name)
    image_model = model if image_model is None else image_model
    image_vae = vae if image_vae is None else image_vae
    missing = [
        name for name, value in (
            ("image_model", image_model), ("clip", clip),
            ("image_vae", image_vae),
        ) if value is None
    ]
    if missing:
        raise ValueError(
            "editing a generated asset needs " + ", ".join(missing)
            + " connected to the node"
        )
    source = _load_asset_tensor(asset)
    # A custom uploaded card can be any picture, so it is not promised to be a
    # four-panel sheet and gets no layout clause.
    character = key == "character_list" and not asset.get("custom")
    prompt = _asset_edit_prompt(
        request["instruction"],
        description=_asset_edit_description(entry), character=character,
    )
    edit_settings = dict(settings if isinstance(settings, dict) else {})
    height, width = int(source.shape[1]), int(source.shape[2])
    print(
        "[FilmAuteurStudio] editing %s %s: %s"
        % ("character" if key == "character_list" else "prop", name,
           request["instruction"])
    )
    print("[FilmAuteurStudio] H3 edit prompt: %s" % prompt)
    # Use the same H3 Image path as a character or prop still: the card is
    # <Picture 1>, the caption says what stays and what changes, and the
    # model builds a new still with the card as its base, and the caption asks
    # for a full change. There is no reference weight and no blend of two
    # finished pictures. The card's own size keeps the picture's shape, and
    # euler is the sampler the shipped image-edit template uses.
    edited = _run_h3_image_pass(
        model=image_model, clip=clip, vae=image_vae,
        prompt=prompt, refs=source, seed=secrets.randbits(63),
        settings=edit_settings,
        aspect_ratio=REFERENCE_IMAGE_ASPECT,
        size=(width, height),
        sampler_name=H3_IMAGE_EDIT_SAMPLER,
        dlss=False,
    )
    # The new picture is written beside the card's current one, never over
    # it: the old file stays on disk and Revert can point the card back.
    previous = {
        field: asset.get(field)
        for field in ("url", "file", "width", "height", "thumb", "thumb_file")
        if field in asset
    }
    history = [
        entry for entry in (asset.get("edit_history") or [])
        if isinstance(entry, dict)
    ]
    previous["label"] = _previous_picture_label(asset, history)
    # The instruction that made this picture travels with it, so a revert can
    # put both the picture and its own name back before another edit runs.
    previous["instruction"] = str(asset.get("edit_instruction") or "")
    history.append(previous)
    # Keep the first picture (the generated original) and the recent edits,
    # so a long chain cannot grow the project file without a bound.
    history, dropped = _trim_edit_history(history)
    serial = int(asset.get("edit_count") or 0) + 1
    directory, _subfolder = _output_paths(
        node_id, key, project.get("project_path") or "",
    )
    saved = _save_image_asset(
        node_id, edited, key, index, name,
        project_path=project.get("project_path") or "",
        filename=_next_edit_filename(directory, index, name, serial),
    )
    for field in ("url", "file", "width", "height", "thumb", "thumb_file"):
        if field in saved:
            asset[field] = saved[field]
    asset["edit_history"] = history
    if dropped:
        # A trimmed entry is no longer on the card, so its files are garbage.
        kept_paths = _edit_picture_paths({
            "file": asset.get("file"),
            "thumb_file": asset.get("thumb_file"),
        })
        for entry in history:
            kept_paths.extend(_edit_picture_paths(entry))
        removed = _delete_edit_pictures(dropped, keep=kept_paths)
        if removed:
            print(
                "[FilmAuteurStudio] removed %d trimmed edit picture(s)"
                % removed
            )
    asset["edit_instruction"] = request["instruction"]
    # Older projects stored a per-edit strength; the edit is now always full.
    asset.pop("edit_strength", None)
    asset["edit_count"] = serial
    # Dependent storyboards and shots keep their cache keys otherwise, and
    # would stay on the picture this edit replaced.
    asset["edit_revision"] = int(asset.get("edit_revision") or 0) + 1
    project["assets"] = assets
    print(
        "[FilmAuteurStudio] %s edited: %s (%d edit%s)"
        % (name, asset.get("file") or "", serial,
           "" if serial == 1 else "s")
    )
    return asset


def _revert_asset(*, project, values, assets, target):
    """Put one edited character or prop card back on its previous picture."""
    request = _asset_revert_request(target)
    asset, _index, _entry = _asset_card_for_edit(
        values, assets, request["key"], request["name"],
    )
    # The picture the revert replaces is not kept as a redo state, so remove
    # its file rather than leaving it unreferenced in the project folder.
    replaced = {
        "file": asset.get("file"),
        "thumb_file": asset.get("thumb_file"),
    }
    if not _restore_previous_edit(asset):
        raise ValueError(
            "%s has no earlier picture to restore" % request["name"]
        )
    kept = _edit_picture_paths({
        "file": asset.get("file"),
        "thumb_file": asset.get("thumb_file"),
    })
    for entry in asset.get("edit_history") or []:
        kept.extend(_edit_picture_paths(entry))
    removed = _delete_edit_pictures([replaced], keep=kept)
    if removed:
        print(
            "[FilmAuteurStudio] removed %d reverted edit picture(s)"
            % removed
        )
    project["assets"] = assets
    print(
        "[FilmAuteurStudio] %s restored to its previous picture: %s"
        % (request["name"], asset.get("file") or "")
    )
    return asset


def _regenerate_asset(*, node_id, project, values, assets, target, model,
                      image_model=None, location_model=None, clip, vae, audio_vae,
                      image_vae=None, seed, steps, sampler_name, scheduler,
                      aspect_ratio, megapixels, settings=None):
    """Rebuild one generated still (or location reference) with a new seed.

    ``target`` is ``<asset_key>:<name>``; storyboards use their shot id as the
    name. A location plate adds its hour as ``<name>@<hour>`` so the same place
    at another hour is left alone. Every other asset in the set is reused from
    the cache.
    """
    key, _separator, target_text = str(target or "").partition(":")
    key, target_text = key.strip(), target_text.strip()
    name, at, hour_text = target_text.rpartition("@")
    target_hour = _normalise_time_of_day(hour_text) if at else ""
    name = name.strip() if target_hour else target_text
    if key not in ("character_list", "prop_list", "location_list", "storyboards"):
        raise ValueError("choose a reference image or storyboard keyframe to regenerate")
    if not name:
        raise ValueError("choose an asset to regenerate")
    if key == "storyboards":
        shot = next(
            (item for item in (project.get("shots") or [])
             if isinstance(item, dict) and item.get("id") == name),
            None,
        )
        if shot is None:
            raise ValueError("storyboard shot not found: %s" % name)
    elif key == "location_list":
        shots = [
            shot for shot in (project.get("shots") or [])
            if isinstance(shot, dict)
        ]
        entries = _location_plate_entries(
            _list_entries(values.get(key)), shots,
            _storyboard_scene_times(shots),
        )
        matches = [
            entry for entry in entries
            if entry["name"] == name or name in _entry_legacy_names(entry)
        ]
        if target_hour:
            matches = [
                entry for entry in matches
                if _reference_time_of_day(entry) == target_hour
            ]
        else:
            hours = {
                _reference_time_of_day(entry) for entry in matches
            }
            hours.discard("")
            if len(hours) > 1:
                raise ValueError(
                    "%s has plates at more than one hour; choose the plate's "
                    "hour to regenerate" % name
                )
            if hours:
                target_hour = next(iter(hours))
        if not matches:
            raise ValueError("%s not found in %s" % (name, key))
    else:
        entries = _list_entries(values.get(key))
        if not any(
            entry["name"] == name or name in _entry_legacy_names(entry)
            for entry in entries
        ):
            raise ValueError("%s not found in %s" % (name, key))
    print(
        "[FilmAuteurStudio] regenerating %s: %s%s"
        % (key, name, (" at %s" % target_hour) if target_hour else "")
    )
    _generate_assets(
        node_id=node_id, project=project, values=values, assets=assets,
        model=model, image_model=image_model, location_model=location_model,
        clip=clip, vae=vae, audio_vae=audio_vae, image_vae=image_vae,
        generate_references=key != "storyboards",
        generate_storyboards=key == "storyboards",
        force_references=False, force_storyboards=False,
        regenerate=((key, name, target_hour)
                    if target_hour and key == "location_list"
                    else (key, name)),
        seed=seed, steps=steps, sampler_name=sampler_name, scheduler=scheduler,
        aspect_ratio=aspect_ratio, megapixels=megapixels, settings=settings,
    )
    print("[FilmAuteurStudio] %s regenerated: %s" % (key, name))


class _AssetGenerationCancelled(Exception):
    """Cooperative cancellation that keeps every asset the run already finished."""


def _generate_assets(*, node_id, project, values, assets, model, image_model=None,
                     location_model=None,
                     clip, vae, audio_vae, image_vae=None,
                     generate_references, generate_storyboards,
                     force_references=False, force_storyboards=False,
                     regenerate=None,
                     seed, steps, sampler_name, scheduler,
                     aspect_ratio, megapixels, settings=None):
    """Generate and cache the internal character, prop, location and storyboard assets.

    Each finished asset is published immediately so the editor's reference and
    keyframe containers update while the set is being built. The previous set is
    retained until commit for rollback: a failure restores and republishes it
    before re-raising, while a cooperative interruption keeps every asset the run
    finished, with its file still in storage, and returns.

    ``regenerate`` is an optional ``(asset_key, name)`` pair. Only that asset is
    rebuilt, with a new seed; every other asset is reused from the cache. For
    storyboards ``name`` is the shot id.
    """
    import torch

    settings = settings if isinstance(settings, dict) else {}
    # The lists a run generates from are the record's own whenever its copy of
    # them is missing, which is what keeps Generate references working on a
    # project whose workflow copy lost the writer's lists.
    values = _fill_missing_lists(values, _recorded_reference_lists(project))
    project_path = project.get("project_path") or ""
    # Both image sockets connected selects the MiniMax H3 Image graph for
    # stills; either one missing keeps the H3 video image pass below.
    use_h3_image = image_model is not None and image_vae is not None
    image_model = model if image_model is None else image_model
    image_vae = vae if image_vae is None else image_vae
    location_model = model if location_model is None else location_model
    location_ref_alpha = _safe_reference_alpha(settings.get("ref_alpha"))
    still_reference_weight = _h3_image_reference_weight(settings)

    # A storyboard reads the scene the Blocking tab and the write pass saved:
    # frame 0 of that scene is attached to the storyboard it belongs to. This
    # pass never restages a shot, so drawing storyboards cannot replace a
    # setup the director edited.
    asset_keys = ("character_list", "prop_list", "location_list", "storyboards")
    old_lists = {
        key: list(assets.get(key) or [])
        for key in asset_keys
    }
    missing = object()
    old_shots = [
        (shot, shot.get("keyframe", missing), shot.get("frame", missing))
        for shot in (project.get("shots") or [])
        if isinstance(shot, dict)
    ]
    # Regenerated lists are replaced wholesale, so aliasing the snapshot here
    # is safe and avoids a second copy of every previous asset list.
    staged = dict(old_lists)
    old_names = {
        key: {
            asset.get("name"): asset
            for asset in old_lists[key]
            if isinstance(asset, dict)
        }
        for key in ("character_list", "prop_list", "location_list")
    }
    refs = None
    ref_hash = None
    created_files = _AssetFileTracker()
    completed_keys = set()

    def restore_previous():
        for key in asset_keys:
            assets[key] = old_lists[key]
        for shot, keyframe, frame in old_shots:
            if keyframe is missing:
                shot.pop("keyframe", None)
            else:
                shot["keyframe"] = keyframe
            if frame is missing:
                shot.pop("frame", None)
            else:
                shot["frame"] = frame
        project["assets"] = assets

    def publish_previous():
        try:
            _publish_project(node_id, project)
            _publish_references(
                node_id, values, assets=assets,
                keyframes=assets.get("storyboards") or [],
                project_root=project.get("project_path") or "",
                prompt_links=True,
            )
        except Exception as error:
            print("[FilmAuteurStudio] could not publish the previous assets: %s" % error)

    def announce_asset(key, name, index, total, hour="", shot_id=""):
        """Put the editor's bar on the card this run is about to draw."""
        _publish_asset_progress(node_id, {
            "key": key,
            "name": str(name or ""),
            "hour": str(hour or ""),
            "shot_id": str(shot_id or ""),
            "index": int(index),
            "total": int(total),
        })

    def publish_progress(key, generated):
        """Show each completed asset immediately while the set is still building."""
        staged[key] = generated
        assets[key] = generated
        project["assets"] = assets
        try:
            _publish_project(node_id, project)
            _publish_references(
                node_id, values, assets=assets,
                keyframes=assets.get("storyboards") or [],
                project_root=project.get("project_path") or "",
                prompt_links=True,
            )
        except Exception as error:
            print("[FilmAuteurStudio] could not publish %s progress: %s" % (key, error))

    def asset_identity(key, asset):
        """The field that ties a saved asset to its list entry."""
        return _asset_identity(key, asset)

    def keep_finished_assets():
        """Keep the assets a stopped run finished and the entries it never reached.

        Entries still waiting for their turn keep their previous asset in its old
        position, so stopping never drops a cached reference or deletes a file.
        """
        for key in asset_keys:
            if key in completed_keys:
                continue
            finished = {
                asset_identity(key, asset): asset
                for asset in (staged.get(key) or [])
                if isinstance(asset, dict) and asset_identity(key, asset)
            }
            merged = []
            for asset in old_lists[key]:
                if not isinstance(asset, dict):
                    continue
                identity = asset_identity(key, asset)
                merged.append(finished.pop(identity, asset) if identity else asset)
            merged.extend(finished.values())
            staged[key] = merged
        for key in asset_keys:
            assets[key] = staged[key]
        project["assets"] = assets
        try:
            _publish_project(node_id, project)
            _publish_references(
                node_id, values, assets=assets,
                keyframes=assets.get("storyboards") or [],
                project_root=project.get("project_path") or "",
                prompt_links=True,
            )
        except Exception as error:
            print(
                "[FilmAuteurStudio] could not publish the assets finished before "
                "stopping: %s" % error
            )

    try:
        _require_generation_inputs(image_model, clip, vae, audio_vae)
        if generate_references:
            for key, label, offset in (
                ("character_list", "character", 0),
                ("prop_list", "prop", 1000),
            ):
                entries = _list_entries(values.get(key))
                old = old_names.get(key, {})
                generated = []
                if entries:
                    print("[FilmAuteurStudio] %ss: %d prompt(s)" % (label, len(entries)))
                # Character references are identity sheets: enforce same_face and
                # lock onto the most frontal detected face, regardless of the
                # shot-level settings. Props and storyboards keep the global
                # face controls.
                character_reference = key == "character_list"
                polish_settings = settings
                if character_reference:
                    polish_settings = dict(settings)
                    polish_settings["same_face"] = True
                    polish_settings["frontal_only_threshold"] = 0.75
                for index, entry in enumerate(entries, 1):
                    if _interrupted():
                        raise _AssetGenerationCancelled(
                            "generation interrupted while building %ss" % label
                        )
                    prompt = entry["prompt"]
                    if character_reference:
                        # The sheet is an identity and wardrobe reference: a prop
                        # in frame is read as part of this character's look and
                        # fights the prop references built on their own, so every
                        # character still closes with the isolation clause.
                        prompt = _character_reference_prompt(prompt)
                    cached = _cached_asset_for_entry(old, entry)
                    override = _override_asset(values, key, entry["name"])
                    if override is not None:
                        print("[FilmAuteurStudio] %s: supplied %s" % (label, entry["name"]))
                        generated.append(_asset_with_entry_name(override, entry["name"]))
                        continue
                    is_target = _is_regenerate_target(regenerate, key, entry)
                    if _keep_custom_asset(
                        cached, is_target=is_target, project_path=project_path,
                    ):
                        print("[FilmAuteurStudio] %s: keep loaded %s" % (label, entry["name"]))
                        generated.append(_asset_with_entry_name(cached, entry["name"]))
                        continue
                    attempt = int((cached or {}).get("image_attempt", 0) or 0)
                    if is_target:
                        attempt += 1
                    if use_h3_image:
                        digest, still_seed, still_base = _h3_image_digest(
                            cached=cached, force=force_references or is_target,
                            prompt=prompt,
                            # The fixed image graph decides every still: the
                            # polish controls cannot change it, so they are not
                            # part of the key.
                            settings_signature=H3_IMAGE_STILL_SIGNATURE,
                            # Version 1 keyed every still on every polish
                            # control; those saved stills stay as they are.
                            legacy_signatures=(
                                _polish_signature(polish_settings, volatile=True),
                            ),
                            project_path=project_path,
                        )
                        legacy_digests = ()
                    else:
                        still_seed = _reference_pass_seed(
                            cached=cached, key="image_seed",
                            regenerate=is_target,
                            derived=(
                                seed + offset + index
                                + attempt * _STILL_REGENERATE_STEP
                            ) % (1 << 64),
                        )
                        still_base = ""
                        digest = _hash_text("%s|%s|%s|%s" % (
                            prompt,
                            _pass_signature(
                                still_seed, steps, sampler_name, scheduler,
                                REFERENCE_IMAGE_ASPECT, REFERENCE_IMAGE_MEGAPIXELS,
                            ),
                            _polish_signature(polish_settings),
                            _hash_text(project_path),
                        ))
                        legacy_digests = (_hash_text("%s|%s|%s|%s" % (
                            prompt,
                            _pass_signature(
                                still_seed, steps, sampler_name, scheduler,
                                REFERENCE_IMAGE_ASPECT, REFERENCE_IMAGE_MEGAPIXELS,
                            ),
                            _polish_signature(polish_settings, volatile=True),
                            _hash_text(project_path),
                        )),)
                    if _reuse_cached_asset(
                        regenerate=bool(regenerate), is_target=is_target,
                        force=force_references, cached=cached, digest=digest,
                        legacy_digests=legacy_digests,
                    ):
                        print("[FilmAuteurStudio] %s: reuse %s" % (label, entry["name"]))
                        reused = _asset_with_entry_name(cached, entry["name"])
                        generated.append(reused)
                        if (character_reference
                                and str(reused.get("audio_ref") or "none")
                                == CHARACTER_AUDIO_AI):
                            # The still is cached but the voice text may have
                            # changed: cast the take from that same picture.
                            _ensure_character_voice(
                                node_id=node_id, asset=reused, old=cached,
                                entry=entry, index=index, seed=seed, steps=steps,
                                sampler_name=sampler_name, scheduler=scheduler,
                                model=model, clip=clip, vae=vae,
                                audio_vae=audio_vae, refs=None,
                                refs_asset=reused, created_files=created_files,
                                project_path=project_path,
                            )
                        continue
                    announce_asset(key, entry["name"], index, len(entries))
                    print(
                        "[FilmAuteurStudio] %s %d/%d: %s" % (label, index, len(entries), entry["name"])
                    )
                    if use_h3_image:
                        # A character reference is a four-panel turnaround: the
                        # prompt asks for it, but nothing makes the model keep
                        # the count, so a sheet that came back with the wrong
                        # number of panels is rendered again with a fresh seed
                        # instead of being cached as a reference.
                        attempts = (
                            CHARACTER_SHEET_ATTEMPTS if character_reference else 1
                        )
                        panels = None
                        for sheet_attempt in range(1, attempts + 1):
                            images = _run_h3_image_pass(
                                model=image_model, clip=clip, vae=image_vae,
                                prompt=prompt, refs=None,
                                seed=still_seed, settings=settings,
                                aspect_ratio=REFERENCE_IMAGE_ASPECT,
                            )
                            if not character_reference:
                                break
                            panels = _sheet_panel_count(images)
                            if panels is None or panels == CHARACTER_SHEET_PANELS:
                                break
                            if sheet_attempt >= attempts:
                                break
                            print(
                                "[FilmAuteurStudio] %s: %s-panel sheet, "
                                "re-rendering with a new seed (attempt %d/%d)"
                                % (entry["name"], panels,
                                   sheet_attempt + 1, attempts)
                            )
                            images = None
                            _release_generation_memory()
                            still_seed = _random_h3_image_seed()
                            digest = _h3_image_still_digest(still_base, still_seed)
                        if panels is not None and panels != CHARACTER_SHEET_PANELS:
                            print(
                                "[FilmAuteurStudio] %s: keeping the last "
                                "%s-panel sheet after %d attempt(s)"
                                % (entry["name"], panels, attempts)
                            )
                        positive = None
                    else:
                        images, positive = _run_image_pass(
                            model=image_model, clip=clip, vae=image_vae, audio_vae=audio_vae,
                            prompt=prompt, mode="text", refs=None,
                            seed=still_seed, steps=steps,
                            sampler_name=sampler_name, scheduler=scheduler,
                            aspect_ratio=REFERENCE_IMAGE_ASPECT,
                            megapixels=REFERENCE_IMAGE_MEGAPIXELS,
                        )
                        images = _polish_reference_image(
                            images, positive, image_model, image_vae, polish_settings,
                        )
                    asset = _save_image_asset(
                        node_id, images, key, index, entry["name"],
                        created_files=created_files, project_path=project_path,
                    )
                    asset["hash"] = digest
                    if use_h3_image:
                        asset["h3_image_seed"] = still_seed
                        asset["h3_image_base"] = still_base
                    if attempt:
                        asset["image_attempt"] = attempt
                    if not use_h3_image:
                        asset["image_seed"] = still_seed
                    generated.append(asset)
                    publish_progress(key, generated)
                    if key == "character_list":
                        _ensure_character_voice(
                            node_id=node_id, asset=asset, old=cached, entry=entry,
                            index=index, seed=seed, steps=steps,
                            sampler_name=sampler_name, scheduler=scheduler,
                            model=model, clip=clip, vae=vae, audio_vae=audio_vae,
                            refs=images[:1].detach().cpu(),
                            created_files=created_files,
                            project_path=project_path,
                        )
                    images = positive = None
                    _release_generation_memory()
                if not entries and not force_references:
                    for asset in old_lists[key]:
                        if isinstance(asset, dict) and _asset_exists(asset):
                            generated.append(asset)
                staged[key] = generated
                completed_keys.add(key)

            old = old_names.get("location_list", {})
            generated = []
            location_shots = project.get("shots") or []
            location_times = _storyboard_scene_times(location_shots)
            # A place used at two locked hours gets a plate for each one, so
            # neither run has to borrow the other hour's light.
            entries = _location_plate_entries(
                _list_entries(values.get("location_list")),
                location_shots, location_times,
            )
            if entries:
                print("[FilmAuteurStudio] locations: %d plate prompt(s)" % len(entries))
            for index, entry in enumerate(entries, 1):
                if _interrupted():
                    raise _AssetGenerationCancelled(
                        "generation interrupted while building locations"
                    )
                _references, location_prompt = _select_location_references(
                    staged, entry["prompt"],
                )
                # A location is built from its own words: no character or prop
                # picture is attached to the still or the orbit video, and the
                # prompt sent for both names none of them.
                location_prompt = _empty_location_prompt(location_prompt)
                # A place reference is made at the hour its shots play in, not
                # at the hour its own description happened to mention: a night
                # run must not generate (or attach) a daylight plate.
                plate_time = (
                    _normalise_time_of_day(entry.get("time_of_day"))
                    or _locked_location_time(
                        location_shots, location_times, entry["name"],
                    )
                    or _reference_time_of_day(
                        entry.get("prompt") or entry["name"]
                    )
                )
                if plate_time:
                    location_prompt = _location_time_prompt(
                        location_prompt, plate_time,
                    )
                # The video is the only pass that orbits the set; the still it
                # starts from is one frozen view, so the orbit block stays out
                # of the image prompt.
                still_prompt = _empty_location_prompt(
                    _location_still_prompt(location_prompt)
                )
                cached = _cached_location_for_time(
                    old_lists.get("location_list") or [], entry,
                )
                if cached is None and not entry.get("time_of_day"):
                    cached = _cached_asset_for_entry(old, entry)
                override = _override_asset(
                    values, "location_list", entry["name"],
                    entry.get("time_of_day"),
                )
                if override is not None:
                    print(
                        "[FilmAuteurStudio] location: supplied %s%s"
                        % (entry["name"], _location_hour_label(entry))
                    )
                    generated.append(_asset_with_entry_name(
                        override, entry["name"], entry.get("time_of_day"),
                    ))
                    continue
                is_target = _is_regenerate_target(regenerate, "location_list", entry)
                if _keep_custom_asset(
                    cached, is_target=is_target, project_path=project_path,
                ):
                    print(
                        "[FilmAuteurStudio] location: keep loaded %s%s"
                        % (entry["name"], _location_hour_label(entry))
                    )
                    generated.append(_asset_with_entry_name(
                        cached, entry["name"], entry.get("time_of_day"),
                    ))
                    continue
                attempt = int((cached or {}).get("image_attempt", 0) or 0)
                if is_target:
                    attempt += 1
                video_seed = _reference_pass_seed(
                    cached=cached, key="video_seed", regenerate=is_target,
                    derived=(
                        seed + 2000 + index
                        + attempt * _STILL_REGENERATE_STEP
                    ) % (1 << 64),
                )
                if use_h3_image:
                    digest, still_seed, still_base = _h3_image_digest(
                        cached=cached, force=force_references or is_target,
                        prompt=location_prompt,
                        settings_signature="|".join((
                            _pass_signature(
                                video_seed, steps,
                                sampler_name, scheduler, aspect_ratio,
                                megapixels,
                            ),
                            str(LOCATION_REFERENCE_SECONDS),
                            str(LOCATION_REFERENCE_SELECT_EVERY_NTH),
                            str(LOCATION_REFERENCE_SKIP_FIRST_IMAGES),
                            LOCATION_PIPELINE,
                            "location-still-prompt-v1",
                            str(settings.get("ref_image_size") or "mixed"),
                            str(settings.get("ref_alpha") or "off"),
                        )),
                        project_path=project_path,
                    )
                else:
                    still_seed = _reference_pass_seed(
                        cached=cached, key="image_seed",
                        regenerate=is_target,
                        derived=(
                            seed + 2500 + index
                            + attempt * _STILL_REGENERATE_STEP
                        ) % (1 << 64),
                    )
                    still_base = ""
                    digest = _hash_text("|".join((
                        location_prompt,
                        _pass_signature(
                            still_seed, steps, sampler_name, scheduler,
                            aspect_ratio, megapixels,
                        ),
                        _pass_signature(
                            video_seed, steps, sampler_name, scheduler,
                            aspect_ratio, megapixels,
                        ),
                        str(LOCATION_REFERENCE_SECONDS),
                        str(LOCATION_REFERENCE_SELECT_EVERY_NTH),
                        str(LOCATION_REFERENCE_SKIP_FIRST_IMAGES),
                        _hash_text(project_path),
                        LOCATION_PIPELINE,
                        "location-still-prompt-v1",
                        str(settings.get("ref_image_size") or "mixed"),
                        str(settings.get("ref_alpha") or "off"),
                    )))
                if _reuse_cached_asset(
                    regenerate=bool(regenerate), is_target=is_target,
                    force=force_references, cached=cached, digest=digest,
                ):
                    print(
                        "[FilmAuteurStudio] location: reuse %s%s"
                        % (entry["name"], _location_hour_label(entry))
                    )
                    generated.append(_asset_with_entry_name(
                        cached, entry["name"], entry.get("time_of_day"),
                    ))
                    continue
                announce_asset(
                    "location_list", entry["name"], index, len(entries),
                    hour=plate_time or entry.get("time_of_day") or "",
                )
                print(
                    "[FilmAuteurStudio] location %d/%d: %s (transient still, then filtered video)"
                    % (index, len(entries), entry["name"])
                )
                refs = None
                images = positive = keyframes = frames = filtered = None
                try:
                    print(
                        "[FilmAuteurStudio] location %s: rendered from its own "
                        "description, with no other reference attached or named"
                        % entry["name"]
                    )
                    if use_h3_image:
                        images = _run_h3_image_pass(
                            model=image_model, clip=clip, vae=image_vae,
                            prompt=still_prompt, refs=refs,
                            seed=still_seed, settings=settings,
                            aspect_ratio=aspect_ratio,
                        )
                        positive = None
                    else:
                        images, positive = _run_image_pass(
                            model=image_model, clip=clip, vae=image_vae, audio_vae=audio_vae,
                            prompt=still_prompt, mode="text",
                            refs=None, ref_alpha=location_ref_alpha,
                            ref_image_size=str(settings.get("ref_image_size") or "mixed"),
                            seed=still_seed, steps=steps,
                            sampler_name=sampler_name, scheduler=scheduler,
                            aspect_ratio=aspect_ratio, megapixels=megapixels,
                        )
                    # The still is written for review and also seeds the clip as
                    # its first and last keyframe, so a wide or fisheye frame can
                    # be traced to the still itself or to the video pass.
                    still_asset = _save_image_asset(
                        node_id, images, "location_images", index, entry["name"],
                        created_files=created_files, project_path=project_path,
                    )
                    print(
                        "[FilmAuteurStudio] location %s: still saved to %s"
                        % (entry["name"], still_asset["file"])
                    )
                    keyframes = _keyframes_from_still(images)
                    images = positive = refs = None
                    _release_generation_memory()
                    frames = _run_video_pass(
                        model=location_model, clip=clip, vae=vae, audio_vae=audio_vae,
                        prompt=location_prompt,
                        mode="keyframes", refs=None, keyframes=keyframes,
                        ref_alpha=location_ref_alpha,
                        ref_image_size=str(settings.get("ref_image_size") or "mixed"),
                        seed=video_seed, steps=steps,
                        sampler_name=sampler_name, scheduler=scheduler,
                        aspect_ratio=aspect_ratio, megapixels=megapixels,
                    )
                    filtered = _filter_location_frames(frames)
                    if int(filtered.shape[0]) < 1:
                        raise RuntimeError(
                            "[FilmAuteurStudio] location %s decoded to no frames" % entry["name"]
                        )
                    # A slice keeps the full clip's storage alive; copy the
                    # selected frames so the full 10-second batch can be freed.
                    try:
                        filtered = filtered.clone()
                    except AttributeError:
                        filtered = filtered.copy()
                    frames = None
                    _release_generation_memory()
                    # Only the filtered reference video is written. Its file also
                    # serves as reference_file so the shot loader does not filter it again.
                    asset = _save_video_asset(
                        node_id, filtered, "location_list", index, entry["name"],
                        reference_batch=None, write_poster=False,
                        created_files=created_files, project_path=project_path,
                    )
                    asset["reference_file"] = asset["file"]
                    asset["reference_video_url"] = asset["video_url"]
                    asset["reference_frames"] = int(filtered.shape[0])
                    asset["reference_every_nth"] = LOCATION_REFERENCE_SELECT_EVERY_NTH
                    asset["reference_skip_first"] = LOCATION_REFERENCE_SKIP_FIRST_IMAGES
                    asset["image_file"] = still_asset["file"]
                    asset["image_url"] = still_asset["url"]
                    asset["pipeline"] = LOCATION_PIPELINE
                    asset["hash"] = digest
                    if use_h3_image:
                        asset["h3_image_seed"] = still_seed
                        asset["h3_image_base"] = still_base
                    if attempt:
                        asset["image_attempt"] = attempt
                    asset["video_seed"] = video_seed
                    if not use_h3_image:
                        asset["image_seed"] = still_seed
                    asset = _with_location_time(asset, plate_time)
                    generated.append(asset)
                    publish_progress("location_list", generated)
                finally:
                    frames = filtered = refs = keyframes = None
                    images = positive = None
                    _release_generation_memory()
            if entries or force_references:
                staged["location_list"] = generated
            completed_keys.add("location_list")

        if generate_storyboards:
            # One storyboard is one frame: it is generated, guarded, reduced to
            # the keyframe size and polished on its own. A batch only fixes the
            # seed layout and the continuity chain, and nothing is composed.
            sections = split_sections(values.get("prompt") or "")
            prompts = _storyboard_shot_prompts(
                project.get("shots", []), sections, values,
            )
            old = {
                asset.get("shot_id"): asset for asset in old_lists["storyboards"]
                if isinstance(asset, dict)
            }
            generated = []
            storyboard_references = ()
            sheet = None
            reference_cache = None
            chain_asset = None
            previous_ref = None
            previous_asset = None
            # The still of each place this film has, so every storyboard in a
            # location is drawn from the same set instead of inventing one.
            location_stills = _storyboard_setting_stills(assets, staged)
            # The place plate each location last produced: a storyboard's own
            # frame with its people cropped away, so architecture carries into
            # the next storyboard there and no cast does.
            plates = {}
            # The places the run has already storyboarded, whether or not a
            # plate could be cut for them: a later batch that carries on in one
            # of them is not the first storyboard there.
            covered_places = set()
            # The hour each storyboard plays in, over the whole film, so a
            # batch boundary never picks a plate from the wrong run. A new
            # section that opens at another hour is a full scene break.
            storyboard_shots = project.get("shots", [])
            storyboard_times = _storyboard_scene_times(storyboard_shots)
            storyboard_breaks = _storyboard_scene_breaks(
                storyboard_shots, storyboard_times,
            )
            storyboard_hour_changes = _storyboard_hour_changes(
                storyboard_shots, storyboard_times,
            )
            # Where every shot opens and closes, and what it inherits from the
            # shot before it, worked out over the whole film so a batch edge
            # never breaks the chain.
            continuity_states = _storyboard_continuity_states(
                storyboard_shots, storyboard_breaks,
            )
            for position, (shot, shot_prompt) in enumerate(prompts):
                if _interrupted():
                    raise _AssetGenerationCancelled(
                        "generation interrupted while building storyboards"
                    )
                cell = position % STORYBOARD_BATCH_SIZE
                # The batch's sheet is the long pass and happens before the
                # per-frame reuse checks, so name the frame it starts with here.
                announce_asset(
                    "storyboards", shot.get("label") or shot["id"],
                    position + 1, len(prompts), shot_id=shot["id"],
                )
                if cell == 0:
                    batch_end = min(position + STORYBOARD_BATCH_SIZE, len(prompts))
                    panel_texts = [
                        _storyboard_panel_text(item[0], item[1])
                        for item in prompts[position:batch_end]
                    ]
                    storyboard_references = _storyboard_sheet_reference_assets(
                        assets, panel_texts,
                    )
                    # The storyboard before this batch is the frame this one
                    # continues: it is the grade reference, not a picture.
                    chain_asset = previous_asset if position else None
                    sheet = _storyboard_sheet_batch(
                        [item[0] for item in prompts[position:batch_end]],
                        panel_texts,
                        values, old, settings, aspect_ratio, project_path,
                        force=bool(force_storyboards),
                        regenerate_target=(
                            regenerate[1]
                            if regenerate and regenerate[0] == "storyboards"
                            else ""
                        ),
                        references=storyboard_references,
                        chain=chain_asset,
                        location_stills=location_stills,
                        covered=covered_places,
                        states=continuity_states,
                        scene_times=storyboard_times,
                        scene_breaks=storyboard_breaks,
                    )
                    reference_cache = _StoryboardReferenceCache(
                        picture for pictures in sheet["pictures"]
                        for picture in pictures
                    )
                    print(
                        "[FilmAuteurStudio] storyboard batch %d: %d "
                        "storyboard(s) at %dx%d, reduced to %dx%d"
                        % (
                            position // STORYBOARD_BATCH_SIZE + 1,
                            batch_end - position,
                            STORYBOARD_PANEL_WIDTH, STORYBOARD_PANEL_HEIGHT,
                            STORYBOARD_FINAL_WIDTH, STORYBOARD_FINAL_HEIGHT,
                        )
                    )
                cached = old.get(shot["id"])
                override = _override_asset(values, "storyboards", shot["id"])
                if override is not None:
                    print("[FilmAuteurStudio] storyboard: supplied %s" % shot["id"])
                    shot["keyframe"] = override.get("file")
                    shot["frame"] = override.get("url")
                    asset = dict(override)
                    supplied_place = _storyboard_place_key(
                        sheet["panels"][cell]["places"]
                    )
                    if supplied_place:
                        covered_places.add(supplied_place)
                    generated.append(asset)
                    previous_asset = asset
                    previous_ref = None
                    continue
                plan = sheet["panels"][cell]
                # The scene's signature is part of this panel's key, so only
                # the shot whose blocking moved renders again.
                blocking_hash = _shot_blocking_hash(shot)
                place_key = _storyboard_place_key(plan["places"])
                # The plate is the previous scene's light. Keep it through a
                # jump that stays in the same locked hour; drop it only when
                # the hour actually changes.
                plate = (
                    None if shot.get("id") in storyboard_hour_changes
                    else (plates.get(place_key) if place_key else None)
                )
                plate_hash = plate.get("hash") if isinstance(plate, dict) else ""
                is_target = bool(regenerate) and regenerate == (
                    "storyboards", shot["id"],
                )
                if _keep_custom_asset(
                    cached, is_target=is_target, project_path=project_path,
                ):
                    print("[FilmAuteurStudio] storyboard: keep loaded %s" % shot["id"])
                    generated.append(cached)
                    if place_key:
                        covered_places.add(place_key)
                    previous_asset = cached
                    try:
                        previous_ref = _downscale_reference_batch(
                            _load_asset_tensor(cached),
                            REFERENCE_CANVAS_SHORT_EDGE,
                        )
                    except Exception:
                        previous_ref = None
                    continue
                digest = _storyboard_panel_digest(
                    sheet["hash"], shot["id"], cell, settings, aspect_ratio,
                    project_path, plate_hash, blocking_hash,
                )
                if _reuse_cached_asset(
                    regenerate=False, is_target=is_target,
                    force=force_storyboards, cached=cached, digest=digest,
                    legacy_digests=(),
                ):
                    print("[FilmAuteurStudio] storyboard: reuse %s" % shot["id"])
                    generated.append(cached)
                    if place_key and cached.get("place_plate_file"):
                        plates[place_key] = {
                            "file": cached.get("place_plate_file"),
                            "hash": cached.get("place_plate_hash") or "",
                        }
                    if place_key:
                        covered_places.add(place_key)
                    previous_asset = cached
                    try:
                        previous_ref = _downscale_reference_batch(
                            _load_asset_tensor(cached),
                            REFERENCE_CANVAS_SHORT_EDGE,
                        )
                    except Exception:
                        previous_ref = None
                    continue
                storyboard_seed = (
                    _storyboard_sheet_seed(sheet["hash"])
                    + cell * (STORYBOARD_FACE_ATTEMPTS + 1)
                )
                label = "storyboard %02d of batch %d" % (
                    cell + 1, position // STORYBOARD_BATCH_SIZE + 1,
                )
                print(
                    "[FilmAuteurStudio] storyboard: %s (%s)"
                    % (shot["id"], label)
                )
                plate_image = None
                if isinstance(plate, dict):
                    try:
                        plate_image = _downscale_reference_batch(
                            _load_asset_tensor({"file": plate.get("file")}),
                            REFERENCE_CANVAS_SHORT_EDGE,
                        )
                    except Exception as error:
                        print(
                            "[FilmAuteurStudio] storyboard: place plate for "
                            "%s cannot be read: %s" % (shot["id"], error)
                        )
                        plate_image = None
                # Frame 0 of this shot's blocking joins its pictures last, so
                # every picture before it keeps the slot it already had. Only
                # a panel that is actually drawn builds it: a reused storyboard
                # never renders a previz frame it will not attach.
                blocking_picture = (
                    _shot_previz_picture(
                        shot, aspect_ratio, project_path, node_id,
                        created_files=created_files,
                    )
                    if blocking_hash else None
                )
                if blocking_picture is not None:
                    plan["pictures"] = list(plan["pictures"]) + [
                        blocking_picture["asset"],
                    ]
                prompt = plan["prompt"]
                if plate_image is not None or blocking_picture is not None:
                    # A plate exists only for a place this run has already
                    # storyboarded, so this frame does have a predecessor. A
                    # blocking picture changes the slot list either way, so
                    # the panel's prompt is rebuilt with it in place.
                    prompt = _storyboard_panel_prompt(
                        plan["text"], sheet["anchors"], plan["pictures"],
                        plan["cast"], plan["places"],
                        plate=plate_image is not None,
                        camera=_storyboard_panel_camera(cell),
                        previous=True,
                        start_state=plan.get("start_state", ""),
                        previous_end_state=plan.get("previous_end_state", ""),
                        blocking=blocking_picture is not None,
                    )
                tile = frame = polished = None
                try:
                    tile = _render_storyboard(
                        prompt=prompt, text=plan["text"], label=label,
                        seed=storyboard_seed, pictures=plan["pictures"],
                        plate=plate_image, cache=reference_cache,
                        values=values, image_model=image_model, clip=clip,
                        image_vae=image_vae, audio_vae=audio_vae,
                        steps=steps, sampler_name=sampler_name,
                        scheduler=scheduler, settings=settings,
                        use_h3_image=use_h3_image,
                        blocking=(
                            blocking_picture["tensor"]
                            if blocking_picture is not None else None
                        ),
                    )
                    plate_image = None
                    frame = _storyboard_final_frame(tile)
                    tile = None
                    polished = _polish_storyboard_image(
                        frame, None, image_model, image_vae, settings,
                        clip=clip, prompt=prompt, shot_id=shot["id"],
                    )
                    frame = None
                    asset = _save_image_asset(
                        node_id, polished, "storyboards",
                        int(shot.get("index") or 1), shot["id"],
                        created_files=created_files, project_path=project_path,
                    )
                    asset["shot_id"] = shot["id"]
                    asset["name"] = shot.get("label") or shot["id"]
                    asset["hash"] = digest
                    asset["storyboard"] = cell + 1
                    asset["storyboard_batch"] = (
                        position // STORYBOARD_BATCH_SIZE + 1
                    )
                    asset["storyboard_seed"] = storyboard_seed
                    asset["storyboard_attempt"] = sheet["attempt"]
                    asset["storyboard_references"] = [
                        reference.get("name")
                        for reference in storyboard_references
                    ]
                    if use_h3_image:
                        asset["h3_image_seed"] = storyboard_seed
                    else:
                        asset["image_seed"] = storyboard_seed
                    asset["place"] = place_key
                    if place_key:
                        covered_places.add(place_key)
                    # The next storyboard in this place gets this frame as its
                    # place plate, cropped so none of this one's people travel.
                    plate_image = _storyboard_place_plate(
                        polished, plan["places"], plan["cast"], settings,
                    )
                    if plate_image is not None:
                        plate_image = _downscale_reference_batch(
                            plate_image, REFERENCE_CANVAS_SHORT_EDGE,
                        )
                        plate_asset = _save_image_asset(
                            node_id, plate_image, "storyboards", 0,
                            "%s_place" % shot["id"],
                            created_files=created_files,
                            project_path=project_path,
                        )
                        plate_hash = _hash_text(
                            "place-plate|%s|%s" % (
                                digest,
                                _storyboard_polish_signature(
                                    settings, aspect_ratio,
                                ),
                            )
                        )
                        asset["place_plate_file"] = plate_asset["file"]
                        asset["place_plate_hash"] = plate_hash
                        if place_key:
                            plates[place_key] = {
                                "file": plate_asset["file"],
                                "hash": plate_hash,
                            }
                    plate_image = None
                    generated.append(asset)
                    previous_asset = asset
                    previous_ref = _downscale_reference_batch(
                        polished, REFERENCE_CANVAS_SHORT_EDGE,
                    )
                    publish_progress("storyboards", generated)
                finally:
                    tile = frame = polished = plate_image = None
                    _release_generation_memory()
            staged["storyboards"] = generated
            completed_keys.add("storyboards")

        if _interrupted():
            raise _AssetGenerationCancelled("generation interrupted before asset commit")

        # Commit only after every requested list has completed. The previous
        # assets and shot keyframes stay visible throughout the work above.
        for key in asset_keys:
            assets[key] = staged[key]
        if generate_storyboards:
            by_id = {
                asset.get("shot_id"): asset for asset in staged["storyboards"]
                if isinstance(asset, dict)
            }
            for shot in project.get("shots", []):
                asset = by_id.get(shot.get("id"))
                if asset:
                    shot["keyframe"] = asset.get("file")
                    shot["frame"] = asset.get("url")
        project["assets"] = assets
        _publish_project(node_id, project)
        _publish_references(
            node_id, values, assets=assets,
            keyframes=assets.get("storyboards") or [],
            project_root=project.get("project_path") or "",
            prompt_links=True,
        )
        _publish_asset_progress(node_id, None)
        _flush_runtime(settings, "asset generation")
        _release_generation_memory()
        created_files.discard()
        return True
    except BaseException as error:
        # A stop can surface from the cooperative checks between assets, or as
        # ComfyUI's interrupt exception from inside a pass; both are a stop, so
        # both keep everything the run already finished instead of rolling back.
        if (isinstance(error, _AssetGenerationCancelled)
                or _is_interrupt(error) or _interrupted()):
            # Whatever surfaced the stop, every remaining call for this prompt
            # has to see it, or the film restarts for the next list element.
            _stop_current_prompt()
            # A stop is not a failure: every file this run already wrote stays in
            # storage, and the list keeps the asset that file belongs to.
            created_files.discard()
            keep_finished_assets()
            _publish_asset_progress(node_id, None)
            _release_generation_memory()
            print(
                "[FilmAuteurStudio] %s; finished references and storyboards kept" % error
            )
            return False
        restore_previous()
        created_files.rollback()
        publish_previous()
        _publish_asset_progress(node_id, None)
        print(
            "[FilmAuteurStudio] asset generation failed; previous references and "
            "storyboards restored: %s" % error
        )
        _release_generation_memory()
        raise


LIST_DELIM = "\n\n| \n\n"


def _list_entries(text):
    """Split an H3 Screenwriter list into (name, prompt, legacy name) entries.

    The visible name comes from a `Name:`, `Object Name:` or `Location Name:`
    header when present and is removed from the prompt. A `Voice:` line is
    lifted into the entry's own ``voice`` field, so the portrait prompt never
    carries it and the voice take can use it. `legacy_name` is the
    old prompt-derived key, so assets saved before those headers can still be
    matched and migrated without regenerating them. `legacy_full` keeps the
    whole first body line, because saved assets were named from that line
    before headers were introduced.
    """
    text = str(text or "").strip()
    if not text:
        return []
    if LIST_DELIM in text:
        parts = text.split(LIST_DELIM)
    else:
        parts = re.split(r"\n\s*\n", text)
        # A blank-line fallback is for manually pasted lists. Without a header
        # on every part, the blank lines belong to one prompt's sections, not
        # to separate entries.
        if len(parts) > 1 and not all(_has_entry_header(part) for part in parts):
            parts = [text]
    entries = []
    for part in parts:
        prompt = part.strip().strip("|").strip()
        if not prompt:
            continue
        raw_lines = prompt.splitlines()
        header_name = ""
        body_start = 0
        for index, raw_line in enumerate(raw_lines):
            line = raw_line.strip().strip("|").strip()
            if not line:
                continue
            for prefix in _ENTRY_NAME_PREFIXES:
                if line.lower().startswith(prefix.lower()):
                    header_name = _entry_name(line)
                    body_start = index + 1
                    break
            break
        body = "\n".join(raw_lines[body_start:]).strip()
        # The Screenwriter's voice stage writes the sound of the character's
        # voice as its own line before the portrait prompt. It belongs to the
        # voice take, never to the picture, so it is lifted out here.
        voice = ""
        kept = []
        for raw_line in body.splitlines():
            match = _VOICE_LINE_RE.match(raw_line)
            if match:
                if not voice:
                    voice = match.group(1).strip().strip("|").strip()
                continue
            kept.append(raw_line)
        body = "\n".join(kept).strip()
        legacy_full = _first_entry_line(body)
        legacy_name = _entry_name(legacy_full)
        name = header_name or legacy_name
        entries.append({
            "name": name or "Untitled",
            "prompt": body,
            "voice": voice,
            "legacy_name": legacy_name,
            "legacy_full": legacy_full,
        })
    return entries


_ENTRY_NAME_PREFIXES = ("Name:", "Object Name:", "Location Name:")
_VOICE_LINE_RE = re.compile(r"^\s*Voice\s*:\s*(.*)$", re.IGNORECASE)


def _entry_name(line):
    """Read the name from one Screenwriter entry header line."""
    line = str(line or "").strip().strip("|").strip()
    for prefix in _ENTRY_NAME_PREFIXES:
        if line.lower().startswith(prefix.lower()):
            line = line[len(prefix):].strip()
            break
    return line.split(" - ")[0].strip().strip("|").strip()


def _first_entry_line(prompt):
    """First content line of a prompt, as saved assets were named from it."""
    for line in str(prompt or "").splitlines():
        line = line.strip().strip("|").strip()
        if line:
            return line
    return ""




def _entry_legacy_names(entry):
    """Every name a saved asset could have been given for this entry."""
    out = []
    for value in (entry.get("legacy_name"), entry.get("legacy_full")):
        text = str(value or "").strip()
        if text and text not in out:
            out.append(text)
        short = _entry_name(text)
        if short and short not in out:
            out.append(short)
    return out


def _cached_asset_for_entry(old, entry):
    """Find a saved asset by its new header name, then by its old prompt name."""
    old = old if isinstance(old, dict) else {}
    cached = old.get(entry.get("name"))
    if cached is None:
        for legacy in _entry_legacy_names(entry):
            cached = old.get(legacy)
            if cached is not None:
                break
    return cached


def _cached_location_for_time(assets, entry):
    """The saved plate for this place at this hour, when one was kept."""
    hour = _normalise_time_of_day(entry.get("time_of_day"))
    if not hour:
        return None
    names = [entry.get("name"), *_entry_legacy_names(entry)]
    matches = [
        asset for asset in assets or ()
        if isinstance(asset, dict) and asset.get("name") in names
    ]
    exact = [
        asset for asset in matches
        if _reference_time_of_day(asset) == hour
    ]
    return exact[-1] if exact else None


def _asset_identity(key, asset):
    """The field that ties a saved asset to its list entry.

    A location can have one plate per locked hour under the same place name, so
    its identity is the name and the hour together. Characters, props and
    storyboards keep their single-field identity.
    """
    if not isinstance(asset, dict):
        return ""
    if key == "storyboards":
        return str(asset.get("shot_id") or "")
    name = str(asset.get("name") or asset.get("legacy_name") or "")
    if not name:
        return ""
    if key == "location_list":
        hour = _reference_time_of_day(asset)
        return (name, hour) if hour else name
    return name


def _entry_asset_identity(key, entry):
    """The identity a list entry asks a saved asset to carry."""
    if not isinstance(entry, dict):
        return ""
    name = str(entry.get("name") or entry.get("legacy_name") or "")
    if not name:
        return ""
    if key == "location_list":
        hour = _normalise_time_of_day(entry.get("time_of_day"))
        return (name, hour) if hour else name
    return name


def _asset_with_entry_name(asset, name, time_of_day=""):
    """Migrate a reused asset's saved name and hour without touching its files."""
    if not isinstance(asset, dict):
        return asset
    hour = _normalise_time_of_day(time_of_day)
    if asset.get("name") == name and (
            not hour or _reference_time_of_day(asset) == hour):
        return asset
    asset = dict(asset)
    asset["name"] = name
    if hour:
        asset["time_of_day"] = hour
    return asset


#: The cards whose picture the editor can replace with a stored image. Every
#: other reference slot is an input socket, not a generated card.
CUSTOM_REFERENCE_KEYS = (
    "character_list", "prop_list", "location_list", "storyboards",
)
CUSTOM_REFERENCE_MAX_BYTES = 64 * 1024 * 1024


def _keep_custom_asset(cached, *, is_target, project_path=""):
    """Whether this generation pass leaves a loaded image in place.

    A user-loaded reference is a finished asset with no generation cache key, so
    a normal pass would otherwise rebuild it from the list entry. It survives
    every automatic pass and is replaced only by the card's own retry, which
    targets exactly that entry.
    """
    if is_target or not isinstance(cached, dict) or not cached.get("custom"):
        return False
    return _asset_in_project(cached, project_path)


def _reuse_cached_asset(*, regenerate, is_target, force, cached, digest,
                        legacy_digests=()):
    """Whether this entry keeps the asset already saved for it.

    A normal run reuses an asset only while its cache key still matches, or a
    key an older key version saved it with, so an update never rebuilds a
    finished set. An
    explicit regenerate rebuilds exactly one asset: every other asset still in
    storage is kept as it is, whatever its cache key says. Without that, a set
    whose saved keys no longer match (assets written before their seed was
    recorded, for example) was rendered again from the first entry, so choosing
    the third asset also rebuilt the first two.
    """
    if force or is_target or not isinstance(cached, dict):
        return False
    if not _asset_exists(cached):
        return False
    if regenerate:
        return True
    return cached.get("hash") in (digest,) + tuple(legacy_digests)


def _is_regenerate_target(regenerate, key, entry):
    """Accept a header name, an old prompt-derived key, or a plate's hour.

    A location target may carry a third item, the hour, so choosing one plate
    of a place does not also rebuild the plate at the other hour. A two-item
    location target remains a wildcard for projects saved before hours were
    named in the regenerate target.
    """
    if not regenerate or len(regenerate) < 2:
        return False
    name = str(regenerate[1] or "")
    target_hour = (
        _normalise_time_of_day(regenerate[2])
        if len(regenerate) > 2 else ""
    )
    names = [str(entry.get("name") or ""), *_entry_legacy_names(entry)]
    if not name or name not in names:
        return False
    if key == "location_list" and target_hour:
        return _reference_time_of_day(entry) == target_hour
    return True


def _has_entry_header(part):
    """True when a list part starts with a supported Screenwriter name header."""
    for line in str(part or "").splitlines():
        line = line.strip().lstrip("|").strip()
        if not line:
            continue
        return bool(re.match(r"^(?:Name|Object Name|Location Name)\s*:", line, re.IGNORECASE))
    return False




def _list_preview(value):
    entries = _list_entries(value)
    return {
        "width": 0,
        "height": 0,
        "count": len(entries),
        "names": [entry["name"] for entry in entries][:32],
    }


def _recorded_reference_lists(project):
    """The character, prop and location lists a project's writer locked in.

    A write generates no reference files, so opening a project has no list value
    to publish unless it comes from the write record the project file holds.
    """
    write = project.get("write") if isinstance(project, dict) else None
    lists = write.get("lists") if isinstance(write, dict) else None
    if not isinstance(lists, dict):
        return {}
    return {
        key: lists[key]
        for key in ("character_list", "prop_list", "location_list")
        if lists.get(key) is not None
    }


def _nothing_to_generate_notice(action, project, values):
    """The notice for a Generate run with nothing to build, or None.

    A project whose writer never locked a cast, props or locations has no
    entries to render, and a project with no shot text has nothing to
    storyboard. Both states are repaired by the writing pass, so the editor is
    told what is missing and which button writes it instead of watching a run
    finish with no assets.
    """
    values = values if isinstance(values, dict) else {}
    if action == "references":
        entries = sum(
            len(_list_entries(values.get(key)))
            for key in ("character_list", "prop_list", "location_list")
        )
        if entries:
            return None
        return {
            "tab": "references",
            "message": (
                "There is nothing to build: this project has no character, prop "
                "or location lists. Re-run the writing pass to write them."
            ),
            "action": "write",
            "label": "Write the screenplay",
        }
    if action == "storyboards":
        shots = project.get("shots") if isinstance(project, dict) else None
        if shots and str(values.get("prompt") or "").strip():
            return None
        return {
            "tab": "storyboards",
            "message": (
                "There is nothing to storyboard: this project has no shot list. "
                "Re-run the writing pass to plan the film."
            ),
            "action": "write",
            "label": "Write the screenplay",
        }
    return None


def _fill_missing_lists(target, recorded):
    """Fill the reference-list keys ``target`` does not have from ``recorded``.

    ``target`` is one mapping of list texts (a run's list inputs, or a write
    record's ``lists``) and ``recorded`` the same shape. A key the target already
    carries always wins, and an empty recorded text fills nothing, so a list the
    project never named cannot turn into an "empty list" the editor would report
    as supplied. The reference cards, the reference generation and a workflow
    copy whose record lost a list all repair themselves through this.
    """
    target = dict(target) if isinstance(target, dict) else {}
    for key, value in (recorded or {}).items():
        if target.get(key) is None and str(value or "").strip():
            target[key] = value
    return target


def _migrate_asset_names(assets, values):
    """Rename saved prompt-named assets to their header names in place.

    An unambiguous legacy match is always applied. Rewritten prompts can no
    longer match, so the remaining prompt-named assets may take the entry
    names by position, but only when a surviving prompt name proves the
    entries really are in the saved assets' order. Assets that already have a
    name, or whose old name could belong to more than one entry, are left
    alone so a migration can never swap two references.
    """
    assets = assets if isinstance(assets, dict) else {}
    values = values if isinstance(values, dict) else {}
    for key in ("character_list", "prop_list", "location_list"):
        entries = _list_entries(values.get(key))
        generated = assets.get(key)
        if not entries or not isinstance(generated, list):
            continue
        by_name = {entry["name"]: entry for entry in entries}
        by_legacy = {}
        ambiguous = set()
        for entry in entries:
            for legacy in _entry_legacy_names(entry):
                if legacy == entry["name"]:
                    continue
                if legacy in by_legacy and by_legacy[legacy] is not entry:
                    ambiguous.add(legacy)
                else:
                    by_legacy[legacy] = entry
        # Prove the pairing before any rename changes the prompt names that
        # establish it; otherwise a rewritten prompt would silently authorize
        # a rename by position against a list that never produced the assets.
        positional = _positional_entry_names(entries, generated)
        for asset in generated:
            if not isinstance(asset, dict):
                continue
            current = str(asset.get("name") or "")
            entry = by_name.get(current)
            if entry is None and current not in ambiguous:
                entry = by_legacy.get(current)
            if entry is not None:
                asset["name"] = entry["name"]
        for asset, name in zip(generated, positional):
            asset["name"] = name


_PROMPT_NAME_PREFIXES = (
    "integrated_multimodal_description", "subject_definitions", "summary",
    "retention_analysis", "detailed_description", "overall_soundscape",
    "non_diegetic_music",
)


def _looks_like_prompt_name(name):
    """True for the old asset names that were taken from a prompt's first line."""
    text = str(name or "").strip().lstrip("|").strip().lower()
    return any(text.startswith(prefix) for prefix in _PROMPT_NAME_PREFIXES)


def _order_alignment(entries, generated):
    """True when a saved prompt name proves the entries are in asset order.

    A saved asset still carries the prompt-derived name it was generated with.
    A name that points at its own position proves the lists and the assets came
    from the same writer run, so the remaining assets may be paired by position.
    A name that points at another position, or that several entries share,
    disproves the pairing. Names that no longer appear at all were rewritten
    and prove nothing, so on their own they cannot authorize a rename.
    """
    if not entries or len(entries) != len(generated):
        return False
    owners = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            return False
        for legacy in _entry_legacy_names(entry):
            owners.setdefault(legacy, set()).add(index)
    aligned = False
    for index, asset in enumerate(generated):
        if not isinstance(asset, dict):
            return False
        name = str(asset.get("name") or "").strip()
        if not _looks_like_prompt_name(name):
            continue
        indexes = owners.get(name)
        if not indexes:
            continue
        if indexes != {index}:
            return False
        aligned = True
    return aligned


def _positional_entry_names(entries, generated):
    """Entry names in list order, when they can safely label prompt-named assets.

    Assets are saved in list order, so a complete, unambiguous set of header
    names can replace prompt-derived names only when a surviving prompt name
    proves the cached lists belong to those assets (see `_order_alignment`).
    Anything uncertain returns no names at all.
    """
    if not _order_alignment(entries, generated):
        return []
    names = [str(entry.get("name") or "").strip() for entry in entries]
    if not all(names) or len(set(names)) != len(names):
        return []
    if any(name == "Untitled" or _looks_like_prompt_name(name) for name in names):
        return []
    if not all(
        isinstance(asset, dict) and _looks_like_prompt_name(asset.get("name"))
        for asset in generated
    ):
        return []
    return names


def _migrate_project_asset_names(project, names):
    """Migrate prompt-named saved assets to the writer's real names.

    Header-bearing writer entries are matched by their exact legacy prompt
    name, independent of asset order. The cached asset_list order fills assets
    whose prompt wording was rewritten, but only when a surviving prompt name
    proves that order belongs to these assets; duplicate legacy names are
    skipped rather than guessed. Complete current profiles are not proof of
    order either, so they never authorize a positional rename.
    """
    if not isinstance(project, dict) or not isinstance(names, dict):
        return project
    assets = project.get("assets")
    if not isinstance(assets, dict):
        return project
    for key in ("character_list", "prop_list", "location_list"):
        generated = assets.get(key)
        spec = names.get(key)
        if not isinstance(generated, list) or not generated:
            continue
        entries = []
        order = []
        if isinstance(spec, list):
            order = spec
        elif isinstance(spec, dict):
            entries = spec.get("entries") if isinstance(spec.get("entries"), list) else []
            order = spec.get("order") if isinstance(spec.get("order"), list) else []
        header_entries = [
            entry for entry in entries
            if isinstance(entry, dict)
            and str(entry.get("name") or "").strip()
            and str(entry.get("legacy_name") or "").strip()
        ]
        aligned = _order_alignment(entries, generated)
        if header_entries:
            by_legacy = {}
            ambiguous = set()
            for entry in header_entries:
                name = str(entry.get("name") or "").strip()
                if _looks_like_prompt_name(name):
                    continue
                for legacy in _entry_legacy_names(entry):
                    if legacy in by_legacy and by_legacy[legacy] != name:
                        ambiguous.add(legacy)
                    else:
                        by_legacy[legacy] = name
            for asset in generated:
                if not isinstance(asset, dict) or not _looks_like_prompt_name(asset.get("name")):
                    continue
                legacy = str(asset.get("name") or "").strip()
                if legacy in ambiguous:
                    continue
                name = by_legacy.get(legacy)
                if name:
                    asset["name"] = name
        # A re-run can change the prompt wording, so its saved asset names no
        # longer match verbatim. Only a surviving prompt name proves the
        # cached lists belong to these assets; without that proof a stale
        # generation (or freshly edited profile order) must not rename them.
        if not aligned:
            continue
        if len(order) == len(generated):
            fallback = order
        else:
            fallback = [str(entry.get("name") or "").strip() for entry in entries]
        clean = [str(name or "").strip() for name in fallback]
        if not clean or len(clean) != len(generated):
            continue
        if not all(clean) or len(set(clean)) != len(clean):
            continue
        if any(_looks_like_prompt_name(name) for name in clean):
            continue
        for asset, name in zip(generated, clean):
            if isinstance(asset, dict) and _looks_like_prompt_name(asset.get("name")):
                asset["name"] = name
    return project


# Reference inputs each node has wired to another node, keyed by workflow id
# and node id. The browser reports them when it registers or reconfigures a
# node, and a queued prompt refreshes them, so a card's connected flag is right
# even before the node has run.
#
# A node id only means something inside one workflow, and two workflows can
# share a project folder, so the key carries the workflow's own id: the one
# ComfyUI keeps on the graph and saves in the workflow JSON. An entry also
# records the project folder it was registered for, and a publish against a
# different folder does not trust it. The map is capped, so ids from closed
# workflows cannot pile up.
#
# A wiring report that cannot name its workflow is dropped: without that id
# the entry would be shared by every such workflow, and one workflow's wiring
# would show up in another. The folder still registers and its cards still
# republish, and a queued prompt still reports its own node's links.
_REFERENCE_WIRING = {}
_REFERENCE_WIRING_LIMIT = 128


def _reference_wiring_key(node_id, workflow_id):
    return (str(workflow_id or ""), str(node_id or ""))


def _queued_workflow_id():
    """The workflow id ComfyUI sent with the prompt being executed."""
    extra = getattr(getattr(FilmAuteurStudio, "hidden", None), "extra_pnginfo", None)
    workflow = extra.get("workflow") if isinstance(extra, dict) else None
    return str(workflow.get("id") or "") if isinstance(workflow, dict) else ""


def _current_reference_prompt():
    """The prompt being executed, when there is one."""
    return getattr(getattr(FilmAuteurStudio, "hidden", None), "prompt", None)


def _reference_project_key(project_path):
    """Compare project folders the way the files inside them are addressed."""
    root = _clean_project_path(project_path)
    return os.path.normcase(os.path.realpath(root)) if root else ""


def _remember_reference_wiring(node_id, names, project_root="", workflow_id=""):
    """Record which reference inputs the browser says are wired to this node."""
    node_id = str(node_id or "")
    if not node_id:
        return
    workflow_id = str(workflow_id or "")
    if not workflow_id:
        # A node id is only unique inside one workflow, so there is nothing to
        # key this registration by and no honest way to guess.
        return
    key = _reference_wiring_key(node_id, workflow_id)
    names = {str(name) for name in (names or []) if name}
    _REFERENCE_WIRING.pop(key, None)
    if not names:
        # The browser says this node has no wired reference sockets, so any
        # earlier registration for the same workflow and node id is gone.
        return
    _REFERENCE_WIRING[key] = (names, _reference_project_key(project_root))
    while len(_REFERENCE_WIRING) > _REFERENCE_WIRING_LIMIT:
        _REFERENCE_WIRING.pop(next(iter(_REFERENCE_WIRING)))


def _wired_socket_names(node_id, keys, project_root="", prompt_links=False,
                        workflow_id=None):
    """Inputs of this node that another node feeds.

    ComfyUI resolves inputs before calling execute, so a socket whose upstream
    produced nothing arrives as None even though it is wired. The API prompt
    still holds the link as [origin_node_id, output_slot], so a queued prompt is
    the freshest record; the wiring the browser registered covers the time
    before the node first runs.

    Only a publish that runs the current prompt may read its links. The node ids
    inside a prompt belong to the workflow that queued it, so a registration or
    UI publish for another workflow would otherwise inherit them. Reading them
    is opt-in, and the default is off, so a publish that forgets to ask cannot
    silently inherit an older workflow's links.
    """
    keys = set(keys)
    prompt = _current_reference_prompt() if prompt_links else None
    if workflow_id is None:
        # A publish that runs the queued prompt belongs to the workflow that
        # queued it, so its registration can be found under the same id.
        workflow_id = _queued_workflow_id() if prompt_links else ""
    key = _reference_wiring_key(node_id, workflow_id)
    registered = _REFERENCE_WIRING.get(key)
    if registered and registered[1] == _reference_project_key(project_root):
        wired = registered[0] & keys
    else:
        if registered:
            # Registered for another project folder, so it says nothing about
            # this node's sockets.
            _REFERENCE_WIRING.pop(key, None)
        wired = set()
    entry = (
        prompt.get(str(node_id))
        if prompt_links and isinstance(prompt, dict) else None
    )
    inputs = entry.get("inputs") if isinstance(entry, dict) else None
    if isinstance(inputs, dict):
        wired |= {
            key for key in keys
            if isinstance(inputs.get(key), (list, tuple)) and len(inputs[key]) == 2
        }
    return wired


def _publish_references(node_id, values, assets=None, keyframes=None, project_root="",
                        prompt_links=False, workflow_id=None, notice=None):
    """Send one card per reference slot, with generated assets or a temp thumbnail."""
    assets = assets if isinstance(assets, dict) else {}
    _migrate_asset_names(assets, values)
    _attach_missing_thumbnails(assets)
    keyframes = keyframes if isinstance(keyframes, list) else (assets.get("storyboards") or [])
    wired = _wired_socket_names(
        node_id, [slot[0] for slot in REFERENCE_SLOTS], project_root, prompt_links,
        workflow_id,
    )
    items = []
    for key, label, kind, tab in REFERENCE_SLOTS:
        generated = keyframes if key == "keyframes" else (assets.get(key) or [])
        if not isinstance(generated, list):
            generated = []
        item = {
            "key": key,
            "label": label,
            "kind": kind,
            "tab": tab,
            "url": None,
            "width": 0,
            "height": 0,
            "count": 0,
            "entries": 0,
            "names": [],
            "assets": generated,
            "connected": key in wired or values.get(key) is not None or bool(generated),
            "supplied": values.get(key) is not None,
        }
        if kind == "list":
            item.update(_list_preview(values.get(key)))
            item["entries"] = item["count"]
        if generated:
            first = generated[0] if isinstance(generated[0], dict) else {}
            item["url"] = first.get("url")
            item["thumb"] = first.get("thumb") or first.get("url")
            item["width"] = first.get("width", 0)
            item["height"] = first.get("height", 0)
            item["count"] = len(generated)
            item["connected"] = True
            if key == "keyframes":
                item["entries"] = len(generated)
                item["names"] = [
                    str(asset.get("name") or asset.get("shot_id") or "Keyframe")
                    for asset in generated if isinstance(asset, dict)
                ][:32]
        elif item["connected"] and kind != "list" and values.get(key) is not None:
            try:
                item.update(_save_reference_thumb(node_id, key, values[key], kind))
            except Exception as error:
                item["error"] = str(error)
                print("[FilmAuteurStudio] could not preview %s: %s" % (key, error))
        items.append(item)
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(
            "film_auteur_studio.references",
            {
                "node_id": node_id,
                "items": items,
                "audio_options": _audio_file_options(),
                # A Generate run with nothing to build leaves a notice here for
                # the editor; every other publish clears it.
                "notice": notice if isinstance(notice, dict) else None,
            },
        )
    except Exception as error:
        print("[FilmAuteurStudio] could not publish references: %s" % error)


def _save_reference_thumb(node_id, key, value, kind):
    """Write the first frame of a reference to ComfyUI's temp folder as JPEG."""
    import numpy as np
    from PIL import Image
    import folder_paths

    tensor = value
    count = 1
    if hasattr(tensor, "dim"):
        if tensor.dim() == 4:                       # [B,H,W,C] image batch
            count = max(1, int(tensor.shape[0]))
            frame = tensor[0]
        elif tensor.dim() == 3 and int(tensor.shape[-1]) in (1, 3, 4):
            frame = tensor                        # single HxWxC image
        elif tensor.dim() == 3:                   # [B,H,W] mask batch
            count = max(1, int(tensor.shape[0]))
            frame = tensor[0]
        elif tensor.dim() == 2:                   # single HxW mask
            frame = tensor
        else:
            raise ValueError("reference has shape %s" % (tuple(tensor.shape),))
    else:
        raise ValueError("reference is not a tensor")

    array = frame.detach().float().cpu().numpy()
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    elif array.ndim == 3 and array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    elif array.ndim == 3 and array.shape[-1] == 4:
        array = array[..., :3]
    if kind == "mask" and array.ndim == 3:
        array = np.repeat(array.max(axis=-1, keepdims=True), 3, axis=-1)
    height, width = int(array.shape[0]), int(array.shape[1])
    array = np.clip(array, 0.0, 1.0)
    image = Image.fromarray((array * 255.0).round().astype("uint8"), "RGB")
    image.thumbnail((512, 512))

    subfolder = "film_auteur_studio_refs"
    directory = os.path.join(folder_paths.get_temp_directory(), subfolder)
    os.makedirs(directory, exist_ok=True)
    safe_key = "".join(character for character in str(key) if character.isalnum() or character in "_-")
    name = "%s_%s_%s.jpg" % (
        "".join(character for character in str(node_id) if character.isalnum() or character == "_") or "node",
        safe_key,
        uuid.uuid4().hex[:8],
    )
    image.save(os.path.join(directory, name), "JPEG", quality=88)
    return {
        "url": "/view?filename=%s&subfolder=%s&type=temp" % (quote(name), quote(subfolder)),
        "width": width,
        "height": height,
        "count": count,
    }


def _resolve_custom_reference_target(project, key, name, hour=""):
    """Resolve one card's entry and the plate hours an upload fills.

    A place used at more than one time of day has one plate per hour. A card
    that already shows one of those plates names its hour, and only that plate
    is replaced. A card without an hour is the place itself, so its image
    fills every hour the place is used at instead of refusing the upload until
    the editor guesses an hour the card never showed.
    """
    name = " ".join(str(name or "").split()).strip()
    if not name:
        raise ValueError("choose a reference to fill")
    if key == "storyboards":
        shot = next(
            (item for item in (project.get("shots") or [])
             if isinstance(item, dict) and str(item.get("id") or "") == name),
            None,
        )
        if shot is None:
            raise ValueError("storyboard shot not found: %s" % name)
        return name, ()
    values = _recorded_reference_lists(project)
    entries = _list_entries(values.get(key))
    if key == "location_list":
        shots = [
            shot for shot in (project.get("shots") or [])
            if isinstance(shot, dict)
        ]
        entries = _location_plate_entries(
            entries, shots, _storyboard_scene_times(shots),
        )
    matches = [
        entry for entry in entries
        if entry.get("name") == name or name in _entry_legacy_names(entry)
    ]
    if not matches:
        raise ValueError("%s not found in %s" % (name, key))
    if key != "location_list":
        return name, ()
    target_hour = _normalise_time_of_day(hour)
    if target_hour:
        if not any(
            _normalise_time_of_day(entry.get("time_of_day")) == target_hour
            for entry in matches
        ):
            raise ValueError("%s not found in %s" % (name, key))
        return name, (target_hour,)
    hours = []
    for entry in matches:
        entry_hour = _normalise_time_of_day(entry.get("time_of_day"))
        if entry_hour and entry_hour not in hours:
            hours.append(entry_hour)
    return name, tuple(hours)


def _save_custom_reference(node_id, project, raw, *, key, name, hour="",
                           settings=None):
    """Copy a selected image into the project folder as its reference card.

    The uploaded file is only read: the project receives its own PNG and a
    thumbnail beside the generated assets, and the card is marked ``custom`` so
    later generation passes keep it. Only that card's retry replaces it. A
    place used at more than one time of day is one card per hour, so an untimed
    upload writes the same still once for each of its hours.
    """
    from PIL import Image

    key = str(key or "").strip()
    if key not in CUSTOM_REFERENCE_KEYS:
        raise ValueError("choose a character, prop, location or storyboard")
    if not isinstance(project, dict):
        raise ValueError("project is required")
    root = _clean_project_path(project.get("project_path"))
    if not root or not os.path.isdir(root):
        raise ValueError(
            "choose a project folder before loading a reference image"
        )
    name, target_hours = _resolve_custom_reference_target(project, key, name, hour)
    try:
        image = Image.open(_io_streams.BytesIO(raw))
        image.load()
        image = image.convert("RGB")
    except Exception as error:
        raise ValueError("the selected file is not an image: %s" % error) from error
    # One card is one file. A place used at several hours is several cards, so
    # its untimed upload writes the same still once per hour.
    variants = []
    if key == "storyboards":
        shot = next(
            (
                item for item in (project.get("shots") or [])
                if isinstance(item, dict) and str(item.get("id") or "") == name
            ),
            {},
        )
        label = str(shot.get("label") or name)
        tag = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
        variants.append((
            name, "", "custom_%s_%s.png" % (_safe_component(name, "shot"), tag),
            label,
        ))
        category = "storyboards"
    else:
        category = "location_images" if key == "location_list" else key
        plate_hours = target_hours if key == "location_list" else ()
        for plate_hour in plate_hours or ("",):
            identity_text = "%s|%s" % (name, plate_hour)
            tag = hashlib.sha1(identity_text.encode("utf-8")).hexdigest()[:8]
            variants.append((
                (name, plate_hour) if plate_hour else name,
                plate_hour,
                "custom_%s_%s.png" % (_safe_component(name, "reference"), tag),
                name,
            ))
    directory, subfolder = _output_paths(node_id, category, root)
    assets = project.get("assets")
    assets = assets if isinstance(assets, dict) else {}
    saved = []
    try:
        for identity, plate_hour, filename, label in variants:
            path = os.path.join(directory, filename)
            width, height = image.size
            asset = {
                "name": label,
                "width": int(width),
                "height": int(height),
                "count": 1,
                "custom": True,
            }
            image.save(path, "PNG")
            thumb_fields, _thumb_path = _thumbnail_record(
                directory, filename, subfolder, image,
            )
            record = _asset_record(directory, filename, subfolder)
            asset["url"] = record["url"]
            asset["file"] = record["file"]
            asset.update(thumb_fields)
            # A content digest, so changing the loaded picture changes the
            # reference hash a rendered shot records and the shot renders again.
            asset["hash"] = hashlib.sha256(raw).hexdigest()
            if key == "storyboards":
                asset["shot_id"] = name
                asset["kind"] = "image"
            elif key == "location_list":
                # A loaded place is a still, not an orbit clip: it still counts
                # as the place's finished reference and is attached by the
                # shot loader.
                asset["pipeline"] = LOCATION_PIPELINE
                asset["kind"] = "image"
                asset["image_file"] = asset["file"]
                asset["image_url"] = asset["url"]
                if plate_hour:
                    asset["time_of_day"] = plate_hour
            generated = [
                entry for entry in (assets.get(key) or [])
                if not isinstance(entry, dict)
                or _asset_identity(key, entry) != identity
            ]
            generated.append(asset)
            assets[key] = generated
            saved.append(asset)
    except OSError as error:
        raise ValueError("cannot save the reference image: %s" % error) from error
    project["assets"] = assets
    asset = saved[0]
    if key == "storyboards":
        shot = next(
            (
                item for item in (project.get("shots") or [])
                if isinstance(item, dict) and str(item.get("id") or "") == name
            ),
            None,
        )
        if shot is not None:
            shot["keyframe"] = asset["file"]
            shot["frame"] = asset["url"]
    if not isinstance(settings, dict) or not settings:
        try:
            settings = _read_project_payload(root).get("settings") or {}
        except Exception:
            settings = {}
    _write_project_file(root, project, settings)
    _publish_project(node_id, project)
    _publish_references(
        node_id, _recorded_reference_lists(project), assets=assets,
        keyframes=assets.get("storyboards") or [],
        project_root=root,
    )
    print(
        "[FilmAuteurStudio] loaded a stored image for %s: %s"
        % (key, label)
    )
    return {"asset": asset, "project": project}


# ---------------------------------------------------------------------------
# Project folder browser and local media route.
#
# The browser cannot read a native folder path, so the ComfyUI server lists
# directories for the picker. Media outside ComfyUI's output folder is served
# by an absolute path, but only after its project root was registered by the
# editor or by a queue. This keeps the route from becoming a general local-file
# reader.

_ROUTES_REGISTERED = False


def _filesystem_roots():
    roots = []
    if os.name == "nt":
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            candidate = letter + ":\\"
            if os.path.isdir(candidate):
                roots.append(candidate)
    else:
        roots.append(os.path.abspath(os.sep))
    home = os.path.abspath(os.path.expanduser("~"))
    if home and home not in roots:
        roots.insert(0, home)
    return roots


def _default_browse_path():
    try:
        import folder_paths
        output = os.path.abspath(folder_paths.get_output_directory())
        if os.path.isdir(output):
            return output
    except Exception:
        pass
    return os.path.abspath(os.path.expanduser("~"))


def _browse_directory(path, project_files=False):
    requested = _clean_project_path(path) or _default_browse_path()
    if not os.path.isdir(requested):
        raise ValueError("folder does not exist: %s" % requested)
    entries = []
    try:
        with os.scandir(requested) as listing:
            for entry in listing:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        entries.append({"name": entry.name, "path": os.path.abspath(entry.path)})
                    elif project_files and _looks_like_project_file(entry.path):
                        entries.append({
                            "name": entry.name,
                            "path": os.path.abspath(entry.path),
                            "kind": "file",
                        })
                except OSError:
                    continue
    except OSError as error:
        raise ValueError("cannot read folder %s: %s" % (requested, error)) from error
    # Folders first so the picker still reads as a folder tree; project files
    # are only listed when the Project Manager's load browser asks for them.
    entries.sort(key=lambda item: (item.get("kind") == "file", item["name"].lower()))
    parent = os.path.dirname(requested)
    if not parent or parent == requested:
        parent = ""
    return {
        "path": requested,
        "parent": parent,
        "directories": entries,
        "roots": _filesystem_roots(),
        "writable": os.access(requested, os.W_OK),
        "separator": os.sep,
    }


def _validated_folder_name(name):
    """Validate one folder name the way Windows and the browser agree on."""
    if not isinstance(name, str):
        raise ValueError("folder name must be text")
    folder = name.strip()
    if not folder:
        raise ValueError("folder name is required")
    if folder in (".", ".."):
        raise ValueError("invalid folder name")
    if any(character in '<>:"/|?*' + chr(92) or ord(character) < 32 for character in folder):
        raise ValueError("folder name contains characters that are not allowed")
    if folder.endswith("."):
        raise ValueError("folder name cannot end with a dot")
    if re.fullmatch(r"(?i)(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", folder):
        raise ValueError("folder name is reserved on Windows")
    return folder


def _create_project_folder(path, name):
    """Create one new folder inside an existing browsable folder."""
    parent = _clean_project_path(path) or _default_browse_path()
    if not os.path.isdir(parent):
        raise ValueError("parent folder does not exist: %s" % parent)
    folder = _validated_folder_name(name)
    target = os.path.abspath(os.path.join(parent, folder))
    if os.path.normcase(os.path.dirname(target)) != os.path.normcase(parent):
        raise ValueError("folder name cannot contain a path")
    try:
        os.makedirs(target, exist_ok=False)
    except FileExistsError as error:
        raise ValueError("a folder with that name already exists") from error
    except OSError as error:
        raise ValueError("cannot create folder: %s" % error) from error
    return {"path": target, "parent": parent, "created": True}


def _allowed_project_file(path):
    """Return the real path only when it lies under a registered project root."""
    real = os.path.realpath(os.path.abspath(path))
    for root in list(_PROJECT_ROOTS):
        try:
            if os.path.commonpath([os.path.normcase(real), os.path.normcase(root)]) == os.path.normcase(root):
                return real
        except (OSError, ValueError):
            continue
    return ""


def _clear_project_media(node_id, project_path):
    """Delete a project's generated media folders, keeping exported films.

    Each category folder is removed as a whole, not just the files the editor
    still references, so assets left behind by earlier runs leave storage too.
    """
    import shutil

    root = _clean_project_path(project_path)
    if root:
        # Only a folder the editor registered can have its media removed.
        directories = []
        if _allowed_project_file(root):
            directories = [
                os.path.join(root, *relative.split("/"))
                for category, relative in _PROJECT_SUBDIRS.items()
                if category != "exports"
            ]
    else:
        try:
            import folder_paths
            output = folder_paths.get_output_directory()
        except Exception as error:
            raise ValueError("ComfyUI's output folder is not available") from error
        base = os.path.join(
            output, "film_auteur_studio", _safe_component(node_id, "node"),
        )
        directories = [
            os.path.join(base, _safe_component(category, "assets"))
            for category in _PROJECT_SUBDIRS
            if category != "exports"
        ]
    removed = 0
    for directory in directories:
        if not os.path.isdir(directory):
            continue
        try:
            removed += sum(len(files) for _, _, files in os.walk(directory))
            shutil.rmtree(directory)
        except OSError as error:
            print("[FilmAuteurStudio] could not clear %s: %s" % (directory, error))
    return {"removed": removed}


#: The generated asset lists a reset wipes, by scope. A reset is the editor's
#: Reset button: it takes back the whole set so the next Generate run renders a
#: fresh batch, and it leaves the screenplay, the timeline and the renders alone.
_RESET_ASSET_KEYS = {
    "references": ("character_list", "prop_list", "location_list"),
    "storyboards": ("storyboards",),
}

#: The media folders behind each scope. A locked voice belongs to its
#: character reference, so the voices go with the references; so do the
#: location stills, which are written beside the location clips as an
#: intermediate and linger after the clip exists.
_RESET_MEDIA = {
    "references": (
        "character_list", "prop_list", "location_list", "character_audio",
        "location_images",
    ),
    "storyboards": ("storyboards",),
}


def _clear_asset_folders(node_id, project_path, categories):
    """Delete the media folders of one asset set, keeping every other folder.

    Each folder is removed as a whole, not only the files the current lists
    still name, so images from earlier runs (older names, hashes and seeds)
    leave storage too. The caller chooses the sets: a Reset leaves exports
    and rendered shots alone, while a new screenplay retires everything it
    generated except the exports.
    """
    import shutil

    root = _clean_project_path(project_path)
    if root:
        if not _allowed_project_file(root):
            # Only a folder the editor registered can have its media removed.
            return 0
        directories = [
            os.path.join(
                root,
                *(_PROJECT_SUBDIRS.get(category)
                  or "images/%s" % _safe_component(category, "assets")).split("/"),
            )
            for category in categories
        ]
    else:
        try:
            import folder_paths
            output = folder_paths.get_output_directory()
        except Exception as error:
            raise ValueError("ComfyUI's output folder is not available") from error
        base = os.path.join(
            output, "film_auteur_studio", _safe_component(node_id, "node"),
        )
        directories = [
            os.path.join(base, _safe_component(category, "assets"))
            for category in categories
        ]
    removed = 0
    for directory in directories:
        if not os.path.isdir(directory):
            continue
        try:
            removed += sum(len(files) for _, _, files in os.walk(directory))
            shutil.rmtree(directory)
        except OSError as error:
            print("[FilmAuteurStudio] could not clear %s: %s" % (directory, error))
    return removed


#: The generated media a new screenplay replaces. Exports are the finished
#: film, not working state, so they stay; everything else is rebuilt from
#: the new screenplay.
_RETIRED_SCREENPLAY_MEDIA = (
    "character_list", "prop_list", "location_list", "character_audio",
    "location_images", "storyboards", "segments", "latents", "voice_debug",
)


def _save_regenerated_project(project, payloads=None):
    """Save the regenerated film to its project folder before old media goes.

    The editor saves the project when it adopts the publish, but that save
    can arrive late or fail. The file the folder already holds still names
    the previous screenplay's clips and references, so retiring those files
    first would leave it pointing at media that no longer exists. Writing
    the regenerated project here makes the durable copy name the new film
    before anything is deleted.

    The settings the file already carries are kept as they are: a rewrite
    replaces the film, not the project's settings, and the queued node's
    widgets are no substitute for the choices the editor saved. The
    transient ``script_regenerated`` marker is dropped from the file; it
    only tells the open editor that this publish replaced the film.

    Returns True when the folder now holds the new film, or when there is
    no project folder to save to, and False when the save failed. The
    caller retires the previous screenplay's media only after a True: a
    file that still names those files has to keep them.
    """
    root = _clean_project_path(
        project.get("project_path") if isinstance(project, dict) else ""
    )
    # A folder that does not exist has no project file to leave stale, and
    # creating one here would only add a second empty project.
    if not root or not os.path.isdir(root):
        return True
    cache = payloads if isinstance(payloads, dict) else {}
    saved = _saved_project_payload(root, cache)
    settings = saved.get("settings") if isinstance(saved, dict) else None
    record = dict(project)
    # The marker belongs to the publish, not to the durable project: a file
    # that kept it would tell a later load the film had just been replaced.
    record.pop("script_regenerated", None)
    try:
        _write_project_file(
            root, record, settings if isinstance(settings, dict) else {},
        )
    except Exception as error:
        print(
            "[FilmAuteurStudio] could not save the regenerated project file, "
            "so the previous screenplay's media was kept: %s" % error
        )
        return False
    return True


def _retire_previous_screenplay(node_id, project):
    """Delete the media the previous screenplay generated.

    A write replaces the film. Leaving its references, storyboards, voices
    and finished clips on disk would let a later run or the Project Manager
    pick an old file back up, so the folders are removed as whole sets
    exactly like a Reset, and exports (the finished film) are kept.
    """
    root = project.get("project_path") if isinstance(project, dict) else ""
    try:
        removed = _clear_asset_folders(node_id, root, _RETIRED_SCREENPLAY_MEDIA)
    except Exception as error:
        print(
            "[FilmAuteurStudio] could not clear the previous screenplay's "
            "media: %s" % error
        )
        return 0
    if removed:
        print(
            "[FilmAuteurStudio] cleared %d file(s) from the previous "
            "screenplay" % removed
        )
    return removed


def _reset_generated_assets(*, node_id, project, assets, scope):
    """Wipe one generated asset set from the project, ComfyUI and disk."""
    scope = str(scope or "").strip().lower()
    keys = _RESET_ASSET_KEYS.get(scope)
    if keys is None:
        raise ValueError(
            "reset takes references or storyboards, not %s"
            % (scope or "nothing")
        )
    project_path = project.get("project_path") or ""
    root = _clean_project_path(project_path)
    # Reset takes the whole set, so every edit picture in the two image
    # folders is unreferenced. Remove them first, then remove the folders;
    # the scan also catches a file an earlier revert could not delete.
    edit_removed = 0
    if not root or _allowed_project_file(root):
        for key in keys:
            if key not in ("character_list", "prop_list"):
                continue
            try:
                directory, _subfolder = _output_paths(
                    node_id, key, project_path, create=False,
                )
            except Exception as error:
                print(
                    "[FilmAuteurStudio] could not scan %s for edit pictures: %s"
                    % (key, error)
                )
                continue
            edit_removed += _remove_edit_pictures(directory)
    removed = edit_removed + _clear_asset_folders(
        node_id, project_path, _RESET_MEDIA[scope],
    )
    for key in keys:
        assets[key] = []
    if scope == "storyboards":
        # A keyframe is also the shot's own storyboard record: with the file
        # gone the timeline has nothing to show, and the shot's render digest
        # no longer matches, so it renders from the fresh keyframe.
        for shot in project.get("shots") or []:
            if isinstance(shot, dict):
                shot.pop("keyframe", None)
                shot.pop("frame", None)
    project["assets"] = assets
    return removed


# ---------------------------------------------------------------------------
# Project Manager: the project file and the project registry.
#
# Every project is a folder that holds ``h3_project.json``: the timeline state
# plus a copy of every node setting, so a fresh workflow can open the project by
# file. The server also keeps a small registry in ComfyUI's user folder, so the
# Project Manager can list the projects this machine has created even when the
# workflow no longer remembers them.

PROJECT_FILE_NAME = "h3_project.json"
PROJECT_FILE_KIND = "triXope_h3_project"
_PROJECT_FILE_VERSION = 1
_PROJECT_THUMB_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")


def _project_file_path(project_path):
    root = _clean_project_path(project_path)
    return os.path.join(root, PROJECT_FILE_NAME) if root else ""


def _project_registry_file():
    """Where the Project Manager remembers the projects it created."""
    base = ""
    try:
        import folder_paths
        getter = getattr(folder_paths, "get_user_directory", None)
        if callable(getter):
            base = str(getter() or "")
        else:
            base = os.path.join(str(getattr(folder_paths, "base_path", "") or ""), "user")
    except Exception:
        base = ""
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".triXope")
    return os.path.join(base, "triXope", "h3_projects.json")


def _project_store_file():
    """Where the Project Manager remembers the one folder projects live in."""
    return os.path.join(os.path.dirname(_project_registry_file()), "h3_project_store.json")


def _model_settings_file():
    """Where the Models tab's choices live: one file for every project."""
    return os.path.join(os.path.dirname(_project_registry_file()), "h3_model_settings.json")


def _read_model_settings():
    """The machine-wide model choices, or an empty record when none are saved."""
    path = _model_settings_file()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    settings = data.get("settings") if isinstance(data, dict) else None
    return settings if isinstance(settings, dict) else {}


def _write_model_settings(settings):
    """Merge the Models tab's choices into the machine-wide file."""
    if not isinstance(settings, dict):
        raise ValueError("settings must be an object")
    path = _model_settings_file()
    merged = _read_model_settings()
    merged.update(settings)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        temporary = path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump({"version": 1, "settings": merged}, handle, indent=2)
        os.replace(temporary, path)
    except OSError as error:
        raise ValueError("cannot write the model settings file: %s" % error) from error
    return merged


def _default_projects_root():
    """The projects folder used until one is chosen, beside the registry."""
    return os.path.join(os.path.dirname(_project_registry_file()), "projects")


def _read_projects_root():
    """The chosen projects folder, or "" when the manager has never set one."""
    try:
        with open(_project_store_file(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    return _clean_project_path(data.get("root"))


def _write_projects_root(root):
    """Remember the single folder every project lives in."""
    root = _clean_project_path(root)
    if not root:
        raise ValueError("a projects folder is required")
    path = _project_store_file()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"version": 1, "root": root}, handle, indent=2)
    except OSError as error:
        raise ValueError("cannot save the projects folder: %s" % error) from error
    return root


def _projects_root():
    """The one folder that holds every project, created when first needed."""
    root = _read_projects_root() or _default_projects_root()
    try:
        os.makedirs(root, exist_ok=True)
    except OSError as error:
        raise ValueError("cannot create the projects folder %s: %s" % (root, error)) from error
    return root


def _read_project_registry():
    path = _project_registry_file()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return []
    raw = data.get("projects") if isinstance(data, dict) else data
    entries = []
    seen = set()
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        root = _clean_project_path(item.get("path"))
        if not root:
            continue
        key = os.path.normcase(os.path.realpath(root))
        if key in seen:
            continue
        seen.add(key)
        try:
            created = float(item.get("created") or 0)
        except (TypeError, ValueError):
            created = 0.0
        try:
            updated = float(item.get("updated") or 0)
        except (TypeError, ValueError):
            updated = 0.0
        entries.append({
            "path": root,
            "name": str(item.get("name") or os.path.basename(root) or "Project"),
            "created": created,
            "updated": updated,
        })
    return entries


def _write_project_registry(entries):
    path = _project_registry_file()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"version": 1, "projects": entries}, handle, indent=2)
    except OSError as error:
        print("[FilmAuteurStudio] could not write the project registry: %s" % error)


def _remember_project(root, name="", created=None, updated=None):
    """Add or refresh one project in the registry."""
    root = _clean_project_path(root)
    if not root:
        return
    key = os.path.normcase(os.path.realpath(root))
    previous = next(
        (entry for entry in _read_project_registry()
         if os.path.normcase(os.path.realpath(entry["path"])) == key),
        None,
    )
    now = time.time()
    entries = [
        entry for entry in _read_project_registry()
        if os.path.normcase(os.path.realpath(entry["path"])) != key
    ]
    entries.append({
        "path": root,
        "name": str(name or (previous or {}).get("name") or os.path.basename(root) or "Project"),
        "created": float(created or (previous or {}).get("created") or now),
        "updated": float(updated or now),
    })
    _write_project_registry(entries)


def _forget_project(root):
    root = _clean_project_path(root)
    if not root:
        return
    key = os.path.normcase(os.path.realpath(root))
    entries = _read_project_registry()
    kept = [
        entry for entry in entries
        if os.path.normcase(os.path.realpath(entry["path"])) != key
    ]
    if len(kept) != len(entries):
        _write_project_registry(kept)


def _looks_like_project_file(path):
    """True for a JSON file that holds a saved triXope project."""
    try:
        if not path.lower().endswith(".json") or not os.path.isfile(path):
            return False
        if os.path.getsize(path) > 64 * 1024 * 1024:
            return False
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    if isinstance(data.get("project"), dict):
        return True
    return isinstance(data.get("shots"), list)


def _read_project_payload(path):
    """Read a project file, or the ``h3_project.json`` inside a project folder."""
    target = _clean_project_path(path)
    if target and os.path.isdir(target):
        target = os.path.join(target, PROJECT_FILE_NAME)
    if not target or not os.path.isfile(target):
        raise ValueError("no project file at %s" % (target or path))
    if os.path.getsize(target) > 64 * 1024 * 1024:
        raise ValueError("project file is too large to be a triXope project")
    try:
        with open(target, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as error:
        raise ValueError("cannot read the project file: %s" % error) from error
    if not isinstance(data, dict):
        raise ValueError("this file does not contain a triXope project")
    project = data.get("project")
    if not isinstance(project, dict):
        # A file holding only the timeline (an exported project_json) still opens.
        project = data if isinstance(data.get("shots"), list) else None
    if not isinstance(project, dict):
        raise ValueError("this file does not contain a triXope project")
    root = os.path.dirname(target)
    project = _rebase_project_paths(project, root)
    project = dict(project)
    project["project_path"] = root
    name = str(
        data.get("name") or project.get("name")
        or os.path.basename(root) or "Project"
    )
    project["name"] = name
    settings = data.get("settings")
    _register_project_root(root)
    return {
        "path": root,
        "file": target,
        "name": name,
        "project": project,
        "settings": settings if isinstance(settings, dict) else {},
    }


def _state_for_new_screenplay(state):
    """The project state a freshly written screenplay plans from.

    Writing a screenplay replaces the film, not only its text. Everything
    the previous screenplay produced -- its shots with their renders,
    edits, seeds and recorded prompts, and every generated reference,
    storyboard and clip -- belongs to that screenplay. A new plan must
    start without them, so it cannot hand shot_001 the old shot_001's
    description or finished clip. The folder, name, tracks, adjustment
    layer and view state stay: they belong to the project, not the script.
    """
    cleared = dict(state) if isinstance(state, dict) else {}
    cleared["shots"] = []
    cleared["order"] = []
    cleared["selected"] = None
    cleared["playhead"] = 0.0
    cleared["assets"] = {}
    cleared["deleted_shots"] = []
    return cleared


def _write_record_plans_a_film(written):
    """True when a completed write carries the shot list a timeline is planned from.

    The writer returns every output blank when its text model produced nothing:
    no screenplay, no shot list, no cast, no props and no locations. That record
    cannot plan a film, and taking it would replace the timeline with a single
    default shot and empty the reference lists, so it never becomes the
    project's own record.
    """
    if not isinstance(written, dict):
        return False
    return bool(str(written.get("shot_list") or "").strip())


def _has_written_record(project):
    """True when a project carries the writer's locked screenplay and lists."""
    write = project.get("write") if isinstance(project, dict) else None
    if not isinstance(write, dict) or not write:
        return False
    if (str(write.get("script") or "").strip()
            or str(write.get("shot_list") or "").strip()):
        return True
    lists = write.get("lists")
    return isinstance(lists, dict) and any(
        str(value or "").strip() for value in lists.values()
    )


def _saved_project_payload(path, cache):
    """The project file's payload, read at most once per run.

    ``cache`` belongs to the run, so a run that repairs both its write record
    and its assets parses the file once, and a run that needs neither never
    opens it. A file that cannot be read is remembered as None, so a run does
    not try again for the same file.
    """
    if not path:
        return None
    if path in cache:
        return cache[path]
    try:
        payload = _read_project_payload(path)
    except (OSError, ValueError):
        payload = None
    cache[path] = payload
    return payload


def _needs_saved_assets(project, values, assets):
    """True when the project file could still repair something this run uses.

    The file only supplies what the queued copy lacks: a reference or keyframe
    the inputs ask for that the copy has no entry for, or the finished state of
    a clip the copy does not report as rendered. A copy that already carries
    every one of them has nothing to adopt, so its run never reads the file.
    """
    if not isinstance(project, dict) or not isinstance(assets, dict):
        return True
    wanted = {
        key: [entry["name"] for entry in _list_entries(values.get(key))]
        for key in ("character_list", "prop_list", "location_list")
    }
    for key, identities in wanted.items():
        have = {
            str(asset.get("name") or "")
            for asset in (assets.get(key) or [])
            if isinstance(asset, dict)
        }
        if any(identity and identity not in have for identity in identities):
            return True
    have_frames = {
        str(asset.get("shot_id") or "")
        for asset in (assets.get("storyboards") or [])
        if isinstance(asset, dict)
    }
    for shot in project.get("shots") or []:
        if not isinstance(shot, dict):
            continue
        if str(shot.get("id") or "") not in have_frames:
            return True
        if shot.get("status") != "rendered":
            return True
    return False


def _write_record_lacks_lists(write):
    """True when a write record is missing one of the three reference lists.

    Only a missing list is repairable: a record that carries an empty text for a
    list has already said that list names nothing, and another record's entries
    would contradict it.
    """
    lists = write.get("lists") if isinstance(write, dict) else None
    if not isinstance(lists, dict):
        return True
    return any(
        lists.get(key) is None
        for key in ("character_list", "prop_list", "location_list")
    )


def _restore_written_record(state, payloads=None):
    """Put the project file's locked write record on a workflow copy that lost it.

    The project file in the project folder is written after every change, so it
    holds the screenplay and the writer's reference lists even when the project
    JSON travelling with the workflow no longer does. Every run adopts that
    record back before planning, and publishes it to the editor with the project.
    A copy that kept its record but lost some of its lists takes those lists
    from the file, so the reference bins and Generate references always read
    the lists the project locked.
    """
    if not isinstance(state, dict):
        return state
    complete = _has_written_record(state)
    # The file is the durable copy, not a second source of truth: a copy that
    # already carries every list has nothing to repair, so its run never reads
    # or parses the file.
    if complete and not _write_record_lacks_lists(state.get("write")):
        return state
    path = _clean_project_path(state.get("project_path"))
    if not path:
        return state
    payload = _saved_project_payload(
        path, payloads if isinstance(payloads, dict) else {},
    )
    if not isinstance(payload, dict):
        return state
    saved = payload.get("project")
    if not isinstance(saved, dict) or not _has_written_record(saved):
        return state
    if not complete:
        state["write"] = saved["write"]
        return state
    # The copy has a record, and it can still be missing the lists: a record
    # saved before they were part of it, or one a merge dropped them from. The
    # file's record is the durable one, so its lists fill that gap and the
    # reference cards and generation stop asking for a screenwriter list the
    # project already holds.
    write = state["write"]
    write["lists"] = _fill_missing_lists(
        write.get("lists"), (saved.get("write") or {}).get("lists"),
    )
    return state


def _write_project_file(root, project, settings=None, name=""):
    """Write the project file at the root of the chosen project folder."""
    target_root = _project_root(root)
    target = os.path.join(target_root, PROJECT_FILE_NAME)
    previous = {}
    if os.path.isfile(target):
        try:
            with open(target, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            previous = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            previous = {}
    record = dict(project) if isinstance(project, dict) else {}
    previous_project = (
        previous.get("project") if isinstance(previous.get("project"), dict) else {}
    )
    # A project JSON that arrives without its locked write record must not erase
    # the one the file already holds: a workflow copy can open without it, and
    # the file is the durable copy of the screenplay and its reference lists.
    if (record.get("shots") and not _has_written_record(record)
            and _has_written_record(previous_project)):
        record["write"] = previous_project["write"]
    label = str(
        name or record.get("name") or os.path.basename(target_root) or "Project"
    ).strip() or "Project"
    now = time.time()
    record["name"] = label
    record["project_path"] = target_root
    record["updated"] = now
    # Switching a character back to "No voice ref" only reaches the server as a
    # project save, so the locked clip is dropped here: the WAV leaves the disk
    # and the record stops naming it.
    _register_project_root(target_root)
    try:
        _discard_unused_voices(record.get("assets"))
    except Exception as error:
        print("[FilmAuteurStudio] could not prune unused voices: %s" % error)
    payload = {
        "kind": PROJECT_FILE_KIND,
        "version": _PROJECT_FILE_VERSION,
        "name": label,
        "created": float(previous.get("created") or now),
        "updated": now,
        "settings": settings if isinstance(settings, dict) else {},
        "project": record,
    }
    temporary = target + ".tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        os.replace(temporary, target)
    except OSError as error:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise ValueError("cannot write the project file: %s" % error) from error
    _remember_project(target_root, label, created=payload["created"], updated=now)
    return payload


def _project_thumbnail(root, project):
    """First still in the project that can stand in for it in the manager."""
    candidates = []
    shots = project.get("shots")
    for shot in shots if isinstance(shots, list) else []:
        if isinstance(shot, dict):
            candidates.extend(shot.get(field) for field in ("thumb", "keyframe", "frame"))
    assets = project.get("assets") if isinstance(project.get("assets"), dict) else {}
    for key in ("storyboards", "character_list", "prop_list", "location_list"):
        generated = assets.get(key)
        for asset in generated if isinstance(generated, list) else []:
            if isinstance(asset, dict):
                candidates.append(asset.get("file"))
    # Last resort: any still already written under images/.
    images = os.path.join(root, "images")
    if os.path.isdir(images):
        for directory, _subdirs, files in os.walk(images):
            stills = [
                name for name in sorted(files)
                if name.lower().endswith(_PROJECT_THUMB_EXTENSIONS)
            ]
            if stills:
                candidates.append(os.path.join(directory, stills[0]))
                break
    for candidate in candidates:
        path = _asset_path({"file": candidate}) if candidate else ""
        if not path or not os.path.isfile(path):
            continue
        if os.path.splitext(path)[1].lower() not in _PROJECT_THUMB_EXTENSIONS:
            continue
        if _allowed_project_file(path):
            return _versioned_asset_url(_project_asset_url(path), path)
    return ""


def _project_summary(root, fallback_name=""):
    """One Project Manager card: name, counters and a thumbnail."""
    target = os.path.join(root, PROJECT_FILE_NAME)
    summary = {
        "path": root,
        "file": target,
        "name": str(fallback_name or os.path.basename(root) or "Project"),
        "exists": os.path.isfile(target),
        "shots": 0,
        "duration": 0.0,
        "created": 0.0,
        "updated": os.path.getmtime(root) if os.path.isdir(root) else 0.0,
        "thumbnail": "",
    }
    if not summary["exists"]:
        return summary
    _register_project_root(root)
    try:
        with open(target, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return summary
    if not isinstance(data, dict):
        return summary
    project = data.get("project") if isinstance(data.get("project"), dict) else {}
    project = _rebase_project_paths(project, root)
    shots = project.get("shots") if isinstance(project.get("shots"), list) else []
    duration = project.get("duration")
    created = data.get("created")
    updated = data.get("updated")
    summary.update({
        "name": str(data.get("name") or project.get("name") or summary["name"]),
        "shots": len(shots),
        "duration": float(duration) if isinstance(duration, (int, float)) else 0.0,
        "created": float(created) if isinstance(created, (int, float)) else 0.0,
        "updated": float(updated) if isinstance(updated, (int, float)) else summary["updated"],
    })
    try:
        summary["thumbnail"] = _project_thumbnail(root, project)
    except Exception as error:
        print("[FilmAuteurStudio] could not build a project thumbnail: %s" % error)
    return summary


def _list_projects():
    """Every project the registry knows, newest first, missing ones last."""
    projects = []
    seen = set()
    for entry in _read_project_registry():
        root = entry["path"]
        key = os.path.normcase(os.path.realpath(root))
        if key in seen:
            continue
        seen.add(key)
        summary = _project_summary(root, entry.get("name"))
        summary["name"] = str(entry.get("name") or summary["name"])
        summary["created"] = entry.get("created") or summary["created"]
        projects.append(summary)
    projects.sort(key=lambda item: (
        item.get("exists") is not True,
        -float(item.get("updated") or 0),
    ))
    return projects


def _create_h3_project(name):
    """Create a project folder named for the project, in the projects folder."""
    folder = _validated_folder_name(name)
    parent = _projects_root()
    target = os.path.abspath(os.path.join(parent, folder))
    if os.path.normcase(os.path.dirname(target)) != os.path.normcase(os.path.abspath(parent)):
        raise ValueError("the project name cannot contain a path")
    if os.path.exists(target):
        if os.path.isfile(os.path.join(target, PROJECT_FILE_NAME)):
            raise ValueError("a project named %s already exists in that folder" % folder)
        raise ValueError("a folder named %s already exists in that folder" % folder)
    try:
        os.makedirs(target, exist_ok=False)
    except FileExistsError as error:
        raise ValueError("a folder with that name already exists") from error
    except OSError as error:
        raise ValueError("cannot create the project folder: %s" % error) from error
    for relative in _PROJECT_SUBDIRS.values():
        os.makedirs(os.path.join(target, *relative.split("/")), exist_ok=True)
    now = time.time()
    project = {
        "version": 1,
        "name": folder,
        "project_path": target,
        "fps": 24,
        "shots": [],
        "order": [],
        "assets": {},
        "duration": 0,
        "playhead": 0,
        "zoom": 48,
        "selected": None,
        "updated": now,
    }
    payload = _write_project_file(target, project, {}, folder)
    return {
        "path": target,
        "file": os.path.join(target, PROJECT_FILE_NAME),
        "name": folder,
        "project": payload["project"],
        "settings": {},
    }


def _known_project_folders():
    """Every project folder the manager owns: the registry plus the projects folder."""
    folders = []
    seen = set()

    def add(root, name=""):
        root = _clean_project_path(root)
        if not root:
            return
        key = os.path.normcase(os.path.realpath(root))
        if key in seen:
            return
        seen.add(key)
        folders.append({
            "path": root,
            "name": str(name or os.path.basename(root) or "Project"),
        })

    for entry in _read_project_registry():
        add(entry.get("path"), entry.get("name"))
    current = _read_projects_root() or _default_projects_root()
    try:
        with os.scandir(current) as listing:
            for entry in listing:
                try:
                    if (entry.is_dir(follow_symlinks=False)
                            and os.path.isfile(os.path.join(entry.path, PROJECT_FILE_NAME))):
                        add(entry.path)
                except OSError:
                    continue
    except OSError:
        pass
    return folders


def _rebase_project_strings(value, old_root, new_root):
    """Rewrite the paths inside a project that name its previous folder.

    A project file stores absolute asset paths and the file URLs built from
    them, so moving its folder has to carry those across too. The URL form is
    percent-encoded, which is why the encoded root is rewritten as well.
    """
    variants = []
    olds = set()
    for old, new, boundary in (
        (old_root, new_root, r"(?=$|[/\\])"),
        (old_root.replace(os.sep, "/"), new_root.replace(os.sep, "/"), r"(?=$|/)"),
        (quote(old_root, safe=""), quote(new_root, safe=""), r"(?=$|%2[fF]|%5[cC])"),
    ):
        if old and new and old != new and old not in olds:
            olds.add(old)
            variants.append((old, new, boundary))

    def rebase(item):
        if isinstance(item, str):
            for old, new, boundary in variants:
                item = re.sub(re.escape(old) + boundary, lambda _match: new, item)
            return item
        if isinstance(item, list):
            return [rebase(entry) for entry in item]
        if isinstance(item, dict):
            return {key: rebase(entry) for key, entry in item.items()}
        return item

    return rebase(value)


def _rebase_project_paths(project, root):
    """Point a project's stored paths at the folder it lives in now.

    Only a folder that no longer exists is rewritten: a project file copied
    somewhere else keeps naming the folder its assets still live in.
    """
    if not isinstance(project, dict):
        return project
    previous = _clean_project_path(project.get("project_path"))
    root = _clean_project_path(root)
    if not previous or not root:
        return project
    if os.path.normcase(previous) == os.path.normcase(root):
        return project
    if os.path.isdir(previous):
        return project
    return _rebase_project_strings(project, previous, root)


def _rewrite_moved_project_file(root, old_root):
    """Rewrite a moved project file's stored paths, now that it has moved.

    The move is what makes the old folder disappear, so this is the one point
    where every absolute path in the file is known to be stale.
    """
    target = os.path.join(root, PROJECT_FILE_NAME)
    try:
        with open(target, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return
    if not isinstance(data, dict):
        return
    rebased = _rebase_project_strings(data, old_root, root)
    if not isinstance(rebased, dict) or rebased == data:
        return
    temporary = target + ".tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(rebased, handle, indent=2)
        os.replace(temporary, target)
    except OSError as error:
        try:
            os.remove(temporary)
        except OSError:
            pass
        print("[FilmAuteurStudio] could not rewrite the moved project %s: %s" % (target, error))


def _move_projects_root(new_root):
    """Move every project folder into a new projects folder and remember it there."""
    import shutil

    target = _clean_project_path(new_root)
    if not target:
        raise ValueError("a projects folder is required")
    previous = _read_projects_root() or _default_projects_root()
    if os.path.normcase(os.path.realpath(target)) == os.path.normcase(os.path.realpath(previous)):
        _write_projects_root(target)
        return {
            "root": target,
            "previous": previous,
            "moved": [],
            "projects": _list_projects(),
        }
    target_real = os.path.normcase(os.path.realpath(target))
    folders = [
        entry for entry in _known_project_folders()
        if os.path.isdir(entry["path"])
    ]
    # Checked before the folder is created, so a refused move leaves no trace.
    for entry in folders:
        source_real = os.path.normcase(os.path.realpath(entry["path"]))
        if target_real == source_real or target_real.startswith(source_real + os.sep):
            raise ValueError("the projects folder cannot be inside a project")
    try:
        os.makedirs(target, exist_ok=True)
    except OSError as error:
        raise ValueError("cannot create the new projects folder: %s" % error) from error
    if not os.path.isdir(target):
        raise ValueError("the projects folder is not a folder: %s" % target)
    if not os.access(target, os.W_OK):
        raise ValueError("the projects folder is not writable: %s" % target)
    plan = []
    planned = set()
    for entry in folders:
        source = entry["path"]
        source_real = os.path.normcase(os.path.realpath(source))
        if os.path.normcase(os.path.realpath(os.path.dirname(source))) == target_real:
            # This project already lives in the new folder.
            continue
        destination = os.path.join(target, entry["name"])
        key = os.path.normcase(os.path.realpath(destination))
        if key in planned:
            raise ValueError("two projects would share the folder %s" % destination)
        planned.add(key)
        if os.path.exists(destination):
            raise ValueError("%s already exists in the new projects folder" % destination)
        plan.append((source, destination))
    done = []
    try:
        for source, destination in plan:
            shutil.move(source, destination)
            _PROJECT_ROOTS.discard(os.path.normcase(os.path.realpath(source)))
            _rewrite_moved_project_file(destination, source)
            done.append((source, destination))
    except (OSError, shutil.Error) as error:
        for source, destination in reversed(done):
            try:
                shutil.move(destination, source)
                _register_project_root(source)
            except (OSError, shutil.Error):
                continue
        raise ValueError("cannot move the projects: %s" % error) from error
    moved = {
        os.path.normcase(os.path.realpath(source)): destination
        for source, destination in plan
    }
    entries = []
    seen = set()
    for entry in _read_project_registry():
        source = _clean_project_path(entry.get("path"))
        destination = moved.get(os.path.normcase(os.path.realpath(source))) if source else None
        entry = dict(entry, path=destination) if destination else entry
        key = os.path.normcase(os.path.realpath(entry["path"]))
        if key in seen:
            continue
        seen.add(key)
        entries.append(entry)
    for _source, destination in plan:
        key = os.path.normcase(os.path.realpath(destination))
        if key in seen:
            continue
        seen.add(key)
        entries.append({
            "path": destination,
            "name": os.path.basename(destination),
            "created": 0.0,
            "updated": 0.0,
        })
    _write_project_registry(entries)
    _write_projects_root(target)
    for _source, destination in plan:
        _register_project_root(destination)
    return {
        "root": target,
        "previous": previous,
        "moved": [{"from": source, "to": destination} for source, destination in plan],
        "projects": _list_projects(),
    }


def _delete_h3_project(path):
    """Delete a project folder, everything it created, and its registry entry."""
    import shutil

    root = _clean_project_path(path)
    if not root:
        raise ValueError("a project path is required")
    if not os.path.isdir(root):
        _forget_project(root)
        return {"deleted": False, "removed": 0, "path": root}
    if not os.path.isfile(os.path.join(root, PROJECT_FILE_NAME)):
        raise ValueError(
            "this folder is not a triXope project; %s is missing" % PROJECT_FILE_NAME
        )
    home = os.path.expanduser("~")
    forbidden = {os.path.normcase(os.path.realpath(os.sep))}
    if home:
        forbidden.add(os.path.normcase(os.path.realpath(home)))
    if os.path.normcase(os.path.realpath(root)) in forbidden:
        raise ValueError("refusing to delete %s" % root)
    removed = sum(len(files) for _directory, _subdirs, files in os.walk(root))
    try:
        shutil.rmtree(root)
    except OSError as error:
        raise ValueError("cannot delete the project folder: %s" % error) from error
    _PROJECT_ROOTS.discard(os.path.normcase(os.path.realpath(root)))
    _forget_project(root)
    return {"deleted": True, "removed": removed, "path": root}


def _monitor_disk_path(project_path=""):
    """The folder whose drive the strip reports: the project, or the projects root."""
    try:
        root = _clean_project_path(project_path) or _projects_root()
    except (OSError, ValueError):
        root = _clean_project_path(project_path)
    while root and not os.path.isdir(root):
        parent = os.path.dirname(root)
        if parent == root:
            return ""
        root = parent
    return root if root and os.path.isdir(root) else ""


#: The strip polls every few seconds, and more than one open studio can ask at
#: once. One sample is reused for a moment so the server does one reading.
_SYSTEM_STATS_CACHE = {"at": 0.0, "key": None, "payload": None}
_SYSTEM_STATS_CACHE_SECONDS = 2.0


def _cached_system_stats(project_path=""):
    """One stats sample, shared by every poll inside the cache window."""
    now = time.monotonic()
    key = os.path.normcase(os.path.abspath(_clean_project_path(project_path) or ""))
    cache = _SYSTEM_STATS_CACHE
    payload = cache.get("payload")
    age = now - float(cache.get("at") or 0.0)
    if (payload is not None and cache.get("key") == key
            and age < _SYSTEM_STATS_CACHE_SECONDS):
        return payload
    payload = _system_stats_payload(project_path)
    cache.update({"at": now, "key": key, "payload": payload})
    return payload


def _system_stats_payload(project_path=""):
    """CPU, project-drive, RAM and VRAM figures for the studio's monitor strip."""
    import shutil

    stats = {
        "cpu_percent": None,
        "disk_free": None,
        "disk_total": None,
        "disk_path": "",
        "ram_used": None,
        "ram_total": None,
        "vram_used": None,
        "vram_total": None,
    }
    try:
        import psutil
    except Exception:
        psutil = None
    if psutil is not None:
        try:
            # A short blocking sample reads the same on any worker thread. The
            # no-interval form starts at 0% on each new thread, and this route
            # runs in the executor, so its thread can differ every poll.
            stats["cpu_percent"] = round(float(psutil.cpu_percent(interval=0.2)), 1)
        except Exception:
            pass
        try:
            memory = psutil.virtual_memory()
            total = int(getattr(memory, "total", 0) or 0)
            available = int(getattr(memory, "available", 0) or 0)
            if total:
                stats["ram_total"] = total
                stats["ram_used"] = max(0, total - available)
        except Exception:
            pass
    disk_path = _monitor_disk_path(project_path)
    if disk_path:
        try:
            usage = shutil.disk_usage(disk_path)
        except OSError:
            usage = None
        if usage is not None:
            stats["disk_path"] = disk_path
            stats["disk_free"] = int(usage.free)
            stats["disk_total"] = int(usage.total)
    try:
        import torch
        read_memory = None
        if torch.cuda.is_available():
            read_memory = torch.cuda.mem_get_info
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            read_memory = torch.xpu.mem_get_info
        if read_memory is not None:
            free, total = read_memory()
            stats["vram_total"] = int(total)
            stats["vram_used"] = max(0, int(total) - int(free))
    except Exception:
        pass
    return stats


def _register_routes():
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    from aiohttp import web
    from server import PromptServer

    existing = {getattr(route, "path", None) for route in PromptServer.instance.routes}

    if "/film_auteur_studio/browse" not in existing:
        @PromptServer.instance.routes.get("/film_auteur_studio/browse")
        async def browse_project_folder(request: web.Request) -> web.Response:
            try:
                payload = _browse_directory(
                    request.query.get("path", ""),
                    project_files=request.query.get("files") == "project",
                )
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            return web.json_response(payload, headers={"Cache-Control": "no-store"})

    if "/film_auteur_studio/system_stats" not in existing:
        @PromptServer.instance.routes.get("/film_auteur_studio/system_stats")
        async def read_system_stats(request: web.Request) -> web.Response:
            import asyncio
            # A network drive can wait, so the sample runs off the event loop.
            stats = await asyncio.get_running_loop().run_in_executor(
                None, _cached_system_stats, request.query.get("path", ""),
            )
            return web.json_response(stats, headers={"Cache-Control": "no-store"})

    if "/film_auteur_studio/create_folder" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/create_folder")
        async def create_project_folder(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "folder request must be JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "folder request must be an object"}, status=400)
            try:
                payload = _create_project_folder(body.get("path"), body.get("name"))
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            return web.json_response(payload, headers={"Cache-Control": "no-store"})

    if "/film_auteur_studio/register_project" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/register_project")
        async def register_project_folder(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "registration must be JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "registration must be an object"}, status=400)
            root = _clean_project_path(body.get("path"))
            if not root or not os.path.isdir(root):
                return web.json_response({"error": "project folder does not exist"}, status=400)
            node_id = str(body.get("node_id") or "")
            workflow_id = str(body.get("workflow_id") or "")
            wired = body.get("wired")
            # A node id only means something inside a workflow, so a report
            # without the workflow's id is not stored: _remember_reference_
            # wiring refuses to key it. The folder below is registered and its
            # cards republished either way, because that is what this node's
            # previews and file access need before it is first queued.
            if isinstance(wired, list):
                _remember_reference_wiring(node_id, wired, root, workflow_id)
            _register_project_root(root)
            if node_id:
                # Open the project's cards now, so nothing has to wait for a queue
                # to learn which reference inputs are wired.
                try:
                    project = _read_project_payload(root).get("project") or {}
                    assets = project.get("assets") if isinstance(project.get("assets"), dict) else {}
                    _publish_references(
                        node_id, _recorded_reference_lists(project), assets=assets,
                        keyframes=assets.get("storyboards") or [],
                        project_root=root,
                        workflow_id=workflow_id,
                        # The last queue belongs to whichever workflow ran
                        # before, so its links say nothing about this one
                        # and are not read here.
                    )
                except Exception as error:
                    print("[FilmAuteurStudio] could not publish the project's references: %s" % error)
            return web.json_response({"path": root, "registered": True})

    if "/film_auteur_studio/clear_project" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/clear_project")
        async def clear_project_media(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "clear request must be JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "clear request must be an object"}, status=400)
            try:
                payload = _clear_project_media(
                    body.get("node_id"), body.get("project_path"),
                )
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            return web.json_response(payload, headers={"Cache-Control": "no-store"})

    if "/film_auteur_studio/text_models" not in existing:
        @PromptServer.instance.routes.get("/film_auteur_studio/text_models")
        async def read_text_models(request: web.Request) -> web.Response:
            # The Models tab asks as it opens, so an Ollama model installed
            # after ComfyUI started still appears without a reload.
            return web.json_response(
                {
                    "models": _text_clip_names(refresh=True),
                    "ollama_url": _ollama_url(),
                },
                headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/model_settings" not in existing:
        @PromptServer.instance.routes.get("/film_auteur_studio/model_settings")
        async def read_model_settings(request: web.Request) -> web.Response:
            return web.json_response(
                {"settings": _read_model_settings()},
                headers={"Cache-Control": "no-store"},
            )

        @PromptServer.instance.routes.post("/film_auteur_studio/model_settings")
        async def write_model_settings(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "settings request must be JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "settings request must be an object"}, status=400)
            try:
                settings = _write_model_settings(body.get("settings"))
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            return web.json_response(
                {"settings": settings}, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/ntfy_test" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/ntfy_test")
        async def test_ntfy_alert(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "test request must be JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "test request must be an object"}, status=400)
            topic = str(body.get("topic") or "").strip()
            if not topic:
                return web.json_response({"error": "enter an ntfy topic first"}, status=400)
            if not _ntfy_endpoint(topic):
                return web.json_response(
                    {"error": "topic must use only letters, numbers, underscores and hyphens"},
                    status=400,
                )
            import asyncio
            sent = await asyncio.get_running_loop().run_in_executor(
                None, _send_ntfy_alert, topic,
                "Test alert from Film Auteur Studio.", "Test alert",
            )
            if not sent:
                return web.json_response(
                    {"sent": False, "error": "could not reach ntfy.sh"}, status=502,
                )
            return web.json_response(
                {"sent": True}, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/projects" not in existing:
        @PromptServer.instance.routes.get("/film_auteur_studio/projects")
        async def list_projects(request: web.Request) -> web.Response:
            return web.json_response(
                {"projects": _list_projects()},
                headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/projects/store" not in existing:
        @PromptServer.instance.routes.get("/film_auteur_studio/projects/store")
        async def read_projects_store(request: web.Request) -> web.Response:
            try:
                root = _projects_root()
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            return web.json_response({"root": root}, headers={"Cache-Control": "no-store"})

        @PromptServer.instance.routes.post("/film_auteur_studio/projects/store")
        async def change_projects_store(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "projects folder request must be JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "projects folder request must be an object"}, status=400)
            try:
                payload = _move_projects_root(body.get("root"))
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            return web.json_response(payload, headers={"Cache-Control": "no-store"})

    if "/film_auteur_studio/projects/create" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/projects/create")
        async def create_project(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "project request must be JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "project request must be an object"}, status=400)
            try:
                payload = _create_h3_project(body.get("name"))
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            return web.json_response(payload, headers={"Cache-Control": "no-store"})

    if "/film_auteur_studio/projects/load" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/projects/load")
        async def load_project(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "project request must be JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "project request must be an object"}, status=400)
            try:
                payload = _read_project_payload(body.get("path"))
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            return web.json_response(payload, headers={"Cache-Control": "no-store"})

    if "/film_auteur_studio/projects/prompts" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/projects/prompts")
        async def project_prompts(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response(
                    {"error": "prompt request must be JSON"}, status=400,
                )
            try:
                payload = _planned_prompt_payload(body)
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            except RuntimeError as error:
                return web.json_response({"error": str(error)}, status=500)
            return web.json_response(
                payload, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/projects/save" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/projects/save")
        async def save_project(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "project request must be JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "project request must be an object"}, status=400)
            try:
                reply = _save_project_with_prompts(body)
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            except RuntimeError as error:
                return web.json_response({"error": str(error)}, status=400)
            return web.json_response(
                reply, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/projects/delete" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/projects/delete")
        async def delete_project(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "project request must be JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "project request must be an object"}, status=400)
            try:
                payload = _delete_h3_project(body.get("path"))
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            return web.json_response(payload, headers={"Cache-Control": "no-store"})

    if "/film_auteur_studio/reference_upload" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/reference_upload")
        async def upload_reference_image(request: web.Request) -> web.Response:
            import asyncio

            try:
                form = await request.post()
            except Exception as error:
                return web.json_response(
                    {"error": "the reference upload is not readable: %s" % error},
                    status=400,
                )
            upload = form.get("image")
            if upload is None or not getattr(upload, "file", None):
                return web.json_response(
                    {"error": "choose an image file"}, status=400,
                )
            raw = upload.file.read(CUSTOM_REFERENCE_MAX_BYTES + 1)
            if len(raw) > CUSTOM_REFERENCE_MAX_BYTES:
                return web.json_response(
                    {"error": "that image is too large to load"}, status=400,
                )
            try:
                project = json.loads(str(form.get("project") or ""))
            except ValueError:
                return web.json_response(
                    {"error": "the project must travel with the image"}, status=400,
                )
            if not isinstance(project, dict):
                return web.json_response(
                    {"error": "the project must travel with the image"}, status=400,
                )
            settings = None
            if form.get("settings"):
                try:
                    settings = json.loads(str(form.get("settings")))
                except ValueError:
                    settings = None
            try:
                # Reading the image, writing the copy and saving the project are
                # CPU and disk work: keep them off the event loop.
                payload = await asyncio.get_running_loop().run_in_executor(
                    None, lambda: _save_custom_reference(
                        str(form.get("node_id") or ""), project, raw,
                        key=str(form.get("key") or ""),
                        name=str(form.get("name") or ""),
                        hour=str(form.get("hour") or ""),
                        settings=settings,
                    ),
                )
            except ValueError as error:
                return web.json_response(
                    {"error": str(error)}, status=400,
                    headers={"Cache-Control": "no-store"},
                )
            except Exception as error:
                return web.json_response(
                    {"error": "cannot load the reference image: %s" % error},
                    status=500, headers={"Cache-Control": "no-store"},
                )
            return web.json_response(
                payload, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/voice_upload" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/voice_upload")
        async def upload_voice_reference(request: web.Request) -> web.Response:
            import asyncio

            try:
                form = await request.post()
            except Exception as error:
                return web.json_response(
                    {"error": "the voice upload is not readable: %s" % error},
                    status=400,
                )
            upload = form.get("audio")
            if upload is None or not getattr(upload, "file", None):
                return web.json_response(
                    {"error": "choose an audio file"}, status=400,
                )
            raw = upload.file.read(VOICE_REFERENCE_MAX_BYTES + 1)
            if len(raw) > VOICE_REFERENCE_MAX_BYTES:
                return web.json_response(
                    {"error": "that audio file is too large to load"}, status=400,
                )
            project = {}
            if form.get("project"):
                try:
                    project = json.loads(str(form.get("project") or ""))
                except ValueError:
                    project = {}
            project_path = (
                str(project.get("project_path") or "")
                if isinstance(project, dict) else ""
            )
            try:
                # Reading the upload and scanning the input folder are disk
                # work: keep them off the event loop.
                payload = await asyncio.get_running_loop().run_in_executor(
                    None, lambda: _save_voice_reference_upload(
                        project_path,
                        str(form.get("node_id") or ""),
                        raw,
                        str(form.get("name") or ""),
                        getattr(upload, "filename", "") or "",
                    ),
                )
            except ValueError as error:
                return web.json_response(
                    {"error": str(error)}, status=400,
                    headers={"Cache-Control": "no-store"},
                )
            except Exception as error:
                return web.json_response(
                    {"error": "cannot store the voice file: %s" % error},
                    status=500, headers={"Cache-Control": "no-store"},
                )
            return web.json_response(
                payload, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/source_upload" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/source_upload")
        async def upload_source_file(request: web.Request) -> web.Response:
            import asyncio

            try:
                form = await request.post()
            except Exception as error:
                return web.json_response(
                    {"error": "the source upload is not readable: %s" % error},
                    status=400,
                )
            upload = form.get("file")
            if upload is None or not getattr(upload, "file", None):
                return web.json_response({"error": "choose a file"}, status=400)
            raw = upload.file.read(max(TEXT_SOURCE_MAX_BYTES,
                                      VOICE_REFERENCE_MAX_BYTES) + 1)
            project = {}
            if form.get("project"):
                try:
                    project = json.loads(str(form.get("project") or ""))
                except ValueError:
                    project = {}
            project_path = (
                str(project.get("project_path") or "")
                if isinstance(project, dict) else ""
            )
            try:
                payload = await asyncio.get_running_loop().run_in_executor(
                    None, lambda: _save_source_upload(
                        project_path,
                        str(form.get("kind") or ""),
                        raw,
                        getattr(upload, "filename", "") or "",
                        slot=str(form.get("slot") or "script"),
                    ),
                )
            except (ValueError, RuntimeError) as error:
                return web.json_response(
                    {"error": str(error)}, status=400,
                    headers={"Cache-Control": "no-store"},
                )
            except Exception as error:
                return web.json_response(
                    {"error": "cannot store the source file: %s" % error},
                    status=500, headers={"Cache-Control": "no-store"},
                )
            return web.json_response(
                payload, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/migrate_asset_names" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/migrate_asset_names")
        async def migrate_asset_names(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "migration request must be JSON"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "migration request must be an object"}, status=400)
            project = body.get("project")
            names = body.get("names")
            if not isinstance(project, dict) or not isinstance(names, dict):
                return web.json_response({"error": "project and names are required"}, status=400)
            _migrate_project_asset_names(project, names)
            return web.json_response(project, headers={"Cache-Control": "no-store"})

    if "/film_auteur_studio/morph_preview" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/morph_preview")
        async def preview_morph_cut(request: web.Request) -> web.Response:
            import asyncio

            try:
                body = await request.json()
            except Exception:
                return web.json_response(
                    {"error": "morph preview request must be JSON"}, status=400,
                )
            try:
                # Optical flow and JPEG encoding are CPU work: keep them off
                # the event loop so the queue and every other route stay live.
                payload = await asyncio.get_running_loop().run_in_executor(
                    None, _morph_preview_payload, body,
                )
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            except Exception as error:
                return web.json_response(
                    {"error": "cannot preview the morph cut: %s" % error},
                    status=500,
                )
            return web.json_response(
                payload, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/blocking_initial" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/blocking_initial")
        async def blocking_initial(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response(
                    {"error": "blocking request must be JSON"}, status=400,
                )
            shot = body.get("shot") if isinstance(body, dict) else None
            if not isinstance(shot, dict):
                return web.json_response(
                    {"error": "shot is required"}, status=400,
                )
            assets, stored = _blocking_route_context(body)
            try:
                payload = _blocking_initial_payload(shot, assets, stored)
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            except RuntimeError as error:
                return web.json_response({"error": str(error)}, status=500)
            return web.json_response(
                payload, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/blocking_migrate" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/blocking_migrate")
        async def blocking_migrate(request: web.Request) -> web.Response:
            try:
                body = await request.json()
            except Exception:
                return web.json_response(
                    {"error": "blocking request must be JSON"}, status=400,
                )
            shot = body.get("shot") if isinstance(body, dict) else None
            blocking = body.get("blocking") if isinstance(body, dict) else None
            if not isinstance(shot, dict) or not isinstance(blocking, dict):
                return web.json_response(
                    {"error": "shot and blocking are required"}, status=400,
                )
            assets, stored = _blocking_route_context(body)
            try:
                payload = _blocking_migrate_payload(shot, blocking, assets, stored)
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            except Exception as error:
                return web.json_response({"error": str(error)}, status=500)
            return web.json_response(
                payload, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/blocking_cancel" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/blocking_cancel")
        async def blocking_cancel(request: web.Request) -> web.Response:
            # A rebuild is not a prompt, so /interrupt cannot end it. This flag
            # is the rebuild's own stop: the job checks it before every shot.
            _BLOCKING_CANCEL.set()
            try:
                body = await request.json()
            except Exception:
                body = {}
            node_id = str(body.get("node_id") or "") if isinstance(body, dict) else ""
            # The job may wait behind a running prompt. Its own "idle" event
            # then comes only when the lock frees, so drop the tab's "Next in
            # queue" pill now.
            _publish_blocking_job("idle", node_id)
            return web.json_response(
                {"cancelled": True}, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/blocking_regenerate" not in existing:
        @PromptServer.instance.routes.post("/film_auteur_studio/blocking_regenerate")
        async def blocking_regenerate(request: web.Request) -> web.Response:
            import asyncio

            try:
                body = await request.json()
            except Exception:
                return web.json_response(
                    {"error": "blocking request must be JSON"}, status=400,
                )
            shots = body.get("shots") if isinstance(body, dict) else None
            if not isinstance(shots, list) or not shots:
                return web.json_response(
                    {"error": "shots are required"}, status=400,
                )
            assets, stored = _blocking_route_context(body)
            # The switch and the text model travel with the request: the
            # editor holds both widgets, and this route runs outside a prompt.
            llm = _blocking_llm_settings({
                "blocking_llm": body.get("blocking_llm"),
                "text_clip": body.get("text_clip"),
            })
            # A cancel from an older rebuild belongs to that rebuild, not
            # this one: start this job with a clear stop.
            _BLOCKING_CANCEL.clear()
            node_id = str(body.get("node_id") or "")
            # This route runs outside a prompt, so the film name and the ntfy
            # topic travel with the request instead of a project snapshot.
            alert_project = {
                "name": str(body.get("project_name") or "").strip(),
            }
            alert_settings = {
                "ntfy_topic": str(body.get("ntfy_topic") or "").strip(),
            }
            # The job may have to wait for a prompt that holds the lock. Say
            # so now, so the tab names the rebuild as the next process.
            _publish_blocking_job("waiting", node_id)
            try:
                # A text model over every shot is slow: keep the event loop
                # free so the queue and every other route stay live.
                payload = await asyncio.get_running_loop().run_in_executor(
                    None, _blocking_regenerate_job,
                    shots, assets, stored, llm,
                    str(body.get("story_beats") or ""),
                    node_id,
                )
            except ValueError as error:
                return web.json_response({"error": str(error)}, status=400)
            except BaseException as error:
                # Current ComfyUI makes its cancel a BaseException, so a Cancel
                # press during the rebuild reaches here unmasked. Answer the
                # tab with a clean stop: no setup was sent back, so every shot
                # keeps the one it had.
                if _is_interrupt(error):
                    return web.json_response(
                        {"cancelled": True, "shots": []},
                        headers={"Cache-Control": "no-store"},
                    )
                if isinstance(error, Exception):
                    _queue_ntfy_alert(
                        alert_project, alert_settings, "", str(error),
                        action="blocking",
                    )
                    return web.json_response({"error": str(error)}, status=500)
                raise
            if not (isinstance(payload, dict) and payload.get("cancelled")):
                _queue_ntfy_alert(
                    alert_project, alert_settings, action="blocking",
                )
            return web.json_response(
                payload, headers={"Cache-Control": "no-store"},
            )

    if "/film_auteur_studio/file" not in existing:
        @PromptServer.instance.routes.get("/film_auteur_studio/file")
        async def serve_project_file(request: web.Request) -> web.StreamResponse:
            path = _allowed_project_file(request.query.get("path", ""))
            if not path or not os.path.isfile(path):
                return web.json_response(
                    {"error": "project file is not available"},
                    status=404, headers={"Cache-Control": "no-store"},
                )
            content_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
            headers = {"Cache-Control": "no-store", "Content-Type": content_type}
            if request.query.get("download"):
                headers["Content-Disposition"] = 'attachment; filename="%s"' % os.path.basename(path)
            return web.FileResponse(path, headers=headers)

    _ROUTES_REGISTERED = True


def _register_routes_if_server_available():
    try:
        from server import PromptServer
    except ImportError:
        return
    if getattr(PromptServer, "instance", None) is not None:
        _register_routes()


_register_routes_if_server_available()


# ---------------------------------------------------------------------------
# Models, LoRAs and the Write tab.
#
# The Universal Loader is no longer wired into this node: the Models tab names
# the files and these helpers load them once per configuration, then build the
# four routed variants the pipeline uses.
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[str, dict] = {}


def _lora_path(name):
    try:
        import folder_paths
        return folder_paths.get_full_path("loras", str(name)) or ""
    except Exception:
        return ""


def _lora_rows(raw):
    """Read the video/image LoRA list: a JSON list of {name, strength} rows."""
    try:
        rows = json.loads(str(raw or "[]"))
    except (TypeError, ValueError):
        rows = []
    if not isinstance(rows, list):
        return []
    cleaned = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name or name == "none":
            continue
        try:
            strength = float(row.get("strength", 1.0))
        except (TypeError, ValueError):
            strength = 1.0
        cleaned.append((name, strength))
    return cleaned


def _apply_lora_stack(model, rows):
    """Apply (name, strength) pairs in order; a missing file is reported once."""
    if model is None or not rows:
        return model
    try:
        import comfy.sd
        import comfy.utils
    except Exception as error:
        print("[FilmAuteurStudio] LoRA loading is unavailable: %s" % error)
        return model
    for name, strength in rows:
        path = _lora_path(name)
        if not path:
            print("[FilmAuteurStudio] LoRA not found, skipped: %s" % name)
            continue
        try:
            lora = comfy.utils.load_torch_file(path, safe_load=True)
            patched, _ = comfy.sd.load_lora_for_models(
                model, None, lora, float(strength), 0.0,
            )
            if patched is not None:
                model = patched
        except Exception as error:
            print("[FilmAuteurStudio] could not apply LoRA %s: %s" % (name, error))
    return model


#: The name a storyboard's blocking reference picture is attached under.
_BLOCKING_PICTURE_NAME = "this shot's Blocking previz frame"


def _model_patch_names():
    """The Fun ControlNet patches in ComfyUI/models/model_patches."""
    try:
        import folder_paths
        return sorted(str(name) for name in folder_paths.get_filename_list("model_patches"))
    except Exception:
        return []


def _load_model_patch(name):
    """Load one model_patches file through ComfyUI's own Model Patch loader."""
    text = str(name or "").strip()
    if not text or text.lower() == "none":
        return None
    loader_class = None
    try:
        from nodes import ModelPatchLoader as loader_class
    except Exception:
        try:
            from comfy_extras.nodes_model_patch import ModelPatchLoader as loader_class
        except Exception as error:
            raise RuntimeError(
                "[FilmAuteurStudio] this ComfyUI has no Model Patch loader, so "
                "%s cannot be loaded: %s" % (text, error)
            )
    loader = loader_class()
    for method in ("load_model_patch", "load", "execute"):
        function = getattr(loader, method, None)
        if callable(function):
            result = function(text)
            if isinstance(result, (tuple, list)):
                return result[0]
            return getattr(result, "args", [result])[0]
    raise RuntimeError(
        "[FilmAuteurStudio] the Model Patch loader has no load method for %s" % text
    )


def _apply_shot_controlnet(model, model_patch, vae, control_video, settings=None):
    """Patch one shot's model with the Fun ControlNet and its depth pass.

    The core node returns the model untouched when strength is 0 or no control
    video is attached, so an empty pass is safe to hand it; the studio skips
    the call entirely in that case anyway. Strength and the two schedule
    percentages come from the ControlNet tab.
    """
    if model_patch is None or control_video is None:
        return model
    values = _controlnet_settings(settings)
    if not values["enable_controlnet"] or values["strength"] <= 0.0:
        return model
    node_class = None
    try:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3FunControlNetApply as node_class
    except Exception:
        try:
            import nodes as comfy_nodes
            node_class = comfy_nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3FunControlNetApply")
        except Exception:
            node_class = None
    if node_class is None:
        raise RuntimeError(
            "[FilmAuteurStudio] the installed ComfyUI has no Apply MiniMax H3 "
            "Fun ControlNet node; update ComfyUI or set ControlNet to none"
        )
    result = node_class.execute(
        model=model, model_patch=model_patch, vae=vae,
        strength=values["strength"],
        start_percent=values["start_percent"],
        end_percent=values["end_percent"],
        control_video=control_video,
    )
    arguments = getattr(result, "args", None)
    if arguments:
        return arguments[0]
    return result[0] if isinstance(result, (tuple, list)) else result


_BLOCKING_SUBJECT_LABEL_RE = re.compile(r"<Subject\s+(\d+)>", re.IGNORECASE)
_BLOCKING_CHARACTER_NOTE = "four-panel sheet layout"


def _normalise_subject_labels(stored):
    """A stored <Subject N> map as {number: {name, kind}}, or ``{}``."""
    if not isinstance(stored, dict):
        return {}
    labels = {}
    for number, info in stored.items():
        try:
            number = int(number)
        except (TypeError, ValueError):
            continue
        if not isinstance(info, dict):
            continue
        name = " ".join(str(info.get("name") or "").split())
        kind = str(info.get("kind") or "").strip().lower()
        if not name or kind not in ("character", "location", "prop", "palette"):
            continue
        labels[number] = {"name": name, "kind": kind}
    return labels


def _project_subject_labels(project):
    """The writer's <Subject N> to asset map stored with this project.

    Newer projects keep the map on their write record. A project saved before
    that still carries the writer's shot list, whose definitions are the same
    map, so it is read from there.
    """
    write = project.get("write") if isinstance(project, dict) else None
    if not isinstance(write, dict):
        return {}
    labels = _normalise_subject_labels(write.get("subject_labels"))
    if labels:
        return labels
    text = str(write.get("shot_list") or "")
    return _shot_subject_labels({"prompt": text}) if text.strip() else {}


def _shot_subject_labels(shot, stored=None):
    """The shot's <Subject N> labels, as the name and kind each one stands for.

    The writer's ``subject_definitions`` block travels on the shot's own
    prompt. A location line names an environment and cites a <Video N>, a
    character line carries the character-sheet note, a palette line says
    "color palette", and any other <Picture N> subject is a prop. Labels the
    shot's own prompt leaves out are filled from ``stored``, the project's
    copy of the writer's map, so a label still resolves by its number.
    """
    if not isinstance(shot, dict):
        return {}
    labels = {}
    for text in (shot.get("subject_definitions"), shot.get("prompt")):
        for line in str(text or "").splitlines():
            match = _PROMPT_SUBJECT_DEFINITION_RE.search(line)
            if match is None:
                continue
            subject = _BLOCKING_SUBJECT_LABEL_RE.search(match.group(0))
            if subject is None:
                continue
            name = match.group("name").strip()
            name = re.sub(r"^the\s+", "", name, flags=re.IGNORECASE)
            name = re.sub(r"\s+environment$", "", name, flags=re.IGNORECASE)
            name = name.strip()
            if not name:
                continue
            folded = name.casefold()
            line_text = line.casefold()
            if "color palette" in folded:
                kind = "palette"
            elif match.group("kind").casefold() == "video" or "environment" in line_text:
                kind = "location"
            elif _BLOCKING_CHARACTER_NOTE in line_text:
                kind = "character"
            else:
                kind = "prop"
            labels[int(subject.group(1))] = {"name": name, "kind": kind}
    for number, info in _normalise_subject_labels(stored).items():
        labels.setdefault(number, info)
    return labels


def _shot_blocking_prompt(shot, stored=None):
    """The shot text a heuristic blocking scene is built from.

    <Subject N> citations are resolved first, because the offline builder
    reads words, not references: a character or prop becomes its asset name,
    and a location or palette label is dropped from the staging text. The
    location's name still reaches the builder as an environment hint; see
    ``_generated_blocking_scene``.
    """
    text = ". ".join(
        part for part in (
            " ".join(str(shot.get(key) or "").split())
            for key in ("heading", "description", "action", "start_state",
                        "end_state", "camera")
        ) if part
    )
    labels = _shot_subject_labels(shot, stored)
    if labels:
        def replace(match):
            info = labels.get(int(match.group(1)))
            if info is None:
                return match.group(0)
            if info["kind"] in ("location", "palette"):
                return ""
            return info["name"]
        text = _BLOCKING_SUBJECT_LABEL_RE.sub(replace, text)
    return " ".join(text.split())


_QUOTED_SPEECH_RE = re.compile(r'"[^"\n]*"|\u201c[^\u201d\n]*\u201d')


def _without_quoted_speech(text):
    """Text with quoted speech blanked: a spoken name is not an on-screen use."""
    return _QUOTED_SPEECH_RE.sub(
        lambda match: " " * len(match.group(0)), str(text or ""),
    )


def _names_in_text(names, text):
    """True when one of ``names`` appears in ``text`` as a whole name."""
    haystack = " ".join(str(text or "").split()).casefold()
    if not haystack:
        return False
    for name in names:
        pattern = r"(?<!\w)%s(?!\w)" % re.escape(str(name).casefold())
        if re.search(pattern, haystack):
            return True
    return False


def _blocking_asset_cast(assets, text=""):
    """The project's own cast and places, for a shot with no definitions.

    A shot whose prompt carries no ``subject_definitions`` cannot resolve a
    label number, but its prose can still name a character, a prop or a
    location. The asset lists are the same source the writer's definitions
    came from, so the builder knows which names are people and which are not.
    A character, prop or location joins the cast only when this shot names
    it: another entry in the project must not shape this shot, and a caps prop
    name in front of a known verb must not be staged as a person.
    """
    if not isinstance(assets, dict):
        return []
    cast = []
    for key, kind in (
        ("character_list", "character"),
        ("prop_list", "prop"),
        ("location_list", "location"),
    ):
        for entry in assets.get(key) or []:
            if not isinstance(entry, dict):
                continue
            name = " ".join(str(entry.get("name") or "").split())
            aliases = [
                " ".join(str(alias).split())
                for alias in entry.get("aliases") or []
                if " ".join(str(alias).split())
            ]
            if not _names_in_text(
                    [name] + aliases, _without_quoted_speech(text),
            ):
                continue
            if name:
                cast.append({"name": name, "kind": kind})
            for alias in aliases:
                if alias.casefold() != name.casefold():
                    cast.append({"name": alias, "kind": kind})
    return cast


#: A name's lookup key drops a leading article. A subject definition loses
#: the "The" an asset list keeps, so "Amber Fungus Shelf" and "The Amber
#: Fungus Shelf" must still meet on the same prop.
_BLOCKING_NAME_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)


def _blocking_name_key(name):
    """The folded key that matches a cast name to a project asset name."""
    key = " ".join(str(name or "").split()).casefold()
    return _BLOCKING_NAME_ARTICLE_RE.sub("", key)


def _blocking_prop_descriptions(assets):
    """Each project prop's written description, by folded name and alias.

    The Blocking builder reads words, and a prop's name is not always what it
    looks like: a shelf of fungus shares its name with furniture. The asset's
    description travels with the cast so the builder can read it first. Names
    match with a leading article removed, so a label that drops the asset's
    "The" still finds the description.
    """
    if not isinstance(assets, dict):
        return {}
    found = {}
    for entry in assets.get("prop_list") or []:
        if not isinstance(entry, dict):
            continue
        description = " ".join(str(entry.get("description") or "").split())
        if not description:
            continue
        for name in [entry.get("name")] + list(entry.get("aliases") or []):
            key = _blocking_name_key(name)
            if key:
                found[key] = description
    return found


def _blocking_prop_stand_ins(assets):
    """Each prop's chosen Blocking stand-in, by folded name and alias.

    The Assets tab stores one label per prop on the project, so a plan, a Reset
    or Generate Camera Setups draws the shape the director picked instead of guessing it
    again from the name and the description. A label the builder does not know
    is ignored, so an older or hand-edited project still stages the prop.
    """
    if not isinstance(assets, dict):
        return {}
    chosen = assets.get("prop_stand_ins")
    if not isinstance(chosen, dict):
        return {}
    try:
        from .nodes_previz import prop_stand_in_labels
        known = set(prop_stand_in_labels())
    except Exception:
        return {}
    found = {}
    for name, label in chosen.items():
        key = _blocking_name_key(name)
        label = str(label or "").strip()
        if key and label in known:
            found[key] = label
    return found


def _blocking_cast(shot, assets=None, stored=None):
    """Characters, places and props the Blocking builder must know by name.

    Definitions win for the labels they cover, the project's stored label map
    fills the missing numbers, and the project's own cast and place lists fill
    the names both leave out. A shot with only some of its labels defined
    still gets the rest of its cast, instead of losing the fallback for the
    whole shot.
    """
    if not isinstance(shot, dict):
        return []
    labels = _shot_subject_labels(shot, stored)
    cast = [
        {"name": info["name"], "kind": info["kind"]}
        for info in labels.values()
        if info["kind"] in ("character", "location", "prop")
    ]
    known = {entry["name"].casefold() for entry in cast}
    for entry in _blocking_asset_cast(assets, _shot_blocking_prompt(shot, stored)):
        if entry["name"].casefold() in known:
            continue
        known.add(entry["name"].casefold())
        cast.append(entry)
    descriptions = _blocking_prop_descriptions(assets)
    stand_ins = _blocking_prop_stand_ins(assets)
    for entry in cast:
        if str(entry.get("kind") or "") != "prop":
            continue
        key = _blocking_name_key(entry["name"])
        description = descriptions.get(key)
        if description:
            entry["description"] = description
        stand_in = stand_ins.get(key)
        if stand_in:
            entry["stand_in"] = stand_in
    return cast


def _blocking_llm_settings(state):
    """The opt-in parse for a new shot's Blocking setup, or ``{}``.

    The parse runs the Models tab's ``text_clip`` model, the same one the
    Write tab uses: a ``Local:`` encoder runs in process, and an ``Ollama:``
    model runs on the local Ollama server. There is no separate endpoint or key.
    """
    state = state if isinstance(state, dict) else {}
    if str(state.get("blocking_llm") or "off").strip().lower() not in (
            "on", "true", "1"):
        return {}
    text_model = str(state.get("text_clip") or "").strip()
    if not text_model or text_model.lower() == "none":
        return {}
    if text_model.lower().startswith("ollama:"):
        model = text_model.split(":", 1)[1].strip()
        if not model or model.lower() in ("none", "none / ollama offline"):
            return {}
        return {"mode": "ollama", "model": model, "url": _ollama_url()}
    return {"mode": "clip", "model": text_model}


def _blocking_scene_from_text_model(text, cast, settings, camera="", duration=6.0,
                                    beats="", previous=None, heading="",
                                    previous_heading="", layout=None):
    """Ask the Models tab's own text model for one Blocking scene.

    A ``Local:`` encoder runs through the writer's in-process CLIP path; an
    ``Ollama:`` pick runs through the writer's Ollama path. Both are the same
    code the Write tab uses, so there is no second model setting and no cloud
    key. Any reply the normalizer rejects raises, and the caller falls back to
    the offline builder. ``beats`` is the shot's own timed beat line; the same
    timing pass the offline builder uses places the reply's actors on it.
    ``previous`` is the previous shot's end state, read by the same continuity
    pass as the offline builder.
    """
    from .nodes_writing import ScreenplayFormatterNode
    from .nodes_previz import (
        _apply_beat_timing, _apply_end_state_continuity,
        _apply_screen_continuity, _same_location, _separate_marks,
        blocking_llm_prompt, scene_from_llm,
    )

    writer = ScreenplayFormatterNode()
    prompt = blocking_llm_prompt(
        text, cast=cast, camera=camera, duration=duration, beats=beats,
    )
    mode = str(settings.get("mode") or "").strip().lower()
    if mode == "ollama":
        reply = writer._call_ollama_api(
            prompt, str(settings.get("model") or ""),
            str(settings.get("url") or _ollama_url()),
        )
    else:
        clip = writer._resolve_local_llm(str(settings.get("model") or ""))
        if clip is None:
            raise RuntimeError("no Local: text model is available")
        reply = writer._call_clip_api(prompt, clip)
    scene = scene_from_llm(reply, cast=cast)
    objects = scene.get("objects") or []
    _apply_beat_timing(objects, beats, duration)
    if _same_location(heading, previous_heading):
        # The text-model scene gets the same end-state read as the offline
        # builder: a silent line keeps a seated or walking body.
        actors = [
            obj for obj in objects
            if isinstance(obj, dict)
            and str(obj.get("kind") or "") in ("character", "quadruped")
        ]
        actor_ids = {id(obj) for obj in actors}
        placed = [obj for obj in objects if id(obj) not in actor_ids]
        before = len(placed)
        _apply_end_state_continuity(
            actors, placed, text, previous, cast=cast,
        )
        if len(placed) > before:
            # The carry added a seat. Append it without reordering the
            # reply's own objects, so its chosen subject stays first.
            objects.extend(placed[before:])
        _apply_screen_continuity(objects, text, previous)
    # A model can put a couch, a table and a body on one mark. Push the set
    # apart with the same pass the offline builder uses; a stack the shot's
    # own words name is kept.
    _separate_marks(objects, text=text)
    scene["objects"] = objects
    return scene


def _shot_beat_line(shot, story_beats=None, shot_count=None):
    """The shot's own timed beat line, from the project sheet or its record.

    A fresh plan reads the project's story-beat sheet: ``beats_for_shot``
    picks this shot's block and ``trim_beats_to_duration`` keeps the beats
    that fit its length. A shot rebuilt on its own (Reset, migrate) carries
    the line its blocking record stored, because those routes send the shot
    without the project sheet.
    """
    if not isinstance(shot, dict):
        return ""
    sheet = str(story_beats or "").strip()
    if sheet and shot_count:
        line = beats_for_shot(sheet, shot.get("index"), shot_count)
        if line:
            return trim_beats_to_duration(line, shot.get("duration") or 0)
    direct = str(shot.get("beats") or "").strip()
    if direct:
        return direct
    blocking = shot.get("blocking")
    if isinstance(blocking, dict):
        return str(blocking.get("beats") or "").strip()
    return ""


def _generated_blocking_scene(shot, assets=None, stored=None, llm=None,
                              progress=None):
    """The setup the shot list generates for one shot.

    The shot's own camera phrase and its first/last-frame arrangement are
    passed separately from the prose: the builder frames from the camera
    field and turns a frame-left to frame-right state into an actor path,
    instead of reading camera words out of the action line. Without subject
    definitions, the project's asset lists name the cast the prose uses.

    ``llm`` is the opt-in parser settings. When it is on, the model builds the
    scene and the builder's normalizer clamps it; any error falls back to the
    offline builder, so a missing server never leaves a shot without a setup.

    ``progress`` is ``(position, total)`` when a whole film is building: the
    console names the shot before its parse starts, so a slow text model shows
    where the build is.
    """
    if progress:
        position, total = progress
        print(
            "[FilmAuteurStudio] currently generating camera setup for shot "
            "%s of %s..." % (position, total),
            flush=True,
        )
    try:
        from .nodes_previz import scene_from_prompt
    except Exception as error:
        raise RuntimeError("blocking previz is unavailable: %s" % error)
    # Props travel too: a caps prop name followed by an action verb ("CHAIR
    # falls to the floor") must not be staged as a person, while the prop
    # lexicon can still place the object itself.
    cast = _blocking_cast(shot, assets, stored)
    text = _shot_blocking_prompt(shot, stored)
    # A rebuild route sends the project's sheet with the shot, so a setup that
    # predates beat timing still reads its own block without waiting for a run.
    beats = _shot_beat_line(shot, shot.get("story_beats"), shot.get("shot_count"))
    duration = float(shot.get("duration") or 6.0)
    settings = llm if isinstance(llm, dict) else {}
    mode = str(settings.get("mode") or "off").strip().lower()
    if mode in ("clip", "ollama"):
        try:
            return _blocking_scene_from_text_model(
                text, cast, settings,
                camera=str(shot.get("camera") or ""),
                duration=duration, beats=beats,
                previous=shot.get("previous"),
                heading=str(shot.get("heading") or ""),
                previous_heading=str(shot.get("previous_heading") or ""),
                layout=shot.get("scene_layout"),
            )
        except Exception as error:
            if _is_interrupt(error):
                # A stop is not a parse failure: the caller must end the job,
                # not quietly fall back for every remaining shot.
                raise
            print(
                "[FilmAuteurStudio] blocking parse failed (%s); "
                "using the offline builder." % error
            )
    return scene_from_prompt(
        text,
        duration=duration,
        camera=str(shot.get("camera") or ""),
        start_state=str(shot.get("start_state") or ""),
        end_state=str(shot.get("end_state") or ""),
        cast=cast,
        beats=beats,
        previous=shot.get("previous"),
        heading=str(shot.get("heading") or ""),
        previous_heading=str(shot.get("previous_heading") or ""),
        layout=shot.get("scene_layout"),
    )


def _initial_blocking_scene(shot, assets=None, stored=None):
    """The setup the shot list generates for one shot, for the Reset button.

    Rebuilding from the shot's own text keeps Reset independent of any edits
    made in the Blocking tab, and it uses the same offline heuristic that
    planned the original scene.
    """
    if not isinstance(shot, dict):
        raise ValueError("shot is required")
    return _generated_blocking_scene(shot, assets, stored)


def _blocking_route_context(body):
    """The project context a Blocking route needs to rebuild one shot.

    Both routes rebuild from a shot the client sent, not from the whole
    project, so the asset lists and the writer's label map travel in the
    request. Without them a shot whose prompt has no definitions loses the
    cast the project already knows.
    """
    body = body if isinstance(body, dict) else {}
    lists = body.get("assets") if isinstance(body.get("assets"), dict) else {}
    assets = {
        key: lists.get(key) if isinstance(lists.get(key), list) else []
        for key in ("character_list", "prop_list", "location_list")
    }
    if isinstance(lists.get("prop_stand_ins"), dict):
        # The Assets tab's picker travels with the request: a Reset or a
        # Generate Camera Setups must draw the chosen stand-in, not guess it again.
        assets["prop_stand_ins"] = dict(lists["prop_stand_ins"])
    return assets, _normalise_subject_labels(body.get("subject_labels"))


def _blocking_initial_payload(shot, assets=None, stored=None):
    """The Reset route's answer for one shot.

    The route rebuilds the shot's generated setup, so it takes the project's
    lists and label map too: a shot whose prompt has no definitions keeps the
    names the writer gave its labels.
    """
    scene = _initial_blocking_scene(shot, assets, stored)
    payload = {
        "scene": scene,
        "prompt": _shot_blocking_prompt(shot, stored),
        "fingerprints": _scene_fingerprints(scene),
    }
    beats = _shot_beat_line(shot, shot.get("story_beats"), shot.get("shot_count"))
    if beats:
        payload["beats"] = beats
    return payload


def _blocking_migrate_payload(shot, blocking, assets=None, stored=None):
    """The migrate route's answer: one shot's blocking record after an upgrade.

    The upgrade regenerates a scene from the shot text, so the project's lists
    and label map are passed with it or the rebuilt scene loses its cast.
    """
    if not isinstance(shot, dict) or not isinstance(blocking, dict):
        raise ValueError("shot and blocking are required")
    record = dict(shot)
    record["blocking"] = blocking
    _ensure_shot_blocking([record], assets, stored)
    return {"blocking": record.get("blocking") or blocking}


def _blocking_regenerate_job(shots, assets=None, stored=None, llm=None,
                             story_beats="", node_id=""):
    """Rebuild blocking as one job, after the job already running.

    The Blocking tab asks the server directly, outside ComfyUI's prompt queue,
    so a queued generation could otherwise use the models at the same time.
    This waits for the running job and holds the next one back until it ends.
    ``node_id`` lets the tab's corner pill name the rebuild as the next
    process while it waits, and as the running one once it holds the lock.
    """
    with _JOB_LOCK:
        if _BLOCKING_CANCEL.is_set():
            # The tab stopped this rebuild while it waited for the running
            # job; no shot was built, so no setup may go back.
            _publish_blocking_job("idle", node_id)
            return {"cancelled": True, "shots": []}
        _publish_blocking_job("running", node_id)
        try:
            return _blocking_regenerate_payload(
                shots, assets, stored, llm, story_beats,
                cancelled=_BLOCKING_CANCEL.is_set,
            )
        finally:
            _publish_blocking_job("idle", node_id)


def _blocking_regenerate_payload(shots, assets=None, stored=None, llm=None,
                                 story_beats="", cancelled=None):
    """Reset every shot's blocking setup, then build it again.

    The Blocking tab's Generate Camera Setups button sends the whole shot list in story
    order. Each record loses the setup it had, so a staging the director
    edited is replaced by a fresh one built from that shot's own text. The
    ``llm`` settings decide the builder: when they are on, the Models tab's
    text model parses the shot, and any failure falls back to the offline
    builder.

    Returns ``{"shots": [{"id": ..., "blocking": {...}}, ...]}`` in the same
    order, so the editor can put each rebuilt setup back on its own shot. A
    cancelled build returns ``{"cancelled": True, "shots": []}`` instead, so
    the tab keeps every setup it had.
    """
    records = []
    for shot in shots or []:
        if not isinstance(shot, dict):
            continue
        if not str(shot.get("id") or "").strip():
            continue
        record = dict(shot)
        # Reset means reset: the old scene, its fingerprints and its
        # ``edited`` mark all go, so the rebuild is the generated setup and
        # the next upgrade checks read it as untouched.
        record.pop("blocking", None)
        records.append(record)
    if not records:
        raise ValueError("shots with ids are required")
    if cancelled and cancelled():
        return {"cancelled": True, "shots": []}
    _ensure_shot_blocking(
        records, assets, stored, llm,
        story_beats=str(story_beats or "").strip() or None,
        cancelled=cancelled,
    )
    if cancelled and cancelled():
        # The stop landed mid-build. No setup goes back, so every shot keeps
        # the one it had rather than taking a half-rebuilt set.
        return {"cancelled": True, "shots": []}
    built = sum(
        1 for record in records
        if isinstance(record.get("blocking"), dict)
        and isinstance(record["blocking"].get("scene"), dict)
    )
    print(
        "[FilmAuteurStudio] blocking rebuild finished: built %d of %d "
        "shot setups." % (built, len(records)),
        flush=True,
    )
    return {
        "shots": [
            {
                "id": str(record.get("id") or ""),
                "blocking": record.get("blocking") or {},
            }
            for record in records
        ],
    }


def _shift_action_path(path, obj):
    """A generated action path moved to an existing object's mark and facing."""
    keys = [dict(key) for key in path if isinstance(key, dict)] \
        if isinstance(path, list) else []
    if len(keys) < 2:
        return None
    start = keys[0]
    start_pos = start.get("pos") or [0.0, 0.0, 0.0]
    pos = obj.get("pos") or [0.0, 0.0, 0.0]
    dx = float(pos[0]) - float(start_pos[0])
    dy = float(pos[1]) - float(start_pos[1])
    dz = float(pos[2]) - float(start_pos[2])
    dyaw = float(obj.get("yaw") or 0.0) - float(start.get("yaw") or 0.0)
    dpitch = float(obj.get("pitch") or 0.0) - float(start.get("pitch") or 0.0)
    for key in keys:
        point = key.get("pos") or [0.0, 0.0, 0.0]
        key["pos"] = [
            float(point[0]) + dx,
            max(0.0, float(point[1]) + dy),
            float(point[2]) + dz,
        ]
        key["yaw"] = float(key.get("yaw") or 0.0) + dyaw
        key["pitch"] = float(key.get("pitch") or 0.0) + dpitch
    return keys


def _merge_action_paths(scene, generated):
    """Add generated action paths to a legacy scene without touching its edits.

    A scene saved before fingerprints existed cannot be proven untouched, so
    every object, placement, colour and camera key stays. The change is
    additive: a character that has no path takes the generated one, shifted to
    its own mark and facing.
    """
    try:
        from .nodes_previz import normalize_scene
        old = normalize_scene(scene)
        new = normalize_scene(generated)
    except Exception:
        return scene
    sources = {item["name"]: item for item in new["objects"]}
    for item in old["objects"]:
        if item.get("path"):
            continue
        source = sources.get(item.get("name"))
        if (not source or not source.get("path")
                or source.get("kind") != item.get("kind")):
            continue
        path = _shift_action_path(source["path"], item)
        if path:
            item["path"] = path
    return normalize_scene(old)


def _blocking_scene_edits(scene, fingerprints=None):
    """What changed in a scene since it was generated: ``other`` and/or ``camera``.

    ``fingerprints`` is the scene's recorded fingerprint record, or None for a
    setup saved before a rebuilding build recorded one. Without a baseline the
    scene is reported as both content- and camera-edited: its caller keeps
    every byte of it, adding only missing action paths unless the record is
    already marked hand-edited.
    """
    try:
        from .nodes_previz import scene_fingerprints
    except Exception:
        return {"other": True, "camera": True, "recorded": False}
    recorded = isinstance(fingerprints, dict) and bool(fingerprints.get("generated"))
    if not recorded:
        return {"other": True, "camera": True, "recorded": False}
    try:
        current = scene_fingerprints(scene)
    except Exception:
        return {"other": True, "camera": True, "recorded": True}
    return {
        "other": current["generated_content"] != str(fingerprints.get("generated_content") or ""),
        "camera": current["generated_camera"] != str(fingerprints.get("generated_camera") or ""),
        "recorded": True,
    }


def _upgrade_blocking_scene(shot, blocking, assets=None, stored=None, llm=None,
                            progress=None):
    """Bring one older generated setup to the current builder without losing edits.

    The one-time upgrade must never replace work made in the Blocking tab:

    * an untouched generated scene is rebuilt in place. A scene from a build
      that recorded fingerprints must still match them exactly; a scene from
      before that must match the current builder's own output exactly. A
      version-4 scene that still matches its baseline is rebuilt too, so the
      place's shared scene layout reaches a project made before it;
    * a scene whose only recorded edit is the camera keeps its camera keys and
      takes the regenerated staging and action paths, which is what version 4
      adds;
    * any other edited scene is kept exactly and marked edited, so the
      version-4 upgrade cannot rebuild it again;
    * a legacy scene has no baseline, so it is kept whole and only gains the
      action paths its characters lack, shifted to their own marks.

    The recorded fingerprints stay the generated baseline even when the scene
    keeps an edit, so a later upgrade can still tell what changed.
    """
    try:
        from .nodes_previz import scene_fingerprints
    except Exception:
        return False
    try:
        version = int(blocking.get("version") or 0)
    except (TypeError, ValueError):
        version = 0
    scene = blocking.get("scene")
    if (str(blocking.get("built") or "") == "studio"
            or not isinstance(scene, dict)):
        return False
    if version >= 4:
        # A scene of this build is rebuilt only when the place already staged
        # a set. A single-shot place has nothing to align, and rebuilding it
        # without the project's asset lists would lose its recorded cast.
        layout = shot.get("scene_layout")
        aligned = isinstance(layout, dict) and (
            layout.get("props") or layout.get("actors"))
        if not aligned or not _blocking_scene_untouched(scene, blocking):
            # Every edit this build can detect is kept. Only a scene that
            # still matches the baseline it was generated from is rebuilt.
            return False
    before = json.dumps(blocking, sort_keys=True, default=str)
    generated = _generated_blocking_scene(
        shot, assets, stored, llm, progress=progress,
    )
    baseline = scene_fingerprints(generated)
    generated_text = json.dumps(generated, sort_keys=True, default=str)
    current_text = json.dumps(scene, sort_keys=True, default=str)
    # Fingerprints live at the top level of the record (the editor spreads the
    # server's record there); older records may still carry them nested.
    fingerprints = blocking.get("fingerprints")
    if not (isinstance(fingerprints, dict) and fingerprints.get("generated")):
        fingerprints = blocking
    edits = _blocking_scene_edits(scene, fingerprints)
    if edits["recorded"] and not edits["other"] and not edits["camera"]:
        # The scene still matches the baseline it was generated from, so it is
        # untouched even if this build's builder has since changed: rebuild.
        blocking["scene"] = generated
        blocking.pop("edited", None)
    elif current_text == generated_text:
        # A legacy scene that happens to match the current builder exactly.
        blocking["scene"] = generated
        blocking.pop("edited", None)
    elif edits["recorded"] and edits["camera"] and not edits["other"]:
        staged = json.loads(json.dumps(generated))
        staged["keyframes"] = scene.get("keyframes") or generated["keyframes"]
        blocking["scene"] = staged
        blocking["edited"] = True
    elif edits["recorded"]:
        # A hand-edited setup with a baseline: keep it exactly.
        blocking["edited"] = True
    elif blocking.get("edited") is True:
        # A legacy setup the editor already marked as hand-edited: keep it
        # exactly too. There is no baseline to merge against.
        pass
    else:
        # Legacy setup with no baseline or edit marker: keep every object and
        # camera key and only add the action paths the old builder never wrote.
        blocking["scene"] = _merge_action_paths(scene, generated)
        blocking["edited"] = True
    blocking["built"] = "heuristic"
    blocking["prompt"] = _shot_blocking_prompt(shot, stored)
    blocking["version"] = 4
    blocking.update(baseline)
    return json.dumps(blocking, sort_keys=True, default=str) != before


def _blocking_scene_untouched(scene, blocking):
    """Whether a generated scene still matches the baseline it was built from.

    The editor saves the generated fingerprints at the top level of the
    record; older records may carry them nested. A record with no baseline
    cannot prove it is untouched, so it is kept.
    """
    fingerprints = blocking.get("fingerprints")
    if not (isinstance(fingerprints, dict) and fingerprints.get("generated")):
        fingerprints = blocking
    edits = _blocking_scene_edits(scene, fingerprints)
    return bool(
        edits["recorded"] and not edits["other"] and not edits["camera"]
    )


def _shot_calls_for_character(text):
    """Whether a shot's own text stages any character, lexicon or named.

    Uses the builder's own cast reader, so "A man waits", "MIRA lifts the
    cup" and a close-up of a named lead all count; an establishing shot of a
    street or skyline does not.
    """
    try:
        from .nodes_previz import _character_groups
    except Exception:
        return True
    try:
        return bool(_character_groups(_without_quoted_speech(str(text or ""))))
    except Exception:
        return True


def _cast_only_ghost(shot, blocking, stored=None, recorded_prompt=False):
    """A generated scene whose cast was invented for a shot that names nobody.

    Before the builder learned to read negation and continuity notes it could
    give a shot with no character one or more generic stand-ins, alongside any
    props it staged. A recorded cast name only proves an actor is real when
    this shot's own text names it: the whole project cast must not keep an
    actor in a shot that never cites them. A generated record with characters
    but no character in the shot's text is that ghost; it is replaced by the
    shot's own props and camera. A director's own scene is never touched, and
    a camera-only or prop-only scene has no character to remove.
    """
    if str(blocking.get("built") or "") != "heuristic" or blocking.get("edited"):
        return False
    scene = blocking.get("scene")
    objects = scene.get("objects") if isinstance(scene, dict) else None
    if not isinstance(objects, list):
        return False
    characters = [
        item for item in objects
        if isinstance(item, dict) and item.get("kind") in ("character", "quadruped")
    ]
    if not characters:
        return False
    recorded = {
        str(name).casefold() for name in (blocking.get("cast") or [])
        if str(name).strip()
    }
    # A render or storyboard pass reads the scene without the project label
    # map. The record's own prompt carries the names the scene was built from,
    # so use it there; the ensure pass uses the shot's live text and catches a
    # scene that was built from a cast the shot no longer names.
    text = ""
    if recorded_prompt:
        text = str(blocking.get("prompt") or "").strip()
    if not text:
        text = _shot_blocking_prompt(shot, stored)
    if recorded and any(
            str(item.get("label") or "").casefold() in recorded
            and _names_in_text(
                [str(item.get("label") or "")],
                _without_quoted_speech(text),
            )
            for item in characters):
        return False
    return not _shot_calls_for_character(text)


def _scene_has_motion(scene):
    """True when a scene's camera or an actor actually moves over the shot."""
    def number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def changed(left, right):
        try:
            return any(abs(float(a) - float(b)) > 0.001 for a, b in zip(left, right))
        except (TypeError, ValueError):
            return False

    source = scene if isinstance(scene, dict) else {}
    keyframes = source.get("keyframes")
    keyframes = [key for key in keyframes if isinstance(key, dict)] \
        if isinstance(keyframes, list) else []
    if len(keyframes) >= 2:
        first = keyframes[0]
        for other in keyframes[1:]:
            if (changed(first.get("pos") or [], other.get("pos") or [])
                    or abs(number(first.get("yaw")) - number(other.get("yaw"))) > 0.001
                    or abs(number(first.get("pitch")) - number(other.get("pitch"))) > 0.001
                    or abs(number(first.get("fov")) - number(other.get("fov"))) > 0.001):
                return True
    for item in source.get("objects") or []:
        path = item.get("path") if isinstance(item, dict) else None
        if not isinstance(path, list) or len(path) < 2:
            continue
        first = path[0] if isinstance(path[0], dict) else {}
        for other in path[1:]:
            if not isinstance(other, dict):
                continue
            if (changed(first.get("pos") or [], other.get("pos") or [])
                    or abs(number(first.get("yaw")) - number(other.get("yaw"))) > 0.001
                    or abs(number(first.get("pitch")) - number(other.get("pitch"))) > 0.001):
                return True
    return False


def _blocking_scene_ready(blocking):
    """Whether a blocking record carries a scene the renderer can draw.

    A record carrying only a prompt, or an empty ``{}`` left by an older
    publish, is not a setup: the generated scene must replace it. A scene with
    either list missing could not render a camera or an actor anyway.
    """
    scene = blocking.get("scene") if isinstance(blocking, dict) else None
    return bool(
        isinstance(scene, dict)
        and isinstance(scene.get("objects"), list)
        and isinstance(scene.get("keyframes"), list)
        and scene["keyframes"]
    )


def _shot_blocking(shot, stored=None, recorded_prompt=False, ghost_free=False):
    """This shot's blocking record, when it has a scene the renderer can draw.

    A record carrying only a prompt, or an empty ``{}`` left by an older
    publish, is not a setup: the generated scene must replace it. A scene with
    either list missing could not render a camera or an actor anyway.

    ``ghost_free`` is the build's own test, not the reader's. A build that is
    about to keep a generated record restages an old scene whose cast the shot
    never names (``_cast_only_ghost``). The queue and the render read the saved
    scene as it is: a setup the film has is never reported missing, so Queue all
    does not restage it and the ControlNet pass still uses it.
    """
    blocking = shot.get("blocking") if isinstance(shot, dict) else None
    if not _blocking_scene_ready(blocking):
        return None
    if ghost_free and _cast_only_ghost(
            shot, blocking, stored, recorded_prompt=recorded_prompt):
        return None
    return blocking


def _ensure_shot_blocking(shots, assets=None, stored=None, llm=None,
                          story_beats=None, cancelled=None):
    """Give every shot its own blocking scene, built from its text.

    ``assets`` is the project's reference lists, used when a shot's prompt has
    no subject definitions to resolve its labels. ``story_beats`` is the
    project's beat sheet: each shot's own block times its actors, and a shot
    with no block keeps the builder's whole-action path. ``cancelled`` is the
    rebuild's own stop: it is checked before each shot, so a Cancel press ends
    the job between two parses instead of after the whole film.

    A missing or empty scene is filled here. A scene the Blocking tab made is
    kept exactly; an older generated scene is upgraded once by
    ``_upgrade_blocking_scene``, which keeps every edit it can detect.
    """
    try:
        from .nodes_previz import (
            _shot_location, add_place_set, merge_scene_layout, normalize_scene,
            scene_layout,
        )
    except Exception as error:
        print("[FilmAuteurStudio] blocking previz is unavailable: %s" % error)
        return
    shots = list(shots or [])
    total = len(shots)
    # Each shot reads the previous shot's end state as a second source behind
    # its own text. The list order is the story order, so a shot never reads
    # a later shot.
    previous_scene = None
    previous_heading = ""
    # One set per place: the props and the cast marks the first shots staged
    # stay put for every later shot in the same place. A shot whose own text
    # moves an asset restages it, and the place's layout takes the new mark.
    # ``layouts`` drives the build and holds only props a shot names, so an
    # added set piece cannot restage them on the next pass. ``place_sets``
    # holds the whole set, which every shot of the place receives.
    layouts = {}
    place_sets = {}

    def remember(place, scene, text):
        place_sets[place] = merge_scene_layout(
            place_sets.get(place), scene_layout(scene))
        layouts[place] = merge_scene_layout(
            layouts.get(place), scene_layout(scene, text))

    for position, shot in enumerate(shots, 1):
        if cancelled and cancelled():
            return
        if not isinstance(shot, dict):
            continue
        beats = _shot_beat_line(shot, story_beats, total)
        build_shot = dict(shot)
        place = _shot_location(str(shot.get("heading") or ""))
        shot_text = _shot_blocking_prompt(build_shot, stored)
        layout = layouts.get(place)
        if isinstance(layout, dict):
            build_shot["scene_layout"] = layout
        if beats:
            build_shot["beats"] = beats
        if isinstance(previous_scene, dict):
            build_shot["previous"] = previous_scene
            build_shot["previous_heading"] = previous_heading
        blocking = _shot_blocking(shot, stored, ghost_free=True)
        if blocking is not None:
            if beats and blocking.get("beats") != beats:
                # Keep this shot's own timed beat line with its setup, so a
                # later Reset rebuilds the same timing without the sheet.
                blocking["beats"] = beats
            if "version" not in blocking:
                if str(blocking.get("built") or "") != "heuristic":
                    # A record that does not even claim to be generated is the
                    # director's own: keep it exactly.
                    blocking["version"] = 4
                    blocking["edited"] = True
                    if isinstance(blocking.get("scene"), dict):
                        previous_scene = blocking["scene"]
                        previous_heading = str(shot.get("heading") or "")
                        remember(place, blocking["scene"], shot_text)
                    continue
                # A legacy generated record with no version. Treat it as
                # version 0 so the safe, additive migration below still runs.
                blocking["version"] = 0
            try:
                blocking["scene"] = normalize_scene(blocking["scene"])
            except Exception:
                pass
            # Version 4 rebuilds an untouched generated scene with the current
            # cast/prop reader: version 3 scenes could stage a negated noun or
            # a continuity note. An edited scene keeps its work; see
            # ``_upgrade_blocking_scene``.
            try:
                _upgrade_blocking_scene(
                    build_shot, blocking, assets, stored, llm,
                    progress=(position, total),
                )
            except Exception as error:
                if _is_interrupt(error):
                    raise
                print("[FilmAuteurStudio] blocking upgrade failed: %s" % error)
            if isinstance(blocking.get("scene"), dict):
                previous_scene = blocking["scene"]
                previous_heading = str(shot.get("heading") or "")
                remember(place, blocking["scene"], shot_text)
            continue
        # A record can exist without a scene: an older publish, a shot the
        # editor opened before this builder ran, or a write that stored only
        # the prompt. Fill the scene in instead of leaving the bin empty.
        record = shot.get("blocking")
        record = dict(record) if isinstance(record, dict) else {}
        prompt = _shot_blocking_prompt(build_shot, stored)
        try:
            scene = _generated_blocking_scene(
                build_shot, assets, stored, llm,
                progress=(position, total),
            )
        except Exception as error:
            if _is_interrupt(error):
                # A Cancel press is not a scene failure: end the job instead
                # of rebuilding the rest of the film one fallback at a time.
                raise
            print("[FilmAuteurStudio] blocking scene failed: %s" % error)
            continue
        record.update({
            "scene": scene,
            "prompt": prompt,
            "built": "heuristic",
            "version": 4,
            # The names this scene's cast came from, so the ghost check knows
            # an actor is real even when the shot's verb is not in its lists.
            "cast": [
                entry["name"]
                for entry in _blocking_cast(build_shot, assets, stored)
            ],
        })
        if beats:
            record["beats"] = beats
        record.update(_scene_fingerprints(scene))
        record.pop("edited", None)
        shot["blocking"] = record
        previous_scene = scene
        previous_heading = str(shot.get("heading") or "")
        remember(place, scene, shot_text)
    # A place's whole set plays in every shot of that place. The loop builds
    # each shot in story order, so the first shot cannot know a prop that a
    # later shot of the same place names. The place's layout now holds them
    # all: add the ones this shot leaves out at their place mark. Only a scene
    # that still matches its baseline is touched, and its camera keys are
    # kept, so a close-up stays a close-up.
    if cancelled and cancelled():
        return
    for shot in shots:
        if not isinstance(shot, dict):
            continue
        blocking = shot.get("blocking")
        scene = blocking.get("scene") if isinstance(blocking, dict) else None
        if not isinstance(scene, dict):
            continue
        if (str(blocking.get("built") or "") == "studio"
                or blocking.get("edited") is True
                or not _blocking_scene_untouched(scene, blocking)):
            continue
        layout = place_sets.get(_shot_location(str(shot.get("heading") or "")))
        if not isinstance(layout, dict):
            continue
        if add_place_set(scene, layout, _shot_blocking_prompt(shot, stored)):
            blocking.update(_scene_fingerprints(scene))


def _scene_fingerprints(scene):
    """The fingerprint record for one scene, or ``{}`` when previz is unavailable."""
    try:
        from .nodes_previz import scene_fingerprints
        return scene_fingerprints(scene)
    except Exception:
        return {}


def _shot_blocking_hash(shot):
    """The blocking scene's part of a shot's render and storyboard keys."""
    blocking = _shot_blocking(shot, recorded_prompt=True)
    if blocking is None:
        return ""
    try:
        from .nodes_previz import scene_signature
        return scene_signature(blocking["scene"])
    except Exception:
        return ""


def _h3_frame_count(seconds):
    """The exact pixel-frame count one H3 pass conditions on.

    This is ``nodes_film._seconds_to_frames``: 24 fps, rounded, then snapped up
    to H3's 17k+5 pixel-frame grid. The ControlNet control video must use the
    same count, or the patch trims or holds frames to meet the latent span.
    """
    try:
        from .nodes_film import _seconds_to_frames
        return int(_seconds_to_frames(seconds))
    except Exception:
        frames = max(5, int(round(float(seconds) * 24.0)))
        return frames + (5 - (frames % 17)) % 17


#: Defaults and allowed values for the ControlNet tab, matching the node's
#: declared widgets so a project saved before the tab existed still renders
#: with the same values the tab shows.
_CONTROLNET_DEFAULTS = {
    "enable_controlnet": True,
    "pose_translation_scale": 1.0,
    "track_targets": "all_foreground",
    "track_points_per_actor": "head_torso",
    "include_background_lock_tracks": True,
    "include_frame0_composition_guides": False,
    "include_canny_edges": False,
    "mask_target": "primary",
    "mask_grow_px": 0,
    "depth_near": 0.5,
    "depth_far": 20.0,
    "canny_low_threshold": 0.18,
    "canny_high_threshold": 0.38,
    "strength": 1.0,
    "start_percent": 0.0,
    "end_percent": 1.0,
}


def _controlnet_settings(settings):
    """The ControlNet tab's values, clamped and defaulted for one render."""
    settings = settings if isinstance(settings, dict) else {}

    def number(name, low, high):
        default = _CONTROLNET_DEFAULTS[name]
        try:
            value = float(settings.get(name, default))
        except (TypeError, ValueError):
            value = float(default)
        return max(low, min(high, value))

    def choice(name, allowed):
        value = str(settings.get(name) or _CONTROLNET_DEFAULTS[name]).strip().lower()
        return value if value in allowed else _CONTROLNET_DEFAULTS[name]

    def flag(name):
        default = bool(_CONTROLNET_DEFAULTS[name])
        value = settings.get(name, default)
        if value is None:
            return default
        if isinstance(value, str):
            return value.strip().lower() not in ("", "0", "false", "off", "no")
        return bool(value)

    return {
        "enable_controlnet": flag("enable_controlnet"),
        "pose_translation_scale": number("pose_translation_scale", 0.0, 4.0),
        "track_targets": choice("track_targets", ("all_foreground", "primary")),
        "track_points_per_actor": choice(
            "track_points_per_actor", ("head_torso", "full_body")
        ),
        "include_background_lock_tracks": flag("include_background_lock_tracks"),
        "include_frame0_composition_guides": flag(
            "include_frame0_composition_guides"
        ),
        "include_canny_edges": flag("include_canny_edges"),
        "mask_target": choice("mask_target", ("primary", "all_foreground")),
        "mask_grow_px": int(number("mask_grow_px", 0.0, 24.0)),
        "depth_near": number("depth_near", 0.05, 100.0),
        "depth_far": number("depth_far", 0.1, 500.0),
        "canny_low_threshold": number("canny_low_threshold", 0.0, 1.0),
        "canny_high_threshold": number("canny_high_threshold", 0.0, 1.0),
        "strength": number("strength", 0.0, 10.0),
        "start_percent": number("start_percent", 0.0, 1.0),
        "end_percent": number("end_percent", 0.0, 1.0),
    }


def _queue_blocking_targets(action, settings, shots, stored=None):
    """The shots a whole-film queue must stage before it renders them.

    Blocking is built by the Blocking tab and by a Queue all with Enable
    ControlNet on. That queue fills only the shots that have no setup yet: a
    saved setup, generated or edited, is never restaged. Write, Re-plan and
    every other action return no shots.
    """
    if str(action or "").strip().lower() not in ("inspect", "render"):
        return []
    if not _controlnet_settings(settings).get("enable_controlnet"):
        return []
    targets = []
    for shot in shots or []:
        if not isinstance(shot, dict):
            continue
        if not str(shot.get("id") or "").strip():
            continue
        if _shot_blocking(shot, stored) is not None:
            continue
        targets.append(shot)
    return targets


def _shot_control_frames(shot, settings, out_width=None, out_height=None,
                         seconds=None):
    """One shot's Blocking depth pass, as the ControlNet's control video.

    The pass renders at the Blocking tab's own film-aspect preview size and is
    resized to this shot's H3 size. ``seconds`` is the length the shot pass is
    actually given, so its frame count is exactly the H3 grid count that pass
    samples; the ControlNet then has no frames to trim or hold. Every ControlNet
    tab value is passed through, so the track, mask, depth and edge settings
    shape this exact pass.
    """
    blocking = _shot_blocking(shot, recorded_prompt=True)
    if blocking is None:
        return None
    try:
        from .nodes_previz import depth_tensor, film_size
    except Exception as error:
        print("[FilmAuteurStudio] blocking previz is unavailable: %s" % error)
        return None
    width, height = film_size(str(settings.get("aspect_ratio") or "16:9"))
    try:
        length = float(seconds if seconds is not None else shot.get("duration") or 0.0)
    except (TypeError, ValueError):
        length = 0.0
    frame_count = _h3_frame_count(max(0.5, length))
    options = _controlnet_settings(settings)
    # The switch, strength and the apply window belong to the caller and the
    # apply node, not the renderer.
    for name in ("enable_controlnet", "strength", "start_percent", "end_percent"):
        options.pop(name, None)
    return depth_tensor(
        blocking["scene"], width, height, frame_count,
        out_width=out_width, out_height=out_height,
        **options,
    )


def _shot_previz_picture(shot, aspect_ratio, project_path, node_id,
                         created_files=None):
    """Frame 0 of a shot's blocking, saved as its storyboard reference.

    The picture is the lit previz frame, not the depth pass or the composition
    guide: the storyboard is asked to keep where every body and the camera
    stand, never the guide lines. It is saved once per scene and reused while
    the scene, the film aspect and the renderer stay the same.
    """
    blocking = _shot_blocking(shot, recorded_prompt=True)
    if blocking is None:
        return None
    # A storyboard reference has to become an IMAGE tensor. A host without
    # torch (the test suite's stub) simply renders the storyboard without the
    # blocking picture instead of saving a file it cannot attach.
    try:
        import numpy as np
        import torch
        if not hasattr(torch, "from_numpy"):
            return None
    except Exception:
        return None
    try:
        from .nodes_previz import render_previz_frame, scene_signature
        width, height = _previz_film_size(aspect_ratio)
    except Exception as error:
        print("[FilmAuteurStudio] blocking reference unavailable: %s" % error)
        return None
    signature = _hash_text(
        "blocking-frame-v1|%s|%dx%d"
        % (scene_signature(blocking["scene"]), width, height)
    )
    cached = blocking.get("frame") if isinstance(blocking.get("frame"), dict) else {}
    try:
        frame = render_previz_frame(blocking["scene"], width, height)
    except Exception as error:
        print("[FilmAuteurStudio] blocking reference render failed: %s" % error)
        return None
    if cached.get("hash") == signature and _asset_exists(cached):
        asset = dict(cached)
    else:
        asset = _save_image_asset(
            node_id, frame, "blocking", int(shot.get("index") or 1),
            "%s_previz" % shot.get("id"),
            created_files=created_files, project_path=project_path,
        )
        asset.update({"hash": signature, "shot_id": shot.get("id")})
        blocking["frame"] = dict(asset)
    tensor = torch.from_numpy(np.asarray(frame, dtype=np.float32)).unsqueeze(0)
    frame = None
    return {
        "asset": dict(asset, name=_BLOCKING_PICTURE_NAME,
                      storyboard_role="blocking"),
        "tensor": tensor,
    }


def _previz_film_size(aspect_ratio):
    from .nodes_previz import film_size
    return film_size(aspect_ratio)


def _studio_model_key(settings):
    return json.dumps({
        name: settings.get(name)
        for name in (
            "video_model", "image_model_file", "h3_clip", "video_vae_file",
            "image_vae_file", "audio_vae_file", "controlnet_file", "weight_dtype",
            "distribution_mode", "manual_unet_device", "manual_clip_device",
            "manual_vae_device", "model_attention_backend", "turbo_lora",
            "turbo_lora_strength", "upscale_lora", "upscale_lora_strength",
            "location_lora", "location_lora_strength", "video_loras_json",
            "image_loras_json",
        )
    }, sort_keys=True)


def _resolve_studio_models(settings, with_controlnet=True):
    """Load the Models tab's files and return the routed model variants."""
    cache_key = _studio_model_key(settings)
    if not with_controlnet:
        cache_key += "|no-controlnet"
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    video_model = str(settings.get("video_model") or "none").strip()
    if video_model in ("", "none"):
        raise RuntimeError(
            "[FilmAuteurStudio] choose a video model in the Models tab before queueing"
        )
    from .nodes_loaders import TriXopeUniversalLoaderMultiGPU

    loader = TriXopeUniversalLoaderMultiGPU()
    model, image_model, clip, video_vae, image_vae, audio_vae = loader.load_all(
        unet_name=video_model,
        image_unet_name=str(settings.get("image_model_file") or "none"),
        clip_name1=str(settings.get("h3_clip") or "none"),
        clip_name2="none",
        vae_name=str(settings.get("video_vae_file") or "none"),
        image_vae_name=str(settings.get("image_vae_file") or "none"),
        audio_vae_name=str(settings.get("audio_vae_file") or "none"),
        model_type="minimax",
        distribution_mode=str(settings.get("distribution_mode")
                             or "Auto: UNet GPU0 / Encoders GPU1"),
        weight_dtype=str(settings.get("weight_dtype") or "default"),
        manual_unet_device=str(settings.get("manual_unet_device")
                               or _default_device_name()),
        manual_clip_device=str(settings.get("manual_clip_device")
                               or _default_device_name(secondary=True)),
        manual_vae_device=str(settings.get("manual_vae_device")
                              or _default_device_name(secondary=True)),
        model_attention_backend=str(settings.get("model_attention_backend")
                                    or "ComfyUI default"),
    )
    if clip is None:
        raise RuntimeError(
            "[FilmAuteurStudio] choose an H3 CLIP in the Models tab before queueing"
        )
    if video_vae is None:
        raise RuntimeError(
            "[FilmAuteurStudio] choose a video VAE in the Models tab before queueing"
        )
    if audio_vae is None:
        raise RuntimeError(
            "[FilmAuteurStudio] choose an audio VAE in the Models tab before queueing"
        )

    turbo = str(settings.get("turbo_lora") or "none")
    base_rows = []
    if turbo not in ("", "none"):
        base_rows.append((turbo, float(settings.get("turbo_lora_strength", 1.0) or 1.0)))
    base_rows.extend(_lora_rows(settings.get("video_loras_json")))

    shot_model = _apply_lora_stack(model, base_rows)
    # A location reference video is the 360 look, not the shot's look: the
    # speed/turbo LoRA and the 360 LoRA only, with every look LoRA in between
    # deliberately left out.
    location_rows = list(base_rows[:1])
    location_lora = str(settings.get("location_lora") or "none")
    if location_lora not in ("", "none"):
        location_rows.append(
            (location_lora, float(settings.get("location_lora_strength", 1.0) or 1.0))
        )
    location_model = _apply_lora_stack(model, location_rows)
    # The upscale pass keeps the film's look and adds its own resizer LoRA.
    upscale_rows = []
    upscale_lora = str(settings.get("upscale_lora") or "none")
    if upscale_lora not in ("", "none"):
        upscale_rows.append(
            (upscale_lora, float(settings.get("upscale_lora_strength", 1.0) or 1.0))
        )
    upscale_model = _apply_lora_stack(shot_model, upscale_rows)
    image_rows = _lora_rows(settings.get("image_loras_json"))
    if image_rows:
        image_model = _apply_lora_stack(image_model, image_rows)

    result = {
        "model": shot_model,
        "image_model": image_model,
        "upscale_model": upscale_model,
        "location_model": location_model,
        "clip": clip,
        "video_vae": video_vae,
        "image_vae": image_vae,
        "audio_vae": audio_vae,
        "controlnet_patch": (
            _load_model_patch(settings.get("controlnet_file"))
            if with_controlnet else None
        ),
    }
    _MODEL_CACHE.clear()
    _MODEL_CACHE[cache_key] = result
    print(
        "[FilmAuteurStudio] models loaded: %s%s, %d video LoRA(s), 360 %s, upscale %s"
        % (
            video_model,
            "" if str(settings.get("image_model_file") or "none") == "none"
            else " + " + str(settings.get("image_model_file")),
            len(base_rows), location_lora, upscale_lora,
        )
    )
    return result


def _aspect_ratio_only(value):
    """The ratio in an aspect label: "21:9 (Ultrawide)" -> "21:9"."""
    match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)",
                     str(value or ""))
    if not match:
        return ""
    return "%s:%s" % (match.group(1), match.group(2))


def _run_write_stage(settings, *, script_override="", audio_override=None,
                     script_text_file="", script_audio_file="", project_path=""):
    """Run the H3 Screenwriter's pipeline inside this node.

    The Screenwriter node's own editor controls are widget values here, so the
    same Python planning stages, prompts and caches are used unchanged. Only the
    model picker moved to the Models tab (text_clip).
    """
    try:
        from .nodes_writing import ScreenplayFormatterNode, _story_brief
    except Exception as error:
        raise RuntimeError(
            "[FilmAuteurStudio] the screenwriter is unavailable: %s" % error
        )
    # The formatter routes every LLM prompt through this thread-local, and only
    # its own process_screenplay sets it. Calling _process_screenplay directly
    # (as this node does) has to set it too, or the prompts fall through to
    # Ollama with no URL and fail with "unknown url type: '/api/generate'".
    try:
        from .nodes_writing import _SCREENPLAY_RUN
    except Exception:
        _SCREENPLAY_RUN = None
    text_model = str(settings.get("text_clip") or "").strip()
    if not text_model or text_model.lower() == "none":
        raise RuntimeError(
            "[FilmAuteurStudio] choose a text model in the Models tab "
            "(a Local: encoder or an Ollama: model)"
        )
    writer = ScreenplayFormatterNode()
    ollama_model = ""
    if text_model.lower().startswith("ollama:"):
        ollama_model = text_model.split(":", 1)[1].strip()
        if not ollama_model or ollama_model.lower() in (
            "none", "none / ollama offline",
        ):
            raise RuntimeError(
                "[FilmAuteurStudio] Ollama has no model selected; start Ollama "
                "and choose an Ollama: model in the Models tab"
            )
    clip = None if ollama_model else writer._resolve_local_llm(text_model)
    if not ollama_model and clip is None:
        raise RuntimeError(
            "[FilmAuteurStudio] %s is neither a local text model nor an "
            "Ollama: model" % text_model
        )
    source = str(settings.get("script_override_mode") or "off").strip().lower()
    if source not in ("story", "text", "audio"):
        source = "off"
    override_text = str(script_override or "").strip()
    if source == "text" and not override_text:
        # The folder button's copied text file is the project's own source. It
        # wins over a hidden text widget left by another project; the socket
        # above still wins over both.
        path = _source_file_path(project_path, script_text_file)
        if path:
            override_text = _read_text_source(path).strip()
            if override_text:
                print(
                    "[FilmAuteurStudio] Script Mode text read from %s" % path
                )
        else:
            override_text = str(
                settings.get("script_override_text") or ""
            ).strip()
    elif not override_text:
        override_text = str(settings.get("script_override_text") or "").strip()
    if source == "audio" and audio_override is None:
        path = _source_file_path(project_path, script_audio_file)
        if path:
            try:
                audio_override = _load_audio_file(path)
            except Exception as error:
                raise RuntimeError(
                    "[FilmAuteurStudio] cannot read the Script Mode "
                    "audio file %s: %s" % (path, error)
                ) from error
    if source == "audio" and audio_override is None:
        raise RuntimeError(
            "[FilmAuteurStudio] script source is audio but no audio is loaded; "
            "use the folder button beside Script Mode or connect audio_override"
        )
    raw_script = str(settings.get("write_raw_script") or "")
    print(
        "[FilmAuteurStudio] writing the screenplay with %s%s (source: %s)"
        % (text_model, " on %s" % _ollama_url() if ollama_model else "", source)
    )
    output_format = str(settings.get("write_output_format") or "Standard Plain Text")
    previous_clip = getattr(_SCREENPLAY_RUN, "clip", None) if _SCREENPLAY_RUN else None
    if _SCREENPLAY_RUN is not None:
        _SCREENPLAY_RUN.clip = clip
    try:
        result = writer._process_screenplay(
            auto_capitalize_headers=bool(settings.get("write_auto_capitalize", True)),
            output_format=output_format,
            # The writer plans every shot list for the frame the film
            # renders in, so the Render tab's aspect is its target aspect.
            # The render label is "21:9 (Ultrawide)"; the writer's prompt
            # only needs the ratio before it.
            default_aspect_ratio=_aspect_ratio_only(
                settings.get("aspect_ratio")) or "16:9",
            use_ollama_ai=bool(ollama_model),
            ollama_model=ollama_model or text_model,
            ollama_url=_ollama_url() if ollama_model else "",
            script_override_mode=source,
            trigger_words=str(settings.get("write_trigger_words") or ""),
            raw_script=raw_script,
            characters_json=str(settings.get("write_characters_json") or "[]"),
            locations_json=str(settings.get("write_locations_json") or "[]"),
            # Every Write/Process Screenplay writes; the completed result is
            # then locked into the project and reused by the timeline.
            lock_last_generation=False,
                script_override_text=override_text if source == "text" else "",
            props_json=str(settings.get("write_props_json") or "[]"),
            script_override_audio=audio_override if source == "audio" else None,
            style_preset=str(settings.get("write_style_preset") or "Custom"),
            custom_style=str(settings.get("write_custom_style") or ""),
            clip=clip,
            story_brief=_story_brief(
                str(settings.get("write_story_genre") or ""),
                str(settings.get("write_story_structure") or ""),
                str(settings.get("write_story_flow") or ""),
                str(settings.get("write_story_period") or ""),
                str(settings.get("write_story_premise") or ""),
            ),
            target_minutes=int(settings.get("write_story_duration") or 1),
        )
    finally:
        if _SCREENPLAY_RUN is not None:
            if previous_clip is None:
                try:
                    del _SCREENPLAY_RUN.clip
                except AttributeError:
                    pass
            else:
                _SCREENPLAY_RUN.clip = previous_clip
    outputs = result.get("result") if isinstance(result, dict) else None
    if not isinstance(outputs, tuple) or len(outputs) < 11:
        raise RuntimeError("[FilmAuteurStudio] the writer returned no screenplay")
    (script, shot_list, story_beats, story_length, shot_count, shot_lengths,
     characters, props, locations, palette, asset_list) = outputs[:11]
    stored = ""
    try:
        stored = str((result.get("ui") or {}).get("stored_generation", [""])[0] or "")
    except (AttributeError, IndexError, TypeError):
        stored = ""
    written = {
        "script": str(script or ""),
        "shot_list": str(shot_list or ""),
        "story_beats": str(story_beats or ""),
        "story_length": int(story_length or 0),
        "shot_count": int(shot_count or 0),
        "shot_lengths": [int(value) for value in (shot_lengths or [])],
        "stored_generation": stored,
        "lists": {
            "character_list": str(characters or ""),
            "prop_list": str(props or ""),
            "location_list": str(locations or ""),
            "color_palette": str(palette or ""),
            "asset_list": str(asset_list or ""),
        },
        # The writer's own <Subject N> table, kept with the project so a shot
        # whose prompt lost its definitions still resolves every label.
        "subject_labels": {
            str(number): info
            for number, info in _shot_subject_labels(
                {"prompt": str(shot_list or "")}
            ).items()
        },
    }
    print(
        "[FilmAuteurStudio] screenplay written: %d chars, %d shot(s), %d character(s), "
        "%d prop(s), %d location(s)"
        % (
            len(written["script"]), written["shot_count"],
            len(_list_entries(written["lists"]["character_list"])),
            len(_list_entries(written["lists"]["prop_list"])),
            len(_list_entries(written["lists"]["location_list"])),
        )
    )
    if not any(
        _list_entries(written["lists"][key])
        for key in ("character_list", "prop_list", "location_list")
    ):
        print(
            "[FilmAuteurStudio] the writer returned no characters, props or "
            "locations, so reference generation has nothing to build; re-run the "
            "screenplay after checking the text model and the writing log above"
        )
    return written


# ---------------------------------------------------------------------------
# Override batches.
# ---------------------------------------------------------------------------

def _override_asset(values, key, identity, time_of_day=""):
    overrides = values.get("_override_assets") if isinstance(values, dict) else None
    if not isinstance(overrides, dict):
        return None
    bucket = overrides.get(key)
    if not isinstance(bucket, dict):
        return None
    wanted = _entry_asset_identity(key, {
        "name": identity, "time_of_day": time_of_day,
    })
    asset = bucket.get(wanted)
    return asset if isinstance(asset, dict) else None


def _replace_asset(assets, key, asset):
    if not isinstance(assets, dict):
        return
    entries = assets.get(key)
    entries = list(entries) if isinstance(entries, list) else []
    identity = _asset_identity(key, asset)
    kept = [
        item for item in entries
        if _asset_identity(key, item) != identity
    ]
    kept.append(asset)
    assets[key] = kept


def _batch_images(batch):
    """Split an IMAGE value (tensor or list) into one-frame batches."""
    if batch is None:
        return []
    if isinstance(batch, (list, tuple)):
        images = []
        for item in batch:
            images.extend(_batch_images(item))
        return images
    try:
        count = int(batch.shape[0])
    except (AttributeError, IndexError, TypeError, ValueError):
        return [batch]
    return [batch[index:index + 1] for index in range(max(0, count))]


def _video_frame_batch(value):
    """Decode a VIDEO input into an HxWxC float frame array."""
    import numpy as np

    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            if item is not None:
                return _video_frame_batch(item)
        return None
    getter = getattr(value, "get_components", None)
    if callable(getter):
        try:
            components = getter()
        except Exception:
            components = None
        images = getattr(components, "images", None)
        if images is not None:
            if hasattr(images, "detach"):
                images = images.detach().float().cpu()
                if images.ndim == 4 and images.shape[1] in (1, 3, 4):
                    images = images.permute(0, 2, 3, 1)
            frames = np.asarray(images, dtype=np.float32)
            if frames.ndim == 3:
                frames = frames[None, ...]
            return np.clip(frames, 0.0, 1.0)
    saver = getattr(value, "save_to", None)
    if callable(saver):
        import os
        import tempfile
        handle = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        path = handle.name
        handle.close()
        try:
            saver(path)
            frames = []
            import av
            with av.open(path) as container:
                for frame in container.decode(video=0):
                    frames.append(frame.to_ndarray(format="rgb24"))
            if frames:
                return np.stack(frames).astype(np.float32) / 255.0
        except Exception as error:
            print("[FilmAuteurStudio] could not read the video override: %s" % error)
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
    print("[FilmAuteurStudio] the ref_video_batch_override value was not a readable video")
    return None


def _stage_override_assets(node_id, project, values, assets, *,
                           ref_image_batch_override=None,
                           ref_video_batch_override=None,
                           keyframe_batch_override=None):
    """Save the supplied batches as project assets, in list/shot order.

    An override replaces that entry's generation: the identity is recorded here
    and the generation loops keep the saved asset instead of rendering it.
    """
    overrides = {
        "character_list": {}, "prop_list": {},
        "location_list": {}, "storyboards": {},
    }
    project_path = project.get("project_path") or ""
    character_entries = _list_entries(values.get("character_list"))
    prop_entries = _list_entries(values.get("prop_list"))
    reference_entries = character_entries + prop_entries

    images = _batch_images(ref_image_batch_override)
    if images:
        if not reference_entries:
            print("[FilmAuteurStudio] reference image override supplied but the script lists no characters or props")
        if len(images) > len(reference_entries):
            print("[FilmAuteurStudio] %d reference image(s) supplied; only %d list entries exist"
                  % (len(images), len(reference_entries)))
        for index, image in enumerate(images[:len(reference_entries)]):
            entry = reference_entries[index]
            key = "character_list" if index < len(character_entries) else "prop_list"
            try:
                asset = _save_image_asset(
                    node_id, image, "override_references", index + 1,
                    entry["name"], project_path=project_path,
                )
            except Exception as error:
                print("[FilmAuteurStudio] could not save reference override %s: %s"
                      % (entry["name"], error))
                continue
            asset["name"] = entry["name"]
            asset["override"] = True
            overrides[key][entry["name"]] = asset
            _replace_asset(assets, key, asset)
            print("[FilmAuteurStudio] reference override: %s" % entry["name"])

    shots = [shot for shot in (project.get("shots") or []) if isinstance(shot, dict)]
    frames = _batch_images(keyframe_batch_override)
    if frames:
        if not shots:
            print("[FilmAuteurStudio] keyframe override supplied but the timeline has no shots")
        for index, (shot, image) in enumerate(zip(shots, frames)):
            try:
                asset = _save_image_asset(
                    node_id, image, "override_keyframes", index + 1,
                    "shot_%02d" % index, project_path=project_path,
                )
            except Exception as error:
                print("[FilmAuteurStudio] could not save keyframe override for %s: %s"
                      % (shot.get("id"), error))
                continue
            asset["shot_id"] = str(shot.get("id") or "")
            asset["override"] = True
            overrides["storyboards"][asset["shot_id"]] = asset
            _replace_asset(assets, "storyboards", asset)
            shot["keyframe"] = asset.get("file")
            shot["frame"] = asset.get("url")
            print("[FilmAuteurStudio] keyframe override: %s" % shot.get("id"))

    videos = (ref_video_batch_override
              if isinstance(ref_video_batch_override, (list, tuple))
              else [ref_video_batch_override])
    videos = [video for video in videos if video is not None]
    location_entries = _location_plate_entries(
        _list_entries(values.get("location_list")), shots,
        _storyboard_scene_times(shots),
    )
    if videos:
        if not location_entries:
            print("[FilmAuteurStudio] location video override supplied but the script lists no locations")
        for index, (entry, video) in enumerate(zip(location_entries, videos), 1):
            frame_batch = _video_frame_batch(video)
            if frame_batch is None or len(frame_batch) < 1:
                continue
            filtered = _filter_location_frames(frame_batch)
            if len(filtered) < 1:
                print("[FilmAuteurStudio] location override %s decoded to no frames" % entry["name"])
                continue
            try:
                asset = _save_video_asset(
                    node_id, filtered, "location_list", index, entry["name"],
                    reference_batch=None, write_poster=False,
                    project_path=project_path,
                )
            except Exception as error:
                print("[FilmAuteurStudio] could not save location override %s: %s"
                      % (entry["name"], error))
                continue
            asset["name"] = entry["name"]
            asset["override"] = True
            asset = _with_location_time(asset, entry.get("time_of_day"))
            asset["reference_file"] = asset["file"]
            asset["reference_video_url"] = asset.get("video_url", "")
            asset["reference_frames"] = int(len(filtered))
            asset["reference_every_nth"] = LOCATION_REFERENCE_SELECT_EVERY_NTH
            asset["reference_skip_first"] = LOCATION_REFERENCE_SKIP_FIRST_IMAGES
            asset["image_file"] = ""
            asset["image_url"] = ""
            asset["pipeline"] = LOCATION_PIPELINE
            overrides["location_list"][
                _entry_asset_identity("location_list", entry)
            ] = asset
            _replace_asset(assets, "location_list", asset)
            print(
                "[FilmAuteurStudio] location override: %s%s"
                % (entry["name"], _location_hour_label(entry))
            )

    return overrides


__all__ = ["FilmAuteurStudio"]
