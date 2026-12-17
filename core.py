"""Pure helpers for MiniMax H3 temporal windows, timestamped story beats and DLSS 5 sizes."""
from __future__ import annotations

import math
import re

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FPS = 24
AUDIO_LATENT_FPS = 40
_TIMESTAMPED_BEAT = re.compile(
    r"^\s*\[\s*(?P<start>\d{1,3}:\d{2}(?::\d{2})?(?:\.\d+)?)"
    r"\s*(?:[-–]\s*(?P<end>\d{1,3}:\d{2}(?::\d{2})?(?:\.\d+)?))?"
    r"\s*\]\s*(?P<text>.+?)\s*$"
)
_TIMESTAMP = re.compile(r"^\d{1,3}:\d{2}(?::\d{2})?(?:\.\d+)?$")
_CROSSFADE_CUE = re.compile(r"\b(?:cross[\s-]?fade|dissolve)\b", re.IGNORECASE)
_CUT_CUE = re.compile(r"\b(?:cut\s+to|hard\s+cut|scene\s+cut|new\s+scene)\b", re.IGNORECASE)


def parse_timestamp(value: str) -> float:
    """Parse MM:SS[.sss] or HH:MM:SS[.sss] as seconds."""
    if not _TIMESTAMP.fullmatch(value):
        raise ValueError(f"Invalid timestamp {value!r}; use MM:SS or HH:MM:SS")
    parts = value.split(":")
    if len(parts) == 2:
        hours, minutes, seconds = 0, int(parts[0]), float(parts[1])
    else:
        hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"Invalid timestamp {value!r}; minutes and seconds must be below 60")
    return hours * 3600 + minutes * 60 + seconds


def dlss_label_scale(label):
    """The upscale factor of a DLSS 5 size label (``"1.5x (Quality)"`` -> 1.5), or None.

    DLSS sizes are runtime presets with free-form names, so anything that needs a particular
    factor reads the label's leading number here instead of hard-coding a string the runtime
    owns. Labels with no leading number (a placeholder such as ``"Standard"``) have no factor.
    """
    digits = ""
    for char in str(label).strip().lower():
        if char.isdigit() or (char == "." and digits):
            digits += char
        elif digits:
            break
        else:
            return None
    try:
        return float(digits)
    except ValueError:
        return None


def dlss_size_label(value, labels):
    """The entry in ``labels`` that matches a stored DLSS 5 size value, or the first entry.

    A current label wins, so a saved workflow keeps its selection. Anything else is mapped to the
    closest selection instead of being handed to the DLSS runtime: a value that carries a factor
    ("1.5", "1.5x (Quality)") picks the nearest factor, and a value that only names a size
    ("Quality") picks the label carrying that name. An unrecognisable value falls back to the
    first entry, which is the native mode.
    """
    choices = [str(label) for label in (labels or [])]
    if not choices:
        return ""
    text = str(value if value is not None else "").strip()
    if text in choices:
        return text
    scale = dlss_label_scale(text)
    if scale:
        best = None
        for label in choices:
            known = dlss_label_scale(label)
            if not known:
                continue
            score = abs(known - scale)
            if best is None or score < best[0]:
                best = (score, label)
        if best is not None:
            return best[1]
    else:
        folded = text.casefold()
        if folded:
            for label in choices:
                if folded in label.casefold():
                    return label
    return choices[0]


def format_timestamp(seconds: float) -> str:
    """Format a non-negative time as HH:MM:SS.mmm."""
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remainder = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{remainder:06.3f}"


def parse_timestamped_beats(script: str) -> list[dict]:
    """Parse explicit or next-marker-ended timestamped story beats.

    Supported lines: ``[00:00:05-00:00:12] beat`` and ``[00:00:12] beat``.
    A beat without an end stops at the next beat start; the last such beat
    extends to the end of whichever output chunk contains it.
    """
    beats = []
    for line_number, line in enumerate(script.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _TIMESTAMPED_BEAT.match(line)
        if match is None:
            raise ValueError(
                f"Line {line_number}: expected [MM:SS-MM:SS] beat or [MM:SS] beat"
            )
        start = parse_timestamp(match.group("start"))
        end_text = match.group("end")
        end = parse_timestamp(end_text) if end_text else None
        if end is not None and end <= start:
            raise ValueError(f"Line {line_number}: beat end must be after its start")
        beats.append({"start": start, "end": end, "text": match.group("text")})
    if not beats:
        raise ValueError("Provide at least one timestamped story beat")
    starts = [beat["start"] for beat in beats]
    if starts != sorted(starts) or len(set(starts)) != len(starts):
        raise ValueError("Story beats must have unique timestamps in ascending order")
    for index, beat in enumerate(beats[:-1]):
        if beat["end"] is None:
            beat["end"] = beats[index + 1]["start"]
        elif beat["end"] > beats[index + 1]["start"]:
            raise ValueError(f"Beat at {format_timestamp(beat['start'])} overlaps the next beat")
    return beats


def select_beats_for_window(beats: list[dict], window_start: float,
                            window_end: float) -> str:
    """Clip intersecting beats and label their chunk-local and global times."""
    if window_start < 0 or window_end <= window_start:
        raise ValueError("window must have a non-negative start and positive duration")
    selected = []
    for beat in beats:
        start = max(beat["start"], window_start)
        end = min(beat["end"] if beat["end"] is not None else window_end, window_end)
        if start >= end:
            continue
        selected.append(
            f"[local {format_timestamp(start - window_start)}-{format_timestamp(end - window_start)}; "
            f"global {format_timestamp(start)}-{format_timestamp(end)}] {beat['text']}"
        )
    if not selected:
        return ""
    header = (
        f"Generate this chunk from global time {format_timestamp(window_start)} "
        f"to {format_timestamp(window_end)}. Follow only these beats in order; "
        "local timestamps are relative to this chunk."
    )
    return header + "\n" + "\n".join(selected)


def explicit_transition_mode(text: str) -> str | None:
    """Return a transition explicitly named in a beat, or None for continuation."""
    if _CROSSFADE_CUE.search(text):
        return "crossfade"
    if _CUT_CUE.search(text):
        return "cut"
    lowered = str(text or "").strip().lower()
    if lowered == "cut":
        return "cut"
    if "cross dissolve" in lowered or "cross-dissolve" in lowered:
        return "crossfade"
    return None


def transition_for_overlap(beats: list[dict], start_frame: int, end_frame: int) -> dict | None:
    """Find the first explicitly cued transition whose beat begins in an overlap."""
    if start_frame < 0 or end_frame < start_frame:
        raise ValueError("overlap must have non-negative, ordered frame boundaries")
    for beat in beats:
        mode = explicit_transition_mode(beat["text"])
        frame = int(round(beat["start"] * FPS))
        if mode is not None and start_frame <= frame < end_frame:
            return {"mode": mode, "frame": frame}
    return None


def window_join_mode(transition_mode, prompt_transition, cut_tokens,
                     start_token, beats, start_frame, overlap_end_frame,
                     enforce_cuts=False, continuous_action=False):
    """How one H3 sliding window joins the window before it.

    A scene cut is timeline data and always owns its window boundary. The
    user's transition mode then wins over ``enforce_cuts``: continue and prompt
    are explicit shot-join choices, so a screenplay beat cannot turn them into
    a hard cut. Auto follows the beats when enforce_cuts is on and otherwise
    follows the first explicitly cued transition in the overlap.
    """
    if cut_tokens and start_token in cut_tokens:
        return "cut", start_frame
    mode = str(transition_mode or "auto").strip().lower()
    if mode == "cut":
        return "cut", start_frame
    if mode == "prompt":
        return (prompt_transition, start_frame) if prompt_transition else (
            "continue", None,
        )
    if mode == "continue":
        return "continue", None
    if mode == "crossfade":
        return "crossfade", None
    if continuous_action:
        # A long continuous shot's beats are action prose, not cuts.
        beats = None
    if enforce_cuts and beats:
        cut = next((beat for beat in beats
                    if start_frame <= int(round(beat["start"] * FPS))
                    < overlap_end_frame), None)
        if cut is None:
            cut = next((beat for beat in beats
                        if start_frame <= int(round(beat["start"] * FPS))
                        <= overlap_end_frame), None)
        if cut is not None:
            return "cut", int(round(cut["start"] * FPS))
    cue = transition_for_overlap(beats, start_frame, overlap_end_frame) if beats else None
    if cue is not None:
        return cue["mode"], cue["frame"]
    return "continue", None


def transition_offset_tokens(window_start: int, overlap_tokens: int, transition_frame: int) -> int:
    """Map an absolute 24-fps transition frame to a local H3 overlap token offset."""
    if window_start < 0 or overlap_tokens < 0 or transition_frame < 0:
        raise ValueError("window, overlap, and transition positions must be non-negative")
    start_frame = video_frames_for_latents(window_start)
    end_frame = video_frames_for_latents(window_start + overlap_tokens)
    if not start_frame <= transition_frame <= end_frame:
        raise ValueError("transition frame must lie inside the window overlap")
    low, high = 0, overlap_tokens
    while low < high:
        middle = (low + high) // 2
        frame = video_frames_for_latents(window_start + middle) - start_frame
        if frame < transition_frame - start_frame:
            low = middle + 1
        else:
            high = middle
    return low


def video_frames_for_latents(latent_frames: int) -> int:
    """Return the H3 pixel-frame span represented by a video latent time axis."""
    if latent_frames < 0:
        raise ValueError("latent_frames must be non-negative")
    return sum(FRAME_PER_TOKEN[i % len(FRAME_PER_TOKEN)] for i in range(latent_frames))


def latent_step_for_frame(total: int, frame: int) -> int:
    """The H3 latent step that holds a pixel frame.

    H3 packs the first two steps with five frames before every five steps
    covers another seventeen. A render length is a grid length, so a window
    edge is a step edge. This is the one mapping both the studio's shot
    latent window and the upscale engine's latent decode use.
    """
    total = max(1, int(total))
    frame = max(0, int(frame))
    first_steps = 2
    frames_per_group = sum(FRAME_PER_TOKEN)
    latents_per_group = len(FRAME_PER_TOKEN)
    first_frames = sum(FRAME_PER_TOKEN[:first_steps])
    step = (
        first_steps + latents_per_group
        * ((frame - first_frames) // frames_per_group)
        if frame >= first_frames else 0
    )
    step = max(0, min(step, total - 1))
    while step + 1 < total and video_frames_for_latents(step + 1) <= frame:
        step += 1
    while step > 0 and video_frames_for_latents(step) > frame:
        step -= 1
    return step


def latent_step_range_for_frames(total: int, first: int, last: int) -> tuple[int, int]:
    """The H3 step range [step_from, step_to) that a pixel-frame window needs.

    The decode has to include the step that holds the last frame plus one as
    its right edge, so every boundary is a step edge.
    """
    total = max(1, int(total))
    first = max(0, int(first))
    last = max(first, int(last))
    step_from = latent_step_for_frame(total, first)
    step_to = min(total, latent_step_for_frame(total, max(first, last - 1)) + 1)
    return step_from, step_to


def select_beats_for_latent_window(beats: list[dict], start: int, end: int) -> str:
    """Select beats by an H3 latent window's absolute video-time boundaries."""
    if start < 0 or end <= start:
        raise ValueError("latent window must have a non-negative start and positive duration")
    start_seconds = video_frames_for_latents(start) / FPS
    end_seconds = video_frames_for_latents(end) / FPS
    return select_beats_for_window(beats, start_seconds, end_seconds)


def window_prompt_index_for(window_prompts, seconds) -> int:
    """Index of the shot prompt that owns a window's start, or -1.

    A scene fits one H3 run only while the whole scene fits one audio-safe
    window. A longer scene is tiled at its cuts, and every tiled window is
    sampled from its own noise: handed the whole scene's merged description,
    H3 stages the scene from its first action in each window, so the opening
    beat repeats once per shot. ``window_prompts`` lists
    ``(start_seconds, end_seconds, prompt)`` per shot in shot order, so each
    window is given the prompt of the shot it opens. A cut window opens on
    H3's latent grid, which rounds the cut's second up; that window still
    belongs to the shot after the cut.
    """
    chosen = -1
    for index, record in enumerate(window_prompts or ()):
        try:
            begins = float(record[0])
        except (TypeError, ValueError, IndexError):
            continue
        if begins > float(seconds) + 1e-6:
            break
        chosen = index
    return chosen



def remap_keyframes_for_window(keyframes_with_durations: list[tuple[dict, int]],
                               window_start: int, window_end: int) -> list[dict]:
    """Route every guide interval intersecting a chunk and rebase its anchor.

    Guide latents are retained intact; crossing clips are not cropped because
    arbitrary slices are not guaranteed to align with H3's temporal latent grid.
    """
    if window_start < 0 or window_end <= window_start:
        raise ValueError("window must have a non-negative start and positive duration")
    remapped = []
    for keyframe, duration_frames in keyframes_with_durations:
        frame_index = keyframe.get("resolved_frame_index")
        if not isinstance(frame_index, int) or frame_index < 0:
            raise ValueError("H3 keyframes require a non-negative integer resolved_frame_index")
        if not isinstance(duration_frames, int) or duration_frames <= 0:
            raise ValueError("H3 keyframe guide duration must be a positive integer")
        guide_end = frame_index + duration_frames
        if frame_index < window_end and guide_end > window_start:
            local_keyframe = keyframe.copy()
            local_keyframe["resolved_frame_index"] = frame_index - window_start
            remapped.append(local_keyframe)
    return remapped


def frames_to_audio_latents(frame_count: int) -> int:
    """Map a 24-fps video frame boundary to H3's 40-Hz audio latent grid."""
    if frame_count < 0:
        raise ValueError("frame_count must be non-negative")
    return (frame_count * AUDIO_LATENT_FPS + FPS // 2) // FPS


def requested_frames_to_latents(requested_frames: int) -> int:
    """Round to H3's supported 17k+5 frame length pattern (minimum 22 here)."""
    if requested_frames < 22:
        raise ValueError("window and overlap must be at least 22 frames")
    groups = max(1, (requested_frames - 5 + 16) // 17)
    return 2 + 5 * groups


#: Packed-sequence length at which ComfyUI's H3 audio stream stops being
#: sampled. Upstream reports keep the video correct at 34k-38k packed tokens
#: while the audio stream is already the model's silence latent, and decode
#: normally just below that range. Keep the pack underneath it.
H3_AUDIO_SAFE_TOKENS = 33000

#: Longest automatic sampling window. 124 frames is H3's trained clip length
#: and the length upstream reports as audio-safe; longer shots are sampled as
#: overlapping windows so every pass stays in that range.
H3_AUDIO_SAFE_WINDOW_FRAMES = 124

#: Longest shot one H3 pass supports.
H3_ONE_PASS_MAX_FRAMES = 362

#: H3 canvases, and therefore reference sizes, are multiples of this many pixels.
H3_CANVAS_MULTIPLE = 32

#: Smallest short edge a reference is scaled to when the audio-safe pack cannot
#: hold it at full size. Below this a face reference stops steering identity.
H3_REFERENCE_MIN_SHORT_EDGE = 256

#: Vision patch edge of the H3 text encoder's image and video processor.
#: The processor packs each frame on this grid before projecting it into the
#: text sequence, so reference pictures and videos spend text rows too.
H3_VISION_PATCH = 28

#: Fixed delimiter/instruction tokens Qwen adds for each reference item.
H3_VISION_OVERHEAD = 32


def h3_video_latents_for_frames(frame_count: int) -> int:
    """H3 video-latent span of a frame count already snapped onto 17j+5."""
    return 2 if int(frame_count) <= 5 else requested_frames_to_latents(int(frame_count))


def h3_reference_rows(height, width, latent_frames=1):
    """Rows one VAE-encoded reference adds to H3's packed sequence.

    The DiT packs a reference latent on its 2x2 spatial patch grid, so a
    reference at ``height`` x ``width`` pixels costs ``h/32 * w/32`` rows for
    every latent frame it spans.
    """
    latent_h = max(1, int(height) // 16)
    latent_w = max(1, int(width) // 16)
    return max(1, int(latent_frames)) * math.ceil(latent_h / 2) * math.ceil(latent_w / 2)


def h3_reference_pixels(width, height, scale):
    """Scale a reference and snap it onto H3's 32px canvas grid."""
    tw = max(
        H3_CANVAS_MULTIPLE,
        int(round(int(width) * scale / H3_CANVAS_MULTIPLE)) * H3_CANVAS_MULTIPLE,
    )
    th = max(
        H3_CANVAS_MULTIPLE,
        int(round(int(height) * scale / H3_CANVAS_MULTIPLE)) * H3_CANVAS_MULTIPLE,
    )
    return th, tw


def h3_scaled_reference_size(height, width, scale):
    """One reference's grid-aligned size at ``scale``, held at the floor."""
    th, tw = h3_reference_pixels(width, height, max(0.0, min(1.0, float(scale))))
    if min(th, tw) < H3_REFERENCE_MIN_SHORT_EDGE:
        floor_scale = H3_REFERENCE_MIN_SHORT_EDGE / float(
            max(1, min(int(width), int(height)))
        )
        th, tw = h3_reference_pixels(width, height, min(1.0, floor_scale))
    return th, tw


def h3_vision_tokens(height, width, frames=1, video=False):
    """Qwen vision tokens one reference item adds to H3's text sequence.

    Pictures spend one patch per 28x28 block plus the item's delimiter tokens.
    A reference video spends one block per temporal pair of sampled frames.
    The patch grid rounds up and the fixed overhead is generous, so this is a
    safe upper bound for the text encoder's vision tokens.
    """
    height = max(1, int(height))
    width = max(1, int(width))
    patches = math.ceil(height / float(H3_VISION_PATCH)) * math.ceil(
        width / float(H3_VISION_PATCH)
    )
    if video:
        patches *= max(1, int(math.ceil(max(1, int(frames)) / 2.0)))
    return patches + H3_VISION_OVERHEAD


def h3_reference_sizes(sizes, budget_rows):
    """Pick each reference's pixel size so the references fit a row budget.

    ``sizes`` lists ``(height, width, latent_frames)`` in encode order. Every
    reference shares one shrink factor, so the budget is spent in proportion to
    the rows each one already costs: a 15s location clip gives up far more rows
    than a still character sheet, and both settle on H3's 32px canvas grid.
    Returns ``None`` when the references already fit -- or when the budget is
    gone, since no reference size can rescue a window that is over on its own --
    otherwise ``[(height, width), ...]`` in the same order.
    """
    current = [h3_reference_rows(height, width, frames) for height, width, frames in sizes]
    if not sizes or budget_rows <= 0 or sum(current) <= budget_rows:
        return None
    scale = min(1.0, math.sqrt(budget_rows / float(max(1, sum(current)))))
    chosen = []
    previous = None
    for _attempt in range(32):
        chosen = [
            h3_scaled_reference_size(height, width, scale)
            for height, width, _frames in sizes
        ]
        rows = sum(
            h3_reference_rows(th, tw, frames)
            for (th, tw), (_height, _width, frames) in zip(chosen, sizes)
        )
        if rows <= budget_rows or chosen == previous:
            return chosen
        previous = chosen
        scale *= 0.85
    return chosen


def h3_reference_budget(width, height, frame_count, text_tokens, vision_tokens=0,
                        window_frames=None):
    """Rows left for references inside H3's audio-safe packed sequence.

    The pack holds the prompt, every reference's vision tokens and VAE rows,
    and one sampling window's video and audio rows. The window is capped at
    ``H3_AUDIO_SAFE_WINDOW_FRAMES`` unless ``window_frames`` names the pass the
    sampler actually runs, such as a single-window shot with context windows
    off. The prompt reserves the same beat allowance the sampler adds to
    timestamped prompts. Returns ``(budget_rows, window_rows, prompt_rows)``;
    ``budget_rows`` is negative when the window and prompt alone overrun the
    safe length.
    """
    if window_frames is None:
        window_tokens = min(
            h3_video_latents_for_frames(frame_count),
            requested_frames_to_latents(H3_AUDIO_SAFE_WINDOW_FRAMES),
        )
    else:
        window_tokens = min(
            h3_video_latents_for_frames(frame_count),
            h3_video_latents_for_frames(int(window_frames)),
        )
    rows_per_frame = (
        math.ceil((max(1, int(height)) // 16) / 2)
        * math.ceil((max(1, int(width)) // 16) / 2)
    )
    window_rows = window_tokens * rows_per_frame + 2 * frames_to_audio_latents(
        video_frames_for_latents(window_tokens)
    )
    tokens = max(0, int(text_tokens)) + max(0, int(vision_tokens))
    prompt_rows = tokens + max(256, tokens // 4)
    return H3_AUDIO_SAFE_TOKENS - window_rows - prompt_rows, window_rows, prompt_rows


def plan_windows(total_latent_frames: int, window_latent_frames: int,
                 overlap_latent_frames: int) -> list[tuple[int, int]]:
    """Plan overlapping [start, end) windows on the H3 temporal token grid."""
    if total_latent_frames < 2 or (total_latent_frames - 2) % 5:
        raise ValueError("expected an H3 video latent length of 2 + 5k temporal tokens")
    if window_latent_frames < 7 or (window_latent_frames - 2) % 5:
        raise ValueError("window length must be 2 + 5k temporal tokens")
    if overlap_latent_frames < 7 or (overlap_latent_frames - 2) % 5:
        raise ValueError("overlap must be 2 + 5k temporal tokens")
    step = window_latent_frames - overlap_latent_frames
    if step < 5 or step % 5:
        raise ValueError("overlap must be smaller than the window by at least 5 tokens")

    windows = []
    start = 0
    while True:
        end = min(start + window_latent_frames, total_latent_frames)
        windows.append((start, end))
        if end == total_latent_frames:
            return windows
        start += step


def plan_cut_windows(total_latent_frames, window_latent_frames,
                     overlap_latent_frames, cut_latent_frames):
    """Plan overlapping windows that open exactly on every requested cut.

    A scene-level pass is one H3 run with several shots inside it. A cut is
    only structural if the next window starts on it: that window is sampled
    from its own noise with no context across the boundary, and its frames
    replace everything from the cut onward, so H3 cannot continue the old
    take through it.

    Every chunk has to be 2 + 5k tokens. A segment between two cuts is a
    multiple of 5 tokens long (both cuts are 2 + 5k), and no 2 + 5k chunk can
    end exactly on it, so clamping a segment's last window to the cut would
    always put that chunk off H3's grid. Each segment is therefore tiled with
    full windows at the usual step: the window before a cut keeps its on-grid
    length and runs past the cut, and the cut window's first tokens replace
    those frames. The clip's last window may run past the clip for the same
    reason; the sampler keeps only the tokens inside it. Cuts must lie
    strictly inside the clip and in ascending order; a cut at the same token
    as the previous one is merged away because it cannot own a window start.
    """
    # Reuse the uniform planner's grid validation: these windows obey the
    # same 2 + 5k temporal token pattern.
    plan_windows(total_latent_frames, window_latent_frames, overlap_latent_frames)
    step = window_latent_frames - overlap_latent_frames
    boundaries = [0]
    for cut in sorted({int(value) for value in (cut_latent_frames or ())}):
        if boundaries[-1] < cut < total_latent_frames:
            boundaries.append(cut)
    boundaries.append(total_latent_frames)
    windows = []
    # Every window keeps the full on-grid window length. The last one of a
    # segment runs past the segment's end, and the next segment's first window
    # (which opens on the cut) replaces those frames from the cut onward.
    for segment_start, segment_end in zip(boundaries, boundaries[1:]):
        start = segment_start
        while True:
            windows.append((start, start + window_latent_frames))
            if start + window_latent_frames >= segment_end:
                break
            start += step
    return windows



