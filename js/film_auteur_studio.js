// triXope — Film Auteur Studio: a launch card on the canvas opens the studio.
//
// The node body is one large Launch Studio button. The studio opens in a
// full-window overlay: project header, monitor + transport, a canvas timeline
// of shots, tabs over the Film Auteur H3 and H3 Upscaler settings that drive
// rendering, and References/Storyboards tabs for the generated assets (one card
// per asset, with a placeholder until it is generated and its name below; click
// a card to view it fullscreen). The header's Project Manager creates, opens and deletes the
// projects; a project only opens once one is loaded.
//
// Every native widget is hidden and drawn as a DOM control in its tab, so the
// values still serialize with the workflow. The workflow stores only the
// project folder path: the film itself lives in the project file there, which
// keeps ComfyUI's browser draft small. Opening the workflow loads it back.
// The timeline is planned from the prompt (| sections, [Shot N] headers) both
// here and in film_auteur_studio_plan.py; the backend is authoritative on queue.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
  upstreamListWidgetValue,
  writerProfileNames as readWriterProfileNames,
} from "./h3_upstream.js";
import { screenplayPreviewHtml } from "./screenplay_preview.js";
import { castNameConflict, resolveCastName } from "./film_auteur_asset_names.js";

const NODE_TYPE = "triXope FilmAuteurStudio";
// Says which build the browser actually loaded: a stale cache or a second copy
// of the pack in custom_nodes shows up here as an older marker (or none), which
// is a different problem from the editor itself misbehaving.
const BUILD = "2026-12-11.morph-timeout";
// Only the browser needs this line: node tooling imports the module to read
// its exported helpers and expects a clean stdout, so it stays silent there.
if (typeof process === "undefined") {
  console.info("[FilmAuteurStudio] editor " + BUILD + " loaded");
}
try {
  globalThis.__filmAuteurStudioBuild = BUILD;
} catch (error) {
  // A bare module scope without a global is fine; nothing depends on the marker.
}
const DOM_NAME = "film_auteur_studio_editor";
// On the canvas the node is only a launch card: one large button in a small
// horizontal rectangle. The studio itself opens in the full-window overlay.
// The size comes from the node's own layout, so the five sockets and the
// button always fit; the card cannot resize.
const STUDIO_LAUNCH_SIZE = [320, 180];

function studioGridSize() {
  const configured = Number(
    app?.ui?.settings?.getSettingValue?.("Comfy.SnapToGrid.GridSize"),
  );
  if (Number.isFinite(configured) && configured > 0) return configured;
  const lite = Number(globalThis.LiteGraph?.CANVAS_GRID_SIZE);
  return Number.isFinite(lite) && lite > 0 ? lite : 10;
}

let studioMeasureCanvas = null;

// Text the canvas draws outside the measured socket rows: the node title above
// the body and the launch button inside it.
function studioTextWidth(text, font) {
  try {
    studioMeasureCanvas ||= document.createElement("canvas");
    const context = studioMeasureCanvas.getContext?.("2d");
    if (!context) return 0;
    context.font = font;
    return context.measureText(String(text || "")).width;
  } catch (error) {
    return 0;
  }
}

// The node's layout reports the width and height its sockets and DOM widget
// need. The title and the button text are measured on top, then the result is
// rounded up to the grid so the card is always big enough and on the grid.
function studioLaunchSize(node) {
  const grid = studioGridSize();
  let computed = null;
  try {
    computed = typeof node?.computeSize === "function" ? node.computeSize() : null;
  } catch (error) {
    computed = null;
  }
  const layoutWidth = Number(computed?.[0]);
  const layoutHeight = Number(computed?.[1]);
  const baseWidth = Number.isFinite(layoutWidth) && layoutWidth > 0
    ? layoutWidth : STUDIO_LAUNCH_SIZE[0];
  const baseHeight = Number.isFinite(layoutHeight) && layoutHeight > 0
    ? layoutHeight : STUDIO_LAUNCH_SIZE[1];
  const state = node?._h3t;
  const title = String(node?.title || node?.constructor?.title || "");
  const button = String(state?.launchButton?.textContent || "Launch Studio");
  const neededWidth = Math.max(
    baseWidth,
    studioTextWidth(title, "14px sans-serif") + 44,
    studioTextWidth(button, "700 16px sans-serif") + 48,
  );
  const snapUp = (value) => Math.max(grid, Math.ceil(value / grid) * grid);
  return [snapUp(neededWidth), snapUp(baseHeight)];
}
const HIDDEN_WIDGETS = new Set([
  "project_json", "ui_action", "write_craft_fields", "write_setting_choices",
  // The script comes in through the script_override socket; this widget stays
  // only as the stored fallback the Screenwriter reads. The source files behind
  // the folder buttons are copied into the project folder and saved with it.
  "script_override_text", "script_text_file", "script_audio_file",
  // Written by the screenwriter, never typed: the prompt, the beats and the
  // film length come back from the writing pass.
  "prompt_text", "story_beats_text", "length_seconds",
  // Retired: Write/Process Screenplay always writes and then locks the result.
  "write_lock_generation",
  // Retired slot: the writing pass keeps its cache in the project's write
  // record, and with no tab it would otherwise be drawn on Advanced.
  "write_stored_generation",
  // Retired: Film Auteur Studio applies no colour-continuity guard. The slot
  // stays in the node so existing workflows keep their saved widget order, and
  // it is hidden so the Color FX tab never offers a control that does nothing.
  "color_guard",
  // The old Audio Drive boolean is behind the dropdown now; the file is the
  // project's copy of the audio chosen with Load from file.
  "audio_drive", "audio_drive_file",
  // Filled in from the rendered monitor before an export is queued so the
  // export can scale pixel-sized effects to match the preview the user sees.
  "monitor_preview_height",
]);
// Hidden values that still belong in h3_project.json: the source files chosen
// with a folder button. Other hidden widgets are workflow-only or global.
const PROJECT_CARRIED_HIDDEN = new Set([
  "script_text_file", "script_audio_file", "audio_drive_file",
]);
// Inside the Upscale tab these are the H3 Upscaler's own seed controls, so
// they read like the original node instead of "Upscale Seed".
const LABELS = {
  script_override_mode: "Script Mode",
  script_override_text: "Script text",
  audio_drive_mode: "Audio Drive",
  write_raw_script: "Raw script",
  prompt_text: "prompt",
  story_beats_text: "story_beats",
  upscale_seed: "seed",
  upscale_control_after_generate: "control_after_generate",
  // The switch parses blocking with a text model; its name is an acronym.
  blocking_llm: "Blocking LLM",
  audio_drive: "audio_drive",
  write_story_genre: "Genre",
  write_story_structure: "Structure",
  write_story_flow: "Flow",
  write_story_period: "Time Period",
  write_story_premise: "Premise",
  write_story_duration: "Target Duration (minutes)",
  controlnet_file: "ControlNet (model_patches) (H3 only)",
  model_type: "Model Type",
  video_model: "Video Model (H3 or LTX)",
  image_model_file: "Image Model (H3 only)",
  h3_helper_clip: "H3 Helper Clip",
  h3_helper_vae_file: "H3 Helper Video VAE",
  h3_helper_audio_vae_file: "H3 Helper Audio VAE",
  h3_clip: "H3 or LTX Clip",
  video_vae_file: "Video VAE (H3 or LTX)",
  image_vae_file: "Image VAE (H3 only)",
  audio_vae_file: "Audio VAE (H3 or LTX)",
  turbo_lora: "Turbo or Distilled Lora",
  latent_upscale_model: "Latent Upscale Model (H3 or LTX)",
  ntfy_topic: "ntfy topic",
  face_detailer_smart: "Smart mode (character shots only)",
  monitor_cpu: "Monitor CPU",
  monitor_disk: "Monitor Disk",
  monitor_ram: "Monitor RAM",
  monitor_vram: "Monitor VRAM",
  debug_bundle: "Debug",
  image_aspect_ratio: "Image Aspect Ratio",
  image_megapixels: "Image Megapixels",
  image_steps: "Image Steps",
  image_scheduler: "Image Scheduler",
  image_denoise: "Image Denoise",
  image_sampler_name: "Image Sampler",
  image_s_noise: "Image S Noise",
  image_s_noise_end: "Image S Noise End",
  image_noise_clip_std: "Image Noise Clip Std",
  image_edit_sampler: "Image Edit Sampler",
  image_upscaling_mode: "Image Upscaling Mode",
  image_final_width: "Image Final Width",
  image_final_height: "Image Final Height",
  image_padding_color: "Image Padding Color",
  image_interpolation: "Image Interpolation",
  h3_image_reference_weight: "Image Reference Weight",
};
// The real controls and their help copy read these names from here, so a
// renamed action cannot leave the instructions describing a button that is gone.
const CONTROL_LABELS = Object.freeze({
  generateReferences: "Generate References",
  generateStoryboards: "Generate Storyboards",
  buildPrompts: "Build prompts",
});
const PAD = 14;
const RULER_H = 24;
// The adjustment layer is a lane of its own above every video track: it holds
// no picture, only a grade, and that grade applies to everything below it.
const ADJUST_LANE_H = 46;
const ADJUST_LANE_TOP = RULER_H + 14;
// LANE_TOP is one adjustment lane plus the 14 px gap TRACK_GAP adds below it.
const LANE_TOP = ADJUST_LANE_TOP + ADJUST_LANE_H + 14;
const LANE_H = 84;
const AUDIO_LANE_TOP = LANE_TOP + LANE_H + 14;
const AUDIO_LANE_H = 44;
const CANVAS_H = AUDIO_LANE_TOP + AUDIO_LANE_H + 10;
const MIN_ZOOM = 2;
const MAX_ZOOM = 400;
const DEFAULT_ZOOM = 48;
// A clip never gets shorter than this, so its trims can never claim all of it.
const MIN_SHOT_DURATION = 0.5;
const MONITOR_HEIGHT = 200;
// Video and audio lanes are real tracks: every shot can sit on any video track,
// its audio can be mixed on any audio track, and export composites the picture
// from the lowest track up. One of each is the minimum and the starting point.
const MAX_TRACKS = 8;
const TRACK_GAP = 14;
const trackCount = (value) => clamp(Math.trunc(Number(value) || 1), 1, MAX_TRACKS);
const videoTrackCount = (project) => trackCount(project?.video_tracks);
const audioTrackCount = (project) => trackCount(project?.audio_tracks);
const shotVideoTrack = (shot, project) => clamp(
  Math.trunc(Number(shot?.video_track) || 0), 0, videoTrackCount(project) - 1,
);
const shotAudioTrack = (shot, project) => clamp(
  Math.trunc(Number(shot?.audio_track) || 0), 0, audioTrackCount(project) - 1,
);
// Video tracks stack upward like an NLE's layers: V1 is the bottom lane and a
// track added after it is painted above the ones it was added to. Audio tracks
// run the other way, so a new audio track sits below the existing ones.
const videoLaneTop = (project, index) => LANE_TOP
  + (videoTrackCount(project) - 1 - clamp(
    Math.trunc(Number(index) || 0), 0, videoTrackCount(project) - 1,
  )) * (LANE_H + TRACK_GAP);
const audioLaneTop = (project, index = 0) => LANE_TOP
  + videoTrackCount(project) * (LANE_H + TRACK_GAP)
  + Math.max(0, index) * (AUDIO_LANE_H + 8);
const timelineCanvasHeight = (project) => audioLaneTop(project, audioTrackCount(project) - 1) + AUDIO_LANE_H + 10;
// The left rail beside each lane holds only the eye or speaker button, so the
// lane itself starts at PAD and the clip time axis is unchanged.
const trackIndexList = (value) => {
  if (!Array.isArray(value)) return [];
  const picked = new Set();
  for (const item of value) {
    const index = Math.trunc(Number(item));
    if (Number.isInteger(index) && index >= 0 && index < MAX_TRACKS) picked.add(index);
  }
  return [...picked].sort((left, right) => left - right);
};
const videoTrackHidden = (project, index) => trackIndexList(project?.hidden_video_tracks).includes(index);
const audioTrackMuted = (project, index) => trackIndexList(project?.muted_audio_tracks).includes(index);
const adjustmentLayerHidden = (project) => Boolean(project?.adjustment_layer_hidden);
const shotAudioLinked = (shot) => !Boolean(shot?.audio_unlinked);
const shotVideoDeleted = (shot) => Boolean(shot?.video_deleted);
const shotAudioDeleted = (shot) => Boolean(shot?.audio_deleted);
const shotAudioSpan = (shot) => {
  if (shotAudioLinked(shot)) {
    const start = Math.max(0, Number(shot?.start) || 0);
    const rawDuration = Number(shot?.duration);
    const rawEnd = Number(shot?.end);
    let duration = Number.isFinite(rawDuration) ? Math.max(0, rawDuration) : 0;
    let end = Number.isFinite(rawEnd) ? Math.max(start, rawEnd) : start + duration;
    if (!(duration > 0)) duration = Math.max(0, end - start);
    if (!(end > 0) || end < start) end = start + duration;
    return { start: round3(start), duration: round3(duration), end: round3(end) };
  }
  const start = Math.max(0, Number(shot?.audio_start ?? shot?.start) || 0);
  let duration = Number(shot?.audio_duration);
  let end = Number(shot?.audio_end);
  if (!Number.isFinite(duration) || !(duration > 0)) {
    duration = Number.isFinite(end) && end > start
      ? end - start
      : Math.max(0, Number(shot?.duration) || 0);
  }
  if (!Number.isFinite(end) || end < start) end = start + duration;
  if (end < start + duration) end = start + duration;
  if (!Number.isFinite(duration) || !(duration > 0)) duration = Math.max(0, end - start);
  return { start: round3(start), duration: round3(duration), end: round3(end) };
};
// A scene renders one clip on its first row; the rows it covers keep their
// planned lengths but are unrendered, so they never draw or drag on the
// timeline. Re-plan drops covered_by and brings them back as placeholders.
const shotsOnVideoTrack = (shots, index) => (shots || [])
  .filter((shot) => !shot?.covered_by && !shotVideoDeleted(shot))
  .filter((shot) => Math.max(0, Math.trunc(Number(shot?.video_track) || 0)) === index);

// A scene's covered rows are unrendered placeholders: the scene's one clip
// lives on its lead. A merge can carry an older per-shot clip on one of those
// rows, so clear it here; the export must never pick it up as a second clip.
const SCENE_MEMBER_MEDIA_FIELDS = [
  "segment", "segment_url", "thumb", "thumb_image", "frame", "hash",
  "audio_file", "audio_url", "audio_samples", "audio_sample_rate",
  "base_duration", "source_duration", "upscaled", "dlss5", "face_detailed", "latent_file",
  "conditioning_prompt",
];
function clearCoveredSceneMembers(shots) {
  for (const shot of shots || []) {
    if (!shot?.covered_by) continue;
    shot.status = "placeholder";
    shot.error = null;
    for (const field of SCENE_MEMBER_MEDIA_FIELDS) delete shot[field];
  }
}

// Color FX: exposure is in stops, the rest are -1..1 around neutral, and every
// control at zero leaves the picture untouched. The export applies the same
// grade in Python; the monitor previews it live with CSS filters.
const COLOR_FX_KEYS = ["exposure", "contrast", "saturation", "temperature", "tint"];
// Average squared RGB distance at which Leave Color fully removes colour.
// Keep this equal to the export's _LEAVE_COLOR_FALLOFF.
const LEAVE_COLOR_FALLOFF = 0.36;
const DEFAULT_LEAVE_COLOR_HEX = "#ff0000";
const COLOR_FX_LIMITS = {
  exposure: [-2, 2],
  contrast: [-1, 1],
  saturation: [-1, 1],
  temperature: [-1, 1],
  tint: [-1, 1],
};

function clampFx(value, low, high) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 0;
  return round3(clamp(number, low, high));
}

function leaveColorHex(value) {
  const text = String(value || "").trim();
  if (/^#[0-9a-fA-F]{6}$/.test(text)) return text.toLowerCase();
  if (/^[0-9a-fA-F]{6}$/.test(text)) return `#${text.toLowerCase()}`;
  return DEFAULT_LEAVE_COLOR_HEX;
}

function leaveColorFlag(value) {
  if (typeof value === "boolean") return value;
  if (typeof value === "number") return value !== 0;
  return ["1", "true", "yes", "on"].includes(String(value || "").trim().toLowerCase());
}

// One grade object (never a shot; a shot's grade is shot.color_fx) with every
// control inside its range and neutral by default.
function shotColorFx(value) {
  const source = value && typeof value === "object" ? value : {};
  const values = {};
  for (const key of COLOR_FX_KEYS) {
    values[key] = clampFx(source[key], COLOR_FX_LIMITS[key][0], COLOR_FX_LIMITS[key][1]);
  }
  values.leave_color = leaveColorFlag(source.leave_color);
  values.leave_color_hex = leaveColorHex(source.leave_color_hex);
  return values;
}

function hasColorFx(fx) {
  const values = shotColorFx(fx);
  return COLOR_FX_KEYS.some((key) => Math.abs(values[key]) > 1e-6);
}

// Effects sit on top of the grade and are deliberately separate from it: film
// grain, film scratches, CRT scan lines, gate weave, colour fringing, a
// blurred border and a vignette. Every control is off at zero; scan_lines is
// a count of scratches, and crt_scan_lines is an amount. The export bakes the
// same seven into each clip's frames.
const SHOT_EFFECT_KEYS = [
  "grain", "scan_lines", "crt_scan_lines", "gate_weave", "aberration", "edge_blur", "vignette",
];
const SHOT_EFFECT_LIMITS = {
  grain: [0, 1],
  scan_lines: [0, 24],
  crt_scan_lines: [0, 1],
  gate_weave: [0, 1],
  aberration: [0, 1],
  edge_blur: [0, 1],
  vignette: [0, 1],
};

function shotEffects(value) {
  const source = value && typeof value === "object" ? value : {};
  const values = {};
  for (const key of SHOT_EFFECT_KEYS) {
    values[key] = clampFx(source[key], SHOT_EFFECT_LIMITS[key][0], SHOT_EFFECT_LIMITS[key][1]);
  }
  values.scan_lines = Math.round(values.scan_lines);
  return values;
}

function hasShotEffects(effects) {
  const values = shotEffects(effects);
  return SHOT_EFFECT_KEYS.some((key) => Math.abs(values[key]) > 1e-6);
}

const shotOpacity = (shot) => {
  const value = Number(shot?.opacity);
  return Number.isFinite(value) ? round3(clamp(value, 0, 1)) : 1;
};

const shotVolume = (shot) => {
  const value = Number(shot?.volume);
  return Number.isFinite(value) ? round3(clamp(value, 0, 2)) : 1;
};

// The user's rewritten description wins over the planned action, exactly as the
// server reads it when it builds a storyboard or a shot prompt.
const shotDescription = (shot) => String(shot?.description || "").trim()
  || String(shot?.action || "").trim();

function normalizeAdjustment(entry) {
  const source = entry && typeof entry === "object" ? entry : {};
  const start = Math.max(0, Number(source.start) || 0);
  const end = Math.max(start + 0.1, Number(source.end) || start + 1);
  const strength = Number(source.strength ?? 1);
  return {
    id: String(source.id || "").trim(),
    start: round3(start),
    end: round3(end),
    strength: round3(Number.isFinite(strength) ? clamp(strength, 0, 1) : 1),
    color_fx: shotColorFx(source.color_fx),
    effects: shotEffects(source.effects),
  };
}

function projectAdjustments(project) {
  const source = Array.isArray(project?.adjustments) ? project.adjustments : [];
  return source.filter((entry) => entry && String(entry.id || "").trim())
    .map(normalizeAdjustment);
}

// normalizeAdjustment returns a copy, which is right for reading a span's
// values but wrong for the panel that edits it: changes to a copy never reach
// the project, so its sliders would preview and save nothing. The panel edits
// the stored entry itself, normalized in place.
function editableAdjustment(project, id) {
  const entries = Array.isArray(project?.adjustments) ? project.adjustments : [];
  const key = String(id || "");
  const entry = entries.find((item) => (
    item && typeof item === "object" && String(item.id || "").trim() === key
  ));
  if (!entry) return null;
  Object.assign(entry, normalizeAdjustment(entry));
  return entry;
}

// Effect transitions belong to the cut between two clips. They are deliberately
// separate from transition_mode, which is H3's setting for joining the windows
// inside one sampled shot.
function normalizeTransitionMode(value) {
  const text = String(value || "").trim().toLowerCase()
    .replace(/[-_]+/g, " ").replace(/\s+/g, " ");
  if (text === "crossfade" || text === "cross dissolve" || text === "cross fade") {
    return "cross dissolve";
  }
  if (text === "dip to color" || text === "dip to colour"
      || text === "dip color" || text === "dip colour") {
    return "dip to color";
  }
  if (text === "morph cut" || text === "morphcut" || text === "morph") {
    return "morph cut";
  }
  return "";
}

function projectTransitions(project) {
  const source = Array.isArray(project?.transitions) ? project.transitions : [];
  const seen = new Set();
  const kept = [];
  for (const entry of source) {
    if (!entry || typeof entry !== "object") continue;
    const from = String(entry.from || "").trim();
    const to = String(entry.to || "").trim();
    const mode = normalizeTransitionMode(entry.mode || entry.type);
    if (!from || !to || from === to || !mode) continue;
    const pair = `${from}\u0000${to}`;
    if (seen.has(pair)) continue;
    seen.add(pair);
    kept.push({ from, to, mode });
  }
  return kept;
}

function transitionForCut(project, from, to) {
  return projectTransitions(project).find((entry) => (
    entry.from === String(from || "") && entry.to === String(to || "")
  )) || null;
}

function touchingCuts(shots) {
  const list = Array.isArray(shots) ? shots : [];
  const cuts = [];
  for (let index = 0; index < list.length - 1; index += 1) {
    const left = list[index];
    const right = list[index + 1];
    const end = Number(left?.end) || 0;
    const start = Number(right?.start) || 0;
    if (Math.abs(start - end) > 0.0005) continue;
    cuts.push({ left, right, time: round3(end), index });
  }
  return cuts;
}

function adjustmentAt(project, seconds) {
  if (adjustmentLayerHidden(project)) return null;
  let found = null;
  for (const entry of projectAdjustments(project)) {
    if (seconds + 0.0005 < entry.start || seconds >= entry.end - 0.0005) continue;
    if (entry.strength <= 0.001
        || (!hasColorFx(entry.color_fx) && !hasShotEffects(entry.effects))) continue;
    found = entry;
  }
  return found;
}

// Leave Color only changes a picture while Saturation is lowered. The mask
// keeps pixels close to the chosen swatch and fades out over the same RGB
// distance the export uses.
function leaveColorPreview(fx, scale = 1) {
  const values = shotColorFx(fx);
  const saturation = values.saturation * scale;
  if (!values.leave_color || saturation >= -0.001) return null;
  const hex = values.leave_color_hex;
  return {
    target: [
      parseInt(hex.slice(1, 3), 16) / 255,
      parseInt(hex.slice(3, 5), 16) / 255,
      parseInt(hex.slice(5, 7), 16) / 255,
    ],
    factor: 1 + saturation,
  };
}

function leaveColorMatrix(target) {
  const number = (value) => value.toFixed(6);
  return [
    `0.5 0 0 0 ${number(0.5 - 0.5 * target[0])}`,
    `0 0.5 0 0 ${number(0.5 - 0.5 * target[1])}`,
    `0 0 0.5 0 ${number(0.5 - 0.5 * target[2])}`,
    "0 0 0 1 0",
  ].join("  ");
}

function updateLeaveColorFilter(refs, data) {
  if (!refs || !data) return;
  refs.matrix?.setAttribute("values", leaveColorMatrix(data.target));
  refs.saturate?.setAttribute("values", data.factor.toFixed(4));
}

function fxFilter(fx, scale = 1, leaveFilterId = "") {
  const values = shotColorFx(fx);
  const parts = [];
  const exposure = Math.pow(2, values.exposure * scale);
  if (Math.abs(exposure - 1) > 0.001) parts.push(`brightness(${exposure.toFixed(3)})`);
  if (Math.abs(values.contrast * scale) > 0.001) {
    parts.push(`contrast(${(1 + values.contrast * scale).toFixed(3)})`);
  }
  if (leaveFilterId && leaveColorPreview(values, scale)) {
    parts.push(`url(#${leaveFilterId})`);
  } else if (Math.abs(values.saturation * scale) > 0.001) {
    parts.push(`saturate(${(1 + values.saturation * scale).toFixed(3)})`);
  }
  return parts.join(" ");
}

// Temperature and tint are a colour wash rather than a CSS filter: a warm or
// cool cast and a green or magenta cast are mixed into one overlay that sits
// inside the monitor, above the video layers, exactly where the adjustment
// layer applies in the export.
function tintWash(clipFx, adjustment, includeClip = true) {
  let red = 0;
  let green = 0;
  let blue = 0;
  let weight = 0;
  const add = (values, scale) => {
    const temperature = values.temperature * scale;
    if (Math.abs(temperature) > 0.001) {
      const target = temperature > 0 ? [255, 168, 72] : [72, 156, 255];
      const amount = Math.abs(temperature);
      red += target[0] * amount;
      green += target[1] * amount;
      blue += target[2] * amount;
      weight += amount;
    }
    const tint = values.tint * scale;
    if (Math.abs(tint) > 0.001) {
      const target = tint > 0 ? [255, 72, 190] : [72, 255, 140];
      const amount = Math.abs(tint);
      red += target[0] * amount;
      green += target[1] * amount;
      blue += target[2] * amount;
      weight += amount;
    }
  };
  // The server frames already carry the clip's own tint. A morph overlay
  // adds only the adjustment layer's wash, so the clip tint is not applied
  // twice and the other clip does not hand its tint to this one.
  if (includeClip) add(shotColorFx(clipFx), 1);
  if (adjustment) add(adjustment.color_fx, adjustment.strength);
  if (weight <= 0.001) return { color: "transparent", opacity: 0 };
  return {
    color: `rgb(${Math.round(red / weight)}, ${Math.round(green / weight)}, ${Math.round(blue / weight)})`,
    opacity: Math.min(0.55, weight * 0.35),
  };
}

function applyMonitorFx(node, shot) {
  const state = node._h3t;
  if (!state) return;
  const grade = shotColorFx(shot?.color_fx);
  const clipLeave = leaveColorPreview(grade);
  if (clipLeave) {
    updateLeaveColorFilter({
      matrix: state.screenLeaveMatrix,
      saturate: state.screenLeaveSaturate,
    }, clipLeave);
  }
  const gradeFilter = fxFilter(grade, 1, clipLeave ? "h3t-screen-leave" : "");
  // Colour fringing is the one effect CSS cannot draw as an overlay: the video
  // splits its own channels through the inline SVG filter beside the node.
  const split = shotEffects(shot?.effects).aberration > 0.001;
  for (const video of state.screenVideos || []) {
    video.style.filter = split ? `${gradeFilter} url(#h3t-screen-ca)`.trim() : gradeFilter;
    video.style.opacity = shot ? String(shotOpacity(shot)) : "1";
  }
  const adjustment = adjustmentAt(state.project, Number(state.project?.playhead) || 0);
  const adjustmentFx = shotEffects(adjustment?.effects);
  const adjustmentScale = adjustment ? adjustment.strength : 0;
  if (state.screenStack) {
    const adjustLeave = adjustment
      ? leaveColorPreview(adjustment.color_fx, adjustment.strength) : null;
    if (adjustLeave) {
      updateLeaveColorFilter({
        matrix: state.screenLeaveAdjustMatrix,
        saturate: state.screenLeaveAdjustSaturate,
      }, adjustLeave);
    }
    const adjustmentGrade = adjustment
      ? fxFilter(
        adjustment.color_fx, adjustment.strength,
        adjustLeave ? "h3t-screen-leave-adjust" : "",
      )
      : "";
    // The adjustment layer's fringing covers the composite of every video
    // track, so it rides on the stack instead of on one clip's video element.
    const fringing = adjustmentFx.aberration * adjustmentScale > 0.001
      ? " url(#h3t-screen-ca-adjust)" : "";
    state.screenStack.style.filter = `${adjustmentGrade}${fringing}`.trim();
  }
  if (state.screenTint) {
    const wash = tintWash(
      grade, adjustment, state.screenMorph?.dataset.open !== "1",
    );
    state.screenTint.style.background = wash.color;
    state.screenTint.style.opacity = String(wash.opacity);
  }
  applyMonitorShotEffects(state, shot);
  applyMonitorAdjustmentEffects(state, adjustment, adjustmentScale);
}

// A ready morph shows the node's own frames, which already carry each clip's
// grade, effects and opacity. Drawing the monitor's effect layers over them
// would apply the effects a second time, so they step aside exactly as the
// clip's tint does.
function monitorMorphBakesEffects(state) {
  return state?.morph?.status === "ready"
    && state.screenMorph?.dataset.open === "1";
}

// A film scratch is a short vertical run at a time: it appears at a random
// point inside the frame, travels randomly left or right at its own speed and
// fades out before it reaches an edge. Each new run lands somewhere else.
function scratchRandom(seed) {
  let value = (Number(seed) >>> 0) || 1;
  return () => {
    value = (value + 0x6D2B79F5) >>> 0;
    let mixed = Math.imul(value ^ (value >>> 15), 1 | value);
    mixed = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed;
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296;
  };
}

function scratchRun(index, cycle) {
  const random = scratchRandom(
    (Math.imul((index + 1) >>> 0, 0x9E3779B1)
      ^ Math.imul((cycle + 1) >>> 0, 0x85EBCA6B)
      ^ 0x5F356495) >>> 0,
  );
  const direction = random() < 0.5 ? -1 : 1;
  const travel = 0.15 + random() * 0.45;
  const start = direction > 0
    ? 0.04 + random() * (0.92 - travel)
    : 0.04 + travel + random() * (0.92 - travel);
  const duration = 1.1 + random() * 2.2;
  const phase = random();
  return {
    from: start * 100,
    to: (start + direction * travel) * 100,
    direction,
    duration,
    // A negative delay drops each lane somewhere along its first run, so the
    // first paint already has scratches spread across the frame.
    delay: -duration * phase * 0.9,
  };
}

function scratchLanes(count) {
  const lines = Math.max(0, Math.round(Number(count) || 0));
  return Array.from({ length: lines }, (_, index) => scratchRun(index, 0));
}

function applyScratchRun(line, run) {
  const from = `${run.from.toFixed(2)}%`;
  const to = `${run.to.toFixed(2)}%`;
  if (line.style && typeof line.style.setProperty === "function") {
    line.style.setProperty("--h3t-scratch-from", from);
    line.style.setProperty("--h3t-scratch-to", to);
  } else {
    line.style["--h3t-scratch-from"] = from;
    line.style["--h3t-scratch-to"] = to;
  }
  line.style.animationDuration = `${run.duration.toFixed(2)}s`;
}

// The monitor previews the effects with layers of their own: an edge layer that
// blurs its backdrop through a rounded mask, a vignette gradient, a monochrome
// grain tile, individual film scratches and horizontal CRT scan lines. Gate
// weave shunts the whole picture with a CSS animation so the layers move with it.
function paintMonitorEffectLayers(layers, fx) {
  if (layers.edge) {
    const amount = fx.edge_blur;
    layers.edge.dataset.on = amount > 0.001 ? "1" : "0";
    if (amount > 0.001) {
      const start = (Math.max(0, 1 - amount) * 100).toFixed(1);
      const mask = `radial-gradient(ellipse at center, transparent 0 ${start}%, #000 100%)`;
      const blur = `blur(${(2 + 10 * amount).toFixed(1)}px)`;
      layers.edge.style.backdropFilter = blur;
      layers.edge.style.webkitBackdropFilter = blur;
      layers.edge.style.webkitMaskImage = mask;
      layers.edge.style.maskImage = mask;
    }
  }
  if (layers.vignette) {
    const amount = fx.vignette;
    layers.vignette.dataset.on = amount > 0.001 ? "1" : "0";
    if (amount > 0.001) {
      const start = (Math.max(0, 1 - amount) * 100).toFixed(1);
      const dark = (0.3 + 0.68 * amount).toFixed(3);
      layers.vignette.style.background =
        `radial-gradient(ellipse at center, rgba(0,0,0,0) 0 ${start}%, rgba(0,0,0,${dark}) 100%)`;
    }
  }
  if (layers.grain) {
    layers.grain.dataset.on = fx.grain > 0.001 ? "1" : "0";
    layers.grain.style.opacity = fx.grain > 0.001
      ? String(0.18 + 0.55 * fx.grain) : "0";
  }
  if (layers.scratches) {
    const count = Math.round(fx.scan_lines);
    layers.scratches.dataset.on = count > 0 ? "1" : "0";
    if (count > 0 && layers.scratches.dataset.count !== String(count)) {
      layers.scratches.textContent = "";
      layers.scratches.dataset.count = String(count);
      for (let index = 0; index < count; index += 1) {
        const line = document.createElement("i");
        let cycle = 0;
        const run = scratchRun(index, cycle);
        line.style.animationName = "h3t-scratch-run";
        line.style.animationDelay = `${run.delay.toFixed(2)}s`;
        applyScratchRun(line, run);
        line.addEventListener("animationiteration", () => {
          cycle += 1;
          applyScratchRun(line, scratchRun(index, cycle));
        });
        layers.scratches.appendChild(line);
      }
    }
  }
  if (layers.scanlines) {
    const amount = fx.crt_scan_lines;
    layers.scanlines.dataset.on = amount > 0.001 ? "1" : "0";
    layers.scanlines.style.opacity = amount > 0.001 ? String(amount) : "0";
  }
}

function setMonitorWeave(element, amount) {
  if (!element) return;
  if (amount > 0.001) {
    element.dataset.weave = "1";
    element.style.setProperty("--h3t-weave", `${(1 + amount * 9).toFixed(2)}px`);
    element.style.setProperty(
      "--h3t-weave-duration", `${(0.85 - 0.55 * amount).toFixed(2)}s`,
    );
  } else {
    delete element.dataset.weave;
    element.style.removeProperty("--h3t-weave");
    element.style.removeProperty("--h3t-weave-duration");
  }
}

function setMonitorAberration(red, blue, amount) {
  if (!red || !blue) return;
  const spread = amount > 0.001 ? Math.max(1, Math.round(amount * 12)) : 0;
  red.setAttribute("dx", String(spread));
  blue.setAttribute("dx", String(-spread));
}

// The monitor draws its pixel-sized effects in CSS pixels on the rendered
// picture (aberration offsets, edge blur, CRT lines, weave travel, scratches).
// Measure that picture so the export can use the same pixels-per-picture ratio.
function monitorPreviewHeight(node) {
  const state = node?._h3t;
  if (!state) return 0;
  const measure = (element) => {
    if (!element || typeof element.getBoundingClientRect !== "function") return 0;
    const rect = element.getBoundingClientRect();
    return rect && rect.height > 0 ? rect.height : 0;
  };
  for (const video of state.screenVideos || []) {
    if (video?.dataset?.on !== "1") continue;
    const height = measure(video);
    if (height > 0) return height;
  }
  const morphImage = state.screenMorph?.querySelector?.('img[data-on="1"]');
  const morphHeight = measure(morphImage);
  if (morphHeight > 0) return morphHeight;
  return measure(state.screenStack) || measure(state.screen)
    || Number(state.screen?.clientHeight) || 0;
}

function syncMonitorPreviewHeight(node) {
  const item = widget(node, "monitor_preview_height");
  if (!item) return;
  const height = monitorPreviewHeight(node);
  if (Number.isFinite(height) && height > 0) {
    item.value = Math.round(height * 100) / 100;
  }
}

function applyMonitorShotEffects(state, shot) {
  if (!state) return;
  const fx = shotEffects(shot?.effects);
  const baked = monitorMorphBakesEffects(state);
  const signature = `${baked ? "morph" : "clip"}|${JSON.stringify(fx)}`;
  if (state.effectPreview === signature) return;
  state.effectPreview = signature;
  const layers = {
    edge: state.screenEdgeBlur,
    vignette: state.screenVignette,
    grain: state.screenGrain,
    scratches: state.screenScratches,
    scanlines: state.screenScanLines,
  };
  if (baked) {
    // A ready morph shows the node's frames, which already carry the clip's
    // effects, so the monitor's layers step aside.
    for (const layer of Object.values(layers)) {
      if (!layer) continue;
      layer.dataset.on = "0";
      if (layer === layers.grain || layer === layers.scanlines) {
        layer.style.opacity = "0";
      }
    }
    setMonitorWeave(state.screenStack, 0);
    return;
  }
  paintMonitorEffectLayers(layers, fx);
  setMonitorWeave(state.screenStack, fx.gate_weave);
  setMonitorAberration(state.screenCaFilterRed, state.screenCaFilterBlue, fx.aberration);
}

// The adjustment layer carries effects of its own, drawn on a second set of
// layers above the stack so they cover every clip below rather than one of
// them. Its strength dials them along with its grade, and a ready morph keeps
// them: the node's morph frames carry only the clips' own effects.
function applyMonitorAdjustmentEffects(state, adjustment, scale = 1) {
  if (!state) return;
  const values = shotEffects(adjustment?.effects);
  const amount = adjustment ? scale : 0;
  const fx = {
    grain: values.grain * amount,
    scan_lines: Math.round(values.scan_lines * amount),
    crt_scan_lines: values.crt_scan_lines * amount,
    gate_weave: values.gate_weave * amount,
    aberration: values.aberration * amount,
    edge_blur: values.edge_blur * amount,
    vignette: values.vignette * amount,
  };
  const signature = JSON.stringify(fx);
  if (state.adjustEffectPreview === signature) return;
  state.adjustEffectPreview = signature;
  paintMonitorEffectLayers({
    edge: state.screenAdjustEdgeBlur,
    vignette: state.screenAdjustVignette,
    grain: state.screenAdjustGrain,
    scratches: state.screenAdjustScratches,
    scanlines: state.screenAdjustScanLines,
  }, fx);
  setMonitorWeave(state.screenAdjustWeave, fx.gate_weave);
  setMonitorAberration(state.screenCaAdjustRed, state.screenCaAdjustBlue, fx.aberration);
}

function applyMonitorTint(node, shot, includeClip) {
  const state = node?._h3t;
  if (!state?.screenTint) return;
  const adjustment = adjustmentAt(state.project, Number(state.project?.playhead) || 0);
  const wash = tintWash(
    shotColorFx(shot?.color_fx), adjustment, includeClip,
  );
  state.screenTint.style.background = wash.color;
  state.screenTint.style.opacity = String(wash.opacity);
}

// The single-track export is the only path with a defined overlap timeline, so
// effect transitions are deliberately not applied to multi-track composites.
// An empty declared V2/A2 is not a composite: the clips still share one lane.
function needsTransitionWarning(project) {
  if (!projectTransitions(project).length) return false;
  const shots = Array.isArray(project?.shots) ? project.shots : [];
  const video = new Set(shots.map((shot) => shotVideoTrack(shot, project)));
  const audio = new Set(shots.map((shot) => shotAudioTrack(shot, project)));
  return video.size > 1 || audio.size > 1;
}

const TABS = [
  { id: "models", label: "Models" },
  { id: "render", label: "Render" },
  { id: "sampling", label: "Sampling" },
  { id: "controlnet", label: "ControlNet" },
  { id: "upscale", label: "Upscale" },
  { id: "face", label: "Face Detailer" },
  { id: "dlss", label: "DLSS5" },
  { id: "colorfx", label: "Color FX" },
  { id: "output", label: "Output" },
  { id: "advanced", label: "Advanced" },
];

// These were settings tabs; they are top-level views now, so their panes are
// built next to the settings panes but have no button in the settings tab bar.
const VIEW_PANES = ["references", "storyboards", "blocking", "shots"];
const SETTINGS_TABS = new Set(TABS.map((tab) => tab.id));

// The Screenwriter tab's settings. SCREENPLAY_SETTINGS is the Screenplay
// Settings card's rows, in draw order; WRITE_SETTINGS is every widget the tab
// owns, so the tab map and the card cannot drift apart.
const SCREENPLAY_SETTINGS = [
  "write_auto_capitalize", "script_override_mode",
  "write_output_format", "write_trigger_words",
  "write_style_preset", "write_custom_style", "shot_scope",
];
const WRITE_SETTINGS = [
  ...SCREENPLAY_SETTINGS,
  "write_raw_script",
  "write_story_genre", "write_story_structure", "write_story_flow",
  "write_story_period", "write_story_premise", "write_story_duration",
  "write_characters_json", "write_props_json", "write_locations_json",
];

const SAMPLING_IMAGE_SETTINGS = [
  "image_aspect_ratio", "image_megapixels", "image_steps", "image_sampler_name",
  "image_scheduler", "image_denoise", "image_s_noise", "image_s_noise_end",
  "image_noise_clip_std", "image_edit_sampler", "image_upscaling_mode",
  "image_final_width", "image_final_height", "image_padding_color",
  "image_interpolation", "h3_image_reference_weight",
];

const TAB_OF = {};
function assignTab(tab, names) {
  for (const name of names.split(/\s+/)) TAB_OF[name] = tab;
}
assignTab("models", "video_model image_model_file h3_helper_clip h3_helper_vae_file h3_helper_audio_vae_file h3_clip text_clip video_vae_file image_vae_file audio_vae_file controlnet_file model_type weight_dtype distribution_mode manual_unet_device manual_clip_device manual_vae_device model_attention_backend turbo_lora turbo_lora_strength video_loras_json upscale_lora upscale_lora_strength location_lora location_lora_strength image_loras_json");
assignTab("write", WRITE_SETTINGS.join(" "));
assignTab("references", "audio_drive audio_drive_mode");
assignTab("render", "aspect_ratio megapixels mode ref_image_size ref_alpha room_views fps");
assignTab("sampling", "seed control_after_generate steps sampler_name scheduler denoise cross_shot_context cross_shot_context_frames voice_continuity latent_continuation latent_continuation_frames context_windows window_frames overlap_frames transition_mode transition_prompt enforce_cuts " + SAMPLING_IMAGE_SETTINGS.join(" "));
assignTab("controlnet", "enable_controlnet pose_translation_scale track_targets track_points_per_actor include_background_lock_tracks include_frame0_composition_guides include_canny_edges mask_target mask_grow_px depth_near depth_far canny_low_threshold canny_high_threshold strength start_percent end_percent");
assignTab("upscale", "upscale_mode latent_upscale_model latent_segment_upscale latent_window_frames latent_overlap_frames pixel_upscale_model scale_to_megapixels tile_width tile_height tile_padding upscale_seed upscale_control_after_generate upscale_steps upscale_sampler_name upscale_scheduler upscale_denoise diffusion_mix edge_protect detail_retention latent_noise_offset redraw_only align_to_source locks_follow_denoise");
assignTab("face", "enable_face_detailer same_face face_denoise face_padding face_size face_detector face_detector_model face_confidence manual_face_boxes sam3_prompt reference_strength reference_pose_match reference_flow_align face_structure_lock face_chroma_lock face_seamless_blend frontal_only_threshold face_detect_stride identity_guard face_detailer_smart");
assignTab("dlss", "enable_dlss5 upscaling_mode nr_preset nr_style nr_intensity local_tone_strength local_structure_strength skin_structure_strength automatic_mask dlss_model_preset motion scene_change_threshold warmup_frames runtime_dir verify_neural_rendering");
assignTab("colorfx", "enable_colorfx enable_color_correction enable_lut_processing enable_enhancements enable_blur_effects enable_stylistic_effects tone_lock chroma_lock hdr_intensity shadow_intensity highlight_intensity gamma brightness contrast saturation enhance_color lut_name lut_strength lut_log_process sharpness edge_enhance_strength detail_enhance_strength blur_radius gaussian_blur_radius radial_blur_strength radial_blur_center_x radial_blur_center_y radial_blur_focus_spread radial_blur_steps chromatic_aberration_r_x chromatic_aberration_r_y chromatic_aberration_b_x chromatic_aberration_b_y chromatic_blur_amount simple_film_grain_intensity simple_film_grain_monochrome scanline_intensity vignette_intensity vignette_center_x vignette_center_y soft_light_opacity soft_light_blur_radius");
assignTab("output", "segment_crf ntfy_topic");

// The Models tab belongs to the machine, not to one film: its choices are kept
// in one global settings file, so opening another project never swaps the
// models underneath a render.
function isModelSetting(name) {
  return TAB_OF[name] === "models";
}

// Every tab in the settings bar belongs to the machine, not to one film: its
// choices are kept in the one global settings file. Write and References stay
// with the project.
function isGlobalSetting(name) {
  if (HIDDEN_WIDGETS.has(name)) return false;
  return SETTINGS_TABS.has(widgetTab(name));
}

// Section headings inside a tab. The heading is inserted before the row.
const SECTION_START = {
  pose_translation_scale: "Track and depth",
  strength: "Apply MiniMax H3 Fun ControlNet",
  shot_guard: "Safety",
  flush_models: "Runtime flush",
  tile_width: "Tile diffusion",
  upscale_seed: "Upscale sampling",
  diffusion_mix: "Blend and locks",
  tone_lock: "Color Correction",
  lut_name: "LUT Processing",
  sharpness: "Enhancements",
  blur_radius: "Blur Effects",
  chromatic_aberration_r_x: "Stylistic Effects",
  monitor_cpu: "System monitors",
  face_detailer_smart: "Smart mode",
  debug_bundle: "Debug bundle",
};

const TAB_HELP = {
  write: {
    title: "Screenwriter",
    summary: "Write the screenplay here, then build the film from it.",
    points: [
      "Write or paste the script in the editor, then press Write/Process Screenplay to lock the script, shot list, beats and lengths into the project.",
      "📁 beside Script Mode loads a text or audio file into the project folder: text fills the override, audio is transcribed into a screenplay.",
      "When a film already exists, Write/Process Screenplay asks first: writing again clears the previous screenplay's timeline, edited shots, rendered clips, references, storyboards and voices (exports are kept).",
      "Story Builder, Screenplay Settings and the character, prop and location Assets shape that writing pass; the chips above each list insert that cue into the script.",
      "The writer's cast, prop and location lists are saved with the project.",
      "The preview formats the script as you type; it does not render clips.",
    ],
  },
  references: {
    title: "Assets",
    summary: "Every character, prop and location in this film appears here.",
    points: [
      `${CONTROL_LABELS.generateReferences} builds assets for the writer's lists; anything not built yet stays as a placeholder.`,
      `Assets Reset, beside ${CONTROL_LABELS.generateReferences}, asks first before wiping every generated reference and locked AI voice from ComfyUI and disk; the screenplay, shot list and timeline stay, and the next ${CONTROL_LABELS.generateReferences} run renders a fresh batch.`,
      "Click a finished thumbnail to view it fullscreen, or ↻ to regenerate just that asset with a new seed.",
      "✎ at the end of a character's or prop's name row redraws that same picture with a written instruction, such as “remove the hand from the image”. The card's picture is <Picture 1> of the same H3 Image pass that draws a still. The edit prompt defines the subject as <Subject 1>, states what stays and what changes, and keeps a character card's four panels. The pass renders at the card's own size, so the edit keeps the picture's shape. The edit always runs at full strength, because a lower strength does not change the picture. It writes a new file and keeps the old one, and the undo control beside it asks first, names the returning picture, then puts that picture back and removes the edited one.",
      "Each generated character's voice selector sits in that character's card, under its thumbnail and name.",
      "Load local voice file... in that selector opens a file browser; the server copies the chosen audio into ComfyUI's input folder and uses it as that character's reference.",
      "The Audio Drive dropdown can stay Off, follow the audio loaded for Script Mode, or load its own audio file; each chosen file is copied into the project folder, and the track replaces every character's locked voice and drives the performance.",
      "The writer's character, prop and location lists are the source for these cards.",
      "📁 on a thumbnail or placeholder loads any stored image for that asset; the server copies it into the project folder, and that card keeps your image until you press its ↻ or Reset.",
      "A prop's Blocking picker chooses the stand-in the Blocking tab stages for it. Auto reads the prop's description first, then its name; a picked shape always wins, and every plan, Reset and Generate Camera Setups keeps it. Press Generate Camera Setups on the Blocking tab to restage shots that already have a setup.",
      "A place used at more than one time of day fills every one of its plates when you load an image onto its untimed placeholder; a plate that shows an hour replaces only that hour.",
    ],
  },
  storyboards: {
    title: "Storyboards",
    summary: "One card per shot, in Shot List order.",
    points: [
      `${CONTROL_LABELS.generateStoryboards} renders the missing shot keyframes; ↻ regenerates one shot's storyboard.`,
      `Storyboards Reset, beside ${CONTROL_LABELS.generateStoryboards}, asks first before wiping every generated storyboard keyframe from ComfyUI and disk; the screenplay, shot list and timeline stay, and the next ${CONTROL_LABELS.generateStoryboards} run renders fresh keyframes.`,
      "Click a finished storyboard to view it fullscreen.",
      "Shots without a storyboard yet stay as placeholders with the shot name below.",
      "📁 on a card or placeholder loads any stored image as that shot's keyframe; the server copies it into the project folder, and the card keeps your image until you press its ↻ or Reset.",
    ],
  },
  blocking: {
    title: "Blocking",
    summary: "Stage every shot in 3D before it is rendered.",
    points: [
      "Blocking opens as one bin per shot, like the Storyboards grid: a bin previews that shot's previz, and clicking it opens the setup where all the controls live.",
      "A generated setup is framed from the shot's camera phrase and starts with a camera move and an action path, so every shot previews with motion. Editing it replaces that starting motion.",
      "Generate Camera Setups, at the top of the tab, resets every shot's blocking after asking and builds each setup again from that shot's text. With Blocking LLM on, the Models tab's text model parses each shot and falls back to the offline builder on any error; with it off, the offline builder stages every shot. A rebuild and a generation never run together: a rebuild clicked during another action waits in the queue for its turn.",
      "Generate Camera Setups builds every blocking setup. Queue all builds only the shots that have no setup yet when Enable ControlNet is on. Write/Process Screenplay, Re-plan and opening the tab keep the setups the film already has, so a restage only happens when the tab or the queue builds a missing one.",
      "← All shots returns to the bins; a bin with no scene yet opens the setup generated from that shot's text.",
      "Drag an actor in the Top or Side view to move it on the set; click an actor in any view to select it.",
      "A selected actor or the camera shows colour-coded move axes and pitch/yaw rings in Top/Side; drag a handle for a constrained move or rotation.",
      "The inspector sets the selected actor's name, primitive, size, yaw and colour. + Add item stages a new actor or prop at the playhead, in front of the camera; Del removes the selected one, and an empty set is allowed.",
      "A staged prop also shows a Stand-in row with the shape it uses. Pick another shape to fix it here; the pick is the same one the Assets tab saves, and Auto returns the prop to the text guess on its next Reset.",
      "+ Key adds the camera's pose (or the selected actor's position) at the playhead; − Key removes it. Drag the track to scrub and drag a middle key to retime it. Click a key to select it: the playhead snaps to it, its pose fills the inspector, and every edit goes to that key until you drag the playhead away.",
      "Dragging an end key inward leaves a hold at that end, so the scene still starts and ends with the shot; ↺ Reset puts this shot's whole setup back to the state it was last generated in (Undo brings your staging back).",
      "A 360 capture can stand behind a shot as an optional backdrop: import it from the camera row, then turn it with Yaw. It is drawn only for a locked-off shot, where the lens may travel 0.5 m and turn 5 degrees from its first key. A wider move keeps the picture in the setup and leaves it out of the render; the run's warning rail says so.",
      "↻ on a bin, or ↻ Retry shot in its detail head, rebuilds just that shot's setup from its own text. Every other shot keeps its blocking, and the retry waits for a running job like Generate Camera Setups does.",
      "A shot's duration is the shot's own: the Blocking tab edits motion and keyframe placement, never its length.",
      "The camera's depth pass becomes the ControlNet control video when the shot is rendered; the ControlNet tab shapes its track, mask, depth and Canny settings, and frame 0 is attached to the shot's storyboard as its blocking reference picture.",
      "Editing a shot's blocking re-renders its storyboard and clip the next time either is generated; finished files stay until then.",
      "Undo and Redo cover blocking edits; ⬇ and ⬆ export and import one shot's blocking JSON.",
    ],
  },
  shots: {
    title: "Shot List",
    summary: "Every shot in the film, in timeline order.",
    points: [
      `Shot List ${CONTROL_LABELS.buildPrompts} records each shot's exact H3 conditioning prompt again, including an edited shot's text, and renders nothing.`,
      "Click a shot row to select it and move the playhead.",
      "More reveals the exact H3 conditioning prompt, full text and story beats for that row.",
      "The ✎ button edits that shot's description, its story beats and where everyone and everything stands at its first and last frame.",
      "✕ removes that shot from the Shot List and Timeline after asking; Re-plan returns it as a placeholder.",
      "When the film has more than one video or audio track, a row's pickers choose the track that shot is composited and mixed on.",
      "A shot without a rendered clip appears here with its placeholder details.",
    ],
  },
  edit: {
    title: "Timeline",
    summary: "Everything on the monitor, clip panel, transport, transition menu, tracks and timeline.",
    points: [
      "Click a video clip to select it and move the playhead.",
      "Click an audio clip to select it and open its panel without moving the playhead.",
      "Click an adjustment layer's lane to select it and open its panel.",
      "Click a gap to close it and move the clips after it back.",
      "Click any other empty space to clear the selection and close the clip panel.",
      "The clip panel edits a video clip's opacity and live Color FX.",
      "Its Effects section adds film grain, film scratches, scan lines, gate weave, colour aberration, edge blur and a vignette to that clip; the monitor previews them and the export bakes them in.",
      "It also edits a video clip's seed, ↻ Regenerate and New seed, and Extend to generate just the seconds its edge gained as a continuation of the clip's own material, with the shot's action line dropped so H3 carries the edge forward (a changed prompt or setting rebuilds the whole clip instead).",
      "The panel edits an audio clip's gain; the monitor plays above 100% too.",
      "It edits an adjustment layer's strength, grade and effects.",
      "Delete asks first, then removes the selected clip from the Timeline and Shot List. This cannot be undone.",
      "Deleting an unlinked video or audio clip removes only that side; deleting a linked clip, or the last remaining side, removes the whole shot.",
      "Right-click a clip to unlink its video from its audio, or select both unlinked clips and right-click Link to reconnect them.",
      "Right-click a rendered clip to run Upscale, DLSS5 or Face Detailer on every selected clip in timeline order; clips that already have that pass applied are skipped.",
      "An unlinked video and audio clip can each be moved, stretched or deleted without changing the other.",
      "Click the eye left of a video track to hide or show its video, the eye left of the adjustment layer to hide or show its grade and effects, and the speaker left of an audio track to mute or unmute its audio.",
      "Shift-click video and/or audio clips to select several; Shift-drag a box from empty timeline space to select the clips it touches.",
      "The Finishing section on a rendered clip offers Upscale, DLSS5 and Face Detailer; each disappears once applied, and an older clip with no pass record says (unknown).",
      "Queue all renders every dirty shot and reuses finished shots. When the film still needs assets, storyboards or camera setups, it queues each one first in run order, then the shots.",
      "Actions clicked while a run is going stack in the order clicked; the corner pill lists every item still to run.",
      "Each item in the corner queue has its own × to cancel and remove that item; the rest of the queue keeps running.",
      "Cancel stops the queue or a running export, removes the export's partial file, clears every waiting item and keeps the finished shots.",
      "Re-plan asks first, then restores every clip's planned order and length, closes every gap and returns deleted clips as placeholders.",
      "Space plays or pauses, and S cuts the clip under the playhead.",
      "⏮ ◀ ▶ ▶| ⏭ jump to the start, step a frame, play and step on to the end; the timecode shows the position, total length and shot.",
      "The scissors ✂ cut the clip at the playhead.",
      "Find cuts scans every rendered clip and splits it at each hard cut.",
      "Right-click a cut where two video clips touch to open the transition menu; both must be rendered before a transition can be chosen.",
      "Choose Crossfade to blend the two clips evenly.",
      "Choose Dip to color to fade through the colour set by Sampling's Dip Color.",
      "Choose Morph cut to freeze the outgoing tail and incoming head, analyse their flow once, and blend every frame between them; a talking head is aligned separately in its own feathered layer.",
      "Choose Remove transition to delete the saved transition at that cut.",
      "Choose Close (or click outside the menu) to leave the cut unchanged.",
      "Effect transitions need one video track and one audio track; extra used tracks hard-cut instead, and the warning above the timeline says so.",
      "Drag a clip to slide it, leaving a space that exports as black and silence.",
      "Drag a clip up or down onto another video track to move it there.",
      "Alt-drag a clip to reorder it.",
      "Drag an edge to trim or extend; later clips shift, and an extended span stays hatched until Extend generates just those seconds as a continuation of the clip's edge.",
      "Use + V / − V for video tracks and + A / − A for audio tracks.",
      "Use + ADJ / − ADJ for adjustment layers; an adjustment layer sits above the video tracks and applies its grade and effects to everything below it.",
      "Wheel zooms, Fit fits the whole film, and − and + zoom.",
      "Fullscreen expands the monitor; the ⛶ beside Re-plan returns the studio to its launch card on the canvas, and Escape does the same.",
      "A circular percentage ring in the bottom-right shows the running render's progress while the studio is expanded or the monitor is fullscreen; the overlay hides ComfyUI's own progress bars.",
      "Undo and Redo (Ctrl/Cmd+Z and Ctrl/Cmd+Shift+Z) cover timeline edits.",
      "Export joins every rendered shot and its audio into one MP4 with each cut's transition; a partial film exports as long as one shot is rendered.",
      "While an export runs, a bar above the timeline shows the stage, frame count, percentage and estimated time left; Cancel stops the export and deletes its partial file.",
      "Download export appears when an export is ready and opens the finished MP4.",
      "Drag the playhead or the ruler to scrub.",
    ],
  },
  models: {
    title: "Models",
    summary: "Choose the models this film uses. These choices are shared by every project on this machine.",
    points: [
      "Model files sets the video, image, writer and VAE models.",
      "Loading sets precision, distribution and device placement.",
      "LoRAs stacks the turbo, look, upscale, 360 and image LoRAs in the order shown.",
      "Weight Dtype sets the loaded precision, Model Attention Backend pins the attention kernel, and Distribution Mode's Manual Override uses the three manual device pickers.",
    ],
  },
  render: {
    title: "Render",
    summary: "Set the picture size, reference stills and frame rate for every shot.",
    points: [
      "Aspect ratio, megapixels and reference still size decide the frame size.",
      "Mode chooses what every shot is fed: auto, text, reference, keyframes or all.",
      "Reference alpha applies to generated reference stills.",
      "FPS sets the timeline playback rate.",
    ],
  },
  sampling: {
    title: "Sampling",
    summary: "Sampling and shot continuity controls for every shot render.",
    points: [
      "Seed, steps, sampler, scheduler and denoise set how each shot is sampled.",
      "Shot-to-shot context and voice continuity decide what a shot carries from earlier shots.",
      "Context Windows samples each shot in overlapping H3 windows. Window Frames and Overlap Frames set their lengths; Auto sizes the window from the shot and uses 39 frames of overlap.",
      "Transition Mode controls how H3 joins windows inside a shot: auto, continue, cut, or prompt.",
      "Transition Prompt is the instruction read when Transition Mode is prompt, and Control After Generate changes the seed after each queued run (fixed, increment, decrement or randomize).",
      "Enforce Cuts adds a hard-cut note to every shot after the first in its section.",
      "Effect transitions between finished clips are added by right-clicking a cut on the Timeline; Dip Color sets the colour a dip fades through.",
      "The Image section sets how each generated still renders: aspect ratio, megapixels, steps, sampler, scheduler, denoise, S Noise, edit sampler, upscaling mode, final size, padding colour and interpolation.",
    ],
  },
  controlnet: {
    title: "ControlNet",
    summary: "Shape the Blocking control video and how the Fun ControlNet applies to it.",
    points: [
      "These settings apply only when a ControlNet (model_patches) (H3 only) file is chosen on the Models tab and Enable ControlNet is on; without either, Blocking still renders, with no control pass.",
      "LTX 2.5 bypasses ControlNet, whether Enable ControlNet is on or off. LTX shots render without the control pass or the patch.",
      "Enable ControlNet is on by default. Turn it off to render every H3 shot without the Blocking pass and the patch, while these values stay as you set them.",
      "Pose Translation Scale follows how far tracked actors travel along their Blocking action paths.",
      "Track Targets picks every actor or only the primary actor; Track Points per Actor keeps that move horizontal or also follows crouches and jumps.",
      "Background Lock Tracks keeps the camera's authored move; turn it off to scale the camera with the actors.",
      "Mask Target and Mask Grow decide which actors can receive Canny edge detail and how far it spreads.",
      "Depth Near and Depth Far set the Blocking depth range. Include Canny edges is off by default, so the control video is a pure depth pass; turn it on to blend edge detail inside the mask, shaped by the Canny thresholds.",
      "Apply MiniMax H3 Fun ControlNet holds the patch Strength and the Start/End percentages of the sampling schedule; Strength 0 turns the patch off.",
    ],
  },
  upscale: {
    title: "Upscale",
    summary: "Run an optional upscale pass after each shot render.",
    points: [
      "Upscale Mode chooses latent passes, pixel passes, or both for normal shot renders.",
      "The Upscale button on a finished shot ignores that mode: it runs latent when a latent model and the clip's saved base latent are available, otherwise pixel, and honours every other setting here (its configured denoise needs an H3 CLIP model selected under Models to rebuild the shot's prompt).",
      "The model and tile controls refine the picture without changing the shot's timing.",
      "Latent Segment Upscale resizes and decodes a long shot's latent one overlapping window at a time. Each window keeps only the frames it owns, and the clip's audio, trims and duration stay the same. Turn it off to resize the whole latent in one pass. A window is a separate model call, so a seam can differ slightly from a whole-clip pass even with the overlap context.",
      "seed, Upscale Steps, Upscale Sampler Name, Upscale Scheduler and Upscale Denoise set the tile-diffusion sampling; control_after_generate changes that seed after each run.",
      "Blend and locks set how much of the clean upscale the diffusion result is mixed with and how much source edge and detail correction is kept.",
    ],
  },
  face: {
    title: "Face Detailer",
    summary: "Refine faces after the shot's upscale pass.",
    points: [
      "Enable the detailer and choose its detector, model and confidence.",
      "Face size, padding, denoise and reference controls apply only to detected faces.",
      "Manual Face Boxes take priority over the detectors, Sam3 Prompt tells the SAM3 detector what to find, and the reference controls keep a supplied face.",
      "Identity Guard stops a multi-shot render that uses references when a character list is present but no character reference was generated, and warns when references exist without a reference face while the detailer is off.",
      "Smart mode runs the detailer only on shots whose prompt names a registered character; it works only when Enable Face Detailer is on. A film with no registered characters keeps the detailer on every shot, because any frame may still show a face.",
    ],
  },
  dlss: {
    title: "DLSS5",
    summary: "Run a DLSS5 enhancement pass after upscaling.",
    points: [
      "Enable DLSS5 for normal shot renders and choose its upscaling mode, neural-rendering preset and strength.",
      "The DLSS5 button on a finished shot uses every setting here even when Enable DLSS5 is off.",
      "Local tone and structure strengths refine the picture without changing the shot's timing.",
      "Nr Style, Automatic Mask, Dlss Model Preset and Motion are also passed to the DLSS 5 pass.",
      "Scene Change Threshold, Warmup Frames, Runtime Dir and Verify Neural Rendering are passed to the DLSS 5 pass: Runtime Dir locates the runtime, and Verify Neural Rendering checks the feature after it runs.",
    ],
  },
  colorfx: {
    title: "Color FX",
    summary: "Apply the final grade after the render and post passes.",
    points: [
      "Enhancements set tone, chroma, HDR, color, LUT and sharpness.",
      "Blur and stylistic effects add finishing touches before export.",
      "Tone Lock and Chroma Lock pull the final picture's tone and colour back toward the clean pre-diffusion upscale when Enable Colorfx and Enable Color Correction are on.",
    ],
  },
  output: {
    title: "Output",
    summary: "Set the compression quality of the exported film and optional phone alerts.",
    points: [
      "Segment CRF controls how much compression the export applies; a lower value keeps more detail.",
      "ntfy topic sends a phone alert when a job finishes, including renders, reference and storyboard builds, asset edits and camera setups. Leave it blank to turn alerts off. Use a long random topic; it works like a password.",
    ],
  },
  advanced: {
    title: "Advanced",
    summary: "Safety and runtime controls for this render.",
    points: [
      "Shot Guard refuses to sample a shot whose H3 frame count exceeds Max Shot Frames or the current free-VRAM budget for the output size.",
      "Blocking LLM is the Blocking tab's optional parse: when it is on, Generate Camera Setups and a Queue all that builds a missing setup stage each shot with the Models tab's text model, and any error falls back to the offline builder. Off uses the offline builder alone.",
      "Flush Models, Flush Cache and Flush Vram unload models, free ComfyUI's cached memory and empty the CUDA allocator cache after each finished shot.",
      "The System monitors checkboxes show or hide the CPU, Disk, RAM and VRAM readings in the view bar. All four are on by default.",
      "Debug writes a debug_bundle folder in the project folder on each render: the project file, the script, the beats, a run log, each shot's blocking, previz video, first and last frame, and a copy of the rendered shot. It is off by default and the picture does not change.",
    ],
  },
};

const REFERENCE_SLOTS = [
  { key: "character_list", label: "Characters", tab: "references", kind: "list" },
  { key: "prop_list", label: "Props", tab: "references", kind: "list" },
  { key: "location_list", label: "Locations", tab: "references", kind: "list" },
  { key: "keyframes", label: "Storyboard keyframes", tab: "storyboards" },
];

const CSS = `
.h3t-root{position:relative;display:flex;flex-direction:column;gap:8px;width:100%;height:100%;min-width:0;min-height:0;box-sizing:border-box;padding:8px;background:#15171c;color:#d7dbe3;font:12px/1.35 system-ui,-apple-system,"Segoe UI",sans-serif;user-select:none}
.h3t-head{display:flex;align-items:center;gap:10px;row-gap:4px;flex-wrap:wrap;flex:0 0 auto;min-width:0}
.h3t-head-left{display:flex;align-items:center;gap:10px;flex:0 1 auto;min-width:0}
.h3t-head-right{display:flex;align-items:center;gap:10px;flex:0 1 auto;min-width:0}
.h3t-manager-open{flex:0 0 auto;background:#1f5f3a;border:1px solid #2f8a55;border-radius:5px;color:#e8fff1;padding:6px 10px;font:600 11.5px/1 inherit;cursor:pointer;white-space:nowrap}
.h3t-manager-open:hover{background:#267447;border-color:#46b070}
.h3t-confirm{position:absolute;inset:0;z-index:90;display:none;align-items:center;justify-content:center;background:rgba(6,8,11,.82);padding:18px;box-sizing:border-box}
.h3t-confirm[data-open="1"]{display:flex}
.h3t-confirm-card{width:min(430px,100%);display:flex;flex-direction:column;gap:9px;background:#171c23;border:1px solid #3a4759;border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.55);padding:14px 16px}
.h3t-confirm-card b{color:#e8eef8;font-size:13px}
.h3t-confirm-card p{margin:0;color:#aab6c8;font-size:11.5px;line-height:1.5}
.h3t-confirm-actions{display:flex;justify-content:flex-end;gap:7px;margin-top:3px}
.h3t-confirm-actions button{background:#232933;border:1px solid #333c4a;color:#cfd6e2;border-radius:5px;padding:6px 11px;font:500 11.5px/1 inherit;cursor:pointer}
.h3t-confirm-actions button:hover{background:#2b3340;border-color:#465366}
.h3t-confirm-actions .h3t-confirm-go{background:#1f5f3a;border-color:#2f8a55;color:#e8fff1;font-weight:600}
.h3t-confirm-actions .h3t-confirm-go:hover:not(:disabled){background:#267447;border-color:#46b070}
.h3t-confirm-actions button:disabled{opacity:.5;cursor:default}
.h3t-edit{position:absolute;inset:0;z-index:92;display:none;align-items:center;justify-content:center;background:rgba(6,8,11,.82);padding:18px;box-sizing:border-box}
.h3t-edit[data-open="1"]{display:flex}
.h3t-edit-card{width:min(460px,100%);display:flex;flex-direction:column;gap:9px;background:#171c23;border:1px solid #3a4759;border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.55);padding:14px 16px}
.h3t-edit-card b{color:#e8eef8;font-size:13px}
.h3t-edit-card p{margin:0;color:#aab6c8;font-size:11.5px;line-height:1.5}
.h3t-edit-input{width:100%;box-sizing:border-box;min-height:64px;resize:vertical;background:#0e1218;border:1px solid #333c4a;border-radius:5px;color:#e3e9f3;padding:7px 8px;font:11.5px/1.45 inherit}
.h3t-edit-input:focus{outline:none;border-color:#54749c}
.h3t-edit-card .h3t-edit-hint{color:#7f8b9d;font-size:10.5px}
.h3t-edit-status{min-height:14px;color:#e0b36a;font-size:10.5px;line-height:1.35}
.h3t-error{position:absolute;inset:0;z-index:94;display:none;align-items:center;justify-content:center;background:rgba(6,8,11,.82);padding:18px;box-sizing:border-box}
.h3t-error[data-open="1"]{display:flex}
.h3t-error-card{width:min(460px,100%);display:flex;flex-direction:column;gap:9px;background:#171c23;border:1px solid #7a3b3b;border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.55);padding:14px 16px}
.h3t-error-card b{color:#f0b6b6;font-size:13px}
.h3t-error-card p{margin:0;color:#aab6c8;font-size:11.5px;line-height:1.5}
.h3t-error-brief{color:#e8eef8;background:#11151b;border:1px solid #2e3644;border-radius:5px;padding:7px 8px;font:11.5px/1.45 ui-monospace,monospace;max-height:150px;overflow:auto;user-select:text}
.h3t-error-card .h3t-error-type{color:#8d99ab;font-size:10.5px;user-select:text}
.h3t-error-card .h3t-error-hint{color:#e0b36a;font-size:11px}
.h3t-dir-dialog{position:absolute;inset:0;z-index:80;display:none;align-items:center;justify-content:center;background:rgba(6,8,11,.82);padding:18px;box-sizing:border-box}
.h3t-dir-dialog[data-open="1"]{display:flex}
.h3t-dir-card{width:min(620px,100%);max-height:100%;display:flex;flex-direction:column;background:#171c23;border:1px solid #3a4759;border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.55);overflow:hidden}
.h3t-dir-head{display:flex;align-items:center;gap:8px;padding:9px 11px;border-bottom:1px solid #2a3340}
.h3t-dir-head b{color:#e8eef8;font-size:12px}
.h3t-dir-close{margin-left:auto;background:transparent;border:0;color:#9aa5b6;font-size:14px;cursor:pointer}
.h3t-dir-nav{display:flex;flex-wrap:wrap;align-items:center;gap:5px;padding:8px 10px;border-bottom:1px solid #242c37}
.h3t-dir-nav button,.h3t-dir-newrow button,.h3t-dir-foot button{background:#232933;border:1px solid #333c4a;color:#cfd6e2;border-radius:5px;padding:5px 8px;font:500 11px/1 inherit;cursor:pointer;white-space:nowrap}
.h3t-dir-nav button:hover,.h3t-dir-newrow button:hover,.h3t-dir-foot button:hover{background:#2b3340;border-color:#465366}
.h3t-dir-path,.h3t-dir-newrow input{flex:1 1 auto;min-width:0;background:#11151b;border:1px solid #2e3644;border-radius:5px;color:#e4e9f1;padding:5px 7px;font:11px/1.2 ui-monospace,monospace}
.h3t-dir-newrow{display:none;align-items:center;gap:5px;padding:8px 10px;border-bottom:1px solid #242c37}
.h3t-dir-newrow[data-open="1"]{display:flex}
.h3t-dir-roots{display:flex;gap:4px;flex-wrap:wrap;padding:7px 10px;border-bottom:1px solid #242c37}
.h3t-dir-root{background:#1c2531;border:1px solid #314055;color:#aebdd2;border-radius:4px;padding:3px 7px;font:10px/1.2 ui-monospace,monospace;cursor:pointer}
.h3t-dir-root:hover{background:#263448;border-color:#4c6a9e}
.h3t-dir-list{min-height:160px;max-height:330px;overflow:auto;padding:5px 7px;background:#11151b}
.h3t-dir-entry{display:flex;align-items:center;gap:7px;width:100%;box-sizing:border-box;text-align:left;background:transparent;border:1px solid transparent;border-radius:4px;color:#cfd8e6;padding:5px 7px;font:11px/1.3 system-ui,sans-serif;cursor:pointer}
.h3t-dir-entry:hover{background:#1d2734;border-color:#314055}
.h3t-dir-entry span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.h3t-dir-entry em{margin-left:auto;color:#6f7f94;font-size:9.5px;font-style:normal}
.h3t-dir-empty{color:#7d8b9e;padding:16px;text-align:center;font-size:11px}
.h3t-dir-foot{display:flex;align-items:center;gap:8px;padding:8px 10px;border-top:1px solid #2a3340}
.h3t-dir-status{color:#8f9bad;font-size:10.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1 1 auto}
.h3t-manager{position:absolute;inset:0;z-index:70;display:none;align-items:flex-start;justify-content:center;background:rgba(6,8,11,.94);padding:16px;box-sizing:border-box;overflow:auto}
.h3t-manager[data-open="1"]{display:flex}
.h3t-manager-card{width:min(900px,100%);max-height:100%;display:flex;flex-direction:column;gap:10px;background:#171c23;border:1px solid #3a4759;border-radius:9px;box-shadow:0 18px 52px rgba(0,0,0,.6);padding:14px 16px;box-sizing:border-box}
.h3t-manager-head{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.h3t-manager-head b{color:#e8eef8;font-size:14px}
.h3t-manager-sub{color:#8f9bad;font-size:11px;flex:1 1 auto}
.h3t-manager-close{background:#232933;border:1px solid #333c4a;border-radius:5px;color:#cfd6e2;font-size:12px;padding:3px 9px;cursor:pointer}
.h3t-manager-close:hover{background:#2b3340;border-color:#465366}
.h3t-manager[data-locked="1"] .h3t-manager-close{display:none}
.h3t-manager-toolbar{display:flex;align-items:center;gap:6px;flex-wrap:wrap;border-top:1px solid #28313d;border-bottom:1px solid #28313d;padding:8px 0}
.h3t-manager-toolbar button,.h3t-manager-new button,.h3t-project-actions button{background:#232933;border:1px solid #333c4a;color:#cfd6e2;border-radius:5px;padding:5px 9px;font:500 11px/1 inherit;cursor:pointer;white-space:nowrap}
.h3t-manager-toolbar button:hover:not(:disabled),.h3t-manager-new button:hover:not(:disabled),.h3t-project-actions button:hover:not(:disabled){background:#2b3340;border-color:#465366}
.h3t-manager-toolbar button:disabled,.h3t-manager-new button:disabled,.h3t-project-actions button:disabled{opacity:.5;cursor:default}
.h3t-manager-toolbar .h3t-manager-primary{background:#1f5f3a;border-color:#2f8a55;color:#e8fff1;font-weight:600}
.h3t-manager-toolbar .h3t-manager-primary:hover{background:#267447;border-color:#46b070}
.h3t-manager-file,.h3t-manager-name,.h3t-manager-store-path{flex:1 1 220px;min-width:120px;background:#11151b;border:1px solid #2e3644;border-radius:5px;color:#e4e9f1;padding:5px 7px;font:11px/1.2 ui-monospace,SFMono-Regular,Menlo,monospace;outline:none}
.h3t-manager-file:focus,.h3t-manager-name:focus,.h3t-manager-store-path:focus{border-color:#4c6a9e}
.h3t-manager-store{display:flex;align-items:center;gap:6px;flex:1 1 100%;min-width:0}
.h3t-manager-store span{color:#8f9bad;font-size:11px;white-space:nowrap}
.h3t-manager-store-path{flex:1 1 320px;color:#9fb4d2}
.h3t-manager-new{display:none;align-items:center;gap:6px;flex-wrap:wrap;background:#1b2230;border:1px solid #2f3b4d;border-radius:6px;padding:8px 10px}
.h3t-manager-new[data-open="1"]{display:flex}
.h3t-manager-new .h3t-manager-create{background:#2a3a50;border-color:#4b6488;color:#e7eef9;font-weight:600}
.h3t-manager-status{color:#93a0b3;font-size:11px;min-height:14px;overflow:hidden;text-overflow:ellipsis}
.h3t-manager-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(190px,100%),1fr));gap:10px;align-content:start;overflow:auto;padding:2px}
.h3t-manager-empty{grid-column:1/-1;color:#7f8b9d;font-size:11.5px;padding:16px;text-align:center}
.h3t-project{display:flex;flex-direction:column;background:#1a1f27;border:1px solid #2b3340;border-radius:7px;overflow:hidden;min-width:0}
.h3t-project[data-current="1"]{border-color:#6f8fd8;box-shadow:inset 0 0 0 1px #6f8fd8}
.h3t-project-thumb{height:104px;background:#0c0e12;display:flex;align-items:center;justify-content:center;overflow:hidden}
.h3t-project-thumb img{width:100%;height:100%;object-fit:cover;display:block}
.h3t-project-thumb span{color:#5f6a7a;font-size:10.5px;padding:0 8px;text-align:center}
.h3t-project-meta{display:flex;flex-direction:column;gap:2px;padding:7px 9px;min-width:0}
.h3t-project-meta b{color:#e2e8f2;font-size:11.5px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h3t-project-meta small{color:#7f8b9d;font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h3t-project-actions{display:flex;flex-wrap:wrap;gap:5px;padding:0 9px 9px}
.h3t-project-actions button{flex:1 1 auto}
.h3t-project-actions .h3t-project-delete{background:#33202a;border-color:#5c3444;color:#eccfd2}
.h3t-project-actions .h3t-project-delete:hover{background:#42262f;border-color:#8a4a5e}
.h3t-manager-hint{color:#6f7f94;font-size:10px;line-height:1.5;border-top:1px solid #28313d;padding-top:8px}
.h3t-manager-hint code{color:#9db0c8;font:10px/1 ui-monospace,monospace}
.h3t-dir-use{background:#2a3a50;border-color:#4b6488;color:#e7eef9;font-weight:600}
.h3t-meta{flex:0 1 auto;min-width:0;color:#8f99a9;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h3t-file-state{flex:0 1 auto;min-width:0;max-width:340px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:10.5px;padding:2px 8px;border:1px solid #2f3a48;border-radius:10px;color:#8f9bad;background:#1a1f27}
.h3t-file-state[hidden]{display:none}
.h3t-file-state[data-state="saving"]{color:#e8dcbc;background:#2d2a1f;border-color:#5c5136}
.h3t-file-state[data-state="saved"]{color:#9fe0b0;background:#1b2b21;border-color:#3b6b4d}
.h3t-file-state[data-state="failed"]{color:#f0b7bd;background:#33202a;border-color:#8a4a5e;cursor:pointer}
.h3t-file-state[data-state="failed"]:hover{background:#42262f;border-color:#c96b82}
.h3t-file-state[data-state="failed"]:focus-visible{outline:2px solid #c96b82;outline-offset:1px}
.h3t-file-state[data-busy="1"]{opacity:.72;cursor:progress}
.h3t-manager-error{flex:0 1 auto;min-width:0;max-width:340px;display:flex;align-items:center;gap:5px;overflow:hidden;font-size:10.5px;padding:2px 4px 2px 8px;border:1px solid #8a4a5e;border-radius:10px;color:#f0b7bd;background:#33202a}
.h3t-manager-error[hidden]{display:none}
.h3t-manager-error span{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.h3t-manager-error button{flex:0 0 auto;background:transparent;border:0;color:#f0b7bd;font:11px/1 inherit;padding:1px 3px;cursor:pointer;opacity:.75}
.h3t-manager-error button:hover{opacity:1}
.h3t-actions{margin-left:auto;display:flex;flex-wrap:wrap;justify-content:flex-end;gap:6px;flex:0 1 auto;min-width:0}
.h3t-actions button,.h3t-transport button{background:#232933;border:1px solid #333c4a;color:#cfd6e2;border-radius:5px;padding:4px 9px;font:500 11px/1 inherit;cursor:pointer}
.h3t-actions button:hover,.h3t-transport button:hover:not(:disabled){background:#2b3340;border-color:#465366}
.h3t-actions button:disabled,.h3t-transport button:disabled{opacity:.45;cursor:default}
/* The status line sits in the head's free middle column, so the film title or "Created ..." message reads at the top centre of the node instead of being squeezed between the Settings and Queue all buttons. */
.h3t-queue-status{flex:1 1 auto;min-width:0;padding:0 10px;text-align:center;color:#9aa4b4;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h3t-export-link{color:#9fe0b0;border:1px solid #3b6b4d;background:#1b2b21;border-radius:5px;padding:4px 9px;font:500 11px/1 inherit;text-decoration:none}
.h3t-export-link:hover{background:#244132}
.h3t-export-link[hidden]{display:none}
.h3t-monitor{flex:0 0 auto;border:1px solid #262d38;border-radius:7px;background:#101216;overflow:hidden;display:flex;flex-direction:column}
.h3t-screen{position:relative;height:${MONITOR_HEIGHT}px;background:#08090b;display:flex;align-items:center;justify-content:center;overflow:hidden}
.h3t-screen-video{max-width:100%;max-height:100%;object-fit:contain;display:none;background:#000}
.h3t-screen-video[data-on="1"]{display:block}
.h3t-screen-morph{position:absolute;inset:0;display:none;align-items:center;justify-content:center;overflow:hidden;background:#000}
.h3t-screen-morph[data-open="1"]{display:flex}
.h3t-screen-morph img{position:absolute;max-width:100%;max-height:100%;object-fit:contain;display:none}
.h3t-screen-morph img[data-on="1"]{display:block}
.h3t-screen-audio{display:none}
.h3t-stage{display:flex;flex:1 1 auto;min-height:0;min-width:0}
.h3t-screen-stack{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;overflow:hidden;background:#000}
.h3t-screen-adjust{position:absolute;inset:0;overflow:hidden}
.h3t-screen-adjust[data-weave="1"]{animation:h3t-gate-weave var(--h3t-weave-duration,.6s) steps(4,end) infinite}
.h3t-screen-adj-fx{position:absolute;inset:0;pointer-events:none}
.h3t-screen-tint{position:absolute;inset:0;pointer-events:none;mix-blend-mode:soft-light;opacity:0;background:transparent}
.h3t-screen-fx{position:absolute;inset:0;pointer-events:none;opacity:0}
.h3t-screen-fx[data-on="1"]{opacity:1}
.h3t-screen-fx[data-fx="edge"]{backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px);-webkit-mask-image:radial-gradient(ellipse at center,transparent 70%,#000 100%);mask-image:radial-gradient(ellipse at center,transparent 70%,#000 100%)}
.h3t-screen-fx[data-fx="grain"]{mix-blend-mode:overlay;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2' stitchTiles='stitch'/%3E%3CfeColorMatrix type='saturate' values='0'/%3E%3C/filter%3E%3Crect width='120' height='120' filter='url(%23n)'/%3E%3C/svg%3E");background-size:120px 120px;animation:h3t-grain .6s steps(3,end) infinite}
.h3t-screen-fx[data-fx="scratch"]{mix-blend-mode:soft-light;overflow:hidden}
.h3t-screen-fx[data-fx="scratch"] i{position:absolute;top:0;bottom:0;width:1px;background:rgba(255,255,255,.42);opacity:0;animation-name:h3t-scratch-run;animation-timing-function:linear;animation-iteration-count:infinite}
.h3t-screen-fx[data-fx="scanlines"]{mix-blend-mode:multiply;background-image:radial-gradient(ellipse at center,rgba(0,0,0,0) 48%,rgba(0,0,0,.55) 100%),repeating-linear-gradient(to bottom,rgba(0,0,0,.55) 0,rgba(0,0,0,.55) 1px,rgba(0,0,0,0) 1px,rgba(0,0,0,0) 3px)}
@keyframes h3t-grain{0%{background-position:0 0}33%{background-position:-40px 26px}66%{background-position:34px -32px}100%{background-position:0 0}}
@keyframes h3t-scratch-run{0%{left:var(--h3t-scratch-from);opacity:0}4%{opacity:1}86%{opacity:1}100%{left:var(--h3t-scratch-to);opacity:0}}
.h3t-screen-stack[data-weave="1"]{animation:h3t-gate-weave var(--h3t-weave-duration,.6s) steps(4,end) infinite}
@keyframes h3t-gate-weave{0%{transform:translate3d(0,0,0)}20%{transform:translate3d(calc(var(--h3t-weave,6px) * -1),0,0)}40%{transform:translate3d(var(--h3t-weave,6px),1px,0)}60%{transform:translate3d(calc(var(--h3t-weave,6px) * -0.5),-1px,0)}80%{transform:translate3d(var(--h3t-weave,6px),0,0)}100%{transform:translate3d(0,0,0)}}
.h3t-screen-filters{position:absolute;width:0;height:0;overflow:hidden}
.h3t-inspector{flex:0 0 244px;display:none;flex-direction:column;gap:7px;padding:8px;border-right:1px solid #222833;background:#0d1015;overflow:auto;min-height:0}
.h3t-inspector[data-open="1"]{display:flex}
.h3t-inspector-head{display:flex;align-items:center;gap:6px;border-bottom:1px solid #242c38;padding-bottom:5px}
.h3t-inspector-head b{color:#dbe3ee;font-size:11.5px;font-weight:600;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.h3t-inspector-head span{margin-left:auto;color:#7d8ba0;font-size:9.5px;text-transform:uppercase;letter-spacing:.06em}
.h3t-inspector-section{display:flex;flex-direction:column;gap:5px}
.h3t-inspector-section>b{color:#8f9fb6;font-size:9.5px;font-weight:700;letter-spacing:.08em;text-transform:uppercase}
.h3t-fx-row{display:grid;grid-template-columns:62px minmax(0,1fr) 40px;gap:6px;align-items:center}
.h3t-fx-row label{color:#a4b0c2;font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h3t-fx-row input[type="range"]{width:100%;margin:0;accent-color:#6f8fd8;height:14px}
.h3t-fx-row output{color:#b9c6da;font:10px/1 ui-monospace,monospace;text-align:right;font-variant-numeric:tabular-nums}
.h3t-fx-row input[type="number"]{grid-column:2/-1;width:100%;box-sizing:border-box;background:#161b22;border:1px solid #334052;border-radius:4px;color:#dce4ef;font:10px/1.3 ui-monospace,monospace;padding:3px 5px}
.h3t-fx-row input[type="number"]:focus{outline:none;border-color:#6f8fd8}
.h3t-leave-color-controls{grid-column:2/-1;display:flex;align-items:center;gap:7px}
.h3t-leave-color-toggle{width:14px;height:14px;margin:0;accent-color:#6f8fd8;cursor:pointer}
.h3t-leave-color-swatch{width:30px;height:16px;padding:0;border:1px solid #465366;border-radius:3px;background:#161b22;cursor:pointer}
.h3t-leave-color-swatch::-webkit-color-swatch-wrapper{padding:0}
.h3t-leave-color-swatch::-webkit-color-swatch{border:none;border-radius:2px}
.h3t-inspector-actions{display:flex;gap:5px;margin-top:2px}
.h3t-inspector-actions button{flex:1 1 auto;background:#232933;border:1px solid #333c4a;color:#cfd6e2;border-radius:4px;padding:4px 6px;font:500 10.5px/1 inherit;cursor:pointer}
.h3t-inspector-actions button:hover{background:#2b3340;border-color:#465366}
.h3t-inspector-hint{color:#6f7c8f;font-size:9.5px;line-height:1.45}
.h3t-shot-editor{display:none;flex-direction:column;gap:5px;padding:7px 9px;border:1px solid #3a4759;border-top:0;border-radius:0 0 6px 6px;background:#161c24;margin-top:-6px}
.h3t-shot-editor[data-open="1"]{display:flex}
.h3t-shot-editor label{color:#93a0b3;font-size:10px;font-weight:600}
.h3t-shot-editor textarea{background:#12161d;border:1px solid #334052;border-radius:4px;color:#e4e9f1;padding:5px 6px;font:11px/1.4 system-ui,sans-serif;resize:vertical;min-height:46px;box-sizing:border-box;width:100%}
.h3t-shot-editor textarea:focus{outline:none;border-color:#6f8fd8}
.h3t-shot-editor-actions{display:flex;gap:6px;align-items:center}
.h3t-shot-editor-actions button{background:#2a3a50;border:1px solid #4b6488;color:#e7eef9;border-radius:4px;padding:4px 9px;font:600 10.5px/1 inherit;cursor:pointer}
.h3t-shot-editor-actions span{margin-left:auto;color:#7d8ba0;font-size:9.5px}
.h3t-screen-empty{display:flex;flex-direction:column;align-items:center;gap:3px;color:#5f6a7a;font-size:11px;text-align:center;padding:12px}
.h3t-screen-empty b{color:#8f99a9;font-size:12px;font-weight:600}
.h3t-screen-tag{position:absolute;left:8px;top:7px;background:rgba(12,14,18,.78);border:1px solid #2c3441;border-radius:4px;padding:2px 7px;color:#b9c3d2;font-size:10px}
.h3t-screen-tag:empty{display:none}
.h3t-screen-tag[data-note="morph-preparing"],.h3t-screen-tag[data-note="morph-approximate"]{max-width:calc(100% - 16px);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h3t-screen-tag[data-note="morph-preparing"]{color:#aebbd0;border-color:#3a4759;background:rgba(12,14,18,.78)}
.h3t-screen-tag[data-note="morph-approximate"]{background:#3a2a12;border-color:#8a6a35;color:#f2cf8e}
.h3t-screen:fullscreen{height:100vh;width:100vw;background:#000}
.h3t-expanded{position:fixed;inset:0;z-index:100000;display:flex;background:#0b0d11}
.h3t-expanded>.h3t-root{flex:1 1 auto;width:100%;height:100%;min-width:0;min-height:0}
/* Collapsed on the canvas: every control hides and one large button fills the
   body. The expanded overlay leaves data-collapsed at 0 and restores it all. */
.h3t-launch{display:none;align-items:center;justify-content:center;width:100%;height:100%;min-height:0;padding:0 18px;box-sizing:border-box;border:1px solid #3a6ea5;border-radius:8px;background:linear-gradient(180deg,#2a6fb0,#1e4f80);color:#f2f8ff;font:700 16px/1.2 system-ui,-apple-system,"Segoe UI",sans-serif;letter-spacing:.3px;cursor:pointer;box-shadow:inset 0 1px 0 rgba(255,255,255,.14)}
.h3t-launch:hover{background:linear-gradient(180deg,#3480c7,#245d94);border-color:#5b96d4}
.h3t-launch:focus-visible{outline:2px solid #8fc2ff;outline-offset:2px}
.h3t-root[data-collapsed="1"]{padding:6px;gap:0}
.h3t-root[data-collapsed="1"]>:not(.h3t-launch){display:none!important}
.h3t-root[data-collapsed="1"]>.h3t-launch{display:flex}
.h3t-actions button.h3t-settings-toggle{font-size:14px;line-height:1;padding:4px 8px}
.h3t-actions button.h3t-settings-toggle[data-active="1"]{background:#2e4462;border-color:#54749c;color:#eef6ff}
.h3t-actions button[data-act="expand"][aria-pressed="true"]{background:#2e4462;border-color:#54749c;color:#eef6ff}
.h3t-progress-ring{display:none;position:fixed;right:18px;bottom:18px;width:64px;height:64px;z-index:40;align-items:center;justify-content:center;background:rgba(12,14,18,.86);border:1px solid #2c3441;border-radius:50%;box-shadow:0 8px 24px rgba(0,0,0,.45);color:#dbe3ee;font:600 12px/1 ui-monospace,monospace;pointer-events:none}
.h3t-progress-ring[data-visible="1"]{display:flex}
.h3t-progress-ring svg{position:absolute;inset:0;width:100%;height:100%;transform:rotate(-90deg);transform-origin:50% 50%}
.h3t-progress-track,.h3t-progress-value{fill:none;stroke-width:5}
.h3t-progress-track{stroke:#2a3340}
.h3t-progress-value{stroke:#6f8fd8;stroke-linecap:round;stroke-dasharray:100;stroke-dashoffset:100;transition:stroke-dashoffset .18s linear}
.h3t-progress-pct{position:relative;z-index:1;font-variant-numeric:tabular-nums}
.h3t-screen>.h3t-progress-ring{position:absolute;right:16px;bottom:16px;z-index:8}
.h3t-queue-next{display:none;position:fixed;right:92px;bottom:18px;z-index:40;max-width:min(460px,calc(100vw - 150px));padding:5px 9px;background:rgba(12,14,18,.86);border:1px solid #2c3441;border-radius:5px;box-shadow:0 8px 24px rgba(0,0,0,.45);color:#dbe3ee;font:600 11px/1.35 system-ui,-apple-system,"Segoe UI",sans-serif;pointer-events:auto;white-space:normal;overflow-wrap:anywhere;box-sizing:border-box}
.h3t-queue-next[data-visible="1"]{display:block}
.h3t-screen>.h3t-queue-next{position:absolute;right:90px;bottom:16px;z-index:8}
.h3t-queue-next[data-items="1"]>.h3t-queue-next-text{display:none}
.h3t-queue-next-list{display:flex;flex-direction:column;gap:3px}
.h3t-queue-next-item{display:flex;align-items:center;justify-content:space-between;gap:7px;min-width:0}
.h3t-queue-next-item-label{min-width:0;overflow-wrap:anywhere}
.h3t-queue-next-cancel{flex:0 0 auto;display:inline-flex;align-items:center;justify-content:center;width:17px;height:17px;padding:0;border:1px solid #3a4759;border-radius:3px;background:#232933;color:#cfd6e2;font:600 11px/1 system-ui,sans-serif;cursor:pointer}
.h3t-queue-next-cancel:hover{background:#3a2429;border-color:#8a4a5e;color:#f0b7bd}
.h3t-export-progress{display:flex;align-items:center;gap:7px;flex:1 1 230px;min-width:170px;max-width:470px;padding:4px 8px;border:1px solid #2c3441;border-radius:5px;background:#12161d;color:#cfd6e2;font:500 10.5px/1.2 system-ui,-apple-system,"Segoe UI",sans-serif;box-sizing:border-box}
.h3t-export-progress[hidden]{display:none}
.h3t-export-progress-text{flex:0 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.h3t-export-progress-track{position:relative;flex:1 1 90px;min-width:54px;height:5px;border-radius:3px;background:#232b37;overflow:hidden}
.h3t-export-progress-fill{display:block;width:0;height:100%;border-radius:3px;background:linear-gradient(90deg,#2f8a55,#46c07c);transition:width .2s linear}
.h3t-export-progress-pct{flex:0 0 auto;color:#9fe0b0;font:600 10.5px/1 ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums}
.h3t-export-progress[data-indeterminate="1"] .h3t-export-progress-fill{width:35%!important;animation:h3t-export-progress-sweep 1.1s ease-in-out infinite}
@keyframes h3t-export-progress-sweep{from{margin-left:-35%}to{margin-left:100%}}
.h3t-transport{display:flex;align-items:center;gap:10px;padding:5px 8px;border-top:1px solid #222833;flex-wrap:wrap}
.h3t-transport-left,.h3t-transport-right{display:flex;align-items:center;gap:5px;min-width:0}
.h3t-transport-right{margin-left:auto}
.h3t-transport button[data-act="play"]{min-width:34px;font-size:12px}
.h3t-tc{color:#f0c96a;font-variant-numeric:tabular-nums;font-size:11px;margin-left:4px}
.h3t-tc-total{color:#6f7a8b;font-variant-numeric:tabular-nums;font-size:10.5px}
.h3t-transport-shot{color:#8f99a9;font-size:10.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:220px}
.h3t-timeline{flex:0 0 auto;border:1px solid #262d38;border-radius:7px;background:#101216;overflow:hidden;display:flex;flex-direction:column}
.h3t-scroll{width:100%;max-height:420px;overflow:auto}
.h3t-scroll::-webkit-scrollbar{height:10px;width:10px}
.h3t-scroll::-webkit-scrollbar-track{background:#0b0d11}
.h3t-scroll::-webkit-scrollbar-thumb{background:#3a4556;border-radius:5px}
.h3t-canvas{display:block;min-width:100%;height:${CANVAS_H}px;cursor:crosshair;touch-action:none}
.h3t-undo,.h3t-redo,.h3t-export-btn,.h3t-cut-playhead,.h3t-find-cuts{background:#252a31;border:1px solid #454b55;border-radius:5px;color:#e7e9ed;padding:5px 9px;cursor:pointer;font:600 11.5px/1 inherit}
.h3t-cut-playhead{padding:5px 10px;font-size:13px}
.h3t-undo:hover:not(:disabled),.h3t-redo:hover:not(:disabled),.h3t-export-btn:hover:not(:disabled),.h3t-cut-playhead:hover:not(:disabled),.h3t-find-cuts:hover:not(:disabled){background:#303740;border-color:#5a6473}
.h3t-undo:disabled,.h3t-redo:disabled,.h3t-cut-playhead:disabled,.h3t-find-cuts:disabled{cursor:default;opacity:.45}
.h3t-export-btn[data-ready="1"]{background:#1f7a4d;border-color:#35a86a;color:#ecfff4}
.h3t-export-btn[data-ready="1"]:hover{background:#268a58;border-color:#46c07c}
.h3t-export-btn:disabled{opacity:.5;cursor:default}
.h3t-warn{padding:4px 8px;border-top:1px solid #3a2d16;background:#2a2113;color:#e6c26a;font-size:11px;line-height:1.4}
.h3t-transition-menu{position:fixed;z-index:96;display:none;flex-direction:column;min-width:184px;background:#171c23;border:1px solid #3a4759;border-radius:7px;box-shadow:0 14px 38px rgba(0,0,0,.62);padding:5px;box-sizing:border-box}
.h3t-transition-menu[data-open="1"]{display:flex}
.h3t-transition-title{padding:5px 8px 6px;border-bottom:1px solid #2a3340;color:#dbe3ee;font-size:10.5px;font-weight:600;line-height:1.35}
.h3t-transition-menu button{display:block;width:100%;background:transparent;border:0;border-radius:4px;color:#cbd6e6;padding:6px 8px;text-align:left;font:500 11px/1.2 system-ui,sans-serif;cursor:pointer}
.h3t-transition-menu button:hover:not(:disabled),.h3t-transition-menu button:focus-visible{background:#26354a;color:#eef5ff;outline:none}
.h3t-transition-menu button:disabled{color:#647184;cursor:default}
.h3t-transition-menu button[data-transition="remove"]{color:#d8a6a6}
.h3t-transition-menu button[data-active="1"]{background:#243b31;color:#c8f0d6}
.h3t-transition-menu button[data-active="1"]::after{content:" ✓";color:#8fdfae}
.h3t-transition-menu button[data-transition="remove"]:hover{background:#3a2528;color:#ffd9d9}
.h3t-transition-menu [data-role="transition-continue"]{border-top:1px solid #2a3340;border-radius:0 0 4px 4px;margin-top:2px;padding-top:7px}
.h3t-clip-menu{position:fixed;z-index:96;display:none;flex-direction:column;min-width:202px;background:#171c23;border:1px solid #3a4759;border-radius:7px;box-shadow:0 14px 38px rgba(0,0,0,.62);padding:5px;box-sizing:border-box}
.h3t-clip-menu[data-open="1"]{display:flex}
.h3t-clip-title{padding:5px 8px 6px;border-bottom:1px solid #2a3340;color:#dbe3ee;font-size:10.5px;font-weight:600;line-height:1.35}
.h3t-clip-menu button{display:block;width:100%;background:transparent;border:0;border-radius:4px;color:#cbd6e6;padding:6px 8px;text-align:left;font:500 11px/1.2 system-ui,sans-serif;cursor:pointer}
.h3t-clip-menu button:hover:not(:disabled),.h3t-clip-menu button:focus-visible{background:#26354a;color:#eef5ff;outline:none}
.h3t-clip-menu button:disabled{color:#647184;cursor:default}
.h3t-clip-menu button[data-clip-action="unlink"]{color:#e2c68e}
.h3t-clip-menu button[data-clip-action="link"]{color:#b9e8ce}
.h3t-clip-sep{height:1px;margin:4px 2px;background:#2a3340}
.h3t-clip-menu button[data-clip-action="upscale"]{color:#b9e8ce}
.h3t-clip-menu button[data-clip-action="dlss"]{color:#c3d4f4}
.h3t-clip-menu button[data-clip-action="face"]{color:#f0d9a8}
.h3t-tracks{display:flex;align-items:center;gap:4px;margin-left:6px}
.h3t-tracks button{padding:4px 6px;font-size:11px}
.h3t-foot{display:flex;align-items:center;gap:12px;padding:4px 9px;border-top:1px solid #222833;color:#8b96a7;font-size:10.5px;white-space:nowrap;overflow:hidden}
.h3t-time{color:#f0c96a;font-variant-numeric:tabular-nums}
.h3t-hint{margin-left:auto;color:#66707f;overflow:hidden;text-overflow:ellipsis}
.h3t-settings{display:flex;flex-direction:column;flex:1 1 auto;min-height:0;gap:8px}
.h3t-tabs{display:flex;gap:4px;flex-wrap:wrap;flex:0 0 auto;border-bottom:1px solid #262d38;padding-bottom:6px}
.h3t-tab{background:transparent;border:0;border-radius:0;color:inherit;padding:0;font:500 11.5px/1 inherit;cursor:pointer}
.h3t-tab-wrap,.h3t-view-wrap{display:inline-flex;align-items:center;gap:4px;min-width:0;border:1px solid transparent;border-radius:5px;background:transparent;color:#8f99a9;cursor:pointer}
.h3t-tab-wrap{padding:4px 8px}
.h3t-view-wrap{padding:5px 10px}
.h3t-tab-info{display:inline-flex;align-items:center;justify-content:center;width:14px;height:14px;margin-left:0;padding:0;border:1px solid #52627a;border-radius:50%;background:#161c25;color:#a9bdd8;font:700 9px/1 Georgia,"Times New Roman",serif;cursor:pointer;vertical-align:middle;flex:0 0 auto}
.h3t-tab-info:hover,.h3t-tab-info:focus-visible{background:#26354a;border-color:#7f9fce;color:#eaf3ff;outline:none}
.h3t-help{position:absolute;inset:0;z-index:86;display:none;align-items:center;justify-content:center;background:rgba(6,8,11,.78);padding:18px;box-sizing:border-box}
.h3t-help[data-open="1"]{display:flex}
.h3t-help-card{width:min(460px,100%);max-height:calc(100% - 36px);display:flex;flex-direction:column;background:#171c23;border:1px solid #3a4759;border-radius:9px;box-shadow:0 18px 52px rgba(0,0,0,.6);overflow:hidden}
.h3t-help-head{display:flex;align-items:center;gap:8px;padding:10px 12px;border-bottom:1px solid #2a3340}
.h3t-help-kicker{color:#7f93ad;font-size:9px;font-weight:700;letter-spacing:.08em;text-transform:uppercase}
.h3t-help-title{color:#e8eef8;font-size:13px;font-weight:700}
.h3t-help-close{margin-left:auto;width:24px;height:24px;padding:0;border:1px solid #333c4a;border-radius:5px;background:#232933;color:#cfd6e2;font-size:12px;cursor:pointer}
.h3t-help-close:hover,.h3t-help-close:focus-visible{background:#2b3340;border-color:#465366;outline:none}
.h3t-help-body{overflow:auto;padding:12px 14px;color:#bcc7d7;font-size:11.5px;line-height:1.55}
.h3t-help-body p{margin:0 0 8px;color:#d3dce9}
.h3t-help-body ul{margin:0;padding-left:17px}
.h3t-help-body li{margin:0 0 5px}
.h3t-help-body li:last-child{margin-bottom:0}
.h3t-help-foot{display:flex;align-items:center;gap:8px;padding:9px 12px;border-top:1px solid #2a3340}
.h3t-help-scope{flex:1 1 auto;color:#78879b;font-size:10px}
.h3t-help-done{background:#2a3a50;border:1px solid #4b6488;border-radius:5px;color:#e7eef9;padding:5px 10px;font:600 11px/1 inherit;cursor:pointer}
.h3t-help-done:hover{background:#344863;border-color:#607ca6}
.h3t-tab-wrap:hover,.h3t-tab-wrap:focus-within,.h3t-view-wrap:hover,.h3t-view-wrap:focus-within{background:#1c222b;color:#cfd6e2}
.h3t-tab-wrap[data-active="1"]{background:#232c38;border-color:#3a4759;color:#e8eef8}
.h3t-view-wrap[data-active="1"]{background:#1f2937;border-color:#4b6488;color:#e8eef8}
.h3t-views{display:flex;flex-wrap:wrap;align-items:center;gap:4px;row-gap:4px;flex:0 0 auto;min-width:0;border-bottom:1px solid #262d38;padding-bottom:6px}
.h3t-monitors{margin-left:auto;display:flex;align-items:center;justify-content:flex-end;flex-wrap:wrap;gap:10px;padding-left:8px;color:#8b96a7;font:10.5px/1.2 ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums;white-space:nowrap}
.h3t-monitor-item{flex:0 0 auto}
.h3t-monitor-item[data-level="warm"]{color:#f0c96a}
.h3t-monitor-item[data-level="hot"]{color:#f09a9a;font-weight:600}
.h3t-view{flex:0 0 auto;white-space:nowrap;background:transparent;border:0;border-radius:0;color:inherit;padding:0;font:600 12px/1 inherit;cursor:pointer}
.h3t-generate-view{flex:0 0 auto;display:flex;flex-direction:column;gap:8px;min-height:0}
.h3t-root[data-view="write"] .h3t-generate-view,
.h3t-root[data-view="write"] .h3t-settings{display:none}
.h3t-root[data-view="edit"] .h3t-write-pane,
.h3t-root[data-view="edit"] .h3t-settings{display:none}
.h3t-root[data-view="edit"] .h3t-generate-view{flex:1 1 auto;min-height:0}
.h3t-root[data-view="edit"] .h3t-monitor{flex:1 1 auto;min-height:0}
.h3t-root[data-view="edit"] .h3t-screen{height:auto;flex:1 1 auto;min-height:0}
.h3t-root[data-view="settings"] .h3t-write-pane,
.h3t-root[data-view="settings"] .h3t-generate-view{display:none}
.h3t-root[data-view="references"] .h3t-write-pane,
.h3t-root[data-view="references"] .h3t-generate-view,
.h3t-root[data-view="storyboards"] .h3t-write-pane,
.h3t-root[data-view="storyboards"] .h3t-generate-view,
.h3t-root[data-view="blocking"] .h3t-write-pane,
.h3t-root[data-view="blocking"] .h3t-generate-view,
.h3t-root[data-view="shots"] .h3t-write-pane,
.h3t-root[data-view="shots"] .h3t-generate-view{display:none}
.h3t-root[data-view="references"] .h3t-tabs,
.h3t-root[data-view="storyboards"] .h3t-tabs,
.h3t-root[data-view="blocking"] .h3t-tabs,
.h3t-root[data-view="shots"] .h3t-tabs{display:none}
.h3t-write-pane{flex:2 1 0;min-height:0;display:flex;flex-direction:column;gap:8px;overflow:auto;padding:2px}
.h3t-write-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(250px,100%),1fr));gap:10px;align-items:start;flex:0 0 auto}
.h3t-write-card{display:flex;flex-direction:column;gap:6px;background:#171b21;border:1px solid #2a3240;border-radius:6px;padding:8px 9px;min-width:0;min-height:0;flex:0 0 auto}
.h3t-write-card>b{color:#dbe3ee;font-size:11.5px;font-weight:600}
.h3t-write-list{display:flex;flex-direction:column;gap:5px;flex:0 0 auto}
.h3t-write-entry{display:flex;flex-direction:column;gap:5px;border:1px solid #242c38;border-radius:5px;padding:6px;background:#141920;flex:0 0 auto}
.h3t-write-entry[data-conflict="1"]{border-color:#7d5a2b}
.h3t-write-entry-note{display:none;color:#e0a86a;font-size:10px;line-height:1.3}
.h3t-write-entry-row{display:flex;gap:5px;align-items:center;min-width:0}
.h3t-write-entry-row>button{flex:0 0 auto}
.h3t-write-entry .h3t-input,.h3t-write-entry .h3t-select{flex:1 1 auto;min-width:0}
.h3t-write-entry .h3t-input.h3t-name{flex:0 0 34%}
.h3t-write-entry .h3t-input.h3t-custom-name{flex:1 1 auto;min-width:0}
.h3t-write-entry button{background:#232933;border:1px solid #333c4a;color:#cfd6e2;border-radius:4px;padding:3px 6px;font:500 10.5px/1 inherit;cursor:pointer;white-space:nowrap}
.h3t-write-entry button:hover{background:#2b3340;border-color:#465366}
.h3t-write-craft{display:flex;flex-direction:column;gap:4px;padding-left:6px;border-left:2px solid #2c3543}
.h3t-write-craft label{display:flex;gap:6px;align-items:center;font-size:10px;color:#9aa6b6}
.h3t-write-craft label span{flex:1 1 auto;min-width:0}
.h3t-write-craft .h3t-input,.h3t-write-craft .h3t-select{flex:0 0 58%;min-width:0}
.h3t-lora-list{display:flex;flex-direction:column;gap:5px}
.h3t-lora-row{display:flex;gap:6px;align-items:center}
.h3t-lora-row .h3t-select{flex:1 1 auto;min-width:0}
.h3t-lora-row .h3t-input{flex:0 0 72px}
.h3t-lora-row button{background:#232933;border:1px solid #333c4a;color:#cfd6e2;border-radius:4px;padding:3px 7px;font:500 10.5px/1 inherit;cursor:pointer}
.h3t-lora-row button:hover{background:#2b3340;border-color:#465366}
.h3t-lora-add{background:#243040;border:1px solid #3c5573;color:#dce7f6;border-radius:5px;padding:4px 8px;font:500 10.5px/1 inherit;cursor:pointer;align-self:flex-start}
.h3t-lora-add:hover{background:#2c3d52;border-color:#54739a}
.h3t-write-preview{background:#303030;border:1px solid #232b36;border-radius:6px;padding:6px;flex:1 1 auto;min-height:120px;overflow:auto}
.h3t-panes{flex:1 1 auto;min-height:0;overflow:auto;padding:4px 2px 8px}
.h3t-pane{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:8px 18px;align-content:start}
.h3t-pane[data-tab="blocking"]{display:flex;flex-direction:column;gap:8px;min-height:0;padding:0;box-sizing:border-box}
.h3t-coming-soon{color:#8f9fb5;font:600 18px/1.2 system-ui,sans-serif;letter-spacing:.04em}
.h3t-blocking-head{display:flex;align-items:center;gap:10px;flex:0 0 auto;background:#18202a;border:1px solid #2b3542;border-radius:6px;padding:7px 9px;flex-wrap:wrap}
.h3t-blocking-host{flex:1 1 auto;min-height:0;display:flex;flex-direction:column;gap:6px}
.h3t-blocking-regen{white-space:nowrap}
.h3t-blocking{display:flex;flex-direction:column;gap:6px;flex:1 1 auto;min-height:0;width:100%}
.h3t-blocking-stage{position:relative;flex:1 1 auto;min-height:300px;background:#0d1017;border:1px solid #2b3245;border-radius:6px;overflow:hidden}
.h3t-blocking-stage canvas{display:block;width:100%;height:100%;outline:none}
.h3t-blocking-label{position:absolute;padding:2px 7px;background:rgba(15,23,42,.82);border:1px solid rgba(100,116,139,.45);border-radius:3px;color:#f8fafc;font:700 10.5px/1.3 system-ui,sans-serif;letter-spacing:.03em;pointer-events:none;z-index:3}
.h3t-blocking-label[data-view="camera"]{left:8px;top:7px}
.h3t-blocking-label[data-view="top"]{left:calc(58% + 8px);top:7px}
.h3t-blocking-label[data-view="side"]{left:calc(58% + 8px);top:calc(50% + 7px)}
.h3t-blocking-duration{position:absolute;right:10px;top:8px;padding:2px 7px;border-radius:3px;background:rgba(15,23,42,.82);border:1px solid rgba(100,116,139,.45);color:#cbd5e1;font:600 10.5px/1.3 ui-monospace,SFMono-Regular,Menlo,monospace;z-index:3;pointer-events:none}
.h3t-blocking-stage-hint{position:absolute;left:10px;bottom:8px;color:#94a3b8;font:10.5px/1.3 system-ui,sans-serif;pointer-events:none;z-index:3;text-shadow:0 1px 2px #000}
.h3t-blocking-transport{display:flex;align-items:center;gap:6px;flex:0 0 auto;font:11px/1.3 system-ui,sans-serif;flex-wrap:wrap}
.h3t-blocking-transport button{background:#293246;border:1px solid #3b4761;color:#f1f5f9;border-radius:4px;padding:3px 8px;font:11px/1.3 system-ui,sans-serif;cursor:pointer}
.h3t-blocking-transport button:hover{background:#313c54}
.h3t-blocking-transport button:disabled{opacity:.45;cursor:default}
.h3t-blocking-spacer{flex:1 1 auto}
.h3t-blocking-track{padding:2px 6px;border-radius:3px;background:#1e293b;color:#38bdf8;font:600 10.5px/1.3 system-ui,sans-serif}
.h3t-blocking-time{font:11px/1.3 ui-monospace,SFMono-Regular,Menlo,monospace;color:#cbd5e1;margin-left:auto}
.h3t-blocking-track-wrap{position:relative;height:26px;flex:0 0 auto;background:#0f131d;border:1px solid #2d364d;border-radius:4px;cursor:ew-resize;user-select:none}
.h3t-blocking-fill{position:absolute;left:0;top:0;bottom:0;background:rgba(59,130,246,.16);pointer-events:none}
.h3t-blocking-playhead{position:absolute;top:-2px;bottom:-2px;width:2px;background:#ef4444;pointer-events:none;z-index:4}
.h3t-blocking-keys{position:absolute;inset:0;pointer-events:none}
.h3t-blocking-key{position:absolute;top:5px;width:10px;height:14px;margin-left:-5px;background:#38bdf8;border:1px solid #0b1220;border-radius:2px;pointer-events:auto;cursor:ew-resize;box-shadow:0 0 4px rgba(56,189,248,.55)}
.h3t-blocking-key:hover{background:#7dd3fc}
.h3t-blocking-key[data-locked="1"]{cursor:ew-resize;background:#64748b;box-shadow:none}
/* A clicked key is the key the next edit writes to, so it reads as selected
   even beside the red playhead that snaps onto it. */
.h3t-blocking-key[data-selected="1"]{background:#fbbf24;border-color:#451a03;box-shadow:0 0 6px rgba(251,191,36,.9);z-index:5}
.h3t-blocking-bins{width:100%}
.h3t-blocking-bins .h3t-refs{align-items:start;grid-auto-rows:max-content}
.h3t-blocking-bin[data-clickable="1"]{cursor:pointer}
.h3t-blocking-bin{cursor:pointer;text-align:left}
.h3t-blocking-bin:hover{border-color:#4c6a9e}
.h3t-blocking-bin:focus-visible{outline:2px solid #6fa8ff;outline-offset:1px}
/* The preview keeps its 16:9 frame at every node width: the box is a fixed
   ratio and the image is laid over it, so a resize cannot stretch the bin. */
.h3t-blocking-bin .h3t-ref-thumb{flex:0 0 auto;height:auto;aspect-ratio:16/9}
.h3t-blocking-bin .h3t-ref-thumb img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
.h3t-blocking-badge{position:absolute;left:5px;top:5px;z-index:2;background:rgba(10,12,16,.82);border:1px solid #38414f;border-radius:4px;color:#c3cddd;font-size:9px;padding:1px 5px;text-transform:uppercase;letter-spacing:.04em;pointer-events:none}
.h3t-blocking-retry{position:absolute;right:5px;top:5px;z-index:3;background:rgba(10,12,16,.82);border:1px solid #3f5a7d;border-radius:4px;color:#dbeafe;font:700 11px/1.2 system-ui,sans-serif;padding:1px 6px;cursor:pointer}
.h3t-blocking-retry:hover:not(:disabled){background:#1e2a44;border-color:#6fa8ff;color:#eff6ff}
.h3t-blocking-retry:disabled{opacity:.5;cursor:default}
.h3t-blocking-retry-detail{margin-left:0}
.h3t-blocking-bin-line{display:block;color:#8f9fb5;font-size:10.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:2px}
/* The label gets its own line so the whole shot number shows, whatever the
   heading's length. */
.h3t-blocking-bin .h3t-ref-meta{flex-direction:column;align-items:flex-start;gap:0}
.h3t-blocking-bin .h3t-ref-meta b{flex:0 0 auto;max-width:100%}
.h3t-blocking-detail-head{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;flex:0 0 auto;padding:0 2px 6px;border-bottom:1px solid #262d38}
.h3t-blocking-back{background:#232933;border:1px solid #333c4a;color:#cfd6e2;border-radius:5px;padding:4px 9px;font:600 10.5px/1.2 inherit;cursor:pointer;white-space:nowrap}
.h3t-blocking-back:hover{background:#2b3340;border-color:#465366}
.h3t-blocking-detail-title{color:#dfe7f3;font-size:12px}
.h3t-blocking-detail-meta{color:#8f9fb5;font-size:10.5px}
.h3t-blocking-detail-hint{color:#64748b;font-size:9.5px;margin-left:auto}
.h3t-blocking-detail{display:flex;flex:1 1 auto;min-height:0;width:100%}
.h3t-blocking-detail .h3t-blocking-stage{min-height:180px;max-height:min(42vh,360px)}
.h3t-blocking-detail .h3t-blocking-inspector{padding-right:2px}
.h3t-blocking-inspector{display:flex;flex-direction:column;gap:5px;flex:0 0 auto}
.h3t-blocking-row{display:flex;align-items:center;gap:5px;flex-wrap:wrap;font:10.5px/1.3 system-ui,sans-serif;color:#94a3b8}
.h3t-blocking-prop{color:#cbd5e1;font-size:10.5px;max-width:170px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.h3t-blocking-row>b{color:#dbe3ee;font-weight:600}
.h3t-blocking-field{display:inline-flex;align-items:center;gap:3px;color:#94a3b8;flex:0 0 auto}
.h3t-blocking-field input,.h3t-blocking-row input[type="number"],.h3t-blocking-row input[type="text"],.h3t-blocking-row select{background:#0b0e16;color:#f1f5f9;border:1px solid #334155;border-radius:3px;padding:2px 5px;font:10.5px/1.3 ui-monospace,SFMono-Regular,Menlo,monospace;box-sizing:border-box}
.h3t-blocking-row input[type="number"]{width:58px}
.h3t-blocking-name{width:104px}
.h3t-blocking-color{width:24px;height:21px;padding:0;border:1px solid #475569;border-radius:3px;background:transparent;cursor:pointer}
.h3t-blocking-del{background:#991b1b;color:#fecaca;border:1px solid #b91c1c;border-radius:3px;padding:2px 6px;font:10.5px/1.3 system-ui,sans-serif;cursor:pointer}
.h3t-blocking-add{background:#1e3a2f;color:#bbf7d0;border:1px solid #2f6b4d;border-radius:3px;padding:2px 8px;font:10.5px/1.3 system-ui,sans-serif;cursor:pointer}
.h3t-blocking-add:hover:not(:disabled){background:#24523f;border-color:#3f8f67;color:#dcfce7}
.h3t-blocking-mesh-import{background:#1e2a44;color:#bfdbfe;border:1px solid #2f4f7f;border-radius:3px;padding:2px 8px;font:10.5px/1.3 system-ui,sans-serif;cursor:pointer}
.h3t-blocking-mesh-import:hover:not(:disabled){background:#26375a;border-color:#3f6da8;color:#dbeafe}
.h3t-blocking-mesh{flex:1 1 auto}
.h3t-blocking-mesh input{width:100%;min-width:120px}
.h3t-blocking-note{color:#64748b;font:10px/1.3 system-ui,sans-serif}
.h3t-blocking-backdrop .h3t-blocking-note{flex:1 1 100%}
.h3t-blocking-description{display:flex;flex-direction:column;gap:2px;border-top:1px solid #262d38;padding-top:5px;margin-top:1px}
.h3t-blocking-description>b{color:#94a3b8;font:600 9.5px/1.3 system-ui,sans-serif;text-transform:uppercase;letter-spacing:.05em}
.h3t-blocking-description>p{margin:0;color:#c3cddd;font:11px/1.45 system-ui,sans-serif;white-space:pre-wrap}
.h3t-blocking-empty{color:#8f9fb5;font:11.5px/1.4 system-ui,sans-serif;padding:14px}
.h3t-row{display:flex;flex-direction:column;gap:3px;min-width:0;flex:0 0 auto}
.h3t-row.wide{grid-column:1/-1}
.h3t-label{color:#9aa5b6;font-size:11px}
.h3t-input,.h3t-select,.h3t-text{background:#1b2028;border:1px solid #2e3644;border-radius:5px;color:#e4e9f1;padding:5px 7px;font:12px/1.3 system-ui,sans-serif;min-width:0;box-sizing:border-box;width:100%}
.h3t-input:focus,.h3t-select:focus,.h3t-text:focus{outline:none;border-color:#4c6a9e}
.h3t-text{resize:vertical;min-height:120px;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
.h3t-row>.h3t-input,.h3t-row>.h3t-select,.h3t-write-list>.h3t-input,.h3t-write-list>.h3t-select{flex:0 0 auto;min-height:26px}
.h3t-row>.h3t-text,.h3t-write-list>.h3t-text{flex:0 0 auto}
.h3t-row.wide .h3t-text{min-height:170px}
.h3t-write-card>.h3t-card-head{display:flex;align-items:center;gap:6px;background:none;border:none;color:#dbe3ee;font:600 11.5px/1.2 inherit;cursor:pointer;padding:0;text-align:left}
/* Only the cards makeCollapsible() wraps fold away; every other Write card
   (cast editors, Writer, Live preview, the Models cards) has no head and must
   keep its body, or it collapses to an empty bordered box. */
.h3t-write-card.h3t-collapsible:not(.open)>.h3t-card-head{color:#98a6ba}
.h3t-write-card.h3t-collapsible:not(.open)>:not(.h3t-card-head){display:none}
.h3t-script-text{min-height:340px}
.h3t-row.wide .h3t-script-text{min-height:340px}
.h3t-write-chips{display:flex;flex-wrap:wrap;gap:4px}
.h3t-chip{background:#243040;border:1px solid #3c5573;color:#dce7f6;border-radius:12px;padding:3px 8px;font:500 10px/1.2 inherit;cursor:pointer}
.h3t-chip:hover{background:#2c3d52}
.h3t-select{cursor:pointer}
.h3t-check{width:16px;height:16px;accent-color:#6f8fd8;margin:2px 0}
.h3t-generate{grid-column:1/-1;display:flex;align-items:center;gap:10px;flex-wrap:wrap;background:#18202a;border:1px solid #2b3542;border-radius:6px;padding:7px 9px;flex:0 0 auto}
.h3t-gen-btn{background:#2a3a50;border:1px solid #4b6488;color:#e7eef9;border-radius:5px;padding:6px 12px;font:600 11.5px/1 inherit;cursor:pointer}
.h3t-gen-btn:hover:not(:disabled){background:#344a67;border-color:#6f8fd8}
.h3t-gen-btn:disabled{opacity:.5;cursor:default}
.h3t-gen-reset{background:#3a2630;border:1px solid #7d4a58;color:#f2dbe1;border-radius:5px;padding:6px 12px;font:600 11.5px/1 inherit;cursor:pointer}
.h3t-gen-reset:hover:not(:disabled){background:#4d303c;border-color:#b06a7d}
.h3t-gen-reset:disabled{opacity:.5;cursor:default}
.h3t-gen-status{color:#8492a5;font-size:10.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.h3t-audio-drive{display:flex;align-items:center;gap:6px;color:#c1cbd9;font-size:11px;white-space:nowrap}
.h3t-audio-drive input{accent-color:#6f8fd8;margin:0}
.h3t-audio-drive select{background:#1b2028;border:1px solid #2e3644;border-radius:4px;color:#e4e9f1;padding:3px 5px;font:10.5px/1.2 system-ui,sans-serif;min-width:0}
.h3t-source-row{display:flex;align-items:stretch;gap:5px;min-width:0}
.h3t-source-row .h3t-select{flex:1 1 auto;min-width:0}
.h3t-source-upload{flex:0 0 auto;width:28px;min-height:26px;padding:0;border:1px solid #3b4657;border-radius:4px;background:#1b232e;color:#cfd6e2;font-size:13px;line-height:1;cursor:pointer}
.h3t-source-upload:hover{background:#2a3a55;border-color:#5877a8;color:#fff}
.h3t-source-upload:disabled{opacity:.4;cursor:default}
.h3t-voice{display:flex;flex-direction:column;gap:4px;padding:6px 0 7px;background:#171c23;border-top:1px solid #28313d;cursor:default}
.h3t-prop-standin{display:flex;align-items:center;gap:6px;padding:0 8px 7px;background:#171c23;cursor:default}
.h3t-prop-standin-label{flex:0 0 auto;color:#8f9fb5;font-size:9.5px;text-transform:uppercase;letter-spacing:.05em}
.h3t-prop-standin select{flex:1 1 auto;min-width:0;background:#1b2028;border:1px solid #2e3644;border-radius:4px;color:#e4e9f1;padding:3px 5px;font:10.5px/1.2 system-ui,sans-serif}
/* No horizontal padding: the selector's 100% is the thumbnail's width. */
.h3t-voice select{background:#1b2028;border:1px solid #2e3644;border-radius:4px;color:#e4e9f1;padding:3px 5px;font:10.5px/1.2 system-ui,sans-serif;min-width:0;width:100%;box-sizing:border-box}
.h3t-voice-status{display:flex;align-items:center;justify-content:space-between;gap:6px;min-height:22px;padding:0 8px}
.h3t-voice-hint{color:#7d8a9c;font-size:9.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.h3t-voice-actions{display:flex;align-items:center;justify-content:flex-end;flex:0 0 auto}
.h3t-voice-regen{background:#283646;border:1px solid #43566e;color:#cfdff2;border-radius:4px;padding:3px 6px;font:11px/1 system-ui,sans-serif;cursor:pointer}
.h3t-voice-regen:hover:not(:disabled){background:#354a60;border-color:#6f8fd8}
.h3t-voice-regen:disabled{opacity:.35;cursor:default}
.h3t-voice-audio{width:calc(100% - 16px);height:24px;box-sizing:border-box;margin:0 8px 1px;display:block;background:#0f1319;border-radius:4px}
.h3t-section{grid-column:1/-1;color:#aab6c8;font-size:10.5px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;border-bottom:1px solid #29313d;padding:6px 0 4px;margin-top:2px}
.h3t-shots{grid-column:1/-1;display:flex;flex-direction:column;gap:5px}
.h3t-shot{display:flex;gap:6px;align-items:stretch;text-align:left;background:#1a1f27;border:1px solid #2b3340;border-radius:6px;color:#cfd6e2;padding:7px 9px;width:100%;box-sizing:border-box}
.h3t-shot:hover{border-color:#3d4a5d;background:#1e242e}
.h3t-shot[data-selected="1"]{border-color:#6f8fd8;background:#1f2835}
.h3t-shot-select{display:flex;gap:10px;align-items:flex-start;text-align:left;background:transparent;border:0;color:inherit;padding:0;cursor:pointer;font:inherit;flex:1 1 auto;min-width:0}
.h3t-shot-controls{display:flex;flex-direction:column;gap:3px;align-self:center;flex:0 0 auto;width:112px}
.h3t-shot-seed{width:100%;box-sizing:border-box;background:#161b22;border:1px solid #334052;border-radius:4px;color:#b8c4d4;font:10px/1.2 ui-monospace,monospace;padding:3px 4px;outline:none}
.h3t-shot-seed:focus{border-color:#6f8fd8}
.h3t-shot-tracks{display:flex;gap:3px}
.h3t-shot-tracks select{flex:1 1 0;min-width:0;background:#161b22;border:1px solid #334052;border-radius:4px;color:#b8c4d4;font:10px/1.2 ui-monospace,monospace;padding:3px 2px;outline:none}
.h3t-shot-tracks select:focus{border-color:#6f8fd8}
.h3t-shot-buttons{display:flex;gap:3px}
.h3t-shot-rerender,.h3t-shot-reseed{flex:1 1 auto;height:24px;border-radius:4px;border:1px solid #334052;background:#202834;color:#9fb1c8;cursor:pointer;font-size:12px;line-height:1;padding:0}
.h3t-shot-reseed{font-size:9.5px;white-space:nowrap}
.h3t-shot-rerender:hover,.h3t-shot-reseed:hover{border-color:#6f8fd8;color:#dce8fa}
.h3t-shot-rerender:disabled,.h3t-shot-reseed:disabled{opacity:.45;cursor:default}
.h3t-shot-delete{border-color:#5a3338;background:#2a1c1f;color:#e6b8bd}
.h3t-shot-delete:hover:not(:disabled){border-color:#b05a66;color:#ffd7dc}
.h3t-shot-upscale{border-color:#355b48;background:#1b2b23;color:#b9e8ce}
.h3t-shot-upscale:hover:not(:disabled){border-color:#4f9a6e;color:#e1fff0}
.h3t-shot-dlss{border-color:#3d4f78;background:#1c2434;color:#c3d4f4}
.h3t-shot-dlss:hover:not(:disabled){border-color:#6f8fd8;color:#e8f0ff}
.h3t-shot-face{border-color:#5a4a2a;background:#2a2418;color:#f0d9a8}
.h3t-shot-face:hover:not(:disabled){border-color:#8a6a35;color:#fff2d6}
.h3t-shot-apply{flex:1 1 auto;height:24px;border-radius:4px;border:1px solid #6b5a2f;background:#2d2a1f;color:#e8dcbc;cursor:pointer;font:600 9.5px/1 system-ui,sans-serif;padding:0 4px;white-space:nowrap}
.h3t-shot-apply:hover:not(:disabled){border-color:#c9a24a;color:#fff2d0}
.h3t-shot-apply:disabled{opacity:.45;cursor:default}
.h3t-inspector-seed{display:grid;grid-template-columns:62px minmax(0,1fr);gap:6px;align-items:center}
.h3t-inspector-seed label{color:#a4b0c2;font-size:10px;white-space:nowrap}
.h3t-shot-idx{color:#6f8fd8;font-weight:700;font-variant-numeric:tabular-nums;min-width:22px}
.h3t-shot-main{display:flex;flex-direction:column;gap:2px;min-width:0;flex:1 1 auto}
.h3t-shot-main b{font-weight:600;font-size:12px}
.h3t-shot-main small{color:#8f99a9;font-size:10.5px}
.h3t-shot-setup{color:#e3e9f2;font-size:11px;font-weight:600;letter-spacing:.02em;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.h3t-shot-main em{color:#7d8797;font-size:10.5px;font-style:normal;overflow:hidden;text-overflow:ellipsis;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical}
.h3t-shot-desc{position:relative;display:flex;flex-direction:column;gap:3px;padding-right:46px;min-height:14px}
.h3t-shot-more{position:absolute;right:0;bottom:0;background:#232933;border:1px solid #333c4a;border-radius:4px;color:#9fb1c8;cursor:pointer;font:600 9.5px/1 inherit;padding:3px 6px}
.h3t-shot-more:hover{border-color:#6f8fd8;color:#dce8fa}
.h3t-shot-desc-head{color:#8f99a9;font-size:9px;font-weight:700;letter-spacing:.07em;text-transform:uppercase;margin-top:3px}
.h3t-shot-desc-text{margin:0;color:#c3ccd9;font-size:10.5px;line-height:1.45;white-space:pre-wrap;overflow-wrap:anywhere;user-select:text}
.h3t-shot-desc-text.h3t-shot-beats{color:#a7b4c6}
.h3t-shot-desc-text.h3t-shot-conditioning{color:#b7c7dd;font-family:ui-monospace,monospace;font-size:9.5px;line-height:1.4}
.h3t-shot-desc-note{color:#6f7c8f;font-size:9px;line-height:1.4}
.h3t-shot-edited{align-self:flex-start;color:#9fe0b0;background:#1b2b21;border:1px solid #3b6b4d;border-radius:8px;padding:0 6px;font-size:9px;line-height:1.5;letter-spacing:.04em;text-transform:uppercase}
.h3t-empty{color:#7d8797;padding:18px;text-align:center;grid-column:1/-1}
.h3t-shots-head{grid-column:1/-1;display:flex;align-items:center;justify-content:space-between;gap:8px;padding:2px 0}
.h3t-shots-title{color:#c9d5e5;font:700 11px/1.2 inherit;letter-spacing:.06em;text-transform:uppercase}
.h3t-shots-prompts{flex:0 0 auto;background:#202834;border:1px solid #334052;border-radius:5px;color:#9fb1c8;padding:6px 10px;font:600 10.5px/1 inherit;cursor:pointer;white-space:nowrap}
.h3t-shots-prompts:hover:not(:disabled){border-color:#6f8fd8;color:#dce8fa}
.h3t-shots-prompts:disabled{opacity:.45;cursor:default}
.h3t-refs{grid-column:1/-1;display:grid;grid-template-columns:repeat(auto-fill,minmax(min(170px,100%),1fr));gap:10px;min-width:0}
.h3t-ref-group{grid-column:1/-1;display:flex;flex-direction:column;gap:7px;min-width:0}
.h3t-ref-head{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;padding:1px 1px 0}
.h3t-ref-head b{color:#c9d5e5;font:700 11px/1.2 inherit;letter-spacing:.06em;text-transform:uppercase}
.h3t-ref{position:relative;display:flex;flex-direction:column;min-width:0;background:#1a1f27;border:1px solid #2b3340;border-radius:7px;overflow:hidden;cursor:default}
.h3t-ref[data-clickable="1"]{cursor:zoom-in}
.h3t-ref[data-clickable="1"]:hover{border-color:#4c6a9e}
.h3t-ref-thumb{position:relative;display:flex;align-items:center;justify-content:center;aspect-ratio:16/9;min-height:0;background:#0c0e12;overflow:hidden}
.h3t-ref-thumb img,.h3t-ref-thumb video{width:100%;height:100%;object-fit:contain;display:block}
.h3t-ref-placeholder{display:flex;align-items:center;justify-content:center;width:100%;height:100%;background:repeating-linear-gradient(135deg,#11161d,#11161d 8px,#141a22 8px,#141a22 16px);box-sizing:border-box}
.h3t-ref-placeholder span{border:1px dashed #3a4657;border-radius:4px;color:#748196;background:#10141a;padding:3px 8px;font-size:9.5px;letter-spacing:.03em}
.h3t-ref-upload{position:absolute;right:5px;top:5px;z-index:3;width:22px;height:22px;padding:0;border:1px solid #3b4657;border-radius:4px;background:rgba(10,13,18,.86);color:#cfd6e2;font-size:12px;line-height:20px;cursor:pointer;opacity:.9}
.h3t-ref-upload:hover{background:#2a3a55;border-color:#5877a8;color:#fff;opacity:1}
.h3t-ref-upload:disabled{opacity:.4;cursor:default}
.h3t-ref-thumb.has-upload .h3t-ref-regen{right:32px}
.h3t-ref-play{position:absolute;left:5px;bottom:4px;color:#e8eef8;font-size:10px;text-shadow:0 1px 3px #000}
.h3t-ref-badge{position:absolute;right:6px;bottom:6px;background:rgba(10,12,16,.82);border:1px solid #38414f;border-radius:4px;color:#c3cddd;font-size:9.5px;padding:1px 5px}
.h3t-ref-regen{position:absolute;right:5px;top:5px;z-index:2;width:22px;height:22px;padding:0;border:1px solid #3b4657;border-radius:4px;background:rgba(10,13,18,.86);color:#cfd6e2;font-size:12px;line-height:20px;cursor:pointer;opacity:.9}
.h3t-ref-regen:hover{background:#2a3a55;border-color:#5877a8;color:#fff;opacity:1}
.h3t-ref-regen:disabled{opacity:.4;cursor:default}
.h3t-ref-meta{display:flex;align-items:center;gap:6px;min-width:0;padding:6px 8px}
.h3t-ref-room-views{display:flex;flex-direction:column;gap:3px;padding:0 8px 7px}
.h3t-ref-room-views span{color:#9aa3b2;font-size:10px;text-transform:uppercase;letter-spacing:.04em}
.h3t-ref-room-views img{display:block;width:100%;border-radius:5px;border:1px solid #252a33;background:#0c0e12}
.h3t-ref-meta b{flex:1 1 auto;min-width:0;display:block;color:#d7dbe3;font-size:11.5px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h3t-ref-edit{flex:0 0 auto;width:22px;height:22px;padding:0;border:1px solid #3b4657;border-radius:4px;background:#232933;color:#cfd6e2;font-size:12px;line-height:20px;cursor:pointer}
.h3t-ref-edit:hover{background:#2a3a55;border-color:#5877a8;color:#fff}
.h3t-ref-edit:disabled{opacity:.4;cursor:default}
.h3t-ref-revert{flex:0 0 auto;width:22px;height:22px;padding:0;border:1px solid #5a4a2b;border-radius:4px;background:#2a2416;color:#e0c88a;font-size:13px;line-height:20px;cursor:pointer}
.h3t-ref-revert:hover{background:#3a3120;border-color:#8a7440;color:#fff3cf}
.h3t-ref-revert:disabled{opacity:.4;cursor:default}
.h3t-asset-progress{position:absolute;left:0;right:0;bottom:0;z-index:4;display:flex;align-items:center;gap:6px;padding:4px 6px;background:linear-gradient(180deg,rgba(8,10,14,0),rgba(8,10,14,.88));box-sizing:border-box;pointer-events:none}
.h3t-asset-progress-track{position:relative;flex:1 1 auto;height:4px;border-radius:2px;background:rgba(255,255,255,.18);overflow:hidden}
.h3t-asset-progress-fill{display:block;width:0;height:100%;border-radius:2px;background:#6fa8ff;transition:width .18s linear}
.h3t-asset-progress-label{flex:0 0 auto;color:#dfe7f3;font-size:9.5px;font-variant-numeric:tabular-nums;text-shadow:0 1px 2px #000}
.h3t-asset-progress[data-indeterminate="1"] .h3t-asset-progress-fill{width:35%!important;animation:h3t-asset-progress-sweep 1.1s ease-in-out infinite}
@keyframes h3t-asset-progress-sweep{from{margin-left:-35%}to{margin-left:100%}}
.h3t-ref-empty{grid-column:1/-1;color:#7f8b9d;font-size:11px;padding:10px 2px}
.h3t-ref-notice{grid-column:1/-1;display:flex;align-items:center;gap:10px;margin:0 0 8px;padding:9px 11px;border:1px solid #55411f;border-radius:8px;background:#2a2114;color:#e8d9b5;box-sizing:border-box}
.h3t-ref-notice-text{flex:1 1 auto;font-size:11px;line-height:1.45}
.h3t-lightbox{position:absolute;inset:0;z-index:50;display:none;align-items:center;justify-content:center;flex-direction:column;gap:10px;background:rgba(6,8,11,.94);padding:24px;box-sizing:border-box}
.h3t-lightbox[data-open="1"]{display:flex}
.h3t-lightbox img,.h3t-lightbox video{max-width:100%;max-height:calc(100% - 40px);object-fit:contain;border:1px solid #2f3846;border-radius:6px;background:#000}
.h3t-lightbox figcaption{color:#aab6c8;font-size:11px}
.h3t-lightbox-close{position:absolute;right:12px;top:10px;background:#232933;border:1px solid #333c4a;border-radius:5px;color:#cfd6e2;font-size:12px;padding:4px 9px;cursor:pointer}
.h3t-lightbox-hint{color:#66707f;font-size:10px}
`;

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const round3 = (value) => Math.round(Number(value) * 1000) / 1000;
const widget = (node, name) => node.widgets?.find((item) => item.name === name);
const isTimelineNode = (node) => node?.comfyClass === NODE_TYPE || node?.type === NODE_TYPE;
const nodeById = (id) => app.graph?._nodes_by_id?.[String(id)]
  || app.graph?._nodes_by_id?.[Number(id)]
  || app.graph?.getNodeById?.(Number(id));

function ensureStyle() {
  if (document.getElementById("h3t-style")) return;
  const style = document.createElement("style");
  style.id = "h3t-style";
  style.textContent = CSS;
  document.head.appendChild(style);
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function prettyName(name) {
  return String(name || "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

// Base render size for an aspect label and megapixel budget, matching
// nodes_film.aspect_megapixel_size: 1 MP is 1,000,000 pixels and both sides
// snap to the H3 32 px grid.
function aspectMegapixelSize(aspectRatio, megapixels, multiple = 32) {
  const match = /^\s*(\d+)\s*:\s*(\d+)/.exec(String(aspectRatio || ""));
  const ratioW = match ? Number(match[1]) : 16;
  const ratioH = match ? Number(match[2]) : 9;
  const area = Math.max(Number(megapixels) || 0, 1e-3) * 1000000.0;
  const height = Math.max(
    multiple,
    Math.round(Math.sqrt(area * ratioH / ratioW) / multiple) * multiple,
  );
  const width = Math.max(
    multiple,
    Math.round(height * (ratioW / ratioH) / multiple) * multiple,
  );
  return [width, height];
}

// H3 Image's Resolution Fix size: 1 MP is 1024x1024 pixels and both sides snap
// to the H3 32 px grid, matching nodes_film_auteur_studio._resolution_fix_size.
function imageResolutionFixSize(aspectRatio, megapixels, multiple = 32) {
  const match = /^\s*(\d+)\s*:\s*(\d+)/.exec(String(aspectRatio || ""));
  const ratioW = match ? Number(match[1]) : 21;
  const ratioH = match ? Number(match[2]) : 9;
  const totalPixels = Math.max(Number(megapixels) || 0, 0.05) * 1024 * 1024;
  const scale = Math.sqrt(totalPixels / (ratioW * ratioH));
  const width = Math.max(multiple, Math.round(ratioW * scale / multiple) * multiple);
  const height = Math.max(multiple, Math.round(ratioH * scale / multiple) * multiple);
  return [width, height];
}

// Upscale target size for a megapixel budget, matching
// nodes_film.scale_to_megapixel_target: search the grid-aligned heights around
// the source aspect and pick the one with the least aspect and area error.
function scaleToMegapixelTarget(width, height, megapixels, multiple = 32) {
  const sourceW = Math.max(0, Number(width) || 0);
  const sourceH = Math.max(0, Number(height) || 0);
  if (sourceW <= 0 || sourceH <= 0) return [0, 0];
  const budget = Math.max(Number(megapixels) || 0, 1e-4) * 1000000.0;
  const sourceAspect = sourceW / sourceH;
  const scale = Math.max(Math.sqrt(budget / (sourceW * sourceH)), 1.0);
  const minW = Math.ceil(sourceW / multiple) * multiple;
  const minH = Math.ceil(sourceH / multiple) * multiple;
  const baseH = Math.max(minH, Math.round(sourceH * scale / multiple) * multiple);
  let best = null;
  for (let step = -6; step <= 6; step += 1) {
    const targetH = baseH + step * multiple;
    if (targetH < minH) continue;
    const targetW = Math.max(
      minW,
      Math.round(sourceAspect * targetH / multiple) * multiple,
    );
    if (targetW <= 0) continue;
    const aspectErr = Math.abs(targetW / targetH - sourceAspect) / sourceAspect;
    const areaErr = Math.abs(targetW * targetH - budget) / budget;
    const score = areaErr + 3.0 * aspectErr;
    if (best === null || score < best[0]) best = [score, targetW, targetH];
  }
  if (best === null) return [minW, minH];
  return [best[1], best[2]];
}

function formatMegapixelAmount(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return String(value ?? "");
  return String(Math.round(number * 1000) / 1000);
}

function dlssUpscaleFactor(label) {
  const match = /^\s*(\d+(?:\.\d+)?)/.exec(String(label || ""));
  if (!match) return 1;
  const factor = Number(match[1]);
  return Number.isFinite(factor) && factor > 0 ? factor : 1;
}

function controlBaseLabel(widgetItem) {
  return widgetItem?.label && widgetItem.label !== widgetItem.name
    ? widgetItem.label
    : (LABELS[widgetItem?.name] || prettyName(widgetItem?.name));
}

function controlWidgetValue(node, name, fallback = "") {
  const value = widget(node, name)?.value;
  return value === undefined || value === null || value === "" ? fallback : value;
}

// Appended resolution hints for the two megapixel fields and the DLSS size
// field. They follow the current aspect, megapixels, upscale mode and DLSS
// factor, so the label and the render calculate the same size.
function controlLabelText(node, widgetItem) {
  const base = controlBaseLabel(widgetItem);
  const name = widgetItem?.name;
  if (name === "image_megapixels") {
    const imageAspect = String(controlWidgetValue(
      node, "image_aspect_ratio", "21:9 (Ultrawide)",
    ));
    const imageMegapixels = Number(controlWidgetValue(node, "image_megapixels", 48.0)) || 48.0;
    const [width, height] = imageResolutionFixSize(imageAspect, imageMegapixels);
    return `${base} (${width} x ${height})`;
  }
  if (name !== "megapixels" && name !== "scale_to_megapixels" && name !== "upscaling_mode") {
    return base;
  }
  const aspectRatio = String(controlWidgetValue(node, "aspect_ratio", "21:9 (Ultrawide)"));
  const baseMegapixels = Number(controlWidgetValue(node, "megapixels", 0.54)) || 0.54;
  const [baseWidth, baseHeight] = aspectMegapixelSize(aspectRatio, baseMegapixels);
  if (name === "megapixels") return `${base} (${baseWidth} x ${baseHeight})`;
  const scaleMegapixels = Number(controlWidgetValue(node, "scale_to_megapixels", 1.4)) || 1.4;
  const [scaledWidth, scaledHeight] = scaleToMegapixelTarget(
    baseWidth, baseHeight, scaleMegapixels,
  );
  if (name === "scale_to_megapixels") {
    return `${base} (${scaledWidth} x ${scaledHeight})`;
  }
  const upscaleMode = String(controlWidgetValue(node, "upscale_mode", "Latent"))
    .trim().toLowerCase();
  const latentModel = String(controlWidgetValue(node, "latent_upscale_model", "None")).trim();
  const hasLatentModel = latentModel !== "" && latentModel.toLowerCase() !== "none";
  const usesUpscale = upscaleMode === "pixel" || upscaleMode === "both"
    || (upscaleMode === "latent" && hasLatentModel);
  const beforeWidth = usesUpscale ? scaledWidth : baseWidth;
  const beforeHeight = usesUpscale ? scaledHeight : baseHeight;
  const budget = formatMegapixelAmount(usesUpscale ? scaleMegapixels : baseMegapixels);
  const factor = dlssUpscaleFactor(controlWidgetValue(node, "upscaling_mode", ""));
  const afterWidth = Math.round(beforeWidth * factor);
  const afterHeight = Math.round(beforeHeight * factor);
  return `${base} (${budget}mp x ${formatMegapixelAmount(factor)} = ${afterWidth} x ${afterHeight})`;
}

function timecode(seconds) {
  const value = Math.max(0, Number(seconds) || 0);
  const hours = Math.floor(value / 3600);
  const minutes = Math.floor((value % 3600) / 60);
  const rest = value % 60;
  const whole = Math.floor(rest);
  const millis = Math.min(999, Math.round((rest - whole) * 1000));
  const base = `${String(minutes).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${String(millis).padStart(3, "0")}`;
  return hours > 0 ? `${hours}:${base}` : base;
}

// ---------------------------------------------------------------------------
// Plan: the same rules as film_auteur_studio_plan.plan_shots.

function splitSections(text) {
  const raw = String(text ?? "");
  if (!raw.includes("|")) return [raw];
  const sections = raw.split(/\s*\|\s*/).map((section) => section.trim()).filter(Boolean);
  return sections.length ? sections : [raw];
}

function shotLengthNumbers(value) {
  if (value === null || value === undefined || value === "") return null;
  let list = value;
  if (typeof list === "string") {
    const text = list.trim();
    try {
      list = JSON.parse(text);
    } catch {
      list = text.split(/[,\s]+/);
    }
  }
  while (Array.isArray(list) && list.length === 1 && Array.isArray(list[0])) list = list[0];
  if (!Array.isArray(list)) list = [list];
  const numbers = list.map(Number).filter((number) => Number.isFinite(number));
  return numbers.length ? numbers : null;
}

// The screenwriter's last run keeps the shot_lengths it produced, so a film
// whose shot_lengths socket is wired plans with the same durations the server
// renders. A converted widget has no value of its own: the socket is the only
// source then, and the per-shot default must not stand in for it.
function readShotLengths(node) {
  const fromSocket = shotLengthNumbers(socketOutputText(node, "shot_lengths", 5).trim());
  if (fromSocket) return fromSocket;
  const item = widget(node, "shot_lengths");
  if (!item || item.type === "converted-widget") return null;
  return shotLengthNumbers(item.value);
}

// A wired story_length is the film's total runtime: the server splits it evenly
// across the planned shots when no shot_lengths array is connected.
function readStoryLength(node) {
  const raw = socketOutputText(node, "length_seconds", 3).trim();
  if (!raw) return null;
  const value = Number(raw);
  return Number.isFinite(value) && value > 0 ? value : null;
}

// The prompt and the beats are sockets as well as Script-tab widgets, and the
// socket wins on the server whenever it carries text. The writer's last run
// keeps the shot list it produced, so a wired film can plan here too.
function linkedOrigin(node, name) {
  const input = (node?.inputs || []).find((item) => item?.name === name);
  if (!input || input.link == null) return null;
  const graph = node.graph || app.graph;
  const links = graph?.links;
  const link = graph?.getLink?.(input.link)
    || (Array.isArray(links) ? links[input.link] : links?.[input.link]);
  if (!link) return null;
  return graph?.getNodeById?.(link.origin_id)
    || (graph?._nodes || []).find((item) => item?.id === link.origin_id)
    || null;
}

function parseStoredGeneration(raw) {
  if (!raw) return null;
  try {
    const parsed = typeof raw === "string" ? JSON.parse(raw) : raw;
    return Array.isArray(parsed?.outputs) ? parsed.outputs : null;
  } catch (error) {
    return null;
  }
}

// The saved output a socket carries: 0 script, 1 shot_list, 2 story_beats.
function socketOutputText(node, name, index) {
  const origin = linkedOrigin(node, name);
  if (!origin) return "";
  const outputs = parseStoredGeneration(widget(origin, "stored_generation")?.value);
  return outputs ? String(outputs[index] ?? "") : "";
}

// Consecutive planned shots grouped into the scenes they play in. Mirrors
// film_auteur_studio_plan.scene_groups: a new section, another place or a
// deliberate clock jump starts a scene; a shot with no heading stays in its run.
function planSceneGroups(shots) {
  const groups = [];
  let current = [];
  let place = "";
  let section = null;
  for (const shot of shots || []) {
    if (!shot || typeof shot !== "object") continue;
    const ownSection = shot.section;
    const ownPlace = scenePlaceForShot(shot);
    const starts = current.length && (
      ownSection !== section
      || (ownPlace && place && ownPlace !== place)
      || sceneTimeJump(shot)
    );
    if (starts) {
      groups.push(current);
      current = [];
    }
    current.push(shot);
    section = ownSection;
    if (ownPlace) place = ownPlace;
  }
  if (current.length) groups.push(current);
  return groups;
}

// One scene's prompt, merged from its member shot lines: the scene heading
// is stated once, every shot's action follows it, and the definitions, style,
// soundscape and music after the shot lines stay stated once. Mirrors
// film_auteur_studio_plan.scene_prompt, so the writer's scene prompt is the
// same on either side of the queue.
function mergeScenePrompt(prompt, sceneShots) {
  const text = String(prompt ?? "");
  const numbers = [];
  for (const shot of sceneShots || []) {
    const index = Number(shot?.index);
    if (Number.isFinite(index)) numbers.push(Math.trunc(index));
  }
  const unique = [...new Set(numbers)];
  if (unique.length <= 1) return text;
  const integrated = /^[ \t]*integrated_multimodal_description[ \t]*:[ \t]*/im.exec(text);
  if (!integrated) return text;
  const integratedEnd = integrated.index + integrated[0].length;
  const sectionHeader = /^[ \t]*(subject_definitions|summary|retention_analysis|detailed_description|integrated_multimodal_description|overall_soundscape|non_diegetic_music)[ \t]*:/im;
  const tail = sectionHeader.exec(text.slice(integratedEnd));
  const sectionEnd = tail ? integratedEnd + tail.index : text.length;
  const sectionText = text.slice(integratedEnd, sectionEnd);
  const headers = [...sectionText.matchAll(/\[\s*shot\s+(\d+)\s*\]/gi)];
  if (!headers.length) return text;
  const blocks = new Map();
  for (let index = 0; index < headers.length; index += 1) {
    const header = headers[index];
    const stop = index + 1 < headers.length ? headers[index + 1].index : sectionText.length;
    const number = Number(header[1]);
    if (!blocks.has(number)) blocks.set(number, sectionText.slice(header.index, stop).trim());
  }
  let heading = "";
  for (const shot of sceneShots || []) {
    heading = sceneHeadingForShot(shot);
    if (heading) break;
  }
  const actions = [];
  for (const number of unique) {
    const block = blocks.get(number);
    if (!block) continue;
    let body = block.replace(/\[\s*shot\s+\d+\s*\]/i, "").trim();
    // A scene heading is read only at the start of the line, the same rule
    // film_auteur_studio_plan.scene_prompt applies; a heading after "as" is
    // part of the action, not the line's slug.
    const found = SCENE_SLUG.test(body)
      ? { index: 0, text: sceneHeadingAt(body, 0) }
      : null;
    if (found?.text.trim()) {
      const lineHeading = found.text.trim();
      if (lineHeading && (!heading || lineHeading.toLowerCase() === heading.toLowerCase())) {
        if (!heading) heading = lineHeading;
        body = body.slice(found.index + found.text.length).trim();
        if (body.startsWith(".")) body = body.slice(1).trimStart();
      }
    }
    const member = (sceneShots || []).find((shot) => Number(shot?.index) === number);
    const camera = String(member?.camera || "").trim();
    if (camera) {
      // The plan settles every shot's camera; the scene prompt uses that
      // camera, never the writer's pre-plan phrase still in the line.
      const cameraMatch = /^(?<camera>[^.]{1,120}?)\s+as\s+(?<action>.+)$/is.exec(body);
      if (cameraMatch) body = `${camera} as ${cameraMatch.groups.action}`;
    }
    if (body) actions.push(body);
  }
  if (!actions.length) return text;
  const merged = `${heading} ${actions.join(" ")}`.trim();
  const head = text.slice(0, integratedEnd).replace(/\s+$/, "");
  const rest = text.slice(sectionEnd).replace(/^\s+/, "");
  return `${head}\n${merged}${rest ? `\n${rest}` : ""}`.trim();
}

// Scene mode plans one row per scene. The row is the scene's first shot (its
// id, section and opening text) and spans every member's length; the members
// and their cut offsets travel with it, so a render still has every beat line
// without the timeline carrying a placeholder per shot. The row also carries
// the writer's complete scene prompt, merged now rather than at render time.
function collapseScenePlan(shots) {
  const collapsed = [];
  let number = 0;
  for (const group of planSceneGroups(shots)) {
    number += 1;
    const row = { ...group[0], scene_index: number, label: `Scene ${number}` };
    if (group.length > 1) {
      const durations = group.map((shot) =>
        round3(Math.max(0.5, Number(shot.duration) || 0)));
      row.duration = round3(durations.reduce((sum, seconds) => sum + seconds, 0));
      row.scene_shots = group.map((shot, index) => {
        const member = { ...shot, duration: durations[index] };
        // The section's whole text already lives on the scene row; keeping a
        // copy per member would repeat a screenplay section shot by shot.
        delete member.prompt;
        return member;
      });
      if (String(row.prompt ?? "").trim()) {
        row.prompt = mergeScenePrompt(row.prompt, row.scene_shots);
        row.scene_prompt = true;
      }
      row.scene_cuts = [];
      let cut = 0;
      for (const seconds of durations.slice(0, -1)) {
        cut = round3(cut + seconds);
        row.scene_cuts.push(cut);
      }
      row.lengthsExplicit = group.every((shot) => Boolean(shot.lengthsExplicit));
    }
    collapsed.push(row);
  }
  return collapsed;
}

// The writer's recorded scope is the screenplay's own unit. The tab only
// describes what an unrecorded or legacy project plans from, so a stored
// scope always wins over whatever the tab was left on.
function writerShotScope(project) {
  const write = project?.write || {};
  const scope = String(write.shot_scope || "").trim().toLowerCase();
  if (scope === "scene" || scope === "shot") return scope;
  // A scene record written before the scope field still says scene through
  // its per-shot source: the legacy per-shot writer has no such list.
  if (String(write.shot_list_by_shot || "").trim()) return "scene";
  return "";
}

function planShots(node, { fromProject = true, projectOnly = false, lengthByIndex = null } = {}) {
  // The project's locked write record is the screenplay the open film was built
  // from. Re-plan must resize those clips from it: the Script widgets are hidden
  // and no longer carry the writer's shot list, beats or lengths. Plans that ask
  // what the widgets alone describe pass fromProject: false.
  const project = node?._h3t?.project;
  const write = project?.write && typeof project.write === "object" ? project.write : null;
  // A scene-mode writer stores the complete per-scene prompt in shot_list and
  // the per-shot list it planned from beside it; the plan still needs every
  // shot line, so the per-shot record wins here.
  const storedPrompt = fromProject
    ? String(write?.shot_list_by_shot || "").trim()
      || String(write?.shot_list || "").trim()
      || String(project?.prompt || "").trim()
    : "";
  const storedBeats = fromProject
    ? String(write?.story_beats_by_shot || "").trim()
      || String(write?.story_beats || "").trim()
      || String(project?.story_beats || "").trim()
    : "";
  // projectOnly plans the project's own text: an opened project must not be
  // re-planned from whatever a wired writer or the widgets still carry.
  const prompt = (projectOnly ? "" : socketOutputText(node, "prompt", 1).trim())
    || storedPrompt
    || (projectOnly ? "" : String(widget(node, "prompt_text")?.value ?? ""));
  const beatText = (projectOnly ? "" : socketOutputText(node, "story_beats", 2).trim())
    || storedBeats
    || (projectOnly ? "" : String(widget(node, "story_beats_text")?.value ?? ""));
  const lengths = (projectOnly ? null : readShotLengths(node))
    || (fromProject ? shotLengthNumbers(write?.shot_lengths) : null);
  const storyLength = (projectOnly ? null : readStoryLength(node))
    ?? (fromProject && Number(write?.story_length) > 0 ? Number(write.story_length) : null);
  const defaultSeconds = Math.max(0.5, Number(widget(node, "length_seconds")?.value ?? 5) || 5);
  const sections = splitSections(prompt);
  const beatHeaders = [...beatText.matchAll(/\[\s*shot\s+(\d+)\s*\]/gi)].map((match) => Number(match[1]));
  const beatCount = beatHeaders.length ? Math.max(...beatHeaders) : 0;
  // Count first: a wired story_length is split across every planned shot.
  const planWarnings = [];
  const counts = sections.map((section, sectionIndex) => {
    const headers = [...section.matchAll(/\[\s*shot\s+(\d+)\s*\]/gi)];
    // The headers are the shots, whatever numbers they carry: a section split
    // out of a longer film keeps the film's numbering, and reading the gaps as
    // shots would plan empty rows that split the whole section.
    const lineCount = new Set(headers.map((match) => Number(match[1]))).size;
    let count = lineCount;
    const reasons = [];
    if (!headers.length) {
      count = 1;
      if (sections.length === 1) {
        if (beatCount > count) {
          count = beatCount;
          reasons.push("story beats");
        }
        if (lengths && lengths.length > count) {
          count = lengths.length;
          reasons.push("shot lengths");
        }
      }
    }
    if (count > 1 && count > lineCount) {
      // A row with no line of its own would render the whole section again.
      // Keep only the rows that have their own line and report the mismatch;
      // never plan a duplicate of the section.
      const requested = count;
      count = Math.max(1, lineCount);
      const source = reasons.join(" and ") || "the shot list";
      const lines = lineCount
        ? `${lineCount} [Shot N] line${lineCount === 1 ? "" : "s"}`
        : "no [Shot N] lines";
      planWarnings.push(
        `section ${sectionIndex + 1} asks for ${requested} shots from ${source} but has ${lines}; planning ${count} so no row repeats the whole section`,
      );
    }
    return count;
  });
  const totalCount = counts.reduce((total, count) => total + count, 0);
  const perShotLength = storyLength && totalCount ? storyLength / totalCount : null;
  // An opened project can carry its planned lengths only as the shots'
  // durations. They fill positions no explicit writer length covers, by the
  // shot's film-wide index, without overriding the writer.
  const hasPlanLengths = Boolean(lengths) || perShotLength !== null;
  const shots = [];
  let index = 0;
  let lengthIndex = 0;
  sections.forEach((section, sectionIndex) => {
    const count = counts[sectionIndex];
    // The writer's lengths describe the whole film in shot order, including
    // a prompt split into pipe sections. Consume them across the sections
    // instead of giving every section the first length again. Missing entries
    // use the per-shot default; only lengths the plan really has may replace
    // a clip's saved length on an explicit Re-plan.
    let explicit = true;
    let durations;
    if (lengths) {
      durations = lengths.slice(lengthIndex, lengthIndex + count);
      while (durations.length < count) durations.push(defaultSeconds);
      lengthIndex += count;
    } else if (perShotLength !== null) {
      durations = new Array(count).fill(perShotLength);
    } else {
      durations = new Array(count).fill(defaultSeconds);
      explicit = false;
    }
    for (let local = 0; local < count; local += 1) {
      index += 1;
      const savedSeconds = !hasPlanLengths && lengthByIndex
        ? Number(lengthByIndex[index])
        : NaN;
      const seconds = Number.isFinite(savedSeconds) && savedSeconds > 0
        ? savedSeconds
        : (Number(durations[local]) || defaultSeconds);
      shots.push({
        id: `shot_${String(index).padStart(3, "0")}`,
        index,
        section: sectionIndex + 1,
        label: `Shot ${index}`,
        prompt: section.trim(),
        camera_position: "",
        duration: round3(Math.max(0.5, seconds)),
        lengthsExplicit: explicit,
        status: "placeholder",
      });
    }
  });
  // Each planned row carries its own camera phrase and the action it frames, so the Shots list
  // reads the split instead of guessing at camera words.
  for (const shot of shots) {
    const body = shotDescriptionBody(shot.prompt);
    const split = splitShotCamera(shotOwnText(shot, shots));
    shot.camera = split.camera;
    shot.action = split.action;
    if (!shot.camera && shotOwnMarker(body, shotLocalNumber(shot, shots))) {
      // A line that names no camera is planned with the fallback, so it
      // reaches the plan with a framing and the pass can move its neighbour
      // off it. A row with no line of its own keeps none.
      shot.camera = FALLBACK_SHOT_CAMERA;
    }
  }
  varyShotCameras(shots);
  // Scene mode gives each scene one timeline row, before anything renders: the
  // scene block and its internal cuts are the plan, not a result of the first
  // run. Per-shot mode keeps one row per planned shot.
  const scope = (fromProject ? writerShotScope(project) : "")
    || String(widget(node, "shot_scope")?.value || "shot").trim().toLowerCase();
  const planned = scope === "scene" ? collapseScenePlan(shots) : shots;
  if (scope === "scene") {
    // A scene-mode writer stores one complete prompt per scene; use that text
    // as the row's prompt instead of merging the lines a second time. A
    // legacy per-shot writer has one section for the whole film, so its count
    // does not match and the merged fallback above stands.
    const sceneText = fromProject && write?.shot_list_by_shot
      ? String(write?.shot_list || "").trim()
      : "";
    const sceneSections = splitSections(sceneText);
    if (sceneText.trim() && sceneSections.length === planned.length) {
      planned.forEach((row, index) => {
        row.prompt = sceneSections[index];
        row.scene_prompt = true;
      });
    }
  }
  if (planWarnings.length) {
    for (const message of planWarnings) {
      console.warn(`[FilmAuteurStudio] plan: ${message}`);
    }
    planned.planWarnings = planWarnings;
  }
  return planned;
}

function readProject(node) {
  const raw = widget(node, "project_json")?.value;
  if (!raw) return null;
  try {
    const value = JSON.parse(raw);
    return value && typeof value === "object" ? value : null;
  } catch {
    return null;
  }
}

// A workflow must stay small: ComfyUI keeps every workflow draft in the
// browser's storage, and the whole film there can fill it. The workflow keeps
// only a pointer to the project folder; the project file holds the film, its
// assets and its settings. The live widget value stays whole, so a queued
// prompt still sends the full project to the server.
const WORKFLOW_PROJECT_MARKER = "workflow_project";
const WORKFLOW_PROJECT_KEYS = ["project_path", "name"];

function workflowProjectStub(project) {
  const stub = { [WORKFLOW_PROJECT_MARKER]: 1 };
  for (const key of WORKFLOW_PROJECT_KEYS) {
    const value = String(project?.[key] || "").trim();
    if (value) stub[key] = value;
  }
  return stub;
}

function isWorkflowProjectStub(project) {
  return Boolean(project && typeof project === "object"
    && project[WORKFLOW_PROJECT_MARKER]
    && !Array.isArray(project.shots)
    && String(project.project_path || "").trim());
}

// Replace the full project in a serialized node with its folder pointer. Both
// the positional and the named widget registers are written by ComfyUI; a
// stale copy in either one would make the draft large again.
function stubWorkflowProjectValues(node, data) {
  const state = node?._h3t;
  const target = widget(node, "project_json");
  const values = data?.widgets_values;
  if (!state?.loaded || state.fileError || !target) return false;
  if (!String(projectPath(node) || "").trim()) return false;
  if (!Array.isArray(values)) return false;
  const full = target.value;
  if (typeof full !== "string" || !full) return false;
  const stub = JSON.stringify(workflowProjectStub(state.project));
  if (stub.length >= full.length) return false;
  let replaced = false;
  const named = data?.widgets_values_named;
  if (named && named.project_json === full) {
    named.project_json = stub;
    replaced = true;
  }
  let index = values.indexOf(full);
  while (index >= 0) {
    values[index] = stub;
    replaced = true;
    index = values.indexOf(full, index + 1);
  }
  return replaced;
}

const ENTRY_SEPARATOR = "\n\n| \n\n";
const PROMPT_NAME_PREFIXES = [
  "integrated_multimodal_description", "subject_definitions", "summary",
  "retention_analysis", "detailed_description", "overall_soundscape",
  "non_diegetic_music",
];

function listEntries(value) {
  const text = String(value || "").trim();
  if (!text) return [];
  return text.split(ENTRY_SEPARATOR).map((part) => {
    const lines = part.split(/\r?\n/).map((item) => item.trim()).filter(Boolean);
    const first = lines[0] || "";
    const match = first.match(/^\|?\s*(?:Name|Object Name|Location Name)\s*:\s*(.+?)(?:\s+-\s+.*)?$/i);
    if (match) {
      return {
        name: match[1].trim(),
        legacy_name: String(lines[1] || "").replace(/^\|+\s*/, "").trim(),
      };
    }
    return { name: "", legacy_name: first.replace(/^\|+\s*/, "") };
  });
}

function listEntryCount(value) {
  return listEntries(value).length;
}

function traversalContext() {
  return { graph: app.graph, nodeById, widget };
}

function upstreamStoredGeneration(node) {
  return upstreamListWidgetValue(node, "stored_generation", traversalContext());
}

function writerProfileNames(node, widgetName) {
  return readWriterProfileNames(node, widgetName, traversalContext());
}

function savedGenerationOutputs(node) {
  return parseStoredGeneration(upstreamStoredGeneration(node));
}

function looksLikePromptName(name) {
  const text = String(name || "").trim().replace(/^\|+\s*/, "").toLowerCase();
  return PROMPT_NAME_PREFIXES.some((prefix) => text.startsWith(prefix));
}

const REFERENCE_LIST_KEYS = ["character_list", "prop_list", "location_list"];
const REFERENCE_PROFILE_WIDGETS = {
  character_list: "characters_json",
  prop_list: "props_json",
  location_list: "locations_json",
};

// Names and saved prompt keys from the writer's last run.
function savedAssetNameData(node) {
  const outputs = savedGenerationOutputs(node);
  if (!outputs) return null;
  const entries = REFERENCE_LIST_KEYS.map((key, index) => listEntries(outputs[6 + index]));
  const counts = entries.map((list) => list.length);
  const total = counts.reduce((sum, count) => sum + count, 0);
  const assetList = String(outputs[10] || "").split(",").map((name) => name.trim()).filter(Boolean);
  const ordered = assetList.length === total;
  const data = {};
  let offset = 0;
  REFERENCE_LIST_KEYS.forEach((key, index) => {
    const slice = ordered ? assetList.slice(offset, offset + counts[index]) : [];
    data[key] = {
      names: entries[index]
        .map((entry, position) => entry.name || slice[position] || "")
        .filter(Boolean),
      legacy: entries[index].map((entry) => entry.legacy_name || ""),
    };
    offset += counts[index];
  });
  return data;
}

// A saved prompt name only proves the order when it points at its own asset.
function savedNamesMatchAssets(node, key, saved) {
  const assets = node._h3t?.project?.assets?.[key];
  if (!Array.isArray(assets) || !assets.length || assets.length !== saved.legacy.length) return false;
  const owners = new Map();
  saved.legacy.forEach((legacy, index) => {
    for (const form of new Set([legacy, String(legacy).split(" - ")[0].trim()])) {
      if (!form) continue;
      if (!owners.has(form)) owners.set(form, new Set());
      owners.get(form).add(index);
    }
  });
  let aligned = false;
  for (const [index, asset] of assets.entries()) {
    const name = String(asset?.name || "").trim();
    if (!looksLikePromptName(name)) continue;
    const indexes = owners.get(name);
    if (!indexes) continue;
    if (indexes.size !== 1 || !indexes.has(index)) return false;
    aligned = true;
  }
  return aligned;
}

// List names for a reference card, preferring real names over saved prompts.
// A card may check the saved order against its assets before trusting it.
function referenceNames(node, item, { checkAssets = false } = {}) {
  const published = Array.isArray(item.names) ? item.names.filter(Boolean) : [];
  if (published.length && !published.some(looksLikePromptName)) return published;
  // Nothing generated for this project yet: the last run's labels and the
  // writer's profiles describe an older project, so this card stays empty.
  if (!Array.isArray(item.assets) || !item.assets.length) return published;
  const saved = savedAssetNameData(node)?.[item.key];
  let names = saved?.names?.length ? saved.names : null;
  if (checkAssets && saved && !savedNamesMatchAssets(node, item.key, saved)) names = null;
  // A card may only use names it can tie to its assets; profiles are just
  // another positional list and cannot prove which asset they describe.
  if (!names && !checkAssets) names = writerProfileNames(node, REFERENCE_PROFILE_WIDGETS[item.key] || "");
  if (names?.length && (!published.length || names.length === published.length)) return names;
  return published;
}

async function migrateLoadedAssetNames(node) {
  const state = node._h3t;
  if (!state?.project?.assets || state.assetNamesMigrated || state.assetNamesMigrating) return;
  const assets = state.project.assets;
  const needsMigration = ["character_list", "prop_list", "location_list"].some((key) =>
    (Array.isArray(assets[key]) ? assets[key] : [])
      .some((asset) => asset && looksLikePromptName(asset.name)),
  );
  if (!needsMigration) {
    state.assetNamesMigrated = true;
    return;
  }
  const outputs = savedGenerationOutputs(node) || [];
  const assetList = String(outputs[10] || "").split(",").map((name) => name.trim()).filter(Boolean);
  const characterEntries = listEntries(outputs[6]);
  const propEntries = listEntries(outputs[7]);
  const locationEntries = listEntries(outputs[8]);
  const charCount = characterEntries.length;
  const propCount = propEntries.length;
  const locationCount = locationEntries.length;
  const total = charCount + propCount + locationCount;
  const ordered = assetList.length === total;
  const order = (start, count) => (ordered ? assetList.slice(start, start + count) : []);
  const names = {
    character_list: {
      entries: characterEntries,
      order: order(0, charCount),
    },
    prop_list: {
      entries: propEntries,
      order: order(charCount, propCount),
    },
    location_list: {
      entries: locationEntries,
      order: order(charCount + propCount, locationCount),
    },
  };
  const hasExactNames = Object.values(names).some((item) =>
    item.entries.some((entry) => entry.name && entry.legacy_name),
  );
  const hasOrderNames = Object.values(names).some((item) => item.order.length);
  if (!hasExactNames && !hasOrderNames) return;
  state.assetNamesMigrating = true;
  // The answer renames the assets of the film this request names. A publish
  // can replace the project while the route runs, so hold the film's own
  // object and write the answer back only to it.
  const project = state.project;
  try {
    const response = await api.fetchApi("/film_auteur_studio/migrate_asset_names", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project, names }),
    });
    if (!response.ok || node._h3t !== state || state.project !== project) return;
    const migrated = await response.json();
    if (!migrated?.assets || node._h3t !== state || state.project !== project) return;
    project.assets = migrated.assets;
    state.assetNamesMigrated = true;
    writeProject(node);
    renderAll(node);
  } catch (error) {
    console.warn("[FilmAuteurStudio] saved asset name migration failed:", error);
  } finally {
    state.assetNamesMigrating = false;
  }
}

// Shots lay out independently on their own video tracks, so a clip on V2 can
// overlap one on V1 and the lower track shows through where the upper is empty.
// Within one track clips still keep their place and touch instead of stacking.
function layOutTracks(shots) {
  const list = Array.isArray(shots) ? shots : [];
  const tracks = new Map();
  for (const shot of list) {
    if (shot?.covered_by || shotVideoDeleted(shot)) continue;
    const track = Math.max(0, Math.trunc(Number(shot?.video_track) || 0));
    if (!tracks.has(track)) tracks.set(track, []);
    tracks.get(track).push(shot);
  }
  let total = 0;
  for (const track of tracks.values()) {
    track.sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
    let cursor = 0;
    for (const shot of track) {
      const keptStart = Number(shot.start);
      const start = Number.isFinite(keptStart) ? Math.max(cursor, keptStart) : cursor;
      shot.start = round3(start);
      cursor = start + (Number(shot.duration) || 0);
      shot.end = round3(cursor);
      if (cursor > total) total = cursor;
    }
  }
  for (const shot of list) {
    if (!shot || shot.covered_by || shotAudioDeleted(shot)) continue;
    const span = shotAudioSpan(shot);
    if (!shotAudioLinked(shot)) shot.audio_end = span.end;
    if (span.end > total) total = span.end;
  }
  return round3(total);
}

function timelineShotsDuration(shots) {
  let total = 0;
  for (const shot of Array.isArray(shots) ? shots : []) {
    if (!shot || shot.covered_by) continue;
    if (!shotVideoDeleted(shot)) total = Math.max(total, Number(shot.end) || 0);
    if (!shotAudioDeleted(shot)) total = Math.max(total, shotAudioSpan(shot).end);
  }
  return round3(total);
}

// Fields the timeline owns for a shot. A merge keeps them so a reload, a queue
// or the editors' automatic re-plan never forgets where a clip sits, how long
// it is, or what has been rendered for it. The Re-plan button is the one path
// that takes the newly planned length instead (see mergeProject's freshLengths).
// A plan row that stands for a whole scene carries its member shots and their
// cut offsets. One row per shot does not. The difference is the plan's shape,
// and switching it changes what one row renders.
function isPlannedScene(shot) {
  return Boolean(shot && Array.isArray(shot.scene_shots) && shot.scene_shots.length);
}

// A legacy scene render still has one row per shot, but its lead spans the
// scene (scene_lead_duration) and its later rows are covered by it. That is a
// different unit from a plain shot even though the rows look like shots.
function planRowShape(shot) {
  if (isPlannedScene(shot)) return "scene";
  if (!shot || typeof shot !== "object") return "shot";
  if (Number(shot.scene_lead_duration) > 0 || shot.covered_by) return "legacy-scene";
  return "shot";
}

// A legacy scene render put one clip on the scene's first row and left the
// rows it covered as placeholders (scene_lead_duration is the lead's own
// planned length). If a re-plan collapses exactly those rows into one scene,
// that clip already is this scene's clip and moves onto the new row. Any other
// shape difference belongs to a unit the plan no longer has.
function carryLegacySceneMedia(old, previous, scene) {
  if (!old || !scene || !isPlannedScene(scene)) return null;
  if (!(Number(old.scene_lead_duration) > 0)) return null;
  if (old.status !== "rendered" && !old.segment) return null;
  const members = scene.scene_shots.map((member) => member?.id).filter(Boolean);
  if (!members.length) return null;
  const covered = [...(previous?.values?.() || [])]
    .filter((shot) => shot && shot.covered_by === old.id && !shot.segment)
    .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
  const previousMembers = [old.id, ...covered.map((shot) => shot.id)];
  if (previousMembers.length !== members.length) return null;
  if (previousMembers.some((id, index) => id !== members[index])) return null;
  // Each member's own planned length decides where the clip's cuts are; a
  // scene with the same total but different cuts is a different take.
  const previousDurations = [
    Number(old.scene_lead_duration) || 0,
    ...covered.map((shot) => Number(shot.duration) || 0),
  ];
  const planDurations = scene.scene_shots.map((member) => Number(member.duration) || 0);
  if (previousDurations.length !== planDurations.length) return null;
  if (previousDurations.some((seconds, index) =>
    Math.abs(seconds - planDurations[index]) > 0.001)) return null;
  const oldSpan = Number(old.duration) || 0;
  const planSpan = Number(scene.duration) || 0;
  if (Math.abs(oldSpan - planSpan) > 0.001) return null;
  const carried = {};
  for (const field of SCENE_SHAPE_CLIP_FIELDS) {
    if (field in old) carried[field] = old[field];
  }
  return carried;
}

// Fields that describe media rather than the plan. A shape switch drops them
// from the new row: a scene clip and a shot clip are not interchangeable, and
// keeping the old one would mark the new unit rendered with the wrong media.
const SCENE_SHAPE_CLIP_FIELDS = [
  "status", "segment", "segment_url", "thumb", "thumb_image", "frame",
  "keyframe", "hash", "upscaled", "dlss5", "face_detailed", "latent_file",
  "audio_file", "audio_url",
  "audio_samples", "audio_sample_rate", "audio_attempt", "source_duration",
  "base_duration", "trim_in", "trim_out", "extend_head", "extend_tail",
  "error", "conditioning_prompt", "preview_prompt", "start", "end",
  "scene_prompt", "scene_beats",
];

// The plan's shape and the scene bookkeeping that belongs to it. Only the
// editor's plan decides these; a publish from the same record must not
// re-expand or re-collapse the rows under it.
const PLAN_SHAPE_FIELDS = [
  "scene_shots", "scene_cuts", "scene_index", "label", "scene_prompt",
  "scene_beats",
];

const MERGED_SHOT_FIELDS = [
  "status", "segment", "segment_url", "thumb", "thumb_image", "frame", "keyframe",
  "hash", "upscaled", "dlss5", "face_detailed", "latent_file",
  "audio_file", "audio_url", "audio_samples", "audio_sample_rate",
  "audio_attempt", "seed",
  "source_duration", "base_duration", "duration", "trim_in", "trim_out",
  "extend_head", "extend_tail", "error", "start", "video_track", "audio_track",
  // The Shot List owns these: the edited description and the spatial state at
  // each end of the shot. They survive a re-plan like any other edit. The
  // recorded conditioning prompt is the exact text the last render fed H3.
  "description", "start_state", "end_state", "conditioning_prompt", "preview_prompt",
  // The Blocking tab's scene is the shot's own staging edit, so a re-plan
  // must not restage it.
  "blocking",
  // The detached audio clip's own timing and edge trims. An unlinked shot lets
  // the video and audio be moved, stretched and deleted independently.
  "audio_unlinked", "audio_start", "audio_end", "audio_duration",
  "audio_trim_in", "audio_trim_out", "audio_extend_head", "audio_extend_tail",
  "video_deleted", "audio_deleted",
  // The clip's own grade, optical effects, opacity and audio gain.
  "opacity", "color_fx", "effects", "volume",
  // A scene pass writes one clip on its first row and leaves the rows it
  // covers unrendered; scene_lead_duration is that row's own planned length,
  // which keeps a re-render from counting the scene's length twice.
  "covered_by", "scene_lead_duration", "scene_prompt", "scene_beats",
];

// Re-plan puts the timeline back the way the prompt plans it: clips follow the
// plan, take their planned lengths, and sit end to end, so a shot that was
// dragged out of place or left a gap behind is put back in line.
function layOutInPlanOrder(shots) {
  const byTrack = new Map();
  for (const shot of shots) {
    const track = Math.max(0, Math.trunc(Number(shot.video_track) || 0));
    if (!byTrack.has(track)) byTrack.set(track, []);
    byTrack.get(track).push(shot);
  }
  let total = 0;
  for (const lane of byTrack.values()) {
    let cursor = 0;
    for (const shot of lane) {
      if (shot?.covered_by) continue;
      shot.start = round3(cursor);
      cursor = round3(cursor + (Number(shot.duration) || 0));
      shot.end = cursor;
      if (cursor > total) total = cursor;
    }
  }
  return round3(total);
}

function mergeProject(state, shots, fps, freshLengths = false) {
  const previous = new Map();
  for (const shot of state?.shots || []) {
    if (shot && shot.id) previous.set(shot.id, shot);
  }
  // A deleted clip stays off the timeline through an ordinary merge (a publish,
  // a reload or a queue), and only Re-plan takes it out of this set: Re-plan is
  // the one path that restores the shot as the plan's fresh placeholder.
  const deleted = new Set(
    freshLengths ? [] : (Array.isArray(state?.deleted_shots) ? state.deleted_shots : [])
      .map((id) => String(id || "").trim()).filter(Boolean),
  );
  // A plan can be empty while the project is not: a prompt socket whose writer
  // has not run, or a load that plans before the prompt is restored. The saved
  // shots are the timeline then; planning nothing never deletes them.
  const saved = Array.isArray(state?.shots) ? state.shots.filter((shot) => shot && shot.id) : [];
  const planned = (Array.isArray(shots) && shots.length ? shots : saved)
    .filter((shot) => shot && !deleted.has(shot.id))
    // A scene that contains a deleted shot cannot be shown without reviving
    // it. The tombstone stands until Re-plan clears it; the scene returns then.
    .filter((shot) => !deleted.size || !isPlannedScene(shot)
      || !shot.scene_shots.some((member) => deleted.has(member?.id)));
  const byId = new Map(planned.map((shot) => [shot.id, shot]));
  const ordered = [];
  // Re-plan is the plan's own order: every clip goes back to the shot number
  // its line carries, and the layout below lays them end to end.
  const sequence = freshLengths
    ? planned.map((shot) => shot.id)
    : (Array.isArray(state?.order) ? state.order : []);
  for (const id of sequence) {
    const shot = byId.get(id);
    if (shot && !ordered.includes(shot)) ordered.push(shot);
  }
  for (const shot of planned) {
    if (!ordered.includes(shot)) ordered.push(shot);
  }
  const transitions = projectTransitions({ transitions: state?.transitions });
  const hiddenVideoTracks = trackIndexList(state?.hidden_video_tracks)
    .filter((index) => index < trackCount(state?.video_tracks));
  const mutedAudioTracks = trackIndexList(state?.muted_audio_tracks)
    .filter((index) => index < trackCount(state?.audio_tracks));
  const project = {
    version: 1,
    ...(hiddenVideoTracks.length ? { hidden_video_tracks: hiddenVideoTracks } : {}),
    ...(mutedAudioTracks.length ? { muted_audio_tracks: mutedAudioTracks } : {}),
    ...(adjustmentLayerHidden(state) ? { adjustment_layer_hidden: true } : {}),
    name: typeof state?.name === "string" ? state.name : "Untitled film",
    project_path: String(state?.project_path || "").trim(),
    fps: Number(fps) || 24,
    video_tracks: trackCount(state?.video_tracks),
    audio_tracks: trackCount(state?.audio_tracks),
    // The adjustment layer sits above every video track; its spans are
    // timeline data, kept exactly like the clips.
    adjustments: projectAdjustments({ adjustments: state?.adjustments }),
    // The text the timeline was planned from: a reload has no prompt socket yet,
    // so the plan has to come from the project itself.
    prompt: typeof state?.prompt === "string" ? state.prompt : "",
    story_beats: typeof state?.story_beats === "string" ? state.story_beats : "",
    // The colour every dip-to-color transition fades through belongs to the film.
    ...(/^#[0-9a-fA-F]{6}$/.test(String(state?.dip_color || ""))
      ? { dip_color: String(state.dip_color) } : {}),
    // Effect transitions are attached to clip pairs, so they survive a re-plan
    // exactly like the clips they connect.
    ...(transitions.length ? { transitions } : {}),
    // The writer's list and its scope are project state: a re-plan must keep
    // the record that decides the next plan's unit.
    ...(state?.write && typeof state.write === "object"
      ? { write: { ...state.write } } : {}),
    settings_open: state?.settings_open !== false,
    // Where the editor was left: the view, its settings tab and the folded
    // cards. All of it is view state, so it never creates an undo step.
    view: typeof state?.view === "string" ? state.view : "write",
    tab: typeof state?.tab === "string" ? state.tab : "models",
    settings_return: normalizeSettingsReturn(state?.settings_return),
    card_open: state?.card_open && typeof state.card_open === "object"
      ? { ...state.card_open }
      : {},
  };
  const merged = ordered.map((shot) => {
    const old = previous.get(shot.id) || {};
    const entry = { ...shot };
    const scene = planRowShape(shot);
    const wasScene = planRowShape(old);
    const shapeChanged = scene !== wasScene;
    for (const field of MERGED_SHOT_FIELDS) {
      if (freshLengths && field === "duration" && shot.lengthsExplicit) continue;
      // A shape change makes the old length and old clip the old unit's; the
      // new plan's own values stand instead.
      if (shapeChanged
          && (field === "duration" || field === "covered_by"
              || field === "scene_lead_duration"
              || SCENE_SHAPE_CLIP_FIELDS.includes(field))) continue;
      // A re-plan takes the plan's rows back: the scene's covered rows and
      // the lead's scene length belong to the previous scene render.
      if (freshLengths
          && (field === "covered_by" || field === "scene_lead_duration")) continue;
      if (field in old) entry[field] = old[field];
    }
    if (shapeChanged) {
      // The plan's own scene bookkeeping (a published legacy lead, or the
      // scene row itself) stands. A legacy scene render whose members are
      // exactly this scene's members keeps its clip; otherwise the plan's own
      // unrendered values stand.
      const carried = scene === "scene"
        ? carryLegacySceneMedia(old, previous, shot) : null;
      if (carried) Object.assign(entry, carried);
    }
    if (!shapeChanged && freshLengths && old.scene_lead_duration && !shot.lengthsExplicit) {
      // Without explicit plan lengths the saved clip length is kept, so the
      // lead goes back to its own slot instead of the scene's full length.
      entry.duration = Number(old.scene_lead_duration) || entry.duration;
    }
    delete entry.lengthsExplicit;
    entry.video_track = shotVideoTrack(entry, project);
    entry.audio_track = shotAudioTrack(entry, project);
    return entry;
  });
  // A covered row only belongs to a lead that actually spans a scene; an
  // inconsistent flag must not hide a row under a lead that never expanded.
  const sceneLeads = new Set(
    merged.filter((shot) => shot?.scene_lead_duration).map((shot) => shot.id),
  );
  for (const shot of merged) {
    if (shot?.covered_by && !sceneLeads.has(shot.covered_by)) delete shot.covered_by;
  }
  clearCoveredSceneMembers(merged);
  // A scene pass writes one clip on its lead row. The timeline owns clip
  // lengths, so the published lead keeps its planned duration through the
  // merge; expand it over the scene here, where the covered rows are known.
  for (const shot of merged) {
    if (!shot.scene_lead_duration) continue;
    let span = Number(shot.scene_lead_duration) || 0;
    for (const member of merged) {
      if (member.covered_by === shot.id) span += Number(member.duration) || 0;
    }
    shot.duration = round3(span);
    shot.start = round3(Number(shot.start) || 0);
    shot.end = round3(shot.start + span);
  }
  // A saved base latent covers a clip's whole rendered source, and the
  // Finishing pass only uses it for a clip that shows exactly that. The
  let total;
  if (freshLengths) {
    total = layOutInPlanOrder(merged);
  } else {
    total = layOutTracks(merged);
  }
  total = Math.max(total, timelineShotsDuration(merged));
  const adjustmentIds = new Set(projectAdjustments(project).map((entry) => entry.id));
  const selected = merged.some((shot) => shot.id === state?.selected)
    || adjustmentIds.has(state?.selected)
    ? state.selected
    : null;
  Object.assign(project, {
    shots: merged,
    order: merged.map((shot) => shot.id),
    assets: state?.assets || {},
    duration: round3(total),
    playhead: round3(clamp(Number(state?.playhead) || 0, 0, total)),
    zoom: round3(clamp(Number(state?.zoom) || DEFAULT_ZOOM, MIN_ZOOM, MAX_ZOOM)),
    selected,
    updated: Date.now() / 1000,
  });
  if (freshLengths) {
    delete project.deleted_shots;
  } else if (deleted.size) {
    project.deleted_shots = [...deleted];
  }
  for (const key of ["hidden_video_tracks", "muted_audio_tracks"]) {
    if (!(key in project)) continue;
    const cleaned = trackIndexList(project[key]);
    if (cleaned.length) project[key] = cleaned;
    else delete project[key];
  }
  if (project.adjustment_layer_hidden) project.adjustment_layer_hidden = true;
  else delete project.adjustment_layer_hidden;
  // The locked write record (screenplay, shot list, beats, lengths and the
  // writer's character, prop and location lists) belongs to the project, not to
  // the plan: re-planning rebuilds the timeline from it, so a merge must never
  // drop it. The server's merge_project leaves it to the node for the same
  // reason, and the node puts it back on every run.
  if (state?.write && typeof state.write === "object") project.write = state.write;
  return project;
}

function rebuildProject(node, keepState = true, freshLengths = false) {
  const state = node._h3t;
  const saved = keepState ? state.project || readProject(node) : readProject(node);
  const shots = planShots(node);
  const fps = Number(widget(node, "fps")?.value ?? 24) || 24;
  state.project = mergeProject(saved, shots, fps, freshLengths);
  state.selected = state.project.selected;
  state.zoom = state.project.zoom;
  return state.project;
}

// The lengths an old project's rows still carry: a legacy lead's own pass
// length and each covered row's length, keyed by the film-wide shot index.
function plannedLengthByIndex(project) {
  const byIndex = {};
  let any = false;
  for (const shot of project?.shots || []) {
    if (!shot || typeof shot !== "object") continue;
    const index = Number(shot.index);
    if (!Number.isFinite(index) || index <= 0) continue;
    const lead = Number(shot.scene_lead_duration);
    const seconds = lead > 0 ? lead : Number(shot.duration);
    if (Number.isFinite(seconds) && seconds > 0) {
      byIndex[Math.trunc(index)] = seconds;
      any = true;
    }
  }
  return any ? byIndex : null;
}

// A project saved before scene mode planned one row per shot. The tab's mode
// says what one row is now, so opening it reconciles the plan once: a legacy
// scene render whose members still match keeps its clip (mergeProject carries
// it), and everything else becomes the scene row the timeline should show
// before the next render.
function collapseLoadedScenePlan(project, node) {
  if (!project || !Array.isArray(project.shots) || !project.shots.length) return project;
  const scope = writerShotScope(project)
    || String(widget(node, "shot_scope")?.value || "shot").trim().toLowerCase();
  if (scope !== "scene") return project;
  if (project.shots.some((shot) => isPlannedScene(shot) || shot?.scene_index != null)) {
    return project;
  }
  // Only the project's own text may re-plan it: a project saved without one
  // must not be collapsed from whatever script the node's widgets still hold.
  if (!String(project.write?.shot_list || project.prompt || "").trim()) return project;
  const planned = planShots(node, {
    projectOnly: true,
    lengthByIndex: plannedLengthByIndex(project),
  });
  if (!planned.some(isPlannedScene)) return project;
  const fps = Number(widget(node, "fps")?.value ?? 24) || 24;
  return mergeProject(project, planned, fps);
}

// Undo/redo keeps every edit for the life of the editor: no fixed depth is
// imposed, so a long session can always walk back to its first change. Changes
// to the playhead, selection or zoom are view state, not edits, and do not
// create a step.
function historySignature(project) {
  if (!project || typeof project !== "object") return "";
  const copy = { ...project };
  delete copy.playhead;
  delete copy.selected;
  delete copy.zoom;
  // View state too, even though the project saves it.
  delete copy.settings_open;
  delete copy.view;
  delete copy.tab;
  delete copy.settings_return;
  delete copy.card_open;
  delete copy.updated;
  return JSON.stringify(copy);
}

function resetHistory(node) {
  const state = node._h3t;
  if (!state) return;
  state.undoStack = [];
  state.redoStack = [];
  state.historySnapshot = state.project ? JSON.stringify(state.project) : null;
  state.historySignature = state.project ? historySignature(state.project) : null;
  state.historyApplying = false;
}

// A render publish changes the files on disk and the fields derived from them,
// but not the timeline the user built. Those updates must not wipe the undo
// history (or the redo branch the user may still be walking).
const PUBLISHED_PROJECT_FIELDS = new Set([
  "assets", "missing_segments", "duration", "updated", "playhead", "selected", "zoom",
  "settings_open", "view", "tab", "settings_return", "card_open",
]);
const PUBLISHED_SHOT_FIELDS = new Set([
  "status", "segment", "segment_url", "thumb", "thumb_image", "frame", "keyframe", "hash",
  "upscaled", "dlss5", "face_detailed", "latent_file", "error",
  "audio_file", "audio_url", "audio_samples", "audio_sample_rate", "audio_attempt",
  "source_duration", "base_duration", "trim_in", "trim_out", "extend_head", "extend_tail",
  "end", "conditioning_prompt", "preview_prompt",
]);

function canonicalValue(value) {
  if (Array.isArray(value)) return value.map(canonicalValue);
  if (value && typeof value === "object") {
    const ordered = {};
    for (const key of Object.keys(value).sort()) ordered[key] = canonicalValue(value[key]);
    return ordered;
  }
  return value;
}

function projectEditShape(project) {
  const shape = {};
  for (const [key, value] of Object.entries(project || {})) {
    if (!PUBLISHED_PROJECT_FIELDS.has(key)) shape[key] = value;
  }
  shape.shots = (project?.shots || []).map((shot) => {
    const entry = {};
    for (const [key, value] of Object.entries(shot || {})) {
      if (!PUBLISHED_SHOT_FIELDS.has(key)) entry[key] = value;
    }
    return entry;
  });
  return JSON.stringify(canonicalValue(shape));
}

// True when the server's project differs from the editor's only in render
// output (and view state). Structural edits still reset history, because those
// snapshots no longer describe the same timeline.
function isStatusOnlyPublish(previous, next) {
  return Boolean(previous && next) && projectEditShape(previous) === projectEditShape(next);
}

// The shot's own line. It is part of the plan a run was queued with, so a
// publish from an older plan must not overwrite the line the editor just wrote.
const PLAN_TEXT_FIELDS = ["prompt", "camera", "action"];
// What a shot renders as, apart from its text. A publish carries the clip of
// the plan it was queued with; when the editor re-planned a shot after that
// run, these values describe the old plan and must not come back over the new
// one.
const PLAN_TIMING_FIELDS = [
  "duration", "trim_in", "trim_out", "extend_head", "extend_tail", "seed",
];
// Everything a finished clip adds to a shot. It is adopted only while the
// publish and the editor agree on the shot it was made for.
const CLIP_SHOT_FIELDS = [
  "status", "segment", "segment_url", "thumb", "thumb_image", "frame",
  "keyframe", "hash", "upscaled", "dlss5", "face_detailed", "latent_file", "error", "audio_file", "audio_url", "audio_samples",
  "audio_sample_rate", "audio_attempt", "source_duration", "base_duration", "start", "end",
  "conditioning_prompt",
];
// Where a clip sits on the timeline. The editor moves clips and changes their
// track, so a publish from an older copy carries the old position and must not
// put a moved clip back.
const PLACEMENT_SHOT_FIELDS = [
  "start", "end", "video_track", "audio_track",
  "audio_unlinked", "audio_start", "audio_end", "audio_duration",
  "audio_trim_in", "audio_trim_out", "audio_extend_head", "audio_extend_tail",
  "video_deleted", "audio_deleted",
];
// Fields only the editor ever writes: the rewritten description, the spatial
// state at each end, and the clip's grade, opacity and gain. No publish owns
// them, so they are kept from the editor whatever the publish carries.
const EDITOR_SHOT_FIELDS = [
  "description", "start_state", "end_state", "opacity", "color_fx", "effects", "volume",
  "audio_unlinked", "audio_start", "audio_end", "audio_duration",
  "audio_trim_in", "audio_trim_out", "audio_extend_head", "audio_extend_tail",
  "video_deleted", "audio_deleted",
];

function planTimingValue(shot, field) {
  // A scene lead's duration spans the whole scene. The length a plan and a
  // publish can compare is the lead's own planned length, so a publish that
  // writes the scene span is still recognised as the same shot.
  if (field === "duration") {
    const sceneLead = Number(shot?.scene_lead_duration);
    if (Number.isFinite(sceneLead) && sceneLead > 0) return round3(sceneLead);
  }
  const value = shot?.[field];
  if (field === "seed") {
    return value == null || value === "" ? null : Number(value);
  }
  return round3(Number(value ?? 0) || 0);
}

// The edge tallies a render consumes: an extension generates the seconds a
// clip owes and a full render puts every trimmed frame back, so a publish
// always reports less of these than the editor asked for while still
// describing the same shot. Only a publish that reports more came from a plan
// queued before the editor trimmed that change back.
const CONSUMED_TIMING_FIELDS = new Set([
  "trim_in", "trim_out", "extend_head", "extend_tail",
]);

function samePlanTiming(editor, published) {
  for (const field of PLAN_TIMING_FIELDS) {
    const editorValue = planTimingValue(editor, field);
    const publishedValue = planTimingValue(published, field);
    if (CONSUMED_TIMING_FIELDS.has(field)) {
      if (publishedValue > editorValue + 0.0005) return false;
      continue;
    }
    if (editorValue !== publishedValue) return false;
  }
  return true;
}

// While the editor planned the same shot, the publish is the newest word for
// the clip and is adopted as it is; only where the clip sits stays the editor's.
// A publish whose length differs, from the same write record, came from a run
// queued before the editor re-planned the shot and describes the old shot: its
// line, its length, its trims, its seed and its clip all belong to that old
// plan, so the editor's own shot keeps every one of them. A publish with a
// newer write record never reaches this function's pinning path.
function mergePublishedShot(editor, published, { adoptShape = false, freshCut = false } = {}) {
  if (!editor) return published;
  // Adopting a shape means the publish was planned in the mode the tab is now
  // set to and the editor's row still has the other one: its plan, length and
  // rendered clip are the newer description of this row. Only edits and where
  // the row sits stay the editor's.
  //
  // A cut is different: the publish starts the left half at the same place and
  // ends it at the playhead, while the editor's uncut row spans the whole old
  // clip. Keeping that placement would leave the left half covering both new
  // halves, so a cut adopts the published start and end and leaves them alone.
  // Its track is still the editor's, so a track moved while the cut was queued
  // is not put back.
  const placement = freshCut
    ? ["video_track", "audio_track"] : PLACEMENT_SHOT_FIELDS;
  const pinned = adoptShape
    ? [...placement, ...EDITOR_SHOT_FIELDS]
    : samePlanTiming(editor, published)
      ? [...PLACEMENT_SHOT_FIELDS, ...EDITOR_SHOT_FIELDS]
      : [...PLAN_TEXT_FIELDS, ...PLAN_TIMING_FIELDS, ...CLIP_SHOT_FIELDS,
         ...EDITOR_SHOT_FIELDS, "scene_lead_duration", "covered_by"];
  const entry = { ...published };
  // The editor's plan decides one row per shot or one row per scene, and the
  // cuts inside a scene; a publish from the same record must not change the
  // shape the timeline is already showing. A plain shot row's label is plan
  // text like any other and still follows the publish.
  if (!adoptShape) {
    const sceneRow = isPlannedScene(editor) || isPlannedScene(published)
      || planRowShape(editor) === "legacy-scene"
      || planRowShape(published) === "legacy-scene"
      || editor?.scene_index != null || published?.scene_index != null;
    for (const field of sceneRow ? PLAN_SHAPE_FIELDS : ["scene_index"]) {
      if (field in editor) entry[field] = editor[field];
      else delete entry[field];
    }
  }
  for (const field of pinned) {
    if (field in editor) entry[field] = editor[field];
    else delete entry[field];
  }
  return entry;
}

// The asset lists, and the field that says which entry is which. Assets are
// additive: a publish from an older copy knows fewer files than the editor does,
// so its lists never replace the editor's outright. An entry both carry takes
// the publish's copy, whose file and hash come from the run that wrote it, and
// an entry only the editor has stays.
const MERGED_ASSET_LISTS = [
  ["character_list", (asset) => asset?.name || asset?.legacy_name],
  ["prop_list", (asset) => asset?.name || asset?.legacy_name],
  ["location_list", (asset) => {
    const name = asset?.name || asset?.legacy_name;
    if (!name) return "";
    const hour = String(asset?.time_of_day || "").trim().toUpperCase();
    return hour ? `${name}@${hour}` : name;
  }],
  ["storyboards", (asset) => asset?.shot_id],
  ["segments", (asset) => asset?.shot_id],
  ["latents", (asset) => asset?.shot_id || asset?.name],
];

// The character voice fields the editor owns: only its voice selector changes
// audio_ref, so a published copy that still carries the old choice is stale.
const CHARACTER_VOICE_FIELDS = [
  "audio_ref", "voice_file", "voice_url", "voice_hash", "voice_asset",
  "voice_attempt", "voice_error",
];

function characterVoiceSelection(asset) {
  if (!asset || typeof asset !== "object" || !("audio_ref" in asset)) return null;
  const choice = asset.audio_ref;
  if (choice === undefined || choice === null) return null;
  return String(choice || "none");
}

function mergeCharacterVoice(freshAsset, editorAsset) {
  const editorChoice = characterVoiceSelection(editorAsset);
  if (editorChoice === null) return freshAsset;
  const freshChoice = String(freshAsset?.audio_ref || "none");
  // The same choice takes the publish's copy, whose voice fields come from the
  // run that just generated them. A newer editor choice keeps its voice fields.
  if (editorChoice === freshChoice) return freshAsset;
  const merged = { ...freshAsset };
  for (const field of CHARACTER_VOICE_FIELDS) {
    if (field in editorAsset) merged[field] = editorAsset[field];
    else delete merged[field];
  }
  return merged;
}

function mergePublishedCharacterAssets(kept, listed, identity) {
  const known = new Set(listed.map(identity).filter(Boolean));
  const matched = new Set();
  const merged = listed.map((asset) => {
    const id = identity(asset);
    let editorAsset = id
      ? kept.find((entry) => identity(entry) === id)
      : null;
    if (!editorAsset) {
      // A publish that renamed an asset to its entry name is the same file:
      // pairing it by file keeps the editor's voice choice and one card.
      const file = String(asset?.file || "");
      const url = String(asset?.url || "");
      editorAsset = kept.find((entry) => entry && (
        (file && entry.file === file) || (url && entry.url === url)
      )) || null;
    }
    if (editorAsset) matched.add(editorAsset);
    return mergeCharacterVoice(asset, editorAsset);
  });
  return [
    ...merged,
    ...kept.filter((asset) => {
      if (matched.has(asset)) return false;
      const id = identity(asset);
      return !id || !known.has(id);
    }),
  ];
}

function mergePublishedAssets(editor, published) {
  const base = editor && typeof editor === "object" ? editor : {};
  const fresh = published && typeof published === "object" ? published : {};
  const next = { ...fresh };
  for (const [key, identity] of MERGED_ASSET_LISTS) {
    const kept = Array.isArray(base[key]) ? base[key] : [];
    const listed = Array.isArray(fresh[key]) ? fresh[key] : [];
    if (!kept.length) continue;
    if (key === "character_list") {
      next[key] = mergePublishedCharacterAssets(kept, listed, identity);
      continue;
    }
    const known = new Set(listed.map(identity).filter(Boolean));
    next[key] = [
      ...listed,
      ...kept.filter((asset) => {
        const id = identity(asset);
        return !id || !known.has(id);
      }),
    ];
  }
  return next;
}

// A missing-segment note only means something for a shot this timeline still
// has and still has no clip for: an id from a shot the editor dropped, or one
// whose clip the merge kept, is a note about a plan that no longer exists.
function mergeMissingSegments(editor, published, shots) {
  const byId = new Map();
  for (const shot of shots) {
    if (shot && shot.id) byId.set(shot.id, shot);
  }
  const merged = [];
  for (const id of [
    ...(Array.isArray(editor) ? editor : []),
    ...(Array.isArray(published) ? published : []),
  ]) {
    const shot = byId.get(id);
    if (!shot || shot.segment || merged.includes(id)) continue;
    merged.push(id);
  }
  return merged;
}

// A track whose shot changed length cannot keep the old layout's starts: its
// neighbours were placed against the length the publish had, so a shorter kept
// shot would leave the difference behind as a hole. Packing the affected track
// closes it; a track the merge did not retime keeps every clip exactly where the
// editor put it.
function packRetimedTracks(shots, editorShots, publishedShots) {
  const editorById = new Map();
  for (const shot of editorShots || []) {
    if (shot && shot.id) editorById.set(shot.id, shot);
  }
  const publishedById = new Map();
  for (const shot of publishedShots || []) {
    if (shot && shot.id) publishedById.set(shot.id, shot);
  }
  const retimed = new Set();
  for (const shot of shots) {
    const editor = editorById.get(shot?.id);
    const published = publishedById.get(shot?.id);
    if (!editor || !published || samePlanTiming(editor, published)) continue;
    retimed.add(Math.max(0, Math.trunc(Number(shot.video_track) || 0)));
  }
  if (!retimed.size) return;
  const lanes = new Map();
  for (const shot of shots) {
    // Covered scene rows take no timeline space; packing them would leave
    // their hidden lengths behind as a hole in the lane.
    if (shot?.covered_by) continue;
    const track = Math.max(0, Math.trunc(Number(shot.video_track) || 0));
    if (!lanes.has(track)) lanes.set(track, []);
    lanes.get(track).push(shot);
  }
  for (const [track, lane] of lanes) {
    if (!retimed.has(track)) continue;
    lane.sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
    let cursor = 0;
    for (const shot of lane) {
      shot.start = round3(cursor);
      cursor = round3(cursor + (Number(shot.duration) || 0));
      shot.end = cursor;
    }
  }
}

// The editor's shot order, with any shot the publish added appended, so the
// array and the order list always describe the same timeline.
function orderShots(shots, order) {
  const byId = new Map();
  for (const shot of shots) {
    if (shot && shot.id) byId.set(shot.id, shot);
  }
  const ordered = [];
  for (const id of Array.isArray(order) ? order : []) {
    const shot = byId.get(id);
    if (shot && !ordered.includes(shot)) ordered.push(shot);
  }
  for (const shot of shots) {
    if (!ordered.includes(shot)) ordered.push(shot);
  }
  return ordered;
}

// Who owns the plan: the locked write record, and only it. The editor and the
// server both carry the screenplay, shot list, beats and lengths a writer run
// produced, and only a writer run replaces that record.
//
// Same record (or the publish brings none): both sides planned from the same
// script, so a difference in a shot's text or length is the editor's own
// re-plan, and the editor's shot stands.
// A different record: the server planned from a script this editor never saw,
// which is the wired-screenwriter case where the editor has no widget to
// re-plan from. The publish is then the newer plan and is adopted whole, so a
// legitimate writer re-run is never blocked.
function samePlanRecord(editor, published) {
  if (!hasWrittenRecord(published)) return true;
  return JSON.stringify(canonicalValue(editor?.write ?? null))
    === JSON.stringify(canonicalValue(published.write));
}

// One row per shot or one row per scene: which unit a plan's rows describe.
function planShape(shots) {
  const rows = shots || [];
  if (rows.some(isPlannedScene)) return "scene";
  if (rows.some((shot) => planRowShape(shot) === "legacy-scene")) return "legacy-scene";
  return "shot";
}

function mergePublishedShots(previous, published, wantedScene = null, freshCut = false) {
  const byId = new Map();
  for (const shot of previous?.shots || []) {
    if (shot && shot.id) byId.set(shot.id, shot);
  }
  const editorOwnsPlan = samePlanRecord(previous, published);
  const editorShots = Array.isArray(previous?.shots) ? previous.shots : [];
  const publishedShots = Array.isArray(published.shots) ? published.shots : [];
  // A node without the scope widget (an older workflow) has no declared mode
  // to decide a shape change with, so the publish merges row by row as it
  // always did.
  if (editorOwnsPlan && wantedScene !== null) {
    const editorShape = planShape(editorShots);
    const publishedShape = planShape(publishedShots);
    const wantedShape = wantedScene === null ? null : (wantedScene ? "scene" : "shot");
    if (editorShape !== publishedShape) {
      if (wantedShape === publishedShape) {
        // The server planned in the mode the tab is set to, and the editor's
        // project still has the other shape (an older project loaded without a
        // re-plan): the publish's shape is the newer plan for these rows.
        return {
          shots: publishedShots.map((shot) =>
            mergePublishedShot(byId.get(shot?.id), shot, { adoptShape: true })),
          editorOwnsPlan,
        };
      }
      // The publish describes the other shape, so its rows and clips belong to
      // that older unit. The editor's plan is the shape the tab is set to (or
      // the tab is unknown), so its rows stand.
      return { shots: editorShots.map((shot) => ({ ...shot })), editorOwnsPlan };
    }
  }
  const shots = publishedShots.map((shot) => {
    const editor = byId.get(shot?.id);
    // A cut is the editor's own request to split this timeline: the publish
    // it produces carries the new clip lengths, starts and the new row's media,
    // so those adoption rules apply to every row right away.
    return editorOwnsPlan
      ? mergePublishedShot(editor, shot, { adoptShape: freshCut, freshCut }) : shot;
  });
  return { shots, editorOwnsPlan };
}

function pruneShotLatents(project) {
  // A latent backup only exists while a shot names its file. The server drops
  // the record when its finishing pass bakes the clip, and the asset merge
  // keeps the entry the editor held before. Prune it against the surviving
  // shots, so a stale record cannot point at a file the server deleted.
  const assets = project?.assets;
  if (!assets || typeof assets !== "object" || !Array.isArray(assets.latents)) return;
  const saved = new Set(
    (Array.isArray(project.shots) ? project.shots : [])
      .map((shot) => String(shot?.latent_file || ""))
      .filter(Boolean),
  );
  const kept = assets.latents.filter((asset) =>
    saved.has(String(asset?.file || "")),
  );
  if (kept.length) assets.latents = kept;
  else delete assets.latents;
}

function publishCarriesCut(project, pendingCut) {
  if (!pendingCut) return false;
  const shots = Array.isArray(project?.shots) ? project.shots : [];
  if (!pendingCut.shotId) {
    return shots.some((shot) => String(shot?.id || "").includes("_split_"));
  }
  const index = shots.findIndex((shot) => shot?.id === pendingCut.shotId);
  const right = index >= 0 ? shots[index + 1] : null;
  if (!right || !String(right.id || "").startsWith(`${pendingCut.shotId}_split_`)) {
    return false;
  }
  const seconds = Number(pendingCut.seconds);
  const left = shots[index];
  return !Number.isFinite(seconds)
    || Math.abs((Number(left.end) || 0) - (Number(left.start) || 0)
      - seconds) < 0.001;
}

function applyPublishedProjectState(node, project) {
  const state = node._h3t;
  if (!state || !project || !Array.isArray(project.shots)) return false;
  // A publish with no shots had no project to describe: the run's project_json
  // was empty, or its prompt could not be read. Adopting it would take the
  // editor's shots, its assets and its folder with it, so the loaded project
  // stands, exactly as an empty plan leaves it alone in mergeProject.
  const loaded = Array.isArray(state.project?.shots) ? state.project.shots : [];
  if (!project.shots.length && loaded.length) {
    console.warn("[FilmAuteurStudio] empty project publish ignored; the editor's shots stand");
    return false;
  }
  const previous = state.project || {};
  // The cut the editor just queued: its publish carries the new clips' order,
  // labels and lengths, unlike a render or a writer publish.
  const freshCut = publishCarriesCut(project, state.pendingSplitUndo);
  // A write publish carries this marker: the film was replaced rather than
  // re-planned from the same screenplay, so the editor adopts its timeline
  // wholesale even when the writer produced the same text, and nothing from
  // the film it replaced survives.
  const regenerated = Boolean(project.script_regenerated);
  // The tab's current mode is the shape the editor wants one row to describe.
  // A publish planned in that mode can replace a row that still has the other
  // shape; one planned in the other mode cannot. A node without the widget
  // has no declared mode, so null keeps the old row-by-row merge.
  const scopeWidget = widget(node, "shot_scope");
  const writtenScope = writerShotScope(project);
  const wantedScene = writtenScope
    ? writtenScope === "scene"
    : scopeWidget
      ? String(scopeWidget.value || "shot").trim().toLowerCase() === "scene"
      : null;
  let { shots, editorOwnsPlan } = mergePublishedShots(
    previous, project, wantedScene, freshCut);
  // A writer run can replace the plan without the transient marker (for
  // example a project processed from an existing screenplay). A changed write
  // record still says this publish is a new film, not a render update.
  const screenplayChanged = regenerated || !editorOwnsPlan;
  if (screenplayChanged) {
    // The open setup belongs to the film this publish replaced. Close it now,
    // so its next save cannot restage the new plan's shot that reuses the id.
    destroyBlockingEditor(state);
    state.blockingOpen = "";
  }
  if (regenerated) {
    shots = (Array.isArray(project.shots) ? project.shots : [])
      .map((shot) => ({ ...shot }));
    editorOwnsPlan = false;
  }
  const next = { ...project, shots };
  delete next.script_regenerated;
  // A timeline-wide scan carries its count (and any partial failure) back to
  // the editor; it is a notice from this run, not timeline state to save.
  const findCutsNotice = String(project.find_cuts_notice || "").trim();
  delete next.find_cuts_notice;
  // A deleted clip stays deleted when an older publish still carries it. A
  // regenerated screenplay is a new film, so its tombstones do not carry over.
  const deleted = new Set(
    (Array.isArray(previous.deleted_shots) ? previous.deleted_shots : [])
      .map((id) => String(id || "").trim()).filter(Boolean),
  );
  if (regenerated) {
    delete next.deleted_shots;
  } else if (deleted.size) {
    next.deleted_shots = [...deleted];
    // Filter the list the editor-ownership branch below will rebuild from,
    // not only the copy already assigned to next.
    shots = shots.filter((shot) => !deleted.has(shot?.id));
    next.shots = shots;
  }
  // A stale scene publish must not cover rows whose lead was pinned back to
  // the editor's plan: only a lead that kept its scene bookkeeping owns the
  // rows that point at it.
  const sceneLeads = new Set(
    shots.filter((shot) => shot?.scene_lead_duration).map((shot) => shot.id),
  );
  for (const shot of shots) {
    if (shot?.covered_by && !sceneLeads.has(shot.covered_by)) delete shot.covered_by;
  }
  clearCoveredSceneMembers(shots);
  if (regenerated) {
    // The old cards and the export link describe the film being replaced;
    // the references publish that follows fills the cards from the new
    // screenplay.
    state.references = [];
    state.referenceNotice = null;
    if (state.exportLink) {
      state.exportLink.hidden = true;
      state.exportLink.removeAttribute("href");
    }
    closeLightbox(node);
  }
  if (editorOwnsPlan) {
    // The editor owns the timeline the same way it owns the plan: a publish from
    // an older copy still carries its old order, its old track counts and its
    // old clip positions. Keeping them would undo a reorder, collapse a track
    // the editor added and put a moved clip back. So the editor's order, track
    // counts and placement stand, and the tracks are laid out again against the
    // lengths that survived the merge.
    next.video_tracks = trackCount(previous.video_tracks ?? project.video_tracks);
    next.audio_tracks = trackCount(previous.audio_tracks ?? project.audio_tracks);
    const ordered = orderShots(shots, freshCut ? project.order : previous.order);
    // Only a shot that carries a track is re-seated on it: a project written
    // before shots had tracks must not grow fields the edit shape never had,
    // or a status-only publish would look structural and reset the undo stack.
    next.shots = ordered.map((shot) => {
      const entry = { ...shot };
      if ("video_track" in entry) entry.video_track = shotVideoTrack(shot, next);
      if ("audio_track" in entry) entry.audio_track = shotAudioTrack(shot, next);
      return entry;
    });
    if (freshCut && state.pendingSplitUndo?.shotId) {
      // The right half has no editor row to merge with, but it belongs to the
      // cut the editor just made. Keep it on the editor's track with the left
      // half, not on a track from the older queued copy.
      const cutIndex = next.shots.findIndex(
        (shot) => shot.id === state.pendingSplitUndo.shotId,
      );
      const left = cutIndex >= 0 ? next.shots[cutIndex] : null;
      const right = cutIndex >= 0 ? next.shots[cutIndex + 1] : null;
      if (left && right) {
        if ("video_track" in right) right.video_track = shotVideoTrack(left, next);
        if ("audio_track" in right) right.audio_track = shotAudioTrack(left, next);
      }
    }
    next.order = next.shots.map((shot) => shot.id).filter(Boolean);
    // A cut publishes both halves' exact placement, so the lane is already
    // laid out; packing it would close an intentional gap after the cut.
    if (!freshCut) packRetimedTracks(next.shots, previous.shots, project.shots);
    next.duration = layOutTracks(next.shots);
    // The files follow the same rule: the editor's references, keyframes and
    // clips are never dropped because a run was queued before they existed.
    next.assets = mergePublishedAssets(previous.assets, project.assets);
    next.missing_segments = mergeMissingSegments(
      previous.missing_segments, project.missing_segments, next.shots,
    );
  }
  if (!regenerated && deleted.size) {
    // A deleted scene lead takes its scene span with it: the rows it covered
    // come back as ordinary placeholders instead of staying hidden.
    const survivingLeads = new Set(
      next.shots.filter((shot) => shot?.scene_lead_duration).map((shot) => shot.id),
    );
    for (const shot of next.shots) {
      if (shot?.covered_by && !survivingLeads.has(shot.covered_by)) {
        delete shot.covered_by;
      }
    }
    // The ownership branch above rebuilds the order for the editor's plan; a
    // publish that carries a new plan still has to drop the deleted ids.
    next.order = next.shots.map((shot) => shot.id).filter(Boolean);
    next.duration = timelineShotsDuration(next.shots);
    next.missing_segments = (Array.isArray(next.missing_segments)
      ? next.missing_segments : []).filter((id) => !deleted.has(id));
  }
  // Only a project that already knew about the adjustment layer (or one that
  // publishes spans of its own) gets the key: an older project must not grow a
  // field a status-only publish would then read as a structural edit.
  if (Array.isArray(previous.adjustments) || Array.isArray(project.adjustments)) {
    next.adjustments = projectAdjustments(editorOwnsPlan ? previous : project);
  }
  // A queued publish carries the transitions it was queued with. While the
  // editor owns the timeline, the transitions the user just added stay; a new
  // plan starts with the transitions that belong to that new plan.
  if (Array.isArray(previous.transitions) || Array.isArray(project.transitions)) {
    next.transitions = projectTransitions(editorOwnsPlan ? previous : project);
  }
  // The eye and speaker switches belong to the open editor, not to an older
  // queued publish. Keep them (normalized to valid lane indices) across every
  // status-only or plan publish.
  for (const key of ["hidden_video_tracks", "muted_audio_tracks"]) {
    const cleaned = trackIndexList(previous[key] ?? project[key]);
    if (cleaned.length) next[key] = cleaned;
    else delete next[key];
  }
  if (adjustmentLayerHidden(previous)) next.adjustment_layer_hidden = true;
  else delete next.adjustment_layer_hidden;
  pruneShotLatents(next);
  const statusOnly = isStatusOnlyPublish(state.project, next);
  state.project = next;
  // The open editor is the source of truth for the folds, the views and the
  // settings group, not an older published copy of them: take them from the
  // live state, never from the project object being replaced.
  next.settings_open = true;
  next.card_open = { ...(state.cardOpen || {}) };
  next.view = state.view;
  next.tab = state.tab;
  next.settings_return = normalizeSettingsReturn(state.settingsReturn);
  // Derivative of the files on disk, refreshed with every publish: never saved
  // onto a shot, so it cannot go stale the way a stored marker did.
  state.missingSegments = Array.isArray(next.missing_segments)
    ? next.missing_segments
    : [];
  // The published selection describes the timeline it was published with, and
  // the merge can have dropped that shot; keep it only when it survived.
  const shotIds = new Set(next.shots.map((shot) => shot?.id).filter(Boolean));
  const adjustmentIds = new Set(projectAdjustments(next).map((entry) => entry.id));
  next.selected = shotIds.has(next.selected) || adjustmentIds.has(next.selected)
    ? next.selected
    : null;
  // The playhead is view state too, and the publish carries the one the run
  // was queued with. Taking it would snap the editor back every time a shot
  // finishes, so the live playhead stands and is only clamped to the timeline
  // that landed. The nullish fallback keeps a playhead parked at zero from
  // falling back to the queued value.
  const livePlayhead = previous.playhead ?? next.playhead;
  next.playhead = round3(clamp(Number(livePlayhead) || 0, 0, Number(next.duration) || 0));
  state.selected = next.selected || null;
  reconcileSelectionState(state);
  // Zoom is view state, like the folds and the open view above: a publish comes
  // from a run queued earlier and carries the zoom the editor had when it was
  // queued, so taking it would snap the timeline back under the user every time
  // a shot finishes. The editor's own zoom stands, and the project copy is kept
  // in step so the next save stores the view on screen.
  state.zoom = clamp(Number(state.zoom) || Number(next.zoom) || DEFAULT_ZOOM, MIN_ZOOM, MAX_ZOOM);
  next.zoom = round3(state.zoom);
  if (statusOnly) {
    // Rebase the baseline on the published state without adding a step. Existing
    // snapshots stay undoable, and a pending redo branch stays available. A
    // no-op Find cuts is status-only, so its pending cut snapshot must not leak
    // into the next publish as though that publish were the cut.
    state.undoStack = state.undoStack || [];
    state.redoStack = state.redoStack || [];
    state.historySnapshot = JSON.stringify(next);
    state.historySignature = historySignature(next);
    state.historyApplying = false;
    const pendingCut = state.pendingSplitUndo;
    if (freshCut || (pendingCut && !pendingCut.shotId
        && (findCutsNotice || pendingCut.action !== "find_cuts"))) {
      state.pendingSplitUndo = null;
    }
  } else {
    resetHistory(node);
    // A cut publishes two clips from one, which is structural; keep the
    // uncut timeline as one undo step so the scissors can be taken back.
    // An unrelated publish while the cut is queued must not consume that
    // snapshot: only the publish carrying this cut does.
    const cutUndo = freshCut ? state.pendingSplitUndo : null;
    if (freshCut) state.pendingSplitUndo = null;
    if (cutUndo) state.undoStack.push(cutUndo.snapshot);
  }
  if (screenplayChanged) {
    // A generated screenplay replaces the film and its shot lengths. Fit the
    // whole new timeline, matching the Fit button, instead of keeping the old
    // film's zoom over a completely different duration.
    fitTimelineAfterLayout(node);
  }
  if (findCutsNotice && state.renderStatus) {
    state.renderStatus.textContent = findCutsNotice;
  }
  return statusOnly;
}

function undoTimeline(node) {
  const state = node._h3t;
  if (!state?.project || !state.undoStack?.length) return;
  stopPlayback(node, false);
  const current = JSON.stringify(state.project);
  const previous = state.undoStack.pop();
  state.redoStack.push(current);
  const project = JSON.parse(previous);
  state.project = project;
  state.selected = project?.selected || null;
  state.selection = undefined;
  state.selectedKind = null;
  state.zoom = clamp(Number(project?.zoom) || state.zoom || DEFAULT_ZOOM, MIN_ZOOM, MAX_ZOOM);
  state.historyApplying = true;
  state.historySnapshot = previous;
  state.historySignature = historySignature(project);
  writeProject(node);
  state.historyApplying = false;
  renderAll(node);
}

function redoTimeline(node) {
  const state = node._h3t;
  if (!state?.project || !state.redoStack?.length) return;
  stopPlayback(node, false);
  const current = JSON.stringify(state.project);
  const next = state.redoStack.pop();
  state.undoStack.push(current);
  const project = JSON.parse(next);
  state.project = project;
  state.selected = project?.selected || null;
  state.selection = undefined;
  state.selectedKind = null;
  state.zoom = clamp(Number(project?.zoom) || state.zoom || DEFAULT_ZOOM, MIN_ZOOM, MAX_ZOOM);
  state.historyApplying = true;
  state.historySnapshot = next;
  state.historySignature = historySignature(project);
  writeProject(node);
  state.historyApplying = false;
  renderAll(node);
}

function changeTrackCount(node, kind, delta) {
  const state = node._h3t;
  const project = state?.project;
  if (!project) return;
  const key = kind === "video" ? "video_tracks" : "audio_tracks";
  const count = trackCount(project[key]);
  const next = clamp(count + (Number(delta) || 0), 1, MAX_TRACKS);
  if (next === count) return;
  // Read the old track before the count changes, or every clamp would already
  // report the last remaining track and nothing would be reassigned.
  for (const shot of project.shots || []) {
    const field = kind === "video" ? "video_track" : "audio_track";
    const track = Math.max(0, Math.trunc(Number(shot[field]) || 0));
    if (track >= next) shot[field] = next - 1;
  }
  project[key] = next;
  const flagKey = kind === "video" ? "hidden_video_tracks" : "muted_audio_tracks";
  if (Array.isArray(project[flagKey])) {
    const kept = trackIndexList(project[flagKey]).filter((index) => index < next);
    if (kept.length) project[flagKey] = kept;
    else delete project[flagKey];
  }
  project.duration = layOutTracks(project.shots || []);
  project.playhead = round3(clamp(Number(project.playhead) || 0, 0, project.duration));
  writeProject(node);
  updateHeader(node);
  renderAll(node);
}

function scheduleWrite(node) {
  const state = node._h3t;
  clearTimeout(state.writeTimer);
  state.writeTimer = setTimeout(() => writeProject(node), 180);
}

function writeProject(node) {
  const state = node._h3t;
  if (!state?.project) return;
  const target = widget(node, "project_json");
  // The view, its tab, the view Settings returns to and every card fold travel
  // with the project, so a workflow reload opens the node the way it was left.
  state.project.settings_open = true;
  state.project.view = state.view;
  state.project.tab = state.tab;
  state.project.settings_return = normalizeSettingsReturn(state.settingsReturn);
  state.project.card_open = { ...(state.cardOpen || {}) };
  const snapshot = JSON.stringify(state.project);
  if (!state.historyApplying && state.project) {
    const signature = historySignature(state.project);
    state.undoStack = state.undoStack || [];
    state.redoStack = state.redoStack || [];
    if (state.historySnapshot && state.historySignature !== null && signature !== state.historySignature) {
      state.undoStack.push(state.historySnapshot);
      state.redoStack.length = 0;
    }
    state.historySnapshot = snapshot;
    state.historySignature = signature;
  }
  if (target) target.value = snapshot;
  node.setDirtyCanvas?.(true, true);
  // Keep the undo/redo and export controls in step with an edit that only
  // rewrote the timeline (for example a seed change).
  updateHeader(node);
  // The workflow is only a copy; the project file in the project folder is the
  // durable record, so every edit is mirrored to it.
  scheduleProjectFileSave(node);
}

// ---------------------------------------------------------------------------
// Controls: native widgets hidden and re-drawn in their tab.

function widgetTab(name) {
  return TAB_OF[name] || "advanced";
}

function hideNativeWidget(widgetItem) {
  widgetItem.hidden = true;
  widgetItem.y = undefined;
  widgetItem.last_y = undefined;
  widgetItem.tooltip = null;
  if (widgetItem.element) widgetItem.element.style.display = "none";
  if (widgetItem.inputEl) widgetItem.inputEl.style.display = "none";
}


// ---------------------------------------------------------------------------
// Write / Generate views.
// ---------------------------------------------------------------------------

// The view bar's labels and its order. Blocking sits between Storyboards and
// the Timeline; it is a placeholder for now.
const VIEWS = [
  { id: "write", label: "Screenwriter", title: "Write the screenplay and build the cast" },
  { id: "references", label: "Assets", title: "Characters, props and locations" },
  { id: "shots", label: "Shot List", title: "Rendered shots" },
  { id: "storyboards", label: "Storyboards", title: "Storyboard keyframes" },
  { id: "blocking", label: "Blocking", title: "Stage the camera and actors for each shot" },
  { id: "edit", label: "Timeline", title: "Render, monitor and edit the timeline" },
  { id: "settings", label: "Settings", title: "Models and every other setting" },
];
const VIEW_IDS = new Set(VIEWS.map((view) => view.id));

// The view Settings returns to when its gear is pressed again. It is view
// state like the view itself, so a reload comes back to the same place.
function normalizeSettingsReturn(value) {
  return VIEW_IDS.has(value) && value !== "settings" ? value : "write";
}

// Live CPU, project-drive, RAM and VRAM readings. They share the view bar's
// row, at the far right of the node. The server sends bytes and a percent;
// this only formats them, and a missing reading shows a dash, never a guess.
const SYSTEM_MONITOR_REFRESH_MS = 5000;

function monitorPercent(used, total) {
  const value = Number(used);
  const whole = Number(total);
  if (!Number.isFinite(value) || !Number.isFinite(whole) || whole <= 0) return "—";
  return `${Math.round((value / whole) * 100)}%`;
}

function systemMonitorText(stats) {
  // The route sends numbers or null. Number(null) is 0, so the raw values are
  // tested: a missing reading must show a dash, never a false 0%.
  const cpu = stats?.cpu_percent;
  const diskFree = stats?.disk_free;
  const diskTotal = stats?.disk_total;
  const ramUsed = stats?.ram_used;
  const ramTotal = stats?.ram_total;
  const vramUsed = stats?.vram_used;
  const vramTotal = stats?.vram_total;
  const diskKnown = Number.isFinite(diskFree) && Number.isFinite(diskTotal) && diskTotal > 0;
  return {
    cpu: Number.isFinite(cpu) ? `CPU ${Math.round(cpu)}%` : "CPU —",
    disk: diskKnown ? `Disk ${monitorPercent(diskTotal - diskFree, diskTotal)}` : "Disk —",
    ram: Number.isFinite(ramUsed) && Number.isFinite(ramTotal) && ramTotal > 0
      ? `RAM ${monitorPercent(ramUsed, ramTotal)}`
      : "RAM —",
    vram: Number.isFinite(vramUsed) && Number.isFinite(vramTotal) && vramTotal > 0
      ? `VRAM ${monitorPercent(vramUsed, vramTotal)}`
      : "VRAM —",
  };
}

// A reading past 80% turns amber and one past 90% turns red, so heavy use is
// visible without reading the number.
function monitorLevel(percent) {
  const value = Number(percent);
  if (!Number.isFinite(value)) return "";
  if (value > 90) return "hot";
  if (value > 80) return "warm";
  return "";
}

// The same figures the text shows, kept as numbers for the colour threshold.
function systemMonitorLevels(stats) {
  const cpu = stats?.cpu_percent;
  const diskFree = stats?.disk_free;
  const diskTotal = stats?.disk_total;
  const ramUsed = stats?.ram_used;
  const ramTotal = stats?.ram_total;
  const vramUsed = stats?.vram_used;
  const vramTotal = stats?.vram_total;
  const percent = (used, total) => (Number.isFinite(used) && Number.isFinite(total) && total > 0
    ? (used / total) * 100
    : null);
  return {
    cpu: Number.isFinite(cpu) ? cpu : null,
    disk: Number.isFinite(diskFree) && Number.isFinite(diskTotal) && diskTotal > 0
      ? ((diskTotal - diskFree) / diskTotal) * 100
      : null,
    ram: percent(ramUsed, ramTotal),
    vram: percent(vramUsed, vramTotal),
  };
}

// Each monitor's checkbox lives in the Advanced tab, on by default. A workflow
// saved before the checkboxes has no value, and then the monitor still shows.
const SYSTEM_MONITOR_ITEMS = [
  ["monitor_cpu", "monitorCpu"],
  ["monitor_disk", "monitorDisk"],
  ["monitor_ram", "monitorRam"],
  ["monitor_vram", "monitorVram"],
];

function syncSystemMonitors(node) {
  const state = node?._h3t;
  if (!state?.monitorCpu) return;
  for (const [name, key] of SYSTEM_MONITOR_ITEMS) {
    const item = state[key];
    if (!item) continue;
    item.hidden = widget(node, name)?.value === false;
  }
}

// A collapsed node, or a tab in the background, shows nothing: neither one
// polls the server. Opening the studio or returning to the tab starts again.
function systemMonitorsVisible(node) {
  const state = node?._h3t;
  if (!state?.monitorCpu || state.collapsed) return false;
  return typeof document === "undefined" || document.hidden !== true;
}

async function refreshSystemMonitors(node) {
  const state = node?._h3t;
  if (!state?.monitorCpu || !systemMonitorsVisible(node)) return;
  try {
    const response = await api.fetchApi(
      `/film_auteur_studio/system_stats?path=${encodeURIComponent(projectPath(node))}`,
      { cache: "no-store" },
    );
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const stats = await response.json();
    if (node._h3t !== state || !state.monitorCpu) return;
    const text = systemMonitorText(stats);
    state.monitorCpu.textContent = text.cpu;
    state.monitorDisk.textContent = text.disk;
    state.monitorRam.textContent = text.ram;
    state.monitorVram.textContent = text.vram;
    state.monitorDisk.title = stats?.disk_path
      ? `Disk space used on ${stats.disk_path}`
      : "Disk space used on the project drive";
    const levels = systemMonitorLevels(stats);
    for (const [name, key] of SYSTEM_MONITOR_ITEMS) {
      const item = state[key];
      if (!item) continue;
      const level = monitorLevel(levels[name.replace("monitor_", "")]);
      if (item.dataset.level !== level) item.dataset.level = level;
    }
  } catch (error) {
    // A stopped server keeps the last reading; the dashes only stand for a
    // value the server could not measure.
  }
}

function stopSystemMonitors(node) {
  const state = node?._h3t;
  if (!state) return;
  // The token invalidates a poll already waiting on the server, so a stop
  // cannot be undone by that poll scheduling the next one.
  state.monitorToken = (state.monitorToken || 0) + 1;
  clearTimeout(state.monitorTimer);
  state.monitorTimer = null;
}

function startSystemMonitors(node) {
  const state = node?._h3t;
  if (!state?.monitorCpu || state.monitorStopped) return;
  if (state.monitorTimer || !systemMonitorsVisible(node)) return;
  const token = (state.monitorToken || 0) + 1;
  state.monitorToken = token;
  const running = () => state.monitorToken === token
    && !state.monitorStopped && systemMonitorsVisible(node);
  const tick = async () => {
    state.monitorTimer = null;
    if (!running()) return;
    await refreshSystemMonitors(node);
    if (!running()) return;
    state.monitorTimer = setTimeout(tick, SYSTEM_MONITOR_REFRESH_MS);
    // The Node test harness must not wait for the next poll.
    state.monitorTimer?.unref?.();
  };
  // The first reading waits one beat, so building a node in a test stays
  // silent; until then the strip shows the dashes it starts with.
  state.monitorTimer = setTimeout(tick, 1000);
  state.monitorTimer?.unref?.();
}

function settingsReturnView(node) {
  return normalizeSettingsReturn(node?._h3t?.settingsReturn);
}

function viewLabel(id) {
  return VIEWS.find((view) => view.id === id)?.label || "Screenwriter";
}

function toggleSettingsView(node) {
  const state = node?._h3t;
  if (!state) return;
  if (state.view === "settings") {
    setView(node, settingsReturnView(node));
  } else {
    state.settingsReturn = state.view;
    setView(node, "settings");
  }
  persistViewState(node);
}

// The view, the settings tab and every card fold are view state: the project
// carries them, so a reload comes back exactly where the editor was left.
function normalizeViewState(project) {
  const view = VIEW_IDS.has(project?.view) ? project.view : "write";
  let tab = typeof project?.tab === "string" ? project.tab : "models";
  if (VIEW_PANES.includes(tab) ? view !== tab : !SETTINGS_TABS.has(tab)) {
    tab = VIEW_PANES.includes(view) ? view : "models";
  }
  const cardOpen = project?.card_open && typeof project.card_open === "object"
    ? project.card_open
    : {};
  const settingsReturn = normalizeSettingsReturn(project?.settings_return);
  return { view, tab, cardOpen, settingsReturn };
}

function adoptViewState(node, project) {
  const state = node?._h3t;
  if (!state) return;
  const next = normalizeViewState(project);
  state.view = next.view;
  state.tab = next.tab;
  state.settingsReturn = next.settingsReturn;
  state.cardOpen = { ...next.cardOpen };
}

function persistViewState(node) {
  const state = node?._h3t;
  if (!state?.project) return;
  state.project.view = state.view;
  state.project.tab = state.tab;
  state.project.settings_return = normalizeSettingsReturn(state.settingsReturn);
  state.project.card_open = { ...(state.cardOpen || {}) };
  scheduleWrite(node);
}

// Put the editor back where the project was left: adopt its view, settings tab
// and card folds, rebuild the Write pane so the folds apply, then show the view.
function restoreViewState(node, project) {
  const state = node?._h3t;
  if (!state?.writePane) return;
  adoptViewState(node, project);
  buildWritePane(node);
  setView(node, state.view);
}

// A shot needs its planned prompt when it has neither the render text nor the
// planned text. Exported so the JS suite covers the rule without a DOM.
function shotsNeedPlannedPrompts(shots) {
  return (shots || []).some((shot) => shot
    && !String(shot.preview_prompt || "").trim()
    && !String(shot.conditioning_prompt || "").trim());
}

// What an ask was made for. A failed preview run must not ask again in a loop,
// so the signature ignores the project's own `updated` timestamp, which moves
// on every publish.
function plannedPromptSignature(shots) {
  return (shots || []).map((shot) => [
    shot?.id || "",
    shot?.description || "",
    shot?.start_state || "",
    shot?.end_state || "",
    shot?.preview_prompt ? "1" : "0",
  ].join("|")).join(";");
}

// Merge the [{id, preview_prompt}] answer the prompt route or the save route
// sends into the editor's project. Both paths use this one helper so the text
// they adopt cannot drift. Returns true when any shot's planned text changed.
function mergePlannedPrompts(project, shots) {
  if (!project || !Array.isArray(shots) || !shots.length) return false;
  const planned = new Map(
    shots.map((shot) => [shot.id, shot.preview_prompt || ""]),
  );
  let changed = false;
  for (const shot of project.shots || []) {
    const text = planned.get(shot.id);
    if (!text || shot.preview_prompt === text) continue;
    shot.preview_prompt = text;
    changed = true;
  }
  return changed;
}

// Ask the node to build the prompt each shot would be fed, without a render.
// The project and this node's settings are posted to the node's prompt route,
// which records the exact text and returns it. No ComfyUI queue job is created
// and no model is loaded, so the prompts are available before the Models tab is
// set up. Only the Shot List's Build prompts button and Re-plan ask for them.
async function requestPlannedPrompts(node, { force = false, always = false } = {}) {
  const state = node?._h3t;
  if (!state?.project || state.busy || state.promptPreviewPending) return false;
  const shots = state.project.shots || [];
  if (!shots.length) return false;
  if (!always && !shotsNeedPlannedPrompts(shots)) return false;
  const signature = plannedPromptSignature(shots);
  if (!force && state.promptPreviewAsked === signature) return false;
  // A publish can replace the film while the node builds these prompts. The
  // answer describes the ask, so adopt it only while the plan is the same; a
  // replaced film reuses the shot ids.
  const write = JSON.stringify(canonicalValue(state.project?.write ?? null));
  state.promptPreviewPending = true;
  try {
    const response = await api.fetchApi("/film_auteur_studio/projects/prompts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        project: state.project,
        settings: collectWorkingSettings(node),
      }),
    });
    const payload = await readJson(response);
    if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
    if (write !== JSON.stringify(canonicalValue(state.project?.write ?? null))
        || signature !== plannedPromptSignature(state.project?.shots || [])) {
      return false;
    }
    if (!mergePlannedPrompts(state.project, payload.shots)) return false;
    state.promptPreviewAsked = signature;
    // writeProject schedules the project-file save, so the planned text is on
    // disk too; the pane is redrawn because its rows show the new text.
    writeProject(node);
    renderShotsPane(node);
    return true;
  } catch (error) {
    console.error("[FilmAuteurStudio] planned prompt request failed", error);
    return false;
  } finally {
    state.promptPreviewPending = false;
  }
}

function setView(node, view) {
  const state = node?._h3t;
  if (!state) return;
  state.view = VIEW_IDS.has(view) ? view : "write";
  if (state.root) state.root.dataset.view = state.view;
  if (state.settingsButton) {
    const open = state.view === "settings";
    const label = open ? `Back to ${viewLabel(settingsReturnView(node))}` : "Settings";
    state.settingsButton.setAttribute("aria-pressed", open ? "true" : "false");
    state.settingsButton.title = label;
    state.settingsButton.setAttribute("aria-label", label);
  }
  if (VIEW_PANES.includes(state.view)) {
    // References, Storyboards and Shots are panes that used to live behind the
    // settings tab bar; the view selects them directly.
    state.tab = state.view;
    renderTabs(node);
  } else if (state.view === "settings" && VIEW_PANES.includes(state.tab)) {
    state.tab = "models";
    renderTabs(node);
  }
  for (const button of state.viewButtons || []) {
    const active = button.dataset.view === state.view ? "1" : "0";
    button.dataset.active = active;
    const wrap = button.closest?.(".h3t-view-wrap");
    if (wrap) wrap.dataset.active = active;
  }
  if (state.view === "write") syncWritePane(node);
  scheduleDraw(node);
}

function syncWritePane(node) {
  const state = node?._h3t;
  if (!state) return;
  for (const editor of state.writeEditors || []) {
    try {
      editor.refresh?.();
    } catch (error) {
      console.warn("[FilmAuteurStudio] could not refresh the Write tab:", error);
    }
  }
}

function readJsonList(node, name) {
  const widgetItem = widget(node, name);
  try {
    const value = JSON.parse(String(widgetItem?.value || "[]"));
    return Array.isArray(value) ? value : [];
  } catch (error) {
    return [];
  }
}

function writeJsonList(node, name, value) {
  const widgetItem = widget(node, name);
  if (!widgetItem) return;
  widgetItem.value = JSON.stringify(value);
  widgetItem.callback?.(widgetItem.value, app.canvas, node);
  node.setDirtyCanvas?.(true, true);
  writeProject(node);
}

function composeCastDescription(entry, fields) {
  const craft = entry?.craft || {};
  const lines = (fields || [])
    .filter((field) => {
      const value = craft[field.name];
      return value !== undefined && value !== null && value !== "";
    })
    .map((field) => `${field.name}: ${craft[field.name]}`);
  const details = String(entry?.details ?? entry?.description ?? "").trim();
  if (!lines.length) return details;
  return details ? `${details}\n${lines.join("\n")}` : lines.join("\n");
}

function writeRows(node, names) {
  const box = el("div", "h3t-write-list");
  for (const name of names) {
    const widgetItem = widget(node, name);
    if (widgetItem) box.appendChild(buildControl(node, widgetItem));
  }
  return box;
}

function writeCard(title) {
  const card = el("div", "h3t-write-card");
  card.appendChild(el("b", "", title));
  return card;
}

// Screenplay Settings and Story Builder fold away, and the state follows the
// node instance while the pane is rebuilt.
function makeCollapsible(card, node, key) {
  // The fold rule is scoped to this class: plain cards have no head to reopen them.
  card.classList.add("h3t-collapsible");
  const label = card.querySelector("b");
  const title = label?.textContent || "";
  const head = el("button", "h3t-card-head", "");
  head.type = "button";
  const state = (node._h3t.cardOpen = node._h3t.cardOpen || {});
  const setOpen = (open, persist = true) => {
    state[key] = open;
    card.classList.toggle("open", open);
    head.textContent = (open ? "\u25be " : "\u25b8 ") + title;
    head.setAttribute("aria-expanded", open ? "true" : "false");
    if (persist) persistViewState(node);
  };
  head.addEventListener("click", (event) => {
    event.preventDefault();
    setOpen(!card.classList.contains("open"));
  });
  if (label) card.replaceChild(head, label);
  else card.prepend(head);
  // The first call restores the saved fold: it must not write it back.
  setOpen(state[key] !== false, false);
  return card;
}


// The Screenwriter's quick-bar chips: each cast entry inserts its cue or
// heading into the raw script at the cursor.
function castCueText(kind, entry) {
  const name = String(entry?.name || "").trim();
  if (!name) return "";
  if (kind === "characters" || kind === "props") return `\n${name.toUpperCase()}\n`;
  if (kind === "locations") {
    const where = String(entry?.int_ext || "INT");
    const when = String(entry?.time_of_day || "DAY");
    return `\n${where}. ${name.toUpperCase()} - ${when}\n`;
  }
  return "";
}

function insertScriptText(node, text) {
  const area = node._h3t?.writePane?.querySelector("textarea.h3t-script-text");
  if (area) {
    const start = area.selectionStart ?? area.value.length;
    const end = area.selectionEnd ?? area.value.length;
    area.value = area.value.slice(0, start) + text + area.value.slice(end);
    area.selectionStart = area.selectionEnd = start + text.length;
    area.focus();
    area.dispatchEvent(new Event("input", { bubbles: true }));
    return;
  }
  const widgetItem = widget(node, "write_raw_script");
  if (!widgetItem) return;
  widgetItem.value = String(widgetItem.value || "") + text;
  widgetItem.callback?.(widgetItem.value, app.canvas, node);
  node.setDirtyCanvas?.(true, true);
  writeProject(node);
  for (const editor of node._h3t?.writeEditors || []) {
    if (editor.writePane) editor.refresh?.();
  }
}

// The screenplay the manual lists are checked against. Script Mode's text is
// the screenplay when Text File is on, Story Builder's last written screenplay
// when Story Builder is on, otherwise Raw script; a locked write record covers
// a project whose editor box has already been cleared.
function castScriptText(node) {
  const mode = String(widget(node, "script_override_mode")?.value || "off").trim().toLowerCase();
  if (mode === "story") return String(node?._h3t?.project?.write?.script || "");
  const override = String(widget(node, "script_override_text")?.value || "");
  if (mode === "text" && override.trim()) return override;
  const raw = String(widget(node, "write_raw_script")?.value || "");
  if (raw.trim()) return raw;
  return String(node?._h3t?.project?.write?.script || "");
}

function emptyCastEntry(kind) {
  if (kind === "characters") return { name: "", details: "", craft: {}, description: "" };
  if (kind === "props") return { name: "", description: "" };
  return { int_ext: "INT", name: "", time_of_day: "DAY", description: "" };
}

// The Setting list is the Screenwriter's: its presets, with a saved name kept
// as an extra entry so projects written before the list still open.
const CUSTOM_SETTING = "\u2026custom";

function locationSettingChoices(choices, current) {
  const options = Array.from(choices || []);
  if (current && !options.includes(current)) options.unshift(current);
  return options;
}

function buildCastEditor(node, kind) {
  const config = {
    characters: { widget: "write_characters_json", title: "Characters" },
    props: { widget: "write_props_json", title: "Props" },
    locations: { widget: "write_locations_json", title: "Locations" },
  }[kind];
  config.empty = () => emptyCastEntry(kind);
  const card = writeCard(config.title);
  const listBox = el("div", "h3t-write-list");
  card.appendChild(listBox);
  let rendered = null;
  let fields = readJsonList(node, "write_craft_fields");
  if (!fields.length) {
    // A workflow saved before the fields were populated restores its old empty
    // widget over the new default. Hydrate the widget once from the schema so
    // the Character Craft fields persist with the next save.
    try {
      const parsed = JSON.parse(String(declaredInputOptions(
        node, "write_craft_fields")?.default || "[]"));
      if (Array.isArray(parsed)) fields = parsed;
    } catch (error) {
      fields = [];
    }
    if (fields.length) {
      const fieldWidget = widget(node, "write_craft_fields");
      if (fieldWidget) {
        fieldWidget.value = JSON.stringify(fields);
        fieldWidget.callback?.(fieldWidget.value, app.canvas, node);
      }
    }
  }
  const choices = readJsonList(node, "write_setting_choices");

  const chipBox = el("div", "h3t-write-chips");
  const renderChips = (list) => {
    chipBox.innerHTML = "";
    for (const entry of list) {
      const cue = castCueText(kind, entry);
      if (!cue) continue;
      const chip = el("button", "h3t-chip", "");
      chip.type = "button";
      const icon = kind === "characters"
        ? "\u{1f464} "
        : (kind === "props" ? "\u{1f4e6} " : "\u{1f4cd} ");
      chip.textContent = icon + cue.trim();
      chip.title = kind === "characters"
        ? "Insert this character cue into the raw script"
        : (kind === "props"
          ? "Insert this prop into the raw script"
          : "Insert this location heading into the raw script");
      chip.addEventListener("click", () => insertScriptText(node, cue));
      chipBox.appendChild(chip);
    }
    chipBox.style.display = chipBox.childNodes.length ? "" : "none";
  };

  const commit = (list) => {
    writeJsonList(node, config.widget, list);
    rendered = JSON.stringify(list);
    renderChips(list);
  };

  const draw = () => {
    listBox.innerHTML = "";
    const list = readJsonList(node, config.widget);
    rendered = JSON.stringify(list);
    renderChips(list);
    list.forEach((entry, index) => {
      const cardRow = el("div", "h3t-write-entry");
      const top = el("div", "h3t-write-entry-row");
      const note = el("div", "h3t-write-entry-note", "");
      const showCastConflict = (name) => {
        note.textContent = `"${name}" is already added; edit that entry instead.`;
        note.style.display = "block";
        cardRow.dataset.conflict = "1";
      };
      const clearCastConflict = () => {
        note.textContent = "";
        note.style.display = "none";
        delete cardRow.dataset.conflict;
      };
      let settingSelect = null;

      if (kind === "locations") {
        // The preset dropdown is the main way to name a setting; "Custom setting…"
        // reveals a text field for a name the list does not carry.
        const name = el("select", "h3t-select");
        name.title = "Setting";
        const unset = el("option", "", "Setting…");
        unset.value = "";
        if (!entry?.name) unset.selected = true;
        name.appendChild(unset);
        for (const option of locationSettingChoices(choices, String(entry?.name || ""))) {
          const choice = el("option", "", option);
          choice.value = option;
          if (entry?.name === option) choice.selected = true;
          name.appendChild(choice);
        }
        const custom = el("option", "", "Custom setting…");
        custom.value = CUSTOM_SETTING;
        name.appendChild(custom);
        name.value = String(entry?.name || "");
        const customRow = el("div", "h3t-write-entry-row");
        customRow.style.display = "none";
        const customInput = el("input", "h3t-input h3t-custom-name");
        customInput.placeholder = "Location name";
        customInput.title = "Location name not in the Setting list";
        customInput.value = String(entry?.name || "");
        let acceptedName = String(entry?.name || "");
        customInput.addEventListener("input", () => {
          clearCastConflict();
          list[index].name = customInput.value;
          commit(list);
        });
        customInput.addEventListener("change", () => {
          const result = resolveCastName("locations", list, index, customInput.value, castScriptText(node));
          if (result.conflict) {
            customInput.value = acceptedName;
            list[index].name = acceptedName;
            showCastConflict(result.conflict);
            commit(list);
            return;
          }
          customInput.value = result.name;
          list[index].name = result.name;
          acceptedName = result.name;
          clearCastConflict();
          commit(list);
        });
        customRow.appendChild(customInput);
        name.addEventListener("change", () => {
          if (name.value === CUSTOM_SETTING) {
            customRow.style.display = "";
            customInput.focus();
            return;
          }
          const conflict = castNameConflict("locations", list, index, name.value, castScriptText(node));
          if (conflict) {
            name.value = acceptedName;
            list[index].name = acceptedName;
            showCastConflict(conflict);
            commit(list);
            return;
          }
          customRow.style.display = "none";
          list[index].name = name.value;
          acceptedName = name.value;
          customInput.value = name.value;
          clearCastConflict();
          commit(list);
        });
        settingSelect = name;
        cardRow.appendChild(customRow);
      } else {
        const name = el("input", "h3t-input h3t-name");
        name.placeholder = config.title.slice(0, -1) + " name";
        name.value = String(entry?.name || "");
        let acceptedName = String(entry?.name || "");
        name.addEventListener("input", () => {
          clearCastConflict();
          list[index].name = name.value;
          commit(list);
        });
        name.addEventListener("change", () => {
          const result = resolveCastName(kind, list, index, name.value, castScriptText(node));
          if (result.conflict) {
            name.value = acceptedName;
            list[index].name = acceptedName;
            showCastConflict(result.conflict);
            commit(list);
            return;
          }
          name.value = result.name;
          list[index].name = result.name;
          acceptedName = result.name;
          clearCastConflict();
          commit(list);
        });
        name.addEventListener("keydown", (event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            name.blur();
          }
        });
        top.appendChild(name);
      }

      if (kind === "locations") {
        const where = el("select", "h3t-select");
        const whereOptions = ["INT", "EXT"];
        const savedWhere = String(entry?.int_ext || "INT");
        if (!whereOptions.includes(savedWhere)) whereOptions.push(savedWhere);
        for (const option of whereOptions) {
          const node_ = el("option", "", option);
          node_.value = option;
          where.appendChild(node_);
        }
        where.value = String(entry?.int_ext || "INT");
        where.title = "Interior or exterior";
        where.addEventListener("change", () => {
          list[index].int_ext = where.value;
          commit(list);
        });

        const tod = el("select", "h3t-select");
        for (const option of ["DAY", "NIGHT", "MORNING", "EVENING", "DUSK", "DAWN", "CONTINUOUS", "LATER"]) {
          const node_ = el("option", "", option);
          node_.value = option;
          tod.appendChild(node_);
        }
        tod.value = String(entry?.time_of_day || "DAY");
        tod.title = "Time of day";
        tod.addEventListener("change", () => {
          list[index].time_of_day = tod.value;
          commit(list);
        });
        top.appendChild(where);
        if (settingSelect) top.appendChild(settingSelect);
        top.appendChild(tod);
      }
      cardRow.appendChild(top);

      if (kind === "characters") {
        const details = el("input", "h3t-input");
        details.placeholder = "Description";
        details.value = String(entry?.details ?? entry?.description ?? "");
        details.addEventListener("input", () => {
          list[index].details = details.value;
          list[index].description = composeCastDescription(list[index], fields);
          commit(list);
        });
        top.appendChild(details);

        let panel = null;
        if (fields.length) {
          const craftButton = el("button", "", "⚙");
          craftButton.type = "button";
          craftButton.title = "Character Craft details";
          top.appendChild(craftButton);

          panel = el("div", "h3t-write-craft");
          panel.style.display = "none";
          craftButton.addEventListener("click", () => {
            panel.style.display = panel.style.display === "none" ? "" : "none";
          });
          for (const field of fields) {
            const line = el("label", "");
            line.appendChild(el("span", "", field.name));
            let control;
            if (field.kind === "select") {
              control = el("select", "h3t-select");
              for (const option of field.options || []) {
                const node_ = el("option", "", String(option));
                node_.value = String(option);
                control.appendChild(node_);
              }
            } else {
              control = el("input", "h3t-input");
              if (field.kind === "int") control.type = "number";
            }
            const currentValue = () => {
              const craft = list[index].craft || {};
              return craft[field.name] !== undefined ? craft[field.name] : field.default;
            };
            const store = (value) => {
              list[index].craft = list[index].craft || {};
              list[index].craft[field.name] = value;
              list[index].description = composeCastDescription(list[index], fields);
              commit(list);
            };
            // Opening a field counts as setting it, so choosing the value it
            // already showed (the default) still reaches the description.
            const recordCurrent = () => {
              const craft = list[index].craft || {};
              if (craft[field.name] === undefined) store(currentValue());
            };
            control.value = String(currentValue() ?? "");
            if (field.kind === "int") {
              control.addEventListener("input", () => {
                const parsed = parseInt(control.value, 10);
                store(Number.isFinite(parsed) ? parsed : field.default);
              });
            } else {
              control.addEventListener("change", () => store(control.value));
            }
            control.addEventListener("pointerdown", recordCurrent);
            control.addEventListener("focus", recordCurrent);
            line.appendChild(control);
            panel.appendChild(line);
          }
        }
        if (panel) cardRow.appendChild(panel);
      } else {
        const description = el("input", "h3t-input");
        description.placeholder = "Description";
        description.value = String(entry?.description || "");
        description.addEventListener("input", () => {
          list[index].description = description.value;
          commit(list);
        });
        cardRow.appendChild(description);
      }

      const remove = el("button", "", "✕");
      remove.type = "button";
      remove.title = "Remove this " + config.title.slice(0, -1).toLowerCase();
      remove.addEventListener("click", () => {
        list.splice(index, 1);
        commit(list);
        draw();
      });
      // Always the visible name row (or INT/EXT · Setting · DAY): the location's
      // custom-name row is added first and starts hidden, so a querySelector for
      // the first row would bury the button inside it.
      top.appendChild(remove);
      cardRow.appendChild(note);
      listBox.appendChild(cardRow);
    });
    const add = el("button", "h3t-lora-add", "+ Add " + config.title.slice(0, -1));
    add.type = "button";
    add.addEventListener("click", () => {
      const list2 = readJsonList(node, config.widget);
      list2.push(config.empty());
      commit(list2);
      draw();
    });
    listBox.appendChild(add);
  };

  draw();
  card.appendChild(chipBox);
  node._h3t.writeEditors.push({
    writePane: true,
    refresh: () => {
      const now = JSON.stringify(readJsonList(node, config.widget));
      if (now !== rendered) draw();
    },
  });
  return card;
}

function buildLoraList(node, widgetName, label) {
  const container = el("div", "h3t-lora-list");
  const fileWidget = widget(node, "turbo_lora");
  const rawOptions = fileWidget?.options?.values;
  const options = Array.isArray(rawOptions) ? rawOptions.map(String) : ["none"];
  let rendered = null;
  const commit = (list) => {
    writeJsonList(node, widgetName, list);
    rendered = JSON.stringify(list);
  };
  const draw = () => {
    container.innerHTML = "";
    const list = readJsonList(node, widgetName);
    rendered = JSON.stringify(list);
    list.forEach((row, index) => {
      const line = el("div", "h3t-lora-row");
      const select = el("select", "h3t-select");
      for (const option of options) {
        const choice = el("option", "", option);
        choice.value = option;
        select.appendChild(choice);
      }
      select.value = String(row?.name || "none");
      select.addEventListener("change", () => {
        list[index].name = select.value;
        commit(list);
      });
      const strength = el("input", "h3t-input");
      strength.type = "number";
      strength.step = "0.01";
      strength.title = "LoRA strength";
      strength.value = String(row?.strength ?? 1.0);
      strength.addEventListener("change", () => {
        const value = Number(strength.value);
        if (Number.isFinite(value)) {
          list[index].strength = value;
          commit(list);
        }
      });
      const remove = el("button", "", "✕");
      remove.type = "button";
      remove.title = "Remove this LoRA";
      remove.addEventListener("click", () => {
        list.splice(index, 1);
        commit(list);
        draw();
      });
      line.appendChild(select);
      line.appendChild(strength);
      line.appendChild(remove);
      container.appendChild(line);
    });
    const add = el("button", "h3t-lora-add", "+ Add " + label);
    add.type = "button";
    add.addEventListener("click", () => {
      const list2 = readJsonList(node, widgetName);
      list2.push({ name: "none", strength: 1.0 });
      commit(list2);
      draw();
    });
    container.appendChild(add);
  };
  draw();
  node._h3t.writeEditors.push({
    refresh: () => {
      const now = JSON.stringify(readJsonList(node, widgetName));
      if (now !== rendered) draw();
    },
  });
  return container;
}

function buildModelsPane(node) {
  const pane = el("div", "h3t-pane");
  pane.dataset.tab = "models";

  const files = el("div", "h3t-write-grid");
  const modelCard = writeCard("Model files");
  modelCard.appendChild(writeRows(node, [
    "video_model", "image_model_file", "h3_helper_clip",
    "h3_helper_vae_file", "h3_helper_audio_vae_file", "h3_clip", "text_clip",
    "video_vae_file", "image_vae_file", "audio_vae_file", "controlnet_file",
  ]));
  const loadCard = writeCard("Loading");
  loadCard.appendChild(writeRows(node, [
    "model_type", "weight_dtype", "distribution_mode", "manual_unet_device",
    "manual_clip_device", "manual_vae_device", "model_attention_backend",
  ]));
  files.append(modelCard, loadCard);
  pane.appendChild(files);

  const loras = el("div", "h3t-write-grid");
  const videoCard = writeCard("Video LoRAs");
  videoCard.appendChild(writeRows(node, ["turbo_lora", "turbo_lora_strength"]));
  videoCard.appendChild(el("div", "h3t-section", "Look LoRAs, applied after the turbo LoRA in order"));
  videoCard.appendChild(buildLoraList(node, "video_loras_json", "LoRA"));

  const passCard = writeCard("Upscale and 360 LoRAs");
  passCard.appendChild(el("div", "h3t-section", "Upscale pass (after the video LoRAs)"));
  passCard.appendChild(writeRows(node, ["upscale_lora", "upscale_lora_strength"]));
  passCard.appendChild(el("div", "h3t-section", "360 location references (turbo + this only)"));
  passCard.appendChild(writeRows(node, ["location_lora", "location_lora_strength"]));

  const imageCard = writeCard("Image LoRAs");
  imageCard.appendChild(el("div", "h3t-section", "Applied to the image model for stills"));
  imageCard.appendChild(buildLoraList(node, "image_loras_json", "LoRA"));

  loras.append(videoCard, passCard, imageCard);
  pane.appendChild(loras);
  // The pane is in the document on the next turn: the refreshed choices
  // replace the ones this build drew, including the control's list.
  setTimeout(() => void refreshTextModelChoices(node), 0);
  return pane;
}


const WRITE_PREVIEW_EMPTY = "The writer has not written a script yet. Press "
  + "Write/Process Screenplay, or type into the writer box to preview it here.";
const STORY_PREVIEW_EMPTY = "The Story Builder has not written a script yet. Press "
  + "Write/Process Screenplay to build one.";

// The Write tab's page viewer runs the Screenwriter's own formatter, so the
// two previews can never drift apart. A formatted override file is shown as it
// was written: keeping its own indentation, blank lines and block spacing.
function writePreviewHtml(rawText, preserveFormatting = false, empty = WRITE_PREVIEW_EMPTY) {
  return screenplayPreviewHtml(rawText, empty, { preserveFormatting });
}

// Which screenplay the Live preview shows. A script typed into Raw script is the
// film's own: the page keeps it exactly as it was typed, in its own screenplay
// formatting, even after Write/Process Screenplay runs (that run only plans the
// typed script's shots and beats). The writer's stored screenplay fills the page
// when the LLM randomly invented one (Writer mode with a blank Raw script),
// when Story Builder wrote one, or when Text File or Audio File supplied it.
function writePreviewScript(node, stored, typing) {
  const raw = String(widget(node, "write_raw_script")?.value || "");
  const mode = String(widget(node, "script_override_mode")?.value || "off")
    .trim().toLowerCase();
  const story = mode === "story";
  const overrideText = mode === "text"
    ? String(widget(node, "script_override_text")?.value || "")
    : "";
  const override = story || (mode === "text"
    ? Boolean(linkedOrigin(node, "script_override") || overrideText.trim())
    : mode === "audio" && Boolean(linkedOrigin(node, "audio_override")));
  // Typing follows the keys only while no Script Mode source supplies the script.
  if (typing && !override) return raw;
  // Writer, or Text File left empty (the writer falls back to raw_script then).
  if (!override && raw.trim()) return raw;
  if (stored) return String(stored);
  // Before the first write, a loaded Text File is the page.
  if (overrideText.trim()) return overrideText;
  // Story Builder ignores the Raw Script box, even before its first write.
  return story ? "" : raw;
}

// A screenplay supplied through Script Mode's Text File is the author's page:
// show its own line spacing and block layout instead of re-indenting it.
function previewKeepsFormatting(node, stored) {
  const mode = String(widget(node, "script_override_mode")?.value || "")
    .trim().toLowerCase();
  if (mode !== "text") return false;
  const override = String(widget(node, "script_override_text")?.value || "");
  return Boolean(override.trim() || stored);
}

// A write replaces the film: the server retires the previous screenplay's
// timeline and generated media. Ask first when there is work to lose.
function requestWrite(node) {
  const state = node?._h3t;
  if (!state) return;
  const project = state.project || {};
  const shots = Array.isArray(project.shots) ? project.shots : [];
  const assets = project.assets && typeof project.assets === "object"
    ? project.assets : {};
  const hasMedia = Object.values(assets).some((value) =>
    Array.isArray(value)
    && value.some((asset) => asset && (asset.file || asset.url)));
  if (!shots.length && !hasMedia) {
    void queueNodeAction(node, "write");
    return;
  }
  openConfirm(node, {
    title: "Write a new screenplay?",
    body: "This replaces the film. The current timeline, edited shots, rendered"
      + " clips, references, storyboards and voices are cleared from the project"
      + " and its folders; exports are kept. This cannot be undone.",
    confirmLabel: "Write new screenplay",
    onConfirm: () => {
      closeConfirm(node);
      void queueNodeAction(node, "write");
    },
  });
}

// The Screenplay Settings card alone, so the Write tab test can build it
// without the rest of the pane (the assets and the writer box need a project).
function screenplaySettingsCard(node) {
  const card = writeCard("Screenplay Settings");
  const list = writeRows(node, SCREENPLAY_SETTINGS);
  card.appendChild(list);
  // The folder button belongs to the Script Mode row, so it is drawn only when
  // that row is present and can carry the button to the dropdown's right.
  const modeRow = [...(list.children || [])].find(
    (row) => row?.dataset?.widget === "script_override_mode",
  );
  if (modeRow) buildScriptSourceControl(node, modeRow);
  return card;
}

function buildWritePane(node) {
  const state = node?._h3t;
  const pane = state?.writePane;
  if (!pane) return;
  pane.innerHTML = "";
  let typed = false;
  // Keep the LoRA list refreshers the Models pane registered; this pane only
  // adds its own preview and cast refreshers.
  state.writeEditors = (state.writeEditors || []).filter((editor) => !editor.writePane);

  const bar = el("div", "h3t-generate");
  const button = el("button", "h3t-gen-btn", "Write/Process Screenplay");
  button.type = "button";
  button.title = "Queue only the writing pass; the film's shots are not rendered";
  button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    typed = false;
    void requestWrite(node);
  });
  bar.appendChild(button);
  const status = el("span", "h3t-gen-status", "");
  bar.appendChild(status);
  state.generateStatus.write = status;
  pane.appendChild(bar);


  const settingsGrid = el("div", "h3t-write-grid");
  const settingsCard = screenplaySettingsCard(node);
  const storyCard = writeCard("Story Builder");
  storyCard.appendChild(writeRows(node, [
    "write_story_genre", "write_story_structure", "write_story_flow",
    "write_story_period", "write_story_premise", "write_story_duration",
  ]));
  makeCollapsible(settingsCard, node, "write-settings");
  makeCollapsible(storyCard, node, "write-story");
  settingsGrid.append(settingsCard, storyCard);
  pane.appendChild(settingsGrid);

  // Characters, Props and Locations fold together as one Assets group.
  const assetsCard = writeCard("Assets");
  assetsCard.style.gridColumn = "1 / -1";
  const castGrid = el("div", "h3t-write-grid");
  castGrid.append(
    buildCastEditor(node, "characters"),
    buildCastEditor(node, "props"),
    buildCastEditor(node, "locations"),
  );
  assetsCard.appendChild(castGrid);
  makeCollapsible(assetsCard, node, "assets");
  pane.appendChild(assetsCard);

  const writerGrid = el("div", "h3t-write-grid");
  const writerCard = writeCard("Writer");
  // The screenplay box is the page the writer types on: full pane width, above
  // the preview instead of sharing a two-column row.
  writerCard.style.gridColumn = "1 / -1";
  writerCard.appendChild(writeRows(node, ["write_raw_script"]));
  makeCollapsible(writerCard, node, "writer");
  const previewCard = writeCard("Live preview");
  // A formatted page is letter width, so it takes the pane's full width
  // instead of sharing a two-column row.
  previewCard.style.gridColumn = "1 / -1";
  const preview = el("div", "h3t-write-preview", "");
  const syncPreview = (typing) => {
    if (typing) typed = true;
    const stored = node._h3t.project?.write?.script;
    const mode = String(widget(node, "script_override_mode")?.value || "off")
      .trim().toLowerCase();
    preview.innerHTML = writePreviewHtml(
      writePreviewScript(node, stored, typed),
      previewKeepsFormatting(node, stored),
      mode === "story" ? STORY_PREVIEW_EMPTY : WRITE_PREVIEW_EMPTY,
    );
  };
  previewCard.appendChild(preview);
  writerGrid.append(writerCard, previewCard);
  // The Live preview page runs to the bottom of the node: the Writer card keeps
  // its own height and the preview takes whatever the pane has left.
  writerGrid.style.flex = "1 1 auto";
  writerGrid.style.minHeight = "0";
  writerGrid.style.alignItems = "stretch";
  writerGrid.style.gridTemplateRows = "auto minmax(0, 1fr)";
  previewCard.style.flex = "1 1 auto";
  previewCard.style.minHeight = "0";
  pane.appendChild(writerGrid);
  (writerCard.querySelector("textarea.h3t-script-text")
    || writerCard.querySelector("textarea"))
    ?.addEventListener("input", () => syncPreview(true));
  state.writeEditors.push({
    writePane: true,
    refresh: () => syncPreview(false),
  });
  syncPreview(false);
}

// The input's declared type, from the same node schema the frontend builds the
// widgets from. The widget's own options cannot answer this: a float may carry
// any step, or none at all.
function declaredInputSpec(node, name) {
  const data = node?.constructor?.nodeData || node?.nodeData || {};
  return data?.input?.required?.[name] ?? data?.input?.optional?.[name];
}

function declaredInputOptions(node, name) {
  const spec = declaredInputSpec(node, name);
  return Array.isArray(spec) ? spec[1] : spec;
}

function declaredInputType(node, name) {
  const spec = declaredInputSpec(node, name);
  const type = Array.isArray(spec) ? spec[0] : spec?.type;
  return typeof type === "string" ? type.toUpperCase() : "";
}

// True when a number field holds a count. INT and FLOAT share type "number" in
// the widget, so the schema decides; a declared whole step is the fallback for
// a build that does not expose it. Anything else keeps its decimals.
function isWholeNumberWidget(node, widgetItem) {
  const declared = declaredInputType(node, widgetItem?.name);
  if (declared) return declared === "INT" || declared === "INTEGER";
  const step = Number(widgetItem?.options?.step);
  return Number.isFinite(step) && step >= 1;
}

function buildControl(node, widgetItem) {
  const row = el("div", "h3t-row");
  row.dataset.widget = widgetItem.name;
  const label = el("label", "h3t-label", controlLabelText(node, widgetItem));
  if (widgetItem.options?.tooltip) row.title = widgetItem.options.tooltip;
  const rawValues = typeof widgetItem.options?.values === "function"
    ? widgetItem.options.values()
    : widgetItem.options?.values;
  const options = Array.isArray(rawValues) ? rawValues : null;
  let input;
  let read = () => widgetItem.value;
  const write = (value) => {
    widgetItem.value = value;
    widgetItem.callback?.(value, app.canvas, node);
    node.setDirtyCanvas?.(true, true);
    if (node._h3t) {
      scheduleDraw(node);
      syncSystemMonitors(node);
    }
    if (widgetItem.name === "transition_mode") updateHeader(node);
    if (widgetItem.name === "seed" && node._h3t?.paneShots) renderShotsPane(node);
    if (["aspect_ratio", "megapixels", "scale_to_megapixels", "upscale_mode",
      "latent_upscale_model", "upscaling_mode", "image_aspect_ratio",
      "image_megapixels"].includes(widgetItem.name)) {
      syncControlLabels(node);
    }
  };

  if (typeof widgetItem.value === "boolean" || widgetItem.type === "toggle") {
    input = el("input", "h3t-check");
    input.type = "checkbox";
    input.checked = Boolean(widgetItem.value);
    input.addEventListener("change", () => write(input.checked));
    read = () => Boolean(widgetItem.value);
  } else if (options) {
    input = el("select", "h3t-select");
    for (const option of options) {
      const choice = el("option", "", String(option));
      choice.value = String(option);
      input.appendChild(choice);
    }
    input.value = String(widgetItem.value);
    input.addEventListener("change", () => write(input.value));
    read = () => String(widgetItem.value);
  } else if (typeof widgetItem.value === "number") {
    input = el("input", "h3t-input");
    input.type = "number";
    if (widgetItem.options?.min !== undefined) input.min = String(widgetItem.options.min);
    if (widgetItem.options?.max !== undefined) input.max = String(widgetItem.options.max);
    // Only a count is rounded. A float keeps the decimals the user typed, and
    // its field accepts hundredths, so 1.3 and 1.4 stay 1.3 and 1.4.
    const whole = isWholeNumberWidget(node, widgetItem);
    const declared = Number(widgetItem.options?.step);
    const finer = Number.isFinite(declared) && declared > 0 && declared < 0.01;
    input.step = whole ? "1" : String(finer ? declared : 0.01);
    input.value = String(widgetItem.value);
    input.addEventListener("change", () => {
      const parsed = Number(input.value);
      if (!Number.isFinite(parsed)) return;
      write(whole ? Math.round(parsed) : parsed);
    });
    read = () => Number(widgetItem.value);
  } else {
    const multiline = Boolean(widgetItem.options?.multiline)
      || ["prompt_text", "story_beats_text", "manual_face_boxes",
        "write_raw_script", "script_override_text"].includes(widgetItem.name);
    input = el(multiline ? "textarea" : "input", multiline ? "h3t-text" : "h3t-input");
    if (widgetItem.name === "write_raw_script" && multiline) input.classList.add("h3t-script-text");
    if (multiline) {
      input.value = String(widgetItem.value ?? "");
      input.addEventListener("input", () => {
        write(input.value);
        if (["prompt_text", "story_beats_text"].includes(widgetItem.name)) schedulePlan(node);
      });
    } else {
      input.value = String(widgetItem.value ?? "");
      input.addEventListener("change", () => write(input.value));
    }
    read = () => String(widgetItem.value ?? "");
  }

  if (["prompt_text", "story_beats_text", "manual_face_boxes"].includes(widgetItem.name)) {
    row.classList.add("wide");
  }
  const syncLabel = () => {
    const text = controlLabelText(node, widgetItem);
    if (label.textContent !== text) label.textContent = text;
  };
  const sync = () => {
    const value = read();
    if (input.type === "checkbox") input.checked = Boolean(value);
    else if (input.tagName === "SELECT" || input.type === "text" || input.type === "number") {
      const text = String(value ?? "");
      if (input.value !== text) input.value = text;
    } else if (input.value !== String(value ?? "")) {
      input.value = String(value ?? "");
    }
    syncLabel();
  };
  row.appendChild(label);
  row.appendChild(input);
  node._h3t.controls.push({ widgetItem, sync, labelSync: syncLabel });
  return row;
}

function syncControlLabels(node) {
  for (const control of node?._h3t?.controls || []) {
    try {
      control.labelSync?.();
    } catch {
      // A label whose widget left the schema cannot break the other labels.
    }
  }
}

function sourceFileLabel(path) {
  const raw = String(path || "").trim();
  if (!raw) return "";
  return raw.split(/[\\/]/).pop() || raw;
}

const SCRIPT_MODE_LABELS = Object.freeze({
  off: "Writer",
  story: "Story Builder",
  text: "Text File",
  audio: "Audio File",
});

// The selected choice carries the loaded source's name, so the dropdown itself
// shows which file will be used without opening anything else. The labels map
// is optional: Audio Drive uses the option text it drew.
function labelSourceModeSelect(select, mode, name, labels = null) {
  if (!select) return;
  const current = String(mode || "").trim().toLowerCase();
  const suffix = String(name || "").trim();
  const choices = select.options ? [...select.options] : [...(select.children || [])];
  for (const choice of choices) {
    if (!choice) continue;
    const value = String(choice.value || "").trim().toLowerCase();
    const base = choice.dataset?.baseLabel
      || (labels?.[value])
      || String(choice.textContent || "");
    if (choice.dataset) choice.dataset.baseLabel = base;
    choice.textContent = value === current && suffix
      ? `${base} - ${suffix}`
      : base;
  }
}

// Hidden path widgets still need the node's own callback and a redraw; without
// the callback the project file save that follows would not see the change.
function writeControlValue(node, name, value) {
  const item = widget(node, name);
  if (!item) return null;
  item.value = value;
  item.callback?.(value, app.canvas, node);
  node.setDirtyCanvas?.(true, true);
  return item;
}

function setWriteStatus(node, message) {
  const status = node?._h3t?.generateStatus?.write;
  if (status) status.textContent = String(message || "");
}

function setReferenceStatus(node, message) {
  const status = node?._h3t?.generateStatus?.references;
  if (status) status.textContent = String(message || "");
}

function refreshWritePreview(node) {
  for (const editor of node?._h3t?.writeEditors || []) editor.refresh?.();
}

// The folder button to the right of Script Mode. It chooses a screenplay text
// file in Text File mode and an audio file in Audio File mode, and the server
// keeps a copy in the project folder so the source survives a browser refresh.
function buildScriptSourceControl(node, row) {
  const modeItem = widget(node, "script_override_mode");
  const select = row?.querySelector?.("select");
  if (!modeItem || !select) return null;
  const wrap = el("div", "h3t-source-row");
  row.replaceChild(wrap, select);
  wrap.appendChild(select);
  const button = el("button", "h3t-source-upload", "📁");
  button.type = "button";
  wrap.appendChild(button);
  const sync = () => {
    const mode = String(modeItem.value || "").trim().toLowerCase();
    const path = mode === "audio"
      ? widget(node, "script_audio_file")?.value
      : mode === "text" ? widget(node, "script_text_file")?.value : "";
    const name = sourceFileLabel(path);
    labelSourceModeSelect(select, mode, name, SCRIPT_MODE_LABELS);
    button.hidden = mode !== "text" && mode !== "audio";
    const what = mode === "audio" ? "audio" : "screenplay text";
    button.title = name
      ? `Loaded ${name} for Script Mode; click to choose another ${what} file`
      : `Load a local ${what} file into the project folder for Script Mode`;
    button.setAttribute("aria-label", button.title);
  };
  select.addEventListener("change", () => {
    sync();
    node?._h3t?.refreshAudioDrive?.();
  });
  button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    const mode = String(modeItem.value || "").trim().toLowerCase();
    if (mode !== "text" && mode !== "audio") return;
    if (!String(node?._h3t?.project?.project_path || "").trim()) {
      setWriteStatus(node, "Save this project to a folder before loading a source file.");
      return;
    }
    chooseSourceFile(node, mode, (payload) => {
      if (mode === "text") {
        writeControlValue(node, "script_override_text", String(payload?.text || ""));
        writeControlValue(node, "script_text_file", String(payload?.relative || payload?.file || ""));
      } else {
        writeControlValue(node, "script_audio_file", String(payload?.relative || payload?.file || ""));
      }
      setWriteStatus(
        node,
        `Loaded ${payload?.name || "the source file"} into the project folder.`,
      );
      writeProject(node);
      syncControls(node);
      refreshWritePreview(node);
      node?._h3t?.refreshAudioDrive?.();
      sync();
    }, (message) => setWriteStatus(node, message));
  });
  sync();
  // Project loads restore hidden path widgets without firing their custom
  // handlers; sync the button's file name and visibility with the node.
  node._h3t?.controls?.push({ widgetItem: modeItem, sync });
  return button;
}

function audioDriveMode(value) {
  const text = String(value || "").trim().toLowerCase();
  if (text.includes("file") || text.includes("load")) return "Load from file";
  if (text.includes("same") || text.includes("script")) return "Same as script";
  return "Off";
}

function buildAudioDriveInline(node) {
  const modeItem = widget(node, "audio_drive_mode");
  const legacy = widget(node, "audio_drive");
  if (!modeItem) return null;
  // A workflow saved before the dropdown has only the old boolean. True meant
  // the audio_override socket, which is what Same as script reads now.
  if (legacy && Boolean(legacy.value) && audioDriveMode(modeItem.value) === "Off") {
    modeItem.value = "Same as script";
  }
  const host = el("label", "h3t-audio-drive");
  host.appendChild(el("span", "", "Audio Drive"));
  const select = el("select", "h3t-select h3t-audio-mode");
  for (const value of ["Off", "Same as script", "Load from file"]) {
    const option = el("option", "", value);
    option.value = value;
    select.appendChild(option);
  }
  select.value = audioDriveMode(modeItem.value);
  modeItem.value = select.value;
  host.appendChild(select);
  const refresh = () => {
    const mode = audioDriveMode(modeItem.value);
    let name = "";
    if (mode === "Same as script") {
      const scriptMode = String(widget(node, "script_override_mode")?.value || "")
        .trim().toLowerCase();
      const path = widget(node, "script_audio_file")?.value;
      if (scriptMode === "audio") name = sourceFileLabel(path);
      select.title = scriptMode !== "audio"
        ? "Script Mode is not Audio File, so there is no script audio to drive; each shot keeps its own voices."
        : path
          ? `Uses ${name} from Script Mode.`
          : "Uses the connected audio_override socket, or falls back to off when none is connected.";
    } else if (mode === "Load from file") {
      const path = widget(node, "audio_drive_file")?.value;
      name = sourceFileLabel(path);
      select.title = path
        ? `Uses ${name} from the project folder.`
        : "No audio file loaded yet; choose Load from file again to pick one.";
    } else {
      select.title = "Audio Drive is off; each shot uses its own generated voices and audio.";
    }
    labelSourceModeSelect(select, mode, name);
    if (node._h3t) node._h3t.refreshAudioDrive = refresh;
  };
  const commit = (value) => {
    modeItem.value = value;
    modeItem.callback?.(value, app.canvas, node);
    if (legacy) {
      legacy.value = value !== "Off";
      legacy.callback?.(legacy.value, app.canvas, node);
    }
    node.setDirtyCanvas?.(true, true);
    if (node._h3t) scheduleDraw(node);
    writeProject(node);
    refresh();
  };
  select.addEventListener("change", () => {
    const value = audioDriveMode(select.value);
    const previous = audioDriveMode(modeItem.value);
    commit(value);
    if (value !== "Load from file") return;
    if (!String(node?._h3t?.project?.project_path || "").trim()) {
      setReferenceStatus(node, "Save this project to a folder before loading a source file.");
      return;
    }
    chooseSourceFile(node, "audio", (payload) => {
      writeControlValue(node, "audio_drive_file", String(payload?.relative || payload?.file || ""));
      setReferenceStatus(
        node,
        `Loaded ${payload?.name || "the audio file"} into the project folder.`,
      );
      writeProject(node);
      refresh();
    }, (message) => {
      setReferenceStatus(node, message);
      if (!String(widget(node, "audio_drive_file")?.value || "").trim()) {
        select.value = previous;
        commit(previous);
      }
    }, "audio_drive");
  });
  refresh();
  // The dropdown is custom-drawn, so project settings need an explicit sync
  // back into it as well as into the hidden widget.
  node._h3t?.controls?.push({
    widgetItem: modeItem,
    sync: () => {
      select.value = audioDriveMode(modeItem.value);
      refresh();
    },
  });
  return host;
}

function buildGenerateBar(node, tab) {
  const bar = el("div", "h3t-generate");
  const button = el(
    "button",
    "h3t-gen-btn",
    tab === "references"
      ? CONTROL_LABELS.generateReferences
      : CONTROL_LABELS.generateStoryboards,
  );
  button.type = "button";
  button.title = tab === "references"
    ? "Flush and regenerate all character, prop and location references"
    : "Flush and regenerate every shot storyboard keyframe";
  button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    void queueNodeAction(node, tab);
  });
  bar.appendChild(button);
  const reset = el("button", "h3t-gen-reset", "Reset");
  reset.type = "button";
  reset.title = tab === "references"
    ? "Wipe every generated reference image and locked voice from ComfyUI and disk"
    : "Wipe every generated storyboard keyframe from ComfyUI and disk";
  reset.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    requestResetGenerated(node, tab);
  });
  bar.appendChild(reset);
  if (tab === "references") {
    const drive = buildAudioDriveInline(node);
    if (drive) bar.appendChild(drive);
  }
  const status = el("span", "h3t-gen-status", "");
  bar.appendChild(status);
  node._h3t.generateStatus = node._h3t.generateStatus || {};
  node._h3t.generateStatus[tab] = status;
  return bar;
}

// The files a Reset takes back, by asset set.
const RESET_ASSET_KEYS = {
  references: ["character_list", "prop_list", "location_list"],
  storyboards: ["storyboards"],
};

// Reset beside Generate wipes one asset set from ComfyUI and disk: every
// file of that kind, including the ones earlier runs left behind under names
// and hashes the project no longer lists. The next Generate then renders a
// fresh batch instead of reusing the old files.
function requestResetGenerated(node, tab) {
  const scope = tab === "storyboards" ? "storyboards" : "references";
  const what = scope === "storyboards"
    ? "every storyboard keyframe"
    : "every character, prop and location reference, and every locked AI voice";
  const generate = scope === "storyboards"
    ? CONTROL_LABELS.generateStoryboards
    : CONTROL_LABELS.generateReferences;
  openConfirm(node, {
    title: `Reset ${scope}?`,
    body: `This wipes ${what} — from ComfyUI and from disk, including images earlier runs`
      + ` left behind. The screenplay, the shot list and the timeline stay, and the next`
      + ` ${generate} run renders a fresh batch. This cannot be undone.`,
    confirmLabel: `Reset ${scope}`,
    onConfirm: () => resetGeneratedAssets(node, scope),
  });
}

// Re-plan rebuilds the timeline from the processed script, so it asks first:
// every clip goes back to its planned order and length, and gaps close.
function requestReplan(node) {
  openConfirm(node, {
    title: "Re-plan the film?",
    body: "The timeline resets to the processed script: every shot returns to its planned"
      + " order and length, clips sit end to end and empty gaps close. Rendered clips,"
      + " trims, colour, audio and edited descriptions stay with their shots,"
      + " deleted clips return as their original placeholders, and shots the"
      + " processed script no longer lists leave the timeline. This"
      + " cannot be undone.",
    confirmLabel: "Re-plan",
    onConfirm: () => {
      closeConfirm(node);
      rebuildProject(node, true, true);
      // Re-plan is client-side; this asks the node's prompt route for the text
      // the rebuilt rows show, without starting a render or a queue job. It is
      // an explicit user action, like the Shot List's Build prompts button.
      requestPlannedPrompts(node, { force: true });
      writeProject(node);
      renderAll(node);
      // Re-plan lays the clips out end to end, so show the whole rebuilt
      // timeline at once exactly as the Fit button does.
      fitZoom(node);
    },
  });
}

async function resetGeneratedAssets(node, scope) {
  const state = node?._h3t;
  if (!state?.project) return;
  const keys = RESET_ASSET_KEYS[scope] || RESET_ASSET_KEYS.references;
  const assets = state.project.assets && typeof state.project.assets === "object"
    ? state.project.assets
    : (state.project.assets = {});
  for (const key of keys) assets[key] = [];
  if (scope === "storyboards") {
    for (const shot of state.project.shots || []) {
      delete shot.keyframe;
      delete shot.frame;
    }
  }
  // The published cards are the server's copy of the assets: drop the ones
  // this reset empties, so the view cannot keep showing files that are gone.
  state.references = (state.references || []).filter((item) => {
    const key = item?.key === "keyframes" ? "storyboards" : item?.key;
    return !keys.includes(key);
  });
  closeConfirm(node);
  writeProject(node);
  renderAll(node);
  await queueNodeAction(node, "reset", scope);
}

// Labels and tasks for everything the studio still has to run, in click
// order. The active job comes first and the waiting jobs follow as they were
// added, each with the task that owns it so the pill can remove it alone.
function actionQueueEntries(state) {
  const entries = [];
  const active = state?.activeActionTask;
  if (active && !active.finished && !active.cancelled) {
    const label = String(active.label || "Item");
    entries.push({ task: active, label, text: `${label} (running)`, running: true });
  }
  for (const task of state?.actionQueue || []) {
    if (!task || task.finished || task.cancelled) continue;
    const label = String(task.label || "Item");
    entries.push({ task, label, text: label, running: false });
  }
  return entries;
}

function actionQueueLabels(state) {
  return actionQueueEntries(state).map((entry) => entry.text);
}

function paintActionQueue(node) {
  const state = node?._h3t;
  if (!state) return false;
  const entries = actionQueueEntries(state);
  if (!entries.length) return false;
  setQueueNext(node, entries);
  return true;
}

// These helpers mirror the backend's missing-stage checks in
// nodes_film_auteur_studio.py: _reference_assets_missing, _storyboards_missing,
// _auto_mode, _queue_blocking_targets, _blocking_needs_upgrade and
// _blocking_missing_location_backdrop. Keep them in step with the backend so
// Queue all never skips a stage the shots pass needs.
const QUEUE_LOCATION_PIPELINE = "transient-still-filtered-video";
const QUEUE_LIST_DELIM = "\n\n| \n\n";
const QUEUE_ENTRY_NAME_PREFIXES = ["Name:", "Object Name:", "Location Name:"];
const QUEUE_TIME_OF_DAY_ALIASES = {
  DAY: "DAY", DAYLIGHT: "DAY", SUNLIGHT: "DAY",
  NIGHT: "NIGHT", NIGHTTIME: "NIGHT", MOONLIGHT: "NIGHT",
  DAWN: "DAWN", DUSK: "DUSK", MORNING: "MORNING",
  AFTERNOON: "AFTERNOON", EVENING: "EVENING",
  MIDNIGHT: "MIDNIGHT", "MAGIC HOUR": "MAGIC HOUR",
};
const QUEUE_REFERENCE_TIME_WORD_RE = /\b(DAYLIGHT|SUNLIGHT|NIGHTTIME|MOONLIGHT|NIGHT|DAY|DAWN|DUSK|MORNING|AFTERNOON|EVENING|MIDNIGHT|MAGIC HOUR)\b/gi;
const QUEUE_TIME_WORD = "(?:MORNING|AFTERNOON|EVENING|NIGHT|DAY|DAWN|DUSK)";
const QUEUE_TIME_JUMP_PHRASE = `(?:(?:THE\\s+)?(?:NEXT|FOLLOWING)\\s+${QUEUE_TIME_WORD}|(?:A\\s+)?(?:MOMENTS?\\s+)?LATER(?:\\s+THAT\\s+(?:SAME\\s+)?${QUEUE_TIME_WORD})?)`;
const QUEUE_SCENE_TIME_JUMP_RE = new RegExp(`\\s*[-\\u2013\\u2014]\\s*(?<jump>${QUEUE_TIME_JUMP_PHRASE})\\s*$`, "i");
const QUEUE_LEADING_TIME_JUMP_RE = new RegExp(`^\\s*(?<jump>${QUEUE_TIME_JUMP_PHRASE})\\s*(?=[.:]|$)`, "i");
const QUEUE_SCENE_TIME_OF_DAY_RE = /[-\u2013\u2014]\s*(DAY|NIGHT|DAWN|DUSK|MORNING|AFTERNOON|EVENING|MIDNIGHT|MAGIC HOUR)\s*$/i;
const QUEUE_HEADING_PREFIX_RE = /^(?:INT\.?|EXT\.?|EST\.?|I\s*\/\s*E|INT\.?\s*\/\s*EXT\.?)[.\s]*/i;

function queueToggleEnabled(node, name, fallback = true) {
  const item = widget(node, name);
  if (!item || item.value === undefined || item.value === null) return fallback;
  const value = item.value;
  if (typeof value === "string") {
    const text = value.trim().toLowerCase();
    return !["", "0", "false", "off", "no"].includes(text);
  }
  return Boolean(value);
}

// LTX has no ControlNet path yet, so an LTX run skips the camera setup stage
// in Queue all, just like an H3 run with Enable ControlNet off. Mirror the
// backend's Model Type override and LTX filename tokens.
function queueModelIsLtx(node) {
  const typeText = String(widget(node, "model_type")?.value ?? "Auto")
    .trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  if (["ltxv", "ltx", "ltx-2-5", "ltx2-5"].includes(typeText)) return true;
  if (["minimax-h3", "minimax", "h3"].includes(typeText)) return false;
  const name = String(widget(node, "video_model")?.value ?? "")
    .replace(/\\/g, "/").toLowerCase();
  return /(ltx|lightricks|ltxav)/.test(name);
}

function queueEntryName(line) {
  let text = String(line ?? "").trim().replace(/^\|+|\|+$/g, "").trim();
  for (const prefix of QUEUE_ENTRY_NAME_PREFIXES) {
    if (text.toLowerCase().startsWith(prefix.toLowerCase())) {
      text = text.slice(prefix.length).trim();
      break;
    }
  }
  return text.split(" - ")[0].trim().replace(/^\|+|\|+$/g, "").trim();
}

function queueHasEntryHeader(part) {
  for (const rawLine of String(part ?? "").split(/\r?\n/)) {
    const line = rawLine.trim().replace(/^\|+|\|+$/g, "").trim();
    if (!line) continue;
    return QUEUE_ENTRY_NAME_PREFIXES.some((prefix) =>
      line.toLowerCase().startsWith(prefix.toLowerCase()));
  }
  return false;
}

// The backend's _list_entries, including its blank-line fallback and its
// legacy prompt-derived name when an entry has no Name: header.
function queueListEntries(value) {
  const text = String(value ?? "").trim();
  if (!text) return [];
  let parts;
  if (text.includes(QUEUE_LIST_DELIM)) {
    parts = text.split(QUEUE_LIST_DELIM);
  } else {
    parts = text.split(/\n\s*\n/);
    if (parts.length > 1 && !parts.every((part) => queueHasEntryHeader(part))) {
      parts = [text];
    }
  }
  const entries = [];
  for (const rawPart of parts) {
    const prompt = rawPart.trim().replace(/^\|+|\|+$/g, "").trim();
    if (!prompt) continue;
    const rawLines = prompt.split(/\r?\n/);
    let headerName = "";
    let bodyStart = 0;
    for (let index = 0; index < rawLines.length; index += 1) {
      const line = rawLines[index].trim().replace(/^\|+|\|+$/g, "").trim();
      if (!line) continue;
      for (const prefix of QUEUE_ENTRY_NAME_PREFIXES) {
        if (line.toLowerCase().startsWith(prefix.toLowerCase())) {
          headerName = queueEntryName(line);
          bodyStart = index + 1;
          break;
        }
      }
      break;
    }
    const kept = [];
    for (const rawLine of rawLines.slice(bodyStart)) {
      if (/^\s*Voice\s*:/i.test(rawLine)) continue;
      kept.push(rawLine);
    }
    const body = kept.join("\n").trim();
    let legacyFull = "";
    for (const rawLine of body.split(/\r?\n/)) {
      const line = rawLine.trim().replace(/^\|+|\|+$/g, "").trim();
      if (line) { legacyFull = line; break; }
    }
    const legacyName = queueEntryName(legacyFull);
    entries.push({ name: headerName || legacyName || "Untitled", legacy_name: legacyName });
  }
  return entries;
}

// The backend's _asset_exists / _asset_path: an asset is only ready when it
// has a real file path (and the extra reference/still files it names). The
// browser cannot see the disk, so the existence check itself stays server-side;
// every field check the backend makes is mirrored here.
function queueNormalisePath(value) {
  const raw = String(value ?? "").trim().replace(/\\/g, "/");
  if (!raw) return "";
  const absolute = raw.startsWith("/");
  const parts = [];
  for (const part of raw.split("/")) {
    if (!part || part === ".") continue;
    if (part === "..") { if (parts.length) parts.pop(); continue; }
    parts.push(part);
  }
  return (absolute ? "/" : "") + parts.join("/");
}

function queueAssetInProject(asset, projectPath) {
  if (!queueAssetReady(asset)) return false;
  const root = queueNormalisePath(projectPath);
  if (!root) return true;
  const raw = String(asset.file ?? "").trim().replace(/\\/g, "/");
  // A relative path is resolved against ComfyUI's output folder on the
  // server; the browser does not know that folder, so only an absolute path
  // outside the project root can be rejected here.
  if (!raw.startsWith("/")) return true;
  const file = queueNormalisePath(raw);
  return file === root || file.startsWith(`${root}/`);
}

function queueAssetReady(asset) {
  if (!asset || typeof asset !== "object" || Array.isArray(asset)) return false;
  if (!String(asset.file ?? "").trim()) return false;
  for (const field of ["reference_file", "image_file"]) {
    if (asset[field] && !String(asset[field]).trim()) return false;
  }
  return true;
}

function queueReferenceAssetReady(key, asset, projectPath = "") {
  if (!queueAssetInProject(asset, projectPath)) return false;
  if (key === "location_list" && asset.pipeline !== QUEUE_LOCATION_PIPELINE) return false;
  return true;
}

function queueReferenceLists(project) {
  const write = project?.write && typeof project.write === "object" ? project.write : {};
  return write.lists && typeof write.lists === "object" ? write.lists : {};
}

function queueReferencesMissing(project, assets) {
  const lists = queueReferenceLists(project);
  const projectPath = project?.project_path || "";
  for (const key of REFERENCE_LIST_KEYS) {
    const entries = queueListEntries(lists[key]);
    if (!entries.length) continue;
    const ready = new Set();
    for (const asset of Array.isArray(assets?.[key]) ? assets[key] : []) {
      if (queueReferenceAssetReady(key, asset, projectPath)) ready.add(asset.name);
    }
    if (entries.some((entry) => !ready.has(entry.name))) return true;
  }
  return false;
}

function queueGeneratedReferences(project, assets) {
  const projectPath = project?.project_path || "";
  return REFERENCE_LIST_KEYS.some((key) =>
    (Array.isArray(assets?.[key]) ? assets[key] : [])
      .some((asset) => queueReferenceAssetReady(key, asset, projectPath)));
}

function queueGeneratedStoryboards(project, assets) {
  const projectPath = project?.project_path || "";
  return (Array.isArray(assets?.storyboards) ? assets.storyboards : [])
    .some((asset) => queueAssetInProject(asset, projectPath));
}

function queueStoryboardsMissing(project, assets) {
  const shots = (Array.isArray(project?.shots) ? project.shots : [])
    .filter((shot) => shot && typeof shot === "object" && !Array.isArray(shot));
  if (!shots.length) return false;
  const projectPath = project?.project_path || "";
  const ready = new Set();
  for (const asset of Array.isArray(assets?.storyboards) ? assets.storyboards : []) {
    if (queueAssetInProject(asset, projectPath)) ready.add(asset.shot_id);
  }
  return shots.some((shot) => !ready.has(shot.id));
}

function queueRenderMode(node, project, assets) {
  let mode = String(widget(node, "mode")?.value ?? "reference").trim().toLowerCase();
  if (!mode) mode = "reference";
  if (mode !== "auto") return mode;
  const haveReferences = queueGeneratedReferences(project, assets);
  const haveStoryboards = queueGeneratedStoryboards(project, assets);
  if (haveReferences && haveStoryboards) return "all";
  if (haveStoryboards) return "keyframes";
  if (haveReferences) return "reference";
  return "text";
}

function queueBlockingSceneReady(blocking) {
  const scene = blocking && typeof blocking === "object" ? blocking.scene : null;
  return Boolean(scene && typeof scene === "object" && !Array.isArray(scene)
    && Array.isArray(scene.objects)
    && Array.isArray(scene.keyframes) && scene.keyframes.length);
}

function queueBlockingBaseline(blocking) {
  const nested = blocking?.fingerprints;
  if (nested && typeof nested === "object" && !Array.isArray(nested) && nested.generated) {
    return nested;
  }
  return blocking && typeof blocking === "object" ? blocking : {};
}

function queueBlockingVersion(value) {
  const raw = value || 0;
  if (typeof raw === "number") return Number.isFinite(raw) ? Math.trunc(raw) : 0;
  if (typeof raw === "boolean") return raw ? 1 : 0;
  if (typeof raw === "string" && /^[+-]?\d+$/.test(raw.trim())) {
    return Number.parseInt(raw.trim(), 10);
  }
  return 0;
}

function queueBlockingNeedsUpgrade(blocking) {
  if (!blocking || typeof blocking !== "object" || Array.isArray(blocking)) return false;
  if (String(blocking.built || "") !== "heuristic") return false;
  if (blocking.edited === true) return false;
  if (queueBlockingVersion(blocking.version) >= BLOCKING_SCENE_VERSION) return false;
  if (!queueBlockingSceneReady(blocking)) return true;
  // The backend rebuilds only when the current scene still matches its
  // recorded fingerprint baseline. The browser cannot run that scene
  // normaliser, so keep an older setup with a recorded baseline staged. The
  // blocking stage is a no-op when the backend decides the scene was edited.
  const baseline = queueBlockingBaseline(blocking);
  return Boolean(baseline.generated);
}

function queueNormaliseReferenceName(value) {
  let text = String(value ?? "").toLowerCase();
  text = text.replace(/^(?:int|ext|est)\.?\s*/, "");
  text = text.replace(/^the\s+/, "");
  text = text.replace(/\s+environment$/, "");
  text = text.replace(/[^\p{L}\p{N}]+/gu, " ");
  return text.trim();
}

function queueNormaliseTimeOfDay(value) {
  const text = String(value ?? "").trim().split(/\s+/).join(" ").toUpperCase();
  return QUEUE_TIME_OF_DAY_ALIASES[text] || "";
}

function queueSplitSceneHeading(text) {
  const value = String(text ?? "");
  if (!SCENE_SLUG.test(value)) return ["", value];
  const heading = sceneHeadingAt(value, 0);
  return heading.trim() ? [heading, value.slice(heading.length)] : ["", value];
}

function queueJumpTimeOfDay(found) {
  const words = String(found?.groups?.jump || "").toUpperCase().split(/\s+/);
  for (const word of ["MORNING", "AFTERNOON", "EVENING", "NIGHT", "DAY", "DAWN", "DUSK"]) {
    if (words.includes(word)) return word;
  }
  return "";
}

function queueShotTimeOfDay(shot) {
  if (!shot || typeof shot !== "object") return "";
  for (const field of ["heading", "action", "description"]) {
    const value = String(shot[field] ?? "");
    const heading = queueSplitSceneHeading(value)[0];
    if (heading) {
      const jumped = QUEUE_SCENE_TIME_JUMP_RE.exec(heading);
      if (jumped) {
        const implied = queueJumpTimeOfDay(jumped);
        if (implied) return implied;
      }
      const found = QUEUE_SCENE_TIME_OF_DAY_RE.exec(heading);
      if (found) return found[1].toUpperCase();
      continue;
    }
    const leading = QUEUE_LEADING_TIME_JUMP_RE.exec(value);
    if (leading) {
      const implied = queueJumpTimeOfDay(leading);
      if (implied) return implied;
    }
  }
  return "";
}

function queueReferenceTimeOfDay(asset) {
  let text;
  if (asset && typeof asset === "object" && !Array.isArray(asset)) {
    for (const field of ["time_of_day", "scene_time", "time"]) {
      const hour = queueNormaliseTimeOfDay(asset[field]);
      if (hour) return hour;
    }
    text = String(asset.prompt || asset.name || "");
  } else {
    text = String(asset ?? "");
  }
  const heading = queueSplitSceneHeading(text)[0];
  if (heading) {
    const hour = queueShotTimeOfDay({ heading });
    if (hour) return hour;
  }
  const hours = new Set();
  for (const match of text.matchAll(QUEUE_REFERENCE_TIME_WORD_RE)) {
    const hour = QUEUE_TIME_OF_DAY_ALIASES[match[1].toUpperCase()] || "";
    if (hour) hours.add(hour);
  }
  return hours.size === 1 ? [...hours][0] : "";
}

function queueLocationTimeMatches(assetTime, wanted) {
  const target = queueNormaliseTimeOfDay(wanted);
  if (!target) return true;
  const actual = queueNormaliseTimeOfDay(assetTime);
  return !actual || actual === target;
}

function queuePlacePlateAsset(assets, place, timeOfDay) {
  const key = queueNormaliseReferenceName(place);
  if (!key || !assets || typeof assets !== "object") return null;
  const wanted = queueNormaliseTimeOfDay(timeOfDay);
  for (const asset of Array.isArray(assets.location_list) ? assets.location_list : []) {
    if (!asset || typeof asset !== "object") continue;
    const name = queueNormaliseReferenceName(asset.name);
    if (!name || !key.includes(name)) continue;
    if (wanted && !queueLocationTimeMatches(queueReferenceTimeOfDay(asset), wanted)) continue;
    return asset;
  }
  return null;
}

function queueShotLocation(heading) {
  let text = String(heading ?? "").trim().split(/\s+/).join(" ");
  if (!text) return "";
  text = text.replace(QUEUE_HEADING_PREFIX_RE, "");
  const cut = /\s+[-\u2013\u2014]\s+/.exec(text);
  if (cut) text = text.slice(0, cut.index);
  return text.replace(/^[ .]+|[ .]+$/g, "").toLowerCase();
}

function queueBlockingMissingLocationBackdrop(shot, blocking, assets) {
  if (!assets || typeof assets !== "object" || !blocking || typeof blocking !== "object") return false;
  if (String(blocking.built || "") !== "heuristic") return false;
  const scene = blocking.scene;
  if (!scene || typeof scene !== "object") return false;
  const env = scene.env && typeof scene.env === "object" && !Array.isArray(scene.env) ? scene.env : {};
  const backdrop = env.backdrop && typeof env.backdrop === "object" && !Array.isArray(env.backdrop)
    ? env.backdrop : {};
  if (String(backdrop.image || "").trim()) return false;
  const place = queueShotLocation(shot?.heading || "");
  const plate = queuePlacePlateAsset(assets, place, queueShotTimeOfDay(shot || {}));
  return Boolean(plate && typeof plate === "object" && String(plate.env_pano_file || "").trim());
}

function queueBlockingMissing(project, assets) {
  const shots = Array.isArray(project?.shots) ? project.shots : [];
  for (const shot of shots) {
    if (!shot || typeof shot !== "object" || Array.isArray(shot)) continue;
    if (!String(shot.id || "").trim()) continue;
    const blocking = queueBlockingSceneReady(shot.blocking) ? shot.blocking : null;
    if (blocking !== null
        && !queueBlockingNeedsUpgrade(blocking)
        && !queueBlockingMissingLocationBackdrop(shot, blocking, assets)) continue;
    return true;
  }
  return false;
}

// The Queue all stages in the order they run: missing references, then
// missing storyboards, then missing blocking setups, then the shots. Each one
// becomes its own queue item, so it can be cancelled without stopping the rest.
function queueAllStagesForProject(node) {
  const project = node?._h3t?.project || {};
  const assets = project.assets && typeof project.assets === "object" ? project.assets : {};
  const stages = [];
  const mode = queueRenderMode(node, project, assets);
  if ((mode === "reference" || mode === "all") && queueReferencesMissing(project, assets)) {
    stages.push({ action: "references", label: "Assets" });
  }
  if ((mode === "keyframes" || mode === "all") && queueStoryboardsMissing(project, assets)) {
    stages.push({ action: "storyboards", label: "Storyboards" });
  }
  if (!queueModelIsLtx(node)
      && queueToggleEnabled(node, "enable_controlnet", true)
      && queueBlockingMissing(project, assets)) {
    stages.push({ action: "blocking", label: "Camera setups" });
  }
  stages.push({ action: "shots", label: "Shots" });
  return stages;
}

function enqueueActionTask(node, task) {
  const state = node?._h3t;
  if (!state || !task) return;
  state.actionQueue = Array.isArray(state.actionQueue) ? state.actionQueue : [];
  state.nextActionTaskId = Number(state.nextActionTaskId) || 0;
  if (!task.id) {
    state.nextActionTaskId += 1;
    task.id = `queued-${state.nextActionTaskId}`;
  }
  if (typeof task.onEnqueue === "function") task.onEnqueue();
  // The first action starts at once; every click after it waits its turn.
  if (!state.activeActionTask && !state.actionQueueRunning && !state.actionQueue.length) {
    state.activeActionTask = task;
    state.busy = true;
    updateHeader(node);
    paintActionQueue(node);
    void pumpActionQueue(node);
    return;
  }
  state.actionQueue.push(task);
  const activeShowing = state.activeActionTask
    && state.activeActionTask.status === task.status
    && state.activeActionTask.trackedRun?.started;
  if (task.status && task.queuedText && !activeShowing) {
    task.status.textContent = task.queuedText;
  }
  paintActionQueue(node);
}

async function pumpActionQueue(node) {
  const state = node?._h3t;
  if (!state || state.actionQueueRunning) return;
  state.actionQueueRunning = true;
  try {
    while (state.activeActionTask) {
      const task = state.activeActionTask;
      state.busy = true;
      updateHeader(node);
      paintActionQueue(node);
      try {
        await task.run();
      } catch (error) {
        if (typeof task.onError === "function") task.onError(error);
        else console.error("[FilmAuteurStudio] queued action failed", error);
      }
      task.finished = true;
      if (typeof task.cleanup === "function") {
        try { task.cleanup(); } catch (error) {
          console.warn("[FilmAuteurStudio] queued action cleanup failed", error);
        }
      }
      if (state.activeActionTask === task) state.activeActionTask = null;
      if (!state.activeActionTask && state.actionQueue.length) {
        state.activeActionTask = state.actionQueue.shift();
      }
      if (!state.activeActionTask && !state.actionQueue.length) {
        state.busy = false;
        setQueueNext(node, "");
      } else {
        paintActionQueue(node);
      }
      updateHeader(node);
      scheduleQueueNext(node);
    }
  } finally {
    state.actionQueueRunning = false;
    if (!state.activeActionTask && !(state.actionQueue || []).length) {
      state.busy = false;
      updateHeader(node);
      scheduleQueueNext(node);
    }
  }
}

async function promptQueueLocation(promptId) {
  const id = String(promptId || "");
  if (!id || typeof api.fetchApi !== "function") return "unknown";
  try {
    const response = await api.fetchApi("/queue");
    if (!response.ok) return "unknown";
    const data = await response.json();
    if (!Array.isArray(data?.queue_pending) && !Array.isArray(data?.queue_running)) {
      return "unknown";
    }
    const has = (items) => (Array.isArray(items) ? items : [])
      .some((item) => String(item?.[1] || "") === id);
    if (has(data.queue_pending)) return "pending";
    if (has(data.queue_running)) return "running";
    return "absent";
  } catch (error) {
    return "unknown";
  }
}

async function deleteQueuedPromptId(promptId) {
  const id = String(promptId || "");
  if (!id || typeof api.fetchApi !== "function") return false;
  try {
    await api.fetchApi("/queue", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ delete: [id] }),
    });
    return true;
  } catch (error) {
    console.warn("[FilmAuteurStudio] could not remove a queued prompt:", error);
    return false;
  }
}

async function interruptComfyQueue() {
  if (typeof api.interrupt === "function") {
    await api.interrupt();
    return;
  }
  if (typeof api.fetchApi === "function") {
    await api.fetchApi("/interrupt", { method: "POST" });
    return;
  }
  throw new Error("Cancelling is unavailable in this frontend.");
}

// Stop one task's own prompt. A prompt still waiting in ComfyUI is deleted;
// only a prompt that is running is interrupted, so the rest of the queue and
// other workflows are left alone whenever possible.
async function stopTaskPrompt(node, task, { interruptIfNotPending = true } = {}) {
  const promptId = String(task?.promptId || "");
  if (!promptId) return;
  const location = await promptQueueLocation(promptId);
  if (location === "pending") {
    await deleteQueuedPromptId(promptId);
    return;
  }
  if (location === "running" || location === "unknown") {
    if (interruptIfNotPending) await interruptComfyQueue();
  }
}

function activePromptTaskForNode(node) {
  const task = node?._h3t?.activeActionTask;
  return task && task.kind === "prompt" && !task.promptSettled ? task : null;
}

function finishPromptTask(node, task) {
  if (!task || task.promptSettled) return;
  task.promptSettled = true;
  if (task.promptPollTimer) {
    clearTimeout(task.promptPollTimer);
    task.promptPollTimer = 0;
  }
  const resolve = task.resolvePromptDone;
  task.resolvePromptDone = null;
  if (typeof resolve === "function") resolve();
}

function markTaskPromptStarted(node, task) {
  const state = node?._h3t;
  if (!state || !task || task.promptStarted) return;
  task.promptStarted = true;
  const tracked = task.trackedRun;
  if (tracked && !tracked.started) {
    tracked.started = true;
    if (task.status) task.status.textContent = task.runningText;
  }
  if (tracked && Array.isArray(state.queuedRuns)) {
    const index = state.queuedRuns.indexOf(tracked);
    if (index >= 0) state.queuedRuns.splice(index, 1);
  }
}

function notePromptEvent(node, kind, event) {
  const task = activePromptTaskForNode(node);
  if (!task) return;
  const detail = event?.detail || {};
  const promptId = String(detail.prompt_id || detail.promptId || "");
  if (kind === "start") {
    if (!promptId) return;
    if (task.promptId && task.promptId !== promptId) return;
    if (!task.promptId) task.promptId = promptId;
    markTaskPromptStarted(node, task);
    return;
  }
  if (task.promptId && promptId && task.promptId !== promptId) return;
  if (!task.promptStarted && !(task.promptId && promptId && task.promptId === promptId)) return;
  if (kind === "success" || kind === "error" || kind === "interrupted") {
    finishPromptTask(node, task);
  }
}

async function pollPromptTask(node, task) {
  if (!task || task.promptSettled) return;
  let data;
  try {
    const response = await api.fetchApi("/queue");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    data = await response.json();
  } catch (error) {
    if (task.promptSettled) return;
    task.promptPollTimer = setTimeout(() => {
      task.promptPollTimer = 0;
      void pollPromptTask(node, task);
    }, 800);
    return;
  }
  if (task.promptSettled) return;
  const { running, pending } = queuedPromptsForNode(node, data);
  const items = [...running, ...pending];
  let entry = null;
  if (task.promptId) {
    entry = items.find((item) => String(item?.[1] || "") === task.promptId) || null;
  } else {
    const sameAction = items.filter(
      (item) => queuedPromptAction(node, item) === task.queuedPromptAction,
    );
    entry = sameAction.length
      ? sameAction[sameAction.length - 1]
      : (items.length === 1 ? items[0] : null);
    if (entry) task.promptId = String(entry?.[1] || "");
  }
  if (entry) {
    markTaskPromptStarted(node, task);
    task.promptPollTimer = setTimeout(() => {
      task.promptPollTimer = 0;
      void pollPromptTask(node, task);
    }, 400);
    return;
  }
  finishPromptTask(node, task);
}

function waitForPromptTask(node, task) {
  return new Promise((resolve) => {
    if (task.promptSettled) {
      resolve();
      return;
    }
    if (typeof api.fetchApi !== "function" || !workflowId(node)) {
      // Without a workflow id ComfyUI's queue cannot name this node's prompt;
      // do not hold later queued actions behind an untraceable run.
      task.promptSettled = true;
      resolve();
      return;
    }
    task.resolvePromptDone = resolve;
    if (task.promptPollTimer) clearTimeout(task.promptPollTimer);
    task.promptPollTimer = 0;
    void pollPromptTask(node, task);
  });
}

async function runPromptTask(node, task) {
  const state = node._h3t;
  const spec = task.spec;
  if (!state) return;
  const buttons = [...state.root.querySelectorAll(".h3t-gen-btn, .h3t-gen-reset, .h3t-voice-regen, .h3t-queue-all, .h3t-export-btn, .h3t-shot-rerender, .h3t-shot-reseed, .h3t-shot-apply, .h3t-shot-upscale, .h3t-shot-dlss, .h3t-shot-face, .h3t-shot-delete, .h3t-cut-playhead, .h3t-find-cuts, .h3t-ref-regen, .h3t-ref-upload, .h3t-ref-edit, .h3t-ref-revert")]
    .map((button) => ({ button, disabled: button.disabled }));
  for (const entry of buttons) entry.button.disabled = true;
  // A cut is a structural publish: the server owns the split, but the editor
  // keeps the timeline before it so one Undo puts the uncut clip back. Any
  // other action drops a snapshot a failed cut left waiting.
  state.pendingSplitUndo = spec.splitUndo || null;
  if (spec.status) spec.status.textContent = spec.startingText;
  // Track the run before the queue call: the prompt can start before the
  // call answers, and the start event then has to find this record.
  const run = {
    action: spec.queuedAction, status: spec.status,
    running: spec.runningText, started: false,
  };
  state.queuedRuns = Array.isArray(state.queuedRuns) ? state.queuedRuns : [];
  state.queuedRuns.push(run);
  task.trackedRun = run;
  task.queuedPromptAction = spec.queuedAction;
  const actionWidget = widget(node, "ui_action");
  node._h3tQueuedAction = spec.queuedAction;
  if (actionWidget) actionWidget.value = "inspect";
  if (spec.action === "export" || spec.action === "join") {
    syncMonitorPreviewHeight(node);
  }
  writeProject(node);
  node.graph?.change?.();
  let queued = false;
  try {
    if (typeof app.queuePrompt !== "function") throw new Error("Queueing is unavailable in this frontend.");
    const result = await app.queuePrompt(0, 1, [String(node.id)]);
    if (result === false) {
      // An empty map means the frontend recorded nothing here, not that the
      // app-wide list should stay silent: only entries count as a source.
      const frontendErrors = app.extensionManager?.lastNodeErrors;
      const errors = frontendErrors && Object.keys(frontendErrors).length
        ? frontendErrors
        : app.lastNodeErrors;
      const nodeError = errors && Object.values(errors).flatMap((item) => item.errors || [item])[0];
      throw new Error(nodeError?.message || "ComfyUI rejected the generation prompt.");
    }
    task.promptId = result && typeof result === "object"
      ? String(result.prompt_id || result.promptId || "") : "";
    if (task.cancelled) {
      // The item was removed while queuePrompt was still answering. Stop
      // just this prompt; the rest of the queue runs on.
      if (task.promptId) {
        try {
          await stopTaskPrompt(node, task, { interruptIfNotPending: true });
        } catch (error) {
          console.warn("[FilmAuteurStudio] could not stop a cancelled prompt:", error);
        }
      }
    } else {
      queued = true;
      // The queued prompt changes what runs next, so the overlay follows it.
      scheduleQueueNext(node);
      // A run that already started must keep its running text.
      if (spec.status && !run.started) spec.status.textContent = spec.queuedText;
    }
  } catch (error) {
    // A queue that never started its cut has nothing to undo.
    if (spec.undoSnapshot && state.pendingSplitUndo === spec.undoSnapshot) {
      state.pendingSplitUndo = null;
    } else if (!spec.undoSnapshot) {
      state.pendingSplitUndo = null;
    }
    const index = (state.queuedRuns || []).indexOf(run);
    if (index >= 0) state.queuedRuns.splice(index, 1);
    task.promptSettled = true;
    console.error("[FilmAuteurStudio] generation action failed", error);
    if (spec.status) spec.status.textContent = String(error?.message || error);
  } finally {
    node._h3tQueuedAction = null;
    for (const entry of buttons) entry.button.disabled = entry.disabled;
    if (actionWidget && actionWidget.value !== "inspect") {
      actionWidget.value = "inspect";
      node.graph?.change?.();
    }
    updateHeader(node);
  }
  if (!queued) {
    const index = (state.queuedRuns || []).indexOf(run);
    if (index >= 0) state.queuedRuns.splice(index, 1);
    return;
  }
  if (typeof api.fetchApi === "function") {
    await waitForPromptTask(node, task);
  }
  const index = (state.queuedRuns || []).indexOf(run);
  if (index >= 0) state.queuedRuns.splice(index, 1);
}

async function queueAllStages(node) {
  const state = node?._h3t;
  if (!state) return;
  if (state.project?.fresh && !(state.project?.shots || []).length) {
    if (state.renderStatus) {
      state.renderStatus.textContent = "This project has no shots yet. Press Re-plan to plan the film.";
    }
    return;
  }
  for (const stage of queueAllStagesForProject(node)) {
    void queueNodeAction(node, stage.action);
  }
}

async function queueNodeAction(node, action, target = "") {
  const state = node._h3t;
  if (!state) return;
  if ((action === "voice" || action === "shot" || action === "asset"
      || action === "asset_edit" || action === "asset_revert"
      || action === "regenerate"
      || action === "upscale" || action === "dlss" || action === "face"
      || action === "split" || action === "find_cuts")
      && !target) return;
  // Both card controls send one JSON object: the instruction is free text, so
  // it may hold colons and quotes that a colon-separated target would break.
  let pictureRequest = null;
  if (action === "asset_edit" || action === "asset_revert") {
    try {
      pictureRequest = JSON.parse(String(target || ""));
    } catch (error) {
      pictureRequest = null;
    }
    if (!pictureRequest?.name) return;
    if (action === "asset_edit"
        && !String(pictureRequest.instruction || "").trim()) return;
  }
  // A project that was just created has no timeline to render until its own
  // script plans it, and queueing would plan the previous film's placeholders.
  if (["render", "shots", "export", "shot", "regenerate", "upscale", "dlss", "face",
       "split", "find_cuts"].includes(action)
      && state.project?.fresh && !(state.project?.shots || []).length) {
    if (state.renderStatus) {
      state.renderStatus.textContent = "This project has no shots yet. Press Re-plan to plan the film.";
    }
    return;
  }
  if (action === "render") {
    await queueAllStages(node);
    return;
  }
  let splitUndo = null;
  if (action === "split" || action === "find_cuts") {
    const cutTarget = action === "split" ? String(target) : "";
    const cutDivider = cutTarget.lastIndexOf(":");
    const cutShot = cutDivider > 0 ? cutTarget.slice(0, cutDivider) : "";
    const cutSeconds = cutDivider > 0
      ? Number(cutTarget.slice(cutDivider + 1)) : null;
    splitUndo = {
      snapshot: JSON.stringify(state.project),
      at: Date.now(),
      action,
      shotId: cutShot,
      seconds: Number.isFinite(cutSeconds) ? cutSeconds : null,
    };
  }
  const renderAll = action === "render";
  const shotsOnly = action === "shots" || action === "render_shots";
  const blockingStage = action === "blocking" || action === "blocking_build";
  const singleShot = ["shot", "regenerate", "upscale", "dlss", "face",
    "split", "find_cuts"].includes(action);
  const singleAsset = ["asset", "asset_edit", "asset_revert"].includes(action);
  // A reset wipes one asset set; the tab names the set.
  const resetting = action === "reset";
  const resetScope = resetting && target === "storyboards" ? "storyboards" : "references";
  const usesRenderStatus = renderAll || shotsOnly || singleShot || action === "export";
  const assetName = (action === "asset_edit" || action === "asset_revert")
    ? String(pictureRequest.name)
    : singleAsset ? target.split(":").slice(1).join(":") : "";
  const status = resetting
    ? state.generateStatus?.[resetScope]
    : blockingStage ? (state.blockingStatus || state.renderStatus)
    : state.generateStatus?.[action]
      || (action === "voice" || singleAsset
        ? state.generateStatus?.[state.tab === "storyboards" ? "storyboards" : "references"]
        : usesRenderStatus ? state.renderStatus : null);
  const label = resetting ? resetScope
    : action === "voice" ? `${target}'s voice`
    : singleAsset ? (assetName || target)
    : action === "write" ? "the screenplay"
    : renderAll || shotsOnly ? "all shots"
    : blockingStage ? "camera setups"
    : action === "find_cuts" && target === "all" ? "all clips"
    : target || action;
  // What the tab says once this run reaches the front of the queue. The
  // running text is built now, while the label and status element are known.
  const runningText = resetting ? `Wiping ${label}...`
    : renderAll || shotsOnly ? "Rendering all shots..."
    : blockingStage ? "Generating camera setups..."
    : action === "export" ? "Exporting film..."
      : action === "split" ? `Cutting ${label} at the playhead...`
        : action === "find_cuts" ? `Scanning ${label} for hard cuts...`
          : action === "asset_edit" ? `Editing ${label}...`
          : action === "asset_revert" ? `Undoing ${label}...`
          : singleShot ? `Rendering ${label}...` : `Generating ${label}...`;
  const startingText = resetting ? `Wiping ${label}...`
    : renderAll || shotsOnly ? "Queueing all shots..."
    : blockingStage ? "Generating camera setups..."
    : action === "export" ? "Exporting film..."
      : action === "split" ? `Cutting ${label} at the playhead...`
        : action === "find_cuts" ? `Scanning ${label} for hard cuts...`
          : action === "asset_edit" ? `Editing ${label}...`
          : action === "asset_revert" ? `Undoing ${label}...`
          : singleShot ? `Rendering ${label}...` : `Generating ${label}...`;
  const queuedText = resetting ? `Queued a ${label} reset.`
    : renderAll || shotsOnly ? "Queued all shots."
    : blockingStage ? "Queued camera setups."
    : action === "export" ? "Queued export."
      : action === "asset_edit" ? `Queued the edit of ${label}.`
      : action === "asset_revert" ? `Queued the undo of ${label}.`
      : action === "split" ? `Queued the cut of ${label} at the playhead.`
        : action === "find_cuts" ? `Queued a hard-cut scan of ${label}.`
          : `Queued ${label}.`;
  const queuedAction = resetting
    ? `reset:${resetScope}`
    : action === "voice"
    ? `voice:${encodeURIComponent(target)}`
    : action === "asset_edit" || action === "asset_revert"
      ? `${action}:${encodeURIComponent(target)}`
    : singleAsset
      ? `asset:${encodeURIComponent(target)}`
      : singleShot
        ? `${action}:${encodeURIComponent(target)}`
        : renderAll ? "inspect" : action;
  const spec = {
    action, target, queuedAction, label, status, splitUndo,
    startingText, runningText, queuedText,
  };
  const task = {
    kind: "prompt",
    label: queueActionLabel(queuedAction) || label,
    status,
    queuedText,
    spec,
    run: () => runPromptTask(node, task),
  };
  enqueueActionTask(node, task);
}

function queuedPromptWorkflowId(item) {
  // The prompt's extra data carries the workflow ComfyUI queued it from. A
  // node id only means something inside one workflow, so this is what keeps
  // another workflow's run with the same node id out of the deletion list.
  const workflow = item?.[3]?.extra_pnginfo?.workflow;
  return String(workflow?.rootGraph?.id || workflow?.id || "");
}

async function queuedPromptIdsForNode(node) {
  if (typeof api.fetchApi !== "function") return [];
  const workflow = workflowId(node);
  // A node id only means something inside one workflow, so without its id
  // there is no honest way to tell this node's runs from another workflow's
  // node that uses the same id.
  if (!workflow) return [];
  try {
    const response = await api.fetchApi("/queue");
    if (!response.ok) return [];
    const data = await response.json();
    return (data.queue_pending || [])
      .filter((item) => {
        const entry = item?.[2]?.[String(node.id)];
        if (entry?.class_type !== NODE_TYPE) return false;
        // The prompt's extra data names the workflow it was queued from, which
        // keeps another workflow's run with the same node id queued.
        return queuedPromptWorkflowId(item) === workflow;
      })
      .map((item) => item?.[1])
      .filter(Boolean);
  } catch (error) {
    console.warn("[FilmAuteurStudio] could not read the queue while cancelling:", error);
    return [];
  }
}

async function cancelQueue(node) {
  const state = node?._h3t;
  // The active prompt wait may still be running; cancel resolves it below.
  // Drop every action that is still waiting in the studio's own queue. The
  // action running now is stopped below, and its result must not start the
  // next waiting one.
  const queuedTasks = Array.isArray(state?.actionQueue) ? state.actionQueue : [];
  for (const task of queuedTasks) {
    task.cancelled = true;
    if (typeof task.cleanup === "function") {
      try { task.cleanup(); } catch (error) {
        console.warn("[FilmAuteurStudio] could not release a queued control", error);
      }
    }
  }
  if (state) state.actionQueue = [];
  const activeTask = state?.activeActionTask;
  if (activeTask) {
    activeTask.cancelled = true;
    finishPromptTask(node, activeTask);
    if (state) state.activeActionTask = null;
    if (typeof activeTask.cleanup === "function") {
      try { activeTask.cleanup(); } catch (error) {
        console.warn("[FilmAuteurStudio] could not release the active control", error);
      }
    }
    state.busy = false;
  }
  // A blocking rebuild may wait behind a render, so its own "idle" event is
  // too late for the next pill. Clear it on the click itself.
  const stoppingBlocking = Boolean(state && (state.blockingRebuilding
    || state.blockingJob === "waiting" || state.blockingJob === "running"));
  if (stoppingBlocking) {
    state.blockingJob = "idle";
    setQueueNext(node, "");
  }
  if (state) setQueueNext(node, "");
  try {
    // A queued prompt starts as soon as the running one stops. Delete this
    // node's pending prompts first, so one Cancel click does not simply
    // advance to the next run.
    const pending = await queuedPromptIdsForNode(node);
    if (pending.length) {
      // A queue API failure must not prevent the running prompt from being
      // interrupted; report it and keep going.
      try {
        await api.fetchApi("/queue", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ delete: pending }),
        });
      } catch (error) {
        console.warn("[FilmAuteurStudio] could not clear queued runs:", error);
      }
    }
    // A Blocking rebuild runs outside the prompt queue, so the interrupt below
    // cannot end it. Stop that job at its next shot boundary first.
    if (stoppingBlocking) {
      scheduleQueueNext(node);
      try {
        await api.fetchApi("/film_auteur_studio/blocking_cancel", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ node_id: String(node?.id || "") }),
        });
      } catch (error) {
        console.warn("[FilmAuteurStudio] could not stop the blocking rebuild:", error);
      }
    }
    // The node carries the stop to the rest of the prompt itself; this ends
    // the pass that is sampling right now.
    if (typeof api.interrupt === "function") await api.interrupt();
    else if (typeof api.fetchApi === "function") await api.fetchApi("/interrupt", { method: "POST" });
    else throw new Error("Cancelling is unavailable in this frontend.");
    // A global interrupt with no running prompt sends no execution event, so
    // the ring would keep its last value. Cancel always ends this node's view
    // of the run, including a blocking rebuild's token progress.
    hideStudioProgress(node);
    setAssetProgress(node, null);
    clearExportProgress(node);
    scheduleQueueNext(node);
    if (state?.renderStatus) {
      const cleared = pending.length + queuedTasks.length;
      state.renderStatus.textContent = cleared
        ? `Cancel requested; cleared ${cleared} queued run${cleared === 1 ? "" : "s"}.`
        : "Cancel requested.";
    }
  } catch (error) {
    console.error("[FilmAuteurStudio] cancel failed", error);
    if (state?.renderStatus) state.renderStatus.textContent = String(error?.message || error);
  }
}

function actionTaskForId(state, taskId) {
  const id = String(taskId || "");
  if (!state || !id) return null;
  if (state.activeActionTask && String(state.activeActionTask.id || "") === id) {
    return { task: state.activeActionTask, active: true };
  }
  const task = (state.actionQueue || []).find(
    (entry) => entry && String(entry.id || "") === id,
  );
  return task ? { task, active: false } : null;
}

function releaseActionTaskControl(task) {
  if (!task || typeof task.cleanup !== "function") return;
  try { task.cleanup(); } catch (error) {
    console.warn("[FilmAuteurStudio] could not release a queued control", error);
  }
}

// Remove just one item from the queue. A waiting item is unlinked from the
// queue and its pending prompt deleted; a running item has only its own prompt
// stopped, then the pump moves on to the next waiting item.
async function cancelQueuedTask(node, taskId) {
  const state = node?._h3t;
  const found = actionTaskForId(state, taskId);
  if (!state || !found || !found.task) return false;
  const { task, active } = found;
  if (task.cancelled || task.finished) return false;
  task.cancelled = true;
  const label = String(task.label || "Item");
  if (!active) {
    const index = (state.actionQueue || []).indexOf(task);
    if (index >= 0) state.actionQueue.splice(index, 1);
    releaseActionTaskControl(task);
    if (task.status) task.status.textContent = `${label} removed from the queue.`;
    if (task.promptId) {
      try {
        await stopTaskPrompt(node, task, { interruptIfNotPending: false });
      } catch (error) {
        console.warn("[FilmAuteurStudio] could not remove a queued prompt:", error);
      }
    }
    if (!paintActionQueue(node)) setQueueNext(node, "");
    if (!state.activeActionTask && !(state.actionQueue || []).length) state.busy = false;
    updateHeader(node);
    return true;
  }
  if (task.kind === "blocking") {
    state.blockingJob = "idle";
    try {
      if (typeof api.fetchApi === "function") {
        await api.fetchApi("/film_auteur_studio/blocking_cancel", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ node_id: String(node?.id || "") }),
        });
      }
    } catch (error) {
      console.warn("[FilmAuteurStudio] could not stop the camera setup build:", error);
    }
    if (task.status) task.status.textContent = `${label} cancelled.`;
    scheduleQueueNext(node);
  } else if (task.kind === "prompt" || !task.kind) {
    if (task.status) task.status.textContent = `${label} cancelled.`;
    if (String(task.promptId || "")) {
      try {
        await stopTaskPrompt(node, task, { interruptIfNotPending: true });
      } catch (error) {
        console.warn("[FilmAuteurStudio] could not stop a cancelled prompt:", error);
      }
      finishPromptTask(node, task);
    } else if (task.trackedRun?.started) {
      try {
        await interruptComfyQueue();
      } catch (error) {
        console.warn("[FilmAuteurStudio] could not stop a cancelled prompt:", error);
      }
      finishPromptTask(node, task);
    } else {
      // queuePrompt is still answering; runPromptTask stops its own prompt
      // when the answer arrives, so no other running prompt is interrupted.
      finishPromptTask(node, task);
    }
  } else {
    releaseActionTaskControl(task);
    if (task.status) task.status.textContent = `${label} cancelled.`;
  }
  if (!paintActionQueue(node)) setQueueNext(node, "");
  updateHeader(node);
  return true;
}

// A dip fades through one colour for the whole film. It is project data,
// saved with the timeline, not a node setting: an older workflow keeps
// black when it has no choice saved yet.
function buildDipColorRow(node) {
  const colorRow = el("div", "h3t-row");
  colorRow.dataset.widget = "dip_color";
  const colorLabel = el("label", "h3t-label", "Dip Color");
  colorLabel.title = "The colour a dip-to-color transition fades through";
  const colorInput = el("input", "h3t-input");
  colorInput.type = "color";
  const savedColor = String(node._h3t?.project?.dip_color || "").trim();
  colorInput.value = /^#[0-9a-fA-F]{6}$/.test(savedColor) ? savedColor : "#000000";
  colorInput.addEventListener("change", () => {
    if (!node._h3t?.project) return;
    node._h3t.project.dip_color = colorInput.value;
    writeProject(node);
    scheduleDraw(node);
  });
  colorRow.appendChild(colorLabel);
  colorRow.appendChild(colorInput);
  return colorRow;
}

function buildPane(node, tabId) {
  if (tabId === "models") return buildModelsPane(node);
  const pane = el("div", "h3t-pane");
  pane.dataset.tab = tabId;
  if (tabId === "blocking") {
    const state = node._h3t;
    // The bar matches the Assets and Storyboards tabs: one boxed row that
    // starts with its action button, then the view name and the count, all
    // read from the left.
    const head = el("div", "h3t-blocking-head");
    const regen = el("button", "h3t-gen-btn h3t-blocking-regen", "Generate Camera Setups");
    regen.type = "button";
    regen.title = (
      "Reset every shot's blocking setup and build it again from the shot text; "
      + "with Blocking LLM on, the Models tab's text model stages each shot"
    );
    regen.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      requestBlockingRegenerate(node, regen);
    });
    head.appendChild(regen);
    head.appendChild(el("span", "h3t-shots-title", "Blocking"));
    const status = el("span", "h3t-gen-status", "");
    head.appendChild(status);
    pane.appendChild(head);
    const host = el("div", "h3t-blocking-host");
    pane.appendChild(host);
    if (state) {
      // This pane owned the old host; its viewport must not keep drawing into
      // a detached element. Clearing the shot key rebuilds it below.
      if (state.blockingEditor) {
        state.blockingEditor.destroy();
        state.blockingEditor = null;
      }
      state.blockingShotId = "";
      state.blockingCreating = false;
      state.paneBlocking = host;
      state.blockingStatus = status;
    }
    return pane;
  }
  if (tabId === "shots") {
    const head = el("div", "h3t-shots-head");
    head.appendChild(el("span", "h3t-shots-title", "Shot List"));
    head.appendChild(buildShotPromptsButton(node));
    pane.appendChild(head);
    pane.appendChild(buildShotsPane(node));
    return pane;
  }
  const wantsRefs = tabId === "references" || tabId === "storyboards";
  if (wantsRefs) pane.appendChild(buildGenerateBar(node, tabId));
  const sampling = tabId === "sampling";
  const samplingImage = new Set(SAMPLING_IMAGE_SETTINGS);
  const samplingItems = sampling
    ? new Map((node.widgets || []).map((item) => [item.name, item]))
    : null;
  if (sampling) pane.appendChild(el("div", "h3t-section", "Video"));
  const seen = new Set();
  for (const widgetItem of node.widgets || []) {
    if (widgetItem.name === DOM_NAME) continue;
    if (HIDDEN_WIDGETS.has(widgetItem.name)) continue;
    if (widgetItem.type === "converted-widget") continue;
    if (tabId === "references"
        && (widgetItem.name === "audio_drive" || widgetItem.name === "audio_drive_mode")) continue;
    if (sampling && samplingImage.has(widgetItem.name)) continue;
    if (widgetTab(widgetItem.name) !== tabId) continue;
    if (seen.has(widgetItem.name)) continue;
    seen.add(widgetItem.name);
    if (SECTION_START[widgetItem.name]) {
      pane.appendChild(el("div", "h3t-section", SECTION_START[widgetItem.name]));
    }
    pane.appendChild(buildControl(node, widgetItem));
    if (sampling && widgetItem.name === "enforce_cuts" && !seen.has("dip_color")) {
      // Dip Color follows Enforce Cuts, right after Overlap Frames in the flow.
      pane.appendChild(buildDipColorRow(node));
      seen.add("dip_color");
    }
  }
  if (sampling) {
    if (!seen.has("dip_color")) {
      pane.appendChild(buildDipColorRow(node));
      seen.add("dip_color");
    }
    pane.appendChild(el("div", "h3t-section", "Image"));
    for (const name of SAMPLING_IMAGE_SETTINGS) {
      const item = samplingItems.get(name);
      if (!item || widgetTab(name) !== "sampling" || seen.has(name)) continue;
      seen.add(name);
      pane.appendChild(buildControl(node, item));
    }
  }
  if (tabId === "output") {
    const row = pane.querySelector('[data-widget="ntfy_topic"]');
    if (row) {
      const test = el("button", "h3t-gen-btn", "Send test alert");
      test.type = "button";
      test.title = "Send a test alert to this topic now";
      const status = el("span", "h3t-gen-status", "");
      test.addEventListener("click", async (event) => {
        event.preventDefault();
        event.stopPropagation();
        const topic = String(widget(node, "ntfy_topic")?.value || "").trim();
        if (!topic) {
          status.textContent = "Enter a topic first.";
          return;
        }
        test.disabled = true;
        status.textContent = "Sending...";
        try {
          const response = await api.fetchApi("/film_auteur_studio/ntfy_test", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ topic }),
          });
          const data = await readJson(response);
          if (!response.ok || !data.sent) {
            throw new Error(data.error || `HTTP ${response.status}`);
          }
          status.textContent = "Sent. Check the phone.";
        } catch (error) {
          status.textContent = `Failed: ${error?.message || error}`;
        } finally {
          test.disabled = false;
        }
      });
      row.appendChild(test);
      row.appendChild(status);
    }
  }
  if (tabId === "controlnet") {
    // Enable ControlNet and Include Canny edges are appended last in the node
    // schema so every earlier widget keeps its saved positional value. The
    // first goes above the rows it switches off; the second goes above the
    // thresholds that only matter once it is on.
    const enableRow = pane.querySelector('[data-widget="enable_controlnet"]');
    if (enableRow) pane.insertBefore(enableRow, pane.firstChild);
    const edgeRow = pane.querySelector('[data-widget="include_canny_edges"]');
    const thresholdRow = pane.querySelector('[data-widget="canny_low_threshold"]');
    if (edgeRow && thresholdRow) pane.insertBefore(edgeRow, thresholdRow);
  }
  if (wantsRefs) {
    const refs = el("div", "h3t-refs");
    refs.dataset.role = "refs";
    pane.appendChild(refs);
  }
  if (!seen.size && !wantsRefs) {
    pane.appendChild(el("div", "h3t-empty", "Nothing on this tab yet."));
  }
  return pane;
}

// The manual refresh for the planned prompts. The project-file save fills them
// in automatically; this posts the project to the node's prompt route on demand
// and records every shot's exact H3 text again, with no queue job and no render.
function buildShotPromptsButton(node) {
  const button = el("button", "h3t-shots-prompts", CONTROL_LABELS.buildPrompts);
  button.type = "button";
  button.title = (
    "Record the exact H3 conditioning prompt for every shot, without rendering "
    + "anything; an edited shot's prompt is rebuilt too"
  );
  button.addEventListener("click", async (event) => {
    event.preventDefault();
    event.stopPropagation();
    button.disabled = true;
    const asked = await requestPlannedPrompts(node, { force: true, always: true });
    button.disabled = false;
    if (!asked) return;
    button.textContent = "Prompts ready";
    setTimeout(() => { button.textContent = CONTROL_LABELS.buildPrompts; }, 1500);
  });
  return button;
}

function buildShotsPane(node) {
  const list = el("div", "h3t-shots");
  list.dataset.role = "shots";
  return list;
}

// The seconds a clip's edges have been stretched past its rendered material:
// the head and tail totals H3 still has to generate. The clip's panel on the
// Timeline offers to apply them and the timeline shades them, so an extended
// clip never reads as finished material it does not have.
function shotPendingExtension(shot) {
  const head = Math.max(0, Number(shot?.extend_head) || 0);
  const tail = Math.max(0, Number(shot?.extend_tail) || 0);
  return round3(head + tail);
}

// The story-beats sheet is one "[Shot N]" block per shot. The Shot List shows a
// row's own block and edits it in place, so beats are read by their header
// rather than by line position: removing one shot's beats must never hand the
// next shot's beats to the shot before it.
const STORY_BEAT_HEADER = /^\s*\[\s*shot\s+(\d+)\s*\]/i;

// The sheet the editor and the render both read: the project's recorded beats
// first, then whatever the Script tab still carries.
function storyBeatSource(node, { fromProject = true } = {}) {
  const project = node?._h3t?.project;
  const write = project?.write && typeof project.write === "object" ? project.write : null;
  const stored = fromProject
    ? String(write?.story_beats || "").trim() || String(project?.story_beats || "").trim()
    : "";
  return socketOutputText(node, "story_beats", 2).trim()
    || stored
    || String(widget(node, "story_beats_text")?.value ?? "");
}

function storyBeatBlocks(text) {
  const blocks = [];
  let current = null;
  for (const line of String(text || "").split(/\r?\n/)) {
    const header = STORY_BEAT_HEADER.exec(line);
    if (header) {
      current = { index: Number(header[1]), lines: [line] };
      blocks.push(current);
    } else if (current && line.trim()) {
      current.lines.push(line);
    }
  }
  return blocks;
}

// One shot's beat block with its "[Shot N]" header removed: the header only
// numbers the block, and a single-shot render rewrites that number itself.
function shotBeatsText(text, shotIndex) {
  const index = Number(shotIndex) || 0;
  if (!index) return "";
  const block = storyBeatBlocks(text).find((entry) => entry.index === index);
  if (!block) return "";
  const head = block.lines[0].replace(STORY_BEAT_HEADER, "").trim();
  return [head, ...block.lines.slice(1)]
    .filter((line) => line.trim())
    .join("\n")
    .trim();
}

// Put an edited shot's beats back into the sheet, keeping every other shot's
// block exactly as it was and inserting a new block in shot order.
function withShotBeats(text, shotIndex, body) {
  const index = Number(shotIndex) || 0;
  if (!index) return String(text || "");
  const lines = String(text || "").split(/\r?\n/);
  const bodyText = String(body || "").trim();
  const replacement = bodyText ? [`[Shot ${index}] ${bodyText}`] : [];
  const start = lines.findIndex((line) => {
    const header = STORY_BEAT_HEADER.exec(line);
    return header && Number(header[1]) === index;
  });
  if (start < 0) {
    if (!bodyText) return lines.join("\n").trim();
    let insertAt = lines.length;
    for (let position = 0; position < lines.length; position += 1) {
      const header = STORY_BEAT_HEADER.exec(lines[position]);
      if (header && Number(header[1]) > index) {
        insertAt = position;
        break;
      }
    }
    lines.splice(insertAt, 0, replacement[0]);
    return lines.join("\n").trim();
  }
  let stop = lines.length;
  for (let position = start + 1; position < lines.length; position += 1) {
    if (STORY_BEAT_HEADER.test(lines[position])) {
      stop = position;
      break;
    }
  }
  lines.splice(start, stop - start, ...replacement);
  return lines.join("\n").trim();
}

// What More shows: the shot as it was written, before the list filtered it down
// to one line with its shot type. A rewritten description is what the shot
// renders from, so it is what the full text shows.
function shotFullDescription(shot, shots) {
  const display = shotSetupAndDescription(shot, shots);
  const body = String(shot.description || "").trim()
    || shotOwnText(shot, shots).trim()
    || display.description;
  const setup = display.setup;
  if (body && setup && !body.toUpperCase().startsWith(setup.toUpperCase())) {
    return `${setup}\n\n${body}`;
  }
  return body;
}

// The edge line under a clip in the shots list: the seconds it still owes, or
// why a head extension is not generating yet. The waiting state is worked out
// from the clips before it, not stored on the shot, so re-rendering that earlier
// clip clears it without touching this row's shot. `missing` holds the ids of
// clips whose segment file is gone, which the renderer treats as unusable.
function shotEdgeNote(shot, shots = [], missing = []) {
  const head = Number(shot?.extend_head) || 0;
  const pending = head + (Number(shot?.extend_tail) || 0);
  const trimmed = (Number(shot?.trim_in) || 0) + (Number(shot?.trim_out) || 0);
  const missingIds = Array.isArray(missing) ? missing : [];
  const index = Array.isArray(shots) ? shots.indexOf(shot) : -1;
  const earlier = index < 0 ? [] : shots.slice(0, index);
  const usableBefore = earlier.some(
    (item) => item && item.segment && !missingIds.includes(item.id),
  );
  const lostBefore = earlier.some(
    (item) => item && item.segment && missingIds.includes(item.id),
  );
  // A head extension continues from the clip before: until one of them has a
  // segment file that is still there, there is nothing to continue from.
  if (head > 0.0005 && index >= 0 && !usableBefore) {
    return lostBefore
      ? ` · ${head.toFixed(2)}s waits: the clip before it is missing`
      : ` · ${head.toFixed(2)}s waits for the clip before it`;
  }
  if (pending > 0.0005) return ` · ${pending.toFixed(2)}s to generate`;
  if (trimmed > 0.0005) return ` · ${trimmed.toFixed(2)}s trimmed`;
  return "";
}

// The Shots list shows one shot's own setup and description. A prompt carries the whole film:
// trigger words and subject definitions ahead of the shot lines, one [Shot N] line per shot, then
// the soundscape and score. Everything but this shot's own line is filtered out here, so the list
// reads as the shot instead of the H3 request.
const H3_SECTION_HEADER = /^(trigger_words|style|subject_definitions|summary|retention_analysis|detailed_description|integrated_multimodal_description|overall_soundscape|non_diegetic_music)\s*:/i;
// A scene heading is "INT./EXT. <location>" with an optional time of day, at the start of the
// shot's text or right after the camera clause. A heading with no time of day ("INT. VAN") is
// still a heading, so it ends at the time of day or at the end of its own sentence.
const SCENE_SLUG = /^(?:INT\.|EXT\.|INT\.\/EXT\.|EXT\.\/INT\.|EXT\/INT\.|I\/E\.|EST\.)/i;
const SCENE_TIME_OF_DAY = /^[ \t][^\n]{1,80}?[-\u2013\u2014]\s*(?:DAY|NIGHT|DAWN|DUSK|CONTINUOUS|LATER|MORNING|AFTERNOON|EVENING|MIDNIGHT|MAGIC HOUR)\b/i;

function sceneHeadingAt(text, index) {
  const tail = String(text || "").slice(index);
  const slug = SCENE_SLUG.exec(tail);
  if (!slug) return "";
  const rest = tail.slice(slug[0].length);
  const timed = SCENE_TIME_OF_DAY.exec(rest);
  if (timed) return slug[0] + timed[0];
  const bare = /^[ \t]+[^\n]{1,80}?(?=\.(?:\s|$)|$)/.exec(rest);
  return bare ? slug[0] + bare[0] : "";
}

function findSceneHeading(line) {
  const text = String(line || "");
  if (SCENE_SLUG.test(text)) {
    const heading = sceneHeadingAt(text, 0);
    if (heading.trim()) return { index: 0, text: heading };
  }
  // Only after a camera clause: an "int." inside the action is a reference, not a heading.
  const camera = /(?:^|\s)as\s+/i.exec(text);
  if (camera) {
    const index = camera.index + camera[0].length;
    if (SCENE_SLUG.test(text.slice(index))) {
      const heading = sceneHeadingAt(text, index);
      if (heading.trim()) return { index, text: heading };
    }
  }
  return null;
}

// The scene run: a cut inside one place at one locked hour keeps the camera's position, so the
// section a prompt splits the scene into is not a new run. A new place, a named hour that differs,
// and a deliberate clock jump each start one. film_auteur_studio_plan._scene_place and its
// neighbours apply the same reading; tests/test_film_auteur_studio_camera_parity.py keeps them in
// step.
const SCENE_HOUR_SUFFIX = /[-\u2013\u2014]\s*(DAY|NIGHT|DAWN|DUSK|MORNING|AFTERNOON|EVENING|MIDNIGHT|MAGIC HOUR)\s*$/i;
const SCENE_TIME_WORD = "(?:MORNING|AFTERNOON|EVENING|NIGHT|DAY|DAWN|DUSK)";
const SCENE_TIME_JUMP_PHRASE = `(?:(?:THE\\s+)?(?:NEXT|FOLLOWING)\\s+${SCENE_TIME_WORD}|(?:A\\s+)?(?:MOMENTS?\\s+)?LATER(?:\\s+THAT\\s+(?:SAME\\s+)?${SCENE_TIME_WORD})?)`;
const SCENE_TIME_JUMP_SUFFIX = new RegExp(`[-\\u2013\\u2014]\\s*(?<jump>${SCENE_TIME_JUMP_PHRASE})\\s*$`, "i");
const SCENE_TIME_SUFFIX = new RegExp(
  `\\s*[-\\u2013\\u2014]\\s*(?:${SCENE_TIME_JUMP_PHRASE}|CONTINUOUS|LATER|MORNING|AFTERNOON|EVENING|NIGHT|DAY|DAWN|DUSK|MIDNIGHT|MAGIC HOUR)\\s*$`,
  "i",
);

function sceneHeadingForShot(shot) {
  if (!shot || typeof shot !== "object") return "";
  for (const field of ["heading", "action", "description", "prompt"]) {
    const text = String(shot[field] || "");
    if (!SCENE_SLUG.test(text)) continue;
    const heading = sceneHeadingAt(text, 0);
    if (heading.trim()) return heading;
  }
  return "";
}

// A project written before shot lines carried headings can still describe a
// one-scene film: every shot in it plays in that scene, so its single locked
// screenplay heading is the shot's heading too.
function soleScreenplayHeading(project) {
  const raw = String(project?.write?.script || project?.script || "");
  const text = raw
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<\/(?:p|div|li|h[1-6]|tr)>/gi, "\n")
    .replace(/<[^>]*>/g, " ");
  const headings = [];
  for (const line of text.split(/\r?\n/)) {
    const clean = line.replace(/\s+/g, " ").trim().toUpperCase();
    if (!SCENE_SLUG.test(clean)) continue;
    const heading = sceneHeadingAt(clean, 0).replace(/\s+/g, " ").trim();
    if (heading) headings.push(heading);
  }
  const unique = [...new Set(headings)];
  return unique.length === 1 ? unique[0] : "";
}

function shotListHeading(shot, fallbackHeading = "") {
  const label = String(shot?.label || "").trim();
  const heading = (sceneHeadingForShot(shot) || fallbackHeading)
    .replace(/\s+/g, " ").trim().toUpperCase();
  if (!label) return heading;
  if (!heading) return label;
  return label.toUpperCase().includes(heading) ? label : `${label} - ${heading}`;
}

function sceneHourForShot(shot) {
  const heading = sceneHeadingForShot(shot);
  const found = SCENE_HOUR_SUFFIX.exec(heading);
  if (found) return found[1].toUpperCase();
  const jumped = SCENE_TIME_JUMP_SUFFIX.exec(heading);
  if (jumped) {
    const words = jumped.groups.jump.toUpperCase().split(/\s+/);
    for (const word of ["MORNING", "AFTERNOON", "EVENING", "NIGHT", "DAY", "DAWN", "DUSK"]) {
      if (words.includes(word)) return word;
    }
  }
  return "";
}

function sceneTimeJump(shot) {
  return SCENE_TIME_JUMP_SUFFIX.test(sceneHeadingForShot(shot));
}

function scenePlaceForShot(shot) {
  let place = sceneHeadingForShot(shot);
  while (place) {
    const stripped = place.replace(SCENE_TIME_SUFFIX, "").trim();
    if (stripped === place) break;
    place = stripped;
  }
  return place.toUpperCase().split(/\s+/).filter(Boolean).join(" ");
}


function shotDescriptionBody(prompt) {
  const text = String(prompt || "");
  const lines = text.split(/\r?\n/);
  if (!lines.some((line) => H3_SECTION_HEADER.test(line))) return text;
  const kept = [];
  let inShots = false;
  for (const line of lines) {
    const header = line.match(H3_SECTION_HEADER);
    if (header) {
      inShots = header[1].toLowerCase() === "integrated_multimodal_description";
      const rest = line.slice(header[0].length).trim();
      if (inShots && rest) kept.push(rest);
      continue;
    }
    if (inShots) kept.push(line);
  }
  return kept.join("\n");
}

function shotLocalNumber(shot, shots) {
  let local = 0;
  for (const item of shots || []) {
    if (item.section !== shot.section) continue;
    if (isPlannedScene(item)) {
      // A scene row stands for all of its members, so it advances the
      // section's numbering by its member count, not by one.
      const at = item.scene_shots.findIndex((member) => member?.id === shot.id);
      if (at >= 0) return local + at + 1;
      local += item.scene_shots.length;
      continue;
    }
    local += 1;
    if (item.id === shot.id) return local;
  }
  return Number(shot.index) || 1;
}

// The one camera split, shared by the plan (which stores the result on each shot) and the Shots
// tab (which renders it): a clause is a camera phrase when it is about a camera, and everything
// else on the line is the action. film_auteur_studio_plan.split_shot_camera applies the same rule;
// the two are kept in step by tests/test_film_auteur_studio_camera_parity.py.
const H3_CAMERA_WORD = /\b(?:shot|angle|close[- ]?up|camera|lens|framing|frame|push|pull|zoom|pan|tilt|track|truck|dolly|crane|handheld|hand-held|overhead|pov|view|perspective|arc|whip|static|wide|medium|establishing|over-the-shoulder)\b/i;
const H3_WORD = /[A-Za-z][A-Za-z'\u2019-]*/g;
// A finite verb is what turns a clause into action: "walks", "gets", "parked".
const H3_VERB_LIKE = /^[a-z]{3,}(?:s|ed)$/i;
// The formatter gives such a clause an article ("an over Bob's shoulder"), so one is skipped.
const H3_ARTICLE = new Set(["a", "an", "the"]);
// A clause that opens with a preposition and has no verb places the camera instead.
const H3_PREPOSITION = new Set(
  ("over under behind above below through across inside outside beside between beyond from in on at"
    + " by near around along past against").split(" "),
);
const H3_AS_CLAUSE = /^([^.]{1,120}?)\s+as\s+(.+)$/i;
const H3_SENTENCE = /^([^.]{1,160}\.)\s*(.+)$/;

// The one camera rule: a clause is a camera phrase when its head noun is a camera word - the first
// one no finite verb comes before. "a view of the parked cars" is about the view, while "The crowd
// gets a view" is about the crowd and "A car parked outside" never names a camera at all. A clause
// opening with a preposition and carrying no verb places the camera instead ("over Bob's
// shoulder", "from the doorway").
function clauseHeadsCamera(clause) {
  const tokens = [...String(clause || "").matchAll(H3_WORD)].map((match) => match[0].toLowerCase());
  for (let position = 0; position < tokens.length; position += 1) {
    if (!H3_CAMERA_WORD.test(tokens[position])) continue;
    if (!tokens.slice(0, position).some((before) => H3_VERB_LIKE.test(before))) return true;
  }
  const opening = H3_ARTICLE.has(tokens[0]) ? tokens.slice(1) : tokens;
  return (
    opening.length > 0
    && H3_PREPOSITION.has(opening[0])
    && !tokens.some((token) => H3_VERB_LIKE.test(token))
  );
}

function splitShotCamera(text) {
  const value = String(text || "").replace(/\s+/g, " ").trim();
  if (!value) return { camera: "", action: "" };
  // The formatter writes the shot's scene heading first; it names where the shot plays, so it is
  // never the camera phrase and stays on the action the Shots list renders.
  const found = findSceneHeading(value);
  const heading = found && found.index === 0 ? found.text : "";
  const line = heading
    ? value.slice(heading.length).replace(/^[\s,;:.\-\u2013\u2014]+/, "").trim()
    : value;
  let camera = "";
  let action = "";
  const clause = H3_AS_CLAUSE.exec(line);
  if (clause && clauseHeadsCamera(clause[1])) {
    camera = clause[1];
    action = clause[2];
  } else {
    const sentence = H3_SENTENCE.exec(line);
    if (sentence && clauseHeadsCamera(sentence[1])) {
      camera = sentence[1];
      action = sentence[2];
    }
  }
  // Only the punctuation joining the camera phrase to the action comes off; the action's own full
  // stop stays.
  camera = camera.replace(/\s+/g, " ").trim();
  action = action.replace(/\s+/g, " ").replace(/^[\s,;:.\-\u2013\u2014]+/, "").trim();
  if (!camera || !action) {
    camera = "";
    action = line;
  }
  if (heading) action = action ? `${heading}. ${action}` : `${heading}.`;
  return { camera, action };
}

// A cut that keeps the camera's angle keeps the camera's position: every shot is generated from
// the same style block and the same subject definitions, so the second frame lands where the
// first one stood and the cut reads as a jump cut, however far the framing was pushed in or
// pulled back. The breakdown writes each shot's camera on its own, so this is the deterministic
// backstop, run before the plan is shown or rendered: within one scene, a shot that repeats an
// angle the run has already used moves to the angle it used longest ago, on the same side of
// the action line, so the pass cycles through every alternate before returning to one.
// film_auteur_studio_plan.vary_shot_camera_angles applies the same pass before the node renders;
// the two are kept in step by tests/test_film_auteur_studio_camera_parity.py.
// The camera a shot line that names none is planned with: a neutral eye-level
// wide, the least presumptuous framing, which the variation pass then moves the
// next shot off. film_auteur_camera.py owns the same phrase and the parity test
// compares it through CAMERA_ANGLE_TABLE's fallback.
const FALLBACK_SHOT_CAMERA = "a wide shot";
const CAMERA_ANGLE_PATTERNS = [
  ["reverse angle", /reverse[\s-]+angle|from\s+the\s+opposite\s+side|the\s+opposite\s+angle/i],
  ["low angle", /low[\s-]+angle|worm'?s[\s-]*eye|from\s+below|looking\s+up\b|low(?=[\s-]+(?:extreme[\s-]+wide|wide|full|medium(?:\s+wide)?|close)[\s-]+(?:angle|shot)\b)/i],
  ["high angle", /high[\s-]+angle|top[\s-]+down|overhead|from\s+above|looking\s+down\b|high(?=[\s-]+(?:extreme[\s-]+wide|wide|full|medium(?:\s+wide)?|close)[\s-]+(?:angle|shot)\b)/i],
  ["over-the-shoulder", /over[\s-]+the[\s-]+shoulder|\bO\.?T\.?S\.?\b/i],
  ["dutch angle", /dutch[\s-]+(?:angle|tilt)|canted\s+(?:framing|angle|horizon)/i],
  ["eye-level", /eye[\s-]*level|at\s+eye\s+height|straight[\s-]+on|dead[\s-]+on/i],
];
// Inline wording replaces an existing phrase; the tail wording is appended to a camera phrase
// that never named an angle, so both read as normal camera language.
const CAMERA_ANGLE_TEXT = {
  "eye-level": "eye-level",
  "low angle": "low-angle",
  "high angle": "high-angle",
  "over-the-shoulder": "over-the-shoulder",
  "dutch angle": "Dutch-angle",
  "reverse angle": "reverse angle",
};
const CAMERA_ANGLE_TAIL = {
  "eye-level": "at eye level",
  "low angle": "from a low angle",
  "high angle": "from a high angle",
  "over-the-shoulder": "over-the-shoulder",
  "dutch angle": "at a Dutch angle",
  "reverse angle": "from a reverse angle",
};
// Neutral reframes only: they change the angle without crossing to the other side of the action
// line, so screen direction never mirrors across the cut.
const CAMERA_ANGLE_ALTERNATES = {
  "eye-level": ["low angle", "high angle", "over-the-shoulder"],
  "low angle": ["eye-level", "high angle", "over-the-shoulder"],
  "high angle": ["eye-level", "low angle", "over-the-shoulder"],
  "over-the-shoulder": ["low angle", "eye-level", "high angle"],
  "dutch angle": ["eye-level", "low angle", "high angle"],
  "reverse angle": ["eye-level", "low angle", "high angle"],
};

// The size ladder is the plan's second axis: once a run has used every angle at one
// distance, the next shot steps to the next rung so a long run of one written camera
// still gets a setup it has not used. film_auteur_camera.py owns the same table.
const CAMERA_SIZES = [
  "extreme wide", "wide", "full", "medium wide", "medium",
  "medium close", "close", "extreme close",
];
const CAMERA_SIZE_PATTERNS = [
  ["extreme wide", /extreme[\s-]+wide(?:[\s-]+shot)?|\bE\.?W\.?S\.?\b|aerial\s+(?:shot|view)/i],
  ["extreme close", /extreme[\s-]+close(?:[\s-]*up)?|\bE\.?C\.?U\.?\b|macro\s+shot/i],
  ["medium close", /medium[\s-]+close(?:[\s-]*up)?|\bM\.?C\.?U\.?\b/i],
  ["medium wide", /medium[\s-]+wide(?:[\s-]+shot)?/i],
  ["close", /close(?:[\s-]*up)?|\bC\.?U\.?\b|tight\s+(?:shot|framing|on)\b|insert\s+shot|detail\s+shot/i],
  ["full", /full[\s-]+(?:body\s+)?shot|cowboy\s+shot/i],
  ["wide", /(?:wide|long|establishing)[\s-]+(?:angle\s+)?shot|\bwide\b/i],
  ["medium", /medium[\s-]+(?:shot|two[\s-]?shot)|\bmid[\s-]+shot\b|\bmedium\b/i],
];
const CAMERA_SIZE_TEXT = {
  "extreme wide": "extreme wide shot", wide: "wide shot", full: "full shot",
  "medium wide": "medium wide shot", medium: "medium shot",
  "medium close": "medium close-up", close: "close-up", "extreme close": "extreme close-up",
};

// This is the client's mirror of film_auteur_camera.py, the one table the plan and the writer
// read. tests/test_film_auteur_studio_camera_parity.py compares the two tables, so neither the
// wording nor the patterns can change on one side alone.
const CAMERA_ANGLE_TABLE = {
  patterns: CAMERA_ANGLE_PATTERNS.map(([name, pattern]) => ({
    name,
    source: pattern.source,
    flags: pattern.flags,
  })),
  text: CAMERA_ANGLE_TEXT,
  tail: CAMERA_ANGLE_TAIL,
  alternates: CAMERA_ANGLE_ALTERNATES,
  fallback: FALLBACK_SHOT_CAMERA,
  sizes: CAMERA_SIZES,
  sizePatterns: CAMERA_SIZE_PATTERNS.map(([name, pattern]) => ({
    name,
    source: pattern.source,
    flags: pattern.flags,
  })),
  sizeText: CAMERA_SIZE_TEXT,
};

function cameraAngle(camera) {
  for (const [name, pattern] of CAMERA_ANGLE_PATTERNS) {
    const found = pattern.exec(String(camera || ""));
    if (found) return [name, found];
  }
  return ["eye-level", null];
}

function cameraSize(camera) {
  for (const [name, pattern] of CAMERA_SIZE_PATTERNS) {
    const found = pattern.exec(String(camera || ""));
    if (found) return [name, found];
  }
  return ["medium", null];
}

function cameraStep(size, direction) {
  const index = CAMERA_SIZES.indexOf(size) + direction;
  if (index >= 0 && index < CAMERA_SIZES.length) {
    return [CAMERA_SIZES[index], direction];
  }
  return [CAMERA_SIZES[CAMERA_SIZES.indexOf(size) - direction], -direction];
}

function cameraCase(replacement, original) {
  return /^[A-Z]/.test(original)
    ? replacement.slice(0, 1).toUpperCase() + replacement.slice(1)
    : replacement;
}

function reframeCamera(camera, sizeMatch, angleMatch, newSize, newAngle, sizeText) {
  let text = String(camera || "").trim();
  const edits = [];
  const tails = [];
  if (newSize) {
    if (sizeMatch) {
      edits.push([
        sizeMatch.index,
        sizeMatch.index + sizeMatch[0].length,
        cameraCase(sizeText[newSize], sizeMatch[0]),
      ]);
    } else {
      tails.push(sizeText[newSize]);
    }
  }
  if (newAngle) {
    if (angleMatch) {
      let start = angleMatch.index;
      const end = start + angleMatch[0].length;
      let source;
      let replacement;
      // "at eye level" is one prepositional phrase: swapping only the words "eye level" would
      // leave "at reverse angle" behind, so the preposition goes with the angle and the full
      // phrase comes back.
      const lead = /(?:at|from)\s+$/i.exec(text.slice(0, start));
      if (lead) {
        start = lead.index;
        source = lead[0];
        replacement = CAMERA_ANGLE_TAIL[newAngle];
      } else if (/^(?:at|from)\s+/i.test(angleMatch[0])) {
        source = angleMatch[0];
        replacement = CAMERA_ANGLE_TAIL[newAngle];
      } else {
        source = angleMatch[0];
        replacement = CAMERA_ANGLE_TEXT[newAngle];
      }
      edits.push([start, end, cameraCase(replacement, source)]);
    } else {
      tails.push(CAMERA_ANGLE_TAIL[newAngle]);
    }
  }
  if (!edits.length && !tails.length) return camera;
  edits.sort((left, right) => right[0] - left[0]);
  for (const [start, end, replacement] of edits) {
    text = text.slice(0, start) + replacement + text.slice(end);
  }
  const body = text.replace(/[ .,;:]+$/, "");
  if (!body) return camera;
  return tails.length ? `${body}, ${tails.join(", ")}.` : `${body}.`;
}

function reframeCameraAngle(camera, match, angle) {
  return reframeCamera(camera, null, match, null, angle, {});
}

// The angle pass tracks the angle and the distance, not where the camera
// physically stands. A phrase such as "from the doorway" is therefore left
// alone when the second shot changes only its angle. This pass reads the
// explicit set position and moves only the second shot's position when its
// neighbour stood there already, along the same side of the action line.
const CAMERA_POSITION_RE = /\b(away\s+from|in\s+front\s+of|next\s+to|across\s+from|from\s+behind|from\s+inside|from\s+outside|beside|behind|near|along|outside|inside|through|over|under|against|across|by|in|on|at|from)\s+([A-Za-z0-9'’\-]+(?:\s+[A-Za-z0-9'’\-]+){0,7})/gi;
// A phrase after these words is camera language, not a place in the set.
const CAMERA_POSITION_NONPLACE = /\b(?:angle|shot|camera|frame|framing|view|level|height)\b/i;
// A side phrase names the side of the action line the camera already stands on.
// Moving along that same side keeps screen direction; swapping its side word
// would mirror it.
const CAMERA_POSITION_SIDE = /\b(?:opposite|far|other|near)\s+side\b/i;

function cameraPosition(camera) {
  const text = String(camera || "").replace(/\s+/g, " ").trim();
  const pattern = new RegExp(CAMERA_POSITION_RE.source, CAMERA_POSITION_RE.flags);
  let match;
  while ((match = pattern.exec(text)) !== null) {
    const prep = match[1].replace(/\s+/g, " ").toLowerCase();
    const object = match[2].trim();
    if (!object) continue;
    const phrase = match[0];
    if (CAMERA_ANGLE_PATTERNS.some(([, angle]) => angle.test(phrase))) continue;
    if (CAMERA_POSITION_NONPLACE.test(object)) continue;
    return {
      prep,
      object,
      text: phrase,
      key: `${prep} ${object}`.toLowerCase().replace(/’/g, "'").replace(/\s+/g, " ").trim(),
      start: match.index,
      end: match.index + phrase.length,
    };
  }
  return null;
}

function alternateCameraPosition(position) {
  const { prep, object, text } = position;
  if (prep === "from" && CAMERA_POSITION_SIDE.test(object)) {
    return `from farther along ${object}`;
  }
  return `from farther back ${text}`;
}

function replaceCameraPosition(camera, position, replacement) {
  const text = String(camera || "");
  const edited = text.slice(0, position.start)
    + cameraCase(replacement, position.text)
    + text.slice(position.end);
  return edited.replace(/\s+/g, " ").trim();
}

// Set-relative positions for a shot whose line names no explicit one. They
// never claim a feature the prompt did not establish, and every phrase starts
// with a preposition cameraPosition reads. None says "opposite side": the
// camera-angle table reads that wording as a reverse angle, not a position.
const GENERIC_CAMERA_POSITIONS = [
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
];
const CAMERA_POSITION_PLACEHOLDERS = new Set([
  "n/a", "na", "none", "null", "unknown", "-", "empty",
]);

function cleanCameraPosition(value) {
  return String(value || "").replace(/\s+/g, " ").trim().replace(/[ .,;:]+$/, "");
}

function appendCameraPosition(camera, position) {
  const text = cleanCameraPosition(camera);
  const phrase = cleanCameraPosition(position);
  if (!text || !phrase) return text;
  if (text.toLowerCase().includes(phrase.toLowerCase())) return text;
  return `${text}, ${phrase.replace(/^[ ,;]+/, "")}`;
}

function nextGenericCameraPosition(used) {
  for (const phrase of GENERIC_CAMERA_POSITIONS) {
    const position = cameraPosition(phrase);
    if (position && !used.has(position.key)) return { phrase, key: position.key };
  }
  // A very long run can outlast the wording. Repeat the first phrase rather
  // than invent a feature; every shot still states a physical vantage.
  const phrase = GENERIC_CAMERA_POSITIONS[0];
  const position = cameraPosition(phrase);
  return { phrase, key: position ? position.key : "" };
}

function settleShotCameraPosition(shot, used) {
  let camera = cleanCameraPosition(shot.camera);
  shot.camera = camera;
  if (!camera) {
    shot.camera_position = "";
    return;
  }
  let position = cameraPosition(camera);
  const field = cleanCameraPosition(shot.camera_position);
  if (!position && field && !CAMERA_POSITION_PLACEHOLDERS.has(field.toLowerCase())
      && cameraPosition(field)) {
    camera = appendCameraPosition(camera, field);
    shot.camera = camera;
    position = cameraPosition(camera);
  }
  if (position) {
    shot.camera_position = position.text;
    used.add(position.key);
    return;
  }
  const { phrase, key } = nextGenericCameraPosition(used);
  shot.camera = appendCameraPosition(camera, phrase);
  shot.camera_position = phrase;
  if (key) used.add(key);
}

function varyShotCameras(shots) {
  if (!Array.isArray(shots)) return shots;
  let runStarted = false;
  let previousSection;
  let place = "";
  let locked = "";
  const usedAt = new Map();
  const usedAngles = new Set();
  const usedPositions = new Set();
  let direction = 1;
  for (const [position, shot] of shots.entries()) {
    if (!shot || typeof shot !== "object") continue;
    const section = shot.section;
    const boundary = runStarted && section !== previousSection;
    const shotPlace = scenePlaceForShot(shot);
    const ownHour = sceneHourForShot(shot);
    const jumped = sceneTimeJump(shot);
    // The hour this shot plays at if it continues the current place run. A
    // named hour at the head of a new section is the writer's new scene, so it
    // is not inherited from the previous section's lock.
    let shotLocked;
    if (shotPlace) {
      if (jumped || (boundary && ownHour)) shotLocked = ownHour;
      else if (shotPlace === place) shotLocked = locked || ownHour;
      else shotLocked = ownHour;
    } else {
      shotLocked = jumped ? ownHour : (locked || ownHour);
    }
    let newRun = !runStarted;
    if (boundary && !newRun) {
      if (!shotPlace || !place || shotPlace !== place || jumped || shotLocked !== locked) {
        newRun = true;
      }
    }
    // A heading change starts a new place run even when both scenes stay in
    // one prompt section. The angle pass keeps its own section rule; only the
    // generic position rotation restarts here.
    const placeChanged = Boolean(shotPlace) && runStarted && shotPlace !== place;
    if (newRun) {
      usedAt.clear();
      usedAngles.clear();
      usedPositions.clear();
      direction = 1;
      // An unknown place starts a blank run: it cannot claim the set around
      // it, so the next known place still starts its own run.
      place = shotPlace;
      locked = ownHour;
      runStarted = true;
    } else if (shotPlace) {
      if (shotPlace !== place || jumped) {
        place = shotPlace;
        locked = ownHour;
      } else if (!locked) {
        locked = ownHour;
      }
    } else if (jumped) {
      locked = ownHour;
    }
    if (placeChanged && !newRun) usedPositions.clear();
    previousSection = section;
    const camera = String(shot.camera || "").replace(/\s+/g, " ").trim();
    if (!camera) {
      // A shot that writes no camera has no framing to repeat.
      shot.camera_position = "";
      continue;
    }
    let [size, sizeMatch] = cameraSize(camera);
    let [angle, angleMatch] = cameraAngle(camera);
    if (usedAngles.has(angle)) {
      // The run has stood here already. A cut that only changes the size
      // still keeps the camera's position, so an unused angle moves the
      // shot even at a new distance. Only once every angle is used does a
      // free framing at a used position keep the writer's camera, and a
      // used framing step the distance.
      const order = [angle, ...(CAMERA_ANGLE_ALTERNATES[angle] || ["eye-level"])];
      const unused = order.filter((choice) => !usedAngles.has(choice));
      if (unused.length) {
        const best = unused[0];
        shot.camera = reframeCamera(
          camera, sizeMatch, angleMatch, null, best, CAMERA_SIZE_TEXT,
        );
        angle = cameraAngle(shot.camera)[0];
      } else if (usedAt.has(`${size}|${angle}`)) {
        let free = [];
        let stepped = cameraStep(size, direction)[0];
        let nextDirection = cameraStep(size, direction)[1];
        let best = angle;
        for (let step = 0; step < CAMERA_SIZES.length; step += 1) {
          free = order.filter((choice) => !usedAt.has(`${stepped}|${choice}`));
          if (free.length) {
            best = free[0];
            break;
          }
          [stepped, nextDirection] = cameraStep(stepped, nextDirection);
        }
        shot.camera = reframeCamera(
          camera, sizeMatch, angleMatch, stepped, best, CAMERA_SIZE_TEXT,
        );
        size = stepped;
        angle = best;
        direction = nextDirection;
      }
    }
    usedAngles.add(angle);
    usedAt.set(`${size}|${angle}`, position);
    settleShotCameraPosition(shot, usedPositions);
  }
  // A cut always changes the camera angle, even where one place run ends and
  // the next begins. A step in distance alone is not a new position, so this
  // check is on the angle rather than on the full (size, angle) framing.
  let previousAngle = null;
  for (const shot of shots) {
    if (!shot || typeof shot !== "object") {
      previousAngle = null;
      continue;
    }
    const camera = String(shot.camera || "").replace(/\s+/g, " ").trim();
    if (!camera) {
      previousAngle = null;
      continue;
    }
    let [angle, angleMatch] = cameraAngle(camera);
    if (previousAngle !== null && angle === previousAngle) {
      const order = [angle, ...(CAMERA_ANGLE_ALTERNATES[angle] || ["eye-level"])];
      const best = order.find((choice) => choice !== angle) || angle;
      shot.camera = reframeCameraAngle(camera, angleMatch, best);
      angle = cameraAngle(shot.camera)[0];
    }
    previousAngle = angle;
  }
  // The angle passes can leave the same explicit set position in place when
  // the writer named one and the next shot changed only its angle. Compare
  // the neighbouring camera phrases and move only the second position, so a
  // hard cut cannot read as a camera that stayed by the same door.
  let previousPosition = null;
  for (const shot of shots) {
    if (!shot || typeof shot !== "object") {
      previousPosition = null;
      continue;
    }
    const camera = String(shot.camera || "").replace(/\s+/g, " ").trim();
    if (!camera) {
      previousPosition = null;
      continue;
    }
    let position = cameraPosition(camera);
    if (previousPosition !== null && position && position.key === previousPosition) {
      const replacement = alternateCameraPosition(position);
      shot.camera = replaceCameraPosition(camera, position, replacement);
      position = cameraPosition(shot.camera);
    }
    previousPosition = position ? position.key : null;
  }
  // A reframe above may have changed a repeated position. Keep the separate
  // field describing exactly what the camera now says.
  for (const shot of shots) {
    if (!shot || typeof shot !== "object") continue;
    const camera = cleanCameraPosition(shot.camera);
    if (!camera) {
      shot.camera_position = "";
      continue;
    }
    const position = cameraPosition(camera);
    if (position) shot.camera_position = position.text;
  }
  return shots;
}

function shotOwnMarker(body, local) {
  const markers = [...body.matchAll(/\[\s*shot\s+(\d+)\s*\]/gi)];
  const match = markers.find((item) => Number(item[1]) === local);
  if (match) return match;
  // A section split out of a longer film keeps the film's numbering, so the
  // header number need not match the shot's place in the section.
  return local >= 1 && local <= markers.length ? markers[local - 1] : null;
}

function shotOwnText(shot, shots) {
  const body = shotDescriptionBody(shot.prompt);
  const match = shotOwnMarker(body, shotLocalNumber(shot, shots));
  if (!match) return body.trim();
  const after = body.slice(match.index + match[0].length).trim();
  const next = /\[\s*shot\s+\d+\s*\]/i.exec(after);
  return (next ? after.slice(0, next.index) : after).trim();
}

// A Shots row's description line opens with the shot type, so the user and the
// storyboard both read what kind of shot this is before anything happens in it:
// "Wide establishing shot of a suburban street at night", "Close-up on the face
// of <Subject 1> as he wrinkles his brow". A camera phrase that governs the
// action's own preposition reads as one phrase; anything else joins with "as",
// the wording the shot line itself uses.
const SHOT_TYPE_PREPOSITIONS = /^(?:of|on|onto|at|in|into|inside|outside|over|under|through|across|from|with|above|below|behind|beside|near|around|along|against|before|after|toward|towards|by|for|as)\b/i;
// Words that keep their lowercase when they open the clause after "as": a
// pronoun or an article reads on mid-sentence, while a name or a common noun
// ("bob drives", "rain hammers") takes back the capital H3's phrasing took off.
const SHOT_TYPE_CONTINUES = /^(?:a|an|the|he|she|it|they|we|i|you|who|which|that|this|these|those|his|her|its|their|our|my|your)\b/i;

function capitalizeSentence(text) {
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : "";
}

function shotTypeDescription(camera, action) {
  const type = String(camera || "").trim().replace(/[.]+$/, "");
  let body = String(action || "").trim();
  if (!type) return capitalizeSentence(body);
  const lead = type.charAt(0).toUpperCase() + type.slice(1);
  if (!body) return lead;
  if (SHOT_TYPE_PREPOSITIONS.test(body)) return `${lead} ${body}`;
  if (/^(?:the\s+camera|the\s+shot|camera)\b/i.test(type)) {
    return `${lead}. ${capitalizeSentence(body)}`;
  }
  if (!SHOT_TYPE_CONTINUES.test(body)) body = capitalizeSentence(body);
  return `${lead} as ${body}`;
}

function shotSetupAndDescription(shot, shots) {
  const plannedAction = typeof shot.action === "string" ? shot.action.trim() : "";
  const plannedCamera = typeof shot.camera === "string" ? shot.camera.trim() : "";
  // The planned text supplies the setup line; a rewritten description replaces
  // only the action line under it, exactly as the server reads it.
  const lines = (plannedAction || shotOwnText(shot, shots))
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  let setup = String(shot.heading || shot.setup || shot.scene_heading || "").trim();
  const body = [];
  for (const raw of lines) {
    let line = raw;
    // A planned action keeps its heading so the line can be re-planned from;
    // the row has already named it, so the description starts after it.
    if (setup && body.length === 0) {
      const own = findSceneHeading(line);
      if (own && own.index === 0) {
        line = line.slice(own.text.length).replace(/^[\s,;:.\-\u2013\u2014]+/, "").trim();
        if (!line) continue;
      }
    }
    if (!setup) {
      const match = findSceneHeading(line);
      if (match) {
        setup = match.text.toUpperCase().replace(/\s+/g, " ").trim();
        const before = line.slice(0, match.index).replace(/[\s,;:.\-\u2013\u2014]+$/, "");
        const after = line.slice(match.index + match.text.length)
          .replace(/^[\s,;:.\-\u2013\u2014]+/, "")
          .trim();
        // A camera clause left before the heading comes off in the split below.
        const rest = [before, after].filter(Boolean).join(" ").trim();
        if (rest) body.push(rest);
        continue;
      }
    }
    body.push(line);
  }
  const joined = body.join(" ").replace(/\s+/g, " ");
  // Whatever the row reads, it goes through the shot line's own split: a
  // rewritten description can carry its own shot type, and then the planned one
  // is not named a second time.
  const text = String(shot.description || "").trim() || joined;
  const split = splitShotCamera(text);
  const camera = split.camera || plannedCamera;
  const action = split.camera ? split.action : text;
  return {
    setup: setup.replace(/\s+/g, " ").trim(),
    description: shotTypeDescription(camera, action),
  };
}

function fxRow(label, key, value, min, max, step, format, onInput, onCommit) {
  const row = el("div", "h3t-fx-row");
  row.appendChild(el("label", "", label));
  const input = el("input", "");
  input.type = "range";
  input.min = String(min);
  input.max = String(max);
  input.step = String(step);
  input.value = String(value);
  input.title = label;
  const output = el("output", "", format(value));
  input.addEventListener("input", () => {
    const next = Number(input.value);
    output.textContent = format(next);
    onInput(next);
  });
  input.addEventListener("change", () => onCommit());
  input.addEventListener("pointerdown", (event) => event.stopPropagation());
  row.appendChild(input);
  row.appendChild(output);
  return row;
}

function spanRow(label, value, onCommit) {
  const row = el("div", "h3t-fx-row");
  row.appendChild(el("label", "", label));
  const input = el("input", "");
  input.type = "number";
  input.min = "0";
  input.step = "0.1";
  input.value = String(value);
  input.addEventListener("change", () => {
    onCommit(Number(input.value));
  });
  input.addEventListener("pointerdown", (event) => event.stopPropagation());
  row.appendChild(input);
  return row;
}

const FX_ROWS = [
  ["Exposure", "exposure", -2, 2, 0.05, (value) => `${value >= 0 ? "+" : ""}${value.toFixed(2)}`],
  ["Contrast", "contrast", -1, 1, 0.01, (value) => `${Math.round(value * 100)}`],
  ["Saturation", "saturation", -1, 1, 0.01, (value) => `${Math.round((1 + value) * 100)}%`],
  ["Temperature", "temperature", -1, 1, 0.01, (value) => `${Math.round(value * 100)}`],
  ["Tint", "tint", -1, 1, 0.01, (value) => `${Math.round(value * 100)}`],
];

// Leave Color sits directly above Saturation: the checkbox turns it on and the
// native colour swatch opens the browser's colour picker.
function leaveColorRow(values, onField, onCommit) {
  const row = el("div", "h3t-fx-row h3t-leave-color-row");
  row.appendChild(el("label", "", "Leave Color"));
  const controls = el("div", "h3t-leave-color-controls");
  const toggle = el("input", "h3t-leave-color-toggle");
  toggle.type = "checkbox";
  toggle.checked = Boolean(values.leave_color);
  toggle.title = "Leave Color: lower Saturation to remove colour except this swatch";
  toggle.addEventListener("change", () => {
    onField("leave_color", toggle.checked);
    onCommit();
  });
  toggle.addEventListener("pointerdown", (event) => event.stopPropagation());
  const swatch = el("input", "h3t-leave-color-swatch");
  swatch.type = "color";
  swatch.value = leaveColorHex(values.leave_color_hex);
  swatch.title = "Choose the colour Leave Color keeps";
  swatch.addEventListener("input", () => {
    onField("leave_color_hex", leaveColorHex(swatch.value));
  });
  swatch.addEventListener("change", () => {
    onField("leave_color_hex", leaveColorHex(swatch.value));
    onCommit();
  });
  swatch.addEventListener("pointerdown", (event) => event.stopPropagation());
  controls.appendChild(toggle);
  controls.appendChild(swatch);
  row.appendChild(controls);
  return row;
}

// The optical effects, kept in their own section below the grade. Film
// Scratches is a count of lines; Scan Lines and the rest are amounts out of 100.
const EFFECT_ROWS = [
  ["Film Grain", "grain", 0, 1, 0.01, (value) => `${Math.round(value * 100)}`],
  ["Film Scratches", "scan_lines", 0, 24, 1, (value) => `${Math.round(value)}`],
  ["Scan Lines", "crt_scan_lines", 0, 1, 0.01, (value) => `${Math.round(value * 100)}`],
  ["Gate Weave", "gate_weave", 0, 1, 0.01, (value) => `${Math.round(value * 100)}`],
  ["Aberration", "aberration", 0, 1, 0.01, (value) => `${Math.round(value * 100)}`],
  ["Edge Blur", "edge_blur", 0, 1, 0.01, (value) => `${Math.round(value * 100)}`],
  ["Vignette", "vignette", 0, 1, 0.01, (value) => `${Math.round(value * 100)}`],
];

function appendFxControls(section, values, onField, onCommit) {
  for (const [label, key, min, max, step, format] of FX_ROWS) {
    if (key === "saturation") {
      section.appendChild(leaveColorRow(values, onField, onCommit));
    }
    section.appendChild(fxRow(
      label, key, Number(values[key]) || 0, min, max, step, format,
      (value) => onField(key, value), onCommit,
    ));
  }
}

// The panel beside the monitor: a video clip's opacity and Color FX, its audio
// volume, or the adjustment layer that grades every track below it. It closes
// when nothing on the timeline is selected.
const FINISH_APPLIED = "applied";
const FINISH_PENDING = "pending";
const FINISH_UNKNOWN = "unknown";

// The renderer records each finishing pass as a boolean on the shot. A clip
// from before that bookkeeping has neither flag: that is unknown history, not
// proof the pass never ran, so the inspector must not call it unfinished.
function shotFinishPassState(shot) {
  const state = (value) => {
    if (value === true) return FINISH_APPLIED;
    if (value === false) return FINISH_PENDING;
    return FINISH_UNKNOWN;
  };
  return {
    upscale: state(shot?.upscaled),
    dlss: state(shot?.dlss5),
    face: state(shot?.face_detailed),
  };
}

function renderInspector(node) {
  const state = node._h3t;
  const host = state?.inspector;
  if (!host) return;
  host.textContent = "";
  const project = state.project;
  const shot = project
    ? (project.shots || []).find((entry) => entry.id === state.selected)
    : null;
  const adjustment = !shot && project
    ? editableAdjustment(project, state.selected)
    : null;
  if (!shot && !adjustment) {
    host.dataset.open = "0";
    return;
  }
  host.dataset.open = "1";
  const head = el("div", "h3t-inspector-head");
  if (shot) {
    const audioSide = !shotAudioLinked(shot) && state.selectedKind === "audio";
    const duration = audioSide ? shotAudioSpan(shot).duration : Number(shot.duration || 0);
    head.appendChild(el("b", "", `${shot.label || shot.id} · ${Number(duration).toFixed(2)}s`));
    head.appendChild(el("span", "", audioSide ? "audio clip" : (shotAudioLinked(shot) ? "clip" : "video clip")));
  } else {
    head.appendChild(el("b", "", "Adjustment layer"));
    head.appendChild(el("span", "", "all tracks below"));
  }
  host.appendChild(head);
  const commit = () => {
    writeProject(node);
    scheduleDraw(node);
  };

  if (shot) {
    // The clip panel owns the shot's seed, its full regenerate, its edge
    // extension and a fresh seed. Regenerate rebuilds the whole clip from
    // that seed; Extend generates just the seconds the edge gained, continuing
    // the clip's own last visible frame.
    const clip = el("div", "h3t-inspector-section");
    const seedRow = el("div", "h3t-inspector-seed");
    seedRow.appendChild(el("label", "", "Seed"));
    const seedInput = el("input", "h3t-shot-seed");
    seedInput.type = "number";
    seedInput.min = "0";
    seedInput.step = "1";
    seedInput.value = String(effectiveShotSeed(node, shot));
    seedInput.title = "Shot seed. Change it, then press Regenerate to rebuild the entire clip.";
    seedInput.addEventListener("pointerdown", (event) => event.stopPropagation());
    const applySeed = () => {
      const raw = seedInput.value.trim();
      if (raw === "") {
        delete shot.seed;
      } else {
        const value = Number(raw);
        if (Number.isFinite(value)) shot.seed = Math.max(0, Math.trunc(value));
        else seedInput.value = String(effectiveShotSeed(node, shot));
      }
      writeProject(node);
    };
    seedInput.addEventListener("change", applySeed);
    seedRow.appendChild(seedInput);
    clip.appendChild(seedRow);
    const clipActions = el("div", "h3t-inspector-actions");
    const retry = el("button", "h3t-shot-rerender", "↻");
    retry.type = "button";
    retry.title = `Regenerate ${shot.label} entirely from its current seed`;
    retry.setAttribute("aria-label", `Regenerate ${shot.label}`);
    retry.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      applySeed();
      void queueNodeAction(node, "regenerate", shot.id);
    });
    const reseed = el("button", "h3t-shot-reseed", "New seed");
    reseed.type = "button";
    reseed.title = `Give ${shot.label} a new seed and regenerate the entire clip`;
    reseed.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      shot.seed = newShotSeed();
      seedInput.value = String(shot.seed);
      writeProject(node);
      void queueNodeAction(node, "regenerate", shot.id);
    });
    clipActions.appendChild(retry);
    clipActions.appendChild(reseed);
    const pending = shotPendingExtension(shot);
    // Only the seconds an edge gained: the clip's own material is never
    // rendered again, so the extension continues from its edge. The button
    // stays in place and greys out while there is nothing to add.
    const extend = el("button", "h3t-shot-apply", "Extend");
    extend.type = "button";
    extend.disabled = pending <= 0.0005;
    extend.title = pending > 0.0005
      ? `Generate just the ${pending.toFixed(2)}s this clip's edge gained, continuing its own material from that edge`
      : "Drag a clip's edge to change its length, then press Extend; only the new seconds are generated";
    extend.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      void queueNodeAction(node, "shot", shot.id);
    });
    clipActions.appendChild(extend);
    const removeClip = el("button", "h3t-shot-delete", "Delete");
    removeClip.type = "button";
    removeClip.title = shotAudioLinked(shot)
      ? `Remove ${shot.label} from the Timeline and Shot List`
      : `Remove the selected ${state.selectedKind === "audio" ? "audio" : "video"} clip of ${shot.label}`;
    removeClip.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      deleteSelectedClip(node, shot);
    });
    clipActions.appendChild(removeClip);
    clip.appendChild(clipActions);
    clip.appendChild(el(
      "div", "h3t-inspector-hint",
      pending > 0.0005
        ? `This clip is ${pending.toFixed(2)}s longer than its rendered material. Extend generates just those seconds as a continuation of the clip's material at that edge.`
        : "Regenerate rebuilds the entire clip. To change its length, drag a clip's edge, then press Extend.",
    ));
    host.appendChild(clip);

    // Only a finished clip can take these passes, and each button disappears
    // once its pass has been applied to this shot. A missing legacy flag is
    // shown as unknown: the pass may already have run, so it must not be
    // presented as definitely unfinished.
    const finishState = shotFinishPassState(shot);
    if (shot.segment && (finishState.upscale !== FINISH_APPLIED
        || finishState.dlss !== FINISH_APPLIED
        || finishState.face !== FINISH_APPLIED)) {
      const finish = el("div", "h3t-inspector-section");
      finish.appendChild(el("b", "", "Finishing"));
      const finishActions = el("div", "h3t-inspector-actions");
      // A trimmed clip keeps the full-source base latent: the Finishing pass
      // slices it to the clip's trim window, so only the frames on screen are
      // upscaled and the window is baked into the saved segment.
      const showsTrimmedWindow = shotShowsTrimmedWindow(shot);
      const latentSaved = Boolean(shot.latent_file);
      const latentReady = latentSaved
        && String(widget(node, "latent_upscale_model")?.value || "None") !== "None";
      if (finishState.upscale !== FINISH_APPLIED) {
        const unknown = finishState.upscale === FINISH_UNKNOWN;
        const upscale = el(
          "button", "h3t-shot-upscale", unknown ? "Upscale (unknown)" : "Upscale",
        );
        upscale.type = "button";
        upscale.dataset.finishState = finishState.upscale;
        upscale.dataset.latent = latentReady ? "1" : "0";
        upscale.title = unknown
          ? `This legacy clip predates finishing-pass tracking, so it is unknown whether ${shot.label} was already upscaled. Upscale reprocesses the saved clip with the Upscale tab's settings and marks the pass applied.`
          : latentReady
            ? showsTrimmedWindow
              ? `Upscale ${shot.label} with the Upscale tab's settings, using the window of its saved base latent: the model resizes only the frames the clip shows, and the trimmed window is baked into the saved clip`
              : `Upscale ${shot.label} with the Upscale tab's settings, using the base latent saved with it: the latent upscale model resizes the latent and one decode makes the picture. Its configured denoise samples H3 with the selected H3 CLIP model when it is above zero`
            : latentSaved
              ? `Upscale ${shot.label} with the Upscale tab's settings, from its saved base latent; choose a latent upscale model in Upscale first, otherwise its frames are reprocessed`
              : showsTrimmedWindow
                ? `Upscale ${shot.label} with the Upscale tab's settings from its finished clip: it shows a trimmed window of its rendered source, so it has no base latent and its frames are reprocessed instead of the whole source`
                : `Upscale ${shot.label} with the Upscale tab's settings from its finished clip without regenerating it (this legacy clip has no base latent, so its frames are reprocessed)`;
        upscale.addEventListener("click", (event) => {
          event.preventDefault();
          event.stopPropagation();
          void queueNodeAction(node, "upscale", shot.id);
        });
        finishActions.appendChild(upscale);
      }
      if (finishState.dlss !== FINISH_APPLIED) {
        const unknown = finishState.dlss === FINISH_UNKNOWN;
        const dlss = el(
          "button", "h3t-shot-dlss", unknown ? "DLSS5 (unknown)" : "DLSS5",
        );
        dlss.type = "button";
        dlss.dataset.finishState = finishState.dlss;
        dlss.title = unknown
          ? `This legacy clip predates finishing-pass tracking, so it is unknown whether ${shot.label} already had DLSS5. DLSS5 reprocesses the saved clip with the DLSS5 tab's settings and marks the pass applied.`
          : `Apply DLSS5 to ${shot.label} with the DLSS5 tab's settings, without regenerating it and even when Enable DLSS5 is off`;
        dlss.addEventListener("click", (event) => {
          event.preventDefault();
          event.stopPropagation();
          void queueNodeAction(node, "dlss", shot.id);
        });
        finishActions.appendChild(dlss);
      }
      if (finishState.face !== FINISH_APPLIED) {
        const unknown = finishState.face === FINISH_UNKNOWN;
        const face = el(
          "button", "h3t-shot-face",
          unknown ? "Face Detailer (unknown)" : "Face Detailer",
        );
        face.type = "button";
        face.dataset.finishState = finishState.face;
        face.title = unknown
          ? `This legacy clip predates finishing-pass tracking, so it is unknown whether ${shot.label} already had the face detailer. The pass reprocesses the saved clip with the Face Detailer tab's settings and marks the pass applied.`
          : `Apply the face detailer to ${shot.label} with the Face Detailer tab's settings, without resizing or regenerating it`;
        face.addEventListener("click", (event) => {
          event.preventDefault();
          event.stopPropagation();
          void queueNodeAction(node, "face", shot.id);
        });
        finishActions.appendChild(face);
      }
      finish.appendChild(finishActions);
      const unknownHistory = finishState.upscale === FINISH_UNKNOWN
        || finishState.dlss === FINISH_UNKNOWN;
      finish.appendChild(el(
        "div", "h3t-inspector-hint",
        "Face Detailer runs the Face Detailer tab's settings on the saved clip; it does not resize or regenerate it.",
      ));
      finish.appendChild(el(
        "div", "h3t-inspector-hint",
        unknownHistory
          ? "This clip predates finishing-pass tracking. A pass marked (unknown) may already have run; running it again reprocesses the saved clip, and its audio and timeline place stay the same."
          : latentReady
            ? "Upscale uses every setting configured on the Upscale tab and the base H3 latent saved with this clip: the latent upscale model resizes it, in overlapping windows when Latent Segment Upscale is on, with the selected H3 CLIP model when its denoise is above zero. The audio and timeline place stay the same."
            : latentSaved
              ? "This clip has a base latent saved, but Upscale's latent_upscale_model is None: choose a model there to resize the latent. With None the finished frames are reprocessed with the Upscale tab's pixel settings."
              : "This legacy clip has no base latent, so Upscale reprocesses the frames that are already rendered with the Upscale tab's settings; its audio and timeline place stay the same.",
      ));
      host.appendChild(finish);
    }
  }

  if (shot) {
    const video = el("div", "h3t-inspector-section");
    video.appendChild(el("b", "", "Video"));
    video.appendChild(fxRow(
      "Opacity", "opacity", shotOpacity(shot), 0, 1, 0.01,
      (value) => `${Math.round(value * 100)}%`,
      (value) => {
        shot.opacity = round3(value);
        applyMonitorFx(node, shot);
      },
      commit,
    ));
    appendFxControls(
      video, shotColorFx(shot.color_fx),
      (key, value) => {
        shot.color_fx = { ...shotColorFx(shot.color_fx), [key]: value };
        applyMonitorFx(node, shot);
      },
      commit,
    );
    const videoActions = el("div", "h3t-inspector-actions");
    const resetVideo = el("button", "", "Reset video");
    resetVideo.type = "button";
    resetVideo.title = "Clear this clip's opacity, Color FX and Effects";
    resetVideo.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      delete shot.opacity;
      delete shot.color_fx;
      delete shot.effects;
      applyMonitorFx(node, shot);
      writeProject(node);
      renderInspector(node);
      scheduleDraw(node);
    });
    videoActions.appendChild(resetVideo);
    video.appendChild(videoActions);
    host.appendChild(video);

    // The optical effects have their own section, separate from the grade.
    const effectValues = shotEffects(shot.effects);
    const effects = el("div", "h3t-inspector-section");
    effects.appendChild(el("b", "", "Effects"));
    for (const [label, key, min, max, step, format] of EFFECT_ROWS) {
      effects.appendChild(fxRow(
        label, key, Number(effectValues[key]) || 0, min, max, step, format,
        (value) => {
          shot.effects = { ...shotEffects(shot.effects), [key]: value };
          applyMonitorFx(node, shot);
        },
        commit,
      ));
    }
    effects.appendChild(el(
      "div", "h3t-inspector-hint",
      "Baked into this clip on export and previewed live: film grain, film scratches, scan lines, gate weave, colour fringing, a blurred border and a vignette.",
    ));
    host.appendChild(effects);

    const audio = el("div", "h3t-inspector-section");
    audio.appendChild(el("b", "", "Audio"));
    audio.appendChild(fxRow(
      "Volume", "volume", shotVolume(shot), 0, 2, 0.01,
      (value) => `${Math.round(value * 100)}%`,
      (value) => { shot.volume = round3(value); },
      commit,
    ));
    host.appendChild(audio);
    return;
  }

  // The panel edits the stored layer in place, so each control redraws the
  // monitor with the clip under the playhead still graded: passing no shot
  // would wipe that clip's own grade, effects and opacity while the layer is
  // edited.
  const preview = () => applyMonitorFx(
    node, shotAtTime(node, Number(state.project?.playhead) || 0),
  );
  const layer = el("div", "h3t-inspector-section");
  layer.appendChild(el("b", "", "Adjustment"));
  layer.appendChild(fxRow(
    "Strength", "strength", Number(adjustment.strength) || 0, 0, 1, 0.01,
    (value) => `${Math.round(value * 100)}%`,
    (value) => {
      adjustment.strength = round3(value);
      preview();
    },
    commit,
  ));
  appendFxControls(
    layer, shotColorFx(adjustment.color_fx),
    (key, value) => {
      adjustment.color_fx = { ...shotColorFx(adjustment.color_fx), [key]: value };
      preview();
    },
    commit,
  );

  const effectValues = shotEffects(adjustment.effects);
  const effects = el("div", "h3t-inspector-section");
  effects.appendChild(el("b", "", "Effects"));
  for (const [label, key, min, max, step, format] of EFFECT_ROWS) {
    effects.appendChild(fxRow(
      label, key, Number(effectValues[key]) || 0, min, max, step, format,
      (value) => {
        adjustment.effects = { ...shotEffects(adjustment.effects), [key]: value };
        preview();
      },
      commit,
    ));
  }
  effects.appendChild(el(
    "div", "h3t-inspector-hint",
    "Applied above every video layer below it, live and in the export: film grain, film scratches, scan lines, gate weave, colour fringing, a blurred border and a vignette.",
  ));
  layer.appendChild(effects);
  layer.appendChild(spanRow("Start (s)", adjustment.start, (value) => {
    const start = clamp(Number(value) || 0, 0, adjustment.end - 0.1);
    adjustment.start = round3(start);
    writeProject(node);
    updateMonitor(node);
    scheduleDraw(node);
    renderInspector(node);
  }));
  layer.appendChild(spanRow("End (s)", adjustment.end, (value) => {
    adjustment.end = round3(Math.max(adjustment.start + 0.1, Number(value) || 0));
    writeProject(node);
    updateMonitor(node);
    scheduleDraw(node);
    renderInspector(node);
  }));
  layer.appendChild(el(
    "div", "h3t-inspector-hint",
    `Applies its grade and effects to every video layer below it between ${timecode(adjustment.start)} and ${timecode(adjustment.end)}.`,
  ));
  const actions = el("div", "h3t-inspector-actions");
  const reset = el("button", "", "Reset layer");
  reset.type = "button";
  reset.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    adjustment.strength = 1;
    adjustment.color_fx = shotColorFx(null);
    adjustment.effects = shotEffects(null);
    preview();
    writeProject(node);
    renderInspector(node);
    scheduleDraw(node);
  });
  const remove = el("button", "", "Delete");
  remove.type = "button";
  remove.title = "Remove this adjustment layer";
  remove.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    removeAdjustmentLayer(node);
  });
  actions.appendChild(reset);
  actions.appendChild(remove);
  layer.appendChild(actions);
  host.appendChild(layer);
}

function addAdjustmentLayer(node) {
  const state = node._h3t;
  const project = state?.project;
  if (!project) return;
  const selected = (project.shots || []).find((shot) => shot.id === state.selected);
  const start = selected ? Number(selected.start) || 0 : 0;
  const end = selected
    ? Number(selected.end) || start + 1
    : Math.max(1, Number(project.duration) || 1);
  const entry = normalizeAdjustment({
    id: `adj_${Date.now().toString(36)}_${Math.floor(Math.random() * 10000)}`,
    start,
    end,
    strength: 1,
    color_fx: {},
  });
  project.adjustments = [...projectAdjustments(project), entry];
  state.selected = entry.id;
  project.selected = entry.id;
  writeProject(node);
  renderAll(node);
}

function removeAdjustmentLayer(node) {
  const state = node._h3t;
  const project = state?.project;
  if (!project) return;
  const entries = projectAdjustments(project);
  if (!entries.length) return;
  const target = entries.find((entry) => entry.id === state.selected)
    || entries[entries.length - 1];
  project.adjustments = entries.filter((entry) => entry.id !== target.id);
  if (state.selected === target.id) {
    state.selected = null;
    project.selected = null;
  }
  writeProject(node);
  renderAll(node);
}

function renderShotsPane(node) {
  const list = node._h3t.paneShots;
  if (!list) return;
  list.textContent = "";
  const project = node._h3t.project;
  const shots = project?.shots || [];
  const missing = node._h3t.missingSegments || [];
  if (!shots.length) {
    list.appendChild(el("div", "h3t-empty", "No shots yet. Press Re-plan to plan the film from the prompt."));
    return;
  }
  const fallbackHeading = soleScreenplayHeading(project);
  for (const shot of shots) {
    const row = el("div", "h3t-shot");
    row.dataset.id = shot.id;
    row.dataset.selected = shot.id === node._h3t.selected ? "1" : "0";
    // The row's select target is a div because the description holds the
    // More/Less button; a button may not contain another button.
    const select = el("div", "h3t-shot-select");
    select.setAttribute("role", "button");
    select.tabIndex = 0;
    select.title = "Select this shot";
    select.addEventListener("keydown", (event) => {
      if (event.target !== select) return;
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      selectShot(node, shot.id, true);
    });
    select.appendChild(el("span", "h3t-shot-idx", String(shot.index).padStart(2, "0")));
    const main = el("div", "h3t-shot-main");
    const heading = shotListHeading(shot, fallbackHeading);
    main.appendChild(el("b", "", heading));
    main.appendChild(el("small", "", `${Number(shot.duration).toFixed(2)}s · ${shot.status || "placeholder"} · starts ${timecode(shot.start)}${shotEdgeNote(shot, shots, missing)}`));
    const display = shotSetupAndDescription(shot, shots);
    // The heading is already in the bold label when the shot has one; only a
    // setup line that adds something else is drawn again.
    const shownHeading = heading.toUpperCase().replace(/\s+/g, " ");
    const shownSetup = String(display.setup || "").toUpperCase().replace(/\s+/g, " ").trim();
    if (shownSetup && !shownHeading.includes(shownSetup)) {
      main.appendChild(el("span", "h3t-shot-setup", display.setup));
    }
    main.appendChild(shotDescriptionBlock(node, shot, shots, display));
    select.appendChild(main);
    select.addEventListener("click", () => selectShot(node, shot.id, true));
    const controls = el("div", "h3t-shot-controls");
    const videoCount = videoTrackCount(project);
    const audioCount = audioTrackCount(project);
    if (videoCount > 1 || audioCount > 1) {
      const tracks = el("div", "h3t-shot-tracks");
      for (const [key, count, label] of [["video_track", videoCount, "V"], ["audio_track", audioCount, "A"]]) {
        if (count <= 1) continue;
        const picker = el("select", "");
        picker.title = key === "video_track"
          ? "Video track this shot is composited on"
          : "Audio track this shot's sound is mixed on";
        for (let index = 0; index < count; index += 1) {
          const option = el("option", "", `${label}${index + 1}`);
          option.value = String(index);
          picker.appendChild(option);
        }
        picker.value = String(key === "video_track" ? shotVideoTrack(shot, project) : shotAudioTrack(shot, project));
        picker.addEventListener("pointerdown", (event) => event.stopPropagation());
        picker.addEventListener("change", () => {
          shot[key] = Number(picker.value) || 0;
          project.duration = layOutTracks(shots);
          writeProject(node);
          renderAll(node);
        });
        tracks.appendChild(picker);
      }
      controls.appendChild(tracks);
    }
    if (String(shot.description || "").trim()) {
      main.appendChild(el("span", "h3t-shot-edited", "edited"));
    }
    // The clip panel on the Timeline owns the seed, Regenerate, New seed and
    // Extend; this list keeps the description editor and its row.
    const buttons = el("div", "h3t-shot-buttons");
    const edit = el("button", "h3t-shot-rerender", "✎");
    edit.type = "button";
    edit.title = "Edit this shot's description and where everything stands at each end";
    edit.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      node._h3t.shotEditor = node._h3t.shotEditor === shot.id ? null : shot.id;
      renderShotsPane(node);
    });
    buttons.appendChild(edit);
    const remove = el("button", "h3t-shot-rerender h3t-shot-delete", "✕");
    remove.type = "button";
    remove.title = `Remove ${shot.label} from the Shot List and Timeline`;
    remove.setAttribute("aria-label", `Delete ${shot.label}`);
    remove.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      deleteShot(node, shot.id);
    });
    buttons.appendChild(remove);
    controls.appendChild(buttons);
    row.appendChild(select);
    row.appendChild(controls);
    list.appendChild(row);
    list.appendChild(shotEditorRow(node, shot));
  }
}

// The row's description with its More/Less toggle in the lower-right corner.
// More swaps the filtered one-line description for the exact prompt H3 is fed
// through conditioning, the shot's full text and its story beats, each under
// its own heading.
function shotDescriptionBlock(node, shot, shots, display = null) {
  const state = node._h3t;
  const shown = display || shotSetupAndDescription(shot, shots);
  const open = Boolean(state?.shotExpanded?.[shot.id]);
  const host = el("div", "h3t-shot-desc");
  host.dataset.open = open ? "1" : "0";
  if (open) {
    const renderedPrompt = String(shot.conditioning_prompt || "").trim();
    const plannedPrompt = String(shot.preview_prompt || "").trim();
    host.appendChild(el(
      "div", "h3t-shot-desc-head",
      renderedPrompt ? "H3 conditioning prompt (last render)" : "H3 conditioning prompt (planned)",
    ));
    host.appendChild(el(
      "p", "h3t-shot-desc-text h3t-shot-conditioning",
      renderedPrompt || plannedPrompt
        || "H3's exact conditioning prompt is recorded here after this shot renders.",
    ));
    if (!renderedPrompt && plannedPrompt) {
      host.appendChild(el(
        "div", "h3t-shot-desc-note",
        "This shot has not rendered yet: this is the prompt its next render will feed H3.",
      ));
    }
    if (shotPendingExtension(shot) > 0.0005) {
      host.appendChild(el(
        "div", "h3t-shot-desc-note",
        "Extend keeps this prompt's identity and style guidance but drops its action line, telling H3 only to carry the clip's edge forward. The new seconds are color-matched to that edge and blended at the join.",
      ));
    }
    host.appendChild(el("div", "h3t-shot-desc-head", "Full description"));
    host.appendChild(el(
      "p", "h3t-shot-desc-text",
      shotFullDescription(shot, shots) || "Nothing is written for this shot yet.",
    ));
    // A scene row carries the writer's combined block instead of a per-shot
    // block; read that first so the scene shows every beat inside it.
    const beats = String(shot.scene_beats || "").trim()
      || shotBeatsText(storyBeatSource(node), shot.index);
    host.appendChild(el("div", "h3t-shot-desc-head", "Story beats"));
    host.appendChild(el(
      "p", "h3t-shot-desc-text h3t-shot-beats",
      beats || "No story beats are written for this shot yet.",
    ));
  } else if (shown.description) {
    host.appendChild(el("em", "", shown.description));
  }
  const toggle = el("button", "h3t-shot-more", open ? "Less" : "More");
  toggle.type = "button";
  toggle.title = open
    ? "Show the one-line description again"
    : "Show the exact H3 conditioning prompt, the full description and this shot's story beats";
  toggle.setAttribute("aria-expanded", open ? "true" : "false");
  toggle.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    state.shotExpanded = state.shotExpanded || {};
    if (open) delete state.shotExpanded[shot.id];
    else state.shotExpanded[shot.id] = true;
    renderShotsPane(node);
  });
  host.appendChild(toggle);
  return host;
}

// The edit for one shot: its description (which the storyboard and the shot
// render both follow), the story beats it is rendered from, and the arrangement
// of everyone and everything at the first and last frame, which is what keeps
// consecutive shots continuous.
function shotEditorRow(node, shot) {
  const host = el("div", "h3t-shot-editor");
  host.dataset.open = node._h3t.shotEditor === shot.id ? "1" : "0";
  if (host.dataset.open !== "1") return host;
  const make = (label, value, placeholder) => {
    host.appendChild(el("label", "", label));
    const area = el("textarea", "");
    area.value = value;
    area.placeholder = placeholder || "";
    area.addEventListener("pointerdown", (event) => event.stopPropagation());
    host.appendChild(area);
    return area;
  };
  // The field opens on the line the row shows, shot type included, so the edit
  // starts from what the user reads and what the AI is given; saving it
  // unchanged leaves the planned action in charge.
  const current = shotSetupAndDescription(
    shot, node._h3t.project?.shots || [shot],
  ).description;
  const description = make(
    `Description — drives ${shot.label || shot.id}'s storyboard and clip`,
    current,
    shotDescription(shot) || "What happens in this shot",
  );
  // The film's beat sheet, as it applies to this shot. Saving rewrites only this
  // shot's block, so two shots can never share or shift each other's beats.
  const beatSource = storyBeatSource(node);
  const beats = make(
    `Story beats — the timed beats ${shot.label || shot.id} renders from`,
    shotBeatsText(beatSource, shot.index),
    "[00:00.000] What happens in this beat; add a timed line for each further beat",
  );
  const start = make(
    "Where everyone and everything is at the first frame",
    String(shot.start_state || ""),
    "e.g. MARA stands at the hearth, frame-left, horn lowered; the lantern on the table",
  );
  const end = make(
    "Where everyone and everything is by the last frame — the clip ends here and the next shot starts here",
    String(shot.end_state || ""),
    "e.g. MARA has crossed to the window, frame-right; the lantern still on the table",
  );
  const actions = el("div", "h3t-shot-editor-actions");
  const save = el("button", "", "Save");
  save.type = "button";
  save.title = "Save the edit; this shot's storyboard and clip re-render on the next run";
  save.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    const text = description.value.trim();
    if (text && text !== current) shot.description = text;
    else delete shot.description;
    // The edit changes the prompt this shot would be fed; drop the planned
    // text so Build prompts (or Re-plan) rebuilds it instead of the Shot List
    // showing the old one.
    delete shot.preview_prompt;
    const beatText = beats.value.trim();
    if (beatText !== shotBeatsText(beatSource, shot.index)) {
      const nextBeats = withShotBeats(beatSource, shot.index, beatText);
      const project = node._h3t.project;
      if (project) {
        project.story_beats = nextBeats;
        if (project.write && typeof project.write === "object") {
          project.write.story_beats = nextBeats;
        }
      }
      // The next run reads the Script tab's field before the project record, so
      // it is kept in step with the edit.
      const beatsWidget = widget(node, "story_beats_text");
      if (beatsWidget) beatsWidget.value = nextBeats;
      syncControls(node);
    }
    for (const [field, area] of [["start_state", start], ["end_state", end]]) {
      const value = area.value.trim();
      if (value) shot[field] = value;
      else delete shot[field];
    }
    node._h3t.shotEditor = null;
    writeProject(node);
    renderAll(node);
  });
  const cancel = el("button", "", "Cancel");
  cancel.type = "button";
  cancel.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    node._h3t.shotEditor = null;
    renderShotsPane(node);
  });
  actions.appendChild(save);
  actions.appendChild(cancel);
  actions.appendChild(el("span", "", "Saved into the project"));
  host.appendChild(actions);
  return host;
}

function syncControls(node) {
  for (const control of node._h3t.controls || []) {
    try {
      control.sync();
    } catch {
      // A widget removed by a later schema change is not worth breaking the UI over.
    }
  }
  syncSystemMonitors(node);
}

// ---------------------------------------------------------------------------
// Timeline drawing.

function laneMetrics(node) {
  const state = node._h3t;
  const viewport = state?.scroller;
  const width = Math.max(320, viewport?.clientWidth || state?.canvas?.clientWidth || 640);
  return { width, left: PAD, right: width - PAD, usable: Math.max(40, width - PAD * 2) };
}

function canvasPointer(canvas, event) {
  const rect = canvas.getBoundingClientRect();
  // The graph canvas scales its DOM widgets with a CSS transform. Convert
  // visual client coordinates back to the canvas's layout coordinates so
  // scrubbing and hit-testing stay under the pointer at every graph zoom.
  const scaleX = canvas.clientWidth && rect.width ? canvas.clientWidth / rect.width : 1;
  const scaleY = canvas.clientHeight && rect.height ? canvas.clientHeight / rect.height : 1;
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
  };
}

function xForTime(node, seconds) {
  return PAD + Number(seconds) * node._h3t.zoom;
}

function timeForX(node, x) {
  return Math.max(0, (x - PAD) / node._h3t.zoom);
}

function roundRect(ctx, x, y, width, height, radius) {
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") ctx.roundRect(x, y, width, height, radius);
  else ctx.rect(x, y, width, height);
}

function videoLaneAtY(project, y) {
  for (let index = 0; index < videoTrackCount(project); index += 1) {
    const top = videoLaneTop(project, index);
    if (y >= top && y <= top + LANE_H) return index;
  }
  return -1;
}

function audioLaneAtY(project, y) {
  for (let index = 0; index < audioTrackCount(project); index += 1) {
    const top = audioLaneTop(project, index);
    if (y >= top && y <= top + AUDIO_LANE_H) return index;
  }
  return -1;
}

function projectShotById(project, id) {
  return (project?.shots || []).find((shot) => shot?.id === id) || null;
}

// The selection is a list of clip sides: a linked shot is one item, and an
// unlinked shot has separate video and audio items. state.selected stays the
// last picked id so the inspector and older callers keep working.
function selectionEntries(state) {
  const project = state?.project;
  const source = Array.isArray(state?.selection)
    ? state.selection
    : state?.selected
      ? [{
        id: state.selected,
        kind: projectShotById(project, state.selected)
          ? (shotAudioLinked(projectShotById(project, state.selected))
            ? "linked" : (state.selectedKind === "audio" ? "audio" : "video"))
          : "adjustment",
      }]
      : [];
  const groups = new Map();
  for (const item of source) {
    const id = String(item?.id || "").trim();
    if (!id) continue;
    const shot = projectShotById(project, id);
    if (shot) {
      if (!groups.has(id)) groups.set(id, { shot, kinds: new Set() });
      const group = groups.get(id);
      const linked = shotAudioLinked(shot);
      if (linked) group.kinds.add("linked");
      else if (item.kind === "audio" && !shotAudioDeleted(shot)) group.kinds.add("audio");
      else if (item.kind !== "audio" && item.kind !== "adjustment" && !shotVideoDeleted(shot)) group.kinds.add("video");
      continue;
    }
    if (editableAdjustment(project, id)) {
      if (!groups.has(id)) groups.set(id, { adjustment: true, kinds: new Set(["adjustment"]) });
    }
  }
  const entries = [];
  for (const [id, group] of groups) {
    if (group.adjustment) {
      entries.push({ id, kind: "adjustment" });
      continue;
    }
    if (shotAudioLinked(group.shot)) {
      if (!group.kinds.size) group.kinds.add("linked");
      entries.push({ id, kind: "linked" });
      continue;
    }
    for (const kind of ["video", "audio"]) {
      if (group.kinds.has(kind)) entries.push({ id, kind });
    }
  }
  return entries;
}

function clipSelectionEntry(shot, kind = "video") {
  if (shotAudioLinked(shot)) return { id: shot.id, kind: "linked" };
  return { id: shot.id, kind: kind === "audio" ? "audio" : "video" };
}

function clipSelected(state, shot, kind) {
  if (!shot) return false;
  const entries = selectionEntries(state);
  if (shotAudioLinked(shot)) return entries.some((entry) => entry.id === shot.id);
  return entries.some((entry) => entry.id === shot.id && entry.kind === kind);
}

function reconcileSelectionState(state) {
  if (!state || !Array.isArray(state.selection)) return;
  state.selection = selectionEntries(state);
  if (!state.selection.length) {
    state.selected = null;
    state.selectedKind = null;
    if (state.project) state.project.selected = null;
    return;
  }
  if (!state.selection.some((entry) => entry.id === state.selected)) {
    const chosen = state.selection[state.selection.length - 1];
    state.selected = chosen.id;
    state.selectedKind = chosen.kind;
    if (state.project) state.project.selected = chosen.id;
  } else {
    const found = state.selection.find((entry) => entry.id === state.selected);
    state.selectedKind = found?.kind || state.selectedKind;
  }
}

function setTimelineSelection(node, entries, options = {}) {
  const state = node?._h3t;
  if (!state?.project) return;
  state.selection = Array.isArray(entries) ? entries : [];
  reconcileSelectionState(state);
  state.project.selected = state.selected || null;
  if (options.seek && state.selected) {
    const shot = projectShotById(state.project, state.selected);
    if (shot) state.project.playhead = round3(Number(shot.start) || 0);
  }
  if (options.write !== false) writeProject(node);
  if (options.render !== false) renderAll(node);
}

function clearTimelineSelection(node) {
  const state = node?._h3t;
  if (!state?.project) return;
  state.selection = [];
  state.selected = null;
  state.selectedKind = null;
  state.project.selected = null;
  renderInspector(node);
  scheduleDraw(node);
}

function toggleClipSelection(node, shot, kind) {
  const state = node?._h3t;
  if (!state?.project || !shot) return;
  const entry = clipSelectionEntry(shot, kind);
  const entries = selectionEntries(state);
  const index = shotAudioLinked(shot)
    ? entries.findIndex((item) => item.id === shot.id)
    : entries.findIndex((item) => item.id === shot.id && item.kind === entry.kind);
  if (index >= 0) entries.splice(index, 1);
  else entries.push(entry);
  // Penultimate bounds when the toggle removed the last item keep the last
  // remaining clip as the inspector's subject.
  const primary = entries[entries.length - 1] || null;
  state.selection = entries;
  state.selected = primary ? primary.id : null;
  state.selectedKind = primary ? primary.kind : null;
  state.project.selected = state.selected;
  writeProject(node);
  renderAll(node);
}

// The rail left of each lane is a full-height button as wide as the lane's
// left margin. The button starts at the canvas edge and ends at the lane's
// zero mark, so the clip time axis keeps its own origin.
const TRACK_RAIL_WIDTH = PAD;

function trackControlAt(node, x, y, limit = TRACK_RAIL_WIDTH) {
  const project = node?._h3t?.project;
  if (!project || x < 0 || x >= limit) return null;
  if (y >= ADJUST_LANE_TOP && y <= ADJUST_LANE_TOP + ADJUST_LANE_H) {
    return {
      kind: "adjustment", index: 0, hidden: adjustmentLayerHidden(project),
    };
  }
  for (let index = 0; index < videoTrackCount(project); index += 1) {
    const top = videoLaneTop(project, index);
    if (y >= top && y <= top + LANE_H) {
      return { kind: "video", index, hidden: videoTrackHidden(project, index) };
    }
  }
  for (let index = 0; index < audioTrackCount(project); index += 1) {
    const top = audioLaneTop(project, index);
    if (y >= top && y <= top + AUDIO_LANE_H) {
      return { kind: "audio", index, muted: audioTrackMuted(project, index) };
    }
  }
  return null;
}

function toggleTrackFlag(node, kind, index) {
  const state = node?._h3t;
  const project = state?.project;
  if (!project) return false;
  if (kind === "adjustment") {
    if (project.adjustment_layer_hidden) delete project.adjustment_layer_hidden;
    else project.adjustment_layer_hidden = true;
  } else {
    const track = Math.trunc(Number(index));
    if (!Number.isInteger(track) || track < 0 || track >= MAX_TRACKS) return false;
    const key = kind === "video" ? "hidden_video_tracks" : "muted_audio_tracks";
    const limit = kind === "video" ? videoTrackCount(project) : audioTrackCount(project);
    if (track >= limit) return false;
    const list = trackIndexList(project[key]);
    const at = list.indexOf(track);
    if (at >= 0) list.splice(at, 1);
    else list.push(track);
    const normalized = trackIndexList(list);
    if (normalized.length) project[key] = normalized;
    else delete project[key];
  }
  writeProject(node);
  updateHeader(node);
  updateMonitor(node);
  scheduleDraw(node);
  return true;
}

function drawTrackToggleIcon(ctx, kind, top, height, off) {
  const cx = TRACK_RAIL_WIDTH / 2;
  const cy = top + height / 2;
  ctx.save();
  ctx.strokeStyle = off ? "#5c6676" : "#aab8cc";
  ctx.lineWidth = 1.4;
  if (kind === "video") {
    ctx.beginPath();
    if (off) {
      ctx.moveTo(cx - 5, cy - 5);
      ctx.lineTo(cx + 5, cy + 5);
      ctx.moveTo(cx + 5, cy - 5);
      ctx.lineTo(cx - 5, cy + 5);
      ctx.stroke();
    } else {
      ctx.moveTo(cx - 6.4, cy);
      ctx.lineTo(cx - 3.6, cy - 3.6);
      ctx.lineTo(cx, cy - 4.8);
      ctx.lineTo(cx + 3.6, cy - 3.6);
      ctx.lineTo(cx + 6.4, cy);
      ctx.lineTo(cx + 3.6, cy + 3.6);
      ctx.lineTo(cx, cy + 4.8);
      ctx.lineTo(cx - 3.6, cy + 3.6);
      ctx.closePath();
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(cx, cy - 2);
      ctx.lineTo(cx + 2, cy);
      ctx.lineTo(cx, cy + 2);
      ctx.lineTo(cx - 2, cy);
      ctx.closePath();
      ctx.fillStyle = "#aab8cc";
      ctx.fill();
    }
  } else {
    ctx.beginPath();
    ctx.moveTo(cx - 6, cy - 2);
    ctx.lineTo(cx - 2.8, cy - 2);
    ctx.lineTo(cx, cy - 4.8);
    ctx.lineTo(cx, cy + 4.8);
    ctx.lineTo(cx - 2.8, cy + 2);
    ctx.lineTo(cx - 6, cy + 2);
    ctx.closePath();
    ctx.stroke();
    if (off) {
      ctx.beginPath();
      ctx.moveTo(cx + 2, cy - 3);
      ctx.lineTo(cx + 6, cy + 3);
      ctx.moveTo(cx + 6, cy - 3);
      ctx.lineTo(cx + 2, cy + 3);
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.moveTo(cx + 2, cy - 2);
      ctx.lineTo(cx + 4, cy);
      ctx.lineTo(cx + 2, cy + 2);
      ctx.stroke();
    }
  }
  ctx.restore();
}

function drawTrackToggleButton(ctx, kind, top, height, off) {
  roundRect(ctx, 0, top, TRACK_RAIL_WIDTH, height, 4);
  ctx.fillStyle = off ? "#141920" : "#1c2430";
  ctx.fill();
  ctx.strokeStyle = off ? "#2a323e" : "#36465c";
  ctx.lineWidth = 1;
  ctx.stroke();
  drawTrackToggleIcon(ctx, kind, top, height, off);
}

function shotAt(node, x, y) {
  const project = node._h3t.project;
  const lane = videoLaneAtY(project, y);
  if (lane < 0) return null;
  const layout = timelineLayout(project, node);
  const findShot = (candidates) => {
    const shots = shotsOnVideoTrack(candidates, lane);
    return shots.find((shot) => {
      const left = xForTime(node, shot.start);
      const right = xForTime(node, shot.end);
      return x >= left && x <= Math.max(left + 3, right);
    }) || null;
  };
  const shortened = findShot(layout.shots);
  if (shortened) return shortened;
  // A dissolve fills the shortened gap between the two bodies. The timeline
  // still shows that overlap on the outgoing clip, so picking there keeps
  // the same clip the preview selected before the export moved the cut.
  return findShot(project?.shots || []);
}

function shotAtTime(node, seconds, allowEndFallback = true) {
  const project = node._h3t?.project;
  const layout = timelineLayout(project, node);
  const shots = layout.shots;
  const holds = (shot) => {
    const start = Number(shot?.start) || 0;
    const end = Number(shot?.end) || start + (Number(shot?.duration) || 0);
    return seconds >= start && seconds < end;
  };
  // The highest visible video track wins where tracks overlap, matching the
  // export. A hidden track takes no part in the monitor.
  for (let index = videoTrackCount(project) - 1; index >= 0; index -= 1) {
    if (videoTrackHidden(project, index)) continue;
    const shot = shotsOnVideoTrack(shots, index).find(holds);
    if (shot) return shot;
  }
  const total = layout.duration;
  if (seconds < total) {
    // The export's dissolve occupies the shortened gap between the bodies.
    // The timeline previews and picks that overlap on the outgoing clip, so
    // the monitor keeps the same selection there while later cuts move.
    for (let index = videoTrackCount(project) - 1; index >= 0; index -= 1) {
      if (videoTrackHidden(project, index)) continue;
      const shot = shotsOnVideoTrack(project?.shots || [], index).find(holds);
      if (shot) return shot;
    }
  }
  if (!allowEndFallback || !shots.length) return null;
  const last = shots[shots.length - 1];
  const start = Number(last?.start) || 0;
  const end = Number(last?.end) || start + (Number(last?.duration) || 0);
  return seconds >= end ? last : null;
}

function shotAtPlayhead(node) {
  const project = node?._h3t?.project;
  const seconds = Number(project?.playhead) || 0;
  return shotAtTime(node, seconds, false);
}

function effectiveShotSeed(node, shot) {
  if (shot?.seed !== undefined && shot?.seed !== null && shot.seed !== "") {
    const custom = Number(shot.seed);
    if (Number.isFinite(custom)) return Math.max(0, Math.trunc(custom));
  }
  const base = Number(widget(node, "seed")?.value ?? 0) || 0;
  // One seed per scene: every shot in a scene samples with the scene's first
  // shot number, so a cut inside the scene does not restart its look.
  const shots = node?._h3t?.project?.shots || [];
  const group = planSceneGroups(shots).find((members) => members.includes(shot));
  const lead = group?.[0] || shot;
  return Math.max(0, Math.trunc(base) + (Number(lead?.index) || 1) - 1);
}

function newShotSeed() {
  return Math.floor(Math.random() * 0x7fffffff);
}

function edgeAt(node, x, y) {
  const project = node._h3t.project;
  const lane = videoLaneAtY(project, y);
  if (lane < 0) return null;
  const shots = shotsOnVideoTrack(project?.shots || [], lane)
    .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
  const candidates = [];
  for (let index = 0; index < shots.length; index += 1) {
    const shot = shots[index];
    const left = xForTime(node, shot.start);
    const right = xForTime(node, shot.end);
    const distanceLeft = Math.abs(x - left);
    const distanceRight = Math.abs(x - right);
    if (distanceLeft <= 7 && index > 0) {
      candidates.push({ shot, edge: "left", index, track: lane, distance: distanceLeft, kind: "video" });
    }
    if (distanceRight <= 7) {
      candidates.push({ shot, edge: "right", index, track: lane, distance: distanceRight, kind: "video" });
    }
  }
  if (!candidates.length) return null;
  const selected = node._h3t.selected;
  const preferred = candidates.find((item) => item.shot.id === selected);
  if (preferred) return preferred;
  candidates.sort((a, b) => a.distance - b.distance);
  return candidates[0];
}

// Only an unlinked audio clip offers its own stretch handles; a linked clip is
// still trimmed from its video edge.
function audioEdgeAt(node, x, y) {
  const project = node?._h3t?.project;
  const lane = audioLaneAtY(project, y);
  if (lane < 0) return null;
  const shots = (project?.shots || [])
    .filter((shot) => shot && !shot.covered_by && !shotAudioDeleted(shot))
    .filter((shot) => !shotAudioLinked(shot) && shotAudioTrack(shot, project) === lane)
    .sort((left, right) => shotAudioSpan(left).start - shotAudioSpan(right).start);
  const candidates = [];
  for (let index = 0; index < shots.length; index += 1) {
    const shot = shots[index];
    const span = shotAudioSpan(shot);
    const left = xForTime(node, span.start);
    const right = xForTime(node, span.end);
    const distanceLeft = Math.abs(x - left);
    const distanceRight = Math.abs(x - right);
    if (distanceLeft <= 7 && (index > 0 || span.start > 0.0005)) {
      candidates.push({ shot, edge: "left", index, track: lane, distance: distanceLeft, kind: "audio" });
    }
    if (distanceRight <= 7) {
      candidates.push({ shot, edge: "right", index, track: lane, distance: distanceRight, kind: "audio" });
    }
  }
  if (!candidates.length) return null;
  const entries = selectionEntries(node._h3t);
  const preferred = candidates.find((item) => entries.some((entry) => (
    entry.id === item.shot.id && entry.kind === "audio"
  )));
  if (preferred) return preferred;
  candidates.sort((a, b) => a.distance - b.distance);
  return candidates[0];
}

function beginEdgeDrag(node, shot, edge, x, kind = "video") {
  const state = node._h3t;
  const shots = state.project?.shots || [];
  if (!shots.some((item) => item?.id === shot?.id)) return false;
  const audioKind = kind === "audio";
  if (audioKind && (shotAudioLinked(shot) || shotAudioDeleted(shot))) return false;
  const track = audioKind ? shotAudioTrack(shot, state.project) : shotVideoTrack(shot, state.project);
  const laneShots = audioKind
    ? shots.filter((item) => item && !item.covered_by && !shotAudioDeleted(item)
      && shotAudioTrack(item, state.project) === track)
      .sort((left, right) => shotAudioSpan(left).start - shotAudioSpan(right).start)
    : shotsOnVideoTrack(shots, track)
      .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
  const index = laneShots.findIndex((item) => item.id === shot.id);
  if (index < 0) return false;
  if (audioKind) {
    const span = shotAudioSpan(shot);
    if (edge === "left" && span.start <= 0.0005) return false;
  } else if (edge === "left" && index === 0) {
    return false;
  }
  state.edgeDrag = {
    id: shot.id,
    edge,
    kind: audioKind ? "audio" : "video",
    track,
    startX: x,
    fps: Number(widget(node, "fps")?.value ?? 24) || 24,
    total: Number(state.project.duration) || 0,
    shots: laneShots.map((item) => {
      const audioSpan = shotAudioSpan(item);
      return {
        id: item.id,
        start: item.start,
        end: item.end,
        duration: item.duration,
        source_duration: item.source_duration,
        trim_in: item.trim_in,
        trim_out: item.trim_out,
        extend_head: item.extend_head,
        extend_tail: item.extend_tail,
        audio_start: shotAudioLinked(item) ? item.audio_start : audioSpan.start,
        audio_end: shotAudioLinked(item) ? item.audio_end : audioSpan.end,
        audio_duration: shotAudioLinked(item) ? item.audio_duration : audioSpan.duration,
        audio_trim_in: item.audio_trim_in,
        audio_trim_out: item.audio_trim_out,
        audio_extend_head: item.audio_extend_head,
        audio_extend_tail: item.audio_extend_tail,
      };
    }),
  };
  state.drag = null;
  return true;
}

function applyEdgeDrag(node, x) {
  const state = node._h3t;
  const drag = state.edgeDrag;
  if (!drag) return;
  const shots = state.project?.shots || [];
  const audioKind = drag.kind === "audio";
  const laneShots = audioKind
    ? shots.filter((item) => item && !item.covered_by && !shotAudioDeleted(item)
      && shotAudioTrack(item, state.project) === drag.track)
      .sort((left, right) => shotAudioSpan(left).start - shotAudioSpan(right).start)
    : shotsOnVideoTrack(shots, drag.track)
      .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
  const originals = new Map(drag.shots.map((item) => [item.id, item]));
  const restore = (shot, original) => {
    if (audioKind) {
      shot.audio_start = original.audio_start;
      shot.audio_end = original.audio_end;
      shot.audio_duration = original.audio_duration;
      for (const field of ["audio_trim_in", "audio_trim_out", "audio_extend_head", "audio_extend_tail"]) {
        if (original[field] == null) delete shot[field];
        else shot[field] = original[field];
      }
      return;
    }
    shot.start = original.start;
    shot.end = original.end;
    shot.duration = original.duration;
    for (const field of ["source_duration", "trim_in", "trim_out", "extend_head", "extend_tail"]) {
      if (original[field] == null) delete shot[field];
      else shot[field] = original[field];
    }
  };
  for (const shot of shots) {
    const original = originals.get(shot.id);
    if (original) restore(shot, original);
  }
  const index = laneShots.findIndex((item) => item.id === drag.id);
  if (index < 0) return;
  const shot = laneShots[index];
  const original = originals.get(drag.id);
  const frame = 1 / Math.max(1, drag.fps);
  const rawDelta = (x - drag.startX) / Math.max(1, state.zoom);
  const delta = Math.round(rawDelta / frame) * frame;
  if (audioKind) {
    const originalStart = Number(original.audio_start ?? shot.audio_start ?? shot.start) || 0;
    const originalDuration = Number(original.audio_duration ?? shot.audio_duration ?? shot.duration) || 0;
    const originalEnd = originalStart + originalDuration;
    let nextStart = originalStart;
    let nextDuration = originalDuration;
    if (drag.edge === "right") {
      nextDuration = round3(Math.max(MIN_SHOT_DURATION, originalDuration + delta));
    } else {
      nextStart = round3(clamp(originalStart + delta, 0, Math.max(0, originalEnd - MIN_SHOT_DURATION)));
      nextDuration = round3(Math.max(MIN_SHOT_DURATION, originalEnd - nextStart));
    }
    const applied = round3(nextDuration - originalDuration);
    if (Math.abs(applied) < 0.0001 && Math.abs(nextStart - originalStart) < 0.0001) return;
    shot.audio_start = nextStart;
    shot.audio_duration = nextDuration;
    shot.audio_end = round3(nextStart + nextDuration);
    adjustShotEdge(shot, original, drag.edge, applied, "audio_");
    // Only the audio clip changes: no video clip and no other audio clip moves.
    state.project.duration = timelineShotsDuration(shots);
    state.project.playhead = round3(clamp(Number(state.project.playhead) || 0, 0, state.project.duration));
    updateHeader(node);
    updateMonitor(node);
    drawTimeline(node);
    return;
  }
  const growth = drag.edge === "right" ? delta : -delta;
  const duration = round3(Math.max(MIN_SHOT_DURATION, original.duration + growth));
  const applied = round3(duration - original.duration);
  if (Math.abs(applied) < 0.0001) return;
  shot.duration = duration;
  adjustShotEdge(shot, original, drag.edge, applied);
  for (const later of laneShots.slice(index + 1)) {
    later.start = round3((Number(later.start) || 0) + applied);
  }
  state.project.duration = layOutTracks(shots);
  state.project.playhead = round3(clamp(Number(state.project.playhead) || 0, 0, state.project.duration));
  updateHeader(node);
  updateMonitor(node);
  drawTimeline(node);
}

function layOutShots(shots) {
  let cursor = 0;
  for (const shot of shots) {
    const start = Math.max(cursor, Number(shot.start) || 0);
    shot.start = round3(start);
    cursor = shot.start + (Number(shot.duration) || 0);
    shot.end = round3(cursor);
  }
  return round3(cursor);
}

// The empty stretches of the lane, each between two neighbouring clips.
function gapsForShots(shots) {
  const gaps = [];
  const list = Array.isArray(shots) ? shots : [];
  for (let index = 1; index < list.length; index += 1) {
    const start = round3(Number(list[index - 1].end) || 0);
    const end = round3(Number(list[index].start) || 0);
    if (end - start > 0.0005) gaps.push({ start, end, index });
  }
  return gaps;
}

// The empty stretch a click lands in. A clip under the pointer keeps its trim
// handles, but an empty stretch wins over the handles on either side of it:
// a gap narrower than two 7px handles would otherwise be impossible to click.
function laneGapClick(node, x, y) {
  if (shotAt(node, x, y)) return null;
  return gapAt(node, x, y);
}

function gapAt(node, x, y) {
  const project = node._h3t.project;
  const lane = videoLaneAtY(project, y);
  if (lane < 0) return null;
  const shots = shotsOnVideoTrack(project?.shots || [], lane)
    .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
  const gap = gapsForShots(shots).find((item) => (
    x >= xForTime(node, item.start) && x <= xForTime(node, item.end)
  ));
  return gap ? { ...gap, track: lane } : null;
}

// The cut is the shared edge of two touching clips. The hit zone is a few
// pixels wide so a right-click works even when the clips meet exactly.
function timelineCutAt(node, x, y) {
  const project = node?._h3t?.project;
  const lane = videoLaneAtY(project, y);
  if (lane < 0) return null;
  const layout = timelineLayout(project, node);
  const shots = shotsOnVideoTrack(project?.shots || [], lane)
    .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
  for (const cut of touchingCuts(shots)) {
    const time = layout.cutTime(cut);
    const boundary = xForTime(node, time);
    if (Math.abs(x - boundary) <= 7) {
      return { ...cut, time, track: lane };
    }
  }
  return null;
}

function closeTransitionMenu(node) {
  const state = node?._h3t;
  if (state?.transitionMenu) state.transitionMenu.dataset.open = "0";
  if (state) state.contextCut = null;
}

function openTransitionMenu(node, cut, clientX, clientY) {
  const state = node?._h3t;
  const menu = state?.transitionMenu;
  if (!menu || !cut) return;
  const current = transitionForCut(state.project, cut.left.id, cut.right.id);
  const ready = Boolean(cut.left.segment && cut.right.segment);
  state.contextCut = cut;
  if (state.transitionTitle) {
    const from = cut.left.label || cut.left.id;
    const to = cut.right.label || cut.right.id;
    state.transitionTitle.textContent = !ready
      ? `Render both clips to transition ${from} → ${to}`
      : current
        ? `Change transition: ${from} → ${to}`
        : `Add transition: ${from} → ${to}`;
  }
  for (const button of menu.querySelectorAll?.("[data-transition]") || []) {
    const remove = button.dataset.transition === "remove";
    button.disabled = remove ? !current : !ready;
    if (remove) button.hidden = !current;
    button.dataset.active = current
      && button.dataset.transition === current.mode ? "1" : "0";
  }
  menu.dataset.open = "1";
  const width = Number(menu.offsetWidth) || 194;
  const height = Number(menu.offsetHeight) || 210;
  const viewWidth = Number(globalThis.window?.innerWidth) || 1024;
  const viewHeight = Number(globalThis.window?.innerHeight) || 768;
  menu.style.left = `${Math.max(6, Math.min(clientX + 6, viewWidth - width - 8))}px`;
  menu.style.top = `${Math.max(6, Math.min(clientY + 6, viewHeight - height - 8))}px`;
}

function transitionsAfterCut(project, cut, mode) {
  const removing = mode === "remove";
  if (!cut || !removing && !(cut.left.segment && cut.right.segment)) return null;
  const pair = (entry) => entry.from === cut.left.id && entry.to === cut.right.id;
  const transitions = projectTransitions(project).filter((entry) => !pair(entry));
  if (!removing) {
    const canonical = normalizeTransitionMode(mode);
    if (!canonical) return null;
    transitions.push({ from: cut.left.id, to: cut.right.id, mode: canonical });
  }
  return transitions;
}

function applyCutTransition(node, mode) {
  const state = node?._h3t;
  const cut = state?.contextCut;
  if (!state?.project || !cut) return;
  const transitions = transitionsAfterCut(state.project, cut, mode);
  if (!transitions) return;
  state.project.transitions = transitions;
  writeProject(node);
  renderAll(node);
  closeTransitionMenu(node);
}

function closeGapInShots(shots, gap) {
  const length = round3((Number(gap?.end) || 0) - (Number(gap?.start) || 0));
  if (!(length > 0.0005) || !Array.isArray(shots)) return 0;
  for (const shot of shots.slice(Number(gap.index) || 0)) {
    shot.start = round3(Math.max(0, (Number(shot.start) || 0) - length));
  }
  layOutShots(shots);
  return length;
}

// The project file and the server merge trust project.order. A plain drag across
// another clip moves its start past that clip without touching the saved list,
// so write the timeline's start order back whenever clips cross.
function orderShotsByTimeline(project) {
  if (!project || !Array.isArray(project.shots)) return;
  const shots = project.shots;
  const original = new Map(shots.map((shot, index) => [shot, index]));
  const ordered = shots.slice().sort((left, right) => {
    const delta = (Number(left?.start) || 0) - (Number(right?.start) || 0);
    if (Math.abs(delta) > 0.0005) return delta;
    return (original.get(left) ?? 0) - (original.get(right) ?? 0);
  });
  const changed = ordered.some((shot, index) => shot !== shots[index]);
  if (changed) {
    shots.length = 0;
    shots.push(...ordered);
  }
  if (!changed && !Array.isArray(project.order)) return;
  const ids = ordered.map((shot) => shot.id).filter(Boolean);
  const current = Array.isArray(project.order) ? project.order : null;
  if (!current || current.length !== ids.length
      || current.some((id, index) => id !== ids[index])) {
    project.order = ids;
  }
}

function reorderShots(shots, id, insertionIndex) {
  const from = (Array.isArray(shots) ? shots : []).findIndex((shot) => shot.id === id);
  if (from < 0) return false;
  let to = Math.max(0, Math.min(shots.length, Number(insertionIndex) || 0));
  if (from < to) to -= 1;
  if (to === from) return false;
  const slots = shots.map((shot) => Number(shot.start) || 0);
  const next = shots.slice();
  const [moved] = next.splice(from, 1);
  next.splice(to, 0, moved);
  next.forEach((shot, index) => {
    shot.start = round3(slots[index]);
  });
  shots.length = 0;
  shots.push(...next);
  layOutTracks(shots);
  return true;
}

function insertionIndexForX(node, x, track = 0) {
  const shots = shotsOnVideoTrack(node._h3t.project?.shots || [], track)
    .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
  let index = 0;
  for (const shot of shots) {
    const middle = (xForTime(node, shot.start) + xForTime(node, shot.end)) / 2;
    if (x > middle) index += 1;
  }
  return index;
}

function reorderTrackShots(shots, id, insertionIndex, track) {
  const lane = shotsOnVideoTrack(shots, track)
    .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
  const from = lane.findIndex((shot) => shot.id === id);
  if (from < 0) return false;
  let to = Math.max(0, Math.min(lane.length, Number(insertionIndex) || 0));
  if (from < to) to -= 1;
  if (to === from) return false;
  const slots = lane.map((shot) => Number(shot.start) || 0);
  const next = lane.slice();
  const [moved] = next.splice(from, 1);
  next.splice(to, 0, moved);
  next.forEach((shot, index) => {
    shot.start = round3(slots[index]);
  });
  layOutTracks(shots);
  return true;
}

function reorderShot(node, id, insertionIndex) {
  const state = node._h3t;
  const shots = state?.project?.shots || [];
  if (!state?.project) return;
  const shot = shots.find((item) => item.id === id);
  const multiTrack = videoTrackCount(state.project) > 1
    || (shot && shotVideoTrack(shot, state.project) > 0);
  const reordered = multiTrack
    ? reorderTrackShots(shots, id, insertionIndex, shot ? shotVideoTrack(shot, state.project) : 0)
    : reorderShots(shots, id, insertionIndex);
  if (!reordered) return;
  orderShotsByTimeline(state.project);
  state.project.order = shots.map((shot) => shot.id);
  state.project.duration = layOutTracks(shots);
  const moved = shots.find((shot) => shot.id === id);
  state.project.playhead = round3(moved?.start || 0);
  state.project.selected = id;
  state.selected = id;
  writeProject(node);
  renderAll(node);
}

// A dragged clip is placed where the pointer puts it. The space it leaves
// behind stays empty; clips it would sit on slide along until they touch.
// Only clips on the same video track constrain it, so V2 can overlap V1.
function moveShotTo(shots, id, start, track = null, kind = "video") {
  const shot = (Array.isArray(shots) ? shots : []).find((item) => item.id === id);
  if (!shot) return 0;
  if (kind === "audio") {
    if (shotAudioLinked(shot)) return layOutTracks(shots);
    if (track !== null && track !== undefined) {
      shot.audio_track = clamp(Math.trunc(Number(track) || 0), 0, MAX_TRACKS - 1);
    }
    const span = shotAudioSpan(shot);
    const duration = Math.max(MIN_SHOT_DURATION, Number(span.duration) || 0);
    const nextStart = round3(Math.max(0, Number(start) || 0));
    shot.audio_start = nextStart;
    shot.audio_duration = round3(duration);
    shot.audio_end = round3(nextStart + duration);
    return timelineShotsDuration(shots);
  }
  if (track !== null && track !== undefined) {
    const nextTrack = clamp(Math.trunc(Number(track) || 0), 0, MAX_TRACKS - 1);
    const oldTrack = Math.max(0, Math.trunc(Number(shot.video_track) || 0));
    shot.video_track = nextTrack;
    if (shotAudioLinked(shot)
      && Math.trunc(Number(shot.audio_track) || 0) === oldTrack) {
      shot.audio_track = nextTrack;
    }
  }
  shot.start = round3(Math.max(0, Number(start) || 0));
  return layOutTracks(shots);
}

function closeGap(node, gap) {
  const state = node._h3t;
  const shots = state?.project?.shots || [];
  if (!state?.project || !gap) return;
  const laneShots = shotsOnVideoTrack(shots, gap.track ?? 0)
    .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
  const closed = closeGapInShots(laneShots, gap);
  if (!(closed > 0)) return;
  state.project.duration = layOutTracks(shots);
  orderShotsByTimeline(state.project);
  state.project.playhead = round3(
    clamp(Number(state.project.playhead) || 0, 0, state.project.duration),
  );
  state.hoverGap = null;
  updateHeader(node);
  updateMonitor(node);
  writeProject(node);
  renderAll(node);
}

function applyShotDrag(node, x, y = null) {
  const state = node._h3t;
  const drag = state?.drag;
  const shots = state?.project?.shots || [];
  if (!drag?.moved) return;
  const shot = shots.find((item) => item.id === drag.id);
  if (!shot) return;
  const audioKind = drag.kind === "audio";
  let track = audioKind ? shotAudioTrack(shot, state.project) : shotVideoTrack(shot, state.project);
  if (y !== null && y !== undefined) {
    const lane = audioKind ? audioLaneAtY(state.project, y) : videoLaneAtY(state.project, y);
    if (lane >= 0) track = lane;
  }
  drag.track = track;
  const fps = Number(widget(node, "fps")?.value ?? 24) || 24;
  const frame = 1 / Math.max(1, fps);
  const desired = Math.max(0, timeForX(node, x) - (Number(drag.grabbed) || 0));
  const snapped = Math.round(desired / frame) * frame;
  state.project.duration = moveShotTo(
    shots, drag.id, snapped, track, audioKind ? "audio" : "video",
  );
  state.project.playhead = round3(
    clamp(Number(state.project.playhead) || 0, 0, state.project.duration),
  );
  updateHeader(node);
  updateMonitor(node);
}

function canvasPointerDown(node, x, y, event) {
  const state = node._h3t;
  if (!state?.project || event?.button !== 0) return;
  const control = trackControlAt(node, x, y);
  if (control) {
    toggleTrackFlag(node, control.kind, control.index);
    event.preventDefault?.();
    return;
  }
  const edge = edgeAt(node, x, y) || audioEdgeAt(node, x, y);
  const shot = shotAt(node, x, y);
  const adjustment = adjustmentSpanAt(node, x, y);
  const audioShot = shot ? null : (audioLaneAtY(state.project, y) >= 0 ? audioClipAt(node, x, y) : null);
  const gap = laneGapClick(node, x, y);
  const playheadX = xForTime(node, state.project?.playhead || 0);
  const nearPlayhead = Math.abs(x - playheadX) <= 8;
  const onRuler = y <= RULER_H;
  if (event.shiftKey) {
    // Shift-click picks multiple clips. On a clip it toggles that side; on empty
    // space it starts a selection box instead of grabbing the playhead.
    stopPlayback(node, false);
    if (shot) {
      toggleClipSelection(node, shot, "video");
      event.preventDefault?.();
      return;
    }
    if (audioShot) {
      toggleClipSelection(node, audioShot, "audio");
      event.preventDefault?.();
      return;
    }
    if (adjustment) {
      selectAdjustment(node, adjustment.id);
      event.preventDefault?.();
      return;
    }
    state.marquee = {
      startX: x, startY: y, x, y,
      base: selectionEntries(state),
      pointerId: event.pointerId,
    };
    try {
      state.canvas.setPointerCapture?.(event.pointerId);
    } catch {
      // Pointer capture is best-effort.
    }
    event.preventDefault?.();
    return;
  }
  stopPlayback(node, false);
  if (onRuler || nearPlayhead) {
    state.scrub = { pointerId: event.pointerId };
    if (!nearPlayhead) {
      state.selection = [];
      state.selected = null;
      state.selectedKind = null;
      state.project.selected = null;
      renderInspector(node);
    }
    setPlayhead(node, timeForX(node, x), true);
    try {
      state.canvas.setPointerCapture?.(event.pointerId);
    } catch {
      // Pointer capture is best-effort.
    }
    event.preventDefault?.();
    return;
  }
  if (adjustment) {
    // The adjustment lane is above every video track: selecting its span opens
    // that layer's own controls, never a clip's.
    selectAdjustment(node, adjustment.id);
    event.preventDefault?.();
    return;
  }
  if (gap) {
    // Clicking an empty stretch closes it; the clips after it move back.
    closeGap(node, gap);
    event.preventDefault?.();
    return;
  }
  if (edge) {
    const kind = edge.kind || "video";
    selectShot(node, edge.shot.id, kind !== "audio", kind);
    if (beginEdgeDrag(node, edge.shot, edge.edge, x, kind)) {
      try {
        state.canvas.setPointerCapture?.(event.pointerId);
      } catch {
        // Pointer capture is best-effort.
      }
      event.preventDefault?.();
      return;
    }
  }
  if (shot) {
    selectShot(node, shot.id, true, "video");
    state.drag = {
      id: shot.id, kind: "video", startX: x, startY: y, x, moved: false,
      // Alt turns the drag into a reorder; a plain drag moves the clip in time.
      reorder: Boolean(event.altKey),
      // Where in the clip the pointer grabbed it, so it moves with the hand.
      grabbed: Math.max(0, timeForX(node, x) - (Number(shot.start) || 0)),
    };
    try {
      state.canvas.setPointerCapture?.(event.pointerId);
    } catch {
      // Pointer capture is best-effort; the document-level canvas listeners still work.
    }
    event.preventDefault?.();
    return;
  }
  if (audioShot) {
    selectShot(node, audioShot.id, false, "audio");
    if (!shotAudioLinked(audioShot)) {
      const span = shotAudioSpan(audioShot);
      state.drag = {
        id: audioShot.id, kind: "audio", startX: x, startY: y, x, moved: false,
        reorder: false,
        grabbed: Math.max(0, timeForX(node, x) - span.start),
      };
      try {
        state.canvas.setPointerCapture?.(event.pointerId);
      } catch {
        // Pointer capture is best-effort.
      }
    }
    event.preventDefault?.();
    return;
  }
  state.scrub = { pointerId: event.pointerId };
  state.selection = [];
  state.selected = null;
  state.selectedKind = null;
  state.project.selected = null;
  renderInspector(node);
  setPlayhead(node, timeForX(node, x), true);
  try {
    state.canvas.setPointerCapture?.(event.pointerId);
  } catch {
    // Pointer capture is best-effort.
  }
  event.preventDefault?.();
}

function canvasPointerMove(node, x, y) {
  const state = node._h3t;
  if (!state) return;
  if (state.marquee) {
    state.marquee.x = x;
    state.marquee.y = y;
    state.canvas.style.cursor = "crosshair";
    state.canvas.title = "Drag to select clips";
    scheduleDraw(node);
    return;
  }
  if (state.scrub) {
    state.canvas.style.cursor = "ew-resize";
    state.canvas.title = "Drag to scrub the timeline";
    setPlayhead(node, timeForX(node, x), true);
    return;
  }
  if (state.edgeDrag) {
    state.canvas.style.cursor = "ew-resize";
    state.canvas.title = `Stretch ${state.edgeDrag.edge} edge`;
    applyEdgeDrag(node, x);
    return;
  }
  if (state.drag) {
    state.drag.x = x;
    // Vertical travel counts too, so dragging a clip onto another video track
    // starts a move even when the pointer never travels sideways. An unlinked
    // audio clip can also move between audio tracks.
    if (!state.drag.moved
      && (Math.abs(x - state.drag.startX) > 4
        || Math.abs(y - (state.drag.startY ?? y)) > 4)) {
      state.drag.moved = true;
    }
    state.canvas.style.cursor = state.drag.moved ? "grabbing" : "pointer";
    if (state.drag.moved) {
      // A plain drag moves the clip in time; alt-drag only picks the place it
      // will fill, so the clips themselves stay where they are until the drop.
      if (!state.drag.reorder) applyShotDrag(node, x, y);
      scheduleDraw(node);
    }
  }
  const control = trackControlAt(node, x, y);
  if (control && !state.drag?.moved && !state.edgeDrag) {
    state.canvas.style.cursor = "pointer";
    if (control.kind === "video") {
      state.canvas.title = control.hidden
        ? `Show V${control.index + 1} video` : `Hide V${control.index + 1} video`;
    } else if (control.kind === "adjustment") {
      state.canvas.title = control.hidden
        ? "Show adjustment layer" : "Hide adjustment layer";
    } else {
      state.canvas.title = control.muted
        ? `Unmute A${control.index + 1} audio` : `Mute A${control.index + 1} audio`;
    }
    state.hoverGap = null;
    return;
  }
  const edge = edgeAt(node, x, y) || audioEdgeAt(node, x, y);
  const shot = shotAt(node, x, y);
  const audioShot = shot ? null : audioClipAt(node, x, y);
  if (!state.drag || !state.drag.moved) {
    state.canvas.style.cursor = edge
      ? "ew-resize"
      : shot
        ? "grab"
        : audioShot
          ? (shotAudioLinked(audioShot) ? "pointer" : "grab")
          : "crosshair";
  }
  const hoverGap = !state.drag?.moved && !state.edgeDrag ? laneGapClick(node, x, y) : null;
  const gapChanged = (state.hoverGap?.start ?? null) !== (hoverGap?.start ?? null);
  state.hoverGap = hoverGap;
  if (gapChanged) scheduleDraw(node);
  if (hoverGap) {
    state.canvas.style.cursor = "pointer";
    state.canvas.title = "Click to close this empty space";
    return;
  }
  const hoverCut = !edge && !state.drag?.moved && !state.edgeDrag
    ? timelineCutAt(node, x, y) : null;
  if (hoverCut) {
    state.canvas.style.cursor = "context-menu";
    state.canvas.title = "Right-click for a transition at this cut";
    return;
  }
  state.canvas.title = edge
    ? `Drag ${edge.edge} edge to stretch`
    : shot
      ? `${shot.label} · ${Number(shot.duration).toFixed(2)}s · ${shot.status} · drag to move, alt-drag to reorder`
      : audioShot
        ? (shotAudioLinked(audioShot)
          ? `${audioShot.label} · audio · click to select`
          : `${audioShot.label} · audio · drag to move, drag an edge to stretch`)
        : "";
}

// Split a change at one edge into the media the clip already has (put trimmed
// material back) and material H3 still has to generate for that side.
function adjustShotEdge(shot, original, edge, growth, prefix = "") {
  const field = (name) => `${prefix}${name}`;
  const read = (name) => {
    const key = field(name);
    return key in original ? original[key] : (prefix ? 0 : original[name]);
  };
  const side = edge === "right" ? "tail" : "head";
  const trims = {
    head: Math.max(0, Number(read("trim_in")) || 0),
    tail: Math.max(0, Number(read("trim_out")) || 0),
  };
  const pending = {
    head: Math.max(0, Number(read("extend_head")) || 0),
    tail: Math.max(0, Number(read("extend_tail")) || 0),
  };
  let amount = Math.abs(round3(growth));
  if (growth > 0) {
    // Putting trimmed media back costs no generation; only the rest is new.
    const restore = Math.min(amount, trims[side]);
    trims[side] = round3(trims[side] - restore);
    amount = round3(amount - restore);
    pending[side] = round3(pending[side] + amount);
  } else {
    // Drop material that was never generated before cutting real media.
    const cancel = Math.min(amount, pending[side]);
    pending[side] = round3(pending[side] - cancel);
    amount = round3(amount - cancel);
    trims[side] = round3(trims[side] + amount);
  }
  const media = Number(original.source_duration) || 0;
  if (!(media > 0)) {
    // Nothing has been rendered, so there is no media to trim or continue.
    delete shot[field("trim_in")];
    delete shot[field("trim_out")];
    delete shot[field("extend_head")];
    delete shot[field("extend_tail")];
    return;
  }
  // A clip always keeps its half second, so the trims can never claim more of
  // the media than that leaves. The side that was not just dragged gives way
  // first, so the edge under the pointer keeps the edit it was given.
  const limit = Math.max(0, round3(media - MIN_SHOT_DURATION));
  const other = side === "head" ? "tail" : "head";
  let total = round3(trims.head + trims.tail);
  if (total > limit) {
    const give = Math.min(trims[other], round3(total - limit));
    trims[other] = round3(trims[other] - give);
    total = round3(trims.head + trims.tail);
  }
  if (total > limit) {
    trims[side] = round3(Math.max(0, trims[side] - round3(total - limit)));
  }
  const fields = [
    [field("trim_in"), trims.head], [field("trim_out"), trims.tail],
    [field("extend_head"), pending.head], [field("extend_tail"), pending.tail],
  ];
  for (const [key, value] of fields) {
    if (value > 0.0005) shot[key] = round3(value);
    else delete shot[key];
  }
}

// The waveform is drawn at its own length, in timeline pixels, so a shorter
// one ends where its audio ends instead of stretching under unrelated clips.
// It is never deleted: it is the only copy of the timeline's audio display, and
// a project that lost it would reload with an empty audio lane.
function audioLane(project) {
  const waveform = project?.assets?.audio_waveform;
  const peaks = Array.isArray(waveform?.peaks) ? waveform.peaks : [];
  return {
    peaks: peaks.length ? peaks : [],
    duration: Math.max(0, Number(waveform?.duration) || 0),
  };
}

// The mixed waveform is bucketed across the whole film, so a shot's own sound is
// the slice of those peaks its slot covers. Drawing that slice inside the shot's
// block keeps each shot's audio under that shot on the lane.
function shotAudioPeaks(lane, shot) {
  const peaks = lane.peaks;
  if (!peaks.length) return [];
  const duration = Math.max(0.001, Number(lane.duration) || 0);
  const span = shotAudioSpan(shot);
  const from = span.start;
  const to = Math.max(from, span.end);
  const values = [];
  for (let index = 0; index < peaks.length; index++) {
    const at = peaks.length === 1 ? 0 : index / (peaks.length - 1) * duration;
    if (at < from - 0.0005) continue;
    if (at > to + 0.0005) break;
    values.push(Math.max(0, Math.min(1, Number(peaks[index]) || 0)));
  }
  return values;
}

// Peaks are absolute linear levels. Drawn raw, anything below about -6 dBFS
// is a flat line in a 44 px lane, so a quiet but real take reads as no audio
// at all. The lane maps peaks onto a -60..0 dBFS scale instead: silence stays
// silent, and H3's native -32 dBFS take is still a readable shape.
const WAVEFORM_FLOOR_DB = -60;

function waveformHeight(value) {
  const peak = Math.max(0, Math.min(1, Number(value) || 0));
  if (peak <= 0) return 0;
  const db = 20 * Math.log10(peak);
  return Math.max(0, Math.min(1, (db - WAVEFORM_FLOOR_DB) / -WAVEFORM_FLOOR_DB));
}

// One mirrored waveform strip between two x positions, centred on `mid`.
function drawWaveform(ctx, peaks, left, right, mid, amplitude) {
  if (!peaks.length) return;
  const span = Math.max(1, right - left);
  const at = (index) => left + (peaks.length === 1 ? span / 2 : index / (peaks.length - 1) * span);
  ctx.beginPath();
  ctx.moveTo(at(0), mid - waveformHeight(peaks[0]) * amplitude);
  for (let index = 1; index < peaks.length; index++) {
    ctx.lineTo(at(index), mid - waveformHeight(peaks[index]) * amplitude);
  }
  for (let index = peaks.length - 1; index >= 0; index--) {
    ctx.lineTo(at(index), mid + waveformHeight(peaks[index]) * amplitude);
  }
  ctx.closePath();
  ctx.fillStyle = "#7a5b35";
  ctx.fill();
  ctx.strokeStyle = "#c9a24a";
  ctx.stroke();
}

function drawAudioLane(ctx, state, width, total, trackIndex = 0, node = null) {
  const project = state.project;
  const top = audioLaneTop(project, trackIndex);
  const left = PAD;
  const laneWidth = width - PAD * 2;
  const muted = audioTrackMuted(project, trackIndex);
  roundRect(ctx, left, top, laneWidth, AUDIO_LANE_H, 6);
  ctx.fillStyle = muted ? "#11141a" : "#151920";
  ctx.fill();
  ctx.strokeStyle = muted ? "#262b34" : "#2f2a20";
  ctx.lineWidth = 1;
  ctx.stroke();
      drawTrackToggleButton(ctx, "audio", top, AUDIO_LANE_H, muted);
  ctx.fillStyle = muted ? "#665d4c" : "#8c7956";
  ctx.font = "10px system-ui, sans-serif";
  ctx.fillText(`A${trackIndex + 1} · audio`, left + 8, top + 12);
  const lane = audioLane(project);
  const audioShots = timelineLayout(project, node).shots
    .filter((shot) => !shotAudioDeleted(shot))
    .filter((shot) => shotAudioTrack(shot, project) === trackIndex)
    .sort((a, b) => shotAudioSpan(a).start - shotAudioSpan(b).start);
  const mid = top + 27;
  if (audioShots.length) {
    // One block per shot, rendered or not: the lane is the timeline's map of
    // where every shot's sound sits, so a finished shot can never take the
    // placeholders of the shots after it away. A shot with saved audio draws
    // its own slice of the mix inside its block.
    for (const shot of audioShots) {
      const span = shotAudioSpan(shot);
      const x = PAD + Number(span.start) * state.zoom;
      const right = PAD + Number(span.end) * state.zoom;
      const blockWidth = Math.max(2, right - x - 1);
      const hasAudio = Boolean(shot.audio_file || shot.audio_url);
      const selected = clipSelected(state, shot, "audio");
      roundRect(ctx, x + 0.5, top + 18, blockWidth, AUDIO_LANE_H - 24, 3);
      ctx.fillStyle = hasAudio
        ? (muted ? "rgba(122,91,53,.3)" : "rgba(122,91,53,.65)")
        : "rgba(122,91,53,.14)";
      ctx.fill();
      ctx.setLineDash(hasAudio ? [] : [4, 3]);
      ctx.strokeStyle = selected ? "#7bd88f" : (hasAudio ? "#c9a24a" : "#5c5138");
      ctx.lineWidth = selected ? 2 : 1;
      ctx.stroke();
      ctx.lineWidth = 1;
      ctx.setLineDash([]);
      if (hasAudio && blockWidth > 8 && !muted) {
        drawWaveform(
          ctx, shotAudioPeaks(lane, shot), x + 2, right - 2,
          top + 32, Math.min(7, (AUDIO_LANE_H - 30) / 2),
        );
      }
      if (blockWidth > 58) {
        ctx.fillStyle = muted ? "#9c8d72" : "#e8dcbc";
        ctx.font = "9px system-ui, sans-serif";
        ctx.fillText(shot.label || `Shot ${shot.index}`, x + 4, top + 26);
      }
    }
  } else if (lane.peaks.length) {
    // Nothing to place the sound under, so the mixed waveform fills the lane.
    // The waveform spans its own duration at the lane's own scale, so a shorter
    // one ends where its audio ends instead of stretching under every clip.
    const amplitude = 10;
    const laneScale = (laneWidth - 4) / Math.max(0.001, Number(total) || 0);
    const drawWidth = Math.max(1, Math.min(
      laneWidth - 4,
      Math.max(0.001, lane.duration || total) * laneScale,
    ));
    ctx.beginPath();
    ctx.moveTo(left + 2, mid);
    for (let index = 0; index < lane.peaks.length; index++) {
      const x = left + 2 + (lane.peaks.length === 1 ? drawWidth : index / (lane.peaks.length - 1) * drawWidth);
      ctx.lineTo(x, mid - waveformHeight(lane.peaks[index]) * amplitude);
    }
    for (let index = lane.peaks.length - 1; index >= 0; index--) {
      const x = left + 2 + (lane.peaks.length === 1 ? drawWidth : index / (lane.peaks.length - 1) * drawWidth);
      ctx.lineTo(x, mid + waveformHeight(lane.peaks[index]) * amplitude);
    }
    ctx.closePath();
    ctx.fillStyle = "#7a5b35";
    ctx.fill();
    ctx.strokeStyle = "#c9a24a";
    ctx.stroke();
  } else {
    ctx.fillStyle = "#5f6a7a";
    ctx.font = "10px system-ui, sans-serif";
    ctx.fillText(
      trackIndex === 0 ? "No shot audio yet" : "No shot audio on this track",
      left + 8,
      mid + 3,
    );
  }
  ctx.beginPath();
  ctx.moveTo(left + 2, mid + 0.5);
  ctx.lineTo(left + laneWidth - 2, mid + 0.5);
  ctx.strokeStyle = "#2b2a24";
  ctx.stroke();
}

function drawAdjustmentLane(node, ctx, width) {
  const state = node._h3t;
  const project = state.project;
  const top = ADJUST_LANE_TOP;
  const hidden = adjustmentLayerHidden(project);
  roundRect(ctx, PAD, top, width - PAD * 2, ADJUST_LANE_H, 6);
  ctx.fillStyle = hidden ? "#11141a" : "#151a22";
  ctx.fill();
  ctx.strokeStyle = hidden ? "#262b34" : "#2c3341";
  ctx.lineWidth = 1;
  ctx.stroke();
  drawTrackToggleButton(ctx, "video", top, ADJUST_LANE_H, hidden);
  ctx.fillStyle = hidden ? "#4f5968" : "#7d8ba0";
  ctx.font = "10px system-ui, sans-serif";
  ctx.fillText("ADJ · adjustment layer — applies its grade and effects to every video track below", PAD + 8, top + 12);
  const entries = projectAdjustments(project);
  if (!entries.length) {
    ctx.fillStyle = hidden ? "#4f5968" : "#5f6a7a";
    ctx.font = "10.5px system-ui, sans-serif";
    ctx.fillText("No adjustment layer. + ADJ adds one over the selected clip.", PAD + 8, top + 32);
    return;
  }
  for (const entry of entries) {
    const left = xForTime(node, entry.start);
    const right = xForTime(node, entry.end);
    const blockWidth = Math.max(3, right - left - 1);
    const selected = entry.id === state.selected;
    roundRect(ctx, left + 0.5, top + 18, blockWidth, ADJUST_LANE_H - 24, 4);
    ctx.fillStyle = hidden ? "#1b1f25" : "rgba(107,143,216,.18)";
    ctx.fill();
    ctx.strokeStyle = selected ? "#7bd88f" : (hidden ? "#3a4350" : "#5f7db8");
    ctx.lineWidth = selected ? 2 : 1;
    ctx.stroke();
    if (blockWidth > 44) {
      ctx.fillStyle = hidden ? "#737d8c" : "#c3d1ea";
      ctx.font = "10px system-ui, sans-serif";
      ctx.fillText(`ADJ ${entry.strength.toFixed(2)}`, left + 5, top + 32);
    }
  }
}

// The seconds a clip's edges gained past its rendered material are drawn as a
// hatched band, so an extended clip never reads as finished material: the band
// marks the seconds the timeline gained, and Extend generates just those
// seconds as a continuation of the clip's edge.
function drawShotExtension(ctx, node, shot, left, top, width, height, dimmed = false) {
  const head = Math.max(0, Number(shot?.extend_head) || 0);
  const tail = Math.max(0, Number(shot?.extend_tail) || 0);
  if (!(head > 0.0005 || tail > 0.0005)) return;
  const zoom = Math.max(0.0001, Number(node?._h3t?.zoom) || 1);
  const headWidth = Math.min(width, head * zoom);
  const tailWidth = Math.min(Math.max(0, width - headWidth), tail * zoom);
  const bands = [];
  if (headWidth > 0.5) {
    bands.push({ x: left, width: headWidth, boundary: left + headWidth });
  }
  if (tailWidth > 0.5) {
    bands.push({
      x: left + width - tailWidth,
      width: tailWidth,
      boundary: left + width - tailWidth,
    });
  }
  if (!bands.length) return;
  ctx.save();
  roundRect(ctx, left + 0.5, top, Math.max(1, width - 1), height, 4);
  ctx.clip();
  for (const band of bands) {
    ctx.fillStyle = dimmed ? "rgba(120,128,140,.16)" : "rgba(201,162,74,.24)";
    ctx.fillRect(band.x, top, band.width, height);
    ctx.strokeStyle = dimmed ? "rgba(150,160,175,.35)" : "rgba(240,201,106,.5)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let at = band.x - height; at < band.x + band.width; at += 7) {
      ctx.moveTo(at, top + height);
      ctx.lineTo(at + height, top);
    }
    ctx.stroke();
  }
  // The dashed edge line is where the material the clip already has stops.
  ctx.strokeStyle = dimmed ? "#7a8494" : "#f0c96a";
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 2]);
  for (const band of bands) {
    const boundary = Math.round(band.boundary) + 0.5;
    ctx.beginPath();
    ctx.moveTo(boundary, top + 1);
    ctx.lineTo(boundary, top + height - 1);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.restore();
  ctx.fillStyle = dimmed ? "#7a8494" : "#f0c96a";
  ctx.font = "600 9px system-ui, sans-serif";
  for (const band of bands) {
    if (band.width > 44) ctx.fillText("extend", band.x + 5, top + height - 8);
  }
}

function drawTimeline(node) {
  const state = node._h3t;
  const canvas = state?.canvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const dpr = window.devicePixelRatio || 1;
  const project = state.project;
  const shots = project?.shots || [];
  const layout = timelineLayout(project, node);
  const timelineShots = layout.shots;
  const total = Math.max(0.5, layout.duration, timelineShotsDuration(shots));
  const visible = laneMetrics(node).width;
  const width = Math.max(visible, PAD * 2 + total * state.zoom);
  const height = timelineCanvasHeight(project);
  if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
  }
  canvas.style.width = `${Math.ceil(width)}px`;
  canvas.style.height = `${height}px`;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#101216";
  ctx.fillRect(0, 0, width, height);

  const candidates = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
  const step = candidates.find((value) => value * state.zoom >= 64) || 900;
  ctx.font = "10px system-ui, sans-serif";
  ctx.textBaseline = "middle";
  ctx.strokeStyle = "#232a35";
  ctx.fillStyle = "#7c8798";
  ctx.lineWidth = 1;
  const end = Math.max(total, timeForX(node, width));
  // Every time sits to the right of its mark. The last mark stands at the
  // canvas's right edge, where that label would run off the canvas, so its
  // time is right-justified to the left of the mark instead; the others keep
  // their place.
  const ticks = [];
  for (let at = 0; at <= end + step; at += step) {
    const x = Math.round(xForTime(node, at)) + 0.5;
    if (x < PAD - 1 || x > width - PAD + 1) continue;
    ticks.push({ x, label: timecode(at).replace(/\.000$/, "") });
  }
  for (const [index, tick] of ticks.entries()) {
    ctx.beginPath();
    ctx.moveTo(tick.x, RULER_H - 6);
    ctx.lineTo(tick.x, RULER_H);
    ctx.stroke();
    const final = index === ticks.length - 1;
    ctx.textAlign = final ? "right" : "left";
    ctx.fillText(tick.label, final ? tick.x - 3 : tick.x + 3, RULER_H / 2 + 1);
  }
  ctx.textAlign = "left";

  drawAdjustmentLane(node, ctx, width);
  const videoTracks = videoTrackCount(project);
  for (let lane = 0; lane < videoTracks; lane += 1) {
    const top = videoLaneTop(project, lane);
    const hidden = videoTrackHidden(project, lane);
    ctx.fillStyle = hidden ? "#11141a" : "#151920";
    ctx.strokeStyle = hidden ? "#262b34" : "#232a35";
    roundRect(ctx, PAD, top, width - PAD * 2, LANE_H, 6);
    ctx.fill();
    ctx.stroke();
    drawTrackToggleButton(ctx, "video", top, LANE_H, hidden);
    ctx.fillStyle = hidden ? "#4f5968" : "#66707f";
    ctx.font = "10px system-ui, sans-serif";
    ctx.fillText(`V${lane + 1} · video`, PAD + 8, top + 12);
    const laneShots = shotsOnVideoTrack(timelineShots, lane)
      .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
    if (!laneShots.length && lane === 0 && !shots.length) {
      ctx.fillStyle = "#66707f";
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Write a prompt to plan video", width / 2, top + LANE_H / 2 + 12);
      ctx.textAlign = "left";
    }
    for (const [shotIndex, shot] of laneShots.entries()) {
      const left = xForTime(node, shot.start);
      const right = xForTime(node, shot.end);
      const blockWidth = Math.max(3, right - left - 1);
      const shotTop = top + 20;
      const shotHeight = LANE_H - 30;
      const selected = clipSelected(state, shot, "video");
      const status = shot.status || "placeholder";
      const palette = hidden
        ? { fill: "#1b1f25", stroke: "#3a4350", text: "#737d8c" }
        : status === "rendered"
          ? { fill: "#1d3527", stroke: "#4f9d6a", text: "#cfe8d8" }
          : status === "rendering"
            ? { fill: "#2d2a1f", stroke: "#c9a24a", text: "#e8dcbc" }
            : status === "error"
              ? { fill: "#3a2024", stroke: "#b4555f", text: "#eccfd2" }
              : { fill: "#232a35", stroke: "#495469", text: "#aab4c5" };
      ctx.fillStyle = palette.fill;
      ctx.strokeStyle = selected ? "#7bd88f" : palette.stroke;
      ctx.lineWidth = selected ? 2 : 1;
      ctx.setLineDash(status === "placeholder" ? [4, 3] : []);
      roundRect(ctx, left + 0.5, shotTop, blockWidth, shotHeight, 4);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
      drawShotExtension(ctx, node, shot, left, shotTop, blockWidth, shotHeight, hidden);
      if (blockWidth >= 9) {
        ctx.fillStyle = selected
          ? "rgba(169,224,184,.75)"
          : (hidden ? "rgba(150,160,175,.12)" : "rgba(220,235,255,.22)");
        if (shotIndex > 0) ctx.fillRect(left + 1, shotTop + 2, 3, shotHeight - 4);
        ctx.fillRect(right - 4, shotTop + 2, 3, shotHeight - 4);
      }
      // A scene block keeps its internal beat cuts visible before a render: the
      // plan says where the members meet, so the timeline can show them now.
      const sceneCuts = Array.isArray(shot.scene_cuts) ? shot.scene_cuts : [];
      if (sceneCuts.length && blockWidth > 10) {
        ctx.save();
        ctx.strokeStyle = selected
          ? "rgba(169,224,184,.85)"
          : (hidden ? "rgba(150,160,175,.25)" : "rgba(220,235,255,.5)");
        ctx.fillStyle = ctx.strokeStyle;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 2]);
        for (const offset of sceneCuts) {
          const cutAt = shotSceneCutTime(shot, offset);
          if (cutAt === null) continue;
          const cutX = Math.round(xForTime(node, cutAt)) + 0.5;
          if (cutX <= left + 2 || cutX >= right - 2) continue;
          ctx.beginPath();
          ctx.moveTo(cutX, shotTop + 3);
          ctx.lineTo(cutX, shotTop + shotHeight - 3);
          ctx.stroke();
          ctx.fillRect(cutX - 2.5, shotTop + 1, 4, 3);
        }
        ctx.setLineDash([]);
        ctx.restore();
      }
      if (blockWidth > 26) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(left + 3, shotTop, blockWidth - 6, shotHeight);
        ctx.clip();
        ctx.fillStyle = palette.text;
        ctx.font = "600 11px system-ui, sans-serif";
        const cutsLabel = sceneCuts.length
          ? ` · ${sceneCuts.length} cut${sceneCuts.length === 1 ? "" : "s"}` : "";
        const label = blockWidth > 78
          ? `${shot.label} · ${Number(shot.duration).toFixed(1)}s${blockWidth > 150 ? cutsLabel : ""}`
          : String(shot.index);
        ctx.fillText(label, left + 7, shotTop + 16);
        if (blockWidth > 90 && shot.prompt) {
          ctx.fillStyle = hidden
            ? "#5f6977"
            : (status === "placeholder" ? "#78849a" : "#9fb3a8");
          ctx.font = "10px system-ui, sans-serif";
          const text = String(shot.prompt).replace(/\s+/g, " ").trim();
          ctx.fillText(text, left + 7, shotTop + 34);
        }
        ctx.restore();
      }
    }
  }

  const transitions = projectTransitions(project);
  if (transitions.length) {
    for (let lane = 0; lane < videoTracks; lane += 1) {
      const hidden = videoTrackHidden(project, lane);
      const laneShots = shotsOnVideoTrack(shots, lane)
        .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
      const top = videoLaneTop(project, lane);
      for (const cut of touchingCuts(laneShots)) {
        const transition = transitionForCut(project, cut.left.id, cut.right.id);
        if (!transition) continue;
        const x = Math.round(xForTime(node, layout.cutTime(cut))) + 0.5;
        ctx.fillStyle = hidden ? "#4a5260" : transition.mode === "morph cut" ? "#7aa7e8"
          : transition.mode === "dip to color"
            ? (/^#[0-9a-fA-F]{6}$/.test(String(project?.dip_color || ""))
              ? String(project.dip_color) : "#b9b9c9")
            : "#c9a24a";
        ctx.beginPath();
        if (transition.mode === "dip to color") {
          // A dip fades through the project colour at the cut: a filled dot
          // instead of the diamond the two overlapping transitions share.
          ctx.arc(x, top + LANE_H - 9, 3.5, 0, Math.PI * 2);
        } else {
          ctx.moveTo(x - 4, top + LANE_H - 9);
          ctx.lineTo(x, top + LANE_H - 14);
          ctx.lineTo(x + 4, top + LANE_H - 9);
          ctx.lineTo(x, top + LANE_H - 4);
          ctx.closePath();
        }
        ctx.fill();
      }
    }
  }

  if (state.drag?.moved && state.drag.reorder) {
    const lane = clamp(Number(state.drag.track) || 0, 0, videoTracks - 1);
    const laneShots = shotsOnVideoTrack(shots, lane)
      .sort((left, right) => (Number(left.start) || 0) - (Number(right.start) || 0));
    const insertion = insertionIndexForX(node, state.drag.x, lane);
    const at = insertion < laneShots.length ? xForTime(node, laneShots[insertion].start) : xForTime(node, total);
    const markerX = Math.round(at) + 0.5;
    const top = videoLaneTop(project, lane);
    ctx.strokeStyle = "#f0c96a";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(markerX, top + 17);
    ctx.lineTo(markerX, top + LANE_H - 8);
    ctx.stroke();
  }

  if (state.hoverGap) {
    const lane = clamp(Number(state.hoverGap.track) || 0, 0, videoTracks - 1);
    const top = videoLaneTop(project, lane);
    const left = xForTime(node, state.hoverGap.start);
    const right = xForTime(node, state.hoverGap.end);
    const gapWidth = Math.max(2, right - left - 2);
    ctx.fillStyle = "rgba(201,162,74,.3)";
    ctx.fillRect(left + 1, top + 20, gapWidth, LANE_H - 30);
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "#c9a24a";
    ctx.lineWidth = 1;
    ctx.strokeRect(left + 1.5, top + 20.5, gapWidth, LANE_H - 31);
    ctx.setLineDash([]);
    if (gapWidth > 52) {
      ctx.fillStyle = "#e8dcbc";
      ctx.font = "10px system-ui, sans-serif";
      ctx.fillText("click to close", left + 5, top + 34);
    }
  }

  for (let lane = 0; lane < audioTrackCount(project); lane += 1) {
    drawAudioLane(ctx, state, width, total, lane, node);
  }

  if (state.marquee) {
    const left = Math.min(state.marquee.startX, state.marquee.x);
    const right = Math.max(state.marquee.startX, state.marquee.x);
    const top = Math.min(state.marquee.startY, state.marquee.y);
    const bottom = Math.max(state.marquee.startY, state.marquee.y);
    ctx.fillStyle = "rgba(111,143,216,.18)";
    ctx.fillRect(left, top, Math.max(1, right - left), Math.max(1, bottom - top));
    ctx.strokeStyle = "#6f8fd8";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(left + 0.5, top + 0.5, Math.max(1, right - left), Math.max(1, bottom - top));
    ctx.setLineDash([]);
  }

  const playheadX = Math.round(xForTime(node, project?.playhead || 0)) + 0.5;
  const bottom = audioLaneTop(project, audioTrackCount(project) - 1) + AUDIO_LANE_H;
  if (playheadX >= PAD && playheadX <= width - PAD) {
    ctx.strokeStyle = "#f0c96a";
    ctx.fillStyle = "#f0c96a";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(playheadX, RULER_H);
    ctx.lineTo(playheadX, bottom);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(playheadX - 4, RULER_H - 5);
    ctx.lineTo(playheadX + 4, RULER_H - 5);
    ctx.lineTo(playheadX, RULER_H + 3);
    ctx.closePath();
    ctx.fill();
  }

  const viewport = state.scroller;
  if (viewport) {
    if (state.zoomAnchorTime !== null && state.zoomAnchorTime !== undefined) {
      viewport.scrollLeft = clamp(
        xForTime(node, state.zoomAnchorTime) - viewport.clientWidth / 2,
        0, Math.max(0, width - viewport.clientWidth),
      );
      state.zoomAnchorTime = null;
    } else if (state.playing) {
      const x = xForTime(node, project?.playhead || 0);
      if (x < viewport.scrollLeft + 20) viewport.scrollLeft = Math.max(0, x - 20);
      else if (x > viewport.scrollLeft + viewport.clientWidth - 20) {
        viewport.scrollLeft = Math.min(Math.max(0, width - viewport.clientWidth), x - viewport.clientWidth + 20);
      }
    }
  }
  // A publish can land while the node is hidden. The fit queued for layout
  // gets its chance here as soon as the timeline has a real width.
  if (state.fitOnRender) {
    state.fitOnRender = false;
    fitTimelineAfterLayout(node);
  }
}

function updateHeader(node) {
  const state = node._h3t;
  if (!state?.meta) return;
  const project = state.project;
  const shots = project?.shots || [];
  // The node no longer has a name field, so the header says which film it holds.
  const name = String(project?.name || "").trim();
  const total = exportTimelineDuration(project, node);
  const counts = `${shots.length} shot${shots.length === 1 ? "" : "s"} · ${project?.fps || 24} fps · ${timecode(total)}`;
  state.meta.textContent = name ? `${name} · ${counts}` : counts;
  if (name) state.meta.title = name;
  else state.meta.removeAttribute("title");
  state.timeLabel.textContent = timecode(project?.playhead || 0);
  state.durationLabel.textContent = `of ${timecode(total)}`;
  state.zoomLabel.textContent = `${Math.round(state.zoom)} px/s`;
  if (state.transportTime) state.transportTime.textContent = timecode(project?.playhead || 0);
  if (state.transportTotal) state.transportTotal.textContent = `/ ${timecode(total)}`;
  if (state.playButton) state.playButton.textContent = state.playing ? "❚❚" : "▶";
  const transitionWarning = needsTransitionWarning(project);
  const warning = state.root?.querySelector?.('[data-role="transition-warning"]');
  if (warning) warning.hidden = !transitionWarning;
  if (state.exportButton) {
    // One finished shot is enough: the export joins whatever is rendered.
    const ready = shots.some((shot) => shot.status === "rendered");
    state.exportButton.disabled = !ready;
    state.exportButton.dataset.ready = ready ? "1" : "0";
    state.exportButton.title = ready
      ? (transitionWarning
        ? "Export rendered shots; effect transitions require one video and audio track"
        : "Join every rendered shot and its audio into one MP4")
      : "Render at least one shot before exporting";
  }
  if (state.undoButton) {
    state.undoButton.disabled = !state.undoStack?.length;
    state.undoButton.style.opacity = state.undoButton.disabled ? "0.45" : "1";
  }
  if (state.redoButton) {
    state.redoButton.disabled = !state.redoStack?.length;
    state.redoButton.style.opacity = state.redoButton.disabled ? "0.45" : "1";
  }
  const cutShot = shotAtPlayhead(node);
  const renderedClips = renderedTimelineClips(project);
  const busy = Boolean(state.busy);
  if (state.cutButton) {
    const at = cutShot
      ? (Number(project?.playhead) || 0) - (Number(cutShot.start) || 0) : 0;
    const canCut = !busy && Boolean(cutShot)
      && at >= 0.5 && at <= (Number(cutShot.duration) || 0) - 0.5;
    state.cutButton.disabled = !canCut;
    state.cutButton.style.opacity = state.cutButton.disabled ? "0.45" : "1";
    state.cutButton.title = busy
      ? "Wait for the current queue run to finish"
      : canCut
        ? `Cut ${cutShot.label || cutShot.id} at the playhead (S), keeping its rendered frames`
        : cutShot
          ? `Move the playhead at least 0.5s inside ${cutShot.label || cutShot.id} to cut it`
          : "Move the playhead inside a clip to cut it";
  }
  if (state.findCutsButton) {
    const canFind = !busy && renderedClips.length > 0;
    state.findCutsButton.disabled = !canFind;
    state.findCutsButton.style.opacity = state.findCutsButton.disabled ? "0.45" : "1";
    state.findCutsButton.title = busy
      ? "Wait for the current queue run to finish"
      : canFind
        ? `Scan all ${renderedClips.length} rendered clip${renderedClips.length === 1 ? "" : "s"} for hard cuts and split each at every one`
        : "Render at least one clip on the timeline to find its cuts";
  }
  const videoCount = videoTrackCount(project);
  const audioCount = audioTrackCount(project);
  const removeVideo = state.root?.querySelector?.('[data-act="track-video-remove"]');
  const removeAudio = state.root?.querySelector?.('[data-act="track-audio-remove"]');
  const addVideo = state.root?.querySelector?.('[data-act="track-video-add"]');
  const addAudio = state.root?.querySelector?.('[data-act="track-audio-add"]');
  if (removeVideo) removeVideo.disabled = videoCount <= 1;
  if (removeAudio) removeAudio.disabled = audioCount <= 1;
  if (addVideo) addVideo.disabled = videoCount >= MAX_TRACKS;
  if (addAudio) addAudio.disabled = audioCount >= MAX_TRACKS;
}

const MONITOR_WARM_SECONDS = 0.4;

// The export's cross-dissolve and morph overlap; the monitor previews the
// same interval and the same frame count, so the two cannot drift apart.
const TRANSITION_SECONDS = 0.5;

// A shot stores its URL when it renders; a project saved before that only holds
// the file, which is either a selected-folder path or a subfolder/filename in
// the output tree. Rebuilding the URL keeps those projects playable.
function segmentUrl(segment) {
  const raw = String(segment || "").replace(/\\/g, "/");
  if (!raw) return "";
  if (/^[A-Za-z]:\//.test(raw) || raw.startsWith("/")) {
    return `/film_auteur_studio/file?path=${encodeURIComponent(raw)}`;
  }
  const cut = raw.lastIndexOf("/");
  const filename = cut < 0 ? raw : raw.slice(cut + 1);
  const subfolder = cut < 0 ? "" : raw.slice(0, cut);
  const path = subfolder ? subfolder.split("/").map(encodeURIComponent).join("/") : "";
  return `/view?filename=${encodeURIComponent(filename)}&subfolder=${path}&type=output`;
}

// The playhead picks the clip, and the clip's own media supplies the picture: a
// shot is shown from its file, never from its thumbnail. The render hash is part
// of the URL so a re-rendered shot cannot come back from the browser's cache.
function monitorMediaUrl(shot) {
  const url = String(shot?.segment_url || "") || segmentUrl(shot?.segment);
  if (!url) return "";
  const stamp = String(shot?.hash || "").slice(0, 12);
  if (!stamp) return url;
  return `${url}${url.includes("?") ? "&" : "?"}rev=${encodeURIComponent(stamp)}`;
}

// A clip trimmed at either edge shows only a window of its rendered source,
// so the whole-source base latent saved with it is not that clip's own.
function shotShowsTrimmedWindow(shot) {
  return round3(Number(shot?.trim_in) || 0) > 0
    || round3(Number(shot?.trim_out) || 0) > 0;
}

// The source-time window a clip exposes: its rendered media, less the material
// trimmed off each end. The timeline slot can be longer than this while an
// extension is still owed; the monitor samples the window across the slot then.
function shotSourceWindow(shot) {
  const duration = Math.max(0.001, Number(shot?.duration) || 0);
  const trimIn = Math.max(0, Number(shot?.trim_in) || 0);
  const trimOut = Math.max(0, Number(shot?.trim_out) || 0);
  const media = Number(shot?.source_duration) || 0;
  return {
    duration,
    trimIn,
    trimOut,
    media,
    windowSeconds: media > 0 ? Math.max(0, media - trimIn - trimOut) : 0,
  };
}

// Where in a clip's file the playhead sits: the file keeps its media between
// trim_in and source_duration - trim_out. A slot longer than that material (a
// head or tail extension still to generate) samples the short window across the
// slot and holds the last frame, exactly as the export does.
function shotSourceTime(shot, seconds) {
  const { duration, trimIn, media, windowSeconds } = shotSourceWindow(shot);
  const local = clamp(Number(seconds) - (Number(shot?.start) || 0), 0, duration);
  if (!(media > 0)) return round3(trimIn + local);
  if (windowSeconds >= duration - 0.02) return round3(trimIn + local);
  return round3(trimIn + Math.min(windowSeconds, (local / duration) * windowSeconds));
}

// The transitions that consume the incoming clip's head. A dip fades the
// head in place instead, and a multi-track export hard-cuts the pair.
const HEAD_CONSUMING_TRANSITIONS = new Set(["cross dissolve", "morph cut"]);

function transitionConsumesHead(project, cut) {
  if (!project || !cut?.left?.id || !cut?.right?.id) return false;
  // A multi-track export hard-cuts the effect transition instead of using
  // its overlap, so its incoming clip keeps starting at the cut.
  if (needsTransitionWarning(project)) return false;
  const effect = transitionForCut(project, cut.left.id, cut.right.id);
  return Boolean(effect && HEAD_CONSUMING_TRANSITIONS.has(effect.mode));
}

// The shots the timeline layout describes. A planned placeholder takes its
// slot too: the preview still draws it, and the export simply renders its
// frames when the queue reaches it. Scene members hidden under a lead row
// are not clips on the timeline and never take a slot of their own.
function timelineExportShots(project) {
  return (Array.isArray(project?.shots) ? project.shots : [])
    .filter((shot) => shot && !shot.covered_by);
}

// The shortened export is derived in one place: the visible clips, each
// head-consuming overlap, the dip that moves a later body, every shortened
// cut and its shift, the head consumed before each clip, and the final
// joined-shot length. The helpers below only read this layout, so the
// preview, header and ruler cannot each reconstruct a different model.
function timelineLayout(project, node) {
  const all = Array.isArray(project?.shots) ? project.shots : [];
  // Play order follows the timeline's start positions, not the saved list
  // order, so a plain drag and a closed gap preview exactly as they export.
  const source = timelineExportShots(project).slice().sort((left, right) => {
    const delta = (Number(left?.start) || 0) - (Number(right?.start) || 0);
    if (Math.abs(delta) > 0.0005) return delta;
    return all.indexOf(left) - all.indexOf(right);
  });
  const window = monitorTransitionWindow(project, node);
  const authoredCuts = touchingCuts(all);
  const indexById = new Map(
    source.map((shot, index) => [String(shot?.id ?? ""), index]),
  );
  const overlaps = new Map();
  if (project && !needsTransitionWarning(project)) {
    for (const cut of authoredCuts) {
      const index = indexById.get(String(cut.left?.id ?? ""));
      if (index === undefined) continue;
      if (transitionConsumesHead(project, cut)) {
        overlaps.set(index, window.seconds);
      }
    }
  }
  // before[index] is every overlap before the incoming cut; through[index]
  // adds this clip's own incoming overlap. The outgoing overlap is read
  // separately for the clip's end.
  const before = [];
  const through = [];
  let consumed = 0;
  for (let index = 0; index < source.length; index += 1) {
    before[index] = consumed;
    consumed = round3(consumed + (overlaps.get(index - 1) || 0));
    through[index] = consumed;
  }
  // A dip keeps its incoming head in the clip, but starts the body after
  // that head. Only a dip after an earlier head-consuming cut moves later,
  // because the later cut has already moved before the dip begins.
  const dips = new Array(source.length).fill(0);
  if (overlaps.size) {
    const consumedLeft = [...overlaps.keys()];
    for (let index = 1; index < source.length; index += 1) {
      if (!consumedLeft.some((leftIndex) => leftIndex < index - 1)) continue;
      const cut = authoredCuts.find((entry) => (
        entry.left?.id === source[index - 1]?.id
        && entry.right?.id === source[index]?.id
      ));
      const effect = cut
        ? transitionForCut(project, cut.left?.id, cut.right?.id) : null;
      if (effect?.mode === "dip to color") dips[index] = window.seconds;
    }
  }
  // With no head-consuming transition the authored clips already are the
  // export layout; keep their objects so selection and serialization do not
  // needlessly replace every shot. A covered row still drops out above.
  const shots = !overlaps.size
    ? (source.length === all.length ? all : source)
    : source.map((shot, index) => {
      const outgoing = overlaps.get(index) || 0;
      const dip = dips[index] || 0;
      const start = round3(Math.max(
        0, (Number(shot.start) || 0) - before[index] + dip,
      ));
      const end = round3(Math.max(
        start, (Number(shot.end) || 0) - through[index] - outgoing,
      ));
      return { ...shot, start, end };
    });
  // A cut moves by every head-consuming transition before it. The cut's own
  // outgoing overlap starts at the cut, so it does not move the cut itself.
  const cutTimes = new Map();
  const shiftedCuts = new Set();
  for (const cut of authoredCuts) {
    const key = String(cut.left?.id ?? "");
    let index = indexById.get(key);
    if (index === undefined) index = Number(cut.index);
    const authoredTime = Number(cut.time) || 0;
    const shifted = index >= 0 && overlaps.size
      && [...overlaps.keys()].some((leftIndex) => leftIndex < index);
    if (!shifted) {
      cutTimes.set(key, round3(authoredTime));
      continue;
    }
    shiftedCuts.add(key);
    cutTimes.set(key, round3(authoredTime - (through[index] || 0)));
  }
  let authoredDuration = Math.max(0, Number(project?.duration) || 0);
  if (!authoredDuration) {
    for (const shot of source) {
      authoredDuration = Math.max(authoredDuration, Number(shot?.end) || 0);
    }
  }
  const duration = overlaps.size && shots.length
    ? round3(Math.max(0, Number(shots[shots.length - 1]?.end) || 0))
    : authoredDuration;
  const cutTime = (cut) => {
    const key = String(cut?.left?.id ?? "");
    return cutTimes.has(key) ? cutTimes.get(key) : Number(cut?.time) || 0;
  };
  const cutShifted = (cut) => shiftedCuts.has(String(cut?.left?.id ?? ""));
  return {
    sourceShots: source,
    shots,
    authoredCuts,
    overlaps,
    window,
    before,
    through,
    dips,
    cutTimes,
    shiftedCuts,
    duration,
    authoredDuration,
    cutTime,
    cutShifted,
  };
}

function exportTimelineShots(project, node) {
  return timelineLayout(project, node).shots;
}

function shortenedTimelineShots(project, node) {
  return exportTimelineShots(project, node);
}

function exportTimelineDuration(project, node) {
  return timelineLayout(project, node).duration;
}

function exportTimelineCutTime(project, cut, node) {
  return timelineLayout(project, node).cutTime(cut);
}

// The source seconds a clip's head has lost to every head-consuming
// transition before it, including its own incoming transition.
function monitorTransitionHeadSeconds(project, shot, node) {
  if (!project || !shot) return 0;
  const layout = timelineLayout(project, node);
  const index = layout.sourceShots.findIndex((entry) => entry.id === shot.id);
  return index < 0 ? 0 : layout.through[index] || 0;
}

function monitorSourceTime(project, shot, playhead, node, timeline = null) {
  const time = Number(playhead) || 0;
  const sourceShot = (project?.shots || []).find((entry) => (
    entry?.id === shot?.id
  )) || shot;
  // Later clips start earlier in the export. Comparing the playhead with
  // their authored start would miss the shortened clip's whole body.
  const layout = timeline || timelineLayout(project, node);
  const layoutShot = layout.shots.find((entry) => (
    entry?.id === sourceShot?.id
  ));
  const start = Number(layoutShot?.start ?? sourceShot?.start) || 0;
  const index = layout.shots.findIndex((entry) => entry?.id === sourceShot?.id);
  const dip = index >= 0 ? layout.dips[index] || 0 : 0;
  if (dip > 0 && time < start) {
    // The shortened dip head still belongs to the incoming clip. Read the
    // source from the head's first frame instead of clamping to zero.
    const headStart = start - dip;
    const local = clamp(time - headStart, 0, dip);
    return shotSourceTime(sourceShot, (Number(sourceShot.start) || 0) + local);
  }
  const consumed = time >= start && index >= 0
    ? layout.through[index] || 0
    : 0;
  return shotSourceTime(sourceShot, time + consumed);
}

// A scene cut is stored in the plan's source seconds, not in the trimmed slot's
// seconds. Put it back on the timeline through the clip's own source-time
// window: trims move it toward the head, and an extension stretches the visible
// media across the longer slot instead of shifting the cut by extend_head. A
// cut outside the visible media is hidden. A placeholder has no media yet, so
// its plan offsets are already timeline offsets.
function shotSceneCutTime(shot, sourceSeconds) {
  const start = Number(shot?.start) || 0;
  const source = Number(sourceSeconds) || 0;
  const { duration, trimIn, trimOut, media, windowSeconds } = shotSourceWindow(shot);
  if (!(media > 0)) return start + source;
  if (source < trimIn - 0.0005 || source > media - trimOut + 0.0005) return null;
  if (!(windowSeconds > 0.0005)) return null;
  const local = windowSeconds >= duration - 0.02
    ? source - trimIn
    : (source - trimIn) * duration / windowSeconds;
  if (local <= 0.02 || local >= duration - 0.02) return null;
  return start + local;
}

// One clip per element, two elements in rotation: the shot after the playhead is
// loaded while the current one runs, so a cut is a swap and not a blank frame.
function monitorVideoFor(state, shot) {
  const media = monitorMediaUrl(shot);
  if (!media) return null;
  const videos = state.screenVideos || [];
  const id = String(shot?.id || "");
  const bound = videos.find((item) => item.dataset.shotId === id && item.dataset.media === media);
  if (bound) return bound;
  const active = videos.find((item) => item.dataset.on === "1");
  const video = videos.find((item) => item !== active) || videos[0];
  if (!video) return null;
  video.dataset.shotId = id;
  video.dataset.media = media;
  // A fresh clip starts at its first frame; updateMonitor seeks it once it is
  // the shot on screen, so preloading it does not land on the last clip's time.
  delete video.dataset.seek;
  delete video.dataset.hasAudio;
  delete video.dataset.audioProbe;
  video.src = media;
  video.load();
  return video;
}

function warmMonitorCut(node, shot) {
  const state = node._h3t;
  const next = shotAtTime(node, (state.project?.playhead || 0) + MONITOR_WARM_SECONDS);
  if (!next || next.id === shot.id) return;
  monitorVideoFor(state, next);
}

// Whether a clip's file carries an audio track. Firefox and Safari answer from
// the metadata; Chromium only counts decoded bytes once playback has started, so
// a zero there is "not yet" and the caller waits before deciding.
function monitorHasAudio(video) {
  if (video.audioTracks) return video.audioTracks.length > 0;
  if (typeof video.mozHasAudio === "boolean") return video.mozHasAudio;
  const decoded = video.webkitAudioDecodedByteCount;
  if (typeof decoded === "number") return decoded > 0 ? true : null;
  return null;
}

// How long Chromium gets to start decoding audio before a silent counter is read
// as a file that has no track.
const AUDIO_PROBE_MS = 400;

// The sound a clip plays: its MP4's own track, or the WAV the render saved
// beside it when that file has no track. An extended clip's segment used to be
// written without its audio, which left the WAV as the only copy of its sound.
function monitorAudioSource(video, shot, playing) {
  if (!video) return "video";
  if (!String(shot?.audio_url || "") && !String(shot?.audio_file || "")) return "video";
  const known = video.dataset.hasAudio;
  if (known === "1") return "video";
  if (known === "0") return "wav";
  const probed = monitorHasAudio(video);
  if (probed !== null) {
    video.dataset.hasAudio = probed ? "1" : "0";
    return probed ? "video" : "wav";
  }
  if (!playing) return "video";
  if (!video.dataset.audioProbe) video.dataset.audioProbe = String(Date.now());
  if (Date.now() - Number(video.dataset.audioProbe) < AUDIO_PROBE_MS) return "video";
  video.dataset.hasAudio = "0";
  return "wav";
}

function monitorAudioUrl(shot) {
  const url = String(shot?.audio_url || "")
    || (shot?.audio_file ? segmentUrl(shot.audio_file) : "");
  if (!url) return "";
  const stamp = String(shot?.hash || "").slice(0, 12);
  if (!stamp) return url;
  return `${url}${url.includes("?") ? "&" : "?"}rev=${encodeURIComponent(stamp)}`;
}

// HTMLMediaElement.volume clamps at 1, so the monitor routes each element
// through a Web Audio gain when it can: the clip then plays at any gain the
// slider allows, including above 100%, which is also what the export applies.
// If Web Audio is unavailable the element's volume caps the playback at 100%.
function monitorGainFor(state, element) {
  if (!state || !element) return null;
  const AudioCtor = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!AudioCtor) return null;
  const graph = state.monitorAudio
    || (state.monitorAudio = { context: null, gains: new WeakMap() });
  if (!graph.context) {
    try {
      graph.context = new AudioCtor();
    } catch {
      return null;
    }
  }
  const known = graph.gains.get(element);
  if (known) return known;
  try {
    const source = graph.context.createMediaElementSource(element);
    const gain = graph.context.createGain();
    source.connect(gain).connect(graph.context.destination);
    graph.gains.set(element, gain);
    return gain;
  } catch {
    return null;
  }
}

function applyMonitorVolume(state, element, level) {
  if (!element) return;
  const value = Math.max(0, Math.min(2, Number(level) || 0));
  const gain = monitorGainFor(state, element);
  if (gain) {
    element.volume = 1;
    gain.gain.value = value;
    return;
  }
  element.volume = Math.min(1, value);
}

function resumeMonitorAudio(state) {
  const context = state?.monitorAudio?.context;
  if (context && context.state === "suspended") context.resume().catch(() => {});
}

// How fast the picture runs through the clip's source seconds. A slot still owed
// material samples its shorter window across the whole slot, so its sound has to
// run at the same rate.
function shotSourceRate(shot) {
  const duration = Math.max(0.001, Number(shot?.duration) || 0);
  const media = Number(shot?.source_duration) || 0;
  if (!(media > 0)) return 1;
  const windowSeconds = Math.max(
    0,
    media - Math.max(0, Number(shot?.trim_in) || 0)
      - Math.max(0, Number(shot?.trim_out) || 0),
  );
  if (windowSeconds >= duration - 0.02) return 1;
  return clamp(windowSeconds / duration, 0.25, 4);
}

// The WAV holds the whole clip's sound in the same source seconds the picture
// seeks in, so one playhead position drives both.
function detachedAudioSourceTime(shot, seconds) {
  const span = shotAudioSpan(shot);
  const media = Number(shot?.source_duration) || 0;
  const trimIn = Math.max(0, Number(shot?.audio_trim_in) || 0);
  const trimOut = Math.max(0, Number(shot?.audio_trim_out) || 0);
  const duration = Math.max(0.001, span.duration);
  const local = clamp(Number(seconds) - span.start, 0, span.duration);
  if (!(media > 0)) return round3(trimIn + local);
  const windowSeconds = Math.max(0, media - trimIn - trimOut);
  if (windowSeconds >= duration - 0.02) return round3(trimIn + local);
  return round3(trimIn + Math.min(windowSeconds, (local / duration) * windowSeconds));
}

function syncMonitorAudio(node, shot, target, useWav, muted = false) {
  const state = node._h3t;
  const element = state?.screenAudio;
  if (!element) return;
  if (!shot || muted) {
    if (!element.paused) element.pause();
    applyMonitorVolume(state, element, 0);
    return;
  }
  const url = useWav ? monitorAudioUrl(shot) : "";
  if (!url) {
    if (!element.paused) element.pause();
    return;
  }
  element.dataset.seek = String(target);
  if (element.dataset.media !== url) {
    element.dataset.media = url;
    element.src = url;
    element.load();
  }
  applyMonitorVolume(state, element, shotVolume(shot));
  element.playbackRate = shotAudioLinked(shot) ? shotSourceRate(shot) : 1;
  const drift = Math.abs((Number(element.currentTime) || 0) - target);
  if (element.readyState >= 1 && drift > (state.playing ? 0.06 : 0.02)) {
    try { element.currentTime = target; } catch (error) { /* seek is best effort */ }
  }
  if (state.playing) {
    if (element.paused) element.play().catch(() => {});
  } else if (!element.paused) {
    element.pause();
  }
}

// Effect transitions consume the outgoing tail and the incoming head, so the
// monitor previews them over the same half-second interval the export uses:
// from half a second before the cut to the cut. Cross dissolve and dip blend
// the overlap's own pictures. A morph sends its two frozen handles to the
// node, which morphs them with the export's own optical-flow pass and returns
// those frames here, so the monitor auditions the exported transition rather
// than a look-alike. While the frames are prepared the outgoing handle is
// held; when the node cannot flow-warp the handles, the frozen cross-blend
// is shown with an explicit approximation label.
// The export's overlap is a whole number of frames, not always half a
// second: at 25 fps twelve frames span 0.48 s. Every monitor window comes
// from here, so the preview cannot use a different interval.
function monitorTransitionWindow(project, node) {
  const fps = monitorFrameRate(project, node);
  // The export's overlap is uncapped, so the monitor keeps every frame it
  // will morph instead of shortening the window at a very high frame rate.
  const frames = Math.max(1, roundHalfEven(fps * TRANSITION_SECONDS));
  return { fps, frames, seconds: frames / fps };
}

// Source seconds for a point on the export's shortened timeline. A later
// clip's authored start no longer lines up with its body, so add back the
// head it lost before reading its source.
function exportShotSourceTime(project, shot, seconds, node, timeline = null) {
  const layout = timeline || timelineLayout(project, node);
  const index = layout.sourceShots.findIndex((entry) => entry.id === shot?.id);
  const consumed = index < 0 ? 0 : layout.through[index] || 0;
  return shotSourceTime(shot, (Number(seconds) || 0) + consumed);
}

function monitorEffectAt(project, playhead, node) {
  const layout = timelineLayout(project, node);
  for (const cut of layout.authoredCuts) {
    const effect = transitionForCut(project, cut.left?.id, cut.right?.id);
    if (!effect) continue;
    const time = layout.cutTime(cut);
    // A later dip starts at the shortened cut and fades through the colour
    // there; the first cut and every head-consuming effect keep their window
    // before the cut.
    const dip = effect.mode === "dip to color" && layout.cutShifted(cut);
    const start = dip ? time : time - layout.window.seconds;
    const progress = (Number(playhead) - start) / layout.window.seconds;
    if (!(progress >= 0 && progress < 1)) continue;
    return {
      cut: { ...cut, time }, effect, progress, start, window: layout.window,
    };
  }
  return null;
}

// The export uses Python's round(), which breaks a tie toward the even
// number: at 25 fps its half second is 12 frames, not 13. The monitor asks
// for the same count, so the two transitions cannot have different lengths.
function roundHalfEven(value) {
  const floor = Math.floor(value);
  const fraction = value - floor;
  if (Math.abs(fraction - 0.5) < 1e-9) {
    return floor % 2 === 0 ? floor : floor + 1;
  }
  return Math.round(value);
}

// The export reads the fps widget first, so the preview does too: changing
// the frame rate cannot leave it morphing a different number of frames. The
// project's own fps is the fallback when the node is not available.
function monitorFrameRate(project, node) {
  const value = node ? Number(widget(node, "fps")?.value ?? NaN) : NaN;
  if (Number.isFinite(value) && value >= 1) {
    return Math.max(1, Math.trunc(value));
  }
  return Math.max(1, Math.trunc(Number(project?.fps) || 24));
}

// The export holds the first outgoing tail frame and the last incoming head
// frame. The outgoing handle sits one overlap before the cut; the incoming
// handle is the last frame of that overlap after it, so it sits one frame
// earlier. The overlap and its frame count both come from the export's own
// `_morph_transition_frames`, with the frame rate read its way (int(fps)).
function monitorMorphHandles(project, cut, node, timeline = null) {
  const layout = timeline || timelineLayout(project, node);
  const window = layout.window;
  const time = layout.cutTime(cut);
  const shifted = layout.cutShifted(cut);
  return {
    fps: window.fps,
    frames: window.frames,
    leftTime: round3(time - window.seconds),
    // The first cut keeps the authored preview window. A later cut's export
    // transition ends one frame before the cut, so its last consumed head
    // frame is not the first frame of the incoming clip's body.
    rightTime: round3(shifted
      ? time - 1 / window.fps : time + window.seconds - 1 / window.fps),
  };
}

function monitorMorphKey(cut, info) {
  return [
    cut.left?.id, cut.left?.hash, cut.left?.segment,
    cut.left?.start, cut.left?.end, cut.left?.duration,
    cut.left?.source_duration, cut.left?.trim_in, cut.left?.trim_out,
    cut.right?.id, cut.right?.hash, cut.right?.segment,
    cut.right?.start, cut.right?.end, cut.right?.duration,
    cut.right?.source_duration, cut.right?.trim_in, cut.right?.trim_out,
    info?.fps, info?.leftTime, info?.rightTime, info?.frames,
    // A grade or opacity edit does not re-render a clip, so it has to make
    // a new key of its own or the preview keeps the old graded frames.
    JSON.stringify([
      shotColorFx(cut.left?.color_fx), shotOpacity(cut.left),
      shotEffects(cut.left?.effects),
      shotColorFx(cut.right?.color_fx), shotOpacity(cut.right),
      shotEffects(cut.right?.effects),
    ]),
  ].map((part) => String(part ?? "")).join("\u0000");
}

// The request names the two handles in their clips' own source seconds, so a
// trimmed or extended clip hands the node the frames the export holds. Color
// FX and opacity travel with each handle because the export grades each clip
// before it morphs the pair.
function monitorMorphPayload(cut, info, project = null, node = null, timeline = null) {
  // A later cut reads its handles in the export's shortened time. The node
  // gets the source seconds of those pictures, not the authored ones.
  const layout = project ? (timeline || timelineLayout(project, node)) : null;
  const shifted = Boolean(layout?.cutShifted(cut));
  const sourceTime = (shot, seconds) => (shifted
    ? exportShotSourceTime(project, shot, seconds, node, layout)
    : shotSourceTime(shot, seconds));
  const previewHeight = monitorPreviewHeight(node);
  return JSON.stringify({
    frames: info.frames,
    ...(previewHeight > 0 ? { monitor_preview_height: previewHeight } : {}),
    left: {
      file: String(cut.left?.segment || ""),
      source_time: sourceTime(cut.left, info.leftTime),
      color_fx: shotColorFx(cut.left?.color_fx),
      effects: shotEffects(cut.left?.effects),
      opacity: shotOpacity(cut.left),
    },
    right: {
      file: String(cut.right?.segment || ""),
      source_time: sourceTime(cut.right, info.rightTime),
      color_fx: shotColorFx(cut.right?.color_fx),
      effects: shotEffects(cut.right?.effects),
      opacity: shotOpacity(cut.right),
    },
  });
}

// The export emits morph frame i over the interval [i / count,
// (i + 1) / count), so this picks the same frame at any playhead progress.
function monitorMorphFrameIndex(progress, count) {
  const total = Math.max(1, Math.trunc(Number(count) || 1));
  const value = clamp(Number(progress) || 0, 0, 1);
  return Math.min(total - 1, Math.floor(value * total));
}

function monitorMorphNotice(cut, morph) {
  const pair = `${cut.left?.label || cut.left?.id || "?"} → ${cut.right?.label || cut.right?.id || "?"}`;
  if (morph?.status === "ready" && !morph.approximation) {
    return { text: `Morph cut · ${pair}`, note: "" };
  }
  if (morph?.status === "ready" || morph?.status === "failed") {
    const reason = String(
      morph?.reason
      || (morph?.status === "failed" ? "preview unavailable" : "no optical flow")
    ).trim();
    return {
      text: `Morph cut (approximate — ${reason}) · ${pair}`,
      note: "morph-approximate",
    };
  }
  return {
    text: `Morph cut · preparing optical flow · ${pair}`,
    note: "morph-preparing",
  };
}

function hideMonitorMorph(node) {
  const state = node?._h3t;
  const holder = state?.screenMorph;
  if (holder) holder.dataset.open = "0";
  // The raw clip is back on screen, so its own effect layers return.
  if (state?.project) {
    applyMonitorShotEffects(state, shotAtTime(node, Number(state.project.playhead) || 0));
  }
}

const MORPH_PREVIEW_CACHE_LIMIT = 8;
const MORPH_PREVIEW_RETRY_MS = 30000;

function cacheMonitorMorph(state, key, entry) {
  state.morphCache.delete(key);
  state.morphCache.set(key, entry);
  while (state.morphCache.size > MORPH_PREVIEW_CACHE_LIMIT) {
    const oldest = state.morphCache.keys().next().value;
    if (oldest === key) break;
    state.morphCache.delete(oldest);
  }
}

function buildMonitorMorphOverlay(node) {
  const state = node?._h3t;
  const holder = state?.screenMorph;
  if (!holder) return;
  holder.textContent = "";
  holder.dataset.open = "0";
  state.morphImages = [];
  const morph = state.morph;
  const frames = morph?.status === "ready" ? (morph.frames || []) : [];
  if (!frames.length) return;
  if (typeof document === "undefined" || typeof document.createElement !== "function") return;
  for (const url of frames) {
    const image = document.createElement("img");
    image.src = url;
    image.alt = "";
    image.draggable = false;
    if (typeof holder.append === "function") holder.append(image);
    else if (typeof holder.appendChild === "function") holder.appendChild(image);
    state.morphImages.push(image);
  }
}

function paintMonitorMorph(node, progress) {
  const state = node?._h3t;
  const holder = state?.screenMorph;
  const images = state?.morphImages || [];
  if (!holder || !images.length) {
    if (holder) holder.dataset.open = "0";
    return;
  }
  holder.dataset.open = "1";
  const index = monitorMorphFrameIndex(progress, images.length);
  images.forEach((image, position) => {
    image.dataset.on = position === index ? "1" : "0";
    image.style.display = position === index ? "block" : "none";
  });
}

// Ask the node for the export's morph frames once per cut and clip version;
// the monitor shows them from the cache when the playhead comes back.
async function requestMonitorMorph(node, cut, info, key) {
  const state = node?._h3t;
  if (!state || !cut) return;
  const loading = state.morphLoading || (state.morphLoading = new Set());
  if (loading.has(key)) return;
  if (state.morphCache.has(key)) return;
  loading.add(key);
  // The route answers when its frames are ready. Leave the frontend's
  // 60-second timeout off: a timeout would abort the request while the server
  // still writes the response, and Windows logs that as a connection reset.
  let entry;
  try {
    if (typeof api?.fetchApi !== "function") {
      throw new Error("the browser API is unavailable");
    }
    const response = await api.fetchApi("/film_auteur_studio/morph_preview", {
      method: "POST",
      timeoutMs: null,
      headers: { "Content-Type": "application/json" },
      body: monitorMorphPayload(cut, info, state.project, node),
    });
    if (!response?.ok) {
      throw new Error(`morph preview failed (${response?.status || "unknown"})`);
    }
    const data = await readJson(response);
    const frames = Array.isArray(data?.frames)
      ? data.frames.filter((frame) => /^data:image\/(?:jpeg|png);base64,/.test(String(frame || "")))
      : [];
    if (!frames.length) throw new Error("morph preview returned no frames");
    entry = {
      status: "ready",
      frames,
      approximation: Boolean(data.approximation),
      reason: String(data.reason || ""),
    };
  } catch (error) {
    console.warn("[FilmAuteurStudio] morph preview unavailable:", error);
    entry = {
      status: "failed", reason: "preview unavailable", failedAt: Date.now(),
    };
  } finally {
    loading.delete(key);
  }
  if (node._h3t !== state) return;
  cacheMonitorMorph(state, key, entry);
  if (state.morph?.key !== key) return;
  state.morph = { key, ...entry };
  buildMonitorMorphOverlay(node);
  applyMonitorTransition(node);
}

function ensureMonitorMorph(node, cut) {
  const state = node?._h3t;
  if (!state?.project || !cut) return;
  if (!String(cut.left?.segment || "") || !String(cut.right?.segment || "")) return;
  const info = monitorMorphHandles(state.project, cut, node);
  const key = monitorMorphKey(cut, info);
  if (state.morphCache.has(key)) return;
  void requestMonitorMorph(node, cut, info, key);
}

// Optical flow on two handles plus every frame can take a second on a busy
// machine, so the request starts well before the transition needs it.
const MORPH_PREVIEW_WARM_SECONDS = 2.0;

// Start the request before the transition begins, so its first playback is
// the export's frames instead of a hold while the flow is prepared.
function warmMonitorMorph(node) {
  const state = node?._h3t;
  const project = state?.project;
  if (!project) return;
  const playhead = Number(project.playhead) || 0;
  const layout = timelineLayout(project, node);
  for (const cut of layout.authoredCuts) {
    const time = layout.cutTime(cut);
    if (time < playhead - 0.0005) continue;
    if (time - playhead > MORPH_PREVIEW_WARM_SECONDS) break;
    if (transitionForCut(project, cut.left?.id, cut.right?.id)?.mode !== "morph cut") continue;
    ensureMonitorMorph(node, cut);
    break;
  }
}

function freezeMonitorHandles(node, cut) {
  const state = node?._h3t;
  if (!state?.project) return null;
  const first = monitorVideoFor(state, cut.left);
  if (!first) return null;
  // `monitorVideoFor` puts a clip in the inactive slot. Mark the outgoing
  // handle as the picture on screen before the incoming clip is resolved,
  // so the two handles cannot land in the same video element.
  for (const video of state.screenVideos || []) {
    video.dataset.on = video === first ? "1" : "0";
  }
  const second = monitorVideoFor(state, cut.right);
  if (!second) return null;
  const layout = timelineLayout(state.project, node);
  const info = monitorMorphHandles(state.project, cut, node, layout);
  // A later cut's handles are on the export's shortened timeline. Read
  // both through the same source-time path the payload uses, so the frozen
  // frame and the frame sent to the node cannot disagree; this also keeps
  // the incoming handle on its last consumed head frame, before the body.
  const shifted = layout.cutShifted(cut);
  const sourceAt = (shot, seconds) => (shifted
    ? exportShotSourceTime(state.project, shot, seconds, node, layout)
    : shotSourceTime(shot, seconds));
  const firstTarget = sourceAt(cut.left, info.leftTime);
  const secondTarget = sourceAt(cut.right, info.rightTime);
  for (const [video, target] of [[first, firstTarget], [second, secondTarget]]) {
    video.dataset.seek = String(target);
    video.dataset.on = "1";
    video.muted = true;
    if (video.readyState >= 1
        && Math.abs((Number(video.currentTime) || 0) - target) > 0.02) {
      try { video.currentTime = target; } catch (error) { /* metadata seek */ }
    }
    if (!video.paused) video.pause();
  }
  return { first, second, info };
}

function applyMonitorTransition(node) {
  const state = node?._h3t;
  if (!state?.project) return false;
  const found = monitorEffectAt(state.project, state.project.playhead, node);
  if (!found) {
    hideMonitorMorph(node);
    // Leaving a morph restores the clip wash `applyMonitorFx` may have
    // skipped while the overlay was up.
    applyMonitorTint(node, shotAtTime(node, state.project.playhead), true);
    return false;
  }
  const { cut, effect, progress } = found;
  if (effect.mode === "morph cut") {
    if (needsTransitionWarning(state.project)) {
      // A composite export hard-cuts instead of morphing, so the monitor
      // must not audition a morph the film will not contain.
      hideMonitorMorph(node);
      applyMonitorTint(node, shotAtTime(node, state.project.playhead), true);
      state.screenTag.dataset.note = "hard-cut-on-export";
      state.screenTag.textContent =
        `Morph cut · hard cut on export (multi-track) · ${cut.left.label} → ${cut.right.label}`;
      state.screenTag.title = state.screenTag.textContent;
      return true;
    }
    const frozen = freezeMonitorHandles(node, cut);
    if (!frozen) {
      hideMonitorMorph(node);
      applyMonitorTint(node, shotAtTime(node, state.project.playhead), true);
      return false;
    }
    const key = monitorMorphKey(cut, frozen.info);
    if (state.morph?.key !== key) {
      hideMonitorMorph(node);
      let cached = state.morphCache?.get(key);
      // A transient failure is retried after a pause; a permanent one would
      // otherwise approximate this cut until its key changes.
      if (cached?.status === "failed"
          && Date.now() - Number(cached.failedAt || 0) > MORPH_PREVIEW_RETRY_MS) {
        state.morphCache.delete(key);
        cached = undefined;
      }
      state.morph = cached ? { key, ...cached } : { key, status: "loading" };
      buildMonitorMorphOverlay(node);
      if (!cached) ensureMonitorMorph(node, cut);
    } else if (state.morph?.status === "failed"
        && Date.now() - Number(state.morph.failedAt || 0) > MORPH_PREVIEW_RETRY_MS) {
      // Staying on the same failed cut still retries after a pause; the user
      // does not have to leave the transition for it to recover.
      state.morphCache?.delete(key);
      state.morph = { key, status: "loading" };
      hideMonitorMorph(node);
      buildMonitorMorphOverlay(node);
      ensureMonitorMorph(node, cut);
    }
    const notice = monitorMorphNotice(cut, state.morph);
    state.screenTag.dataset.note = notice.note;
    state.screenTag.textContent = notice.text;
    state.screenTag.title = notice.text;
    if (state.morph?.status === "ready") {
      // The frame series is the export's morph; the frozen handles stay
      // underneath so the next cut still starts from the right pictures.
      frozen.first.style.opacity = "0";
      frozen.second.style.opacity = "0";
      paintMonitorMorph(node, progress);
      // The server frames carry the clips' own tint; only the adjustment
      // layer's wash belongs on top of them.
      applyMonitorTint(node, shotAtTime(node, state.project.playhead), false);
      // They carry the clips' effects too, so the monitor's layers step aside
      // here even when the frames arrived without another monitor tick.
      applyMonitorShotEffects(state, shotAtTime(node, state.project.playhead));
    } else {
      hideMonitorMorph(node);
      applyMonitorTint(node, shotAtTime(node, state.project.playhead), true);
      if (state.morph?.status === "failed") {
        // No flow from the node: the same frozen handles are blended and
        // the tag says it is an approximation, not the exported morph.
        frozen.first.style.opacity = String(1 - progress);
        frozen.second.style.opacity = String(progress);
      } else {
        // The outgoing handle is the first morph frame; hold it while the
        // export frames load instead of showing another transition.
        frozen.first.style.opacity = "1";
        frozen.second.style.opacity = "0";
      }
    }
    return true;
  }
  hideMonitorMorph(node);
  if (!state.playing) return false;
  const first = monitorVideoFor(state, cut.left);
  const second = monitorVideoFor(state, cut.right);
  if (!first || !second) return false;
  const dip = effect.mode === "dip to color";
  // Freeze the handles the transition consumes: the first outgoing tail
  // frame and the last incoming head frame. The export morphs these same
  // pictures with optical flow; the browser preview shows their frozen
  // cross-blend instead of running one clip over the other.
  const layout = timelineLayout(state.project, node);
  const shifted = layout.cutShifted(cut);
  const dipShifted = dip && shifted;
  const firstTime = dipShifted
    ? cut.time : cut.time - found.window.seconds;
  // A later dissolve consumes its incoming head, which now ends at the
  // shortened cut. Freeze that cut frame instead of a window after it; a
  // first-cut dissolve still keeps its authored incoming head.
  const secondTime = shifted
    ? cut.time : cut.time + found.window.seconds;
  const firstTarget = shifted
    ? monitorSourceTime(state.project, cut.left, firstTime, node, layout)
    : shotSourceTime(cut.left, firstTime);
  const secondTarget = shifted
    ? monitorSourceTime(state.project, cut.right, secondTime, node, layout)
    : shotSourceTime(cut.right, secondTime);
  for (const [video, target] of [[first, firstTarget], [second, secondTarget]]) {
    video.dataset.seek = String(target);
    video.dataset.on = "1";
    video.muted = true;
    if (video.readyState >= 1
        && Math.abs((Number(video.currentTime) || 0) - target) > 0.02) {
      try { video.currentTime = target; } catch (error) { /* metadata seek */ }
    }
    if (!video.paused) video.pause();
  }
  if (dip) {
    const fade = Math.min(1, Math.max(0, 2 * progress));
    first.style.opacity = String(Math.max(0, 1 - fade));
    second.style.opacity = String(Math.max(0, fade - 1));
    if (state.screenTint) {
      state.screenTint.style.background = /^#[0-9a-f]{6}$/i.test(
        String(state.project.dip_color || ""),
      ) ? String(state.project.dip_color) : "#b9b9c9";
      state.screenTint.style.opacity = String(1 - Math.abs(2 * progress - 1));
    }
  } else {
    first.style.opacity = String(1 - progress);
    second.style.opacity = String(progress);
    if (state.screenTint) state.screenTint.style.opacity = "0";
  }
  // A morph's note and title belong to the morph; a crossfade or dip must
  // clear them or the tag keeps claiming an approximation.
  state.screenTag.dataset.note = "";
  state.screenTag.title = "";
  state.screenTag.textContent = `${effect.mode} · ${cut.left.label} → ${cut.right.label}`;
  return true;
}

function updateMonitor(node) {
  const state = node._h3t;
  if (!state?.screen) return;
  const playhead = state.project?.playhead || 0;
  const shot = shotAtTime(node, playhead);
  const emptySpace = !shot && gapsForShots(state.project?.shots || [])
    .find((gap) => playhead >= gap.start && playhead < gap.end);
  const media = monitorMediaUrl(shot);
  const available = Boolean(media);
  const video = available ? monitorVideoFor(state, shot) : null;
  // The export's effect transition consumes the incoming head, so a monitor
  // playhead after the cut samples the same later source time the export does.
  const target = video ? monitorSourceTime(state.project, shot, playhead, node) : 0;
  if (video) {
    video.dataset.seek = String(target);
    const drift = Math.abs((Number(video.currentTime) || 0) - target);
    // The playhead is the authority, but during playback the element runs at its
    // own rate and only a real drift is corrected, so the picture is not
    // re-seeked on every frame.
    if (video.readyState >= 1 && drift > (state.playing ? 0.3 : 0.02)) {
      try { video.currentTime = target; } catch (error) { /* the seek lands on metadata */ }
    }
    if (state.playing) {
      if (video.paused) video.play().catch(() => {});
      warmMonitorCut(node, shot);
    } else if (!video.paused) {
      video.pause();
    }
  }
  // A detached audio clip plays at its own timeline position even when the
  // picture under the playhead is another clip, a gap, or nothing at all.
  const audioShot = audioShotAtTime(node, playhead)
    || (shot && shotAudioLinked(shot) && !shotAudioDeleted(shot) ? shot : null);
  const detachedAudio = Boolean(audioShot && !shotAudioLinked(audioShot));
  const otherAudio = Boolean(audioShot && audioShot !== shot && !detachedAudio);
  const audioTarget = detachedAudio
    ? detachedAudioSourceTime(audioShot, playhead)
    : otherAudio
      ? shotSourceTime(audioShot, playhead)
      : target;
  const audioTrack = audioShot ? shotAudioTrack(audioShot, state.project) : -1;
  const audioMuted = audioTrack >= 0 && audioTrackMuted(state.project, audioTrack);
  const useWav = detachedAudio || otherAudio
    ? true
    : monitorAudioSource(video, audioShot || shot, Boolean(state.playing)) === "wav";
  syncMonitorAudio(node, audioShot, audioTarget, useWav, Boolean(audioMuted));
  for (const item of state.screenVideos || []) {
    const active = item === video;
    item.dataset.on = active ? "1" : "0";
    // The clip on screen is the only one heard. It starts muted, so the browser
    // lets the element play, and is unmuted once it is the picture; the element
    // warming the next cut stays silent. Detached audio or a muted track keeps
    // the picture element silent.
    const videoAudioMuted = !audioShot || audioShot !== shot || detachedAudio || audioMuted;
    item.muted = !(active && state.playing) || useWav || videoAudioMuted;
    applyMonitorVolume(state, item, active && !useWav && !videoAudioMuted ? shotVolume(shot) : 0);
    if (!active && !item.paused) item.pause();
  }
  applyMonitorFx(node, shot);
  warmMonitorMorph(node);
  const previewed = applyMonitorTransition(node);
  if (!previewed) {
    state.screenTag.dataset.note = "";
    state.screenTag.title = "";
    state.screenTag.textContent = shot ? `${shot.label} · ${shot.status || "placeholder"}` : "";
  }
  state.transportShot.textContent = shot ? `${shot.label} · ${Number(shot.duration || 0).toFixed(2)}s` : "—";
  if (shot && !available) {
    state.screenEmptyTitle.textContent = shot.label;
    state.screenEmptyText.textContent = "Not rendered yet";
    state.screenEmpty.style.display = "";
  } else {
    // Empty space is not a missing shot: the export fills it with black.
    state.screenEmptyTitle.textContent = emptySpace ? "Empty space" : "No rendered shot";
    state.screenEmptyText.textContent = emptySpace
      ? "Black and silence in the export"
      : "Queue the film to fill the timeline";
    state.screenEmpty.style.display = available ? "none" : "";
  }
}

function renderAll(node) {
  const state = node._h3t;
  if (!state) return;
  if (!state.project) rebuildProject(node, true);
  state.selected = state.project?.selected || state.selected;
  reconcileSelectionState(state);
  updateHeader(node);
  updateMonitor(node);
  renderInspector(node);
  renderTabs(node);
  renderShotsPane(node);
  renderReferences(node);
  syncWritePane(node);
  drawTimeline(node);
  if (state.fitOnRender) {
    state.fitOnRender = false;
    fitTimelineAfterLayout(node);
  }
}

function scheduleDraw(node) {
  const state = node._h3t;
  if (state.drawHandle) cancelAnimationFrame(state.drawHandle);
  state.drawHandle = requestAnimationFrame(() => {
    state.drawHandle = null;
    drawTimeline(node);
  });
}

// ---------------------------------------------------------------------------
// Tabs.

// The settings group is the tab toolbar and every pane below it. Collapsing it
// hands that height to the monitor, so the timeline still ends at the node's
// bottom edge while the picture fills everything above it.
function renderTabs(node) {
  const state = node._h3t;
  // A project saved under the old toggle, or a view switch that left a pane id
  // behind, must never leave the Settings view with nothing to show.
  if (VIEW_PANES.includes(state.tab) ? state.view === "settings" : !SETTINGS_TABS.has(state.tab)) {
    state.tab = "models";
  }
  for (const button of state.tabButtons) {
    const active = button.dataset.tab === state.tab ? "1" : "0";
    button.dataset.active = active;
    const wrap = button.closest?.(".h3t-tab-wrap");
    if (wrap) wrap.dataset.active = active;
  }
  for (const pane of state.panes) {
    pane.style.display = pane.dataset.tab === state.tab ? "" : "none";
  }
  if (state.tab === "shots") renderShotsPane(node);
  if (state.tab === "blocking") void renderBlocking(node);
  if (state.tab === "references" || state.tab === "storyboards") renderReferences(node);
  // Ollama models come and go outside ComfyUI, so the picker is asked for a
  // fresh list every time Models is opened, not only when the panes are built.
  if (state.tab === "models" && state.view === "settings") {
    setTimeout(() => void refreshTextModelChoices(node), 0);
  }
}

function selectAdjustment(node, id) {
  const state = node._h3t;
  if (!state?.project) return;
  if (!projectAdjustments(state.project).some((entry) => entry.id === id)) return;
  state.selected = id;
  state.selectedKind = "adjustment";
  state.selection = [{ id, kind: "adjustment" }];
  state.project.selected = id;
  writeProject(node);
  renderAll(node);
}

// An unlinked audio clip uses its own timeline span, so hit-testing and drawing
// follow the stretched or moved audio instead of the video slot.
function audioClipAt(node, x, y) {
  const project = node?._h3t?.project;
  const lane = audioLaneAtY(project, y);
  if (lane < 0) return null;
  return (project?.shots || [])
    .filter((shot) => shot && !shot.covered_by && !shotAudioDeleted(shot))
    .filter((shot) => shotAudioTrack(shot, project) === lane)
    .sort((left, right) => shotAudioSpan(left).start - shotAudioSpan(right).start)
    .find((shot) => {
      const span = shotAudioSpan(shot);
      const left = xForTime(node, span.start);
      const right = xForTime(node, span.end);
      return x >= left && x <= Math.max(left + 3, right);
    }) || null;
}

function audioShotAt(node, x, y) {
  return audioClipAt(node, x, y);
}

function audioShotAtTime(node, seconds) {
  const project = node?._h3t?.project;
  const plays = (shot) => {
    if (!shot || shot.covered_by || shotAudioDeleted(shot)) return false;
    const span = shotAudioSpan(shot);
    return seconds >= span.start && seconds < span.end;
  };
  // Prefer an independent audio clip when it sits at the playhead. A linked
  // clip's sound is already owned by the video clip under the playhead.
  const unlinked = (project?.shots || []).filter((shot) => (
    shot && !shotAudioLinked(shot) && plays(shot)
  ));
  if (unlinked.length) return unlinked[unlinked.length - 1];
  // Linked clips follow their shot, but hiding the video track must not mute
  // their sound, so linked audio is matched without the hidden-track filter.
  const linked = (project?.shots || []).filter((shot) => (
    shot && !shot.covered_by && shotAudioLinked(shot) && plays(shot)
  ));
  return linked.length ? linked[linked.length - 1] : null;
}

function adjustmentSpanAt(node, x, y) {
  if (y < ADJUST_LANE_TOP || y > ADJUST_LANE_TOP + ADJUST_LANE_H) return null;
  return projectAdjustments(node._h3t?.project).find((entry) => {
    const left = xForTime(node, entry.start);
    const right = xForTime(node, entry.end);
    return x >= left && x <= Math.max(left + 3, right);
  }) || null;
}

function selectedTimelineShot(node) {
  const state = node._h3t;
  return (state?.project?.shots || [])
    .find((shot) => shot.id === state.selected) || null;
}

// The scissors: cut whichever clip is under the playhead, whether or not it
// was selected. The server keeps the clip's rendered frames and only changes the
// trims of the two halves, so cutting never renders a shot again; the split is
// queued like any other timeline action so the project file and the Timeline
// receive the two clips.
function splitShotAtPlayhead(node) {
  const state = node._h3t;
  const project = state?.project;
  const shot = shotAtPlayhead(node);
  if (!project || !shot) {
    if (state?.renderStatus) {
      state.renderStatus.textContent = "Move the playhead inside a clip to cut it.";
    }
    return;
  }
  const duration = Math.max(0, Number(shot.duration) || 0);
  const at = (Number(project.playhead) || 0) - (Number(shot.start) || 0);
  if (!(at >= 0.5 && at <= duration - 0.5)) {
    if (state?.renderStatus) {
      state.renderStatus.textContent = "Move the playhead at least 0.5s inside the clip to cut it.";
    }
    return;
  }
  void queueNodeAction(node, "split", `${shot.id}:${at.toFixed(3)}`);
}

// Find cuts: the server scans every rendered clip's own hard cuts and splits
// each one at every point it finds, so a timeline holding several takes becomes
// several shots without finding every cut by hand or selecting one clip first.
// A scene lead covers its hidden members; those rows are not clips on the
// timeline and must not make the global scan count or split anything.
function renderedTimelineClips(project) {
  return (project?.shots || []).filter((shot) => shot?.segment && !shot?.covered_by);
}

function findTimelineCuts(node) {
  const state = node._h3t;
  const clips = renderedTimelineClips(state?.project);
  if (!clips.length) {
    if (state?.renderStatus) {
      state.renderStatus.textContent = "Render at least one clip before finding cuts.";
    }
    return;
  }
  void queueNodeAction(node, "find_cuts", "all");
}

// Kept as the old name for callers that used the selected-clip action; the
// action itself is now the timeline-wide scan above.
function findSelectedShotCuts(node) {
  findTimelineCuts(node);
}

function deleteShot(node, id) {
  const state = node._h3t;
  const project = state?.project;
  const shotId = String(id || "").trim();
  const shots = Array.isArray(project?.shots) ? project.shots : [];
  const target = shots.find((shot) => shot.id === shotId);
  if (!target) return;
  openConfirm(node, {
    title: `Delete ${target.label || target.id}?`,
    body: `This removes ${target.label || target.id} from the timeline and Shot List.`
      + " The screenplay still lists it, so Re-plan restores it as a placeholder."
      + " This cannot be undone.",
    confirmLabel: "Delete shot",
    onConfirm: () => removeShot(node, shotId),
  });
}

function removeShot(node, id) {
  const state = node._h3t;
  const project = state?.project;
  const shotId = String(id || "").trim();
  const shots = Array.isArray(project?.shots) ? project.shots : [];
  const target = shots.find((shot) => shot.id === shotId);
  if (!target) {
    closeConfirm(node);
    return;
  }
  closeConfirm(node);
  stopPlayback(node, false);
  project.shots = shots.filter((shot) => shot.id !== shotId);
  project.order = (Array.isArray(project.order) ? project.order : [])
    .filter((entry) => entry !== shotId);
  project.deleted_shots = [...new Set([
    ...(Array.isArray(project.deleted_shots) ? project.deleted_shots : []),
    shotId,
  ])];
  if (Array.isArray(state.selection)) {
    state.selection = state.selection.filter((entry) => entry.id !== shotId);
    reconcileSelectionState(state);
  } else if (state.selected === shotId) {
    state.selected = null;
  }
  project.selected = state.selected;
  if (Array.isArray(state.missingSegments)) {
    state.missingSegments = state.missingSegments.filter((entry) => entry !== shotId);
  }
  orderShotsByTimeline(project);
  project.duration = timelineShotsDuration(project.shots);
  project.playhead = round3(clamp(
    Number(project.playhead) || 0, 0, project.duration,
  ));
  writeProject(node);
  renderAll(node);
}

// Unlink keeps the audio clip where it is and gives it its own timing and edge
// trim fields. The video keeps the original fields, so either side can now be
// moved, stretched or deleted without changing the other.
function unlinkShotAudio(node, id, kind = "video") {
  const state = node?._h3t;
  const shot = projectShotById(state?.project, id);
  if (!shot || !shotAudioLinked(shot)) return false;
  const span = shotAudioSpan(shot);
  shot.audio_unlinked = true;
  shot.audio_start = span.start;
  shot.audio_duration = span.duration;
  shot.audio_end = span.end;
  for (const field of ["trim_in", "trim_out", "extend_head", "extend_tail"]) {
    if (shot[field] != null) shot[`audio_${field}`] = shot[field];
    else delete shot[`audio_${field}`];
  }
  const targetKind = kind === "audio" ? "audio" : "video";
  const entries = selectionEntries(state).filter((entry) => entry.id !== shot.id);
  entries.push({ id: shot.id, kind: targetKind });
  state.selection = entries;
  state.selected = shot.id;
  state.selectedKind = targetKind;
  state.project.selected = shot.id;
  writeProject(node);
  renderAll(node);
  return true;
}

function linkShotAudioState(shot) {
  if (!shot || shotAudioLinked(shot)) return false;
  if (shotVideoDeleted(shot) || shotAudioDeleted(shot)) return false;
  delete shot.audio_unlinked;
  for (const field of [
    "audio_start", "audio_duration", "audio_end",
    "audio_trim_in", "audio_trim_out", "audio_extend_head", "audio_extend_tail",
  ]) delete shot[field];
  return true;
}

function linkShotAudio(node, id) {
  const state = node?._h3t;
  const shot = projectShotById(state?.project, id);
  if (!shot || !linkShotAudioState(shot)) return false;
  const entries = selectionEntries(state).filter((entry) => entry.id !== shot.id);
  entries.push({ id: shot.id, kind: "linked" });
  state.selection = entries;
  state.selected = shot.id;
  state.selectedKind = "linked";
  state.project.selected = shot.id;
  writeProject(node);
  renderAll(node);
  return true;
}

function linkSelectedShotPairs(node) {
  const state = node?._h3t;
  if (!state?.project) return 0;
  const entries = selectionEntries(state);
  const selectedSides = new Set(entries.map((entry) => `${entry.id}:${entry.kind}`));
  const pairs = (state.project.shots || []).filter((shot) => (
    shot && !shotAudioLinked(shot)
    && !shotVideoDeleted(shot) && !shotAudioDeleted(shot)
    && selectedSides.has(`${shot.id}:video`)
    && selectedSides.has(`${shot.id}:audio`)
  ));
  if (!pairs.length) return 0;
  const linkedIds = new Set(pairs.map((shot) => shot.id));
  let changed = 0;
  for (const shot of pairs) if (linkShotAudioState(shot)) changed += 1;
  if (!changed) return 0;
  const kept = entries.filter((entry) => !linkedIds.has(entry.id));
  for (const shot of pairs) kept.push({ id: shot.id, kind: "linked" });
  state.selection = kept;
  reconcileSelectionState(state);
  writeProject(node);
  renderAll(node);
  return changed;
}

function confirmDeleteClipSide(node, id, kind) {
  const shot = projectShotById(node?._h3t?.project, id);
  if (!shot) return;
  if (shotAudioLinked(shot)) {
    deleteShot(node, id);
    return;
  }
  const side = kind === "audio" ? "audio" : "video";
  const other = side === "audio" ? "video" : "audio";
  const otherDeleted = side === "audio" ? shotVideoDeleted(shot) : shotAudioDeleted(shot);
  if (otherDeleted) {
    deleteShot(node, id);
    return;
  }
  const name = shot.label || shot.id;
  openConfirm(node, {
    title: `Delete ${side} clip ${name}?`,
    body: `This removes the ${side} clip from the timeline. Its ${other} clip stays. This cannot be undone.`,
    confirmLabel: side === "audio" ? "Delete audio" : "Delete video",
    onConfirm: () => removeClipSide(node, id, side),
  });
}

function removeClipSide(node, id, kind) {
  const state = node?._h3t;
  const project = state?.project;
  const shot = projectShotById(project, id);
  if (!shot) {
    closeConfirm(node);
    return;
  }
  closeConfirm(node);
  stopPlayback(node, false);
  if (kind === "audio") shot.audio_deleted = true;
  else shot.video_deleted = true;
  if (shotVideoDeleted(shot) && shotAudioDeleted(shot)) {
    removeShot(node, id);
    return;
  }
  state.selection = selectionEntries(state).filter((entry) => (
    !(entry.id === shot.id && entry.kind === kind)
  ));
  reconcileSelectionState(state);
  project.duration = timelineShotsDuration(project.shots || []);
  project.playhead = round3(clamp(
    Number(project.playhead) || 0, 0, project.duration || 0,
  ));
  writeProject(node);
  renderAll(node);
}

function deleteSelectedClip(node, shot) {
  if (!shot) return;
  if (shotAudioLinked(shot)) {
    deleteShot(node, shot.id);
    return;
  }
  const entries = selectionEntries(node._h3t).filter((entry) => entry.id === shot.id);
  const chosen = entries.find((entry) => entry.kind === node._h3t.selectedKind && (
    entry.kind === "video" || entry.kind === "audio"
  )) || entries[0];
  confirmDeleteClipSide(node, shot.id, chosen?.kind === "audio" ? "audio" : "video");
}

function selectShot(node, id, seek, kind = "video") {
  const state = node._h3t;
  const shot = (state.project?.shots || []).find((item) => item.id === id);
  if (!shot) return;
  const entry = clipSelectionEntry(shot, kind);
  state.selection = [entry];
  state.selected = id;
  state.selectedKind = entry.kind;
  state.project.selected = id;
  if (seek) state.project.playhead = round3(Number(shot.start) || 0);
  writeProject(node);
  renderAll(node);
}

// ---------------------------------------------------------------------------
// References.

// The Blocking tab: one bin per shot, like the Storyboards grid. A bin previews
// that shot's previz and clicking it opens the setup, where the 3D editor and
// its controls live. The editor module is loaded once per node and saves back
// onto the shot it was opened for.
function blockingShotPrompt(shot) {
  return [
    shot?.heading, shot?.description, shot?.action,
    shot?.start_state, shot?.end_state, shot?.camera,
  ].map((part) => String(part || "").trim().replace(/\.$/, ""))
    .filter(Boolean).join(". ");
}

function blockingShotLabel(shot) {
  return String(shot?.label || shot?.id || "Shot").trim() || "Shot";
}

// The writer's <Subject N> map, stored on the project's write record. The
// Blocking routes rebuild a scene from the shot text, so the map travels with
// the request or a shot without definitions loses its resolved cast.
function projectSubjectLabels(node) {
  const stored = node?._h3t?.project?.write?.subject_labels;
  return stored && typeof stored === "object" ? stored : {};
}

// The project's own cast, props and places, in the shape the Blocking routes
// read: names and aliases only, so a rebuild without definitions still knows
// which names are people and which are not. A location also carries its
// environment pack fields, so the built scene draws its 360 panorama behind
// the cast and samples the matching depth map.
const LOCATION_BLOCKING_FIELDS = [
  "time_of_day", "scene_time", "env_pano_file", "env_pano_yaw",
  "env_pano_level", "env_depth_file", "image_file", "room_view_file",
];
function projectBlockingAssets(node) {
  const assets = node?._h3t?.project?.assets;
  const source = assets && typeof assets === "object" ? assets : {};
  const picked = {};
  for (const key of ["character_list", "prop_list", "location_list"]) {
    const entries = Array.isArray(source[key]) ? source[key] : [];
    picked[key] = entries.map((entry) => {
      const out = {
        name: String(entry?.name || entry?.legacy_name || ""),
        aliases: Array.isArray(entry?.aliases) ? entry.aliases : [],
        // A prop's written description decides its stand-in before its name
        // does, so it travels with the cast: "Amber Fungus Shelf" is a fungus
        // cluster, not furniture.
        description: String(entry?.description || ""),
      };
      if (key === "location_list") {
        for (const field of LOCATION_BLOCKING_FIELDS) {
          if (entry?.[field] !== undefined && entry?.[field] !== null) {
            out[field] = entry[field];
          }
        }
      }
      return out;
    });
  }
  // The Assets tab's picker travels too: a Reset or Generate Camera Setups draws the
  // shape the director chose instead of guessing it from the words again.
  const standIns = node?._h3t?.project?.prop_stand_ins;
  if (standIns && typeof standIns === "object") {
    picked.prop_stand_ins = { ...standIns };
  }
  return picked;
}

// Every stand-in the Assets tab offers for a prop, with the shape the Python
// prop lexicon stages for it. The Blocking page applies these primitives,
// sizes and colours when a pick changes, so the object redraws without a
// rebuild. A test compares this table with nodes_previz.py, so the two sides
// always name and draw the same shapes.
const PROP_STAND_IN_SHAPES = {
  Vehicle: { kind: "box", scale: [1.9, 1.5, 4.4], color: "#ef4444" },
  Bike: { kind: "box", scale: [0.6, 1.05, 1.8], color: "#f97316" },
  Table: { kind: "box", scale: [1.6, 0.75, 0.9], color: "#b45309" },
  Counter: { kind: "box", scale: [2.4, 0.95, 0.7], color: "#b45309" },
  Bench: { kind: "box", scale: [1.7, 0.45, 0.55], color: "#b45309" },
  Altar: { kind: "box", scale: [1.8, 0.95, 0.8], color: "#b45309" },
  Chair: { kind: "box", scale: [0.55, 0.9, 0.55], color: "#d97706" },
  Stool: { kind: "box", scale: [0.45, 0.65, 0.45], color: "#d97706" },
  Sofa: { kind: "box", scale: [2.0, 0.85, 0.9], color: "#d97706" },
  Throne: { kind: "box", scale: [1.0, 1.3, 0.8], color: "#d97706" },
  Bed: { kind: "box", scale: [1.5, 0.6, 2.0], color: "#a78bfa" },
  Tree: { kind: "tree", scale: [1.6, 3.6, 1.6], color: "#22c55e" },
  Fungus: { kind: "dodeca", scale: [1.3, 1.0, 1.3], color: "#f59e0b" },
  Pillar_Lamp: { kind: "cylinder", scale: [0.45, 3.8, 0.45], color: "#fde047" },
  Vessel: { kind: "cylinder", scale: [0.3, 0.5, 0.3], color: "#06b6d4" },
  Cup: { kind: "cylinder", scale: [0.12, 0.14, 0.12], color: "#06b6d4" },
  Structure: { kind: "box", scale: [5.0, 4.0, 2.5], color: "#64748b" },
  Wall: { kind: "box", scale: [4.5, 2.8, 0.4], color: "#64748b" },
  Stone: { kind: "dodeca", scale: [1.2, 0.9, 1.2], color: "#94a3b8" },
  AerialProp: { kind: "cone", scale: [0.8, 0.4, 1.0], color: "#f8fafc" },
  Crate: { kind: "box", scale: [0.8, 0.8, 0.8], color: "#a16207" },
  Shelf: { kind: "box", scale: [1.2, 1.8, 0.35], color: "#92400e" },
  Screen: { kind: "box", scale: [1.2, 0.75, 0.1], color: "#334155" },
  Laptop: { kind: "box", scale: [0.35, 0.22, 0.25], color: "#475569" },
  Book: { kind: "box", scale: [0.22, 0.05, 0.30], color: "#b91c1c" },
  Plate: { kind: "cylinder", scale: [0.28, 0.03, 0.28], color: "#e2e8f0" },
  Bin: { kind: "cylinder", scale: [0.5, 0.9, 0.5], color: "#64748b" },
  Bag: { kind: "box", scale: [0.45, 0.65, 0.3], color: "#7c3aed" },
};
const PROP_STAND_IN_CHOICES = Object.keys(PROP_STAND_IN_SHAPES);

// A prop's blocking stand-in is picked once and saved on the project. The key
// matches the server's `_blocking_name_key`: folded, single-spaced and without
// a leading article, so "The Amber Fungus Shelf" and a label that drops the
// "The" name the same prop.
function propStandInKey(name) {
  return String(name || "")
    .trim()
    .replace(/\s+/g, " ")
    .toLowerCase()
    .replace(/^(?:the|a|an)\s+/, "");
}

function propStandInMap(node) {
  const map = node?._h3t?.project?.prop_stand_ins;
  return map && typeof map === "object" ? map : {};
}

function propStandInFor(node, name) {
  return String(propStandInMap(node)[propStandInKey(name)] || "");
}

function setPropStandIn(node, name, label) {
  const project = node?._h3t?.project;
  const key = propStandInKey(name);
  if (!project || !key) return;
  const map = { ...propStandInMap(node) };
  const choice = String(label || "").trim();
  if (choice) map[key] = choice;
  else delete map[key];
  project.prop_stand_ins = map;
  // The pick belongs to the film, so it saves with the project file and
  // reaches the next plan, Reset or Generate Camera Setups.
  writeProject(node);
  scheduleDraw(node);
}

// The picker under a prop's card. Auto keeps the description-first guess; any
// other value is the shape Blocking draws for that prop from now on.
function buildPropStandIn(node, name) {
  const key = propStandInKey(name);
  if (!key) return null;
  const row = el("div", "h3t-prop-standin");
  const select = el("select", "h3t-prop-standin-select");
  for (const [value, text] of [
    ["", "Auto (from the description)"],
    ...PROP_STAND_IN_CHOICES.map((label) => [label, label.replace(/_/g, " ")]),
  ]) {
    const option = el("option", "", text);
    option.value = value;
    select.appendChild(option);
  }
  select.value = propStandInFor(node, name);
  select.title = (
    `The shape ${name} uses in Blocking. Auto reads the prop's description first, `
    + "then its name. Press Generate Camera Setups on the Blocking tab to restage saved shots."
  );
  select.setAttribute("aria-label", `Blocking stand-in for ${name}`);
  select.addEventListener("pointerdown", (event) => event.stopPropagation());
  select.addEventListener("click", (event) => event.stopPropagation());
  select.addEventListener("change", (event) => {
    event.preventDefault();
    event.stopPropagation();
    setPropStandIn(node, name, select.value);
  });
  row.appendChild(el("span", "h3t-prop-standin-label", "Blocking"));
  row.appendChild(select);
  return row;
}

// What says a rebuilt setup still belongs to a shot: the text it was staged
// from. A screenplay write can reuse the same shot ids for a new film, so an
// answer that arrives after the film was replaced must not land on it.
function blockingShotText(shot) {
  return ["heading", "description", "action", "start_state", "end_state", "camera"]
    .map((key) => String(shot?.[key] || ""))
    .join("\u0000");
}

// The row an async Blocking job still belongs to. A publish can replace the
// project while a request waits; the id alone cannot prove the row is the same
// shot, because a new film reuses the ids.
function currentBlockingShot(state, id, text) {
  const shots = Array.isArray(state?.project?.shots) ? state.project.shots : [];
  const shot = shots.find((entry) =>
    String(entry?.id || "") === String(id || ""));
  return shot && blockingShotText(shot) === text ? shot : null;
}

// A rebuilt setup reads the shot's own length and timed beat line too, so a
// Reset keeps each actor's pose at its beat's time instead of falling back to
// one path for the whole action. The beat line was stored with the setup the
// first time the shot was planned.
function blockingShotRequest(node, shot) {
  const request = Object.fromEntries([
    "heading", "description", "action", "start_state", "end_state", "camera",
  ].map((key) => [key, String(shot?.[key] || "")]));
  const shots = Array.isArray(node?._h3t?.project?.shots)
    ? node._h3t.project.shots : [];
  const position = shots.findIndex(
    (entry) => String(entry?.id || "") === String(shot?.id || ""),
  );
  const index = Number(shot?.index) || (position >= 0 ? position + 1 : 0);
  request.index = index;
  request.duration = Number(shot?.duration) || 0;
  request.beats = String(shot?.beats || shot?.blocking?.beats || "");
  // An older project's setup may have no stored beat line yet. The project's
  // sheet and the shot list's length let the server read the shot's own block.
  request.story_beats = String(node?._h3t?.project?.story_beats || "");
  request.shot_count = Number(node?._h3t?.project?.shots?.length) || 0;
  // The previous shot's end state is a second source for this setup, behind
  // this shot's own words: a line like "the clown continues to dance" keeps
  // him on the TV without naming the TV again. Single-shot Reset and Retry
  // send it too, so the rebuilt camera keeps a new side across the cut.
  const before = index > 1
    ? shots.find((entry) => Number(entry?.index) === index - 1)
      || shots[position - 1]
    : null;
  const previous = before?.blocking?.scene;
  if (previous && typeof previous === "object"
      && Array.isArray(previous.objects)) {
    request.previous = previous;
  }
  // The previous heading tells the server when the cut changes the place, so
  // a screen or seat from another set never follows the actor.
  if (before?.heading) request.previous_heading = String(before.heading);
  return request;
}

// The Reset button asks the node's own prompt route to run the heuristic
// builder again, so a restored setup is the same setup planning the shot list
// produced: the editor never carries a second copy of that builder.
async function blockingInitialData(node, shot) {
  const response = await api.fetchApi("/film_auteur_studio/blocking_initial", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      shot: blockingShotRequest(node, shot),
      subject_labels: projectSubjectLabels(node),
      assets: projectBlockingAssets(node),
    }),
  });
  const data = await readJson(response);
  if (!response.ok) {
    throw new Error(data?.error || `HTTP ${response.status}`);
  }
  if (!data?.scene || typeof data.scene !== "object") {
    throw new Error("the server returned no generated setup");
  }
  return data;
}

// The one-time version-7 upgrade lives on the node, where the generated scene
// and its fingerprints are both available. It returns the whole blocking
// record so a hand-edited setup keeps its camera keys, its objects and its
// provenance instead of being replaced by a freshly generated scene.
async function blockingMigrate(node, shot) {
  const response = await api.fetchApi("/film_auteur_studio/blocking_migrate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      shot: blockingShotRequest(node, shot),
      blocking: shot?.blocking,
      subject_labels: projectSubjectLabels(node),
      assets: projectBlockingAssets(node),
    }),
  });
  const data = await readJson(response);
  if (!response.ok) {
    throw new Error(data?.error || `HTTP ${response.status}`);
  }
  if (!data?.blocking || typeof data.blocking !== "object") {
    throw new Error("the server returned no migrated setup");
  }
  return data.blocking;
}

// Queue one whole-film camera setup rebuild. The studio's action queue runs
// it after every action clicked before it, so a screenplay or asset build
// still running finishes before this reads the shot list it will rebuild.
function queueBlockingRegenerate(node, button) {
  const state = node?._h3t;
  if (!state) return;
  const wasDisabled = Boolean(button?.disabled);
  if (button) button.disabled = true;
  const task = {
    kind: "blocking",
    label: "Camera setups",
    status: state.blockingStatus,
    queuedText: "Queued Generate Camera Setups.",
    run: () => regenerateBlocking(node, null),
    cleanup: () => { if (button && !wasDisabled) button.disabled = false; },
  };
  enqueueActionTask(node, task);
}

function writeActionQueued(state) {
  const tasks = [];
  if (state?.activeActionTask) tasks.push(state.activeActionTask);
  if (Array.isArray(state?.actionQueue)) tasks.push(...state.actionQueue);
  return tasks.some((task) => task && (
    task.kind === "prompt" && task.spec?.action === "write"
  ));
}

// Generate Camera Setups is the one button that rebuilds every saved shot. Queue all with
// Enable ControlNet on fills only the shots that have no setup yet. The switch
// decides how: on sends each shot through the Models tab's text model, off
// uses the offline builder, and the shot text is the source either way. It asks
// first, because it replaces the setups the director edited.
function requestBlockingRegenerate(node, button) {
  const state = node?._h3t;
  const shots = Array.isArray(state?.project?.shots) ? state.project.shots : [];
  if (!shots.length && !writeActionQueued(state)) {
    if (state?.blockingStatus) {
      state.blockingStatus.textContent = "No shots to generate camera setups for yet.";
    }
    return;
  }
  const llm = String(widget(node, "blocking_llm")?.value ?? "off").trim().toLowerCase() === "on";
  const countText = shots.length
    ? `all ${shots.length} shot${shots.length === 1 ? "'s" : "s'"} blocking`
    : "every shot's blocking after the queued screenplay";
  openConfirm(node, {
    title: `Generate camera setups for ${shots.length ? "every shot" : "the queued film"}?`,
    body: (
      `This resets ${countText} and builds each shot again from its own shot text. `
      + "Stagings you edited in the Blocking tab are replaced, and this cannot be undone. "
      + (llm
        ? "Blocking LLM is on, so the Models tab's text model parses each shot, with the offline builder as the fallback."
        : "Blocking LLM is off, so the offline builder stages each shot.")
    ),
    confirmLabel: "Generate Camera Setups",
    onConfirm: () => {
      // The Blocking tab's own button shows the progress, so the dialog closes
      // as soon as the rebuild starts instead of covering the page.
      closeConfirm(node);
      queueBlockingRegenerate(node, button);
    },
  });
}

function blockingRebuildStatusText(state) {
  const job = state?.blockingRegen;
  if (!state?.blockingRebuilding || !job) return "";
  const done = job.applied instanceof Set ? job.applied.size : 0;
  const total = Number(job.total) || 0;
  return total
    ? `Rebuilding blocking setups: ${done} of ${total} done…`
    : `Rebuilding blocking setups: ${done} done…`;
}

// Put back every setup this job already sent to the tab, so a cancel or a
// failed run keeps the setups the film had before Generate Camera Setups.
function restoreBlockingRegen(state, job) {
  if (!job || !(job.applied instanceof Set) || !job.applied.size) return false;
  const shots = Array.isArray(state?.project?.shots) ? state.project.shots : [];
  let changed = false;
  for (const shot of shots) {
    const id = String(shot?.id || "");
    if (!id || !job.applied.has(id)) continue;
    // A replaced film reuses shot ids; the text proves this is the same row.
    if (job.requestedText instanceof Map
        && job.requestedText.get(id) !== blockingShotText(shot)) continue;
    if (job.previous instanceof Map && job.previous.has(id)) {
      const prior = job.previous.get(id);
      if (prior === undefined) delete shot.blocking;
      else shot.blocking = prior;
    } else {
      delete shot.blocking;
    }
    changed = true;
  }
  job.applied.clear();
  return changed;
}

// One shot's setup arrived before the whole rebuild answered. Apply it to the
// current film row and redraw the bins while the other shots keep building.
function applyBlockingShotProgress(node, payload) {
  const state = node?._h3t;
  const shots = Array.isArray(state?.project?.shots) ? state.project.shots : [];
  if (!state || !shots.length) return false;
  const job = state.blockingRegen && typeof state.blockingRegen === "object"
    ? state.blockingRegen : null;
  const jobId = String(payload?.job_id || "");
  if (jobId && (!job || String(job.id || "") !== jobId)) return false;
  const shotId = String(payload?.shot_id || "");
  const blocking = payload?.blocking;
  if (!shotId || !blocking || typeof blocking !== "object") return false;
  const shot = shots.find((entry) => String(entry?.id || "") === shotId);
  if (!shot) return false;
  const text = blockingShotText(shot);
  if (payload?.text !== undefined && String(payload.text || "") !== text) {
    return false;
  }
  if (job && job.requestedText instanceof Map
      && job.requestedText.has(shotId)
      && job.requestedText.get(shotId) !== text) return false;
  if (state.blockingOpen === shotId) {
    destroyBlockingEditor(state);
    state.blockingOpen = "";
  }
  shot.blocking = blocking;
  if (job) {
    if (!(job.applied instanceof Set)) job.applied = new Set();
    job.applied.add(shotId);
  }
  if (state.blockingStatus) {
    state.blockingStatus.textContent = blockingRebuildStatusText(state)
      || `${blockingShotLabel(shot)} blocking updated.`;
  }
  if (state.tab === "blocking" && state.paneBlocking) {
    if (state.paneBlocking.dataset) delete state.paneBlocking.dataset.blockingGrid;
    void renderBlocking(node);
  }
  return true;
}

async function regenerateBlocking(node, button) {
  const state = node?._h3t;
  const shots = Array.isArray(state?.project?.shots) ? state.project.shots : [];
  if (!state || !shots.length) return;
  const setStatus = (text) => {
    if (state.blockingStatus) state.blockingStatus.textContent = String(text || "");
  };
  const total = shots.length;
  if (button) button.disabled = true;
  // This job is not a prompt, so no execution event will clear the ring
  // when it ends.
  state.blockingRebuilding = true;
  state.blockingJob = "waiting";
  scheduleQueueNext(node);
  setStatus(`Rebuilding ${total} blocking setup${total === 1 ? "" : "s"}… If another run is going, this waits for it.`);
  const requestShots = shots.map((shot) => ({
    ...blockingShotRequest(node, shot),
    id: String(shot?.id || ""),
  }));
  const requestedText = new Map(
    requestShots.map((shot) => [shot.id, blockingShotText(shot)]),
  );
  const previous = new Map();
  for (const shot of shots) {
    const id = String(shot?.id || "");
    if (!id) continue;
    previous.set(id, shot.blocking && typeof shot.blocking === "object"
      ? shot.blocking : undefined);
  }
  const jobId = `blocking-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  const job = {
    id: jobId, requestedText, previous, applied: new Set(), total,
  };
  state.blockingRegen = job;
  try {
    const response = await api.fetchApi("/film_auteur_studio/blocking_regenerate", {
      method: "POST",
      // A text model over every shot runs longer than the frontend's 60-second
      // request timeout. The build is one job, so let it answer when it ends.
      timeoutMs: null,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        node_id: String(node.id || ""),
        job_id: jobId,
        shots: requestShots,
        subject_labels: projectSubjectLabels(node),
        assets: projectBlockingAssets(node),
        story_beats: String(state.project?.story_beats || ""),
        blocking_llm: String(widget(node, "blocking_llm")?.value ?? "off"),
        text_clip: String(widget(node, "text_clip")?.value ?? ""),
        ntfy_topic: String(widget(node, "ntfy_topic")?.value ?? ""),
        project_name: String(state.project?.name || ""),
      }),
    });
    const data = await readJson(response);
    if (!response.ok) {
      throw new Error(data?.error || `HTTP ${response.status}`);
    }
    if (data?.cancelled) {
      // Cancel stopped the rebuild between shots. Any setup already streamed
      // to the bins is rolled back, so every shot keeps the setup it had.
      restoreBlockingRegen(state, job);
      state.blockingRegen = null;
      if (state.paneBlocking?.dataset) delete state.paneBlocking.dataset.blockingGrid;
      await renderBlocking(node);
      setStatus("Generate Camera Setups stopped; no blocking setup changed.");
      return;
    }
    const rebuilt = new Map(
      (Array.isArray(data?.shots) ? data.shots : [])
        .map((entry) => [String(entry?.id || ""), entry?.blocking]),
    );
    let count = 0;
    // The rebuild can wait behind a running prompt, and that prompt publishes
    // new project snapshots while it waits. A publish replaces state.project
    // and its shot objects, so read the shots again here: writing to the list
    // captured above would leave the setups on objects the editor no longer
    // shows, and the save would store the new shots without them. A replaced
    // film reuses the ids, so the shot text must match too.
    //
    // Drop the open editor before the swap: its destroy flushes the last
    // edit, and that flush must land on the old setup, not overwrite the one
    // this rebuild just built.
    destroyBlockingEditor(state);
    const currentShots = Array.isArray(state.project?.shots)
      ? state.project.shots : [];
    for (const shot of currentShots) {
      const id = String(shot?.id || "");
      const blocking = rebuilt.get(id);
      if (!blocking || typeof blocking !== "object") continue;
      if (requestedText.get(id) !== blockingShotText(shot)) continue;
      shot.blocking = blocking;
      count += 1;
    }
    // Go back to the bins, which then draw the new setups.
    state.blockingOpen = "";
    state.blockingRegen = null;
    if (state.paneBlocking?.dataset) delete state.paneBlocking.dataset.blockingGrid;
    scheduleWrite(node);
    await renderBlocking(node);
    setStatus(`Rebuilt ${count} blocking setup${count === 1 ? "" : "s"}.`);
  } catch (error) {
    console.error("[FilmAuteurStudio] blocking regenerate failed", error);
    state.blockingRegen = null;
    if (restoreBlockingRegen(state, job)) {
      if (state.paneBlocking?.dataset) delete state.paneBlocking.dataset.blockingGrid;
      try {
        await renderBlocking(node);
      } catch (redrawError) {
        console.warn("[FilmAuteurStudio] blocking bins could not redraw", redrawError);
      }
    }
    setStatus(`Blocking regenerate failed: ${error?.message || error}`);
  } finally {
    state.blockingRegen = null;
    state.blockingRebuilding = false;
    state.blockingJob = "idle";
    // The rebuild runs outside a prompt, so no execution event clears the
    // ring: without this it sits at the text model's last token percentage.
    hideStudioProgress(node);
    setAssetProgress(node, null);
    clearExportProgress(node);
    scheduleQueueNext(node);
    if (button) button.disabled = false;
  }
}

// ↻ on one bin rebuilds that shot alone, so a setup that came out wrong is
// fixed without restaging the rest of the film. It asks first, because it
// replaces the staging the director made in this one shot.
function queueBlockingRetry(node, shot, button) {
  const state = node?._h3t;
  const id = String(shot?.id || "").trim();
  if (!state || !id) return;
  const label = blockingShotLabel(shot);
  const wasDisabled = Boolean(button?.disabled);
  if (button) button.disabled = true;
  const task = {
    kind: "blocking",
    label: `Camera setup: ${label}`,
    status: state.blockingStatus,
    queuedText: `Queued ${label}'s camera setup retry.`,
    run: async () => {
      // The film may have been replaced while this waited its turn; act on
      // the current row with the same id, never the old shot object.
      const current = (state.project?.shots || []).find(
        (entry) => String(entry?.id || "") === id,
      );
      if (!current) {
        if (state.blockingStatus) {
          state.blockingStatus.textContent = "The film changed; no shot was retried.";
        }
        return;
      }
      await retryBlockingShot(node, current, null);
    },
    cleanup: () => { if (button && !wasDisabled) button.disabled = false; },
  };
  enqueueActionTask(node, task);
}

function requestBlockingRetry(node, shot, button) {
  if (!shot || !String(shot.id || "").trim()) return;
  const label = blockingShotLabel(shot);
  openConfirm(node, {
    title: `Regenerate ${label}'s blocking?`,
    body: (
      `This rebuilds only ${label}'s setup from its own shot text. `
      + "Every other shot keeps its blocking. Staging you edited in this shot "
      + "is replaced, and this cannot be undone."
    ),
    confirmLabel: "Regenerate this shot",
    onConfirm: () => {
      closeConfirm(node);
      queueBlockingRetry(node, shot, button);
    },
  });
}

async function retryBlockingShot(node, shot, button) {
  const state = node?._h3t;
  if (!state || !shot) return;
  const setStatus = (text) => {
    if (state.blockingStatus) state.blockingStatus.textContent = String(text || "");
  };
  const id = String(shot.id || "");
  const text = blockingShotText(shot);
  if (!id) return;
  if (button) button.disabled = true;
  state.blockingRebuilding = true;
  state.blockingJob = "waiting";
  scheduleQueueNext(node);
  setStatus(`Rebuilding ${blockingShotLabel(shot)}'s setup from its text…`);
  try {
    const response = await api.fetchApi("/film_auteur_studio/blocking_retry", {
      method: "POST",
      // A text model on one shot runs longer than the frontend's request
      // timeout, so let the route answer when it ends.
      timeoutMs: null,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        node_id: String(node.id || ""),
        shot: { ...blockingShotRequest(node, shot), id },
        subject_labels: projectSubjectLabels(node),
        assets: projectBlockingAssets(node),
        story_beats: String(state.project?.story_beats || ""),
        blocking_llm: String(widget(node, "blocking_llm")?.value ?? "off"),
        text_clip: String(widget(node, "text_clip")?.value ?? ""),
      }),
    });
    const data = await readJson(response);
    if (!response.ok) {
      throw new Error(data?.error || `HTTP ${response.status}`);
    }
    if (data?.cancelled) {
      setStatus("Blocking retry stopped; this shot keeps its setup.");
      return;
    }
    if (!data?.blocking || typeof data.blocking !== "object") {
      throw new Error("the server returned no setup");
    }
    // A publish can replace the film while the route rebuilds the shot. Put
    // the answer only on the row that is on screen now and still this shot.
    const current = currentBlockingShot(state, id, text);
    if (!current) {
      setStatus("The film changed while this shot rebuilt; no setup was replaced.");
      return;
    }
    // The open editor is for the old setup: drop it before the swap, or its
    // destroy flush would write the old scene over this rebuilt one.
    if (state.blockingOpen === id) destroyBlockingEditor(state);
    current.blocking = data.blocking;
    scheduleWrite(node);
    // Every bin preview is keyed by the scene, so the grid must redraw even
    // when the shot ids and labels did not change.
    if (state.paneBlocking?.dataset) delete state.paneBlocking.dataset.blockingGrid;
    await renderBlocking(node);
    setStatus(`${blockingShotLabel(current)} rebuilt from its text.`);
  } catch (error) {
    console.error("[FilmAuteurStudio] blocking retry failed", error);
    setStatus(`Blocking retry failed: ${error?.message || error}`);
  } finally {
    state.blockingRebuilding = false;
    state.blockingJob = "idle";
    scheduleQueueNext(node);
    if (button) button.disabled = false;
  }
}

// Matches BLOCKING_SCENE_VERSION in nodes_film_auteur_studio.py. The tab asks
// the node to upgrade older generated scenes once, including the version that
// rebuilds camera keys from the camera field after staging. The node rebuilds
// only a scene proven untouched, refreshes the camera of a staging edit whose
// keys were never touched, and keeps the director's camera edits. Studio
// scenes are kept.
const BLOCKING_SCENE_VERSION = 12;
async function upgradeBlockingScenes(node, shots) {
  const state = node?._h3t;
  if (!state) return false;
  const pending = shots.filter((shot) => (
    shot?.blocking && typeof shot.blocking === "object"
    && String(shot.blocking.built || "") === "heuristic"
    && Number(shot.blocking.version || 0) < BLOCKING_SCENE_VERSION
    && blockingSceneReady(shot.blocking.scene)
  ));
  if (!pending.length) return false;
  const key = pending.map((shot) => `${shot.id}:${shot.blocking.version || 0}`).join("|");
  if (state.blockingUpgradingKey === key) return false;
  state.blockingUpgradingKey = key;
  let changed = false;
  for (const shot of pending) {
    // The tab may have moved on while the first scenes rebuilt.
    if (state.paneBlocking?.isConnected === false) break;
    const text = blockingShotText(shot);
    try {
      const blocking = await blockingMigrate(node, shot);
      // A publish can replace the project and its shot objects while the
      // node upgrades this setup. Put the answer on the row that is on screen
      // now, and only while it is still the same shot; a replaced film reuses
      // the shot ids.
      const current = (state.project?.shots || []).find((entry) =>
        String(entry?.id || "") === String(shot.id || ""));
      if (!current || blockingShotText(current) !== text) continue;
      current.blocking = blocking;
      changed = true;
    } catch (error) {
      console.warn("[FilmAuteurStudio] blocking setup upgrade failed", error);
    }
  }
  if (state.blockingUpgradingKey === key) state.blockingUpgradingKey = "";
  if (changed) scheduleWrite(node);
  return changed;
}

// A scene is ready when it has a camera and an object list. The list may be
// empty: an establishing shot of a street or skyline is a legitimate
// camera-only setup. A scene with no camera keys is still treated as missing
// so the bin opens the generated setup instead of a blank default.
function blockingSceneReady(scene) {
  return Boolean(scene && typeof scene === "object"
    && Array.isArray(scene.objects)
    && Array.isArray(scene.keyframes) && scene.keyframes.length);
}

// A bin's two text lines, kept pure so the grid and its tests agree.
function blockingBinSummary(shot) {
  const seconds = Number(shot?.duration) || 0;
  const heading = String(shot?.heading || "").replace(/\s+/g, " ").trim();
  return {
    label: blockingShotLabel(shot),
    line: [heading, seconds ? `${seconds.toFixed(2)}s` : ""]
      .filter(Boolean).join(" · "),
    hasScene: blockingSceneReady(shot?.blocking?.scene),
  };
}

function blockingModule(node) {
  const state = node?._h3t;
  if (!state) return Promise.reject(new Error("Blocking is unavailable"));
  if (!state.blockingModule) state.blockingModule = import("./film_auteur_blocking.js");
  return state.blockingModule;
}

function destroyBlockingEditor(state) {
  if (!state?.blockingEditor) {
    if (state) {
      state.blockingShotId = "";
      state.blockingEditingText = "";
    }
    return;
  }
  state.blockingEditor.destroy();
  state.blockingEditor = null;
  state.blockingShotId = "";
  state.blockingEditingText = "";
}

async function renderBlocking(node) {
  const state = node?._h3t;
  const host = state?.paneBlocking;
  if (!host || !state?.project) return;
  const shots = Array.isArray(state.project.shots) ? state.project.shots : [];
  const setStatus = (text) => {
    if (state.blockingStatus) state.blockingStatus.textContent = String(text || "");
  };
  if (!shots.length) {
    destroyBlockingEditor(state);
    host.textContent = "";
    host.appendChild(el("div", "h3t-blocking-empty",
      "No shots yet. Write the screenplay first; every shot then gets its own blocking bin."));
    setStatus("");
    return;
  }
  await upgradeBlockingScenes(node, shots);
  if (!host.isConnected) return;
  const open = shots.find((shot) => shot.id === state.blockingOpen);
  if (open) {
    await renderBlockingDetail(node, open);
    return;
  }
  destroyBlockingEditor(state);
  const statusText = () => blockingRebuildStatusText(state)
    || `${shots.length} camera setup${shots.length === 1 ? "" : "s"}`;
  const signature = shots.map((shot) => {
    const summary = blockingBinSummary(shot);
    return `${shot.id}:${summary.label}:${Number(shot.duration) || 0}:${summary.hasScene ? 1 : 0}`;
  }).join("|");
  if (host.dataset?.blockingGrid === signature && host.firstChild) {
    setStatus(statusText());
    return;
  }
  const { group, cards } = buildBlockingGrid(node, shots);
  host.textContent = "";
  host.appendChild(group);
  if (host.dataset) host.dataset.blockingGrid = signature;
  setStatus(statusText());
  void fillBlockingPreviews(node, cards);
}

function buildBlockingGrid(node, shots) {
  // The pane header above already names the view and counts the setups; a
  // second heading here was the duplicate line that sat directly over the bins.
  const group = el("section", "h3t-ref-group h3t-blocking-bins");
  const grid = el("div", "h3t-refs");
  const cards = [];
  for (const shot of shots) {
    const card = buildBlockingBin(node, shot);
    cards.push(card);
    grid.appendChild(card.card);
  }
  group.appendChild(grid);
  return { group, cards };
}

function buildBlockingBin(node, shot) {
  const summary = blockingBinSummary(shot);
  const card = el("div", "h3t-ref h3t-blocking-bin");
  card.dataset.shot = String(shot.id || "");
  card.dataset.clickable = "1";
  card.setAttribute("role", "button");
  card.tabIndex = 0;
  card.title = `${summary.label} · click to open its blocking`;
  const thumb = el("div", "h3t-ref-thumb");
  const placeholder = el("div", "h3t-ref-placeholder");
  placeholder.appendChild(el("span", "",
    summary.hasScene ? "Drawing preview…" : "No blocking yet"));
  thumb.appendChild(placeholder);
  thumb.appendChild(el("span", "h3t-blocking-badge",
    summary.hasScene ? "3D" : "empty"));
  const retry = el("button", "h3t-blocking-retry", "↻");
  retry.type = "button";
  retry.title = `Regenerate ${summary.label}'s blocking setup from its own text`;
  retry.setAttribute("aria-label", `Regenerate ${summary.label}'s blocking setup`);
  retry.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    requestBlockingRetry(node, shot, retry);
  });
  thumb.appendChild(retry);
  const meta = el("div", "h3t-ref-meta");
  meta.appendChild(el("b", "", summary.label));
  if (summary.line) {
    meta.appendChild(el("span", "h3t-blocking-bin-line", summary.line));
  }
  card.appendChild(thumb);
  card.appendChild(meta);
  const open = () => {
    const state = node?._h3t;
    if (!state) return;
    state.blockingOpen = String(shot.id || "");
    void renderBlocking(node);
  };
  card.addEventListener("click", open);
  card.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    open();
  });
  return { card, thumb, placeholder, shot };
}

// Bins draw immediately with a placeholder; their previews fill in one at a
// time on the shared offscreen renderer, and an opened bin simply stops them.
async function fillBlockingPreviews(node, cards) {
  const pending = cards.filter(({ shot }) => blockingSceneReady(shot?.blocking?.scene));
  if (!pending.length) return;
  let module;
  try {
    module = await blockingModule(node);
  } catch {
    for (const { placeholder } of pending) {
      const label = placeholder.firstChild;
      if (label) label.textContent = "Preview unavailable";
    }
    return;
  }
  for (const { card, thumb, placeholder, shot } of pending) {
    if (card.isConnected === false) continue;
    try {
      const url = await module.renderBlockingThumbnail(
        shot.blocking.scene, 320, 180,
      );
      if (!url || card.isConnected === false) continue;
      const image = el("img", "");
      image.src = url;
      image.alt = `${blockingShotLabel(shot)} blocking preview`;
      image.loading = "lazy";
      placeholder.remove?.();
      if (typeof thumb.insertBefore === "function") {
        thumb.insertBefore(image, thumb.firstChild || null);
      } else {
        thumb.appendChild(image);
      }
    } catch (error) {
      const label = placeholder.firstChild;
      if (label) label.textContent = "Preview unavailable";
      console.warn("[FilmAuteurStudio] blocking preview unavailable", error);
    }
  }
}

async function renderBlockingDetail(node, shot) {
  const state = node._h3t;
  const host = state.paneBlocking;
  const shotText = blockingShotText(shot);
  let signature = `${shot.id}|${Number(shot.duration) || 0}`;
  if (state.blockingShotId === signature
      && state.blockingEditingText === shotText
      && (state.blockingEditor || state.blockingCreating)) return;
  let module;
  try {
    module = await blockingModule(node);
  } catch (error) {
    state.blockingOpen = "";
    host.textContent = "";
    host.appendChild(el("div", "h3t-blocking-empty",
      `The Blocking viewport could not load: ${error?.message || error}`));
    return;
  }
  // The film can be replaced while three.js loads. Continue only for the row
  // that is on screen now and still has the text the editor was opened for.
  const current = currentBlockingShot(state, shot.id, shotText);
  if (!current) {
    state.blockingOpen = "";
    return;
  }
  shot = current;
  signature = `${shot.id}|${Number(shot.duration) || 0}`;
  // The picker may have moved, or the view rebuilt while three.js loaded.
  if (state.blockingOpen !== shot.id || state.paneBlocking !== host) return;
  destroyBlockingEditor(state);
  if (host.dataset) host.dataset.blockingGrid = "";
  host.textContent = "";
  const head = el("div", "h3t-blocking-detail-head");
  const back = el("button", "h3t-blocking-back", "← All shots");
  back.type = "button";
  back.title = "Back to the blocking bins";
  back.addEventListener("click", () => {
    state.blockingOpen = "";
    if (host.dataset) host.dataset.blockingGrid = "";
    void renderBlocking(node);
  });
  head.appendChild(back);
  head.appendChild(el("b", "h3t-blocking-detail-title", blockingShotLabel(shot)));
  const summary = blockingBinSummary(shot);
  if (summary.line) {
    head.appendChild(el("span", "h3t-blocking-detail-meta", summary.line));
  }
  const retryShot = el("button", "h3t-blocking-back h3t-blocking-retry-detail", "↻ Retry shot");
  retryShot.type = "button";
  retryShot.title = `Regenerate ${blockingShotLabel(shot)}'s blocking setup from its own text`;
  retryShot.addEventListener("click", () => requestBlockingRetry(node, shot, retryShot));
  head.appendChild(retryShot);
  head.appendChild(el("span", "h3t-blocking-detail-hint",
    "Duration is the shot's own; edit motion and keyframes here"));
  host.appendChild(head);
  const stage = el("div", "h3t-blocking-detail");
  host.appendChild(stage);
  if (!shot.blocking || typeof shot.blocking !== "object") {
    shot.blocking = { prompt: blockingShotPrompt(shot), built: "studio" };
  }
  if (!blockingSceneReady(shot.blocking.scene)) {
    // The server gives every planned shot a scene. An older project, or a
    // publish that carried only the prompt, still opens the generated setup
    // here instead of a neutral default with no framing and no motion.
    try {
      const data = await blockingInitialData(node, shot);
      // A publish can replace the row while the setup generates. Write the
      // answer only onto the current row that still has this shot's text.
      const latest = currentBlockingShot(state, shot.id, shotText);
      if (!latest) {
        state.blockingOpen = "";
        return;
      }
      shot = latest;
      if (!shot.blocking || typeof shot.blocking !== "object") {
        shot.blocking = { prompt: blockingShotPrompt(shot), built: "studio" };
      }
      shot.blocking.scene = data.scene;
      shot.blocking.prompt = data.prompt || blockingShotPrompt(shot);
      shot.blocking.built = "heuristic";
      shot.blocking.version = Number(data.version) || 7;
      if (data.beats) shot.blocking.beats = data.beats;
      if (data.fingerprints) Object.assign(shot.blocking, data.fingerprints);
      delete shot.blocking.edited;
    } catch (error) {
      const latest = currentBlockingShot(state, shot.id, shotText);
      if (!latest) {
        state.blockingOpen = "";
        return;
      }
      shot = latest;
      if (!shot.blocking || typeof shot.blocking !== "object") {
        shot.blocking = { prompt: blockingShotPrompt(shot), built: "studio" };
      }
      shot.blocking.scene = module.defaultBlockingScene();
      shot.blocking.built = shot.blocking.built || "studio";
      console.warn("[FilmAuteurStudio] blocking setup could not be generated", error);
    }
    scheduleWrite(node);
    if (state.blockingOpen !== shot.id || state.paneBlocking !== host) return;
  }
  state.blockingShotId = signature;
  state.blockingCreating = true;
  state.blockingEditingText = shotText;
  // The editor saves into the shot it was opened for. A late debounced write
  // after the bin changed must not restage another shot. The text says the row
  // is the same shot: a replaced film reuses the shot ids.
  const editingId = shot.id;
  let editor;
  try {
    editor = await module.createBlockingEditor({
      host: stage,
      scene: shot.blocking.scene,
      duration: Number(shot.duration) || 5,
      description: shotDescription(shot),
      // The prop stand-in picker on the object: the same value the Assets tab
      // saves, so either place can fix a shape that came out wrong.
      standIns: propStandInMap(node),
      standInChoices: PROP_STAND_IN_CHOICES,
      standInShapes: PROP_STAND_IN_SHAPES,
      meshSource: blockingMeshSource(node),
      backdropSource: blockingBackdropSource(node),
      onStandIn(name, label) {
        setPropStandIn(node, name, label);
      },
      async onReset() {
        const current = currentBlockingShot(state, editingId, shotText);
        if (!current) return null;
        const record = current.blocking && typeof current.blocking === "object"
          ? current.blocking : {};
        // The state the node generated: Reset puts the whole setup back, not
        // a fresh build from the text that may stage a different shot.
        if (blockingSceneReady(record.generated_scene)) {
          return JSON.parse(JSON.stringify(record.generated_scene));
        }
        // A shot nobody has edited still carries its generated setup, so
        // Reset is a no-op instead of a rebuild.
        if (!record.edited && blockingSceneReady(record.scene)) {
          return JSON.parse(JSON.stringify(record.scene));
        }
        // A project edited before this build stored a baseline has no copy of
        // its generated setup left. Rebuild once from the shot's text and keep
        // that as the baseline for every later Reset.
        const data = await blockingInitialData(node, current);
        const latest = currentBlockingShot(state, editingId, shotText);
        if (!latest) return null;
        latest.blocking = {
          ...(latest.blocking || {}),
          scene: data.scene,
          generated_scene: JSON.parse(JSON.stringify(data.scene)),
          prompt: data.prompt || blockingShotPrompt(latest),
          built: "heuristic",
          version: Number(data.version) || 7,
          ...(data.beats ? { beats: data.beats } : {}),
          ...(data.fingerprints || {}),
        };
        delete latest.blocking.edited;
        scheduleWrite(node);
        if (state.blockingStatus) {
          state.blockingStatus.textContent = "This shot had no stored generated setup; Reset rebuilt it from its text once.";
        }
        return data.scene;
      },
      onChange(scene, change = {}) {
        const current = currentBlockingShot(state, editingId, shotText);
        if (!current) return;
        const record = current.blocking && typeof current.blocking === "object"
          ? current.blocking : {};
        // Keep the state the node generated before the first edit replaces
        // it, so Reset can put the whole setup back exactly.
        if (!blockingSceneReady(record.generated_scene)
            && blockingSceneReady(record.scene)) {
          record.generated_scene = JSON.parse(JSON.stringify(record.scene));
        }
        current.blocking = {
          ...record,
          scene,
          prompt: blockingShotPrompt(current),
          built: record.built || "studio",
          version: record.version || 7,
        };
        // Reset puts the generated scene back, so it is not a hand edit.
        // Every other change is, and that mark keeps a later upgrade from
        // replacing the director's staging.
        if (change.restored) delete current.blocking.edited;
        else current.blocking.edited = true;
        scheduleWrite(node);
        if (state.blockingStatus) {
          state.blockingStatus.textContent = "Blocking saved; this shot's storyboard and clip re-render on their next run.";
        }
      },
      onStatus(text) {
        if (state.blockingStatus) state.blockingStatus.textContent = String(text || "");
      },
    });
  } catch (error) {
    state.blockingCreating = false;
    state.blockingShotId = "";
    state.blockingEditingText = "";
    host.textContent = "";
    host.appendChild(el("div", "h3t-blocking-empty",
      `The Blocking viewport could not start: ${error?.message || error}`));
    return;
  }
  state.blockingCreating = false;
  const latest = currentBlockingShot(state, editingId, shotText);
  // Back to the bins while three.js was starting, or the film was replaced:
  // the stage is detached and the editor must not install itself into it.
  if (!latest || state.blockingOpen !== editingId || state.paneBlocking !== host
      || stage.isConnected === false) {
    editor.destroy();
    return;
  }
  shot = latest;
  state.blockingEditor = editor;
  if (state.blockingStatus) {
    state.blockingStatus.textContent = `Editing ${blockingShotLabel(shot)} · saved as you go`;
  }
}

function renderReferences(node) {
  renderReferenceTab(node, "references", node._h3t.paneRefs);
  renderReferenceTab(node, "storyboards", node._h3t.paneStory);
  renderAssetProgress(node);
}

// A run builds one asset at a time. The server names the card before it starts
// sampling, so the editor can draw a bar over that asset while the corner ring
// keeps showing the prompt's own progress. Matching is by key and name, with
// the hour for a place and the shot id for a storyboard when both are known.
function assetProgressCard(node, progress) {
  const key = progress.key === "storyboards" ? "keyframes" : progress.key;
  const cards = [...(node?._h3t?.root?.querySelectorAll?.(".h3t-ref") || [])];
  let fallback = null;
  for (const card of cards) {
    if (card.dataset?.key !== key) continue;
    if (String(card.dataset?.name || "") !== progress.name) continue;
    if (progress.key === "storyboards" && progress.shotId
        && card.dataset?.shot && card.dataset.shot !== progress.shotId) continue;
    const hour = String(card.dataset?.hour || "");
    if (progress.hour && hour && hour !== progress.hour) {
      fallback = fallback || card;
      continue;
    }
    return card;
  }
  return fallback;
}

function updateAssetProgressBar(node, ratio) {
  const state = node?._h3t;
  const progress = state?.assetProgress;
  if (!progress) return;
  const pct = Math.round(clamp(Number(ratio) || 0, 0, 1) * 100);
  progress.value = pct;
  const bar = state.assetProgressBar;
  if (!bar) return;
  bar.dataset.indeterminate = pct > 0 ? "0" : "1";
  bar.setAttribute("aria-valuenow", String(pct));
  bar.setAttribute("aria-valuetext", `${pct}%`);
  if (state.assetProgressFill) state.assetProgressFill.style.width = `${pct}%`;
  if (state.assetProgressLabel) {
    state.assetProgressLabel.textContent = pct > 0 ? `${pct}%` : "…";
  }
}

function renderAssetProgress(node) {
  const state = node?._h3t;
  if (!state?.root) return;
  state.assetProgressBar?.remove?.();
  state.assetProgressBar = null;
  state.assetProgressFill = null;
  state.assetProgressLabel = null;
  const progress = state.assetProgress;
  if (!progress) return;
  const thumb = assetProgressCard(node, progress)?.querySelector?.(".h3t-ref-thumb");
  if (!thumb) return;
  const bar = el("div", "h3t-asset-progress");
  bar.setAttribute("role", "progressbar");
  bar.setAttribute("aria-label", `${progress.name || "Asset"} progress`);
  bar.setAttribute("aria-valuemin", "0");
  bar.setAttribute("aria-valuemax", "100");
  const track = el("span", "h3t-asset-progress-track");
  const fill = el("span", "h3t-asset-progress-fill");
  const label = el("span", "h3t-asset-progress-label", "…");
  track.appendChild(fill);
  bar.appendChild(track);
  bar.appendChild(label);
  thumb.appendChild(bar);
  state.assetProgressBar = bar;
  state.assetProgressFill = fill;
  state.assetProgressLabel = label;
  updateAssetProgressBar(node, (Number(progress.value) || 0) / 100);
}

function setAssetProgress(node, asset) {
  const state = node?._h3t;
  if (!state) return;
  state.assetProgress = asset && typeof asset === "object" ? {
    key: String(asset.key || ""),
    name: String(asset.name || ""),
    hour: String(asset.hour || "").trim().toUpperCase(),
    shotId: String(asset.shot_id || ""),
    index: Number(asset.index) || 0,
    total: Number(asset.total) || 0,
    value: 0,
  } : null;
  renderAssetProgress(node);
}

// The project's copy of every character plus the local audio choices, built
// once per character group rather than once per card.
function characterVoiceContext(node) {
  const state = node._h3t;
  const projectAssets = state.project?.assets?.character_list;
  return {
    state,
    pool: new Map((Array.isArray(projectAssets) ? projectAssets : []).map((asset) => [asset?.name, asset])),
    localAudio: Array.isArray(state.audioOptions) ? state.audioOptions : [],
  };
}

// The selector's third choice, after "No voice ref" and the locked AI voice:
// it opens a file browser for an audio file stored on this machine. A local
// file always carries an extension, so the value cannot collide with one.
const VOICE_BROWSE = "__browse__";
// Uploaded references are kept in ComfyUI's input folder; the selector shows
// the stored project folder and file name instead of the whole path.
const VOICE_UPLOAD_FOLDER = "film_auteur_studio/voice_refs/";

function voiceChoiceLabel(value) {
  const raw = String(value || "");
  if (!raw.startsWith(VOICE_UPLOAD_FOLDER)) return raw;
  // Stored as <project>/<character>/<file>. The project folder keeps two films'
  // copies of "Ada.wav" apart in one selector, and the file name is the take.
  const parts = raw.slice(VOICE_UPLOAD_FOLDER.length).split("/");
  return parts.length >= 2
    ? `${parts[0]}/${parts[parts.length - 1]}`
    : raw;
}

// One character's voice controls. They live in that character's card, under
// the name and thumbnail, so the selector is as wide as the picture above it
// instead of sitting in a separate block below the whole grid.
function buildCharacterVoice(node, published, voiceContext) {
  if (!published || !published.name) return null;
  const state = voiceContext.state;
  const pool = voiceContext.pool;
  const localAudio = voiceContext.localAudio;
  const asset = pool.get(published.name) || published;
  let voiceUrl = asset.voice_url || published.voice_url || "";
  let voiceHash = asset.voice_hash || published.voice_hash || "";
  const voiceError = asset.voice_error || published.voice_error || "";
  let choice = asset.audio_ref || "none";
  const host = el("div", "h3t-voice");
  host.title = `Voice reference for ${asset.name}`;
  const select = el("select", "h3t-voice-select");
  select.title = host.title;
  select.setAttribute("aria-label", host.title);
  const choices = [
    ["none", "No voice ref"],
    ["ai", "AI voice (locked)"],
    [VOICE_BROWSE, "Load local voice file..."],
    ...localAudio.map((name) => [name, voiceChoiceLabel(name)]),
  ];
  if (!choices.some(([value]) => value === choice)) {
    choices.push([choice, voiceChoiceLabel(choice)]);
  }
  for (const [value, label] of choices) {
    const option = el("option", "", label);
    option.value = value;
    select.appendChild(option);
  }
  select.value = choice;
  select.addEventListener("pointerdown", (event) => event.stopPropagation());
  const status = el("div", "h3t-voice-status");
  const hint = el("span", "h3t-voice-hint");
  const actions = el("span", "h3t-voice-actions");
  const regen = el("button", "h3t-voice-regen", "↻");
  regen.type = "button";
  regen.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    void queueNodeAction(node, "voice", asset.name);
  });
  actions.appendChild(regen);
  status.appendChild(hint);
  status.appendChild(actions);
  host.appendChild(select);
  host.appendChild(status);
  let audio = null;
  if (voiceUrl && choice === "ai") {
    audio = el("audio", "h3t-voice-audio");
    audio.controls = true;
    audio.preload = "none";
    audio.src = `${voiceUrl}${voiceUrl.includes("?") ? "&" : "?"}v=${encodeURIComponent(voiceHash || "1")}`;
    audio.title = `AI voice preview for ${asset.name}`;
    audio.addEventListener("pointerdown", (event) => event.stopPropagation());
  }
  const dropVoice = (target, selected) => {
    // A locked voice belongs to the AI reference alone: when the choice moves
    // away, stop the clip and take its player out of the panel. Only "No voice
    // ref" deletes the clip, so the project save that follows drops its WAV;
    // voice_file stays here so the server still knows what to remove.
    if (audio) {
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
      audio.remove();
      audio = null;
    }
    if (selected !== "none") return;
    voiceUrl = "";
    voiceHash = "";
    for (const holder of [asset, published, target]) {
      if (!holder) continue;
      for (const field of ["voice_url", "voice_hash", "voice_asset", "voice_error"]) {
        delete holder[field];
      }
    }
  };
  const updateHint = () => {
    regen.disabled = choice !== "ai";
    regen.title = choice === "ai"
      ? "Regenerate only this character's AI voice"
      : "Select the AI voice before regenerating";
    if (choice === "ai") {
      hint.textContent = voiceUrl ? "locked" : "no voice";
      hint.title = voiceError || (voiceUrl
        ? "Locked AI voice; use the player below to audition it."
        : `${CONTROL_LABELS.generateReferences} or press the ↻ button to create this voice.`);
    } else if (choice === "none") {
      hint.textContent = "";
      hint.title = "";
    } else {
      hint.textContent = "local";
      hint.title = choice;
    }
  };
  const choose = (value) => {
    choice = value;
    select.value = value;
    asset.audio_ref = value;
    // Read the live project list, not only the copy the card was built with: a
    // publish can replace that copy while this card stays on screen. Matching
    // by name, file and url also reaches a renamed entry and never adds a bare
    // duplicate the server would pick before the real one.
    const project = state.project;
    if (project) {
      project.assets = project.assets || {};
      if (!Array.isArray(project.assets.character_list)) {
        project.assets.character_list = [];
      }
      const list = project.assets.character_list;
      const file = String(asset.file || published.file || "");
      const url = String(asset.url || published.url || "");
      const sameCharacter = (entry) => entry && typeof entry === "object" && (
        entry === asset || entry === published
        || (asset.name && entry.name === asset.name)
        || (file && entry.file === file)
        || (url && entry.url === url)
      );
      let targets = list.filter(sameCharacter);
      if (!targets.length) {
        const copy = { ...published, ...asset, name: asset.name || published.name };
        list.push(copy);
        targets = [copy];
      }
      for (const target of targets) {
        target.audio_ref = value;
        if (value !== "ai") dropVoice(target, value);
      }
      pool.set(asset.name, targets[0]);
    }
    updateHint();
    writeProject(node);
  };
  let uploadToken = 0;
  select.addEventListener("change", () => {
    if (select.value === VOICE_BROWSE) {
      // The browser is not a voice ref: put the selector back on the choice it
      // had, and use the file that comes back from the file browser instead.
      select.value = choice;
      chooseVoiceReference(node, (file) => {
        // A completion that belongs to a pick made before a newer choice can
        // never replace that newer choice.
        const token = ++uploadToken;
        hint.textContent = "loading...";
        hint.title = "Uploading the voice file...";
        void uploadVoiceReference(
          node,
          asset.name,
          file,
          (audioRef, picked) => {
            if (token !== uploadToken) return;
            if (!choices.some(([value]) => value === audioRef)) {
              const option = el("option", "", voiceChoiceLabel(audioRef));
              option.value = audioRef;
              select.appendChild(option);
              choices.push([audioRef, voiceChoiceLabel(audioRef)]);
            }
            choose(audioRef);
            // Name the file that was taken until another choice replaces it:
            // the stored name says which character it belongs to, not what was
            // picked.
            if (picked?.name) hint.title = `${picked.name} · ${audioRef}`;
          },
          (message) => {
            if (token !== uploadToken) return;
            hint.textContent = "load failed";
            hint.title = message;
          },
        );
      });
      return;
    }
    // Moving on abandons any upload still in flight.
    uploadToken += 1;
    choose(select.value);
  });
  updateHint();
  if (audio) host.appendChild(audio);
  return host;
}

function projectReferenceItems(node) {
  const project = node._h3t.project || {};
  const assets = project.assets || {};
  // A write generates no reference files, so nothing in the assets tells the
  // References view which characters, props and locations the screenplay named.
  // Those lists live in the project's locked write record, and reading them back
  // is what keeps the cards named after a reload.
  const write = project.write && typeof project.write === "object" ? project.write : {};
  const writtenLists = write.lists && typeof write.lists === "object" ? write.lists : {};
  const items = new Map();
  for (const slot of REFERENCE_SLOTS) {
    const generated = slot.key === "keyframes"
      ? (Array.isArray(assets.storyboards) ? assets.storyboards : [])
      : (Array.isArray(assets[slot.key]) ? assets[slot.key] : []);
    const usable = generated.filter((asset) => asset && asset.url);
    let names = usable
      .map((asset) => asset.name || asset.shot_id || asset.label)
      .filter(Boolean);
    const listed = slot.kind === "list"
      ? listEntries(writtenLists[slot.key])
        .map((entry) => entry.name || entry.legacy_name)
        .filter(Boolean)
      : [];
    if (!names.length && listed.length) names = listed;
    const first = usable[0] || {};
    items.set(slot.key, {
      ...slot,
      url: first.url || null,
      width: Number(first.width) || 0,
      height: Number(first.height) || 0,
      count: usable.length,
      entries: usable.length || listed.length,
      names,
      assets: usable,
      connected: usable.length > 0 || listed.length > 0,
      supplied: listed.length > 0,
    });
  }
  return items;
}

// The writer's locked record: the screenplay it wrote and the character, prop
// and location lists that belong to it.
function hasWrittenRecord(project) {
  const write = project?.write;
  if (!write || typeof write !== "object") return false;
  if (String(write.script || "").trim() || String(write.shot_list || "").trim()) return true;
  const lists = write.lists && typeof write.lists === "object" ? write.lists : {};
  return Object.values(lists).some((value) => String(value || "").trim());
}

// The project file in the project folder is written after every change, so it is
// the durable copy of a project. A workflow saved before the record was written,
// or one whose record an older build merged away, opens without the screenplay
// and its reference lists; the file still has them, so adopt that record rather
// than showing empty Write and References views.
async function recoverLockedWrite(node) {
  const state = node?._h3t;
  const project = state?.project;
  const root = String(project?.project_path || "").trim();
  if (!root || !project || hasWrittenRecord(project)) return;
  if (!Array.isArray(project.shots) || !project.shots.length) return;
  try {
    const response = await api.fetchApi("/film_auteur_studio/projects/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: root }),
    });
    if (!response.ok || node._h3t !== state || state.project !== project) return;
    const data = await readJson(response);
    const saved = data?.project;
    if (!saved || !hasWrittenRecord(saved)) return;
    if (String(saved.project_path || "").trim() !== root) return;
    // Only a file at least as new as the editor's copy may fill the gap: an
    // unsaved edit never gets an older screenplay grafted onto it.
    if (Number(saved.updated || 0) < Number(project.updated || 0)) return;
    project.write = saved.write;
    writeProject(node);
    renderAll(node);
  } catch (error) {
    console.warn("[FilmAuteurStudio] could not restore the locked write record:", error);
  }
}

function mergeReferenceItem(slot, fallback, published) {
  const base = fallback || {};
  const server = published || {};
  const serverAssets = Array.isArray(server.assets) ? server.assets.filter((asset) => asset && asset.url) : [];
  const fallbackAssets = Array.isArray(base.assets) ? base.assets : [];
  const assets = serverAssets.length ? serverAssets : fallbackAssets;
  const item = { ...slot, ...base, ...server, assets };
  // Opening a project republishes its cards before any run, with no lists: the
  // write record is the only copy of the names then, so an empty publish may not
  // empty a card that record already names.
  if (!serverAssets.length && !(Array.isArray(item.names) && item.names.length)
      && Array.isArray(base.names) && base.names.length) {
    item.names = base.names;
    item.connected = true;
    item.entries = Number(item.entries) || Number(base.entries) || base.names.length;
    if (!server.supplied) item.supplied = Boolean(base.supplied);
  }
  if (!serverAssets.length && fallbackAssets.length) {
    item.url = item.url || base.url || null;
    item.width = Number(item.width) || Number(base.width) || 0;
    item.height = Number(item.height) || Number(base.height) || 0;
    item.count = Number(item.count) || Number(base.count) || assets.length;
    item.entries = Number(item.entries) || Number(base.entries) || assets.length;
    item.names = Array.isArray(item.names) && item.names.length ? item.names : (base.names || []);
    item.connected = true;
  }
  return item;
}

// Empty-section copy for a slot with no cards. `connected` and `supplied` both
// come from the server, so the client never inspects its own sockets: a wired
// slot that has supplied no value yet has nothing generated. Storyboards have
// no source socket at all, so they never ask for one.
//
// The character, prop and location lists are not sockets: this node's writer
// wrote them, so an empty list card points at the writing pass in the same
// words as the nothing-to-build notice instead of asking for a screenwriter
// list to be connected.
function referenceEmptyText(item, suppliedText) {
  if (item.key === "keyframes") return "Nothing generated yet";
  if (!item.connected) {
    return item.kind === "list"
      ? "Re-run the writing pass to write this list"
      : "Connect a source and queue";
  }
  return item.supplied ? suppliedText : "Nothing generated yet";
}

function referenceItemsForTab(node, tab) {
  const state = node._h3t;
  const published = new Map((state.references || []).map((item) => [item.key, item]));
  const fallback = projectReferenceItems(node);
  return REFERENCE_SLOTS
    .filter((slot) => slot.tab === tab)
    .map((slot) => mergeReferenceItem(slot, fallback.get(slot.key), published.get(slot.key)));
}

// A Generate run with nothing to build says so here, beside the one button
// that repairs the project: the writing pass that writes the reference lists
// and the shot list.
function buildReferenceNotice(node, notice) {
  const row = el("div", "h3t-ref-notice");
  row.appendChild(el("span", "h3t-ref-notice-text", String(notice?.message || "")));
  const action = String(notice?.action || "");
  if (action) {
    const button = el("button", "h3t-gen-btn", String(notice?.label || "Write the screenplay"));
    button.type = "button";
    button.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      void queueNodeAction(node, action);
    });
    row.appendChild(button);
  }
  return row;
}

function referenceAssetList(assets) {
  return (Array.isArray(assets) ? assets : [])
    .filter((asset) => asset && (asset.url || asset.video_url || asset.reference_video_url));
}

function referenceAssetVideo(asset) {
  return String(asset?.reference_video_url || asset?.video_url || "");
}

function referenceAssetPoster(asset) {
  return String(asset?.thumb || asset?.image_url || asset?.poster_url || asset?.url || "");
}

function referenceAssetName(asset, fallback) {
  return String(asset?.name || asset?.shot_id || asset?.label || fallback || "").trim();
}

// Pair the writer's list names with the assets that exist. A finished asset is
// matched by its own name where possible, then by the order the server published;
// any remaining name is a placeholder and any remaining asset is shown as generated.
function referenceListPairs(node, item) {
  const assets = referenceAssetList(item.assets);
  const names = (item.kind === "list"
    ? referenceNames(node, item, { checkAssets: true })
    : (Array.isArray(item.names) ? item.names : [])).filter(Boolean);
  const remaining = assets.map((asset) => ({ asset }));
  const pairs = names.map((raw) => ({ asset: null, name: String(raw || "").trim() }))
    .filter((pair) => pair.name);
  // First pair every asset that names itself, so a partially generated set keeps
  // Bob's picture on Bob's card even when Ada's has not been made yet.
  for (const pair of pairs) {
    const at = remaining.findIndex(({ asset }) =>
      String(asset?.name || "").trim() === pair.name);
    if (at >= 0) pair.asset = remaining.splice(at, 1)[0].asset;
  }
  // An asset whose name is not a writer-facing name (the saved prompt strings)
  // cannot identify its card, so fill the remaining names in published order.
  for (const pair of pairs) {
    if (pair.asset) continue;
    const at = remaining.findIndex(({ asset }) =>
      !String(asset?.name || "").trim() || looksLikePromptName(asset.name));
    if (at < 0) break;
    pair.asset = remaining.splice(at, 1)[0].asset;
  }
  for (const entry of remaining) {
    pairs.push({ asset: entry.asset, name: referenceAssetName(entry.asset, item.label) });
  }
  return pairs;
}

// Storyboards belong to shots, so their cards follow the Shot List rather than
// the files that happen to be on disk. A shot without a keyframe keeps its place.
function referenceStoryboardPairs(node, item) {
  const assets = referenceAssetList(item.assets);
  const shots = Array.isArray(node?._h3t?.project?.shots) ? node._h3t.project.shots : [];
  if (!shots.length) {
    return assets.map((asset) => ({
      asset,
      name: referenceAssetName(asset, item.label || "Shot"),
    }));
  }
  const remaining = assets.map((asset) => ({ asset }));
  const keyed = remaining.some(({ asset }) => String(asset?.shot_id || "").trim());
  const pairs = [];
  for (const shot of shots) {
    const id = String(shot?.id || "").trim();
    const label = String(shot?.label || id || "Shot").trim();
    let at = remaining.findIndex(({ asset }) =>
      String(asset?.shot_id || "").trim() === id
      || String(asset?.name || "").trim() === label);
    // Keyframes are saved in shot order, so an older file with no shot ids still
    // pairs with the shot in that position. A keyed set is matched only by id:
    // one missing keyframe may not borrow the next shot's picture.
    if (at < 0 && !keyed) at = 0;
    const found = at >= 0 ? remaining.splice(at, 1)[0] : null;
    // The shot id travels with the card even when it has no picture yet, so a
    // stored image can fill this exact storyboard rather than its label.
    pairs.push({ asset: found?.asset || null, name: label, shotId: id });
  }
  for (const entry of remaining) {
    pairs.push({
      asset: entry.asset,
      name: referenceAssetName(entry.asset, "Shot"),
      shotId: String(entry.asset?.shot_id || "").trim(),
    });
  }
  return pairs;
}

function referenceCardsForItem(node, item) {
  return item.key === "keyframes"
    ? referenceStoryboardPairs(node, item)
    : referenceListPairs(node, item);
}

function referenceRegenerateButton(node, item, asset, name) {
  const key = item.key === "keyframes" ? "storyboards" : item.key;
  if (!["character_list", "prop_list", "location_list", "storyboards"].includes(key)) return null;
  const targetName = key === "storyboards"
    ? String(asset?.shot_id || name || "").trim()
    : String(name || "").trim();
  if (!targetName) return null;
  const hour = key === "location_list"
    ? String(asset?.time_of_day || "").trim().toUpperCase() : "";
  const target = hour ? `${key}:${targetName}@${hour}` : `${key}:${targetName}`;
  const regen = el("button", "h3t-ref-regen", "↻");
  regen.type = "button";
  regen.title = `Regenerate ${targetName}${hour ? ` at ${hour}` : ""} with a new seed`;
  regen.setAttribute("aria-label", `Regenerate ${targetName}`);
  regen.addEventListener("pointerdown", (event) => event.stopPropagation());
  regen.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    void queueNodeAction(node, "asset", target);
  });
  regen.addEventListener("dblclick", (event) => event.stopPropagation());
  return regen;
}

// A character or prop picture can be redrawn from itself with a written
// instruction. Places are not offered: their card is an orbit video, not one
// still, so an edit would have to rebuild the clip as well.
const ASSET_EDIT_LIMIT = 300;

function assetEditTarget(item, asset, name) {
  if (!asset || !String(asset.url || "").trim()) return null;
  if (!["character_list", "prop_list"].includes(item?.key)) return null;
  const label = String(name || asset.name || "").trim();
  if (!label) return null;
  return { key: item.key, name: label };
}

function assetRevertTarget(item, asset, name) {
  if (!Array.isArray(asset?.edit_history) || !asset.edit_history.length) return null;
  return assetEditTarget(item, asset, name);
}

function assetRevertAction(target) {
  if (!target?.key || !target?.name) return "";
  return JSON.stringify({ key: target.key, name: target.name });
}

function assetRevertMessage(asset) {
  const history = Array.isArray(asset?.edit_history) ? asset.edit_history : [];
  const previous = history[history.length - 1] || {};
  const label = String(previous.label || "").trim() || "previous picture";
  return `The ${label} will come back to this card. The edited picture is removed.`;
}

function assetEditAction(target, instruction) {
  const text = String(instruction || "").replace(/\s+/g, " ").trim().slice(0, ASSET_EDIT_LIMIT);
  if (!target?.key || !target?.name || !text) return "";
  // The edit is locked to full strength, so the payload carries no strength.
  return JSON.stringify({
    key: target.key,
    name: target.name,
    instruction: text,
  });
}

function openAssetEdit(node, target) {
  const state = node?._h3t;
  if (!state?.editDialog || !target) return;
  state.editTarget = target;
  if (state.editTitle) state.editTitle.textContent = `Edit ${target.name}`;
  if (state.editInput) {
    state.editInput.value = "";
    state.editInput.placeholder = "e.g. Remove the hand from the image";
  }
  if (state.editStatus) state.editStatus.textContent = "";
  state.editDialog.dataset.open = "1";
  state.editInput?.focus?.();
}

function closeAssetEdit(node) {
  const state = node?._h3t;
  if (!state?.editDialog) return;
  state.editDialog.dataset.open = "0";
  state.editTarget = null;
}

async function applyAssetEdit(node) {
  const state = node?._h3t;
  const target = state?.editTarget;
  if (!state || !target) return;
  const instruction = String(state.editInput?.value || "").replace(/\s+/g, " ").trim();
  if (!instruction) {
    if (state.editStatus) {
      state.editStatus.textContent = "Type an instruction first, for example: remove the hand from the image.";
    }
    state.editInput?.focus?.();
    return;
  }
  const payload = assetEditAction(target, instruction);
  if (!payload) {
    if (state.editStatus) state.editStatus.textContent = "The instruction could not be read.";
    return;
  }
  closeAssetEdit(node);
  await queueNodeAction(node, "asset_edit", payload);
}

function referenceEditButton(node, item, asset, name) {
  const target = assetEditTarget(item, asset, name);
  if (!target) return null;
  const button = el("button", "h3t-ref-edit", "✎");
  button.type = "button";
  button.title = `Edit ${target.name} with an instruction`;
  button.setAttribute("aria-label", button.title);
  button.addEventListener("pointerdown", (event) => event.stopPropagation());
  button.addEventListener("dblclick", (event) => event.stopPropagation());
  button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    openAssetEdit(node, target);
  });
  return button;
}

function referenceRevertButton(node, item, asset, name) {
  const target = assetRevertTarget(item, asset, name);
  if (!target) return null;
  const button = el("button", "h3t-ref-revert", "↶");
  button.type = "button";
  button.title = `Undo the last edit on ${target.name}`;
  button.setAttribute("aria-label", button.title);
  button.addEventListener("pointerdown", (event) => event.stopPropagation());
  button.addEventListener("dblclick", (event) => event.stopPropagation());
  button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    // Undo changes what the card shows, so a single click must ask first
    // and name the picture that takes the edited one's place.
    openConfirm(node, {
      title: `Undo the last edit on ${target.name}?`,
      body: assetRevertMessage(asset),
      confirmLabel: "Undo",
      onConfirm: () => {
        closeConfirm(node);
        const payload = assetRevertAction(target);
        if (payload) void queueNodeAction(node, "asset_revert", payload);
      },
    });
  });
  return button;
}

// The card a folder click fills: one list entry (a place also at its hour) or
// one shot's storyboard. Anything else is not a stored image this editor owns.
function referenceUploadTarget(item, asset, name, shotId = "") {
  const key = item.key === "keyframes" ? "storyboards" : item.key;
  if (!["character_list", "prop_list", "location_list", "storyboards"].includes(key)) return null;
  const targetName = key === "storyboards"
    ? String(asset?.shot_id || shotId || name || "").trim()
    : String(name || "").trim();
  if (!targetName) return null;
  const hour = key === "location_list"
    ? String(asset?.time_of_day || "").trim().toUpperCase() : "";
  return { key, name: targetName, hour };
}

function setReferenceUploadStatus(node, target, message) {
  const key = target.key === "storyboards" ? "storyboards" : "references";
  const status = node._h3t?.generateStatus?.[key];
  if (status) status.textContent = message;
}

// Load a stored image for one card: the original is only read, and the server
// writes its own copy into the project folder before publishing the card.
async function uploadReferenceImage(node, target, file) {
  const state = node._h3t;
  const project = state?.project;
  if (!project) return;
  if (!String(project.project_path || "").trim()) {
    setReferenceUploadStatus(node, target, "Save this project to a folder before loading a reference image.");
    return;
  }
  if (typeof api.fetchApi !== "function") {
    setReferenceUploadStatus(node, target, "Loading reference images is unavailable in this frontend.");
    return;
  }
  setReferenceUploadStatus(node, target, `Loading ${target.name}...`);
  try {
    const form = new FormData();
    form.append("image", file, file.name || "reference.png");
    form.append("node_id", String(node.id || ""));
    form.append("key", target.key);
    form.append("name", target.name);
    if (target.hour) form.append("hour", target.hour);
    form.append("project", JSON.stringify(project));
    form.append("settings", JSON.stringify(collectProjectSettings(node)));
    const response = await api.fetchApi("/film_auteur_studio/reference_upload", {
      method: "POST",
      body: form,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok || payload?.error) {
      throw new Error(payload?.error || `Could not load the image (${response.status}).`);
    }
    setReferenceUploadStatus(node, target, `Loaded ${target.name}.`);
  } catch (error) {
    console.error("[FilmAuteurStudio] reference image upload failed", error);
    setReferenceUploadStatus(node, target, String(error?.message || error));
  }
}

// A hero prop mesh: a hand-made .glb copied into the project's meshes folder,
// then read back through the node's own route, so the tab draws the same file
// the depth pass reads. The picker is the browser's own file dialog.
function chooseMeshFile(node) {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = ".glb,model/gltf-binary";
    input.style.display = "none";
    input.addEventListener("change", () => {
      const file = input.files?.[0];
      input.remove?.();
      resolve(file || null);
    });
    // Cancelling the browser fires no change event, so the input is dropped
    // here instead of being left behind in the node's root.
    input.addEventListener("cancel", () => { input.remove?.(); resolve(null); });
    node._h3t?.root?.appendChild?.(input);
    input.click();
  });
}

function blockingMeshSource(node) {
  return {
    async fetchBytes(path) {
      if (typeof api?.fetchApi !== "function") {
        throw new Error("reading a mesh needs the studio's server");
      }
      const response = await api.fetchApi(
        `/film_auteur_studio/mesh?path=${encodeURIComponent(path)}`,
      );
      if (!response.ok) {
        throw new Error(`the mesh could not be read (${response.status})`);
      }
      return response.arrayBuffer();
    },
    async importFile() {
      const file = await chooseMeshFile(node);
      if (!file) return null;
      if (typeof api?.fetchApi !== "function") {
        throw new Error("importing a mesh needs the studio's server");
      }
      const form = new FormData();
      form.append("mesh", file, file.name || "hero.glb");
      form.append("name", file.name || "hero.glb");
      form.append("project", JSON.stringify(node?._h3t?.project || {}));
      const response = await api.fetchApi("/film_auteur_studio/mesh_upload", {
        method: "POST",
        body: form,
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok || payload?.error) {
        throw new Error(
          payload?.error || `Could not import the mesh (${response.status}).`,
        );
      }
      return payload.path || "";
    },
  };
}

// A 360 capture: a still, equirectangular picture copied into the project's
// backdrops folder, then read back through the node's own route. The tab draws
// it on its sphere and the depth pass's colour frame samples the same file.
function chooseBackdropFile(node) {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = ".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp";
    input.style.display = "none";
    input.addEventListener("change", () => {
      const file = input.files?.[0];
      input.remove?.();
      resolve(file || null);
    });
    input.addEventListener("cancel", () => { input.remove?.(); resolve(null); });
    node._h3t?.root?.appendChild?.(input);
    input.click();
  });
}

function blockingBackdropSource(node) {
  return {
    url(path) {
      return `/film_auteur_studio/backdrop?path=${encodeURIComponent(path)}`;
    },
    async importFile() {
      const file = await chooseBackdropFile(node);
      if (!file) return null;
      if (typeof api?.fetchApi !== "function") {
        throw new Error("importing a 360 capture needs the studio's server");
      }
      const form = new FormData();
      form.append("image", file, file.name || "backdrop.jpg");
      form.append("name", file.name || "backdrop.jpg");
      form.append("project", JSON.stringify(node?._h3t?.project || {}));
      const response = await api.fetchApi("/film_auteur_studio/backdrop_upload", {
        method: "POST",
        body: form,
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok || payload?.error) {
        throw new Error(
          payload?.error || `Could not import the 360 capture (${response.status}).`,
        );
      }
      return payload.path || "";
    },
  };
}

// The "Load local voice file..." choice: a native file browser picks one audio
// file from this machine, and the server copies it into ComfyUI's input folder,
// where it joins the local choices like any other stored reference.
function chooseVoiceReference(node, onFile) {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = "audio/*,.wav,.mp3,.flac,.ogg,.m4a,.aac,.opus";
  input.style.display = "none";
  input.addEventListener("change", () => {
    const file = input.files?.[0];
    input.remove?.();
    if (file) onFile(file);
  });
  // Cancelling the browser fires no change event, so the hidden input is
  // dropped here instead of being left behind in the node's root.
  input.addEventListener("cancel", () => input.remove?.());
  node._h3t?.root?.appendChild?.(input);
  input.click();
}

// A screenplay or audio source is copied into the project folder by the node's
// own route. The original on disk is never moved or rewritten.
async function uploadSourceFile(node, mode, file, onLoaded, onError, slot = "script") {
  const state = node?._h3t;
  const fail = (message) => {
    console.warn("[FilmAuteurStudio] source file upload failed", message);
    onError?.(String(message || "Could not load the source file."));
  };
  if (!state?.project) {
    fail("The project is not loaded.");
    return;
  }
  if (typeof api.fetchApi !== "function") {
    fail("Loading source files is unavailable in this frontend.");
    return;
  }
  try {
    const form = new FormData();
    form.append("file", file, file?.name || "source");
    form.append("kind", String(mode || ""));
    form.append("slot", String(slot || "script"));
    form.append("node_id", String(node.id || ""));
    form.append("project", JSON.stringify({
      project_path: state.project.project_path || "",
    }));
    const response = await api.fetchApi("/film_auteur_studio/source_upload", {
      method: "POST",
      body: form,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok || payload?.error) {
      throw new Error(payload?.error || `Could not load the source file (${response.status}).`);
    }
    if (!payload?.file) throw new Error("The server did not store the source file.");
    onLoaded?.(payload);
  } catch (error) {
    fail(error?.message || error);
  }
}

function chooseSourceFile(node, mode, onLoaded, onError, slot = "script") {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = mode === "text"
    ? ".txt,.md,.markdown,.fountain,.text,text/plain"
    : ".wav,.mp3,.flac,.ogg,.m4a,.aac,.opus,audio/*";
  input.style.display = "none";
  input.addEventListener("change", () => {
    const file = input.files?.[0];
    input.remove?.();
    if (file) void uploadSourceFile(node, mode, file, onLoaded, onError, slot);
  });
  node._h3t?.root?.appendChild?.(input);
  input.click();
}

async function uploadVoiceReference(node, name, file, onLoaded, onError) {
  const state = node?._h3t;
  const fail = (message) => {
    console.warn("[FilmAuteurStudio] voice reference upload failed", message);
    onError?.(String(message || "Could not load the voice file."));
  };
  if (!state?.project) {
    fail("The project is not loaded.");
    return;
  }
  if (typeof api.fetchApi !== "function") {
    fail("Loading voice files is unavailable in this frontend.");
    return;
  }
  try {
    const form = new FormData();
    form.append("audio", file, file?.name || "voice.wav");
    form.append("node_id", String(node.id || ""));
    form.append("name", String(name || ""));
    form.append("project", JSON.stringify({
      project_path: state.project.project_path || "",
    }));
    const response = await api.fetchApi("/film_auteur_studio/voice_upload", {
      method: "POST",
      body: form,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok || payload?.error) {
      throw new Error(payload?.error || `Could not load the voice file (${response.status}).`);
    }
    const audioRef = String(payload?.audio_ref || "");
    if (!audioRef) throw new Error("The server did not store the voice file.");
    if (Array.isArray(payload.audio_options)) state.audioOptions = payload.audio_options;
    onLoaded?.(audioRef, file);
  } catch (error) {
    fail(error?.message || error);
  }
}

function chooseReferenceImage(node, target) {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = "image/*";
  input.style.display = "none";
  input.addEventListener("change", () => {
    const file = input.files?.[0];
    input.remove?.();
    if (file) void uploadReferenceImage(node, target, file);
  });
  node._h3t?.root?.appendChild?.(input);
  input.click();
}

function referenceUploadButton(node, item, asset, name, shotId = "") {
  const target = referenceUploadTarget(item, asset, name, shotId);
  if (!target) return null;
  const button = el("button", "h3t-ref-upload", "📁");
  button.type = "button";
  button.title = `Load a stored image for ${target.name}${target.hour ? ` at ${target.hour}` : ""}`;
  button.setAttribute("aria-label", button.title);
  button.addEventListener("pointerdown", (event) => event.stopPropagation());
  button.addEventListener("dblclick", (event) => event.stopPropagation());
  button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    chooseReferenceImage(node, target);
  });
  return button;
}

function locationNameKey(value) {
  return String(value || "")
    .toUpperCase()
    .replace(/^THE\s+/, "")
    .replace(/\s+ENVIRONMENT$/, "")
    .replace(/^(?:INT\.?\/EXT\.?|EXT\.?\/INT\.?|INT\.?|EXT\.?|I\/E\.?|EST\.?)\s+/, "")
    .replace(/[^A-Z0-9]+/g, " ")
    .trim();
}

function locationIntExtMap(node) {
  const map = new Map();
  const add = (name, where) => {
    const key = locationNameKey(name);
    const prefix = /^(INT|EXT)$/.exec(String(where || "").trim().toUpperCase().replace(/\.$/, ""));
    if (!key || !prefix || map.has(key)) return;
    map.set(key, prefix[1]);
  };
  for (const entry of readJsonList(node, "write_locations_json")) {
    add(entry?.name, entry?.int_ext);
  }
  // A place the screenplay introduced rather than the authored list still
  // takes its prefix from the scene heading the planner recorded for it.
  for (const shot of node?._h3t?.project?.shots || []) {
    const place = scenePlaceForShot(shot);
    const slug = /^(INT\.|EXT\.|INT\.\/EXT\.|EXT\.\/INT\.|I\/E\.|EST\.)/i.exec(place);
    if (!slug || slug[1].toUpperCase().startsWith("EST")) continue;
    add(
      place.slice(slug[0].length),
      slug[1].toUpperCase().startsWith("EXT") ? "EXT" : "INT",
    );
  }
  return map;
}

function locationAssetLabel(name, where) {
  const base = String(name || "").trim();
  const prefix = String(where || "").trim().toUpperCase().replace(/\.$/, "");
  if (!base || !/^(?:INT|EXT)$/.test(prefix)) return base;
  return /^(?:INT|EXT)\.?\s/i.test(base) ? base : `${prefix}. ${base}`;
}

function buildReferenceCard(node, item, pair, voiceContext, locationContext = null) {
  const asset = pair.asset;
  const baseName = String(pair.name || item.label || prettyName(item.key) || "").trim();
  const where = item.key === "location_list"
    ? (locationContext?.get(locationNameKey(baseName))
      || String(asset?.int_ext || "").trim().toUpperCase())
    : "";
  const name = item.key === "location_list" ? locationAssetLabel(baseName, where) : baseName;
  const card = el("div", "h3t-ref");
  card.dataset.key = item.key;
  card.dataset.name = baseName;
  if (asset?.time_of_day) {
    card.dataset.hour = String(asset.time_of_day).trim().toUpperCase();
  }
  if (pair.shotId) card.dataset.shot = String(pair.shotId).trim();
  const thumb = el("div", "h3t-ref-thumb");
  if (asset) {
    const source = referenceAssetVideo(asset);
    const poster = referenceAssetPoster(asset);
    const isVideo = asset.kind === "video" || Boolean(source);
    if (isVideo && source) {
      const video = el("video", "h3t-ref-video");
      video.src = source;
      if (poster && poster !== source && !/\.(mp4|webm|mov|m4v)(?:[?#]|$)/i.test(poster)) video.poster = poster;
      video.muted = true;
      video.loop = true;
      video.playsInline = true;
      video.preload = "metadata";
      video.setAttribute("aria-label", name);
      thumb.appendChild(video);
      thumb.appendChild(el("span", "h3t-ref-play", "▶"));
    } else {
      const image = el("img", "");
      image.src = poster;
      image.alt = name;
      image.loading = "lazy";
      thumb.appendChild(image);
    }
    card.dataset.clickable = "1";
    card.title = `${name} · click to view fullscreen`;
    card.addEventListener("click", (event) => {
      if (event.target?.closest?.("button,select,audio,input,textarea,.h3t-voice")) return;
      openLightbox(node, {
        ...item,
        ...asset,
        label: name,
        kind: isVideo ? "video" : (asset.kind || "image"),
      });
    });
    const regen = referenceRegenerateButton(node, item, asset, baseName);
    if (regen) thumb.appendChild(regen);
    if (Number(asset.count) > 1) thumb.appendChild(el("span", "h3t-ref-badge", `×${asset.count}`));
  } else {
    card.title = `${name} · not generated yet`;
    const placeholder = el("div", "h3t-ref-placeholder");
    placeholder.appendChild(el("span", "", "Not generated"));
    thumb.appendChild(placeholder);
  }
  const upload = referenceUploadButton(node, item, asset, baseName, pair.shotId);
  if (upload) {
    thumb.className = `${thumb.className} has-upload`.trim();
    thumb.appendChild(upload);
  }
  const meta = el("div", "h3t-ref-meta");
  meta.appendChild(el("b", "", name));
  const revert = referenceRevertButton(node, item, asset, baseName);
  if (revert) meta.appendChild(revert);
  const edit = referenceEditButton(node, item, asset, baseName);
  if (edit) meta.appendChild(edit);
  card.appendChild(thumb);
  card.appendChild(meta);
  if (item.key === "location_list" && asset?.room_view_url) {
    // The reverse empty view is a second picture of the same room, kept on
    // the place card so a two-sided set is visible without opening files.
    const room = el("div", "h3t-ref-room-views");
    room.appendChild(el("span", "", "Reverse empty view"));
    const image = el("img", "");
    image.src = String(asset.room_view_url);
    image.alt = `${name} reverse empty view`;
    image.loading = "lazy";
    room.appendChild(image);
    card.appendChild(room);
  }
  if (item.key === "character_list") {
    const voice = buildCharacterVoice(node, asset, voiceContext);
    if (voice) card.appendChild(voice);
  }
  if (item.key === "prop_list") {
    // Every prop row gets the pick, with or without a generated picture: the
    // choice is saved with the project, not with the image.
    const standIn = buildPropStandIn(node, baseName);
    if (standIn) card.appendChild(standIn);
  }
  return card;
}

function buildReferenceGroup(node, item) {
  const group = el("section", "h3t-ref-group");
  group.dataset.key = item.key;
  const head = el("div", "h3t-ref-head");
  head.appendChild(el("b", "", item.label || prettyName(item.key)));
  const pairs = referenceCardsForItem(node, item);
  group.appendChild(head);
  const grid = el("div", "h3t-refs");
  if (!pairs.length) {
    grid.appendChild(el("div", "h3t-ref-empty",
      referenceEmptyText(item, item.kind === "list" ? "No entries in this list" : "Nothing generated yet")));
  }
  const voiceContext = item.key === "character_list" ? characterVoiceContext(node) : null;
  const locationContext = item.key === "location_list" ? locationIntExtMap(node) : null;
  for (const pair of pairs) grid.appendChild(buildReferenceCard(node, item, pair, voiceContext, locationContext));
  group.appendChild(grid);
  return group;
}

function referenceTabSignature(node, tab, items) {
  const notice = node?._h3t?.referenceNotice;
  // Every card reads only these merged items, so an unchanged status publish
  // keeps the elements and their video and image requests alive.
  const shots = (node?._h3t?.project?.shots || []).map((shot) => [
    shot?.id, shot?.label, shot?.heading,
  ]);
  return JSON.stringify({
    notice: notice && notice.tab === tab ? notice : null,
    items,
    shots,
  });
}

function renderReferenceTab(node, tab, host) {
  if (!host) return;
  const items = referenceItemsForTab(node, tab);
  const signature = referenceTabSignature(node, tab, items);
  const hasCards = host.firstChild || (host.children && host.children.length);
  if (host.dataset?.referenceTab === signature && hasCards) return;
  host.textContent = "";
  if (host.dataset) host.dataset.referenceTab = signature;
  const notice = node._h3t?.referenceNotice;
  if (notice && notice.tab === tab) host.appendChild(buildReferenceNotice(node, notice));
  for (const item of items) {
    host.appendChild(buildReferenceGroup(node, item));
  }
}

function openLightbox(node, item) {
  const state = node._h3t;
  if (!state?.lightbox) return;
  const videoUrl = String(item.reference_video_url || item.video_url || "");
  const isVideo = item.kind === "video" || Boolean(videoUrl);
  if (isVideo && videoUrl) {
    state.lightboxImg.removeAttribute("src");
    state.lightboxImg.style.display = "none";
    state.lightboxVideo.src = videoUrl;
    state.lightboxVideo.style.display = "block";
    state.lightboxVideo.load?.();
  } else {
    state.lightboxVideo.pause?.();
    state.lightboxVideo.removeAttribute("src");
    state.lightboxVideo.style.display = "none";
    state.lightboxImg.src = item.url || videoUrl;
    state.lightboxImg.style.display = "block";
  }
  const suffix = item.kind === "image360" ? " · equirectangular 360" : "";
  const dimensions = Number(item.width) && Number(item.height)
    ? ` · ${item.width}×${item.height}` : "";
  const frames = Number(item.count) > 1 ? ` · ${item.count} frames` : "";
  state.lightboxCaption.textContent = `${item.label || "Reference"}${dimensions}${frames}${suffix}`;
  state.lightbox.dataset.open = "1";
  // One handler per node: opening another asset replaces the old one.
  if (state.lightboxKey) document.removeEventListener("keydown", state.lightboxKey, true);
  state.lightboxKey = (event) => {
    if (event.key === "Escape") closeLightbox(node);
  };
  document.addEventListener("keydown", state.lightboxKey, true);
}

function closeLightbox(node) {
  const state = node._h3t;
  if (!state?.lightbox) return;
  state.lightbox.dataset.open = "0";
  state.lightboxImg.removeAttribute("src");
  state.lightboxVideo?.pause?.();
  state.lightboxVideo?.removeAttribute("src");
  if (state.lightboxKey) document.removeEventListener("keydown", state.lightboxKey, true);
  state.lightboxKey = null;
}

// ---------------------------------------------------------------------------
// Playback and transport.

function setPlayhead(node, seconds, write = true) {
  const state = node._h3t;
  if (!state?.project) return;
  state.project.playhead = round3(clamp(
    Number(seconds) || 0, 0, exportTimelineDuration(state.project, node),
  ));
  updateHeader(node);
  updateMonitor(node);
  scheduleDraw(node);
  if (write) scheduleWrite(node);
}

function stopPlayback(node, write = true) {
  const state = node._h3t;
  state.playing = false;
  if (state.playHandle) cancelAnimationFrame(state.playHandle);
  state.playHandle = null;
  for (const video of state.screenVideos || []) video.pause();
  state.screenAudio?.pause();
  if (write) scheduleWrite(node);
  updateHeader(node);
}

function playbackTick(node, timestamp) {
  const state = node._h3t;
  if (!state.playing) return;
  const last = state.lastPlayTime || timestamp;
  state.lastPlayTime = timestamp;
  const delta = Math.min(0.25, Math.max(0, (timestamp - last) / 1000));
  const next = (state.project.playhead || 0) + delta;
  const total = exportTimelineDuration(state.project, node);
  if (next >= total) {
    state.project.playhead = total;
    stopPlayback(node, true);
    updateHeader(node);
    updateMonitor(node);
    drawTimeline(node);
    return;
  }
  state.project.playhead = round3(next);
  updateHeader(node);
  updateMonitor(node);
  drawTimeline(node);
  state.playHandle = requestAnimationFrame((time) => playbackTick(node, time));
}

function togglePlayback(node) {
  const state = node._h3t;
  if (state.playing) {
    stopPlayback(node, true);
    return;
  }
  resumeMonitorAudio(state);
  if ((state.project.playhead || 0) >= exportTimelineDuration(state.project, node)) {
    state.project.playhead = 0;
  }
  state.playing = true;
  state.lastPlayTime = 0;
  updateHeader(node);
  updateMonitor(node);
  state.playHandle = requestAnimationFrame((time) => playbackTick(node, time));
}

function stepFrames(node, count) {
  const state = node._h3t;
  const fps = Number(state.project.fps) || 24;
  stopPlayback(node, false);
  setPlayhead(node, (state.project.playhead || 0) + count / fps, true);
}

function toggleMonitorFullscreen(node) {
  const state = node._h3t;
  const target = state.screen;
  if (!target?.requestFullscreen) {
    state.screen.dataset.expanded = state.screen.dataset.expanded === "1" ? "0" : "1";
    return;
  }
  if (document.fullscreenElement) document.exitFullscreen?.();
  else target.requestFullscreen?.()?.catch?.(() => {});
}

// The node's DOM widget is mounted on the LiteGraph canvas, whose transform
// would keep a position:fixed child inside the node. Moving the studio into a
// body-level host lets it cover ComfyUI without rebuilding the UI or losing
// playback, selections or focus.
function toggleStudioExpanded(node) {
  const state = node?._h3t;
  if (!state?.root) return;
  if (state.studioHost) {
    collapseStudioExpanded(node);
    return;
  }
  const parent = state.root.parentNode;
  if (!parent) return;
  // The overlay restores every control the launch card hides.
  setStudioCollapsed(node, false);
  const host = el("div", "h3t-expanded");
  host.dataset.role = "expanded-studio";
  state.studioHome = { parent, nextSibling: state.root.nextSibling || null };
  state.studioHost = host;
  // Hide the node's DOM widget while its element lives in the overlay. ComfyUI
  // remounts a visible widget element on a visibility change; hidden keeps it
  // from pulling the studio back onto the canvas mid-expansion.
  if (state.domWidget) state.domWidget.hidden = true;
  host.appendChild(state.root);
  document.body.appendChild(host);
  state.root.dataset.expanded = "1";
  state.expandButton?.setAttribute("aria-pressed", "true");
  state.expandButton?.setAttribute("title", "Return the studio to its node");
  state.expandButton?.setAttribute("aria-label", "Return the studio to its node");
  state.expandKey = (event) => {
    // Escape closes the topmost dialog first; the expansion is the fallback.
    const dialogOpen = state.lightbox?.dataset.open === "1"
      || state.help?.dataset.open === "1"
      || state.manager?.dataset.open === "1"
      || state.confirmDialog?.dataset.open === "1"
      || state.editDialog?.dataset.open === "1"
      || state.dirDialog?.dataset.open === "1";
    if (event.key !== "Escape" || event.defaultPrevented
        || dialogOpen || document.fullscreenElement) return;
    event.preventDefault();
    collapseStudioExpanded(node);
  };
  // Capture runs while a dialog opened later in this expansion is still open;
  // it can close its own Escape before this fallback sees a clean keypress.
  document.addEventListener("keydown", state.expandKey, true);
  state.expandButton?.focus?.();
  updateStudioProgressView(node);
  requestAnimationFrame(() => scheduleDraw(node));
}

function collapseStudioExpanded(node) {
  const state = node?._h3t;
  if (!state?.studioHost) return;
  const { studioHost: host, studioHome: home } = state;
  state.studioHost = null;
  state.studioHome = null;
  if (state.expandKey) {
    document.removeEventListener?.("keydown", state.expandKey, true);
    state.expandKey = null;
  }
  state.root.dataset.expanded = "0";
  if (state.domWidget) state.domWidget.hidden = false;
  state.expandButton?.setAttribute("aria-pressed", "false");
  state.expandButton?.setAttribute("title", "Expand the studio to fill the window");
  state.expandButton?.setAttribute("aria-label", "Expand the studio to fill the window");
  if (home?.parent) {
    if (home.nextSibling && home.nextSibling.parentNode === home.parent) {
      home.parent.insertBefore(state.root, home.nextSibling);
    } else {
      home.parent.appendChild(state.root);
    }
  }
  host.remove();
  // Back on the canvas the node is a launch card again.
  setStudioCollapsed(node, true);
  updateStudioProgressView(node);
  requestAnimationFrame(() => scheduleDraw(node));
}

// Without the overlay the node body is only a launch card: the studio controls
// hide and the large button fills the small rectangle. The node size follows
// the button, so the card cannot stretch into the old full-editor body.
function setStudioCollapsed(node, collapsed) {
  const state = node?._h3t;
  if (!state?.root) return;
  const next = Boolean(collapsed);
  if (next && state.studioHost) return;
  state.collapsed = next;
  state.root.dataset.collapsed = next ? "1" : "0";
  if (state.launchButton) state.launchButton.hidden = !next;
  // The monitors only poll while the studio is open; the launch card and the
  // canvas node behind it need no readings.
  if (next) stopSystemMonitors(node);
  else startSystemMonitors(node);
  if (!next) return;
  if (typeof node.setSize === "function") node.setSize(studioLaunchSize(node));
  // The card is a fixed launch target, not a resizable editor body.
  node.resizable = false;
  if (node.flags) node.flags.resizable = false;
  app.graph?.setDirtyCanvas?.(true, true);
}

// A compact percentage ring mirrors the progress bars the expanded studio or
// a fullscreen monitor covers. It follows ComfyUI's node progress and the H3
// engine's own per-shot step events.
function updateStudioProgressView(node) {
  const state = node?._h3t;
  const ring = state?.progressRing;
  if (!ring) return;
  const fullscreen = Boolean(state.screen && document.fullscreenElement === state.screen);
  const host = fullscreen ? state.screen : state.root;
  if (host && ring.parentNode !== host) host.appendChild(ring);
  const visible = Boolean(state.progress?.active)
    && (Boolean(state.studioHost) || fullscreen);
  ring.dataset.visible = visible ? "1" : "0";
  updateQueueNextView(node);
}

function setStudioProgress(node, ratio) {
  const state = node?._h3t;
  if (!state?.progress) return;
  const pct = Math.round(clamp(Number(ratio) || 0, 0, 1) * 100);
  clearTimeout(state.progress.hideTimer);
  state.progress.hideTimer = 0;
  state.progress.active = true;
  state.progress.value = pct;
  if (state.progressLabel) state.progressLabel.textContent = `${pct}%`;
  if (state.progressValue) {
    state.progressValue.style.strokeDashoffset = String(100 - pct);
  }
  if (state.progressRing) {
    state.progressRing.setAttribute("aria-valuenow", String(pct));
    state.progressRing.setAttribute("aria-valuetext", `${pct}%`);
  }
  updateStudioProgressView(node);
  updateAssetProgressBar(node, pct / 100);
}

function finishStudioProgress(node) {
  const state = node?._h3t;
  if (!state?.progress?.active) return;
  setStudioProgress(node, 1);
  state.progress.hideTimer = setTimeout(() => hideStudioProgress(node), 1400);
}

function hideStudioProgress(node) {
  const state = node?._h3t;
  if (!state?.progress) return;
  clearTimeout(state.progress.hideTimer);
  state.progress.hideTimer = 0;
  state.progress.active = false;
  updateStudioProgressView(node);
}

function formatExportEta(seconds) {
  const total = Math.max(0, Math.ceil(Number(seconds) || 0));
  if (total < 60) return `${total}s`;
  const minutes = Math.floor(total / 60);
  const rest = total % 60;
  return rest ? `${minutes}m ${rest}s` : `${minutes}m`;
}

function exportProgressText(progress) {
  const phase = String(progress.phase || "");
  const frame = Math.max(0, Number(progress.frame) || 0);
  const total = Math.max(0, Number(progress.total) || 0);
  const value = Math.max(0, Number(progress.value) || 0);
  let text = String(progress.message || "");
  if (!text) {
    if (phase === "preparing") text = "Preparing export...";
    else if (phase === "encoding") {
      text = total > 0
        ? `Encoding video — frame ${frame} of ${total}`
        : `Encoding video — ${frame} frame${frame === 1 ? "" : "s"}`;
    } else if (phase === "muxing") text = "Muxing audio...";
    else if (phase === "finalizing") text = "Finishing export...";
    else if (phase === "done") text = "Export complete.";
    else text = "Exporting film...";
  }
  if (phase === "encoding" && progress.startedAt && value > 0 && total > value) {
    const elapsed = (Date.now() - progress.startedAt) / 1000;
    if (elapsed > 0.2) {
      const remaining = elapsed * (total - value) / value;
      if (Number.isFinite(remaining) && remaining >= 1) {
        text += ` · ~${formatExportEta(remaining)} left`;
      }
    }
  }
  return text;
}

function renderExportProgress(node) {
  const state = node?._h3t;
  const bar = state?.exportProgressBar;
  if (!bar) return;
  const progress = state.exportProgress;
  const visible = Boolean(progress?.active);
  bar.hidden = !visible;
  bar.dataset.visible = visible ? "1" : "0";
  if (!visible) return;
  const value = Math.max(0, Number(progress.value) || 0);
  const total = Math.max(0, Number(progress.total) || 0);
  const ratio = total > 0 ? clamp(value / total, 0, 1) : 0;
  const pct = Math.round(ratio * 100);
  const text = exportProgressText(progress);
  bar.dataset.indeterminate = total > 0 ? "0" : "1";
  bar.setAttribute("aria-valuenow", String(total > 0 ? pct : 0));
  bar.setAttribute("aria-valuetext", total > 0 ? `${text} (${pct}%)` : text);
  if (state.exportProgressFill) {
    state.exportProgressFill.style.width = total > 0 ? `${pct}%` : "0%";
  }
  if (state.exportProgressPct) {
    state.exportProgressPct.textContent = total > 0 ? `${pct}%` : "…";
  }
  if (state.exportProgressText) state.exportProgressText.textContent = text;
}

function setExportProgress(node, progress) {
  const state = node?._h3t;
  if (!state) return;
  if (!progress || typeof progress !== "object" || progress.active === false) {
    state.exportProgress = null;
    renderExportProgress(node);
    return;
  }
  const value = Math.max(0, Number(progress.value) || 0);
  const total = Math.max(0, Number(progress.total) || 0);
  const frameValue = Number(progress.frame);
  const frame = Number.isFinite(frameValue)
    ? Math.max(0, Math.round(frameValue)) : Math.max(0, Math.round(value));
  const previous = state.exportProgress;
  const startedAt = previous?.startedAt || (value > 0 ? Date.now() : 0);
  state.exportProgress = {
    active: true,
    value,
    total,
    frame,
    phase: String(progress.phase || ""),
    message: String(progress.message || ""),
    startedAt: value > 0 ? startedAt : 0,
  };
  renderExportProgress(node);
  if (total > 0) setStudioProgress(node, value / total);
}

function clearExportProgress(node) {
  const state = node?._h3t;
  if (!state) return;
  state.exportProgress = null;
  renderExportProgress(node);
}

// A queued prompt's ui_action, shown as the short name this node uses on its
// tabs. The overlay names the process that runs after the current one.
function queueActionLabel(action) {
  const text = String(action || "").trim();
  if (!text) return "";
  const [word, ...parts] = text.split(":");
  const target = parts.join(":");
  const decode = (value) => {
    try {
      return decodeURIComponent(value);
    } catch (error) {
      return value;
    }
  };
  switch (word.toLowerCase()) {
    case "references": return "Assets";
    case "storyboards": return "Storyboards";
    case "blocking":
    case "blocking_build":
    case "blocking_regenerate": return "Camera setups";
    case "write": return "Screenplay";
    case "inspect":
    case "render":
    case "shots":
    case "render_shots": return "Shots";
    case "export": return "Export";
    case "reset":
      return target === "storyboards" ? "Storyboards reset" : "Assets reset";
    case "asset": {
      const name = decode(target.split(":").slice(1).join(":"));
      return name || "Asset";
    }
    case "asset_edit": return "Asset edit";
    case "asset_revert": return "Asset undo";
    case "voice": {
      const name = decode(target);
      return name ? `${name} voice` : "Voice";
    }
    case "shot": return "Shot render";
    case "regenerate": return "Shot regenerate";
    case "upscale": return "Upscale";
    case "dlss": return "DLSS";
    case "face": return "Face Detailer";
    case "split": return "Cut shot";
    case "find_cuts": return "Find cuts";
    default: return word.replace(/_/g, " ");
  }
}

// This node's prompts in ComfyUI's queue, in the order they will run.
function queuedPromptsForNode(node, queue) {
  const workflow = workflowId(node);
  if (!workflow) return { running: [], pending: [] };
  const mine = (item) => {
    const entry = item?.[2]?.[String(node?.id)];
    if (entry?.class_type !== NODE_TYPE) return false;
    return queuedPromptWorkflowId(item) === workflow;
  };
  return {
    running: (Array.isArray(queue?.queue_running) ? queue.queue_running : []).filter(mine),
    pending: (Array.isArray(queue?.queue_pending) ? queue.queue_pending : []).filter(mine),
  };
}

function queuedPromptAction(node, item) {
  return String(item?.[2]?.[String(node?.id)]?.inputs?.ui_action || "");
}

// A tracked run reaches the front of the queue: swap its tab text from
// "Queued..." to the running text. The queue read names the prompt that just
// started, so another node's prompt cannot update this tab.
async function markQueuedRunRunning(node, promptId = "") {
  const state = node?._h3t;
  const runs = state?.queuedRuns;
  if (!Array.isArray(runs) || !runs.length) return;
  try {
    const response = await api.fetchApi("/queue");
    if (!response.ok) return;
    const data = await response.json();
    if (!node._h3t) return;
    const { running } = queuedPromptsForNode(node, data);
    const wanted = String(promptId || "");
    const entry = (wanted
      ? running.find((item) => String(item?.[1] || "") === wanted)
      : null) || running[0] || null;
    const action = entry ? queuedPromptAction(node, entry) : "";
    if (!action) return;
    const index = runs.findIndex((run) => run?.action === action);
    if (index < 0) return;
    const run = runs.splice(index, 1)[0];
    run.started = true;
    if (run.status) run.status.textContent = run.running;
  } catch (error) {
    // A queue read that fails leaves "Queued..." in place. The run is still
    // tracked, so its next start can update the tab.
  }
}

function renderQueueNextItems(node) {
  const state = node?._h3t;
  if (!state) return;
  const entries = Array.isArray(state.queueNextEntries) ? state.queueNextEntries : [];
  if (state.queueNext?.dataset) {
    state.queueNext.dataset.items = entries.length ? "1" : "0";
  }
  const list = state.queueNextList;
  if (!list) return;
  list.textContent = "";
  for (const entry of entries) {
    const row = el("span", "h3t-queue-next-item", "");
    row.appendChild(el("span", "h3t-queue-next-item-label", entry.text));
    if (entry.task && entry.task.id) {
      const taskId = String(entry.task.id);
      const remove = el("button", "h3t-queue-next-cancel", "×");
      remove.type = "button";
      remove.dataset.taskId = taskId;
      remove.title = entry.running
        ? `Cancel ${entry.label} and continue the rest of the queue`
        : `Remove ${entry.label} from the queue`;
      remove.setAttribute?.("aria-label", remove.title);
      remove.addEventListener("click", (event) => {
        event.preventDefault?.();
        event.stopPropagation?.();
        void cancelQueuedTask(node, taskId);
      });
      row.appendChild(remove);
    }
    list.appendChild(row);
  }
}

function setQueueNext(node, labelOrList) {
  const state = node?._h3t;
  if (!state?.queueNext) return;
  const entries = [];
  for (const item of (Array.isArray(labelOrList) ? labelOrList : [labelOrList])) {
    const text = (item && typeof item === "object")
      ? String(item.text || item.label || "").trim()
      : String(item || "").trim();
    if (!text) continue;
    const task = item && typeof item === "object" ? item.task || null : null;
    entries.push({
      label: text.replace(/ \(running\)$/, ""),
      text,
      running: /\(running\)$/.test(text),
      task: task && task.id ? task : null,
    });
  }
  const labels = entries.map((entry) => entry.text);
  state.queueNextItems = labels;
  state.queueNextEntries = entries;
  state.queueNextLabel = entries.length ? entries[0].label : "";
  if (state.queueNextText) {
    if (!labels.length) state.queueNextText.textContent = "";
    else if (labels.length === 1 && !/\(running\)$/.test(labels[0])) {
      state.queueNextText.textContent = `Next in queue: ${state.queueNextLabel}`;
    } else {
      state.queueNextText.textContent = `Queue: ${labels.join(" → ")}`;
    }
  }
  renderQueueNextItems(node);
  updateQueueNextView(node);
}

function updateQueueNextView(node) {
  const state = node?._h3t;
  const box = state?.queueNext;
  if (!box) return;
  const fullscreen = Boolean(state.screen && document.fullscreenElement === state.screen);
  const host = fullscreen ? state.screen : state.root;
  if (host && box.parentNode !== host) host.appendChild(box);
  box.dataset.visible = state.queueNextLabel && (state.studioHost || fullscreen) ? "1" : "0";
}

// The process that runs after the current one. A blocking rebuild is outside
// the queue: while it waits for the job lock it is next, and while it holds
// the lock the first queued prompt is next.
function nextQueueLabel({ running = [], pending = [], job = "idle", actionLabel = () => "" } = {}) {
  if (job === "waiting") {
    return running.length || pending.length ? "Blocking" : "";
  }
  let item = null;
  if (job === "running") {
    item = running[0] || pending[0] || null;
  } else if (pending.length && running.length + pending.length > 1) {
    item = pending[0];
  }
  return item ? actionLabel(item) : "";
}

async function refreshQueueNext(node) {
  const state = node?._h3t;
  if (!state) return;
  // Actions clicked in this studio wait in its own queue, so list every one
  // of them in click order instead of asking ComfyUI for a single next item.
  if (paintActionQueue(node)) return;
  if (typeof api.fetchApi !== "function") return;
  // A queue read may answer after a newer one; only the last one may paint.
  const token = (state.queueNextToken || 0) + 1;
  state.queueNextToken = token;
  try {
    const response = await api.fetchApi("/queue");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (token !== state.queueNextToken || !node._h3t) return;
    if (paintActionQueue(node)) return;
    const { running, pending } = queuedPromptsForNode(node, data);
    setQueueNext(node, nextQueueLabel({
      running,
      pending,
      job: state.blockingJob || "idle",
      actionLabel: (item) => queueActionLabel(queuedPromptAction(node, item)),
    }));
  } catch (error) {
    if (token === state.queueNextToken) setQueueNext(node, "");
  }
}

function scheduleQueueNext(node) {
  const state = node?._h3t;
  if (!state) return;
  clearTimeout(state.queueNextTimer);
  state.queueNextTimer = setTimeout(() => {
    state.queueNextTimer = 0;
    void refreshQueueNext(node);
  }, 120);
}

function bindStudioProgress(node) {
  const state = node?._h3t;
  if (!state || state.progressHandlers) return;
  const handlers = {
    status() {
      scheduleQueueNext(node);
    },
    execution_start(event) {
      closeStudioError(node);
      setStudioProgress(node, 0);
      setAssetProgress(node, null);
      clearExportProgress(node);
      notePromptEvent(node, "start", event);
      scheduleQueueNext(node);
      void markQueuedRunRunning(node, event?.detail?.prompt_id);
    },
    progress(event) {
      const detail = event?.detail || {};
      const max = Number(detail.max);
      const value = Number(detail.value);
      if (max > 0 && Number.isFinite(value)) setStudioProgress(node, value / max);
    },
    progress_state(event) {
      const nodes = event?.detail?.nodes;
      if (!nodes || typeof nodes !== "object") return;
      for (const item of Object.values(nodes)) {
        if (!item || item.state !== "running") continue;
        const max = Number(item.max);
        const value = Number(item.value);
        if (max > 0 && Number.isFinite(value)) {
          setStudioProgress(node, value / max);
          return;
        }
      }
    },
    ltxv_eta_update(event) {
      const detail = event?.detail || {};
      const ids = Array.isArray(detail.node_id) ? detail.node_id : [detail.node_id];
      // The studio calls H3FilmEngine without a ComfyUI UNIQUE_ID, so its
      // per-shot step events arrive with node_id null. A named id belongs to a
      // canvas node and must match this one; null is this internal pass.
      const known = ids.filter((id) => id !== undefined && id !== null);
      if (known.length && !known.some((id) => String(id) === String(node.id))) return;
      const total = Number(detail.total_global_steps);
      const value = Number(detail.global_step);
      if (total > 0 && Number.isFinite(value)) setStudioProgress(node, value / total);
    },
    executing(event) {
      if (event?.detail != null) return;
      finishStudioProgress(node);
      scheduleQueueNext(node);
    },
    execution_success(event) {
      finishStudioProgress(node);
      setAssetProgress(node, null);
      clearExportProgress(node);
      notePromptEvent(node, "success", event);
      scheduleQueueNext(node);
    },
    execution_error(event) {
      hideStudioProgress(node);
      setAssetProgress(node, null);
      clearExportProgress(node);
      notePromptEvent(node, "error", event);
      scheduleQueueNext(node);
      const detail = event?.detail || {};
      // Another canvas node's failure is not this studio's to report.
      const ids = Array.isArray(detail.node_id) ? detail.node_id : [detail.node_id];
      const known = ids.filter((id) => id !== undefined && id !== null && id !== "");
      if (known.length && !known.some((id) => String(id) === String(node.id))) return;
      showStudioError(node, detail);
    },
    execution_interrupted(event) {
      hideStudioProgress(node);
      setAssetProgress(node, null);
      clearExportProgress(node);
      notePromptEvent(node, "interrupted", event);
      scheduleQueueNext(node);
    },
  };
  for (const [type, handler] of Object.entries(handlers)) {
    api.addEventListener(type, handler);
  }
  state.progressHandlers = handlers;
  state.fullscreenKey = () => {
    updateStudioProgressView(node);
    updateQueueNextView(node);
  };
  document.addEventListener("fullscreenchange", state.fullscreenKey);
  scheduleQueueNext(node);
}

function unbindStudioProgress(node) {
  const state = node?._h3t;
  if (!state) return;
  for (const [type, handler] of Object.entries(state.progressHandlers || {})) {
    api.removeEventListener?.(type, handler);
  }
  state.progressHandlers = null;
  if (state.fullscreenKey) {
    document.removeEventListener("fullscreenchange", state.fullscreenKey);
    state.fullscreenKey = null;
  }
  if (state.progress?.hideTimer) clearTimeout(state.progress.hideTimer);
  if (state.progress) state.progress.hideTimer = 0;
  clearTimeout(state.queueNextTimer);
  state.queueNextTimer = 0;
}

function zoomBy(node, factor) {
  const state = node._h3t;
  const viewport = state.scroller;
  const center = (viewport?.scrollLeft || 0) + laneMetrics(node).width / 2;
  state.zoomAnchorTime = timeForX(node, center);
  state.zoom = clamp(state.zoom * factor, MIN_ZOOM, MAX_ZOOM);
  state.project.zoom = round3(state.zoom);
  writeProject(node);
  updateHeader(node);
  scheduleDraw(node);
}

function fitZoom(node) {
  const state = node._h3t;
  const duration = Math.max(0.5, exportTimelineDuration(state.project, node));
  const usable = laneMetrics(node).usable;
  state.zoom = clamp(usable / duration, MIN_ZOOM, MAX_ZOOM);
  state.project.zoom = round3(state.zoom);
  state.zoomAnchorTime = 0;
  writeProject(node);
  updateHeader(node);
  scheduleDraw(node);
}

// A publish can arrive while the timeline is hidden or before it has been
// laid out, when clientWidth is still zero. Fitting against the fallback width
// then leaves the clips short of the real lane. Wait for renderAll's layout in
// that case; otherwise fit now, exactly as the Fit button does.
function fitTimelineAfterLayout(node) {
  const state = node?._h3t;
  if (!state?.project) return;
  const width = Number(state.scroller?.clientWidth)
    || Number(state.canvas?.clientWidth) || 0;
  if (width > 0) {
    fitZoom(node);
    return;
  }
  state.fitOnRender = true;
}

function schedulePlan(node, freshLengths = false) {
  const state = node._h3t;
  clearTimeout(state.planTimer);
  state.planTimer = setTimeout(() => {
    rebuildProject(node, true, freshLengths);
    writeProject(node);
    renderAll(node);
  }, 250);
}

// ---------------------------------------------------------------------------
// Project folder picker.

function projectPath(node) {
  return String(node._h3t?.project?.project_path || "").trim();
}

// Which reference sockets this node has wired. The server owns the cards'
// connected flag, so it is told the wiring when a project opens (and whenever
// the node is reconfigured) instead of the client second-guessing it.
const REFERENCE_INPUTS = ["character_list", "prop_list", "location_list", "reference_face", "face_mask"];

function wiredReferenceInputs(node) {
  return REFERENCE_INPUTS.filter((name) =>
    (node.inputs || []).some((input) => input?.name === name && input.link != null),
  );
}

// The workflow's own id. ComfyUI keeps it on the graph (the id saved in the
// workflow JSON) and nodes inside a subgraph reach it through the root graph.
// A node id only means something inside one workflow, so the server keys its
// wiring report by this as well. It is empty when neither graph knows an id,
// and the server refuses a registration it cannot key.
function workflowId(node) {
  const graph = node?.graph || app.graph;
  return String(graph?.rootGraph?.id || graph?.id || "");
}

async function registerProjectPath(node) {
  const path = projectPath(node);
  if (!path) return;
  const workflow = workflowId(node);
  const body = { path, node_id: String(node.id ?? "") };
  // The server keys the wiring by workflow, so a node that cannot name one
  // sends no wiring claim. The request still opens the folder and refreshes
  // its cards, which is what its previews and file access depend on.
  if (workflow) {
    body.workflow_id = workflow;
    body.wired = wiredReferenceInputs(node);
  }
  try {
    const response = await api.fetchApi("/film_auteur_studio/register_project", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (response.ok && node._h3t) renderAll(node);
  } catch (error) {
    console.warn("[FilmAuteurStudio] project folder registration failed:", error);
  }
}

// ---------------------------------------------------------------------------
// Project Manager: create, open and delete projects.

const normalizePath = (value) => String(value || "").trim().replace(/[\\/]+$/, "").toLowerCase();
const sameProjectPath = (left, right) => normalizePath(left) === normalizePath(right);

function setManagerStatus(node, text) {
  const state = node._h3t;
  if (state?.managerStatus) state.managerStatus.textContent = text ? String(text) : "";
}

// A manager action failure also goes to the header, where it outlives the
// manager's temporary status line. An empty message hides the chip.
function setManagerError(node, message) {
  const state = node._h3t;
  const target = state?.managerError;
  if (!target) return;
  const text = String(message || "").trim();
  target.hidden = !text;
  target.title = text;
  if (state.managerErrorText) {
    state.managerErrorText.textContent = text ? `Project Manager: ${text}` : "";
  }
}

function reportManagerFailure(node, error) {
  const message = String(error?.message || error || "unknown error");
  setManagerError(node, message);
  setManagerStatus(node, message);
}

async function readJson(response) {
  try {
    return await response.json();
  } catch {
    return {};
  }
}

// A project only counts as loaded when the workflow remembers its folder, or
// when it already holds assets or renders from a workflow saved before the
// Project Manager existed. Everything else opens the manager first.
function projectHasWork(project) {
  if (!project || typeof project !== "object") return false;
  const assets = project.assets && typeof project.assets === "object" ? project.assets : {};
  for (const value of Object.values(assets)) {
    if (Array.isArray(value) && value.some((asset) => asset && (asset.file || asset.url))) return true;
  }
  const shots = Array.isArray(project.shots) ? project.shots : [];
  return shots.some((shot) => shot && shot.status && shot.status !== "placeholder");
}

// The node settings that belong to the project: the Write and References tabs
// and the source files chosen there. Settings tabs are saved globally instead.
function collectProjectSettings(node) {
  const settings = {};
  for (const item of node.widgets || []) {
    if (!item || !item.name) continue;
    if (HIDDEN_WIDGETS.has(item.name) && !PROJECT_CARRIED_HIDDEN.has(item.name)) continue;
    // The settings tabs are saved globally, not with the film.
    if (isGlobalSetting(item.name)) continue;
    if (item.serialize === false || item.type === "button") continue;
    const value = item.value;
    if (value === undefined || typeof value === "function") continue;
    try {
      settings[item.name] = JSON.parse(JSON.stringify(value));
    } catch {
      // A value JSON cannot carry is not part of the project record.
    }
  }
  return settings;
}

function applyProjectSettings(node, settings) {
  if (!settings || typeof settings !== "object") return;
  for (const [name, value] of Object.entries(settings)) {
    if (HIDDEN_WIDGETS.has(name) && !PROJECT_CARRIED_HIDDEN.has(name)) continue;
    // A project file written before this rule still carries the settings tabs;
    // those choices belong to the machine now and must not be overwritten.
    if (isGlobalSetting(name)) continue;
    const item = widget(node, name);
    if (item) item.value = value;
  }
  // A project saved before the dropdown has only the old boolean. Apply it to
  // the new control once, so the next save records the mode it implies.
  if (settings.audio_drive === true && !("audio_drive_mode" in settings)) {
    const mode = widget(node, "audio_drive_mode");
    if (mode) mode.value = "Same as script";
  }
  syncControls(node);
}

// Every settings-tab value JSON can carry, so the user's choices follow them
// from one project to the next.
function collectGlobalSettings(node) {
  const settings = {};
  for (const item of node.widgets || []) {
    if (!item || !item.name || HIDDEN_WIDGETS.has(item.name)) continue;
    if (!isGlobalSetting(item.name)) continue;
    if (item.serialize === false || item.type === "button") continue;
    const value = item.value;
    if (value === undefined || typeof value === "function") continue;
    try {
      settings[item.name] = JSON.parse(JSON.stringify(value));
    } catch {
      // A value JSON cannot carry is not part of the global record.
    }
  }
  return settings;
}

// The project record and the global record together, for routes that plan or
// describe the current work without writing it into the project file.
function collectWorkingSettings(node) {
  return { ...collectProjectSettings(node), ...collectGlobalSettings(node) };
}

function applyGlobalSettings(node, settings) {
  if (!settings || typeof settings !== "object") return;
  for (const [name, value] of Object.entries(settings)) {
    if (!isGlobalSetting(name)) continue;
    const item = widget(node, name);
    if (item) item.value = value;
  }
  syncControls(node);
}

function scheduleGlobalSettingsSave(node) {
  const state = node._h3t;
  if (!state) return;
  state.globalSettings = collectGlobalSettings(node);
  clearTimeout(state.globalSettingsTimer);
  state.globalSettingsTimer = setTimeout(() => {
    state.globalSettingsTimer = null;
    void saveGlobalSettings(node);
  }, 500);
}

async function saveGlobalSettings(node) {
  try {
    const settings = collectGlobalSettings(node);
    if (node._h3t) node._h3t.globalSettings = settings;
    await api.fetchApi("/film_auteur_studio/model_settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ settings }),
    });
  } catch (error) {
    console.warn("[FilmAuteurStudio] could not save the global settings:", error);
  }
}

async function loadGlobalSettings(node) {
  try {
    const response = await api.fetchApi("/film_auteur_studio/model_settings");
    if (!response?.ok) return;
    const data = await readJson(response);
    const settings = data.settings && typeof data.settings === "object"
      ? data.settings : null;
    if (!settings) return;
    const state = node._h3t;
    if (state) state.globalSettings = settings;
    applyGlobalSettings(node, settings);
  } catch (error) {
    console.warn("[FilmAuteurStudio] could not read the global settings:", error);
  }
}

// The local encoder list is fixed, but Ollama models are installed and removed
// outside ComfyUI. The Models tab asks the server as it opens, so an Ollama
// model installed after startup appears without a page reload; the current
// choice is kept even when its model was just removed.
async function refreshTextModelChoices(node) {
  try {
    const response = await api.fetchApi("/film_auteur_studio/text_models");
    if (!response?.ok) return;
    const data = await readJson(response);
    const models = Array.isArray(data.models) ? data.models.map(String) : [];
    if (!models.length) return;
    const item = widget(node, "text_clip");
    if (!item) return;
    const current = String(item.value ?? "");
    const choices = models.includes(current) ? models : [...models, current];
    item.options = item.options || {};
    item.options.values = choices;
    // Repaint the control this pane already holds, without rebuilding the
    // pane (that would interrupt an edit in another field).
    const state = node._h3t;
    for (const row of state?.root?.querySelectorAll?.(".h3t-row") || []) {
      if (row.dataset.widget !== "text_clip") continue;
      const select = row.querySelector("select");
      if (!select) continue;
      select.textContent = "";
      for (const choice of choices) {
        const option = el("option", "", choice);
        option.value = choice;
        select.appendChild(option);
      }
      select.value = current;
    }
  } catch (error) {
    console.warn("[FilmAuteurStudio] could not list the Ollama models:", error);
  }
}

// The header chip records the project file's state: saving, saved with a time,
// or the last failure. A failure stays on screen until a save succeeds.
function setProjectFileState(node, phase, detail = "") {
  const target = node._h3t?.fileState;
  if (!target) return;
  const value = node._h3t.loaded ? phase : "idle";
  target.dataset.state = value;
  target.hidden = value === "idle";
  // Only a failure is an action: clicking it retries the save right away.
  target.tabIndex = value === "failed" ? 0 : -1;
  if (value === "failed") target.setAttribute("role", "button");
  else target.removeAttribute("role");
  if (value === "idle") {
    target.textContent = "";
    target.removeAttribute("title");
  } else if (value === "saving") {
    target.textContent = "Saving project…";
    target.title = `Writing ${projectPath(node) || "the project folder"}`;
  } else if (value === "saved") {
    const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const path = projectPath(node);
    target.textContent = `Project saved ${time}`;
    target.title = path ? `Project file: ${path}/h3_project.json` : "Project file saved";
  } else {
    target.textContent = `Project not saved: ${detail || "unknown error"}`;
    target.title = `The project file was not written.\n${detail || ""}\nClick here (or press Enter) to retry now; this stays until a save succeeds.`;
  }
}

function failProjectFile(node, message) {
  const state = node._h3t;
  if (!state) return;
  state.fileError = String(message || "unknown error");
  console.warn("[FilmAuteurStudio] project file was not saved:", state.fileError);
  setProjectFileState(node, "failed", state.fileError);
  if (state.manager?.dataset.open === "1") {
    setManagerStatus(node, `Project file not saved: ${state.fileError}`);
  }
}

function scheduleProjectFileSave(node) {
  const state = node._h3t;
  if (!state?.loaded) return;
  // Bumping the token drops the result of any write already in flight: it holds
  // older data, or another project folder, than this pending write.
  state.saveToken += 1;
  // A pending write only replaces "saved"/"saving"; a failure stays visible
  // until a save actually succeeds.
  if (!state.fileError) setProjectFileState(node, "saving");
  clearTimeout(state.saveFileTimer);
  state.saveFileTimer = setTimeout(() => void saveProjectFile(node), 700);
}

async function saveProjectFile(node) {
  const state = node._h3t;
  if (!state?.loaded || !state.project) return;
  const token = state.saveToken;
  const path = projectPath(node);
  if (!path) {
    failProjectFile(node, "no project folder is set");
    return;
  }
  try {
    const response = await api.fetchApi("/film_auteur_studio/projects/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        path,
        name: state.project.name || "",
        project: state.project,
        settings: collectProjectSettings(node),
        working_settings: collectWorkingSettings(node),
      }),
    });
    if (state.saveToken !== token) return;
    if (!response.ok) {
      const message = (await readJson(response)).error || `HTTP ${response.status}`;
      if (state.saveToken !== token) return;
      failProjectFile(node, message);
      return;
    }
    const reply = await readJson(response);
    if (state.saveToken !== token) return;
    state.fileError = "";
    setProjectFileState(node, "saved");
    if (state.managerStatus?.textContent?.startsWith("Project file not saved")) {
      setManagerStatus(node, "");
    }
    // The save route fills in any missing planned prompts and returns them
    // with the file it wrote; adopt them so the Shot List shows the H3 text
    // without a click and without a queue job.
    applySavedPlannedPrompts(node, reply.shots);
  } catch (error) {
    if (state.saveToken !== token) return;
    failProjectFile(node, String(error?.message || error));
  }
}

// The save route records the prompts of a shot that has neither a planned nor
// a last-render one, and returns them after writing the file. Merge them into
// the copy the editor shows (and the live project_json) without asking for
// another save: the file already holds this text.
function applySavedPlannedPrompts(node, shots) {
  const state = node?._h3t;
  if (!state?.project || !mergePlannedPrompts(state.project, shots)) return;
  const target = widget(node, "project_json");
  if (target) target.value = JSON.stringify(state.project);
  node.setDirtyCanvas?.(true, true);
  // A focused textarea belongs to the shot editor: rebuilding the pane would
  // throw that edit away, so the new text waits for the next render.
  const active = typeof document !== "undefined" ? document.activeElement : null;
  const editing = Boolean(active) && state.root?.contains(active)
    && (active.tagName === "TEXTAREA" || active.tagName === "INPUT");
  if (state.view === "shots" && !editing) renderShotsPane(node);
}

// A click on the failed chip saves now instead of waiting for the debounce or
// another edit. The failure stays on screen until this attempt succeeds.
async function retryProjectFileSave(node) {
  const state = node._h3t;
  if (!state?.loaded || state.retrying) return;
  if (state.fileState?.dataset.state !== "failed") return;
  clearTimeout(state.saveFileTimer);
  state.saveFileTimer = null;
  state.retrying = true;
  state.fileState.dataset.busy = "1";
  // A new token drops any write already in flight.
  state.saveToken += 1;
  try {
    await saveProjectFile(node);
  } finally {
    state.retrying = false;
    delete state.fileState?.dataset.busy;
  }
}

// The chip is inert unless it shows a failure: only then do a click, Enter or
// Space retry the save. Space is claimed here so the window keyboard handler
// does not also start or stop playback.
function bindProjectFileStateEvents(node) {
  const state = node._h3t;
  const target = state?.fileState;
  if (!state || !target) return false;
  target.addEventListener("pointerdown", (event) => event.stopPropagation());
  target.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    void retryProjectFileSave(node);
  });
  target.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    if (target.dataset.state !== "failed") return;
    event.preventDefault();
    event.stopPropagation();
    void retryProjectFileSave(node);
  });
  return true;
}

function syncManagerLock(node) {
  const state = node._h3t;
  if (!state?.manager) return;
  state.manager.dataset.locked = state.loaded ? "0" : "1";
  if (state.managerSub) {
    state.managerSub.textContent = state.loaded
      ? "Create, open or delete a film project"
      : "Create your first project, or load a saved one, to start";
  }
}

function setManagerOpen(node, open) {
  const state = node._h3t;
  if (!state?.manager) return;
  // Without a loaded project the manager is the whole node; it stays open.
  if (!open && !state.loaded) return;
  state.manager.dataset.open = open ? "1" : "0";
  syncManagerLock(node);
  if (!open) {
    closeNewProjectForm(node);
    setManagerStatus(node, "");
    return;
  }
  if (state.managerFileInput) state.managerFileInput.value = "";
  void refreshProjects(node);
}

async function refreshProjects(node) {
  const state = node._h3t;
  if (!state?.managerGrid || state.managerBusy) return;
  state.managerBusy = true;
  setManagerStatus(node, "Reading projects…");
  try {
    const [response, storeResponse] = await Promise.all([
      api.fetchApi("/film_auteur_studio/projects"),
      api.fetchApi("/film_auteur_studio/projects/store"),
    ]);
    const data = await readJson(response);
    const store = await readJson(storeResponse);
    if (!response.ok) throw new Error(data.error || `Could not list projects (HTTP ${response.status})`);
    if (storeResponse.ok && store.root) {
      state.storeRoot = String(store.root);
      if (state.storeInput) state.storeInput.value = state.storeRoot;
    }
    state.managerList = Array.isArray(data.projects) ? data.projects : [];
    renderProjectManager(node);
    setManagerStatus(node, state.managerList.length
      ? `${state.managerList.length} project${state.managerList.length === 1 ? "" : "s"}`
      : "No projects yet. Create the first one.");
  } catch (error) {
    reportManagerFailure(node, error);
  } finally {
    state.managerBusy = false;
  }
}

function renderProjectManager(node) {
  const state = node._h3t;
  const grid = state?.managerGrid;
  if (!grid) return;
  grid.textContent = "";
  const projects = Array.isArray(state.managerList) ? state.managerList : [];
  if (!projects.length) {
    grid.appendChild(el(
      "div",
      "h3t-manager-empty",
      "No projects yet. Press “+ New Project” to create one, or open a saved h3_project.json with “Load Project…”.",
    ));
    return;
  }
  const current = projectPath(node);
  for (const project of projects) {
    const card = el("div", "h3t-project");
    if (project.path && current && sameProjectPath(project.path, current)) card.dataset.current = "1";
    const thumb = el("div", "h3t-project-thumb");
    if (project.thumbnail) {
      const image = el("img", "");
      image.src = project.thumbnail;
      image.alt = project.name || "Project";
      image.loading = "lazy";
      thumb.appendChild(image);
    } else {
      thumb.appendChild(el("span", "", project.exists === false ? "Project file missing" : "No render yet"));
    }
    card.appendChild(thumb);
    const meta = el("div", "h3t-project-meta");
    meta.appendChild(el("b", "", project.name || "Project"));
    meta.appendChild(el("small", "", project.path || ""));
    const details = [];
    if (project.exists === false) {
      details.push("project file missing");
    } else {
      const shots = Number(project.shots) || 0;
      details.push(`${shots} shot${shots === 1 ? "" : "s"}`);
      if (Number(project.duration)) details.push(timecode(Number(project.duration)).replace(/\.\d+$/, ""));
      if (Number(project.updated)) details.push(new Date(Number(project.updated) * 1000).toLocaleDateString());
    }
    meta.appendChild(el("small", "", details.join(" · ")));
    card.appendChild(meta);
    const actions = el("div", "h3t-project-actions");
    const openButton = el("button", "", "Open");
    openButton.type = "button";
    openButton.disabled = project.exists === false;
    openButton.title = "Load this project into the node";
    openButton.addEventListener("click", () => void loadProject(node, project.path));
    const remove = el("button", "h3t-project-delete", "Delete");
    remove.type = "button";
    remove.title = "Delete this project and every folder created for it";
    remove.addEventListener("click", () => requestDeleteProject(node, project));
    actions.appendChild(openButton);
    actions.appendChild(remove);
    card.appendChild(actions);
    grid.appendChild(card);
  }
}

function openNewProjectForm(node) {
  const state = node._h3t;
  if (!state?.managerNew) return;
  state.managerNew.dataset.open = "1";
  if (state.newNameInput) {
    state.newNameInput.focus();
    state.newNameInput.select?.();
  }
  setManagerStatus(node, "Name the project; its folder is created in the projects folder.");
}

function closeNewProjectForm(node) {
  const state = node._h3t;
  if (!state?.managerNew) return;
  state.managerNew.dataset.open = "0";
  if (state.newNameInput) state.newNameInput.value = "";
}

// The script fields plan the timeline, so the text that planned the open film
// belongs to that project, not to the one being created. Text the user typed
// since the last plan no longer matches the open film and is kept.
const SCRIPT_FIELDS = [["prompt_text", "prompt"], ["story_beats_text", "story_beats"]];

function plansOpenFilm(node, project) {
  // Only the widgets can be "the script the user typed": the project's own
  // record would always match itself.
  const planned = planShots(node, { fromProject: false });
  const shots = project?.shots || [];
  if (!shots.length || planned.length !== shots.length) return false;
  return planned.every((shot, index) =>
    String(shots[index]?.prompt || "").trim() === String(shot.prompt || "").trim());
}

function releaseInheritedScript(node) {
  const state = node._h3t;
  const project = state?.project;
  if (!project) return;
  const inherited = plansOpenFilm(node, project);
  let released = false;
  for (const [field, key] of SCRIPT_FIELDS) {
    const item = widget(node, field);
    if (!item) continue;
    const current = String(item.value ?? "").trim();
    if (!current) continue;
    if (!inherited && String(project[key] || "").trim() !== current) continue;
    item.value = "";
    released = true;
  }
  if (released) syncControls(node);
}

// The project a create answers with is empty, but the timeline that has to be
// cleared is the editor's own: build the new project from nothing here, so
// neither the server's answer nor the project being replaced can leave a clip in
// it. `fresh` keeps a queue from planning the previous film's script into it.
function emptyProject(node, payload, fallbackName) {
  const fps = Number(widget(node, "fps")?.value ?? 24) || 24;
  const project = mergeProject({
    name: String(payload?.name || fallbackName || "").trim() || "Untitled film",
    project_path: String(payload?.path || "").trim(),
    prompt: "",
    story_beats: "",
    settings_open: true,
  }, [], fps);
  project.fresh = true;
  return project;
}

// A new project's script is its own, so the node's declared settings must not
// carry the previous film's prompt or beats back into the fields.
function newProjectSettings(state) {
  const settings = { ...(state?.defaultSettings || {}) };
  for (const [field] of SCRIPT_FIELDS) delete settings[field];
  return settings;
}

async function createProjectFromForm(node) {
  const state = node._h3t;
  if (!state || state.managerCreating) return;
  const name = String(state.newNameInput?.value || "").trim();
  if (!name) {
    setManagerStatus(node, "Enter a project name.");
    state.newNameInput?.focus();
    return;
  }
  state.managerCreating = true;
  const createButton = state.managerNew?.querySelector('[data-act="manager-create"]');
  if (createButton) {
    createButton.disabled = true;
    createButton.textContent = "Creating…";
  }
  setManagerStatus(node, `Creating ${name}…`);
  try {
    const response = await api.fetchApi("/film_auteur_studio/projects/create", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    const data = await readJson(response);
    if (!response.ok) throw new Error(data.error || `Could not create the project (HTTP ${response.status})`);
    closeNewProjectForm(node);
    // A new project starts from the node's declared settings, not from whatever
    // the project that was open before left behind, and its timeline starts
    // empty: planning it from the widgets would restore the previous project's
    // placeholders. The previous film's script goes with it.
    try {
      releaseInheritedScript(node);
    } catch (error) {
      console.warn("[FilmAuteurStudio] could not release the previous film's script:", error);
    }
    const project = emptyProject(node, data, name);
    adoptProject(
      node,
      { ...data, name: project.name, project, settings: newProjectSettings(state) },
      { plan: false },
    );
    // Nothing may leave a clip in a project that has just been created.
    if (state.project.shots.length) {
      state.project = emptyProject(node, state.project, project.name);
      state.selected = null;
      writeProject(node);
      renderAll(node);
    }
    console.info(
      "[FilmAuteurStudio] created %s with %d shot(s) on its timeline",
      state.project.project_path, state.project.shots.length,
    );
    if (state.renderStatus) {
      state.renderStatus.textContent = `Created ${state.project.name}: its timeline is empty until you plan it.`;
    }
  } catch (error) {
    reportManagerFailure(node, error);
  } finally {
    state.managerCreating = false;
    if (createButton) {
      createButton.disabled = false;
      createButton.textContent = "Create project";
    }
  }
}

async function loadProject(node, path) {
  const state = node._h3t;
  if (!state) return;
  const target = String(path || "").trim();
  if (!target) {
    setManagerStatus(node, "Type the path to h3_project.json, or browse to it.");
    return;
  }
  setManagerStatus(node, `Opening ${target}…`);
  try {
    const response = await api.fetchApi("/film_auteur_studio/projects/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: target }),
    });
    const data = await readJson(response);
    if (!response.ok) throw new Error(data.error || `Could not load the project (HTTP ${response.status})`);
    adoptProject(node, data);
  } catch (error) {
    reportManagerFailure(node, error);
  }
}

function adoptProject(node, payload, options = {}) {
  const state = node._h3t;
  const project = payload?.project;
  if (!state) return;
  if (!project || typeof project !== "object" || !Array.isArray(project.shots)) {
    reportManagerFailure(node, "That project file has no timeline in it.");
    return;
  }
  const root = String(payload.path || project.project_path || "").trim();
  stopPlayback(node, false);
  // A plan armed for the project being replaced must not fire into this one.
  clearTimeout(state.planTimer);
  closeLightbox(node);
  // The open blocking setup belongs to the project being replaced too.
  destroyBlockingEditor(state);
  state.blockingOpen = "";
  state.loaded = true;
  state.fileError = "";
  setManagerError(node, "");
  state.references = [];
  state.assetProgress = null;
  for (const status of Object.values(state.generateStatus || {})) {
    if (status) status.textContent = "";
  }
  state.project = {
    ...project,
    name: String(payload.name || project.name || "Untitled film"),
    project_path: root,
  };
  state.selected = state.project.selected || null;
  state.selection = undefined;
  state.selectedKind = null;
  state.zoom = clamp(Number(state.project.zoom) || DEFAULT_ZOOM, MIN_ZOOM, MAX_ZOOM);
  // The view, its tab and the card folds come back with the opened project.
  restoreViewState(node, state.project);
  if (state.exportLink) {
    state.exportLink.hidden = true;
    state.exportLink.removeAttribute("href");
  }
  // The project file is authoritative: its settings come back before the plan
  // is rebuilt, so the timeline matches the folder that was opened.
  applyProjectSettings(node, payload.settings);
  state.assetNamesMigrated = true;
  // A loaded project whose timeline is empty is planned from the node's prompt
  // so the file opens with its shot lines. A project that was just created keeps
  // an empty timeline until the writer runs or Re-plan is pressed, but still
  // gets the tracks and duration defaults a plan would have given it.
  if (!state.project.shots.length) {
    if (options.plan === false) {
      const fps = Number(widget(node, "fps")?.value ?? 24) || 24;
      // The new film has no script yet: whatever planned the project it replaces
      // must not become this one's, or the next run would plan the previous
      // film's placeholders into the new timeline.
      state.project = mergeProject({ ...state.project, prompt: "", story_beats: "" }, [], fps);
      state.project.fresh = true;
      state.selected = null;
      state.selection = undefined;
      state.selectedKind = null;
      state.zoom = state.project.zoom;
    } else {
      rebuildProject(node, true);
    }
  } else {
    // The project has its own timeline, but a scene-mode project saved before
    // scenes collapsed still has one row per shot. Reconcile it now, before
    // the timeline is drawn and the next run is queued.
    const collapsed = collapseLoadedScenePlan(state.project, node);
    if (collapsed !== state.project) {
      state.project = collapsed;
      state.selected = state.project.selected;
      state.zoom = state.project.zoom;
    }
  }
  resetHistory(node);
  writeProject(node);
  syncControls(node);
  void registerProjectPath(node);
  renderAll(node);
  setManagerOpen(node, false);
  if (state.renderStatus) state.renderStatus.textContent = `Opened ${state.project.name}.`;
}

function resetProjectState(node) {
  const state = node._h3t;
  if (!state) return;
  const fps = Number(widget(node, "fps")?.value ?? 24) || 24;
  stopPlayback(node, false);
  closeLightbox(node);
  clearTimeout(state.saveFileTimer);
  state.fileError = "";
  state.saveToken += 1;
  state.loaded = false;
  setProjectFileState(node, "idle");
  state.references = [];
  state.assetProgress = null;
  state.selected = null;
  state.zoom = DEFAULT_ZOOM;
  state.project = mergeProject(
    { name: "", project_path: "", settings_open: true }, [], fps,
  );
  for (const status of Object.values(state.generateStatus || {})) {
    if (status) status.textContent = "";
  }
  if (state.exportLink) {
    state.exportLink.hidden = true;
    state.exportLink.removeAttribute("href");
  }
  writeProject(node);
  renderAll(node);
}

function openConfirm(node, options) {
  const state = node._h3t;
  if (!state?.confirmDialog) return;
  state.confirmAction = typeof options?.onConfirm === "function" ? options.onConfirm : null;
  if (state.confirmTitle) state.confirmTitle.textContent = options?.title || "Are you sure?";
  if (state.confirmBody) state.confirmBody.textContent = options?.body || "";
  if (state.confirmGoButton) {
    state.confirmGoButton.textContent = options?.confirmLabel || "Delete";
    state.confirmGoButton.disabled = false;
  }
  state.confirmDialog.dataset.open = "1";
  state.confirmDialog.querySelector('[data-act="confirm-cancel"]')?.focus?.();
}

function closeConfirm(node) {
  const state = node._h3t;
  if (!state?.confirmDialog) return;
  state.confirmDialog.dataset.open = "0";
  state.confirmAction = null;
  if (state.confirmGoButton) {
    state.confirmGoButton.disabled = false;
    state.confirmGoButton.textContent = "Delete";
  }
}

// A failed run keeps the full traceback in ComfyUI's console; the studio shows
// only a short brief and says where to read the rest.
const STUDIO_ERROR_BRIEF_LIMIT = 320;

function studioErrorBrief(detail) {
  const message = String(detail?.exception_message || "").replace(/\s+/g, " ").trim();
  const type = String(detail?.exception_type || "").replace(/\s+/g, " ").trim();
  let brief = message || "The run stopped without a message.";
  if (brief.length > STUDIO_ERROR_BRIEF_LIMIT) {
    brief = brief.slice(0, STUDIO_ERROR_BRIEF_LIMIT).replace(/[\s,;:.]+$/, "") + "…";
  }
  return { brief, type };
}

function showStudioError(node, detail) {
  const state = node?._h3t;
  if (!state?.errorDialog) return;
  const info = studioErrorBrief(detail);
  if (state.errorBrief) state.errorBrief.textContent = info.brief;
  if (state.errorType) {
    state.errorType.textContent = info.type ? `Error type: ${info.type}` : "";
    state.errorType.hidden = !info.type;
  }
  state.errorDialog.dataset.open = "1";
  state.errorClose?.focus?.();
}

function closeStudioError(node) {
  const state = node?._h3t;
  if (!state?.errorDialog) return;
  state.errorDialog.dataset.open = "0";
}

function requestDeleteProject(node, project) {
  const name = project?.name || "this project";
  openConfirm(node, {
    title: `Delete “${name}”?`,
    body: `This deletes ${project?.path || "the project folder"} and every folder and file created inside it — references, storyboards, shots, voices and exports — together with its project file. This cannot be undone.`,
    confirmLabel: "Delete project",
    onConfirm: () => deleteProject(node, project),
  });
}

async function deleteProject(node, project) {
  const state = node._h3t;
  if (!state) return;
  const button = state.confirmGoButton;
  const label = button?.textContent;
  if (button) {
    button.disabled = true;
    button.textContent = "Deleting…";
  }
  try {
    const response = await api.fetchApi("/film_auteur_studio/projects/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: project?.path || "" }),
    });
    const data = await readJson(response);
    if (!response.ok) throw new Error(data.error || `Could not delete the project (HTTP ${response.status})`);
    closeConfirm(node);
    if (state.loaded && sameProjectPath(projectPath(node), project?.path)) resetProjectState(node);
    syncManagerLock(node);
    // Clear before the refresh: if listing the remaining projects fails, that
    // failure is the one worth keeping on screen.
    setManagerError(node, "");
    await refreshProjects(node);
    setManagerStatus(node, `Deleted ${project?.name || project?.path || "the project"}${data.removed ? ` · ${data.removed} files` : ""}.`);
  } catch (error) {
    if (button) {
      button.disabled = false;
      button.textContent = label || "Delete project";
    }
    reportManagerFailure(node, error);
  }
}

// The projects folder is one setting for every project, so changing it moves
// every project folder — and the media inside them — to the new location.
function requestProjectsRootChange(node, folder) {
  const state = node._h3t;
  if (!state) return;
  const current = String(state.storeRoot || "").trim();
  if (sameProjectPath(current, folder)) {
    setManagerStatus(node, "The projects folder is already there.");
    return;
  }
  const count = Array.isArray(state.managerList) ? state.managerList.length : 0;
  openConfirm(node, {
    title: "Move every project?",
    body: `The projects folder changes from ${current || "its current location"} to ${folder}. `
      + `${count ? `All ${count} project${count === 1 ? "" : "s"}` : "Every project"} and their files — `
      + "references, storyboards, shots, voices and exports — move with it, and the open project reopens there.",
    confirmLabel: "Move projects",
    onConfirm: () => moveProjectsRoot(node, folder),
  });
}

async function moveProjectsRoot(node, folder) {
  const state = node._h3t;
  if (!state) return;
  // A save queued for the old folder must not land after the move.
  clearTimeout(state.saveFileTimer);
  state.saveFileTimer = null;
  state.saveToken += 1;
  const button = state.confirmGoButton;
  const label = button?.textContent;
  if (button) {
    button.disabled = true;
    button.textContent = "Moving…";
  }
  try {
    const response = await api.fetchApi("/film_auteur_studio/projects/store", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root: folder }),
    });
    const data = await readJson(response);
    if (!response.ok) throw new Error(data.error || `Could not move the projects (HTTP ${response.status})`);
    closeConfirm(node);
    state.storeRoot = String(data.root || folder);
    if (state.storeInput) state.storeInput.value = state.storeRoot;
    if (Array.isArray(data.projects)) state.managerList = data.projects;
    setManagerError(node, "");
    const movedList = Array.isArray(data.moved) ? data.moved : [];
    const moved = movedList.find((item) => sameProjectPath(item?.from, projectPath(node)));
    if (moved && state.loaded) {
      // Every asset URL the open project holds still names the old folder, so
      // it is opened again from where it now lives; that rewrites the paths.
      await loadProject(node, moved.to);
      setManagerStatus(node, `Projects folder is ${state.storeRoot} · moved ${movedList.length} project${movedList.length === 1 ? "" : "s"}.`);
      return;
    }
    renderProjectManager(node);
    setManagerStatus(node, `Projects folder is ${state.storeRoot}${movedList.length ? ` · moved ${movedList.length} project${movedList.length === 1 ? "" : "s"}` : ""}.`);
  } catch (error) {
    if (button) {
      button.disabled = false;
      button.textContent = label || "Move projects";
    }
    reportManagerFailure(node, error);
  }
}

async function loadDirectory(node, path) {
  const state = node._h3t;
  if (!state || state.dirBusy) return false;
  state.dirBusy = true;
  if (state.dirStatus) state.dirStatus.textContent = "Loading…";
  try {
    const query = state.dirPurpose === "load-project" ? "&files=project" : "";
    const response = await api.fetchApi(`/film_auteur_studio/browse?path=${encodeURIComponent(path || "")}${query}`);
    let data = {};
    try { data = await response.json(); } catch { data = {}; }
    if (!response.ok) throw new Error(data.error || `Could not read folder (HTTP ${response.status})`);
    state.dirCurrent = data.path || "";
    state.dirParent = data.parent || "";
    state.dirWritable = data.writable !== false;
    if (state.dirNewRow) state.dirNewRow.dataset.open = "0";
    if (state.dirPath) state.dirPath.value = state.dirCurrent;
    if (state.dirStatus) {
      state.dirStatus.textContent = state.dirWritable
        ? state.dirCurrent
        : `${state.dirCurrent} · read-only`;
    }
    if (state.dirRoots) {
      state.dirRoots.textContent = "";
      for (const root of Array.isArray(data.roots) ? data.roots : []) {
        const button = el("button", "h3t-dir-root", root);
        button.type = "button";
        button.title = `Open ${root}`;
        button.addEventListener("click", () => void loadDirectory(node, root));
        state.dirRoots.appendChild(button);
      }
    }
    if (state.dirList) {
      state.dirList.textContent = "";
      const directories = Array.isArray(data.directories) ? data.directories : [];
      if (!directories.length) {
        state.dirList.appendChild(el("div", "h3t-dir-empty", "No sub-folders here. Create one, use this folder, or go up."));
      }
      for (const directory of directories) {
        const isFile = directory.kind === "file";
        const button = el("button", "h3t-dir-entry");
        button.type = "button";
        button.appendChild(el("span", "", `${isFile ? "📄" : "📁"} ${directory.name}`));
        button.appendChild(el("em", "", isFile ? "load" : "open"));
        button.title = directory.path;
        button.addEventListener("click", () => {
          if (!isFile) {
            void loadDirectory(node, directory.path);
            return;
          }
          closeDirectoryPicker(node);
          void loadProject(node, directory.path);
        });
        state.dirList.appendChild(button);
      }
    }
    return true;
  } catch (error) {
    if (state.dirStatus) state.dirStatus.textContent = String(error.message || error);
    return false;
  } finally {
    state.dirBusy = false;
  }
}

function openNewFolder(node) {
  const state = node._h3t;
  if (!state?.dirNewRow) return;
  state.dirNewRow.dataset.open = "1";
  if (state.dirNewName) {
    state.dirNewName.value = "";
    state.dirNewName.focus();
  }
  if (state.dirStatus && !state.dirWritable) {
    state.dirStatus.textContent = `${state.dirCurrent} · read-only; choose another folder`;
  }
}

function closeNewFolder(node) {
  const state = node._h3t;
  if (!state?.dirNewRow) return;
  state.dirNewRow.dataset.open = "0";
  if (state.dirNewName) state.dirNewName.value = "";
}

async function createProjectFolder(node) {
  const state = node._h3t;
  if (!state || state.dirBusy || state.dirCreating) return;
  const name = String(state.dirNewName?.value || "").trim();
  if (!name) {
    if (state.dirStatus) state.dirStatus.textContent = "Enter a folder name.";
    state.dirNewName?.focus();
    return;
  }
  if (!state.dirCurrent) {
    if (state.dirStatus) state.dirStatus.textContent = "Open a folder before creating one.";
    return;
  }
  state.dirCreating = true;
  if (state.dirStatus) state.dirStatus.textContent = `Creating ${name}…`;
  try {
    const response = await api.fetchApi("/film_auteur_studio/create_folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: state.dirCurrent, name }),
    });
    let data = {};
    try { data = await response.json(); } catch { data = {}; }
    if (!response.ok) throw new Error(data.error || `Could not create folder (HTTP ${response.status})`);
    const targetPath = data.path || state.dirCurrent;
    closeNewFolder(node);
    state.dirCurrent = targetPath;
    if (state.dirPath) state.dirPath.value = targetPath;
    const opened = await loadDirectory(node, targetPath);
    if (state.dirStatus) {
      state.dirStatus.textContent = opened
        ? `Created ${targetPath}`
        : `Created ${targetPath} — could not open it`;
    }
  } catch (error) {
    if (state.dirStatus) state.dirStatus.textContent = String(error?.message || error);
    state.dirNewName?.focus();
  } finally {
    state.dirCreating = false;
  }
}

function openDirectoryPicker(node, purpose) {
  const state = node._h3t;
  if (!state?.dirDialog) return;
  state.dirPurpose = purpose;
  state.dirDialog.dataset.open = "1";
  const heading = state.dirDialog.querySelector(".h3t-dir-head b");
  if (heading) {
    heading.textContent = purpose === "load-project"
      ? "Choose a project folder or h3_project.json"
      : "Choose the folder that holds every project";
  }
  const use = state.dirDialog.querySelector('[data-act="dir-use"]');
  if (use) use.textContent = purpose === "load-project" ? "Open this folder" : "Use this folder";
  closeNewFolder(node);
  const typed = purpose === "load-project"
    ? String(state.managerFileInput?.value || "").trim()
    : String(state.storeRoot || "").trim();
  void loadDirectory(node, typed || projectPath(node));
}

function closeDirectoryPicker(node) {
  const state = node._h3t;
  closeNewFolder(node);
  if (!state) return;
  state.dirPurpose = "";
  if (state.dirDialog) state.dirDialog.dataset.open = "0";
}

function useDirectory(node) {
  const state = node._h3t;
  if (!state?.dirCurrent) return;
  const purpose = state.dirPurpose;
  const folder = state.dirCurrent;
  closeDirectoryPicker(node);
  if (purpose === "store") {
    requestProjectsRootChange(node, folder);
    return;
  }
  void loadProject(node, folder);
}

function clipAtPoint(node, x, y) {
  const shot = shotAt(node, x, y);
  if (shot) return { shot, kind: "video" };
  const audio = audioClipAt(node, x, y);
  if (audio) return { shot: audio, kind: "audio" };
  return null;
}

function closeClipMenu(node) {
  const state = node?._h3t;
  if (state?.clipMenu) state.clipMenu.dataset.open = "0";
  if (state) state.contextClip = null;
}

const FINISH_PASS_ACTIONS = {
  upscale: { label: "Upscale", flag: "upscaled" },
  dlss: { label: "DLSS5", flag: "dlss5" },
  face: { label: "Face Detailer", flag: "face_detailed" },
};

// Every selected shot on the timeline, left to right. A shot appears once
// even when both its video and audio clips are selected.
function selectedFinishShots(state) {
  const ids = new Set(selectionEntries(state).map((entry) => entry.id));
  if (!ids.size) return [];
  return (state?.project?.shots || [])
    .map((shot, index) => ({ shot, index }))
    .filter(({ shot }) => shot && ids.has(shot.id))
    .sort((left, right) =>
      (Number(left.shot.start) || 0) - (Number(right.shot.start) || 0)
      || left.index - right.index)
    .map(({ shot }) => shot);
}

// The selected clips a finishing pass still has to run on: a rendered clip
// whose own pass flag is not already true. A legacy clip with no flag is not
// skipped, matching the inspector and the server pass.
function finishPassTargets(state, action) {
  const spec = FINISH_PASS_ACTIONS[action];
  if (!spec) return [];
  return selectedFinishShots(state).filter((shot) =>
    Boolean(shot.segment) && shot[spec.flag] !== true);
}

function updateClipFinishButtons(state) {
  for (const [action, spec] of Object.entries(FINISH_PASS_ACTIONS)) {
    const button = state.clipMenu?.querySelector?.(`[data-clip-action="${action}"]`);
    if (!button) continue;
    const rendered = selectedFinishShots(state).filter((shot) => Boolean(shot.segment));
    const targets = finishPassTargets(state, action);
    button.disabled = targets.length === 0;
    if (!rendered.length) {
      button.title = `Select a rendered clip to run ${spec.label}`;
    } else if (!targets.length) {
      button.title = rendered.length === 1
        ? `The selected rendered clip already has ${spec.label} applied`
        : `The selected rendered clips already have ${spec.label} applied`;
    } else {
      const skipped = rendered.length - targets.length;
      button.title = `Run ${spec.label} on ${targets.length} selected clip${targets.length === 1 ? "" : "s"} in timeline order`
        + (skipped ? `, skipping ${skipped} that already ${skipped === 1 ? "has" : "have"} it applied` : "");
    }
  }
}

function openClipMenu(node, clip, clientX, clientY) {
  const state = node?._h3t;
  const shot = clip?.shot || projectShotById(state?.project, clip?.id);
  if (!state || !shot) return;
  const kind = clip?.kind === "audio" ? "audio" : "video";
  const linked = shotAudioLinked(shot);
  const entries = selectionEntries(state);
  const bothSelected = !linked
    && entries.some((entry) => entry.id === shot.id && entry.kind === "video")
    && entries.some((entry) => entry.id === shot.id && entry.kind === "audio");
  state.contextClip = { id: shot.id, kind };
  if (state.clipTitle) {
    const name = shot.label || shot.id;
    state.clipTitle.textContent = linked
      ? `Clip · ${name}`
      : bothSelected
        ? `Link video and audio · ${name}`
        : `Clip · ${name}`;
  }
  const unlink = state.clipUnlink || state.clipMenu?.querySelector?.('[data-clip-action="unlink"]');
  const link = state.clipLink || state.clipMenu?.querySelector?.('[data-clip-action="link"]');
  if (unlink) {
    unlink.hidden = !linked;
    unlink.disabled = !linked;
    unlink.title = "Separate this video and its audio so each can be moved, stretched or deleted alone";
  }
  if (link) {
    link.hidden = linked;
    link.disabled = linked || !bothSelected;
    link.title = bothSelected
      ? "Reconnect this video and its audio; they will share timing and edits again"
      : "Select both the video clip and its audio clip to link them";
  }
  updateClipFinishButtons(state);
  const menu = state.clipMenu;
  if (!menu) return;
  menu.dataset.open = "1";
  const width = Number(menu.offsetWidth) || 218;
  const height = Number(menu.offsetHeight) || 88;
  const viewWidth = Number(globalThis.window?.innerWidth) || 1024;
  const viewHeight = Number(globalThis.window?.innerHeight) || 768;
  menu.style.left = `${Math.max(6, Math.min(clientX + 6, viewWidth - width - 8))}px`;
  menu.style.top = `${Math.max(6, Math.min(clientY + 6, viewHeight - height - 8))}px`;
}

function applyClipAction(node, action) {
  const state = node?._h3t;
  const clip = state?.contextClip;
  if (!state || !clip) {
    closeClipMenu(node);
    return false;
  }
  let changed = false;
  if (action === "unlink") {
    changed = unlinkShotAudio(node, clip.id, clip.kind);
  } else if (action === "link") {
    changed = linkSelectedShotPairs(node) > 0;
  } else if (FINISH_PASS_ACTIONS[action]) {
    const targets = finishPassTargets(state, action);
    for (const target of targets) {
      void queueNodeAction(node, action, target.id);
    }
    changed = targets.length > 0;
  }
  closeClipMenu(node);
  return changed;
}

function marqueeClipBox(node, shot, kind) {
  const project = node?._h3t?.project;
  if (!shot || shot.covered_by) return null;
  if (kind === "video") {
    if (shotVideoDeleted(shot)) return null;
    const track = shotVideoTrack(shot, project);
    const top = videoLaneTop(project, track) + 20;
    return {
      left: xForTime(node, Number(shot.start) || 0),
      right: xForTime(node, Number(shot.end) || 0),
      top,
      bottom: top + LANE_H - 30,
    };
  }
  if (shotAudioDeleted(shot)) return null;
  const track = shotAudioTrack(shot, project);
  const top = audioLaneTop(project, track) + 18;
  const span = shotAudioSpan(shot);
  return {
    left: xForTime(node, span.start),
    right: xForTime(node, span.end),
    top,
    bottom: top + AUDIO_LANE_H - 24,
  };
}

function marqueeSelection(node, marquee) {
  const state = node?._h3t;
  const project = state?.project;
  if (!project || !marquee) return [];
  const box = {
    left: Math.min(marquee.startX, marquee.x),
    right: Math.max(marquee.startX, marquee.x),
    top: Math.min(marquee.startY, marquee.y),
    bottom: Math.max(marquee.startY, marquee.y),
  };
  const hits = new Map();
  for (const shot of project.shots || []) {
    if (!shot || shot.covered_by) continue;
    const linked = shotAudioLinked(shot);
    for (const kind of ["video", "audio"]) {
      if (!linked && (kind === "video" ? shotVideoDeleted(shot) : shotAudioDeleted(shot))) continue;
      const clipBox = marqueeClipBox(node, shot, kind);
      if (!clipBox) continue;
      const overlaps = box.right >= clipBox.left && box.left <= clipBox.right
        && box.bottom >= clipBox.top && box.top <= clipBox.bottom;
      if (!overlaps) continue;
      hits.set(linked ? `${shot.id}:linked` : `${shot.id}:${kind}`, {
        id: shot.id, kind: linked ? "linked" : kind,
      });
    }
  }
  return [...hits.values()];
}

function finishMarquee(node) {
  const state = node?._h3t;
  const marquee = state?.marquee;
  if (!state || !marquee) return;
  state.marquee = null;
  const hits = marqueeSelection(node, marquee);
  const combined = new Map();
  for (const entry of [...(marquee.base || []), ...hits]) {
    combined.set(`${entry.id}:${entry.kind}`, entry);
  }
  setTimelineSelection(node, [...combined.values()], { write: true, render: true });
}

// ---------------------------------------------------------------------------
// UI construction.

// The canvas pointer listeners. Kept out of buildUI so the pointer path can be
// wired up and driven without mounting the whole widget.
function bindCanvasPointerEvents(node) {
  const state = node._h3t;

  state.canvas.addEventListener("pointerdown", (event) => {
    event.stopPropagation();
    if (event.button === 0) {
      closeTransitionMenu(node);
      closeClipMenu(node);
    }
    const { x, y } = canvasPointer(state.canvas, event);
    canvasPointerDown(node, x, y, event);
  });

  state.canvas.addEventListener("contextmenu", (event) => {
    event.preventDefault();
    event.stopPropagation();
    const { x, y } = canvasPointer(state.canvas, event);
    const cut = timelineCutAt(node, x, y);
    if (cut) {
      closeClipMenu(node);
      openTransitionMenu(node, cut, event.clientX, event.clientY);
      return;
    }
    const clip = clipAtPoint(node, x, y);
    if (!clip) {
      closeTransitionMenu(node);
      closeClipMenu(node);
      return;
    }
    closeTransitionMenu(node);
    if (!clipSelected(state, clip.shot, clip.kind)) {
      selectShot(node, clip.shot.id, false, clip.kind);
    }
    openClipMenu(node, clip, event.clientX, event.clientY);
  });

  state.canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    event.stopPropagation();
    zoomBy(node, event.deltaY < 0 ? 1.15 : 1 / 1.15);
  }, { passive: false });

  state.canvas.addEventListener("pointermove", (event) => {
    const { x, y } = canvasPointer(state.canvas, event);
    canvasPointerMove(node, x, y);
  });

  state.canvas.addEventListener("pointerup", (event) => {
    const { x, y } = canvasPointer(state.canvas, event);
    if (state.marquee) {
      state.marquee.x = x;
      state.marquee.y = y;
      finishMarquee(node);
      try {
        state.canvas.releasePointerCapture?.(event.pointerId);
      } catch {
        // Ignore an uncaptured synthetic pointer.
      }
      state.canvas.style.cursor = "crosshair";
      state.canvas.title = "";
      return;
    }
    if (state.scrub) {
      state.scrub = null;
      try {
        state.canvas.releasePointerCapture?.(event.pointerId);
      } catch {
        // Ignore an uncaptured synthetic pointer.
      }
      state.canvas.style.cursor = "crosshair";
      state.canvas.title = "";
      writeProject(node);
      renderAll(node);
      return;
    }
    if (state.edgeDrag) {
      state.edgeDrag = null;
      try {
        state.canvas.releasePointerCapture?.(event.pointerId);
      } catch {
        // Ignore an uncaptured synthetic pointer.
      }
      state.canvas.style.cursor = "crosshair";
      state.canvas.title = "";
      writeProject(node);
      renderAll(node);
      return;
    }
    if (!state.drag) return;
    const drag = state.drag;
    state.drag = null;
    try {
      state.canvas.releasePointerCapture?.(event.pointerId);
    } catch {
      // Ignore a pointer that was not captured (for example on a synthetic event).
    }
    state.canvas.style.cursor = "grab";
    state.canvas.title = "";
    if (drag.moved && drag.reorder) {
      reorderShot(node, drag.id, insertionIndexForX(node, x, drag.track ?? 0));
    } else if (drag.moved) {
      // The clip stays where it was dropped, with any empty space it left.
      orderShotsByTimeline(state.project);
      writeProject(node);
      renderAll(node);
    }
  });

  state.canvas.addEventListener("pointercancel", () => {
    state.drag = null;
    state.edgeDrag = null;
    state.scrub = null;
    state.marquee = null;
    state.canvas.style.cursor = "crosshair";
    state.canvas.title = "";
    scheduleDraw(node);
  });
}


// A small circled i beside every tab label opens instructions for that one tab.
// The info button is a sibling of the label inside the pill, not nested inside
// the label button, so clicking it never changes the view or settings tab.
function timelineShortcutsAllowed(node, event) {
  const state = node._h3t;
  if (state?.help?.dataset.open === "1") return false;
  const target = event?.target;
  if (target?.closest?.(".h3t-tab-info,.h3t-help")) return false;
  return true;
}

// One visual pill owns the label and its info control, whether the pill is a
// settings tab or a top-level view. The label and the info button stay separate
// controls so neither is nested inside the other; clicking the pill's padding
// selects it, and the info button consumes its own click.
function pillWrap(node, button, kind, select) {
  const wrap = el("span", kind === "tab" ? "h3t-tab-wrap" : "h3t-view-wrap");
  if (kind === "tab") {
    wrap.dataset.tab = button.dataset.tab;
    wrap.appendChild(button);
  } else {
    wrap.dataset.view = button.dataset.view;
    button.parentNode?.insertBefore(wrap, button);
    wrap.appendChild(button);
  }
  wrap.appendChild(tabInfoButton(node, button.dataset[kind], button.textContent));
  wrap.addEventListener("click", (event) => {
    if (event.target === button) return;
    if (event.target?.closest?.(".h3t-tab-info")) return;
    select();
  });
  button.addEventListener("click", select);
  return wrap;
}

function tabInfoButton(node, id, label) {
  const info = el("button", "h3t-tab-info", "i");
  info.type = "button";
  info.dataset.info = id;
  info.title = `Instructions for ${label}`;
  info.setAttribute("aria-label", `Instructions for ${label}`);
  info.setAttribute("aria-haspopup", "dialog");
  info.addEventListener("pointerdown", (event) => event.stopPropagation());
  info.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    openTabHelp(node, id);
  });
  return info;
}

function openTabHelp(node, id) {
  const state = node._h3t;
  if (!state?.help) return;
  const help = TAB_HELP[id] || {
    title: prettyName(id),
    summary: "These instructions cover only the controls on this tab.",
    points: ["Nothing else on other tabs is affected by these controls."],
  };
  state.helpTitle.textContent = help.title || prettyName(id);
  state.helpBody.textContent = "";
  state.helpBody.appendChild(el("p", "", help.summary || ""));
  const list = el("ul", "");
  for (const point of help.points || []) {
    if (point) list.appendChild(el("li", "", point));
  }
  if (list.children.length) state.helpBody.appendChild(list);
  const title = help.title || prettyName(id);
  state.helpCard?.setAttribute("aria-label", `${title} instructions`);
  state.help.dataset.open = "1";
  state.help.setAttribute("aria-hidden", "false");
  state.helpReturnFocus = document.activeElement;
  state.helpClose?.focus();
  if (state.helpKey) document.removeEventListener("keydown", state.helpKey, true);
  state.helpKey = (event) => {
    if (event.key === "Tab") {
      const first = state.helpClose;
      const last = state.helpDone;
      if (!first || !last) return;
      const active = document.activeElement;
      if (event.shiftKey && (active === first || active !== last)) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && (active === last || active !== first)) {
        event.preventDefault();
        first.focus();
      }
      return;
    }
    if (event.key !== "Escape") return;
    event.preventDefault();
    closeTabHelp(node);
  };
  document.addEventListener("keydown", state.helpKey, true);
}

function closeTabHelp(node) {
  const state = node._h3t;
  if (!state?.help) return;
  state.help.dataset.open = "0";
  state.help.setAttribute("aria-hidden", "true");
  if (state.helpKey) document.removeEventListener("keydown", state.helpKey, true);
  state.helpKey = null;
  state.helpBody.textContent = "";
  const target = state.helpReturnFocus;
  state.helpReturnFocus = null;
  if (target && typeof target.focus === "function") target.focus();
}

function buildUI(node) {
  ensureStyle();
  const state = node._h3t = {
    project: null,
    selected: null,
    selectedKind: null,
    selection: undefined,
    marquee: null,
    zoom: DEFAULT_ZOOM,
    tab: "models",
    cardOpen: {},
    controls: [],
    tabButtons: [],
    viewButtons: [],
    monitorCpu: null,
    monitorDisk: null,
    monitorRam: null,
    monitorVram: null,
    monitorTimer: null,
    monitorToken: 0,
    monitorStopped: false,
    visibilityHandler: null,
    view: "write",
    settingsReturn: "write",
    settingsButton: null,
    writePane: null,
    writeEditors: [],
    panes: [],
    dirDialog: null,
    dirPath: null,
    dirList: null,
    dirRoots: null,
    dirStatus: null,
    dirNewRow: null,
    dirNewName: null,
    dirCreating: false,
    dirCurrent: "",
    dirParent: "",
    dirWritable: true,
    dirBusy: false,
    references: null,
    audioOptions: [],
    busy: false,
    generateStatus: {},
    renderStatus: null,
    queueAllButton: null,
    expandButton: null,
    launchButton: null,
    collapsed: false,
    domWidget: null,
    studioHost: null,
    studioHome: null,
    expandKey: null,
    progress: { active: false, value: 0, hideTimer: 0 },
    progressRing: null,
    progressLabel: null,
    progressValue: null,
    progressHandlers: null,
    exportProgress: null,
    exportProgressBar: null,
    exportProgressFill: null,
    exportProgressText: null,
    exportProgressPct: null,
    queueNext: null,
    queueNextText: null,
    queueNextList: null,
    queueNextLabel: "",
    queueNextItems: [],
    queueNextEntries: [],
    queueNextToken: 0,
    queueNextTimer: 0,
    actionQueue: [],
    nextActionTaskId: 0,
    activeActionTask: null,
    actionQueueRunning: false,
    assetProgress: null,
    assetProgressBar: null,
    assetProgressFill: null,
    assetProgressLabel: null,
    blockingRebuilding: false,
    blockingRegen: null,
    blockingJob: "idle",
    queuedRuns: [],
    fullscreenKey: null,
    confirmDialog: null,
    confirmGoButton: null,
    editDialog: null,
    editTitle: null,
    editInput: null,
    editStatus: null,
    editTarget: null,
    errorDialog: null,
    errorBrief: null,
    errorType: null,
    errorClose: null,
    cancelButton: null,
    exportButton: null,
    exportLink: null,
    undoButton: null,
    redoButton: null,
    scroller: null,
    undoStack: [],
    redoStack: [],
    historySnapshot: null,
    historySignature: null,
    historyApplying: false,
    zoomAnchorTime: null,
    playing: false,
    monitorAudio: null,
    playHandle: null,
    scrub: null,
    lastPlayTime: 0,
    planTimer: null,
    writeTimer: null,
    saveFileTimer: null,
    fileState: null,
    fileError: "",
    saveToken: 0,
    retrying: false,
    loaded: false,
    storeRoot: "",
    manager: null,
    managerGrid: null,
    managerStatus: null,
    managerNew: null,
    managerSub: null,
    managerFileInput: null,
    managerList: [],
    managerBusy: false,
    managerCreating: false,
    newNameInput: null,
    storeInput: null,
    dirPurpose: "",
    confirmTitle: null,
    confirmBody: null,
    confirmAction: null,
    inspector: null,
    screenStack: null,
    screenTint: null,
    screenEdgeBlur: null,
    screenVignette: null,
    screenGrain: null,
    screenScratches: null,
    screenScanLines: null,
    screenCaFilterRed: null,
    screenCaFilterBlue: null,
    screenLeaveMatrix: null,
    screenLeaveSaturate: null,
    screenLeaveAdjustMatrix: null,
    screenLeaveAdjustSaturate: null,
    effectPreview: "",
    screenMorph: null,
    morphImages: [],
    morph: null,
    morphCache: new Map(),
    morphLoading: new Set(),
    help: null,
    helpCard: null,
    helpTitle: null,
    helpBody: null,
    helpClose: null,
    helpDone: null,
    helpKey: null,
    helpReturnFocus: null,
    shotEditor: null,
    shotExpanded: {},
  };

  const root = el("div", "h3t-root");
  root.innerHTML = `
    <button class="h3t-launch" data-act="launch" type="button" title="Open the studio in the full window">Launch Studio</button>
    <div class="h3t-head">
      <div class="h3t-head-left">
        <button class="h3t-manager-open" data-act="open-manager" type="button" title="Create, open or delete film projects">Project Manager</button>
        <div class="h3t-meta"></div>
      </div>
      <span class="h3t-queue-status"></span>
      <div class="h3t-head-right">
        <span class="h3t-file-state" data-state="idle" hidden></span>
        <span class="h3t-manager-error" role="alert" hidden>
          <span class="h3t-manager-error-text"></span>
          <button data-act="dismiss-manager-error" type="button" title="Dismiss this message">✕</button>
        </span>
        <div class="h3t-actions">
          <button class="h3t-queue-all" data-act="queue-all" title="Queue every dirty shot; finished shots are reused from the hash cache">Queue all</button>
          <button data-act="cancel" title="Cancel the running ComfyUI queue or export; finished shots are kept for resume">Cancel</button>
          <button data-act="replan" title="Re-plan the shots from the prompt and apply the planned lengths">Re-plan</button>
          <button class="h3t-settings-toggle" data-act="settings" data-view="settings" type="button" title="Settings" aria-label="Settings" aria-pressed="false">⚙</button>
          <button data-act="expand" type="button" title="Expand the studio to fill the window" aria-label="Expand the studio to fill the window" aria-pressed="false">⛶</button>
        </div>
      </div>
    </div>
    <div class="h3t-views"></div>
    <div class="h3t-write-pane"></div>
    <div class="h3t-generate-view">
    <div class="h3t-monitor">
      <div class="h3t-stage">
      <div class="h3t-inspector" data-open="0"></div>
      <div class="h3t-screen">
        <div class="h3t-screen-adjust">
          <div class="h3t-screen-stack">
            <video class="h3t-screen-video" muted playsinline preload="auto" data-slot="a"></video>
            <video class="h3t-screen-video" muted playsinline preload="auto" data-slot="b"></video>
            <div class="h3t-screen-morph" data-open="0"></div>
            <div class="h3t-screen-tint"></div>
            <div class="h3t-screen-fx" data-fx="edge" data-on="0"></div>
            <div class="h3t-screen-fx" data-fx="vignette" data-on="0"></div>
            <div class="h3t-screen-fx" data-fx="grain" data-on="0"></div>
            <div class="h3t-screen-fx" data-fx="scratch" data-on="0"></div>
            <div class="h3t-screen-fx" data-fx="scanlines" data-on="0"></div>
          </div>
          <div class="h3t-screen-adj-fx">
            <div class="h3t-screen-fx" data-fx="edge" data-on="0"></div>
            <div class="h3t-screen-fx" data-fx="vignette" data-on="0"></div>
            <div class="h3t-screen-fx" data-fx="grain" data-on="0"></div>
            <div class="h3t-screen-fx" data-fx="scratch" data-on="0"></div>
            <div class="h3t-screen-fx" data-fx="scanlines" data-on="0"></div>
          </div>
        </div>
        <audio class="h3t-screen-audio" preload="auto"></audio>
        <div class="h3t-screen-empty">
          <b class="h3t-screen-title">No rendered shot</b>
          <span class="h3t-screen-text">Queue the film to fill the timeline</span>
        </div>
        <div class="h3t-screen-tag"></div>
      </div>
      </div>
      <div class="h3t-transport">
        <div class="h3t-transport-left">
          <button data-act="start" title="Jump to start">⏮</button>
          <button data-act="prev" title="Previous frame">◀</button>
          <button data-act="play" title="Play / pause (Space)">▶</button>
          <button data-act="next" title="Next frame">▶|</button>
          <button data-act="end" title="Jump to end">⏭</button>
          <span class="h3t-tc">00:00.000</span>
          <span class="h3t-tc-total">/ 00:00.000</span>
          <span class="h3t-transport-shot">—</span>
        </div>
        <div class="h3t-export-progress" data-role="export-progress" hidden role="progressbar" aria-label="Export progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
          <span class="h3t-export-progress-text">Preparing export...</span>
          <span class="h3t-export-progress-track"><span class="h3t-export-progress-fill"></span></span>
          <span class="h3t-export-progress-pct">…</span>
        </div>
        <div class="h3t-transport-right">
          <button data-act="fit" title="Fit the film in the timeline">Fit</button>
          <button data-act="zoom-out" title="Zoom out">−</button>
          <button data-act="zoom-in" title="Zoom in">+</button>
          <button data-act="fullscreen" title="Fullscreen monitor">⛶</button>
          <button class="h3t-cut-playhead" data-act="cut-playhead" type="button" title="Cut the clip under the playhead (S)" aria-label="Cut the clip under the playhead">✂</button>
          <button class="h3t-find-cuts" data-act="find-cuts" type="button" title="Scan every rendered clip for hard cuts and split each at every one">Find cuts</button>
          <a class="h3t-export-link" data-role="export-link" target="_blank" rel="noopener" hidden>Download export</a>
          <button class="h3t-undo" data-act="undo" type="button" title="Undo the last timeline edit (Ctrl/Cmd+Z)">↶</button>
          <button class="h3t-redo" data-act="redo" type="button" title="Redo the last undone edit (Ctrl/Cmd+Shift+Z)">↷</button>
          <button class="h3t-export-btn" data-act="export" title="Join every rendered shot and its audio into one MP4">Export</button>
        </div>
      </div>
    </div>
    <div class="h3t-timeline">
      <div class="h3t-scroll"><canvas class="h3t-canvas"></canvas></div>
      <div class="h3t-tracks">
        <button data-act="track-video-add" type="button" title="Add a video track (V2, V3, …)">+ V</button>
        <button data-act="track-video-remove" type="button" title="Remove the last video track and move its shots down">− V</button>
        <button data-act="track-audio-add" type="button" title="Add an audio track (A2, A3, …)">+ A</button>
        <button data-act="track-audio-remove" type="button" title="Remove the last audio track and move its audio down">− A</button>
        <button data-act="adjustment-add" type="button" title="Add an adjustment layer over the selected clip; it applies its grade and effects to every video track below it">+ ADJ</button>
        <button data-act="adjustment-remove" type="button" title="Remove the selected adjustment layer, or the last one">− ADJ</button>
      </div>
      <div class="h3t-warn" data-role="transition-warning" hidden>Effect transitions apply to single-track exports only; extra tracks hard-cut.</div>
      <div class="h3t-foot">
        <span class="h3t-time">00:00.000</span>
        <span class="h3t-duration"></span>
        <span class="h3t-zoom"></span>
        <span class="h3t-hint">Right-click a clip to link or unlink its audio, or run Upscale, DLSS5 or Face Detailer on the selected clips in order · right-click a cut to add a transition · click the eye to hide a video track or the adjustment layer, or the speaker to mute an audio track · click a video clip to select it and seek · click an audio clip to select it · Shift-click clips or drag a box on empty space to select several · drag a clip to slide it (the space stays and exports as black) · Alt-drag to reorder · drag an edge to trim or extend (later clips shift) · click a gap to close it · click empty space to clear the selection · wheel to zoom</span>
      </div>
    </div>
    </div>
    <div class="h3t-settings">
      <div class="h3t-tabs"></div>
      <div class="h3t-panes"></div>
    </div>
    <div class="h3t-transition-menu" data-open="0" data-ready="0" role="menu" aria-label="Transition at this cut">
      <div class="h3t-transition-title" data-role="transition-title">Add transition</div>
      <button data-transition="cross dissolve" type="button" role="menuitem">Crossfade</button>
      <button data-transition="dip to color" type="button" role="menuitem">Dip to color</button>
      <button data-transition="morph cut" type="button" role="menuitem">Morph cut</button>
      <button data-transition="remove" type="button" role="menuitem">Remove transition</button>
      <button data-role="transition-continue" data-act="transition-close" type="button" role="menuitem">Close</button>
    </div>
    <div class="h3t-clip-menu" data-open="0" role="menu" aria-label="Clip actions">
      <div class="h3t-clip-title" data-role="clip-title">Clip</div>
      <button data-clip-action="unlink" type="button" role="menuitem">🔗 Unlink video and audio</button>
      <button data-clip-action="link" type="button" role="menuitem">🔗 Link video and audio</button>
      <div class="h3t-clip-sep" aria-hidden="true"></div>
      <button data-clip-action="upscale" type="button" role="menuitem">Upscale</button>
      <button data-clip-action="dlss" type="button" role="menuitem">DLSS5</button>
      <button data-clip-action="face" type="button" role="menuitem">Face Detailer</button>
    </div>
    <div class="h3t-manager" data-open="0" data-locked="0">
      <div class="h3t-manager-card">
        <div class="h3t-manager-head">
          <b>Project Manager</b>
          <span class="h3t-manager-sub">Create, open or delete a film project</span>
          <button class="h3t-manager-close" data-act="manager-close" type="button" title="Close the project manager">✕</button>
        </div>
        <div class="h3t-manager-toolbar">
          <button class="h3t-manager-primary" data-act="manager-new" type="button">+ New Project</button>
          <button data-act="manager-load-browse" type="button" title="Browse to a saved h3_project.json">Load Project…</button>
          <input class="h3t-manager-file" spellcheck="false" placeholder="Path to h3_project.json or a project folder" aria-label="Project file path" />
          <button data-act="manager-load-path" type="button" title="Load the typed project file or folder">Load</button>
          <div class="h3t-manager-store">
            <span>Projects folder</span>
            <input class="h3t-manager-store-path" spellcheck="false" readonly aria-label="Projects folder" title="Every project is a folder inside this one" />
            <button data-act="manager-store-change" type="button" title="Choose another folder; every project moves with it">Change…</button>
          </div>
        </div>
        <div class="h3t-manager-new" data-open="0">
          <input class="h3t-manager-name" spellcheck="false" placeholder="Project name" aria-label="New project name" />
          <button class="h3t-manager-create" data-act="manager-create" type="button">Create project</button>
          <button data-act="manager-new-cancel" type="button">Cancel</button>
        </div>
        <div class="h3t-manager-status"></div>
        <div class="h3t-manager-grid"></div>
        <div class="h3t-manager-hint">Each project is a folder named for it inside the projects folder, holding <code>h3_project.json</code> with the full timeline and every node setting in it. Changing the projects folder moves every project there. Deleting a project removes that folder and everything generated inside it.</div>
      </div>
    </div>
    <div class="h3t-confirm" data-open="0">
      <div class="h3t-confirm-card">
        <b class="h3t-confirm-title">Are you sure?</b>
        <p class="h3t-confirm-body"></p>
        <div class="h3t-confirm-actions">
          <button data-act="confirm-cancel" type="button">Cancel</button>
          <button class="h3t-confirm-go" data-act="confirm-go" type="button">Delete</button>
        </div>
      </div>
    </div>
    <div class="h3t-edit" data-open="0">
      <div class="h3t-edit-card" role="dialog" aria-modal="true" aria-label="Edit generated asset">
        <b class="h3t-edit-title">Edit asset</b>
        <p>This redraws the same picture from itself, not from a new seed. Say what to change and press Apply.</p>
        <textarea class="h3t-edit-input" rows="3" maxlength="300" spellcheck="false" placeholder="e.g. Remove the hand from the image" aria-label="Edit instruction"></textarea>
        <p class="h3t-edit-hint">The edit redraws <Picture 1> at the card's own size and keeps its shape. It always runs at full strength, because a lower strength does not change the picture.</p>
        <div class="h3t-edit-status" role="status"></div>
        <div class="h3t-confirm-actions">
          <button data-act="edit-cancel" type="button">Cancel</button>
          <button class="h3t-confirm-go" data-act="edit-apply" type="button">Apply edit</button>
        </div>
      </div>
    </div>
    <div class="h3t-error" data-open="0">
      <div class="h3t-error-card" role="alertdialog" aria-modal="true" aria-label="Run failed">
        <b class="h3t-error-title">The run failed</b>
        <p class="h3t-error-type" hidden></p>
        <div class="h3t-error-brief"></div>
        <p class="h3t-error-hint">Check the console for more information and the full traceback.</p>
        <div class="h3t-confirm-actions">
          <button data-act="error-close" type="button">Close</button>
        </div>
      </div>
    </div>
    <div class="h3t-dir-dialog" data-open="0">
      <div class="h3t-dir-card">
        <div class="h3t-dir-head">
          <b>Choose project folder</b>
          <button class="h3t-dir-close" data-act="dir-close" title="Close">✕</button>
        </div>
        <div class="h3t-dir-nav">
          <button data-act="dir-up" title="Parent folder">↑ Up</button>
          <input class="h3t-dir-path" spellcheck="false" placeholder="Type a folder path" />
          <button data-act="dir-go" title="Open this path">Go</button>
          <button data-act="dir-new-toggle" title="Create a new folder in this folder">+ New folder</button>
        </div>
        <div class="h3t-dir-newrow" data-open="0">
          <input class="h3t-dir-name" spellcheck="false" aria-label="New folder name" placeholder="New folder name" />
          <button data-act="dir-create" title="Create the folder and open it">Create</button>
          <button data-act="dir-new-cancel" title="Cancel">Cancel</button>
        </div>
        <div class="h3t-dir-roots"></div>
        <div class="h3t-dir-list"></div>
        <div class="h3t-dir-foot">
          <span class="h3t-dir-status"></span>
          <button class="h3t-dir-use" data-act="dir-use">Use this folder</button>
        </div>
      </div>
    </div>
    <div class="h3t-lightbox">
      <button class="h3t-lightbox-close" data-act="lightbox-close">Close</button>
      <img alt="" />
      <video controls playsinline></video>
      <figcaption></figcaption>
      <div class="h3t-lightbox-hint">Esc or the Close button returns to the timeline</div>
    </div>
    <svg class="h3t-screen-filters" aria-hidden="true" focusable="false">
      <filter id="h3t-screen-ca" x="-6%" y="-6%" width="112%" height="112%" color-interpolation-filters="sRGB">
        <feColorMatrix in="SourceGraphic" type="matrix" values="1 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 1 0" result="h3t-ca-r"/>
        <feOffset id="h3t-ca-red" in="h3t-ca-r" dx="0" dy="0" result="h3t-ca-r2"/>
        <feColorMatrix in="SourceGraphic" type="matrix" values="0 0 0 0 0  0 1 0 0 0  0 0 0 0 0  0 0 0 1 0" result="h3t-ca-g"/>
        <feColorMatrix in="SourceGraphic" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 1 0 0  0 0 0 1 0" result="h3t-ca-b"/>
        <feOffset id="h3t-ca-blue" in="h3t-ca-b" dx="0" dy="0" result="h3t-ca-b2"/>
        <feBlend in="h3t-ca-r2" in2="h3t-ca-g" mode="screen" result="h3t-ca-rg"/>
        <feBlend in="h3t-ca-rg" in2="h3t-ca-b2" mode="screen"/>
      </filter>
      <filter id="h3t-screen-ca-adjust" x="-6%" y="-6%" width="112%" height="112%" color-interpolation-filters="sRGB">
        <feColorMatrix in="SourceGraphic" type="matrix" values="1 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 1 0" result="h3t-a-ca-r"/>
        <feOffset id="h3t-adjust-ca-red" in="h3t-a-ca-r" dx="0" dy="0" result="h3t-a-ca-r2"/>
        <feColorMatrix in="SourceGraphic" type="matrix" values="0 0 0 0 0  0 1 0 0 0  0 0 0 0 0  0 0 0 1 0" result="h3t-a-ca-g"/>
        <feColorMatrix in="SourceGraphic" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 1 0 0  0 0 0 1 0" result="h3t-a-ca-b"/>
        <feOffset id="h3t-adjust-ca-blue" in="h3t-a-ca-b" dx="0" dy="0" result="h3t-a-ca-b2"/>
        <feBlend in="h3t-a-ca-r2" in2="h3t-a-ca-g" mode="screen" result="h3t-a-ca-rg"/>
        <feBlend in="h3t-a-ca-rg" in2="h3t-a-ca-b2" mode="screen"/>
      </filter>
      <filter id="h3t-screen-leave" x="0" y="0" width="100%" height="100%" color-interpolation-filters="sRGB">
        <feColorMatrix id="h3t-leave-matrix" in="SourceGraphic" type="matrix" values="0.5 0 0 0 0  0 0.5 0 0 0.5  0 0 0.5 0 0.5  0 0 0 1 0" result="h3t-lc-diff"/>
        <feBlend in="h3t-lc-diff" in2="h3t-lc-diff" mode="multiply" result="h3t-lc-sq"/>
        <feComposite in="h3t-lc-sq" in2="h3t-lc-diff" operator="arithmetic" k1="0" k2="4" k3="-4" k4="1" result="h3t-lc-d2"/>
        <feColorMatrix in="h3t-lc-d2" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0.333333 0.333333 0.333333 0 0" result="h3t-lc-avg"/>
        <feComponentTransfer in="h3t-lc-avg" result="h3t-lc-mask">
          <feFuncA type="linear" slope="-2.777778" intercept="1"/>
        </feComponentTransfer>
        <feColorMatrix id="h3t-leave-saturate" in="SourceGraphic" type="saturate" values="1" result="h3t-lc-base"/>
        <feComposite in="SourceGraphic" in2="h3t-lc-mask" operator="in" result="h3t-lc-keep"/>
        <feComposite in="h3t-lc-keep" in2="h3t-lc-base" operator="over"/>
      </filter>
      <filter id="h3t-screen-leave-adjust" x="0" y="0" width="100%" height="100%" color-interpolation-filters="sRGB">
        <feColorMatrix id="h3t-leave-adjust-matrix" in="SourceGraphic" type="matrix" values="0.5 0 0 0 0  0 0.5 0 0 0.5  0 0 0.5 0 0.5  0 0 0 1 0" result="h3t-lca-diff"/>
        <feBlend in="h3t-lca-diff" in2="h3t-lca-diff" mode="multiply" result="h3t-lca-sq"/>
        <feComposite in="h3t-lca-sq" in2="h3t-lca-diff" operator="arithmetic" k1="0" k2="4" k3="-4" k4="1" result="h3t-lca-d2"/>
        <feColorMatrix in="h3t-lca-d2" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0.333333 0.333333 0.333333 0 0" result="h3t-lca-avg"/>
        <feComponentTransfer in="h3t-lca-avg" result="h3t-lca-mask">
          <feFuncA type="linear" slope="-2.777778" intercept="1"/>
        </feComponentTransfer>
        <feColorMatrix id="h3t-leave-adjust-saturate" in="SourceGraphic" type="saturate" values="1" result="h3t-lca-base"/>
        <feComposite in="SourceGraphic" in2="h3t-lca-mask" operator="in" result="h3t-lca-keep"/>
        <feComposite in="h3t-lca-keep" in2="h3t-lca-base" operator="over"/>
      </filter>
    </svg>
    <div class="h3t-help" data-open="0" aria-hidden="true">
      <div class="h3t-help-card" role="dialog" aria-modal="true" aria-label="Tab instructions">
        <div class="h3t-help-head">
          <span class="h3t-help-kicker">This tab</span>
          <b class="h3t-help-title"></b>
          <button class="h3t-help-close" data-act="help-close" type="button" aria-label="Close instructions">✕</button>
        </div>
        <div class="h3t-help-body"></div>
        <div class="h3t-help-foot">
          <span class="h3t-help-scope">These instructions cover only the controls on this tab.</span>
          <button class="h3t-help-done" data-act="help-done" type="button">Got it</button>
        </div>
      </div>
    </div>
    <div class="h3t-progress-ring" data-visible="0" role="progressbar" aria-label="Render progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
      <svg viewBox="0 0 48 48" aria-hidden="true" focusable="false">
        <circle class="h3t-progress-track" cx="24" cy="24" r="20"></circle>
        <circle class="h3t-progress-value" pathLength="100" cx="24" cy="24" r="20"></circle>
      </svg>
      <span class="h3t-progress-pct">0%</span>
    </div>
    <div class="h3t-queue-next" data-visible="0" role="status" aria-live="polite">
      <span class="h3t-queue-next-text"></span>
      <div class="h3t-queue-next-list"></div>
    </div>
  `;
  state.root = root;
  state.expandButton = root.querySelector('[data-act="expand"]');
  state.launchButton = root.querySelector('[data-act="launch"]');
  state.settingsButton = root.querySelector('[data-act="settings"]');
  state.progressRing = root.querySelector(".h3t-progress-ring");
  state.progressLabel = root.querySelector(".h3t-progress-pct");
  state.progressValue = root.querySelector(".h3t-progress-value");
  state.exportProgressBar = root.querySelector('[data-role="export-progress"]');
  state.exportProgressFill = root.querySelector(".h3t-export-progress-fill");
  state.exportProgressText = root.querySelector(".h3t-export-progress-text");
  state.exportProgressPct = root.querySelector(".h3t-export-progress-pct");
  state.queueNext = root.querySelector(".h3t-queue-next");
  state.queueNextText = root.querySelector(".h3t-queue-next-text");
  state.queueNextList = root.querySelector(".h3t-queue-next-list");
  state.canvas = root.querySelector(".h3t-canvas");
  state.meta = root.querySelector(".h3t-meta");
  state.fileState = root.querySelector(".h3t-file-state");
  state.timeLabel = root.querySelector(".h3t-time");
  state.durationLabel = root.querySelector(".h3t-duration");
  state.zoomLabel = root.querySelector(".h3t-zoom");
  state.tabBar = root.querySelector(".h3t-tabs");
  state.queueStatus = root.querySelector(".h3t-queue-status");
  state.queueAllButton = root.querySelector('[data-act="queue-all"]');
  state.confirmDialog = root.querySelector(".h3t-confirm");
  state.confirmGoButton = root.querySelector('[data-act="confirm-go"]');
  state.cancelButton = root.querySelector('[data-act="cancel"]');
  state.exportButton = root.querySelector('[data-act="export"]');
  state.exportLink = root.querySelector('[data-role="export-link"]');
  state.undoButton = root.querySelector('[data-act="undo"]');
  state.redoButton = root.querySelector('[data-act="redo"]');
  state.scroller = root.querySelector(".h3t-scroll");
  state.renderStatus = state.queueStatus;
  state.paneHost = root.querySelector(".h3t-panes");
  state.screen = root.querySelector(".h3t-screen");
  state.screenVideos = [...root.querySelectorAll(".h3t-screen-video")];
  for (const video of state.screenVideos) {
    // A seek asked for before the clip has its metadata is kept on the element
    // and lands as soon as the browser knows the duration.
    video.addEventListener("loadedmetadata", () => {
      const target = Number(video.dataset.seek);
      if (!Number.isFinite(target)) return;
      try { video.currentTime = target; } catch (error) { /* seek is best effort */ }
    });
  }
  state.screenAudio = root.querySelector(".h3t-screen-audio");
  state.screenAudio?.addEventListener("loadedmetadata", () => {
    const target = Number(state.screenAudio.dataset.seek);
    if (!Number.isFinite(target)) return;
    try { state.screenAudio.currentTime = target; } catch (error) { /* seek is best effort */ }
  });
  state.inspector = root.querySelector(".h3t-inspector");
  state.screenStack = root.querySelector(".h3t-screen-stack");
  state.screenAdjustWeave = root.querySelector(".h3t-screen-adjust");
  state.screenAdjustEdgeBlur = root.querySelector('.h3t-screen-adj-fx .h3t-screen-fx[data-fx="edge"]');
  state.screenAdjustVignette = root.querySelector('.h3t-screen-adj-fx .h3t-screen-fx[data-fx="vignette"]');
  state.screenAdjustGrain = root.querySelector('.h3t-screen-adj-fx .h3t-screen-fx[data-fx="grain"]');
  state.screenAdjustScratches = root.querySelector('.h3t-screen-adj-fx .h3t-screen-fx[data-fx="scratch"]');
  state.screenAdjustScanLines = root.querySelector('.h3t-screen-adj-fx .h3t-screen-fx[data-fx="scanlines"]');
  state.screenTint = root.querySelector(".h3t-screen-tint");
  state.screenEdgeBlur = root.querySelector('.h3t-screen-fx[data-fx="edge"]');
  state.screenVignette = root.querySelector('.h3t-screen-fx[data-fx="vignette"]');
  state.screenGrain = root.querySelector('.h3t-screen-fx[data-fx="grain"]');
  state.screenScratches = root.querySelector('.h3t-screen-fx[data-fx="scratch"]');
  state.screenScanLines = root.querySelector('.h3t-screen-fx[data-fx="scanlines"]');
  state.screenCaFilterRed = root.querySelector("#h3t-ca-red");
  state.screenCaFilterBlue = root.querySelector("#h3t-ca-blue");
  state.screenCaAdjustRed = root.querySelector("#h3t-adjust-ca-red");
  state.screenCaAdjustBlue = root.querySelector("#h3t-adjust-ca-blue");
  state.screenLeaveMatrix = root.querySelector("#h3t-leave-matrix");
  state.screenLeaveSaturate = root.querySelector("#h3t-leave-saturate");
  state.screenLeaveAdjustMatrix = root.querySelector("#h3t-leave-adjust-matrix");
  state.screenLeaveAdjustSaturate = root.querySelector("#h3t-leave-adjust-saturate");
  state.screenMorph = root.querySelector(".h3t-screen-morph");
  state.screenEmpty = root.querySelector(".h3t-screen-empty");
  state.screenEmptyTitle = root.querySelector(".h3t-screen-title");
  state.screenEmptyText = root.querySelector(".h3t-screen-text");
  state.screenTag = root.querySelector(".h3t-screen-tag");
  state.transportTime = root.querySelector(".h3t-tc");
  state.transportTotal = root.querySelector(".h3t-tc-total");
  state.transportShot = root.querySelector(".h3t-transport-shot");
  state.playButton = root.querySelector('[data-act="play"]');
  state.cutButton = root.querySelector('[data-act="cut-playhead"]');
  state.findCutsButton = root.querySelector('[data-act="find-cuts"]');
  state.lightbox = root.querySelector(".h3t-lightbox");
  state.lightboxImg = state.lightbox?.querySelector("img");
  state.lightboxVideo = state.lightbox?.querySelector("video");
  state.lightboxCaption = state.lightbox?.querySelector("figcaption");
  state.help = root.querySelector(".h3t-help");
  state.helpCard = state.help?.querySelector(".h3t-help-card");
  state.helpTitle = state.help?.querySelector(".h3t-help-title");
  state.helpBody = state.help?.querySelector(".h3t-help-body");
  state.helpClose = state.help?.querySelector(".h3t-help-close");
  state.helpDone = state.help?.querySelector('[data-act="help-done"]');
  state.dirDialog = root.querySelector(".h3t-dir-dialog");
  state.dirPath = root.querySelector(".h3t-dir-path");
  state.dirList = root.querySelector(".h3t-dir-list");
  state.dirRoots = root.querySelector(".h3t-dir-roots");
  state.dirStatus = root.querySelector(".h3t-dir-status");
  state.dirNewRow = root.querySelector(".h3t-dir-newrow");
  state.dirNewName = root.querySelector(".h3t-dir-name");
  state.manager = root.querySelector(".h3t-manager");
  state.managerGrid = root.querySelector(".h3t-manager-grid");
  state.managerStatus = root.querySelector(".h3t-manager-status");
  state.managerNew = root.querySelector(".h3t-manager-new");
  state.managerSub = root.querySelector(".h3t-manager-sub");
  state.managerFileInput = root.querySelector(".h3t-manager-file");
  state.managerError = root.querySelector(".h3t-manager-error");
  state.managerErrorText = root.querySelector(".h3t-manager-error-text");
  state.newNameInput = root.querySelector(".h3t-manager-name");
  state.storeInput = root.querySelector(".h3t-manager-store-path");
  state.confirmTitle = state.confirmDialog?.querySelector(".h3t-confirm-title");
  state.confirmBody = state.confirmDialog?.querySelector(".h3t-confirm-body");
  state.editDialog = root.querySelector(".h3t-edit");
  state.editTitle = state.editDialog?.querySelector(".h3t-edit-title");
  state.editInput = state.editDialog?.querySelector(".h3t-edit-input");
  state.editStatus = state.editDialog?.querySelector(".h3t-edit-status");
  state.errorDialog = root.querySelector(".h3t-error");
  state.errorBrief = state.errorDialog?.querySelector(".h3t-error-brief");
  state.errorType = state.errorDialog?.querySelector(".h3t-error-type");
  state.errorClose = state.errorDialog?.querySelector('[data-act="error-close"]');
  state.transitionMenu = root.querySelector(".h3t-transition-menu");
  state.transitionTitle = state.transitionMenu?.querySelector('[data-role="transition-title"]');
  state.contextCut = null;
  state.transitionMenu?.addEventListener("pointerdown", (event) => event.stopPropagation());
  for (const button of state.transitionMenu?.querySelectorAll?.("[data-transition]") || []) {
    button.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      applyCutTransition(node, button.dataset.transition);
    });
  }
  state.transitionMenu?.querySelector('[data-act="transition-close"]')
    ?.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      closeTransitionMenu(node);
    });
  state.clipMenu = root.querySelector(".h3t-clip-menu");
  state.clipTitle = state.clipMenu?.querySelector('[data-role="clip-title"]');
  state.clipUnlink = state.clipMenu?.querySelector('[data-clip-action="unlink"]');
  state.clipLink = state.clipMenu?.querySelector('[data-clip-action="link"]');
  state.contextClip = null;
  state.clipMenu?.addEventListener("pointerdown", (event) => event.stopPropagation());
  for (const button of state.clipMenu?.querySelectorAll?.("[data-clip-action]") || []) {
    button.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      applyClipAction(node, button.dataset.clipAction);
    });
  }
  root.addEventListener("pointerdown", (event) => {
    if (!event.target?.closest?.(".h3t-transition-menu")) closeTransitionMenu(node);
    if (!event.target?.closest?.(".h3t-clip-menu")) closeClipMenu(node);
  });

  for (const tab of TABS) {
    const button = el("button", "h3t-tab", tab.label);
    button.dataset.tab = tab.id;
    const selectTab = () => {
      state.tab = tab.id;
      renderTabs(node);
      persistViewState(node);
    };
    state.tabBar.appendChild(pillWrap(node, button, "tab", selectTab));
    state.tabButtons.push(button);
  }

  const actionWidget = widget(node, "ui_action");
  if (actionWidget) {
    actionWidget.serializeValue = () => node._h3tQueuedAction || "inspect";
  }
  node._h3tQueuedAction = null;

  const domWidget = node.addDOMWidget(DOM_NAME, "film_auteur_studio", root, {
    hideOnZoom: false,
  });
  if (domWidget) domWidget.serialize = false;
  state.domWidget = domWidget;
  // The saved workflow stores the project folder, not the whole film inside it.
  const originalSerialize = node.onSerialize;
  node.onSerialize = function onSerialize(info) {
    const result = originalSerialize?.apply(this, arguments);
    stubWorkflowProjectValues(node, info);
    return result;
  };
  // Every declared setting is drawn in its tab; the native widget stays in the
  // node only as the serialized value behind the control.
  for (const widgetItem of node.widgets || []) {
    if (widgetItem === domWidget) continue;
    if (widgetItem.type === "converted-widget" && !HIDDEN_WIDGETS.has(widgetItem.name)) continue;
    hideNativeWidget(widgetItem);
  }

  for (const tab of [...VIEW_PANES.map((id) => ({ id })), ...TABS]) {
    const pane = buildPane(node, tab.id);
    state.paneHost.appendChild(pane);
    state.panes.push(pane);
    if (tab.id === "shots") state.paneShots = pane.querySelector('[data-role="shots"]');
    if (tab.id === "references") state.paneRefs = pane.querySelector('[data-role="refs"]');
    if (tab.id === "storyboards") state.paneStory = pane.querySelector('[data-role="refs"]');
  }

  // The view bar is built from VIEWS, so adding a view or changing its order is
  // one edit rather than one in the markup and one in the view state.
  const viewsHost = root.querySelector(".h3t-views");
  for (const view of VIEWS) {
    // Settings lives as a gear in the head actions, between Re-plan and the
    // expand button, instead of a labelled pill in the view bar.
    if (view.id === "settings") continue;
    const button = el("button", "h3t-view", view.label);
    button.type = "button";
    button.dataset.view = view.id;
    button.title = view.title;
    viewsHost.appendChild(button);
  }
  state.viewButtons = [...root.querySelectorAll("[data-view]")];
  for (const button of state.viewButtons) {
    // The gear has no instruction control and its click toggles back to the
    // view it was opened from, so it is wired separately below.
    if (button === state.settingsButton) continue;
    const selectView = () => {
      setView(node, button.dataset.view);
      persistViewState(node);
    };
    pillWrap(node, button, "view", selectView);
  }

  // The system monitors share the view bar's row and sit at its far right, so
  // CPU, the project drive, RAM and VRAM read under the head actions.
  state.monitorCpu = el("span", "h3t-monitor-item", "CPU —");
  state.monitorCpu.title = "CPU load across every core";
  state.monitorDisk = el("span", "h3t-monitor-item", "Disk —");
  state.monitorDisk.title = "Disk space used on the project drive";
  state.monitorRam = el("span", "h3t-monitor-item", "RAM —");
  state.monitorRam.title = "System memory in use";
  state.monitorVram = el("span", "h3t-monitor-item", "VRAM —");
  state.monitorVram.title = "GPU memory in use";
  const monitors = el("div", "h3t-monitors");
  monitors.setAttribute?.("role", "group");
  monitors.setAttribute?.("aria-label", "System monitors");
  for (const item of [
    state.monitorCpu, state.monitorDisk, state.monitorRam, state.monitorVram,
  ]) {
    monitors.appendChild(item);
  }
  viewsHost.appendChild(monitors);
  syncSystemMonitors(node);
  startSystemMonitors(node);
  state.visibilityHandler = () => {
    if (systemMonitorsVisible(node)) startSystemMonitors(node);
    else stopSystemMonitors(node);
  };
  document.addEventListener("visibilitychange", state.visibilityHandler);
  state.settingsButton?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    toggleSettingsView(node);
  });
  state.writePane = root.querySelector(".h3t-write-pane");
  // The folds, the view and its tab come back from the project before the pane
  // is built, so the first paint is already where the editor was left.
  restoreViewState(node, readProject(node));

  // Captured while the widgets still hold the values this node ships with: a
  // loaded workflow applies its own values later, in configure.
  state.defaultSettings = collectProjectSettings(node);
  void loadGlobalSettings(node);
  const saved = readProject(node);
  state.project = saved && Array.isArray(saved.shots)
    ? saved
    : mergeProject({}, planShots(node), Number(widget(node, "fps")?.value ?? 24) || 24);
  state.selected = state.project.selected || null;
  state.zoom = clamp(Number(state.project.zoom) || DEFAULT_ZOOM, MIN_ZOOM, MAX_ZOOM);
  state.loaded = Boolean(String(saved?.project_path || "").trim()) || projectHasWork(saved);
  resetHistory(node);

  const managerButton = root.querySelector('[data-act="open-manager"]');
  managerButton.addEventListener("pointerdown", (event) => event.stopPropagation());
  managerButton.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    setManagerOpen(node, true);
  });
  bindProjectFileStateEvents(node);
  state.managerError?.addEventListener("pointerdown", (event) => event.stopPropagation());
  root.querySelector('[data-act="dismiss-manager-error"]').addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    setManagerError(node, "");
  });
  state.manager?.addEventListener("pointerdown", (event) => event.stopPropagation());
  state.manager?.addEventListener("click", (event) => {
    if (event.target === state.manager && state.loaded) setManagerOpen(node, false);
  });
  state.manager?.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && state.loaded && state.confirmDialog?.dataset.open !== "1") {
      event.preventDefault();
      setManagerOpen(node, false);
    }
  });
  for (const input of [state.managerFileInput, state.newNameInput, state.storeInput]) {
    input?.addEventListener("pointerdown", (event) => event.stopPropagation());
  }
  root.querySelector('[data-act="manager-close"]').addEventListener("click", () => setManagerOpen(node, false));
  root.querySelector('[data-act="manager-new"]').addEventListener("click", () => openNewProjectForm(node));
  root.querySelector('[data-act="manager-new-cancel"]').addEventListener("click", () => closeNewProjectForm(node));
  root.querySelector('[data-act="manager-create"]').addEventListener("click", () => void createProjectFromForm(node));
  root.querySelector('[data-act="manager-store-change"]').addEventListener("click", () => openDirectoryPicker(node, "store"));
  root.querySelector('[data-act="manager-load-browse"]').addEventListener("click", () => openDirectoryPicker(node, "load-project"));
  root.querySelector('[data-act="manager-load-path"]').addEventListener("click", () => void loadProject(node, state.managerFileInput?.value || ""));
  state.managerFileInput?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      void loadProject(node, state.managerFileInput.value);
    }
  });
  for (const input of [state.newNameInput]) {
    input?.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      void createProjectFromForm(node);
    });
  }
  root.querySelector('[data-act="confirm-cancel"]').addEventListener("click", () => closeConfirm(node));
  state.confirmGoButton?.addEventListener("click", () => {
    const action = state.confirmAction;
    if (typeof action === "function") void action();
  });
  state.confirmDialog?.addEventListener("pointerdown", (event) => event.stopPropagation());
  state.confirmDialog?.addEventListener("click", (event) => {
    if (event.target === state.confirmDialog) closeConfirm(node);
  });
  state.confirmDialog?.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeConfirm(node);
    }
  });
  root.querySelector('[data-act="edit-cancel"]')?.addEventListener("click", () => closeAssetEdit(node));
  root.querySelector('[data-act="edit-apply"]')?.addEventListener("click", () => void applyAssetEdit(node));
  state.editDialog?.addEventListener("pointerdown", (event) => event.stopPropagation());
  state.editDialog?.addEventListener("click", (event) => {
    if (event.target === state.editDialog) closeAssetEdit(node);
  });
  state.editDialog?.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeAssetEdit(node);
    }
  });
  state.editInput?.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || !(event.ctrlKey || event.metaKey)) return;
    event.preventDefault();
    void applyAssetEdit(node);
  });
  state.errorClose?.addEventListener("click", () => closeStudioError(node));
  state.errorDialog?.addEventListener("pointerdown", (event) => event.stopPropagation());
  state.errorDialog?.addEventListener("click", (event) => {
    if (event.target === state.errorDialog) closeStudioError(node);
  });
  state.errorDialog?.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeStudioError(node);
    }
  });

  root.querySelector('[data-act="dir-close"]').addEventListener("click", () => closeDirectoryPicker(node));
  root.querySelector('[data-act="dir-up"]').addEventListener("click", () => {
    if (state.dirParent) void loadDirectory(node, state.dirParent);
  });
  root.querySelector('[data-act="dir-go"]').addEventListener("click", () => {
    const target = state.dirPath?.value || "";
    if (state.dirPurpose === "load-project" && /\.json$/i.test(target.trim())) {
      closeDirectoryPicker(node);
      void loadProject(node, target);
      return;
    }
    void loadDirectory(node, target);
  });
  root.querySelector('[data-act="dir-new-toggle"]').addEventListener("click", () => openNewFolder(node));
  root.querySelector('[data-act="dir-create"]').addEventListener("click", () => void createProjectFolder(node));
  root.querySelector('[data-act="dir-new-cancel"]').addEventListener("click", () => closeNewFolder(node));
  state.dirNewName?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      void createProjectFolder(node);
    } else if (event.key === "Escape") {
      event.preventDefault();
      closeNewFolder(node);
    }
  });
  root.querySelector('[data-act="dir-use"]').addEventListener("click", () => useDirectory(node));
  state.dirPath?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      void loadDirectory(node, state.dirPath.value);
    }
  });
  state.dirDialog?.addEventListener("pointerdown", (event) => event.stopPropagation());
  state.dirDialog?.addEventListener("click", (event) => {
    if (event.target === state.dirDialog) closeDirectoryPicker(node);
  });

  root.querySelector('[data-act="replan"]').addEventListener("click", () => {
    // The one path that applies the newly planned lengths, so it asks first.
    requestReplan(node);
  });
  state.expandButton?.addEventListener("click", () => toggleStudioExpanded(node));
  state.launchButton?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    toggleStudioExpanded(node);
  });
  bindStudioProgress(node);
  state.queueAllButton?.addEventListener("click", () => void queueNodeAction(node, "render"));
  state.cancelButton?.addEventListener("click", () => void cancelQueue(node));
  state.exportButton?.addEventListener("click", () => void queueNodeAction(node, "export"));
  state.undoButton?.addEventListener("click", (event) => { event.preventDefault(); event.stopPropagation(); undoTimeline(node); });
  state.redoButton?.addEventListener("click", (event) => { event.preventDefault(); event.stopPropagation(); redoTimeline(node); });
  for (const [action, kind, delta] of [
    ["track-video-add", "video", 1], ["track-video-remove", "video", -1],
    ["track-audio-add", "audio", 1], ["track-audio-remove", "audio", -1],
  ]) {
    root.querySelector(`[data-act="${action}"]`)?.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      changeTrackCount(node, kind, delta);
    });
  }
  root.querySelector('[data-act="adjustment-add"]')?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    addAdjustmentLayer(node);
  });
  root.querySelector('[data-act="adjustment-remove"]')?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    removeAdjustmentLayer(node);
  });
  root.querySelector('[data-act="fit"]').addEventListener("click", () => fitZoom(node));
  root.querySelector('[data-act="zoom-in"]').addEventListener("click", () => zoomBy(node, 1.25));
  root.querySelector('[data-act="zoom-out"]').addEventListener("click", () => zoomBy(node, 0.8));
  root.querySelector('[data-act="start"]').addEventListener("click", () => {
    stopPlayback(node, false);
    setPlayhead(node, 0, true);
  });
  root.querySelector('[data-act="end"]').addEventListener("click", () => {
    stopPlayback(node, false);
    setPlayhead(node, state.project.duration || 0, true);
  });
  root.querySelector('[data-act="prev"]').addEventListener("click", () => stepFrames(node, -1));
  root.querySelector('[data-act="next"]').addEventListener("click", () => stepFrames(node, 1));
  state.playButton.addEventListener("click", () => togglePlayback(node));
  root.querySelector('[data-act="fullscreen"]').addEventListener("click", () => toggleMonitorFullscreen(node));
  state.cutButton?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    splitShotAtPlayhead(node);
  });
  state.findCutsButton?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    findTimelineCuts(node);
  });
  root.querySelector('[data-act="lightbox-close"]').addEventListener("click", () => closeLightbox(node));
  state.lightbox?.addEventListener("click", (event) => {
    if (event.target === state.lightbox) closeLightbox(node);
  });
  root.querySelector('[data-act="help-close"]').addEventListener("click", () => closeTabHelp(node));
  root.querySelector('[data-act="help-done"]').addEventListener("click", () => closeTabHelp(node));
  state.help.addEventListener("pointerdown", (event) => {
    if (event.target === state.help) closeTabHelp(node);
  });
  state.help?.addEventListener("pointerdown", (event) => event.stopPropagation());
  state.help?.addEventListener("click", (event) => {
    if (event.target === state.help) closeTabHelp(node);
  });
  state.screen?.addEventListener("dblclick", () => toggleMonitorFullscreen(node));

  bindCanvasPointerEvents(node);

  if (typeof ResizeObserver !== "undefined") {
    state.observer = new ResizeObserver(() => scheduleDraw(node));
    state.observer.observe(root);
  }

  const originalConfigure = node.onConfigure;
  node.onConfigure = function onConfigure(info) {
    const result = originalConfigure?.apply(this, arguments);
    // Restore the old Audio Drive boolean into the dropdown once, before the
    // first paint, so an old workflow does not show Off while driving.
    const legacyDrive = widget(node, "audio_drive");
    const driveMode = widget(node, "audio_drive_mode");
    if (legacyDrive && driveMode && Boolean(legacyDrive.value)
        && audioDriveMode(driveMode.value) === "Off") {
      driveMode.value = "Same as script";
    }
    const loaded = readProject(node);
    const stub = isWorkflowProjectStub(loaded) ? loaded : null;
    let hydrateProject = "";
    if (stub) {
      // A graph snapshot (undo, or a tab restored in this page) can name the
      // film that is already open here. Keep its newer edits instead of
      // replacing them with an older project file.
      const livePath = String(state.project?.project_path || "").trim();
      if (state.loaded && livePath && sameProjectPath(livePath, stub.project_path)) {
        state.fileError = "";
        writeProject(node);
      } else {
        // The workflow names the project folder; its film is in the file there.
        // Keep the pointer until the file arrives, and never write an empty
        // plan over it: a failed load leaves the manager open with its error.
        state.saveToken += 1;
        state.loaded = false;
        state.project = mergeProject(
          { name: stub.name || "", project_path: stub.project_path },
          [],
          Number(widget(node, "fps")?.value ?? 24) || 24,
        );
        state.selected = null;
        state.zoom = state.project.zoom;
        hydrateProject = stub.project_path;
      }
    } else if (loaded && Array.isArray(loaded.shots)) {
      state.project = loaded;
      // A workflow's project is loaded after its widgets, so the tab's mode is
      // known here: reconcile a pre-collapse scene project before the first
      // paint, exactly as opening its folder does.
      const reconciled = collapseLoadedScenePlan(loaded, node);
      state.project = reconciled;
      state.selected = reconciled.selected || null;
      state.zoom = clamp(Number(reconciled.zoom) || DEFAULT_ZOOM, MIN_ZOOM, MAX_ZOOM);
      state.loaded = Boolean(String(reconciled.project_path || "").trim()) || projectHasWork(reconciled);
      // The view, its tab and the card folds come back with the project.
      restoreViewState(node, reconciled);
      resetHistory(node);
      // A cut queued for the previous project cannot undo anything here.
      state.pendingSplitUndo = null;
    } else {
      state.loaded = false;
      // Drop any write still in flight for the project this node had before.
      state.saveToken += 1;
      rebuildProject(node, false);
      writeProject(node);
    }
    state.fileError = "";
    // Global settings win over values stored in an old workflow, whether the
    // file arrived before or after the workflow's widgets were restored.
    if (state.globalSettings) applyGlobalSettings(node, state.globalSettings);
    syncControls(node);
    // A workflow saved before the Project Manager still gets its project file.
    if (state.loaded) scheduleProjectFileSave(node);
    else setProjectFileState(node, "idle");
    state.assetNamesMigrated = false;
    void registerProjectPath(node);
    setTimeout(() => void migrateLoadedAssetNames(node), 0);
    renderAll(node);
    setManagerOpen(node, !state.loaded);
    if (hydrateProject) {
      // Opening a workflow that names a project folder loads that film back.
      void loadProject(node, hydrateProject);
    } else {
      // A workflow copy can open without the project's locked write record; the
      // project file in its folder still holds the screenplay and its lists.
      void recoverLockedWrite(node);
    }
    // A saved workflow opens as the launch card, never as the old editor body.
    setStudioCollapsed(node, true);
    return result;
  };

  const originalRemoved = node.onRemoved;
  node.onRemoved = function onRemoved() {
    collapseStudioExpanded(node);
    unbindStudioProgress(node);
    stopPlayback(node, false);
    clearTimeout(state.planTimer);
    clearTimeout(state.writeTimer);
    clearTimeout(state.saveFileTimer);
    state.monitorStopped = true;
    stopSystemMonitors(node);
    if (state.visibilityHandler) {
      document.removeEventListener("visibilitychange", state.visibilityHandler);
      state.visibilityHandler = null;
    }
    state.observer?.disconnect?.();
    if (state.keyHandler) window.removeEventListener("keydown", state.keyHandler);
    if (state.lightboxKey) document.removeEventListener("keydown", state.lightboxKey, true);
    if (state.helpKey) document.removeEventListener("keydown", state.helpKey, true);
    const result = originalRemoved?.apply(this, arguments);
    return result;
  };

  state.keyHandler = (event) => {
    const selectedNodes = app.canvas?.selected_nodes || {};
    const selected = Object.values(selectedNodes).includes(node) || app.canvas?.current_node === node;
    if (!selected || event.altKey) return;
    if (!timelineShortcutsAllowed(node, event)) return;
    const target = event.target;
    if (target?.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target?.tagName)) return;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
      event.preventDefault();
      if (event.shiftKey) redoTimeline(node);
      else undoTimeline(node);
      return;
    }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "y") {
      event.preventDefault();
      redoTimeline(node);
      return;
    }
    if (event.ctrlKey || event.metaKey) return;
    if (event.code === "Space") {
      event.preventDefault();
      togglePlayback(node);
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      stepFrames(node, -1);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      stepFrames(node, 1);
    } else if (event.key.toLowerCase() === "s") {
      event.preventDefault();
      splitShotAtPlayhead(node);
    }
  };
  window.addEventListener("keydown", state.keyHandler);

  // A saved project wins; otherwise this is a fresh node with a one-shot plan.
  // Nothing is written to project_json yet: on workflow load nodeCreated can run
  // before widget values are restored, and writing here would clobber the save.
  // onConfigure adopts the loaded project, or persists the fresh plan.
  void registerProjectPath(node);
  setTimeout(() => void migrateLoadedAssetNames(node), 0);
  renderAll(node);
  // A project must be created or opened before the rest of the node is usable.
  if (!state.loaded) setManagerOpen(node, true);
  // The canvas node is a launch card; the studio opens in the overlay.
  setStudioCollapsed(node, true);
  if (typeof requestAnimationFrame === "function") {
    requestAnimationFrame(() => setStudioCollapsed(node, true));
  }
}

// ---------------------------------------------------------------------------
// Hook up.

function hookPlanning(node) {
  for (const name of ["prompt_text", "story_beats_text", "shot_lengths", "length_seconds", "fps", "shot_scope"]) {
    const item = widget(node, name);
    if (!item || item._h3tHooked) continue;
    const original = item.callback;
    item.callback = function onPlanInput() {
      const result = original?.apply(this, arguments);
      // Shot or scene is the unit one timeline row describes. Changing it
      // changes the plan's shape, so the rows are rebuilt from the prompt
      // instead of keeping the old unit's lengths.
      schedulePlan(node, name === "shot_scope");
      return result;
    };
    item._h3tHooked = true;
  }
}

// A settings change belongs to the global record for the settings tabs, and to
// the project for its own panes (Write and References).
function hookSettingWrites(node) {
  for (const item of node.widgets || []) {
    if (!item || !item.name || item._h3tSettingHooked) continue;
    if (HIDDEN_WIDGETS.has(item.name) || item.serialize === false || item.type === "button") continue;
    const original = item.callback;
    item.callback = function onSettingChanged() {
      const result = original?.apply(this, arguments);
      if (isGlobalSetting(item.name)) scheduleGlobalSettingsSave(node);
      else scheduleProjectFileSave(node);
      return result;
    };
    item._h3tSettingHooked = true;
  }
}

// Connection sockets: right-click → Collapse/Expand Connections. Hiding the
// extra plugs is separate from node sizing: this only hides socket rows (widget
// rows stay) and routes their wires to the first visible socket.
function socketInputs(node) {
  return (node.inputs || []).filter((slot) => !slot.widget);
}

function applyCollapseState(node) {
  const collapsed = !!(node.properties && node.properties.collapse_connections);
  const sockets = socketInputs(node);
  const keepVisible = collapsed ? sockets[0] : null;
  (node.inputs || []).forEach((slot) => {
    // Widget inputs keep their rows: only real sockets collapse.
    if (slot.widget) {
      slot.hidden = false;
      return;
    }
    slot.hidden = Boolean(collapsed && slot !== keepVisible);
  });
  (node.outputs || []).forEach((slot, index) => {
    slot.hidden = Boolean(collapsed && index > 0);
  });
}

function toggleConnections(node) {
  node.properties = node.properties || {};
  node.properties.collapse_connections = !node.properties.collapse_connections;
  applyCollapseState(node);
  app.graph?.setDirtyCanvas?.(true, true);
}

function installCollapse(node) {
  if (!node || node.__h3tCollapseInstalled) return;
  node.__h3tCollapseInstalled = true;
  node.properties = node.properties || {};

  const originalMenu = node.getExtraMenuOptions;
  node.getExtraMenuOptions = function (canvas, options) {
    const extra = originalMenu?.apply(this, arguments);
    if (!options) return extra;
    const owner = this && this.properties ? this : node;
    const existing = options.find(
      (option) => option && typeof option.content === "string" && /connections/i.test(option.content)
    );
    if (existing) {
      if (!existing.__h3tCollapseWrapped && typeof existing.callback === "function") {
        const originalCallback = existing.callback;
        existing.callback = function (...args) {
          const target = this && this.properties ? this : owner;
          const before = Boolean(target.properties?.collapse_connections);
          const result = originalCallback.apply(target, args);
          if (Boolean(target.properties?.collapse_connections) !== before) {
            applyCollapseState(target);
            app.graph?.setDirtyCanvas?.(true, true);
          }
          return result;
        };
        existing.__h3tCollapseWrapped = true;
      }
      return extra;
    }
    options.push(null);
    options.push({
      content: owner.properties?.collapse_connections ? "🟢 Expand Connections" : "▶ Collapse Connections",
      callback: () => toggleConnections(owner),
    });
    return extra;
  };

  for (const method of ["getInputPos", "getOutputPos"]) {
    const original = node[method];
    node[method] = function (slotNumber) {
      const fn = original || this.constructor?.prototype?.[method];
      if (typeof fn !== "function") return [this.pos?.[0] || 0, this.pos?.[1] || 0];
      return fn.call(this, this.properties?.collapse_connections ? 0 : slotNumber);
    };
  }

  const originalConnectionPos = node.getConnectionPos;
  node.getConnectionPos = function (isInput, slotNumber, out) {
    const fn = originalConnectionPos || this.constructor?.prototype?.getConnectionPos;
    if (typeof fn !== "function") return [this.pos?.[0] || 0, this.pos?.[1] || 0];
    return fn.call(this, isInput, this.properties?.collapse_connections ? 0 : slotNumber, out);
  };

  const originalConfigure = node.onConfigure;
  node.onConfigure = function (...args) {
    const result = originalConfigure?.apply(this, args);
    applyCollapseState(this);
    return result;
  };

  const originalAdded = node.onAdded;
  node.onAdded = function (...args) {
    const result = originalAdded?.apply(this, args);
    applyCollapseState(this);
    return result;
  };

  applyCollapseState(node);
}

app.registerExtension({
  name: "Comfy.FilmAuteurStudio",
  nodeCreated(node) {
    if (!isTimelineNode(node)) return;
    buildUI(node);
    hookPlanning(node);
    hookSettingWrites(node);
    installCollapse(node);
  },
});

api.addEventListener("film_auteur_studio.project", (event) => {
  const payload = event.detail || {};
  const node = nodeById(payload.node_id);
  if (!isTimelineNode(node)) return;
  const state = node._h3t;
  const project = payload.project;
  if (!state || !project || !Array.isArray(project.shots)) return;
  applyPublishedProjectState(node, project);
  writeProject(node);
  syncControls(node);
  renderAll(node);
});

// Cancelling stops a run between two publishes, so the project the editor holds
// can still say "rendering" for the shot that was interrupted. The server's own
// cancel publish goes with the interrupted prompt, so this event is what turns
// every shot still marked as rendering back into its placeholder.
api.addEventListener("execution_interrupted", () => {
  for (const node of app.graph?._nodes || []) {
    if (!isTimelineNode(node) || !node._h3t?.project) continue;
    let touched = false;
    for (const shot of node._h3t.project.shots || []) {
      if (shot && shot.status === "rendering") {
        shot.status = "placeholder";
        shot.error = null;
        touched = true;
      }
    }
    if (!touched) continue;
    writeProject(node);
    // The editor can be torn down while a cancel arrives.
    try {
      renderAll(node);
    } catch (error) {
      console.warn("[FilmAuteurStudio] could not redraw after the cancel:", error);
    }
  }
});

api.addEventListener("film_auteur_studio.references", (event) => {
  const payload = event.detail || {};
  const node = nodeById(payload.node_id);
  if (!isTimelineNode(node) || !node._h3t) return;
  node._h3t.references = Array.isArray(payload.items) ? payload.items : [];
  node._h3t.audioOptions = Array.isArray(payload.audio_options) ? payload.audio_options : [];
  // The server sends a notice only when the last Generate run had nothing to
  // build, so any other publish clears the one on screen.
  node._h3t.referenceNotice = payload.notice && typeof payload.notice === "object"
    ? payload.notice
    : null;
  renderReferences(node);
});

api.addEventListener("film_auteur_studio.blocking_job", (event) => {
  const payload = event.detail || {};
  const node = nodeById(payload.node_id);
  if (!isTimelineNode(node) || !node._h3t) return;
  node._h3t.blockingJob = String(payload.state || "idle");
  scheduleQueueNext(node);
});

api.addEventListener("film_auteur_studio.blocking_shot", (event) => {
  const payload = event.detail || {};
  const node = nodeById(payload.node_id);
  if (!isTimelineNode(node) || !node._h3t) return;
  applyBlockingShotProgress(node, payload);
});

api.addEventListener("film_auteur_studio.asset_progress", (event) => {
  const payload = event.detail || {};
  const node = nodeById(payload.node_id);
  if (!isTimelineNode(node) || !node._h3t) return;
  setAssetProgress(
    node,
    payload.asset && typeof payload.asset === "object" ? payload.asset : null,
  );
});

api.addEventListener("film_auteur_studio.export_progress", (event) => {
  const payload = event.detail || {};
  const node = nodeById(payload.node_id);
  if (!isTimelineNode(node) || !node._h3t) return;
  setExportProgress(node, payload);
});

api.addEventListener("film_auteur_studio.export", (event) => {
  const payload = event.detail || {};
  const node = nodeById(payload.node_id);
  if (!isTimelineNode(node) || !node._h3t) return;
  const state = node._h3t;
  const asset = payload.asset;
  if (!asset) return;
  clearExportProgress(node);
  if (state.exportLink) {
    state.exportLink.href = asset.video_url || asset.url || "";
    state.exportLink.title = asset.file || "Download the exported MP4";
    state.exportLink.hidden = false;
  }
  if (state.renderStatus) {
    state.renderStatus.textContent = asset.warning
      ? `Export ready — ${asset.warning}`
      : "Export ready.";
  }
});

// Old names kept as aliases for callers that still use the Models-only names.
const applyModelSettings = applyGlobalSettings;
const collectModelSettings = collectGlobalSettings;
const loadModelSettings = loadGlobalSettings;
const saveModelSettings = saveGlobalSettings;
const scheduleModelSettingsSave = scheduleGlobalSettingsSave;

// Exported for tests/test_film_auteur_studio_save_state.mjs. ComfyUI loads this module
// for its side effects and ignores the exports.
export {
  adjustShotEdge,
  buildGenerateBar,
  buildPane,
  TAB_HELP,
  blockingShotPrompt,
  blockingBinSummary,
  buildBlockingGrid,
  buildShotPromptsButton,
  CONTROL_LABELS,
  adoptProject,
  applyCollapseState,
  applyGlobalSettings,
  applyModelSettings,
  applyProjectSettings,
  applyPublishedProjectState,
  AUDIO_LANE_TOP,
  audioLaneTop,
  audioTrackCount,
  castCueText,
  emptyCastEntry,
  changeTrackCount,
  cancelQueue,
  queueNodeAction,
  migrateLoadedAssetNames,
  requestPlannedPrompts,
  renderBlockingDetail,
  requestReplan,
  systemMonitorText,
  systemMonitorLevels,
  monitorLevel,
  requestResetGenerated,
  regenerateBlocking,
  upgradeBlockingScenes,
  queuedPromptIdsForNode,
  historySignature,
  audioLane,
  audioClipAt,
  audioShotAtTime,
  audioEdgeAt,
  clipAtPoint,
  clipSelected,
  confirmDeleteClipSide,
  deleteSelectedClip,
  finishMarquee,
  linkSelectedShotPairs,
  linkShotAudio,
  marqueeSelection,
  finishPassTargets,
  openClipMenu,
  applyClipAction,
  closeClipMenu,
  removeClipSide,
  selectAdjustment,
  selectShot,
  selectionEntries,
  setTimelineSelection,
  clearTimelineSelection,
  toggleClipSelection,
  toggleTrackFlag,
  trackControlAt,
  unlinkShotAudio,
  videoTrackHidden,
  audioTrackMuted,
  adjustmentLayerHidden,
  ADJUST_LANE_TOP,
  ADJUST_LANE_H,
  shotAudioLinked,
  shotAudioSpan,
  shotAudioDeleted,
  shotVideoDeleted,
  timelineShotsDuration,
  canvasPointerDown,
  canvasPointerMove,
  applyEdgeDrag,
  beginEdgeDrag,
  bindCanvasPointerEvents,
  bindProjectFileStateEvents,
  CSS,
  aspectMegapixelSize,
  scaleToMegapixelTarget,
  controlLabelText,
  timelineShortcutsAllowed,
  createProjectFromForm,
  closeGapInShots,
  deleteShot,
  laneGapClick,
  buildControl,
  buildAudioDriveInline,
  buildScriptSourceControl,
  buildWritePane,
  audioDriveMode,
  buildReferenceNotice,
  buildReferenceGroup,
  shotListHeading,
  soleScreenplayHeading,
  normalizeViewState,
  normalizeSettingsReturn,
  settingsReturnView,
  toggleSettingsView,
  locationAssetLabel,
  locationIntExtMap,
  pillWrap,
  tabInfoButton,
  assetEditAction,
  assetEditTarget,
  assetRevertAction,
  assetRevertMessage,
  assetRevertTarget,
  buildPropStandIn,
  closeLightbox,
  collectGlobalSettings,
  collectModelSettings,
  collectProjectSettings,
  collectWorkingSettings,
  touchingCuts,
  timelineCutAt,
  projectTransitions,
  transitionForCut,
  applyMonitorTransition,
  applyMonitorFx,
  scratchLanes,
  monitorEffectAt,
  monitorMorphFrameIndex,
  monitorMorphHandles,
  monitorTransitionHeadSeconds,
  monitorTransitionWindow,
  exportTimelineShots,
  timelineLayout,
  shortenedTimelineShots,
  exportTimelineDuration,
  exportTimelineCutTime,
  tintWash,
  fxFilter,
  leaveColorPreview,
  leaveColorMatrix,
  monitorMorphKey,
  monitorMorphNotice,
  monitorMorphPayload,
  normalizeTransitionMode,
  needsTransitionWarning,
  openTransitionMenu,
  applyCutTransition,
  transitionsAfterCut,
  closeTransitionMenu,
  deleteProject,
  drawAudioLane,
  drawTimeline,
  fitZoom,
  gapsForShots,
  hookSettingWrites,
  installCollapse,
  isGlobalSetting,
  isModelSetting,
  LANE_TOP,
  layOutTracks,
  MAX_TRACKS,
  splitShotAtPlayhead,
  shotAtPlayhead,
  findTimelineCuts,
  findSelectedShotCuts,
  PAD,
  planShots,
  PROP_STAND_IN_CHOICES,
  PROP_STAND_IN_SHAPES,
  projectBlockingAssets,
  propStandInFor,
  propStandInKey,
  setPropStandIn,
  collapseScenePlan,
  mergeScenePrompt,
  planSceneGroups,
  plannedPromptSignature,
  RULER_H,
  shotsNeedPlannedPrompts,
  layOutShots,
  loadGlobalSettings,
  loadModelSettings,
  loadProject,
  locationSettingChoices,
  collapseLoadedScenePlan,
  mergeProject,
  mergePublishedAssets,
  pruneShotLatents,
  moveShotTo,
  redoTimeline,
  resetHistory,
  shotAudioTrack,
  shotAudioPeaks,
  shotDescriptionBody,
  shotFullDescription,
  shotBeatsText,
  shotOwnText,
  storyBeatBlocks,
  withShotBeats,
  shotSetupAndDescription,
  shotTypeDescription,
  shotSourceTime,
  monitorSourceTime,
  updateMonitor,
  splitShotCamera,
  workflowProjectStub,
  isWorkflowProjectStub,
  stubWorkflowProjectValues,
  varyShotCameras,
  CAMERA_ANGLE_TABLE,
  shotVideoTrack,
  shotsOnVideoTrack,
  timelineCanvasHeight,
  toggleConnections,
  toggleStudioExpanded,
  setStudioCollapsed,
  studioLaunchSize,
  STUDIO_LAUNCH_SIZE,
  setAssetProgress,
  setExportProgress,
  clearExportProgress,
  setStudioProgress,
  queueActionLabel,
  nextQueueLabel,
  markQueuedRunRunning,
  queueBlockingRegenerate,
  queueModelIsLtx,
  queueAllStages,
  queueAllStagesForProject,
  cancelQueuedTask,
  actionQueueEntries,
  actionQueueLabels,
  bindStudioProgress,
  unbindStudioProgress,
  undoTimeline,
  videoLaneAtY,
  videoLaneTop,
  videoTrackCount,
  openLightbox,
  referenceUploadButton,
  referenceUploadTarget,
  uploadReferenceImage,
  uploadSourceFile,
  uploadVoiceReference,
  VOICE_BROWSE,
  VIEWS,
  reorderShots,
  hasWrittenRecord,
  projectReferenceItems,
  recoverLockedWrite,
  referenceEmptyText,
  referenceItemsForTab,
  referenceNames,
  renderReferenceTab,
  refreshProjects,
  registerProjectPath,
  retryProjectFileSave,
  saveGlobalSettings,
  saveModelSettings,
  saveProjectFile,
  scheduleGlobalSettingsSave,
  scheduleModelSettingsSave,
  scheduleProjectFileSave,
  setManagerError,
  closeStudioError,
  showStudioError,
  studioErrorBrief,
  setPlayhead,
  SCREENPLAY_SETTINGS,
  SAMPLING_IMAGE_SETTINGS,
  screenplaySettingsCard,
  setProjectFileState,
  shotAtTime,
  shotEdgeNote,
  shotColorFx,
  shotEffects,
  hasShotEffects,
  shotFinishPassState,
  renderInspector,
  shotOpacity,
  shotVolume,
  projectAdjustments,
  adjustmentAt,
  editableAdjustment,
  normalizeAdjustment,
  updateHeader,
  widgetTab,
  workflowId,
  writePreviewHtml,
  writePreviewScript,
  previewKeepsFormatting,
  writeProject,
  xForTime,
  monitorPreviewHeight,
  syncMonitorPreviewHeight,
};
