// Blocking tab: one shot's 3D previz scene, edited in the studio.
//
// The scene is the same JSON `nodes_previz.py` renders for the ControlNet
// depth pass and the storyboard's blocking reference, so this editor only ever
// touches positions, rotations, scales and keyframes. A shot's duration is its
// own: the tab never changes it. Times here are normalised 0..1 over that shot.
//
// Three.js r168 ships with the pack in js/vendor, so the viewport needs no
// network: a browser that cannot start WebGL gets a plain notice instead of a
// blank stage.

let THREE_CACHE = null;
let THREE_ERROR = "";

async function loadThree() {
  if (THREE_CACHE) return THREE_CACHE;
  if (THREE_ERROR) throw new Error(THREE_ERROR);
  try {
    THREE_CACHE = await import("./vendor/three.module.js");
    return THREE_CACHE;
  } catch (error) {
    THREE_ERROR = "The Blocking viewport could not load the three.js bundled with this pack; "
      + "check that js/vendor/three.module.js was installed.";
    throw new Error(THREE_ERROR);
  }
}

const KIND_CHOICES = [
  "character", "quadruped", "box", "cylinder", "tree", "dodeca", "cone", "mesh",
];
// The same high limit as MAX_SCENE_OBJECTS in nodes_previz.py. A large place
// set fits well inside it; the editor and the depth render stop at the same
// number, so what you edit and what renders agree.
export const MAX_BLOCKING_OBJECTS = 128;
const KIND_DEFAULT_SCALE = {
  character: [0.65, 1.75, 0.45],
  quadruped: [0.55, 0.85, 1.25],
  box: [1, 1, 1],
  cylinder: [0.45, 3.4, 0.45],
  tree: [1.6, 3.6, 1.6],
  dodeca: [1.2, 0.9, 1.2],
  cone: [0.8, 0.4, 1],
  // A hero mesh is fitted into this box and then scaled to its real size.
  mesh: [1.5, 1.5, 1.5],
};
const DEFAULT_COLORS = {
  character: "#38bdf8", quadruped: "#f59e0b", box: "#f4a261",
  cylinder: "#fde047", tree: "#22c55e", dodeca: "#94a3b8", cone: "#f8fafc",
  mesh: "#94a3b8",
};
// The room every interior shot stands in: the same shell nodes_previz.py
// draws for the depth pass, read from env.room when the shot's place picked
// one. A room is environment, never an object, so it cannot fill the object
// limit and cannot be picked. The front and the roof stay open, because the
// lens looks in through the front and an overhead angle looks in from above.
export const DEFAULT_ROOM = {
  width: 16, back: -6.5, front: 9, height: 3.4,
  doorWidth: 1.1, doorHeight: 2.1, doorOffset: 1.9,
  color: "#38424f",
};
const ROOM_LIMITS = {
  width: [2, 40], back: [-30, -1], front: [1, 40], height: [2, 12],
};
// A 360 capture is one still picture on a sphere, so it can stand behind a
// shot only while the lens stands still: the first camera key is the centre
// and every other key may travel this far and turn this much from it. The
// depth pass uses the same two numbers (BACKDROP_MAX_TRAVEL_M and
// BACKDROP_MAX_TURN_DEG in nodes_previz.py), so the tab and the frame agree.
export const BACKDROP_MAX_TRAVEL = 0.5;
export const BACKDROP_MAX_TURN_DEG = 5;
const MIN_KEY_GAP = 0.02;
// A key's pose switches the stand-in's silhouette. The Python builder writes
// the same names on its path keys, so the editor and the depth pass agree.
const POSE_CHOICES = [
  "stand", "idle", "sit", "kneel", "crouch", "lie", "jump", "climb", "dance",
  "run", "walk",
];
const poseName = (value) => {
  const text = String(value || "").trim().toLowerCase();
  return POSE_CHOICES.includes(text) ? text : "";
};

const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const round3 = (value) => Math.round(clamp(Number(value) || 0, -999, 999) * 1000) / 1000;
const vec3 = (value, fallback) => (Array.isArray(value) && value.length >= 3
  ? [0, 1, 2].map((index) => round3(value[index]))
  : [...fallback]);
const hex = (value, fallback) => (/^#[0-9a-fA-F]{6}$/.test(String(value || "")) ? String(value) : fallback);

export function defaultBlockingScene() {
  return {
    env: { interior: false, skyColor: "#161b26", groundColor: "#1f2937", keyLightColor: "#ffffff" },
    // Even the generation-failure fallback stages no actor: the shot's own
    // text is the only source of cast, and the editor can open an empty set.
    objects: [],
    keyframes: [
      { time: 0, pos: [0, 1.6, 5.5], yaw: 0, pitch: -0.12, fov: 45 },
      { time: 1, pos: [0, 1.6, 4.2], yaw: 0, pitch: -0.12, fov: 45 },
    ],
  };
}

export function normalizeBlockingScene(scene) {
  const source = scene && typeof scene === "object" ? scene : {};
  const envIn = source.env && typeof source.env === "object" ? source.env : {};
  // A place's whole set reaches the editor up to one high limit shared with
  // the renderer, so a busy room keeps its pieces and both sides agree.
  const objects = (Array.isArray(source.objects) ? source.objects : [])
    .filter((item) => item && typeof item === "object")
    .map((item, index) => {
      const kind = KIND_CHOICES.includes(item.kind) ? item.kind : "box";
      const scale = vec3(item.scale, KIND_DEFAULT_SCALE[kind]);
      const entry = {
        name: String(item.name || `Object_${index + 1}`).slice(0, 40),
        kind,
        pos: vec3(item.pos, [0, 0, 0]),
        yaw: round3(item.yaw || 0),
        pitch: round3(clamp(Number(item.pitch) || 0, -1.45, 1.45)),
        scale: scale.map((axis) => round3(clamp(axis, 0.15, 12))),
        color: hex(item.color, DEFAULT_COLORS[kind]),
      };
      // What the object is (Vehicle, Table, Cup) drives its detailed mesh. A
      // scene saved before labels kept one is upgraded from its generated
      // name ("Vehicle_2" -> "Vehicle").
      const label = String(item.label || "").trim().slice(0, 40);
      if (label) entry.label = label;
      // A hand-made hero prop, by the path of its .glb file. Only a "mesh"
      // object reads it; a file that cannot be read draws the plain box, so
      // the tab and the depth pass never disagree on a silhouette.
      const meshPath = String(item.mesh || "").trim().slice(0, 512);
      if (meshPath) entry.mesh = meshPath;
      // The project prop this object stands for, when the shot names one. The
      // Blocking page shows that prop's picked stand-in on the object.
      const propName = String(item.prop || "").trim().slice(0, 60);
      if (propName) entry.prop = propName;
      // A place piece this shot hides (it stood between the lens and the
      // actor) keeps its flag through the editor, so the camera view and the
      // bin preview show the actor and not the piece in front of them.
      if (item.hidden) entry.hidden = true;
      else {
        const derived = entry.name.replace(/_\d+$/, "");
        if (derived && derived !== entry.name) entry.label = derived;
      }
      let pose = poseName(item.pose);
      if (pose) entry.pose = pose;
      if (Array.isArray(item.path) && item.path.length >= 2) {
        const path = item.path
          .filter((waypoint) => waypoint && Array.isArray(waypoint.pos))
          .map((waypoint) => {
            pose = poseName(waypoint.pose) || pose;
            const key = {
              time: round3(clamp(Number(waypoint.time) || 0, 0, 1)),
              pos: vec3(waypoint.pos, entry.pos),
              yaw: round3(waypoint.yaw ?? entry.yaw),
              pitch: round3(clamp(Number(waypoint.pitch ?? entry.pitch) || 0, -1.45, 1.45)),
            };
            // Only a scene that carries a pose gets the field back: an older
            // setup normalises as it did before, so its fingerprint holds.
            if (pose) key.pose = pose;
            return key;
          })
          .sort((a, b) => a.time - b.time);
        if (path.length >= 2) {
          path[0].time = 0;
          path[path.length - 1].time = 1;
          entry.path = path;
          entry.pos = [...path[0].pos];
          if (path[0].pose) entry.pose = path[0].pose;
        }
      }
      return entry;
    })
    .slice(0, MAX_BLOCKING_OBJECTS);
  const keyframes = (Array.isArray(source.keyframes) ? source.keyframes : [])
    .filter((key) => key && typeof key === "object")
    .slice(0, 8)
    .map((key) => ({
      time: round3(clamp(Number(key.time) || 0, 0, 1)),
      pos: vec3(key.pos, [0, 1.6, 5.5]),
      yaw: round3(clamp(Number(key.yaw) || 0, -12, 12)),
      pitch: round3(clamp(Number(key.pitch ?? -0.08) || 0, -1.45, 1.45)),
      fov: round3(clamp(Number(key.fov) || 45, 18, 90)),
    }))
    .sort((a, b) => a.time - b.time);
  if (!keyframes.length) keyframes.push(...defaultBlockingScene().keyframes);
  keyframes[0].time = 0;
  keyframes[keyframes.length - 1].time = 1;
  if (keyframes.length === 1) keyframes.push({ ...keyframes[0], time: 1 });
  const env = {
    interior: Boolean(envIn.interior),
    skyColor: hex(envIn.skyColor, "#161b26"),
    groundColor: hex(envIn.groundColor, "#1f2937"),
    keyLightColor: hex(envIn.keyLightColor, "#ffffff"),
  };
  if (env.interior) {
    // Every interior shot stands in a room. A scene saved before rooms
    // existed gets the same default room the renderer draws, so the tab never
    // shows a skybox the depth pass has walls in.
    env.room = blockingRoom(env);
  }
  const backdrop = blockingBackdrop(envIn);
  if (backdrop) env.backdrop = backdrop;
  return {
    env,
    // Keep an empty cast empty: a camera-only establishing shot must not
    // normalise a stand-in character into the scene, not even when the
    // generation-failure fallback supplies the camera keys.
    objects,
    keyframes,
  };
}

// One room shell, clamped to the numbers both renderers can draw. A room the
// shot's place chose keeps its numbers; an older scene gets the default one.
export function blockingRoom(env) {
  const source = env && typeof env === "object" ? env : {};
  if (!source.interior) return null;
  const input = source.room && typeof source.room === "object" ? source.room : {};
  const room = { ...DEFAULT_ROOM, color: hex(input.color, DEFAULT_ROOM.color) };
  for (const [key, [low, high]] of Object.entries(ROOM_LIMITS)) {
    const given = Number(input[key]);
    const value = input[key] === undefined || !Number.isFinite(given) ? room[key] : given;
    room[key] = round3(clamp(value, low, high));
  }
  const doorWidth = Number(input.doorWidth);
  const doorHeight = Number(input.doorHeight);
  room.doorWidth = round3(clamp(
    Number.isFinite(doorWidth)
      ? doorWidth : Math.min(1.1, Math.max(0.7, room.width * 0.35)),
    0.6, room.width / 2,
  ));
  room.doorHeight = round3(clamp(
    Number.isFinite(doorHeight)
      ? doorHeight : Math.min(2.1, Math.max(1.7, room.height - 0.3)),
    1.4, room.height - 0.2,
  ));
  // The same door maths as nodes_previz.py: a narrow room has one way
  // through, and a wide one puts its door off the lead actor.
  const derivedOffset = room.width < 5
    ? 0 : Math.max(0, Math.min(
      1.9, room.width * 0.12,
      room.width / 2 - room.doorWidth / 2 - 0.3,
    ));
  const givenOffset = Number(input.doorOffset);
  const reach = room.width / 2 - room.doorWidth / 2 - 0.2;
  room.doorOffset = round3(clamp(
    Number.isFinite(givenOffset) ? givenOffset : derivedOffset, -reach, reach,
  ));
  return room;
}

// One optional 360 capture: the equirectangular file and the turn it was
// given. Both renderers read the file themselves; a missing file leaves the
// sky colour in place and never stops a render.
export function blockingBackdrop(env) {
  const source = env && typeof env === "object" ? env.backdrop : null;
  if (!source || typeof source !== "object") return null;
  const image = String(source.image || "").trim().slice(0, 1024);
  if (!image) return null;
  const backdrop = {
    image,
    yaw: round3(clamp(Number(source.yaw) || 0, -Math.PI * 2, Math.PI * 2)),
  };
  // A location environment pack adds its matching depth panorama and the
  // projection it was made in. A manual capture keeps exactly the two fields
  // it always had, so an older scene normalises byte for byte as before.
  const depth = String(source.depth || "").trim().slice(0, 1024);
  if (depth) backdrop.depth = depth;
  if (String(source.projection || "").trim().toLowerCase() === "equirect") {
    backdrop.projection = "equirect";
  }
  const level = Number(source.level);
  if (source.level !== undefined && Number.isFinite(level) && Math.abs(level) > 1e-9) {
    backdrop.level = round3(clamp(level, -Math.PI / 2, Math.PI / 2));
  }
  return backdrop;
}

// A location environment pack is a whole sphere with a matching depth map.
// It follows a moving lens; a legacy flat capture stays locked-off only.
function blockingBackdropIsPack(backdrop) {
  return Boolean(backdrop && (backdrop.projection === "equirect" || backdrop.depth));
}

// How far one shot's lens travels and turns from its first camera key. Travel
// is the longest distance from the first key; turn is the largest angle
// between the first key's aim and any other key's aim. A shot inside both
// limits is locked off, so a 360 capture can stand behind it.
export function blockingCameraTravel(scene) {
  const keys = Array.isArray(scene?.keyframes) ? scene.keyframes : [];
  const aim = (key) => {
    const yaw = Number(key?.yaw) || 0;
    const pitch = Number(key?.pitch ?? -0.08) || 0;
    return [
      -Math.sin(yaw) * Math.cos(pitch),
      Math.sin(pitch),
      -Math.cos(yaw) * Math.cos(pitch),
    ];
  };
  const start = Array.isArray(keys[0]?.pos) ? keys[0].pos.map(Number) : [0, 0, 0];
  const first = aim(keys[0]);
  let travel = 0;
  let turn = 0;
  for (const key of keys.slice(1)) {
    const pos = Array.isArray(key?.pos) ? key.pos.map(Number) : [0, 0, 0];
    travel = Math.max(travel, Math.hypot(
      pos[0] - start[0], pos[1] - start[1], pos[2] - start[2],
    ));
    const other = aim(key);
    const dot = clamp(
      first[0] * other[0] + first[1] * other[1] + first[2] * other[2], -1, 1,
    );
    turn = Math.max(turn, Math.acos(dot) * 180 / Math.PI);
  }
  return {
    travel: round3(travel),
    turn: Math.round(turn * 100) / 100,
    lockedOff: travel <= BACKDROP_MAX_TRAVEL && turn <= BACKDROP_MAX_TURN_DEG,
  };
}

// One room's walls as boxes: name, centre and size. The back wall is three
// boxes around the doorway, so the opening is a real hole and the depth pass
// shows the gap. There is no ceiling and no fourth wall, so an overhead angle
// still sees the floor: the set has its roof struck, as on a stage.
// nodes_previz.py's room_panels builds the same boxes.
export function blockingRoomPanels(room) {
  const shell = room || DEFAULT_ROOM;
  const half = shell.width / 2;
  const back = shell.back;
  const height = shell.height;
  const depth = Math.max(0.2, shell.front - back);
  const thickness = 0.12;
  const midZ = back + depth / 2;
  const wallZ = back - thickness / 2;
  const doorLeft = shell.doorOffset - shell.doorWidth / 2;
  const doorRight = shell.doorOffset + shell.doorWidth / 2;
  const panels = [];
  for (const [name, x0, x1] of [
    ["back_left", -half, doorLeft],
    ["back_right", doorRight, half],
  ]) {
    if (x1 - x0 <= 1e-3) continue;
    panels.push({
      name, pos: [(x0 + x1) / 2, height / 2, wallZ],
      size: [x1 - x0, height, thickness],
    });
  }
  if (height - shell.doorHeight > 1e-3) {
    panels.push({
      name: "back_lintel",
      pos: [shell.doorOffset, (shell.doorHeight + height) / 2, wallZ],
      size: [shell.doorWidth, height - shell.doorHeight, thickness],
    });
  }
  for (const [name, x] of [
    ["left_wall", -half - thickness / 2],
    ["right_wall", half + thickness / 2],
  ]) {
    panels.push({
      name, pos: [x, height / 2, midZ], size: [thickness, height, depth],
    });
  }
  return panels;
}

// Same camera curve the Python renderer uses: Catmull-Rom over positions and
// an angular lerp for yaw, so the tab and the depth pass agree on the move.
function catmullRom(p0, p1, p2, p3, t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return 0.5 * ((2 * p1) + (-p0 + p2) * t
    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3);
}

function sortKeys(keys) {
  return [...(keys || [])].sort((a, b) => Number(a.time) - Number(b.time));
}

// Where a key may be dragged: between its neighbours, with the shot's first
// and last keys pinned to 0 and 1 exactly as the scene normalizer expects.
export function blockingKeyDrag(keys, key, gap = MIN_KEY_GAP) {
  const ordered = sortKeys(keys);
  const index = ordered.indexOf(key);
  if (index < 0) return null;
  const locked = index === 0 || index === ordered.length - 1;
  const low = locked ? Number(key.time) : Number(ordered[index - 1].time) + gap;
  const high = locked ? Number(key.time) : Number(ordered[index + 1].time) - gap;
  return {
    index,
    locked,
    low: Math.max(0, low),
    high: Math.min(1, high),
  };
}

function evalSpline(keys, t, field) {
  const list = sortKeys(keys);
  if (!list.length) return [0, 1.6, 6];
  if (list.length === 1 || t <= list[0].time) return [...list[0][field]];
  if (t >= list[list.length - 1].time) return [...list[list.length - 1][field]];
  let index = 0;
  for (let i = 0; i < list.length - 1; i += 1) {
    if (list[i].time <= t && t <= list[i + 1].time) { index = i; break; }
  }
  const local = (t - list[index].time) / Math.max(1e-6, list[index + 1].time - list[index].time);
  const at = (i) => list[clamp(i, 0, list.length - 1)][field];
  return [0, 1, 2].map((axis) => catmullRom(
    at(index - 1)[axis], at(index)[axis], at(index + 1)[axis], at(index + 2)[axis], local,
  ));
}

function evalScalar(keys, t, field, fallback, angular = false) {
  const list = sortKeys(keys);
  if (!list.length) return fallback;
  if (list.length === 1 || t <= list[0].time) return Number(list[0][field] ?? fallback);
  if (t >= list[list.length - 1].time) return Number(list[list.length - 1][field] ?? fallback);
  for (let i = 0; i < list.length - 1; i += 1) {
    if (list[i].time <= t && t <= list[i + 1].time) {
      const local = (t - list[i].time) / Math.max(1e-6, list[i + 1].time - list[i].time);
      const a = Number(list[i][field] ?? fallback);
      const b = Number(list[i + 1][field] ?? fallback);
      if (angular) {
        const diff = ((b - a + Math.PI) % (2 * Math.PI)) - Math.PI;
        return a + diff * local;
      }
      return a + (b - a) * local;
    }
  }
  return fallback;
}

function poseAt(keys, t, fallback) {
  let pose = poseName(fallback) || "stand";
  for (const key of sortKeys(keys)) {
    if (Number(key.time) <= Number(t) + 1e-9) pose = poseName(key.pose) || pose;
  }
  return pose;
}

function objectAt(object, t) {
  if (Array.isArray(object.path) && object.path.length) {
    return {
      pos: evalSpline(object.path, t, "pos"),
      yaw: evalScalar(object.path, t, "yaw", object.yaw || 0, true),
      pitch: evalScalar(object.path, t, "pitch", object.pitch || 0),
      pose: poseAt(object.path, t, object.pose || "stand"),
    };
  }
  const start = object.pos || [0, 0, 0];
  if (Array.isArray(object.pos_end) && object.pos_end.length >= 3) {
    return {
      pos: [0, 1, 2].map((axis) => start[axis] + (object.pos_end[axis] - start[axis]) * t),
      yaw: object.yaw || 0,
      pitch: object.pitch || 0,
      pose: poseName(object.pose) || "stand",
    };
  }
  return {
    pos: [...start], yaw: object.yaw || 0, pitch: object.pitch || 0,
    pose: poseName(object.pose) || "stand",
  };
}

// Articulated Blocking rigs. The clip numbers here mirror nodes_previz.py so
// the Three.js preview and the Python depth pass draw the same body at a time.
const RIG_BLEND_WINDOW = 0.12;
const RIG_MOVE_START = 0.10;
const RIG_MOVE_FULL = 0.45;
const RIG_LOCO_CLIPS = ["walk", "run", "climb"];
const RIG_CHARACTER_THIGH = 0.26;
const RIG_CHARACTER_SHIN = 0.22;
const RIG_CHARACTER_TORSO = 0.28;
const RIG_CHARACTER_NECK = 0.165;
const RIG_CHARACTER_UP_ARM = 0.16;
const RIG_CHARACTER_FORE_ARM = 0.16;
const RIG_QUAD_UPPER = 0.20;
const RIG_QUAD_LOWER = 0.20;
const RIG_QUAD_NECK = 0.24;
const RIG_QUAD_BODY_HALF = 0.27;
const RIG_CHARACTER_DEFAULT = {
  bodyX: 0, hipY: 0.48, torso: 0, head: 0,
  hipL: 0, hipR: 0, kneeL: 0, kneeR: 0,
  armL: 0, armR: 0, elbowL: 0.08, elbowR: 0.08,
  rootTilt: 0,
};
const RIG_QUADRUPED_DEFAULT = {
  bodyX: 0, bodyY: 0.56, bodyTilt: 0, neck: 0.70,
  tail: 0.35, frontHipL: 0, frontHipR: 0,
  hindHipL: 0, hindHipR: 0, frontKneeL: 0.04,
  frontKneeR: 0.04, hindKneeL: 0.04, hindKneeR: 0.04,
  rootTilt: 0,
};
const rigSmoothstep = (value) => {
  const u = clamp(Number(value) || 0, 0, 1);
  return u * u * (3 - 2 * u);
};
function rigBlendStates(first, second, amount) {
  const u = clamp(Number(amount) || 0, 0, 1);
  const out = {};
  for (const key of Object.keys(first)) {
    const left = Number(first[key]) || 0;
    const right = second[key] == null ? left : Number(second[key]) || 0;
    out[key] = left + (right - left) * u;
  }
  return out;
}
const rigCharacterDrop = (hip, knee) => (
  RIG_CHARACTER_THIGH * Math.cos(hip)
  + RIG_CHARACTER_SHIN * Math.cos(hip - knee)
);
const rigQuadDrop = (hip, knee) => (
  RIG_QUAD_UPPER * Math.cos(hip) + RIG_QUAD_LOWER * Math.cos(hip - knee)
);
function rigQuadBodyY(state) {
  const tilt = Number(state.bodyTilt) || 0;
  const rise = Math.sin(tilt) * 0.20;
  return Math.max(
    rigQuadDrop(state.frontHipL, state.frontKneeL) + 0.16 - rise,
    rigQuadDrop(state.frontHipR, state.frontKneeR) + 0.16 - rise,
    rigQuadDrop(state.hindHipL, state.hindKneeL) + 0.16 + rise,
    rigQuadDrop(state.hindHipR, state.hindKneeR) + 0.16 + rise,
  );
}

function characterRigClip(clipValue, t, phase, index, externalPitch) {
  const clip = poseName(clipValue) || "stand";
  const state = { ...RIG_CHARACTER_DEFAULT };
  const breath = Math.sin(2 * Math.PI * 2 * t + index * 0.9);
  const sway = Math.sin(2 * Math.PI * 1.5 * t + index * 0.7);
  if (clip === "stand") {
    Object.assign(state, {
      torso: 0.008 * breath, head: -0.006 * breath,
      armL: 0.025 * breath, armR: 0.025 * breath,
      elbowL: 0.07, elbowR: 0.07, bodyX: 0.003 * sway,
    });
  } else if (clip === "idle") {
    Object.assign(state, {
      torso: 0.02 + 0.025 * breath, head: -0.02 * breath,
      armL: 0.08 + 0.055 * breath, armR: 0.06 - 0.045 * breath,
      elbowL: 0.22 + 0.04 * sway, elbowR: 0.22 - 0.04 * sway,
      bodyX: 0.014 * sway,
    });
  } else if (clip === "sit") {
    Object.assign(state, {
      hipY: 0.24, torso: 0.06 + 0.01 * breath, head: -0.04 - 0.01 * breath,
      hipL: 1.50, hipR: 1.50, kneeL: 1.50, kneeR: 1.50,
      armL: 0.15 + 0.02 * breath, armR: 0.15 - 0.02 * breath,
      elbowL: 0.35, elbowR: 0.35,
    });
  } else if (clip === "crouch") {
    Object.assign(state, {
      hipY: 0.243, torso: 0.28, head: -0.04,
      hipL: 1.20, hipR: 1.20, kneeL: 2.05, kneeR: 2.05,
      armL: 0.35, armR: 0.35, elbowL: 0.65, elbowR: 0.65,
    });
  } else if (clip === "kneel") {
    Object.assign(state, {
      hipY: 0.15, torso: 0.12, head: 0,
      hipL: 1.55, hipR: 1.55, kneeL: 2.45, kneeR: 2.45,
      armL: 0.30, armR: 0.30, elbowL: 0.50, elbowR: 0.50,
    });
  } else if (clip === "lie") {
    Object.assign(state, {
      torso: 0, head: -0.03 + 0.01 * breath,
      hipL: 0.04, hipR: -0.03, kneeL: 0.16, kneeR: 0.10,
      armL: 0.08, armR: 0.05, elbowL: 0.18, elbowR: 0.14,
      rootTilt: 1.25 - (Number(externalPitch) || 0),
    });
  } else if (RIG_LOCO_CLIPS.includes(clip)) {
    if (clip === "climb") {
      Object.assign(state, {
        torso: 0.12, head: -0.06,
        hipL: 0.80 + 0.30 * Math.sin(phase),
        hipR: 0.80 - 0.30 * Math.sin(phase),
        kneeL: 0.90 + 0.35 * Math.max(0, Math.cos(phase)),
        kneeR: 0.90 + 0.35 * Math.max(0, -Math.cos(phase)),
        armL: 1.25 + 0.12 * Math.sin(phase),
        armR: 1.25 - 0.12 * Math.sin(phase),
        elbowL: 0.55, elbowR: 0.55,
      });
    } else {
      const run = clip === "run";
      const swing = run ? 0.70 : 0.45;
      const kneeBase = run ? 0.20 : 0.10;
      const kneeSwing = run ? 0.75 : 0.55;
      const armSwing = run ? 0.65 : 0.38;
      Object.assign(state, {
        torso: run ? 0.18 : 0.08, head: run ? -0.10 : -0.04,
        hipL: swing * Math.sin(phase), hipR: -swing * Math.sin(phase),
        kneeL: kneeBase + kneeSwing * Math.max(0, Math.cos(phase)),
        kneeR: kneeBase + kneeSwing * Math.max(0, -Math.cos(phase)),
        armL: -armSwing * Math.sin(phase), armR: armSwing * Math.sin(phase),
        elbowL: run ? 0.55 : 0.20, elbowR: run ? 0.55 : 0.20,
      });
    }
    state.hipY = Math.max(
      rigCharacterDrop(state.hipL, state.kneeL),
      rigCharacterDrop(state.hipR, state.kneeR),
    );
  } else if (clip === "jump") {
    Object.assign(state, {
      hipY: 0.48, torso: 0.08, head: -0.04,
      hipL: 0.55, hipR: 0.55, kneeL: 1.10, kneeR: 1.10,
      armL: 1.25, armR: 1.25, elbowL: 0.40, elbowR: 0.40,
    });
  } else if (clip === "dance") {
    const beat = 2 * Math.PI * 4 * t + index * 0.7;
    Object.assign(state, {
      torso: 0.06 * Math.sin(beat), head: 0.05 * Math.sin(beat + 0.4),
      hipL: 0.18 + 0.14 * Math.sin(beat), hipR: 0.18 - 0.14 * Math.sin(beat),
      kneeL: 0.35 + 0.12 * Math.max(0, Math.sin(beat)),
      kneeR: 0.35 + 0.12 * Math.max(0, -Math.sin(beat)),
      armL: 1.20 + 0.45 * Math.sin(beat), armR: 1.20 - 0.45 * Math.sin(beat),
      elbowL: 0.75, elbowR: 0.75, bodyX: 0.025 * Math.sin(beat),
    });
    state.hipY = Math.max(
      rigCharacterDrop(state.hipL, state.kneeL),
      rigCharacterDrop(state.hipR, state.kneeR),
    );
  }
  return state;
}

function quadrupedRigClip(clipValue, t, phase, index, externalPitch) {
  const clip = poseName(clipValue) || "stand";
  const state = { ...RIG_QUADRUPED_DEFAULT };
  const breath = Math.sin(2 * Math.PI * 2 * t + index * 0.9);
  const wag = Math.sin(2 * Math.PI * 1.8 * t + index * 1.1);
  if (clip === "stand") {
    Object.assign(state, {
      neck: 0.70 + 0.02 * breath, tail: 0.35 + 0.10 * wag,
      bodyTilt: 0.008 * breath, bodyX: 0.003 * wag,
    });
    state.bodyY = rigQuadBodyY(state);
  } else if (clip === "idle") {
    Object.assign(state, {
      neck: 0.58 + 0.03 * breath, tail: 0.25 + 0.28 * wag,
      bodyTilt: 0.01 * breath, bodyX: 0.010 * wag,
    });
    state.bodyY = rigQuadBodyY(state);
  } else if (clip === "sit") {
    Object.assign(state, {
      bodyY: 0.45, bodyTilt: 0.62,
      neck: 0.38 + 0.02 * breath, tail: 0.12 + 0.10 * wag,
      frontHipL: 0.06, frontHipR: 0.06, frontKneeL: 0.10, frontKneeR: 0.10,
      hindHipL: 1.22, hindHipR: 1.22, hindKneeL: 2.30, hindKneeR: 2.30,
    });
  } else if (clip === "crouch") {
    Object.assign(state, {
      bodyTilt: 0.15, neck: 0.45 + 0.02 * breath,
      frontHipL: 0.35, frontHipR: 0.35, frontKneeL: 0.85, frontKneeR: 0.85,
      hindHipL: 0.45, hindHipR: 0.45, hindKneeL: 1.00, hindKneeR: 1.00,
    });
    state.bodyY = rigQuadBodyY(state);
  } else if (clip === "kneel") {
    Object.assign(state, {
      bodyTilt: 0.10, neck: 0.40 + 0.02 * breath,
      frontHipL: 0.45, frontHipR: 0.45, frontKneeL: 1.05, frontKneeR: 1.05,
      hindHipL: 0.75, hindHipR: 0.75, hindKneeL: 1.50, hindKneeR: 1.50,
    });
    state.bodyY = rigQuadBodyY(state);
  } else if (clip === "lie") {
    Object.assign(state, {
      bodyY: 0.23, bodyTilt: -0.02,
      neck: -0.05 + 0.01 * breath, tail: -0.12 + 0.05 * wag,
      frontHipL: 1.50, frontHipR: 1.50, frontKneeL: 2.85, frontKneeR: 2.85,
      hindHipL: 1.50, hindHipR: 1.50, hindKneeL: 2.85, hindKneeR: 2.85,
      rootTilt: -(Number(externalPitch) || 0),
    });
  } else if (RIG_LOCO_CLIPS.includes(clip)) {
    let swing;
    let kneeBase;
    let kneeSwing;
    if (clip === "climb") {
      swing = 0.28; kneeBase = 0.35; kneeSwing = 0.55;
      state.bodyTilt = 0.15;
      state.neck = 0.85 + 0.03 * Math.sin(phase * 2);
    } else {
      const run = clip === "run";
      swing = run ? 0.66 : 0.42;
      kneeBase = run ? 0.14 : 0.06;
      kneeSwing = run ? 0.78 : 0.55;
      state.bodyTilt = 0.02 * Math.sin(phase * 2);
      state.neck = 0.68 + 0.03 * Math.sin(phase * 2);
    }
    state.tail = 0.35 + 0.16 * Math.sin(phase);
    const p = phase;
    const q = phase + Math.PI;
    Object.assign(state, {
      frontHipL: swing * Math.sin(p), hindHipR: swing * Math.sin(p),
      frontHipR: swing * Math.sin(q), hindHipL: swing * Math.sin(q),
      frontKneeL: kneeBase + kneeSwing * Math.max(0, Math.cos(p)),
      hindKneeR: kneeBase + kneeSwing * Math.max(0, Math.cos(p)),
      frontKneeR: kneeBase + kneeSwing * Math.max(0, Math.cos(q)),
      hindKneeL: kneeBase + kneeSwing * Math.max(0, Math.cos(q)),
    });
    state.bodyY = rigQuadBodyY(state);
  } else if (clip === "jump") {
    Object.assign(state, {
      bodyY: 0.60, bodyTilt: 0.10, neck: 0.55, tail: 0.20,
      frontHipL: 0.55, frontHipR: 0.55, hindHipL: 0.55, hindHipR: 0.55,
      frontKneeL: 1.05, frontKneeR: 1.05, hindKneeL: 1.05, hindKneeR: 1.05,
    });
  } else if (clip === "dance") {
    const beat = 2 * Math.PI * 4 * t + index * 0.7;
    Object.assign(state, {
      bodyX: 0.02 * Math.sin(beat), bodyTilt: 0.05 * Math.sin(beat),
      neck: 0.55 + 0.10 * Math.sin(beat + 0.5),
      tail: 0.35 + 0.25 * Math.sin(beat),
      frontHipL: 0.18 + 0.12 * Math.sin(beat),
      frontHipR: 0.18 - 0.12 * Math.sin(beat),
      hindHipL: 0.18 - 0.12 * Math.sin(beat),
      hindHipR: 0.18 + 0.12 * Math.sin(beat),
      frontKneeL: 0.35, frontKneeR: 0.35, hindKneeL: 0.35, hindKneeR: 0.35,
    });
    state.bodyY = rigQuadBodyY(state);
  }
  return state;
}

function rigClipInfo(object, t) {
  const path = Array.isArray(object.path)
    ? object.path.filter((key) => key && Array.isArray(key.pos)) : [];
  const keys = sortKeys(path);
  const fallback = poseName(object.pose) || "stand";
  if (keys.length < 2) {
    const clip = poseName(keys[0]?.pose) || fallback;
    return { clip, previousClip: clip, blend: 1 };
  }
  let current = 0;
  keys.forEach((key, position) => {
    if (Number(key.time) <= t + 1e-9) current = position;
  });
  let clip = poseName(keys[current].pose) || fallback;
  let previousClip = clip;
  let blend = 1;
  if (current + 1 < keys.length) {
    const nextKey = keys[current + 1];
    const end = Number(nextKey.time ?? 1);
    const start = Number(keys[current].time ?? 0);
    const window = Math.min(RIG_BLEND_WINDOW, Math.max(1e-6, end - start));
    const windowStart = end - window;
    if (t > windowStart + 1e-9) {
      blend = rigSmoothstep((t - windowStart) / window);
      previousClip = clip;
      clip = poseName(nextKey.pose) || clip;
    }
  }
  return { clip, previousClip, blend };
}

function rigPathDistance(keys, t) {
  if (keys.length < 2 || t <= 0) return 0;
  const steps = 12;
  let distance = 0;
  let previous = evalSpline(keys, 0, "pos");
  for (let step = 1; step <= steps; step += 1) {
    const point = evalSpline(keys, t * step / steps, "pos");
    distance += Math.hypot(
      point[0] - previous[0], point[1] - previous[1], point[2] - previous[2],
    );
    previous = point;
  }
  return distance;
}

function rigPhaseAndMix(object, t, kind) {
  const path = Array.isArray(object.path)
    ? object.path.filter((key) => key && Array.isArray(key.pos)) : [];
  const keys = sortKeys(path);
  if (keys.length < 2) return { phase: 0, mix: 1, hasPath: false };
  const scale = Array.isArray(object.scale) ? object.scale : KIND_DEFAULT_SCALE[kind];
  const stride = kind === "character"
    ? Math.max(0.45, (Number(scale[1]) || 1) * 0.85)
    : Math.max(0.40, (Number(scale[2]) || 1) * 0.65);
  const phase = 2 * Math.PI * rigPathDistance(keys, t) / stride;
  const delta = 0.02;
  const low = Math.max(0, t - delta);
  const high = Math.min(1, t + delta);
  let speed = 0;
  if (high > low + 1e-9) {
    const before = evalSpline(keys, low, "pos");
    const after = evalSpline(keys, high, "pos");
    speed = Math.hypot(
      after[0] - before[0], after[1] - before[1], after[2] - before[2],
    ) / (high - low);
  }
  const mix = rigSmoothstep((speed - RIG_MOVE_START) / (RIG_MOVE_FULL - RIG_MOVE_START));
  return { phase, mix, hasPath: true };
}

function rigClipState(kind, clip, t, phase, mix, index, externalPitch, hasPath) {
  if (kind === "character") {
    if (RIG_LOCO_CLIPS.includes(clip)) {
      const gait = characterRigClip(clip, t, phase, index, externalPitch);
      const amount = hasPath ? mix : 1;
      if (amount >= 1 - 1e-9) return gait;
      const idle = characterRigClip("idle", t, phase, index, externalPitch);
      return rigBlendStates(idle, gait, amount);
    }
    return characterRigClip(clip, t, phase, index, externalPitch);
  }
  if (RIG_LOCO_CLIPS.includes(clip)) {
    const gait = quadrupedRigClip(clip, t, phase, index, externalPitch);
    const amount = hasPath ? mix : 1;
    if (amount >= 1 - 1e-9) return gait;
    const idle = quadrupedRigClip("idle", t, phase, index, externalPitch);
    return rigBlendStates(idle, gait, amount);
  }
  return quadrupedRigClip(clip, t, phase, index, externalPitch);
}

function rigGroundState(kind, state) {
  const rootTilt = Number(state.rootTilt) || 0;
  if (Math.abs(rootTilt) > 0.35) return state;
  const out = { ...state };
  if (kind === "character") {
    const hipY = Number(out.hipY) || 0;
    let low = null;
    for (const label of ["L", "R"]) {
      const hip = Number(out["hip" + label]) || 0;
      const bend = Number(out["knee" + label]) || 0;
      const ankleY = hipY - RIG_CHARACTER_THIGH * Math.cos(hip)
        - RIG_CHARACTER_SHIN * Math.cos(hip - bend);
      const ankleZ = RIG_CHARACTER_THIGH * Math.sin(hip)
        + RIG_CHARACTER_SHIN * Math.sin(hip - bend);
      const y = Math.cos(rootTilt) * ankleY - Math.sin(rootTilt) * ankleZ;
      low = low == null ? y : Math.min(low, y);
    }
    if (low != null && low < 0) {
      out.hipY = hipY + (-low) / Math.max(0.25, Math.cos(rootTilt));
    }
    return out;
  }
  const bodyY = Number(out.bodyY) || 0;
  const rise = Math.sin(Number(out.bodyTilt) || 0) * 0.20;
  let low = null;
  for (const [prefix, socketOffset] of [["front", rise - 0.16], ["hind", -rise - 0.16]]) {
    for (const suffix of ["L", "R"]) {
      const hip = Number(out[prefix + "Hip" + suffix]) || 0;
      const bend = Number(out[prefix + "Knee" + suffix]) || 0;
      const ankleY = bodyY + socketOffset - rigQuadDrop(hip, bend);
      low = low == null ? ankleY : Math.min(low, ankleY);
    }
  }
  if (low != null && low < 0) out.bodyY = bodyY - low;
  return out;
}

export function blockingRigState(object, t = 0, index = 0) {
  const kind = String(object?.kind || "").toLowerCase();
  if (kind !== "character" && kind !== "quadruped") return null;
  const pose = objectAt(object, t);
  const externalPitch = Number(pose.pitch) || 0;
  const info = rigClipInfo(object, t);
  const { phase, mix, hasPath } = rigPhaseAndMix(object, t, kind);
  let state;
  if (info.blend < 1 - 1e-9 && info.previousClip !== info.clip) {
    const first = rigClipState(
      kind, info.previousClip, t, phase, mix, index, externalPitch, hasPath,
    );
    const second = rigClipState(
      kind, info.clip, t, phase, mix, index, externalPitch, hasPath,
    );
    state = rigBlendStates(first, second, info.blend);
  } else {
    state = rigClipState(
      kind, info.clip, t, phase, mix, index, externalPitch, hasPath,
    );
  }
  return {
    pose, state: rigGroundState(kind, state), clip: info.clip,
    previousClip: info.previousClip, blend: info.blend, phase,
    moveMix: mix, hasPath,
  };
}

function rigRotateX(point, angle) {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [
    point[0],
    c * point[1] - s * point[2],
    s * point[1] + c * point[2],
  ];
}

const rigDown = (point, angle, length) => [
  point[0],
  point[1] - Math.cos(angle) * length,
  point[2] + Math.sin(angle) * length,
];

function rigPartTransforms(kind, state) {
  const parts = [];
  const addBox = (name, pos, rot, size, color) => {
    parts.push({
      name, shape: "box", pos: [...pos], rot: Number(rot) || 0,
      size: [...size], color,
    });
  };
  const addSegment = (name, start, end, width, depth, color) => {
    const dx = end[1] - start[1];
    const dz = end[2] - start[2];
    const length = Math.max(1e-4, Math.hypot(dx, dz));
    addBox(name, [
      (start[0] + end[0]) * 0.5,
      (start[1] + end[1]) * 0.5,
      (start[2] + end[2]) * 0.5,
    ], Math.atan2(dz, dx), [width, length, depth], color);
  };
  const addSphere = (name, pos, color) => {
    parts.push({ name, shape: "sphere", pos: [...pos], color });
  };

  if (kind === "quadruped") {
    const bodyX = Number(state.bodyX) || 0;
    const bodyY = state.bodyY == null ? 0.56 : Number(state.bodyY) || 0;
    const tilt = Number(state.bodyTilt) || 0;
    const sinT = Math.sin(tilt);
    const cosT = Math.cos(tilt);
    const front = [
      bodyX, bodyY + sinT * RIG_QUAD_BODY_HALF, cosT * RIG_QUAD_BODY_HALF,
    ];
    const rear = [
      bodyX, bodyY - sinT * RIG_QUAD_BODY_HALF, -cosT * RIG_QUAD_BODY_HALF,
    ];
    addSegment("body", rear, front, 0.76, 0.30, "main");
    const neckAngle = Number(state.neck) || 0;
    const neckBase = [bodyX, front[1] + 0.055, front[2] - 0.01];
    const neckDir = [0, Math.sin(neckAngle), Math.cos(neckAngle)];
    const headCenter = [
      neckBase[0], neckBase[1] + neckDir[1] * RIG_QUAD_NECK,
      neckBase[2] + neckDir[2] * RIG_QUAD_NECK,
    ];
    const neckTop = [
      neckBase[0], neckBase[1] + neckDir[1] * (RIG_QUAD_NECK - 0.10),
      neckBase[2] + neckDir[2] * (RIG_QUAD_NECK - 0.10),
    ];
    addSegment("neck", neckBase, neckTop, 0.20, 0.20, "light");
    const headRot = -neckAngle;
    const headPos = [
      headCenter[0], headCenter[1] + neckDir[1] * 0.06,
      headCenter[2] + neckDir[2] * 0.06,
    ];
    addBox("head", headPos, headRot, [0.30, 0.21, 0.22], "light");
    const snoutPos = [
      headPos[0], headPos[1] + neckDir[1] * 0.14 - 0.02,
      headPos[2] + neckDir[2] * 0.14,
    ];
    addBox("snout", snoutPos, headRot, [0.22, 0.13, 0.14], "main");
    const tailAngle = Number(state.tail) || 0;
    const tailBase = [bodyX, rear[1] + 0.06, rear[2] - 0.01];
    const tailEnd = [
      tailBase[0], tailBase[1] + Math.sin(tailAngle) * 0.20,
      tailBase[2] - Math.cos(tailAngle) * 0.20,
    ];
    addSegment("tail", tailBase, tailEnd, 0.07, 0.07, "dark");
    const frontSocketY = bodyY + sinT * 0.20 - 0.16;
    const hindSocketY = bodyY - sinT * 0.20 - 0.16;
    for (const [side, label] of [[-1, "L"], [1, "R"]]) {
      const frontX = bodyX + side * 0.27;
      let hip = Number(state["frontHip" + label]) || 0;
      let kneeBend = Number(state["frontKnee" + label]) || 0;
      let socket = [frontX, frontSocketY, cosT * 0.20];
      let knee = rigDown(socket, hip, RIG_QUAD_UPPER);
      let ankle = rigDown(knee, hip - kneeBend, RIG_QUAD_LOWER);
      addSegment("frontUpper" + label, socket, knee, 0.15, 0.17, "dark");
      addSegment("frontLower" + label, knee, ankle, 0.12, 0.14, "dark");
      addBox("frontFoot" + label, [ankle[0], ankle[1] + 0.025, ankle[2] + 0.035],
        0, [0.14, 0.05, 0.17], "dark");
      const hindX = bodyX + side * 0.24;
      hip = Number(state["hindHip" + label]) || 0;
      kneeBend = Number(state["hindKnee" + label]) || 0;
      socket = [hindX, hindSocketY, -cosT * 0.20];
      knee = rigDown(socket, hip, RIG_QUAD_UPPER);
      ankle = rigDown(knee, hip - kneeBend, RIG_QUAD_LOWER);
      addSegment("hindUpper" + label, socket, knee, 0.16, 0.18, "dark");
      addSegment("hindLower" + label, knee, ankle, 0.12, 0.15, "dark");
      addBox("hindFoot" + label, [ankle[0], ankle[1] + 0.025, ankle[2] + 0.035],
        0, [0.14, 0.05, 0.17], "dark");
    }
  } else {
    const bodyX = Number(state.bodyX) || 0;
    const hipY = state.hipY == null ? 0.48 : Number(state.hipY) || 0;
    const torso = Number(state.torso) || 0;
    const headAngle = Number(state.head) || 0;
    const pelvis = [bodyX, hipY, 0];
    const chest = [
      bodyX,
      hipY + RIG_CHARACTER_TORSO * Math.cos(torso),
      RIG_CHARACTER_TORSO * Math.sin(torso),
    ];
    const totalHead = torso + headAngle;
    const headCenter = [
      bodyX,
      chest[1] + RIG_CHARACTER_NECK * Math.cos(totalHead),
      chest[2] + RIG_CHARACTER_NECK * Math.sin(totalHead),
    ];
    addSegment("torso", pelvis, chest, 0.46, 0.38, "main");
    addSegment("neck", chest, headCenter, 0.14, 0.14, "accent");
    addSphere("head", headCenter, "main");
    const front = [0, -Math.sin(totalHead), Math.cos(totalHead)];
    const visorPos = [
      headCenter[0], headCenter[1] + front[1] * 0.22 + 0.005,
      headCenter[2] + front[2] * 0.22,
    ];
    addBox("visor", visorPos, totalHead, [0.15, 0.045, 0.10], "lamp");
    for (const [side, label] of [[-1, "L"], [1, "R"]]) {
      const shoulder = [
        bodyX + side * 0.35,
        chest[1] - 0.02 * Math.cos(torso),
        chest[2] - 0.02 * Math.sin(torso),
      ];
      const armAngle = Number(state["arm" + label]) || 0;
      const elbowBend = Number(state["elbow" + label]) || 0;
      const elbow = rigDown(shoulder, armAngle, RIG_CHARACTER_UP_ARM);
      const hand = rigDown(elbow, armAngle + elbowBend, RIG_CHARACTER_FORE_ARM);
      addSegment("arm" + label + "_upper", shoulder, elbow, 0.12, 0.18, "accent");
      addSegment("arm" + label + "_fore", elbow, hand, 0.11, 0.16, "accent");
      const hip = [bodyX + side * 0.15, hipY, 0];
      const hipAngle = Number(state["hip" + label]) || 0;
      const kneeBend = Number(state["knee" + label]) || 0;
      const knee = rigDown(hip, hipAngle, RIG_CHARACTER_THIGH);
      const ankle = rigDown(knee, hipAngle - kneeBend, RIG_CHARACTER_SHIN);
      addSegment("thigh" + label, hip, knee, 0.18, 0.23, "accent");
      addSegment("shin" + label, knee, ankle, 0.16, 0.20, "dark");
      addBox("foot" + label, [ankle[0], ankle[1] + 0.035, ankle[2] + 0.055],
        0, [0.17, 0.07, 0.23], "dark");
    }
  }
  const rootTilt = Number(state.rootTilt) || 0;
  if (Math.abs(rootTilt) > 1e-12) {
    for (const part of parts) {
      part.pos = rigRotateX(part.pos, rootTilt);
      if (part.shape === "box") part.rot = (Number(part.rot) || 0) + rootTilt;
    }
  }
  return parts;
}

function objectLabel(object) {
  const label = String(object.label || "").trim();
  if (label) return label;
  return String(object.name || "").replace(/_\d+$/, "");
}

// A hero prop is a hand-made .glb file, read here without a glTF loader so the
// tab needs no extra module. The depth pass reads the same binary glTF with
// its own reader, and both fit a mesh into the blocking unit box: x/z centred
// on the mark, y from the floor. A Draco or meshopt file needs a decoder
// neither side ships, so both draw the plain box instead.
const GLB_COMPONENTS = {
  5120: [Int8Array, 1], 5121: [Uint8Array, 1], 5122: [Int16Array, 2],
  5123: [Uint16Array, 2], 5125: [Uint32Array, 4], 5126: [Float32Array, 4],
};
const GLB_TYPE_WIDTH = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
const GLB_UNSUPPORTED = ["KHR_draco_mesh_compression", "EXT_meshopt_compression"];
const MESH_CACHE = new Map();
const MESH_PENDING = new Map();

function glbComponent(view, Type, offset) {
  if (Type === Float32Array) return view.getFloat32(offset, true);
  if (Type === Uint32Array) return view.getUint32(offset, true);
  if (Type === Uint16Array) return view.getUint16(offset, true);
  if (Type === Int16Array) return view.getInt16(offset, true);
  if (Type === Int8Array) return view.getInt8(offset);
  return view.getUint8(offset);
}

// One node's local transform, in column-major order like glTF itself.
function glbMatrix(node) {
  if (Array.isArray(node.matrix) && node.matrix.length === 16) {
    return node.matrix.slice();
  }
  const [tx, ty, tz] = node.translation || [0, 0, 0];
  const [sx, sy, sz] = node.scale || [1, 1, 1];
  let [x, y, z, w] = node.rotation || [0, 0, 0, 1];
  const length = Math.hypot(x, y, z, w) || 1;
  x /= length; y /= length; z /= length; w /= length;
  const r = [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z + y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ];
  return [
    r[0] * sx, r[3] * sx, r[6] * sx, 0,
    r[1] * sy, r[4] * sy, r[7] * sy, 0,
    r[2] * sz, r[5] * sz, r[8] * sz, 0,
    tx, ty, tz, 1,
  ];
}

function glbMultiply(a, b) {
  const out = new Array(16).fill(0);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      let sum = 0;
      for (let step = 0; step < 4; step += 1) {
        sum += a[step * 4 + row] * b[column * 4 + step];
      }
      out[column * 4 + row] = sum;
    }
  }
  return out;
}

// One .glb file's triangles, fitted into the blocking unit box. This is the
// same reading rule as nodes_previz.py's mesh_triangles, so a hero prop has
// one shape in the tab and in the depth pass.
export function parseBlockingGlb(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.length < 20
      || String.fromCharCode(...bytes.subarray(0, 4)) !== "glTF") {
    throw new Error("not a .glb file");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(4, true) !== 2) {
    throw new Error("only glTF version 2 is supported");
  }
  const total = Math.min(bytes.length, 12 + view.getUint32(8, true));
  let offset = 12;
  let document = null;
  let binaryStart = 0;
  let binaryEnd = 0;
  while (offset + 8 <= total) {
    const length = view.getUint32(offset, true);
    const type = String.fromCharCode(...bytes.subarray(offset + 4, offset + 8));
    const start = offset + 8;
    const stop = Math.min(total, start + length);
    if (type === "JSON") {
      document = JSON.parse(new TextDecoder().decode(bytes.subarray(start, stop)));
    } else if (type === "BIN\u0000") {
      binaryStart = start;
      binaryEnd = stop;
    }
    offset = start + length + ((4 - (length % 4)) % 4);
  }
  if (!document) throw new Error("the .glb holds no glTF document");
  if (!binaryEnd) throw new Error("the .glb holds no binary buffer");
  const required = document.extensionsRequired || [];
  if (required.some((name) => GLB_UNSUPPORTED.includes(name))) {
    throw new Error("a compressed mesh needs a decoder the pack does not ship");
  }
  const rows = (index) => {
    const accessor = (document.accessors || [])[index];
    const bufferView = (document.bufferViews || [])[accessor.bufferView || 0];
    const [Type, size] = GLB_COMPONENTS[accessor.componentType || 5126];
    const width = GLB_TYPE_WIDTH[accessor.type || "SCALAR"];
    const count = accessor.count || 0;
    const stride = bufferView.byteStride || size * width;
    const base = binaryStart + (bufferView.byteOffset || 0)
      + (accessor.byteOffset || 0);
    const values = new Float64Array(count * width);
    for (let row = 0; row < count; row += 1) {
      for (let column = 0; column < width; column += 1) {
        values[row * width + column] = glbComponent(
          view, Type, base + row * stride + column * size,
        );
      }
    }
    return { values, width, count };
  };
  const points = [];
  const indices = [];
  const meshes = document.meshes || [];
  const nodes = document.nodes || [];
  const scenes = document.scenes || [];
  let roots = scenes.length ? (scenes[0].nodes || []) : [];
  if (!roots.length) {
    const children = new Set(nodes.flatMap((node) => node.children || []));
    roots = nodes.map((_, index) => index).filter((index) => !children.has(index));
  }
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const stack = roots.slice().reverse().map((index) => [index, identity]);
  while (stack.length) {
    const [index, parent] = stack.pop();
    const node = nodes[index];
    if (!node) continue;
    const matrix = glbMultiply(parent, glbMatrix(node));
    const mesh = meshes[node.mesh];
    for (const primitive of (mesh && mesh.primitives) || []) {
      if ((primitive.mode ?? 4) !== 4) continue;
      const attributes = primitive.attributes || {};
      if (attributes.POSITION === undefined) continue;
      const position = rows(attributes.POSITION);
      if (position.width < 3 || !position.count) continue;
      const base = points.length / 3;
      for (let vertex = 0; vertex < position.count; vertex += 1) {
        const x = position.values[vertex * position.width];
        const y = position.values[vertex * position.width + 1];
        const z = position.values[vertex * position.width + 2];
        points.push(
          matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12],
          matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13],
          matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14],
        );
      }
      if (primitive.indices !== undefined) {
        const list = rows(primitive.indices);
        for (let step = 0; step + 2 < list.count; step += 3) {
          indices.push(
            base + list.values[step], base + list.values[step + 1],
            base + list.values[step + 2],
          );
        }
      } else {
        for (let step = 0; step + 2 < position.count; step += 3) {
          indices.push(base + step, base + step + 1, base + step + 2);
        }
      }
    }
    const children = node.children || [];
    for (let step = children.length - 1; step >= 0; step -= 1) {
      stack.push([children[step], matrix]);
    }
  }
  if (!indices.length) throw new Error("the .glb holds no triangles");
  const low = [Infinity, Infinity, Infinity];
  const high = [-Infinity, -Infinity, -Infinity];
  for (let step = 0; step < points.length; step += 3) {
    for (let axis = 0; axis < 3; axis += 1) {
      low[axis] = Math.min(low[axis], points[step + axis]);
      high[axis] = Math.max(high[axis], points[step + axis]);
    }
  }
  const span = Math.max(high[0] - low[0], high[1] - low[1], high[2] - low[2], 1e-6);
  const centreX = (low[0] + high[0]) / 2;
  const centreZ = (low[2] + high[2]) / 2;
  const positions = new Float32Array(points.length);
  for (let step = 0; step < points.length; step += 3) {
    positions[step] = (points[step] - centreX) / span;
    positions[step + 1] = (points[step + 1] - low[1]) / span;
    positions[step + 2] = (points[step + 2] - centreZ) / span;
  }
  return { positions, indices: new Uint32Array(indices) };
}

// One parsed mesh, by the path the scene stores. Reading a file happens once
// per path; a bin preview drawn before the mesh arrives is dropped.
export function blockingMeshData(path) {
  return MESH_CACHE.get(String(path || "")) || null;
}

export function cacheBlockingMesh(path, data) {
  const key = String(path || "");
  if (!key || !data) return null;
  MESH_CACHE.set(key, data);
  THUMB_CACHE.clear();
  return data;
}

export async function loadBlockingMesh(path, fetcher = null) {
  const key = String(path || "");
  if (!key) return null;
  if (MESH_CACHE.has(key)) return MESH_CACHE.get(key);
  if (MESH_PENDING.has(key)) return MESH_PENDING.get(key);
  const read = fetcher || (typeof fetch === "function"
    ? (target) => fetch(
      `/film_auteur_studio/mesh?path=${encodeURIComponent(target)}`,
    ).then((response) => {
      if (!response.ok) {
        throw new Error(`the mesh could not be loaded (${response.status})`);
      }
      return response.arrayBuffer();
    })
    : null);
  if (!read) return null;
  const task = (async () => {
    try {
      return cacheBlockingMesh(key, parseBlockingGlb(await read(key)));
    } catch (error) {
      console.warn("[FilmAuteurStudio] mesh could not be read", error);
      return null;
    } finally {
      MESH_PENDING.delete(key);
    }
  })();
  MESH_PENDING.set(key, task);
  return task;
}

// One 360 capture, loaded once per path. The tab draws it on a sphere at the
// first camera key and the depth renderer samples the same file from disk, so
// one picture stands behind the shot in both. A file that cannot be read
// leaves the sky colour and changes no silhouette.
const BACKDROP_TEXTURES = new Map();
const BACKDROP_PENDING = new Map();

export function blockingBackdropTexture(path) {
  return BACKDROP_TEXTURES.get(String(path || "")) || null;
}

function configureBlockingBackdropTexture(THREE, texture) {
  if (!texture) return;
  texture.wrapS = THREE.RepeatWrapping;
  if (texture.repeat) texture.repeat.x = -1;
  if (texture.offset) texture.offset.x = 0.25;
  if (typeof texture.updateMatrix === "function") texture.updateMatrix();
}

export function loadBlockingBackdrop(THREE, path, urlFor = null) {
  const key = String(path || "");
  if (!key) return Promise.resolve(null);
  if (BACKDROP_TEXTURES.has(key)) return Promise.resolve(BACKDROP_TEXTURES.get(key));
  if (BACKDROP_PENDING.has(key)) return BACKDROP_PENDING.get(key);
  // Node has no DOM, so a test never loads a picture; the tab runs in a
  // browser and reads its own route.
  if (typeof document === "undefined") return Promise.resolve(null);
  const url = typeof urlFor === "function"
    ? urlFor(key)
    : `/film_auteur_studio/backdrop?path=${encodeURIComponent(key)}`;
  const task = new Promise((resolve) => {
    try {
      new THREE.TextureLoader().load(url, (texture) => {
        texture.colorSpace = THREE.SRGBColorSpace;
        // Match the Python equirectangular sampler: the image centre faces
        // -Z and the right half is +X. Three's inside sphere starts with its
        // centre at +Z and runs U backwards, so flip U and shift it by 0.25.
        configureBlockingBackdropTexture(THREE, texture);
        BACKDROP_TEXTURES.set(key, texture);
        THUMB_CACHE.clear();
        resolve(texture);
      }, undefined, () => {
        console.warn("[FilmAuteurStudio] 360 backdrop could not be read", key);
        resolve(null);
      });
    } catch (error) {
      console.warn("[FilmAuteurStudio] 360 backdrop could not be read", error);
      resolve(null);
    }
  }).finally(() => BACKDROP_PENDING.delete(key));
  BACKDROP_PENDING.set(key, task);
  return task;
}

// The sphere the capture is drawn on: far behind every set at the camera's
// first mark, drawn first and without depth so no actor can be hidden by it.
// The scene keeps its sky colour until the texture arrives.
export function buildBlockingBackdrop(THREE, scene, texture) {
  const backdrop = blockingBackdrop(scene?.env);
  if (!backdrop || !texture) return null;
  if (!blockingBackdropIsPack(backdrop)
      && !blockingCameraTravel(scene).lockedOff) return null;
  configureBlockingBackdropTexture(THREE, texture);
  const material = new THREE.MeshBasicMaterial({
    map: texture, side: THREE.BackSide, depthTest: false, depthWrite: false,
  });
  material.fog = false;
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(150, 48, 24), material);
  mesh.name = "Backdrop";
  mesh.renderOrder = -1;
  mesh.frustumCulled = false;
  const anchor = Array.isArray(scene?.keyframes?.[0]?.pos)
    ? scene.keyframes[0].pos : [0, 0, 0];
  mesh.position.set(
    Number(anchor[0]) || 0, Number(anchor[1]) || 0, Number(anchor[2]) || 0,
  );
  // The turn is the capture's own: the picture turns under a fixed lens
  // instead of the camera having to move around it. A level panorama also
  // tilts the sphere, matching the Python sampler's level field.
  mesh.rotation.y = backdrop.yaw;
  mesh.rotation.x = backdrop.level || 0;
  return { mesh, path: backdrop.image, texture };
}

// Every object is built from primitives inside its own unit box (width and
// depth centred on the mark, height from the floor), so `scale` still means
// the object's real size. The parts mirror nodes_previz.py's rasterizer: a
// person has legs, a torso, arms and a head; a car has a cabin and wheels; a
// table has a top and legs. A stand-in therefore reads as the thing it is, and
// the editor and the ControlNet depth pass agree on its silhouette.
function buildObjectMesh(THREE, object, index) {
  // A hero mesh is never drawn from its label: the file is the silhouette.
  const label = object.kind === "mesh" ? "" : objectLabel(object);
  const base = new THREE.Color(object.color);
  const materials = [];
  const materialFor = (color) => {
    const material = new THREE.MeshLambertMaterial({ color });
    materials.push(material);
    return material;
  };
  const main = materialFor(base);
  const dark = materialFor(base.clone().multiplyScalar(0.72));
  const light = materialFor(base.clone().multiplyScalar(1.12));
  const accent = materialFor(base.clone().multiplyScalar(0.86));
  const rubber = materialFor(new THREE.Color(0x1f2937));
  const glass = materialFor(new THREE.Color(0x0f172a));
  const paper = materialFor(new THREE.Color(0xddd6c4));
  const bark = materialFor(new THREE.Color(0x6b4423));
  const lamp = materialFor(new THREE.Color(0xfef3c7));
  const group = new THREE.Group();
  group.userData.index = index;
  group.userData.materials = materials;
  const [sx, sy, sz] = (Array.isArray(object.scale) && object.scale.length >= 3
    ? object.scale : [1, 1, 1]).map((value) => Math.max(0.05, Number(value) || 1));
  const add = (geometry, material, position, size, rotation) => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(...position);
    mesh.scale.set(...size);
    if (rotation) mesh.rotation.set(...rotation);
    mesh.userData.index = index;
    group.add(mesh);
  };
  const box = (position, size, material = main, rotation) =>
    add(new THREE.BoxGeometry(1, 1, 1), material, position, size, rotation);
  const cylinder = (position, radius, height, material = main) =>
    add(new THREE.CylinderGeometry(0.5, 0.5, 1, 12), material,
      position, [radius * 2, height, radius * 2]);
  const sphere = (position, diameter, material = main) =>
    add(new THREE.SphereGeometry(0.5, 14, 10), material, position,
      [diameter / sx, diameter / sy, diameter / sz]);
  const cone = (position, radius, height, material = main) =>
    add(new THREE.ConeGeometry(0.5, 1, 14), material,
      position, [radius * 2, height, radius * 2]);

  const rigPart = (name, shape, material) => {
    const geometry = shape === "sphere"
      ? new THREE.SphereGeometry(0.5, 14, 10)
      : new THREE.BoxGeometry(1, 1, 1);
    const mesh = new THREE.Mesh(geometry, material);
    mesh.userData.index = index;
    mesh.userData.rigPart = name;
    mesh.userData.rigShape = shape;
    group.add(mesh);
  };
  if (object.kind === "character") {
    // Jointed stand-in: torso, head and visor plus two-part arms and legs.
    // poseBlockingMesh places every part from the shared rig solver.
    rigPart("torso", "box", main);
    rigPart("neck", "box", accent);
    rigPart("head", "sphere", label === "Robot" ? light : main);
    rigPart("visor", "box", lamp);
    for (const labelSide of ["L", "R"]) {
      rigPart("arm" + labelSide + "_upper", "box", accent);
      rigPart("arm" + labelSide + "_fore", "box", accent);
      rigPart("thigh" + labelSide, "box", accent);
      rigPart("shin" + labelSide, "box", dark);
      rigPart("foot" + labelSide, "box", dark);
    }
  } else if (object.kind === "quadruped") {
    // Jointed four-leg stand-in with neck, head, snout and tail.
    rigPart("body", "box", main);
    rigPart("neck", "box", light);
    rigPart("head", "box", light);
    rigPart("snout", "box", main);
    rigPart("tail", "box", dark);
    for (const labelSide of ["L", "R"]) {
      rigPart("frontUpper" + labelSide, "box", dark);
      rigPart("frontLower" + labelSide, "box", dark);
      rigPart("frontFoot" + labelSide, "box", dark);
      rigPart("hindUpper" + labelSide, "box", dark);
      rigPart("hindLower" + labelSide, "box", dark);
      rigPart("hindFoot" + labelSide, "box", dark);
    }
  } else if (object.kind === "tree") {
    cylinder([0, 0.17, 0], 0.12, 0.34, bark);
    cone([0, 0.48, 0], 0.50, 0.52, main);
    cone([0, 0.73, 0], 0.34, 0.50, light);
  } else if (label === "Vehicle") {
    box([0, 0.38, 0], [1, 0.40, 1], main);
    box([0, 0.73, -0.06], [0.76, 0.34, 0.58], light);
    for (const dx of [-0.42, 0.42]) {
      for (const dz of [-0.30, 0.30]) {
        box([dx, 0.17, dz], [0.10, 0.32, 0.18], rubber);
      }
    }
    for (const side of [-1, 1]) {
      box([side * 0.30, 0.36, 0.50], [0.16, 0.10, 0.04], lamp);
    }
  } else if (label === "Table" || label === "Desk") {
    box([0, 0.95, 0], [1, 0.10, 1], main);
    for (const dx of [-0.40, 0.40]) {
      for (const dz of [-0.38, 0.38]) {
        box([dx, 0.45, dz], [0.08, 0.90, 0.08], dark);
      }
    }
  } else if (label === "Chair" || label === "Stool") {
    const seat = label === "Chair" ? 0.46 : 0.88;
    for (const dx of [-0.38, 0.38]) {
      for (const dz of [-0.38, 0.38]) {
        box([dx, seat * 0.5, dz], [0.09, seat, 0.09], dark);
      }
    }
    box([0, seat, 0], [1, 0.10, 1], main);
    if (label === "Chair") {
      box([0, (seat + 1) * 0.5, -0.42], [1, 1 - seat, 0.12], light);
    }
  } else if (label === "Counter") {
    box([0, 0.46, 0], [1, 0.92, 1], main);
    box([0, 0.95, 0], [1.04, 0.10, 1.06], light);
  } else if (label === "Bench") {
    box([0, 0.50, 0], [1, 0.12, 1], main);
    for (const dx of [-0.40, 0.40]) {
      box([dx, 0.25, 0], [0.08, 0.50, 0.12], dark);
    }
    box([0, 0.75, -0.42], [1, 0.50, 0.10], light);
  } else if (label === "Sofa") {
    box([0, 0.20, 0], [1, 0.40, 1], main);
    box([0, 0.42, 0.12], [0.82, 0.16, 0.70], light);
    box([0, 0.68, -0.40], [1, 0.64, 0.18], light);
    for (const side of [-1, 1]) {
      box([side * 0.44, 0.50, 0], [0.12, 0.46, 0.90], dark);
    }
  } else if (label === "Bed") {
    box([0, 0.14, 0], [1, 0.28, 1], main);
    box([0, 0.42, 0.04], [0.94, 0.28, 0.88], light);
    box([0, 0.52, -0.32], [0.60, 0.12, 0.22], paper);
    box([0, 0.55, -0.48], [1, 0.90, 0.08], dark);
  } else if (label === "Laptop") {
    box([0, 0.06, 0.10], [1, 0.12, 0.75], main);
    box([0, 0.58, -0.34], [1, 0.84, 0.10], light, [-0.24, 0, 0]);
    box([0, 0.58, -0.30], [0.86, 0.70, 0.03], glass, [-0.24, 0, 0]);
  } else if (label === "Book") {
    box([0, 0.25, 0], [1, 0.50, 1], dark);
    box([0, 0.55, 0], [0.94, 0.50, 0.94], paper);
    box([0, 0.85, 0], [1, 0.30, 1], light);
  } else if (label === "Cup") {
    cylinder([0, 0.43, 0], 0.46, 0.86, main);
    cylinder([0, 0.93, 0], 0.52, 0.14, light);
  } else if (label === "Vessel") {
    cylinder([0, 0.30, 0], 0.47, 0.60, main);
    cylinder([0, 0.70, 0], 0.33, 0.20, light);
    cylinder([0, 0.87, 0], 0.20, 0.14, main);
    cylinder([0, 0.97, 0], 0.24, 0.06, dark);
  } else if (label === "Plate") {
    cylinder([0, 0.15, 0], 0.46, 0.30, main);
    cylinder([0, 0.30, 0], 0.34, 0.10, light);
  } else if (label === "Screen") {
    box([0, 0.62, 0], [1, 0.76, 1], dark);
    box([0, 0.62, 0.55], [0.88, 0.64, 0.10], glass);
    box([0, 0.18, 0], [0.18, 0.36, 0.18], dark);
    box([0, 0.04, 0], [0.55, 0.08, 0.70], dark);
  } else if (label === "Fungus") {
    // A cluster of rounded caps on short stems: a fungus shelf reads as
    // growth, not as the furniture its name also mentions. The parts mirror
    // nodes_previz.py's depth pass.
    for (const [x, z, top, radius] of [
      [-0.30, 0.16, 0.34, 0.30],
      [0.26, -0.08, 0.48, 0.24],
      [0.02, 0.28, 0.62, 0.19],
    ]) {
      cylinder([x, top * 0.5, z], radius * 0.16, top, dark);
      // The cap has to take the object's own width scale: the depth pass
      // builds it at radius * sx, and a plain radius * 2 here reads smaller.
      // sphere() takes a world diameter, so the group's scale is not applied
      // to it a second time.
      sphere([x, top, z], radius * 2 * sx, main);
    }
  } else if (label === "Shelf") {
    for (const side of [-1, 1]) {
      box([side * 0.46, 0.50, 0], [0.08, 1, 1], dark);
    }
    for (const level of [0.08, 0.40, 0.72, 0.96]) {
      box([0, level, 0], [1, 0.06, 1], main);
    }
  } else if (label === "Crate") {
    box([0, 0.50, 0], [1, 1, 1], main);
    for (const level of [0.10, 0.90]) {
      box([0, level, 0], [1.02, 0.08, 1.02], dark);
    }
    box([0, 0.50, 0], [0.34, 0.08, 1.02], dark);
  } else if (label === "Bin") {
    cylinder([0, 0.45, 0], 0.46, 0.90, main);
    cylinder([0, 0.95, 0], 0.50, 0.10, light);
  } else if (label === "Bag") {
    box([0, 0.38, 0], [1, 0.76, 1], main);
    box([0, 0.86, 0], [0.12, 0.28, 0.12], dark);
    box([0, 0.96, 0], [0.34, 0.08, 0.12], dark);
  } else if (label === "Pillar_Lamp") {
    cylinder([0, 0.43, 0], 0.14, 0.86, dark);
    sphere([0, 0.90, 0], 0.20 * sy, light);
  } else if (label === "Bike") {
    for (const dz of [-0.36, 0.36]) {
      box([0, 0.31, dz], [0.16, 0.62, 0.10], rubber);
    }
    box([0, 0.60, 0], [0.18, 0.40, 0.70], main);
    box([0, 0.88, -0.12], [0.30, 0.12, 0.30], light);
  } else if (object.kind === "mesh") {
    const data = object.mesh ? blockingMeshData(object.mesh) : null;
    if (data) {
      // The points are already fitted into the unit box, and the prop is
      // shaded from the object's colour, so the tab and the depth pass show
      // one silhouette and one tone.
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute(
        "position", new THREE.BufferAttribute(data.positions, 3),
      );
      geometry.setIndex(new THREE.BufferAttribute(data.indices, 1));
      geometry.computeVertexNormals();
      add(geometry, main, [0, 0, 0], [1, 1, 1]);
    } else {
      // The file is still loading, or it cannot be read: the same plain box
      // the depth pass draws for an unreadable file.
      box([0, 0.5, 0], [1, 1, 1], main);
    }
  } else if (object.kind === "cylinder") {
    cylinder([0, 0.50, 0], 0.50, 1, main);
  } else if (object.kind === "dodeca") {
    add(new THREE.DodecahedronGeometry(0.5, 0), main, [0, 0.5, 0], [1, 1, 1], null);
  } else if (object.kind === "cone") {
    cone([0, 0.50, 0], 0.50, 1, main);
  } else {
    box([0, 0.50, 0], [1, 1, 1], main);
  }
  return group;
}

function disposeBlockingMesh(mesh) {
  mesh.traverse((node) => {
    if (node.isMesh) node.geometry.dispose();
  });
  for (const material of mesh.userData.materials || []) material.dispose();
}

// One source for the stage and the bin preview: the same world, lighting rig,
// ground, actor meshes and camera pose. A preview therefore cannot drift from
// what the editor draws.
function blockingCameraPose(keys, t) {
  return {
    pos: evalSpline(keys, t, "pos"),
    yaw: evalScalar(keys, t, "yaw", 0, true),
    pitch: evalScalar(keys, t, "pitch", -0.08),
    fov: evalScalar(keys, t, "fov", 45),
  };
}

function poseBlockingMesh(mesh, object, t) {
  const pose = objectAt(object, t);
  const [sx, sy, sz] = (Array.isArray(object.scale) && object.scale.length >= 3
    ? object.scale : [1, 1, 1]).map((value) => Math.max(0.05, Number(value) || 1));
  if (object.kind === "character" || object.kind === "quadruped") {
    const rig = blockingRigState(object, t, mesh.userData.index || 0);
    const transforms = new Map(
      rigPartTransforms(object.kind, rig.state).map((part) => [part.name, part]),
    );
    for (const part of mesh.children) {
      const name = part.userData?.rigPart;
      if (!name) continue;
      const transform = transforms.get(name);
      if (!transform) continue;
      part.visible = true;
      if (transform.shape === "sphere") {
        part.position.set(...transform.pos);
        part.rotation.set(0, 0, 0);
        const diameter = 0.15 * sy;
        part.scale.set(diameter / sx, diameter / sy, diameter / sz);
      } else {
        part.position.set(...transform.pos);
        part.rotation.set(Number(transform.rot) || 0, 0, 0);
        part.scale.set(...transform.size);
      }
    }
  } else {
    const shown = ["sit", "crouch", "kneel"].includes(pose.pose) ? pose.pose : "stand";
    for (const part of mesh.children) {
      if (part.userData?.pose) part.visible = part.userData.pose === shown;
    }
  }
  // Every part is built from y 0 up, so the group's origin is the stand-in's
  // feet: its mark is its floor contact, and a pitch turns the body around the
  // feet exactly as nodes_previz.py's rasterizer does. (The old centred
  // primitives needed a half-height offset; the detailed parts must not get
  // one or they float half their height above the floor.)
  mesh.position.set(pose.pos[0], pose.pos[1], pose.pos[2]);
  mesh.scale.set(sx, sy, sz);
  // Yaw first, then pitch, so the x ring tilts the actor the way the Python
  // previz renderer does. Pitch was stored before but never reached the mesh.
  mesh.rotation.order = "YXZ";
  mesh.rotation.y = -pose.yaw;
  mesh.rotation.x = pose.pitch;
}

function addBlockingMeshes(THREE, world, scene, meshes, t = 0) {
  scene.objects.forEach((object, index) => {
    const mesh = buildObjectMesh(THREE, object, index);
    poseBlockingMesh(mesh, object, t);
    // A hidden set piece is out of the lens (the shot camera and the bin
    // preview), but the editor shows it again in Top/Side so it stays editable.
    mesh.visible = !object.hidden;
    world.add(mesh);
    meshes.push({ mesh, object });
  });
}

// Every item in the scene can own keys: the camera plus every actor and prop,
// not just whichever one is selected. The Key track dropdown is built from
// this list, so a shot with five stand-ins lists all six tracks.
// A free name for a hand-added item: Actor_1, Actor_2, ... skips any name the
// scene already uses, so two additions never collide.
export function nextBlockingName(objects, base = "Actor") {
  const used = new Set(
    (Array.isArray(objects) ? objects : []).map((item) => String(item?.name || "")),
  );
  const stem = String(base || "Actor").replace(/_\d+$/, "") || "Actor";
  let index = 1;
  while (used.has(`${stem}_${index}`)) index += 1;
  return `${stem}_${index}`;
}

// Add one stand-in to a scene. The item is a plain character by default, on the
// floor and facing the camera; the inspector changes its kind, size and colour.
// A scene that already holds the maximum returns null and stays as it is.
export function addBlockingObject(scene, { pos = [0, 0, 0], yaw = 0, kind = "character" } = {}) {
  const objects = Array.isArray(scene?.objects) ? scene.objects : [];
  if (objects.length >= MAX_BLOCKING_OBJECTS) return null;
  const chosen = KIND_CHOICES.includes(kind) ? kind : "character";
  const entry = {
    name: nextBlockingName(objects),
    kind: chosen,
    pos: vec3(pos, [0, 0, 0]),
    yaw: round3(yaw),
    pitch: 0,
    scale: [...KIND_DEFAULT_SCALE[chosen]],
    color: DEFAULT_COLORS[chosen],
  };
  objects.push(entry);
  return entry;
}

export function blockingTrackOptions(scene) {
  const objects = Array.isArray(scene?.objects) ? scene.objects : [];
  return [
    { value: "camera", label: "Camera" },
    ...objects.map((item, index) => ({
      value: String(index),
      label: String(item?.name || `Object_${index + 1}`),
    })),
  ];
}

export function buildBlockingWorld(THREE, scene, t = 0, options = {}) {
  const world = new THREE.Scene();
  world.background = new THREE.Color(scene.env.skyColor);
  const hemi = new THREE.HemisphereLight(0xffffff, 0x1b2436, 1.05);
  const key = new THREE.DirectionalLight(0xffffff, 1.1);
  key.position.set(4, 9, 6);
  world.add(hemi, key);
  const grid = new THREE.GridHelper(36, 36, 0x334155, 0x1e293b);
  grid.position.y = 0.002;
  world.add(grid);
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(36, 36),
    new THREE.MeshLambertMaterial({
      color: scene.env.groundColor, transparent: true, opacity: 0.55,
    }),
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.001;
  world.add(ground);
  // The room the shot stands in: walls and a doorway from the shot's place.
  // The floor is the ground both renderers already draw, so the two never
  // fight over one plane.
  const room = blockingRoom(scene.env);
  const roomPanels = room ? blockingRoomPanels(room) : [];
  const roomMaterial = room
    ? new THREE.MeshLambertMaterial({ color: room.color }) : null;
  const roomGroup = new THREE.Group();
  roomGroup.name = "Room";
  for (const panel of roomPanels) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...panel.size), roomMaterial);
    mesh.position.set(...panel.pos);
    mesh.name = panel.name;
    roomGroup.add(mesh);
  }
  if (room) world.add(roomGroup);
  // A locked-off shot's 360 capture stands behind the set. The caller loads
  // the picture first; without one the sky colour shows through.
  const backdrop = buildBlockingBackdrop(
    THREE, scene, options.backdropTexture || null,
  );
  if (backdrop) world.add(backdrop.mesh);
  const meshes = [];
  addBlockingMeshes(THREE, world, scene, meshes, t);
  const camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.05, 400);
  const poseCamera = (target = camera, time = t) => {
    const pose = blockingCameraPose(scene.keyframes, time);
    target.position.set(pose.pos[0], pose.pos[1], pose.pos[2]);
    target.fov = pose.fov;
    target.updateProjectionMatrix();
    const cosPitch = Math.cos(pose.pitch);
    target.lookAt(
      pose.pos[0] - Math.sin(pose.yaw) * cosPitch,
      pose.pos[1] + Math.sin(pose.pitch),
      pose.pos[2] - Math.cos(pose.yaw) * cosPitch,
    );
    return pose;
  };
  poseCamera(camera, t);
  const dispose = () => {
    for (const entry of meshes) {
      world.remove(entry.mesh);
      disposeBlockingMesh(entry.mesh);
    }
    meshes.length = 0;
    world.remove(ground);
    ground.geometry.dispose();
    ground.material.dispose();
    if (room) {
      roomGroup.traverse((node) => {
        if (node.isMesh) node.geometry.dispose();
      });
      roomMaterial.dispose();
      world.remove(roomGroup);
    }
    if (backdrop) {
      // The texture is shared by path and stays cached; the sphere is this
      // world's own.
      world.remove(backdrop.mesh);
      backdrop.mesh.geometry.dispose();
      backdrop.mesh.material.dispose();
    }
    grid.geometry.dispose();
    grid.material.dispose();
    world.clear();
  };
  return {
    world, camera, hemi, key, grid, ground, room: roomGroup, roomPanels,
    backdrop: backdrop ? backdrop.mesh : null,
    backdropPath: backdrop ? backdrop.path : "",
    meshes, poseCamera, dispose,
  };
}

// One shared offscreen renderer draws every shot's bin preview: a browser
// limits live WebGL contexts, and the editor needs one of its own.
let THUMB_RENDERER = null;
let THUMB_ERROR = "";
const THUMB_CACHE = new Map();

function thumbnailRenderer(THREE, width, height) {
  if (THUMB_ERROR) throw new Error(THUMB_ERROR);
  if (!THUMB_RENDERER) {
    try {
      const canvas = document.createElement("canvas");
      const renderer = new THREE.WebGLRenderer({
        canvas, antialias: true, alpha: false, preserveDrawingBuffer: true,
      });
      renderer.setPixelRatio(1);
      THUMB_RENDERER = renderer;
    } catch (error) {
      THUMB_ERROR = "this browser could not start the preview renderer";
      throw new Error(THUMB_ERROR);
    }
  }
  THUMB_RENDERER.setSize(width, height, false);
  return THUMB_RENDERER;
}

// Frame 0 of one scene, drawn for the Blocking tab's shot bins. The image is a
// data URL, so a bin never depends on the project having rendered its previz
// frame file yet.
export async function renderBlockingThumbnail(scene, width = 320, height = 180) {
  const normalized = normalizeBlockingScene(scene);
  // A bin preview waits for the hero meshes it needs, so it never shows the
  // fallback box for a prop the stage already draws.
  await Promise.all(
    normalized.objects
      .filter((object) => object.kind === "mesh" && object.mesh)
      .map((object) => loadBlockingMesh(object.mesh)),
  );
  const w = Math.max(64, Math.round(Number(width) || 320));
  const h = Math.max(36, Math.round(Number(height) || 180));
  const key = `${w}x${h}|${JSON.stringify(normalized)}`;
  if (THUMB_CACHE.has(key)) return THUMB_CACHE.get(key);
  const THREE = await loadThree();
  // A locked-off bin preview draws the same 360 capture the stage does; a
  // picture that cannot be read leaves the sky colour behind the set.
  const backdrop = blockingBackdrop(normalized.env);
  const backdropTexture = backdrop && (blockingBackdropIsPack(backdrop)
    || blockingCameraTravel(normalized).lockedOff)
    ? await loadBlockingBackdrop(THREE, backdrop.image)
    : null;
  const renderer = thumbnailRenderer(THREE, w, h);
  const built = buildBlockingWorld(THREE, normalized, 0, { backdropTexture });
  built.camera.aspect = w / h;
  built.camera.updateProjectionMatrix();
  renderer.render(built.world, built.camera);
  const url = renderer.domElement.toDataURL("image/png");
  built.dispose();
  if (!/^data:image\//.test(url)) {
    throw new Error("the preview canvas returned no image");
  }
  if (THUMB_CACHE.size > 96) THUMB_CACHE.clear();
  THUMB_CACHE.set(key, url);
  return url;
}

export async function createBlockingEditor({
  host, scene, duration, description, onChange, onStatus, onReset,
  standIns = null, standInChoices = [], standInShapes = null, onStandIn = null,
  meshSource = null, backdropSource = null,
}) {
  const THREE = await loadThree();
  const initialScene = normalizeBlockingScene(scene);
  const shotDescription = String(description || "").trim();
  // The Assets tab's picks, keyed the way the project map is: folded and
  // single-spaced, without a leading article.
  const standInMap = standIns && typeof standIns === "object" ? standIns : {};
  const standInKey = (name) => String(name || "")
    .trim()
    .replace(/\s+/g, " ")
    .toLowerCase()
    .replace(/^(?:the|a|an)\s+/, "");
  const standInShape = (label) => (
    standInShapes && typeof standInShapes === "object"
      ? standInShapes[label] || null : null
  );
  const state = {
    scene: initialScene,
    t: 0,
    playing: false,
    selected: initialScene.objects.length ? 0 : -1,
    selectedItem: initialScene.objects.length ? "object" : "camera",
    track: "camera",
    undo: [],
    redo: [],
    // The key a click selected. While it is set, edits write to that key even
    // when a rounded pose sits a hair away from its time; moving the playhead
    // away clears it, so an edit at another time is its own new key.
    selectedKey: null,
    dragging: null,
    commitTimer: null,
    fade: 0,
  };
  const durationSec = Math.max(0.5, Number(duration) || 5);

  host.textContent = "";
  const rootEl = document.createElement("div");
  rootEl.className = "h3t-blocking";
  rootEl.innerHTML = `
    <div class="h3t-blocking-stage">
      <canvas></canvas>
      <div class="h3t-blocking-label" data-view="camera">Camera</div>
      <div class="h3t-blocking-label" data-view="top">Top</div>
      <div class="h3t-blocking-label" data-view="side">Side</div>
      <div class="h3t-blocking-duration"></div>
      <div class="h3t-blocking-stage-hint"></div>
    </div>
    <div class="h3t-blocking-transport">
      <button type="button" data-act="play">▶ Play</button>
      <button type="button" data-act="key">+ Key</button>
      <button type="button" data-act="drop-key">− Key</button>
      <span class="h3t-blocking-track"></span>
      <span class="h3t-blocking-time"></span>
      <span class="h3t-blocking-spacer"></span>
      <button type="button" data-act="reset" title="Restore this shot's setup to the state it was last generated in (undoable)">↺ Reset</button>
      <button type="button" data-act="undo" title="Undo (Ctrl/Cmd+Z)">↶</button>
      <button type="button" data-act="redo" title="Redo (Ctrl/Cmd+Shift+Z)">↷</button>
      <button type="button" data-act="export" title="Export this shot's blocking as JSON">⬇</button>
      <button type="button" data-act="import" title="Import a blocking JSON into this shot">⬆</button>
      <input type="file" accept=".json,application/json" hidden>
    </div>
    <div class="h3t-blocking-track-wrap"><div class="h3t-blocking-fill"></div><div class="h3t-blocking-keys"></div><div class="h3t-blocking-playhead"></div></div>
    <div class="h3t-blocking-inspector"></div>
  `;
  host.appendChild(rootEl);

  const canvas = rootEl.querySelector("canvas");
  const stage = rootEl.querySelector(".h3t-blocking-stage");
  const trackWrap = rootEl.querySelector(".h3t-blocking-track-wrap");
  const keysLayer = rootEl.querySelector(".h3t-blocking-keys");
  const playhead = rootEl.querySelector(".h3t-blocking-playhead");
  const fill = rootEl.querySelector(".h3t-blocking-fill");
  const timeLabel = rootEl.querySelector(".h3t-blocking-time");
  const trackLabel = rootEl.querySelector(".h3t-blocking-track");
  const durationLabel = rootEl.querySelector(".h3t-blocking-duration");
  const hint = rootEl.querySelector(".h3t-blocking-stage-hint");
  const inspector = rootEl.querySelector(".h3t-blocking-inspector");
  const fileInput = rootEl.querySelector('input[type="file"]');
  const buttons = Object.fromEntries(
    [...rootEl.querySelectorAll("[data-act]")].map((button) => [button.dataset.act, button]),
  );

  durationLabel.textContent = `${durationSec.toFixed(2)}s shot · duration locked`;
  hint.textContent = "Click to select; drag actors, the camera, or a gizmo handle in Top/Side";

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  const built = buildBlockingWorld(THREE, state.scene);
  const { world, camera, ground } = built;
  const topCamera = new THREE.OrthographicCamera(-12, 12, 12, -12, 0.1, 400);
  const sideCamera = new THREE.OrthographicCamera(-12, 12, 12, -12, 0.1, 400);
  const meshes = built.meshes;

  // Hero meshes load in the background: a prop draws its plain box until its
  // .glb arrives, then the stage rebuilds itself. One read per path.
  const pendingMeshes = new Set();
  async function requestMesh(path) {
    const key = String(path || "");
    if (!key || blockingMeshData(key) || pendingMeshes.has(key)) return;
    if (!meshSource || typeof meshSource.fetchBytes !== "function") return;
    pendingMeshes.add(key);
    try {
      await loadBlockingMesh(key, meshSource.fetchBytes);
      rebuildObjects();
      draw();
    } finally {
      pendingMeshes.delete(key);
    }
  }
  function requestSceneMeshes() {
    for (const object of state.scene.objects) {
      if (object.kind === "mesh" && object.mesh) requestMesh(object.mesh);
    }
  }

  // The shot camera is part of the scene, like the previz node: an amber body
  // and a short frustum in Top/Side that can be clicked and dragged. It is
  // hidden in the camera view itself, where it would sit on the lens.
  const cameraRig = new THREE.Group();
  cameraRig.userData.camera = true;
  const cameraBody = new THREE.Mesh(
    new THREE.BoxGeometry(0.5, 0.36, 0.7),
    new THREE.MeshBasicMaterial({ color: 0xf59e0b }),
  );
  cameraBody.userData.camera = true;
  const cameraLens = new THREE.Mesh(
    new THREE.ConeGeometry(0.16, 0.42, 4),
    new THREE.MeshBasicMaterial({ color: 0xfbbf24 }),
  );
  cameraLens.rotation.x = -Math.PI / 2;
  cameraLens.position.z = -0.52;
  cameraLens.userData.camera = true;
  const frustumPositions = new Float32Array(48);
  const frustumGeometry = new THREE.BufferGeometry();
  frustumGeometry.setAttribute("position", new THREE.BufferAttribute(frustumPositions, 3));
  const cameraFrustum = new THREE.LineSegments(
    frustumGeometry,
    new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.65 }),
  );
  cameraFrustum.position.z = -0.35;
  cameraRig.add(cameraBody, cameraLens, cameraFrustum);
  world.add(cameraRig);
  function updateCameraFrustum() {
    const depth = 2.4;
    const halfHeight = Math.tan(camera.fov * Math.PI / 360) * depth;
    const halfWidth = halfHeight * (camera.aspect || 16 / 9);
    const corners = [
      [-halfWidth, -halfHeight, -depth], [halfWidth, -halfHeight, -depth],
      [halfWidth, halfHeight, -depth], [-halfWidth, halfHeight, -depth],
    ];
    let offset = 0;
    for (const corner of corners) {
      frustumPositions.set([0, 0, 0, ...corner], offset);
      offset += 6;
    }
    for (let index = 0; index < 4; index += 1) {
      frustumPositions.set(
        [...corners[index], ...corners[(index + 1) % 4]], offset,
      );
      offset += 6;
    }
    frustumGeometry.attributes.position.needsUpdate = true;
    frustumGeometry.computeBoundingSphere();
  }

  // Gizmo handles for the selected actor or camera: three colour-coded move
  // axes and a pitch/yaw ring. Every handle is a group, which lets a view hide
  // the axis pointing at the viewer and lets the pick read mode + axis from one
  // place. The visible parts are thin; a wider invisible pick mesh sits under
  // each one so the handle is easy to grab.
  const gizmo = new THREE.Group();
  gizmo.name = "blocking-gizmo";
  const gizmoAxes = {};
  const gizmoRings = {};
  const gizmoGeometries = [];
  const gizmoMaterials = [];
  const axisDirs = {
    x: new THREE.Vector3(1, 0, 0),
    y: new THREE.Vector3(0, 1, 0),
    z: new THREE.Vector3(0, 0, 1),
  };
  const axisColors = { x: 0xef4444, y: 0x22c55e, z: 0x3b82f6 };
  const gizmoHitMaterial = new THREE.MeshBasicMaterial({ visible: false });
  gizmoMaterials.push(gizmoHitMaterial);
  const gizmoMaterial = (color, opacity = 1) => {
    const material = new THREE.MeshBasicMaterial({
      color, transparent: true, opacity, depthTest: false, depthWrite: false,
    });
    gizmoMaterials.push(material);
    return material;
  };
  const gizmoGeometry = (geometry) => {
    gizmoGeometries.push(geometry);
    return geometry;
  };
  const orientAxis = (mesh, axis, distance) => {
    if (axis === "x") {
      mesh.rotation.z = -Math.PI / 2;
      mesh.position.x = distance;
    } else if (axis === "z") {
      mesh.rotation.x = Math.PI / 2;
      mesh.position.z = distance;
    } else {
      mesh.position.y = distance;
    }
  };
  for (const axis of ["x", "y", "z"]) {
    const group = new THREE.Group();
    group.userData.gizmoMode = "translate";
    group.userData.gizmoAxis = axis;
    const material = gizmoMaterial(axisColors[axis]);
    const shaft = new THREE.Mesh(
      gizmoGeometry(new THREE.CylinderGeometry(0.032, 0.032, 1.25, 8)), material,
    );
    orientAxis(shaft, axis, 0.625);
    const tip = new THREE.Mesh(
      gizmoGeometry(new THREE.ConeGeometry(0.105, 0.28, 10)), material,
    );
    orientAxis(tip, axis, 1.38);
    const grab = new THREE.Mesh(
      gizmoGeometry(new THREE.CylinderGeometry(0.13, 0.13, 1.7, 6)),
      gizmoHitMaterial,
    );
    orientAxis(grab, axis, 0.85);
    group.add(shaft, tip, grab);
    gizmo.add(group);
    gizmoAxes[axis] = group;
  }
  const ringRadius = 1.45;
  for (const axis of ["x", "y"]) {
    const group = new THREE.Group();
    group.userData.gizmoMode = "rotate";
    group.userData.gizmoAxis = axis;
    const material = gizmoMaterial(axisColors[axis], 0.88);
    const ring = new THREE.Mesh(
      gizmoGeometry(new THREE.TorusGeometry(ringRadius, 0.03, 8, 64)), material,
    );
    const grab = new THREE.Mesh(
      gizmoGeometry(new THREE.TorusGeometry(ringRadius, 0.14, 5, 48)),
      gizmoHitMaterial,
    );
    if (axis === "y") {
      ring.rotation.x = Math.PI / 2;
      grab.rotation.x = Math.PI / 2;
    } else {
      ring.rotation.y = Math.PI / 2;
      grab.rotation.y = Math.PI / 2;
    }
    group.add(ring, grab);
    gizmo.add(group);
    gizmoRings[axis] = group;
  }
  const gizmoHub = new THREE.Mesh(
    gizmoGeometry(new THREE.SphereGeometry(0.085, 12, 8)),
    gizmoMaterial(0xf8fafc),
  );
  gizmo.add(gizmoHub);
  gizmo.visible = false;
  gizmo.userData.enabled = false;
  world.add(gizmo);

  // In the top view the green Y axis points at the lens; in the side view the
  // red X axis does. Hide only that handle. One rotation ring faces each view:
  // green yaw in Top, red pitch in Side.
  function configureGizmoView(name) {
    if (name === "camera" || gizmo.userData.enabled === false) {
      gizmo.visible = false;
      return;
    }
    gizmo.visible = true;
    const hiddenAxis = name === "top" ? "y" : "x";
    for (const [axis, group] of Object.entries(gizmoAxes)) {
      group.visible = axis !== hiddenAxis;
    }
    const ringAxis = name === "top" ? "y" : "x";
    for (const [axis, group] of Object.entries(gizmoRings)) {
      group.visible = axis === ringAxis;
    }
  }

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const planes = {
    top: new THREE.Plane(new THREE.Vector3(0, 1, 0), 0),
    side: new THREE.Plane(new THREE.Vector3(1, 0, 0), 0),
    camera: new THREE.Plane(new THREE.Vector3(0, 0, 1), 0),
  };

  function sceneJson() {
    return JSON.parse(JSON.stringify(state.scene));
  }

  // A camera-only shot has no object track to select. Keep the camera as the
  // active track instead of leaving a stale index into an empty object list.
  function clampSelection() {
    const count = state.scene.objects.length;
    if (!count) {
      state.selected = -1;
      state.selectedItem = "camera";
      state.track = "camera";
      return;
    }
    state.selected = clamp(Number(state.selected) || 0, 0, count - 1);
  }

  function selectDefaultObject(index = 0) {
    clampSelection();
    if (!state.scene.objects.length) return;
    state.selected = clamp(Number(index) || 0, 0, state.scene.objects.length - 1);
    state.selectedItem = "object";
  }

  // One history step per real change, never one per click. Undo keeps the
  // scene before a change and Redo the scene after it, so both put back a
  // whole setup: camera keys, actors, the room and the backdrop.
  function refreshHistoryButtons() {
    if (!buttons.undo || !buttons.redo) return;
    buttons.undo.disabled = !state.undo.length;
    buttons.redo.disabled = !state.redo.length;
    buttons.undo.title = state.undo.length
      ? `Undo (Ctrl/Cmd+Z) · ${state.undo.length} step${state.undo.length === 1 ? "" : "s"}`
      : "Nothing to undo";
    buttons.redo.title = state.redo.length
      ? `Redo (Ctrl/Cmd+Shift+Z) · ${state.redo.length} step${state.redo.length === 1 ? "" : "s"}`
      : "Nothing to redo";
  }

  function snapshot() {
    const text = JSON.stringify(state.scene);
    // A repeated snapshot adds nothing and must not clear Redo.
    if (state.undo[state.undo.length - 1] === text) return text;
    state.undo.push(text);
    if (state.undo.length > 60) state.undo.shift();
    state.redo.length = 0;
    refreshHistoryButtons();
    return text;
  }

  // A drag takes one history step, on its first real move. A click that only
  // selects something therefore leaves Undo and Redo as they were.
  function noteDragPoint() {
    const drag = state.dragging;
    if (!drag || drag.historyTaken) return;
    drag.historyTaken = true;
    drag.history = JSON.stringify(state.scene);
    drag.redo = [...state.redo];
    snapshot();
  }

  function restore(text) {
    if (!text) return;
    state.scene = normalizeBlockingScene(JSON.parse(text));
    state.selectedKey = null;
    clampSelection();
    rebuildObjects();
    refreshInspector();
    drawKeys();
    commit();
    refreshHistoryButtons();
  }

  function undo() {
    const text = state.undo.pop();
    if (!text) return;
    state.redo.push(JSON.stringify(state.scene));
    restore(text);
    setStatus("Undone; the whole setup is back to its previous state.");
  }

  function redo() {
    const text = state.redo.pop();
    if (!text) return;
    state.undo.push(JSON.stringify(state.scene));
    restore(text);
    setStatus("Redone.");
  }

  function commit(options = {}) {
    const restored = Boolean(options.restored);
    paintBackdropNote();
    if (state.commitTimer) clearTimeout(state.commitTimer);
    state.commitTimer = setTimeout(() => {
      state.commitTimer = null;
      onChange?.(sceneJson(), { restored });
    }, 220);
  }

  function setStatus(text) {
    onStatus?.(text);
  }

  function rebuildObjects() {
    for (const entry of meshes) {
      world.remove(entry.mesh);
      disposeBlockingMesh(entry.mesh);
    }
    meshes.length = 0;
    world.background.set(state.scene.env.skyColor);
    ground.material.color.set(state.scene.env.groundColor);
    addBlockingMeshes(THREE, world, state.scene, meshes, state.t);
    refreshBackdrop();
    requestSceneMeshes();
  }

  // The 360 capture is optional and its sphere is rebuilt whenever the scene
  // changes, so a removed picture, a new turn or a camera that starts moving
  // takes effect at once. A camera past the locked-off limit keeps the
  // picture in the scene and simply does not draw it.
  function removeBackdrop() {
    if (!built.backdrop) return;
    world.remove(built.backdrop);
    built.backdrop.geometry.dispose();
    built.backdrop.material.dispose();
    built.backdrop = null;
  }

  const backdropPending = new Set();
  async function requestBackdrop() {
    const backdrop = blockingBackdrop(state.scene.env);
    if (!backdrop || backdropPending.has(backdrop.image)) return;
    if (blockingBackdropTexture(backdrop.image)) return;
    if (!backdropSource || typeof backdropSource.url !== "function") return;
    backdropPending.add(backdrop.image);
    try {
      await loadBlockingBackdrop(THREE, backdrop.image, backdropSource.url);
      if (!rootEl.isConnected) return;
      refreshBackdrop();
      draw();
    } finally {
      backdropPending.delete(backdrop.image);
    }
  }

  function refreshBackdrop() {
    removeBackdrop();
    const backdrop = blockingBackdrop(state.scene.env);
    if (!backdrop) return;
    const texture = blockingBackdropTexture(backdrop.image);
    const next = buildBlockingBackdrop(THREE, state.scene, texture);
    if (next) {
      built.backdrop = next.mesh;
      world.add(next.mesh);
    }
    void requestBackdrop();
  }

  // The note reads the camera's current travel, so it changes as soon as a
  // key edit moves the lens past the locked-off limit and back.
  let backdropNoteEl = null;
  function backdropNoteText() {
    const backdrop = blockingBackdrop(state.scene.env);
    const travel = blockingCameraTravel(state.scene);
    if (!backdrop) {
      return `Locked-off only: the lens may travel ${BACKDROP_MAX_TRAVEL} m and turn ${BACKDROP_MAX_TURN_DEG}° from its first key.`;
    }
    if (blockingBackdropIsPack(backdrop)) {
      return `Drawn behind the set: this environment pack follows the camera (${travel.travel.toFixed(2)} m travel, ${travel.turn.toFixed(1)}° turn).`;
    }
    if (!travel.lockedOff) {
      return `Not drawn: this camera travels ${travel.travel.toFixed(2)} m and turns ${travel.turn.toFixed(1)}°, past the ${BACKDROP_MAX_TRAVEL} m and ${BACKDROP_MAX_TURN_DEG}° limit.`;
    }
    return `Drawn behind the set: this camera travels ${travel.travel.toFixed(2)} m and turns ${travel.turn.toFixed(1)}° (limit ${BACKDROP_MAX_TRAVEL} m and ${BACKDROP_MAX_TURN_DEG}°).`;
  }

  function paintBackdropNote() {
    if (backdropNoteEl) backdropNoteEl.textContent = backdropNoteText();
  }

  function refreshMeshes() {
    const t = state.t;
    for (const entry of meshes) {
      poseBlockingMesh(entry.mesh, entry.object, t);
      const selected = state.selectedItem === "object"
        && entry.mesh.userData.index === state.selected;
      for (const material of entry.mesh.userData.materials || []) {
        material.emissive?.set(selected ? 0x1d4ed8 : 0x000000);
        material.emissiveIntensity = 0.55;
      }
    }
    const cameraSelected = state.selectedItem === "camera";
    cameraBody.material.color.set(cameraSelected ? 0xfbbf24 : 0xf59e0b);
    cameraLens.material.color.set(cameraSelected ? 0xfde68a : 0xfbbf24);
  }

  function cameraState() {
    return blockingCameraPose(state.scene.keyframes, state.t);
  }

  function selectedPose() {
    if (state.selectedItem === "camera") {
      const pose = cameraState();
      return {
        kind: "camera", pos: [...pose.pos], yaw: pose.yaw, pitch: pose.pitch,
        fov: pose.fov,
      };
    }
    const object = state.scene.objects[state.selected];
    if (!object) return null;
    const pose = objectAt(object, state.t);
    return {
      kind: "object", object, pos: [...pose.pos],
      yaw: pose.yaw, pitch: pose.pitch, fov: null,
    };
  }

  // The gizmo sits at the actor's middle (the mesh is posed from its feet) and
  // at the camera body's own position.
  function gizmoPoint(target) {
    if (target.kind === "camera") return target.pos;
    const height = Number(target.object.scale?.[1]) || 1;
    return [target.pos[0], target.pos[1] + height * 0.5, target.pos[2]];
  }

  function refreshGizmo() {
    const target = selectedPose();
    if (!target) {
      gizmo.visible = false;
      gizmo.userData.enabled = false;
      return;
    }
    gizmo.userData.enabled = true;
    gizmo.position.set(...gizmoPoint(target));
  }

  function writeObjectPose(object, pos, yaw, pitch, key) {
    const nextPos = pos.map(round3);
    if (key) {
      key.pos = [...nextPos];
      key.yaw = round3(yaw);
      key.pitch = round3(pitch);
      if (Number(key.time) <= 0.0001) {
        object.pos = [...nextPos];
        object.yaw = round3(yaw);
        object.pitch = round3(pitch);
      }
      return;
    }
    object.pos = [...nextPos];
    object.yaw = round3(yaw);
    object.pitch = round3(pitch);
  }

  // A move on an animated actor writes the key under the playhead; when there
  // is no key close enough, one is inserted once at the drag's start instead of
  // moving the first key in the path.
  function objectKeyForDrag(target) {
    if (target.kind !== "object") return null;
    const object = target.object;
    if (!Array.isArray(object.path) || !object.path.length) return null;
    const chosen = selectedKeyOf(object.path);
    if (chosen) return chosen;
    let index = nearestKey(object.path.map((key) => key.time), state.t);
    if (index < 0) {
      const entry = {
        time: round3(state.t), pos: [...target.pos],
        yaw: round3(target.yaw), pitch: round3(target.pitch),
      };
      object.path.push(entry);
      object.path.sort((a, b) => Number(a.time) - Number(b.time));
      index = object.path.indexOf(entry);
    }
    return object.path[index];
  }

  // The key a click selected, when it still belongs to the track being
  // edited. A selected key takes every edit made while it is selected.
  function selectedKeyOf(keys) {
    return state.selectedKey && keys.includes(state.selectedKey)
      ? state.selectedKey : null;
  }

  function activeKeySelection() {
    return selectedKeyOf(activeKeys());
  }

  function writeCameraPose(next) {
    const keys = state.scene.keyframes;
    const entry = {
      time: round3(state.t),
      pos: next.pos.map(round3),
      yaw: round3(next.yaw),
      pitch: round3(next.pitch),
      fov: round3(next.fov),
    };
    const chosen = selectedKeyOf(keys);
    if (chosen) {
      // The camera was clicked as a key: the edit belongs to it, not to the
      // key nearest a playhead that may have been rounded onto it.
      const time = chosen.time;
      Object.assign(chosen, entry);
      chosen.time = time;
      return;
    }
    const index = nearestKey(keys.map((key) => key.time), state.t);
    if (index >= 0) keys[index] = entry;
    else {
      keys.push(entry);
      keys.sort((a, b) => a.time - b.time);
    }
  }

  function moveCamera(view, ray) {
    noteDragPoint();
    const pose = cameraState();
    const pos = [...pose.pos];
    if (view === "top") {
      planes.top.constant = -pos[1];
      const hit = new THREE.Vector3();
      if (!ray.intersectPlane(planes.top, hit)) return;
      pos[0] = round3(hit.x);
      pos[2] = round3(hit.z);
    } else {
      planes.side.constant = -pos[0];
      const hit = new THREE.Vector3();
      if (!ray.intersectPlane(planes.side, hit)) return;
      pos[1] = round3(Math.max(0.2, hit.y));
      pos[2] = round3(hit.z);
    }
    writeCameraPose({ ...pose, pos });
    placeCameras();
    refreshInspector();
    commit();
  }

  function placeCameras() {
    built.poseCamera(camera, state.t);
    cameraRig.position.copy(camera.position);
    cameraRig.quaternion.copy(camera.quaternion);
    // Every view is fitted to the box it is drawn in. A viewport that is twice
    // as wide as it is tall shows twice as much set; the picture itself is
    // never stretched to fill the box.
    const views = viewports();
    const aspectOf = (view) => Math.max(0.2, view.w / Math.max(1, view.h));
    const cameraAspect = aspectOf(views.camera);
    if (Math.abs(camera.aspect - cameraAspect) > 1e-4) {
      camera.aspect = cameraAspect;
      camera.updateProjectionMatrix();
    }
    updateCameraFrustum();
    const primary = state.scene.objects[state.selected] || state.scene.objects[0];
    const target = primary ? objectAt(primary, state.t).pos : [0, 0, 0];
    // The ortho views keep a fixed nine-unit half-height, so a tall actor is
    // the same size in both, and widen left/right by the viewport's aspect.
    const span = 9;
    const fitOrtho = (ortho, view) => {
      const halfWidth = span * aspectOf(view);
      if (Math.abs(ortho.right - halfWidth) < 1e-4
          && Math.abs(ortho.top - span) < 1e-4) return;
      ortho.left = -halfWidth;
      ortho.right = halfWidth;
      ortho.top = span;
      ortho.bottom = -span;
      ortho.updateProjectionMatrix();
    };
    topCamera.position.set(target[0], 22, target[2]);
    topCamera.up.set(0, 0, -1);
    topCamera.lookAt(target[0], 0, target[2]);
    fitOrtho(topCamera, views.top);
    sideCamera.position.set(target[0] + 22, target[1] + 1.2, target[2]);
    sideCamera.up.set(0, 1, 0);
    sideCamera.lookAt(target[0], target[1] + 1.2, target[2]);
    fitOrtho(sideCamera, views.side);
  }

  function viewports() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const split = Math.round(width * 0.58);
    return {
      camera: { x: 0, y: 0, w: split, h: height },
      top: { x: split, y: Math.round(height * 0.5), w: width - split, h: height - Math.round(height * 0.5) },
      side: { x: split, y: 0, w: width - split, h: Math.round(height * 0.5) },
    };
  }

  function resize() {
    const width = Math.max(1, stage.clientWidth);
    const height = Math.max(1, stage.clientHeight);
    renderer.setSize(width, height, false);
    // placeCameras reads the new box and refits every view to it.
    placeCameras();
  }

  function draw() {
    if (!host.isConnected || !rootEl.offsetParent) return;
    refreshMeshes();
    placeCameras();
    refreshGizmo();
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    const views = viewports();
    renderer.setScissorTest(true);
    renderer.setClearColor(state.scene.env.skyColor, 1);
    for (const [name, view] of Object.entries(views)) {
      if (view.w < 2 || view.h < 2) continue;
      cameraRig.visible = name !== "camera";
      // The room is a set, not a tool: the ortho views look through it, or
      // its near wall would hide the stage they are there to edit.
      if (built.room) built.room.visible = name === "camera";
      // The 360 capture is the shot's background, never a wall of the edit
      // view: it would cover the actors from every angle but the lens. It is
      // drawn only while the camera stays inside the locked-off limit.
      if (built.backdrop) {
        const backdrop = blockingBackdrop(state.scene.env);
        built.backdrop.visible = name === "camera"
          && (blockingBackdropIsPack(backdrop)
              || blockingCameraTravel(state.scene).lockedOff);
      }
      for (const entry of meshes) {
        entry.mesh.visible = name !== "camera" || !entry.object.hidden;
      }
      configureGizmoView(name);
      renderer.setViewport(view.x, view.y, view.w, view.h);
      renderer.setScissor(view.x, view.y, view.w, view.h);
      renderer.render(world, name === "camera" ? camera : name === "top" ? topCamera : sideCamera);
    }
  }

  function activeKeys() {
    return state.track === "camera"
      ? state.scene.keyframes
      : (state.scene.objects[state.selected]?.path || []);
  }

  function paintPlayhead() {
    playhead.style.left = `${clamp(state.t, 0, 1) * 100}%`;
    fill.style.width = `${clamp(state.t, 0, 1) * 100}%`;
    timeLabel.textContent = `${(state.t * durationSec).toFixed(2)}s / ${durationSec.toFixed(2)}s`;
  }

  // Moving the playhead off the selected key ends the selection: an edit made
  // there belongs to the time it stands at, not to the key left behind.
  function setPlayhead(next) {
    state.t = clamp(Number(next) || 0, 0, 1);
    if (state.selectedKey
        && Math.abs(state.t - Number(state.selectedKey.time)) > 0.0005) {
      state.selectedKey = null;
      hint.textContent = "Click to select; drag actors, the camera, or a gizmo handle in Top/Side";
    }
    drawKeys();
  }

  function drawKeys() {
    const active = activeKeys();
    // A key can leave the active track (a deleted actor, a switch of track,
    // an undo), and a stale selection must not take the next edit.
    if (state.selectedKey && !active.includes(state.selectedKey)) {
      state.selectedKey = null;
    }
    const ordered = sortKeys(active);
    keysLayer.textContent = "";
    for (const [index, key] of ordered.entries()) {
      const marker = document.createElement("span");
      marker.className = "h3t-blocking-key";
      marker.style.left = `${clamp(key.time, 0, 1) * 100}%`;
      const bounds = blockingKeyDrag(active, key);
      marker.dataset.time = String(key.time);
      marker.dataset.index = String(index);
      marker.dataset.locked = bounds?.locked ? "1" : "0";
      marker.dataset.selected = key === state.selectedKey ? "1" : "0";
      marker.title = bounds?.locked
        ? `${(key.time * durationSec).toFixed(2)}s · drag inward to leave a hold at the shot's ${index === 0 ? "start" : "end"}`
        : `${(key.time * durationSec).toFixed(2)}s · drag to retime this key`;
      // Keep the plain key object so a drag survives the markers being rebuilt.
      marker._blockingKey = key;
      keysLayer.appendChild(marker);
    }
    paintPlayhead();
    trackLabel.textContent = state.track === "camera"
      ? "Track: Camera"
      : `Track: ${state.scene.objects[state.selected]?.name || "object"}`;
    buttons.play.textContent = state.playing ? "❚❚ Pause" : "▶ Play";
  }

  function nearestKey(times, t) {
    let best = -1;
    let distance = Infinity;
    times.forEach((time, index) => {
      const gap = Math.abs(time - t);
      if (gap < distance) { distance = gap; best = index; }
    });
    return distance <= 0.05 ? best : -1;
  }

  function addKey() {
    snapshot();
    if (state.track === "camera") {
      const keys = state.scene.keyframes;
      const times = keys.map((key) => key.time);
      const existing = nearestKey(times, state.t);
      const pose = cameraState();
      const entry = {
        time: round3(state.t), pos: pose.pos.map(round3),
        yaw: round3(pose.yaw), pitch: round3(pose.pitch), fov: round3(pose.fov),
      };
      if (existing >= 0) keys[existing] = entry;
      else keys.push(entry);
      keys.sort((a, b) => a.time - b.time);
      state.selectedKey = entry;
    } else {
      const object = state.scene.objects[state.selected];
      if (!object) return;
      const path = Array.isArray(object.path) ? object.path : [{
        time: 0, pos: [...object.pos], yaw: object.yaw || 0,
        pitch: object.pitch || 0, pose: object.pose || "stand",
      }];
      const times = path.map((waypoint) => waypoint.time);
      const existing = nearestKey(times, state.t);
      // A new key between two keys stores the pose the actor is showing at
      // the playhead, not the first key's mark.
      const poseNow = Array.isArray(object.path) && object.path.length >= 2
        ? objectAt(object, state.t)
        : objectAt({ ...object, path: undefined }, state.t);
      const entry = {
        time: round3(state.t), pos: poseNow.pos.map(round3),
        yaw: round3(poseNow.yaw), pitch: round3(poseNow.pitch),
        // A key added at the playhead keeps the pose the body is showing, so
        // keying a seated actor does not stand it back up.
        pose: poseNow.pose || "stand",
      };
      if (existing >= 0) path[existing] = entry;
      else path.push(entry);
      path.sort((a, b) => a.time - b.time);
      path[0].time = 0;
      path[path.length - 1].time = 1;
      if (path.length < 2) {
        path.push({ ...entry, time: 1 });
        path[0].time = 0;
      }
      object.path = path;
      object.pos = [...path[0].pos];
      state.selectedKey = entry;
    }
    drawKeys();
    refreshInspector();
    commit();
  }

  function addObject() {
    if (state.scene.objects.length >= MAX_BLOCKING_OBJECTS) {
      setStatus(`This shot already holds ${MAX_BLOCKING_OBJECTS} items.`);
      return;
    }
    const pose = cameraState();
    // Three metres ahead of the lens along the camera's own aim, on the floor,
    // turned to face the camera. The inspector moves it from there.
    snapshot();
    const entry = addBlockingObject(state.scene, {
      pos: [
        pose.pos[0] - Math.sin(pose.yaw) * 3,
        0,
        pose.pos[2] - Math.cos(pose.yaw) * 3,
      ],
      yaw: pose.yaw + Math.PI,
    });
    if (!entry) {
      state.undo.pop();
      return;
    }
    state.selected = state.scene.objects.length - 1;
    state.selectedItem = "object";
    state.track = "object";
    rebuildObjects();
    refreshInspector();
    drawKeys();
    refreshGizmo();
    commit();
    setStatus(`Added ${entry.name}; change its kind in the inspector or drag it in Top/Side.`);
  }

  async function resetSetup() {
    if (typeof onReset !== "function" || buttons.reset.disabled) return;
    buttons.reset.disabled = true;
    try {
      setStatus("Rebuilding this shot's setup from its text…");
      const next = await onReset();
      // The editor may have been closed while the route was rebuilding.
      if (!rootEl.isConnected) return;
      if (!next) {
        setStatus("This shot has no generated setup to restore.");
        return;
      }
      const restored = normalizeBlockingScene(next);
      // An untouched shot is already at its generated setup: Reset says so
      // instead of adding an empty Undo step.
      if (JSON.stringify(restored) === JSON.stringify(state.scene)) {
        setStatus("This shot is already at its generated setup.");
        return;
      }
      snapshot();
      state.scene = restored;
      state.selectedKey = null;
      selectDefaultObject(0);
      state.t = 0;
      rebuildObjects();
      refreshInspector();
      drawKeys();
      commit({ restored: true });
      setStatus("Setup restored to its generated state; Undo brings your staging back.");
    } catch (error) {
      setStatus(`Reset failed: ${error?.message || error}`);
      console.warn("[FilmAuteurStudio] blocking reset failed", error);
    } finally {
      buttons.reset.disabled = false;
    }
  }

  function dropKey() {
    if (state.track === "camera") {
      const keys = state.scene.keyframes;
      if (keys.length <= 2) return;
      const chosen = selectedKeyOf(keys);
      const index = chosen ? keys.indexOf(chosen) : nearestKey(
        keys.map((key) => key.time), state.t,
      );
      if (index < 0 || index === 0 || index === keys.length - 1) return;
      snapshot();
      keys.splice(index, 1);
      state.selectedKey = null;
    } else {
      const object = state.scene.objects[state.selected];
      if (!object || !Array.isArray(object.path) || object.path.length <= 2) return;
      const chosen = selectedKeyOf(object.path);
      const index = chosen ? object.path.indexOf(chosen) : nearestKey(
        object.path.map((key) => key.time), state.t,
      );
      if (index <= 0 || index === object.path.length - 1) return;
      snapshot();
      object.path.splice(index, 1);
      state.selectedKey = null;
    }
    drawKeys();
    refreshInspector();
    commit();
  }

  function refreshInspector() {
    inspector.textContent = "";
    const object = state.scene.objects[state.selected];

    // The shot's text is reference only: it goes below every control so the
    // camera and item fields stay first, and it cannot be edited here.
    const appendShotDescription = () => {
      if (!shotDescription) return;
      const block = document.createElement("div");
      block.className = "h3t-blocking-description";
      const label = document.createElement("b");
      label.textContent = "Shot description";
      const body = document.createElement("p");
      body.textContent = shotDescription;
      block.append(label, body);
      inspector.appendChild(block);
    };

    const pose = cameraState();
    const camRow = document.createElement("div");
    camRow.className = "h3t-blocking-row";
    const camLabel = document.createElement("b");
    camLabel.textContent = "Camera";
    camRow.appendChild(camLabel);
    // The camera is staged like an actor: its position, aim and FOV write the
    // same keyframes the track above keyframes.
    const addField = (label, value, step, handler) => {
      const wrap = document.createElement("label");
      wrap.className = "h3t-blocking-field";
      wrap.textContent = label;
      const input = document.createElement("input");
      input.type = "number";
      input.step = String(step);
      input.value = String(value);
      input.addEventListener("change", () => {
        snapshot();
        const next = cameraState();
        handler(next, Number(input.value));
        writeCameraPose(next);
        placeCameras();
        drawKeys();
        commit();
      });
      wrap.appendChild(input);
      camRow.appendChild(wrap);
      return input;
    };
    ["X", "Y", "Z"].forEach((label, axis) => {
      addField(label, round3(pose.pos[axis]), 0.1, (next, value) => {
        next.pos[axis] = round3(Number(value) || 0);
      });
    });
    addField("Yaw°", Math.round(pose.yaw * 180 / Math.PI), 5, (next, value) => {
      next.yaw = round3((Number(value) || 0) * Math.PI / 180);
    });
    addField("Pitch°", Math.round(pose.pitch * 180 / Math.PI), 5, (next, value) => {
      next.pitch = round3(clamp((Number(value) || 0) * Math.PI / 180, -1.45, 1.45));
    });
    const fovInput =     addField("FOV", Math.round(pose.fov), 1, (next, value) => {
      next.fov = round3(clamp(Number(value) || 45, 18, 90));
    });
    fovInput.min = "18";
    fovInput.max = "90";
    const camHint = document.createElement("span");
    camHint.className = "h3t-blocking-note";
    camHint.textContent = "Drag the rig in Top/Side; keys go on the Camera track";
    camRow.appendChild(camHint);
    inspector.appendChild(camRow);

    // A 360 capture can stand behind this shot as an optional backdrop, but a
    // still picture cannot follow a moving lens: the camera may travel 0.5 m
    // and turn 5 degrees from its first key. The row states that limit, the
    // shot's own numbers and whether the picture is drawn right now.
    const backdrop = blockingBackdrop(state.scene.env);
    const backdropRow = document.createElement("div");
    backdropRow.className = "h3t-blocking-row h3t-blocking-backdrop";
    const backdropLabel = document.createElement("b");
    backdropLabel.textContent = "360 backdrop";
    backdropRow.appendChild(backdropLabel);
    if (backdrop) {
      const name = document.createElement("span");
      name.className = "h3t-blocking-prop";
      name.textContent = backdrop.image.split(/[\\/]/).pop() || "360 capture";
      name.title = backdrop.image;
      backdropRow.appendChild(name);
      const yawWrap = document.createElement("label");
      yawWrap.className = "h3t-blocking-field";
      yawWrap.textContent = "Yaw°";
      const yawInput = document.createElement("input");
      yawInput.type = "number";
      yawInput.step = "5";
      yawInput.value = String(Math.round((backdrop.yaw || 0) * 180 / Math.PI));
      yawInput.addEventListener("change", () => {
        snapshot();
        state.scene.env.backdrop = {
          image: backdrop.image,
          yaw: round3(clamp(
            (Number(yawInput.value) || 0) * Math.PI / 180,
            -Math.PI * 2, Math.PI * 2,
          )),
        };
        refreshBackdrop();
        draw();
        commit();
      });
      yawWrap.appendChild(yawInput);
      backdropRow.appendChild(yawWrap);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "h3t-blocking-del";
      remove.textContent = "Remove";
      remove.title = "Stop drawing the 360 capture behind this shot";
      remove.addEventListener("click", () => {
        snapshot();
        delete state.scene.env.backdrop;
        refreshBackdrop();
        refreshInspector();
        draw();
        commit();
      });
      backdropRow.appendChild(remove);
    } else {
      const pick = document.createElement("button");
      pick.type = "button";
      pick.className = "h3t-blocking-mesh-import";
      pick.textContent = "Import 360…";
      pick.title = "Copy a 360 capture into this project and stand it behind this shot";
      pick.disabled = !(backdropSource && typeof backdropSource.importFile === "function");
      pick.addEventListener("click", async () => {
        if (!backdropSource || typeof backdropSource.importFile !== "function") {
          setStatus("Importing a 360 capture needs this project saved to a folder.");
          return;
        }
        pick.disabled = true;
        setStatus("Importing the 360 capture…");
        try {
          const path = await backdropSource.importFile();
          if (!path) {
            setStatus("No 360 capture was imported.");
            return;
          }
          snapshot();
          state.scene.env.backdrop = {
            image: String(path).slice(0, 1024), yaw: 0,
          };
          await requestBackdrop();
          refreshInspector();
          draw();
          commit();
          setStatus("360 capture imported; it is drawn while this shot stays locked off.");
        } catch (error) {
          setStatus(`Could not import the 360 capture: ${error?.message || error}`);
        } finally {
          pick.disabled = false;
        }
      });
      backdropRow.appendChild(pick);
    }
    const backdropNote = document.createElement("span");
    backdropNote.className = "h3t-blocking-note";
    backdropNote.textContent = backdropNoteText();
    backdropNoteEl = backdropNote;
    backdropRow.appendChild(backdropNote);
    inspector.appendChild(backdropRow);

    // Adding is always offered, even to an empty set: the shot list's own
    // staging is a start, not a limit.
    const addRow = document.createElement("div");
    addRow.className = "h3t-blocking-row";
    const add = document.createElement("button");
    add.type = "button";
    add.className = "h3t-blocking-add";
    add.textContent = "+ Add item";
    add.title = "Add an actor or prop to this shot's blocking";
    add.addEventListener("click", addObject);
    addRow.appendChild(add);
    inspector.appendChild(addRow);

    if (!object) {
      appendShotDescription();
      return;
    }
    const row = document.createElement("div");
    row.className = "h3t-blocking-row";

    const name = document.createElement("input");
    name.type = "text";
    name.value = object.name;
    name.title = "Actor name";
    name.className = "h3t-blocking-name";
    name.addEventListener("change", () => {
      snapshot();
      object.name = name.value.trim().slice(0, 40) || object.name;
      commit();
      refreshInspector();
    });

    const kind = document.createElement("select");
    kind.title = "Primitive";
    for (const choice of KIND_CHOICES) {
      const option = document.createElement("option");
      option.value = choice;
      option.textContent = choice;
      kind.appendChild(option);
    }
    kind.value = object.kind;
    kind.addEventListener("change", () => {
      snapshot();
      object.kind = kind.value;
      // The label names the prop a generated scene staged (Vehicle, Table).
      // Choosing a plain primitive replaces that silhouette, so the label
      // must not keep drawing a car out of the new box.
      delete object.label;
      object.scale = [...KIND_DEFAULT_SCALE[kind.value]];
      object.color = DEFAULT_COLORS[kind.value];
      rebuildObjects();
      refreshInspector();
      commit();
    });

    const fields = [];
    ["W", "H", "D"].forEach((label, axis) => {
      const wrap = document.createElement("label");
      wrap.className = "h3t-blocking-field";
      wrap.textContent = label;
      const input = document.createElement("input");
      input.type = "number";
      input.min = "0.15";
      input.max = "12";
      input.step = "0.05";
      input.value = String(object.scale[axis]);
      input.addEventListener("change", () => {
        snapshot();
        object.scale[axis] = round3(clamp(Number(input.value) || 0.15, 0.15, 12));
        commit();
      });
      wrap.appendChild(input);
      fields.push(wrap);
    });

    const yawWrap = document.createElement("label");
    yawWrap.className = "h3t-blocking-field";
    yawWrap.textContent = "Yaw°";
    const yaw = document.createElement("input");
    yaw.type = "number";
    yaw.step = "5";
    yaw.value = String(Math.round((object.yaw || 0) * 180 / Math.PI));
    yaw.addEventListener("change", () => {
      snapshot();
      object.yaw = round3((Number(yaw.value) || 0) * Math.PI / 180);
      commit();
    });
    yawWrap.appendChild(yaw);

    const color = document.createElement("input");
    color.type = "color";
    color.value = object.color;
    color.title = "Colour";
    color.className = "h3t-blocking-color";
    color.addEventListener("change", () => {
      snapshot();
      object.color = color.value;
      // The detailed parts are tinted from this colour when they are built,
      // so a new colour rebuilds the object's mesh instead of only the base.
      rebuildObjects();
      commit();
    });

    const del = document.createElement("button");
    del.type = "button";
    del.className = "h3t-blocking-del";
    del.textContent = "🗑 Del";
    del.title = "Remove this item from this shot's blocking";
    del.addEventListener("click", () => {
      if (!state.scene.objects[state.selected]) return;
      snapshot();
      state.scene.objects.splice(state.selected, 1);
      if (state.scene.objects.length) {
        state.selected = clamp(state.selected, 0, state.scene.objects.length - 1);
        state.selectedItem = "object";
      } else {
        // An empty set is valid: a shot can stage the camera alone.
        state.selected = -1;
        state.selectedItem = "camera";
        state.track = "camera";
      }
      rebuildObjects();
      refreshInspector();
      drawKeys();
      refreshGizmo();
      commit();
      setStatus(state.scene.objects.length
        ? "Item removed."
        : "Item removed; this shot now stages the camera only.");
    });

    row.append(name, kind, ...fields, yawWrap, color, del);
    inspector.appendChild(row);

    // A hero prop is a hand-made .glb. The path is editable, so a mesh already
    // in the project can be named again; Import copies a picked file into the
    // project's meshes folder and names it here.
    if (object.kind === "mesh") {
      const meshRow = document.createElement("div");
      meshRow.className = "h3t-blocking-row";
      const meshWrap = document.createElement("label");
      meshWrap.className = "h3t-blocking-field h3t-blocking-mesh";
      meshWrap.textContent = "Mesh";
      const meshPath = document.createElement("input");
      meshPath.type = "text";
      meshPath.value = object.mesh || "";
      meshPath.placeholder = "hero_car.glb";
      meshPath.title = "The .glb file this prop draws";
      meshPath.addEventListener("change", () => {
        snapshot();
        const next = meshPath.value.trim();
        if (next) object.mesh = next.slice(0, 512);
        else delete object.mesh;
        rebuildObjects();
        commit();
      });
      meshWrap.appendChild(meshPath);
      const importButton = document.createElement("button");
      importButton.type = "button";
      importButton.className = "h3t-blocking-mesh-import";
      importButton.textContent = "Import .glb…";
      importButton.title = "Copy a hand-made .glb into this project and draw it";
      importButton.addEventListener("click", async () => {
        if (!meshSource || typeof meshSource.importFile !== "function") {
          setStatus("Importing a mesh needs this project saved to a folder.");
          return;
        }
        importButton.disabled = true;
        setStatus("Importing the mesh…");
        try {
          const path = await meshSource.importFile();
          if (!path) {
            setStatus("No mesh was imported.");
            return;
          }
          snapshot();
          object.mesh = String(path).slice(0, 512);
          importButton.textContent = "Loading…";
          await loadBlockingMesh(object.mesh, meshSource.fetchBytes);
          rebuildObjects();
          refreshInspector();
          commit();
          setStatus("Hero mesh imported.");
        } catch (error) {
          setStatus(`Could not import the mesh: ${error?.message || error}`);
        } finally {
          importButton.disabled = false;
        }
      });
      meshRow.append(meshWrap, importButton);
      inspector.appendChild(meshRow);
    }

    // A project prop shows its picked stand-in here, on the object it staged.
    // The pick is saved exactly like the Assets tab's picker, so either place
    // changes the same value, and the object redraws at once when it changes.
    if (object.prop && standInChoices.length) {
      const pickRow = document.createElement("div");
      pickRow.className = "h3t-blocking-row h3t-blocking-standin-row";
      const pickLabel = document.createElement("b");
      pickLabel.textContent = "Stand-in";
      const propName = document.createElement("span");
      propName.className = "h3t-blocking-prop";
      propName.textContent = object.prop;
      propName.title = "The project prop this object stands for";
      const pick = document.createElement("select");
      pick.title = `The Blocking shape for ${object.prop}; it saves with the project`;
      const guessed = object.label ? String(object.label).replace(/_/g, " ") : "";
      for (const [value, text] of [
        ["", guessed ? `Auto (from the text: ${guessed})` : "Auto (from the text)"],
        ...standInChoices.map((label) => [label, String(label).replace(/_/g, " ")]),
      ]) {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = text;
        pick.appendChild(option);
      }
      pick.value = String(standInMap[standInKey(object.prop)] || "");
      pick.addEventListener("change", () => {
        const choice = pick.value;
        if (onStandIn) onStandIn(object.prop, choice);
        const shape = standInShape(choice);
        if (choice && shape) {
          snapshot();
          object.label = choice;
          object.kind = shape.kind;
          object.scale = [...shape.scale];
          object.color = shape.color;
          rebuildObjects();
          commit();
          setStatus(`${object.prop} now stages as ${String(choice).replace(/_/g, " ")}.`);
          refreshInspector();
          return;
        }
        // Auto clears the pick. The guessed shape comes back on the next
        // Reset or Generate Camera Setups, because this scene's objects are already built.
        setStatus(`${object.prop} is back on Auto; press ↺ Reset to restage it from the text.`);
        refreshInspector();
      });
      pickRow.append(pickLabel, propName, pick);
      inspector.appendChild(pickRow);
    }

    // The track selector still targets the camera or a staged item.
    const trackRow = document.createElement("div");
    trackRow.className = "h3t-blocking-row";
    const track = document.createElement("label");
    track.className = "h3t-blocking-field";
    track.textContent = "Key track";
    const trackSelect = document.createElement("select");
    for (const choice of blockingTrackOptions(state.scene)) {
      const option = document.createElement("option");
      option.value = choice.value;
      option.textContent = choice.label;
      trackSelect.appendChild(option);
    }
    trackSelect.value = state.track === "camera" ? "camera" : String(state.selected);
    trackSelect.addEventListener("change", () => {
      if (trackSelect.value === "camera") {
        state.track = "camera";
        state.selectedItem = "camera";
      } else {
        state.track = "object";
        state.selectedItem = "object";
        state.selected = clamp(
          Number(trackSelect.value) || 0, 0, state.scene.objects.length - 1,
        );
      }
      refreshInspector();
      drawKeys();
      refreshGizmo();
    });
    track.appendChild(trackSelect);
    trackRow.append(track);
    inspector.appendChild(trackRow);
    appendShotDescription();
  }

  function viewportAt(event) {
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const height = rect.height;
    const split = rect.width * 0.58;
    if (x < split) return { name: "camera", x, y, width: split, height };
    if (y < height * 0.5) return { name: "top", x: x - split, y, width: rect.width - split, height: height * 0.5 };
    return {
      name: "side", x: x - split, y: y - height * 0.5,
      width: rect.width - split, height: height * 0.5,
    };
  }

  function pickGizmo() {
    if (!gizmo.visible) return null;
    const hits = raycaster.intersectObject(gizmo, true);
    for (const hit of hits) {
      let node = hit.object;
      let handle = null;
      let hidden = false;
      while (node && node !== gizmo) {
        if (node.visible === false) { hidden = true; break; }
        if (node.userData?.gizmoMode) { handle = node; break; }
        node = node.parent;
      }
      if (hidden || !handle) continue;
      return {
        mode: handle.userData.gizmoMode,
        axis: handle.userData.gizmoAxis,
      };
    }
    return null;
  }

  function pick(event) {
    const view = viewportAt(event);
    if (view.width < 2 || view.height < 2) return null;
    pointer.x = (view.x / view.width) * 2 - 1;
    pointer.y = -(view.y / view.height) * 2 + 1;
    const active = view.name === "camera" ? camera : view.name === "top" ? topCamera : sideCamera;
    raycaster.setFromCamera(pointer, active);
    if (view.name !== "camera") {
      configureGizmoView(view.name);
      const gizmoHit = pickGizmo();
      if (gizmoHit) return { view: view.name, gizmo: gizmoHit, ray: raycaster.ray };
    }
    const targets = meshes.map((entry) => entry.mesh);
    if (view.name !== "camera") targets.push(cameraRig);
    const hits = raycaster.intersectObjects(targets, true);
    if (!hits.length) return null;
    const hit = hits[0].object;
    const isCamera = Boolean(hit.userData.camera || hit.parent?.userData.camera);
    return {
      view: view.name,
      index: isCamera ? -1 : hit.userData.index,
      ray: raycaster.ray,
      camera: isCamera,
    };
  }

  // Closest point on the handle axis to the view ray. A handle pointing almost
  // straight at the camera has no usable parameter, so its drag is refused.
  function rayAxisParameter(ray, origin, axis) {
    const direction = axisDirs[axis];
    const between = new THREE.Vector3().subVectors(origin, ray.origin);
    const alongRay = ray.direction.dot(between);
    const alongAxis = direction.dot(between);
    const parallel = direction.dot(ray.direction);
    const denominator = 1 - parallel * parallel;
    if (Math.abs(denominator) < 1e-4) return null;
    return (parallel * alongRay - alongAxis) / denominator;
  }

  // Angle of the pointer on the plane the ring lies in. The plane's normal is
  // the ring's axis, so pitch reads the YZ plane and yaw reads XZ.
  function rayRingAngle(ray, center, axis) {
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(axisDirs[axis], center);
    const hit = new THREE.Vector3();
    if (!ray.intersectPlane(plane, hit)) return null;
    hit.sub(center);
    return axis === "y" ? Math.atan2(hit.z, hit.x) : Math.atan2(hit.z, hit.y);
  }

  function wrapAngle(angle) {
    return Math.atan2(Math.sin(angle), Math.cos(angle));
  }

  function beginGizmoDrag(hit, ray) {
    const target = selectedPose();
    const handle = hit?.gizmo;
    if (!target || !handle) return false;
    const origin = new THREE.Vector3(...gizmoPoint(target));
    let start;
    if (handle.mode === "translate") start = rayAxisParameter(ray, origin, handle.axis);
    else start = rayRingAngle(ray, origin, handle.axis);
    if (start == null) return false;
    state.dragging = {
      gizmo: handle, view: hit.view, base: target, origin, start,
      key: objectKeyForDrag(target),
    };
    return true;
  }

  function applyGizmoTranslation(base, key, axis, delta) {
    noteDragPoint();
    const pos = [...base.pos];
    const direction = axisDirs[axis];
    pos[0] = round3(pos[0] + direction.x * delta);
    pos[1] = round3(Math.max(base.kind === "camera" ? 0.2 : 0,
      pos[1] + direction.y * delta));
    pos[2] = round3(pos[2] + direction.z * delta);
    if (base.kind === "camera") {
      writeCameraPose({ ...base, pos });
      placeCameras();
    } else {
      writeObjectPose(base.object, pos, base.yaw, base.pitch, key);
    }
    refreshInspector();
    commit();
  }

  function applyGizmoRotation(base, key, axis, delta) {
    noteDragPoint();
    let yaw = base.yaw;
    let pitch = base.pitch;
    if (axis === "y") yaw = wrapAngle(yaw + delta);
    else pitch = clamp(pitch + delta, -1.45, 1.45);
    if (base.kind === "camera") {
      writeCameraPose({ ...base, yaw, pitch });
      placeCameras();
    } else {
      writeObjectPose(base.object, base.pos, yaw, pitch, key);
    }
    refreshInspector();
    commit();
  }

  function moveGizmo(event) {
    const drag = state.dragging;
    if (!drag?.gizmo) return;
    const view = viewportAt(event);
    if (view.name !== drag.view || view.width < 2 || view.height < 2) return;
    pointer.x = (view.x / view.width) * 2 - 1;
    pointer.y = -(view.y / view.height) * 2 + 1;
    const active = view.name === "top" ? topCamera : sideCamera;
    raycaster.setFromCamera(pointer, active);
    if (drag.gizmo.mode === "translate") {
      const at = rayAxisParameter(raycaster.ray, drag.origin, drag.gizmo.axis);
      if (at == null) return;
      applyGizmoTranslation(drag.base, drag.key, drag.gizmo.axis, at - drag.start);
      return;
    }
    const at = rayRingAngle(raycaster.ray, drag.origin, drag.gizmo.axis);
    if (at == null) return;
    applyGizmoRotation(drag.base, drag.key, drag.gizmo.axis, wrapAngle(at - drag.start));
  }

  function moveObject(view, ray, object) {
    noteDragPoint();
    if (view === "top") {
      planes.top.constant = -objectAt(object, state.t).pos[1];
      const hit = new THREE.Vector3();
      if (!ray.intersectPlane(planes.top, hit)) return;
      const pose = objectAt(object, state.t);
      object.pos = [round3(hit.x), round3(pose.pos[1]), round3(hit.z)];
    } else if (view === "side") {
      const pose = objectAt(object, state.t);
      planes.side.constant = -pose.pos[0];
      const hit = new THREE.Vector3();
      if (!ray.intersectPlane(planes.side, hit)) return;
      object.pos = [round3(pose.pos[0]), round3(Math.max(0, hit.y)), round3(hit.z)];
    } else {
      return;
    }
    if (Array.isArray(object.path) && object.path.length) {
      let index = nearestKey(object.path.map((key) => key.time), state.t);
      if (index < 0) index = 0;
      object.path[index].pos = [...object.pos];
      if (index === 0) object.pos = [...object.pos];
    }
    refreshInspector();
    commit();
  }

  canvas.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    rootEl.focus();
    canvas.setPointerCapture?.(event.pointerId);
    const hit = pick(event);
    if (!hit) return;
    // Selecting is not an edit: it must not fill Undo or clear Redo. A drag
    // records its history step on its first real move.
    if (hit.gizmo) {
      if (beginGizmoDrag(hit, hit.ray)) {
        refreshInspector();
        drawKeys();
        canvas.style.cursor = "grabbing";
        hint.textContent = hit.gizmo.mode === "translate"
          ? `Dragging the ${hit.gizmo.axis.toUpperCase()} axis`
          : `Rotating around the ${hit.gizmo.axis.toUpperCase()} ring`;
      }
      return;
    }
    if (hit.camera) {
      state.track = "camera";
      state.selectedItem = "camera";
      state.dragging = { view: hit.view, camera: true, ray: hit.ray };
      refreshInspector();
      drawKeys();
      hint.textContent = "Dragging the camera";
      return;
    }
    state.selected = hit.index;
    state.selectedItem = "object";
    state.track = "object";
    state.dragging = { view: hit.view, index: hit.index, ray: hit.ray };
    refreshInspector();
    drawKeys();
    hint.textContent = hit.view === "camera"
      ? "Click an actor or the camera in Top or Side to drag it"
      : `Dragging ${state.scene.objects[hit.index]?.name || "actor"}`;
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!state.dragging) {
      const hovered = pick(event);
      canvas.style.cursor = hovered?.gizmo ? "grab" : hovered ? "pointer" : "default";
      return;
    }
    if (state.dragging.gizmo) {
      moveGizmo(event);
      return;
    }
    const view = viewportAt(event);
    if (view.name !== state.dragging.view || view.width < 2) return;
    pointer.x = (view.x / view.width) * 2 - 1;
    pointer.y = -(view.y / view.height) * 2 + 1;
    const active = view.name === "top" ? topCamera : sideCamera;
    raycaster.setFromCamera(pointer, active);
    if (state.dragging.camera) {
      if (view.name !== "camera") moveCamera(view.name, raycaster.ray);
      return;
    }
    if (state.dragging.view === "camera") return;
    const object = state.scene.objects[state.dragging.index];
    if (object) moveObject(state.dragging.view, raycaster.ray, object);
  });
  const endDrag = () => {
    const drag = state.dragging;
    if (!drag) return;
    state.dragging = null;
    canvas.style.cursor = "default";
    hint.textContent = "Click to select; drag actors, the camera, or a gizmo handle in Top/Side";
    // A drag that put everything back where it started leaves no history
    // step and keeps the Redo branch it found.
    if (drag.historyTaken) {
      if (JSON.stringify(state.scene) === drag.history
          && state.undo[state.undo.length - 1] === drag.history) {
        state.undo.pop();
        state.redo = Array.isArray(drag.redo) ? drag.redo : state.redo;
      }
      refreshHistoryButtons();
    }
    commit();
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);

  trackWrap.addEventListener("pointerdown", (event) => {
    const rect = trackWrap.getBoundingClientRect();
    const setFromEvent = (clientX) => {
      setPlayhead((clientX - rect.left) / Math.max(1, rect.width));
    };
    setFromEvent(event.clientX);
    trackWrap.setPointerCapture?.(event.pointerId);
    const move = (moveEvent) => setFromEvent(moveEvent.clientX);
    const up = () => {
      trackWrap.removeEventListener("pointermove", move);
      trackWrap.removeEventListener("pointerup", up);
    };
    trackWrap.addEventListener("pointermove", move);
    trackWrap.addEventListener("pointerup", up);
  });

  keysLayer.addEventListener("pointerdown", (event) => {
    const marker = event.target.closest?.(".h3t-blocking-key");
    if (!marker) return;
    event.preventDefault();
    event.stopPropagation();
    // Keep the keyboard shortcuts on this editor after a key click: a marker
    // is a span, so the focus would otherwise fall back to the page.
    rootEl.focus();
    const key = marker._blockingKey;
    if (!key) return;
    if (state.playing) {
      state.playing = false;
      buttons.play.textContent = "▶ Play";
    }
    // A clicked key becomes the selected key: the playhead snaps to it, its
    // pose fills the inspector, and every edit goes to this key until the
    // playhead moves off it.
    state.selectedKey = key;
    state.t = clamp(Number(key.time) || 0, 0, 1);
    drawKeys();
    refreshInspector();
    hint.textContent = `Key selected at ${(state.t * durationSec).toFixed(2)}s; edits write to this key`;
    const active = activeKeys();
    const drag = blockingKeyDrag(active, key);
    if (!drag) return;
    // The scene normalizer pins the first and last keys to 0 and 1. Dragging
    // an end key inward therefore leaves a hold key at that end and moves the
    // grabbed key, so a move can start late or end early without breaking the
    // format the previz renderer reads.
    const ordered = sortKeys(active);
    const edge = drag.locked ? drag.index : -1;
    let low = drag.low;
    let high = drag.high;
    if (edge !== -1) {
      const neighbor = edge === 0 ? ordered[1] : ordered[ordered.length - 2];
      if (!neighbor || (state.track === "camera" && active.length >= 8)) {
        hint.textContent = "That end key has no room for a hold";
        return;
      }
      low = edge === 0 ? MIN_KEY_GAP : Number(neighbor.time) + MIN_KEY_GAP;
      high = edge === 0 ? Number(neighbor.time) - MIN_KEY_GAP : 1 - MIN_KEY_GAP;
      if (high <= low) {
        hint.textContent = "That end key has no room for a hold";
        return;
      }
    } else if (high <= low) {
      hint.textContent = "That key is too close to its neighbours to retime";
      return;
    }
    // The marker is rebuilt as the key moves, so the drag listens on the
    // document instead of holding a pointer capture on that one element.
    let moved = false;
    const startX = event.clientX;
    const move = (moveEvent) => {
      if (!moved && Math.abs(moveEvent.clientX - startX) < 2) return;
      const rect = trackWrap.getBoundingClientRect();
      const raw = (moveEvent.clientX - rect.left) / Math.max(1, rect.width);
      const next = round3(clamp(
        clamp(raw, 0, 1), edge === -1 ? drag.low : low, edge === -1 ? drag.high : high,
      ));
      if (!moved && edge === -1 && Math.abs(next - Number(key.time)) < 0.0005) return;
      if (!moved) {
        if (edge !== -1) {
          const inward = edge === 0
            ? raw > Number(key.time) + 0.0005
            : raw < Number(key.time) - 0.0005;
          if (!inward) return;
          hint.textContent = `Drag inward to leave a hold at the shot's ${edge === 0 ? "start" : "end"}`;
          snapshot();
          active.push({
            ...key, time: edge === 0 ? 0 : 1, pos: [...key.pos],
          });
          active.sort((a, b) => Number(a.time) - Number(b.time));
          drag.low = low;
          drag.high = high;
        } else {
          snapshot();
        }
        moved = true;
      }
      if (Math.abs(next - Number(key.time)) < 0.0005) return;
      key.time = next;
      state.t = next;
      drawKeys();
      hint.textContent = `Key at ${(next * durationSec).toFixed(2)}s`;
      commit();
    };
    const up = () => {
      document.removeEventListener("pointermove", move);
      document.removeEventListener("pointerup", up);
      document.removeEventListener("pointercancel", up);
      if (moved) {
        refreshInspector();
        hint.textContent = "Click to select; drag actors, the camera, or a gizmo handle in Top/Side";
        commit();
      }
    };
    document.addEventListener("pointermove", move);
    document.addEventListener("pointerup", up);
    document.addEventListener("pointercancel", up);
  });

  buttons.play.addEventListener("click", () => {
    state.playing = !state.playing;
    if (state.playing) state.selectedKey = null;
    drawKeys();
  });
  buttons.key.addEventListener("click", addKey);
  buttons["drop-key"].addEventListener("click", dropKey);
  buttons.reset.addEventListener("click", resetSetup);
  buttons.undo.addEventListener("click", undo);
  buttons.redo.addEventListener("click", redo);
  buttons.export.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(sceneJson(), null, 2)], { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "blocking.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  });
  buttons.import.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    try {
      snapshot();
      state.scene = normalizeBlockingScene(JSON.parse(await file.text()));
      state.selectedKey = null;
      selectDefaultObject(0);
      rebuildObjects();
      refreshInspector();
      drawKeys();
      commit();
      setStatus("Blocking imported.");
    } catch (error) {
      setStatus(`That file is not a blocking scene: ${error?.message || error}`);
    } finally {
      fileInput.value = "";
    }
  });

  const onKeyDown = (event) => {
    if (!rootEl.contains(document.activeElement)) return;
    const tag = String(document.activeElement?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
      event.preventDefault();
      if (event.shiftKey) redo();
      else undo();
    } else if (event.key === " ") {
      event.preventDefault();
      state.playing = !state.playing;
      if (state.playing) state.selectedKey = null;
      drawKeys();
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      setPlayhead(state.t - 1 / Math.max(2, Math.round(durationSec * 24)));
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      setPlayhead(state.t + 1 / Math.max(2, Math.round(durationSec * 24)));
    }
  };
  rootEl.tabIndex = 0;
  rootEl.addEventListener("keydown", onKeyDown);

  const observer = new ResizeObserver(() => resize());
  observer.observe(stage);

  let last = performance.now();
  let raf = 0;
  const tick = (now) => {
    raf = requestAnimationFrame(tick);
    const delta = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (state.playing) {
      state.t += delta / durationSec;
      if (state.t > 1) state.t = 0;
      drawKeys();
    }
    draw();
  };
  rebuildObjects();
  refreshInspector();
  drawKeys();
  refreshHistoryButtons();
  resize();
  raf = requestAnimationFrame(tick);

  return {
    setScene(next, options = {}) {
      state.scene = normalizeBlockingScene(next);
      state.selectedKey = null;
      selectDefaultObject(Number(options.selected) || 0);
      state.t = clamp(Number(state.t) || 0, 0, 1);
      state.undo.length = 0;
      state.redo.length = 0;
      rebuildObjects();
      refreshInspector();
      drawKeys();
      refreshHistoryButtons();
      resize();
    },
    getScene() {
      return sceneJson();
    },
    destroy() {
      cancelAnimationFrame(raf);
      observer.disconnect();
      // The last edit may still sit in the write debounce: save it before the
      // viewport goes away instead of dropping it with the timer.
      if (state.commitTimer) {
        clearTimeout(state.commitTimer);
        state.commitTimer = null;
        onChange?.(sceneJson());
      }
      cameraBody.geometry.dispose();
      cameraBody.material.dispose();
      cameraLens.geometry.dispose();
      cameraLens.material.dispose();
      frustumGeometry.dispose();
      cameraFrustum.material.dispose();
      for (const geometry of gizmoGeometries) geometry.dispose();
      for (const material of gizmoMaterials) material.dispose();
      built.dispose();
      renderer.dispose();
      rootEl.remove();
    },
  };
}
