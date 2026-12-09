// Shared name matching for the Screenwriter's manual character, prop and
// location lists. One asset must never be added twice: a name is compared with
// the other rows in its list and with the names the screenplay already uses.
//
// Character rows require the same normalized name (case, punctuation and
// parentheticals aside): "JACK (30s)" is JACK, but "Sebastian" and "Sebastian
// Cole" are two people. Props and locations keep the looser match: "Leather
// Briefcase" is the same prop as "Briefcase", while "Jack" and "Jack Smith"
// stay separate. Callers get the screenplay's own spelling back, so a typed
// name never becomes a second variant of a name the script already gives.

const KIND_ALIASES = {
  character: "characters",
  characters: "characters",
  prop: "props",
  props: "props",
  location: "locations",
  locations: "locations",
};

const ARTICLES = new Set(["THE", "A", "AN"]);
// Words whose spelling varies between an authored list and a screenplay.
// Mapping them here means "TV Set" and "Television Set" compare as one name.
const NAME_ABBREVIATIONS = new Map([
  ["TV", "TELEVISION"],
  ["TELE", "TELEVISION"],
  ["FRIDGE", "REFRIGERATOR"],
]);
// A single-word name may absorb a longer name only when that word is specific
// enough to identify one thing. "Briefcase" does; "Jack" and "Table" do not.
const MIN_SINGLE_WORD = 8;

const LOCATION_PREFIX_RE = /^(?:INT\s*\.?\s*\/\s*EXT\s*\.?|EXT\s*\.?\s*\/\s*INT\s*\.?|INT\s*\.?|EXT\s*\.?|I\s*\/\s*E\s*\.?|EST\s*\.?)\s+/i;
const LOCATION_TIME_RE = /\s*[-\u2013\u2014]\s*(?:MOMENTS LATER|DAY|NIGHT|MORNING|EVENING|DUSK|DAWN|CONTINUOUS|LATER)\s*$/i;
const LOCATION_SUFFIX_RE = /\s+(?:ENVIRONMENT|EXTERIOR|INTERIOR)\s*$/i;
const SCENE_HEADING_RE = /^(?:INT\s*\.?\s*\/\s*EXT\s*\.?|EXT\s*\.?\s*\/\s*INT\s*\.?|INT\s*\.?|EXT\s*\.?|I\s*\/\s*E\s*\.?|EST\s*\.?)\s+/i;
const TRANSITION_RE = /^(?:FADE|CUT|DISSOLVE|SMASH|MATCH|JUMP|INTERCUT|TIME CUT|THE END|END OF|CONTINUED)\b/i;

export function assetKind(kind) {
  return KIND_ALIASES[String(kind || "").trim().toLowerCase()] || "props";
}

function normalizedWords(text) {
  return String(text || "")
    .toUpperCase()
    .replace(/T\.?V\.?(?![A-Z0-9])/g, " TV ")
    .replace(/&/g, " AND ")
    .replace(/[^A-Z0-9]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map((word) => NAME_ABBREVIATIONS.get(word) || word);
}

// The words that identify an asset, without a location's INT./EXT. prefix,
// time of day, articles, parentheticals or punctuation. Two names are the same
// asset when these lists match. For props and locations, every word of a
// substantial short name may also appear in the longer name.
export function assetNameTokens(kind, value) {
  let text = String(value || "").toUpperCase();
  if (!text.trim()) return [];
  if (assetKind(kind) === "locations") {
    text = text.replace(LOCATION_PREFIX_RE, "");
    text = text.replace(LOCATION_TIME_RE, "");
    text = text.replace(LOCATION_SUFFIX_RE, "");
  }
  text = text.replace(/\([^)]*\)/g, " ");
  return normalizedWords(text).filter((word) => !ARTICLES.has(word));
}

export function assetNamesSimilar(kind, left, right) {
  const first = assetNameTokens(kind, left);
  const second = assetNameTokens(kind, right);
  if (!first.length || !second.length) return false;
  if (first.join(" ") === second.join(" ")) return true;
  // A character is an identity, not an object. Only the same normalized name
  // is the same person; a longer name is a different character.
  if (assetKind(kind) === "characters") return false;
  const [short, long] = first.length <= second.length ? [first, second] : [second, first];
  const longWords = new Set(long);
  if (!short.every((word) => longWords.has(word))) return false;
  if (short.length >= 2) return true;
  const word = short[0];
  return word.length >= MIN_SINGLE_WORD;
}

// The script's own cast cues and scene headings. Props have no such markup, so
// they are matched by their phrase instead (scriptMentionsAsset).
export function scriptAssetNames(script, kind) {
  const source = String(script || "");
  if (!source.trim()) return [];
  const wanted = assetKind(kind);
  if (wanted === "props") return [];
  const found = [];
  const seen = new Set();
  const add = (name) => {
    const tokens = assetNameTokens(wanted, name);
    if (!tokens.length) return;
    const key = tokens.join(" ");
    if (seen.has(key)) return;
    seen.add(key);
    found.push(String(name).trim());
  };
  for (const raw of source.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    if (wanted === "characters") {
      if (line.length > 40 || /[a-z]/.test(line)) continue;
      if (SCENE_HEADING_RE.test(line) || TRANSITION_RE.test(line)) continue;
      const cue = line.replace(/\([^)]*\)/g, " ")
        .replace(/:\s*$/, "")
        .replace(/\s+/g, " ")
        .trim();
      if (!cue || /[.!?]$/.test(cue)) continue;
      if (cue.split(" ").length > 5) continue;
      if (!/^[A-Z0-9][A-Z0-9 .,'\-&/]*$/.test(cue)) continue;
      add(cue);
      continue;
    }
    const heading = line.match(SCENE_HEADING_RE);
    if (!heading) continue;
    const place = line.slice(heading[0].length)
      .replace(/\s*[-\u2013\u2014]\s*.*$/, "")
      .trim();
    if (place) add(place);
  }
  return found;
}

export function scriptMentionsAsset(script, kind, name) {
  const tokens = assetNameTokens(kind, name);
  if (!tokens.length) return false;
  const words = normalizedWords(script);
  return (` ${words.join(" ")} `).includes(` ${tokens.join(" ")} `);
}

// The screenplay spelling of a character or location the writer typed, so the
// manual list and the extraction name the same asset. A prop has no cue markup
// and is left as typed; its phrase is checked by castNameConflict instead.
export function scriptNameMatch(script, kind, name) {
  const wanted = assetKind(kind);
  if (wanted === "props") return "";
  const tokens = assetNameTokens(wanted, name);
  if (!tokens.length) return "";
  const candidates = scriptAssetNames(script, wanted);
  for (const candidate of candidates) {
    if (assetNameTokens(wanted, candidate).join(" ") === tokens.join(" ")) return candidate;
  }
  for (const candidate of candidates) {
    if (assetNamesSimilar(wanted, name, candidate)) return candidate;
  }
  return "";
}

// Resolve a typed name before it is stored. `conflict` names the existing row
// that already represents this asset; empty means the name is safe to add.
export function resolveCastName(kind, entries, index, value, script = "") {
  const wanted = safeString(value).trim();
  if (!wanted) return { name: "", conflict: "", scriptName: "" };
  const matchedScript = scriptNameMatch(script, kind, wanted);
  const name = matchedScript || wanted;
  for (let position = 0; position < (entries || []).length; position += 1) {
    if (position === index) continue;
    const other = safeString(entries[position]?.name).trim();
    if (!other) continue;
    if (assetNamesSimilar(kind, name, other) || assetNamesSimilar(kind, wanted, other)) {
      return { name: "", conflict: other, scriptName: matchedScript };
    }
  }
  return { name, conflict: "", scriptName: matchedScript };
}

export function castNameConflict(kind, entries, index, value, script = "") {
  return resolveCastName(kind, entries, index, value, script).conflict;
}

function safeString(value) {
  return value === null || value === undefined ? "" : String(value);
}
