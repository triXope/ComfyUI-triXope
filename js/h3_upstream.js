// Upstream lookup for the Film Auteur Studio's saved-asset name migration.
//
// Lookup starts only from the three reference-list sockets. A Reroute may
// continue through its unnamed input; every other node only follows those
// same three socket names.

const NAME_LIST_SOCKETS = new Set([
  "character_list",
  "prop_list",
  "location_list",
]);

function isRerouteNode(node) {
  return [node?.type, node?.comfyClass].some(
    (value) => String(value || "").trim().toLowerCase() === "reroute",
  );
}

function graphLink(graph, id) {
  const links = graph?.links;
  if (!links || id == null) return null;
  if (Array.isArray(links)) return links[id] || null;
  return links[id] || links.get?.(id) || null;
}

function upstreamWidgetValue(node, name, context, seen = new Set()) {
  if (!node || seen.has(node.id)) return null;
  seen.add(node.id);
  const value = context?.widget?.(node, name)?.value;
  if (value) return Array.isArray(value) ? value[0] : value;
  for (const input of node.inputs || []) {
    if (!NAME_LIST_SOCKETS.has(input?.name) && !isRerouteNode(node)) continue;
    const link = graphLink(context?.graph, input?.link);
    const origin = context?.nodeById?.(link?.origin_id);
    const found = upstreamWidgetValue(origin, name, context, seen);
    if (found) return found;
  }
  return null;
}

export function upstreamListWidgetValue(node, name, context) {
  const seen = new Set();
  for (const input of node?.inputs || []) {
    if (!NAME_LIST_SOCKETS.has(input?.name)) continue;
    const link = graphLink(context?.graph, input?.link);
    const origin = context?.nodeById?.(link?.origin_id);
    const found = upstreamWidgetValue(origin, name, context, seen);
    if (found) return found;
  }
  return null;
}

export function writerProfileNames(node, widgetName, context) {
  const raw = upstreamListWidgetValue(node, widgetName, context);
  if (!raw) return [];
  try {
    const list = typeof raw === "string" ? JSON.parse(raw) : raw;
    return Array.isArray(list)
      ? list.map((item) => String(item?.name || "").trim()).filter(Boolean)
      : [];
  } catch {
    return [];
  }
}
