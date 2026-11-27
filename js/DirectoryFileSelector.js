import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

function sanitizePath(str) {
    if (str === null || str === undefined) return "";
    return String(str).replace(/^["']|["']$/g, "").replace(/[\r\n]+/g, "").trim();
}

function getUpstreamInfo(node, inputName) {
    if (!node || !node.inputs) return null;
    const slotIndex = node.inputs.findIndex((i) => i.name === inputName);
    if (slotIndex === -1) return null;

    const inputSlot = node.inputs[slotIndex];
    if (inputSlot.link === null || inputSlot.link === undefined) return null;

    let originNode = null;
    let originSlot = 0;

    if (typeof node.getInputNode === "function") {
        originNode = node.getInputNode(slotIndex);
        const link = typeof node.getInputLink === "function" ? node.getInputLink(slotIndex) : null;
        if (link) {
            originSlot = link.origin_slot ?? link.originSlot ?? (Array.isArray(link) ? link[2] : 0);
        }
    }

    if (!originNode) {
        const graph = node.graph || app.graph;
        if (graph && graph.links) {
            const link = graph.links instanceof Map
                ? (graph.links.get(inputSlot.link) || graph.links.get(Number(inputSlot.link)))
                : graph.links[inputSlot.link];
            if (link) {
                const originId = link.origin_id ?? link.originNodeId ?? (Array.isArray(link) ? link[1] : null);
                originSlot = link.origin_slot ?? link.originSlot ?? (Array.isArray(link) ? link[2] : 0);
                if (originId != null) originNode = graph.getNodeById(originId);
            }
        }
    }

    return originNode ? { originNode, originSlot } : null;
}

function getNodeTextValue(originNode, outputSlotIndex) {
    if (!originNode) return "";

    // 1. Trace through Reroute nodes
    if (originNode.type === "Reroute" || originNode.comfyClass === "Reroute") {
        const upstream = getUpstreamInfo(originNode, originNode.inputs?.[0]?.name);
        return upstream ? getNodeTextValue(upstream.originNode, upstream.originSlot) : "";
    }

    // 2. Handle PathCombiner nodes
    const isPathCombiner = originNode.type === "PathCombinerNode" ||
                           originNode.comfyClass === "PathCombinerNode" ||
                           (originNode.outputs && originNode.outputs.some(o => o.name && o.name.startsWith("path_")));

    if (isPathCombiner) {
        const basePath = sanitizePath(resolveNodeWidgetOrInput(originNode, "base_path"));
        const outSlot = originNode.outputs?.[outputSlotIndex];
        if (outSlot) {
            const subNum = outSlot.name.replace("path_", "");
            const subVal = sanitizePath(resolveNodeWidgetOrInput(originNode, `subfolder_${subNum}`));
            if (basePath && subVal) return `${basePath}/${subVal}`.replace(/\\/g, "/");
            if (basePath) return basePath;
            if (subVal) return subVal;
        }
    }

    // 3. Inspect widgets on the source node (giving priority to known text/value widgets)
    if (originNode.widgets && originNode.widgets.length > 0) {
        // First look for standard text-holding widget names
        const preferred = originNode.widgets.find(w => ["value", "text", "string", "directory", "path"].includes(w.name?.toLowerCase()));
        if (preferred) {
            const val = getWidgetRawValue(preferred);
            if (val) return sanitizePath(val);
        }

        // Fallback to inspecting all widgets
        for (const w of originNode.widgets) {
            const val = getWidgetRawValue(w);
            if (val && !["fixed", "randomize", "increment", "decrement"].includes(String(val).toLowerCase())) {
                return sanitizePath(val);
            }
        }
    }

    // 4. Fallback to widgets_values
    if (originNode.widgets_values && originNode.widgets_values.length > 0) {
        for (const val of originNode.widgets_values) {
            if (typeof val === "string" && val.trim() && !["fixed", "randomize"].includes(val.toLowerCase())) {
                return sanitizePath(val);
            }
        }
    }

    return "";
}

function getWidgetRawValue(w) {
    if (!w) return "";
    if (w.inputEl && typeof w.inputEl.value === "string" && w.inputEl.value.trim()) {
        return w.inputEl.value;
    }
    if (w.element && typeof w.element.value === "string" && w.element.value.trim()) {
        return w.element.value;
    }
    if (w.value !== undefined && typeof w.value === "string" && w.value.trim()) {
        return w.value;
    }
    return "";
}

function resolveNodeWidgetOrInput(node, paramName) {
    const upstream = getUpstreamInfo(node, paramName);
    if (upstream) {
        const val = getNodeTextValue(upstream.originNode, upstream.originSlot);
        if (val) return val;
    }
    const widget = node.widgets?.find((w) => w.name === paramName);
    return widget ? getWidgetRawValue(widget) : "";
}

function hookUpstreamChanges(originNode, onUpdate) {
    if (!originNode || !originNode.widgets) return;

    for (const w of originNode.widgets) {
        if (!w._triXopeHooked) {
            w._triXopeHooked = true;
            const originalCallback = w.callback;
            w.callback = function () {
                const res = originalCallback?.apply(this, arguments);
                onUpdate();
                return res;
            };
        }
        if (w.inputEl && !w.inputEl._triXopeHooked) {
            w.inputEl._triXopeHooked = true;
            w.inputEl.addEventListener("input", () => onUpdate());
        }
    }
}

function getResolvedDirectory(node, dirWidget, onUpdate) {
    const upstream = getUpstreamInfo(node, "directory");
    if (upstream) {
        if (onUpdate) hookUpstreamChanges(upstream.originNode, onUpdate);
        const resolvedPath = getNodeTextValue(upstream.originNode, upstream.originSlot);
        if (resolvedPath) return resolvedPath;
    }
    return dirWidget ? sanitizePath(getWidgetRawValue(dirWidget)) : "";
}

app.registerExtension({
    name: "Gemini.DirectoryFileSelector",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === "triXope DirectoryFileSelectorGemini") {
            if (nodeData.input?.required?.file?.[0] === "*") {
                nodeData.input.required.file[0] = [""];
            }

            const onNodeCreated = nodeType.prototype.onNodeCreated;
            const onConnectionsChange = nodeType.prototype.onConnectionsChange;

            nodeType.prototype.onNodeCreated = function () {
                onNodeCreated?.apply(this, arguments);

                const node = this;
                const dirWidget = this.widgets?.find((w) => w.name === "directory");
                const fileWidget = this.widgets?.find((w) => w.name === "file");
                let debounceTimeout;

                const updateFileList = async () => {
                    const currentPath = getResolvedDirectory(node, dirWidget, () => {
                        clearTimeout(debounceTimeout);
                        debounceTimeout = setTimeout(updateFileList, 300);
                    });

                    if (!fileWidget) return;

                    try {
                        const resp = await api.fetchApi(`/triXope/get_files?directory=${encodeURIComponent(currentPath || "")}`);
                        if (resp.status !== 200) throw new Error(`HTTP ${resp.status}`);

                        const data = await resp.json();
                        const files = data.files || [];
                        const currentFile = fileWidget.value;

                        fileWidget.options.values = files.length > 0 ? files : ["None found"];
                        fileWidget.value = files.includes(currentFile) ? currentFile : fileWidget.options.values[0];

                        node.setDirtyCanvas(true, true);
                    } catch (error) {
                        console.error("[triXope] DirectoryFileSelector Fetch Error:", error);
                        fileWidget.options.values = ["Error loading files"];
                        fileWidget.value = "Error loading files";
                        node.setDirtyCanvas(true, true);
                    }
                };

                this.addWidget("button", "🔄 Rescan Directory", null, () => updateFileList());

                if (dirWidget) {
                    const originalCallback = dirWidget.callback;
                    dirWidget.callback = function () {
                        originalCallback?.apply(this, arguments);
                        clearTimeout(debounceTimeout);
                        debounceTimeout = setTimeout(updateFileList, 300);
                    };
                }

                this._updateFileList = updateFileList;
                setTimeout(updateFileList, 250);
            };

            nodeType.prototype.onConnectionsChange = function (type, index, connected) {
                onConnectionsChange?.apply(this, arguments);
                const input = this.inputs?.[index];
                if (input && input.name === "directory") {
                    setTimeout(() => this._updateFileList?.(), 100);
                }
            };
        }
    },
});