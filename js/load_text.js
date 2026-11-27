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

    if (originNode.type === "Reroute" || originNode.comfyClass === "Reroute") {
        const upstream = getUpstreamInfo(originNode, originNode.inputs?.[0]?.name);
        return upstream ? getNodeTextValue(upstream.originNode, upstream.originSlot) : "";
    }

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

    if (originNode.widgets && originNode.widgets.length > 0) {
        const preferred = originNode.widgets.find(w => ["value", "text", "string", "directory", "path"].includes(w.name?.toLowerCase()));
        if (preferred) {
            const val = getWidgetRawValue(preferred);
            if (val) return sanitizePath(val);
        }

        for (const w of originNode.widgets) {
            const val = getWidgetRawValue(w);
            if (val && !["fixed", "randomize", "increment", "decrement"].includes(String(val).toLowerCase())) {
                return sanitizePath(val);
            }
        }
    }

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

const FILE_LOADERS = [
    {
        nodeName: "triXope LoadText",
        route: "/triXope/scan_directory",
        label: "LoadText",
    },
    {
        nodeName: "triXope LoadAudio",
        route: "/triXope/scan_audio_directory",
        label: "LoadAudio",
    },
];

for (const loader of FILE_LOADERS) {
    app.registerExtension({
        name: `triXope.${loader.label}`,
        async beforeRegisterNodeDef(nodeType, nodeData, app) {
            if (nodeData.name !== loader.nodeName) return;

            if (nodeData.input?.required?.file?.[0] === "*") {
                nodeData.input.required.file[0] = ["None found"];
            }

            const onNodeCreated = nodeType.prototype.onNodeCreated;
            const onConnectionsChange = nodeType.prototype.onConnectionsChange;

            nodeType.prototype.onNodeCreated = function () {
                onNodeCreated?.apply(this, arguments);

                const node = this;
                const dirWidget = this.widgets?.find((w) => w.name === "directory");
                const fileWidget = this.widgets?.find((w) => w.name === "file");
                let debounceTimeout;

                const rescanPath = async () => {
                    const pathValue = getResolvedDirectory(node, dirWidget, () => {
                        clearTimeout(debounceTimeout);
                        debounceTimeout = setTimeout(rescanPath, 300);
                    });

                    if (!fileWidget) return;

                    try {
                        const response = await api.fetchApi(
                            `${loader.route}?directory=${encodeURIComponent(pathValue || "")}`
                        );
                        if (response.ok) {
                            const data = await response.json();
                            const fileList = data.files && data.files.length > 0 ? data.files : ["None found"];

                            fileWidget.options.values = fileList;
                            if (!fileList.includes(fileWidget.value)) {
                                fileWidget.value = fileList[0];
                            }
                            node.setDirtyCanvas(true, true);
                        }
                    } catch (err) {
                        console.error(`[triXope] ${loader.label} Fetch Error:`, err);
                        fileWidget.options.values = ["Error loading files"];
                        fileWidget.value = "Error loading files";
                        node.setDirtyCanvas(true, true);
                    }
                };

                this.addWidget("button", "\u{1F504} Rescan Directory", null, () => rescanPath());

                if (dirWidget) {
                    const originalCallback = dirWidget.callback;
                    dirWidget.callback = function () {
                        originalCallback?.apply(this, arguments);
                        clearTimeout(debounceTimeout);
                        debounceTimeout = setTimeout(rescanPath, 300);
                    };
                }

                this._rescanPath = rescanPath;
                setTimeout(rescanPath, 250);
            };

            nodeType.prototype.onConnectionsChange = function (type, index, connected) {
                onConnectionsChange?.apply(this, arguments);
                const input = this.inputs?.[index];
                if (input && input.name === "directory") {
                    setTimeout(() => this._rescanPath?.(), 100);
                }
            };
        },
    });
}
