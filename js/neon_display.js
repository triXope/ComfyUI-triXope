import { app } from "../../scripts/app.js";

// Helper to toggle connection slot visibility and update node dimensions
function applyCollapseState(node) {
    const isCollapsed = !!(node.properties && node.properties.collapse_connections);

    if (node.inputs) {
        for (let i = 0; i < node.inputs.length; i++) {
            node.inputs[i].hidden = (i > 0 && isCollapsed);
        }
    }
    if (node.outputs) {
        for (let i = 0; i < node.outputs.length; i++) {
            node.outputs[i].hidden = (i > 0 && isCollapsed);
        }
    }
}

function toggleConnections(node) {
    node.properties = node.properties || {};
    node.properties.collapse_connections = !node.properties.collapse_connections;

    applyCollapseState(node);

    const minSize = node.computeSize();
    node.setSize([
        node.size[0],
        Math.max(minSize[1], node.properties.collapse_connections ? minSize[1] : minSize[1])
    ]);

    app.graph.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "triXope.CurrentPromptDisplay",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === "TriXopeCurrentPromptDisplay") {

            // --- 1. CONTEXT MENU HOOK ---
            const oldGetExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
            nodeType.prototype.getExtraMenuOptions = function(canvas, options) {
                if (oldGetExtraMenuOptions) oldGetExtraMenuOptions.apply(this, arguments);

                if (!options) return;
                if (options.some(o => o && o.content && o.content.includes("Connections"))) return;

                options.push(null); // Separator
                options.push({
                    content: this.properties?.collapse_connections ? "🟢 Expand Connections" : "▶ Collapse Connections",
                    callback: () => {
                        toggleConnections(this);
                    }
                });
            };

            // --- 2. CONNECTION WIRE POSITION HOOKS ---
            const oldGetInputPos = nodeType.prototype.getInputPos;
            nodeType.prototype.getInputPos = function(slotNumber) {
                const fn = oldGetInputPos || this.constructor?.prototype?.getInputPos || LiteGraph.LGraphNode.prototype.getInputPos;
                const isCollapsed = this.properties && this.properties.collapse_connections;
                return fn.call(this, isCollapsed ? 0 : slotNumber);
            };

            const oldGetOutputPos = nodeType.prototype.getOutputPos;
            nodeType.prototype.getOutputPos = function(slotNumber) {
                const fn = oldGetOutputPos || this.constructor?.prototype?.getOutputPos || LiteGraph.LGraphNode.prototype.getOutputPos;
                const isCollapsed = this.properties && this.properties.collapse_connections;
                return fn.call(this, isCollapsed ? 0 : slotNumber);
            };

            const oldGetConnectionPos = nodeType.prototype.getConnectionPos;
            nodeType.prototype.getConnectionPos = function(isInput, slotNumber, out) {
                const fn = oldGetConnectionPos || this.constructor?.prototype?.getConnectionPos || LiteGraph.LGraphNode.prototype.getConnectionPos;
                const isCollapsed = this.properties && this.properties.collapse_connections;
                return fn.call(this, isInput, isCollapsed ? 0 : slotNumber, out);
            };

            // --- 3. DOM NEON DISPLAY & INITIALIZATION ---
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                this.properties = this.properties || {};

                // Render HTML container for display output
                const container = document.createElement("div");
                container.style.width = "100%";
                container.style.marginTop = "5px";
                
                this.addDOMWidget("neon_display", "html", container, {
                    getValue() { return container.innerHTML; },
                    setValue(v) { container.innerHTML = v; },
                });

                const onExecuted = this.onExecuted;
                this.onExecuted = function(message) {
                    onExecuted?.apply(this, arguments);
                    if (message?.text?.[0]) {
                        container.innerHTML = message.text[0];
                        app.graph.setDirtyCanvas(true, true);
                    }
                };

                const origOnConfigure = this.onConfigure;
                this.onConfigure = function(nodeData) {
                    if (origOnConfigure) origOnConfigure.apply(this, arguments);
                    applyCollapseState(this);
                };

                // Sync connection collapse state after workflow load
                setTimeout(() => {
                    applyCollapseState(this);
                    app.graph.setDirtyCanvas(true, true);
                }, 100);

                return r;
            };
        }
    }
});