import { app } from "../../scripts/app.js";

// The initial show/collapse function for the FilmAuteur_LTX group node. It hides
// the extra plug sockets, keeps widget rows visible, and routes their wires to
// the first visible socket. It does not change the node size.

function socketInputs(node) {
    return (node.inputs || []).filter((slot) => !slot.widget);
}

function applyCollapseState(node) {
    const collapsed = !!(node.properties && node.properties.collapse_connections);
    const sockets = socketInputs(node);
    const keepVisible = collapsed ? sockets[0] : null;

    (node.inputs || []).forEach((slot) => {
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

export { applyCollapseState, toggleConnections };

app.registerExtension({
    name: "triXope.FilmAuteur_LTX.Groups",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name !== "triXope FilmAuteur_LTX") return;

        const oldGetExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
            const extra = oldGetExtraMenuOptions?.apply(this, arguments);
            if (!options) return extra;
            const owner = this;
            const existing = options.find(
                (option) => option && typeof option.content === "string" && /connections/i.test(option.content)
            );
            if (existing) {
                if (!existing.__faCollapseWrapped && typeof existing.callback === "function") {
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
                    existing.__faCollapseWrapped = true;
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
            const original = nodeType.prototype[method];
            nodeType.prototype[method] = function (slotNumber) {
                const fn = original || this.constructor?.prototype?.[method];
                if (typeof fn !== "function") return [this.pos?.[0] || 0, this.pos?.[1] || 0];
                return fn.call(this, this.properties?.collapse_connections ? 0 : slotNumber);
            };
        }

        const originalConnectionPos = nodeType.prototype.getConnectionPos;
        nodeType.prototype.getConnectionPos = function (isInput, slotNumber, out) {
            const fn = originalConnectionPos || this.constructor?.prototype?.getConnectionPos;
            if (typeof fn !== "function") return [this.pos?.[0] || 0, this.pos?.[1] || 0];
            return fn.call(this, isInput, this.properties?.collapse_connections ? 0 : slotNumber, out);
        };

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            this.properties = this.properties || {};
            applyCollapseState(this);

            const originalConfigure = this.onConfigure;
            this.onConfigure = function (...args) {
                const configured = originalConfigure?.apply(this, args);
                applyCollapseState(this);
                return configured;
            };

            const originalAdded = this.onAdded;
            this.onAdded = function (...args) {
                const added = originalAdded?.apply(this, args);
                applyCollapseState(this);
                return added;
            };

            return result;
        };
    }
});
