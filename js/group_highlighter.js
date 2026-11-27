import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "Comfy.GroupHighlighter",
    async nodeCreated(node) {
        if (node.comfyClass !== "triXope WorkflowGroupHighlighter") return;

        let activeHighlightedGroup = null;

        // Extracts node category prefix (e.g. "kjnodes/masking" -> "kjnodes")
        function getNodeCategory(graphNode) {
            const nodeType = LiteGraph.registered_node_types[graphNode.type];
            const category = nodeType?.category || graphNode.constructor?.category || graphNode.type || "";
            return category.split('/')[0].trim();
        }

        // Restores original colors for all modified nodes
        function clearHighlights() {
            for (const graphNode of app.graph._nodes) {
                if (graphNode._is_group_highlighted) {
                    if (graphNode._orig_color !== undefined) {
                        graphNode.color = graphNode._orig_color;
                        delete graphNode._orig_color;
                    } else {
                        delete graphNode.color;
                    }

                    if (graphNode._orig_bgcolor !== undefined) {
                        graphNode.bgcolor = graphNode._orig_bgcolor;
                        delete graphNode._orig_bgcolor;
                    } else {
                        delete graphNode.bgcolor;
                    }

                    delete graphNode._is_group_highlighted;
                }
            }
        }

        // 1. Dropdown Widget
        const groupDropdown = node.addWidget("combo", "Group", "None", () => {}, {
            values: ["None"]
        });

        // 2. Scan Button
        node.addWidget("button", "Scan Workflow", null, () => {
            const groups = new Set();
            
            for (const graphNode of app.graph._nodes) {
                if (!graphNode.type || graphNode.comfyClass === "triXope WorkflowGroupHighlighter") continue;
                
                const topGroup = getNodeCategory(graphNode);
                if (topGroup) {
                    groups.add(topGroup);
                }
            }

            const sortedGroups = Array.from(groups).sort();
            groupDropdown.options.values = sortedGroups.length ? sortedGroups : ["None"];
            groupDropdown.value = groupDropdown.options.values[0];
            
            app.canvas.setDirty(true, true);
        });

        // 3. Highlight / Unhighlight Toggle Button
        node.addWidget("button", "Show / Hide Highlight", null, () => {
            const targetGroup = groupDropdown.value;
            if (!targetGroup || targetGroup === "None") return;

            // If already highlighting the selected group, toggle it off
            if (activeHighlightedGroup === targetGroup) {
                clearHighlights();
                activeHighlightedGroup = null;
            } else {
                clearHighlights();

                for (const graphNode of app.graph._nodes) {
                    if (!graphNode.type || graphNode.comfyClass === "triXope WorkflowGroupHighlighter") continue;
                    
                    const topGroup = getNodeCategory(graphNode);

                    if (topGroup === targetGroup) {
                        graphNode._is_group_highlighted = true;
                        
                        graphNode._orig_color = graphNode.color;
                        graphNode._orig_bgcolor = graphNode.bgcolor;

                        // Recolor header (bright magenta) and body (dark red fill)
                        graphNode.color = "#FF0055";
                        graphNode.bgcolor = "#550011";
                    }
                }
                activeHighlightedGroup = targetGroup;
            }

            app.canvas.setDirty(true, true);
        });
    }
});