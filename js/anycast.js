import { app } from "../../scripts/app.js"

const TypeSlot = {
    Input: 1,
    Output: 2,
}

const TypeSlotEvent = {
    Connect: true,
    Disconnect: false,
}

const findNodeById = (graph, id) => {
    return graph?.getNodeById?.(id)
        ?? graph?._nodes?.find((node) => node.id == id)
}

const getOriginType = (node, linkInfo, app) => {
    if (!linkInfo) {
        return undefined
    }
    const originNode = findNodeById(node?.graph, linkInfo.origin_id)
        ?? findNodeById(app?.graph, linkInfo.origin_id)
    return originNode?.outputs?.[linkInfo.origin_slot]?.type
        ?? linkInfo.type
}

function getWorkflowTypes(app, currentNode) {
    const types = new Set([
        "*", "STRING", "INT", "FLOAT", "BOOLEAN", "IMAGE",
        "LATENT", "MASK", "NOISE", "SAMPLER", "SIGMAS",
        "GUIDER", "MODEL", "CLIP", "VAE", "CONDITIONING"
    ])
    const graphs = new Set([app?.graph, currentNode?.graph])
    graphs.forEach((graph) => {
        graph?._nodes?.forEach((node) => {
            node.inputs?.forEach((slot) => {
                if (slot?.type) types.add(slot.type)
            })
            node.outputs?.forEach((slot) => {
                if (slot?.type) types.add(slot.type)
            })
        })
    })
    return Array.from(types)
}

app.registerExtension({
    name: "Comfy.AnyCast",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData.name === "triXope AnyCast") {
            const onNodeCreated = nodeType.prototype.onNodeCreated
            nodeType.prototype.onNodeCreated = function () {
                const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined
                if (!this.widgets?.[0] || !this.outputs?.[0]) {
                    return r
                }
                const onWidgetChanged = this.widgets[0].callback
                const thisNode = this
                this.widgets[0].options.values = getWorkflowTypes(app, this)
                const output_type = thisNode.widgets[0].value
                thisNode.outputs[0].type = output_type
                thisNode.outputs[0].label = output_type
                thisNode.outputs[0].name = output_type
                this.widgets[0].callback = function () {
                    const me = onWidgetChanged ? onWidgetChanged.apply(this, arguments) : undefined
                    thisNode.widgets[0].options.values = getWorkflowTypes(app, thisNode)
                    const output_type = thisNode.widgets[0].value
                    thisNode.outputs[0].type = output_type
                    thisNode.outputs[0].label = output_type
                    thisNode.outputs[0].name = output_type
                    return me
                }
                return r
            }

            const onConfigure = nodeType.prototype.onConfigure
            nodeType.prototype.onConfigure = function () {
                const r = onConfigure ? onConfigure.apply(this, arguments) : undefined
                if (!this.widgets?.[0] || !this.outputs?.[0]) {
                    return r
                }
                this.widgets[0].options.values = getWorkflowTypes(app, this)
                const output_type = this.widgets[0].value
                this.outputs[0].type = output_type
                this.outputs[0].label = output_type
                this.outputs[0].name = output_type
                return r
            }

            const onConnectionsChange = nodeType.prototype.onConnectionsChange
            nodeType.prototype.onConnectionsChange = function (slotType, slot, event, link_info, data) {
                const r = onConnectionsChange ? onConnectionsChange.apply(this, arguments) : undefined
                if (slotType === TypeSlot.Input) {
                    if (!this.widgets?.[0] || !this.outputs?.[0]) {
                        return r
                    }
                    if (event === TypeSlotEvent.Connect && link_info) {
                        const origin_type = getOriginType(this, link_info, app)
                        this.widgets[0].options.values = getWorkflowTypes(app, this)
                        const output_type = this.widgets[0].value
                        this.outputs[0].type = output_type
                        this.outputs[0].label = output_type
                        this.outputs[0].name = origin_type ?? "*"
                    } else if (event === TypeSlotEvent.Disconnect) {
                        this.outputs[0].type = "*"
                        this.outputs[0].label = "*"
                        this.outputs[0].name = "*"
                    }
                }
                return r
            }
        }
    }
})