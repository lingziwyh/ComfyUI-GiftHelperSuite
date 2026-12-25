import { app } from "../../scripts/app.js";

// Change only the marked compositor in the mid-price workflow and only on a
// user preset change. Never override a saved scale when a graph is opened.
app.registerExtension({
    name: "GiftAdaptiveMattingV2.PresetScale",
    nodeCreated(node) {
        if (node.comfyClass !== "FastBottomFitOverlay" && node.type !== "FastBottomFitOverlay") return;
        const preset = node.widgets?.find(w => w.name === "preset");
        const scale = node.widgets?.find(w => w.name === "center_scale");
        if (!preset || !scale) return;
        const previous = preset.callback;
        preset.callback = function (value,...args) {
            const result = previous?.call(this,value,...args);
            if (node.properties?.giftV2ScaleLink === true) {
                const target = value === "Hybrid Naked-Eye 3D" ? 0.85 :
                    value === "Naked-Eye 3D" ? 1 : null;
                if (target !== null && scale.value !== target && !scale.disabled) {
                    scale.value = target;
                    scale.callback?.call(scale,target);
                    node.setDirtyCanvas?.(true,true);
                }
            }
            return result;
        };
    }
});
