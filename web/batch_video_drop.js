import { app } from "../../scripts/app.js";

// The native video element covers LiteGraph's dragover target. Forward file
// drops to the same ComfyUI uploader used by the node's file picker.
function bindPreview(node, container) {
    const accepts = (event) =>
        !app.canvas.read_only && typeof node.onDragDrop === "function" &&
        event.dataTransfer?.types.includes("Files");

    const clear = () => container.classList.remove("gift-video-drop");

    container.addEventListener("dragover", (event) => {
        if (!accepts(event)) return;
        event.preventDefault();
        event.stopPropagation();
        event.dataTransfer.dropEffect = "copy";
        container.classList.add("gift-video-drop");
    });
    container.addEventListener("dragleave", (event) => {
        if (!container.contains(event.relatedTarget)) clear();
    });
    container.addEventListener("drop", async (event) => {
        clear();
        if (!accepts(event)) return;
        event.preventDefault();
        event.stopPropagation();
        app.dragOverNode = null;
        const files = event.dataTransfer.files;
        const warn = (detail) => app.extensionManager.toast.add({
            severity: "warn", summary: "礼物视频｜批量读取", detail, life: 3500,
        });
        if (files.length !== 1) {
            warn("请一次拖入一个视频。");
            return;
        }

        const file = files[0];
        // Explorer can omit the MIME type for formats such as MKV.
        if ((!file.type || file.type === "application/octet-stream") &&
            /\.(mp4|m4v|mov|mkv|webm|avi|mpg|mpeg|wmv|ts|m2ts|3gp)$/i.test(file.name)) {
            const dataTransfer = new DataTransfer();
            dataTransfer.items.add(new File([file], file.name, {
                type: "video/" + file.name.split(".").pop().toLowerCase(),
                lastModified: file.lastModified,
            }));
            event = new DragEvent("drop", { dataTransfer });
        }
        if (!await node.onDragDrop(event)) warn("请拖入视频文件。");
    });
}

app.registerExtension({
    name: "GiftHelperSuite.BatchVideoDrop",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "GiftBatchVideoLoad") return;
        const addWidget = nodeType.prototype.addDOMWidget;
        nodeType.prototype.addDOMWidget = function (name, type, element, ...args) {
            const widget = addWidget.call(this, name, type, element, ...args);
            if (type === "video") bindPreview(this, element);
            return widget;
        };
    },
    setup() {
        const style = document.createElement("style");
        style.textContent = ".gift-video-drop { outline: 3px dashed #39ca97; outline-offset: -3px; }";
        document.head.append(style);
    },
});
