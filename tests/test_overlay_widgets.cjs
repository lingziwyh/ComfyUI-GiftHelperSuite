// Run using Node.js. Optionally pass saved workflow nodes as a JSON file.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const js = fs.readFileSync(require("node:path").join(__dirname, "../web/fast_bottom_fit_overlay_ui.js"), "utf8");
let ui;
vm.runInNewContext(js.replace(/^import .*;\r?\n/, ""), { app: { registerExtension: e => ui=e } });
const name = "FastBottomFitOverlay";
const controls = ["opacity","clip_if_too_tall","enable_packed_output","fade_frames","packed_size_mode","preset","fade_mode","top_fade_ratio","background_fade_ratio","rounded_rect_fade_ratio","rounded_corner_radius","center_scale","chunk_size"];
class GraphNode {}
ui.beforeRegisterNodeDef(GraphNode, { name });
function configure(values) {
    const n = new GraphNode();
    n.widgets = controls.map((name,i) => ({name, value:values[i] ?? 0}));
    n.onNodeCreated();
    n.onConfigure();
    return n;
}
const defaults = [1,true,true,0,"Original Size","Custom","Top Fade",.08,0,.16,.30,.8,2];
const sample = configure(defaults);
const preset = sample.widgets[5];
preset.value = "Low Coins";
preset.callback(preset.value);
assert.equal(sample.widgets[6].value, "Rounded Rect");
assert.equal(sample.widgets[11].value, .8);
assert.equal(sample.widgets[12].value, 2);
assert(!sample.widgets[12].disabled);
preset.value = "Custom";
preset.callback(preset.value);
assert.equal(sample.widgets[6].value, "Top Fade");
const legacy = ["opacity","clip_if_too_tall","enable_top_fade","top_fade_ratio","enable_packed_output","preset","background_fade_ratio","packed_size_mode","enable_rounded_rect_fade","rounded_rect_fade_ratio","rounded_corner_radius","center_scale"];
const old = {type:name, inputs:legacy.map(name=>({name, widget:{name},link:null})), widgets_values:[1,true,true,.03,true,"Naked-Eye 3D",.52,"Original Size",false,.16,.3,.73]};
const linked = structuredClone(old);
linked.inputs[2].link=5;
const other = {...structuredClone(old), type:"Unrelated"};
const kept = JSON.stringify([linked,other]);
ui.beforeConfigureGraph({nodes:[old,linked,other]});
assert.equal(JSON.stringify([linked,other]),kept);
assert.deepEqual(Array.from(old.widgets_values),[1,true,true,0,"Original Size","Custom","Top Fade",.03,.52,.16,.3,.73,0]);
const nodes=process.argv[2] ? JSON.parse(fs.readFileSync(process.argv[2],"utf8")) : [];
const counts = { modern:0, legacy:0, mid:0 };
for (const node of nodes) {
    const raw = JSON.stringify(node), original = node.widgets_values;
    const links = n=>JSON.stringify(n.inputs.map((s,index)=>[s.name,s.link,index]).filter(a=>a[1]!=null));
    const before=links(node);
    ui.beforeConfigureGraph({nodes:[node]});
    assert.equal(links(node),before);
    if (node.type==="GiftMid3DFast") {
        assert.equal(JSON.stringify(node),raw);counts.mid++;continue;
    }
    if (typeof original[4]==="boolean") {
        assert.equal(node.widgets_values.length,13);
        assert.equal(node.widgets_values[12],0);
        assert.equal(node.widgets_values[7],original[3]);
        assert.equal(node.widgets_values[2],original[4]);
        assert.equal(node.widgets_values[6],original[2]?"Top Fade":original[6]===true?"Rounded Rect":"None");
        counts.legacy++;
    } else {
        assert.equal(JSON.stringify(node),raw);counts.modern++;
    }
    const n=configure(node.widgets_values);
    assert.equal(n.widgets[12].value,node.widgets_values[12]??0);
    assert.equal(n.widgets[11].value,node.widgets_values[11]);
    const once=JSON.stringify(node);
    ui.beforeConfigureGraph({nodes:[node]});
    assert.equal(JSON.stringify(node),once);
}
console.log(JSON.stringify(counts));
