# Gift Icon Auto Restore & Export

Node ID: `GiftIconAutoRestore`
Display name: `Gift Icon Auto Restore & Export`
Category: `GiftHelperSuite/Icon`

This node produces the three outputs used by the gift ICON workflow:

1. Preview on the bundled 1680 guide or an optional background.
2. Square 1280 RGBA ICON.
3. Square 168 RGBA ICON independently resized from the same composite.

## Quick start with BLACK ICON

Import [Gift_Black_Icon_BEN3.json](example_workflows/Gift_Black_Icon_BEN3.json).
Upload a black-background image at #10. The [BEN3 loader](docs/INSTALL_080.md)
at #8 uses the suite's own model implementation. Choose CPU there if needed.
Inspect the subject matte at #1 and the guide at #12. Save #7 and #11 as
transparent PNGs, or connect the two RGBA outputs of #3 to Save Image.

| Setting on #3 | BLACK ICON template |
| --- | --- |
| `fx_mode` / `fx_strength` / `alpha_cutoff` | `ae_auto` / 1 / 0 |
| `enable_edge_fade` / `edge_fade_shape` | true / `dual_layer` |
| `edge_guard_percent` / `edge_feather_percent` | 0 / 5.6 |
| `crop_padding` / `output_padding` | 0 / 8 |
| `target_size` / `thumbnail_size` | 1280 / 168 |
| `preview_scale` / `preview_canvas_size` | 1.06 / 1680 |

Existing workflows retain their original input order and default to
`legacy_auto` and `all_edges` when the new options are absent.

## Core inputs

- `subject_rgba` holds the straight foreground from `GiftChromaMasterPackRGBA`.
- `subject_mask` is the foreground alpha (1 means subject), for example the BEN3 mask.
- `original_black_image` contains the original subject and light effects on black.
- `preview_background` (optional): used only for the preview output. When it is not
  connected, the bundled 1680 px gift ICON guide background is used automatically.

## Full-frame light in BLACK ICON

Use `fx_mode=ae_auto` for a batch of black-background renders with different
gray levels. The template keeps `fx_strength=1` and `alpha_cutoff=0`.
To inspect the recovered light before edge protection, turn off
`enable_edge_fade` with no custom guard connected.
The two manual level widgets stay visible for compatibility.
This mode ignores them and logs the measured black point and gamma for each image.
The three inputs and the export path stay the same.

The node samples 60 perimeter tiles and excludes the subject, transparent pixels,
bright highlights and colored light. It estimates the noise ceiling from the
median and median absolute deviation of local 99th percentiles. Gamma is derived
from that ceiling to recover weak glow with a lower bound of 0.75 to limit excess
opacity. A one-step mask residue is cleared only where the light was removed.
The glow can extend beyond the subject mask.

Pure black, fewer than 16 usable tiles or inconsistent tile levels trigger
full recovery with black point 0 and gamma 1. Uniform gray haze and very dim
neutral light can look identical in one image. Use `ae_full` for manual control
on these exceptions.

### Manual levels

Set `fx_mode` to `ae_full` to perform Max RGB Unmult on the original image and
place the subject over that light with straight alpha inside this node. The
subject mask limits only the foreground. The manual black point applies across
the whole image, including when a bright subject touches the frame. The final
alpha cutoff applies after compositing. The selected edge shape determines
whether to feather the layers separately or together.

For the full glow use `fx_strength=1`, `unmult_black_point=0`,
`unmult_alpha_gamma=1`, `alpha_cutoff=0` and `enable_edge_fade=false`.
On lifted blacks, raise the black point just above the unwanted background
level and reduce gamma to recover faint light. The `fx_reach`,
`fx_edge_feather` and `min_effect_visibility` controls only affect legacy mode.

## Adaptive recovery in legacy_auto

Workflows without an explicit `fx_mode` keep this algorithm and its original defaults.

Non-zero Unmult alpha is not automatically valid content. The node follows the old
`#380` AE Unmult + normal Alpha Over behavior while controlling lifted black:

- estimates black level and noise amplitude from a narrow canvas-border sample;
- raises the effective Unmult black point only when the measured border noise requires it;
- converts max-RGB intensity into one continuous AE-style alpha curve, without a
  per-pixel visibility gate that could turn faint glow into a jagged contour;
- limits distant artifacts with a soft subject-shaped region while retaining continuous
  weak glow inside that region;
- composites the recovered effect with straight-alpha normal Alpha Over, matching the
  former AE node chain;
- evaluates the final edge again at 1280 and 168 using the half-step threshold of an
  8-bit PNG alpha channel.

`unmult_black_point = 0.105` matches the old #380 setup. `min_effect_visibility` is the
manual noise margin above the measured black floor. The automatic border-noise estimate
may raise the effective black point for noisy/compressed sources. Lower the black point
only when a genuinely useful dark effect disappears; raise it when faint haze expands
the crop.

## Separate subject and atmosphere with dual_layer

The BLACK ICON template uses `dual_layer` by default from v0.10.0.
For an existing workflow, enable `enable_edge_fade` on #3 and select
`edge_fade_shape=dual_layer` with `fx_mode=ae_auto`.
Select `bottom_natural` to switch back.
An attached `edge_guard_mask` overrides either built-in shape.

- The subject can extend past the circle. A cut at the bottom activates the
  same shallow hem curve as `bottom_natural`. Intact floating shapes skip
  the hem. Actual top or side cuts receive a small local fade capped at 2%.
- The atmosphere remains at full strength through 86% of the guide radius.
  It fades smoothly to zero at the circle. The original BEN3 mask excludes
  the subject from this light before the hem is softened. This prevents a
  second copy of the hem showing through. Semi-transparent edges contribute
  their uncovered fraction of light once.
- Both exports use the full source frame, centered inside `output_padding`.
  This keeps the circle aligned with the guide and disables tight cropping
  and `crop_padding` for this mode. Rectangular inputs keep their aspect
  ratio and the atmosphere also fades at the shorter dimension's boundaries.

Check #1 if a fan, plume or ribbon is missing. Any detail omitted by BEN3
is treated as atmosphere and can fade at the circle. Use `bottom_natural`
when an outer arc of light should extend beyond the guide.

## Natural lower edge and local edge protection in BLACK ICON

Use `enable_edge_fade=true`, `edge_fade_shape=bottom_natural`,
`edge_guard_percent=0` and `edge_feather_percent=5.6`. The node checks where
the subject matte reaches the source bottom. A cut subject keeps the original
frame, with its aspect ratio preserved. The fade follows a shallow curve that
shifts with the distribution of the contact areas. It widens near the sides.
Intact ribbons and light outside those areas can extend past the guide circle.
The outer square remains the limit.

For a subject clipped at the bottom, the node skips tight cropping and applies
the hem fade once before both exports. Continuous smoke or glow reaching the
bottom outside the subject extends the same curve without shifting its center.
Overlaps use the stronger fade once. A transparent gap stops the extension so
an isolated detail directly above the light stays intact.

If the subject floats above the bottom, light alone can trigger a local bottom
fade while retaining normal cropping and leaving the curved hem off. The top,
left and right edges are checked independently on the combined alpha after
light recovery and hem processing. Only cuts at the original image boundary
qualify. A continuous 3 by 3 patch above 2/255 activates a local fade, so a single
spark or a tight crop around a complete silhouette does not trigger it. On the
top and sides, the subject matte protects detached details behind transparent
gaps while keeping the fade smooth across sparse particles. The fade
uses 90% of the feather setting (about 5% at 5.6), relative to the fitted image's
short side. Each export applies the fade before padding, without refitting the
result. A custom guard mask overrides all built-in fades.

Adjacent cut spans meet along a rounded rectangle. The radius is 14% of
the fitted short side, measured inside the transparent padding. This matches
the corner markers on the built-in guide. Straight edges and isolated cuts
keep their original feather. At the two lower corners the side fade bends
into the existing hem without adding another horizontal fade. No additional
input, widget or change to existing BLACK ICON connections is needed.

At 1280 with 8 px padding, `preview_scale=1.06` fits the usable 1264 px into
the 1340 px outer square of the bundled 1680 guide. This zoom affects preview
only. Preview lines and the guide background never enter the RGBA exports.

## Bottom arc on the finished ICON

For a closer circular crop use `enable_edge_fade=true`, `edge_fade_shape=bottom_arc_safe`,
`edge_guard_percent=0` and `edge_feather_percent=4`. This gives a transition
about 51 px wide at 1280 and 7 px at 168. Increase the feather for a softer
transition or the guard to move the transparent boundary inward.

- `bottom_arc_safe` follows the inscribed circle at the lower sides. A second
  arc with twice the radius touches the actual hem. The two curves blend
  smoothly inside the guide, keeping more of a wide skirt without zooming the
  image or leaving a straight cutoff at the bottom.
- `bottom_arc` retains the earlier, more inset look. The entire circle moves
  up to touch the last visible row. Use 7.5% feather for the previous preset.

Both modes leave the top 70% unchanged.
The mask blends in between 70% and 78% of the image height and follows the
circle below that. Only opacity fades. Both sizes are processed after fitting
without a second crop, and the preview uses the resulting standard ICON.
Changing the preview zoom or background has no effect on the exports.

## Original canvas-edge safety fade

`enable_edge_fade` with `edge_fade_shape=all_edges` (the default for older workflows)
prevents a close-up arm, face, or object clipped by the source canvas
from becoming a straight hard ICON boundary.

The built-in matte is 1 in the main image area and smoothly reaches 0 only at the outer
canvas edge. Defaults:

- `edge_guard_percent = 0`: no fully rejected border band;
- `edge_feather_percent = 2.5`: only the outer 2.5% is softened (about 32 px at 1280);
- the central 95% is exactly unchanged.

Connect `edge_guard_mask` to override any generated matte. Its semantics are `1=keep`,
`0=fade`; it is automatically resized to the working canvas.

## Crop and resize behavior

- `dual_layer` keeps the original framing, as does `bottom_natural` when
  the subject is cut at the bottom. Both skip `crop_padding` in these cases.
- For other cases, the combined alpha of the subject and restored effects
  determines the crop bounds. Set `crop_padding = 0` for a tight crop.
- `output_padding = 8` leaves an 8 px transparent margin on the 1280 output; the 168
  margin is scaled proportionally (normally 1 px). Set it to 0 for a true edge fit.
- RGB is resized through premultiplied alpha to prevent black/grey color fringing.
- The long side is fitted to `target_size` and the short side is centered with transparent
  pixels.
- The 168 output is generated independently from the source crop or retained frame.

## Preview and performance

- The supplied 1680 x 1680 guide image is bundled in `assets` and cached after its first
  load. Connect `preview_background` only when a different preview background is needed.
- `preview_canvas_size = 1680` generates the standard guide preview.
- `performance_mode = auto` uses ComfyUI's CUDA device when available and otherwise uses
  CPU. Use `cpu` only for troubleshooting or low-VRAM systems.
- Resize antialiasing is enabled only for downscaling; transparent upscales avoid the
  expensive filter without changing the recovered-alpha curve.

## Legacy starting values

```text
fx_strength: 0.75
unmult_black_point: 0.105
fx_reach: 0.35
fx_edge_feather: 32
alpha_cutoff: 0.002
min_effect_visibility: 0.006
enable_edge_fade: true
edge_guard_percent: 0.0
edge_feather_percent: 2.5
crop_padding: 0
output_padding: 8
target_size: 1280
thumbnail_size: 168
preview_scale: 1.04
preview_canvas_size: 1680
performance_mode: auto
```
