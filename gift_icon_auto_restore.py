"""One-node gift ICON restoration, tight crop, and standard exports.

The node is designed for the production path used by Gift Chroma Master:

    keyed subject RGBA + foreground alpha + original black-background render
        -> restore useful glow/translucency
        -> crop from the final alpha (not the solid subject mask)
        -> premultiplied-alpha resize and transparent square padding
        -> preview + 1280 RGBA + 168 RGBA

All public IMAGE values use ComfyUI's BHWC convention. Internal image work uses
BCHW tensors so PyTorch interpolation behaves consistently for RGB and alpha.
"""

from __future__ import annotations

import logging
import math
import pathlib
from typing import Optional

import torch
import torch.nn.functional as F

from .ae_rgba_tools import AEAlphaOverRGBA, AEUnmultRGBA
from .gift_chroma_master.core.utils import image_bhwc_to_bchw, mask_to_bchw


CATEGORY = "GiftHelperSuite/Icon"
_PREVIEW_BACKGROUND_CPU: Optional[torch.Tensor] = None
_EDGE_SHAPES = ("all_edges", "bottom_arc", "bottom_arc_safe", "bottom_natural", "dual_layer")
_LIGHT_FADE_START = 0.86  # Fraction of the radius of the guide's inscribed circle.
_NATURAL_HEM_RISE = 0.073
_NATURAL_CORNER_RADIUS = 0.14  # Approximate corner markers on the 1340 px preview guide.


def _float(default, minimum, maximum, step=0.01, *, advanced=False, tooltip=None):
    options = {"default": default, "min": minimum, "max": maximum, "step": step}
    if advanced:
        options["advanced"] = True
    if tooltip:
        options["tooltip"] = tooltip
    return ("FLOAT", options)


def _int(default, minimum, maximum, step=1, *, advanced=False, tooltip=None):
    options = {"default": default, "min": minimum, "max": maximum, "step": step}
    if advanced:
        options["advanced"] = True
    if tooltip:
        options["tooltip"] = tooltip
    return ("INT", options)


def _match_batch(tensor: torch.Tensor, batch: int, name: str) -> torch.Tensor:
    if int(tensor.shape[0]) == batch:
        return tensor
    if int(tensor.shape[0]) == 1:
        return tensor.expand(batch, *tensor.shape[1:])
    raise ValueError(f"{name} batch must be 1 or {batch}; got {tensor.shape[0]}")


def _resolve_processing_device(image: torch.Tensor, mode: str) -> torch.device:
    policy = str(mode).strip().lower()
    if policy not in ("auto", "cuda", "cpu"):
        raise ValueError("performance_mode must be auto, cuda, or cpu")
    if policy == "cpu":
        return torch.device("cpu")
    if policy == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA acceleration was requested but CUDA is unavailable")
        return image.device if image.device.type == "cuda" else torch.device(
            "cuda", torch.cuda.current_device()
        )
    if image.device.type == "cuda":
        return image.device
    try:
        import comfy.model_management as model_management

        comfy_device = torch.device(model_management.get_torch_device())
        return comfy_device if comfy_device.type == "cuda" else torch.device("cpu")
    except (ImportError, AttributeError, RuntimeError, TypeError):
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")


def _interpolate(
    tensor: torch.Tensor,
    size: tuple[int, int],
    *,
    mode: str = "bilinear",
) -> torch.Tensor:
    if tuple(tensor.shape[-2:]) == tuple(size):
        return tensor
    kwargs = {"size": size, "mode": mode}
    if mode in ("bilinear", "bicubic"):
        kwargs["align_corners"] = False
        # Antialiasing is useful for reduction but expensive and unnecessary
        # for enlargement. The old implementation enabled it for every 1280
        # and preview upscale, which dominated CPU execution time.
        if size[0] < tensor.shape[-2] or size[1] < tensor.shape[-1]:
            kwargs["antialias"] = True
    try:
        return F.interpolate(tensor, **kwargs)
    except TypeError:
        kwargs.pop("antialias", None)
        return F.interpolate(tensor, **kwargs)


def _auto_unmult_levels(
    source: torch.Tensor, subject_alpha: torch.Tensor
) -> tuple[float, float]:
    """Estimate a black point and light-alpha gamma for one CHW image."""
    # Sample the perimeter of a 16x16 grid. Nearest preserves the noise peaks
    # and samples a differently sized subject matte at the same positions.
    def perimeter(image):
        small = F.interpolate(image[None], size=(256, 256), mode="nearest-exact")[0]
        tiles = small.reshape(-1, 16, 16, 16, 16).transpose(2, 3)
        border = torch.cat(
            (tiles[:, 0], tiles[:, -1], tiles[:, 1:-1, 0], tiles[:, 1:-1, -1]), dim=1
        )
        return border.flatten(2)

    samples = torch.cat((perimeter(source), perimeter(subject_alpha)), dim=0).float().cpu()
    rgb = samples[:3] * 255.0
    peak = rgb.amax(dim=0)
    # Reject subject, invisible source RGB, highlights and colored light.
    valid = (samples[-1] <= 0.02) & (peak <= 40) & (peak - rgb.amin(dim=0) <= 6.0001)
    if source.shape[0] == 4:
        valid &= samples[3] >= 0.98
    usable = valid.float().mean(dim=1) >= 0.75
    if usable.sum() < 16:
        return 0.0, 1.0

    levels = peak.masked_fill(~valid, torch.nan)[usable]
    centers, highs = torch.nanquantile(levels, levels.new_tensor([0.5, 0.99]), dim=1)
    low, center, high = torch.quantile(centers, centers.new_tensor([0.1, 0.5, 0.9])).tolist()
    if center < 0.5 or high - low > 10:
        # Pure black or inconsistent dark regions. Favor faint light over clipping.
        return 0.0, 1.0
    # A local 99th percentile captures noise. Median and MAD across tiles
    # prevent a few bright edges or small stars from lifting the whole floor.
    typical = highs.median()
    noise_limit = typical + 3.0 * (highs - typical).abs().median()
    # Allow for one float32 rounding step at the threshold on GPU. Even an
    # invisible residual alpha can otherwise change the initial crop bounds.
    black = math.ceil(min(float(noise_limit), center + 10.0) - 1e-4) / 255.0 + 1e-7
    # Solve ((t - black) / (1 - black)) ** gamma = t. Recover the brightness
    # of glow above this anchor without making it too opaque on light backgrounds.
    anchor = max(0.10, 2.0 * black)
    gamma = math.log(anchor) / math.log((anchor - black) / (1.0 - black))
    return black, max(0.75, min(1.0, gamma))


def _estimate_black_statistics(intensity: torch.Tensor) -> tuple[float, float]:
    """Estimate the black floor and visible noise amplitude from the canvas border."""
    height, width = intensity.shape
    band = max(2, int(round(min(height, width) * 0.03)))
    border = torch.cat(
        (
            intensity[:band].reshape(-1),
            intensity[-band:].reshape(-1),
            intensity[:, :band].reshape(-1),
            intensity[:, -band:].reshape(-1),
        )
    ).float()
    median = torch.quantile(border, 0.50)
    high = torch.quantile(border, 0.90)
    mad = torch.quantile(torch.abs(border - median), 0.50) * 1.4826
    noise = torch.maximum(mad, (high - median).clamp_min(0.0))
    # A small automatic offset handles quantization around pure black without
    # imposing the old fixed 0.01 floor that could erase legitimate faint glow.
    floor = median + torch.maximum(noise * 0.50, median.new_tensor(1.0 / 1024.0))
    return (
        float(floor.clamp(0.0, 0.20).item()),
        float(noise.clamp(0.0, 0.20).item()),
    )


def _smoothstep(value: torch.Tensor, low: float, high: float) -> torch.Tensor:
    span = max(float(high) - float(low), 1.0e-6)
    t = ((value - float(low)) / span).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _procedural_edge_guard(
    height: int,
    width: int,
    margin_percent: float,
    feather_percent: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a soft rounded-rectangle keep mask: 1=center, 0=canvas edge."""
    reference = float(min(height, width))
    margin = reference * max(0.0, float(margin_percent)) / 100.0
    feather = max(1.0, reference * max(0.0, float(feather_percent)) / 100.0)
    y = torch.arange(height, device=device, dtype=dtype)
    x = torch.arange(width, device=device, dtype=dtype)
    y_distance = torch.minimum(y, (height - 1) - y)
    x_distance = torch.minimum(x, (width - 1) - x)
    y_ramp = _smoothstep(y_distance, margin, margin + feather)
    x_ramp = _smoothstep(x_distance, margin, margin + feather)
    # Multiplication makes both axes participate at a corner, producing the
    # rounded soft shape used by the former hand-authored safety matte.
    return (y_ramp[:, None] * x_ramp[None, :]).clamp(0.0, 1.0)


def _feather_bottom_arc(
    rgba: torch.Tensor, margin_percent: float, feather_percent: float, *, fit_guide: bool = False
) -> None:
    """Apply the ICON guide's lower arc to a fitted square in place, in straight alpha."""
    size = rgba.shape[-1]
    alpha = rgba[3]
    coord = torch.arange(size, device=rgba.device, dtype=torch.float32)
    radius = (size - 1) * 0.5
    # A wide crop can leave a transparent gap below a flat, clipped hem.
    bottom = torch.where(alpha.amax(dim=1) > 0.5 / 255.0, coord, 0.0).amax()
    start = int(0.70 * (size - 1))
    rows = coord[start:, None]
    x_squared = (coord[None, :] - radius).square()
    margin = size * float(margin_percent) / 100.0
    width = max(1.0, size * float(feather_percent) / 100.0)
    if fit_guide:
        # Preserve the inscribed circle at the sides. A shallower arc tangent
        # to the hem closes the gap in the middle without a horizontal cut.
        guide = radius - torch.sqrt(x_squared + (rows - radius).square())
        hem_radius = 2.0 * radius
        hem = hem_radius - torch.sqrt(x_squared + (rows - bottom + hem_radius).square())
        # A smooth minimum rounds the junction and stays inside both arcs.
        join = (size - 1 - bottom).clamp(min=1e-4, max=width)
        overlap = (join - (guide - hem).abs()).clamp_min(0.0)
        inside = torch.minimum(guide, hem) - overlap.square() / (4.0 * join)
    else:
        y = rows - (bottom - radius)
        inside = radius - torch.sqrt(x_squared + y.square())
    arc = _smoothstep(inside, margin, margin + width)
    # Ease in at the lower sides so neither the top nor the side glow is
    # clipped by a full circular mask. Never re-fit after this operation.
    blend = _smoothstep(rows / (size - 1), 0.70, 0.78)
    keep = 1.0 - blend * (1.0 - arc)
    # The fitted canvas belongs to this export. Work on its lower strip only.
    alpha[start:].mul_(keep)
    rgba[:3, start:].masked_fill_(keep[None] == 0, 0.0)


def _edge_contact_profile(strip: torch.Tensor, radius: int) -> Optional[torch.Tensor]:
    """Locate continuous 3x3 cuts. Ignore single sparks and one-pixel matte residue."""
    if min(strip.shape) < 3:
        return None
    profile = strip.amin(dim=0).float()
    hit = (profile > 2.0 / 255.0).float()[None, None]
    hit = -F.max_pool1d(-F.pad(hit, (1, 1)), 3, 1)
    if not bool(hit.any()):
        return None
    # Extend just past each cut, then soften its two ends along the edge.
    hit = F.max_pool1d(hit, 2 * radius + 1, 1, radius)
    blur = radius // 2
    return F.avg_pool1d(hit, 2 * blur + 1, 1, blur, count_include_pad=False)


def _connected_to_edge(strip: torch.Tensor, edge: str) -> torch.Tensor:
    """Keep the soft ends of a cut, but stop before a separate silhouette."""
    vertical = edge in ("left", "right")
    values = strip.T if vertical else strip
    reverse = edge in ("right", "bottom")
    if reverse:
        values = values.flip(0)
    connected = (values <= 0).cumsum(dim=0, dtype=torch.int32) == 0
    if edge != "bottom":
        # The top and side profiles spread a little past the cut. A clear
        # leading pixel there is part of the taper, not an internal gap.
        touches = values[:3].amin(dim=0) > 2.0 / 255.0
        connected = connected | ~touches
    if reverse:
        connected = connected.flip(0)
    return connected.T if vertical else connected


def _natural_bottom_alpha(
    alpha: torch.Tensor, subject: torch.Tensor, margin_percent: float, feather_percent: float
) -> Optional[torch.Tensor]:
    """Let the subject define the hem and extend it across clipped bottom light."""
    height, width = alpha.shape
    # Test the subject before light recovery. Isolated sparks and faint matte
    # residue must not reposition a free-standing ICON or trigger a fade.
    contact = subject[-min(3, subject.shape[0]):].amin(dim=0).float()[None, None]
    window = max(1, round(subject.shape[1] * 0.004))
    contact = F.avg_pool1d(contact, 2 * window + 1, 1, window, count_include_pad=False)
    contact = _smoothstep(contact, 0.15, 0.45)
    # Test on the actual output grid. A thin contact can disappear when
    # downsampling the mask, leaving a zero denominator for the centroid.
    contact = F.interpolate(contact, size=width, mode="linear", align_corners=False)
    if not bool((contact >= 0.5).any()):
        return None
    # Give sloping fabric room to travel sideways as it rises from the cut.
    # Leave separate, intact silhouettes outside these spans alone.
    reach = max(1, round(width * 0.045))
    support = F.max_pool1d(contact, 2 * reach + 1, 1, reach)
    blur = max(1, reach // 2)
    support = F.avg_pool1d(support, 2 * blur + 1, 1, blur, count_include_pad=False)[0, 0]
    x = (torch.arange(width, device=alpha.device, dtype=torch.float32) + 0.5) / width
    weight = contact[0, 0]
    center = 0.5 + ((weight * (x - 0.5)).sum() / weight.sum() * 0.5).clamp(-0.08, 0.08)
    # Two shallow shoulders meet with a horizontal tangent. Follow the weight
    # of the cut rather than clipping the sides to the preview circle.
    u = (x - center).abs() / torch.where(x < center, center, 1.0 - center)
    side = float(min(height, width))
    inset = side * float(margin_percent) / 100.0
    feather = max(1.0, side * float(feather_percent) / 100.0)
    # Ease the slope at both ends. A circular or quadratic cut keeps getting
    # steeper toward the outer corners and takes away the flared fabric.
    shoulder_height = side * _NATURAL_HEM_RISE
    rise = shoulder_height * _smoothstep(u, 0.0, 1.0)
    softness = feather * (1.0 + 0.5 * _smoothstep(u, 0.48, 1.0))
    depth = min(height, math.ceil(inset + shoulder_height + feather * 1.5) + 1)
    y = torch.arange(depth - 1, -1, -1, device=alpha.device, dtype=torch.float32)[:, None]
    fade = _smoothstep((y - rise - inset) / softness, 0.0, 1.0)
    # Recover smoke outside the subject's cut spans without shifting the arc
    # center, extending the framing or fading any overlapping span twice.
    spill = _edge_contact_profile(alpha[-3:] * (1.0 - support), max(2, round(side * 0.018)))
    if spill is not None:
        extended = torch.maximum(support, spill[0, 0])
        support = torch.where(_connected_to_edge(alpha[-depth:], "bottom"), extended, support)
    keep = 1.0 - support * (1.0 - fade)
    result = alpha.clone()
    result[-depth:].mul_(keep)
    return result


def _natural_edge_contacts(
    alpha: torch.Tensor, bounds: tuple[int, int, int, int], *, hem_strip: Optional[torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Find original edge cuts, including bottom light when no hem was needed."""
    y0, y1, x0, x1 = bounds
    height, width = alpha.shape
    contacts = {}
    # A tight crop can put a complete object on an export edge. Only inspect
    # edges that were already present in the source, before any fitting.
    for edge, at_border, strip, start, end in (
        ("top", y0 == 0, alpha[:3], x0, x1),
        ("bottom", hem_strip is None and y1 == height, alpha[-3:], x0, x1),
        ("left", x0 == 0, alpha[:, :3].T, y0, y1),
        ("right", x1 == width, alpha[:, -3:].T, y0, y1),
    ):
        if not at_border:
            continue
        hit = _edge_contact_profile(strip, max(2, round(min(height, width) * 0.018)))
        if hit is not None:
            contacts[edge] = hit[..., start:end]
    if hem_strip is not None and ("left" in contacts or "right" in contacts):
        # The original bottom identifies the join even where the hem is now transparent.
        hit = _edge_contact_profile(hem_strip, max(2, round(min(height, width) * 0.018)))
        if hit is not None:
            contacts["hem"] = hit[..., x0:x1]
    return contacts


def _feather_natural_edges(
    rgba: torch.Tensor, subject: torch.Tensor, contacts: dict[str, torch.Tensor],
    margin_percent: float, feather_percent: float,
) -> None:
    """Join adjacent cuts with round corners inside the fitted content, excluding padding."""
    side = min(rgba.shape[-2:])
    inset = side * float(margin_percent) / 100.0
    feather = max(1.0, 0.9 * side * float(feather_percent) / 100.0)
    depth = min(side, math.ceil(inset + feather))
    dist = torch.arange(depth, device=rgba.device, dtype=torch.float32)[:, None]
    fade = _smoothstep(dist, inset, inset + feather)
    guard = torch.ones_like(rgba[3])
    # Only the subject matte can identify a separate solid silhouette. Gaps
    # between dim particles must not interrupt the ramp on a continuous glow.
    matte = F.interpolate(
        subject[None, None].float(), size=guard.shape, mode="bilinear", align_corners=False
    )[0, 0]
    weights = {}
    for edge, contact in contacts.items():
        vertical = edge in ("left", "right")
        length = guard.shape[0] if vertical else guard.shape[1]
        weight = F.interpolate(contact, size=length, mode="linear", align_corners=False)[0, 0]
        weights[edge] = weight
        if edge == "hem":
            continue  # Already feathered before resizing. Only round the join.
        reverse = edge in ("right", "bottom")
        region = slice(-depth, None) if reverse else slice(0, depth)
        index = (slice(None), region) if vertical else (region, slice(None))
        strip = guard[index]
        keep = 1.0 - weight * (1.0 - (fade.flip(0) if reverse else fade))
        keep = keep.T if vertical else keep
        connected = _connected_to_edge(rgba[3][index], edge)
        detached = 1.0 if edge == "bottom" else keep + (1.0 - keep) * matte[index]
        keep = torch.where(connected, keep, detached)
        torch.minimum(strip, keep, out=strip)

    # In a corner the distance to a rounded rectangle is R - hypot(R-x,R-y).
    # Work only in the small boxes where two original cut spans overlap.
    radius = min(side * 0.5, inset + side * _NATURAL_CORNER_RADIUS)
    n = math.ceil(radius)
    x = torch.arange(n, device=rgba.device, dtype=torch.float32)[None, :]
    for horizontal in ("top", "bottom", "hem"):
        if horizontal not in weights:
            continue
        rise = side * _NATURAL_HEM_RISE if horizontal == "hem" else 0.0
        rows = min(side, math.ceil(radius + rise))
        ys = slice(0, rows) if horizontal == "top" else slice(-rows, None)
        y = torch.arange(rows, device=rgba.device, dtype=torch.float32)
        if horizontal != "top":
            y = y.flip(0)
        y = y[:, None] - rise
        if horizontal == "hem":
            # Follow the half-opacity contour through the tail of the existing
            # hem. This also keeps the normalization below away from zero.
            y = y.clamp_min(inset + 0.5 * min(feather, radius - inset))
        distance = radius - torch.hypot(radius - x, radius - y)
        curve = _smoothstep(distance, inset, inset + feather)
        if horizontal == "hem":
            # Apply only the additional bend. At the horizontal tangent this
            # ratio is 1, leaving the original curved fade unchanged.
            curve = curve / _smoothstep(y, inset, inset + feather)
        for vertical in ("left", "right"):
            if vertical not in weights:
                continue
            xs = slice(0, n) if vertical == "left" else slice(-n, None)
            joint = torch.minimum(weights[vertical][ys, None], weights[horizontal][None, xs])
            rounded = curve if vertical == "left" else curve.flip(1)
            keep = 1.0 - joint * (1.0 - rounded)
            alpha = rgba[3, ys, xs]
            connected = _connected_to_edge(alpha, vertical)
            if horizontal == "top":
                connected = connected & _connected_to_edge(alpha, horizontal)
            keep = torch.where(connected, keep, keep + (1.0 - keep) * matte[ys, xs])
            if horizontal == "bottom":
                keep = torch.where(_connected_to_edge(alpha, horizontal), keep, 1.0)
            corner = guard[ys, xs]
            torch.minimum(corner, keep, out=corner)
    rgba[3].mul_(guard)
    rgba[:3].masked_fill_(guard[None] == 0, 0.0)


def _optional_mask_to_bchw(
    mask: torch.Tensor,
    *,
    batch: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    """Normalize an optional mask and resize it to the working canvas."""
    if not isinstance(mask, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    value = mask
    if value.ndim == 2:
        value = value[None, None]
    elif value.ndim == 3:
        value = value[:, None]
    elif value.ndim == 4 and value.shape[-1] == 1:
        value = value.permute(0, 3, 1, 2)
    elif value.ndim == 4 and value.shape[1] == 1:
        pass
    else:
        raise ValueError(
            f"{name} must be [H,W], [B,H,W], [B,1,H,W], or [B,H,W,1]"
        )
    value = value.to(device=device, dtype=dtype)
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains NaN or infinite values")
    value = _match_batch(value, batch, name)
    return _interpolate(value, (height, width)).clamp(0.0, 1.0)


def _soft_expand(mask: torch.Tensor, expand_pixels: float, feather_pixels: float) -> torch.Tensor:
    """Expand a 2D mask on a bounded working grid, then feather its boundary."""
    height, width = mask.shape
    scale = min(1.0, 384.0 / max(height, width))
    small_h = max(16, int(round(height * scale)))
    small_w = max(16, int(round(width * scale)))
    small = _interpolate(mask[None, None], (small_h, small_w))[0, 0]

    radius = max(0, int(round(float(expand_pixels) * scale)))
    max_radius = max(0, (min(small_h, small_w) - 1) // 2)
    radius = min(radius, max_radius)
    if radius:
        expanded = F.max_pool2d(
            small[None, None],
            kernel_size=radius * 2 + 1,
            stride=1,
            padding=radius,
        )[0, 0]
    else:
        expanded = small

    feather = max(0, int(round(float(feather_pixels) * scale)))
    feather = min(feather, max_radius)
    if feather:
        softened = F.avg_pool2d(
            expanded[None, None],
            kernel_size=feather * 2 + 1,
            stride=1,
            padding=feather,
        )[0, 0]
        expanded = torch.maximum(expanded, softened)
    return _interpolate(expanded[None, None], (height, width))[0, 0].clamp(0.0, 1.0)


def _bounds(mask: torch.Tensor, threshold: float) -> Optional[tuple[int, int, int, int]]:
    coordinates = torch.nonzero(mask > float(threshold), as_tuple=False)
    if coordinates.numel() == 0:
        return None
    return (
        int(coordinates[:, 0].min().item()),
        int(coordinates[:, 0].max().item()) + 1,
        int(coordinates[:, 1].min().item()),
        int(coordinates[:, 1].max().item()) + 1,
    )


def _normal_over(
    subject_rgb: torch.Tensor,
    subject_alpha: torch.Tensor,
    effect_rgb: torch.Tensor,
    effect_alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """AE Alpha Over compatible normal blend for two straight-alpha CHW layers."""
    subject_a = subject_alpha.unsqueeze(0)
    effect_a = effect_alpha.unsqueeze(0)
    output_alpha = effect_a + subject_a - effect_a * subject_a
    output_premult = (
        effect_rgb * effect_a
        + subject_rgb * subject_a * (1.0 - effect_a)
    )
    output_rgb = torch.where(
        output_alpha > 1.0e-6,
        output_premult / output_alpha.clamp_min(1.0e-6),
        torch.zeros_like(output_premult),
    )
    return output_rgb.clamp(0.0, 1.0), output_alpha[0].clamp(0.0, 1.0)


def _resize_rgba_exact(rgba: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resize CHW straight RGBA through premultiplied color to prevent dark fringes."""
    if tuple(rgba.shape[-2:]) == (height, width):
        return rgba
    alpha = rgba[3:4].clamp(0.0, 1.0)
    premultiplied = rgba[:3].clamp(0.0, 1.0) * alpha
    reducing = height < rgba.shape[-2] or width < rgba.shape[-1]
    color_mode = "area" if reducing else "bicubic"
    alpha_mode = "area" if reducing else "bilinear"
    resized_premult = _interpolate(
        premultiplied[None], (height, width), mode=color_mode
    )[0].clamp(0.0, 1.0)
    resized_alpha = _interpolate(alpha[None], (height, width), mode=alpha_mode)[0].clamp(0.0, 1.0)
    resized_rgb = torch.where(
        resized_alpha > 1.0e-6,
        resized_premult / resized_alpha.clamp_min(1.0e-6),
        torch.zeros_like(resized_premult),
    )
    return torch.cat((resized_rgb.clamp(0.0, 1.0), resized_alpha), dim=0)


def _guide_light_mask(height: int, width: int, device: torch.device) -> torch.Tensor:
    """Map the square guide back to the source, excluding export padding."""
    radius = max(0.5, (max(height, width) - 1) * 0.5)
    y = torch.arange(height, device=device, dtype=torch.float32) - (height - 1) * 0.5
    x = torch.arange(width, device=device, dtype=torch.float32) - (width - 1) * 0.5
    distance = torch.hypot(y[:, None], x[None, :]) / radius
    # On non-square inputs the shorter dimension can cut through the circle.
    # Taper there too, without stretching the circle into an ellipse.
    if height != width and min(height, width) > 1:
        short = y[:, None] if height < width else x[None, :]
        distance = torch.maximum(distance, short.abs() * (2.0 / (min(height, width) - 1)))
    return 1.0 - _smoothstep(distance, _LIGHT_FADE_START, 1.0)


def _dual_layer_over(
    subject: torch.Tensor, mask: torch.Tensor, light_rgb: torch.Tensor, light_alpha: torch.Tensor,
    margin_percent: float, feather_percent: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the original BEN3 holdout independent of the foreground's new hem."""
    height, width = light_alpha.shape
    subject = _resize_rgba_exact(subject, height, width)
    reducing = height < mask.shape[0] or width < mask.shape[1]
    mask = _interpolate(
        mask[None, None], (height, width), mode="area" if reducing else "bilinear"
    )[0, 0].clamp(0.0, 1.0)
    matte = subject[3]
    hem = _natural_bottom_alpha(matte, matte, margin_percent, feather_percent)
    front = matte if hem is None else hem
    # Only genuine subject cuts need a narrow top/side guard. Light never
    # triggers it, and the bottom already has its own contact test above.
    contacts = _natural_edge_contacts(matte, (0, height, 0, width), hem_strip=None)
    contacts.pop("bottom", None)
    if contacts:
        layer = torch.cat((subject[:3], front[None]), dim=0)
        _feather_natural_edges(layer, matte, contacts, margin_percent, min(feather_percent, 2.0))
        front = layer[3]

    # Unmult includes the original subject. Reserve its coverage BEFORE
    # feathering so reducing the hem reveals transparency, not a second hem.
    # 'back' already accounts for occlusion. Applying normal-over again
    # would attenuate translucent hair and fabric twice.
    circle = _guide_light_mask(height, width, light_alpha.device)
    back = light_alpha * circle * (1.0 - mask)
    alpha = front + back
    premult = subject[:3] * front[None] + light_rgb * back[None]
    rgb = torch.where(alpha[None] > 1.0e-6, premult / alpha[None].clamp_min(1.0e-6), 0.0)
    return rgb.clamp(0.0, 1.0), alpha.clamp(0.0, 1.0)


def _fit_rgba_to_square(
    rgba: torch.Tensor, size: int, padding: int, *,
    contacts=None, subject=None, margin_percent=0.0, feather_percent=0.0,
) -> torch.Tensor:
    """Scale the long side into a transparent square and center the short side."""
    usable = int(size) - 2 * int(padding)
    if usable <= 0:
        raise ValueError("icon padding must leave at least one usable pixel")
    height, width = map(int, rgba.shape[-2:])
    scale = usable / float(max(height, width))
    new_h = max(1, min(usable, int(round(height * scale))))
    new_w = max(1, min(usable, int(round(width * scale))))
    resized = _resize_rgba_exact(rgba, new_h, new_w)
    canvas = torch.zeros((4, int(size), int(size)), device=rgba.device, dtype=rgba.dtype)
    top = (int(size) - new_h) // 2
    left = (int(size) - new_w) // 2
    fitted = canvas[:, top : top + new_h, left : left + new_w]
    fitted.copy_(resized)
    if contacts:
        _feather_natural_edges(fitted, subject, contacts, margin_percent, feather_percent)
    return canvas


def _refit_visible_rgba(
    rgba: torch.Tensor,
    size: int,
    visibility_threshold: float,
    padding: int,
) -> torch.Tensor:
    """Re-fit after resampling so 8-bit-invisible tails cannot define the edge."""
    result = rgba
    for _ in range(2):
        visible = _bounds(result[3], float(visibility_threshold))
        if visible is None:
            return result
        y_min, y_max, x_min, x_max = visible
        long_edge_is_fitted = (
            (y_min == int(padding) and y_max == int(size) - int(padding))
            or (x_min == int(padding) and x_max == int(size) - int(padding))
        )
        if long_edge_is_fitted:
            return result
        result = _fit_rgba_to_square(
            result[:, y_min:y_max, x_min:x_max],
            int(size),
            int(padding),
        )
    return result


def _checkerboard(
    batch: int,
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    tile = max(8, min(height, width) // 32)
    y = torch.arange(height, device=device)[:, None] // tile
    x = torch.arange(width, device=device)[None, :] // tile
    pattern = ((x + y) % 2).to(dtype=dtype)
    low = torch.full_like(pattern, 0.18)
    high = torch.full_like(pattern, 0.32)
    rgb = torch.where(pattern.bool(), high, low)[None, None].expand(batch, 3, -1, -1)
    return rgb.contiguous()


def _builtin_preview_background(
    size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Load the bundled 1680 guide once, then reuse its cached CPU tensor."""
    global _PREVIEW_BACKGROUND_CPU
    if _PREVIEW_BACKGROUND_CPU is None:
        asset = pathlib.Path(__file__).resolve().parent / "assets" / "gift_icon_preview_guide.png"
        try:
            import numpy as np
            from PIL import Image

            with Image.open(asset) as image:
                array = np.asarray(image.convert("RGB")).copy()
            _PREVIEW_BACKGROUND_CPU = (
                torch.from_numpy(array)
                .to(dtype=torch.float32)
                .div_(255.0)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .contiguous()
            )
        except (FileNotFoundError, ImportError, OSError, ValueError):
            _PREVIEW_BACKGROUND_CPU = torch.empty(0)
    if _PREVIEW_BACKGROUND_CPU.numel() == 0:
        return _checkerboard(1, int(size), int(size), device=device, dtype=dtype)
    background = _PREVIEW_BACKGROUND_CPU.to(device=device, dtype=dtype)
    if tuple(background.shape[-2:]) != (int(size), int(size)):
        background = _interpolate(background, (int(size), int(size)))
    return background


def _preview_composite(
    icons: torch.Tensor,
    preview_background: Optional[torch.Tensor],
    preview_scale: float,
    preview_canvas_size: int,
) -> torch.Tensor:
    """Center RGBA icons over a user background or a generated checkerboard."""
    batch, _, icon_h, icon_w = icons.shape
    if preview_background is None:
        background = _builtin_preview_background(
            int(preview_canvas_size),
            device=icons.device,
            dtype=icons.dtype,
        )
        background = background.expand(batch, -1, -1, -1)
    else:
        background, background_alpha = image_bhwc_to_bchw(preview_background)
        background = _match_batch(background, batch, "preview_background").to(
            device=icons.device, dtype=icons.dtype
        )
        if background_alpha is not None:
            background_alpha = _match_batch(
                background_alpha, batch, "preview_background alpha"
            ).to(device=icons.device, dtype=icons.dtype)
            background = background * background_alpha

    out = background.clone()
    background_h, background_w = map(int, out.shape[-2:])
    requested = max(1, int(round(max(icon_h, icon_w) * float(preview_scale))))
    display_size = min(requested, background_h, background_w)
    for index in range(batch):
        icon = _resize_rgba_exact(icons[index], display_size, display_size)
        top = (background_h - display_size) // 2
        left = (background_w - display_size) // 2
        alpha = icon[3:4]
        region = out[index, :, top : top + display_size, left : left + display_size]
        out[index, :, top : top + display_size, left : left + display_size] = (
            icon[:3] * alpha + region * (1.0 - alpha)
        )
    return out.clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()


class GiftIconAutoRestore:
    """Restore black-background FX and emit production-ready gift ICON files."""

    CATEGORY = CATEGORY
    FUNCTION = "restore_and_export"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("preview", "icon_1280_rgba", "icon_168_rgba")
    OUTPUT_TOOLTIPS = (
        "ICON composited over preview_background or the bundled ICON guide.",
        "Straight RGBA fitted to target_size. dual_layer preserves the source framing.",
        "Straight RGBA thumbnail using the same framing as the standard ICON.",
    )
    DESCRIPTION = (
        "Restore light from the original black render and export transparent ICONs. "
        "ae_auto estimates black point and gamma per image. ae_full uses manual levels. "
        "legacy_auto preserves the original adaptive recovery."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "subject_rgba": (
                    "IMAGE",
                    {"tooltip": "Straight RGB or RGBA subject, e.g. Gift Chroma Master Pack RGBA."},
                ),
                "subject_mask": (
                    "MASK",
                    {"tooltip": "Gift Chroma Master foreground alpha: 1=subject, 0=transparent."},
                ),
                "original_black_image": (
                    "IMAGE",
                    {"tooltip": "Original black-background subject + glow image before Klein."},
                ),
                "fx_strength": _float(
                    0.75,
                    0.0,
                    2.0,
                    0.05,
                    tooltip="Opacity of the automatically recovered glow/effect layer.",
                ),
                "unmult_black_point": _float(
                    0.105,
                    0.0,
                    0.50,
                    0.001,
                    tooltip=(
                        "Ignored in ae_auto. ae_full uses this directly. Use 0 for pure black. "
                        "legacy_auto may raise it based on border noise."
                    ),
                ),
                "fx_reach": _float(
                    0.35,
                    0.05,
                    1.0,
                    0.01,
                    advanced=True,
                    tooltip="legacy_auto only: effect search distance relative to subject size.",
                ),
                "fx_edge_feather": _int(
                    32,
                    0,
                    256,
                    advanced=True,
                    tooltip="legacy_auto only: soften the effect search region.",
                ),
                "alpha_cutoff": _float(
                    0.002,
                    0.0,
                    0.20,
                    0.001,
                    advanced=True,
                    tooltip="Final alpha at or below this value is treated as invalid edge haze.",
                ),
                "enable_edge_fade": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Enable the built-in matte. Choose the edge treatment "
                            "in edge_fade_shape. A custom edge_guard_mask takes precedence."
                        ),
                    },
                ),
                "edge_guard_percent": _float(
                    0.0,
                    0.0,
                    25.0,
                    0.1,
                    advanced=True,
                    tooltip=(
                        "Inset in percent of the short side. In either arc mode this moves the "
                        "transparent boundary inward from the bottom arc."
                    ),
                ),
                "edge_feather_percent": _float(
                    2.5,
                    0.1,
                    40.0,
                    0.1,
                    advanced=True,
                    tooltip=(
                        "Feather width in percent of the short side. bottom_natural uses "
                        "the source for the hem and 90% of this width on other fitted edge cuts. "
                        "dual_layer uses this for the subject hem only, with top/side cuts "
                        "capped at 2%. The two arc modes use the fitted square."
                    ),
                ),
                "min_effect_visibility": _float(
                    0.006,
                    0.0,
                    0.20,
                    0.001,
                    advanced=True,
                    tooltip=(
                        "legacy_auto only: minimum margin above the estimated black floor."
                    ),
                ),
                "crop_padding": _int(
                    0,
                    0,
                    256,
                    advanced=True,
                    tooltip="Extra pixels around a tight crop. Ignored when the source frame is kept.",
                ),
                "output_padding": _int(
                    8,
                    0,
                    512,
                    advanced=True,
                    tooltip=(
                        "Transparent padding around the target-size ICON. The thumbnail "
                        "padding is scaled proportionally from this value."
                    ),
                ),
                "target_size": _int(1280, 64, 4096, advanced=True),
                "thumbnail_size": _int(168, 16, 1024, advanced=True),
                "preview_scale": _float(
                    1.04,
                    0.05,
                    4.0,
                    0.01,
                    advanced=True,
                    tooltip="Preview ICON size relative to target_size before centering.",
                ),
                "preview_canvas_size": _int(
                    1680,
                    256,
                    4096,
                    advanced=True,
                    tooltip="Size of the bundled square guide background when no custom background is connected.",
                ),
                "performance_mode": (
                    ["auto", "cuda", "cpu"],
                    {
                        "default": "auto",
                        "advanced": True,
                        "tooltip": "Auto uses ComfyUI's CUDA device and returns outputs to the input device.",
                    },
                ),
            },
            "optional": {
                "preview_background": (
                    "IMAGE",
                    {"tooltip": "Optional background used only for the preview output."},
                ),
                "edge_guard_mask": (
                    "MASK",
                    {
                        "tooltip": (
                            "Optional custom safety matte: 1=keep, 0=fade. "
                            "Overrides all built-in edge fade shapes."
                        )
                    },
                ),
                "fx_mode": (
                    ["legacy_auto", "ae_full", "ae_auto"],
                    {
                        "default": "legacy_auto",
                        "tooltip": (
                            "ae_auto estimates black point and gamma per image from dark, "
                            "neutral background tiles. ae_full uses manual levels. Both recover "
                            "full-frame light under the subject. For full light use strength 1, "
                            "cutoff 0 and edge fade off. legacy_auto retains the old algorithm."
                        )
                    },
                ),
                "unmult_alpha_gamma": _float(
                    1.0, 0.05, 5.0, 0.01,
                    tooltip="ae_full only: gamma of the Unmult light alpha before compositing.",
                ),
                "edge_fade_shape": (
                    list(_EDGE_SHAPES),
                    {
                        "default": "all_edges",
                        "tooltip": (
                            "dual_layer lets the subject extend beyond the circle, softens a "
                            "cut hem and fades only the background light from 86% to 100% radius. "
                            "bottom_natural keeps source framing when the subject touches the "
                            "bottom, softens cut spans and allows breakouts past the guide circle. "
                            "Clipped bottom light follows the hem or fades locally without one. "
                            "Adjacent cuts follow a rounded rectangle with a 14% corner radius. "
                            "Transparent gaps protect detached subject details. "
                            "Try 5.6% feather. bottom_arc_safe follows the guide, bottom_arc "
                            "follows the hem and all_edges fades all four sides."
                        ),
                    },
                ),
            },
        }

    @torch.inference_mode()
    def restore_and_export(
        self,
        subject_rgba,
        subject_mask,
        original_black_image,
        fx_strength=0.75,
        unmult_black_point=0.105,
        fx_reach=0.35,
        fx_edge_feather=32,
        alpha_cutoff=0.002,
        enable_edge_fade=True,
        edge_guard_percent=0.0,
        edge_feather_percent=2.5,
        min_effect_visibility=0.006,
        crop_padding=0,
        output_padding=8,
        target_size=1280,
        thumbnail_size=168,
        preview_scale=1.04,
        preview_canvas_size=1680,
        performance_mode="auto",
        preview_background=None,
        edge_guard_mask=None,
        fx_mode="legacy_auto",
        unmult_alpha_gamma=1.0,
        edge_fade_shape="all_edges",
    ):
        if fx_mode not in ("legacy_auto", "ae_full", "ae_auto"):
            raise ValueError("fx_mode must be legacy_auto, ae_full or ae_auto")
        if edge_fade_shape not in _EDGE_SHAPES:
            raise ValueError(f"edge_fade_shape must be one of {_EDGE_SHAPES}")
        built_in = bool(enable_edge_fade) and edge_guard_mask is None
        bottom_arc = built_in and edge_fade_shape in ("bottom_arc", "bottom_arc_safe")
        natural = built_in and edge_fade_shape == "bottom_natural"
        dual_layer = built_in and edge_fade_shape == "dual_layer"
        subject_rgb, embedded_alpha = image_bhwc_to_bchw(subject_rgba)
        output_device = subject_rgb.device
        process_device = _resolve_processing_device(subject_rgb, str(performance_mode))
        subject_rgb = subject_rgb.to(device=process_device)
        if embedded_alpha is not None:
            embedded_alpha = embedded_alpha.to(device=process_device)

        frames = self._restore_frames(
            subject_rgb, embedded_alpha, subject_mask, original_black_image,
            fx_strength, unmult_black_point, fx_reach, fx_edge_feather, alpha_cutoff,
            built_in and edge_fade_shape == "all_edges", edge_guard_percent, edge_feather_percent,
            min_effect_visibility, edge_guard_mask, fx_mode, unmult_alpha_gamma,
            include_subject=True, dual_layer=dual_layer,
        )

        icons = []
        thumbnails = []
        for index, (output_rgb, output_alpha, subject) in enumerate(frames):
            height, width = output_alpha.shape
            # Refitting a feathered circle would move it off the preview guide.
            preserve_frame = dual_layer
            hem_strip = None
            if natural:
                softened = _natural_bottom_alpha(
                    output_alpha, subject, edge_guard_percent, edge_feather_percent
                )
                if softened is not None:
                    # Re-fitting after feathering would pull the hem away from
                    # the reference line and change the scale of the subject.
                    hem_strip = output_alpha[-3:]
                    output_alpha = softened
                    output_rgb = torch.where(softened[None] > 0, output_rgb, 0.0)
                    preserve_frame = True
            final_bounds = _bounds(output_alpha, float(alpha_cutoff))
            if final_bounds is None:
                raise ValueError(f"final alpha for batch item {index} is empty")
            fg_y_min, fg_y_max, fg_x_min, fg_x_max = (
                (0, height, 0, width) if preserve_frame else final_bounds
            )
            padding = int(crop_padding)
            fg_y_min = max(0, fg_y_min - padding)
            fg_y_max = min(height, fg_y_max + padding)
            fg_x_min = max(0, fg_x_min - padding)
            fg_x_max = min(width, fg_x_max + padding)
            contacts = _natural_edge_contacts(
                output_alpha, (fg_y_min, fg_y_max, fg_x_min, fg_x_max), hem_strip=hem_strip,
            ) if natural else None
            cropped_subject = None
            if contacts:
                matched = _interpolate(subject[None, None], (height, width))[0, 0]
                cropped_subject = matched[fg_y_min:fg_y_max, fg_x_min:fg_x_max]
            cropped = torch.cat((output_rgb, output_alpha.unsqueeze(0)), dim=0)[
                :, fg_y_min:fg_y_max, fg_x_min:fg_x_max
            ]
            standard_padding = min(
                int(output_padding),
                max(0, (int(target_size) - 1) // 2),
            )
            thumbnail_padding = min(
                int(round(int(output_padding) * int(thumbnail_size) / int(target_size))),
                max(0, (int(thumbnail_size) - 1) // 2),
            )
            standard_icon = _fit_rgba_to_square(
                cropped,
                int(target_size),
                standard_padding,
                contacts=contacts, subject=cropped_subject,
                margin_percent=edge_guard_percent, feather_percent=edge_feather_percent,
            )
            thumbnail_icon = _fit_rgba_to_square(
                cropped,
                int(thumbnail_size),
                thumbnail_padding,
                contacts=contacts, subject=cropped_subject,
                margin_percent=edge_guard_percent, feather_percent=edge_feather_percent,
            )
            # Never expand a newly transparent edge back out to the hard limit.
            if not preserve_frame and not contacts and int(crop_padding) == 0:
                # Sub-quantization alpha tails must not set the 8-bit PNG bounds.
                export_visibility = max(float(alpha_cutoff), 0.5 / 255.0)
                standard_icon = _refit_visible_rgba(
                    standard_icon, int(target_size), export_visibility, standard_padding
                )
                thumbnail_icon = _refit_visible_rgba(
                    thumbnail_icon, int(thumbnail_size), export_visibility, thumbnail_padding
                )
            if bottom_arc:
                for canvas in (standard_icon, thumbnail_icon):
                    _feather_bottom_arc(
                        canvas, edge_guard_percent, edge_feather_percent,
                        fit_guide=edge_fade_shape == "bottom_arc_safe",
                    )
            icons.append(standard_icon)
            thumbnails.append(thumbnail_icon)

        icon_rgba = torch.stack(icons).clamp(0.0, 1.0)
        thumbnail = torch.stack(thumbnails).clamp(0.0, 1.0)
        preview = _preview_composite(
            icon_rgba, preview_background, float(preview_scale), int(preview_canvas_size)
        )
        icon_image = icon_rgba.permute(0, 2, 3, 1).contiguous()
        thumbnail_image = thumbnail.permute(0, 2, 3, 1).contiguous()
        return (
            preview.to(device=output_device),
            icon_image.to(device=output_device),
            thumbnail_image.to(device=output_device),
        )

    @staticmethod
    def _restore_frames(
        subject_rgb, embedded_alpha, subject_mask, original_black_image,
        fx_strength, unmult_black_point, fx_reach, fx_edge_feather, alpha_cutoff,
        enable_edge_fade, edge_guard_percent, edge_feather_percent,
        min_effect_visibility, edge_guard_mask, fx_mode, unmult_alpha_gamma,
        *, include_subject=False, dual_layer=False,
    ):
        if embedded_alpha is None:
            embedded_alpha = torch.ones_like(subject_rgb[:, :1])
        batch, _, height, width = subject_rgb.shape
        device, dtype = subject_rgb.device, subject_rgb.dtype
        foreground = mask_to_bchw(
            subject_mask,
            batch=batch,
            height=height,
            width=width,
            device=device,
            dtype=dtype,
            name="subject_mask",
        )
        if foreground is None:
            raise ValueError("subject_mask is required")

        source_rgb, source_alpha = image_bhwc_to_bchw(original_black_image)
        if fx_mode in ("ae_full", "ae_auto"):
            batch = max(batch, source_rgb.shape[0])
            height, width = source_rgb.shape[-2:]
            subject_rgb = _match_batch(subject_rgb, batch, "subject_rgba")
            foreground = _match_batch(foreground, batch, "subject_mask")
            if source_alpha is not None:
                source_alpha = _match_batch(source_alpha, batch, "original alpha").to(
                    device=device, dtype=dtype
                )
        source_rgb = _match_batch(source_rgb, batch, "original_black_image").to(
            device=device, dtype=dtype
        )
        source_rgb = _interpolate(source_rgb, (height, width)).clamp(0.0, 1.0)
        embedded_alpha = _match_batch(embedded_alpha, batch, "subject_rgba alpha")
        if edge_guard_mask is not None:
            edge_guard = _optional_mask_to_bchw(
                edge_guard_mask,
                batch=batch,
                height=height,
                width=width,
                device=device,
                dtype=dtype,
                name="edge_guard_mask",
            )
        elif bool(enable_edge_fade):
            generated_guard = _procedural_edge_guard(
                height,
                width,
                float(edge_guard_percent),
                float(edge_feather_percent),
                device=device,
                dtype=dtype,
            )
            edge_guard = generated_guard[None, None].expand(batch, 1, -1, -1)
        else:
            edge_guard = torch.ones(
                (batch, 1, height, width),
                device=device,
                dtype=dtype,
            )

        subject_alpha = torch.minimum(embedded_alpha, foreground)
        if fx_mode in ("ae_full", "ae_auto"):
            # The mask can guide level estimation but never bounds the light.
            unmult = AEUnmultRGBA()
            over = AEAlphaOverRGBA()
            for index in range(batch):
                source = source_rgb[index]
                if source_alpha is not None:
                    source = torch.cat((source, source_alpha[index]), dim=0)
                if fx_mode == "ae_auto":
                    black, gamma = _auto_unmult_levels(source, subject_alpha[index])
                    logging.info(
                        "[GiftIconAutoRestore] ae_auto image %d/%d black_point=%.6f gamma=%.6f",
                        index + 1, batch, black, gamma,
                    )
                else:
                    black, gamma = float(unmult_black_point), float(unmult_alpha_gamma)
                light, = unmult.unmult(
                    source.movedim(0, -1).unsqueeze(0),
                    mode="max_rgb", black_point=black, alpha_gamma=gamma,
                )
                subject = torch.cat((subject_rgb[index], subject_alpha[index]), dim=0)
                if dual_layer:
                    rgb, alpha = _dual_layer_over(
                        subject, foreground[index, 0], light[0, ..., :3].movedim(-1, 0),
                        (light[0, ..., 3] * float(fx_strength)).clamp(0.0, 1.0),
                        edge_guard_percent, edge_feather_percent,
                    )
                else:
                    composite, = over.alpha_over(
                        background=light,
                        foreground=subject.movedim(0, -1).unsqueeze(0),
                        background_opacity=float(fx_strength),
                        resize_foreground_to_background="bilinear",
                        foreground_rgb_mode="straight_rgb_standard",
                        output_rgb_mode="straight_alpha_standard",
                    )
                    rgb = composite[0, ..., :3].movedim(-1, 0)
                    alpha = composite[0, ..., 3]
                if fx_mode == "ae_auto" and black > 0:
                    # Remove a one-step matte residue only where no light survived.
                    residue = (light[0, ..., 3] == 0) & (alpha <= 1.0 / 255.0 + 1e-7)
                    alpha = alpha.masked_fill(residue, 0.0)
                alpha = alpha * edge_guard[index, 0]
                alpha = torch.where(alpha > float(alpha_cutoff), alpha, 0.0)
                rgb = torch.where(alpha[None] > 0, rgb, 0.0)
                yield (rgb, alpha, subject_alpha[index, 0]) if include_subject else (rgb, alpha)
            return

        subject_alpha = (subject_alpha * edge_guard).clamp(0.0, 1.0)
        subject_alpha = torch.where(
            subject_alpha > max(float(alpha_cutoff), 1.0e-6),
            subject_alpha,
            torch.zeros_like(subject_alpha),
        )

        for index in range(batch):
            mask = foreground[index, 0] * edge_guard[index, 0]
            subject_bounds = _bounds(mask, max(float(alpha_cutoff), 0.002))
            if subject_bounds is None:
                raise ValueError(f"subject_mask for batch item {index} is empty")
            y_min, y_max, x_min, x_max = subject_bounds
            subject_scale = math.sqrt(max(1, (y_max - y_min) * (x_max - x_min)))

            source = source_rgb[index]
            intensity = source.amax(dim=0)
            black_floor, border_noise = _estimate_black_statistics(intensity)
            effective_black_point = max(
                float(unmult_black_point),
                black_floor + max(float(min_effect_visibility), border_noise * 2.5),
            )
            effective_black_point = min(effective_black_point, 0.95)
            extracted_alpha = (
                (intensity - effective_black_point)
                / max(1.0 - effective_black_point, 1.0e-6)
            ).clamp(0.0, 1.0)
            effect_rgb = torch.where(
                extracted_alpha.unsqueeze(0) > 1.0e-6,
                source / extracted_alpha.unsqueeze(0).clamp_min(1.0e-6),
                torch.zeros_like(source),
            ).clamp(0.0, 1.0)

            outer = _soft_expand(
                mask,
                subject_scale * float(fx_reach),
                float(fx_edge_feather),
            )
            # Keep the recovered alpha continuous. The previous implementation
            # multiplied it by a per-pixel confidence gate; small source noise
            # then became a jagged contour after tight-crop enlargement. A
            # single AE-style black-point remap removes the noise floor while
            # this smooth subject-shaped region only limits distant artifacts.
            effect_region = outer.clamp(0.0, 1.0)
            effect_keep = edge_guard[index, 0]
            effect_alpha = (
                extracted_alpha
                * effect_region
                * effect_keep
                * float(fx_strength)
            ).clamp(0.0, 1.0)
            # The former MaskImage node multiplied every RGBA channel by the
            # soft safety matte. Matching that behavior keeps the transition
            # visually identical to the old #380 chain near the canvas edge.
            effect_rgb = effect_rgb * effect_keep.unsqueeze(0)
            effect_alpha = torch.where(
                effect_alpha > float(alpha_cutoff),
                effect_alpha,
                torch.zeros_like(effect_alpha),
            )

            if dual_layer:
                subject = torch.cat((subject_rgb[index], subject_alpha[index]), dim=0)
                output_rgb, output_alpha = _dual_layer_over(
                    subject, mask, effect_rgb, effect_alpha, edge_guard_percent, edge_feather_percent,
                )
            else:
                output_rgb, output_alpha = _normal_over(
                    subject_rgb[index],
                    subject_alpha[index, 0],
                    effect_rgb,
                    effect_alpha,
                )
            output_alpha = torch.where(
                output_alpha > float(alpha_cutoff),
                output_alpha,
                torch.zeros_like(output_alpha),
            )
            output_rgb = torch.where(
                output_alpha.unsqueeze(0) > 0,
                output_rgb,
                torch.zeros_like(output_rgb),
            )
            frame = (output_rgb, output_alpha)
            yield (*frame, subject_alpha[index, 0]) if include_subject else frame


NODE_CLASS_MAPPINGS = {"GiftIconAutoRestore": GiftIconAutoRestore}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GiftIconAutoRestore": "Gift Icon Auto Restore & Export",
}


__all__ = ["GiftIconAutoRestore"]
