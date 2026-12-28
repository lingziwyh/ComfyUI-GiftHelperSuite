# GiftHelperSuite example workflows

Choose a JSON file to drag into ComfyUI after installing GiftHelperSuite and its listed dependencies:

- [BLACK ICON · BEN3 静图](Gift_Black_Icon_BEN3.json) · #10 上传黑底原图，#12 检查线框，#7 和 #11 查看两档透明图。
- [黑底礼物 · BEN3 批量抠像](Gift_Black_BEN3.json) · 60 帧，#1 替换视频，#24 替换背景。
- [中价 3D · BEN3 + RMBG 3.0 + MatAnyone2](Gift_Mid3D_Hybrid.json) · 124 帧，#13 替换视频，#8 替换背景，#58 控制示例分辨率。
- [黑底礼物双通道抠像 / Black Background Dual Matting](Gift_Black_Background_Dual_Matting.json)
- `Gift_PostFX_Example.json`
- `Gift_Chroma_Master_Example.json`
- `Gift_Icon_Auto_Restore_Production.json`
- `Gift_Auto_Video_Matting.json`

GiftHelperSuite installs the four bundled assets into `ComfyUI/input` on startup without overwriting existing files.

**0.8.0 的黑底 BEN3 和中价 3D 视频示例** 只使用本套件和 ComfyUI 核心节点，默认 30 fps、写入临时目录。模型地址、离线准备和旧图迁移见[安装说明](../docs/INSTALL_080.md)。

## BLACK ICON

Open [Gift_Black_Icon_BEN3.json](Gift_Black_Icon_BEN3.json) and replace the
`GiftHelperSuite_Icon_Source.png` placeholder at #10 with a black-background
render. The suite's #8 loader uses `models/BEN/ben3.pth` and can download it
on first use. Choose CPU at #8 if CUDA is unavailable. The template uses
ComfyUI core and GiftHelperSuite only.

The template requires GiftHelperSuite v0.10.0 or later. Node #3 uses
`ae_auto` and `dual_layer` by default. The subject can extend outside the
guide circle while the light fades toward its edge. For light trails that
should cross the circle, switch `edge_fade_shape` back to `bottom_natural`.

Check the BEN3 matte at #1 and the guide at #12. Save the transparent PNGs
from #7 (1280) and #11 (168), or connect the corresponding RGBA outputs of
#3 to Save Image for automatic file output. The template uses Preview Image
and writes temporary previews. See the [ICON guide](../README_GIFT_ICON_AUTO_RESTORE.md).

## Legacy workflows

In the legacy video templates the loader and encoder nodes come from `ComfyUI-VideoHelperSuite`. The PostFX and Chroma examples require no model downloads; ICON and automatic matting have separate model requirements below.

`Gift_Icon_Auto_Restore_Production.json` is the full production template for the Klein,
chroma-key, transparent-effect recovery, and three-output ICON chain. It expects the
Flux Klein model files named in the loader nodes. Upload the intended black-background
source image in place of `GiftHelperSuite_Icon_Source.png`; its preview guide background
is bundled inside `GiftIconAutoRestore`, so no preview-background loader is needed.

## 黑底礼物双通道抠像 / Black Background Dual Matting

先按[安装说明](../README_VIDEO_MATTING.md)准备模型和插件，再拖入黑底示例。默认使用内置的 60 帧星环动画。替换 #1 的视频即可测试自己的礼物。#23、#25、#31 分别输出直播间预览、左右打包和对比视频，固定 30 fps。

Requires ComfyUI with Fibo2, VideoHelperSuite, Impact Pack and KJNodes. The MatAnyone2 plugin can be reused if installed. The included RMBG 3.0 adapter uses three separately installed weights. The workflow renders a 30 fps preview, a packed alpha/RGB pair and a comparison.

## Automatic video matting

`Gift_Auto_Video_Matting.json` uses the bundled PostFX video/background with
GiftHelperSuite's Auto Shot Split, Mask Check Frames and Adaptive Matting nodes.
See [installation, automatic weights and migration](../README_VIDEO_MATTING.md).
It requires ComfyUI-RMBG, VideoHelperSuite and Impact Pack. MatAnyone2 uses the same runtime as the new hybrid workflow.
Keep output FPS aligned with the source (bundled sample: 24 FPS).
