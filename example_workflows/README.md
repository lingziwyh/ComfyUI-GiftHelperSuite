# GiftHelperSuite example workflows

Choose a JSON file to drag into ComfyUI after installing GiftHelperSuite and its listed dependencies:

- [黑底礼物双通道抠像 / Black Background Dual Matting](Gift_Black_Background_Dual_Matting.json)
- `Gift_PostFX_Example.json`
- `Gift_Chroma_Master_Example.json`
- `Gift_Icon_Auto_Restore_Production.json`
- `Gift_Auto_Video_Matting.json`

GiftHelperSuite installs the four bundled assets into `ComfyUI/input` on startup without overwriting existing files.

The video loader and encoder nodes come from `ComfyUI-VideoHelperSuite`. The PostFX and Chroma examples require no model downloads; ICON and automatic matting have separate model requirements below.

`Gift_Icon_Auto_Restore_Production.json` is the full production template for the Klein,
chroma-key, transparent-effect recovery, and three-output ICON chain. It expects the
Flux Klein model files named in the loader nodes. Upload the intended black-background
source image in place of `GiftHelperSuite_Icon_Source.png`; its preview guide background
is bundled inside `GiftIconAutoRestore`, so no preview-background loader is needed.

## 黑底礼物双通道抠像 / Black Background Dual Matting

先按[安装说明](../README_VIDEO_MATTING.md)准备模型和插件，再拖入黑底示例。默认使用内置的 60 帧星环动画。替换 #1 的视频即可测试自己的礼物。#23、#25、#31 分别输出直播间预览、左右打包和对比视频，固定 30 fps。

Requires ComfyUI with Fibo2, VideoHelperSuite, Impact Pack, KJNodes and ComfyUI-MatAnyone. The included RMBG 3.0 adapter uses three separately installed weights. The workflow renders a 30 fps preview, a packed alpha/RGB pair and a comparison.

## Automatic video matting

`Gift_Auto_Video_Matting.json` uses the bundled PostFX video/background with
GiftHelperSuite's Auto Shot Split, Mask Check Frames and Adaptive Matting nodes.
See [installation, automatic weights and migration](../README_VIDEO_MATTING.md).
It requires ComfyUI-MatAnyone (MatAnyone2), ComfyUI-RMBG, VideoHelperSuite and Impact Pack.
Keep output FPS aligned with the source (bundled sample: 24 FPS).
