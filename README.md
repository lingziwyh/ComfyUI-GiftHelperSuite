# ComfyUI-GiftHelperSuite

**v0.10.0 · 2026-12-28** · [更新记录](CHANGELOG.md) · [示例工作流](example_workflows/README.md) · [第三方许可](THIRD_PARTY_NOTICES.md)

面向 **AI 礼物动效、直播间合成、自动视频抠像和 RGBA ICON** 的 ComfyUI 工具包。

Tools for AI gift effects, livestream compositing, adaptive video matting and RGBA ICON preparation.

**[安装、更新和模型下载](docs/INSTALL_080.md)** · [BLACK ICON 静图](example_workflows/Gift_Black_Icon_BEN3.json) · [黑底 BEN3 视频](example_workflows/Gift_Black_BEN3.json) · [中价 3D 混合示例](example_workflows/Gift_Mid3D_Hybrid.json)

**v0.10.0 的 BLACK ICON 示例默认使用双层蒙版。** 在 #10 上传黑底原图。#3 自动估计黑点与 Gamma，按 BEN3 遮罩分开处理主体和背景光效。主体可以伸出内切圆，光效沿圆周渐隐。#12 显示线框预览，#7 和 #11 分别提供 1280、168 透明图。

上述三份示例只用本套件和 ComfyUI 核心节点。视频示例默认输出 30 fps 的无声预览、左右拼版和对照视频。模型按需下载并核验 SHA-256。旧版示例与节点 ID 继续保留。

## 功能与文档

| 模块 | 能做什么 | 入口 |
| --- | --- | --- |
| 裸眼 3D / 贴底合成 | 自动适配宽度、前景贴回、背景渐变、顶部羽化、圆角和 Packed 输出 | 下方「合成与预设」 |
| 自动视频抠像 | 自动切镜、稀疏检查帧、MatAnyone2 传播与分歧纠错 | [视频抠像指南](README_VIDEO_MATTING.md) |
| Fast Gift PostFX | Bloom、色散、锐化、自然饱和度、饱和度、对比度和亮度 | 下方「后处理、色键与 ICON」 |
| Gift Chroma Master | 绿幕 / 蓝幕键控、边缘清理、视频降抖和去溢色 | [色键指南](README_GIFT_CHROMA_MASTER.md) |
| Gift Icon Auto Restore | 恢复黑底光效，裁切并输出预览、1280 RGBA 和 168 RGBA ICON | [ICON 指南](README_GIFT_ICON_AUTO_RESTORE.md) |
| 遮罩与序列 | 遮罩渐变、首尾淡入淡出、帧切片、序列融合和变速 | 下方「节点索引」 |
| AE RGBA Tools | Unmult 去黑、带 Alpha 的多层混合 | [RGBA 指南](README_AE_RGBA_TOOLS.md) |

## 安装与更新

在 ComfyUI 的 `custom_nodes` 下安装：

```bash
git clone https://github.com/lingziwyh/ComfyUI-GiftHelperSuite.git
```

更新已有安装：

```bash
cd ComfyUI-GiftHelperSuite
git pull --ff-only
```

**首次安装或缺包时，请按[安装与模型说明](docs/INSTALL_080.md)在 ComfyUI 的 Python 环境安装 requirements.txt。若本地有自己的修改，先备份并处理差异，不要强制覆盖。** 安装完成后重启 ComfyUI、刷新前端。已配置热重载的环境，确认后台节点重载成功后可直接刷新；本包不负责安装或启用热重载插件。

### 按用途安装依赖

| 使用场景 | 额外代码 / 模型依赖 |
| --- | --- |
| **0.8 黑底与中价 3D 示例** | [Python 依赖、模型目录、离线安装及许可](docs/INSTALL_080.md)。首次使用 MatAnyone2 时如无兼容插件，会校验并加载固定版本的推理组件 |
| 本包合成、PostFX、色键、遮罩、RGBA 工具和 ICON 恢复节点本身 | 不需要下载推理模型 |
| 批量视频读写 | [使用说明](README_BATCH_VIDEO.md)。安装支持 cv2 的 OpenCV，FFmpeg 需支持 libx264。内置读写节点无需 VHS |
| 旧工作流的 VHS 视频节点 | [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) |
| 两个旧版视频抠像示例共用 | [ComfyUI-MatAnyone](https://github.com/FuouM/ComfyUI-MatAnyone)（MatAnyone2，可选复用）、VideoHelperSuite、[Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)（MaskListToMaskBatch） |
| 黑底礼物双通道抠像 | 另装 [KJNodes](https://github.com/kijai/ComfyUI-KJNodes)，准备支持 Fibo2 的 ComfyUI 和 [RMBG 3.0 模型文件](README_VIDEO_MATTING.md) |
| 原版自动视频抠像 | 另装 [ComfyUI-RMBG](https://github.com/1038lab/ComfyUI-RMBG) |
| BLACK ICON 静图示例 | 本套件的 BEN3 加载与分割节点，使用下方 BEN3 权重 |
| 旧版 ICON Production 示例 | 模板中指定的 Klein 模型及上游节点 |

外部插件的 requirements 应使用**启动 ComfyUI 的同一个 Python 环境**安装。本包不会在执行节点时静默 git clone、pip install 或升级 torch/CUDA。

### 缺失权重自动下载

| 模型 | 何时下载 | 新下载位置 |
| --- | --- | --- |
| BEN3 | BLACK ICON 静图 #8，黑底 BEN3 和中价 3D 视频 #4 | `models/BEN/ben3.pth` |
| RMBG 3.0、文本编码器和 VAE | 新版中价 #34，仅在有风险帧时执行 | [文件和下载地址](docs/INSTALL_080.md) |
| TransNetV2 | 首次执行自动切镜且找不到有效权重时 | `models/GiftHelperSuite/transnetv2-pytorch-weights.pth` |
| MatAnyone2 | 首次执行自适应视频抠像且找不到有效权重时 | `models/GiftHelperSuite/matanyone2.pth` |
| InSPyReNet / RMBG 等 | 由外部 RMBG 节点按所选模型处理 | 通常为 `models/RMBG/...` |

本包固定权重支持已有路径复用、固定 SHA-256 校验和不覆盖式原子发布；损坏文件会报错并保留，不会静默覆盖。安装、启动、打开工作流不会触发这些模型下载。

- 单节点关闭：`auto_download=false`。
- 全局关闭本包下载：启动前设置 `GIFT_HELPER_AUTO_DOWNLOAD=0`。
- 上述开关**不控制外部 RMBG 插件**。
- 网络不可达时，错误信息提供手工下载地址及目标路径。

下载源、旧缓存路径和模型授权见[视频抠像指南](README_VIDEO_MATTING.md)及[第三方许可](THIRD_PARTY_NOTICES.md)。

## 示例工作流

将对应 JSON 拖入 ComfyUI；先按上表安装该示例所需依赖。

| 工作流 | 内容 | 素材与模型 |
| --- | --- | --- |
| [BLACK ICON · BEN3 静图](example_workflows/Gift_Black_Icon_BEN3.json) | 主体分割、光效还原、微弧下摆、背景圆形渐隐、双尺寸透明图 | #10 上传黑底原图，#8 加载 BEN3 |
| [黑底 · BEN3 批量抠像](example_workflows/Gift_Black_BEN3.json) | 批量分割、原片光效、后处理 | 星环 60 帧，BEN3 |
| [中价 3D · 混合智能纠偏](example_workflows/Gift_Mid3D_Hybrid.json) | BEN3、按需 RMBG 3.0、MatAnyone2 时序与主体保护 | 124 帧，#58 默认缩到约 0.5 MP，原尺寸可旁路 |
| [Gift PostFX Example](example_workflows/Gift_PostFX_Example.json) | 视频后处理与贴底合成 | 内置示例视频 / 背景；不需要推理模型 |
| [Gift Chroma Master Example](example_workflows/Gift_Chroma_Master_Example.json) | 色键、去溢色与透明合成 | 内置示例视频 / 背景；不需要推理模型 |
| [Gift Auto Video Matting](example_workflows/Gift_Auto_Video_Matting.json) | 自动前景遮罩与裸眼 3D 合成 | 复用内置视频 / 背景；需要抠像相关模型 |
| [黑底礼物双通道抠像](example_workflows/Gift_Black_Background_Dual_Matting.json) | 主体保护、光效还原、三路 30 fps 输出 | 内置星环测试片和背景，详见[模型清单](README_VIDEO_MATTING.md) |
| [Gift Icon Auto Restore Production](example_workflows/Gift_Icon_Auto_Restore_Production.json) | Klein → 色键 → 光效恢复 → ICON 输出 | 自行上传源图、准备模板指定的模型 |

六个视频示例引用 `example_workflows/assets` 中的素材。插件启动时会把三段视频和一张背景图复制到 `ComfyUI/input` 根目录，遇到同名异内容的文件会保留原文件并提示冲突。

- 设置 `GIFT_HELPER_SKIP_EXAMPLE_ASSETS=1` 可关闭素材复制；这与模型下载开关无关。
- 如复制被禁用或发生冲突，可从[素材目录](example_workflows/assets)手工放置文件。
- ICON 示例中的 `GiftHelperSuite_Icon_Source.png` 是需要替换的占位文件名，不是内置素材。
- 卸载插件不会自动删除已复制的素材或已下载的权重。

## 合成与预设

`FastBottomFitOverlay` 将礼物图层按直播背景宽度缩放、保持比例并贴底，支持批量视频帧。

### 图层含义

| 输入 / 控制 | 作用 |
| --- | --- |
| `background_image` | 直播间底图 |
| `layer_image` | 礼物原图 / 视频底层 |
| `layer_mask` | 可选外部底层遮罩；与内置底层渐变叠乘 |
| `foreground_image` + `foreground_mask` | 可选贴回前景；不接入前景图像时仍可走普通合成 |
| `background_fade_ratio` | 背景大渐变，仅作用于礼物底层；0 关闭 |
| `fade_mode` | 空间羽化类型：`None`、`Top Fade`、`Rounded Rect`，三选一 |
| `top_fade_ratio` | 顶部短羽化长度；同时影响礼物底层和贴回前景，不改变直播间底图 |
| `center_scale` | 以适配后视频区域中心缩放；画布尺寸不变，1 为原大小、0 为消失 |
| `fade_frames` | 首尾对称淡入淡出帧数，统一影响除直播间底图外的完整合成结果；0 关闭 |
| `chunk_size` | 每批处理帧数。默认 0 沿用整批计算，1–16 启用分批，建议从 2 开始 |

分批使用 ComfyUI 当前的计算设备。预览、遮罩和拼版按原顺序写回 CPU，三路输出仍是完整序列。它限制合成时的显存占用，不能消除完整输入和输出占用的系统内存。首尾渐变按整段视频计算，批次边界不会重新淡入。

旧工作流可以直接打开。`GiftMid3DFast` 已作为兼容入口随套件提供，默认每批 2 帧。若曾安装独立版，请只启用一份同名节点。新建中价 3D 工作流时，把同一段原片同时接入 `layer_image` 和 `foreground_image`，将主体遮罩接入 `foreground_mask`，保留原来的渐变、拼版和缩放设置。仅接遮罩而不接前景图时，沿用原先的普通图层合成行为。


早期双开关工作流在前端加载时，若检测到已知的未接线旧控件布局，会把两个羽化开关转成对应的 `fade_mode`，并关闭分批处理。旧预设的参数与现有值不一致时，使用 `Custom` 保留保存的数值，例如原有的 0.03 顶部羽化。仅处理工作流画布 JSON，不改磁盘原件或旧 API 请求。

全局合成参数显示在节点上半区，预设及其控制参数显示在下半区。选择非 `Custom` 预设时，预设实际值会同步显示，被覆盖的控件会锁定；与当前 `fade_mode` 无关的参数会自动禁用；`clip_if_too_tall` 作为通常无需改动的安全项收进高级参数。

前景遮罩使用 `1=保留前景、0=透明` 的含义。贴回前景时应同时连接图像与遮罩；只接前景图像会按不透明图层处理。

**背景大渐变和顶部短羽化不是同一件事。** 前者让礼物环境融入直播间，后者缓和主体出上边框时的硬切口。

### 预设

| preset | Top Fade | 背景大渐变 | 圆角矩形羽化 | 圆角半径 | 中心缩放 |
| --- | --- | --- | --- | --- | --- |
| `Custom` | 使用手动值 | 使用手动值 | 使用手动值 | 使用手动值 | 使用手动值 |
| `Low Coins` | 关闭 | 关闭 | 开启，ratio = 0.255 | 0.90 | 0.85 |
| `Standard` | 开启，ratio = 0.080 | 关闭 | 关闭 | 不启用 | 使用手动值 |
| `Naked-Eye 3D` | 开启，ratio = 0.045 | ratio = 0.52 | 关闭 | 不启用 | 使用手动值 |

预设在执行时只覆盖表中写明的参数。**要手调这些参数，先把 preset 设为 `Custom`。** `fade_mode` 从结构上保证 Top Fade 与 Rounded Rect 不会同时启用。

### 输出

- `image`：叠在直播间背景上的预览。
- `mask`：最终礼物图层遮罩。
- `packed_image`：左侧为 RGB 遮罩，右侧为黑底预乘 RGB 内容；不是 RGBA 图像。

Packed 支持三种尺寸：

- `Fit Content (Dynamic Height)`：保持适配后礼物高度；宽度为背景宽度的两倍。
- `Fixed Canvas (1440x1280)`：左右各 720 像素，内容贴底并在上方补黑。
- `Original Size`（原始尺寸）：每栏保留 `layer_image` 原始宽高，输出为 `2W × H`，不受 1440px 限制，不随背景尺寸缩放、补黑或裁切。例如输入 1080×1920，输出 2160×1920；遮罩、羽化、透明度、前景恢复及中心缩放仍然生效。

`center_scale` 对预览及 Packed 输出的 RGB / Alpha 同步生效；超过可见画布的内容按既有裁切规则处理。

## 自动视频抠像

```text
输入视频 → 自动切镜 → 每镜头抽取检查帧 → InSPyReNet / RMBG 等生成检查遮罩
                └──────── 原镜头帧 + 检查遮罩 / 帧号 → MatAnyone2 自适应抠像
                                                      ↓
                                             MASK 列表合并 → 渐变合成
```

以下四个原有节点继续兼容旧版工作流。新版中价链路的节点与接线见[视频抠像指南](README_VIDEO_MATTING.md)。

| 节点 ID | 功能 |
| --- | --- |
| `GiftAutoShotSplit` | TransNetV2 自动切镜及局部硬切点对齐，输出镜头列表 |
| `GiftMaskCheckFrames` | 按间隔抽帧，包含每镜头首帧和尾帧 |
| `GiftRMBG3CheckFrames` | 用原生 Fibo2、采样器和 VAE 逐帧生成与原片对齐的检查遮罩 |
| `GiftAdaptiveMatting` | 时序传播、稀疏分歧判断、重新初始化与局部反向回补 |

主要默认值：`interval=12`、`disagreement_threshold=0.025`、`focus_ratio=0.6`、`n_warmup=10`、`max_internal_size=1024`。

- `focus_ratio` 控制上方区域的分歧判断，不会裁掉下方遮罩。
- 检查更频繁、阈值更低会增加纠错与耗时，不保证视觉效果更好。
- 检查帧抠图模型决定前景归属；MatAnyone2 不保证补回初始遗漏的物体。
- 透明球体、粒子、复杂建筑和新增主体仍可能漏选或闪烁，不宣称全自动万能抠像。
- 新 ID 对应既有 V2 算法，并未把尚未统一验证的其他实验策略混入。
- 换素材时同步设置 Video Combine 的 `frame_rate`；内置视频为 24 FPS，`force_rate=0` 时按源帧率读取。

完整接法、依赖和缓存说明见[视频抠像指南](README_VIDEO_MATTING.md)。

## 后处理、色键与 ICON

### Fast Gift PostFX

`FastGiftPostFX` 支持 Bloom、色散、锐化和颜色调整，按小批次处理视频帧。

`performance_mode=auto` 遵循 ComfyUI 设备选择，可用时使用 CUDA；显存不足时缩小分块，必要时回退 CPU。`cuda` 模式不能处理单帧时会明确报错，`cpu` 模式用于排查或 CPU 运行。默认 `gpu_chunk_size=4`；实际耗时取决于分辨率、效果和设备，不将局部测试数字当作整条链路速度保证。

### Gift Chroma Master

推荐使用一体化 `GiftChromaMaster`：幕色键控 → 边缘清理 → 线性光去溢色。默认自动 CUDA、8 帧分块，并保留跨块时域上下文；专家节点用于分阶段调整。

输出 `foreground_alpha` 为 `1=前景、0=透明`，与某些节点采用的反向 MASK 含义不同。需要 RGBA 时使用 `GiftChromaMasterPackRGBA`。它是独立算法实现，不含 Adobe 代码、不保证与 After Effects 像素一致。[详细说明](README_GIFT_CHROMA_MASTER.md)

### Gift Icon Auto Restore

`GiftIconAutoRestore` 接收主体 RGBA、主体遮罩和原始黑底图。所有光效还原与合成都在节点内完成。三个输出依次为

- `preview`：背景预览，未连接背景时使用内置参考底图。
- `icon_1280_rgba`：默认 1280 方形 RGBA ICON。
- `icon_168_rgba`：从合成结果独立缩放的默认 168 方形 RGBA ICON。

[BLACK ICON](example_workflows/Gift_Black_Icon_BEN3.json) 默认使用 `ae_auto` 和 `dual_layer`。双层模式保留原图构图，先用原始 BEN3 遮罩从底层光效中排除主体，避免羽化后露出重复的下摆。背景光效从内切圆半径的 86% 开始渐隐，到圆周完全透明。主体可以伸出内切圆，贴底时沿微弧羽化。预览线框不会写进透明图。

如果想保留圆外的光带，可将 #3 的 `edge_fade_shape` 切回 `bottom_natural`。该模式沿自然曲线淡出贴底的下摆和烟雾，相邻两边同时触边时使用 14% 圆角。

旧工作流未指定新选项时继续使用 `legacy_auto` 和 `all_edges`。要采用新效果，在原节点选择 `fx_mode=ae_auto` 和 `edge_fade_shape=dual_layer`，光效强度设为 1，Alpha 阈值和内缩设为 0，开启边缘羽化并设为 5.6%，预览缩放设为 1.06。手动控制黑点与 Gamma 可选 `ae_full`。[参数与示例](README_GIFT_ICON_AUTO_RESTORE.md)

### 序列与 RGBA 工具

`VideoTimeRemapSpeedPresets` 用于帧序列变速与时间重映射；不要把它等同于音频同步或生成式补帧。

`AEUnmultRGBA` 将黑底光效转成 RGBA；`AEAlphaOverRGBA` 支持 normal、screen、multiply、overlay 等混合模式和图层透明度。透明内容需由后续节点及导出格式继续保留 Alpha；普通 H.264 MP4 并不承载 RGBA 透明通道。[RGBA 参数说明](README_AE_RGBA_TOOLS.md)

## 节点索引

当前共 **35 个节点**。下表为可在工作流 JSON 中使用的正式 ID。

| 节点 ID | 用途 |
| --- | --- |
| `FastBottomFitOverlay` | 贴底、渐变、前景贴回、分批处理及 Packed 合成 |
| `GiftMid3DFast` | 中价 3D 历史工作流兼容入口，沿用原接线和默认值 |
| `GiftBatchVideoLoad` | 分批读取本地视频，输出 RGB、帧数与采样帧率 |
| `GiftBatchVideoSave` | 一至三路并行写入无音轨 H.264 MP4 |
| `GiftBatchVideoView` | 在画布中预览已编码的视频，无需重复编码 |
| `FastGiftPostFX` | 批量视频后处理 |
| `GiftLoadBEN3` | 加载 BEN3，兼容 BEN_MODEL 输出 |
| `GiftBEN3Batch` | 逐批生成主体遮罩 |
| `GiftBlackComposite` | 原片 Max RGB 光效与后处理主体按 Alpha 合成 |
| `GiftReviewLayout` | 拼接直播间、原片和打包画面 |
| `GiftCheckRisk` | 按镜头筛选风险检查帧 |
| `GiftRMBG3Models` | 按需加载纠偏模型、文本编码器和 VAE |
| `GiftHybridChecks` | 仅重算入选检查帧并拒绝异常候选 |
| `GiftAdaptiveMattingV2` | 双向传播、结构保护及转场处理 |
| `GiftMergeShotMasks` | 按原镜头顺序合并遮罩 |
| `GiftSweepTransition` | 检查镜头交界处短暂丢失的近景遮挡 |
| `GiftAutoShotSplit` | 自动切镜 |
| `GiftMaskCheckFrames` | 稀疏检查帧 |
| `GiftRMBG3CheckFrames` | RMBG 3.0 检查帧抠像 |
| `GiftAdaptiveMatting` | 自适应视频抠像 |
| `GiftChromaMaster` | 一体化色键 |
| `GiftChromaMasterKeyer` | 基础幕色键控 |
| `GiftChromaMasterCleaner` | 边缘清理与时域处理 |
| `GiftChromaMasterDespill` | 去溢色 |
| `GiftChromaMasterDiagnostics` | 遮罩与边缘诊断 |
| `GiftChromaMasterPreview` | 色键结果预览 |
| `GiftChromaMasterPackRGBA` | RGB 与 Alpha 打包 |
| `GiftIconAutoRestore` | 光效恢复与 ICON 输出 |
| `GiftMaskRamp` | 指定区间内遮罩 0→1 渐变 |
| `GiftMaskFadeInOut` | 首尾淡入淡出 |
| `GiftFrameSlice` | 含结束帧的序列切片 |
| `GiftMaskBlend` | 遮罩控制的两段序列融合 |
| `VideoTimeRemapSpeedPresets` | 序列变速 |
| `AEUnmultRGBA` | 黑底去黑转 RGBA |
| `AEAlphaOverRGBA` | RGBA 多层合成 |

## 兼容与迁移

- 本轮已合入独立版 GiftBEN3Batch、GiftBlackFast、GiftHybridChecks、GiftAdaptiveMattingV2。旧 GiftMid3DFast 仍可用。已有同名独立目录时先按[迁移说明](docs/INSTALL_080.md)停用，避免重复注册。

- 旧合成节点 ID 保持不变；新增前景输入是可选项，普通非裸眼 3D 流程不需要接入。
- 从独立版 `GiftRMBG3CheckFrames` 迁移时，请先将旧目录移到 `custom_nodes` 外备份，重启后原节点 ID 和连线仍然有效。MatAnyone2 会优先复用已装的兼容后端。
- 不会自动覆盖旧工作流、卸载旧插件或注册重复的 Research 别名。请在副本上迁移：

| 旧节点 ID | 新节点 ID |
| --- | --- |
| `GiftResearchShotSplit` | `GiftAutoShotSplit` |
| `GiftResearchCheckFrames` | `GiftMaskCheckFrames` |
| `GiftResearchAdaptiveMatAnyone2` | `GiftAdaptiveMatting` |
| `MaskGradientNode` | `GiftMaskRamp` |
| `MaskTransparentInOutNode` | `GiftMaskFadeInOut` |
| `FrameSliceNode` | `GiftFrameSlice` |
| `SequenceOverlayNode` | `GiftMaskBlend` |

前三项可保留节点 ID 与连线，仅替换节点类型和 `Node name for S&R`。旧遮罩 / 序列节点应同时核对参数和接口。其他 V3 / Lucida 实验节点不是同一算法，不要直接替换名称。

若独立的 AE / 遮罩插件造成同名注册冲突，先迁移和备份工作流，再按需禁用旧包。

## 测试与版本

在仓库目录使用 ComfyUI 的 Python：

```bash
python -m unittest discover -s tests -p "test_*.py"
node tests/test_overlay_widgets.cjs
```

单元测试不下载模型。视频抠像功能合并时另做了空模型目录下载、离线复用，以及同参数 124 帧迁移对照；详见[更新记录](CHANGELOG.md)。短片对照不代表所有素材质量都已通过。

版本号由入口 `__version__` 导出，README 与 CHANGELOG 同步维护。当前 Git 版本为 **v0.10.0**。

## 许可与作者

本仓库自有代码使用 [MIT License](LICENSE)。内置 TransNetV2 代码保留其 MIT 许可；MatAnyone2、RMBG、Klein 等外部模型与插件各自遵循上游条款，**不因本仓库 MIT 许可而获得统一商用授权**。[第三方说明](THIRD_PARTY_NOTICES.md)

作者：[lingziwyh](https://github.com/lingziwyh)。
