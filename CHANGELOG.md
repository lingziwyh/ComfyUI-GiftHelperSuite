# Changelog

版本号采用 `MAJOR.MINOR.PATCH`。以下 v0.1–v0.5 保留原 README 的历史记录；不为过去的提交补造发布日期。

## v0.10.0 — 2026-12-28

- [BLACK ICON 示例](example_workflows/Gift_Black_Icon_BEN3.json) 默认使用 `ae_auto` 和 `dual_layer`。更新套件后，已有工作流可在 #3 的 `edge_fade_shape` 中选择新模式。
- `GiftIconAutoRestore` 使用原始 BEN3 遮罩从底层光效中排除主体。背景从内切圆半径的 86% 开始渐隐，到圆周完全透明。主体可伸出圆外，贴底时沿微弧羽化，顶部和左右被裁切时局部柔化。
- 双层模式保留原图构图和两档透明输出。保留 `bottom_natural` 等旧选项、节点默认值和原有接线。详见 [ICON 使用说明](README_GIFT_ICON_AUTO_RESTORE.md)。

## v0.9.0 — 2026-12-28

- 新增 [BLACK ICON 静图工作流](example_workflows/Gift_Black_Icon_BEN3.json)，使用套件内置的 BEN3 节点和 ComfyUI 核心节点。上传黑底图即可预览主体遮罩、线框和两档透明图。
- `GiftIconAutoRestore` 增加 `ae_auto` 和 `ae_full`。按图估计黑点与 Gamma 或手动指定，在节点内对全图做 Max RGB Unmult，再将主体以正常模式合成到光效上方。
- `bottom_natural` 根据主体触底位置保留构图并羽化下摆，覆盖主体外贴底烟雾。其余触边区域局部渐隐，相邻边以 14% 圆角连接。另提供两种圆弧模式。
- 修复异尺寸遮罩的极窄触底区域可能导致非有限值的问题。局部边缘羽化遇到透明间隙时停止，保护分离的细节。
- 保留原输入顺序、三路输出和 Klein 模板。未指定新选项的工作流沿用 `legacy_auto` 和 `all_edges`。详见 [ICON 使用说明](README_GIFT_ICON_AUTO_RESTORE.md)。

## v0.8.0 — 2026-12-25

- 提供 [黑底 BEN3](example_workflows/Gift_Black_BEN3.json) 与 [中价 3D 智能纠偏](example_workflows/Gift_Mid3D_Hybrid.json) 示例。两图只使用 ComfyUI 核心及套件节点，保留 30 fps 输出和旧版模板。
- 合入 BEN3 批量遮罩、黑底光效合成、对照布局、风险筛选、按需 RMBG 3.0 纠偏和 V2 自适应时序抠像。补齐内置模型加载、分镜遮罩合并和切镜修复。
- 新增可拖入视频的批量读取、并行 H.264 写入及结果预览。FastBottomFitOverlay 末尾可选 chunk_size 默认为 0，沿用旧行为。保留 GiftMid3DFast 接口、原参数顺序和旧预设。
- 缺失资源在首次使用时按需下载，支持固定 SHA-256 校验和离线准备。升级前请查看[独立插件迁移和模型说明](docs/INSTALL_080.md)。
- 用仅安装本套件的 ComfyUI 0.49.3 实跑黑底 60 帧和中价 124 帧，输出 30 fps。对照同素材、同参数的外部插件方案，七路视频解码后逐帧像素一致。该结果仅覆盖随附素材及验证环境。

## v0.7.0 — 2026-12-14

- 内置 `GiftRMBG3CheckFrames`，兼容独立版的节点 ID、输入顺序和遮罩输出。旧版用户请先停用独立副本。
- `GiftAdaptiveMatting` 从已校验的 MatAnyone2 完整权重初始化，运行时关闭额外的 ResNet 预训练下载，第三方 YAML 无需改动。
- 新增[黑底礼物双通道抠像](example_workflows/Gift_Black_Background_Dual_Matting.json)、无声星环测试片和[模型安装说明](README_VIDEO_MATTING.md)。三路输出固定为 30 fps。
- 修正示例的 `MaskListToMaskBatch` 依赖说明，该节点来自 Impact Pack。

## v0.6.1 — 2026-09-17

聚焦 `FastBottomFitOverlay` 的生产操作体验与合成能力。

### Added

- 内置首尾对称 `fade_frames`，同时作用于礼物底层和贴回前景，不影响直播间背景。
- 新增前端交互：非 Custom 预设直接回显实际值并锁定被覆盖参数；与当前空间羽化模式无关的参数自动禁用。

### Changed

- 将 Top Fade / Rounded Rect 两个开关收敛为单一 `fade_mode`：`None`、`Top Fade`、`Rounded Rect`，从结构上保证互斥。
- 节点参数重排为“全局合成参数在上，预设及受控参数在下”，`clip_if_too_tall` 收入高级参数。
- `Low Coins`：Rounded Rect ratio `0.255`，corner radius `0.90`，center scale `0.85`。
- `Naked-Eye 3D`：Top Fade ratio 调整为 `0.045`，背景大渐变保持 `0.52`。

### Compatibility

- 节点 ID 保持不变；由于内部生产节点统一升级，本版不兼容旧的双开关空间羽化参数，旧工作流需重新选择 `fade_mode`。

## v0.6.0 — 2026-09-16

整合 v0.5 之后已落地的功能，并统一 README、代码版本号和 Git 标签。

### Added

- 自动视频抠像：`GiftAutoShotSplit`、`GiftMaskCheckFrames`、`GiftAdaptiveMatting`；保持已验证的 V2 稀疏纠错算法，未合入其他实验策略。
- 执行节点时自动下载缺失的 TransNetV2 / MatAnyone2 权重，支持旧路径复用、SHA-256 校验、临时文件保护和离线开关。
- 内置 MIT 授权的 TransNetV2 推理代码，移除对外部切镜插件安装路径的依赖。
- 自动抠像可移植示例、依赖安装指南和第三方许可说明。
- `GiftIconAutoRestore`：光效恢复、边缘安全羽化、紧边裁切，以及预览 / 1280 RGBA / 168 RGBA 输出；附完整 ICON 工作流。

### Changed

- `FastBottomFitOverlay` 增加可选前景图像与遮罩贴回，Top Fade 同时作用于礼物底层与贴回前景，背景大渐变只作用于礼物底层。
- 增加 Custom / Low Coins / Standard / Naked-Eye 3D 预设、圆角矩形羽化、动态或固定尺寸 Packed 输出，以及中心缩放。
- README 按安装、示例、合成、抠像、节点索引和迁移重新组织；明确按需下载权重与安装插件依赖的区别。
- 入口导出 `__version__ = "0.6.0"`；新增文档链接、节点覆盖和版本一致性检查。

### Compatibility and verification

- 旧合成节点 ID 保持不变；不连接可选前景输入仍可用于普通合成。
- 三个新抠像节点使用正式 ID；不注册重复 Research 别名、不自动卸载旧节点包或覆盖旧工作流。
- MatAnyone2 / RMBG 等代码依赖仍需独立安装；模型授权不随本仓库 MIT 许可改变。
- 抠像合并时通过 104 项单元测试；空模型目录真实下载与关闭下载后的复用通过。
- 本次文档与版本整理后通过 107 项单元测试，包含节点索引、相对链接和版本一致性检查。
- 同参数 124 帧、512×512 新旧链路对照中，导出的 8-bit 遮罩 PNG 逐像素一致。这不是全量素材质量保证或速度基准。

## Earlier versions

### v0.5

- Added portable Gift PostFX and Gift Chroma Master video example workflows.
- Bundled two demo videos and one livestream background image with verified hashes.
- Added conflict-safe, idempotent example asset installation for drag-and-run workflows.
- Migrated the Chroma example from legacy `ProChroma*V5` IDs to current `GiftChromaMaster*` IDs and removed local temp paths.

### v0.4

- Added `Gift Chroma Master` with one production node and six expert/helper nodes.
- Includes only the GPU-accelerated chroma implementation; V3/V4/Args and legacy web code are not included.
- Added four vectorized Gift Mask & Sequence nodes and fixed one-frame fade, upstream-mask mutation, short-mask and size-alignment issues.
- Refactored `Fast Gift PostFX` for automatic CUDA frame chunking, OOM fallback, lower memory use and a faster CPU path while preserving its original node ID and required inputs.
- Added duplicate-registration checks and a full regression test suite.

### v0.3

Added AE-style RGBA tools:

- Added `AE Unmult RGBA`
- Added `AE Alpha Over RGBA`
- Added blend mode dropdown
- Added foreground opacity slider
- Added background opacity slider
- Added RGBA normal/source-over compositing workflow

---

### v0.2

Added fast post-processing tools:

- Bloom
- Chromatic Aberration
- Sharpen
- Saturation / Contrast / Brightness controls

---

### v0.1

Initial utility nodes:

- Fast Bottom Fit Overlay
- Time Remap Speed Presets

---
