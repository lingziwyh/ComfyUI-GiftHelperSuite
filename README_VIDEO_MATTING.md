# 自动视频前景遮罩 / Automatic video matting

## v0.8.0 内置工作流

[安装与模型下载](docs/INSTALL_080.md) · [黑底 BEN3](example_workflows/Gift_Black_BEN3.json) · [中价 3D 混合抠像](example_workflows/Gift_Mid3D_Hybrid.json)

- 黑底示例用 #7 批量推理，#27 向内收 3 像素，#18 从原始 RGB 恢复光效、从后处理画面取主体。#22 贴底合成，默认每批 2 帧。
- 中价示例由 #9 切镜，#10 抽检查帧。#55 的 threshold 越低，送审越敏感。budget 是每镜头检查帧的送审比例上限，向上取整。#57 只在有风险帧时请求 #34，异常候选保留 BEN3 结果。
- #6 使用 MatAnyone2 双向传播并做结构和转场保护。#11 合并镜头，#49 修复切镜交界的近景掠过。#29 将原片接入图层与前景，主体遮罩接前景保护。#39 统一设为 30 fps。#58 控制示例用的缩放，生产素材需要原尺寸时可旁路。
- 两份示例可以直接用本套件运行。下方旧工作流依赖仅针对原模板。算法可降低误遮与跳变风险，不能保证所有素材都不闪烁。

## 旧版黑底礼物双通道抠像

下载 [Gift_Black_Background_Dual_Matting.json](example_workflows/Gift_Black_Background_Dual_Matting.json) 并拖入 ComfyUI。默认素材为 640 × 640 的无声星环动画，共 60 帧。#1 可换成自己的黑底视频，#24 可换成直播间背景。

### 安装

1. 安装或更新 [GiftHelperSuite](README.md) 至 v0.7.0 或以上。原来单独装过 `GiftRMBG3CheckFrames` 的用户，请把旧插件文件夹移到 `custom_nodes` 外备份，避免同名节点相互覆盖。原工作流可直接复用。
2. 使用带 `TextEncodeFibo2`、`trained_size` 和 CLIP 类型 `fibo2` 的 ComfyUI。实测核心版本为 `v0.47.1`。较旧的核心可能在 #12 校验时拒绝 `fibo2`，或在 #7 执行时提示需更新。
3. 用 Manager 按需安装下表插件（MatAnyone 可选），或在 `ComfyUI/custom_nodes` 下分别克隆仓库。手动安装时，用运行 ComfyUI 的 Python 对每个插件执行 `python -m pip install -r 插件目录/requirements.txt`。确认 VideoHelperSuite 可以调用带 libx264 的 FFmpeg。

| 依赖 | 用途 | 测试提交 |
| --- | --- | --- |
| [ComfyUI-MatAnyone](https://github.com/FuouM/ComfyUI-MatAnyone) | #8 复用本地 MatAnyone2，可选 | `87cbce38` |
| [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | #1 和三个视频输出 | `775ae691` |
| [KJNodes](https://github.com/kijai/ComfyUI-KJNodes) | #27 收缩遮罩，#30、#32 拼接对比 | `a3e7a0ed` |
| [Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) | #28 将各镜头的遮罩按序合批 | `8e17af95` |

将以下三份权重放到对应目录，随后重启 ComfyUI 并刷新页面。若已有同名文件，先核对工作流内 `properties.models` 的 SHA-256。#4 也能读取 `models/unet`。模型以外的两个辅助权重见下方「缺失权重自动下载」。

| 加载节点 | 下载文件 | 相对 ComfyUI 的目录 |
| --- | --- | --- |
| #4 UNETLoader | [rmbg3_int8_convrot.safetensors](https://huggingface.co/briaai/RMBG-3.0-Comfy/blob/63880aa074782b09e7ae17184960dfd6de70ab85/diffusion_models/rmbg3_int8_convrot.safetensors) | `models/diffusion_models/` |
| #12 CLIPLoader，类型 `fibo2` | [qwen3vl_4b_int8_convrot.safetensors](https://huggingface.co/briaai/RMBG-3.0-Comfy/blob/63880aa074782b09e7ae17184960dfd6de70ab85/text_encoders/qwen3vl_4b_int8_convrot.safetensors) | `models/text_encoders/` |
| #5 VAELoader | [flux2-vae.safetensors](https://huggingface.co/Comfy-Org/flux2-dev/blob/9630c1b4b6e690497ae0c19bb6b1b35d4ebedcb7/split_files/vae/flux2-vae.safetensors) | `models/vae/` |

### 运行与验收

- #7 在每个镜头的首尾和间隔检查帧上运行 RMBG 3.0。#8 传播并纠偏。套件在内存中为本次加载设置 `pretrained_resnet=False`，使用完整 MatAnyone2 权重初始化，无需修改第三方 YAML 或另下 ResNet。
- #29 只处理主体 RGB，#14 写入收缩后的遮罩。#16 直接从原片以 Max RGB 提取光效。#18 将主体叠在光效上，输出直通 Alpha，#22 在打包时预乘。
- #23 显示直播间效果，#25 输出 1440 × 1280 的左右打包视频，左侧为灰度 Alpha，右侧为预乘 RGB。#31 同屏显示直播间、原片和打包结果。默认预览保存在 `temp/GiftHelperSuite/BlackMatting/`，需要持久保存时打开相应输出节点的 `save_output`。
- 三路均固定 **30 fps**，输入按原帧序读取。24 fps 素材会以 1.25 倍速度播放。检查星环暗部、卫星运动和外围星芒时，避开首尾各 5 帧的渐隐区间。
- 如果提示找不到输入，请从 [assets](example_workflows/assets) 复制 `GiftHelperSuite_Black_Orbit_0071961a.mp4` 和 `GiftHelperSuite_Example_Background_213ee241.png` 到 `ComfyUI/input/`，再刷新文件列表。

## 视频抠像节点

四个节点均位于 `GiftHelperSuite/Video Matting`。

| 节点 ID | 显示名 | 职责 |
| --- | --- | --- |
| `GiftAutoShotSplit` | Gift Auto Shot Split / 自动切镜 | TransNetV2 切镜及局部硬切点对齐，输出镜头列表 |
| `GiftMaskCheckFrames` | Gift Mask Check Frames / 遮罩检查帧 | 每镜头间隔采样，始终包含首帧和尾帧 |
| `GiftRMBG3CheckFrames` | Gift RMBG 3.0 / 检查帧抠像 | 逐帧推理，恢复原片分辨率和顺序 |
| `GiftAdaptiveMatting` | Gift Adaptive Matting / 自适应视频抠像 | MatAnyone2 时序传播、稀疏分歧纠错和局部反向回补 |

链路：视频 → 自动切镜 → 检查帧 → 自动抠图 → 自适应视频抠像 → MASK 列表转批次 → 原渐变合成。
这次发布保留已运行的 V2 时序算法，不混入其他尚未统一验证的实验策略。
改名不代表已消除闪烁、透明物体实心化或前景漏选。

## 原版自动视频抠像示例的依赖

以下列表适用于 `Gift_Auto_Video_Matting.json`。黑底示例的 #7 已内置，使用上方的安装清单。

- [FuouM/ComfyUI-MatAnyone](https://github.com/FuouM/ComfyUI-MatAnyone)（可选）：需支持 `MatAnyone2`；已测试 2.1.4 / commit `87cbce38c03bb359471bd23704ebd1720e98a842`。
- [1038lab/ComfyUI-RMBG](https://github.com/1038lab/ComfyUI-RMBG)：提供 InSPyReNet / RMBG 等检查帧遮罩。
- [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)：示例的视频读取和导出。
- [Impact Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) 提供 `MaskListToMaskBatch`。

通过 ComfyUI Manager 或对应仓库安装；依赖请使用启动 ComfyUI 的同一个 Python。
**不会在运行中自动 git clone 或 pip install，不会升级 torch/CUDA。**
未安装 MatAnyone2 插件时，按[新版说明](docs/INSTALL_080.md)获取已固定版本的推理组件。
切镜模型代码已经内置，不再依赖 ComfyUI-Video-Segmentation，也不需要 TensorFlow。

## 缺失权重自动下载

只在执行相应节点时检查；安装、启动、打开工作流和读取参数列表不会触发模型下载。

| 模型 | 新下载的保存位置 | 下载来源 |
| --- | --- | --- |
| TransNetV2 | `ComfyUI/models/GiftHelperSuite/transnetv2-pytorch-weights.pth` | [MiaoshouAI 转换权重](https://huggingface.co/MiaoshouAI/transnetv2-pytorch-weights)（固定 revision） |
| MatAnyone2 | `ComfyUI/models/GiftHelperSuite/matanyone2.pth` | [官方 v1.0.0](https://github.com/pq-yang/MatAnyone2/releases/tag/v1.0.0) |
| InSPyReNet / RMBG | `ComfyUI/models/RMBG/...` | 由外部 RMBG 节点按所选模型自行下载 |

TransNetV2 / MatAnyone2 会复用旧路径的同一权重，不会重复下载：

- `models/VLM/transnetv2-pytorch-weights/transnetv2-pytorch-weights.pth`
- `models/MatAnyone2/matanyone2.pth` 或 `models/matanyone2/matanyone2.pth`
- 已加载的 ComfyUI-MatAnyone 插件目录中的 `checkpoint/matanyone2.pth`

本包下载采用临时文件、固定 SHA-256 校验和不覆盖式原子发布。下载中断、HTML 错误页或校验失败不会留下可误加载的正式权重；重新运行即可重试。已有不匹配文件会报错并保留，不会静默覆盖。
HTTP(S) 代理遵循 Python/操作系统代理设置。网络不可达时，错误信息提供直链和手工放置路径。

节点的 `auto_download=false` 可关闭该节点下载；也可在启动前设置 `GIFT_HELPER_AUTO_DOWNLOAD=0`。
**这个开关只管本包两种权重，不控制外部 RMBG 节点的下载。**
模型授权分别遵循上游条款，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 工作流与参数

[自动视频抠像示例](example_workflows/Gift_Auto_Video_Matting.json) 使用本包已有示例素材，不含个人盘符路径。
默认 InSPyReNet 只是可替换的示例选择，不是所有礼物的最佳模型；也可选 RMBG-2.0。

- `interval=12`：检查帧间隔，越小检查成本越高。
- `disagreement_threshold=0.025`：触发纠错阈值；调低会增加重新初始化，不保证画面更稳定。
- `focus_ratio=0.6`：分歧判断只关注上方 60%，不是裁掉下方遮罩。
- `n_warmup=10` / `max_internal_size=1024`：保留现有运行参数。
- 原版自动抠像示例按源视频帧率设置 Video Combine。黑底双通道示例固定为 30 fps。
- 合成节点用 `Naked-Eye 3D` 预设：Top Fade 0.03、背景渐变 0.52；手调渐变时先选 `Custom`，否则预设会覆盖手动值。

新工作流使用正式 ID，不注册重复的 Research 别名，也不卸载旧研究包。旧工作流可继续使用旧包。
迁移旧 Research 工作流时，按[迁移表](README.md#兼容与迁移)替换对应的节点类型和 `Node name for S&R`，保留节点 ID 和连线。
不要把其他 V3/Lucida 实验节点直接改成这些 ID，它们不是同一算法。

## 验证

使用 ComfyUI Python 在本仓库运行：

```text
python -m unittest discover -s tests -p "test_*.py"
```

单元测试使用小型本地夹具，不会下载模型。真实下载和 GPU 回归须另行执行。
