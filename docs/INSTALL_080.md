# GiftHelperSuite 0.8.0 安装与模型下载

两个新版工作流只使用 **GiftHelperSuite 和 ComfyUI 核心节点**。无需单独安装 LayerStyle Advance、KJNodes、Impact Pack、MatAnyone、VHS 或其他 Gift 插件。模型权重不随 Git 分发。

| 示例 | 用途 | 首次运行可能下载 |
| --- | --- | --- |
| [黑底礼物 · BEN3](../example_workflows/Gift_Black_BEN3.json) | 批量分割、原片光效恢复、收边和贴底合成 | BEN3，约 465 MB |
| [中价 3D · 智能纠偏](../example_workflows/Gift_Mid3D_Hybrid.json) | 按镜头抽帧、风险筛选、按需纠偏、传播与切镜修复 | 复用 BEN3。六份模型合计约 14.24 GB，另有约 1 MB 的 MatAnyone2 推理组件 |

两个示例固定输出 **30 fps**。先跑黑底可验证解码、BEN3 和编码器。中价示例 #55 只选风险帧，#57 没有选中帧时，#34 不执行，三份纠偏模型也不会下载。

## 安装或升级

在含 `main.py` 的 ComfyUI 根目录打开终端。已有套件的用户先备份自己的改动，直接执行更新命令，避免出现两个套件目录。

**全新安装**

```shell
git clone https://github.com/lingziwyh/ComfyUI-GiftHelperSuite.git custom_nodes/ComfyUI-GiftHelperSuite
```

**更新已有的 Git 安装**

```shell
git -C custom_nodes/ComfyUI-GiftHelperSuite status --short
git -C custom_nodes/ComfyUI-GiftHelperSuite pull --ff-only
```

若之前通过 ZIP 安装，先将旧目录移到 `custom_nodes` 外备份。解压新版后确认 `custom_nodes/ComfyUI-GiftHelperSuite/__init__.py` 存在，避免多套一层目录。

**从独立插件迁移**　先退出 ComfyUI。仅对已经单独安装过的以下目录，在目录名末尾加 `.disabled`，或移到 `custom_nodes` 外备份。套件继续注册相同节点 ID，旧图无需更换这些节点。

- `GiftBEN3Batch`、`GiftBlackFast`、`GiftHybridChecks`、`GiftAdaptiveMattingV2`
- `GiftMid3DFast`（保留旧接口）和 `GiftRMBG3CheckFrames`（自 0.7.0 起已内置）

旧图如仍在使用 `GiftGuardTransition`、`Float` 或 VHS 节点，请保留原先的 GiftKleinVisionGuard、ComfyLiterals 或 VideoHelperSuite。旧图直接使用的 LayerStyle Advance、KJNodes、Impact Pack 也请保留。新版中价 3D 使用套件的 `GiftSweepTransition` 和核心 `PrimitiveFloat`。两个新版示例都无需安装这三套旧依赖。旧版双通道和自动视频示例的依赖见[原视频抠像指南](../README_VIDEO_MATTING.md)。

## 运行环境

已有依赖的同事只需拉取仓库，重启 ComfyUI、刷新页面，再将 example_workflows 中的新版 JSON 拖入画布。首次安装可通过 ComfyUI Manager 安装本仓库的 [requirements.txt](../requirements.txt)。纯 Git 更新不会自动运行 pip。如果当前环境缺包，使用启动 ComfyUI 的同一个 Python 补齐依赖。

```shell
python -m pip install -r custom_nodes/ComfyUI-GiftHelperSuite/requirements.txt
```

- 验证环境为 ComfyUI 0.49.3、Python 3.11、Transformers 4.57.3。两图需要支持 V3 节点的 ComfyUI。中价 3D 纠偏还需核心支持 Fibo2、TextEncodeFibo2 和 trained_size。旧版本请先更新核心及配套依赖。
- 需要 OpenCV、OmegaConf、带 DINOv3ViTModel 的 Transformers 和支持 libx264 的 FFmpeg。FFmpeg 优先使用 PATH，找不到时尝试 imageio-ffmpeg。已有 opencv-contrib-python 等可用的 cv2 时，无需重复安装不同的 OpenCV 发行包。详见[批量视频读写](../README_BATCH_VIDEO.md)。
- 两图 #4 默认 CUDA。没有 CUDA 时可在加载器中选择 CPU。不要为了更新本套件手工替换 torch 或 CUDA。
- 从文件拖入时请使用本仓库 example_workflows 中的新版本。旧版的外部节点连接不会被重写。

## 模型下载与目录

文件名为固定版本的直接下载链接。目录相对 ComfyUI 根目录，缺少时自行新建。下载后保留文件名。套件仓库不含模型权重。

| 用途 | 下载文件 | 目标目录 | 获取方式 |
| --- | --- | --- | --- |
| 两图 #4 · BEN3 | [ben3.pth](https://huggingface.co/PramaLLC/BEN3/resolve/65375e59851e9ce58ca5033bfa44f4ff75aa00d5/ben3.pth) | `models/BEN/` | 套件首次执行时按需下载 |
| 中价 #9 · 切镜 | [transnetv2-pytorch-weights.pth](https://huggingface.co/MiaoshouAI/transnetv2-pytorch-weights/resolve/a97542e4eb22e3af904ac13b10cf06da507e2ff1/transnetv2-pytorch-weights.pth) | `models/GiftHelperSuite/` | 套件可自动下载 |
| 中价 #6 · 时序传播 | [matanyone2.pth](https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth) | `models/GiftHelperSuite/` | 套件可自动下载 |
| 中价 #34 · RMBG 3.0 | [rmbg3_int8_convrot.safetensors](https://huggingface.co/briaai/RMBG-3.0-Comfy/resolve/63880aa074782b09e7ae17184960dfd6de70ab85/diffusion_models/rmbg3_int8_convrot.safetensors) | `models/diffusion_models/` | 按需下载，约 8.41 GB |
| 中价 #34 · 文本编码器 | [qwen3vl_4b_int8_convrot.safetensors](https://huggingface.co/briaai/RMBG-3.0-Comfy/resolve/63880aa074782b09e7ae17184960dfd6de70ab85/text_encoders/qwen3vl_4b_int8_convrot.safetensors) | `models/text_encoders/` | 按需下载，约 4.86 GB，类型选 `fibo2` |
| 中价 #34 · FLUX.2 VAE | [flux2-vae.safetensors](https://huggingface.co/Comfy-Org/Flux-2-Dev/resolve/9630c1b4b6e690497ae0c19bb6b1b35d4ebedcb7/split_files/vae/flux2-vae.safetensors) | `models/vae/` | 按需下载，约 336 MB |

**MatAnyone2 推理组件**　如果已装兼容的 ComfyUI-MatAnyone，继续复用它。没有安装时，#6 首次执行会从 [FuouM/ComfyUI-MatAnyone 固定提交](https://github.com/FuouM/ComfyUI-MatAnyone/tree/87cbce38c03bb359471bd23704ebd1720e98a842) 获取[源码存档](https://codeload.github.com/FuouM/ComfyUI-MatAnyone/zip/87cbce38c03bb359471bd23704ebd1720e98a842)，核验固定 SHA-256 后只在隔离的临时目录中加载推理模块和配置，不执行仓库的插件入口、注册外部节点或运行安装脚本。离线使用时把原 ZIP 放入 `models/GiftHelperSuite/ComfyUI-MatAnyone-87cbce38.zip`，保持压缩状态。该组件及其权重受上游许可约束。

- 复用已有的 `models/unet/`、`models/clip/`、`models/VLM/transnetv2-pytorch-weights/`、`models/MatAnyone2/` 或 `models/matanyone2/`。已有外部 MatAnyone 插件时还会检查它的 checkpoint 目录。
- #9、#6、#34 可以分别关闭 `auto_download`。启动前设置环境变量 `GIFT_HELPER_AUTO_DOWNLOAD=0` 可禁止本套件自动下载上述权重和源码存档。离线请先准备所需文件。
- 以本表固定版本为准。套件先校验再使用文件，已有同名文件校验不符时会报错并保留原件。代理阻断、下载不完整或上游归档变化时，按报错中的地址和目录检查。不要跳过校验。
- 核对时六个直链均可匿名访问。若上游改为需登录或确认许可，请在对应项目页面按要求操作。**下载权限和商用授权是两件事。** [BEN3](https://huggingface.co/PramaLLC/BEN3) 模型卡标为 MIT。[RMBG 3.0 Comfy](https://huggingface.co/briaai/RMBG-3.0-Comfy) 标为 CC BY-NC 4.0。[MatAnyone2](https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt) 和 [FLUX.2](https://huggingface.co/Comfy-Org/Flux-2-Dev) 也有非商业使用条款。商用前请分别确认授权。另见[第三方许可](../THIRD_PARTY_NOTICES.md)。

<details>
<summary>校验下载文件的 SHA-256</summary>

Windows PowerShell 可执行 `Get-FileHash -Algorithm SHA256 -LiteralPath .\models\BEN\ben3.pth`，其他文件替换路径即可。套件自动校验上表六份模型和 MatAnyone2 推理组件。校验不通过时先将旧文件移出搜索目录备份，再放入完整权重。

```text
9cdac727cb8df75158fc996af8c311b5f61590e638710b6b8af3c6eee4f90e97  ben3.pth
46520d66d4bf60414a4d82e0e94a92442ff950e34517a3718b2e54815e642b53  transnetv2-pytorch-weights.pth
5e9821e4087231427376b437c85bb6e072b41e582314f06fd524f75bc4af5914  matanyone2.pth
bc29b9a87ed378596c5ca5bc0c5bdfaa8aabc8415d33f3c767f9a3cbd9fd566d  rmbg3_int8_convrot.safetensors
32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c  qwen3vl_4b_int8_convrot.safetensors
d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5  flux2-vae.safetensors
09165a22ef97b7c18271f2e2658d88be04a43b032b81eff6f7f650cec3de3c51  ComfyUI-MatAnyone-87cbce38.zip
```

</details>

## 跑通示例

1. 重启 ComfyUI 并刷新浏览器，拖入表中对应 JSON。套件启动时会把随附素材复制到 `input/`，保留已有同名文件。若关闭了自动复制，从 [assets](../example_workflows/assets/) 手动复制相应 MP4 和 `GiftHelperSuite_Example_Background_213ee241.png`。
2. **黑底**在 #1 选择 `GiftHelperSuite_Black_Orbit_0071961a.mp4`，#24 加载背景。#7 批量提取主体，#18 叠回原片光效。查看 #23 直播间预览、#25 左右打包和 #31 对照视频。
3. **中价 3D** 在 #13 选择 `GiftHelperSuite_PostFX_Source_bebfe94a.mp4`，#8 加载背景。#58 将高分辨率示例缩到约 0.5 MP，换成自己的视频并希望沿用输入尺寸时，可旁路 #58 并按需关闭 #13 的 `align_to_8`。在 #1、#2、#32、#38 分别看预览、打包、对照和主体遮罩。
4. 默认输出到 `temp/`，需要长期保留时在对应写入节点启用 `save_output`，结果写入 `output/`。输出为无声视频，按帧序以 30 fps 播放，不补帧。显存不足时可先将 #7 的 `batch_size` 从 4 调至 2 或 1。两个示例的贴底合成均设置 `chunk_size=2`，原 `FastBottomFitOverlay` 旧图未提供该参数时默认整批处理。
