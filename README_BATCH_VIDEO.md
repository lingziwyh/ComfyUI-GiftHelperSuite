# 批量视频读写

在支持 V3 节点和视频预览的 ComfyUI 中，安装一种支持 cv2 的 OpenCV 发行包 及支持 libx264 的 FFmpeg。优先使用 PATH 中的 ffmpeg，否则尝试 imageio-ffmpeg。与原工作流核对画面时请使用同一套 FFmpeg、OpenCV 和编码参数。不同编码器版本可能产生不同像素值。

将资源管理器中的单个视频拖到 **礼物视频｜批量读取** 的预览框内，看到绿色虚线后松手。ComfyUI 会将文件上传到 input，自动选中并更新预览。也可使用原来的上传按钮。更新插件后请刷新前端页面。

- **GiftBatchVideoLoad** 选择或上传本地视频，返回 RGB 图像批次、帧数和抽帧后的帧率。默认每次转换 8 帧，保留所有帧。frame_load_cap 为 0 时读到文件末尾。skip_first_frames 从头跳过指定帧数，select_every_nth 控制抽帧间隔。align_to_8 按原 AnimateDiff 工作流对齐到最近的 8 的倍数，需要保持原始宽高时关闭。分批转换会减少临时拷贝，整段图像仍驻留内存。
- **GiftBatchVideoSave** 把主图像接入 images，另可接入等长的 packed 和 comparison 图像序列。每批传输 4 帧，独立编码各路视频。默认 30 fps、libx264、CRF 19、yuv420p、BT.709，画面宽高为奇数时复制末列或末行补齐。仅支持 RGB，无音轨，输入帧按顺序写入，不插帧。改变输出帧率会改变播放时长。
- **GiftBatchVideoView** 连接写入节点的 files 端口，选择已连接的 Packed、Comparison 或 Preview。复用同一批文件，不再编码。

HEVC 输入在首次读取时会生成长边至多 640 像素的 H.264 无声预览，保存在 ComfyUI/temp/GiftInput。仅用于浏览器显示。实际处理仍使用源视频的解码帧。再次以相同参数读取未修改的素材时可以复用预览。

默认写到 ComfyUI/temp。要持久保留请打开 save_output，文件会写到 ComfyUI/output。filename_prefix 为相对路径和文件名前缀。save_metadata 打开时，MP4 和同名首帧 PNG 中会带工作流及提示信息。全局禁用元数据时会尊重全局设置。分享成片前请考虑工作流中可能包含的私人信息。

这组节点用于直播礼物的无声 RGB 序列工作流，不能直接替代需要音频、透明编码、速度重采样或跨队列分批的节点。
