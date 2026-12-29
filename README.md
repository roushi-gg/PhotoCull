# PhotoCull — 工作照片智能筛选工具

面向 Windows 10/11 政企单位、会议活动、调研跟拍等工作摄影场景的**本地离线批量初筛、场景分组、量化评分与 PNG+RAW 成对归档工具**。

---

## 核心特性

- **默认 100% 离线**：所有本地 AI 推理仅依赖轻量化 `onnxruntime` 与新版 `mediapipe` Tasks API（总模型约 98 MB，零 PyTorch/CUDA 依赖）；未显式勾选授权时绝不外发任何照片数据。
- **三层漏斗 + 三条评分路径**：
  1. **Layer 1 极速配对与基础规则**：兼容中文/空格路径，大小写不敏感配对 PNG/JPG 与 `.ARW/.NEF/.CR3`；优先用 `rawpy.extract_thumb()` 极速提取内嵌预览并缩放至 `1024px` 落盘；按时间断层自动切分一级项目；检测死黑/死白曝光废片。
  2. **Layer 2 本地视觉初筛**：ONNX CLIP ViT-B/32 自动聚类二级取景机位；两级 YOLO11n + MediaPipe Tasks `FaceLandmarker`（`eyeBlink` + 眼裂纵横比 EAR 双判据）精准检测主人物闭眼；仅对人脸/主体框测锐度，**绝不误杀大光圈虚化人像**。
  3. **Layer 3 三条可选精排路径**：
     - **路径 A（纯本地极速，默认离线）**：本地规则打分，严格按含人物（20/30/15/35）与无人物空镜（30/45/25）动态权重计算总分。
     - **路径 B（OpenAI 兼容 API / 本地 Ollama 直连）**：显式勾选隐私授权后自动并发送审场景拼图，支持断点续跑不浪费 Token。
     - **路径 C（离线拼图 + 自用网页大模型中转）**：按场景导出 3×3/4×3 带短编号网格拼图 + 标准提示词，复制任意大模型回复的 CSV / Markdown / JSON 粘贴回软件即可宽容解析与增量合并。
- **绝对防误删与一键回滚**：废片默认进入 `_废片隔离区`，删除严格走 Windows 回收站（`send2trash`）；所有移动/复制保持 PNG+RAW 成对同步并写入 `action_log.json`，支持一键 100% 撤销。

---

## 快速上手

### 方式一：绿色版直接运行（推荐摄影师使用）
1. 获取打包好的 `PhotoCull/` 文件夹（内含 `PhotoCull.exe` 及同级 `models/` 离线模型目录）。
2. 双击 `PhotoCull.exe` 启动桌面窗口，无需安装 Python。

### 方式二：源码运行（开发者）
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_models.py
# 启动桌面 GUI
.\.venv\Scripts\python.exe -m app.main
# 或使用阶段一 CLI 引擎
.\.venv\Scripts\python.exe -m app.cli --input "D:\2026会议照片" --output "D:\输出目录"
```

### 打包 Windows `--onedir` 绿色版
```powershell
scripts\build_win.bat
```
打包产物位于 `dist\PhotoCull\`，包含 `PhotoCull.exe` 与外置 `dist\PhotoCull\models\` 目录。

---

## 常见问题排查

1. **提示缺少模型文件**：运行 `.\.venv\Scripts\python.exe scripts\download_models.py`，脚本优先走国内镜像 `hf-mirror.com` 自动下载并校验 3 个模型至 `models/`。
2. **如何接入本机离线大模型（零数据出内网）**：安装 [Ollama](https://ollama.com/) 并拉取视觉模型（如 `ollama pull qwen2.5vl:7b`），在软件第 3 步点击「一键填入本地 Ollama 预设」，勾选授权框即可本机直连。
3. **误操作了移动归档怎么办**：在第 5 步点击「一键撤销上次操作」，系统会按 `action_log.json` 逆序将已移动的 PNG 和 RAW 原片 100% 恢复至原位。
