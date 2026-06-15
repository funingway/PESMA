# PESMA — 视频智能字幕添加系统

**P**recise **E**mbedded **S**ubtitle **M**anagement & **A**lignment

基于 Cohere ASR 大模型的智能字幕生成软件，支持本地视频导入、自动语音识别（ASR）、实时字幕预览与编辑、字幕样式自定义、导出带字幕视频等功能。

---

## 功能特性

### 语音识别
- **多切片模式**：VAD 自动切片 / 手动固定时长切片 / 全文识别
- **14 种语言**：中、英、日、韩、法、德、意、西、葡、阿、荷、波、希、越
- **wav2vec2 强制对齐**：词级时间戳精度 ~45ms
- **FFsubsync 同步**：MFCC + DTW 动态时间规整字幕-音频对齐
- **GPU 加速**：支持 CUDA 12.8 + PyTorch 2.10

### 字幕编辑
- **实时预览**：独立 QLabel 图层，字幕与视频互不干扰
- **拖拽调整**：竖直位置拖拽 + 尺寸缩放，立即全局生效
- **表格编辑**：双击时间戳弹出 HH:MM:SS.ms 格式编辑，双击文本弹出多行编辑
- **智能排序**：上移/下移字幕，自动维护时间戳顺序
- **插入分割**：在当前字幕后插入新字幕，按时间比例自动分配
- **自动分段**：超长字幕（>N 字符）自动按标点拆分，N 可配置

### 字幕样式
- **字体**：系统字体 + 自定义 .ttf/.ttc/.otf 文件
- **颜色**：文字色、背景色（含透明度）、描边色
- **布局**：顶部/中间/底部位置、边距、最大字数
- **实时预览**：样式对话框内实时预览效果
- **同步偏移**：±5s 字幕时间整体微调

### 视频导出
- **多线程并行渲染**：6 线程 PoolExecutor 渲染字幕帧
- **显示比例匹配**：自动计算显示缩放比，导出与显示一致
- **GPU 编码**：h264_nvenc 优先，回退 libx264
- **SRT 导入/导出**：标准字幕格式互转

---

## 技术栈

| 组件 | 技术 |
|------|------|
| 界面框架 | PyQt5 |
| 视频处理 | OpenCV + ffmpeg-python |
| 音频处理 | soundfile + librosa + pydub |
| 语音识别 | Cohere ASR (transformers) + CohereX |
| 强制对齐 | wav2vec2 |
| GPU 加速 | PyTorch 2.10 + CUDA 12.8 |
| 图像渲染 | PIL/Pillow |
| 数值计算 | NumPy + SciPy |

---

## 项目结构

```
PESMA/
├── main.py                 # 程序入口
├── readMe.md               # 项目说明
├── config/
│   └── settings.json       # 用户配置
├── core/
│   ├── asr_engine.py       # CohereX ASR 识别封装
│   ├── video_parser.py     # 视频解析 + 音频提取 + 切片
│   ├── subtitle_renderer.py # 字幕渲染（PIL）
│   └── thread_manager.py   # 线程池管理
├── ui/
│   ├── main_window.py      # 主窗口（菜单、工具栏、导出）
│   ├── video_widget.py     # 视频播放器 + 独立字幕图层
│   └── subtitle_table.py   # 字幕表格（编辑、排序、插入）
├── utils/
│   ├── audio_utils.py      # 静音检测 + 音频切片 + 字幕对齐
│   ├── memory_manager.py   # 内存管理 + 临时文件清理
│   └── logger.py           # 日志管理
├── CohereXModel/           # Cohere ASR 模型文件
├── CohereX-main/           # CohereX 工具库
├── models/                 # 模型软链接
├── temp/                   # 临时音频切片
├── logs/                   # 运行日志
├── output/                 # 导出输出
├── tests/                  # 单元测试
└── Release/                # PyInstaller 打包输出
```

---

## 环境配置

### 1. 创建虚拟环境
```bash
conda create -n IASR_env python=3.12 -y
conda activate IASR_env
```

### 2. 安装 PyTorch（CUDA 12.8）
```bash
pip install torch-2.10.0+cu128-cp312-cp312-win_amd64.whl
pip install torchvision-0.25.0+cu128-cp312-cp312-win_amd64.whl
pip install torchaudio-2.10.0+cu128-cp312-cp312-win_amd64.whl
```

### 3. 安装依赖
```bash
pip install opencv-python PyQt5 ffmpeg-python pydub sounddevice soundfile
pip install librosa safetensors sentencepiece huggingface-hub nltk pandas
pip install transformers>=5.0.0 kaldiio pyannote-audio speechbrain accelerate
pip install psutil scipy
```

### 4. 安装 CohereX（开发模式）
```bash
pip install -e CohereX-main/ --no-deps
```

---

## 使用说明

### 启动
```bash
python main.py
```

### 工作流程
1. **文件 → 打开视频**：加载本地视频文件（支持 mp4/avi/mkv/mov/flv/wmv/webm）
2. **设置 → 识别设置**：选择切片模式、语言、VAD 方法
3. **点击 🎤 开始识别**：自动提取音频 → 切片 → ASR 转录 → 强制对齐 → 断句
4. **预览字幕**：播放视频，字幕以独立图层实时显示
5. **编辑字幕**：右侧表格编辑时间/文本，↕ 位置 / 🔤 大小调整字幕
6. **工具 → FFsubsync 同步**：DTW 对齐优化字幕时间戳
7. **文件 → 导出字幕视频**：多线程渲染，输出带字幕的 MP4

### 字幕调整
- **↕ 位置**：上下拖拽移动字幕（水平强制居中）
- **🔤 大小**：上下拖拽/滚轮调整字幕高度（字体自动适配）
- 调整立即全局生效，无需确认

### 字幕编辑（右侧面板）
- **双击时间戳**：弹出 HH:MM:SS.ms 格式编辑框
- **双击文本**：弹出多行文本编辑框
- **↑ 上移 / ↓ 下移**：交换字幕顺序
- **↩ 插入到当前后**：按时间比例分配，不改变当前字幕文本
- **＋ 添加 / ✕ 删除**：手动增删字幕

---

## 配置说明

```json
{
    "model": {
        "language": "zh",           // 识别语言
        "slice_mode": "vad",        // vad | manual | full
        "slice_duration": 30.0,     // 手动切片时长（秒）
        "vad_method": "firered",    // firered | pyannote | none
        "max_new_tokens": 448,      // 每 chunk 最大 tokens
        "chunk_size": 30.0          // 自动分块大小（秒）
    },
    "subtitle": {
        "font": "微软雅黑",          // 字体
        "font_size": 24,            // 字号
        "color": "#FFFFFF",         // 文字颜色
        "background_color": "#000000", // 背景颜色
        "background_alpha": 128,    // 背景透明度 (0-255)
        "position": "bottom",       // bottom | middle | top
        "margin_bottom": 50,        // 底部边距
        "outline": true,            // 描边开关
        "outline_color": "#000000", // 描边颜色
        "outline_width": 2,         // 描边宽度
        "max_chars_per_segment": 15, // 每段最大字符数
        "sync_offset": 0.0          // 同步偏移（秒）
    },
    "export": {
        "codec": "libx264",         // 视频编码器
        "bitrate": "5000k",         // 码率
        "output_dir": "./output"    // 输出目录
    }
}
```

---

## 许可证

本项目仅供学习和研究使用。Cohere ASR 模型遵循 Apache-2.0 许可证。

---

## 致谢

- [CohereX](https://github.com/nharmon/coherex) — VAD + wav2vec2 强制对齐
- [Cohere Transcribe](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) — ASR 大模型
- [WhisperX](https://github.com/m-bain/whisperX) — 架构灵感
