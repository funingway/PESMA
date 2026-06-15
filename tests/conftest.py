"""pytest 配置文件 - 提供共享 fixtures 和测试环境设置"""
import os
import sys
import json
import tempfile
import shutil
from pathlib import Path
import pytest

# 将项目根目录添加到 Python 路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


@pytest.fixture(scope="session")
def project_root():
    """项目根目录路径"""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def test_config():
    """测试用配置"""
    return {
        "model": {
            "path": "E:/project/IASRSystem/CohereXModel",
            "name": "CohereLabs/cohere-transcribe-03-2026",
            "device": "cpu",
            "device_index": 0,
            "compute_type": "default",
            "language": "auto",
            "vad_method": "none",
            "vad_onset": 0.5,
            "vad_offset": 0.5,
            "batch_size": 1,
            "chunk_size": 30.0,
            "suppress_numerals": False,
            "punctuation": True,
            "max_new_tokens": 448,
            "align_backend": "wav2vec2",
            "align_model": None,
            "lid_method": "speechbrain",
        },
        "video": {
            "fps": 30,
            "hw_acceleration": True,
            "double_buffer": True,
        },
        "audio": {
            "sample_rate": 16000,
            "energy_threshold_ratio": 0.03,
            "min_silence_len_ms": 300,
            "min_audio_len_ms": 500,
            "window_size": 1024,
        },
        "subtitle": {
            "font": "Arial",
            "font_size": 24,
            "color": "#FFFFFF",
            "background_color": "#000000",
            "background_alpha": 128,
            "position": "bottom",
            "margin_bottom": 50,
            "outline": True,
            "outline_color": "#000000",
            "outline_width": 2,
            "max_chars_per_line": 50,
        },
        "export": {
            "format": "mp4",
            "codec": "h264",
            "bitrate": "5000k",
            "output_dir": "./output",
        },
        "performance": {
            "max_memory_mb": 4096,
            "max_gpu_batch_size": 1,
            "asr_thread_count": 2,
            "temp_cleanup_on_exit": True,
        },
        "paths": {
            "temp_dir": "./temp",
            "model_dir": "./models",
            "output_dir": "./output",
        },
    }


@pytest.fixture
def temp_dir():
    """临时目录 fixture"""
    tmp = tempfile.mkdtemp(prefix="iasr_test_")
    yield tmp
    # 清理
    try:
        shutil.rmtree(tmp, ignore_errors=True)
    except Exception:
        pass


@pytest.fixture
def sample_subtitles():
    """示例字幕数据"""
    return [
        {"text": "Hello world", "start": 0.0, "end": 1.5, "id": 0},
        {"text": "This is a test", "start": 1.5, "end": 3.0, "id": 1},
        {"text": "Third subtitle", "start": 3.0, "end": 5.0, "id": 2},
    ]


@pytest.fixture
def sample_srt_content():
    """示例 SRT 内容"""
    return """1
00:00:00,000 --> 00:00:01,500
Hello world

2
00:00:01,500 --> 00:00:03,000
This is a test

3
00:00:03,000 --> 00:00:05,000
Third subtitle
"""


def pytest_configure(config):
    """pytest 配置钩子"""
    config.addinivalue_line(
        "markers",
        "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers",
        "gpu: marks tests that require GPU"
    )
    config.addinivalue_line(
        "markers",
        "model: marks tests that require downloading ASR model"
    )
