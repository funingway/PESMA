"""集成测试 - 端到端功能验证

测试各模块之间的协作和完整工作流。
"""
import os
import sys
import json
import tempfile
import time
import threading
import pytest

# Qt 初始化
try:
    from PyQt5.QtWidgets import QApplication
    _qapp = QApplication.instance()
    if _qapp is None:
        _qapp = QApplication(sys.argv)
except ImportError:
    pass

from core.video_parser import VideoParser
from core.subtitle_renderer import SubtitleRenderer
from core.thread_manager import TaskQueue, WorkerPool
from utils.audio_utils import AudioAnalyzer
from utils.memory_manager import MemoryManager, get_memory_manager


class TestVideoParsePipeline:
    """视频解析流水线集成测试"""

    def test_full_parse_pipeline(self, test_config, temp_dir):
        """测试完整视频解析流水线（使用合成的测试视频）"""
        # 创建测试视频
        try:
            import subprocess
            import numpy as np

            test_video = os.path.join(temp_dir, "integration_test.mp4")

            # 使用 ffmpeg 创建简单测试视频（1秒）
            result = subprocess.run([
                "ffmpeg", "-y", "-f", "lavfi",
                "-i", "color=c=black:s=320x240:d=2:r=30",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                "-shortest", "-c:v", "libx264", "-c:a", "aac",
                test_video
            ], capture_output=True, text=True)

            if result.returncode != 0:
                pytest.skip(f"ffmpeg 无法创建测试视频: {result.stderr[:200]}")

            if not os.path.exists(test_video):
                pytest.skip("测试视频未创建成功")

            # 使用 VideoParser 解析
            parser = VideoParser(test_config)
            parser.temp_dir = temp_dir

            progress = []
            parser.set_progress_callback(lambda p, m: progress.append((p, m)))

            video_info, audio_path, slices = parser.parse_video(test_video)

            # 验证结果
            assert isinstance(video_info, dict)
            assert video_info["duration"] > 0
            assert video_info["width"] == 320
            assert video_info["height"] == 240

            # 验证音频提取
            if video_info.get("has_audio"):
                assert os.path.exists(audio_path) if audio_path else True

            # 验证切片
            assert isinstance(slices, list)
            for s in slices:
                assert "path" in s
                assert "start_time" in s
                assert "end_time" in s

            # 验证进度回调
            assert len(progress) > 0

            # 清理
            parser.memory_manager.cleanup_all()

        except (ImportError, FileNotFoundError):
            pytest.skip("ffmpeg 不可用")


class TestASRIntegration:
    """ASR 引擎集成测试"""

    def test_recognizer_init_with_config(self, test_config):
        """测试使用配置文件初始化识别器"""
        from core.asr_engine import CohereXRecognizer

        recognizer = CohereXRecognizer(test_config)
        info = recognizer.get_model_info()

        assert info["loaded"] == False
        assert info["device"] == "cpu"
        assert isinstance(info["gpu_available"], bool)
        assert info["transformers_available"] in (True, False, None)
        # None = lazy check not yet performed (expected in PyInstaller builds)


class TestSubtitlePipeline:
    """字幕处理流水线集成测试"""

    def test_renderer_with_subtitle_model(self, test_config, sample_subtitles):
        """测试字幕渲染器与数据模型协作"""
        renderer = SubtitleRenderer(test_config)
        renderer.set_subtitles(sample_subtitles)

        # 模拟视频播放过程中的字幕查询
        import numpy as np

        # 创建测试帧
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:] = (100, 100, 100)

        # 在字幕时间范围内的渲染
        rendered = renderer.render_frame(frame, 0.5)
        assert rendered is not None
        assert rendered.shape == frame.shape

        # 在字幕时间范围外的渲染
        rendered = renderer.render_frame(frame, 10.0)
        assert rendered is frame  # 应该返回原始帧

    def test_subtitle_style_update_affects_rendering(self, test_config):
        """测试字幕样式更新影响渲染"""
        renderer = SubtitleRenderer(test_config)
        renderer.set_subtitles([
            {"text": "Style test", "start": 0.0, "end": 5.0, "id": 0}
        ])

        # 更新样式
        renderer.update_style(
            font_size=48,
            color="#FF0000",
            background_color="#000000",
            background_alpha=200,
        )

        assert renderer.style.font_size == 48
        assert renderer.style.color == (255, 0, 0)
        assert renderer.style.background_color == (0, 0, 0, 200)

    def test_srt_import_export_roundtrip(self, sample_subtitles, temp_dir):
        """测试 SRT 导入导出往返一致性"""
        srt_path = os.path.join(temp_dir, "test.srt")

        # 导出 SRT
        with open(srt_path, "w", encoding="utf-8") as f:
            for i, sub in enumerate(sample_subtitles, 1):
                f.write(f"{i}\n")
                start = sub["start"]
                end = sub["end"]

                h1, m1 = int(start // 3600), int((start % 3600) // 60)
                s1 = start % 60
                h2, m2 = int(end // 3600), int((end % 3600) // 60)
                s2 = end % 60

                f.write(
                    f"{h1:02d}:{m1:02d}:{s1:06.3f} --> "
                    f"{h2:02d}:{m2:02d}:{s2:06.3f}\n"
                )
                f.write(f"{sub['text']}\n\n")

        # 解析 SRT
        from ui.main_window import MainWindow
        parsed = MainWindow._parse_srt(srt_path)

        assert len(parsed) == len(sample_subtitles)
        for original, parsed_item in zip(sample_subtitles, parsed):
            assert parsed_item["text"] == original["text"]
            assert abs(parsed_item["start"] - original["start"]) < 0.01
            assert abs(parsed_item["end"] - original["end"]) < 0.01


class TestThreadCoordination:
    """多线程协作集成测试"""

    def test_worker_pool_with_task_queue(self):
        """测试线程池与任务队列协作"""
        task_queue = TaskQueue(max_size=20)
        pool = WorkerPool(max_workers=4)

        results = []
        lock = threading.Lock()

        def process_task(task_data):
            time.sleep(0.05)
            with lock:
                results.append(task_data)
            return task_data * 2

        # 提交多个任务
        futures = []
        for i in range(10):
            future = pool.submit(f"task_{i}", process_task, i)
            futures.append(future)

        # 等待所有完成
        for f in futures:
            result = f.result(timeout=10.0)
            assert result is not None

        assert len(results) == 10
        pool.shutdown()

    def test_thread_manager_concurrent_submit(self):
        """测试并发提交任务"""
        pool = WorkerPool(max_workers=8)
        counter = threading.atomic = [0]  # 使用列表模拟可变计数
        lock = threading.Lock()

        def increment():
            with lock:
                counter[0] += 1
            time.sleep(0.01)
            return counter[0]

        futures = []
        for i in range(50):
            future = pool.submit(f"inc_{i}", increment)
            futures.append(future)

        for f in futures:
            f.result(timeout=30.0)

        assert counter[0] == 50
        pool.shutdown()


class TestMemoryCoordination:
    """内存管理协作集成测试"""

    def test_memory_manager_lifecycle(self, temp_dir):
        """测试内存管理器完整生命周期"""
        mm = get_memory_manager(max_memory_mb=4096)

        # 注册临时文件
        test_files = []
        for i in range(5):
            fpath = os.path.join(temp_dir, f"lifecycle_{i}.tmp")
            with open(fpath, "w") as f:
                f.write("x" * 1000)
            test_files.append(fpath)
            mm.register_temp_file(fpath)

        # 添加缓存
        for i in range(10):
            mm.cache_put(f"lifecycle_key_{i}", f"value_{i}")

        # 验证文件存在
        for f in test_files:
            assert os.path.exists(f)

        # 验证缓存存在
        assert mm.cache_get("lifecycle_key_0") == "value_0"

        # 执行清理
        mm.cleanup_all()

        # 验证文件被删除
        for f in test_files:
            assert not os.path.exists(f)

        # 验证缓存被清除
        assert mm.cache_get("lifecycle_key_0") is None


class TestConfigIntegration:
    """配置管理集成测试"""

    def test_load_default_config(self):
        """测试加载默认配置"""
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "config", "settings.json"
        )

        if not os.path.exists(config_path):
            pytest.skip("配置文件不存在")

        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        # 验证关键配置项
        assert "model" in config
        assert "video" in config
        assert "audio" in config
        assert "subtitle" in config
        assert "export" in config
        assert "performance" in config
        assert "paths" in config

        # 验证模型配置
        model = config["model"]
        assert "device" in model
        assert "language" in model
        assert "vad_method" in model

    def test_config_roundtrip(self, test_config, temp_dir):
        """测试配置读写往返"""
        config_path = os.path.join(temp_dir, "test_config.json")

        # 写入
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(test_config, f, indent=4, ensure_ascii=False)

        # 读取
        with open(config_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)

        assert loaded == test_config
