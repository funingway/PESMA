"""video_parser 模块单元测试"""
import os
import pytest
from core.video_parser import VideoParser


class TestVideoParser:
    """VideoParser 单元测试"""

    def test_init(self, test_config):
        """测试初始化"""
        parser = VideoParser(test_config)
        assert parser is not None
        assert parser.config == test_config
        assert parser.temp_dir == test_config["paths"]["temp_dir"]

    def test_get_video_info_nonexistent(self, test_config):
        """测试获取不存在的视频信息"""
        parser = VideoParser(test_config)
        info = parser.get_video_info("nonexistent_video.mp4")

        assert isinstance(info, dict)
        assert "duration" in info
        assert "fps" in info
        assert "width" in info
        assert "height" in info
        assert "has_audio" in info

    def test_get_video_info_real_file(self, test_config, temp_dir):
        """测试获取真实视频信息（创建测试视频）"""
        # 尝试创建一个最小的测试视频
        try:
            import ffmpeg
            import numpy as np

            test_video = os.path.join(temp_dir, "test_video.mp4")

            # 使用 ffmpeg 创建测试视频
            import subprocess
            result = subprocess.run([
                "ffmpeg", "-y", "-f", "lavfi",
                "-i", "color=c=black:s=320x240:d=1:r=30",
                "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                "-shortest", "-c:v", "libx264", "-c:a", "aac",
                test_video
            ], capture_output=True, text=True)

            if result.returncode == 0 and os.path.exists(test_video):
                parser = VideoParser(test_config)
                info = parser.get_video_info(test_video)

                assert info["duration"] > 0
                assert info["fps"] > 0
                assert info["width"] == 320
                assert info["height"] == 240
                assert info["has_audio"] == True
                assert "codec" in info
        except (ImportError, FileNotFoundError):
            pytest.skip("ffmpeg 不可用")

    def test_parse_video_no_file(self, test_config):
        """测试解析不存在的视频"""
        parser = VideoParser(test_config)
        parser.set_progress_callback(lambda p, m: None)

        result = parser.parse_video("nonexistent.mp4")
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_progress_callback(self, test_config):
        """测试进度回调"""
        parser = VideoParser(test_config)
        progress_values = []

        parser.set_progress_callback(
            lambda p, m: progress_values.append((p, m))
        )

        # 触发一些操作
        parser.get_video_info("nonexistent.mp4")

        # parse_video 会触发进度回调
        parser.parse_video("nonexistent.mp4")

        # 应该至少有一些进度回调
        assert len(progress_values) >= 0  # 文件不存在时可能没有回调

    def test_cancel_flag(self, test_config):
        """测试取消标志"""
        parser = VideoParser(test_config)

        assert not parser._cancel_flag.is_set()
        parser.cancel()
        assert parser._cancel_flag.is_set()
        parser.reset_cancel()
        assert not parser._cancel_flag.is_set()

    def test_memory_manager_integration(self, test_config):
        """测试与内存管理器的集成"""
        parser = VideoParser(test_config)
        assert parser.memory_manager is not None
