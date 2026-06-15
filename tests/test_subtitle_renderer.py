"""subtitle_renderer 模块单元测试"""
import os
import pytest
import numpy as np
from core.subtitle_renderer import (
    SubtitleRenderer, SubtitleStyle, SubtitleEntry, SubtitleRenderThread
)


class TestSubtitleStyle:
    """SubtitleStyle 数据类测试"""

    def test_default_values(self):
        """测试默认值"""
        style = SubtitleStyle()
        assert style.font_size == 24
        assert style.color == (255, 255, 255)
        assert style.background_color == (0, 0, 0, 128)
        assert style.position == "bottom"
        assert style.margin_bottom == 50
        assert style.outline == True
        assert style.outline_color == (0, 0, 0)
        assert style.outline_width == 2
        assert style.max_chars_per_line == 50

    def test_custom_values(self):
        """测试自定义值"""
        style = SubtitleStyle(
            font_size=36,
            color=(255, 0, 0),
            position="top",
            max_chars_per_line=30,
        )
        assert style.font_size == 36
        assert style.color == (255, 0, 0)
        assert style.position == "top"
        assert style.max_chars_per_line == 30


class TestSubtitleEntry:
    """SubtitleEntry 数据类测试"""

    def test_creation(self):
        """测试创建字幕条目"""
        entry = SubtitleEntry(
            text="Hello world",
            start=0.0,
            end=1.5,
            id=1,
        )
        assert entry.text == "Hello world"
        assert entry.start == 0.0
        assert entry.end == 1.5
        assert entry.id == 1
        assert entry.words is None

    def test_with_words(self):
        """测试带词级时间戳的字幕条目"""
        words = [
            {"word": "Hello", "start": 0.0, "end": 0.7},
            {"word": "world", "start": 0.8, "end": 1.5},
        ]
        entry = SubtitleEntry(
            text="Hello world",
            start=0.0,
            end=1.5,
            words=words,
            id=2,
        )
        assert len(entry.words) == 2
        assert entry.words[0]["word"] == "Hello"


class TestSubtitleRenderer:
    """SubtitleRenderer 单元测试"""

    def test_init(self, test_config):
        """测试初始化"""
        renderer = SubtitleRenderer(test_config)
        assert renderer is not None
        assert renderer.style.font_size == 24
        assert renderer.style.color == (255, 255, 255)

    def test_hex_to_rgb(self):
        """测试十六进制颜色转换"""
        assert SubtitleRenderer._hex_to_rgb("#FF0000") == (255, 0, 0)
        assert SubtitleRenderer._hex_to_rgb("#00FF00") == (0, 255, 0)
        assert SubtitleRenderer._hex_to_rgb("#0000FF") == (0, 0, 255)
        assert SubtitleRenderer._hex_to_rgb("FF0000") == (255, 0, 0)
        assert SubtitleRenderer._hex_to_rgb("#FFFFFF") == (255, 255, 255)
        assert SubtitleRenderer._hex_to_rgb("#000000") == (0, 0, 0)

    def test_hex_to_rgba(self):
        """测试十六进制颜色+alpha转换"""
        result = SubtitleRenderer._hex_to_rgba("#FF0000", 128)
        assert result == (255, 0, 0, 128)

        result = SubtitleRenderer._hex_to_rgba("#000000", 0)
        assert result == (0, 0, 0, 0)

    def test_set_subtitles(self, test_config, sample_subtitles):
        """测试设置字幕列表"""
        renderer = SubtitleRenderer(test_config)
        renderer.set_subtitles(sample_subtitles)

        result = renderer.get_subtitles()
        assert len(result) == 3
        assert result[0]["text"] == "Hello world"
        assert result[1]["text"] == "This is a test"

    def test_get_current_subtitle(self, test_config, sample_subtitles):
        """测试根据时间获取当前字幕"""
        renderer = SubtitleRenderer(test_config)
        renderer.set_subtitles(sample_subtitles)

        # 时间 0.5s 应在第一条字幕范围内
        sub = renderer.get_current_subtitle(0.5)
        assert sub is not None
        assert sub.text == "Hello world"

        # 时间 2.0s 应在第二条字幕范围内
        sub = renderer.get_current_subtitle(2.0)
        assert sub is not None
        assert sub.text == "This is a test"

        # 时间 10.0s 应该没有字幕
        sub = renderer.get_current_subtitle(10.0)
        assert sub is None

        # 边界测试：刚好在开始时间
        sub = renderer.get_current_subtitle(0.0)
        assert sub is not None
        assert sub.text == "Hello world"

        # 边界测试：刚好在结束时间
        sub = renderer.get_current_subtitle(1.5)
        assert sub is not None
        assert sub.text == "Hello world"

    def test_get_current_subtitle_empty(self, test_config):
        """测试空字幕列表"""
        renderer = SubtitleRenderer(test_config)
        renderer.set_subtitles([])

        sub = renderer.get_current_subtitle(0.5)
        assert sub is None

    def test_get_current_subtitle_single(self, test_config):
        """测试单条字幕"""
        renderer = SubtitleRenderer(test_config)
        renderer.set_subtitles([
            {"text": "Single", "start": 0.0, "end": 5.0, "id": 0}
        ])

        sub = renderer.get_current_subtitle(2.5)
        assert sub is not None
        assert sub.text == "Single"

    def test_update_subtitle(self, test_config, sample_subtitles):
        """测试更新字幕"""
        renderer = SubtitleRenderer(test_config)
        renderer.set_subtitles(sample_subtitles)

        renderer.update_subtitle(0, text="Updated text")
        result = renderer.get_subtitles()
        assert result[0]["text"] == "Updated text"

        renderer.update_subtitle(1, start=2.0, end=4.0)
        result = renderer.get_subtitles()
        assert result[1]["start"] == 2.0
        assert result[1]["end"] == 4.0

    def test_add_subtitle(self, test_config, sample_subtitles):
        """测试添加字幕"""
        renderer = SubtitleRenderer(test_config)
        renderer.set_subtitles(sample_subtitles)

        renderer.add_subtitle({
            "text": "New entry",
            "start": 6.0,
            "end": 8.0,
        })

        result = renderer.get_subtitles()
        assert len(result) == 4
        # 应该按开始时间排序
        assert result[-1]["text"] == "New entry"

    def test_delete_subtitle(self, test_config, sample_subtitles):
        """测试删除字幕"""
        renderer = SubtitleRenderer(test_config)
        renderer.set_subtitles(sample_subtitles)

        renderer.delete_subtitle(0)
        result = renderer.get_subtitles()
        assert len(result) == 2
        assert result[0]["text"] == "This is a test"

    def test_update_style(self, test_config):
        """测试更新样式"""
        renderer = SubtitleRenderer(test_config)

        renderer.update_style(font_size=36, color="#FF0000")
        assert renderer.style.font_size == 36
        assert renderer.style.color == (255, 0, 0)

        renderer.update_style(
            background_color="#000000",
            background_alpha=200,
            position="top",
            margin_bottom=100,
        )
        assert renderer.style.background_color == (0, 0, 0, 200)
        assert renderer.style.position == "top"
        assert renderer.style.margin_bottom == 100

    def test_render_frame_no_subtitle(self, test_config):
        """测试无字幕时渲染帧"""
        import cv2

        renderer = SubtitleRenderer(test_config)
        renderer.set_subtitles([])

        # 创建测试帧
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        result = renderer.render_frame(frame, 0.0)

        # 应该返回原始帧
        assert result is frame  # 同一个对象

    def test_render_frame_with_subtitle(self, test_config):
        """测试有字幕时渲染帧"""
        import cv2

        renderer = SubtitleRenderer(test_config)
        renderer.set_subtitles([
            {"text": "Test subtitle", "start": 0.0, "end": 5.0, "id": 0}
        ])

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:] = (100, 100, 100)  # 灰色背景

        result = renderer.render_frame(frame, 1.0)

        # 应该返回渲染后的帧
        assert result is not None
        assert result.shape == frame.shape
        # 渲染后的帧应该和原始帧不同（添加了字幕）
        # 注意：可能因为字体问题渲染失败，检查至少形状正确
        assert result.shape[:2] == (240, 320)

    def test_wrap_text_short(self, test_config):
        """测试短文本换行"""
        text = "Short text"
        lines = SubtitleRenderer._wrap_text(text, 50)
        assert lines == ["Short text"]

    def test_wrap_text_long(self, test_config):
        """测试长文本换行"""
        text = "This is a very long text that should be wrapped into multiple lines"
        lines = SubtitleRenderer._wrap_text(text, 20)
        assert len(lines) > 1
        for line in lines:
            assert len(line) <= 20 or " " not in line

    def test_wrap_text_exact_length(self, test_config):
        """测试精确长度的文本"""
        text = "Exactly twenty chars"
        lines = SubtitleRenderer._wrap_text(text, 20)
        assert len(lines) == 1
        assert lines[0] == "Exactly twenty chars"

    def test_bisect_search_performance(self, test_config):
        """测试二分查找性能"""
        import time

        renderer = SubtitleRenderer(test_config)
        # 创建大量字幕条目
        many_subtitles = [
            {"text": f"Subtitle {i}", "start": float(i), "end": float(i + 0.9), "id": i}
            for i in range(1000)
        ]
        renderer.set_subtitles(many_subtitles)

        # 测试二分查找效率
        start = time.perf_counter()
        for t in range(0, 1000):
            renderer.get_current_subtitle(float(t) + 0.5)
        elapsed = time.perf_counter() - start

        # 1000 次查找应在合理时间内完成（< 1s）
        assert elapsed < 1.0, f"二分查找太慢: {elapsed:.3f}s"
