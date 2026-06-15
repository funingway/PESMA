"""subtitle_table 模块单元测试"""
import os
import sys
import pytest

# Qt 测试需要 QApplication
try:
    from PyQt5.QtWidgets import QApplication
    _qapp = QApplication.instance()
    if _qapp is None:
        _qapp = QApplication(sys.argv)
except ImportError:
    pytest.skip("PyQt5 不可用", allow_module_level=True)

from ui.subtitle_table import SubtitleTableModel, SubtitleTableView
from PyQt5.QtCore import Qt, QModelIndex


class TestSubtitleTableModel:
    """SubtitleTableModel 单元测试"""

    def test_init(self):
        """测试初始化"""
        model = SubtitleTableModel()
        assert model is not None
        assert model.rowCount() == 0
        assert model.columnCount() == 5
        assert model.HEADERS == ["序号", "开始时间", "结束时间", "持续时长", "文本"]

    def test_set_subtitles(self, sample_subtitles):
        """测试设置字幕数据"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)

        assert model.rowCount() == 3
        assert model.columnCount() == 5

    def test_data_display_role(self, sample_subtitles):
        """测试 DisplayRole 数据"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)

        # 获取第一行的文本
        index = model.index(0, model.COL_TEXT)
        text = model.data(index, Qt.DisplayRole)
        assert text == "Hello world"

        # 获取序号
        index = model.index(0, model.COL_INDEX)
        num = model.data(index, Qt.DisplayRole)
        assert num == "1"

        # 获取开始时间
        index = model.index(0, model.COL_START)
        start = model.data(index, Qt.DisplayRole)
        assert "00:00:00" in start

    def test_data_invalid_index(self):
        """测试无效索引"""
        model = SubtitleTableModel()
        invalid = QModelIndex()
        result = model.data(invalid, Qt.DisplayRole)
        # QVariant 可能是 None 或空 QVariant（取决于 PyQt5 版本）
        assert result is None or not result.isValid()

    def test_get_subtitle(self, sample_subtitles):
        """测试获取指定行字幕"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)

        sub = model.get_subtitle(0)
        assert sub is not None
        assert sub["text"] == "Hello world"

        sub = model.get_subtitle(999)
        assert sub is None

        sub = model.get_subtitle(-1)
        assert sub is None

    def test_get_all_subtitles(self, sample_subtitles):
        """测试获取所有字幕"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)

        all_subs = model.get_all_subtitles()
        assert len(all_subs) == 3
        # 应该返回副本而不是原列表
        all_subs.pop()
        assert model.rowCount() == 3

    def test_update_subtitle(self, sample_subtitles):
        """测试更新字幕"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)

        model.update_subtitle(0, text="Updated")
        sub = model.get_subtitle(0)
        assert sub["text"] == "Updated"

        model.update_subtitle(1, start=10.0, end=15.0)
        sub = model.get_subtitle(1)
        assert sub["start"] == 10.0
        assert sub["end"] == 15.0

    def test_add_subtitle(self, sample_subtitles):
        """测试添加字幕"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)

        model.add_subtitle({
            "text": "New subtitle",
            "start": 10.0,
            "end": 12.0,
        })

        assert model.rowCount() == 4
        sub = model.get_subtitle(3)
        assert sub["text"] == "New subtitle"

    def test_delete_subtitle(self, sample_subtitles):
        """测试删除字幕"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)

        model.delete_subtitle(0)
        assert model.rowCount() == 2
        assert model.get_subtitle(0)["text"] == "This is a test"

    def test_delete_subtitle_invalid(self, sample_subtitles):
        """测试删除无效索引"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)

        # 不应该抛出异常
        model.delete_subtitle(999)
        model.delete_subtitle(-1)
        assert model.rowCount() == 3

    def test_set_active_row(self, sample_subtitles):
        """测试设置活动行"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)

        model.set_active_row(0)
        # 验证活动行数据有背景色
        index = model.index(0, model.COL_TEXT)
        bg = model.data(index, Qt.BackgroundRole)
        assert bg is not None

        # 字体应该加粗
        font = model.data(index, Qt.FontRole)
        assert font is not None
        assert font.bold() == True

        model.set_active_row(-1)
        # 清除活动行后背景和字体应恢复
        index = model.index(0, model.COL_TEXT)
        bg = model.data(index, Qt.BackgroundRole)
        # 偶数行有交替颜色
        font = model.data(index, Qt.FontRole)
        # QVariant 或 QFont — 检查不是粗体
        if font is not None:
            try:
                assert not font.bold()
            except AttributeError:
                # QVariant without bold method — acceptable
                pass

    def test_clear(self, sample_subtitles):
        """测试清除所有字幕"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)
        model.clear()
        assert model.rowCount() == 0

    def test_set_data(self, sample_subtitles):
        """测试编辑数据"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)

        # 编辑文本列
        index = model.index(0, model.COL_TEXT)
        result = model.setData(index, "Edited text", Qt.EditRole)
        assert result == True
        assert model.get_subtitle(0)["text"] == "Edited text"

        # 编辑开始时间
        index = model.index(1, model.COL_START)
        result = model.setData(index, "00:00:05.000", Qt.EditRole)
        assert result == True
        assert model.get_subtitle(1)["start"] == pytest.approx(5.0)

    def test_flags(self, sample_subtitles):
        """测试项目标志"""
        model = SubtitleTableModel()
        model.set_subtitles(sample_subtitles)

        # 序号列不可编辑
        index = model.index(0, model.COL_INDEX)
        flags = model.flags(index)
        assert not (flags & Qt.ItemIsEditable)

        # 文本列可编辑
        index = model.index(0, model.COL_TEXT)
        flags = model.flags(index)
        assert flags & Qt.ItemIsEditable

        # 时间列可编辑
        index = model.index(0, model.COL_START)
        flags = model.flags(index)
        assert flags & Qt.ItemIsEditable

    def test_header_data(self):
        """测试表头数据"""
        model = SubtitleTableModel()

        for i, header in enumerate(model.HEADERS):
            h = model.headerData(i, Qt.Horizontal, Qt.DisplayRole)
            assert h == header

    def test_format_time(self):
        """测试时间格式化"""
        assert "00:00:00.000" in SubtitleTableModel._format_time(0)
        assert "00:00:01.000" in SubtitleTableModel._format_time(1.0)
        assert "00:01:00" in SubtitleTableModel._format_time(60.0)
        assert "01:00:00" in SubtitleTableModel._format_time(3600.0)

    def test_parse_time(self):
        """测试时间解析"""
        assert SubtitleTableModel._parse_time("1.5") == 1.5
        assert SubtitleTableModel._parse_time("00:01:30") == 90.0
        assert SubtitleTableModel._parse_time("01:00:00") == 3600.0
        assert SubtitleTableModel._parse_time("invalid") == 0.0
        assert SubtitleTableModel._parse_time("") == 0.0

    def test_changed_signal(self, sample_subtitles):
        """测试 data_changed_signal"""
        model = SubtitleTableModel()
        signals_received = []
        model.data_changed_signal.connect(lambda: signals_received.append(True))

        model.set_subtitles(sample_subtitles)
        assert len(signals_received) >= 1

        model.update_subtitle(0, text="Changed")
        assert len(signals_received) >= 2


class TestSubtitleTableView:
    """SubtitleTableView 单元测试"""

    def test_init(self):
        """测试初始化"""
        view = SubtitleTableView()
        assert view is not None

        model = SubtitleTableModel()
        view.set_model(model)
        assert view.model() is model
