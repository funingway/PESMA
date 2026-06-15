"""字幕表格控件 - QTableView + 自定义 Model"""
import logging
from typing import List, Dict, Optional

from PyQt5.QtCore import (Qt, QAbstractTableModel, QModelIndex,
                          pyqtSignal, QVariant)
from PyQt5.QtWidgets import (QTableView, QHeaderView, QAbstractItemView,
                             QMenu, QAction, QMessageBox, QInputDialog)
from PyQt5.QtGui import QColor, QBrush, QFont

logger = logging.getLogger("IASRSystem")


class SubtitleTableModel(QAbstractTableModel):
    """字幕数据模型"""

    HEADERS = ["序号", "开始时间", "结束时间", "持续时长", "文本"]
    COL_INDEX = 0
    COL_START = 1
    COL_END = 2
    COL_DURATION = 3
    COL_TEXT = 4

    data_changed_signal = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._subtitles: List[Dict] = []
        self._active_row: int = -1

    def set_subtitles(self, subtitles: List[Dict]):
        self.beginResetModel()
        self._subtitles = list(subtitles)
        self._active_row = -1
        self.endResetModel()
        self.data_changed_signal.emit()

    def get_subtitle(self, row: int) -> Optional[Dict]:
        if 0 <= row < len(self._subtitles):
            return self._subtitles[row]
        return None

    def get_all_subtitles(self) -> List[Dict]:
        return list(self._subtitles)

    def update_subtitle(self, row: int, **kwargs):
        if 0 <= row < len(self._subtitles):
            self._subtitles[row].update(kwargs)
            self.dataChanged.emit(
                self.index(row, 0), self.index(row, self.COL_TEXT))
            self.data_changed_signal.emit()

    def add_subtitle(self, entry: Dict):
        row = len(self._subtitles)
        self.beginInsertRows(QModelIndex(), row, row)
        self._subtitles.append(entry)
        self.endInsertRows()
        self.data_changed_signal.emit()

    def delete_subtitle(self, row: int):
        if 0 <= row < len(self._subtitles):
            self.beginRemoveRows(QModelIndex(), row, row)
            del self._subtitles[row]
            self.endRemoveRows()
            self.data_changed_signal.emit()

    def set_active_row(self, row: int):
        old_row = self._active_row
        self._active_row = row
        if old_row >= 0:
            self.dataChanged.emit(
                self.index(old_row, 0), self.index(old_row, self.COL_TEXT))
        if row >= 0:
            self.dataChanged.emit(
                self.index(row, 0), self.index(row, self.COL_TEXT))

    def clear(self):
        self.beginResetModel()
        self._subtitles.clear()
        self._active_row = -1
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return len(self._subtitles)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(self.HEADERS)

    def data(self, index: QModelIndex, role=Qt.DisplayRole):
        if not index.isValid():
            return QVariant()
        row, col = index.row(), index.column()
        if row < 0 or row >= len(self._subtitles):
            return QVariant()
        sub = self._subtitles[row]

        if role == Qt.DisplayRole:
            if col == self.COL_INDEX:
                return str(row + 1)
            elif col == self.COL_START:
                return self._format_time(sub.get("start", 0))
            elif col == self.COL_END:
                return self._format_time(sub.get("end", 0))
            elif col == self.COL_DURATION:
                return self._format_time(sub.get("end", 0) - sub.get("start", 0))
            elif col == self.COL_TEXT:
                return sub.get("text", "")
        elif role == Qt.TextAlignmentRole:
            if col in (self.COL_INDEX, self.COL_START, self.COL_END, self.COL_DURATION):
                return Qt.AlignCenter
            return Qt.AlignLeft | Qt.AlignVCenter
        elif role == Qt.BackgroundRole:
            if row == self._active_row:
                return QBrush(QColor(100, 150, 255, 80))
            elif row % 2 == 0:
                return QBrush(QColor(245, 245, 245))
        elif role == Qt.FontRole:
            if row == self._active_row:
                font = QFont()
                font.setBold(True)
                return font
        return QVariant()

    def flags(self, index: QModelIndex) -> Qt.ItemFlags:
        return super().flags(index)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return self.HEADERS[section]
        return QVariant()

    @staticmethod
    def _format_time(seconds: float) -> str:
        h, m = int(seconds // 3600), int((seconds % 3600) // 60)
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}"

    @staticmethod
    def _parse_time(time_str: str) -> float:
        try:
            t = str(time_str).strip()
            if ':' in t:
                p = t.split(':')
                if len(p) == 3:
                    return float(p[0]) * 3600 + float(p[1]) * 60 + float(p[2])
                elif len(p) == 2:
                    return float(p[0]) * 60 + float(p[1])
            return float(t)
        except (ValueError, TypeError):
            return 0.0


class SubtitleTableView(QTableView):
    """字幕表格视图 — 双击编辑，右击菜单"""

    subtitle_selected = pyqtSignal(int, float)
    subtitle_edited = pyqtSignal()
    add_requested = pyqtSignal()
    delete_requested = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self):
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setAlternatingRowColors(False)
        self.setShowGrid(True)
        self.setSortingEnabled(False)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)

        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(True)
        header.setDefaultSectionSize(80)
        self.verticalHeader().setVisible(False)

        self.setColumnWidth(SubtitleTableModel.COL_INDEX, 50)
        self.setColumnWidth(SubtitleTableModel.COL_START, 110)
        self.setColumnWidth(SubtitleTableModel.COL_END, 110)
        self.setColumnWidth(SubtitleTableModel.COL_DURATION, 100)

        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        self.doubleClicked.connect(self._on_double_clicked)

    def set_model(self, model: SubtitleTableModel):
        self.setModel(model)
        model.data_changed_signal.connect(self.subtitle_edited.emit)

    def _on_double_clicked(self, index: QModelIndex):
        """双击：时间列弹编辑框，文本列弹编辑框，序号列跳转"""
        model = self.model()
        if not isinstance(model, SubtitleTableModel):
            return
        col = index.column()
        sub = model.get_subtitle(index.row())
        if sub is None:
            return

        if col == SubtitleTableModel.COL_TEXT:
            self._edit_text_dialog(index.row(), sub)
        elif col in (SubtitleTableModel.COL_START, SubtitleTableModel.COL_END):
            self._edit_time_dialog(index.row(), col, sub)
        else:
            # 序号或时长列 → 跳转到对应时间
            self.subtitle_selected.emit(index.row(), sub.get("start", 0))

    def _edit_time_dialog(self, row: int, col: int, sub: Dict):
        """弹出时间编辑对话框"""
        key = "start" if col == SubtitleTableModel.COL_START else "end"
        label = "开始时间" if key == "start" else "结束时间"
        current = sub.get(key, 0.0)
        current_str = SubtitleTableModel._format_time(current)

        text, ok = QInputDialog.getText(
            self, f"编辑{label}",
            f"请输入{label} (HH:MM:SS.ms 或秒数):",
            text=current_str,
        )
        if ok and text.strip():
            try:
                new_val = SubtitleTableModel._parse_time(text.strip())
                model = self.model()
                if isinstance(model, SubtitleTableModel):
                    model.update_subtitle(row, **{key: new_val})
            except ValueError:
                QMessageBox.warning(self, "格式错误", f"无法解析: {text}")

    def _edit_text_dialog(self, row: int, sub: Dict):
        """弹出文本编辑对话框"""
        current = sub.get("text", "")
        text, ok = QInputDialog.getMultiLineText(
            self, "编辑字幕文本", "字幕文本:", current
        )
        if ok and text.strip() and text.strip() != current.strip():
            model = self.model()
            if isinstance(model, SubtitleTableModel):
                model.update_subtitle(row, text=text.strip())

    def _show_context_menu(self, pos):
        menu = QMenu(self)
        add_action = QAction("添加字幕", self)
        add_action.triggered.connect(lambda: self.add_requested.emit())
        menu.addAction(add_action)
        delete_action = QAction("删除字幕", self)
        current_row = self.currentIndex().row()
        if current_row >= 0:
            delete_action.triggered.connect(
                lambda: self.delete_requested.emit(current_row))
        else:
            delete_action.setEnabled(False)
        menu.addAction(delete_action)
        menu.addSeparator()
        clear_action = QAction("清除所有字幕", self)
        clear_action.triggered.connect(self._clear_all)
        menu.addAction(clear_action)
        menu.exec_(self.viewport().mapToGlobal(pos))

    def _clear_all(self):
        reply = QMessageBox.question(
            self, "确认", "确定要清除所有字幕吗？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            model = self.model()
            if isinstance(model, SubtitleTableModel):
                model.clear()
                self.subtitle_edited.emit()
