"""主窗口 - PyQt5 主界面"""
import os
import json
import logging
from typing import Dict, List, Optional

from PyQt5.QtCore import (Qt, QThread, pyqtSignal, QTimer, QSize,
                          QSettings, QPoint)
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QSplitter, QMenuBar,
                             QAction, QFileDialog, QMessageBox,
                             QStatusBar, QLabel, QProgressBar,
                             QToolBar, QDockWidget, QPushButton,
                             QComboBox, QCheckBox, QSpinBox,
                             QGroupBox, QGridLayout, QSlider,
                             QColorDialog, QFontDialog, QInputDialog,
                             QTabWidget, QTextEdit, QFontComboBox)
from PyQt5.QtGui import (QIcon, QFont, QColor, QPalette, QKeySequence)

from ui.video_widget import VideoWidget
from ui.subtitle_table import SubtitleTableModel, SubtitleTableView
from core.video_parser import VideoParser, VideoParseThread
from core.asr_engine import CohereXRecognizer
from core.subtitle_renderer import SubtitleRenderer, SubtitleStyle
from core.thread_manager import WorkerPool
from utils.memory_manager import get_memory_manager
from utils.logger import get_logger

logger = get_logger("IASRSystem")


class MainWindow(QMainWindow):
    """IASR 主窗口"""

    # 信号
    status_message = pyqtSignal(str, int)  # message, timeout_ms

    def __init__(self):
        super().__init__()

        # 加载配置
        self.config = self._load_config()

        # 初始化日志
        self.logger = logger

        # 初始化各模块
        self.video_parser = VideoParser(self.config)
        self.asr_recognizer = CohereXRecognizer(self.config)
        self.subtitle_renderer = SubtitleRenderer(self.config)
        self.memory_manager = get_memory_manager(
            self.config.get("performance", {}).get("max_memory_mb", 4096)
        )

        # 线程池
        asr_threads = self.config.get("performance", {}).get("asr_thread_count", 2)
        self.worker_pool = WorkerPool(max_workers=asr_threads)

        # 状态变量
        self.current_video_path: str = ""
        self.current_audio_path: str = ""
        self.video_slices: List[Dict] = []
        self.subtitle_list: List[Dict] = []
        self.is_processing: bool = False

        # 字幕表格模型
        self.subtitle_model = SubtitleTableModel()

        # 初始化 UI
        self._setup_ui()
        self._setup_menu()
        self._setup_toolbar()
        self._setup_statusbar()
        self._connect_signals()

        # 设置进度回调
        self.video_parser.set_progress_callback(self._on_progress)

        # 初始化样式
        self._apply_style()

        logger.info("主窗口初始化完成")

    def _load_config(self) -> dict:
        """加载配置文件"""
        import sys
        if getattr(sys, 'frozen', False):
            # PyInstaller 打包环境
            base_path = getattr(sys, '_MEIPASS',
                                os.path.dirname(sys.executable))
        else:
            base_path = os.path.dirname(os.path.dirname(__file__))

        config_path = os.path.join(base_path, "config", "settings.json")
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"加载配置失败: {e}，使用默认配置")
            return {}

    def _save_config(self):
        """保存配置文件"""
        import sys
        if getattr(sys, 'frozen', False):
            base_path = os.path.dirname(sys.executable)
        else:
            base_path = os.path.dirname(os.path.dirname(__file__))

        config_dir = os.path.join(base_path, "config")
        os.makedirs(config_dir, exist_ok=True)
        config_path = os.path.join(config_dir, "settings.json")
        try:
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=4, ensure_ascii=False)
        except Exception as e:
            logger.error(f"保存配置失败: {e}")

    def _setup_ui(self):
        """设置主界面"""
        self.setWindowTitle("视频智能添加字幕软件 - IASR System")
        self.setMinimumSize(1200, 700)
        self.resize(1400, 800)

        # 中央控件
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        # 分割器
        splitter = QSplitter(Qt.Horizontal)

        # 左侧：视频播放器
        self.video_widget = VideoWidget()
        self.video_widget.set_subtitle_renderer(self.subtitle_renderer)
        splitter.addWidget(self.video_widget)

        # 右侧：字幕编辑面板
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 4, 4, 4)
        right_layout.setSpacing(6)

        # 字幕表格标签
        subtitle_label = QLabel("字幕列表")
        subtitle_label.setStyleSheet(
            "font-size: 14px; font-weight: bold; color: #333; padding: 4px;"
        )
        right_layout.addWidget(subtitle_label)

        # 字幕表格
        self.subtitle_table = SubtitleTableView()
        self.subtitle_table.set_model(self.subtitle_model)
        right_layout.addWidget(self.subtitle_table, 1)

        # 编辑按钮（两行）
        btn_row1 = QHBoxLayout()
        self.add_btn = QPushButton("＋ 添加")
        self.add_btn.clicked.connect(self._add_subtitle)
        self.del_btn = QPushButton("✕ 删除")
        self.del_btn.clicked.connect(self._delete_subtitle)
        self.insert_btn = QPushButton("↩ 插入到当前后")
        self.insert_btn.setToolTip("在当前字幕之后插入新字幕，并按字数比例分割时间")
        self.insert_btn.clicked.connect(self._insert_after_current)
        btn_row1.addWidget(self.add_btn)
        btn_row1.addWidget(self.del_btn)
        btn_row1.addWidget(self.insert_btn)
        btn_row1.addStretch()
        right_layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        self.up_btn = QPushButton("↑ 上移")
        self.up_btn.clicked.connect(self._move_subtitle_up)
        self.down_btn = QPushButton("↓ 下移")
        self.down_btn.clicked.connect(self._move_subtitle_down)
        self.edit_btn = QPushButton("✎ 编辑文本")
        self.edit_btn.clicked.connect(self._edit_subtitle_text)
        btn_row2.addWidget(self.up_btn)
        btn_row2.addWidget(self.down_btn)
        btn_row2.addWidget(self.edit_btn)
        btn_row2.addStretch()
        right_layout.addLayout(btn_row2)

        splitter.addWidget(right_panel)
        splitter.setSizes([900, 500])

        main_layout.addWidget(splitter)

    def _setup_menu(self):
        """设置菜单栏"""
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件(&F)")

        open_action = QAction("打开视频(&O)...", self)
        open_action.setShortcut(QKeySequence("Ctrl+O"))
        open_action.triggered.connect(self._open_video)
        file_menu.addAction(open_action)

        file_menu.addSeparator()

        export_action = QAction("导出字幕视频(&E)...", self)
        export_action.setShortcut(QKeySequence("Ctrl+E"))
        export_action.triggered.connect(self._export_video)
        file_menu.addAction(export_action)

        export_srt_action = QAction("导出 SRT 字幕(&S)...", self)
        export_srt_action.triggered.connect(self._export_srt)
        file_menu.addAction(export_srt_action)

        import_srt_action = QAction("导入 SRT 字幕(&I)...", self)
        import_srt_action.triggered.connect(self._import_srt)
        file_menu.addAction(import_srt_action)

        file_menu.addSeparator()

        exit_action = QAction("退出(&X)", self)
        exit_action.setShortcut(QKeySequence("Alt+F4"))
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 编辑菜单
        edit_menu = menubar.addMenu("编辑(&E)")

        undo_action = QAction("撤销(&U)", self)
        undo_action.setShortcut(QKeySequence.Undo)
        edit_menu.addAction(undo_action)

        # 视图菜单
        view_menu = menubar.addMenu("视图(&V)")

        self.subtitle_visible_action = QAction("显示字幕", self)
        self.subtitle_visible_action.setCheckable(True)
        self.subtitle_visible_action.setChecked(True)
        self.subtitle_visible_action.triggered.connect(
            lambda checked: self.video_widget.set_subtitle_visible(checked)
        )
        view_menu.addAction(self.subtitle_visible_action)

        # 工具菜单
        tools_menu = menubar.addMenu("工具(&T)")

        ffsync_action = QAction("FFsubsync 字幕同步(&F)...", self)
        ffsync_action.setToolTip(
            "使用 MFCC 特征 + DTW 动态时间规整对齐字幕与音频"
        )
        ffsync_action.triggered.connect(self._run_ffsubsync)
        tools_menu.addAction(ffsync_action)

        tools_menu.addSeparator()

        # 设置菜单
        settings_menu = menubar.addMenu("设置(&S)")

        style_action = QAction("字幕样式(&T)...", self)
        style_action.triggered.connect(self._open_style_settings)
        settings_menu.addAction(style_action)

        asr_action = QAction("识别设置(&A)...", self)
        asr_action.triggered.connect(self._open_asr_settings)
        settings_menu.addAction(asr_action)

        settings_menu.addSeparator()

        self.gpu_action = QAction("使用 GPU 加速", self)
        self.gpu_action.setCheckable(True)
        self.gpu_action.setChecked(
            self.config.get("model", {}).get("device", "cuda") == "cuda"
        )
        self.gpu_action.triggered.connect(self._toggle_gpu)
        settings_menu.addAction(self.gpu_action)

        # 帮助菜单
        help_menu = menubar.addMenu("帮助(&H)")

        about_action = QAction("关于(&A)...", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _setup_toolbar(self):
        """设置工具栏"""
        toolbar = QToolBar("主工具栏")
        toolbar.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        # 打开视频
        open_btn = QPushButton("📂 打开视频")
        open_btn.clicked.connect(self._open_video)
        toolbar.addWidget(open_btn)

        toolbar.addSeparator()

        # 开始识别
        self.recognize_btn = QPushButton("🎤 开始识别")
        self.recognize_btn.clicked.connect(self._start_recognition)
        self.recognize_btn.setEnabled(False)
        toolbar.addWidget(self.recognize_btn)

        # 停止
        self.stop_btn = QPushButton("⏹ 停止")
        self.stop_btn.clicked.connect(self._stop_processing)
        self.stop_btn.setEnabled(False)
        toolbar.addWidget(self.stop_btn)

        toolbar.addSeparator()

        # 导出
        export_btn = QPushButton("💾 导出视频")
        export_btn.clicked.connect(self._export_video)
        toolbar.addWidget(export_btn)

        toolbar.addSeparator()

        # 字幕样式快速设置
        self.subtitle_switch_btn = QPushButton("👁 字幕开关")
        self.subtitle_switch_btn.setCheckable(True)
        self.subtitle_switch_btn.setChecked(True)
        self.subtitle_switch_btn.clicked.connect(
            lambda checked: self.video_widget.set_subtitle_visible(checked)
        )
        toolbar.addWidget(self.subtitle_switch_btn)

    def _setup_statusbar(self):
        """设置状态栏"""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)

        self.status_label = QLabel("就绪")
        self.statusbar.addWidget(self.status_label, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(200)
        self.progress_bar.setVisible(False)
        self.statusbar.addPermanentWidget(self.progress_bar)

        self.memory_label = QLabel("内存: --")
        self.statusbar.addPermanentWidget(self.memory_label)

        # 定时更新内存显示
        self._memory_timer = QTimer(self)
        self._memory_timer.timeout.connect(self._update_memory_label)
        self._memory_timer.start(5000)

    def _connect_signals(self):
        """连接信号与槽"""
        # 视频播放器信号
        self.video_widget.position_changed.connect(
            self._on_video_position_changed
        )
        self.video_widget.subtitle_time_changed.connect(
            self._on_subtitle_time_changed
        )

        # 字幕表格信号
        self.subtitle_table.subtitle_selected.connect(
            self._on_subtitle_selected
        )
        self.subtitle_table.subtitle_edited.connect(
            self._on_subtitle_edited
        )
        self.subtitle_table.add_requested.connect(self._add_subtitle)
        self.subtitle_table.delete_requested.connect(self._delete_subtitle_from_table)

        # 状态消息
        self.status_message.connect(self._set_status)

    def _apply_style(self):
        """应用全局样式"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f0f0;
            }
            QMenuBar {
                background-color: #e8e8e8;
                border-bottom: 1px solid #ccc;
                padding: 2px;
            }
            QMenuBar::item:selected {
                background-color: #4a90d9;
                color: white;
            }
            QToolBar {
                background-color: #e8e8e8;
                border-bottom: 1px solid #ccc;
                padding: 4px;
                spacing: 4px;
            }
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 6px 14px;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #357abd;
            }
            QPushButton:pressed {
                background-color: #2a5f9e;
            }
            QPushButton:disabled {
                background-color: #bbb;
                color: #888;
            }
            QToolBar QPushButton {
                padding: 5px 12px;
                font-size: 12px;
            }
            QStatusBar {
                background-color: #e0e0e0;
                border-top: 1px solid #ccc;
                padding: 2px;
            }
            QTableView {
                background-color: white;
                border: 1px solid #ccc;
                gridline-color: #e0e0e0;
                selection-background-color: #4a90d9;
                selection-color: white;
            }
            QTableView::item {
                padding: 4px;
            }
            QHeaderView::section {
                background-color: #e8e8e8;
                border: 1px solid #ccc;
                padding: 6px;
                font-weight: bold;
            }
            QSplitter::handle {
                background-color: #ccc;
                width: 4px;
            }
        """)

    # ==================== 菜单操作 ====================

    def _open_video(self):
        """打开视频文件"""
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频文件 (*.mp4 *.avi *.mkv *.mov *.flv *.wmv *.webm);;"
            "所有文件 (*.*)"
        )
        if not path:
            return

        self._load_video(path)

    def _load_video(self, video_path: str):
        """加载视频"""
        if not os.path.exists(video_path):
            QMessageBox.critical(self, "错误", f"文件不存在: {video_path}")
            return

        self.current_video_path = video_path
        self._set_status(f"正在加载视频: {os.path.basename(video_path)}")

        # 解析视频信息
        video_info = self.video_parser.get_video_info(video_path)
        logger.info(f"视频信息: {video_info}")

        # 加载到播放器（视频帧立即显示）
        self.video_widget.load_video(video_path)

        # 清除旧数据
        self.subtitle_model.clear()
        self.subtitle_list.clear()
        self.video_slices.clear()

        # 更新UI状态
        self.recognize_btn.setEnabled(True)
        self.setWindowTitle(
            f"视频智能添加字幕软件 - {os.path.basename(video_path)}"
        )

        self._set_status(
            f"视频已加载: {video_info.get('width', 0)}x{video_info.get('height', 0)}, "
            f"{video_info.get('fps', 0):.1f} fps, "
            f"{video_info.get('duration', 0):.0f}s"
        )

        # 提取音频用于播放（后台线程，避免阻塞 UI）
        if video_info.get("has_audio", False):
            self._set_status("正在提取音频...")
            self._extract_audio_thread = _AudioExtractThread(
                self.video_parser, video_path
            )
            self._extract_audio_thread.audio_ready.connect(
                self._on_audio_extracted
            )
            self._extract_audio_thread.start()

    def _on_audio_extracted(self, audio_path: str, error: str):
        """音频提取完成回调"""
        if audio_path and os.path.exists(audio_path):
            self.video_widget.load_audio(audio_path)
            self.current_audio_path = audio_path
            logger.info("音频已提取并加载，可以正常播放声音")
            self._set_status("视频已就绪（含音频）")
        else:
            if error:
                logger.warning(f"音频提取失败: {error}")
            self._set_status("视频已就绪（无音频）")

    def _export_video(self):
        """导出带字幕的视频（后台线程，不阻塞 UI）"""
        if not self.current_video_path:
            QMessageBox.warning(self, "警告", "请先加载视频")
            return

        if not self.subtitle_list:
            QMessageBox.warning(self, "警告", "没有字幕可导出，请先进行语音识别")
            return

        output_dir = self.config.get("paths", {}).get("output_dir", "./output")
        os.makedirs(output_dir, exist_ok=True)

        default_name = os.path.splitext(
            os.path.basename(self.current_video_path)
        )[0] + "_subtitled.mp4"

        path, _ = QFileDialog.getSaveFileName(
            self, "导出带字幕的视频",
            os.path.join(output_dir, default_name),
            "MP4视频 (*.mp4);;AVI视频 (*.avi);;所有文件 (*.*)"
        )

        if not path:
            return

        self._set_status("正在导出视频...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        # 后台线程导出
        self._export_worker = _ExportWorker(
            self.current_video_path, path,
            list(self.subtitle_list),
            self.subtitle_renderer,
            display_scale=self.video_widget.display_scale,
        )
        self._export_worker.progress.connect(self._on_export_progress)
        self._export_worker.finished_export.connect(self._on_export_finished)
        self._export_worker.start()

    def _on_export_progress(self, pct: int):
        self.progress_bar.setValue(pct)

    def _on_export_finished(self, output_path: str, total_frames: int, error: str):
        self.progress_bar.setVisible(False)
        if error:
            logger.error("导出失败: %s", error)
            self._set_status(f"导出失败: {error}")
            QMessageBox.critical(self, "导出失败", error)
        else:
            self._set_status("导出完成")
            QMessageBox.information(self, "导出完成",
                f"视频已导出到:\n{output_path}\n共 {total_frames} 帧")

    def _export_with_moviepy(self, output_path: str):
        """已废弃 — 导出逻辑移至 _ExportWorker"""
        pass

    def _export_srt(self):
        """导出 SRT 字幕"""
        if not self.subtitle_list:
            QMessageBox.warning(self, "警告", "没有字幕可导出")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "导出 SRT 字幕", "subtitles.srt",
            "SRT字幕 (*.srt);;所有文件 (*.*)"
        )
        if not path:
            return

        try:
            with open(path, "w", encoding="utf-8") as f:
                for i, sub in enumerate(self.subtitle_list, 1):
                    f.write(f"{i}\n")
                    f.write(
                        f"{self._format_srt_time(sub['start'])} --> "
                        f"{self._format_srt_time(sub['end'])}\n"
                    )
                    f.write(f"{sub.get('text', '')}\n\n")
            self._set_status(f"SRT 字幕已导出: {path}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))

    def _import_srt(self):
        """导入 SRT 字幕"""
        path, _ = QFileDialog.getOpenFileName(
            self, "导入 SRT 字幕", "",
            "SRT字幕 (*.srt);;所有文件 (*.*)"
        )
        if not path:
            return

        try:
            self.subtitle_list = self._parse_srt(path)
            self.subtitle_model.set_subtitles(self.subtitle_list)
            self.subtitle_renderer.set_subtitles(self.subtitle_list)
            self._set_status(f"已导入 {len(self.subtitle_list)} 条字幕")
        except Exception as e:
            QMessageBox.critical(self, "导入失败", f"解析 SRT 文件失败:\n{e}")

    @staticmethod
    def _parse_srt(path: str) -> List[Dict]:
        """解析 SRT 文件"""
        subtitles = []
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        blocks = content.strip().split("\n\n")
        for i, block in enumerate(blocks):
            lines = block.strip().split("\n")
            if len(lines) >= 3:
                time_line = lines[1]
                text = "\n".join(lines[2:])
                start_str, end_str = time_line.split(" --> ")
                subtitles.append({
                    "text": text,
                    "start": MainWindow._parse_srt_time(start_str.strip()),
                    "end": MainWindow._parse_srt_time(end_str.strip()),
                    "id": i,
                })

        return subtitles

    @staticmethod
    def _parse_srt_time(time_str: str) -> float:
        """解析 SRT 时间格式 HH:MM:SS,mmm"""
        h, m, s_ms = time_str.replace(",", ":").split(":")
        return float(h) * 3600 + float(m) * 60 + float(s_ms)

    @staticmethod
    def _format_srt_time(seconds: float) -> str:
        """格式化 SRT 时间"""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")

    def _open_style_settings(self):
        """打开字幕样式设置"""
        try:
            self._open_style_settings_impl()
        except Exception as e:
            logger.exception("样式设置对话框异常")
            QMessageBox.critical(self, "错误", f"样式设置异常: {e}")

    def _open_style_settings_impl(self):
        """字幕样式设置实现（独立方法便于异常捕获）"""
        from PyQt5.QtWidgets import (QDialog, QFormLayout, QDialogButtonBox,
                                     QVBoxLayout, QHBoxLayout, QLabel, QGroupBox,
                                     QTabWidget, QFrame)
        from PyQt5.QtGui import QFont as QGuiFont, QFontDatabase

        dialog = QDialog(self)
        dialog.setWindowTitle("字幕样式设置")
        dialog.setMinimumWidth(520)
        dialog.setMinimumHeight(550)

        main_layout = QVBoxLayout(dialog)

        # 标签页
        tabs = QTabWidget()

        # ========== Tab 1: 文字样式 ==========
        text_tab = QWidget()
        text_layout = QFormLayout(text_tab)
        text_layout.setSpacing(10)

        # 字体选择
        font_layout = QHBoxLayout()
        font_combo = QFontComboBox()
        font_combo.setWritingSystem(QFontDatabase.SimplifiedChinese)
        # 设置当前字体
        current_font = self.subtitle_renderer.style.font_path
        font_combo.setCurrentFont(QGuiFont(current_font))
        font_layout.addWidget(font_combo, 1)

        # 常用中文字体快速选择
        common_fonts = QComboBox()
        common_fonts.addItem("常用字体 ▼", "")
        font_list = [
            ("微软雅黑", "C:/Windows/Fonts/msyh.ttc"),
            ("黑体", "C:/Windows/Fonts/simhei.ttf"),
            ("宋体", "C:/Windows/Fonts/simsun.ttc"),
            ("楷体", "C:/Windows/Fonts/simkai.ttf"),
            ("仿宋", "C:/Windows/Fonts/simfang.ttf"),
            ("Arial", "Arial"),
        ]
        for name, path in font_list:
            common_fonts.addItem(name, path)
        common_fonts.currentIndexChanged.connect(
            lambda idx: font_combo.setCurrentFont(
                QGuiFont(common_fonts.itemData(idx) or common_fonts.currentText())
            ) if idx > 0 else None
        )
        font_layout.addWidget(common_fonts)
        text_layout.addRow("字体:", font_layout)

        # 自定义字体路径
        custom_font_layout = QHBoxLayout()
        self._custom_font_path = self.subtitle_renderer.style.font_path
        self._custom_font_label = QLabel(
            self._custom_font_path if os.path.exists(self._custom_font_path)
            else "（未指定）"
        )
        self._custom_font_label.setStyleSheet("color: #666; font-size: 11px;")
        custom_font_btn = QPushButton("选择字体文件...")
        custom_font_btn.clicked.connect(self._choose_custom_font)
        custom_font_layout.addWidget(custom_font_btn)
        custom_font_layout.addWidget(self._custom_font_label, 1)
        text_layout.addRow("自定义字体:", custom_font_layout)
        font_size = QSpinBox()
        font_size.setRange(12, 96)
        font_size.setValue(self.subtitle_renderer.style.font_size)
        font_size.setSuffix(" px")
        font_size.setToolTip("字幕文字大小（像素）")
        text_layout.addRow("字体大小:", font_size)

        # 文字颜色
        color_layout = QHBoxLayout()
        self._style_color_btn = QPushButton()
        self._style_color_btn.setFixedSize(40, 24)
        self._update_color_button(
            self._style_color_btn,
            self.subtitle_renderer.style.color
        )
        self._style_color_btn.clicked.connect(
            lambda: self._pick_style_color(self._style_color_btn, "text")
        )
        color_layout.addWidget(self._style_color_btn)
        color_layout.addWidget(QLabel("点击选择文字颜色"))
        color_layout.addStretch()
        text_layout.addRow("文字颜色:", color_layout)

        # 描边设置
        outline_group = QGroupBox("文字描边")
        outline_layout = QFormLayout(outline_group)

        outline_check = QCheckBox("启用描边")
        outline_check.setChecked(self.subtitle_renderer.style.outline)
        outline_layout.addRow(outline_check)

        outline_color_layout = QHBoxLayout()
        self._style_outline_color_btn = QPushButton()
        self._style_outline_color_btn.setFixedSize(40, 24)
        self._update_color_button(
            self._style_outline_color_btn,
            self.subtitle_renderer.style.outline_color
        )
        self._style_outline_color_btn.clicked.connect(
            lambda: self._pick_style_color(self._style_outline_color_btn, "outline")
        )
        outline_color_layout.addWidget(self._style_outline_color_btn)
        outline_color_layout.addStretch()
        outline_layout.addRow("描边颜色:", outline_color_layout)

        outline_width = QSpinBox()
        outline_width.setRange(1, 8)
        outline_width.setValue(self.subtitle_renderer.style.outline_width)
        outline_width.setSuffix(" px")
        outline_layout.addRow("描边宽度:", outline_width)

        text_layout.addRow(outline_group)

        tabs.addTab(text_tab, "文字样式")

        # ========== Tab 2: 位置与背景 ==========
        pos_tab = QWidget()
        pos_layout = QFormLayout(pos_tab)
        pos_layout.setSpacing(10)

        # 位置
        position_combo = QComboBox()
        position_combo.addItem("底部", "bottom")
        position_combo.addItem("中间", "middle")
        position_combo.addItem("顶部", "top")
        idx = position_combo.findData(self.subtitle_renderer.style.position)
        if idx >= 0:
            position_combo.setCurrentIndex(idx)
        pos_layout.addRow("字幕位置:", position_combo)

        # 底部边距
        margin_bottom = QSpinBox()
        margin_bottom.setRange(0, 300)
        margin_bottom.setValue(self.subtitle_renderer.style.margin_bottom)
        margin_bottom.setSuffix(" px")
        margin_bottom.setToolTip("字幕距离底部的距离（位置为底部时有效）")
        pos_layout.addRow("底部边距:", margin_bottom)

        # 背景设置
        bg_group = QGroupBox("字幕背景")
        bg_layout = QFormLayout(bg_group)

        bg_color_layout = QHBoxLayout()
        self._style_bg_color_btn = QPushButton()
        self._style_bg_color_btn.setFixedSize(40, 24)
        bg_rgb = self.subtitle_renderer.style.background_color[:3]
        self._update_color_button(self._style_bg_color_btn, bg_rgb)
        self._style_bg_color_btn.clicked.connect(
            lambda: self._pick_style_color(self._style_bg_color_btn, "bg")
        )
        bg_color_layout.addWidget(self._style_bg_color_btn)
        bg_color_layout.addWidget(QLabel("点击选择背景颜色"))
        bg_color_layout.addStretch()
        bg_layout.addRow("背景颜色:", bg_color_layout)

        bg_alpha = QSlider(Qt.Horizontal)
        bg_alpha.setRange(0, 255)
        bg_alpha.setValue(self.subtitle_renderer.style.background_color[3])
        bg_alpha.setToolTip("背景透明度: 0=完全透明, 255=完全不透明")
        self._bg_alpha_label = QLabel(
            f"{self.subtitle_renderer.style.background_color[3]} / 255"
        )
        bg_alpha.valueChanged.connect(
            lambda v: self._bg_alpha_label.setText(f"{v} / 255")
        )
        bg_alpha_row = QHBoxLayout()
        bg_alpha_row.addWidget(bg_alpha)
        bg_alpha_row.addWidget(self._bg_alpha_label)
        bg_layout.addRow("背景透明度:", bg_alpha_row)

        pos_layout.addRow(bg_group)

        # 每行字数
        max_chars = QSpinBox()
        max_chars.setRange(10, 100)
        max_chars.setValue(self.subtitle_renderer.style.max_chars_per_line)
        max_chars.setToolTip("超过此字数自动换行")
        pos_layout.addRow("每行最大字数:", max_chars)

        tabs.addTab(pos_tab, "位置与背景")

        main_layout.addWidget(tabs)

        # ========== 预览区 ==========
        preview_group = QGroupBox("预览")
        preview_layout = QVBoxLayout(preview_group)
        preview_label = QLabel("欢迎使用 IASR System\n智能字幕预览效果")
        preview_label.setAlignment(Qt.AlignCenter)
        preview_label.setMinimumHeight(80)
        preview_label.setStyleSheet(
            f"background-color: #1a1a1a; color: #ffffff; "
            f"font-size: {font_size.value()}px; "
            f"border-radius: 6px; padding: 16px;"
        )
        preview_layout.addWidget(preview_label)

        # 实时更新预览
        def _update_preview():
            color_hex = "#{:02x}{:02x}{:02x}".format(*self._current_style_colors["text"])
            bg = self._current_style_colors["bg"]
            bg_hex = "#{:02x}{:02x}{:02x}".format(*bg[:3])
            preview_label.setStyleSheet(
                f"background-color: {bg_hex}; "
                f"color: {color_hex}; "
                f"font-size: {font_size.value()}px; "
                f"border-radius: 6px; padding: 16px;"
                f"{'text-shadow: 1px 1px 2px #000;' if outline_check.isChecked() else ''}"
            )
            preview_label.setFont(QGuiFont(_get_font(), font_size.value()))

        font_size.valueChanged.connect(_update_preview)
        font_combo.currentFontChanged.connect(_update_preview)
        common_fonts.currentIndexChanged.connect(_update_preview)
        bg_alpha.valueChanged.connect(_update_preview)

        # 存储当前颜色状态
        self._current_style_colors = {
            "text": self.subtitle_renderer.style.color,
            "outline": self.subtitle_renderer.style.outline_color,
            "bg": self.subtitle_renderer.style.background_color,
        }

        def _update_preview_colors():
            _update_preview()
        # 获取当前字体（自定义路径优先）
        def _get_font():
            return self._custom_font_path if (
                hasattr(self, '_custom_font_path') and
                self._custom_font_path and
                os.path.exists(self._custom_font_path)
            ) else font_combo.currentFont().family()

        main_layout.addWidget(preview_group)

        # ========== 按钮 ==========
        def collect_and_apply():
            self._apply_style_settings(
                _get_font(),
                font_size.value(),
                self._current_style_colors["text"],
                self._current_style_colors["bg"],
                bg_alpha.value(),
                position_combo.currentData(),
                margin_bottom.value(),
                outline_check.isChecked(),
                self._current_style_colors["outline"],
                outline_width.value(),
                max_chars.value(),
            )

        btn_layout = QHBoxLayout()
        apply_btn = QPushButton("应用")
        apply_btn.clicked.connect(collect_and_apply)
        btn_layout.addWidget(apply_btn)

        ok_btn = QPushButton("确定")
        ok_btn.clicked.connect(lambda: (collect_and_apply(), dialog.accept()))
        ok_btn.setStyleSheet("QPushButton { background-color: #4a90d9; font-weight: bold; }")
        btn_layout.addWidget(ok_btn)

        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(dialog.reject)
        btn_layout.addWidget(cancel_btn)

        main_layout.addLayout(btn_layout)
        dialog.exec_()

    def _choose_custom_font(self):
        """选择自定义字体文件"""
        path, _ = QFileDialog.getOpenFileName(
            None, "选择字体文件", "",
            "字体文件 (*.ttf *.ttc *.otf);;所有文件 (*.*)"
        )
        if path and os.path.exists(path):
            self._custom_font_path = path
            self._custom_font_label.setText(path)
            # 注册到 Qt 字体数据库
            from PyQt5.QtGui import QFontDatabase
            QFontDatabase.addApplicationFont(path)
            # 提取字体族名用于预览
            from PIL import ImageFont
            try:
                f = ImageFont.truetype(path, 24)
                # PIL 字体没有 family name，用文件名
                family = os.path.splitext(os.path.basename(path))[0]
                self._custom_font_label.setText(f"{path}\n（族名: {family}）")
            except Exception:
                pass

    def _pick_style_color(self, btn: QPushButton, color_key: str):
        """在样式设置中选择颜色"""
        current = self._current_style_colors.get(color_key, (255, 255, 255))
        if color_key == "bg":
            current = current[:3]
        color = QColorDialog.getColor(QColor(*current), self, "选择颜色")
        if color.isValid():
            rgb = (color.red(), color.green(), color.blue())
            if color_key == "bg":
                alpha = self._current_style_colors["bg"][3]
                self._current_style_colors[color_key] = (*rgb, alpha)
            else:
                self._current_style_colors[color_key] = rgb
            self._update_color_button(btn, rgb)

    @staticmethod
    def _update_color_button(btn: QPushButton, color):
        """更新颜色按钮外观"""
        hex_color = "#{:02x}{:02x}{:02x}".format(*color[:3])
        btn.setStyleSheet(
            f"background-color: {hex_color}; "
            "border: 2px solid #555; border-radius: 4px; "
            f"min-width: 40px; min-height: 24px;"
        )

    def _apply_style_settings(self, font_family, font_size, text_color,
                              bg_color, bg_alpha, position, margin_bottom,
                              outline, outline_color, outline_width, max_chars):
        """应用字幕样式设置"""
        try:
            text_color_hex = "#{:02x}{:02x}{:02x}".format(*text_color[:3])
            bg_color_hex = "#{:02x}{:02x}{:02x}".format(*bg_color[:3])
            outline_color_hex = "#{:02x}{:02x}{:02x}".format(*outline_color[:3])

            self.subtitle_renderer.update_style(
                font=font_family,
                font_size=font_size,
                color=text_color_hex,
                background_color=bg_color_hex,
                background_alpha=bg_alpha,
                position=position,
                margin_bottom=margin_bottom,
                outline=outline,
                outline_color=outline_color_hex,
                outline_width=outline_width,
            )
            self.subtitle_renderer.style.max_chars_per_line = max_chars

            self.config.setdefault("subtitle", {}).update({
                "font": font_family,
                "font_size": font_size,
                "color": text_color_hex,
                "background_color": bg_color_hex,
                "background_alpha": bg_alpha,
                "position": position,
                "margin_bottom": margin_bottom,
                "outline": outline,
                "outline_color": outline_color_hex,
                "outline_width": outline_width,
                "max_chars_per_line": max_chars,
            })
            self._save_config()

            if self.current_video_path and self.subtitle_list:
                self.video_widget.refresh_current_frame()

            self._set_status(
                f"字幕样式已更新: {font_size}px, "
                f"位置={position}, 颜色={text_color_hex}"
            )
        except Exception as e:
            logger.exception("应用样式失败")
            QMessageBox.warning(None, "样式应用失败", str(e))

    def _open_asr_settings(self):
        """打开识别设置"""
        from PyQt5.QtWidgets import (QDialog, QFormLayout, QDialogButtonBox,
                                     QVBoxLayout, QLabel, QGroupBox,
                                     QRadioButton, QDoubleSpinBox)

        dialog = QDialog(self)
        dialog.setWindowTitle("语音识别设置")
        dialog.setMinimumWidth(500)

        main_layout = QVBoxLayout(dialog)

        # === 切片模式 ===
        slice_group = QGroupBox("音频切片模式")
        slice_layout = QVBoxLayout(slice_group)

        slice_mode_vad = QRadioButton("VAD 自动切片 — 自动检测静音，按语音段切片")
        slice_mode_manual = QRadioButton("手动切片 — 按固定时长均匀切片")
        slice_mode_full = QRadioButton("全文识别 — 整个音频一次性传给模型")

        current_mode = self.config.get("model", {}).get("slice_mode", "vad")
        for btn, mode in [(slice_mode_vad, "vad"), (slice_mode_manual, "manual"),
                          (slice_mode_full, "full")]:
            btn.setChecked(current_mode == mode)

        slice_layout.addWidget(slice_mode_vad)
        slice_layout.addWidget(slice_mode_manual)
        slice_layout.addWidget(slice_mode_full)

        # 手动切片时长（仅 manual 模式有效）
        manual_layout = QHBoxLayout()
        manual_layout.addWidget(QLabel("切片时长:"))
        slice_duration_spin = QDoubleSpinBox()
        slice_duration_spin.setRange(5.0, 120.0)
        slice_duration_spin.setValue(
            self.config.get("model", {}).get("slice_duration", 30.0)
        )
        slice_duration_spin.setSuffix(" 秒")
        slice_duration_spin.setToolTip("每个切片的时长（5-120 秒）")
        slice_duration_spin.setEnabled(current_mode == "manual")
        slice_mode_manual.toggled.connect(
            lambda checked: slice_duration_spin.setEnabled(checked)
        )
        manual_layout.addWidget(slice_duration_spin)
        manual_layout.addStretch()
        slice_layout.addLayout(manual_layout)

        main_layout.addWidget(slice_group)

        # === VAD 设置 ===
        vad_group = QGroupBox("VAD 参数（仅 VAD 自动切片模式有效）")
        vad_layout = QFormLayout(vad_group)

        vad_combo = QComboBox()
        vad_combo.addItems(["firered", "pyannote", "none"])
        vad_combo.setToolTip(
            "firered: 快速本地VAD\n"
            "pyannote: 基于PyAnnote的高精度VAD\n"
            "none: 不进行VAD，直接识别"
        )
        current_vad = self.config.get("model", {}).get("vad_method", "firered")
        vad_combo.setCurrentText(current_vad)
        vad_layout.addRow("VAD 方法:", vad_combo)

        main_layout.addWidget(vad_group)

        # === 语言设置 ===
        lang_group = QGroupBox("语言设置")
        lang_layout = QFormLayout(lang_group)

        lang_combo = QComboBox()
        from core.asr_engine import CohereXRecognizer
        display_names = CohereXRecognizer.LANGUAGE_DISPLAY_NAMES
        lang_order = ["auto", "zh", "en", "ja", "ko", "fr", "de",
                      "es", "pt", "it", "ar", "nl", "pl", "el", "vi"]
        for code in lang_order:
            if code in display_names:
                lang_combo.addItem(display_names[code], code)

        current_lang = self.config.get("model", {}).get("language", "zh")
        idx = lang_combo.findData(current_lang)
        if idx >= 0:
            lang_combo.setCurrentIndex(idx)
        lang_layout.addRow("识别语言:", lang_combo)

        # 字幕同步偏移
        sync_offset_spin = QDoubleSpinBox()
        sync_offset_spin.setRange(-5.0, 5.0)
        sync_offset_spin.setSingleStep(0.1)
        sync_offset_spin.setDecimals(1)
        sync_offset_spin.setValue(
            self.config.get("subtitle", {}).get("sync_offset", 0.0)
        )
        sync_offset_spin.setSuffix(" 秒")
        sync_offset_spin.setToolTip(
            "调整字幕与视频的同步偏移\n正值=字幕延迟显示，负值=字幕提前显示"
        )
        lang_layout.addRow("字幕同步偏移:", sync_offset_spin)

        # 每段最大字符数
        max_chars_spin = QSpinBox()
        max_chars_spin.setRange(8, 100)
        max_chars_spin.setValue(
            self.config.get("subtitle", {}).get("max_chars_per_segment", 15)
        )
        max_chars_spin.setToolTip(
            "超过此字符数的字幕条目将被自动拆分为多段\n修改后点击确定将重新拆分所有已有字幕"
        )
        lang_layout.addRow("每段最大字符数:", max_chars_spin)

        main_layout.addWidget(lang_group)

        # 按钮
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        main_layout.addWidget(buttons)

        if dialog.exec_() == QDialog.Accepted:
            # 切片模式
            if slice_mode_vad.isChecked():
                mode = "vad"
            elif slice_mode_manual.isChecked():
                mode = "manual"
            else:
                mode = "full"
            self.config.setdefault("model", {})["slice_mode"] = mode
            self.config.setdefault("model", {})["slice_duration"] = slice_duration_spin.value()
            self.config.setdefault("model", {})["vad_method"] = vad_combo.currentText()
            self.config.setdefault("model", {})["language"] = lang_combo.currentData()
            self.asr_recognizer.language = lang_combo.currentData()

            # 同步偏移
            sync_offset = sync_offset_spin.value()
            self.config.setdefault("subtitle", {})["sync_offset"] = sync_offset
            self.subtitle_renderer.style.sync_offset = sync_offset

            # 每段最大字符数：有变化时重新拆分已有字幕
            old_max_chars = self.config.get("subtitle", {}).get("max_chars_per_segment", 15)
            new_max_chars = max_chars_spin.value()
            self.config.setdefault("subtitle", {})["max_chars_per_segment"] = new_max_chars

            if new_max_chars != old_max_chars and self.subtitle_list:
                self.subtitle_list = self._split_long_subtitles(
                    self.subtitle_list, new_max_chars
                )
                self.subtitle_model.set_subtitles(self.subtitle_list)
                self.subtitle_renderer.set_subtitles(self.subtitle_list)
                self._refresh_subtitle_display()

            self._save_config()
            mode_names = {"vad": "VAD 自动切片", "manual": "手动切片", "full": "全文识别"}
            self._set_status(
                f"识别设置已更新: {mode_names.get(mode, mode)}, "
                f"语言={display_names.get(lang_combo.currentData(), lang_combo.currentData())}"
            )

    def _toggle_gpu(self, enabled: bool):
        """切换 GPU 加速"""
        self.config.setdefault("model", {})["device"] = "cuda" if enabled else "cpu"
        self.asr_recognizer.device = "cuda" if enabled else "cpu"
        self._save_config()

    def _show_about(self):
        """显示关于对话框"""
        QMessageBox.about(
            self, "关于",
            "<h3>视频智能添加字幕软件</h3>"
            "<p>版本: 1.0.0</p>"
            "<p>基于 CohereX 语音识别引擎</p>"
            "<p>技术栈: PyQt5 + OpenCV + PyTorch</p>"
            "<hr>"
            "<p>功能:</p>"
            "<ul>"
            "<li>本地视频导入与播放</li>"
            "<li>自动语音识别（ASR）生成字幕</li>"
            "<li>实时字幕预览与编辑</li>"
            "<li>字幕样式自定义调整</li>"
            "<li>导出带字幕的视频</li>"
            "<li>SRT 字幕导入导出</li>"
            "</ul>"
        )

    # ==================== 语音识别流程 ====================

    def _start_recognition(self):
        """开始语音识别流程"""
        if not self.current_video_path:
            QMessageBox.warning(self, "警告", "请先加载视频")
            return

        if self.is_processing:
            return

        self.is_processing = True
        self.recognize_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        # 暂停视频播放，释放 GPU 资源
        if self.video_widget.is_playing:
            self.video_widget.pause()

        # 清理 GPU 内存
        import torch, gc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

        self._set_status("正在解析视频...")

        # 获取切片模式配置
        slice_mode = self.config.get("model", {}).get("slice_mode", "vad")
        slice_duration = self.config.get("model", {}).get("slice_duration", 30.0)

        # 在后台线程执行视频解析 (QThread + signals)
        self._parse_thread = VideoParseThread(
            self.video_parser, self.current_video_path,
            slice_mode=slice_mode, slice_duration=slice_duration
        )
        self._parse_thread.parse_finished.connect(self._on_parse_finished)
        self._parse_thread.parse_error.connect(self._on_parse_error)
        self._parse_thread.start()

    def _on_parse_error(self, error_msg: str):
        """视频解析出错"""
        logger.error(f"视频解析失败: {error_msg}")
        self._set_status(f"视频解析失败: {error_msg}")
        self._reset_processing_state()
        QMessageBox.critical(self, "错误", f"视频解析失败:\n{error_msg}")

    def _on_parse_finished(self, result):
        """视频解析完成"""
        if result is None:
            self._reset_processing_state()
            return
        video_info, audio_path, slices = result

        self.current_audio_path = audio_path
        self.video_slices = slices

        if not slices:
            self._set_status("未检测到有效音频段")
            self._reset_processing_state()
            QMessageBox.information(self, "提示", "未检测到有效的音频段落")
            return

        self._set_status(
            f"解析完成，共 {len(slices)} 个切片，正在加载模型..."
        )
        self.progress_bar.setValue(25)

        # 在后台线程加载 ASR 模型（使用 QThread 子类模式）
        self._model_loader = _ModelLoaderThread(self.asr_recognizer)
        self._model_loader.load_finished.connect(self._on_model_loaded)
        self._model_loader.start()

    def _on_model_loaded(self, success: bool, error_msg: str = ""):
        """模型加载完成，开始识别"""
        if not success:
            self._set_status(f"模型加载失败: {error_msg}")
            self._reset_processing_state()
            QMessageBox.critical(self, "错误",
                                 f"语音识别模型加载失败:\n{error_msg}")
            return

        self._set_status(f"正在识别 ({len(self.video_slices)} 个切片)...")
        self.progress_bar.setValue(30)

        # 提交识别任务到线程池，逐个处理（避免 GPU 显存不足）
        self._asr_results = []
        self._asr_completed = 0
        self._asr_total = len(self.video_slices)
        self._asr_error_count = 0

        # 逐个提交（限制并发=1，避免 GPU OOM）
        self._submit_next_asr_task()

        # 定期检查是否全部完成
        self._check_timer = QTimer(self)
        self._check_timer.timeout.connect(self._check_recognition_done)
        self._check_timer.start(300)

    def _submit_next_asr_task(self):
        """提交下一个 ASR 任务（一次一个，避免 GPU 显存溢出）"""
        if self._asr_completed >= self._asr_total:
            return

        i = self._asr_completed
        slice_info = self.video_slices[i]

        def transcribe_and_signal():
            try:
                transcriptions = self.asr_recognizer.transcribe(
                    slice_info["path"]
                )
                return {"idx": i, "success": True,
                        "transcriptions": transcriptions}
            except Exception as e:
                logger.error(f"切片 {i} 识别失败: {e}")
                return {"idx": i, "success": False, "error": str(e)}

        # 使用线程池执行单个任务
        future = self.worker_pool.submit(f"asr_{i}", transcribe_and_signal)

        # 注册回调：完成后处理结果并提交下一个
        # 注意：此回调在 worker 线程中执行，不能直接操作 GUI
        def on_done(fut, task_idx=i):
            try:
                result = fut.result()
            except Exception as e:
                result = {"idx": task_idx, "success": False, "error": str(e)}

            idx = result["idx"]
            self.video_slices[idx]["recognized"] = True
            if result["success"]:
                self.video_slices[idx]["transcriptions"] = result["transcriptions"]
            else:
                self.video_slices[idx]["error"] = result.get("error", "unknown")
                self.video_slices[idx]["transcriptions"] = []
                self._asr_error_count += 1

            self._asr_completed += 1

            # 通过信号安全地通知主线程更新进度
            self.status_message.emit(
                f"识别中 ({self._asr_completed}/{self._asr_total})...", 0
            )

            # 提交下一个任务
            self._submit_next_asr_task()

        future.add_done_callback(on_done)

    def _check_recognition_done(self):
        """检查识别是否全部完成（运行在主线程，安全更新 GUI）"""
        completed = sum(
            1 for s in self.video_slices if s.get("recognized", False)
        )
        total = len(self.video_slices)

        # 安全更新进度条（主线程）
        pct = int(30 + (completed / total) * 60) if total > 0 else 30
        self.progress_bar.setValue(min(pct, 90))
        self._set_status(f"识别中 ({completed}/{total})...")

        if completed >= total:
            self._check_timer.stop()
            self._on_recognition_done()

    def _on_recognition_done(self):
        """所有识别完成"""
        # 收集所有字幕
        self.subtitle_list = []
        for i, slice_info in enumerate(self.video_slices):
            transcriptions = slice_info.get("transcriptions", [])
            slice_start = slice_info.get("start_time", 0.0)

            for j, trans in enumerate(transcriptions):
                # 将切片内的时间偏移转换为全局时间
                global_start = slice_start + trans.get("start", 0)
                global_end = slice_start + trans.get("end", 0)
                text = trans.get("text", "").strip()

                if text:
                    self.subtitle_list.append({
                        "text": text,
                        "start": global_start,
                        "end": global_end,
                        "words": trans.get("words"),
                        "id": len(self.subtitle_list),
                    })

        # 自动拆分过长的字幕（默认 15 字符，可在设置中修改）
        max_chars = self.config.get("subtitle", {}).get("max_chars_per_segment", 15)
        self.subtitle_list = self._split_long_subtitles(self.subtitle_list, max_chars)

        # 字幕-音频对齐：信号匹配（全局偏移）+ 序列对齐（边界微调）
        if self.current_audio_path and os.path.exists(self.current_audio_path):
            try:
                from utils.audio_utils import AudioAnalyzer
                audio_cfg = self.config.get("audio", {})
                aligner = AudioAnalyzer(
                    sample_rate=audio_cfg.get("sample_rate", 16000),
                )
                self.subtitle_list = aligner.align_subtitles(
                    self.current_audio_path,
                    self.subtitle_list,
                )
            except Exception as e:
                logger.warning("字幕对齐失败: %s，使用原始时间戳", e)

        # 更新 UI
        self.subtitle_model.set_subtitles(self.subtitle_list)
        self.subtitle_renderer.set_subtitles(self.subtitle_list)

        msg = f"识别完成！共 {len(self.subtitle_list)} 条字幕"
        if self._asr_error_count > 0:
            msg += f" ({self._asr_error_count} 个切片识别失败)"
        self._set_status(msg)
        self.progress_bar.setValue(100)

        self._reset_processing_state()

        if self.subtitle_list:
            # 自动跳转到开头准备播放
            self.video_widget.seek(0)
            # 刷新当前帧以立即显示字幕（在 seek 之后调用，确保字幕覆盖 seek 的原始帧）
            self.video_widget.refresh_current_frame()

    def _stop_processing(self):
        """停止处理"""
        self.video_parser.cancel()
        self._check_timer.stop() if hasattr(self, '_check_timer') else None
        self._reset_processing_state()
        self._set_status("已停止")

    def _reset_processing_state(self):
        """重置处理状态"""
        self.is_processing = False
        self.recognize_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setVisible(False)

    # ==================== 字幕编辑操作 ====================

    def _add_subtitle(self):
        """添加字幕条目"""
        text, ok = QInputDialog.getText(
            self, "添加字幕", "请输入字幕文本:"
        )
        if ok and text:
            current_time = self.video_widget.current_time
            new_entry = {
                "text": text,
                "start": current_time,
                "end": current_time + 3.0,  # 默认3秒
                "id": len(self.subtitle_list),
            }
            self.subtitle_list.append(new_entry)
            self.subtitle_model.add_subtitle(new_entry)
            self.subtitle_renderer.set_subtitles(self.subtitle_list)

    def _delete_subtitle(self):
        """删除字幕"""
        current_row = self.subtitle_table.currentIndex().row()
        if current_row >= 0:
            self._delete_subtitle_from_table(current_row)

    def _delete_subtitle_from_table(self, row: int):
        """从表格删除字幕"""
        if 0 <= row < len(self.subtitle_list):
            del self.subtitle_list[row]
            # 重新分配 ID
            for i, s in enumerate(self.subtitle_list):
                s["id"] = i
            self.subtitle_model.delete_subtitle(row)
            self.subtitle_renderer.set_subtitles(self.subtitle_list)

    def _edit_subtitle_text(self):
        """编辑字幕文本"""
        current_row = self.subtitle_table.currentIndex().row()
        if current_row < 0:
            return

        sub = self.subtitle_list[current_row]
        text, ok = QInputDialog.getMultiLineText(
            self, "编辑字幕", "字幕文本:", sub.get("text", "")
        )
        if ok and text:
            sub["text"] = text
            self.subtitle_model.update_subtitle(current_row, text=text)
            self.subtitle_renderer.update_subtitle(current_row, text=text)
            self._refresh_subtitle_display()

    def _move_subtitle_up(self):
        """上移字幕（与前一条交换并自动调整时间戳）"""
        row = self.subtitle_table.currentIndex().row()
        if row <= 0 or row >= len(self.subtitle_list):
            return
        self._swap_subtitles(row, row - 1)

    def _move_subtitle_down(self):
        """下移字幕（与后一条交换并自动调整时间戳）"""
        row = self.subtitle_table.currentIndex().row()
        if row < 0 or row >= len(self.subtitle_list) - 1:
            return
        self._swap_subtitles(row, row + 1)

    def _swap_subtitles(self, a: int, b: int):
        """交换两个字幕条目的文本和时间戳"""
        sub_a = self.subtitle_list[a]
        sub_b = self.subtitle_list[b]
        # 交换文本
        sub_a["text"], sub_b["text"] = sub_b["text"], sub_a["text"]
        # 时间戳不变（文本换到新的时间段）
        # 刷新
        self.subtitle_model.set_subtitles(self.subtitle_list)
        self.subtitle_renderer.set_subtitles(self.subtitle_list)
        # 保持选中行
        self.subtitle_table.selectRow(b)
        self._refresh_subtitle_display()

    def _insert_after_current(self):
        """在当前字幕之后插入新字幕，按字数比例分割时间"""
        row = self.subtitle_table.currentIndex().row()
        if row < 0 or row >= len(self.subtitle_list):
            # 无选中，回退到普通添加
            self._add_subtitle()
            return

        text, ok = QInputDialog.getMultiLineText(
            self, "插入字幕", "请输入新字幕文本:", ""
        )
        if not ok or not text.strip():
            return
        text = text.strip()

        sub = self.subtitle_list[row]
        old_start = sub["start"]
        old_end = sub["end"]
        old_text = sub.get("text", "")

        # 按字数比例分割时间
        old_chars = len(old_text) if old_text else 1
        new_chars = len(text)
        total_chars = old_chars + new_chars
        split_point = old_start + (old_end - old_start) * (old_chars / total_chars)

        # 缩短当前字幕的结束时间（文本保持不变）
        sub["end"] = round(split_point, 2)

        # 创建新字幕
        new_entry = {
            "text": text,
            "start": round(split_point, 2),
            "end": old_end,
            "id": len(self.subtitle_list),
        }
        self.subtitle_list.insert(row + 1, new_entry)
        # 重新分配 ID
        for i, s in enumerate(self.subtitle_list):
            s["id"] = i

        self.subtitle_model.set_subtitles(self.subtitle_list)
        self.subtitle_renderer.set_subtitles(self.subtitle_list)
        self.subtitle_table.selectRow(row + 1)
        self._refresh_subtitle_display()
        self._set_status(f"已在第{row+1}条后插入新字幕")

    def _run_ffsubsync(self):
        """运行 FFsubsync 风格 DTW 字幕-音频对齐"""
        if not self.subtitle_list:
            QMessageBox.warning(self, "提示", "没有字幕可同步，请先进行语音识别")
            return
        if not self.current_audio_path or not os.path.exists(self.current_audio_path):
            QMessageBox.warning(self, "提示", "音频文件不可用，请重新加载视频")
            return

        self._set_status("正在运行 FFsubsync 对齐...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        # 使用 QThread 在后台运行
        self._ffsync_worker = _FFSyncWorker(self.current_audio_path, self.subtitle_list)
        self._ffsync_worker.finished.connect(self._on_ffsync_done)
        self._ffsync_worker.start()

    def _on_ffsync_done(self, result, error):
        """FFsubsync 对齐完成回调"""
        self.progress_bar.setVisible(False)
        if error:
            logger.error("FFsubsync 对齐失败: %s", error)
            self._set_status("FFsubsync 对齐失败")
            QMessageBox.critical(self, "错误", f"FFsubsync 对齐失败:\n{error}")
        elif result and result != self.subtitle_list:
            self.subtitle_list = result
            self.subtitle_model.set_subtitles(self.subtitle_list)
            self.subtitle_renderer.set_subtitles(self.subtitle_list)
            self._refresh_subtitle_display()
            self._set_status(f"FFsubsync 对齐完成: {len(self.subtitle_list)} 条字幕")
            QMessageBox.information(self, "完成",
                f"FFsubsync 对齐完成。\n已同步 {len(self.subtitle_list)} 条字幕。")
        else:
            self._set_status("FFsubsync 对齐完成（无需调整）")
            QMessageBox.information(self, "完成", "字幕已对齐，无需调整。")

    def _refresh_subtitle_display(self):
        """刷新字幕显示（样式/内容变更后）"""
        if self.current_video_path:
            self.video_widget.refresh_current_frame()

    @staticmethod
    def _split_long_subtitles(subtitle_list: list, max_chars: int = 15) -> list:
        """将字符数超过 max_chars 的字幕条目按时间比例拆分

        每个拆分后的段落保证 ≤ max_chars 字符。
        """
        result = []
        for sub in subtitle_list:
            text = sub.get("text", "").strip()
            if len(text) <= max_chars:
                result.append(sub)
                continue

            start = sub.get("start", 0.0)
            end = sub.get("end", 0.0)
            duration = end - start

            # 按 max_chars 拆分文本
            segments = []
            remaining = text
            while len(remaining) > max_chars:
                # 在 max_chars 附近找最合适的断点（标点优先）
                chunk = remaining[:max_chars]
                # 向前查找标点位置
                best = max_chars
                for punct in '。！？；，.!?;, ':
                    pos = chunk.rfind(punct)
                    if pos > max_chars // 2 and pos < best:
                        best = pos + 1  # 包含标点在当前段
                if best < max_chars and best > max_chars // 2:
                    segments.append(remaining[:best].strip())
                    remaining = remaining[best:].strip()
                else:
                    # 无合适断点，直接切 max_chars
                    segments.append(remaining[:max_chars].strip())
                    remaining = remaining[max_chars:].strip()

            if remaining:
                segments.append(remaining.strip())

            # 按字数比例分配时间
            total_chars = sum(len(s) for s in segments)
            if total_chars <= 0:
                total_chars = 1

            char_offset = 0.0
            for i, seg in enumerate(segments):
                seg_len = len(seg)
                seg_start = start + duration * (char_offset / total_chars)
                seg_end = start + duration * ((char_offset + seg_len) / total_chars)
                char_offset += seg_len
                result.append({
                    "text": seg,
                    "start": round(seg_start, 2),
                    "end": round(seg_end, 2),
                    "id": len(result),
                })

        # 重新分配 ID
        for i, s in enumerate(result):
            s["id"] = i
        return result

    # ==================== 信号处理 ====================

    def _on_progress(self, percent: int, message: str):
        """处理进度回调"""
        self.progress_bar.setValue(percent)
        self._set_status(message)

    def _on_video_position_changed(self, time_sec: float):
        """视频播放位置变化"""
        # 高亮当前字幕行
        for i, sub in enumerate(self.subtitle_list):
            if sub["start"] <= time_sec <= sub["end"]:
                self.subtitle_model.set_active_row(i)
                # 自动滚动到当前行
                self.subtitle_table.scrollTo(
                    self.subtitle_model.index(i, 0),
                    self.subtitle_table.PositionAtCenter
                )
                break
        else:
            self.subtitle_model.set_active_row(-1)

    def _on_subtitle_time_changed(self, time_sec: float):
        """用于字幕渲染的时间变化"""
        pass  # 字幕渲染由 VideoWidget 内部处理

    def _on_subtitle_selected(self, row: int, start_time: float):
        """字幕表格行被选中"""
        self.video_widget.seek(start_time)
        self.video_widget.pause()

    def _on_subtitle_edited(self):
        """字幕编辑完成（表格内编辑立即生效）"""
        self.subtitle_list = self.subtitle_model.get_all_subtitles()
        self.subtitle_renderer.set_subtitles(self.subtitle_list)
        self._refresh_subtitle_display()

    def _set_status(self, message: str, timeout: int = 0):
        """设置状态栏消息"""
        self.status_label.setText(message)
        if timeout > 0:
            QTimer.singleShot(timeout, lambda: self.status_label.setText("就绪"))

    def _update_memory_label(self):
        """更新内存显示"""
        try:
            mb = self.memory_manager.get_memory_usage_mb()
            self.memory_label.setText(f"内存: {mb:.0f} MB")
        except Exception:
            pass

    # ==================== 窗口事件 ====================

    def closeEvent(self, event):
        """关闭窗口事件"""
        logger.info("正在关闭应用...")

        # 停止处理
        self._stop_processing()

        # 停止视频
        self.video_widget.close()

        # 关闭线程池
        self.worker_pool.shutdown(wait=False)

        # 卸载模型
        if self.asr_recognizer.is_loaded:
            self.asr_recognizer.unload_model()

        # 清理临时文件
        if self.config.get("performance", {}).get("temp_cleanup_on_exit", True):
            self.memory_manager.cleanup_all()

        # 保存配置
        self._save_config()

        event.accept()
        logger.info("应用已关闭")


class _AudioExtractThread(QThread):
    """音频提取线程 — 在后台运行 ffmpeg 提取，避免阻塞 UI"""

    audio_ready = pyqtSignal(str, str)  # audio_path, error_message

    def __init__(self, parser, video_path: str, parent=None):
        super().__init__(parent)
        self.parser = parser
        self.video_path = video_path

    def run(self):
        try:
            audio_path = self.parser.extract_audio(self.video_path)
            self.audio_ready.emit(audio_path, "")
        except Exception as e:
            self.audio_ready.emit("", str(e))


class _ExportWorker(QThread):
    """视频导出工作线程 — 多线程并行渲染 + ffmpeg 编码"""
    progress = pyqtSignal(int)
    finished_export = pyqtSignal(str, int, str)

    def __init__(self, video_path, output_path, subtitle_list, subtitle_renderer,
                 display_scale=1.0, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self.output_path = output_path
        self.subtitle_list = subtitle_list
        self.renderer = subtitle_renderer
        self.display_scale = display_scale

    def run(self):
        import cv2
        import subprocess
        import psutil
        from concurrent.futures import ThreadPoolExecutor
        import copy

        try:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                self.finished_export.emit("", 0, "无法打开视频文件")
                return

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            avail_mb = psutil.virtual_memory().available / (1024 * 1024)
            num_workers = min(6, max(1, int(avail_mb / 300)), os.cpu_count() or 4)

            ffmpeg_cmd = [
                "ffmpeg", "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{width}x{height}", "-pix_fmt", "bgr24",
                "-r", str(fps), "-i", "-",
                "-i", self.video_path,
                "-map", "0:v", "-map", "1:a?",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest", self.output_path,
            ]

            proc = subprocess.Popen(
                ffmpeg_cmd, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

            # 读帧 + 并行渲染 + 写入
            batch_size = num_workers * 30  # 每批帧数
            frame_idx = 0

            # 为导出创建独立渲染器（带显示缩放），避免多线程共享状态冲突
            import copy
            export_style = copy.deepcopy(self.renderer.style)
            ds = self.display_scale
            if ds != 1.0:
                export_style.font_size = int(export_style.font_size * ds)
                export_style.outline_width = max(1, int(export_style.outline_width * ds))
                export_style.margin_bottom = int(export_style.margin_bottom * ds)

            export_renderer = type(self.renderer)({})
            export_renderer.style = export_style
            export_renderer.set_subtitles(self.subtitle_list)
            export_renderer._load_font()

            def render_one(args):
                i, frame = args
                try:
                    return i, export_renderer.render_frame(frame, i / fps)
                except Exception:
                    return i, frame

            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                pending = []  # (start_idx, futures_list)
                frames_buffer = []

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames_buffer.append((frame_idx, frame))
                    frame_idx += 1

                    if len(frames_buffer) >= batch_size:
                        # 并行渲染
                        results = dict(pool.map(render_one, frames_buffer))
                        # 按顺序写入
                        for i in range(len(frames_buffer)):
                            rendered = results.get(frames_buffer[i][0])
                            if rendered is not None:
                                proc.stdin.write(rendered.tobytes())
                        pct = min(99, int(100 * frame_idx / max(1, total_frames)))
                        self.progress.emit(pct)
                        frames_buffer = []

                # 剩余帧
                if frames_buffer:
                    results = dict(pool.map(render_one, frames_buffer))
                    for fi, (fidx, _frame) in enumerate(frames_buffer):
                        rendered = results.get(fidx)
                        if rendered is not None:
                            proc.stdin.write(rendered.tobytes())

            proc.stdin.close()
            proc.wait(timeout=300)
            cap.release()
            self.progress.emit(100)
            self.finished_export.emit(self.output_path, frame_idx, "")

        except Exception as e:
            import traceback
            self.finished_export.emit("", 0, f"{e}\n{traceback.format_exc()}")


class _FFSyncWorker(QThread):
    """FFsubsync 对齐工作线程"""
    finished = pyqtSignal(object, str)  # result, error

    def __init__(self, audio_path, subtitles, parent=None):
        super().__init__(parent)
        self.audio_path = audio_path
        self.subtitles = subtitles

    def run(self):
        try:
            from utils.audio_utils import AudioAnalyzer
            aligner = AudioAnalyzer(sample_rate=16000)
            result = aligner.ffsubsync_align(self.audio_path, self.subtitles)
            self.finished.emit(result, "")
        except Exception as e:
            import traceback
            self.finished.emit(None, f"{e}\n{traceback.format_exc()}")


class _ModelLoaderThread(QThread):
    """模型加载线程 - 使用正确的 QThread 子类模式"""

    load_finished = pyqtSignal(bool, str)

    def __init__(self, recognizer, parent=None):
        super().__init__(parent)
        self.recognizer = recognizer

    def run(self):
        """在子线程中加载模型"""
        try:
            self.recognizer.load_model()
            self.load_finished.emit(True, "")
        except Exception as e:
            error_msg = str(e)
            logger.error(f"模型加载失败: {error_msg}")
            self.load_finished.emit(False, error_msg)
