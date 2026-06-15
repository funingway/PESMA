"""视频播放控件 - OpenCV 帧绘制 + sounddevice 音频播放 + 字幕叠加
字幕作为独立 QLabel 图层覆盖在视频上方，与视频帧互不干扰。
"""
from __future__ import annotations
import os
import time
import logging
import threading
from typing import Optional, TYPE_CHECKING

import numpy as np
if TYPE_CHECKING:
    import cv2
    import sounddevice as sd
from PyQt5.QtCore import (Qt, QThread, pyqtSignal, QRectF, QPoint, QRect)
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QSlider, QLabel, QGraphicsView,
                             QGraphicsScene, QSizePolicy)
from PyQt5.QtGui import (QImage, QPixmap, QPainter)

logger = logging.getLogger("IASRSystem")


class FrameLoader(QThread):
    """帧加载线程 - 从视频文件顺序读取帧"""

    frame_loaded = pyqtSignal(np.ndarray, float)
    video_finished = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._video_path: str = ""
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._paused = False
        self._fps: float = 30.0
        self._seek_to: Optional[float] = None
        self._frame_interval: float = 1.0 / 30.0
        self._cap_lock = threading.Lock()  # 保护 VideoCapture 的线程安全访问

    def load_video(self, video_path: str):
        import cv2
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
            if not os.path.exists(video_path):
                logger.error(f"视频文件不存在: {video_path}")
                return
            self._video_path = video_path
            self._cap = cv2.VideoCapture(video_path)
            # CAP_PROP_THREAD_COUNT 并非所有 OpenCV 构建都支持，安全获取属性
            try:
                prop = getattr(cv2, 'CAP_PROP_THREAD_COUNT', None)
                if prop is not None:
                    self._cap.set(prop, 1)
            except Exception:
                pass
            self._fps = self._cap.get(cv2.CAP_PROP_FPS)
            if self._fps <= 0 or self._fps > 120:
                self._fps = 30.0
            self._frame_interval = 1.0 / self._fps

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_interval(self) -> float:
        return self._frame_interval

    def seek(self, time_sec: float):
        self._seek_to = time_sec

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False

    def stop(self):
        self._running = False
        # 仅在线程已启动时才等待（避免 Windows 上 wait() 对未启动线程挂起）
        if self.isRunning():
            self.wait(2000)

    def run(self):
        """持续读取帧并发射信号，由 VideoWidget 根据音频时钟决定显示哪一帧"""
        import cv2
        with self._cap_lock:
            has_cap = self._cap is not None and self._cap.isOpened()
        if not has_cap:
            return
        self._running = True

        while self._running:
            # 处理 seek 请求
            if self._seek_to is not None:
                seek_target = self._seek_to
                self._seek_to = None
                with self._cap_lock:
                    self._cap.set(cv2.CAP_PROP_POS_MSEC, seek_target * 1000.0)
                    for _ in range(3):
                        self._cap.read()

            if self._paused:
                self.msleep(10)
                continue

            with self._cap_lock:
                ret, frame = self._cap.read()
                if ret:
                    timestamp = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            if not ret:
                self.video_finished.emit()
                break

            # 发射帧（VideoWidget 根据音频位置筛选）
            self.frame_loaded.emit(frame, timestamp)
            # 少量休眠避免 100% CPU
            self.msleep(2)

        self._running = False

    def get_total_frames(self) -> int:
        import cv2
        with self._cap_lock:
            if self._cap is not None:
                return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return 0

    def get_duration(self) -> float:
        with self._cap_lock:
            if self._cap is not None and self._fps > 0:
                frames = self.get_total_frames()
                if frames > 0:
                    return frames / self._fps
        return 0.0

    def get_frame_at_position(self, time_sec: float) -> Optional[np.ndarray]:
        import cv2
        with self._cap_lock:
            if self._cap is None:
                return None
            saved_pos = self._cap.get(cv2.CAP_PROP_POS_MSEC)
            self._cap.set(cv2.CAP_PROP_POS_MSEC, time_sec * 1000.0)
            ret, frame = self._cap.read()
            if not ret:
                self._cap.set(cv2.CAP_PROP_POS_MSEC, saved_pos)
                ret, frame = self._cap.read()
        return frame if ret else None

    def __del__(self):
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()


class AudioPlayer:
    """基于 sounddevice 的音频播放器 - 支持播放/暂停/跳转"""

    def __init__(self):
        self._audio_data: Optional[np.ndarray] = None
        self._sample_rate: int = 44100
        self._stream: Optional[sd.OutputStream] = None
        self._play_pos: int = 0
        self._playing: bool = False
        self._lock = threading.Lock()
        self._stream_start_time: float = 0.0

    def load_audio(self, wav_path: str):
        self.stop()
        try:
            import soundfile as sf
            data, sr = sf.read(wav_path, dtype='float32')
            if data.ndim > 1:
                data = data.mean(axis=1)
            with self._lock:
                self._audio_data = data
                self._sample_rate = sr
                self._play_pos = 0
            logger.info(f"音频已加载: {len(data)/sr:.1f}s, {sr}Hz")
            return True
        except Exception as e:
            logger.error(f"音频加载失败: {e}")
            return False

    @property
    def is_loaded(self) -> bool:
        return self._audio_data is not None

    @property
    def duration(self) -> float:
        if self._audio_data is not None and self._sample_rate > 0:
            return len(self._audio_data) / self._sample_rate
        return 0.0

    def play(self):
        if self._audio_data is None:
            return
        with self._lock:
            if self._playing:
                return
            self._playing = True
            self._stream_start_time = time.perf_counter()
            self._start_stream()

    def _start_stream(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
        import sounddevice as sd
        def callback(outdata, frames, timing, status):
            if status:
                logger.debug(f"音频回调状态: {status}")
            with self._lock:
                if not self._playing:
                    outdata.fill(0)
                    return
                if self._audio_data is None:
                    outdata.fill(0)
                    return
                start = self._play_pos
                end = min(start + frames, len(self._audio_data))
                if start >= len(self._audio_data):
                    outdata.fill(0)
                    self._playing = False
                    return
                n = end - start
                outdata[:n, 0] = self._audio_data[start:end]
                if n < frames:
                    outdata[n:, 0] = 0.0
                self._play_pos = end
        try:
            self._stream = sd.OutputStream(
                samplerate=self._sample_rate,
                channels=1,
                callback=callback,
                finished_callback=self._on_stream_finished,
            )
            self._stream.start()
        except Exception as e:
            logger.error(f"音频流启动失败: {e}")
            self._playing = False

    def _on_stream_finished(self):
        with self._lock:
            self._playing = False

    def pause(self):
        with self._lock:
            self._playing = False
        self._stop_stream()

    def _stop_stream(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def stop(self):
        with self._lock:
            self._playing = False
            self._play_pos = 0
        self._stop_stream()

    def seek(self, time_sec: float):
        with self._lock:
            if self._audio_data is None:
                return
            max_pos = len(self._audio_data)
            pos = int(time_sec * self._sample_rate)
            self._play_pos = max(0, min(pos, max_pos))
            if self._playing:
                self._stop_stream()
                self._stream_start_time = time.perf_counter()
                self._start_stream()

    def get_position(self) -> float:
        with self._lock:
            if self._audio_data is None:
                return 0.0
            return self._play_pos / self._sample_rate

    def close(self):
        self.stop()
        with self._lock:
            self._audio_data = None


class DraggableSubtitleLabel(QLabel):
    """字幕标签 — 支持竖直位置拖拽 + 尺寸调整，水平强制居中"""

    MIN_W, MIN_H = 200, 24
    MAX_W, MAX_H = 3000, 400

    def __init__(self, parent=None):
        super().__init__(parent)
        self._dragging = False
        self._drag_start = QPoint()
        self._pos_start = QPoint()
        self._pos_mode = False   # 竖直位置调整中
        self._size_mode = False  # 尺寸调整中
        self._base_font_size = 24
        self._base_height = 60
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(self.MIN_W, self.MIN_H)
        self.setMaximumSize(self.MAX_W, self.MAX_H)
        self.hide()

    def set_pos_mode(self, enabled: bool):
        """进入/退出位置调整模式（仅竖直方向拖拽）"""
        self._pos_mode = enabled
        self._size_mode = False
        self._apply_mode_style()

    def set_size_mode(self, enabled: bool):
        """进入/退出尺寸调整模式"""
        self._size_mode = enabled
        self._pos_mode = False
        self._apply_mode_style()

    def set_edit_off(self):
        self._pos_mode = False
        self._size_mode = False
        self._dragging = False
        self.setCursor(Qt.ArrowCursor)
        self.setStyleSheet(self.styleSheet().replace(
            "border: 2px dashed rgba(74,144,217,180);", "").replace(
            "border: 2px dashed rgba(255,140,50,200);", ""))

    def _apply_mode_style(self):
        if self._pos_mode:
            self.setCursor(Qt.SizeVerCursor)
            self.setStyleSheet(self.styleSheet().rstrip() +
                "border: 2px dashed rgba(74,144,217,180);")
        elif self._size_mode:
            self.setCursor(Qt.SizeVerCursor)
            self.setStyleSheet(self.styleSheet().rstrip() +
                "border: 2px dashed rgba(255,140,50,200);")
        else:
            self.set_edit_off()

    def set_base_font_size(self, size: int):
        self._base_font_size = size
        self._base_height = self.height() if self.height() > 0 else 60

    def _update_font_from_size(self):
        if self._base_height > 0:
            ratio = self.height() / self._base_height
            new_size = max(12, min(96, int(self._base_font_size * ratio)))
            font = self.font()
            font.setPointSize(new_size)
            self.setFont(font)

    # --- 鼠标事件：位置模式=仅竖直拖拽，尺寸模式=上下边缘缩放 ---

    def mousePressEvent(self, event):
        if (not self._pos_mode and not self._size_mode) or event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self._drag_start = event.globalPos()
        self._pos_start = self.pos()
        self._dragging = True
        if self._pos_mode:
            self.setCursor(Qt.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event):
        if self._dragging:
            delta = event.globalPos() - self._drag_start
            if self._pos_mode:
                # 仅竖直移动，X 不变
                new_y = self._pos_start.y() + delta.y()
                self.move(self.x(), new_y)
            elif self._size_mode:
                # 上下方向改变高度（向上=缩小，向下=放大）
                new_h = self.height() + delta.y()
                new_h = max(self.MIN_H, min(self.MAX_H, new_h))
                self.resize(self.width(), new_h)
                self._update_font_from_size()
                # 重置基准，避免下次漂移
                self._drag_start = event.globalPos()
            self._mode_changed_callback()
            event.accept()
        elif self._pos_mode or self._size_mode:
            super().mouseMoveEvent(event)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._dragging:
            self._dragging = False
            self._base_height = self.height()
            if self._pos_mode:
                self.setCursor(Qt.SizeVerCursor)
            self._mode_changed_callback()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if self._pos_mode or self._size_mode:
            delta = event.angleDelta().y()
            new_h = self.height() + (10 if delta > 0 else -10)
            new_h = max(self.MIN_H, min(self.MAX_H, new_h))
            self.resize(self.width(), new_h)
            self._update_font_from_size()
            self._base_height = self.height()
            self._mode_changed_callback()
            event.accept()
        else:
            super().wheelEvent(event)

    # 回调：每次位置/尺寸变更时立即通知 VideoWidget 保存偏移
    _mode_changed_callback = lambda self: None


class VideoWidget(QWidget):
    """视频播放器控件 - 音频+视频同步 + 独立字幕图层"""

    position_changed = pyqtSignal(float)
    subtitle_time_changed = pyqtSignal(float)
    frame_ready = pyqtSignal(np.ndarray, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()

        # 帧加载器
        self._frame_loader = FrameLoader(self)
        self._frame_loader.frame_loaded.connect(self._on_frame_loaded)
        self._frame_loader.video_finished.connect(self._on_video_finished)

        # 音频播放器
        self._audio_player = AudioPlayer()

        # 状态
        self._current_frame: Optional[np.ndarray] = None
        self._current_time: float = 0.0
        self._is_playing: bool = False
        self._video_loaded: bool = False
        self._duration: float = 0.0
        self._audio_muted: bool = False
        self._subtitle_renderer = None
        self._updating_slider: bool = False
        self._was_playing: bool = False
        self._current_audio_path: str = ""
        self._edit_mode = False

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # === 视频+字幕容器（两个独立图层） ===
        video_container = QWidget()
        video_container.setStyleSheet("background-color: #1a1a1a;")
        # 使用绝对定位实现图层叠加
        container_layout = QVBoxLayout(video_container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(0)

        # 图层 1: 视频画面
        self._scene = QGraphicsScene(self)
        self._view = QGraphicsView(self._scene)
        self._view.setRenderHint(QPainter.SmoothPixmapTransform)
        self._view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._view.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._view.setDragMode(QGraphicsView.NoDrag)
        self._view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._view.setStyleSheet("background-color: #1a1a1a; border: none;")
        container_layout.addWidget(self._view, 1)

        # 图层 2: 字幕标签（绝对定位在容器上方）
        self._subtitle_label = DraggableSubtitleLabel(video_container)
        self._subtitle_label.setStyleSheet(
            "color: white; font-size: 24px; font-weight: bold; "
            "background-color: rgba(0,0,0,120); "
            "border-radius: 6px; padding: 8px 16px;"
        )
        self._subtitle_label.hide()

        layout.addWidget(video_container, 1)

        # 工具栏按钮行
        toolbar_layout = QHBoxLayout()

        # 字幕开关按钮
        self._subtitle_toggle_btn = QPushButton("👁 字幕")
        self._subtitle_toggle_btn.setCheckable(True)
        self._subtitle_toggle_btn.setChecked(True)
        self._subtitle_toggle_btn.clicked.connect(self._toggle_subtitle_overlay)
        self._subtitle_toggle_btn.setToolTip("显示/隐藏字幕图层")
        toolbar_layout.addWidget(self._subtitle_toggle_btn)

        # 位置调整按钮（竖直方向，水平强制居中）
        self._pos_mode_btn = QPushButton("↕ 位置")
        self._pos_mode_btn.setFixedHeight(28)
        self._pos_mode_btn.setStyleSheet(
            "QPushButton { background-color: rgba(74,144,217,200); color: white; "
            "border-radius: 4px; padding: 4px 12px; font-size: 12px; }"
            "QPushButton:hover { background-color: rgba(53,122,189,220); }"
            "QPushButton:checked { background-color: rgba(40,167,69,220); }"
        )
        self._pos_mode_btn.setCheckable(True)
        self._pos_mode_btn.clicked.connect(self._toggle_pos_mode)
        self._pos_mode_btn.setVisible(False)
        toolbar_layout.addWidget(self._pos_mode_btn)

        # 尺寸调整按钮
        self._size_mode_btn = QPushButton("🔤 大小")
        self._size_mode_btn.setFixedHeight(28)
        self._size_mode_btn.setStyleSheet(
            "QPushButton { background-color: rgba(255,140,50,200); color: white; "
            "border-radius: 4px; padding: 4px 12px; font-size: 12px; }"
            "QPushButton:hover { background-color: rgba(220,110,30,220); }"
            "QPushButton:checked { background-color: rgba(40,167,69,220); }"
        )
        self._size_mode_btn.setCheckable(True)
        self._size_mode_btn.clicked.connect(self._toggle_size_mode)
        self._size_mode_btn.setVisible(False)
        toolbar_layout.addWidget(self._size_mode_btn)

        toolbar_layout.addStretch()
        layout.addLayout(toolbar_layout)

        # 控制栏
        control_layout = QHBoxLayout()

        self._play_btn = QPushButton("▶")
        self._play_btn.setFixedSize(36, 36)
        self._play_btn.clicked.connect(self._on_play_pause)
        self._play_btn.setEnabled(False)
        self._play_btn.setToolTip("播放/暂停")
        control_layout.addWidget(self._play_btn)

        self._time_label = QLabel("00:00:00 / 00:00:00")
        self._time_label.setStyleSheet("color: #ccc; font-size: 12px;")
        self._time_label.setFixedWidth(200)
        control_layout.addWidget(self._time_label)

        self._progress_slider = QSlider(Qt.Horizontal)
        self._progress_slider.setRange(0, 10000)
        self._progress_slider.setEnabled(False)
        self._progress_slider.sliderPressed.connect(self._on_slider_pressed)
        self._progress_slider.sliderReleased.connect(self._on_slider_released)
        self._progress_slider.setStyleSheet("""
            QSlider::groove:horizontal { height: 6px; background: #333; border-radius: 3px; }
            QSlider::sub-page:horizontal { background: #4a90d9; border-radius: 3px; }
            QSlider::handle:horizontal { width: 14px; height: 14px; margin: -4px 0;
                border-radius: 7px; background: #fff; }
        """)
        control_layout.addWidget(self._progress_slider, 1)

        self._volume_btn = QPushButton("🔊")
        self._volume_btn.setFixedSize(36, 36)
        self._volume_btn.clicked.connect(self._toggle_mute)
        self._volume_btn.setToolTip("静音/取消静音")
        control_layout.addWidget(self._volume_btn)

        self._volume_slider = QSlider(Qt.Horizontal)
        self._volume_slider.setRange(0, 100)
        self._volume_slider.setValue(80)
        self._volume_slider.setFixedWidth(100)
        self._volume_slider.valueChanged.connect(self._on_volume_changed)
        control_layout.addWidget(self._volume_slider)

        layout.addLayout(control_layout)

    def set_subtitle_renderer(self, renderer):
        self._subtitle_renderer = renderer

    # ==================== 视频加载 ====================

    def load_video(self, video_path: str):
        # 停止旧播放（不阻塞主线程）
        self._is_playing = False
        self._video_loaded = False
        self._frame_loader._running = False

        # 直接用 cv2 获取初始帧和视频属性（绕过 QThread 避免死锁）
        import cv2
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or fps > 120:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._duration = total_frames / fps if fps > 0 else 0.0
        ret, frame = cap.read()
        if ret:
            self._current_frame = frame
            self._display_frame(frame)
        cap.release()

        # 再用 FrameLoader 初始化（用于后续播放）
        self._frame_loader.load_video(video_path)

        self._video_loaded = True
        self._current_time = 0.0
        self._is_playing = False
        self._play_btn.setEnabled(True)
        self._progress_slider.setEnabled(True)
        self._progress_slider.setValue(0)
        self._update_time_label()

    def load_audio(self, audio_path: str):
        self._current_audio_path = audio_path
        if os.path.exists(audio_path):
            self._audio_player.load_audio(audio_path)
            logger.info(f"音频播放器已加载: {audio_path}")
        else:
            logger.warning(f"音频文件不存在: {audio_path}")

    def _show_initial_frame(self, video_path: str):
        frame = self._frame_loader.get_frame_at_position(0.0)
        if frame is not None:
            self._current_frame = frame
            self._display_frame(frame)

    # ==================== 播放控制 ====================

    def play(self):
        if not self._video_loaded:
            return
        self._is_playing = True
        if self._audio_player.is_loaded and not self._audio_muted:
            self._audio_player.seek(self._current_time)
            self._audio_player.play()
        if self._frame_loader.isRunning():
            self._frame_loader.resume()
        else:
            self._frame_loader.start()
        self._play_btn.setText("⏸")

    def pause(self):
        self._audio_player.pause()
        self._frame_loader.pause()
        self._is_playing = False
        self._play_btn.setText("▶")

    def seek(self, time_sec: float):
        time_sec = max(0.0, min(time_sec, self._duration))
        self._current_time = time_sec
        if self._audio_player.is_loaded:
            self._audio_player.seek(time_sec)
        self._frame_loader.seek(time_sec)
        frame = self._frame_loader.get_frame_at_position(time_sec)
        if frame is not None:
            self._current_frame = frame
            self._display_frame(frame)
            self._update_subtitle_label(time_sec)
        self._update_time_label()
        if self._duration > 0:
            sv = int((time_sec / self._duration) * 10000)
            self._progress_slider.blockSignals(True)
            self._progress_slider.setValue(sv)
            self._progress_slider.blockSignals(False)
        self.position_changed.emit(time_sec)
        self.subtitle_time_changed.emit(time_sec)

    def _on_play_pause(self):
        if not self._video_loaded:
            return
        if self._is_playing:
            self.pause()
        else:
            self.play()

    def _toggle_mute(self):
        self._audio_muted = not self._audio_muted
        if self._audio_muted:
            self._audio_player.pause()
        elif self._is_playing:
            self._audio_player.play()
        self._volume_btn.setText("🔇" if self._audio_muted else "🔊")

    def _on_volume_changed(self, value: int):
        pass

    # ==================== 帧加载回调 ====================

    def _on_frame_loaded(self, frame: np.ndarray, timestamp: float):
        # 音视频同步：以音频时钟为主时钟
        if self._audio_player.is_loaded and self._audio_player._playing:
            # 获取音频播放位置（主时钟）
            audio_pos = self._audio_player.get_position()
            # 仅当帧时间戳与音频位置接近时才显示（容差 2 帧）
            frame_tolerance = 2.0 / max(self._frame_loader.fps, 1)
            if abs(timestamp - audio_pos) > frame_tolerance:
                # 跳跃过大，seek 到音频位置
                if abs(timestamp - audio_pos) > 0.5:
                    self._frame_loader._seek_to = audio_pos
                return
            # 使用音频位置作为当前时间
            display_time = audio_pos
        else:
            display_time = timestamp

        self._current_frame = frame
        self._current_time = display_time

        # 显示帧
        self._display_frame(frame)

        # 更新字幕标签（使用显示时间）
        self._update_subtitle_label(display_time)

        self.position_changed.emit(display_time)
        self.frame_ready.emit(frame, display_time)

        if self._duration > 0:
            sv = int((display_time / self._duration) * 10000)
            self._progress_slider.blockSignals(True)
            self._progress_slider.setValue(min(sv, 10000))
            self._progress_slider.blockSignals(False)

        self._update_time_label()

    def _display_frame(self, frame: np.ndarray):
        import cv2
        if frame is None:
            return
        view_rect = self._view.viewport().rect()
        view_w, view_h = view_rect.width(), view_rect.height()
        # 回退：viewport 可能尚未布局完成
        if view_w <= 0 or view_h <= 0:
            view_w = self._view.width()
            view_h = self._view.height()
        if view_w <= 0 or view_h <= 0:
            return
        frame_h, frame_w = frame.shape[:2]
        scale = min(view_w / frame_w, view_h / frame_h)
        new_w, new_h = int(frame_w * scale), int(frame_h * scale)

        if new_w > 0 and new_h > 0:
            frame_resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            frame_resized = frame

        rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        # 确保数据连续（避免 numpy 非连续数组导致 QImage segfault）
        if not rgb.flags['C_CONTIGUOUS']:
            rgb = rgb.copy()
        h, w, ch = rgb.shape
        q_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        # 保持 rgb 引用直到 pixmap 创建完成（QPixmap 会复制数据）

        # scene.clear() now safe — subtitle is a QLabel widget, not a QGraphicsItem
        self._scene.clear()
        self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self._view.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)

    # ==================== 字幕图层 ====================

    def _update_subtitle_label(self, time_sec: float):
        """更新字幕标签内容（独立图层）"""
        if self._subtitle_renderer is None:
            return
        if not self._subtitle_toggle_btn.isChecked():
            self._subtitle_label.hide()
            return

        # 检查是否有字幕
        subtitles = self._subtitle_renderer.get_subtitles()
        if not subtitles:
            self._subtitle_label.hide()
            self._pos_mode_btn.setVisible(False)
            self._size_mode_btn.setVisible(False)
            return

        self._pos_mode_btn.setVisible(True)
        self._size_mode_btn.setVisible(True)

        # 获取当前时间应显示的字幕
        subtitle = self._subtitle_renderer.get_current_subtitle(time_sec)
        if subtitle is None or not subtitle.text:
            self._subtitle_label.hide()
            return

        # 更新文本
        self._subtitle_label.setText(subtitle.text)

        # 应用样式
        style = self._subtitle_renderer.style
        font_size = max(12, int(style.font_size * style.scale))
        color_hex = "#{:02x}{:02x}{:02x}".format(*style.color)
        bg = style.background_color
        bg_rgba = "rgba({},{},{},{})".format(bg[0], bg[1], bg[2],
                                              max(0, min(255, bg[3])))

        # 解析字体：确保 QLabel 和 PIL 使用同一字体
        font_family = style.font_path
        if os.path.exists(font_family):
            # 文件路径 → 注册到 Qt 并获取族名
            from PyQt5.QtGui import QFontDatabase
            fid = QFontDatabase.addApplicationFont(font_family)
            if fid >= 0:
                families = QFontDatabase.applicationFontFamilies(fid)
                if families:
                    font_family = families[0]
        self._subtitle_label.setStyleSheet(
            f"color: {color_hex}; "
            f"font-size: {font_size}px; font-weight: bold; "
            f"font-family: \"{font_family}\"; "
            f"background-color: {bg_rgba}; "
            f"border-radius: 6px; padding: 8px 16px;"
        )
        self._subtitle_label.set_base_font_size(font_size)

        # 定位：相对于视频画面（非显示控件），底部 20px，水平居中
        container = self._subtitle_label.parent()
        if container and self._current_frame is not None:
            cw = container.width()
            ch = container.height()
            frame_h, frame_w = self._current_frame.shape[:2]

            # 计算视频在容器中的实际显示区域（fitInView 保持等比缩放）
            scale = min(cw / frame_w, ch / frame_h)
            video_display_w = int(frame_w * scale)
            video_display_h = int(frame_h * scale)
            # 视频区域在容器中的偏移（居中后的 letterbox）
            video_offset_x = (cw - video_display_w) // 2
            video_offset_y = (ch - video_display_h) // 2

            # 字幕宽度 = 视频显示宽度
            label_w = video_display_w
            self._subtitle_label.setMaximumWidth(label_w)
            self._subtitle_label.setFixedWidth(label_w)
            self._subtitle_label.adjustSize()
            lh = self._subtitle_label.height()

            # 字幕位置：视频区域底部 + 20px 上移（在视频内部）
            default_y = video_offset_y + video_display_h - lh - 20
            # 限制在视频区域内
            y = max(video_offset_y, min(default_y + style.custom_offset_y,
                                        video_offset_y + video_display_h - lh))
            x = video_offset_x  # 与视频左对齐

            self._subtitle_label.move(x, y)

        self._subtitle_label.show()

    def _toggle_subtitle_overlay(self, visible: bool):
        if not visible:
            self._subtitle_label.hide()

    # ==================== 位置/大小调整（立即全局生效） ====================

    def _toggle_pos_mode(self, checked: bool):
        """切换竖直位置调整模式"""
        if checked:
            self._size_mode_btn.setChecked(False)
            self._subtitle_label.set_pos_mode(True)
            self._subtitle_label._mode_changed_callback = self._on_pos_changed
            if self._is_playing:
                self.pause()
        else:
            self._subtitle_label.set_edit_off()
            self._subtitle_label._mode_changed_callback = lambda: None
            self._save_subtitle_offset()

    def _toggle_size_mode(self, checked: bool):
        """切换尺寸调整模式（仅改变高度，宽度保持视频宽）"""
        if checked:
            self._pos_mode_btn.setChecked(False)
            self._subtitle_label.set_size_mode(True)
            self._subtitle_label._mode_changed_callback = self._on_size_changed
            if self._is_playing:
                self.pause()
        else:
            self._subtitle_label.set_edit_off()
            self._subtitle_label._mode_changed_callback = lambda: None
            self._save_subtitle_offset()

    def _on_pos_changed(self):
        """位置变更 → 立即更新全局偏移（相对于视频画面）"""
        if self._subtitle_renderer is None or self._current_frame is None:
            return
        container = self._subtitle_label.parent()
        if container is None:
            return
        cw, ch = container.width(), container.height()
        frame_h, frame_w = self._current_frame.shape[:2]
        scale = min(cw / frame_w, ch / frame_h)
        vh = int(frame_h * scale)
        video_offset_y = (ch - vh) // 2
        # 默认位置：视频底部 - 20px
        default_y = video_offset_y + vh - self._subtitle_label.height() - 20
        actual_y = self._subtitle_label.y()
        self._subtitle_renderer.style.custom_offset_y = actual_y - default_y
        self._subtitle_renderer.style.custom_offset_x = 0

    def _on_size_changed(self):
        """尺寸变更 → 立即更新全局缩放"""
        if self._subtitle_renderer is None:
            return
        ratio = self._subtitle_label.height() / max(self._subtitle_label._base_height, 1)
        self._subtitle_renderer.style.scale = max(0.5, min(3.0, ratio))

    def _save_subtitle_offset(self):
        """保存当前偏移和缩放（按钮取消选中时调用）"""
        self._on_pos_changed()
        self._on_size_changed()

    def refresh_current_frame(self):
        if self._current_frame is not None:
            self._display_frame(self._current_frame)
            self._update_subtitle_label(self._current_time)

    def set_subtitle_visible(self, visible: bool):
        self._subtitle_toggle_btn.setChecked(visible)
        if not visible:
            self._subtitle_label.hide()

    # ==================== 进度条 ====================

    def _on_slider_pressed(self):
        self._updating_slider = True
        self._was_playing = self._is_playing
        if self._was_playing:
            self.pause()

    def _on_slider_released(self):
        self._updating_slider = False
        if self._duration > 0:
            time_sec = (self._progress_slider.value() / 10000.0) * self._duration
            self.seek(time_sec)
        if self._was_playing:
            self.play()

    # ==================== 工具方法 ====================

    def _update_time_label(self):
        self._time_label.setText(
            f"{self._format_time(self._current_time)} / {self._format_time(self._duration)}"
        )

    @staticmethod
    def _format_time(seconds: float) -> str:
        if seconds < 0:
            seconds = 0
        h, m = int(seconds // 3600), int((seconds % 3600) // 60)
        s = int(seconds % 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _on_video_finished(self):
        self._is_playing = False
        self._play_btn.setText("▶")
        self._progress_slider.setValue(10000)

    def _media_stop(self):
        self._audio_player.stop()
        self._frame_loader.stop()

    def _set_status_msg(self, msg: str):
        parent = self.parent()
        while parent is not None:
            if hasattr(parent, '_set_status'):
                parent._set_status(msg, 3000)
                return
            parent = parent.parent()

    def closeEvent(self, event):
        self._media_stop()
        self._audio_player.close()
        super().closeEvent(event)

    @property
    def current_time(self) -> float:
        return self._current_time

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    @property
    def display_scale(self) -> float:
        """显示缩放比 = 视频宽度 / 显示区域宽度。
        导出时用此比例缩放字幕样式以匹配显示效果。"""
        if self._current_frame is None:
            return 1.0
        frame_h, frame_w = self._current_frame.shape[:2]
        container = self._subtitle_label.parent()
        if container is None:
            return 1.0
        cw, ch = container.width(), container.height()
        if cw <= 0 or ch <= 0:
            return 1.0
        scale = min(cw / frame_w, ch / frame_h)
        display_w = int(frame_w * scale)
        if display_w <= 0:
            return 1.0
        return frame_w / display_w
