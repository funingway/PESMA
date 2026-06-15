"""视频解析模块 - 视频文件解析、音频提取、静音检测、切片生成"""
import os
import logging
from typing import List, Optional, Tuple
import threading

from PyQt5.QtCore import QThread, pyqtSignal

from utils.audio_utils import AudioAnalyzer
from utils.memory_manager import get_memory_manager

logger = logging.getLogger("IASRSystem")


class VideoParser:
    """视频解析器：负责视频文件的读取、音频提取和切片"""

    def __init__(self, config: dict):
        self.config = config
        audio_cfg = config.get("audio", {})
        self.audio_analyzer = AudioAnalyzer(
            sample_rate=audio_cfg.get("sample_rate", 16000),
            energy_threshold_ratio=audio_cfg.get("energy_threshold_ratio", 0.03),
            min_silence_len_ms=audio_cfg.get("min_silence_len_ms", 300),
            min_audio_len_ms=audio_cfg.get("min_audio_len_ms", 500),
        )
        self.temp_dir = config.get("paths", {}).get("temp_dir", "./temp")
        self.memory_manager = get_memory_manager(
            config.get("performance", {}).get("max_memory_mb", 4096)
        )
        self._progress_callback = None
        self._cancel_flag = threading.Event()

    def set_progress_callback(self, callback):
        """设置进度回调函数"""
        self._progress_callback = callback

    def cancel(self):
        """取消当前操作"""
        self._cancel_flag.set()

    def reset_cancel(self):
        """重置取消标志"""
        self._cancel_flag.clear()

    def get_video_info(self, video_path: str) -> dict:
        """获取视频信息

        Returns:
            {
                "duration": float,  # 秒
                "fps": float,
                "width": int,
                "height": int,
                "total_frames": int,
                "codec": str,
                "has_audio": bool
            }
        """
        import ffmpeg
        try:
            probe = ffmpeg.probe(video_path)
            video_stream = next(
                (s for s in probe['streams'] if s['codec_type'] == 'video'),
                None
            )
            audio_stream = next(
                (s for s in probe['streams'] if s['codec_type'] == 'audio'),
                None
            )

            info = {
                "duration": float(probe.get('format', {}).get('duration', 0)),
                "fps": 30.0,
                "width": 0,
                "height": 0,
                "total_frames": 0,
                "codec": "unknown",
                "has_audio": audio_stream is not None,
            }

            if video_stream:
                fps_str = video_stream.get('r_frame_rate', '30/1')
                if '/' in fps_str:
                    num, den = fps_str.split('/')
                    info["fps"] = float(num) / float(den) if float(den) != 0 else 30.0
                else:
                    info["fps"] = float(fps_str)
                info["width"] = int(video_stream.get('width', 0))
                info["height"] = int(video_stream.get('height', 0))
                info["codec"] = video_stream.get('codec_name', 'unknown')
                if info["fps"] > 0:
                    info["total_frames"] = int(info["duration"] * info["fps"])

            return info
        except Exception as e:
            logger.error(f"获取视频信息失败: {e}")
            return {
                "duration": 0, "fps": 30.0, "width": 0, "height": 0,
                "total_frames": 0, "codec": "unknown", "has_audio": False
            }

    def extract_audio(self, video_path: str) -> str:
        """从视频提取音频

        Returns:
            提取的音频文件路径
        """
        os.makedirs(self.temp_dir, exist_ok=True)
        audio_path = os.path.join(
            self.temp_dir,
            f"extracted_audio_{os.path.basename(video_path)}.wav"
        )
        logger.info(f"提取音频: {video_path} -> {audio_path}")

        if self._progress_callback:
            self._progress_callback(5, "正在提取音频...")

        self.audio_analyzer.extract_audio(video_path, audio_path)
        self.memory_manager.register_temp_file(audio_path)
        return audio_path

    def detect_and_slice(self, audio_path: str) -> List[dict]:
        """检测静音并切片（VAD 模式）

        Args:
            audio_path: 音频文件路径

        Returns:
            切片信息列表
        """
        logger.info(f"检测静音并切片: {audio_path}")

        if self._progress_callback:
            self._progress_callback(10, "正在检测静音段落...")

        segments = self.audio_analyzer.detect_nonsilent_segments(audio_path)
        logger.info(f"检测到 {len(segments)} 个非静音段落")

        if not segments:
            # 如果未检测到段落，将整个音频作为一个切片
            import ffmpeg
            try:
                probe = ffmpeg.probe(audio_path)
                duration_ms = int(float(
                    probe.get('format', {}).get('duration', 0)
                ) * 1000)
            except Exception:
                duration_ms = 0
            segments = [(0, duration_ms)] if duration_ms > 0 else [(0, 1000)]

        if self._progress_callback:
            self._progress_callback(20, f"正在切片 ({len(segments)} 段)...")

        slices = self.audio_analyzer.slice_audio(audio_path, segments, self.temp_dir)

        # 注册所有临时切片文件
        for s in slices:
            self.memory_manager.register_temp_file(s["path"])

        logger.info(f"切片完成，共 {len(slices)} 个切片")
        return slices

    def manual_slice(self, audio_path: str, slice_duration: float = 30.0) -> List[dict]:
        """手动按固定时长切片音频

        Args:
            audio_path: 音频文件路径
            slice_duration: 每个切片的时长（秒），默认 30 秒

        Returns:
            切片信息列表
        """
        import ffmpeg
        try:
            probe = ffmpeg.probe(audio_path)
            duration_s = float(probe.get('format', {}).get('duration', 0))
        except Exception:
            duration_s = 0

        if duration_s <= 0:
            logger.warning("无法获取音频时长")
            return []

        logger.info(f"手动切片: 总时长={duration_s:.1f}s, 切片时长={slice_duration}s")

        # 生成均匀切片
        segments = []
        start_ms = 0.0
        while start_ms < duration_s * 1000:
            end_ms = min(start_ms + slice_duration * 1000, duration_s * 1000)
            segments.append((start_ms, end_ms))
            start_ms = end_ms

        logger.info(f"生成 {len(segments)} 个切片")

        if self._progress_callback:
            self._progress_callback(20, f"正在切片 ({len(segments)} 段)...")

        slices = self.audio_analyzer.slice_audio(audio_path, segments, self.temp_dir)
        for s in slices:
            self.memory_manager.register_temp_file(s["path"])

        logger.info(f"手动切片完成，共 {len(slices)} 个切片")
        return slices

    def full_audio_as_slice(self, audio_path: str) -> List[dict]:
        """将整个音频作为一个切片（全文识别模式）

        Args:
            audio_path: 音频文件路径

        Returns:
            包含单个切片的列表
        """
        import ffmpeg
        try:
            probe = ffmpeg.probe(audio_path)
            duration_ms = int(float(
                probe.get('format', {}).get('duration', 0)
            ) * 1000)
        except Exception:
            duration_ms = 0

        if duration_ms <= 0:
            duration_ms = 1000

        segments = [(0, duration_ms)]
        logger.info(f"全文识别模式: 单切片 {duration_ms/1000:.1f}s")

        if self._progress_callback:
            self._progress_callback(20, "正在准备全文切片...")

        slices = self.audio_analyzer.slice_audio(audio_path, segments, self.temp_dir)
        for s in slices:
            self.memory_manager.register_temp_file(s["path"])

        return slices

    def parse_video(self, video_path: str, slice_mode: str = "vad",
                    slice_duration: float = 30.0) -> Tuple[dict, str, List[dict]]:
        """完整的视频解析流程

        Args:
            video_path: 视频文件路径
            slice_mode: 切片模式 "vad" | "manual" | "full"
            slice_duration: 手动切片时长（秒），仅 manual 模式有效

        Returns:
            (video_info, audio_path, slices)
        """
        self.reset_cancel()
        logger.info(f"开始解析视频: {video_path}, 切片模式: {slice_mode}")

        # 获取视频信息
        if self._progress_callback:
            self._progress_callback(0, "正在读取视频信息...")
        video_info = self.get_video_info(video_path)

        if self._cancel_flag.is_set():
            return video_info, "", []

        # 提取音频
        if not video_info.get("has_audio", False):
            logger.warning("视频不包含音频流")
            return video_info, "", []

        audio_path = self.extract_audio(video_path)
        if not os.path.exists(audio_path):
            logger.error("音频提取失败")
            return video_info, "", []

        if self._cancel_flag.is_set():
            return video_info, audio_path, []

        # 根据模式切片
        if slice_mode == "full":
            slices = self.full_audio_as_slice(audio_path)
        elif slice_mode == "manual":
            slices = self.manual_slice(audio_path, slice_duration)
        else:
            slices = self.detect_and_slice(audio_path)

        if self._progress_callback:
            self._progress_callback(25, f"视频解析完成 ({len(slices)} 个切片)")

        return video_info, audio_path, slices


class VideoParseThread(QThread):
    """视频解析线程 (QThread 版本，支持 Qt 信号)"""

    parse_finished = pyqtSignal(object)  # (video_info, audio_path, slices)
    parse_error = pyqtSignal(str)        # error_message

    def __init__(self, parser: VideoParser, video_path: str,
                 slice_mode: str = "vad", slice_duration: float = 30.0):
        super().__init__()
        self.parser = parser
        self.video_path = video_path
        self.slice_mode = slice_mode
        self.slice_duration = slice_duration

    def run(self):
        try:
            result = self.parser.parse_video(
                self.video_path, self.slice_mode, self.slice_duration
            )
            self.parse_finished.emit(result)
        except Exception as e:
            logger.exception("视频解析线程异常")
            self.parse_error.emit(str(e))
