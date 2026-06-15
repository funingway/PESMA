"""字幕渲染模块 - 将字幕绘制到视频帧上"""
from __future__ import annotations
import os
import logging
import threading
import bisect
from typing import List, Dict, Optional, Tuple, TYPE_CHECKING
from dataclasses import dataclass

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger("IASRSystem")


@dataclass
class SubtitleStyle:
    """字幕样式配置"""
    font_path: str = "Arial"
    font_size: int = 24
    color: Tuple[int, int, int] = (255, 255, 255)
    background_color: Tuple[int, int, int, int] = (0, 0, 0, 128)
    position: str = "bottom"  # top, bottom, middle
    margin_bottom: int = 50
    outline: bool = True
    outline_color: Tuple[int, int, int] = (0, 0, 0)
    outline_width: int = 2
    max_chars_per_line: int = 50
    # 用户自定义偏移（通过拖拽字幕设置，全局生效）
    custom_offset_x: int = 0
    custom_offset_y: int = 0
    scale: float = 1.0  # 字号缩放比例
    # 音视频同步偏移（秒）：正值 = 字幕延迟，负值 = 字幕提前
    sync_offset: float = 0.0


@dataclass
class SubtitleEntry:
    """字幕条目"""
    text: str
    start: float  # 秒
    end: float    # 秒
    words: Optional[List[Dict]] = None
    id: int = 0


class SubtitleRenderer:
    """字幕渲染器：将字幕文本绘制到视频帧"""

    def __init__(self, config: dict):
        self.config = config
        sub_cfg = config.get("subtitle", {})
        self.style = SubtitleStyle(
            font_path=sub_cfg.get("font", "Arial"),
            font_size=sub_cfg.get("font_size", 24),
            color=self._hex_to_rgb(sub_cfg.get("color", "#FFFFFF")),
            background_color=self._hex_to_rgba(
                sub_cfg.get("background_color", "#000000"),
                sub_cfg.get("background_alpha", 128)
            ),
            position=sub_cfg.get("position", "bottom"),
            margin_bottom=sub_cfg.get("margin_bottom", 50),
            outline=sub_cfg.get("outline", True),
            outline_color=self._hex_to_rgb(
                sub_cfg.get("outline_color", "#000000")
            ),
            outline_width=sub_cfg.get("outline_width", 2),
            max_chars_per_line=sub_cfg.get("max_chars_per_line", 50),
        )

        # 从配置读取同步偏移
        self.style.sync_offset = float(sub_cfg.get("sync_offset", 0.0))

        self._subtitle_list: List[SubtitleEntry] = []
        self._starts_sorted: List[float] = []
        self._lock = threading.Lock()
        self._current_index: int = -1
        self._font: Optional[ImageFont.FreeTypeFont] = None
        self._load_font()

    @staticmethod
    def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
        """将十六进制颜色转换为RGB元组"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))

    @staticmethod
    def _hex_to_rgba(hex_color: str, alpha: int) -> Tuple[int, int, int, int]:
        """将十六进制颜色+alpha转换为RGBA元组"""
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
        return (*rgb, alpha)

    def _load_font(self):
        """加载字体 — 优先使用自定义路径，否则回退系统字体"""
        from PIL import ImageFont
        font_path = self.style.font_path
        try:
            # 如果是文件路径且存在，直接使用
            if os.path.exists(font_path):
                self._font = ImageFont.truetype(font_path, self.style.font_size)
                return
            # 回退：Windows 系统字体
            if os.name == 'nt':
                system_fonts = [
                    "C:/Windows/Fonts/msyh.ttc",
                    "C:/Windows/Fonts/simhei.ttf",
                    "C:/Windows/Fonts/arial.ttf",
                ]
                for fp in system_fonts:
                    if os.path.exists(fp):
                        self._font = ImageFont.truetype(fp, self.style.font_size)
                        return
            self._font = ImageFont.truetype(font_path, self.style.font_size)
        except Exception:
            logger.warning("无法加载字体 %s，使用默认字体", font_path)
            self._font = ImageFont.load_default()

    def update_style(self, **kwargs):
        """更新字幕样式"""
        style = self.style
        if "font" in kwargs:
            style.font_path = kwargs["font"]
            self._load_font()
        if "font_size" in kwargs:
            style.font_size = kwargs["font_size"]
            self._load_font()
        if "color" in kwargs:
            style.color = self._hex_to_rgb(kwargs["color"])
        if "background_color" in kwargs:
            style.background_color = self._hex_to_rgba(
                kwargs["background_color"],
                kwargs.get("background_alpha", style.background_color[3])
            )
        if "background_alpha" in kwargs:
            style.background_color = (*style.background_color[:3],
                                       kwargs["background_alpha"])
        if "position" in kwargs:
            style.position = kwargs["position"]
        if "margin_bottom" in kwargs:
            style.margin_bottom = kwargs["margin_bottom"]
        if "outline" in kwargs:
            style.outline = kwargs["outline"]
        if "outline_color" in kwargs:
            style.outline_color = self._hex_to_rgb(kwargs["outline_color"])
        if "outline_width" in kwargs:
            style.outline_width = kwargs["outline_width"]

    def set_subtitles(self, subtitle_list: List[Dict]):
        """设置字幕列表

        Args:
            subtitle_list: [{"text": "...", "start": 0.0, "end": 1.5}, ...]
        """
        with self._lock:
            self._subtitle_list = [
                SubtitleEntry(
                    text=s.get("text", ""),
                    start=s.get("start", 0.0),
                    end=s.get("end", 0.0),
                    words=s.get("words"),
                    id=s.get("id", i)
                )
                for i, s in enumerate(subtitle_list)
            ]
            # 按开始时间排序（确保二分查找正确）
            self._subtitle_list.sort(key=lambda s: s.start)
            # 构建排序的起始时间索引（用于二分查找）
            self._starts_sorted = [s.start for s in self._subtitle_list]
            self._current_index = -1

    def get_subtitles(self) -> List[Dict]:
        """获取当前字幕列表"""
        with self._lock:
            return [
                {
                    "text": s.text,
                    "start": s.start,
                    "end": s.end,
                    "words": s.words,
                    "id": s.id
                }
                for s in self._subtitle_list
            ]

    def update_subtitle(self, idx: int, **kwargs):
        """更新单个字幕条目"""
        with self._lock:
            if 0 <= idx < len(self._subtitle_list):
                entry = self._subtitle_list[idx]
                if "text" in kwargs:
                    entry.text = kwargs["text"]
                if "start" in kwargs:
                    entry.start = kwargs["start"]
                if "end" in kwargs:
                    entry.end = kwargs["end"]
                # 重建排序索引
                self._starts_sorted = [s.start for s in self._subtitle_list]

    def reset_position(self):
        """重置自定义位置和缩放（恢复默认）"""
        self.style.custom_offset_x = 0
        self.style.custom_offset_y = 0
        self.style.scale = 1.0
        logger.info("字幕位置已重置为默认")

    @property
    def visible(self) -> bool:
        return getattr(self, '_visible', True)

    @visible.setter
    def visible(self, v: bool):
        self._visible = v

    def add_subtitle(self, entry: Dict):
        """添加字幕条目"""
        with self._lock:
            new_id = max([s.id for s in self._subtitle_list], default=-1) + 1
            self._subtitle_list.append(SubtitleEntry(
                text=entry.get("text", ""),
                start=entry.get("start", 0.0),
                end=entry.get("end", 0.0),
                words=entry.get("words"),
                id=new_id
            ))
            # 按开始时间排序
            self._subtitle_list.sort(key=lambda s: s.start)
            self._starts_sorted = [s.start for s in self._subtitle_list]

    def delete_subtitle(self, idx: int):
        """删除字幕条目"""
        with self._lock:
            if 0 <= idx < len(self._subtitle_list):
                del self._subtitle_list[idx]
                self._starts_sorted = [s.start for s in self._subtitle_list]

    def get_current_subtitle(self, time_sec: float) -> Optional[SubtitleEntry]:
        """获取当前时间点应显示的字幕

        使用二分查找提高效率。

        Args:
            time_sec: 当前播放时间（秒）

        Returns:
            当前应显示的字幕条目，若无则返回 None
        """
        with self._lock:
            if not self._subtitle_list:
                return None

            # 应用同步偏移（正值=字幕延迟，负值=提前）
            adjusted_time = time_sec + self.style.sync_offset

            # 检查当前字幕是否仍然有效
            if 0 <= self._current_index < len(self._subtitle_list):
                cur = self._subtitle_list[self._current_index]
                if cur.start <= adjusted_time <= cur.end:
                    return cur

            # 二分查找
            idx = bisect.bisect_right(self._starts_sorted, adjusted_time) - 1
            if idx < 0:
                self._current_index = -1
                return None

            entry = self._subtitle_list[idx]
            if entry.start <= time_sec <= entry.end:
                self._current_index = idx
                return entry

            # 检查下一个
            if idx + 1 < len(self._subtitle_list):
                entry = self._subtitle_list[idx + 1]
                if entry.start <= time_sec <= entry.end:
                    self._current_index = idx + 1
                    return entry

            self._current_index = -1
            return None

    def render_frame(self, frame, time_sec: float):
        """在视频帧上渲染字幕

        Args:
            frame: 原始帧 (numpy array, BGR)
            time_sec: 当前播放时间

        Returns:
            带有字幕的帧
        """
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw

        if not self.visible:
            return frame

        subtitle = self.get_current_subtitle(time_sec)
        if subtitle is None:
            return frame

        text = subtitle.text
        if not text:
            return frame

        # 将 OpenCV BGR 帧转换为 PIL Image (RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_img)

        frame_h, frame_w = frame.shape[:2]
        font = self._font
        style = self.style

        # 使用与 QLabel 一致的字体和大小
        effective_size = max(8, int(style.font_size * style.scale))
        from PIL import ImageFont
        try:
            if os.path.exists(style.font_path):
                font = ImageFont.truetype(style.font_path, effective_size)
            else:
                font = self._font
        except Exception:
            font = self._font

        display_font_size = int(style.font_size * style.scale)  # CSS px

        # 计算字幕位置
        text_y = self._calculate_text_y(frame_h, text, font, draw)

        # 文本换行（像素宽度限制，匹配 QLabel word-wrap 行为）
        # QLabel 宽度 = 视频宽度，所以这里用 frame_w 作为最大宽度
        max_width = frame_w - 32  # 左右各留 16px padding
        lines = self._wrap_text_px(text, max_width, font, draw)
        line_height = display_font_size + 8

        for i, line in enumerate(lines):
            bbox = draw.textbbox((0, 0), line, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
            text_x = (frame_w - text_w) // 2 + style.custom_offset_x
            line_y = text_y + i * line_height + (line_height - text_h) // 2 + style.custom_offset_y

            # 绘制背景框（匹配 QLabel: padding 8px 16px, radius 6px）
            if style.background_color[3] > 0:
                pad_x, pad_y = 16, 8
                bg_x1 = max(0, text_x - pad_x)
                bg_y1 = max(0, line_y - pad_y)
                bg_x2 = min(frame_w, text_x + text_w + pad_x)
                bg_y2 = min(frame_h, line_y + text_h + pad_y)
                overlay = Image.new('RGBA', pil_img.size, (0, 0, 0, 0))
                overlay_draw = ImageDraw.Draw(overlay)
                overlay_draw.rounded_rectangle(
                    [bg_x1, bg_y1, bg_x2, bg_y2],
                    radius=6, fill=style.background_color
                )
                pil_img = Image.alpha_composite(
                    pil_img.convert('RGBA'), overlay
                ).convert('RGB')
                draw = ImageDraw.Draw(pil_img)

            # 绘制轮廓（匹配 QLabel 效果：仅边缘描边）
            if style.outline and style.outline_width > 0:
                ow = style.outline_width
                # 只在8个方向绘制，避免过重
                for dx, dy in [(-ow,0),(ow,0),(0,-ow),(0,ow),
                               (-ow,-ow),(-ow,ow),(ow,-ow),(ow,ow)]:
                    draw.text(
                        (text_x + dx, line_y + dy),
                        line, font=font, fill=style.outline_color
                    )

            # 绘制文字
            draw.text((text_x, line_y), line, font=font, fill=style.color)

        # 转换回 OpenCV BGR 格式
        result = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return result

    def _calculate_text_y(self, frame_h: int, text: str,
                          font: ImageFont.FreeTypeFont,
                          draw: ImageDraw.Draw) -> int:
        """计算文本的Y坐标"""
        style = self.style
        bbox = draw.textbbox((0, 0), text, font=font)
        text_h = bbox[3] - bbox[1]

        if style.position == "bottom":
            y = frame_h - text_h - style.margin_bottom - 20
        elif style.position == "top":
            y = style.margin_bottom
        else:  # middle
            y = (frame_h - text_h) // 2

        return max(0, y)

    @staticmethod
    def _wrap_text_px(text: str, max_width: int, font, draw) -> List[str]:
        """按像素宽度换行（匹配 QLabel word-wrap 行为）"""
        if not text:
            return [""]
        lines = []
        current = ""
        for char in text:
            test = current + char
            bbox = draw.textbbox((0, 0), test, font=font)
            w = bbox[2] - bbox[0]
            if w > max_width and current:
                lines.append(current)
                current = char
            else:
                current = test
        if current:
            lines.append(current)
        return lines if lines else [text]

    @staticmethod
    def _wrap_text(text: str, max_chars: int) -> List[str]:
        """文本自动换行（回退方法）"""
        if len(text) <= max_chars:
            return [text]
        lines, current = [], ""
        for word in text.split():
            if len(current) + len(word) + 1 <= max_chars:
                current += (" " + word) if current else word
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines if lines else [text]


class SubtitleRenderThread(threading.Thread):
    """字幕渲染线程"""

    def __init__(self, renderer: SubtitleRenderer):
        super().__init__(name="SubtitleRenderThread", daemon=True)
        self.renderer = renderer
        self._current_frame: Optional[np.ndarray] = None
        self._current_time: float = 0.0
        self._rendered_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._running = True

    def set_frame_and_time(self, frame: np.ndarray, time_sec: float):
        """设置要渲染的帧和时间"""
        with self._lock:
            self._current_frame = frame.copy() if frame is not None else None
            self._current_time = time_sec
        self._ready.set()

    def get_rendered_frame(self) -> Optional[np.ndarray]:
        """获取渲染后的帧"""
        with self._lock:
            frame = self._rendered_frame
            self._rendered_frame = None
            return frame

    def run(self):
        while self._running:
            self._ready.wait(timeout=0.1)
            if not self._running:
                break

            with self._lock:
                frame = self._current_frame
                time_sec = self._current_time
                self._current_frame = None

            self._ready.clear()

            if frame is not None:
                try:
                    rendered = self.renderer.render_frame(frame, time_sec)
                    with self._lock:
                        self._rendered_frame = rendered
                except Exception as e:
                    logger.error(f"渲染帧异常: {e}")

    def stop(self):
        self._running = False
        self._ready.set()
