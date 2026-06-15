"""音频处理工具模块 - 静音检测、格式转换、音量分析

使用 soundfile + numpy 作为主要音频处理后端，
pydub 作为可选后备方案（需要 audioop 模块，Python < 3.13）。
"""
import os
import numpy as np
from typing import List, Tuple, Optional
import soundfile as sf


class AudioAnalyzer:
    """音频分析器：静音检测与切片"""

    def __init__(self,
                 sample_rate: int = 16000,
                 energy_threshold_ratio: float = 0.03,
                 min_silence_len_ms: int = 300,
                 min_audio_len_ms: int = 500):
        self.sample_rate = sample_rate
        self.energy_threshold_ratio = energy_threshold_ratio
        self.min_silence_len_ms = min_silence_len_ms
        self.min_audio_len_ms = min_audio_len_ms
        self._pydub_available = self._check_pydub()

    @staticmethod
    def _check_pydub() -> bool:
        """检查 pydub 是否可用"""
        try:
            import pydub
            return True
        except ImportError:
            return False

    def extract_audio(self, video_path: str, output_path: str) -> str:
        """从视频中提取音频流

        Args:
            video_path: 视频文件路径
            output_path: 输出音频路径

        Returns:
            输出音频文件路径
        """
        import ffmpeg
        try:
            (
                ffmpeg
                .input(video_path)
                .output(output_path, ac=1, ar=self.sample_rate,
                        format='wav', acodec='pcm_s16le')
                .overwrite_output()
                .run(quiet=True)
            )
        except ffmpeg.Error as e:
            # 尝试使用 moviepy 作为后备方案
            try:
                from moviepy import VideoFileClip
                video = VideoFileClip(video_path)
                audio = video.audio
                if audio is not None:
                    audio.write_audiofile(output_path, fps=self.sample_rate,
                                          nbytes=2, codec='pcm_s16le',
                                          ffmpeg_params=['-ac', '1'],
                                          logger=None)
                video.close()
            except ImportError:
                raise RuntimeError(
                    f"音频提取失败。ffmpeg 错误: {e}"
                )

        return output_path

    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """加载音频文件

        Args:
            audio_path: 音频文件路径

        Returns:
            (音频数据numpy数组, 采样率)
        """
        data, sr = sf.read(audio_path, dtype='float32')
        if data.ndim > 1:
            data = data.mean(axis=1)  # 转单声道
        return data, sr

    def save_audio(self, data: np.ndarray, output_path: str,
                   sample_rate: Optional[int] = None):
        """保存音频数据到文件"""
        sr = sample_rate or self.sample_rate
        sf.write(output_path, data, sr)

    def detect_nonsilent_segments(self, audio_path: str) -> List[Tuple[float, float]]:
        """检测非静音段落

        优先使用 pydub 的 detect_nonsilent，若不可用则使用 numpy 实现。

        Args:
            audio_path: 音频文件路径

        Returns:
            [(start_ms, end_ms), ...] 非静音段落列表（毫秒）
        """
        if self._pydub_available:
            return self._detect_nonsilent_pydub(audio_path)
        else:
            return self._detect_nonsilent_numpy(audio_path)

    def _detect_nonsilent_pydub(self, audio_path: str) -> List[Tuple[float, float]]:
        """使用 pydub 检测非静音段落"""
        from pydub import AudioSegment

        audio = AudioSegment.from_file(audio_path)

        # 动态计算能量阈值: 使用最大能量的指定比率
        samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
        if len(samples) == 0:
            return []

        max_energy = np.max(np.abs(samples))
        silence_thresh = max_energy * self.energy_threshold_ratio
        # 转换为 dBFS
        if silence_thresh > 0:
            silence_thresh_db = 20 * np.log10(silence_thresh / 32768.0)
        else:
            silence_thresh_db = -60.0
        silence_thresh_db = max(silence_thresh_db, -60.0)

        from pydub.silence import detect_nonsilent
        nonsilent_ranges = detect_nonsilent(
            audio,
            min_silence_len=self.min_silence_len_ms,
            silence_thresh=silence_thresh_db,
            seek_step=1
        )

        # 过滤过短的有效音频段，并合并相邻段落
        filtered = []
        for start, end in nonsilent_ranges:
            if end - start >= self.min_audio_len_ms:
                if filtered and start - filtered[-1][1] < self.min_silence_len_ms:
                    filtered[-1] = (filtered[-1][0], end)
                else:
                    filtered.append((start, end))

        return filtered

    def _detect_nonsilent_numpy(self, audio_path: str) -> List[Tuple[float, float]]:
        """使用 numpy 检测非静音段落（不需要 pydub）

        基于 RMS 能量计算的静音检测。

        Args:
            audio_path: 音频文件路径

        Returns:
            [(start_ms, end_ms), ...] 非静音段落列表（毫秒）
        """
        # 加载音频
        audio_data, sr = self.load_audio(audio_path)
        if len(audio_data) == 0:
            return []

        # 计算窗口参数
        window_size = 1024  # 采样点
        hop_size = window_size // 2

        # 计算每个窗口的 RMS 能量
        num_windows = (len(audio_data) - window_size) // hop_size + 1
        if num_windows <= 0:
            return []

        rms_values = np.zeros(num_windows)
        for i in range(num_windows):
            start = i * hop_size
            end = start + window_size
            window = audio_data[start:end]
            rms_values[i] = np.sqrt(np.mean(window ** 2))

        # 动态阈值：使用最大 RMS 的比例
        max_rms = np.max(rms_values)
        if max_rms <= 0:
            return []

        threshold = max_rms * self.energy_threshold_ratio

        # 寻找连续的非静音区域
        min_silence_frames = int(self.min_silence_len_ms * sr / 1000 / hop_size)
        min_audio_frames = int(self.min_audio_len_ms * sr / 1000 / hop_size)

        is_speech = rms_values > threshold

        # 使用连通区域分析
        segments = []
        in_speech = False
        speech_start = 0

        for i in range(len(is_speech)):
            if is_speech[i] and not in_speech:
                # 语音开始
                in_speech = True
                speech_start = i
            elif not is_speech[i] and in_speech:
                # 检查是否只是短暂停顿
                silence_start = i
                # 寻找下一个语音帧
                silence_end = i
                for j in range(i, min(len(is_speech), i + min_silence_frames)):
                    if is_speech[j]:
                        silence_end = j
                        break
                else:
                    # 确实是一段静音，语音结束
                    in_speech = False
                    segment_end = silence_start
                    if segment_end - speech_start >= min_audio_frames:
                        # 转换为毫秒时间戳
                        start_ms = (speech_start * hop_size / sr) * 1000
                        end_ms = (segment_end * hop_size / sr) * 1000
                        segments.append((float(start_ms), float(end_ms)))

        # 处理最后一段
        if in_speech:
            segment_end = len(is_speech)
            if segment_end - speech_start >= min_audio_frames:
                start_ms = (speech_start * hop_size / sr) * 1000
                end_ms = (len(audio_data) / sr) * 1000
                segments.append((float(start_ms), float(end_ms)))

        # 合并相邻段落
        if segments:
            merged = [list(segments[0])]
            for seg in segments[1:]:
                if seg[0] - merged[-1][1] < self.min_silence_len_ms:
                    merged[-1][1] = seg[1]
                else:
                    merged.append(list(seg))
            segments = [(s, e) for s, e in merged]

        return segments

    def slice_audio(self, audio_path: str,
                    segments: List[Tuple[float, float]],
                    temp_dir: str) -> List[dict]:
        """按段落切片音频

        Args:
            audio_path: 音频文件路径
            segments: [(start_ms, end_ms), ...] 段落时间列表
            temp_dir: 临时文件目录

        Returns:
            [{"path": "...", "start_ms": 0, "end_ms": 1500,
              "start_time": 0.0, "end_time": 1.5}, ...]
        """
        os.makedirs(temp_dir, exist_ok=True)
        slices = []

        if self._pydub_available:
            return self._slice_audio_pydub(audio_path, segments, temp_dir)
        else:
            return self._slice_audio_sf(audio_path, segments, temp_dir)

    def _slice_audio_pydub(self, audio_path: str,
                           segments: List[Tuple[float, float]],
                           temp_dir: str) -> List[dict]:
        """使用 pydub 切片音频"""
        from pydub import AudioSegment
        audio = AudioSegment.from_file(audio_path)
        slices = []

        for idx, (start_ms, end_ms) in enumerate(segments):
            segment = audio[int(start_ms):int(end_ms)]
            slice_path = os.path.join(temp_dir, f"slice_{idx:04d}.wav")
            segment.export(slice_path, format="wav")
            slices.append({
                "path": slice_path,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "start_time": start_ms / 1000.0,
                "end_time": end_ms / 1000.0,
                "index": idx
            })

        return slices

    def _slice_audio_sf(self, audio_path: str,
                        segments: List[Tuple[float, float]],
                        temp_dir: str) -> List[dict]:
        """使用 soundfile + numpy 切片音频"""
        data, sr = self.load_audio(audio_path)
        slices = []

        for idx, (start_ms, end_ms) in enumerate(segments):
            start_sample = int(start_ms / 1000.0 * sr)
            end_sample = int(end_ms / 1000.0 * sr)
            start_sample = max(0, min(start_sample, len(data)))
            end_sample = max(0, min(end_sample, len(data)))

            if end_sample <= start_sample:
                continue

            segment = data[start_sample:end_sample]
            slice_path = os.path.join(temp_dir, f"slice_{idx:04d}.wav")
            sf.write(slice_path, segment, sr)
            slices.append({
                "path": slice_path,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "start_time": start_ms / 1000.0,
                "end_time": end_ms / 1000.0,
                "index": idx
            })

        return slices

    def get_audio_info(self, audio_path: str) -> dict:
        """获取音频信息"""
        import ffmpeg
        try:
            probe = ffmpeg.probe(audio_path)
            audio_stream = next(
                (s for s in probe['streams'] if s['codec_type'] == 'audio'),
                None
            )
            if audio_stream:
                return {
                    "duration": float(probe.get('format', {}).get('duration', 0)),
                    "sample_rate": int(audio_stream.get('sample_rate', 0)),
                    "channels": int(audio_stream.get('channels', 0)),
                    "codec": audio_stream.get('codec_name', 'unknown')
                }
        except Exception:
            pass
        return {"duration": 0, "sample_rate": 0,
                "channels": 0, "codec": "unknown"}

    # ==================== 字幕-音频对齐 (FFsubsync 风格 DTW) ====================

    def ffsubsync_align(self, audio_path: str, subtitles: list,
                        sample_rate: int = 16000) -> list:
        """FFsubsync 风格对齐：MFCC 特征 + DTW 动态时间规整

        Args:
            audio_path: 音频文件路径
            subtitles: 字幕列表 [{"text", "start", "end"}, ...]
            sample_rate: 目标采样率

        Returns:
            对齐后的字幕列表
        """
        try:
            import librosa
            import numpy as np
            from scipy.spatial.distance import cdist
        except ImportError as e:
            logger.warning("缺少依赖库，FFsubsync 对齐不可用: %s", e)
            return subtitles

        if not subtitles or not os.path.exists(audio_path):
            return subtitles

        # 加载音频
        audio, sr = self.load_audio(audio_path)
        if sr != sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
            sr = sample_rate
        audio_duration = len(audio) / sr

        # --- 步骤 1: 提取 MFCC 特征 ---
        hop_length = int(sr * 0.025)  # 25ms hop
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13,
                                     hop_length=hop_length)
        mfcc_frames = mfcc.shape[1]
        mfcc_times = np.arange(mfcc_frames) * hop_length / sr

        # --- 步骤 2: 构建"字幕语音活动"信号 ---
        # 每个 MFCC 帧对应一个字幕 VAD 值
        sub_vad = np.zeros(mfcc_frames, dtype=np.float32)
        for sub in subtitles:
            start_frame = int(sub["start"] * sr / hop_length)
            end_frame = int(sub["end"] * sr / hop_length)
            start_frame = max(0, min(start_frame, mfcc_frames - 1))
            end_frame = max(start_frame + 1, min(end_frame, mfcc_frames))
            sub_vad[start_frame:end_frame] = 1.0

        # --- 步骤 3: 音频能量 VAD ---
        audio_energy = librosa.feature.rms(y=audio, hop_length=hop_length).flatten()
        if len(audio_energy) < mfcc_frames:
            audio_energy = np.pad(audio_energy, (0, mfcc_frames - len(audio_energy)))
        else:
            audio_energy = audio_energy[:mfcc_frames]
        if audio_energy.max() > 0:
            audio_energy = audio_energy / audio_energy.max()
        audio_vad = (audio_energy > np.mean(audio_energy) * 1.5).astype(np.float32)

        # --- 步骤 4: DTW 对齐 ---
        # 使用 MFCC 特征的 DTW 距离
        sub_vad_2d = sub_vad.reshape(-1, 1)
        audio_vad_2d = audio_vad.reshape(-1, 1)

        # 下采样到 10Hz 以加速 DTW
        ds_factor = max(1, int(sr / hop_length / 10))
        sub_ds = sub_vad[::ds_factor]
        audio_ds = audio_vad[::ds_factor]

        # 构建距离矩阵
        sub_2d = sub_ds.reshape(-1, 1)
        audio_2d = audio_ds.reshape(-1, 1)
        dist_matrix = cdist(audio_2d, sub_2d, metric='euclidean')

        # DTW 路径
        path = self._dtw_path(dist_matrix)
        if path is None or len(path) < 2:
            return subtitles

        # --- 步骤 5: 将 DTW 映射转换为时间偏移 ---
        audio_indices, sub_indices = zip(*path)
        mapped_times = np.interp(
            np.arange(len(sub_ds)),
            np.array(sub_indices, dtype=float),
            np.array(audio_indices, dtype=float) * ds_factor * hop_length / sr,
        )
        # 期望的线性时间
        linear_times = np.arange(len(sub_ds)) * ds_factor * hop_length / sr
        time_offsets = mapped_times - linear_times

        # --- 步骤 6: 应用偏移到字幕 ---
        aligned = []
        for sub in subtitles:
            s = dict(sub)
            # 查询该字幕中间点的偏移
            mid_sec = (s["start"] + s["end"]) / 2.0
            mid_frame = int(mid_sec / (ds_factor * hop_length / sr))
            mid_frame = max(0, min(mid_frame, len(time_offsets) - 1))
            offset = float(time_offsets[mid_frame])

            s["start"] = round(max(0.0, s["start"] + offset), 2)
            s["end"] = round(min(audio_duration, s["end"] + offset), 2)
            if s["end"] > s["start"]:
                aligned.append(s)
            else:
                aligned.append(sub)

        logger.info("FFsubsync 对齐完成: %d 条字幕已同步", len(aligned))
        return aligned

    @staticmethod
    def _dtw_path(dist_matrix: np.ndarray) -> list:
        """简化的 DTW 路径计算"""
        n, m = dist_matrix.shape
        if n < 2 or m < 2:
            return None

        # 累积代价矩阵
        D = np.full((n, m), np.inf)
        D[0, 0] = dist_matrix[0, 0]
        for i in range(1, n):
            D[i, 0] = D[i - 1, 0] + dist_matrix[i, 0]
        for j in range(1, m):
            D[0, j] = D[0, j - 1] + dist_matrix[0, j]
        for i in range(1, n):
            for j in range(1, m):
                D[i, j] = dist_matrix[i, j] + min(D[i - 1, j],
                                                   D[i, j - 1],
                                                   D[i - 1, j - 1])

        # 回溯
        path = [(n - 1, m - 1)]
        i, j = n - 1, m - 1
        while i > 0 or j > 0:
            if i == 0:
                j -= 1
            elif j == 0:
                i -= 1
            else:
                diag = D[i - 1, j - 1]
                left = D[i, j - 1]
                up = D[i - 1, j]
                if diag <= left and diag <= up:
                    i -= 1; j -= 1
                elif left <= up:
                    j -= 1
                else:
                    i -= 1
            path.append((i, j))
        path.reverse()
        return path

    # ==================== 字幕-音频对齐（原有方法） ====================

    def align_subtitles(self, audio_path: str,
                        subtitles: list, sample_rate: int = 16000) -> list:
        """将字幕时间戳与音频对齐。

        步骤：
        1. 信号匹配 — 计算全局偏移（cross-correlation of energy envelopes）
        2. 序列对齐 — 每个字幕段边界微调（能量边缘检测）

        Returns:
            调整后的字幕列表（start/end 已对齐）
        """
        import logging
        _log = logging.getLogger("IASRSystem")

        if not subtitles or not os.path.exists(audio_path):
            return subtitles

        audio, sr = self.load_audio(audio_path)
        if sr != sample_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
            sr = sample_rate

        audio_duration = len(audio) / sr
        if audio_duration <= 0:
            return subtitles

        # --- 步骤 1: 全局偏移（信号匹配） ---
        global_offset = self._find_global_offset(audio, sr, subtitles)
        _log.info("全局偏移: %.2fs", global_offset)

        # 应用全局偏移
        adjusted = []
        for sub in subtitles:
            s = dict(sub)
            s["start"] = max(0.0, s["start"] + global_offset)
            s["end"] = min(audio_duration, s["end"] + global_offset)
            adjusted.append(s)

        # --- 步骤 2: 局部边界微调（序列对齐） ---
        adjusted = self._refine_boundaries(audio, sr, adjusted)
        _log.info("边界微调完成")

        return adjusted

    def _find_global_offset(self, audio: np.ndarray, sr: int,
                            subtitles: list) -> float:
        """通过互相关寻找字幕与音频的最佳全局时间偏移"""
        if not subtitles:
            return 0.0

        # 构建"字幕能量"信号：在字幕时间段内放 1，其余放 0
        audio_duration = len(audio) / sr
        # 降到 100Hz 分辨率
        resolution = 100.0
        n_frames = int(audio_duration * resolution) + 1
        sub_signal = np.zeros(n_frames, dtype=np.float32)

        for sub in subtitles:
            start_frame = int(sub["start"] * resolution)
            end_frame = int(sub["end"] * resolution) + 1
            start_frame = max(0, min(start_frame, n_frames - 1))
            end_frame = max(0, min(end_frame, n_frames))
            sub_signal[start_frame:end_frame] = 1.0

        # 音频能量包络（同样降到 100Hz）
        samples_per_frame = int(sr / resolution)
        n_audio_frames = len(audio) // samples_per_frame
        if n_audio_frames <= 1:
            return 0.0
        audio_frames = audio[:n_audio_frames * samples_per_frame].reshape(
            n_audio_frames, samples_per_frame
        )
        audio_energy = np.sqrt(np.mean(audio_frames ** 2, axis=1))
        # 归一化
        if audio_energy.max() > 0:
            audio_energy = audio_energy / audio_energy.max()

        # 互相关
        min_len = min(len(sub_signal), len(audio_energy))
        sub_signal = sub_signal[:min_len]
        audio_energy = audio_energy[:min_len]

        # 将音频能量二值化（阈值=均值的 1.5 倍）
        thresh = np.mean(audio_energy) * 1.5
        audio_binary = (audio_energy > thresh).astype(np.float32)

        # 互相关计算偏移
        if np.sum(sub_signal) < 1 or np.sum(audio_binary) < 1:
            return 0.0

        from scipy import signal
        correlation = signal.correlate(audio_binary, sub_signal, mode='same')
        best_lag_frames = np.argmax(correlation) - len(sub_signal) // 2
        best_offset = best_lag_frames / resolution

        # 限制合理范围（±5 秒）
        return max(-5.0, min(5.0, best_offset))

    def _refine_boundaries(self, audio: np.ndarray, sr: int,
                           subtitles: list) -> list:
        """根据音频能量微调每个字幕段的边界"""
        if not subtitles:
            return subtitles

        # 滑窗能量计算
        window_samples = int(sr * 0.05)  # 50ms
        hop_samples = int(sr * 0.01)     # 10ms
        n_windows = (len(audio) - window_samples) // hop_samples + 1
        if n_windows <= 1:
            return subtitles

        energy = np.zeros(n_windows)
        for i in range(n_windows):
            start = i * hop_samples
            segment = audio[start:start + window_samples]
            energy[i] = np.sqrt(np.mean(segment ** 2))

        # 全局阈值
        if energy.max() > 0:
            energy_norm = energy / energy.max()
        else:
            return subtitles

        # 每个字幕段边界向"能量高于阈值"的方向微调
        thresh = np.mean(energy_norm) * 0.8
        refined = []
        for sub in subtitles:
            s = dict(sub)
            start_sec = s["start"]
            end_sec = s["end"]

            # 微调 start：向前搜索最近的高能量点
            start_frame = int(start_sec * 100)  # 10ms 分辨率 = 100Hz
            search_range = 30  # ±300ms
            best_start = start_frame
            for offset in range(-search_range, search_range + 1):
                f = start_frame + offset
                if 0 <= f < len(energy_norm):
                    if energy_norm[f] > thresh:
                        best_start = f
                        break
            s["start"] = round(max(0.0, best_start / 100), 2)

            # 微调 end：向后搜索最近的低能量点
            end_frame = int(end_sec * 100)
            best_end = end_frame
            for offset in range(search_range, -search_range - 1, -1):
                f = end_frame + offset
                if 0 <= f < len(energy_norm):
                    if energy_norm[f] < thresh * 0.5:
                        best_end = f
                        break
            s["end"] = round(min(len(audio) / sr, best_end / 100), 2)

            if s["end"] > s["start"]:
                refined.append(s)
            else:
                refined.append({"text": s.get("text", ""),
                                "start": round(start_sec, 2),
                                "end": round(end_sec, 2),
                                "id": s.get("id")})

        return refined
