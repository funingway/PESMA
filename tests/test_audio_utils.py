"""audio_utils 模块单元测试"""
import os
import pytest
import numpy as np
from utils.audio_utils import AudioAnalyzer


class TestAudioAnalyzer:
    """AudioAnalyzer 单元测试"""

    def test_init_defaults(self):
        """测试默认初始化"""
        analyzer = AudioAnalyzer()
        assert analyzer.sample_rate == 16000
        assert analyzer.energy_threshold_ratio == 0.03
        assert analyzer.min_silence_len_ms == 300
        assert analyzer.min_audio_len_ms == 500

    def test_init_custom_params(self):
        """测试自定义参数初始化"""
        analyzer = AudioAnalyzer(
            sample_rate=44100,
            energy_threshold_ratio=0.05,
            min_silence_len_ms=500,
            min_audio_len_ms=1000,
        )
        assert analyzer.sample_rate == 44100
        assert analyzer.energy_threshold_ratio == 0.05
        assert analyzer.min_silence_len_ms == 500
        assert analyzer.min_audio_len_ms == 1000

    def test_load_audio_mono(self, temp_dir):
        """测试加载单声道音频"""
        # 创建简单的测试音频
        sr = 16000
        duration = 1.0  # 1 秒
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        data = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)

        import soundfile as sf
        audio_path = os.path.join(temp_dir, "test_mono.wav")
        sf.write(audio_path, data, sr)

        analyzer = AudioAnalyzer(sample_rate=sr)
        loaded, loaded_sr = analyzer.load_audio(audio_path)

        assert loaded_sr == sr
        assert loaded.ndim == 1
        assert len(loaded) == len(data)
        assert loaded.dtype == np.float32

    def test_load_audio_stereo_to_mono(self, temp_dir):
        """测试立体声转单声道"""
        sr = 16000
        duration = 1.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        left = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)
        right = (np.sin(2 * np.pi * 880 * t) * 0.3).astype(np.float32)
        stereo = np.column_stack((left, right))

        import soundfile as sf
        audio_path = os.path.join(temp_dir, "test_stereo.wav")
        sf.write(audio_path, stereo, sr)

        analyzer = AudioAnalyzer(sample_rate=sr)
        loaded, loaded_sr = analyzer.load_audio(audio_path)

        assert loaded.ndim == 1  # 应转为单声道
        assert loaded_sr == sr

    def test_save_audio(self, temp_dir):
        """测试保存音频"""
        sr = 16000
        data = np.zeros(16000, dtype=np.float32)

        analyzer = AudioAnalyzer(sample_rate=sr)
        output_path = os.path.join(temp_dir, "test_save.wav")
        analyzer.save_audio(data, output_path)

        assert os.path.exists(output_path)

        # 验证保存的音频
        loaded, loaded_sr = analyzer.load_audio(output_path)
        assert loaded_sr == sr
        assert len(loaded) == len(data)

    def test_detect_nonsilent_segments_with_audio(self, temp_dir):
        """测试检测非静音段落（有声音的音频）"""
        import soundfile as sf

        sr = 16000
        duration = 3.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        # 创建有声音的音频：中间 1 秒有声音，前后各 1 秒静音
        data = np.zeros(int(sr * duration), dtype=np.float32)
        mid_start = int(sr * 1.0)
        mid_end = int(sr * 2.0)
        data[mid_start:mid_end] = (
            np.sin(2 * np.pi * 440 * t[mid_start:mid_end]) * 0.5
        ).astype(np.float32)

        audio_path = os.path.join(temp_dir, "test_nonsilent.wav")
        sf.write(audio_path, data, sr)

        analyzer = AudioAnalyzer(
            sample_rate=sr,
            energy_threshold_ratio=0.01,
            min_silence_len_ms=200,
            min_audio_len_ms=200,
        )
        segments = analyzer.detect_nonsilent_segments(audio_path)

        # 应该检测到至少一个非静音段落
        assert len(segments) > 0, (
            f"未检测到非静音段落（使用 "
            f"{'pydub' if analyzer._pydub_available else 'numpy'} 后端）"
        )

        # 验证段落时间在合理范围内
        for start_ms, end_ms in segments:
            assert start_ms >= 0
            assert end_ms <= duration * 1000
            assert end_ms > start_ms

    def test_detect_nonsilent_segments_silence(self, temp_dir):
        """测试检测非静音段落（全静音音频）"""
        import soundfile as sf

        sr = 16000
        data = np.zeros(16000, dtype=np.float32)

        audio_path = os.path.join(temp_dir, "test_silence.wav")
        sf.write(audio_path, data, sr)

        analyzer = AudioAnalyzer(
            sample_rate=sr,
            energy_threshold_ratio=0.03,
        )
        segments = analyzer.detect_nonsilent_segments(audio_path)

        # 全静音应该返回空列表或极少数段落
        assert isinstance(segments, list)

    def test_slice_audio(self, temp_dir):
        """测试音频切片"""
        import soundfile as sf

        sr = 16000
        duration = 3.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        data = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)

        audio_path = os.path.join(temp_dir, "test_slice_src.wav")
        sf.write(audio_path, data, sr)

        analyzer = AudioAnalyzer(sample_rate=sr)
        segments = [(0, 1000), (1000, 2000), (2000, 3000)]  # ms
        slice_dir = os.path.join(temp_dir, "slices")
        slices = analyzer.slice_audio(audio_path, segments, slice_dir)

        assert len(slices) == 3
        for i, s in enumerate(slices):
            assert "path" in s
            assert "start_ms" in s
            assert "end_ms" in s
            assert "start_time" in s
            assert "end_time" in s
            assert os.path.exists(s["path"])
            assert s["start_ms"] == segments[i][0]
            assert s["end_ms"] == segments[i][1]

    def test_slice_audio_empty_segments(self, temp_dir):
        """测试空段落切片"""
        import soundfile as sf

        sr = 16000
        data = np.zeros(8000, dtype=np.float32)
        audio_path = os.path.join(temp_dir, "test_empty_slice.wav")
        sf.write(audio_path, data, sr)

        analyzer = AudioAnalyzer(sample_rate=sr)
        slices = analyzer.slice_audio(audio_path, [], temp_dir)

        assert slices == []

    def test_get_audio_info(self, temp_dir):
        """测试获取音频信息"""
        import soundfile as sf

        sr = 16000
        data = np.zeros(16000, dtype=np.float32)
        audio_path = os.path.join(temp_dir, "test_info.wav")
        sf.write(audio_path, data, sr)

        analyzer = AudioAnalyzer()
        info = analyzer.get_audio_info(audio_path)

        assert "duration" in info
        assert "sample_rate" in info
        assert "channels" in info
        assert "codec" in info
        assert info["duration"] > 0
        assert info["sample_rate"] > 0
