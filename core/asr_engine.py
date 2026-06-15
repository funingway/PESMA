"""语音识别引擎 - CohereX ASR 封装

基于 transformers AutoProcessor + CohereAsrForConditionalGeneration。
Processor 的 feature extractor 自动将长音频按 max_audio_clip_s 切片，
decode 时通过 audio_chunk_index 重组各 chunk 的转录结果。

参考: https://huggingface.co/CohereLabs/cohere-transcribe-03-2026
"""
import os
import gc
import importlib
import logging
import threading
from typing import List, Dict, Optional, Any

import numpy as np
import soundfile as sf

logger = logging.getLogger("IASRSystem")


class CohereXRecognizer:
    """CohereX 语音识别封装器 — 使用 transformers 内置类 + 自动 chunking"""

    SUPPORTED_LANGUAGES = {
        "zh": "chinese", "en": "english", "fr": "french",
        "de": "german", "it": "italian", "es": "spanish",
        "pt": "portuguese", "ja": "japanese", "ko": "korean",
        "ar": "arabic", "nl": "dutch", "pl": "polish",
        "el": "greek", "vi": "vietnamese",
    }

    LANGUAGE_DISPLAY_NAMES = {
        "auto": "不限定语言（自动识别）",
        "zh": "中文 (Chinese)",
        "en": "English (英语)",
        "ja": "日本語 (日语)",
        "ko": "한국어 (韩语)",
        "fr": "Français (法语)",
        "de": "Deutsch (德语)",
        "it": "Italiano (意大利语)",
        "es": "Español (西班牙语)",
        "pt": "Português (葡萄牙语)",
        "ar": "العربية (阿拉伯语)",
        "nl": "Nederlands (荷兰语)",
        "pl": "Polski (波兰语)",
        "el": "Ελληνικά (希腊语)",
        "vi": "Tiếng Việt (越南语)",
    }

    LANGUAGE_CODES = list(SUPPORTED_LANGUAGES.keys())

    @classmethod
    def get_language_display_name(cls, code: str) -> str:
        return cls.LANGUAGE_DISPLAY_NAMES.get(code, code)

    def __init__(self, config: dict):
        self.config = config
        model_cfg = config.get("model", {})

        self.model_path = model_cfg.get(
            "path", "E:/project/IASRSystem/CohereXModel"
        )
        self.device = model_cfg.get("device", "cpu")
        self.device_index = model_cfg.get("device_index", 0)
        self.compute_type = model_cfg.get("compute_type", "float32")
        self.language = model_cfg.get("language", "auto")
        self.batch_size = model_cfg.get("batch_size", 1)
        self.chunk_size = model_cfg.get("chunk_size", 30.0)
        self.max_new_tokens = model_cfg.get("max_new_tokens", 256)

        self._model = None
        self._processor = None
        self._loaded = False
        self._lock = threading.Lock()
        self._tf_available = None

    @staticmethod
    def _check_transformers() -> bool:
        try:
            importlib.import_module('torch')
            importlib.import_module('transformers')
            return True
        except ImportError as e:
            logger.warning(f"transformers 未安装: {e}")
            return False
        except Exception as e:
            logger.warning(f"transformers 加载异常: {type(e).__name__}: {e}")
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def gpu_available(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except (ImportError, OSError):
            return False

    @property
    def effective_device(self) -> str:
        if self.device == "cuda" and not self.gpu_available:
            logger.warning("GPU 不可用，回退到 CPU")
            return "cpu"
        return self.device

    # ==================== 模型加载 ====================

    def load_model(self, device: str = None):
        """加载模型。

        使用 transformers AutoProcessor + CohereAsrForConditionalGeneration。
        Processor 的 feature extractor 自动处理长音频分块。
        """
        if self._loaded:
            return

        if self._tf_available is None:
            self._tf_available = self._check_transformers()
        if not self._tf_available:
            raise RuntimeError("transformers >= 5.4.0 未安装")

        if not os.path.isdir(self.model_path):
            raise RuntimeError(f"模型路径不存在: {self.model_path}")

        device = device or self.effective_device
        logger.info(
            "加载 CohereX ASR 模型 (path=%s, device=%s)",
            self.model_path, device,
        )

        try:
            import torch
            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

            with self._lock:
                # --- dtype ---
                if self.compute_type == "float16":
                    dtype = torch.float16
                elif self.compute_type == "bfloat16":
                    dtype = torch.bfloat16
                else:
                    dtype = torch.float32

                # --- processor ---
                AutoProcessor = importlib.import_module(
                    'transformers.models.auto.processing_auto'
                ).AutoProcessor
                self._processor = AutoProcessor.from_pretrained(
                    self.model_path, local_files_only=True
                )

                # --- model ---
                CohereAsrForConditionalGeneration = importlib.import_module(
                    'transformers'
                ).CohereAsrForConditionalGeneration
                self._model = CohereAsrForConditionalGeneration.from_pretrained(
                    self.model_path, local_files_only=True,
                    dtype=dtype, device_map=device,
                )
                self._model.eval()
                self._loaded = True

            logger.info(
                "模型加载成功 (device=%s, dtype=%s)",
                self._model.device, dtype,
            )

        except Exception as e:
            logger.exception("加载 CohereX 模型失败: %s", e)
            self._loaded = False
            raise RuntimeError(f"模型加载失败: {e}") from e

    # ==================== 转录 ====================

    def transcribe(self, audio_path: str, language: str = None) -> List[Dict]:
        """转录音频文件。

        Processor 自动按 max_audio_clip_s 分块，decode 通过
        audio_chunk_index 重组文本。返回带时间戳的字幕条目列表。
        """
        if not self._loaded:
            self.load_model()

        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        lang = language or self.language
        if lang == "auto":
            lang = "zh"  # 默认中文

        logger.info("转录音频: %s (语言=%s)", audio_path, lang)

        try:
            import torch

            device = self.effective_device
            if device == "cuda":
                torch.cuda.empty_cache()

            # 1. 加载音频
            audio, sr = sf.read(audio_path, dtype='float32')
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            audio_duration = len(audio) / 16000.0

            # 2. 预处理（processor 自动处理长音频分块）
            inputs = self._processor(
                audio, sampling_rate=16000,
                return_tensors='pt', language=lang,
            )
            audio_chunk_index = inputs.get("audio_chunk_index", None)

            # 移到设备
            inputs = {
                k: v.to(self._model.device) if hasattr(v, 'to') else v
                for k, v in inputs.items()
            }

            # 3. 推理
            with torch.no_grad():
                outputs = self._model.generate(
                    **{k: v for k, v in inputs.items()
                       if k not in ("audio_chunk_index",)},
                    max_new_tokens=self.max_new_tokens,
                )

            # 4. 解码（通过 audio_chunk_index 重组各 chunk 文本）
            text_result = self._processor.decode(
                outputs, skip_special_tokens=True,
                audio_chunk_index=audio_chunk_index, language=lang,
            )
            if isinstance(text_result, list):
                full_text = text_result[0] if text_result else ""
            else:
                full_text = str(text_result)
            full_text = full_text.strip()

            if not full_text:
                return []

            # 5. 强制对齐：使用 wav2vec2 获取词级时间戳
            word_segments = self._run_alignment(
                audio, full_text, lang, audio_duration
            )

            # 6. 按标点断句 + 用对齐后的词时间戳
            if word_segments and len(word_segments) > 1:
                result = self._words_to_sentences(full_text, word_segments)
            else:
                # 回退：按字数比例分配时间戳
                sentences = self._split_sentences(full_text)
                if not sentences:
                    sentences = [full_text]
                total_chars = sum(len(s) for s in sentences)
                if total_chars <= 0:
                    total_chars = 1
                result = []
                char_offset = 0.0
                for sent in sentences:
                    sent = sent.strip()
                    if not sent:
                        continue
                    sent_len = len(sent)
                    result.append({
                        "text": sent,
                        "start": round(audio_duration * char_offset / total_chars, 2),
                        "end": round(audio_duration * (char_offset + sent_len) / total_chars, 2),
                    })
                    char_offset += sent_len

            if device == "cuda":
                torch.cuda.empty_cache()
                gc.collect()

            logger.info("转录完成: %d 字符, %d 句", len(full_text), len(result))
            return result

        except Exception as e:
            logger.exception("转录失败: %s", e)
            raise RuntimeError(f"转录失败: {e}") from e

    # ==================== 批量转录 ====================

    def transcribe_batch(
        self,
        slice_list: List[Dict],
        progress_callback=None,
    ) -> List[Dict]:
        """逐个转录音频切片（避免 GPU 显存溢出）"""
        total = len(slice_list)
        results = []
        error_count = 0

        for i, slice_info in enumerate(slice_list):
            if progress_callback:
                progress_callback(i + 1, total, f"识别中 ({i + 1}/{total})...")

            try:
                transcriptions = self.transcribe(slice_info["path"])
                slice_info["transcriptions"] = transcriptions
                slice_info["recognized"] = True

                try:
                    from utils.memory_manager import get_memory_manager
                    get_memory_manager().cache_put(
                        f"asr_{slice_info['path']}", transcriptions
                    )
                except Exception:
                    pass

            except Exception as e:
                logger.error("切片 %d 转录失败: %s", i, e)
                slice_info["transcriptions"] = []
                slice_info["recognized"] = False
                slice_info["error"] = str(e)
                error_count += 1

            results.append(slice_info)

        if error_count > 0:
            logger.warning("批量转录完成: %d/%d 个切片失败", error_count, total)

        return results

    # ==================== 模型管理 ====================

    def unload_model(self):
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
            if self._processor is not None:
                del self._processor
                self._processor = None
            self._loaded = False

            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except (ImportError, OSError):
                pass

        logger.info("CohereX 模型已卸载")

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "loaded": self._loaded,
            "model_path": self.model_path,
            "device": self.effective_device,
            "gpu_available": self.gpu_available,
            "language": self.language,
            "compute_type": self.compute_type,
            "transformers_available": self._tf_available,
        }

    def transcribe_slice(self, audio_path: str) -> List[Dict]:
        return self.transcribe(audio_path)

    # ==================== 工具方法 ====================

    def _run_alignment(self, audio: np.ndarray, text: str,
                       lang: str, audio_duration: float) -> Optional[List[Dict]]:
        """使用 wav2vec2 强制对齐获取词级时间戳"""
        try:
            from coherex.alignment import align, load_align_model

            # 构建伪 segment（整个音频作为一个 segment）
            segments = [{
                "text": text,
                "start": 0.0,
                "end": audio_duration,
            }]

            device = self.effective_device
            align_lang = lang if lang != "auto" else "zh"
            align_model, align_metadata = load_align_model(
                align_lang, device,
                model_name=None,
                backend="wav2vec2",
                model_dir=None,
                model_cache_only=False,
                device_index=self.device_index,
            )

            if align_model is None:
                logger.warning("对齐模型加载失败，使用估算时间戳")
                return None

            result = align(
                segments, align_model, align_metadata,
                audio, device,
                interpolate_method="nearest",
                return_char_alignments=False,
                print_progress=False,
                device_index=self.device_index,
            )

            # 提取词级时间戳
            word_segments = result.get("word_segments", [])
            if not word_segments:
                return None

            return [{"word": w.get("word", "").strip(),
                     "start": w.get("start", 0.0),
                     "end": w.get("end", 0.0)}
                    for w in word_segments if w.get("word", "").strip()]

        except Exception as e:
            logger.warning("对齐失败 (%s)，使用估算时间戳", e)
            return None

    @staticmethod
    def _words_to_sentences(full_text: str,
                            word_segments: List[Dict]) -> List[Dict]:
        """将词级时间戳合并为句子级时间戳"""
        sentences = CohereXRecognizer._split_sentences(full_text)
        if not sentences:
            sentences = [full_text]

        result = []
        word_idx = 0
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            sent_chars = len(sent)
            # 找到覆盖该句子的词
            sent_words = []
            char_count = 0
            while word_idx < len(word_segments) and char_count < sent_chars:
                w = word_segments[word_idx]
                w_text = w.get("word", "")
                sent_words.append(w)
                char_count += len(w_text)
                word_idx += 1

            if sent_words:
                result.append({
                    "text": sent,
                    "start": round(sent_words[0]["start"], 2),
                    "end": round(sent_words[-1]["end"], 2),
                })
            else:
                # 回退
                result.append({
                    "text": sent,
                    "start": 0.0,
                    "end": 0.0,
                })
        return result

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """按标点断句（中英文标点 + 换行）"""
        import re
        paragraphs = text.split('\n')
        sentences = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            parts = re.split(r'(?<=[。！？；.!?;])\s*', para)
            for part in parts:
                part = part.strip()
                if part:
                    sentences.append(part)
        return sentences
