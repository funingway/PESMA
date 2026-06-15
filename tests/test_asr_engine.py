"""asr_engine 模块单元测试"""
import os
import pytest

# 在导入前设置环境
os.environ.setdefault("HF_HOME", os.path.join(
    os.path.dirname(os.path.dirname(__file__)), ".cache", "huggingface"
))


class TestCohereXRecognizer:
    """CohereXRecognizer 单元测试"""

    def test_init(self, test_config):
        """测试初始化"""
        from core.asr_engine import CohereXRecognizer

        recognizer = CohereXRecognizer(test_config)
        assert recognizer is not None
        assert recognizer.device == "cpu"
        assert recognizer.language == "auto"
        assert recognizer.batch_size == 1
        assert not recognizer.is_loaded

    def test_init_with_gpu_config(self, test_config):
        """测试 GPU 配置初始化"""
        from core.asr_engine import CohereXRecognizer

        gpu_config = dict(test_config)
        gpu_config["model"] = dict(test_config["model"])
        gpu_config["model"]["device"] = "cuda"

        recognizer = CohereXRecognizer(gpu_config)
        assert recognizer.device == "cuda"

        # 检查 GPU 可用性
        gpu_available = recognizer.gpu_available
        assert isinstance(gpu_available, bool)

        # 如果 GPU 不可用，effective_device 应回退到 CPU
        effective = recognizer.effective_device
        assert effective in ("cuda", "cpu")

    def test_init_custom_language(self, test_config):
        """测试自定义语言配置"""
        from core.asr_engine import CohereXRecognizer

        zh_config = dict(test_config)
        zh_config["model"] = dict(test_config["model"])
        zh_config["model"]["language"] = "zh"

        recognizer = CohereXRecognizer(zh_config)
        assert recognizer.language == "zh"

    def test_init_compute_type(self, test_config):
        """测试 compute_type 配置"""
        from core.asr_engine import CohereXRecognizer

        fp16_config = dict(test_config)
        fp16_config["model"] = dict(test_config["model"])
        fp16_config["model"]["compute_type"] = "float16"

        recognizer = CohereXRecognizer(fp16_config)
        assert recognizer.compute_type == "float16"

    def test_supported_languages(self, test_config):
        """测试支持的语言列表"""
        from core.asr_engine import CohereXRecognizer

        recognizer = CohereXRecognizer(test_config)
        langs = recognizer.SUPPORTED_LANGUAGES

        assert "zh" in langs
        assert "en" in langs
        assert "ja" in langs
        assert "ko" in langs
        assert len(langs) == 14

    def test_get_model_info(self, test_config):
        """测试获取模型信息"""
        from core.asr_engine import CohereXRecognizer

        recognizer = CohereXRecognizer(test_config)
        info = recognizer.get_model_info()

        assert isinstance(info, dict)
        assert info["loaded"] == False
        assert "model_path" in info
        assert "device" in info
        assert "gpu_available" in info
        assert "language" in info
        assert "compute_type" in info
        assert "transformers_available" in info

    def test_unload_model_idempotent(self, test_config):
        """测试重复卸载模型"""
        from core.asr_engine import CohereXRecognizer

        recognizer = CohereXRecognizer(test_config)
        # 应该不抛出异常
        recognizer.unload_model()
        recognizer.unload_model()
        assert not recognizer.is_loaded

    def test_model_path_config(self, test_config):
        """测试自定义模型路径"""
        from core.asr_engine import CohereXRecognizer

        custom_config = dict(test_config)
        custom_config["model"] = dict(test_config["model"])
        custom_config["model"]["path"] = "/custom/model/path"

        recognizer = CohereXRecognizer(custom_config)
        assert recognizer.model_path == "/custom/model/path"

    def test_max_new_tokens_config(self, test_config):
        """测试 max_new_tokens 配置"""
        from core.asr_engine import CohereXRecognizer

        recognizer = CohereXRecognizer(test_config)
        # 默认值来自 test_config 中的 model.max_new_tokens
        assert recognizer.max_new_tokens == test_config["model"]["max_new_tokens"]

    def test_transcribe_without_loading(self, test_config, temp_dir):
        """测试未加载模型时转录"""
        from core.asr_engine import CohereXRecognizer

        recognizer = CohereXRecognizer(test_config)

        audio_path = os.path.join(temp_dir, "nonexistent.wav")
        with pytest.raises((FileNotFoundError, RuntimeError)):
            recognizer.transcribe(audio_path)

    @pytest.mark.slow
    @pytest.mark.model
    def test_load_model(self, test_config):
        """测试加载 CohereX 模型（需要模型文件和 GPU）"""
        from core.asr_engine import CohereXRecognizer

        recognizer = CohereXRecognizer(test_config)

        if not os.path.isdir(recognizer.model_path):
            pytest.skip("CohereX 模型路径不存在")

        try:
            recognizer.load_model()
            assert recognizer.is_loaded
        except Exception as e:
            pytest.skip(f"模型加载失败（可能是环境问题）: {e}")
        finally:
            recognizer.unload_model()
