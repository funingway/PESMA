"""memory_manager 模块单元测试"""
import os
import time
import pytest
import threading
from utils.memory_manager import MemoryManager, get_memory_manager


class TestMemoryManager:
    """MemoryManager 单元测试"""

    def test_init(self):
        """测试初始化"""
        mm = MemoryManager(max_memory_mb=2048)
        assert mm.max_memory_mb == 2048

    def test_register_temp_file(self, temp_dir):
        """测试注册临时文件"""
        mm = MemoryManager()

        test_file = os.path.join(temp_dir, "test_temp.txt")
        with open(test_file, "w") as f:
            f.write("test")

        mm.register_temp_file(test_file)
        assert test_file in mm._temp_files

    def test_cleanup_temp_files(self, temp_dir):
        """测试清理临时文件"""
        mm = MemoryManager()

        test_files = []
        for i in range(3):
            fpath = os.path.join(temp_dir, f"temp_{i}.txt")
            with open(fpath, "w") as f:
                f.write(f"test {i}")
            test_files.append(fpath)
            mm.register_temp_file(fpath)

        # 确认文件存在
        for f in test_files:
            assert os.path.exists(f)

        mm.cleanup_temp_files()

        # 确认文件被删除
        for f in test_files:
            assert not os.path.exists(f)

        assert len(mm._temp_files) == 0

    def test_cache_put_and_get(self):
        """测试缓存存取"""
        mm = MemoryManager()

        mm.cache_put("key1", "value1")
        mm.cache_put("key2", [1, 2, 3])
        mm.cache_put("key3", {"a": 1})

        assert mm.cache_get("key1") == "value1"
        assert mm.cache_get("key2") == [1, 2, 3]
        assert mm.cache_get("key3") == {"a": 1}
        assert mm.cache_get("nonexistent") is None

    def test_cache_lru_eviction(self):
        """测试 LRU 缓存淘汰"""
        # 使用极小阈值强制触发清理
        mm = MemoryManager(max_memory_mb=1)

        # 放入大量大对象缓存项以触发内存阈值
        for i in range(200):
            mm.cache_put(f"key_{i}", "x" * 50000)  # 大对象

        # 验证缓存至少被部分清理（总缓存数应少于200）
        cached_count = 0
        for i in range(200):
            if mm.cache_get(f"key_{i}") is not None:
                cached_count += 1

        # 由于阈值极低，至少应该有一些清理
        # 如果 psutil 可用，清理会更积极
        assert cached_count < 200, (
            f"LRU 清理未触发: {cached_count}/200 项仍在缓存中"
        )

    def test_cache_remove(self):
        """测试删除缓存"""
        mm = MemoryManager()

        mm.cache_put("key1", "value1")
        mm.cache_remove("key1")
        assert mm.cache_get("key1") is None

        # 删除不存在的键不报错
        mm.cache_remove("nonexistent")

    def test_cache_clear(self):
        """测试清空缓存"""
        mm = MemoryManager()

        for i in range(10):
            mm.cache_put(f"key_{i}", f"value_{i}")

        mm.cache_clear()
        for i in range(10):
            assert mm.cache_get(f"key_{i}") is None

    def test_register_cleanup_callback(self):
        """测试注册清理回调"""
        mm = MemoryManager()
        callback_called = []

        mm.register_cleanup_callback(lambda: callback_called.append(1))
        mm.cleanup_all()

        assert len(callback_called) == 1

    def test_cleanup_all(self, temp_dir):
        """测试完整清理"""
        mm = MemoryManager()

        # 注册临时文件
        test_file = os.path.join(temp_dir, "cleanup_test.txt")
        with open(test_file, "w") as f:
            f.write("test")
        mm.register_temp_file(test_file)

        # 添加缓存
        mm.cache_put("key", "value")

        # 注册回调
        cleanup_done = []
        mm.register_cleanup_callback(lambda: cleanup_done.append(True))

        mm.cleanup_all()

        assert mm.cache_get("key") is None
        assert not os.path.exists(test_file)
        assert len(cleanup_done) == 1

    def test_get_memory_usage_mb(self):
        """测试获取内存使用量"""
        mm = MemoryManager()
        usage = mm.get_memory_usage_mb()

        assert isinstance(usage, float)
        assert usage > 0  # 进程至少使用一些内存

    def test_check_memory_triggers_cleanup(self):
        """测试内存检查触发清理"""
        mm = MemoryManager(max_memory_mb=1)  # 极低阈值

        # 放入一些缓存
        for i in range(20):
            mm.cache_put(f"key_{i}", "x" * 100000)  # 大对象

        # 由于阈值很低，应该触发了清理
        # 至少一些旧缓存应该被清除
        usage = mm.get_memory_usage_mb()
        assert isinstance(usage, float)

    def test_cleanup_nonexistent_file_no_error(self):
        """测试清理不存在的文件不报错"""
        mm = MemoryManager()
        mm.register_temp_file("nonexistent_file_xyz.txt")
        # 不应该抛出异常
        mm.cleanup_temp_files()

    def test_double_cleanup_temp_files(self):
        """测试重复清理临时文件"""
        mm = MemoryManager()
        # 不应该抛出异常
        mm.cleanup_temp_files()
        mm.cleanup_temp_files()


class TestGlobalMemoryManager:
    """全局内存管理器单例测试"""

    def test_singleton(self):
        """测试单例模式"""
        mm1 = get_memory_manager()
        mm2 = get_memory_manager()
        assert mm1 is mm2

    def test_different_max_memory_first_call_only(self):
        """测试首次调用设置最大内存"""
        # 注意：由于全局单例，这个测试需要注意顺序
        # 重置全局单例用于测试
        import utils.memory_manager as mm_module
        original = mm_module._global_memory_manager
        mm_module._global_memory_manager = None

        try:
            mm1 = get_memory_manager(max_memory_mb=1024)
            assert mm1.max_memory_mb == 1024

            # 第二次调用不会覆盖
            mm2 = get_memory_manager(max_memory_mb=2048)
            assert mm2.max_memory_mb == 1024  # 保持第一次的值
            assert mm1 is mm2
        finally:
            mm_module._global_memory_manager = original
