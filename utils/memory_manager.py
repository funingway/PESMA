"""内存管理模块 - 动态内存监控与缓存清理"""
import gc
import os
import weakref
import threading
from collections import OrderedDict
from typing import Any, Callable, Optional
import sys


class MemoryManager:
    """内存管理器：监控内存使用，自动清理缓存"""

    def __init__(self, max_memory_mb: int = 4096):
        self.max_memory_mb = max_memory_mb
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()
        self._temp_files: list = []
        self._callbacks: list[Callable] = []

    def register_temp_file(self, filepath: str):
        """注册临时文件，程序退出时自动删除"""
        self._temp_files.append(filepath)

    def register_cleanup_callback(self, callback: Callable):
        """注册清理回调"""
        self._callbacks.append(callback)

    def cache_put(self, key: str, value: Any):
        """存入缓存（LRU策略）"""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = value
            self._check_memory()

    def cache_get(self, key: str) -> Optional[Any]:
        """从缓存获取"""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def cache_remove(self, key: str):
        """从缓存删除"""
        with self._lock:
            if key in self._cache:
                del self._cache[key]

    def cache_clear(self):
        """清空所有缓存"""
        with self._lock:
            self._cache.clear()

    def get_memory_usage_mb(self) -> float:
        """获取当前进程内存使用量（MB）"""
        try:
            import psutil
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / (1024 * 1024)
        except ImportError:
            # 后备方案：粗略估计
            total = 0
            for obj in gc.get_objects():
                try:
                    total += sys.getsizeof(obj)
                except (TypeError, RuntimeError):
                    pass
            return total / (1024 * 1024)

    def _check_memory(self):
        """检查内存使用，超过阈值则清理"""
        usage = self.get_memory_usage_mb()
        if usage > self.max_memory_mb * 0.9:  # 90% 阈值时开始清理
            # 清除一半最旧的缓存
            remove_count = max(1, len(self._cache) // 2)
            for _ in range(remove_count):
                if self._cache:
                    self._cache.popitem(last=False)
            gc.collect()

    def cleanup_temp_files(self):
        """清理所有临时文件"""
        for f in self._temp_files:
            try:
                if os.path.exists(f):
                    os.remove(f)
            except Exception:
                pass
        self._temp_files.clear()

    def cleanup_all(self):
        """执行完整的清理流程"""
        self.cache_clear()
        self.cleanup_temp_files()
        for cb in self._callbacks:
            try:
                cb()
            except Exception:
                pass
        gc.collect()

    def __del__(self):
        self.cleanup_all()


# 全局内存管理器单例
_global_memory_manager: Optional[MemoryManager] = None
_lock = threading.Lock()


def get_memory_manager(max_memory_mb: int = 4096) -> MemoryManager:
    """获取全局内存管理器单例"""
    global _global_memory_manager
    with _lock:
        if _global_memory_manager is None:
            _global_memory_manager = MemoryManager(max_memory_mb)
        return _global_memory_manager
