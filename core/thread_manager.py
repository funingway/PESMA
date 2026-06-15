"""线程管理模块 - 线程池与任务队列"""
import threading
import queue
from concurrent.futures import ThreadPoolExecutor, Future
from typing import Callable, Any, Optional, Dict
import logging

logger = logging.getLogger("IASRSystem")


class TaskQueue:
    """任务队列管理器"""

    def __init__(self, max_size: int = 100):
        self._queue: queue.Queue = queue.Queue(maxsize=max_size)
        self._results: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._task_counter = 0
        self._completed = threading.Event()

    def put(self, task_id: str, func: Callable, *args, **kwargs):
        """添加任务到队列"""
        self._queue.put((task_id, func, args, kwargs))

    def get(self, timeout: float = None) -> tuple:
        """从队列获取任务"""
        return self._queue.get(timeout=timeout)

    def task_done(self):
        """标记任务完成"""
        self._queue.task_done()

    def put_result(self, task_id: str, result: Any):
        """保存任务结果"""
        with self._lock:
            self._results[task_id] = result

    def get_result(self, task_id: str) -> Optional[Any]:
        """获取任务结果"""
        with self._lock:
            return self._results.get(task_id)

    def clear_results(self):
        """清除所有结果"""
        with self._lock:
            self._results.clear()

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()


class WorkerPool:
    """工作线程池"""

    def __init__(self, max_workers: int = 4, name_prefix: str = "Worker"):
        self.max_workers = max_workers
        self.executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix=name_prefix
        )
        self._futures: dict[str, Future] = {}
        self._lock = threading.Lock()
        self._active = True

    def submit(self, task_id: str, fn: Callable, *args, **kwargs) -> Future:
        """提交任务到线程池

        Args:
            task_id: 任务标识符
            fn: 要执行的函数
            *args, **kwargs: 函数参数

        Returns:
            concurrent.futures.Future 对象
        """
        if not self._active:
            raise RuntimeError("WorkerPool is shutting down")

        future = self.executor.submit(fn, *args, **kwargs)
        with self._lock:
            self._futures[task_id] = future
        return future

    def get_future(self, task_id: str) -> Optional[Future]:
        """获取任务Future"""
        with self._lock:
            return self._futures.get(task_id)

    def cancel_task(self, task_id: str) -> bool:
        """取消指定任务"""
        with self._lock:
            future = self._futures.pop(task_id, None)
            if future and not future.done():
                return future.cancel()
        return False

    def wait_all(self, timeout: float = None):
        """等待所有任务完成"""
        import concurrent.futures
        with self._lock:
            futures = list(self._futures.values())
        if futures:
            concurrent.futures.wait(futures, timeout=timeout)

    def cleanup_futures(self):
        """清理已完成的future"""
        with self._lock:
            self._futures = {
                k: v for k, v in self._futures.items()
                if not v.done()
            }

    def shutdown(self, wait: bool = True):
        """关闭线程池"""
        self._active = False
        self.executor.shutdown(wait=wait, cancel_futures=not wait)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown(wait=True)
        return False
