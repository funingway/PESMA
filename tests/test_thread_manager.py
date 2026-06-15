"""thread_manager 模块单元测试"""
import time
import pytest
import threading
from core.thread_manager import TaskQueue, WorkerPool


class TestTaskQueue:
    """TaskQueue 单元测试"""

    def test_init(self):
        """测试初始化"""
        queue = TaskQueue(max_size=50)
        assert queue.pending_count == 0

    def test_put_and_get(self):
        """测试放入和取出任务"""
        queue = TaskQueue()
        queue.put("task1", lambda x: x + 1, 1)

        assert queue.pending_count == 1

        task_id, func, args, kwargs = queue.get(timeout=1.0)
        assert task_id == "task1"
        result = func(*args, **kwargs)
        assert result == 2

    def test_task_done(self):
        """测试任务完成标记"""
        queue = TaskQueue()
        queue.put("task1", lambda: None)
        queue.get(timeout=1.0)
        queue.task_done()

    def test_put_result(self):
        """测试保存和获取结果"""
        queue = TaskQueue()
        queue.put_result("task1", "result_value")

        assert queue.get_result("task1") == "result_value"
        assert queue.get_result("nonexistent") is None

    def test_clear_results(self):
        """测试清除结果"""
        queue = TaskQueue()
        queue.put_result("task1", "value1")
        queue.put_result("task2", "value2")

        queue.clear_results()
        assert queue.get_result("task1") is None
        assert queue.get_result("task2") is None

    def test_max_size(self):
        """测试最大队列大小"""
        queue = TaskQueue(max_size=2)
        queue.put("task1", lambda: None)
        queue.put("task2", lambda: None)

        # 第三个应该阻塞（使用 timeout 避免永久阻塞）
        # 注：put 会阻塞，这里只验证队列大小限制在构造时设置
        assert queue.pending_count == 2


class TestWorkerPool:
    """WorkerPool 单元测试"""

    def test_init(self):
        """测试初始化"""
        pool = WorkerPool(max_workers=2, name_prefix="Test")
        assert pool.max_workers == 2
        pool.shutdown(wait=False)

    def test_submit_and_result(self):
        """测试提交任务并获取结果"""
        pool = WorkerPool(max_workers=2)

        def simple_task(x, y):
            return x + y

        future = pool.submit("add", simple_task, 1, 2)
        result = future.result(timeout=5.0)

        assert result == 3
        pool.shutdown()

    def test_submit_with_exception(self):
        """测试任务异常处理"""
        pool = WorkerPool(max_workers=2)

        def failing_task():
            raise ValueError("test error")

        future = pool.submit("fail", failing_task)

        with pytest.raises(ValueError, match="test error"):
            future.result(timeout=5.0)

        pool.shutdown()

    def test_get_future(self):
        """测试获取 Future"""
        pool = WorkerPool(max_workers=2)

        future = pool.submit("task1", lambda: 42)
        retrieved = pool.get_future("task1")

        assert retrieved is future
        pool.shutdown()

    def test_cancel_task(self):
        """测试取消任务"""
        pool = WorkerPool(max_workers=2)

        def slow_task():
            time.sleep(5)
            return 42

        future = pool.submit("slow", slow_task)
        cancelled = pool.cancel_task("slow")

        # 可能取消成功，也可能任务已经开始执行
        assert isinstance(cancelled, bool)

        pool.shutdown(wait=False)

    def test_cleanup_futures(self):
        """测试清理已完成的 Future"""
        pool = WorkerPool(max_workers=2)

        pool.submit("task1", lambda: 1)
        pool.submit("task2", lambda: 2)

        # 等待完成
        pool.wait_all(timeout=5.0)
        pool.cleanup_futures()

        # 已完成的 future 应该被清理
        assert pool.get_future("task1") is None
        assert pool.get_future("task2") is None

        pool.shutdown()

    def test_context_manager(self):
        """测试上下文管理器"""
        results = []

        with WorkerPool(max_workers=2) as pool:
            future = pool.submit("task", lambda: results.append(42))
            future.result(timeout=5.0)

        assert results == [42]
        # 上下文退出后线程池已关闭

    def test_shutdown_inactive(self):
        """测试关闭后提交任务"""
        pool = WorkerPool(max_workers=1)
        pool.shutdown(wait=True)

        with pytest.raises(RuntimeError, match="shutting down"):
            pool.submit("task", lambda: None)

    def test_multiple_workers(self):
        """测试多线程并发执行"""
        pool = WorkerPool(max_workers=4)
        results = []
        lock = threading.Lock()

        def worker(idx):
            time.sleep(0.1)
            with lock:
                results.append(idx)
            return idx

        futures = []
        for i in range(8):
            future = pool.submit(f"worker_{i}", worker, i)
            futures.append(future)

        # 等待所有完成
        for f in futures:
            f.result(timeout=10.0)

        assert len(results) == 8
        assert sorted(results) == list(range(8))

        pool.shutdown()
