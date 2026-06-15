#!/usr/bin/env python
"""视频智能添加字幕软件 - IASR System
入口文件
"""
import sys
import os
import traceback


def get_project_root():
    """获取项目根目录（兼容开发环境和PyInstaller打包环境）"""
    if getattr(sys, 'frozen', False):
        # PyInstaller 打包环境
        # sys._MEIPASS 是临时解压目录，包含所有模块和数据文件
        return getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
    else:
        # 开发环境
        return os.path.dirname(os.path.abspath(__file__))


def get_user_data_root():
    """获取用户数据根目录（temp/logs/output 等运行时数据）"""
    if getattr(sys, 'frozen', False):
        # PyInstaller 打包环境：数据放在 exe 同级目录
        return os.path.dirname(sys.executable)
    else:
        return os.path.dirname(os.path.abspath(__file__))


# 项目根目录（只读资源）
PROJECT_ROOT = get_project_root()

# 用户数据根目录（可写数据）
USER_DATA_ROOT = get_user_data_root()

# 将项目根目录添加到 Python 路径
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def setup_environment():
    """设置环境变量"""
    # 设置临时目录（用户数据位置）
    temp_dir = os.path.join(USER_DATA_ROOT, "temp")
    os.makedirs(temp_dir, exist_ok=True)
    os.environ["TMPDIR"] = temp_dir

    # 设置日志目录
    log_dir = os.path.join(USER_DATA_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # 设置输出目录
    output_dir = os.path.join(USER_DATA_ROOT, "output")
    os.makedirs(output_dir, exist_ok=True)

    # CohereX 模型路径（软链接或直接引用）
    model_dir = os.path.join(USER_DATA_ROOT, "models")
    os.makedirs(model_dir, exist_ok=True)

    # 设置 HuggingFace 缓存目录
    hf_cache = os.path.join(USER_DATA_ROOT, ".cache", "huggingface")
    os.makedirs(hf_cache, exist_ok=True)
    os.environ["HF_HOME"] = hf_cache
    os.environ["TRANSFORMERS_CACHE"] = hf_cache


def check_dependencies():
    """检查关键依赖

    Returns:
        (all_ok: bool, missing_critical: list, missing_optional: list)
    """
    critical_missing = []
    optional_missing = []

    # 关键依赖（缺少则无法启动 UI）
    try:
        import cv2
    except ImportError:
        critical_missing.append("opencv-python")

    try:
        from PyQt5 import QtCore
    except ImportError:
        critical_missing.append("PyQt5")

    try:
        import numpy
    except ImportError:
        critical_missing.append("numpy")

    try:
        import ffmpeg
    except ImportError:
        critical_missing.append("ffmpeg-python")

    # 可选依赖（缺少则禁用对应功能）
    try:
        import torch
    except ImportError:
        optional_missing.append("torch (PyTorch) - GPU 加速和 ASR 功能不可用")

    try:
        import coherex
    except ImportError:
        optional_missing.append("coherex (CohereX) - 语音识别功能不可用")

    try:
        import sounddevice
    except ImportError:
        optional_missing.append("sounddevice - 音频播放功能不可用")

    if critical_missing:
        print("=" * 60)
        print("错误: 以下关键依赖缺失，请先安装：")
        for m in critical_missing:
            print(f"  - {m}")
        print("=" * 60)
        return False, critical_missing, optional_missing

    if optional_missing:
        print("-" * 60)
        print("警告: 以下可选依赖缺失，部分功能将不可用：")
        for m in optional_missing:
            print(f"  - {m}")
        print("-" * 60)

    return True, critical_missing, optional_missing


def _write_step(step: str):
    """写入启动步骤标记文件（用于诊断启动问题）"""
    try:
        step_path = os.path.join(USER_DATA_ROOT, "_startup_step.txt")
        with open(step_path, "w") as f:
            f.write(f"{step}\n")
            f.flush()
    except Exception:
        pass


def main():
    """主函数"""
    # 确保有输出（在 PyInstaller 环境中 stdout 可能被缓冲）
    try:
        sys.stdout = open(sys.stdout.fileno(), 'w', buffering=1) if hasattr(sys.stdout, 'fileno') else sys.stdout
        sys.stderr = open(sys.stderr.fileno(), 'w', buffering=1) if hasattr(sys.stderr, 'fileno') else sys.stderr
    except Exception:
        pass

    _write_step("main_start")

    # 早期启动诊断文件
    diag_path = os.path.join(USER_DATA_ROOT, "_iasr_diag.txt")
    try:
        with open(diag_path, "w") as f:
            f.write(f"main() started\n")
            f.write(f"frozen={getattr(sys, 'frozen', False)}\n")
            f.write(f"PROJECT_ROOT={PROJECT_ROOT}\n")
            f.write(f"USER_DATA_ROOT={USER_DATA_ROOT}\n")
            f.write(f"executable={sys.executable}\n")
            f.flush()
    except Exception:
        pass

    print("=" * 60)
    print("  视频智能添加字幕软件 - IASR System v1.0.0")
    print("=" * 60)
    sys.stdout.flush()

    _write_step("banner_printed")

    # 设置环境
    setup_environment()
    _write_step("env_setup_done")

    # 检查依赖
    deps_ok, missing_critical, missing_optional = check_dependencies()
    if not deps_ok:
        sys.exit(1)
    _write_step("deps_ok")

    # 初始化日志
    from utils.logger import setup_logger
    logger = setup_logger("IASRSystem")
    _write_step("logger_ready")

    try:
        # 启动 Qt 应用
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtCore import Qt
        _write_step("qt_imported")

        # 高DPI支持
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

        app = QApplication(sys.argv)
        app.setApplicationName("IASR System")
        app.setApplicationVersion("1.0.0")
        app.setOrganizationName("IASR")
        _write_step("qapp_created")

        # 创建主窗口
        from ui.main_window import MainWindow
        _write_step("mainwindow_imported")
        try:
            window = MainWindow()
            _write_step("mainwindow_created")
        except Exception as mw_err:
            _write_step(f"mainwindow_error: {mw_err}")
            raise
        window.show()
        _write_step("mainwindow_shown")

        # 写入启动标记文件
        import datetime
        startup_marker = os.path.join(USER_DATA_ROOT, "temp", ".startup_marker")
        os.makedirs(os.path.dirname(startup_marker), exist_ok=True)
        with open(startup_marker, "w") as f:
            f.write(f"IASRSystem started at {datetime.datetime.now()}\n")

        logger.info("应用启动成功")
        print("应用已启动，请加载视频文件开始使用。")
        _write_step("app_ready")

        # 运行事件循环
        exit_code = app.exec_()
        sys.exit(exit_code)

    except Exception as e:
        logger.exception(f"应用启动失败: {e}")
        print(f"\n错误: 应用启动失败\n{traceback.format_exc()}")
        _write_step(f"error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
