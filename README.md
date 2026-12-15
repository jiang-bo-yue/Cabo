# Cabo 五人百点对战

你和四位 AI 同桌，内含 v7 模型，可在网页中查看行动提示。

## Windows 一键启动

1. 在 GitHub 上选择 Code → Download ZIP，完整解压到本地文件夹。
2. 双击 Start-Cabo.cmd。首次运行会通过官方脚本安装缺少的 uv，并联网准备 Python 3.12、NumPy 和 CPU 版 PyTorch，无需显卡。
3. 浏览器会自动打开。若没有打开，请复制窗口中的本机地址。游戏期间保持窗口开启，关闭窗口即可停止服务。

默认使用本机 8765 端口。端口被占用时会分配其他端口，每次启动都会创建独立牌局。

## 已有 Python 环境

在安装了 NumPy 和 PyTorch 的 Python 3.11+ 环境中，从项目根目录运行：

    python -m cabo.web_play --device cpu --open-browser

有 CUDA 环境时可将 cpu 换成 cuda。只加载可信的模型文件。
