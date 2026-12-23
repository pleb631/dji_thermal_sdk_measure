# DJI Thermal SDK 纯 Python 测温实现 (SDK-Free)

本项目是对 [DJI Thermal SDK](https://www.dji.com/cn/downloads/softwares/dji-thermal-sdk) 核心测温算法与 R-JPEG 格式解析的纯 Python / NumPy 向量化实现。

无需依赖官方 C SDK 或动态链接库，直接解算 DJI 各系列无人机红外热成像图像并输出摄氏度（float32）温度矩阵，计算结果与官方 SDK 保持 **100% 位级一致（Bit-Exact）**。

由于彻底脱离了官方闭源的 x86_64 C SDK（`libdirp.so`），本项目可直接运行在 **ARM（如 NVIDIA Jetson、树莓派、Apple Silicon、ARM64 服务器）** 等非 x86 架构以及 **Linux / macOS / Windows** 跨平台环境中。

> **在线演示 Demo**：[https://pleb631.github.io/dji_thermal_sdk_measure/](https://pleb631.github.io/dji_thermal_sdk_measure/)（纯浏览器端 Pyodide 本地解算，支持左键画框局部测温、右键拖拽平移、滚轮缩放及中英文切换）

---

## 安装

要求 Python 3.10+（自动安装依赖 `numpy>=1.20.0`）：

```bash
pip install dji-thermal-measurement
```

或使用 `uv`：

```bash
uv add dji-thermal-measurement
```

从源码本地安装（用于开发或运行测试）：

```bash
git clone https://github.com/pleb631/dji_thermal_sdk_reverse.git
cd dji_thermal_sdk_reverse
pip install -e .
```

---

## 快速使用

### Python API

```python
from thermal_measurement import measure_float32

# 读取 DJI R-JPEG 二进制文件
with open("DJI_0001_R.JPG", "rb") as f:
    jpeg_bytes = f.read()

# 解算温度矩阵（单位：摄氏度）
temperatures, (height, width) = measure_float32(jpeg_bytes)

# temperatures 为 NumPy float32 数组，可直接 reshape
temp_grid = temperatures.reshape((height, width))
print(f"分辨率: {width}x{height}")
print(
    f"最高温: {temp_grid.max():.2f}°C, 最低温: {temp_grid.min():.2f}°C, 均温: {temp_grid.mean():.2f}°C"
)
```

---

### CLI 命令行

安装后可直接使用 `dji-thermal-measure` 命令，或通过模块调用：

```bash
dji-thermal-measure -s input_R.jpg -o output.raw -a measure --measurefmt float32
# 或
python -m thermal_measurement.radiometry -s input_R.jpg -o output.raw -a measure --measurefmt float32
```

## 机型协议与识别标记

程序通过解析 JPEG 二进制流中的 **APP 私有标记段及其魔数签名（Magic Bytes）** 自动识别协议与测温算法，无需依赖外部机型元数据：

| 内部协议 | JPEG 标记段 | 识别特征 (Magic Bytes) | 涵盖机型 / 模式 |
| :--- | :--- | :--- | :--- |
| **XT S** | **APP2** (`0xFFE2`) | `b"Plug"` | Zenmuse XT S |
| **GIRP** | **APP4** (`0xFFE4`) | `b"\xff\xd2\xd1\xffgirp"` | Matrice 30T（双增益差分模式） |
| **HIRP** | **APP4** (`0xFFE4`) | `b"\xff\xd2\xd1\xffhirp"` | Matrice 3TD、Matrice 4T（微测辐射计逆响应） |
| **DIRP** | **APP4** (`0xFFE4`) | `b"\xaa\x55\x12\x06"` | Zenmuse H20T（APP4 多项式校准） |
| **IIRP** | **APP4** (`0xFFE4`) | `b"\xff\xd2\xd1\xffiirp"` 或通用兜底 | H20N, H30T, M2EA, M3T 及标准测温模式 |
| **IIRP (SNR→TPD)** | **APP4** (`0xFFE4`) + **APP5** (`0xFFE5`) | `b"\xff\xd2\xd1\xffiirp"` 且 `header[153:157] == 0x40300`、`header[94:96]` 为 `5` 或 `12`（APP5 含 `kt`/`bt`/`nuc` 表） | Matrice 5T（M5T） |

---

## 官方 SDK 与本仓库的性能对比

在同一个 Linux Docker 容器（`python:3.12`）和 Python 进程中，通过 [benchmark_sdk.py](benchmark_sdk.py) 交替调用官方 SDK 1.9 的 `libdirp.so` 和本仓库的 `measure_float32`。使用 DJI Thermal SDK 1.9 样本集的 54 张 R-JPEG，每张样本预先创建常驻 SDK 句柄并预热（`--warmup 3`），再正式测速 20 轮（`--runs 20`），每种实现共测 1080 次。

**全样本平均耗时从 SDK 的 72.76 ms/张降到本仓库的 1.71 ms/张，实测加速约 42.6 倍。** 54 张图的 float32 输出逐字节一致，两边均匹配参考 SHA-256。

| 机型 | 样本数 | 官方 SDK（ms/张） | 本仓库（ms/张） | 加速比 |
| :--- | ---: | ---: | ---: | ---: |
| H20N | 5 | 47.44 | 1.19 | 39.8x |
| H20T | 4 | 13.95 | 1.57 | 8.9x |
| H30T | 5 | 284.25 | 3.71 | 76.6x |
| M2EA | 5 | 41.71 | 1.15 | 36.4x |
| M30T | 5 | 29.84 | 1.05 | 28.3x |
| M3T | 5 | 51.08 | 1.20 | 42.6x |
| M3TD | 10 | 26.47 | 1.30 | 20.3x |
| M4T | 5 | 30.84 | 1.50 | 20.6x |
| M5T | 5 | 232.71 | 3.89 | 59.9x |
| XT S | 5 | 3.82 | 0.91 | 4.2x |
| **全样本平均** | **54** | **72.76** | **1.71** | **42.6x** |

输入预先读入内存。SDK 计时仅包含输出缓冲区分配与 `dirp_measure_ex` 调用，句柄的创建（`dirp_create_from_rjpeg`）与销毁（`dirp_destroy`）作为常驻初始化排除在计时之外；本仓库计时覆盖 `measure_float32` 的完整调用（含 JPEG 段解析与数组分配）。正式计时前双方均执行 3 轮 warmup 预热，每轮交替调用顺序；两边均排除了文件读写、容器启动和哈希校验。加速比以舍入前的平均耗时计算。

---

## 运行测试与基准测速

### 单元与位级回归测试

```bash
python -m unittest discover -s tests -v
```

包含官方 SDK 1.9 全部 54 个 R-JPEG 样本的位级回归测试（SHA-256 校验）。

### 性能基准测试

```bash
python benchmark.py --runs 9
```

此脚本测量本仓库实现，输出总体平均延迟、吞吐率（FPS）和各机型耗时。如需在 Linux x86_64 环境复现与官方 SDK 的对比测试，可运行：

```bash
LD_LIBRARY_PATH=.dji-sdk python benchmark_sdk.py --runs 20 --warmup 3
```
