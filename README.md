# DJI Thermal SDK 纯 Python 测温实现 (SDK-Free)

本项目是对 [DJI Thermal SDK](https://www.dji.com/cn/downloads/softwares/dji-thermal-sdk) 核心测温算法与 R-JPEG 格式解析的纯 Python / NumPy 向量化实现。

无需依赖官方 C SDK 或动态链接库，直接解算 DJI 各系列无人机红外热成像图像并输出摄氏度（float32）温度矩阵，计算结果与官方 SDK 保持 **100% 位级一致（Bit-Exact）**。

---

##  安装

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

##  机型协议与识别标记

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

在同一个 Linux Docker 容器（`python:3.12`）和 Python 进程中，交替调用官方 SDK 1.9 的 `libdirp.so` 和本仓库的 `measure_float32`。使用 DJI Thermal SDK 1.9 样本集的 54 张 R-JPEG，各测 20 轮，每种实现共测 1080 次。

**全样本平均耗时从 SDK 的 83.45 ms/张降到本仓库的 1.70 ms/张，实测加速约 49.0 倍。** 54 张图的 float32 输出逐字节一致，两边均匹配参考 SHA-256。

| 机型 | 样本数 | 官方 SDK（ms/张） | 本仓库（ms/张） | 加速比 |
| :--- | ---: | ---: | ---: | ---: |
| H20N | 5 | 55.76 | 1.27 | 43.8x |
| H20T | 4 | 26.89 | 1.61 | 16.7x |
| H30T | 5 | 298.34 | 3.64 | 81.9x |
| M2EA | 5 | 49.83 | 1.18 | 42.2x |
| M30T | 5 | 36.68 | 1.11 | 33.1x |
| M3T | 5 | 58.76 | 1.20 | 49.1x |
| M3TD | 10 | 36.55 | 1.35 | 27.0x |
| M4T | 5 | 41.96 | 1.49 | 28.2x |
| M5T | 5 | 247.79 | 3.57 | 69.5x |
| XT S | 5 | 17.55 | 0.92 | 19.0x |
| **全样本平均** | **54** | **83.45** | **1.70** | **49.0x** |

输入预先读入内存。SDK 计时包含输出缓冲区分配、句柄创建、`dirp_measure_ex` 和句柄销毁。本仓库计时覆盖 `measure_float32` 的完整调用。两边都排除了文件读写、容器启动和哈希校验。加速比以舍入前的平均耗时计算。

---

##  运行测试与基准测速

### 单元与位级回归测试

```bash
python -m unittest discover -s tests -v
```

包含官方 SDK 1.9 全部 54 个 R-JPEG 样本的位级回归测试（SHA-256 校验）。

### 性能基准测试

```bash
python benchmark.py --runs 9
```

此脚本测量本仓库实现，输出总体平均延迟、吞吐率（FPS）和各机型耗时。上面的对比通过 Python `ctypes` 直接调用官方动态库。
