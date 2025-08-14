# XDMA 驱动架构文档

## 1. 概述
XDMA 驱动是一个用于 Linux 内核的 DMA IP 核驱动程序，支持多种设备操作模式，包括字符设备接口、SG DMA 引擎和 XVC 功能。

## 2. 核心模块

### 2.1 字符设备接口 (`cdev_*.c`)
- **功能**：提供用户空间与内核空间的交互接口。
- **关键文件**：
  - `cdev_sgdma.c`：SG DMA 引擎的字符设备实现。
  - `cdev_xvc.c`：XVC 功能的字符设备实现。
  - `cdev_ctrl.c`：控制接口的实现。

### 2.2 SG DMA 引擎 (`cdev_sgdma.c`)
- **功能**：支持分散-聚集（Scatter-Gather）DMA 操作。
- **关键数据结构**：
  - `struct xdma_io_cb`：描述 DMA 传输的控制块。
  - `struct xdma_performance_ioctl`：性能统计相关的 IOCTL 结构。
  - `struct xdma_aperture_ioctl`：地址空间操作的 IOCTL 结构。

### 2.3 XVC 功能 (`cdev_xvc.c`)
- **功能**：支持 Xilinx Virtual Cable (XVC) 协议，用于调试 FPGA。
- **关键数据结构**：
  - `struct xvc_ioc`：XVC 操作的 IOCTL 结构。

### 2.4 核心库 (`libxdma.c`)
- **功能**：提供 DMA 驱动的核心功能，包括设备初始化、资源管理等。
- **关键数据结构**：
  - `struct xdma_dev`：描述 DMA 设备的全局结构。
  - `struct xdma_engine`：描述 DMA 引擎的结构。

## 3. 文件操作接口
- **`file_operations` 结构**：
  - `cdev_sgdma.c` 中定义了 `sgdma_fops`，支持 `read`、`write`、`ioctl` 等操作。
  - `cdev_xvc.c` 中定义了 `xvc_fops`，支持 `ioctl` 操作。

## 4. IOCTL 命令
- **SG DMA 引擎**：
  - `IOCTL_XDMA_PERF_START`：启动性能统计。
  - `IOCTL_XDMA_PERF_STOP`：停止性能统计。
  - `IOCTL_XDMA_PERF_GET`：获取性能统计结果。
  - `IOCTL_XDMA_APERTURE_R`：读取地址空间。
  - `IOCTL_XDMA_APERTURE_W`：写入地址空间。

- **XVC 功能**：
  - `XDMA_IOCXVC`：执行 XVC 操作。

## 5. 线程管理 (`xdma_thread.c`)
- **功能**：管理 DMA 驱动的线程，包括数据传输线程和事件处理线程。

## 6. 模块初始化 (`xdma_mod.c`)
- **功能**：驱动模块的初始化和卸载逻辑。

## 7. 总结
XDMA 驱动通过字符设备接口提供用户空间访问，支持 SG DMA 和 XVC 功能，核心逻辑集中在 `libxdma.c` 中。驱动模块化设计清晰，各功能模块职责明确。