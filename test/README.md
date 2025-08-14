# CUDA XDMA 测试程序

本目录包含用于测试CUDA与XDMA驱动交互的示例程序，用于从FPGA读取数据并在GPU中处理。

## 文件说明

- `cuda_xdma_test.c`: 基础的CUDA XDMA测试程序（Linux环境）
- `cuda_xdma_advanced.cu`: 高级CUDA XDMA测试程序，包含更多功能（Linux环境）
- `cuda_xdma_windows.cu`: Windows环境下的CUDA XDMA测试程序
- `cuda_xdma_real.cu`: 实际可用的CUDA XDMA测试程序，支持Linux和Windows
- `Makefile`: 用于使用make命令编译测试程序
- `CMakeLists.txt`: 用于使用CMake构建系统编译测试程序

## 编译说明

### 使用Make编译

#### Linux环境

在Linux环境下编译CUDA程序需要安装CUDA工具包和GCC编译器。

```bash
# 编译所有测试程序
make

# 编译特定测试程序
make cuda_xdma_test
make cuda_xdma_advanced
make cuda_xdma_real

# 清理编译产物
make clean
```

#### Windows环境

在Windows环境下使用Make需要安装MinGW或MSYS2。

```cmd
:: 编译所有测试程序
make

:: 编译特定测试程序
make cuda_xdma_test.exe
make cuda_xdma_advanced.exe
make cuda_xdma_windows.exe
make cuda_xdma_real.exe

:: 清理编译产物
make clean
```

### 使用CMake编译

CMake提供了更好的跨平台支持。

#### Linux环境

```bash
# 创建构建目录
mkdir build
cd build

# 配置和构建
cmake ..
make

# 安装（可选）
make install
```

#### Windows环境

```cmd
:: 创建构建目录
mkdir build
cd build

:: 配置和构建（使用Visual Studio生成器）
cmake .. -G "Visual Studio 16 2019" -A x64
cmake --build . --config Release

:: 安装（可选）
cmake --install . --config Release
```

## 使用说明

### 前提条件

1. 已安装XDMA驱动
2. FPGA已正确配置并通过PCIe连接到主机
3. CUDA环境已正确安装

### 运行测试程序

#### Linux环境

```bash
# 运行基础测试程序
./cuda_xdma_test

# 运行高级测试程序
./cuda_xdma_advanced

# 运行实际测试程序（带参数）
./cuda_xdma_real -a 0x1000 -s 1048576 -r  # 从FPGA地址0x1000读取1MB数据
./cuda_xdma_real -a 0x2000 -s 2097152 -w  # 向FPGA地址0x2000写入2MB数据
./cuda_xdma_real -a 0x3000 -s 4194304 -b  # 在FPGA地址0x3000读写4MB数据
```

#### Windows环境

```cmd
:: 运行Windows测试程序
cuda_xdma_windows.exe

:: 运行实际测试程序（带参数）
cuda_xdma_real.exe -a 0x1000 -s 1048576 -r  :: 从FPGA地址0x1000读取1MB数据
cuda_xdma_real.exe -a 0x2000 -s 2097152 -w  :: 向FPGA地址0x2000写入2MB数据
cuda_xdma_real.exe -a 0x3000 -s 4194304 -b  :: 在FPGA地址0x3000读写4MB数据
```

### cuda_xdma_real 命令行参数

`cuda_xdma_real` 程序支持以下命令行参数：

- `-a ADDR`: FPGA地址，用于读取或写入数据（默认：0x0）
- `-s SIZE`: 传输数据大小，以字节为单位（默认：4MB）
- `-r`: 仅从FPGA读取数据（默认）
- `-w`: 仅向FPGA写入数据
- `-b`: 同时读写FPGA数据
- `-h, --help`: 显示帮助信息

## 程序工作原理

这些测试程序展示了如何使用CUDA与XDMA驱动交互，主要流程如下：

1. 打开XDMA设备文件（Linux下为`/dev/xdma0_c2h_0`，Windows下为`\\.\xdma0_c2h_0`）
2. 在GPU上分配内存
3. 使用XDMA驱动从FPGA读取数据到GPU内存
4. 在GPU上处理数据
5. 将处理后的数据复制回主机内存进行验证

## 注意事项

- 这些程序假设XDMA驱动支持直接将数据传输到GPU内存。在实际使用中，可能需要根据具体的驱动实现进行调整。
- FPGA地址（`FPGA_ADDR`）和传输大小（`TRANSFER_SIZE`）需要根据实际情况进行调整。
- 在Windows环境下，设备路径可能需要根据实际安装情况进行调整。

## 高级用法

### 直接GPU内存访问

XDMA驱动中的`cdev_cuda.c`提供了直接访问GPU内存的功能，通过NVIDIA P2P（Peer-to-Peer）技术实现。这允许FPGA直接读写GPU内存，无需通过主机内存中转，从而提高数据传输效率。

关键函数：
- `cdev_cuda_get_sg_table`: 获取GPU内存的散列表
- `cdev_cuda_put_sg_table`: 释放GPU内存的散列表

这些函数在XDMA驱动内部使用，用户程序通常不需要直接调用它们，而是通过标准的文件操作（如`read`/`write`）来使用这些功能。

### 性能优化

为了获得最佳性能，请考虑以下几点：

1. 使用页锁定（pinned）内存：使用`cudaMallocHost`而不是`malloc`分配主机内存，以减少主机和设备之间的数据传输开销。
2. 使用异步操作：使用CUDA流和异步内存操作，可以重叠计算和数据传输。
3. 批处理：尽可能批量处理数据，减少API调用次数。
4. 内存对齐：确保内存地址和大小按照适当的边界对齐，以获得最佳性能。

## 故障排除

如果遇到问题，请检查：

1. XDMA驱动是否正确安装
2. FPGA是否正确配置
3. 设备文件路径是否正确
4. 是否有足够的权限访问设备文件
5. CUDA驱动和运行时是否兼容

### 常见错误

1. **设备文件打开失败**：确保XDMA驱动已加载，并且设备文件路径正确。
2. **读写操作失败**：检查FPGA地址和大小是否有效，以及是否有足够的权限。
3. **CUDA错误**：确保CUDA驱动和运行时已正确安装，并且GPU支持所需的CUDA功能。

## 开发者信息

如需进一步开发或修改这些测试程序，请参考以下资源：

- NVIDIA CUDA文档：https://docs.nvidia.com/cuda/
- Xilinx XDMA驱动文档：https://www.xilinx.com/products/intellectual-property/pcie-dma.html