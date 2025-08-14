# CUDA XDMA 面向对象测试程序

## 概述

这是原始 `cuda_xdma_real.cu` 程序的面向对象重构版本。使用现代C++类设计，提供了更好的代码组织、可维护性和可扩展性。

## 主要改进

### 1. 面向对象设计
- **XDMADevice类**: 封装XDMA设备操作，支持自动资源管理
- **CUDAManager类**: 管理CUDA资源和设备初始化
- **Statistics类**: 线程安全的统计信息管理
- **DataTransfer类**: 封装数据传输逻辑
- **TestRunner类**: 协调整个测试流程

### 2. 现代C++特性
- RAII (Resource Acquisition Is Initialization) 资源管理
- 智能指针 (std::unique_ptr) 自动内存管理
- 移动语义支持
- 异常安全的错误处理
- 类型安全的常量定义

### 3. 改进的架构
- 清晰的职责分离
- 更好的错误处理和异常安全
- 线程安全的统计信息
- 可配置的测试参数
- 更好的代码复用性

## 类结构说明

### XDMADevice
```cpp
class XDMADevice {
public:
    bool open(const std::string& device_path, bool write_mode = false);
    void close();
    bool registerCudaMemory(void* cuda_ptr, size_t size);
    bool unregisterCudaMemory(void* cuda_ptr, size_t size);
    int64_t read(void* buffer, size_t size, uint64_t offset);
    int64_t write(const void* buffer, size_t size, uint64_t offset);
};
```
- 封装平台相关的设备操作
- 自动资源清理
- CUDA内存注册管理

### CUDAManager
```cpp
class CUDAManager {
public:
    bool initialize(int device_id = 0);
    void* allocateMemory(size_t size);
    void freeMemory(void* ptr);
    void synchronize();
};
```
- CUDA设备和内存管理
- 自动跟踪分配的内存
- 异常安全的资源清理

### Statistics
```cpp
class Statistics {
public:
    void recordTransfer(size_t bytes, bool success = true);
    void updateBandwidth();
    void printStats(bool force = false);
    double getCurrentBandwidth() const;
    double getAverageBandwidth() const;
};
```
- 线程安全的统计信息管理
- 实时带宽计算
- 峰值和平均性能跟踪

### DataTransfer
```cpp
class DataTransfer {
public:
    bool initialize(size_t buffer_size);
    bool performTransfer(uint64_t fpga_address, bool write_mode = false);
    bool processData();
    void printSampleData(int num_samples = 10);
};
```
- 封装数据传输逻辑
- 支持读写操作
- 集成CUDA数据处理

### TestRunner
```cpp
class TestRunner {
public:
    bool initialize(const TestConfig& config);
    int runTest();
private:
    bool runWriteTest();
    bool runReadTest();
    void channelWorker(int channel_id);
    void statisticsWorker();
};
```
- 协调整个测试流程
- 多线程管理
- 配置驱动的测试执行

## 编译和使用

### 编译
```bash
# 使用提供的Makefile
make -f Makefile_oop

# 或者手动编译
nvcc -std=c++14 -arch=sm_75 -O2 -I../xdma cuda_xdma_real_oop.cu -lcuda -lcudart -lpthread -o cuda_xdma_real_oop
```

### 使用方法
```bash
# 基本读取测试
./cuda_xdma_real_oop -r

# 多通道循环测试
./cuda_xdma_real_oop -r -c 4 -l 100

# 写入测试
./cuda_xdma_real_oop -w -s 16

# 详细模式（包含数据处理）
./cuda_xdma_real_oop -r -v -f output.bin

# 查看帮助
./cuda_xdma_real_oop -h
```

### 命令行参数
- `-a ADDR`: FPGA地址 (默认: 0x0)
- `-s SIZE`: 传输大小(MB) (默认: 8 MB)
- `-w`: 仅写入模式
- `-r`: 仅读取模式 (默认)
- `-b`: 读写模式
- `-f FILE`: 保存数据到文件
- `-l [COUNT]`: 循环模式 (无限或指定次数)
- `-c COUNT`: C2H通道数量 (1-4)
- `-v`: 详细模式 (处理数据)
- `-h`: 显示帮助

## 与原版本的对比

| 特性 | 原版本 | 面向对象版本 |
|------|--------|-------------|
| 代码组织 | 函数式 | 类封装 |
| 资源管理 | 手动 | RAII自动 |
| 错误处理 | 返回码 | 异常+返回码 |
| 内存管理 | 手动跟踪 | 智能指针 |
| 线程安全 | 部分 | 完全线程安全 |
| 可扩展性 | 有限 | 高度可扩展 |
| 代码复用 | 低 | 高 |
| 维护性 | 中等 | 高 |

## 设计优势

1. **模块化**: 每个类负责特定功能，便于测试和维护
2. **可扩展**: 易于添加新的设备类型或传输模式
3. **安全性**: RAII确保资源正确释放，异常安全
4. **性能**: 保持原有性能，增加了更好的统计信息
5. **可读性**: 清晰的类接口和职责分离

## 未来扩展

- 支持更多XDMA设备类型
- 添加配置文件支持
- 实现插件架构
- 添加图形界面
- 支持分布式测试

## 注意事项

1. 需要C++14或更高版本编译器
2. 确保XDMA驱动正确安装
3. 根据GPU架构调整CUDA编译参数
4. 在Windows上需要调整编译设置