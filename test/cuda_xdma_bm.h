#ifndef CUDA_XDMA_OOP_H
#define CUDA_XDMA_OOP_H

// Standard C++ headers
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <memory>
#include <vector>
#include <string>
#include <array>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <algorithm>
#include <limits>

#ifdef _WIN32
#include <windows.h>
#include <conio.h>  // For _kbhit() and _getch()
#include <signal.h> // For signal handling
#include <io.h>
#include <fcntl.h>
#else
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <sys/select.h>
#include <signal.h>
#endif

// CUDA headers
#include <cuda_runtime.h>
#include <cuda.h>

#ifndef _WIN32
#include "../xdma/cdev_cuda_api.h"
#endif

// Constants
namespace Constants {
constexpr uint64_t FPGA_ADDR = 0x0;
constexpr size_t TRANSFER_SIZE = 64 * 1024 * 1024; // 64 MB
constexpr int THREADS_PER_BLOCK = 256;
constexpr int MAX_C2H_CHANNELS = 4;
constexpr int STATS_UPDATE_INTERVAL_MS = 100;
constexpr int STATS_PRINT_INTERVAL_MS = 1000;
} // namespace Constants

// Platform-specific types
#ifdef _WIN32
using FileHandle = HANDLE;
const FileHandle INVALID_FILE = INVALID_HANDLE_VALUE;
#else
using FileHandle = int;
const FileHandle INVALID_FILE = -1;
#endif

// CUDA error checking macros
#define CUDA_CHECK(call)                                            \
  do {                                                              \
    cudaError_t error = call;                                       \
    if (error != cudaSuccess) {                                     \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__  \
                << " - " << cudaGetErrorString(error) << std::endl; \
      throw std::runtime_error("CUDA error");                       \
    }                                                               \
  } while (0)

#define CUDA_DRIVER_CHECK(call)                                           \
  do {                                                                    \
    CUresult error = call;                                                \
    if (error != CUDA_SUCCESS) {                                          \
      const char *error_str;                                              \
      cuGetErrorString(error, &error_str);                                \
      std::cerr << "CUDA driver error at " << __FILE__ << ":" << __LINE__ \
                << " - " << error_str << std::endl;                       \
      throw std::runtime_error("CUDA driver error");                      \
    }                                                                     \
  } while (0)

// Forward declarations
class XDMADevice;
class CUDAManager;
class Statistics;
class DataTransfer;
class TestRunner;

// Global exit flag for signal handling
extern std::atomic<bool> g_exit_requested;

// Utility functions namespace
namespace Utils {
// Get current time in seconds
double getCurrentTime();

// Check if 'q' key is pressed (non-blocking)
bool checkQuitKey();

// Set exit flag safely
void setExitFlag();

// Check exit flag safely
bool isExitRequested();
} // namespace Utils

// CUDA kernel declarations
__global__ void processData(uint32_t *data, int num_elements);
__global__ void initData(uint32_t *data, int num_elements);
__global__ void kernelPrint(uint32_t *data, int N);

// XDMA Device Class
class XDMADevice {
public:
  XDMADevice() = default;
  ~XDMADevice();

  // Non-copyable
  XDMADevice(const XDMADevice &) = delete;
  XDMADevice &operator=(const XDMADevice &) = delete;

  // Movable
  XDMADevice(XDMADevice &&other) noexcept;
  XDMADevice &operator=(XDMADevice &&other) noexcept;

  bool open(const std::string &device_path, bool write_mode = false);
  void close();
  bool registerCudaMemory(void *cuda_ptr, size_t size);
  bool unregisterCudaMemory(void *cuda_ptr, size_t size);
  int64_t read(void *buffer, size_t size, uint64_t offset);
  int64_t write(const void *buffer, size_t size, uint64_t offset);
  bool isOpen() const;

private:
  FileHandle handle_ = INVALID_FILE;
  int ctrl_fd_ = -1;
  bool is_open_ = false;

  // Platform-specific device operations
  FileHandle openDevice(const char *path, bool write);
  int closeDevice(FileHandle handle);
  int64_t readFromDevice(FileHandle handle, void *buffer, size_t size, uint64_t offset);
  int64_t writeToDevice(FileHandle handle, const void *buffer, size_t size, uint64_t offset);
};

// CUDA Management Class
class CUDAManager {
public:
  CUDAManager();
  ~CUDAManager();

  // Non-copyable
  CUDAManager(const CUDAManager &) = delete;
  CUDAManager &operator=(const CUDAManager &) = delete;

  bool initialize(int device_id = 0);
  void *allocateMemory(size_t size);
  void freeMemory(void *ptr);
  void synchronize();
  const cudaDeviceProp &getDeviceProperties() const;
  bool isInitialized() const;

private:
  bool is_initialized_ = false;
  cudaDeviceProp device_props_{};
  std::vector<std::pair<void *, size_t>> allocated_ptrs_;

  void cleanup();
};

// Statistics Class
class Statistics {
public:
  Statistics();
  ~Statistics();

  void reset();
  void recordTransfer(size_t bytes, bool success = true);
  void updateBandwidth();
  void printStats(bool force = false);
  double getCurrentBandwidth() const;
  double getAverageBandwidth() const;
  uint64_t getTotalBytes() const;
  uint64_t getTotalTransfers() const;
  uint64_t getErrorCount() const;

private:
  mutable std::mutex mutex_;
  uint64_t total_bytes_ = 0;
  uint64_t total_transfers_ = 0;
  double start_time_ = 0.0;
  double last_update_time_ = 0.0;
  double last_print_time_ = 0.0;
  uint64_t bytes_since_last_update_ = 0;
  uint64_t transfers_since_last_update_ = 0;
  double current_bandwidth_ = 0.0;
  double peak_bandwidth_ = 0.0;
  double min_bandwidth_ = std::numeric_limits<double>::max();
  uint64_t error_count_ = 0;
};

// Data Transfer Class
class DataTransfer {
public:
  DataTransfer(XDMADevice &device, CUDAManager &cuda_manager, Statistics &stats);
  ~DataTransfer();

  bool initialize(size_t buffer_size);
  bool performTransfer(uint64_t fpga_address = Constants::FPGA_ADDR, bool write_mode = false);
  bool processData();
  void printSampleData(int num_samples = 10);

private:
  XDMADevice &device_;
  CUDAManager &cuda_manager_;
  Statistics &stats_;
  void *cuda_buffer_ = nullptr;
  size_t buffer_size_ = 0;
  bool is_initialized_ = false;

  void cleanup();
};

// Test Configuration Structure
struct TestConfig {
  uint64_t fpga_address = Constants::FPGA_ADDR;
  size_t transfer_size = Constants::TRANSFER_SIZE;
  bool write_to_fpga = false;
  bool read_from_fpga = true;
  std::string output_file;
  bool loop_mode = false;
  int loop_count = 0; // 0 means infinite loop
  int num_channels = 1;
  bool verbose = false;
};

// Test Runner Class
class TestRunner {
public:
  TestRunner();
  ~TestRunner();

  bool initialize(const TestConfig &config);
  int runTest();

private:
  TestConfig config_;
  CUDAManager cuda_manager_;
  Statistics stats_;
  std::vector<std::unique_ptr<XDMADevice>> devices_;
  std::vector<std::unique_ptr<DataTransfer>> transfers_;
  std::vector<std::thread> worker_threads_;
  std::atomic<bool> stop_requested_{false};

  bool runWriteTest();
  bool runReadTest();
  void channelWorker(int channel_id);
  void statisticsWorker();
  void printFinalStatistics();
  void saveDataToFile();
};

// Function declarations
TestConfig parseArguments(int argc, char **argv);
void signalHandler(int signal);

#endif // CUDA_XDMA_OOP_H