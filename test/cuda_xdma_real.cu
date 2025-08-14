// CUDA XDMA Real-world Test Program
// This program demonstrates how to use CUDA with XDMA to read data from FPGA
// It is designed to work with the actual XDMA driver implementation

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

#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>
#include <conio.h>  // For _kbhit() and _getch()
#include <signal.h> // For signal handling
#else
#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/ioctl.h>
#include <errno.h>
#include <sys/time.h>
#include <termios.h>    // For terminal control
#include <sys/select.h> // For select()
#include <signal.h>     // For signal handling
#endif

// CUDA includes
#include <cuda_runtime.h>
#include <cuda.h>

#include "../xdma/cdev_cuda_api.h"

// Size of data to transfer (in bytes)
constexpr size_t TRANSFER_SIZE = 8 * 1024 * 1024;

// FPGA memory address to read from
constexpr uint64_t FPGA_ADDR = 0x0;

// Maximum number of C2H channels
constexpr int MAX_C2H_CHANNELS = 4;

// Thread data structure for multi-channel reading
struct ChannelThreadData {
  int channel_id = 0;
  std::string device_path;
  uint32_t *d_buffer = nullptr;
  size_t transfer_size = 0;
  uint64_t fpga_addr = 0;
  bool loop_mode = false;
  int loop_count = 0;

  // Statistics
  uint64_t total_bytes_read = 0;
  double total_time = 0.0;
  int iterations = 0;
  bool success = false;
};

using channel_thread_data_t = ChannelThreadData; // For backward compatibility

// Global statistics
struct GlobalStats {
  std::mutex mutex;
  uint64_t total_bytes_all_channels = 0;
  double start_time = 0.0;
  int active_channels = 0;
  bool print_stats = true;
};

static GlobalStats g_stats;

// Global exit flag for graceful shutdown
static std::atomic<bool> g_exit_requested{false};

// Signal handler for Ctrl+C
void signalHandler(int signal) {
  if (signal == SIGINT) {
    std::cout << "\n收到Ctrl+C信号，正在停止测试..." << std::endl;
    g_exit_requested = true;
    g_stats.print_stats = false;
  }
}


// CUDA error checking macro
#define CUDA_CHECK(call)                                          \
  do {                                                            \
    const cudaError_t error = call;                               \
    if (error != cudaSuccess) {                                   \
      std::cerr << "CUDA error at " << __FILE__ << ":"            \
                << __LINE__ << " - " << cudaGetErrorString(error) \
                << std::endl;                                     \
      std::exit(EXIT_FAILURE);                                    \
    }                                                             \
  } while (0)

// CUDA driver API error checking macro
#define CUDA_DRIVER_CHECK(call)                            \
  do {                                                     \
    const CUresult result = call;                          \
    if (result != CUDA_SUCCESS) {                          \
      const char *errorString = nullptr;                   \
      cuGetErrorString(result, &errorString);              \
      std::cerr << "CUDA driver error at " << __FILE__     \
                << ":" << __LINE__ << " - " << errorString \
                << std::endl;                              \
      std::exit(EXIT_FAILURE);                             \
    }                                                      \
  } while (0)

// Platform-specific file operations
#if 0 // def _WIN32
typedef HANDLE FileHandle;
#define INVALID_FILE INVALID_HANDLE_VALUE

FileHandle openDevice(const char *path, bool write) {
  return CreateFile(
    path,
    write ? GENERIC_WRITE : GENERIC_READ,
    0,
    NULL,
    OPEN_EXISTING,
    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
    NULL);
}

int closeDevice(FileHandle handle) {
  return CloseHandle(handle) ? 0 : -1;
}

int64_t readFromDevice(FileHandle handle, void *buffer, size_t size, uint64_t offset) {
  DWORD bytes_read = 0;
  OVERLAPPED overlapped = {0};

  // Set file pointer to FPGA address
  LARGE_INTEGER li;
  li.QuadPart = offset;
  overlapped.Offset = li.LowPart;
  overlapped.OffsetHigh = li.HighPart;

  if (!ReadFile(handle, buffer, (DWORD)size, &bytes_read, &overlapped)) {
    if (GetLastError() != ERROR_IO_PENDING) {
      fprintf(stderr, "ReadFile failed with error: %d\n", GetLastError());
      return -1;
    }

    // Wait for the operation to complete
    if (!GetOverlappedResult(handle, &overlapped, &bytes_read, TRUE)) {
      fprintf(stderr, "GetOverlappedResult failed with error: %d\n", GetLastError());
      return -1;
    }
  }

  return bytes_read;
}

int64_t writeToDevice(FileHandle handle, const void *buffer, size_t size, uint64_t offset) {
  DWORD bytes_written = 0;
  OVERLAPPED overlapped = {0};

  // Set file pointer to FPGA address
  LARGE_INTEGER li;
  li.QuadPart = offset;
  overlapped.Offset = li.LowPart;
  overlapped.OffsetHigh = li.HighPart;

  if (!WriteFile(handle, buffer, (DWORD)size, &bytes_written, &overlapped)) {
    if (GetLastError() != ERROR_IO_PENDING) {
      fprintf(stderr, "WriteFile failed with error: %d\n", GetLastError());
      return -1;
    }

    // Wait for the operation to complete
    if (!GetOverlappedResult(handle, &overlapped, &bytes_written, TRUE)) {
      fprintf(stderr, "GetOverlappedResult failed with error: %d\n", GetLastError());
      return -1;
    }
  }

  return bytes_written;
}

#else // Linux
typedef int FileHandle;
#define INVALID_FILE -1

FileHandle openDevice(const char *path, bool write) {
  return open(path, write ? O_WRONLY : O_RDONLY);
}

int closeDevice(FileHandle handle) {
  return close(handle);
}

int64_t readFromDevice(FileHandle handle, void *buffer, size_t size, uint64_t offset) {
  if (lseek(handle, offset, SEEK_SET) == -1) {
    perror("lseek failed");
    return -1;
  }

  return read(handle, buffer, size);
}

int64_t writeToDevice(FileHandle handle, const void *buffer, size_t size, uint64_t offset) {
  if (lseek(handle, offset, SEEK_SET) == -1) {
    perror("lseek failed");
    return -1;
  }

  return write(handle, buffer, size);
}
#endif

// CUDA kernel to process data
__global__ void process_data(uint32_t *data, int num_elements) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    // Simple processing: multiply each element by 2
    data[idx] *= 2;

    // Add thread ID to create some variation
    data[idx] += threadIdx.x;
  }
}

// CUDA kernel to initialize data with a pattern
__global__ void init_data(uint32_t *data, int num_elements) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    // Initialize with a simple pattern
    data[idx] = (uint32_t)(idx);
  }
}

__global__ void kernel_print(uint32_t *data, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N) {
    // 打印单个元素
    printf("data[%d] = %#x(%d)\n", idx, data[idx], data[idx]);
  }
}

// Get current time in seconds
double get_current_time() {
  const auto now = std::chrono::steady_clock::now();
  const auto duration = now.time_since_epoch();
  return std::chrono::duration<double>(duration).count();
}

// Check if 'q' key is pressed (non-blocking)
bool check_quit_key() {
#ifdef _WIN32
  if (_kbhit()) {
    const char ch = _getch();
    return (ch == 'q' || ch == 'Q');
  }
#else
  // Set terminal to non-blocking mode
  struct termios old_termios, new_termios;
  tcgetattr(STDIN_FILENO, &old_termios);
  new_termios = old_termios;
  new_termios.c_lflag &= ~(ICANON | ECHO);
  tcsetattr(STDIN_FILENO, TCSANOW, &new_termios);

  // Use select to check if input is available
  fd_set readfds;
  struct timeval timeout{};
  FD_ZERO(&readfds);
  FD_SET(STDIN_FILENO, &readfds);
  timeout.tv_sec = 0;
  timeout.tv_usec = 0;

  bool quit_requested = false;
  if (select(STDIN_FILENO + 1, &readfds, nullptr, nullptr, &timeout) > 0) {
    const char ch = getchar();
    quit_requested = (ch == 'q' || ch == 'Q');
  }

  tcsetattr(STDIN_FILENO, TCSANOW, &old_termios); // Restore terminal
  return quit_requested;
#endif
  return false;
}

// Set exit flag safely
void set_exit_flag() {
  g_exit_requested.store(true);
}

// Check exit flag safely
bool is_exit_requested() {
  return g_exit_requested.load();
}

// Thread function for reading from a single C2H channel
void channel_read_thread(channel_thread_data_t *data) {
  // Open the C2H device
  const FileHandle c2h_handle = openDevice(data->device_path.c_str(), false);
  if (c2h_handle == INVALID_FILE) {
    std::cerr << "通道" << data->channel_id << ": 无法打开设备 "
              << data->device_path << std::endl;
    data->success = false;
    return;
  }

  // Open control device for CUDA memory registration
  const int ctrl_fd = open("/dev/xdma0_control", O_RDWR);
  if (ctrl_fd < 0) {
    std::cerr << "通道" << data->channel_id << ": 无法打开控制设备" << std::endl;
    closeDevice(c2h_handle);
    data->success = false;
    return;
  }

  // Register CUDA memory
  struct cuda_mem_info mem_info = {.va = (__u64)data->d_buffer, .size = data->transfer_size};
  if (ioctl(ctrl_fd, CUDA_IOC_REGISTER, &mem_info) < 0) {
    std::cerr << "通道" << data->channel_id << ": CUDA内存注册失败" << std::endl;
    close(ctrl_fd);
    closeDevice(c2h_handle);
    data->success = false;
    return;
  }

  std::cout << "通道" << data->channel_id << ": 开始读取，设备路径: "
            << data->device_path << std::endl;

  const double start_time = get_current_time();
  data->total_bytes_read = 0;
  data->iterations = 0;

  int remaining_loops = data->loop_count;

  do {
    // Check for exit request
    if (is_exit_requested()) {
      std::cout << "通道" << data->channel_id << ": 收到退出请求，停止读取" << std::endl;
      break;
    }

    // Read data from FPGA to GPU memory
    const int64_t bytes_read = readFromDevice(c2h_handle, data->d_buffer,
                                              data->transfer_size, data->fpga_addr);
    if (bytes_read < 0) {
      std::cerr << "通道" << data->channel_id << ": 读取失败" << std::endl;
      break;
    }

    data->total_bytes_read += bytes_read;
    data->iterations++;

    // Update global statistics
    {
      const std::lock_guard<std::mutex> lock(g_stats.mutex);
      g_stats.total_bytes_all_channels += bytes_read;
    }

    // Check loop condition
    if (!data->loop_mode) {
      break; // Single mode
    } else if (data->loop_count > 0) {
      remaining_loops--;
      if (remaining_loops <= 0) {
        break; // Specified count reached
      }
    }
    // Infinite loop continues
  } while (true);

  data->total_time = get_current_time() - start_time;

  // Unregister CUDA memory
  ioctl(ctrl_fd, CUDA_IOC_UNREGISTER, &mem_info);
  close(ctrl_fd);
  closeDevice(c2h_handle);

  data->success = true;
  const double mb_read = data->total_bytes_read / (1024.0 * 1024.0);
  const double rate_mbps = mb_read / data->total_time;

  std::cout << "通道" << data->channel_id << ": 完成读取，总计 "
            << std::fixed << std::setprecision(2) << mb_read << " MB，用时 "
            << std::setprecision(3) << data->total_time << " 秒，速率 "
            << std::setprecision(2) << rate_mbps << " MB/s" << std::endl;
}

// Statistics printing thread
void stats_print_thread() {
  double last_print_time = get_current_time();
  uint64_t last_total_bytes = 0;
  bool first_print = true;

  while (g_stats.print_stats && !is_exit_requested()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100)); // Sleep for 100ms to check more frequently

    // Check for quit key every 100ms
    if (check_quit_key()) {
      std::cout << "\n检测到 'q' 键，正在停止所有通道..." << std::endl;
      set_exit_flag();
      break;
    }

    const double current_time = get_current_time();
    const double time_diff = current_time - last_print_time;

    if (time_diff >= 1.0) {
      uint64_t current_total_bytes;
      {
        const std::lock_guard<std::mutex> lock(g_stats.mutex);
        current_total_bytes = g_stats.total_bytes_all_channels;
      }

      const uint64_t bytes_since_last = current_total_bytes - last_total_bytes;
      const double instant_rate_mbps = (bytes_since_last / (1024.0 * 1024.0)) / time_diff;
      const double total_time = current_time - g_stats.start_time;
      const double avg_rate_mbps = (current_total_bytes / (1024.0 * 1024.0)) / total_time;

      if (first_print) {
        std::cout << "\n提示: 在循环测试过程中按 'q' 键或 Ctrl+C 可以退出" << std::endl;
        first_print = false;
      }

      std::cout << "[聚合统计] 瞬时速率: " << std::fixed << std::setprecision(2)
                << instant_rate_mbps << " MB/s, 平均速率: " << avg_rate_mbps
                << " MB/s, 总传输: " << (current_total_bytes / (1024.0 * 1024.0))
                << " MB (按'q'或Ctrl+C退出)" << std::endl;

      last_print_time = current_time;
      last_total_bytes = current_total_bytes;
    }
  }
}

// Write test function
int performWriteTest(FileHandle h2c_handle, std::vector<uint32_t *> &d_buffers,
                     uint32_t *h_buffer, size_t transfer_size, uint64_t fpga_addr,
                     cudaEvent_t start, cudaEvent_t stop) {
  std::cout << "Initializing data pattern..." << std::endl;

  // Initialize data on GPU
  constexpr int threadsPerBlock = 256;
  const int num_elements = static_cast<int>(transfer_size / sizeof(uint32_t));
  const int blocksPerGrid = (num_elements + threadsPerBlock - 1) / threadsPerBlock;

  // Initialize host buffer with pattern
  for (int i = 0; i < num_elements; i++) {
    h_buffer[i] = static_cast<uint32_t>(i);
  }
  CUDA_CHECK(cudaMemcpy(d_buffers[0], h_buffer, transfer_size, cudaMemcpyHostToDevice));

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::cout << "Writing " << transfer_size << " bytes to FPGA address 0x"
            << std::hex << fpga_addr << std::dec << "..." << std::endl;

  // Start timing
  CUDA_CHECK(cudaEventRecord(start));

  // Write data from GPU to FPGA
  const int64_t bytes_written = writeToDevice(h2c_handle, d_buffers[0], transfer_size, fpga_addr);
  if (bytes_written < 0) {
    std::cerr << "Failed to write data to FPGA" << std::endl;
    return EXIT_FAILURE;
  } else {
    std::cout << "Successfully wrote " << bytes_written << " bytes to FPGA" << std::endl;
  }

  // Stop timing
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float elapsed_time;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_time, start, stop));

  std::cout << "Write time: " << std::fixed << std::setprecision(3)
            << elapsed_time << " ms" << std::endl;

  return EXIT_SUCCESS;
}

// Read test function
int performReadTest(std::vector<uint32_t *> &d_buffers, uint32_t *h_buffer,
                    size_t transfer_size, uint64_t fpga_addr, int num_channels,
                    bool loop_mode, int loop_count, const std::string &output_file,
                    cudaEvent_t start, cudaEvent_t stop) {
  std::cout << "使用 " << num_channels << " 个C2H通道读取，每通道 "
            << transfer_size << " 字节，FPGA地址 0x" << std::hex
            << fpga_addr << std::dec << std::endl;

  // Initialize global statistics
  g_stats.start_time = get_current_time();
  g_stats.total_bytes_all_channels = 0;
  g_stats.active_channels = num_channels;
  g_stats.print_stats = true;

  // Allocate thread data structures
  auto channel_threads = std::make_unique<std::thread[]>(num_channels);
  std::vector<ChannelThreadData> channel_data(num_channels);

  // Start timing
  CUDA_CHECK(cudaEventRecord(start));

  // Create and start channel threads
  for (int i = 0; i < num_channels; i++) {
    auto &data = channel_data[i];
    data.channel_id = i;
#ifdef _WIN32
    data.device_path = "\\\\.\\xdma0_c2h_" + std::to_string(i);
#else
    data.device_path = "/dev/xdma0_c2h_" + std::to_string(i);
#endif
    data.d_buffer = d_buffers[i];
    data.transfer_size = transfer_size;
    data.fpga_addr = fpga_addr;
    data.loop_mode = loop_mode;
    data.loop_count = loop_count;
    // Other members are already initialized by default values

    try {
      channel_threads[i] = std::thread(channel_read_thread, &data);
    } catch (const std::exception &e) {
      std::cerr << "无法创建通道" << i << "的线程: " << e.what() << std::endl;
      return EXIT_FAILURE;
    }
  }

  // Start statistics printing thread
  std::unique_ptr<std::thread> stats_thread;
  try {
    stats_thread = std::make_unique<std::thread>(stats_print_thread);
  } catch (const std::exception &e) {
    std::cerr << "无法创建统计线程: " << e.what() << std::endl;
    return EXIT_FAILURE;
  }

  if (loop_mode) {
    if (loop_count > 0) {
      printf("所有通道已启动，开始 %d 次循环传输测试 (按 'q' 键或 Ctrl+C 可提前退出)...\n", loop_count);
    } else {
      printf("所有通道已启动，开始无限循环传输测试 (按 'q' 键或 Ctrl+C 退出)...\n");
    }
  } else {
    printf("所有通道已启动，开始单次传输测试...\n");
  }

  // Wait for all channel threads to complete
  for (int i = 0; i < num_channels; i++) {
    if (channel_threads[i].joinable()) {
      channel_threads[i].join();
    }
  }

  // Stop statistics printing
  g_stats.print_stats = false;
  if (stats_thread && stats_thread->joinable()) {
    stats_thread->join();
  }

  // Stop timing
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float elapsed_time;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_time, start, stop));

  // Calculate final statistics
  const double total_time = get_current_time() - g_stats.start_time;
  uint64_t total_bytes_all = 0;
  int successful_channels = 0;
  double total_individual_rate = 0.0;

  std::cout << "\n=== 各通道统计 ===" << std::endl;
  for (int i = 0; i < num_channels; i++) {
    const auto &data = channel_data[i];
    if (data.success) {
      successful_channels++;
      total_bytes_all += data.total_bytes_read;
      const double channel_rate = (data.total_bytes_read / (1024.0 * 1024.0)) / data.total_time;
      total_individual_rate += channel_rate;
      std::cout << "通道" << i << ": " << std::fixed << std::setprecision(2)
                << data.total_bytes_read / (1024.0 * 1024.0) << " MB, "
                << std::setprecision(3) << data.total_time << "秒, "
                << std::setprecision(2) << channel_rate << " MB/s, "
                << data.iterations << "次迭代" << std::endl;
    } else {
      std::cout << "通道" << i << ": 失败" << std::endl;
    }
  }

  std::cout << "\n=== 聚合统计 ===" << std::endl;
  std::cout << "成功通道数: " << successful_channels << "/" << num_channels << std::endl;
  std::cout << "总传输时间: " << std::fixed << std::setprecision(3) << total_time << " 秒" << std::endl;
  std::cout << "总传输数据: " << std::setprecision(2) << total_bytes_all / (1024.0 * 1024.0) << " MB" << std::endl;
  std::cout << "聚合传输速率: " << (total_bytes_all / (1024.0 * 1024.0)) / total_time << " MB/s" << std::endl;
  std::cout << "各通道速率之和: " << total_individual_rate << " MB/s" << std::endl;
  std::cout << "CUDA事件计时: " << std::setprecision(3) << elapsed_time << " ms" << std::endl;
  std::cout << "平均每通道速率: " << std::setprecision(2) << total_individual_rate / successful_channels << " MB/s" << std::endl;

  // Copy processed data from first channel for verification
  if (successful_channels > 0) {
    CUDA_CHECK(cudaMemcpy(h_buffer, d_buffers[0], transfer_size, cudaMemcpyDeviceToHost));

    // Print first few elements for verification
    std::cout << "\n通道0前几个元素验证:" << std::endl;
    const int num_elements = static_cast<int>(transfer_size / sizeof(uint32_t));
    for (int i = 0; i < 10 && i < num_elements; i++) {
      std::cout << "data[" << i << "] = 0x" << std::hex << h_buffer[i] << std::dec << std::endl;
    }

    // Save data to file if specified
    if (!output_file.empty()) {
      std::cout << "保存通道0数据到文件: " << output_file << std::endl;
      std::ofstream file(output_file, std::ios::binary);
      if (file) {
        file.write(reinterpret_cast<const char *>(h_buffer), transfer_size);
        const auto written = file.tellp();
        file.close();
        if (written == static_cast<std::streampos>(transfer_size)) {
          std::cout << "成功保存 " << written << " 字节到 " << output_file << std::endl;
        } else {
          std::cerr << "警告: 只写入了 " << written << "/" << transfer_size << " 字节到文件" << std::endl;
        }
      } else {
        std::cerr << "无法打开输出文件: " << output_file << std::endl;
      }
    }
  }

  return EXIT_SUCCESS;
}

int main(int argc, char **argv) {
  // Register signal handler for Ctrl+C
  signal(SIGINT, signalHandler);

  // Default device paths
#ifdef _WIN32
  const std::string h2c_path = "\\\\.\\xdma0_h2c_0";
#else
  const std::string h2c_path = "/dev/xdma0_h2c_0";
#endif

  // Parse command line arguments
  uint64_t fpga_addr = FPGA_ADDR;
  size_t transfer_size = TRANSFER_SIZE;
  bool write_to_fpga = false;
  bool read_from_fpga = true;
  std::string output_file;
  bool loop_mode = false;
  int loop_count = 0;   // 0 means infinite loop
  int num_channels = 1; // Number of C2H channels to use

  for (int i = 1; i < argc; i++) {
    const std::string arg = argv[i];

    if (arg == "-a" && i + 1 < argc) {
      fpga_addr = std::strtoull(argv[i + 1], nullptr, 0);
      i++;
    } else if (arg == "-s" && i + 1 < argc) {
      // Parse transfer size in MB and convert to bytes
      const double size_mb = std::strtod(argv[i + 1], nullptr);
      transfer_size = static_cast<size_t>(size_mb * 1024 * 1024);
      std::cout << "设置传输大小: " << std::fixed << std::setprecision(2)
                << size_mb << " MB (" << transfer_size << " 字节)" << std::endl;
      i++;
    } else if (arg == "-w") {
      write_to_fpga = true;
      read_from_fpga = false;
    } else if (arg == "-r") {
      read_from_fpga = true;
      write_to_fpga = false;
    } else if (arg == "-b") {
      read_from_fpga = true;
      write_to_fpga = true;
    } else if (arg == "-f" && i + 1 < argc) {
      output_file = argv[i + 1];
      i++;
    } else if (arg == "-l") {
      loop_mode = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        loop_count = std::atoi(argv[i + 1]);
        i++;
      }
    } else if (arg == "-c" && i + 1 < argc) {
      num_channels = std::atoi(argv[i + 1]);
      if (num_channels < 1 || num_channels > MAX_C2H_CHANNELS) {
        std::cerr << "通道数量必须在1-" << MAX_C2H_CHANNELS << "之间" << std::endl;
        return EXIT_FAILURE;
      }
      std::cout << "设置C2H通道数量: " << num_channels << std::endl;
      i++;
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "Usage: " << argv[0] << " [options]" << std::endl;
      std::cout << "Options:" << std::endl;
      std::cout << "  -a ADDR   FPGA address to read from/write to (default: 0x"
                << std::hex << FPGA_ADDR << std::dec << ")" << std::endl;
      std::cout << "  -s SIZE   Size of data to transfer in MB (default: "
                << std::fixed << std::setprecision(2) << (TRANSFER_SIZE / (1024.0 * 1024.0))
                << " MB)" << std::endl;
      std::cout << "  -w        Write to FPGA only" << std::endl;
      std::cout << "  -r        Read from FPGA only (default)" << std::endl;
      std::cout << "  -b        Both read and write" << std::endl;
      std::cout << "  -f FILE   Save read data to file" << std::endl;
      std::cout << "  -l [COUNT] Enable loop mode (default: infinite, or specify count)" << std::endl;
      std::cout << "            In loop mode, press 'q' key or Ctrl+C to exit gracefully" << std::endl;
      std::cout << "  -c COUNT  Number of C2H channels to use (1-" << MAX_C2H_CHANNELS
                << ", default: 1)" << std::endl;
      std::cout << "  -h, --help Show this help message" << std::endl;
      std::cout << "\nNote: You can press 'q' key or Ctrl+C at any time to stop the test gracefully."
                << std::endl;
      return 0;
    }
  }

  FileHandle h2c_handle = INVALID_FILE;
  std::vector<uint32_t *> d_buffers;
  uint32_t *h_buffer = nullptr;
  cudaEvent_t start, stop;

  // Initialize CUDA driver
  CUDA_DRIVER_CHECK(cuInit(0));

  // Create CUDA events for timing
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  if (write_to_fpga) {
    h2c_handle = openDevice(h2c_path.c_str(), true);
    if (h2c_handle == INVALID_FILE) {
      std::cerr << "Failed to open XDMA H2C device: " << h2c_path << std::endl;
      return EXIT_FAILURE;
    }
  }

  // Allocate GPU memory for each channel
  if (read_from_fpga) {
    d_buffers.resize(num_channels);
    for (int i = 0; i < num_channels; i++) {
      CUDA_CHECK(cudaMalloc(&d_buffers[i], transfer_size));
    }
  } else {
    // For write mode, allocate single buffer
    d_buffers.resize(1);
    CUDA_CHECK(cudaMalloc(&d_buffers[0], transfer_size));
  }

  // Allocate host memory for verification
  CUDA_CHECK(cudaMallocHost(&h_buffer, transfer_size));

  // Perform write test if requested
  if (write_to_fpga) {
    const int write_result = performWriteTest(h2c_handle, d_buffers, h_buffer,
                                              transfer_size, fpga_addr, start, stop);
    if (write_result != EXIT_SUCCESS) {
      return write_result;
    }
  }

  // Perform read test if requested
  if (read_from_fpga) {
    const int read_result = performReadTest(d_buffers, h_buffer, transfer_size,
                                            fpga_addr, num_channels, loop_mode,
                                            loop_count, output_file, start, stop);
    if (read_result != EXIT_SUCCESS) {
      return read_result;
    }
  }

  // Cleanup
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));

  // Free GPU memory for all channels
  for (int i = 0; i < (read_from_fpga ? num_channels : 1); i++) {
    if (d_buffers[i]) {
      CUDA_CHECK(cudaFree(d_buffers[i]));
    }
  }

  if (h_buffer)
    CUDA_CHECK(cudaFreeHost(h_buffer));

  // Close device handles (C2H handles are closed in thread functions)
  if (h2c_handle != INVALID_FILE)
    closeDevice(h2c_handle);

  std::cout << "程序完成" << std::endl;
  return 0;
}