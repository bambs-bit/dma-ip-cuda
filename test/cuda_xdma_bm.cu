#include "cuda_xdma_bm.h"

// Global exit flag for signal handling
std::atomic<bool> g_exit_requested{false};

// Utility functions namespace
namespace Utils {
// Get current time in seconds
double getCurrentTime() {
  const auto now = std::chrono::steady_clock::now();
  const auto duration = now.time_since_epoch();
  return std::chrono::duration<double>(duration).count();
}

// Check if 'q' key is pressed (non-blocking)
bool checkQuitKey() {
#ifdef _WIN32
  if (_kbhit()) {
    const char ch = _getch();
    return (ch == 'q' || ch == 'Q');
  }
#else
  struct termios old_termios, new_termios;
  tcgetattr(STDIN_FILENO, &old_termios);
  new_termios = old_termios;
  new_termios.c_lflag &= ~(ICANON | ECHO);
  tcsetattr(STDIN_FILENO, TCSANOW, &new_termios);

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

  tcsetattr(STDIN_FILENO, TCSANOW, &old_termios);
  return quit_requested;
#endif
  return false;
}

// Set exit flag safely
void setExitFlag() {
  g_exit_requested.store(true);
}

// Check exit flag safely
bool isExitRequested() {
  return g_exit_requested.load();
}
} // namespace Utils

// CUDA Management Class implementation
CUDAManager::CUDAManager() :
 is_initialized_(false) {
}

CUDAManager::~CUDAManager() {
  cleanup();
}

bool CUDAManager::initialize(int device_id) {
  try {
    // Initialize CUDA driver API
    CUDA_DRIVER_CHECK(cuInit(0));

    // Set device
    CUDA_CHECK(cudaSetDevice(device_id));

    // Get device properties
    CUDA_CHECK(cudaGetDeviceProperties(&device_props_, device_id));

    std::cout << "CUDA设备初始化成功: " << device_props_.name << std::endl;
    std::cout << "计算能力: " << device_props_.major << "." << device_props_.minor << std::endl;
    std::cout << "全局内存: " << device_props_.totalGlobalMem / (1024 * 1024) << " MB" << std::endl;

    is_initialized_ = true;
    return true;
  } catch (const std::exception &e) {
    std::cerr << "CUDA初始化失败: " << e.what() << std::endl;
    return false;
  }
}

void *CUDAManager::allocateMemory(size_t size) {
  if (!is_initialized_) {
    throw std::runtime_error("CUDA未初始化");
  }

  void *ptr = nullptr;
  CUDA_CHECK(cudaMalloc(&ptr, size));
  allocated_ptrs_.push_back({ptr, size});
  return ptr;
}

void CUDAManager::freeMemory(void *ptr) {
  if (ptr) {
    CUDA_CHECK(cudaFree(ptr));
    // Remove from tracking list
    allocated_ptrs_.erase(
      std::remove_if(allocated_ptrs_.begin(), allocated_ptrs_.end(),
                     [ptr](const auto &p) { return p.first == ptr; }),
      allocated_ptrs_.end());
  }
}

void CUDAManager::synchronize() {
  if (is_initialized_) {
    CUDA_CHECK(cudaDeviceSynchronize());
  }
}

const cudaDeviceProp &CUDAManager::getDeviceProperties() const {
  return device_props_;
}

bool CUDAManager::isInitialized() const {
  return is_initialized_;
}

void CUDAManager::cleanup() {
  if (is_initialized_) {
    // Free all allocated memory
    for (auto &ptr_info : allocated_ptrs_) {
      cudaFree(ptr_info.first);
    }
    allocated_ptrs_.clear();

    cudaDeviceReset();
    is_initialized_ = false;
  }
}

// Statistics Class implementation
Statistics::Statistics() {
  reset();
}

Statistics::~Statistics() {
  // No cleanup needed for Statistics class
}

void Statistics::reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  total_bytes_ = 0;
  total_transfers_ = 0;
  start_time_ = Utils::getCurrentTime();
  last_update_time_ = start_time_;
  last_print_time_ = start_time_;
  bytes_since_last_update_ = 0;
  transfers_since_last_update_ = 0;
  current_bandwidth_ = 0.0;
  peak_bandwidth_ = 0.0;
  min_bandwidth_ = std::numeric_limits<double>::max();
  error_count_ = 0;
}

void Statistics::recordTransfer(size_t bytes, bool success) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (success) {
    total_bytes_ += bytes;
    bytes_since_last_update_ += bytes;
    total_transfers_++;
    transfers_since_last_update_++;
  } else {
    error_count_++;
  }
}

void Statistics::updateBandwidth() {
  std::lock_guard<std::mutex> lock(mutex_);
  const double current_time = Utils::getCurrentTime();
  const double time_diff = current_time - last_update_time_;

  if (time_diff >= Constants::STATS_UPDATE_INTERVAL_MS / 1000.0) {
    current_bandwidth_ = (bytes_since_last_update_ / time_diff) / (1024 * 1024); // MB/s

    if (current_bandwidth_ > peak_bandwidth_) {
      peak_bandwidth_ = current_bandwidth_;
    }

    if (current_bandwidth_ < min_bandwidth_ && current_bandwidth_ > 0) {
      min_bandwidth_ = current_bandwidth_;
    }

    bytes_since_last_update_ = 0;
    transfers_since_last_update_ = 0;
    last_update_time_ = current_time;
  }
}

void Statistics::printStats(bool force) {
  std::lock_guard<std::mutex> lock(mutex_);
  const double current_time = Utils::getCurrentTime();

  if (!force && (current_time - last_print_time_) < Constants::STATS_PRINT_INTERVAL_MS / 1000.0) {
    return;
  }

  const double elapsed_time = current_time - start_time_;
  const double avg_bandwidth = elapsed_time > 0 ? (total_bytes_ / elapsed_time) / (1024 * 1024) : 0.0;

  std::cout << "\r";
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "传输: " << total_transfers_
            << " | 总量: " << total_bytes_ / (1024 * 1024) << " MB"
            << " | 当前: " << current_bandwidth_ << " MB/s"
            << " | 平均: " << avg_bandwidth << " MB/s"
            << " | 峰值: " << peak_bandwidth_ << " MB/s";

  if (error_count_ > 0) {
    std::cout << " | 错误: " << error_count_;
  }

  std::cout << std::flush;
  last_print_time_ = current_time;
}

double Statistics::getCurrentBandwidth() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return current_bandwidth_;
}

double Statistics::getAverageBandwidth() const {
  std::lock_guard<std::mutex> lock(mutex_);
  const double elapsed_time = Utils::getCurrentTime() - start_time_;
  return elapsed_time > 0 ? (total_bytes_ / elapsed_time) / (1024 * 1024) : 0.0;
}

uint64_t Statistics::getTotalBytes() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return total_bytes_;
}

uint64_t Statistics::getTotalTransfers() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return total_transfers_;
}

uint64_t Statistics::getErrorCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return error_count_;
}

// Test Configuration Structure implementation

// Test Runner Class implementation
TestRunner::TestRunner() :
 stop_requested_(false) {
}

TestRunner::~TestRunner() {
  // Stop all worker threads if still running
  stop_requested_ = true;
  for (auto &thread : worker_threads_) {
    if (thread.joinable()) {
      thread.join();
    }
  }
}

bool TestRunner::initialize(const TestConfig &config) {
  config_ = config;

  // Initialize CUDA
  if (!cuda_manager_.initialize()) {
    std::cerr << "CUDA初始化失败" << std::endl;
    return false;
  }

  // Initialize statistics
  stats_.reset();

  std::cout << "测试配置:" << std::endl;
  std::cout << "  FPGA地址: 0x" << std::hex << config_.fpga_address << std::dec << std::endl;
  std::cout << "  传输大小: " << config_.transfer_size / (1024 * 1024) << " MB" << std::endl;
  std::cout << "  通道数量: " << config_.num_channels << std::endl;
  std::cout << "  模式: " << (config_.loop_mode ? "循环" : "单次") << std::endl;
  if (config_.loop_mode && config_.loop_count > 0) {
    std::cout << "  循环次数: " << config_.loop_count << std::endl;
  }

  return true;
}

int TestRunner::runTest() {
  try {
    if (config_.write_to_fpga) {
      if (!runWriteTest()) {
        return EXIT_FAILURE;
      }
    }

    if (config_.read_from_fpga) {
      if (!runReadTest()) {
        return EXIT_FAILURE;
      }
    }

    return EXIT_SUCCESS;

  } catch (const std::exception &e) {
    std::cerr << "测试执行失败: " << e.what() << std::endl;
    return EXIT_FAILURE;
  }
}

bool TestRunner::runWriteTest() {
  std::cout << "\n=== 开始写入测试 ===" << std::endl;

  // Open H2C device
  auto h2c_device = std::make_unique<XDMADevice>();
#ifdef _WIN32
  const std::string h2c_path = "\\\\.\\xdma0_h2c_0";
#else
  const std::string h2c_path = "/dev/xdma0_h2c_0";
#endif

  if (!h2c_device->open(h2c_path, true)) {
    std::cerr << "无法打开H2C设备: " << h2c_path << std::endl;
    return false;
  }

  // Create data transfer object
  DataTransfer transfer(*h2c_device, cuda_manager_, stats_);
  if (!transfer.initialize(config_.transfer_size)) {
    return false;
  }

  // Perform write operation
  std::cout << "写入数据到FPGA..." << std::endl;
  const auto start_time = std::chrono::high_resolution_clock::now();

  bool success = transfer.performTransfer(config_.fpga_address, true);

  const auto end_time = std::chrono::high_resolution_clock::now();
  const auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

  if (success) {
    std::cout << "写入成功，用时: " << duration.count() << " ms" << std::endl;
  } else {
    std::cerr << "写入失败" << std::endl;
  }

  return success;
}

bool TestRunner::runReadTest() {
  std::cout << "\n=== 开始读取测试 ===" << std::endl;

  // Initialize devices and transfers for each channel
  devices_.clear();
  transfers_.clear();

  for (int i = 0; i < config_.num_channels; ++i) {
    auto device = std::make_unique<XDMADevice>();
#ifdef _WIN32
    const std::string device_path = "\\\\.\\xdma0_c2h_" + std::to_string(i);
#else
    const std::string device_path = "/dev/xdma0_c2h_" + std::to_string(i);
#endif

    if (!device->open(device_path, false)) {
      std::cerr << "无法打开C2H设备 " << i << ": " << device_path << std::endl;
      return false;
    }

    auto transfer = std::make_unique<DataTransfer>(*device, cuda_manager_, stats_);
    if (!transfer->initialize(config_.transfer_size)) {
      std::cerr << "通道 " << i << " 数据传输初始化失败" << std::endl;
      return false;
    }

    devices_.push_back(std::move(device));
    transfers_.push_back(std::move(transfer));
  }

  // Start worker threads
  worker_threads_.clear();
  stop_requested_ = false;

  for (int i = 0; i < config_.num_channels; ++i) {
    worker_threads_.emplace_back(&TestRunner::channelWorker, this, i);
  }

  // Start statistics thread
  std::thread stats_thread(&TestRunner::statisticsWorker, this);

  // Wait for completion or user interrupt
  if (config_.loop_mode) {
    std::cout << "\n提示: 按 'q' 键或 Ctrl+C 可以停止测试" << std::endl;

    if (config_.loop_count > 0) {
      std::cout << "开始 " << config_.loop_count << " 次循环测试..." << std::endl;
    } else {
      std::cout << "开始无限循环测试..." << std::endl;
    }
  }

  // Wait for all worker threads
  for (auto &thread : worker_threads_) {
    if (thread.joinable()) {
      thread.join();
    }
  }

  // Stop statistics thread
  stop_requested_ = true;
  if (stats_thread.joinable()) {
    stats_thread.join();
  }

  // Print final statistics
  printFinalStatistics();

  // Save data if requested
  if (!config_.output_file.empty() && !transfers_.empty()) {
    saveDataToFile();
  }

  return true;
}

void TestRunner::channelWorker(int channel_id) {
  if (channel_id >= static_cast<int>(transfers_.size())) {
    return;
  }

  auto &transfer = *transfers_[channel_id];
  int iterations = 0;

  std::cout << "通道 " << channel_id << " 开始工作" << std::endl;

  while (!Utils::isExitRequested() && !stop_requested_) {
    // Perform transfer
    if (!transfer.performTransfer(config_.fpga_address)) {
      std::cerr << "通道 " << channel_id << " 传输失败" << std::endl;
      break;
    }

    // Process data if needed
    if (config_.verbose) {
      transfer.processData();
    }

    iterations++;

    // Check loop conditions
    if (!config_.loop_mode) {
      break; // Single transfer mode
    } else if (config_.loop_count > 0 && iterations >= config_.loop_count) {
      break; // Specified count reached
    }

    // Small delay to prevent overwhelming the system
    // std::this_thread::sleep_for(std::chrono::microseconds(100));
  }

  std::cout << "通道 " << channel_id << " 完成，总计 " << iterations << " 次传输" << std::endl;
}

void TestRunner::statisticsWorker() {
  while (!stop_requested_ && !Utils::isExitRequested()) {
    // Update bandwidth calculations
    stats_.updateBandwidth();

    // Print statistics
    stats_.printStats();

    // Check for quit key
    if (Utils::checkQuitKey()) {
      std::cout << "\n检测到 'q' 键，正在停止测试..." << std::endl;
      Utils::setExitFlag();
      break;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(Constants::STATS_UPDATE_INTERVAL_MS));
  }
}

void TestRunner::printFinalStatistics() {
  std::cout << "\n\n=== 最终统计信息 ===" << std::endl;
  std::cout << "总传输次数: " << stats_.getTotalTransfers() << std::endl;
  std::cout << "总传输数据: " << std::fixed << std::setprecision(2)
            << stats_.getTotalBytes() / (1024.0 * 1024.0) << " MB" << std::endl;
  std::cout << "平均带宽: " << stats_.getAverageBandwidth() << " MB/s" << std::endl;
  std::cout << "当前带宽: " << stats_.getCurrentBandwidth() << " MB/s" << std::endl;

  if (stats_.getErrorCount() > 0) {
    std::cout << "错误次数: " << stats_.getErrorCount() << std::endl;
  }
}

void TestRunner::saveDataToFile() {
  if (transfers_.empty()) {
    return;
  }

  std::cout << "\n保存数据到文件: " << config_.output_file << std::endl;

  // For simplicity, we'll print sample data instead of saving binary data
  // In a real implementation, you would copy data from GPU to host and save it
  std::cout << "显示通道0的样本数据:" << std::endl;
  transfers_[0]->printSampleData(10);
}

// Command line argument parsing
TestConfig parseArguments(int argc, char **argv) {
  TestConfig config;

  for (int i = 1; i < argc; i++) {
    const std::string arg = argv[i];

    if (arg == "-a" && i + 1 < argc) {
      config.fpga_address = std::strtoull(argv[i + 1], nullptr, 0);
      i++;
    } else if (arg == "-s" && i + 1 < argc) {
      const double size_mb = std::strtod(argv[i + 1], nullptr);
      config.transfer_size = static_cast<size_t>(size_mb * 1024 * 1024);
      i++;
    } else if (arg == "-w") {
      config.write_to_fpga = true;
      config.read_from_fpga = false;
    } else if (arg == "-r") {
      config.read_from_fpga = true;
      config.write_to_fpga = false;
    } else if (arg == "-b") {
      config.read_from_fpga = true;
      config.write_to_fpga = true;
    } else if (arg == "-f" && i + 1 < argc) {
      config.output_file = argv[i + 1];
      i++;
    } else if (arg == "-l") {
      config.loop_mode = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        config.loop_count = std::atoi(argv[i + 1]);
        i++;
      }
    } else if (arg == "-c" && i + 1 < argc) {
      config.num_channels = std::atoi(argv[i + 1]);
      if (config.num_channels < 1 || config.num_channels > Constants::MAX_C2H_CHANNELS) {
        std::cerr << "通道数量必须在1-" << Constants::MAX_C2H_CHANNELS << "之间" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      i++;
    } else if (arg == "-v") {
      config.verbose = true;
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "Usage: " << argv[0] << " [options]" << std::endl;
      std::cout << "Options:" << std::endl;
      std::cout << "  -a ADDR   FPGA address (default: 0x" << std::hex << Constants::FPGA_ADDR << std::dec << ")" << std::endl;
      std::cout << "  -s SIZE   Transfer size in MB (default: " << Constants::TRANSFER_SIZE / (1024 * 1024) << " MB)" << std::endl;
      std::cout << "  -w        Write to FPGA only" << std::endl;
      std::cout << "  -r        Read from FPGA only (default)" << std::endl;
      std::cout << "  -b        Both read and write" << std::endl;
      std::cout << "  -f FILE   Save read data to file" << std::endl;
      std::cout << "  -l [COUNT] Loop mode (infinite or specified count)" << std::endl;
      std::cout << "  -c COUNT  Number of C2H channels (1-" << Constants::MAX_C2H_CHANNELS << ")" << std::endl;
      std::cout << "  -v        Verbose mode (process data)" << std::endl;
      std::cout << "  -h, --help Show this help" << std::endl;
      std::cout << "\nPress 'q' or Ctrl+C to stop gracefully." << std::endl;
      std::exit(0);
    }
  }

  return config;
}

// Signal handler for Ctrl+C
void signalHandler(int signal) {
  if (signal == SIGINT) {
    std::cout << "\n收到Ctrl+C信号，正在停止测试..." << std::endl;
    g_exit_requested = true;
  }
}

// Main function
int main(int argc, char **argv) {
  try {
    // Register signal handler for Ctrl+C
    signal(SIGINT, signalHandler);

    // Parse command line arguments
    TestConfig config = parseArguments(argc, argv);

    // Create and initialize test runner
    TestRunner test_runner;
    if (!test_runner.initialize(config)) {
      std::cerr << "测试初始化失败" << std::endl;
      return EXIT_FAILURE;
    }

    std::cout << "\n=== CUDA XDMA 面向对象测试程序 ===" << std::endl;
    std::cout << "版本: 重构版 (使用C++类)" << std::endl;
    std::cout << "提示: 按 'q' 键或 Ctrl+C 可随时停止测试\n"
              << std::endl;

    // Run the test
    const int result = test_runner.runTest();

    if (result == EXIT_SUCCESS) {
      std::cout << "\n测试完成成功!" << std::endl;
    } else {
      std::cout << "\n测试失败!" << std::endl;
    }

    return result;

  } catch (const std::exception &e) {
    std::cerr << "程序异常: " << e.what() << std::endl;
    return EXIT_FAILURE;
  } catch (...) {
    std::cerr << "未知异常" << std::endl;
    return EXIT_FAILURE;
  }
}

// CUDA kernels
__global__ void process_data(uint32_t *data, int num_elements) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    data[idx] *= 2;
    data[idx] += threadIdx.x;
  }
}

__global__ void initData(uint32_t *data, int num_elements) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    data[idx] = static_cast<uint32_t>(idx);
  }
}

__global__ void kernelPrint(uint32_t *data, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N) {
    printf("data[%d] = %#x(%d)\n", idx, data[idx], data[idx]);
  }
}



// XDMADevice class implementation
XDMADevice::~XDMADevice() {
  close();
}

XDMADevice::XDMADevice(XDMADevice &&other) noexcept
 :
 handle_(other.handle_), ctrl_fd_(other.ctrl_fd_), is_open_(other.is_open_) {
  other.handle_ = INVALID_FILE;
  other.ctrl_fd_ = -1;
  other.is_open_ = false;
}

XDMADevice &XDMADevice::operator=(XDMADevice &&other) noexcept {
  if (this != &other) {
    close();
    handle_ = other.handle_;
    ctrl_fd_ = other.ctrl_fd_;
    is_open_ = other.is_open_;
    other.handle_ = INVALID_FILE;
    other.ctrl_fd_ = -1;
    other.is_open_ = false;
  }
  return *this;
}

bool XDMADevice::open(const std::string &device_path, bool write_mode) {
  if (is_open_) {
    close();
  }

  handle_ = openDevice(device_path.c_str(), write_mode);
  if (handle_ == INVALID_FILE) {
    return false;
  }

  // Open control device for CUDA memory registration (Linux only)
#ifndef _WIN32
  ctrl_fd_ = ::open("/dev/xdma0_control", O_RDWR);
  if (ctrl_fd_ < 0) {
    closeDevice(handle_);
    handle_ = INVALID_FILE;
    return false;
  }
#endif

  is_open_ = true;
  return true;
}

void XDMADevice::close() {
  if (is_open_) {
    if (handle_ != INVALID_FILE) {
      closeDevice(handle_);
      handle_ = INVALID_FILE;
    }
#ifndef _WIN32
    if (ctrl_fd_ >= 0) {
      ::close(ctrl_fd_);
      ctrl_fd_ = -1;
    }
#endif
    is_open_ = false;
  }
}

bool XDMADevice::registerCudaMemory(void *cuda_ptr, size_t size) {
#ifndef _WIN32
  if (!is_open_ || ctrl_fd_ < 0) {
    return false;
  }

  struct cuda_mem_info mem_info = {
    .va = reinterpret_cast<__u64>(cuda_ptr),
    .size = size};

  return ioctl(ctrl_fd_, CUDA_IOC_REGISTER, &mem_info) >= 0;
#else
  return true; // Windows doesn't need explicit registration
#endif
}

bool XDMADevice::unregisterCudaMemory(void *cuda_ptr, size_t size) {
#ifndef _WIN32
  if (!is_open_ || ctrl_fd_ < 0) {
    return false;
  }

  struct cuda_mem_info mem_info = {
    .va = reinterpret_cast<__u64>(cuda_ptr),
    .size = size};

  return ioctl(ctrl_fd_, CUDA_IOC_UNREGISTER, &mem_info) >= 0;
#else
  return true; // Windows doesn't need explicit unregistration
#endif
}

int64_t XDMADevice::read(void *buffer, size_t size, uint64_t offset) {
  if (!is_open_) {
    return -1;
  }
  return readFromDevice(handle_, buffer, size, offset);
}

int64_t XDMADevice::write(const void *buffer, size_t size, uint64_t offset) {
  if (!is_open_) {
    return -1;
  }
  return writeToDevice(handle_, buffer, size, offset);
}

bool XDMADevice::isOpen() const {
  return is_open_;
}

FileHandle XDMADevice::openDevice(const char *path, bool write) {
#ifdef _WIN32
  return CreateFile(
    path,
    write ? GENERIC_WRITE : GENERIC_READ,
    0,
    NULL,
    OPEN_EXISTING,
    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
    NULL);
#else
  return ::open(path, write ? O_WRONLY : O_RDONLY);
#endif
}

int XDMADevice::closeDevice(FileHandle handle) {
#ifdef _WIN32
  return CloseHandle(handle) ? 0 : -1;
#else
  return ::close(handle);
#endif
}

int64_t XDMADevice::readFromDevice(FileHandle handle, void *buffer, size_t size, uint64_t offset) {
#ifdef _WIN32
  DWORD bytes_read = 0;
  OVERLAPPED overlapped = {0};
  LARGE_INTEGER li;
  li.QuadPart = offset;
  overlapped.Offset = li.LowPart;
  overlapped.OffsetHigh = li.HighPart;

  if (!ReadFile(handle, buffer, static_cast<DWORD>(size), &bytes_read, &overlapped)) {
    if (GetLastError() != ERROR_IO_PENDING) {
      return -1;
    }
    if (!GetOverlappedResult(handle, &overlapped, &bytes_read, TRUE)) {
      return -1;
    }
  }
  return bytes_read;
#else
  // if (lseek(handle, offset, SEEK_SET) == -1) {
  //   return -1;
  // }
  return ::read(handle, buffer, size);
#endif
}

int64_t XDMADevice::writeToDevice(FileHandle handle, const void *buffer, size_t size, uint64_t offset) {
#ifdef _WIN32
  DWORD bytes_written = 0;
  OVERLAPPED overlapped = {0};
  LARGE_INTEGER li;
  li.QuadPart = offset;
  overlapped.Offset = li.LowPart;
  overlapped.OffsetHigh = li.HighPart;

  if (!WriteFile(handle, buffer, static_cast<DWORD>(size), &bytes_written, &overlapped)) {
    if (GetLastError() != ERROR_IO_PENDING) {
      return -1;
    }
    if (!GetOverlappedResult(handle, &overlapped, &bytes_written, TRUE)) {
      return -1;
    }
  }
  return bytes_written;
#else
  if (lseek(handle, offset, SEEK_SET) == -1) {
    return -1;
  }
  return ::write(handle, buffer, size);
#endif
}


// Data Transfer Class implementation
DataTransfer::DataTransfer(XDMADevice &device, CUDAManager &cuda_manager, Statistics &stats) :
 device_(device), cuda_manager_(cuda_manager), stats_(stats) {
}

DataTransfer::~DataTransfer() {
  cleanup();
}

bool DataTransfer::initialize(size_t buffer_size) {
  if (!cuda_manager_.isInitialized()) {
    std::cerr << "CUDA管理器未初始化" << std::endl;
    return false;
  }

  buffer_size_ = buffer_size;

  try {
    // Allocate CUDA memory
    cuda_buffer_ = cuda_manager_.allocateMemory(buffer_size_);

    // Register memory with XDMA
    if (!device_.registerCudaMemory(cuda_buffer_, buffer_size_)) {
      std::cerr << "CUDA内存注册失败" << std::endl;
      return false;
    }

    // Initialize data
    const int num_elements = buffer_size_ / sizeof(uint32_t);
    const int blocks = (num_elements + Constants::THREADS_PER_BLOCK - 1) / Constants::THREADS_PER_BLOCK;

    initData<<<blocks, Constants::THREADS_PER_BLOCK>>>(static_cast<uint32_t *>(cuda_buffer_), num_elements);
    CUDA_CHECK(cudaDeviceSynchronize());

    is_initialized_ = true;
    std::cout << "数据传输初始化成功，缓冲区大小: " << buffer_size_ / (1024 * 1024) << " MB" << std::endl;
    return true;

  } catch (const std::exception &e) {
    std::cerr << "数据传输初始化失败: " << e.what() << std::endl;
    cleanup();
    return false;
  }
}

bool DataTransfer::performTransfer(uint64_t fpga_address, bool write_mode) {
  if (!is_initialized_) {
    return false;
  }

  // const auto start_time = std::chrono::high_resolution_clock::now();

  int64_t bytes_transferred;
  if (write_mode) {
    // Write from CUDA memory to FPGA
    bytes_transferred = device_.write(cuda_buffer_, buffer_size_, fpga_address);
  } else {
    // Read from FPGA to CUDA memory
    bytes_transferred = device_.read(cuda_buffer_, buffer_size_, fpga_address);
  }

  // const auto end_time = std::chrono::high_resolution_clock::now();
  // const auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);

  const bool success = (bytes_transferred == static_cast<int64_t>(buffer_size_));
  stats_.recordTransfer(success ? bytes_transferred : 0, success);

  if (!success) {
    std::cerr << "传输失败，期望: " << buffer_size_ << " 字节，实际: " << bytes_transferred << " 字节" << std::endl;
    return false;
  }

  return true;
}

bool DataTransfer::processData() {
  if (!is_initialized_) {
    return false;
  }

  try {
    const int num_elements = buffer_size_ / sizeof(uint32_t);
    const int blocks = (num_elements + Constants::THREADS_PER_BLOCK - 1) / Constants::THREADS_PER_BLOCK;

    process_data<<<blocks, Constants::THREADS_PER_BLOCK>>>(static_cast<uint32_t *>(cuda_buffer_), num_elements);
    CUDA_CHECK(cudaDeviceSynchronize());

    return true;
  } catch (const std::exception &e) {
    std::cerr << "数据处理失败: " << e.what() << std::endl;
    return false;
  }
}

void DataTransfer::printSampleData(int num_samples) {
  if (!is_initialized_) {
    return;
  }

  const int samples = std::min(num_samples, static_cast<int>(buffer_size_ / sizeof(uint32_t)));
  kernelPrint<<<1, samples>>>(static_cast<uint32_t *>(cuda_buffer_), samples);
  CUDA_CHECK(cudaDeviceSynchronize());
}

void DataTransfer::cleanup() {
  if (is_initialized_) {
    if (cuda_buffer_) {
      device_.unregisterCudaMemory(cuda_buffer_, buffer_size_);
      cuda_manager_.freeMemory(cuda_buffer_);
      cuda_buffer_ = nullptr;
    }
    is_initialized_ = false;
  }
}
