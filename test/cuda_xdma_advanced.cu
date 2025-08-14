// CUDA XDMA Advanced Test Program
// This program demonstrates advanced usage of CUDA with XDMA to read data from FPGA

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/ioctl.h>
#include <errno.h>

// CUDA includes
#include <cuda_runtime.h>
#include <cuda.h>

// XDMA device paths
#define XDMA_H2C_PATH "/dev/xdma0_h2c_0"       // Host to Card (write to FPGA)
#define XDMA_C2H_PATH "/dev/xdma0_c2h_0"       // Card to Host (read from FPGA)
#define XDMA_CONTROL_PATH "/dev/xdma0_control" // Control device

// FPGA memory address to read from
#define FPGA_ADDR 0x0

// Size of data to transfer (in bytes)
#define TRANSFER_SIZE (4 * 1024 * 1024) // 4MB

// CUDA error checking macro
#define CUDA_CHECK(call)                                      \
  do {                                                        \
    cudaError_t error = call;                                 \
    if (error != cudaSuccess) {                               \
      fprintf(stderr, "CUDA error at %s:%d - %s\n",           \
              __FILE__, __LINE__, cudaGetErrorString(error)); \
      exit(EXIT_FAILURE);                                     \
    }                                                         \
  } while (0)

// CUDA driver API error checking macro
#define CUDA_DRIVER_CHECK(call)                            \
  do {                                                     \
    CUresult result = call;                                \
    if (result != CUDA_SUCCESS) {                          \
      const char *errorString;                             \
      cuGetErrorString(result, &errorString);              \
      fprintf(stderr, "CUDA driver error at %s:%d - %s\n", \
              __FILE__, __LINE__, errorString);            \
      exit(EXIT_FAILURE);                                  \
    }                                                      \
  } while (0)

// Function to read data from FPGA directly to GPU memory
static int read_from_fpga_to_gpu(int fd, void *gpu_buffer, size_t size, off_t fpga_addr) {
  // Seek to the FPGA address
  if (lseek(fd, fpga_addr, SEEK_SET) == -1) {
    perror("lseek failed");
    return -1;
  }

  // Read data from FPGA to GPU memory
  // The XDMA driver should handle the direct transfer to GPU memory
  ssize_t bytes_read = read(fd, gpu_buffer, size);
  if (bytes_read < 0) {
    perror("read failed");
    return -1;
  }

  return bytes_read;
}

// CUDA kernel to process data
__global__ void process_data(float *data, int num_elements) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    // Simple processing: multiply each element by 2
    data[idx] *= 2.0f;

    // Add thread ID to create some variation
    data[idx] += (float)threadIdx.x * 0.01f;
  }
}

// CUDA kernel to verify data
__global__ void verify_data(float *data, int num_elements, int *error_count) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    // Check if data is as expected (this depends on your specific application)
    // For this example, we'll just check if it's non-zero
    if (data[idx] == 0.0f) {
      atomicAdd(error_count, 1);
    }
  }
}

int main() {
  int c2h_fd;
  float *d_buffer = NULL;
  float *h_buffer = NULL;
  int *d_error_count = NULL, h_error_count = 0;
  size_t size = TRANSFER_SIZE;
  int num_elements = size / sizeof(float);
  cudaEvent_t start, stop;
  float elapsed_time;

  // Initialize CUDA driver
  CUDA_DRIVER_CHECK(cuInit(0));

  // Create CUDA events for timing
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  // Open XDMA device for reading from FPGA
  c2h_fd = open(XDMA_C2H_PATH, O_RDONLY);
  if (c2h_fd < 0) {
    perror("Failed to open XDMA C2H device");
    return EXIT_FAILURE;
  }

  // Allocate GPU memory
  CUDA_CHECK(cudaMalloc(&d_buffer, size));
  CUDA_CHECK(cudaMalloc(&d_error_count, sizeof(int)));

  // Initialize error count
  CUDA_CHECK(cudaMemset(d_error_count, 0, sizeof(int)));

  // Allocate host memory for verification
  CUDA_CHECK(cudaMallocHost(&h_buffer, size));

  // Initialize host buffer with pattern for testing
  for (int i = 0; i < num_elements; i++) {
    h_buffer[i] = (float)i;
  }

  // Copy initial data to GPU (simulating data that would come from FPGA)
  CUDA_CHECK(cudaMemcpy(d_buffer, h_buffer, size, cudaMemcpyHostToDevice));

  printf("Simulating reading %zu bytes from FPGA address 0x%lx to GPU memory...\n",
         size, (unsigned long)FPGA_ADDR);

  // Start timing
  CUDA_CHECK(cudaEventRecord(start));

  // In a real application, you would read from FPGA here:
  // int bytes_read = read_from_fpga_to_gpu(c2h_fd, d_buffer, size, FPGA_ADDR);

  // For this example, we'll just use the data we already copied to GPU
  int bytes_read = size; // Simulated successful read

  // Process data on GPU
  int threadsPerBlock = 256;
  int blocksPerGrid = (num_elements + threadsPerBlock - 1) / threadsPerBlock;

  process_data<<<blocksPerGrid, threadsPerBlock>>>(d_buffer, num_elements);

  // Check for kernel errors
  CUDA_CHECK(cudaGetLastError());

  // Verify data
  verify_data<<<blocksPerGrid, threadsPerBlock>>>(d_buffer, num_elements, d_error_count);

  // Check for kernel errors
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  // Stop timing
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_time, start, stop));

  // Copy error count from device to host
  CUDA_CHECK(cudaMemcpy(&h_error_count, d_error_count, sizeof(int), cudaMemcpyDeviceToHost));

  // Copy processed data from GPU to host for verification
  CUDA_CHECK(cudaMemcpy(h_buffer, d_buffer, size, cudaMemcpyDeviceToHost));

  printf("Successfully processed %d bytes of data\n", bytes_read);
  printf("Processing time: %.3f ms\n", elapsed_time);
  printf("Error count: %d\n", h_error_count);

  // Print first few elements for verification
  printf("First few elements after processing:\n");
  for (int i = 0; i < 10 && i < num_elements; i++) {
    printf("data[%d] = %f\n", i, h_buffer[i]);
  }

  // Cleanup
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  if (d_buffer) CUDA_CHECK(cudaFree(d_buffer));
  if (d_error_count) CUDA_CHECK(cudaFree(d_error_count));
  if (h_buffer) CUDA_CHECK(cudaFreeHost(h_buffer));
  if (c2h_fd >= 0) close(c2h_fd);

  return 0;
}