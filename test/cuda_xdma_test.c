// CUDA XDMA Test Program
// This program demonstrates how to use CUDA with XDMA to read data from FPGA

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/ioctl.h>

// CUDA includes
#include <cuda_runtime.h>

// XDMA device paths
#define XDMA_H2C_PATH "/dev/xdma0_h2c_0" // Host to Card (write to FPGA)
#define XDMA_C2H_PATH "/dev/xdma0_c2h_0" // Card to Host (read from FPGA)

// FPGA memory address to read from
#define FPGA_ADDR 0x0

// Size of data to transfer (in bytes)
#define TRANSFER_SIZE (1024 * 1024) // 1MB

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// Function to read data from FPGA to GPU memory
static int read_from_fpga(int fd, void* gpu_buffer, size_t size, off_t fpga_addr) {
    // Seek to the FPGA address
    if (lseek(fd, fpga_addr, SEEK_SET) == -1) {
        perror("lseek failed");
        return -1;
    }
    
    // Read data from FPGA to GPU memory
    ssize_t bytes_read = read(fd, gpu_buffer, size);
    if (bytes_read < 0) {
        perror("read failed");
        return -1;
    }
    
    return bytes_read;
}

// CUDA kernel to process data
__global__ void process_data(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size / sizeof(float)) {
        // Simple processing: multiply each element by 2
        data[idx] *= 2.0f;
    }
}

int main() {
    int c2h_fd;
    void *d_buffer = NULL;
    void *h_buffer = NULL;
    size_t size = TRANSFER_SIZE;
    int num_floats = size / sizeof(float);
    
    // Open XDMA device for reading from FPGA
    c2h_fd = open(XDMA_C2H_PATH, O_RDONLY);
    if (c2h_fd < 0) {
        perror("Failed to open XDMA C2H device");
        return EXIT_FAILURE;
    }
    
    // Allocate GPU memory
    CUDA_CHECK(cudaMalloc(&d_buffer, size));
    
    // Allocate host memory for verification
    CUDA_CHECK(cudaMallocHost(&h_buffer, size));
    
    printf("Reading %zu bytes from FPGA address 0x%lx to GPU memory...\n", size, (unsigned long)FPGA_ADDR);
    
    // Read data from FPGA to GPU memory
    int bytes_read = read_from_fpga(c2h_fd, d_buffer, size, FPGA_ADDR);
    if (bytes_read < 0) {
        fprintf(stderr, "Failed to read data from FPGA\n");
        goto cleanup;
    }
    
    printf("Successfully read %d bytes from FPGA\n", bytes_read);
    
    // Process data on GPU
    int threadsPerBlock = 256;
    int blocksPerGrid = (num_floats + threadsPerBlock - 1) / threadsPerBlock;
    process_data<<<blocksPerGrid, threadsPerBlock>>>((float*)d_buffer, size);
    
    // Check for kernel errors
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy data from GPU to host for verification
    CUDA_CHECK(cudaMemcpy(h_buffer, d_buffer, size, cudaMemcpyDeviceToHost));
    
    // Print first few elements for verification
    printf("First few elements after processing:\n");
    for (int i = 0; i < 10 && i < num_floats; i++) {
        printf("data[%d] = %f\n", i, ((float*)h_buffer)[i]);
    }
    
cleanup:
    // Cleanup
    if (d_buffer) CUDA_CHECK(cudaFree(d_buffer));
    if (h_buffer) CUDA_CHECK(cudaFreeHost(h_buffer));
    if (c2h_fd >= 0) close(c2h_fd);
    
    return 0;
}