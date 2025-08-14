// CUDA XDMA Windows Test Program
// This program demonstrates how to use CUDA with XDMA to read data from FPGA on Windows

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <winioctl.h>

// CUDA includes
#include <cuda_runtime.h>
#include <cuda.h>

// Size of data to transfer (in bytes)
#define TRANSFER_SIZE (4 * 1024 * 1024) // 4MB

// FPGA memory address to read from
#define FPGA_ADDR 0x0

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

// CUDA driver API error checking macro
#define CUDA_DRIVER_CHECK(call) \
    do { \
        CUresult result = call; \
        if (result != CUDA_SUCCESS) { \
            const char *errorString; \
            cuGetErrorString(result, &errorString); \
            fprintf(stderr, "CUDA driver error at %s:%d - %s\n", \
                    __FILE__, __LINE__, errorString); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// Windows error checking macro
#define WIN_CHECK(call) \
    do { \
        BOOL result = call; \
        if (!result) { \
            DWORD error = GetLastError(); \
            LPVOID lpMsgBuf; \
            FormatMessage( \
                FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM, \
                NULL, \
                error, \
                MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), \
                (LPTSTR)&lpMsgBuf, \
                0, \
                NULL); \
            fprintf(stderr, "Windows error at %s:%d - %s\n", \
                    __FILE__, __LINE__, (char*)lpMsgBuf); \
            LocalFree(lpMsgBuf); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// CUDA kernel to process data
__global__ void process_data(float* data, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Simple processing: multiply each element by 2
        data[idx] *= 2.0f;
        
        // Add thread ID to create some variation
        data[idx] += (float)threadIdx.x * 0.01f;
    }
}

// Function to read data from FPGA to GPU memory using Windows API
static int read_from_fpga_to_gpu(HANDLE device_handle, void* gpu_buffer, size_t size, ULONGLONG fpga_addr) {
    DWORD bytes_read = 0;
    OVERLAPPED overlapped = {0};
    
    // Set file pointer to FPGA address
    LARGE_INTEGER li;
    li.QuadPart = fpga_addr;
    overlapped.Offset = li.LowPart;
    overlapped.OffsetHigh = li.HighPart;
    
    // Read data from FPGA to GPU memory
    // Note: This assumes the XDMA driver on Windows supports direct GPU memory access
    if (!ReadFile(device_handle, gpu_buffer, (DWORD)size, &bytes_read, &overlapped)) {
        if (GetLastError() != ERROR_IO_PENDING) {
            fprintf(stderr, "ReadFile failed with error: %d\n", GetLastError());
            return -1;
        }
        
        // Wait for the operation to complete
        if (!GetOverlappedResult(device_handle, &overlapped, &bytes_read, TRUE)) {
            fprintf(stderr, "GetOverlappedResult failed with error: %d\n", GetLastError());
            return -1;
        }
    }
    
    return bytes_read;
}

int main() {
    HANDLE c2h_handle;
    float *d_buffer = NULL;
    float *h_buffer = NULL;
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
    // Note: The actual device path may vary depending on your system configuration
    c2h_handle = CreateFile(
        "\\\\.\\xdma0_c2h_0",
        GENERIC_READ,
        0,
        NULL,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
        NULL);
    
    if (c2h_handle == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "Failed to open XDMA C2H device, error: %d\n", GetLastError());
        return EXIT_FAILURE;
    }
    
    // Allocate GPU memory
    CUDA_CHECK(cudaMalloc(&d_buffer, size));
    
    // Allocate host memory for verification
    CUDA_CHECK(cudaMallocHost(&h_buffer, size));
    
    // Initialize host buffer with pattern for testing
    for (int i = 0; i < num_elements; i++) {
        h_buffer[i] = (float)i;
    }
    
    // Copy initial data to GPU (simulating data that would come from FPGA)
    CUDA_CHECK(cudaMemcpy(d_buffer, h_buffer, size, cudaMemcpyHostToDevice));
    
    printf("Simulating reading %zu bytes from FPGA address 0x%llx to GPU memory...\n", 
           size, (unsigned long long)FPGA_ADDR);
    
    // Start timing
    CUDA_CHECK(cudaEventRecord(start));
    
    // In a real application, you would read from FPGA here:
    // int bytes_read = read_from_fpga_to_gpu(c2h_handle, d_buffer, size, FPGA_ADDR);
    
    // For this example, we'll just use the data we already copied to GPU
    int bytes_read = size; // Simulated successful read
    
    // Process data on GPU
    int threadsPerBlock = 256;
    int blocksPerGrid = (num_elements + threadsPerBlock - 1) / threadsPerBlock;
    
    process_data<<<blocksPerGrid, threadsPerBlock>>>(d_buffer, num_elements);
    
    // Check for kernel errors
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Stop timing
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_time, start, stop));
    
    // Copy processed data from GPU to host for verification
    CUDA_CHECK(cudaMemcpy(h_buffer, d_buffer, size, cudaMemcpyDeviceToHost));
    
    printf("Successfully processed %d bytes of data\n", bytes_read);
    printf("Processing time: %.3f ms\n", elapsed_time);
    
    // Print first few elements for verification
    printf("First few elements after processing:\n");
    for (int i = 0; i < 10 && i < num_elements; i++) {
        printf("data[%d] = %f\n", i, h_buffer[i]);
    }
    
    // Cleanup
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    if (d_buffer) CUDA_CHECK(cudaFree(d_buffer));
    if (h_buffer) CUDA_CHECK(cudaFreeHost(h_buffer));
    if (c2h_handle != INVALID_HANDLE_VALUE) CloseHandle(c2h_handle);
    
    return 0;
}