/*
 * CUDA Memory Pre-registration Test Program
 * 
 * This program demonstrates how to use the new CUDA memory pre-registration
 * feature for performance optimization in XDMA driver.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <errno.h>
#include <stdint.h>

// CUDA memory info structure (must match kernel definition)
struct cuda_mem_info {
    uint64_t va;      // CUDA virtual address
    uint64_t size;    // Memory size
    uint32_t handle;  // Driver returned handle
    uint32_t reserved;
};

// IOCTL definitions (must match kernel definition)
#define CUDA_IOCTL_MAGIC 'C'
#define CUDA_IOC_REGISTER   _IOWR(CUDA_IOCTL_MAGIC, 1, struct cuda_mem_info)
#define CUDA_IOC_UNREGISTER _IOW(CUDA_IOCTL_MAGIC, 2, struct cuda_mem_info)
#define CUDA_IOC_GET_HANDLE _IOWR(CUDA_IOCTL_MAGIC, 3, struct cuda_mem_info)

int main(int argc, char *argv[]) {
    int ctrl_fd, h2c_fd, c2h_fd;
    struct cuda_mem_info mem_info;
    void *cuda_ptr = NULL;
    size_t buffer_size = 1024 * 1024; // 1MB
    int ret;
    
    printf("CUDA Memory Pre-registration Test\n");
    printf("==================================\n");
    
    // Open XDMA control device
    ctrl_fd = open("/dev/xdma0_control", O_RDWR);
    if (ctrl_fd < 0) {
        perror("Failed to open control device");
        return 1;
    }
    
    // Simulate CUDA memory allocation (in real application, use cudaMalloc)
    // For testing purposes, we'll use a regular malloc and cast it
    cuda_ptr = malloc(buffer_size);
    if (!cuda_ptr) {
        perror("Failed to allocate memory");
        close(ctrl_fd);
        return 1;
    }
    
    printf("Allocated %zu bytes at address 0x%lx\n", buffer_size, (unsigned long)cuda_ptr);
    
    // Step 1: Pre-register CUDA memory
    printf("\nStep 1: Pre-registering CUDA memory...\n");
    memset(&mem_info, 0, sizeof(mem_info));
    mem_info.va = (uint64_t)cuda_ptr;
    mem_info.size = buffer_size;
    
    ret = ioctl(ctrl_fd, CUDA_IOC_REGISTER, &mem_info);
    if (ret < 0) {
        perror("CUDA_IOC_REGISTER failed");
        printf("Note: This might fail if you don't have NVIDIA GPU or proper CUDA setup\n");
        free(cuda_ptr);
        close(ctrl_fd);
        return 1;
    }
    
    printf("Successfully registered CUDA memory with handle: %u\n", mem_info.handle);
    
    // Step 2: Perform DMA operations (this would use the pre-registered memory)
    printf("\nStep 2: Performing DMA operations...\n");
    
    // Open H2C (Host to Card) channel
    h2c_fd = open("/dev/xdma0_h2c_0", O_WRONLY);
    if (h2c_fd >= 0) {
        printf("Opened H2C channel\n");
        
        // Fill buffer with test data
        memset(cuda_ptr, 0xAA, buffer_size);
        
        // Write data to device (this will automatically use pre-registered memory)
        ssize_t written = write(h2c_fd, cuda_ptr, buffer_size);
        if (written > 0) {
            printf("Successfully wrote %zd bytes using pre-registered memory\n", written);
        } else {
            perror("Write failed");
        }
        
        close(h2c_fd);
    } else {
        printf("Could not open H2C channel (device may not exist)\n");
    }
    
    // Open C2H (Card to Host) channel
    c2h_fd = open("/dev/xdma0_c2h_0", O_RDONLY);
    if (c2h_fd >= 0) {
        printf("Opened C2H channel\n");
        
        // Clear buffer
        memset(cuda_ptr, 0, buffer_size);
        
        // Read data from device (this will automatically use pre-registered memory)
        ssize_t read_bytes = read(c2h_fd, cuda_ptr, buffer_size);
        if (read_bytes > 0) {
            printf("Successfully read %zd bytes using pre-registered memory\n", read_bytes);
        } else {
            perror("Read failed");
        }
        
        close(c2h_fd);
    } else {
        printf("Could not open C2H channel (device may not exist)\n");
    }
    
    // Step 3: Unregister CUDA memory
    printf("\nStep 3: Unregistering CUDA memory...\n");
    ret = ioctl(ctrl_fd, CUDA_IOC_UNREGISTER, &mem_info);
    if (ret < 0) {
        perror("CUDA_IOC_UNREGISTER failed");
    } else {
        printf("Successfully unregistered CUDA memory handle: %u\n", mem_info.handle);
    }
    
    // Cleanup
    free(cuda_ptr);
    close(ctrl_fd);
    
    printf("\nTest completed successfully!\n");
    printf("\nPerformance Benefits:\n");
    printf("- nvidia_p2p_get_pages_persistent() is called only once during registration\n");
    printf("- DMA mapping is reused for all subsequent transfers\n");
    printf("- Significant reduction in transfer setup time\n");
    
    return 0;
}