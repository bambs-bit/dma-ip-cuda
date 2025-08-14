# CMakeLists.txt for CUDA XDMA test programs
cmake_minimum_required(VERSION 3.10)
project(CUDA_XDMA_TEST)

set(CMAKE_CUDA_ARCHITECTURES 86)

# Find CUDA package
find_package(CUDA REQUIRED)
include_directories(${CUDA_INCLUDE_DIRS})

# 启用 CUDA 支持
find_package(CUDAToolkit REQUIRED)

# Set CUDA flags
set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} -O2)

# Set C/C++ flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O2")
# set(CUDA_LIBRARIES "cuda cudart")

# Define targets
if(WIN32)
    # Windows-specific targets
    cuda_add_executable(cuda_xdma_test cuda_xdma_test.c)
    cuda_add_executable(cuda_xdma_advanced cuda_xdma_advanced.cu)
    cuda_add_executable(cuda_xdma_windows cuda_xdma_windows.cu)
    cuda_add_executable(cuda_xdma_real cuda_xdma_real.cu)
    
    # Link libraries
    target_link_libraries(cuda_xdma_test ${CUDA_LIBRARIES})
    target_link_libraries(cuda_xdma_advanced ${CUDA_LIBRARIES})
    target_link_libraries(cuda_xdma_windows ${CUDA_LIBRARIES})
    target_link_libraries(cuda_xdma_real ${CUDA_LIBRARIES})
else()
    # Linux/Unix targets
    # cuda_add_executable(cuda_xdma_test cuda_xdma_test.c)
    cuda_add_executable(cuda_xdma_advanced cuda_xdma_advanced.cu)
    cuda_add_executable(cuda_xdma_real cuda_xdma_real.cu)
    cuda_add_executable(cuda_xdma_bm cuda_xdma_bm.cu)

    # Link libraries
    # target_link_libraries(cuda_xdma_test ${CUDA_LIBRARIES})
    target_link_libraries(cuda_xdma_advanced ${CUDA_LIBRARIES} -lcuda  CUDA::cudart)
    target_link_libraries(cuda_xdma_real ${CUDA_LIBRARIES} -lcuda CUDA::cudart)
    target_link_libraries(cuda_xdma_bm ${CUDA_LIBRARIES} -lcuda CUDA::cudart)
endif()

# Installation rules
install(TARGETS 
    # cuda_xdma_test 
    cuda_xdma_advanced 
    cuda_xdma_real
    cuda_xdma_bm
    RUNTIME DESTINATION bin
)

if(WIN32)
    install(TARGETS cuda_xdma_windows RUNTIME DESTINATION bin)
endif()

# Add README.md to installation
install(FILES README.md DESTINATION share/cuda_xdma_test)