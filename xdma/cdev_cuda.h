#ifndef CDEV_CUDA_H
#define CDEV_CUDA_H

#include <linux/types.h>
#include <linux/ioctl.h>
// #include <linux/scatterlist.h>
#include "libxdma.h"

#define CUDA_IOCTL_MAGIC 'C'
#define CUDA_IOC_REGISTER _IOWR(CUDA_IOCTL_MAGIC, 1, struct cuda_mem_info)
#define CUDA_IOC_UNREGISTER _IOW(CUDA_IOCTL_MAGIC, 2, struct cuda_mem_info)
#define CUDA_IOC_GET_HANDLE _IOWR(CUDA_IOCTL_MAGIC, 3, struct cuda_mem_info)

struct cuda_mem_info {
  __u64 va;      // 用户传入的 CUDA 虚拟地址
  __u64 size;    // 内存大小
  __u32 handle;  // 驱动返回的句柄，用于后续操作
  __u32 reserved;
};

// 预注册的CUDA内存上下文
struct cuda_ctx {
  struct list_head list;
  u32 handle;
  u64 va;
  u64 mapped_size;
  struct nvidia_p2p_page_table *page_table;
  struct nvidia_p2p_dma_mapping *dma_mapping;
  struct pci_dev *dev;
  atomic_t ref_count;  // 引用计数
  struct mutex lock;   // 保护此上下文的锁
};

int cdev_cuda_get_sg_table(struct pci_dev *dev, struct xdma_io_cb *cb, bool write);
void cdev_cuda_put_sg_table(struct xdma_io_cb *cb, bool write);

// 新增的预注册接口
int cdev_cuda_register_memory(struct pci_dev *dev, struct cuda_mem_info *info);
int cdev_cuda_unregister_memory(u32 handle);
int cdev_cuda_get_sg_table_by_handle(u32 handle, struct xdma_io_cb *cb, bool write);

#endif
