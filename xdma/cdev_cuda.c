// cdev_cuda.c
// #include <linux/module.h>
#include <linux/fs.h>
#include <linux/cdev.h>
#include <linux/device.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/mutex.h>
#include <linux/pci.h>

#include "nv-p2p.h"
#include "cdev_cuda.h"

// #define DEVICE_NAME "xdma_cuda"
// #define CLASS_NAME "xdma"

// static int major;
// static struct class *cuda_class;
// static struct cdev cuda_cdev;
// static DEFINE_MUTEX(cuda_mutex);

// 全局管理结构
static LIST_HEAD(cuda_ctx_list);
static DEFINE_MUTEX(cuda_ctx_mutex);
static u32 handle_counter = 1;

// 临时上下文，用于兼容旧接口
static struct cuda_ctx cc_ctx;

// 查找预注册的上下文
static struct cuda_ctx *find_cuda_ctx_by_handle(u32 handle) {
  struct cuda_ctx *ctx;
  list_for_each_entry(ctx, &cuda_ctx_list, list) {
    if (ctx->handle == handle)
      return ctx;
  }
  return NULL;
}

// 查找包含指定虚拟地址的上下文
static struct cuda_ctx *find_cuda_ctx_by_va(u64 va, u64 size) {
  struct cuda_ctx *ctx;
  list_for_each_entry(ctx, &cuda_ctx_list, list) {
    if (va >= ctx->va && (va + size) <= (ctx->va + ctx->mapped_size))
      return ctx;
  }
  return NULL;
}

// 预注册CUDA内存
int cdev_cuda_register_memory(struct pci_dev *dev, struct cuda_mem_info *info) {
  struct cuda_ctx *ctx;
  struct nvidia_p2p_page_table *page_table = NULL;
  int ret;

  if (!info || !dev)
    return -EINVAL;

  ctx = kzalloc(sizeof(*ctx), GFP_KERNEL);
  if (!ctx)
    return -ENOMEM;

  // 初始化上下文
  INIT_LIST_HEAD(&ctx->list);
  mutex_init(&ctx->lock);
  atomic_set(&ctx->ref_count, 0);
  ctx->va = info->va;
  ctx->mapped_size = info->size;
  ctx->dev = dev;

  // 预先执行nvidia_p2p_get_pages_persistent
  ret = nvidia_p2p_get_pages_persistent(ctx->va, ctx->mapped_size, &page_table, NVIDIA_P2P_FLAGS_DEFAULT);
  if (ret) {
    pr_err("nvidia_p2p_get_pages_persistent failed: %d (va=0x%llx, len=%llu)\n",
           ret, ctx->va, ctx->mapped_size);
    kfree(ctx);
    return -EFAULT;
  }

  ctx->page_table = page_table;

  // 预先执行DMA映射
  ret = nvidia_p2p_dma_map_pages(dev, page_table, &ctx->dma_mapping);
  if (ret) {
    pr_err("nvidia_p2p_dma_map_pages failed: %d\n", ret);
    nvidia_p2p_put_pages_persistent(ctx->va, page_table, 0);
    nvidia_p2p_free_page_table(page_table);
    kfree(ctx);
    return -EFAULT;
  }

  mutex_lock(&cuda_ctx_mutex);
  ctx->handle = handle_counter++;
  list_add(&ctx->list, &cuda_ctx_list);
  mutex_unlock(&cuda_ctx_mutex);

  info->handle = ctx->handle;

  pr_info("CUDA memory registered: handle=%u, va=0x%llx, size=%llu, page_size_type=%u, entries=%u\n",
          ctx->handle, ctx->va, ctx->mapped_size, page_table->page_size, page_table->entries);

  return 0;
}

// 取消注册CUDA内存
int cdev_cuda_unregister_memory(u32 handle) {
  struct cuda_ctx *ctx;
  int ret = 0;

  mutex_lock(&cuda_ctx_mutex);
  ctx = find_cuda_ctx_by_handle(handle);
  if (!ctx) {
    mutex_unlock(&cuda_ctx_mutex);
    pr_err("CUDA context not found for handle %u\n", handle);
    return -EINVAL;
  }

  // 检查引用计数
  if (atomic_read(&ctx->ref_count) > 0) {
    mutex_unlock(&cuda_ctx_mutex);
    pr_err("CUDA context handle %u is still in use (ref_count=%d)\n",
           handle, atomic_read(&ctx->ref_count));
    return -EBUSY;
  }

  list_del(&ctx->list);
  mutex_unlock(&cuda_ctx_mutex);

  // 清理资源
  if (ctx->dma_mapping) {
    nvidia_p2p_dma_unmap_pages(ctx->dev, ctx->page_table, ctx->dma_mapping);
  }

  if (ctx->page_table) {
    nvidia_p2p_put_pages_persistent(ctx->va, ctx->page_table, 0);
    nvidia_p2p_free_page_table(ctx->page_table);
  }

  pr_info("CUDA memory unregistered: handle=%u\n", handle);
  kfree(ctx);
  return ret;
}

int cdev_cuda_get_sg_table(struct pci_dev *dev, struct xdma_io_cb *cb, bool write) {
  struct cuda_ctx *ctx;
  struct nvidia_p2p_page_table *page_table = NULL;
  struct sg_table *sgt = &cb->sgt;
  struct scatterlist *sg;
  size_t len = cb->len;
  size_t page_size_bytes;
  int ret, i;
  u64 va = (u64)cb->buf;

  // 首先检查是否有预注册的内存可以使用（性能优化路径）
  mutex_lock(&cuda_ctx_mutex);
  ctx = find_cuda_ctx_by_va(va, len);
  if (ctx) {
    atomic_inc(&ctx->ref_count);
    mutex_unlock(&cuda_ctx_mutex);

    pr_debug("Using pre-registered CUDA memory: handle=%u, va=0x%llx, len=%zu\n",
             ctx->handle, va, len);

    // 构造scatterlist（重用已有的DMA映射）
    ret = sg_alloc_table(sgt, ctx->dma_mapping->entries, GFP_KERNEL);
    if (ret) {
      pr_err("sg_alloc_table failed\n");
      atomic_dec(&ctx->ref_count);
      return -ENOMEM;
    }

    // 根据page_size枚举值计算实际页面大小
    switch (ctx->page_table->page_size) {
    case 0: // NVIDIA_P2P_PAGE_SIZE_4KB
      page_size_bytes = 4 * 1024;
      break;
    case 1: // NVIDIA_P2P_PAGE_SIZE_64KB
      page_size_bytes = 64 * 1024;
      break;
    case 2: // NVIDIA_P2P_PAGE_SIZE_128KB
      page_size_bytes = 128 * 1024;
      break;
    default:
      pr_err("Unknown page size type: %u\n", ctx->page_table->page_size);
      page_size_bytes = 64 * 1024; // 默认64KB
      break;
    }

    sg = sgt->sgl;
    for (i = 0; i < ctx->dma_mapping->entries; i++, sg = sg_next(sg)) {
      sg_dma_address(sg) = ctx->dma_mapping->dma_addresses[i];
      sg_dma_len(sg) = page_size_bytes;
    }

    cb->handle = ctx;
    return 0;
  }
  mutex_unlock(&cuda_ctx_mutex);

  // 没有预注册的内存，使用传统路径（兼容性）
  // pr_debug("Using traditional CUDA memory mapping: va=0x%llx, len=%zu\n", va, len);

  cc_ctx.va = va;
  cc_ctx.mapped_size = len;
  cc_ctx.dev = dev;

  // Step 1: 注册 GPU 显存页面 (使用persistent API)
  ret = nvidia_p2p_get_pages_persistent(cc_ctx.va, cc_ctx.mapped_size, &page_table, NVIDIA_P2P_FLAGS_DEFAULT);
  if (ret) {
    pr_err("nvidia_p2p_get_pages_persistent failed: %d (va=0x%llx, len=%zu)\n", ret, cc_ctx.va, cc_ctx.mapped_size);
    return -EFAULT;
  }

  // pr_info("CUDA P2P: va=0x%llx, len=%zu, page_size_type=%u, entries=%u\n",
  //         cc_ctx.va, cc_ctx.mapped_size, page_table->page_size, page_table->entries);

  // Step 2: DMA 映射
  ret = nvidia_p2p_dma_map_pages(cc_ctx.dev, page_table, &cc_ctx.dma_mapping);
  if (ret) {
    pr_err("nvidia_p2p_dma_map_pages failed: %d\n", ret);
    nvidia_p2p_put_pages_persistent(cc_ctx.va, page_table, 0);
    nvidia_p2p_free_page_table(page_table);
    return -EFAULT;
  }

  // Step 3: 构造 scatterlist
  ret = sg_alloc_table(sgt, cc_ctx.dma_mapping->entries, GFP_KERNEL);
  if (ret) {
    pr_err("sg_alloc_table failed\n");
    nvidia_p2p_dma_unmap_pages(cc_ctx.dev, page_table, cc_ctx.dma_mapping);
    nvidia_p2p_put_pages_persistent(cc_ctx.va, page_table, 0);
    nvidia_p2p_free_page_table(page_table);
    return -ENOMEM;
  }

  // 根据page_size枚举值计算实际页面大小
  switch (page_table->page_size) {
  case 0: // NVIDIA_P2P_PAGE_SIZE_4KB
    page_size_bytes = 4 * 1024;
    break;
  case 1: // NVIDIA_P2P_PAGE_SIZE_64KB
    page_size_bytes = 64 * 1024;
    break;
  case 2: // NVIDIA_P2P_PAGE_SIZE_128KB
    page_size_bytes = 128 * 1024;
    break;
  default:
    pr_err("Unknown page size type: %u\n", page_table->page_size);
    page_size_bytes = 64 * 1024; // 默认64KB
    break;
  }

  sg = sgt->sgl;
  for (i = 0; i < cc_ctx.dma_mapping->entries; i++, sg = sg_next(sg)) {
    sg_dma_address(sg) = cc_ctx.dma_mapping->dma_addresses[i];
    sg_dma_len(sg) = page_size_bytes;
  }

  cc_ctx.page_table = page_table;

  cb->handle = &cc_ctx;
  return 0;
}

void cdev_cuda_put_sg_table(struct xdma_io_cb *cb, bool write) {
  struct cuda_ctx *ctx = (struct cuda_ctx *)cb->handle;

  if (!ctx)
    return;

  sg_free_table(&cb->sgt);

  // 检查是否是预注册的上下文（通过检查是否在全局列表中）
  mutex_lock(&cuda_ctx_mutex);
  if (find_cuda_ctx_by_handle(ctx->handle)) {
    // 这是预注册的上下文，只需要减少引用计数
    atomic_dec(&ctx->ref_count);
    mutex_unlock(&cuda_ctx_mutex);
    pr_debug("Released pre-registered CUDA memory: handle=%u\n", ctx->handle);
  } else {
    mutex_unlock(&cuda_ctx_mutex);
    // 这是传统路径的临时上下文，需要完全清理
    pr_debug("Cleaning up traditional CUDA memory mapping\n");

    // 先取消DMA映射
    if (ctx->dma_mapping) {
      nvidia_p2p_dma_unmap_pages(ctx->dev, ctx->page_table, ctx->dma_mapping);
    }

    // 释放P2P页面 (使用persistent API)
    if (ctx->page_table) {
      nvidia_p2p_put_pages_persistent(ctx->va, ctx->page_table, 0);
      nvidia_p2p_free_page_table(ctx->page_table);
    }

    memset(ctx, 0, sizeof(struct cuda_ctx));
  }

  cb->handle = NULL;
}
