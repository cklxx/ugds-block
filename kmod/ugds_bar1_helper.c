// SPDX-License-Identifier: BSD-3-Clause
// UGDS BAR1 Helper Kernel Module
// One-time privileged control-plane helper: pins GPU HBM memory via
// nvidia_p2p_get_pages() and maps 64 KiB GPU BAR1 pages for an NVMe PCIe
// peer device via nvidia_p2p_dma_map_pages(). Data path stays 100% in
// user space (SPDK / uGDS NVMe SQ/CQ polling).

#include <linux/module.h>
#include <linux/miscdevice.h>
#include <linux/fs.h>
#include <linux/uaccess.h>
#include <linux/slab.h>
#include <linux/pci.h>
#include <linux/list.h>
#include <linux/mutex.h>
#include <linux/atomic.h>

#include "nv-p2p.h"
#include "ugds_bar1_uapi.h"

struct ugds_pinned_region {
    struct list_head list;
    uint64_t handle;
    uint64_t gpu_vaddr;
    uint64_t length;
    struct pci_dev *nvme_pdev;
    struct nvidia_p2p_page_table *page_table;
    struct nvidia_p2p_dma_mapping *dma_mapping;
    atomic_t invalidated;
};

static DEFINE_MUTEX(g_lock);
static LIST_HEAD(g_regions);
static uint64_t g_next_handle = 1;

static void ugds_p2p_free_cb(void *data)
{
    struct ugds_pinned_region *reg = (struct ugds_pinned_region *)data;
    if (!reg) return;
    atomic_set(&reg->invalidated, 1);
    if (reg->dma_mapping) {
        nvidia_p2p_free_dma_mapping(reg->dma_mapping);
        reg->dma_mapping = NULL;
    }
    if (reg->page_table) {
        nvidia_p2p_free_page_table(reg->page_table);
        reg->page_table = NULL;
    }
}

static void ugds_release_region(struct ugds_pinned_region *reg)
{
    if (!atomic_read(&reg->invalidated)) {
        if (reg->dma_mapping && reg->nvme_pdev) {
            nvidia_p2p_dma_unmap_pages(reg->nvme_pdev, reg->page_table, reg->dma_mapping);
            reg->dma_mapping = NULL;
        }
        if (reg->page_table) {
            nvidia_p2p_put_pages(0, 0, reg->gpu_vaddr, reg->page_table);
            reg->page_table = NULL;
        }
    }
    if (reg->nvme_pdev) {
        pci_dev_put(reg->nvme_pdev);
        reg->nvme_pdev = NULL;
    }
    kfree(reg);
}

static long ugds_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    if (cmd == UGDS_IOC_PIN_GPU_BAR1) {
        struct ugds_pin_req req;
        struct ugds_pinned_region *reg;
        uint64_t *k_addrs = NULL;
        uint32_t i, n;
        int ret;

        if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
            return -EFAULT;
        if ((req.gpu_vaddr & (UGDS_GPU_PAGE_SIZE - 1)) ||
            (req.length == 0) ||
            (req.length & (UGDS_GPU_PAGE_SIZE - 1)))
            return -EINVAL;

        reg = kzalloc(sizeof(*reg), GFP_KERNEL);
        if (!reg) return -ENOMEM;

        reg->gpu_vaddr = req.gpu_vaddr;
        reg->length    = req.length;
        atomic_set(&reg->invalidated, 0);

        ret = nvidia_p2p_get_pages(0, 0, req.gpu_vaddr, req.length,
                                   &reg->page_table, ugds_p2p_free_cb, reg);
        if (ret != 0) {
            kfree(reg);
            return ret;
        }

        if (req.nvme_bus != 0 || req.nvme_devfn != 0) {
            reg->nvme_pdev = pci_get_domain_bus_and_slot(
                req.nvme_domain, req.nvme_bus, req.nvme_devfn);
            if (!reg->nvme_pdev) {
                ugds_release_region(reg);
                return -ENODEV;
            }
            ret = nvidia_p2p_dma_map_pages(reg->nvme_pdev, reg->page_table,
                                           &reg->dma_mapping);
            if (ret != 0) {
                ugds_release_region(reg);
                return ret;
            }
            n = reg->dma_mapping->entries;
        } else {
            n = reg->page_table->entries;
        }

        if (n > req.max_pages) {
            ugds_release_region(reg);
            return -ENOSPC;
        }

        k_addrs = kmalloc_array(n, sizeof(uint64_t), GFP_KERNEL);
        if (!k_addrs) {
            ugds_release_region(reg);
            return -ENOMEM;
        }
        for (i = 0; i < n; i++) {
            k_addrs[i] = reg->dma_mapping
                ? (uint64_t)reg->dma_mapping->dma_addresses[i]
                : (uint64_t)reg->page_table->pages[i]->physical_address;
        }
        if (copy_to_user((void __user *)req.dma_addrs_uptr, k_addrs,
                         n * sizeof(uint64_t))) {
            kfree(k_addrs);
            ugds_release_region(reg);
            return -EFAULT;
        }
        kfree(k_addrs);

        mutex_lock(&g_lock);
        reg->handle = g_next_handle++;
        list_add_tail(&reg->list, &g_regions);
        mutex_unlock(&g_lock);

        req.handle_out    = reg->handle;
        req.num_pages_out = n;
        if (copy_to_user((void __user *)arg, &req, sizeof(req)))
            return -EFAULT;
        return 0;
    }

    if (cmd == UGDS_IOC_UNPIN_GPU_BAR1) {
        struct ugds_unpin_req req;
        struct ugds_pinned_region *reg, *tmp;
        if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
            return -EFAULT;
        mutex_lock(&g_lock);
        list_for_each_entry_safe(reg, tmp, &g_regions, list) {
            if (reg->handle == req.handle) {
                list_del(&reg->list);
                mutex_unlock(&g_lock);
                ugds_release_region(reg);
                return 0;
            }
        }
        mutex_unlock(&g_lock);
        return -ENOENT;
    }
    return -ENOTTY;
}

static const struct file_operations ugds_fops = {
    .owner          = THIS_MODULE,
    .unlocked_ioctl = ugds_ioctl,
};

static struct miscdevice ugds_misc = {
    .minor = MISC_DYNAMIC_MINOR,
    .name  = "ugds_bar1",
    .fops  = &ugds_fops,
};

static int __init ugds_bar1_init(void)
{
    return misc_register(&ugds_misc);
}

static void __exit ugds_bar1_exit(void)
{
    struct ugds_pinned_region *reg, *tmp;
    misc_deregister(&ugds_misc);
    mutex_lock(&g_lock);
    list_for_each_entry_safe(reg, tmp, &g_regions, list) {
        list_del(&reg->list);
        ugds_release_region(reg);
    }
    mutex_unlock(&g_lock);
}

module_init(ugds_bar1_init);
module_exit(ugds_bar1_exit);
MODULE_LICENSE("Dual BSD/GPL");
MODULE_DESCRIPTION("UGDS GPU BAR1 P2P Page Pinning Helper");
