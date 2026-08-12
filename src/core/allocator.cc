#include "core/allocator.h"
#include <algorithm>
#include <iterator>
#include <utility>

namespace infini
{
    Allocator::Allocator(Runtime runtime) : runtime(runtime)
    {
        used = 0;
        peak = 0;
        ptr = nullptr;

        // 'alignment' defaults to sizeof(uint64_t), because it is the length of
        // the longest data type currently supported by the DataType field of
        // the tensor
        alignment = sizeof(uint64_t);
    }

    Allocator::~Allocator()
    {
        if (this->ptr != nullptr)
        {
            runtime->dealloc(this->ptr);
        }
    }

    size_t Allocator::alloc(size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        // pad the size to the multiple of alignment
        size = this->getAlignedSize(size);

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来分配内存，返回起始地址偏移量
        // =================================== 作业 ===================================
        // first-fit：从空闲块表中找到第一个大小足够的块
        for (auto it = freeBlocks.begin(); it != freeBlocks.end(); ++it)
        {
            if (it->second >= size)
            {
                size_t addr = it->first;
                size_t remaining = it->second - size;
                freeBlocks.erase(it);
                // 块被分割后，剩余部分仍是一个空闲块
                if (remaining > 0)
                {
                    freeBlocks.emplace(addr + size, remaining);
                }
                used += size;
                peak = std::max(peak, used);
                return addr;
            }
        }
        // 空闲块表中没有合适的块，从堆顶分配
        size_t addr = used;
        used += size;
        peak = std::max(peak, used);
        return addr;
    }

    void Allocator::free(size_t addr, size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        size = getAlignedSize(size);

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来回收内存
        // =================================== 作业 ===================================
        // 将释放的块插入空闲块表，并与相邻空闲块合并
        // 1) 合并前驱：前一块的结尾 == 当前块开头
        auto it = freeBlocks.lower_bound(addr);
        if (it != freeBlocks.begin())
        {
            auto prev = std::prev(it);
            if (prev->first + prev->second == addr)
            {
                addr = prev->first;
                size += prev->second;
                freeBlocks.erase(prev);
            }
        }
        // 2) 合并后继：当前块的结尾 == 后一块的开头
        it = freeBlocks.lower_bound(addr);
        if (it != freeBlocks.end() && addr + size == it->first)
        {
            size += it->second;
            freeBlocks.erase(it);
        }
        // 3) 插入合并后的空闲块
        freeBlocks.emplace(addr, size);
        used -= size;
    }

    void *Allocator::getPtr()
    {
        if (this->ptr == nullptr)
        {
            this->ptr = runtime->alloc(this->peak);
            printf("Allocator really alloc: %p %lu bytes\n", this->ptr, peak);
        }
        return this->ptr;
    }

    size_t Allocator::getAlignedSize(size_t size)
    {
        return ((size - 1) / this->alignment + 1) * this->alignment;
    }

    void Allocator::info()
    {
        std::cout << "Used memory: " << this->used
                  << ", peak memory: " << this->peak << std::endl;
    }
}
