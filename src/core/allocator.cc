#include "core/allocator.h"
#include <algorithm>
#include <utility>

namespace infini
{
    Allocator::Allocator(Runtime runtime) : runtime(runtime)
    {
        used = 0;
        peak = 0;
        ptr = nullptr;
        cursor = 0;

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

        if (size == 0)
            return cursor;

        for (auto it = freeBlocks.begin(); it != freeBlocks.end(); ++it)
        {
            if (it->second < size)
                continue;

            const size_t addr = it->first;
            const size_t remaining = it->second - size;
            freeBlocks.erase(it);
            if (remaining > 0)
                freeBlocks.emplace(addr + size, remaining);
            used += size;
            return addr;
        }

        const size_t addr = cursor;
        cursor += size;
        peak = std::max(peak, cursor);
        used += size;
        return addr;
    }

    void Allocator::free(size_t addr, size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        size = getAlignedSize(size);

        if (size == 0)
            return;
        IT_ASSERT(addr % alignment == 0);
        IT_ASSERT(addr + size <= cursor);
        IT_ASSERT(size <= used);

        size_t blockStart = addr;
        size_t blockSize = size;
        auto next = freeBlocks.lower_bound(addr);
        if (next != freeBlocks.end())
            IT_ASSERT(addr + size <= next->first, "Free block overlaps");

        if (next != freeBlocks.begin())
        {
            auto prev = std::prev(next);
            IT_ASSERT(prev->first + prev->second <= addr,
                      "Free block overlaps");
            if (prev->first + prev->second == addr)
            {
                blockStart = prev->first;
                blockSize += prev->second;
                freeBlocks.erase(prev);
            }
        }

        next = freeBlocks.lower_bound(blockStart);
        if (next != freeBlocks.end() && blockStart + blockSize == next->first)
        {
            blockSize += next->second;
            freeBlocks.erase(next);
        }

        used -= size;
        if (blockStart + blockSize == cursor)
            cursor = blockStart;
        else
            freeBlocks.emplace(blockStart, blockSize);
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
        if (size == 0)
            return 0;
        return ((size - 1) / this->alignment + 1) * this->alignment;
    }

    void Allocator::info()
    {
        std::cout << "Used memory: " << this->used
                  << ", peak memory: " << this->peak << std::endl;
    }
}
