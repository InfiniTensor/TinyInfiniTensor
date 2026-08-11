#include "core/allocator.h"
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
        IT_ASSERT(size > 0);
        // pad the size to the multiple of alignment
        size = this->getAlignedSize(size);

        size_t addr = 0;
        auto fit = freeBlocks.end();
        for (auto it = freeBlocks.begin(); it != freeBlocks.end(); ++it)
        {
            if (it->second >= size)
            {
                fit = it;
                break;
            }
        }

        if (fit != freeBlocks.end())
        {
            addr = fit->first;
            const size_t blockSize = fit->second;
            freeBlocks.erase(fit);
            if (blockSize > size)
                freeBlocks.emplace(addr + size, blockSize - size);
        }
        else if (!freeBlocks.empty())
        {
            auto tail = std::prev(freeBlocks.end());
            if (tail->first + tail->second == peak)
            {
                addr = tail->first;
                const size_t available = tail->second;
                freeBlocks.erase(tail);
                peak += size - available;
            }
            else
            {
                addr = peak;
                peak += size;
            }
        }
        else
        {
            addr = peak;
            peak += size;
        }

        used += size;
        return addr;
    }

    void Allocator::free(size_t addr, size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        IT_ASSERT(size > 0);
        size = getAlignedSize(size);
        const size_t releasedSize = size;
        IT_ASSERT(addr % alignment == 0);
        IT_ASSERT(addr <= peak && size <= peak - addr);
        IT_ASSERT(used >= size);

        auto next = freeBlocks.lower_bound(addr);
        if (next != freeBlocks.end())
            IT_ASSERT(addr + size <= next->first,
                      "Freed block overlaps an existing free block");

        if (next != freeBlocks.begin())
        {
            auto previous = std::prev(next);
            IT_ASSERT(previous->first + previous->second <= addr,
                      "Freed block overlaps an existing free block");
            if (previous->first + previous->second == addr)
            {
                addr = previous->first;
                size += previous->second;
                freeBlocks.erase(previous);
            }
        }

        next = freeBlocks.lower_bound(addr);
        if (next != freeBlocks.end() && addr + size == next->first)
        {
            size += next->second;
            freeBlocks.erase(next);
        }
        freeBlocks.emplace(addr, size);
        used -= releasedSize;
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
