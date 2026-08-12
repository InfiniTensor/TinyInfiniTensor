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
        // pad the size to the multiple of alignment
        size = this->getAlignedSize(size);

        // First fit is deterministic and reuses the lowest suitable address.
        for (auto it = freeBlocks.begin(); it != freeBlocks.end(); ++it)
        {
            if (it->second < size)
                continue;
            const size_t addr = it->first;
            const size_t remainder = it->second - size;
            freeBlocks.erase(it);
            if (remainder)
                freeBlocks.emplace(addr + size, remainder);
            used += size;
            return addr;
        }

        // A free block at the current high-water mark can grow in place.  This
        // preserves its address while extending the backing allocation only by
        // the missing bytes.
        if (!freeBlocks.empty())
        {
            auto last = std::prev(freeBlocks.end());
            if (last->first + last->second == peak)
            {
                const size_t addr = last->first;
                const size_t available = last->second;
                freeBlocks.erase(last);
                peak += size - available;
                used += size;
                return addr;
            }
        }

        const size_t addr = peak;
        peak += size;
        used += size;
        return addr;
    }

    void Allocator::free(size_t addr, size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        size = getAlignedSize(size);

        IT_ASSERT(size <= used);
        used -= size;

        auto next = freeBlocks.lower_bound(addr);
        if (next != freeBlocks.end())
            IT_ASSERT(addr + size <= next->first, "Overlapping free block");
        if (next != freeBlocks.begin())
        {
            auto prev = std::prev(next);
            IT_ASSERT(prev->first + prev->second <= addr,
                      "Overlapping free block");
            if (prev->first + prev->second == addr)
            {
                addr = prev->first;
                size += prev->second;
                freeBlocks.erase(prev);
            }
        }
        next = freeBlocks.lower_bound(addr);
        if (next != freeBlocks.end() && addr + size == next->first)
        {
            size += next->second;
            freeBlocks.erase(next);
        }
        freeBlocks.emplace(addr, size);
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
        return size == 0 ? 0 : ((size - 1) / this->alignment + 1) * this->alignment;
    }

    void Allocator::info()
    {
        std::cout << "Used memory: " << this->used
                  << ", peak memory: " << this->peak << std::endl;
    }
}
