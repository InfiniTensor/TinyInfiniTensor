#include "core/allocator.h"
#include <algorithm>
#include <utility>

namespace infini
{
    Allocator::Allocator(Runtime runtime) : runtime(runtime)
    {
        used = 0;
        peak = 0;
        currentEnd = 0;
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
        size = this->getAlignedSize(size);

        // First fit keeps allocation deterministic and reuses free space.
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

        const size_t addr = currentEnd;
        currentEnd += size;
        peak = std::max(peak, currentEnd);
        used += size;
        return addr;
    }

    void Allocator::free(size_t addr, size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        IT_ASSERT(size > 0);
        size = getAlignedSize(size);

        IT_ASSERT(addr % alignment == 0);
        IT_ASSERT(addr <= currentEnd && size <= currentEnd - addr);
        IT_ASSERT(size <= used);

        auto next = freeBlocks.lower_bound(addr);
        if (next != freeBlocks.end())
            IT_ASSERT(addr + size <= next->first);
        if (next != freeBlocks.begin())
        {
            const auto prev = std::prev(next);
            IT_ASSERT(prev->first + prev->second <= addr);
        }

        auto current = freeBlocks.emplace_hint(next, addr, size);

        next = std::next(current);
        if (next != freeBlocks.end() &&
            current->first + current->second == next->first)
        {
            current->second += next->second;
            freeBlocks.erase(next);
        }
        if (current != freeBlocks.begin())
        {
            auto prev = std::prev(current);
            if (prev->first + prev->second == current->first)
            {
                prev->second += current->second;
                freeBlocks.erase(current);
                current = prev;
            }
        }

        used -= size;

        if (current->first + current->second == currentEnd)
        {
            currentEnd = current->first;
            freeBlocks.erase(current);
        }
    }

    void *Allocator::getPtr()
    {
        if (this->ptr == nullptr)
        {
            this->ptr = runtime->alloc(this->peak);
            printf("Allocator really alloc: %p %zu bytes\n", this->ptr, peak);
        }
        return this->ptr;
    }

    size_t Allocator::getAlignedSize(size_t size)
    {
        IT_ASSERT(size > 0);
        return ((size - 1) / this->alignment + 1) * this->alignment;
    }

    void Allocator::info()
    {
        std::cout << "Used memory: " << this->used
                  << ", peak memory: " << this->peak << std::endl;
    }
}
