#include "core/allocator.h"
#include <utility>

namespace infini
{
	void Allocator::insertFreeBlock(size_t addr, size_t size) {
		IT_ASSERT(size > 0);
		// 回填两个索引
		freeByAddr.emplace(addr, size);
		freeBySize.emplace(size, addr);
	}

	void Allocator::eraseFreeBlockByAddr(std::map<size_t,size_t>::iterator itAddr) {
		// 同步从 size 索引里删除对应项（可能有多个相同 size，按 <size,addr> 唯一定位）
		size_t addr = itAddr->first, sz = itAddr->second;
		auto range = freeBySize.equal_range(sz);
		for (auto it = range.first; it != range.second; ++it) {
			if (it->second == addr) { freeBySize.erase(it); break; }
		}
		freeByAddr.erase(itAddr);
	}

	void Allocator::eraseFreeBlockBySize(std::multimap<size_t,size_t>::iterator itSize) {
		// 同步从 addr 索引里删除对应项
		size_t sz = itSize->first, addr = itSize->second;
		auto itAddr = freeByAddr.find(addr);
		if (itAddr != freeByAddr.end()) {
			IT_ASSERT(itAddr->second == sz);
			freeByAddr.erase(itAddr);
		}
		freeBySize.erase(itSize);
	}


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
        size = this->getAlignedSize(size);

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来分配内存，返回起始地址偏移量
        // =================================== 作业 ===================================

		auto it = freeBySize.lower_bound(size);
		if (it != freeBySize.end()) {
			size_t blkSize = it->first;
			size_t addr    = it->second;

			// 同步删除旧空闲块（两个索引）
			eraseFreeBlockBySize(it);

			// 2) 分裂：保留尾侧残块 [addr+size, addr+blkSize)
			if (blkSize > size) {
				size_t tailAddr;
				[[maybe_unused]] bool ok = checked_add(addr, size, tailAddr);
				IT_ASSERT(ok);
				insertFreeBlock(tailAddr, blkSize - size);
			}

			// 3) 记账：live / used / peak
			live.emplace(addr, size);
			used += size;

			size_t high;
			[[maybe_unused]] bool ok2 = checked_add(addr, size, high);
			IT_ASSERT(ok2);
			if (high > peak) peak = high;   // 注意：peak 是地址高水位，不是 used 峰值

			return addr; 
		}
		size_t addr = peak;
		size_t newPeak;
		bool ok = checked_add(peak, size, newPeak);
		IT_ASSERT(ok);
		peak = newPeak;

		live.emplace(addr, size);
		used += size;
		return addr;
	}

    void Allocator::free(size_t addr, size_t size)
    {
        size = getAlignedSize(size);

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来回收内存
        // =================================== 作业 ===================================
		auto itLive = live.find(addr);
		IT_ASSERT(itLive != live.end());                  // 非法地址
		IT_ASSERT(itLive->second == size);                // 尺寸必须一致（你也可以选择“以 live 为准”）
		live.erase(itLive);
		used -= size;

		// 2) 合并：先将 [addr,size] 投入 freeByAddr，再和前/后邻接块合并
		auto itInsert = freeByAddr.lower_bound(addr);
		size_t newAddr = addr, newSize = size;

		// 与前块合并（prev）
		if (itInsert != freeByAddr.begin()) {
			auto itPrev = std::prev(itInsert);
			size_t prevAddr = itPrev->first, prevSize = itPrev->second;
			size_t prevEnd;
			bool ok = checked_add(prevAddr, prevSize, prevEnd);
			IT_ASSERT(ok);
			if (prevEnd == addr) {
				// 删前块（同步 size 索引）
				eraseFreeBlockByAddr(itPrev);
				newAddr = prevAddr;
				newSize += prevSize;
			}
		}

		// 与后块合并（next = itInsert）
		if (itInsert != freeByAddr.end()) {
			size_t nextAddr = itInsert->first, nextSize = itInsert->second;
			size_t thisEnd;
			bool ok = checked_add(newAddr, newSize, thisEnd);
			IT_ASSERT(ok);
			if (thisEnd == nextAddr) {
				// 删后块（同步 size 索引）
				eraseFreeBlockByAddr(itInsert);
				newSize += nextSize;
			}
		}

		// 3) 写回合并后的最终空闲块到两个索引
		insertFreeBlock(newAddr, newSize);

		// // 4) 回缩 peak：仅当“末端连续空闲覆盖到高水位”
		// //    需要在 freeByAddr 中查看最高地址块是否接触 peak
		auto itLast = freeByAddr.empty() ? freeByAddr.end() : std::prev(freeByAddr.end());
		if (!freeByAddr.empty()) {
			size_t lastAddr = itLast->first, lastSize = itLast->second;
			size_t lastEnd;
			bool ok = checked_add(lastAddr, lastSize, lastEnd);
			IT_ASSERT(ok);
			if (lastEnd == peak) {
				// 从末端收缩：不断回收可贴到峰值的尾块
				// 移除并更新两索引，直到不再贴合
				while (!freeByAddr.empty()) {
					auto itTail = std::prev(freeByAddr.end());
					size_t a = itTail->first, s = itTail->second, e;
					bool ok2 = checked_add(a, s, e);
					IT_ASSERT(ok2);
					if (e != peak) break;
					eraseFreeBlockByAddr(itTail);
					peak = a;
					if (freeByAddr.empty()) break;
				}
			}
		}
    }

    void *Allocator::getPtr()
    {
        if (this->ptr == nullptr)
        {
            this->ptr = runtime->alloc(this->peak);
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
