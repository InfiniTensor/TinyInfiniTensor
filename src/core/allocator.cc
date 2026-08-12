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

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来分配内存，返回起始地址偏移量
        // =================================== 作业 ===================================
        used += size;
        if(used > peak)
            peak = used;

        if(freeBlocksMap.empty()){
            return peak - size;
        }

        bool freeBlkOk = false;  //是否存在足够大（>= size）的空闲内存块
        auto it = freeBlocksMap.begin();
        for(; it != freeBlocksMap.end(); it++){
            if(it->second >= size){
                freeBlkOk = true;
                if(it->second > size)
                     freeBlocksMap.insert({it->first + size, it->second - size});
                break;
            }
        }
        if(!freeBlkOk){
            it--;
            size_t moreMemory = size - it->second;
            peak += moreMemory;
        }
        freeBlocksMap.erase(it);
        return it->first;
    }

    void Allocator::free(size_t addr, size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        size = getAlignedSize(size);

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来回收内存
        // =================================== 作业 ===================================
        auto it = freeBlocksMap.begin();
        int flag = 0;
        for(; it != freeBlocksMap.end(); it++){   //遍历空闲内存块，检查是否能与待回收内存合并成一个大内存块
            if(it->first + it->second == addr){	  //可以与待回收内存合并，该空闲块在前，待回收内存在后
                flag = -1;
                break;
            }
            else if(it->first == addr + size){	 //可以与待回收内存合并，待回收内存在前，该空闲块在后，
                flag = 1;
                break;
            }
        }
        if(flag == -1){
            freeBlocksMap.insert({it->first, it->second + size}); //因为可以合并，插入合并后的大内存块，删去原来内存块
            freeBlocksMap.erase(it);
        }
        else if(flag == 0){					//标记为0，说明以上遍历时没有找到能合并的空闲块
            freeBlocksMap.insert({addr, size});
        }
        else if(flag == 1){
            freeBlocksMap.insert({addr, size + it->second});
            freeBlocksMap.erase(it);
        }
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
