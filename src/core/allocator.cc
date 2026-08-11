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
        size_t allocAddr=0;
        // 情况 1：首次适配，找第一个足够大的空闲块。
        auto it =freeBlocks.begin();
        for(;it!=freeBlocks.end();++it){
            if(it->second>=size){
                break;
            }
        }
        if(it!=freeBlocks.end()){
            allocAddr=it->first;
            const size_t blockSize=it->second;
            freeBlocks.erase(it);
            // 块比请求大时候，将多余尾部重新记为空闲块
            if(blockSize>size){
                freeBlocks[allocAddr+size]=blockSize-size;
            }
        }else{
            // 情况 2：没有足够大的空闲块，但末尾恰好有一个空闲块，
            // 复用它的起始地址并向后扩展 peak，避免在它之后留下空洞。
            bool reuseLastBlock=false;
            if (!freeBlocks.empty()){
                auto tail=std::prev(freeBlocks.end());
                if(tail->first+tail->second==this->peak){
                    reuseLastBlock=true;
                    allocAddr=tail->first;
                    freeBlocks.erase(tail);
                    this->peak=allocAddr+size;
                }
            
            }
            // 情况 3：直接在当前水位之后分配新的内存。
            if(!reuseLastBlock){
                allocAddr=this->peak;
                this->peak+=size;
            }
        }
        this->used+=size;

        return allocAddr;
    }

    void Allocator::free(size_t addr, size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        size = getAlignedSize(size);

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来回收内存
        // =================================== 作业 ===================================
        this->used-=size;
        // 先找到要释放的内存块在 freeBlocks 中的位置。
        auto succ = freeBlocks.lower_bound(addr);
         // 先记录左邻居，避免后续删除操作影响迭代器。
        auto pred = freeBlocks.end();
        if (succ != freeBlocks.begin())
            pred = std::prev(succ);

        // 与右邻居相接时合并。
        if (succ != freeBlocks.end() && addr + size == succ->first)
        {
            size += succ->second;
            freeBlocks.erase(succ);
        }

        // 与左邻居相接时合并。
        if (pred != freeBlocks.end() && pred->first + pred->second == addr)
        {
            pred->second += size;
            return;
        }
        freeBlocks[addr]=size;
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
