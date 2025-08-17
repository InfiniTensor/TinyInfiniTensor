#pragma once
#include "core/runtime.h"
#include "core/tensor.h"
#ifdef BUILD_TEST
#include "gtest/gtest.h"
#endif
#include <cstddef>
#include <map>
#include <unordered_set>

namespace infini {
  class Allocator
  {
  private:
    Runtime runtime;

    size_t used;

    size_t peak;

    size_t alignment;

    // pointer to the memory actually allocated
    void *ptr;

    // =================================== 作业 ===================================
    // TODO：可能需要设计一个数据结构来存储free block，以便于管理和合并
    // HINT: 可以使用一个 map 来存储 free block，key 为 block 的起始/结尾地址，value 为 block 的大小
    // =================================== 作业 ===================================
	std::map<size_t, size_t> freeByAddr;        // addr -> size
	std::multimap<size_t, size_t> freeBySize;   // size -> addr
	std::unordered_map<size_t, size_t> live;    // addr -> size

  public:
    Allocator(Runtime runtime);

    virtual ~Allocator();

    // function: simulate memory allocation
    // arguments：
    //     size: size of memory block to be allocated
    // return: head address offset of the allocated memory block
    size_t alloc(size_t size);

    // function: simulate memory free
    // arguments:
    //     addr: head address offset of memory block to be free
    //     size: size of memory block to be freed
    void free(size_t addr, size_t size);

    // function: perform actual memory allocation
    // return: pointer to the head address of the allocated memory
    void *getPtr();

    void info();

	void insertFreeBlock(size_t addr, size_t size);

	void eraseFreeBlockByAddr(std::map<size_t,size_t>::iterator itAddr);

	void eraseFreeBlockBySize(std::multimap<size_t,size_t>::iterator itSize);

	static inline bool checked_add(size_t a, size_t b, size_t &out) {
		if (b > std::numeric_limits<size_t>::max() - a) return false;
		out = a + b;
		return true;
	}
  private:
    // function: memory alignment, rouned up
    // return: size of the aligned memory block
    size_t getAlignedSize(size_t size);
  };
}
