#include "utils/operator_utils.h"
#include "core/runtime.h"

namespace infini {

Shape infer_broadcast(const Shape &A, const Shape &B) {

    // =================================== 作业 ===================================
    // TODO：对 A 和 B 进行双向广播，返回广播后的形状。
    // REF: https://github.com/onnx/onnx/blob/main/docs/Broadcasting.md
    
    // Broadcasting rules:
    // 1. If two shapes have different ranks, prepend 1s to the shorter one
    // 2. For each dimension, the output dimension is max(dim_A, dim_B)
    // 3. Dimensions are compatible if they are equal or one of them is 1
    
    size_t rankA = A.size();
    size_t rankB = B.size();
    size_t maxRank = std::max(rankA, rankB);
    
    Shape result(maxRank);
    
    // Iterate from the trailing dimensions
    for (size_t i = 0; i < maxRank; ++i) {
        int dimA = 1, dimB = 1;
        
        // Get dimension from A (if exists)
        if (i < rankA) {
            dimA = A[rankA - 1 - i];
        }
        
        // Get dimension from B (if exists)
        if (i < rankB) {
            dimB = B[rankB - 1 - i];
        }
        
        // Check compatibility and compute output dimension
        if (dimA == dimB) {
            result[maxRank - 1 - i] = dimA;
        } else if (dimA == 1) {
            result[maxRank - 1 - i] = dimB;
        } else if (dimB == 1) {
            result[maxRank - 1 - i] = dimA;
        } else {
            // Incompatible dimensions
            IT_ASSERT(false, "Incompatible broadcast dimensions");
        }
    }
    // =================================== 作业 ===================================
    
    return result;
}

int get_real_axis(const int &axis, const int &rank) {
    IT_ASSERT(rank >= 1);
    IT_ASSERT(axis >= -rank && axis <= (rank - 1));
    int newAxis;
    if (axis < 0) {
        newAxis = rank + axis;
    } else {
        newAxis = axis;
    }
    return newAxis;
}

Shape locate_index(size_t inputN, const Shape &shape) {
    Shape ans(shape.size());
    auto i = ans.rbegin();
    auto j = shape.rbegin(), ej = shape.rend();
    while (j != ej) {
        auto div = std::div(inputN, *j++);
        *i++ = div.rem;
        inputN = div.quot;
    }
    return ans;
}

size_t delocate_index(const Shape &shapeIndex, const Shape &shape,
                      const Shape &stride) {
    size_t ans = 0;
    Shape index(shapeIndex.size());
    IT_ASSERT(shapeIndex.size() == shape.size());
    IT_ASSERT(shape.size() == stride.size());
    for (size_t i = 0; i < shape.size(); ++i) {
        index[i] = shapeIndex[i] % shape[i];
        ans += index[i] * stride[i];
    }
    return ans;
}

std::string device_to_str(Device device) {
    std::string deviceStr;
    switch (device) {
    case Device::CPU:
        return "CPU";
    default:
        IT_TODO_HALT();
    }
}

std::string get_kernel_attrs_str(const KernelAttrs &kernelAttrs) {
    std::string deviceStr = device_to_str(std::get<0>(kernelAttrs));
    std::string opStr = OpType(std::get<1>(kernelAttrs)).toString();
    return deviceStr + ", " + opStr;
}

} // namespace infini
