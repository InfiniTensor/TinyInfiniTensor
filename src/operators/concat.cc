#include "operators/concat.h"
#include "utils/operator_utils.h"

namespace infini {
ConcatObj::ConcatObj(GraphObj *graph, TensorVec inputs, Tensor output, int _dim)
    : OperatorObj(OpType::Concat, inputs, {output}) {
    int rank = inputs[0]->getRank();
    dim = get_real_axis(_dim, rank);
    IT_ASSERT(checkValid(graph));
}

optional<vector<Shape>> ConcatObj::inferShape(const TensorVec &inputs) {
    Shape dims = inputs[0]->getDims();
    auto rank = inputs[0]->getRank();

    // =================================== 作业 ===================================
    // TODO：修改 dims，返回正确的 concat 后的 shape
    // REF: https://onnx.ai/onnx/operators/onnx__Concat.html#concat-13
    
    // All inputs should have the same shape except for the dimension being concatenated
    // Sum up the sizes along the concatenation dimension
    int concatDimSize = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto inputDims = inputs[i]->getDims();
        
        // Verify that all other dimensions match
        if (inputDims.size() != dims.size()) {
            return std::nullopt;
        }
        
        for (size_t j = 0; j < dims.size(); ++j) {
            if ((int)j != dim && inputDims[j] != dims[j]) {
                return std::nullopt;
            }
        }
        
        // Accumulate the size of the concatenation dimension
        concatDimSize += inputDims[dim];
    }
    
    // Update the output shape
    dims[dim] = concatDimSize;

    return {{dims}};
}

std::string ConcatObj::toString() const {
    std::ostringstream os;
    os << "Concat[" << getGuid() << "]";
    os << "(";
    for (auto input : inputs)
        os << vecToString(input->getDims()) << ",";
    os << "dim=" << dim << ",";
    os << "input=";
    for (auto input : inputs)
        os << input->getGuid() << ",";
    os << "output=" << outputs[0]->getGuid() << ")";
    return os.str();
}

} // namespace infini
