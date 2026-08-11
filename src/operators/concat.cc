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
    if (inputs.empty())
        return std::nullopt;

    Shape dims = inputs[0]->getDims();
    auto rank = inputs[0]->getRank();

    if (dim < 0 || static_cast<size_t>(dim) >= rank)
        return std::nullopt;

    dims[dim] = 0;
    for (const auto &input : inputs) {
        const auto inputDims = input->getDims();
        if (inputDims.size() != rank)
            return std::nullopt;

        for (size_t axis = 0; axis < rank; ++axis) {
            if (static_cast<int>(axis) != dim && inputDims[axis] != dims[axis])
                return std::nullopt;
        }
        dims[dim] += inputDims[dim];
    }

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
