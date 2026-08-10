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
    IT_ASSERT(!inputs.empty());
    Shape dims = inputs[0]->getDims();
    const auto rank = inputs[0]->getRank();
    IT_ASSERT(dim >= 0 && static_cast<size_t>(dim) < rank);

    for (size_t inputId = 1; inputId < inputs.size(); ++inputId) {
        const Shape current = inputs[inputId]->getDims();
        IT_ASSERT(current.size() == rank);
        for (size_t axis = 0; axis < rank; ++axis) {
            if (axis == static_cast<size_t>(dim))
                dims[axis] += current[axis];
            else
                IT_ASSERT(dims[axis] == current[axis],
                          "Concat dimensions do not match");
        }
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
