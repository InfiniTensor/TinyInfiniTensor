#include "operators/matmul.h"
#include <cstddef>

namespace infini
{

    MatmulObj::MatmulObj(GraphObj *graph, Tensor A, Tensor B, Tensor C, bool transA,
                         bool transB)
        : OperatorObj(OpType::MatMul, TensorVec{A, B}, {C}),
          transA(transA), transB(transB)
    {
        IT_ASSERT(checkValid(graph));
    }

    string MatmulObj::toString() const
    {
        std::ostringstream os;
        os << "Matmul([" << (transA ? "A^T" : "A") << "," << (transB ? "B^T" : "B]")
           << ",A=" << inputs[0]->getGuid()
           << ",B=" << inputs[1]->getGuid() << ",C=" << outputs[0]->getGuid()
           << ",mnk=[" << m << "," << n << "," << k << "])";
        return os.str();
    }

    optional<vector<Shape>> MatmulObj::inferShape(const TensorVec &inputs)
    {
        // =================================== 作业 ===================================
        // TODO：返回经过 matmul 操作后的 shape
        // REF: https://github.com/onnx/onnx/blob/main/docs/Operators.md#gemm
        // =================================== 作业 ===================================
		Shape ret = inputs[0]->getDims();
		for (size_t i = 0; i < inputs[1]->getRank() - 2; ++i) {
			ret[i] = std::max(ret[i], inputs[1]->getDims()[i]);
		}
		ret[ret.size() - 2] = transA ? inputs[0]->getDims()[ret.size() - 1] : inputs[0]->getDims()[ret.size() - 2];
		ret[ret.size() - 1] = transB ? inputs[1]->getDims()[ret.size() - 2] : inputs[1]->getDims()[ret.size() - 1];
        return {{ret}};
    }

} // namespace infini