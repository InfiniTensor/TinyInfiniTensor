#include "operators/matmul.h"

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
        const auto A = inputs[0];
        auto a_dim = A->getDims();
        const auto B = inputs[1];
        auto b_dim = B->getDims();
        int size = a_dim.size();
        Shape res = a_dim;
        //multi-dimensional broadcasting except for the last two dimensions
        for(int i = 0; i < size - 2; i++){
            if(a_dim[i] < b_dim[i])
                res[i] = b_dim[i];
        }

        if(transA)
            res[size - 2] = a_dim[size - 1];
        if(transB)
            res[size - 1] = b_dim[size - 2];
        else
            res[size - 1] = b_dim[size - 1];

        std::vector<Shape> vec {res};
        return vec;
    }

} // namespace infini