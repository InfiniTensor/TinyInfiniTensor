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
        const auto A = inputs[0], B = inputs[1];
        auto shapeA = A->getDims();
        auto shapeB = B->getDims();
        int rankA = shapeA.size();
        int rankB = shapeB.size();

        // Extract matrix dimensions
        int aM = shapeA[rankA - 2], aK = shapeA[rankA - 1];
        int bK = shapeB[rankB - 2], bN = shapeB[rankB - 1];
        if (transA)
            std::swap(aM, aK);
        if (transB)
            std::swap(bK, bN);

        m = aM;
        n = bN;
        k = aK;

        // Broadcast batch dimensions
        int batchRank = std::max(rankA, rankB) - 2;
        Shape outputShape(batchRank + 2);
        for (int i = 0; i < batchRank; ++i) {
            int dimA = (i < rankA - 2) ? shapeA[i] : 1;
            int dimB = (i < rankB - 2) ? shapeB[i] : 1;
            IT_ASSERT(dimA == dimB || dimA == 1 || dimB == 1,
                      "Incompatible batch dimensions for matmul");
            outputShape[i] = std::max(dimA, dimB);
        }
        outputShape[batchRank] = m;
        outputShape[batchRank + 1] = n;

        return {{outputShape}};
    }

} // namespace infini