#include "operators/matmul.h"
#include "utils/operator_utils.h"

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
        IT_ASSERT(inputs.size() == 2);
        auto a = inputs[0]->getDims();
        auto b = inputs[1]->getDims();
        IT_ASSERT(a.size() >= 2 && b.size() >= 2);

        const int aRows = transA ? a[a.size() - 1] : a[a.size() - 2];
        const int aCols = transA ? a[a.size() - 2] : a[a.size() - 1];
        const int bRows = transB ? b[b.size() - 1] : b[b.size() - 2];
        const int bCols = transB ? b[b.size() - 2] : b[b.size() - 1];
        IT_ASSERT(aCols == bRows, "Matmul inner dimensions mismatch");

        Shape aBatch(a.begin(), a.end() - 2);
        Shape bBatch(b.begin(), b.end() - 2);
        Shape output = infer_broadcast(aBatch, bBatch);
        output.push_back(aRows);
        output.push_back(bCols);
        m = aRows;
        n = bCols;
        k = aCols;
        return {{output}};
    }

} // namespace infini
