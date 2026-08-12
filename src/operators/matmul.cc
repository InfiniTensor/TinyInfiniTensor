#include "operators/matmul.h"
#include "utils/operator_utils.h"
#include <algorithm>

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
        const auto A = inputs[0]->getDims();
        const auto B = inputs[1]->getDims();
        auto rankA = A.size(), rankB = B.size();
        IT_ASSERT(rankA >= 2 && rankB >= 2, "MatMul requires rank >= 2");

        // 取最后两维：A[m,k] 或 A[k,m](transA)，B[k,n] 或 B[n,k](transB)
        int mA = A[rankA - 2], kA = A[rankA - 1];
        int kB = B[rankB - 2], nB = B[rankB - 1];
        if (transA)
            std::swap(mA, kA);
        if (transB)
            std::swap(kB, nB);
        IT_ASSERT(kA == kB, "MatMul: inner dims mismatch");

        // 记录 m/n/k 供 toString 使用
        m = mA;
        n = nB;
        k = kA;

        // batch 维度做双向广播
        Shape batchA(A.begin(), A.end() - 2);
        Shape batchB(B.begin(), B.end() - 2);
        Shape batch = infer_broadcast(batchA, batchB);

        Shape output = batch;
        output.emplace_back(m);
        output.emplace_back(n);
        return {{output}};
    }

} // namespace infini