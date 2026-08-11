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
        // =================================== 作业 ===================================
        const Shape dimsA = inputs[0]->getDims();
        const Shape dimsB = inputs[1]->getDims();

        IT_ASSERT(dimsA.size() >= 2 && dimsB.size() >= 2, "Matmul inputs must have at least two dimensions");

        const size_t rankA = dimsA.size();
        const size_t rankB = dimsB.size();

        // 根据 transA 确定 A 的 M 和 K。
        m = transA ? dimsA[rankA - 1] : dimsA[rankA - 2];
        const ShapeElem kA =transA ? dimsA[rankA - 2] : dimsA[rankA - 1];
        // 根据 transB 确定 B 的 K 和 N。
        const ShapeElem kB = transB ? dimsB[rankB - 1] : dimsB[rankB - 2];
        n = transB ? dimsB[rankB - 2] : dimsB[rankB - 1];

        IT_ASSERT(kA == kB, "Matmul inputs' inner dimensions must match");
        k=kA;

        // 去掉最后两个矩阵维度，留下 batch 维度。
        Shape batchA(dimsA.begin(), dimsA.end() - 2);
        Shape batchB(dimsB.begin(), dimsB.end() - 2);

        // 对 batch 维度进行广播。
        Shape outputDims = infer_broadcast(batchA, batchB);

        //在 batch 形状后加入矩阵乘法结果 {M, N}。
        outputDims.push_back(m);
        outputDims.push_back(n);


        return {{outputDims}};
    }

} // namespace infini