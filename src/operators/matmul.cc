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
        // 矩阵乘法: C = A * B
        // A 和 B 的最后两个维度进行矩阵乘法，前面的维度是批量维度
        const auto &A = inputs[0], &B = inputs[1];
        auto dimsA = A->getDims();
        auto dimsB = B->getDims();

        int rankA = A->getRank();
        int rankB = B->getRank();

        // 获取矩阵维度
        // transA/transB 只影响最后两个维度
        int rowA = transA ? dimsA[rankA - 1] : dimsA[rankA - 2];
        int colA = transA ? dimsA[rankA - 2] : dimsA[rankA - 1];
        int rowB = transB ? dimsB[rankB - 1] : dimsB[rankB - 2];
        int colB = transB ? dimsB[rankB - 2] : dimsB[rankB - 1];

        // 保存 m, n, k 用于后续计算
        m = rowA;
        k = colA;
        n = colB;

        // 检查矩阵乘法维度匹配
        IT_ASSERT(colA == rowB, "Matrix dimensions mismatch for matmul");

        // 计算批量维度（支持广播，右对齐）
        int maxRank = std::max(rankA, rankB);
        Shape outputShape(maxRank);

        // 批量维度广播（右对齐）
        for (int i = 0; i < maxRank - 2; ++i)
        {
            // 右对齐：从右边对齐索引
            int idxA = i - (maxRank - rankA);
            int idxB = i - (maxRank - rankB);
            int dimA = (idxA >= 0 && idxA < rankA - 2) ? dimsA[idxA] : 1;
            int dimB = (idxB >= 0 && idxB < rankB - 2) ? dimsB[idxB] : 1;
            
            // 广播规则检查：两个维度必须相等，或其中一个为1
            IT_ASSERT(dimA == dimB || dimA == 1 || dimB == 1, 
                     "Batch dimensions cannot be broadcast");
            
            outputShape[i] = std::max(dimA, dimB);
        }

        // 设置输出的矩阵维度
        outputShape[maxRank - 2] = m;
        outputShape[maxRank - 1] = n;

        return {{outputShape}};
    }



} // namespace infini