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
        const auto B = inputs[1];
        
        Shape shapeA = A->getDims();
        Shape shapeB = B->getDims();
        
        int rankA = shapeA.size();
        int rankB = shapeB.size();
        
        // 确保输入至少是2D
        IT_ASSERT(rankA >= 2 && rankB >= 2, "MatMul inputs must be at least 2D");
        
        // 获取矩阵维度
        int M, N, K_A, K_B;
        
        if (transA) {
            M = shapeA[rankA - 1];
            K_A = shapeA[rankA - 2];
        } else {
            M = shapeA[rankA - 2];
            K_A = shapeA[rankA - 1];
        }
        
        if (transB) {
            N = shapeB[rankB - 2];
            K_B = shapeB[rankB - 1];
        } else {
            N = shapeB[rankB - 1];
            K_B = shapeB[rankB - 2];
        }
        
        // 检查K维度是否匹配
        IT_ASSERT(K_A == K_B, "Inner dimensions do not match for matrix multiplication");
        
        // 保存m, n, k成员变量用于计算
        m = M;
        n = N;
        k = K_A;  // 或K_B，两者相等
        
        // 处理批量维度
        Shape batchDims;
        
        if (rankA > 2 || rankB > 2) {
            // 提取批量维度（去掉最后两个维度）
            Shape batchA(shapeA.begin(), shapeA.end() - 2);
            Shape batchB(shapeB.begin(), shapeB.end() - 2);
            
            // 对批量维度进行广播
            int maxBatchRank = std::max(batchA.size(), batchB.size());
            
            // 调整维度使两个形状具有相同的长度
            batchA.insert(batchA.begin(), maxBatchRank - batchA.size(), 1);
            batchB.insert(batchB.begin(), maxBatchRank - batchB.size(), 1);
            
            // 广播批量维度
            for (int i = 0; i < maxBatchRank; i++) {
                int dimA = batchA[i];
                int dimB = batchB[i];
                
                if (dimA != dimB && dimA != 1 && dimB != 1) {
                    IT_ASSERT(false, "Incompatible batch dimensions for matrix multiplication");
                }
                
                int broadcastDim = std::max(dimA, dimB);
                batchDims.push_back(broadcastDim);
            }
        }
        
        // 构建输出形状：批量维度 + [M, N]
        Shape outputDims = batchDims;
        outputDims.push_back(M);
        outputDims.push_back(N);
        
        return {{outputDims}};
    }

} // namespace infini