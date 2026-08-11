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
        if (inputs.size() != 2)
            return std::nullopt;

        const Shape aDims = inputs[0]->getDims();
        const Shape bDims = inputs[1]->getDims();
        if (aDims.size() < 2 || bDims.size() < 2)
            return std::nullopt;

        const size_t aRank = aDims.size();
        const size_t bRank = bDims.size();
        const int aRows = transA ? aDims[aRank - 1] : aDims[aRank - 2];
        const int aCols = transA ? aDims[aRank - 2] : aDims[aRank - 1];
        const int bRows = transB ? bDims[bRank - 1] : bDims[bRank - 2];
        const int bCols = transB ? bDims[bRank - 2] : bDims[bRank - 1];
        if (aCols != bRows)
            return std::nullopt;

        Shape aBatch(aDims.begin(), aDims.end() - 2);
        Shape bBatch(bDims.begin(), bDims.end() - 2);
        Shape output = infer_broadcast(aBatch, bBatch);
        output.push_back(aRows);
        output.push_back(bCols);

        m = aRows;
        n = bCols;
        k = aCols;
        return {{output}};
    }

} // namespace infini
