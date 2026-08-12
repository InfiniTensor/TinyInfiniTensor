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
        const Shape shapeA = inputs[0]->getDims();
        const Shape shapeB = inputs[1]->getDims();
        IT_ASSERT(shapeA.size() >= 2 && shapeB.size() >= 2);

        const size_t rankA = shapeA.size();
        const size_t rankB = shapeB.size();
        m = transA ? shapeA[rankA - 1] : shapeA[rankA - 2];
        k = transA ? shapeA[rankA - 2] : shapeA[rankA - 1];
        const int kB = transB ? shapeB[rankB - 1] : shapeB[rankB - 2];
        n = transB ? shapeB[rankB - 2] : shapeB[rankB - 1];
        IT_ASSERT(k == kB);

        const Shape batchA(shapeA.begin(), shapeA.end() - 2);
        const Shape batchB(shapeB.begin(), shapeB.end() - 2);
        Shape output = infer_broadcast(batchA, batchB);
        output.push_back(m);
        output.push_back(n);
        return {{output}};
    }

} // namespace infini
