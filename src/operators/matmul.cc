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
        IT_ASSERT(inputs.size() == 2);
        const Shape a = inputs[0]->getDims();
        const Shape b = inputs[1]->getDims();
        IT_ASSERT(!a.empty() && !b.empty());

        const bool aVector = a.size() == 1;
        const bool bVector = b.size() == 1;
        IT_ASSERT(!(aVector && transA), "Cannot transpose a rank-1 MatMul input");
        IT_ASSERT(!(bVector && transB), "Cannot transpose a rank-1 MatMul input");

        const int aM = aVector ? 1
                               : (transA ? a.back() : a[a.size() - 2]);
        const int aK = aVector ? a.back()
                               : (transA ? a[a.size() - 2] : a.back());
        const int bK = bVector ? b.front()
                               : (transB ? b.back() : b[b.size() - 2]);
        const int bN = bVector ? 1
                               : (transB ? b[b.size() - 2] : b.back());
        IT_ASSERT(aK == bK, "MatMul reduction dimensions do not match");

        Shape aBatch;
        Shape bBatch;
        if (!aVector)
            aBatch.assign(a.begin(), a.end() - 2);
        if (!bVector)
            bBatch.assign(b.begin(), b.end() - 2);

        Shape output = infer_broadcast(aBatch, bBatch);
        if (!aVector)
            output.push_back(aM);
        if (!bVector)
            output.push_back(bN);

        m = aM;
        n = bN;
        k = aK;
        return {{output}};
    }

} // namespace infini
