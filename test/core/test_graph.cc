#include "core/graph.h"
#include "core/kernel.h"
#include "core/runtime.h"
#include "operators/matmul.h"
#include "operators/transpose.h"
#include "operators/unary.h"

#include "test.h"

namespace infini
{
    TEST(Graph, Optimize)
    {
        Runtime runtime = NativeCpuRuntimeObj::getInstance();
        Graph g = make_ref<GraphObj>(runtime);
        Tensor i1 = g->addTensor({2, 3, 4, 5}, DataType::UInt32);
        Tensor i2 = g->addTensor({2, 3, 4, 5}, DataType::UInt32);
        Tensor t1 = g->addTensor({2, 3, 5, 4}, DataType::UInt32);
        Tensor t2 = g->addTensor({2, 3, 4, 5}, DataType::UInt32);
        Tensor t3 = g->addTensor({2, 3, 5, 4}, DataType::UInt32);
        Tensor o = g->addTensor({2, 3, 4, 4}, DataType::UInt32);
        g->addOpWithOutputs<TransposeObj>(i1, t1, Shape{0, 1, 3, 2});
        g->addOpWithOutputs<TransposeObj>(t1, t2, Shape{0, 1, 3, 2});
        g->addOpWithOutputs<TransposeObj>(i2, t3, Shape{0, 1, 3, 2});
        g->addOpWithOutputs<MatmulObj>(t2, t3, o);
        // 优化前
        g->print();
        g->optimize();
        // 优化后
        g->print();
        EXPECT_EQ(g->getOperators().size(), 1);
        EXPECT_EQ(g->getTensors().size(), 3);
        EXPECT_EQ(g->getOperators()[0]->getOpType().underlying(), 7);
        auto op = as<MatmulObj>(g->getOperators()[0]);
        EXPECT_EQ(op->getInputs(0)->getGuid(), 2);
        EXPECT_EQ(op->getInputs(1)->getGuid(), 3);
        EXPECT_EQ(op->getOutputs()[0], o);
        EXPECT_EQ(op->getTransA(), false);
        EXPECT_EQ(op->getTransB(), true);
    }

    TEST(Graph, DoNotRemoveInverseTransposesWhenIntermediateIsShared)
    {
        Runtime runtime = NativeCpuRuntimeObj::getInstance();
        Graph g = make_ref<GraphObj>(runtime);
        Tensor input = g->addTensor({2, 3}, DataType::Float32);
        Tensor middle = g->addTensor({3, 2}, DataType::Float32);
        Tensor restored = g->addTensor({2, 3}, DataType::Float32);
        Tensor sharedOutput = g->addTensor({3, 2}, DataType::Float32);
        Tensor restoredOutput = g->addTensor({2, 3}, DataType::Float32);

        auto first = g->addOpWithOutputs<TransposeObj>(input, middle,
                                                        Shape{1, 0});
        auto second = g->addOpWithOutputs<TransposeObj>(middle, restored,
                                                         Shape{1, 0});
        g->addOpWithOutputs<ClipObj>(middle, sharedOutput, std::nullopt,
                                     std::nullopt);
        g->addOpWithOutputs<ClipObj>(restored, restoredOutput, std::nullopt,
                                     std::nullopt);

        g->optimize();

        EXPECT_EQ(g->getOperators().size(), 4);
        EXPECT_EQ(g->getTensors().size(), 5);
        EXPECT_EQ(middle->getSource(), first);
        EXPECT_EQ(restored->getSource(), second);
        EXPECT_EQ(middle->getTargets().size(), 2);
        EXPECT_TRUE(g->checkValid());
    }

    TEST(Graph, DoNotFoldTransposeIntoMatmulWhenOutputIsShared)
    {
        Runtime runtime = NativeCpuRuntimeObj::getInstance();
        Graph g = make_ref<GraphObj>(runtime);
        Tensor input = g->addTensor({2, 3}, DataType::Float32);
        Tensor transposed = g->addTensor({3, 2}, DataType::Float32);
        Tensor rhs = g->addTensor({2, 4}, DataType::Float32);
        Tensor matmulOutput = g->addTensor({3, 4}, DataType::Float32);
        Tensor sharedOutput = g->addTensor({3, 2}, DataType::Float32);

        auto transpose = g->addOpWithOutputs<TransposeObj>(input, transposed,
                                                            Shape{1, 0});
        auto matmul = g->addOpWithOutputs<MatmulObj>(transposed, rhs,
                                                     matmulOutput);
        g->addOpWithOutputs<ClipObj>(transposed, sharedOutput, std::nullopt,
                                     std::nullopt);

        g->optimize();

        EXPECT_EQ(g->getOperators().size(), 3);
        EXPECT_EQ(g->getTensors().size(), 5);
        EXPECT_EQ(transposed->getSource(), transpose);
        EXPECT_EQ(transposed->getTargets().size(), 2);
        EXPECT_EQ(matmul->getInputs(0), transposed);
        EXPECT_FALSE(matmul->getTransA());
        EXPECT_TRUE(g->checkValid());
    }
}
