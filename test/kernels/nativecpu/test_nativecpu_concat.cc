#include "core/graph.h"
#include "core/runtime.h"
#include "operators/concat.h"

#include "test.h"

namespace infini {

TEST(Concat, NativeCpu) {
    Runtime runtime = NativeCpuRuntimeObj::getInstance();
    Graph g = make_ref<GraphObj>(runtime);

    auto t1 = g->addTensor({2, 2, 3, 1}, DataType::Float32);
    auto t2 = g->addTensor({2, 2, 1, 1}, DataType::Float32);
    auto t3 = g->addTensor({2, 2, 2, 1}, DataType::Float32);
    auto op = g->addOp<ConcatObj>(TensorVec{t1, t2, t3}, nullptr, 2);
    g->dataMalloc();
    printf("完成分配内存\n");
    t1->setData(IncrementalGenerator());
    printf("1\n");
    t2->setData(OneGenerator());
    printf("2\n");
    t3->setData(OneGenerator());
    printf("完成数据分配\n");
    runtime->run(g);
    EXPECT_TRUE(op->getOutput()->equalData(
        vector<float>{0, 1, 2, 1, 1, 1, 3, 4,  5,  1, 1, 1,
                      6, 7, 8, 1, 1, 1, 9, 10, 11, 1, 1, 1}));
}

} // namespace infini
