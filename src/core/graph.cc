#include "core/graph.h"
#include "operators/matmul.h"
#include "operators/transpose.h"
#include <algorithm>
#include <numeric>
#include <queue>

namespace infini
{

    void GraphObj::addOperatorAndConnect(const Operator &op)
    {
        sorted = false;
        ops.push_back(op);
        for (auto &input : op->getInputs())
        {
            if (input)
            {
                input->addTarget(op);
                if (auto pred = input->getSource())
                {
                    pred->addSuccessors(op);
                    op->addPredecessors(pred);
                }
            }
        }
        for (auto &output : op->getOutputs())
        {
            if (output)
            {
                output->setSource(op);
                for (auto &succ : output->getTargets())
                {
                    succ->addPredecessors(op);
                    op->addSuccessors(succ);
                }
            }
        }
    }

    string GraphObj::toString() const
    {
        std::ostringstream oss;
        oss << "Graph Tensors:\n";
        for (const auto &tensor : tensors)
            oss << tensor << "\n";

        oss << "Graph operators:\n";
        for (const auto &op : ops)
        {
            vector<UidBaseType> preds, succs;
            for (auto &o : op->getPredecessors())
                preds.emplace_back(o->getGuid());
            for (auto &o : op->getSuccessors())
                succs.emplace_back(o->getGuid());
            oss << "OP " << op->getGuid();
            oss << ", pred " << vecToString(preds);
            oss << ", succ " << vecToString(succs);
            oss << ", " << op << "\n";
        }
        return oss.str();
    }

    bool GraphObj::topo_sort()
    {
        if (this->sorted)
        {
            return true;
        }
        std::vector<Operator> sorted;
        std::unordered_set<OperatorObj *> flags;
        sorted.reserve(ops.size());
        flags.reserve(ops.size());
        while (sorted.size() < ops.size())
        {
            // Any node is move to sorted in this loop.
            auto modified = false;
            for (auto const &op : ops)
            {
                if (auto const &inputs = op->getInputs();
                    flags.find(op.get()) == flags.end() &&
                    std::all_of(inputs.begin(), inputs.end(),
                                [&flags](auto const &input)
                                {
                                    auto ptr = input->getSource().get();
                                    return !ptr || flags.find(ptr) != flags.end();
                                }))
                {
                    modified = true;
                    sorted.emplace_back(op);
                    flags.insert(op.get());
                }
            }
            if (!modified)
            {
                return false;
            }
        }
        this->ops = std::move(sorted);
        return this->sorted = true;
    }

    void GraphObj::optimize()
    {
        // =================================== 作业 ===================================
        // TODO: 设计一个算法来实现指定的图优化规则
        // 图优化规则如下：
        // 1. 去除冗余的算子（例如，两个相邻的算子都是 transpose 算子，且做的是相反的操作，可以将其全部删除）
        // 2. 合并算子（例如，矩阵乘算子中含有属性transA、transB，如果其输入存在transpose，且对最后两个维度做交换，就可以将transpose融入到矩阵乘算子的属性中去）
        // =================================== 作业 ===================================

        bool changed = true;
        while (changed) {
            changed = false;

            // Rule 1: Remove redundant consecutive transposes
            for (auto it = ops.begin(); it != ops.end(); ) {
                auto op = *it;
                if (op->getOpType() != OpType::Transpose) {
                    ++it;
                    continue;
                }
                auto transpose1 = as<TransposeObj>(op);
                auto output = transpose1->getOutput();
                auto targets = output->getTargets();
                if (targets.size() != 1) {
                    ++it;
                    continue;
                }
                auto nextOp = targets[0];
                if (nextOp->getOpType() != OpType::Transpose) {
                    ++it;
                    continue;
                }
                auto transpose2 = as<TransposeObj>(nextOp);
                const auto &perm1 = transpose1->getPermute();
                const auto &perm2 = transpose2->getPermute();
                // Check if perm1 and perm2 are inverses
                bool areInverses = true;
                for (size_t i = 0; i < perm1.size(); ++i) {
                    if (perm2[perm1[i]] != (int)i) {
                        areInverses = false;
                        break;
                    }
                }
                if (!areInverses) {
                    ++it;
                    continue;
                }
                // Remove both transposes: connect input of transpose1 to consumers of transpose2
                auto input = transpose1->getInputs(0);
                auto output2 = transpose2->getOutput();

                // Replace output2 with input in all consumers of output2
                auto consumers = output2->getTargets();
                for (auto &consumer : consumers) {
                    consumer->replaceInput(output2, input);
                    input->addTarget(consumer);
                    // Update predecessor/successor: transpose2 is removed, so consumer loses it as predecessor
                    consumer->removePredecessors(transpose2);
                    // If input has a source, it becomes a new predecessor of consumer
                    if (auto inputSource = input->getSource()) {
                        inputSource->addSuccessors(consumer);
                        consumer->addPredecessors(inputSource);
                    }
                }
                input->removeTarget(transpose1);

                // Clean up the graph connections for the removed operators
                transpose1->removeSuccessors(transpose2);
                transpose2->removePredecessors(transpose1);

                // Remove tensors
                output->setSource(nullptr);
                output->removeTarget(transpose2);
                output2->setSource(nullptr);
                for (auto &t : output2->getTargets())
                    output2->removeTarget(t);
                removeTensor(output);
                removeTensor(output2);

                // Remove both ops
                it = ops.erase(it);
                for (auto it2 = ops.begin(); it2 != ops.end(); ++it2) {
                    if (*it2 == nextOp) {
                        ops.erase(it2);
                        break;
                    }
                }
                changed = true;
                break; // Restart iteration after modification
            }
            if (changed)
                continue;

            // Rule 2: Fuse transpose into matmul
            for (auto it = ops.begin(); it != ops.end(); ) {
                auto op = *it;
                if (op->getOpType() != OpType::Transpose) {
                    ++it;
                    continue;
                }
                auto transpose = as<TransposeObj>(op);
                auto output = transpose->getOutput();
                auto targets = output->getTargets();
                if (targets.size() != 1) {
                    ++it;
                    continue;
                }
                auto consumer = targets[0];
                if (consumer->getOpType() != OpType::MatMul) {
                    ++it;
                    continue;
                }
                const auto &perm = transpose->getPermute();
                int rank = perm.size();
                // Check if transpose only swaps the last two dimensions
                bool swapsLastTwo = true;
                for (int i = 0; i < rank - 2; ++i) {
                    if (perm[i] != i) {
                        swapsLastTwo = false;
                        break;
                    }
                }
                if (!swapsLastTwo || perm[rank - 2] != rank - 1 || perm[rank - 1] != rank - 2) {
                    ++it;
                    continue;
                }
                // Fuse into matmul
                auto matmul = as<MatmulObj>(consumer);
                auto input = transpose->getInputs(0);
                if (output == matmul->getInputs(0)) {
                    matmul->setTransA(!matmul->getTransA());
                } else if (output == matmul->getInputs(1)) {
                    matmul->setTransB(!matmul->getTransB());
                }
                // Replace output with input in matmul
                matmul->replaceInput(output, input);
                input->removeTarget(transpose);
                input->addTarget(matmul);

                // Update predecessor/successor: transpose is removed, so matmul loses it as predecessor
                matmul->removePredecessors(transpose);
                transpose->removeSuccessors(matmul);
                // If input has a source, it becomes a new predecessor of matmul
                if (auto inputSource = input->getSource()) {
                    inputSource->addSuccessors(matmul);
                    matmul->addPredecessors(inputSource);
                }

                // Remove transpose and output tensor
                output->setSource(nullptr);
                for (auto &t : output->getTargets())
                    output->removeTarget(t);
                removeTensor(output);
                it = ops.erase(it);
                changed = true;
                break;
            }
        }
    }

    Tensor GraphObj::getTensor(int fuid) const
    {
        for (auto tensor : tensors)
        {
            if (tensor->getFuid() == fuid)
            {
                return tensor;
            }
        }
        return nullptr;
    }

    void GraphObj::shape_infer()
    {
        for (auto &op : ops)
        {
            auto ans = op->inferShape();
            IT_ASSERT(ans.has_value());
            auto oldOutputs = op->getOutputs();
            IT_ASSERT(ans.value().size() == oldOutputs.size());
            // replace the old outputshape and size with new one
            for (int i = 0; i < (int)ans.value().size(); ++i)
            {
                auto newShape = ans.value()[i];
                auto oldShape = oldOutputs[i]->getDims();
                auto fuid = oldOutputs[i]->getFuid();
                if (newShape != oldShape)
                {
                    auto tensor = this->getTensor(fuid);
                    tensor->setShape(newShape);
                }
            }
        }
    }

    void GraphObj::dataMalloc()
    {
        // topological sorting first
        IT_ASSERT(topo_sort() == true);

        // =================================== 作业 ===================================
        // TODO：利用 allocator 给计算图分配内存
        // HINT: 获取分配好的内存指针后，可以调用 tensor 的 setDataBlob 函数给 tensor 绑定内存
        // =================================== 作业 ===================================

        // Track tensor liveness: for each tensor, find the index of its last consumer
        std::unordered_map<UidBaseType, int> lastConsumerIdx;
        std::unordered_map<UidBaseType, int> consumerCount;
        for (auto &tensor : tensors) {
            consumerCount[tensor->getGuid()] = tensor->getTargets().size();
            lastConsumerIdx[tensor->getGuid()] = -1;
        }

        // Find the index of each operator in topological order
        std::unordered_map<UidBaseType, int> opIdx;
        for (int i = 0; i < (int)ops.size(); ++i) {
            opIdx[ops[i]->getGuid()] = i;
        }

        // For each tensor, find the last consumer index
        for (auto &tensor : tensors) {
            for (auto &target : tensor->getTargets()) {
                int idx = opIdx[target->getGuid()];
                lastConsumerIdx[tensor->getGuid()] = std::max(lastConsumerIdx[tensor->getGuid()], idx);
            }
            // If tensor has no consumers (graph output), keep it alive
            if (tensor->getTargets().empty()) {
                if (auto src = tensor->getSource()) {
                    lastConsumerIdx[tensor->getGuid()] = opIdx[src->getGuid()];
                }
            }
        }

        // Allocate memory for each tensor, freeing when no longer needed
        std::unordered_map<UidBaseType, size_t> tensorOffsets;

        // First, allocate graph input tensors (tensors without a source)
        for (auto &tensor : tensors) {
            if (!tensor->getSource() && tensor->getTargets().size() > 0) {
                size_t offset = allocator.alloc(tensor->getBytes());
                tensorOffsets[tensor->getGuid()] = offset;
            }
        }

        for (int i = 0; i < (int)ops.size(); ++i) {
            auto &op = ops[i];
            // Allocate output tensors
            for (auto &output : op->getOutputs()) {
                size_t offset = allocator.alloc(output->getBytes());
                tensorOffsets[output->getGuid()] = offset;
            }
            // Free input tensors that are no longer needed
            for (auto &input : op->getInputs()) {
                if (input) {
                    int remaining = --consumerCount[input->getGuid()];
                    if (remaining == 0 && lastConsumerIdx[input->getGuid()] == i) {
                        allocator.free(tensorOffsets[input->getGuid()], input->getBytes());
                    }
                }
            }
        }

        // Get the actual memory pointer and assign Blobs to tensors
        void *basePtr = allocator.getPtr();
        for (auto &tensor : tensors) {
            if (tensorOffsets.count(tensor->getGuid())) {
                auto blob = make_ref<BlobObj>(runtime, (char *)basePtr + tensorOffsets[tensor->getGuid()]);
                tensor->setDataBlob(blob);
            }
        }

        allocator.info();
    }

    Tensor GraphObj::addTensor(Shape dim, DataType dtype)
    {
        return tensors.emplace_back(make_ref<TensorObj>(dim, dtype, runtime));
    }

    Tensor GraphObj::addTensor(const Tensor &tensor)
    {
        IT_ASSERT(tensor->getRuntime() == runtime,
                  std::string("Tensor runtime mismatch: cannot add a tenosr in ") +
                      tensor->getRuntime()->toString() + " to " +
                      runtime->toString());
        tensors.emplace_back(tensor);
        return tensor;
    }

    TensorVec GraphObj::addTensor(const TensorVec &tensors)
    {
        for (auto &t : tensors)
            addTensor(t);
        return tensors;
    }

    // tensor's "source" and "target" must be in "ops".
    // tensor has no "source" and no "target" must not exist.
    // "inputs" or "outputs" of operators must be in "tensors"
    // "predecessors" and "successors" of an operator of "ops" must be in "ops".
    bool GraphObj::checkValid() const
    {
        for (auto tensor : tensors)
        {
            IT_ASSERT(!(tensor->getTargets().size() == 0 &&
                        nullptr == tensor->getSource()));
            for (auto op : tensor->getTargets())
            {
                IT_ASSERT(std::find(ops.begin(), ops.end(), op) != ops.end());
            }
            auto op = tensor->getSource();
            IT_ASSERT(!(op && std::find(ops.begin(), ops.end(), op) == ops.end()));
        }
        for (auto op : ops)
        {
            for (auto tensor : op->getInputs())
            {
                IT_ASSERT(std::find(tensors.begin(), tensors.end(), tensor) !=
                          tensors.end());
            }
            for (auto tensor : op->getOutputs())
            {
                IT_ASSERT(std::find(tensors.begin(), tensors.end(), tensor) !=
                          tensors.end());
            }
            for (auto pre : op->getPredecessors())
            {
                IT_ASSERT(std::find(ops.begin(), ops.end(), pre) != ops.end());
            }
            for (auto suc : op->getSuccessors())
            {
                IT_ASSERT(std::find(ops.begin(), ops.end(), suc) != ops.end());
            }
        }
        std::set<UidBaseType> s;
        // check whether two tensors with the same FUID exist
        for (auto tensor : tensors)
        {
            int cnt = s.count(tensor->getFuid());
            IT_ASSERT(cnt == 0, std::to_string(tensor->getFuid()));
            s.insert(tensor->getFuid());
        }
        return true;
    }

} // namespace infini