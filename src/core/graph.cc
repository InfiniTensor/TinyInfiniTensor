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
        while (changed)
        {
            changed = false;

            // ---------- 规则 1：去除冗余的 transpose（两个相邻、perm 相同的 transpose 互为逆操作，全部删除） ----------
            std::vector<Operator> opsCopy = ops;
            for (auto &op1 : opsCopy)
            {
                if (op1->getOpType() != OpType::Transpose)
                    continue;
                auto tp1 = as<TransposeObj>(op1);
                for (auto &op2 : op1->getSuccessors())
                {
                    if (op2->getOpType() != OpType::Transpose)
                        continue;
                    auto tp2 = as<TransposeObj>(op2);
                    if (tp1->getPermute() != tp2->getPermute())
                        continue;
                    // op1: input -> mid ; op2: mid -> out，两者相互抵消
                    auto input = op1->getInputs(0);
                    auto mid = op1->getOutput();
                    auto out = op2->getOutput();
                    // 把 out 的所有下游算子（target）的输入替换为 input
                    auto users = out->getTargets();
                    for (auto &user : users)
                    {
                        user->replaceInput(out, input);
                        user->removePredecessors(op2);
                        input->addTarget(user);
                        out->removeTarget(user);
                    }
                    // 从图中删除 op1、op2 及其中间 tensor
                    removeOperator(op1);
                    removeOperator(op2);
                    input->removeTarget(op1);
                    mid->setSource(nullptr);
                    mid->removeTarget(op2);
                    out->setSource(nullptr);
                    removeTensor(mid);
                    removeTensor(out);
                    changed = true;
                    break;
                }
            }

            // ---------- 规则 2：把「仅交换最后两维」的 transpose 融入 matmul 的 transA/transB ----------
            opsCopy = ops;
            for (auto &op : opsCopy)
            {
                if (op->getOpType() != OpType::MatMul)
                    continue;
                auto matmul = as<MatmulObj>(op);
                for (int idx = 0; idx < 2; ++idx)
                {
                    auto input = matmul->getInputs(idx);
                    auto transOp = input->getSource();
                    if (!transOp || transOp->getOpType() != OpType::Transpose)
                        continue;
                    auto tp = as<TransposeObj>(transOp);
                    auto perm = tp->getPermute();
                    auto rank = input->getRank();
                    // 检查 perm 是否只交换最后两个维度（其余维度不变）
                    bool isLastTwoSwap = (rank >= 2 && perm.size() == rank);
                    for (size_t d = 0; d < rank && isLastTwoSwap; ++d)
                    {
                        if (d < rank - 2)
                        {
                            if (perm[d] != (int)d)
                                isLastTwoSwap = false;
                        }
                        else
                        {
                            size_t expect = (d == rank - 2) ? (rank - 1)
                                                            : (rank - 2);
                            if ((size_t)perm[d] != expect)
                                isLastTwoSwap = false;
                        }
                    }
                    if (!isLastTwoSwap)
                        continue;
                    // 把 transpose 融合进 matmul 的属性
                    if (idx == 0)
                        matmul->setTransA(!matmul->getTransA());
                    else
                        matmul->setTransB(!matmul->getTransB());
                    // 用 transpose 的输入替换 matmul 的输入
                    auto src = tp->getInputs(0);
                    matmul->replaceInput(input, src);
                    matmul->removePredecessors(transOp);
                    input->removeTarget(matmul);
                    input->setSource(nullptr);
                    src->removeTarget(transOp);
                    src->addTarget(matmul);
                    // 删除 transpose 算子及其中间 tensor
                    removeOperator(transOp);
                    removeTensor(input);
                    changed = true;
                    break;
                }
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
        // 第一遍：为每个 tensor 计算偏移（此时 allocator 只记账，尚未真正分配内存）
        size_t numTensors = tensors.size();
        std::vector<size_t> offsets(numTensors, 0);
        for (size_t i = 0; i < numTensors; ++i)
        {
            if (tensors[i]->size() == 0)
                continue;
            offsets[i] = allocator.alloc(tensors[i]->getBytes());
        }
        // 所有偏移确定后，一次性申请 peak 大小的内存
        void *base = allocator.getPtr();
        // 第二遍：为每个 tensor 绑定数据块
        for (size_t i = 0; i < numTensors; ++i)
        {
            if (tensors[i]->size() == 0)
                continue;
            auto blob = make_ref<BlobObj>(runtime, (char *)base + offsets[i]);
            tensors[i]->setDataBlob(blob);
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