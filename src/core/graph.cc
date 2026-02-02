#include "core/graph.h"
#include <algorithm>
#include <numeric>
#include <queue>
#include "operators/matmul.h"
#include "operators/transpose.h"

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
   
   // 获取图的输出tensor
    auto graphOutputs = getOutputs();
    
    bool changed = true;
    while (changed)
    {
        changed = false;
        
        // === 规则1: 去除冗余的Transpose（互逆抵消）===
        for (auto it = ops.begin(); it != ops.end(); ++it)
        {
            auto op = *it;
            
            if (op->getOpType() == OpType::Transpose)
            {
                auto trans2 = std::static_pointer_cast<TransposeObj>(op);
                auto inputTensor = trans2->getInputs(0);
                auto srcOp = inputTensor->getSource();
                
                if (srcOp && srcOp->getOpType() == OpType::Transpose)
                {
                    auto trans1 = std::static_pointer_cast<TransposeObj>(srcOp);
                    auto perm1 = trans1->getPermute();
                    auto perm2 = trans2->getPermute();
                    
                    // 检查两个perm是否互逆：perm1[perm2[i]] == i
                    bool isInverse = true;
                    if (perm1.size() != perm2.size())
                    {
                        isInverse = false;
                    }
                    else
                    {
                        for (size_t i = 0; i < perm1.size(); ++i)
                        {
                            if (perm2[perm1[i]] != (int)i)
                            {
                                isInverse = false;
                                break;
                            }
                        }
                    }
                    
                    if (isInverse)
                    {
                        // 获取原始输入和最终输出
                        auto originalInput = trans1->getInputs(0);
                        auto outputTensor = trans2->getOutput();
                        
                        // 保存output的所有后继
                        auto targets = outputTensor->getTargets();
                        
                        // 将后继的输入从outputTensor改为originalInput
                        for (auto &succ : targets)
                        {
                            succ->replaceInput(outputTensor, originalInput);
                            // 更新tensor的target关系
                            originalInput->addTarget(succ);
                            
                            // 更新算子关系
                            succ->removePredecessors(trans2);
                            trans2->removeSuccessors(succ);
                        }
                        
                        // 更新trans2的输入关系
                        inputTensor->removeTarget(trans2);
                        
                        // 更新trans1的关系
                        originalInput->removeTarget(trans1);
                        inputTensor->setSource(nullptr);
                        
                        // 从图中删除这两个算子和中间tensor
                        removeOperator(trans2);
                        removeOperator(trans1);
                        
                        // 删除中间tensor
                        removeTensor(inputTensor);
                        removeTensor(outputTensor);
                        
                        changed = true;
                        
                        // 由于迭代器可能失效，跳出当前循环
                        break;
                    }
                }
            }
        }
        
        if (changed) continue; // 如果有变化，继续下一轮循环
        
        // === 规则2: MatMul融合Transpose ===
        for (auto it = ops.begin(); it != ops.end(); ++it)
        {
            auto op = *it;
            
            if (op->getOpType() == OpType::MatMul)
            {
                auto matmul = std::static_pointer_cast<MatmulObj>(op);
                bool modifiedMatmul = false;
                
                for (int i = 0; i < 2; ++i)
                {
                    auto input = matmul->getInputs(i);
                    auto srcOp = input->getSource();
                    
                    if (srcOp && srcOp->getOpType() == OpType::Transpose)
                    {
                        auto trans = std::static_pointer_cast<TransposeObj>(srcOp);
                        auto perm = trans->getPermute();
                        int rank = perm.size();
                        
                        // 检查是否为交换最后两维的transpose
                        if (rank >= 2)
                        {
                            bool isLastTwoSwap = true;
                            for (int j = 0; j < rank - 2; ++j)
                            {
                                if (perm[j] != j)
                                {
                                    isLastTwoSwap = false;
                                    break;
                                }
                            }
                            if (isLastTwoSwap && perm[rank-2] == rank-1 && perm[rank-1] == rank-2)
                            {
                                // 修改MatMul属性
                                if (i == 0)
                                {
                                    matmul->setTransA(!matmul->getTransA());
                                }
                                else
                                {
                                    matmul->setTransB(!matmul->getTransB());
                                }
                                
                                // 直接连接到transpose的输入
                                auto realInput = trans->getInputs(0);
                                matmul->replaceInput(input, realInput);
                                
                                // 更新tensor关系
                                realInput->addTarget(matmul);
                                input->removeTarget(matmul);
                                
                                // 更新算子 关系
                                matmul->removePredecessors(trans);
                                trans->removeSuccessors(matmul);
                                
                                // 更新trans的其他关系
                                realInput->removeTarget(trans);
                                input->setSource(nullptr);
                                
                                // 删除transpose算子及其输出tensor
                                removeOperator(trans);
                                removeTensor(input);
                                
                                modifiedMatmul = true;
                                changed = true;
                                
                                // 跳出内层循环
                                break;
                            }
                        }
                    }
                }
                
                // 如果MatMul被修改，可能需要重新计算shape
                if (modifiedMatmul)
                {
                    // 重新计算shape
                    auto newShapes = matmul->inferShape(matmul->getInputs());
                    if (newShapes)
                    {
                        auto outputs = matmul->getOutputs();
                        for (size_t i = 0; i < newShapes->size() && i < outputs.size(); ++i)
                        {
                            outputs[i]->setShape((*newShapes)[i]);
                        }
                    }
                    
                    // 跳出当前循环
                    break;
                }
            }
        }
        
        // 如果在这一轮中有任何变化，设置sorted为false
        if (changed)
        {
            sorted = false;
        }
    }
    
    // 重新拓扑排序
    if (!sorted)
    {
        topo_sort();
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
     IT_ASSERT(topo_sort() == true);
    
    std::unordered_map<int, size_t> tensor_offsets;
    // 记录引用计数：当前还有多少算子需要读取该 Tensor
    std::unordered_map<int, int> ref_counts;
    for (auto &t : tensors) {
        ref_counts[t->getFuid()] = t->getTargets().size();
    }

    // 1. 为图的输入（没有 source 的 Tensor）分配内存
    for (auto &t : tensors) {
        if (!t->getSource()) {
            tensor_offsets[t->getFuid()] = allocator.alloc(t->getBytes());
        }
    }

    // 2. 拓扑序分配中间结果
    auto graph_outputs = this->getOutputs();
    for (auto &op : ops) {
        // 先为输出分配空间
        for (auto &out : op->getOutputs()) {
            tensor_offsets[out->getFuid()] = allocator.alloc(out->getBytes());
        }

        // 使用完输入后，减少引用计数并尝试释放
        for (auto &in : op->getInputs()) {
            int fuid = in->getFuid();
            ref_counts[fuid]--;
            // 如果引用计数归零，且不是图的最终输出，则回收地址空间
            if (ref_counts[fuid] == 0) {
                bool is_output = false;
                for (auto &out_t : graph_outputs) if (out_t->getFuid() == fuid) is_output = true;
                
                if (!is_output) {
                    allocator.free(tensor_offsets[fuid], in->getBytes());
                }
            }
        }
    }

    // 3. 绑定物理地址
    void *base_ptr = allocator.getPtr();
    for (auto &t : tensors) {
        if (tensor_offsets.count(t->getFuid())) {
            auto offset = tensor_offsets[t->getFuid()];
            auto blob = make_ref<BlobObj>(runtime, (char *)base_ptr + offset);
            t->setDataBlob(blob);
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