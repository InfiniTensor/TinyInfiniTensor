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

        // 辅助lambda：检查transpose是否只交换最后两个维度
        auto isSwapLastTwo = [](const vector<int> &perm) -> bool {
            int rank = perm.size();
            if (rank < 2) return false;
            for (int i = 0; i < rank - 2; ++i) {
                if (perm[i] != i) return false;
            }
            return perm[rank - 2] == rank - 1 && perm[rank - 1] == rank - 2;
        };

        // 辅助lambda：检查两个permute是否互为逆操作
        auto isInversePermute = [](const vector<int> &perm1, const vector<int> &perm2) -> bool {
            if (perm1.size() != perm2.size()) return false;
            for (size_t i = 0; i < perm1.size(); ++i) {
                if (perm2[perm1[i]] != (int)i) return false;
            }
            return true;
        };

        // 辅助lambda：在ops中查找operator
        auto findInOps = [this](const Operator &target) -> bool {
            return std::find(ops.begin(), ops.end(), target) != ops.end();
        };

        // 辅助lambda：从所有其他op中清理对指定op的引用
        auto cleanupOpReferences = [this](const Operator &opToRemove) {
            for (auto &otherOp : ops) {
                if (otherOp != opToRemove) {
                    otherOp->removePredecessors(opToRemove);
                    otherOp->removeSuccessors(opToRemove);
                }
            }
        };

        bool changed = true;
        while (changed)
        {
            changed = false;
            
            // 规则1: 去除冗余的transpose (两个连续transpose且互为逆操作)
            for (size_t idx = 0; idx < ops.size() && !changed; ++idx)
            {
                auto op = ops[idx];  // 复制，不是引用
                if (op->getOpType() != OpType::Transpose)
                    continue;
                    
                auto transposeOp = as<TransposeObj>(op);
                auto middleTensor = op->getInputs(0);
                auto source = middleTensor->getSource();

                if (!source || !findInOps(source) || source->getOpType() != OpType::Transpose)
                    continue;
                
                auto prevTranspose = as<TransposeObj>(source);
                auto perm1 = prevTranspose->getPermute();
                auto perm2 = transposeOp->getPermute();

                if (!isInversePermute(perm1, perm2))
                    continue;

                // 两个transpose互为逆操作，可以消除
                auto originalInput = prevTranspose->getInputs(0);
                auto finalOutput = transposeOp->getOutput();

                // 找出使用finalOutput的所有算子（直接遍历ops）
                for (auto &succOp : ops)
                {
                    if (succOp == op || succOp == source) continue;
                    
                    bool needsUpdate = false;
                    for (auto &in : succOp->getInputs())
                    {
                        if (in == finalOutput)
                        {
                            needsUpdate = true;
                            break;
                        }
                    }
                    
                    if (needsUpdate)
                    {
                        succOp->replaceInput(finalOutput, originalInput);
                        originalInput.get()->addTarget(succOp);
                    }
                }
                
                // 清理连接
                originalInput.get()->removeTarget(source);

                // 清理其他op对这两个op的引用
                cleanupOpReferences(source);
                cleanupOpReferences(op);

                // 删除
                removeTensor(middleTensor);
                removeTensor(finalOutput);
                removeOperator(source);
                removeOperator(op);

                changed = true;
            }

            if (changed)
                continue;

            // 规则2: 将transpose融入matmul
            for (size_t idx = 0; idx < ops.size() && !changed; ++idx)
            {
                auto op = ops[idx];
                if (op->getOpType() != OpType::MatMul)
                    continue;

                auto matmulOp = as<MatmulObj>(op);

                // 检查输入A
                auto inputA = matmulOp->getInputs(0);
                auto sourceA = inputA->getSource();
                if (sourceA && findInOps(sourceA) && sourceA->getOpType() == OpType::Transpose)
                {
                    auto transposeA = as<TransposeObj>(sourceA);
                    auto permA = transposeA->getPermute();

                    // 计算使用inputA的op数量
                    int useCount = 0;
                    for (auto &checkOp : ops)
                    {
                        for (auto &in : checkOp->getInputs())
                        {
                            if (in == inputA) useCount++;
                        }
                    }

                    if (isSwapLastTwo(permA) && useCount == 1)
                    {
                        auto originalInput = transposeA->getInputs(0);
                        matmulOp->replaceInput(inputA, originalInput);
                        originalInput.get()->addTarget(matmulOp);
                        originalInput.get()->removeTarget(sourceA);
                        matmulOp->setTransA(!matmulOp->getTransA());

                        // 清理其他op对transposeA的引用
                        cleanupOpReferences(sourceA);

                        removeTensor(inputA);
                        removeOperator(sourceA);

                        changed = true;
                        continue;
                    }
                }

                // 检查输入B
                auto inputB = matmulOp->getInputs(1);
                auto sourceB = inputB->getSource();
                if (sourceB && findInOps(sourceB) && sourceB->getOpType() == OpType::Transpose)
                {
                    auto transposeB = as<TransposeObj>(sourceB);
                    auto permB = transposeB->getPermute();

                    // 计算使用inputB的op数量
                    int useCount = 0;
                    for (auto &checkOp : ops)
                    {
                        for (auto &in : checkOp->getInputs())
                        {
                            if (in == inputB) useCount++;
                        }
                    }

                    if (isSwapLastTwo(permB) && useCount == 1)
                    {
                        auto originalInput = transposeB->getInputs(0);
                        matmulOp->replaceInput(inputB, originalInput);
                        originalInput.get()->addTarget(matmulOp);
                        originalInput.get()->removeTarget(sourceB);
                        matmulOp->setTransB(!matmulOp->getTransB());

                        // 清理其他op对transposeB的引用
                        cleanupOpReferences(sourceB);

                        removeTensor(inputB);
                        removeOperator(sourceB);

                        changed = true;
                        continue;
                    }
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
        
        // Track tensor lifetime: when a tensor is last used (by which operator index)
        std::unordered_map<TensorObj*, int> tensorLastUse;
        std::unordered_map<TensorObj*, size_t> tensorAddress;
        
        // Initialize: all tensors are used at least once initially (for outputs without targets)
        for (auto &tensor : tensors)
        {
            tensorLastUse[tensor.get()] = -1;
        }
        
        // Allocate memory for input tensors (tensors without source) first
        for (auto &tensor : tensors)
        {
            if (!tensor->getSource())
            {
                size_t offset = allocator.alloc(tensor->getBytes());
                tensorAddress[tensor.get()] = offset;
            }
        }
        
        // Calculate last use for each tensor based on the operators
        for (size_t i = 0; i < ops.size(); ++i)
        {
            auto &op = ops[i];
            
            // Check inputs - update their last use time
            for (auto &input : op->getInputs())
            {
                if (input)
                {
                    tensorLastUse[input.get()] = i;
                }
            }
        }
        
        // For output tensors that have no targets, they should live until the end
        for (auto &tensor : tensors)
        {
            if (tensor->getTargets().size() == 0 && tensor->getSource())
            {
                // This is a graph output, it should live until the end
                tensorLastUse[tensor.get()] = ops.size();
            }
        }
        
        // Process each operator in topological order
        for (size_t i = 0; i < ops.size(); ++i)
        {
            auto &op = ops[i];
            
            // Allocate memory for outputs
            for (auto &output : op->getOutputs())
            {
                if (output && tensorAddress.find(output.get()) == tensorAddress.end())
                {
                    size_t offset = allocator.alloc(output->getBytes());
                    tensorAddress[output.get()] = offset;
                }
            }
            
            // Free inputs that are no longer needed after this operator
            for (auto &input : op->getInputs())
            {
                if (input && tensorLastUse[input.get()] == (int)i)
                {
                    // This is the last use of this tensor
                    if (tensorAddress.find(input.get()) != tensorAddress.end())
                    {
                        allocator.free(tensorAddress[input.get()], input->getBytes());
                    }
                }
            }
        }
        
        // Get the actual memory pointer from allocator
        void *basePtr = allocator.getPtr();
        
        // Bind memory to each tensor
        for (auto &tensor : tensors)
        {
            if (tensorAddress.find(tensor.get()) != tensorAddress.end())
            {
                size_t offset = tensorAddress[tensor.get()];
                void *tensorPtr = reinterpret_cast<char*>(basePtr) + offset;
                auto blob = make_ref<BlobObj>(runtime, tensorPtr);
                tensor->setDataBlob(blob);
            }
        }
        // =================================== 作业 ===================================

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