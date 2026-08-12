#include "core/graph.h"
#include "operators/matmul.h"
#include "operators/transpose.h"
#include <algorithm>
#include <numeric>
#include <queue>
#include <unordered_set>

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
        // Graph outputs cannot be replaced because callers observe their tensor
        // objects. Internal tensors may be removed after their users are rewired.
        std::unordered_set<TensorObj *> graphOutputs;
        for (const auto &tensor : tensors)
            if (tensor->getTargets().empty())
                graphOutputs.insert(tensor.get());

        // Rebuild all bidirectional links after each rewrite. This avoids stale
        // predecessor/successor edges and also preserves duplicate input uses.
        const auto rebuildConnections = [this]()
        {
            for (const auto &tensor : tensors)
            {
                tensor->targets.clear();
                tensor->source.reset();
            }
            for (const auto &op : ops)
            {
                op->predecessors.clear();
                op->successors.clear();
                for (const auto &output : op->outputs)
                    output->source = op;
            }
            for (const auto &op : ops)
            {
                for (const auto &input : op->inputs)
                {
                    input->targets.emplace_back(op);
                    if (auto predecessor = input->source.lock())
                    {
                        predecessor->successors.emplace_back(op);
                        op->predecessors.emplace_back(predecessor);
                    }
                }
            }
        };

        const auto eraseOperator = [this](const Operator &op)
        {
            ops.erase(std::remove(ops.begin(), ops.end(), op), ops.end());
        };
        const auto eraseTensor = [this](const Tensor &tensor)
        {
            tensors.erase(std::remove(tensors.begin(), tensors.end(), tensor),
                          tensors.end());
        };
        const auto areInverse = [](const vector<int> &first,
                                   const vector<int> &second)
        {
            if (first.size() != second.size())
                return false;
            for (size_t i = 0; i < first.size(); ++i)
            {
                if (second[i] < 0 ||
                    second[i] >= static_cast<int>(first.size()) ||
                    first[second[i]] != static_cast<int>(i))
                    return false;
            }
            return true;
        };
        const auto swapsLastTwoAxes = [](const vector<int> &permute)
        {
            if (permute.size() < 2)
                return false;
            for (size_t i = 0; i + 2 < permute.size(); ++i)
                if (permute[i] != static_cast<int>(i))
                    return false;
            const size_t rank = permute.size();
            return permute[rank - 2] == static_cast<int>(rank - 1) &&
                   permute[rank - 1] == static_cast<int>(rank - 2);
        };

        rebuildConnections();
        bool changed = true;
        while (changed)
        {
            changed = false;

            // Rule 1: remove two inverse transposes. The tensor between them
            // must be exclusively consumed by the second transpose. Otherwise
            // removing the first transpose would break its other consumers.
            for (const auto &secondOp : ops)
            {
                if (secondOp->getOpType() != OpType::Transpose)
                    continue;

                const Tensor middle = secondOp->inputs[0];
                const Operator firstOp = middle->source.lock();
                if (!firstOp || firstOp->getOpType() != OpType::Transpose)
                    continue;

                const auto middleTargets = middle->getTargets();
                if (middleTargets.size() != 1 || middleTargets[0] != secondOp)
                    continue;

                const auto first = as<TransposeObj>(firstOp);
                const auto second = as<TransposeObj>(secondOp);
                if (!areInverse(first->getPermute(), second->getPermute()))
                    continue;

                const Tensor result = secondOp->outputs[0];
                if (graphOutputs.count(result.get()) != 0)
                    continue;

                const Tensor original = firstOp->inputs[0];
                for (const auto &consumer : result->getTargets())
                    consumer->replaceInput(result, original);

                eraseOperator(secondOp);
                eraseOperator(firstOp);
                eraseTensor(result);
                eraseTensor(middle);
                rebuildConnections();
                sorted = false;
                changed = true;
                break;
            }
            if (changed)
                continue;

            // Rule 2: fold a last-two-axis transpose into MatMul. The transpose
            // output must be exclusive to this MatMul; a shared tensor must keep
            // its producer and is deliberately left untouched.
            for (const auto &op : ops)
            {
                if (op->getOpType() != OpType::MatMul)
                    continue;

                auto matmul = as<MatmulObj>(op);
                for (size_t inputIndex = 0; inputIndex < op->inputs.size();
                     ++inputIndex)
                {
                    const Tensor transposed = op->inputs[inputIndex];
                    const Operator transposeOp = transposed->source.lock();
                    if (!transposeOp ||
                        transposeOp->getOpType() != OpType::Transpose)
                        continue;

                    const auto targets = transposed->getTargets();
                    if (targets.size() != 1 || targets[0] != op)
                        continue;

                    auto transpose = as<TransposeObj>(transposeOp);
                    if (!swapsLastTwoAxes(transpose->getPermute()))
                        continue;

                    op->inputs[inputIndex] = transposeOp->inputs[0];
                    if (inputIndex == 0)
                        matmul->setTransA(!matmul->getTransA());
                    else
                        matmul->setTransB(!matmul->getTransB());

                    eraseOperator(transposeOp);
                    eraseTensor(transposed);
                    rebuildConnections();
                    sorted = false;
                    changed = true;
                    break;
                }
                if (changed)
                    break;
            }
        }

        IT_ASSERT(checkValid());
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

        std::map<Tensor, size_t> offsets;
        std::map<Tensor, size_t> remainingUses;
        for (const auto &tensor : tensors)
            remainingUses[tensor] = tensor->getTargets().size();

        const auto allocateTensor = [this, &offsets](const Tensor &tensor)
        {
            if (offsets.find(tensor) == offsets.end())
                offsets[tensor] = allocator.alloc(tensor->getBytes());
        };

        // Graph inputs are live before execution starts.
        for (const auto &tensor : tensors)
            if (!tensor->getSource())
                allocateTensor(tensor);

        // Allocate outputs before releasing the current inputs: kernels cannot
        // overwrite an input while they are still producing the output.
        for (const auto &op : ops)
        {
            for (const auto &output : op->getOutputs())
                allocateTensor(output);

            for (const auto &input : op->getInputs())
            {
                auto &uses = remainingUses[input];
                IT_ASSERT(uses > 0);
                --uses;
                if (uses == 0)
                    allocator.free(offsets.at(input), input->getBytes());
            }
        }

        void *base = allocator.getPtr();
        for (const auto &tensor : tensors)
        {
            auto *data = static_cast<uint8_t *>(base) + offsets.at(tensor);
            tensor->setDataBlob(make_ref<BlobObj>(runtime, data));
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
