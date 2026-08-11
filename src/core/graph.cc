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
        IT_ASSERT(topo_sort());

        std::unordered_set<OperatorObj *> removedOps;
        std::unordered_set<TensorObj *> removedTensors;

        auto permutationsCancel = [](const vector<int> &first,
                                     const vector<int> &second)
        {
            if (first.size() != second.size())
                return false;
            for (size_t axis = 0; axis < first.size(); ++axis)
            {
                const int intermediate = second[axis];
                if (intermediate < 0 ||
                    static_cast<size_t>(intermediate) >= first.size() ||
                    first[intermediate] != static_cast<int>(axis))
                    return false;
            }
            return true;
        };

        // Remove adjacent transpose pairs whose composed permutation is the
        // identity. Restrict the rewrite to internal tensors so graph outputs keep
        // their object identity.
        for (const auto &op : ops)
        {
            auto first = as<TransposeObj>(op);
            if (!first || removedOps.count(first.get()))
                continue;

            const Tensor firstOutput = first->getOutput();
            const OpVec firstTargets = firstOutput->getTargets();
            if (firstTargets.size() != 1)
                continue;

            auto second = as<TransposeObj>(firstTargets[0]);
            if (!second || removedOps.count(second.get()) ||
                second->getInputs(0) != firstOutput)
                continue;

            const Tensor secondOutput = second->getOutput();
            const OpVec consumers = secondOutput->getTargets();
            if (consumers.empty() ||
                !permutationsCancel(first->getPermute(), second->getPermute()))
                continue;

            const Tensor replacement = first->getInputs(0);
            for (const auto &consumer : consumers)
                consumer->replaceInput(secondOutput, replacement);

            removedOps.insert(first.get());
            removedOps.insert(second.get());
            removedTensors.insert(firstOutput.get());
            removedTensors.insert(secondOutput.get());
        }

        auto swapsLastTwoAxes = [](const vector<int> &permute)
        {
            const size_t rank = permute.size();
            if (rank < 2)
                return false;
            for (size_t axis = 0; axis + 2 < rank; ++axis)
                if (permute[axis] != static_cast<int>(axis))
                    return false;
            return permute[rank - 2] == static_cast<int>(rank - 1) &&
                   permute[rank - 1] == static_cast<int>(rank - 2);
        };

        // Fold a single-use last-two-axis transpose into each MatMul input.
        for (const auto &op : ops)
        {
            auto matmul = as<MatmulObj>(op);
            if (!matmul || removedOps.count(matmul.get()))
                continue;

            for (size_t inputIndex = 0; inputIndex < 2; ++inputIndex)
            {
                const Tensor input = matmul->getInputs(inputIndex);
                auto transpose = as<TransposeObj>(input->getSource());
                if (!transpose || removedOps.count(transpose.get()) ||
                    !swapsLastTwoAxes(transpose->getPermute()))
                    continue;

                const OpVec consumers = input->getTargets();
                if (consumers.size() != 1 || consumers[0] != matmul)
                    continue;

                matmul->replaceInput(input, transpose->getInputs(0));
                if (inputIndex == 0)
                    matmul->setTransA(!matmul->getTransA());
                else
                    matmul->setTransB(!matmul->getTransB());

                removedOps.insert(transpose.get());
                removedTensors.insert(input.get());
            }
        }

        ops.erase(std::remove_if(ops.begin(), ops.end(), [&](const Operator &op)
                                 { return removedOps.count(op.get()) != 0; }),
                  ops.end());
        tensors.erase(
            std::remove_if(tensors.begin(), tensors.end(), [&](const Tensor &tensor)
                           { return removedTensors.count(tensor.get()) != 0; }),
            tensors.end());

        // Rebuild all bidirectional relationships from the retained operators.
        for (const auto &tensor : tensors)
        {
            tensor->targets.clear();
            tensor->source.reset();
        }
        for (const auto &op : ops)
        {
            op->predecessors.clear();
            op->successors.clear();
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
            for (const auto &output : op->outputs)
                output->source = op;
        }

        sorted = false;
        IT_ASSERT(topo_sort());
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
        // topological sorting first
        IT_ASSERT(topo_sort() == true);

        std::unordered_map<TensorObj *, size_t> offsets;
        std::unordered_map<TensorObj *, size_t> remainingUses;
        for (const auto &tensor : tensors)
            remainingUses.emplace(tensor.get(), tensor->getTargets().size());

        auto allocateTensor = [&](const Tensor &tensor)
        {
            if (offsets.find(tensor.get()) == offsets.end())
                offsets.emplace(tensor.get(), allocator.alloc(tensor->getBytes()));
        };

        for (const auto &op : ops)
        {
            for (const auto &input : op->getInputs())
                allocateTensor(input);
            for (const auto &output : op->getOutputs())
                allocateTensor(output);

            for (const auto &input : op->getInputs())
            {
                auto &uses = remainingUses.at(input.get());
                IT_ASSERT(uses > 0);
                if (--uses == 0)
                    allocator.free(offsets.at(input.get()), input->getBytes());
            }
        }

        auto *base = static_cast<uint8_t *>(allocator.getPtr());
        for (const auto &tensor : tensors)
        {
            auto it = offsets.find(tensor.get());
            IT_ASSERT(it != offsets.end());
            tensor->setDataBlob(
                make_ref<BlobObj>(runtime, static_cast<void *>(base + it->second)));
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
