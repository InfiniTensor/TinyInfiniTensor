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
        auto rebuildConnections = [this]() {
            for (auto &tensor : tensors) {
                tensor->targets.clear();
                tensor->source.reset();
            }
            for (auto &op : ops) {
                op->predecessors.clear();
                op->successors.clear();
            }
            for (auto &op : ops) {
                for (auto &input : op->inputs)
                    input->addTarget(op);
                for (auto &output : op->outputs)
                    output->setSource(op);
            }
            for (auto &op : ops) {
                for (auto &input : op->inputs) {
                    if (auto predecessor = input->getSource()) {
                        predecessor->addSuccessors(op);
                        op->addPredecessors(predecessor);
                    }
                }
            }
        };

        auto eraseOperator = [this](const Operator &target) {
            ops.erase(std::remove(ops.begin(), ops.end(), target), ops.end());
        };
        auto eraseTensor = [this](const Tensor &target) {
            tensors.erase(std::remove(tensors.begin(), tensors.end(), target),
                          tensors.end());
        };

        // Cancel adjacent transpose pairs whose composed permutation is identity.
        bool changed = true;
        while (changed) {
            changed = false;
            rebuildConnections();
            for (const auto &candidate : ops) {
                auto second = as<TransposeObj>(candidate);
                if (!second)
                    continue;
                const Tensor intermediate = second->getInputs(0);
                auto first = as<TransposeObj>(intermediate->getSource());
                if (!first || intermediate->getTargets().size() != 1)
                    continue;

                const auto firstPerm = first->getPermute();
                const auto secondPerm = second->getPermute();
                if (firstPerm.size() != secondPerm.size())
                    continue;
                bool identity = true;
                for (size_t i = 0; i < firstPerm.size(); ++i) {
                    if (firstPerm[secondPerm[i]] != static_cast<int>(i)) {
                        identity = false;
                        break;
                    }
                }
                if (!identity)
                    continue;

                const Tensor original = first->getInputs(0);
                const Tensor secondOutput = second->getOutput();
                for (auto &op : ops) {
                    if (op != first && op != second)
                        op->replaceInput(secondOutput, original);
                }
                eraseOperator(first);
                eraseOperator(second);
                eraseTensor(intermediate);
                eraseTensor(secondOutput);
                changed = true;
                break;
            }
        }

        // Fold a last-two-axes transpose used only by MatMul into transA/transB.
        changed = true;
        while (changed) {
            changed = false;
            rebuildConnections();
            for (const auto &candidate : ops) {
                auto matmul = as<MatmulObj>(candidate);
                if (!matmul)
                    continue;
                for (size_t inputId = 0; inputId < 2; ++inputId) {
                    const Tensor transposed = matmul->getInputs(inputId);
                    auto transpose = as<TransposeObj>(transposed->getSource());
                    if (!transpose || transposed->getTargets().size() != 1)
                        continue;

                    const auto perm = transpose->getPermute();
                    const size_t rank = perm.size();
                    if (rank < 2)
                        continue;
                    bool swapsLastTwo = true;
                    for (size_t i = 0; i + 2 < rank; ++i)
                        swapsLastTwo = swapsLastTwo &&
                                           perm[i] == static_cast<int>(i);
                    swapsLastTwo = swapsLastTwo &&
                                       perm[rank - 2] == static_cast<int>(rank - 1) &&
                                       perm[rank - 1] == static_cast<int>(rank - 2);
                    if (!swapsLastTwo)
                        continue;

                    if (inputId == 0)
                        matmul->setTransA(!matmul->getTransA());
                    else
                        matmul->setTransB(!matmul->getTransB());
                    matmul->replaceInput(transposed, transpose->getInputs(0));
                    eraseOperator(transpose);
                    eraseTensor(transposed);
                    changed = true;
                    break;
                }
                if (changed)
                    break;
            }
        }

        rebuildConnections();
        sorted = false;
        IT_ASSERT(topo_sort());
        shape_infer();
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
            remainingUses[tensor.get()] = tensor->getTargets().size();

        auto allocateTensor = [&](const Tensor &tensor) {
            if (offsets.find(tensor.get()) == offsets.end())
                offsets.emplace(tensor.get(), allocator.alloc(tensor->getBytes()));
        };

        // Graph inputs must exist before the first operator is executed.
        for (const auto &tensor : tensors) {
            if (!tensor->getSource())
                allocateTensor(tensor);
        }

        for (const auto &op : ops) {
            // Do not alias an output with one of the current operator's inputs.
            for (const auto &output : op->getOutputs())
                allocateTensor(output);

            for (const auto &input : op->getInputs()) {
                auto &uses = remainingUses.at(input.get());
                IT_ASSERT(uses > 0);
                --uses;
                if (uses == 0 && !input->getTargets().empty()) {
                    const auto offset = offsets.at(input.get());
                    allocator.free(offset, input->getBytes());
                }
            }
        }

        unsigned char *base = static_cast<unsigned char *>(allocator.getPtr());
        for (const auto &tensor : tensors) {
            const auto it = offsets.find(tensor.get());
            IT_ASSERT(it != offsets.end(), "Tensor was not assigned memory");
            tensor->setDataBlob(make_ref<BlobObj>(runtime, base + it->second));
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
