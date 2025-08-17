#include "core/graph.h"
#include "core/blob.h"
#include "core/ref.h"
#include "core/runtime.h"
#include "operators/transpose.h"
#include "operators/matmul.h"
#include <algorithm>
#include <numeric>
#include <queue>
#include <type_traits>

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

    inline bool isTranspose(const OperatorObj& op) {
        return op.getOpType() == OpType::Transpose;
    }
    inline bool isMatmul(const OperatorObj& op) {
        return op.getOpType() == OpType::MatMul;
    }

	// ====== 辅助：置换运算 ======
	inline bool isIdentityPerm(const std::vector<int>& p) {
		for (int i = 0; i < (int)p.size(); ++i) if (p[i] != i) return false;
		return true;
	}
	inline std::vector<int> composePerm(const std::vector<int>& p2, const std::vector<int>& p1) {
		// 先做 p1，再做 p2：结果 p(i) = p2[p1[i]]
		assert(p1.size() == p2.size());
		std::vector<int> r(p1.size());
		for (int i = 0; i < (int)p1.size(); ++i) r[i] = p2[p1[i]];
		return r;
	}
	inline bool isSwapLastTwo(const std::vector<int>& p) {
		int n = (int)p.size();
		if (n < 2) return false;
		for (int i = 0; i < n - 2; ++i) if (p[i] != i) return false;
		return p[n - 2] == n - 1 && p[n - 1] == n - 2;
	}

    // ====== 辅助：安全连接/去重 ======
    template<typename T>
    static void uniq(std::vector<T>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }

    void GraphObj::replaceInputTensor(const Operator &op, const Tensor &oldT, const Tensor &newT) {
        // 1) 替换 op.inputs 里的指针
        // op is Ref<OperatorObj>
        op->replaceInput(oldT, newT);
        // 2) 维护边：oldT.targets 删除 op，新T.targets 添加 op
        oldT->removeTarget(op);
        newT->addTarget(op);
    }

    void GraphObj::rewirePredToSucc(const Operator &pred, const Operator &succ) {
        pred->addSuccessors(succ);
        succ->addPredecessors(pred);
        // remove duplicates in weak-ref lists by converting to vector<Ref>
        auto psucc = pred->getSuccessors();
        auto spre = succ->getPredecessors();
        uniq(psucc);
        uniq(spre);
        // reassign deduped lists (hack via clone): not necessary because add/remove manage lists
    }

    bool GraphObj::hasSingleUse(const Tensor &t) const {
        return t->getTargets().size() == 1;
    }

    void GraphObj::removeOperator(Operator op) {
        // 1) remove this op from predecessors' successors
        for (auto pre : op->getPredecessors()) {
            pre->removeSuccessors(op);
        }
        // 2) remove this op from successors' predecessors
        for (auto suc : op->getSuccessors()) {
            suc->removePredecessors(op);
        }
        // 3) clean up inputs' target lists
        for (auto in : op->getInputs()) {
            if (in) in->removeTarget(op);
        }
        // 4) clean up outputs' source
        for (auto out : op->getOutputs()) {
            if (out) {
                if (out->getSource() && out->getSource() == op)
                    out->setSource(nullptr);
            }
        }
        // 5) finally remove from ops vector
        auto it = std::find(ops.begin(), ops.end(), op);
        if (it != ops.end()) ops.erase(it);
    }

    void GraphObj::removeTensor(Tensor tensor) {
        // 1) remove tensor from producer's outputs
        if (auto prod = tensor->getSource()) {
            // OperatorObj's outputs is accessible since GraphObj is friend
            auto &outs = prod->outputs;
            for (auto &o : outs) {
                if (o == tensor) o = nullptr;
            }
        }
        // 2) remove tensor from consumers' inputs
        for (auto consumer : tensor->getTargets()) {
            consumer->replaceInput(tensor, nullptr);
            // also remove predecessor link from consumer to producer if any
            // handled elsewhere when operators are removed
        }
        // 3) finally remove from tensors vector
        auto it = std::find(tensors.begin(), tensors.end(), tensor);
        if (it != tensors.end()) tensors.erase(it);
    }

	// ====== 规则 1：合并/消除连续 Transpose ======
    bool GraphObj::fuseConsecutiveTransposes() {
        bool changed = false;
        auto &opsRef = this->ops;
        for (size_t i = 0; i < opsRef.size();) {
            auto op = opsRef[i];
            if (!isTranspose(*op)) { ++i; continue; }

            auto t1_out = op->getOutputs().front();
            if (!hasSingleUse(t1_out)) { ++i; continue; }

            auto succ = t1_out->getTargets().front();
            if (!isTranspose(*succ)) { ++i; continue; }

            auto T1 = std::static_pointer_cast<TransposeObj>(op);
            auto T2 = std::static_pointer_cast<TransposeObj>(succ);

            auto perm = composePerm(T2->getPermute(), T1->getPermute());
            if (isIdentityPerm(perm)) {
                auto inT  = op->getInputs().front();
                auto outT = succ->getOutputs().front();

                auto succs = outT->getTargets();
                for (auto &s : succs) {
                    replaceInputTensor(s, outT, inT);
                    if (auto pred = inT->getSource()) rewirePredToSucc(pred, s);
                }
                removeOperator(succ);
                removeOperator(op);
                if (hasSingleUse(t1_out)) removeTensor(t1_out);
                changed = true;
            } 
        }
        return changed;
    }

    // ====== 辅助：删除无用张量（DCE） ======
    bool GraphObj::deadCodeEliminate() {
        bool changed = false;
        // remove tensors that have no source and no targets
        for (auto it = tensors.begin(); it != tensors.end();) {
            auto t = *it;
            if (t->getSource() == nullptr && t->getTargets().empty()) {
                it = tensors.erase(it);
                changed = true;
            } else {
                ++it;
            }
        }
        return changed;
    }

	// ====== 规则 2：把 last-2 swap 的 Transpose 融入 Matmul ======
    bool GraphObj::foldTransposeIntoMatmul() {
        bool changed = false;
        for (size_t i = 0; i < ops.size(); ++i) {
            auto op = ops[i];
            if (!isMatmul(*op)) continue;

            auto mm = std::static_pointer_cast<MatmulObj>(op);
            // A 输入
            {
                auto A  = op->getInputs()[0];
                auto ts = A->getSource();
                if (ts && isTranspose(*ts)) {
                    auto T = std::static_pointer_cast<TransposeObj>(ts);
                    if (isSwapLastTwo(T->getPermute()) && hasSingleUse(A)) {
                        mm->setTransA(!mm->getTransA()); 
						auto Ain = ts->getInputs().front();
						replaceInputTensor(op, A, Ain);
						if (auto pred = Ain->getSource()) rewirePredToSucc(pred, op);
						op->removePredecessors(ts);
						removeOperator(ts);
						if (hasSingleUse(A)) removeTensor(A);
						changed = true; 
                    }
                }
            }
            // B 输入
            {
                auto B  = op->getInputs()[1];
                auto ts = B->getSource();
                if (ts && isTranspose(*ts)) {
                    auto T = std::static_pointer_cast<TransposeObj>(ts);
                    if (isSwapLastTwo(T->getPermute()) && hasSingleUse(B)) {
                        mm->setTransB(!mm->getTransB());
						auto Bin = ts->getInputs().front();
						replaceInputTensor(op, B, Bin);
						if (auto pred = Bin->getSource()) rewirePredToSucc(pred, op);
						op->removePredecessors(ts);
						removeOperator(ts);
						if (hasSingleUse(B)) removeTensor(B);
						changed = true;
                    }
                }
            }
        }
        return changed;
    }

    void GraphObj::optimize()
    {
        // =================================== 作业 ===================================
        // TODO: 设计一个算法来实现指定的图优化规则
        // 图优化规则如下：
        // 1. 去除冗余的算子（例如，两个相邻的算子都是 transpose 算子，且做的是相反的操作，可以将其全部删除）
        // 2. 合并算子（例如，矩阵乘算子中含有属性transA、transB，如果其输入存在transpose，且对最后两个维度做交换，就可以将transpose融入到矩阵乘算子的属性中去）
        // =================================== 作业 ===================================
		bool changed;
		do {
			changed  = false;
			changed |= fuseConsecutiveTransposes();
			changed |= foldTransposeIntoMatmul();
			// 这时可以跑一次 DCE：删除无用张量/算子（无用户/无产生者）
			changed |= deadCodeEliminate();
		} while (changed);

        // After optimization, compact tensor list to only tensors referenced by ops
        {
            std::vector<Tensor> newTensors;
            newTensors.reserve(tensors.size());
            std::unordered_set<TensorObj *> seen;
            for (const auto &op : ops) {
                for (const auto &t : op->getInputs()) {
                    if (t && seen.insert(t.get()).second) newTensors.push_back(t);
                }
                for (const auto &t : op->getOutputs()) {
                    if (t && seen.insert(t.get()).second) newTensors.push_back(t);
                }
            }
            // also preserve graph inputs (tensors with no source but used by nothing yet)
            for (const auto &t : tensors) {
                if (t && t->getSource() == nullptr && seen.insert(t.get()).second) newTensors.push_back(t);
            }
            tensors = std::move(newTensors);
        }

        std::cout << "Optimize complete!\n\n";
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
		std::unordered_map<std::shared_ptr<infini::TensorObj>, size_t> tensorToOffset;
        for(auto tensor : tensors)
        {
            tensorToOffset[tensor] = allocator.alloc(tensor->getBytes());
        }
        for(auto tensor : tensors)
        {
            tensor->setDataBlob(make_ref<BlobObj>
                (
                    tensor->runtime,
                    static_cast<uint8_t *>(allocator.getPtr()) +
                        tensorToOffset[tensor] 
                )
            );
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