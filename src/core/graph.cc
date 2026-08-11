#include "core/graph.h"
#include <algorithm>
#include <numeric>
#include <queue>
#include <unordered_set>
#include "operators/transpose.h"
#include "operators/matmul.h"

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
    // permB 是否为 permA 的逆排列，判断两个排列是否互为逆操作
    static bool isInversePermute(const vector<int> &permA, const vector<int> &permB)
    {
        if (permA.size() != permB.size())
            return false;
        for (size_t i = 0; i < permB.size(); ++i)
        {
            if (permA[permB[i]] !=  static_cast<int>(i))
                return false;
        }
        return true;
    }
    // 判断排列是否仅交换最后两个维度，其他维度保持原位
    static bool swapsLastTwoDims(const vector<int> &permute,size_t rank){
        if (rank<2 || permute.size()!=rank)
            return false;
        for(size_t i=0;i+2<rank;++i){
            if(permute[i]!=static_cast<int>(i)){
                return false;
            }
        }
        //交换最后两维
        return permute[rank-2]==static_cast<int>(rank-1) && permute[rank-1]==static_cast<int>(rank-2);
    }
    void GraphObj::optimize()
    {
        // =================================== 作业 ===================================
        // TODO: 设计一个算法来实现指定的图优化规则
        // 图优化规则如下：
        // 1. 去除冗余的算子（例如，两个相邻的算子都是 transpose 算子，且做的是相反的操作，可以将其全部删除）
        // 2. 合并算子（例如，矩阵乘算子中含有属性transA、transB，如果其输入存在transpose，且对最后两个维度做交换，就可以将transpose融入到矩阵乘算子的属性中去）
        // =================================== 作业 ===================================
        std::unordered_set<UidBaseType> deadOps;  // 待删除算子的 GUID
        std::unordered_set<UidBaseType> deadTensors;  // 待删除张量的 GUID

        // 规则一：去除冗余的算子
        for(size_t i=0;i<ops.size();++i){
            const Operator op=ops[i];
            // 跳过已标记删除的算子或非 Transpose 算子
            if(deadOps.count(op->getGuid())>0||op->getOpType()!=OpType::Transpose){
                continue;
            }
            const auto first =as<TransposeObj>(op);// first 的输出张量
            const Tensor mid=first->getOutput();
            const OpVec midConsumers=mid->getTargets();// 所有消费 mid 的下游算子

            //mid 的消费者必须恰好为 1。如果 mid 被多个算子使用，删除 first 会让其他消费者失去输入
            if(midConsumers.size()!=1){
                continue;
            }
            const Operator consumer=midConsumers[0];
            //检查改消费者是否为Transpose算子且未被标记删除
            if(deadOps.count(consumer->getGuid())||consumer->getOpType()!=OpType::Transpose)
                continue;
            
            const auto second=as<TransposeObj>(consumer);
            // 检查 first 和 second 的排列是否互为逆操作
            if(!isInversePermute(first->getPermute(),second->getPermute()))
                continue;
            //互为逆操作
            const Tensor src=first->getInputs()[0];// first 的输入张量
            const Tensor dst=second->getOutputs()[0];// second 的输出张量
            const OpVec dstConsumers =dst->getTargets();// dst 的下游算子

            //如果 dst 没有消费者（即它是整个计算图的输出）
            if(dstConsumers.empty())
                continue;
            
            // ---- 改写连接 ----
           // 1. 让所有原本使用 dst 的消费者改为使用 src,断开与second前驱关系
           for(const auto &next:dstConsumers){
                next->replaceInput(dst, src);
                next->removePredecessors(second);
           }
           //2. 前驱要接到 src 真正的生产者，而不是即将被删除的 first
           if (const Operator producer =src->getSource()){
                producer->removeSuccessors(first);
                for(const auto &next:dstConsumers){
                    producer->addSuccessors(next);
                    next->addPredecessors(producer);
                }
           }
           //3. src 不再流向 first，改为直接流向这些消费者
            src->removeTarget(first);
            for (const auto &next : dstConsumers)
                src->addTarget(next);
            // ---- 标记删除 ----
            deadOps.insert(first->getGuid());
            deadOps.insert(second->getGuid());
            deadTensors.insert(mid->getGuid());
            deadTensors.insert(dst->getGuid());
       }
       // 规则二:将交换最后两维的 Transpose 折叠进 MatMul
       for(size_t i=0;i<ops.size();++i){
            const Operator op = ops[i];
            // 只处理未被标记的 MatMul
            if (deadOps.count(op->getGuid()) || op->getOpType() != OpType::MatMul)
                continue;

            const auto matmul =as<MatmulObj>(op);
            // 检查两个输入张量（索引 0 对应 A，索引 1 对应 B）
            for(int idx=0;idx<2;++idx){
                const Tensor operand=matmul->getInputs()[idx];
                const Operator producer=operand->getSource();
                // 如果 operand 不是由 Transpose 产生，或该 Transpose 已被标记删除，跳过
                if(!producer||deadOps.count(producer->getGuid())||producer->getOpType()!=OpType::Transpose)
                    continue;
                //operand 必须只被这一个 MatMul 消费(即消费者数量为 1）。如果还有其他算子使用 operand，删除这个 Transpose 会影响它们，因此不能进行优化
                if(operand->getTargets().size()!=1)
                    continue;
                const auto trans = as<TransposeObj>(producer);
                // 检查排列是否只交换最后两维
                if (!swapsLastTwoDims(trans->getPermute(), operand->getRank()))
                    continue;
                // 满足折叠条件，开始改写
                const Tensor transInput = trans->getInputs(0); 
                //1.将 MatMul 的输入从 operand 替换为 transInput
                matmul->replaceInput(operand, transInput);
                matmul->removePredecessors(trans);
                //2.更新 transInput 的生产者（如果存在）与 MatMul 的关系
                if(const Operator grandProducer=transInput->getSource()){
                    grandProducer->removeSuccessors(trans); 
                    grandProducer->addSuccessors(matmul);
                    matmul->addPredecessors(grandProducer);
                }
                //3.更新 transInput 的目标列表：移除 trans，添加 matmul
                transInput->removeTarget(trans);
                transInput->addTarget(matmul);
                //4.翻转对应的转置标志
                if (idx == 0)
                    matmul->setTransA(!matmul->getTransA());
                else
                    matmul->setTransB(!matmul->getTransB());
                //5. 标记删除 Transpose 及其输出张量 operand
                deadOps.insert(trans->getGuid());
                deadTensors.insert(operand->getGuid());
            }
       }
       // 统一全部删除已被标记的算子和张量
        // 从 ops 中删除所有 deadOps 中的算子
        ops.erase(std::remove_if(ops.begin(), ops.end(),
                                  [&](const Operator &op)
                                  { return deadOps.count(op->getGuid()) > 0; }),
                  ops.end());
        // 从 tensors 中删除所有 deadTensors 中的张量
        tensors.erase(std::remove_if(tensors.begin(), tensors.end(),
                                     [&](const Tensor &tensor)
                                     { return deadTensors.count(tensor->getGuid()) > 0; }),
                      tensors.end());
        // 图结构已改变，拓扑序失效
        sorted = false;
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
        // 第一步：为每个张量模拟分配，记录它在整块内存中的偏移量。
        // 此时 allocator 还没有真正申请内存，因此必须先完成全部 alloc 调用
        vector<size_t> offsets;
        offsets.reserve(tensors.size());

        for(auto &tensor:tensors){
            size_t offset=allocator.alloc(tensor->getBytes());
            offsets.emplace_back(offset);
        }

        // 第二步：真正申请内存
        auto basePtr=static_cast<uint8_t *>(allocator.getPtr());

        // 第三步：为每个张量绑定内存
        for(size_t i=0;i<tensors.size();++i){
            tensors[i]->setDataBlob(make_ref<BlobObj>(runtime, basePtr + offsets[i]));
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