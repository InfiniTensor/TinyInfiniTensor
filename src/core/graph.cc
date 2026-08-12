#include "core/graph.h"
#include <algorithm>
#include <numeric>
#include <queue>
#include "operators/transpose.h"
#include "operators/matmul.h"
#include <unordered_set>
#include <unordered_map>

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

    bool transposeOpsCancel(vector<int> a, vector<int> b){
    	if(a.size() != b.size())
    		return false;
    	for(int i = 0; i < (int)a.size(); i++){
    		if(b[a[i]] != i)
    			return false;
    	}
    	return true;
    }

    bool transOpCanIntegrateToMatmul(vector<int> perm){
        int size = perm.size();
        for(int i = 0; i < size - 2; i++){
            if(perm[i] != i)
                return false;
        }
        if(perm[size - 2] != size - 1 || perm[size - 1] != size - 2)
            return false;
        else
            return true;
    }

    void GraphObj::reconstruct(Operator &op1, Operator &op2, Operator &op3){
        Tensor input = op1->getInputs(0);
        if(input) {input->addTarget(op3);}
        if(op2 == nullptr){
            op3->replaceInput(op1->getOutput(), input);
            op1->removeSuccessors(op3);
            op3->removePredecessors(op1);
            op1->getOutput()->removeTarget(op3);
        }
        else{
            op3->replaceInput(op2->getOutput(), input);
            op3->removePredecessors(op2);
            op1->removeSuccessors(op2);
            op1->getOutput()->removeTarget(op2);
        }
        for(auto &pred: op1->getPredecessors()){
            op3->addPredecessors(pred);
            pred->addSuccessors(op3);
        }
    }

void GraphObj::optimize()
{
        // =================================== 作业 ===================================
        // TODO: 设计一个算法来实现指定的图优化规则
        // 图优化规则如下：
        // 1. 去除冗余的算子（例如，两个相邻的算子都是 transpose 算子，且做的是相反的操作，可以将其全部删除）
        // 2. 合并算子（例如，矩阵乘算子中含有属性transA、transB，如果其输入存在transpose，且对最后两个维度做交换，就可以将transpose融入到矩阵乘算子的属性中去）
        // =================================== 作业 ===================================
    std::unordered_set<OperatorObj *> toDelete;    //待删除的算子
    std::shared_ptr<OperatorObj> emptyPtr;         //有的情况下重构计算图时需要
    bool modified = true;
    while(modified){
        modified = false;    
        for(auto &op: ops){
            if(toDelete.find(op.get()) != toDelete.end()){  //如果遍历到之前发现的待删除算子，略过
                continue;
            }
            OpType opType = op->getOpType();
            if(opType == OpType::Transpose){           
                TransposeObj* transOp = dynamic_cast<TransposeObj*>(op.get());               
                Tensor input = op->getInputs(0);
                for(auto &succ: op->getSuccessors()){
                    if(succ->getOpType() == OpType::Transpose){  //优化情况1 去除冗余transpose算子:当两个相邻算子都是transpose且相反操作
                        TransposeObj* transSucc = dynamic_cast<TransposeObj*>(succ.get());
                        bool cancelOut = false;                 //判断两个相邻transpose算子是否相反的操作，在transposeOpsCancel函数中进行
                        if(transOp && transSucc){
                            cancelOut = transposeOpsCancel(transOp->getPermute(), transSucc->getPermute());
                        }                       
                        if(cancelOut){
                            toDelete.insert(succ.get());
                            removeTensor(succ->getOutput());
                            for(auto &succ_succ: succ->getSuccessors()){
                                reconstruct(op, succ, succ_succ);
                            }
                            if(op->getSuccessors().size() == 0){    //如果第1个transpose只有一个后继算子(即第2个transpose),那么可以删除第1个transpose
                                toDelete.insert(op.get());
                                //删除第1个transpose时需要进行以下重构
                                removeTensor(op->getOutput());
                                if(input) {input->removeTarget(op);}
                                for(auto &pred: op->getPredecessors())
                                    pred->removeSuccessors(op);
                            }
                            modified = true;
                        }
                    }
                    else if(succ->getOpType() == OpType::MatMul){    //优化情况2 合并transpose与MatMul:当MatMul算子中含有属性transA、transB，且transpose对最后两个维度做交换
                        bool ok = transOpCanIntegrateToMatmul(transOp->getPermute());  //判断能否合并
                        if(ok){                                      //即使能够合并，也不一定就能删除transpose，除非transpose只有matMul唯一一个后继结点
                            MatmulObj* matmulSucc = dynamic_cast<MatmulObj*>(succ.get());
                            if (matmulSucc){
                                if(succ->getInputs(0)->getGuid() == op->getOutput()->getGuid())
                                    matmulSucc->setTransA(!(matmulSucc->getTransA()));
                                else
                                    matmulSucc->setTransB(!(matmulSucc->getTransB()));
                            }
                            reconstruct(op, emptyPtr, succ);        //合并transpose与matMul时需要进行重构：将transpose的输入作为matMul的输入    
                            if(op->getSuccessors().size() == 0){    //如果transpose只有一个后继算子(即matMul)那么可以删除transpose。 size()==0是因为前面一步重构时已删去了两算子间的边
                                toDelete.insert(op.get());          
                                removeTensor(op->getOutput());
                                if(input) {input->removeTarget(op);}
                                for(auto &pred: op->getPredecessors())
                                    pred->removeSuccessors(op);
                            }
                            modified = true;
                        }
                    }
                }
            }
        }
    }
    //删除之前遍历计算图时发现的冗余算子
    for(int i = 0; i < (int)ops.size();){
        if(toDelete.find(ops[i].get()) != toDelete.end())
            ops.erase(ops.begin() + i);
        else
            i++;
    }
    this->sorted = false;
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
        std::unordered_map<int, size_t> tensorOffset;  //tensor在内存中的偏移量。 tensor id作为key,偏移量作为value
        std::unordered_map<int, int> tensorRefNum;    //tensor被引用次数，即被多少个算子使用。tensor id作为key,被引用次数作为value
        //记录每个张量的被引用次数
        for(auto &tensor: tensors){
            tensorRefNum[tensor->getFuid()] = static_cast<int>(tensor->getTargets().size());
        }
        //为input分配内存
        for(auto &g_input : getInputs()){
            tensorOffset[g_input->getFuid()] = allocator.alloc(g_input->getBytes());  //if(!tensor->getSource())
        }
        //遍历算子
        for(auto &op: ops){
            for(auto &output: op->getOutputs()){
                int id = output->getFuid();
                if(tensorOffset.find(id) == tensorOffset.end())   //确保不会重复分配
                    tensorOffset[id] = allocator.alloc(output->getBytes());
            }
            for(auto &input: op->getInputs()){
                int id = input->getFuid();
                if(tensorRefNum.find(id) != tensorRefNum.end()){
                    tensorRefNum[id]--;
                    if(tensorRefNum[id] == 0){              //如果一个张量不再被使用((被引用次数是0)，可以释放其内存
                        auto it = tensorOffset.find(id);    //释放前找到它在内存中的地址（偏移量）
                        if(it != tensorOffset.end()){
                            allocator.free(tensorOffset[id], input->getBytes());
                            //tensorOffset.erase(it);
                        }
                        tensorRefNum.erase(id);
                    }
                }
            }
        }
        void *memPtr = allocator.getPtr();
        for(auto &tensor: tensors){
            auto it = tensorOffset.find(tensor->getFuid());
            IT_ASSERT(it != tensorOffset.end());
            void *tensorPtr = static_cast<void *>(static_cast<char *>(memPtr) + it->second);
            tensor->setDataBlob(make_ref<BlobObj>(runtime, tensorPtr));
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