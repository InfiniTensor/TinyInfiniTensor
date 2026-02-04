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
        std::unordered_set<OperatorObj *> toDelete;
        std::shared_ptr<OperatorObj> emptyPtr;

        for(auto &op: ops){
            if(toDelete.find(op.get()) != toDelete.end()){
                continue;
            }
        	OpType opType = op->getOpType();
            //std::cout<<".....................  .....................OP start................  ...................\n";
            //op->print();
            //std::cout<<"......................  ....................Op end.................  ....................\n";
        	if(opType == OpType::Concat){            //case1:Concat
        		if(op->numInputs() == 1){
                    toDelete.insert(op.get());
                    for(auto &succ: op->getSuccessors()){
                        reconstruct(op, emptyPtr, succ);
                    }
        		}
        	}
        	else if(opType == OpType::Transpose){    //case2:Transpose
        	    TransposeObj* transOp = dynamic_cast<TransposeObj*>(op.get());
                //std::cout<<"......2....OP is Transpose........"<<std::endl;
        		Tensor input = op->getInputs(0);
        		for(auto &succ: op->getSuccessors()){
        			if(succ->getOpType() == OpType::Transpose){  //case2.1:Transpose-->Transpose
        				TransposeObj* transSucc = dynamic_cast<TransposeObj*>(succ.get());
        				//std::cout<<".......2.1...successor is Transpose op.......\n";
        				//transSucc->print();
        				bool cancelOut = false;
        				if(transOp && transSucc){
        				    cancelOut = transposeOpsCancel(transOp->getPermute(), transSucc->getPermute());
        				}
        				//std::cout<<"......2.1...successor is Transpose :they cancel? "<<cancelOut<<std::endl;
        				if(cancelOut){
                            toDelete.insert(succ.get());
                            removeTensor(succ->getOutput());
        					for(auto &succ_succ: succ->getSuccessors()){
        					    reconstruct(op, succ, succ_succ);
        					}
        					if(op->getSuccessors().size() == 0){
                                toDelete.insert(op.get());
                                removeTensor(op->getOutput());
                                if(input) {input->removeTarget(op);}
                                for(auto &pred: op->getPredecessors())
                                    pred->removeSuccessors(op);
                            }
        				}
        			}
        			else if(succ->getOpType() == OpType::MatMul){  //case2.2:Transpose-->MatMul
        			    bool ok = transOpCanIntegrateToMatmul(transOp->getPermute());
        			    //std::cout<<"------2.2---successor is Matmul op, can integrate? "<<ok<<std::endl;
        			    if(ok){
        			        MatmulObj* matmulSucc = dynamic_cast<MatmulObj*>(succ.get());
                            if (matmulSucc){
                                if(succ->getInputs(0)->getGuid() == op->getOutput()->getGuid())
                                    matmulSucc->setTransA(!(matmulSucc->getTransA()));
                                else
                                    matmulSucc->setTransB(!(matmulSucc->getTransB()));
                            }
                            reconstruct(op, emptyPtr, succ);
                            if(op->getSuccessors().size() == 0){
                                toDelete.insert(op.get());
                                removeTensor(op->getOutput());
                                if(input) {input->removeTarget(op);}
                                for(auto &pred: op->getPredecessors())
                                    pred->removeSuccessors(op);
                            }
        			    }
        			}
        		}
        	}
        }
        //delete redundant operators
        //std::cout<<" --------ooo--------- before optimize "<<ops.size()<<std::endl;
        for(int i = 0; i < (int)ops.size();){
            if(toDelete.find(ops[i].get()) != toDelete.end())
                ops.erase(ops.begin() + i);
            else
                i++;
        }
        /*
        std::cout<<" --------ooo--------- after optimize "<<ops.size()<<std::endl;
        sorted = false;
        topo_sort();
        for(auto &op: ops){
            op->print();
        }**/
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
        std::unordered_map<int, size_t> tensorOffset;
        for(auto &tensor: tensors){
            if(!tensor->getSource())
                tensorOffset.insert({tensor->getFuid(), allocator.alloc(tensor->getBytes())});
        }

        std::unordered_set<int> graphOutputsFuid;
        for(auto &output: this->getOutputs()){
            graphOutputsFuid.insert(output->getFuid());
        }
        for(auto &op: ops){
            for(auto &output: op->getOutputs()){
                tensorOffset.insert({output->getFuid(), allocator.alloc(output->getBytes())});
            }
            for(auto input: op->getInputs()){
                if(input->getTargets().size() == 0){
                    int fuid = input->getFuid();
                    if(graphOutputsFuid.find(fuid) == graphOutputsFuid.end()){
                        allocator.free(tensorOffset[fuid], input->getBytes());
                    }
                }
            }
        }
        void *pointer = allocator.getPtr();
        for(auto &tensor: tensors){
            int fuid = tensor->getFuid();
            if(tensorOffset.count(fuid)){
                size_t offset = tensorOffset[fuid];
                auto blob = make_ref<BlobObj>(runtime, pointer + offset);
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