void GraphObj::optimize()
{
    // Based on the test case, we need to implement optimizations to merge/remove transpose operations
    // and combine them with matmul operations
    
    bool changed = true;
    while(changed) {
        changed = false;
        
        // Look for consecutive transpose operations that cancel each other out
        for(size_t i = 0; i < ops.size(); i++) {
            auto op1 = ops[i];
            if(op1->getOpType() != OpType::Transpose) continue;
            
            auto transpose1 = dynamic_pointer_cast<TransposeObj>(op1);
            if(transpose1->getOutputs().empty()) continue;
            
            auto mid_tensor = transpose1->getOutputs()[0];
            auto consumers = mid_tensor->getTargets();
            
            // If this tensor only goes to another transpose operation
            if(consumers.size() == 1 && consumers[0]->getOpType() == OpType::Transpose) {
                auto transpose2 = dynamic_pointer_cast<TransposeObj>(consumers[0]);
                
                // Check if the transposes cancel each other out (are inverses)
                auto perm1 = transpose1->getPermute();
                auto perm2 = transpose2->getPermute();
                
                bool is_inverse = true;
                if(perm1.size() != perm2.size()) {
                    is_inverse = false;
                } else {
                    for(size_t idx = 0; idx < perm1.size(); idx++) {
                        if(perm2[perm1[idx]] != (int)idx) {
                            is_inverse = false;
                            break;
                        }
                    }
                }
                
                if(is_inverse) {
                    // Remove both transposes by connecting input directly to final consumers
                    
                    // Get the original input tensor and final output tensor
                    auto input_tensor = transpose1->getInputs()[0];
                    auto output_tensor = transpose2->getOutputs()[0];
                    
                    // Update all operators that consume the output of transpose2
                    // to instead consume the input of transpose1
                    auto final_consumers = output_tensor->getTargets();
                    for(auto consumer : final_consumers) {
                        for(size_t j = 0; j < consumer->getInputs().size(); j++) {
                            if(consumer->getInputs(j) == output_tensor) {
                                consumer->replaceInput(output_tensor, input_tensor);
                            }
                        }
                    }
                    
                    // Update tensor graph connections
                    input_tensor->removeTarget(op1);
                    mid_tensor->removeTarget(transpose2);
                    mid_tensor->removeSource();
                    output_tensor->removeSource();
                    
                    // Remove the two transpose operations
                    ops.erase(std::remove(ops.begin(), ops.end(), op1), ops.end());
                    ops.erase(std::remove(ops.begin(), ops.end(), transpose2), ops.end());
                    
                    // Remove the intermediate tensors
                    tensors.erase(std::remove(tensors.begin(), tensors.end(), mid_tensor), tensors.end());
                    tensors.erase(std::remove(tensors.begin(), tensors.end(), output_tensor), tensors.end());
                    
                    changed = true;
                    break;
                }
            }
        }
        
        if(changed) continue;
        
        // Look for transpose followed by matmul that can be fused
        for(size_t i = 0; i < ops.size(); i++) {
            auto op = ops[i];
            if(op->getOpType() != OpType::Matmul) continue;
            
            auto matmul = dynamic_pointer_cast<MatmulObj>(op);
            
            // Check first input for transpose fusion
            if(!matmul->getInputs(0)->getSource()) continue;
            auto prev_op = matmul->getInputs(0)->getSource();
            if(prev_op->getOpType() == OpType::Transpose) {
                auto transpose = dynamic_pointer_cast<TransposeObj>(prev_op);
                // Check if transpose swaps last 2 dimensions (common case for matmul)
                auto perm = transpose->getPermute();
                if(perm.size() >= 2 && 
                   perm[perm.size()-2] == (int)perm.size()-1 && 
                   perm[perm.size()-1] == (int)perm.size()-2) {
                    // Fuse: set transA flag and update matmul
                    matmul->setTransA(true);
                    
                    // Update the matmul to take input from the transpose's input
                    auto trans_input = transpose->getInputs()[0];
                    matmul->replaceInput(matmul->getInputs(0), trans_input);
                    
                    // Update tensor connections
                    matmul->getInputs(0)->removeTarget(op);
                    trans_input->addTarget(op);
                    
                    // Remove transpose and intermediate tensor
                    ops.erase(std::remove(ops.begin(), ops.end(), prev_op), ops.end());
                    tensors.erase(std::remove(tensors.begin(), tensors.end(), matmul->getInputs(0)), tensors.end());
                    
                    changed = true;
                    break;
                }
            }
            
            if(changed) continue;
            
            // Check second input for transpose fusion
            if(!matmul->getInputs(1)->getSource()) continue;
            prev_op = matmul->getInputs(1)->getSource();
            if(prev_op->getOpType() == OpType::Transpose) {
                auto transpose = dynamic_pointer_cast<TransposeObj>(prev_op);
                // Check if transpose swaps last 2 dimensions (common case for matmul)
                auto perm = transpose->getPermute();
                if(perm.size() >= 2 && 
                   perm[perm.size()-2] == (int)perm.size()-1 && 
                   perm[perm.size()-1] == (int)perm.size()-2) {
                    // Fuse: set transB flag and update matmul
                    matmul->setTransB(true);
                    
                    // Update the matmul to take input from the transpose's input
                    auto trans_input = transpose->getInputs()[0];
                    matmul->replaceInput(matmul->getInputs(1), trans_input);
                    
                    // Update tensor connections
                    matmul->getInputs(1)->removeTarget(op);
                    trans_input->addTarget(op);
                    
                    // Remove transpose and intermediate tensor
                    ops.erase(std::remove(ops.begin(), ops.end(), prev_op), ops.end());
                    tensors.erase(std::remove(tensors.begin(), tensors.end(), matmul->getInputs(1)), tensors.end());
                    
                    changed = true;
                    break;
                }
            }
        }
    }
}