InterpBench:
- Has a graph out of a network where the nodes are a full component: the MLP or an attention head. 
- This is the ground truth. 

TODO:
- Replicate interpbench
    - Including how they convert from the other methods (like ACDC) output into a graph that can be compared against the InterpBench ground truth.
- Figure out how CF Shapley (counterfactual Shapley values) could be used to find "circuts"
- Figure out what the input / output structure of InterpBench is. 
- Implement CF Shapley for the InterpBench NNs 