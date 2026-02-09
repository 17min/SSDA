SSDA (Single Sample Data Augmentation)
  SSDA (Single Sample Data Augmentation) is an algorithm designed to address the challenge of performing data augmentation on individual samples within one-dimensional structured multi-feature tabular data. This enables consistency regularization in semi-supervised learning for such data types.
Algorithm Description
  Traditional data augmentation techniques often struggle with single-sample instances in tabular datasets, especially in semi-supervised learning scenarios where unlabeled data may be scarce or isolated. SSDA overcomes this by:
    Clustering: Grouping similar data samples using K-means clustering to create meaningful neighborhoods
    Conditional Augmentation: Applying SMOTE (Synthetic Minority Over-sampling Technique) only to clusters containing multiple samples
    Preservation: Maintaining isolated samples (clusters with single samples) without modification
  This approach allows for effective consistency regularization by creating augmented versions of samples that share feature characteristics with their cluster neighbors, thereby enabling more robust semi-supervised learning on tabular data.

Algorithm Pseudocode

Algorithm: SSDA (D, K)
1    Input: Dataset D (including labeled and unlabeled data), Number of clusters K, SMOTE parameters T (Generate sample quantity, Default T = 1)
2    Output: Augmented dataset D_augmented
3    Cluster_list ← Perform K-means clustering on D with K clusters
4    D_augmented ← Initialize empty list
5    for each cluster C_i in Cluster_list do
6        S_i ← Extract all samples in C_i
7        if |S_i| > 1 then
8            N_i ← Apply SMOTE to S_i
9            Add N_i to D_augmented
10        else
11            Add S_i to D_augmented
12        end if
13    end for
14    return D_augmented
