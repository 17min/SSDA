import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from imblearn.over_sampling import SMOTE
import os


class SSDA:
    """
    Single-Sample Data Augmentation Algorithm

    Parameters:
    -----------
    k : int, default=10
        Number of clusters for K-means clustering

    t : int, default=1
        SMOTE sampling parameter (k_neighbors for SMOTE)

    random_state : int, default=42
        Random seed for reproducibility
    """

    def __init__(self, k=10, t=1, random_state=42):
        """
        Initialize SSDA algorithm

        Parameters:
        -----------
        k : int, default=10
            Number of clusters for K-means

        t : int, default=1
            SMOTE sampling parameter

        random_state : int, default=42
            Random seed for reproducibility
        """
        self.k = k
        self.t = t
        self.random_state = random_state
        self.kmeans = None
        self.cluster_labels = None
        self.original_data = None

    def fit_transform(self, data, label_column='flood'):
        """
        Perform clustering and data augmentation

        Parameters:
        -----------
        data : pandas DataFrame
            Input dataset containing both labeled and unlabeled data

        label_column : str, default='flood'
            Name of the label column

        Returns:
        --------
        augmented_data : pandas DataFrame
            Augmented dataset with original and generated samples

        cluster_info : dict
            Dictionary containing cluster assignments for each sample
        """
        # Store original data for reference
        self.original_data = data.copy()

        # Prepare features for clustering
        feature_columns = [col for col in data.columns if col not in ['id', label_column]]
        X = data[feature_columns].values

        # Perform K-means clustering
        self.kmeans = KMeans(n_clusters=self.k, random_state=self.random_state)
        self.cluster_labels = self.kmeans.fit_predict(X)

        # Store cluster labels in original data
        self.original_data['cluster_label'] = self.cluster_labels

        # Initialize list to store augmented data
        augmented_samples = []

        # Dictionary to map original indices to augmented indices
        self.mapping_info = {
            'original_to_cluster': {},
            'cluster_to_augmented': {},
            'original_to_augmented': {}
        }

        # Process each cluster
        for cluster_id in range(self.k):
            # Get samples in current cluster
            cluster_mask = (self.cluster_labels == cluster_id)
            cluster_samples = data[cluster_mask]
            cluster_indices = data[cluster_mask].index.tolist()

            # Store mapping: original indices -> cluster
            for idx in cluster_indices:
                self.mapping_info['original_to_cluster'][idx] = cluster_id

            # Check if cluster has more than 1 sample
            if len(cluster_samples) > 1:
                try:
                    # Separate features and labels
                    X_cluster = cluster_samples[feature_columns].values
                    y_cluster = cluster_samples[label_column].values

                    # Apply SMOTE only if there are samples with valid labels
                    valid_mask = ~np.isnan(y_cluster)
                    if valid_mask.sum() > 1:  # Need at least 2 samples for SMOTE
                        X_valid = X_cluster[valid_mask]
                        y_valid = y_cluster[valid_mask]

                        # Apply SMOTE
                        smote = SMOTE(k_neighbors=min(self.t, len(X_valid) - 1),
                                      random_state=self.random_state)
                        X_resampled, y_resampled = smote.fit_resample(X_valid, y_valid)

                        # Store mapping: cluster -> augmented indices
                        self.mapping_info['cluster_to_augmented'][cluster_id] = {
                            'original_indices': cluster_indices,
                            'augmented_count': len(X_resampled) - len(X_valid)
                        }

                        # Create DataFrame for augmented samples
                        for i, (features, label) in enumerate(zip(X_resampled, y_resampled)):
                            sample_dict = {col: val for col, val in zip(feature_columns, features)}
                            sample_dict[label_column] = label
                            sample_dict['cluster_label'] = cluster_id
                            sample_dict['sample_type'] = 'augmented' if i >= len(X_valid) else 'original'
                            sample_dict['original_cluster'] = cluster_id

                            augmented_samples.append(sample_dict)
                    else:
                        # Add original samples without augmentation
                        for _, row in cluster_samples.iterrows():
                            sample_dict = row.to_dict()
                            sample_dict['cluster_label'] = cluster_id
                            sample_dict['sample_type'] = 'original'
                            sample_dict['original_cluster'] = cluster_id
                            augmented_samples.append(sample_dict)

                        self.mapping_info['cluster_to_augmented'][cluster_id] = {
                            'original_indices': cluster_indices,
                            'augmented_count': 0
                        }
                except Exception as e:
                    # If SMOTE fails, add original samples
                    print(f"Warning: SMOTE failed for cluster {cluster_id}: {str(e)}")
                    for _, row in cluster_samples.iterrows():
                        sample_dict = row.to_dict()
                        sample_dict['cluster_label'] = cluster_id
                        sample_dict['sample_type'] = 'original'
                        sample_dict['original_cluster'] = cluster_id
                        augmented_samples.append(sample_dict)

                    self.mapping_info['cluster_to_augmented'][cluster_id] = {
                        'original_indices': cluster_indices,
                        'augmented_count': 0
                    }
            else:
                # Add single sample without augmentation
                for _, row in cluster_samples.iterrows():
                    sample_dict = row.to_dict()
                    sample_dict['cluster_label'] = cluster_id
                    sample_dict['sample_type'] = 'original'
                    sample_dict['original_cluster'] = cluster_id
                    augmented_samples.append(sample_dict)

                self.mapping_info['cluster_to_augmented'][cluster_id] = {
                    'original_indices': cluster_indices,
                    'augmented_count': 0
                }

        # Create augmented DataFrame
        augmented_data = pd.DataFrame(augmented_samples)

        # Add unique IDs for augmented data
        augmented_data.insert(0, 'aug_id', range(len(augmented_data)))

        return augmented_data, self.mapping_info

    def save_results(self, augmented_data, output_dir, output_filename='augmented_results.xlsx'):
        """
        Save augmented data and mapping information to Excel files

        Parameters:
        -----------
        augmented_data : pandas DataFrame
            Augmented dataset returned by fit_transform

        output_dir : str
            Directory to save the output files

        output_filename : str, default='augmented_results.xlsx'
            Name of the main output file
        """
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Save augmented data
        augmented_path = os.path.join(output_dir, output_filename)
        augmented_data.to_excel(augmented_path, index=False)
        print(f"Augmented data saved to: {augmented_path}")

        # Save cluster information
        cluster_info_path = os.path.join(output_dir, 'cluster_mapping.xlsx')
        cluster_df = pd.DataFrame({
            'original_index': list(self.mapping_info['original_to_cluster'].keys()),
            'cluster_label': list(self.mapping_info['original_to_cluster'].values())
        })
        cluster_df.to_excel(cluster_info_path, index=False)
        print(f"Cluster mapping saved to: {cluster_info_path}")

        # Save augmentation statistics
        stats_data = []
        for cluster_id, info in self.mapping_info['cluster_to_augmented'].items():
            stats_data.append({
                'cluster_id': cluster_id,
                'original_samples': len(info['original_indices']),
                'augmented_samples': info['augmented_count']
            })

        stats_df = pd.DataFrame(stats_data)
        stats_path = os.path.join(output_dir, 'augmentation_statistics.xlsx')
        stats_df.to_excel(stats_path, index=False)
        print(f"Augmentation statistics saved to: {stats_path}")

        return {
            'augmented_data_path': augmented_path,
            'cluster_mapping_path': cluster_info_path,
            'statistics_path': stats_path
        }


# Example usage
if __name__ == "__main__":
    # Example 1: Basic usage
    data = pd.read_excel('unlabeled_data.xlsx')

    # Create SSDA instance
    ssda = SSDA(k=50, t=1, random_state=42)

    # Perform augmentation
    augmented_data, mapping_info = ssda.fit_transform(data, label_column='flood')

    # Save results
    ssda.save_results(augmented_data, output_dir='F:/data_pre/results/')
