"""
Customer Segmentation Model for Census Data
Objective 2: Create segmentation model for marketing purposes
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
warnings.filterwarnings('ignore')

class CustomerSegmentation:
    def __init__(self, data_path='data_cleaned.csv'):
        self.data_path = data_path
        self.df = None
        self.features = None
        self.scaled_features = None
        self.clusters = None
        self.cluster_labels = None
        self.pca = None
        self.kmeans = None

    def load_data(self, sample_fraction=None):
        """Load the cleaned dataset."""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path)
        if sample_fraction:
            self.df = self.df.sample(frac=sample_fraction, random_state=42).reset_index(drop=True)
            print(f"Using {sample_fraction*100}% sample: {self.df.shape}")
        else:
            print(f"Data loaded: {self.df.shape}")
        return self.df

    def preprocess_data(self, use_feature_selection=True, pca_components=None):
        """Preprocess data for clustering with improved feature engineering."""
        print("Preprocessing data with enhanced feature engineering...")

        # Remove unnecessary columns
        cols_to_drop = ['Unnamed: 0', 'label', 'year']  # Remove index, target, and year
        df_processed = self.df.drop(columns=cols_to_drop, errors='ignore')

        # Handle missing values
        df_processed = df_processed.fillna('Unknown')

        # Feature engineering for better clustering
        if use_feature_selection:
            # Create more discriminative features
            df_processed['age_group'] = pd.cut(df_processed['age'],
                                             bins=[0, 25, 35, 50, 65, 100],
                                             labels=['young', 'young_adult', 'middle_aged', 'senior', 'elderly'])

            df_processed['income_bracket'] = pd.cut(df_processed['wage per hour'],
                                                   bins=[0, 500, 2000, 5000, 10000, float('inf')],
                                                   labels=['very_low', 'low', 'medium', 'high', 'very_high'])

            # Note: 'hours worked per week' column doesn't exist, using weeks worked as proxy
            df_processed['work_intensity'] = df_processed['weeks worked in year'] * df_processed['num persons worked for employer']

            # Create education level grouping
            education_mapping = {
                'Children': 0,
                'Less than 1st grade': 0,
                '1st 2nd 3rd or 4th grade': 1,
                '5th or 6th grade': 2,
                '7th and 8th grade': 3,
                '9th grade': 4,
                '10th grade': 5,
                '11th grade': 6,
                '12th grade no diploma': 7,
                'High school graduate': 8,
                'Some college but no degree': 9,
                'Associates degree-occup /vocational': 10,
                'Associates degree-academic program': 10,
                'Bachelors degree(BA AB BS)': 11,
                'Masters degree(MA MS MEng MEd MSW MBA)': 12,
                'Prof school degree (MD DDS DVM LLB JD)': 13,
                'Doctorate degree(PhD EdD)': 14
            }
            df_processed['education_level'] = df_processed['education'].map(education_mapping).fillna(0)

        # Encode categorical variables
        categorical_cols = df_processed.select_dtypes(include=['object', 'category']).columns
        label_encoders = {}

        for col in categorical_cols:
            le = LabelEncoder()
            df_processed[col + '_encoded'] = le.fit_transform(df_processed[col].astype(str))
            label_encoders[col] = le

        # Drop original categorical columns
        df_processed = df_processed.drop(columns=categorical_cols)

        # Scale numerical features
        numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
        scaler = StandardScaler()
        df_processed[numerical_cols] = scaler.fit_transform(df_processed[numerical_cols])

        # Apply PCA for dimensionality reduction if requested
        if pca_components:
            print(f"Applying PCA with {pca_components} components...")
            pca = PCA(n_components=pca_components, random_state=42)
            df_processed = pd.DataFrame(
                pca.fit_transform(df_processed),
                columns=[f'PC{i+1}' for i in range(pca_components)]
            )
            print(f"Explained variance ratio: {pca.explained_variance_ratio_[:5]}")

        self.features = df_processed
        print(f"Processed features shape: {self.features.shape}")
        return self.features

    def find_optimal_clusters(self, max_k=10):
        """Find optimal number of clusters using elbow method and silhouette score."""
        print("Finding optimal number of clusters...")

        inertias = []
        silhouette_scores = []

        for k in range(2, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.features)
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(self.features, kmeans.labels_))

        # Plot elbow curve
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(range(2, max_k + 1), inertias, marker='o')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method')
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(range(2, max_k + 1), silhouette_scores, marker='o')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Silhouette Score')
        plt.title('Silhouette Analysis')
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('segmentation_elbow_silhouette.png', dpi=300, bbox_inches='tight')
        plt.show()

        # Choose optimal k (let's use 5 for marketing segments)
        optimal_k = 5
        print(f"Selected {optimal_k} clusters for segmentation")
        return optimal_k

    def perform_clustering(self, n_clusters=5, method='kmeans'):
        """Perform clustering using specified method."""
        print(f"Performing {method.upper()} clustering...")

        if method == 'kmeans':
            self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            self.cluster_labels = self.kmeans.fit_predict(self.features)
        elif method == 'hierarchical':
            self.hierarchical = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
            self.cluster_labels = self.hierarchical.fit_predict(self.features)
        elif method == 'dbscan':
            # Use PCA-reduced features for DBSCAN (better performance)
            pca_features = PCA(n_components=10, random_state=42).fit_transform(self.features)
            self.dbscan = DBSCAN(eps=0.5, min_samples=10)
            self.cluster_labels = self.dbscan.fit_predict(pca_features)
            # Handle noise points (label -1) by assigning to nearest cluster
            if -1 in self.cluster_labels:
                print(f"DBSCAN found {np.sum(self.cluster_labels == -1)} noise points")
                # For simplicity, assign noise to cluster 0
                self.cluster_labels[self.cluster_labels == -1] = 0
        elif method == 'gmm':
            self.gmm = GaussianMixture(n_components=n_clusters, random_state=42)
            self.cluster_labels = self.gmm.fit_predict(self.features)
        elif method == 'pca_kmeans':
            # PCA + K-means
            self.pca = PCA(n_components=min(n_clusters*2, self.features.shape[1]), random_state=42)
            pca_features = self.pca.fit_transform(self.features)
            self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            self.cluster_labels = self.kmeans.fit_predict(pca_features)

        # Add cluster labels to original dataframe
        self.df['cluster'] = self.cluster_labels

        print(f"Clustering completed. Cluster distribution:")
        print(self.df['cluster'].value_counts().sort_index())
        return self.cluster_labels

    def analyze_clusters(self):
        """Analyze characteristics of each cluster."""
        print("Analyzing cluster characteristics...")

        # Numerical features analysis
        numerical_cols = ['age', 'wage per hour', 'capital gains', 'capital losses',
                         'dividends from stocks', 'weeks worked in year', 'weight']

        cluster_analysis = self.df.groupby('cluster')[numerical_cols].mean()
        print("\nNumerical features by cluster:")
        print(cluster_analysis.round(2))

        # Categorical features analysis
        categorical_cols = ['education', 'marital stat', 'race', 'sex', 'class of worker']

        print("\nCategorical features distribution by cluster:")
        for col in categorical_cols:
            if col in self.df.columns:
                print(f"\n{col.upper()}:")
                cluster_dist = pd.crosstab(self.df['cluster'], self.df[col], normalize='index')
                print(cluster_dist.round(3))

        return cluster_analysis

    def visualize_clusters(self):
        """Visualize clusters using PCA."""
        print("Creating cluster visualizations...")

        # Apply PCA for 2D visualization
        self.pca = PCA(n_components=2, random_state=42)
        pca_features = self.pca.fit_transform(self.features)

        # Create visualization
        plt.figure(figsize=(12, 8))

        # Scatter plot of clusters
        plt.subplot(2, 2, 1)
        scatter = plt.scatter(pca_features[:, 0], pca_features[:, 1],
                            c=self.cluster_labels, cmap='viridis', alpha=0.6)
        plt.xlabel('PCA Component 1')
        plt.ylabel('PCA Component 2')
        plt.title('Customer Segments (PCA)')
        plt.colorbar(scatter, label='Cluster')

        # Age distribution by cluster
        plt.subplot(2, 2, 2)
        for cluster in sorted(self.df['cluster'].unique()):
            cluster_data = self.df[self.df['cluster'] == cluster]['age']
            plt.hist(cluster_data, alpha=0.5, label=f'Cluster {cluster}', bins=20)
        plt.xlabel('Age')
        plt.ylabel('Frequency')
        plt.title('Age Distribution by Cluster')
        plt.legend()

        # Education distribution
        plt.subplot(2, 2, 3)
        education_by_cluster = pd.crosstab(self.df['cluster'], self.df['education'], normalize='index')
        education_by_cluster.plot(kind='bar', stacked=True, ax=plt.gca())
        plt.xlabel('Cluster')
        plt.ylabel('Proportion')
        plt.title('Education Distribution by Cluster')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        # Wage distribution
        plt.subplot(2, 2, 4)
        wage_by_cluster = self.df.groupby('cluster')['wage per hour'].mean()
        wage_by_cluster.plot(kind='bar', ax=plt.gca())
        plt.xlabel('Cluster')
        plt.ylabel('Average Wage per Hour')
        plt.title('Average Wage by Cluster')
        plt.xticks(rotation=0)

        plt.tight_layout()
        plt.savefig('segmentation_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_marketing_insights(self):
        """Generate marketing insights based on cluster analysis."""
        print("Generating marketing insights...")

        insights = {}

        for cluster in sorted(self.df['cluster'].unique()):
            cluster_data = self.df[self.df['cluster'] == cluster]

            # Calculate key metrics
            avg_age = cluster_data['age'].mean()
            avg_wage = cluster_data['wage per hour'].mean()
            most_common_education = cluster_data['education'].mode().iloc[0]
            most_common_marital = cluster_data['marital stat'].mode().iloc[0]
            most_common_race = cluster_data['race'].mode().iloc[0]
            most_common_sex = cluster_data['sex'].mode().iloc[0]

            # Income proxy (using wage and capital gains)
            income_proxy = (cluster_data['wage per hour'] * cluster_data['weeks worked in year'] +
                          cluster_data['capital gains'] - cluster_data['capital losses']).mean()

            insights[cluster] = {
                'size': len(cluster_data),
                'avg_age': round(avg_age, 1),
                'avg_wage': round(avg_wage, 2),
                'income_proxy': round(income_proxy, 2),
                'education': most_common_education,
                'marital_status': most_common_marital,
                'race': most_common_race,
                'sex': most_common_sex
            }

        # Print insights
        print("\n" + "="*80)
        print("CUSTOMER SEGMENTATION INSIGHTS FOR MARKETING")
        print("="*80)

        for cluster, data in insights.items():
            print(f"\nCLUSTER {cluster} ({data['size']} customers - {data['size']/len(self.df)*100:.1f}% of total)")
            print(f"Demographics: {data['avg_age']} years old, {data['sex'].lower()}, {data['race'].lower()}")
            print(f"Education: {data['education']}")
            print(f"Marital Status: {data['marital_status']}")
            print(f"Economic: ${data['avg_wage']}/hr, Income proxy: ${data['income_proxy']}")

            # Marketing recommendations
            if data['income_proxy'] > 50000:
                print("Marketing: Premium products, investment services, luxury goods")
            elif data['income_proxy'] > 30000:
                print("Marketing: Mid-range products, financial planning, quality brands")
            else:
                print("Marketing: Value products, budget options, essential services")

        return insights

    def compare_clustering_methods(self, cluster_range=range(3, 11), methods=None):
        """Compare different clustering methods with varying cluster numbers."""
        print("Comparing different clustering methods with varying cluster numbers...")

        if methods is None:
            methods = ['kmeans', 'hierarchical', 'gmm', 'pca_kmeans']  # Skip DBSCAN for systematic comparison

        results = {}

        for method in methods:
            print(f"\n--- Evaluating {method.upper()} ---")
            method_results = {}

            for n_clusters in cluster_range:
                print(f"  Testing {n_clusters} clusters...")
                try:
                    # Perform clustering
                    labels = self.perform_clustering(n_clusters=n_clusters, method=method)

                    # Calculate metrics
                    if len(np.unique(labels)) > 1:
                        silhouette = silhouette_score(self.features, labels)
                        ch_score = calinski_harabasz_score(self.features, labels)
                        db_score = davies_bouldin_score(self.features, labels)
                    else:
                        silhouette = ch_score = db_score = float('nan')

                    # Store results for this method/cluster combination
                    key = f"{method}_{n_clusters}"
                    method_results[key] = {
                        'method': method,
                        'n_clusters': n_clusters,
                        'labels': labels.copy(),
                        'silhouette': silhouette,
                        'calinski_harabasz': ch_score,
                        'davies_bouldin': db_score,
                        'n_clusters_found': len(np.unique(labels))
                    }

                    print(f"    Silhouette: {silhouette:.3f}, CH: {ch_score:.0f}, DB: {db_score:.3f}")

                except Exception as e:
                    print(f"    Error with {n_clusters} clusters: {e}")
                    key = f"{method}_{n_clusters}"
                    method_results[key] = {
                        'method': method,
                        'n_clusters': n_clusters,
                        'error': str(e)
                    }

            results[method] = method_results

        # Find overall best combination
        best_combination = self.find_best_clustering_combination(results)

        # Create comparison visualization
        self.visualize_method_comparison(results, best_combination)

        # Generate comparison report
        self.generate_comparison_report(results, best_combination)

        return results, best_combination

    def find_best_clustering_combination(self, results):
        """Find the best clustering method and cluster number combination."""
        print("\nFinding best clustering combination...")

        all_combinations = []

        # Flatten results to compare all combinations
        for method, method_results in results.items():
            for key, result in method_results.items():
                if 'error' not in result and not np.isnan(result.get('silhouette', np.nan)):
                    all_combinations.append(result)

        if not all_combinations:
            print("No valid clustering combinations found")
            return None

        # Find best by silhouette score (primary metric)
        best_by_silhouette = max(all_combinations, key=lambda x: x['silhouette'])

        # Find best by composite score (weighted combination)
        for combo in all_combinations:
            # Normalize scores to 0-1 range
            sil_norm = combo['silhouette']
            ch_norm = combo['calinski_harabasz'] / max(c['calinski_harabasz'] for c in all_combinations)
            db_norm = 1 - (combo['davies_bouldin'] / max(c['davies_bouldin'] for c in all_combinations))

            # Weighted composite score
            combo['composite_score'] = (sil_norm * 0.5 + ch_norm * 0.3 + db_norm * 0.2)

        best_by_composite = max(all_combinations, key=lambda x: x['composite_score'])

        print(f"Best by Silhouette: {best_by_silhouette['method'].upper()} with {best_by_silhouette['n_clusters']} clusters (Score: {best_by_silhouette['silhouette']:.3f})")
        print(f"Best by Composite: {best_by_composite['method'].upper()} with {best_by_composite['n_clusters']} clusters (Score: {best_by_composite['composite_score']:.3f})")

        # Return the best by composite score as it considers multiple metrics
        return best_by_composite

    def visualize_method_comparison(self, results, best_combination):
        """Create visualization comparing different clustering methods."""
        print("Creating method comparison visualization...")

        # Filter out methods with errors
        valid_methods = {k: v for k, v in results.items() if 'error' not in v}

        if not valid_methods:
            print("No valid clustering results to visualize")
            return

        # Create subplots for each method
        n_methods = len(valid_methods)
        fig, axes = plt.subplots(2, n_methods, figsize=(6*n_methods, 10))
        if n_methods == 1:
            axes = axes.reshape(2, -1)

        # Apply PCA for 2D visualization
        pca = PCA(n_components=2, random_state=42)
        pca_features = pca.fit_transform(self.features)

        for i, (method, method_results) in enumerate(valid_methods.items()):
            # Find the best cluster configuration for this method (highest silhouette)
            best_result = max([r for r in method_results.values() if 'error' not in r],
                            key=lambda x: x['silhouette'], default=None)
            if best_result is None:
                continue
            labels = best_result['labels']

            # Scatter plot
            axes[0, i].scatter(pca_features[:, 0], pca_features[:, 1],
                             c=labels, cmap='viridis', alpha=0.6)
            axes[0, i].set_xlabel('PCA Component 1')
            axes[0, i].set_ylabel('PCA Component 2')
            axes[0, i].set_title(f'{method.upper()} Clusters')
            axes[0, i].grid(True, alpha=0.3)

            # Cluster size distribution
            unique_labels, counts = np.unique(labels, return_counts=True)
            axes[1, i].bar(unique_labels, counts, alpha=0.7)
            axes[1, i].set_xlabel('Cluster')
            axes[1, i].set_ylabel('Number of Samples')
            axes[1, i].set_title(f'{method.upper()} Cluster Sizes')
            axes[1, i].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('clustering_methods_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_comparison_report(self, results, best_combination):
        """Generate comprehensive comparison report."""
        print("\n" + "="*100)
        print("CLUSTERING METHODS COMPARISON REPORT")
        print("="*100)

        # Flatten all combinations for comparison
        all_combinations = []
        for method, method_results in results.items():
            for key, result in method_results.items():
                if 'error' not in result:
                    all_combinations.append({
                        'Method': result['method'].upper(),
                        'Clusters': result['n_clusters'],
                        'Silhouette': result['silhouette'],
                        'Calinski-Harabasz': result['calinski_harabasz'],
                        'Davies-Bouldin': result['davies_bouldin']
                    })

        if not all_combinations:
            print("No valid clustering results to report")
            return

        # Create comparison table
        comparison_df = pd.DataFrame(all_combinations)
        comparison_df = comparison_df.sort_values('Silhouette', ascending=False)
        print("\nALL METHOD/CLUSTER COMBINATIONS (sorted by Silhouette):")
        print(comparison_df.to_string(index=False, float_format='%.3f'))

        # Summary by method
        print("\nBEST PERFORMANCE BY METHOD:")
        method_summary = comparison_df.groupby('Method')['Silhouette'].max()
        for method, score in method_summary.items():
            best_clusters = comparison_df[(comparison_df['Method'] == method) &
                                        (comparison_df['Silhouette'] == score)]['Clusters'].iloc[0]
            print(f"{method}: {score:.3f} (with {best_clusters} clusters)")

        # Best overall combination
        if best_combination:
            print("\nBEST OVERALL COMBINATION:")
            print(f"Method: {best_combination['method'].upper()}")
            print(f"Clusters: {best_combination['n_clusters']}")
            print(f"Silhouette Score: {best_combination['silhouette']:.3f}")
            print(f"Composite Score: {best_combination.get('composite_score', 'N/A')}")

        # Report errors
        error_count = 0
        for method, method_results in results.items():
            for key, result in method_results.items():
                if 'error' in result:
                    error_count += 1

        if error_count > 0:
            print(f"\n{error_count} combinations had errors and were skipped")

    def save_results(self, method='kmeans'):
        """Save clustering results."""
        # Save cluster assignments
        self.df[['cluster']].to_csv('customer_segments.csv', index=False)

        # Save cluster centroids (only for centroid-based methods)
        if method == 'kmeans' and hasattr(self, 'kmeans'):
            centroids_df = pd.DataFrame(self.kmeans.cluster_centers_,
                                      columns=self.features.columns)
            centroids_df.to_csv('cluster_centroids.csv', index=False)
            print("Results saved to customer_segments.csv and cluster_centroids.csv")
        elif method == 'pca_kmeans' and hasattr(self, 'kmeans'):
            # For PCA+Kmeans, centroids are in PCA space
            n_pca_components = self.pca.n_components_
            pca_columns = [f'PCA_{i+1}' for i in range(n_pca_components)]
            centroids_df = pd.DataFrame(self.kmeans.cluster_centers_,
                                      columns=pca_columns)
            centroids_df.to_csv('cluster_centroids.csv', index=False)
            print("Results saved to customer_segments.csv and cluster_centroids.csv (PCA space)")
        else:
            print("Results saved to customer_segments.csv")

def main():
    """Main function to run improved customer segmentation comparison."""
    print("="*80)
    print("IMPROVED CUSTOMER SEGMENTATION WITH ENHANCED FEATURES")
    print("="*80)

    # Initialize segmentation model
    segmenter = CustomerSegmentation('data_cleaned.csv')

    # Load and preprocess data with enhanced features and PCA
    segmenter.load_data()  # Use full dataset
    segmenter.preprocess_data(use_feature_selection=True, pca_components=8)  # Aggressive PCA reduction

    print(f"\nUsing {segmenter.features.shape[1]} features after PCA reduction")

    # Compare different clustering methods with varying cluster numbers
    cluster_range = range(3, 9)  # Test 3-8 clusters for efficiency
    comparison_results, best_combination = segmenter.compare_clustering_methods(cluster_range=cluster_range)

    if best_combination:
        best_method = best_combination['method']
        best_n_clusters = best_combination['n_clusters']
        best_score = best_combination['silhouette']

        print(f"\nBEST OVERALL COMBINATION: {best_method.upper()} with {best_n_clusters} clusters")
        print(f"Silhouette Score: {best_score:.3f}")

        # Check if score improved significantly
        if best_score > 0.25:
            print("Excellent clustering quality achieved!")
        elif best_score > 0.15:
            print("Moderate clustering quality - results may still be useful")
        else:
            print("Poor clustering quality - consider different approach")

        # Perform final clustering with best combination
        segmenter.perform_clustering(n_clusters=best_n_clusters, method=best_method)

        # Analyze and visualize the best clustering
        segmenter.analyze_clusters()
        segmenter.visualize_clusters()

        # Generate marketing insights
        insights = segmenter.generate_marketing_insights()

        # Save results
        segmenter.save_results(method=best_method)

        print(f"\nSegmentation analysis completed successfully using {best_method.upper()} with {best_n_clusters} clusters!")
        print(f"Final silhouette score: {best_score:.3f}")
    else:
        print("No valid clustering combinations found for final analysis.")

if __name__ == "__main__":
    main()
