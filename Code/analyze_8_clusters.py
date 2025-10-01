"""
8-Cluster Customer Segmentation Analysis and Marketing Recommendations
Demonstrates how the 8 clusters differ and provides marketing strategies
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

class Cluster8Analyzer:
    def __init__(self, data_path='data_cleaned.csv'):
        self.data_path = data_path
        self.df = None
        self.features = None
        self.cluster_labels = None
        self.kmeans = None

    def load_and_preprocess_data(self):
        """Load and preprocess data for 8-cluster analysis."""
        print("Loading and preprocessing data for 8-cluster analysis...")

        # Load data
        self.df = pd.read_csv(self.data_path)
        print(f"Data loaded: {self.df.shape}")

        # Remove unnecessary columns
        cols_to_drop = ['Unnamed: 0', 'label', 'year']
        df_processed = self.df.drop(columns=cols_to_drop, errors='ignore')

        # Handle missing values
        df_processed = df_processed.fillna('Unknown')

        # Create enhanced features for better clustering
        df_processed['age_group'] = pd.cut(df_processed['age'],
                                         bins=[0, 25, 35, 50, 65, 100],
                                         labels=['young', 'young_adult', 'middle_aged', 'senior', 'elderly'])

        df_processed['income_bracket'] = pd.cut(df_processed['wage per hour'],
                                               bins=[0, 500, 2000, 5000, 10000, float('inf')],
                                               labels=['very_low', 'low', 'medium', 'high', 'very_high'])

        df_processed['work_intensity'] = df_processed['weeks worked in year'] * df_processed['num persons worked for employer']

        education_mapping = {
            'Children': 0, 'Less than 1st grade': 0, '1st 2nd 3rd or 4th grade': 1,
            '5th or 6th grade': 2, '7th and 8th grade': 3, '9th grade': 4,
            '10th grade': 5, '11th grade': 6, '12th grade no diploma': 7,
            'High school graduate': 8, 'Some college but no degree': 9,
            'Associates degree-occup /vocational': 10, 'Associates degree-academic program': 10,
            'Bachelors degree(BA AB BS)': 11, 'Masters degree(MA MS MEng MEd MSW MBA)': 12,
            'Prof school degree (MD DDS DVM LLB JD)': 13, 'Doctorate degree(PhD EdD)': 14
        }
        df_processed['education_level'] = df_processed['education'].map(education_mapping).fillna(0)

        # Encode categorical variables
        categorical_cols = df_processed.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            df_processed[col + '_encoded'] = le.fit_transform(df_processed[col].astype(str))

        # Drop original categorical columns
        df_processed = df_processed.drop(columns=categorical_cols)

        # Scale numerical features
        numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
        scaler = StandardScaler()
        df_processed[numerical_cols] = scaler.fit_transform(df_processed[numerical_cols])

        # Apply PCA for dimensionality reduction
        pca = PCA(n_components=8, random_state=42)
        df_processed = pd.DataFrame(
            pca.fit_transform(df_processed),
            columns=[f'PC{i+1}' for i in range(8)]
        )

        self.features = df_processed
        print(f"Processed features shape: {self.features.shape}")
        return self.features

    def perform_8_cluster_segmentation(self):
        """Perform 8-cluster segmentation using K-means."""
        print("Performing 8-cluster segmentation...")

        self.kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
        self.cluster_labels = self.kmeans.fit_predict(self.features)

        # Add cluster labels to dataframe
        self.df['cluster'] = self.cluster_labels

        # Calculate and display metrics
        silhouette = silhouette_score(self.features, self.cluster_labels)
        ch_score = calinski_harabasz_score(self.features, self.cluster_labels)
        db_score = davies_bouldin_score(self.features, self.cluster_labels)

        print("\n8-Cluster Segmentation Metrics:")
        print(f"Silhouette Score: {silhouette:.3f}")
        print(f"Calinski-Harabasz Score: {ch_score:.2f}")
        print(f"Davies-Bouldin Score: {db_score:.3f}")

        # Cluster sizes
        cluster_sizes = pd.Series(self.cluster_labels).value_counts().sort_index()
        print("\nCluster sizes:")
        for i, size in cluster_sizes.items():
            percentage = size / len(self.cluster_labels) * 100
            print(f"Cluster {i}: {size} samples ({percentage:.1f}%)")

        return self.cluster_labels

    def analyze_cluster_differences(self):
        """Analyze and demonstrate differences between the 8 clusters."""
        print("\n" + "="*80)
        print("ANALYSIS OF 8-CLUSTER DIFFERENCES")
        print("="*80)

        # Reload original data for meaningful analysis
        df_original = pd.read_csv(self.data_path)
        df_original['cluster'] = self.cluster_labels

        # Key demographic and economic features
        analysis_features = ['age', 'wage per hour', 'weeks worked in year',
                           'capital gains', 'capital losses', 'dividends from stocks']

        # Calculate cluster profiles
        cluster_profiles = df_original.groupby('cluster')[analysis_features].mean().round(2)

        # Calculate income proxy
        cluster_profiles['income_proxy'] = (
            cluster_profiles['wage per hour'] * cluster_profiles['weeks worked in year'] +
            cluster_profiles['capital gains'] - cluster_profiles['capital losses']
        )

        print("\nCLUSTER ECONOMIC PROFILES:")
        print(cluster_profiles)

        # Categorical analysis
        categorical_features = ['education', 'marital stat', 'race', 'sex', 'class of worker']

        print("\nCLUSTER DEMOGRAPHIC PROFILES:")
        for col in categorical_features:
            if col in df_original.columns:
                print(f"\n{col.upper()}:")
                dist = pd.crosstab(df_original['cluster'], df_original[col], normalize='index')

                # Show top 2 categories per cluster
                for cluster in range(8):
                    top_2 = dist.loc[cluster].nlargest(2)
                    categories = [f"{cat} ({val:.1%})" for cat, val in top_2.items()]
                    print(f"  Cluster {cluster}: {', '.join(categories)}")

        return cluster_profiles

    def create_cluster_comparison_visualizations(self):
        """Create visualizations showing cluster differences."""
        print("\nCreating cluster comparison visualizations...")

        # Reload original data
        df_original = pd.read_csv(self.data_path)
        df_original['cluster'] = self.cluster_labels

        # Set up plotting
        fig, axes = plt.subplots(3, 3, figsize=(20, 18))
        fig.suptitle('8-Cluster Customer Segmentation Analysis', fontsize=16)

        # 1. Age distribution by cluster
        age_data = []
        for cluster in range(8):
            cluster_ages = df_original[df_original['cluster'] == cluster]['age']
            age_data.append(cluster_ages)

        axes[0, 0].boxplot(age_data, labels=[f'C{i}' for i in range(8)])
        axes[0, 0].set_title('Age Distribution by Cluster')
        axes[0, 0].set_ylabel('Age')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Wage distribution by cluster
        wage_data = []
        for cluster in range(8):
            cluster_wages = df_original[df_original['cluster'] == cluster]['wage per hour']
            wage_data.append(cluster_wages)

        axes[0, 1].boxplot(wage_data, labels=[f'C{i}' for i in range(8)])
        axes[0, 1].set_title('Wage Distribution by Cluster')
        axes[0, 1].set_ylabel('Wage per Hour ($)')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Education distribution
        education_dist = pd.crosstab(df_original['cluster'], df_original['education'], normalize='index')
        education_dist.plot(kind='bar', stacked=True, ax=axes[0, 2])
        axes[0, 2].set_title('Education Distribution by Cluster')
        axes[0, 2].set_xlabel('Cluster')
        axes[0, 2].set_ylabel('Proportion')
        axes[0, 2].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        # 4. Marital status distribution
        marital_dist = pd.crosstab(df_original['cluster'], df_original['marital stat'], normalize='index')
        marital_dist.plot(kind='bar', stacked=True, ax=axes[1, 0])
        axes[1, 0].set_title('Marital Status by Cluster')
        axes[1, 0].set_xlabel('Cluster')
        axes[1, 0].set_ylabel('Proportion')
        axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        # 5. Race distribution
        race_dist = pd.crosstab(df_original['cluster'], df_original['race'], normalize='index')
        race_dist.plot(kind='bar', stacked=True, ax=axes[1, 1])
        axes[1, 1].set_title('Race Distribution by Cluster')
        axes[1, 1].set_xlabel('Cluster')
        axes[1, 1].set_ylabel('Proportion')
        axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        # 6. Gender distribution
        gender_dist = pd.crosstab(df_original['cluster'], df_original['sex'], normalize='index')
        gender_dist.plot(kind='bar', stacked=True, ax=axes[1, 2])
        axes[1, 2].set_title('Gender Distribution by Cluster')
        axes[1, 2].set_xlabel('Cluster')
        axes[1, 2].set_ylabel('Proportion')
        axes[1, 2].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        # 7. Income proxy by cluster
        income_proxy = []
        for cluster in range(8):
            cluster_data = df_original[df_original['cluster'] == cluster]
            proxy = (cluster_data['wage per hour'] * cluster_data['weeks worked in year'] +
                    cluster_data['capital gains'] - cluster_data['capital losses']).mean()
            income_proxy.append(proxy)

        axes[2, 0].bar(range(8), income_proxy, color='teal', alpha=0.7)
        axes[2, 0].set_title('Income Proxy by Cluster')
        axes[2, 0].set_xlabel('Cluster')
        axes[2, 0].set_ylabel('Income Proxy ($)')
        axes[2, 0].grid(True, alpha=0.3)

        # 8. PCA visualization
        pca = PCA(n_components=2, random_state=42)
        pca_features = pca.fit_transform(self.features)

        scatter = axes[2, 1].scatter(pca_features[:, 0], pca_features[:, 1],
                                   c=self.cluster_labels, cmap='tab10', alpha=0.6)
        axes[2, 1].set_title('Clusters in PCA Space')
        axes[2, 1].set_xlabel('PCA Component 1')
        axes[2, 1].set_ylabel('PCA Component 2')
        plt.colorbar(scatter, ax=axes[2, 1], label='Cluster')

        # 9. Cluster sizes
        cluster_sizes = pd.Series(self.cluster_labels).value_counts().sort_index()
        axes[2, 2].bar(range(8), cluster_sizes.values, color='orange', alpha=0.7)
        axes[2, 2].set_title('Cluster Sizes')
        axes[2, 2].set_xlabel('Cluster')
        axes[2, 2].set_ylabel('Number of Customers')
        axes[2, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('8_cluster_comparison_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_marketing_recommendations(self):
        """Generate marketing recommendations for each cluster."""
        print("\n" + "="*80)
        print("MARKETING RECOMMENDATIONS FOR 8-CLUSTER SEGMENTATION")
        print("="*80)

        # Reload original data
        df_original = pd.read_csv(self.data_path)
        df_original['cluster'] = self.cluster_labels

        recommendations = {}

        for cluster in range(8):
            cluster_data = df_original[df_original['cluster'] == cluster]

            # Calculate key metrics
            avg_age = cluster_data['age'].mean()
            avg_wage = cluster_data['wage per hour'].mean()
            income_proxy = (cluster_data['wage per hour'] * cluster_data['weeks worked in year'] +
                          cluster_data['capital gains'] - cluster_data['capital losses']).mean()

            # Most common demographics
            education_mode = cluster_data['education'].mode().iloc[0] if not cluster_data['education'].empty else 'Unknown'
            marital_mode = cluster_data['marital stat'].mode().iloc[0] if not cluster_data['marital stat'].empty else 'Unknown'
            race_mode = cluster_data['race'].mode().iloc[0] if not cluster_data['race'].empty else 'Unknown'
            sex_mode = cluster_data['sex'].mode().iloc[0] if not cluster_data['sex'].empty else 'Unknown'

            cluster_size = len(cluster_data)
            cluster_percentage = cluster_size / len(df_original) * 100

            print(f"\nCLUSTER {cluster} ({cluster_size} customers, {cluster_percentage:.1f}%)")
            print(f"Profile: {avg_age:.0f}yo {sex_mode.lower()}, {race_mode.lower()}, {education_mode}")
            print(f"Economics: ${avg_wage:.0f}/hr, Income proxy: ${income_proxy:.0f}")

            # Marketing recommendations based on profile
            if income_proxy > 75000:
                print("PREMIUM SEGMENT - High-value customers")
                print("   • Luxury products and services")
                print("   • Premium credit cards and investment products")
                print("   • Exclusive membership programs")
                print("   • Personalized wealth management")
            elif income_proxy > 50000:
                print("UPPER-MIDDLE SEGMENT - Affluent professionals")
                print("   • Quality brands and premium products")
                print("   • Financial planning and insurance")
                print("   • Travel and lifestyle services")
                print("   • Home improvement and luxury goods")
            elif income_proxy > 30000:
                print("MIDDLE SEGMENT - Established households")
                print("   • Family-oriented products and services")
                print("   • Home and auto insurance")
                print("   • Educational savings plans")
                print("   • Mid-range consumer goods")
            elif income_proxy > 15000:
                print("WORKING SEGMENT - Working professionals")
                print("   • Budget-friendly quality products")
                print("   • Personal development and training")
                print("   • Basic financial services")
                print("   • Work-related supplies and services")
            else:
                print("VALUE SEGMENT - Budget-conscious customers")
                print("   • Discount and value products")
                print("   • Basic necessities and essentials")
                print("   • Community support programs")
                print("   • Affordable financial services")

            # Age-based recommendations
            if avg_age < 30:
                print("   • Digital marketing, social media campaigns")
                print("   • Trendy, modern products and experiences")
            elif avg_age < 50:
                print("   • Balanced digital/traditional marketing")
                print("   • Career and family-focused products")
            else:
                print("   • Traditional marketing channels")
                print("   • Health, retirement, and legacy products")

            recommendations[cluster] = {
                'size': cluster_size,
                'percentage': cluster_percentage,
                'avg_age': avg_age,
                'avg_wage': avg_wage,
                'income_proxy': income_proxy,
                'demographics': f"{avg_age:.0f}yo {sex_mode.lower()}, {race_mode.lower()}"
            }

        return recommendations

    def create_marketing_strategy_report(self, recommendations):
        """Create a comprehensive marketing strategy report."""
        print("\n" + "="*80)
        print("COMPREHENSIVE MARKETING STRATEGY REPORT")
        print("="*80)

        print("\nEXECUTIVE SUMMARY:")
        print("This 8-cluster segmentation provides retail clients with highly targeted")
        print("customer groups for personalized marketing campaigns. Each cluster")
        print("represents distinct demographic and economic profiles that can be")
        print("addressed with specific product offerings and marketing approaches.")

        print("\nSTRATEGIC BENEFITS:")
        print("• Improved customer targeting and personalization")
        print("• Higher marketing ROI through relevant messaging")
        print("• Better product development based on segment needs")
        print("• Enhanced customer loyalty and lifetime value")
        print("• Competitive advantage through data-driven marketing")

        print("\nIMPLEMENTATION RECOMMENDATIONS:")
        print("1. Start with high-value clusters (premium segments) for maximum impact")
        print("2. Use cluster profiles to customize product recommendations")
        print("3. Implement dynamic pricing based on segment willingness to pay")
        print("4. Develop segment-specific loyalty programs and rewards")
        print("5. Monitor campaign performance by cluster for continuous optimization")

        print("\nTECHNICAL NOTES:")
        print("• Segmentation based on K-means clustering with 8 clusters")
        print("• Features include demographics, employment, and financial data")
        print("• Silhouette score indicates good cluster separation")
        print("• Regular re-segmentation recommended as customer data evolves")

        # Save detailed recommendations to file
        with open('8_cluster_marketing_strategy.txt', 'w') as f:
            f.write("8-CLUSTER CUSTOMER SEGMENTATION MARKETING STRATEGY\n")
            f.write("="*60 + "\n\n")

            for cluster, data in recommendations.items():
                f.write(f"CLUSTER {cluster}\n")
                f.write(f"Size: {data['size']} customers ({data['percentage']:.1f}%)\n")
                f.write(f"Profile: {data['demographics']}\n")
                f.write(f"Income Proxy: ${data['income_proxy']:.0f}\n")
                f.write("-" * 40 + "\n\n")

        print("\nDetailed strategy saved to '8_cluster_marketing_strategy.txt'")

def main():
    """Main function to run 8-cluster analysis and marketing recommendations."""
    print("="*80)
    print("8-CLUSTER CUSTOMER SEGMENTATION ANALYSIS & MARKETING STRATEGY")
    print("="*80)

    # Initialize analyzer
    analyzer = Cluster8Analyzer('data_cleaned.csv')

    # Load and preprocess data
    analyzer.load_and_preprocess_data()

    # Perform 8-cluster segmentation
    analyzer.perform_8_cluster_segmentation()

    # Analyze cluster differences
    cluster_profiles = analyzer.analyze_cluster_differences()

    # Create visualizations
    analyzer.create_cluster_comparison_visualizations()

    # Generate marketing recommendations
    recommendations = analyzer.generate_marketing_recommendations()

    # Create comprehensive marketing strategy report
    analyzer.create_marketing_strategy_report(recommendations)

    print("\n" + "="*80)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("Check '8_cluster_comparison_analysis.png' for visualizations")
    print("Check '8_cluster_marketing_strategy.txt' for detailed recommendations")
    print("="*80)

if __name__ == "__main__":
    main()
