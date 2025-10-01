"""
Enhanced Census Income Classification Model with Imbalanced Data Handling
Take-Home Project: Advanced techniques for improving F1-score, precision, and recall

This script implements multiple strategies to handle class imbalance and improve
model performance on the minority class (high-income individuals).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier, RidgeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

# Advanced gradient boosting libraries
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not available. Install with: pip install catboost")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM not available. Install with: pip install lightgbm")

# Neural networks and weighted loss functions
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import backend as K
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available. Install with: pip install tensorflow")

# PyTorch for advanced methods
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch not available. Install with: pip install torch")
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, roc_curve,
                           precision_recall_curve, average_precision_score, f1_score,
                           accuracy_score, precision_score, recall_score, make_scorer)

# Imbalanced learning libraries
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.ensemble import BalancedRandomForestClassifier, BalancedBaggingClassifier
from imblearn.pipeline import Pipeline as ImbPipeline

import warnings
warnings.filterwarnings('ignore')

class EnhancedCensusIncomeClassifier:
    def __init__(self):
        """Initialize the enhanced classifier with imbalanced data handling."""
        self.data_file = 'data_cleaned.csv'
        self.df = None
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.sample_weights_train = None
        self.sample_weights_test = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.models = {}
        self.balanced_models = {}
        self.best_model = None
        self.optimal_thresholds = {}
        
    def load_data(self):
        """Load and prepare the census data."""
        print("Loading census data...")
        try:
            self.df = pd.read_csv(self.data_file, na_values=['?'])
            print(f"Data loaded successfully. Shape: {self.df.shape}")

            # Basic validation
            if self.df.empty:
                raise ValueError("Loaded dataset is empty")

            if 'label' not in self.df.columns:
                raise ValueError("Dataset missing required 'label' column")

            return self.df

        except FileNotFoundError:
            raise FileNotFoundError(f"Data file '{self.data_file}' not found. Please ensure the file exists.")
        except Exception as e:
            raise RuntimeError(f"Error loading data: {e}")
    
    def explore_data(self):
        """Perform comprehensive data exploration with focus on class imbalance."""
        print("\n" + "="*70)
        print("ENHANCED DATA EXPLORATION - IMBALANCE ANALYSIS")
        print("="*70)
        
        print(f"Dataset shape: {self.df.shape}")
        print(f"Memory usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Target variable analysis
        print(f"\nTarget variable (label) distribution:")
        target_counts = self.df['label'].value_counts()
        print(target_counts)
        
        # Convert target to binary
        self.df['income_binary'] = (self.df['label'] == '50000+.').astype(int)
        binary_counts = self.df['income_binary'].value_counts().sort_index()
        low_income_count = binary_counts.get(0, 0)
        high_income_count = binary_counts.get(1, 0)
        
        print(f"\nBinary target distribution:")
        print(f"Low income (≤$50K): {low_income_count:,} ({low_income_count/len(self.df)*100:.1f}%)")
        print(f"High income (>$50K): {high_income_count:,} ({high_income_count/len(self.df)*100:.1f}%)")
        
        # Calculate imbalance ratio
        imbalance_ratio = low_income_count / high_income_count
        print(f"Imbalance ratio: {imbalance_ratio:.1f}:1 (majority:minority)")

        if imbalance_ratio > 10:
            print("Severe class imbalance detected - Advanced techniques required")
        elif imbalance_ratio > 5:
            print("Moderate class imbalance detected - Balancing techniques recommended")
        
        # Missing values analysis
        print(f"\nMissing values analysis:")
        missing_values = self.df.isnull().sum()
        missing_summary = missing_values[missing_values > 0]
        if len(missing_summary) > 0:
            print(f"Columns with missing values: {len(missing_summary)}")
            print(missing_summary.head(10))
        else:
            print("No missing values found")
        
        return self.df
    
    def advanced_feature_engineering(self):
        """Create advanced features specifically for minority class detection."""
        print("\n" + "="*70)
        print("ADVANCED FEATURE ENGINEERING FOR IMBALANCED DATA")
        print("="*70)
        
        processed_df = self.df.copy()
        
        # Handle missing values first
        print("Handling missing values...")
        for col in processed_df.columns:
            if processed_df[col].isnull().sum() > 0:
                if processed_df[col].dtype == 'object':
                    mode_value = processed_df[col].mode()[0] if len(processed_df[col].mode()) > 0 else 'Unknown'
                    processed_df[col].fillna(mode_value, inplace=True)
                else:
                    median_value = processed_df[col].median()
                    processed_df[col].fillna(median_value, inplace=True)
        
        print("Creating advanced features for high-income detection...")
        
        # 1. Education-Occupation Interactions (strong predictors of high income)
        processed_df['education_occupation_interaction'] = (
            processed_df['education'].astype(str) + "_" + processed_df['major occupation code'].astype(str)
        )
        
        # 2. Age-Education Combinations
        processed_df['age_education_score'] = processed_df['age'] * pd.factorize(processed_df['education'])[0]
        
        # 3. Work Intensity Features
        processed_df['work_intensity'] = processed_df['weeks worked in year'] * processed_df['wage per hour']
        processed_df['is_full_time_worker'] = (processed_df['weeks worked in year'] >= 50).astype(int)
        processed_df['high_wage_indicator'] = (processed_df['wage per hour'] > processed_df['wage per hour'].quantile(0.75)).astype(int)
        
        # 4. Capital and Investment Features
        processed_df['total_capital'] = processed_df['capital gains'] + processed_df['dividends from stocks']
        processed_df['has_investments'] = (processed_df['total_capital'] > 0).astype(int)
        processed_df['investment_level'] = pd.cut(processed_df['total_capital'], 
                                                bins=[0, 1, 1000, 10000, float('inf')], 
                                                labels=['None', 'Low', 'Medium', 'High'])
        
        # 5. Professional Status Indicators
        professional_occupations = ['Executive admin and managerial', 'Professional specialty']
        processed_df['is_professional'] = processed_df['major occupation code'].isin(professional_occupations).astype(int)
        
        # 6. Family Economic Status
        processed_df['family_workers'] = processed_df['num persons worked for employer']
        processed_df['dual_income_family'] = (processed_df['family_workers'] >= 2).astype(int)
        
        # 7. Geographic and Migration Features
        processed_df['is_native_born'] = (processed_df['country of birth self'] == 'United-States').astype(int)
        
        # 8. Education Level Hierarchy
        education_hierarchy = {
            'Children': 0, 'Less than 1st grade': 1, '1st 2nd 3rd or 4th grade': 2,
            '5th or 6th grade': 3, '7th and 8th grade': 4, '9th grade': 5,
            '10th grade': 6, '11th grade': 7, '12th grade no diploma': 8,
            'High school graduate': 9, 'Some college but no degree': 10,
            'Associates degree-occup /vocational': 11, 'Associates degree-academic program': 12,
            'Bachelors degree(BA AB BS)': 13, 'Masters degree(MA MS MEng MEd MSW MBA)': 14,
            'Prof school degree (MD DDS DVM LLB JD)': 15, 'Doctorate degree(PhD EdD)': 16
        }
        processed_df['education_level_num'] = processed_df['education'].map(education_hierarchy).fillna(0)
        processed_df['has_college_degree'] = (processed_df['education_level_num'] >= 13).astype(int)
        
        # 9. Age Groups with Economic Significance
        processed_df['age_group'] = pd.cut(processed_df['age'], 
                                         bins=[0, 25, 35, 45, 55, 65, 100], 
                                         labels=['<25', '25-35', '35-45', '45-55', '55-65', '65+'])
        processed_df['prime_earning_age'] = ((processed_df['age'] >= 35) & (processed_df['age'] <= 55)).astype(int)
        
        # Encode categorical variables
        print("Encoding categorical variables...")
        categorical_cols = processed_df.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col not in ['label', 'income_binary']]
        
        for col in categorical_cols:
            if col in processed_df.columns:
                le = LabelEncoder()
                processed_df[col + '_encoded'] = le.fit_transform(processed_df[col].astype(str))
                self.label_encoders[col] = le
        
        # Select comprehensive feature set
        feature_cols = []
        
        # Original numerical features (excluding weight, which will be used as sample weight)
        numerical_cols = ['age', 'detailed industry recode', 'detailed occupation recode',
                         'wage per hour', 'capital gains', 'capital losses', 'dividends from stocks',
                         'num persons worked for employer', 'weeks worked in year', 'year',
                         'own business or self employed', 'veterans benefits']
        feature_cols.extend([col for col in numerical_cols if col in processed_df.columns])
        
        # Encoded categorical features
        encoded_cols = [col for col in processed_df.columns if col.endswith('_encoded')]
        feature_cols.extend(encoded_cols)
        
        # Advanced engineered features
        engineered_cols = ['education_level_num', 'age_education_score', 'work_intensity',
                          'is_full_time_worker', 'high_wage_indicator', 'total_capital',
                          'has_investments', 'is_professional', 'dual_income_family',
                          'is_native_born', 'has_college_degree', 'prime_earning_age']
        feature_cols.extend([col for col in engineered_cols if col in processed_df.columns])
        
        # Prepare final dataset
        X = processed_df[feature_cols]
        y = processed_df['income_binary']
        
        print(f"Enhanced feature set: {len(feature_cols)} features")
        print(f"Target distribution: {y.value_counts().to_dict()}")
        
        # Store sample weights for proper statistical weighting
        sample_weights = processed_df['weight'].values

        return X, y, processed_df, sample_weights
    
    def prepare_balanced_datasets(self, X, y, sample_weights):
        """Prepare multiple balanced versions of the dataset."""

        print("\n" + "="*70)
        print("PREPARING BALANCED DATASETS")
        print("="*70)

        # Split data first
        X_train, X_test, y_train, y_test, sample_weights_train, sample_weights_test = train_test_split(
            X, y, sample_weights, test_size=0.2, random_state=42, stratify=y
        )

        print(f"Sample weights range: {sample_weights.min():.3f} - {sample_weights.max():.3f}")
        print(f"Training weights distribution: mean={sample_weights_train.mean():.3f}, std={sample_weights_train.std():.3f}")

        # Store weights
        self.sample_weights_train = sample_weights_train
        self.sample_weights_test = sample_weights_test

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print(f"Original training set: {X_train.shape}")
        print(f"Original class distribution: {pd.Series(y_train).value_counts().to_dict()}")
        
        # Prepare different balanced datasets
        balanced_datasets = {}
        
        # 1. SMOTE Oversampling
        print("\n1. Applying SMOTE oversampling...")
        smote = SMOTE(random_state=42, k_neighbors=5)
        X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
        balanced_datasets['SMOTE'] = (X_train_smote, y_train_smote, X_test_scaled, y_test)
        print(f"SMOTE balanced distribution: {pd.Series(y_train_smote).value_counts().to_dict()}")
        
        # 2. ADASYN (Adaptive Synthetic Sampling)
        print("\n2. Applying ADASYN...")
        try:
            adasyn = ADASYN(random_state=42)
            X_train_adasyn, y_train_adasyn = adasyn.fit_resample(X_train_scaled, y_train)
            balanced_datasets['ADASYN'] = (X_train_adasyn, y_train_adasyn, X_test_scaled, y_test)
            print(f"ADASYN balanced distribution: {pd.Series(y_train_adasyn).value_counts().to_dict()}")
        except Exception as e:
            print(f"ADASYN failed: {e}. Skipping ADASYN dataset.")
            # Remove from balanced_datasets if it was partially added
            balanced_datasets.pop('ADASYN', None)
        
        # 3. SMOTE + Tomek Links (Cleaning)
        print("\n3. Applying SMOTE + Tomek Links...")
        smote_tomek = SMOTETomek(random_state=42)
        X_train_smote_tomek, y_train_smote_tomek = smote_tomek.fit_resample(X_train_scaled, y_train)
        balanced_datasets['SMOTE_Tomek'] = (X_train_smote_tomek, y_train_smote_tomek, X_test_scaled, y_test)
        print(f"SMOTE+Tomek distribution: {pd.Series(y_train_smote_tomek).value_counts().to_dict()}")
        
        # 4. Random Undersampling
        print("\n4. Applying Random Undersampling...")
        undersampler = RandomUnderSampler(random_state=42)
        X_train_under, y_train_under = undersampler.fit_resample(X_train_scaled, y_train)
        balanced_datasets['Undersampling'] = (X_train_under, y_train_under, X_test_scaled, y_test)
        print(f"Undersampled distribution: {pd.Series(y_train_under).value_counts().to_dict()}")
        
        # Store original data for class weight methods
        balanced_datasets['Original'] = (X_train_scaled, y_train, X_test_scaled, y_test)
        
        # Store unscaled data for tree-based methods
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        
        return balanced_datasets
    
    def train_balanced_models(self, balanced_datasets):
        """Train models with different balancing strategies."""
        print("\n" + "="*70)
        print("TRAINING MODELS WITH BALANCED DATASETS")
        print("="*70)
        
        # Define model configurations (15 models total with SVC)
        model_configs = {
            'Random Forest (Balanced)': RandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced'
            ),
            'Gradient Boosting (Balanced)': GradientBoostingClassifier(
                n_estimators=100, random_state=42
            ),
            'Logistic Regression (Balanced)': LogisticRegression(
                random_state=42, max_iter=1000, class_weight='balanced'
            ),
            'SGD Classifier (Balanced)': SGDClassifier(
                random_state=42, max_iter=1000, class_weight='balanced',
                loss='log_loss', learning_rate='adaptive', eta0=0.01
            ),
            'Ridge Classifier (Balanced)': RidgeClassifier(
                random_state=42, class_weight='balanced', alpha=1.0
            ),
            'Extra Trees (Balanced)': ExtraTreesClassifier(
                n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced'
            ),
            'SVC (Balanced)': SVC(
                random_state=42, class_weight='balanced', probability=True, max_iter=1000
            ),
            'Gaussian Naive Bayes': GaussianNB(),
            'Linear Discriminant Analysis': LinearDiscriminantAnalysis(),
            'Quadratic Discriminant Analysis': QuadraticDiscriminantAnalysis(),
            'Balanced Random Forest': BalancedRandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=-1
            ),
            'Balanced Bagging': BalancedBaggingClassifier(
                n_estimators=100, random_state=42, n_jobs=-1
            )
        }
        
        # Add advanced gradient boosting models if available
        if XGBOOST_AVAILABLE:
            model_configs['XGBoost (Balanced)'] = xgb.XGBClassifier(
                n_estimators=100, random_state=42, n_jobs=-1,
                scale_pos_weight=15.1,  # Approximate imbalance ratio
                eval_metric='logloss', verbosity=0
            )
        
        if CATBOOST_AVAILABLE:
            model_configs['CatBoost (Balanced)'] = cb.CatBoostClassifier(
                iterations=100, random_seed=42, verbose=False,
                class_weights=[1, 15.1],  # Approximate imbalance ratio
                eval_metric='Logloss'
            )
        
        if LIGHTGBM_AVAILABLE:
            model_configs['LightGBM (Balanced)'] = lgb.LGBMClassifier(
                n_estimators=100, random_state=42, n_jobs=-1,
                class_weight='balanced', verbosity=-1,
                objective='binary'
            )
        
        results = {}
        
        # Test each balancing strategy
        for dataset_name, (X_train_bal, y_train_bal, X_test_bal, y_test_bal) in balanced_datasets.items():
            print(f"\n{'='*50}")
            print(f"TESTING WITH {dataset_name.upper()} DATASET")
            print(f"{'='*50}")
            
            dataset_results = {}
            
            for model_name, model in model_configs.items():
                print(f"\nTraining {model_name} with {dataset_name}...")
                
                try:
                    # Use scaled data consistently across all models and datasets
                    X_train_use = X_train_bal
                    X_test_use = X_test_bal
                    
                    # Train model with sample weights if supported and for original dataset
                    if hasattr(model, 'fit') and 'sample_weight' in model.fit.__code__.co_varnames and dataset_name == 'Original':
                        sample_weight_use = self.sample_weights_train
                        model.fit(X_train_use, y_train_bal, sample_weight=sample_weight_use)
                        print(f"Using sample weights for {model_name}")
                    else:
                        model.fit(X_train_use, y_train_bal)
                    
                    # Make predictions
                    y_pred = model.predict(X_test_use)
                    y_pred_proba = model.predict_proba(X_test_use)[:, 1]
                    
                    # Calculate comprehensive metrics
                    metrics = self.calculate_comprehensive_metrics(y_test_bal, y_pred, y_pred_proba)
                    
                    dataset_results[model_name] = {
                        'model': model,
                        'predictions': y_pred,
                        'probabilities': y_pred_proba,
                        **metrics
                    }
                    
                    print(f"Accuracy: {metrics['accuracy']:.4f}")
                    print(f"Precision: {metrics['precision']:.4f}")
                    print(f"Recall: {metrics['recall']:.4f}")
                    print(f"F1-Score: {metrics['f1']:.4f}")
                    print(f"AUC-ROC: {metrics['auc_roc']:.4f}")
                    print(f"AUC-PR: {metrics['auc_pr']:.4f}")
                    
                except Exception as e:
                    print(f"Error training {model_name}: {e}")
                    continue
            
            results[dataset_name] = dataset_results
        
        self.balanced_models = results
        return results
    
    def calculate_comprehensive_metrics(self, y_true, y_pred, y_pred_proba):
        """Calculate comprehensive evaluation metrics."""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'auc_roc': roc_auc_score(y_true, y_pred_proba),
            'auc_pr': average_precision_score(y_true, y_pred_proba)
        }
    
    def optimize_thresholds(self):
        """Optimize classification thresholds for best F1-score."""
        print("\n" + "="*70)
        print("OPTIMIZING CLASSIFICATION THRESHOLDS")
        print("="*70)
        
        best_results = {}
        
        for dataset_name, models in self.balanced_models.items():
            print(f"\nOptimizing thresholds for {dataset_name} dataset:")
            
            for model_name, model_data in models.items():
                y_pred_proba = model_data['probabilities']
                
                # Calculate precision-recall curve
                precision, recall, thresholds = precision_recall_curve(self.y_test, y_pred_proba)
                
                # Calculate F1 scores for each threshold
                f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
                
                # Find optimal threshold
                optimal_idx = np.argmax(f1_scores)
                optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
                optimal_f1 = f1_scores[optimal_idx]
                
                # Make predictions with optimal threshold
                y_pred_optimal = (y_pred_proba >= optimal_threshold).astype(int)
                
                # Calculate metrics with optimal threshold
                optimal_metrics = self.calculate_comprehensive_metrics(
                    self.y_test, y_pred_optimal, y_pred_proba
                )
                
                key = f"{dataset_name}_{model_name}"
                best_results[key] = {
                    'dataset': dataset_name,
                    'model': model_name,
                    'optimal_threshold': optimal_threshold,
                    'original_f1': model_data['f1'],
                    'optimized_f1': optimal_metrics['f1'],
                    'improvement': optimal_metrics['f1'] - model_data['f1'],
                    **optimal_metrics
                }
                
                print(f"{model_name}: Threshold={optimal_threshold:.3f}, "
                      f"F1: {model_data['f1']:.3f} → {optimal_metrics['f1']:.3f} "
                      f"(+{optimal_metrics['f1'] - model_data['f1']:.3f})")
        
        self.optimal_thresholds = best_results
        return best_results
    
    def find_best_model(self):
        """Find the best performing model across all strategies."""
        print("\n" + "="*70)
        print("SELECTING BEST MODEL")
        print("="*70)
        
        best_f1 = 0
        best_model_key = None
        
        for key, results in self.optimal_thresholds.items():
            if results['optimized_f1'] > best_f1:
                best_f1 = results['optimized_f1']
                best_model_key = key
        
        if best_model_key:
            self.best_model = self.optimal_thresholds[best_model_key]
            print(f"Best Model: {best_model_key}")
            print(f"Best F1-Score: {best_f1:.4f}")
            print(f"Precision: {self.best_model['precision']:.4f}")
            print(f"Recall: {self.best_model['recall']:.4f}")
            print(f"AUC-ROC: {self.best_model['auc_roc']:.4f}")
            print(f"AUC-PR: {self.best_model['auc_pr']:.4f}")
        
        return self.best_model
    
    def create_comprehensive_visualizations(self):
        """Create comprehensive visualizations comparing all approaches."""
        print("\nCreating comprehensive visualizations...")
        
        # Create a large figure with multiple subplots
        fig = plt.figure(figsize=(20, 16))
        
        # 1. F1-Score Comparison
        ax1 = plt.subplot(3, 3, 1)
        f1_scores = [results['optimized_f1'] for results in self.optimal_thresholds.values()]
        model_names = [f"{results['dataset']}\n{results['model']}" for results in self.optimal_thresholds.values()]
        
        bars = ax1.bar(range(len(f1_scores)), f1_scores, color='skyblue')
        ax1.set_title('F1-Score Comparison (All Models)', fontweight='bold')
        ax1.set_ylabel('F1-Score')
        ax1.set_xticks(range(len(model_names)))
        ax1.set_xticklabels(model_names, rotation=45, ha='right', fontsize=8)
        
        # Highlight best model
        best_idx = np.argmax(f1_scores)
        bars[best_idx].set_color('orange')
        
        # 2. Precision vs Recall Scatter
        ax2 = plt.subplot(3, 3, 2)
        precisions = [results['precision'] for results in self.optimal_thresholds.values()]
        recalls = [results['recall'] for results in self.optimal_thresholds.values()]
        
        scatter = ax2.scatter(recalls, precisions, c=f1_scores, cmap='viridis', s=100)
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision vs Recall (Color = F1-Score)', fontweight='bold')
        plt.colorbar(scatter, ax=ax2)
        
        # 3. AUC Comparison
        ax3 = plt.subplot(3, 3, 3)
        auc_roc = [results['auc_roc'] for results in self.optimal_thresholds.values()]
        auc_pr = [results['auc_pr'] for results in self.optimal_thresholds.values()]
        
        x = np.arange(len(model_names))
        width = 0.35
        ax3.bar(x - width/2, auc_roc, width, label='AUC-ROC', alpha=0.8)
        ax3.bar(x + width/2, auc_pr, width, label='AUC-PR', alpha=0.8)
        ax3.set_title('AUC Comparison', fontweight='bold')
        ax3.set_ylabel('AUC Score')
        ax3.set_xticks(x)
        ax3.set_xticklabels(model_names, rotation=45, ha='right', fontsize=8)
        ax3.legend()
        
        # 4. Improvement from Threshold Optimization
        ax4 = plt.subplot(3, 3, 4)
        improvements = [results['improvement'] for results in self.optimal_thresholds.values()]
        bars = ax4.bar(range(len(improvements)), improvements, color='lightgreen')
        ax4.set_title('F1-Score Improvement from Threshold Optimization', fontweight='bold')
        ax4.set_ylabel('F1-Score Improvement')
        ax4.set_xticks(range(len(model_names)))
        ax4.set_xticklabels(model_names, rotation=45, ha='right', fontsize=8)
        ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # 5. Best Model ROC Curve
        if self.best_model:
            ax5 = plt.subplot(3, 3, 5)
            # Get best model data
            dataset_name = self.best_model['dataset']
            model_name = self.best_model['model']
            
            if dataset_name in self.balanced_models and model_name in self.balanced_models[dataset_name]:
                y_pred_proba = self.balanced_models[dataset_name][model_name]['probabilities']
                fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
                
                ax5.plot(fpr, tpr, color='darkorange', lw=2, 
                        label=f'ROC curve (AUC = {self.best_model["auc_roc"]:.3f})')
                ax5.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                ax5.set_xlim([0.0, 1.0])
                ax5.set_ylim([0.0, 1.05])
                ax5.set_xlabel('False Positive Rate')
                ax5.set_ylabel('True Positive Rate')
                ax5.set_title(f'ROC Curve - Best Model\n{model_name}', fontweight='bold')
                ax5.legend(loc="lower right")
        
        # 6. Best Model Precision-Recall Curve
        if self.best_model:
            ax6 = plt.subplot(3, 3, 6)
            if dataset_name in self.balanced_models and model_name in self.balanced_models[dataset_name]:
                precision, recall, _ = precision_recall_curve(self.y_test, y_pred_proba)
                
                ax6.plot(recall, precision, color='blue', lw=2,
                        label=f'PR curve (AUC = {self.best_model["auc_pr"]:.3f})')
                ax6.set_xlabel('Recall')
                ax6.set_ylabel('Precision')
                ax6.set_title(f'Precision-Recall Curve - Best Model\n{model_name}', fontweight='bold')
                ax6.legend()
        
        # 7. Dataset Strategy Comparison
        ax7 = plt.subplot(3, 3, 7)
        dataset_f1_scores = {}
        for key, results in self.optimal_thresholds.items():
            dataset = results['dataset']
            if dataset not in dataset_f1_scores:
                dataset_f1_scores[dataset] = []
            dataset_f1_scores[dataset].append(results['optimized_f1'])
        
        dataset_means = {k: np.mean(v) for k, v in dataset_f1_scores.items()}
        ax7.bar(dataset_means.keys(), dataset_means.values(), color='lightcoral')
        ax7.set_title('Average F1-Score by Balancing Strategy', fontweight='bold')
        ax7.set_ylabel('Average F1-Score')
        ax7.tick_params(axis='x', rotation=45)
        
        # 8. Business Impact Analysis
        ax8 = plt.subplot(3, 3, 8)
        # Calculate business metrics
        total_high_income = self.y_test.sum()
        recalls = [results['recall'] for results in self.optimal_thresholds.values()]
        customers_identified = [recall * total_high_income for recall in recalls]
        
        ax8.bar(range(len(customers_identified)), customers_identified, color='gold')
        ax8.set_title('High-Income Customers Identified\n(Business Impact)', fontweight='bold')
        ax8.set_ylabel('Number of Customers')
        ax8.set_xticks(range(len(model_names)))
        ax8.set_xticklabels(model_names, rotation=45, ha='right', fontsize=8)
        
        # 9. Model Performance Summary Table
        ax9 = plt.subplot(3, 3, 9)
        ax9.axis('tight')
        ax9.axis('off')
        
        # Create summary table
        summary_data = []
        for key, results in self.optimal_thresholds.items():
            summary_data.append([
                f"{results['dataset'][:8]}",
                f"{results['model'][:15]}",
                f"{results['optimized_f1']:.3f}",
                f"{results['recall']:.3f}",
                f"{results['precision']:.3f}"
            ])
        
        table = ax9.table(cellText=summary_data,
                         colLabels=['Dataset', 'Model', 'F1', 'Recall', 'Precision'],
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.2, 1.5)
        ax9.set_title('Performance Summary', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('enhanced_classification_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Comprehensive visualization saved as 'enhanced_classification_results.png'")
    
    def generate_business_report(self):
        """Generate a business-focused report on model performance."""
        print("\n" + "="*70)
        print("BUSINESS IMPACT REPORT")
        print("="*70)
        
        if not self.best_model:
            print("No best model found. Please run the full pipeline first.")
            return
        
        total_customers = len(self.y_test)
        high_income_customers = self.y_test.sum()
        low_income_customers = total_customers - high_income_customers
        
        # Best model performance
        best_recall = self.best_model['recall']
        best_precision = self.best_model['precision']
        
        # Business calculations
        customers_correctly_identified = int(best_recall * high_income_customers)
        customers_missed = high_income_customers - customers_correctly_identified
        false_positives = int((1/best_precision - 1) * customers_correctly_identified) if best_precision > 0 else 0
        
        print(f"CUSTOMER BASE ANALYSIS:")
        print(f"- Total customers in test set: {total_customers:,}")
        print(f"- High-income customers (>$50K): {high_income_customers:,} ({high_income_customers/total_customers*100:.1f}%)")
        print(f"- Low-income customers (≤$50K): {low_income_customers:,} ({low_income_customers/total_customers*100:.1f}%)")
        
        print(f"\nBEST MODEL PERFORMANCE:")
        print(f"- Model: {self.best_model['model']} with {self.best_model['dataset']} dataset")
        print(f"- F1-Score: {self.best_model['optimized_f1']:.1%}")
        print(f"- Precision: {best_precision:.1%}")
        print(f"- Recall: {best_recall:.1%}")
        
        print(f"\nBUSINESS IMPACT:")
        print(f"- High-income customers correctly identified: {customers_correctly_identified:,} out of {high_income_customers:,}")
        print(f"- High-income customers missed: {customers_missed:,} ({customers_missed/high_income_customers*100:.1f}%)")
        print(f"- Marketing efficiency: {best_precision:.1%} of targeted customers are actually high-income")
        
        # Cost-benefit analysis (hypothetical)
        marketing_cost_per_customer = 50  # $50 per targeted customer
        revenue_per_high_income_customer = 500  # $500 average revenue
        
        total_marketing_cost = (customers_correctly_identified + false_positives) * marketing_cost_per_customer
        total_revenue = customers_correctly_identified * revenue_per_high_income_customer
        net_profit = total_revenue - total_marketing_cost
        
        print(f"\nHYPOTHETICAL COST-BENEFIT ANALYSIS:")
        print(f"- Marketing cost per customer: ${marketing_cost_per_customer}")
        print(f"- Revenue per high-income customer: ${revenue_per_high_income_customer}")
        print(f"- Total marketing cost: ${total_marketing_cost:,}")
        print(f"- Total revenue from identified customers: ${total_revenue:,}")
        print(f"- Net profit: ${net_profit:,}")
        print(f"- ROI: {(net_profit/total_marketing_cost)*100:.1f}%")
        
        return {
            'total_customers': total_customers,
            'high_income_customers': high_income_customers,
            'customers_identified': customers_correctly_identified,
            'customers_missed': customers_missed,
            'marketing_efficiency': best_precision,
            'net_profit': net_profit,
            'roi': (net_profit/total_marketing_cost)*100
        }
    
    def save_enhanced_results(self):
        """Save comprehensive results and model artifacts."""
        print("\nSaving enhanced results...")
        
        # Save detailed results
        results_summary = {
            'best_model_info': self.best_model,
            'all_model_results': self.optimal_thresholds,
            'business_impact': self.generate_business_report()
        }
        
        import json
        with open('enhanced_classification_results.json', 'w') as f:
            json.dump(results_summary, f, indent=2, default=str)
        
        # Save predictions from best model
        if self.best_model:
            dataset_name = self.best_model['dataset']
            model_name = self.best_model['model']
            
            if dataset_name in self.balanced_models and model_name in self.balanced_models[dataset_name]:
                predictions_df = pd.DataFrame({
                    'actual': self.y_test,
                    'predicted_probability': self.balanced_models[dataset_name][model_name]['probabilities'],
                    'predicted_class_default': self.balanced_models[dataset_name][model_name]['predictions'],
                    'predicted_class_optimized': (self.balanced_models[dataset_name][model_name]['probabilities'] >= 
                                                 self.best_model['optimal_threshold']).astype(int)
                })
                predictions_df.to_csv('enhanced_predictions.csv', index=False)
        
        print("Enhanced results saved:")
        print("- enhanced_classification_results.json")
        print("- enhanced_predictions.csv")
        print("- enhanced_classification_results.png")
    
    # ============ ADVANCED CLASSIFICATION METHODS ============

    def run_enhanced_pipeline(self):
        """Run the complete enhanced classification pipeline."""
        print("="*70)
        print("ENHANCED CENSUS INCOME CLASSIFICATION WITH IMBALANCED DATA HANDLING")
        print("="*70)

        # Load and explore data
        self.load_data()
        self.explore_data()

        # Advanced feature engineering
        X, y, processed_df, sample_weights = self.advanced_feature_engineering()

        # Use full dataset for comprehensive enhanced classification
        print("\n" + "="*70)
        print("FULL DATASET FOR ENHANCED CLASSIFICATION PIPELINE")
        print("="*70)

        print(f"Full dataset: {len(X)} samples ({len(X)} total records)")
        print(f"Feature set: {X.shape[1]} engineered features")
        print(f"Target distribution: {y.value_counts().to_dict()}")

        # Prepare balanced datasets using full data
        balanced_datasets = self.prepare_balanced_datasets(X, y, sample_weights)

        # Train models with different balancing strategies
        self.train_balanced_models(balanced_datasets)

        # Optimize thresholds
        self.optimize_thresholds()

        # Find best model
        self.find_best_model()

        # Create visualizations
        self.create_comprehensive_visualizations()

        # Generate business report
        business_impact = self.generate_business_report()

        # Save results
        self.save_enhanced_results()

        print("\n" + "="*70)
        print("ENHANCED CLASSIFICATION PIPELINE COMPLETED!")
        print("="*70)

        return self.best_model, business_impact

def main():
    """Main function to run the enhanced classification model."""
    classifier = EnhancedCensusIncomeClassifier()
    best_model, business_impact = classifier.run_enhanced_pipeline()
    return classifier, best_model, business_impact

if __name__ == "__main__":
    # Run the enhanced classification pipeline
    print("Starting enhanced census classification pipeline...")
    classifier, best_model, business_impact = main()

# Uncomment to run full pipeline instead:
# if __name__ == "__main__":
#     classifier, best_model, business_impact, weight_results = main()
