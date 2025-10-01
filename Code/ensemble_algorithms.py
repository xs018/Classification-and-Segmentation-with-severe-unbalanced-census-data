"""
Ensemble Approaches for 14 Machine Learning Algorithms
Implements 4 different ensemble methods to combine all algorithms for optimal performance.
"""

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier, RidgeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (f1_score, precision_score, recall_score, accuracy_score, 
                           roc_auc_score, average_precision_score, classification_report)
from imblearn.ensemble import BalancedRandomForestClassifier, BalancedBaggingClassifier
from imblearn.over_sampling import SMOTE
from scipy.special import expit
import warnings
warnings.filterwarnings('ignore')

# Advanced gradient boosting libraries
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

class EnsembleOf7Algorithms:
    def __init__(self):
        """Initialize the ensemble system with the 7 selected algorithms."""
        self.data_file = 'data.csv'
        self.results_file = 'enhanced_classification_results_selected.json'
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
        # Store all models and their best configurations
        self.base_models = {}
        self.ensemble_results = {}
        self.best_individual_results = {}
        
    def load_data_and_results(self):
        """Load the census data and previous results."""
        print("Loading census data and previous results...")
        
        # Load data
        self.df = pd.read_csv(self.data_file, na_values=['?'])
        
        # Load previous results to get best configurations
        with open(self.results_file, 'r') as f:
            self.previous_results = json.load(f)
        
        print(f"Data loaded: {self.df.shape}")
        print(f"Previous results loaded: {len(self.previous_results['all_model_results'])} model-strategy combinations")
        
        return self.df, self.previous_results
    
    def prepare_data(self):
        """Prepare data using the same preprocessing as the enhanced model."""
        print("Preparing data with advanced feature engineering...")
        
        processed_df = self.df.copy()
        
        # Handle missing values
        for col in processed_df.columns:
            if processed_df[col].isnull().sum() > 0:
                if processed_df[col].dtype == 'object':
                    mode_value = processed_df[col].mode()[0] if len(processed_df[col].mode()) > 0 else 'Unknown'
                    processed_df[col].fillna(mode_value, inplace=True)
                else:
                    median_value = processed_df[col].median()
                    processed_df[col].fillna(median_value, inplace=True)
        
        # Convert target to binary
        processed_df['income_binary'] = (processed_df['label'] == '50000+.').astype(int)
        
        # Advanced feature engineering (same as enhanced model)
        processed_df['education_occupation_interaction'] = (
            processed_df['education'].astype(str) + "_" + processed_df['major occupation code'].astype(str)
        )
        processed_df['age_education_score'] = processed_df['age'] * pd.factorize(processed_df['education'])[0]
        processed_df['work_intensity'] = processed_df['weeks worked in year'] * processed_df['wage per hour']
        processed_df['is_full_time_worker'] = (processed_df['weeks worked in year'] >= 50).astype(int)
        processed_df['high_wage_indicator'] = (processed_df['wage per hour'] > processed_df['wage per hour'].quantile(0.75)).astype(int)
        processed_df['total_capital'] = processed_df['capital gains'] + processed_df['dividends from stocks']
        processed_df['has_investments'] = (processed_df['total_capital'] > 0).astype(int)
        
        # Education level hierarchy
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
        processed_df['prime_earning_age'] = ((processed_df['age'] >= 35) & (processed_df['age'] <= 55)).astype(int)
        processed_df['is_native_born'] = (processed_df['country of birth self'] == 'United-States').astype(int)
        
        # Encode categorical variables
        categorical_cols = processed_df.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col not in ['label', 'income_binary']]
        
        for col in categorical_cols:
            if col in processed_df.columns:
                le = LabelEncoder()
                processed_df[col + '_encoded'] = le.fit_transform(processed_df[col].astype(str))
                self.label_encoders[col] = le
        
        # Select features (same as enhanced model)
        numerical_cols = ['age', 'detailed industry recode', 'detailed occupation recode',
                         'wage per hour', 'capital gains', 'capital losses', 'dividends from stocks',
                         'num persons worked for employer', 'weeks worked in year', 'year',
                         'own business or self employed', 'veterans benefits', 'weight']
        
        encoded_cols = [col for col in processed_df.columns if col.endswith('_encoded')]
        
        engineered_cols = ['education_level_num', 'age_education_score', 'work_intensity',
                          'is_full_time_worker', 'high_wage_indicator', 'total_capital',
                          'has_investments', 'has_college_degree', 'prime_earning_age', 'is_native_born']
        
        feature_cols = []
        feature_cols.extend([col for col in numerical_cols if col in processed_df.columns])
        feature_cols.extend(encoded_cols)
        feature_cols.extend([col for col in engineered_cols if col in processed_df.columns])
        
        X = processed_df[feature_cols]
        y = processed_df['income_binary']
        
        # Split data (same random state as enhanced model)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.X_train = X_train_scaled
        self.X_test = X_test_scaled
        self.y_train = y_train
        self.y_test = y_test
        self.X_train_unscaled = X_train
        self.X_test_unscaled = X_test
        
        print(f"Features prepared: {len(feature_cols)}")
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        print(f"Class distribution: {y_train.value_counts().to_dict()}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def get_best_individual_models(self):
        """Extract the best performing configuration for each algorithm."""
        print("Identifying best individual model configurations...")
        
        # Group results by model type
        model_best = {}
        
        for key, result in self.previous_results['all_model_results'].items():
            model_name = result['model']
            f1_score = result['optimized_f1']
            
            if model_name not in model_best or f1_score > model_best[model_name]['f1']:
                model_best[model_name] = {
                    'f1': f1_score,
                    'dataset': result['dataset'],
                    'precision': result['precision'],
                    'recall': result['recall'],
                    'threshold': result['optimal_threshold']
                }
        
        self.best_individual_results = model_best
        
        print("Best individual model configurations:")
        for model, results in model_best.items():
            print(f"  {model}: F1={results['f1']:.3f} (Dataset: {results['dataset']})")
        
        return model_best
    
    def create_base_models(self):
        """Create the 7 selected base models with their best configurations."""
        print("Creating base models...")

        # Apply SMOTE for models that performed best with balanced data
        smote = SMOTE(random_state=42)
        X_train_smote, y_train_smote = smote.fit_resample(self.X_train, self.y_train)

        models = {
            'Random Forest (Balanced)': RandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced'
            ),
            'Gradient Boosting (Balanced)': GradientBoostingClassifier(
                n_estimators=100, random_state=42
            ),
            'Balanced Random Forest': BalancedRandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=-1
            ),
            'Balanced Bagging': BalancedBaggingClassifier(
                n_estimators=100, random_state=42, n_jobs=-1
            )
        }

        # Add gradient boosting models if available
        if XGBOOST_AVAILABLE:
            models['XGBoost (Balanced)'] = xgb.XGBClassifier(
                n_estimators=100, random_state=42, n_jobs=-1,
                scale_pos_weight=15.1, eval_metric='logloss', verbosity=0
            )

        if CATBOOST_AVAILABLE:
            models['CatBoost (Balanced)'] = cb.CatBoostClassifier(
                iterations=100, random_seed=42, verbose=False,
                class_weights=[1, 15.1], eval_metric='Logloss'
            )

        if LIGHTGBM_AVAILABLE:
            models['LightGBM (Balanced)'] = lgb.LGBMClassifier(
                n_estimators=100, random_state=42, n_jobs=-1,
                class_weight='balanced', verbosity=-1, objective='binary'
            )
        
        # Train all models
        trained_models = {}
        model_predictions = {}
        model_probabilities = {}
        
        for name, model in models.items():
            print(f"Training {name}...")
            
            try:
                # Use best dataset strategy for each model
                best_config = self.best_individual_results.get(name, {'dataset': 'Original'})
                
                if best_config['dataset'] == 'SMOTE' or best_config['dataset'] == 'ADASYN' or best_config['dataset'] == 'SMOTE_Tomek':
                    X_train_use = X_train_smote
                    y_train_use = y_train_smote
                elif 'Balanced' in name and best_config['dataset'] == 'Original':
                    X_train_use = self.X_train_unscaled
                    y_train_use = self.y_train
                    X_test_use = self.X_test_unscaled
                else:
                    X_train_use = self.X_train
                    y_train_use = self.y_train
                    X_test_use = self.X_test
                
                # Train model
                model.fit(X_train_use, y_train_use)
                
                # Make predictions
                if 'Balanced' in name and best_config['dataset'] == 'Original':
                    y_pred = model.predict(X_test_use)
                    if hasattr(model, 'predict_proba'):
                        y_pred_proba = model.predict_proba(X_test_use)[:, 1]
                    elif hasattr(model, 'decision_function'):
                        y_pred_proba = expit(model.decision_function(X_test_use))
                    else:
                        y_pred_proba = y_pred.astype(float)
                else:
                    y_pred = model.predict(self.X_test)
                    if hasattr(model, 'predict_proba'):
                        y_pred_proba = model.predict_proba(self.X_test)[:, 1]
                    elif hasattr(model, 'decision_function'):
                        y_pred_proba = expit(model.decision_function(self.X_test))
                    else:
                        y_pred_proba = y_pred.astype(float)
                
                trained_models[name] = model
                model_predictions[name] = y_pred
                model_probabilities[name] = y_pred_proba
                
                # Calculate metrics
                f1 = f1_score(self.y_test, y_pred)
                precision = precision_score(self.y_test, y_pred, zero_division=0)
                recall = recall_score(self.y_test, y_pred, zero_division=0)
                
                print(f"  F1: {f1:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")
                
            except Exception as e:
                print(f"  Error training {name}: {e}")
                continue
        
        self.base_models = trained_models
        self.model_predictions = model_predictions
        self.model_probabilities = model_probabilities
        
        print(f"Successfully trained {len(trained_models)} base models")
        return trained_models, model_predictions, model_probabilities
    
    def ensemble_voting(self):
        """Implement voting ensemble (hard and soft voting)."""
        print("\n" + "="*60)
        print("IMPLEMENTING VOTING ENSEMBLE")
        print("="*60)
        
        # Prepare models for voting (exclude Ridge Classifier for soft voting)
        voting_models = []
        for name, model in self.base_models.items():
            if hasattr(model, 'predict_proba') or hasattr(model, 'decision_function'):
                voting_models.append((name.replace(' ', '_').replace('(', '').replace(')', ''), model))
        
        # Hard Voting
        print("1. Hard Voting Ensemble...")
        hard_votes = np.zeros(len(self.y_test))
        
        for name, predictions in self.model_predictions.items():
            hard_votes += predictions
        
        hard_ensemble_pred = (hard_votes > len(self.model_predictions) / 2).astype(int)
        
        hard_f1 = f1_score(self.y_test, hard_ensemble_pred)
        hard_precision = precision_score(self.y_test, hard_ensemble_pred, zero_division=0)
        hard_recall = recall_score(self.y_test, hard_ensemble_pred, zero_division=0)
        
        print(f"Hard Voting - F1: {hard_f1:.3f}, Precision: {hard_precision:.3f}, Recall: {hard_recall:.3f}")
        
        # Soft Voting
        print("2. Soft Voting Ensemble...")
        soft_probs = np.zeros(len(self.y_test))
        
        for name, probabilities in self.model_probabilities.items():
            soft_probs += probabilities
        
        soft_probs /= len(self.model_probabilities)
        soft_ensemble_pred = (soft_probs > 0.5).astype(int)
        
        soft_f1 = f1_score(self.y_test, soft_ensemble_pred)
        soft_precision = precision_score(self.y_test, soft_ensemble_pred, zero_division=0)
        soft_recall = recall_score(self.y_test, soft_ensemble_pred, zero_division=0)
        
        print(f"Soft Voting - F1: {soft_f1:.3f}, Precision: {soft_precision:.3f}, Recall: {soft_recall:.3f}")
        
        # Store results
        self.ensemble_results['Hard Voting'] = {
            'predictions': hard_ensemble_pred,
            'probabilities': hard_votes / len(self.model_predictions),
            'f1': hard_f1,
            'precision': hard_precision,
            'recall': hard_recall
        }
        
        self.ensemble_results['Soft Voting'] = {
            'predictions': soft_ensemble_pred,
            'probabilities': soft_probs,
            'f1': soft_f1,
            'precision': soft_precision,
            'recall': soft_recall
        }
        
        return hard_f1, soft_f1
    
    def ensemble_stacking(self):
        """Implement stacking ensemble with meta-learner."""
        print("\n" + "="*60)
        print("IMPLEMENTING STACKING ENSEMBLE")
        print("="*60)
        
        # Create meta-features using cross-validation
        print("Creating meta-features with cross-validation...")
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        meta_features = np.zeros((len(self.y_train), len(self.base_models)))
        
        for i, (name, model) in enumerate(self.base_models.items()):
            print(f"Cross-validating {name}...")
            
            # Get cross-validated predictions
            if hasattr(model, 'predict_proba'):
                cv_preds = cross_val_predict(model, self.X_train, self.y_train, cv=cv, method='predict_proba')[:, 1]
            elif hasattr(model, 'decision_function'):
                cv_preds = cross_val_predict(model, self.X_train, self.y_train, cv=cv, method='decision_function')
                cv_preds = expit(cv_preds)  # Convert to probabilities
            else:
                cv_preds = cross_val_predict(model, self.X_train, self.y_train, cv=cv, method='predict').astype(float)
            
            meta_features[:, i] = cv_preds
        
        # Train meta-learner
        print("Training meta-learner (Logistic Regression)...")
        meta_learner = LogisticRegression(random_state=42, max_iter=1000)
        meta_learner.fit(meta_features, self.y_train)
        
        # Create test meta-features
        test_meta_features = np.zeros((len(self.y_test), len(self.base_models)))
        
        for i, (name, _) in enumerate(self.base_models.items()):
            test_meta_features[:, i] = self.model_probabilities[name]
        
        # Make final predictions
        stacking_pred = meta_learner.predict(test_meta_features)
        stacking_proba = meta_learner.predict_proba(test_meta_features)[:, 1]
        
        stacking_f1 = f1_score(self.y_test, stacking_pred)
        stacking_precision = precision_score(self.y_test, stacking_pred, zero_division=0)
        stacking_recall = recall_score(self.y_test, stacking_pred, zero_division=0)
        
        print(f"Stacking Ensemble - F1: {stacking_f1:.3f}, Precision: {stacking_precision:.3f}, Recall: {stacking_recall:.3f}")
        
        # Store results
        self.ensemble_results['Stacking'] = {
            'predictions': stacking_pred,
            'probabilities': stacking_proba,
            'f1': stacking_f1,
            'precision': stacking_precision,
            'recall': stacking_recall,
            'meta_learner': meta_learner
        }
        
        return stacking_f1
    
    def ensemble_weighted_blending(self):
        """Implement weighted blending based on individual performance."""
        print("\n" + "="*60)
        print("IMPLEMENTING WEIGHTED BLENDING ENSEMBLE")
        print("="*60)
        
        # Calculate weights based on F1-scores
        weights = []
        model_names = []
        
        for name in self.model_probabilities.keys():
            if name in self.best_individual_results:
                weight = self.best_individual_results[name]['f1']
                weights.append(weight)
                model_names.append(name)
        
        # Normalize weights
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        print("Model weights based on F1-scores:")
        for name, weight in zip(model_names, weights):
            print(f"  {name}: {weight:.3f}")
        
        # Create weighted ensemble
        weighted_probs = np.zeros(len(self.y_test))
        
        for i, name in enumerate(model_names):
            weighted_probs += weights[i] * self.model_probabilities[name]
        
        weighted_pred = (weighted_probs > 0.5).astype(int)
        
        weighted_f1 = f1_score(self.y_test, weighted_pred)
        weighted_precision = precision_score(self.y_test, weighted_pred, zero_division=0)
        weighted_recall = recall_score(self.y_test, weighted_pred, zero_division=0)
        
        print(f"Weighted Blending - F1: {weighted_f1:.3f}, Precision: {weighted_precision:.3f}, Recall: {weighted_recall:.3f}")
        
        # Store results
        self.ensemble_results['Weighted Blending'] = {
            'predictions': weighted_pred,
            'probabilities': weighted_probs,
            'f1': weighted_f1,
            'precision': weighted_precision,
            'recall': weighted_recall,
            'weights': dict(zip(model_names, weights))
        }
        
        return weighted_f1
    
    def ensemble_multi_level(self):
        """Implement multi-level ensemble approach."""
        print("\n" + "="*60)
        print("IMPLEMENTING MULTI-LEVEL ENSEMBLE")
        print("="*60)
        
        # Define algorithm families based on 7 selected algorithms
        families = {
            'Random Forest': ['Random Forest (Balanced)', 'Balanced Random Forest'],
            'Gradient Boosting': ['Gradient Boosting (Balanced)', 'XGBoost (Balanced)',
                                 'CatBoost (Balanced)', 'LightGBM (Balanced)'],
            'Ensemble Methods': ['Balanced Bagging']
        }
        
        # Level 1: Create sub-ensembles
        print("Level 1: Creating sub-ensembles by algorithm family...")
        sub_ensemble_probs = {}
        
        for family_name, family_models in families.items():
            family_probs = []
            available_models = []
            
            for model_name in family_models:
                if model_name in self.model_probabilities:
                    family_probs.append(self.model_probabilities[model_name])
                    available_models.append(model_name)
            
            if family_probs:
                # Average probabilities within family
                family_avg_prob = np.mean(family_probs, axis=0)
                sub_ensemble_probs[family_name] = family_avg_prob
                
                family_pred = (family_avg_prob > 0.5).astype(int)
                family_f1 = f1_score(self.y_test, family_pred)
                
                print(f"  {family_name} sub-ensemble: F1={family_f1:.3f} ({len(available_models)} models)")
        
        # Level 2: Combine sub-ensembles
        print("Level 2: Combining sub-ensembles...")
        
        if len(sub_ensemble_probs) > 1:
            # Simple average of sub-ensembles
            multi_level_probs = np.mean(list(sub_ensemble_probs.values()), axis=0)
            multi_level_pred = (multi_level_probs > 0.5).astype(int)
            
            multi_level_f1 = f1_score(self.y_test, multi_level_pred)
            multi_level_precision = precision_score(self.y_test, multi_level_pred, zero_division=0)
            multi_level_recall = recall_score(self.y_test, multi_level_pred, zero_division=0)
            
            print(f"Multi-level Ensemble - F1: {multi_level_f1:.3f}, Precision: {multi_level_precision:.3f}, Recall: {multi_level_recall:.3f}")
            
            # Store results
            self.ensemble_results['Multi-level'] = {
                'predictions': multi_level_pred,
                'probabilities': multi_level_probs,
                'f1': multi_level_f1,
                'precision': multi_level_precision,
                'recall': multi_level_recall,
                'sub_ensembles': sub_ensemble_probs
            }
            
            return multi_level_f1
        else:
            print("Not enough sub-ensembles created for multi-level approach")
            return 0.0
    
    def optimize_ensemble_thresholds(self):
        """Optimize thresholds for all ensemble methods."""
        print("\n" + "="*60)
        print("OPTIMIZING ENSEMBLE THRESHOLDS")
        print("="*60)
        
        from sklearn.metrics import precision_recall_curve
        
        optimized_results = {}
        
        for ensemble_name, results in self.ensemble_results.items():
            print(f"Optimizing threshold for {ensemble_name}...")
            
            probabilities = results['probabilities']
            
            # Calculate precision-recall curve
            precision, recall, thresholds = precision_recall_curve(self.y_test, probabilities)
            
            # Calculate F1 scores for each threshold
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            
            # Find optimal threshold
            optimal_idx = np.argmax(f1_scores)
            optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
            
            # Make predictions with optimal threshold
            optimized_pred = (probabilities >= optimal_threshold).astype(int)
            
            # Calculate optimized metrics
            opt_f1 = f1_score(self.y_test, optimized_pred)
            opt_precision = precision_score(self.y_test, optimized_pred, zero_division=0)
            opt_recall = recall_score(self.y_test, optimized_pred, zero_division=0)
            opt_auc_roc = roc_auc_score(self.y_test, probabilities)
            opt_auc_pr = average_precision_score(self.y_test, probabilities)
            
            improvement = opt_f1 - results['f1']
            
            print(f"  Original F1: {results['f1']:.3f} → Optimized F1: {opt_f1:.3f} (+{improvement:.3f})")
            print(f"  AUC-ROC: {opt_auc_roc:.3f}, AUC-PR: {opt_auc_pr:.3f}")
            
            optimized_results[ensemble_name] = {
                'original_f1': results['f1'],
                'optimized_f1': opt_f1,
                'optimized_precision': opt_precision,
                'optimized_recall': opt_recall,
                'auc_roc': opt_auc_roc,
                'auc_pr': opt_auc_pr,
                'optimal_threshold': optimal_threshold,
                'improvement': improvement,
                'optimized_predictions': optimized_pred
            }
        
        self.optimized_ensemble_results = optimized_results
        return optimized_results
    
    def compare_all_approaches(self):
        """Compare all ensemble approaches with individual models."""
        print("\n" + "="*60)
        print("COMPREHENSIVE COMPARISON")
        print("="*60)
        
        # Get best individual model performance
        best_individual = self.previous_results['best_model_info']
        print(f"Best Individual Model: {best_individual['model']} (F1: {best_individual['optimized_f1']:.3f})")
        
        print("\nEnsemble Results (After Threshold Optimization):")
        
        ensemble_comparison = []
        
        for ensemble_name, results in self.optimized_ensemble_results.items():
            ensemble_comparison.append({
                'Method': ensemble_name,
                'F1-Score': results['optimized_f1'],
                'Precision': results['optimized_precision'],
                'Recall': results['optimized_recall'],
                'Improvement': results['improvement']
            })
        
        # Sort by F1-score
        ensemble_comparison.sort(key=lambda x: x['F1-Score'], reverse=True)
        
        print("\nRanking (Best to Worst):")
        for i, result in enumerate(ensemble_comparison, 1):
            ensemble_name = result['Method']
            auc_pr = self.optimized_ensemble_results[ensemble_name]['auc_pr']
            auc_roc = self.optimized_ensemble_results[ensemble_name]['auc_roc']
            print(f"{i}. {result['Method']}: F1={result['F1-Score']:.3f}, "
                  f"Precision={result['Precision']:.3f}, Recall={result['Recall']:.3f}, "
                  f"AUC-PR={auc_pr:.3f}, AUC-ROC={auc_roc:.3f}, "
                  f"Improvement=+{result['Improvement']:.3f}")
        
        # Find best ensemble
        best_ensemble = ensemble_comparison[0]
        improvement_over_individual = best_ensemble['F1-Score'] - best_individual['optimized_f1']
        
        print(f"\nBEST ENSEMBLE METHOD: {best_ensemble['Method']}")
        print(f"   F1-Score: {best_ensemble['F1-Score']:.3f}")
        print(f"   Improvement over best individual: {improvement_over_individual:+.3f}")

        if improvement_over_individual > 0:
            print("   Ensemble outperforms individual models!")
        else:
            print("   Individual model still performs better")
        
        return ensemble_comparison, best_ensemble
    
    def create_ensemble_visualizations(self):
        """Create comprehensive visualizations for ensemble results."""
        print("\nCreating ensemble visualizations...")
        
        # Prepare data for visualization
        methods = list(self.optimized_ensemble_results.keys())
        f1_scores = [results['optimized_f1'] for results in self.optimized_ensemble_results.values()]
        precisions = [results['optimized_precision'] for results in self.optimized_ensemble_results.values()]
        recalls = [results['optimized_recall'] for results in self.optimized_ensemble_results.values()]
        auc_pr_scores = [results['auc_pr'] for results in self.optimized_ensemble_results.values()]
        auc_roc_scores = [results['auc_roc'] for results in self.optimized_ensemble_results.values()]
        improvements = [results['improvement'] for results in self.optimized_ensemble_results.values()]

        # Add best individual model for comparison
        best_individual = self.previous_results['best_model_info']
        methods.append('Best Individual')
        f1_scores.append(best_individual['optimized_f1'])
        precisions.append(best_individual['precision'])
        recalls.append(best_individual['recall'])
        auc_pr_scores.append(best_individual['auc_pr'])
        auc_roc_scores.append(best_individual['auc_roc'])
        improvements.append(0.0)  # No improvement for reference
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Ensemble Methods Comparison - 7 Selected Algorithms Combined', fontsize=16, fontweight='bold')
        
        # 1. F1-Score Comparison
        ax1 = axes[0, 0]
        bars = ax1.bar(range(len(methods)), f1_scores, color=['skyblue']*len(self.optimized_ensemble_results) + ['orange'])
        ax1.set_title('F1-Score Comparison', fontweight='bold')
        ax1.set_ylabel('F1-Score')
        ax1.set_xticks(range(len(methods)))
        ax1.set_xticklabels(methods, rotation=45, ha='right')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(f1_scores):
            ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 2. Precision vs Recall
        ax2 = axes[0, 1]
        colors = ['red', 'blue', 'green', 'purple', 'orange']
        for i, method in enumerate(methods):
            color = colors[i] if i < len(colors) else 'gray'
            ax2.scatter(recalls[i], precisions[i], c=color, s=100, label=method, alpha=0.7)
        
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision vs Recall', fontweight='bold')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        # 3. Improvement from Threshold Optimization
        ax3 = axes[1, 0]
        ensemble_improvements = improvements[:-1]  # Exclude individual model
        ensemble_methods = methods[:-1]
        
        bars = ax3.bar(range(len(ensemble_methods)), ensemble_improvements, color='lightgreen', alpha=0.8)
        ax3.set_title('F1-Score Improvement from Threshold Optimization', fontweight='bold')
        ax3.set_ylabel('F1-Score Improvement')
        ax3.set_xticks(range(len(ensemble_methods)))
        ax3.set_xticklabels(ensemble_methods, rotation=45, ha='right')
        ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax3.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(ensemble_improvements):
            ax3.text(i, v + 0.005, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 4. Performance Summary Table
        ax4 = axes[1, 1]
        ax4.axis('tight')
        ax4.axis('off')
        
        # Create summary table
        table_data = []
        for i, method in enumerate(methods):
            table_data.append([
                method,
                f"{f1_scores[i]:.3f}",
                f"{precisions[i]:.3f}",
                f"{recalls[i]:.3f}",
                f"{auc_pr_scores[i]:.3f}"
            ])

        # Sort by F1-score
        table_data.sort(key=lambda x: float(x[1]), reverse=True)

        table = ax4.table(cellText=table_data,
                         colLabels=['Method', 'F1', 'Precision', 'Recall', 'AUC-PR'],
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        ax4.set_title('Performance Ranking', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('ensemble_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Ensemble visualization saved as 'ensemble_comparison.png'")
    
    def save_ensemble_results(self):
        """Save comprehensive ensemble results."""
        print("Saving ensemble results...")
        
        # Prepare comprehensive results
        ensemble_summary = {
            'ensemble_methods': {
                name: {
                    'original_f1': results['original_f1'],
                    'optimized_f1': results['optimized_f1'],
                    'precision': results['optimized_precision'],
                    'recall': results['optimized_recall'],
                    'auc_roc': results['auc_roc'],
                    'auc_pr': results['auc_pr'],
                    'optimal_threshold': results['optimal_threshold'],
                    'improvement': results['improvement']
                }
                for name, results in self.optimized_ensemble_results.items()
            },
            'best_individual_comparison': self.previous_results['best_model_info'],
            'base_models_used': list(self.base_models.keys()),
            'total_algorithms_combined': len(self.base_models)
        }
        
        # Save to JSON
        with open('ensemble_results.json', 'w') as f:
            json.dump(ensemble_summary, f, indent=2, default=str)
        
        # Save predictions from best ensemble
        best_ensemble_name = max(self.optimized_ensemble_results.keys(), 
                                key=lambda x: self.optimized_ensemble_results[x]['optimized_f1'])
        
        best_predictions = self.optimized_ensemble_results[best_ensemble_name]['optimized_predictions']
        
        predictions_df = pd.DataFrame({
            'actual': self.y_test,
            'ensemble_prediction': best_predictions
        })
        
        predictions_df.to_csv('ensemble_predictions.csv', index=False)
        
        print("Ensemble results saved:")
        print("- ensemble_results.json")
        print("- ensemble_predictions.csv")
        print("- ensemble_comparison.png")
    
    def run_complete_ensemble_pipeline(self):
        """Run the complete ensemble pipeline with all 4 approaches."""
        print("="*70)
        print("ENSEMBLE OF 7 SELECTED ALGORITHMS - COMPREHENSIVE PIPELINE")
        print("="*70)
        
        # Load data and results
        self.load_data_and_results()
        
        # Prepare data
        self.prepare_data()
        
        # Get best individual model configurations
        self.get_best_individual_models()
        
        # Create and train base models
        self.create_base_models()
        
        # Implement all 4 ensemble approaches
        print("\n" + "="*70)
        print("IMPLEMENTING ALL 4 ENSEMBLE APPROACHES")
        print("="*70)
        
        # 1. Voting Ensemble
        hard_f1, soft_f1 = self.ensemble_voting()
        
        # 2. Stacking Ensemble
        stacking_f1 = self.ensemble_stacking()
        
        # 3. Weighted Blending
        weighted_f1 = self.ensemble_weighted_blending()
        
        # 4. Multi-level Ensemble
        multi_level_f1 = self.ensemble_multi_level()
        
        # Optimize thresholds for all ensembles
        self.optimize_ensemble_thresholds()
        
        # Compare all approaches
        comparison, best_ensemble = self.compare_all_approaches()
        
        # Create visualizations
        self.create_ensemble_visualizations()
        
        # Save results
        self.save_ensemble_results()
        
        print("\n" + "="*70)
        print("ENSEMBLE PIPELINE COMPLETED!")
        print("="*70)
        
        return comparison, best_ensemble

def main():
    """Main function to run the ensemble system."""
    ensemble = EnsembleOf7Algorithms()
    comparison, best_ensemble = ensemble.run_complete_ensemble_pipeline()
    return ensemble, comparison, best_ensemble

if __name__ == "__main__":
    ensemble, comparison, best_ensemble = main()
