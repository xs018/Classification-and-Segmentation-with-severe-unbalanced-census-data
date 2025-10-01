"""
Deep Neural Network for Census Income Classification
Using TensorFlow/Keras with advanced architecture and training techniques
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                           roc_curve, precision_recall_curve, average_precision_score,
                           f1_score, accuracy_score, precision_score, recall_score)

# Deep Learning libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks, optimizers, regularizers
from tensorflow.keras.utils import plot_model
import warnings
warnings.filterwarnings('ignore')

# For class imbalance
from imblearn.over_sampling import ADASYN

# Focal loss function
def focal_loss(alpha=0.25, gamma=2.0):
    """Focal loss for binary classification to handle class imbalance."""
    def focal_loss_fixed(y_true, y_pred):
        # Ensure y_true is float type to match y_pred
        y_true = tf.keras.backend.cast(y_true, 'float32')
        # Clip predictions to avoid log(0)
        y_pred = tf.keras.backend.clip(y_pred, tf.keras.backend.epsilon(), 1. - tf.keras.backend.epsilon())
        # Calculate cross entropy
        cross_entropy = -y_true * tf.keras.backend.log(y_pred)
        # Calculate focal loss
        loss = alpha * tf.keras.backend.pow(1 - y_pred, gamma) * cross_entropy
        return tf.keras.backend.mean(loss)
    return focal_loss_fixed

class DeepNeuralNetworkCensus:
    def __init__(self, data_file='data_cleaned.csv'):
        """Initialize the deep neural network classifier."""
        self.data_file = data_file
        self.df = None
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.model = None
        self.history = None
        self.feature_names = None

    def load_and_preprocess_data(self):
        """Load data and apply feature engineering."""
        print("Loading and preprocessing data for deep neural network...")

        # Load data
        self.df = pd.read_csv(self.data_file, na_values=['?'])
        print(f"Data loaded: {self.df.shape}")

        # Handle missing values
        for col in self.df.columns:
            if self.df[col].isnull().sum() > 0:
                if self.df[col].dtype == 'object':
                    mode_val = self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else 'Unknown'
                    self.df[col].fillna(mode_val, inplace=True)
                else:
                    median_val = self.df[col].median()
                    self.df[col].fillna(median_val, inplace=True)

        # Create target variable
        self.df['income_binary'] = (self.df['label'] == '50000+.').astype(int)

        # Apply feature engineering (same as enhanced model)
        self._apply_feature_engineering()

        # Prepare features
        self._prepare_features()

        print(f"Final feature set: {len(self.feature_names)} features")
        print(f"Training set: {self.X_train.shape}, Validation: {self.X_val.shape}, Test: {self.X_test.shape}")
        print(f"Class distribution - Train: {np.bincount(self.y_train)}, Val: {np.bincount(self.y_val)}, Test: {np.bincount(self.y_test)}")

    def _apply_feature_engineering(self):
        """Apply the same feature engineering as the enhanced model."""
        print("Applying advanced feature engineering...")

        # Education-Occupation Interaction
        self.df['education_occupation_interaction'] = (
            self.df['education'].astype(str) + "_" + self.df['major occupation code'].astype(str)
        )

        # Age-Education Score
        self.df['age_education_score'] = self.df['age'] * pd.factorize(self.df['education'])[0]

        # Work Intensity
        self.df['work_intensity'] = self.df['weeks worked in year'] * self.df['wage per hour']
        self.df['is_full_time_worker'] = (self.df['weeks worked in year'] >= 50).astype(int)
        self.df['high_wage_indicator'] = (self.df['wage per hour'] > self.df['wage per hour'].quantile(0.75)).astype(int)

        # Capital and Investment Features
        self.df['total_capital'] = self.df['capital gains'] + self.df['dividends from stocks']
        self.df['has_investments'] = (self.df['total_capital'] > 0).astype(int)
        self.df['investment_level'] = pd.cut(self.df['total_capital'],
                                           bins=[0, 1, 1000, 10000, float('inf')],
                                           labels=['None', 'Low', 'Medium', 'High'])

        # Professional Status
        professional_occupations = ['Executive admin and managerial', 'Professional specialty']
        self.df['is_professional'] = self.df['major occupation code'].isin(professional_occupations).astype(int)

        # Family Economics
        self.df['family_workers'] = self.df['num persons worked for employer']
        self.df['dual_income_family'] = (self.df['family_workers'] >= 2).astype(int)

        # Geographic Features
        self.df['is_native_born'] = (self.df['country of birth self'] == 'United-States').astype(int)

        # Education Hierarchy
        education_hierarchy = {
            'Children': 0, 'Less than 1st grade': 1, '1st 2nd 3rd or 4th grade': 2,
            '5th or 6th grade': 3, '7th and 8th grade': 4, '9th grade': 5,
            '10th grade': 6, '11th grade': 7, '12th grade no diploma': 8,
            'High school graduate': 9, 'Some college but no degree': 10,
            'Associates degree-occup /vocational': 11, 'Associates degree-academic program': 12,
            'Bachelors degree(BA AB BS)': 13, 'Masters degree(MA MS MEng MEd MSW MBA)': 14,
            'Prof school degree (MD DDS DVM LLB JD)': 15, 'Doctorate degree(PhD EdD)': 16
        }
        self.df['education_level_num'] = self.df['education'].map(education_hierarchy).fillna(0)
        self.df['has_college_degree'] = (self.df['education_level_num'] >= 13).astype(int)

        # Age Demographics
        self.df['age_group'] = pd.cut(self.df['age'],
                                    bins=[0, 25, 35, 45, 55, 65, 100],
                                    labels=['<25', '25-35', '35-45', '45-55', '55-65', '65+'])
        self.df['prime_earning_age'] = ((self.df['age'] >= 35) & (self.df['age'] <= 55)).astype(int)

        # Encode categorical variables
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col not in ['label', 'income_binary']]

        for col in categorical_cols:
            if col in self.df.columns:
                le = LabelEncoder()
                self.df[col + '_encoded'] = le.fit_transform(self.df[col].astype(str))
                self.label_encoders[col] = le

    def _prepare_features(self):
        """Prepare final feature set for neural network."""
        # Select features (same as enhanced model)
        numerical_cols = ['age', 'detailed industry recode', 'detailed occupation recode',
                         'wage per hour', 'capital gains', 'capital losses', 'dividends from stocks',
                         'num persons worked for employer', 'weeks worked in year', 'year',
                         'own business or self employed', 'veterans benefits', 'weight']

        encoded_cols = [col for col in self.df.columns if col.endswith('_encoded')]

        engineered_cols = ['education_level_num', 'age_education_score', 'work_intensity',
                          'is_full_time_worker', 'high_wage_indicator', 'total_capital',
                          'has_investments', 'is_professional', 'dual_income_family',
                          'is_native_born', 'has_college_degree', 'prime_earning_age']

        self.feature_names = []
        self.feature_names.extend([col for col in numerical_cols if col in self.df.columns])
        self.feature_names.extend(encoded_cols)
        self.feature_names.extend([col for col in engineered_cols if col in self.df.columns])

        # Prepare feature matrix
        X = self.df[self.feature_names]
        y = self.df['income_binary']

        # Split data
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=0.1, random_state=42, stratify=y
        )

        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
        )

        # Scale features
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_val = self.scaler.transform(self.X_val)
        self.X_test = self.scaler.transform(self.X_test)

        # Apply ADASYN to training data for class balance
        print("Applying ADASYN to balance training classes...")
        adasyn = ADASYN(random_state=42)
        self.X_train, self.y_train = adasyn.fit_resample(self.X_train, self.y_train)

        print(f"After ADASYN - Train classes: {np.bincount(self.y_train)}")

    def build_neural_network(self):
        """Build the deep neural network architecture."""
        print("Building deep neural network architecture...")

        # Clear any existing model
        tf.keras.backend.clear_session()

        # Input layer
        inputs = layers.Input(shape=(self.X_train.shape[1],), name='input_layer')

        # Hidden layers with batch normalization and dropout
        x = layers.Dense(128, kernel_regularizer=regularizers.l2(0.001))(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.3)(x)

        x = layers.Dense(64, kernel_regularizer=regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.2)(x)

        x = layers.Dense(32, kernel_regularizer=regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.1)(x)

        # Output layer
        outputs = layers.Dense(1, activation='sigmoid', name='output_layer')(x)

        # Create model
        self.model = models.Model(inputs=inputs, outputs=outputs, name='census_income_classifier')

        # Compile model
        optimizer = optimizers.Adam(learning_rate=0.001)
        self.model.compile(
            optimizer=optimizer,
            loss=focal_loss(alpha=0.25, gamma=2.0),
            metrics=[
                'accuracy',
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.AUC(name='pr_auc', curve='PR')
            ]
        )

        print("Model architecture:")
        self.model.summary()

        # Plot model architecture
        try:
            plot_model(self.model, to_file='neural_network_architecture.png',
                      show_shapes=True, show_layer_names=True, dpi=300)
            print("Model architecture saved as 'neural_network_architecture.png'")
        except:
            print("Could not save model architecture plot")

    def train_model(self, epochs=100, batch_size=64):
        """Train the neural network with callbacks."""
        print(f"Training neural network for {epochs} epochs...")

        # Callbacks
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            ),
            callbacks.ModelCheckpoint(
                'best_neural_network_model.h5',
                monitor='val_auc',
                mode='max',
                save_best_only=True,
                verbose=1
            )
        ]

        # Train model
        self.history = self.model.fit(
            self.X_train, self.y_train,
            validation_data=(self.X_val, self.y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks_list,
            verbose=1
        )

        print("Training completed!")

    def evaluate_model(self):
        """Evaluate the trained model comprehensively."""
        print("Evaluating neural network performance...")

        # Make predictions
        y_pred_proba = self.model.predict(self.X_test).flatten()
        y_pred = (y_pred_proba >= 0.5).astype(int)

        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred)
        auc_roc = roc_auc_score(self.y_test, y_pred_proba)
        auc_pr = average_precision_score(self.y_test, y_pred_proba)

        print("\nNeural Network Performance Metrics:")
        print("=" * 50)
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"AUC-ROC: {auc_roc:.4f}")
        print(f"AUC-PR: {auc_pr:.4f}")

        # Classification report
        print("\nDetailed Classification Report:")
        print(classification_report(self.y_test, y_pred, target_names=['Low Income', 'High Income']))

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc_roc': auc_roc,
            'auc_pr': auc_pr,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }

    def plot_training_history(self):
        """Plot training history and metrics."""
        print("Creating training history plots...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Neural Network Training History', fontsize=16)

        # Loss
        axes[0, 0].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Accuracy
        axes[0, 1].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 1].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # AUC-ROC
        axes[1, 0].plot(self.history.history['auc'], label='Training AUC-ROC')
        axes[1, 0].plot(self.history.history['val_auc'], label='Validation AUC-ROC')
        axes[1, 0].set_title('AUC-ROC')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('AUC-ROC')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        # AUC-PR
        axes[1, 1].plot(self.history.history['pr_auc'], label='Training AUC-PR')
        axes[1, 1].plot(self.history.history['val_pr_auc'], label='Validation AUC-PR')
        axes[1, 1].set_title('AUC-PR (Precision-Recall)')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('AUC-PR')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig('neural_network_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("Training history saved as 'neural_network_training_history.png'")

    def compare_with_lightgbm(self):
        """Compare neural network performance with LightGBM."""
        print("Comparing Neural Network with LightGBM performance...")

        # Load LightGBM results
        try:
            with open('enhanced_classification_results.json', 'r') as f:
                lgbm_results = json.load(f)
            lgbm_best = lgbm_results['best_model_info']

            print("\nPerformance Comparison")
            print("=" * 60)
            print("\nLightGBM (Best Model):")
            print(f"   F1-Score: {lgbm_best['optimized_f1']:.4f}")
            print(f"   Precision: {lgbm_best['precision']:.4f}")
            print(f"   Recall: {lgbm_best['recall']:.4f}")
            print(f"   AUC-ROC: {lgbm_best['auc_roc']:.4f}")

            # Get neural network results
            nn_results = self.evaluate_model()

            print("\nNeural Network:")
            print(f"   F1-Score: {nn_results['f1']:.4f}")
            print(f"   Precision: {nn_results['precision']:.4f}")
            print(f"   Recall: {nn_results['recall']:.4f}")
            print(f"   AUC-ROC: {nn_results['auc_roc']:.4f}")

            # Calculate differences
            f1_diff = nn_results['f1'] - lgbm_best['optimized_f1']
            print("\nComparison:")
            print(f"   F1-Score Difference: {f1_diff:+.4f}")
            if f1_diff > 0:
                print("   Neural Network outperforms LightGBM")
            elif f1_diff < 0:
                print("   LightGBM outperforms Neural Network")
            else:
                print("   Performance is equivalent")

        except FileNotFoundError:
            print("LightGBM results not found for comparison")

    def save_results(self):
        """Save neural network results."""
        print("Saving neural network results...")

        # Get final evaluation
        results = self.evaluate_model()

        # Save predictions
        predictions_df = pd.DataFrame({
            'actual': self.y_test,
            'predicted_probability': results['probabilities'],
            'predicted_class': results['predictions']
        })
        predictions_df.to_csv('neural_network_predictions.csv', index=False)

        # Save model summary
        model_summary = {
            'architecture': str(self.model.summary()),
            'final_metrics': results,
            'training_history': {
                'epochs_trained': len(self.history.history['loss']),
                'final_train_loss': self.history.history['loss'][-1],
                'final_val_loss': self.history.history['val_loss'][-1],
                'best_epoch': np.argmin(self.history.history['val_loss']) + 1
            }
        }

        import json
        with open('neural_network_results.json', 'w') as f:
            json.dump(model_summary, f, indent=2, default=str)

        print("Neural network results saved:")
        print("- neural_network_predictions.csv")
        print("- neural_network_results.json")
        print("- neural_network_training_history.png")
        print("- neural_network_architecture.png")
        print("- best_neural_network_model.h5")

    def run_complete_pipeline(self):
        """Run the complete deep neural network pipeline."""
        print("=" * 70)
        print("DEEP NEURAL NETWORK FOR CENSUS INCOME CLASSIFICATION")
        print("=" * 70)

        # Load and preprocess data
        self.load_and_preprocess_data()

        # Build model
        self.build_neural_network()

        # Train model
        self.train_model()

        # Plot training history
        self.plot_training_history()

        # Evaluate and compare
        self.compare_with_lightgbm()

        # Save results
        self.save_results()

        print("\n" + "=" * 70)
        print("DEEP NEURAL NETWORK PIPELINE COMPLETED!")
        print("=" * 70)

def main():
    """Main function to run the deep neural network."""
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)

    # Create and run neural network
    nn_classifier = DeepNeuralNetworkCensus()
    nn_classifier.run_complete_pipeline()

if __name__ == "__main__":
    main()
