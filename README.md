# Census Income Classification Pipeline

This repository contains a machine learning pipeline for predicting high-income individuals from census data, implementing advanced techniques for handling imbalanced classification.

## Prerequisites

- Python 3.8+
- Required packages: pandas, numpy, scikit-learn, matplotlib, seaborn, imbalanced-learn, xgboost, catboost, lightgbm, tensorflow

Install all dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn xgboost catboost lightgbm tensorflow
```

## Data Preparation

- Raw census data: `census-bureau.data`
- Preprocessed data: `data_cleaned.csv`
- Ensure all CSV files are in the project directory

## Execution Workflow

Run the scripts in the following sequence:

### 1. Exploratory Data Analysis
```bash
python EDA.py
```
**Purpose**: Performs comprehensive data exploration including:
- Class distribution analysis
- Missing value assessment
- Feature correlation analysis
- Statistical summaries
- Data visualization plots

### 2. Selected Models Classification (main code)
```bash
python enhanced_census_classification_selected_models.py
```
**Purpose**: Runs 7 optimized models with Bayesian hyperparameter tuning
- Input: `data_cleaned.csv`
- Advanced feature engineering
- Balanced dataset techniques (SMOTE, ADASYN, etc.)
- Hyperparameter optimization with 3-fold CV
- Threshold optimization for F1-score maximization
- Generates visualizations and results in `enhanced_classification_results_selected.json`

### note: step 3 and step 4 is not necessary, just a toy practice in the begginning
### 3. Comprehensive Models Classification (15 models)
```bash
python enhanced_census_classification_model.py
```
**Purpose**: Runs 15 classification models with comprehensive evaluation
- Same input: `data_cleaned.csv`
- More extensive model comparison
- Detailed performance analysis
- Generates `enhanced_classification_results.json`

### 4. Ensemble Learning
```bash
python ensemble_algorithms.py
```
**Purpose**: Combines multiple models into ensemble predictions
- Uses results from previous classification steps
- Implements bagging, boosting, and stacking ensembles
- Generates ensemble predictions and comparison metrics

### 5. Deep Neural Network (Advanced)
```bash
python deep_neural_network_census.py
```
**Purpose**: Trains deep neural networks for census income classification
- Uses TensorFlow/Keras with custom architecture
- Implements focal loss for imbalanced data handling
- Applies ADASYN oversampling to balance classes
- Includes regularization, batch normalization, and dropout layers
- Compares performance against LightGBM baseline
- Generates training history, architecture diagrams, and comprehensive results

## Output Files

### Classification Results
- `enhanced_classification_results_selected.json` - Selected models results
- `enhanced_classification_results.json` - Comprehensive models results
- `enhanced_predictions_selected.csv` - Best model predictions
- `enhanced_predictions.csv` - Comprehensive predictions

### Neural Network Results (Optional)
- `best_neural_network_model.h5` - Saved Keras model weights
- `neural_network_predictions.csv` - Neural network predictions
- `neural_network_results.json` - Training metrics and architecture summary
- `neural_network_training_history.png` - Training curves visualization
- `neural_network_architecture.png` - Network architecture diagram

### Visualizations (if enabled)
- Multiple PNG files with performance comparisons
- Feature importance plots
- ROC/PR curves
- Confusion matrices

### Segmentation
```bash
python segmentation_model.py
```
Generates customer clusters for marketing segmentation

## Key Features

- **Imbalanced data handling**: SMOTE, ADASYN, class weighting
- **Advanced models**: XGBoost, CatBoost, LightGBM integration
- **Hyperparameter optimization**: Bayesian tuning with cross-validation
- **Threshold optimization**: F1-score maximization for minority class
- **Ensemble methods**: Multiple ensemble strategies
- **Comprehensive evaluation**: F1-score, precision, recall, AUC metrics

## Performance Summary

The pipeline achieves state-of-the-art results for census income prediction:
- **Selected Models**: Best F1-score ~0.63 (LightGBM on Original dataset)
- **Comprehensive Evaluation**: 35 model-dataset combinations tested
- **Threshold Optimization**: 15-25% F1-score improvements possible
- **Business Impact**: 62% precision with 65% recall for high-income identification

## Notes

- Some models (XGBoost, CatBoost, LightGBM) require additional libraries and may be skipped if not available
- Long-running scripts may take 10-60 minutes depending on system resources
- Ensure adequate RAM for large dataset processing
- Results are saved to JSON and CSV files for further analysis

## Troubleshooting

- If Advanced ML libraries fail: Ensure `pip install xgboost catboost lightgbm`
- Memory issues: Try reducing dataset sample size or PCA components
- Long execution: Scripts implement parallel processing where possible
