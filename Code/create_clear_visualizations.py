#!/usr/bin/env python3
"""
Create clear visualizations from enhanced_classification_results_selected.json
Generates 7 separate PNG files for better readability
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve

# Set style
plt.style.use('default')
sns.set_palette("husl")

def load_results():
    """Load the JSON results file"""
    with open('enhanced_classification_results_selected.json', 'r') as f:
        data = json.load(f)

    # Load predictions for best model curves
    predictions_df = pd.read_csv('enhanced_predictions_selected.csv')

    return data, predictions_df

def create_f1_comparison(data):
    """Create F1-score comparison bar chart"""
    results = data['all_model_results']
    model_keys = list(results.keys())
    f1_scores = [results[k]['optimized_f1'] for k in model_keys]

    # Create readable model names
    model_names = [f"{results[k]['dataset'][:8]}\n{results[k]['model'][:12]}" for k in model_keys]

    plt.figure(figsize=(20, 12))
    bars = plt.bar(range(len(f1_scores)), f1_scores, color='skyblue', alpha=0.8)

    # Highlight best model
    best_idx = np.argmax(f1_scores)
    bars[best_idx].set_color('orange')
    bars[best_idx].set_edgecolor('darkorange')
    bars[best_idx].set_linewidth(2)

    plt.title('F1-Score Comparison Across All Model-Dataset Combinations\n(Selected Models)', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Optimized F1-Score', fontsize=14)
    plt.xlabel('Model Configurations', fontsize=14)
    plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right', fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.ylim(min(f1_scores) - 0.02, max(f1_scores) + 0.02)
    plt.tight_layout()
    plt.savefig('enhanced_f1_comparison_clear.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_precision_recall_scatter(data):
    """Create precision vs recall scatter plot"""
    results = data['all_model_results']
    precisions = [results[k]['precision'] for k in results.keys()]
    recalls = [results[k]['recall'] for k in results.keys()]
    f1_scores = [results[k]['optimized_f1'] for k in results.keys()]
    model_names = [f"{results[k]['model'][:15]}" for k in results.keys()]

    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(recalls, precisions, c=f1_scores, cmap='viridis', s=100, alpha=0.8, edgecolors='black', linewidth=0.5)

    # Add colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('F1-Score', fontsize=12)

    # Add annotations for top performers
    sorted_indices = np.argsort(f1_scores)[::-1][:3]
    for idx in sorted_indices:
        plt.annotate(model_names[idx], (recalls[idx], precisions[idx]),
                    xytext=(5, 5), textcoords='offset points', fontsize=9)

    plt.title('Precision vs Recall Scatter Plot', fontsize=16, fontweight='bold')
    plt.xlabel('Recall', fontsize=14)
    plt.ylabel('Precision', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('enhanced_precision_recall_scatter_clear.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_auc_comparison(data):
    """Create AUC comparison with separate bar charts"""
    results = data['all_model_results']
    model_names = [f"{results[k]['dataset'][:8]}\n{results[k]['model'][:10]}" for k in results.keys()]
    auc_roc = [results[k]['auc_roc'] for k in results.keys()]
    auc_pr = [results[k]['auc_pr'] for k in results.keys()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    # AUC-ROC
    bars1 = ax1.bar(range(len(auc_roc)), auc_roc, color='lightblue', alpha=0.8)
    best_idx = np.argmax(auc_roc)
    bars1[best_idx].set_color('darkblue')

    ax1.set_title('AUC-ROC Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylabel('AUC-ROC Score', fontsize=12)
    ax1.set_xticks(range(len(model_names)))
    ax1.set_xticklabels(model_names, rotation=45, ha='right', fontsize=9)
    ax1.grid(True, alpha=0.3, axis='y')

    # AUC-PR
    bars2 = ax2.bar(range(len(auc_pr)), auc_pr, color='lightcoral', alpha=0.8)
    best_idx = np.argmax(auc_pr)
    bars2[best_idx].set_color('darkred')

    ax2.set_title('AUC-PR Comparison', fontsize=14, fontweight='bold')
    ax2.set_ylabel('AUC-PR Score', fontsize=12)
    ax2.set_xticks(range(len(model_names)))
    ax2.set_xticklabels(model_names, rotation=45, ha='right', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Area Under Curve (AUC) Comparisons', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('enhanced_auc_comparison_clear.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_threshold_improvement(data):
    """Create threshold optimization improvement chart"""
    results = data['all_model_results']
    model_names = [f"{results[k]['dataset'][:8]}\n{results[k]['model'][:10]}" for k in results.keys()]
    improvements = [results[k]['improvement'] for k in results.keys()]
    original_f1 = [results[k]['original_f1'] for k in results.keys()]
    optimized_f1 = [results[k]['optimized_f1'] for k in results.keys()]

    fig, ax1 = plt.subplots(figsize=(16, 10))

    bars = ax1.bar(range(len(improvements)), original_f1, color='lightgray', alpha=0.6, label='Original F1')
    ax1.bar(range(len(improvements)), improvements, bottom=original_f1, color='green', alpha=0.8, label='Improvement')

    # Add value labels
    for i, (orig, imp) in enumerate(zip(original_f1, improvements)):
        ax1.text(i, orig + imp + 0.01, f'{orig:.2f}→{orig+imp:.2f}', ha='center', va='bottom', fontsize=8)

    ax1.set_title('F1-Score Improvements from Threshold Optimization', fontsize=16, fontweight='bold')
    ax1.set_ylabel('F1-Score', fontsize=14)
    ax1.set_xlabel('Model Configurations', fontsize=14)
    ax1.set_xticks(range(len(model_names)))
    ax1.set_xticklabels(model_names, rotation=45, ha='right', fontsize=9)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig('enhanced_threshold_improvement_clear.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_strategy_comparison(data):
    """Create balancing strategy comparison"""
    results = data['all_model_results']

    # Group by dataset (balancing strategy)
    strategies = {}
    for k, v in results.items():
        strategy = v['dataset']
        if strategy not in strategies:
            strategies[strategy] = []
        strategies[strategy].append(v['optimized_f1'])

    strategy_names = list(strategies.keys())
    avg_f1 = [np.mean(strategies[s]) for s in strategy_names]
    std_f1 = [np.std(strategies[s]) for s in strategy_names]

    plt.figure(figsize=(12, 8))
    bars = plt.bar(range(len(avg_f1)), avg_f1, yerr=std_f1, capsize=5,
                   color=['lightblue', 'lightgreen', 'lightcoral', 'gold', 'lightgray'],
                   alpha=0.8, edgecolor='black', linewidth=1)

    # Add value labels
    for i, (avg, std) in enumerate(zip(avg_f1, std_f1)):
        plt.text(i, avg + std + 0.01, f'{avg:.3f}±{std:.3f}', ha='center', va='bottom')

    plt.title('Average F1-Score by Balancing Strategy', fontsize=16, fontweight='bold')
    plt.ylabel('Average Optimized F1-Score', fontsize=14)
    plt.xticks(range(len(strategy_names)), strategy_names, ha='center', fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')
    plt.ylim(min(avg_f1) - 0.05, max(avg_f1) + max(std_f1) + 0.05)

    # Add count of models
    for i, strategy in enumerate(strategy_names):
        count = len(strategies[strategy])
        plt.text(i, min(avg_f1) - 0.04, f'n={count}', ha='center', va='top', fontsize=10)

    plt.tight_layout()
    plt.savefig('enhanced_strategy_comparison_clear.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_best_model_curves(data, predictions_df):
    """Create ROC and PR curves for best model"""
    best_info = data['best_model_info']

    # Get predictions
    y_true = predictions_df['actual'].values
    y_proba = predictions_df['predicted_probability'].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # ROC Curve
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba)
    ax1.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {best_info["auc_roc"]:.3f})')
    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.7)
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate', fontsize=12)
    ax1.set_ylabel('True Positive Rate', fontsize=12)
    ax1.set_title('ROC Curve\nBest Model: Gradient Boosting (Balanced)', fontsize=14, fontweight='bold')
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    # Precision-Recall Curve
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_proba)
    ax2.plot(recall, precision, color='blue', lw=2,
             label=f'PR curve (AUC = {best_info["auc_pr"]:.3f})')
    ax2.set_xlabel('Recall', fontsize=12)
    ax2.set_ylabel('Precision', fontsize=12)
    ax2.set_title('Precision-Recall Curve\nBest Model: Gradient Boosting (Balanced)', fontsize=14, fontweight='bold')
    ax2.legend(loc="lower right")
    ax2.grid(True, alpha=0.3)

    plt.suptitle('Best Model Performance Curves (Original Dataset)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('enhanced_best_model_curves_clear.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_performance_summary_graph(data):
    """Create comprehensive performance summary graph for all models"""
    results = data['all_model_results']

    # Extract data
    model_keys = list(results.keys())
    f1_scores = [results[k]['optimized_f1'] for k in model_keys]
    precisions = [results[k]['precision'] for k in model_keys]
    recalls = [results[k]['recall'] for k in model_keys]
    auc_rocs = [results[k]['auc_roc'] for k in model_keys]
    auc_prs = [results[k]['auc_pr'] for k in model_keys]

    # Create shortened model names
    model_names = [f"{results[k]['dataset'][:6]}\n{results[k]['model'][:8]}" for k in model_keys]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(24, 16))

    # 1. F1-Score Comparison
    bars1 = ax1.bar(range(len(f1_scores)), f1_scores, color='skyblue', alpha=0.8)
    best_idx = np.argmax(f1_scores)
    bars1[best_idx].set_color('orange')
    ax1.set_title('F1-Score Across All Model-Dataset Combinations', fontweight='bold')
    ax1.set_ylabel('F1-Score')
    ax1.set_xticks(range(len(model_names)))
    ax1.set_xticklabels(model_names, rotation=45, ha='right', fontsize=8)
    ax1.grid(True, alpha=0.3, axis='y')

    # 2. Precision vs Recall Scatter
    scatter = ax2.scatter(recalls, precisions, c=f1_scores, cmap='viridis', s=50, alpha=0.7)
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Trade-off', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label('F1-Score')

    # 3. AUC Comparison
    x = np.arange(len(model_names))
    width = 0.35
    bars3 = ax3.bar(x - width/2, auc_rocs, width, label='AUC-ROC', alpha=0.8, color='lightblue')
    bars4 = ax3.bar(x + width/2, auc_prs, width, label='AUC-PR', alpha=0.8, color='lightcoral')
    ax3.set_title('AUC Scores Comparison', fontweight='bold')
    ax3.set_ylabel('AUC Score')
    ax3.set_xticks(x)
    ax3.set_xticklabels(model_names, rotation=45, ha='right', fontsize=8)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. Performance Ranking Heatmap
    metrics = np.array([f1_scores, precisions, recalls, auc_rocs, auc_prs])
    # Sort by F1 score for ranking
    sorted_indices = np.argsort(f1_scores)[::-1]
    metrics_sorted = metrics[:, sorted_indices]
    model_names_sorted = [model_names[i] for i in sorted_indices]

    im = ax4.imshow(metrics_sorted, cmap='viridis', aspect='auto', interpolation='nearest')
    ax4.set_title('Performance Heatmap (Ranked by F1-Score)', fontweight='bold')
    ax4.set_xlabel('Models (Ranked)')
    ax4.set_ylabel('Metrics')
    ax4.set_yticks([0, 1, 2, 3, 4])
    ax4.set_yticklabels(['F1', 'Precision', 'Recall', 'AUC-ROC', 'AUC-PR'], fontsize=10)
    ax4.set_xticks([])
    ax4.set_xlim(-0.5, len(model_names_sorted)-0.5)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax4, shrink=0.8)
    cbar.set_label('Performance Score')

    # Add best model annotation
    ax2.annotate('Best Model', xy=(recalls[best_idx], precisions[best_idx]),
                xytext=(recalls[best_idx]+0.05, precisions[best_idx]+0.05),
                arrowprops=dict(facecolor='black', shrink=0.05), fontsize=12)

    plt.suptitle('Comprehensive Model Performance Summary - All 35 Configurations\n(Selected Models on All Balancing Strategies)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('enhanced_all_models_performance_summary_graph.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_performance_summary_table(data):
    """Create comprehensive performance matrix for all 35 models"""
    results = data['all_model_results']

    # Sort all 35 models by F1-score
    sorted_results = sorted(results.items(), key=lambda x: x[1]['optimized_f1'], reverse=True)

    # Prepare table data for all models
    table_data = []
    for i, (key, result) in enumerate(sorted_results):
        table_data.append([
            f"{i+1}",
            f"{result['dataset'][:8]}",
            f"{result['model'][:15]}",
            f"{result['optimized_f1']:.3f}",
            f"{result['recall']:.3f}",
            f"{result['precision']:.3f}",
            f"{result['auc_roc']:.3f}",
            f"{result['auc_pr']:.3f}"
        ])

    # Create larger figure for all 35 models
    fig, ax = plt.subplots(figsize=(20, len(sorted_results) * 0.4 + 4))
    ax.axis('tight')
    ax.axis('off')

    # Create table with all models
    columns = ['Rank', 'Dataset', 'Model', 'F1-Score', 'Recall', 'Precision', 'AUC-ROC', 'AUC-PR']
    table = ax.table(cellText=table_data,
                    colLabels=columns,
                    cellLoc='center',
                    colColours=['lightblue'] * len(columns),
                    loc='center')

    # Adjust table properties for readability
    table.auto_set_font_size(False)
    table.set_fontsize(8)  # Smaller font for more rows
    table.scale(1, 1.2)

    ax.set_title('Complete Model Performance Matrix - All 35 Configurations\n(Sorted by F1-Score)', fontsize=16, fontweight='bold', pad=20)
    plt.savefig('enhanced_all_models_performance_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Main function to generate all visualizations"""
    print("Loading results from enhanced_classification_results_selected.json...")
    data, predictions_df = load_results()

    print("Generating clear visualizations...")

    create_f1_comparison(data)
    print("✓ Created F1 comparison bar chart")

    create_precision_recall_scatter(data)
    print("✓ Created precision vs recall scatter plot")

    create_auc_comparison(data)
    print("✓ Created AUC comparison charts")

    create_threshold_improvement(data)
    print("✓ Created threshold improvement chart")

    create_strategy_comparison(data)
    print("✓ Created balancing strategy comparison")

    create_best_model_curves(data, predictions_df)
    print("✓ Created best model ROC/PR curves")

    create_performance_summary_table(data)
    print("✓ Created all models performance matrix")

    create_performance_summary_graph(data)
    print("✓ Created comprehensive all-models performance summary graph")

    print("\nAll visualizations saved as individual PNG files:")
    print("• enhanced_f1_comparison_clear.png")
    print("• enhanced_precision_recall_scatter_clear.png")
    print("• enhanced_auc_comparison_clear.png")
    print("• enhanced_threshold_improvement_clear.png")
    print("• enhanced_strategy_comparison_clear.png")
    print("• enhanced_best_model_curves_clear.png")
    print("• enhanced_all_models_performance_matrix.png")
    print("• enhanced_all_models_performance_summary_graph.png")

if __name__ == "__main__":
    main()
