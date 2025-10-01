import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load data with sampling for faster execution
print('Loading census data...')
df = pd.read_csv('data_cleaned.csv').sample(10000, random_state=42)  # Use sample for demo

# Create engineered features for additional analysis
print('Creating engineered features...')
df['total_capital'] = df['capital gains'] + df['dividends from stocks']
df['is_full_time_worker'] = (df['weeks worked in year'] >= 50).astype(int)

# Education level mapping (simplified)
education_hierarchy = {
    'Children': 0, 'Less than 1st grade': 1, '1st 2nd 3rd or 4th grade': 2,
    '5th or 6th grade': 3, '7th and 8th grade': 4, '9th grade': 5,
    '10th grade': 6, '11th grade': 7, '12th grade no diploma': 8,
    'High school graduate': 9, 'Some college but no degree': 10,
    'Associates degree-occup /vocational': 11, 'Associates degree-academic program': 12,
    'Bachelors degree(BA AB BS)': 13, 'Masters degree(MA MS MEng MEd MSW MBA)': 14,
    'Prof school degree (MD DDS DVM LLB JD)': 15, 'Doctorate degree(PhD EdD)': 16
}
df['education_level'] = df['education'].map(education_hierarchy).fillna(0)

# Create first figure for Age and Wage
fig1, axes1 = plt.subplots(1, 2, figsize=(15, 6))
fig1.suptitle('Distribution Analysis: Age and Wage per Hour', fontsize=16, fontweight='bold')

# Distribution plot for Age
print('Creating age distribution...')
sns.distplot(df['age'], bins=30, kde=True, color='skyblue', ax=axes1[0])
axes1[0].set_title('Age Distribution', fontweight='bold')
axes1[0].set_xlabel('Age (years)')
axes1[0].set_ylabel('Density/Frequency')
axes1[0].axvline(df['age'].mean(), color='red', linestyle='--', linewidth=2,
               label='Mean: ' + str(round(df["age"].mean(), 1)))
axes1[0].axvline(df['age'].median(), color='orange', linestyle='--', linewidth=2,
               label='Median: ' + str(round(df["age"].median(), 1)))
axes1[0].legend()

# Distribution plot for Wage per Hour (excluding zeros for better visualization)
print('Creating wage per hour distribution...')
wage_nonzero = df[df['wage per hour'] > 0]['wage per hour']
sns.distplot(wage_nonzero, bins=30, kde=True, color='orange', ax=axes1[1])
axes1[1].set_title('Wage per Hour Distribution (Excluding Zeros)', fontweight='bold')
axes1[1].set_xlabel('Wage per Hour ($)')
axes1[1].set_ylabel('Density/Frequency')
axes1[1].axvline(wage_nonzero.mean(), color='red', linestyle='--', linewidth=2,
               label='Mean: ' + str(round(wage_nonzero.mean(), 2)))
axes1[1].axvline(wage_nonzero.median(), color='orange', linestyle='--', linewidth=2,
               label='Median: ' + str(round(wage_nonzero.median(), 2)))
axes1[1].legend()

plt.tight_layout()
plt.savefig('age_wage_distplot.png', dpi=150, bbox_inches='tight')

# Create second figure for additional features
fig2, axes2 = plt.subplots(2, 2, figsize=(16, 12))
fig2.suptitle('Additional Feature Analysis', fontsize=16, fontweight='bold')

# 1. Sex distribution
print('Creating sex distribution...')
sex_counts = df['sex'].value_counts()
colors = ['lightblue', 'lightpink']
axes2[0,0].pie(sex_counts, labels=sex_counts.index, autopct='%1.1f%%', colors=colors, startangle=90)
axes2[0,0].set_title('Gender Distribution', fontweight='bold')

# 2. Education level histogram
print('Creating education level distribution...')
sns.histplot(df['education_level'], bins=17, kde=True, ax=axes2[0,1], color='green', alpha=0.7)
axes2[0,1].set_title('Education Level Distribution', fontweight='bold')
axes2[0,1].set_xlabel('Education Level (0-16)')
axes2[0,1].set_ylabel('Frequency')

# 3. Full-time worker bar chart
print('Creating full-time worker distribution...')
ft_counts = df['is_full_time_worker'].value_counts()
axes2[1,0].bar(['Part-time/None', 'Full-time'], ft_counts.values, color=['lightcoral', 'lightgreen'])
axes2[1,0].set_title('Employment Status Distribution', fontweight='bold')
axes2[1,0].set_ylabel('Count')
for i, v in enumerate(ft_counts.values):
    axes2[1,0].text(i, v + 50, str(v), ha='center', fontweight='bold')

# 4. Total capital distribution (excluding zeros)
print('Creating total capital distribution...')
capital_nonzero = df[df['total_capital'] > 0]['total_capital']
sns.distplot(capital_nonzero, bins=30, kde=True, ax=axes2[1,1], color='purple')
axes2[1,1].set_title('Total Capital Distribution (Excl. Zero)', fontweight='bold')
axes2[1,1].set_xlabel('Total Capital ($)')
axes2[1,1].set_ylabel('Density/Frequency')
axes2[1,1].axvline(capital_nonzero.mean(), color='red', linestyle='--', linewidth=2,
               label='Mean: ' + str(round(capital_nonzero.mean(), 0)))
axes2[1,1].axvline(capital_nonzero.median(), color='orange', linestyle='--', linewidth=2,
               label='Median: ' + str(round(capital_nonzero.median(), 0)))
axes2[1,1].set_xlim(0, capital_nonzero.quantile(0.95))  # Limit to 95th percentile for visibility
axes2[1,1].legend()

plt.tight_layout()
plt.savefig('additional_features_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

# Print statistical summary
print('\n' + '='*60)
print('STATISTICAL ANALYSIS')
print('='*60)

print('\n--- AGE STATISTICS ---')
print('Mean Age: ' + str(round(df["age"].mean(), 1)) + ' years')
print('Median Age: ' + str(round(df["age"].median(), 1)) + ' years')
print('Age Range: ' + str(df["age"].min()) + ' - ' + str(df["age"].max()) + ' years')
print('25th-75th Percentile: ' + str(round(df["age"].quantile(0.25), 1)) + ' - ' + str(round(df["age"].quantile(0.75), 1)) + ' years')

print('\n--- WAGE PER HOUR STATISTICS (excluding zeros) ---')
print('Mean Wage: $' + str(round(wage_nonzero.mean(), 2)) + '/hour')
print('Median Wage: $' + str(round(wage_nonzero.median(), 2)) + '/hour')
print('Wage Range: $' + str(round(wage_nonzero.min(), 2)) + ' - $' + str(round(wage_nonzero.max(), 2)) + '/hour')
print('25th-75th Percentile: $' + str(round(wage_nonzero.quantile(0.25), 2)) + ' - $' + str(round(wage_nonzero.quantile(0.75), 2)) + '/hour')
print('Percentage with zero wage: ' + str(round((df["wage per hour"] == 0).mean() * 100, 1)) + '%')

print('\nEDA completed! Saved visualization as age_wage_distplot.png')
