import pandas as pd

# Load the cleaned data without outliers
df = pd.read_csv('data_cleaned_no_outliers.csv')

# Get label distribution
label_counts = df['label'].value_counts()
total = len(df)

print('Label distribution in data_cleaned_no_outliers.csv:')
print(label_counts)
print('\nPercentages:')
percentages = (label_counts / total * 100).round(2)
print(percentages)
print(f'\nTotal samples: {total}')
print(f'Unique values: {df["label"].nunique()}')

# Show the percentage of unique values
unique_percentage = (df['label'].nunique() / total * 100)
print(f'Percentage of unique values in label column: {unique_percentage:.4f}%')
