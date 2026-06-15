import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Download Titanic dataset or load from seaborn
titanic = sns.load_dataset('titanic')

# Simple dashboard printout
print("Titanic Data Overview")
print(titanic.head())
print("\nSummary Statistics:")
print(titanic.describe(include='all'))

# Visualizations
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.countplot(data=titanic, x='sex', hue='survived')
plt.title('Survival Count by Sex')
plt.xlabel('Sex')
plt.ylabel('Count')

plt.subplot(1, 2, 2)
sns.histplot(data=titanic, x='age', hue='survived', bins=30, kde=True)
plt.title('Age Distribution by Survival')
plt.xlabel('Age')
plt.ylabel('Count')

plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(8,6))
corr = titanic.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()