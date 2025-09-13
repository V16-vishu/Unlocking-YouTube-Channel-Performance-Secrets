import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_eda(df):
    plt.figure(figsize=(10,6))
    sns.histplot(df['Video Duration'], bins=30, kde=True)
    plt.title('Video Duration Distribution')
    plt.xlabel('Duration (seconds)')
    plt.ylabel('Frequency')
    plt.show()

    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=[np.number])

    plt.figure(figsize=(15,12))
    sns.heatmap(numeric_df.corr(), cmap='coolwarm', annot=False)
    plt.title('Feature Correlation Heatmap')
    plt.show()
