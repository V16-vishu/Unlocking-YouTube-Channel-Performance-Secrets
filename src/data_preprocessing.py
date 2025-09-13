
import pandas as pd

def load_and_preprocess(file_path):
    df = pd.read_csv(file_path)
    df['Video Publish Time'] = pd.to_datetime(df['Video Publish Time'])
    df['Video Duration'] = df['Video Duration'].astype(float)
    df = df.dropna()
    
    # Correct column name here (adjust based on actual dataset)
    df['Revenue per View'] = df['Estimated Revenue (USD)'] / df['Views']
    df['Engagement Rate'] = (df['Likes'] + df['Shares'] + df['New Comments']) / df['Views'] * 100
    
    return df
