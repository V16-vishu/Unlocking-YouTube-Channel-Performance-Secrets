

import sys
import os
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'src'))
if src_path not in sys.path:
	sys.path.append(src_path)

import data_preprocessing
import eda_visualization
import train_model
import predict_revenue


DATA_FILE = 'data/youtube_channel_data.csv'

# Step 1: Preprocess Data
df = data_preprocessing.load_and_preprocess(DATA_FILE)

# Step 2: Visualize EDA
eda_visualization.plot_eda(df)

# Step 3: Train Model
train_model.train(df)

# Step 4: Make Predictions
predict_revenue.predict(df)

print("\nFull workflow executed successfully!")
