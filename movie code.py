import pandas as pd
import numpy as np

# Using a working IMDB dataset
url = "https://raw.githubusercontent.com/rashida048/Datasets/master/movie_dataset.csv"
df = pd.read_csv(url)
print(df.shape)
df.head()
# Check columns and missing values
print("Columns:", df.columns.tolist())
print("\nMissing values:\n", df.isnull().sum())
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Features and target
X = df[['popularity', 'budget', 'revenue', 'runtime']]
y = df['vote_average']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
import matplotlib.pyplot as plt

# Plot actual vs predicted
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred, alpha=0.4, color='steelblue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Rating')
plt.ylabel('Predicted Rating')
plt.title('Actual vs Predicted Movie Ratings')
plt.tight_layout()
plt.show()
