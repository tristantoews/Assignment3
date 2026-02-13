import pandas as pd
from sklearn.model_selection import train_test_split

# Load data set
df = pd.read_csv('kidney_disease.csv')

# Create the feature matrix X and label vector y
X = df.drop(columns=['classification'])
y = df['classification']

# Split the dataset into training 70% and testing 30%
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.30, random_state=42
)

# a) We should not train and test the same model because it can lead to overfitting and instead just
# memorize spesific patterns rather than learning how to generalize to new data.
# b) The testing set is used as the final evaluation of the model to simulate how the model
# will perform on completely new data.
