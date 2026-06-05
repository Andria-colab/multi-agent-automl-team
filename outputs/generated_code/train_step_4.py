
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load the dataset
df = pd.read_csv('outputs/engineered_data.csv')

# Define features and target
features = ['Sex_male', 'Pclass', 'Fare', 'FarePerPerson', 'Embarked_S']
target = 'Survived'

X = df[features]
y = df[target]

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the XGBoost classifier with tuned hyperparameters
model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss',
                      n_estimators=100, learning_rate=0.1, max_depth=3, subsample=0.7)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Print metrics in the required format
print(f'METRICS: {{"accuracy": {accuracy:.4f}, "precision": {precision:.4f}, "recall": {recall:.4f}, "f1": {f1:.4f}}}')
