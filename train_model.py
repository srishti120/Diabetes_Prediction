
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/diabetes_cleaned.csv")

# Separate features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("\nInput features:")
print(X.head())

print("\nTarget values:")
print(y.head())

from sklearn.model_selection import train_test_split

# First split: separate test data
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Second split: separate validation data
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

# Check the shapes
print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)
print("Testing set:", X_test.shape)

print("\nTraining distribution:")
print(y_train.value_counts())

print("\nValidation distribution:")
print(y_val.value_counts())

print("\nTesting distribution:")
print(y_test.value_counts())

# Check outcome distribution
print("\nTraining outcome distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting outcome distribution:")
print(y_test.value_counts(normalize=True))




from sklearn.impute import SimpleImputer

# Create an imputer using median strategy
imputer = SimpleImputer(strategy="median")

# Learn median values from training data
X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)

# Apply the learned median values to testing data
X_test = imputer.transform(X_test)

print("\nMissing values handled successfully!")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


from sklearn.preprocessing import StandardScaler

# Create scaler
# Scale the features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print("\nFeature scaling completed!")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)



from sklearn.linear_model import LogisticRegression

# Train the model
model = LogisticRegression(random_state=42)

model.fit(X_train, y_train)

# Predict using validation data
y_val_pred = model.predict(X_val)

print("\nValidation Accuracy:")
print(accuracy_score(y_val, y_val_pred))

print("\nValidation Confusion Matrix:")
print(confusion_matrix(y_val, y_val_pred))

print("\nValidation Classification Report:")
print(classification_report(y_val, y_val_pred))


#THRESHOLD TUNING

from sklearn.metrics import precision_score, recall_score, f1_score
# Get probabilities for positive class
y_val_prob = model.predict_proba(X_val)[:, 1]
thresholds = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]

for threshold in thresholds:

    y_val_pred = (y_val_prob >= threshold).astype(int)

    precision = precision_score(y_val, y_val_pred)
    recall = recall_score(y_val, y_val_pred)
    f1 = f1_score(y_val, y_val_pred)

    print(f"\nThreshold: {threshold}")
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1 Score:", round(f1, 3))
    # Evaluate our selected candidate threshold
best_threshold = 0.35

y_val_pred_best = (y_val_prob >= best_threshold).astype(int)

print("\nConfusion Matrix at Threshold 0.35:")
print(confusion_matrix(y_val, y_val_pred_best))

print("\nClassification Report at Threshold 0.35:")
print(classification_report(y_val, y_val_pred_best))