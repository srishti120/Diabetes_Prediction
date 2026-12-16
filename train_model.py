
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

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Check the shapes
print("\nTraining features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)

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

# Apply the learned median values to testing data
X_test = imputer.transform(X_test)

print("\nMissing values handled successfully!")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


from sklearn.preprocessing import StandardScaler

# Create scaler
scaler = StandardScaler()

# Learn scaling parameters from training data
X_train = scaler.fit_transform(X_train)

# Apply the same scaling to testing data
X_test = scaler.transform(X_test)

print("\nFeature scaling completed!")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)



from sklearn.linear_model import LogisticRegression

# Create the Logistic Regression model
model = LogisticRegression(random_state=42)

# Train the model
model.fit(X_train, y_train)

print("\nModel training completed successfully!")




# Make predictions on testing data
y_pred = model.predict(X_test)

print("\nPredictions:")
print(y_pred[:10])

print("\nActual values:")
print(y_test.iloc[:10].values)




from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy * 100, "%")

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Generate classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))



# Get prediction probabilities
y_prob = model.predict_proba(X_test)

print("\nPrediction probabilities:")
print(y_prob[:10])

print("\nProbability of diabetes:")
print(y_prob[:10, 1])


# Experiment with a threshold of 0.4
threshold = 0.4

y_pred_new = (y_prob[:, 1] >= threshold).astype(int)

print("\nPredictions with threshold 0.4:")
print(y_pred_new[:10])

print("\nNew classification report:")
print(classification_report(y_test, y_pred_new))

print("\nNew confusion matrix:")
print(confusion_matrix(y_test, y_pred_new))

