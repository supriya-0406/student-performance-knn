import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("data.csv")
print("Dataset Preview:")
print(df.head())

# Features and Target
X = df[['StudyHours', 'Attendance', 'PreviousScore']]
y = df['Pass']

# Feature Scaling (Important for KNN)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Create KNN model
model = KNeighborsClassifier(n_neighbors=3)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Predict new student
new_student = [[6, 85, 70]]
new_student = scaler.transform(new_student)
prediction = model.predict(new_student)

if prediction[0] == 1:
    print("\nThe student is predicted to PASS.")
else:
    print("\nThe student is predicted to FAIL.")