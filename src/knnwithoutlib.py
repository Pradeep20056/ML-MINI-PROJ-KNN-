# ❤️ Heart Disease Prediction using Manual KNN (No sklearn)
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Step 1: Load dataset
df = pd.read_csv("../dataset/heart.csv")

X = df.drop("target", axis=1).values
y = df["target"].values

# Step 2: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Scale features manually using sklearn scaler (only preprocessing)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 4: Define manual KNN
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def knn_predict(X_train, y_train, X_test, k=5):
    predictions = []
    for test_point in X_test:
        distances = [euclidean_distance(test_point, x_train) for x_train in X_train]
        k_indices = np.argsort(distances)[:k]
        k_labels = [y_train[i] for i in k_indices]
        most_common = Counter(k_labels).most_common(1)[0][0]
        predictions.append(most_common)
    return np.array(predictions)

# Step 5: Predict
y_pred = knn_predict(X_train, y_train, X_test, k=5)

# Step 6: Accuracy
acc = accuracy_score(y_test, y_pred)
print(f"🎯 Manual KNN Accuracy: {acc*100:.2f}%")

# Step 7: Confusion Matrix Visualization
def confusion_matrix_manual(y_true, y_pred):
    cm = np.zeros((2,2), dtype=int)
    for i in range(len(y_true)):
        cm[y_true[i]][y_pred[i]] += 1
    return cm

cm = confusion_matrix_manual(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

plt.figure(figsize=(6,4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix - Manual KNN")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center', color='black')
plt.show()
