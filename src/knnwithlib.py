# ❤️ Heart Disease Prediction using KNN (with sklearn)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from matplotlib.colors import ListedColormap

# Step 1: Load dataset
df = pd.read_csv("../dataset/heart.csv")
print("✅ Dataset loaded successfully!\n", df.head())

# Step 2: Split features and target
X = df.drop("target", axis=1)
y = df["target"]

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 5: Train KNN
k = 5
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

# Step 6: Evaluation
print("\n🎯 Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 7: Confusion Matrix Visualization
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap="Reds", fmt="d")
plt.title("Confusion Matrix - KNN Heart Disease Prediction")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("../outputs/confusion_matrix.png")
plt.show()

# Step 8: Accuracy vs K
accuracy_list = []
for i in range(1, 21):
    knn_temp = KNeighborsClassifier(n_neighbors=i)
    knn_temp.fit(X_train_scaled, y_train)
    y_pred_temp = knn_temp.predict(X_test_scaled)
    accuracy_list.append(accuracy_score(y_test, y_pred_temp))

plt.figure(figsize=(6,4))
plt.plot(range(1,21), accuracy_list, marker='o', color='blue')
plt.title("K Value vs Accuracy")
plt.xlabel("K Value")
plt.ylabel("Accuracy")
plt.grid(True)
plt.savefig("../outputs/k_vs_accuracy.png")
plt.show()

# Step 9: Additional Graphs

# 1️⃣ Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), cmap="coolwarm", annot=False)
plt.title("Feature Correlation Heatmap")
plt.savefig("../outputs/feature_correlation_heatmap.png")
plt.show()

# 2️⃣ Age Distribution
plt.figure(figsize=(6,4))
sns.histplot(df["age"], kde=True, color="green", bins=20)
plt.title("Age Distribution of Patients")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("../outputs/age_distribution.png")
plt.show()

# 3️⃣ Cholesterol vs Target
plt.figure(figsize=(6,4))
sns.boxplot(x="target", y="chol", data=df, palette="Set2")
plt.title("Cholesterol Levels by Heart Disease Outcome")
plt.xlabel("Heart Disease (1=Yes, 0=No)")
plt.ylabel("Cholesterol")
plt.savefig("../outputs/cholesterol_vs_target.png")
plt.show()

# 4️⃣ Gender vs Heart Disease Count
plt.figure(figsize=(6,4))
sns.countplot(x="sex", hue="target", data=df, palette="cool")
plt.title("Heart Disease Count by Gender")
plt.xlabel("Sex (1=Male, 0=Female)")
plt.ylabel("Count")
plt.savefig("../outputs/gender_vs_disease.png")
plt.show()

# Step 10: KNN Decision Boundary Visualization
X_vis = df[['age', 'chol']].values
y_vis = df['target'].values
scaler_vis = StandardScaler()
X_vis_scaled = scaler_vis.fit_transform(X_vis)

X_train_vis, X_test_vis, y_train_vis, y_test_vis = train_test_split(X_vis_scaled, y_vis, test_size=0.2, random_state=42)
knn_vis = KNeighborsClassifier(n_neighbors=5)
knn_vis.fit(X_train_vis, y_train_vis)

x_min, x_max = X_vis_scaled[:, 0].min() - 1, X_vis_scaled[:, 0].max() + 1
y_min, y_max = X_vis_scaled[:, 1].min() - 1, X_vis_scaled[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

Z = knn_vis.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8,6))
cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA'])
cmap_bold = ['#FF0000', '#00AA00']

plt.contourf(xx, yy, Z, cmap=cmap_light)
sns.scatterplot(x=X_vis_scaled[:, 0], y=X_vis_scaled[:, 1],
                hue=y_vis, palette=cmap_bold, edgecolor='k', s=50)

plt.title("KNN Decision Boundary Visualization (age vs chol)")
plt.xlabel("Age (scaled)")
plt.ylabel("Cholesterol (scaled)")
plt.legend(title="Heart Disease", labels=["No", "Yes"])
plt.savefig("../outputs/knn_decision_boundary.png")
plt.show()

# 9️⃣ Actual vs Predicted visualization
plt.figure(figsize=(8,5))
sns.scatterplot(x=range(len(y_test)), y=y_test, label='Actual', color='blue')
sns.scatterplot(x=range(len(y_pred)), y=y_pred, label='Predicted', color='red', marker='X')

plt.title('Actual vs Predicted Values (KNN)')
plt.xlabel('Sample Index')
plt.ylabel('Heart Disease (0 = No, 1 = Yes)')
plt.legend()
plt.grid(True)
plt.show()
