#Iris Flower Classification project
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)
tree = DecisionTreeClassifier(random_state=42)

knn.fit(X_train, y_train)
tree.fit(X_train, y_train)

y_pred_knn = knn.predict(X_test)
y_pred_tree = tree.predict(X_test)

print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))
print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred_tree))

print("\nKNN Classification Report:\n", classification_report(y_test, y_pred_knn))
print("\nDecision Tree Classification Report:\n", classification_report(y_test, y_pred_tree))

conf_matrix = confusion_matrix(y_test, y_pred_knn)
print("\nKNN Confusion Matrix:\n", conf_matrix)

plt.figure(figsize=(8,6))
plt.scatter(X.iloc[:, 0], X.iloc[:, 2], c=y, cmap='viridis')
plt.title("Iris Flower Data Visualization")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.show()