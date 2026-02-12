import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Question 3
kidney_df = pd.read_csv('kidney_disease.csv')

numeric_cols = ['age', 'bp', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'classification']
kidney_df = kidney_df[numeric_cols].dropna()

X = kidney_df.drop(columns=['classification'])
y = kidney_df['classification'].str.strip()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Analysis of Question 3:
# The same dataset cannot be used to train and test the model because the model may simply "memorize" the training samples,
# leading to overly optimistic results.
# The purpose of the test set is to evaluate the model's ability to generalize to new data,
# thus providing a reasonable estimate of its performance in real-world scenarios.

# Question 4
knn5 = KNeighborsClassifier(n_neighbors=5)
knn5.fit(X_train, y_train)
y_pred = knn5.predict(X_test)

print("Question 4 Results")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred, pos_label='ckd'):.4f}")
print(f"Recall: {recall_score(y_test, y_pred, pos_label='ckd'):.4f}")
print(f"F1-score: {f1_score(y_test, y_pred, pos_label='ckd'):.4f}")


# Analysis of Question 4:
# In kidney disease prediction, a true positive means correctly identifying a patient with CKD.
# A true negative means correctly identifying a healthy person.
# A false positive means misdiagnosing a healthy person.
# A false negative means missing a patient with CKD.
# Accuracy alone is insufficient because if the classes are imbalanced,
# the model only needs to guess the majority class to achieve high accuracy.
# If missed cases are severe, recall is the most important metric because it measures the model's ability to find all actual cases with CKD.

# Question 5
k_values = [1, 3, 5, 7, 9]
table_data = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    table_data.append({'k': k, 'Accuracy': acc})

results_df = pd.DataFrame(table_data)
print("\n Question 5: Accuracy Table ")
print(results_df)

best_k = results_df.loc[results_df['Accuracy'].idxmax(), 'k']
print(f"\nBest k value: {best_k}")

# Analysis of Question 5:
# Changing the value of k affects the model's decision boundary.
# A very small k value leads to overfitting, meaning it treats extreme data in the training set as part of the overall pattern.
# A very large k value leads to underfitting because it misses key local features of the data.