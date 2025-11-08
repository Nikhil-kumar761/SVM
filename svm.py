import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Data
np.random.seed(42)
hours = np.array([2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
gpa = np.array([2.0, 2.1, 2.5, 2.8, 3.0, 3.2, 3.5, 3.7, 1.8, 2.0, 2.3, 2.6, 2.9, 3.1, 3.3, 3.6, 3.8, 3.9, 4.0, 4.0])
y = np.array([1 if h > 3 and g > 2.5 else 0 for h, g in zip(hours, gpa)])
X = np.column_stack([hours, gpa])

# Split & Scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train SVM
print("Training SVM...")
model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
model.fit(X_train, y_train)

# Results
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc*100:.2f}%")
print(f"Support Vectors: {len(model.support_vectors_)}")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['FAIL', 'PASS']))

# Plot Decision Boundary
fig, ax = plt.subplots(figsize=(10, 6))

# Create mesh
x_min, x_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
y_min, y_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))

# Predict on mesh
Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plot
ax.contourf(xx, yy, Z, levels=10, cmap='RdYlGn', alpha=0.6)
ax.contour(xx, yy, Z, levels=[0], linewidths=2, colors='black')

# Plot points
pass_idx = y_train == 1
fail_idx = y_train == 0
ax.scatter(X_train[fail_idx, 0], X_train[fail_idx, 1], c='red', marker='x', s=100, label='FAIL', linewidth=2)
ax.scatter(X_train[pass_idx, 0], X_train[pass_idx, 1], c='green', marker='o', s=100, label='PASS', linewidth=1)

# Plot support vectors
ax.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1], s=200, linewidth=1.5, 
           facecolors='none', edgecolors='blue', label='Support Vectors')

ax.set_xlabel('Study Hours (Scaled)')
ax.set_ylabel('Previous GPA (Scaled)')
ax.set_title('SVM - Student Success Prediction (RBF Kernel)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.savefig('svm.png', dpi=300, bbox_inches='tight')
plt.show()
print("\nDone! Saved: svm.png")
