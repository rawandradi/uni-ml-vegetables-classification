import os
import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, confusion_matrix,accuracy_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neural_network import MLPClassifier



#====================== Preprocessing Data ================


def load_image_data(data_dir, classes, img_size=(64, 64), max_per_class=1000):
    X, y = [], []
    for idx, cls in enumerate(classes):
        folder = os.path.join(data_dir, cls)
        files = os.listdir(folder)[:max_per_class]
        for file in files:
            path = os.path.join(folder, file)
            img = Image.open(path).convert("RGB")
            img = img.resize(img_size)
            X.append(np.array(img).flatten())
            y.append(idx)
    return np.array(X), np.array(y)


# ================ Constants ================
DATA_DIR = r"C:\Users\Microsoft\OneDrive\Desktop\Semester2\AI\PROJECT2\AiProject2\Vegetable_Image_Dataset"
CLASSES = ['Carrot', 'Cucumber', 'Potato','Tomato','Broccoli']
IMG_SIZE = (64, 64)

# Load shared data
X, y = load_image_data(DATA_DIR, CLASSES, IMG_SIZE)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ============ Plots =====================
class_counts = [np.sum(y == i) for i in range(len(CLASSES))]
plt.figure(figsize=(8,5))
plt.bar(CLASSES, class_counts, color='skyblue')
plt.title("Number of Images per Class")
plt.xlabel("Class")
plt.ylabel("Count")
plt.grid(axis='y')
plt.show()


num_samples = 5
img_size = (64, 64)
plt.figure(figsize=(15, 8))
for i, cls in enumerate(CLASSES):
    idxs = np.where(y == i)[0][:num_samples]
    for j, idx in enumerate(idxs):
        plt_idx = i * num_samples + j + 1
        plt.subplot(len(CLASSES), num_samples, plt_idx)
        img = X[idx].reshape(img_size[0], img_size[1], 3)  # reshape to 64x64x3
        plt.imshow(img.astype(np.uint8))
        plt.axis('off')
        if j == 2:
            plt.title(cls)
plt.tight_layout()
plt.show()


# ======================= split Data for testing and training ===================

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train_mlp, X_test_mlp, _, _ = train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=42)


# ======================= Naive Bayes ======================

Naive_Bayes_Model = GaussianNB()
Naive_Bayes_Model.fit(X_train, y_train)
y_pred_Naive_Bayes= Naive_Bayes_Model.predict(X_test)
acc_nb = accuracy_score(y_test, y_pred_Naive_Bayes)

print("======================= Naive Bayes =======================")
print(classification_report(y_test, y_pred_Naive_Bayes, target_names=CLASSES))
sns.heatmap(confusion_matrix(y_test, y_pred_Naive_Bayes), annot=True, cmap='GnBu',
            xticklabels=CLASSES, yticklabels=CLASSES)
plt.title("Naive Bayes - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ======================= Decision Tree ======================

Decision_Tree_model = DecisionTreeClassifier(max_depth=15, random_state=42)
Decision_Tree_model.fit(X_train, y_train)
y_pred_Decision_Tree = Decision_Tree_model.predict(X_test)
acc_dt = accuracy_score(y_test, y_pred_Decision_Tree)

print("=== Decision Tree ===")
print(classification_report(y_test, y_pred_Decision_Tree, target_names=CLASSES))
sns.heatmap(confusion_matrix(y_test, y_pred_Decision_Tree), annot=True, cmap='PuBuGn',
            xticklabels=CLASSES, yticklabels=CLASSES)
plt.title("Decision Tree - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# == Tuning Decision Tree ==

depth_values = [5, 10, 15, 20, 25, None]  # None means no limit

print("Decision Tree Depth Tuning Results:")
print("-" * 40)

for d in depth_values:
    model = DecisionTreeClassifier(max_depth=d, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Max Depth = {str(d):>4} → Accuracy: {acc:.2f}") 

# == Plot tree ==

plt.figure(figsize=(16, 8))

plot_tree(
    Decision_Tree_model,
    filled=True,
    max_depth=3,
    class_names=CLASSES,
    feature_names=None,
    rounded=True,
    fontsize=9,
    impurity=False,
    precision=2,
    
)

plt.title("Decision Tree", fontsize=18, color="#000000", pad=20)
plt.tight_layout()
plt.show()

# ======================= MLP Classifier ======================
 
mlp_model = MLPClassifier(hidden_layer_sizes=(128,64), activation='relu',
                          solver='adam', max_iter=300, early_stopping=True, random_state=42)
mlp_model.fit(X_train_mlp, y_train)
y_pred_mlp = mlp_model.predict(X_test_mlp)
acc_mlp = accuracy_score(y_test, y_pred_mlp)

print("=== Multi-Layer Perceptron (MLP) ===")
print(classification_report(y_test, y_pred_mlp, target_names=CLASSES))
sns.heatmap(confusion_matrix(y_test, y_pred_mlp), annot=True, cmap='YlGn',
            xticklabels=CLASSES, yticklabels=CLASSES)
plt.title("MLP - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# == learning Rate plot ==

plt.plot(mlp_model.loss_curve_)
plt.title("MLP Learning Curve (Loss)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()


# ======================= Final Comparison Table ======================

models = ["Naive Bayes", "Decision Tree", "MLP Classifier"]
accuracies = [acc_nb, acc_dt, acc_mlp]

print("\nModel Accuracy Comparison:")
print(f"{'Model':<20} {'Accuracy':>10}")
print("-" * 30)
for model, acc in zip(models, accuracies):
    print(f"{model:<20} {acc:>10.4f}")


# == bar plot comparison == 

plt.figure(figsize=(8, 5))
plt.bar(models, accuracies, color=['#4C72B0', '#6C91BF', '#1B9E77'])
plt.ylim(0, 1)
plt.ylabel('Accuracy')
plt.title('Model Accuracy Comparison')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

