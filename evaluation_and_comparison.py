import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

device = "cuda" if torch.cuda.is_available() else "cpu"

classes = [
'airplane','automobile','bird','cat','deer',
'dog','frog','horse','ship','truck'
]

# -------------------------
# Dataset
# -------------------------

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

test_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

true_labels = []

for _, labels in test_loader:
    true_labels.extend(labels.numpy())

true_labels = np.array(true_labels)

# -------------------------
# LOAD CNN MODEL
# -------------------------

cnn_model = models.resnet18()
cnn_model.fc = nn.Linear(cnn_model.fc.in_features,10)

cnn_model.load_state_dict(torch.load("cifar10_resnet18.pth", map_location=device))
cnn_model.to(device)
cnn_model.eval()

cnn_preds = []

with torch.no_grad():

    for images, _ in test_loader:

        images = images.to(device)

        outputs = cnn_model(images)
        _, predicted = torch.max(outputs,1)

        cnn_preds.extend(predicted.cpu().numpy())

cnn_preds = np.array(cnn_preds)

# -------------------------
# CNN METRICS
# -------------------------

cnn_acc = accuracy_score(true_labels, cnn_preds)
cnn_precision = precision_score(true_labels, cnn_preds, average="weighted")
cnn_recall = recall_score(true_labels, cnn_preds, average="weighted")
cnn_f1 = f1_score(true_labels, cnn_preds, average="weighted")

cnn_cm = confusion_matrix(true_labels, cnn_preds)

print("\n===== CNN RESULTS =====")
print("Accuracy:", cnn_acc)
print("Precision:", cnn_precision)
print("Recall:", cnn_recall)
print("F1 Score:", cnn_f1)

print("\nClassification Report (CNN)")
print(classification_report(true_labels, cnn_preds, target_names=classes))

# -------------------------
# LOAD SVM MODEL
# -------------------------

svm_model = joblib.load("cifar10_svm_model.pkl")

feature_model = models.resnet18(pretrained=True)
feature_model.fc = torch.nn.Identity()
feature_model.to(device)
feature_model.eval()

features = []

with torch.no_grad():

    for images, _ in test_loader:

        images = images.to(device)

        output = feature_model(images)

        features.append(output.cpu().numpy())

features = np.concatenate(features)

svm_preds = svm_model.predict(features)

# -------------------------
# SVM METRICS
# -------------------------

svm_acc = accuracy_score(true_labels, svm_preds)
svm_precision = precision_score(true_labels, svm_preds, average="weighted")
svm_recall = recall_score(true_labels, svm_preds, average="weighted")
svm_f1 = f1_score(true_labels, svm_preds, average="weighted")

svm_cm = confusion_matrix(true_labels, svm_preds)

print("\n===== FEATURE EXTRACTION + SVM RESULTS =====")
print("Accuracy:", svm_acc)
print("Precision:", svm_precision)
print("Recall:", svm_recall)
print("F1 Score:", svm_f1)

print("\nClassification Report (SVM)")
print(classification_report(true_labels, svm_preds, target_names=classes))

# -------------------------
# CONFUSION MATRIX PLOTS
# -------------------------

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
sns.heatmap(cnn_cm, annot=True, fmt="d", cmap="Blues",
xticklabels=classes, yticklabels=classes)
plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.subplot(1,2,2)
sns.heatmap(svm_cm, annot=True, fmt="d", cmap="Greens",
xticklabels=classes, yticklabels=classes)
plt.title("Feature Extraction + SVM Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()

# -------------------------
# FINAL COMPARISON
# -------------------------

print("\n===== FINAL COMPARISON =====")

print("CNN Accuracy:", cnn_acc)
print("SVM Accuracy:", svm_acc)

if cnn_acc > svm_acc:
    print("Best Model: End-to-End CNN")
else:
    print("Best Model: Feature Extraction + SVM")

print("Accuracy Difference:", abs(cnn_acc - svm_acc))