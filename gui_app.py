import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
import joblib
import numpy as np

# CIFAR10 classes
classes = [
'airplane','automobile','bird','cat','deer',
'dog','frog','horse','ship','truck'
]

device = "cuda" if torch.cuda.is_available() else "cpu"

# Image preprocessing (must match training)
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

# Load CNN model
cnn_model = models.resnet18()
cnn_model.fc = nn.Linear(cnn_model.fc.in_features,10)
cnn_model.load_state_dict(torch.load("cifar10_resnet18.pth", map_location=device))
cnn_model.to(device)
cnn_model.eval()

# Load SVM model
svm_model = joblib.load("cifar10_svm_model.pkl")

# Feature extractor for SVM
feature_model = models.resnet18(pretrained=True)
feature_model.fc = nn.Identity()
feature_model.to(device)
feature_model.eval()

def predict_image(path):

    image = Image.open(path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)

    # CNN prediction
    with torch.no_grad():
        outputs = cnn_model(img_tensor)
        _, predicted = torch.max(outputs,1)
        cnn_class = classes[predicted.item()]

    # Feature extraction for SVM
    with torch.no_grad():
        features = feature_model(img_tensor)
        features = features.cpu().numpy()

    svm_pred = svm_model.predict(features)[0]
    svm_class = classes[svm_pred]

    return cnn_class, svm_class


def upload_image():

    file_path = filedialog.askopenfilename()

    if not file_path:
        return

    img = Image.open(file_path)
    img = img.resize((200,200))

    img_display = ImageTk.PhotoImage(img)

    image_label.config(image=img_display)
    image_label.image = img_display

    cnn_pred, svm_pred = predict_image(file_path)

    result_label.config(
        text=f"CNN Prediction: {cnn_pred}\nSVM Prediction: {svm_pred}"
    )


# GUI window
root = tk.Tk()
root.title("CIFAR-10 Image Classifier")
root.geometry("400x450")

title = tk.Label(root, text="CIFAR-10 Model Tester", font=("Arial",16))
title.pack(pady=10)

upload_btn = tk.Button(root, text="Upload Image", command=upload_image)
upload_btn.pack(pady=10)

image_label = tk.Label(root)
image_label.pack()

result_label = tk.Label(root, text="", font=("Arial",14))
result_label.pack(pady=20)

root.mainloop()