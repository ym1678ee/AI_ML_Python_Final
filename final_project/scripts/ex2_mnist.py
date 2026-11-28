import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

torch.manual_seed(42)

# 1. Transform
transform = transforms.ToTensor()
# 2. Download MNIST
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# 3. Check data
print("Train data X:", train_dataset.data.shape)
print("Train data Y:", train_dataset.targets.shape)
# original data
print(train_dataset.data[0].shape)
print(train_dataset.targets[0].shape)

from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F

# 1. Normalize Image Data
X_train = (train_dataset.data.float() / 255.0).unsqueeze(1)
X_test = (test_dataset.data.float() / 255.0).unsqueeze(1)

# 2. One-hot Encoding
y_train = F.one_hot(train_dataset.targets, num_classes=10).float()
y_test = F.one_hot(test_dataset.targets, num_classes=10).float()

# 3. Create TensorDataset
train_data = TensorDataset(X_train, y_train)
test_data = TensorDataset(X_test, y_test)

# 4. Create DataLoader
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# 5. Check Batch
images, labels = next(iter(train_loader))

print(images.shape)  # (64, 28, 28)
print(labels.shape)  # (64, 10)

# # 4. Visualize
# plt.imshow(image.squeeze(), cmap="gray")
# plt.title(f"Label: {label}")
# plt.show()

# 6. Construct the MLP
# nn.Linear(28 * 28, 128) + nn.Tanh() : Perceptron layer
model_mlp = nn.Sequential( 
                          #original MLP model
    nn.Flatten(),
    nn.Linear(28 * 28, 512),
    nn.Tanh(),
    nn.Linear(512, 10),
    nn.Softmax(dim=1)
)

model_student = nn.Sequential(
   # TODO: Build your own MLP for MNIST classification
   nn.Conv2d(1, 32, kernel_size=3, padding=1),
    nn.BatchNorm2d(32),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(32, 64, kernel_size=3, padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Flatten(),                 
    nn.Linear(64 * 7 * 7, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 10),
    nn.Softmax(dim=1)
)

def train_model(model, epochs=10):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    for epoch in range(epochs):
        model.train()           
        total_loss = 0.0

        for images, labels in train_loader:

            # Forward propagation
            outputs = model(images)

            # Cross-Entropy between probabilities and One-hot labels
            loss = -torch.sum(
                labels * torch.log(outputs.clamp_min(1e-8)),
                dim=1
            ).mean()

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        train_loss = total_loss / len(train_loader)
        # -------------------------
        # Validation
        # -------------------------
        model.eval()

        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in test_loader:

                # Forward propagation
                outputs = model(images)

                # Cross-Entropy Loss
                loss = -torch.sum(
                    labels * torch.log(outputs.clamp_min(1e-8)),
                    dim=1
                ).mean()

                val_loss += loss.item()

                # Predicted and Ground-truth Labels
                predicted = torch.argmax(outputs, dim=1)
                ground_truth = torch.argmax(labels, dim=1)

                correct += (predicted == ground_truth).sum().item()
                total += labels.size(0)

        val_loss /= len(test_loader)
        val_accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.2f}%"
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_accuracy)
    return history

print("=== MLP ===")
hist_mlp = train_model(model_mlp)

print("=== CNN ===")
hist_cnn = train_model(model_student)


# ----- 파라미터 수 -----
params_mlp = sum(p.numel() for p in model_mlp.parameters())
params_cnn = sum(p.numel() for p in model_student.parameters())
print(f"MLP params: {params_mlp:,}")
print(f"CNN params: {params_cnn:,}")

# ----- 요약 표 -----
print("\n| Model | Params | Train Loss | Val Loss | Val Acc |")
print("|---|---|---|---|---|")
for name, h, p in [("MLP", hist_mlp, params_mlp), ("CNN", hist_cnn, params_cnn)]:
    print(f"| {name} | {p:,} | {h['train_loss'][-1]:.4f} | "
          f"{h['val_loss'][-1]:.4f} | {h['val_acc'][-1]:.2f}% |")

# ----- 비교 그래프: Loss + Accuracy -----
epochs = range(1, 11)
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs, hist_mlp["train_loss"], "--", label="MLP train")
plt.plot(epochs, hist_mlp["val_loss"], label="MLP val")
plt.plot(epochs, hist_cnn["train_loss"], "--", label="CNN train")
plt.plot(epochs, hist_cnn["val_loss"], label="CNN val")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, hist_mlp["val_acc"], label="MLP")
plt.plot(epochs, hist_cnn["val_acc"], label="CNN")
plt.xlabel("Epoch"); plt.ylabel("Val Accuracy (%)"); plt.title("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("fig_comparison.png", dpi=200) 
plt.show()


# -------------------------
# Prediction Visualization
# -------------------------
model_student.eval()

test_images, labels = next(iter(test_loader))

with torch.no_grad():
    outputs = model_student(test_images)
    predicted = torch.argmax(outputs, dim=1)
    ground_truth = torch.argmax(labels, dim=1)

plt.figure(figsize=(15, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(test_images[i].squeeze(), cmap="gray")   # images → test_images
    
    plt.title(
        f"Predicted: {predicted[i].item()}\n"
        f"Actual: {ground_truth[i].item()}",
        color="green" if predicted[i] == ground_truth[i] else "red"
    )

    plt.axis("off")

plt.tight_layout()
plt.savefig("fig_test_predictions.png", dpi=200)
plt.show()

# Predict my own digit
from PIL import Image, ImageOps, ImageFilter
import numpy as np

def preprocess_digit(image_path, ink_ratio=0.5, thicken=True):
    img = Image.open(image_path).convert("L")
    arr = np.array(img).astype(np.float32)

    bg = np.median(arr)
    ink = np.clip(bg - arr, 0, None)

    ink = ink / ink.max()
    ink[ink < ink_ratio] = 0

    ys, xs = np.where(ink > 0)
    ink = ink[ys.min():ys.max()+1, xs.min():xs.max()+1]
    digit = Image.fromarray((ink * 255).astype(np.uint8))

    w, h = digit.size
    scale = 20 / max(h, w)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    digit = digit.resize((new_w, new_h), Image.LANCZOS)

    if thicken:
        digit = digit.filter(ImageFilter.MaxFilter(3))

    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - digit.size[0]) // 2, (28 - digit.size[1]) // 2))

    x = torch.tensor(np.array(canvas), dtype=torch.float32) / 255.0
    return x.reshape(1, 1, 28, 28)

def test_all_digits(model, folder="."):
    model.eval()
    plt.figure(figsize=(15, 6))
    correct = 0

    for d in range(10):
        x = preprocess_digit(f"{folder}/digit_{d}.png", thicken=False)

        with torch.no_grad():
            output = model(x)
            pred = torch.argmax(output, dim=1).item()
            confidence = output[0, pred].item() * 100

        correct += (pred == d)

        plt.subplot(2, 5, d + 1)
        plt.imshow(x.squeeze(), cmap="gray")
        plt.title(
            f"Actual: {d} / Pred: {pred}\n({confidence:.1f}%)",
            color="green" if pred == d else "red"
        )
        plt.axis("off")

    print(f"Accuracy on my digits: {correct}/10")
    plt.tight_layout()
    plt.savefig("fig_my_digits.png", dpi=200)
    plt.show()

test_all_digits(model_student)