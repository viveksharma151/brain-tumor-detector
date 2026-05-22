import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt

# parameters - standard stuff
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001 # learning rate
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_loaders(data_path):
    # data augmentation to prevent overfitting since medical datasets are usually small
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15), # minor rotations to simulate different scan angles
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # dataset folders should be dataset/train and dataset/val
    train_set = datasets.ImageFolder(os.path.join(data_path, 'train'), transform=train_transforms)
    val_set = datasets.ImageFolder(os.path.join(data_path, 'val'), transform=val_transforms)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    return train_loader, val_loader, train_set.classes

def make_model(num_classes):
    # resnet18 is perfect here - lightweight enough to train without a massive GPU rig
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # freezing early layers to keep the pre-trained ImageNet features
    for p in model.parameters():
        p.requires_grad = False
        
    # custom classifier head for our 4 categories
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4), # standard dropout to keep it from memorizing the training set
        nn.Linear(256, num_classes)
    )
    return model

def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        _, preds = out.max(1)
        total += y.size(0)
        correct += preds.eq(y).sum().item()

    return total_loss / len(loader.dataset), correct / total

def validate(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)

            total_loss += loss.item() * x.size(0)
            _, preds = out.max(1)
            total += y.size(0)
            correct += preds.eq(y).sum().item()

    return total_loss / len(loader.dataset), correct / total

def main():
    data_dir = "./dataset"
    
    if not os.path.exists(data_dir):
        print(f"Error: can't find dataset folder at {data_dir}.")
        print("Please structure your data as follows:")
        print("  dataset/train/<class_folders>")
        print("  dataset/val/<class_folders>")
        return

    if torch.cuda.is_available():
        print(f"CUDA is available! Training on GPU: {torch.cuda.get_device_name(0)} 🚀")
    else:
        print("No GPU detected. Training on CPU... (this might take a while)")

    print("Loading data...")
    train_loader, val_loader, class_names = get_loaders(data_dir)
    print(f"Detected classes: {class_names}")

    model = make_model(len(class_names)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=LR)

    best_val_acc = 0.0
    train_loss_hist, val_loss_hist = [], []
    train_acc_hist, val_acc_hist = [], []

    print("Starting the training loop...")
    for epoch in range(EPOCHS):
        t_loss, t_acc = train_one_epoch(model, train_loader, loss_fn, optimizer)
        v_loss, v_acc = validate(model, val_loader, loss_fn)

        train_loss_hist.append(t_loss)
        val_loss_hist.append(v_loss)
        train_acc_hist.append(t_acc)
        val_acc_hist.append(v_acc)

        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {t_loss:.4f} Acc: {t_acc*100:.2f}% | Val Loss: {v_loss:.4f} Acc: {v_acc*100:.2f}%")

        # save best model weights
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), "tumor_model.pth")
            print("=> Saved best model weights so far!")

    # plot and save training metrics
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_loss_hist, label='Train Loss')
    plt.plot(val_loss_hist, label='Val Loss')
    plt.legend()
    plt.title('Loss Curves')

    plt.subplot(1, 2, 2)
    plt.plot(train_acc_hist, label='Train Accuracy')
    plt.plot(val_acc_hist, label='Val Accuracy')
    plt.legend()
    plt.title('Accuracy Curves')
    plt.savefig('training_curves.png')
    
    print("Done! Training graphs saved to training_curves.png")

if __name__ == "__main__":
    main()
