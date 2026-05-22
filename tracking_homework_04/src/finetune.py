import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
import os

import boto3

s3 = boto3.client(
    "s3",
    endpoint_url="http://localhost:9000",
    aws_access_key_id="minioadmin",
    aws_secret_access_key="minioadmin"
)

s3.download_file(
    "mlmodels",
    "base_model.pth",
    "models/base_model.pth"
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

class ImageDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.root_dir = Path(root_dir)
        self.transform = transform
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path = self.root_dir / self.data.iloc[idx]['file_name']
        image = Image.open(img_path).convert('RGB')
        label = self.data.iloc[idx]['label']
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

model = models.resnet18(pretrained=True)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)
model = model.to(device)

print(f'Model architecture:')
print(model)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    for images, labels in tqdm(dataloader, desc='Training'):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds)
    
    return epoch_loss, epoch_acc, epoch_f1

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Validation'):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds)
    epoch_precision = precision_score(all_labels, all_preds)
    epoch_recall = recall_score(all_labels, all_preds)
    
    return epoch_loss, epoch_acc, epoch_f1, epoch_precision, epoch_recall

model.load_state_dict(torch.load("models/base_model.pth", map_location=device))
model = model.to(device)

num_epochs = 5

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
train_dataset_2 = ImageDataset(
    csv_file="ai-vs-human-generated-dataset-hw/Train_2/train.csv",
    root_dir="ai-vs-human-generated-dataset-hw/Train_2",
    transform=train_transform
)

test_dataset_2 = ImageDataset(
    csv_file="ai-vs-human-generated-dataset-hw/Test_2/test.csv",
    root_dir="ai-vs-human-generated-dataset-hw/Test_2",
    transform=test_transform
)

train_loader_2 = DataLoader(train_dataset_2, batch_size=8, shuffle=True, num_workers=0)
test_loader_2 = DataLoader(test_dataset_2, batch_size=8, shuffle=False, num_workers=0)

writer = SummaryWriter("logs/finetune")

for epoch in range(num_epochs):
    train_loss, train_acc, train_f1 = train_epoch(
        model, train_loader_2, criterion, optimizer, device
    )
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Accuracy/train", train_acc, epoch)
    writer.add_scalar("F1/train", train_f1, epoch)
    print(train_loss, train_acc, train_f1)

writer.close()

test_loss, test_acc, test_f1, test_precision, test_recall = validate(
    model,
    test_loader_2,
    criterion,
    device
)

writer.add_scalar("Loss/test", test_loss)
writer.add_scalar("Accuracy/test", test_acc)
writer.add_scalar("F1/test", test_f1)
writer.add_scalar("Precision/test", test_precision)
writer.add_scalar("Recall/test", test_recall)

print("\nTest metrics:")
print(f"Loss: {test_loss:.4f}")
print(f"Accuracy: {test_acc:.4f}")
print(f"F1: {test_f1:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall: {test_recall:.4f}")


finetune_params = {
    "batch_size": 8,
    "learning_rate": 1e-4,
    "epochs": num_epochs
}

os.makedirs("params", exist_ok=True)

import json

with open("params/finetune_params.json", "w") as f:
    json.dump(finetune_params, f, indent=4)


torch.save(model.state_dict(), "models/finetuned_model.pth")

s3.upload_file(
    "models/finetuned_model.pth",
    "mlmodels",
    "finetuned_model.pth"
)

print("Fine-tuned model uploaded to MinIO")