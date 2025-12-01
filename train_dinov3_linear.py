import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import AutoImageProcessor, AutoModel
import os

# ----------------------------
# 配置参数
# ----------------------------
MODEL_NAME = "facebook/dinov3_vit-base"  # small / base / large
DATA_PATH = "./dataset"
BATCH_SIZE = 16
EPOCHS = 20
LR = 3e-4

device = "cuda" if torch.cuda.is_available() else "cpu"
if torch.mps.is_available() :
    device = "mps"

# ----------------------------
# 加载 DINOv3 Processor（含 mean/std）
# ----------------------------
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

# ----------------------------
# torchvision 数据增强
# ----------------------------
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std)
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std)
])

train_ds = datasets.ImageFolder(os.path.join(DATA_PATH, "train"), train_transforms)
val_ds   = datasets.ImageFolder(os.path.join(DATA_PATH, "val"), val_transforms)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

num_classes = len(train_ds.classes)
print("类别数:", num_classes)

# ----------------------------
# 加载 DINOv3 Backbone
# ----------------------------
backbone = AutoModel.from_pretrained(MODEL_NAME)
feature_dim = backbone.config.hidden_size

# 冻结主干
for p in backbone.parameters():
    p.requires_grad = False

# 线性分类头
classifier = nn.Linear(feature_dim, num_classes)

# 完整模型
class DINOv3Classifier(nn.Module):
    def __init__(self, backbone, classifier):
        super().__init__()
        self.backbone = backbone
        self.classifier = classifier

    def forward(self, x):
        outputs = self.backbone(pixel_values=x)
        feat = outputs.last_hidden_state[:, 0]  # CLS token
        return self.classifier(feat)

model = DINOv3Classifier(backbone, classifier).to(device)

optimizer = torch.optim.Adam(classifier.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

# ----------------------------
# 训练和验证函数
# ----------------------------
def train_one_epoch(epoch):
    model.train()
    total, correct, loss_sum = 0, 0, 0

    for img, label in train_loader:
        img, label = img.to(device), label.to(device)

        optimizer.zero_grad()
        output = model(img)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * img.size(0)
        _, pred = output.max(1)
        correct += pred.eq(label).sum().item()
        total += img.size(0)

    print(f"[Epoch {epoch}] Train Acc={correct/total:.4f} Loss={loss_sum/total:.4f}")

def validate(epoch):
    model.eval()
    total, correct = 0, 0

    with torch.no_grad():
        for img, label in val_loader:
            img, label = img.to(device), label.to(device)
            output = model(img)
            _, pred = output.max(1)
            correct += pred.eq(label).sum().item()
            total += img.size(0)

    acc = correct / total
    print(f"[Epoch {epoch}] Val Acc={acc:.4f}")
    return acc

# ----------------------------
# 主训练循环
# ----------------------------
best_acc = 0

for epoch in range(1, EPOCHS + 1):
    train_one_epoch(epoch)
    val_acc = validate(epoch)

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "dinov3_linear_best.pth")
        print(">>> 保存最佳模型:", best_acc)

print("训练完成，最佳精度:", best_acc)
