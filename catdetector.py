import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

# Download and load the data
transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
)

dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform
)


print("Dataset loaded!")
print(f"Total images: {len(dataset)}")
# CIFAR10 classes
classes = [
    "plane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


cat_class = 3
cat = []
non_cat = []
for image, label in dataset:
    if label == cat_class:
        cat.append((image, 1))
    elif len(non_cat) < 5000:
        non_cat.append((image, 0))

final_data = cat + non_cat
random.shuffle(final_data)
print(f"cat images :{len(cat)}")
print(f"non-cat images :{len(non_cat)}")
train_data = final_data[0:8000]
test_data = final_data[8000 : len(final_data)]
test_shuffle = False
data_loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)
test_data_loader = torch.utils.data.DataLoader(test_data, batch_size=32, shuffle=False)


class cat_detector(nn.Module):
    def __init__(self):
        super().__init__()
        channels_in = 3
        num_filters = 32
        filter_size = 3
        self.conv1 = nn.Conv2d(channels_in, num_filters, filter_size)
        channels_in = 32
        num_filters = 64
        filter_size = 3
        self.conv2 = nn.Conv2d(channels_in, num_filters, filter_size)
        self.fc1 = nn.Linear(50176, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(-1, 64 * 28 * 28)
        x = self.fc1(x)
        x = torch.sigmoid(x)
        return x


model = cat_detector()
print(model)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
for i in range(5):
    for images, label in data_loader:
        optimizer.zero_grad()
        prediction = model(images)
        loss = criterion(prediction, label.float().unsqueeze(1))
        loss.backward()  # calculate gradients
        optimizer.step()  # adjust filter values
        print(f"Epoch {i + 1}, Loss: {loss.item():.4f}")


correct = 0
total = 0

for images, labels in test_data_loader:
    predictions = model(images)
    predicted = (predictions > 0.5).float()
    correct += (predicted.squeeze() == labels.float()).sum().item()
    total += labels.size(0)

print(f"Accuracy: {100 * correct / total:.2f}%")
