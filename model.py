import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        
        # Block 1
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)

        # Block 2
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.dropout2 = nn.Dropout(0.25)
        
        # Fully Connected
        self.fc1 = nn.Linear(128 * 7 * 7, 256) # 7x7 is the size after pooling twice
        self.bn4 = nn.BatchNorm1d(256)
        self.dropout3 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        # Block 1
        x = self.conv1(x)
        x = F.relu(self.bn1(x))
        x = self.conv2(x)
        x = F.relu(self.bn2(x))
        x = self.pool(x)
        x = self.dropout1(x)
        
        # Block 2
        x = self.conv3(x)
        x = F.relu(self.bn3(x))
        x = self.pool(x)
        x = self.dropout2(x)
        
        # Flatten
        x = torch.flatten(x, 1)
        
        # Dense
        x = self.fc1(x)
        x = F.relu(self.bn4(x))
        x = self.dropout3(x)
        x = self.fc2(x)
        
        output = F.log_softmax(x, dim=1)
        return output