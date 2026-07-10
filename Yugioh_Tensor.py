import torch.nn as nn
import torch.nn.functional as F

class YugiohBrain(nn.Module):
    def __init__(self, state_size, action_size):
        super(YugiohBrain, self).__init__()
        # Fully connected layers to process game vectors
        self.fc1 = nn.Linear(state_size, 512)
        self.fc2 = nn.Linear(512, 1024)
        self.fc3 = nn.Linear(1024, 512)
        
        # Output layer: Q-value for every possible macro-action
        self.action_head = nn.Linear(512, action_size)
        
    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        q_values = self.action_head(x)
        return q_values # Highest Q-value = Next move the AI makes
