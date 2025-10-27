import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import numpy as np
import random

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ladujemy
X_train = torch.load("data/processed/data_X_train_totensor.pt")
y_train = torch.load("data/processed/data_y_train_totensor.pt")

# hiperparametry są jak giroskop
input_size = X_train.shape[1]
hidden_size = 384
num_layers = 3
output_size = 1
batch_size = 32
learning_rate = 2e-5
goal_loss = 0.005
dropout_rate = 0.4

# logarytm klasycznie
y_train_tensor = torch.log1p(y_train).view(-1, 1)

# dataloader
train_dataset = TensorDataset(X_train.unsqueeze(1), y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# model gru, wbudowany pytorcha
class GRURegressor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.2):
        super(GRURegressor, self).__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return out

model = GRURegressor(input_size, hidden_size, num_layers, output_size, dropout_rate)

#loss, optimizer i learning rate decay
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=30)

# uczenie
best_loss = float('inf')
while best_loss > goal_loss: #petla goal loss stop ale z breakiem na za niskie lr
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        out = model(X_batch)
        loss = criterion(out, y_batch)
        loss.backward()
        optimizer.step()
    scheduler.step(loss.detach())

    if loss.item() < best_loss:
        best_loss = loss.item()

    print(f"Loss: {loss.item():.6f}, LR: {optimizer.param_groups[0]['lr']:.7f}")

    if optimizer.param_groups[0]['lr'] < 1e-7:
        print("learning rate too low. stopping .")
        break

# zapisujemy model
models_dir = Path(__file__).resolve().parent / "models"
models_dir.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), models_dir / "gru_model.pt")
print(f"model GRU zapisany do {models_dir}")
