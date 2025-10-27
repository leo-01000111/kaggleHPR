import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import numpy as np
import random

# seed nadal tu jest
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)



# pobranie swierzutkich tensorów prosto z piekarni
X_train = torch.load("data/processed/data_X_train_totensor.pt")
y_train = torch.load("data/processed/data_y_train_totensor.pt")

# logarytm do MSE z logarytmu
y_train_tensor = torch.log1p(y_train).view(-1, 1)

# dataloader do uczenia
batch_size = 32
train_dataset = TensorDataset(X_train.unsqueeze(1), y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# hiperparametry
input_size = X_train.shape[1]
hidden_size = 256
num_layers = 3
output_size = 1
learning_rate = 5e-4
goal_loss = 0.05
dropout_rate = 0.25

# lstm, także wbudowany ale stosujemy tu dropout wreszcie
class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.2):
        super(LSTMRegressor, self).__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.drop(out)
        out = self.fc(out)
        return out

model = LSTMRegressor(input_size, hidden_size, num_layers, output_size, dropout=dropout_rate)

# straty i optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-6)

# scheduler na learning rate
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.75, patience=60, min_lr=1e-5
)

# uczenie, wreszcie z goal loss stop a nie stałą iloscią epok. 
#zalety: nie będzie trzeba zgadywać ile ma się uczyć żeby się nauczył
#wady: czasami nigdy nie osiąga zadanego goal loss i jak się wtedy na przykład
#       wyjdzie do biedronki licząc że się wróci do nauczonego modelu a zastanie
#       się learning rate bliskie zeru i ciepły komputer

epoch = 0
loss_value = float('inf')

while loss_value > goal_loss or epoch < 50:#czasami spada bardzo szybko jeśli uda mu się zgadnąć
    epoch += 1
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

    loss_value = loss.item()
    scheduler.step(loss_value)
    
    if epoch % 10 == 0:
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch [{epoch}], Loss: {loss_value:.6f}, LR: {current_lr:.7f}") #printy

# zapisujemy model dla predict_lstm.py
models_dir = Path(__file__).resolve().parent / "models"
models_dir.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), models_dir / "lstm_model.pt")
print(f"model LSTM zapisany i wysłany do {models_dir}")
