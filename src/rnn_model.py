import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

import numpy as np
import random


#===============SEED=================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

#==============SEED===================

# pobranie swierzutkich tensorów prosto z piekarni
X_train = torch.load("data/processed/data_X_train_totensor.pt")
y_train = torch.load("data/processed/data_y_train_totensor.pt")

# hiperparametry
input_size = X_train.shape[1]   
hidden_size = 256             
num_layers = 3                 
output_size = 1
batch_size = 32
num_epochs = 200 #gru i lstm maja już "target loss stop"
learning_rate = 2e-5  

# tak jak opisali na kaggle, MSE brane z logarytmu żeby cena nie miała znaczenia
y_train_tensor = torch.log1p(y_train).view(-1, 1)

# dataloader do uczenia
train_dataset = TensorDataset(X_train.unsqueeze(1), y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# model rnn (wbudowany - RNN z okreslona liczba warstw i rozmiarem wymiaru ukrytego)
class RNNRegressor(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(RNNRegressor, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = out[:, -1, :]      
        out = self.fc(out)
        return out

model = RNNRegressor(input_size, hidden_size, num_layers, output_size)#wywolanie klasy

# MSE i optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# uczenie
for epoch in range(num_epochs):
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")

# zapisanie modelu (predict_rnn.py go wezmie, otworzy, uzyje, i wygeneruje csv)
models_dir = Path(__file__).resolve().parent / "models"
models_dir.mkdir(parents=True, exist_ok=True)

torch.save(model.state_dict(), models_dir / "rnn_model.pt")
print(f"model RNN nauczony i wysłany do {models_dir}")
