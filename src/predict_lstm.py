import torch
from pathlib import Path
import pandas as pd
import random
from lstm_model import LSTMRegressor #IMPORTANT : doing this imporet TRIGGERS the training

# sciezki, do pobierania i zapisywania
BASE_DIR = Path(__file__).resolve().parent
models_dir = BASE_DIR / "models"
data_dir = BASE_DIR.parent / "data/processed"
raw_dir = BASE_DIR.parent / "data/raw"
submission_dir = BASE_DIR.parent / "submissions"
submission_dir.mkdir(exist_ok=True)

# ladujemy model - ten sam problem co wcześniej że wymiary muszą się zgadzać
input_size = 92
hidden_size = 256
num_layers = 3
output_size = 1

model = LSTMRegressor(input_size, hidden_size, num_layers, output_size)
model.load_state_dict(torch.load(models_dir / "lstm_model.pt", map_location=torch.device("cpu")))
model.eval()

#ladujemy dane
X_test = torch.load(data_dir / "data_X_test_totensor.pt")


# przewidujemy
with torch.no_grad():
    outputs_log = model(X_test.unsqueeze(1))
    predictions = torch.expm1(outputs_log)

# zapisujemy
test_ids = pd.read_csv(raw_dir / "test.csv")["Id"]

submission = pd.DataFrame({
    "Id": test_ids, 
    "SalePrice": predictions.squeeze().numpy()})

submission_file = submission_dir / "lstm_predictions.csv"
submission.to_csv(submission_file, index=False)

print(f"przewidywania LSTM zapisane do {submission_file}")
