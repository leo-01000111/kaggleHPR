import torch
from pathlib import Path
import pandas as pd
from gru_model import GRURegressor#IMPORTANT : doing this imporet TRIGGERS the training

# sciezki
BASE_DIR = Path(__file__).resolve().parent
models_dir = BASE_DIR / "models"
data_dir = BASE_DIR.parent / "data/processed"
raw_dir = BASE_DIR.parent / "data/raw"
submission_dir = BASE_DIR.parent / "submissions"
submission_dir.mkdir(exist_ok=True)

# ladujemy model - nadal trzeba ręcznie upewnic się ze rozmiary się zgadzają
input_size = 92
hidden_size = 384
num_layers = 3
output_size = 1
dropout_rate = 0.4

model = GRURegressor(input_size, hidden_size, num_layers, output_size, dropout_rate)
model.load_state_dict(torch.load(models_dir / "gru_model.pt", map_location="cpu"))
model.eval()

# tensor testowy
X_test = torch.load(data_dir / "data_X_test_totensor.pt")

# estymacja
with torch.no_grad():
    outputs_log = model(X_test.unsqueeze(1))
    predictions = torch.expm1(outputs_log)

# zapisanie csv
test_ids = pd.read_csv(raw_dir / "test.csv")["Id"]

submission = pd.DataFrame({
    "Id": test_ids, 
    "SalePrice": predictions.squeeze().numpy()})

submission_file = submission_dir / "gru_predictions.csv"
submission.to_csv(submission_file, index=False)
print(f"estymacja GRU zapisana w  {submission_file}")
