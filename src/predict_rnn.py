import torch
from pathlib import Path
import pandas as pd

# pobranie rnn z rnn_model.py
from rnn_model import RNNRegressor  #IMPORTANT : doing this imporet TRIGGERS the training

#sciezki zeby ladnie dane pobrac i zapisac
BASE_DIR = Path(__file__).resolve().parent
models_dir = BASE_DIR / "models"
models_dir.mkdir(parents=True, exist_ok=True)

data_dir = BASE_DIR.parent / "data" / "processed"
raw_dir = BASE_DIR.parent / "data" / "raw"
submission_dir = BASE_DIR.parent / "submissions"
submission_dir.mkdir(exist_ok=True)

#ladowanie modelu
input_size = 80    
hidden_size = 512
num_layers = 3
output_size = 1

model = RNNRegressor(input_size, hidden_size, num_layers, output_size)
model_path = models_dir / "rnn_model.pt"
model.load_state_dict(torch.load(model_path))
model.eval()

'''
Zdecydowanie powinienem był zrobić tak by rnn_model.py eksportowało wraz z modelem 
także plik tekstowy opisujący rozmiary i parametry modelu, żeby tu nie trzeba było ręcznie tego wpisywać
'''

#ladowanie danych testowych
X_test = torch.load(data_dir / "data_X_test_totensor.pt")

#przewidywania
with torch.no_grad():
    outputs_log = model(X_test.unsqueeze(1))
    predictions = torch.expm1(outputs_log)  # usuwamy logarytm

#eksport csv
test_ids = pd.read_csv(raw_dir / "test.csv")["Id"]

submission = pd.DataFrame({
    "Id": test_ids,
    "SalePrice": predictions.squeeze().numpy()
})

submission_file = submission_dir / "rnn_predictions.csv"
submission.to_csv(submission_file, index=False)

print(f"Estymata cen zapisana do {submission_file}")
