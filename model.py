import torch, torch.nn as nn
import numpy as np
import pickle


class RNNModel(nn.Module):
    def __init__(self, ind, hid=64, nl=2, typ='lstm', out_dim=20):
        super().__init__()
        cls = nn.LSTM if typ == 'lstm' else nn.GRU
        self.rnn = cls(ind, hid, nl, batch_first=True, dropout=0.1)
        self.fc = nn.Sequential(nn.Linear(hid, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, out_dim))

    def forward(self, x):
        return self.fc(self.rnn(x)[0][:, -1, :])


class ThermalPredictor:
    def __init__(self, model_path="thermal_api/temp_predictor.pt", scalers_path="thermal_api/scalers.pkl"):
        self.model = RNNModel(3, out_dim=20)
        self.model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
        self.model.eval()
        with open(scalers_path, 'rb') as f:
            s = pickle.load(f)
        self.s_t = s['s_t']
        self.s_e = s['s_e']
        self.s_y = s['s_y']
        self.n_past = s['N_PAST']
        self.n_future = s['N_FUTURE']

    def predict(self, temp_seq, volt_seq, curr_seq):
        """Input: lists of length N_PAST. Output: list of N_FUTURE predicted temps."""
        temp_norm = self.s_t.transform(np.array(temp_seq).reshape(-1, 1)).flatten()
        ec = np.column_stack([volt_seq, curr_seq])
        ec_norm = self.s_e.transform(ec)
        X = np.column_stack([temp_norm, ec_norm[:, 0], ec_norm[:, 1]])
        X = torch.FloatTensor(X).reshape(1, self.n_past, 3)
        with torch.no_grad():
            out = self.model(X).numpy()
        return self.s_y.inverse_transform(out.reshape(-1, 1)).flatten().tolist()
