import torch
import torch.nn as nn
import os

class SuspiciousActivityLSTM(nn.Module):
    def __init__(self, feature_dim: int = 1280, hidden_size: int = 64, num_layers: int = 1):
        super(SuspiciousActivityLSTM, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        
        # This matches 'norm.weight' in your checkpoint
        self.norm = nn.LayerNorm(hidden_size)
        
        # THE FINAL SURGICAL MAPPING:
        # Index 0: Dropout/Activation -> NO WEIGHTS (Fixes 'Missing key 0')
        # Index 1: Linear(64, 64)     -> WEIGHTS EXIST
        # Index 2: Dropout/Activation -> NO WEIGHTS
        # Index 3: Dropout/Activation -> NO WEIGHTS
        # Index 4: Linear(64, 1)      -> WEIGHTS EXIST
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),            # 0
            nn.Linear(hidden_size, 64), # 1
            nn.ReLU(),                  # 2
            nn.Dropout(0.3),            # 3
            nn.Linear(64, 1)            # 4
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        last_out = self.norm(last_out)
        return self.classifier(last_out)

    def predict_proba(self, x):
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))

if __name__ == "__main__":
    print("--- SAD-mart Model Diagnostic (The Master Key) ---")
    model = SuspiciousActivityLSTM()
    checkpoint_path = r"C:\Users\hp\Downloads\web_scrapping\src\models\best_model_v1.pth"
    
    if os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            state_dict = checkpoint["model_state"] if "model_state" in checkpoint else checkpoint
            
            # This binds weights to 1 and 4, leaving 0, 2, and 3 empty.
            model.load_state_dict(state_dict)
            print("✅ SUCCESS! The model architecture and weights are 100% synced.")
            print("Your project is ready for the final submission!")
        except Exception as e:
            print(f"❌ LOAD FAILED: {e}")
    else:
        print(f"⚠️ File not found at: {checkpoint_path}")