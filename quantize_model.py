import torch
import torch.nn as nn
import os
import copy

from model import SuspiciousActivityLSTM

# Paths
MODEL_PATH = "models/best_model_stratified.pth"
OUTPUT_PATH = "models/sad_mart_int8.pth"

print("========== SAD-MART INT8 QUANTIZATION ==========")

# CPU quantization
torch.backends.quantized.engine = "onednn"

# Load original model
model = SuspiciousActivityLSTM()

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

state_dict = (
    checkpoint["model_state"]
    if "model_state" in checkpoint
    else checkpoint
)

model.load_state_dict(state_dict)
model.eval()

print("Original model loaded successfully!")

# Preserve original model
quantized_model = copy.deepcopy(model)

# Apply dynamic INT8 quantization
quantized_model = torch.ao.quantization.quantize_dynamic(
    quantized_model,
    {nn.LSTM, nn.Linear},
    dtype=torch.qint8
)

quantized_model.eval()

print("INT8 quantization completed!")

# Save quantized model
torch.save(quantized_model, OUTPUT_PATH)

# Compare file sizes
original_size = os.path.getsize(MODEL_PATH) / (1024 * 1024)
quantized_size = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)

reduction = (1 - quantized_size / original_size) * 100

print("\n========== RESULTS ==========")
print(f"Original size:   {original_size:.2f} MB")
print(f"Quantized size:  {quantized_size:.2f} MB")
print(f"Size reduction:  {reduction:.2f}%")

# Test inference
dummy_input = torch.randn(1, 8, 1280)

with torch.no_grad():
    output = quantized_model(dummy_input)

print("\nInference test successful!")
print("Output:", output)
print("===============================================")