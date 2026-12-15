
import torch
import onnx

from model import SuspiciousActivityLSTM

# ==========================================
# CONFIGURATION
# ==========================================

INPUT_PATH = "models/best_model_stratified.pth"
OUTPUT_PATH = "models/sad_mart_fp32.onnx"

DEVICE = torch.device("cpu")

# ==========================================
# LOAD FP32 MODEL
# ==========================================

print("Loading FP32 model...")

model = SuspiciousActivityLSTM(
    feature_dim=1280,
    hidden_size=64,
    num_layers=1
)

checkpoint = torch.load(
    INPUT_PATH,
    map_location=DEVICE,
    weights_only=True
)

# Actual trained weights are stored inside model_state
model.load_state_dict(checkpoint["model_state"])

model.to(DEVICE)
model.eval()

print("FP32 model loaded successfully!")

# ==========================================
# CREATE DUMMY INPUT
# ==========================================

# Batch size = 1
# Sequence length = 8
# Feature dimension = 1280

dummy_input = torch.randn(1, 8, 1280)

# ==========================================
# EXPORT TO ONNX
# ==========================================

print("Exporting model to ONNX...")

torch.onnx.export(
    model,
    dummy_input,
    OUTPUT_PATH,
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["features"],
    output_names=["logits"],
    dynamic_axes={
        "features": {0: "batch_size"},
        "logits": {0: "batch_size"}
    },
    dynamo=False
)

# ==========================================
# VALIDATE ONNX MODEL
# ==========================================

print("Validating ONNX model...")

onnx_model = onnx.load(OUTPUT_PATH)

onnx.checker.check_model(onnx_model)

# ==========================================
# FINAL STATUS
# ==========================================

import os

model_size = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)

print("\n==========================================")
print("       ONNX EXPORT SUCCESSFUL!")
print("==========================================")
print(f"Output file : {OUTPUT_PATH}")
print(f"Model size  : {model_size:.2f} MB")
print("Validation  : PASSED")
print("==========================================")
