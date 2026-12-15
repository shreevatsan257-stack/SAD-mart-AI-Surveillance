import torch
import numpy as np
import onnxruntime as ort

from model import SuspiciousActivityLSTM

# Paths
CHECKPOINT_PATH = "models/best_model_stratified.pth"
ONNX_PATH = "models/sad_mart_fp32.onnx"

# Load PyTorch model
print("Loading PyTorch FP32 model...")

model = SuspiciousActivityLSTM(
    feature_dim=1280,
    hidden_size=64,
    num_layers=1
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state"])
model.eval()

# Load ONNX model
print("Loading ONNX model...")

session = ort.InferenceSession(
    ONNX_PATH,
    providers=["CPUExecutionProvider"]
)

# Test input
dummy_input = np.random.randn(1, 8, 1280).astype(np.float32)

# PyTorch inference
with torch.no_grad():
    pytorch_output = model(
        torch.from_numpy(dummy_input)
    ).numpy()

# ONNX inference
onnx_output = session.run(
    ["logits"],
    {"features": dummy_input}
)[0]

# Compare
difference = np.abs(pytorch_output - onnx_output)

print("\n========== ONNX VERIFICATION ==========")

print("PyTorch output:", pytorch_output)
print("ONNX output:   ", onnx_output)

print("Absolute difference:", difference.max())

print("\nONNX verification:",
      "PASSED" if np.allclose(
          pytorch_output,
          onnx_output,
          rtol=1e-4,
          atol=1e-5
      ) else "FAILED")

print("======================================")