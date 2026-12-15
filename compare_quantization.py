import os
import time
import torch
import numpy as np
import onnxruntime as ort

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from model import SuspiciousActivityLSTM

# ==========================================
# CONFIGURATION
# ==========================================

torch.backends.quantized.engine = "onednn"

FP32_PATH = "models/best_model_stratified.pth"
INT8_PATH = "models/sad_mart_int8.pth"
ONNX_PATH = "models/sad_mart_fp32.onnx"

TEST_DIR = "cache/test"
THRESHOLD = 0.45

# ==========================================
# LOAD FP32 MODEL
# ==========================================

print("Loading FP32 PyTorch model...")

fp32_model = SuspiciousActivityLSTM()

checkpoint = torch.load(
    FP32_PATH,
    map_location="cpu",
    weights_only=False
)

fp32_model.load_state_dict(checkpoint["model_state"])
fp32_model.eval()

# ==========================================
# LOAD INT8 MODEL
# ==========================================

print("Loading INT8 PyTorch model...")

int8_model = torch.load(
    INT8_PATH,
    map_location="cpu",
    weights_only=False
)

int8_model.eval()

# ==========================================
# LOAD ONNX MODEL
# ==========================================

print("Loading ONNX Runtime model...")

onnx_session = ort.InferenceSession(
    ONNX_PATH,
    providers=["CPUExecutionProvider"]
)

print("\nAll three models loaded successfully!")

# ==========================================
# LOAD TEST DATASET
# ==========================================

files = []

for category, label in [
    ("normal", 0),
    ("abnormal", 1)
]:

    folder = os.path.join(TEST_DIR, category)

    for filename in sorted(os.listdir(folder)):

        if filename.endswith(".npy"):

            files.append(
                (os.path.join(folder, filename), label)
            )

print(f"\nTotal test samples: {len(files)}")

# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate(model, model_name, model_type):

    y_true = []
    y_pred = []

    inference_times = []

    # Warmup
    dummy = np.random.randn(
        1, 8, 1280
    ).astype(np.float32)

    with torch.no_grad():

        for _ in range(5):

            if model_type == "onnx":

                model.run(
                    ["logits"],
                    {"features": dummy}
                )

            else:

                model(torch.from_numpy(dummy))

    print(f"\nEvaluating {model_name}...")

    for filepath, label in files:

        features = np.load(filepath)

        x = features.astype(np.float32)

        start = time.perf_counter()

        if model_type == "onnx":

            logits = model.run(
                ["logits"],
                {"features": x[np.newaxis, ...]}
            )[0]

            probability = 1 / (
                1 + np.exp(-logits.item())
            )

        else:

            tensor = torch.from_numpy(
                x[np.newaxis, ...]
            )

            with torch.no_grad():

                logits = model(tensor)

                probability = torch.sigmoid(
                    logits
                ).item()

        end = time.perf_counter()

        inference_times.append(
            (end - start) * 1000
        )

        prediction = int(
            probability >= THRESHOLD
        )

        y_true.append(label)
        y_pred.append(prediction)

    # Metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    average_latency = np.mean(inference_times)
    median_latency = np.median(inference_times)

    print(f"\n========== {model_name} RESULTS ==========")

    print(f"Samples:          {len(y_true)}")
    print(f"Accuracy:         {accuracy:.4f}")
    print(f"Precision:        {precision:.4f}")
    print(f"Recall:           {recall:.4f}")
    print(f"F1 Score:         {f1:.4f}")
    print(f"Average latency:  {average_latency:.3f} ms")
    print(f"Median latency:   {median_latency:.3f} ms")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "average_latency": average_latency,
        "median_latency": median_latency
    }


# ==========================================
# EVALUATE ALL THREE MODELS
# ==========================================

fp32_results = evaluate(
    fp32_model,
    "FP32 PYTORCH",
    "torch"
)

int8_results = evaluate(
    int8_model,
    "INT8 PYTORCH",
    "torch"
)

onnx_results = evaluate(
    onnx_session,
    "FP32 ONNX",
    "onnx"
)

# ==========================================
# FINAL COMPARISON
# ==========================================

models = {
    "FP32": fp32_results,
    "INT8": int8_results,
    "ONNX": onnx_results
}

print("\n" + "=" * 65)
print("             FINAL MODEL COMPARISON")
print("=" * 65)

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "average_latency",
    "median_latency"
]

print(
    f"{'METRIC':20} "
    f"{'FP32':>12} "
    f"{'INT8':>12} "
    f"{'ONNX':>12}"
)

print("-" * 65)

for metric in metrics:

    print(
        f"{metric.upper():20} "
        f"{fp32_results[metric]:>12.4f} "
        f"{int8_results[metric]:>12.4f} "
        f"{onnx_results[metric]:>12.4f}"
    )

# ==========================================
# MODEL SIZE COMPARISON
# ==========================================

print("\n========== MODEL SIZE COMPARISON ==========")

model_paths = {
    "FP32": FP32_PATH,
    "INT8": INT8_PATH,
    "ONNX": ONNX_PATH
}

for name, path in model_paths.items():

    size = os.path.getsize(path) / (1024 * 1024)

    print(f"{name:10}: {size:.3f} MB")

print("\nEvaluation completed successfully!")