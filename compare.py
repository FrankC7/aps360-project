import os
import sys
import random
import cv2
import numpy as np
import torch
from typing import List, Tuple, Dict, Any

# 1. Import baseline CV functions directly from workspace baseline.py
try:
    import baseline
    from baseline import (
        segment_expression_image,
        parse_structural_layout,
        build_final_latex,
        parse_crohme_line,
        find_corresponding_image,
        harvest_isolated_symbols,
    )
except ImportError:
    print("[Error] Could not find baseline.py. Save this file alongside baseline.py.")
    sys.exit(1)

# 2. Import deep learning sequence networks from workspace model.py
try:
    from model import HMER_Model
except ImportError:
    print("[Error] Could not import HMER_Model from model.py.")
    sys.exit(1)

# Dynamically fall back depending on the modules in the workspace
try:
    import joblib
except ImportError:
    import pickle as joblib


# =====================================================================
# 1. DYNAMIC VOCABULARY GENERATION
# =====================================================================

def construct_vocab_from_file(
    train_txt: str, 
    expected_size: int = None
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Scans the training annotation file to extract unique math tokens and builds
    the precise sequence mapping matching indices for HMER model evaluation.
    """
    print(f"Constructing vocabulary from dataset tracking lists: {train_txt}...")
    symbols = set()
    
    with open(train_txt, "r", encoding="utf-8") as f:
        for line in f:
            _, gt_symbols, _, _ = parse_crohme_line(line)
            for s in gt_symbols:
                symbols.add(s)

    # Sort characters alphabetically for stable, deterministic ordering
    sorted_symbols = sorted(list(symbols))
    
    # Prepend baseline deep learning system tokens
    special_tokens = ["<pad>", "<sos>", "<eos>", "<unk>"]
    full_vocab = special_tokens + sorted_symbols

    # Adjust mapping sizing limits to match loaded neural weights dimensions
    if expected_size is not None and len(full_vocab) != expected_size:
        print(f" -> Mapping matched: {len(full_vocab)} classes found. Target dimension: {expected_size}")
        if len(full_vocab) < expected_size:
            # Pad with generic unk indices to align matrices safely
            padding_needed = expected_size - len(full_vocab)
            full_vocab += [f"<pad_ext_{i}>" for i in range(padding_needed)]
        else:
            full_vocab = full_vocab[:expected_size]

    token2id = {token: idx for idx, token in enumerate(full_vocab)}
    id2token = {idx: token for token, idx in token2id.items()}
    return token2id, id2token


# =====================================================================
# 2. IMAGE PREPROCESSING FOR DEEP LEARNING MODEL
# =====================================================================

def preprocess_for_dl(
    img_path: str, 
    target_h: int = 128, 
    target_w: int = 400
) -> torch.Tensor:
    """
    Transforms clean CROHME source files to target 128x400 shapes:
    Inverts color arrays, shifts bounding boundaries, and formats matrix vectors.
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Missing file payload: {img_path}")

    # White strokes on black background sequence inversion
    img_inverted = 255 - img

    # Fit scaling bounds maintaining original aspect ratio
    h, w = img_inverted.shape
    scale = min(target_h / h, target_w / w)
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    resized = cv2.resize(img_inverted, (nw, nh), interpolation=cv2.INTER_AREA)

    # Center resized content onto 128x400 black canvas
    canvas = np.zeros((target_h, target_w), dtype=np.float32)
    dy = (target_h - nh) // 2
    dx = (target_w - nw) // 2
    canvas[dy:dy+nh, dx:dx+nw] = resized / 255.0  # Normalize to [0.0, 1.0]

    return torch.from_numpy(canvas).unsqueeze(0).unsqueeze(0)  # Shape: [1, 1, 128, 400]


# =====================================================================
# 3. SEQUENCE DECODING HELPER
# =====================================================================

def decode_dl_outputs(indices: List[int], id2token: Dict[int, str]) -> str:
    tokens = [id2token.get(idx, "") for idx in indices]
    clean_tokens = [t for t in tokens if t not in ["<pad>", "<sos>", "<eos>", "<unk>"]]
    return "".join(clean_tokens)


# =====================================================================
# 4. MAIN COMPARISON PIPELINE
# =====================================================================

def main():
    DATA_ROOT = "data"
    TRAIN_TXT = os.path.join(DATA_ROOT, "crohme2019", "crohme2019_train.txt")
    TEST_TXT = os.path.join(DATA_ROOT, "crohme2019", "crohme2019_test.txt")
    HMER_WEIGHTS_PATH = os.path.join("checkpoints", "best_hmer_model.pth")

    NUM_SAMPLES = 5  # Number of random images to evaluate

    print("\n" + "="*60)
    print("            HMER MODEL COMPARISON BENCHMARK ENGINE")
    print("="*60)

    # --- Step 1: Detect Neural Model Dimension Boundaries ---
    expected_vocab_size = 111  # Standard HMER class dimension fallback
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device target: {device.type.upper()}")

    if os.path.exists(HMER_WEIGHTS_PATH):
        try:
            state_dict = torch.load(HMER_WEIGHTS_PATH, map_location="cpu")
            # Extract expected dictionary depth boundary from trained tensor shape
            if "decoder.embedding.weight" in state_dict:
                expected_vocab_size = state_dict["decoder.embedding.weight"].shape[0]
                print(f"Detected expected network vocab size parameter: {expected_vocab_size}")
        except Exception as e:
            print(f"[Warning] Failed scanning weights architecture profiles: {e}")
    else:
        print(f"[Warning] Model state checkpoints missing at {HMER_WEIGHTS_PATH}.")

    # --- Step 2: Extract Vocabulary Dynamic Maps ---
    if not os.path.exists(TRAIN_TXT):
        print(f"[Error] Dataset index file not found at: {TRAIN_TXT}")
        sys.exit(1)

    token2id, id2token = construct_vocab_from_file(TRAIN_TXT, expected_vocab_size)

    # --- Step 3: Run In-Memory Fitting for KNN Baseline Classifier ---
    print("\nLoading training corpus components for in-memory KNN training...")
    try:
        from sklearn.neighbors import KNeighborsClassifier
        X_train, y_train = harvest_isolated_symbols(TRAIN_TXT, DATA_ROOT)
        
        print("Training Classical KNN Classifier in RAM...")
        knn_classifier = KNeighborsClassifier(n_neighbors=3, weights='distance')
        knn_classifier.fit(X_train, y_train)
        print("KNN Classifier training complete!")
    except Exception as e:
         print(f"[Error] Failed constructing KNN in memory: {e}")
         sys.exit(1)

    # --- Step 4: Assemble Deep Learning Architecture Model ---
    print("\nConfiguring Deep Learning Sequence Network...")
    hmer_model = HMER_Model(
        vocab_size=len(token2id),
        sos_idx=token2id.get("<sos>", 1),
        eos_idx=token2id.get("<eos>", 2),
        pad_idx=token2id.get("<pad>", 0)
    ).to(device)

    if os.path.exists(HMER_WEIGHTS_PATH):
        try:
            hmer_model.load_state_dict(torch.load(HMER_WEIGHTS_PATH, map_location=device))
            print("Loaded Best HMER Neural Sequence Weights successfully.")
        except Exception as e:
            print(f"[Error] Weight map mismatch applying state tensors: {e}")
            print("Running in verification dummy weight mapping mode instead.")
    else:
        print("[Warning] Running neural predictions with random state initialization.")

    hmer_model.eval()

    # --- Step 5: Route Testing Images & Run Evaluation ---
    if not os.path.exists(TEST_TXT):
        print(f"[Error] Missing index track records: {TEST_TXT}")
        sys.exit(1)

    with open(TEST_TXT, "r", encoding="utf-8") as f:
        test_lines = [line.strip() for line in f if line.strip()]

    valid_samples = []
    for line in test_lines:
        inkml_p, gt_symbols, _, gt_latex = parse_crohme_line(line)
        if not gt_symbols:
            continue
        
        img_path = find_corresponding_image(inkml_p, DATA_ROOT)
        if img_path and os.path.exists(img_path):
            valid_samples.append((img_path, gt_latex))

    if not valid_samples:
        print("[Error] Image resolution failed. Check your data paths on disk.")
        sys.exit(1)

    selected_samples = random.sample(valid_samples, min(NUM_SAMPLES, len(valid_samples)))
    print(f"\nEvaluating performance across {len(selected_samples)} test samples...\n")

    # Run predictions
    for idx, (path, ground_truth) in enumerate(selected_samples, 1):
        print("-" * 75)
        print(f"TEST SAMPLE {idx} / {len(selected_samples)}")
        print("-" * 75)
        print(f"Image Path     : {os.path.normpath(path)}")
        print(f"Ground Truth   : {ground_truth}")

        # prediction logic - CV Baseline
        baseline_pred = ""
        try:
            rois, coords = segment_expression_image(path)
            if rois:
                pred_elements = knn_classifier.predict(np.array(rois, dtype=np.float32))
                categories = parse_structural_layout(coords, alpha=0.22)
                baseline_pred = build_final_latex(pred_elements, categories)
        except Exception as e:
            baseline_pred = f"[Evaluation Failure: {e}]"
        print(f"CV Baseline    : {baseline_pred}")

        # prediction logic - Deep Learning Network
        dl_pred = ""
        try:
            input_tensor = preprocess_for_dl(path).to(device)
            with torch.no_grad():
                predicted_indices = hmer_model.beam_search(input_tensor, beam_size=3)
                dl_pred = decode_dl_outputs(predicted_indices, id2token)
        except Exception as e:
            dl_pred = f"[Evaluation Failure: {e}]"
        print(f"Deep Learning  : {dl_pred}")
        print("-" * 75 + "\n")


if __name__ == "__main__":
    main()