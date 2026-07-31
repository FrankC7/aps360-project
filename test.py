import csv
import os
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# Import components directly from your train.py and model.py to keep code DRY
from model import HMER_Model
from train import (
    DECODER_DIM,
    EMBED_DIM,
    ENCODER_DIM,
    TRAIN_TXT,
    CROHMEDataset,
    HMERCollator,
    Vocabulary,
    evaluate_epoch_metrics,
)

# Test-specific Configurations
DATA_DIR = "data"
TEST_TXT = "data/crohme2019/crohme2019_test.txt"
# CHECKPOINT_PATH = "./checkpoints/best_hmer_model.pth"
BATCH_SIZE = 32

EPOCHS = 100
LEARNING_RATE = 1e-3
EMBED_DIMENSION = 128
model_filename = (f"best_hmer_ep{EPOCHS}_vbs32_lr{LEARNING_RATE}_em{EMBED_DIMENSION}.pth")
CHECKPOINT_PATH = "./checkpoints/" + model_filename

# =====================================================================
# 1. Custom Dataset & Collator subclassing to map path keys
# =====================================================================
class TestingCROHMEDataset(CROHMEDataset):
    """Subclassed Dataset which routes target image paths to the test engine."""

    def __getitem__(self, idx):
        # Fetch the baseline standard image tensor and label tokens
        image_tensor, target_tensor = super().__getitem__(idx)
        img_path, _ = self.samples[idx]
        return image_tensor, target_tensor, img_path


class TestingHMERCollator:
    """Subclassed Collator supporting string paths inside batch loops."""

    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        images, targets, paths = zip(*batch)
        images = torch.stack(images, dim=0)
        padded_targets = torch.nn.utils.rnn.pad_sequence(
            targets, batch_first=True, padding_value=self.pad_idx
        )
        return images, padded_targets, paths


# =====================================================================
# 2. Single Image Inference Function
# =====================================================================
def predict_latex(model, img_path, vocab, device, target_size=(128, 400)):
    """Predicts a LaTeX sequence for a single grayscale image."""
    model.eval()

    try:
        image = Image.open(img_path).convert("L")
    except FileNotFoundError:
        print(f"Error: Could not find image at {img_path}")
        return None

    tgt_h, tgt_w = target_size
    image.thumbnail((tgt_w, tgt_h), Image.Resampling.LANCZOS)

    padded_canvas = Image.new("L", (tgt_w, tgt_h), color=255)
    offset_x = (tgt_w - image.width) // 2
    offset_y = (tgt_h - image.height) // 2
    padded_canvas.paste(image, (offset_x, offset_y))

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    image_tensor = transform(padded_canvas).unsqueeze(0).to(device)

    with torch.no_grad():
        logits, _ = model(
            image_tensor, targets=None, max_len=150, teacher_forcing_ratio=0.0
        )
        predicted_indices = logits.squeeze(0).argmax(dim=-1).cpu().numpy()
        predicted_tokens = vocab.decode(predicted_indices)

    return " ".join(predicted_tokens)


# =====================================================================
# 3. Main Test Execution Orchestration with CSV Serialization
# =====================================================================
def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Re-build Vocabulary
    vocab = Vocabulary()
    vocab.build_vocab(TRAIN_TXT)

    # Initialize model
    model = HMER_Model(
        vocab_size=len(vocab),
        sos_idx=vocab.sos_idx,
        eos_idx=vocab.eos_idx,
        embed_dim=EMBED_DIM,
        encoder_dim=ENCODER_DIM,
        decoder_dim=DECODER_DIM,
    ).to(device)

    # Load checkpoint
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Could not find model checkpoint at {CHECKPOINT_PATH}."
        )

    print(f"Loading trained weights from: {CHECKPOINT_PATH}.")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print("Model weights successfully loaded!")

    # Instantiating custom testing datasets
    print(f"\nEvaluating performance on test dataset: {TEST_TXT}.")
    test_dataset = TestingCROHMEDataset(TEST_TXT, vocab, data_dir=DATA_DIR)
    collator = TestingHMERCollator(vocab.pad_idx)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
    )

    model.eval()
    total_edit_err = 0.0
    total_exact_match = 0.0

    # List to store prediction records for CSV generation
    csv_records = []

    with torch.no_grad():
        for images, targets, paths in tqdm(
            test_loader, desc="Testing", leave=False
        ):
            images = images.to(device)
            targets = targets.to(device)

            # Sequence prediction via greedy decoding (forcing 0.0)
            logits, _ = model(
                images,
                targets=None,
                max_len=targets.size(1),
                teacher_forcing_ratio=0.0,
            )

            # Check correctness sample-by-sample for Logging
            preds = logits.argmax(dim=-1).cpu().numpy()
            gts = targets[:, 1:].cpu().numpy()

            for pred_seq, gt_seq, img_path in zip(preds, gts, paths):
                p_clean = vocab.decode(pred_seq)
                gt_clean = vocab.decode(gt_seq)

                predicted_str = " ".join(p_clean)
                ground_truth_str = " ".join(gt_clean)
                is_exact = 1 if p_clean == gt_clean else 0

                # MODIFICATION: Only record if predicted sequence is an exact match
                if is_exact == 1:
                    csv_records.append(
                        [img_path, predicted_str, ground_truth_str, is_exact]
                    )

            # Track aggregate batch performance
            edit_err, exact_acc = evaluate_epoch_metrics(logits, targets, vocab)
            total_edit_err += edit_err
            total_exact_match += exact_acc

    # Calculate overall metrics
    num_batches = len(test_loader)
    final_cer = total_edit_err / num_batches
    final_em = total_exact_match / num_batches

    print("\n" + "=" * 45)
    print("                 FINAL TEST METRICS            ")
    print("=" * 45)
    print(f"Character Error Rate (CER):   {final_cer:.4%}")
    print(f"Exact Match (EM) Accuracy:    {final_em:.4%}")
    print("=" * 45)

    # Export performance log to CSV
    csv_file_path = "model_test_results.csv"
    with open(csv_file_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["image_path", "predicted_latex", "ground_truth_latex", "exact_match"]
        )
        writer.writerows(csv_records)
    print(f"Saved successful match tracking list to: {csv_file_path}")

    # Live pilot validation
    print("\nRunning live tests on individual images:")
    sample_images = [
        "data/crohme2019/test/ISICal19_1207_em_854.png",
        "data/crohme2019/test/ISICal19_1203_em_786.png",
    ]

    for sample_path in sample_images:
        path_to_check = (
            os.path.join(DATA_DIR, sample_path)
            if not sample_path.startswith(DATA_DIR)
            else sample_path
        )
        if os.path.exists(path_to_check):
            prediction = predict_latex(model, path_to_check, vocab, device)
            print(f"\nImage Path: {path_to_check}")
            print(f"Predicted LaTeX: {prediction}")
        else:
            print(f"\nSample visual file not found: {path_to_check}")


if __name__ == "__main__":
    main()