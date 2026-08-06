import csv
import os
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# Import components from your existing files
from model import HMER_Model
from train import (
    TRAIN_TXT,
    CROHMEDataset,
    HMERCollator,
    Vocabulary,
    evaluate_epoch_metrics,
)

# =====================================================================
# HYPERPARAMETER OVERRIDE
# =====================================================================
# These MUST match the settings used when you ran the training script
# that produced the .pth file.
EMBED_DIM = 256
ENCODER_DIM = 512
DECODER_DIM = 512

# Test-specific Configurations
DATA_DIR = "data"
TEST_TXT = "data/crohme2019/crohme2019_test.txt"
# Ensure this matches your actual filename
CHECKPOINT_PATH = "./checkpoints/best_hmer_ep50_vbs32_lr0.001_em512.pth"
BATCH_SIZE = 16


class TestingCROHMEDataset(CROHMEDataset):
    def __getitem__(self, idx):
        image_tensor, target_tensor = super().__getitem__(idx)
        img_path, _ = self.samples[idx]
        return image_tensor, target_tensor, img_path


class TestingHMERCollator:
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        images, targets, paths = zip(*batch)
        images = torch.stack(images, dim=0)
        padded_targets = torch.nn.utils.rnn.pad_sequence(
            targets, batch_first=True, padding_value=self.pad_idx
        )
        return images, padded_targets, paths


def predict_latex(model, img_path, vocab, device, target_size=(128, 400)):
    model.eval()
    try:
        image = Image.open(img_path).convert("L")
    except FileNotFoundError:
        return None

    tgt_h, tgt_w = target_size
    image.thumbnail((tgt_w, tgt_h), Image.Resampling.LANCZOS)
    padded_canvas = Image.new("L", (tgt_w, tgt_h), color=255)
    offset_x = (tgt_w - image.width) // 2
    offset_y = (tgt_h - image.height) // 2
    padded_canvas.paste(image, (offset_x, offset_y))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    image_tensor = transform(padded_canvas).unsqueeze(0).to(device)

    with torch.no_grad():
        logits, _ = model(
            image_tensor, targets=None, max_len=150, teacher_forcing_ratio=0.0
        )
        predicted_indices = logits.squeeze(0).argmax(dim=-1).cpu().numpy()
        predicted_tokens = vocab.decode(predicted_indices)

    return " ".join(predicted_tokens)


def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    vocab = Vocabulary()
    vocab.build_vocab(TRAIN_TXT)

    # Initialize model with the OVERRIDDEN dimensions
    model = HMER_Model(
        vocab_size=len(vocab),
        sos_idx=vocab.sos_idx,
        eos_idx=vocab.eos_idx,
        pad_idx=vocab.pad_idx,
        embed_dim=EMBED_DIM,
        encoder_dim=ENCODER_DIM,
        decoder_dim=DECODER_DIM,
    ).to(device)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found at {CHECKPOINT_PATH}")

    print(f"Loading weights from: {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print("Model weights successfully loaded!")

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
    csv_records = []

    with torch.no_grad():
        for images, targets, paths in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            targets = targets.to(device)

            logits, _ = model(
                images,
                targets=None,
                max_len=targets.size(1),
                teacher_forcing_ratio=0.0,
            )

            preds = logits.argmax(dim=-1).cpu().numpy()
            gts = targets[:, 1:].cpu().numpy()

            for pred_seq, gt_seq, img_path in zip(preds, gts, paths):
                p_clean = vocab.decode(pred_seq)
                gt_clean = vocab.decode(gt_seq)
                
                is_exact = 1 if p_clean == gt_clean else 0
                csv_records.append([
                    img_path, 
                    " ".join(p_clean), 
                    " ".join(gt_clean), 
                    is_exact
                ])

            edit_err, exact_acc = evaluate_epoch_metrics(logits, targets, vocab)
            total_edit_err += edit_err
            total_exact_match += exact_acc

    num_batches = len(test_loader)
    print("\n" + "=" * 45)
    print(f"CER: {total_edit_err / num_batches:.4%}")
    print(f"EM Accuracy: {total_exact_match / num_batches:.4%}")
    print("=" * 45)

    with open("model_test_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "pred", "gt", "exact"])
        writer.writerows(csv_records)


if __name__ == "__main__":
    main()