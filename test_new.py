import argparse
import csv
import os
from typing import List, Optional, Tuple

import editdistance
import torch
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

from model import HMER_Model
from train import DECODER_DIM, EMBED_DIM, ENCODER_DIM, TRAIN_TXT, Vocabulary


DEFAULT_CHECKPOINT_PATH = "./checkpoints/best_hmer_ep50_vbs32_lr0.001.pth"
DEFAULT_DATASET_DIR = "./data/crohme2019"
DEFAULT_BATCH_SIZE = 16
DEFAULT_LIMIT = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained HMER model on the processed mathwriting test split."
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to the .pth checkpoint to evaluate.",
    )
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        help="Root directory containing the processed test images.",
    )
    parser.add_argument(
        "--metadata-path",
        default=None,
        help="Optional path to a metadata.csv file. Defaults to the first metadata.csv found under the dataset directory.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size for batched inference.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Optional limit on the number of test examples to evaluate.",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "cuda", "mps"],
        help="Override the computation device.",
    )
    return parser.parse_args()


def resolve_metadata_path(dataset_dir: str, metadata_path: Optional[str]) -> str:
    if metadata_path is not None:
        metadata_path = os.path.abspath(metadata_path)
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        return metadata_path

    crohme_candidates = [
        os.path.join(dataset_dir, "crohme2019_test.txt"),
        os.path.join(dataset_dir, "crohme2019", "crohme2019_test.txt"),
    ]
    for candidate in crohme_candidates:
        if os.path.exists(candidate):
            return candidate

    matches = []
    for root, _, files in os.walk(dataset_dir):
        if "metadata.csv" in files:
            matches.append(os.path.join(root, "metadata.csv"))

    if not matches:
        raise FileNotFoundError(
            f"No metadata.csv or crohme2019_test.txt file found under dataset directory: {dataset_dir}"
        )

    return matches[0]


def resolve_image_path(file_name: str, dataset_dir: str, metadata_path: str) -> str:
    candidates = []

    if metadata_path.lower().endswith(".txt"):
        if file_name.endswith(".inkml"):
            file_name = file_name[:-6] + ".png"

        # CROHME-relative paths may include a leading crohme2019/ segment.
        candidates.append(os.path.join(dataset_dir, file_name))
        if file_name.startswith("crohme2019" + os.sep):
            candidates.append(os.path.join(dataset_dir, file_name[len("crohme2019" + os.sep) :]))
        candidates.append(os.path.join(os.path.dirname(metadata_path), file_name))
    else:
        candidates.extend(
            [
                os.path.join(dataset_dir, file_name),
                os.path.join(os.path.dirname(metadata_path), file_name),
            ]
        )

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return candidates[0]


def load_metadata_records(
    dataset_dir: str, metadata_path: str, limit: Optional[int] = None
) -> Tuple[List[Tuple[str, str]], bool]:
    records = []
    is_tokenized = metadata_path.lower().endswith(".txt")

    if is_tokenized:
        with open(metadata_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or "\t" not in line:
                    continue
                file_name, label_str = line.split("\t", 1)
                if not file_name:
                    continue
                image_path = resolve_image_path(file_name, dataset_dir, metadata_path)
                if not os.path.exists(image_path):
                    continue
                records.append((image_path, " ".join(label_str.split())))
                if limit is not None and len(records) >= limit:
                    break
    else:
        with open(metadata_path, "r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                file_name = (row.get("file_name") or "").strip()
                ground_truth = (row.get("normalized_label") or row.get("latex") or "").strip()
                if not file_name:
                    continue
                image_path = resolve_image_path(file_name, dataset_dir, metadata_path)
                if not os.path.exists(image_path):
                    continue
                records.append((image_path, ground_truth))
                if limit is not None and len(records) >= limit:
                    break

    return records, is_tokenized


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )


def preprocess_image(img_path: str, target_size=(128, 400)) -> torch.Tensor:
    image = Image.open(img_path).convert("L")
    tgt_h, tgt_w = target_size
    image.thumbnail((tgt_w, tgt_h), Image.Resampling.LANCZOS)

    padded_canvas = Image.new("L", (tgt_w, tgt_h), color=255)
    offset_x = (tgt_w - image.width) // 2
    offset_y = (tgt_h - image.height) // 2
    padded_canvas.paste(image, (offset_x, offset_y))

    return build_transform()(padded_canvas)


def predict_batch(
    model: HMER_Model,
    image_paths: List[str],
    vocab: Vocabulary,
    device: torch.device,
    target_size=(128, 400),
) -> List[List[str]]:
    model.eval()
    tensors = [preprocess_image(path, target_size=target_size) for path in image_paths]
    batch_tensor = torch.stack(tensors)
    batch_tensor = batch_tensor.to(device)

    with torch.no_grad():
        logits, _ = model(
            batch_tensor,
            targets=None,
            max_len=150,
            teacher_forcing_ratio=0.0,
        )
        predicted_indices = logits.argmax(dim=-1).cpu().numpy()

    predictions = []
    for seq in predicted_indices:
        tokens = vocab.decode(seq)
        predictions.append(tokens)
    return predictions


def load_model(checkpoint_path: str, vocab: Vocabulary, device: torch.device) -> HMER_Model:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Could not find model checkpoint at {checkpoint_path}.")

    print(f"Loading trained weights from: {checkpoint_path}.")
    model = HMER_Model(
        vocab_size=len(vocab),
        sos_idx=vocab.sos_idx,
        eos_idx=vocab.eos_idx,
        embed_dim=EMBED_DIM,
        encoder_dim=ENCODER_DIM,
        decoder_dim=DECODER_DIM,
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("Model weights successfully loaded!")
    return model


def evaluate_records(
    model: HMER_Model,
    records: List[Tuple[str, str]],
    vocab: Vocabulary,
    device: torch.device,
    batch_size: int,
    use_space_tokens: bool,
) -> Tuple[float, float, List[List[str]]]:
    total_edit_distance = 0
    total_character_length = 0
    exact_matches = 0
    csv_records = []

    for start_idx in tqdm(range(0, len(records), batch_size), desc="Evaluating", leave=False):
        batch_records = records[start_idx : start_idx + batch_size]
        image_paths = [image_path for image_path, _ in batch_records]
        predictions = predict_batch(model, image_paths, vocab, device)

        for (image_path, ground_truth), prediction in zip(batch_records, predictions):
            pred_str = (" ".join(prediction) if use_space_tokens else "".join(prediction)).strip()
            gt_str = ground_truth.strip()
            is_exact = 1 if pred_str == gt_str else 0
            edit_distance = editdistance.eval(pred_str, gt_str)
            total_edit_distance += edit_distance
            total_character_length += max(len(gt_str), 1)
            exact_matches += is_exact
            csv_records.append([image_path, pred_str, gt_str, is_exact])

    accuracy = exact_matches / len(records) if records else 0.0
    cer = total_edit_distance / total_character_length if total_character_length > 0 else 0.0
    return accuracy, cer, csv_records


def main() -> None:
    args = parse_args()

    if args.device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    vocab = Vocabulary()
    vocab.build_vocab(TRAIN_TXT)

    metadata_path = resolve_metadata_path(args.dataset_dir, args.metadata_path)
    records, use_space_tokens = load_metadata_records(
        args.dataset_dir, metadata_path, limit=args.limit
    )
    print(f"Loaded {len(records)} test examples from {metadata_path}.")

    model = load_model(args.checkpoint, vocab, device)
    accuracy, cer, csv_records = evaluate_records(
        model=model,
        records=records,
        vocab=vocab,
        device=device,
        batch_size=args.batch_size,
        use_space_tokens=use_space_tokens,
    )

    print("\n" + "=" * 45)
    print("                 FINAL TEST METRICS            ")
    print("=" * 45)
    print(f"Exact Match Accuracy:        {accuracy:.4%}")
    print(f"Character Error Rate (CER): {cer:.4%}")
    print("=" * 45)

    output_csv = "model_test_results.csv"
    with open(output_csv, mode="w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["image_path", "predicted_latex", "ground_truth_latex", "exact_match"]
        )
        writer.writerows(csv_records)

    correct_csv = "model_correct.csv"
    correct_records = [record[:3] for record in csv_records if record[3] == 1]
    with open(correct_csv, mode="w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "predicted_latex", "ground_truth_latex"])
        writer.writerows(correct_records)
    print(f"Saved evaluation results to: {output_csv}")


if __name__ == "__main__":
    main()