import argparse
import csv
import os
import cv2
import numpy as np
from typing import Any, List, Tuple
from sklearn.neighbors import KNeighborsClassifier

# ==========================================
# 1. PATH RESOLUTION & ANNOTATION PARSING
# ==========================================


def parse_crohme_line(line: str) -> Tuple[str, List[str], List[str], str]:
    """Parses a single line of raw CROHME ground truth."""
    parts = line.strip().split("\t")
    if len(parts) < 2:
        return "", [], [], ""

    inkml_path = parts[0]
    token_relation_str = parts[1]

    tokens_and_rels = token_relation_str.split()
    if not tokens_and_rels:
        return inkml_path, [], [], ""

    symbols = [tokens_and_rels[i] for i in range(0, len(tokens_and_rels), 2)]
    relations = [tokens_and_rels[i] for i in range(1, len(tokens_and_rels), 2)]

    # Reconstruct standard LaTeX strings
    latex_parts = []
    stack = []

    for i, token in enumerate(symbols):
        latex_parts.append(token)
        if i < len(relations):
            rel = relations[i]
            if rel in ("Sup", "Above"):
                stack.append("sup")
                latex_parts.append("^{")
            elif rel in ("Sub", "Below"):
                stack.append("sub")
                latex_parts.append("_{")
            elif rel == "Inside":
                stack.append("inside")
                latex_parts.append("{")
            elif rel == "NoRel":
                while stack:
                    stack.pop()
                    latex_parts.append("}")

    while stack:
        stack.pop()
        latex_parts.append("}")

    return inkml_path, symbols, tokens_and_rels, "".join(latex_parts)


def find_corresponding_image(inkml_path: str, data_root: str = "data") -> str:
    parts = inkml_path.split("/")
    if len(parts) < 3:
        return None
    folder = parts[1]
    basename = os.path.splitext(parts[2])[0]

    candidates = [
        os.path.join(data_root, "crohme2019", folder, f"{basename}.png"),
        os.path.join(data_root, "crohme2019", folder, f"{basename}.jpg"),
        os.path.join(data_root, folder, f"{basename}.png"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


# ==========================================
# 2. CV SEGMENTATION WITH OTSU & RESIZING
# ==========================================


def merge_nearby_bounding_boxes(
    rects: List[Tuple[int, int, int, int]]
) -> List[Tuple[int, int, int, int]]:
    """Groups bounding boxes relative to character dimensions."""
    if not rects:
        return []

    parent = list(range(len(rects)))

    def find(i: int) -> int:
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i: int, j: int) -> None:
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    def check_smart_merge(r1, r2) -> bool:
        x1, y1, w1, h1 = r1
        x2, y2, w2, h2 = r2

        x_dist = max(0, max(x1, x2) - min(x1 + w1, x2 + w2))
        y_dist = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))

        overlap_x = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
        pct_x = overlap_x / min(w1, w2) if min(w1, w2) > 0 else 0

        # Stacked elements (=, i) or close punctuation
        if pct_x > 0.40 and y_dist < 28:
            return True
        if x_dist < 6 and y_dist < 10:
            return True

        return False

    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            if check_smart_merge(rects[i], rects[j]):
                union(i, j)

    groups = {}
    for i in range(len(rects)):
        groups.setdefault(find(i), []).append(rects[i])

    merged = []
    for g in groups.values():
        xs = [r[0] for r in g]
        ys = [r[1] for r in g]
        xes = [r[0] + r[2] for r in g]
        yes = [r[1] + r[3] for r in g]
        merged.append(
            (min(xs), min(ys), max(xes) - min(xs), max(yes) - min(ys))
        )

    return sorted(merged, key=lambda val: val[0])


def segment_expression_image(
    img_path: str, min_area: int = 12, target_size: int = 32
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
    """Segments images using adaptive Otsu binarization and centroid alignment."""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return [], []

    _, thresh = cv2.threshold(
        img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    bboxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= min_area:
            bboxes.append((x, y, w, h))

    bboxes = merge_nearby_bounding_boxes(bboxes)

    rois = []
    coords = []
    for x, y, w, h in bboxes:
        roi = thresh[y : y + h, x : x + w]

        dim = max(h, w)
        squared = np.zeros((dim, dim), dtype=np.uint8)
        dx = (dim - w) // 2
        dy = (dim - h) // 2
        squared[dy : dy + h, dx : dx + w] = roi

        resized = cv2.resize(
            squared, (target_size, target_size), interpolation=cv2.INTER_AREA
        )

        M = cv2.moments(resized)
        if M["m00"] != 0:
            cx2 = int(M["m10"] / M["m00"])
            cy2 = int(M["m01"] / M["m00"])
            tx, ty = (target_size // 2) - cx2, (target_size // 2) - cy2
            transform_mat = np.float32([[1, 0, tx], [0, 1, ty]])
            resized = cv2.warpAffine(
                resized, transform_mat, (target_size, target_size)
            )

        smoothed = cv2.GaussianBlur(resized, (3, 3), 0)
        vector = (smoothed.astype(np.float32) / 255.0).flatten()

        rois.append(vector)
        coords.append((x, y, w, h))

    return rois, coords


# ==========================================
# 3. LINEAR BASELINE REGRESSION
# ==========================================


def parse_structural_layout(
    coords: List[Tuple[int, int, int, int]], alpha: float = 0.22
) -> List[str]:
    """Fits linear baseline regression modeling to predict superscript offsets."""
    if not coords:
        return []

    heights = [h for (_, _, _, h) in coords]
    median_h = np.median(heights)

    cx_list = [x + w / 2.0 for (x, y, w, h) in coords]
    cy_list = [y + h / 2.0 for (x, y, w, h) in coords]

    slope, intercept = (
        np.polyfit(cx_list, cy_list, 1) if len(cx_list) > 1 else (0.0, cy_list[0])
    )
    offset_limit = alpha * median_h

    categories = []
    for x, y, w, h in coords:
        cx_val = x + w / 2.0
        cy_val = y + h / 2.0
        expected_baseline_y = slope * cx_val + intercept

        if cy_val < (expected_baseline_y - offset_limit):
            categories.append("super")
        elif cy_val > (expected_baseline_y + offset_limit):
            categories.append("sub")
        else:
            categories.append("main")

    return categories


def build_final_latex(predictions: Any, categories: List[str]) -> str:
    if predictions is None or len(predictions) == 0:
        return ""

    tokens = []
    i = 0
    n = len(predictions)

    while i < n:
        char, cat = predictions[i], categories[i]

        if cat == "main":
            tokens.append(char)
            i += 1
        elif cat == "super":
            group = []
            while i < n and categories[i] == "super":
                group.append(predictions[i])
                i += 1
            tokens.append(f"^{{{''.join(group)}}}")
        elif cat == "sub":
            group = []
            while i < n and categories[i] == "sub":
                group.append(predictions[i])
                i += 1
            tokens.append(f"_{{{''.join(group)}}}")

    return "".join(tokens)


# ==========================================
# 4. TRAINING HARVESTER
# ==========================================


def harvest_isolated_symbols(
    txt_path: str, data_root: str
) -> Tuple[np.ndarray, List[str]]:
    print(f"Collecting training features from: {txt_path}...")
    x_data, labels = [], []

    with open(txt_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    collected_count = 0
    for idx, line in enumerate(lines):
        inkml_p, symbols, full_tokens, _ = parse_crohme_line(line)
        if not symbols:
            continue

        if any(
            r in full_tokens
            for r in ["Below", "Above", "Inside", "Sub", "Sup"]
        ):
            continue

        img_path = find_corresponding_image(inkml_p, data_root)
        if not img_path:
            continue

        rois, _ = segment_expression_image(img_path)
        if len(rois) == len(symbols):
            for roi, sym in zip(rois, symbols):
                x_data.append(roi)
                labels.append(sym)
            collected_count += 1

        if idx > 0 and idx % 400 == 0:
            print(
                f"  Processed {idx}/{len(lines)} file lines. Samples collected: {len(labels)}"
            )

    print(f"Harvest complete. Final training size: {len(labels)} clean symbols.")
    return np.array(x_data, dtype=np.float32), labels


def train_knn_classifier(
    train_annotations: str, data_root: str, n_neighbors: int = 3
) -> KNeighborsClassifier:
    """Harvests training symbols and fits the KNN classifier."""
    if not os.path.isfile(train_annotations):
        raise FileNotFoundError(
            f"Training annotation file was not found: {train_annotations}"
        )

    x_train, y_train = harvest_isolated_symbols(train_annotations, data_root)
    if len(x_train) == 0:
        raise RuntimeError(
            "No training symbols were collected. Verify DATA_ROOT and image paths."
        )

    print("Fitting KNeighbors Classifier...")
    classifier = KNeighborsClassifier(
        n_neighbors=n_neighbors, weights="distance"
    )
    classifier.fit(x_train, y_train)
    return classifier


def predict_expression_image(
    classifier: KNeighborsClassifier,
    image_path: str,
    alpha: float = 0.22,
) -> Tuple[str, List[str], List[str], List[Tuple[int, int, int, int]]]:
    """Predicts the symbols and final LaTeX string for one expression image."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Input image was not found: {image_path}")

    rois, coords = segment_expression_image(image_path)
    if not rois:
        raise ValueError(
            "No symbols were detected in the image. Check the image path, "
            "contrast, and segmentation settings."
        )

    prediction_array = classifier.predict(np.asarray(rois, dtype=np.float32))
    predicted_symbols = [str(symbol) for symbol in prediction_array]
    categories = parse_structural_layout(coords, alpha=alpha)
    predicted_latex = build_final_latex(predicted_symbols, categories)

    return predicted_latex, predicted_symbols, categories, coords


def print_single_image_prediction(
    classifier: KNeighborsClassifier, image_path: str, alpha: float = 0.22
) -> None:
    """Runs and prints a readable prediction for one image."""
    predicted_latex, predicted_symbols, categories, coords = (
        predict_expression_image(classifier, image_path, alpha)
    )

    print("\n" + "=" * 60)
    print("                 SINGLE IMAGE PREDICTION")
    print("=" * 60)
    print(f"Image path          : {os.path.abspath(image_path)}")
    print(f"Detected symbols    : {len(predicted_symbols)}")
    print(f"Symbol predictions  : {' '.join(predicted_symbols)}")
    print(f"Layout categories   : {' '.join(categories)}")
    print(f"Predicted LaTeX     : {predicted_latex}")
    print("\nPer-symbol details:")
    for index, (symbol, category, bbox) in enumerate(
        zip(predicted_symbols, categories, coords), start=1
    ):
        print(
            f"  {index:>2}. symbol={symbol!r:<12} "
            f"layout={category:<5} bbox={bbox}"
        )
    print("=" * 60)


def evaluate_test_set(
    classifier: KNeighborsClassifier,
    test_annotations: str,
    data_root: str,
    csv_file_path: str = "baseline_test_results.csv",
    alpha: float = 0.22,
) -> None:
    """Runs the original full test-set evaluation and writes exact matches."""
    if not os.path.isfile(test_annotations):
        raise FileNotFoundError(
            f"Test annotation file was not found: {test_annotations}"
        )

    with open(test_annotations, "r", encoding="utf-8") as file:
        test_lines = file.readlines()

    csv_records = []
    total_samples = 0
    exact_matches = 0
    total_levenshtein = 0
    total_chars_gt = 0

    print(f"Evaluating {len(test_lines)} test records...")
    for line in test_lines:
        inkml_path, ground_truth_symbols, _, ground_truth_latex = (
            parse_crohme_line(line)
        )
        if not ground_truth_symbols:
            continue

        image_path = find_corresponding_image(inkml_path, data_root)
        if not image_path:
            continue

        rois, coords = segment_expression_image(image_path)
        if not rois:
            predicted_latex = ""
        else:
            predicted_elements = classifier.predict(
                np.asarray(rois, dtype=np.float32)
            )
            categories = parse_structural_layout(coords, alpha=alpha)
            predicted_latex = build_final_latex(
                predicted_elements, categories
            )

        distance = compute_levenshtein(
            predicted_latex, ground_truth_latex
        )
        total_levenshtein += distance
        total_chars_gt += max(len(ground_truth_latex), 1)
        total_samples += 1

        is_exact = int(
            predicted_latex.strip() == ground_truth_latex.strip()
        )
        if is_exact:
            exact_matches += 1
            csv_records.append(
                [
                    image_path,
                    predicted_latex,
                    ground_truth_latex,
                    is_exact,
                ]
            )

    exact_match_accuracy = (
        exact_matches / total_samples * 100 if total_samples else 0.0
    )
    character_error_rate = (
        total_levenshtein / total_chars_gt if total_chars_gt else 0.0
    )
    average_levenshtein = (
        total_levenshtein / total_samples if total_samples else 0.0
    )

    print("\n" + "=" * 50)
    print("             UPGRADED METRIC SCORES")
    print("=" * 50)
    print(f"Total Evaluated Simple Images : {total_samples}")
    print(f"Exact Match Accuracy          : {exact_match_accuracy:.2f}%")
    print(f"Character Error Rate (CER)    : {character_error_rate:.4f}")
    print(f"Average Levenshtein Distance  : {average_levenshtein:.2f}")
    print("=" * 50)

    with open(csv_file_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "image_path",
                "predicted_latex",
                "ground_truth_latex",
                "exact_match",
            ]
        )
        writer.writerows(csv_records)
    print(f"Saved successful match tracking list to: {csv_file_path}")


def compute_levenshtein(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + 1,
                )
    return dp[m][n]


# ==========================================
# 5. COMMAND-LINE RUNNER
# ==========================================


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the CROHME KNN baseline and predict a handwritten "
            "expression from a supplied image path."
        )
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        help=(
            "Path to a PNG or JPG expression image. Example: "
            "python baseline_single_image_predict.py samples/equation.png"
        ),
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="Dataset root containing the crohme2019 directory (default: data).",
    )
    parser.add_argument(
        "--train-annotations",
        default=None,
        help=(
            "Optional training annotation path. Defaults to "
            "<data-root>/crohme2019/crohme2019_train.txt."
        ),
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Also run the original full CROHME test-set evaluation.",
    )
    parser.add_argument(
        "--test-annotations",
        default=None,
        help=(
            "Optional test annotation path. Defaults to "
            "<data-root>/crohme2019/crohme2019_test.txt."
        ),
    )
    parser.add_argument(
        "--csv-output",
        default="baseline_test_results.csv",
        help="CSV output path used with --evaluate.",
    )
    parser.add_argument(
        "--neighbors",
        type=int,
        default=3,
        help="Number of KNN neighbors (default: 3).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.22,
        help="Structural-layout offset threshold (default: 0.22).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    if args.neighbors < 1:
        raise ValueError("--neighbors must be at least 1.")
    if args.alpha < 0:
        raise ValueError("--alpha must be non-negative.")
    if not args.image_path and not args.evaluate:
        raise SystemExit(
            "Provide an image path, use --evaluate, or use both. "
            "Run with --help for usage details."
        )

    train_annotations = args.train_annotations or os.path.join(
        args.data_root, "crohme2019", "crohme2019_train.txt"
    )
    test_annotations = args.test_annotations or os.path.join(
        args.data_root, "crohme2019", "crohme2019_test.txt"
    )

    try:
        classifier = train_knn_classifier(
            train_annotations=train_annotations,
            data_root=args.data_root,
            n_neighbors=args.neighbors,
        )

        if args.image_path:
            print_single_image_prediction(
                classifier, args.image_path, alpha=args.alpha
            )

        if args.evaluate:
            evaluate_test_set(
                classifier=classifier,
                test_annotations=test_annotations,
                data_root=args.data_root,
                csv_file_path=args.csv_output,
                alpha=args.alpha,
            )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    main()