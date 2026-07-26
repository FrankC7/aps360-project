'''
import cv2
import numpy as np
from typing import List, Tuple, Dict, Any
from sklearn.neighbors import KNeighborsClassifier


class SymbolKNNClassifier:
    """
    Wrapper for a Scikit-Learn KNN Classifier to predict mathematical symbols.
    """
    def __init__(self, n_neighbors: int = 3):
        self.model = KNeighborsClassifier(n_neighbors=n_neighbors)

    def train(self, x_train: np.ndarray, y_train: List[str]) -> None:
        """
        Trains the KNN classifier.
        x_train: np.ndarray of shape (N, 1024) - flattened 32x32 binary images.
        y_train: List of strings representing character labels.
        """
        self.model.fit(x_train, y_train)

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        """
        x_test: np.ndarray of shape (M, 1024) - flattened 32x32 binary images.
        """
        return self.model.predict(x_test)


def merge_nearby_bounding_boxes(
    rects: List[Tuple[int, int, int, int]], 
    threshold_x: int = 8, 
    threshold_y: int = 8
) -> List[Tuple[int, int, int, int]]:
    """
    Merges bounding boxes that are vertically or horizontally close to group 
    multi-component/disjoint symbols (e.g., '=', 'i', '!', or '+').
    """
    if not rects:
        return []

    # Simple Disjoint-Set / Union-Find structure
    n = len(rects)
    parent = list(range(n))

    def find(i: int) -> int:
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i: int, j: int) -> None:
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    def check_proximity(r1: Tuple[int, ...], r2: Tuple[int, ...]) -> bool:
        x1, y1, w1, h1 = r1
        x2, y2, w2, h2 = r2
        
        # Calculate horizontal and vertical clearances
        x_dist = max(0, max(x1, x2) - min(x1 + w1, x2 + w2))
        y_dist = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))
        return x_dist <= threshold_x and y_dist <= threshold_y

    for i in range(n):
        for j in range(i + 1, n):
            if check_proximity(rects[i], rects[j]):
                union(i, j)

    # Group bboxes by their master roots
    groups: Dict[int, List[Tuple[int, int, int, int]]] = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(rects[i])

    # Convert groups back to combined (x, y, w, h) bounding boxes
    merged_rects = []
    for group in groups.values():
        xs = [r[0] for r in group]
        ys = [r[1] for r in group]
        xes = [r[0] + r[2] for r in group]
        yes = [r[1] + r[3] for r in group]
        
        mx = min(xs)
        my = min(ys)
        mw = max(xes) - mx
        mh = max(yes) - my
        merged_rects.append((mx, my, mw, mh))

    # Return coordinates sorted left-to-right
    return sorted(merged_rects, key=lambda r: r[0])


def segment_and_preprocess(
    img: np.ndarray, 
    min_area: int = 15, 
    target_size: Tuple[int, int] = (32, 32)
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
    """
    Performs segmentation via thresholding and contour extraction, then
    transforms valid regions of interest (ROIs) to normalized square representations.
    """
    # 1. Convert to grayscale and apply inverse binary thresholding
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    # Thresholding adjusts based on clean background expectations
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

    # 2. Extract outward facing contours (bounding boxes)
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    raw_boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h >= min_area:
            raw_boxes.append((x, y, w, h))

    # 3. Handle disjoint strokes by merging near-overlapping components
    sorted_boxes = merge_nearby_bounding_boxes(raw_boxes)

    # 4. Extract, pad to square aspect ratios, and format 1024-dimension inputs
    processed_rois = []
    final_coords = []
    for (x, y, w, h) in sorted_boxes:
        roi = thresh[y:y+h, x:x+w]
        
        # Zero-pad uneven borders to enforce constant aspect resizing
        max_dim = max(h, w)
        squared_roi = np.zeros((max_dim, max_dim), dtype=np.uint8)
        
        dx = (max_dim - w) // 2
        dy = (max_dim - h) // 2
        squared_roi[dy:dy+h, dx:dx+w] = roi

        # Scale output image to 32x32 size
        resized_roi = cv2.resize(
            squared_roi, target_size, interpolation=cv2.INTER_AREA
        )
        # Binarize output and flatten into 1D normalized vector (0.0 - 1.0)
        final_roi = (resized_roi > 0).astype(np.float32).flatten()
        
        processed_rois.append(final_roi)
        final_coords.append((x, y, w, h))

    return processed_rois, final_coords


def determine_structural_layout(
    coords: List[Tuple[int, int, int, int]], 
    alpha: float = 0.22
) -> List[str]:
    """
    Categorizes spatial height relationships into structural types (main, super, sub).
    alpha: sensitivity coefficient defining baseline deviations.
    """
    if not coords:
        return []

    # Identify global vertical medians to model normal baseline height limits
    centers_y = [y + h / 2.0 for (x, y, w, h) in coords]
    heights = [h for (x, y, w, h) in coords]

    median_y = np.median(centers_y)
    median_h = np.median(heights)

    threshold_span = alpha * median_h
    categories = []

    for (x, y, w, h) in coords:
        cy = y + h / 2.0
        # If the vertical center is significantly above the baseline (subtle Y coordinates)
        if cy < (median_y - threshold_span):
            categories.append("super")
        # If the vertical center is significantly below the baseline (deep Y coordinates)
        elif cy > (median_y + threshold_span):
            categories.append("sub")
        else:
            categories.append("main")

    return categories


def parse_to_latex(predicted_chars: List[str], categories: List[str]) -> str:
    """
    Constructs LaTeX from localized sequence items and region classifications.
    Consecutive elements belonging to supers/subs are grouped within curly braces.
    """
    if not predicted_chars:
        return ""

    tokens = []
    i = 0
    n = len(predicted_chars)

    while i < n:
        char, cat = predicted_chars[i], categories[i]

        if cat == "main":
            tokens.append(char)
            i += 1
        elif cat == "super":
            super_group = []
            while i < n and categories[i] == "super":
                super_group.append(predicted_chars[i])
                i += 1
            content = "".join(super_group)
            tokens.append(f"^{{{content}}}")
        elif cat == "sub":
            sub_group = []
            while i < n and categories[i] == "sub":
                sub_group.append(predicted_chars[i])
                i += 1
            content = "".join(sub_group)
            tokens.append(f"_{{{content}}}")

    return "".join(tokens)


# --- Evaluation and Distances ---

def compute_levenshtein_distance(s1: str, s2: str) -> int:
    """
    Computes Levenshtein Dynamic Programming Edit Distance.
    """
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
                    dp[i - 1][j] + 1,     # deletion
                    dp[i][j - 1] + 1,     # insertion
                    dp[i - 1][j - 1] + 1  # substitution
                )
    return dp[m][n]


def evaluate_system_performance(
    predictions: List[str], 
    ground_truths: List[str]
) -> Dict[str, float]:
    """
    Calculates primary performance scores: Exact Match Accuracy,
    Character Error Rate (CER), and raw Levenshtein Average.
    """
    total_samples = len(predictions)
    if total_samples == 0:
        return {"exact_match": 0.0, "cer": 0.0, "avg_levenshtein": 0.0}

    exact_matches = 0
    total_edit_distance = 0
    total_char_length = 0

    for pred, gt in zip(predictions, ground_truths):
        dist = compute_levenshtein_distance(pred, gt)
        total_edit_distance += dist
        total_char_length += max(len(gt), 1)

        if pred.strip() == gt.strip():
            exact_matches += 1

    exact_match_acc = exact_matches / total_samples
    cer = total_edit_distance / total_char_length
    avg_lev = total_edit_distance / total_samples

    return {
        "exact_match": exact_match_acc,
        "cer": cer,
        "avg_levenshtein": avg_lev
    }


# --- Simulation / Pipeline Integration Example ---

if __name__ == "__main__":
    print("--- Simulating Pipeline Baseline Initialization ---")

    # 1. Generating Mock Data for KNN Symbol Training (0 to 9, x, y, +, -)
    labels = ["2", "x", "+", "y", "3", "-"]
    # Map symbols to synthetic arrays (each element flattened 32*32 template with noise)
    toy_X = []
    toy_y = []
    for _ in range(50): # Generate a toy set of 300 items
        for label in labels:
            toy_X.append(np.random.rand(1024).astype(np.float32) > 0.85)
            toy_y.append(label)
    
    X_train = np.array(toy_X, dtype=np.float32)

    # 2. Train the KNN Classifier model
    knn_classifier = SymbolKNNClassifier(n_neighbors=3)
    knn_classifier.train(X_train, toy_y)
    print("KNN Classifier Trained on Simulated Isolated Symbols.")

    # 3. Simulate parsing a processed image of expression: "x^{2} - y^{3}"
    # Setup standard, binary representations of these 6 components
    simulated_segmented_rois = [
        np.zeros(1024, dtype=np.float32),  # x
        np.zeros(1024, dtype=np.float32),  # 2
        np.zeros(1024, dtype=np.float32),  # -
        np.zeros(1024, dtype=np.float32),  # y
        np.zeros(1024, dtype=np.float32),  # 3
    ]
    # Coordinates format: [x, y, w, h], sorted left-to-right
    # Notice structural offsets on the y indices of the '2' and '3' boxes
    simulated_coordinates = [
        (10,  50, 15, 20),   # 'x'  (Baseline)
        (30,  32, 10, 15),   # '2'  (Superscript: Low Y coordinate)
        (48,  58, 12,  4),   # '-'  (Baseline)
        (65,  50, 15, 20),   # 'y'  (Baseline)
        (85,  32, 10, 15),   # '3'  (Superscript: Low Y coordinate)
    ]

    # Process and Predict (mock values mapped directly for accuracy here)
    predicted_symbols = ["x", "2", "-", "y", "3"]
    
    # 4. Use simple geometric rules to evaluate baseline layout offsets 
    layout_regions = determine_structural_layout(simulated_coordinates, alpha=0.22)
    print(f"Structure/Layout Predictions per coordinate: {layout_regions}")

    # 5. Extract compiled LateX output
    latex_result = parse_to_latex(predicted_symbols, layout_regions)
    print(f"Compiled Baseline Output String: '{latex_result}'")

    # 6. Evaluation against Ground Truth expression
    ground_truth_latex = "x^{2} - y^{3}"
    eval_metrics = evaluate_system_performance(
        predictions=[latex_result], 
        ground_truths=[ground_truth_latex]
    )

    print("\n--- Model Evaluation Summary ---")
    print(f"Ground Truth Latex:   '{ground_truth_latex}'")
    print(f"Exact Match Accuracy: {eval_metrics['exact_match'] * 100:.1f}%")
    print(f"Character Error Rate: {eval_metrics['cer']:.3f}")
    print(f"Avg Levenshtein Dist: {eval_metrics['avg_levenshtein']:.1f}")
'''

import os
import cv2
import numpy as np
from typing import List, Tuple, Dict, Any
from sklearn.neighbors import KNeighborsClassifier

# ==========================================
# 1. ANNOTATION PARSING & CLEAN PATHS
# ==========================================

def parse_crohme_line(line: str) -> Tuple[str, List[str], List[str], str]:
    """
    Parses a single line of raw CROHME ground truth.
    Returns: (inkml_path, symbols_list, relations_list, reconstructed_latex)
    """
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
    """
    Groups bounding boxes relative to character dimensions.
    Features robust heuristic overrides to combine equals signs '=' and letters like 'i'.
    """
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
        
        # Absolute distance clearing
        x_dist = max(0, max(x1, x2) - min(x1 + w1, x2 + w2))
        y_dist = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))
        
        # Horizontal sequence overlap percentage
        overlap_x = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
        pct_x = overlap_x / min(w1, w2) if min(w1, w2) > 0 else 0
        
        # 1. Vertical stacking (e.g. '=' line pairs or dot above 'i')
        if pct_x > 0.40 and y_dist < 28:
            return True
        # 2. Horizontal close separation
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
        merged.append((min(xs), min(ys), max(xes) - min(xs), max(yes) - min(ys)))

    return sorted(merged, key=lambda val: val[0])


def segment_expression_image(
    img_path: str, 
    min_area: int = 12, 
    target_size: int = 32
) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
    """
    Segments images using adaptive binarization, aligns characters by centroid,
    and applies smoothing to improve KNN template matching.
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return [], []

    # Otsu's thresholding automatically computes global intensity split thresholds
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= min_area:
            bboxes.append((x, y, w, h))

    bboxes = merge_nearby_bounding_boxes(bboxes)

    rois = []
    coords = []
    for (x, y, w, h) in bboxes:
        roi = thresh[y:y+h, x:x+w]
        
        # Force square aspect padding
        dim = max(h, w)
        squared = np.zeros((dim, dim), dtype=np.uint8)
        dx = (dim - w) // 2
        dy = (dim - h) // 2
        squared[dy:dy+h, dx:dx+w] = roi

        # Normalize boundaries
        resized = cv2.resize(squared, (target_size, target_size), interpolation=cv2.INTER_AREA)
        
        # Align center of mass (Centroid) to prevent 1D offset translation errors
        M = cv2.moments(resized)
        if M["m00"] != 0:
            cx2 = int(M["m10"] / M["m00"])
            cy2 = int(M["m01"] / M["m00"])
            tx, ty = (target_size // 2) - cx2, (target_size // 2) - cy2
            transform_mat = np.float32([[1, 0, tx], [0, 1, ty]])
            resized = cv2.warpAffine(resized, transform_mat, (target_size, target_size))

        # Apply a mild Gaussian filter to smooth pixel edge variations
        smoothed = cv2.GaussianBlur(resized, (3, 3), 0)
        vector = (smoothed.astype(np.float32) / 255.0).flatten()
        
        rois.append(vector)
        coords.append((x, y, w, h))

    return rois, coords

# ==========================================
# 3. LINEAR BASELINE REGRESSION & PARSING
# ==========================================

def parse_structural_layout(
    coords: List[Tuple[int, int, int, int]], 
    alpha: float = 0.22
) -> List[str]:
    """
    Fits a linear baseline regression (y = mx + b) across character centroids
    to model natural handwriting slants.
    """
    if not coords:
        return []

    heights = [h for (_, _, _, h) in coords]
    median_h = np.median(heights)

    cx_list = [x + w / 2.0 for (x, y, w, h) in coords]
    cy_list = [y + h / 2.0 for (x, y, w, h) in coords]

    # Robust baseline fitting using linear regression
    slope, intercept = np.polyfit(cx_list, cy_list, 1) if len(cx_list) > 1 else (0.0, cy_list[0])
    offset_limit = alpha * median_h

    categories = []
    for (x, y, w, h) in coords:
        cx_val = x + w / 2.0
        cy_val = y + h / 2.0
        expected_baseline_y = slope * cx_val + intercept

        # Categorize spatial offset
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
# 4. TRAINING HARVESTER (FILTER PARSING)
# ==========================================

def harvest_isolated_symbols(
    txt_path: str, 
    data_root: str
) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts training characters only from clean, flat 1D expressions.
    This prevents mislabeling.
    """
    print(f"Collecting training features from: {txt_path}...")
    x_data, labels = [], []

    with open(txt_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    collected_count = 0
    for idx, line in enumerate(lines):
        inkml_p, symbols, full_tokens, _ = parse_crohme_line(line)
        if not symbols:
            continue

        # Skip expressions containing complex spatial structures
        if any(r in full_tokens for r in ["Below", "Above", "Inside", "Sub", "Sup"]):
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
            print(f"  Processed {idx}/{len(lines)} file lines. Samples collected: {len(labels)}")

    print(f"Harvest complete. Final training size: {len(labels)} clean symbols.")
    return np.array(x_data, dtype=np.float32), labels


def compute_levenshtein(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + 1)
    return dp[m][n]

# ==========================================
# 5. RUN ENGINE
# ==========================================

if __name__ == "__main__":
    DATA_ROOT = "data"
    TRAIN_ANNOTATIONS = os.path.join(DATA_ROOT, "crohme2019", "crohme2019_train.txt")
    TEST_ANNOTATIONS = os.path.join(DATA_ROOT, "crohme2019", "crohme2019_test.txt")

    # Step 1: Clean Data Extraction
    X_train, y_train = harvest_isolated_symbols(TRAIN_ANNOTATIONS, DATA_ROOT)
    
    if len(X_train) == 0:
        print("Data harvest error. Verify image path routing.")
        exit(1)

    # Step 2: Fit KNN Classifier
    print("Fitting KNeighbors Classifier...")
    knn = KNeighborsClassifier(n_neighbors=3, weights='distance')
    knn.fit(X_train, y_train)

    # Step 3: Performance Check
    with open(TEST_ANNOTATIONS, "r", encoding="utf-8") as f:
        test_lines = f.readlines()

    predictions_log = []
    total_samples, exact_matches, total_levenshtein, total_chars_gt = 0, 0, 0, 0

    print(f"Evaluating {len(test_lines)} test records...")
    for idx, line in enumerate(test_lines):
        inkml_p, gt_symbols, _, gt_latex = parse_crohme_line(line)
        if not gt_symbols:
            continue

        img_path = find_corresponding_image(inkml_p, DATA_ROOT)
        if not img_path:
            continue

        rois, coords = segment_expression_image(img_path)
        if not rois:
            pred_latex = ""
        else:
            pred_elements = knn.predict(np.array(rois, dtype=np.float32))
            categories = parse_structural_layout(coords, alpha=0.22)
            pred_latex = build_final_latex(pred_elements, categories)

        dist = compute_levenshtein(pred_latex, gt_latex)
        total_levenshtein += dist
        total_chars_gt += max(len(gt_latex), 1)
        total_samples += 1

        if pred_latex.strip() == gt_latex.strip():
            exact_matches += 1

    exact_match_acc = (exact_matches / total_samples) * 100 if total_samples > 0 else 0.0
    cer = (total_levenshtein / total_chars_gt) if total_chars_gt > 0 else 0.0
    avg_lev = (total_levenshtein / total_samples) if total_samples > 0 else 0.0

    print("\n" + "=" * 50)
    print("             UPGRADED METRIC SCORES             ")
    print("=" * 50)
    print(f"Total Evaluated Simple Images : {total_samples}")
    print(f"Exact Match Accuracy          : {exact_match_acc:.2f}%")
    print(f"Character Error Rate (CER)    : {cer:.4f}")
    print(f"Average Levenshtein Distance  : {avg_lev:.2f}")
    print("=" * 50)