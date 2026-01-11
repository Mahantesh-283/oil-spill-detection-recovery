import torch
import cv2
import numpy as np
import os
from model import DualBranchDetector

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "oil_spill_model_final.pth"

# --- UPGRADE 3: Comprehensive Metrics Helper ---
def calculate_all_metrics(pred, gt):
    pred = pred.flatten()
    gt = gt.flatten()
    
    tp = np.logical_and(pred == 1, gt == 1).sum()
    tn = np.logical_and(pred == 0, gt == 0).sum()
    fp = np.logical_and(pred == 1, gt == 0).sum()
    fn = np.logical_and(pred == 0, gt == 1).sum()
    
    pixel_acc = (tp + tn) / (tp + tn + fp + fn)
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return iou, pixel_acc, precision, recall, f1

# (Keep your estimate_volume function exactly as it was)
def estimate_volume(mask, raw_img):
    gray = cv2.resize(cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY), (256, 256))
    THICKNESS_CLASSES = {"SHEEN": 0.1, "RAINBOW": 5.0, "SLICK": 50.0, "EMULSION": 200.0}
    thickness_map = np.zeros((256, 256))
    thickness_map[(mask == 1) & (gray < 50)] = THICKNESS_CLASSES["SHEEN"]
    thickness_map[(mask == 1) & (gray >= 50) & (gray < 150)] = THICKNESS_CLASSES["RAINBOW"]
    thickness_map[(mask == 1) & (gray >= 150) & (gray < 220)] = THICKNESS_CLASSES["SLICK"]
    thickness_map[(mask == 1) & (gray >= 220)] = THICKNESS_CLASSES["EMULSION"]
    return np.sum(thickness_map * 1e-6 * 100)

# Run Evaluation with new metrics
test_configs = {
    "SENTINEL": {"sat": r"E:/oil spill1/test-20251120T124100Z-1-001/test/sentinel/sat", "gt": r"E:/oil spill1/test-20251120T124100Z-1-001/test/sentinel/gt"},
    "PALSAR": {"sat": r"E:/oil spill1/test-20251120T124100Z-1-001/test/palsar/sat", "gt": r"E:/oil spill1/test-20251120T124100Z-1-001/test/palsar/gt"}
}

model = DualBranchDetector().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
model.eval()

for sensor, paths in test_configs.items():
    print(f"\nProcessing {sensor} Test Set...")
    files = [f for f in os.listdir(paths['sat']) if f.endswith('.jpg')]
    m_ious, m_accs, m_precs, m_recs, m_f1s = [], [], [], [], []
    total_vol = 0

    for filename in files:
        img_path = os.path.join(paths['sat'], filename)
        gt_path = os.path.join(paths['gt'], filename.replace('_sat.jpg', '_mask.png'))
        if not os.path.exists(gt_path): continue

        # Inference
        raw_img = cv2.imread(img_path)
        img_in = cv2.resize(cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB), (256, 256)).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_in).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            pred = (model(img_tensor).cpu().squeeze().numpy() > 0.5).astype(np.uint8)

        gt = (cv2.resize(cv2.imread(gt_path, 0), (256, 256)) > 127).astype(np.uint8)

        # Advanced Metrics
        iou, acc, prec, rec, f1 = calculate_all_metrics(pred, gt)
        m_ious.append(iou); m_accs.append(acc); m_precs.append(prec); m_recs.append(rec); m_f1s.append(f1)
        total_vol += estimate_volume(pred, raw_img)

    print(f"--- {sensor} RESULTS ---")
    print(f"Pixel Accuracy: {np.mean(m_accs):.4f} | mIoU: {np.mean(m_ious):.4f}")
    print(f"Precision: {np.mean(m_precs):.4f} | Recall: {np.mean(m_recs):.4f} | F1: {np.mean(m_f1s):.4f}")
    print(f"Estimated Volume: {total_vol:.2f} m³")