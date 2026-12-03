import argparse
import csv
from pathlib import Path
import cv2
import numpy as np


def laplacian_var(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def contrast_std(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    return float(gray.std())


def noise_estimate(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.0)
    resid = gray - smooth
    return float(np.sqrt(np.mean(resid ** 2)))


def enh_baseline(img: np.ndarray) -> np.ndarray:
    return img.copy()


def enh_clahe_lab(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def enh_bilateral(img: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(img, d=7, sigmaColor=40, sigmaSpace=40)


def enh_nlm(img: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(
        img, None, h=7.5, hColor=7.5, templateWindowSize=7, searchWindowSize=21
    )


def enh_unsharp(img: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(img, 1.45, blur, -0.45, 0)


def enh_nlm_plus_unsharp(img: np.ndarray) -> np.ndarray:
    denoised = enh_nlm(img)
    blur = cv2.GaussianBlur(denoised, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(denoised, 1.30, blur, -0.30, 0)


def enh_clahe_plus_bilateral(img: np.ndarray) -> np.ndarray:
    eq = enh_clahe_lab(img)
    return cv2.bilateralFilter(eq, d=5, sigmaColor=30, sigmaSpace=30)


def get_methods() -> dict[str, callable]:
    return {
        "baseline_raw": enh_baseline,
        "clahe_lab": enh_clahe_lab,
        "bilateral": enh_bilateral,
        "nlm_denoise": enh_nlm,
        "unsharp_mask": enh_unsharp,
        "nlm_plus_unsharp": enh_nlm_plus_unsharp,
        "clahe_plus_bilateral": enh_clahe_plus_bilateral,
    }


def get_default_rois(w: int, h: int) -> dict[str, tuple[int, int, int, int]]:
    return {
        "obj1_textured_bread": (int(0.05 * w), int(0.36 * h), int(0.55 * w), int(0.34 * h)),
        "obj2_bg_glass_table": (int(0.58 * w), int(0.02 * h), int(0.40 * w), int(0.34 * h)),
    }


def run_rnd(input_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(input_path))
    if img is None:
        raise RuntimeError(f"Не вдалося прочитати зображення: {input_path}")

    h, w, _ = img.shape
    rois = get_default_rois(w, h)

    vis_rois = img.copy()
    colors = {"obj1_textured_bread": (0, 220, 0), "obj2_bg_glass_table": (255, 160, 0)}
    for name, (x, y, rw, rh) in rois.items():
        cv2.rectangle(vis_rois, (x, y), (x + rw, y + rh), colors.get(name, (0, 255, 255)), 2)
        cv2.putText(vis_rois, name, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colors.get(name, (0, 255, 255)), 2)
    cv2.imwrite(str(out_dir / "00_input_with_rois.png"), vis_rois)

    methods = get_methods()
    rows = []

    for obj_name, (x, y, rw, rh) in rois.items():
        obj_dir = out_dir / obj_name
        obj_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== R&D результати для об'єкта: {obj_name} (ROI={rw}x{rh}) ===")
        print(f"{'Метод':<22} | {'LapVar':>9} | {'Contrast':>9} | {'NoiseEst':>9}")
        print("-" * 58)

        for method_name, fn in methods.items():
            full_out = fn(img)
            pred_roi = full_out[y : y + rh, x : x + rw]
            cv2.imwrite(str(obj_dir / f"{method_name}.png"), pred_roi)

            l_val = laplacian_var(pred_roi)
            c_val = contrast_std(pred_roi)
            n_val = noise_estimate(pred_roi)

            print(f"{method_name:<22} | {l_val:>9.1f} | {c_val:>9.2f} | {n_val:>9.2f}")
            rows.append(
                {
                    "object": obj_name,
                    "method": method_name,
                    "laplacian_var": round(l_val, 2),
                    "contrast_std": round(c_val, 3),
                    "noise_est": round(n_val, 3),
                }
            )

    csv_path = out_dir / "rnd_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["object", "method", "laplacian_var", "contrast_std", "noise_est"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nМетрики збережено у: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="R&D дослідження покращення якості для двох об'єктів на реальному фото.")
    parser.add_argument("--input", type=Path, required=True, help="Шлях до зображення (наприклад, 000000002431.jpg)")
    parser.add_argument("--out", type=Path, default=Path("rnd_coco_2431"), help="Каталог результатів")
    args = parser.parse_args()
    run_rnd(args.input, args.out)