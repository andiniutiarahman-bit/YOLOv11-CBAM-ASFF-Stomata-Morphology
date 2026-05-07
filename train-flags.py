# train-flags.py (FIXED)
import sys, argparse
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))
import os, platform

import albumentations as A
import yaml
from PIL import Image
import glob
import numpy as np

from ultralytics import YOLO
from ultralytics.nn import tasks as ytasks, modules as ymodules
from models.common import CBAM, ASFF
for M, n in [(CBAM, "CBAM"), (ASFF, "ASFF")]:
    setattr(ytasks, n, M)
    setattr(ymodules, n, M)

# Import fungsi HANYA untuk membangun pipeline
from preprocessing.augmentations import build_augmentations_pipeline

def parse_args():
    p = argparse.ArgumentParser("YOLOv11 experiment launcher")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--baseline",     action="store_true", help="Run baseline model")
    g.add_argument("--yolocbam",     action="store_true", help="Run model with CBAM")
    g.add_argument("--yoloasff",     action="store_true", help="Run model with ASFF")
    g.add_argument("--yolocbamasff", action="store_true", help="Run model with CBAM and ASFF")
    
    p.add_argument("--data",   type=str, default="dataset/data.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch",  type=int, default=8)
    p.add_argument("--imgsz",  type=int, default=640)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--name",   type=str, default=None, help="Base run name; auto-suffix if exists")
    p.add_argument("--pretrained", action="store_true", default=True)
    p.add_argument("--runs_root",  type=str, default="runs", help="Root folder for runs/")

    p.add_argument("--clahe",  action="store_true", help="Enable CLAHE preprocessing")
    p.add_argument("--gamma",  action="store_true", help="Enable Gamma Correction preprocessing")
    p.add_argument("--deblur", action="store_true", help="Enable Deblurring (Sharpen) preprocessing")
    p.add_argument("--shutdown", action="store_true", help="Shutdown computer after training is complete")
    
    return p.parse_args()

# Fungsi-fungsi lain (pick_yaml_name, unique_run_name) tetap sama
def pick_yaml_name(args):
    if args.baseline:     return "baseline",  "yolov11n-baseline.yaml"
    if args.yolocbam:     return "cbam",      "yolov11n-cbam.yaml"
    if args.yoloasff:     return "asff",      "yolov11n-asff.yaml"
    if args.yolocbamasff: return "cbam_asff", "yolov11n-cbam-sa.yaml"
    raise RuntimeError("No experiment selected")

def unique_run_name(project_dir: Path, base: str) -> str:
    if not (project_dir / base).exists():
        return base
    i = 1
    while (project_dir / f"{base}{i}").exists():
        i += 1
    return f"{base}{i}"

def main():
    args = parse_args()
    # Detect CLI-specified order of preprocessing flags from sys.argv to preserve user ordering
    # We examine sys.argv so that calling: `--deblur --gamma --clahe` keeps that order.
    cli_flags = sys.argv[1:]
    flag_to_name = {'--deblur': 'deblur', '--gamma': 'gamma', '--clahe': 'clahe'}
    seen = []
    for token in cli_flags:
        if token in flag_to_name:
            name = flag_to_name[token]
            if name not in seen:
                seen.append(name)
    exp_name, yaml_path = pick_yaml_name(args)

    # Build prep_suffixes following CLI order if provided (seen),
    # otherwise fall back to the previous static order.
    if seen:
        prep_suffixes = seen.copy()
    else:
        prep_suffixes = []
        if args.deblur: prep_suffixes.append("deblur")
        if args.gamma:  prep_suffixes.append("gamma")
        if args.clahe:  prep_suffixes.append("clahe")
    prep_str = "-".join(prep_suffixes)
    
    full_exp_name = f"{exp_name}-{prep_str}" if prep_str else exp_name
    base_name = args.name or full_exp_name
    
    train_project = Path(args.runs_root) / "train"
    train_project.mkdir(parents=True, exist_ok=True)
    run_name = unique_run_name(train_project, base_name)

    print(f"==> Running: {exp_name} | YAML: {yaml_path} | Preprocessing: {prep_str or 'None'} | Save-dir: {train_project / run_name}")

    # Bangun pipeline augmentasi custom kita.
    # Jika user menyertakan flag-order di command line (mis. --deblur --gamma --clahe),
    # kita akan mempertahankan urutan itu. Jika tidak ada, gunakan urutan default di fungsi.
    order = seen if seen else None
    augs_pipeline = build_augmentations_pipeline(
        use_clahe=args.clahe,
        use_gamma=args.gamma,
        use_deblur=args.deblur,
        order=order,
    )

    # ----- Generate and save 1-2 preview images of the preprocessing pipeline -----
    try:
        # Determine save folder inside run dir
        previews_dir = train_project / run_name / 'previews'
        previews_dir.mkdir(parents=True, exist_ok=True)

        # Try to read train images location from data yaml
        sample_images = []
        try:
            with open(args.data, 'r') as f:
                data_cfg = yaml.safe_load(f)
            train_path = data_cfg.get('train') if isinstance(data_cfg, dict) else None
        except Exception:
            train_path = None

        candidate_dirs = []
        if train_path:
            # If it's a file listing images (.txt), use its directory
            if os.path.isfile(train_path) and train_path.endswith('.txt'):
                candidate_dirs.append(os.path.dirname(train_path))
            # If it's a directory, try it
            if os.path.isdir(train_path):
                candidate_dirs.append(train_path)
            # also consider parent/known subfolders
            candidate_dirs.append(os.path.join(os.path.dirname(args.data), 'train', 'images'))
            candidate_dirs.append(os.path.join(os.path.dirname(args.data), 'images'))

        # fallback default dataset folder
        candidate_dirs.append(os.path.join('dataset', 'train', 'images'))
        # candidate_dirs.append(os.path.join('dataset_x', 'train', 'images'))

        found = False
        for d in candidate_dirs:
            if not d:
                continue
            # Expand environment and normalize
            d_exp = os.path.expanduser(d)
            if os.path.isdir(d_exp):
                imgs = []
                for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
                    imgs.extend(glob.glob(os.path.join(d_exp, ext)))
                if imgs:
                    sample_images = imgs[:2]
                    found = True
                    break

        # If still not found, try to glob from data yaml if train_path is a pattern
        if not found and train_path and isinstance(train_path, str):
            imgs = glob.glob(train_path)
            if imgs:
                sample_images = imgs[:2]

        # Load, apply pipeline, and save previews (original + augmented) for comparison
        for i, img_path in enumerate(sample_images):
            try:
                img = Image.open(img_path).convert('RGB')
                img_np = np.array(img)

                # Save original image copy
                orig_ext = os.path.splitext(img_path)[1] or '.jpg'
                orig_file = previews_dir / f'preview_orig_{i+1}{orig_ext}'
                img.save(orig_file)

                # Apply pipeline (albumentations expects HWC uint8)
                augmented = augs_pipeline(image=img_np, bboxes=[], class_labels=[])
                out_np = augmented['image']
                out_img = Image.fromarray(out_np)
                aug_file = previews_dir / f'preview_aug_{i+1}{orig_ext}'
                out_img.save(aug_file)

                # Create a side-by-side comparison (original | augmented)
                try:
                    # Ensure both images are RGB and get sizes
                    orig_im = Image.open(orig_file).convert('RGB')
                    aug_im = out_img.convert('RGB')
                    (w1, h1) = orig_im.size
                    (w2, h2) = aug_im.size
                    comp_w = w1 + w2
                    comp_h = max(h1, h2)
                    comp_im = Image.new('RGB', (comp_w, comp_h), color=(0, 0, 0))
                    comp_im.paste(orig_im, (0, 0))
                    comp_im.paste(aug_im, (w1, 0))
                    comp_file = previews_dir / f'preview_compare_{i+1}{orig_ext}'
                    comp_im.save(comp_file)
                except Exception as e:
                    print(f"[WARN] Gagal membuat gambar perbandingan untuk {img_path}: {e}")
            except Exception as e:
                print(f"[WARN] Gagal membuat preview untuk {img_path}: {e}")

        if sample_images:
            print(f"Saved {len(sample_images)} preview image(s) to: {previews_dir}")
        else:
            print("[INFO] No sample images found for previews (skipped).")
    except Exception as e:
        print(f"[WARN] Preview generation skipped due to error: {e}")

    model = YOLO(yaml_path)

    # --- LOGIKA BARU & STABIL ---
    # Jika ada augmentasi yang dipilih, siapkan callback untuk MENGGANTI pipeline default
    if augs_pipeline.transforms:
        def setup_augmentations(trainer):
            """Callback yang berjalan sekali untuk mengganti pipeline augmentasi."""
            # Hapus pipeline default yang dibuat oleh YOLO
            trainer.train_loader.dataset.albumentations = A.Compose([]) 
            # Ganti dengan pipeline custom kita
            trainer.train_loader.dataset.albumentations = augs_pipeline
            print("==> Custom augmentation pipeline has been injected successfully.")
        
        # Daftarkan callback untuk berjalan saat training dimulai (on_train_start)
        model.add_callback("on_train_start", setup_augmentations)
    
    # Jalankan training seperti biasa
    results = model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        pretrained=args.pretrained,
        project=str(train_project),
        name=run_name,
        exist_ok=True,
        # Set augment=True agar pipeline augmentasi (yang akan kita ganti) aktif
        augment=True if augs_pipeline.transforms else False, 
        mosaic=1.0, mixup=0.2, fliplr=0.5, flipud=0.0,
        deterministic=True,
    )
    print(f"[train] saved to: {results.save_dir}")

    # Logika untuk shutdown komputer jika flag --shutdown diberikan
    if args.shutdown:
        print("\n==================================================")
        print("Training complete. Computer will shut down in 60 seconds.")
        print("To cancel, open a new terminal and type 'shutdown /a' (Windows) or 'sudo shutdown -c' (Linux).")
        print("==================================================")
        
        system_platform = platform.system()
        if system_platform == "Windows":
            os.system("shutdown /s /t 60")
        elif system_platform == "Linux" or system_platform == "Darwin": # Darwin for macOS
            os.system("sudo shutdown -h +1") # Shutdown in 1 minute
        else:
            print(f"Automatic shutdown not supported on this OS: {system_platform}")

if __name__ == "__main__":
    main()