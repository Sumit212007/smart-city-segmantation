import zipfile, os, numpy as np
from PIL import Image
from tqdm import tqdm

# ✏️ Change these to where your zip files are
TRAIN_ZIP = r"C:\Users\YOUR_USERNAME\Downloads\Train.zip"
VAL_ZIP   = r"C:\Users\YOUR_USERNAME\Downloads\Val.zip"
DATASET_ROOT = r"C:\smart-city-segmantation\dataset"

# Extract
os.makedirs(DATASET_ROOT, exist_ok=True)
print("📦 Extracting Train.zip ...")
with zipfile.ZipFile(TRAIN_ZIP, 'r') as z:
    z.extractall(DATASET_ROOT)
print("📦 Extracting Val.zip ...")
with zipfile.ZipFile(VAL_ZIP, 'r') as z:
    z.extractall(DATASET_ROOT)

# Link files
for split in ['train', 'val']:
    os.makedirs(f'{DATASET_ROOT}/{split}/rgb', exist_ok=True)
    os.makedirs(f'{DATASET_ROOT}/{split}/seg', exist_ok=True)

def copy_files(src_dir, dst_dir):
    import shutil
    for fname in os.listdir(src_dir):
        src = os.path.join(src_dir, fname)
        dst = os.path.join(dst_dir, fname)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)

for split, folder in [('train', 'Train'), ('val', 'Val')]:
    for area in ['Urban', 'Rural']:
        copy_files(f'{DATASET_ROOT}/{folder}/{area}/images_png', f'{DATASET_ROOT}/{split}/rgb')
        copy_files(f'{DATASET_ROOT}/{folder}/{area}/masks_png',  f'{DATASET_ROOT}/{split}/seg')

print("train/rgb:", len(os.listdir(f'{DATASET_ROOT}/train/rgb')))
print("train/seg:", len(os.listdir(f'{DATASET_ROOT}/train/seg')))

# ─────────────────────────────────────────────────────────────────
# Remap masks
#
# ⚠️ FIX: the previous REMAP = {0:0, 1:1, 2:2, 4:3, 5:4, 7:5} was wrong.
#
# Official LoveDA raw mask values are:
#   0 = no-data     1 = background   2 = building   3 = road
#   4 = water       5 = barren       6 = forest     7 = agriculture
#
# The old table dropped values 3 (road) and 6 (forest) entirely — any
# pixel with those raw values fell through to 0 (since `out` started as
# zeros and was never explicitly set for 3 or 6), silently merging
# Road and Forest into Background. It also shifted indices in a way
# that caused Water and Barren to be mislabeled as Vegetation/Water
# respectively downstream in CLASS_INFO.
#
# This corrected table is an IDENTITY mapping: raw value == trained
# class index. This keeps all 8 original LoveDA categories (no-data
# is kept separate from background so it can be ignored during loss
# computation via ignore_index, matching LoveDA's own convention).
#
# If you want a smaller class set instead (e.g. merge background +
# no-data, or drop agriculture), edit this table deliberately and
# update CLASS_INFO in loveda_dataset.py / dataset.py to match —
# every raw value 0-7 MUST appear as a key, with no gaps.
# ─────────────────────────────────────────────────────────────────
REMAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7}

# Sanity check: every raw LoveDA value (0-7) must have an explicit entry.
# This catches the exact silent-drop bug described above before it can
# corrupt your masks again.
_EXPECTED_RAW_VALUES = set(range(8))
_missing = _EXPECTED_RAW_VALUES - set(REMAP.keys())
if _missing:
    raise ValueError(
        f"REMAP is missing entries for raw LoveDA values {sorted(_missing)}. "
        f"Every value 0-7 must be explicitly mapped, or those pixels will "
        f"silently collapse into class 0. Add them to REMAP before running."
    )

# Marker file written after a successful remap, so this script refuses to
# remap an already-remapped seg/ folder a second time (which would corrupt
# values further, since remapping is destructive/in-place).
_REMAP_DONE_MARKER = ".remap_done"


def remap_mask(mask_path):
    arr = np.array(Image.open(mask_path)).astype(np.int64)
    out = np.zeros_like(arr)
    for old_val, new_val in REMAP.items():
        out[arr == old_val] = new_val
    Image.fromarray(out.astype(np.uint8)).save(mask_path)


for split in ['train', 'val']:
    seg_dir = f'{DATASET_ROOT}/{split}/seg'
    marker_path = os.path.join(seg_dir, _REMAP_DONE_MARKER)

    if os.path.exists(marker_path):
        print(f"\n⚠️  Skipping {seg_dir} — already remapped "
              f"(found {_REMAP_DONE_MARKER}). Delete that file and re-extract "
              f"fresh masks from the zip if you need to remap again.")
        continue

    files = [f for f in os.listdir(seg_dir) if not f.startswith('.')]
    print(f"\nRemapping {len(files)} masks in {split}/seg ...")
    for fname in tqdm(files):
        remap_mask(os.path.join(seg_dir, fname))

    with open(marker_path, 'w') as f:
        f.write("Masks in this folder have been remapped by setup_dataset.py. "
                "Delete this file and re-copy fresh masks from the zip before "
                "remapping again.")

print("\n✅ Dataset ready!")