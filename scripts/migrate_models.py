
from pathlib import Path
import joblib
import sklearn

MODEL_DIR = Path("models")
BACKUP_DIR = MODEL_DIR / "backup_before_migration"
BACKUP_DIR.mkdir(exist_ok=True)

MODEL_NAMES = [
    "eta_pipeline.joblib",
    "cancel_pipeline.joblib",
]

print("Scikit-learn version:", sklearn.__version__)

if sklearn.__version__ != "1.6.1":
    raise RuntimeError("This migration requires scikit-learn 1.6.1")

for name in MODEL_NAMES:
    original_path = MODEL_DIR / name
    backup_path = BACKUP_DIR / name
    temporary_path = MODEL_DIR / f"{name}.migrated"

    if not original_path.exists():
        raise FileNotFoundError(original_path)

    # Preserve the original model.
    if not backup_path.exists():
        backup_path.write_bytes(original_path.read_bytes())

    # Load the existing fitted pipeline.
    pipeline = joblib.load(original_path)

    # Save the same fitted pipeline under the current version.
    joblib.dump(pipeline, temporary_path)

    # Verify that the new file can be loaded.
    reloaded = joblib.load(temporary_path)

    if [step[0] for step in pipeline.steps] != [
        step[0] for step in reloaded.steps
    ]:
        raise RuntimeError(f"Pipeline structure changed: {name}")

    # Replace the original only after successful reload.
    temporary_path.replace(original_path)

    print(f"Migrated successfully: {name}")

print("Both existing fitted pipelines were re-serialized.")
