from pathlib import Path
from ai.nilm.evaluate_model import evaluate

def main():
    project_root = Path(__file__).resolve().parents[1]

    evaluate(
        features_dir = str(project_root / "data" / "features"),
        models_dir   = str(project_root / "models"),
        output_dir   = str(project_root / "reports" / "figures"),
    )

if __name__ == "__main__":
    main()