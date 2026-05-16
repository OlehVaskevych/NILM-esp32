from pathlib import Path
from ai.nilm.train import train

def main():
    project_root = Path(__file__).resolve().parents[1]
    features_dir = project_root / "data" / "features"
    models_dir   = project_root / "models"

    model_path = train(
        features_dir = str(features_dir),
        models_dir   = str(models_dir),
    )
    print(f"\nМодель збережена: {model_path}")

if __name__ == "__main__":
    main()