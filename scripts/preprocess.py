from pathlib import Path
from ai.nilm.preprocessor import NilmPreprocessor, PreprocessorConfig

def main():
    project_root  = Path(__file__).resolve().parents[1]
    features_path = project_root / "data" / "features" / "features_merged.parquet"
    output_dir    = project_root / "data" / "features"

    config = PreprocessorConfig(
        min_sessions      = 30,
        batch_size        = 200_000,
        output_dir        = str(output_dir),
        random_seed       = 42,
        other_max_samples = 500_000,  # undersampling: 6M → 500k
    )

    preprocessor = NilmPreprocessor(config)
    paths = preprocessor.run(str(features_path))

    print("\nГотові файли для навчання:")
    for name, path in paths.items():
        print(f"  {name}: {path}")

if __name__ == "__main__":
    main()