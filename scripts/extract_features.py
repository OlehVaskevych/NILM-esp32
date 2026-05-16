from pathlib import Path
from ai.nilm.feature_extractor import NilmFeatureExtractor, FeatureExtractorConfig

def main():
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"
    output_dir    = project_root / "data" / "features"

    config = FeatureExtractorConfig(
        pre_window_s      = 60,
        post_window_s     = 120,
        edge_threshold_w  = 30.0,
        active_threshold_w= 10.0,
        batch_size        = 500_000,
        min_sessions      = 30,
        output_dir        = str(output_dir),
    )

    extractor = NilmFeatureExtractor(config)
    results = extractor.extract_all(
        processed_dir = str(processed_dir),
        datasets      = ("redd", "ukdale"),
    )

    print("\nГотові файли:")
    for name, path in results.items():
        print(f"  {name}: {path}")

if __name__ == "__main__":
    main()