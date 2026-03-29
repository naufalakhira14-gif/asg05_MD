from config.config import ACCURACY_THRESHOLD
from src.data.loader import ingest_data, load_frame, split_features_target, split_train_test
from src.pipelines.sklearn_pipeline import build_titanic_pipeline
from src.models.train import train_pipeline
from src.models.evaluate import evaluate


def main():
    print("=" * 50)
    print("Titanic Survival Prediction Pipeline")
    print("=" * 50)

    print("\nStep 1: Data Ingestion")
    ingest_data()

    print("\nStep 2: Load and Split")
    df = load_frame()

    x, y = split_features_target(df)
    x_train, x_test, y_train, y_test = split_train_test(x, y)

    print("\nStep 3: Build and Train Pipeline")

    # 🔥 AUTO DETECT FEATURE TYPES
    num_features = x.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_features = x.select_dtypes(include=["object", "category"]).columns.tolist()

    pipeline = build_titanic_pipeline(num_features, cat_features)
    run_id = train_pipeline(pipeline, x_train, y_train)

    print("\nStep 4: Evaluation")
    acc, precision, recall = evaluate(x_test, y_test, run_id)

    print("\n" + "=" * 50)

    if acc >= ACCURACY_THRESHOLD:
        print(f"Model APPROVED (accuracy={acc:.3f})")
    else:
        print(f"Model REJECTED (accuracy={acc:.3f} < {ACCURACY_THRESHOLD})")


if __name__ == "__main__":
    main()