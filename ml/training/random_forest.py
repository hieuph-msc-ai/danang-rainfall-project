"""Train and evaluate the Random Forest baseline model."""

from sklearn.ensemble import RandomForestRegressor

from ml.config import RANDOM_FOREST_OUTPUT_DIR, RANDOM_FOREST_PARAMS
from ml.training.common import (
    create_predictions,
    evaluate_model,
    get_feature_importance,
    load_datasets,
    prepare_features,
    print_results,
    save_experiment_results,
)


MODEL_NAME = "random_forest"


def main():
    print("Loading datasets...")

    train_df, validation_df = load_datasets()

    print(f"Training records: {len(train_df):,}")
    print(f"Validation records: {len(validation_df):,}")

    X_train, y_train, X_validation, y_validation = prepare_features(
        train_df,
        validation_df,
    )

    print("\nTraining Random Forest...")

    model = RandomForestRegressor(**RANDOM_FOREST_PARAMS)
    model.fit(X_train, y_train)

    print("\nMaking predictions...")
    predictions = model.predict(X_validation)

    results = evaluate_model(
        MODEL_NAME,
        y_validation,
        predictions,
    )

    print_results(results)

    prediction_df = create_predictions(
        validation_df,
        y_validation,
        predictions,
    )

    importance_df = get_feature_importance(model)

    save_experiment_results(
        model=model,
        results=results,
        predictions=prediction_df,
        experiment_name=MODEL_NAME,
        output_dir=RANDOM_FOREST_OUTPUT_DIR,
        feature_importance=importance_df,
    )

    print("\nRandom Forest training completed successfully.")


if __name__ == "__main__":
    main()
