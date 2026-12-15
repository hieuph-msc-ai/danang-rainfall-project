"""Train and evaluate the XGBoost regression model."""

from xgboost import XGBRegressor

from ml.training.common import (
    create_predictions,
    evaluate_model,
    get_feature_importance,
    load_all_datasets,
    prepare_features,
    print_results,
    save_experiment_results,
)
from ml.config import XGBOOST_OUTPUT_DIR, XGBOOST_PARAMETERS


MODEL_NAME = "xgboost"


def main():
    print("Loading datasets...")

    train_df, validation_df, _ = load_all_datasets()

    print(f"Training records: {len(train_df):,}")
    print(f"Validation records: {len(validation_df):,}")

    X_train, y_train, X_validation, y_validation = prepare_features(
        train_df,
        validation_df,
    )

    print("\nTraining XGBoost...")

    model = XGBRegressor(**XGBOOST_PARAMETERS)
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
        output_dir=XGBOOST_OUTPUT_DIR,
        feature_importance=importance_df,
    )

    print("\nXGBoost training completed successfully.")


if __name__ == "__main__":
    main()
