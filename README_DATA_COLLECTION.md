# Project Scripts Guide

Run all commands from the project root directory.

Make sure the virtual environment is activated and the `.env` file is configured before executing the scripts.

Use `python3 -m` to execute Python modules.

---

## 1. Testing Scripts

### Test Open-Meteo API

```bash
python -m scripts.test_api
```

Checks API connectivity and verifies the structure of the weather data returned by Open-Meteo.

### Test Data Validator

```bash
python -m scripts.test_validator
```

Tests data validation, weather variable checks, and timestamp conversion before storing records in the database.

### Test Database Repository

```bash
python -m scripts.test_repository
```

Tests database operations, including inserting and updating weather records using UPSERT.

---

## 2. Historical Data Collection

### Run Backfill

```bash
python -m scripts.backfill --start-date 2022-01-01
```

Collects historical weather data from the specified start date through the latest available date configured by the script.

To specify a date range:

```bash
python -m scripts.backfill --start-date 2022-01-01 --end-date 2026-12-07
```

The backfill script collects data for all active locations and stores it in PostgreSQL.

---

## 3. Daily Weather Scheduler

### Run the Collection Job Once

```bash
python -m app.scheduler.scheduler --run-once
```

Executes the daily weather collection job immediately without starting the continuous scheduler.

The job collects weather data for the previous day across all active locations.

### Start the Scheduler

```bash
python -m app.scheduler.scheduler
```

Starts the scheduler process for automated daily weather collection.

Keep the process running while using this method. For automated collection without relying on a local computer, the project uses GitHub Actions.

---

## 4. Exploratory Data Analysis (EDA)

All analysis modules retrieve weather data directly from PostgreSQL using the shared data loader. Generated charts, statistical summaries, and analysis results are saved in `analysis/outputs/`.

### Descriptive Analysis

```bash
python -m analysis.descriptive_analysis
```

Calculates descriptive statistics for weather variables, including mean, median, standard deviation, minimum, and maximum values.

### Distribution Analysis

```bash
python -m analysis.distribution_analysis
```

Examines weather variable distributions using histograms and boxplots. Applies the Interquartile Range (IQR) method to identify statistical outliers.

### Extreme Value Analysis

```bash
python -m analysis.extreme_value_analysis
```

Analyzes rainfall extremes, including rainfall frequency, threshold exceedances, and records with the highest rainfall values.

### Temporal Analysis

```bash
python -m analysis.temporal_analysis
```

Examines rainfall patterns over time, including hourly, daily, monthly, seasonal, and yearly variations.

### Correlation Analysis

```bash
python -m analysis.correlation_analysis
```

Investigates relationships between weather variables and rainfall using Pearson and Spearman correlation coefficients.

### Spatial Analysis

```bash
python -m analysis.spatial_analysis
```

Compares rainfall characteristics across the eight study locations, including total rainfall, average rainfall, seasonal variations, and rainfall threshold exceedances.

**Note:** All analysis modules use the latest available data in PostgreSQL. Run each command independently after implementing the corresponding module. Generated results are saved in `analysis/outputs/`.

---

## 5. Quick Reference

| Task | Command |
|---|---|
| Test API | `python3 -m scripts.test_api` |
| Test validator | `python3 -m scripts.test_validator` |
| Test repository | `python3 -m scripts.test_repository` |
| Historical backfill | `python3 -m scripts.backfill --start-date 2022-01-01` |
| Run collection once | `python3 -m app.scheduler.scheduler --run-once` |
| Start scheduler | `python3 -m app.scheduler.scheduler` |
| Descriptive analysis | `python3 -m analysis.descriptive_analysis` |
| Distribution analysis | `python3 -m analysis.distribution_analysis` |
| Temporal analysis | `python3 -m analysis.temporal_analysis` |
| Correlation analysis | `python3 -m analysis.correlation_analysis` |
| Spatial analysis | `python3 -m analysis.spatial_analysis` |

**Note:** Run an analysis command only after the corresponding Python module has been implemented. All analysis scripts use the current data available in PostgreSQL.