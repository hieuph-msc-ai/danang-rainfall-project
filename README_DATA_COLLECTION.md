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

All analysis scripts load weather data directly from PostgreSQL. Generated charts and analysis results are saved in `analysis/outputs/`.

### Load and Analyze Descriptive Statistics

```bash
python -m analysis.descriptive_analysis
```

Generates descriptive statistics for weather variables, including mean, median, standard deviation, minimum, and maximum values.

### Distribution Analysis

```bash
python -m analysis.distribution_analysis
```

Analyzes the distribution of weather variables using histograms and boxplots. Also applies the IQR method to identify statistical outliers.

Generated outputs:

- `weather_distribution.png`
- `rainfall_distribution.png`
- `weather_boxplots.png`
- `iqr_outlier_summary.csv`

### Temporal Analysis

```bash
python -m analysis.temporal_analysis
```

Analyzes weather patterns over time, including hourly, daily, monthly, and seasonal variations.

### Correlation Analysis

```bash
python -m analysis.correlation_analysis
```

Examines relationships between weather variables using correlation analysis and visualization.

### Spatial Analysis

```bash
python -m analysis.spatial_analysis
```

Compares weather conditions and rainfall characteristics across the eight study locations.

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