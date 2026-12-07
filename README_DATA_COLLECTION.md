# Da Nang Rainfall Data Collection Project

This document explains how to configure the project, run the validation
scripts, collect historical weather data, and start the daily weather
scheduler.

All code comments and instructions in this file are written in English.

## 1. Project overview

The project collects hourly weather data for eight locations in Da Nang
from the Open-Meteo Historical Weather API and stores the results in
PostgreSQL.

The collected variables are:

-   `temperature_2m`
-   `relative_humidity_2m`
-   `precipitation`
-   `rain`
-   `wind_speed_10m`
-   `wind_direction_10m`
-   `surface_pressure`
-   `cloud_cover`

Timestamps are requested and stored in UTC. Convert them to
`Asia/Ho_Chi_Minh` when displaying or analyzing local time.

## 2. Project structure

The project is expected to use the following structure:

``` text
danang-rainfall-project/
├── app/
│   ├── config/
│   │   ├── settings.py
│   │   └── locations.py
│   ├── database/
│   │   ├── connection.py
│   │   └── models.py
│   ├── collector/
│   │   ├── api_client.py
│   │   ├── validator.py
│   │   └── collector.py
│   ├── repositories/
│   │   └── weather_repository.py
│   └── scheduler/
│       ├── jobs.py
│       └── scheduler.py
├── scripts/
│   ├── test_api.py
│   ├── test_validator.py
│   ├── test_repository.py
│   └── backfill.py
├── docker-compose.yml
├── .env
├── .env.example
├── .gitignore
└── requirements.txt
```

Run commands from the project root directory:
`danang-rainfall-project/`.

## 3. Configure the environment

Create and activate a Python virtual environment:

### macOS / Linux

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### Windows PowerShell

``` powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

The `requirements.txt` file should include the project's runtime
dependencies, including SQLAlchemy, psycopg, python-dotenv, requests,
pandas, and APScheduler.

Create the local environment file:

``` bash
cp .env.example .env
```

On Windows PowerShell:

``` powershell
Copy-Item .env.example .env
```

Update `.env` with the PostgreSQL connection details. Example:

``` env
POSTGRES_DB=danang_weather
POSTGRES_USER=weather_user
POSTGRES_PASSWORD=replace_with_a_strong_password
DATABASE_URL=postgresql+psycopg://weather_user:replace_with_a_strong_password@localhost:5432/danang_weather
```

Use the actual variable names expected by `docker-compose.yml` and
`app/config/settings.py`. Do not commit `.env` or real credentials to
Git.

## 4. Start PostgreSQL with Docker

Start the PostgreSQL container:

``` bash
docker compose up -d postgres
```

If the PostgreSQL service in `docker-compose.yml` has a different name,
replace `postgres` with that service name.

Check container status:

``` bash
docker compose ps
```

View PostgreSQL logs:

``` bash
docker compose logs -f postgres
```

Stop viewing logs with `Ctrl+C`. This does not stop the container.

Check that PostgreSQL is ready:

``` bash
docker compose exec postgres pg_isready -U "$POSTGRES_USER" -d "$POSTGRES_DB"
```

If the environment variables are not available in the current shell, use
the values configured in `.env`:

``` bash
docker compose exec postgres pg_isready -U weather_user -d danang_weather
```

The database tables and location records must be initialized before
running the collector. Use the project's existing database
initialization procedure. If the project creates tables through
SQLAlchemy metadata, the initialization code should import all models
before calling `Base.metadata.create_all(bind=engine)`.

## 5. Run the API and data validation tests

Run these tests from the project root.

Test the Open-Meteo API connection and response structure:

``` bash
python -m scripts.test_api
```

Test the response validator and transformation logic:

``` bash
python -m scripts.test_validator
```

Test PostgreSQL repository operations:

``` bash
python -m scripts.test_repository
```

These scripts are intended for verification. They should not replace the
historical backfill command.

## 6. Collect historical weather data

The historical backfill script downloads data month by month for all
active locations and stores it in PostgreSQL.

Example: collect data from January 1, 2022 through November 30, 2026:

``` bash
python -m scripts.backfill --start-date 2022-01-01 --end-date 2026-11-30
```

General command format:

``` bash
python -m scripts.backfill --start-date YYYY-MM-DD --end-date YYYY-MM-DD
```

The start and end dates are inclusive.

The collector uses an upsert operation with the unique key
`(location_id, datetime, model)`. Running the same date range again
should update existing records rather than create duplicate rows.

Wait for the script to finish before closing the terminal. Review the
output and the `data_collection_logs` table for failed locations or date
ranges.

## 7. Verify the collected data

Connect to PostgreSQL:

``` bash
docker compose exec postgres psql -U weather_user -d danang_weather
```

Replace the username and database name with the values in `.env`.

Useful SQL queries:

### Count records by location

``` sql
SELECT
    l.name AS location_name,
    COUNT(w.id) AS total_records,
    MIN(w.datetime) AS first_timestamp_utc,
    MAX(w.datetime) AS last_timestamp_utc
FROM locations AS l
LEFT JOIN weather_data AS w ON w.location_id = l.id
GROUP BY l.id, l.name
ORDER BY l.name;
```

### Check records by location and model

``` sql
SELECT
    l.name AS location_name,
    w.model,
    COUNT(*) AS total_records
FROM weather_data AS w
JOIN locations AS l ON l.id = w.location_id
GROUP BY l.name, w.model
ORDER BY l.name, w.model;
```

### Check missing rainfall values

``` sql
SELECT
    l.name AS location_name,
    COUNT(*) AS total_records,
    COUNT(*) FILTER (WHERE w.rain IS NULL) AS missing_rain_records
FROM weather_data AS w
JOIN locations AS l ON l.id = w.location_id
GROUP BY l.id, l.name
ORDER BY l.name;
```

### Check daily record counts

``` sql
SELECT
    location_id,
    (datetime AT TIME ZONE 'UTC')::date AS utc_date,
    COUNT(*) AS hourly_records
FROM weather_data
GROUP BY location_id, (datetime AT TIME ZONE 'UTC')::date
HAVING COUNT(*) <> 24
ORDER BY location_id, utc_date;
```

This last query identifies UTC dates that do not contain exactly 24
records. Interpret partial first and last dates carefully if the
collection range does not cover complete days.

Exit the PostgreSQL prompt:

``` sql
\q
```

## 8. Run the daily weather collection once

The daily job is designed to collect the previous day's data for all
active locations.

Run it manually once to verify the scheduled job:

``` bash
python -m app.scheduler.scheduler --run-once
```

Check the console output and the `data_collection_logs` table. Confirm
that each active location has a successful collection log and that new
or updated weather records are present.

**Timezone note:** the current collection configuration should be
checked to confirm whether "previous day" means a UTC calendar day or a
Vietnam local calendar day. The API client in this project requests
timestamps in UTC. A Vietnam local calendar day (00:00--23:00
Asia/Ho_Chi_Minh) is not the same interval as a UTC calendar day.

## 9. Start the daily scheduler

Start the scheduler process:

``` bash
python -m app.scheduler.scheduler
```

The configured schedule runs daily at 08:00 in the `Asia/Ho_Chi_Minh`
timezone.

Keep this process running. If the terminal is closed or the machine is
shut down, the scheduler process stops. For continuous operation, run it
as a Docker service on an always-on server such as AWS EC2.

Stop the scheduler with `Ctrl+C`.

## 12. Important data handling notes

-   Keep timestamps in UTC in the database. Convert to
    `Asia/Ho_Chi_Minh` for local-time reports and charts.
-   Keep missing values as `NULL`. Do not replace a missing `rain` value
    with `0`; zero means that no rainfall was recorded, while `NULL`
    means the value is unavailable.
-   Keep the model name consistent across historical and daily
    collection runs. The current API client is configured to use
    `ecmwf_ifs`.
-   The requested coordinates and the API-returned weather-grid
    coordinates may differ. Preserve the returned grid coordinates for
    data provenance.
-   The eight configured locations may map to fewer unique weather
    grids. Keep the location records distinct for geographic analysis,
    while being aware that some locations may receive identical grid
    data.
-   Keep `.env`, database passwords, and other secrets out of source
    control.
-   Back up PostgreSQL regularly, especially after completing the
    historical backfill.
