"""Configuration related to application locations."""

LOCATIONS = [
    {"name": "Hai Chau", "display_name": "Hải Châu", "grid_id": "16.06327,108.23864", "latitude": 16.0471, "longitude": 108.2068},
    {"name": "Son Tra", "display_name": "Sơn Trà", "grid_id": "16.06327,108.23864", "latitude": 16.0944, "longitude": 108.2428},
    {"name": "Ngu Hanh Son", "display_name": "Ngũ Hành Sơn", "grid_id": "15.99297,108.22138", "latitude": 16.0035, "longitude": 108.2497},
    {"name": "Lien Chieu", "display_name": "Liên Chiểu", "grid_id": "16.06327,108.15341", "latitude": 16.0717, "longitude": 108.1506},
    {"name": "Cam Le", "display_name": "Cẩm Lệ", "grid_id": "15.99297,108.22138", "latitude": 16.0145, "longitude": 108.1917},
    {"name": "Hoa Vang", "display_name": "Hòa Vang", "grid_id": "15.99297,108.13624", "latitude": 15.9780, "longitude": 108.0930},
    {"name": "Hoa Vang West", "display_name": "Hòa Vang Tây", "grid_id": "15.99297,107.96594", "latitude": 15.9950, "longitude": 107.9800},
    {"name": "Hoa Vang South", "display_name": "Hòa Vang Nam", "grid_id": "15.92267,108.1191", "latitude": 15.9000, "longitude": 108.1000},
]

# Canonical ECMWF grid coordinates represented in the frozen R18 training data.
# Inference requests these points directly so forecast API cell snapping cannot
# collapse several training grids into fewer output coordinates.
MODEL_GRID_COORDINATES = [
    {"grid_id": "15.92267,108.1191", "latitude": 15.92267, "longitude": 108.11910},
    {"grid_id": "15.99297,107.96594", "latitude": 15.99297, "longitude": 107.96594},
    {"grid_id": "15.99297,108.13624", "latitude": 15.99297, "longitude": 108.13624},
    {"grid_id": "15.99297,108.22138", "latitude": 15.99297, "longitude": 108.22138},
    {"grid_id": "16.06327,108.15341", "latitude": 16.06327, "longitude": 108.15341},
    {"grid_id": "16.06327,108.23864", "latitude": 16.06327, "longitude": 108.23864},
]
