# How to Add a New Model (Scaling to 45+ Models)

To register a new numerical or AI weather model (e.g., ECMWF, ICON, GEFS, NAM), follow these 3 steps:

### Step 1: Add Model Configuration in `config/models.yaml`
Define:
- Model identification, cycles, and resolution.
- Primary (AWS Open Data) and fallback (NOMADS / DWD / ECMWF open data) endpoints.
- Path and index pattern templates.
- Supported layers and forecast hours.

```yaml
models:
  icon:
    name: "DWD ICON Global"
    provider: "DWD"
    sources:
      primary:
        type: "aws_s3"
        bucket: "dwd-icon-pds"
...
```

### Step 2: Implement Model Adapter in `src/weather_pipeline/models/<model_name>/`
Inherit from `BaseModelAdapter` (`src/weather_pipeline/models/base.py`):
1. Implement `format_grib_path(date, cycle, hour)`
2. Implement `format_index_path(date, cycle, hour)`
3. Implement `get_message_specs(layer_name)`

### Step 3: Register the Model in `ModelRegistry`
In `src/weather_pipeline/models/registry.py`:
```python
ModelRegistry.register("icon", IconModelAdapter)
```
The common pipeline, ingestion manager, retry system, plotting, and GIF generation will immediately work for the newly added model without modifying any shared code.
