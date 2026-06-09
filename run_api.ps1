# DocPilot AI – Launch FastAPI backend
$env:PYTHONPATH = $PSScriptRoot
uvicorn app.api:app --reload --host 0.0.0.0 --port 8000
