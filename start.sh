#!/bin/bash
# cd to the app/ dir relative to this script (portable, not a hardcoded path)
cd "$(dirname "$0")/app"
source ../venv/bin/activate

# The model is loaded once at startup, so --reload is off by default (it would
# double-load the model and reload on every file change). Enable dev mode with DEV=1.
if [ "${DEV:-0}" = "1" ]; then
    uvicorn main:app --host 0.0.0.0 --port 8080 --reload
else
    uvicorn main:app --host 0.0.0.0 --port 8080
fi
