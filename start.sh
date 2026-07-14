#!/bin/bash
cd /home/rimefara/projects/image-to-3d/app
source ../venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
