#!/bin/bash

# Count Lines of Code in Profuse Project
# Usage: ./count_loc.sh

echo "======================================"
echo "Lines of Code Counter - Profuse Project"
echo "======================================"
echo ""

# Exclude common non-code directories
EXCLUDE_DIRS="--exclude-dir=.git --exclude-dir=__pycache__ --exclude-dir=.pytest_cache --exclude-dir=build --exclude-dir=dist --exclude-dir=*.egg-info --exclude-dir=.venv --exclude-dir=venv --exclude-dir=env --exclude-dir=node_modules --exclude-dir=.ipynb_checkpoints"

# Python files
echo "Python files (.py):"
find . -name "*.py" -not -path "*/.git/*" -not -path "*/__pycache__/*" -not -path "*/build/*" -not -path "*/dist/*" -not -path "*/.pytest_cache/*" -not -path "*/venv/*" -not -path "*/.venv/*" -not -path "*/env/*" -not -path "*.egg-info/*" | xargs wc -l | tail -1
echo ""

# Shell scripts
echo "Shell scripts (.sh):"
find . -name "*.sh" -not -path "*/.git/*" | xargs wc -l 2>/dev/null | tail -1
echo ""

# YAML files
echo "YAML files (.yml, .yaml):"
find . \( -name "*.yml" -o -name "*.yaml" \) -not -path "*/.git/*" | xargs wc -l 2>/dev/null | tail -1
echo ""

# Markdown files
echo "Markdown files (.md):"
find . -name "*.md" -not -path "*/.git/*" | xargs wc -l 2>/dev/null | tail -1
echo ""

# JSON files
echo "JSON files (.json):"
find . -name "*.json" -not -path "*/.git/*" -not -path "*/node_modules/*" | xargs wc -l 2>/dev/null | tail -1
echo ""

# TOML files
echo "TOML files (.toml):"
find . -name "*.toml" -not -path "*/.git/*" | xargs wc -l 2>/dev/null | tail -1
echo ""

# Jupyter Notebooks
echo "Jupyter Notebooks (.ipynb):"
find . -name "*.ipynb" -not -path "*/.git/*" -not -path "*/.ipynb_checkpoints/*" | xargs wc -l 2>/dev/null | tail -1
echo ""

# Dockerfile
echo "Dockerfiles:"
find . -name "Dockerfile*" -not -path "*/.git/*" | xargs wc -l 2>/dev/null | tail -1
echo ""

echo "======================================"
echo "TOTAL (all tracked files):"
find . \( -name "*.py" -o -name "*.sh" -o -name "*.yml" -o -name "*.yaml" -o -name "*.md" -o -name "*.json" -o -name "*.toml" -o -name "*.ipynb" -o -name "Dockerfile*" \) \
    -not -path "*/.git/*" \
    -not -path "*/__pycache__/*" \
    -not -path "*/build/*" \
    -not -path "*/dist/*" \
    -not -path "*/.pytest_cache/*" \
    -not -path "*/venv/*" \
    -not -path "*/.venv/*" \
    -not -path "*/env/*" \
    -not -path "*.egg-info/*" \
    -not -path "*/node_modules/*" \
    -not -path "*/.ipynb_checkpoints/*" | xargs wc -l 2>/dev/null | tail -1
echo "======================================"

echo ""
echo "Detailed breakdown by directory (Python files only):"
echo "---------------------------------------------------"
for dir in profuse tests experiments scripts docs data; do
    if [ -d "$dir" ]; then
        count=$(find "$dir" -name "*.py" -not -path "*/__pycache__/*" -not -path "*/build/*" | xargs wc -l 2>/dev/null | tail -1 | awk '{print $1}')
        if [ ! -z "$count" ]; then
            echo "$dir: $count lines"
        fi
    fi
done
