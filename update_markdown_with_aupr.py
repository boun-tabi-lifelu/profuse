#!/usr/bin/env python3
"""
Script to add AUPR values to the results summary markdown.
Reads AUPR data from results_w_aupr and updates the markdown file.
"""

import re
import pandas as pd
from pathlib import Path

# Paths
RESULTS_W_AUPR_DIR = Path("/cta/users/omart/profuse/results_w_aupr")
MARKDOWN_FILE = Path("/cta/users/omart/profuse/02032026_results_summary.md")

def extract_metrics_from_path(dataset, method):
    """Extract AUPR values from CSV files."""
    metrics = {}
    
    # Try multiple naming variations
    method_candidates = [method]
    
    # Remove _02032026 suffix and try without it
    if method.endswith('_02032026'):
        method_candidates.append(method.replace('_02032026', ''))
    
    # Try underscore variations for certain methods
    if 'deepgoplus' in method:
        # Try without suffix
        base_method = method.replace('_02032026', '')
        if base_method not in method_candidates:
            method_candidates.append(base_method)
    
    for attempt_method in method_candidates:
        for aspect in ["mfo", "bpo", "cco"]:
            csv_path = RESULTS_W_AUPR_DIR / dataset / attempt_method / aspect / "metrics_best.csv"
            
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                    # Get the 'f' row (first data row typically has best_metric='f')
                    f_row = df[df['best_metric'] == 'f']
                    
                    if not f_row.empty:
                        aupr = f_row['aupr'].values[0]
                        metrics[aspect.upper()] = aupr
                except Exception as e:
                    print(f"Error reading {csv_path}: {e}")
        
        # If we found metrics, stop trying variants
        if metrics:
            break
    
    return metrics

def update_markdown_with_aupr():
    """Update markdown file to include AUPR values."""
    
    with open(MARKDOWN_FILE, 'r') as f:
        lines = f.readlines()
    
    updated_lines = []
    current_dataset = None
    current_method = None
    current_aupr = {}
    i = 0
    
    while i < len(lines):
        line = lines[i]
        
        # Check for section header (### results/dataset/method)
        section_match = re.match(r'^### results/([^/]+)/(.+)$', line)
        if section_match:
            current_dataset = section_match.group(1)
            current_method = section_match.group(2)
            current_aupr = extract_metrics_from_path(current_dataset, current_method)
            updated_lines.append(line)
        
        # Check for table header
        elif '| Aspect | f | s |' in line:
            # Update header to include AUPR
            updated_lines.append('| Aspect | f | s | aupr | Status |\n')
        
        # Check for table separator
        elif line.startswith('|---|'):
            updated_lines.append('|---|---:|---:|---:|---|\n')
        
        # Check for data rows
        elif re.match(r'^\| (mfo|bpo|cco) \|', line):
            # Parse the row
            parts = line.split('|')
            if len(parts) >= 4:
                aspect = parts[1].strip().upper()
                
                if aspect in current_aupr:
                    aupr_val = current_aupr[aspect]
                    # Reconstruct with AUPR
                    # Original: | mfo | 0.5575 | 5.2275 | ok |
                    # New: | mfo | 0.5575 | 5.2275 | 0.3411 | ok |
                    f_val = parts[2].strip()
                    s_val = parts[3].strip()
                    
                    new_line = f'| {aspect.lower()} | {f_val} | {s_val} | {aupr_val:.4f} | ok |\n'
                    updated_lines.append(new_line)
                else:
                    updated_lines.append(line)
            else:
                updated_lines.append(line)
        
        else:
            updated_lines.append(line)
        
        i += 1
    
    with open(MARKDOWN_FILE, 'w') as f:
        f.writelines(updated_lines)
    
    print(f"✓ Updated {MARKDOWN_FILE} with AUPR values")

if __name__ == "__main__":
    update_markdown_with_aupr()
