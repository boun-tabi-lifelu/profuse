#!/usr/bin/env python3
"""
Count Lines of Code in Profuse Project
Recursively analyzes all source code files and provides detailed statistics.
"""

import os
from pathlib import Path
from collections import defaultdict

# File extensions to count
CODE_EXTENSIONS = {
    '.py': 'Python',
    '.sh': 'Shell',
    '.yml': 'YAML',
    '.yaml': 'YAML',
    '.json': 'JSON',
    '.toml': 'TOML',
    '.md': 'Markdown',
    '.rst': 'reStructuredText',
    '.ipynb': 'Jupyter Notebook',
}

# Directories to exclude
EXCLUDE_DIRS = {
    '.git', '__pycache__', '.pytest_cache', 'build', 'dist',
    '.egg-info', 'venv', '.venv', 'env', 'node_modules',
    '.ipynb_checkpoints', 'htmlcov', '.tox', '.mypy_cache'
}

def should_exclude(path: Path) -> bool:
    """Check if path should be excluded."""
    return any(excluded in path.parts for excluded in EXCLUDE_DIRS)

def count_lines(file_path: Path) -> tuple[int, int, int]:
    """
    Count total lines, non-empty lines, and comment lines in a file.
    Returns: (total_lines, non_empty_lines, comment_lines)
    """
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
            total = len(lines)
            non_empty = sum(1 for line in lines if line.strip())
            
            # Count comment lines (basic heuristic)
            comment = 0
            ext = file_path.suffix
            if ext == '.py':
                comment = sum(1 for line in lines if line.strip().startswith('#'))
            elif ext in ['.sh', '.yml', '.yaml']:
                comment = sum(1 for line in lines if line.strip().startswith('#'))
            
            return total, non_empty, comment
    except Exception as e:
        print(f"Warning: Could not read {file_path}: {e}")
        return 0, 0, 0

def main():
    root = Path.cwd()
    
    # Statistics by file type
    stats = defaultdict(lambda: {'files': 0, 'total': 0, 'non_empty': 0, 'comments': 0})
    
    # Statistics by directory
    dir_stats = defaultdict(lambda: {'files': 0, 'lines': 0})
    
    print("=" * 70)
    print("Lines of Code Counter - Profuse Project")
    print("=" * 70)
    print(f"Scanning: {root}")
    print()
    
    # Walk through all files
    for file_path in root.rglob('*'):
        if not file_path.is_file():
            continue
        
        # Skip excluded directories
        if should_exclude(file_path):
            continue
        
        # Check if it's a code file
        ext = file_path.suffix
        if ext not in CODE_EXTENSIONS and file_path.name != 'Dockerfile':
            continue
        
        # Count lines
        total, non_empty, comments = count_lines(file_path)
        
        # Update type stats
        file_type = CODE_EXTENSIONS.get(ext, 'Dockerfile')
        stats[file_type]['files'] += 1
        stats[file_type]['total'] += total
        stats[file_type]['non_empty'] += non_empty
        stats[file_type]['comments'] += comments
        
        # Update directory stats
        rel_path = file_path.relative_to(root)
        top_dir = rel_path.parts[0] if rel_path.parts else 'root'
        dir_stats[top_dir]['files'] += 1
        dir_stats[top_dir]['lines'] += total
    
    # Print results by file type
    print("Statistics by File Type:")
    print("-" * 70)
    print(f"{'Type':<20} {'Files':>8} {'Total':>12} {'Non-empty':>12} {'Comments':>10}")
    print("-" * 70)
    
    total_files = 0
    total_lines = 0
    total_non_empty = 0
    total_comments = 0
    
    for file_type in sorted(stats.keys()):
        s = stats[file_type]
        print(f"{file_type:<20} {s['files']:>8} {s['total']:>12,} {s['non_empty']:>12,} {s['comments']:>10,}")
        total_files += s['files']
        total_lines += s['total']
        total_non_empty += s['non_empty']
        total_comments += s['comments']
    
    print("-" * 70)
    print(f"{'TOTAL':<20} {total_files:>8} {total_lines:>12,} {total_non_empty:>12,} {total_comments:>10,}")
    print()
    
    # Print results by directory
    print("Statistics by Top-Level Directory (Python files only):")
    print("-" * 70)
    print(f"{'Directory':<30} {'Files':>10} {'Lines':>15}")
    print("-" * 70)
    
    for directory in sorted(dir_stats.keys()):
        s = dir_stats[directory]
        print(f"{directory:<30} {s['files']:>10} {s['lines']:>15,}")
    
    print("=" * 70)
    print(f"\nCode density: {(total_non_empty / total_lines * 100):.1f}% non-empty lines")
    print(f"Comment ratio: {(total_comments / total_lines * 100):.1f}% comment lines")
    print()

if __name__ == "__main__":
    main()
