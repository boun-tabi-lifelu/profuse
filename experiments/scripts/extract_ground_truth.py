#!/usr/bin/env python3
"""
Extract ground truth from a benchmark dataset and save to CAFA format.

Usage:
    python experiments/scripts/extract_ground_truth.py --benchmark profuse-cafa5 --split test --output ground_truth_test.txt
    python experiments/scripts/extract_ground_truth.py --benchmark profuse-cafa5 --split test --output ground_truth_test.txt --ontologies MFO,BPO
"""

import argparse
from pathlib import Path
from profuse.data.dataset_manager import ProteinDatasetManager

def main():
    parser = argparse.ArgumentParser(description="Extract ground truth from benchmark dataset")
    parser.add_argument("--benchmark", required=True, help="Benchmark name (e.g., profuse-cafa5)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Split to extract")
    parser.add_argument("--output", required=True, help="Output file path")
    parser.add_argument("--ontologies", help="Comma-separated ontologies (e.g., MFO,BPO,CCO). Default: all")
    parser.add_argument("--obo", help="Path to GO OBO file (optional)")
    
    args = parser.parse_args()
    
    print(f"Loading benchmark: {args.benchmark}")
    print(f"Split: {args.split}")
    
    # Load dataset
    manager = ProteinDatasetManager(
        dataset_name=args.benchmark,
        transform_labels=False
    )
    manager.ensure_ready()
    
    # Get split records
    records = manager.get_split_records(args.split)
    print(f"Loaded {len(records)} proteins from {args.split} split")
    
    # Parse ontologies filter
    ontologies = None
    if args.ontologies:
        ontologies = [o.strip() for o in args.ontologies.split(',')]
    
    # Write to CAFA format: protein_id GO:term
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    total_annotations = 0
    aspect_counts = {}
    
    with output_path.open('w', encoding='utf-8') as f:
        for record in records:
            if not record.go_annotations:
                continue
            
            for annotation in record.go_annotations:
                # Filter by ontology if specified
                if ontologies and annotation.aspect not in ontologies:
                    continue
                
                f.write(f"{record.uid} {annotation.term_id}\n")
                total_annotations += 1
                
                # Track counts
                aspect = annotation.aspect
                if aspect not in aspect_counts:
                    aspect_counts[aspect] = {'proteins': set(), 'terms': set(), 'annotations': 0}
                aspect_counts[aspect]['proteins'].add(record.uid)
                aspect_counts[aspect]['terms'].add(annotation.term_id)
                aspect_counts[aspect]['annotations'] += 1
    
    print(f"\n✓ Ground truth exported to: {args.output}")
    print(f"\nStatistics:")
    for aspect, counts in aspect_counts.items():
        print(f"  {aspect}: {len(counts['proteins'])} proteins, {len(counts['terms'])} terms, {counts['annotations']} annotations")
    print(f"  Total: {total_annotations} annotations")

if __name__ == "__main__":
    main()
