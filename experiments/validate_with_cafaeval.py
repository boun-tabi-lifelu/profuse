from cafaeval.evaluation import cafa_eval
from cafaeval.parser import obo_parser, gt_parser, pred_parser
import pandas as pd

def main():
    # Paths
    obo_file = "data/benchmarks/cafa5/go-basic.obo"
    ia_file = "data/benchmarks/profuse-cafa5/IA_computed.txt"
    gt_file = "data/benchmarks/profuse-cafa5/ground_truth_test.txt"
    pred_dir = "preds"  # Directory containing submission.csv
    
    print("=== Running CAFA Evaluation ===")
    print(f"OBO: {obo_file}")
    print(f"IA: {ia_file}")
    print(f"Ground Truth: {gt_file}")
    print(f"Predictions dir: {pred_dir}")
    print()
    
    # Run evaluation - cafa_eval takes file paths directly!
    print("\nRunning CAFA evaluation...")
    results = cafa_eval(
        obo_file=obo_file,
        pred_dir=pred_dir,  # Directory containing prediction CSV files
        gt_file=gt_file,
        ia=ia_file,  # Pass file path, not dict!
        no_orphans=False,
        norm='cafa',
        prop='fill',
        max_terms=None,
        th_step=0.001,
        n_cpu=8
    )
    
    print("\n=== CAFA Evaluation Results ===")
    print(results)
    
    # Save results
    output_file = "validation_results/cafaeval_results.csv"
    results.to_csv(output_file, index=False)
    print(f"\n✓ Results saved to {output_file}")
    
    # Print key metrics
    print("\n=== Key Metrics ===")
    for ns in ['MFO', 'BPO', 'CCO']:
        ns_results = results[results['namespace'] == ns]
        if not ns_results.empty:
            print(f"\n{ns}:")
            # Find Fmax
            fmax_row = ns_results.loc[ns_results['F'].idxmax()]
            print(f"  Fmax: {fmax_row['F']:.4f} @ tau={fmax_row['tau']:.3f}")
            # Find Smin
            smin_row = ns_results.loc[ns_results['S'].idxmin()] 
            print(f"  Smin: {smin_row['S']:.4f} @ tau={smin_row['tau']:.3f}")

if __name__ == "__main__":
    main()
