from cafaeval.evaluation import cafa_eval
from cafaeval.parser import obo_parser, gt_parser, pred_parser
import pandas as pd

def main():
    # Paths
    obo_file = "data/benchmarks/cafa5/go-basic.obo"
    ia_file = "data/benchmarks/cafa5/IA.txt"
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
    results_df, results_dict = cafa_eval(
        obo_file=obo_file,
        pred_dir=pred_dir,  # Directory containing prediction CSV files
        gt_file=gt_file,
        ia=ia_file,  # Pass file path, not dict!
        no_orphans=False,
        norm='cafa',
        prop='fill',
        max_terms=None,
        th_step=0.1,
        n_cpu=8
    )
    
    print("\n=== CAFA Evaluation Results ===")
    print(results_df)
    
    # Save results
    import os
    os.makedirs("validation_results", exist_ok=True)
    output_file = "validation_results/cafaeval_results.csv"
    results_df.to_csv(output_file, index=True)
    print(f"\n✓ Results saved to {output_file}")
    
    # Print key metrics
    print("\n=== Key Metrics ===")
    for ns in ['biological_process', 'molecular_function', 'cellular_component']:
        ns_results = results_df[results_df.index.get_level_values('ns') == ns]
        if not ns_results.empty:
            print(f"\n{ns.upper()}:")
            # Find Fmax
            fmax_row = ns_results.loc[ns_results['f'].idxmax()]
            print(f"  Fmax: {fmax_row['f']:.4f} @ tau={fmax_row.name[2]:.2f}")
            # Find Smin
            smin_row = ns_results.loc[ns_results['s'].idxmin()] 
            print(f"  Smin: {smin_row['s']:.4f} @ tau={smin_row.name[2]:.2f}")

if __name__ == "__main__":
    main()
