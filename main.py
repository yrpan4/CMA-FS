"""Main entry point for TSP Heuristic Generator."""
import sys
import json
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config import settings, Settings
from logger import logger
from workflow import TSPWorkflow


def main():
    """Main entry point."""
    logger.info("=" * 60)
    logger.info("TSP Heuristic Algorithm Generation System")
    logger.info("=" * 60)
    
    # Check for required dependencies
    try:
        import numpy as np
        import requests
        logger.info("All dependencies imported successfully")
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        return
    
    # Verify TSP data file exists
    tsp_file = project_root / settings.tsp_test_file
    if not tsp_file.exists():
        # Try alternative path
        alt_path = project_root / "dataset" / "TSPLIB" / "eil51.tsp"
        if alt_path.exists():
            settings.tsp_test_file = str(alt_path)
            logger.info(f"Using TSP file: {alt_path}")
        else:
            logger.error(f"TSP test file not found at {tsp_file} or {alt_path}")
            return
    
    # Create workflow
    try:
        workflow = TSPWorkflow()
    except Exception as e:
        logger.error(f"Failed to initialize workflow: {e}")
        return
    
    # Run workflow
    try:
        MAX_ITERATIONS = 2  # eil51需要的迭代次数不多
        results = workflow.run(max_iterations=MAX_ITERATIONS)
        
        # Save results
        output_file = settings.logs_dir / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_file}")
        
        # Print summary
        print_summary(results)
        
    except Exception as e:
        logger.error(f"Workflow execution failed: {e}", exc_info=True)
        return


def print_summary(results: dict):
    """Print workflow results summary."""
    print("\n" + "=" * 60)
    print("WORKFLOW SUMMARY")
    print("=" * 60)
    
    print(f"\nIterations: {results.get('iteration', 0)}")
    print(f"Total solutions: {len(results.get('solutions_history', []))}")
    print(f"Pareto front size: {len(results.get('pareto_front', []))}")
    
    if results.get('best_solution'):
        best = results['best_solution']
        print(f"\nBest Solution Found:")
        print(f"  Iteration: {best.get('iteration')}")
        print(f"  Distance: {best.get('distance', 'N/A'):.2f}")
        print(f"  Gap: {best.get('gap_percentage', 'N/A'):.2f}%")
        print(f"  Code Length: {best.get('code_length')} chars")
    
    if results.get('pareto_front'):
        print(f"\nPareto Front Solutions ({len(results['pareto_front'])} solutions):")
        for i, sol in enumerate(results['pareto_front'][:5], 1):  # Show top 5
            print(f"  {i}. Iter {sol.get('iteration')}: Distance={sol.get('distance', 'N/A'):.2f}, Gap={sol.get('gap_percentage', 'N/A'):.2f}%")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
