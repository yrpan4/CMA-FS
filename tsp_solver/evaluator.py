"""TSP solution evaluation and metrics."""
import numpy as np
from typing import Dict, Any, Optional
from logger import logger
from config import settings


class SolutionEvaluator:
    """Evaluate TSP solutions against benchmarks."""
    
    @staticmethod
    def evaluate_solution(tour: list[int] | np.ndarray,
                         distance_matrix: np.ndarray,
                         best_known_solution: Optional[int] = None) -> Dict[str, Any]:
        """
        Evaluate a TSP solution.
        
        Args:
            tour: list of node indices
            distance_matrix: symmetric distance matrix
            best_known_solution: best known solution distance (optional)
        
        Returns:
            Dictionary with evaluation metrics
        """
        from tsp_solver.loader import DistanceCalculator
        
        tour = np.asarray(tour)
        total_distance = DistanceCalculator.tour_distance(tour, distance_matrix)
        
        best_known = best_known_solution or settings.tsp_best_solution
        gap = (total_distance - best_known) / best_known * 100
        is_valid = len(set(tour)) == len(tour)  # All nodes visited once
        
        metrics = {
            "total_distance": float(total_distance),
            "best_known_solution": float(best_known),
            "gap_percentage": float(gap),
            "is_valid": bool(is_valid),
            "num_cities": len(tour),
        }
        
        logger.info(f"Solution evaluated: distance={total_distance:.2f}, gap={gap:.2f}%")
        
        return metrics
