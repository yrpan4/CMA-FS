"""Pareto front selection for multi-objective optimization."""
from typing import List, Dict, Tuple, Any
import numpy as np
from logger import logger


class ParetoSelector:
    """Select Pareto-optimal solutions from multi-objective results."""
    
    @staticmethod
    def pareto_dominates(solution1: Dict[str, float], 
                        solution2: Dict[str, float],
                        objectives: List[Tuple[str, str]]) -> bool:
        """
        Check if solution1 dominates solution2.
        
        Args:
            solution1, solution2: solution dictionaries with metric values
            objectives: list of (metric_name, direction) tuples
                       direction is "min" or "max"
        
        Returns:
            True if solution1 dominates solution2
        """
        better_count = 0
        equal_count = 0
        worse_count = 0
        
        for metric, direction in objectives:
            val1 = solution1.get(metric, float('inf'))
            val2 = solution2.get(metric, float('inf'))
            
            if val1 == val2:
                equal_count += 1
            elif direction == "min" and val1 < val2:
                better_count += 1
            elif direction == "max" and val1 > val2:
                better_count += 1
            else:
                worse_count += 1
        
        # Dominates if better in at least one objective and not worse in any
        return better_count > 0 and worse_count == 0
    
    @staticmethod
    def find_pareto_front(solutions: List[Dict[str, Any]],
                         objectives: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
        """
        Find Pareto front (non-dominated solutions).
        
        Args:
            solutions: list of solution dictionaries
            objectives: list of (metric_name, direction) tuples
        
        Returns:
            List of Pareto-optimal solutions
        """
        if not solutions:
            return []
        
        # Non-dominated sorting
        pareto_front = []
        remaining = set(range(len(solutions)))
        
        for i in remaining.copy():
            is_dominated = False
            for j in remaining:
                if i != j and ParetoSelector.pareto_dominates(solutions[j], solutions[i], objectives):
                    is_dominated = True
                    break
            
            if not is_dominated:
                pareto_front.append(solutions[i])
                remaining.discard(i)
        
        logger.info(f"Pareto front size: {len(pareto_front)} out of {len(solutions)} solutions")
        return pareto_front
    
    @staticmethod
    def rank_pareto_front(pareto_solutions: List[Dict[str, Any]],
                         primary_metric: str,
                         secondary_metric: str,
                         primary_better: str = "min",
                         secondary_better: str = "min") -> List[Tuple[Dict[str, Any], float]]:
        """
        Rank Pareto-optimal solutions by primary and secondary metrics.
        
        Args:
            pareto_solutions: Pareto-optimal solutions
            primary_metric: name of primary objective (e.g., 'gap_percentage')
            secondary_metric: name of secondary objective (e.g., 'code_length')
            primary_better: "min" or "max" for primary metric
            secondary_better: "min" or "max" for secondary metric
        
        Returns:
            List of (solution, rank_score) tuples, sorted by rank
        """
        if not pareto_solutions:
            return []
        
        ranked = []
        
        for solution in pareto_solutions:
            primary_val = solution.get(primary_metric, float('inf'))
            secondary_val = solution.get(secondary_metric, float('inf'))
            
            # Normalize values
            primary_normalized = primary_val if primary_better == "min" else -primary_val
            secondary_normalized = secondary_val if secondary_better == "min" else -secondary_val
            
            # Composite score (weighted): primary is more important
            rank_score = primary_normalized * 100 + secondary_normalized
            
            ranked.append((solution, rank_score))
        
        # Sort by rank score
        ranked.sort(key=lambda x: x[1])
        
        logger.info(f"Ranked {len(ranked)} Pareto-optimal solutions")
        
        return ranked
    
    @staticmethod
    def select_best(pareto_solutions: List[Dict[str, Any]],
                   primary_metric: str,
                   secondary_metric: str,
                   primary_better: str = "min",
                   secondary_better: str = "min") -> Dict[str, Any]:
        """
        Select the best solution from Pareto front.
        
        Returns:
            The best solution according to ranking
        """
        ranked = ParetoSelector.rank_pareto_front(
            pareto_solutions, primary_metric, secondary_metric, primary_better, secondary_better
        )
        
        if ranked:
            best_solution, _ = ranked[0]
            logger.info(f"Best solution selected: {best_solution.get('iteration', 'unknown')}")
            return best_solution
        
        return {}
