"""Workflow state definitions for TSP heuristic generation."""
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class WorkflowState:
    """State object for TSP heuristic generation workflow."""
    
    # Iteration tracking
    iteration: int = 0
    max_iterations: int = 3
    
    # Generated algorithms and codes
    current_algorithm: Optional[str] = None
    current_code: Optional[str] = None
    
    # Validation results
    code_valid: bool = False
    code_duplicated: bool = False
    duplicate_similarity: float = 0.0
    
    # TSP solution results
    tour: Optional[List[int]] = None
    solution_distance: Optional[float] = None
    gap_percentage: Optional[float] = None
    
    # History tracking
    algorithms_history: List[str] = field(default_factory=list)
    codes_history: List[str] = field(default_factory=list)
    solutions_history: List[Dict[str, Any]] = field(default_factory=list)
    
    # Pareto front tracking
    pareto_front: List[Dict[str, Any]] = field(default_factory=list)
    best_solution: Optional[Dict[str, Any]] = None
    
    # Workflow control
    continue_iterating: bool = True
    error_message: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary."""
        return {
            "iteration": self.iteration,
            "current_algorithm": self.current_algorithm,
            "current_code": self.current_code,
            "code_valid": self.code_valid,
            "code_duplicated": self.code_duplicated,
            "duplicate_similarity": self.duplicate_similarity,
            "solution_distance": self.solution_distance,
            "gap_percentage": self.gap_percentage,
            "solutions_count": len(self.solutions_history),
            "pareto_front_size": len(self.pareto_front),
            "continue_iterating": self.continue_iterating,
            "error_message": self.error_message,
        }
