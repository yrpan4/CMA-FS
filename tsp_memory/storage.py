"""Memory storage for generated algorithms and codes."""
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
from config import settings
from logger import logger


class AlgorithmStorage:
    """Storage for generated heuristic algorithms."""
    
    def __init__(self):
        self.algorithms_dir = settings.memory_dir / "generated_algorithms"
        self.algorithms_dir.mkdir(parents=True, exist_ok=True)
    
    def save_algorithm(self, 
                      algorithm_description: str,
                      iteration: int,
                      agent_response: str,
                      metrics: Optional[Dict[str, Any]] = None) -> Path:
        """Save generated algorithm to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_name = f"algorithm_iter{iteration}_{timestamp}.json"
        file_path = self.algorithms_dir / file_name
        
        data = {
            "timestamp": datetime.now().isoformat(),
            "iteration": iteration,
            "algorithm_description": algorithm_description,
            "agent_response": agent_response,
            "metrics": metrics or {},
        }
        
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Algorithm saved to {file_path}")
        return file_path
    
    def get_all_algorithms(self) -> list[Dict[str, Any]]:
        """Get all saved algorithms."""
        algorithms = []
        for file_path in sorted(self.algorithms_dir.glob("*.json")):
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                data["file_path"] = str(file_path)
                algorithms.append(data)
        return algorithms


class CodeStorage:
    """Storage for generated algorithm codes."""
    
    def __init__(self):
        self.codes_dir = settings.memory_dir / "generated_codes"
        self.codes_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.codes_dir / "metadata.json"
    
    def save_code(self,
                 code: str,
                 algorithm_description: str,
                 iteration: int,
                 metrics: Optional[Dict[str, Any]] = None,
                 solution_distance: Optional[float] = None) -> Path:
        """Save generated code to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_name = f"code_iter{iteration}_{timestamp}.py"
        file_path = self.codes_dir / file_name
        
        # Save code file
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(code)
        
        # Update metadata
        metadata = self._load_metadata()
        metadata[file_name] = {
            "timestamp": datetime.now().isoformat(),
            "iteration": iteration,
            "algorithm_description": algorithm_description,
            "solution_distance": solution_distance,
            "metrics": metrics or {},
            "gap_to_best": (solution_distance - settings.tsp_best_solution) / settings.tsp_best_solution * 100 if solution_distance else None,
        }
        
        self._save_metadata(metadata)
        logger.info(f"Code saved to {file_path}")
        return file_path
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load metadata file."""
        if self.metadata_file.exists():
            with open(self.metadata_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}
    
    def _save_metadata(self, metadata: Dict[str, Any]):
        """Save metadata file."""
        with open(self.metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    def get_all_codes(self) -> list[tuple[str, Dict[str, Any]]]:
        """Get all saved codes with metadata."""
        metadata = self._load_metadata()
        codes = []
        for file_name, file_metadata in metadata.items():
            file_path = self.codes_dir / file_name
            if file_path.exists():
                with open(file_path, "r", encoding="utf-8") as f:
                    code = f.read()
                codes.append((code, {**file_metadata, "file_path": str(file_path)}))
        return codes


# Global storage instances
algorithm_storage = AlgorithmStorage()
code_storage = CodeStorage()
