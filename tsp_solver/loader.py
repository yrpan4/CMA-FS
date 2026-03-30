"""TSP data loader and utilities."""
import numpy as np
from pathlib import Path
from typing import Tuple
from logger import logger


class TSPLoader:
    """Load TSP problem instances from TSPLIB format files."""
    
    @staticmethod
    def load_tsp(file_path: str | Path) -> Tuple[np.ndarray, int]:
        """
        Load TSP instance from TSPLIB format.
        
        Returns:
            Tuple of (coordinates, num_nodes)
            coordinates: numpy array of shape (num_nodes, 2) with x, y coordinates
            num_nodes: number of nodes
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"TSP file not found: {file_path}")
        
        coordinates = []
        dimension = None
        edge_weight_section = False
        
        with open(file_path, "r") as f:
            for line in f:
                line = line.strip()
                
                if not line or line.startswith("COMMENT"):
                    continue
                
                if line.startswith("DIMENSION"):
                    dimension = int(line.split(":")[1].strip())
                
                elif line == "NODE_COORD_SECTION":
                    edge_weight_section = True
                    continue
                
                elif line == "EOF":
                    break
                
                elif edge_weight_section and line and not line.startswith("EDGE_WEIGHT"):
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            node_id = int(parts[0])
                            x = float(parts[1])
                            y = float(parts[2])
                            coordinates.append([x, y])
                        except ValueError:
                            continue
        
        if not coordinates:
            raise ValueError(f"No coordinates found in {file_path}")
        
        coordinates = np.array(coordinates)
        logger.info(f"Loaded TSP instance: {dimension} nodes from {file_path}")
        
        return coordinates, dimension


class DistanceCalculator:
    """Calculate distances for TSP."""
    
    @staticmethod
    def euclidean_distance_matrix(coordinates: np.ndarray) -> np.ndarray:
        """
        Calculate Euclidean distance matrix.
        
        Args:
            coordinates: numpy array of shape (num_nodes, 2)
        
        Returns:
            distance_matrix: symmetric matrix of shape (num_nodes, num_nodes)
        """
        num_nodes = coordinates.shape[0]
        distance_matrix = np.zeros((num_nodes, num_nodes))
        
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                dist = np.sqrt(
                    (coordinates[i, 0] - coordinates[j, 0]) ** 2 +
                    (coordinates[i, 1] - coordinates[j, 1]) ** 2
                )
                distance_matrix[i, j] = dist
                distance_matrix[j, i] = dist
        
        return distance_matrix
    
    @staticmethod
    def tour_distance(tour: list[int] | np.ndarray, 
                     distance_matrix: np.ndarray) -> float:
        """
        Calculate total tour distance.
        
        Args:
            tour: list or array of node indices
            distance_matrix: symmetric distance matrix
        
        Returns:
            total distance of the tour
        """
        tour = np.asarray(tour)
        distances = 0.0
        
        for i in range(len(tour)):
            from_node = tour[i]
            to_node = tour[(i + 1) % len(tour)]
            distances += distance_matrix[from_node, to_node]
        
        return distances
