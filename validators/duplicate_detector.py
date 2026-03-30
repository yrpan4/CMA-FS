"""Code duplication detection using similarity analysis."""
import difflib
from typing import Dict, List, Tuple
from config import settings
from logger import logger


class DuplicateDetector:
    """Detect duplicate or highly similar code implementations."""
    
    @staticmethod
    def code_similarity(code1: str, code2: str) -> float:
        """
        Calculate similarity between two code snippets using SequenceMatcher.
        
        Returns:
            Similarity ratio between 0.0 and 1.0
        """
        matcher = difflib.SequenceMatcher(None, code1, code2)
        return matcher.ratio()
    
    @staticmethod
    def extract_function_body(code: str) -> str:
        """Extract the main function body for comparison (simplified)."""
        # Extract code between function definition and first return statement
        lines = code.split('\n')
        for i, line in enumerate(lines):
            if 'def select_next_node' in line:
                # Get lines from function definition onwards
                func_lines = lines[i:]
                return '\n'.join(func_lines)
        return code
    
    @staticmethod
    def is_duplicate(new_code: str, 
                    existing_codes: List[str],
                    threshold: float = None) -> Tuple[bool, float, int]:
        """
        Check if new code is a duplicate of existing codes.
        
        Args:
            new_code: the new code to check
            existing_codes: list of existing code snippets
            threshold: similarity threshold (default from settings)
        
        Returns:
            Tuple of (is_duplicate, max_similarity, most_similar_index)
        """
        threshold = threshold or settings.duplicate_threshold
        
        if not existing_codes:
            return False, 0.0, -1
        
        max_similarity = 0.0
        most_similar_index = -1
        
        for idx, existing_code in enumerate(existing_codes):
            similarity = DuplicateDetector.code_similarity(new_code, existing_code)
            if similarity > max_similarity:
                max_similarity = similarity
                most_similar_index = idx
        
        is_dup = max_similarity >= threshold
        
        if is_dup:
            logger.warning(
                f"Potential duplicate detected: similarity={max_similarity:.2%} "
                f"(threshold={threshold:.0%}), index={most_similar_index}"
            )
        else:
            logger.info(f"No duplicate detected: similarity={max_similarity:.2%}")
        
        return is_dup, max_similarity, most_similar_index
