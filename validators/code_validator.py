"""Code validation utilities."""
import ast
from typing import Dict, Any, Optional
from logger import logger


class CodeValidator:
    """Validate generated code for syntax and basic functionality."""
    
    @staticmethod
    def validate_syntax(code: str) -> tuple[bool, Optional[str]]:
        """
        Validate Python code syntax.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            ast.parse(code)
            logger.info("Code syntax validation passed")
            return True, None
        except SyntaxError as e:
            error_msg = f"Syntax Error at line {e.lineno}: {e.msg}"
            logger.error(error_msg)
            return False, error_msg
    
    @staticmethod
    def validate_function_signature(code: str) -> tuple[bool, Optional[str]]:
        """
        Validate that code contains required function signature.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            tree = ast.parse(code)
            
            # Find the function definition
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    if node.name == "select_next_node":
                        # Check parameters
                        args = [arg.arg for arg in node.args.args]
                        expected = ["current_node", "unvisited_nodes", "distance_matrix"]
                        if args == expected:
                            logger.info("Function signature validation passed")
                            return True, None
                        else:
                            error_msg = f"Expected parameters {expected}, got {args}"
                            logger.error(error_msg)
                            return False, error_msg
            
            error_msg = "Function 'select_next_node' not found"
            logger.error(error_msg)
            return False, error_msg
        
        except SyntaxError as e:
            error_msg = f"Syntax Error: {e.msg}"
            logger.error(error_msg)
            return False, error_msg
    
    @staticmethod
    def validate_imports(code: str) -> tuple[bool, Optional[str]]:
        """
        Validate that code has necessary imports.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        tree = ast.parse(code)
        imports = set()
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)
        
        # numpy is typically needed for np.ndarray type hints
        if "numpy" not in imports and "np" not in code:
            logger.warning("NumPy not imported, but might be needed")
        
        return True, None
    
    @staticmethod
    def validate_all(code: str) -> Dict[str, Any]:
        """
        Run all validations.
        
        Returns:
            Dictionary with validation results
        """
        syntax_ok, syntax_err = CodeValidator.validate_syntax(code)
        func_ok, func_err = CodeValidator.validate_function_signature(code)
        imports_ok, imports_err = CodeValidator.validate_imports(code)
        
        all_valid = syntax_ok and func_ok and imports_ok
        
        return {
            "is_valid": all_valid,
            "syntax_valid": syntax_ok,
            "syntax_error": syntax_err,
            "function_valid": func_ok,
            "function_error": func_err,
            "imports_valid": imports_ok,
            "imports_error": imports_err,
        }
