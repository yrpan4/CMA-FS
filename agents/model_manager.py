"""Model lifecycle management system for LLM clients."""
from typing import Dict, Optional
from agents.llm_client import AbstractLLMClient, ModelLoadingMode, BackendType
from logger import logger


class ModelManager:
    """Manages model lifecycle across agents."""
    
    def __init__(self, loading_mode: ModelLoadingMode = ModelLoadingMode.LAZY):
        """
        Initialize model manager.
        
        Args:
            loading_mode: Global model loading strategy
        """
        self.loading_mode = loading_mode
        self.loaded_models: Dict[str, AbstractLLMClient] = {}
        self.client_references: Dict[str, int] = {}  # Reference counting
    
    def register_client(self, client_id: str, client: AbstractLLMClient) -> AbstractLLMClient:
        """
        Register a client with the manager.
        
        Args:
            client_id: Unique identifier for the client
            client: LLM client instance
        
        Returns:
            The registered client
        """
        if client_id not in self.loaded_models:
            self.loaded_models[client_id] = client
            self.client_references[client_id] = 0
            logger.info(f"Registered client: {client_id}")
        
        return self.loaded_models[client_id]
    
    def acquire(self, client_id: str) -> AbstractLLMClient:
        """
        Acquire a client reference.
        
        Args:
            client_id: Client identifier
        
        Returns:
            The client instance
        
        Raises:
            KeyError: If client not registered
        """
        if client_id not in self.loaded_models:
            raise KeyError(f"Client {client_id} not registered")
        
        client = self.loaded_models[client_id]
        self.client_references[client_id] += 1
        
        # Load model if necessary
        if self.loading_mode == ModelLoadingMode.LAZY:
            client.ensure_loaded()
        elif not client.is_loaded:
            client.ensure_loaded()
        
        logger.debug(f"Acquired {client_id} (ref count: {self.client_references[client_id]})")
        return client
    
    def release(self, client_id: str) -> None:
        """
        Release a client reference.
        
        Args:
            client_id: Client identifier
        """
        if client_id not in self.loaded_models:
            return
        
        self.client_references[client_id] = max(0, self.client_references[client_id] - 1)
        
        # In lazy mode, unload if no more references
        if self.loading_mode == ModelLoadingMode.LAZY and self.client_references[client_id] == 0:
            self.loaded_models[client_id].unload_model()
        
        logger.debug(f"Released {client_id} (ref count: {self.client_references[client_id]})")
    
    def load_all(self) -> None:
        """Load all registered models."""
        logger.info("Loading all registered models...")
        for client_id, client in self.loaded_models.items():
            try:
                client.ensure_loaded()
                logger.info(f"Loaded {client_id}")
            except Exception as e:
                logger.error(f"Failed to load {client_id}: {e}")
    
    def unload_all(self) -> None:
        """Unload all models."""
        logger.info("Unloading all models...")
        for client_id, client in self.loaded_models.items():
            try:
                client.unload_model()
                logger.info(f"Unloaded {client_id}")
            except Exception as e:
                logger.warning(f"Error unloading {client_id}: {e}")
    
    def get_status(self) -> Dict[str, bool]:
        """
        Get loading status of all clients.
        
        Returns:
            Dict mapping client IDs to loaded status
        """
        return {
            client_id: client.is_loaded 
            for client_id, client in self.loaded_models.items()
        }
    
    def __enter__(self):
        """Context manager entry."""
        if self.loading_mode == ModelLoadingMode.PERSISTENT:
            self.load_all()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        if self.loading_mode == ModelLoadingMode.PERSISTENT:
            self.unload_all()


# Global model manager instance
_global_model_manager: Optional[ModelManager] = None


def get_model_manager(loading_mode: ModelLoadingMode = ModelLoadingMode.LAZY) -> ModelManager:
    """
    Get or create global model manager.
    
    Args:
        loading_mode: Model loading strategy
    
    Returns:
        Global model manager instance
    """
    global _global_model_manager
    if _global_model_manager is None:
        _global_model_manager = ModelManager(loading_mode)
        logger.info(f"Created global model manager with {loading_mode.value} loading mode")
    return _global_model_manager


def reset_model_manager() -> None:
    """Reset global model manager."""
    global _global_model_manager
    if _global_model_manager is not None:
        _global_model_manager.unload_all()
    _global_model_manager = None
    logger.info("Reset global model manager")
