"""API interface for querying token monitoring data."""
from typing import Optional, Dict, Any, List
from datetime import datetime
from token_monitor import TokenMonitor
from logger import logger


class TokenMonitorAPI:
    """API for accessing and querying token monitoring data."""
    
    def __init__(self):
        """Initialize API."""
        self.monitor = TokenMonitor()
    
    def get_session_summary(self) -> Dict[str, Any]:
        """Get a summary of the current session.
        
        Returns:
            Dictionary with session summary statistics
        """
        stats = self.monitor.get_session_stats()
        
        if not stats:
            return {"error": "No active session"}
        
        return {
            "session_start": stats.session_start_time,
            "session_end": stats.session_end_time,
            "total_calls": stats.total_api_calls,
            "successful_calls": stats.successful_calls,
            "failed_calls": stats.failed_calls,
            "total_tokens": {
                "prompt": stats.total_prompt_tokens,
                "completion": stats.total_completion_tokens,
                "total": stats.total_tokens,
            },
            "estimated_cost": f"${stats.total_cost:.6f}",
            "calls_by_agent": stats.calls_by_agent,
            "calls_by_model": stats.calls_by_model,
            "error_count": len(stats.errors),
        }
    
    def get_all_call_records(self) -> List[Dict[str, Any]]:
        """Get all recorded API calls.
        
        Returns:
            List of API call records
        """
        records = self.monitor.get_call_records()
        return [record.to_dict() for record in records]
    
    def get_calls_by_agent(self, agent_type: str) -> List[Dict[str, Any]]:
        """Get all calls made by a specific agent.
        
        Args:
            agent_type: Type of agent (e.g., 'algorithm_agent', 'code_agent')
        
        Returns:
            List of matching call records
        """
        records = self.monitor.get_call_records()
        filtered = [r.to_dict() for r in records if r.agent_type == agent_type]
        return filtered
    
    def get_calls_by_iteration(self, iteration: int) -> List[Dict[str, Any]]:
        """Get all calls made during a specific iteration.
        
        Args:
            iteration: Iteration number
        
        Returns:
            List of matching call records
        """
        records = self.monitor.get_call_records()
        filtered = [r.to_dict() for r in records if r.iteration == iteration]
        return filtered
    
    def get_stats_by_agent(self) -> Dict[str, Dict[str, Any]]:
        """Get aggregated statistics per agent type.
        
        Returns:
            Dictionary mapping agent type to statistics
        """
        return self.monitor.get_stats_by_agent()
    
    def get_stats_by_model(self) -> Dict[str, Dict[str, Any]]:
        """Get aggregated statistics per model.
        
        Returns:
            Dictionary mapping model name to statistics
        """
        return self.monitor.get_stats_by_model()
    
    def get_stats_by_iteration(self) -> Dict[int, Dict[str, Any]]:
        """Get aggregated statistics per iteration.
        
        Returns:
            Dictionary mapping iteration number to statistics
        """
        stats = {}
        records = self.monitor.get_call_records()
        
        for record in records:
            iteration = record.iteration
            if iteration not in stats:
                stats[iteration] = {
                    'count': 0,
                    'prompt_tokens': 0,
                    'completion_tokens': 0,
                    'total_tokens': 0,
                    'total_cost': 0.0,
                    'successful': 0,
                    'failed': 0,
                }
            
            stats[iteration]['count'] += 1
            stats[iteration]['prompt_tokens'] += record.prompt_tokens
            stats[iteration]['completion_tokens'] += record.completion_tokens
            stats[iteration]['total_tokens'] += record.total_tokens
            stats[iteration]['total_cost'] += record.estimated_cost
            
            if record.success:
                stats[iteration]['successful'] += 1
            else:
                stats[iteration]['failed'] += 1
        
        return stats
    
    def get_failed_calls(self) -> List[Dict[str, Any]]:
        """Get all failed API calls.
        
        Returns:
            List of failed call records
        """
        records = self.monitor.get_call_records()
        failed = [r.to_dict() for r in records if not r.success]
        return failed
    
    def get_cost_estimate(self) -> Dict[str, Any]:
        """Get cost estimation.
        
        Returns:
            Cost estimation data
        """
        stats = self.monitor.get_session_stats()
        
        if not stats:
            return {"error": "No session data"}
        
        return {
            "total_cost": f"${stats.total_cost:.6f}",
            "average_cost_per_call": f"${stats.total_cost / max(1, stats.total_api_calls):.8f}",
            "breakdown_by_model": {
                model: f"${self.monitor.get_stats_by_model().get(model, {}).get('total_cost', 0):.6f}"
                for model in stats.calls_by_model.keys()
            },
            "breakdown_by_agent": {
                agent: f"${self._get_agent_cost(agent):.6f}"
                for agent in stats.calls_by_agent.keys()
            },
        }
    
    def get_token_usage(self) -> Dict[str, Any]:
        """Get token usage statistics.
        
        Returns:
            Token usage statistics
        """
        stats = self.monitor.get_session_stats()
        
        if not stats:
            return {"error": "No session data"}
        
        total = stats.total_tokens
        if total == 0:
            ratio = 0
        else:
            ratio = stats.total_completion_tokens / total
        
        return {
            "prompt_tokens": stats.total_prompt_tokens,
            "completion_tokens": stats.total_completion_tokens,
            "total_tokens": stats.total_tokens,
            "completion_ratio": f"{ratio:.2%}",
            "average_tokens_per_call": int(total / max(1, stats.total_api_calls)),
        }
    
    def export_json(self, filepath: str) -> str:
        """Export all data to JSON.
        
        Args:
            filepath: Path to save JSON file
        
        Returns:
            Path to saved file
        """
        return self.monitor.export_records_to_json(filepath)
    
    def export_stats_json(self, filepath: str) -> str:
        """Export session stats to JSON.
        
        Args:
            filepath: Path to save JSON file
        
        Returns:
            Path to saved file
        """
        return self.monitor.export_session_stats_to_json(filepath)
    
    def _get_agent_cost(self, agent_type: str) -> float:
        """Get total cost for a specific agent."""
        records = self.monitor.get_call_records()
        return sum(r.estimated_cost for r in records if r.agent_type == agent_type)


# Global API instance
_api_instance = None


def get_token_monitor_api() -> TokenMonitorAPI:
    """Get or create the global token monitor API instance.
    
    Returns:
        TokenMonitorAPI instance
    """
    global _api_instance
    if _api_instance is None:
        _api_instance = TokenMonitorAPI()
    return _api_instance
