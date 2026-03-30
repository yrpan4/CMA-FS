"""Core token monitoring functionality."""
import threading
from datetime import datetime
from typing import Optional, Dict, List, Any
from pathlib import Path
import json
from token_monitor.models import APICallRecord, SessionTokenStats
from logger import logger


class TokenMonitor:
    """Singleton token monitor for collecting and managing token usage."""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        """Ensure singleton pattern."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize token monitor."""
        if not hasattr(self, '_initialized'):
            self.call_records: List[APICallRecord] = []
            self.session_stats: Optional[SessionTokenStats] = None
            self._lock = threading.Lock()
            self._initialized = True
            self.logger = logger
    
    def start_session(self):
        """Start a new monitoring session."""
        with self._lock:
            self.call_records = []
            current_time = datetime.now().isoformat()
            self.session_stats = SessionTokenStats(
                session_start_time=current_time
            )
            self.logger.info("Token monitoring session started")
    
    def end_session(self) -> SessionTokenStats:
        """End current monitoring session."""
        with self._lock:
            if self.session_stats:
                self.session_stats.session_end_time = datetime.now().isoformat()
                self.logger.info(
                    f"Token monitoring session ended. "
                    f"Total tokens: {self.session_stats.total_tokens}, "
                    f"Cost: ${self.session_stats.total_cost:.6f}"
                )
                return self.session_stats
            else:
                self.logger.warning("No active session to end")
                return None
    
    def record_api_call(
        self,
        agent_type: str,
        model: str,
        api_url: str,
        iteration: int,
        temperature: float,
        max_tokens: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        response_text: str = "",
        success: bool = True,
        error_message: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> APICallRecord:
        """Record an API call with token usage.
        
        Args:
            agent_type: Type of agent (e.g., 'algorithm_agent', 'code_agent')
            model: Model name used
            api_url: API URL used
            iteration: Iteration number
            temperature: Temperature parameter used
            max_tokens: Max tokens parameter used
            prompt_tokens: Number of prompt tokens used
            completion_tokens: Number of completion tokens used
            response_text: The response text from API
            success: Whether the call was successful
            error_message: Error message if failed
            metadata: Additional metadata
        
        Returns:
            APICallRecord: The recorded API call
        """
        with self._lock:
            record = APICallRecord(
                timestamp=datetime.now().isoformat(),
                agent_type=agent_type,
                model=model,
                api_url=api_url,
                iteration=iteration,
                temperature=temperature,
                max_tokens=max_tokens,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                response_length=len(response_text),
                response_preview=response_text[:100] if response_text else "",
                success=success,
                error_message=error_message,
                metadata=metadata or {},
            )
            
            self.call_records.append(record)
            
            # Update session stats
            if self.session_stats:
                self.session_stats.add_record(record)
            
            # Log the call
            if success:
                self.logger.debug(
                    f"API call recorded: {agent_type} | "
                    f"Tokens: {record.prompt_tokens}+{record.completion_tokens} | "
                    f"Cost: ${record.estimated_cost:.6f}"
                )
            else:
                self.logger.warning(
                    f"Failed API call recorded: {agent_type} | "
                    f"Error: {error_message}"
                )
            
            return record
    
    def get_session_stats(self) -> Optional[SessionTokenStats]:
        """Get current session statistics."""
        with self._lock:
            return self.session_stats
    
    def get_call_records(self) -> List[APICallRecord]:
        """Get all call records."""
        with self._lock:
            return self.call_records.copy()
    
    def get_stats_by_agent(self) -> Dict[str, Dict[str, Any]]:
        """Get aggregated statistics by agent type."""
        with self._lock:
            stats = {}
            for record in self.call_records:
                if record.agent_type not in stats:
                    stats[record.agent_type] = {
                        'count': 0,
                        'total_tokens': 0,
                        'total_cost': 0.0,
                        'successful': 0,
                        'failed': 0,
                    }
                
                stats[record.agent_type]['count'] += 1
                stats[record.agent_type]['total_tokens'] += record.total_tokens
                stats[record.agent_type]['total_cost'] += record.estimated_cost
                
                if record.success:
                    stats[record.agent_type]['successful'] += 1
                else:
                    stats[record.agent_type]['failed'] += 1
            
            return stats
    
    def get_stats_by_model(self) -> Dict[str, Dict[str, Any]]:
        """Get aggregated statistics by model."""
        with self._lock:
            stats = {}
            for record in self.call_records:
                if record.model not in stats:
                    stats[record.model] = {
                        'count': 0,
                        'prompt_tokens': 0,
                        'completion_tokens': 0,
                        'total_tokens': 0,
                        'total_cost': 0.0,
                    }
                
                stats[record.model]['count'] += 1
                stats[record.model]['prompt_tokens'] += record.prompt_tokens
                stats[record.model]['completion_tokens'] += record.completion_tokens
                stats[record.model]['total_tokens'] += record.total_tokens
                stats[record.model]['total_cost'] += record.estimated_cost
            
            return stats
    
    def export_records_to_json(self, filepath: str) -> str:
        """Export all call records to JSON file.
        
        Args:
            filepath: Path to save JSON file
        
        Returns:
            str: Absolute path to saved file
        """
        with self._lock:
            output_path = Path(filepath)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            records_data = [record.to_dict() for record in self.call_records]
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(records_data, f, indent=2, ensure_ascii=False, default=str)
            
            self.logger.info(f"Token records exported to {output_path}")
            return str(output_path)
    
    def export_session_stats_to_json(self, filepath: str) -> str:
        """Export session statistics to JSON file.
        
        Args:
            filepath: Path to save JSON file
        
        Returns:
            str: Absolute path to saved file
        """
        with self._lock:
            output_path = Path(filepath)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            if self.session_stats:
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(self.session_stats.to_json_str())
                
                self.logger.info(f"Session stats exported to {output_path}")
                return str(output_path)
            else:
                self.logger.warning("No session stats to export")
                return ""
    
    def clear(self):
        """Clear all recorded data."""
        with self._lock:
            self.call_records = []
            self.session_stats = None
            self.logger.info("Token monitor cleared")
