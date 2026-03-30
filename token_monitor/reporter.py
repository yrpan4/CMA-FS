"""Token usage report generation."""
from datetime import datetime
from typing import Optional
from pathlib import Path
from token_monitor.monitor import TokenMonitor
from logger import logger
import json


class TokenReporter:
    """Generate and export token usage reports."""
    
    def __init__(self):
        """Initialize reporter."""
        self.monitor = TokenMonitor()
        self.logger = logger
    
    def generate_summary_report(self) -> str:
        """Generate a human-readable summary report.
        
        Returns:
            str: Formatted summary report
        """
        stats = self.monitor.get_session_stats()
        
        if not stats:
            return "No session statistics available"
        
        report = []
        report.append("=" * 70)
        report.append("TOKEN USAGE SUMMARY REPORT")
        report.append("=" * 70)
        report.append("")
        
        # Session info
        report.append(f"Session Start: {stats.session_start_time}")
        if stats.session_end_time:
            report.append(f"Session End:   {stats.session_end_time}")
        report.append("")
        
        # Overall statistics
        report.append("OVERALL STATISTICS")
        report.append("-" * 70)
        report.append(f"Total API Calls:        {stats.total_api_calls}")
        report.append(f"Successful Calls:       {stats.successful_calls}")
        report.append(f"Failed Calls:           {stats.failed_calls}")
        report.append("")
        
        # Token usage
        report.append("TOKEN USAGE")
        report.append("-" * 70)
        report.append(f"Total Prompt Tokens:    {stats.total_prompt_tokens:,}")
        report.append(f"Total Completion Tokens: {stats.total_completion_tokens:,}")
        report.append(f"Total Tokens:           {stats.total_tokens:,}")
        report.append("")
        
        # Cost estimation
        report.append("COST ESTIMATION")
        report.append("-" * 70)
        report.append(f"Estimated Total Cost:   ${stats.total_cost:.6f}")
        if stats.total_api_calls > 0:
            avg_cost = stats.total_cost / stats.total_api_calls
            report.append(f"Average Cost per Call:  ${avg_cost:.8f}")
        report.append("")
        
        # Breakdown by agent
        if stats.calls_by_agent:
            report.append("CALLS BY AGENT")
            report.append("-" * 70)
            for agent, count in stats.calls_by_agent.items():
                report.append(f"  {agent:30s}: {count:5d} calls")
            report.append("")
        
        # Breakdown by model
        if stats.calls_by_model:
            report.append("CALLS BY MODEL")
            report.append("-" * 70)
            for model, count in stats.calls_by_model.items():
                report.append(f"  {model:30s}: {count:5d} calls")
            report.append("")
        
        # Errors
        if stats.errors:
            report.append("ERRORS")
            report.append("-" * 70)
            for i, error in enumerate(stats.errors[:10], 1):  # Show first 10 errors
                report.append(f"  {i}. {error}")
            if len(stats.errors) > 10:
                report.append(f"  ... and {len(stats.errors) - 10} more errors")
            report.append("")
        
        report.append("=" * 70)
        
        return "\n".join(report)
    
    def generate_detailed_report(self) -> str:
        """Generate a detailed report with all API calls.
        
        Returns:
            str: Formatted detailed report
        """
        report = [self.generate_summary_report()]
        report.append("\n")
        report.append("DETAILED API CALL LOG")
        report.append("=" * 70)
        report.append("")
        
        records = self.monitor.get_call_records()
        
        if not records:
            report.append("No API calls recorded")
        else:
            for i, record in enumerate(records, 1):
                report.append(f"Call #{i}")
                report.append("-" * 70)
                report.append(f"Timestamp:           {record.timestamp}")
                report.append(f"Agent:               {record.agent_type}")
                report.append(f"Model:               {record.model}")
                report.append(f"API URL:             {record.api_url}")
                report.append(f"Iteration:           {record.iteration}")
                report.append(f"Temperature:         {record.temperature}")
                report.append(f"Max Tokens Param:    {record.max_tokens}")
                report.append(f"Prompt Tokens:       {record.prompt_tokens}")
                report.append(f"Completion Tokens:   {record.completion_tokens}")
                report.append(f"Total Tokens:        {record.total_tokens}")
                report.append(f"Estimated Cost:      ${record.estimated_cost:.8f}")
                report.append(f"Status:              {'SUCCESS' if record.success else 'FAILED'}")
                if not record.success:
                    report.append(f"Error:               {record.error_message}")
                if record.response_preview:
                    report.append(f"Response Preview:    {record.response_preview[:60]}...")
                report.append("")
        
        report.append("=" * 70)
        
        return "\n".join(report)
    
    def save_summary_report(self, filepath: Optional[str] = None) -> str:
        """Save summary report to file.
        
        Args:
            filepath: Path to save report. If None, auto-generates in logs directory.
        
        Returns:
            str: Path to saved file
        """
        if filepath is None:
            filepath = f"logs/token_report_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        report = self.generate_summary_report()
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        self.logger.info(f"Summary report saved to {output_path}")
        return str(output_path)
    
    def save_detailed_report(self, filepath: Optional[str] = None) -> str:
        """Save detailed report to file.
        
        Args:
            filepath: Path to save report. If None, auto-generates in logs directory.
        
        Returns:
            str: Path to saved file
        """
        if filepath is None:
            filepath = f"logs/token_report_detailed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        report = self.generate_detailed_report()
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        self.logger.info(f"Detailed report saved to {output_path}")
        return str(output_path)
    
    def print_summary(self):
        """Print summary report to console."""
        report = self.generate_summary_report()
        print(report)
    
    def print_detailed(self):
        """Print detailed report to console."""
        report = self.generate_detailed_report()
        print(report)
