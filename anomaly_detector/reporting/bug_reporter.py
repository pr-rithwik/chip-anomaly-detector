"""
Bug Reporter - Generate formatted reports from validation results
Supports console, text file, JSON, and CSV export formats
"""
import json
import csv
from typing import Dict, List, Optional
from datetime import datetime


class BugReport:
    """Container for bug report data"""
    
    def __init__(self, validation_report: Dict):
        """
        Args:
            validation_report: Output from TransitionValidator.validate_pattern()
        """
        self.report = validation_report
        self.timestamp = datetime.now().isoformat()
    
    def to_console(self, detailed: bool = True) -> str:
        """
        Format report for console output
        
        Args:
            detailed: Include detailed bug information
        
        Returns:
            formatted_text: Formatted report string
        """
        lines = []
        lines.append("=" * 70)
        lines.append("BUG DETECTION REPORT")
        lines.append("=" * 70)
        lines.append(f"Pattern: {self.report['pattern_name']}")
        lines.append(f"Generated: {self.timestamp}")
        lines.append(f"Validation Time: {self.report['validation_time_seconds']:.2f}s")
        lines.append("")
        
        lines.append("-" * 70)
        lines.append("SUMMARY")
        lines.append("-" * 70)
        lines.append(f"Total Transitions: {self.report['total_transitions']}")
        lines.append(f"Valid Transitions: {self.report['valid_transitions']}")
        lines.append(f"Invalid Transitions: {self.report['invalid_transitions']}")
        lines.append(f"Status: {'✓ BUG-FREE' if self.report['is_bug_free'] else '⚠ BUGS DETECTED'}")
        lines.append("")
        
        if not self.report['is_bug_free']:
            lines.append("-" * 70)
            lines.append(f"BUGS FOUND: {len(self.report['bugs'])}")
            lines.append("-" * 70)
            
            if detailed:
                for i, bug in enumerate(self.report['bugs'], 1):
                    lines.append(f"\nBug #{i}:")
                    lines.append(f"  Transition Index: {bug['index']}")
                    lines.append(f"  Time Range: {bug['time_start']} → {bug['time_end']}")
                    lines.append(f"  Transition: {bug['transition']}")
                    lines.append(f"  State From: {bug['state_from']}")
                    lines.append(f"  State To: {bug['state_to']}")
            else:
                # Compact format
                lines.append("\nBug Indices: " + ", ".join(str(b['index']) for b in self.report['bugs']))
                lines.append("Bug Transitions: " + ", ".join(b['transition'] for b in self.report['bugs']))
        
        lines.append("")
        lines.append("=" * 70)
        
        return "\n".join(lines)
    
    def to_json(self, filepath: Optional[str] = None, indent: int = 2) -> str:
        """
        Export report as JSON
        
        Args:
            filepath: Path to save JSON (None = return string only)
            indent: JSON indentation level
        
        Returns:
            json_string: JSON formatted report
        """
        report_data = {
            'timestamp': self.timestamp,
            'pattern_name': self.report['pattern_name'],
            'summary': {
                'total_transitions': self.report['total_transitions'],
                'valid_transitions': self.report['valid_transitions'],
                'invalid_transitions': self.report['invalid_transitions'],
                'is_bug_free': self.report['is_bug_free'],
                'validation_time_seconds': self.report['validation_time_seconds'],
            },
            'bugs': self.report['bugs']
        }
        
        json_str = json.dumps(report_data, indent=indent)
        
        if filepath:
            with open(filepath, 'w') as f:
                f.write(json_str)
            print(f"JSON report saved to {filepath}")
        
        return json_str
    
    def to_csv(self, filepath: str):
        """
        Export bugs to CSV format
        
        Args:
            filepath: Path to save CSV file
        """
        if self.report['is_bug_free']:
            # Create empty CSV with headers
            with open(filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Pattern', 'Bug_Index', 'Transition', 'Time_Start', 'Time_End', 'State_From', 'State_To'])
                writer.writerow([self.report['pattern_name'], 'NONE', 'BUG-FREE', '', '', '', ''])
        else:
            with open(filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                
                # Header
                writer.writerow(['Pattern', 'Bug_Index', 'Transition', 'Time_Start', 'Time_End', 'State_From', 'State_To'])
                
                # Bug rows
                for bug in self.report['bugs']:
                    writer.writerow([
                        self.report['pattern_name'],
                        bug['index'],
                        bug['transition'],
                        bug['time_start'],
                        bug['time_end'],
                        bug['state_from'],
                        bug['state_to']
                    ])
        
        print(f"CSV report saved to {filepath}")
    
    def to_text_file(self, filepath: str, detailed: bool = True):
        """
        Save report as text file
        
        Args:
            filepath: Path to save text file
            detailed: Include detailed information
        """
        text = self.to_console(detailed=detailed)
        
        with open(filepath, 'w') as f:
            f.write(text)
        
        print(f"Text report saved to {filepath}")


if __name__ == '__main__':
    # Test with sample report
    sample_report = {
        'pattern_name': 'TEST_DEBUG',
        'total_transitions': 100,
        'valid_transitions': 95,
        'invalid_transitions': 5,
        'is_bug_free': False,
        'validation_time_seconds': 1.23,
        'bugs': [
            {
                'index': 10,
                'transition': '1010→0101',
                'time_start': 10,
                'time_end': 11,
                'state_from': '1010',
                'state_to': '0101'
            },
            {
                'index': 25,
                'transition': '1111→0000',
                'time_start': 25,
                'time_end': 26,
                'state_from': '1111',
                'state_to': '0000'
            }
        ]
    }
    
    print("Testing Bug Reporter")
    print("\n" + "=" * 70 + "\n")
    
    # Test console output
    report = BugReport(sample_report)
    print(report.to_console())
    
    # Test JSON
    print("\nJSON Output:")
    print(report.to_json()[:200] + "...")