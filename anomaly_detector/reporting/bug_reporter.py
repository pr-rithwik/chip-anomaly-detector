"""
Bug Reporter - Generate formatted reports from validation results
Supports console, text file, JSON, and CSV export formats
"""
import json
import csv
from pathlib import Path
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


class BatchBugReporter:
    """Generate reports for multiple validation runs"""
    
    def __init__(self, validation_reports: List[Dict]):
        """
        Args:
            validation_reports: List of validation reports
        """
        self.reports = [BugReport(r) for r in validation_reports]
        self.timestamp = datetime.now().isoformat()
    
    def to_console_summary(self) -> str:
        """Generate console summary for all reports"""
        lines = []
        lines.append("=" * 70)
        lines.append("BATCH BUG DETECTION SUMMARY")
        lines.append("=" * 70)
        lines.append(f"Generated: {self.timestamp}")
        lines.append(f"Total Patterns Validated: {len(self.reports)}")
        lines.append("")
        
        # Overall statistics
        bug_free_count = sum(1 for r in self.reports if r.report['is_bug_free'])
        total_bugs = sum(r.report['invalid_transitions'] for r in self.reports)
        total_transitions = sum(r.report['total_transitions'] for r in self.reports)
        
        lines.append("-" * 70)
        lines.append("OVERALL STATISTICS")
        lines.append("-" * 70)
        lines.append(f"Bug-Free Patterns: {bug_free_count}/{len(self.reports)}")
        lines.append(f"Patterns with Bugs: {len(self.reports) - bug_free_count}")
        lines.append(f"Total Transitions Validated: {total_transitions}")
        lines.append(f"Total Bugs Found: {total_bugs}")
        lines.append("")
        
        # Per-pattern summary
        lines.append("-" * 70)
        lines.append("PER-PATTERN RESULTS")
        lines.append("-" * 70)
        
        for report in self.reports:
            status = "✓ OK" if report.report['is_bug_free'] else f"⚠ {report.report['invalid_transitions']} BUGS"
            lines.append(f"{report.report['pattern_name']:30s} {status}")
        
        lines.append("")
        lines.append("=" * 70)
        
        return "\n".join(lines)
    
    def to_json(self, filepath: Optional[str] = None, indent: int = 2) -> str:
        """Export batch report as JSON"""
        batch_data = {
            'timestamp': self.timestamp,
            'total_patterns': len(self.reports),
            'bug_free_count': sum(1 for r in self.reports if r.report['is_bug_free']),
            'total_bugs': sum(r.report['invalid_transitions'] for r in self.reports),
            'reports': [
                {
                    'pattern_name': r.report['pattern_name'],
                    'is_bug_free': r.report['is_bug_free'],
                    'invalid_transitions': r.report['invalid_transitions'],
                    'bugs': r.report['bugs']
                }
                for r in self.reports
            ]
        }
        
        json_str = json.dumps(batch_data, indent=indent)
        
        if filepath:
            with open(filepath, 'w') as f:
                f.write(json_str)
            print(f"Batch JSON report saved to {filepath}")
        
        return json_str
    
    def to_csv(self, filepath: str):
        """Export all bugs from all patterns to CSV"""
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow(['Pattern', 'Bug_Index', 'Transition', 'Time_Start', 'Time_End', 'State_From', 'State_To'])
            
            # All bugs from all patterns
            for report in self.reports:
                if report.report['is_bug_free']:
                    writer.writerow([report.report['pattern_name'], 'NONE', 'BUG-FREE', '', '', '', ''])
                else:
                    for bug in report.report['bugs']:
                        writer.writerow([
                            report.report['pattern_name'],
                            bug['index'],
                            bug['transition'],
                            bug['time_start'],
                            bug['time_end'],
                            bug['state_from'],
                            bug['state_to']
                        ])
        
        print(f"Batch CSV report saved to {filepath}")
    
    def save_all_formats(self, output_dir: str, base_name: str = 'bug_report'):
        """
        Save reports in all formats
        
        Args:
            output_dir: Directory to save reports
            base_name: Base filename for reports
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save summary text
        summary_path = output_path / f"{base_name}_summary.txt"
        with open(summary_path, 'w') as f:
            f.write(self.to_console_summary())
        print(f"Summary saved to {summary_path}")
        
        # Save JSON
        json_path = output_path / f"{base_name}_full.json"
        self.to_json(json_path)
        
        # Save CSV
        csv_path = output_path / f"{base_name}_bugs.csv"
        self.to_csv(csv_path)
        
        # Save individual detailed reports
        details_dir = output_path / "detailed"
        details_dir.mkdir(exist_ok=True)
        
        for report in self.reports:
            pattern_name = report.report['pattern_name'].replace(' ', '_')
            detail_path = details_dir / f"{pattern_name}_report.txt"
            report.to_text_file(detail_path, detailed=True)
        
        print(f"\nAll reports saved to {output_dir}/")


def generate_report(validation_report: Dict, output_format: str = 'console') -> str:
    """
    Quick function to generate report in specified format
    
    Args:
        validation_report: Validation report dictionary
        output_format: 'console', 'json', 'csv', or 'text'
    
    Returns:
        report_string: Formatted report (or filepath for file outputs)
    """
    bug_report = BugReport(validation_report)
    
    if output_format == 'console':
        return bug_report.to_console()
    elif output_format == 'json':
        return bug_report.to_json()
    elif output_format == 'csv':
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = f"bug_report_{timestamp}.csv"
        bug_report.to_csv(filepath)
        return filepath
    elif output_format == 'text':
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = f"bug_report_{timestamp}.txt"
        bug_report.to_text_file(filepath)
        return filepath
    else:
        raise ValueError(f"Unknown format: {output_format}")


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