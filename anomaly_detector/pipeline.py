"""
Pipeline - End-to-end validation workflow
"""
import torch
from pathlib import Path

from anomaly_detector.config import Config
from anomaly_detector.core.models.transition_encoder import TransitionEncoder
from anomaly_detector.core.data.pattern_loader import PatternLoader
from anomaly_detector.inference.validator import TransitionValidator
from anomaly_detector.reporting.bug_reporter import BugReport


class ValidationPipeline:
    """Complete validation pipeline"""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.device = self.config.setup_device()
        self.validator = None
        
        print("=" * 70)
        print("Anomaly Detection Pipeline")
        print("=" * 70)
        print(f"Device: {self.device}")
        print("=" * 70)
    
    def run(
        self,
        good_patterns_dir: str,
        debug_patterns_dir: str,
        output_dir: str = 'outputs'
    ):
        """Run complete validation pipeline"""
        
        # Load reference patterns
        print("\n[1/4] Loading reference patterns...")
        loader = PatternLoader()
        ref_patterns = loader.load_reference_patterns(good_patterns_dir)
        
        # Auto-detect num_signals
        num_signals = list(ref_patterns.values())[0].states.shape[1]
        print(f"Detected {num_signals} signals per state")
        
        # Create encoder and validator
        print("\n[2/4] Creating encoder...")
        encoder = TransitionEncoder(
            num_signals=num_signals,
            embedding_dim=self.config.model.embedding_dim
        ).to(self.device)
        encoder.make_deterministic()
        print(f"Encoder: {encoder.get_num_parameters():,} parameters")
        
        print("\n[3/4] Building validator...")
        self.validator = TransitionValidator(
            encoder=encoder,
            device=str(self.device),
            similarity_threshold=self.config.inference.similarity_threshold
        )
        self.validator.load_reference_patterns(ref_patterns)
        
        # Validate all debug patterns
        print("\n[4/4] Validating debug patterns...")
        debug_files = list(Path(debug_patterns_dir).glob('*.csv'))
        print(f"Found {len(debug_files)} debug patterns")
        
        reports = []
        for debug_file in debug_files:
            report = self.validator.validate_from_file(str(debug_file))
            reports.append(report)
            
            # Save report
            output_path = Path(output_dir) / debug_file.stem
            output_path.mkdir(parents=True, exist_ok=True)
            
            bug_report = BugReport(report)
            bug_report.to_text_file(str(output_path / 'report.txt'))
            bug_report.to_json(str(output_path / 'report.json'))
            bug_report.to_csv(str(output_path / 'bugs.csv'))
        
        # Summary
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        bug_free = sum(1 for r in reports if r['is_bug_free'])
        total_bugs = sum(r['invalid_transitions'] for r in reports)
        print(f"Patterns validated: {len(reports)}")
        print(f"Bug-free: {bug_free}/{len(reports)}")
        print(f"Total bugs: {total_bugs}")
        print("=" * 70)
        
        return reports


def quick_validate(good_patterns_dir: str, debug_patterns_dir: str, output_dir: str = 'outputs'):
    """Quick validation with defaults"""
    pipeline = ValidationPipeline()
    return pipeline.run(good_patterns_dir, debug_patterns_dir, output_dir)