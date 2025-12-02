"""
Validation script with flexible configuration
Edit the lists below to specify which files to validate
"""
from pathlib import Path
from anomaly_detector.pipeline import quick_validate
from anomaly_detector.core.data.pattern_loader import PatternLoader
from anomaly_detector.core.models.transition_encoder import TransitionEncoder
from anomaly_detector.inference.validator import TransitionValidator
from anomaly_detector.reporting.bug_reporter import BugReport
from anomaly_detector import Config

MODE = 'files'  # 'directory' / Change to 'files' to use the lists below

# Good pattern files (when MODE = 'files')
GOOD_PATTERN_FILES = [
    'data_raw/good_patterns/pattern_p.csv',
    'data_raw/good_patterns/pattern_q.csv',
    'data_raw/good_patterns/pattern_r.csv',
    'data_raw/good_patterns/pattern_x.csv',
    'data_raw/good_patterns/pattern_y.csv',
    'data_raw/good_patterns/pattern_z.csv',
]

# Debug pattern files (when MODE = 'files')
DEBUG_PATTERN_FILES = [
    'data_raw/debug_patterns/debug_2.csv',
]

# Directory paths (when MODE = 'directory')
GOOD_PATTERNS_DIR = 'data_raw/good_patterns'
DEBUG_PATTERNS_DIR = 'data_raw/debug_patterns'
OUTPUT_DIR = 'outputs'


def validate_with_files(good_pattern_files, debug_pattern_files, output_dir='outputs'):
    """Validate using specific files instead of directories"""
    
    config = Config()
    device = config.setup_device()
    
    print("=" * 70)
    print("Anomaly Detection - File Mode")
    print("=" * 70)
    
    # Load reference patterns
    print(f"\n[1/4] Loading {len(good_pattern_files)} reference pattern files...")
    loader = PatternLoader()
    ref_patterns = {}
    
    for filepath in good_pattern_files:
        pattern = loader.load_from_csv(filepath)
        ref_patterns[pattern.name] = pattern
        print(f"Loaded '{pattern.name}': {len(pattern)} timesteps, {loader.num_signals} signals")
    
    # Auto-detect dimensions from loader
    print(f"\nDetected: {loader.num_signals} signals × {loader.chars_per_signal} chars = {loader.get_transition_vector_length()} total input features")
    
    # Create encoder and validator
    print("\n[2/4] Creating encoder...")
    encoder = TransitionEncoder(
        signal_length=loader.get_transition_vector_length(),
        embedding_dim=config.model.embedding_dim
    ).to(device)
    encoder.make_deterministic()
    print(f"Encoder: {encoder.get_num_parameters():,} parameters")
    
    print("\n[3/4] Building validator...")
    validator = TransitionValidator(
        encoder=encoder,
        device=str(device),
        similarity_threshold=config.inference.similarity_threshold
    )
    validator.load_reference_patterns(ref_patterns)
    
    # Validate debug patterns
    print(f"\n[4/4] Validating {len(debug_pattern_files)} debug pattern(s)...")
    
    reports = []
    for debug_file in debug_pattern_files:
        debug_pattern = loader.load_from_csv(debug_file)
        report = validator.validate_pattern(debug_pattern, verbose=True)
        reports.append(report)
        
        # Save report
        output_path = Path(output_dir) / debug_pattern.name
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


if __name__ == '__main__':
    if MODE == 'files':
        # File mode (use configured lists)
        print("Using file list configuration")
        print(f"Good patterns: {len(GOOD_PATTERN_FILES)} files")
        print(f"Debug patterns: {len(DEBUG_PATTERN_FILES)} files")
        
        reports = validate_with_files(GOOD_PATTERN_FILES, DEBUG_PATTERN_FILES, OUTPUT_DIR)
    
    else:
        # Directory mode (default)
        print("Using directory mode")
        reports = quick_validate(
            good_patterns_dir=GOOD_PATTERNS_DIR,
            debug_patterns_dir=DEBUG_PATTERNS_DIR,
            output_dir=OUTPUT_DIR
        )
    
    print("\n✓ Validation complete! Check outputs/ for reports.")