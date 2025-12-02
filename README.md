# Chip Simulation Anomaly Detector

AI-powered validation system for detecting invalid state transitions in chip simulation results.

## Overview

When chip designers modify designs, they run simulations to verify that existing functionality hasn't broken. This system automates the validation by comparing simulation outputs (debug patterns) against known-good reference patterns, flagging any state transitions that don't exist in the validated designs.

**Why AI?** While this can be solved with simple hash matching, the system uses PyTorch neural networks to establish AI/ML capabilities within the organization and provide a foundation for future enhancements like pattern learning and anomaly detection.

## What It Does

1. **Loads reference patterns** - Multiple validated design patterns with proven state transitions
2. **Encodes transitions** - Converts state transitions to neural network embeddings using PyTorch
3. **Validates debug patterns** - Checks each debug transition against reference patterns
4. **Reports bugs** - Generates detailed reports showing which transitions are invalid and where they occur

## Installation

### On Mac (Development)
```bash
cd anomaly_detector
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### On Ubuntu with CUDA (Production)
```bash
cd anomaly_detector
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-cuda.txt
pip install -e .

# Verify GPU is working
python verify_cuda.py
```

## Data Format

CSV files with one state per line, signals separated by commas:

**Single signal:**
```
0000
0001
0010
0011
```

**Multiple signals:**
```
0000,1001,1000
0001,1010,1001
0010,1011,1010
```

Each signal is a binary string. The system auto-detects the number of signals and their length.

## Usage

### Simple Validation

Edit `validate.py` to specify your files:
```python
GOOD_PATTERN_FILES = [
    'data/good_patterns/pattern_1.csv',
    'data/good_patterns/pattern_2.csv',
]

DEBUG_PATTERN_FILES = [
    'data/debug_patterns/debug.csv',
]
```

Run:
```bash
python validate.py
```

### Output Example
```
[1/4] Loading 3 reference pattern files...
Loaded 'pattern_1': 16 timesteps, 1 signals
Detected: 1 signals × 4 chars = 8 total input features

[2/4] Creating encoder...
✓ Using GPU: NVIDIA GeForce RTX 3050
Encoder: 82,944 parameters

[3/4] Building validator...
✓ Ready: 45 transitions, 0.02 MB

[4/4] Validating 1 debug pattern(s)...

BUGS FOUND in 'debug.csv':
  Line   From State           To State             Transition
  ------ -------------------- -------------------- ----------
  3      1101                 1100                 1101→1100
  7      1000                 0111                 1000→0111

✓ Validation complete! Check outputs/ for reports.
```

### Programmatic Usage
```python
from anomaly_detector.core.data.pattern_loader import PatternLoader
from anomaly_detector.core.models.transition_encoder import TransitionEncoder
from anomaly_detector.inference.validator import TransitionValidator
from anomaly_detector import Config

# Setup
config = Config()
device = config.setup_device()

# Load patterns
loader = PatternLoader()
patterns = loader.load_reference_patterns('data/good_patterns')

# Create encoder with auto-detected dimensions
encoder = TransitionEncoder(
    signal_length=loader.get_transition_vector_length(),
    embedding_dim=128
).to(device)
encoder.make_deterministic()

# Build validator
validator = TransitionValidator(encoder, device=str(device))
validator.load_reference_patterns(patterns)

# Validate
report = validator.validate_from_file('data/debug_patterns/debug.csv', loader)

# Check results
if report['is_bug_free']:
    print("✓ No bugs found")
else:
    print(f"✗ Found {report['invalid_transitions']} bugs")
```

## Output Reports

Generated in `outputs/<pattern_name>/`:
- `report.txt` - Human-readable summary
- `report.json` - Machine-readable JSON
- `bugs.csv` - Bug list for spreadsheets

## Project Structure
```
anomaly_detector/
├── core/
│   ├── data/pattern_loader.py       # Load CSV patterns
│   └── models/
│       ├── transition_encoder.py    # PyTorch neural network
│       └── embedding_bank.py        # GPU-accelerated storage
├── inference/validator.py           # Validation engine
├── reporting/bug_reporter.py        # Report generation
└── config.py                        # Configuration

validate.py                          # Main entry point
verify_cuda.py                       # CUDA verification
requirements.txt                     # Mac dependencies
requirements-cuda.txt                # Ubuntu/GPU dependencies
```

## Configuration

Edit `config.py` to adjust settings:
```python
@dataclass
class ModelConfig:
    embedding_dim: int = 128           # Embedding size
    hidden_dims: list = [256, 256]     # Network architecture

@dataclass
class InferenceConfig:
    similarity_threshold: float = 0.999999  # Strict matching
    batch_size: int = 2048                  # GPU batch size

@dataclass
class SystemConfig:
    device: str = 'cuda'               # 'cuda' or 'cpu'
    seed: int = 42                     # Reproducibility
```

## Technical Details

**System:** PyTorch-based neural network with CUDA acceleration for GPU processing

**Architecture:**
- 3-layer feedforward network (256→256→128 dimensions)
- Deterministic initialization for consistent results
- L2-normalized 128-dimensional embeddings
- Cosine similarity matching with 0.999999 threshold

**Processing:**
- Signals treated as strings until neural network boundary
- Character-level conversion for NN input
- Batch processing (2048 transitions per batch)
- Target: <20 seconds for ~100MB datasets on NVIDIA RTX 3050

## Requirements

- Python 3.8+
- PyTorch 2.0+
- NVIDIA GPU with CUDA 11.8+ (for production)
- Ubuntu OS (production) or macOS (development)