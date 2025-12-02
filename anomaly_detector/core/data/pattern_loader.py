"""
Pattern Loader - Load signal patterns from CSV files
"""
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional


class Pattern:
    """Signal pattern with state transitions"""
    
    def __init__(self, name: str, states: List[List[str]], timestamps: np.ndarray):
        self.name = name
        self.states = states  # List of timesteps, each with list of signal strings
        self.timestamps = timestamps
    
    def __len__(self):
        return len(self.states)
    
    def get_transitions(self) -> List[Tuple[List[str], List[str]]]:
        """Extract (state_t, state_t+1) transition pairs as signal strings"""
        return [(self.states[i], self.states[i + 1]) for i in range(len(self.states) - 1)]
    
    def get_transition_vectors(self) -> np.ndarray:
        """
        Convert transitions to character-level integer vectors for neural network
        
        Example:
        state_t = ["0000", "1001"]
        state_t+1 = ["0001", "1010"]
        → "00001001" + "00011010" → [0,0,0,0,1,0,0,1,0,0,0,1,1,0,1,0]
        """
        vectors = []
        for state_t, state_t_next in self.get_transitions():
            # Concatenate all signals from both states
            combined = ''.join(state_t) + ''.join(state_t_next)
            vector = [int(char) for char in combined]
            vectors.append(vector)
        return np.array(vectors, dtype=np.float32)


class PatternLoader:
    """Load signal patterns from CSV files"""
    
    def __init__(self, num_signals: Optional[int] = None):
        self.num_signals = num_signals
        self.chars_per_signal = None
    
    def load_from_csv(self, filepath: str, pattern_name: Optional[str] = None) -> Pattern:
        """
        Load pattern from CSV
        
        Format: One state per line, signals separated by commas
        Examples:
        - "0000" → 1 signal (4 chars)
        - "0000,1001,1000" → 3 signals (4 chars each)
        """
        filepath = Path(filepath)
        pattern_name = pattern_name or filepath.stem
        
        with open(filepath, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
        
        states = [self._parse_line(line) for line in lines]
        
        # Auto-detect signal characteristics from first state
        signals_per_state = len(states[0])
        chars_per_signal = len(states[0][0])
        
        # Validate all signals have consistent length
        for state_idx, state in enumerate(states):
            if len(state) != signals_per_state:
                raise ValueError(
                    f"Inconsistent signal count in '{pattern_name}' at timestep {state_idx}: "
                    f"expected {signals_per_state} signals, got {len(state)}"
                )
            for sig_idx, signal in enumerate(state):
                if len(signal) != chars_per_signal:
                    raise ValueError(
                        f"Inconsistent signal length in '{pattern_name}' at timestep {state_idx}, signal {sig_idx}: "
                        f"expected {chars_per_signal} chars, got {len(signal)} ('{signal}')"
                    )
        
        # Set or validate dimensions
        if self.num_signals is None:
            self.num_signals = signals_per_state
            self.chars_per_signal = chars_per_signal
        else:
            if self.num_signals != signals_per_state:
                raise ValueError(
                    f"Signal count mismatch in '{pattern_name}': "
                    f"expected {self.num_signals} signals, got {signals_per_state}"
                )
            if self.chars_per_signal != chars_per_signal:
                raise ValueError(
                    f"Signal length mismatch in '{pattern_name}': "
                    f"expected {self.chars_per_signal} chars per signal, got {chars_per_signal}"
                )
        
        timestamps = np.arange(len(states))
        return Pattern(pattern_name, states, timestamps)
    
    def load_reference_patterns(self, directory: str) -> Dict[str, Pattern]:
        """Load all CSV files from directory as reference patterns"""
        patterns = {}
        for csv_file in sorted(Path(directory).glob('*.csv')):
            pattern = self.load_from_csv(csv_file)
            patterns[pattern.name] = pattern
            print(f"Loaded '{pattern.name}': {len(pattern)} timesteps, {self.num_signals} signals")
        
        if patterns:
            print(f"\nDetected: {self.num_signals} signals × {self.chars_per_signal} chars = {self.get_transition_vector_length()} total input features")
        
        return patterns
    
    def get_transition_vector_length(self) -> int:
        """
        Calculate total character count for a transition
        
        Returns: num_signals × chars_per_signal × 2 (for state_t + state_t+1)
        """
        if self.num_signals is None or self.chars_per_signal is None:
            raise RuntimeError("Load patterns first to detect signal dimensions")
        return self.num_signals * self.chars_per_signal * 2
    
    def _parse_line(self, line: str) -> List[str]:
        """
        Parse line into signal strings
        
        Examples:
        - "0000" → ["0000"]
        - "0000,1001,1000" → ["0000", "1001", "1000"]
        """
        if ',' in line:
            return [s.strip() for s in line.split(',')]
        else:
            return [line.strip()]