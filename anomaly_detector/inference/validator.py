"""
Validator - Main validation engine for bug detection
"""
import torch
import time
from typing import Dict

from anomaly_detector.core.models.transition_encoder import TransitionEncoder
from anomaly_detector.core.models.embedding_bank import EmbeddingBank
from anomaly_detector.core.data.pattern_loader import PatternLoader, Pattern


class TransitionValidator:
    """GPU-accelerated transition validator"""
    
    def __init__(
        self,
        encoder: TransitionEncoder,
        device: str = 'cuda',
        similarity_threshold: float = 0.99,
        batch_size: int = 2048
    ):
        self.encoder = encoder.to(device)
        self.device = torch.device(device)
        self.similarity_threshold = similarity_threshold
        self.batch_size = batch_size
        
        self.embedding_bank = EmbeddingBank(
            encoder=encoder,
            device=device,
            similarity_threshold=similarity_threshold
        )
        
        print(f"Validator initialized on {device} (threshold: {similarity_threshold})")
    
    def load_reference_patterns(self, patterns: Dict[str, Pattern]):
        """Load and encode reference patterns"""
        print(f"\nLoading {len(patterns)} reference patterns...")
        self.embedding_bank.build_from_patterns(patterns, batch_size=self.batch_size)
        
        stats = self.embedding_bank.get_statistics()
        print(f"✓ Ready: {stats['total_transitions']} transitions, {stats['memory_mb']:.2f} MB")
    
    def validate_pattern(self, debug_pattern: Pattern, verbose: bool = True) -> Dict:
        """Validate debug pattern against references"""
        if not self.embedding_bank.is_built:
            raise RuntimeError("Load reference patterns first")
        
        if verbose:
            print(f"\nValidating '{debug_pattern.name}': {len(debug_pattern)-1} transitions")
        
        start_time = time.time()
        
        # Get transition vectors for neural network
        transition_vectors = debug_pattern.get_transition_vectors()
        transitions_tensor = torch.from_numpy(transition_vectors)
        
        # Validate using embedding bank
        is_valid = self.embedding_bank.validate_transitions(transitions_tensor, self.batch_size)
        
        # Find bugs
        bug_indices = [i for i, valid in enumerate(is_valid) if not valid]
        bugs = []
        
        if bug_indices:
            for idx in bug_indices:
                # Get original signal strings
                state_from = debug_pattern.states[idx]
                state_to = debug_pattern.states[idx + 1]
                
                # Format as comma-separated strings
                state_from_str = ','.join(state_from)
                state_to_str = ','.join(state_to)
                trans_str = f"{state_from_str}→{state_to_str}"
                
                bugs.append({
                    'index': idx,
                    'transition': trans_str,
                    'time_start': int(debug_pattern.timestamps[idx]),
                    'time_end': int(debug_pattern.timestamps[idx + 1]),
                    'state_from': state_from_str,
                    'state_to': state_to_str
                })

        elapsed = time.time() - start_time
        
        report = {
            'pattern_name': debug_pattern.name,
            'total_transitions': len(transition_vectors),
            'valid_transitions': sum(is_valid),
            'invalid_transitions': len(bug_indices),
            'bugs': bugs,
            'is_bug_free': len(bug_indices) == 0,
            'validation_time_seconds': elapsed
        }
        
        if verbose:
            status = '✓ PASS' if report['is_bug_free'] else f'✗ FAIL ({len(bugs)} bugs)'
            print(f"Result: {status} ({elapsed:.2f}s)")
            
            if bugs:
                print(f"\nBUGS FOUND in '{debug_pattern.name}.csv':")
                print(f"  {'Line':<6} {'From State':<20} {'To State':<20} {'Transition'}")
                print(f"  {'-'*6} {'-'*20} {'-'*20} {'-'*40}")
                
                for bug in bugs:
                    csv_line = bug['index'] + 1  # 1-based line numbering
                    print(f"  {csv_line:<6} {bug['state_from']:<20} {bug['state_to']:<20} {bug['transition']}")
                
                print("")
        
        return report
    
    def validate_from_file(self, filepath: str, loader: PatternLoader, verbose: bool = True) -> Dict:
        """Load and validate pattern from file"""
        pattern = loader.load_from_csv(filepath)
        return self.validate_pattern(pattern, verbose)