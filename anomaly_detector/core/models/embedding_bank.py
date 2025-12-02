"""
Embedding Bank - GPU-accelerated reference storage
"""
import torch
from typing import Dict, List


class EmbeddingBank:
    """Store and search reference embeddings on GPU"""
    
    def __init__(
        self,
        encoder: 'TransitionEncoder',
        device: str = 'cuda',
        similarity_threshold: float = 0.99
    ):
        self.encoder = encoder.to(device)
        self.encoder.eval()
        self.device = torch.device(device)
        self.similarity_threshold = similarity_threshold
        
        self.embeddings = None
        self.pattern_names = []
        self.transition_indices = []
        self.is_built = False
    
    def build_from_patterns(self, patterns: Dict[str, 'Pattern'], batch_size: int = 1024):
        """Build embedding bank from reference patterns"""
        all_transitions = []
        
        for pattern_name, pattern in patterns.items():
            transition_vectors = pattern.get_transition_vectors()
            
            for trans_idx, trans_vec in enumerate(transition_vectors):
                all_transitions.append(trans_vec)
                self.pattern_names.append(pattern_name)
                self.transition_indices.append(trans_idx)
        
        # Encode all transitions
        transitions_tensor = torch.tensor(all_transitions, dtype=torch.float32).to(self.device)
        
        embeddings_list = []
        with torch.no_grad():
            for i in range(0, len(transitions_tensor), batch_size):
                batch = transitions_tensor[i:i + batch_size]
                embeddings_list.append(self.encoder(batch))
        
        self.embeddings = torch.cat(embeddings_list, dim=0)
        self.is_built = True
    
    def validate_transitions(self, query_transitions: torch.Tensor, batch_size: int = 2048) -> List[bool]:
        """Validate if transitions exist in reference bank"""
        if not self.is_built:
            raise RuntimeError("Bank not built")
        
        is_valid = []
        
        for i in range(0, len(query_transitions), batch_size):
            batch = query_transitions[i:i + batch_size].to(self.device)
            
            with torch.no_grad():
                query_emb = self.encoder(batch)
                similarities = torch.mm(query_emb, self.embeddings.T)
                max_sims = similarities.max(dim=1)[0]
                batch_valid = (max_sims >= self.similarity_threshold).cpu().tolist()
            
            is_valid.extend(batch_valid)
        
        return is_valid
    
    def get_statistics(self) -> Dict:
        """Get bank statistics"""
        if not self.is_built:
            return {'status': 'not_built'}
        
        return {
            'status': 'built',
            'total_transitions': len(self.embeddings),
            'num_patterns': len(set(self.pattern_names)),
            'embedding_dim': self.embeddings.shape[1],
            'memory_mb': self.embeddings.element_size() * self.embeddings.nelement() / 1e6,
            'device': str(self.device)
        }
    
    def save(self, filepath: str):
        """Save bank to disk"""
        torch.save({
            'embeddings': self.embeddings.cpu(),
            'pattern_names': self.pattern_names,
            'transition_indices': self.transition_indices,
            'similarity_threshold': self.similarity_threshold
        }, filepath)
    
    @classmethod
    def load(cls, filepath: str, encoder, device: str = 'cuda'):
        """Load bank from disk"""
        checkpoint = torch.load(filepath, map_location=device)
        bank = cls(encoder, device, checkpoint['similarity_threshold'])
        bank.embeddings = checkpoint['embeddings'].to(device)
        bank.pattern_names = checkpoint['pattern_names']
        bank.transition_indices = checkpoint['transition_indices']
        bank.is_built = True
        return bank