import sys

import torch
import torch.nn.functional as F
import pickle
import os
from typing import List, Tuple
import numpy as np
from transformers import AutoTokenizer

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
from sentence_transformers import SentenceTransformer

from .simcse_model import SimcseModel


class PatchRetriever:
    """Patch retriever for LLM4PatchCorrect using SimCSE"""

    def __init__(self, model_path: str = './pretrained_model/best/',
                 data_path: str = './data/code_change_list.pkl',
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the patch retriever

        Args:
            model_path: Path to the trained SimCSE model
            data_path: Path to the ManySStuBs4J pickle file containing training patches
            device: Device to run inference on
        """
        self.model_path = model_path
        self.data_path = data_path
        self.device = device

        # Load model and tokenizer
        self._load_model()

        # Load and precompute embeddings for training patches
        self._load_training_patches()
        self._precompute_embeddings()

    def _load_model(self):
        """Load the trained SimCSE model"""
        if os.path.exists(os.path.join(self.model_path, 'pytorch_model.bin')):
            # Load tokenizer and config
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

            # Load our custom SimCSE model
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(self.model_path)

            # Initialize SimCSE model
            self.model = SimcseModel(
                pretrained_model=self.model_path,  # Will load config from here
                pooling='cls',  # Should match training config
                dropout=0.15  # Should match training config
            )

            # Load trained weights
            model_weights = torch.load(
                os.path.join(self.model_path, 'pytorch_model.bin'),
                map_location=self.device
            )

            # The training script renames keys by removing the first component (e.g., 'bert.')
            # We need to restore the original key names to match our model structure
            restored_state_dict = {}
            for key, value in model_weights.items():
                # Restore original key structure by adding 'bert.' prefix
                restored_key = 'bert.' + key
                restored_state_dict[restored_key] = value

            try:
                # Try to load the restored state dict
                self.model.load_state_dict(restored_state_dict)
                print(f"Loaded SimCSE model with restored keys from {self.model_path}")
            except Exception as e:
                print(f"Failed to load with restored keys, trying original keys: {e}")
                # If that fails, try loading the original state dict
                self.model.load_state_dict(model_weights)
                print(f"Loaded SimCSE model with original keys from {self.model_path}")

            self.model.to(self.device)
            self.model.eval()
        else:
            raise FileNotFoundError(f"Trained model not found at {self.model_path}")

    def _load_training_patches(self):
        """Load training patches from pickle file"""
        if os.path.exists(self.data_path):
            with open(self.data_path, 'rb') as f:
                self.training_patches = pickle.load(f)
            print(f"Loaded {len(self.training_patches)} training patches")
        else:
            raise FileNotFoundError(f"Training data not found at {self.data_path}")

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        batch_size = 32

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]

                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=480,  # Match training config
                    return_tensors='pt'
                ).to(self.device)

                # Get embeddings
                outputs = self.model(inputs['input_ids'], inputs['attention_mask'])
                embeddings.append(outputs.cpu().numpy())

        return np.vstack(embeddings)

    def _precompute_embeddings(self):
        """Precompute embeddings for all training patches"""
        print("Precomputing embeddings for training patches...")
        # Clean the patches (same preprocessing as training)
        cleaned_patches = []
        for patch in self.training_patches:
            import re
            cleaned_patch = re.sub(r"\n", " ", patch)
            cleaned_patch = re.sub(r"\s+", " ", cleaned_patch)
            cleaned_patches.append(cleaned_patch)

        # Compute embeddings using our SimCSE model
        self.patch_embeddings = self._encode_texts(cleaned_patches)
        print(f"Precomputed embeddings shape: {self.patch_embeddings.shape}")

    def retrieve_similar_patches(self, query_patch: str, k: int = 5,
                               exclude_same_bug: bool = False,
                               bug_id: str = None) -> List[Tuple[str, float]]:
        """
        Retrieve k most similar patches to the query patch

        Args:
            query_patch: The input patch to find similar patches for
            k: Number of similar patches to retrieve
            exclude_same_bug: Whether to exclude patches from the same bug (for realistic evaluation)
            bug_id: Bug ID to exclude patches from (when exclude_same_bug=True)

        Returns:
            List of tuples (patch_content, similarity_score)
        """
        # Encode query patch
        query_embedding = self._encode_texts([query_patch])[0]

        # Compute similarities
        similarities = np.dot(self.patch_embeddings, query_embedding)

        # Get top-k indices
        top_k_indices = np.argsort(similarities)[::-1][:k*2]  # Get more in case we need to filter

        results = []
        for idx in top_k_indices:
            if len(results) >= k:
                break

            patch_content = self.training_patches[idx]
            similarity_score = similarities[idx]

            # TODO: Implement same-bug filtering logic if exclude_same_bug=True
            # This would require bug metadata not available in current dataset

            results.append((patch_content, float(similarity_score)))

        return results

    def retrieve_for_prompt(self, query_patch: str, k: int = 5,
                           correct_label: int = 1) -> List[Tuple[str, int]]:
        """
        Retrieve similar patches formatted for LLM4PatchCorrect prompt

        Args:
            query_patch: The input patch
            k: Number of similar patches to retrieve
            correct_label: Label to assign to retrieved patches (1=correct, 0=incorrect)

        Returns:
            List of tuples (patch_content, label) ready for prompt construction
        """
        similar_patches = self.retrieve_similar_patches(query_patch, k)

        # Format for prompt: assume retrieved patches have the specified label
        formatted_patches = []
        for patch_content, similarity_score in similar_patches:
            formatted_patches.append((patch_content, correct_label))

        return formatted_patches


def create_patch_retriever(model_path: str = './pretrained_model/best/',
                          data_path: str = './data/code_change_list.pkl') -> PatchRetriever:
    """
    Factory function to create a PatchRetriever instance

    Args:
        model_path: Path to trained SimCSE model
        data_path: Path to ManySStuBs4J training data

    Returns:
        Configured PatchRetriever instance
    """
    return PatchRetriever(model_path=model_path, data_path=data_path)