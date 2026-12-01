import os
import sys
import pickle
import json
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np
from typing import Dict, List, Tuple
from scipy.spatial.distance import cdist

# Add project root to path
ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))

from util.PatchHelper import LoadPatches, ExtractPatchInfo, FormatPatchContent
from util.FileHelper import ReadFileContent


class OfflinePatchRetriever:
    def __init__(self,
                 history_dataset_name: str = "Lin2022TOSEM",
                 test_dataset_name: str = "Lin2022TOSEM",
                 dataset_prefix: str = "../../datasets/",
                 similarity_threshold: float = 0.9,
                 max_similar_patches: int = 10,
                 allow_same_defect: bool = False):
        self.history_dataset_name = history_dataset_name
        self.test_dataset_name = test_dataset_name
        self.dataset_prefix = dataset_prefix
        self.similarity_threshold = similarity_threshold
        self.max_similar_patches = max_similar_patches
        self.allow_same_defect = allow_same_defect

        print("Loading all patches...")
        self.history_all_patches, self.test_all_patches = self._load_all_patches()
        print(f"Loaded {len(self.history_all_patches)} patches from history corpus")
        print(f"Loaded {len(self.test_all_patches)} patches from test corpus")
        self.all_patches = list(set(self.history_all_patches + self.test_all_patches))
        print(f"Loaded {len(self.all_patches)} different patches from all corpus")

        print("Preprocessing patch contents...")
        self.preprocessed_patches = self._preprocess_patches()
        print("Patch preprocessing completed!")

        print("Computing patch embeddings...")
        self._compute_embeddings()
        print("Patch embeddings computed!")

    def _load_all_patches(self) -> Tuple[
        List[Tuple[str, str, int, str, str, str]], List[Tuple[str, str, int, str, str, str]]]:
        history_patches_data = LoadPatches(self.history_dataset_name, prefix=self.dataset_prefix, no_diff_head=True)
        test_patches_data = LoadPatches(self.test_dataset_name, prefix=self.dataset_prefix, no_diff_head=True)
        history_all_patches = []
        test_all_patches = []

        for patch_path, patch_content in history_patches_data:
            try:
                correctness, proj, bug_id, tool = ExtractPatchInfo(patch_path, self.history_dataset_name)
                history_all_patches.append((patch_path, patch_content, correctness, proj, bug_id, tool))
            except Exception as e:
                print(f"Warning: Failed to extract info for {patch_path}: {e}")
                continue

        for patch_path, patch_content in test_patches_data:
            try:
                correctness, proj, bug_id, tool = ExtractPatchInfo(patch_path, self.test_dataset_name)
                test_all_patches.append((patch_path, patch_content, correctness, proj, bug_id, tool))
            except Exception as e:
                print(f"Warning: Failed to extract info for {patch_path}: {e}")
                continue

        return history_all_patches, test_all_patches

    def _preprocess_patches(self) -> Dict[str, str]:
        preprocessed = {}

        for patch_path, patch_content, correctness, proj, bug_id, tool in self.all_patches:
            preprocessed[patch_path] = patch_content

        return preprocessed

    def _compute_embeddings(self):
        try:
            import torch
            from transformers import AutoTokenizer, AutoConfig
            from retrieval.simcse_model import SimcseModel

            print("Loading SimCSE model directly for embeddings...")

            model_path = "./retrieval/pretrained_retrieval_model_cls_dropout_0.15/best/"
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

            tokenizer = AutoTokenizer.from_pretrained(model_path)
            config = AutoConfig.from_pretrained(model_path)

            max_length = getattr(config, 'max_position_embeddings', 480)
            if max_length > 512:
                max_length = 480

            print(f"Using max_length: {max_length}")

            model = SimcseModel(
                pretrained_model=model_path,
                pooling='cls',
                dropout=0.15
            )

            model_weights = torch.load(
                os.path.join(model_path, 'pytorch_model.bin'),
                map_location=device
            )

            restored_state_dict = {}
            for key, value in model_weights.items():
                restored_key = 'bert.' + key
                restored_state_dict[restored_key] = value

            try:
                model.load_state_dict(restored_state_dict)
                print("Loaded model with restored keys")
            except Exception as e:
                print(f"Failed with restored keys, trying original: {e}")
                model.load_state_dict(model_weights)

            model.to(device)
            model.eval()

            patch_contents = []
            self.patch_paths = []

            for patch_path in self.preprocessed_patches:
                content = self.preprocessed_patches[patch_path]
                if content.strip():
                    patch_contents.append(content)
                    self.patch_paths.append(patch_path)

            print(f"Computing embeddings for {len(patch_contents)} patches...")

            batch_size = 32
            self.patch_embeddings = []

            with torch.no_grad():
                for i in range(0, len(patch_contents), batch_size):
                    batch_contents = patch_contents[i:i + batch_size]

                    # Tokenize
                    inputs = tokenizer(
                        batch_contents,
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors='pt'
                    ).to(device)

                    # Get embeddings
                    outputs = model(inputs['input_ids'], inputs['attention_mask'])
                    self.patch_embeddings.append(outputs.cpu().numpy())

            self.patch_embeddings = np.vstack(self.patch_embeddings)
            print(f"Computed embeddings shape: {self.patch_embeddings.shape}")

        except Exception as e:
            print(f"Warning: Failed to use trained model: {e}")
            print("Falling back to simple text similarity...")
            self._compute_simple_similarity()

    def _compute_simple_similarity(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        patch_contents = []
        self.patch_paths = []

        for patch_path in self.preprocessed_patches:
            content = self.preprocessed_patches[patch_path]
            if content.strip():
                patch_contents.append(content)
                self.patch_paths.append(patch_path)

        vectorizer = TfidfVectorizer(max_features=1000, stop_words=None)
        self.patch_embeddings = vectorizer.fit_transform(patch_contents).toarray()
        print(f"Computed TF-IDF embeddings shape: {self.patch_embeddings.shape}")

    def _get_relative_patch_path(self, full_path: str) -> str:
        path_parts = full_path.replace('\\', '/').split('/')
        try:
            if self.history_dataset_name in path_parts:
                dataset_index = path_parts.index(self.history_dataset_name)
            else:
                dataset_index = path_parts.index(self.test_dataset_name)
            relative_path = '/'.join(path_parts[dataset_index:])
            return relative_path
        except ValueError:
            return Path(full_path).name

    def _should_exclude_patch(self, query_proj: str, query_bug_id: str,
                              candidate_proj: str, candidate_bug_id: str) -> bool:
        return query_proj == candidate_proj and query_bug_id == candidate_bug_id

    def _find_patch_info_by_path(self, patch_path: str):
        for path, content, correctness, proj, bug_id, tool in self.all_patches:
            if path == patch_path:
                return correctness, proj, bug_id, tool
        return None

    def retrieve_similar_patches_for_all(self) -> Dict[str, List[Tuple[str, int, float]]]:
        similar_patches_dict = {}

        print("Starting offline patch retrieval within dataset...")

        for i, (query_patch_path, _, query_correctness, query_proj, query_bug_id, query_tool) in enumerate(
                tqdm(self.all_patches)):
            if self.test_dataset_name not in query_patch_path:
                continue
            relative_path = self._get_relative_patch_path(query_patch_path)

            try:
                query_index = self.patch_paths.index(query_patch_path)
            except ValueError:
                print(f"Warning: Query patch not found in embeddings: {relative_path}")
                similar_patches_dict[relative_path] = []
                continue

            try:
                query_embedding = self.patch_embeddings[query_index]
                cosine_distance = cdist(query_embedding.reshape(1, -1), self.patch_embeddings, metric="cosine")
                similarities = 1 - cosine_distance[0]
                # similarities = np.dot(self.patch_embeddings, query_embedding)

                sorted_indices = np.argsort(similarities)[::-1]

                filtered_similar = []
                for idx in sorted_indices:
                    candidate_path = self.patch_paths[idx]
                    similarity_score = similarities[idx]

                    if candidate_path == query_patch_path:
                        continue

                    if self.history_dataset_name not in candidate_path:
                        continue

                    if similarity_score < self.similarity_threshold:
                        break

                    candidate_info = self._find_patch_info_by_path(candidate_path)
                    if candidate_info is None:
                        continue

                    cand_correctness, cand_proj, cand_bug_id, cand_tool = candidate_info

                    if not self.allow_same_defect and self._should_exclude_patch(query_proj, query_bug_id, cand_proj,
                                                                                 cand_bug_id):
                        continue

                    cand_relative_path = self._get_relative_patch_path(candidate_path)

                    filtered_similar.append((cand_relative_path, cand_correctness, float(similarity_score)))

                    if len(filtered_similar) >= self.max_similar_patches:
                        break

                similar_patches_dict[relative_path] = filtered_similar

            except Exception as e:
                print(f"Warning: Failed to retrieve for {relative_path}: {e}")
                similar_patches_dict[relative_path] = []

        return similar_patches_dict

    def save_results(self, results: Dict, output_path: str):
        print(f"Saving results to {output_path}...")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        pickle_path = output_path.replace('.json', '.pkl')
        with open(pickle_path, 'wb') as f:
            pickle.dump(results, f)

        print(f"Results saved to {output_path} and {pickle_path}")

        total_patches = len(results)
        patches_with_similar = sum(1 for v in results.values() if v)
        avg_similar_count = np.mean([len(v) for v in results.values()])

        print(f"Statistics:")
        print(f"  Total patches: {total_patches}")
        print(f"  Patches with similar patches: {patches_with_similar}")
        print(f"  Average similar patches per query: {avg_similar_count:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Offline patch retrieval within Lin2022TOSEM dataset")
    parser.add_argument("--history_dataset", type=str, default="Merge",
                        help="History dataset name")
    parser.add_argument("--test_dataset", type=str, default="Merge",
                        help="Test dataset name")
    parser.add_argument("--dataset_prefix", type=str, default="../../datasets/",
                        help="Dataset path prefix")
    parser.add_argument("--similarity_threshold", type=float, default=0.9,
                        help="Similarity threshold (paper uses 0.9)")
    parser.add_argument("--max_similar_patches", type=int, default=10,
                        help="Maximum number of similar patches to retrieve (paper uses 10)")
    parser.add_argument("--output", type=str, default="./retrieval/offline_similar_patches_internal.json",
                        help="Output file path")
    parser.add_argument("--allow_same_defect", default=False, action="store_true")

    args = parser.parse_args()

    offline_retriever = OfflinePatchRetriever(
        history_dataset_name=args.history_dataset,
        test_dataset_name=args.test_dataset,
        dataset_prefix=args.dataset_prefix,
        similarity_threshold=args.similarity_threshold,
        max_similar_patches=args.max_similar_patches,
        allow_same_defect=args.allow_same_defect
    )

    results = offline_retriever.retrieve_similar_patches_for_all()

    offline_retriever.save_results(results, args.output)

    print("Offline patch retrieval completed successfully!")


if __name__ == "__main__":
    main()
