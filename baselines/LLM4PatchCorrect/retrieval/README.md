# LLM4PatchCorrect Retrieval System

This module implements the retrieval component of LLM4PatchCorrect using SimCSE (Simple Contrastive learning for Sentence Embeddings) with CodeBERT as the base model.

## Quick Start

### 1. Environment Setup

Run the following commands on your remote server:

```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install pandas==1.1.5
pip install -U scikit-learn
pip install numpy
pip install nltk
pip install deepspeed
pip install pandas
pip uninstall huggingface_hub
pip install huggingface_hub==0.25.2
pip install transformers===4.28.1
pip install accelerate
pip install sentence-transformers
pip install scipy
pip install loguru
```

### 2. Data Preparation

```bash
chmod +x setup_data.sh
./setup_data.sh
```

Download the ManySStuBs4J dataset and place the pickle file at `./data/code_change_list.pkl`.

### 3. Training the Retriever

```bash
python train.py --pretrain_model_path microsoft/codebert-base-mlm --train_data_path ./data/code_change_list.pkl --epoch_num 3 --batch_size 16
```

### 4. Offline Patch Retrieval (Recommended)

After training is complete, run offline retrieval to precompute similar patches:

```bash
cd ../
python offline_retrieval.py \
  --dataset Lin2022TOSEM \
  --dataset_prefix ../../datasets/ \
  --retriever_model_path ./retrieval/pretrained_retrieval_model/best/ \
  --retriever_data_path ./retrieval/data/code_change_list.pkl \
  --similarity_threshold 0.9 \
  --max_similar_patches 10 \
  --output ./retrieval/offline_similar_patches.json
```

### 5. Running LLM4PatchCorrect with Retrieval

#### Using Offline Retrieval (Fast)
```bash
python run.py \
  --with_similar_sample \
  --use_offline_retrieval \
  --offline_similar_patches ./retrieval/offline_similar_patches.json \
  --dataset Lin2022TOSEM \
  --model your_model_name \
  --output results_with_retrieval.json
```

#### Using Online Retrieval (Slower)
```bash
python run.py \
  --with_similar_sample \
  --retriever_model_path ./retrieval/pretrained_retrieval_model/best/ \
  --retriever_data_path ./retrieval/data/code_change_list.pkl \
  --num_similar_patches 5 \
  --dataset Lin2022TOSEM \
  --model your_model_name \
  --output results_with_retrieval.json
```

## Module Components

- `simcse_model.py`: SimCSE model definition with CodeBERT backbone
- `data_loader.py`: Data loading utilities for training and inference
- `train.py`: Training script for the contrastive learning model
- `retriever.py`: Main retriever interface for patch similarity search
- `../offline_retrieval.py`: Offline patch retrieval system
- `../run.py`: Modified main framework with retrieval integration

## Key Features

### Offline Retrieval System
- **Pre-computation**: Computes all patch similarities offline for faster inference
- **Same-bug filtering**: Automatically excludes patches from the same bug ID
- **Threshold filtering**: Only retrieves patches above similarity threshold (0.9)
- **Efficient storage**: Results saved in JSON and pickle formats

### Patch Preprocessing
- **Diff header removal**: Strips `+++`, `---`, `@@`, `Index:` lines
- **Code extraction**: Only preserves `+` and `-` prefixed code lines
- **Content cleaning**: Removes prefixes and normalizes whitespace

### Integration Options
- **Offline mode**: Use precomputed similarities (recommended for production)
- **Online mode**: Real-time similarity computation (useful for development)
- **Fallback**: Graceful degradation when retrieval is unavailable

## Training Parameters

Key hyperparameters (matching original paper):
- Learning rate: 5e-5
- Dropout: 0.1
- Batch size: 16
- Max sequence length: 480
- Pooling method: last-avg
- Temperature (contrastive loss): 0.05

## Data Format

### Training Data (ManySStuBs4J)
- Pickle file containing list of code change strings
- Each entry represents a single-statement bug-fix patch
- Total: ~153,652 patches

### Offline Retrieval Results
```json
{
  "Lin2022TOSEM/correct/Patch1-Chart-1-jGenProg.java": [
    ["Lin2022TOSEM/correct/Patch2-Chart-2-jGenProg.java", 1, 0.95],
    ["Lin2022TOSEM/overfitting/Patch3-Lang-3-jMutRepair.java", 0, 0.91]
  ]
}
```

Format: `{patch_relative_path: [(similar_patch_path, correctness_label, similarity_score)]}`

### Validation Data (Optional)
- Text file with format: `id|SpecialSeperatorForDevSet|code1|SpecialSeperatorForDevSet|code2|SpecialSeperatorForDevSet|score`

## Paper Implementation Details

### Similarity Threshold and Retrieval Count
- **Threshold**: 0.9 (as mentioned in the paper)
- **Max similar patches**: 10 (as mentioned in the paper)
- **Application**: Applied during retrieval, not training

### Same-Bug Filtering
- Excludes patches from the same project and bug ID
- Implements realistic evaluation scenario
- Prevents data leakage in cross-tool validation

### Retrieval Integration
- Retrieved patches serve as in-context learning examples
- Format: "Q: It was wrong or correct? A: It was {correct/wrong}"
- Enhances LLM's patch correctness assessment capability

## Model Architecture

- **Base model**: CodeBERT (microsoft/codebert-base-mlm)
- **Contrastive learning**: SimCSE with dropout-based augmentation
- **Pooling strategy**: Last layer average pooling
- **Output**: 768-dimensional embeddings for code similarity search

## Performance Considerations

- **Offline retrieval**: One-time computation, saves significant inference time
- **Memory usage**: Precomputed embeddings stored in memory for fast access
- **Batch processing**: Efficient similarity computation using matrix operations
- **Caching**: Model and embeddings cached for repeated use

## Troubleshooting

### Common Issues
1. **Model loading errors**: Ensure correct path format for local models
2. **Memory issues**: Reduce batch size or use gradient accumulation
3. **Empty retrieval results**: Check similarity threshold and data preprocessing
4. **Path resolution**: Use absolute paths when in doubt

### Debug Mode
```bash
# Enable verbose logging
python offline_retrieval.py --verbose

# Test with smaller dataset
python offline_retrieval.py --max_patches 100
```

## Future Enhancements

- Support for cross-language patch retrieval
- Dynamic similarity thresholds based on patch complexity
- Integration with additional code representation models
- Real-time similarity indexing for large-scale datasets