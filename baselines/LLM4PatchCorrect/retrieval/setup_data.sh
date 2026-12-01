#!/bin/bash

# Download ManySStuBs4J dataset
echo "Setting up data directory..."
mkdir -p data

# Note: The actual ManySStuBs4J dataset needs to be obtained separately
# This script provides the structure and commands needed

echo "Data preparation instructions:"
echo "1. Download ManySStuBs4J dataset from: https://github.com/nakhlarafi/manysstubs4j"
echo "2. Extract the dataset and locate the pickle file containing patch data"
echo "3. Copy the pickle file to: ./data/code_change_list.pkl"
echo ""
echo "Expected data format:"
echo "- pickle file containing list of code change strings"
echo "- Each string represents a single-statement bug-fix patch"
echo ""

# Create validation data directory
mkdir -p validation_data

echo "For validation data (optional):"
echo "1. Create validation_data/valid.txt with format:"
echo "   Each line: id|SpecialSeperatorForDevSet|code1|SpecialSeperatorForDevSet|code2|SpecialSeperatorForDevSet|similarity_score"
echo ""

# Create model save directory
mkdir -p pretrained_model
mkdir -p logs

echo "Setup complete! Directory structure:"
echo "├── data/"
echo "│   └── code_change_list.pkl  (ManySStuBs4J dataset - to be downloaded)"
echo "├── validation_data/"
echo "│   └── valid.txt  (optional validation data)"
echo "├── pretrained_model/  (trained models will be saved here)"
echo "├── logs/  (training logs)"
echo "└── retrieval scripts"