# Script that after converting the model to ONNX, moves the ONNX model, the vocab.txt and the config.json files to the assets directory of the Flutter project.

#  static const String _modelAsset = 'bert-emotion/bert-emotion.onnx';
#   static const String _vocabAsset = 'bert-emotion/vocab.txt';
#   static const String _configAsset = 'bert-emotion/config.json';

import shutil
from pathlib import Path

# Define the source and destination paths
source_dir = Path("bert-emotion")
destination_dir = Path("assets/bert-emotion")

# Create the destination directory if it doesn't exist
destination_dir.mkdir(parents=True, exist_ok=True)

# List of non-model files to copy
files_to_move = ["vocab.txt", "config.json", "bert-emotion.onnx"]

# Move each file from the source to the destination
for file_name in files_to_move:
    source_file = source_dir / file_name
    destination_file = destination_dir / file_name
    
    if source_file.exists():
        shutil.copy(source_file, destination_file)
        print(f"Moved {source_file} to {destination_file}")
    else:
        print(f"Warning: {source_file} does not exist and cannot be moved.")