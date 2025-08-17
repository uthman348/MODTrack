#!/bin/bash

echo "======================="
echo "Joint Training Started!"
echo "======================="

# Step 1: Train the Joint Model
python jmodt/train_joint.py

echo "======================="
echo "Training Completed!"
echo "Starting Evaluation..."
echo "======================="

# Step 2: Evaluate the Trained Model
python jmodt/eval/evaluate_joint.py

echo "======================="
echo "Evaluation Completed!"
echo "All Done. 🎯"
echo "======================="
