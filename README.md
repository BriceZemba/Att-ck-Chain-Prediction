# ATT&CK Chain Prediction with Transformer

This project implements a predictive model for cyber attack sequences using a Transformer-based architecture. It anticipates the next MITRE ATT&CK technique in an attack chain by treating the sequence as a language modeling problem.

## Project Structure

- `model.py`: PyTorch implementation of the Transformer Encoder model.
- `extract_sequences.py`: Script to extract real attack sequences from MITRE STIX data.
- `generate_synthetic_data.py`: Augments the dataset with realistic phase-based sequences.
- `knowledge_graph.py`: Integrates predictions with a CTI Knowledge Graph for context.
- `visualize_results.py`: Generates evaluation plots.
- `attack_transformer.pth`: Trained model weights.
- `vocab.json`: Mapping of techniques to token IDs.

## How to Run

1. **Install dependencies**:
   ```bash
   pip install torch matplotlib
   ```

2. **Prepare data**:
   ```bash
   python3 scripts/extract_sequences.py
   python3 scripts/generate_synthetic_data.py
   ```

3. **Train the model**:
   ```bash
   python3 scripts/model.py
   ```

4. **Inference & KG Integration**:
   ```bash
   python3 scripts/knowledge_graph.py
   ```

## Design Decisions

- **Transformer Encoder**: Chosen over RNNs for its ability to capture long-range dependencies and parallelize training.
- **Top-k Accuracy**: Used as the primary metric because multiple techniques can logically follow a given step in an attack.
- **STIX Integration**: Real-world data ensures the model learns actual adversary behaviors rather than just theoretical paths.

## Limitations

- The current model relies on static phase ordering for some synthetic data; real-world attacks often deviate from linear paths.
- Contextual features (victim industry, software versions) are not yet included in the input tokens.
