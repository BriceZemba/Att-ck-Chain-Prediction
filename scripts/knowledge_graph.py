import json
import torch
import numpy as np
from model import TransformerPredictor

class CTIKnowledgeGraph:
    def __init__(self, stix_file):
        with open(stix_file, 'r') as f:
            data = json.load(f)
        
        self.techniques = {}
        self.relationships = []
        
        for obj in data['objects']:
            if obj['type'] == 'attack-pattern':
                ext_id = ""
                for ext in obj.get('external_references', []):
                    if ext.get('source_name') == 'mitre-attack':
                        ext_id = ext.get('external_id')
                if ext_id:
                    self.techniques[ext_id] = {
                        'name': obj['name'],
                        'description': obj.get('description', ''),
                        'phases': [p['phase_name'] for p in obj.get('kill_chain_phases', [])]
                    }
            elif obj['type'] == 'relationship':
                # Simplified KG: focus on technique relationships if any, 
                # but MITRE STIX mostly has group->tech.
                # We can add 'subtechnique-of' or other structural links.
                self.relationships.append(obj)

    def get_technique_info(self, tech_id):
        return self.techniques.get(tech_id, {"name": "Unknown", "phases": []})

def predict_next(sequence, model, vocab, inv_vocab, kg, top_k=3):
    model.eval()
    max_len = 20
    
    input_ids = [vocab.get(t, vocab['<UNK>']) for t in sequence]
    if len(input_ids) > max_len:
        input_ids = input_ids[-max_len:]
    else:
        input_ids = [vocab['<PAD>']] * (max_len - len(input_ids)) + input_ids
    
    input_tensor = torch.tensor([input_ids])
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        top_probs, top_indices = torch.topk(probs, top_k)
    
    results = []
    for i in range(top_k):
        tech_id = inv_vocab[top_indices[0][i].item()]
        prob = top_probs[0][i].item()
        info = kg.get_technique_info(tech_id)
        results.append({
            "tech_id": tech_id,
            "name": info['name'],
            "probability": prob,
            "phases": info['phases']
        })
    return results

if __name__ == "__main__":
    # Load model and vocab
    with open('vocab.json', 'r') as f:
        vocab = json.load(f)
    inv_vocab = {v: k for k, v in vocab.items()}
    
    model = TransformerPredictor(len(vocab))
    model.load_state_dict(torch.load('attack_transformer.pth'))
    
    kg = CTIKnowledgeGraph('enterprise-attack.json')
    
    # Test prediction
    test_seq = ['T1566', 'T1059.003'] # Phishing -> PowerShell
    print(f"Input sequence: {test_seq}")
    predictions = predict_next(test_seq, model, vocab, inv_vocab, kg)
    
    print("\nTop 3 Predictions:")
    for i, p in enumerate(predictions):
        print(f"{i+1}. {p['tech_id']} ({p['name']}) - Prob: {p['probability']:.4f} - Phases: {p['phases']}")
