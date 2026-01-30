import json
import random
from collections import defaultdict

def generate_synthetic_sequences(base_sequences_file, num_sequences=1000):
    with open(base_sequences_file, 'r') as f:
        base_sequences = json.load(f)
    
    # Extract all unique techniques
    all_techs = set()
    for seq in base_sequences.values():
        all_techs.update(seq)
    all_techs = list(all_techs)
    
    # Load technique metadata to know their phases
    with open('enterprise-attack.json', 'r') as f:
        data = json.load(f)
    
    tech_to_phases = {}
    phase_to_techs = defaultdict(list)
    for obj in data['objects']:
        if obj['type'] == 'attack-pattern':
            ext_id = ""
            for ext in obj.get('external_references', []):
                if ext.get('source_name') == 'mitre-attack':
                    ext_id = ext.get('external_id')
            if ext_id:
                phases = [p['phase_name'] for p in obj.get('kill_chain_phases', [])]
                tech_to_phases[ext_id] = phases
                for p in phases:
                    phase_to_techs[p].append(ext_id)

    phase_order = [
        'reconnaissance', 'resource-development', 'initial-access', 
        'execution', 'persistence', 'privilege-escalation', 
        'defense-evasion', 'credential-access', 'discovery', 
        'lateral-movement', 'collection', 'command-and-control', 
        'exfiltration', 'impact'
    ]

    synthetic_data = []
    
    # 1. Add real sequences
    for seq in base_sequences.values():
        if len(seq) >= 3:
            synthetic_data.append(seq)

    # 2. Generate synthetic sequences following phase order
    for _ in range(num_sequences):
        seq_len = random.randint(5, 15)
        sequence = []
        
        # Start with initial phases
        current_phase_idx = random.randint(0, 3)
        
        while len(sequence) < seq_len and current_phase_idx < len(phase_order):
            phase = phase_order[current_phase_idx]
            possible_techs = phase_to_techs.get(phase, [])
            if possible_techs:
                # Pick 1-2 techs from this phase
                num_techs = random.randint(1, 2)
                for _ in range(num_techs):
                    if len(sequence) < seq_len:
                        tech = random.choice(possible_techs)
                        if tech not in sequence:
                            sequence.append(tech)
            
            # Move forward in phases
            current_phase_idx += random.randint(1, 3)
            
        if len(sequence) >= 3:
            synthetic_data.append(sequence)

    return synthetic_data

if __name__ == "__main__":
    synthetic_sequences = generate_synthetic_sequences('sequences.json')
    with open('all_sequences.json', 'w') as f:
        json.dump(synthetic_sequences, f, indent=2)
    print(f"Total sequences generated: {len(synthetic_sequences)}")
