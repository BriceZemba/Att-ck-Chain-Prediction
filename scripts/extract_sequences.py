import json
from collections import defaultdict

def extract_sequences(stix_file):
    with open(stix_file, 'r') as f:
        data = json.load(f)

    objects = data.get('objects', [])
    
    # Maps
    techniques = {} # id -> name/id
    intrusion_sets = {} # id -> name
    relationships = []
    
    for obj in objects:
        if obj['type'] == 'attack-pattern':
            external_id = ""
            for ext in obj.get('external_references', []):
                if ext.get('source_name') == 'mitre-attack':
                    external_id = ext.get('external_id')
            techniques[obj['id']] = {
                'name': obj['name'],
                'external_id': external_id,
                'kill_chain_phases': [p['phase_name'] for p in obj.get('kill_chain_phases', [])]
            }
        elif obj['type'] == 'intrusion-set':
            intrusion_sets[obj['id']] = obj['name']
        elif obj['type'] == 'relationship' and obj['relationship_type'] == 'uses':
            relationships.append(obj)

    # Group techniques by intrusion set
    group_sequences = defaultdict(list)
    for rel in relationships:
        source = rel['source_ref']
        target = rel['target_ref']
        if source in intrusion_sets and target in techniques:
            group_sequences[intrusion_sets[source]].append(techniques[target])

    # Order techniques by kill chain phase (as a proxy for sequence)
    # Note: STIX doesn't give exact order, but kill_chain_phases provide a rough timeline
    phase_order = {
        'reconnaissance': 1,
        'resource-development': 2,
        'initial-access': 3,
        'execution': 4,
        'persistence': 5,
        'privilege-escalation': 6,
        'defense-evasion': 7,
        'credential-access': 8,
        'discovery': 9,
        'lateral-movement': 10,
        'collection': 11,
        'command-and-control': 12,
        'exfiltration': 13,
        'impact': 14
    }

    final_sequences = {}
    for group, techs in group_sequences.items():
        # Sort by first phase found in phase_order
        sorted_techs = sorted(techs, key=lambda x: min([phase_order.get(p, 99) for p in x['kill_chain_phases']]) if x['kill_chain_phases'] else 99)
        final_sequences[group] = [t['external_id'] for t in sorted_techs if t['external_id']]

    return final_sequences

if __name__ == "__main__":
    sequences = extract_sequences('enterprise-attack.json')
    with open('sequences.json', 'w') as f:
        json.dump(sequences, f, indent=2)
    print(f"Extracted sequences for {len(sequences)} groups.")
    
    # Show example
    first_group = list(sequences.keys())[0]
    print(f"Example sequence ({first_group}): {sequences[first_group][:5]}...")
