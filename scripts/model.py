import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import numpy as np

class ATTACKDataset(Dataset):
    def __init__(self, sequences, vocab, max_len=20):
        self.sequences = sequences
        self.vocab = vocab
        self.max_len = max_len
        self.data = []
        
        for seq in sequences:
            # Create sliding windows
            for i in range(1, len(seq)):
                input_seq = seq[:i]
                target = seq[i]
                self.data.append((input_seq, target))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        input_seq, target = self.data[idx]
        
        # Padding
        input_ids = [self.vocab.get(t, self.vocab['<UNK>']) for t in input_seq]
        if len(input_ids) > self.max_len:
            input_ids = input_ids[-self.max_len:]
        else:
            input_ids = [self.vocab['<PAD>']] * (self.max_len - len(input_ids)) + input_ids
            
        return torch.tensor(input_ids), torch.tensor(self.vocab.get(target, self.vocab['<UNK>']))

class TransformerPredictor(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=8, num_layers=3, dim_feedforward=512, max_len=20):
        super(TransformerPredictor, self).__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = nn.Parameter(torch.zeros(1, max_len, d_model))
        
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        self.decoder = nn.Linear(d_model, vocab_size)
        
    def forward(self, x):
        # x shape: (batch, seq_len)
        x = self.embedding(x) + self.pos_encoder
        x = self.transformer_encoder(x)
        # Take the last token's output
        x = x[:, -1, :]
        return self.decoder(x)

def train_model():
    with open('all_sequences.json', 'r') as f:
        sequences = json.load(f)
    
    # Build vocab
    all_techs = sorted(list(set([t for seq in sequences for t in seq])))
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for i, t in enumerate(all_techs):
        vocab[t] = i + 2
    inv_vocab = {v: k for k, v in vocab.items()}
    
    # Split data
    np.random.shuffle(sequences)
    train_size = int(0.8 * len(sequences))
    train_seqs = sequences[:train_size]
    test_seqs = sequences[train_size:]
    
    train_dataset = ATTACKDataset(train_seqs, vocab)
    test_dataset = ATTACKDataset(test_seqs, vocab)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TransformerPredictor(len(vocab)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    epochs = 20
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

    # Evaluation
    model.eval()
    top1 = 0
    top3 = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            
            # Top-1
            _, predicted = torch.max(outputs, 1)
            top1 += (predicted == targets).sum().item()
            
            # Top-3
            _, top3_idx = outputs.topk(3, 1)
            for i in range(targets.size(0)):
                if targets[i] in top3_idx[i]:
                    top3 += 1
            
            total += targets.size(0)
            
    print(f"Top-1 Accuracy: {top1/total:.4f}")
    print(f"Top-3 Accuracy: {top3/total:.4f}")
    
    # Save model and vocab
    torch.save(model.state_dict(), 'attack_transformer.pth')
    with open('vocab.json', 'w') as f:
        json.dump(vocab, f)

if __name__ == "__main__":
    train_model()
