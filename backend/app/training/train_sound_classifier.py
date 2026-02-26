import os
import json
import torch
import torchaudio
from torch import nn
from torch.utils.data import Dataset, DataLoader
from app.models.audio.features import wav_bytes_to_logmelspec

# ---------------------------
# CONFIG
# ---------------------------
ESC50_ROOT = "datasets/esc50"  # put your esc50 folder here
META_FILE = os.path.join(ESC50_ROOT, "meta", "esc50.csv")
AUDIO_DIR = os.path.join(ESC50_ROOT, "audio")

OUT_PATH = "./models/sound_event.pt"
BATCH_SIZE = 16
EPOCHS = 3
LR = 1e-3

# ---------------------------
# Dataset Loader
# ---------------------------
class ESC50Dataset(Dataset):
    def __init__(self, meta_file, audio_dir):
        import pandas as pd
        self.df = pd.read_csv(meta_file)
        self.audio_dir = audio_dir
        self.labels = sorted(self.df["category"].unique().tolist())
        self.label2id = {l:i for i,l in enumerate(self.labels)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fname = row["filename"]
        label = row["category"]
        wav_path = os.path.join(self.audio_dir, fname)

        waveform, sr = torchaudio.load(wav_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # resample
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)

        # mel
        mel = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_mels=64)(waveform)
        logmel = torch.log(mel + 1e-6)  # (1, 64, time)

        # normalize length
        if logmel.shape[-1] < 300:
            pad = 300 - logmel.shape[-1]
            logmel = torch.nn.functional.pad(logmel, (0, pad))
        else:
            logmel = logmel[..., :300]

        y = self.label2id[label]
        return logmel.squeeze(0), y  # (64, 300), label

# ---------------------------
# Simple CNN model
# ---------------------------
class SoundCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(32 * 16 * 75, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        # x: (B, 64, 300) -> (B,1,64,300)
        x = x.unsqueeze(1)
        return self.net(x)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = ESC50Dataset(META_FILE, AUDIO_DIR)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    model = SoundCNN(num_classes=len(ds.labels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    print("Training on:", device)
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{EPOCHS} loss={total_loss/len(dl):.4f}")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    torch.save({"model": model.cpu(), "labels": ds.labels}, OUT_PATH)
    print("Saved:", OUT_PATH)

if __name__ == "__main__":
    main()