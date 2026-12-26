import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, cohen_kappa_score
from sklearn.metrics import classification_report, confusion_matrix

class SleepContextDataset(Dataset):
    def __init__(self, X, y, has_prev, has_next):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.has_prev = has_prev
        self.has_next = has_next

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        current = self.X[idx]

        if self.has_prev[idx]:
            prev = self.X[idx - 1]
        else:
            prev = torch.zeros_like(current)

        if self.has_next[idx]:
            nxt = self.X[idx + 1]
        else:
            nxt = torch.zeros_like(current)

        x = torch.cat([prev, current, nxt], dim=0)
        return x, self.y[idx]


class RawCNN(nn.Module):
    def __init__(self, n_classes=5, in_channels=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=50, stride=6), # 0.5 s kernel
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=8),
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4),
        )
        self.time_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(32, n_classes)

    def forward(self, x):                   # x: (batch, 1, 3000)
        x = self.features(x)                # (batch, 32, 15)
        x = self.time_pool(x)               # (batch, 32, 1)
        x = x.flatten(1)                    # (batch, 32)
        return self.classifier(x)           # (batch, 5) logits

class ContextCNN(nn.Module):
    def __init__(self, n_classes=5, n_windows=3):
        super().__init__()
        self.n_windows = n_windows
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=50, stride=6),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=8),
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(32 * n_windows, n_classes)

    def forward(self, x):
        batch_size = x.shape[0]
        x = x.reshape(batch_size * self.n_windows, 1, 3000)
        x = self.encoder(x)
        x = x.reshape(batch_size, self.n_windows * 32)
        return self.classifier(x)

script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "data")

X = np.load(os.path.join(data_dir, "X_subjnorm.npy"))
y = np.load(os.path.join(data_dir, "y.npy"))
onsets = np.load(os.path.join(data_dir, "onsets.npy"))
subjects = np.load(os.path.join(data_dir, "subjects.npy"))

print(X.shape, y.shape, onsets.shape, subjects.shape)

n = len(y)
has_prev = np.zeros(n, dtype=bool)
has_next = np.zeros(n, dtype=bool)

for i in range(n):
    if i > 0 and subjects[i - 1] == subjects[i] and onsets[i] - onsets[i - 1] == 3000:
        has_prev[i] = True
    if i < n - 1 and subjects[i + 1] == subjects[i] and onsets[i + 1] - onsets[i] == 3000:
        has_next[i] = True
print(has_prev.sum(), has_next.sum(), n)

rng = np.random.default_rng(seed=123)

unique_subjects = np.unique(subjects)
shuffled = rng.permutation(unique_subjects)

train_subjects = set(shuffled[:20].tolist())
val_subjects = set(shuffled[20:25].tolist())
test_subjects = set(shuffled[25:].tolist())

train_idx = []
val_idx = []
test_idx = []

for i in range(len(subjects)):
    if subjects[i] in train_subjects:
        train_idx.append(i)
    elif subjects[i] in val_subjects:
        val_idx.append(i)
    else:
        test_idx.append(i)

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]
has_prev_train, has_next_train = has_prev[train_idx], has_next[train_idx]
has_prev_val, has_next_val = has_prev[val_idx], has_next[val_idx]
has_prev_test, has_next_test = has_prev[test_idx], has_next[test_idx]

print("train:", sorted(train_subjects))
print("val:", sorted(val_subjects))
print("test:", sorted(test_subjects))
print(X_train.shape, X_val.shape, X_test.shape)
print(np.bincount(y_train), np.bincount(y_val), np.bincount(y_test))

train_dataset = SleepContextDataset(X_train, y_train, has_prev_train, has_next_train)
val_dataset = SleepContextDataset(X_val, y_val, has_prev_val, has_next_val)
test_dataset = SleepContextDataset(X_test, y_test, has_prev_test, has_next_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size = 256, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

x_batch, y_batch = next(iter(train_loader))
print(x_batch.shape, y_batch.shape, x_batch.dtype, y_batch.dtype)
print(len(train_dataset), len(val_dataset), len(test_dataset))

torch.manual_seed(123)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = ContextCNN().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

x_batch, y_batch = next(iter(train_loader))
x_batch, y_batch = x_batch.to(device), y_batch.to(device)

def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total_loss = 0.0
    total_count = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        total_count += len(y)

    return total_loss / total_count

def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    total_count = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = loss_fn(logits, y)
            total_loss += loss.item() * len(y)
            total_count += len(y)

            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())

    avg_loss = total_loss / total_count
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    kappa = cohen_kappa_score(all_labels, all_preds)

    return avg_loss, macro_f1, kappa, all_labels, all_preds

n_train_epochs = 20
best_f1 = 0.0
model_path = os.path.join(script_dir, "best_model_context.pt")

TRAIN = True

if TRAIN:
    for epoch in range(n_train_epochs):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_f1, val_kappa, _, _= evaluate(model, val_loader, loss_fn)

        print(f"Epoch {epoch + 1:2d} | train loss {train_loss:.3f} | "
            f"val loss {val_loss:.3f} | val F1 {val_f1:.3f} | kappa {val_kappa:.3f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), model_path)

model.load_state_dict(torch.load(model_path))
_, _, _, all_labels, all_preds = evaluate(model, val_loader, loss_fn)
print(classification_report(all_labels, all_preds,
                            target_names=["W", "N1", "N2", "N3", "REM"]))
print(confusion_matrix(all_labels, all_preds))