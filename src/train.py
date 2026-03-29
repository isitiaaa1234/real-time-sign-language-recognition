import torch
from torch.utils.data import DataLoader
from dataset import SignDataset
from model import SignModel

# Load dataset
dataset = SignDataset("data/processed/data.npz")

# IMPORTANT: get correct number of classes
num_classes = dataset.num_classes

loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Model
model = SignModel(num_classes=num_classes).to(device)

# Training setup
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()

# Training loop
EPOCHS = 15

for epoch in range(EPOCHS):
    total_loss = 0

    for X, y in loader:
        X, y = X.to(device), y.to(device)

        outputs = model(X)
        loss = criterion(outputs, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# Save model
torch.save(model.state_dict(), "models/best_model.pth")

print("Model saved!")