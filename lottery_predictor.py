import torch
from torch import nn

# =====================================================
# Mega Sena Lottery Predictor
# Educational project using PyTorch
# =====================================================

# Training data
# X contains previous lottery draws and Y contains the
# expected outputs used during training.
X = torch.tensor([
    [5, 6, 17, 27, 57, 58],
    [4, 6, 26, 28, 32, 45],
    [11, 19, 33, 52, 55, 60],
    [9, 18, 26, 31, 53, 58],
    [27, 30, 35, 40, 44, 58],
    [2, 14, 21, 22, 34, 44],
    [5, 7, 17, 41, 42, 49],
    [2, 5, 27, 36, 40, 60],
    [3, 30, 33, 35, 45, 47],
    [4, 6, 8, 18, 21, 30]
], dtype=torch.float)

Y = torch.tensor([
    [5, 31, 32, 48, 54, 56],
    [5, 6, 17, 27, 57, 58],
    [4, 6, 26, 28, 32, 45],
    [11, 19, 33, 52, 55, 60],
    [9, 18, 26, 31, 53, 58],
    [27, 30, 35, 40, 44, 58],
    [2, 14, 21, 22, 34, 44],
    [5, 7, 17, 41, 42, 49],
    [2, 5, 27, 36, 40, 60],
    [3, 30, 33, 35, 45, 47]
], dtype=torch.float)

# Normalize values to the range [0, 1]
# Neural networks usually train better with normalized data.
X = X / 60.0
Y = Y / 60.0

# Neural Network Architecture
class LotteryPredictor(nn.Module):

    def __init__(self):
        super().__init__()

        self.layer1 = nn.Linear(6, 32)
        self.layer2 = nn.Linear(32, 32)
        self.layer3 = nn.Linear(32, 6)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        x = self.layer1(x)
        x = self.relu(x)

        x = self.layer2(x)
        x = self.relu(x)

        x = self.layer3(x)

        # Output values are limited between 0 and 1.
        x = self.sigmoid(x)

        return x


# Create the neural network model.
model = LotteryPredictor()

# Mean Squared Error is used because this is treated
# as a regression problem.
loss_function = nn.MSELoss()

# Adam optimizer updates the model weights during training.
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Training loop
epochs = 7500

for epoch in range(epochs):

    # Forward pass
    predictions = model(X)

    # Compute training error
    loss = loss_function(
        predictions,
        Y
    )

    # Backpropagation
    optimizer.zero_grad()
    loss.backward()

    # Update network weights
    optimizer.step()

    if epoch % 200 == 0:
        print(
            f"Epoch {epoch} | Loss {loss.item():.6f}"
        )

# Evaluation mode disables training-specific behavior.
model.eval()

with torch.inference_mode():

    # Example input for prediction
    test = torch.tensor([
        [1, 11, 24, 33, 35, 59]
    ], dtype=torch.float)

    # Normalize input using the same scale
    # applied during training.
    test = test / 60.0

    prediction = model(test)

    # Convert predictions back to the original range.
    prediction = prediction * 60

    prediction = torch.round(prediction)

    # Ensure all values remain between 1 and 60.
    prediction = torch.clamp(
        prediction,
        min=1,
        max=60
    )

    print("\nPredicted numbers:")
    print(prediction.int())