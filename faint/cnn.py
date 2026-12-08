import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------
# StampCNN Class
# ------------------------------
class StampCNN(nn.Module):
    """
        stamps: three blocks of (3x3 convolution, ReLU, 2x2 max-pooling), so that later layers see
        larger patches of the sky; an average over the whole feature map; then a dense layer.
        Attributes:
            features (Sequential): Three convolution blocks and a global average pool
            head (Sequential): Dropout and one dense layer that gives the logit
    """
    def __init__(self, p_drop=0.0, in_ch=2):
        """
            Initializes the StampCNN
            Arguments:
                p_drop (float): Dropout probability in front of the dense layer
                in_ch (int): Number of input channels (2, or 3 with the template channel)
        """
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),     # 63 -> 31
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),        # 31 -> 15
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())                              # global average pool
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(64, 1))

    def forward(self, x):
        """
            Computes the logit of every stamp
            Arguments:
                x (Tensor): Input of shape (batch, channels, height, width)
            Returns:
                Tensor: The logits, shape (batch,). A positive logit means flare, a negative logit no flare
        """
        return self.head(self.features(x)).squeeze(1)                           # logit (use sigmoid for p)

# ------------------------------
# Functions
# ------------------------------
def augment(x):
    """
        Applies a random rotation by 0/90/180/270 degrees and a random left-right flip, per minibatch
        Arguments:
            x (Tensor): Minibatch of shape (batch, channels, height, width)
        Returns:
            Tensor: The rotated and possibly flipped minibatch
    """
    # Random rotation by a multiple of 90 degrees
    x = torch.rot90(x, int(np.random.randint(4)), dims=(2, 3))

    # Random left-right flip
    return torch.flip(x, dims=(3,)) if np.random.rand() < 0.5 else x


def fit(model, X, Y, i_tr, i_va, epochs=150, lr=1e-3, weight_decay=0.0, aug=True, patience=15, batch=64, seed=1):
    """
        Trains a given neural network `model` on X[i_tr] with Adam + minibatches + early stopping
        on the validation loss over X[i_va], and leaves the best weights loaded. 
        Same structure as
        Arguments:
            model (nn.Module): The network, for example a StampCNN
            X (Tensor): All inputs, shape (N, channels, height, width)
            Y (Tensor): All labels, 1.0 for a flare and 0.0 for no flare, shape (N,)
            i_tr (ndarray): Indices of the training stamps
            i_va (ndarray): Indices of the validation stamps, used only for early stopping
            epochs (int): Largest number of epochs
            lr (float): Learning rate of Adam
            weight_decay (float): Weight decay (regularization) of Adam
            aug (bool): Whether to augment every minibatch (see augment)
            patience (int): Epochs without a better validation loss before training stops
            batch (int): Minibatch size
            seed (int): Seed of the torch and numpy random number generators
        Returns:
            tuple: (history, best_epoch) The training and validation loss of every epoch, shape
                   (epochs run, 2), and the epoch (counted from 0) with the lowest validation loss
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # adam optimizer with weight decay (regularization)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss, best_state, best_epoch, history = np.inf, None, 0, []
    for epoch in range(epochs):

        # Train on shuffled minibatches
        model.train()
        order = torch.randperm(len(i_tr))
        train_loss = 0.0
        for k in range(0, len(i_tr), batch):
            j = i_tr[order[k:k + batch].numpy()]

            # A minibatch of one stamp is skipped (the last one of an epoch can be that small)
            if len(j) < 2:
                continue

            # Augment BUG FIX, then take one optimizer step on the binary cross-entropy of the logits
            xb = augment(X[j]) if aug else X[j]
            loss = F.binary_cross_entropy_with_logits(model(xb), Y[j])
            opt.zero_grad(); loss.backward(); opt.step()
            train_loss += loss.item() * len(j)

        # Validation loss
        model.eval()
        with torch.no_grad():
            val_loss = F.binary_cross_entropy_with_logits(model(X[i_va]), Y[i_va]).item()

        history.append((train_loss / len(i_tr), val_loss))

        # early stopping
        if val_loss < best_loss:
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break

    # Leave the weights of the best epoch loaded
    model.load_state_dict(best_state)
    return np.array(history), best_epoch


def n_params(model):
    """
        Counts the parameters of a network.
        Arguments:
            model (nn.Module): The network
        Returns:
            int: The number of parameters
    """
    return sum(p.numel() for p in model.parameters())


def logits_of(model, x):
    """
        Gets the logits of a network in eval mode, without tracking gradients (as in lec14).
        Arguments:
            model (nn.Module): The network
            x (Tensor): Input of shape (batch, channels, height, width)
        Returns:
            Tensor: The logits, shape (batch,)
    """
    # eval mode turns dropout off
    model.eval()
    with torch.no_grad():
        return model(x)