from shapely.geometry import Polygon
from shapely.affinity import rotate, translate
from torch.utils.data import TensorDataset, DataLoader
import torch
import torch.nn as nn
import os
import numpy as np

install_dir = os.path.dirname(os.path.realpath(__file__))


def unit_square():
    return Polygon([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)])


def transformed_square(center, theta):
    poly = unit_square()
    poly = rotate(poly, theta, origin=(0, 0), use_radians=True)
    poly = translate(poly, xoff=center[0], yoff=center[1])
    return poly


def intersection_area(dx, dy, theta2):
    square_a = transformed_square((0, 0), 0)
    square_b = transformed_square((dx, dy), theta2)
    return square_a.intersection(square_b).area


def generate_dataset(n):
    dxs = np.random.normal(0, 0.5, n)
    dys = np.random.normal(0, 0.5, n)
    t2 = np.random.uniform(0, 2*np.pi, n)

    r = np.sqrt(dxs*dxs + dys*dys)

    x = np.stack([dxs,
                  dys,
                  r,
                  np.sin(t2),
                  np.cos(t2)], axis=1)

    y = np.array([intersection_area(dx, dy, th2)
                  for dx, dy, th2
                  in zip(dxs, dys, t2)], dtype=np.float32).reshape(-1, 1)

    return x, y


def train_nn(model, device="cpu"):

    print('Training square intersection model...')
    # data
    x, y = generate_dataset(1_000_000)
    # Shuffle indices
    perm = np.random.permutation(len(x))

    # 90% train, 10% validation
    split = int(0.9 * len(x))
    train_idx = perm[:split]
    val_idx = perm[split:]

    x_train = torch.tensor(x[train_idx], dtype=torch.float32, device=device)
    y_train = torch.tensor(y[train_idx], dtype=torch.float32, device=device)

    x_val = torch.tensor(x[val_idx], dtype=torch.float32, device=device)
    y_val = torch.tensor(y[val_idx], dtype=torch.float32, device=device)

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=512,
        shuffle=True)

    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=512,
        shuffle=False)

    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(50):

        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            pred = model(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb)
                loss = loss_fn(pred, yb)
                val_loss += loss.item() * xb.size(0)
        val_loss /= len(val_loader.dataset)

        print(f"Epoch {epoch+1:2d}: train={train_loss:.6f}  "
              f"val={val_loss:.6f}")

    torch.save(model.state_dict(), install_dir + "/square_intersection_nn.pth")

    model.eval()
    pred = model(x_val).cpu().detach().numpy().flatten()
    true = y_val.cpu().numpy().flatten()
    err = pred - true
    print(f"Validation |error|: mean {np.mean(np.abs(err)):.2e}, "
          f"99th percentile {np.percentile(np.abs(err), 99):.2e}, "
          f"max {np.max(np.abs(err)):.2e}")

    return model
