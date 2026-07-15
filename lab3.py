import matplotlib

matplotlib.use('TkAgg')  

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import os
import time


FILE_PATH ="C:\Users\Stefi\Desktop\anul 4 Stefi\lab Invatare Automata\lab2\puncte.txt"
GRID_H = 10
GRID_W = 10
MAX_EPOCHS = 200


class SOM:
    def __init__(self, height, width, data_min, data_max):
        self.height = height
        self.width = width

        # Initializare Grid
        x = np.linspace(data_min[0], data_max[0], width)
        y = np.linspace(data_min[1], data_max[1], height)
        xv, yv = np.meshgrid(x, y)

        self.weights = np.zeros((height, width, 2))
        self.weights[:, :, 0] = xv
        self.weights[:, :, 1] = yv

    def get_winner(self, sample):
        delta = self.weights - sample
        dist_sq = np.sum(delta ** 2, axis=2)
        return np.unravel_index(np.argmin(dist_sq), (self.height, self.width))

    def update_weights_optimized(self, sample, winner, alpha, radius):
        w_row, w_col = winner
        rad_int = int(np.floor(radius))

        r_start = max(0, w_row - rad_int)
        r_end = min(self.height, w_row + rad_int + 1)
        c_start = max(0, w_col - rad_int)
        c_end = min(self.width, w_col + rad_int + 1)

        
        neighbors_view = self.weights[r_start:r_end, c_start:c_end]

        neighbors_view += alpha * (sample - neighbors_view)


def read_data(path):
    if not os.path.exists(path):
        print("Fisierul nu exista.")
        return None
    points = []
    try:
        with open(path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 2:
                    try:
                        points.append([float(parts[0]), float(parts[1])])
                    except ValueError:
                        continue
    except:
        return None
    return np.array(points)


def main():

    print("Se citesc datele")
    data = read_data(FILE_PATH)
    if data is None or len(data) == 0:
        print("Nu s-au putut citi datele")
        return

    d_min, d_max = data.min(axis=0), data.max(axis=0)
    print(f"Date incarcate: {len(data)} puncte")

    print("Start calcul")
    start_time = time.time()

    som = SOM(GRID_H, GRID_W, d_min, d_max)
    history = []
    history.append(np.copy(som.weights))  

    indices = np.arange(len(data))

    for epoch in range(1, MAX_EPOCHS + 1):
        if epoch % 10 == 0:
            print(f"Se calculeaza epoca {epoch}/{MAX_EPOCHS}...")

        alpha = 0.7 * np.exp(-epoch / MAX_EPOCHS)
        radius = 6.1 * np.exp(-epoch / MAX_EPOCHS)

        np.random.shuffle(indices)

        for i in indices:
            sample = data[i]
            winner = som.get_winner(sample)
            som.update_weights_optimized(sample, winner, alpha, radius)

        history.append(np.copy(som.weights))

    fig, ax = plt.subplots(figsize=(10, 8))
    plt.subplots_adjust(bottom=0.25)

    ax.scatter(data[:, 0], data[:, 1], c='black', s=10, alpha=0.3, label='Date')

    init_w = history[0]
    wx, wy = init_w[:, :, 0], init_w[:, :, 1]

    scat = ax.scatter(wx.flatten(), wy.flatten(), c='dodgerblue', s=50, edgecolors='black', zorder=10)

    lines_h = [ax.plot(wx[i, :], wy[i, :], 'k-', alpha=0.6)[0] for i in range(GRID_H)]
    lines_v = [ax.plot(wx[:, j], wy[:, j], 'k-', alpha=0.6)[0] for j in range(GRID_W)]

    ax.set_xlim(d_min[0] - 1, d_max[0] + 1)
    ax.set_ylim(d_min[1] - 1, d_max[1] + 1)
    title = ax.set_title("Epoca: 0 (Initializare)")

    ax_slider = plt.axes([0.15, 0.1, 0.7, 0.03], facecolor='lightgray')
    slider = Slider(ax_slider, 'Epoca ', 0, MAX_EPOCHS, valinit=0, valstep=1)

    def update(val):
        idx = int(slider.val)
        w = history[idx]
        wx, wy = w[:, :, 0], w[:, :, 1]

        scat.set_offsets(w.reshape(-1, 2))

        for i in range(GRID_H): lines_h[i].set_data(wx[i, :], wy[i, :])
        for j in range(GRID_W): lines_v[j].set_data(wx[:, j], wy[:, j])

        title.set_text(f"Epoca: {idx}")
        fig.canvas.draw_idle()

    slider.on_changed(update)
    plt.show()


if __name__ == "__main__":
    main()