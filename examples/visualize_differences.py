import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA


def create_rotated_vehicle(angle_deg):
    points = []
    for x in np.linspace(-2, 2, 30):
        for y in np.linspace(-1, 1, 15):
            points += [[x, y, 0.0], [x, y, 1.5]]
    pts = np.asarray(points)
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return pts @ rot.T


def draw_hull(ax, points):
    hull = ConvexHull(points)
    hp = points[hull.vertices]
    hp = np.vstack([hp, hp[0]])
    ax.plot(hp[:, 0], hp[:, 1], "r-")
    return hull.volume


angle = 45
vehicle = create_rotated_vehicle(angle)
pca = PCA(n_components=1).fit(vehicle[:, :2])
pca_projection = np.column_stack([vehicle[:, :2] @ pca.components_[0], vehicle[:, 2]])

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
axes[0].scatter(vehicle[:, 0], vehicle[:, 1], s=1)
axes[0].set_title("XY")

for ax, title, projection in [
    (axes[1], "XZ", vehicle[:, [0, 2]]),
    (axes[2], "YZ", vehicle[:, [1, 2]]),
    (axes[3], "PCA-Z", pca_projection),
]:
    ax.scatter(projection[:, 0], projection[:, 1], s=1)
    area = draw_hull(ax, projection)
    ax.set_title(f"{title}, hull={area:.2f}")
    ax.set_aspect("equal")

plt.suptitle(f"Vertical projection comparison ({angle} deg)")
plt.tight_layout()
plt.show()
