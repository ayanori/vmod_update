import copy

import corner
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

from vmod import util
from vmod.data import Insar
from vmod.inverse import Inverse
from vmod.source import Okada


def get_map(xs):
    kde = gaussian_kde(xs)
    x = np.linspace(np.min(xs), np.max(xs), 1000)
    pdf = kde(x)
    map_value = x[np.argmax(pdf)]
    return map_value


def solve_param_through_origin(inv, xmap, obs, idx=3, p1=1.0, bounds=(-1e9, 1e9)):
    if p1 == 0:
        raise ValueError("p1 can not be 0")

    y = obs.get_data()

    xm = copy.deepcopy(xmap)
    xm[idx] = p1
    y1 = inv.forward(xm)

    b = y1 / p1
    den = float(np.dot(b, b))
    if den == 0.0:
        raise ValueError("b·b=0：parameter is 0 or has no influence")

    p_star = float(np.dot(b, y)) / den

    if bounds is not None:
        lo, hi = bounds
        p_star = min(max(p_star, lo), hi)

    y_pred = b * p_star
    res_min = float(np.sum((y - y_pred) ** 2))
    return p_star, res_min, y_pred, b


def main():
    csvfile_ref = 'tanaga_saocom_deramp_decoast_ref_2.csv'
    obs = Insar()
    obs.importcsv(csvfile_ref, ori=[-178.146, 51.885])

    plt.figure(figsize=(6, 4))
    plt.scatter(obs.xs / 1e3, obs.ys / 1e3, c=obs.get_data(), cmap='jet', vmin=-0.25, vmax=0.25)
    plt.axis('equal')
    plt.xlabel('X(km)')
    plt.ylabel('Y(km)')
    plt.colorbar(label='LOS velocity (m/yr)')

    ok = Okada(obs)
    ok.set_type('slip')
    ok.set_x0([2500, -5000, 2000, 2000, 500, 10, 135, 89, 15])
    ok.set_bounds(
        low_bounds=[-5e3, -1e4, 1e2, 0, 0, -1e2, 0, 0, 0],
        high_bounds=[1e4, 0, 10e3, 1.5e4, 5e3, 1e2, 180, 90, 90],
    )

    inv = Inverse(obs)
    inv.register_source(ok)

    # steps, burn-in, thin
    # inv.set_numsteps(10010000,10000,1000)

    data = inv.mcmc_em('tanaga_slip_3')

    plt.rcParams.update({'font.size': 12})
    corner.corner(
        data.T,
        quantiles=[0.05, 0.5, 0.95],
        max_n_ticks=2,
        labelpad=0.3,
        show_titles=True,
        label_kwargs={"fontsize": 12},
        title_kwargs={"fontsize": 12},
    )

    xmap = [get_map(d) for d in data]
    p_star, res_min, y_fit, b = solve_param_through_origin(inv, xmap, obs, idx=5)
    xmap[5] = p_star
    print(p_star)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)

    axes[0].scatter(obs.xs / 1e3, obs.ys / 1e3, c=obs.get_data(), cmap='jet', vmin=-0.1, vmax=0.1)
    axes[1].scatter(obs.xs / 1e3, obs.ys / 1e3, c=inv.forward(xmap), cmap='jet', vmin=-0.1, vmax=0.1)
    sc1 = axes[2].scatter(
        obs.xs / 1e3,
        obs.ys / 1e3,
        c=obs.get_data() - inv.forward(xmap),
        cmap='jet',
        vmin=-0.1,
        vmax=0.1,
    )

    for ax in axes:
        ax.set_aspect('equal')
        ax.set_xlabel('X(km)')
        ax.set_ylabel('Y(km)')

    fig.colorbar(sc1, ax=axes, location='right', fraction=0.04, pad=0.02, label='LOS velocity (m/yr)')
    plt.show()


if __name__ == '__main__':
    main()
