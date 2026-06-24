import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.colors import ListedColormap
import warnings
warnings.filterwarnings('ignore')

def compute_all_curves(gamma, tau, omega_max=20):
    tau1 = tau - 1.0
    if tau1 <= 0:
        return np.array([]), np.array([])
    omega = np.linspace(0.01, omega_max, 5000)
    denom = np.sin(tau1 * omega)
    mask = np.abs(denom) > 1e-8
    o = omega[mask]
    d = denom[mask]
    b1 = (-gamma * np.sin(tau * o) - o * np.cos(tau * o)) / d
    b2 = (gamma * np.sin(o) + o * np.cos(o)) / d
    pos = (b1 > 0) & (b2 > 0) & (b1 < 30) & (b2 < 30)
    return b1[pos], b2[pos]

def compute_point_from_omega(gamma, tau, omega):
    tau1 = tau - 1.0
    denom = np.sin(tau1 * omega)
    if abs(denom) < 1e-8:
        return None, None
    b1 = (-gamma * np.sin(tau * omega) - omega * np.cos(tau * omega)) / denom
    b2 = (gamma * np.sin(omega) + omega * np.cos(omega)) / denom
    if b1 > 0 and b2 > 0:
        return b1, b2
    else:
        return None, None

def number_of_unstable_roots(gamma, tau, b1, b2, R=30, Xmax=10, N=2000):
    def char_eq(lambda_):
        return lambda_ + gamma + b1 * np.exp(-lambda_) + b2 * np.exp(-tau * lambda_)

    side1 = np.linspace(0, Xmax, N // 4) + 1j * (-R)
    side2 = Xmax + 1j * np.linspace(-R, R, N // 4)
    side3 = np.linspace(Xmax, 0, N // 4) + 1j * R
    side4 = 1j * np.linspace(R, -R, N // 4)
    z = np.concatenate([side1, side2, side3, side4, [side1[0]]])

    f = char_eq(z)
    arg_change = 0.0
    for i in range(len(z) - 1):
        delta = np.angle(f[i + 1]) - np.angle(f[i])
        if delta > np.pi:
            delta -= 2 * np.pi
        elif delta < -np.pi:
            delta += 2 * np.pi
        arg_change += delta

    return int(round(arg_change / (2 * np.pi)))

def compute_zone_map(gamma, tau, b1_lim=(0, 15), b2_lim=(0, 15), res=50):
    b1_vals = np.linspace(b1_lim[0], b1_lim[1], res)
    b2_vals = np.linspace(b2_lim[0], b2_lim[1], res)
    j_map = np.zeros((res, res))
    print(f"Вычисление карты зон {res}x{res} ...")
    for i, b1 in enumerate(b1_vals):
        for j, b2 in enumerate(b2_vals):
            j_map[i, j] = number_of_unstable_roots(gamma, tau, b1, b2)
        if (i+1) % 10 == 0:
            print(f"  прогресс: {i+1}/{res}")
    return b1_vals, b2_vals, j_map.T

gamma0, tau0 = 3.0, 5.0
b1_pt0, b2_pt0 = 1.447, 2.642
omega0 = 1.85

fig, ax = plt.subplots(figsize=(11, 8))
plt.subplots_adjust(left=0.08, bottom=0.45, right=0.82, top=0.92)

ax_gamma = plt.axes([0.10, 0.38, 0.75, 0.04])
ax_tau   = plt.axes([0.10, 0.33, 0.75, 0.04])
ax_omega = plt.axes([0.10, 0.28, 0.75, 0.04])
ax_b1    = plt.axes([0.10, 0.23, 0.75, 0.04])
ax_b2    = plt.axes([0.10, 0.18, 0.75, 0.04])
ax_btn_show = plt.axes([0.12, 0.06, 0.18, 0.06])
ax_btn_clear= plt.axes([0.40, 0.06, 0.18, 0.06])
ax_btn_find = plt.axes([0.68, 0.06, 0.18, 0.06])

s_gamma = Slider(ax_gamma, 'γ', 0.5, 10.0, valinit=gamma0, valstep=0.1)
s_tau   = Slider(ax_tau,   'τ', 2.1, 10.0, valinit=tau0, valstep=0.1)
s_omega = Slider(ax_omega, 'ω', 0.1, 15.0, valinit=omega0, valstep=0.05)
s_b1    = Slider(ax_b1,    'b₁ (ручн.)', 0.0, 15.0, valinit=b1_pt0, valstep=0.01)
s_b2    = Slider(ax_b2,    'b₂ (ручн.)', 0.0, 15.0, valinit=b2_pt0, valstep=0.01)

btn_show = Button(ax_btn_show, 'Показать зоны')
btn_clear= Button(ax_btn_clear, 'Сбросить зоны')
btn_find = Button(ax_btn_find, 'Найти зоны')

colorbar = None
text_artist = None

def update_plot(show_zones=False):
    global colorbar, text_artist
    gamma, tau = s_gamma.val, s_tau.val
    omega = s_omega.val
    b1_pt, b2_pt = s_b1.val, s_b2.val

    ax.clear()
    if colorbar is not None:
        colorbar.remove()
        colorbar = None

    b1_c, b2_c = compute_all_curves(gamma, tau, omega_max=25)
    if len(b1_c):
        ax.plot(b1_c, b2_c, 'b-', lw=1.0, alpha=0.7, label='границы')

    if show_zones:
        b1_vals, b2_vals, j_map = compute_zone_map(gamma, tau, (0, 15), (0, 15), res=50)
        max_j = int(np.max(j_map))
        base_cmap = plt.cm.get_cmap('tab20', max_j+1)
        colors = [base_cmap(i) for i in range(max_j+1)]
        if max_j >= 0:
            colors[0] = (0.17, 0.63, 0.17, 1.0)
        if max_j >= 1:
            colors[1] = (0.84, 0.15, 0.16, 1.0)
        custom_cmap = ListedColormap(colors)

        levels = np.arange(0, max_j+2) - 0.5
        cont = ax.contourf(b1_vals, b2_vals, j_map, levels=levels, cmap=custom_cmap, alpha=0.6)
        colorbar = fig.colorbar(cont, ax=ax, ticks=np.arange(max_j+1), shrink=0.95, pad=0.05, fraction=0.08)
        colorbar.set_label('$D_j$ (число корней с Re>0)', fontsize=12)
        ax.clabel(cont, inline=True, fontsize=9, fmt='D%d')

    j_man = number_of_unstable_roots(gamma, tau, b1_pt, b2_pt)
    ax.plot(b1_pt, b2_pt, 'ro', ms=8, label=f'ручн. ({b1_pt:.2f}, {b2_pt:.2f}) j={j_man}')
    ax.annotate(f'({b1_pt:.2f}, {b2_pt:.2f}) j={j_man}',
                xy=(b1_pt, b2_pt), xytext=(8,8), textcoords='offset points',
                fontsize=9, color='red', bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))

    b1_om, b2_om = compute_point_from_omega(gamma, tau, omega)
    if b1_om is not None:
        j_om = number_of_unstable_roots(gamma, tau, b1_om, b2_om)
        ax.plot(b1_om, b2_om, 'go', ms=8, label=f'ω={omega:.2f} → ({b1_om:.2f}, {b2_om:.2f}) j={j_om}')
        ax.annotate(f'({b1_om:.2f}, {b2_om:.2f}) j={j_om}',
                    xy=(b1_om, b2_om), xytext=(8,-12), textcoords='offset points',
                    fontsize=9, color='green', bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))
        text_omega = f', ω-точка: j={j_om}'
    else:
        text_omega = ' (ω в разрыве)'

    ax.set_title(f'γ={gamma:.2f}, τ={tau:.2f} → ручн. точка: j={j_man}' + text_omega, fontsize=14)
    ax.set_xlim(0, 15); ax.set_ylim(0, 15)
    ax.set_xlabel('$b_1$', fontsize=12); ax.set_ylabel('$b_2$', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)

    if text_artist is not None:
        pass
    fig.canvas.draw_idle()

def on_show(event):
    update_plot(show_zones=True)

def on_clear(event):
    update_plot(show_zones=False)

def on_find(event):
    global text_artist
    results = []
    for gamma in np.arange(0.5, 6.5, 0.5):
        for tau in np.arange(3.0, 15.5, 0.5):
            _, _, j_map = compute_zone_map(gamma, tau, (0,15), (0,15), res=20)
            max_j = int(np.max(j_map))
            if max_j > 0:
                results.append((gamma, tau, max_j))
    if results:
        text_str = "Найдены зоны:\n" + "\n".join([f"γ={g:.1f}, τ={t:.1f} -> D{j}" for g,t,j in results])
    else:
        text_str = "Зон не найдено."
    if text_artist is not None:
        text_artist.remove()
    text_artist = ax.text(0.02, 0.98, text_str, transform=ax.transAxes,
                          fontsize=9, verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    fig.canvas.draw_idle()

s_gamma.on_changed(lambda v: update_plot(False))
s_tau.on_changed(lambda v: update_plot(False))
s_omega.on_changed(lambda v: update_plot(False))
s_b1.on_changed(lambda v: update_plot(False))
s_b2.on_changed(lambda v: update_plot(False))
btn_show.on_clicked(on_show)
btn_clear.on_clicked(on_clear)
btn_find.on_clicked(on_find)

update_plot(False)
plt.show()
