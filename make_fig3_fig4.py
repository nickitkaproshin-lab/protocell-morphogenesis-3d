import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# 1. ЧАСТЬ I (FIGURE 3): 2D IMEX-FFT СИМУЛЯЦИЯ СБОРКИ И ДЕЛЕНИЯ ОРГАНЕЛЛ
# ==============================================================================
N = 128                     # Сетка 128 x 128
L = 20.0                    # Размер области: 20 x 20 мкм (клетка радиуса R0 = 9 мкм)
dx = L / N
x = np.linspace(-L/2, L/2, N, endpoint=False)
X, Y = np.meshgrid(x, x)
R_grid = np.sqrt(X**2 + Y**2)
R_cell = 9.0                # Радиус оболочки клетки (мкм)

# Маска внутренней области клетки (плавная граница)
mask_cell = 0.5 * (1.0 - np.tanh((R_grid - R_cell) / 0.4))

# Волновые числа Фурье
kx = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
KX, KY = np.meshgrid(kx, kx)
K2 = KX**2 + KY**2
K4 = K2**2

# Параметры активного уравнения Кана-Хилларда (Блок 3)
M_mob = 0.8                 # Подвижность
kappa_ch = 0.12             # Градиентная энергия (поверхностное натяжение капли)
k_diss = 0.035              # Скорость АТФ-индуцированного распада внутри капли

# Начальное состояние: однородный пересыщенный раствор с тепловым шумом
rng = np.random.default_rng(42)
psi = (0.18 + 0.04 * rng.standard_normal((N, N))) * mask_cell

# Неявный оператор IMEX-FFT для жесткого бигармонического члена
dt = 0.015
denom_imex = 1.0 + dt * M_mob * kappa_ch * K4

snapshots = {}
save_steps = {0: 't = 0 min (Homogeneous)',
              350: 't = 4 min (Spinodal Nucleation)',
              1800: 't = 18 min (ATP-Driven Fission)'}

print("Запуск IMEX-FFT симуляции динамики органелл...")
for step in range(1801):
    if step in save_steps:
        snapshots[step] = psi.copy()

    # Химический потенциал Флори-Хаггинса / Ландау + АТФ-распад
    mu_chem = psi**3 - psi
    lap_mu = np.fft.ifft2(-K2 * np.fft.fft2(mu_chem)).real

    # Явная нелинейная часть + активный распад (вызывает деление крупных капель)
    rhs_explicit = M_mob * lap_mu - k_diss * np.maximum(psi, 0.0)
    psi_hat = np.fft.fft2(psi + dt * rhs_explicit) / denom_imex
    psi = np.fft.ifft2(psi_hat).real * mask_cell

# Расчет электростатического потенциала Доннана/Пуассона (Блок 2) для финального кадра
# Решаем (-nabla^2 + kappa_D^2) phi = rho_fix * psi в пространстве Фурье
kappa_D_eff = 1.2           # обратная длина экранирования (мкм^-1)
q_fix = -18.0               # отрицательный заряд РНК/белков внутри органелл (мВ * мкм^-2)
phi_hat = np.fft.fft2(q_fix * np.maximum(psi, 0.0)) / (K2 + kappa_D_eff**2)
phi_mV = np.fft.ifft2(phi_hat).real * mask_cell

# Построение Figure 3 (4 панели)
plt.rcParams.update({'font.size': 9.5, 'axes.linewidth': 1.0})
fig3, axes = plt.subplots(1, 4, figsize=(15.5, 3.9), dpi=300)

theta_circle = np.linspace(0, 2*np.pi, 200)
xc = R_cell * np.cos(theta_circle)
yc = R_cell * np.sin(theta_circle)

step_keys = [0, 350, 1800]
titles_3 = ['(a) t = 0 min: Supersaturated',
            '(b) t = 4 min: Nucleation',
            '(c) t = 18 min: Organelle Split']

for idx, (st, ttl) in enumerate(zip(step_keys, titles_3)):
    ax = axes[idx]
    im = ax.pcolormesh(X, Y, snapshots[st], cmap='viridis', vmin=-0.5, vmax=1.0, shading='auto')
    ax.plot(xc, yc, color='white', lw=1.5, ls='--')
    ax.set_title(ttl, fontweight='bold')
    ax.set_xlabel('x (μm)')
    if idx == 0:
        ax.set_ylabel('y (μm)')
    ax.set_aspect('equal')
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Order field ψ')

# Панель (d): Карта электростатического потенциала
ax_phi = axes[3]
im_phi = ax_phi.pcolormesh(X, Y, phi_mV, cmap='magma', shading='auto')
ax_phi.plot(xc, yc, color='cyan', lw=1.5, ls='--')
ax_phi.set_title('(d) Donnan Potential φ (mV)', fontweight='bold')
ax_phi.set_xlabel('x (μm)')
ax_phi.set_aspect('equal')
ax_phi.set_xlim(-10, 10)
ax_phi.set_ylim(-10, 10)
cbar_phi = plt.colorbar(im_phi, ax=ax_phi, fraction=0.046, pad=0.04)
cbar_phi.set_label('Potential φ (mV)')

plt.tight_layout()
fig3_path = os.path.join(OUT_DIR, 'fig3_organelle_tomography.png')
plt.savefig(fig3_path, dpi=300)
plt.close()

# ==============================================================================
# 2. ЧАСТЬ II (FIGURE 4): ПОЛНЫЙ 3D-ЦИКЛ ЦИТОКИНЕЗА НА СФЕРИЧЕСКИХ ГАРМОНИКАХ
# ==============================================================================
print("Расчет 3D эволюции формы мембраны при цитокинезе...")

R0_init = 9.5               # мкм
omega_2 = 0.74e-3           # с^-1
t_stages_min = [0.0, 10.0, 17.0, 22.5]

fig4 = plt.figure(figsize=(15.5, 4.6), dpi=300)
theta = np.linspace(0, np.pi, 100)
phi_ang = np.linspace(0, 2*np.pi, 100)
TH, PH = np.meshgrid(theta, phi_ang)

P2 = 0.5 * (3.0 * np.cos(TH)**2 - 1.0)
P4 = 0.125 * (35.0 * np.cos(TH)**4 - 30.0 * np.cos(TH)**2 + 3.0)

stage_titles = [
    '(a) t = 0 min: Spherical Growth\n(Polarization Onset l = 1)',
    '(b) t = 10 min: Nematic Ring\nAssembly & Elongation (l = 2)',
    '(c) t = 17 min: Equatorial Furrow\nIngression (Ca_act > 4/3)',
    '(d) t = 22.5 min: Binary Fission\n& Organelle Segregation'
]

for idx, (t_min, st_title) in enumerate(zip(t_stages_min, stage_titles)):
    ax3d = fig4.add_subplot(1, 4, idx + 1, projection='3d')
    t_sec = t_min * 60.0

    progress = (np.exp(omega_2 * t_sec) - 1.0) / (np.exp(omega_2 * 22.5 * 60.0) - 1.0)
    # a2 > 0 вытягивает вдоль оси Z, отрицательный a4 вдавливает экватор (перетяжка!)
    a2 = 0.72 * progress
    a4 = -0.32 * (progress**1.5)

    vol_corr = (1.0 + 0.2 * a2**2 + 0.11 * a4**2)**(-1.0 / 3.0)
    R_surf = R0_init * vol_corr * (1.0 + a2 * P2 + a4 * P4)
    R_surf = np.maximum(R_surf, 0.35)

    Xs = R_surf * np.sin(TH) * np.cos(PH)
    Ys = R_surf * np.sin(TH) * np.sin(PH)
    Zs = R_surf * np.cos(TH)

    # Полупрозрачная оболочка + яркое экваториальное кольцо актомиозина
    nematic_ring = np.exp(-((TH - np.pi/2.0) / 0.24)**2) * (0.15 + 0.85 * progress)
    facecolors = plt.cm.plasma(nematic_ring)
    facecolors[..., 3] = 0.28 + 0.35 * nematic_ring # полупрозрачность

    # Сначала рисуем внутренние органеллы (чтобы они четко светились изнутри)
    z_shift = 5.6 * progress
    u_sp = np.linspace(0, 2*np.pi, 28)
    v_sp = np.linspace(0, np.pi, 18)
    r_org = 1.85

    Xo1 = r_org * np.outer(np.cos(u_sp), np.sin(v_sp))
    Yo1 = r_org * np.outer(np.sin(u_sp), np.sin(v_sp))
    Zo1 = r_org * np.outer(np.ones_like(u_sp), np.cos(v_sp)) + z_shift
    ax3d.plot_surface(Xo1, Yo1, Zo1, color='#00f5d4', alpha=1.0, linewidth=0, shade=True)

    if progress > 0.15:
        Xo2 = r_org * np.outer(np.cos(u_sp), np.sin(v_sp))
        Yo2 = r_org * np.outer(np.sin(u_sp), np.sin(v_sp))
        Zo2 = r_org * np.outer(np.ones_like(u_sp), np.cos(v_sp)) - z_shift
        ax3d.plot_surface(Xo2, Yo2, Zo2, color='#00f5d4', alpha=1.0, linewidth=0, shade=True)

    # Поверх органелл рисуем полупрозрачную клеточную мембрану
    ax3d.plot_surface(Xs, Ys, Zs, facecolors=facecolors, rstride=2, cstride=2,
                    linewidth=0, antialiased=True)


    ax3d.set_title(st_title, fontsize=9, fontweight='bold', pad=10)
    ax3d.set_xlim(-11, 11)
    ax3d.set_ylim(-11, 11)
    ax3d.set_zlim(-13, 13)
    ax3d.set_xlabel('x (μm)', fontsize=8, labelpad=-3)
    ax3d.set_ylabel('y (μm)', fontsize=8, labelpad=-3)
    ax3d.set_zlabel('z (μm)', fontsize=8, labelpad=-3)
    ax3d.tick_params(labelsize=7, pad=0)
    ax3d.view_init(elev=16, azim=35)

plt.subplots_adjust(left=0.03, right=0.98, bottom=0.08, top=0.83, wspace=0.12)
fig4_path = os.path.join(OUT_DIR, 'fig4_3d_cytokinesis_cycle.png')
plt.savefig(fig4_path, dpi=300)
plt.close()

print(f"Готово! 3D-визуализации сохранены:\n  {fig3_path}\n  {fig4_path}")
