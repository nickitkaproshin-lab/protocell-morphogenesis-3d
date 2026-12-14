import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# 1. СТАНДАРТНЫЕ ФИЗИКО-ХИМИЧЕСКИЕ КОНСТАНТЫ (T = 310.15 K = 37 C)
# ==============================================================================
T = 310.15                  # K
R_gas = 8.314462618         # Дж / (моль * К)
k_B = 1.380649e-23          # Дж / К
N_A = 6.02214076e23         # 1 / моль
F_const = 96485.33212       # Кл / моль
e_charge = 1.602176634e-19  # Кл
eps_0 = 8.8541878128e-12    # Ф / м
eps_w = 74.0                # Диэлектрическая проницаемость воды при 37 C

# Параметры белков, цитоплазмы и мембраны (строго в СИ)
V_w = 2.99e-29              # Молекулярный объем воды (м^3)
V_prot = 5.0e-26            # Молекулярный объем белка ~35 кДа (м^3)
Omega_mol = V_prot * N_A    # Молярный объем белка (~0.0301 м^3 / моль)
N_seg = V_prot / V_w        # Безразмерное число сегментов (~1672)
R_prot = (3.0 * V_prot / (4.0 * np.pi))**(1.0 / 3.0) # Радиус белка (~2.29 нм)

chi_0 = 3.5                 # Базовый параметр Флори-Хаггинса
Z_eff = 1.5                 # Эффективный заряд белок-РНК комплекса (в единицах e)
D_prot = 1.0e-11            # Коэффициент диффузии белка в цитоплазме (м^2 / с)
gamma_drop = 5.0e-5         # Межфазное натяжение плотного конденсата (Н / м)
gamma_mem = 1.0e-4          # Натяжение клеточной коры с мембраной (Н / м)
kappa_bend = 1.0e-19        # Модуль изгиба мембраны Хельфриха (Дж)
eta_in = 1.5e9 # В строке 28: реальная эффективная вязкость делящейся коры (~15 мин на цитокинез)
sigma_act_0 = 25.0          # Базовое сжимающее напряжение актомиозина (Па)
ell_Q = 2.5e-6              # Длина нематической когерентности Франка (2.5 мкм)

# ==============================================================================
# 2. ТОЧНЫЕ АНАЛИТИЧЕСКИЕ ФУНКЦИИ (РАЗДЕЛ 3)
# ==============================================================================
def calc_chi_eff(I_mol_L):
    I_m3 = I_mol_L * 1000.0
    kappa_D = np.sqrt(2.0 * F_const**2 * I_m3 / (eps_0 * eps_w * R_gas * T))
    dh_term = (Z_eff**2 * e_charge**2) / (
        8.0 * np.pi * eps_0 * eps_w * k_B * T * R_prot * (1.0 + kappa_D * R_prot)
    )
    return chi_0 - dh_term

def calc_c_star(I_mol_L):
    chi = calc_chi_eff(I_mol_L)
    b = 2.0 * chi - 1.0
    disc = np.maximum(b**2 - 4.0 / N_seg, 0.0)
    phi_star = (2.0 / N_seg) / (b + np.sqrt(disc))
    c_mol_m3 = phi_star / Omega_mol
    return c_mol_m3 * 1e3 # мкМ

def calc_R_split(k_diss, I_mol_L=0.15):
    c_star_m3 = calc_c_star(I_mol_L) * 1e-3
    c_in_m3 = 0.25 / Omega_mol
    delta_c = c_in_m3 - c_star_m3
    R_m = ((60.0 * D_prot * gamma_drop * Omega_mol * c_star_m3) /
           (k_diss * R_gas * T * delta_c))**(1.0 / 3.0)
    return R_m * 1e6

def calc_omega_l(R_um, l, sigma_act=sigma_act_0):
    R_m = R_um * 1e-6
    M_l = (2.0 * l**2 + 4.0 * l + 3.0) / (l * (l + 2.0))
    frank_filter = 1.0 / (1.0 + 0.35 * l * (l + 1.0) * (ell_Q / R_m)**2)
    driving = (l + 1.0) * sigma_act * frank_filter
    tension = (l + 2.0) * gamma_mem / R_m
    bending = l * (l + 1.0) * (l + 2.0) * kappa_bend / (R_m**3)
    return ((l - 1.0) / (eta_in * R_m * M_l)) * (driving - tension - bending)

# ==============================================================================
# 3. ВЫВОД ТОЧНЫХ РЕЗУЛЬТАТОВ В КОНСОЛЬ
# ==============================================================================
I_phys = 0.15
c_star_phys = calc_c_star(I_phys)
R_split_phys = calc_R_split(k_diss=0.001, I_mol_L=I_phys)

R_search = np.linspace(3.0, 15.0, 5000)
w2_search = calc_omega_l(R_search, 2)
R_div_um = R_search[np.argmin(np.abs(w2_search))]

R_test_um = 10.0
tau_div = 1.0 / calc_omega_l(R_test_um, 2)
Ca_test = sigma_act_0 * (R_test_um * 1e-6) / gamma_mem

print("=== ТОЧНЫЕ АНАЛИТИЧЕСКИЕ ПРЕДСКАЗАНИЯ МОДЕЛИ ===")
print(f"Эффективный параметр chi_eff (при I = 0.15 M): {calc_chi_eff(I_phys):.4f}")
print(f"Порог сборки органеллы c* (при I = 0.15 M):    {c_star_phys:.2f} мкМ")
print(f"Радиус деления органеллы R_split:              {R_split_phys:.2f} мкм (Диаметр: {2*R_split_phys:.2f} мкм)")
print(f"Критический радиус деления клетки R_div (l=2): {R_div_um:.2f} мкм (Диаметр: {2*R_div_um:.2f} мкм)")
print(f"Время цитокинеза tau_div (при R0 = 10 мкм):    {tau_div:.1f} с ({tau_div/60:.2f} мин)")

# ==============================================================================
# 4. ПОСТРОЕНИЕ FIGURE 1
# ==============================================================================
plt.rcParams.update({'font.size': 10, 'axes.linewidth': 1.0})
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300)

# Панель (a)
I_grid = np.linspace(0.02, 0.50, 200)
c_star_curve = calc_c_star(I_grid)

ax1.plot(I_grid * 1000, c_star_curve, color='#1f77b4', lw=2.2, label='Spinodal boundary c*(I)')
ax1.fill_between(I_grid * 1000, c_star_curve, np.max(c_star_curve)*1.25, color='#1f77b4', alpha=0.12,
                 label='Phase-separated organelles (S_org > 1)')
ax1.scatter([150], [c_star_phys], color='#d62728', zorder=5, s=55)
ax1.annotate(f'Physiological (I = 150 mM)\nc* = {c_star_phys:.2f} μM',
             xy=(150, c_star_phys), xytext=(215, c_star_phys + 0.35),
             arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2),
             fontsize=9, fontweight='bold', color='#d62728')
ax1.set_title('(a) Organelle Assembly Threshold c*(I)', fontweight='bold')
ax1.set_xlabel('Ionic Strength I (mM)')
ax1.set_ylabel('Critical Protein Concentration c* (μM)')
ax1.set_xlim(20, 500)
ax1.set_ylim(np.min(c_star_curve)*0.85, np.max(c_star_curve)*1.18)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='upper right', fontsize=8.5)

# Панель (b) — теперь с плавными дугами
R_grid = np.linspace(3.5, 13.0, 300)
colors = ['#d62728', '#2ca02c', '#9467bd']
for l_mode, col in zip([2, 3, 4], colors):
    omega_vals = calc_omega_l(R_grid, l_mode) * 1e3 # в 10^-3 с^-1
    ax2.plot(R_grid, omega_vals, lw=2.2, color=col, label=f'Mode l = {l_mode}')

ax2.axhline(0, color='black', lw=1.0, ls='--')
ax2.axvline(R_div_um, color='#d62728', lw=1.2, ls=':')
ax2.scatter([R_div_um], [0], color='#d62728', zorder=5, s=55)
ax2.annotate(f'Binary fission onset (l = 2)\nR_div = {R_div_um:.2f} μm',
             xy=(R_div_um, 0), xytext=(8.6, -0.55),
             arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2),
             fontsize=9, fontweight='bold', color='#d62728')

ax2.set_title('(b) Spherical Harmonic Growth Spectrum ω_l(R_0)', fontweight='bold')
ax2.set_xlabel('Protocell Radius R_0 (μm)')
ax2.set_ylabel('Growth Rate Re ω_l (10⁻³ s⁻¹)')
ax2.set_xlim(3.5, 13.0)
ax2.set_ylim(-1.2, 0.8)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(loc='upper left', fontsize=8.5)

plt.tight_layout()
fig1_path = os.path.join(OUT_DIR, 'fig1_protocell_stability.png')
plt.savefig(fig1_path, dpi=300)
plt.close()

# ==============================================================================
# 5. ПОСТРОЕНИЕ FIGURE 2 (С РАЗВЕДЕННЫМИ ПОДПИСЯМИ)
# ==============================================================================
fig2, ax = plt.subplots(figsize=(6.8, 5.2), dpi=300)

S_org = np.linspace(0.2, 3.0, 400)
Ca_act = np.linspace(0.0, 3.2, 400)
Ca_crit_eff = (4.0 / 3.0) * (1.0 + 0.35 * 6.0 * (ell_Q / (R_div_um * 1e-6))**2)
SS, CC = np.meshgrid(S_org, Ca_act)

regime = np.zeros_like(SS)
regime[(SS <= 1.0) & (CC < Ca_crit_eff)] = 0
regime[(SS <= 1.0) & (CC >= Ca_crit_eff)] = 1
regime[(SS > 1.0) & (CC < Ca_crit_eff)] = 2
regime[(SS > 1.0) & (CC >= Ca_crit_eff)] = 3

cmap = ListedColormap(['#e8eef5', '#fde0dd', '#d9f0d3', '#fed976'])
ax.pcolormesh(SS, CC, regime, cmap=cmap, shading='auto')

ax.axvline(1.0, color='#1f77b4', lw=2.2, ls='--', label='Organelle threshold S_org = 1')
ax.axhline(Ca_crit_eff, color='#d62728', lw=2.2, ls='-', label=f'Cytokinesis threshold Ca_crit = {Ca_crit_eff:.2f}')

ax.text(0.60, 0.85, 'Regime I:\nHomogeneous\nVesicle', ha='center', va='center', fontsize=9.5, fontweight='bold', color='#2b4c7e')
ax.text(0.60, 2.50, 'Regime II:\nOrganelle-Free\nFission', ha='center', va='center', fontsize=9.5, fontweight='bold', color='#a50f15')
ax.text(2.00, 0.85, 'Regime III:\nHomeostatic Multi-\nOrganelle Cell', ha='center', va='center', fontsize=9.5, fontweight='bold', color='#1b7837')
# Сдвинули текст Regime IV влево-вверх, чтобы точка вообще не касалась букв
ax.text(1.58, 2.82, 'Regime IV:\nComplete Self-Replication\n(Organelles + Cytokinesis)', ha='center', va='center', fontsize=9.5, fontweight='bold', color='#8c510a')

S_phys_pt = 8.0 / c_star_phys
ax.scatter([S_phys_pt], [Ca_test], color='black', s=65, zorder=6)
ax.annotate('Protocell Division\n(R_0 = 10 μm, c_0 = 8 μM)',
            xy=(S_phys_pt, Ca_test), xytext=(1.85, 1.98),
            arrowprops=dict(arrowstyle='->', color='black', lw=1.2),
            fontsize=8.5, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.8, edgecolor='none'))

ax.set_title('Morphological Phase Diagram of 3D Protocell Dynamics', fontweight='bold')
ax.set_xlabel('Organelle Supersaturation Parameter S_org = c_0 / c*')
ax.set_ylabel('Active Capillary Number Ca_act = ζ_0 Q_0 R_0 / γ_mem')
ax.set_xlim(0.2, 3.0)
ax.set_ylim(0.0, 3.2)
ax.legend(loc='lower right', fontsize=8.5, framealpha=0.95)

plt.tight_layout()
fig2_path = os.path.join(OUT_DIR, 'fig2_protocell_phase_map.png')
plt.savefig(fig2_path, dpi=300)
plt.close()

print(f"Готово! Файлы сохранены в папку:\n  {fig1_path}\n  {fig2_path}")
