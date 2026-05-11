import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.ticker as ticker

plt.rcParams['font.sans-serif'] = ['kaiti']
plt.rcParams['axes.unicode_minus'] = False

plt.rcParams['axes.labelsize'] = 28
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
plt.rcParams['legend.fontsize'] = 20

def exact_solution(x, kappa):
    return np.sin(2.0 * np.pi * kappa * x)

def source_term(x, kappa):
    # Manufactured solution:
    # u(x) = sin(2*pi*kappa*x)
    # PDE: u_xx + kappa^2 u = f
    return kappa**2 * (1.0 - 4.0 * np.pi**2) * np.sin(2.0 * np.pi * kappa * x)

def avg_rhs(f_vals):
    # Fourth-order Simpson-like compact average used in the user's CFD/PFD residual:
    # avg_f_i = (f_{i+1} + 10 f_i + f_{i-1}) / 12
    return (f_vals[2:] + 10.0 * f_vals[1:-1] + f_vals[:-2]) / 12.0

def build_standard_fd(kappa, n_cells):

    h = 1.0 / n_cells
    x = np.linspace(0.0, 1.0, n_cells + 1)
    x_int = x[1:-1]
    f = source_term(x_int, kappa)

    m = n_cells - 1
    main = (-2.0 / h**2 + kappa**2) * np.ones(m)
    off = (1.0 / h**2) * np.ones(m - 1)

    A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    u_int = np.linalg.solve(A, f)

    u = np.zeros_like(x)
    u[1:-1] = u_int
    return x, u

def build_compact_fd(kappa, n_cells):

    h = 1.0 / n_cells
    x = np.linspace(0.0, 1.0, n_cells + 1)
    f_full = source_term(x, kappa)
    rhs = avg_rhs(f_full)
    

    m = n_cells - 1
    main = (-2.0 / h**2 + 10.0 * kappa**2 / 12.0) * np.ones(m)
    off = (1.0 / h**2 + kappa**2 / 12.0) * np.ones(m - 1)

    A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    u_int = np.linalg.solve(A, rhs)

    u = np.zeros_like(x)
    u[1:-1] = u_int
    return x, u

def build_pfd(kappa, n_cells):

    h = 1.0 / n_cells
    x = np.linspace(0.0, 1.0, n_cells + 1)
    x_int = x[1:-1]
    f_full = source_term(x, kappa)
    
    rhs = avg_rhs(f_full)
    f = source_term(x_int, kappa)

    h_eff_sq = 2.0 * (1.0 - np.cos(kappa * h)) / (kappa**2)

    m = n_cells - 1
    main = (-2.0 / h_eff_sq + kappa**2) * np.ones(m)
    off = (1.0 / h_eff_sq) * np.ones(m - 1)

    A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    # u_int = np.linalg.solve(A, rhs)
    u_int = np.linalg.solve(A, f)



    u = np.zeros_like(x)
    u[1:-1] = u_int
    return x, u

def rel_l2_error(u_num, u_ex):
    return np.linalg.norm(u_num - u_ex) / np.linalg.norm(u_ex)

def convergence_table(kappa, n_cells_list):
    methods = {
        "FD": build_standard_fd,
        "CFD": build_compact_fd,
        "PFD": build_pfd,
    }
    results = {name: [] for name in methods}

    for n_cells in n_cells_list:
        x = np.linspace(0.0, 1.0, n_cells + 1)
        u_ex = exact_solution(x, kappa)
        for name, solver in methods.items():
            _, u_num = solver(kappa, n_cells)
            results[name].append(rel_l2_error(u_num, u_ex))

    orders = {name: [] for name in methods}
    hs = [1.0 / n for n in n_cells_list]
    for name in methods:
        errs = results[name]
        for j in range(1, len(errs)):
            p = np.log(errs[j-1] / errs[j]) / np.log(hs[j-1] / hs[j])
            orders[name].append(p)

    return hs, results, orders

def save_solution_plot(kappa, n_cells, outpath):
    x = np.linspace(0.0, 1.0, n_cells + 1)
    u_ex = exact_solution(x, kappa)
    _, u_fd = build_standard_fd(kappa, n_cells)
    _, u_cfd = build_compact_fd(kappa, n_cells)
    _, u_pfd = build_pfd(kappa, n_cells)

    plt.figure(figsize=(7, 5))
    plt.plot(x, u_ex, linewidth=2, label="u_true")
    plt.plot(x, u_fd, linewidth=1.5, label="FD")
    plt.plot(x, u_cfd, linewidth=1.5, label="CFD")
    plt.plot(x, u_pfd, linewidth=1.5, label='PFD（2 阶）')
    plt.xlabel("x")
    plt.ylabel("u")
    plt.title(f"Solution comparison, kappa={kappa}, h={1.0/n_cells:.5f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()

def save_error_plot(kappa, n_cells_list, outpath):
    hs, results, _ = convergence_table(kappa, n_cells_list)

    plt.figure(figsize=(7, 5))
    for name, errs in results.items():
        plt.loglog(hs, errs, marker="o", linewidth=1.8, label=name)

    # Reference slopes
    h0 = np.array(hs)
    c2 = results["FD"][0] / (h0[0]**2)
    c4 = min(results["CFD"][0], results["PFD"][0]) / (h0[0]**4)
    plt.loglog(h0, c2 * h0**2, linestyle="--", linewidth=1.2, label="$O(h^2)$")
    plt.loglog(h0, c4 * h0**4, linestyle="--", linewidth=1.2, label="$O(h^4)$")

    ax = plt.gca()

    def pure_math_formatter(val, pos):
        if val <= 0: return ""
        exp = int(np.floor(np.log10(val)))
        coeff = np.round(val / (10 ** exp), 4)

        if np.isclose(coeff, 1.0):
            return f"$10^{{{exp}}}$"

        elif np.isclose(coeff, 2.0) or np.isclose(coeff, 5.0):
            # {coeff:g} 会自动把 2.0 格式化为 2
            return f"${coeff:g} \\times 10^{{{exp}}}$"

        else:
            return ""

    log_fmt = ticker.FuncFormatter(pure_math_formatter)

    # 将这个带过滤功能的格式化器应用到 X 轴的主刻度和次刻度
    ax.xaxis.set_major_formatter(log_fmt)
    ax.xaxis.set_minor_formatter(log_fmt)

    # Y 轴跨度大，直接关闭次刻度显示
    ax.yaxis.set_major_formatter(log_fmt)
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())

    plt.xlabel("h")
    plt.ylabel("相对 $L_2$ 误差")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()

def print_table(kappa, n_cells_list):
    hs, results, orders = convergence_table(kappa, n_cells_list)
    print(f"\nConvergence table for kappa={kappa}")
    print("n_cells     h           FD_err        CFD_err       PFD_err")
    for n, h, e1, e2, e3 in zip(n_cells_list, hs, results["FD"], results["CFD"], results["PFD"]):
        print(f"{n:<10d} {h:<11.6f} {e1:<12.5e} {e2:<12.5e} {e3:<12.5e}")

    print("\nObserved orders")
    print("between grids          FD        CFD       PFD")
    for j in range(1, len(n_cells_list)):
        pair = f"{n_cells_list[j-1]}->{n_cells_list[j]}"
        print(f"{pair:<22s} {orders['FD'][j-1]:<9.4f} {orders['CFD'][j-1]:<9.4f} {orders['PFD'][j-1]:<9.4f}")

def main():
    outdir = Path("pfd_fd_outputs")
    outdir.mkdir(exist_ok=True)

    # Choose grids that give enough points per oscillation for the manufactured solution.
    test_cases = [
        {"kappa": 10, "n_cells_plot": 400, "n_cells_list": [80, 160, 320, 640]},
        {"kappa": 20, "n_cells_plot": 800, "n_cells_list": [160, 320, 640, 1280]},
        {"kappa": 50, "n_cells_plot": 800, "n_cells_list": [320, 640, 1280, 2560]},
    ]

    for case in test_cases:
        kappa = case["kappa"]
        n_cells_plot = case["n_cells_plot"]
        n_cells_list = case["n_cells_list"]

        save_solution_plot(kappa, n_cells_plot, outdir / f"solution_compare_k{kappa}.png")
        save_error_plot(kappa, n_cells_list, outdir / f"convergence_k={kappa}_PFD_order2.png")
        print_table(kappa, n_cells_list)

if __name__ == "__main__":
    main()