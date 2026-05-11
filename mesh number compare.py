import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20

def solve_helmholtz_err(k, N, scheme='FD'):
    """给定网格数 N，返回该格式下的 L2 相对误差"""
    L = 1.0
    h = L / N
    x = np.linspace(0, L, N+1)
    kh = k * h

    if scheme == 'FD':
        a = 1.0; b = (kh)**2 - 2.0; c = 1.0
    elif scheme == 'CFD':
        a = 1.0 + (kh)**2 / 12.0
        b = -2.0 + 10.0 * (kh)**2 / 12.0
        c = 1.0 + (kh)**2 / 12.0
    elif scheme == 'PFD':
        a = 1.0; b = -2.0 * np.cos(kh); c = 1.0

    main_diag = np.full(N-1, b)
    off_diag = np.full(N-2, a)
    A = diags([off_diag, main_diag, off_diag], [-1, 0, 1], format='csr')

    rhs = np.zeros(N-1)
    u0 = 1.0; uL = np.cos(k * L)
    rhs[0] -= a * u0
    rhs[-1] -= c * uL

    u_inner = spsolve(A, rhs)
    u_num = np.zeros(N+1)
    u_num[0] = u0; u_num[-1] = uL; u_num[1:-1] = u_inner

    u_exact = np.cos(k * x)
    error = np.linalg.norm(u_num - u_exact) / np.linalg.norm(u_exact)
    return error

def find_min_N(k, scheme, target_err):
    """使用二分查找，寻找满足目标精度的最小网格数 N"""
    min_N = max(3, int(np.ceil(k / np.pi)) + 2)
    
    if scheme == 'PFD':
        err = solve_helmholtz_err(k, min_N, scheme)
        if err <= target_err:
            return min_N

    low = min_N
    high = 50000
    ans = None
    
    if solve_helmholtz_err(k, high, scheme) > target_err:
        return float('inf')
        
    while low <= high:
        mid = (low + high) // 2
        err = solve_helmholtz_err(k, mid, scheme)
        if err <= target_err:
            ans = mid
            high = mid - 1
        else:
            low = mid + 1
    return ans

k = 50
target_errors = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
schemes = ['FD', 'CFD', 'PFD']
results = {sch: [] for sch in schemes}

print(f"{'目标精度':<15} | {'FD 需网格数':<12} | {'CFD 需网格数':<12} | {'PR 需网格数':<12}")
print("-" * 65)

for err in target_errors:
    row = [f"{err:.0e}"]
    for sch in schemes:
        n_req = find_min_N(k, sch, err)
        results[sch].append(n_req)
        row.append(f"{n_req:<14}")
    print(" | ".join(row))

fig, ax = plt.subplots(figsize=(9, 6))
markers = ['o', 's', '^']
for i, sch in enumerate(schemes):
    ax.plot(target_errors, results[sch], marker=markers[i], linewidth=2, markersize=8, label=f'{sch}')

# 设为双对数坐标轴
ax.set_xscale('log')
ax.set_yscale('log')

log_fmt = ticker.FuncFormatter(lambda x, pos: f"$10^{{{int(np.round(np.log10(x)))}}}$")
ax.xaxis.set_major_formatter(log_fmt)

ax.set_xlabel('目标 $L_2$ 误差', fontsize=28)
ax.set_ylabel('最小网格数 $N$', fontsize=28)

# 翻转 X 轴，使得精度从低到高 (误差从 10^-1 降到 10^-5) 
ax.invert_xaxis() 

ax.grid(True, which="both", ls="--", alpha=0.6)
ax.legend(fontsize=20)

plt.tight_layout()
plt.savefig(f'Comparison of grid numbers at the same precision level_k_{k}.png', dpi=300)
plt.show()