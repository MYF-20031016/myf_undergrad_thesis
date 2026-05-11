import numpy as onp
import jax
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
import math
import sympy as sym
from jax.flatten_util import ravel_pytree
import itertools
from functools import partial
from torch.utils import data
from tqdm import trange
import matplotlib.pyplot as plt
import os
import wandb

print('开始训练: FD与CFD结合傅里叶特征的样本效率对比实验')

os.environ["WANDB_MODE"] = "offline"

current_kappa = 10
optimal_weight = 100000
N_list = [10, 15, 20, 30, 40, 50, 60, 80, 100]

schemes_to_test = ["FD", "CFD"]
fourier_options = [False, True]

custom_dir = rf"D:\Backup\毕业设计资料\毕业设计代码（测试版）\一维Helmholtz\测试\SampleEfficiency_Compare\波数{current_kappa}"
os.makedirs(custom_dir, exist_ok=True)
os.makedirs(custom_dir + r'\result', exist_ok=True)

class helmholtz_1d(object):
    def __init__(self) -> None:
        self.kappa = float(current_kappa) 

    def solution(self, x):
        return np.sin(2 * self.kappa * math.pi * x)

    def sys_source(self):
        x, k = sym.symbols('x k', real=True)
        u = sym.sin(2 * k * sym.pi * x)
        u_xx = sym.diff(sym.diff(u, x), x)
        sym_f = u_xx + k ** 2 * u
        lam_f = sym.lambdify((x, k), sym_f.simplify())
        return lam_f

    def source(self, lam_f, x_val):
        return lam_f(x_val, self.kappa)

HE = helmholtz_1d()
fun = HE.sys_source()
kappa = HE.kappa

N_test = 2 ** 10
x_plt = np.linspace(0.0, 1.0, N_test + 1)
u_exact = HE.solution(x_plt)
x_test = x_plt.reshape(-1, 1)
u_true = u_exact.reshape(-1, 1)

class DataGenerator(data.Dataset):
    def __init__(self, x, f, batch_size=64, rng_key=random.PRNGKey(1234)):
        self.x = x 
        self.f = f
        self.N = x.shape[0]
        self.batch_size = batch_size
        self.key = rng_key

    def __getitem__(self, index):
        self.key, subkey = random.split(self.key)
        idx = random.choice(subkey, self.N, (self.batch_size,), replace=False)
        return self.x[idx, :], self.f[idx, :]

@jax.jit
def act_defined(x):
    return 0.5 * np.sin(x) + 0.5 * np.cos(x)

net = [1, 20, 20, 20, 20, 1]

def MLP_dynamic(layers, activation=act_defined, use_fourier=False):
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            k1, k2 = random.split(key)
            glorot_stddev = 1. / np.sqrt((d_in + d_out) / 2.)
            return glorot_stddev * random.normal(k1, (d_in, d_out)), np.zeros(d_out)

        actual_layers = list(layers)
        if use_fourier:
            actual_layers[0] = 3

        key, *keys = random.split(rng_key, len(actual_layers))
        return list(map(init_layer, keys, actual_layers[:-1], actual_layers[1:]))

    def apply(params, inputs):
        if use_fourier:
            inputs = np.hstack([
                inputs, 
                np.sin(2 * current_kappa * math.pi * inputs), 
                np.cos(2 * current_kappa * math.pi * inputs)
            ])
            
        W, b = params[0]
        outputs = np.dot(inputs, W) + b
        inputs = activation(outputs)
        for W, b in params[1:-1]:
            outputs = np.dot(inputs, W) + b
            inputs = activation(outputs)
        W, b = params[-1]
        return np.dot(inputs, W) + b

    return init, apply

class MLP_ex2:
    def __init__(self, params_outside, get_params_outside, bc_weight, current_h, net_apply, scheme_type):
        self.layers_apply = net_apply
        self.bc_weight = bc_weight
        self.h = current_h  
        
        if scheme_type == "FD":
            self.residual_net = self.residual_net_FD
        elif scheme_type == "CFD":
            self.residual_net = self.residual_net_CFD

        self.opt_init, self.opt_update, self.get_params = get_params_outside
        self.opt_state = self.opt_init(params_outside)
        self.itercount = itertools.count()
        self.error = []
        
    def MLP_net(self, params, x):
        return self.layers_apply(params, x).reshape(())

    def residual_net_FD(self, params, x, y):
        u = self.MLP_net(params, x)
        ue = self.MLP_net(params, x + self.h)
        uw = self.MLP_net(params, x - self.h)
        return (ue + uw - 2.0 * u) / (self.h ** 2) + kappa ** 2 * u - y

    def residual_net_CFD(self, params, x, y):
        u = self.MLP_net(params, x)
        ue = self.MLP_net(params, x + self.h)
        uw = self.MLP_net(params, x - self.h)

        def exact_f(x_val):
            return kappa**2 * (1.0 - 4.0 * math.pi**2) * np.sin(2.0 * kappa * math.pi * x_val)
        
        fe = exact_f(x + self.h)
        fw = exact_f(x - self.h)
        avg_u = (ue + 10.0 * u + uw) / 12.0
        avg_f = (fe + 10.0 * y + fw) / 12.0
        laplace_u = (ue - 2.0 * u + uw) / (self.h ** 2)
        return laplace_u + kappa ** 2 * avg_u - avg_f
    
    def compute_error(self, params):
        u_test = vmap(self.MLP_net, (None, 0))(params, x_test[:, 0]).reshape(-1, 1)
        return np.sqrt(np.mean((u_test - u_true) ** 2) / np.mean((u_true ** 2)))

    @partial(jit, static_argnums=(0,))
    def loss(self, params, physics_batch, boundary_batch):
        u_res = vmap(self.residual_net, (None, 0, 0))(params, physics_batch[0][:, 0], physics_batch[1][:, 0])
        u_bcs = vmap(self.MLP_net, (None, 0))(params, boundary_batch[0][:, 0])
        loss_physics = np.mean((u_res.flatten()) ** 2)
        loss_bc = np.mean((u_bcs.flatten()) ** 2)
        return loss_physics + self.bc_weight * loss_bc

    @partial(jit, static_argnums=(0,))
    def step(self, i, opt_state, physics_batch, boundary_batch):
        params = self.get_params(opt_state)
        g = grad(self.loss)(params, physics_batch, boundary_batch)
        return self.opt_update(i, g, opt_state)

    def train(self, physics_dataset, boundary_dataset, nIter=10000):
        physics_data = iter(physics_dataset)
        boundary_data = iter(boundary_dataset)
        pbar = trange(nIter, leave=False)
        boundary_batch = next(boundary_data)
        physics_batch = next(physics_data)

        for it in pbar:
            self.opt_state = self.step(next(self.itercount), self.opt_state, physics_batch, boundary_batch)
            if it % 5000 == 0:
                err = self.compute_error(self.get_params(self.opt_state))
                self.error.append(err)
                pbar.set_postfix({'error': err})

def generate_training_bc_data(P=1):
    x = np.vstack((np.zeros((P, 1)), np.ones((P, 1))))
    return x, np.zeros_like(x)

all_results = {}

for scheme in schemes_to_test:
    for use_ff in fourier_options:
        method_name = f"{scheme}-PINN" + (" (+ Fourier)" if use_ff else "")
        print(f"\n{'='*50}\n 正在评估: {method_name}\n{'='*50}")
        
        current_errors = []
        for n in N_list:
            current_h = 0.01
            x_train = np.linspace(0.0 + current_h, 1.0 - current_h, n - 1).reshape(-1, 1)
            f_train = np.array(HE.source(fun, x_train))
            x_bc, f_bc = generate_training_bc_data(100)

            batch_size_res = max(1, x_train.shape[0])
            physics_dataset = DataGenerator(x_train, f_train, batch_size_res)
            boundary_dataset = DataGenerator(x_bc, f_bc, 200)

            net_init, net_apply = MLP_dynamic(net, activation=np.sin, use_fourier=use_ff)
            params_init = net_init(rng_key=random.PRNGKey(1432))
            
            # 学习率设定
            get_params_outside = optimizers.adam(optimizers.exponential_decay(2e-2, decay_steps=1000, decay_rate=0.9))
            
            model = MLP_ex2(params_init, get_params_outside, bc_weight=optimal_weight, current_h=current_h, net_apply=net_apply, scheme_type=scheme)
            
            model.train(physics_dataset, boundary_dataset, nIter=100001)  # 默认跑10万步
            final_err = model.error[-1]
            current_errors.append(final_err)
            print(f"  [完成] N = {n:3d} | 最终相对误差: {final_err:.6e}")
            
        all_results[(scheme, use_ff)] = current_errors

plt.figure(figsize=(12, 7))

plt.plot(N_list, all_results[('FD', False)], marker='o', lw=2, color='blue', label='FD-PINN')
plt.plot(N_list, all_results[('FD', True)], marker='s', lw=2, linestyle='--', color='royalblue', label='FD-FF-PINN')

plt.plot(N_list, all_results[('CFD', False)], marker='o', lw=2, color='green', label='CFD-PINN')
plt.plot(N_list, all_results[('CFD', True)], marker='s', lw=2, linestyle='--', color='red', label='CFD-FF-PINN')

plt.axhline(y=1e-2, color='gray', linestyle=':', label='Target Accuracy ($10^{-2}$)')

plt.xscale('log') 
plt.yscale('log')
plt.xlabel('Internal Grid Points ($N$)', fontsize=16)
plt.ylabel('Final Relative $L_2$ Error', fontsize=16)
plt.title(f'Effect of Fourier Feature Mapping on Sample Efficiency (k={current_kappa})', fontsize=18)
plt.grid(True, which="both", ls="--", alpha=0.4)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.legend(fontsize=16)
plt.tight_layout()

save_img_path = custom_dir + rf'\result\differential_fourier_compare.png'
plt.savefig(save_img_path, dpi=300)
plt.show()

print(f"\n所有测试完成！四线对比图已保存至: {save_img_path}")