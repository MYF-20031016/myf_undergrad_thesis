import numpy as onp
import jax
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
from jax.nn import relu, elu
import math
import sympy as sym
from jax.flatten_util import ravel_pytree
from jax import lax
import itertools
from functools import partial
from torch.utils import data
from tqdm import trange
import matplotlib.pyplot as plt
import sys
import os
import wandb
import pickle

print('开始训练: 样本效率测试 (Sample Efficiency)')

os.environ["WANDB_MODE"] = "offline"

current_kappa = 10
scheme_type = "FD"
optimal_weight = 100000
N_list = [10, 15, 20, 30, 40, 50, 60, 80, 100]

custom_dir = rf"D:\Backup\毕业设计资料\毕业设计代码（测试版）\一维Helmholtz\测试\{scheme_type}-PINN_SampleEfficiency\波数{current_kappa}"
os.makedirs(custom_dir, exist_ok=True)
os.makedirs(custom_dir + r'\data', exist_ok=True)
os.makedirs(custom_dir + r'\result', exist_ok=True)

hyperparameter_defaults = dict(
    arch='MLP', Q_bcs=100, Q_test=1000,
    batch_size_bcs=200, epoch=100001, lr=2e-2, decay_st=1000, decay_rate=0.9,
    save_model_path=custom_dir + r'\data\ex2.pkl', 
    save_result_path=custom_dir + r'\result\\', 
    type='fit'
)

wandb.init(project="multi-scale", entity="yourukang", config=hyperparameter_defaults, dir=custom_dir)
config = wandb.config

class helmholtz_1d(object):
    def __init__(self) -> None:
        self.dim_x = 1
        self.x_lb = 0.0
        self.x_ub = 1.0
        self.kappa = float(current_kappa) 

    def solution(self, x):
        u = np.sin(2 * self.kappa * math.pi * x)
        return u

    def sys_source(self):
        x, k = sym.symbols('x k', real=True)
        u = sym.sin(2 * k * sym.pi * x)
        u_xx = sym.diff(sym.diff(u, x), x)
        sym_f = u_xx + k ** 2 * u
        lam_f = sym.lambdify((x, k), sym_f.simplify())
        return lam_f

    def source(self, lam_f, x_val):
        f_val = lam_f(x_val, self.kappa)
        return f_val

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
        inputs, outputs = self.__data_generation(subkey)
        return inputs, outputs

    @partial(jit, static_argnums=(0,))
    def __data_generation(self, key):
        idx = random.choice(key, self.N, (self.batch_size,), replace=False)
        x = self.x[idx, :]
        f = self.f[idx, :]
        return x, f

@jax.jit
def act_defined(x):
    return 0.5 * np.sin(x) + 0.5 * np.cos(x)

net = [1, 20, 20, 20, 20, 1]  # 基础网络结构

def MLP_dynamic(layers, activation=act_defined, use_fourier=False):
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            k1, k2 = random.split(key)
            glorot_stddev = 1. / np.sqrt((d_in + d_out) / 2.)
            W = glorot_stddev * random.normal(k1, (d_in, d_out))
            b = np.zeros(d_out)
            return W, b

        actual_layers = list(layers)
        if use_fourier:
            actual_layers[0] = 3

        key, *keys = random.split(rng_key, len(actual_layers))
        params = list(map(init_layer, keys, actual_layers[:-1], actual_layers[1:]))
        return params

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
        outputs = np.dot(inputs, W) + b
        return outputs

    return init, apply

class MLP_ex2:
    def __init__(self, params_outside, get_params_outside, bc_weight, current_h, net_apply):
        self.layers_apply = net_apply
        params = params_outside
        self.bc_weight = bc_weight
        self.h = current_h  

        self.opt_init, self.opt_update, self.get_params = get_params_outside
        self.opt_state = self.opt_init(params)
        _, self.unravel_params = ravel_pytree(params)
        self.itercount = itertools.count()

        self.loss_log = []
        self.loss_physics_log = []
        self.loss_bcs_log = []
        self.error = []
        
    def MLP_net(self, params, x):
        outputs = self.layers_apply(params, x)
        return outputs.reshape(())

    def residual_net_CFD(self, params, x, y):
        u = self.MLP_net(params, x)
        ue = self.MLP_net(params, x + self.h)
        uw = self.MLP_net(params, x - self.h)

        def exact_f(x_val):
            return kappa**2 * (1.0 - 4.0 * math.pi**2) * np.sin(2.0 * kappa * math.pi * x_val)
        
        fe = exact_f(x + self.h)
        fw = exact_f(x - self.h)
        fc = y  

        laplace_u = (ue - 2.0 * u + uw) / (self.h ** 2)
        avg_u = (ue + 10.0 * u + uw) / 12.0
        avg_f = (fe + 10.0 * fc + fw) / 12.0

        return laplace_u + kappa ** 2 * avg_u - avg_f
    
    def residual_net_AD(self, params, x, y):
        u = self.MLP_net(params, x)
        u_xx = grad(grad(self.MLP_net, argnums=1), argnums=1)(params, x)
        return u_xx + kappa ** 2 * u - y

    def residual_net_FD(self, params, x, y):
        u = self.MLP_net(params, x)
        ue = self.MLP_net(params, x + self.h)
        uw = self.MLP_net(params, x - self.h)
        return (ue + uw - 2.0 * u) / (self.h ** 2) + kappa ** 2 * u - y
    
    def residual_net_PFD(self, params, x, y):
        u = self.MLP_net(params, x)
        ue = self.MLP_net(params, x + self.h)
        uw = self.MLP_net(params, x - self.h)

        def exact_f(x_val):
            return kappa**2 * (1.0 - 4.0 * math.pi**2) * np.sin(2.0 * kappa * math.pi * x_val)
        
        fe = exact_f(x + self.h)
        fw = exact_f(x - self.h)
        fc = y
        avg_f = (fe + 10.0 * fc + fw) / 12.0

        h_eff_sq = 2.0 * (1.0 - np.cos(kappa * self.h)) / (kappa ** 2)
        return (ue + uw - 2.0 * u) / h_eff_sq + kappa ** 2 * u - avg_f

    residual_net = eval(f'residual_net_{scheme_type}')
    
    def compute_error(self, params):
        u_test = vmap(self.MLP_net, (None, 0))(params, x_test[:, 0])
        u_test = u_test.reshape(-1, 1)
        error = np.sqrt(np.mean((u_test - u_true) ** 2) / np.mean((u_true ** 2)))
        return error

    def loss_bcs(self, params, batch):
        inputs, outputs = batch
        x = inputs
        f_pred = vmap(self.MLP_net, (None, 0))(params, x[:, 0])
        loss = self.bc_weight * np.mean((f_pred.flatten()) ** 2)
        return loss

    @partial(jit, static_argnums=(0,))
    def loss_physics(self, params, batch):
        inputs, outputs = batch
        x = inputs
        f = outputs
        u = vmap(self.residual_net, (None, 0, 0))(params, x[:, 0], f[:, 0])
        loss = np.mean((u.flatten()) ** 2)
        return loss

    @partial(jit, static_argnums=(0,))
    def loss(self, params, physics_batch, boundary_batch):
        res_inputs, res_outputs = physics_batch
        bcs_inputs, bcs_outputs = boundary_batch
        
        u_res = vmap(self.residual_net, (None, 0, 0))(params, res_inputs[:, 0], res_outputs[:, 0])
        u_bcs = vmap(self.MLP_net, (None, 0))(params, bcs_inputs[:, 0])
        
        loss_physics = np.mean((u_res.flatten()) ** 2)
        loss_bc = np.mean((u_bcs.flatten()) ** 2)
        
        loss = loss_physics + self.bc_weight * loss_bc
        return loss

    @partial(jit, static_argnums=(0,))
    def step(self, i, opt_state, physics_batch, boundary_batch):
        params = self.get_params(opt_state)
        g = grad(self.loss)(params, physics_batch, boundary_batch)
        return self.opt_update(i, g, opt_state)

    def train(self, physics_dataset, boundary_dataset, nIter=10000):
        physics_data = iter(physics_dataset)
        boundary_data = iter(boundary_dataset)
        pbar = trange(nIter)
        boundary_batch = next(boundary_data)
        physics_batch = next(physics_data)

        for it in pbar:
            self.opt_state = self.step(next(self.itercount), self.opt_state, physics_batch, boundary_batch)

            if it % 5000 == 0:
                params = self.get_params(self.opt_state)
                loss_value = self.loss(params, physics_batch, boundary_batch)
                loss_phy = self.loss_physics(params, physics_batch)
                loss_bc = self.loss_bcs(params, boundary_batch)
                err = self.compute_error(params)

                self.loss_log.append(loss_value)
                self.loss_physics_log.append(loss_phy)
                self.loss_bcs_log.append(loss_bc)
                self.error.append(err)
                
                pbar.set_postfix({'Loss': loss_value, 'error': err})
                wandb.log({'loss': loss_value, 'loss_phy': loss_phy, 'loss_bc': loss_bc, 'error': err})

def generate_training_bc_data(P=1):
    x = np.vstack((np.zeros((P, 1)), np.ones((P, 1))))
    f = np.zeros_like(x)
    return x, f

errors_standard = []
errors_fourier = []

for use_fourier in [False, True]:
    method_name = "FF-PINN (Fourier)" if use_fourier else f"Standard {scheme_type}-PINN"
    print(f"\n{'='*50}\n 开始评估方法: {method_name}\n{'='*50}")
    
    current_method_errors = []
    
    for n in N_list:
        print(f"--> 当前测试内部样本点 N = {n} (步长 h = {1.0/n:.4f})")

        current_h = 1.0 / n
        def generate_training_res_data_dynamic(P, h_val):
            x = np.linspace(0.0 + h_val, 1.0 - h_val, P - 1).reshape(-1, 1)
            f = np.array(HE.source(fun, x))
            return x, f

        x_train, f_train = generate_training_res_data_dynamic(n, current_h)
        x_bc_train, f_bc_train = generate_training_bc_data(config.Q_bcs)

        batch_size_res = x_train.shape[0] if x_train.shape[0] > 0 else 1
        physics_dataset = DataGenerator(x_train, f_train, batch_size_res)
        boundary_dataset = DataGenerator(x_bc_train, f_bc_train, config.batch_size_bcs)

        net_init, net_apply = MLP_dynamic(net, activation=np.sin, use_fourier=use_fourier)
        params_init = net_init(rng_key=random.PRNGKey(1432))
        get_params_outside = optimizers.adam(optimizers.exponential_decay(config.lr, decay_steps=config.decay_st, decay_rate=config.decay_rate))

        model = MLP_ex2(params_init, get_params_outside, bc_weight=optimal_weight, current_h=current_h, net_apply=net_apply)
        
        model.train(physics_dataset, boundary_dataset, nIter=config.epoch)

        err = model.error[-1]
        current_method_errors.append(err)
        print(f"完成 N = {n} | 相对误差 (Error): {err:.6f}")

    if use_fourier:
        errors_fourier = current_method_errors
    else:
        errors_standard = current_method_errors

wandb.finish()

plt.figure(figsize=(8, 6))
plt.plot(N_list, errors_standard, marker='o', lw=2, label=f'Standard {scheme_type}-PINN', color='blue')
plt.plot(N_list, errors_fourier, marker='s', lw=2, label=f'FF-PINN (Fourier + {scheme_type})', color='red')

plt.axhline(y=1e-2, color='gray', linestyle='--', label='Target Accuracy ($10^{-2}$)')

plt.xscale('log') 
plt.yscale('log')
plt.xlabel('Number of Spatial Intervals ($N$)')
plt.ylabel('Final Relative $L_2$ Error')
plt.title(f'Sample Efficiency Comparison (k={current_kappa}, Scheme={scheme_type})')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()

save_img_path = custom_dir + rf'\result\sample_efficiency_result.png'
plt.savefig(save_img_path, dpi=300)
plt.show()

print(f"\n所有样本效率测试完成！对比图已保存至: {save_img_path}")