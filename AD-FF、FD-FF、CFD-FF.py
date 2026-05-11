import numpy as onp
import jax
import jax.numpy as np
from jax import random, grad, vmap, jit
from jax.example_libraries import optimizers
from jax.experimental.ode import odeint
from jax.nn import relu, elu
from scipy.interpolate import griddata
import math
import sympy as sym

from jax.flatten_util import ravel_pytree
from jax import lax
import itertools
from functools import partial
from torch.utils import data
from tqdm import trange
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import sys
import os
import wandb
import pickle

sys.path.append('..')
print('train')

os.environ["WANDB_API_KEY"] = 'yourukang'
os.environ["WANDB_MODE"] = "offline"

class helmholtz_1d(object):
    def __init__(self, kappa) -> None:
        self.dim_x = 1
        self.x_lb = 0.0
        self.x_ub = 1.0
        self.kappa = float(kappa) 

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
        return self.x[idx, :], self.f[idx, :]

def MLP(layers, kappa, activation=relu):
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            k1, k2 = random.split(key)
            glorot_stddev = 1. / np.sqrt((d_in + d_out) / 2.)
            W = glorot_stddev * random.normal(k1, (d_in, d_out))
            b = np.zeros(d_out)
            return W, b
        key, *keys = random.split(rng_key, len(layers))
        params = list(map(init_layer, keys, layers[:-1], layers[1:]))
        return params

    def apply(params, inputs):
        v = 2.0 * kappa * np.pi * inputs 
        inputs_ffm = np.array([v, np.cos(v), np.sin(v)]) 
        W, b = params[0]
        outputs = np.dot(inputs_ffm, W) + b
        inputs_act = activation(outputs)
        
        for W, b in params[1:-1]:
            outputs = np.dot(inputs_act, W) + b
            inputs_act = activation(outputs)
            
        W, b = params[-1]
        outputs = np.dot(inputs_act, W) + b
        return outputs
    return init, apply

@jax.jit
def act_defined(x):
    return 0.5 * np.sin(x) + 0.5 * np.cos(x)

class MLP_ex2:
    def __init__(self, params_outside, get_params_outside, net, kappa, h, scheme_type, x_test, u_true):
        self.layers_init, self.layers_apply = MLP(net, kappa = kappa, activation=act_defined)
        self.opt_init, self.opt_update, self.get_params = get_params_outside
        self.opt_state = self.opt_init(params_outside)
        _, self.unravel_params = ravel_pytree(params_outside)
        self.itercount = itertools.count()
        
        # 接收外部参数，保证内外作用域干净
        self.kappa = kappa
        self.h = h
        self.scheme_type = scheme_type
        self.x_test = x_test
        self.u_true = u_true

        self.loss_log = []
        self.loss_physics_log = []
        self.loss_bcs_log = []
        self.error = []
        
        # 绑定残差方法
        self.residual_net = getattr(self, f'residual_net_{scheme_type}')

    def MLP_net(self, params, x):
        outputs = self.layers_apply(params, x)
        return outputs.reshape(())

    def residual_net_CFD(self, params, x, y):
        u = self.MLP_net(params, x)
        ue = self.MLP_net(params, x + self.h)
        uw = self.MLP_net(params, x - self.h)

        # 提到外层后，直接用 self 里的常数算，避免函数内嵌套闭包
        fe = self.kappa**2 * (1.0 - 4.0 * math.pi**2) * np.sin(2.0 * self.kappa * math.pi * (x + self.h))
        fw = self.kappa**2 * (1.0 - 4.0 * math.pi**2) * np.sin(2.0 * self.kappa * math.pi * (x - self.h))
        fc = y 

        laplace_u = (ue - 2.0 * u + uw) / (self.h ** 2)
        avg_u = (ue + 10.0 * u + uw) / 12.0
        avg_f = (fe + 10.0 * fc + fw) / 12.0

        return laplace_u + self.kappa ** 2 * avg_u - avg_f
    
    def residual_net_AD(self, params, x, y):
        u = self.MLP_net(params, x)
        u_xx = grad(grad(self.MLP_net, argnums=1), argnums=1)(params, x)
        return u_xx + self.kappa ** 2 * u - y

    def residual_net_FD(self, params, x, y):
        u = self.MLP_net(params, x)
        ue = self.MLP_net(params, x + self.h)
        uw = self.MLP_net(params, x - self.h)
        return (ue + uw - 2*u)/self.h**2 + self.kappa ** 2 * u - y
    
    def residual_net_PFD(self, params, x, y):
        u = self.MLP_net(params, x)
        ue = self.MLP_net(params, x + self.h)
        uw = self.MLP_net(params, x - self.h)

        def exact_f(x_val):
            return self.kappa**2 * (1.0 - 4.0 * math.pi**2) * np.sin(2.0 * self.kappa * math.pi * x_val)
        
        fe = exact_f(x + self.h)
        fw = exact_f(x - self.h)
        fc = y
        avg_f = (fe + 10.0 * fc + fw) / 12.0

        h_eff_sq = 2.0 * (1.0 - np.cos(self.kappa * self.h)) / (self.kappa ** 2)

        return (ue + uw - 2.0 * u) / h_eff_sq + self.kappa ** 2 * u - avg_f

    def compute_error(self, params):
        u_test = vmap(self.MLP_net, (None, 0))(params, self.x_test[:, 0])
        u_test = u_test.reshape(-1, 1)
        return np.sqrt(np.mean((u_test - self.u_true) ** 2) / np.mean((self.u_true ** 2)))

    def loss_bcs(self, params, batch):
        inputs, outputs = batch
        f_pred = vmap(self.MLP_net, (None, 0))(params, inputs[:, 0])
        return 100000 * np.mean((f_pred.flatten()) ** 2)
        # return  1 * np.mean((f_pred.flatten()) ** 2)
        # return  100 * np.mean((f_pred.flatten()) ** 2)
        # return  10000 * np.mean((f_pred.flatten()) ** 2)
        # return  1e9 * np.mean((f_pred.flatten()) ** 2)

    @partial(jit, static_argnums=(0,))
    def loss_physics(self, params, batch):
        inputs, outputs = batch
        u = vmap(self.residual_net, (None, 0, 0))(params, inputs[:, 0], outputs[:, 0])
        return np.mean((u.flatten()) ** 2)

    @partial(jit, static_argnums=(0,))
    def loss(self, params, physics_batch, boundary_batch):
        x_res, f_res = physics_batch
        x_bcs, _ = boundary_batch
        
        u_res = vmap(self.residual_net, (None, 0, 0))(params, x_res[:, 0], f_res[:, 0])
        u_bcs = vmap(self.MLP_net, (None, 0))(params, x_bcs[:, 0])
        
        loss_physics = np.mean((u_res.flatten()) ** 2)
        loss_bc = np.mean((u_bcs.flatten()) ** 2)
        return loss_physics + 100000 * loss_bc
        # return loss_physics + 1 * loss_bc
        # return loss_physics + 100 * loss_bc
        # return loss_physics + 10000 * loss_bc
        # return loss_physics + 1e9 * loss_bc

    @partial(jit, static_argnums=(0,))
    def step(self, i, opt_state, physics_batch, boundary_batch):
        params = self.get_params(opt_state)
        loss_val, g = jax.value_and_grad(self.loss)(params, physics_batch, boundary_batch)
        return self.opt_update(i, g, opt_state), loss_val, params

    def train(self, physics_dataset, boundary_dataset, nIter, x_plt, u_true1, save_result_path):
        physics_data = iter(physics_dataset)
        boundary_data = iter(boundary_dataset)
        pbar = trange(nIter)
        boundary_batch = next(boundary_data)
        physics_batch = next(physics_data)

        for it in pbar:
            # 这里的 params 是通过 step 直接顺手带出来的，无需再次 get_params
            self.opt_state, loss_value, params = self.step(next(self.itercount), self.opt_state, physics_batch, boundary_batch)

            if it % 1000 == 0:
                loss_phy = self.loss_physics(params, physics_batch)
                loss_bc = self.loss_bcs(params, boundary_batch)
                err = self.compute_error(params)

                self.loss_log.append(loss_value)
                self.loss_physics_log.append(loss_phy)
                self.loss_bcs_log.append(loss_bc)
                self.error.append(err)
                
                # 转换成浮点数，防止阻塞 GPU
                pbar.set_postfix({'Loss': float(loss_value), 'loss_phy': float(loss_phy), 'loss_bc': float(loss_bc), 'error': float(err)})
                wandb.log({'loss': float(loss_value),'loss_phy': float(loss_phy), 'loss_bc': float(loss_bc), 'error': float(err), 'step': it})

            if it % 5000 == 0:
                u_pred = self.predict_u(params, x_plt)
                plt.figure(figsize=(6, 5))
                plt.plot(x_plt, u_true1, lw=2, label='u_true')
                plt.plot(x_plt, u_pred, lw=2, label='u_pred')
                plt.xlabel('x')
                plt.ylabel('y')
                plt.legend()
                plt.tight_layout()
                plt.savefig(save_result_path + 'fig_it'+str(it)+'.pdf')
                plt.close()

    @partial(jit, static_argnums=(0,))
    def predict_u(self, params, x):
        return vmap(self.MLP_net, (None, 0))(params, x)

def run_experiment(current_kappa, current_N_res, scheme_type):
    print(f"\n{'='*60}")
    print(f"🚀 开始实验: Scheme = {scheme_type}, kappa = {current_kappa}, N_res = {current_N_res}")
    print(f"{'='*60}\n")

    custom_dir = rf"D:\Backup\毕业设计资料\毕业设计代码（测试版）\一维Helmholtz\测试\{scheme_type}-PINN\波数{current_kappa}\N{current_N_res}"

    os.makedirs(custom_dir, exist_ok=True)
    os.makedirs(custom_dir + r'\data', exist_ok=True)
    os.makedirs(custom_dir + r'\result', exist_ok=True)

    hyperparameter_defaults = dict(arch='MLP', h=0.01, N_res=current_N_res, Q_bcs=100, Q_test=1000,
                                   batch_size_bcs=200, epoch=100001, lr=2e-2, decay_st=1000, decay_rate=0.9,
                                   save_model_path=custom_dir + r'\data\ex2.pkl', 
                                   save_result_path=custom_dir + r'\result\\', 
                                   type='fit', scheme=scheme_type)

    wandb.init(project="multi-scale", entity="yourukang", config=hyperparameter_defaults, dir=custom_dir, reinit=True)
    config = wandb.config
    h = config.h

    HE = helmholtz_1d(current_kappa)
    fun = HE.sys_source()
    kappa = HE.kappa

    net = [3, 20, 20, 20, 20, 1]
    N = 2 ** 10
    x_plt = np.linspace(0.0, 1.0, N + 1)
    u_exact = HE.solution(x_plt)
    x_test = x_plt.reshape(-1, 1)
    u_true = u_exact.reshape(-1, 1)

    def generate_training_res_data(P=1):
        x = np.linspace(0.0 + h, 1.0 - h, P + 1).reshape(-1, 1)
        return x, np.array(HE.source(fun, x))

    def generate_training_bc_data(P=1):
        x = np.vstack((np.zeros((P, 1)), np.ones((P, 1))))
        return x, np.zeros_like(x)

    N_res = config.N_res ** 2
    x_train, f_train = generate_training_res_data(N_res)
    x_bc_train, f_bc_train = generate_training_bc_data(config.Q_bcs)

    net_init, net_apply = MLP(net, kappa = kappa, activation=np.sin)
    params_init = net_init(rng_key=random.PRNGKey(1432))

    get_params_outside = optimizers.adam(
        optimizers.exponential_decay(config.lr, decay_steps=config.decay_st, decay_rate=config.decay_rate)
    )

    model = MLP_ex2(params_init, get_params_outside, net, kappa, h, scheme_type, x_test, u_true)
    
    physics_dataset = DataGenerator(x_train, f_train, N_res + 1)
    boundary_dataset = DataGenerator(x_bc_train, f_bc_train, config.batch_size_bcs)

    # 运行优化好的快速训练循环
    model.train(physics_dataset, boundary_dataset, config.epoch, x_plt, u_exact, config.save_result_path)

    params = model.get_params(model.opt_state)
    pickle.dump(params, open(config.save_model_path, 'wb'))
    
    u_pred = model.predict_u(params, x_plt).reshape(-1, 1)
    np.save(os.path.join(custom_dir, r'data\u_pred.npy'), u_pred)
    
    final_error = np.sqrt(np.mean((u_pred - u_true) ** 2) / np.mean((u_true ** 2)))
    print(f'Final error for Scheme={scheme_type}, kappa={current_kappa}, N_res={current_N_res}: {final_error}')

    # Plot for loss function
    fig1 = plt.figure(figsize=(6, 5))
    plt.plot(model.loss_log, lw=2, label='train_loss')
    plt.plot(model.loss_physics_log, lw=2, label='loss_phy')
    plt.plot(model.loss_bcs_log, lw=2, label='loss_bcs')
    plt.plot(model.error, lw=2, label='error')
    plt.xlabel('Iteration', fontsize=18)
    plt.ylabel('Loss', fontsize=18)
    plt.yscale('log')
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.legend(fontsize=16)
    plt.tight_layout()
    plt.savefig(config.save_result_path + 'loss1.pdf')
    wandb.log({'Loss_Plot': wandb.Image(fig1)})
    
    # Plot for final prediction
    fig2 = plt.figure(figsize=(6, 5))
    plt.plot(x_plt, u_exact, lw=2, label='u_true')
    plt.plot(x_plt, u_pred, lw=2, label='u_pred')
    plt.xlabel('x', fontsize=18)
    plt.ylabel('y', fontsize=18)
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.legend(fontsize=16)
    plt.tight_layout()
    plt.savefig(config.save_result_path + 'fig1.pdf')
    wandb.log({'Final_Prediction': wandb.Image(fig2)})
    
    # 清理内存
    plt.close('all')
    wandb.finish()
    jax.clear_caches() 

if __name__ == '__main__':
    # schemes = ['AD', 'FD', 'CFD']
    schemes = ['PFD']
    # kappas = [1, 5, 10]
    kappas = [10]
    for scheme in schemes:
        for k in kappas:
            if k == 10:
                # n_res_range = range(5, 15)
                n_res_range = range(10, 11)
            else:
                # n_res_range = range(5, 11)  
                n_res_range = range(14,15)
            for n in n_res_range:
                run_experiment(current_kappa=k, current_N_res=n, scheme_type=scheme)

    print("\n🎉 所有实验已批量执行完毕！")