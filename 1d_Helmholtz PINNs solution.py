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

sys.path.append('..')
print('train')

'''
solve possion equation
'''

os.environ["WANDB_API_KEY"] = 'yourukang'
os.environ["WANDB_MODE"] = "offline"

current_kappa = 10
current_N_res = 10
scheme_type="PFD"

custom_dir = rf"D:\Backup\毕业设计资料\毕业设计代码（测试版）\一维Helmholtz\测试\{scheme_type}-PINN\波数{current_kappa}\N{current_N_res}"

os.makedirs(custom_dir, exist_ok=True)
os.makedirs(custom_dir + r'\data', exist_ok=True)
os.makedirs(custom_dir + r'\result', exist_ok=True)

hyperparameter_defaults = dict(arch='MLP', h=0.01, N_res=current_N_res, Q_bcs=100, Q_test=1000,
                               batch_size_bcs=200, epoch=100001, lr=1e-2, decay_st=1000, decay_rate=0.9,
                               save_model_path=custom_dir + r'\data\ex2.pkl', 
                               save_result_path=custom_dir + r'\result\\', 
                               type='fit')

wandb.init(project="multi-scale", entity="yourukang", config=hyperparameter_defaults, dir=custom_dir)
config = wandb.config
h = config.h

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

        # 对每个变量计算二阶导数
        u_xx = sym.diff(sym.diff(u, x), x)

        sym_f = u_xx + k ** 2 * u

        lam_f = sym.lambdify((x, k), sym_f.simplify())
        return lam_f

    def source(self, lam_f, x_val):
        # 计算源项
        f_val = lam_f(x_val, self.kappa)
        return f_val

HE = helmholtz_1d()
fun = HE.sys_source()
kappa = HE.kappa

net = [1, 20, 20, 20, 20, 1]
# net = [3, 20, 20, 20, 20, 1]
N = 2 ** 10
x_plt = np.linspace(0.0, 1.0, N + 1)
u_exact = HE.solution(x_plt)
x_test = x_plt.reshape(-1, 1)
u_true = u_exact.reshape(-1, 1)
u_true1 = u_exact

class DataGenerator(data.Dataset):
    def __init__(self, x, f
                 , batch_size=64, rng_key=random.PRNGKey(1234)):
        'Initialization'
        self.x = x  # input sample
        self.f = f

        self.N = x.shape[0]
        self.batch_size = batch_size
        self.key = rng_key

    def __getitem__(self, index):
        'Generate one batch of data'
        self.key, subkey = random.split(self.key)
        inputs, outputs = self.__data_generation(subkey)
        return inputs, outputs

    @partial(jit, static_argnums=(0,))
    def __data_generation(self, key):
        'Generates data containing batch_size samples'
        idx = random.choice(key, self.N, (self.batch_size,), replace=False)
        x = self.x[idx, :]
        f = self.f[idx, :]
        # Construct batch
        inputs = x
        outputs = f
        return inputs, outputs

# Define the neural net
def MLP(layers, activation=relu):
    ''' Vanilla MLP'''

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
        # inputs = np.hstack([2 * current_kappa * math.pi * inputs, np.cos(2 * current_kappa * math.pi * inputs), np.sin(2 * current_kappa * math.pi * inputs)])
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

@jax.jit
def act_defined(x):
    # return np.tanh(x)
    return 0.5 * np.sin(x) + 0.5 * np.cos(x)

class MLP_ex2:
    def __init__(self, params_outside, get_params_outside):
        # Network initialization and evaluation functions
        self.layers_init, self.layers_apply = MLP(net, activation=act_defined)
        params = params_outside

        # Use optimizers to set optimizer initialization and update functions
        self.opt_init, self.opt_update, self.get_params = get_params_outside
        self.opt_state = self.opt_init(params)
        _, self.unravel_params = ravel_pytree(params)
        self.itercount = itertools.count()
        self.current_count = 0

        # Loggers
        self.loss_log = []
        self.loss_physics_log = []
        self.loss_bcs_log = []
        self.error = []
    # Define Net architecture
    def MLP_net(self, params, x):
        outputs = self.layers_apply(params, x)
        return outputs.reshape(())

    # Define ODE/PDE residual (CFD 四阶紧致格式)
    def residual_net_CFD(self, params, x, y):
        u = self.MLP_net(params, x)
        ue = self.MLP_net(params, x + h)
        uw = self.MLP_net(params, x - h)

        def exact_f(x_val):
            return kappa**2 * (1.0 - 4.0 * math.pi**2) * np.sin(2.0 * kappa * math.pi * x_val)
        
        fe = exact_f(x + h)
        fw = exact_f(x - h)
        fc = y

        laplace_u = (ue - 2.0 * u + uw) / (h ** 2)
        avg_u = (ue + 10.0 * u + uw) / 12.0
        avg_f = (fe + 10.0 * fc + fw) / 12.0

        return laplace_u + kappa ** 2 * avg_u - avg_f
    
    def residual_net_AD(self, params, x, y):
        u = self.MLP_net(params, x)
        u_xx = grad(grad(self.MLP_net, argnums=1), argnums=1)(params, x)
        return u_xx + kappa ** 2 * u - y

    def residual_net_FD(self, params, x, y):
        u = self.MLP_net(params, x)
        ue = self.MLP_net(params, x + h)
        uw = self.MLP_net(params, x - h)

        # u_xx = grad(grad(self.MLP_net, argnums=1), argnums=1)(params, x)
        return (ue + uw - 2*u)/h**2 + kappa ** 2 * u - y

    def residual_net_PFD(self, params, x, y):
        u = self.MLP_net(params, x)
        ue = self.MLP_net(params, x + h)
        uw = self.MLP_net(params, x - h)

        def exact_f(x_val):
            return kappa**2 * (1.0 - 4.0 * math.pi**2) * np.sin(2.0 * kappa * math.pi * x_val)
        
        fe = exact_f(x + h)
        fw = exact_f(x - h)
        fc = y
        avg_f = (fe + 10.0 * fc + fw) / 12.0

        h_eff_sq = 2.0 * (1.0 - np.cos(kappa * h)) / (kappa ** 2)

        return (ue + uw - 2.0 * u) / h_eff_sq + kappa ** 2 * u - avg_f

    residual_net=eval(f'residual_net_{scheme_type}')
    def compute_error(self, params):
        u_test = vmap(self.MLP_net, (None, 0))(params, x_test[:, 0])
        u_test = u_test.reshape(-1, 1)
        error = np.sqrt(np.mean((u_test - u_true) ** 2) / np.mean((u_true ** 2)))
        return error

    def loss_bcs(self, params, batch):
        # Fetch data
        inputs, outputs = batch
        x = inputs
        # Compute forward pass
        f_pred = vmap(self.MLP_net, (None, 0))(params, x[:, 0])
        # Compute loss
        loss = 100000 * np.mean((f_pred.flatten()) ** 2)
        # loss = np.mean((f_pred.flatten()) ** 2)
        return loss

    # Define physics loss
    @partial(jit, static_argnums=(0,))
    def loss_physics(self, params, batch):
        # Fetch data
        inputs, outputs = batch
        x = inputs
        f = outputs
        # Compute forward pass
        u = vmap(self.residual_net, (None, 0, 0))(params, x[:, 0], f[:, 0])
        # Compute loss
        loss = np.mean((u.flatten()) ** 2)
        return loss

    @partial(jit, static_argnums=(0,))
    def loss(self, params, physics_batch, boundary_batch):
        res_inputs, res_outputs = physics_batch
        bcs_inputs, bcs_outputs = boundary_batch
        x_res = res_inputs
        f_res = res_outputs

        x_bcs = bcs_inputs
        # Compute forward
        u_res = vmap(self.residual_net, (None, 0, 0))(params, x_res[:, 0], f_res[:, 0])
        # Compute loss
        u_bcs = vmap(self.MLP_net, (None, 0))(params, x_bcs[:, 0])
        loss_physics = np.mean((u_res.flatten()) ** 2)
        loss_bc = np.mean((u_bcs.flatten()) ** 2)
        loss = loss_physics + 100000 * loss_bc
        # loss = loss_physics + loss_bc
        return loss

    # Define a compiled update step
    @partial(jit, static_argnums=(0,))
    def step(self, i, opt_state, physics_batch, boundary_batch):
        params = self.get_params(opt_state)
        g = grad(self.loss)(params, physics_batch, boundary_batch)
        return self.opt_update(i, g, opt_state)

    # Optimize parameters in a loop
    def train(self,  physics_dataset, boundary_dataset, nIter=10000):
        # Define the data iterator
        physics_data = iter(physics_dataset)
        boundary_data = iter(boundary_dataset)
        pbar = trange(nIter)
        boundary_batch = next(boundary_data)
        physics_batch = next(physics_data)

        # Main training loop
        for it in pbar:

            self.opt_state = self.step(next(self.itercount), self.opt_state, physics_batch, boundary_batch)

            if it % 5000 ==0 :
                params = self.get_params(self.opt_state)
                u_pred = self.predict_u(params, x_plt)

                plt.figure(figsize=(6, 5))
                plt.plot(x_plt, u_true1, lw=2, label='u_true')
                plt.plot(x_plt, u_pred, lw=2, label='u_pred')
                plt.xlabel('x')
                plt.ylabel('y')
                plt.legend()
                plt.tight_layout()
                plt.savefig(config.save_result_path + 'fig_it'+str(it)+'.pdf')

                # Compute losses
                loss_value = self.loss(params, physics_batch, boundary_batch)
                loss_phy = self.loss_physics(params, physics_batch)
                loss_bc = self.loss_bcs(params, boundary_batch)

                err = self.compute_error(params)

                # Store losses
                self.loss_log.append(loss_value)
                self.loss_physics_log.append(loss_phy)
                self.loss_bcs_log.append(loss_bc)
                self.error.append(err)
               # Print losses during training
                pbar.set_postfix({'Loss': loss_value,
                                  'loss_phy': loss_phy,
                                  'loss_bc': loss_bc,
                                  'error': err})
                wandb.log({'loss': loss_value,'loss_phy': loss_phy,
                                  'loss_bc': loss_bc, 'error': err})

    # Evaluates predictions at test points
    @partial(jit, static_argnums=(0,))
    def predict_u(self, params, x):
        u = vmap(self.MLP_net, (None, 0))(params, x)
        return u

def generate_training_res_data(P=1):
    x = np.linspace(0.0 + h, 1.0 - h, P + 1)
    x = x.reshape(-1, 1)
    f = HE.source(fun, x)
    f = np.array(f)
    return x, f

def generate_training_bc_data(P=1):
    x1 = np.zeros((P, 1))
    x2 = np.ones((P, 1))
    x = np.vstack((x1, x2))
    f = np.zeros_like(x)
    return x, f

N_res = config.N_res ** 2
Q_bcs = config.Q_bcs

x_train, f_train = generate_training_res_data(N_res)
x_bc_train, f_bc_train = generate_training_bc_data(Q_bcs)

lr = config.lr
decay_st = config.decay_st
decay_ra = config.decay_rate
import pickle
# Initialize model

net_init, net_apply = MLP(net, activation=np.sin)
params_init = net_init(rng_key=random.PRNGKey(1432))

get_params_outside = optimizers.adam(
    optimizers.exponential_decay(lr, decay_steps=decay_st, decay_rate=decay_ra)
)

model = MLP_ex2(params_init, get_params_outside)
batch_size_res = N_res + 1
batch_size_bcs = config.batch_size_bcs

physics_dataset = DataGenerator(x_train, f_train, batch_size_res)
boundary_dataset = DataGenerator(x_bc_train, f_bc_train, batch_size_bcs)

epoch = config.epoch
model.train(physics_dataset, boundary_dataset, nIter=epoch)

# # Compute test error
# Predict
params = model.get_params(model.opt_state)

# weights is a Python array
pickle.dump(params, open(config.save_model_path, 'wb'))

params = pickle.load(open(config.save_model_path, 'rb'))

u_pred = model.predict_u(params, x_plt)
u_pred = u_pred.reshape(-1, 1)
np.save('u_pred.npy', u_pred)
print('error:', np.sqrt(np.mean((u_pred - u_true) ** 2) / np.mean((u_true ** 2))))

# Plot for loss function
fig = plt.figure(figsize=(6, 5))
# plt.plot(model.loss_log, lw=2)
plt.plot(model.loss_log, lw=2, label='train_loss')
plt.plot(model.loss_physics_log, lw=2, label='loss_phy')
plt.plot(model.loss_bcs_log, lw=2, label='loss_bcs')
plt.plot(model.error, lw=2, label='error')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.yscale('log')
plt.legend()
plt.tight_layout()
plt.savefig(config.save_result_path + 'loss1.pdf')
wandb.log({'Loss': wandb.Image(fig)})
plt.savefig(os.path.join(wandb.run.dir, 'loss1.pdf'))

# Plot for loss function
fig = plt.figure(figsize=(6, 5))
# plt.plot(model.loss_log, lw=2)
plt.plot(x_plt, u_true1, lw=2, label='u_true')
plt.plot(x_plt, u_pred, lw=2, label='u_pred')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.tight_layout()
plt.savefig(config.save_result_path + 'fig1.pdf')
wandb.log({'fig': wandb.Image(fig)})
plt.savefig(os.path.join(wandb.run.dir, 'fig1.pdf'))
