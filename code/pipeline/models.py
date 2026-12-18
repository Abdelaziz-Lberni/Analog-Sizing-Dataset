"""Model definitions.

Architectures and hyper-parameters reproduce the ORIGINAL notebooks (OPAMP_F/training/*.ipynb,
New_otaTest/training/*.ipynb) so that the new results are comparable with the paper, plus:
  - lstm_T1   : LSTM model with a single time step (ablation)
  - dense_eq  : LSTM stack replaced by Dense layers of the same width (ablation)
  - kan       : a genuine Kolmogorov-Arnold Network (learnable B-spline edge functions,
                efficient-KAN formulation) implemented in Keras
  - kan_add   : the model called "KAN" in the paper (per-input MLP branches + MLP ensemble),
                renamed "additive-branch MLP ensemble"
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras

# per-circuit settings taken from the original notebooks
HP = {
    "miller": dict(lstm_units=256, lstm_layers=2, lstm_epochs=400, gan_lr=5e-4),
    "opamp": dict(lstm_units=512, lstm_layers=3, lstm_epochs=600, gan_lr=1e-4),
}
COMMON = dict(batch=64, lr=5e-4, epochs=400, z_dim=64, critic_iters=5, lambda_gp=10.0, lambda_l1=15.0)


def combined_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred)) + 0.15 * tf.reduce_mean(tf.abs(y_true - y_pred))


# --------------------------------------------------------------------------- regressors
def build_lstm(n_in, n_out, units, layers, timesteps=3, recurrent=True, l2=1e-5):
    reg = keras.regularizers.l2(l2)
    inp = keras.Input(shape=(n_in,))
    proj = keras.layers.Dense(units, activation="tanh", kernel_regularizer=reg)(inp)
    if recurrent:
        x = keras.layers.RepeatVector(timesteps)(proj)
        for i in range(layers):
            last = i == layers - 1
            x = keras.layers.LSTM(units, return_sequences=not last,
                                  kernel_regularizer=reg, recurrent_regularizer=reg)(x)
            x = keras.layers.Dropout(0.1)(x)
    else:  # dense_eq: same width / depth, no recurrence
        x = proj
        for _ in range(layers):
            x = keras.layers.Dense(units, activation="tanh", kernel_regularizer=reg)(x)
            x = keras.layers.Dropout(0.1)(x)
    x = keras.layers.Add()([x, proj])
    x = keras.layers.Dense(256, activation="tanh")(x)
    x = keras.layers.Dropout(0.1)(x)
    x = keras.layers.Dense(128, activation="tanh")(x)
    out = keras.layers.Dense(n_out, activation="tanh")(x)
    return keras.Model(inp, out)


def build_mlp(n_in, n_out):
    inp = keras.Input(shape=(n_in,))
    x = inp
    for i, u in enumerate([256, 512, 512, 256]):
        x = keras.layers.Dense(u, activation="relu")(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Dropout(0.1)(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    out = keras.layers.Dense(n_out, activation="tanh")(x)
    return keras.Model(inp, out)


def build_kan_add(n_in, n_out, inner=32, inner_layers=2, outer=64, outer_layers=2, Q=8, drop=0.1):
    """Additive-branch MLP ensemble of the paper."""
    inp = keras.Input(shape=(n_in,))
    phis = []
    for p in range(n_in):
        h = keras.layers.Lambda(lambda t, p=p: t[:, p:p + 1])(inp)
        for _ in range(inner_layers):
            h = keras.layers.Dense(inner, activation="tanh")(h)
        phis.append(h)
    s = keras.layers.Dropout(drop)(keras.layers.Add()(phis))
    gs = []
    for _ in range(Q):
        g = s
        for _ in range(outer_layers):
            g = keras.layers.Dropout(drop)(keras.layers.Dense(outer, activation="tanh")(g))
        gs.append(keras.layers.Dense(n_out, activation="tanh")(g))
    out = keras.layers.Average()(gs)
    return keras.Model(inp, out)


class KANLinear(keras.layers.Layer):
    """One KAN layer: y_j = sum_i [ w_b[i,j] * silu(x_i) + sum_k c[i,k,j] * B_k(x_i) ].

    B_k are B-splines of order `k` on a uniform grid of `grid_size` intervals over `grid_range`
    (extended by k knots on each side), i.e. each edge (i, j) carries its own learnable
    univariate function - the defining property of a Kolmogorov-Arnold Network
    (Liu et al., 2024; efficient-KAN formulation).
    """

    def __init__(self, units, grid_size=5, spline_order=3, grid_range=(-1.0, 1.0), **kw):
        super().__init__(**kw)
        self.units, self.G, self.k, self.grid_range = units, grid_size, spline_order, grid_range

    def build(self, input_shape):
        n_in = int(input_shape[-1])
        lo, hi = self.grid_range
        h = (hi - lo) / self.G
        knots = lo + h * np.arange(-self.k, self.G + self.k + 1, dtype=np.float32)
        self.knots = tf.constant(knots)                                  # (G+2k+1,)
        self.base_w = self.add_weight(name="base_w", shape=(n_in, self.units),
                                      initializer=keras.initializers.GlorotUniform())
        self.spline_w = self.add_weight(name="spline_w", shape=(n_in, self.G + self.k, self.units),
                                        initializer=keras.initializers.RandomNormal(stddev=0.1))

    def b_splines(self, x):                                              # x: (B, n_in)
        g = self.knots
        x = tf.expand_dims(x, -1)                                        # (B, n_in, 1)
        bases = tf.cast((x >= g[:-1]) & (x < g[1:]), x.dtype)            # (B, n_in, G+2k)
        for p in range(1, self.k + 1):
            left = (x - g[:-(p + 1)]) / (g[p:-1] - g[:-(p + 1)]) * bases[..., :-1]
            right = (g[p + 1:] - x) / (g[p + 1:] - g[1:-p]) * bases[..., 1:]
            bases = left + right
        return bases                                                     # (B, n_in, G+k)

    def call(self, x):
        base = tf.matmul(tf.nn.silu(x), self.base_w)
        spline = tf.einsum("bik,iko->bo", self.b_splines(x), self.spline_w)
        return base + spline

    def get_config(self):
        cfg = super().get_config()
        cfg.update(units=self.units, grid_size=self.G, spline_order=self.k, grid_range=self.grid_range)
        return cfg


def build_kan(n_in, n_out, hidden=(16, 16), grid_size=5, spline_order=3):
    inp = keras.Input(shape=(n_in,))
    x = inp
    for h in hidden:
        x = KANLinear(h, grid_size, spline_order)(x)
        x = keras.layers.LayerNormalization()(x)   # keeps activations inside the spline grid
    x = KANLinear(n_out, grid_size, spline_order)(x)
    out = keras.layers.Activation("tanh")(x)
    return keras.Model(inp, out)


REGRESSORS = ("lstm", "lstm_T1", "dense_eq", "mlp", "kan_add", "kan")


def build_regressor(name, circuit, n_in, n_out):
    hp = HP[circuit]
    if name == "lstm":
        return build_lstm(n_in, n_out, hp["lstm_units"], hp["lstm_layers"], 3)
    if name == "lstm_T1":
        return build_lstm(n_in, n_out, hp["lstm_units"], hp["lstm_layers"], 1)
    if name == "dense_eq":
        return build_lstm(n_in, n_out, hp["lstm_units"], hp["lstm_layers"], recurrent=False)
    if name == "mlp":
        return build_mlp(n_in, n_out)
    if name == "kan_add":
        return build_kan_add(n_in, n_out)
    if name == "kan":
        return build_kan(n_in, n_out)
    raise ValueError(name)


def regressor_callbacks(name):
    """Early stopping / LR schedule exactly as in the original notebooks."""
    cb = keras.callbacks
    if name in ("lstm", "lstm_T1", "dense_eq"):
        return [cb.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
                cb.EarlyStopping(monitor="loss", patience=15, min_delta=1e-5, restore_best_weights=True),
                cb.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-6)]
    if name == "kan_add":
        return [cb.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                cb.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)]
    return [cb.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
            cb.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)]


# --------------------------------------------------------------------------- WGAN-GP
def build_generator(n_in, n_out, z_dim):
    z, c = keras.Input(shape=(z_dim,)), keras.Input(shape=(n_in,))
    x = keras.layers.Concatenate()([z, c])
    for i, u in enumerate([512, 512, 256, 128]):
        x = keras.layers.Dense(u)(x)
        x = keras.layers.LayerNormalization()(x)
        x = keras.layers.ReLU()(x)
        if i < 3:
            x = keras.layers.Dropout(0.1)(x)
    return keras.Model([z, c], keras.layers.Dense(n_out, activation="tanh")(x))


def build_critic(n_in, n_out):
    p, c = keras.Input(shape=(n_out,)), keras.Input(shape=(n_in,))
    x = keras.layers.Concatenate()([p, c])
    for u in [512, 256, 128, 64]:
        x = keras.layers.LeakyReLU(0.2)(keras.layers.Dense(u)(x))
    return keras.Model([p, c], keras.layers.Dense(1)(x))


def train_wgan(x, y, circuit, epochs, seed, log=print):
    """WGAN-GP training loop identical to GAN.ipynb (no early stopping, 5 critic steps / generator step)."""
    hp, z_dim = HP[circuit], COMMON["z_dim"]
    G, D = build_generator(x.shape[1], y.shape[1], z_dim), build_critic(x.shape[1], y.shape[1])
    g_opt = keras.optimizers.Adam(hp["gan_lr"], beta_1=0.0, beta_2=0.9)
    d_opt = keras.optimizers.Adam(hp["gan_lr"], beta_1=0.0, beta_2=0.9)
    lgp, ll1 = COMMON["lambda_gp"], COMMON["lambda_l1"]

    @tf.function
    def d_step(c, p):
        z = tf.random.normal([tf.shape(p)[0], z_dim])
        with tf.GradientTape() as tape:
            fake = G([z, c], training=True)
            loss_w = tf.reduce_mean(D([fake, c], training=True)) - tf.reduce_mean(D([p, c], training=True))
            a = tf.random.uniform([tf.shape(p)[0], 1])
            inter = a * p + (1 - a) * fake
            with tf.GradientTape() as gt:
                gt.watch(inter)
                s = D([inter, c], training=True)
            gn = tf.sqrt(tf.reduce_sum(tf.square(gt.gradient(s, inter)), axis=1) + 1e-12)
            loss = loss_w + lgp * tf.reduce_mean((gn - 1.0) ** 2)
        d_opt.apply_gradients(zip(tape.gradient(loss, D.trainable_variables), D.trainable_variables))
        return loss

    @tf.function
    def g_step(c, p):
        z = tf.random.normal([tf.shape(c)[0], z_dim])
        with tf.GradientTape() as tape:
            fake = G([z, c], training=True)
            l1 = tf.reduce_mean(tf.abs(fake - p))
            loss = -tf.reduce_mean(D([fake, c], training=True)) + ll1 * l1
        g_opt.apply_gradients(zip(tape.gradient(loss, G.trainable_variables), G.trainable_variables))
        return loss, l1

    ds = tf.data.Dataset.from_tensor_slices((x.astype("float32"), y.astype("float32")))
    ds = ds.shuffle(2048, seed=seed, reshuffle_each_iteration=True).batch(COMMON["batch"], drop_remainder=True)
    hist = {"gen_loss": [], "l1": [], "critic_loss": []}
    for ep in range(1, epochs + 1):
        gl, l1s, dl = [], [], []
        for c, p in ds:
            for _ in range(COMMON["critic_iters"]):
                dl.append(float(d_step(c, p)))
            g, l1 = g_step(c, p)
            gl.append(float(g))
            l1s.append(float(l1))
        hist["gen_loss"].append(float(np.mean(gl)))
        hist["l1"].append(float(np.mean(l1s)))
        hist["critic_loss"].append(float(np.mean(dl)))
        if ep % 10 == 0 or ep == 1:
            log(f"  epoch {ep}/{epochs}  gen {hist['gen_loss'][-1]:.4f}  L1 {hist['l1'][-1]:.4f}  "
                f"critic {hist['critic_loss'][-1]:.4f}")
    return G, hist
