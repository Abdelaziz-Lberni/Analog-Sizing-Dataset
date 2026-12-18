#!/usr/bin/env python3
"""
Full pipeline for WGAN-GP and RNN training + SPICE testing + accuracy evaluation.

Usage:
    python pipeline.py                  # Run full pipeline (train + test + eval)
    python pipeline.py --skip-train     # Skip training, run test + eval only
    python pipeline.py --skip-test      # Skip SPICE reverse check, run train + eval only
    python pipeline.py --only-gan       # Train and test only WGAN-GP
    python pipeline.py --only-rnn       # Train and test only RNN
"""

import os
import sys
import csv
import shutil
import argparse
import numpy as np
import tensorflow as tf

# ============================================================
# Paths
# ============================================================
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)          # pipeline.py lives in testing/

TRAIN_NORM_PATH   = os.path.join(PROJECT_DIR, 'csv_train', 'norm_dataset_sorted_eucsqrt.csv')
TRAIN_PARAMS_PATH = os.path.join(PROJECT_DIR, 'csv_train', 'params_dataset_sorted_eucsqrt.csv')
TEST_NORM_PATH    = os.path.join(PROJECT_DIR, 'csv_test',  'norm_dataset.csv')
TEST_PARAMS_PATH  = os.path.join(PROJECT_DIR, 'csv_test',  'params_dataset.csv')

CHECK_DIR    = os.path.join(PROJECT_DIR, 'check')
CSV_PLOT_DIR = os.path.join(PROJECT_DIR, 'csv_plot')
CSV_TEST_DIR = os.path.join(PROJECT_DIR, 'csv_test')

# norm_dataset.csv columns: gain(0), ugbw(1), pm(2), cmrr(3), psrr(4), power(5)
KEEP_NORM_COLS = [0, 1, 2, 3, 4, 5]

SPLIT_SEED = 42

# ============================================================
# Shared utilities
# ============================================================
def read_lines_as_float_lists(path):
    out = []
    try:
        with open(path, 'r') as f:
            for line in f:
                s = line.strip()
                if s == '':
                    continue
                out.append([float(v) for v in s.split(',')])
    except FileNotFoundError:
        print('Warning: file not found:', path)
    return out


def load_and_normalize(norm_path, params_path):
    """Load training data, shuffle, and compute min-max normalization to [-1, 1]."""
    norm_lines   = read_lines_as_float_lists(norm_path)
    params_lines = read_lines_as_float_lists(params_path)

    if len(norm_lines) == 0 or len(params_lines) == 0:
        raise SystemExit("Train files missing or empty. Check paths.")
    assert len(norm_lines) == len(params_lines), "norm and params lengths must match."

    norm_arr   = np.array(norm_lines,   dtype=np.float32)[:, KEEP_NORM_COLS]
    # Garder les colonnes: w1, w3, w6, w7, l1, l3, l6, l7, cc, ib
    indices = [0, 2, 4, 5, 6, 8, 10, 11, 12, 13]
    params_arr = np.array(params_lines, dtype=np.float32)[:, indices]

    norm_min   = norm_arr.min(axis=0, keepdims=True)
    norm_max   = norm_arr.max(axis=0, keepdims=True)
    norm_range = norm_max - norm_min + 1e-9
    norm_arr_norm = 2.0 * (norm_arr - norm_min) / norm_range - 1.0

    params_min   = params_arr.min(axis=0, keepdims=True)
    params_max   = params_arr.max(axis=0, keepdims=True)
    params_range = params_max - params_min + 1e-9
    params_arr_norm = 2.0 * (params_arr - params_min) / params_range - 1.0

    # Shuffle with fixed seed for reproducible train/val splits
    rng = np.random.default_rng(SPLIT_SEED)
    shuffle_idx     = rng.permutation(len(norm_arr_norm))
    norm_arr_norm   = norm_arr_norm[shuffle_idx]
    params_arr_norm = params_arr_norm[shuffle_idx]

    return {
        'norm_arr': norm_arr, 'norm_arr_norm': norm_arr_norm,
        'norm_min': norm_min, 'norm_max': norm_max, 'norm_range': norm_range,
        'params_arr': params_arr, 'params_arr_norm': params_arr_norm,
        'params_min': params_min, 'params_max': params_max, 'params_range': params_range,
    }

def reconstruct_params(gen_out_10):
    """Reconstruct 14 parameters from 10 parameters."""
    N = gen_out_10.shape[0]
    gen_out_14 = np.zeros((N, 14), dtype=np.float32)
    gen_out_14[:, 0] = gen_out_10[:, 0]  # w1
    gen_out_14[:, 1] = gen_out_10[:, 0]  # w2 = w1
    gen_out_14[:, 2] = gen_out_10[:, 1]  # w3
    gen_out_14[:, 3] = gen_out_10[:, 1]  # w4 = w3
    gen_out_14[:, 4] = gen_out_10[:, 2]  # w6
    gen_out_14[:, 5] = gen_out_10[:, 3]  # w7
    gen_out_14[:, 6] = gen_out_10[:, 4]  # l1
    gen_out_14[:, 7] = gen_out_10[:, 4]  # l2 = l1
    gen_out_14[:, 8] = gen_out_10[:, 5]  # l3
    gen_out_14[:, 9] = gen_out_10[:, 5]  # l4 = l3
    gen_out_14[:, 10] = gen_out_10[:, 6] # l6
    gen_out_14[:, 11] = gen_out_10[:, 7] # l7
    gen_out_14[:, 12] = gen_out_10[:, 8] # cc
    gen_out_14[:, 13] = gen_out_10[:, 9] # ib
    return gen_out_14


# ############################################################
#  WGAN-GP
# ############################################################

# --- WGAN Hyperparameters ---
GAN_BATCH_SIZE   = 64
GAN_EPOCHS       = 400
GAN_Z_DIM        = 64
GAN_CRITIC_ITERS = 5
GAN_LAMBDA_GP    = 10.0
GAN_LAMBDA_L1    = 15.0
GAN_GEN_LR       = 1e-4
GAN_CRIT_LR      = 1e-4
GAN_BETA_1       = 0.0
GAN_BETA_2       = 0.9


def _make_generator(z_dim, norm_dim, out_dim):
    z_input    = tf.keras.layers.Input(shape=(z_dim,),    name='z')
    cond_input = tf.keras.layers.Input(shape=(norm_dim,), name='cond')
    x = tf.keras.layers.Concatenate()([z_input, cond_input])
    x = tf.keras.layers.Dense(512)(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    x = tf.keras.layers.Dense(512)(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    x = tf.keras.layers.Dense(256)(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    x = tf.keras.layers.Dense(128)(x)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    out = tf.keras.layers.Dense(out_dim, activation='tanh')(x)
    return tf.keras.Model([z_input, cond_input], out, name='Generator')


def _make_critic(norm_dim, params_dim):
    params_input = tf.keras.layers.Input(shape=(params_dim,), name='params')
    cond_input   = tf.keras.layers.Input(shape=(norm_dim,),   name='cond')
    x = tf.keras.layers.Concatenate()([params_input, cond_input])
    x = tf.keras.layers.Dense(512)(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    x = tf.keras.layers.Dense(256)(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    x = tf.keras.layers.Dense(128)(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    x = tf.keras.layers.Dense(64)(x)
    x = tf.keras.layers.LeakyReLU(0.2)(x)
    out = tf.keras.layers.Dense(1)(x)
    return tf.keras.Model([params_input, cond_input], out, name='Critic')


def _gradient_penalty(critic, real_params, real_cond, fake_params):
    alpha = tf.random.uniform([tf.shape(real_params)[0], 1], 0.0, 1.0)
    alpha = tf.cast(alpha, real_params.dtype)
    inter = alpha * real_params + (1 - alpha) * fake_params
    with tf.GradientTape() as gp_tape:
        gp_tape.watch(inter)
        pred = critic([inter, real_cond], training=True)
    grads      = gp_tape.gradient(pred, [inter])[0]
    grads_norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=1) + 1e-12)
    gp         = tf.reduce_mean((grads_norm - 1.0) ** 2)
    return gp


def train_wgan(data, hp=None, run_id=None):
    """Train WGAN-GP and generate predictions on test set.

    Args:
        hp: dict of hyperparameter overrides (keys: batch_size, epochs, z_dim,
            critic_iters, lambda_gp, lambda_l1, gen_lr, crit_lr)
        run_id: string identifier for output isolation (e.g. 'run_1')
    Returns:
        np.ndarray of predicted params (N_test x PARAMS_DIM)
    """
    hp = hp or {}
    batch_size   = hp.get('batch_size',   GAN_BATCH_SIZE)
    epochs       = hp.get('epochs',       GAN_EPOCHS)
    z_dim        = hp.get('z_dim',        GAN_Z_DIM)
    critic_iters = hp.get('critic_iters', GAN_CRITIC_ITERS)
    lambda_gp    = hp.get('lambda_gp',    GAN_LAMBDA_GP)
    lambda_l1    = hp.get('lambda_l1',    GAN_LAMBDA_L1)
    gen_lr       = hp.get('gen_lr',       GAN_GEN_LR)
    crit_lr      = hp.get('crit_lr',      GAN_CRIT_LR)

    label = f" [{run_id}]" if run_id else ""
    print(f"\n{'=' * 60}")
    print(f"  WGAN-GP Training{label}")
    print(f"{'=' * 60}")

    norm_arr_norm   = data['norm_arr_norm']
    params_arr_norm = data['params_arr_norm']
    norm_min,   norm_range   = data['norm_min'],   data['norm_range']
    params_min, params_range = data['params_min'], data['params_range']

    NORM_DIM   = norm_arr_norm.shape[1]
    PARAMS_DIM = params_arr_norm.shape[1]
    N_SAMPLES  = len(norm_arr_norm)
    print(f"Loaded {N_SAMPLES} samples. norm_dim={NORM_DIM}, params_dim={PARAMS_DIM}")

    dataset = tf.data.Dataset.from_tensor_slices((norm_arr_norm, params_arr_norm))
    dataset = dataset.shuffle(buffer_size=2048).batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

    generator = _make_generator(z_dim, NORM_DIM, PARAMS_DIM)
    critic    = _make_critic(NORM_DIM, PARAMS_DIM)

    gen_optimizer  = tf.keras.optimizers.Adam(learning_rate=gen_lr,  beta_1=GAN_BETA_1, beta_2=GAN_BETA_2)
    crit_optimizer = tf.keras.optimizers.Adam(learning_rate=crit_lr, beta_1=GAN_BETA_1, beta_2=GAN_BETA_2)

    ckpt_dir = (os.path.join(CHECK_DIR, run_id, 'GAN_tst', 'ckpts') if run_id
                else os.path.join(CHECK_DIR, 'GAN_tst', 'ckpts'))
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt = tf.train.Checkpoint(generator=generator, critic=critic,
                               gen_optimizer=gen_optimizer, crit_optimizer=crit_optimizer)
    ckpt_manager = tf.train.CheckpointManager(ckpt, ckpt_dir, max_to_keep=3)

    START_EPOCH = 1
    if ckpt_manager.latest_checkpoint:
        ckpt.restore(ckpt_manager.latest_checkpoint)
        START_EPOCH = int(ckpt_manager.latest_checkpoint.split('-')[-1]) + 1
        print(f"Resumed from checkpoint, starting at epoch {START_EPOCH}")
    else:
        print("No checkpoint found, training from scratch.")

    @tf.function
    def critic_train_step(real_cond, real_params):
        bs = tf.shape(real_params)[0]
        z  = tf.random.normal([bs, z_dim])
        with tf.GradientTape() as tape:
            fake_params = generator([z, real_cond], training=True)
            real_score  = critic([real_params, real_cond], training=True)
            fake_score  = critic([fake_params, real_cond], training=True)
            crit_loss   = tf.reduce_mean(fake_score) - tf.reduce_mean(real_score)
            gp          = _gradient_penalty(critic, real_params, real_cond, fake_params)
            loss        = crit_loss + lambda_gp * gp
        grads = tape.gradient(loss, critic.trainable_variables)
        crit_optimizer.apply_gradients(zip(grads, critic.trainable_variables))
        return loss, crit_loss, gp

    @tf.function
    def generator_train_step(real_cond, real_params):
        bs = tf.shape(real_cond)[0]
        z  = tf.random.normal([bs, z_dim])
        with tf.GradientTape() as tape:
            fake_params = generator([z, real_cond], training=True)
            fake_score  = critic([fake_params, real_cond], training=True)
            adv_loss    = -tf.reduce_mean(fake_score)
            l1_loss     = tf.reduce_mean(tf.abs(fake_params - real_params))
            gen_loss    = adv_loss + lambda_l1 * l1_loss
        grads = tape.gradient(gen_loss, generator.trainable_variables)
        gen_optimizer.apply_gradients(zip(grads, generator.trainable_variables))
        return gen_loss, adv_loss, l1_loss

    gen_losses, crit_losses, gp_losses, l1_losses = [], [], [], []
    print(f"Starting training from epoch {START_EPOCH} to {epochs}...")

    for epoch in range(START_EPOCH, epochs + 1):
        for real_cond_batch, real_params_batch in dataset:
            for _ in range(critic_iters):
                crit_loss_full, crit_w_loss, gp_val = critic_train_step(real_cond_batch, real_params_batch)
            gen_loss, adv_loss, l1_val = generator_train_step(real_cond_batch, real_params_batch)
            gen_losses.append(gen_loss.numpy())
            crit_losses.append(crit_loss_full.numpy())
            gp_losses.append(gp_val.numpy())
            l1_losses.append(l1_val.numpy())

        if epoch % 10 == 0 or epoch == START_EPOCH:
            print(f"Epoch [{epoch}/{epochs}]  gen_loss={np.mean(gen_losses[-100:]):.4f}  "
                  f"L1={np.mean(l1_losses[-100:]):.4f}  "
                  f"crit_loss={np.mean(crit_losses[-100:]):.4f}  gp={np.mean(gp_losses[-100:]):.4f}")
            ckpt_manager.save(checkpoint_number=epoch)

    print("WGAN-GP training finished.")
    ckpt_manager.save(checkpoint_number=epochs)

    # --- Generate predictions on test set ---
    print("Generating WGAN-GP predictions on test set...")
    gan_out_dir = (os.path.join(CHECK_DIR, run_id, 'GAN_tst') if run_id
                   else os.path.join(CHECK_DIR, 'GAN_tst'))
    os.makedirs(gan_out_dir, exist_ok=True)

    tst_norm_list = read_lines_as_float_lists(TEST_NORM_PATH)
    if len(tst_norm_list) == 0:
        print("Test norm file not found or empty.")
        return None
    tst_norm_arr = np.array(tst_norm_list, dtype=np.float32)[:, KEEP_NORM_COLS]
    tst_norm_arr = 2.0 * (tst_norm_arr - norm_min) / norm_range - 1.0

    N_GEN = tst_norm_arr.shape[0]
    z    = tf.random.normal([N_GEN, z_dim])
    cond = tf.convert_to_tensor(tst_norm_arr.astype(np.float32))
    gen_out_norm = generator([z, cond], training=False).numpy()
    gen_out_10   = (gen_out_norm + 1.0) / 2.0 * params_range + params_min
    gen_out      = reconstruct_params(gen_out_10)

    outfile = os.path.join(gan_out_dir, 'params_gan.csv')
    with open(outfile, 'w', newline='') as f:
        csv.writer(f, dialect='excel').writerows(gen_out.tolist())
    print(f"WGAN-GP predictions saved to {outfile} ({N_GEN} samples)")
    return gen_out


# ############################################################
#  RNN (LSTM)
# ############################################################

# --- RNN Hyperparameters ---
RNN_TIMESTEPS   = 3
RNN_LSTM_SIZE   = 256
RNN_LSTM_LAYERS = 2
RNN_BATCH_SIZE  = 64
RNN_EPOCHS      = 260
RNN_L2_REG      = 1e-5


def _combined_loss(y_true, y_pred):
    mse = tf.reduce_mean(tf.square(y_true - y_pred))
    mae = tf.reduce_mean(tf.abs(y_true - y_pred))
    return mse + 0.15 * mae


def _build_rnn_model(norm_dim, ydimen, hp=None):
    hp          = hp or {}
    lstm_size   = hp.get('lstm_size',   RNN_LSTM_SIZE)
    lstm_layers = hp.get('lstm_layers', RNN_LSTM_LAYERS)
    timesteps   = hp.get('timesteps',   RNN_TIMESTEPS)
    l2_reg      = hp.get('l2_reg',      RNN_L2_REG)

    inp  = tf.keras.Input(shape=(norm_dim,), name='norm_specs')
    proj = tf.keras.layers.Dense(
        lstm_size, activation='tanh',
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
    )(inp)
    x = tf.keras.layers.RepeatVector(timesteps)(proj)
    for _ in range(lstm_layers - 1):
        x = tf.keras.layers.LSTM(
            lstm_size, return_sequences=True,
            kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            recurrent_regularizer=tf.keras.regularizers.l2(l2_reg),
        )(x)
        x = tf.keras.layers.Dropout(0.1)(x)
    x   = tf.keras.layers.LSTM(
        lstm_size,
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
        recurrent_regularizer=tf.keras.regularizers.l2(l2_reg),
    )(x)
    x   = tf.keras.layers.Dropout(0.1)(x)
    x   = tf.keras.layers.Add()([x, proj])
    x   = tf.keras.layers.Dense(256, activation='tanh')(x)
    x   = tf.keras.layers.Dropout(0.1)(x)
    x   = tf.keras.layers.Dense(128, activation='tanh')(x)
    out = tf.keras.layers.Dense(ydimen, activation='tanh')(x)
    return tf.keras.Model(inp, out, name='ConditionalLSTM')


def train_rnn(data, hp=None, run_id=None):
    """Train RNN (LSTM) on direct norm→params mapping and generate predictions on test set.

    Args:
        hp: dict of hyperparameter overrides (keys: lstm_size, lstm_layers,
            timesteps, batch_size, epochs, l2_reg)
        run_id: string identifier for output isolation (e.g. 'run_1')
    Returns:
        np.ndarray of predicted params (N_test x PARAMS_DIM)
    """
    hp = hp or {}
    batch_size = hp.get('batch_size', RNN_BATCH_SIZE)
    rnn_epochs = hp.get('epochs',     RNN_EPOCHS)

    label = f" [{run_id}]" if run_id else ""
    print(f"\n{'=' * 60}")
    print(f"  RNN (LSTM) Training{label}")
    print(f"{'=' * 60}")

    norm_arr_norm   = data['norm_arr_norm']
    params_arr_norm = data['params_arr_norm']
    norm_min,   norm_range   = data['norm_min'],   data['norm_range']
    params_min, params_range = data['params_min'], data['params_range']

    NORM_DIM   = norm_arr_norm.shape[1]
    PARAMS_DIM = params_arr_norm.shape[1]
    N_SAMPLES  = len(norm_arr_norm)
    print(f"Loaded {N_SAMPLES} samples. norm_dim={NORM_DIM}, params_dim={PARAMS_DIM}")

    # Validation split (90/10)
    val_split  = int(N_SAMPLES * 0.90)
    val_norm   = norm_arr_norm[val_split:]
    val_params = params_arr_norm[val_split:]
    val_ds = tf.data.Dataset.from_tensor_slices((val_norm, val_params)).batch(batch_size)

    dataset = tf.data.Dataset.from_tensor_slices((norm_arr_norm[:val_split], params_arr_norm[:val_split]))
    dataset = dataset.shuffle(2048).batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
    print(f"Train: {val_split} samples, Val: {N_SAMPLES - val_split} samples")

    model     = _build_rnn_model(NORM_DIM, PARAMS_DIM, hp)
    optimizer = tf.keras.optimizers.Adam(learning_rate=5e-4)
    model.compile(optimizer=optimizer, loss=_combined_loss,
                  metrics=[tf.keras.metrics.RootMeanSquaredError()])

    early_stop_val   = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=20, restore_best_weights=True)
    early_stop_train = tf.keras.callbacks.EarlyStopping(
        monitor='loss', patience=15, min_delta=1e-5, restore_best_weights=True)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6, verbose=1)

    model.fit(
        dataset,
        validation_data=val_ds,
        epochs=rnn_epochs,
        callbacks=[early_stop_val, early_stop_train, reduce_lr],
    )

    model_save_dir = (os.path.join(PROJECT_DIR, f'RNNmodel_{run_id}') if run_id
                      else os.path.join(PROJECT_DIR, 'RNNmodel'))
    os.makedirs(model_save_dir, exist_ok=True)
    model_path = os.path.join(model_save_dir, 'lstm_model.keras')
    model.save(model_path)
    print(f"RNN model saved to {model_path}")

    # --- Generate predictions on test set ---
    print("Generating RNN predictions on test set...")

    model_eval = tf.keras.models.load_model(
        model_path, custom_objects={'_combined_loss': _combined_loss})

    tst_norm_list_raw = read_lines_as_float_lists(TEST_NORM_PATH)
    if len(tst_norm_list_raw) == 0:
        print("Test norm file not found or empty.")
        return None
    tst_norm_arr      = np.array(tst_norm_list_raw, dtype=np.float32)[:, KEEP_NORM_COLS]
    tst_norm_arr_norm = 2.0 * (tst_norm_arr - norm_min) / norm_range - 1.0

    gen_out_norm = model_eval.predict(tst_norm_arr_norm.astype(np.float32),
                                      batch_size=batch_size, verbose=1)
    gen_out_10   = (gen_out_norm + 1.0) / 2.0 * params_range + params_min
    gen_out      = reconstruct_params(gen_out_10)

    check_rnn_dir = (os.path.join(CHECK_DIR, run_id, 'RNN_tst') if run_id
                     else os.path.join(CHECK_DIR, 'RNN_tst'))
    os.makedirs(check_rnn_dir, exist_ok=True)
    os.makedirs(CSV_PLOT_DIR, exist_ok=True)

    outfile_check = os.path.join(check_rnn_dir, 'params_rnn.csv')
    outfile_plot  = os.path.join(CSV_PLOT_DIR,  'params_rnn.csv')
    for path in [outfile_check, outfile_plot]:
        with open(path, 'w', newline='') as f:
            csv.writer(f, dialect='excel').writerows(gen_out.tolist())

    print(f"RNN predictions saved to {outfile_check} ({len(gen_out)} samples)")
    return gen_out


# ############################################################
#  Testing: SPICE reverse check + accuracy evaluation
# ############################################################

def run_spice_tests(run_gan=True, run_rnn=True, run_kan=True):
    """Run SPICE reverse check on predicted parameters."""
    print("\n" + "=" * 60)
    print("  SPICE Reverse Check")
    print("=" * 60)

    sys.path.insert(0, SCRIPT_DIR)
    from reverse_check import reverse_check_1, reverse_check_2, reverse_check_3

    if run_gan:
        print("\n--- GAN reverse check ---")
        reverse_check_2()
    if run_rnn:
        print("\n--- RNN reverse check ---")
        reverse_check_1()
    if run_kan:
        print("\n--- KAN reverse check ---")
        reverse_check_3()


def populate_csv_plot():
    """Copy result files into csv_plot/ so acc_cal can find them."""
    os.makedirs(CSV_PLOT_DIR, exist_ok=True)
    copies = [
        (os.path.join(CSV_TEST_DIR, "norm_dataset.csv"),          os.path.join(CSV_PLOT_DIR, "norm_dataset.csv")),
        (os.path.join(CSV_TEST_DIR, "params_dataset.csv"),         os.path.join(CSV_PLOT_DIR, "params_dataset.csv")),
        (os.path.join(CHECK_DIR, "GAN_tst", "norm_out_gan.csv"),  os.path.join(CSV_PLOT_DIR, "norm_out_gan.csv")),
        (os.path.join(CHECK_DIR, "GAN_tst", "params_gan.csv"),    os.path.join(CSV_PLOT_DIR, "params_gan.csv")),
        (os.path.join(CHECK_DIR, "RNN_tst", "norm_out_rnn.csv"),  os.path.join(CSV_PLOT_DIR, "norm_out_rnn.csv")),
        (os.path.join(CHECK_DIR, "RNN_tst", "params_rnn.csv"),    os.path.join(CSV_PLOT_DIR, "params_rnn.csv")),
        (os.path.join(CHECK_DIR, "KAN_tst", "norm_out_kan.csv"),  os.path.join(CSV_PLOT_DIR, "norm_out_kan.csv")),
        (os.path.join(CHECK_DIR, "KAN_tst", "params_kan.csv"),    os.path.join(CSV_PLOT_DIR, "params_kan.csv")),
    ]
    for src, dst in copies:
        if os.path.exists(src):
            shutil.copy2(src, dst)
        else:
            print(f"Warning: {src} not found, skipping copy to {dst}")


def run_accuracy_eval():
    """Run accuracy calculation and generate plots."""
    print("\n" + "=" * 60)
    print("  Accuracy Evaluation")
    print("=" * 60)

    populate_csv_plot()

    sys.path.insert(0, SCRIPT_DIR)
    from acc_cal_no_offset import acc_cal
    acc_cal()


# ############################################################
#  Main
# ############################################################

def main():
    parser = argparse.ArgumentParser(description='WGAN-GP + RNN training and testing pipeline')
    parser.add_argument('--skip-train', action='store_true', help='Skip training, run test + eval only')
    parser.add_argument('--skip-test',  action='store_true', help='Skip SPICE reverse check')
    parser.add_argument('--only-gan',   action='store_true', help='Run only WGAN-GP (train + test)')
    parser.add_argument('--only-rnn',   action='store_true', help='Run only RNN (train + test)')
    args = parser.parse_args()

    run_gan = not args.only_rnn
    run_rnn = not args.only_gan

    data = load_and_normalize(TRAIN_NORM_PATH, TRAIN_PARAMS_PATH)

    if not args.skip_train:
        if run_gan:
            train_wgan(data)
        if run_rnn:
            train_rnn(data)
    else:
        print("Skipping training (--skip-train)")

    if not args.skip_test:
        run_spice_tests(run_gan=run_gan, run_rnn=run_rnn)
    else:
        print("Skipping SPICE test (--skip-test)")

    run_accuracy_eval()

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
