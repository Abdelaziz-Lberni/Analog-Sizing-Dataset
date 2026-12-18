#!/usr/bin/env python3
"""
Full pipeline for WGAN-GP and RNN training + SPICE testing + accuracy evaluation.

Usage:
    python pipeline.py                  # Run full pipeline (train + test + eval)
    python pipeline.py --skip-train     # Skip training, run test + eval only
    python pipeline.py --skip-test      # Skip SPICE test, run train + eval only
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
from math import sqrt, fabs

# ============================================================
# Paths
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = SCRIPT_DIR  # pipeline.py lives in project/

TRAIN_NORM_PATH = os.path.join(PROJECT_DIR, 'csv_train', 'norm_dataset_sorted_eucsqrt.csv')
TRAIN_PARAMS_PATH = os.path.join(PROJECT_DIR, 'csv_train', 'params_dataset_sorted_eucsqrt.csv')
TRAIN_EUC_PATH = os.path.join(PROJECT_DIR, 'csv_train', 'euc_dataset_sorted_eucsqrt.csv')
TEST_NORM_PATH = os.path.join(PROJECT_DIR, 'csv_test', 'norm_dataset.csv')
TEST_PARAMS_PATH = os.path.join(PROJECT_DIR, 'csv_test', 'params_dataset.csv')

CHECK_DIR = os.path.join(PROJECT_DIR, 'check')
CSV_PLOT_DIR = os.path.join(PROJECT_DIR, 'csv_plot')
CSV_TEST_DIR = os.path.join(PROJECT_DIR, 'csv_test')

# Columns to keep from norm data: Gain(0), UGBW(1), PM(2), CMRR(3), PSRR(4), Power(6)
# Dropping: settling_time(5), offset(7)
KEEP_NORM_COLS = [0, 1, 2, 3, 4, 6]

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
    """Load training data and compute min-max normalization to [-1, 1]."""
    norm_lines = read_lines_as_float_lists(norm_path)
    params_lines = read_lines_as_float_lists(params_path)

    if len(norm_lines) == 0 or len(params_lines) == 0:
        raise SystemExit("Train files missing or empty. Check paths.")
    assert len(norm_lines) == len(params_lines), "norm and params lengths must match."

    norm_arr = np.array(norm_lines, dtype=np.float32)[:, KEEP_NORM_COLS]
    params_arr = np.array(params_lines, dtype=np.float32)

    norm_min = norm_arr.min(axis=0, keepdims=True)
    norm_max = norm_arr.max(axis=0, keepdims=True)
    norm_range = norm_max - norm_min + 1e-9
    norm_arr_norm = 2.0 * (norm_arr - norm_min) / norm_range - 1.0

    params_min = params_arr.min(axis=0, keepdims=True)
    params_max = params_arr.max(axis=0, keepdims=True)
    params_range = params_max - params_min + 1e-9
    params_arr_norm = 2.0 * (params_arr - params_min) / params_range - 1.0

    return {
        'norm_arr': norm_arr, 'norm_arr_norm': norm_arr_norm,
        'norm_min': norm_min, 'norm_max': norm_max, 'norm_range': norm_range,
        'params_arr': params_arr, 'params_arr_norm': params_arr_norm,
        'params_min': params_min, 'params_max': params_max, 'params_range': params_range,
    }


# ############################################################
#  WGAN-GP
# ############################################################

# --- WGAN Hyperparameters ---
GAN_BATCH_SIZE = 64
GAN_EPOCHS = 400
GAN_Z_DIM = 32
GAN_CRITIC_ITERS = 5
GAN_LAMBDA_GP = 10.0
GAN_LAMBDA_L1 = 150.0
GAN_GEN_LR = 1e-4
GAN_CRIT_LR = 1e-4
GAN_BETA_1 = 0.0
GAN_BETA_2 = 0.9


def _make_generator(z_dim, norm_dim, out_dim):
    z_input = tf.keras.layers.Input(shape=(z_dim,), name='z')
    cond_input = tf.keras.layers.Input(shape=(norm_dim,), name='cond')
    x = tf.keras.layers.Concatenate()([z_input, cond_input])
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
    cond_input = tf.keras.layers.Input(shape=(norm_dim,), name='cond')
    x = tf.keras.layers.Concatenate()([params_input, cond_input])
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
    grads = gp_tape.gradient(pred, [inter])[0]
    grads_norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=1) + 1e-12)
    gp = tf.reduce_mean((grads_norm - 1.0) ** 2)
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
    batch_size = hp.get('batch_size', GAN_BATCH_SIZE)
    epochs = hp.get('epochs', GAN_EPOCHS)
    z_dim = hp.get('z_dim', GAN_Z_DIM)
    critic_iters = hp.get('critic_iters', GAN_CRITIC_ITERS)
    lambda_gp = hp.get('lambda_gp', GAN_LAMBDA_GP)
    lambda_l1 = hp.get('lambda_l1', GAN_LAMBDA_L1)
    gen_lr = hp.get('gen_lr', GAN_GEN_LR)
    crit_lr = hp.get('crit_lr', GAN_CRIT_LR)

    label = f" [{run_id}]" if run_id else ""
    print(f"\n{'=' * 60}")
    print(f"  WGAN-GP Training{label}")
    print(f"{'=' * 60}")

    norm_arr_norm = data['norm_arr_norm']
    params_arr_norm = data['params_arr_norm']
    norm_min, norm_range = data['norm_min'], data['norm_range']
    params_min, params_range = data['params_min'], data['params_range']

    NORM_DIM = norm_arr_norm.shape[1]
    PARAMS_DIM = params_arr_norm.shape[1]
    N_SAMPLES = len(norm_arr_norm)
    print(f"Loaded {N_SAMPLES} samples. norm_dim={NORM_DIM}, params_dim={PARAMS_DIM}")

    dataset = tf.data.Dataset.from_tensor_slices((norm_arr_norm, params_arr_norm))
    dataset = dataset.shuffle(buffer_size=2048).batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

    generator = _make_generator(z_dim, NORM_DIM, PARAMS_DIM)
    critic = _make_critic(NORM_DIM, PARAMS_DIM)

    gen_optimizer = tf.keras.optimizers.Adam(learning_rate=gen_lr, beta_1=GAN_BETA_1, beta_2=GAN_BETA_2)
    crit_optimizer = tf.keras.optimizers.Adam(learning_rate=crit_lr, beta_1=GAN_BETA_1, beta_2=GAN_BETA_2)

    # Checkpoint support
    if run_id:
        ckpt_dir = os.path.join(CHECK_DIR, run_id, 'GAN_tst', 'ckpts')
    else:
        ckpt_dir = os.path.join(CHECK_DIR, 'GAN_tst', 'ckpts')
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

    # Training step functions (defined inside to capture variables)
    @tf.function
    def critic_train_step(real_cond, real_params):
        bs = tf.shape(real_params)[0]
        z = tf.random.normal([bs, z_dim])
        with tf.GradientTape() as tape:
            fake_params = generator([z, real_cond], training=True)
            real_score = critic([real_params, real_cond], training=True)
            fake_score = critic([fake_params, real_cond], training=True)
            crit_loss = tf.reduce_mean(fake_score) - tf.reduce_mean(real_score)
            gp = _gradient_penalty(critic, real_params, real_cond, fake_params)
            loss = crit_loss + lambda_gp * gp
        grads = tape.gradient(loss, critic.trainable_variables)
        crit_optimizer.apply_gradients(zip(grads, critic.trainable_variables))
        return loss, crit_loss, gp

    @tf.function
    def generator_train_step(real_cond, real_params):
        bs = tf.shape(real_cond)[0]
        z = tf.random.normal([bs, z_dim])
        with tf.GradientTape() as tape:
            fake_params = generator([z, real_cond], training=True)
            fake_score = critic([fake_params, real_cond], training=True)
            adv_loss = -tf.reduce_mean(fake_score)
            l1_loss = tf.reduce_mean(tf.abs(fake_params - real_params))
            gen_loss = adv_loss + lambda_l1 * l1_loss
        grads = tape.gradient(gen_loss, generator.trainable_variables)
        gen_optimizer.apply_gradients(zip(grads, generator.trainable_variables))
        return gen_loss, adv_loss, l1_loss

    # Training loop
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
    if run_id:
        gan_out_dir = os.path.join(CHECK_DIR, run_id, 'GAN_tst')
    else:
        gan_out_dir = os.path.join(CHECK_DIR, 'GAN_tst')
    os.makedirs(gan_out_dir, exist_ok=True)

    tst_norm_list = read_lines_as_float_lists(TEST_NORM_PATH)
    if len(tst_norm_list) == 0:
        print("Test norm file not found or empty.")
        return None
    tst_norm_arr = np.array(tst_norm_list, dtype=np.float32)[:, KEEP_NORM_COLS]
    tst_norm_arr = 2.0 * (tst_norm_arr - norm_min) / norm_range - 1.0

    N_GEN = tst_norm_arr.shape[0]
    z = tf.random.normal([N_GEN, z_dim])
    cond = tf.convert_to_tensor(tst_norm_arr.astype(np.float32))
    gen_out_norm = generator([z, cond], training=False).numpy()
    gen_out = (gen_out_norm + 1.0) / 2.0 * params_range + params_min

    outfile = os.path.join(gan_out_dir, 'params_gan.csv')
    with open(outfile, 'w', newline='') as f:
        csv.writer(f, dialect='excel').writerows(gen_out.tolist())
    print(f"WGAN-GP predictions saved to {outfile} ({N_GEN} samples)")
    return gen_out


# ############################################################
#  RNN (LSTM)
# ############################################################

# --- RNN Hyperparameters ---
RNN_YDIMEN = 12
RNN_TIMESTEPS = 3
RNN_LSTM_SIZE = 256
RNN_LSTM_LAYERS = 2
RNN_BATCH_SIZE = 64
RNN_EPOCHS = 400
RNN_L2_REG = 1e-4


def _build_rnn_model(hp=None):
    hp = hp or {}
    lstm_size = hp.get('lstm_size', RNN_LSTM_SIZE)
    lstm_layers = hp.get('lstm_layers', RNN_LSTM_LAYERS)
    l2_reg = hp.get('l2_reg', RNN_L2_REG)
    ydimen = hp.get('ydimen', RNN_YDIMEN)

    model = tf.keras.Sequential()
    for i in range(lstm_layers - 1):
        model.add(tf.keras.layers.LSTM(
            lstm_size, return_sequences=True,
            kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            recurrent_regularizer=tf.keras.regularizers.l2(l2_reg),
        ))
        model.add(tf.keras.layers.Dropout(0.3))
    model.add(tf.keras.layers.LSTM(
        lstm_size,
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
        recurrent_regularizer=tf.keras.regularizers.l2(l2_reg),
    ))
    model.add(tf.keras.layers.Dropout(0.3))
    model.add(tf.keras.layers.Dense(
        ydimen, activation='tanh',
        kernel_regularizer=tf.keras.regularizers.l1_l2(l1=1e-5, l2=l2_reg),
    ))
    return model


def _generate_sequences(seq, timesteps):
    X, y = [], []
    for i in range(len(seq) - timesteps - 1):
        X.append(seq[i:i + timesteps])
        y.append(seq[i + timesteps])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _eval_noguard(model, x_list, params_norm_arr, euc_list):
    euc_dis = sqrt(
        (x_list[0] / 10.0) ** 2
        + (x_list[1] / 1e7) ** 2
        + (x_list[2] / 10.0) ** 2
        + (x_list[3] / 1e2) ** 2
        + (x_list[4] / 1e2) ** 2
        + (x_list[5] / 1e-3) ** 2
    )

    euc_arr = np.array(euc_list, dtype=np.float32) if len(euc_list) > 0 else None

    if euc_arr is None or len(euc_arr) == 0:
        input_list = params_norm_arr[-RNN_TIMESTEPS:]
        input_list = input_list.reshape((1, RNN_TIMESTEPS, RNN_YDIMEN))
        return model.predict(input_list, verbose=0)[0]

    idx = np.searchsorted(euc_arr, euc_dis, side='right')
    if idx == 0:
        return params_norm_arr[0]
    elif idx <= len(euc_arr) - 1:
        euc2 = euc_arr[idx]
        euc1 = euc_arr[idx - 1]
        if fabs(euc1 - euc_dis) < fabs(euc2 - euc_dis):
            start = idx - 1 - RNN_TIMESTEPS; end = idx - 1
        else:
            start = idx - RNN_TIMESTEPS; end = idx
        if start < 0:
            start = 0; end = RNN_TIMESTEPS
        input_list = params_norm_arr[start:end]
        if input_list.shape[0] < RNN_TIMESTEPS:
            input_list = params_norm_arr[-RNN_TIMESTEPS:]
        input_list = input_list.reshape((1, RNN_TIMESTEPS, RNN_YDIMEN))
        return model.predict(input_list, verbose=0)[0]
    else:
        input_list = params_norm_arr[-RNN_TIMESTEPS:]
        input_list = input_list.reshape((1, RNN_TIMESTEPS, RNN_YDIMEN))
        return model.predict(input_list, verbose=0)[0]


def train_rnn(data, hp=None, run_id=None):
    """Train RNN (LSTM) and generate predictions on test set.

    Args:
        hp: dict of hyperparameter overrides (keys: timesteps, lstm_size,
            lstm_layers, batch_size, epochs, l2_reg)
        run_id: string identifier for output isolation (e.g. 'run_1')
    Returns:
        np.ndarray of predicted params (N_test x PARAMS_DIM)
    """
    hp = hp or {}
    timesteps = hp.get('timesteps', RNN_TIMESTEPS)
    lstm_size = hp.get('lstm_size', RNN_LSTM_SIZE)
    batch_size = hp.get('batch_size', RNN_BATCH_SIZE)
    rnn_epochs = hp.get('epochs', RNN_EPOCHS)

    label = f" [{run_id}]" if run_id else ""
    print(f"\n{'=' * 60}")
    print(f"  RNN (LSTM) Training{label}")
    print(f"{'=' * 60}")

    params_arr_norm = data['params_arr_norm']
    params_min, params_range = data['params_min'], data['params_range']
    norm_arr = data['norm_arr']

    # Train/test split (99/1)
    n = len(params_arr_norm)
    split = int(n * 0.99)
    params_train = params_arr_norm[:split]
    params_test = params_arr_norm[split:]

    train_x, train_y = _generate_sequences(params_train, timesteps)
    test_x, test_y = _generate_sequences(params_test, timesteps)
    print(f"Train sequences: {train_x.shape}, Test sequences: {test_x.shape}")

    train_ds = tf.data.Dataset.from_tensor_slices((train_x, train_y)).shuffle(1000).batch(batch_size)
    test_ds = tf.data.Dataset.from_tensor_slices((test_x, test_y)).batch(batch_size)

    model = _build_rnn_model(hp)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    model.compile(optimizer=optimizer, loss='mse', metrics=[tf.keras.metrics.RootMeanSquaredError()])

    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=rnn_epochs,
        callbacks=[early_stop],
    )

    if run_id:
        model_save_dir = os.path.join(PROJECT_DIR, f'RNNmodel_{run_id}')
    else:
        model_save_dir = os.path.join(PROJECT_DIR, 'RNNmodel')
    os.makedirs(model_save_dir, exist_ok=True)
    model_path = os.path.join(model_save_dir, 'lstm_model.keras')
    model.save(model_path)
    print(f"RNN model saved to {model_path}")

    # --- Generate predictions on test set ---
    print("Generating RNN predictions on test set...")

    # Load euc distances
    try:
        with open(TRAIN_EUC_PATH, 'r') as f:
            euc_list = [float(line.strip()) for line in f if line.strip() != '']
    except FileNotFoundError:
        euc_list = []
        print('Warning: euc distance file not found:', TRAIN_EUC_PATH)

    tst_norm_list_raw = read_lines_as_float_lists(TEST_NORM_PATH)
    tst_norm_list = [np.array(row, dtype=np.float32)[KEEP_NORM_COLS].tolist() for row in tst_norm_list_raw]

    model_eval = tf.keras.models.load_model(model_path)

    if run_id:
        check_rnn_dir = os.path.join(CHECK_DIR, run_id, 'RNN_tst')
    else:
        check_rnn_dir = os.path.join(CHECK_DIR, 'RNN_tst')
    os.makedirs(check_rnn_dir, exist_ok=True)
    os.makedirs(CSV_PLOT_DIR, exist_ok=True)

    pred_rows = []
    for i, x_item in enumerate(tst_norm_list):
        x_arr = np.array(x_item, dtype=np.float32)
        pred_norm = _eval_noguard(model_eval, x_arr, params_arr_norm, euc_list)
        pred_denorm = (pred_norm + 1.0) / 2.0 * params_range.flatten() + params_min.flatten()
        pred_rows.append(pred_denorm.tolist())
        if (i + 1) % 100 == 0 or i + 1 == len(tst_norm_list):
            print(f"  [RNN] {i+1}/{len(tst_norm_list)} done ({100*(i+1)/len(tst_norm_list):.1f}%)")

    outfile_check = os.path.join(check_rnn_dir, 'params_rnn.csv')
    outfile_plot = os.path.join(CSV_PLOT_DIR, 'params_rnn.csv')
    for path in [outfile_check, outfile_plot]:
        with open(path, 'w', newline='') as f:
            csv.writer(f, dialect='excel').writerows(pred_rows)

    print(f"RNN predictions saved to {outfile_check} ({len(pred_rows)} samples)")
    return np.array(pred_rows)


# ############################################################
#  Testing: SPICE reverse check + accuracy evaluation
# ############################################################

def run_spice_tests(run_gan=True, run_rnn=True, run_kan=True):
    """Run SPICE reverse check on predicted parameters."""
    print("\n" + "=" * 60)
    print("  SPICE Reverse Check")
    print("=" * 60)

    # Import from testing/ directory
    sys.path.insert(0, os.path.join(SCRIPT_DIR, 'testing'))
    from reverse_check import reverse_check_1, reverse_check_2, reverse_check_kan

    if run_gan:
        print("\n--- GAN reverse check ---")
        reverse_check_2()
    if run_rnn:
        print("\n--- RNN reverse check ---")
        reverse_check_1()
    if run_kan:
        print("\n--- KAN reverse check ---")
        reverse_check_kan()


def populate_csv_plot():
    """Copy result files into csv_plot/ so acc_cal can find them."""
    os.makedirs(CSV_PLOT_DIR, exist_ok=True)
    copies = [
        (os.path.join(CSV_TEST_DIR, "norm_dataset.csv"),           os.path.join(CSV_PLOT_DIR, "norm_dataset.csv")),
        (os.path.join(CSV_TEST_DIR, "params_dataset.csv"),          os.path.join(CSV_PLOT_DIR, "params_dataset.csv")),
        (os.path.join(CHECK_DIR, "GAN_tst", "norm_out_gan.csv"),   os.path.join(CSV_PLOT_DIR, "norm_out_gan.csv")),
        (os.path.join(CHECK_DIR, "GAN_tst", "params_gan.csv"),     os.path.join(CSV_PLOT_DIR, "params_gan.csv")),
        (os.path.join(CHECK_DIR, "RNN_tst", "norm_out_rnn.csv"),   os.path.join(CSV_PLOT_DIR, "norm_out_rnn.csv")),
        (os.path.join(CHECK_DIR, "RNN_tst", "params_rnn.csv"),     os.path.join(CSV_PLOT_DIR, "params_rnn.csv")),
        (os.path.join(CHECK_DIR, "KAN_tst", "norm_out_kan.csv"),   os.path.join(CSV_PLOT_DIR, "norm_out_kan.csv")),
        (os.path.join(CHECK_DIR, "KAN_tst", "params_kan.csv"),     os.path.join(CSV_PLOT_DIR, "params_kan.csv")),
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

    sys.path.insert(0, os.path.join(SCRIPT_DIR, 'testing'))
    from acc_cal_no_offset import acc_cal
    acc_cal()


# ############################################################
#  Main
# ############################################################

def main():
    '''parser = argparse.ArgumentParser(description='WGAN-GP + RNN training and testing pipeline')
    parser.add_argument('--skip-train', action='store_true', help='Skip training, run test + eval only')
    parser.add_argument('--skip-test', action='store_true', help='Skip SPICE reverse check')
    parser.add_argument('--only-gan', action='store_true', help='Run only WGAN-GP (train + test)')
    parser.add_argument('--only-rnn', action='store_true', help='Run only RNN (train + test)')
    args = parser.parse_args()

    run_gan = not args.only_rnn
    run_rnn = not args.only_gan

    # Load data (shared by both models)
    data = load_and_normalize(TRAIN_NORM_PATH, TRAIN_PARAMS_PATH)

    # Stage 1: Training
    if not args.skip_train:
        if run_gan:
            train_wgan(data)
        if run_rnn:
            train_rnn(data)
    else:
        print("Skipping training (--skip-train)")

    # Stage 2: SPICE reverse check
    if not args.skip_test:
        run_spice_tests(run_gan=run_gan, run_rnn=run_rnn)
    else:
        print("Skipping SPICE test (--skip-test)")
    '''
    # Stage 3: Accuracy evaluation
    run_accuracy_eval()

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
