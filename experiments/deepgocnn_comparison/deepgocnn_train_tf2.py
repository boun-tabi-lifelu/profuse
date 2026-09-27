#!/usr/bin/env python
"""DeepGOCNN training, paper version (deepgoplus.py @ 7fb4af4), ported to TF 2.15.

Model, data encoding, split, optimiser, loss, batch size, early stopping and
checkpointing are exactly those of the 2019 script. Only API-level changes:

* TF1 ``ConfigProto``/``Session`` -> ``tf.config.experimental.set_memory_growth``;
* ``Adam(lr=...)`` -> ``Adam(learning_rate=...)``; ``fit_generator`` -> ``fit``;
* the ad-hoc iterator becomes a ``keras.utils.Sequence`` yielding the same
  batches in the same order (``shuffle=False``: the 2019 iterator walked the
  seed-0-permuted training frame sequentially every epoch);
* the 2019 script predicted on the *validation* generator and had the
  prediction-saving block commented out; we predict on the test set and save
  ``labels``/``preds`` like the released ``predictions.pkl``;
* optional ``--tf-seed`` (the original sets no TF seed).
"""

import logging
import math
import os
import random
import sys
from pathlib import Path

import click as ck
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Concatenate, Conv1D, Dense, Flatten, Input, MaxPooling1D
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence

DEEPGOPLUS_2019 = Path.home() / "deepgo" / "deepgoplus-2019"
sys.path.insert(0, str(DEEPGOPLUS_2019))
from aminoacids import MAXLEN, to_onehot  # noqa: E402

logging.basicConfig(level=logging.INFO)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)


def create_model(nb_classes, params):
    inp_hot = Input(shape=(MAXLEN, 21), dtype=np.float32)
    kernels = range(8, params["max_kernel"], 8)
    nets = []
    for i in range(len(kernels)):
        conv = Conv1D(
            filters=params["nb_filters"],
            kernel_size=kernels[i],
            padding="valid",
            name="conv_" + str(i),
            kernel_initializer=params["initializer"])(inp_hot)
        pool = MaxPooling1D(pool_size=MAXLEN - kernels[i] + 1, name="pool_" + str(i))(conv)
        flat = Flatten(name="flat_" + str(i))(pool)
        nets.append(flat)
    net = Concatenate(axis=1)(nets)
    for i in range(params["dense_depth"]):
        net = Dense(nb_classes, activation="relu", name="dense_" + str(i))(net)
    output = Dense(nb_classes, activation="sigmoid", name="dense_out")(net)
    model = Model(inputs=inp_hot, outputs=output)
    model.summary()
    model.compile(optimizer=params["optimizer"], loss=params["loss"])
    return model


def load_data(data_file, split):
    df = pd.read_pickle(data_file)
    n = len(df)
    index = np.arange(n)
    train_n = int(n * split)
    np.random.seed(seed=0)
    np.random.shuffle(index)
    return df.iloc[index[:train_n]], df.iloc[index[train_n:]]


class DFGenerator(Sequence):
    def __init__(self, df, terms_dict, nb_classes, batch_size, annotations_column):
        super().__init__()
        self.df = df
        self.size = len(df)
        self.terms_dict = terms_dict
        self.nb_classes = nb_classes
        self.batch_size = batch_size
        self.col = annotations_column

    def __len__(self):
        return int(math.ceil(self.size / self.batch_size))

    def __getitem__(self, idx):
        batch_index = np.arange(idx * self.batch_size, min(self.size, (idx + 1) * self.batch_size))
        df = self.df.iloc[batch_index]
        data_onehot = np.zeros((len(df), MAXLEN, 21), dtype=np.float32)
        labels = np.zeros((len(df), self.nb_classes), dtype=np.int32)
        for i, (seq, annots) in enumerate(zip(df["sequences"].values, df[self.col].values)):
            data_onehot[i] = to_onehot(seq)
            for t_id in annots:
                j = self.terms_dict.get(t_id)
                if j is not None:
                    labels[i, j] = 1
        return data_onehot, labels


@ck.command()
@ck.option("--train-data-file", required=True)
@ck.option("--test-data-file", required=True)
@ck.option("--terms-file", required=True)
@ck.option("--out-dir", required=True)
@ck.option("--split", default=0.9)
@ck.option("--batch-size", default=128)
@ck.option("--epochs", default=1024)
@ck.option("--patience", default=6)
@ck.option("--annotations-column", default="annotations")
@ck.option("--load-model", "load_model_file", default=None,
           help="skip training and predict with this .h5 (the 2019 --load flag)")
@ck.option("--tf-seed", default=None, type=int)
def cli(train_data_file, test_data_file, terms_file, out_dir, split, batch_size, epochs,
        patience, annotations_column, load_model_file, tf_seed):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if tf_seed is not None:
        random.seed(tf_seed)
        tf.random.set_seed(tf_seed)
        os.environ["PYTHONHASHSEED"] = str(tf_seed)
    params = {
        "max_kernel": 129,
        "initializer": "glorot_normal",
        "dense_depth": 0,
        "nb_filters": 512,
        "optimizer": Adam(learning_rate=3e-4),
        "loss": "binary_crossentropy",
    }
    logging.info("Params: %s", params)

    terms = pd.read_pickle(terms_file)["terms"].values.flatten()
    terms_dict = {v: i for i, v in enumerate(terms)}
    nb_classes = len(terms)
    train_df, valid_df = load_data(train_data_file, split)
    test_df = pd.read_pickle(test_data_file)
    model_file = str(out / "model.h5")

    if load_model_file:
        model = load_model(load_model_file)
    else:
        model = create_model(nb_classes, params)
        logging.info("Training data size: %d", len(train_df))
        logging.info("Validation data size: %d", len(valid_df))
        train_gen = DFGenerator(train_df, terms_dict, nb_classes, batch_size, annotations_column)
        valid_gen = DFGenerator(valid_df, terms_dict, nb_classes, batch_size, annotations_column)
        model.fit(
            train_gen,
            epochs=epochs,
            validation_data=valid_gen,
            shuffle=False,
            verbose=2,
            max_queue_size=batch_size,
            workers=12,
            callbacks=[
                CSVLogger(str(out / "training.csv")),
                ModelCheckpoint(filepath=model_file, verbose=1, save_best_only=True),
                EarlyStopping(monitor="val_loss", patience=patience, verbose=1),
            ])
        model = load_model(model_file)

    test_gen = DFGenerator(test_df, terms_dict, nb_classes, batch_size, annotations_column)
    loss = model.evaluate(test_gen, verbose=2)
    logging.info("Test loss %f", loss)
    preds = model.predict(test_gen, verbose=2)

    test_labels = np.zeros((len(test_df), nb_classes), dtype=np.int32)
    for i, annots in enumerate(test_df[annotations_column].values):
        for go_id in annots:
            if go_id in terms_dict:
                test_labels[i, terms_dict[go_id]] = 1
    test_df = test_df.copy()
    test_df["labels"] = list(test_labels)
    test_df["preds"] = list(preds)
    test_df.to_pickle(out / "predictions.pkl")
    logging.info("Saved %s", out / "predictions.pkl")


if __name__ == "__main__":
    cli()
