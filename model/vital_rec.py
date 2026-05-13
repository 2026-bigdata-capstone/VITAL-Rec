"""VITAL-Rec (Vision-Image-Text Aligned Latent Recommender).

Two-tower multimodal rating prediction: RoBERTa + ViT features with gated fusion.
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    Activation,
    Add,
    Concatenate,
    Dense,
    Dot,
    Dropout,
    Embedding,
    Flatten,
    Input,
    Lambda,
    LayerNormalization,
    Multiply,
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2 as l2_regularizer


def _get_l2(model_cfg):
    value = float(model_cfg.get("l2", 0.0) or 0.0)
    if value <= 0.0:
        return None
    return l2_regularizer(value)


def _dense_norm_block(x, dim, dropout, regularizer, name, activation="relu"):
    x = Dense(
        dim,
        use_bias=False,
        kernel_regularizer=regularizer,
        name=f"{name}_dense",
    )(x)
    x = LayerNormalization(name=f"{name}_ln")(x)
    x = Activation(activation, name=f"{name}_{activation}")(x)
    if dropout > 0.0:
        x = Dropout(dropout, name=f"{name}_dropout")(x)
    return x


def _residual_block(x, dim, dropout, regularizer, name, activation="relu"):
    shortcut = x
    if x.shape[-1] != dim:
        shortcut = Dense(
            dim,
            use_bias=False,
            kernel_regularizer=regularizer,
            name=f"{name}_shortcut",
        )(shortcut)

    y = _dense_norm_block(x, dim, dropout, regularizer, f"{name}_ff1", activation)
    y = Dense(
        dim,
        use_bias=False,
        kernel_regularizer=regularizer,
        name=f"{name}_ff2_dense",
    )(y)
    y = LayerNormalization(name=f"{name}_ff2_ln")(y)
    x = Add(name=f"{name}_add")([shortcut, y])
    return Activation(activation, name=f"{name}_out")(x)


def _project_feature(x, projection_dim, dropout, regularizer, name, activation):
    x = LayerNormalization(name=f"{name}_input_ln")(x)
    return _dense_norm_block(
        x,
        projection_dim,
        dropout,
        regularizer,
        name,
        activation,
    )


def _gated_modal_fusion(text_vec, image_vec, projection_dim, regularizer, name):
    gate_source = Concatenate(name=f"{name}_gate_source")([text_vec, image_vec])
    gate = Dense(
        projection_dim,
        activation="sigmoid",
        kernel_regularizer=regularizer,
        name=f"{name}_gate",
    )(gate_source)
    text_weighted = Multiply(name=f"{name}_text_weighted")([text_vec, gate])
    inv_gate = Lambda(lambda value: 1.0 - value, name=f"{name}_inv_gate")(gate)
    image_weighted = Multiply(name=f"{name}_image_weighted")([image_vec, inv_gate])
    return Add(name=f"{name}_fused")([text_weighted, image_weighted])


def _build_tower(id_emb, text_input, image_input, model_cfg, prefix):
    projection_dim = int(model_cfg.get("projection_dim", 128))
    dropout = float(model_cfg.get("dropout", 0.0) or 0.0)
    activation = model_cfg.get("activation", "relu")
    regularizer = _get_l2(model_cfg)
    tower_dims = model_cfg.get("tower_dims") or model_cfg.get("mlp_dims", [128, 64])

    text_proj = _project_feature(
        text_input,
        projection_dim,
        dropout,
        regularizer,
        f"{prefix}_text_project",
        activation,
    )
    image_proj = _project_feature(
        image_input,
        projection_dim,
        dropout,
        regularizer,
        f"{prefix}_image_project",
        activation,
    )
    multimodal = _gated_modal_fusion(
        text_proj,
        image_proj,
        projection_dim,
        regularizer,
        f"{prefix}_modality",
    )

    id_proj = Dense(
        projection_dim,
        use_bias=False,
        kernel_regularizer=regularizer,
        name=f"{prefix}_id_project",
    )(id_emb)
    id_proj = LayerNormalization(name=f"{prefix}_id_ln")(id_proj)
    id_context = Multiply(name=f"{prefix}_id_context")([id_proj, multimodal])

    x = Concatenate(name=f"{prefix}_tower_input")([id_proj, multimodal, id_context])
    for idx, dim in enumerate(tower_dims, start=1):
        x = _residual_block(
            x,
            int(dim),
            dropout,
            regularizer,
            f"{prefix}_tower_block_{idx}",
            activation,
        )
    return x, id_proj


def build_model(n_users, n_items, cfg):
    model_cfg = cfg["model"]
    embedding_dim = int(model_cfg["embedding_dim"])
    fusion_dims = model_cfg.get("fusion_dims", [128, 64])
    dropout = float(model_cfg.get("dropout", 0.0) or 0.0)
    activation = model_cfg.get("activation", "relu")
    regularizer = _get_l2(model_cfg)

    user_id_input = Input(shape=(), name="user_id")
    item_id_input = Input(shape=(), name="item_id")
    review_roberta_input = Input(shape=(768,), name="review_roberta")
    review_vit_input = Input(shape=(768,), name="review_vit")
    item_roberta_input = Input(shape=(768,), name="item_roberta")
    item_vit_input = Input(shape=(768,), name="item_vit")

    user_emb = Embedding(
        n_users,
        embedding_dim,
        embeddings_regularizer=regularizer,
        name="user_embedding",
    )(user_id_input)
    user_emb = Flatten(name="user_embedding_flatten")(user_emb)

    item_emb = Embedding(
        n_items,
        embedding_dim,
        embeddings_regularizer=regularizer,
        name="item_embedding",
    )(item_id_input)
    item_emb = Flatten(name="item_embedding_flatten")(item_emb)

    user_tower, user_id_proj = _build_tower(
        user_emb,
        review_roberta_input,
        review_vit_input,
        model_cfg,
        "user",
    )
    item_tower, item_id_proj = _build_tower(
        item_emb,
        item_roberta_input,
        item_vit_input,
        model_cfg,
        "item",
    )

    tower_product = Multiply(name="tower_product")([user_tower, item_tower])
    tower_abs_diff = Lambda(
        lambda tensors: tf.abs(tensors[0] - tensors[1]),
        name="tower_abs_diff",
    )([user_tower, item_tower])
    id_product = Multiply(name="id_product")([user_id_proj, item_id_proj])
    id_dot = Dot(axes=1, name="id_dot")([user_id_proj, item_id_proj])
    fusion = Concatenate(name="fusion")(
        [user_tower, item_tower, tower_product, tower_abs_diff, id_product, id_dot]
    )

    x = fusion
    for idx, dim in enumerate(fusion_dims, start=1):
        x = _residual_block(
            x,
            int(dim),
            dropout,
            regularizer,
            f"fusion_block_{idx}",
            activation,
        )

    output = Dense(1, activation="linear", name="rating")(x)

    model = Model(
        inputs=[
            user_id_input,
            item_id_input,
            review_roberta_input,
            review_vit_input,
            item_roberta_input,
            item_vit_input,
        ],
        outputs=output,
        name="VITAL-Rec",
    )
    return model


def train_model(model, x_train, y_train, x_val, y_val, cfg, early_stopping):
    train_cfg = cfg["training"]

    history = model.fit(
        x=x_train,
        y=y_train,
        validation_data=(x_val, y_val),
        epochs=train_cfg["epochs"],
        batch_size=train_cfg["batch_size"],
        callbacks=[early_stopping],
    )
    return history
