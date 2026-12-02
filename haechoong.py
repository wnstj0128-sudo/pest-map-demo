import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras as keras


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "sample_pest_sns.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MAX_TOKENS = 2000
SEQ_LEN = 32
EPOCHS = 80
RANDOM_SEED = 42
KOREAN_PARTICLES = [
    "으로부터",
    "로부터",
    "에서",
    "에게",
    "한테",
    "께서",
    "처럼",
    "보다",
    "까지",
    "부터",
    "으로",
    "라고",
    "이라고",
    "이나",
    "나",
    "이나마",
    "와",
    "과",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "에",
    "의",
    "도",
    "만",
    "로",
]

PEST_WORDS = {
    "bedbug": "빈대",
    "cockroach": "바퀴벌레",
    "lovebug": "러브버그",
    "mosquito": "모기",
    "tick": "진드기",
    "wasp": "말벌",
}

PEST_ALIASES = {
    "bedbug": ["빈대", "베드버그", "bedbug", "bed bug", "bedbugs"],
    "cockroach": ["바퀴벌레", "바퀴벌래", "바퀴 벌레", "cockroach", "cockroaches", "roach", "roaches"],
    "lovebug": ["러브버그", "러브 버그", "러브 벌레", "lovebug", "love bug"],
    "mosquito": ["모기", "mosquito", "mosquitoes", "mossquito"],
    "tick": ["진드기", "tick", "ticks", "mite"],
    "wasp": ["말벌", "장수말벌", "벌집", "wasp", "hornet", "bee hive"],
}

TEXT_REPLACEMENTS = {
    "바퀴벌래": "바퀴벌레",
    "바퀴 벌레": "바퀴벌레",
    "러브 버그": "러브버그",
    "러브벌레": "러브버그",
    "베드 버그": "베드버그",
    "bed bug": "bedbug",
    "love bug": "lovebug",
}

DEFAULT_LOCATIONS = [
    "천안",
    "천안아산역",
    "수원역",
    "홍대입구역",
    "서울숲",
    "강남역",
    "잠실역",
    "광화문",
]


def normalize_user_text(text):
    normalized = str(text or "").lower()
    for source, target in TEXT_REPLACEMENTS.items():
        normalized = normalized.replace(source, target)
    for label, aliases in PEST_ALIASES.items():
        canonical = PEST_WORDS[label]
        for alias in sorted(aliases, key=len, reverse=True):
            normalized = normalized.replace(alias.lower(), f" {canonical} ")
    return " ".join(normalized.split())


def strip_korean_particles(text):
    cleaned_tokens = []
    for raw_token in normalize_user_text(text).split():
        token = raw_token.strip(".,!?;:()[]{}\"'")
        changed = True
        while changed:
            changed = False
            for particle in KOREAN_PARTICLES:
                if len(token) > len(particle) + 1 and token.endswith(particle):
                    token = token[: -len(particle)]
                    changed = True
                    break
        if token:
            cleaned_tokens.append(token)
    return " ".join(cleaned_tokens)


def stratified_split(df, test_ratio=0.2):
    rng = np.random.default_rng(RANDOM_SEED)
    train_parts = []
    val_parts = []

    for _, group in df.groupby("pest_label"):
        indexes = group.index.to_numpy()
        rng.shuffle(indexes)
        val_size = max(1, int(round(len(indexes) * test_ratio)))
        val_parts.append(df.loc[indexes[:val_size]])
        train_parts.append(df.loc[indexes[val_size:]])

    train_df = pd.concat(train_parts).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    val_df = pd.concat(val_parts).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return train_df, val_df


def oversample_classes(df):
    max_count = int(df["pest_label"].value_counts().max())
    balanced = []
    for label, group in df.groupby("pest_label"):
        balanced.append(group.sample(n=max_count, replace=True, random_state=RANDOM_SEED))
    return pd.concat(balanced).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


def augment_pest_reports(df):
    rows = []
    known_locations = [x for x in df["location"].dropna().unique().tolist() if str(x).strip()]
    locations = sorted(set(DEFAULT_LOCATIONS + known_locations))
    korean_templates = [
        "{location}에 {pest}이 있습니다.",
        "{location}에서 {pest}이 있습니다.",
        "{location} 근처에 {pest}이 보여요.",
        "{location} 주변에 {pest}이 출현했습니다.",
        "{location}에 {pest} 신고합니다.",
        "{location}에서 {pest} 때문에 불편합니다.",
        "{location}에서{pest}봤어요.",
        "{location}{pest}많음.",
        "{pest}가 {location}에 많습니다.",
    ]
    english_templates = [
        "{pest} near {location}",
        "{pest} found at {location}",
        "many {pest} around {location}",
    ]

    for label, pest in PEST_WORDS.items():
        for location in locations:
            for template in korean_templates:
                rows.append(
                    {
                        "text": template.format(location=location, pest=pest),
                        "pest_label": label,
                        "location": location,
                        "is_real": 1,
                    }
                )
            for alias in PEST_ALIASES[label]:
                for template in english_templates if re_is_ascii(alias) else korean_templates[:3]:
                    rows.append(
                        {
                            "text": template.format(location=location, pest=alias),
                            "pest_label": label,
                            "location": location,
                            "is_real": 1,
                        }
                    )

    negative_templates = [
        "{location}에서 점심을 먹었습니다.",
        "{location} 근처 날씨가 좋습니다.",
        "{pest} 뉴스를 읽었지만 현장 신고는 아닙니다.",
        "{pest} 영화 제목을 봤습니다.",
        "{pest} 방제 교육 자료를 찾고 있습니다.",
    ]
    for location in locations:
        for label, pest in PEST_WORDS.items():
            for template in negative_templates:
                rows.append(
                    {
                        "text": template.format(location=location, pest=pest),
                        "pest_label": "none",
                        "location": "",
                        "is_real": 0,
                    }
                )

    augmented = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    return augmented.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


def re_is_ascii(value):
    return all(ord(char) < 128 for char in str(value))


def build_model(num_labels):
    model = keras.Sequential(
        [
            keras.Input(shape=(SEQ_LEN,), dtype="int32", name="tokens"),
            keras.layers.Embedding(MAX_TOKENS, 48),
            keras.layers.GlobalAveragePooling1D(),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.15),
            keras.layers.Dense(num_labels, activation="softmax", name="pest_class"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.003),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate(name, model, x, y, labels):
    probs = model.predict(x, verbose=0)
    preds = probs.argmax(axis=1)
    accuracy = float((preds == y).mean())
    print(f"{name}_accuracy={accuracy:.4f} correct={(preds == y).sum()}/{len(y)}")
    for idx, label in enumerate(labels):
        mask = y == idx
        class_acc = float((preds[mask] == y[mask]).mean()) if mask.any() else 0.0
        print(f"  {label}: count={int(mask.sum())} acc={class_acc:.4f} pred_count={int((preds == idx).sum())}")
    return {
        "name": name,
        "accuracy": accuracy,
        "correct": int((preds == y).sum()),
        "total": int(len(y)),
        "perClass": {
            label: {
                "count": int((y == idx).sum()),
                "accuracy": float((preds[y == idx] == y[y == idx]).mean()) if (y == idx).any() else 0.0,
                "predicted": int((preds == idx).sum()),
            }
            for idx, label in enumerate(labels)
        },
    }


def main():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["text", "pest_label"]).copy()
    df["model_text"] = df["text"].map(strip_korean_particles)
    labels = sorted(df["pest_label"].unique().tolist())
    label_to_lid = {label: i for i, label in enumerate(labels)}

    train_df, val_df = stratified_split(df)
    train_df = augment_pest_reports(train_df)
    balanced_train_df = oversample_classes(train_df)

    print("original_counts")
    print(df["pest_label"].value_counts().sort_index().to_string())
    print("balanced_train_counts")
    print(balanced_train_df["pest_label"].value_counts().sort_index().to_string())

    vectorizer = keras.layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_mode="int",
        output_sequence_length=SEQ_LEN,
        standardize="lower_and_strip_punctuation",
    )
    balanced_train_df["model_text"] = balanced_train_df["text"].map(strip_korean_particles)
    val_df["model_text"] = val_df["text"].map(strip_korean_particles)

    vectorizer.adapt(balanced_train_df["model_text"].astype(str).values)

    x_train = vectorizer(balanced_train_df["model_text"].astype(str).values).numpy().astype("int32")
    y_train = balanced_train_df["pest_label"].map(label_to_lid).astype("int32").values
    x_val = vectorizer(val_df["model_text"].astype(str).values).numpy().astype("int32")
    y_val = val_df["pest_label"].map(label_to_lid).astype("int32").values
    x_all = vectorizer(df["model_text"].astype(str).values).numpy().astype("int32")
    y_all = df["pest_label"].map(label_to_lid).astype("int32").values

    model = build_model(len(labels))
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=12,
            restore_best_weights=True,
        )
    ]
    model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=32,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )

    validation_metrics = evaluate("validation", model, x_val, y_val, labels)
    full_metrics = evaluate("full_dataset", model, x_all, y_all, labels)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    (MODEL_DIR / "pest_model.tflite").write_bytes(tflite_model)

    vocab = vectorizer.get_vocabulary()
    (MODEL_DIR / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (MODEL_DIR / "label_map.json").write_text(
        json.dumps({str(v): k for k, v in label_to_lid.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (MODEL_DIR / "model_metrics.json").write_text(
        json.dumps(
            {
                "validation": validation_metrics,
                "fullDataset": full_metrics,
                "maxTokens": MAX_TOKENS,
                "sequenceLength": SEQ_LEN,
                "epochs": EPOCHS,
                "preprocessing": "조사 제거, 오타/띄어쓰기/영어 해충명 보정",
                "augmentation": "장소+해충 템플릿, 영어 별칭, 붙여쓰기, none 부정 예시, 클래스 오버샘플링",
                "classCounts": df["pest_label"].value_counts().sort_index().to_dict(),
                "balancedTrainCounts": balanced_train_df["pest_label"].value_counts().sort_index().to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Done: created models/pest_model.tflite, models/vocab.json, models/label_map.json, models/model_metrics.json")


if __name__ == "__main__":
    main()
