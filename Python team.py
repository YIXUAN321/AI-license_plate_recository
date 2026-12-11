import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

CLASS_NAMES = [str(i) for i in range(10)] + [
    chr(c) for c in range(ord('A'), ord('Z') + 1)
]

CHAR_TO_LABEL = {name: idx for idx, name in enumerate(CLASS_NAMES)}

IMG_SIZE = 32
RAW_ROOT = "raw_data"
RANDOM_STATE = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

def load_and_clean_image(img_path):

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    mean_val = np.mean(img)
    if mean_val < 10 or mean_val > 245:
        return None


    img = img[..., np.newaxis]
    return img


def augment_image(img):

    aug = img.astype(np.float32)
    factor = np.random.uniform(0.85, 1.15)
    aug = aug * factor

    aug = np.clip(aug, 0, 255)
    return aug.astype(np.uint8)


def load_raw_data():

    X_all = []
    y_all = []

    for char_name in CLASS_NAMES:
        char_dir = os.path.join(RAW_ROOT, char_name)

        if not os.path.isdir(char_dir):
            raise FileNotFoundError(f"Missing folder: {char_dir}")

        label = CHAR_TO_LABEL[char_name]

        for file in os.listdir(char_dir):
            path = os.path.join(char_dir, file)
            img = load_and_clean_image(path)

            if img is None:
                print(f"Skip ring chart: {path}")
                continue

            X_all.append(img)
            y_all.append(label)

    X_all = np.array(X_all, dtype=np.uint8)
    y_all = np.array(y_all, dtype=np.int64)

    return X_all, y_all


def split_data(X, y):

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=TEST_RATIO,
        stratify=y,
        random_state=RANDOM_STATE
    )

    val_size = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_size,
        stratify=y_trainval,
        random_state=RANDOM_STATE
    )

    return X_train, y_train, X_val, y_val, X_test, y_test


def add_augmentation(X_train, y_train):

    X_aug = []
    y_aug = []

    for img, label in zip(X_train, y_train):
        X_aug.append(augment_image(img))
        y_aug.append(label)

    X_aug = np.array(X_aug, dtype=np.uint8)
    y_aug = np.array(y_aug, dtype=np.int64)

    X_train_new = np.concatenate([X_train, X_aug], axis=0)
    y_train_new = np.concatenate([y_train, y_aug], axis=0)

    return X_train_new, y_train_new


def load_data():

    X_all, y_all = load_raw_data()

    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X_all, y_all)

    X_train, y_train = add_augmentation(X_train, y_train)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "CLASS_NAMES": CLASS_NAMES
    }


if __name__ == "__main__":
    data = load_data()

    print("===== 数据检查 =====")
    print("X_train:", data["X_train"].shape, data["X_train"].dtype)
    print("y_train:", data["y_train"].shape)
    print("X_val:", data["X_val"].shape)
    print("y_val:", data["y_val"].shape)
    print("X_test:", data["X_test"].shape)
    print("y_test:", data["y_test"].shape)
    print("CLASS_NAMES:", data["CLASS_NAMES"])

    for name, y in [
        ("train", data["y_train"]),
        ("val", data["y_val"]),
        ("test", data["y_test"])
    ]:
        print(f"\n[{name}]")
        for i, c in enumerate(CLASS_NAMES):
            print(f"{c}: {np.sum(y == i)}")