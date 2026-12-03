## name: amirhossein hassani
## role: designer
# طراحی، تقسیم الگوریتم و پیاده‌سازی شبکه کد

## پروژه تشخیص ارقام دست‌نویس (Handwritten Digit Recognition)

**الگوریتم‌ها به ترتیب پیاده‌سازی:**

1. K-Nearest Neighbours (KNN)
    
2. Multi-Layer Perceptron (MLP)
    
3. Convolutional Neural Network (CNN)
    

---

# 1. ساختار کلی پروژه

## 1.1 تعریف مسئله

هدف، طراحی یک سیستم هوشمند برای تشخیص ارقام دست‌نویس و طبقه‌بندی تصاویر ورودی در یکی از ده کلاس صفر تا نه است.

- ورودی: تصویر خاکستری با ابعاد 28×28 پیکسل
    
- خروجی: یک کلاس از مجموعه `{0, 1, 2, ..., 9}`
    
- نوع مسئله: Supervised Multi-class Classification
    
- تعداد کلاس‌ها: 10
    

## 1.2 مشخصات داده

مطابق پیاده‌سازی موجود در مخزن GitHub:

|مشخصه|مقدار|
|---|---|
|ابعاد تصاویر|28×28|
|تعداد کلاس‌ها|10|
|داده آموزشی اولیه|59,999|
|داده آزمون|9,999|
|نوع داده تصاویر|uint8|
|محدوده پیکسل|0 تا 255|

ساختار فایل داده:

```
handwritten_digits_data.npz
```

آرایه‌های مورد استفاده:

```
train_images
train_labels
test_images
test_labels
```

## 1.3 تقسیم داده‌ها

تقسیم داده‌ها باید پیش از آموزش الگوریتم‌ها انجام شود.

|بخش|سهم از داده آموزشی|
|---|---|
|Training|70%|
|Validation|15%|
|Test|15%|

مجموعه Test رسمی موجود در فایل NPZ مستقل باقی می‌ماند و فقط برای ارزیابی نهایی استفاده می‌شود.

برای تنظیم مدل‌ها از Validation استفاده می‌شود.

نکته: اگر تقسیم Validation از داده آموزشی اولیه انجام شود، مجموعه آزمون رسمی نباید در انتخاب Hyperparameter دخالت داشته باشد.

---

# 2. تقسیم شبکه کد (Code Architecture)

ساختار پیشنهادی برای پیاده‌سازی:

## وظایف هر بخش

|بخش|مسئولیت|
|---|---|
|data_loader|بارگذاری داده‌ها|
|preprocessing|نرمال‌سازی و آماده‌سازی تصاویر|
|evaluation|محاسبه معیارهای ارزیابی|
|knn_model|پیاده‌سازی KNN|
|mlp_model|پیاده‌سازی MLP|
|cnn_model|پیاده‌سازی CNN|
|notebooks|اجرای آزمایش‌ها و نمایش نتایج|

---

# 3. بخش مشترک: آماده‌سازی داده‌ها

این بخش برای هر سه الگوریتم مشترک است.

### Cell 1 — Import Libraries

```
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

RANDOM_STATE = 42

DATA_PATH = Path("handwritten_digits_data.npz")
```

### Cell 2 — Load Dataset

```
if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

with np.load(DATA_PATH, allow_pickle=False) as data:
    train_images = data["train_images"]
    train_labels = data["train_labels"]

    test_images = data["test_images"]
    test_labels = data["test_labels"]

print("Training images:", train_images.shape)
print("Training labels:", train_labels.shape)

print("Test images:", test_images.shape)
print("Test labels:", test_labels.shape)
```

### Cell 3 — Validate Dataset

```
assert train_images.ndim == 3
assert test_images.ndim == 3

assert train_images.shape[1:] == (28, 28)
assert test_images.shape[1:] == (28, 28)

assert len(train_images) == len(train_labels)
assert len(test_images) == len(test_labels)

assert np.isfinite(train_images).all()
assert np.isfinite(test_images).all()

assert np.isin(train_labels, np.arange(10)).all()
assert np.isin(test_labels, np.arange(10)).all()

print("Dataset validation passed.")
```

### Cell 4 — Train and Validation Split

```
X_train, X_val, y_train, y_val = train_test_split(
    train_images,
    train_labels,
    test_size=0.15,
    random_state=RANDOM_STATE,
    stratify=train_labels
)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Official Test:", test_images.shape)
```

### Cell 5 — Preprocessing

```
X_train_norm = X_train.astype("float32") / 255.0
X_val_norm = X_val.astype("float32") / 255.0
X_test_norm = test_images.astype("float32") / 255.0

print("Minimum:", X_train_norm.min())
print("Maximum:", X_train_norm.max())
```

### Cell 6 — Display Sample Images

```
fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i], cmap="gray")
    ax.set_title(f"Label: {y_train[i]}")
    ax.axis("off")

plt.tight_layout()
plt.show()
```

---

# 4. الگوریتم اول: K-Nearest Neighbours (KNN)

## 4.1 طراحی الگوریتم

KNN یک الگوریتم یادگیری نظارت‌شده و مبتنی بر نمونه است.

در این الگوریتم، تصویر جدید با تصاویر موجود در مجموعه آموزشی مقایسه می‌شود. سپس نزدیک‌ترین نمونه‌ها انتخاب شده و کلاس غالب آن‌ها به‌عنوان خروجی تعیین می‌شود.

### مراحل الگوریتم

1. دریافت تصویر ورودی.
    
2. تبدیل تصویر 28×28 به بردار 784 بعدی.
    
3. محاسبه فاصله تصویر ورودی از نمونه‌های آموزشی.
    
4. انتخاب K همسایه نزدیک‌تر.
    
5. شمارش کلاس همسایه‌ها.
    
6. انتخاب کلاس دارای بیشترین رأی.
    
7. ارائه خروجی.
    

### تقسیم الگوریتم

|مرحله|وظیفه|
|---|---|
|Input|دریافت تصویر|
|Flatten|تبدیل ماتریس به بردار|
|Distance|محاسبه فاصله|
|Neighbour Selection|انتخاب K همسایه|
|Voting|رأی‌گیری|
|Prediction|تعیین رقم|

## 4.2 پیاده‌سازی KNN

### Cell 1 — Flatten Images

```
X_train_knn = X_train_norm.reshape(len(X_train_norm), -1)
X_val_knn = X_val_norm.reshape(len(X_val_norm), -1)
X_test_knn = X_test_norm.reshape(len(X_test_norm), -1)

print("Train:", X_train_knn.shape)
print("Validation:", X_val_knn.shape)
print("Test:", X_test_knn.shape)
```

خروجی مورد انتظار:

```
Train: (N, 784)
Validation: (N, 784)
Test: (9999, 784)
```

### Cell 2 — Import KNN

```
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

knn = KNeighborsClassifier(
    n_neighbors=5,
    metric="euclidean",
    weights="uniform",
    n_jobs=-1
)
```

### Cell 3 — Train Model

```
knn.fit(X_train_knn, y_train)

print("KNN training completed.")
```

### Cell 4 — Validation Prediction

```
knn_val_pred = knn.predict(X_val_knn)

print(
    "Validation Accuracy:",
    accuracy_score(y_val, knn_val_pred)
)
```

### Cell 5 — Optimising K

برای بررسی تأثیر تعداد همسایه‌ها، مقدار K از 1 تا 15 تغییر می‌کند.

```
k_values = range(1, 16)

train_scores = []
val_scores = []

for k in k_values:

    model = KNeighborsClassifier(
        n_neighbors=k,
        metric="euclidean",
        n_jobs=-1
    )

    model.fit(X_train_knn, y_train)

    train_pred = model.predict(X_train_knn)
    val_pred = model.predict(X_val_knn)

    train_scores.append(
        accuracy_score(y_train, train_pred)
    )

    val_scores.append(
        accuracy_score(y_val, val_pred)
    )

results_knn = pd.DataFrame({
    "K": list(k_values),
    "Train Accuracy": train_scores,
    "Validation Accuracy": val_scores
})

display(results_knn)
```

### Cell 6 — Plot Accuracy

```
plt.figure(figsize=(10, 5))

plt.plot(
    list(k_values),
    train_scores,
    marker="o",
    label="Train Accuracy"
)

plt.plot(
    list(k_values),
    val_scores,
    marker="s",
    label="Validation Accuracy"
)

plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Accuracy")
plt.title("KNN: Accuracy versus K")

plt.xticks(list(k_values))
plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

### Cell 7 — Select Best K

```
best_k = list(k_values)[
    np.argmax(val_scores)
]

print("Best K:", best_k)
```

### Cell 8 — Final KNN Model

```
knn_final = KNeighborsClassifier(
    n_neighbors=best_k,
    metric="euclidean",
    n_jobs=-1
)

knn_final.fit(X_train_knn, y_train)

knn_test_pred = knn_final.predict(X_test_norm.reshape(
    len(X_test_norm), -1
))
```

---

# 5. الگوریتم دوم: Multi-Layer Perceptron (MLP)

## 5.1 طراحی الگوریتم

MLP یک شبکه عصبی پیش‌خور (Feedforward Neural Network) است که از چند لایه نورونی تشکیل شده است.

برخلاف KNN، این الگوریتم در مرحله آموزش وزن‌ها و Biasهای شبکه را یاد می‌گیرد.

### معماری پیشنهادی

```
Input Layer
    |
    | 784 Neurons
    |
Hidden Layer 1
    |
    | 256 Neurons
    | ReLU
    | Dropout
    |
Hidden Layer 2
    |
    | 128 Neurons
    | ReLU
    | Dropout
    |
Output Layer
    |
    | 10 Neurons
    | Softmax
    |
Predicted Digit
```

### تقسیم الگوریتم

|بخش|وظیفه|
|---|---|
|Input|دریافت تصویر|
|Flatten|تبدیل تصویر به بردار|
|Dense 1|استخراج ویژگی‌ها|
|Activation|اعمال ReLU|
|Dropout|کاهش Overfitting|
|Dense 2|یادگیری ویژگی‌های پیچیده‌تر|
|Output|تولید 10 امتیاز کلاسی|
|Softmax|تبدیل امتیازها به احتمال|

## 5.2 پیاده‌سازی MLP

### Cell 1 — Import Libraries

```
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
```

### Cell 2 — Prepare Data

```
X_train_mlp = X_train_norm.reshape(
    len(X_train_norm), -1
)

X_val_mlp = X_val_norm.reshape(
    len(X_val_norm), -1
)

X_test_mlp = X_test_norm.reshape(
    len(X_test_norm), -1
)
```

### Cell 3 — Build MLP

```
mlp = make_pipeline(
    StandardScaler(),

    MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size=128,
        learning_rate_init=0.001,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=RANDOM_STATE
    )
)
```

### Cell 4 — Train Model

```
mlp.fit(X_train_mlp, y_train)

print("MLP training completed.")
```

### Cell 5 — Validation Prediction

```
mlp_val_pred = mlp.predict(X_val_mlp)

print(
    "MLP Validation Accuracy:",
    accuracy_score(y_val, mlp_val_pred)
)
```

### Cell 6 — Training Loss Curve

```
mlp_classifier = mlp.named_steps["mlpclassifier"]

plt.figure(figsize=(9, 5))

plt.plot(
    mlp_classifier.loss_curve_,
    label="Training Loss"
)

plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("MLP Learning Curve")

plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

### Cell 7 — Final MLP Prediction

```
mlp_test_pred = mlp.predict(X_test_mlp)
```

---

# 6. الگوریتم سوم: Convolutional Neural Network (CNN)

## 6.1 طراحی الگوریتم

CNN یک شبکه عصبی عمیق است که برای پردازش داده‌های ساختاریافته مانند تصاویر طراحی شده است.

برخلاف MLP، در CNN ساختار فضایی تصویر حفظ می‌شود و لایه‌های کانولوشن می‌توانند الگوهایی مانند خطوط، لبه‌ها و منحنی‌ها را استخراج کنند.

### معماری پیشنهادی

```
Input Image
28 × 28 × 1
      |
      v
Convolutional Layer
32 Filters, 3×3
      |
      v
ReLU
      |
      v
Max Pooling
2×2
      |
      v
Convolutional Layer
64 Filters, 3×3
      |
      v
ReLU
      |
      v
Max Pooling
2×2
      |
      v
Flatten
      |
      v
Dense Layer
128 Neurons
      |
      v
Dropout
      |
      v
Output Layer
10 Neurons
      |
      v
Softmax
      |
      v
Predicted Digit
```

### تقسیم الگوریتم

|مرحله|وظیفه|
|---|---|
|Input|دریافت تصویر|
|Convolution|استخراج ویژگی‌های تصویری|
|ReLU|ایجاد غیرخطی بودن|
|Pooling|کاهش ابعاد ویژگی‌ها|
|Flatten|تبدیل Feature Maps به بردار|
|Dense|طبقه‌بندی ویژگی‌ها|
|Dropout|کاهش Overfitting|
|Softmax|تعیین احتمال هر کلاس|

## 6.2 پیاده‌سازی CNN

### Cell 1 — Import Libraries

```
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
```

### Cell 2 — Reshape Images

CNN به ورودی چهار‌بعدی نیاز دارد:

```
(samples, height, width, channels)
```

```
X_train_cnn = X_train_norm[..., np.newaxis]
X_val_cnn = X_val_norm[..., np.newaxis]
X_test_cnn = X_test_norm[..., np.newaxis]

print("Train:", X_train_cnn.shape)
print("Validation:", X_val_cnn.shape)
print("Test:", X_test_cnn.shape)
```

### Cell 3 — Build CNN Architecture

```
cnn = models.Sequential([

    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(
        32,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ),

    layers.MaxPooling2D(
        pool_size=(2, 2)
    ),

    layers.Conv2D(
        64,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ),

    layers.MaxPooling2D(
        pool_size=(2, 2)
    ),

    layers.Flatten(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.3),

    layers.Dense(
        10,
        activation="softmax"
    )
])

cnn.summary()
```

### Cell 4 — Compile CNN

```
cnn.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)
```

### Cell 5 — Early Stopping

```
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)
```

### Cell 6 — Train CNN

```
history = cnn.fit(
    X_train_cnn,
    y_train,

    validation_data=(
        X_val_cnn,
        y_val
    ),

    epochs=30,
    batch_size=128,

    callbacks=[early_stopping],

    verbose=1
)
```

### Cell 7 — Plot Accuracy

```
plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.title("CNN Accuracy")

plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

### Cell 8 — Plot Loss

```
plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("CNN Loss")

plt.grid(alpha=0.3)
plt.legend()
plt.show()
```

### Cell 9 — Final CNN Prediction

```
cnn_probabilities = cnn.predict(
    X_test_cnn
)

cnn_test_pred = np.argmax(
    cnn_probabilities,
    axis=1
)
```

---

# 7. بخش مشترک: Evaluation

هدف این بخش مقایسه عملکرد سه الگوریتم با استفاده از معیارهای یکسان است.

## 7.1 معیارهای ارزیابی

|معیار|تعریف|
|---|---|
|Accuracy|نسبت پیش‌بینی‌های صحیح به کل نمونه‌ها|
|Precision|نسبت پیش‌بینی‌های مثبت صحیح به کل پیش‌بینی‌های مثبت|
|Recall|نسبت نمونه‌های مثبت شناسایی‌شده به کل نمونه‌های مثبت واقعی|
|F1-score|میانگین هارمونیک Precision و Recall|

برای مسئله چندکلاسه، از Macro Average استفاده می‌کنیم تا عملکرد تمام کلاس‌ها وزن یکسان داشته باشد.

## 7.2 Evaluation Function

```
def evaluate_model(y_true, y_pred, model_name):

    return {
        "Model": model_name,

        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "Precision": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "F1-score": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    }
```

## 7.3 Compare Three Models

```
results = []

results.append(
    evaluate_model(
        test_labels,
        knn_test_pred,
        "KNN"
    )
)

results.append(
    evaluate_model(
        test_labels,
        mlp_test_pred,
        "MLP"
    )
)

results.append(
    evaluate_model(
        test_labels,
        cnn_test_pred,
        "CNN"
    )
)

results_df = pd.DataFrame(results)

display(
    results_df.round(4)
)
```

## 7.4 Visual Comparison

```
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]

results_df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("KNN vs MLP vs CNN")
plt.ylabel("Score")
plt.ylim(0, 1.05)

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)

plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

## 7.5 Confusion Matrix

```
predictions = {
    "KNN": knn_test_pred,
    "MLP": mlp_test_pred,
    "CNN": cnn_test_pred
}

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 5)
)

for ax, (name, pred) in zip(
    axes,
    predictions.items()
):

    cm = confusion_matrix(
        test_labels,
        pred,
        labels=np.arange(10)
    )

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=np.arange(10)
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(name)

plt.tight_layout()
plt.show()
```

---

# 8. مقایسه طراحی سه الگوریتم

|ویژگی|KNN|MLP|CNN|
|---|---|---|---|
|نوع یادگیری|Supervised|Supervised|Supervised|
|ساختار|مبتنی بر فاصله|شبکه عصبی|شبکه کانولوشنی|
|استخراج ویژگی|مستقیم از پیکسل‌ها|یادگیری وزن‌ها|استخراج ویژگی فضایی|
|نیاز به Flatten|بله|بله|خیر|
|حفظ ساختار تصویر|خیر|خیر|بله|
|مرحله آموزش|ذخیره نمونه‌ها|بهینه‌سازی وزن‌ها|بهینه‌سازی فیلترها و وزن‌ها|
|پیچیدگی محاسباتی آموزش|کم|متوسط|زیاد|
|پیچیدگی پیش‌بینی|نسبتاً زیاد|کم|متوسط|
|مناسب تصاویر|قابل استفاده|قابل استفاده|بسیار مناسب|

# 9. تقسیم وظایف و شبکه کد نهایی

ترتیب اجرای پروژه:

```
                  Dataset
                     |
                     v
               Data Validation
                     |
                     v
               Data Splitting
                     |
                     v
                Normalization
                     |
          +----------+----------+
          |          |          |
          v          v          v
         KNN        MLP        CNN
          |          |          |
          v          v          v
       Distance   Dense      Convolution
       Calculation Layers       Layers
          |          |          |
          v          v          v
       Voting    Classification Classification
          |          |          |
          +----------+----------+
                     |
                     v
                  Evaluation
                     |
                     v
              Model Comparison
                     |
                     v
              Final Conclusion
```

## 9.1 ترتیب توسعه

|فاز|فعالیت|خروجی|
|---|---|---|
|1|Data Loading|داده آماده|
|2|Data Validation|داده معتبر|
|3|Preprocessing|تصاویر نرمال‌شده|
|4|KNN|مدل اول|
|5|MLP|مدل دوم|
|6|CNN|مدل سوم|
|7|Evaluation|جدول معیارها|
|8|Comparison|مقایسه عملکرد|
|9|Interpretation|تحلیل نتایج|

## 9.2 اصول طراحی آزمایش

1. تمام مدل‌ها باید از یک مجموعه داده آموزشی و یک مجموعه آزمون استفاده کنند.
    
2. داده آزمون رسمی نباید در تنظیم Hyperparameter استفاده شود.
    
3. برای KNN، مقدار K باید با Validation انتخاب شود.
    
4. برای MLP، معماری، تعداد Epoch و نرخ یادگیری باید قابل تنظیم باشند.
    
5. برای CNN، تعداد فیلترها، اندازه Kernel و Batch Size باید مشخص باشند.
    
6. معیارهای ارزیابی باید برای هر سه الگوریتم یکسان باشند.
    
7. نتایج باید با اعداد واقعی اجرای مدل ثبت شوند؛ نباید عملکرد هیچ مدلی از پیش فرض شود.
    

## 9.3 نتیجه مورد انتظار

هدف نهایی، مقایسه سه رویکرد متفاوت برای تشخیص ارقام دست‌نویس است:

- KNN به‌عنوان الگوریتم مبتنی بر شباهت نمونه‌ها.
    
- MLP به‌عنوان شبکه عصبی مبتنی بر یادگیری روابط غیرخطی.
    
- CNN به‌عنوان شبکه عصبی تخصصی پردازش تصاویر.
    

انتظار نظری این است که CNN به دلیل حفظ ساختار فضایی تصاویر و استخراج ویژگی‌های محلی، ظرفیت مناسبی برای این مسئله داشته باشد. بااین‌حال، برتری واقعی باید با نتایج آزمایش و ارزیابی روی Test مشخص شود.

