# Semantic Segmentation: U-Net and FCN

Semantic segmentation in TensorFlow/Keras comparing U-Net and FCN models, with Cross-Entropy and Dice loss, trained on the Pascal VOC 2012 dataset.

## 📌 About the Project

This project explores how model architecture and loss function affect pixel-wise image classification. A compact U-Net with skip connections is trained with two different loss functions, and an FCN-8s style network is trained for comparison. All models classify every pixel of an image into one of 21 classes.

## ✨ What's Inside

- **U-Net with Cross-Entropy loss:** encoder-decoder with skip connections
- **U-Net with Dice loss:** custom overlap-based loss function
- **FCN (FCN-8s style):** deeper encoder with bilinear up-sampling and skip additions
- **Custom data loader:** loads VOC images and converts RGB masks to class IDs
- **Visualizations:** input image, ground-truth mask and predicted mask for every model

## 📂 Dataset

| Dataset | Description | Train / Validation |
|---|---|---|
| Pascal VOC 2012 (Segmentation) | 20 object classes + background (21 classes) | 1,464 / 1,449 |

- Images are resized to 128×128 and normalised to [0, 1].
- Masks are resized with nearest-neighbour interpolation and mapped from the VOC colour map to class IDs.
- Void pixels (label 255) are reassigned to background (class 0).
- The dataset is downloaded automatically using `kagglehub`.

## 🧠 Models

| Property | U-Net | FCN |
|---|---|---|
| Parameters | 472,213 | 9,431,935 |
| Encoder depth | 2 blocks + bottleneck | 4 blocks + bottleneck |
| Feature fusion | Concatenation (skip connections) | Addition of class-score maps |
| Up-sampling | UpSampling2D | Bilinear interpolation |

**Training setup:** Adam optimizer, learning rate 1e-4, batch size 4, 30 epochs, metric: pixel accuracy.

## 📊 Results

| Experiment | Train Acc. | Val Acc. | Val Loss |
|---|---|---|---|
| U-Net + Cross-Entropy | 0.7625 | 0.7529 | 0.9710 |
| U-Net + Dice loss | 0.7548 | 0.7477 | 0.9595 |
| FCN + Cross-Entropy | 0.8522 | 0.7615 | 1.0159 |

The FCN reached the highest validation accuracy (0.7682) during training.

## 💡 Key Takeaways

- The FCN achieved the best accuracy, mainly because it has about 20× more parameters than the U-Net.
- The U-Net with Dice loss collapsed to predicting only background, so its loss and accuracy stayed constant from the first epoch.
- The FCN overfits: training loss keeps falling while validation loss rises in the final epochs.
- Pixel accuracy of about 75% is largely the share of background pixels, so it does not reflect true segmentation quality.

## 🔭 Future Improvements

- Report mIoU and per-class Dice instead of only pixel accuracy
- Combine Cross-Entropy with Dice loss or use class weights
- Use a deeper U-Net and higher input resolution
- Add data augmentation, shuffling and early stopping
- Try pre-trained encoders (VGG16, ResNet, MobileNet)

## 🛠️ Tech Stack

Python · TensorFlow · Keras · NumPy · Pillow · Matplotlib · kagglehub

## 📁 Project Structure

```
├── Semantic_Segmentation_UNet_vs_FCN_VOC2012.ipynb
├── Semantic_Segmentation_UNet_FCN_Report.pdf
└── README.md
```

## 🚀 How to Run

1. Open `Semantic_Segmentation_UNet_vs_FCN_VOC2012.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → GPU**.
3. Click **Runtime → Run all**.

The dataset (about 3.5 GB) downloads automatically through `kagglehub`.

## 📄 Report

See [the full report](https://github.com/FaizanTariq27/semantic-segmentation-unet-fcn/blob/main/Semantic_Segmentation_UNet_FCN_Report.pdf) for details.

## 👤 Author

Faizan Tariq, Computer Science

## 📜 Usage

You can use this project for educational purposes.
