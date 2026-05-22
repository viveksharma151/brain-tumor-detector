# Brain Scan Analyzer - Brain Tumor Classifier in PyTorch

This is a deep learning project I built to classify MRI brain scans into four categories: Glioma, Meningioma, Pituitary Tumor, or No Tumor. 

I used transfer learning with a pre-trained **ResNet-18** model in PyTorch and deployed it to a nice, dark-themed Streamlit dashboard.

Live demo → **[brain-tumor-detector.streamlit.app](https://brain-tumor-detector.streamlit.app)** *(or whichever Streamlit URL you generated)*

---

## What it does
- Upload a brain MRI scan image (T1/T2 weighted format)
- Runs the PyTorch model forward pass to classify the scan
- Shows probability metrics via clean Plotly gauge and horizontal bar charts
- Includes quick information cards about what each tumor type means
- Tracks diagnosis history within the session (breakdown pie chart + timeline)

---

## Tech Stack
- **PyTorch** — deep learning framework (dataset loading, loss optimization, models)
- **Torchvision** — for importing pre-trained ResNet-18 and applying custom data transforms
- **Streamlit** — dashboard interface (dark-mode theme with glassmorphic layout)
- **Plotly** — horizontal probability bar charts and gauge gauges
- **PIL & NumPy** — image processing

---

## Running Locally

Clone the project:
```bash
git clone https://github.com/viveksharma151/brain-tumor-detector.git
cd brain-tumor-detector
```

Initialize your virtual environment (recommended):
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux
```

Install requirements:
```bash
pip install -r requirements.txt
```

Launch the Streamlit app:
```bash
streamlit run app.py
```

*Note: The app runs in fallback mode using the baseline weights if you haven't loaded custom trained weights yet.*

---

## Training Your Own Model

If you want to train this model on a custom dataset (like the Brain Tumor MRI Dataset on Kaggle):

1. Put your images in a folder structured like this inside the project folder:
   ```
   dataset/
   ├── train/
   │   ├── glioma/
   │   ├── meningioma/
   │   ├── no_tumor/
   │   └── pituitary/
   └── val/
       ├── glioma/
       ├── ...
   ```
2. Run the training script:
   ```bash
   python train.py
   ```
3. Once training completes, it will save the best weights to `tumor_model.pth` and save the curves to `training_curves.png`.
4. Just drop `tumor_model.pth` in the root folder, and the Streamlit app will load your custom weights automatically!

---

## How it works
We use a **ResNet-18** architecture pre-trained on ImageNet. 
- Early layers are frozen so we keep the general shape/texture extraction layers.
- The final Fully Connected (FC) layer is replaced with a custom classifier head:
  - Linear input (512 features)
  - ReLU activation
  - Dropout layer (0.4 rate) to prevent overfitting
  - Linear output (4 classes)
- We optimize only the new head parameters using Adam optimizer and Cross Entropy loss.

---

## Project Structure
```
brain-tumor-detector/
├── app.py              # Main dashboard script
├── train.py            # PyTorch training loop script
├── requirements.txt    # dependencies
├── .gitignore          # ignores datasets and weight files
└── README.md           # you are here!
```

---

## What I learned
- Fine-tuning specific layers of a PyTorch pre-trained model instead of training from scratch.
- Handling datasets using PyTorch's `DataLoader` and applying robust transforms.
- Building fallback modes for smooth deployment on Streamlit Cloud.
