# Brain Scan Analyzer - Brain Tumor Classifier in PyTorch

A deep learning project that classifies brain MRI scans into four classes: Glioma, Meningioma, Pituitary Tumor, or No Tumor.

This is a portfolio project showing how to use PyTorch transfer learning (specifically fine-tuning a ResNet-18 model) and deploy it to a neat, responsive Streamlit dashboard.

---

## What it does
- Upload a brain MRI scan image (T1/T2 weighted) or choose a test scan.
- Runs the PyTorch model forward pass to classify the scan.
- Displays probability scores with clean Plotly gauge and horizontal bar charts.
- Provides educational cards detailing what each tumor type means.
- Tracks diagnosis history within your session (breakdown pie chart + timeline).

---

## Technical Stack
- **PyTorch** — Deep learning framework (built using models, optimizers, and DataLoader).
- **Torchvision** — Using pre-trained ResNet-18 and applying custom data transforms.
- **Streamlit** — To build the fast dark-mode clinical dashboard UI.
- **Plotly** — Interactive gauge and probability metrics charts.
- **PIL & NumPy** — Standard image pre-processing.

---

## Running Locally

Clone the project:
```bash
git clone https://github.com/viveksharma151/brain-tumor-detector.git
cd brain-tumor-detector
```

Initialize your virtual environment:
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

*Note: The app runs in fallback mode using the pre-trained base model if you haven't loaded custom trained weights yet.*

---

## Training Your Own Weights

If you want to train this model on a custom dataset (e.g., the Brain Tumor MRI Dataset from Kaggle):

1. Structure your dataset directory like this inside the project folder:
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
3. Once training completes, it will save `tumor_model.pth` and `training_curves.png`.
4. Drop `tumor_model.pth` into the root directory. Next time you start `app.py`, it will automatically load your custom trained weights!

---

## How it works (The Deep Learning Part)
We use a **ResNet-18** architecture pre-trained on ImageNet. 
- Early layers are frozen to retain general features (edges, textures, shapes).
- The final Fully Connected (FC) layer is replaced with a custom neural network head:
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
├── train.py            # PyTorch train script
├── requirements.txt    # PyPi dependencies
├── .gitignore          # Ignores large datasets and pth weight files
└── README.md           # You are here!
```

---

## What I learned from this
- Using PyTorch's `ImageFolder` and `DataLoader` for custom datasets.
- Fine-tuning specific layers in PyTorch models instead of training from scratch.
- Visualizing diagnostic outputs using Plotly in Streamlit.
- Building fallback modes for seamless web app deployment.
