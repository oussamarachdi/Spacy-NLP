# Resume NER using spaCy

This project implements a Named Entity Recognition (NER) system to extract structured information from resumes (Name, Email, Skills, Experience, Education, etc.) using `spaCy`.

## 🚀 Quick Start

### 1. Installation
Ensure you have Python installed (3.12 recommended).
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

### 2. Training the Model
We have three training levels. We recommend the **Advanced V2** pipeline for best results.

**Run Advanced Training:**
This script uses pre-trained vectors (`en_core_web_md`), mini-batching, BILOU evaluation, and early stopping.
```bash
python train_advanced_v2.py
```
*Output artifact:* `model_best_v2` (Directory)


### 3. End-to-End PDF Parsing (Inference)
To extract data directly from a PDF resume:

```bash
python run_pipeline.py path/to/resume.pdf
```
**Output:**
JSON object containing extracted `Name`, `Email`, `Skills`, `Experience`, etc.

**Note:** Ensure `pymupdf` is installed.




- `data/`: Contains the JSON dataset.
- `scripts/`: Helper scripts for data loading (`prepare_data.py`) and PDF parsing (`pdf_parser.py`).
- `train_advanced_v2.py`: **Main training script** (Production ready).
- `run_pipeline.py`: **Main inference pipeline** (PDF -> JSON).
- `model_best_v2/`: The saved best model.


## 📈 Performance
The Advanced V2 model achieves:
- **Overall Accuracy**: ~96%
- **Weighted F1 Score**: ~0.96
- Uses Transfer Learning from `en_core_web_md`.
