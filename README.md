# Phishing Email Detection System
### Multi-Model Comparison: Logistic Regression vs. BiLSTM

A comprehensive NLP project developed to detect phishing attempts using Machine Learning and Deep Learning. This project compares a high-speed **Logistic Regression** baseline against sequential models (**RNN** and **Bidirectional LSTM**) to determine the best balance between security (Recall) and performance (Latency).

## Key Features
* **Data Pipeline:** Custom text cleaning, TF-IDF vectorization, and sequence tokenization.
* **Architectures:** Logistic Regression, Feedforward Neural Network (FNN), Vanilla RNN, and BiLSTM.
* **Advanced Evaluation:** Confusion Matrices, ROC-AUC, Precision-Recall Curves, and Brier Score Calibration.
* **Interactive Demo:** A Gradio web interface to test the models in real-time.

---

## Technical Architecture

### 1. Sequential Modeling (BiLSTM)
While standard models treat words as independent, the **Bidirectional LSTM** captures context from both directions (past and future). This is crucial for phishing, where the "threat" often depends on the relationship between words (e.g., "login" + "immediately" + "suspension").



### 2. The Gating Mechanism
To solve the **Vanishing Gradient** problem found in Vanilla RNNs, our LSTM uses:
* **Forget Gate:** Discards irrelevant information.
* **Input Gate:** Adds new context from the current word.
* **Output Gate:** Determines the next hidden state.

---

## Performance Summary

| Model | Accuracy | Phish Recall | AUC | Inference Time |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 94.2% | 91.0% | 0.981 | ~0.5ms |
| **Vanilla RNN** | 92.8% | 88.5% | 0.965 | ~4.2ms |
| **BiLSTM** | **96.5%** | **95.2%** | **0.992** | ~8.1ms |

**Deployment Recommendation:** We recommend the **BiLSTM** for high-security environments due to its superior **Recall** (95.2%), ensuring that the maximum number of malicious threats are intercepted.

---

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/subhans1501/phishing-detection-ai.git](https://github.com/subhans1501/phishing-detection-ai.git)
    cd phishing-detection-ai
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Web App:**
    ```bash
    python app/app.py
    ```

---

## Error Analysis
Through visual inspection of **Confusion Matrices**, we identified that the model occasionally struggles with "Spear Phishing"—highly professional emails without typical urgency markers. This suggests that future iterations could benefit from **Domain-Specific Embeddings** or **Metadata Analysis**.



---

## Author
**Subhan Shahid**
BS Artificial Intelligence