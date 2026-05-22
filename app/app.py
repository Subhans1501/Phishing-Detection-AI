import gradio as gr
import torch
import joblib
import json
import torch.nn as nn
import re

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_SEQ_LEN = 100 # Ensure this matches your notebook training
tfidf = joblib.load('models/tfidf_vectorizer.joblib')
with open('models/sequence_vocab.json', 'r') as f:
    vocab = json.load(f)
class BiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_layers=2, dropout=0.4):
        super(BiLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        lstm_out, _ = self.lstm(embedded)
        
        # Mean pooling logic
        mask = (x != 0).float().unsqueeze(-1)
        pooled = (lstm_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        
        return self.fc(pooled).squeeze(1)
bilstm_model = BiLSTM(len(vocab))
bilstm_model.load_state_dict(torch.load('models/bilstm_weights.pth', map_location=DEVICE))
bilstm_model.eval()
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

def predict(email_content, model_choice):
    cleaned = clean_text(email_content)
    
    if model_choice == "Logistic Regression":
        model = joblib.load('models/logistic_regression_model.joblib')
        features = tfidf.transform([cleaned])
        prob = model.predict_proba(features)[0][1]
    else:
        # BiLSTM Logic
        tokens = cleaned.split()[:MAX_SEQ_LEN]
        indices = [vocab.get(t, 1) for t in tokens] # 1 for <UNK>
        padded = indices + [0] * (MAX_SEQ_LEN - len(indices))
        input_tensor = torch.LongTensor([padded]).to(DEVICE)
        with torch.no_grad():
            prob = torch.sigmoid(bilstm_model(input_tensor)).item()

    label = "🚨 PHISHING" if prob > 0.5 else "✅ SAFE"
    return label, f"Confidence: {prob:.2%}"
with gr.Blocks(theme=gr.themes.Monochrome()) as demo:
    gr.Markdown("# 🛡️ Phishing Email Classifier")
    gr.Markdown("Compare Baseline Logistic Regression vs Sequential BiLSTM Model.")
    
    with gr.Row():
        with gr.Column():
            email_input = gr.Textbox(label="Email Content", lines=7)
            model_sel = gr.Dropdown(["Logistic Regression", "BiLSTM"], label="Select Architecture", value="BiLSTM")
            submit_btn = gr.Button("Scan for Threats", variant="primary")
        
        with gr.Column():
            result_lbl = gr.Label(label="Classification")
            conf_txt = gr.Textbox(label="Probability Score")

    submit_btn.click(predict, inputs=[email_input, model_sel], outputs=[result_lbl, conf_txt])

if __name__ == "__main__":
    demo.launch()