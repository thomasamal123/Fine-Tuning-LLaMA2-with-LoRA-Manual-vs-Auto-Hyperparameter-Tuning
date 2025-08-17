
# Fine-Tuning LLaMA2 with LoRA: Manual vs Auto Hyperparameter Tuning  

## Overview  
This project explores **fine-tuning Meta’s LLaMA 2 model** for the **medical domain** using **LoRA (Low-Rank Adaptation)**, an efficient PEFT (Parameter-Efficient Fine-Tuning) technique.  

The aim was to compare **manual hyperparameter tuning** vs. **automated tuning** approaches, and evaluate their effect on model performance, coherence, and safety.  

The model was trained on the **`wiki_medical_terms_llama2_format`** dataset from Hugging Face, which contains medical terms and definitions.  

---

##  Key Features
- **LoRA Fine-Tuning** → Parameter-efficient training of LLaMA 2.  
- **8-bit Quantization (BitsAndBytes)** → Memory-efficient training on Colab GPUs.  
- **Manual Hyperparameter Tuning** → Best-case vs worst-case experiments.  
- **Automated Hyperparameter Search** → Tested 3 learning rate/batch size/epoch configs.  
- **Evaluation** → Compared training & validation loss, response quality, and safety.  
- **Sample Outputs** → Included coherent vs incoherent generations to highlight impact of tuning.  

---

##  Tech Stack
- **Python**  
- **Hugging Face Transformers**  
- **Datasets**  
- **PEFT (LoRA)**  
- **BitsAndBytes** for quantization  
- **Matplotlib & Pandas** for analysis  

---

## 📂 Repository Structure
```
├── autotuning.ipynb / autotuning.py          # Auto hyperparameter tuning code
├── DEEP_LEARNING_MANUAL_TUNING.ipynb / .py   # Manual tuning code
├── auto_tuned_model1_response.txt            # Sample responses (Auto Config 1)
├── auto_tuned_model2_response.txt            # Sample responses (Auto Config 2)
├── auto_tuned_model3_response.txt            # Sample responses (Auto Config 3)
├── worst_case_model_output.txt               # Example of incoherent worst-case output
├── interaction_samples_best_case.png         # Screenshot of good responses
└── README.md                                 # Project documentation
```

---

##  Training Configurations

### 🔹 Manual Tuning
- **Best Case** → LR=5e-5, Batch=2, Epochs=3  
- **Worst Case** → LR=1e-2, Batch=1, Epochs=1  

### 🔹 Auto Tuning
- **Config 1** → LR=5e-5, Batch=2, Epochs=3 ✅ *(best)*  
- **Config 2** → LR=3e-5, Batch=4, Epochs=2  
- **Config 3** → LR=1e-4, Batch=2, Epochs=1  

---

##  Results & Findings
- **Best performance** → LR=5e-5, Batch=2, Epochs=3 (both manual & auto).  
- **Auto-tuning** successfully found the same optimal config.  
- **Worst-case config** produced incoherent, repetitive outputs.  
- Validation loss stabilized around **1.01** in best-case models.  

 Example:  
**Prompt**: *What are the common symptoms of diabetes?*  
**Best-case response**:  
> “Increased thirst, frequent urination, blurred vision, fatigue, slow healing of wounds, and tingling in hands and feet.”  

**Worst-case response**:  
> “You You You… answer…, fact fact fact not notttttt…”  

---

##  Key Learnings
- LoRA enables **memory-efficient fine-tuning** of LLMs.  
- **Hyperparameter choice** critically affects coherence and safety.  
- Auto-tuning can match manual tuning when the search space is well-designed.  
- **Worst-case setups** demonstrate risks of poorly tuned LLMs.  

---

##  Author
**AMAL THOMAS**  
BSc Artificial Intelligence @ Anglia Ruskin University  
