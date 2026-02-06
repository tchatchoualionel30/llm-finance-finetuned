# 📈 Financial News Sentiment Analysis (LLM Fine-Tuning)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-orange)
![Model](https://img.shields.io/badge/Model-Mistral--7B-violet)

## 🔗 Liens Rapides
* **🤖 Modèle Entraîné (Hugging Face) :** [TCHATCHOUA/mistral-finance-finetuned](https://huggingface.co/TCHATCHOUA/mistral-finance-finetuned)
* **📊 Dataset :** Financial PhraseBank

## 📝 Description du Projet
Ce projet vise à spécialiser un **LLM (Large Language Model)** généraliste pour une tâche métier précise : l'analyse de sentiment de news financières.

Nous avons utilisé le modèle **Mistral 7B** et l'avons fine-tuné (ré-entraîné) sur un dataset d'experts financiers en utilisant la technique **QLoRA** (Quantization Low-Rank Adaptation) pour optimiser les ressources.

## 🛠️ Technologies Utilisées
* **Modèle :** Mistral-7B-Instruct-v0.1
* **Technique :** QLoRA (4-bit quantization)
* **Librairies :** `transformers`, `peft`, `bitsandbytes`, `trl`
* **Infrastructure :** Google Colab (T4 GPU)

## 🚀 Comment utiliser ce projet

### 1. Installation
Clonez le dépôt et installez les dépendances :
```bash
git clone [https://github.com/tchatchoualionel30/llm-finance-finetuning.git](https://github.com/tchatchoualionel30/llm-finance-finetuning.git)
cd llm-finance-finetuning
pip install -r requirements.txt
2. Inférence (Test du modèle en Python)
Python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Charger le modèle de base
base_model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1")
# Charger l'adaptateur fine-tuné
model = PeftModel.from_pretrained(base_model, "TCHATCHOUA/mistral-finance-finetuned")
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1")

# ... (Voir le code complet dans le notebook)
📊 Résultats
Le modèle est capable de distinguer des nuances financières subtiles (ex: une baisse de coûts est positive, une baisse de revenus est négative) avec une précision supérieure au modèle de base.

Projet réalisé par Lionel Tchatchoua. 